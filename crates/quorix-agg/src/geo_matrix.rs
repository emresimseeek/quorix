//! Geographic (`geo_bounds`, `geo_centroid`) and multivariate (`matrix_stats`) metric
//! aggregations.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::collections::BTreeMap;

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{
    ColumnKind, MAX_LATITUDE, MAX_LONGITUDE, MIN_LATITUDE, MIN_LONGITUDE, ScopedDocValues,
    SegmentReader, decode_geo_point,
};
use quorix_query::{MICRO_BATCH_DOCS, SelectionMask};

use crate::ast::{
    GeoBoundsBox, GeoBoundsResult, GeoBoundsSpec, GeoCentroidResult, GeoCentroidSpec,
    GeoPointValue, MatrixStatsFieldResult, MatrixStatsMode, MatrixStatsResult, MatrixStatsSpec,
    MetricResult,
};
use crate::traits::{MetricAccumulator, SegmentAggregator};

/// Kahan compensated floating-point accumulator for low-error summation across segments.
#[derive(Debug, Clone, Copy, Default)]
struct KahanSum {
    sum: f64,
    comp: f64,
}

impl KahanSum {
    #[inline]
    fn add(&mut self, value: f64) {
        let y = value - self.comp;
        let t = self.sum + y;
        self.comp = (t - self.sum) - y;
        self.sum = t;
    }

    #[inline]
    fn merge(&mut self, other: &Self) {
        self.add(other.sum);
        self.add(-other.comp);
    }

    #[inline]
    fn value(&self) -> f64 {
        self.sum
    }
}

/// Validates geographic coordinates against `[-90, 90] x [-180, 180]`.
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

/// Visits every valid `(lat, lon)` coordinate for active, live, permitted documents in
/// `[base_doc, base_doc + 1024)` from a `geo_point` Doc Values column.
///
/// Supports:
/// - Packed 64-bit quantized coordinates (`ColumnKind::NumericU64` / `NumericI64`) decoded via
///   [`quorix_index::decode_geo_point`]
/// - `"lat,lon"` keyword strings (`ColumnKind::SortedKeyword`)
fn for_each_geo_point_batch(
    dv: &ScopedDocValues<'_>,
    base_doc: u32,
    mask: &SelectionMask,
    mut on_point: impl FnMut(f64, f64),
) -> QuorixResult<()> {
    let words = mask.as_words();
    match dv.column_kind() {
        ColumnKind::NumericU64 => {
            dv.for_each_batch_1024_u64(base_doc, words, |_doc_id, vals| {
                for &packed in vals {
                    let (lat, lon) = decode_geo_point(packed.to_be_bytes());
                    if is_valid_geo(lat, lon) {
                        on_point(lat, lon);
                    }
                }
            })
            .map_err(|e| QuorixError::Internal {
                reason: format!("geo_point u64 doc_values error: {e}"),
                caused_by: None,
            })?;
        }
        ColumnKind::NumericI64 => {
            dv.for_each_batch_1024_i64(base_doc, words, |_doc_id, vals| {
                for &packed in vals {
                    let (lat, lon) = decode_geo_point((packed as u64).to_be_bytes());
                    if is_valid_geo(lat, lon) {
                        on_point(lat, lon);
                    }
                }
            })
            .map_err(|e| QuorixError::Internal {
                reason: format!("geo_point i64 doc_values error: {e}"),
                caused_by: None,
            })?;
        }
        ColumnKind::SortedKeyword => {
            let mut scratch = Vec::with_capacity(32);
            let mut err: Option<String> = None;
            dv.for_each_batch_1024_ordinals(base_doc, words, |_doc_id, ord| {
                if err.is_some() {
                    return;
                }
                scratch.clear();
                match dv.decode_ord_into(ord, &mut scratch) {
                    Ok(true) => {
                        if let Some((lat, lon)) = parse_geo_point_str(&scratch) {
                            on_point(lat, lon);
                        }
                    }
                    Ok(false) => {}
                    Err(e) => {
                        err = Some(format!("geo_point keyword decode error: {e}"));
                    }
                }
            })
            .map_err(|e| QuorixError::Internal {
                reason: format!("geo_point keyword doc_values error: {e}"),
                caused_by: None,
            })?;
            if let Some(reason) = err {
                return Err(QuorixError::Internal {
                    reason,
                    caused_by: None,
                });
            }
        }
        other => {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "geo aggregation requires numeric u64/i64 or keyword geo_point doc_values, found {other:?}"
                ),
            });
        }
    }
    Ok(())
}

// ============================================================================
// geo_bounds
// ============================================================================

/// Multi-segment accumulator for `geo_bounds` with exact `wrap_longitude` antimeridian support.
#[derive(Debug, Clone)]
pub struct GeoBoundsAccumulator {
    spec: GeoBoundsSpec,
    count: u64,
    min_lat: f64,
    max_lat: f64,
    min_lon: f64,
    max_lon: f64,
    // Track positive [0, 180] and negative [-180, 0) hemisphere bounds separately so wrapped
    // antimeridian span is associative across arbitrary segment merges.
    has_pos_lon: bool,
    pos_lon_min: f64,
    has_neg_lon: bool,
    neg_lon_max: f64,
}

impl GeoBoundsAccumulator {
    /// Creates an empty accumulator for `spec`.
    #[must_use]
    pub fn new(spec: GeoBoundsSpec) -> Self {
        Self {
            spec,
            count: 0,
            min_lat: f64::INFINITY,
            max_lat: f64::NEG_INFINITY,
            min_lon: f64::INFINITY,
            max_lon: f64::NEG_INFINITY,
            has_pos_lon: false,
            pos_lon_min: f64::INFINITY,
            has_neg_lon: false,
            neg_lon_max: f64::NEG_INFINITY,
        }
    }

    /// Feeds a single validated `(lat, lon)` point into the bounding box.
    #[inline]
    pub fn add_point(&mut self, lat: f64, lon: f64) {
        if !is_valid_geo(lat, lon) {
            return;
        }
        self.count = self.count.saturating_add(1);
        if lat < self.min_lat {
            self.min_lat = lat;
        }
        if lat > self.max_lat {
            self.max_lat = lat;
        }
        if lon < self.min_lon {
            self.min_lon = lon;
        }
        if lon > self.max_lon {
            self.max_lon = lon;
        }
        if lon >= 0.0 {
            self.has_pos_lon = true;
            if lon < self.pos_lon_min {
                self.pos_lon_min = lon;
            }
        } else {
            self.has_neg_lon = true;
            if lon > self.neg_lon_max {
                self.neg_lon_max = lon;
            }
        }
    }
}

impl GeoBoundsAccumulator {
    /// The count and the numbers this accumulator is made of.
    pub(crate) fn numbers(&self) -> (u64, Vec<f64>) {
        let values = vec![
            self.min_lat,
            self.max_lat,
            self.min_lon,
            self.max_lon,
            self.pos_lon_min,
            self.neg_lon_max,
        ];
        (self.count, values)
    }

    /// Adds what [`Self::numbers`] gave for other documents.
    pub(crate) fn add_numbers(&mut self, count: u64, numbers: &[f64]) -> Option<()> {
        let &[min_lat, max_lat, min_lon, max_lon, pos_lon_min, neg_lon_max] = numbers else {
            return None;
        };
        let other = Self {
            spec: self.spec.clone(),
            count,
            min_lat,
            max_lat,
            min_lon,
            max_lon,
            has_pos_lon: pos_lon_min.is_finite(),
            pos_lon_min,
            has_neg_lon: neg_lon_max.is_finite(),
            neg_lon_max,
        };
        MetricAccumulator::merge(self, &other);
        Some(())
    }
}

impl MetricAccumulator for GeoBoundsAccumulator {
    type Output = MetricResult;

    fn merge(&mut self, other: &Self) {
        if other.count == 0 {
            return;
        }
        self.count = self.count.saturating_add(other.count);
        if other.min_lat < self.min_lat {
            self.min_lat = other.min_lat;
        }
        if other.max_lat > self.max_lat {
            self.max_lat = other.max_lat;
        }
        if other.min_lon < self.min_lon {
            self.min_lon = other.min_lon;
        }
        if other.max_lon > self.max_lon {
            self.max_lon = other.max_lon;
        }
        if other.has_pos_lon {
            self.has_pos_lon = true;
            if other.pos_lon_min < self.pos_lon_min {
                self.pos_lon_min = other.pos_lon_min;
            }
        }
        if other.has_neg_lon {
            self.has_neg_lon = true;
            if other.neg_lon_max > self.neg_lon_max {
                self.neg_lon_max = other.neg_lon_max;
            }
        }
    }

    fn finalize(&self) -> Self::Output {
        if self.count == 0 {
            return MetricResult::GeoBounds(GeoBoundsResult { bounds: None });
        }
        let (left_lon, right_lon) =
            if self.spec.wrap_longitude && self.has_pos_lon && self.has_neg_lon {
                let non_wrapped_width = self.max_lon - self.min_lon;
                let wrapped_width = 360.0 - (self.pos_lon_min - self.neg_lon_max);
                if wrapped_width < non_wrapped_width {
                    (self.pos_lon_min, self.neg_lon_max)
                } else {
                    (self.min_lon, self.max_lon)
                }
            } else {
                (self.min_lon, self.max_lon)
            };
        MetricResult::GeoBounds(GeoBoundsResult {
            bounds: Some(GeoBoundsBox {
                top_left: GeoPointValue {
                    lat: self.max_lat,
                    lon: left_lon,
                },
                bottom_right: GeoPointValue {
                    lat: self.min_lat,
                    lon: right_lon,
                },
            }),
        })
    }

    fn estimated_bytes(&self) -> u64 {
        (core::mem::size_of::<Self>() + self.spec.field.capacity()) as u64
    }
}

impl SegmentAggregator for GeoBoundsAccumulator {
    fn accumulate_batch(
        &mut self,
        base_doc: u32,
        mask: &SelectionMask,
        segment: &dyn SegmentReader,
        sec: &SecurityContext,
    ) -> QuorixResult<()> {
        let Some(field_id) = segment.field_id_by_name(&self.spec.field, sec) else {
            return Ok(());
        };
        let Some(dv) = segment.doc_values(field_id, sec) else {
            return Ok(());
        };
        for_each_geo_point_batch(&dv, base_doc, mask, |lat, lon| self.add_point(lat, lon))
    }

    fn merge_from(&mut self, other: &dyn SegmentAggregator) {
        if let MetricResult::GeoBounds(res) = other.finalize_metric()
            && let Some(b) = res.bounds
        {
            self.add_point(b.top_left.lat, b.top_left.lon);
            self.add_point(b.bottom_right.lat, b.bottom_right.lon);
        }
    }

    fn estimated_bytes(&self) -> u64 {
        MetricAccumulator::estimated_bytes(self)
    }

    fn finalize_metric(&self) -> MetricResult {
        MetricAccumulator::finalize(self)
    }
}

// ============================================================================
// geo_centroid
// ============================================================================

/// Multi-segment accumulator for `geo_centroid` using Kahan compensated summation.
#[derive(Debug, Clone)]
pub struct GeoCentroidAccumulator {
    spec: GeoCentroidSpec,
    count: u64,
    lat_sum: KahanSum,
    lon_sum: KahanSum,
}

impl GeoCentroidAccumulator {
    /// Creates an empty accumulator for `spec`.
    #[must_use]
    pub fn new(spec: GeoCentroidSpec) -> Self {
        Self {
            spec,
            count: 0,
            lat_sum: KahanSum::default(),
            lon_sum: KahanSum::default(),
        }
    }

    /// Feeds a single validated `(lat, lon)` coordinate into the centroid accumulator.
    #[inline]
    pub fn add_point(&mut self, lat: f64, lon: f64) {
        if !is_valid_geo(lat, lon) {
            return;
        }
        self.count = self.count.saturating_add(1);
        self.lat_sum.add(lat);
        self.lon_sum.add(lon);
    }
}

impl GeoCentroidAccumulator {
    /// The count and the numbers this accumulator is made of.
    pub(crate) fn numbers(&self) -> (u64, Vec<f64>) {
        let (lat, lon) = (self.lat_sum, self.lon_sum);
        (self.count, vec![lat.sum, lat.comp, lon.sum, lon.comp])
    }

    /// Adds what [`Self::numbers`] gave for other documents.
    pub(crate) fn add_numbers(&mut self, count: u64, numbers: &[f64]) -> Option<()> {
        let &[lat, lat_comp, lon, lon_comp] = numbers else {
            return None;
        };
        let other = Self {
            spec: self.spec.clone(),
            count,
            lat_sum: KahanSum {
                sum: lat,
                comp: lat_comp,
            },
            lon_sum: KahanSum {
                sum: lon,
                comp: lon_comp,
            },
        };
        MetricAccumulator::merge(self, &other);
        Some(())
    }
}

impl MetricAccumulator for GeoCentroidAccumulator {
    type Output = MetricResult;

    fn merge(&mut self, other: &Self) {
        if other.count == 0 {
            return;
        }
        self.count = self.count.saturating_add(other.count);
        self.lat_sum.merge(&other.lat_sum);
        self.lon_sum.merge(&other.lon_sum);
    }

    fn finalize(&self) -> Self::Output {
        if self.count == 0 {
            return MetricResult::GeoCentroid(GeoCentroidResult {
                location: None,
                count: 0,
            });
        }
        let n = self.count as f64;
        MetricResult::GeoCentroid(GeoCentroidResult {
            location: Some(GeoPointValue {
                lat: self.lat_sum.value() / n,
                lon: self.lon_sum.value() / n,
            }),
            count: self.count,
        })
    }

    fn estimated_bytes(&self) -> u64 {
        (core::mem::size_of::<Self>() + self.spec.field.capacity()) as u64
    }
}

impl SegmentAggregator for GeoCentroidAccumulator {
    fn accumulate_batch(
        &mut self,
        base_doc: u32,
        mask: &SelectionMask,
        segment: &dyn SegmentReader,
        sec: &SecurityContext,
    ) -> QuorixResult<()> {
        let Some(field_id) = segment.field_id_by_name(&self.spec.field, sec) else {
            return Ok(());
        };
        let Some(dv) = segment.doc_values(field_id, sec) else {
            return Ok(());
        };
        for_each_geo_point_batch(&dv, base_doc, mask, |lat, lon| self.add_point(lat, lon))
    }

    fn merge_from(&mut self, other: &dyn SegmentAggregator) {
        if let MetricResult::GeoCentroid(res) = other.finalize_metric()
            && let Some(loc) = res.location
            && res.count > 0
        {
            self.count = self.count.saturating_add(res.count);
            self.lat_sum.add(loc.lat * res.count as f64);
            self.lon_sum.add(loc.lon * res.count as f64);
        }
    }

    fn estimated_bytes(&self) -> u64 {
        MetricAccumulator::estimated_bytes(self)
    }

    fn finalize_metric(&self) -> MetricResult {
        MetricAccumulator::finalize(self)
    }
}

// ============================================================================
// matrix_stats (Pébay parallel central moments + pairwise Chan covariance)
// ============================================================================

/// Numerically stable parallel moments (`count`, `mean`, `m2`, `m3`, `m4`) for one field.
#[derive(Debug, Clone, Copy, Default)]
struct FieldMoments {
    n: u64,
    mean: f64,
    m2: f64,
    m3: f64,
    m4: f64,
}

impl FieldMoments {
    #[inline]
    fn push(&mut self, x: f64) {
        let n1 = self.n as f64;
        self.n += 1;
        let n = self.n as f64;
        let delta = x - self.mean;
        let delta_n = delta / n;
        let delta_n2 = delta_n * delta_n;
        let term1 = delta * delta_n * n1;
        self.mean += delta_n;
        self.m4 += term1 * delta_n2 * (n * n - 3.0 * n + 3.0) + 6.0 * delta_n2 * self.m2
            - 4.0 * delta_n * self.m3;
        self.m3 += term1 * delta_n * (n - 2.0) - 3.0 * delta_n * self.m2;
        self.m2 += term1;
    }

    fn merge(&mut self, other: &Self) {
        if other.n == 0 {
            return;
        }
        if self.n == 0 {
            *self = *other;
            return;
        }
        let n1 = self.n as f64;
        let n2 = other.n as f64;
        let n = n1 + n2;
        let delta = other.mean - self.mean;
        let delta2 = delta * delta;
        let delta3 = delta2 * delta;
        let delta4 = delta2 * delta2;

        let mean = (n1 * self.mean + n2 * other.mean) / n;
        let m2 = self.m2 + other.m2 + delta2 * n1 * n2 / n;
        let m3 = self.m3
            + other.m3
            + delta3 * n1 * n2 * (n1 - n2) / (n * n)
            + 3.0 * delta * (n1 * other.m2 - n2 * self.m2) / n;
        let m4 = self.m4
            + other.m4
            + delta4 * n1 * n2 * (n1 * n1 - n1 * n2 + n2 * n2) / (n * n * n)
            + 6.0 * delta2 * (n1 * n1 * other.m2 + n2 * n2 * self.m2) / (n * n)
            + 4.0 * delta * (n1 * other.m3 - n2 * self.m3) / n;

        self.n = self.n.saturating_add(other.n);
        self.mean = mean;
        self.m2 = m2;
        self.m3 = m3;
        self.m4 = m4;
    }
}

/// Pairwise co-moment of two fields, added up and merged the way OpenSearch does.
#[derive(Debug, Clone, Copy, Default)]
struct PairMoments {
    n: u64,
    sum_x: f64,
    sum_y: f64,
    co_moment: f64,
}

impl PairMoments {
    #[inline]
    fn push(&mut self, x: f64, y: f64) {
        self.n += 1;
        let n = self.n as f64;
        self.sum_x += x;
        self.sum_y += y;
        if self.n > 1 {
            let delta_x = x * n - self.sum_x;
            let delta_y = y * n - self.sum_y;
            self.co_moment += 1.0 / (n * (n - 1.0)) * delta_x * delta_y;
        }
    }

    fn merge(&mut self, other: &Self) {
        if other.n == 0 {
            return;
        }
        if self.n == 0 {
            *self = *other;
            return;
        }
        let n1 = self.n as f64;
        let n2 = other.n as f64;
        let n = n1 + n2;
        let delta_x = other.sum_x / n2 - self.sum_x / n1;
        let delta_y = other.sum_y / n2 - self.sum_y / n1;
        self.co_moment += other.co_moment + (n - n2) * n2 / n * delta_x * delta_y;
        self.sum_x += other.sum_x;
        self.sum_y += other.sum_y;
        self.n = self.n.saturating_add(other.n);
    }

    fn covariance(&self) -> f64 {
        self.co_moment / (self.n as f64 - 1.0)
    }
}

/// Positions of `names` in the order a Java `HashMap<String, _>` iterates them after the names
/// were put in the given order: OpenSearch lists the fields of `matrix_stats` that way.
fn java_hash_map_order(names: &[String]) -> Vec<usize> {
    let mut capacity = 16_usize;
    while names.len() > capacity / 4 * 3 {
        capacity *= 2;
    }
    let bucket = |name: &str| -> usize {
        let mut hash = 0_u32;
        for unit in name.encode_utf16() {
            hash = hash.wrapping_mul(31).wrapping_add(u32::from(unit));
        }
        ((hash ^ (hash >> 16)) as usize) & (capacity - 1)
    };
    let mut order: Vec<usize> = (0..names.len()).collect();
    order.sort_by_key(|&i| (bucket(&names[i]), i));
    order
}

/// Multi-segment accumulator for OpenSearch 3.10.1 `matrix_stats`.
#[derive(Debug, Clone)]
pub struct MatrixStatsAccumulator {
    spec: MatrixStatsSpec,
    doc_count: u64,
    field_moments: Vec<FieldMoments>,
    // Row-major upper/full matrix of size k*k (small k typical for matrix_stats).
    pair_moments: Vec<PairMoments>,
}

impl MatrixStatsAccumulator {
    /// Creates an empty accumulator for `spec`.
    #[must_use]
    pub fn new(spec: MatrixStatsSpec) -> Self {
        let k = spec.fields.len();
        Self {
            spec,
            doc_count: 0,
            field_moments: vec![FieldMoments::default(); k],
            pair_moments: vec![PairMoments::default(); k * k],
        }
    }

    /// Feeds one document's per-field reduced values into the multivariate moments.
    pub fn push_doc(&mut self, values: &[Option<f64>]) {
        let k = self.spec.fields.len();
        if k == 0 || values.len() != k {
            return;
        }
        // A document counts only when every field has a value.
        if values
            .iter()
            .any(|v| !matches!(v, Some(x) if x.is_finite()))
        {
            return;
        }
        for (i, v) in values.iter().enumerate() {
            let Some(x) = *v else { continue };
            self.field_moments[i].push(x);
            for (j, vj) in values.iter().enumerate() {
                if let Some(y) = *vj {
                    self.pair_moments[i * k + j].push(x, y);
                }
            }
        }
        self.doc_count = self.doc_count.saturating_add(1);
    }
}

impl MatrixStatsAccumulator {
    /// The count and the numbers this accumulator is made of: five of each field, then four of
    /// each pair of fields.
    pub(crate) fn numbers(&self) -> (u64, Vec<f64>) {
        let fields = self
            .field_moments
            .iter()
            .flat_map(|m| [m.n as f64, m.mean, m.m2, m.m3, m.m4]);
        let pairs = self
            .pair_moments
            .iter()
            .flat_map(|m| [m.n as f64, m.sum_x, m.sum_y, m.co_moment]);
        (self.doc_count, fields.chain(pairs).collect())
    }

    /// Adds what [`Self::numbers`] gave for other documents.
    pub(crate) fn add_numbers(&mut self, count: u64, numbers: &[f64]) -> Option<()> {
        let (fields, pairs) = numbers.split_at_checked(self.field_moments.len() * 5)?;
        if pairs.len() != self.pair_moments.len() * 4 {
            return None;
        }
        let other = Self {
            spec: self.spec.clone(),
            doc_count: count,
            field_moments: fields
                .as_chunks::<5>()
                .0
                .iter()
                .map(|&[n, mean, m2, m3, m4]| FieldMoments {
                    n: n as u64,
                    mean,
                    m2,
                    m3,
                    m4,
                })
                .collect(),
            pair_moments: pairs
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&[n, sum_x, sum_y, co_moment]| PairMoments {
                    n: n as u64,
                    sum_x,
                    sum_y,
                    co_moment,
                })
                .collect(),
        };
        MetricAccumulator::merge(self, &other);
        Some(())
    }
}

impl MetricAccumulator for MatrixStatsAccumulator {
    type Output = MetricResult;

    fn merge(&mut self, other: &Self) {
        self.doc_count = self.doc_count.saturating_add(other.doc_count);
        for (dst, src) in self.field_moments.iter_mut().zip(&other.field_moments) {
            dst.merge(src);
        }
        for (dst, src) in self.pair_moments.iter_mut().zip(&other.pair_moments) {
            dst.merge(src);
        }
    }

    fn finalize(&self) -> Self::Output {
        let k = self.spec.fields.len();
        let mut fields_out = Vec::with_capacity(k);
        for i in java_hash_map_order(&self.spec.fields) {
            let name = &self.spec.fields[i];
            let fm = &self.field_moments[i];
            let mean = (fm.n > 0).then_some(fm.mean);
            let count = fm.n as f64;
            // A field without variance has no skewness, kurtosis or correlation (`NaN`).
            let variance = (fm.n > 0).then(|| fm.m2 / (count - 1.0));
            let (skewness, kurtosis) = if fm.n > 0 {
                (
                    Some(count.sqrt() * fm.m3 / fm.m2.powf(1.5)),
                    Some(count * fm.m4 / (fm.m2 * fm.m2)),
                )
            } else {
                (None, None)
            };

            let mut covariance = BTreeMap::new();
            let mut correlation = BTreeMap::new();
            for (j, other_name) in self.spec.fields.iter().enumerate() {
                if i == j {
                    covariance.insert(other_name.clone(), variance.unwrap_or(0.0));
                    correlation.insert(other_name.clone(), 1.0);
                } else {
                    let pm = &self.pair_moments[i * k + j];
                    let cov = pm.covariance();
                    let other_var =
                        self.field_moments[j].m2 / (self.field_moments[j].n as f64 - 1.0);
                    covariance.insert(other_name.clone(), cov);
                    correlation.insert(
                        other_name.clone(),
                        if variance == Some(0.0) || other_var == 0.0 {
                            f64::NAN
                        } else {
                            cov / (variance.unwrap_or(f64::NAN).sqrt() * other_var.sqrt())
                        },
                    );
                }
            }

            fields_out.push(MatrixStatsFieldResult {
                name: name.clone(),
                count: fm.n,
                mean,
                variance,
                skewness,
                kurtosis,
                covariance,
                correlation,
            });
        }
        MetricResult::MatrixStats(Box::new(MatrixStatsResult {
            doc_count: self.doc_count,
            fields: if self.doc_count == 0 {
                Vec::new()
            } else {
                fields_out
            },
        }))
    }

    fn estimated_bytes(&self) -> u64 {
        let fields_bytes: usize = self.spec.fields.iter().map(String::capacity).sum();
        (core::mem::size_of::<Self>()
            + self.field_moments.capacity() * core::mem::size_of::<FieldMoments>()
            + self.pair_moments.capacity() * core::mem::size_of::<PairMoments>()
            + fields_bytes) as u64
    }
}

/// Reduces a multi-valued document slice according to [`MatrixStatsMode`].
fn reduce_doc_values(values: &mut [f64], mode: MatrixStatsMode) -> Option<f64> {
    let mut finite_len = 0;
    for i in 0..values.len() {
        if values[i].is_finite() {
            values[finite_len] = values[i];
            finite_len += 1;
        }
    }
    let slice = &mut values[..finite_len];
    if slice.is_empty() {
        return None;
    }
    match mode {
        MatrixStatsMode::Avg => Some(slice.iter().sum::<f64>() / slice.len() as f64),
        MatrixStatsMode::Sum => Some(slice.iter().sum::<f64>()),
        MatrixStatsMode::Min => slice.iter().copied().reduce(f64::min),
        MatrixStatsMode::Max => slice.iter().copied().reduce(f64::max),
        MatrixStatsMode::Median => {
            slice.sort_by(f64::total_cmp);
            let mid = slice.len() / 2;
            if slice.len() % 2 == 1 {
                Some(slice[mid])
            } else {
                Some((slice[mid - 1] + slice[mid]) * 0.5)
            }
        }
    }
}

/// Reads all numeric Doc Values for one document into `buf` and reduces via `mode`.
fn read_reduced_numeric(
    dv: &ScopedDocValues<'_>,
    doc_id: u32,
    mode: MatrixStatsMode,
    buf: &mut Vec<f64>,
) -> QuorixResult<Option<f64>> {
    buf.clear();
    match dv.column_kind() {
        ColumnKind::NumericF64 => {
            let iter = dv
                .iter_doc_values_f64(doc_id)
                .map_err(|e| QuorixError::Internal {
                    reason: format!("matrix_stats f64 doc_values error: {e}"),
                    caused_by: None,
                })?;
            for v in iter {
                buf.push(v);
            }
        }
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            let iter = dv
                .iter_doc_values_i64(doc_id)
                .map_err(|e| QuorixError::Internal {
                    reason: format!("matrix_stats i64 doc_values error: {e}"),
                    caused_by: None,
                })?;
            for v in iter {
                buf.push(v as f64);
            }
        }
        ColumnKind::NumericU64 => {
            let iter = dv
                .iter_doc_values_u64(doc_id)
                .map_err(|e| QuorixError::Internal {
                    reason: format!("matrix_stats u64 doc_values error: {e}"),
                    caused_by: None,
                })?;
            for v in iter {
                buf.push(v as f64);
            }
        }
        ColumnKind::Boolean => {
            let iter = dv
                .iter_doc_values_bool(doc_id)
                .map_err(|e| QuorixError::Internal {
                    reason: format!("matrix_stats bool doc_values error: {e}"),
                    caused_by: None,
                })?;
            for v in iter {
                buf.push(if v { 1.0 } else { 0.0 });
            }
        }
        other => {
            return Err(QuorixError::IllegalArgument {
                reason: format!("matrix_stats requires numeric doc_values, found {other:?}"),
            });
        }
    }
    Ok(reduce_doc_values(buf, mode))
}

impl SegmentAggregator for MatrixStatsAccumulator {
    fn accumulate_batch(
        &mut self,
        base_doc: u32,
        mask: &SelectionMask,
        segment: &dyn SegmentReader,
        sec: &SecurityContext,
    ) -> QuorixResult<()> {
        let k = self.spec.fields.len();
        if k == 0 {
            return Ok(());
        }
        let dvs: Vec<Option<ScopedDocValues<'_>>> = self
            .spec
            .fields
            .iter()
            .map(|f| {
                segment
                    .field_id_by_name(f, sec)
                    .and_then(|id| segment.doc_values(id, sec))
            })
            .collect();
        let live = segment.effective_live_docs(sec);
        let mut row: Vec<Option<f64>> = vec![None; k];
        let mut scratch: Vec<f64> = Vec::with_capacity(8);

        let words = mask.as_words();
        for (wi, &word) in words.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let tz = w.trailing_zeros();
                let doc_offset = (wi * 64 + tz as usize) as u32;
                if doc_offset >= MICRO_BATCH_DOCS as u32 {
                    break;
                }
                let doc_id = base_doc + doc_offset;
                if live.is_live(doc_id) {
                    for (i, dv_opt) in dvs.iter().enumerate() {
                        let val = match dv_opt {
                            Some(dv) => {
                                read_reduced_numeric(dv, doc_id, self.spec.mode, &mut scratch)?
                            }
                            None => None,
                        };
                        row[i] =
                            val.or_else(|| self.spec.missing.get(&self.spec.fields[i]).copied());
                    }
                    self.push_doc(&row);
                }
                w &= w - 1;
            }
        }
        Ok(())
    }

    fn merge_from(&mut self, _other: &dyn SegmentAggregator) {
        // Multi-segment merges always call MetricAccumulator::merge directly in executor.rs.
    }

    fn estimated_bytes(&self) -> u64 {
        MetricAccumulator::estimated_bytes(self)
    }

    fn finalize_metric(&self) -> MetricResult {
        MetricAccumulator::finalize(self)
    }
}

#[cfg(test)]
mod hash_order_tests {
    use super::java_hash_map_order;

    fn listed(names: &[&str]) -> Vec<String> {
        let owned: Vec<String> = names.iter().map(|s| (*s).to_owned()).collect();
        java_hash_map_order(&owned)
            .into_iter()
            .map(|i| owned[i].clone())
            .collect()
    }

    #[test]
    fn fields_follow_java_hash_map_order() {
        assert_eq!(listed(&["val1", "val2", "val3"]), ["val3", "val2", "val1"]);
        assert_eq!(listed(&["a", "b", "zeta"]), ["zeta", "a", "b"]);
    }
}
