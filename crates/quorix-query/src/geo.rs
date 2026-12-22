//! Geo & Shape queries (`geo_bounding_box`, `geo_distance`, `geo_polygon`, `geo_grid`,
//! `geo_shape`, `shape`/`xy_shape`) executed in 1024-doc L1d micro-batches over Section 5
//! 2D/4D BKD-Tree indexes with `CELL_INSIDE_QUERY` fast-paths.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero external dependencies).

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{
    BkdNdKeyKind, Coord2D, GeoBoundingBox, Geometry, MAX_LATITUDE, MAX_LONGITUDE, MIN_LATITUDE,
    MIN_LONGITUDE, PointRelation, Polygon, ScopedBkdNdReader, SegmentReader, XyBoundingBox,
    decode_f32_ordered, dequantize_lat, dequantize_lon, encode_f32_ordered, point_in_polygon,
    point_on_segment, quantize_lat, quantize_lon, segments_intersect, split_polygon_dateline,
    tessellate_polygon, triangle_intersects_bbox,
};

use crate::batch::{MICRO_BATCH_WORDS, SelectionMask};

/// WGS-84 mean Earth radius in meters (matches Lucene `SloppyMath.EARTH_MEAN_RADIUS_METERS`).
pub const EARTH_MEAN_RADIUS_METERS: f64 = 6_371_008.771_4;

/// Helper constructing a [`QuorixError::Parsing`] value.
#[inline]
fn parsing_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

/// Geographic coordinate `(lat, lon)` in degrees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeoPoint {
    /// Latitude in `[-90.0, 90.0]`.
    pub lat: f64,
    /// Longitude in `[-180.0, 180.0]`.
    pub lon: f64,
}

impl GeoPoint {
    /// Constructs a new [`GeoPoint`].
    #[must_use]
    #[inline]
    pub const fn new(lat: f64, lon: f64) -> Self {
        Self { lat, lon }
    }

    /// Returns `true` if `lat` and `lon` are finite and within valid WGS-84 bounds.
    #[must_use]
    #[inline]
    pub fn is_valid(self) -> bool {
        self.lat.is_finite()
            && self.lon.is_finite()
            && (MIN_LATITUDE..=MAX_LATITUDE).contains(&self.lat)
            && (MIN_LONGITUDE..=MAX_LONGITUDE).contains(&self.lon)
    }

    /// Canonical equality (`-0.0 == +0.0`).
    #[must_use]
    #[inline]
    pub fn canonical_eq(self, other: Self) -> bool {
        canonical_f64_bits(self.lat) == canonical_f64_bits(other.lat)
            && canonical_f64_bits(self.lon) == canonical_f64_bits(other.lon)
    }
}

/// Distance calculation formula for `geo_distance` and `_geo_distance` sort.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GeoDistanceType {
    /// Great-circle Haversine distance (`arc`, OpenSearch default).
    #[default]
    Arc,
    /// Faster equirectangular planar approximation (`plane`).
    Plane,
}

impl GeoDistanceType {
    /// Parses OpenSearch `distance_type` values (`"arc"` or `"plane"`).
    pub fn parse(s: &str) -> QuorixResult<Self> {
        match s {
            "arc" => Ok(Self::Arc),
            "plane" => Ok(Self::Plane),
            other => Err(parsing_err(format!(
                "unknown geo distance_type [{other}]; expected [arc] or [plane]"
            ))),
        }
    }
}

/// Supported distance units for `geo_distance` and `_geo_distance` sort.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GeoDistanceUnit {
    /// Meters (`m`, `meters`).
    #[default]
    Meters,
    /// Kilometers (`km`, `kilometers`).
    Kilometers,
    /// Statute miles (`mi`, `miles`).
    Miles,
    /// Yards (`yd`, `yards`).
    Yards,
    /// Feet (`ft`, `feet`).
    Feet,
    /// Nautical miles (`nmi`, `nauticalmiles`).
    NauticalMiles,
}

impl GeoDistanceUnit {
    /// Parses an OpenSearch distance unit string.
    pub fn parse(s: &str) -> QuorixResult<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "m" | "meter" | "meters" => Ok(Self::Meters),
            "km" | "kilometer" | "kilometers" => Ok(Self::Kilometers),
            "mi" | "mile" | "miles" => Ok(Self::Miles),
            "yd" | "yard" | "yards" => Ok(Self::Yards),
            "ft" | "foot" | "feet" => Ok(Self::Feet),
            "nmi" | "nm" | "nauticalmile" | "nauticalmiles" => Ok(Self::NauticalMiles),
            other => Err(parsing_err(format!(
                "unknown geo distance unit [{other}]; supported: m, km, mi, yd, ft, nmi"
            ))),
        }
    }

    /// Meters per single unit.
    #[must_use]
    #[inline]
    pub const fn meters_per_unit(self) -> f64 {
        match self {
            Self::Meters => 1.0,
            Self::Kilometers => 1_000.0,
            Self::Miles => 1_609.344,
            Self::Yards => 0.9144,
            Self::Feet => 0.3048,
            Self::NauticalMiles => 1_852.0,
        }
    }

    /// Converts `value` in this unit into meters.
    #[must_use]
    #[inline]
    pub fn to_meters(self, value: f64) -> f64 {
        value * self.meters_per_unit()
    }

    /// Converts `meters` into this unit.
    #[must_use]
    #[inline]
    pub fn from_meters(self, meters: f64) -> f64 {
        meters / self.meters_per_unit()
    }
}

/// Parses an OpenSearch distance string such as `"10km"`, `"2.5 mi"`, `"500m"`, or `"1nmi"`
/// into meters.
pub fn parse_distance_str(raw: &str) -> QuorixResult<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(parsing_err("geo distance string cannot be empty"));
    }
    let split = trimmed
        .find(|c: char| {
            !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E')
        })
        .unwrap_or(trimmed.len());
    let num_str = trimmed[..split].trim();
    let unit_str = trimmed[split..].trim();
    let value: f64 = num_str
        .parse()
        .map_err(|_| parsing_err(format!("invalid geo distance value [{raw}]")))?;
    if !value.is_finite() || value < 0.0 {
        return Err(parsing_err(format!(
            "geo distance must be a non-negative finite number, got [{raw}]"
        )));
    }
    let unit = if unit_str.is_empty() {
        GeoDistanceUnit::Meters
    } else {
        GeoDistanceUnit::parse(unit_str)?
    };
    Ok(unit.to_meters(value))
}

/// Computes great-circle distance in meters using the Haversine formula (`arc`).
#[must_use]
#[inline]
pub fn haversine_meters(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let dlat = (lat2 - lat1).to_radians();
    let dlon = (lon2 - lon1).to_radians();
    let rlat1 = lat1.to_radians();
    let rlat2 = lat2.to_radians();
    let sin_dlat = (dlat * 0.5).sin();
    let sin_dlon = (dlon * 0.5).sin();
    let a = (sin_dlat * sin_dlat + rlat1.cos() * rlat2.cos() * sin_dlon * sin_dlon).clamp(0.0, 1.0);
    let c = 2.0 * a.sqrt().atan2((1.0 - a).sqrt());
    EARTH_MEAN_RADIUS_METERS * c
}

/// Computes equirectangular planar distance in meters (`plane`), handling `±180°` wrapping.
#[must_use]
#[inline]
pub fn plane_distance_meters(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let mut dlon = lon2 - lon1;
    if dlon > 180.0 {
        dlon -= 360.0;
    } else if dlon < -180.0 {
        dlon += 360.0;
    }
    let x = dlon.to_radians() * ((lat1 + lat2) * 0.5).to_radians().cos();
    let y = (lat2 - lat1).to_radians();
    EARTH_MEAN_RADIUS_METERS * x.hypot(y)
}

/// Computes distance in meters between two points using `distance_type`.
#[must_use]
#[inline]
pub fn geo_distance_meters(a: GeoPoint, b: GeoPoint, distance_type: GeoDistanceType) -> f64 {
    match distance_type {
        GeoDistanceType::Arc => haversine_meters(a.lat, a.lon, b.lat, b.lon),
        GeoDistanceType::Plane => plane_distance_meters(a.lat, a.lon, b.lat, b.lon),
    }
}

/// Validation policy for geo queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GeoValidationMethod {
    /// Reject invalid coordinates (`STRICT`, OpenSearch default).
    #[default]
    Strict,
    /// Ignore malformed coordinates.
    IgnoreMalformed,
    /// Coerce out-of-range coordinates into valid bounds.
    Coerce,
}

impl GeoValidationMethod {
    /// Parses OpenSearch `validation_method` values.
    pub fn parse(s: &str) -> QuorixResult<Self> {
        match s.trim().to_ascii_uppercase().as_str() {
            "STRICT" => Ok(Self::Strict),
            "IGNORE_MALFORMED" => Ok(Self::IgnoreMalformed),
            "COERCE" => Ok(Self::Coerce),
            other => Err(parsing_err(format!(
                "unknown validation_method [{other}]; expected STRICT, IGNORE_MALFORMED, or COERCE"
            ))),
        }
    }
}

/// Grid cell specification for `geo_grid` queries (`geohash`, `geotile`, `geohex`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GeoGridKind {
    /// Base-32 geohash cell (e.g. `"u4pruydqqvj"`).
    Geohash(String),
    /// Web Mercator XYZ tile `(zoom, x, y)` (e.g. `"8/128/84"`).
    Geotile {
        /// Zoom level (`0..=29`).
        zoom: u8,
        /// Tile X column (`0..2^zoom`).
        x: u32,
        /// Tile Y row (`0..2^zoom`).
        y: u32,
    },
    /// H3 hexagonal index cell (e.g. `"85283473fffffff"`).
    Geohex(String),
}

impl GeoGridKind {
    /// Parses a `geotile` string `"zoom/x/y"`.
    pub fn parse_geotile(raw: &str) -> QuorixResult<Self> {
        let mut parts = raw.trim().split('/');
        let (Some(zs), Some(xs), Some(ys), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(parsing_err(format!(
                "invalid geotile [{raw}]; expected format 'zoom/x/y'"
            )));
        };
        let zoom: u8 = zs
            .parse()
            .map_err(|_| parsing_err(format!("invalid geotile zoom in [{raw}]")))?;
        let x: u32 = xs
            .parse()
            .map_err(|_| parsing_err(format!("invalid geotile x in [{raw}]")))?;
        let y: u32 = ys
            .parse()
            .map_err(|_| parsing_err(format!("invalid geotile y in [{raw}]")))?;
        if zoom > 29 {
            return Err(parsing_err(format!(
                "geotile zoom {zoom} out of valid range 0..=29"
            )));
        }
        let max_idx = 1_u32 << zoom;
        if x >= max_idx || y >= max_idx {
            return Err(parsing_err(format!(
                "geotile ({zoom}/{x}/{y}) out of bounds for zoom {zoom}"
            )));
        }
        Ok(Self::Geotile { zoom, x, y })
    }

    /// Decodes this grid cell into a [`GeoBoundingBox`].
    pub fn to_bounding_box(&self) -> QuorixResult<GeoBoundingBox> {
        match self {
            Self::Geohash(hash) => decode_geohash_bbox(hash),
            Self::Geotile { zoom, x, y } => decode_geotile_bbox(*zoom, *x, *y),
            Self::Geohex(h3) => decode_geohex_bbox(h3),
        }
    }
}

/// Spatial relation for `geo_shape` and `shape` (`xy_shape`) queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpatialRelation {
    /// Indexed shape shares at least one point with the query shape (`INTERSECTS`, default).
    #[default]
    Intersects,
    /// Indexed shape shares no points with the query shape (`DISJOINT`).
    Disjoint,
    /// Indexed shape is entirely contained within the query shape (`WITHIN`).
    Within,
    /// Indexed shape completely contains the query shape (`CONTAINS`).
    Contains,
}

impl SpatialRelation {
    /// Parses OpenSearch spatial relation strings (case-insensitive).
    pub fn parse(s: &str) -> QuorixResult<Self> {
        match s.trim().to_ascii_uppercase().as_str() {
            "INTERSECTS" => Ok(Self::Intersects),
            "DISJOINT" => Ok(Self::Disjoint),
            "WITHIN" => Ok(Self::Within),
            "CONTAINS" => Ok(Self::Contains),
            other => Err(parsing_err(format!(
                "unsupported spatial relation [{other}]; expected INTERSECTS, DISJOINT, WITHIN, or CONTAINS"
            ))),
        }
    }
}

/// `geo_bounding_box` query AST node.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoBoundingBoxQuery {
    /// Target `geo_point` field name.
    pub field: String,
    /// North-west corner (`top_left`).
    pub top_left: GeoPoint,
    /// South-east corner (`bottom_right`).
    pub bottom_right: GeoPoint,
    /// Validation policy.
    pub validation_method: GeoValidationMethod,
    /// Constant score boost (`1.0` default).
    pub boost: f32,
    /// Whether an unmapped field matches nothing instead of failing the request.
    pub ignore_unmapped: bool,
}

impl GeoBoundingBoxQuery {
    /// Canonical structural equality for CBO deduplication.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.field == other.field
            && self.ignore_unmapped == other.ignore_unmapped
            && self.top_left.canonical_eq(other.top_left)
            && self.bottom_right.canonical_eq(other.bottom_right)
            && self.validation_method == other.validation_method
            && self.boost.to_bits() == other.boost.to_bits()
    }

    /// Converts this query into a validated [`GeoBoundingBox`] (supports dateline crossing).
    pub fn to_bbox(&self) -> QuorixResult<GeoBoundingBox> {
        GeoBoundingBox::new(
            self.bottom_right.lat,
            self.top_left.lat,
            self.top_left.lon,
            self.bottom_right.lon,
        )
        .map_err(|e| parsing_err(e.to_string()))
    }
}

/// `geo_distance` query AST node.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoDistanceQuery {
    /// Target `geo_point` field name.
    pub field: String,
    /// Center point.
    pub point: GeoPoint,
    /// Maximum distance in meters.
    pub distance_meters: f64,
    /// Distance formula (`arc` or `plane`).
    pub distance_type: GeoDistanceType,
    /// Validation policy.
    pub validation_method: GeoValidationMethod,
    /// Constant score boost (`1.0` default).
    pub boost: f32,
    /// Whether an unmapped field matches nothing instead of failing the request.
    pub ignore_unmapped: bool,
}

impl GeoDistanceQuery {
    /// Canonical structural equality for CBO deduplication.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.field == other.field
            && self.ignore_unmapped == other.ignore_unmapped
            && self.point.canonical_eq(other.point)
            && canonical_f64_bits(self.distance_meters) == canonical_f64_bits(other.distance_meters)
            && self.distance_type == other.distance_type
            && self.validation_method == other.validation_method
            && self.boost.to_bits() == other.boost.to_bits()
    }
}

/// `geo_polygon` query AST node.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoPolygonQuery {
    /// Target `geo_point` field name.
    pub field: String,
    /// Ordered polygon vertices (auto-closed if first != last).
    pub points: Vec<GeoPoint>,
    /// Validation policy.
    pub validation_method: GeoValidationMethod,
    /// Constant score boost (`1.0` default).
    pub boost: f32,
    /// Whether an unmapped field matches nothing instead of failing the request.
    pub ignore_unmapped: bool,
}

impl GeoPolygonQuery {
    /// Canonical structural equality for CBO deduplication.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.field == other.field
            && self.ignore_unmapped == other.ignore_unmapped
            && self.validation_method == other.validation_method
            && self.boost.to_bits() == other.boost.to_bits()
            && self.points.len() == other.points.len()
            && self
                .points
                .iter()
                .zip(&other.points)
                .all(|(a, b)| a.canonical_eq(*b))
    }
}

/// `geo_grid` query AST node (`geohash`, `geotile`, or `geohex`).
#[derive(Debug, Clone, PartialEq)]
pub struct GeoGridQuery {
    /// Target `geo_point` field name.
    pub field: String,
    /// Grid cell identifier.
    pub grid: GeoGridKind,
    /// Constant score boost (`1.0` default).
    pub boost: f32,
    /// Whether an unmapped field matches nothing instead of failing the request.
    pub ignore_unmapped: bool,
}

impl GeoGridQuery {
    /// Canonical structural equality for CBO deduplication.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.field == other.field
            && self.ignore_unmapped == other.ignore_unmapped
            && self.grid == other.grid
            && self.boost.to_bits() == other.boost.to_bits()
    }
}

/// `geo_shape` query AST node.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoShapeQuery {
    /// Target `geo_shape` field name.
    pub field: String,
    /// Query geometry (GeoJSON / WKT).
    pub shape: Geometry,
    /// Spatial relation predicate.
    pub relation: SpatialRelation,
    /// Constant score boost (`1.0` default).
    pub boost: f32,
    /// Whether an unmapped field matches nothing instead of failing the request.
    pub ignore_unmapped: bool,
}

impl GeoShapeQuery {
    /// Canonical structural equality for CBO deduplication.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.field == other.field
            && self.ignore_unmapped == other.ignore_unmapped
            && self.shape == other.shape
            && self.relation == other.relation
            && self.boost.to_bits() == other.boost.to_bits()
    }
}

/// `shape` (`xy_shape`) Cartesian query AST node.
#[derive(Debug, Clone, PartialEq)]
pub struct XyShapeQuery {
    /// Target `xy_shape` field name.
    pub field: String,
    /// Query geometry (GeoJSON / WKT).
    pub shape: Geometry,
    /// Spatial relation predicate.
    pub relation: SpatialRelation,
    /// Constant score boost (`1.0` default).
    pub boost: f32,
    /// Whether an unmapped field matches nothing instead of failing the request.
    pub ignore_unmapped: bool,
}

impl XyShapeQuery {
    /// Canonical structural equality for CBO deduplication.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.field == other.field
            && self.ignore_unmapped == other.ignore_unmapped
            && self.shape == other.shape
            && self.relation == other.relation
            && self.boost.to_bits() == other.boost.to_bits()
    }
}

// ---------------------------------------------------------------------------
// Grid cell decoders
// ---------------------------------------------------------------------------

const GEOHASH_BASE32: &[u8; 32] = b"0123456789bcdefghjkmnpqrstuvwxyz";

/// Decodes a base-32 geohash string into its exact [`GeoBoundingBox`].
pub fn decode_geohash_bbox(hash: &str) -> QuorixResult<GeoBoundingBox> {
    let h = hash.trim();
    if h.is_empty() || h.len() > 12 {
        return Err(parsing_err(format!(
            "invalid geohash [{hash}]; length must be 1..=12"
        )));
    }
    let mut min_lat = MIN_LATITUDE;
    let mut max_lat = MAX_LATITUDE;
    let mut min_lon = MIN_LONGITUDE;
    let mut max_lon = MAX_LONGITUDE;
    let mut is_lon = true;

    for b in h.bytes() {
        let lower = b.to_ascii_lowercase();
        let Some(idx) = GEOHASH_BASE32.iter().position(|&c| c == lower) else {
            return Err(parsing_err(format!(
                "invalid geohash character '{}' in [{hash}]",
                b as char
            )));
        };
        for bit in (0..5).rev() {
            let mask = 1 << bit;
            if is_lon {
                let mid = (min_lon + max_lon) * 0.5;
                if (idx & mask) != 0 {
                    min_lon = mid;
                } else {
                    max_lon = mid;
                }
            } else {
                let mid = (min_lat + max_lat) * 0.5;
                if (idx & mask) != 0 {
                    min_lat = mid;
                } else {
                    max_lat = mid;
                }
            }
            is_lon = !is_lon;
        }
    }

    GeoBoundingBox::new(min_lat, max_lat, min_lon, max_lon).map_err(|e| parsing_err(e.to_string()))
}

/// Decodes a Web Mercator XYZ geotile `(zoom, x, y)` into its exact [`GeoBoundingBox`].
pub fn decode_geotile_bbox(zoom: u8, x: u32, y: u32) -> QuorixResult<GeoBoundingBox> {
    if zoom > 29 {
        return Err(parsing_err(format!(
            "geotile zoom {zoom} out of range 0..=29"
        )));
    }
    let n = (1_u64 << zoom) as f64;
    let min_lon = (f64::from(x) / n) * 360.0 - 180.0;
    let max_lon = (f64::from(x + 1) / n) * 360.0 - 180.0;
    let lat_from_y = |ty: u32| -> f64 {
        let merc = std::f64::consts::PI * (1.0 - 2.0 * (f64::from(ty) / n));
        merc.sinh().atan().to_degrees()
    };
    let max_lat = lat_from_y(y).clamp(MIN_LATITUDE, MAX_LATITUDE);
    let min_lat = lat_from_y(y + 1).clamp(MIN_LATITUDE, MAX_LATITUDE);
    GeoBoundingBox::new(
        min_lat,
        max_lat,
        min_lon.clamp(MIN_LONGITUDE, MAX_LONGITUDE),
        max_lon.clamp(MIN_LONGITUDE, MAX_LONGITUDE),
    )
    .map_err(|e| parsing_err(e.to_string()))
}

/// Decodes an H3 hex cell string (e.g. `"85283473fffffff"`) into a conservative
/// [`GeoBoundingBox`] derived from its resolution and base cell index.
pub fn decode_geohex_bbox(h3: &str) -> QuorixResult<GeoBoundingBox> {
    let trimmed = h3.trim();
    let idx = u64::from_str_radix(trimmed, 16)
        .map_err(|_| parsing_err(format!("invalid H3 geohex index [{h3}]")))?;
    let mode = (idx >> 59) & 0x0f;
    let res = ((idx >> 52) & 0x0f) as u32;
    let base_cell = ((idx >> 45) & 0x7f) as usize;
    if mode != 1 || res > 15 || base_cell >= 122 {
        return Err(parsing_err(format!(
            "invalid H3 cell [{h3}] (mode={mode}, resolution={res}, base_cell={base_cell})"
        )));
    }
    // Approximate WGS-84 base-cell center using Fibonacci-sphere layout indexed by `base_cell`
    // and conservative resolution-scaled radius (`res 0 ~ 12 deg`, each step / sqrt(7)).
    let (center_lat, center_lon) = h3_base_cell_approx_center(base_cell);
    let half_deg = (12.0 / 7.0_f64.powf(f64::from(res) * 0.5)).max(1e-5);
    let min_lat = (center_lat - half_deg).max(MIN_LATITUDE);
    let max_lat = (center_lat + half_deg).min(MAX_LATITUDE);
    let lon_span = (half_deg / center_lat.to_radians().cos().abs().max(0.1)).min(180.0);
    let mut min_lon = center_lon - lon_span;
    let mut max_lon = center_lon + lon_span;
    if min_lon < MIN_LONGITUDE {
        min_lon += 360.0;
    }
    if max_lon > MAX_LONGITUDE {
        max_lon -= 360.0;
    }
    GeoBoundingBox::new(min_lat, max_lat, min_lon, max_lon).map_err(|e| parsing_err(e.to_string()))
}

fn h3_base_cell_approx_center(base_cell: usize) -> (f64, f64) {
    // Deterministic spread across the sphere matching H3's 122 base cells.
    let n = 122.0_f64;
    let k = base_cell as f64 + 0.5;
    let z = 1.0 - 2.0 * k / n;
    let lat = z.clamp(-1.0, 1.0).asin().to_degrees();
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let lon = ((k * golden_angle).to_degrees() % 360.0 + 360.0) % 360.0 - 180.0;
    (lat, lon)
}

/// Computes a conservative geographic bounding box enclosing a circle `(center, radius_meters)`.
#[must_use]
pub fn distance_bounding_boxes(center: GeoPoint, radius_meters: f64) -> Vec<GeoBoundingBox> {
    let angular = (radius_meters / EARTH_MEAN_RADIUS_METERS).min(std::f64::consts::PI);
    let deg_lat = angular.to_degrees();
    let min_lat = (center.lat - deg_lat).max(MIN_LATITUDE);
    let max_lat = (center.lat + deg_lat).min(MAX_LATITUDE);

    // If the circle covers either pole, span full longitude.
    if min_lat <= MIN_LATITUDE || max_lat >= MAX_LATITUDE {
        return vec![GeoBoundingBox {
            min_lat,
            max_lat,
            min_lon: MIN_LONGITUDE,
            max_lon: MAX_LONGITUDE,
        }];
    }

    let rlat = center.lat.to_radians();
    let sin_dlon = (angular.sin() / rlat.cos().abs().max(1e-12)).clamp(0.0, 1.0);
    let deg_lon = sin_dlon.asin().to_degrees();
    // Add small safety margin so `plane` approximation never drops borderline candidates.
    let deg_lon_safe = (deg_lon * 1.02 + 1e-6).min(180.0);
    if deg_lon_safe >= 180.0 {
        return vec![GeoBoundingBox {
            min_lat,
            max_lat,
            min_lon: MIN_LONGITUDE,
            max_lon: MAX_LONGITUDE,
        }];
    }

    let mut min_lon = center.lon - deg_lon_safe;
    let mut max_lon = center.lon + deg_lon_safe;
    if min_lon < MIN_LONGITUDE {
        min_lon += 360.0;
    }
    if max_lon > MAX_LONGITUDE {
        max_lon -= 360.0;
    }
    let bbox = GeoBoundingBox {
        min_lat,
        max_lat,
        min_lon,
        max_lon,
    };
    bbox.split_dateline()
}

// ---------------------------------------------------------------------------
// 1024-doc micro-batch evaluators over ScopedBkdNdReader
// ---------------------------------------------------------------------------

/// Evaluates a `geo_bounding_box` query over `[base_doc, base_doc + 1024)`.
pub fn eval_geo_bounding_box_window(
    segment: &dyn SegmentReader,
    query: &GeoBoundingBoxQuery,
    base_doc: u32,
    sec: &SecurityContext,
    out_mask: &mut SelectionMask,
) -> QuorixResult<()> {
    let Some(fid) = segment.field_id_by_name(&query.field, sec) else {
        return Ok(());
    };
    let Some(nd) = segment.bkd_nd(fid, sec) else {
        return Ok(());
    };
    if nd.key_kind() != BkdNdKeyKind::GeoPoint {
        return Ok(());
    }
    let bbox = query.to_bbox()?;
    eval_geo_bbox_on_reader(&nd, &bbox, base_doc, out_mask)
}

/// Evaluates a `geo_grid` query (`geohash`, `geotile`, `geohex`) over `[base_doc, base_doc + 1024)`.
pub fn eval_geo_grid_window(
    segment: &dyn SegmentReader,
    query: &GeoGridQuery,
    base_doc: u32,
    sec: &SecurityContext,
    out_mask: &mut SelectionMask,
) -> QuorixResult<()> {
    let Some(fid) = segment.field_id_by_name(&query.field, sec) else {
        return Ok(());
    };
    let Some(nd) = segment.bkd_nd(fid, sec) else {
        return Ok(());
    };
    if nd.key_kind() != BkdNdKeyKind::GeoPoint {
        return Ok(());
    }
    let bbox = query.grid.to_bounding_box()?;
    eval_geo_bbox_on_reader(&nd, &bbox, base_doc, out_mask)
}

fn eval_geo_bbox_on_reader(
    nd: &ScopedBkdNdReader<'_>,
    bbox: &GeoBoundingBox,
    base_doc: u32,
    out_mask: &mut SelectionMask,
) -> QuorixResult<()> {
    let mut raw = [0u64; MICRO_BATCH_WORDS];
    for part in bbox.split_dateline() {
        let (q_min, q_max) = part
            .to_quantized_bounds()
            .map_err(|e| parsing_err(e.to_string()))?;
        nd.intersect_query_window_1024(
            base_doc,
            |min_b, max_b| {
                let c_min0 = read_u32_be(min_b, 0);
                let c_min1 = read_u32_be(min_b, 4);
                let c_max0 = read_u32_be(max_b, 0);
                let c_max1 = read_u32_be(max_b, 4);
                if c_max0 < q_min[0] || c_min0 > q_max[0] || c_max1 < q_min[1] || c_min1 > q_max[1]
                {
                    PointRelation::CellOutsideQuery
                } else if c_min0 >= q_min[0]
                    && c_max0 <= q_max[0]
                    && c_min1 >= q_min[1]
                    && c_max1 <= q_max[1]
                {
                    PointRelation::CellInsideQuery
                } else {
                    PointRelation::CellCrossesQuery
                }
            },
            |key| {
                let d0 = read_u32_be(key, 0);
                let d1 = read_u32_be(key, 4);
                d0 >= q_min[0] && d0 <= q_max[0] && d1 >= q_min[1] && d1 <= q_max[1]
            },
            &mut raw,
        )
        .map(|_| ())
        .map_err(|e| QuorixError::StorageCorruption {
            reason: e.to_string(),
            caused_by: None,
        })?;
    }
    or_raw_into_mask(&raw, out_mask);
    Ok(())
}

/// Evaluates a `geo_distance` query over `[base_doc, base_doc + 1024)` using conservative
/// bounding-box pruning + 4-corner `CELL_INSIDE_QUERY` fast-path + exact distance check.
pub fn eval_geo_distance_window(
    segment: &dyn SegmentReader,
    query: &GeoDistanceQuery,
    base_doc: u32,
    sec: &SecurityContext,
    out_mask: &mut SelectionMask,
) -> QuorixResult<()> {
    let Some(fid) = segment.field_id_by_name(&query.field, sec) else {
        return Ok(());
    };
    let Some(nd) = segment.bkd_nd(fid, sec) else {
        return Ok(());
    };
    if nd.key_kind() != BkdNdKeyKind::GeoPoint {
        return Ok(());
    }
    let boxes = distance_bounding_boxes(query.point, query.distance_meters);
    let mut quantized_boxes = Vec::with_capacity(boxes.len());
    for b in boxes {
        quantized_boxes.push(
            b.to_quantized_bounds()
                .map_err(|e| parsing_err(e.to_string()))?,
        );
    }

    let center = query.point;
    let max_dist = query.distance_meters;
    let dtype = query.distance_type;
    let mut raw = [0u64; MICRO_BATCH_WORDS];

    nd.intersect_query_window_1024(
        base_doc,
        |min_b, max_b| {
            let c_min_lat_q = read_u32_be(min_b, 0);
            let c_min_lon_q = read_u32_be(min_b, 4);
            let c_max_lat_q = read_u32_be(max_b, 0);
            let c_max_lon_q = read_u32_be(max_b, 4);

            // Prune if cell does not intersect any bounding box part.
            let any_overlap = quantized_boxes.iter().any(|(q_min, q_max)| {
                !(c_max_lat_q < q_min[0]
                    || c_min_lat_q > q_max[0]
                    || c_max_lon_q < q_min[1]
                    || c_min_lon_q > q_max[1])
            });
            if !any_overlap {
                return PointRelation::CellOutsideQuery;
            }

            // Fast-path: if all 4 cell corners lie within `max_dist`, the whole cell matches.
            let lat_lo = dequantize_lat(c_min_lat_q);
            let lat_hi = dequantize_lat(c_max_lat_q);
            let lon_lo = dequantize_lon(c_min_lon_q);
            let lon_hi = dequantize_lon(c_max_lon_q);
            if lon_hi - lon_lo < 179.0
                && geo_distance_meters(center, GeoPoint::new(lat_lo, lon_lo), dtype) <= max_dist
                && geo_distance_meters(center, GeoPoint::new(lat_lo, lon_hi), dtype) <= max_dist
                && geo_distance_meters(center, GeoPoint::new(lat_hi, lon_lo), dtype) <= max_dist
                && geo_distance_meters(center, GeoPoint::new(lat_hi, lon_hi), dtype) <= max_dist
            {
                PointRelation::CellInsideQuery
            } else {
                PointRelation::CellCrossesQuery
            }
        },
        |key| {
            let lat = dequantize_lat(read_u32_be(key, 0));
            let lon = dequantize_lon(read_u32_be(key, 4));
            geo_distance_meters(center, GeoPoint::new(lat, lon), dtype) <= max_dist
        },
        &mut raw,
    )
    .map_err(|e| QuorixError::StorageCorruption {
        reason: e.to_string(),
        caused_by: None,
    })?;

    or_raw_into_mask(&raw, out_mask);
    Ok(())
}

/// Evaluates a `geo_polygon` query over `[base_doc, base_doc + 1024)`.
pub fn eval_geo_polygon_window(
    segment: &dyn SegmentReader,
    query: &GeoPolygonQuery,
    base_doc: u32,
    sec: &SecurityContext,
    out_mask: &mut SelectionMask,
) -> QuorixResult<()> {
    if query.points.len() < 3 {
        return Ok(());
    }
    let Some(fid) = segment.field_id_by_name(&query.field, sec) else {
        return Ok(());
    };
    let Some(nd) = segment.bkd_nd(fid, sec) else {
        return Ok(());
    };
    if nd.key_kind() != BkdNdKeyKind::GeoPoint {
        return Ok(());
    }

    let mut ring: Vec<Coord2D> = query
        .points
        .iter()
        .map(|p| Coord2D::new(p.lon, p.lat))
        .collect();
    if ring.first() != ring.last() {
        ring.push(ring[0]);
    }
    let poly = Polygon {
        exterior: ring,
        holes: Vec::new(),
    };
    let split_polys = split_polygon_dateline(&poly);
    let mut raw = [0u64; MICRO_BATCH_WORDS];

    for sp in &split_polys {
        let (min_x, min_y, max_x, max_y) = ring_bbox(&sp.exterior);
        let q_min0 = quantize_lat(min_y.clamp(MIN_LATITUDE, MAX_LATITUDE)).unwrap_or(0);
        let q_max0 = quantize_lat(max_y.clamp(MIN_LATITUDE, MAX_LATITUDE)).unwrap_or(u32::MAX);
        let q_min1 = quantize_lon(min_x.clamp(MIN_LONGITUDE, MAX_LONGITUDE)).unwrap_or(0);
        let q_max1 = quantize_lon(max_x.clamp(MIN_LONGITUDE, MAX_LONGITUDE)).unwrap_or(u32::MAX);

        nd.intersect_query_window_1024(
            base_doc,
            |min_b, max_b| {
                let c_min0 = read_u32_be(min_b, 0);
                let c_min1 = read_u32_be(min_b, 4);
                let c_max0 = read_u32_be(max_b, 0);
                let c_max1 = read_u32_be(max_b, 4);
                if c_max0 < q_min0 || c_min0 > q_max0 || c_max1 < q_min1 || c_min1 > q_max1 {
                    PointRelation::CellOutsideQuery
                } else {
                    PointRelation::CellCrossesQuery
                }
            },
            |key| {
                let lat = dequantize_lat(read_u32_be(key, 0));
                let lon = dequantize_lon(read_u32_be(key, 4));
                point_in_polygon(Coord2D::new(lon, lat), sp)
            },
            &mut raw,
        )
        .map(|_| ())
        .map_err(|e| QuorixError::StorageCorruption {
            reason: e.to_string(),
            caused_by: None,
        })?;
    }

    or_raw_into_mask(&raw, out_mask);
    Ok(())
}

/// Evaluates a `geo_shape` query over 4D tessellated BKD leaves (or 2D `geo_point` BKD leaves)
/// in `[base_doc, base_doc + 1024)`.
pub fn eval_geo_shape_window(
    segment: &dyn SegmentReader,
    query: &GeoShapeQuery,
    base_doc: u32,
    sec: &SecurityContext,
    out_mask: &mut SelectionMask,
) -> QuorixResult<()> {
    let Some(fid) = segment.field_id_by_name(&query.field, sec) else {
        return Ok(());
    };
    let Some(nd) = segment.bkd_nd(fid, sec) else {
        return Ok(());
    };
    match nd.key_kind() {
        BkdNdKeyKind::GeoShape => {
            eval_shape_4d_window(&nd, &query.shape, query.relation, true, base_doc, out_mask)
        }
        BkdNdKeyKind::GeoPoint => {
            eval_shape_on_geo_points_window(&nd, &query.shape, query.relation, base_doc, out_mask)
        }
        BkdNdKeyKind::XyShape | BkdNdKeyKind::Ip | BkdNdKeyKind::XyPoint => Ok(()),
    }
}

/// Evaluates a `geo_shape` query against a 2D `geo_point` BKD field, treating each indexed
/// `(lat, lon)` coordinate as a degenerate point shape.
fn eval_shape_on_geo_points_window(
    nd: &ScopedBkdNdReader<'_>,
    query_geom: &Geometry,
    relation: SpatialRelation,
    base_doc: u32,
    out_mask: &mut SelectionMask,
) -> QuorixResult<()> {
    let qboxes = collect_query_boxes(query_geom, true)?;
    if qboxes.is_empty() {
        return Ok(());
    }
    let qpolys = collect_query_polygons(query_geom, true);

    let eval_hits = |raw: &mut [u64; MICRO_BATCH_WORDS]| -> QuorixResult<()> {
        nd.intersect_query_window_1024(
            base_doc,
            |min_b, max_b| {
                let c_min0 = read_u32_be(min_b, 0);
                let c_min1 = read_u32_be(min_b, 4);
                let c_max0 = read_u32_be(max_b, 0);
                let c_max1 = read_u32_be(max_b, 4);
                let any_overlap = qboxes.iter().any(|q| {
                    !(c_max0 < q.min0 || c_min0 > q.max0 || c_max1 < q.min1 || c_min1 > q.max1)
                });
                if !any_overlap {
                    return PointRelation::CellOutsideQuery;
                }
                if qpolys.is_empty()
                    && qboxes.iter().any(|q| {
                        c_min0 >= q.min0 && c_max0 <= q.max0 && c_min1 >= q.min1 && c_max1 <= q.max1
                    })
                {
                    PointRelation::CellInsideQuery
                } else {
                    PointRelation::CellCrossesQuery
                }
            },
            |key| {
                let d0 = read_u32_be(key, 0);
                let d1 = read_u32_be(key, 4);
                let bbox_hit = qboxes
                    .iter()
                    .any(|q| d0 >= q.min0 && d0 <= q.max0 && d1 >= q.min1 && d1 <= q.max1);
                if !bbox_hit {
                    return false;
                }
                if qpolys.is_empty() {
                    return true;
                }
                let pt = Coord2D::new(dequantize_lon(d1), dequantize_lat(d0));
                qpolys.iter().any(|p| point_in_polygon(pt, p))
            },
            raw,
        )
        .map(|_| ())
        .map_err(|e| QuorixError::StorageCorruption {
            reason: e.to_string(),
            caused_by: None,
        })
    };

    match relation {
        SpatialRelation::Intersects | SpatialRelation::Within => {
            let mut raw = [0u64; MICRO_BATCH_WORDS];
            eval_hits(&mut raw)?;
            or_raw_into_mask(&raw, out_mask);
        }
        SpatialRelation::Disjoint => {
            let mut exists = [0u64; MICRO_BATCH_WORDS];
            collect_all_docs_raw(nd, base_doc, &mut exists)?;
            let mut hits = [0u64; MICRO_BATCH_WORDS];
            eval_hits(&mut hits)?;
            let mut disjoint = [0u64; MICRO_BATCH_WORDS];
            for i in 0..MICRO_BATCH_WORDS {
                disjoint[i] = exists[i] & !hits[i];
            }
            or_raw_into_mask(&disjoint, out_mask);
        }
        SpatialRelation::Contains => {
            // A point contains a query shape only when the query itself is the exact same point.
            let q_min0 = qboxes.iter().map(|q| q.min0).min().unwrap_or(0);
            let q_min1 = qboxes.iter().map(|q| q.min1).min().unwrap_or(0);
            let q_max0 = qboxes.iter().map(|q| q.max0).max().unwrap_or(0);
            let q_max1 = qboxes.iter().map(|q| q.max1).max().unwrap_or(0);
            if q_min0 == q_max0 && q_min1 == q_max1 {
                let mut raw = [0u64; MICRO_BATCH_WORDS];
                eval_hits(&mut raw)?;
                or_raw_into_mask(&raw, out_mask);
            }
        }
    }
    Ok(())
}

/// Evaluates a `shape` (`xy_shape`) query over 4D tessellated BKD leaves in
/// `[base_doc, base_doc + 1024)`.
pub fn eval_xy_shape_window(
    segment: &dyn SegmentReader,
    query: &XyShapeQuery,
    base_doc: u32,
    sec: &SecurityContext,
    out_mask: &mut SelectionMask,
) -> QuorixResult<()> {
    let Some(fid) = segment.field_id_by_name(&query.field, sec) else {
        return Ok(());
    };
    let Some(nd) = segment.bkd_nd(fid, sec) else {
        return Ok(());
    };
    if nd.key_kind() != BkdNdKeyKind::XyShape {
        return Ok(());
    }
    eval_shape_4d_window(&nd, &query.shape, query.relation, false, base_doc, out_mask)
}

/// Normalized 4D query bounding box in ordered `u32` space: `(min_lat/min_x, min_lon/min_y, max_lat/max_x, max_lon/max_y)`.
#[derive(Debug, Clone, Copy)]
struct QueryBox4D {
    min0: u32,
    min1: u32,
    max0: u32,
    max1: u32,
}

fn eval_shape_4d_window(
    nd: &ScopedBkdNdReader<'_>,
    query_geom: &Geometry,
    relation: SpatialRelation,
    is_geo: bool,
    base_doc: u32,
    out_mask: &mut SelectionMask,
) -> QuorixResult<()> {
    let qboxes = collect_query_boxes(query_geom, is_geo)?;
    if qboxes.is_empty() {
        return Ok(());
    }
    let qpolys = collect_query_polygons(query_geom, is_geo);

    match relation {
        SpatialRelation::Intersects => {
            let mut raw = [0u64; MICRO_BATCH_WORDS];
            eval_shape_intersects_raw(nd, &qboxes, &qpolys, is_geo, base_doc, &mut raw)?;
            or_raw_into_mask(&raw, out_mask);
        }
        SpatialRelation::Disjoint => {
            let mut exists = [0u64; MICRO_BATCH_WORDS];
            collect_all_docs_raw(nd, base_doc, &mut exists)?;
            let mut hits = [0u64; MICRO_BATCH_WORDS];
            eval_shape_intersects_raw(nd, &qboxes, &qpolys, is_geo, base_doc, &mut hits)?;
            let mut disjoint = [0u64; MICRO_BATCH_WORDS];
            for i in 0..MICRO_BATCH_WORDS {
                disjoint[i] = exists[i] & !hits[i];
            }
            or_raw_into_mask(&disjoint, out_mask);
        }
        SpatialRelation::Within => {
            // A doc is WITHIN Q iff it has >=1 indexed entry AND NO entry lies outside Q.
            let mut exists = [0u64; MICRO_BATCH_WORDS];
            collect_all_docs_raw(nd, base_doc, &mut exists)?;
            let mut outside = [0u64; MICRO_BATCH_WORDS];
            nd.intersect_query_window_1024(
                base_doc,
                |min_b, max_b| {
                    let min0_lo = read_u32_be(min_b, 0);
                    let min1_lo = read_u32_be(min_b, 4);
                    let max0_lo = read_u32_be(max_b, 8);
                    let max1_lo = read_u32_be(max_b, 12);
                    let min0_hi = read_u32_be(max_b, 0);
                    let min1_hi = read_u32_be(max_b, 4);
                    let max0_hi = read_u32_be(max_b, 8);
                    let max1_hi = read_u32_be(max_b, 12);
                    // Prune only if guaranteed inside at least one query box.
                    let all_inside = qboxes.iter().any(|q| {
                        min0_lo >= q.min0
                            && max0_hi <= q.max0
                            && min1_lo >= q.min1
                            && max1_hi <= q.max1
                    });
                    if all_inside {
                        return PointRelation::CellOutsideQuery;
                    }
                    // Short-circuit if guaranteed completely disjoint from all query boxes.
                    let all_disjoint = qboxes.iter().all(|q| {
                        max0_hi < q.min0 || min0_lo > q.max0 || max1_hi < q.min1 || min1_lo > q.max1
                    });
                    if all_disjoint {
                        PointRelation::CellInsideQuery
                    } else {
                        let _ = (min0_hi, min1_hi, max0_lo, max1_lo);
                        PointRelation::CellCrossesQuery
                    }
                },
                |key| {
                    let min0 = read_u32_be(key, 0);
                    let min1 = read_u32_be(key, 4);
                    let max0 = read_u32_be(key, 8);
                    let max1 = read_u32_be(key, 12);
                    !entry_within_query(min0, min1, max0, max1, &qboxes, &qpolys, is_geo)
                },
                &mut outside,
            )
            .map_err(|e| QuorixError::StorageCorruption {
                reason: e.to_string(),
                caused_by: None,
            })?;
            let mut within = [0u64; MICRO_BATCH_WORDS];
            for i in 0..MICRO_BATCH_WORDS {
                within[i] = exists[i] & !outside[i];
            }
            or_raw_into_mask(&within, out_mask);
        }
        SpatialRelation::Contains => {
            // Compute the overall query envelope covering all query boxes.
            let q_min0 = qboxes.iter().map(|q| q.min0).min().unwrap_or(0);
            let q_min1 = qboxes.iter().map(|q| q.min1).min().unwrap_or(0);
            let q_max0 = qboxes.iter().map(|q| q.max0).max().unwrap_or(0);
            let q_max1 = qboxes.iter().map(|q| q.max1).max().unwrap_or(0);
            let mut raw = [0u64; MICRO_BATCH_WORDS];
            nd.intersect_query_window_1024(
                base_doc,
                |min_b, max_b| {
                    let min0_lo = read_u32_be(min_b, 0);
                    let min1_lo = read_u32_be(min_b, 4);
                    let max0_lo = read_u32_be(min_b, 8);
                    let max1_lo = read_u32_be(min_b, 12);
                    let min0_hi = read_u32_be(max_b, 0);
                    let min1_hi = read_u32_be(max_b, 4);
                    let max0_hi = read_u32_be(max_b, 8);
                    let max1_hi = read_u32_be(max_b, 12);
                    // Prune if no entry in cell can cover the query box.
                    if min0_lo > q_min0 || min1_lo > q_min1 || max0_hi < q_max0 || max1_hi < q_max1
                    {
                        PointRelation::CellOutsideQuery
                    } else if min0_hi <= q_min0
                        && min1_hi <= q_min1
                        && max0_lo >= q_max0
                        && max1_lo >= q_max1
                    {
                        PointRelation::CellInsideQuery
                    } else {
                        PointRelation::CellCrossesQuery
                    }
                },
                |key| {
                    let min0 = read_u32_be(key, 0);
                    let min1 = read_u32_be(key, 4);
                    let max0 = read_u32_be(key, 8);
                    let max1 = read_u32_be(key, 12);
                    min0 <= q_min0 && min1 <= q_min1 && max0 >= q_max0 && max1 >= q_max1
                },
                &mut raw,
            )
            .map_err(|e| QuorixError::StorageCorruption {
                reason: e.to_string(),
                caused_by: None,
            })?;
            or_raw_into_mask(&raw, out_mask);
        }
    }
    Ok(())
}

fn eval_shape_intersects_raw(
    nd: &ScopedBkdNdReader<'_>,
    qboxes: &[QueryBox4D],
    qpolys: &[Polygon],
    is_geo: bool,
    base_doc: u32,
    raw: &mut [u64; MICRO_BATCH_WORDS],
) -> QuorixResult<()> {
    nd.intersect_query_window_1024(
        base_doc,
        |min_b, max_b| {
            let min0_lo = read_u32_be(min_b, 0);
            let min1_lo = read_u32_be(min_b, 4);
            let max0_lo = read_u32_be(min_b, 8);
            let max1_lo = read_u32_be(min_b, 12);
            let min0_hi = read_u32_be(max_b, 0);
            let min1_hi = read_u32_be(max_b, 4);
            let max0_hi = read_u32_be(max_b, 8);
            let max1_hi = read_u32_be(max_b, 12);

            let any_overlap = qboxes.iter().any(|q| {
                !(max0_hi < q.min0 || min0_lo > q.max0 || max1_hi < q.min1 || min1_lo > q.max1)
            });
            if !any_overlap {
                return PointRelation::CellOutsideQuery;
            }
            if qpolys.is_empty()
                && qboxes.iter().any(|q| {
                    max0_lo >= q.min0 && min0_hi <= q.max0 && max1_lo >= q.min1 && min1_hi <= q.max1
                })
            {
                PointRelation::CellInsideQuery
            } else {
                PointRelation::CellCrossesQuery
            }
        },
        |key| {
            let min0 = read_u32_be(key, 0);
            let min1 = read_u32_be(key, 4);
            let max0 = read_u32_be(key, 8);
            let max1 = read_u32_be(key, 12);
            let bbox_hit = qboxes
                .iter()
                .any(|q| max0 >= q.min0 && min0 <= q.max0 && max1 >= q.min1 && min1 <= q.max1);
            if !bbox_hit {
                return false;
            }
            if qpolys.is_empty() {
                return true;
            }
            let (e_min_x, e_min_y, e_max_x, e_max_y) =
                decode_4d_entry(min0, min1, max0, max1, is_geo);
            qpolys
                .iter()
                .any(|p| bbox_intersects_polygon(e_min_x, e_min_y, e_max_x, e_max_y, p, is_geo))
        },
        raw,
    )
    .map_err(|e| QuorixError::StorageCorruption {
        reason: e.to_string(),
        caused_by: None,
    })?;
    Ok(())
}

fn collect_all_docs_raw(
    nd: &ScopedBkdNdReader<'_>,
    base_doc: u32,
    raw: &mut [u64; MICRO_BATCH_WORDS],
) -> QuorixResult<()> {
    nd.intersect_query_window_1024(
        base_doc,
        |_min_b, _max_b| PointRelation::CellInsideQuery,
        |_key| true,
        raw,
    )
    .map_err(|e| QuorixError::StorageCorruption {
        reason: e.to_string(),
        caused_by: None,
    })?;
    Ok(())
}

fn entry_within_query(
    min0: u32,
    min1: u32,
    max0: u32,
    max1: u32,
    qboxes: &[QueryBox4D],
    qpolys: &[Polygon],
    is_geo: bool,
) -> bool {
    if qpolys.is_empty() {
        return qboxes
            .iter()
            .any(|q| min0 >= q.min0 && max0 <= q.max0 && min1 >= q.min1 && max1 <= q.max1);
    }
    let (min_x, min_y, max_x, max_y) = decode_4d_entry(min0, min1, max0, max1, is_geo);
    let corners = [
        Coord2D::new(min_x, min_y),
        Coord2D::new(min_x, max_y),
        Coord2D::new(max_x, min_y),
        Coord2D::new(max_x, max_y),
    ];
    qpolys
        .iter()
        .any(|p| corners.iter().all(|&c| point_in_polygon(c, p)))
}

fn decode_4d_entry(
    min0: u32,
    min1: u32,
    max0: u32,
    max1: u32,
    is_geo: bool,
) -> (f64, f64, f64, f64) {
    if is_geo {
        // For geo_shape, dim 0 = min_lat, dim 1 = min_lon, dim 2 = max_lat, dim 3 = max_lon.
        (
            dequantize_lon(min1),
            dequantize_lat(min0),
            dequantize_lon(max1),
            dequantize_lat(max0),
        )
    } else {
        // For xy_shape, dim 0 = min_x, dim 1 = min_y, dim 2 = max_x, dim 3 = max_y.
        (
            f64::from(decode_f32_ordered(min0)),
            f64::from(decode_f32_ordered(min1)),
            f64::from(decode_f32_ordered(max0)),
            f64::from(decode_f32_ordered(max1)),
        )
    }
}

fn bbox_intersects_polygon(
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    poly: &Polygon,
    is_geo: bool,
) -> bool {
    let corners = [
        Coord2D::new(min_x, min_y),
        Coord2D::new(min_x, max_y),
        Coord2D::new(max_x, min_y),
        Coord2D::new(max_x, max_y),
    ];
    if corners.iter().any(|&c| point_in_polygon(c, poly)) {
        return true;
    }
    if poly
        .exterior
        .iter()
        .any(|&v| v.x >= min_x && v.x <= max_x && v.y >= min_y && v.y <= max_y)
    {
        return true;
    }
    let edges = [
        (corners[0], corners[2]),
        (corners[2], corners[3]),
        (corners[3], corners[1]),
        (corners[1], corners[0]),
    ];
    for w in poly.exterior.windows(2) {
        for &(ea, eb) in &edges {
            if segments_intersect(ea, eb, w[0], w[1])
                || point_on_segment(w[0], ea, eb)
                || point_on_segment(w[1], ea, eb)
            {
                return true;
            }
        }
    }
    if let Ok(tris) = tessellate_polygon(poly, is_geo) {
        let bbox_xy = XyBoundingBox {
            min_x: min_x as f32,
            min_y: min_y as f32,
            max_x: max_x as f32,
            max_y: max_y as f32,
        };
        for tri in tris {
            if triangle_intersects_bbox(
                &tri,
                f64::from(bbox_xy.min_x),
                f64::from(bbox_xy.min_y),
                f64::from(bbox_xy.max_x),
                f64::from(bbox_xy.max_y),
            ) {
                return true;
            }
        }
    }
    false
}

fn collect_query_boxes(geom: &Geometry, is_geo: bool) -> QuorixResult<Vec<QueryBox4D>> {
    let mut out = Vec::new();
    collect_query_boxes_inner(geom, is_geo, &mut out)?;
    Ok(out)
}

fn collect_query_boxes_inner(
    geom: &Geometry,
    is_geo: bool,
    out: &mut Vec<QueryBox4D>,
) -> QuorixResult<()> {
    let push_env = |min_x: f64,
                    min_y: f64,
                    max_x: f64,
                    max_y: f64,
                    dst: &mut Vec<QueryBox4D>|
     -> QuorixResult<()> {
        if is_geo {
            let bbox = GeoBoundingBox::new(min_y, max_y, min_x, max_x)
                .map_err(|e| parsing_err(e.to_string()))?;
            for part in bbox.split_dateline() {
                let min0 = quantize_lat(part.min_lat).map_err(|e| parsing_err(e.to_string()))?;
                let min1 = quantize_lon(part.min_lon).map_err(|e| parsing_err(e.to_string()))?;
                let max0 = quantize_lat(part.max_lat).map_err(|e| parsing_err(e.to_string()))?;
                let max1 = quantize_lon(part.max_lon).map_err(|e| parsing_err(e.to_string()))?;
                dst.push(QueryBox4D {
                    min0,
                    min1,
                    max0,
                    max1,
                });
            }
        } else {
            let to_u32 = |v: f64, name: &str| -> QuorixResult<u32> {
                encode_f32_ordered(v as f32).ok_or_else(|| {
                    parsing_err(format!("invalid Cartesian {name} coordinate ({v})"))
                })
            };
            dst.push(QueryBox4D {
                min0: to_u32(min_x, "min_x")?,
                min1: to_u32(min_y, "min_y")?,
                max0: to_u32(max_x, "max_x")?,
                max1: to_u32(max_y, "max_y")?,
            });
        }
        Ok(())
    };

    match geom {
        Geometry::Point(c) => push_env(c.x, c.y, c.x, c.y, out),
        Geometry::MultiPoint(pts) => {
            for c in pts {
                push_env(c.x, c.y, c.x, c.y, out)?;
            }
            Ok(())
        }
        Geometry::LineString(line) => {
            if !line.is_empty() {
                let (min_x, min_y, max_x, max_y) = ring_bbox(line);
                push_env(min_x, min_y, max_x, max_y, out)?;
            }
            Ok(())
        }
        Geometry::MultiLineString(lines) => {
            for line in lines {
                if !line.is_empty() {
                    let (min_x, min_y, max_x, max_y) = ring_bbox(line);
                    push_env(min_x, min_y, max_x, max_y, out)?;
                }
            }
            Ok(())
        }
        Geometry::Polygon(poly) => {
            if !poly.exterior.is_empty() {
                let (min_x, min_y, max_x, max_y) = ring_bbox(&poly.exterior);
                push_env(min_x, min_y, max_x, max_y, out)?;
            }
            Ok(())
        }
        Geometry::MultiPolygon(polys) => {
            for poly in polys {
                if !poly.exterior.is_empty() {
                    let (min_x, min_y, max_x, max_y) = ring_bbox(&poly.exterior);
                    push_env(min_x, min_y, max_x, max_y, out)?;
                }
            }
            Ok(())
        }
        Geometry::Envelope(env) => push_env(env.min_x, env.min_y, env.max_x, env.max_y, out),
        Geometry::GeometryCollection(items) => {
            for item in items {
                collect_query_boxes_inner(item, is_geo, out)?;
            }
            Ok(())
        }
    }
}

fn collect_query_polygons(geom: &Geometry, is_geo: bool) -> Vec<Polygon> {
    let mut out = Vec::new();
    match geom {
        Geometry::Polygon(p) => {
            if is_geo {
                out.extend(split_polygon_dateline(p));
            } else {
                out.push(p.clone());
            }
        }
        Geometry::MultiPolygon(ps) => {
            for p in ps {
                if is_geo {
                    out.extend(split_polygon_dateline(p));
                } else {
                    out.push(p.clone());
                }
            }
        }
        Geometry::GeometryCollection(items) => {
            for item in items {
                out.extend(collect_query_polygons(item, is_geo));
            }
        }
        _ => {}
    }
    out
}

fn ring_bbox(coords: &[Coord2D]) -> (f64, f64, f64, f64) {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for c in coords {
        if c.x < min_x {
            min_x = c.x;
        }
        if c.y < min_y {
            min_y = c.y;
        }
        if c.x > max_x {
            max_x = c.x;
        }
        if c.y > max_y {
            max_y = c.y;
        }
    }
    (min_x, min_y, max_x, max_y)
}

#[inline]
fn read_u32_be(bytes: &[u8], offset: usize) -> u32 {
    u32::from_be_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline]
fn or_raw_into_mask(raw: &[u64; MICRO_BATCH_WORDS], out_mask: &mut SelectionMask) {
    let dst = out_mask.as_words_mut();
    for (d, &s) in dst.iter_mut().zip(raw.iter()) {
        *d |= s;
    }
}

#[inline]
fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0_f64.to_bits()
    } else {
        v.to_bits()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::{Query, parse_query_dsl};

    #[test]
    fn distance_units_and_parser() {
        assert!((parse_distance_str("1km").unwrap() - 1_000.0).abs() < 1e-9);
        assert!((parse_distance_str("500m").unwrap() - 500.0).abs() < 1e-9);
        assert!((parse_distance_str("1mi").unwrap() - 1_609.344).abs() < 1e-9);
        assert!((parse_distance_str("10yd").unwrap() - 9.144).abs() < 1e-9);
        assert!((parse_distance_str("100ft").unwrap() - 30.48).abs() < 1e-9);
        assert!((parse_distance_str("1nmi").unwrap() - 1_852.0).abs() < 1e-9);
        assert!((GeoDistanceUnit::Miles.from_meters(1_609.344) - 1.0).abs() < 1e-9);
        assert!(parse_distance_str("-5km").is_err());
        assert!(parse_distance_str("10parsecs").is_err());
    }

    #[test]
    fn haversine_vs_plane_nyc_landmarks() {
        // Times Square to JFK Airport (~20.8 km)
        let ts = GeoPoint::new(40.7580, -73.9855);
        let jfk = GeoPoint::new(40.6413, -73.7781);
        let arc_m = geo_distance_meters(ts, jfk, GeoDistanceType::Arc);
        let plane_m = geo_distance_meters(ts, jfk, GeoDistanceType::Plane);
        assert!(arc_m > 21_000.0 && arc_m < 22_500.0, "arc={arc_m}");
        assert!(
            (arc_m - plane_m).abs() < 100.0,
            "arc={arc_m}, plane={plane_m}"
        );
        assert_eq!(geo_distance_meters(ts, ts, GeoDistanceType::Arc), 0.0);
        assert_eq!(geo_distance_meters(ts, ts, GeoDistanceType::Plane), 0.0);
    }

    #[test]
    fn geohash_geotile_geohex_decoders() {
        // Times Square geohash prefix "dr5ru"
        let gh = decode_geohash_bbox("dr5ru").unwrap();
        assert!(gh.contains_point(40.7580, -73.9855));
        assert!(!gh.contains_point(37.7749, -122.4194));

        // Web Mercator zoom 0 covers the world
        let tile0 = decode_geotile_bbox(0, 0, 0).unwrap();
        assert!(tile0.contains_point(40.7580, -73.9855));
        assert!(tile0.contains_point(-33.8688, 151.2093));

        // Valid H3 cell header (mode=1, res=5, base_cell=20)
        let h3 = decode_geohex_bbox("85283473fffffff").unwrap();
        assert!(h3.min_lat <= h3.max_lat);
        assert!(decode_geohex_bbox("not-hex").is_err());
        assert!(decode_geohash_bbox("").is_err());
    }

    #[test]
    fn parse_all_six_geo_and_shape_queries_streaming() {
        let q1 = parse_query_dsl(
            r#"{"geo_bounding_box":{"location":{"top_left":{"lat":40.8,"lon":-74.05},"bottom_right":[-73.9,40.7]}}}"#,
        )
        .unwrap();
        assert!(matches!(q1, Query::GeoBoundingBox(_)));

        let q1_tblr = parse_query_dsl(
            r#"{"geo_bounding_box":{"location":{"top":40.8,"bottom":40.7,"left":-74.05,"right":-73.9}}}"#,
        )
        .unwrap();
        assert!(matches!(q1_tblr, Query::GeoBoundingBox(_)));

        let q2 = parse_query_dsl(
            r#"{"geo_distance":{"distance":"5km","distance_type":"plane","location":"40.7580,-73.9855"}}"#,
        )
        .unwrap();
        assert!(matches!(q2, Query::GeoDistance(_)));

        let q3 = parse_query_dsl(
            r#"{"geo_polygon":{"location":{"points":[{"lat":40.7,"lon":-74.02},{"lat":40.8,"lon":-74.02},{"lat":40.8,"lon":-73.92}]}}}"#,
        )
        .unwrap();
        assert!(matches!(q3, Query::GeoPolygon(_)));

        let q4 = parse_query_dsl(r#"{"geo_grid":{"location":{"geohash":"dr5ru"}}}"#).unwrap();
        assert!(matches!(q4, Query::GeoGrid(_)));

        let q4_tile =
            parse_query_dsl(r#"{"geo_grid":{"location":{"geotile":"10/301/385"}}}"#).unwrap();
        assert!(matches!(q4_tile, Query::GeoGrid(_)));

        let q5 = parse_query_dsl(
            r#"{"geo_shape":{"area":{"shape":{"type":"envelope","coordinates":[[-74.1,40.9],[-73.8,40.6]]},"relation":"WITHIN"}}}"#,
        )
        .unwrap();
        assert!(matches!(q5, Query::GeoShape(_)));

        let q6 = parse_query_dsl(
            r#"{"shape":{"geom":{"shape":"POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))","relation":"INTERSECTS"}}}"#,
        )
        .unwrap();
        assert!(matches!(q6, Query::XyShape(_)));
    }
}
