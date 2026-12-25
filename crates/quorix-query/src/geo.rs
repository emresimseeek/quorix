//! Geo & Shape queries (`geo_bounding_box`, `geo_distance`, `geo_polygon`, `geo_grid`,
//! `geo_shape`, `shape`/`xy_shape`) executed in 1024-doc L1d micro-batches over Section 5
//! 2D/4D BKD-Tree indexes with `CELL_INSIDE_QUERY` fast-paths.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero external dependencies).

use std::str::FromStr;

use quorix_common::{BitsetView as _, FixedBitset, QuorixError, QuorixResult, SecurityContext};
use quorix_index::lucene_shape::{
    CellRelation, Coder, Part, Relation, ShapeSpec, Tri, decode_triangle, parts_of_stored,
    triangles_of,
};
use quorix_index::{
    BkdNdKeyKind, Coord2D, GeoBoundingBox, MAX_LATITUDE, MAX_LONGITUDE, MIN_LATITUDE,
    MIN_LONGITUDE, PointRelation, Polygon, ScopedBkdNdReader, SegmentReader, decode_f32_ordered,
    dequantize_lat, dequantize_lon, encode_f32_ordered, point_in_polygon, quantize_lat,
    quantize_lon,
};

use crate::batch::{MICRO_BATCH_WORDS, SelectionMask};

/// WGS-84 mean Earth radius in meters (matches Lucene `SloppyMath.EARTH_MEAN_RADIUS_METERS`).
pub use quorix_common::geo::EARTH_MEAN_RADIUS_METERS;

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
            other => Err(QuorixError::IllegalArgument {
                reason: format!("No geo distance for [{other}]"),
            }),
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
            other => Err(QuorixError::IllegalArgument {
                reason: format!("No distance unit match [{other}]"),
            }),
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
/// into meters, using [`GeoDistanceUnit::Meters`] when no unit suffix is present.
pub fn parse_distance_str(raw: &str) -> QuorixResult<f64> {
    parse_distance_str_with_unit(raw, GeoDistanceUnit::Meters)
}

/// Parses an OpenSearch distance string into meters, falling back to `default_unit` when no unit
/// suffix is present.
pub fn parse_distance_str_with_unit(raw: &str, default_unit: GeoDistanceUnit) -> QuorixResult<f64> {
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
    let value: f64 = num_str.parse().map_err(|_| QuorixError::Typed {
        status: 400,
        error_type: "number_format_exception".to_owned(),
        reason: format!("For input string: \"{raw}\""),
        caused_by: None,
    })?;
    if !value.is_finite() || value < 0.0 {
        return Err(QuorixError::IllegalArgument {
            reason: if value < 0.0 {
                "distance must be greater than zero".to_owned()
            } else {
                format!("geo distance must be a non-negative finite number, got [{raw}]")
            },
        });
    }
    let unit = if unit_str.is_empty() {
        default_unit
    } else {
        GeoDistanceUnit::parse(unit_str)?
    };
    Ok(unit.to_meters(value))
}

/// Computes great-circle distance in meters matching Lucene `SloppyMath.haversinMeters` (`arc`).
#[must_use]
#[inline]
pub fn haversine_meters(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    quorix_common::geo::haversin_meters(lat1, lon1, lat2, lon2)
}

/// Computes equirectangular planar distance in meters matching OpenSearch `GeoUtils.planeDistance` (`plane`).
#[must_use]
#[inline]
pub fn plane_distance_meters(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    quorix_common::geo::plane_distance_meters(lat1, lon1, lat2, lon2)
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
        let trimmed = s.trim();
        match trimmed.to_ascii_uppercase().as_str() {
            "STRICT" => Ok(Self::Strict),
            "IGNORE_MALFORMED" => Ok(Self::IgnoreMalformed),
            "COERCE" => Ok(Self::Coerce),
            _ => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "operator needs to be either [COERCE, IGNORE_MALFORMED, STRICT], but not [{trimmed}]"
                ),
            }),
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
}

fn format_bkd_coord_error(err: quorix_index::BkdError) -> String {
    match err {
        quorix_index::BkdError::InvalidCoordinate { reason } => {
            // Match Lucene `GeoUtils` formatting used by OpenSearch `LatLonPoint.newBoxQuery`.
            if let Some(rest) = reason.strip_prefix("latitude ")
                && let Some((val, _)) = rest.split_once(" out of range")
                && let Ok(num) = val.parse::<f64>()
            {
                format!(
                    "invalid latitude {}; must be between -90.0 and 90.0",
                    quorix_painless::stdlib_math::java_double_to_string(num)
                )
            } else if let Some(rest) = reason.strip_prefix("longitude ")
                && let Some((val, _)) = rest.split_once(" out of range")
                && let Ok(num) = val.parse::<f64>()
            {
                format!(
                    "invalid longitude {}; must be between -180.0 and 180.0",
                    quorix_painless::stdlib_math::java_double_to_string(num)
                )
            } else {
                reason
            }
        }
        other => other.to_string(),
    }
}

impl GeoBoundingBoxQuery {
    /// Converts this query into a validated [`GeoBoundingBox`] (supports dateline crossing).
    pub fn to_bbox(&self) -> QuorixResult<GeoBoundingBox> {
        GeoBoundingBox::new(
            self.bottom_right.lat,
            self.top_left.lat,
            self.top_left.lon,
            self.bottom_right.lon,
        )
        .map_err(|e| parsing_err(format_bkd_coord_error(e)))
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
    /// Query shape: parts, or a pre-indexed shape to fetch.
    pub shape: ShapeSpec,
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
    /// Query shape: parts, or a pre-indexed shape to fetch.
    pub shape: ShapeSpec,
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

/// Encodes `(lat, lon)` into its 15-hex-digit H3 cell index (`mode=1`, `resolution=precision`
/// in `0..=15`) matching OpenSearch `geohex_grid`.
pub fn encode_geohex(lat: f64, lon: f64, precision: u8) -> QuorixResult<String> {
    if precision > 15 {
        return Err(QuorixError::IllegalArgument {
            reason: format!("geohex precision must be in 0..=15, got {precision}"),
        });
    }
    let resolution =
        h3o::Resolution::try_from(precision).map_err(|err| QuorixError::IllegalArgument {
            reason: format!("geohex precision must be in 0..=15, got {precision}: {err}"),
        })?;
    let lat_lng = h3o::LatLng::new(lat, lon).map_err(|err| QuorixError::IllegalArgument {
        reason: format!("invalid geo_point ({lat}, {lon}): {err}"),
    })?;
    Ok(lat_lng.to_cell(resolution).to_string())
}

fn parse_h3_cell(h3: &str) -> QuorixResult<h3o::CellIndex> {
    h3o::CellIndex::from_str(h3.trim())
        .map_err(|err| parsing_err(format!("invalid H3 geohex index [{h3}]: {err}")))
}

fn unit_vec(lat_deg: f64, lon_deg: f64) -> [f64; 3] {
    let lat = lat_deg.to_radians();
    let lon = lon_deg.to_radians();
    let cos_lat = lat.cos();
    [cos_lat * lon.cos(), cos_lat * lon.sin(), lat.sin()]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Expands `[min_lat, max_lat]` if the great-circle minor arc `(a, b)` reaches a latitude
/// extremum strictly between its endpoints.
fn expand_arc_lat_bounds(a: (f64, f64), b: (f64, f64), min_lat: &mut f64, max_lat: &mut f64) {
    let u = unit_vec(a.0, a.1);
    let v = unit_vec(b.0, b.1);
    let n = cross(u, v);
    let n_len_sq = dot(n, n);
    if n_len_sq < 1e-24 {
        return;
    }
    let horiz = n[0] * n[0] + n[1] * n[1];
    if horiz < 1e-24 {
        return;
    }
    let north = [-n[0] * n[2], -n[1] * n[2], horiz];
    let norm = dot(north, north).sqrt();
    for cand in [north, [-north[0], -north[1], -north[2]]] {
        if dot(cross(u, cand), n) > 0.0 && dot(cross(cand, v), n) > 0.0 {
            let lat = (cand[2] / norm).clamp(-1.0, 1.0).asin().to_degrees();
            if lat < *min_lat {
                *min_lat = lat;
            }
            if lat > *max_lat {
                *max_lat = lat;
            }
        }
    }
}

fn geohex_cell_bbox(cell: h3o::CellIndex) -> QuorixResult<GeoBoundingBox> {
    const PAD: f64 = 1e-6;
    let boundary = cell.boundary();
    let res = cell.resolution();
    let mut min_lat = f64::INFINITY;
    let mut max_lat = f64::NEG_INFINITY;
    let mut min_lon = f64::INFINITY;
    let mut max_lon = f64::NEG_INFINITY;
    let mut min_lon_shifted = f64::INFINITY;
    let mut max_lon_shifted = f64::NEG_INFINITY;

    let verts: &[h3o::LatLng] = &boundary;
    for (idx, v) in verts.iter().enumerate() {
        let lat = v.lat();
        let lon = v.lng();
        if lat < min_lat {
            min_lat = lat;
        }
        if lat > max_lat {
            max_lat = lat;
        }
        if lon < min_lon {
            min_lon = lon;
        }
        if lon > max_lon {
            max_lon = lon;
        }
        let shifted = if lon < 0.0 { lon + 360.0 } else { lon };
        if shifted < min_lon_shifted {
            min_lon_shifted = shifted;
        }
        if shifted > max_lon_shifted {
            max_lon_shifted = shifted;
        }
        let next = verts[(idx + 1) % verts.len()];
        expand_arc_lat_bounds(
            (lat, lon),
            (next.lat(), next.lng()),
            &mut min_lat,
            &mut max_lat,
        );
    }

    let contains_north =
        h3o::LatLng::new(MAX_LATITUDE, 0.0).is_ok_and(|pole| pole.to_cell(res) == cell);
    let contains_south =
        h3o::LatLng::new(MIN_LATITUDE, 0.0).is_ok_and(|pole| pole.to_cell(res) == cell);
    if contains_north {
        max_lat = MAX_LATITUDE;
    }
    if contains_south {
        min_lat = MIN_LATITUDE;
    }
    min_lat = (min_lat - PAD).max(MIN_LATITUDE);
    max_lat = (max_lat + PAD).min(MAX_LATITUDE);

    let (bbox_min_lon, bbox_max_lon) = if contains_north || contains_south {
        (MIN_LONGITUDE, MAX_LONGITUDE)
    } else if max_lon_shifted - min_lon_shifted < max_lon - min_lon {
        let wrap = |lon: f64| {
            if lon > MAX_LONGITUDE {
                lon - 360.0
            } else {
                lon
            }
        };
        let w_min = (wrap(min_lon_shifted) - PAD).max(MIN_LONGITUDE);
        let w_max = (wrap(max_lon_shifted) + PAD).min(MAX_LONGITUDE);
        if w_min <= w_max {
            (MIN_LONGITUDE, MAX_LONGITUDE)
        } else {
            (w_min, w_max)
        }
    } else {
        (
            (min_lon - PAD).max(MIN_LONGITUDE),
            (max_lon + PAD).min(MAX_LONGITUDE),
        )
    };
    GeoBoundingBox::new(min_lat, max_lat, bbox_min_lon, bbox_max_lon)
        .map_err(|e| parsing_err(e.to_string()))
}

/// Decodes an H3 hex cell string (e.g. `"85283473fffffff"`) into a conservative
/// [`GeoBoundingBox`] enclosing the cell's boundary.
pub fn decode_geohex_bbox(h3: &str) -> QuorixResult<GeoBoundingBox> {
    geohex_cell_bbox(parse_h3_cell(h3)?)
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
    let bbox = query.to_bbox().map_err(|e| match e {
        QuorixError::Parsing { reason, .. } => QuorixError::QueryShard {
            reason: format!("failed to create query: {reason}"),
            cause: Some(Box::new(QuorixError::IllegalArgument { reason })),
        },
        other => other,
    })?;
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
    match &query.grid {
        GeoGridKind::Geohex(h3) => {
            let cell = parse_h3_cell(h3)?;
            let res = cell.resolution();
            let bbox = geohex_cell_bbox(cell)?;
            let mut raw = [0u64; MICRO_BATCH_WORDS];
            for part in bbox.split_dateline() {
                let (q_min, q_max) = part
                    .to_quantized_bounds()
                    .map_err(|e| parsing_err(format_bkd_coord_error(e)))?;
                nd.intersect_query_window_1024(
                    base_doc,
                    |min_b, max_b| {
                        let c_min0 = read_u32_be(min_b, 0);
                        let c_min1 = read_u32_be(min_b, 4);
                        let c_max0 = read_u32_be(max_b, 0);
                        let c_max1 = read_u32_be(max_b, 4);
                        if c_max0 < q_min[0]
                            || c_min0 > q_max[0]
                            || c_max1 < q_min[1]
                            || c_min1 > q_max[1]
                        {
                            PointRelation::CellOutsideQuery
                        } else {
                            PointRelation::CellCrossesQuery
                        }
                    },
                    |key| {
                        let lat = dequantize_lat(read_u32_be(key, 0));
                        let lon = dequantize_lon(read_u32_be(key, 4));
                        h3o::LatLng::new(lat, lon)
                            .map(|ll| ll.to_cell(res) == cell)
                            .unwrap_or(false)
                    },
                    &mut raw,
                )
                .map_err(|e| QuorixError::StorageCorruption {
                    reason: e.to_string(),
                    caused_by: None,
                })?;
            }
            or_raw_into_mask(&raw, out_mask);
            Ok(())
        }
        other => {
            let bbox = other.to_bounding_box()?;
            eval_geo_bbox_on_reader(&nd, &bbox, base_doc, out_mask)
        }
    }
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
            .map_err(|e| parsing_err(format_bkd_coord_error(e)))?;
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
    if !quorix_index::mapping::geo_point::is_valid_lat(query.point.lat) {
        let inner = format!(
            "invalid latitude {}; must be between -90.0 and 90.0",
            quorix_painless::stdlib_math::java_double_to_string(query.point.lat)
        );
        return Err(QuorixError::QueryShard {
            reason: format!("failed to create query: {inner}"),
            cause: Some(Box::new(QuorixError::IllegalArgument { reason: inner })),
        });
    }
    if !quorix_index::mapping::geo_point::is_valid_lon(query.point.lon) {
        let inner = format!(
            "invalid longitude {}; must be between -180.0 and 180.0",
            quorix_painless::stdlib_math::java_double_to_string(query.point.lon)
        );
        return Err(QuorixError::QueryShard {
            reason: format!("failed to create query: {inner}"),
            cause: Some(Box::new(QuorixError::IllegalArgument { reason: inner })),
        });
    }
    if matches!(
        nd.key_kind(),
        BkdNdKeyKind::GeoShape | BkdNdKeyKind::GeoShapeTri
    ) {
        let circle = ShapeSpec::of(vec![Part::Circle {
            center: (query.point.lon, query.point.lat),
            radius: query.distance_meters,
        }]);
        return eval_shape_window(
            segment,
            &query.field,
            &circle,
            SpatialRelation::Intersects,
            false,
            base_doc,
            sec,
            out_mask,
        );
    }
    if nd.key_kind() != BkdNdKeyKind::GeoPoint {
        return Ok(());
    }
    let boxes = distance_bounding_boxes(query.point, query.distance_meters);
    let mut quantized_boxes = Vec::with_capacity(boxes.len());
    for b in boxes {
        quantized_boxes.push(
            b.to_quantized_bounds()
                .map_err(|e| parsing_err(format_bkd_coord_error(e)))?,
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
    let mut raw = [0u64; MICRO_BATCH_WORDS];

    // Lucene `LatLonPoint.newPolygonQuery` keeps vertex longitudes in `[-180, 180]` rather than
    // unwrapping across the dateline.
    let (min_x, min_y, max_x, max_y) = ring_bbox(&poly.exterior);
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
            point_in_polygon(Coord2D::new(lon, lat), &poly)
        },
        &mut raw,
    )
    .map(|_| ())
    .map_err(|e| QuorixError::StorageCorruption {
        reason: e.to_string(),
        caused_by: None,
    })?;

    or_raw_into_mask(&raw, out_mask);
    Ok(())
}

/// Evaluates a `geo_shape` query across the entire segment in one BKD pass.
pub fn eval_geo_shape_bitset(
    segment: &dyn SegmentReader,
    query: &GeoShapeQuery,
    max_doc: u32,
    sec: &SecurityContext,
) -> QuorixResult<FixedBitset> {
    eval_shape_bitset(
        segment,
        &query.field,
        &query.shape,
        query.relation,
        false,
        max_doc,
        sec,
    )
}

/// Evaluates a `shape` (`xy_shape`) query across the entire segment in one BKD pass.
pub fn eval_xy_shape_bitset(
    segment: &dyn SegmentReader,
    query: &XyShapeQuery,
    max_doc: u32,
    sec: &SecurityContext,
) -> QuorixResult<FixedBitset> {
    eval_shape_bitset(
        segment,
        &query.field,
        &query.shape,
        query.relation,
        true,
        max_doc,
        sec,
    )
}

/// Evaluates a `geo_shape` query in `[base_doc, base_doc + 1024)`.
pub fn eval_geo_shape_window(
    segment: &dyn SegmentReader,
    query: &GeoShapeQuery,
    base_doc: u32,
    sec: &SecurityContext,
    out_mask: &mut SelectionMask,
) -> QuorixResult<()> {
    eval_shape_window(
        segment,
        &query.field,
        &query.shape,
        query.relation,
        false,
        base_doc,
        sec,
        out_mask,
    )
}

/// Evaluates a `shape` (`xy_shape`) query in `[base_doc, base_doc + 1024)`.
pub fn eval_xy_shape_window(
    segment: &dyn SegmentReader,
    query: &XyShapeQuery,
    base_doc: u32,
    sec: &SecurityContext,
    out_mask: &mut SelectionMask,
) -> QuorixResult<()> {
    eval_shape_window(
        segment,
        &query.field,
        &query.shape,
        query.relation,
        true,
        base_doc,
        sec,
        out_mask,
    )
}

/// Bounds of a query box in the key space of the BKD: dimension 0 is latitude or x, dimension 1
/// longitude or y. They are widened a little so that the quantization of the keys never hides a
/// document; the exact test follows on the decoded triangles.
#[derive(Debug, Clone, Copy)]
struct QueryBox4D {
    min0: u32,
    min1: u32,
    max0: u32,
    max1: u32,
}

fn key_box(bbox: [f64; 4], cartesian: bool) -> QueryBox4D {
    let [min_x, max_x, min_y, max_y] = bbox;
    if cartesian {
        let enc = |v: f64, up: bool| {
            let f = v as f32;
            if f.is_nan() {
                return if up { u32::MAX } else { 0 };
            }
            let pad = f.abs() * 1e-5 + 1e-30;
            encode_f32_ordered(if up { f + pad } else { f - pad }).unwrap_or(if up {
                u32::MAX
            } else {
                0
            })
        };
        return QueryBox4D {
            min0: enc(min_x, false),
            max0: enc(max_x, true),
            min1: enc(min_y, false),
            max1: enc(max_y, true),
        };
    }
    let m = 1e-6;
    QueryBox4D {
        min0: quantize_lat((min_y - m).max(MIN_LATITUDE)).unwrap_or(0),
        max0: quantize_lat((max_y + m).min(MAX_LATITUDE)).unwrap_or(u32::MAX),
        min1: quantize_lon((min_x - m).max(MIN_LONGITUDE)).unwrap_or(0),
        max1: quantize_lon((max_x + m).min(MAX_LONGITUDE)).unwrap_or(u32::MAX),
    }
}

fn tri_key_box(bbox: [f64; 4], coder: Coder) -> QueryBox4D {
    let [min_x, max_x, min_y, max_y] = bbox;
    let enc = |v: i32| (v as u32) ^ 0x8000_0000;
    QueryBox4D {
        min0: enc(coder.enc_y(min_y)),
        min1: enc(coder.enc_x(min_x)),
        max0: enc(coder.enc_y_ceil(max_y)),
        max1: enc(coder.enc_x_ceil(max_x)),
    }
}

fn storage_err(e: impl std::fmt::Display) -> QuorixError {
    QuorixError::StorageCorruption {
        reason: e.to_string(),
        caused_by: None,
    }
}

#[allow(clippy::too_many_arguments)]
/// Refuses the combinations of field, relation and geometry that Lucene cannot query.
fn check_shape_query(
    kind: BkdNdKeyKind,
    field: &str,
    spec: &ShapeSpec,
    relation: SpatialRelation,
    cartesian: bool,
) -> QuorixResult<()> {
    let shard = |reason: String| QuorixError::QueryShard {
        reason,
        cause: None,
    };
    let has_line = spec.parts.iter().any(|p| matches!(p, Part::Line(_)));
    match kind {
        BkdNdKeyKind::GeoPoint | BkdNdKeyKind::XyPoint => {
            if relation != SpatialRelation::Intersects {
                let name = match relation {
                    SpatialRelation::Within => "WITHIN",
                    SpatialRelation::Contains => "CONTAINS",
                    _ => "DISJOINT",
                };
                return Err(shard(format!(
                    "{name} query relation not supported for Field [{field}]."
                )));
            }
            let has_point = spec.parts.iter().any(|p| matches!(p, Part::Point(_)));
            let all_points = spec.parts.iter().all(|p| matches!(p, Part::Point(_)));
            let name = if has_line {
                Some("linestring")
            } else if all_points && spec.parts.len() > 1 {
                Some("multipoint")
            } else if has_point {
                Some("point")
            } else {
                None
            };
            if let Some(name) = name {
                return Err(shard(format!(
                    "Field [{field}] does not support {name} queries"
                )));
            }
        }
        _ => {
            if relation == SpatialRelation::Within && has_line && !cartesian {
                return Err(QuorixError::query_creation_failed(
                    QuorixError::IllegalArgument {
                        reason:
                            "LatLonShapeQuery does not support WITHIN queries with line geometries"
                                .to_owned(),
                    },
                ));
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_shape_bitset(
    segment: &dyn SegmentReader,
    field: &str,
    spec: &ShapeSpec,
    relation: SpatialRelation,
    cartesian: bool,
    max_doc: u32,
    sec: &SecurityContext,
) -> QuorixResult<FixedBitset> {
    if let Some(reason) = &spec.invalid {
        return Err(QuorixError::query_creation_failed(
            QuorixError::IllegalArgument {
                reason: reason.clone(),
            },
        ));
    }
    let mut out = FixedBitset::new_empty(max_doc);
    if spec.parts.is_empty() || max_doc == 0 {
        return Ok(out);
    }
    let Some(fid) = segment.field_id_by_name(field, sec) else {
        return Ok(out);
    };
    let Some(nd) = segment.bkd_nd(fid, sec) else {
        return Ok(out);
    };
    let coder = if cartesian { Coder::XY } else { Coder::GEO };
    let shape = spec
        .component(coder)
        .as_ref()
        .map_err(|reason| QuorixError::IllegalArgument {
            reason: reason.clone(),
        })?;
    let rel = match relation {
        SpatialRelation::Intersects => Relation::Intersects,
        SpatialRelation::Disjoint => Relation::Disjoint,
        SpatialRelation::Within => Relation::Within,
        SpatialRelation::Contains => Relation::Contains,
    };
    let kind = nd.key_kind();
    check_shape_query(kind, field, spec, relation, cartesian)?;
    let set_if_valid = |bs: &mut FixedBitset, doc_id: u32| {
        if doc_id < max_doc {
            bs.set(doc_id);
        }
    };
    match (kind, cartesian) {
        (BkdNdKeyKind::GeoShapeTri, false) | (BkdNdKeyKind::XyShapeTri, true) => {
            let tqb = tri_key_box(shape.bbox(), coder);
            let dec_ord = |b: &[u8], off: usize| (read_u32_be(b, off) ^ 0x8000_0000) as i32;
            let key_overlaps = |key: &[u8]| {
                let (min0, min1) = (read_u32_be(key, 0), read_u32_be(key, 4));
                let (max0, max1) = (read_u32_be(key, 8), read_u32_be(key, 12));
                max0 >= tqb.min0 && min0 <= tqb.max0 && max1 >= tqb.min1 && min1 <= tqb.max1
            };
            let cell_rel_tri = |min_b: &[u8], max_b: &[u8]| {
                let (min0, min1) = (read_u32_be(min_b, 0), read_u32_be(min_b, 4));
                let (max0, max1) = (read_u32_be(max_b, 8), read_u32_be(max_b, 12));
                if max0 < tqb.min0 || min0 > tqb.max0 || max1 < tqb.min1 || min1 > tqb.max1 {
                    return PointRelation::CellOutsideQuery;
                }
                let cell = [
                    coder.dec_x(dec_ord(min_b, 4)),
                    coder.dec_x(dec_ord(max_b, 12)),
                    coder.dec_y(dec_ord(min_b, 0)),
                    coder.dec_y(dec_ord(max_b, 8)),
                ];
                match shape.relate_cell(cell) {
                    CellRelation::Outside => PointRelation::CellOutsideQuery,
                    CellRelation::Inside => PointRelation::CellInsideQuery,
                    CellRelation::Crosses => PointRelation::CellCrossesQuery,
                }
            };
            match rel {
                Relation::Intersects => {
                    let mut inside = FixedBitset::new_empty(max_doc);
                    nd.visit_points_all(
                        cell_rel_tri,
                        |doc_id| set_if_valid(&mut inside, doc_id),
                        |doc_id, key| {
                            if doc_id < max_doc
                                && !out.contains(doc_id)
                                && key_overlaps(key)
                                && decode_triangle(key).is_some_and(|t| shape.intersects_tri(&t))
                            {
                                out.set(doc_id);
                            }
                        },
                    )
                    .map_err(storage_err)?;
                    for (dst, &ins) in out.as_words_mut().iter_mut().zip(inside.as_words()) {
                        *dst |= ins;
                    }
                }
                Relation::Disjoint => {
                    let mut exists = FixedBitset::new_empty(max_doc);
                    let mut hits = FixedBitset::new_empty(max_doc);
                    nd.visit_points_all(
                        |_min_b, _max_b| PointRelation::CellCrossesQuery,
                        |_| {},
                        |doc_id, key| {
                            if doc_id < max_doc {
                                exists.set(doc_id);
                                if !hits.contains(doc_id)
                                    && key_overlaps(key)
                                    && decode_triangle(key)
                                        .is_some_and(|t| shape.intersects_tri(&t))
                                {
                                    hits.set(doc_id);
                                }
                            }
                        },
                    )
                    .map_err(storage_err)?;
                    let ex = exists.as_words();
                    let hi = hits.as_words();
                    for (dst, (&e, &h)) in out.as_words_mut().iter_mut().zip(ex.iter().zip(hi)) {
                        *dst = e & !h;
                    }
                }
                Relation::Within => {
                    let mut exists = FixedBitset::new_empty(max_doc);
                    let mut failed = FixedBitset::new_empty(max_doc);
                    nd.visit_points_all(
                        |_min_b, _max_b| PointRelation::CellCrossesQuery,
                        |_| {},
                        |doc_id, key| {
                            if doc_id < max_doc {
                                exists.set(doc_id);
                                if !failed.contains(doc_id)
                                    && (!key_overlaps(key)
                                        || !decode_triangle(key)
                                            .is_some_and(|t| shape.within_tri(&t)))
                                {
                                    failed.set(doc_id);
                                }
                            }
                        },
                    )
                    .map_err(storage_err)?;
                    let ex = exists.as_words();
                    let fa = failed.as_words();
                    for (dst, (&e, &f)) in out.as_words_mut().iter_mut().zip(ex.iter().zip(fa)) {
                        *dst = e & !f;
                    }
                }
                Relation::Contains => {
                    let mut tris_by_doc: std::collections::HashMap<u32, Vec<Tri>> =
                        std::collections::HashMap::new();
                    nd.visit_points_all(
                        |min_b, max_b| {
                            let (min0, min1) = (read_u32_be(min_b, 0), read_u32_be(min_b, 4));
                            let (max0, max1) = (read_u32_be(max_b, 8), read_u32_be(max_b, 12));
                            if max0 < tqb.min0
                                || min0 > tqb.max0
                                || max1 < tqb.min1
                                || min1 > tqb.max1
                            {
                                PointRelation::CellOutsideQuery
                            } else {
                                PointRelation::CellCrossesQuery
                            }
                        },
                        |_| {},
                        |doc_id, key| {
                            if doc_id < max_doc
                                && key_overlaps(key)
                                && let Some(tri) = decode_triangle(key)
                            {
                                tris_by_doc.entry(doc_id).or_default().push(tri);
                            }
                        },
                    )
                    .map_err(storage_err)?;
                    for (doc_id, tris) in tris_by_doc {
                        if shape
                            .matches(&tris, Relation::Contains)
                            .map_err(|reason| QuorixError::IllegalArgument { reason })?
                        {
                            out.set(doc_id);
                        }
                    }
                }
            }
            Ok(out)
        }
        // For legacy 1.0.0 shape segments and point fields, evaluate window-by-window into one
        // cached bitset so the tree is not walked again per window when reused.
        _ => {
            let mut base = 0_u32;
            let mut mask = SelectionMask::new_empty();
            while base < max_doc {
                mask.clear_all();
                eval_shape_window(
                    segment, field, spec, relation, cartesian, base, sec, &mut mask,
                )?;
                let base_word = (base as usize) / 64;
                for (i, &w) in mask.0.iter().enumerate() {
                    if let Some(dst) = out.as_words_mut().get_mut(base_word + i) {
                        *dst |= w;
                    }
                }
                base = base.saturating_add(1024);
            }
            Ok(out)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_shape_window(
    segment: &dyn SegmentReader,
    field: &str,
    spec: &ShapeSpec,
    relation: SpatialRelation,
    cartesian: bool,
    base_doc: u32,
    sec: &SecurityContext,
    out_mask: &mut SelectionMask,
) -> QuorixResult<()> {
    if let Some(reason) = &spec.invalid {
        return Err(QuorixError::query_creation_failed(
            QuorixError::IllegalArgument {
                reason: reason.clone(),
            },
        ));
    }
    if spec.parts.is_empty() {
        return Ok(());
    }
    let Some(fid) = segment.field_id_by_name(field, sec) else {
        return Ok(());
    };
    let Some(nd) = segment.bkd_nd(fid, sec) else {
        return Ok(());
    };
    let coder = if cartesian { Coder::XY } else { Coder::GEO };
    let shape = spec
        .component(coder)
        .as_ref()
        .map_err(|reason| QuorixError::IllegalArgument {
            reason: reason.clone(),
        })?;
    let rel = match relation {
        SpatialRelation::Intersects => Relation::Intersects,
        SpatialRelation::Disjoint => Relation::Disjoint,
        SpatialRelation::Within => Relation::Within,
        SpatialRelation::Contains => Relation::Contains,
    };
    let kind = nd.key_kind();
    check_shape_query(kind, field, spec, relation, cartesian)?;
    let qb = key_box(shape.bbox(), cartesian);
    match (kind, cartesian) {
        (BkdNdKeyKind::GeoShapeTri, false) | (BkdNdKeyKind::XyShapeTri, true) => {
            let tqb = tri_key_box(shape.bbox(), coder);
            let cell_rel = |min_b: &[u8], max_b: &[u8]| {
                let (min0, min1) = (read_u32_be(min_b, 0), read_u32_be(min_b, 4));
                let (max0, max1) = (read_u32_be(max_b, 8), read_u32_be(max_b, 12));
                if max0 < tqb.min0 || min0 > tqb.max0 || max1 < tqb.min1 || min1 > tqb.max1 {
                    PointRelation::CellOutsideQuery
                } else {
                    PointRelation::CellCrossesQuery
                }
            };
            let key_overlaps = |key: &[u8]| {
                let (min0, min1) = (read_u32_be(key, 0), read_u32_be(key, 4));
                let (max0, max1) = (read_u32_be(key, 8), read_u32_be(key, 12));
                max0 >= tqb.min0 && min0 <= tqb.max0 && max1 >= tqb.min1 && min1 <= tqb.max1
            };
            match rel {
                Relation::Intersects | Relation::Disjoint => {
                    let mut hits = [0u64; MICRO_BATCH_WORDS];
                    nd.intersect_query_window_1024(
                        base_doc,
                        cell_rel,
                        |key| {
                            key_overlaps(key)
                                && decode_triangle(key).is_some_and(|t| shape.intersects_tri(&t))
                        },
                        &mut hits,
                    )
                    .map_err(storage_err)?;
                    if rel == Relation::Disjoint {
                        let mut exists = [0u64; MICRO_BATCH_WORDS];
                        collect_all_docs_raw(&nd, base_doc, &mut exists)?;
                        for (e, h) in exists.iter_mut().zip(hits.iter()) {
                            *e &= !*h;
                        }
                        or_raw_into_mask(&exists, out_mask);
                    } else {
                        or_raw_into_mask(&hits, out_mask);
                    }
                    Ok(())
                }
                Relation::Within => {
                    let mut failed = [0u64; MICRO_BATCH_WORDS];
                    nd.intersect_query_window_1024(
                        base_doc,
                        |_min_b, _max_b| PointRelation::CellCrossesQuery,
                        |key| {
                            !key_overlaps(key)
                                || !decode_triangle(key).is_some_and(|t| shape.within_tri(&t))
                        },
                        &mut failed,
                    )
                    .map_err(storage_err)?;
                    let mut exists = [0u64; MICRO_BATCH_WORDS];
                    collect_all_docs_raw(&nd, base_doc, &mut exists)?;
                    for (e, f) in exists.iter_mut().zip(failed.iter()) {
                        *e &= !*f;
                    }
                    or_raw_into_mask(&exists, out_mask);
                    Ok(())
                }
                Relation::Contains => {
                    let mut tris_by_doc: std::collections::HashMap<u32, Vec<Tri>> =
                        std::collections::HashMap::new();
                    nd.visit_points_window_1024(base_doc, cell_rel, |doc_id, key| {
                        if key_overlaps(key)
                            && let Some(tri) = decode_triangle(key)
                        {
                            tris_by_doc.entry(doc_id).or_default().push(tri);
                        }
                    })
                    .map_err(storage_err)?;
                    let mut hits = [0u64; MICRO_BATCH_WORDS];
                    for (doc_id, tris) in tris_by_doc {
                        if shape
                            .matches(&tris, Relation::Contains)
                            .map_err(|reason| QuorixError::IllegalArgument { reason })?
                        {
                            let rel_idx = (doc_id - base_doc) as usize;
                            hits[rel_idx >> 6] |= 1_u64 << (rel_idx & 63);
                        }
                    }
                    or_raw_into_mask(&hits, out_mask);
                    Ok(())
                }
            }
        }
        // Legacy 1.0.0 segments store only whole-shape 4D bboxes; fall back to doc values text.
        (BkdNdKeyKind::GeoShape, false) | (BkdNdKeyKind::XyShape, true) => {
            let dv = segment.doc_values(fid, sec);
            let exact = if rel == Relation::Disjoint {
                Relation::Intersects
            } else {
                rel
            };
            let mut cand = [0u64; MICRO_BATCH_WORDS];
            nd.intersect_query_window_1024(
                base_doc,
                |min_b, max_b| {
                    let (min0, min1) = (read_u32_be(min_b, 0), read_u32_be(min_b, 4));
                    let (max0, max1) = (read_u32_be(max_b, 8), read_u32_be(max_b, 12));
                    if max0 < qb.min0 || min0 > qb.max0 || max1 < qb.min1 || min1 > qb.max1 {
                        PointRelation::CellOutsideQuery
                    } else {
                        PointRelation::CellCrossesQuery
                    }
                },
                |key| {
                    let (min0, min1) = (read_u32_be(key, 0), read_u32_be(key, 4));
                    let (max0, max1) = (read_u32_be(key, 8), read_u32_be(key, 12));
                    match (&dv, exact) {
                        // Without the text of the shape its bounding box answers, as in 1.0.0.
                        (None, Relation::Within) => {
                            min0 >= qb.min0 && max0 <= qb.max0 && min1 >= qb.min1 && max1 <= qb.max1
                        }
                        (None, Relation::Contains) => {
                            min0 <= qb.min0 && max0 >= qb.max0 && min1 <= qb.min1 && max1 >= qb.max1
                        }
                        _ => {
                            max0 >= qb.min0 && min0 <= qb.max0 && max1 >= qb.min1 && min1 <= qb.max1
                        }
                    }
                },
                &mut cand,
            )
            .map_err(storage_err)?;
            let mut hits = [0u64; MICRO_BATCH_WORDS];
            if let Some(dv) = dv {
                let (mut ords, mut text) = (Vec::new(), Vec::new());
                for (w, &word) in cand.iter().enumerate() {
                    let mut bits = word;
                    while bits != 0 {
                        let b = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let doc = base_doc + (w * 64 + b) as u32;
                        ords.clear();
                        if dv.doc_ordinals(doc, &mut ords).is_err() {
                            continue;
                        }
                        let mut tris = Vec::new();
                        for &ord in &ords {
                            text.clear();
                            if !dv.decode_ord_into(ord, &mut text).unwrap_or(false) {
                                continue;
                            }
                            let Ok(s) = std::str::from_utf8(&text) else {
                                continue;
                            };
                            if let Some(parts) = parts_of_stored(s, cartesian)
                                && let Ok(t) = triangles_of(&parts, coder)
                            {
                                tris.extend(t);
                            }
                        }
                        if shape
                            .matches(&tris, exact)
                            .map_err(|reason| QuorixError::IllegalArgument { reason })?
                        {
                            hits[w] |= 1 << b;
                        }
                    }
                }
            } else {
                hits = cand;
            }
            if rel == Relation::Disjoint {
                let mut exists = [0u64; MICRO_BATCH_WORDS];
                collect_all_docs_raw(&nd, base_doc, &mut exists)?;
                for (e, h) in exists.iter_mut().zip(hits.iter()) {
                    *e &= !*h;
                }
                or_raw_into_mask(&exists, out_mask);
            } else {
                or_raw_into_mask(&hits, out_mask);
            }
            Ok(())
        }
        (BkdNdKeyKind::GeoPoint, false) | (BkdNdKeyKind::XyPoint, true) => {
            let decode = |key: &[u8]| {
                let (d0, d1) = (read_u32_be(key, 0), read_u32_be(key, 4));
                if cartesian {
                    (
                        f64::from(decode_f32_ordered(d0)),
                        f64::from(decode_f32_ordered(d1)),
                    )
                } else {
                    (dequantize_lon(d1), dequantize_lat(d0))
                }
            };
            let point_rel = if rel == Relation::Disjoint {
                Relation::Intersects
            } else {
                rel
            };
            let mut hits = [0u64; MICRO_BATCH_WORDS];
            // A document is within the shape when none of its points is outside: the points that
            // fail are collected and taken away from the documents that have points.
            let negate = rel == Relation::Within;
            nd.intersect_query_window_1024(
                base_doc,
                |min_b, max_b| {
                    let (c_min0, c_min1) = (read_u32_be(min_b, 0), read_u32_be(min_b, 4));
                    let (c_max0, c_max1) = (read_u32_be(max_b, 0), read_u32_be(max_b, 4));
                    if !negate
                        && (c_max0 < qb.min0
                            || c_min0 > qb.max0
                            || c_max1 < qb.min1
                            || c_min1 > qb.max1)
                    {
                        PointRelation::CellOutsideQuery
                    } else {
                        PointRelation::CellCrossesQuery
                    }
                },
                |key| {
                    let p = decode(key);
                    let hit = shape.matches_point(p, point_rel);
                    if negate { !hit } else { hit }
                },
                &mut hits,
            )
            .map_err(storage_err)?;
            if rel == Relation::Disjoint || negate {
                let mut exists = [0u64; MICRO_BATCH_WORDS];
                collect_all_docs_raw(&nd, base_doc, &mut exists)?;
                for (e, h) in exists.iter_mut().zip(hits.iter()) {
                    *e &= !*h;
                }
                or_raw_into_mask(&exists, out_mask);
            } else {
                or_raw_into_mask(&hits, out_mask);
            }
            Ok(())
        }
        _ => Ok(()),
    }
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
        assert_eq!(
            GeoDistanceUnit::parse("x")
                .unwrap_err()
                .to_envelope()
                .error
                .error_type,
            "illegal_argument_exception"
        );
        assert_eq!(
            GeoDistanceUnit::parse("x").unwrap_err().formatted_reason(),
            "No distance unit match [x]"
        );
        assert_eq!(
            GeoDistanceType::parse("foo")
                .unwrap_err()
                .to_envelope()
                .error
                .error_type,
            "illegal_argument_exception"
        );
        assert_eq!(
            parse_distance_str_with_unit("x", GeoDistanceUnit::Meters)
                .unwrap_err()
                .to_envelope()
                .error
                .error_type,
            "number_format_exception"
        );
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

        // H3 cell round-trip with Times Square coordinates and edge cases
        let h3_key = encode_geohex(40.7580, -73.9855, 5).unwrap();
        let h3 = decode_geohex_bbox(&h3_key).unwrap();
        assert!(h3.contains_point(40.7580, -73.9855));
        assert!(!h3.contains_point(37.7749, -122.4194));
        let fixed_h3 = decode_geohex_bbox("85283473fffffff").unwrap();
        assert!(fixed_h3.min_lat <= fixed_h3.max_lat);
        // Dateline cell encloses points on both sides of +/-180.
        let dl_pos = encode_geohex(0.0, 179.99, 3).unwrap();
        let dl_bbox = decode_geohex_bbox(&dl_pos).unwrap();
        assert!(dl_bbox.contains_point(0.0, 179.99));
        // Polar cell spans full longitude and includes the pole.
        let np_key = encode_geohex(89.99, 10.0, 2).unwrap();
        let np_bbox = decode_geohex_bbox(&np_key).unwrap();
        assert!(np_bbox.contains_point(89.99, 10.0));
        assert_eq!(np_bbox.max_lat, MAX_LATITUDE);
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
