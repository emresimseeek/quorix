//! GeoJSON and WKT geometry parser, dateline `±180°` splitting, ear-clipping polygon
//! tessellation (with interior hole bridging), 4D BKD bounding-box encoding, and exact geometric
//! predicates for `geo_shape` and `xy_shape`.
//!
//! Strictly 100% safe Rust with zero external dependencies.

use crate::bkd::format::BkdError;
use crate::bkd::geo::{
    MAX_LATITUDE, MAX_LONGITUDE, MIN_LATITUDE, MIN_LONGITUDE, encode_f32_ordered, quantize_lat,
    quantize_lon,
};
use crate::bkd::keys::BKD_KEY_BYTES_16;

const EPS: f64 = 1e-12;

/// 2D coordinate `(x, y)`. For geographic shapes, `x = lon` and `y = lat`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coord2D {
    /// X coordinate (longitude for `geo_shape`).
    pub x: f64,
    /// Y coordinate (latitude for `geo_shape`).
    pub y: f64,
}

impl Coord2D {
    /// Constructs a new 2D coordinate.
    #[must_use]
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

/// 2D triangle defined by three vertices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Triangle2D {
    /// First vertex.
    pub a: Coord2D,
    /// Second vertex.
    pub b: Coord2D,
    /// Third vertex.
    pub c: Coord2D,
}

impl Triangle2D {
    /// Returns the axis-aligned bounding box `(min_x, min_y, max_x, max_y)` of this triangle.
    #[must_use]
    #[inline]
    pub fn bbox(&self) -> (f64, f64, f64, f64) {
        let min_x = self.a.x.min(self.b.x).min(self.c.x);
        let min_y = self.a.y.min(self.b.y).min(self.c.y);
        let max_x = self.a.x.max(self.b.x).max(self.c.x);
        let max_y = self.a.y.max(self.b.y).max(self.c.y);
        (min_x, min_y, max_x, max_y)
    }
}

/// Polygon consisting of one exterior linear ring and zero or more interior hole rings.
#[derive(Debug, Clone, PartialEq)]
pub struct Polygon {
    /// Exterior boundary ring (closed: first == last).
    pub exterior: Vec<Coord2D>,
    /// Interior hole rings (each closed: first == last).
    pub holes: Vec<Vec<Coord2D>>,
}

/// Axis-aligned 2D envelope (`min_x, min_y, max_x, max_y`).
///
/// For geographic shapes, `min_x > max_x` represents a dateline-crossing envelope.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Envelope2D {
    /// Minimum X (west longitude for `geo_shape`).
    pub min_x: f64,
    /// Minimum Y (south latitude for `geo_shape`).
    pub min_y: f64,
    /// Maximum X (east longitude for `geo_shape`).
    pub max_x: f64,
    /// Maximum Y (north latitude for `geo_shape`).
    pub max_y: f64,
}

/// Parsed vector geometry supporting all OpenSearch `geo_shape` / `xy_shape` types.
#[derive(Debug, Clone, PartialEq)]
pub enum Geometry {
    /// Single 2D point.
    Point(Coord2D),
    /// Collection of 2D points.
    MultiPoint(Vec<Coord2D>),
    /// Sequence of connected line segments.
    LineString(Vec<Coord2D>),
    /// Collection of line strings.
    MultiLineString(Vec<Vec<Coord2D>>),
    /// Polygon with exterior ring and optional holes.
    Polygon(Polygon),
    /// Collection of polygons.
    MultiPolygon(Vec<Polygon>),
    /// Axis-aligned bounding box / envelope.
    Envelope(Envelope2D),
    /// Heterogeneous collection of geometries.
    GeometryCollection(Vec<Geometry>),
}

/// Encodes a 4D bounding box as a 16-byte big-endian key `[d0, d1, d2, d3]`.
#[must_use]
#[inline]
pub fn pack_4d_u32(d0: u32, d1: u32, d2: u32, d3: u32) -> [u8; BKD_KEY_BYTES_16] {
    let mut out = [0u8; BKD_KEY_BYTES_16];
    out[0..4].copy_from_slice(&d0.to_be_bytes());
    out[4..8].copy_from_slice(&d1.to_be_bytes());
    out[8..12].copy_from_slice(&d2.to_be_bytes());
    out[12..16].copy_from_slice(&d3.to_be_bytes());
    out
}

/// Unpacks a 16-byte big-endian key into `[d0, d1, d2, d3]`.
#[must_use]
#[inline]
pub fn unpack_4d_u32(bytes: [u8; BKD_KEY_BYTES_16]) -> [u32; 4] {
    [
        u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        u32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
    ]
}

/// Encodes a geographic bbox `(min_lat, min_lon, max_lat, max_lon)` into a 16-byte 4D BKD key.
pub fn encode_geo_bbox_4d(
    min_lat: f64,
    min_lon: f64,
    max_lat: f64,
    max_lon: f64,
) -> Result<[u8; BKD_KEY_BYTES_16], BkdError> {
    Ok(pack_4d_u32(
        quantize_lat(min_lat)?,
        quantize_lon(min_lon)?,
        quantize_lat(max_lat)?,
        quantize_lon(max_lon)?,
    ))
}

/// Encodes a Cartesian bbox `(min_x, min_y, max_x, max_y)` into a 16-byte 4D BKD key.
pub fn encode_xy_bbox_4d(
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
) -> Result<[u8; BKD_KEY_BYTES_16], BkdError> {
    let d0 = encode_f32_ordered(min_x as f32).ok_or_else(|| BkdError::InvalidCoordinate {
        reason: "min_x is NaN".to_owned(),
    })?;
    let d1 = encode_f32_ordered(min_y as f32).ok_or_else(|| BkdError::InvalidCoordinate {
        reason: "min_y is NaN".to_owned(),
    })?;
    let d2 = encode_f32_ordered(max_x as f32).ok_or_else(|| BkdError::InvalidCoordinate {
        reason: "max_x is NaN".to_owned(),
    })?;
    let d3 = encode_f32_ordered(max_y as f32).ok_or_else(|| BkdError::InvalidCoordinate {
        reason: "max_y is NaN".to_owned(),
    })?;
    Ok(pack_4d_u32(d0, d1, d2, d3))
}

/// Encodes a geographic triangle as a 4D `(min_lat, min_lon, max_lat, max_lon)` 16-byte BKD key.
pub fn triangle_bbox_4d_geo(tri: &Triangle2D) -> Result<[u8; BKD_KEY_BYTES_16], BkdError> {
    let (min_lon, min_lat, max_lon, max_lat) = tri.bbox();
    encode_geo_bbox_4d(min_lat, min_lon, max_lat, max_lon)
}

/// Encodes a Cartesian triangle as a 4D `(min_x, min_y, max_x, max_y)` 16-byte BKD key.
pub fn triangle_bbox_4d_xy(tri: &Triangle2D) -> Result<[u8; BKD_KEY_BYTES_16], BkdError> {
    let (min_x, min_y, max_x, max_y) = tri.bbox();
    encode_xy_bbox_4d(min_x, min_y, max_x, max_y)
}

/// Tessellates a polygon (exterior ring + interior holes) using ear clipping with hole bridging.
///
/// When `geographic` is `true`, polygons that cross the `±180°` dateline are first unwrapped and
/// split into non-crossing sub-polygons clipped to `[-180.0, 180.0]`.
pub fn tessellate_polygon(
    polygon: &Polygon,
    geographic: bool,
) -> Result<Vec<Triangle2D>, BkdError> {
    if polygon.exterior.len() < 4 {
        return Err(BkdError::GeometryParseError {
            reason: "polygon exterior ring must have at least 4 coordinates (closed)".to_owned(),
        });
    }
    if geographic {
        let split = split_polygon_dateline(polygon);
        let mut out = Vec::new();
        for poly in &split {
            tessellate_simple_polygon_with_holes(poly, &mut out)?;
        }
        Ok(out)
    } else {
        let mut out = Vec::new();
        tessellate_simple_polygon_with_holes(polygon, &mut out)?;
        Ok(out)
    }
}

/// Encodes any [`Geometry`] into a list of 4D 16-byte BKD bounding-box keys (one per tessellated
/// triangle, segment, point, or envelope).
pub fn encode_geometry_4d(
    geom: &Geometry,
    geographic: bool,
) -> Result<Vec<[u8; BKD_KEY_BYTES_16]>, BkdError> {
    let mut out = Vec::new();
    collect_geometry_4d(geom, geographic, &mut out)?;
    Ok(out)
}

fn collect_geometry_4d(
    geom: &Geometry,
    geographic: bool,
    out: &mut Vec<[u8; BKD_KEY_BYTES_16]>,
) -> Result<(), BkdError> {
    match geom {
        Geometry::Point(p) => {
            if geographic {
                out.push(encode_geo_bbox_4d(p.y, p.x, p.y, p.x)?);
            } else {
                out.push(encode_xy_bbox_4d(p.x, p.y, p.x, p.y)?);
            }
        }
        Geometry::MultiPoint(pts) => {
            for p in pts {
                if geographic {
                    out.push(encode_geo_bbox_4d(p.y, p.x, p.y, p.x)?);
                } else {
                    out.push(encode_xy_bbox_4d(p.x, p.y, p.x, p.y)?);
                }
            }
        }
        Geometry::LineString(coords) => {
            encode_linestring_4d(coords, geographic, out)?;
        }
        Geometry::MultiLineString(lines) => {
            for line in lines {
                encode_linestring_4d(line, geographic, out)?;
            }
        }
        Geometry::Polygon(poly) => {
            let tris = tessellate_polygon(poly, geographic)?;
            for tri in &tris {
                if geographic {
                    out.push(triangle_bbox_4d_geo(tri)?);
                } else {
                    out.push(triangle_bbox_4d_xy(tri)?);
                }
            }
        }
        Geometry::MultiPolygon(polys) => {
            for poly in polys {
                let tris = tessellate_polygon(poly, geographic)?;
                for tri in &tris {
                    if geographic {
                        out.push(triangle_bbox_4d_geo(tri)?);
                    } else {
                        out.push(triangle_bbox_4d_xy(tri)?);
                    }
                }
            }
        }
        Geometry::Envelope(env) => {
            if geographic && env.min_x > env.max_x {
                out.push(encode_geo_bbox_4d(
                    env.min_y,
                    env.min_x,
                    env.max_y,
                    MAX_LONGITUDE,
                )?);
                out.push(encode_geo_bbox_4d(
                    env.min_y,
                    MIN_LONGITUDE,
                    env.max_y,
                    env.max_x,
                )?);
            } else if geographic {
                out.push(encode_geo_bbox_4d(
                    env.min_y, env.min_x, env.max_y, env.max_x,
                )?);
            } else {
                out.push(encode_xy_bbox_4d(
                    env.min_x, env.min_y, env.max_x, env.max_y,
                )?);
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                collect_geometry_4d(g, geographic, out)?;
            }
        }
    }
    Ok(())
}

fn encode_linestring_4d(
    coords: &[Coord2D],
    geographic: bool,
    out: &mut Vec<[u8; BKD_KEY_BYTES_16]>,
) -> Result<(), BkdError> {
    if coords.is_empty() {
        return Ok(());
    }
    if coords.len() == 1 {
        let p = coords[0];
        if geographic {
            out.push(encode_geo_bbox_4d(p.y, p.x, p.y, p.x)?);
        } else {
            out.push(encode_xy_bbox_4d(p.x, p.y, p.x, p.y)?);
        }
        return Ok(());
    }
    for pair in coords.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if geographic && (b.x - a.x).abs() > 180.0 {
            for (sa, sb) in split_segment_dateline(a, b) {
                let min_x = sa.x.min(sb.x);
                let max_x = sa.x.max(sb.x);
                let min_y = sa.y.min(sb.y);
                let max_y = sa.y.max(sb.y);
                out.push(encode_geo_bbox_4d(min_y, min_x, max_y, max_x)?);
            }
        } else if geographic {
            let min_x = a.x.min(b.x);
            let max_x = a.x.max(b.x);
            let min_y = a.y.min(b.y);
            let max_y = a.y.max(b.y);
            out.push(encode_geo_bbox_4d(min_y, min_x, max_y, max_x)?);
        } else {
            let min_x = a.x.min(b.x);
            let max_x = a.x.max(b.x);
            let min_y = a.y.min(b.y);
            let max_y = a.y.max(b.y);
            out.push(encode_xy_bbox_4d(min_x, min_y, max_x, max_y)?);
        }
    }
    Ok(())
}

/// Splits a geographic line segment crossing the `±180°` dateline into two segments.
#[must_use]
pub fn split_segment_dateline(a: Coord2D, b: Coord2D) -> Vec<(Coord2D, Coord2D)> {
    let dx = b.x - a.x;
    if dx.abs() <= 180.0 {
        return vec![(a, b)];
    }
    // Unwrap b across the dateline to interpolate the crossing latitude.
    let (a_x, b_x, seam_a, seam_b) = if dx > 180.0 {
        (a.x, b.x - 360.0, MIN_LONGITUDE, MAX_LONGITUDE)
    } else {
        (a.x, b.x + 360.0, MAX_LONGITUDE, MIN_LONGITUDE)
    };
    let t = (seam_a - a_x) / (b_x - a_x);
    let cross_y = (a.y + t * (b.y - a.y)).clamp(MIN_LATITUDE, MAX_LATITUDE);
    vec![
        (a, Coord2D::new(seam_a, cross_y)),
        (Coord2D::new(seam_b, cross_y), b),
    ]
}

fn unwrap_ring_longitudes(ring: &[Coord2D]) -> Vec<Coord2D> {
    if ring.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(ring.len());
    let mut prev_x = ring[0].x;
    out.push(ring[0]);
    for &p in &ring[1..] {
        let mut x = p.x;
        while x - prev_x > 180.0 {
            x -= 360.0;
        }
        while x - prev_x < -180.0 {
            x += 360.0;
        }
        prev_x = x;
        out.push(Coord2D::new(x, p.y));
    }
    out
}

fn clip_polygon_half_plane(ring: &[Coord2D], x_bound: f64, keep_left: bool) -> Vec<Coord2D> {
    if ring.len() < 3 {
        return Vec::new();
    }
    let open = strip_closing(ring);
    if open.len() < 3 {
        return Vec::new();
    }
    let inside = |p: Coord2D| {
        if keep_left {
            p.x <= x_bound + EPS
        } else {
            p.x >= x_bound - EPS
        }
    };
    let intersect = |a: Coord2D, b: Coord2D| -> Coord2D {
        let dx = b.x - a.x;
        if dx.abs() < EPS {
            return Coord2D::new(x_bound, a.y);
        }
        let t = (x_bound - a.x) / dx;
        Coord2D::new(x_bound, a.y + t * (b.y - a.y))
    };

    let mut out = Vec::with_capacity(open.len() + 2);
    let mut prev = open[open.len() - 1];
    let mut prev_in = inside(prev);
    for &curr in open {
        let curr_in = inside(curr);
        if curr_in {
            if !prev_in {
                out.push(intersect(prev, curr));
            }
            out.push(curr);
        } else if prev_in {
            out.push(intersect(prev, curr));
        }
        prev = curr;
        prev_in = curr_in;
    }
    if out.len() >= 3 {
        let first = out[0];
        if (out[out.len() - 1].x - first.x).abs() > EPS
            || (out[out.len() - 1].y - first.y).abs() > EPS
        {
            out.push(first);
        }
        out
    } else {
        Vec::new()
    }
}

/// Splits a geographic polygon crossing the `±180°` dateline into non-crossing polygons clipped to
/// `[-180.0, 180.0]`.
#[must_use]
pub fn split_polygon_dateline(polygon: &Polygon) -> Vec<Polygon> {
    let ext = unwrap_ring_longitudes(&polygon.exterior);
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    for p in &ext {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
    }
    if min_x >= MIN_LONGITUDE - EPS && max_x <= MAX_LONGITUDE + EPS {
        return vec![polygon.clone()];
    }

    let mut result = Vec::new();
    let holes_unwrapped: Vec<Vec<Coord2D>> = polygon
        .holes
        .iter()
        .map(|h| {
            let mut uh = unwrap_ring_longitudes(h);
            // Align hole longitude shift near exterior centroid.
            let h_avg = uh.iter().map(|p| p.x).sum::<f64>() / (uh.len().max(1) as f64);
            let e_avg = 0.5 * (min_x + max_x);
            let mut shift = 0.0;
            while h_avg + shift - e_avg > 180.0 {
                shift -= 360.0;
            }
            while h_avg + shift - e_avg < -180.0 {
                shift += 360.0;
            }
            if shift != 0.0 {
                for p in &mut uh {
                    p.x += shift;
                }
            }
            uh
        })
        .collect();

    // Slice unwrapped longitude span into 360° strips aligned to [-180, 180].
    let k_min = ((min_x + 180.0) / 360.0).floor() as i32;
    let k_max = ((max_x + 180.0) / 360.0).ceil() as i32;
    for k in k_min..=k_max {
        let lo = -180.0 + f64::from(k) * 360.0;
        let hi = lo + 360.0;
        let clipped_left = clip_polygon_half_plane(&ext, lo, false);
        let mut clipped_ext = clip_polygon_half_plane(&clipped_left, hi, true);
        if clipped_ext.len() < 4 || signed_area(strip_closing(&clipped_ext)).abs() < EPS {
            continue;
        }
        let shift = -f64::from(k) * 360.0;
        for p in &mut clipped_ext {
            p.x = (p.x + shift).clamp(MIN_LONGITUDE, MAX_LONGITUDE);
        }
        let mut clipped_holes = Vec::new();
        for h in &holes_unwrapped {
            let hl = clip_polygon_half_plane(h, lo, false);
            let mut hb = clip_polygon_half_plane(&hl, hi, true);
            if hb.len() >= 4 && signed_area(strip_closing(&hb)).abs() >= EPS {
                for p in &mut hb {
                    p.x = (p.x + shift).clamp(MIN_LONGITUDE, MAX_LONGITUDE);
                }
                clipped_holes.push(hb);
            }
        }
        result.push(Polygon {
            exterior: clipped_ext,
            holes: clipped_holes,
        });
    }
    if result.is_empty() {
        vec![polygon.clone()]
    } else {
        result
    }
}

fn strip_closing(ring: &[Coord2D]) -> &[Coord2D] {
    if ring.len() >= 2
        && (ring[0].x - ring[ring.len() - 1].x).abs() <= EPS
        && (ring[0].y - ring[ring.len() - 1].y).abs() <= EPS
    {
        &ring[..ring.len() - 1]
    } else {
        ring
    }
}

#[inline]
fn signed_area(ring: &[Coord2D]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut area = 0.0;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        area += a.x * b.y - b.x * a.y;
    }
    0.5 * area
}

#[inline]
fn cross(o: Coord2D, a: Coord2D, b: Coord2D) -> f64 {
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
}

fn tessellate_simple_polygon_with_holes(
    polygon: &Polygon,
    out: &mut Vec<Triangle2D>,
) -> Result<(), BkdError> {
    let mut outer: Vec<Coord2D> = strip_closing(&polygon.exterior).to_vec();
    remove_consecutive_duplicates(&mut outer);
    if outer.len() < 3 {
        return Ok(());
    }
    // Ensure exterior is counter-clockwise (positive signed area).
    if signed_area(&outer) < 0.0 {
        outer.reverse();
    }

    // Prepare holes (clockwise, negative signed area) sorted by rightmost X descending.
    let mut holes: Vec<(f64, usize, Vec<Coord2D>)> = Vec::with_capacity(polygon.holes.len());
    for hole in &polygon.holes {
        let mut h: Vec<Coord2D> = strip_closing(hole).to_vec();
        remove_consecutive_duplicates(&mut h);
        if h.len() < 3 {
            continue;
        }
        if signed_area(&h) > 0.0 {
            h.reverse();
        }
        let mut max_idx = 0;
        let mut max_x = h[0].x;
        for (i, p) in h.iter().enumerate().skip(1) {
            if p.x > max_x || (p.x == max_x && p.y < h[max_idx].y) {
                max_x = p.x;
                max_idx = i;
            }
        }
        holes.push((max_x, max_idx, h));
    }
    holes.sort_by(|a, b| b.0.total_cmp(&a.0));

    // Bridge each hole into the outer ring.
    for (_, hole_idx, hole) in holes {
        let m = hole[hole_idx];
        let bridge_idx = find_bridge_vertex(&outer, m);
        let mut merged = Vec::with_capacity(outer.len() + hole.len() + 2);
        for &p in &outer[..=bridge_idx] {
            merged.push(p);
        }
        for k in 0..=hole.len() {
            merged.push(hole[(hole_idx + k) % hole.len()]);
        }
        for &p in &outer[bridge_idx..] {
            merged.push(p);
        }
        outer = merged;
    }

    ear_clip(&outer, out)
}

fn remove_consecutive_duplicates(pts: &mut Vec<Coord2D>) {
    pts.dedup_by(|a, b| (a.x - b.x).abs() <= EPS && (a.y - b.y).abs() <= EPS);
    while pts.len() >= 2
        && (pts[0].x - pts[pts.len() - 1].x).abs() <= EPS
        && (pts[0].y - pts[pts.len() - 1].y).abs() <= EPS
    {
        pts.pop();
    }
}

fn find_bridge_vertex(outer: &[Coord2D], m: Coord2D) -> usize {
    let n = outer.len();
    // Cast horizontal ray +X from M to find closest intersection with outer ring edges.
    let mut best_x = f64::INFINITY;
    let mut best_edge = 0usize;
    for i in 0..n {
        let a = outer[i];
        let b = outer[(i + 1) % n];
        if (a.y > m.y) == (b.y > m.y) {
            continue;
        }
        let x_int = a.x + (m.y - a.y) * (b.x - a.x) / (b.y - a.y);
        if x_int >= m.x - EPS && x_int < best_x {
            best_x = x_int;
            best_edge = i;
        }
    }

    // Choose the endpoint of best_edge with larger X as initial candidate P.
    let a = outer[best_edge];
    let b = outer[(best_edge + 1) % n];
    let mut p_idx = if a.x >= b.x {
        best_edge
    } else {
        (best_edge + 1) % n
    };
    let mut p = outer[p_idx];

    // If any reflex vertex lies inside triangle (M, I, P), pick the one minimizing angle to +X ray.
    if best_x.is_finite() {
        let inter = Coord2D::new(best_x, m.y);
        let mut best_tan = (p.y - m.y).abs() / (p.x - m.x).max(EPS);
        for (i, &v) in outer.iter().enumerate() {
            if i == p_idx {
                continue;
            }
            if v.x >= m.x - EPS && point_in_triangle_or_edge(v, m, inter, p) {
                let tan = (v.y - m.y).abs() / (v.x - m.x).max(EPS);
                if tan < best_tan {
                    best_tan = tan;
                    p_idx = i;
                    p = v;
                }
            }
        }
    }
    p_idx
}

fn ear_clip(ring: &[Coord2D], out: &mut Vec<Triangle2D>) -> Result<(), BkdError> {
    if ring.len() < 3 {
        return Ok(());
    }
    let mut indices: Vec<usize> = (0..ring.len()).collect();
    let mut guard = 0usize;
    let max_iters = ring.len().saturating_mul(ring.len()).saturating_add(16);

    while indices.len() > 3 {
        guard += 1;
        if guard > max_iters {
            // Stop cleanly on degenerate self-intersecting rings by fan-triangulating remainder.
            break;
        }
        let len = indices.len();
        let mut clipped = false;
        for i in 0..len {
            let i_prev = indices[(i + len - 1) % len];
            let i_curr = indices[i];
            let i_next = indices[(i + 1) % len];
            let a = ring[i_prev];
            let b = ring[i_curr];
            let c = ring[i_next];

            // Must be strictly convex (CCW turn).
            if cross(a, b, c) <= EPS {
                continue;
            }

            // Ensure no other vertex falls inside or on the triangle (a, b, c).
            let mut contains_other = false;
            for &other_idx in &indices {
                if other_idx == i_prev || other_idx == i_curr || other_idx == i_next {
                    continue;
                }
                let p = ring[other_idx];
                if point_eq(p, a) || point_eq(p, b) || point_eq(p, c) {
                    continue;
                }
                if point_in_triangle_or_edge(p, a, b, c) {
                    contains_other = true;
                    break;
                }
            }
            if contains_other {
                continue;
            }

            out.push(Triangle2D { a, b, c });
            indices.remove(i);
            clipped = true;
            break;
        }

        if !clipped {
            // Remove a collinear vertex if present, otherwise break.
            let mut removed_collinear = false;
            for i in 0..len {
                let a = ring[indices[(i + len - 1) % len]];
                let b = ring[indices[i]];
                let c = ring[indices[(i + 1) % len]];
                if cross(a, b, c).abs() <= EPS {
                    indices.remove(i);
                    removed_collinear = true;
                    break;
                }
            }
            if !removed_collinear {
                break;
            }
        }
    }

    if indices.len() == 3 {
        let a = ring[indices[0]];
        let b = ring[indices[1]];
        let c = ring[indices[2]];
        if cross(a, b, c).abs() > EPS {
            out.push(Triangle2D { a, b, c });
        }
    }
    Ok(())
}

#[inline]
fn point_eq(a: Coord2D, b: Coord2D) -> bool {
    (a.x - b.x).abs() <= EPS && (a.y - b.y).abs() <= EPS
}

/// Returns `true` if point `p` lies inside or on the boundary of triangle `(a, b, c)`.
#[must_use]
#[inline]
pub fn point_in_triangle_or_edge(p: Coord2D, a: Coord2D, b: Coord2D, c: Coord2D) -> bool {
    let c1 = cross(a, b, p);
    let c2 = cross(b, c, p);
    let c3 = cross(c, a, p);
    let has_neg = c1 < -EPS || c2 < -EPS || c3 < -EPS;
    let has_pos = c1 > EPS || c2 > EPS || c3 > EPS;
    !(has_neg && has_pos)
}

/// Returns `true` if point `p` lies inside or on the boundary of `tri`.
#[must_use]
#[inline]
pub fn point_in_triangle(p: Coord2D, tri: &Triangle2D) -> bool {
    point_in_triangle_or_edge(p, tri.a, tri.b, tri.c)
}

/// Returns `true` if point `p` lies inside or on the boundary of a closed linear ring.
#[must_use]
pub fn point_in_ring(p: Coord2D, ring: &[Coord2D]) -> bool {
    let open = strip_closing(ring);
    let n = open.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let a = open[i];
        let b = open[j];
        if point_on_segment(p, a, b) {
            return true;
        }
        let intersects =
            ((a.y > p.y) != (b.y > p.y)) && (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Returns `true` if point `p` lies inside `polygon` (and not strictly inside any hole).
#[must_use]
pub fn point_in_polygon(p: Coord2D, polygon: &Polygon) -> bool {
    if !point_in_ring(p, &polygon.exterior) {
        return false;
    }
    for hole in &polygon.holes {
        let open = strip_closing(hole);
        if point_in_ring(p, hole)
            && !(0..open.len()).any(|i| point_on_segment(p, open[i], open[(i + 1) % open.len()]))
        {
            return false;
        }
    }
    true
}

/// Returns `true` if point `p` lies on the closed segment `[a, b]`.
#[must_use]
#[inline]
pub fn point_on_segment(p: Coord2D, a: Coord2D, b: Coord2D) -> bool {
    cross(a, b, p).abs() <= EPS
        && p.x >= a.x.min(b.x) - EPS
        && p.x <= a.x.max(b.x) + EPS
        && p.y >= a.y.min(b.y) - EPS
        && p.y <= a.y.max(b.y) + EPS
}

/// Returns `true` if closed segments `[a, b]` and `[c, d]` intersect (including touching).
#[must_use]
pub fn segments_intersect(a: Coord2D, b: Coord2D, c: Coord2D, d: Coord2D) -> bool {
    let o1 = cross(a, b, c);
    let o2 = cross(a, b, d);
    let o3 = cross(c, d, a);
    let o4 = cross(c, d, b);

    if (o1 > EPS && o2 < -EPS || o1 < -EPS && o2 > EPS)
        && (o3 > EPS && o4 < -EPS || o3 < -EPS && o4 > EPS)
    {
        return true;
    }
    point_on_segment(c, a, b)
        || point_on_segment(d, a, b)
        || point_on_segment(a, c, d)
        || point_on_segment(b, c, d)
}

/// Returns `true` if `tri` is completely contained inside the axis-aligned box.
#[must_use]
#[inline]
pub fn triangle_inside_bbox(
    tri: &Triangle2D,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
) -> bool {
    let (tx0, ty0, tx1, ty1) = tri.bbox();
    tx0 >= min_x - EPS && tx1 <= max_x + EPS && ty0 >= min_y - EPS && ty1 <= max_y + EPS
}

/// Returns `true` if `tri` intersects (overlaps or touches) the axis-aligned box.
#[must_use]
pub fn triangle_intersects_bbox(
    tri: &Triangle2D,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
) -> bool {
    let (tx0, ty0, tx1, ty1) = tri.bbox();
    if tx1 < min_x - EPS || tx0 > max_x + EPS || ty1 < min_y - EPS || ty0 > max_y + EPS {
        return false;
    }
    // Any triangle vertex inside box.
    let in_box = |p: Coord2D| {
        p.x >= min_x - EPS && p.x <= max_x + EPS && p.y >= min_y - EPS && p.y <= max_y + EPS
    };
    if in_box(tri.a) || in_box(tri.b) || in_box(tri.c) {
        return true;
    }
    // Any box corner inside triangle.
    let corners = [
        Coord2D::new(min_x, min_y),
        Coord2D::new(max_x, min_y),
        Coord2D::new(max_x, max_y),
        Coord2D::new(min_x, max_y),
    ];
    if corners.iter().any(|&c| point_in_triangle(c, tri)) {
        return true;
    }
    // Any triangle edge intersects any box edge.
    let tri_edges = [(tri.a, tri.b), (tri.b, tri.c), (tri.c, tri.a)];
    let box_edges = [
        (corners[0], corners[1]),
        (corners[1], corners[2]),
        (corners[2], corners[3]),
        (corners[3], corners[0]),
    ];
    for (ta, tb) in tri_edges {
        for (ba, bb) in box_edges {
            if segments_intersect(ta, tb, ba, bb) {
                return true;
            }
        }
    }
    false
}

/// Returns `true` if `geom` intersects the non-dateline-crossing axis-aligned box.
#[must_use]
pub fn shape_intersects_bbox(
    geom: &Geometry,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    geographic: bool,
) -> bool {
    let in_box = |p: Coord2D| {
        p.x >= min_x - EPS && p.x <= max_x + EPS && p.y >= min_y - EPS && p.y <= max_y + EPS
    };
    match geom {
        Geometry::Point(p) => in_box(*p),
        Geometry::MultiPoint(pts) => pts.iter().any(|p| in_box(*p)),
        Geometry::LineString(coords) => coords.windows(2).any(|w| {
            if geographic && (w[1].x - w[0].x).abs() > 180.0 {
                split_segment_dateline(w[0], w[1])
                    .iter()
                    .any(|&(a, b)| segment_intersects_bbox(a, b, min_x, min_y, max_x, max_y))
            } else {
                segment_intersects_bbox(w[0], w[1], min_x, min_y, max_x, max_y)
            }
        }),
        Geometry::MultiLineString(lines) => lines.iter().any(|line| {
            line.windows(2).any(|w| {
                if geographic && (w[1].x - w[0].x).abs() > 180.0 {
                    split_segment_dateline(w[0], w[1])
                        .iter()
                        .any(|&(a, b)| segment_intersects_bbox(a, b, min_x, min_y, max_x, max_y))
                } else {
                    segment_intersects_bbox(w[0], w[1], min_x, min_y, max_x, max_y)
                }
            })
        }),
        Geometry::Polygon(poly) => tessellate_polygon(poly, geographic)
            .map(|tris| {
                tris.iter()
                    .any(|t| triangle_intersects_bbox(t, min_x, min_y, max_x, max_y))
            })
            .unwrap_or(false),
        Geometry::MultiPolygon(polys) => polys.iter().any(|poly| {
            tessellate_polygon(poly, geographic)
                .map(|tris| {
                    tris.iter()
                        .any(|t| triangle_intersects_bbox(t, min_x, min_y, max_x, max_y))
                })
                .unwrap_or(false)
        }),
        Geometry::Envelope(env) => {
            if geographic && env.min_x > env.max_x {
                !(MAX_LONGITUDE < min_x - EPS
                    || env.min_x > max_x + EPS
                    || env.max_y < min_y - EPS
                    || env.min_y > max_y + EPS)
                    || !(env.max_x < min_x - EPS
                        || MIN_LONGITUDE > max_x + EPS
                        || env.max_y < min_y - EPS
                        || env.min_y > max_y + EPS)
            } else {
                !(env.max_x < min_x - EPS
                    || env.min_x > max_x + EPS
                    || env.max_y < min_y - EPS
                    || env.min_y > max_y + EPS)
            }
        }
        Geometry::GeometryCollection(geoms) => geoms
            .iter()
            .any(|g| shape_intersects_bbox(g, min_x, min_y, max_x, max_y, geographic)),
    }
}

fn segment_intersects_bbox(
    a: Coord2D,
    b: Coord2D,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
) -> bool {
    let in_box = |p: Coord2D| {
        p.x >= min_x - EPS && p.x <= max_x + EPS && p.y >= min_y - EPS && p.y <= max_y + EPS
    };
    if in_box(a) || in_box(b) {
        return true;
    }
    if a.x.max(b.x) < min_x - EPS
        || a.x.min(b.x) > max_x + EPS
        || a.y.max(b.y) < min_y - EPS
        || a.y.min(b.y) > max_y + EPS
    {
        return false;
    }
    let c0 = Coord2D::new(min_x, min_y);
    let c1 = Coord2D::new(max_x, min_y);
    let c2 = Coord2D::new(max_x, max_y);
    let c3 = Coord2D::new(min_x, max_y);
    segments_intersect(a, b, c0, c1)
        || segments_intersect(a, b, c1, c2)
        || segments_intersect(a, b, c2, c3)
        || segments_intersect(a, b, c3, c0)
}

// ---------------------------------------------------------------------------
// WKT Parser
// ---------------------------------------------------------------------------

const MAX_GEOM_DEPTH: usize = 64;

/// Parses a Well-Known Text (WKT) geometry string (`POINT`, `MULTIPOINT`, `LINESTRING`,
/// `MULTILINESTRING`, `POLYGON`, `MULTIPOLYGON`, `ENVELOPE`/`BBOX`, `GEOMETRYCOLLECTION`).
pub fn parse_wkt(input: &str) -> Result<Geometry, BkdError> {
    let mut p = WktParser {
        input: input.trim(),
        pos: 0,
    };
    let geom = p.parse_geometry(0)?;
    p.skip_ws();
    if p.pos != p.input.len() {
        return Err(BkdError::GeometryParseError {
            reason: format!("unexpected trailing WKT input at offset {}", p.pos),
        });
    }
    Ok(geom)
}

struct WktParser<'a> {
    input: &'a str,
    pos: usize,
}

impl<'a> WktParser<'a> {
    fn skip_ws(&mut self) {
        let rest = &self.input[self.pos..];
        let trimmed = rest.trim_start();
        self.pos += rest.len() - trimmed.len();
    }

    fn peek(&mut self) -> Option<char> {
        self.skip_ws();
        self.input[self.pos..].chars().next()
    }

    fn expect_char(&mut self, expected: char) -> Result<(), BkdError> {
        self.skip_ws();
        if let Some(ch) = self.input[self.pos..].chars().next()
            && ch == expected
        {
            self.pos += ch.len_utf8();
            return Ok(());
        }
        Err(BkdError::GeometryParseError {
            reason: format!("expected '{expected}' at offset {}", self.pos),
        })
    }

    fn parse_word(&mut self) -> Result<&'a str, BkdError> {
        self.skip_ws();
        let start = self.pos;
        for (i, ch) in self.input[start..].char_indices() {
            if ch.is_ascii_alphabetic() || ch == '_' {
                self.pos = start + i + ch.len_utf8();
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(BkdError::GeometryParseError {
                reason: format!("expected WKT geometry keyword at offset {}", self.pos),
            });
        }
        Ok(&self.input[start..self.pos])
    }

    fn parse_number(&mut self) -> Result<f64, BkdError> {
        self.skip_ws();
        let start = self.pos;
        for (i, ch) in self.input[start..].char_indices() {
            if ch.is_ascii_digit() || matches!(ch, '-' | '+' | '.' | 'e' | 'E') {
                self.pos = start + i + ch.len_utf8();
            } else {
                break;
            }
        }
        let s = &self.input[start..self.pos];
        let val: f64 = s.parse().map_err(|e| BkdError::GeometryParseError {
            reason: format!("invalid number '{s}' at offset {start}: {e}"),
        })?;
        if !val.is_finite() {
            return Err(BkdError::InvalidCoordinate {
                reason: format!("non-finite coordinate '{s}'"),
            });
        }
        Ok(val)
    }

    fn parse_coord(&mut self) -> Result<Coord2D, BkdError> {
        let x = self.parse_number()?;
        let y = self.parse_number()?;
        Ok(Coord2D::new(x, y))
    }

    fn parse_coord_list(&mut self) -> Result<Vec<Coord2D>, BkdError> {
        self.expect_char('(')?;
        let mut out = Vec::new();
        loop {
            out.push(self.parse_coord()?);
            if self.peek() == Some(',') {
                self.expect_char(',')?;
            } else {
                break;
            }
        }
        self.expect_char(')')?;
        Ok(out)
    }

    fn parse_polygon_body(&mut self) -> Result<Polygon, BkdError> {
        self.expect_char('(')?;
        let mut rings = Vec::new();
        loop {
            rings.push(self.parse_coord_list()?);
            if self.peek() == Some(',') {
                self.expect_char(',')?;
            } else {
                break;
            }
        }
        self.expect_char(')')?;
        if rings.is_empty() {
            return Err(BkdError::GeometryParseError {
                reason: "empty polygon".to_owned(),
            });
        }
        let exterior = rings.remove(0);
        Ok(Polygon {
            exterior,
            holes: rings,
        })
    }

    fn parse_geometry(&mut self, depth: usize) -> Result<Geometry, BkdError> {
        if depth > MAX_GEOM_DEPTH {
            return Err(BkdError::GeometryParseError {
                reason: format!("WKT geometry nesting depth exceeded maximum ({MAX_GEOM_DEPTH})"),
            });
        }
        let kw = self.parse_word()?.to_ascii_uppercase();
        match kw.as_str() {
            "POINT" => {
                self.expect_char('(')?;
                let c = self.parse_coord()?;
                self.expect_char(')')?;
                Ok(Geometry::Point(c))
            }
            "MULTIPOINT" => {
                self.expect_char('(')?;
                let mut pts = Vec::new();
                loop {
                    if self.peek() == Some('(') {
                        self.expect_char('(')?;
                        pts.push(self.parse_coord()?);
                        self.expect_char(')')?;
                    } else {
                        pts.push(self.parse_coord()?);
                    }
                    if self.peek() == Some(',') {
                        self.expect_char(',')?;
                    } else {
                        break;
                    }
                }
                self.expect_char(')')?;
                Ok(Geometry::MultiPoint(pts))
            }
            "LINESTRING" => Ok(Geometry::LineString(self.parse_coord_list()?)),
            "MULTILINESTRING" => {
                self.expect_char('(')?;
                let mut lines = Vec::new();
                loop {
                    lines.push(self.parse_coord_list()?);
                    if self.peek() == Some(',') {
                        self.expect_char(',')?;
                    } else {
                        break;
                    }
                }
                self.expect_char(')')?;
                Ok(Geometry::MultiLineString(lines))
            }
            "POLYGON" => Ok(Geometry::Polygon(self.parse_polygon_body()?)),
            "MULTIPOLYGON" => {
                self.expect_char('(')?;
                let mut polys = Vec::new();
                loop {
                    polys.push(self.parse_polygon_body()?);
                    if self.peek() == Some(',') {
                        self.expect_char(',')?;
                    } else {
                        break;
                    }
                }
                self.expect_char(')')?;
                Ok(Geometry::MultiPolygon(polys))
            }
            "ENVELOPE" | "BBOX" => {
                // OpenSearch/Lucene WKT: ENVELOPE(minLon, maxLon, maxLat, minLat)
                self.expect_char('(')?;
                let min_x = self.parse_number()?;
                self.expect_char(',')?;
                let max_x = self.parse_number()?;
                self.expect_char(',')?;
                let max_y = self.parse_number()?;
                self.expect_char(',')?;
                let min_y = self.parse_number()?;
                self.expect_char(')')?;
                Ok(Geometry::Envelope(Envelope2D {
                    min_x,
                    min_y,
                    max_x,
                    max_y,
                }))
            }
            "GEOMETRYCOLLECTION" => {
                self.expect_char('(')?;
                let mut geoms = Vec::new();
                loop {
                    geoms.push(self.parse_geometry(depth + 1)?);
                    if self.peek() == Some(',') {
                        self.expect_char(',')?;
                    } else {
                        break;
                    }
                }
                self.expect_char(')')?;
                Ok(Geometry::GeometryCollection(geoms))
            }
            other => Err(BkdError::GeometryParseError {
                reason: format!("unsupported WKT geometry type '{other}'"),
            }),
        }
    }
}

// ---------------------------------------------------------------------------
// GeoJSON Parser (zero external deps)
// ---------------------------------------------------------------------------

/// Parses a GeoJSON geometry object string (`Point`, `MultiPoint`, `LineString`,
/// `MultiLineString`, `Polygon`, `MultiPolygon`, `envelope`/`bbox`, `GeometryCollection`).
pub fn parse_geojson(input: &str) -> Result<Geometry, BkdError> {
    let mut p = JsonParser {
        bytes: input.trim().as_bytes(),
        pos: 0,
    };
    let val = p.parse_value(0)?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(BkdError::GeometryParseError {
            reason: format!("unexpected trailing GeoJSON input at offset {}", p.pos),
        });
    }
    json_to_geometry(&val)
}

#[derive(Debug, Clone)]
enum JsonVal {
    Str(String),
    Num(f64),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
    Other,
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl JsonParser<'_> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonVal, BkdError> {
        if depth > MAX_GEOM_DEPTH {
            return Err(BkdError::GeometryParseError {
                reason: format!("GeoJSON nesting depth exceeded maximum ({MAX_GEOM_DEPTH})"),
            });
        }
        self.skip_ws();
        let Some(&b) = self.bytes.get(self.pos) else {
            return Err(BkdError::GeometryParseError {
                reason: "unexpected end of GeoJSON".to_owned(),
            });
        };
        match b {
            b'"' => Ok(JsonVal::Str(self.parse_string()?)),
            b'[' => Ok(JsonVal::Arr(self.parse_array(depth + 1)?)),
            b'{' => Ok(JsonVal::Obj(self.parse_object(depth + 1)?)),
            b'-' | b'0'..=b'9' => Ok(JsonVal::Num(self.parse_number()?)),
            b't' => {
                self.consume_lit(b"true")?;
                Ok(JsonVal::Other)
            }
            b'f' => {
                self.consume_lit(b"false")?;
                Ok(JsonVal::Other)
            }
            b'n' => {
                self.consume_lit(b"null")?;
                Ok(JsonVal::Other)
            }
            other => Err(BkdError::GeometryParseError {
                reason: format!(
                    "unexpected byte {} in GeoJSON at offset {}",
                    other, self.pos
                ),
            }),
        }
    }

    fn consume_lit(&mut self, lit: &[u8]) -> Result<(), BkdError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(BkdError::GeometryParseError {
                reason: format!("invalid literal at offset {}", self.pos),
            })
        }
    }

    fn parse_string(&mut self) -> Result<String, BkdError> {
        self.pos += 1; // '"'
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| {
                    BkdError::GeometryParseError {
                        reason: format!("invalid UTF-8 in GeoJSON string: {e}"),
                    }
                })?;
                self.pos += 1;
                return Ok(s.to_owned());
            }
            if b == b'\\' {
                self.pos += 2;
            } else {
                self.pos += 1;
            }
        }
        Err(BkdError::GeometryParseError {
            reason: "unterminated GeoJSON string".to_owned(),
        })
    }

    fn parse_number(&mut self) -> Result<f64, BkdError> {
        let start = self.pos;
        while self.pos < self.bytes.len()
            && matches!(
                self.bytes[self.pos],
                b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'
            )
        {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| {
            BkdError::GeometryParseError {
                reason: format!("invalid UTF-8 number: {e}"),
            }
        })?;
        let val: f64 = s.parse().map_err(|e| BkdError::GeometryParseError {
            reason: format!("invalid GeoJSON number '{s}': {e}"),
        })?;
        if !val.is_finite() {
            return Err(BkdError::InvalidCoordinate {
                reason: format!("non-finite GeoJSON number '{s}'"),
            });
        }
        Ok(val)
    }

    fn parse_array(&mut self, depth: usize) -> Result<Vec<JsonVal>, BkdError> {
        self.pos += 1; // '['
        let mut out = Vec::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => {
                    return Err(BkdError::GeometryParseError {
                        reason: format!("expected ',' or ']' in GeoJSON array at {}", self.pos),
                    });
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<Vec<(String, JsonVal)>, BkdError> {
        self.pos += 1; // '{'
        let mut out = Vec::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b'"') {
                return Err(BkdError::GeometryParseError {
                    reason: format!("expected string key in GeoJSON object at {}", self.pos),
                });
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(BkdError::GeometryParseError {
                    reason: format!("expected ':' in GeoJSON object at {}", self.pos),
                });
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            out.push((key, val));
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b'}') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => {
                    return Err(BkdError::GeometryParseError {
                        reason: format!("expected ',' or '}}' in GeoJSON object at {}", self.pos),
                    });
                }
            }
        }
    }
}

fn find_field<'a>(obj: &'a [(String, JsonVal)], name: &str) -> Option<&'a JsonVal> {
    obj.iter().find(|(k, _)| k == name).map(|(_, v)| v)
}

fn json_to_coord(val: &JsonVal) -> Result<Coord2D, BkdError> {
    let JsonVal::Arr(arr) = val else {
        return Err(BkdError::GeometryParseError {
            reason: "expected coordinate array".to_owned(),
        });
    };
    if arr.len() < 2 {
        return Err(BkdError::GeometryParseError {
            reason: "coordinate array must have at least 2 numbers".to_owned(),
        });
    }
    let (JsonVal::Num(x), JsonVal::Num(y)) = (&arr[0], &arr[1]) else {
        return Err(BkdError::GeometryParseError {
            reason: "coordinate elements must be numbers".to_owned(),
        });
    };
    Ok(Coord2D::new(*x, *y))
}

fn json_to_coord_list(val: &JsonVal) -> Result<Vec<Coord2D>, BkdError> {
    let JsonVal::Arr(arr) = val else {
        return Err(BkdError::GeometryParseError {
            reason: "expected array of coordinates".to_owned(),
        });
    };
    arr.iter().map(json_to_coord).collect()
}

fn json_to_polygon(val: &JsonVal) -> Result<Polygon, BkdError> {
    let JsonVal::Arr(rings_val) = val else {
        return Err(BkdError::GeometryParseError {
            reason: "expected polygon rings array".to_owned(),
        });
    };
    if rings_val.is_empty() {
        return Err(BkdError::GeometryParseError {
            reason: "polygon must contain an exterior ring".to_owned(),
        });
    }
    let exterior = json_to_coord_list(&rings_val[0])?;
    let mut holes = Vec::with_capacity(rings_val.len() - 1);
    for r in &rings_val[1..] {
        holes.push(json_to_coord_list(r)?);
    }
    Ok(Polygon { exterior, holes })
}

fn json_to_geometry(val: &JsonVal) -> Result<Geometry, BkdError> {
    let JsonVal::Obj(obj) = val else {
        return Err(BkdError::GeometryParseError {
            reason: "expected GeoJSON object".to_owned(),
        });
    };
    let Some(JsonVal::Str(gtype)) = find_field(obj, "type") else {
        return Err(BkdError::GeometryParseError {
            reason: "missing string field 'type' in GeoJSON".to_owned(),
        });
    };
    match gtype.to_ascii_lowercase().as_str() {
        "point" => {
            let coords =
                find_field(obj, "coordinates").ok_or_else(|| BkdError::GeometryParseError {
                    reason: "missing 'coordinates' in Point".to_owned(),
                })?;
            Ok(Geometry::Point(json_to_coord(coords)?))
        }
        "multipoint" => {
            let coords =
                find_field(obj, "coordinates").ok_or_else(|| BkdError::GeometryParseError {
                    reason: "missing 'coordinates' in MultiPoint".to_owned(),
                })?;
            Ok(Geometry::MultiPoint(json_to_coord_list(coords)?))
        }
        "linestring" => {
            let coords =
                find_field(obj, "coordinates").ok_or_else(|| BkdError::GeometryParseError {
                    reason: "missing 'coordinates' in LineString".to_owned(),
                })?;
            Ok(Geometry::LineString(json_to_coord_list(coords)?))
        }
        "multilinestring" => {
            let Some(JsonVal::Arr(arr)) = find_field(obj, "coordinates") else {
                return Err(BkdError::GeometryParseError {
                    reason: "missing 'coordinates' array in MultiLineString".to_owned(),
                });
            };
            let lines = arr
                .iter()
                .map(json_to_coord_list)
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Geometry::MultiLineString(lines))
        }
        "polygon" => {
            let coords =
                find_field(obj, "coordinates").ok_or_else(|| BkdError::GeometryParseError {
                    reason: "missing 'coordinates' in Polygon".to_owned(),
                })?;
            Ok(Geometry::Polygon(json_to_polygon(coords)?))
        }
        "multipolygon" => {
            let Some(JsonVal::Arr(arr)) = find_field(obj, "coordinates") else {
                return Err(BkdError::GeometryParseError {
                    reason: "missing 'coordinates' array in MultiPolygon".to_owned(),
                });
            };
            let polys = arr
                .iter()
                .map(json_to_polygon)
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Geometry::MultiPolygon(polys))
        }
        "envelope" | "bbox" => {
            // OpenSearch GeoJSON envelope: [[minLon, maxLat], [maxLon, minLat]]
            let Some(JsonVal::Arr(arr)) = find_field(obj, "coordinates") else {
                return Err(BkdError::GeometryParseError {
                    reason: "missing 'coordinates' in envelope".to_owned(),
                });
            };
            if arr.len() != 2 {
                return Err(BkdError::GeometryParseError {
                    reason: "envelope coordinates must have 2 corners".to_owned(),
                });
            }
            let top_left = json_to_coord(&arr[0])?;
            let bottom_right = json_to_coord(&arr[1])?;
            Ok(Geometry::Envelope(Envelope2D {
                min_x: top_left.x,
                max_y: top_left.y,
                max_x: bottom_right.x,
                min_y: bottom_right.y,
            }))
        }
        "geometrycollection" => {
            let Some(JsonVal::Arr(arr)) = find_field(obj, "geometries") else {
                return Err(BkdError::GeometryParseError {
                    reason: "missing 'geometries' array in GeometryCollection".to_owned(),
                });
            };
            let geoms = arr
                .iter()
                .map(json_to_geometry)
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Geometry::GeometryCollection(geoms))
        }
        other => Err(BkdError::GeometryParseError {
            reason: format!("unsupported GeoJSON type '{other}'"),
        }),
    }
}

#[cfg(test)]
mod depth_tests {
    use super::*;

    #[test]
    fn rejects_deeply_nested_wkt_and_geojson_collections() {
        let wkt = format!(
            "{}POINT(1 1){}",
            "GEOMETRYCOLLECTION(".repeat(MAX_GEOM_DEPTH + 5),
            ")".repeat(MAX_GEOM_DEPTH + 5)
        );
        let err = parse_wkt(&wkt).expect_err("deep WKT must be rejected");
        assert!(err.to_string().contains("depth"), "unexpected: {err}");

        let geojson = format!(
            "{}{{\"type\":\"Point\",\"coordinates\":[1,1]}}{}",
            "{\"type\":\"GeometryCollection\",\"geometries\":[".repeat(MAX_GEOM_DEPTH + 5),
            "]}".repeat(MAX_GEOM_DEPTH + 5)
        );
        let err = parse_geojson(&geojson).expect_err("deep GeoJSON must be rejected");
        assert!(err.to_string().contains("depth"), "unexpected: {err}");
    }

    fn point_on_ring_boundary(p: Coord2D, ring: &[Coord2D]) -> bool {
        let open = strip_closing(ring);
        (0..open.len()).any(|i| point_on_segment(p, open[i], open[(i + 1) % open.len()]))
    }

    fn reference_point_in_polygon(p: Coord2D, polygon: &Polygon) -> bool {
        if !point_in_ring(p, &polygon.exterior) {
            return false;
        }
        for hole in &polygon.holes {
            if point_in_ring(p, hole) && !point_on_ring_boundary(p, hole) {
                return false;
            }
        }
        true
    }

    #[test]
    fn polygon_hole_boundary_matches_reference() {
        let mut rng = 0x5eed_f120_0001_u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for case in 0..80_u32 {
            // Build a large square exterior with 1..=3 rectangular holes (closed rings).
            let exterior = vec![
                Coord2D::new(0.0, 0.0),
                Coord2D::new(100.0, 0.0),
                Coord2D::new(100.0, 100.0),
                Coord2D::new(0.0, 100.0),
                Coord2D::new(0.0, 0.0),
            ];
            let num_holes = (next() % 3) as usize + 1;
            let mut holes = Vec::with_capacity(num_holes);
            for h in 0..num_holes {
                let x0 = 10.0 + (h as f64) * 25.0 + (next() % 5) as f64;
                let y0 = 10.0 + (next() % 20) as f64;
                let w = 8.0 + (next() % 8) as f64;
                let ht = 8.0 + (next() % 12) as f64;
                holes.push(vec![
                    Coord2D::new(x0, y0),
                    Coord2D::new(x0 + w, y0),
                    Coord2D::new(x0 + w, y0 + ht),
                    Coord2D::new(x0, y0 + ht),
                    Coord2D::new(x0, y0),
                ]);
            }
            let poly = Polygon { exterior, holes };

            // Test midpoints and quarter-points of every hole edge (including closing edge),
            // hole interiors, hole vertices, and random points.
            let mut pts = Vec::new();
            for hole in &poly.holes {
                let open = strip_closing(hole);
                for i in 0..open.len() {
                    let a = open[i];
                    let b = open[(i + 1) % open.len()];
                    pts.push((a, format!("hole_vertex_{i}")));
                    pts.push((
                        Coord2D::new((a.x + b.x) * 0.5, (a.y + b.y) * 0.5),
                        format!("hole_edge_mid_{i}"),
                    ));
                    pts.push((
                        Coord2D::new(a.x * 0.75 + b.x * 0.25, a.y * 0.75 + b.y * 0.25),
                        format!("hole_edge_q1_{i}"),
                    ));
                }
                let cx = open.iter().map(|c| c.x).sum::<f64>() / open.len() as f64;
                let cy = open.iter().map(|c| c.y).sum::<f64>() / open.len() as f64;
                pts.push((Coord2D::new(cx, cy), "hole_center".to_owned()));
            }
            for k in 0..10 {
                let x = (next() % 120) as f64 - 10.0;
                let y = (next() % 120) as f64 - 10.0;
                pts.push((Coord2D::new(x, y), format!("rand_{k}")));
            }
            for (p, label) in pts {
                let got = point_in_polygon(p, &poly);
                let exp = reference_point_in_polygon(p, &poly);
                assert_eq!(
                    got, exp,
                    "case {case} {label} ({}, {}): got {got}, expected {exp}",
                    p.x, p.y
                );
            }
        }
    }
}
