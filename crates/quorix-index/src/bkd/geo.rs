//! 2D quantized `geo_point` (`(lat_u32, lon_u32)`) matching Lucene `GeoEncodingUtils`, and 2D
//! Cartesian `xy_point` (`(x_u32, y_u32)`) order-preserving BKD keys.
//!
//! Strictly 100% safe Rust.

use crate::bkd::format::BkdError;
use crate::bkd::keys::BKD_KEY_BYTES_1D;

/// Minimum valid geographic latitude in degrees.
pub const MIN_LATITUDE: f64 = -90.0;
/// Maximum valid geographic latitude in degrees.
pub const MAX_LATITUDE: f64 = 90.0;
/// Minimum valid geographic longitude in degrees.
pub const MIN_LONGITUDE: f64 = -180.0;
/// Maximum valid geographic longitude in degrees.
pub const MAX_LONGITUDE: f64 = 180.0;

/// Lucene `GeoEncodingUtils` latitude quantization scale: `2^32 / 180.0`.
const LAT_SCALE: f64 = (1_u64 << 32) as f64 / 180.0;
/// Lucene `GeoEncodingUtils` latitude dequantization scale: `180.0 / 2^32`.
const LAT_DECODE: f64 = 180.0 / (1_u64 << 32) as f64;
/// Lucene `GeoEncodingUtils` longitude quantization scale: `2^32 / 360.0`.
const LON_SCALE: f64 = (1_u64 << 32) as f64 / 360.0;
/// Lucene `GeoEncodingUtils` longitude dequantization scale: `360.0 / 2^32`.
const LON_DECODE: f64 = 360.0 / (1_u64 << 32) as f64;

const I32_SIGN_BIT: u32 = 1_u32 << 31;

/// Quantizes a geographic latitude in `[-90.0, 90.0]` into an order-preserving `u32`,
/// matching Lucene `GeoEncodingUtils.encodeLatitude` shifted to unsigned order.
#[inline]
pub fn quantize_lat(lat: f64) -> Result<u32, BkdError> {
    if !lat.is_finite() || !(MIN_LATITUDE..=MAX_LATITUDE).contains(&lat) {
        return Err(BkdError::InvalidCoordinate {
            reason: format!("latitude {lat} out of range [{MIN_LATITUDE}, {MAX_LATITUDE}]"),
        });
    }
    if lat == MAX_LATITUDE {
        return Ok(u32::MAX);
    }
    if lat == MIN_LATITUDE {
        return Ok(0);
    }
    let scaled = (lat * LAT_SCALE).floor();
    let clamped = scaled.clamp(i32::MIN as f64, i32::MAX as f64) as i32;
    Ok((clamped as u32) ^ I32_SIGN_BIT)
}

/// Quantizes a geographic longitude in `[-180.0, 180.0]` into an order-preserving `u32`,
/// matching Lucene `GeoEncodingUtils.encodeLongitude` shifted to unsigned order.
#[inline]
pub fn quantize_lon(lon: f64) -> Result<u32, BkdError> {
    if !lon.is_finite() || !(MIN_LONGITUDE..=MAX_LONGITUDE).contains(&lon) {
        return Err(BkdError::InvalidCoordinate {
            reason: format!("longitude {lon} out of range [{MIN_LONGITUDE}, {MAX_LONGITUDE}]"),
        });
    }
    if lon == MAX_LONGITUDE {
        return Ok(u32::MAX);
    }
    if lon == MIN_LONGITUDE {
        return Ok(0);
    }
    let scaled = (lon * LON_SCALE).floor();
    let clamped = scaled.clamp(i32::MIN as f64, i32::MAX as f64) as i32;
    Ok((clamped as u32) ^ I32_SIGN_BIT)
}

/// Rounds the lower bound `value` up to the grid, given its value rounded down: a point is stored
/// rounded down, so a bound between two steps leaves out the step below, as in Lucene.
#[inline]
fn quantize_ceil(value: f64, floor: u32, scale: f64) -> u32 {
    let scaled = value * scale;
    if scaled > scaled.floor() {
        floor.saturating_add(1)
    } else {
        floor
    }
}

/// Dequantizes a `u32` produced by [`quantize_lat`] back to degrees in `[-90.0, 90.0]`.
#[must_use]
#[inline]
pub fn dequantize_lat(encoded: u32) -> f64 {
    let signed = (encoded ^ I32_SIGN_BIT) as i32;
    (f64::from(signed) * LAT_DECODE).clamp(MIN_LATITUDE, MAX_LATITUDE)
}

/// Dequantizes a `u32` produced by [`quantize_lon`] back to degrees in `[-180.0, 180.0]`.
#[must_use]
#[inline]
pub fn dequantize_lon(encoded: u32) -> f64 {
    let signed = (encoded ^ I32_SIGN_BIT) as i32;
    (f64::from(signed) * LON_DECODE).clamp(MIN_LONGITUDE, MAX_LONGITUDE)
}

/// Sorts points like Lucene's `LatLonDocValuesField`: by latitude, then by the bits of the longitude,
/// where the eastern half comes first.
#[must_use]
#[inline]
pub fn encode_geo_point_order(lat: f64, lon: f64) -> (u32, u32) {
    (
        quantize_lat(lat).unwrap_or(0),
        quantize_lon(lon).unwrap_or(0) ^ I32_SIGN_BIT,
    )
}

/// Encodes `(lat, lon)` as an 8-byte 2D big-endian key `[lat_u32_be, lon_u32_be]`.
#[inline]
pub fn encode_geo_point(lat: f64, lon: f64) -> Result<[u8; BKD_KEY_BYTES_1D], BkdError> {
    let lat_q = quantize_lat(lat)?;
    let lon_q = quantize_lon(lon)?;
    let mut out = [0u8; BKD_KEY_BYTES_1D];
    out[0..4].copy_from_slice(&lat_q.to_be_bytes());
    out[4..8].copy_from_slice(&lon_q.to_be_bytes());
    Ok(out)
}

/// Decodes an 8-byte 2D big-endian key produced by [`encode_geo_point`] back to `(lat, lon)`.
#[must_use]
#[inline]
pub fn decode_geo_point(bytes: [u8; BKD_KEY_BYTES_1D]) -> (f64, f64) {
    let lat_q = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let lon_q = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    (dequantize_lat(lat_q), dequantize_lon(lon_q))
}

/// Encodes an IEEE-754 `f32` into an order-preserving `u32` (returns `None` for `NaN`).
///
/// Canonicalizes `-0.0` to `+0.0`.
#[must_use]
#[inline]
pub fn encode_f32_ordered(v: f32) -> Option<u32> {
    if v.is_nan() {
        return None;
    }
    let normalized = if v == 0.0 { 0.0_f32 } else { v };
    let bits = normalized.to_bits();
    if (bits >> 31) != 0 {
        Some(!bits)
    } else {
        Some(bits ^ I32_SIGN_BIT)
    }
}

/// Decodes an order-preserving `u32` produced by [`encode_f32_ordered`] back to `f32`.
#[must_use]
#[inline]
pub fn decode_f32_ordered(encoded: u32) -> f32 {
    let bits = if (encoded >> 31) != 0 {
        encoded ^ I32_SIGN_BIT
    } else {
        !encoded
    };
    f32::from_bits(bits)
}

/// Encodes a 2D Cartesian `xy_point` `(x, y)` as an 8-byte big-endian key `[x_u32_be, y_u32_be]`.
///
/// Returns `None` if either coordinate is `NaN`.
#[must_use]
#[inline]
pub fn encode_xy_point(x: f32, y: f32) -> Option<[u8; BKD_KEY_BYTES_1D]> {
    let x_q = encode_f32_ordered(x)?;
    let y_q = encode_f32_ordered(y)?;
    let mut out = [0u8; BKD_KEY_BYTES_1D];
    out[0..4].copy_from_slice(&x_q.to_be_bytes());
    out[4..8].copy_from_slice(&y_q.to_be_bytes());
    Some(out)
}

/// Decodes an 8-byte big-endian key produced by [`encode_xy_point`] back to `(x, y)`.
#[must_use]
#[inline]
pub fn decode_xy_point(bytes: [u8; BKD_KEY_BYTES_1D]) -> (f32, f32) {
    let x_q = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let y_q = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    (decode_f32_ordered(x_q), decode_f32_ordered(y_q))
}

/// Geographic bounding box in degrees. Supports dateline-crossing boxes where `min_lon > max_lon`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeoBoundingBox {
    /// Southern latitude bound (`[-90.0, 90.0]`).
    pub min_lat: f64,
    /// Northern latitude bound (`[-90.0, 90.0]`).
    pub max_lat: f64,
    /// Western longitude bound (`[-180.0, 180.0]`).
    pub min_lon: f64,
    /// Eastern longitude bound (`[-180.0, 180.0]`).
    pub max_lon: f64,
}

impl GeoBoundingBox {
    /// Creates and validates a geographic bounding box.
    ///
    /// Allows `min_lon > max_lon` to represent dateline-crossing (`±180°`) boxes.
    pub fn new(min_lat: f64, max_lat: f64, min_lon: f64, max_lon: f64) -> Result<Self, BkdError> {
        let _ = quantize_lat(min_lat)?;
        let _ = quantize_lat(max_lat)?;
        let _ = quantize_lon(min_lon)?;
        let _ = quantize_lon(max_lon)?;
        if min_lat > max_lat {
            return Err(BkdError::InvalidCoordinate {
                reason: format!("min_lat ({min_lat}) exceeds max_lat ({max_lat})"),
            });
        }
        Ok(Self {
            min_lat,
            max_lat,
            min_lon,
            max_lon,
        })
    }

    /// Returns `true` if this bounding box crosses the `±180°` dateline (`min_lon > max_lon`).
    #[must_use]
    #[inline]
    pub fn crosses_dateline(&self) -> bool {
        self.min_lon > self.max_lon
    }

    /// Splits a dateline-crossing bounding box into 1 (normal) or 2 (split at `±180°`) non-crossing
    /// boxes.
    #[must_use]
    pub fn split_dateline(&self) -> Vec<GeoBoundingBox> {
        if self.crosses_dateline() {
            vec![
                GeoBoundingBox {
                    min_lat: self.min_lat,
                    max_lat: self.max_lat,
                    min_lon: self.min_lon,
                    max_lon: MAX_LONGITUDE,
                },
                GeoBoundingBox {
                    min_lat: self.min_lat,
                    max_lat: self.max_lat,
                    min_lon: MIN_LONGITUDE,
                    max_lon: self.max_lon,
                },
            ]
        } else {
            vec![*self]
        }
    }

    /// Returns `true` if `(lat, lon)` lies inside this bounding box (handling dateline wrapping).
    #[must_use]
    #[inline]
    pub fn contains_point(&self, lat: f64, lon: f64) -> bool {
        if lat < self.min_lat || lat > self.max_lat {
            return false;
        }
        if self.crosses_dateline() {
            lon >= self.min_lon || lon <= self.max_lon
        } else {
            lon >= self.min_lon && lon <= self.max_lon
        }
    }

    /// Encodes a non-dateline-crossing box into quantized `(min_key, max_key)` 2D BKD bounds: the
    /// points whose stored value lies in the box.
    pub fn to_quantized_bounds(&self) -> Result<([u32; 2], [u32; 2]), BkdError> {
        if self.crosses_dateline() {
            return Err(BkdError::InvalidCoordinate {
                reason: "call split_dateline() before converting dateline-crossing box".to_owned(),
            });
        }
        Ok((
            [
                quantize_ceil(self.min_lat, quantize_lat(self.min_lat)?, LAT_SCALE),
                quantize_ceil(self.min_lon, quantize_lon(self.min_lon)?, LON_SCALE),
            ],
            [quantize_lat(self.max_lat)?, quantize_lon(self.max_lon)?],
        ))
    }
}

/// Splits a geographic bounding box at the `±180°` dateline when `min_lon > max_lon`.
#[must_use]
#[inline]
pub fn split_dateline_bbox(bbox: &GeoBoundingBox) -> Vec<GeoBoundingBox> {
    bbox.split_dateline()
}

/// 2D Cartesian bounding box for `xy_point` / `xy_shape` queries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XyBoundingBox {
    /// Minimum X coordinate.
    pub min_x: f32,
    /// Maximum X coordinate.
    pub max_x: f32,
    /// Minimum Y coordinate.
    pub min_y: f32,
    /// Maximum Y coordinate.
    pub max_y: f32,
}

impl XyBoundingBox {
    /// Creates and validates a Cartesian bounding box.
    pub fn new(min_x: f32, max_x: f32, min_y: f32, max_y: f32) -> Result<Self, BkdError> {
        if min_x.is_nan() || max_x.is_nan() || min_y.is_nan() || max_y.is_nan() {
            return Err(BkdError::InvalidCoordinate {
                reason: "xy bounding box contains NaN".to_owned(),
            });
        }
        if min_x > max_x || min_y > max_y {
            return Err(BkdError::InvalidCoordinate {
                reason: format!("invalid xy bounding box [{min_x},{max_x}] x [{min_y},{max_y}]"),
            });
        }
        Ok(Self {
            min_x,
            max_x,
            min_y,
            max_y,
        })
    }

    /// Returns `true` if `(x, y)` lies inside this box.
    #[must_use]
    #[inline]
    pub fn contains_point(&self, x: f32, y: f32) -> bool {
        x >= self.min_x && x <= self.max_x && y >= self.min_y && y <= self.max_y
    }

    /// Encodes this box into order-preserving 2D `u32` bounds `([min_x, min_y], [max_x, max_y])`.
    pub fn to_ordered_bounds(&self) -> Result<([u32; 2], [u32; 2]), BkdError> {
        let min_x = encode_f32_ordered(self.min_x).ok_or_else(|| BkdError::InvalidCoordinate {
            reason: "min_x is NaN".to_owned(),
        })?;
        let max_x = encode_f32_ordered(self.max_x).ok_or_else(|| BkdError::InvalidCoordinate {
            reason: "max_x is NaN".to_owned(),
        })?;
        let min_y = encode_f32_ordered(self.min_y).ok_or_else(|| BkdError::InvalidCoordinate {
            reason: "min_y is NaN".to_owned(),
        })?;
        let max_y = encode_f32_ordered(self.max_y).ok_or_else(|| BkdError::InvalidCoordinate {
            reason: "max_y is NaN".to_owned(),
        })?;
        Ok(([min_x, min_y], [max_x, max_y]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geo_point_quantization_monotonic_and_accurate() {
        let lats = [-90.0, -45.0, -0.0001, 0.0, 0.0001, 37.7749, 89.999, 90.0];
        for pair in lats.windows(2) {
            let a = quantize_lat(pair[0]).unwrap();
            let b = quantize_lat(pair[1]).unwrap();
            assert!(a < b, "lat {:?}: {} < {}", pair, a, b);
            let da = dequantize_lat(a);
            assert!(
                (da - pair[0]).abs() < 1e-6,
                "lat err: {} vs {}",
                da,
                pair[0]
            );
        }

        let lons = [-180.0, -122.4194, -0.0001, 0.0, 28.9784, 179.999, 180.0];
        for pair in lons.windows(2) {
            let a = quantize_lon(pair[0]).unwrap();
            let b = quantize_lon(pair[1]).unwrap();
            assert!(a < b, "lon {:?}: {} < {}", pair, a, b);
            let da = dequantize_lon(a);
            assert!(
                (da - pair[0]).abs() < 1e-6,
                "lon err: {} vs {}",
                da,
                pair[0]
            );
        }

        let encoded = encode_geo_point(41.0082, 28.9784).unwrap();
        let (lat, lon) = decode_geo_point(encoded);
        assert!((lat - 41.0082).abs() < 1e-6);
        assert!((lon - 28.9784).abs() < 1e-6);

        assert!(quantize_lat(-90.1).is_err());
        assert!(quantize_lat(90.1).is_err());
        assert!(quantize_lat(f64::NAN).is_err());
        assert!(quantize_lon(-180.1).is_err());
        assert!(quantize_lon(180.1).is_err());
        assert!(quantize_lon(f64::INFINITY).is_err());
    }

    #[test]
    fn xy_point_f32_ordered_round_trip() {
        assert_eq!(encode_f32_ordered(f32::NAN), None);
        assert_eq!(encode_f32_ordered(-0.0), encode_f32_ordered(0.0));

        let vals = [
            f32::NEG_INFINITY,
            -f32::MAX,
            -10.5,
            -f32::MIN_POSITIVE,
            0.0,
            f32::MIN_POSITIVE,
            10.5,
            f32::MAX,
            f32::INFINITY,
        ];
        for pair in vals.windows(2) {
            let a = encode_f32_ordered(pair[0]).unwrap();
            let b = encode_f32_ordered(pair[1]).unwrap();
            assert!(a < b);
            assert_eq!(decode_f32_ordered(a).to_bits(), pair[0].to_bits());
            assert_eq!(decode_f32_ordered(b).to_bits(), pair[1].to_bits());
        }

        let key = encode_xy_point(-3.5, 42.25).unwrap();
        assert_eq!(decode_xy_point(key), (-3.5, 42.25));
    }

    #[test]
    fn dateline_bbox_split() {
        let bbox = GeoBoundingBox::new(-10.0, 20.0, 170.0, -170.0).unwrap();
        assert!(bbox.crosses_dateline());
        assert!(bbox.contains_point(0.0, 175.0));
        assert!(bbox.contains_point(0.0, -175.0));
        assert!(!bbox.contains_point(0.0, 0.0));
        let split = split_dateline_bbox(&bbox);
        assert_eq!(split.len(), 2);
        assert_eq!(split[0].min_lon, 170.0);
        assert_eq!(split[0].max_lon, 180.0);
        assert_eq!(split[1].min_lon, -180.0);
        assert_eq!(split[1].max_lon, -170.0);
    }
}
