//! Coordinate encodings: Lucene `GeoEncodingUtils` for geographic shapes and the sortable
//! float of `XYEncodingUtils` for cartesian ones.

const LAT_SCALE: f64 = (1u64 << 32) as f64 / 180.0;
const LAT_DECODE: f64 = 1.0 / LAT_SCALE;
const LON_SCALE: f64 = (1u64 << 32) as f64 / 360.0;
const LON_DECODE: f64 = 1.0 / LON_SCALE;

/// Encodes and decodes the coordinates of triangles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Coder {
    /// Cartesian (`xy_shape`) when true, geographic otherwise.
    pub cartesian: bool,
}

fn sortable_float(v: f64) -> i32 {
    let bits = (v as f32).to_bits() as i32;
    bits ^ ((bits >> 31) & 0x7fff_ffff)
}

fn float_of_sortable(i: i32) -> f64 {
    f64::from(f32::from_bits((i ^ ((i >> 31) & 0x7fff_ffff)) as u32))
}

impl Coder {
    /// Geographic coder.
    pub const GEO: Self = Self { cartesian: false };
    /// Cartesian coder.
    pub const XY: Self = Self { cartesian: true };

    /// Encodes an x (longitude) value, rounding down.
    #[must_use]
    pub fn enc_x(self, v: f64) -> i32 {
        if self.cartesian {
            return sortable_float(v);
        }
        let v = if v == 180.0 { 180.0_f64.next_down() } else { v };
        (v / LON_DECODE).floor() as i32
    }

    /// Encodes a y (latitude) value, rounding down.
    #[must_use]
    pub fn enc_y(self, v: f64) -> i32 {
        if self.cartesian {
            return sortable_float(v);
        }
        let v = if v == 90.0 { 90.0_f64.next_down() } else { v };
        (v / LAT_DECODE).floor() as i32
    }

    /// Encodes an x value, rounding up.
    #[must_use]
    pub fn enc_x_ceil(self, v: f64) -> i32 {
        if self.cartesian {
            return sortable_float(v);
        }
        let v = if v == 180.0 { 180.0_f64.next_down() } else { v };
        (v / LON_DECODE).ceil() as i32
    }

    /// Encodes a y value, rounding up.
    #[must_use]
    pub fn enc_y_ceil(self, v: f64) -> i32 {
        if self.cartesian {
            return sortable_float(v);
        }
        let v = if v == 90.0 { 90.0_f64.next_down() } else { v };
        (v / LAT_DECODE).ceil() as i32
    }

    /// Decodes an x value.
    #[must_use]
    pub fn dec_x(self, i: i32) -> f64 {
        if self.cartesian {
            float_of_sortable(i)
        } else {
            f64::from(i) * LON_DECODE
        }
    }

    /// Decodes a y value.
    #[must_use]
    pub fn dec_y(self, i: i32) -> f64 {
        if self.cartesian {
            float_of_sortable(i)
        } else {
            f64::from(i) * LAT_DECODE
        }
    }

    /// Quantizes a longitude the way a rectangle or point query does (rounding up).
    #[must_use]
    pub fn quantize_x_ceil(self, v: f64) -> f64 {
        self.dec_x(self.enc_x_ceil(v))
    }

    /// Quantizes a latitude the way a rectangle or point query does (rounding up).
    #[must_use]
    pub fn quantize_y_ceil(self, v: f64) -> f64 {
        self.dec_y(self.enc_y_ceil(v))
    }
}
