//! Order-preserving 8-byte big-endian sortable keys, key kinds, relation enum, and range queries
//! for 1D BKD-Trees.
//!
//! All encoded keys preserve numeric order under unsigned lexicographic byte comparison
//! (`memcmp` / `u64::from_be_bytes`).

use core::fmt;
use core::ops::Bound;

use crate::bkd::format::BkdError;

/// Fixed byte width of a 1D BKD sortable key (`i64`, `u64`, `f64`, `date`).
pub const BKD_KEY_BYTES_1D: usize = 8;

/// Fixed byte width of a 16-byte BKD sortable key (`ip`, `geo_shape`, `xy_shape`).
pub const BKD_KEY_BYTES_16: usize = 16;

/// Sign-bit flip mask converting two's-complement `i64` values to order-preserving `u64`.
const I64_SIGN_BIT: u64 = 1_u64 << 63;

/// Supported 1D BKD key encodings stored in [`crate::bkd::BkdFieldDirEntry::key_kind`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BkdKeyKind {
    /// Signed 64-bit integer (`i64`, sign-bit flipped big-endian).
    I64 = 0,
    /// Unsigned 64-bit integer (`u64`, direct big-endian).
    U64 = 1,
    /// IEEE-754 `f64` (NaN excluded, `-0.0` canonicalized to `+0.0`, sortable bit flip).
    F64 = 2,
    /// Millisecond Unix epoch timestamp encoded identically to [`Self::I64`].
    DateMillis = 3,
}

impl BkdKeyKind {
    /// Returns the wire discriminant byte (`0..=3`).
    #[must_use]
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Parses a wire discriminant byte into a [`BkdKeyKind`].
    pub fn try_from_u8(raw: u8) -> Result<Self, BkdError> {
        match raw {
            0 => Ok(Self::I64),
            1 => Ok(Self::U64),
            2 => Ok(Self::F64),
            3 => Ok(Self::DateMillis),
            _ => Err(BkdError::UnsupportedKeyKind { raw }),
        }
    }

    /// Returns the canonical lowercase name of this key kind.
    #[must_use]
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::I64 => "i64",
            Self::U64 => "u64",
            Self::F64 => "f64",
            Self::DateMillis => "date_millis",
        }
    }
}

/// Supported multi-dimensional (`2D`/`4D`) and 16-byte (`ip`) BKD key encodings stored in
/// [`crate::bkd::BkdFieldDirEntry::key_kind`] (`4..=10`).
///
/// Maximum encoded key width in bytes for multi-dimensional BKD fields (7D x 4B Lucene triangle).
pub const BKD_KEY_BYTES_ND_MAX: usize = 28;

/// Kept separate from [`BkdKeyKind`] to preserve 100% source compatibility with 1D exhaustive
/// matches in downstream crates.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BkdNdKeyKind {
    /// 16-byte order-preserving IPv4-mapped IPv6 (`::ffff:a.b.c.d`) key (`1D x 16B`).
    Ip = 4,
    /// 2D quantized geographic point `(lat_u32, lon_u32)` (`2D x 4B = 8B`).
    GeoPoint = 5,
    /// 2D Cartesian `xy_point` `(x_u32, y_u32)` (`2D x 4B = 8B`).
    XyPoint = 6,
    /// 4D geographic shape whole-geometry bounding box (legacy 1.0.0 format) (`4D x 4B = 16B`).
    GeoShape = 7,
    /// 4D Cartesian shape whole-geometry bounding box (legacy 1.0.0 format) (`4D x 4B = 16B`).
    XyShape = 8,
    /// 4D tessellated geographic shape triangle bounding box (`4D x 4B = 16B`).
    GeoShapeTri = 9,
    /// 4D tessellated Cartesian shape triangle bounding box (`4D x 4B = 16B`).
    XyShapeTri = 10,
}

impl BkdNdKeyKind {
    /// Returns the wire discriminant byte (`4..=10`).
    #[must_use]
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Parses a wire discriminant byte into a [`BkdNdKeyKind`].
    pub fn try_from_u8(raw: u8) -> Result<Self, BkdError> {
        match raw {
            4 => Ok(Self::Ip),
            5 => Ok(Self::GeoPoint),
            6 => Ok(Self::XyPoint),
            7 => Ok(Self::GeoShape),
            8 => Ok(Self::XyShape),
            9 => Ok(Self::GeoShapeTri),
            10 => Ok(Self::XyShapeTri),
            _ => Err(BkdError::UnsupportedKeyKind { raw }),
        }
    }

    /// Returns the expected `(num_dims, bytes_per_dim)` pair for this key kind.
    #[must_use]
    #[inline]
    pub const fn dimensions(self) -> (u8, u8) {
        match self {
            Self::Ip => (1, 16),
            Self::GeoPoint | Self::XyPoint => (2, 4),
            Self::GeoShape | Self::XyShape => (4, 4),
            Self::GeoShapeTri | Self::XyShapeTri => (7, 4),
        }
    }

    /// Returns `true` if `(num_dims, bytes_per_dim)` matches this key kind's wire layout.
    #[must_use]
    #[inline]
    pub const fn supports_dimensions(self, num_dims: u8, bytes_per_dim: u8) -> bool {
        let (expected_dims, expected_bpd) = self.dimensions();
        num_dims == expected_dims && bytes_per_dim == expected_bpd
    }

    /// Returns the canonical lowercase name of this key kind.
    #[must_use]
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Ip => "ip",
            Self::GeoPoint => "geo_point",
            Self::XyPoint => "xy_point",
            Self::GeoShape => "geo_shape",
            Self::XyShape => "xy_shape",
            Self::GeoShapeTri => "geo_shape_tri",
            Self::XyShapeTri => "xy_shape_tri",
        }
    }
}

impl fmt::Display for BkdNdKeyKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl TryFrom<u8> for BkdNdKeyKind {
    type Error = BkdError;

    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        Self::try_from_u8(raw)
    }
}

impl fmt::Display for BkdKeyKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl TryFrom<u8> for BkdKeyKind {
    type Error = BkdError;

    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        Self::try_from_u8(raw)
    }
}

/// Spatial relation between a BKD node/leaf bounding interval `[min, max]` and a query range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BkdRelation {
    /// Disjoint: no point inside the cell can satisfy the query.
    CellOutsideQuery,
    /// Fully contained: every point inside the cell satisfies the query (skip key decoding).
    CellInsideQuery,
    /// Partially overlapping: descend further or evaluate individual points in the leaf.
    CellCrossesQuery,
}

/// Encodes a signed `i64` into an order-preserving 8-byte big-endian key.
///
/// Covers the full `i64::MIN..=i64::MAX` range (also used for `date` and `date_nanos`).
#[must_use]
#[inline]
pub const fn encode_i64_key(v: i64) -> [u8; BKD_KEY_BYTES_1D] {
    ((v as u64) ^ I64_SIGN_BIT).to_be_bytes()
}

/// Decodes an 8-byte big-endian key produced by [`encode_i64_key`] back to `i64`.
#[must_use]
#[inline]
pub const fn decode_i64_key(bytes: [u8; BKD_KEY_BYTES_1D]) -> i64 {
    (u64::from_be_bytes(bytes) ^ I64_SIGN_BIT) as i64
}

/// Encodes an unsigned `u64` into an order-preserving 8-byte big-endian key.
#[must_use]
#[inline]
pub const fn encode_u64_key(v: u64) -> [u8; BKD_KEY_BYTES_1D] {
    v.to_be_bytes()
}

/// Decodes an 8-byte big-endian key produced by [`encode_u64_key`] back to `u64`.
#[must_use]
#[inline]
pub const fn decode_u64_key(bytes: [u8; BKD_KEY_BYTES_1D]) -> u64 {
    u64::from_be_bytes(bytes)
}

/// Encodes an epoch-millisecond timestamp (`i64`) into an order-preserving 8-byte big-endian key.
#[must_use]
#[inline]
pub const fn encode_date_millis_key(v: i64) -> [u8; BKD_KEY_BYTES_1D] {
    encode_i64_key(v)
}

/// Decodes an 8-byte big-endian key produced by [`encode_date_millis_key`] back to epoch millis.
#[must_use]
#[inline]
pub const fn decode_date_millis_key(bytes: [u8; BKD_KEY_BYTES_1D]) -> i64 {
    decode_i64_key(bytes)
}

/// Encodes an IEEE-754 `f64` into an order-preserving 8-byte big-endian sortable key.
///
/// - Returns `None` for `NaN` (`v.is_nan()`), which is never indexed in BKD per OpenSearch/Lucene
///   semantics.
/// - Canonicalizes `-0.0` to `+0.0` so `gte: 0.0` and `lte: 0.0` match `-0.0` identically to
///   IEEE-754 numeric equality (`-0.0 == +0.0`).
/// - Preserves strict ordering:
///   `-inf < -MAX < -1.0 < -subnormal < -0.0 == +0.0 < +subnormal < +1.0 < +MAX < +inf`.
#[must_use]
#[inline]
pub fn encode_f64_key(v: f64) -> Option<[u8; BKD_KEY_BYTES_1D]> {
    if v.is_nan() {
        return None;
    }
    let normalized = if v == 0.0 { 0.0_f64 } else { v };
    let bits = normalized.to_bits();
    let flipped = if (bits >> 63) != 0 {
        !bits
    } else {
        bits ^ I64_SIGN_BIT
    };
    Some(flipped.to_be_bytes())
}

/// Decodes an 8-byte big-endian sortable key produced by [`encode_f64_key`] back to `f64`.
///
/// Note that `-0.0` inputs were canonicalized to `+0.0` during encoding, so decoding returns
/// `+0.0`.
#[must_use]
#[inline]
pub fn decode_f64_key(bytes: [u8; BKD_KEY_BYTES_1D]) -> f64 {
    let flipped = u64::from_be_bytes(bytes);
    let bits = if (flipped >> 63) != 0 {
        flipped ^ I64_SIGN_BIT
    } else {
        !flipped
    };
    f64::from_bits(bits)
}

/// 1D BKD range query expressed over 8-byte big-endian order-preserving keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BkdRangeQuery {
    /// Lower range bound (inclusive, exclusive, or unbounded).
    pub lower: Bound<[u8; BKD_KEY_BYTES_1D]>,
    /// Upper range bound (inclusive, exclusive, or unbounded).
    pub upper: Bound<[u8; BKD_KEY_BYTES_1D]>,
}

impl BkdRangeQuery {
    /// Constructs a [`BkdRangeQuery`] directly from raw big-endian key bounds.
    #[must_use]
    #[inline]
    pub const fn new(
        lower: Bound<[u8; BKD_KEY_BYTES_1D]>,
        upper: Bound<[u8; BKD_KEY_BYTES_1D]>,
    ) -> Self {
        Self { lower, upper }
    }

    /// Constructs a query matching every indexed point (`-inf..=+inf`).
    #[must_use]
    #[inline]
    pub const fn all() -> Self {
        Self {
            lower: Bound::Unbounded,
            upper: Bound::Unbounded,
        }
    }

    /// Constructs a query that matches no points.
    #[must_use]
    #[inline]
    pub const fn empty() -> Self {
        Self {
            lower: Bound::Excluded([0xFF; BKD_KEY_BYTES_1D]),
            upper: Bound::Excluded([0x00; BKD_KEY_BYTES_1D]),
        }
    }

    /// Constructs an exact single-key match query.
    #[must_use]
    #[inline]
    pub const fn exact_key(key: [u8; BKD_KEY_BYTES_1D]) -> Self {
        Self {
            lower: Bound::Included(key),
            upper: Bound::Included(key),
        }
    }

    /// Constructs a range query over signed `i64` values.
    #[must_use]
    #[inline]
    pub const fn from_i64(lower: Bound<i64>, upper: Bound<i64>) -> Self {
        Self {
            lower: map_bound_const_i64(lower),
            upper: map_bound_const_i64(upper),
        }
    }

    /// Constructs an exact match query for a signed `i64` value.
    #[must_use]
    #[inline]
    pub const fn exact_i64(value: i64) -> Self {
        Self::exact_key(encode_i64_key(value))
    }

    /// Constructs a range query over unsigned `u64` values.
    #[must_use]
    #[inline]
    pub const fn from_u64(lower: Bound<u64>, upper: Bound<u64>) -> Self {
        Self {
            lower: map_bound_const_u64(lower),
            upper: map_bound_const_u64(upper),
        }
    }

    /// Constructs an exact match query for an unsigned `u64` value.
    #[must_use]
    #[inline]
    pub const fn exact_u64(value: u64) -> Self {
        Self::exact_key(encode_u64_key(value))
    }

    /// Constructs a range query over IEEE-754 `f64` values.
    ///
    /// If either bound is `NaN`, returns [`Self::empty`]. Both `-0.0` and `+0.0` are canonicalized
    /// to `+0.0` so range boundaries behave consistently with IEEE-754 equality.
    #[must_use]
    #[inline]
    pub fn from_f64(lower: Bound<f64>, upper: Bound<f64>) -> Self {
        let lo = match lower {
            Bound::Unbounded => Bound::Unbounded,
            Bound::Included(v) => match encode_f64_key(v) {
                Some(k) => Bound::Included(k),
                None => return Self::empty(),
            },
            Bound::Excluded(v) => match encode_f64_key(v) {
                Some(k) => Bound::Excluded(k),
                None => return Self::empty(),
            },
        };
        let hi = match upper {
            Bound::Unbounded => Bound::Unbounded,
            Bound::Included(v) => match encode_f64_key(v) {
                Some(k) => Bound::Included(k),
                None => return Self::empty(),
            },
            Bound::Excluded(v) => match encode_f64_key(v) {
                Some(k) => Bound::Excluded(k),
                None => return Self::empty(),
            },
        };
        Self {
            lower: lo,
            upper: hi,
        }
    }

    /// Constructs an exact match query for an IEEE-754 `f64` value (`NaN` returns empty).
    #[must_use]
    #[inline]
    pub fn exact_f64(value: f64) -> Self {
        match encode_f64_key(value) {
            Some(key) => Self::exact_key(key),
            None => Self::empty(),
        }
    }

    /// Constructs a range query over epoch-millisecond timestamps.
    #[must_use]
    #[inline]
    pub const fn from_date_millis(lower: Bound<i64>, upper: Bound<i64>) -> Self {
        Self::from_i64(lower, upper)
    }

    /// Constructs an exact match query for an epoch-millisecond timestamp.
    #[must_use]
    #[inline]
    pub const fn exact_date_millis(millis: i64) -> Self {
        Self::exact_i64(millis)
    }

    /// Converts this query into tight inclusive sortable `u64` bounds, returning `None` if empty.
    #[must_use]
    #[inline]
    pub const fn to_inclusive_u64(&self) -> Option<(u64, u64)> {
        let lo = match self.lower {
            Bound::Unbounded => 0,
            Bound::Included(k) => u64::from_be_bytes(k),
            Bound::Excluded(k) => match u64::from_be_bytes(k).checked_add(1) {
                Some(next) => next,
                None => return None,
            },
        };
        let hi = match self.upper {
            Bound::Unbounded => u64::MAX,
            Bound::Included(k) => u64::from_be_bytes(k),
            Bound::Excluded(k) => match u64::from_be_bytes(k).checked_sub(1) {
                Some(prev) => prev,
                None => return None,
            },
        };
        if lo > hi { None } else { Some((lo, hi)) }
    }

    /// Converts this query into tight inclusive big-endian key bounds, returning `None` if empty.
    #[must_use]
    #[inline]
    pub const fn to_inclusive_keys(
        &self,
    ) -> Option<([u8; BKD_KEY_BYTES_1D], [u8; BKD_KEY_BYTES_1D])> {
        match self.to_inclusive_u64() {
            Some((lo, hi)) => Some((lo.to_be_bytes(), hi.to_be_bytes())),
            None => None,
        }
    }

    /// Returns `true` if no key can ever satisfy this range query.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.to_inclusive_u64().is_none()
    }

    /// Returns `true` if the encoded 8-byte big-endian `key` falls inside this query range.
    #[must_use]
    #[inline]
    pub const fn matches_key(&self, key: [u8; BKD_KEY_BYTES_1D]) -> bool {
        match self.to_inclusive_u64() {
            Some((lo, hi)) => {
                let k = u64::from_be_bytes(key);
                k >= lo && k <= hi
            }
            None => false,
        }
    }

    /// Classifies a closed key interval `[cell_min, cell_max]` against this query.
    #[must_use]
    #[inline]
    pub const fn relate_cell(
        &self,
        cell_min: [u8; BKD_KEY_BYTES_1D],
        cell_max: [u8; BKD_KEY_BYTES_1D],
    ) -> BkdRelation {
        match self.to_inclusive_u64() {
            Some((lo, hi)) => Self::relate_u64_bounds(
                lo,
                hi,
                u64::from_be_bytes(cell_min),
                u64::from_be_bytes(cell_max),
            ),
            None => BkdRelation::CellOutsideQuery,
        }
    }

    #[inline]
    pub(crate) const fn relate_u64_bounds(
        lo: u64,
        hi: u64,
        cell_min: u64,
        cell_max: u64,
    ) -> BkdRelation {
        if cell_max < lo || cell_min > hi {
            BkdRelation::CellOutsideQuery
        } else if cell_min >= lo && cell_max <= hi {
            BkdRelation::CellInsideQuery
        } else {
            BkdRelation::CellCrossesQuery
        }
    }
}

#[inline]
const fn map_bound_const_i64(bound: Bound<i64>) -> Bound<[u8; BKD_KEY_BYTES_1D]> {
    match bound {
        Bound::Unbounded => Bound::Unbounded,
        Bound::Included(v) => Bound::Included(encode_i64_key(v)),
        Bound::Excluded(v) => Bound::Excluded(encode_i64_key(v)),
    }
}

#[inline]
const fn map_bound_const_u64(bound: Bound<u64>) -> Bound<[u8; BKD_KEY_BYTES_1D]> {
    match bound {
        Bound::Unbounded => Bound::Unbounded,
        Bound::Included(v) => Bound::Included(encode_u64_key(v)),
        Bound::Excluded(v) => Bound::Excluded(encode_u64_key(v)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i64_u64_and_date_keys_round_trip_and_preserve_order() {
        let i64_values = [
            i64::MIN,
            i64::MIN + 1,
            -1_000_000_000_000_i64,
            -1,
            0,
            1,
            1_000_000_000_000_i64,
            i64::MAX - 1,
            i64::MAX,
        ];
        for pair in i64_values.windows(2) {
            let a = encode_i64_key(pair[0]);
            let b = encode_i64_key(pair[1]);
            assert!(a < b, "expected {:?} < {:?} for {:?}", a, b, pair);
            assert_eq!(decode_i64_key(a), pair[0]);
            assert_eq!(decode_i64_key(b), pair[1]);
            assert_eq!(encode_date_millis_key(pair[0]), a);
            assert_eq!(decode_date_millis_key(a), pair[0]);
        }

        let u64_values = [
            0_u64,
            1,
            i64::MAX as u64,
            (i64::MAX as u64) + 1,
            u64::MAX - 1,
            u64::MAX,
        ];
        for pair in u64_values.windows(2) {
            let a = encode_u64_key(pair[0]);
            let b = encode_u64_key(pair[1]);
            assert!(a < b, "expected {:?} < {:?} for {:?}", a, b, pair);
            assert_eq!(decode_u64_key(a), pair[0]);
            assert_eq!(decode_u64_key(b), pair[1]);
        }
    }

    #[test]
    fn f64_keys_preserve_strict_order_canonicalize_neg_zero_and_exclude_nan() {
        assert_eq!(encode_f64_key(f64::NAN), None);
        assert_eq!(encode_f64_key(-f64::NAN), None);
        assert_eq!(encode_f64_key(f64::from_bits(0x7FF0_0000_0000_0001)), None);
        assert_eq!(encode_f64_key(f64::from_bits(0xFFF8_0000_0000_0001)), None);

        let neg_zero = encode_f64_key(-0.0).expect("-0.0");
        let pos_zero = encode_f64_key(0.0).expect("+0.0");
        assert_eq!(neg_zero, pos_zero);
        assert_eq!(decode_f64_key(neg_zero).to_bits(), 0.0_f64.to_bits());

        let ordered = [
            f64::NEG_INFINITY,
            -f64::MAX,
            -1.0,
            -f64::MIN_POSITIVE,
            -f64::from_bits(1),
            0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1.0,
            f64::MAX,
            f64::INFINITY,
        ];
        for pair in ordered.windows(2) {
            let a = encode_f64_key(pair[0]).expect("finite/inf");
            let b = encode_f64_key(pair[1]).expect("finite/inf");
            assert!(a < b, "expected {:?} < {:?} for {:?}", a, b, pair);
            assert_eq!(decode_f64_key(a).to_bits(), pair[0].to_bits());
            assert_eq!(decode_f64_key(b).to_bits(), pair[1].to_bits());
        }
    }

    #[test]
    fn range_query_boundaries_and_relations() {
        assert!(BkdRangeQuery::empty().is_empty());
        assert!(BkdRangeQuery::from_i64(Bound::Excluded(i64::MAX), Bound::Unbounded).is_empty());
        assert!(BkdRangeQuery::from_i64(Bound::Unbounded, Bound::Excluded(i64::MIN)).is_empty());
        assert!(BkdRangeQuery::from_u64(Bound::Unbounded, Bound::Excluded(0)).is_empty());
        assert!(BkdRangeQuery::from_u64(Bound::Excluded(u64::MAX), Bound::Unbounded).is_empty());
        assert!(BkdRangeQuery::from_f64(Bound::Included(f64::NAN), Bound::Unbounded).is_empty());
        assert!(BkdRangeQuery::from_f64(Bound::Unbounded, Bound::Excluded(f64::NAN)).is_empty());
        assert!(BkdRangeQuery::exact_f64(f64::NAN).is_empty());

        let zero_q = BkdRangeQuery::exact_f64(0.0);
        assert!(zero_q.matches_key(encode_f64_key(-0.0).expect("-0.0")));
        assert!(zero_q.matches_key(encode_f64_key(0.0).expect("+0.0")));
        assert!(
            !BkdRangeQuery::from_f64(Bound::Excluded(-0.0), Bound::Unbounded)
                .matches_key(encode_f64_key(0.0).expect("+0.0"))
        );
        assert!(
            !BkdRangeQuery::from_f64(Bound::Unbounded, Bound::Excluded(0.0))
                .matches_key(encode_f64_key(-0.0).expect("-0.0"))
        );

        let q = BkdRangeQuery::from_i64(Bound::Included(10), Bound::Included(20));
        assert_eq!(
            q.relate_cell(encode_i64_key(0), encode_i64_key(9)),
            BkdRelation::CellOutsideQuery
        );
        assert_eq!(
            q.relate_cell(encode_i64_key(21), encode_i64_key(30)),
            BkdRelation::CellOutsideQuery
        );
        assert_eq!(
            q.relate_cell(encode_i64_key(10), encode_i64_key(20)),
            BkdRelation::CellInsideQuery
        );
        assert_eq!(
            q.relate_cell(encode_i64_key(12), encode_i64_key(18)),
            BkdRelation::CellInsideQuery
        );
        assert_eq!(
            q.relate_cell(encode_i64_key(5), encode_i64_key(10)),
            BkdRelation::CellCrossesQuery
        );
        assert_eq!(
            q.relate_cell(encode_i64_key(20), encode_i64_key(25)),
            BkdRelation::CellCrossesQuery
        );
        assert_eq!(
            q.relate_cell(encode_i64_key(5), encode_i64_key(25)),
            BkdRelation::CellCrossesQuery
        );
    }

    #[test]
    fn key_kind_round_trip() {
        for raw in 0..=3_u8 {
            let kind = BkdKeyKind::try_from_u8(raw).expect("valid kind");
            assert_eq!(kind.as_u8(), raw);
            assert_eq!(BkdKeyKind::try_from(raw), Ok(kind));
            assert_eq!(kind.to_string(), kind.name());
        }
        assert_eq!(
            BkdKeyKind::try_from_u8(4),
            Err(BkdError::UnsupportedKeyKind { raw: 4 })
        );
        for raw in 4..=10_u8 {
            let kind = BkdNdKeyKind::try_from_u8(raw).expect("valid ND kind");
            assert_eq!(kind.as_u8(), raw);
            assert_eq!(BkdNdKeyKind::try_from(raw), Ok(kind));
            assert_eq!(kind.to_string(), kind.name());
            let (d, b) = kind.dimensions();
            assert!(kind.supports_dimensions(d, b));
        }
        assert_eq!(
            BkdNdKeyKind::try_from_u8(11),
            Err(BkdError::UnsupportedKeyKind { raw: 11 })
        );
    }
}
