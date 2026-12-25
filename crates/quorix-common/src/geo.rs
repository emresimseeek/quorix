//! Shared geographic distance formulas matching OpenSearch 3.10.1 (`GeoUtils`) and
//! Lucene 10.6.0 (`SloppyMath`).

/// WGS-84 mean Earth radius in meters (matches Lucene `SloppyMath.EARTH_MEAN_RADIUS_METERS`).
pub const EARTH_MEAN_RADIUS_METERS: f64 = 6_371_008.771_4;

/// Lucene `SloppyMath.haversinSortKey` intermediate value.
///
/// Always compares in the same order as [`haversin_meters`], masking the low three mantissa bits
/// to match Lucene's tie-breaking.
#[must_use]
#[inline]
pub fn haversin_sort_key(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let x1 = lat1.to_radians();
    let x2 = lat2.to_radians();
    let h1 = 1.0 - (x1 - x2).cos();
    let h2 = 1.0 - (lon1 - lon2).to_radians().cos();
    let h = h1 + x1.cos() * x2.cos() * h2;
    f64::from_bits(h.to_bits() & 0xFFFF_FFFF_FFFF_FFF8)
}

/// Great-circle distance in meters matching Lucene `SloppyMath.haversinMeters` /
/// OpenSearch `GeoUtils.arcDistance`.
#[must_use]
#[inline]
pub fn haversin_meters(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let sort_key = haversin_sort_key(lat1, lon1, lat2, lon2);
    2.0 * EARTH_MEAN_RADIUS_METERS * (sort_key * 0.5).sqrt().min(1.0).asin()
}

/// Equirectangular planar distance in meters matching OpenSearch `GeoUtils.planeDistance`.
#[must_use]
#[inline]
pub fn plane_distance_meters(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let x = (lon2 - lon1).to_radians() * ((lat1 + lat2) / 2.0).to_radians().cos();
    let y = (lat2 - lat1).to_radians();
    (x * x + y * y).sqrt() * EARTH_MEAN_RADIUS_METERS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn haversin_and_plane_match_opensearch_values() {
        assert_eq!(haversin_meters(52.0, 13.0, 52.0, 13.0), 0.0);
        assert_eq!(plane_distance_meters(52.0, 13.0, 52.0, 13.0), 0.0);
        let d = haversin_meters(52.0, 13.0, 52.03125, 12.65625);
        assert!((d - 23_779.634_392_795_5).abs() < 1e-6, "d={d}");
        // `GeoUtils.planeDistance` does not wrap `lon2 - lon1` across the dateline.
        let p = plane_distance_meters(0.0, 0.0, 10.0, 179.5);
        let q = plane_distance_meters(0.0, 0.0, 10.0, -179.5);
        assert!((p - q).abs() < 1e-6, "p={p}, q={q}");
    }
}
