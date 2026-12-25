//! Integration tests for unified geo point parsing in aggregations.

use quorix_agg::{AggKind, parse_aggs};
use quorix_index::mapping::geo_point::geohash_bbox;

#[test]
fn geo_distance_agg_matches_opensearch_builder_rules() {
    for origin in [
        r#""52,13""#,
        r#""u33""#,
        r#""POINT (13 52)""#,
        r#"[13,52]"#,
        r#"["13","52"]"#,
        r#"{"lat":52,"lon":13}"#,
        r#"{"lat":52,"lon":13,"x":1}"#,
        r#"[]"#,
        r#""91,13""#,
    ] {
        let json = format!(
            r#"{{"a":{{"geo_distance":{{"field":"g","origin":{origin},"unit":"km","ranges":[{{"to":100}}]}}}}}}"#
        );
        let tree = parse_aggs(&json).unwrap_or_else(|e| panic!("origin {origin}: {e}"));
        assert!(matches!(tree.aggs["a"].kind, AggKind::GeoDistance(_)));
    }
    for bad in [
        r#"{"lat":"52","lon":"13"}"#,
        r#"{"geohash":"u33"}"#,
        r#"{"type":"Point","coordinates":[13,52]}"#,
        r#""U33""#,
        r#""POINT (13""#,
        r#"[13,52,5]"#,
        r#"{}"#,
    ] {
        let json = format!(
            r#"{{"a":{{"geo_distance":{{"field":"g","origin":{bad},"unit":"km","ranges":[{{"to":100}}]}}}}}}"#
        );
        assert!(parse_aggs(&json).is_err(), "expected error for {bad}");
    }
}

#[test]
fn geohash_grid_accepts_distance_precision() {
    for (prec, expected) in [(r#""10km""#, 5), (r#""1m""#, 11), (r#""3""#, 3)] {
        let json = format!(r#"{{"a":{{"geohash_grid":{{"field":"g","precision":{prec}}}}}}}"#);
        let tree = parse_aggs(&json).unwrap_or_else(|e| panic!("precision {prec}: {e}"));
        let AggKind::GeohashGrid(spec) = &tree.aggs["a"].kind else {
            panic!("expected GeohashGrid");
        };
        assert_eq!(spec.precision, expected, "precision {prec}");
    }
    for bad in [r#""x""#, "0", "13"] {
        let json = format!(r#"{{"a":{{"geohash_grid":{{"field":"g","precision":{bad}}}}}}}"#);
        assert!(parse_aggs(&json).is_err(), "expected error for {bad}");
    }
}

#[test]
fn geo_grid_bounds_use_effective_corners_and_wkt() {
    let (min_lat, max_lat, min_lon, max_lon) = geohash_bbox("u33").unwrap();
    let tree = parse_aggs(
        r#"{"a":{"geohash_grid":{"field":"g","precision":3,"bounds":{"top_left":"u33","bottom_right":"u33"}}}}"#,
    )
    .unwrap();
    let AggKind::GeohashGrid(spec) = &tree.aggs["a"].kind else {
        panic!("expected GeohashGrid");
    };
    let bounds = spec.bounds.as_ref().unwrap();
    assert_eq!(
        (bounds.top_left.lat, bounds.top_left.lon),
        (max_lat, min_lon)
    );
    assert_eq!(
        (bounds.bottom_right.lat, bounds.bottom_right.lon),
        (min_lat, max_lon)
    );

    let wkt_tree = parse_aggs(
        r#"{"a":{"geotile_grid":{"field":"g","precision":5,"bounds":{"wkt":"BBOX (10, 30, 60, 40)"}}}}"#,
    )
    .unwrap();
    let AggKind::GeotileGrid(tile) = &wkt_tree.aggs["a"].kind else {
        panic!("expected GeotileGrid");
    };
    let b = tile.bounds.as_ref().unwrap();
    assert_eq!((b.top_left.lat, b.top_left.lon), (60.0, 10.0));
    assert_eq!((b.bottom_right.lat, b.bottom_right.lon), (40.0, 30.0));

    assert!(
        parse_aggs(
            r#"{"a":{"geohash_grid":{"field":"g","precision":3,"bounds":{"wkt":"BBOX (10, 30, 60, 40)","top":1}}}}"#
        )
        .is_err()
    );
    assert!(
        parse_aggs(
            r#"{"a":{"geohash_grid":{"field":"g","precision":3,"bounds":{"top":60,"left":10,"bottom":40,"right":30,"x":1}}}}"#
        )
        .is_err()
    );
}
