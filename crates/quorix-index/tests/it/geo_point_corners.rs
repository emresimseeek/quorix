//! Integration checks for `geo_point` single-point parsing, geohash corners, and WKT bounding boxes.

use quorix_index::mapping::geo_point::{
    EffectivePoint, PointRules, PointValue, geohash_bbox, is_valid_lat, is_valid_lon,
    normalize_point, one_point, one_point_at, parse_point_text_at, parse_wkt_bbox,
};

#[test]
fn one_point_reads_all_forms_without_range_checks() {
    let rules = PointRules::default();
    assert_eq!(
        one_point(&PointValue::Text("52,13"), rules).unwrap(),
        (52.0, 13.0)
    );
    assert_eq!(
        one_point(&PointValue::Text("u33"), rules).unwrap(),
        (52.03125, 12.65625)
    );
    assert_eq!(
        one_point(&PointValue::Text("POINT (13 52)"), rules).unwrap(),
        (52.0, 13.0)
    );
    assert_eq!(
        one_point(
            &PointValue::Array(vec![PointValue::Number(13.0), PointValue::Number(52.0)]),
            rules,
        )
        .unwrap(),
        (52.0, 13.0)
    );
    assert_eq!(
        one_point(
            &PointValue::Object(vec![
                ("lat", PointValue::Text("52")),
                ("lon", PointValue::Text("13")),
            ]),
            rules,
        )
        .unwrap(),
        (52.0, 13.0)
    );
    assert_eq!(
        one_point(
            &PointValue::Object(vec![("geohash", PointValue::Text("u33"))]),
            rules,
        )
        .unwrap(),
        (52.03125, 12.65625)
    );
    assert_eq!(
        one_point(
            &PointValue::Object(vec![
                ("type", PointValue::Text("Point")),
                (
                    "coordinates",
                    PointValue::Array(vec![PointValue::Number(13.0), PointValue::Number(52.0)]),
                ),
            ]),
            rules,
        )
        .unwrap(),
        (52.0, 13.0)
    );
    // Out-of-range coordinates are left to the query/sort validation_method.
    assert_eq!(
        one_point(&PointValue::Text("91,181"), rules).unwrap(),
        (91.0, 181.0)
    );
    assert!(one_point(&PointValue::Text("U33"), rules).is_err());
    assert!(
        one_point(
            &PointValue::Object(vec![
                ("lat", PointValue::Number(52.0)),
                ("lon", PointValue::Number(13.0)),
                ("x", PointValue::Number(1.0)),
            ]),
            rules,
        )
        .is_err()
    );
    assert!(
        one_point(
            &PointValue::Array(vec![PointValue::Text("13"), PointValue::Text("52")]),
            rules,
        )
        .is_err()
    );
}

#[test]
fn geohash_corners_wkt_bbox_and_normalization() {
    let (min_lat, max_lat, min_lon, max_lon) = geohash_bbox("u33").unwrap();
    assert!(max_lat > min_lat && max_lon > min_lon);
    assert_eq!(
        parse_point_text_at("u33", false, EffectivePoint::TopLeft).unwrap(),
        (max_lat, min_lon)
    );
    assert_eq!(
        parse_point_text_at("u33", false, EffectivePoint::BottomRight).unwrap(),
        (min_lat, max_lon)
    );
    assert_eq!(
        one_point_at(
            &PointValue::Object(vec![("geohash", PointValue::Text("u33"))]),
            PointRules::default(),
            EffectivePoint::TopRight,
        )
        .unwrap(),
        (max_lat, max_lon)
    );
    assert_eq!(
        parse_wkt_bbox("BBOX (10, 30, 60, 40)").unwrap(),
        ((60.0, 10.0), (40.0, 30.0))
    );
    assert_eq!(
        parse_wkt_bbox("POINT (1 2)").unwrap_err().reason,
        "failed to parse WKT bounding box. [POINT] found. expected [ENVELOPE]"
    );
    assert_eq!(normalize_point(91.0, 13.0, true, true), (89.0, -167.0));
    assert!(is_valid_lat(90.0) && !is_valid_lat(91.0));
    assert!(is_valid_lon(-180.0) && !is_valid_lon(181.0));
}
