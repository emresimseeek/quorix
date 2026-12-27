//! Integration checks for `geo_point` single-point parsing, geohash corners, and WKT bounding boxes.

use quorix_index::mapping::geo_point::{PointRules, PointValue, one_point};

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
