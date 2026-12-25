//! Integration tests for unified `_geo_distance` sort parsing and validation.

use std::collections::BTreeMap;

use quorix_http::search_dsl::parse_search_request;
use quorix_query::GeoPoint;
use quorix_search::SortField;

fn parse(body: &str) -> quorix_common::QuorixResult<quorix_http::search_dsl::ParsedSearch> {
    parse_search_request(body.as_bytes(), &BTreeMap::new())
}

#[test]
fn geo_distance_sort_accepts_all_point_forms_and_validation() {
    for pt in [
        r#""52,13""#,
        r#""u33""#,
        r#""POINT (13 52)""#,
        r#"[13,52]"#,
        r#"{"lat":52,"lon":13}"#,
        r#"{"lat":"52","lon":"13"}"#,
        r#"{"geohash":"u33"}"#,
        r#"{"type":"Point","coordinates":[13,52]}"#,
        r#"[{"lat":1,"lon":2},"u33"]"#,
    ] {
        let body = format!(r#"{{"sort":[{{"_geo_distance":{{"g":{pt},"unit":"km"}}}}]}}"#);
        let parsed = parse(&body).unwrap_or_else(|e| panic!("point {pt}: {e}"));
        assert!(matches!(
            parsed.request.sort[0].field,
            SortField::GeoDistance(_)
        ));
    }

    let coerced =
        parse(r#"{"sort":[{"_geo_distance":{"g":"91,0","validation_method":"COERCE"}}]}"#).unwrap();
    let SortField::GeoDistance(spec) = &coerced.request.sort[0].field else {
        panic!("expected GeoDistance sort");
    };
    assert_eq!(spec.points, vec![GeoPoint::new(89.0, 180.0)]);
    assert_eq!(spec.unit, quorix_query::GeoDistanceUnit::Meters);

    let desc_default = parse(r#"{"sort":[{"_geo_distance":{"g":"0,0","order":"desc"}}]}"#).unwrap();
    assert_eq!(
        desc_default.request.sort[0].mode,
        quorix_search::SortMode::Max
    );

    let explicit_max = parse(r#"{"sort":[{"_geo_distance":{"g":"0,0","mode":"max"}}]}"#).unwrap();
    assert_eq!(
        explicit_max.request.sort[0].mode,
        quorix_search::SortMode::Max
    );

    let ignored = parse(
        r#"{"sort":[{"_geo_distance":{"g":"91,0","validation_method":"IGNORE_MALFORMED"}}]}"#,
    )
    .unwrap();
    let SortField::GeoDistance(spec) = &ignored.request.sort[0].field else {
        panic!("expected GeoDistance sort");
    };
    assert_eq!(spec.points, vec![GeoPoint::new(91.0, 0.0)]);

    for bad in [
        r#"{"sort":[{"_geo_distance":{"g":"91,0"}}]}"#,
        r#"{"sort":[{"_geo_distance":{"g":"U33"}}]}"#,
        r#"{"sort":[{"_geo_distance":{"g":[13,52,1]}}]}"#,
        r#"{"sort":[{"_geo_distance":{"g":{"lat":52,"lon":13,"x":1}}}]}"#,
        r#"{"sort":[{"_geo_distance":{"g":"0,0","foo":2}}]}"#,
        r#"{"sort":[{"_geo_distance":{"g":[]}}]}"#,
        r#"{"sort":[{"_geo_distance":{"g":{}}}]}"#,
    ] {
        assert!(parse(bad).is_err(), "expected error for {bad}");
    }
}
