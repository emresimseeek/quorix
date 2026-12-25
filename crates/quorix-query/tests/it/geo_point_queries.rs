//! Integration tests for unified geo point parsing and validation in Query DSL.

use quorix_index::mapping::geo_point::geohash_bbox;
use quorix_query::{DistanceOrigin, GeoPoint, GeoValidationMethod, Query, parse_query_dsl};

#[test]
fn geo_bounding_box_supports_all_corners_wkt_and_validation() {
    let (min_lat, max_lat, min_lon, max_lon) = geohash_bbox("u33").unwrap();
    let Query::GeoBoundingBox(cell) =
        parse_query_dsl(r#"{"geo_bounding_box":{"g":{"top_left":"u33","bottom_right":"u33"}}}"#)
            .unwrap()
    else {
        panic!("expected GeoBoundingBox");
    };
    assert_eq!(cell.top_left, GeoPoint::new(max_lat, min_lon));
    assert_eq!(cell.bottom_right, GeoPoint::new(min_lat, max_lon));

    let Query::GeoBoundingBox(trbl) = parse_query_dsl(
        r#"{"geo_bounding_box":{"g":{"top_right":"60,30","bottom_left":"40,10"}}}"#,
    )
    .unwrap() else {
        panic!("expected GeoBoundingBox");
    };
    assert_eq!(trbl.top_left, GeoPoint::new(60.0, 10.0));
    assert_eq!(trbl.bottom_right, GeoPoint::new(40.0, 30.0));

    let Query::GeoBoundingBox(wkt) =
        parse_query_dsl(r#"{"geo_bounding_box":{"g":{"wkt":"bbox (10, 30, 60, 40)"}}}"#).unwrap()
    else {
        panic!("expected GeoBoundingBox");
    };
    assert_eq!(wkt.top_left, GeoPoint::new(60.0, 10.0));
    assert_eq!(wkt.bottom_right, GeoPoint::new(40.0, 30.0));

    assert!(parse_query_dsl(r#"{"geo_bounding_box":{"g":{"wkt":"POINT (1 2)"}}}"#).is_err());
    assert!(
        parse_query_dsl(r#"{"geo_bounding_box":{"g":{"wkt":"BBOX (10, 30, 60, 40)","top":1}}}"#)
            .is_err()
    );
    assert!(
        parse_query_dsl(
            r#"{"geo_bounding_box":{"g":{"top":60,"left":10,"bottom":40,"right":30,"x":1}}}"#
        )
        .is_err()
    );
    assert!(
        parse_query_dsl(
            r#"{"geo_bounding_box":{"g":{"top":60,"left":10,"bottom":40,"right":30},"foo":1}}"#
        )
        .is_err()
    );
    assert!(
        parse_query_dsl(
            r#"{"geo_bounding_box":{"g":{"top":95,"left":10,"bottom":40,"right":30}}}"#
        )
        .is_err()
    );

    let Query::GeoBoundingBox(coerced) = parse_query_dsl(
        r#"{"geo_bounding_box":{"g":{"top":95,"left":10,"bottom":40,"right":30},"validation_method":"COERCE"}}"#,
    )
    .unwrap() else {
        panic!("expected GeoBoundingBox");
    };
    assert_eq!(coerced.validation_method, GeoValidationMethod::Coerce);
    assert_eq!(coerced.top_left, GeoPoint::new(85.0, -170.0));

    let Query::GeoBoundingBox(ignored) = parse_query_dsl(
        r#"{"geo_bounding_box":{"g":{"top":95,"left":10,"bottom":40,"right":30},"validation_method":"IGNORE_MALFORMED"}}"#,
    )
    .unwrap() else {
        panic!("expected GeoBoundingBox");
    };
    assert_eq!(
        ignored.validation_method,
        GeoValidationMethod::IgnoreMalformed
    );
    assert!(ignored.to_bbox().is_err());

    assert!(
        parse_query_dsl(r#"{"geo_bounding_box":{"g":{"top_left":"u3","bottom_right":"u0"}}}"#)
            .is_err()
    );
}

#[test]
fn geo_distance_polygon_and_origins_use_shared_point_reader() {
    let Query::GeoDistance(d_gh) =
        parse_query_dsl(r#"{"geo_distance":{"distance":100,"unit":"km","g":{"geohash":"u33"}}}"#)
            .unwrap()
    else {
        panic!("expected GeoDistance");
    };
    assert_eq!(d_gh.point, GeoPoint::new(52.03125, 12.65625));
    assert_eq!(d_gh.distance_meters, 100_000.0);

    let Query::GeoDistance(d_dot) =
        parse_query_dsl(r#"{"geo_distance":{"distance":"100km","g.lat":52,"g.lon":13}}"#).unwrap()
    else {
        panic!("expected GeoDistance");
    };
    assert_eq!(d_dot.point, GeoPoint::new(52.0, 13.0));

    let Query::GeoDistance(d_coerced) = parse_query_dsl(
        r#"{"geo_distance":{"distance":"9000km","g":"91,13","validation_method":"COERCE"}}"#,
    )
    .unwrap() else {
        panic!("expected GeoDistance");
    };
    assert_eq!(d_coerced.point, GeoPoint::new(89.0, -167.0));

    assert!(parse_query_dsl(r#"{"geo_distance":{"distance":"100km","g":"91,13"}}"#).is_err());
    assert!(parse_query_dsl(r#"{"geo_distance":{"distance":0,"g":"1,1"}}"#).is_err());
    assert!(parse_query_dsl(r#"{"geo_distance":{"distance":"1km","g":["13","52"]}}"#).is_err());
    assert!(
        parse_query_dsl(r#"{"geo_distance":{"distance":"1km","g":{"lat":52,"lon":13,"x":1}}}"#)
            .is_err()
    );
    assert!(
        parse_query_dsl(
            r#"{"geo_distance":{"distance":"1km","g":{"type":"Point","coordinates":[13,52]}}}"#
        )
        .is_err()
    );
    assert!(parse_query_dsl(r#"{"geo_distance":{"distance":"1km","g":5}}"#).is_ok());
    assert!(parse_query_dsl(r#"{"geo_distance":{"distance":"1km","g":"1,1","foo":1}}"#).is_err());

    let Query::GeoPolygon(poly) = parse_query_dsl(
        r#"{"geo_polygon":{"g":{"points":["u33",{"type":"Point","coordinates":[13,52]},[30,40]]},"validation_method":"STRICT"}}"#,
    )
    .unwrap() else {
        panic!("expected GeoPolygon");
    };
    assert_eq!(poly.points.len(), 3);
    assert!(
        parse_query_dsl(r#"{"geo_polygon":{"g":{"points":["91,13",[30,40],[10,30]]}}}"#).is_err()
    );
    assert!(
        parse_query_dsl(r#"{"geo_polygon":{"g":{"points":["60,10","60,30","40,30"],"x":1}}}"#)
            .is_err()
    );

    let Query::DistanceFeature(df) =
        parse_query_dsl(r#"{"distance_feature":{"field":"g","origin":"u33","pivot":"100km"}}"#)
            .unwrap()
    else {
        panic!("expected DistanceFeature");
    };
    assert_eq!(
        df.origin,
        DistanceOrigin::GeoPoint(GeoPoint::new(52.03125, 12.65625))
    );

    let Query::FunctionScore(fs) = parse_query_dsl(
        r#"{"function_score":{"gauss":{"g":{"origin":"u33","scale":"100km","offset":"1km"}}}}"#,
    )
    .unwrap() else {
        panic!("expected FunctionScore");
    };
    assert_eq!(fs.functions.len(), 1);
}
