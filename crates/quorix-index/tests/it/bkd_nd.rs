//! Integration tests for Section 5 `BKD_POINTS` extensions:
//! - 16-byte IPv4-mapped IPv6 (`::ffff:a.b.c.d`) CIDR queries
//! - 2D quantized `geo_point` & Cartesian `xy_point` bounding-box queries (incl. dateline)
//! - GeoJSON & WKT parsing for all geometry types
//! - Ear-clipping polygon tessellation (concave, interior holes, dateline-crossing)
//! - 4D tessellated `geo_shape` & `xy_shape` BKD queries vs brute-force ground truth
//! - `PointRelation::CellInsideQuery` short-circuit verification
//! - 1D BKD backward-compatibility regression test

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::ops::Bound;

use quorix_common::{BitsetView, FieldId, FixedBitset};
use quorix_index::{
    BKD_FIELD_DIR_ENTRY_LEN, BKD_FORMAT_VERSION, BkdNdFieldBuilder, BkdNdKeyKind, BkdRangeQuery,
    BkdSectionReader, BkdSectionWriter, Coord2D, GeoBoundingBox, Geometry, IpRange, Polygon,
    XyBoundingBox, encode_cidr_range, encode_ip_key, parse_geojson, parse_wkt, point_in_polygon,
    point_in_triangle, shape_intersects_bbox, tessellate_polygon, triangle_intersects_bbox,
};

fn bitset_to_vec(bs: &FixedBitset) -> Vec<u32> {
    let mut out = Vec::new();
    for doc in 0..bs.len_bits() {
        if bs.contains(doc) {
            out.push(doc);
        }
    }
    out
}

#[test]
fn ip_cidr_queries_match_brute_force_and_short_circuit() {
    let total_docs = 2_000_u32;
    let mut builder =
        BkdNdFieldBuilder::with_max_points_in_leaf(FieldId::new(10), BkdNdKeyKind::Ip, 64).unwrap();

    let mut ground_truth: Vec<(u32, IpAddr)> = Vec::with_capacity(total_docs as usize);
    for doc in 0..total_docs {
        let addr = if doc < 800 {
            // 10.0.x.y
            IpAddr::V4(Ipv4Addr::new(10, 0, (doc / 256) as u8, (doc % 256) as u8))
        } else if doc < 1_400 {
            // 192.168.(doc-800)/256.(doc-800)%256
            let d = doc - 800;
            IpAddr::V4(Ipv4Addr::new(192, 168, (d / 256) as u8, (d % 256) as u8))
        } else {
            // 2001:db8::<subnet>::<host>
            let d = (doc - 1_400) as u16;
            IpAddr::V6(Ipv6Addr::new(0x2001, 0x0db8, d / 100, 0, 0, 0, 0, d % 100))
        };
        builder.add_ip(doc, addr).unwrap();
        ground_truth.push((doc, addr));
    }

    let mut writer = BkdSectionWriter::new();
    writer.add_nd_field_builder(builder).unwrap();
    let bytes = writer.finish().unwrap();

    let section = BkdSectionReader::open(&bytes).unwrap();
    let reader = section.nd_field(FieldId::new(10)).unwrap().unwrap();
    assert_eq!(reader.key_kind(), BkdNdKeyKind::Ip);
    assert_eq!(reader.point_count(), u64::from(total_docs));
    assert_eq!(reader.doc_count(), total_docs);

    let cidrs = [
        "10.0.0.0/24",
        "10.0.1.0/24",
        "192.168.1.0/24",
        "192.168.0.0/16",
        "2001:db8:0::/48",
        "2001:db8::/32",
        "10.0.0.42/32",
        "2001:db8:2::5/128",
        "0.0.0.0/0",
        "::/0",
    ];
    for cidr in cidrs {
        let range = IpRange::parse_cidr(cidr).unwrap();
        let mut actual = FixedBitset::new_empty(total_docs);
        let stats = reader
            .intersect_ip_range_bitset(&range, &mut actual)
            .unwrap();

        let expected: Vec<u32> = ground_truth
            .iter()
            .filter(|&&(_, ip)| range.contains_key(encode_ip_key(ip)))
            .map(|&(doc, _)| doc)
            .collect();
        assert_eq!(bitset_to_vec(&actual), expected, "CIDR mismatch for {cidr}");

        // Full IPv6 /0 MUST short-circuit every leaf with ZERO point comparisons!
        if cidr == "::/0" {
            assert_eq!(stats.points_compared, 0);
            assert!(stats.leaves_inside > 0);
        }
    }

    // Verify encode_cidr_range directly for IPv4 /24 edge
    let r = encode_cidr_range("10.0.0.1".parse().unwrap(), 24).unwrap();
    assert!(r.contains_addr("10.0.0.0".parse().unwrap()));
    assert!(r.contains_addr("10.0.0.255".parse().unwrap()));
    assert!(!r.contains_addr("10.0.1.0".parse().unwrap()));
}

#[test]
fn geo_point_and_xy_point_bboxes_incl_dateline_match_brute_force() {
    let total_docs = 1_500_u32;
    let mut geo_builder =
        BkdNdFieldBuilder::with_max_points_in_leaf(FieldId::new(20), BkdNdKeyKind::GeoPoint, 64)
            .unwrap();
    let mut xy_builder =
        BkdNdFieldBuilder::with_max_points_in_leaf(FieldId::new(21), BkdNdKeyKind::XyPoint, 64)
            .unwrap();

    let mut geo_pts = Vec::with_capacity(total_docs as usize);
    let mut xy_pts = Vec::with_capacity(total_docs as usize);

    for doc in 0..total_docs {
        // Spread points across the entire globe including clusters near ±180° dateline.
        let lat = -80.0 + ((doc * 37) % 1600) as f64 * 0.1;
        let lon = if doc % 5 == 0 {
            170.0 + ((doc * 13) % 100) as f64 * 0.1
        } else if doc % 5 == 1 {
            -180.0 + ((doc * 17) % 100) as f64 * 0.1
        } else {
            -180.0 + ((doc * 73) % 3600) as f64 * 0.1
        };
        geo_builder.add_geo_point(doc, lat, lon).unwrap();
        geo_pts.push((doc, lat, lon));

        let x = -500.0 + ((doc * 41) % 1000) as f32;
        let y = -500.0 + ((doc * 59) % 1000) as f32;
        assert!(xy_builder.add_xy_point(doc, x, y).unwrap());
        xy_pts.push((doc, x, y));
    }
    // NaN xy_point is excluded
    assert!(!xy_builder.add_xy_point(0, f32::NAN, 1.0).unwrap());

    let mut writer = BkdSectionWriter::new();
    writer.add_nd_field_builder(geo_builder).unwrap();
    writer.add_nd_field_builder(xy_builder).unwrap();
    let bytes = writer.finish().unwrap();

    let section = BkdSectionReader::open(&bytes).unwrap();
    let geo_reader = section.nd_field(FieldId::new(20)).unwrap().unwrap();
    let xy_reader = section.nd_field(FieldId::new(21)).unwrap().unwrap();

    // No point lies on an edge: there the index compares rounded coordinates.
    let geo_boxes = [
        GeoBoundingBox::new(-10.05, 20.05, -30.05, 30.05).unwrap(),
        GeoBoundingBox::new(-85.0, 85.0, 172.05, -172.05).unwrap(), // crosses dateline
        GeoBoundingBox::new(-90.0, 90.0, -180.0, 180.0).unwrap(), // full globe -> CELL_INSIDE_QUERY
        GeoBoundingBox::new(50.05, 60.05, 175.05, -175.05).unwrap(), // dateline high lat
    ];
    for bbox in &geo_boxes {
        let mut actual = FixedBitset::new_empty(total_docs);
        let stats = geo_reader
            .intersect_geo_bbox_bitset(bbox, &mut actual)
            .unwrap();
        let expected: Vec<u32> = geo_pts
            .iter()
            .filter(|&&(_, lat, lon)| bbox.contains_point(lat, lon))
            .map(|&(doc, _, _)| doc)
            .collect();
        assert_eq!(
            bitset_to_vec(&actual),
            expected,
            "geo bbox mismatch {bbox:?}"
        );
        if bbox.min_lat == -90.0
            && bbox.max_lat == 90.0
            && bbox.min_lon == -180.0
            && bbox.max_lon == 180.0
        {
            assert_eq!(stats.points_compared, 0);
            assert!(stats.leaves_inside > 0);
        }
    }

    let xy_boxes = [
        XyBoundingBox::new(-100.0, 100.0, -50.0, 200.0).unwrap(),
        XyBoundingBox::new(-600.0, 600.0, -600.0, 600.0).unwrap(),
        XyBoundingBox::new(250.0, 400.0, -400.0, -200.0).unwrap(),
    ];
    for bbox in &xy_boxes {
        let mut actual = FixedBitset::new_empty(total_docs);
        let stats = xy_reader
            .intersect_xy_bbox_bitset(bbox, &mut actual)
            .unwrap();
        let expected: Vec<u32> = xy_pts
            .iter()
            .filter(|&&(_, x, y)| bbox.contains_point(x, y))
            .map(|&(doc, _, _)| doc)
            .collect();
        assert_eq!(
            bitset_to_vec(&actual),
            expected,
            "xy bbox mismatch {bbox:?}"
        );
        if bbox.min_x == -600.0 && bbox.max_x == 600.0 {
            assert_eq!(stats.points_compared, 0);
        }
    }
}

#[test]
fn geojson_and_wkt_parsers_cover_all_geometry_types() {
    let cases = [
        (
            r#"{"type":"Point","coordinates":[10.5,20.25]}"#,
            "POINT (10.5 20.25)",
        ),
        (
            r#"{"type":"MultiPoint","coordinates":[[0,0],[1,2]]}"#,
            "MULTIPOINT ((0 0), (1 2))",
        ),
        (
            r#"{"type":"LineString","coordinates":[[0,0],[5,5],[10,0]]}"#,
            "LINESTRING (0 0, 5 5, 10 0)",
        ),
        (
            r#"{"type":"MultiLineString","coordinates":[[[0,0],[1,1]],[[2,2],[3,3]]]}"#,
            "MULTILINESTRING ((0 0, 1 1), (2 2, 3 3))",
        ),
        (
            r#"{"type":"Polygon","coordinates":[[[0,0],[10,0],[10,10],[0,10],[0,0]],[[2,2],[2,8],[8,8],[8,2],[2,2]]]}"#,
            "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0), (2 2, 2 8, 8 8, 8 2, 2 2))",
        ),
        (
            r#"{"type":"MultiPolygon","coordinates":[[[[0,0],[2,0],[2,2],[0,2],[0,0]]],[[[5,5],[7,5],[7,7],[5,7],[5,5]]]]}"#,
            "MULTIPOLYGON (((0 0, 2 0, 2 2, 0 2, 0 0)), ((5 5, 7 5, 7 7, 5 7, 5 5)))",
        ),
        (
            r#"{"type":"envelope","coordinates":[[0,10],[20,-5]]}"#,
            "ENVELOPE (0, 20, 10, -5)",
        ),
        (
            r#"{"type":"GeometryCollection","geometries":[{"type":"Point","coordinates":[1,2]},{"type":"LineString","coordinates":[[0,0],[3,4]]}]}"#,
            "GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (0 0, 3 4))",
        ),
    ];

    for (geojson, wkt) in cases {
        let g1 =
            parse_geojson(geojson).unwrap_or_else(|e| panic!("GeoJSON failed: {geojson}: {e}"));
        let g2 = parse_wkt(wkt).unwrap_or_else(|e| panic!("WKT failed: {wkt}: {e}"));
        assert_eq!(g1, g2, "GeoJSON vs WKT mismatch for {wkt}");
    }

    // Also accept BBOX alias in WKT
    let b1 = parse_wkt("BBOX (0, 20, 10, -5)").unwrap();
    let b2 = parse_wkt("ENVELOPE (0, 20, 10, -5)").unwrap();
    assert_eq!(b1, b2);
}

#[test]
fn tessellation_handles_concave_holes_and_dateline_crossing() {
    // 1. Polygon with interior hole
    let hole_poly = Polygon {
        exterior: vec![
            Coord2D::new(0.0, 0.0),
            Coord2D::new(10.0, 0.0),
            Coord2D::new(10.0, 10.0),
            Coord2D::new(0.0, 10.0),
            Coord2D::new(0.0, 0.0),
        ],
        holes: vec![vec![
            Coord2D::new(3.0, 3.0),
            Coord2D::new(7.0, 3.0),
            Coord2D::new(7.0, 7.0),
            Coord2D::new(3.0, 7.0),
            Coord2D::new(3.0, 3.0),
        ]],
    };
    let tris = tessellate_polygon(&hole_poly, false).unwrap();
    assert!(
        tris.len() >= 8,
        "expected >= 8 triangles for square with hole, got {}",
        tris.len()
    );
    // Center of hole MUST NOT be inside any triangle!
    let hole_center = Coord2D::new(5.0, 5.0);
    assert!(!point_in_polygon(hole_center, &hole_poly));
    assert!(tris.iter().all(|t| !point_in_triangle(hole_center, t)));
    // Exterior rim points MUST be inside at least one triangle!
    for p in [
        Coord2D::new(1.0, 1.0),
        Coord2D::new(9.0, 1.0),
        Coord2D::new(9.0, 9.0),
        Coord2D::new(1.0, 9.0),
        Coord2D::new(5.0, 1.0),
        Coord2D::new(5.0, 9.0),
    ] {
        assert!(point_in_polygon(p, &hole_poly));
        assert!(tris.iter().any(|t| point_in_triangle(p, t)));
    }

    // 2. Concave L-shape polygon
    let l_shape = Polygon {
        exterior: vec![
            Coord2D::new(0.0, 0.0),
            Coord2D::new(10.0, 0.0),
            Coord2D::new(10.0, 4.0),
            Coord2D::new(4.0, 4.0),
            Coord2D::new(4.0, 10.0),
            Coord2D::new(0.0, 10.0),
            Coord2D::new(0.0, 0.0),
        ],
        holes: vec![],
    };
    let l_tris = tessellate_polygon(&l_shape, false).unwrap();
    assert_eq!(l_tris.len(), 4);
    assert!(
        l_tris
            .iter()
            .all(|t| !point_in_triangle(Coord2D::new(7.0, 7.0), t))
    );
    assert!(
        l_tris
            .iter()
            .any(|t| point_in_triangle(Coord2D::new(2.0, 8.0), t))
    );
    assert!(
        l_tris
            .iter()
            .any(|t| point_in_triangle(Coord2D::new(8.0, 2.0), t))
    );

    // 3. Dateline-crossing polygon (175°..=-175°, lat -5°..=5°)
    let dateline_poly = Polygon {
        exterior: vec![
            Coord2D::new(175.0, -5.0),
            Coord2D::new(-175.0, -5.0),
            Coord2D::new(-175.0, 5.0),
            Coord2D::new(175.0, 5.0),
            Coord2D::new(175.0, -5.0),
        ],
        holes: vec![],
    };
    let dl_tris = tessellate_polygon(&dateline_poly, true).unwrap();
    assert_eq!(dl_tris.len(), 4, "2 split rectangles * 2 triangles");
    assert!(
        dl_tris
            .iter()
            .any(|t| triangle_intersects_bbox(t, 176.0, -1.0, 179.0, 1.0))
    );
    assert!(
        dl_tris
            .iter()
            .any(|t| triangle_intersects_bbox(t, -179.0, -1.0, -176.0, 1.0))
    );
    assert!(
        !dl_tris
            .iter()
            .any(|t| triangle_intersects_bbox(t, -10.0, -1.0, 10.0, 1.0))
    );
}

#[test]
fn geo_shape_and_xy_shape_4d_bkd_recall_matches_brute_force() {
    let mut geo_shape_builder =
        BkdNdFieldBuilder::with_max_points_in_leaf(FieldId::new(30), BkdNdKeyKind::GeoShape, 32)
            .unwrap();
    let mut xy_shape_builder =
        BkdNdFieldBuilder::with_max_points_in_leaf(FieldId::new(31), BkdNdKeyKind::XyShape, 32)
            .unwrap();

    let shapes: Vec<(u32, Geometry)> = vec![
        (0, parse_wkt("POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))").unwrap()),
        // Polygon with hole covering (20..30, 20..30) with hole (23..27, 23..27)
        (
            1,
            parse_wkt(
                "POLYGON ((20 20, 30 20, 30 30, 20 30, 20 20), (23 23, 27 23, 27 27, 23 27, 23 23))",
            )
            .unwrap(),
        ),
        // Concave L-shape
        (
            2,
            parse_wkt("POLYGON ((-20 -20, -10 -20, -10 -16, -16 -16, -16 -10, -20 -10, -20 -20))")
                .unwrap(),
        ),
        // Dateline-crossing polygon
        (
            3,
            parse_wkt("POLYGON ((175 -5, -175 -5, -175 5, 175 5, 175 -5))").unwrap(),
        ),
        (4, parse_geojson(r#"{"type":"LineString","coordinates":[[40,0],[50,10]]}"#).unwrap()),
        (5, parse_geojson(r#"{"type":"Point","coordinates":[-50,35]}"#).unwrap()),
        (6, parse_wkt("ENVELOPE (60, 70, 20, 10)").unwrap()),
    ];

    for (doc_id, geom) in &shapes {
        let added_geo = geo_shape_builder.add_geo_shape(*doc_id, geom).unwrap();
        assert!(added_geo > 0);
        if *doc_id != 3 {
            // Doc 3 is dateline-crossing geo polygon
            let added_xy = xy_shape_builder.add_xy_shape(*doc_id, geom).unwrap();
            assert!(added_xy > 0);
        }
    }

    let mut writer = BkdSectionWriter::new();
    writer.add_nd_field_builder(geo_shape_builder).unwrap();
    writer.add_nd_field_builder(xy_shape_builder).unwrap();
    let bytes = writer.finish().unwrap();

    let section = BkdSectionReader::open(&bytes).unwrap();
    let geo_reader = section.nd_field(FieldId::new(30)).unwrap().unwrap();
    let xy_reader = section.nd_field(FieldId::new(31)).unwrap().unwrap();

    let query_boxes = [
        GeoBoundingBox::new(-1.0, 5.0, -1.0, 5.0).unwrap(),
        GeoBoundingBox::new(24.0, 26.0, 24.0, 26.0).unwrap(), // strictly inside doc 1's hole!
        GeoBoundingBox::new(19.0, 22.0, 19.0, 22.0).unwrap(), // overlaps doc 1's rim
        GeoBoundingBox::new(-15.0, -11.0, -15.0, -11.0).unwrap(), // in L-shape notch
        GeoBoundingBox::new(-2.0, 2.0, 178.0, -178.0).unwrap(), // dateline crossing query
        GeoBoundingBox::new(12.0, 18.0, 62.0, 68.0).unwrap(), // inside doc 6 envelope
    ];

    for bbox in &query_boxes {
        let mut candidates = FixedBitset::new_empty(16);
        geo_reader
            .intersect_geo_shape_bbox_bitset(bbox, &mut candidates)
            .unwrap();

        // Filter candidates with exact geometry predicate (two-phase BKD + exact verify).
        let verified: Vec<u32> = bitset_to_vec(&candidates)
            .into_iter()
            .filter(|&doc_id| {
                let geom = &shapes[doc_id as usize].1;
                bbox.split_dateline().iter().any(|p| {
                    shape_intersects_bbox(geom, p.min_lon, p.min_lat, p.max_lon, p.max_lat, true)
                })
            })
            .collect();

        // Brute-force ground truth over all shapes.
        let expected: Vec<u32> = shapes
            .iter()
            .filter(|(_, geom)| {
                bbox.split_dateline().iter().any(|p| {
                    shape_intersects_bbox(geom, p.min_lon, p.min_lat, p.max_lon, p.max_lat, true)
                })
            })
            .map(|(doc_id, _)| *doc_id)
            .collect();

        assert_eq!(verified, expected, "geo_shape mismatch for {bbox:?}");
        // BKD candidate set must be a strict superset of exact ground truth (zero false negatives).
        for doc in &expected {
            assert!(
                candidates.contains(*doc),
                "false negative for doc {doc} on {bbox:?}"
            );
        }
    }

    // Verify xy_shape bbox query
    let xy_q = XyBoundingBox::new(39.0, 45.0, -1.0, 5.0).unwrap();
    let mut xy_hits = FixedBitset::new_empty(16);
    xy_reader
        .intersect_xy_shape_bbox_bitset(&xy_q, &mut xy_hits)
        .unwrap();
    assert!(xy_hits.contains(4));
    assert!(!xy_hits.contains(0));
}

#[test]
fn one_dimensional_backward_compatibility_alongside_nd_fields() {
    assert_eq!(BKD_FORMAT_VERSION, 1);
    assert_eq!(BKD_FIELD_DIR_ENTRY_LEN, 80);

    let mut writer = BkdSectionWriter::new();
    // 1D fields
    writer
        .add_i64_field(FieldId::new(1), &[(0, -100), (1, 0), (2, 50), (3, 100)])
        .unwrap();
    writer
        .add_u64_field(FieldId::new(2), &[(0, 10), (1, 20), (2, 30)])
        .unwrap();

    // ND fields in the exact same Section 5 payload
    let mut ip = BkdNdFieldBuilder::new(FieldId::new(3), BkdNdKeyKind::Ip).unwrap();
    ip.add_ip(0, "192.168.0.1".parse().unwrap()).unwrap();
    ip.add_ip(1, "2001:db8::1".parse().unwrap()).unwrap();
    writer.add_nd_field_builder(ip).unwrap();

    let mut geo = BkdNdFieldBuilder::new(FieldId::new(4), BkdNdKeyKind::GeoPoint).unwrap();
    geo.add_geo_point(0, 41.0082, 28.9784).unwrap();
    writer.add_nd_field_builder(geo).unwrap();

    let bytes = writer.finish().unwrap();
    let section = BkdSectionReader::open(&bytes).unwrap();
    assert_eq!(section.field_count(), 4);

    // reader works identically
    let f1 = section.field(FieldId::new(1)).unwrap().unwrap();
    let mut out = FixedBitset::new_empty(4);
    f1.intersect_range_bitset(
        &BkdRangeQuery::from_i64(Bound::Included(0), Bound::Included(50)),
        &mut out,
    )
    .unwrap();
    assert_eq!(bitset_to_vec(&out), vec![1, 2]);

    // readers work identically
    let f3 = section.nd_field(FieldId::new(3)).unwrap().unwrap();
    let mut ip_out = FixedBitset::new_empty(4);
    f3.intersect_ip_range_bitset(&IpRange::parse_cidr("192.168.0.0/16").unwrap(), &mut ip_out)
        .unwrap();
    assert_eq!(bitset_to_vec(&ip_out), vec![0]);

    let f4 = section.nd_field(FieldId::new(4)).unwrap().unwrap();
    let mut geo_out = FixedBitset::new_empty(4);
    f4.intersect_geo_bbox_bitset(
        &GeoBoundingBox::new(40.0, 42.0, 28.0, 30.0).unwrap(),
        &mut geo_out,
    )
    .unwrap();
    assert_eq!(bitset_to_vec(&geo_out), vec![0]);
}

#[test]
fn for_each_point_visits_every_point_across_leaves() {
    let total = 150_u32;
    let leaf_cap = 16_usize;

    let mut b8 = BkdNdFieldBuilder::with_max_points_in_leaf(
        FieldId::new(40),
        BkdNdKeyKind::GeoPoint,
        leaf_cap,
    )
    .unwrap();
    let mut expected8 = Vec::with_capacity(total as usize);
    for i in 0..total {
        let mut key = [0x12u8, 0x34, 0, 0, 0, 0, 0, 0];
        key[2..6].copy_from_slice(&(i * 7 + 3).to_be_bytes());
        key[6..8].copy_from_slice(&((i % 5) as u16).to_be_bytes());
        b8.add_raw_key_8(i, key).unwrap();
        expected8.push((i, key.to_vec()));
    }

    let mut b16 =
        BkdNdFieldBuilder::with_max_points_in_leaf(FieldId::new(41), BkdNdKeyKind::Ip, leaf_cap)
            .unwrap();
    let mut expected16 = Vec::with_capacity(total as usize);
    for i in 0..total {
        let addr = if i < 100 {
            IpAddr::V4(Ipv4Addr::new(10, 1, (i / 16) as u8, (i % 16) as u8))
        } else {
            IpAddr::V6(Ipv6Addr::new(0x2001, 0x0db8, 0, 0, 0, 0, 0, i as u16))
        };
        let key = encode_ip_key(addr);
        b16.add_raw_key_16(i, key).unwrap();
        expected16.push((i, key.to_vec()));
    }

    let mut writer = BkdSectionWriter::new();
    writer.add_nd_field_builder(b8).unwrap();
    writer.add_nd_field_builder(b16).unwrap();
    let bytes = writer.finish().unwrap();

    let section = BkdSectionReader::open(&bytes).unwrap();

    let r8 = section.nd_field(FieldId::new(40)).unwrap().unwrap();
    assert!(r8.leaf_count() > 1);
    let mut got8 = Vec::new();
    r8.for_each_point(|doc, key| {
        got8.push((doc, key.to_vec()));
        Ok(())
    })
    .unwrap();
    expected8.sort();
    got8.sort();
    assert_eq!(got8, expected8);

    let r16 = section.nd_field(FieldId::new(41)).unwrap().unwrap();
    assert!(r16.leaf_count() > 1);
    let mut got16 = Vec::new();
    r16.for_each_point(|doc, key| {
        got16.push((doc, key.to_vec()));
        Ok(())
    })
    .unwrap();
    expected16.sort();
    got16.sort();
    assert_eq!(got16, expected16);
}
