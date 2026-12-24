//! Tests for Lucene-style shape quantization, edge flags, relations, options, and 1.0.0 segment
//! compatibility / merging.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::{FieldId, SegmentUlid};
use quorix_index::lucene_shape::{
    Coder, Part, QueryShape, Relation, ShapeOptions, parse_for_index, parse_query_shape,
    triangles_of, Tri, TriKind,
};
use quorix_index::{
    BkdNdFieldBuilder, BkdNdKeyKind, BkdSectionReader, BkdSectionWriter, CompactionOptions,
    CompactionResult, Coord2D, Geometry, LiveDocs, MergeSegmentInput, QsegReader, QsegWriter,
    SectionKind, compact_segments,
};

#[test]
fn tri_edge_flags_and_degeneration_match_lucene() {
    let a = (10, 10);
    let b = (20, 10);
    let c = (15, 20);
    // Point degeneration
    let pt = Tri::new(a, a, a, [false, true, false]);
    assert_eq!(pt.kind, TriKind::Point);
    assert_eq!(pt.edge, [true, true, true]);
    // Line degenerations
    let ab_same = Tri::new(a, a, c, [false, true, false]);
    assert_eq!(ab_same.kind, TriKind::Line);
    assert_eq!(ab_same.v, [a, c, a]);
    assert!(ab_same.edge[0]);
    let ac_same = Tri::new(a, b, a, [true, false, false]);
    assert_eq!(ac_same.kind, TriKind::Line);
    assert_eq!(ac_same.v, [a, b, a]);
    assert!(ac_same.edge[0]);
    let bc_same = Tri::new(a, b, b, [false, false, true]);
    assert_eq!(bc_same.kind, TriKind::Line);
    assert_eq!(bc_same.v, [a, b, a]);
    assert!(bc_same.edge[0]);
    // Proper triangle preserves edge flags
    let proper = Tri::new(a, b, c, [true, false, true]);
    assert_eq!(proper.kind, TriKind::Triangle);
    assert_eq!(proper.edge, [true, false, true]);
}

#[test]
fn quantization_roundtrip_geo_and_xy() {
    let g = Coder::GEO;
    let lon = 28.9784;
    let lat = 41.0082;
    assert!((g.dec_x(g.enc_x(lon)) - lon).abs() < 1e-6);
    assert!((g.dec_y(g.enc_y(lat)) - lat).abs() < 1e-6);
    assert!(g.dec_x(g.enc_x(180.0)) < 180.0);
    assert!(g.dec_y(g.enc_y(90.0)) < 90.0);

    let xy = Coder::XY;
    for v in [-123.456_f64, -0.0, 0.0, 1.5, 9876.5] {
        let dec = xy.dec_x(xy.enc_x(v));
        assert!((dec - (v as f32 as f64)).abs() == 0.0);
    }
}

#[test]
fn relations_holes_touching_edges_and_dateline() {
    let opts = ShapeOptions {
        cartesian: true,
        right_handed: true,
        coerce: false,
        ignore_z: true,
        for_index: true,
        lenient: false,
    };
    // Outer square [0,10]x[0,10] with hole [3,7]x[3,7].
    let donut = parse_for_index(
        "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0), (3 3, 3 7, 7 7, 7 3, 3 3))",
        &opts,
    )
    .expect("donut");
    let tris = triangles_of(&donut, Coder::XY).expect("tris");

    // Point inside the hole is disjoint from the donut.
    let q_hole = QueryShape::new(&[Part::Point((5.0, 5.0))], Coder::XY).unwrap();
    assert!(!q_hole.matches(&tris, Relation::Intersects).unwrap());
    assert!(q_hole.matches(&tris, Relation::Disjoint).unwrap());

    // Point on the shell ring intersects.
    let q_ring = QueryShape::new(&[Part::Point((1.0, 1.0))], Coder::XY).unwrap();
    assert!(q_ring.matches(&tris, Relation::Intersects).unwrap());
    assert!(q_ring.matches(&tris, Relation::Contains).unwrap());

    // Touching edge of outer square intersects.
    let q_touch = QueryShape::new(
        &[Part::Rect {
            min_x: 10.0,
            max_x: 15.0,
            min_y: 0.0,
            max_y: 10.0,
        }],
        Coder::XY,
    )
    .unwrap();
    assert!(q_touch.matches(&tris, Relation::Intersects).unwrap());
    assert!(!q_touch.matches(&tris, Relation::Contains).unwrap());

    // Enclosing rectangle gives WITHIN.
    let q_outer = QueryShape::new(
        &[Part::Rect {
            min_x: -1.0,
            max_x: 11.0,
            min_y: -1.0,
            max_y: 11.0,
        }],
        Coder::XY,
    )
    .unwrap();
    assert!(q_outer.matches(&tris, Relation::Within).unwrap());

    // Dateline crossing query polygon is split into two parts.
    let dl_parts = parse_query_shape(
        r#"{"type":"Polygon","coordinates":[[[170,-10],[-170,-10],[-170,10],[170,10],[170,-10]]]}"#,
        false,
    )
    .expect("dateline query polygon");
    assert!(dl_parts.len() >= 2, "expected split across dateline");
    let dl_q = QueryShape::new(&dl_parts, Coder::GEO).unwrap();
    let e_tri = triangles_of(&[Part::Point((175.0, 0.0))], Coder::GEO).unwrap();
    let w_tri = triangles_of(&[Part::Point((-175.0, 0.0))], Coder::GEO).unwrap();
    let mid_tri = triangles_of(&[Part::Point((0.0, 0.0))], Coder::GEO).unwrap();
    assert!(dl_q.matches(&e_tri, Relation::Intersects).unwrap());
    assert!(dl_q.matches(&w_tri, Relation::Intersects).unwrap());
    assert!(!dl_q.matches(&mid_tri, Relation::Intersects).unwrap());
}

#[test]
fn shape_options_and_malformed_inputs_never_panic() {
    // Open ring refused without coerce, accepted with coerce.
    let open = r#"{"type":"Polygon","coordinates":[[[0,0],[10,0],[10,10],[0,10]]]}"#;
    let strict = ShapeOptions {
        cartesian: true,
        right_handed: true,
        coerce: false,
        ignore_z: true,
        for_index: true,
        lenient: false,
    };
    assert!(parse_for_index(open, &strict).is_err());
    let coerced = ShapeOptions {
        coerce: true,
        ..strict
    };
    assert!(parse_for_index(open, &coerced).is_ok());

    // Z value refused when ignore_z_value is false.
    let with_z = r#"{"type":"Point","coordinates":[1,2,3]}"#;
    let no_z = ShapeOptions {
        ignore_z: false,
        ..strict
    };
    assert!(parse_for_index(with_z, &no_z).is_err());
    assert!(parse_for_index(with_z, &strict).is_ok());

    // Self-intersecting bowtie polygon rejected without panic.
    let bowtie = r#"{"type":"Polygon","coordinates":[[[0,0],[10,10],[10,0],[0,10],[0,0]]]}"#;
    assert!(parse_for_index(bowtie, &strict).is_err());

    // Empty coordinates, deep nesting, NaN/Inf in WKT never panic.
    assert!(parse_for_index(r#"{"type":"Polygon","coordinates":[]}"#, &strict).is_ok());
    assert!(parse_for_index("POINT (NaN 0)", &strict).is_err());
    assert!(parse_for_index("POINT (Infinity 0)", &strict).is_err());
    let deep = format!(
        "{}{}{}",
        "[".repeat(20),
        "0,0",
        "]".repeat(20)
    );
    let _ = parse_for_index(&format!(r#"{{"type":"Polygon","coordinates":{deep}}}"#), &strict);
    // Circle near pole never produces NaN bbox.
    let polar_circle = QueryShape::new(
        &[Part::Circle {
            center: (0.0, 89.0),
            radius: 500_000.0,
        }],
        Coder::GEO,
    )
    .expect("polar circle");
    let bb = polar_circle.bbox();
    assert!(bb.iter().all(|v| v.is_finite()));
}

#[test]
fn old_1_0_0_shape_segment_reads_and_merges_with_new_marker() {
    let fid_geo = FieldId::new(40);
    let fid_xy = FieldId::new(41);
    let ulid_old = SegmentUlid::from_bytes([1u8; 16]);
    let ulid_new = SegmentUlid::from_bytes([2u8; 16]);
    let ulid_merged = SegmentUlid::from_bytes([3u8; 16]);

    // Build an old-format (1.0.0) segment using BkdNdKeyKind::GeoShape (7) and XyShape (8).
    let old_qseg = {
        let mut bkd = BkdSectionWriter::new();
        let mut g = BkdNdFieldBuilder::new(fid_geo, BkdNdKeyKind::GeoShape).unwrap();
        g.add_geo_shape(
            0,
            &Geometry::Point(Coord2D::new(28.9, 41.0)),
        )
        .unwrap();
        bkd.add_nd_field_builder(g).unwrap();

        let mut x = BkdNdFieldBuilder::new(fid_xy, BkdNdKeyKind::XyShape).unwrap();
        x.add_xy_shape(0, &Geometry::Point(Coord2D::new(5.0, 5.0)))
            .unwrap();
        bkd.add_nd_field_builder(x).unwrap();

        let mut w = QsegWriter::new(ulid_old, 1).unwrap();
        w.add_section(SectionKind::BkdPoints, bkd.finish().unwrap())
            .unwrap();
        Arc::new(QsegReader::open_owned(w.into_bytes().unwrap().0).unwrap())
    };

    // Build a new-format segment using BkdNdKeyKind::GeoShapeTri (9) and XyShapeTri (10).
    let new_qseg = {
        let mut bkd = BkdSectionWriter::new();
        let mut g = BkdNdFieldBuilder::new(fid_geo, BkdNdKeyKind::GeoShapeTri).unwrap();
        g.add_raw_key_16(0, [1u8; 16]).unwrap();
        bkd.add_nd_field_builder(g).unwrap();

        let mut x = BkdNdFieldBuilder::new(fid_xy, BkdNdKeyKind::XyShapeTri).unwrap();
        x.add_raw_key_16(0, [2u8; 16]).unwrap();
        bkd.add_nd_field_builder(x).unwrap();

        let mut w = QsegWriter::new(ulid_new, 1).unwrap();
        w.add_section(SectionKind::BkdPoints, bkd.finish().unwrap())
            .unwrap();
        Arc::new(QsegReader::open_owned(w.into_bytes().unwrap().0).unwrap())
    };

    // Old segment keeps legacy discriminants.
    let old_bkd = BkdSectionReader::open(old_qseg.verify_section(SectionKind::BkdPoints).unwrap())
        .unwrap();
    assert_eq!(
        old_bkd.nd_field_unverified(fid_geo).unwrap().unwrap().key_kind(),
        BkdNdKeyKind::GeoShape
    );
    assert_eq!(
        old_bkd.nd_field_unverified(fid_xy).unwrap().unwrap().key_kind(),
        BkdNdKeyKind::XyShape
    );

    // Merge old + new; merged segment must carry the new triangle markers and both docs.
    let inputs = vec![
        MergeSegmentInput::new(old_qseg, LiveDocs::new_all_live(ulid_old, 1).unwrap()).unwrap(),
        MergeSegmentInput::new(new_qseg, LiveDocs::new_all_live(ulid_new, 1).unwrap()).unwrap(),
    ];
    let merged_writer = match compact_segments(&inputs, ulid_merged, &CompactionOptions::default())
        .unwrap()
    {
        CompactionResult::Merged { writer, .. } => writer,
        _ => panic!("expected merged segment"),
    };
    let merged = QsegReader::open_owned(merged_writer.into_bytes().unwrap().0).unwrap();
    let merged_bkd =
        BkdSectionReader::open(merged.verify_section(SectionKind::BkdPoints).unwrap()).unwrap();

    let g_nd = merged_bkd.nd_field_unverified(fid_geo).unwrap().unwrap();
    assert_eq!(g_nd.key_kind(), BkdNdKeyKind::GeoShapeTri);
    let mut g_count = 0usize;
    g_nd.for_each_point(|_, _| {
        g_count += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(g_count, 2);

    let x_nd = merged_bkd.nd_field_unverified(fid_xy).unwrap().unwrap();
    assert_eq!(x_nd.key_kind(), BkdNdKeyKind::XyShapeTri);
    let mut x_count = 0usize;
    x_nd.for_each_point(|_, _| {
        x_count += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(x_count, 2);
}
