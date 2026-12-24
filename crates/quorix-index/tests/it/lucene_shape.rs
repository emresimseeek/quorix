//! Tests for Lucene-style shape quantization, edge flags, relations, options, and 1.0.0 segment
//! compatibility / merging.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::{FieldId, SegmentUlid};
use quorix_index::lucene_shape::{
    Coder, Part, QueryShape, Relation, ShapeOptions, Tri, TriKind, decode_triangle,
    decode_tris_payload, encode_triangle, encode_tris_payload, parse_for_index, parse_query_shape,
    tessellate_polygon, triangles_of,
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
    let _ = parse_for_index(r#"{"type":"Polygon","coordinates":[]}"#, &strict);
    assert!(parse_for_index("POINT (NaN 0)", &strict).is_err());
    assert!(parse_for_index("POINT (Infinity 0)", &strict).is_err());
    let deep = format!("{}{}{}", "[".repeat(20), "0,0", "]".repeat(20));
    let _ = parse_for_index(
        &format!(r#"{{"type":"Polygon","coordinates":{deep}}}"#),
        &strict,
    );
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
fn merge_copies_encoded_triangles_without_recomputing() {
    let fid_geo = FieldId::new(40);
    let fid_xy = FieldId::new(41);
    let ulid_a = SegmentUlid::from_bytes([1u8; 16]);
    let ulid_b = SegmentUlid::from_bytes([2u8; 16]);
    let ulid_merged = SegmentUlid::from_bytes([3u8; 16]);

    let tri_geo = Tri::new((10, 20), (30, 20), (20, 40), [true, false, true]);
    let tri_xy = Tri::new((0, 0), (100, 0), (50, 80), [true, true, false]);
    let enc_geo = encode_triangle(&tri_geo);
    let enc_xy = encode_triangle(&tri_xy);

    let make_seg = |ulid: SegmentUlid| {
        let mut bkd = BkdSectionWriter::new();
        let mut g = BkdNdFieldBuilder::new(fid_geo, BkdNdKeyKind::GeoShapeTri).unwrap();
        g.add_raw_key_28(0, enc_geo).unwrap();
        bkd.add_nd_field_builder(g).unwrap();

        let mut x = BkdNdFieldBuilder::new(fid_xy, BkdNdKeyKind::XyShapeTri).unwrap();
        x.add_raw_key_28(0, enc_xy).unwrap();
        bkd.add_nd_field_builder(x).unwrap();

        let mut w = QsegWriter::new(ulid, 1).unwrap();
        w.add_section(SectionKind::BkdPoints, bkd.finish().unwrap())
            .unwrap();
        Arc::new(QsegReader::open_owned(w.into_bytes().unwrap().0).unwrap())
    };

    let inputs = vec![
        MergeSegmentInput::new(make_seg(ulid_a), LiveDocs::new_all_live(ulid_a, 1).unwrap())
            .unwrap(),
        MergeSegmentInput::new(make_seg(ulid_b), LiveDocs::new_all_live(ulid_b, 1).unwrap())
            .unwrap(),
    ];
    let merged_writer =
        match compact_segments(&inputs, ulid_merged, &CompactionOptions::default()).unwrap() {
            CompactionResult::Merged { writer, .. } => writer,
            _ => panic!("expected merged segment"),
        };
    let merged = QsegReader::open_owned(merged_writer.into_bytes().unwrap().0).unwrap();
    let merged_bkd =
        BkdSectionReader::open(merged.verify_section(SectionKind::BkdPoints).unwrap()).unwrap();

    let g_nd = merged_bkd.nd_field_unverified(fid_geo).unwrap().unwrap();
    assert_eq!(g_nd.key_kind(), BkdNdKeyKind::GeoShapeTri);
    let mut g_keys = Vec::new();
    g_nd.for_each_point(|_, k| {
        g_keys.push(k.to_vec());
        Ok(())
    })
    .unwrap();
    assert_eq!(g_keys.len(), 2);
    assert!(g_keys.iter().all(|k| k.as_slice() == enc_geo));

    let x_nd = merged_bkd.nd_field_unverified(fid_xy).unwrap().unwrap();
    assert_eq!(x_nd.key_kind(), BkdNdKeyKind::XyShapeTri);
    let mut x_keys = Vec::new();
    x_nd.for_each_point(|_, k| {
        x_keys.push(k.to_vec());
        Ok(())
    })
    .unwrap();
    assert_eq!(x_keys.len(), 2);
    assert!(x_keys.iter().all(|k| k.as_slice() == enc_xy));
}

#[test]
fn legacy_shape_segments_convert_to_tri_on_merge() {
    use quorix_index::doc_values::{
        DocValuesSectionReader, DocValuesSectionWriter, decode_doc_values_bytes,
    };

    let fid_geo = FieldId::new(40);
    let ulid_old_a = SegmentUlid::from_bytes([11u8; 16]);
    let ulid_old_b = SegmentUlid::from_bytes([12u8; 16]);
    let ulid_new = SegmentUlid::from_bytes([13u8; 16]);

    // Build a 1.0.0-style segment with 3 docs:
    //   doc 0: valid point (live)
    //   doc 1: valid point (deleted in old+new test)
    //   doc 2: refused/malformed text (live, must not fail merge)
    let make_legacy = |ulid: SegmentUlid| {
        let mut bkd = BkdSectionWriter::new();
        let mut g = BkdNdFieldBuilder::new(fid_geo, BkdNdKeyKind::GeoShape).unwrap();
        g.add_geo_shape(0, &Geometry::Point(Coord2D::new(28.9, 41.0)))
            .unwrap();
        g.add_geo_shape(1, &Geometry::Point(Coord2D::new(10.0, 20.0)))
            .unwrap();
        g.add_geo_shape(2, &Geometry::Point(Coord2D::new(0.0, 0.0)))
            .unwrap();
        bkd.add_nd_field_builder(g).unwrap();

        let mut dv = DocValuesSectionWriter::new(3).unwrap();
        let rows: Vec<Option<&[u8]>> = vec![
            Some(b"POINT (28.9 41)"),
            Some(b"POINT (10 20)"),
            Some(b"NOT A VALID SHAPE"),
        ];
        dv.add_sorted_keyword_column(fid_geo, &rows).unwrap();

        let mut w = QsegWriter::new(ulid, 3).unwrap();
        w.add_section(SectionKind::BkdPoints, bkd.finish().unwrap())
            .unwrap();
        dv.write_to_qseg(&mut w).unwrap();
        Arc::new(QsegReader::open_owned(w.into_bytes().unwrap().0).unwrap())
    };

    let make_new = |ulid: SegmentUlid| {
        let tri = Tri::new((100, 200), (300, 200), (200, 400), [true, true, true]);
        let mut bkd = BkdSectionWriter::new();
        let mut g = BkdNdFieldBuilder::new(fid_geo, BkdNdKeyKind::GeoShapeTri).unwrap();
        g.add_raw_key_28(0, encode_triangle(&tri)).unwrap();
        bkd.add_nd_field_builder(g).unwrap();
        let mut w = QsegWriter::new(ulid, 1).unwrap();
        w.add_section(SectionKind::BkdPoints, bkd.finish().unwrap())
            .unwrap();
        Arc::new(QsegReader::open_owned(w.into_bytes().unwrap().0).unwrap())
    };

    // 1. old + old
    let inputs_oo = vec![
        MergeSegmentInput::new(
            make_legacy(ulid_old_a),
            LiveDocs::new_all_live(ulid_old_a, 3).unwrap(),
        )
        .unwrap(),
        MergeSegmentInput::new(
            make_legacy(ulid_old_b),
            LiveDocs::new_all_live(ulid_old_b, 3).unwrap(),
        )
        .unwrap(),
    ];
    let merged_oo = match compact_segments(
        &inputs_oo,
        SegmentUlid::from_bytes([14u8; 16]),
        &CompactionOptions::default(),
    )
    .unwrap()
    {
        CompactionResult::Merged { writer, .. } => {
            QsegReader::open_owned(writer.into_bytes().unwrap().0).unwrap()
        }
        _ => panic!("expected merged segment"),
    };
    let bkd_oo =
        BkdSectionReader::open(merged_oo.verify_section(SectionKind::BkdPoints).unwrap()).unwrap();
    let nd_oo = bkd_oo.nd_field_unverified(fid_geo).unwrap().unwrap();
    assert_eq!(nd_oo.key_kind(), BkdNdKeyKind::GeoShapeTri);
    let mut oo_docs = Vec::new();
    nd_oo
        .for_each_point(|d, k| {
            assert_eq!(k.len(), 28);
            oo_docs.push(d);
            Ok(())
        })
        .unwrap();
    // 2 valid docs per segment (doc 2 refused and skipped).
    assert_eq!(oo_docs.len(), 4);
    if merged_oo.section_entry(SectionKind::DocValues).is_some() {
        let dv_bytes =
            decode_doc_values_bytes(merged_oo.verify_section(SectionKind::DocValues).unwrap())
                .unwrap();
        let dv_r = DocValuesSectionReader::open(&dv_bytes).unwrap();
        assert!(dv_r.find_entry(fid_geo).is_none());
    }

    // 2. old (with doc 1 deleted) + new
    let mut live_old = LiveDocs::new_all_live(ulid_old_a, 3).unwrap();
    live_old.delete(1).unwrap();
    let inputs_on = vec![
        MergeSegmentInput::new(make_legacy(ulid_old_a), live_old).unwrap(),
        MergeSegmentInput::new(
            make_new(ulid_new),
            LiveDocs::new_all_live(ulid_new, 1).unwrap(),
        )
        .unwrap(),
    ];
    let merged_on = match compact_segments(
        &inputs_on,
        SegmentUlid::from_bytes([15u8; 16]),
        &CompactionOptions::default(),
    )
    .unwrap()
    {
        CompactionResult::Merged { writer, .. } => {
            QsegReader::open_owned(writer.into_bytes().unwrap().0).unwrap()
        }
        _ => panic!("expected merged segment"),
    };
    let bkd_on =
        BkdSectionReader::open(merged_on.verify_section(SectionKind::BkdPoints).unwrap()).unwrap();
    let nd_on = bkd_on.nd_field_unverified(fid_geo).unwrap().unwrap();
    assert_eq!(nd_on.key_kind(), BkdNdKeyKind::GeoShapeTri);
    let mut on_docs = Vec::new();
    nd_on
        .for_each_point(|d, k| {
            assert_eq!(k.len(), 28);
            on_docs.push(d);
            Ok(())
        })
        .unwrap();
    // doc 0 from old (valid), doc 1 deleted, doc 2 refused, doc 0 from new -> 2 points total.
    assert_eq!(on_docs.len(), 2);
}

#[test]
fn encode_decode_triangle_roundtrip_and_payload() {
    let tris = vec![
        Tri::new((0, 0), (100, 0), (50, 80), [true, false, true]),
        Tri::new(
            (-1000, -500),
            (-1000, 500),
            (200, -100),
            [false, true, true],
        ),
        Tri::new((42, -7), (42, -7), (42, -7), [true, true, true]),
        Tri::new((10, 10), (20, 20), (10, 10), [true, false, true]),
    ];
    for t in &tris {
        let bytes = encode_triangle(t);
        let decoded = decode_triangle(&bytes).expect("decode triangle");
        assert_eq!(decoded.kind, t.kind);
    }
    let payload = encode_tris_payload(&tris);
    let raw = decode_tris_payload(&payload).expect("decode payload");
    assert_eq!(raw.len(), tris.len());
}

#[test]
fn tessellator_lucene_bug_regressions() {
    // LUCENE-8559
    let shell_8559 = vec![
        (-0.1348674, 51.7458255),
        (-0.1345884, 51.7455067),
        (-0.1329898, 51.745314),
        (-0.1326358, 51.745314),
        (-0.1324105, 51.744404),
        (-0.131981, 51.7444423),
        (-0.1312196, 51.7445102),
        (-0.1310908, 51.7456794),
        (-0.1319706, 51.7460713),
        (-0.1343095, 51.7465828),
        (-0.1348674, 51.7458255),
    ];
    let hole_8559 = vec![
        (-0.1322388, 51.7447959),
        (-0.1322388, 51.7454336),
        (-0.1318633, 51.7457126),
        (-0.1313912, 51.7456262),
        (-0.1318985, 51.7448032),
        (-0.1322388, 51.7447959),
    ];
    let tris =
        tessellate_polygon(&shell_8559, &[hole_8559], Coder::GEO, true).expect("LUCENE-8559");
    assert!(!tris.is_empty());

    // Self-intersecting bowtie
    let bowtie = vec![(0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (0.0, 0.0)];
    let err = tessellate_polygon(&bowtie, &[], Coder::GEO, true).unwrap_err();
    assert_eq!(err, "Polygon self-intersection at lat=0.5 lon=0.5");
    let err2 = tessellate_polygon(&bowtie, &[], Coder::GEO, false).unwrap_err();
    assert_eq!(
        err2,
        "Unable to Tessellate shape. Possible malformed shape detected."
    );

    // Collinear polygon
    let col = vec![
        (18.9401790919516, -33.9681188869036),
        (18.9401790919516, -33.9681188869036),
        (18.9401790919517, -33.9681188869036),
        (18.9401790919517, -33.9681188869036),
        (18.9401790919516, -33.9681188869036),
    ];
    let err3 = tessellate_polygon(&col, &[], Coder::GEO, true).unwrap_err();
    assert_eq!(err3, "at least three non-collinear points required");

    // Disjoint hole
    let shell_d = vec![
        (172.42, 51.3),
        (180.0, 51.3),
        (180.0, 71.4),
        (172.42, 71.4),
        (172.42, 51.3),
    ];
    let hole_d = vec![
        (-180.0, 51.3),
        (-129.99, 51.3),
        (-129.99, 71.4),
        (-180.0, 71.4),
        (-180.0, 51.3),
    ];
    assert!(tessellate_polygon(&shell_d, &[hole_d], Coder::GEO, true).is_err());

    // Large polygon (> 20,000 vertices) succeeds without artificial vertex limit.
    let n = 22_000usize;
    let mut big = Vec::with_capacity(n + 1);
    for i in 0..n {
        let ang = std::f64::consts::TAU * (i as f64) / (n as f64);
        big.push((ang.cos() * 10.0, ang.sin() * 10.0));
    }
    big.push(big[0]);
    let big_tris = tessellate_polygon(&big, &[], Coder::GEO, false).expect("22k vertex polygon");
    assert_eq!(big_tris.len(), n - 2);
}

#[test]
fn tessellator_area_and_original_edges_property() {
    let poly_area = |ring: &[(f64, f64)]| -> f64 {
        let mut s = 0.0;
        for w in ring.windows(2) {
            s += w[0].0 * w[1].1 - w[1].0 * w[0].1;
        }
        (s / 2.0).abs()
    };
    let tri_area = |t: &Tri| -> f64 {
        let c = Coder::GEO;
        let p = |i: usize| (c.dec_x(t.v[i].0), c.dec_y(t.v[i].1));
        let (a, b, cc) = (p(0), p(1), p(2));
        ((b.0 - a.0) * (cc.1 - a.1) - (cc.0 - a.0) * (b.1 - a.1)).abs() / 2.0
    };
    // Deterministic xorshift PRNG for star-shaped polygons.
    let mut seed = 0x5EED_1234_u64;
    let mut next_f64 = || -> f64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed as f64) / (u64::MAX as f64)
    };
    for case in 0..25 {
        let n = 6 + (case % 15);
        let mut shell = Vec::with_capacity(n + 1);
        for i in 0..n {
            let ang = std::f64::consts::TAU * (i as f64) / (n as f64);
            let r = 2.0 + next_f64() * 8.0;
            shell.push((r * ang.cos(), r * ang.sin()));
        }
        shell.push(shell[0]);
        let tris = tessellate_polygon(&shell, &[], Coder::GEO, true).expect("valid star polygon");
        let sum_a: f64 = tris.iter().map(tri_area).sum();
        let expected_a = poly_area(&shell);
        assert!(
            (sum_a - expected_a).abs() < 1e-3,
            "case {case}: sum_a={sum_a} expected_a={expected_a}"
        );
        let orig_edges = tris
            .iter()
            .map(|t| t.edge.iter().filter(|&&f| f).count())
            .sum::<usize>();
        assert_eq!(
            orig_edges, n,
            "case {case}: expected {n} original edges, got {orig_edges}"
        );
    }
}
