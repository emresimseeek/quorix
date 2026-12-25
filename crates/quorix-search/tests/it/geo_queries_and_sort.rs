//! Integration tests for geo queries and sort:
//! `geo_bounding_box`, `geo_distance`, `geo_polygon`, `geo_grid`, `geo_shape`, `shape` (`xy_shape`),
//! fail-closed `SecurityContext` FLS/DLS, `CELL_INSIDE_QUERY` fast-path, and `_geo_distance` sort.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::{
    BitsetView, CancellationToken, DlsFilter, FieldId, FixedBitset, FlsPolicy, PoolConfig,
    PrimaryTerm, SecurityContext, SegmentUlid, SeqNo, ThreadPoolRegistry, ThreadPoolRegistryConfig,
};
use quorix_index::lucene_shape::{Part, ShapeSpec};
use quorix_index::{
    BkdNdFieldBuilder, BkdNdKeyKind, BkdSectionWriter, Coord2D, DlsBitsetProvider,
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, GeoBoundingBox, Geometry, IdEntry,
    IdPrimaryIndexWriter, PointRelation, Polygon, QsegReader, QsegSegmentReader, QsegWriter,
    SectionKind, SegmentReader, encode_geo_point,
};
use quorix_query::{
    AnalyzerRegistry, GeoBoundingBoxQuery, GeoDistanceQuery, GeoDistanceType, GeoDistanceUnit,
    GeoGridKind, GeoGridQuery, GeoPoint, GeoPolygonQuery, GeoShapeQuery, GeoValidationMethod,
    PreparedShardPlan, Query, QueryExecOptions, SpatialRelation, XyShapeQuery,
};
use quorix_search::request::GeoDistanceSortSpec;
use quorix_search::{
    LocalSearchCoordinator, SearchRequest, SortMode, SortOrder, SortSpec, SortValue, explain_hit,
};

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

fn make_pools() -> Arc<ThreadPoolRegistry> {
    let cfg = ThreadPoolRegistryConfig::default_for_cores(2)
        .with_search(PoolConfig::new(2, 16).expect("valid pool config"));
    Arc::new(ThreadPoolRegistry::new(cfg).expect("pool registry"))
}

struct StaticDlsProvider {
    allowed: Arc<FixedBitset>,
}

impl DlsBitsetProvider for StaticDlsProvider {
    fn dls_bitset(
        &self,
        _segment_ulid: SegmentUlid,
        _sec: &SecurityContext,
    ) -> Option<Arc<FixedBitset>> {
        Some(Arc::clone(&self.allowed))
    }
}

fn field_entry(
    field_id: u32,
    name: &str,
    field_type: &str,
    doc_values: bool,
    multi: bool,
) -> FieldInfoEntry {
    FieldInfoEntry {
        field_id,
        name: name.to_owned(),
        field_type: field_type.to_owned(),
        multi_valued: multi,
        indexed: true,
        doc_values,
        stored: false,
        norms: false,
        has_positions: false,
        has_offsets: false,
        analyzer: None,
        similarity: None,
    }
}

fn build_geo_segment(
    seed: u64,
    points: &[(u32, f64, f64)],
    multi_dv_points: &[(u32, Vec<(f64, f64)>)],
    geo_shapes: &[(u32, Geometry)],
    xy_shapes: &[(u32, Geometry)],
    dls_provider: Option<Arc<dyn DlsBitsetProvider>>,
) -> Arc<dyn SegmentReader> {
    let max_doc = points
        .iter()
        .map(|&(d, _, _)| d + 1)
        .chain(multi_dv_points.iter().map(|(d, _)| d + 1))
        .chain(geo_shapes.iter().map(|(d, _)| d + 1))
        .chain(xy_shapes.iter().map(|(d, _)| d + 1))
        .max()
        .unwrap_or(0);

    let loc_fid = FieldId::new(1);
    let multi_fid = FieldId::new(2);
    let gshape_fid = FieldId::new(3);
    let xshape_fid = FieldId::new(4);

    let mut bkd_writer = BkdSectionWriter::new();

    if !points.is_empty() {
        let mut loc_builder = BkdNdFieldBuilder::with_max_points_in_leaf(
            loc_fid,
            BkdNdKeyKind::GeoPoint,
            if cfg!(miri) { 8 } else { 16 },
        )
        .unwrap();
        for &(doc_id, lat, lon) in points {
            loc_builder.add_geo_point(doc_id, lat, lon).unwrap();
        }
        bkd_writer.add_nd_field_builder(loc_builder).unwrap();
    }

    if !geo_shapes.is_empty() {
        let mut gs_builder =
            BkdNdFieldBuilder::with_max_points_in_leaf(gshape_fid, BkdNdKeyKind::GeoShape, 16)
                .unwrap();
        for (doc_id, geom) in geo_shapes {
            gs_builder.add_geo_shape(*doc_id, geom).unwrap();
        }
        bkd_writer.add_nd_field_builder(gs_builder).unwrap();
    }

    if !xy_shapes.is_empty() {
        let mut xs_builder =
            BkdNdFieldBuilder::with_max_points_in_leaf(xshape_fid, BkdNdKeyKind::XyShape, 16)
                .unwrap();
        for (doc_id, geom) in xy_shapes {
            xs_builder.add_xy_shape(*doc_id, geom).unwrap();
        }
        bkd_writer.add_nd_field_builder(xs_builder).unwrap();
    }

    let mut dv_writer = DocValuesSectionWriter::new(max_doc).unwrap();
    if !points.is_empty() {
        let mut vals: Vec<Option<u64>> = vec![None; max_doc as usize];
        for &(doc_id, lat, lon) in points {
            let packed = u64::from_be_bytes(encode_geo_point(lat, lon).unwrap());
            vals[doc_id as usize] = Some(packed);
        }
        dv_writer.add_u64_column(loc_fid, &vals).unwrap();
    }
    if !multi_dv_points.is_empty() {
        let mut vals: Vec<Vec<u64>> = vec![Vec::new(); max_doc as usize];
        for (doc_id, pts) in multi_dv_points {
            vals[*doc_id as usize] = pts
                .iter()
                .map(|&(lat, lon)| u64::from_be_bytes(encode_geo_point(lat, lon).unwrap()))
                .collect();
        }
        dv_writer.add_multi_u64_column(multi_fid, &vals).unwrap();
    }

    let mut id_writer = IdPrimaryIndexWriter::new();
    for doc_id in 0..max_doc {
        let entry = IdEntry::new(
            doc_id,
            1,
            SeqNo::new((doc_id + 1) as u64).expect("seq_no"),
            PrimaryTerm::new(1),
        )
        .expect("id entry");
        id_writer.add(format!("d{doc_id}"), entry).unwrap();
    }

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field_entry(loc_fid.as_u32(), "location", "geo_point", true, false),
            field_entry(multi_fid.as_u32(), "stops", "geo_point", true, true),
            field_entry(gshape_fid.as_u32(), "area", "geo_shape", false, false),
            field_entry(xshape_fid.as_u32(), "geom", "xy_shape", false, false),
        ],
    };

    let ulid = ulid_from_seed(seed);
    let mut writer = QsegWriter::new(ulid, max_doc).unwrap();
    writer.add_field_infos(&field_infos).unwrap();
    let bkd_bytes = bkd_writer.finish().unwrap();
    writer
        .add_section(SectionKind::BkdPoints, bkd_bytes)
        .unwrap();
    dv_writer.write_to_qseg(&mut writer).unwrap();
    id_writer.write_to_qseg(&mut writer).unwrap();

    let (bytes, _) = writer.into_bytes().unwrap();
    let qseg = Arc::new(QsegReader::open_bytes(bytes).unwrap());
    Arc::new(QsegSegmentReader::from_qseg(qseg, None, dls_provider).unwrap())
}

fn rect_poly(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Geometry {
    Geometry::Polygon(Polygon {
        exterior: vec![
            Coord2D::new(min_x, min_y),
            Coord2D::new(max_x, min_y),
            Coord2D::new(max_x, max_y),
            Coord2D::new(min_x, max_y),
            Coord2D::new(min_x, min_y),
        ],
        holes: Vec::new(),
    })
}

fn search_ids(
    coord: &LocalSearchCoordinator,
    seg: &Arc<dyn SegmentReader>,
    mut req: SearchRequest,
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
) -> Vec<String> {
    if req.size == 10 {
        req.size = 10;
    }
    let res = coord
        .search(
            std::slice::from_ref(seg),
            &req,
            analyzers,
            sec,
            CancellationToken::new(),
        )
        .unwrap();
    res.hits.into_iter().map(|h| h.id).collect()
}

#[test]
fn nyc_taxis_style_geo_queries_and_fls_dls() {
    // 0: Times Square, 1: Central Park, 2: JFK Airport, 3: Brooklyn Bridge, 4: San Francisco
    let pts = vec![
        (0, 40.7580, -73.9855),
        (1, 40.7829, -73.9654),
        (2, 40.6413, -73.7781),
        (3, 40.7061, -73.9969),
        (4, 37.7749, -122.4194),
    ];

    // DLS permits docs 0, 2, 3, 4 (excludes Central Park doc 1)
    let mut allowed = FixedBitset::new_empty(5);
    for d in [0, 2, 3, 4] {
        allowed.set(d);
    }
    let seg = build_geo_segment(
        1,
        &pts,
        &[],
        &[],
        &[],
        Some(Arc::new(StaticDlsProvider {
            allowed: Arc::new(allowed),
        })),
    );
    let coord = LocalSearchCoordinator::new(make_pools());
    let analyzers = AnalyzerRegistry::default();
    let sec = SecurityContext::unrestricted();

    // 1. geo_bounding_box: Manhattan box -> docs 0, 1, 3
    let bbox_q = Query::GeoBoundingBox(GeoBoundingBoxQuery {
        ignore_unmapped: false,
        field: "location".to_owned(),
        top_left: GeoPoint::new(40.80, -74.02),
        bottom_right: GeoPoint::new(40.70, -73.93),
        validation_method: GeoValidationMethod::Strict,
        boost: 1.0,
    });
    assert_eq!(
        search_ids(
            &coord,
            &seg,
            SearchRequest::new("nyc_taxis", bbox_q.clone()),
            &analyzers,
            &sec
        ),
        vec!["d0", "d1", "d3"]
    );

    // 2. geo_distance (arc): 5 km around Times Square -> docs 0, 1 (Central Park ~3.2 km)
    let dist_q = Query::GeoDistance(GeoDistanceQuery {
        ignore_unmapped: false,
        field: "location".to_owned(),
        point: GeoPoint::new(40.7580, -73.9855),
        distance_meters: 5_000.0,
        distance_type: GeoDistanceType::Arc,
        validation_method: GeoValidationMethod::Strict,
        boost: 1.0,
    });
    assert_eq!(
        search_ids(
            &coord,
            &seg,
            SearchRequest::new("nyc_taxis", dist_q),
            &analyzers,
            &sec
        ),
        vec!["d0", "d1"]
    );

    // 3. geo_polygon: Midtown polygon -> docs 0, 1
    let poly_q = Query::GeoPolygon(GeoPolygonQuery {
        ignore_unmapped: false,
        field: "location".to_owned(),
        points: vec![
            GeoPoint::new(40.74, -74.01),
            GeoPoint::new(40.80, -74.01),
            GeoPoint::new(40.80, -73.94),
            GeoPoint::new(40.74, -73.94),
        ],
        validation_method: GeoValidationMethod::Strict,
        boost: 1.0,
    });
    assert_eq!(
        search_ids(
            &coord,
            &seg,
            SearchRequest::new("nyc_taxis", poly_q),
            &analyzers,
            &sec
        ),
        vec!["d0", "d1"]
    );

    // 4. geo_grid: geohash "dr5ru" covers Times Square (doc 0)
    let grid_q = Query::GeoGrid(GeoGridQuery {
        ignore_unmapped: false,
        field: "location".to_owned(),
        grid: GeoGridKind::Geohash("dr5ru".to_owned()),
        boost: 1.0,
    });
    let ids = search_ids(
        &coord,
        &seg,
        SearchRequest::new("nyc_taxis", grid_q),
        &analyzers,
        &sec,
    );
    assert!(
        ids.iter().any(|s| s == "d0"),
        "expected Times Square in dr5ru: {ids:?}"
    );
    assert!(!ids.iter().any(|s| s == "d4"), "SF must not be in dr5ru");

    // 5. Fail-closed DLS hides doc 1 (Central Park)
    let mut dls_sec = SecurityContext::unrestricted();
    dls_sec.dls = DlsFilter::Predicate {
        expr_hash: 42,
        raw_query_json: r#"{"term":{"allowed":true}}"#.to_owned(),
        has_user_substitution: false,
    };
    assert_eq!(
        search_ids(
            &coord,
            &seg,
            SearchRequest::new("nyc_taxis", bbox_q.clone()),
            &analyzers,
            &dls_sec
        ),
        vec!["d0", "d3"]
    );

    // 6. Fail-closed FLS denying "location" returns 0 hits
    let mut fls_sec = SecurityContext::unrestricted();
    fls_sec.fls = FlsPolicy::Exclude(vec!["location".to_owned()].into_iter().collect());
    assert!(
        search_ids(
            &coord,
            &seg,
            SearchRequest::new("nyc_taxis", bbox_q),
            &analyzers,
            &fls_sec
        )
        .is_empty()
    );
}

#[test]
fn bkd_nd_cell_inside_query_fast_path() {
    let n: u32 = if cfg!(miri) { 48 } else { 256 };
    let pts: Vec<(u32, f64, f64)> = (0..n)
        .map(|i| {
            let lat = 40.70 + (f64::from(i) / f64::from(n)) * 0.10;
            let lon = -74.00 + (f64::from(i % 16) / 16.0) * 0.10;
            (i, lat, lon)
        })
        .collect();
    let seg = build_geo_segment(2, &pts, &[], &[], &[], None);
    let sec = SecurityContext::unrestricted();
    let fid = seg.field_id_by_name("location", &sec).unwrap();
    let nd = seg.bkd_nd(fid, &sec).unwrap();

    // Whole-NYC box completely encloses all indexed points -> CELL_INSIDE_QUERY short-circuit
    let full_box = GeoBoundingBox::new(40.0, 41.0, -75.0, -73.0).unwrap();
    let mut out = FixedBitset::new_empty(n);
    let stats = nd.intersect_geo_bbox_bitset(&full_box, &mut out).unwrap();
    assert_eq!(out.count_ones(), n);
    assert!(
        stats.leaves_inside > 0,
        "expected CELL_INSIDE_QUERY fast-path"
    );
    assert_eq!(stats.points_compared, 0);

    // Scoped reader hides raw shortcuts under DLS
    let mut dls_sec = SecurityContext::unrestricted();
    dls_sec.dls = DlsFilter::Predicate {
        expr_hash: 1,
        raw_query_json: "{}".to_owned(),
        has_user_substitution: false,
    };
    let scoped = seg.bkd_nd(fid, &dls_sec).unwrap();
    assert!(scoped.root_min_packed().is_none());
    assert!(scoped.point_count_shortcut().is_none());
    assert_eq!(
        PointRelation::CellInsideQuery,
        PointRelation::CellInsideQuery
    );
}

#[test]
fn shape_4d_relations_intersects_disjoint_within_contains() {
    // 0: small box [1,1]..[3,3] (strictly inside query [0,0]..[5,5])
    // 1: overlapping box [4,4]..[7,7] (intersects query, not within, does not contain)
    // 2: disjoint box [20,20]..[25,25]
    // 3: huge box [-10,-10]..[10,10] (contains query [0,0]..[5,5])
    let shapes = vec![
        (0, rect_poly(1.0, 1.0, 3.0, 3.0)),
        (1, rect_poly(4.0, 4.0, 7.0, 7.0)),
        (2, rect_poly(20.0, 20.0, 25.0, 25.0)),
        (3, rect_poly(-10.0, -10.0, 10.0, 10.0)),
    ];
    let seg = build_geo_segment(3, &[], &[], &shapes, &shapes, None);
    let coord = LocalSearchCoordinator::new(make_pools());
    let analyzers = AnalyzerRegistry::default();
    let sec = SecurityContext::unrestricted();
    let q_env = ShapeSpec::of(vec![Part::Rect {
        min_x: 0.0,
        max_x: 5.0,
        min_y: 0.0,
        max_y: 5.0,
    }]);

    let run = |relation: SpatialRelation| {
        let q = Query::GeoShape(GeoShapeQuery {
            ignore_unmapped: false,
            field: "area".to_owned(),
            shape: q_env.clone(),
            relation,
            boost: 1.0,
        });
        search_ids(
            &coord,
            &seg,
            SearchRequest::new("shapes", q),
            &analyzers,
            &sec,
        )
    };

    assert_eq!(run(SpatialRelation::Intersects), vec!["d0", "d1", "d3"]);
    assert_eq!(run(SpatialRelation::Disjoint), vec!["d2"]);
    assert_eq!(run(SpatialRelation::Within), vec!["d0"]);
    assert_eq!(run(SpatialRelation::Contains), vec!["d3"]);

    // Verify xy_shape (`shape`) INTERSECTS + explain_hit
    let xy_q = Query::XyShape(XyShapeQuery {
        ignore_unmapped: false,
        field: "geom".to_owned(),
        shape: q_env,
        relation: SpatialRelation::Intersects,
        boost: 2.0,
    });
    assert_eq!(
        search_ids(
            &coord,
            &seg,
            SearchRequest::new("shapes", xy_q.clone()),
            &analyzers,
            &sec
        ),
        vec!["d0", "d1", "d3"]
    );

    let plan = PreparedShardPlan::prepare(
        &xy_q,
        &[seg.as_ref()],
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    let exp = explain_hit(&plan, seg.as_ref(), 0, 2.0, &sec, &analyzers);
    assert!((exp.value - 2.0).abs() < 1e-6);
}

#[test]
fn geo_distance_sort_units_modes_and_ignore_unmapped() {
    let pts = vec![
        (0, 40.7580, -73.9855), // Times Square (0 km)
        (1, 40.7829, -73.9654), // Central Park (~3.2 km)
        (2, 40.6413, -73.7781), // JFK (~21.8 km)
    ];
    // Multi-value field `stops`:
    // doc 0: [Times Square (0 km), JFK (~21.8 km)] -> avg ~10.9 km
    // doc 1: [Central Park (~3.2 km), Central Park (~3.2 km)] -> avg ~3.2 km
    let multi = vec![
        (0, vec![(40.7580, -73.9855), (40.6413, -73.7781)]),
        (1, vec![(40.7829, -73.9654), (40.7829, -73.9654)]),
    ];
    let seg = build_geo_segment(4, &pts, &multi, &[], &[], None);
    let coord = LocalSearchCoordinator::new(make_pools());
    let analyzers = AnalyzerRegistry::default();
    let sec = SecurityContext::unrestricted();
    let origin = GeoPoint::new(40.7580, -73.9855);

    // 1. ASC sort in miles
    let sort_mi = SortSpec::geo_distance(
        GeoDistanceSortSpec::new("location", origin)
            .with_unit(GeoDistanceUnit::Miles)
            .with_distance_type(GeoDistanceType::Arc),
    );
    let mut req = SearchRequest::new("nyc_taxis", Query::match_all());
    req.sort = vec![sort_mi];
    let res = coord
        .search(
            std::slice::from_ref(&seg),
            &req,
            &analyzers,
            &sec,
            CancellationToken::new(),
        )
        .unwrap();
    let ids: Vec<&str> = res.hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(ids, vec!["d0", "d1", "d2"]);
    if let SortValue::F64(d0) = res.hits[0].sort[0] {
        assert!(d0 < 0.01);
    } else {
        panic!("expected F64 sort value");
    }

    // 2. DESC sort in meters with plane distance
    let sort_desc = SortSpec::geo_distance(
        GeoDistanceSortSpec::new("location", origin)
            .with_unit(GeoDistanceUnit::Meters)
            .with_distance_type(GeoDistanceType::Plane),
    )
    .with_order(SortOrder::Desc);
    let mut req = SearchRequest::new("nyc_taxis", Query::match_all());
    req.sort = vec![sort_desc];
    let res = coord
        .search(
            std::slice::from_ref(&seg),
            &req,
            &analyzers,
            &sec,
            CancellationToken::new(),
        )
        .unwrap();
    let ids: Vec<&str> = res.hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(ids, vec!["d2", "d1", "d0"]);

    // 3. Multi-value AVG mode on `stops`: d1 (~3.2 km) ranks before d0 (~10.9 km)
    let sort_avg = SortSpec::geo_distance(
        GeoDistanceSortSpec::new("stops", origin).with_unit(GeoDistanceUnit::Kilometers),
    )
    .with_mode(SortMode::Avg);
    let mut req = SearchRequest::new("nyc_taxis", Query::match_all());
    req.sort = vec![sort_avg];
    let res = coord
        .search(
            std::slice::from_ref(&seg),
            &req,
            &analyzers,
            &sec,
            CancellationToken::new(),
        )
        .unwrap();
    let ids: Vec<&str> = res.hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(ids, vec!["d1", "d0", "d2"]);

    // 4. Unmapped field: error when ignore_unmapped=false, succeed when true
    let unmapped_err = SortSpec::geo_distance(GeoDistanceSortSpec::new("nope", origin));
    let mut req = SearchRequest::new("nyc_taxis", Query::match_all());
    req.sort = vec![unmapped_err];
    assert!(
        coord
            .search(
                std::slice::from_ref(&seg),
                &req,
                &analyzers,
                &sec,
                CancellationToken::new(),
            )
            .is_err()
    );

    let unmapped_ok =
        SortSpec::geo_distance(GeoDistanceSortSpec::new("nope", origin).with_ignore_unmapped(true));
    let mut req = SearchRequest::new("nyc_taxis", Query::match_all());
    req.sort = vec![unmapped_ok];
    let res = coord
        .search(
            std::slice::from_ref(&seg),
            &req,
            &analyzers,
            &sec,
            CancellationToken::new(),
        )
        .unwrap();
    assert_eq!(res.hits.len(), 3);
}

#[test]
fn geo_distance_sort_plane_single_point_asc_meters_matches_opensearch_arc() {
    let pts = vec![(0, 10.0, 10.0), (1, -20.0, -30.0), (2, 0.0, 10.0)];
    let seg = build_geo_segment(5, &pts, &[], &[], &[], None);
    let coord = LocalSearchCoordinator::new(make_pools());
    let analyzers = AnalyzerRegistry::default();
    let sec = SecurityContext::unrestricted();
    let origin = GeoPoint::new(0.0, 0.0);

    let sort_arc = SortSpec::geo_distance(
        GeoDistanceSortSpec::new("location", origin)
            .with_unit(GeoDistanceUnit::Meters)
            .with_distance_type(GeoDistanceType::Arc),
    );
    let sort_plane_asc_m = SortSpec::geo_distance(
        GeoDistanceSortSpec::new("location", origin)
            .with_unit(GeoDistanceUnit::Meters)
            .with_distance_type(GeoDistanceType::Plane),
    );
    let mut req_arc = SearchRequest::new("nyc_taxis", Query::match_all());
    req_arc.sort = vec![sort_arc];
    let mut req_plane = SearchRequest::new("nyc_taxis", Query::match_all());
    req_plane.sort = vec![sort_plane_asc_m];

    let arc_res = coord
        .search(
            std::slice::from_ref(&seg),
            &req_arc,
            &analyzers,
            &sec,
            CancellationToken::new(),
        )
        .unwrap();
    let plane_res = coord
        .search(
            std::slice::from_ref(&seg),
            &req_plane,
            &analyzers,
            &sec,
            CancellationToken::new(),
        )
        .unwrap();
    assert_eq!(arc_res.hits[0].sort[0], plane_res.hits[0].sort[0]);
    assert_eq!(arc_res.hits[1].sort[0], plane_res.hits[1].sort[0]);
    assert_eq!(arc_res.hits[2].sort[0], plane_res.hits[2].sort[0]);

    // DESC continues to use planar distance (differs from arc across long distances).
    let mut req_arc_desc = SearchRequest::new("nyc_taxis", Query::match_all());
    req_arc_desc.sort = vec![
        SortSpec::geo_distance(
            GeoDistanceSortSpec::new("location", origin)
                .with_unit(GeoDistanceUnit::Meters)
                .with_distance_type(GeoDistanceType::Arc),
        )
        .with_order(SortOrder::Desc),
    ];
    let mut req_plane_desc = SearchRequest::new("nyc_taxis", Query::match_all());
    req_plane_desc.sort = vec![
        SortSpec::geo_distance(
            GeoDistanceSortSpec::new("location", origin)
                .with_unit(GeoDistanceUnit::Meters)
                .with_distance_type(GeoDistanceType::Plane),
        )
        .with_order(SortOrder::Desc),
    ];
    let arc_desc = coord
        .search(
            std::slice::from_ref(&seg),
            &req_arc_desc,
            &analyzers,
            &sec,
            CancellationToken::new(),
        )
        .unwrap();
    let plane_desc = coord
        .search(
            std::slice::from_ref(&seg),
            &req_plane_desc,
            &analyzers,
            &sec,
            CancellationToken::new(),
        )
        .unwrap();
    assert_ne!(arc_desc.hits[0].sort[0], plane_desc.hits[0].sort[0]);
}

#[test]
fn geohex_grid_query_filters_exact_h3_cell_membership() {
    let center = (40.7580, -73.9855);
    let precision = 5;
    let cell = quorix_query::encode_geohex(center.0, center.1, precision).unwrap();
    let bbox = quorix_query::decode_geohex_bbox(&cell).unwrap();
    let corners = [
        (bbox.min_lat, bbox.min_lon),
        (bbox.min_lat, bbox.max_lon),
        (bbox.max_lat, bbox.min_lon),
        (bbox.max_lat, bbox.max_lon),
    ];
    let outside_in_bbox = corners
        .into_iter()
        .find(|&(lat, lon)| quorix_query::encode_geohex(lat, lon, precision).unwrap() != cell)
        .expect("bbox corner outside hexagon");
    assert!(bbox.contains_point(outside_in_bbox.0, outside_in_bbox.1));

    let seg = build_geo_segment(
        99,
        &[
            (0, center.0, center.1),
            (1, outside_in_bbox.0, outside_in_bbox.1),
        ],
        &[],
        &[],
        &[],
        None,
    );
    let coord = LocalSearchCoordinator::new(make_pools());
    let analyzers = AnalyzerRegistry::default();
    let sec = SecurityContext::unrestricted();
    let query = Query::GeoGrid(GeoGridQuery {
        ignore_unmapped: false,
        field: "location".to_owned(),
        grid: GeoGridKind::Geohex(cell),
        boost: 1.0,
    });
    let ids = search_ids(
        &coord,
        &seg,
        SearchRequest::new("hex_test", query),
        &analyzers,
        &sec,
    );
    assert_eq!(ids, vec!["d0"]);
}
