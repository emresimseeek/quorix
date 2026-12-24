//! Integration tests advanced metric aggregations:
//! `top_hits`, `top_metrics`, `geo_bounds`, `geo_centroid`, and `matrix_stats`.

use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use quorix_agg::top_hits::{start_source_fetch_trace, take_source_fetch_trace};
use quorix_agg::{
    AggResult, MetricResult, execute_aggs, execute_aggs_async, format_aggregations_json, parse_aggs,
};
use quorix_common::{
    BreakerLimits, CircuitBreakerRegistry, DlsFilter, FieldId, FixedBitset, FlsPolicy, QuorixError,
    SecurityContext, SegmentUlid,
};
use quorix_index::{
    DlsBitsetProvider, DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, QsegReader,
    QsegSegmentReader, QsegWriter, SectionKind, SegmentReader, StoredFieldsWriter,
    encode_geo_point,
};
use serde_json::Value;

fn field_entry(field_id: u32, name: &str, field_type: &str, multi_valued: bool) -> FieldInfoEntry {
    FieldInfoEntry {
        field_id,
        name: name.to_owned(),
        field_type: field_type.to_owned(),
        indexed: false,
        stored: true,
        doc_values: true,
        multi_valued,
        norms: false,
        has_positions: false,
        has_offsets: false,
        analyzer: None,
        similarity: None,
    }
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

#[allow(clippy::too_many_arguments)]
fn build_rich_segment(
    ulid_seed: u128,
    categories: Vec<Option<&str>>,
    prices: Vec<Option<f64>>,
    qtys: Vec<Option<i64>>,
    geo_packed: Vec<Option<u64>>,
    geo_text: Vec<Option<&str>>,
    multi_x: Vec<Vec<f64>>,
    sources: Vec<Option<String>>,
    dls: Option<Arc<dyn DlsBitsetProvider>>,
) -> Arc<dyn SegmentReader> {
    let doc_count = categories.len() as u32;
    let ulid = SegmentUlid::from_bytes(ulid_seed.to_le_bytes());
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("qseg writer");
    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field_entry(1, "category", "keyword", false),
            field_entry(2, "price", "double", false),
            field_entry(3, "qty", "long", false),
            field_entry(4, "geo_bin", "geo_point", false),
            field_entry(5, "geo_str", "geo_point", false),
            field_entry(6, "multi_x", "double", true),
        ],
    };
    qseg.add_field_infos(&field_infos).expect("field infos");

    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    let cat_bytes: Vec<Option<&[u8]>> = categories.iter().map(|o| o.map(str::as_bytes)).collect();
    dv.add_sorted_keyword_column(FieldId::new(1), &cat_bytes)
        .expect("category col");
    dv.add_f64_column(FieldId::new(2), &prices)
        .expect("price col");
    dv.add_i64_column(FieldId::new(3), &qtys).expect("qty col");
    dv.add_u64_column(FieldId::new(4), &geo_packed)
        .expect("geo_bin col");
    let geo_bytes: Vec<Option<&[u8]>> = geo_text.iter().map(|o| o.map(str::as_bytes)).collect();
    dv.add_sorted_keyword_column(FieldId::new(5), &geo_bytes)
        .expect("geo_str col");
    dv.add_multi_f64_column(FieldId::new(6), &multi_x)
        .expect("multi_x col");

    let (dv_bytes, _) = dv.finish().expect("dv finish");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv section");

    let mut sf = StoredFieldsWriter::with_defaults();
    for src in &sources {
        match src {
            Some(json) => {
                sf.append_raw_utf8(json.as_bytes()).expect("append source");
            }
            None => {
                sf.append_missing().expect("append missing source");
            }
        }
    }
    let sf_bytes = sf.finish().expect("sf finish");
    qseg.add_section(SectionKind::StoredFields, sf_bytes)
        .expect("add stored fields section");

    let (raw, _) = qseg.into_bytes().expect("qseg finish");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, dls).expect("from_qseg"))
}

fn pack_geo(lat: f64, lon: f64) -> u64 {
    u64::from_be_bytes(encode_geo_point(lat, lon).expect("encode geo"))
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let err = (actual - expected).abs();
    assert!(
        err <= tol,
        "{label}: actual={actual:.12}, expected={expected:.12}, err={err:.3e} > tol={tol:.3e}"
    );
}

#[test]
fn top_hits_inside_terms_fetches_only_winning_sources() {
    let cats = vec![
        Some("books"),
        Some("books"),
        Some("books"),
        Some("books"),
        Some("games"),
        Some("games"),
        Some("games"),
    ];
    let prices = vec![
        Some(10.0),
        Some(50.0),
        Some(30.0),
        Some(20.0),
        Some(60.0),
        Some(15.0),
        Some(40.0),
    ];
    let qtys = vec![
        Some(1),
        Some(2),
        Some(3),
        Some(4),
        Some(5),
        Some(6),
        Some(7),
    ];
    let sources: Vec<Option<String>> = (0..7)
        .map(|i| {
            Some(format!(
                r#"{{"title":"item-{i}","price":{},"secret":"hidden-{i}","tag":"t{i}"}}"#,
                prices[i].unwrap()
            ))
        })
        .collect();

    let seg = build_rich_segment(
        1,
        cats,
        prices,
        qtys,
        vec![None; 7],
        vec![None; 7],
        vec![vec![]; 7],
        sources,
        None,
    );
    let segments = vec![seg];

    // from=1, size=2 sorted by price desc:
    // - books sorted: doc1(50), doc2(30), doc3(20), doc0(10) -> winners are ONLY [doc2, doc3]
    // - games sorted: doc4(60), doc6(40), doc5(15) -> winners are ONLY [doc6, doc5]
    let dsl = r#"{
        "by_cat": {
            "terms": { "field": "category" },
            "aggs": {
                "best": {
                    "top_hits": {
                        "from": 1,
                        "size": 2,
                        "sort": [{ "price": { "order": "desc" } }],
                        "_source": { "includes": ["title", "price"], "excludes": ["secret"] },
                        "docvalue_fields": ["qty"],
                        "version": true,
                        "seq_no_primary_term": true
                    }
                }
            }
        }
    }"#;
    let tree = parse_aggs(dsl).expect("parse aggs");
    let sec = SecurityContext::unrestricted();

    start_source_fetch_trace();
    let res = execute_aggs(&tree, &segments, &sec, None).expect("execute_aggs");
    let trace = take_source_fetch_trace();

    // Must fetch ONLY the 4 winning hits (1 batched call per winning bucket), NEVER docs 0, 1, or 4!
    assert_eq!(trace.len(), 2);
    let mut fetched: Vec<u32> = trace.into_iter().flat_map(|(_, ids)| ids).collect();
    fetched.sort_unstable();
    assert_eq!(fetched, vec![2, 3, 5, 6]);

    let json: Value = serde_json::from_str(&format_aggregations_json(&res).unwrap()).unwrap();
    let buckets = json["by_cat"]["buckets"].as_array().unwrap();
    assert_eq!(buckets.len(), 2);

    let books_hits = buckets[0]["best"]["hits"]["hits"].as_array().unwrap();
    assert_eq!(buckets[0]["best"]["hits"]["total"]["value"], 4);
    assert_eq!(buckets[0]["best"]["hits"]["total"]["relation"], "eq");
    assert_eq!(books_hits.len(), 2);
    assert_eq!(books_hits[0]["_source"]["title"], "item-2");
    assert_eq!(books_hits[0]["_source"]["price"], 30.0);
    assert!(books_hits[0]["_source"].get("secret").is_none());
    assert!(books_hits[0]["_source"].get("tag").is_none());
    assert_eq!(books_hits[0]["sort"][0], 30.0);
    assert_eq!(books_hits[0]["fields"]["qty"][0], 3);
    assert_eq!(books_hits[0]["_version"], 1);
    assert_eq!(books_hits[0]["_seq_no"], 2);
    assert_eq!(books_hits[0]["_primary_term"], 1);
    assert_eq!(books_hits[1]["_source"]["title"], "item-3");
}

#[test]
fn top_hits_async_and_circuit_breaker_enforcement() {
    let seg = build_rich_segment(
        2,
        vec![Some("a"), Some("a"), Some("a")],
        vec![Some(10.0), Some(20.0), Some(30.0)],
        vec![Some(1), Some(2), Some(3)],
        vec![None; 3],
        vec![None; 3],
        vec![vec![]; 3],
        vec![
            Some(r#"{"name":"d0"}"#.to_owned()),
            Some(r#"{"name":"d1"}"#.to_owned()),
            Some(r#"{"name":"d2"}"#.to_owned()),
        ],
        None,
    );
    let segments = vec![seg];
    let sec = SecurityContext::unrestricted();

    // Async execution path properly awaits fetch_stored_sources.
    let tree = parse_aggs(
        r#"{
            "top": {
                "top_hits": {
                    "size": 1,
                    "sort": [{ "price": "desc" }],
                    "_source": true
                }
            }
        }"#,
    )
    .unwrap();
    start_source_fetch_trace();
    let mut fut = pin!(execute_aggs_async(&tree, &segments, &sec, None));
    let mut cx = Context::from_waker(Waker::noop());
    let res = match fut.as_mut().poll(&mut cx) {
        Poll::Ready(r) => r.expect("execute_aggs_async"),
        Poll::Pending => panic!("in-memory qseg stored fields future must be ready"),
    };
    let trace = take_source_fetch_trace();
    assert_eq!(trace, vec![(0, vec![2])]);

    let json: Value = serde_json::from_str(&format_aggregations_json(&res).unwrap()).unwrap();
    assert_eq!(json["top"]["hits"]["hits"][0]["_source"]["name"], "d2");

    // Tiny CircuitBreakerRegistry budget rejects oversized top_hits queue with 429.
    let tiny = CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent: 256,
            request: 64,
            in_flight_requests: 256,
            fielddata: 256,
            knn: 256,
            script: 256,
        },
        0,
    );
    let big_tree = parse_aggs(r#"{"huge":{"top_hits":{"from":100,"size":100}}}"#).unwrap();
    let err = execute_aggs(&big_tree, &segments, &sec, Some(&tiny)).expect_err("must trip 429");
    assert!(
        matches!(err, QuorixError::CircuitBreaking { .. }),
        "expected CircuitBreaking, got {err:?}"
    );
}

#[test]
fn top_metrics_never_fetches_source() {
    let seg = build_rich_segment(
        3,
        vec![Some("x"), Some("x"), Some("x")],
        vec![Some(10.0), Some(99.5), Some(42.0)],
        vec![Some(100), Some(200), Some(300)],
        vec![None; 3],
        vec![None; 3],
        vec![vec![]; 3],
        vec![
            Some(r#"{"should":"never-be-read"}"#.to_owned()),
            Some(r#"{"should":"never-be-read"}"#.to_owned()),
            Some(r#"{"should":"never-be-read"}"#.to_owned()),
        ],
        None,
    );
    let segments = vec![seg];
    let sec = SecurityContext::unrestricted();

    let tree = parse_aggs(
        r#"{
            "tm": {
                "top_metrics": {
                    "size": 2,
                    "metrics": [{ "field": "price" }, { "field": "category" }],
                    "sort": [{ "qty": { "order": "desc" } }]
                }
            }
        }"#,
    )
    .expect("parse top_metrics");

    start_source_fetch_trace();
    let res = execute_aggs(&tree, &segments, &sec, None).expect("execute top_metrics");
    let trace = take_source_fetch_trace();
    assert!(
        trace.is_empty(),
        "top_metrics must perform 0 _source fetches"
    );

    let json: Value = serde_json::from_str(&format_aggregations_json(&res).unwrap()).unwrap();
    let top = json["tm"]["top"].as_array().unwrap();
    assert_eq!(top.len(), 2);
    assert_eq!(top[0]["sort"][0], 300);
    assert_eq!(top[0]["metrics"]["price"], 42.0);
    assert_eq!(top[0]["metrics"]["category"], "x");
    assert_eq!(top[1]["sort"][0], 200);
    assert_eq!(top[1]["metrics"]["price"], 99.5);
}

#[test]
fn geo_bounds_and_centroid_antimeridian_and_empty() {
    let seg = build_rich_segment(
        4,
        vec![Some("a"), Some("a")],
        vec![None, None],
        vec![None, None],
        vec![Some(pack_geo(41.0, 179.0)), Some(pack_geo(40.0, -179.0))],
        vec![Some("41.0,179.0"), Some("40.0,-179.0")],
        vec![vec![], vec![]],
        vec![None, None],
        None,
    );
    let segments = vec![seg];
    let sec = SecurityContext::unrestricted();

    let tree = parse_aggs(
        r#"{
            "wrapped_bin": { "geo_bounds": { "field": "geo_bin", "wrap_longitude": true } },
            "unwrapped_bin": { "geo_bounds": { "field": "geo_bin", "wrap_longitude": false } },
            "wrapped_str": { "geo_bounds": { "field": "geo_str" } },
            "centroid_bin": { "geo_centroid": { "field": "geo_bin" } },
            "centroid_str": { "geo_centroid": { "field": "geo_str" } },
            "empty_bounds": { "geo_bounds": { "field": "missing_geo" } },
            "empty_centroid": { "geo_centroid": { "field": "missing_geo" } }
        }"#,
    )
    .expect("parse geo aggs");
    let res = execute_aggs(&tree, &segments, &sec, None).expect("execute geo aggs");
    let json: Value = serde_json::from_str(&format_aggregations_json(&res).unwrap()).unwrap();

    // Antimeridian wrap_longitude=true: top_left.lon = 179, bottom_right.lon = -179 (span = 2°)
    let wb = &json["wrapped_bin"]["bounds"];
    assert_close(
        wb["top_left"]["lat"].as_f64().unwrap(),
        41.0,
        1e-5,
        "wb tl lat",
    );
    assert_close(
        wb["top_left"]["lon"].as_f64().unwrap(),
        179.0,
        1e-5,
        "wb tl lon",
    );
    assert_close(
        wb["bottom_right"]["lat"].as_f64().unwrap(),
        40.0,
        1e-5,
        "wb br lat",
    );
    assert_close(
        wb["bottom_right"]["lon"].as_f64().unwrap(),
        -179.0,
        1e-5,
        "wb br lon",
    );

    // wrap_longitude=false: top_left.lon = -179, bottom_right.lon = 179 (span = 358°)
    let ub = &json["unwrapped_bin"]["bounds"];
    assert_close(
        ub["top_left"]["lon"].as_f64().unwrap(),
        -179.0,
        1e-5,
        "ub tl lon",
    );
    assert_close(
        ub["bottom_right"]["lon"].as_f64().unwrap(),
        179.0,
        1e-5,
        "ub br lon",
    );

    // Keyword "lat,lon" exact parity
    let ws = &json["wrapped_str"]["bounds"];
    assert_close(
        ws["top_left"]["lon"].as_f64().unwrap(),
        179.0,
        1e-9,
        "ws tl lon",
    );
    assert_close(
        ws["bottom_right"]["lon"].as_f64().unwrap(),
        -179.0,
        1e-9,
        "ws br lon",
    );

    // Centroid
    assert_eq!(json["centroid_bin"]["count"], 2);
    assert_close(
        json["centroid_bin"]["location"]["lat"].as_f64().unwrap(),
        40.5,
        1e-5,
        "centroid_bin lat",
    );
    assert_close(
        json["centroid_str"]["location"]["lat"].as_f64().unwrap(),
        40.5,
        1e-9,
        "centroid_str lat",
    );

    // Empty buckets omit bounds / location
    assert!(json["empty_bounds"].get("bounds").is_none());
    assert_eq!(json["empty_centroid"]["count"], 0);
    assert!(json["empty_centroid"].get("location").is_none());
}

#[test]
fn matrix_stats_multi_segment_exact_moments() {
    // Perfectly linear relationship across 2 segments:
    // x = [1, 2, 3, 4], y = [2, 4, 6, 8] -> cov(x,x)=5/3, cov(y,y)=20/3, cov(x,y)=10/3, corr=1.0
    // Symmetric distribution: skewness = 0.0, Pearson kurtosis = 1.64
    let s1 = build_rich_segment(
        10,
        vec![Some("a"), Some("a")],
        vec![Some(1.0), Some(2.0)],
        vec![Some(2), Some(4)],
        vec![None, None],
        vec![None, None],
        vec![vec![1.0, 3.0], vec![2.0, 4.0]],
        vec![None, None],
        None,
    );
    let s2 = build_rich_segment(
        11,
        vec![Some("a"), Some("a")],
        vec![Some(3.0), Some(4.0)],
        vec![Some(6), Some(8)],
        vec![None, None],
        vec![None, None],
        vec![vec![5.0, 7.0], vec![6.0, 8.0]],
        vec![None, None],
        None,
    );
    let segments = vec![s1, s2];
    let sec = SecurityContext::unrestricted();

    let tree = parse_aggs(
        r#"{
            "ms": {
                "matrix_stats": {
                    "fields": ["price", "qty"],
                    "mode": "avg"
                }
            }
        }"#,
    )
    .expect("parse matrix_stats");
    let res = execute_aggs(&tree, &segments, &sec, None).expect("execute matrix_stats");
    let json: Value = serde_json::from_str(&format_aggregations_json(&res).unwrap()).unwrap();
    assert_eq!(json["ms"]["doc_count"], 4);

    let fields = json["ms"]["fields"].as_array().unwrap();
    let by_name = |name: &str| fields.iter().find(|f| f["name"] == name).unwrap();
    let price = by_name("price");
    let qty = by_name("qty");
    assert_eq!(price["name"], "price");
    assert_eq!(price["count"], 4);
    assert_close(price["mean"].as_f64().unwrap(), 2.5, 1e-12, "price mean");
    assert_close(
        price["variance"].as_f64().unwrap(),
        5.0 / 3.0,
        1e-12,
        "price var",
    );
    assert_close(
        price["skewness"].as_f64().unwrap(),
        0.0,
        1e-12,
        "price skew",
    );
    assert_close(
        price["kurtosis"].as_f64().unwrap(),
        1.64,
        1e-12,
        "price kurt",
    );

    assert_close(
        price["covariance"]["qty"].as_f64().unwrap(),
        10.0 / 3.0,
        1e-12,
        "cov p,q",
    );
    assert_close(
        qty["covariance"]["price"].as_f64().unwrap(),
        10.0 / 3.0,
        1e-12,
        "cov q,p",
    );
    assert_close(
        price["correlation"]["price"].as_f64().unwrap(),
        1.0,
        1e-12,
        "corr p,p",
    );
    assert_close(
        qty["correlation"]["qty"].as_f64().unwrap(),
        1.0,
        1e-12,
        "corr q,q",
    );
    assert_close(
        price["correlation"]["qty"].as_f64().unwrap(),
        1.0,
        1e-12,
        "corr p,q",
    );
    assert_close(
        qty["correlation"]["price"].as_f64().unwrap(),
        1.0,
        1e-12,
        "corr q,p",
    );
}

#[test]
fn fail_closed_dls_and_fls_enforced() {
    let mut allowed = FixedBitset::new_empty(3);
    allowed.set(0); // Only doc 0 is visible under DLS.
    let dls_provider = Arc::new(StaticDlsProvider {
        allowed: Arc::new(allowed),
    });

    let seg = build_rich_segment(
        20,
        vec![Some("a"), Some("a"), Some("a")],
        vec![Some(10.0), Some(1000.0), Some(2000.0)],
        vec![Some(1), Some(2), Some(3)],
        vec![
            Some(pack_geo(10.0, 20.0)),
            Some(pack_geo(80.0, 80.0)),
            Some(pack_geo(-80.0, -80.0)),
        ],
        vec![None; 3],
        vec![vec![], vec![], vec![]],
        vec![
            Some(r#"{"id":"0"}"#.to_owned()),
            Some(r#"{"id":"1"}"#.to_owned()),
            Some(r#"{"id":"2"}"#.to_owned()),
        ],
        Some(dls_provider),
    );
    let segments = vec![seg];

    // DLS: only doc 0 is visible.
    let dls_sec = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
        expr_hash: 1,
        raw_query_json: r#"{"term":{"allowed":true}}"#.to_owned(),
        has_user_substitution: false,
    });
    let tree = parse_aggs(
        r#"{
            "th": { "top_hits": { "size": 5, "sort": [{ "price": "desc" }] } },
            "gc": { "geo_centroid": { "field": "geo_bin" } },
            "ms": { "matrix_stats": { "fields": ["price", "qty"] } }
        }"#,
    )
    .unwrap();
    let res = execute_aggs(&tree, &segments, &dls_sec, None).expect("dls exec");
    match &res["th"] {
        AggResult::Metric(MetricResult::TopHits(th)) => {
            assert_eq!(th.hits.total.value, 1);
            assert_eq!(th.hits.hits.len(), 1);
        }
        other => panic!("unexpected: {other:?}"),
    }
    match &res["gc"] {
        AggResult::Metric(MetricResult::GeoCentroid(gc)) => {
            assert_eq!(gc.count, 1);
            assert_close(gc.location.unwrap().lat, 10.0, 1e-5, "dls centroid lat");
        }
        other => panic!("unexpected: {other:?}"),
    }
    match &res["ms"] {
        AggResult::Metric(MetricResult::MatrixStats(ms)) => {
            assert_eq!(ms.doc_count, 1);
        }
        other => panic!("unexpected: {other:?}"),
    }

    // FLS: top_hits requesting _source fails closed with QuorixError::Forbidden.
    let fls_sec =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["price".to_owned()]));
    let err = execute_aggs(&tree, &segments, &fls_sec, None).expect_err("fls must fail closed");
    assert!(
        matches!(err, QuorixError::Forbidden { .. }),
        "expected Forbidden, got {err:?}"
    );
}

#[test]
fn a_top_hit_without_index_and_routing_is_still_read() {
    // Results of an older node name neither.
    let hit: quorix_agg::TopHitEntry =
        serde_json::from_str(r#"{"_id":"1","_score":null}"#).expect("older hit");
    assert_eq!((hit.index, hit.routing), (None, None));
}
