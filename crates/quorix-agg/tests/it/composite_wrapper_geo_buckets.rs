//! Integration tests aggregations:
//! `composite`, `filter`, `filters`, `missing`, `global`, `sampler`, `diversified_sampler`,
//! `geo_distance`, `geohash_grid`, `geotile_grid`, and `geohex_grid`.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use quorix_agg::{
    AggResult, CompositeKeyValue, FiltersResult, GeoDistanceResult, MetricResult, encode_geohash,
    encode_geohex, encode_geotile, execute_aggs, execute_aggs_with_masks,
    execute_aggs_with_masks_and_scores, format_aggregations_json, parse_aggs,
};
use quorix_common::{
    BreakerLimits, CircuitBreakerRegistry, DlsFilter, FieldId, FixedBitset, FlsPolicy,
    SecurityContext, SegmentUlid,
};
use quorix_index::{
    DlsBitsetProvider, DocValuesSectionWriter, FieldBm25Stats, FieldInfoEntry, FieldInfosProto,
    NormsWriter, PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader, QsegWriter,
    SectionKind, SegmentReader, TermDictSectionWriter, TermMeta, encode_geo_point,
};
use quorix_query::decode_geohash_bbox;
use quorix_query::decode_geohex_bbox;
use quorix_query::decode_geotile_bbox;
use serde_json::Value;

fn field_entry(field_id: u32, name: &str, field_type: &str, indexed: bool) -> FieldInfoEntry {
    FieldInfoEntry {
        field_id,
        name: name.to_owned(),
        field_type: field_type.to_owned(),
        indexed,
        stored: false,
        doc_values: true,
        multi_valued: false,
        norms: indexed,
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

struct RichDoc<'a> {
    region: Option<&'a str>,
    status: Option<&'a str>,
    price: Option<f64>,
    ts: Option<i64>,
    location: Option<(f64, f64)>,
}

fn build_rich_segment(
    ulid_seed: u128,
    docs: &[RichDoc<'_>],
    dls: Option<Arc<dyn DlsBitsetProvider>>,
    deleted: &[u32],
) -> Arc<dyn SegmentReader> {
    let doc_count = docs.len() as u32;
    let ulid = SegmentUlid::from_bytes(ulid_seed.to_le_bytes());
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("qseg writer");

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field_entry(1, "region", "keyword", true),
            field_entry(2, "status", "keyword", true),
            field_entry(3, "price", "double", false),
            field_entry(4, "ts", "date", false),
            field_entry(5, "location", "geo_point", false),
        ],
    };
    qseg.add_field_infos(&field_infos).expect("field infos");

    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    let regions: Vec<Option<&[u8]>> = docs.iter().map(|d| d.region.map(str::as_bytes)).collect();
    let statuses: Vec<Option<&[u8]>> = docs.iter().map(|d| d.status.map(str::as_bytes)).collect();
    let prices: Vec<Option<f64>> = docs.iter().map(|d| d.price).collect();
    let timestamps: Vec<Option<i64>> = docs.iter().map(|d| d.ts).collect();
    let locations: Vec<Option<u64>> = docs
        .iter()
        .map(|d| {
            d.location
                .map(|(lat, lon)| u64::from_be_bytes(encode_geo_point(lat, lon).expect("encode")))
        })
        .collect();

    dv.add_sorted_keyword_column(FieldId::new(1), &regions)
        .expect("region dv");
    dv.add_sorted_keyword_column(FieldId::new(2), &statuses)
        .expect("status dv");
    dv.add_f64_column(FieldId::new(3), &prices)
        .expect("price dv");
    dv.add_i64_column(FieldId::new(4), &timestamps)
        .expect("ts dv");
    dv.add_u64_column(FieldId::new(5), &locations)
        .expect("location dv");
    let (dv_bytes, _) = dv.finish().expect("dv finish");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");

    // Postings + TermDict for region (1) and status (2) so `filter` / `filters` work.
    let mut pw = PostingsSectionWriter::new();
    let mut tw = TermDictSectionWriter::new();
    let mut nw = NormsWriter::new(doc_count).expect("norms writer");
    let mut field_stats = Vec::new();

    for (fid, getter) in [
        (
            1_u32,
            (|d: &RichDoc<'_>| d.region) as for<'a> fn(&'a RichDoc<'a>) -> Option<&'a str>,
        ),
        (
            2_u32,
            (|d: &RichDoc<'_>| d.status) as for<'a> fn(&'a RichDoc<'a>) -> Option<&'a str>,
        ),
    ] {
        let mut inverted: BTreeMap<Vec<u8>, Vec<PostingInput>> = BTreeMap::new();
        let mut norms = vec![0_u8; docs.len()];
        let mut sum_ttf = 0_u64;
        let mut f_doc_count = 0_u64;
        for (doc_id, doc) in docs.iter().enumerate() {
            if let Some(tok) = getter(doc) {
                inverted
                    .entry(tok.as_bytes().to_vec())
                    .or_default()
                    .push(PostingInput::new(doc_id as u32, 1, 1));
                norms[doc_id] = 1;
                sum_ttf += 1;
                f_doc_count += 1;
            }
        }
        let mut entries = Vec::with_capacity(inverted.len());
        let sum_df: u64 = inverted.values().map(|v| v.len() as u64).sum();
        for (term, postings) in inverted {
            let meta = pw.write_term(&postings, true).expect("write term");
            entries.push((term, TermMeta::from(&meta)));
        }
        tw.write_field(
            fid,
            u64::from(doc_count),
            entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .expect("term dict");
        nw.add_field(FieldId::new(fid), norms).expect("norms");
        field_stats.push(FieldBm25Stats {
            field_id: fid,
            doc_count: f_doc_count,
            sum_total_term_freq: sum_ttf,
            sum_doc_freq: sum_df,
        });
    }

    let (td_bytes, _) = tw.finish().expect("td finish");
    qseg.set_field_stats(field_stats);
    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("add td");
    qseg.add_section(SectionKind::Postings, pw.finish())
        .expect("add postings");
    nw.finish_into_qseg(&mut qseg).expect("add norms");

    let (raw, _) = qseg.into_bytes().expect("qseg finish");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("qseg open"));
    let del_opt = if deleted.is_empty() {
        None
    } else {
        let mut live = quorix_index::LiveDocs::new_all_live(ulid, doc_count).expect("live docs");
        for &d in deleted {
            live.delete(d).expect("mark deleted");
        }
        Some(Arc::new(live))
    };
    Arc::new(QsegSegmentReader::from_qseg(reader, del_opt, dls).expect("from_qseg"))
}

#[test]
fn composite_sources_order_missing_and_sub_aggs() {
    let docs = vec![
        RichDoc {
            region: Some("us"),
            status: Some("ok"),
            price: Some(12.0),
            ts: Some(1_700_000_000_000),
            location: Some((40.71, -74.01)),
        },
        RichDoc {
            region: Some("us"),
            status: Some("ok"),
            price: Some(18.0),
            ts: Some(1_700_000_000_000),
            location: Some((40.72, -74.00)),
        },
        RichDoc {
            region: Some("eu"),
            status: Some("err"),
            price: Some(25.0),
            ts: Some(1_700_086_400_000),
            location: Some((52.52, 13.40)),
        },
        RichDoc {
            region: None,
            status: Some("ok"),
            price: Some(5.0),
            ts: Some(1_700_000_000_000),
            location: Some((51.50, -0.12)),
        },
    ];
    let seg = build_rich_segment(1, &docs, None, &[]);
    let sec = SecurityContext::unrestricted();

    let json = r#"{
        "comp": {
            "composite": {
                "size": 2,
                "sources": [
                    { "region": { "terms": { "field": "region", "order": "desc", "missing_bucket": true } } },
                    { "p_bucket": { "histogram": { "field": "price", "interval": 10.0 } } },
                    { "day": { "date_histogram": { "field": "ts", "calendar_interval": "1d" } } },
                    { "tile": { "geotile_grid": { "field": "location", "precision": 5 } } }
                ]
            },
            "aggs": {
                "avg_price": { "avg": { "field": "price" } }
            }
        }
    }"#;
    let tree = parse_aggs(json).expect("parse composite");
    let res = execute_aggs(&tree, std::slice::from_ref(&seg), &sec, None).expect("exec composite");
    let Some(AggResult::Composite(page1)) = res.get("comp") else {
        panic!("expected composite result");
    };
    assert_eq!(page1.buckets.len(), 2);
    assert_eq!(
        page1.buckets[0].key.get("region"),
        Some(&CompositeKeyValue::String("us".to_owned()))
    );
    assert_eq!(page1.buckets[0].doc_count, 2);
    assert_eq!(
        page1.buckets[0].sub_aggs.get("avg_price"),
        Some(&AggResult::Metric(MetricResult::Single {
            value: Some(15.0),
            value_as_string: None,
        }))
    );
    assert_eq!(
        page1.buckets[1].key.get("region"),
        Some(&CompositeKeyValue::String("eu".to_owned()))
    );
    assert!(page1.after_key.is_some());

    // Fetch second page using `after_key` — should emit the missing_bucket ("region": null).
    let after_json = serde_json::to_string(page1.after_key.as_ref().unwrap()).unwrap();
    let json2 = format!(
        r#"{{
            "comp": {{
                "composite": {{
                    "size": 10,
                    "after": {after_json},
                    "sources": [
                        {{ "region": {{ "terms": {{ "field": "region", "order": "desc", "missing_bucket": true }} }} }},
                        {{ "p_bucket": {{ "histogram": {{ "field": "price", "interval": 10.0 }} }} }},
                        {{ "day": {{ "date_histogram": {{ "field": "ts", "calendar_interval": "1d" }} }} }},
                        {{ "tile": {{ "geotile_grid": {{ "field": "location", "precision": 5 }} }} }}
                    ]
                }}
            }}
        }}"#
    );
    let tree2 = parse_aggs(&json2).expect("parse page2");
    let res2 = execute_aggs(&tree2, &[seg], &sec, None).expect("exec page2");
    let Some(AggResult::Composite(page2)) = res2.get("comp") else {
        panic!("expected composite page2");
    };
    assert_eq!(page2.buckets.len(), 1);
    assert_eq!(
        page2.buckets[0].key.get("region"),
        Some(&CompositeKeyValue::Null)
    );
    assert_eq!(page2.buckets[0].doc_count, 1);

    let out_json = format_aggregations_json(&res).expect("serialize");
    let parsed: Value = serde_json::from_str(&out_json).expect("valid json");
    assert!(parsed["comp"]["after_key"].is_object());
    assert!(parsed["comp"]["buckets"].is_array());
}

#[test]
fn composite_pagination_has_no_duplicates_and_no_gaps() {
    let total_buckets: usize = if cfg!(miri) { 120 } else { 20_000 };
    let page_size: usize = if cfg!(miri) { 17 } else { 1_000 };

    let mut docs = Vec::with_capacity(total_buckets);
    let mut keys: Vec<String> = Vec::with_capacity(total_buckets);
    for i in 0..total_buckets {
        keys.push(format!("k{i:06}"));
    }
    for k in &keys {
        docs.push(RichDoc {
            region: Some(k.as_str()),
            status: None,
            price: None,
            ts: None,
            location: None,
        });
    }

    let ulid = SegmentUlid::from_bytes(99_u128.to_le_bytes());
    let mut qseg = QsegWriter::new(ulid, total_buckets as u32).expect("qseg");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![field_entry(1, "k", "keyword", false)],
    })
    .expect("fi");
    let mut dv = DocValuesSectionWriter::new(total_buckets as u32).expect("dv");
    let col: Vec<Option<&[u8]>> = keys.iter().map(|s| Some(s.as_bytes())).collect();
    dv.add_sorted_keyword_column(FieldId::new(1), &col)
        .expect("col");
    let (dv_bytes, _) = dv.finish().expect("dv finish");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");
    let (raw, _) = qseg.into_bytes().expect("finish");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open"));
    let seg: Arc<dyn SegmentReader> =
        Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg"));
    let sec = SecurityContext::unrestricted();

    let mut seen: HashSet<String> = HashSet::with_capacity(total_buckets);
    let mut after: Option<BTreeMap<String, CompositeKeyValue>> = None;
    let mut pages = 0usize;

    loop {
        let after_clause = match &after {
            Some(a) => format!(r#""after": {},"#, serde_json::to_string(a).unwrap()),
            None => String::new(),
        };
        let dsl = format!(
            r#"{{ "c": {{ "composite": {{ {after_clause} "size": {page_size}, "sources": [ {{ "k": {{ "terms": {{ "field": "k", "order": "asc" }} }} }} ] }} }} }}"#
        );
        let tree = parse_aggs(&dsl).expect("parse");
        let res = execute_aggs(&tree, &[Arc::clone(&seg)], &sec, None).expect("exec");
        let Some(AggResult::Composite(page)) = res.get("c") else {
            panic!("expected composite");
        };
        if page.buckets.is_empty() {
            assert!(page.after_key.is_none());
            break;
        }
        pages += 1;
        for b in &page.buckets {
            let Some(CompositeKeyValue::String(k)) = b.key.get("k") else {
                panic!("expected string key");
            };
            assert!(seen.insert(k.clone()), "duplicate bucket key {k}");
            assert_eq!(b.doc_count, 1);
        }
        after = page.after_key.clone();
    }

    assert_eq!(seen.len(), total_buckets);
    assert!(pages >= total_buckets.div_ceil(page_size));
}

#[test]
fn filter_filters_missing_global_and_dls_isolation() {
    let docs = vec![
        RichDoc {
            region: Some("us"),
            status: Some("ok"),
            price: Some(10.0),
            ts: None,
            location: None,
        },
        RichDoc {
            region: Some("us"),
            status: Some("err"),
            price: None,
            ts: None,
            location: None,
        },
        RichDoc {
            region: Some("eu"),
            status: Some("ok"),
            price: Some(30.0),
            ts: None,
            location: None,
        },
        // doc 3 is excluded by DLS
        RichDoc {
            region: Some("eu"),
            status: Some("ok"),
            price: Some(999.0),
            ts: None,
            location: None,
        },
        // doc 4 is deleted (tombstone)
        RichDoc {
            region: Some("us"),
            status: Some("ok"),
            price: Some(500.0),
            ts: None,
            location: None,
        },
    ];
    let mut allowed = FixedBitset::new_empty(docs.len() as u32);
    allowed.set(0);
    allowed.set(1);
    allowed.set(2);
    allowed.set(4); // deleted anyway
    let seg = build_rich_segment(
        2,
        &docs,
        Some(Arc::new(StaticDlsProvider {
            allowed: Arc::new(allowed),
        })),
        &[4],
    );

    let sec = SecurityContext::unrestricted()
        .with_dls(DlsFilter::Predicate {
            expr_hash: 1,
            raw_query_json: r#"{"term":{"region":"us"}}"#.to_owned(),
            has_user_substitution: false,
        })
        .with_fls(FlsPolicy::Unrestricted);

    let json = r#"{
        "only_ok": {
            "filter": { "term": { "status": "ok" } },
            "aggs": { "sum_p": { "sum": { "field": "price" } } }
        },
        "by_region_keyed": {
            "filters": {
                "other_bucket": true,
                "other_bucket_key": "rest",
                "filters": {
                    "us_docs": { "term": { "region": "us" } }
                }
            }
        },
        "by_region_anon": {
            "filters": {
                "other_bucket": true,
                "filters": [
                    { "term": { "region": "us" } },
                    { "term": { "status": "err" } }
                ]
            }
        },
        "no_price": {
            "missing": { "field": "price" }
        },
        "all_permitted": {
            "global": {},
            "aggs": { "sum_p": { "sum": { "field": "price" } } }
        }
    }"#;

    let tree = parse_aggs(json).expect("parse wrapper aggs");
    // Enclosing mask selects ONLY doc 0 — `global` must ignore it while STILL honoring DLS + tombstone!
    let res = execute_aggs_with_masks(&tree, &[seg], &sec, None, |_seg, base, mask| {
        if base == 0 {
            mask.set(0);
        }
    })
    .expect("exec wrapper aggs");

    let Some(AggResult::Filter(f)) = res.get("only_ok") else {
        panic!("expected filter");
    };
    assert_eq!(f.doc_count, 1);

    let Some(AggResult::Filters(FiltersResult::Keyed { buckets })) = res.get("by_region_keyed")
    else {
        panic!("expected keyed filters");
    };
    assert_eq!(buckets["us_docs"].doc_count, 1);
    assert_eq!(buckets["rest"].doc_count, 0);

    let Some(AggResult::Filters(FiltersResult::Anonymous { buckets })) = res.get("by_region_anon")
    else {
        panic!("expected anon filters");
    };
    assert_eq!(buckets.len(), 3);
    assert_eq!(buckets[0].doc_count, 1);
    assert_eq!(buckets[1].doc_count, 0);
    assert_eq!(buckets[2].doc_count, 0);

    let Some(AggResult::Missing(m)) = res.get("no_price") else {
        panic!("expected missing");
    };
    assert_eq!(m.doc_count, 0);

    let Some(AggResult::Global(g)) = res.get("all_permitted") else {
        panic!("expected global");
    };
    // Docs 0, 1, 2 are live & DLS-permitted (doc 3 blocked by DLS, doc 4 tombstoned).
    assert_eq!(g.doc_count, 3);
    assert_eq!(
        g.sub_aggs.get("sum_p"),
        Some(&AggResult::Metric(MetricResult::Single {
            value: Some(40.0), // 10 + 30 (excludes doc 3=999 and doc 4=500!)
            value_as_string: None,
        }))
    );
}

#[test]
fn sampler_and_diversified_sampler_top_scored_per_shard() {
    let docs = vec![
        RichDoc {
            region: Some("a"),
            status: None,
            price: Some(1.0),
            ts: None,
            location: None,
        }, // score 10
        RichDoc {
            region: Some("a"),
            status: None,
            price: Some(2.0),
            ts: None,
            location: None,
        }, // score 9
        RichDoc {
            region: Some("a"),
            status: None,
            price: Some(3.0),
            ts: None,
            location: None,
        }, // score 8
        RichDoc {
            region: Some("b"),
            status: None,
            price: Some(4.0),
            ts: None,
            location: None,
        }, // score 7
        RichDoc {
            region: Some("c"),
            status: None,
            price: Some(5.0),
            ts: None,
            location: None,
        }, // score 6
    ];
    let seg = build_rich_segment(3, &docs, None, &[]);
    let sec = SecurityContext::unrestricted();
    let scores = [10.0_f32, 9.0, 8.0, 7.0, 6.0];

    let json = r#"{
        "top2": {
            "sampler": { "shard_size": 2 },
            "aggs": { "sum_p": { "sum": { "field": "price" } } }
        },
        "div_sample": {
            "diversified_sampler": {
                "field": "region",
                "shard_size": 3,
                "max_docs_per_value": 1
            },
            "aggs": { "sum_p": { "sum": { "field": "price" } } }
        }
    }"#;
    let tree = parse_aggs(json).expect("parse sampler");
    let res = execute_aggs_with_masks_and_scores(
        &tree,
        &[seg],
        &sec,
        None,
        |_s, _b, m| m.set_all(),
        |_s, doc_id| scores[doc_id as usize],
    )
    .expect("exec sampler");

    let Some(AggResult::Sampler(s)) = res.get("top2") else {
        panic!("expected sampler");
    };
    assert_eq!(s.doc_count, 2);
    // Top 2 docs are doc 0 (price=1) and doc 1 (price=2) -> sum 3.0
    assert_eq!(
        s.sub_aggs.get("sum_p"),
        Some(&AggResult::Metric(MetricResult::Single {
            value: Some(3.0),
            value_as_string: None,
        }))
    );

    let Some(AggResult::DiversifiedSampler(ds)) = res.get("div_sample") else {
        panic!("expected diversified_sampler");
    };
    assert_eq!(ds.doc_count, 3);
    // With max_docs_per_value=1 on region: doc 0 ("a", 1.0), doc 3 ("b", 4.0), doc 4 ("c", 5.0) -> sum 10.0
    assert_eq!(
        ds.sub_aggs.get("sum_p"),
        Some(&AggResult::Metric(MetricResult::Single {
            value: Some(10.0),
            value_as_string: None,
        }))
    );
}

#[test]
fn geo_distance_and_grid_aggs_with_bounds_and_roundtrip() {
    // Round-trip sanity with quorix_query decoders.
    let gh = encode_geohash(52.52, 13.405, 5).expect("geohash");
    let gh_bb = decode_geohash_bbox(&gh).expect("decode geohash");
    assert!(gh_bb.min_lat <= 52.52 && 52.52 <= gh_bb.max_lat);
    let gt = encode_geotile(52.52, 13.405, 7).expect("geotile");
    let parts: Vec<&str> = gt.split('/').collect();
    let gt_bb = decode_geotile_bbox(
        parts[0].parse().unwrap(),
        parts[1].parse().unwrap(),
        parts[2].parse().unwrap(),
    )
    .expect("decode geotile");
    assert!(gt_bb.min_lat <= 52.52 && 52.52 <= gt_bb.max_lat);
    let hx = encode_geohex(52.52, 13.405, 5).expect("geohex");
    assert!(decode_geohex_bbox(&hx).is_ok());

    let docs = vec![
        RichDoc {
            region: None,
            status: None,
            price: Some(10.0),
            ts: None,
            location: Some((52.52, 13.405)), // Berlin (0 km)
        },
        RichDoc {
            region: None,
            status: None,
            price: Some(20.0),
            ts: None,
            location: Some((52.40, 13.06)), // Potsdam (~27 km)
        },
        RichDoc {
            region: None,
            status: None,
            price: Some(30.0),
            ts: None,
            location: Some((48.135, 11.582)), // Munich (~504 km)
        },
    ];
    let seg = build_rich_segment(4, &docs, None, &[]);
    let sec = SecurityContext::unrestricted();

    let json = r#"{
        "rings_unkeyed": {
            "geo_distance": {
                "field": "location",
                "origin": { "lat": 52.52, "lon": 13.405 },
                "unit": "km",
                "distance_type": "arc",
                "ranges": [
                    { "to": 10 },
                    { "from": 10, "to": 100 },
                    { "from": 100, "key": "far" }
                ]
            },
            "aggs": { "sum_p": { "sum": { "field": "price" } } }
        },
        "rings_keyed": {
            "geo_distance": {
                "field": "location",
                "origin": [13.405, 52.52],
                "unit": "km",
                "distance_type": "plane",
                "keyed": true,
                "ranges": [
                    { "to": 100, "key": "near" },
                    { "from": 100, "key": "far" }
                ]
            }
        },
        "gh": {
            "geohash_grid": {
                "field": "location",
                "precision": 5,
                "size": 10,
                "bounds": {
                    "top_left": { "lat": 53.0, "lon": 12.5 },
                    "bottom_right": { "lat": 52.0, "lon": 14.0 }
                }
            }
        },
        "gt": {
            "geotile_grid": {
                "field": "location",
                "precision": 7,
                "size": 10
            }
        },
        "hx": {
            "geohex_grid": {
                "field": "location",
                "precision": 5,
                "size": 10
            }
        }
    }"#;

    let tree = parse_aggs(json).expect("parse geo aggs");
    let res = execute_aggs(&tree, &[seg], &sec, None).expect("exec geo aggs");

    let Some(AggResult::GeoDistance(GeoDistanceResult::Unkeyed { buckets })) =
        res.get("rings_unkeyed")
    else {
        panic!("expected unkeyed geo_distance");
    };
    assert_eq!(buckets.len(), 3);
    assert_eq!(buckets[0].doc_count, 1);
    assert_eq!(buckets[1].doc_count, 1);
    assert_eq!(buckets[2].key, "far");
    assert_eq!(buckets[2].doc_count, 1);

    let Some(AggResult::GeoDistance(GeoDistanceResult::Keyed { buckets })) = res.get("rings_keyed")
    else {
        panic!("expected keyed geo_distance");
    };
    assert_eq!(buckets["near"].doc_count, 2);
    assert_eq!(buckets["far"].doc_count, 1);

    let Some(AggResult::GeohashGrid(gh_res)) = res.get("gh") else {
        panic!("expected geohash_grid");
    };
    // Bounds exclude Munich.
    let gh_total: u64 = gh_res.buckets.iter().map(|b| b.doc_count).sum();
    assert_eq!(gh_total, 2);

    let Some(AggResult::GeotileGrid(gt_res)) = res.get("gt") else {
        panic!("expected geotile_grid");
    };
    let gt_total: u64 = gt_res.buckets.iter().map(|b| b.doc_count).sum();
    assert_eq!(gt_total, 3);

    let Some(AggResult::GeohexGrid(hx_res)) = res.get("hx") else {
        panic!("expected geohex_grid");
    };
    let hx_total: u64 = hx_res.buckets.iter().map(|b| b.doc_count).sum();
    assert_eq!(hx_total, 3);
}

#[test]
fn geo_grid_respects_circuit_breaker() {
    let docs = vec![RichDoc {
        region: None,
        status: None,
        price: None,
        ts: None,
        location: Some((52.52, 13.405)),
    }];
    let seg = build_rich_segment(5, &docs, None, &[]);
    let sec = SecurityContext::unrestricted();
    let breaker = CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent: 256,
            request: 16,
            in_flight_requests: 256,
            fielddata: 256,
            knn: 256,
            script: 256,
        },
        0,
    );
    let tree =
        parse_aggs(r#"{ "g": { "geotile_grid": { "field": "location", "precision": 7 } } }"#)
            .expect("parse");
    let err = execute_aggs(&tree, &[seg], &sec, Some(&breaker)).expect_err("should trip breaker");
    assert!(matches!(
        err,
        quorix_common::QuorixError::CircuitBreaking { .. }
    ));
}

#[test]
fn composite_after_accepts_null_and_bool_literals() {
    let tree = parse_aggs(
        r#"{
            "c": {
                "composite": {
                    "sources": [
                        { "k": { "terms": { "field": "cat", "missing_bucket": true } } },
                        { "b": { "terms": { "field": "flag", "missing_bucket": true } } }
                    ],
                    "after": { "k": null, "b": true }
                }
            }
        }"#,
    )
    .expect("composite after null/bool must parse");
    assert!(tree.aggs.contains_key("c"));
    let tree_false = parse_aggs(
        r#"{
            "c": {
                "composite": {
                    "sources": [
                        { "b": { "terms": { "field": "flag", "missing_bucket": true } } }
                    ],
                    "after": { "b": false }
                }
            }
        }"#,
    )
    .expect("composite after false must parse");
    assert!(tree_false.aggs.contains_key("c"));
}

#[test]
fn date_histogram_istanbul_dst_fallback_keeps_both_offsets() {
    let tz = quorix_agg::resolve_time_zone(Some("Europe/Istanbul")).expect("tz");
    // 2015-11-08 00:30Z = 03:30+03:00, 01:30Z = 03:30+02:00, 02:30Z = 04:30+02:00.
    let a = quorix_agg::floor_calendar_ms(1446942600000, quorix_agg::CalendarInterval::Hour, &tz)
        .expect("floor a");
    let b = quorix_agg::floor_calendar_ms(1446946200000, quorix_agg::CalendarInterval::Hour, &tz)
        .expect("floor b");
    let c = quorix_agg::floor_calendar_ms(1446949800000, quorix_agg::CalendarInterval::Hour, &tz)
        .expect("floor c");
    assert_eq!(a, 1446940800000);
    assert_eq!(b, 1446944400000);
    assert_eq!(c, 1446948000000);
}

#[test]
fn composite_date_after_key_respects_time_zone() {
    let docs = vec![
        RichDoc {
            region: Some("alpha"),
            status: None,
            price: None,
            ts: Some(1704070800000), // 2024-01-01T01:00:00Z = 2024-01-01 04:00+03
            location: None,
        },
        RichDoc {
            region: Some("alpha"),
            status: None,
            price: None,
            ts: Some(1704173400000), // 2024-01-02T05:30:00Z = 2024-01-02 08:30+03
            location: None,
        },
        RichDoc {
            region: Some("beta"),
            status: None,
            price: None,
            ts: Some(1445733000000), // 2015-10-25T00:30:00Z
            location: None,
        },
    ];
    let seg = build_rich_segment(9, &docs, None, &[]);
    let sec = SecurityContext::unrestricted();
    let p1 = parse_aggs(
        r#"{
            "a": {
                "composite": {
                    "size": 2,
                    "after": { "c": "alpha", "t": "2024-01-02 00:00" },
                    "sources": [
                        { "c": { "terms": { "field": "region", "missing_bucket": true, "order": "desc" } } },
                        { "t": { "date_histogram": { "field": "ts", "calendar_interval": "day", "time_zone": "Europe/Istanbul", "format": "yyyy-MM-dd HH:mm", "missing_bucket": true, "order": "desc" } } }
                    ]
                }
            }
        }"#,
    )
    .expect("parse");
    let res = execute_aggs(&p1, &[seg], &sec, None).expect("exec");
    let v = serde_json::to_value(&res["a"]).expect("json");
    let buckets = v["buckets"].as_array().expect("buckets");
    assert_eq!(buckets.len(), 1, "must not repeat 2024-01-02 bucket: {v}");
    assert_eq!(
        buckets[0]["key"]["t"],
        serde_json::json!("2024-01-01 00:00")
    );
}
