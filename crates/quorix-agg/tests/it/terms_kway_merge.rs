//! Integration and scale tests for k-way merge `terms` aggregations:
//! Zero-NRT-spike Streaming K-Way Merge `terms` bucket aggregation & 2-pass `breadth_first`.

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_agg::{
    AggResult, MetricResult, SortedTermStream, TermsAggSpec, TermsCollectMode, TermsResult,
    execute_aggs, execute_aggs_with_masks, format_aggregations_json, parse_aggs,
    should_use_breadth_first, streaming_kway_merge_streams,
};
use quorix_common::{
    BreakerKind, BreakerLimits, CircuitBreakerRegistry, DlsFilter, FieldId, FixedBitset,
    QuorixResult, SecurityContext, SegmentUlid,
};
use quorix_index::{
    DlsBitsetProvider, DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, QsegReader,
    QsegSegmentReader, QsegWriter, SectionKind, SegmentReader,
};

fn field_entry(field_id: u32, name: &str, field_type: &str, multi_valued: bool) -> FieldInfoEntry {
    FieldInfoEntry {
        field_id,
        name: name.to_owned(),
        field_type: field_type.to_owned(),
        indexed: false,
        stored: false,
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
fn build_keyword_segment(
    ulid_seed: u128,
    categories: Vec<Option<&str>>,
    prices: Vec<Option<f64>>,
    regions: Vec<Option<&str>>,
    tags: Vec<Vec<&str>>,
    codes: Vec<Option<i64>>,
    flags: Vec<Option<bool>>,
    dls_allowed_docs: Option<&[u32]>,
) -> Arc<dyn SegmentReader> {
    let doc_count = categories.len() as u32;
    let ulid = SegmentUlid::from_bytes(ulid_seed.to_le_bytes());
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("qseg writer");
    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field_entry(1, "category", "keyword", false),
            field_entry(2, "price", "double", false),
            field_entry(3, "region", "keyword", false),
            field_entry(4, "tags", "keyword", true),
            field_entry(5, "code", "long", false),
            field_entry(6, "active", "boolean", false),
        ],
    };
    qseg.add_field_infos(&field_infos).expect("field infos");

    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    let cat_bytes: Vec<Option<&[u8]>> = categories
        .into_iter()
        .map(|o| o.map(str::as_bytes))
        .collect();
    dv.add_sorted_keyword_column(FieldId::new(1), &cat_bytes)
        .expect("category col");
    dv.add_f64_column(FieldId::new(2), &prices)
        .expect("price col");
    let reg_bytes: Vec<Option<&[u8]>> = regions.into_iter().map(|o| o.map(str::as_bytes)).collect();
    dv.add_sorted_keyword_column(FieldId::new(3), &reg_bytes)
        .expect("region col");
    let tag_bytes: Vec<Vec<&[u8]>> = tags
        .into_iter()
        .map(|row| row.into_iter().map(str::as_bytes).collect())
        .collect();
    dv.add_sorted_keyword_multi_column(FieldId::new(4), &tag_bytes)
        .expect("tags col");
    dv.add_i64_column(FieldId::new(5), &codes)
        .expect("code col");
    dv.add_bool_column(FieldId::new(6), &flags)
        .expect("active col");

    let (dv_bytes, _) = dv.finish().expect("dv finish");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv section");
    let (raw, _) = qseg.into_bytes().expect("qseg finish");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));

    let dls_provider: Option<Arc<dyn DlsBitsetProvider>> = dls_allowed_docs.map(|allowed| {
        let mut bs = FixedBitset::new_empty(doc_count);
        for &doc_id in allowed {
            bs.set(doc_id);
        }
        Arc::new(StaticDlsProvider {
            allowed: Arc::new(bs),
        }) as Arc<dyn DlsBitsetProvider>
    });

    Arc::new(QsegSegmentReader::from_qseg(reader, None, dls_provider).expect("from_qseg"))
}

fn unwrap_terms<'a>(results: &'a BTreeMap<String, AggResult>, name: &str) -> &'a TermsResult {
    match results.get(name) {
        Some(AggResult::Terms(t)) => t,
        other => panic!("expected Terms result for [{name}], got {other:?}"),
    }
}

fn unwrap_single_metric(results: &BTreeMap<String, AggResult>, name: &str) -> Option<f64> {
    match results.get(name) {
        Some(AggResult::Metric(MetricResult::Single { value, .. })) => *value,
        other => panic!("expected Single metric result for [{name}], got {other:?}"),
    }
}

#[test]
fn multi_segment_exact_kway_merge_and_json_envelope() {
    let seg_data: Vec<Vec<Option<&str>>> = vec![
        vec![
            Some("alpha"),
            Some("beta"),
            Some("alpha"),
            Some("seg0_only"),
        ],
        vec![Some("beta"), Some("gamma"), Some("beta"), Some("seg1_only")],
        vec![Some("alpha"), Some("delta"), Some("alpha"), Some("gamma")],
        vec![
            Some("epsilon"),
            Some("alpha"),
            Some("seg3_only"),
            Some("beta"),
        ],
        vec![Some("zeta"), Some("alpha"), Some("beta"), Some("delta")],
        vec![Some("gamma"), Some("eta"), Some("seg5_only"), Some("alpha")],
    ];

    let mut ground_truth: BTreeMap<&str, u64> = BTreeMap::new();
    let mut segments = Vec::new();
    for (idx, cats) in seg_data.iter().enumerate() {
        for c in cats.iter().flatten() {
            *ground_truth.entry(*c).or_insert(0) += 1;
        }
        let n = cats.len();
        segments.push(build_keyword_segment(
            (idx + 1) as u128,
            cats.clone(),
            vec![Some(10.0); n],
            vec![Some("us-east"); n],
            vec![vec![]; n],
            vec![Some(idx as i64); n],
            vec![Some(true); n],
            None,
        ));
    }

    let query = r#"{
        "by_cat": {
            "terms": {
                "field": "category",
                "size": 3,
                "show_term_doc_count_error": true
            }
        }
    }"#;
    let tree = parse_aggs(query).expect("parse terms agg");
    let sec = SecurityContext::unrestricted();
    let breaker = CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent: 4 * 1024 * 1024,
            request: 4 * 1024 * 1024,
            fielddata: 1024 * 1024,
            in_flight_requests: 1024 * 1024,
            knn: 1024 * 1024,
            script: 1024 * 1024,
        },
        0,
    );
    let results = execute_aggs(&tree, &segments, &sec, Some(&breaker)).expect("execute aggs");

    // Verify RAII released all breaker bytes.
    assert_eq!(breaker.estimated_bytes(BreakerKind::Request), 0);

    let res = unwrap_terms(&results, "by_cat");
    assert_eq!(res.doc_count_error_upper_bound, 0);

    let mut expected: Vec<(&str, u64)> = ground_truth.into_iter().collect();
    expected.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));

    assert_eq!(res.buckets.len(), 3);
    for (i, bucket) in res.buckets.iter().enumerate() {
        assert_eq!(
            bucket.key.as_filter_string().as_ref(),
            expected[i].0,
            "bucket[{i}] key mismatch"
        );
        assert_eq!(
            bucket.doc_count, expected[i].1,
            "bucket[{i}] count mismatch"
        );
        assert_eq!(bucket.doc_count_error_upper_bound, Some(0));
    }

    let expected_other: u64 = expected[3..].iter().map(|(_, c)| *c).sum();
    assert_eq!(res.sum_other_doc_count, expected_other);

    // Verify exact OpenSearch 3.10.1 JSON shape.
    let json = format_aggregations_json(&results).expect("serialize json");
    let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid json");
    let by_cat = &parsed["by_cat"];
    assert_eq!(by_cat["doc_count_error_upper_bound"], 0);
    assert_eq!(by_cat["sum_other_doc_count"], expected_other);
    assert_eq!(by_cat["buckets"].as_array().unwrap().len(), 3);
}

/// Synthetic sorted stream emitting `count` formatted lexicographical keys without materializing
/// all keys in memory at once.
struct SyntheticSortedStream {
    stream_id: usize,
    stride: usize,
    offset: usize,
    total_keys: usize,
    cur: usize,
}

impl SortedTermStream for SyntheticSortedStream {
    fn next_term(&mut self, out_term: &mut Vec<u8>) -> QuorixResult<Option<u64>> {
        if self.cur >= self.total_keys {
            return Ok(None);
        }
        let key_idx = self.cur;
        self.cur += self.stride;
        out_term.clear();
        use std::io::Write;
        let _ = write!(out_term, "key_{key_idx:07}");
        // Deterministic frequency peaking at the highest key indices.
        let count = if key_idx < 25 {
            10_000 - (key_idx as u64) * 100
        } else {
            ((key_idx + self.stream_id + self.offset) % 7 + 1) as u64
        };
        Ok(Some(count))
    }
}

#[test]
fn high_cardinality_100k_kway_merge_uses_under_50kb_heap() {
    const NUM_STREAMS: usize = 8;
    const TOTAL_KEYS: usize = 120_000;

    let mut streams: Vec<SyntheticSortedStream> = (0..NUM_STREAMS)
        .map(|s| SyntheticSortedStream {
            stream_id: s,
            stride: if s < 2 { 1 } else { 3 },
            offset: s,
            total_keys: TOTAL_KEYS,
            cur: if s < 2 { 0 } else { s % 3 },
        })
        .collect();

    let mut spec = TermsAggSpec::new("high_card");
    spec.size = 10;
    spec.shard_size = Some(20);

    let (res, stats) =
        streaming_kway_merge_streams(&mut streams, &spec, true).expect("streaming merge");

    assert_eq!(res.doc_count_error_upper_bound, 0);
    assert_eq!(res.buckets.len(), 10);
    assert_eq!(stats.total_unique_terms_merged, TOTAL_KEYS as u64);
    assert!(
        stats.merge_heap_peak_entries <= NUM_STREAMS,
        "merge heap exceeded num_segments: {}",
        stats.merge_heap_peak_entries
    );
    assert!(
        stats.winner_heap_peak_entries <= 20,
        "winner heap exceeded shard_size: {}",
        stats.winner_heap_peak_entries
    );
    assert!(
        stats.merge_heap_estimated_bytes < 50_000,
        "merge heap exceeded 50 KB budget: {} bytes",
        stats.merge_heap_estimated_bytes
    );

    // Top bucket must be key_0000000 appearing in streams 0, 1, and 3 (3 * 10_000 = 30_000)?
    // Check: cur = s % 3, so streams 0, 1, 2, 5 have key_0000000 (s=0,1 with stride 1; s=3 has 3%3=0, s=6 has 6%3=0 -> 4 streams!).
    assert_eq!(
        res.buckets[0].key.as_filter_string().as_ref(),
        "key_0000000"
    );
    assert_eq!(res.buckets[0].doc_count, 40_000);
}

#[test]
fn terms_ordering_count_key_and_sub_agg_metric() {
    let seg = build_keyword_segment(
        10,
        vec![
            Some("books"),
            Some("books"),
            Some("books"),
            Some("electronics"),
            Some("electronics"),
            Some("art"),
        ],
        vec![
            Some(10.0),
            Some(20.0),
            Some(30.0),
            Some(500.0),
            Some(700.0),
            Some(1000.0),
        ],
        vec![Some("us"); 6],
        vec![vec![]; 6],
        vec![Some(1); 6],
        vec![Some(true); 6],
        None,
    );
    let segments = vec![seg];
    let sec = SecurityContext::unrestricted();

    // _count asc
    let tree_asc = parse_aggs(r#"{"c":{"terms":{"field":"category","order":{"_count":"asc"}}}}"#)
        .expect("parse _count asc");
    let res_asc = execute_aggs(&tree_asc, &segments, &sec, None).unwrap();
    let keys_asc: Vec<_> = unwrap_terms(&res_asc, "c")
        .buckets
        .iter()
        .map(|b| b.key.as_filter_string().into_owned())
        .collect();
    assert_eq!(keys_asc, vec!["art", "electronics", "books"]);

    // _key desc
    let tree_key = parse_aggs(r#"{"c":{"terms":{"field":"category","order":{"_key":"desc"}}}}"#)
        .expect("parse _key desc");
    let res_key = execute_aggs(&tree_key, &segments, &sec, None).unwrap();
    let keys_desc: Vec<_> = unwrap_terms(&res_key, "c")
        .buckets
        .iter()
        .map(|b| b.key.as_filter_string().into_owned())
        .collect();
    assert_eq!(keys_desc, vec!["electronics", "books", "art"]);

    // Sub-agg metric ordering: avg_price desc -> art (1000), electronics (600), books (20)
    let tree_sub = parse_aggs(
        r#"{
            "c": {
                "terms": {
                    "field": "category",
                    "order": { "avg_price": "desc" }
                },
                "aggs": {
                    "avg_price": { "avg": { "field": "price" } }
                }
            }
        }"#,
    )
    .expect("parse sub-agg order");
    let res_sub = execute_aggs(&tree_sub, &segments, &sec, None).unwrap();
    let buckets = &unwrap_terms(&res_sub, "c").buckets;
    let keys_sub: Vec<_> = buckets
        .iter()
        .map(|b| b.key.as_filter_string().into_owned())
        .collect();
    assert_eq!(keys_sub, vec!["art", "electronics", "books"]);
    assert_eq!(
        unwrap_single_metric(&buckets[0].sub_aggs, "avg_price"),
        Some(1000.0)
    );
    assert_eq!(
        unwrap_single_metric(&buckets[1].sub_aggs, "avg_price"),
        Some(600.0)
    );
    assert_eq!(
        unwrap_single_metric(&buckets[2].sub_aggs, "avg_price"),
        Some(20.0)
    );
}

#[test]
fn terms_include_exclude_regex_and_arrays_and_missing() {
    let seg = build_keyword_segment(
        20,
        vec![
            Some("prod_phone"),
            Some("prod_laptop"),
            Some("prod_tablet"),
            Some("svc_install"),
            None,
            None,
        ],
        vec![Some(1.0); 6],
        vec![Some("eu"); 6],
        vec![vec![]; 6],
        vec![Some(10), Some(20), Some(10), None, Some(30), None],
        vec![Some(true); 6],
        None,
    );
    let segments = vec![seg];
    let sec = SecurityContext::unrestricted();

    // Regex include + regex exclude
    let tree = parse_aggs(
        r#"{
            "c": {
                "terms": {
                    "field": "category",
                    "include": "prod_.*",
                    "exclude": "prod_tablet"
                }
            }
        }"#,
    )
    .expect("parse include/exclude");
    let res = execute_aggs(&tree, &segments, &sec, None).unwrap();
    let keys: Vec<_> = unwrap_terms(&res, "c")
        .buckets
        .iter()
        .map(|b| b.key.as_filter_string().into_owned())
        .collect();
    assert_eq!(keys, vec!["prod_laptop", "prod_phone"]);

    // Array include + array exclude
    let tree_arr = parse_aggs(
        r#"{"c":{"terms":{"field":"category","include":["prod_phone","prod_tablet"],"exclude":["prod_tablet"]}}}"#,
    )
    .expect("parse array include/exclude");
    let res_arr = execute_aggs(&tree_arr, &segments, &sec, None).unwrap();
    let keys_arr: Vec<_> = unwrap_terms(&res_arr, "c")
        .buckets
        .iter()
        .map(|b| b.key.as_filter_string().into_owned())
        .collect();
    assert_eq!(keys_arr, vec!["prod_phone"]);

    // OpenSearch rejects mixing a regex with a value list, in both directions.
    for mixed in [
        r#"{"c":{"terms":{"field":"category","include":"prod_.*","exclude":["prod_tablet"]}}}"#,
        r#"{"c":{"terms":{"field":"category","include":["prod_phone"],"exclude":"prod_.*"}}}"#,
    ] {
        let err = parse_aggs(mixed).expect_err("mixed include/exclude forms");
        assert!(format!("{err:?}").contains("failed to parse field [exclude]"));
    }

    // Invalid regex rejected during parsing
    assert!(parse_aggs(r#"{"c":{"terms":{"field":"category","include":"[unclosed"}}}"#).is_err());

    // Missing bucket on keyword field
    let tree_miss = parse_aggs(
        r#"{
            "c": {
                "terms": {
                    "field": "category",
                    "missing": "N/A"
                }
            }
        }"#,
    )
    .expect("parse missing");
    let res_miss = execute_aggs(&tree_miss, &segments, &sec, None).unwrap();
    let buckets = &unwrap_terms(&res_miss, "c").buckets;
    assert_eq!(buckets[0].key.as_filter_string().as_ref(), "N/A");
    assert_eq!(buckets[0].doc_count, 2);
}

#[test]
fn min_doc_count_zero_enabled_unrestricted_and_disabled_under_dls() {
    let seg = build_keyword_segment(
        30,
        vec![
            Some("allowed_a"),
            Some("allowed_b"),
            Some("secret_term"),
            Some("secret_term"),
        ],
        vec![Some(1.0); 4],
        vec![Some("us"); 4],
        vec![vec![]; 4],
        vec![Some(1); 4],
        vec![Some(true); 4],
        Some(&[0, 1]), // Docs 2 & 3 ("secret_term") are forbidden under DLS!
    );
    let segments = vec![seg];

    let tree = parse_aggs(
        r#"{
            "c": {
                "terms": {
                    "field": "category",
                    "min_doc_count": 0,
                    "order": { "_key": "asc" }
                }
            }
        }"#,
    )
    .expect("parse min_doc_count 0");

    // Unrestricted: mask selects only doc 0 ("allowed_a"), so "allowed_b" and "secret_term" appear with doc_count = 0.
    let sec_open = SecurityContext::unrestricted();
    let res_open = execute_aggs_with_masks(&tree, &segments, &sec_open, None, |_s, _b, m| {
        m.set(0);
    })
    .unwrap();
    let open_buckets = &unwrap_terms(&res_open, "c").buckets;
    assert_eq!(open_buckets.len(), 3);
    assert_eq!(open_buckets[0].key.as_filter_string().as_ref(), "allowed_a");
    assert_eq!(open_buckets[0].doc_count, 1);
    assert_eq!(open_buckets[1].key.as_filter_string().as_ref(), "allowed_b");
    assert_eq!(open_buckets[1].doc_count, 0);
    assert_eq!(
        open_buckets[2].key.as_filter_string().as_ref(),
        "secret_term"
    );
    assert_eq!(open_buckets[2].doc_count, 0);

    // DLS active: min_doc_count: 0 MUST be disabled so "secret_term" never leaks!
    let sec_dls = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
        expr_hash: 42,
        raw_query_json: r#"{"term":{"allowed":true}}"#.to_owned(),
        has_user_substitution: false,
    });
    assert!(!sec_dls.can_use_min_doc_count_zero());

    let res_dls = execute_aggs(&tree, &segments, &sec_dls, None).unwrap();
    let dls_buckets = &unwrap_terms(&res_dls, "c").buckets;
    assert_eq!(dls_buckets.len(), 2);
    assert_eq!(dls_buckets[0].key.as_filter_string().as_ref(), "allowed_a");
    assert_eq!(dls_buckets[0].doc_count, 1);
    assert_eq!(dls_buckets[1].key.as_filter_string().as_ref(), "allowed_b");
    assert_eq!(dls_buckets[1].doc_count, 1);
}

#[test]
fn multi_valued_keyword_and_numeric_boolean_terms() {
    let seg = build_keyword_segment(
        40,
        vec![Some("a"), Some("b"), Some("c"), Some("d")],
        vec![Some(10.0), Some(20.0), Some(10.0), Some(30.0)],
        vec![Some("us"); 4],
        vec![
            vec!["rust", "search"],
            vec!["rust", "simd"],
            vec!["search", "vector"],
            vec!["rust"],
        ],
        vec![Some(100), Some(200), Some(100), None],
        vec![Some(true), Some(false), Some(true), Some(true)],
        None,
    );
    let segments = vec![seg];
    let sec = SecurityContext::unrestricted();

    let tree = parse_aggs(
        r#"{
            "by_tag": { "terms": { "field": "tags" } },
            "by_code": { "terms": { "field": "code", "missing": -1 } },
            "by_flag": { "terms": { "field": "active" } }
        }"#,
    )
    .expect("parse multi/numeric/bool terms");

    let res = execute_aggs(&tree, &segments, &sec, None).unwrap();

    let tag_buckets = &unwrap_terms(&res, "by_tag").buckets;
    assert_eq!(tag_buckets[0].key.as_filter_string().as_ref(), "rust");
    assert_eq!(tag_buckets[0].doc_count, 3);
    assert_eq!(tag_buckets[1].key.as_filter_string().as_ref(), "search");
    assert_eq!(tag_buckets[1].doc_count, 2);

    let code_buckets = &unwrap_terms(&res, "by_code").buckets;
    assert_eq!(code_buckets[0].key.as_filter_string().as_ref(), "100");
    assert_eq!(code_buckets[0].doc_count, 2);
    assert_eq!(code_buckets.len(), 3);

    let flag_buckets = &unwrap_terms(&res, "by_flag").buckets;
    assert_eq!(flag_buckets[0].key_as_string.as_deref(), Some("true"));
    assert_eq!(flag_buckets[0].doc_count, 3);
    assert_eq!(flag_buckets[1].key_as_string.as_deref(), Some("false"));
    assert_eq!(flag_buckets[1].doc_count, 1);
}

#[test]
fn breadth_first_vs_depth_first_equivalence_with_nested_terms_and_metrics() {
    let seg1 = build_keyword_segment(
        50,
        vec![Some("a"), Some("a"), Some("b"), Some("c")],
        vec![Some(10.0), Some(30.0), Some(100.0), Some(5.0)],
        vec![Some("us"), Some("eu"), Some("us"), Some("ap")],
        vec![vec![]; 4],
        vec![Some(1); 4],
        vec![Some(true); 4],
        None,
    );
    let seg2 = build_keyword_segment(
        51,
        vec![Some("a"), Some("b"), Some("b"), Some("a")],
        vec![Some(20.0), Some(200.0), Some(300.0), Some(40.0)],
        vec![Some("us"), Some("us"), Some("eu"), Some("us")],
        vec![vec![]; 4],
        vec![Some(2); 4],
        vec![Some(true); 4],
        None,
    );
    let segments = vec![seg1, seg2];
    let sec = SecurityContext::unrestricted();

    let make_query = |mode: &str| {
        format!(
            r#"{{
                "by_cat": {{
                    "terms": {{
                        "field": "category",
                        "size": 2,
                        "collect_mode": "{mode}"
                    }},
                    "aggs": {{
                        "avg_price": {{ "avg": {{ "field": "price" }} }},
                        "by_region": {{
                            "terms": {{ "field": "region" }},
                            "aggs": {{
                                "sum_price": {{ "sum": {{ "field": "price" }} }}
                            }}
                        }}
                    }}
                }}
            }}"#
        )
    };

    let tree_bf = parse_aggs(&make_query("breadth_first")).expect("parse breadth_first");
    let tree_df = parse_aggs(&make_query("depth_first")).expect("parse depth_first");
    let tree_auto = parse_aggs(&make_query("auto")).expect("parse auto");

    // Verify Auto selects breadth_first when nested terms sub-aggs exist.
    let by_cat_auto = tree_auto.get("by_cat").unwrap();
    if let quorix_agg::AggKind::Terms(ref spec) = by_cat_auto.kind {
        assert_eq!(spec.collect_mode, TermsCollectMode::Auto);
        assert!(should_use_breadth_first(spec, &by_cat_auto.sub_aggs));
    } else {
        panic!("expected Terms spec");
    }

    let res_bf = execute_aggs(&tree_bf, &segments, &sec, None).unwrap();
    let res_df = execute_aggs(&tree_df, &segments, &sec, None).unwrap();
    let res_auto = execute_aggs(&tree_auto, &segments, &sec, None).unwrap();

    assert_eq!(res_bf, res_df);
    assert_eq!(res_bf, res_auto);

    let buckets = &unwrap_terms(&res_bf, "by_cat").buckets;
    assert_eq!(buckets.len(), 2);
    assert_eq!(buckets[0].key.as_filter_string().as_ref(), "a");
    assert_eq!(buckets[0].doc_count, 4);
    assert_eq!(
        unwrap_single_metric(&buckets[0].sub_aggs, "avg_price"),
        Some(25.0)
    );

    let a_regions = unwrap_terms(&buckets[0].sub_aggs, "by_region");
    assert_eq!(a_regions.buckets[0].key.as_filter_string().as_ref(), "us");
    assert_eq!(a_regions.buckets[0].doc_count, 3);
    assert_eq!(
        unwrap_single_metric(&a_regions.buckets[0].sub_aggs, "sum_price"),
        Some(70.0)
    );
}

/// The documents of terms below `min_doc_count` are no part of `sum_other_doc_count`.
#[test]
fn sum_other_doc_count_skips_terms_below_min_doc_count() {
    let seg = build_keyword_segment(
        31,
        vec![
            Some("a"),
            Some("a"),
            Some("a"),
            Some("b"),
            Some("b"),
            Some("c"),
        ],
        vec![Some(1.0); 6],
        vec![Some("us"); 6],
        vec![vec![]; 6],
        vec![Some(1); 6],
        vec![Some(true); 6],
        None,
    );
    let segments = vec![seg];
    let sec = SecurityContext::unrestricted();
    let run = |body: &str| {
        let tree = parse_aggs(body).expect("parse");
        let results = execute_aggs(&tree, &segments, &sec, None).expect("execute");
        unwrap_terms(&results, "c").clone()
    };

    let by_count = run(r#"{"c":{"terms":{"field":"category","min_doc_count":2,"size":1}}}"#);
    assert_eq!(by_count.buckets.len(), 1);
    assert_eq!(by_count.sum_other_doc_count, 2);

    // Ordered by key, the top `size` terms are cut first and the rest is counted.
    let by_key = run(
        r#"{"c":{"terms":{"field":"category","min_doc_count":2,"size":1,"order":{"_key":"desc"}}}}"#,
    );
    assert!(by_key.buckets.is_empty());
    assert_eq!(by_key.sum_other_doc_count, 5);
}
