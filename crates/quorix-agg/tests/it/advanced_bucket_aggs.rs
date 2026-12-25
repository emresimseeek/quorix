//! Integration tests advanced bucket aggregations:
//! `multi_terms`, `rare_terms`, `significant_terms`, `significant_text`, and `adjacency_matrix`.

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_agg::{
    AdjacencyMatrixSpec, AggKind, AggResult, AggSpec, AggTree, BucketKey,
    MAX_ADJACENCY_MATRIX_FILTERS, MetricResult, SignificanceHeuristic, compute_significance_score,
    execute_aggs, execute_aggs_with_masks, execute_aggs_with_masks_async,
    execute_aggs_with_star_tree_stats, format_aggregations_json, parse_aggs,
};
use quorix_common::{
    BreakerLimits, CircuitBreakerRegistry, DlsFilter, FieldId, FixedBitset, FlsPolicy, QuorixError,
    SecurityContext, SegmentUlid,
};
use quorix_index::{
    DlsBitsetProvider, DocValuesSectionWriter, FieldBm25Stats, FieldInfoEntry, FieldInfosProto,
    NormsWriter, PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader, QsegWriter,
    SectionKind, SegmentReader, StoredFieldsWriter, TermDictSectionWriter, TermMeta,
};
use quorix_query::{Query, TermQuery, TermValue};
use serde_json::Value;

fn field_entry(
    field_id: u32,
    name: &str,
    field_type: &str,
    indexed: bool,
    multi_valued: bool,
) -> FieldInfoEntry {
    FieldInfoEntry {
        field_id,
        name: name.to_owned(),
        field_type: field_type.to_owned(),
        indexed,
        stored: true,
        doc_values: true,
        multi_valued,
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

struct TestDoc<'a> {
    region: Option<&'a str>,
    category: Option<&'a str>,
    tags: Vec<&'a str>,
    price: Option<f64>,
    source: &'a str,
}

fn build_segment(
    ulid_seed: u128,
    docs: &[TestDoc<'_>],
    dls: Option<Arc<dyn DlsBitsetProvider>>,
) -> Arc<dyn SegmentReader> {
    let doc_count = docs.len() as u32;
    let ulid = SegmentUlid::from_bytes(ulid_seed.to_le_bytes());
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("qseg writer");

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field_entry(1, "region", "keyword", true, false),
            field_entry(2, "category", "keyword", true, false),
            field_entry(3, "tags", "keyword", true, true),
            field_entry(4, "price", "double", false, false),
            field_entry(5, "body", "text", false, false),
        ],
    };
    qseg.add_field_infos(&field_infos).expect("field infos");

    // DocValues
    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    let regions: Vec<Option<&[u8]>> = docs.iter().map(|d| d.region.map(str::as_bytes)).collect();
    let categories: Vec<Option<&[u8]>> =
        docs.iter().map(|d| d.category.map(str::as_bytes)).collect();
    let prices: Vec<Option<f64>> = docs.iter().map(|d| d.price).collect();
    dv.add_sorted_keyword_column(FieldId::new(1), &regions)
        .expect("region dv");
    dv.add_sorted_keyword_column(FieldId::new(2), &categories)
        .expect("category dv");
    dv.add_f64_column(FieldId::new(4), &prices)
        .expect("price dv");
    let (dv_bytes, _) = dv.finish().expect("dv finish");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");

    // Postings + TermDict for region (1), category (2), tags (3) so Query DSL filters work.
    let mut pw = PostingsSectionWriter::new();
    let mut tw = TermDictSectionWriter::new();
    let mut nw = NormsWriter::new(doc_count).expect("norms writer");
    let mut field_stats = Vec::new();

    let specs: [(u32, Vec<Vec<&str>>); 3] = [
        (
            1,
            docs.iter()
                .map(|d| d.region.into_iter().collect::<Vec<_>>())
                .collect(),
        ),
        (
            2,
            docs.iter()
                .map(|d| d.category.into_iter().collect::<Vec<_>>())
                .collect(),
        ),
        (3, docs.iter().map(|d| d.tags.clone()).collect()),
    ];
    for (fid, doc_vals) in specs {
        let mut by_term: BTreeMap<&str, Vec<u32>> = BTreeMap::new();
        let mut norms = vec![1_u8; doc_count as usize];
        let mut dc = 0_u64;
        let mut ttf = 0_u64;
        for (doc_id, mut vals) in doc_vals.into_iter().enumerate() {
            vals.sort_unstable();
            vals.dedup();
            if !vals.is_empty() {
                dc += 1;
                norms[doc_id] = vals.len().min(255) as u8;
                ttf += vals.len() as u64;
            }
            for v in vals {
                by_term.entry(v).or_default().push(doc_id as u32);
            }
        }
        let mut entries = Vec::new();
        for (term, doc_ids) in &by_term {
            let inputs: Vec<PostingInput> = doc_ids
                .iter()
                .map(|&d| PostingInput::new(d, 1, norms[d as usize]))
                .collect();
            let meta = pw.write_term(&inputs, true).expect("write term");
            entries.push((term.as_bytes().to_vec(), TermMeta::from(&meta)));
        }
        tw.write_field(
            fid,
            u64::from(doc_count),
            entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .expect("write field term dict");
        nw.add_field(FieldId::new(fid), norms).expect("add norms");
        field_stats.push(FieldBm25Stats {
            field_id: fid,
            doc_count: dc,
            sum_total_term_freq: ttf,
            sum_doc_freq: by_term.values().map(|v| v.len() as u64).sum(),
        });
    }

    let (td_bytes, _) = tw.finish().expect("td finish");
    qseg.set_field_stats(field_stats);
    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("add td");
    qseg.add_section(SectionKind::Postings, pw.finish())
        .expect("add postings");
    nw.finish_into_qseg(&mut qseg).expect("add norms");

    // StoredFields (`_source`)
    let mut sf = StoredFieldsWriter::with_defaults();
    for doc in docs {
        sf.append_raw_utf8(doc.source.as_bytes())
            .expect("append source");
    }
    let sf_bytes = sf.finish().expect("sf finish");
    qseg.add_section(SectionKind::StoredFields, sf_bytes)
        .expect("add stored fields");

    let (raw, _) = qseg.into_bytes().expect("qseg finish");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, dls).expect("from_qseg"))
}

fn sample_docs() -> Vec<TestDoc<'static>> {
    vec![
        TestDoc {
            region: Some("us"),
            category: Some("books"),
            tags: vec!["rust", "systems"],
            price: Some(40.0),
            source: r#"{"region":"us","category":"books","body":"rust memory safety ownership systems"}"#,
        },
        TestDoc {
            region: Some("us"),
            category: Some("books"),
            tags: vec!["rust", "async"],
            price: Some(50.0),
            source: r#"{"region":"us","category":"books","body":"rust async runtime tokio futures"}"#,
        },
        TestDoc {
            region: Some("us"),
            category: Some("books"),
            tags: vec!["rust"],
            price: Some(60.0),
            source: r#"{"region":"us","category":"books","body":"rust memory safety ownership systems"}"#,
        },
        TestDoc {
            region: Some("us"),
            category: Some("electronics"),
            tags: vec!["wireless", "audio"],
            price: Some(200.0),
            source: r#"{"region":"us","category":"electronics","body":"wireless noise cancelling headphones audio"}"#,
        },
        TestDoc {
            region: Some("eu"),
            category: Some("books"),
            tags: vec!["history", "rare_a"],
            price: Some(25.0),
            source: r#"{"region":"eu","category":"books","body":"european ancient history archives"}"#,
        },
        TestDoc {
            region: Some("eu"),
            category: Some("clothing"),
            tags: vec!["winter"],
            price: Some(120.0),
            source: r#"{"region":"eu","category":"clothing","body":"wool winter coat jacket warm"}"#,
        },
        TestDoc {
            region: Some("eu"),
            category: None,
            tags: vec!["rare_b"],
            price: Some(10.0),
            source: r#"{"region":"eu","body":"mystery clearance item"}"#,
        },
    ]
}

#[test]
fn multi_terms_composite_keys_missing_and_sub_aggs() {
    let seg = build_segment(1, &sample_docs(), None);
    let sec = SecurityContext::unrestricted();
    let tree = parse_aggs(
        r#"{
            "by_region_cat": {
                "multi_terms": {
                    "terms": [
                        { "field": "region" },
                        { "field": "category", "missing": "uncategorized" }
                    ],
                    "size": 10,
                    "min_doc_count": 1,
                    "show_term_doc_count_error": true,
                    "order": [{ "_count": "desc" }, { "_key": "asc" }]
                },
                "aggs": {
                    "avg_price": { "avg": { "field": "price" } }
                }
            }
        }"#,
    )
    .expect("parse multi_terms");

    let results = execute_aggs(&tree, &[seg], &sec, None).expect("exec multi_terms");
    let AggResult::MultiTerms(res) = &results["by_region_cat"] else {
        panic!("expected MultiTerms result");
    };

    assert_eq!(res.doc_count_error_upper_bound, 0);
    assert_eq!(res.sum_other_doc_count, 0);
    assert_eq!(res.buckets.len(), 5);

    let first = &res.buckets[0];
    assert_eq!(
        first.key,
        vec![
            BucketKey::String("us".to_owned()),
            BucketKey::String("books".to_owned())
        ]
    );
    assert_eq!(first.key_as_string, "us|books");
    assert_eq!(first.doc_count, 3);
    assert_eq!(first.doc_count_error_upper_bound, Some(0));
    let Some(AggResult::Metric(MetricResult::Single { value, .. })) =
        first.sub_aggs.get("avg_price")
    else {
        panic!("expected avg_price sub-agg");
    };
    assert!((value.unwrap() - 50.0).abs() < 1e-9);

    let uncat = res
        .buckets
        .iter()
        .find(|b| b.key_as_string == "eu|uncategorized")
        .expect("missing bucket");
    assert_eq!(uncat.doc_count, 1);

    // Ensure JSON serializes cleanly with key array + key_as_string + flattened sub-aggs.
    let json_str = format_aggregations_json(&results).expect("json");
    let val: Value = serde_json::from_str(&json_str).expect("parse json");
    assert_eq!(
        val["by_region_cat"]["buckets"][0]["key_as_string"],
        "us|books"
    );
    assert_eq!(
        val["by_region_cat"]["buckets"][0]["avg_price"]["value"],
        50.0
    );
}

#[test]
fn rare_terms_bounds_validation_sorting_and_circuit_breaker() {
    // Reject max_doc_count == 0 and > 100 matching OpenSearch limits.
    let err_zero = parse_aggs(r#"{"r":{"rare_terms":{"field":"category","max_doc_count":0}}}"#)
        .expect_err("max_doc_count=0 must fail");
    assert!(
        err_zero
            .to_string()
            .contains("[rare_terms] failed to parse field [max_doc_count]"),
        "{err_zero}"
    );

    let err_over = parse_aggs(r#"{"r":{"rare_terms":{"field":"category","max_doc_count":101}}}"#)
        .expect_err("max_doc_count=101 must fail");
    assert!(
        err_over
            .to_string()
            .contains("[rare_terms] failed to parse field [max_doc_count]"),
        "{err_over}"
    );

    let seg = build_segment(2, &sample_docs(), None);
    let sec = SecurityContext::unrestricted();
    let tree = parse_aggs(
        r#"{
            "rare_cats": {
                "rare_terms": {
                    "field": "category",
                    "max_doc_count": 2,
                    "missing": "none"
                },
                "aggs": {
                    "sum_price": { "sum": { "field": "price" } }
                }
            }
        }"#,
    )
    .expect("parse rare_terms");

    let results = execute_aggs(&tree, &[Arc::clone(&seg)], &sec, None).expect("exec rare_terms");
    let AggResult::RareTerms(res) = &results["rare_cats"] else {
        panic!("expected RareTerms result");
    };

    // books has 4 docs (excluded because > 2). clothing=1, electronics=1, none=1.
    assert_eq!(res.buckets.len(), 3);
    let keys: Vec<_> = res
        .buckets
        .iter()
        .map(|b| (b.key.as_filter_string().into_owned(), b.doc_count))
        .collect();
    assert_eq!(
        keys,
        vec![
            ("clothing".to_owned(), 1),
            ("electronics".to_owned(), 1),
            ("none".to_owned(), 1),
        ]
    );
    let Some(AggResult::Metric(MetricResult::Single { value, .. })) =
        res.buckets[1].sub_aggs.get("sum_price")
    else {
        panic!("expected sum_price sub-agg");
    };
    assert!((value.unwrap() - 200.0).abs() < 1e-9);

    // CircuitBreakerRegistry HTTP 429 enforcement.
    let breaker = CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent: 256,
            request: 32,
            in_flight_requests: 256,
            fielddata: 256,
            knn: 256,
            script: 256,
        },
        0,
    );
    let err = execute_aggs(&tree, &[seg], &sec, Some(&breaker))
        .expect_err("tiny request breaker must reject dynamic map allocations");
    assert!(
        matches!(err, QuorixError::CircuitBreaking { .. }),
        "expected CircuitBreaking (429), got {err:?}"
    );
}

#[test]
fn significant_terms_all_five_heuristics_and_background_filter() {
    // Verify pure heuristic formulas across all 5 modes.
    for h in [
        SignificanceHeuristic::Jlh,
        SignificanceHeuristic::mutual_information(),
        SignificanceHeuristic::chi_square(),
        SignificanceHeuristic::gnd(),
        SignificanceHeuristic::Percentage,
    ] {
        let score = compute_significance_score(&h, 3, 4, 4, 100).unwrap();
        assert!(
            score > 0.0 && score.is_finite(),
            "heuristic {h:?} => {score}"
        );
        assert!(compute_significance_score(&h, 0, 4, 4, 100).unwrap() <= 0.0);
    }

    let seg = build_segment(3, &sample_docs(), None);
    let sec = SecurityContext::unrestricted();

    for h_name in [
        "jlh",
        "mutual_information",
        "chi_square",
        "gnd",
        "percentage",
    ] {
        let json = format!(
            r#"{{
                "sig": {{
                    "significant_terms": {{
                        "field": "category",
                        "min_doc_count": 1,
                        "size": 5,
                        "{h_name}": {{}},
                        "background_filter": {{
                            "term": {{ "region": "us" }}
                        }}
                    }},
                    "aggs": {{
                        "avg_price": {{ "avg": {{ "field": "price" }} }}
                    }}
                }}
            }}"#
        );
        let tree = parse_aggs(&json).expect("parse significant_terms");
        // Foreground = only docs 0,1,2 (region=us, category=books)
        let results = execute_aggs_with_masks(
            &tree,
            &[Arc::clone(&seg)],
            &sec,
            None,
            |_seg, base, mask| {
                if base == 0 {
                    mask.set(0);
                    mask.set(1);
                    mask.set(2);
                }
            },
        )
        .expect("exec significant_terms");

        let AggResult::SignificantTerms(res) = &results["sig"] else {
            panic!("expected SignificantTerms result");
        };
        assert_eq!(res.doc_count, Some(3));
        assert_eq!(res.bg_count, Some(4)); // 4 US docs in background_filter
        assert_eq!(res.buckets.len(), 1);
        assert_eq!(res.buckets[0].key, BucketKey::String("books".to_owned()));
        assert_eq!(res.buckets[0].doc_count, 3);
        assert_eq!(res.buckets[0].bg_count, 3);
        assert!(
            res.buckets[0].score > 0.0,
            "heuristic {h_name} must score > 0"
        );
        assert!(res.buckets[0].sub_aggs.contains_key("avg_price"));
    }
}

#[test]
fn significance_heuristic_scores_follow_the_reference_formulas() {
    // subset 3 of 4 documents, superset 4 of 100: JLH = (0.75 - 0.04) * (0.75 / 0.04).
    let jlh = compute_significance_score(&SignificanceHeuristic::Jlh, 3, 4, 4, 100).expect("jlh");
    assert!((jlh - (0.75 - 0.04) * (0.75 / 0.04)).abs() < 1e-9, "{jlh}");
    // Percentage is the share of the superset that is in the subset.
    let pct = compute_significance_score(&SignificanceHeuristic::Percentage, 3, 4, 4, 100)
        .expect("percentage");
    assert!((pct - 0.75).abs() < 1e-9, "{pct}");
    // A subset that is larger than its superset is rejected unless the background is no superset.
    let strict = SignificanceHeuristic::mutual_information();
    let err = compute_significance_score(&strict, 5, 10, 3, 100).expect_err("not a superset");
    assert!(
        err.to_string().contains("subsetFreq > supersetFreq"),
        "{err}"
    );
    let loose = SignificanceHeuristic::MutualInformation {
        include_negatives: false,
        background_is_superset: false,
    };
    assert!(compute_significance_score(&loose, 5, 10, 3, 100).is_ok());
}

#[test]
fn aggregation_parameters_are_checked_like_opensearch() {
    let err = parse_aggs(r#"{"a":{"terms":{"field":"f","sise":3}}}"#).expect_err("typo");
    assert!(
        err.to_string()
            .contains("[terms] unknown field [sise] did you mean [size]?"),
        "{err}"
    );
    let err = parse_aggs(r#"{"a":{"nope":{"field":"f"}}}"#).expect_err("unknown type");
    assert!(
        err.to_string().contains("Unknown aggregation type [nope]"),
        "{err}"
    );
    let err =
        parse_aggs(r#"{"a":{"terms":{"field":"f"},"max":{"field":"f"}}}"#).expect_err("two types");
    assert!(
        err.to_string()
            .contains("Found two aggregation type definitions in [a]"),
        "{err}"
    );
    let tree = parse_aggs(
        r#"{"a":{"significant_terms":{"field":"f","mutual_information":{"include_negatives":true,"background_is_superset":false}}}}"#,
    )
    .expect("heuristic parameters");
    assert!(tree.get("a").is_some());
    let tree = parse_aggs(
        r#"{"a":{"adjacency_matrix":{"filters":{"x":{"match_all":{}}},"show_only_intersecting":true}}}"#,
    )
    .expect("show_only_intersecting");
    assert!(tree.get("a").is_some());
}

#[test]
fn aggregation_structure_and_value_errors_follow_opensearch() {
    let reason = |json: &str| parse_aggs(json).expect_err(json).to_string();
    assert!(
        reason(r#"{"a>b":{"terms":{"field":"f"}}}"#)
            .contains("Invalid aggregation name [a>b]. Aggregation names can contain any character except '[', ']', and '>'")
    );
    assert!(reason(r#"{"a":5}"#).contains(
        "Aggregation definition for [a starts with a [VALUE_NUMBER], expected a [START_OBJECT]."
    ));
    assert!(
        reason(r#"{"a":{"terms":{"field":"f"},"aggs":{},"aggregations":{}}}"#)
            .contains("Found two sub aggregation definitions under [a]")
    );
    assert!(
        reason(r#"{"a":{"filters":{"other_bucket":true}}}"#).contains("[filters] cannot be empty.")
    );
    assert!(
        reason(r#"{"a":{"significant_terms":{"field":"f","percentage":{"x":1}}}}"#)
            .contains("expected an empty object")
    );
    assert!(
        reason(r#"{"a":{"rare_terms":{"field":"f","max_doc_count":0}}}"#)
            .contains("[rare_terms] failed to parse field [max_doc_count]")
    );
    assert!(parse_aggs(r#"{"a":{"terms":{"field":"f","execution_hint":"map"}}}"#).is_ok());
    assert!(
        reason(r#"{"a":{"terms":{"field":"f","execution_hint":"x"}}}"#)
            .contains("Unknown `execution_hint`: [x], expected any of [map, global_ordinals]")
    );
    assert!(
        parse_aggs(r#"{"a":{"top_hits":{"sort":{"price":"desc"},"fields":[{"field":"p"}]}}}"#)
            .is_ok()
    );
    assert!(
        reason(r#"{"a":{"top_hits":{"highlight":[]}}}"#)
            .contains("Unknown key for a START_ARRAY in [highlight].")
    );
}

#[test]
fn significant_text_reanalysis_duplicate_filter_and_async() {
    // Docs 0 and 2 have the same text of six tokens, the shortest run that counts as a duplicate.
    let mut docs = sample_docs();
    for doc in [0, 2] {
        docs[doc].source = r#"{"region":"us","category":"books","body":"rust memory safety ownership systems language"}"#;
    }
    let seg = build_segment(4, &docs, None);
    let sec = SecurityContext::unrestricted();

    // With filter_duplicate_text: true, "memory" has fg doc_count == 1 (deduped).
    // With filter_duplicate_text: false, "memory" has fg doc_count == 2.
    let tree_dedup = parse_aggs(
        r#"{
            "sig_txt": {
                "significant_text": {
                    "field": "body",
                    "source_fields": ["body"],
                    "filter_duplicate_text": true,
                    "min_doc_count": 1,
                    "size": 10,
                    "jlh": {}
                },
                "aggs": {
                    "avg_price": { "avg": { "field": "price" } }
                }
            }
        }"#,
    )
    .expect("parse sig_txt dedup");

    let tree_no_dedup = parse_aggs(
        r#"{
            "sig_txt": {
                "significant_text": {
                    "field": "body",
                    "source_fields": ["body"],
                    "filter_duplicate_text": false,
                    "min_doc_count": 1,
                    "size": 10,
                    "chi_square": {}
                }
            }
        }"#,
    )
    .expect("parse sig_txt no dedup");

    let res_dedup = execute_aggs_with_masks(
        &tree_dedup,
        &[Arc::clone(&seg)],
        &sec,
        None,
        |_s, base, mask| {
            if base == 0 {
                mask.set(0);
                mask.set(1);
                mask.set(2);
            }
        },
    )
    .expect("exec sig_txt dedup");

    let AggResult::SignificantText(st_dedup) = &res_dedup["sig_txt"] else {
        panic!("expected SignificantText");
    };
    assert_eq!(st_dedup.doc_count, Some(3));
    assert_eq!(st_dedup.bg_count, Some(7));
    let mem_dedup = st_dedup
        .buckets
        .iter()
        .find(|b| b.key == BucketKey::String("memory".to_owned()))
        .expect("memory token");
    assert_eq!(mem_dedup.doc_count, 1);
    assert!(mem_dedup.sub_aggs.contains_key("avg_price"));

    // Verify the async execution path with the same foreground subset. A match-all foreground equals
    // the background, so no term would be over-represented and every bucket would be dropped.
    let res_no_dedup = futures_executor_block_on(execute_aggs_with_masks_async(
        &tree_no_dedup,
        &[seg],
        &sec,
        None,
        |_s, base, mask| {
            if base == 0 {
                mask.set(0);
                mask.set(1);
                mask.set(2);
            }
        },
    ))
    .expect("exec sig_txt async");
    let AggResult::SignificantText(st_no_dedup) = &res_no_dedup["sig_txt"] else {
        panic!("expected SignificantText");
    };
    let mem_no_dedup = st_no_dedup
        .buckets
        .iter()
        .find(|b| b.key == BucketKey::String("memory".to_owned()))
        .expect("memory token");
    assert_eq!(mem_no_dedup.doc_count, 2);
}

#[test]
fn adjacency_matrix_intersections_separator_and_limit() {
    let seg = build_segment(5, &sample_docs(), None);
    let sec = SecurityContext::unrestricted();

    // Reject more filters than the hard ceiling.
    let mut too_many = BTreeMap::new();
    for i in 0..=MAX_ADJACENCY_MATRIX_FILTERS {
        too_many.insert(
            format!("f_{i}"),
            Query::Term(TermQuery {
                doc_freq: None,
                field: "tags".to_owned(),
                value: TermValue::String("rust".to_owned()),
                boost: 1.0,
            }),
        );
    }
    let mut over_tree = AggTree::new();
    over_tree.insert(
        "adj",
        AggSpec::new(AggKind::AdjacencyMatrix(AdjacencyMatrixSpec::new(too_many))),
    );
    let err = execute_aggs(&over_tree, &[Arc::clone(&seg)], &sec, None)
        .expect_err("more filters than the ceiling must be rejected");
    assert!(matches!(err, QuorixError::IllegalArgument { .. }));

    // Valid adjacency_matrix with custom separator and sub-agg.
    let tree = parse_aggs(
        r#"{
            "interactions": {
                "adjacency_matrix": {
                    "separator": ":",
                    "filters": {
                        "rust": { "term": { "tags": "rust" } },
                        "systems": { "term": { "tags": "systems" } },
                        "async": { "term": { "tags": "async" } }
                    }
                },
                "aggs": {
                    "avg_price": { "avg": { "field": "price" } }
                }
            }
        }"#,
    )
    .expect("parse adjacency_matrix");

    let results = execute_aggs(&tree, &[seg], &sec, None).expect("exec adjacency_matrix");
    let AggResult::AdjacencyMatrix(res) = &results["interactions"] else {
        panic!("expected AdjacencyMatrix");
    };

    let got: Vec<(String, u64)> = res
        .buckets
        .iter()
        .map(|b| (b.key.as_filter_string().into_owned(), b.doc_count))
        .collect();
    assert_eq!(
        got,
        vec![
            ("async".to_owned(), 1),
            ("async:rust".to_owned(), 1),
            ("rust".to_owned(), 3),
            ("rust:systems".to_owned(), 1),
            ("systems".to_owned(), 1),
        ]
    );
    let rust_b = res
        .buckets
        .iter()
        .find(|b| b.key == BucketKey::String("rust".to_owned()))
        .unwrap();
    let Some(AggResult::Metric(MetricResult::Single { value, .. })) =
        rust_b.sub_aggs.get("avg_price")
    else {
        panic!("expected avg_price");
    };
    assert!((value.unwrap() - 50.0).abs() < 1e-9);
}

#[test]
fn dls_fls_fail_closed_and_star_tree_ineligibility() {
    // Allow ONLY docs 4 and 5 (eu/books, eu/clothing) via DLS.
    let mut allowed = FixedBitset::new_empty(7);
    allowed.set(4);
    allowed.set(5);
    let dls = Arc::new(StaticDlsProvider {
        allowed: Arc::new(allowed),
    });
    let seg = build_segment(6, &sample_docs(), Some(dls));

    let sec = SecurityContext::unrestricted()
        .with_dls(DlsFilter::Predicate {
            expr_hash: 1,
            raw_query_json: r#"{"term":{"region":"eu"}}"#.to_owned(),
            has_user_substitution: false,
        })
        .with_fls(FlsPolicy::Exclude(vec![
            "body".to_owned(),
            "price".to_owned(),
        ]));

    // 1. multi_terms must never see US docs.
    let mt_tree =
        parse_aggs(r#"{"m":{"multi_terms":{"terms":[{"field":"region"},{"field":"category"}]}}}"#)
            .unwrap();
    let (mt_res, st_stats) =
        execute_aggs_with_star_tree_stats(&mt_tree, &[Arc::clone(&seg)], &sec, None).unwrap();
    assert_eq!(st_stats.star_tree_segments_used, 0);
    let AggResult::MultiTerms(mt) = &mt_res["m"] else {
        panic!("expected MultiTerms");
    };
    assert_eq!(mt.buckets.len(), 2);
    assert!(
        mt.buckets
            .iter()
            .all(|b| b.key_as_string.starts_with("eu|"))
    );

    // 2. significant_text must fail closed with Forbidden when FLS denies raw _source fetch.
    let sig_txt_tree = parse_aggs(
        r#"{"s":{"significant_text":{"field":"body","source_fields":["body"],"min_doc_count":1}}}"#,
    )
    .unwrap();
    let sig_err = execute_aggs(&sig_txt_tree, &[Arc::clone(&seg)], &sec, None)
        .expect_err("FLS-restricted raw _source fetch must fail closed");
    assert!(
        matches!(sig_err, QuorixError::Forbidden { .. }),
        "expected Forbidden, got {sig_err:?}"
    );

    // 3. adjacency_matrix must never see DLS-denied docs.
    let adj_tree = parse_aggs(
        r#"{"a":{"adjacency_matrix":{"filters":{"rust":{"term":{"tags":"rust"}},"winter":{"term":{"tags":"winter"}}}}}}"#,
    )
    .unwrap();
    let adj_res = execute_aggs(&adj_tree, &[seg], &sec, None).unwrap();
    let AggResult::AdjacencyMatrix(am) = &adj_res["a"] else {
        panic!("expected AdjacencyMatrix");
    };
    assert_eq!(am.buckets.len(), 1);
    assert_eq!(am.buckets[0].key, BucketKey::String("winter".to_owned()));
}

#[test]
fn significant_text_of_several_nodes_is_that_of_one_node() {
    let segments = [1, 2, 3].map(|seed| build_segment(seed, &sample_docs(), None));
    crate::partial_aggs::assert_same_results_for(
        r#"{ "rust": { "filter": { "term": { "tags": "rust" } }, "aggs": { "words": {
            "significant_text": { "field": "body", "source_fields": ["body"], "min_doc_count": 1 },
            "aggs": { "avg": { "avg": { "field": "price" } } } } } } }"#,
        &segments,
        &SecurityContext::unrestricted(),
    );
}

/// What a node sends to another one follows the rules for documents and fields.
#[test]
fn a_partial_result_holds_nothing_that_the_reader_may_not_see() {
    let segments = [1, 2].map(|seed| {
        let mut allowed = FixedBitset::new_empty(7);
        allowed.set(4);
        allowed.set(5);
        let dls = StaticDlsProvider {
            allowed: Arc::new(allowed),
        };
        build_segment(seed, &sample_docs(), Some(Arc::new(dls)))
    });
    let sec = SecurityContext::unrestricted()
        .with_dls(DlsFilter::Predicate {
            expr_hash: 1,
            raw_query_json: r#"{"term":{"region":"eu"}}"#.to_owned(),
            has_user_substitution: false,
        })
        .with_fls(FlsPolicy::Exclude(vec!["tags".to_owned()]));
    let json = r#"{
        "names": { "terms": { "field": "category", "min_doc_count": 0 } },
        "pairs": { "multi_terms": { "terms": [ { "field": "region" }, { "field": "category" } ] } },
        "rare": { "rare_terms": { "field": "category", "max_doc_count": 5 } },
        "hidden": { "terms": { "field": "tags" } },
        "stats": { "stats": { "field": "price" } } }"#;
    crate::partial_aggs::assert_same_results_for(json, &segments, &sec);
    let tree = parse_aggs(json).expect("parse");
    let bytes = crate::partial_aggs::part_for(&tree, &segments, &[0, 1], &sec).to_bytes();
    let holds = |text: &str| bytes.windows(text.len()).any(|at| at == text.as_bytes());
    assert!(holds("clothing"));
    for hidden in ["electronics", "us", "rust", "history", "winter"] {
        assert!(!holds(hidden), "{hidden}");
    }
}

/// Minimal single-threaded poll helper avoiding any extra dev-dependency.
fn futures_executor_block_on<F: core::future::Future>(fut: F) -> F::Output {
    use core::pin::pin;
    use core::task::{Context, Poll, Waker};
    let mut fut = pin!(fut);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("unexpected Poll::Pending on in-memory QsegReader"),
    }
}
