//! End-to-end adversarial 7-channel FGAC regression suite on a real multi-tenant `.qseg`
//! segment.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::ops::Bound;
use std::sync::Arc;

use quorix_agg::{AggResult, MetricResult, execute_aggs_with_star_tree_stats, parse_aggs};
use quorix_common::{
    CancellationToken, DlsFilter, FieldId, FieldMaskingRule, FixedBitset, FlsPolicy,
    MaskingAlgorithm, PoolConfig, Principal, SecurityContext, SegmentUlid, Tenant,
    ThreadPoolRegistry, ThreadPoolRegistryConfig,
};
use quorix_index::{
    BkdFieldBuilder, BkdKeyKind, BkdRangeQuery, BkdSectionWriter, DEFAULT_STAR_TREE_NAME,
    DlsBitsetProvider, DocValuesSectionWriter, FieldBm25Stats, FieldInfoEntry, FieldInfosProto,
    NormsWriter, PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader, QsegWriter,
    SectionKind, SegmentReader, StarTreeBuilder, StarTreeConfig, StarTreeDimValueRef,
    StarTreeDimensionSpec, StarTreeMetricSpec, StoredFieldsWriter, TermDictSectionWriter, TermMeta,
    VectorSectionWriter, int_to_byte4,
};
use quorix_painless::ScriptContext;
use quorix_query::{
    AnalyzerRegistry, BoolQuery, CompiledSearchScript, HighlightContext, HighlightRequest,
    MatchAllQuery, PreparedShardPlan, Query, QueryExecOptions, ScriptSpec, SegmentDocValuesBridge,
    TermQuery, TermValue, highlight_field,
};
use quorix_search::{
    CompletionEntry, CompletionIndex, CompletionSuggestSpec, LocalSearchCoordinator, SearchRequest,
    explain_document, explain_hit,
};
use quorix_vector::{DistanceMetric, FastScanFlatStore, FilteredSearchParams, RaBitQBits};

struct StaticDls(Arc<FixedBitset>);

impl DlsBitsetProvider for StaticDls {
    fn dls_bitset(
        &self,
        _seg_ulid: SegmentUlid,
        _sec: &SecurityContext,
    ) -> Option<Arc<FixedBitset>> {
        Some(Arc::clone(&self.0))
    }
}

fn build_multitenant_segment() -> (Arc<dyn SegmentReader>, Vec<u8>) {
    let ulid = SegmentUlid::from_bytes([0xA7; 16]);
    let mut qseg = QsegWriter::new(ulid, 2).expect("QsegWriter::new");

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "tenant".to_owned(),
                field_type: "keyword".to_owned(),
                indexed: true,
                doc_values: true,
                norms: true,
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 2,
                name: "secret".to_owned(),
                field_type: "keyword".to_owned(),
                indexed: true,
                doc_values: true,
                norms: true,
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 3,
                name: "amount".to_owned(),
                field_type: "long".to_owned(),
                doc_values: true,
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 4,
                name: "category".to_owned(),
                field_type: "keyword".to_owned(),
                indexed: true,
                doc_values: true,
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 5,
                name: "email".to_owned(),
                field_type: "keyword".to_owned(),
                indexed: true,
                doc_values: true,
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 6,
                name: "embedding".to_owned(),
                field_type: "knn_vector".to_owned(),
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 7,
                name: "secret_embedding".to_owned(),
                field_type: "knn_vector".to_owned(),
                ..Default::default()
            },
        ],
    };
    qseg.add_field_infos(&field_infos).expect("add_field_infos");
    qseg.set_field_stats(vec![
        FieldBm25Stats {
            field_id: 1,
            doc_count: 2,
            sum_total_term_freq: 2,
            sum_doc_freq: 2,
        },
        FieldBm25Stats {
            field_id: 2,
            doc_count: 2,
            sum_total_term_freq: 2,
            sum_doc_freq: 2,
        },
        FieldBm25Stats {
            field_id: 4,
            doc_count: 2,
            sum_total_term_freq: 4,
            sum_doc_freq: 4,
        },
    ]);

    // Postings & TermDict
    let mut pw = PostingsSectionWriter::new();
    let mut td = TermDictSectionWriter::new();
    let mut field_terms: BTreeMap<u32, BTreeMap<&str, Vec<PostingInput>>> = BTreeMap::new();
    field_terms.entry(1).or_default().insert(
        "public",
        vec![PostingInput {
            doc_id: 0,
            freq: 1,
            norm: 1,
        }],
    );
    field_terms.entry(1).or_default().insert(
        "top_secret",
        vec![PostingInput {
            doc_id: 1,
            freq: 1,
            norm: 1,
        }],
    );
    field_terms.entry(2).or_default().insert(
        "pub-ok",
        vec![PostingInput {
            doc_id: 0,
            freq: 1,
            norm: 1,
        }],
    );
    field_terms.entry(2).or_default().insert(
        "nuclear-launch-code-999",
        vec![PostingInput {
            doc_id: 1,
            freq: 1,
            norm: 1,
        }],
    );
    field_terms.entry(4).or_default().insert(
        "open",
        vec![PostingInput {
            doc_id: 0,
            freq: 1,
            norm: 1,
        }],
    );
    field_terms.entry(4).or_default().insert(
        "classified_only",
        vec![PostingInput {
            doc_id: 1,
            freq: 1,
            norm: 1,
        }],
    );
    field_terms.entry(4).or_default().insert(
        "shared",
        vec![
            PostingInput {
                doc_id: 0,
                freq: 1,
                norm: 1,
            },
            PostingInput {
                doc_id: 1,
                freq: 1,
                norm: 1,
            },
        ],
    );

    for (fid, terms) in field_terms {
        let mut entries = Vec::new();
        for (term, list) in terms {
            let pmeta = pw.write_term(&list, true).expect("write_term");
            entries.push((term.as_bytes().to_vec(), TermMeta::from(&pmeta)));
        }
        td.write_field(fid, 2, entries.iter().map(|(k, v)| (k.as_slice(), *v)))
            .expect("write_field");
    }
    qseg.add_section(SectionKind::Postings, pw.finish())
        .expect("add postings");
    let (td_bytes, _) = td.finish().expect("term_dict");
    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("add term_dict");

    // Norms
    let mut nw = NormsWriter::new(2).expect("NormsWriter::new");
    let norms = vec![int_to_byte4(1), int_to_byte4(1)];
    nw.add_field(FieldId::new(1), norms.clone())
        .expect("norms 1");
    nw.add_field(FieldId::new(2), norms).expect("norms 2");
    nw.finish_into_qseg(&mut qseg).expect("write norms");

    // Stored `_source`
    let src_public = br#"{"tenant":"public","secret":"pub-ok","amount":10,"category":"open","email":"pub@example.com"}"#;
    let src_secret = br#"{"tenant":"top_secret","secret":"nuclear-launch-code-999","amount":999999,"category":"classified_only","email":"sec@example.com"}"#.to_vec();
    let mut sf = StoredFieldsWriter::with_defaults();
    sf.append_raw_utf8(src_public).expect("stored doc0");
    sf.append_raw_utf8(&src_secret).expect("stored doc1");
    sf.finish_into_qseg(&mut qseg).expect("write stored fields");

    // DocValues
    let mut dv = DocValuesSectionWriter::new(2).expect("dv writer");
    dv.add_sorted_keyword_column(
        FieldId::new(1),
        &[Some(b"public".as_slice()), Some(b"top_secret".as_slice())],
    )
    .expect("dv tenant");
    dv.add_sorted_keyword_column(
        FieldId::new(2),
        &[
            Some(b"pub-ok".as_slice()),
            Some(b"nuclear-launch-code-999".as_slice()),
        ],
    )
    .expect("dv secret");
    dv.add_i64_column(FieldId::new(3), &[Some(10), Some(999_999)])
        .expect("dv amount");
    dv.add_sorted_keyword_column(
        FieldId::new(4),
        &[
            Some(b"open".as_slice()),
            Some(b"classified_only".as_slice()),
        ],
    )
    .expect("dv category");
    dv.add_sorted_keyword_column(
        FieldId::new(5),
        &[
            Some(b"pub@example.com".as_slice()),
            Some(b"sec@example.com".as_slice()),
        ],
    )
    .expect("dv email");
    dv.write_to_qseg(&mut qseg).expect("write dv");

    // BKD 1D on amount (field 3)
    let mut bkd_builder = BkdFieldBuilder::new(FieldId::new(3), BkdKeyKind::I64);
    bkd_builder.add_i64(0, 10).expect("bkd doc0");
    bkd_builder.add_i64(1, 999_999).expect("bkd doc1");
    let mut bkd_sec = BkdSectionWriter::new();
    bkd_sec.add_field_builder(bkd_builder).expect("bkd add");
    let bkd_bytes = bkd_sec.finish().expect("bkd finish");
    qseg.add_section(SectionKind::BkdPoints, bkd_bytes)
        .expect("write bkd");

    // STAR_TREE on category -> sum/max(amount)
    let st_cfg = StarTreeConfig::new(
        vec![StarTreeDimensionSpec::keyword("category")],
        vec![StarTreeMetricSpec::all_for("amount")],
    );
    let mut st_builder = StarTreeBuilder::new(st_cfg).expect("StarTreeBuilder");
    st_builder
        .push_row_borrowed(&[StarTreeDimValueRef::Keyword("open")], &[Some(10.0)])
        .expect("st doc0");
    st_builder
        .push_row_borrowed(
            &[StarTreeDimValueRef::Keyword("classified_only")],
            &[Some(999_999.0)],
        )
        .expect("st doc1");
    let st_out = st_builder.finish().expect("st finish");
    qseg.add_section(SectionKind::StarTree, st_out.section_bytes)
        .expect("add star_tree");

    // Vector section (embedding = field 6, secret_embedding = field 7)
    let mut vs = VectorSectionWriter::new();
    let flat_vecs = [1.0_f32, 0.0, 0.0, 0.0, 0.0_f32, 1.0, 0.0, 0.0];
    let doc_ids = vec![0_u32, 1_u32];
    let store_pub = FastScanFlatStore::build_from_flat(&flat_vecs, 4, RaBitQBits::Four, 64, 1)
        .expect("build pub");
    let store_sec = FastScanFlatStore::build_from_flat(&flat_vecs, 4, RaBitQBits::Four, 64, 2)
        .expect("build sec");
    vs.add_flat_fastscan_field(
        "embedding",
        DistanceMetric::Cosine,
        doc_ids.clone(),
        store_pub,
    )
    .expect("add embedding");
    vs.add_flat_fastscan_field(
        "secret_embedding",
        DistanceMetric::Cosine,
        doc_ids,
        store_sec,
    )
    .expect("add secret_embedding");
    vs.write_to_qseg(&mut qseg).expect("write vectors");

    let (raw, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));

    let mut dls_bits = FixedBitset::new_empty(2);
    dls_bits.set(0); // Only public doc 0 is visible.
    let seg =
        QsegSegmentReader::from_qseg(reader, None, Some(Arc::new(StaticDls(Arc::new(dls_bits)))))
            .expect("open segment reader");
    (Arc::new(seg), src_secret)
}

fn restricted_sec(strict_dls_idf: bool) -> SecurityContext {
    SecurityContext::new(Principal::new("public_user"), Tenant::Global, 1)
        .with_dls(DlsFilter::Predicate {
            expr_hash: 0xDEAD,
            raw_query_json: r#"{"term":{"tenant":"public"}}"#.to_owned(),
            has_user_substitution: false,
        })
        .with_fls(FlsPolicy::Exclude(vec![
            "secret".to_owned(),
            "secret_embedding".to_owned(),
        ]))
        .with_masking_rule(FieldMaskingRule::new("email", MaskingAlgorithm::Redact))
        .with_strict_dls_idf(strict_dls_idf)
}

fn test_pools() -> Arc<ThreadPoolRegistry> {
    Arc::new(
        ThreadPoolRegistry::new(ThreadPoolRegistryConfig {
            search: PoolConfig {
                threads: 1,
                queue_capacity: 16,
            },
            ..ThreadPoolRegistryConfig::default()
        })
        .expect("pools"),
    )
}

#[test]
fn adversarial_all_seven_fgac_channels_and_scripts_fail_closed() {
    let (seg, src_secret) = build_multitenant_segment();
    let segments = vec![Arc::clone(&seg)];
    let sec = restricted_sec(true);
    let analyzers = AnalyzerRegistry::default();
    let coordinator = LocalSearchCoordinator::new(test_pools());

    // Channel 1: _count / BKD range / StrictDls IDF
    let req = SearchRequest::new("test", Query::MatchAll(MatchAllQuery::default()));
    let count_resp = coordinator
        .search(&segments, &req, &analyzers, &sec, CancellationToken::new())
        .expect("search");
    assert_eq!(count_resp.total_hits.value, 1, "must only count public doc");

    let bkd = seg.bkd_tree(FieldId::new(3), &sec).expect("bkd amount");
    assert_eq!(bkd.min_packed(), None);
    assert_eq!(bkd.max_packed(), None);
    assert_eq!(bkd.point_count_shortcut(), None);
    assert_eq!(
        bkd.count_range(&BkdRangeQuery::from_i64(
            Bound::Included(999_000),
            Bound::Unbounded
        ))
        .expect("bkd count_range"),
        0
    );

    let cat_dict = seg.term_dict(FieldId::new(4), &sec).expect("cat dict");
    let shared_meta = cat_dict
        .seek_exact(b"shared")
        .expect("seek shared")
        .expect("shared visible in doc 0");
    assert_eq!(cat_dict.live_doc_freq(&shared_meta).expect("live df"), 1);

    // Channel 2: STAR_TREE disabled under DLS; sum/max reflects public doc only (10, never 999999).
    assert!(seg.star_tree_default(&sec).is_none());
    assert!(seg.star_tree(DEFAULT_STAR_TREE_NAME, &sec).is_none());
    let metric_tree = parse_aggs(
        r#"{"total_amount":{"sum":{"field":"amount"}},"max_amount":{"max":{"field":"amount"}}}"#,
    )
    .expect("parse metric agg");
    let (metric_results, st_stats) =
        execute_aggs_with_star_tree_stats(&metric_tree, &segments, &sec, None)
            .expect("execute metric aggs");
    assert_eq!(
        st_stats.star_tree_segments_used, 0,
        "star_tree must be bypassed under DLS"
    );
    match metric_results.get("total_amount") {
        Some(AggResult::Metric(MetricResult::Single {
            value: Some(val), ..
        })) => assert!((*val - 10.0).abs() < 1e-6, "got {val}"),
        other => panic!("unexpected sum result: {other:?}"),
    }
    match metric_results.get("max_amount") {
        Some(AggResult::Metric(MetricResult::Single {
            value: Some(val), ..
        })) => assert!((*val - 10.0).abs() < 1e-6, "got {val}"),
        other => panic!("unexpected max result: {other:?}"),
    }

    // Channel 3: terms(field: "category", min_doc_count: 0) never emits "classified_only".
    let terms_tree =
        parse_aggs(r#"{"cats":{"terms":{"field":"category","min_doc_count":0,"size":10}}}"#)
            .expect("parse terms agg");
    let (terms_results, _stats) =
        execute_aggs_with_star_tree_stats(&terms_tree, &segments, &sec, None)
            .expect("execute terms agg");
    let json = sonic_rs::to_string(&terms_results).expect("serialize terms");
    assert!(
        !json.contains("classified_only"),
        "forbidden-only term leaked: {json}"
    );
    assert!(json.contains("open"));

    // Channel 4: dfs_query_then_fetch disabled under DLS.
    assert!(!sec.can_use_dfs_query_then_fetch());

    // Channel 5: completion suggester leaks 0 suggestions for forbidden docs or masked fields.
    let comp = CompletionIndex::build(
        "suggest",
        vec![
            CompletionEntry::new("public-item", 10, 0, 0, "0"),
            CompletionEntry::new("classified-item", 100, 0, 1, "1"),
        ],
    )
    .expect("CompletionIndex::build");
    let comp_spec = CompletionSuggestSpec::new("suggest").with_size(10);
    let classified_res = comp
        .suggest("classified", &comp_spec, &segments, &sec)
        .expect("completion suggest");
    assert!(
        classified_res.options.is_empty(),
        "forbidden doc leaked via completion: {:?}",
        classified_res.options
    );
    let public_res = comp
        .suggest("public", &comp_spec, &segments, &sec)
        .expect("completion suggest public");
    assert_eq!(public_res.options.len(), 1);
    assert_eq!(public_res.options[0].text, "public-item");

    let masked_comp = CompletionIndex::build(
        "email",
        vec![CompletionEntry::new("pub@example.com", 10, 0, 0, "0")],
    )
    .expect("masked CompletionIndex");
    assert!(
        masked_comp
            .suggest("pub", &CompletionSuggestSpec::new("email"), &segments, &sec)
            .is_err(),
        "masked completion field must fail closed"
    );

    // Channel 6: knn_vector querying [0, 1, 0, 0] (exact match for secret doc 1) returns only doc 0.
    let vec_pub = seg.vector_index(FieldId::new(6), &sec).expect("embedding");
    let params = FilteredSearchParams::new(5);
    let (hits, _) = vec_pub
        .search_filtered(&[0.0, 1.0, 0.0, 0.0], None, &params)
        .expect("knn search");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0, 0, "secret doc 1 leaked via knn_vector");
    assert!(
        seg.vector_index(FieldId::new(7), &sec).is_none(),
        "FLS-excluded vector field must return None"
    );

    // Channel 7: explain on secret doc & FLS-excluded field leaks 0 bits; metadata pushdown disabled.
    assert!(!sec.can_use_metadata_pushdown());
    let secret_query = Query::Term(TermQuery {
        doc_freq: None,
        field: "secret".to_owned(),
        value: TermValue::String("nuclear-launch-code-999".to_owned()),
        boost: 1.0,
    });
    let plan = PreparedShardPlan::prepare(
        &secret_query,
        &[seg.as_ref()],
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("prepare plan");
    let exp_forbidden_doc = explain_hit(&plan, seg.as_ref(), 1, 9.9, &sec, &analyzers);
    assert_eq!(exp_forbidden_doc.value, 0.0);
    assert!(exp_forbidden_doc.details.is_empty());
    let exp_forbidden_json = sonic_rs::to_string(&exp_forbidden_doc).expect("exp json");
    assert!(!exp_forbidden_json.contains("nuclear-launch-code-999"));
    assert!(!exp_forbidden_json.contains("secret"));

    let exp_fls_on_public = explain_hit(&plan, seg.as_ref(), 0, 9.9, &sec, &analyzers);
    assert_eq!(exp_fls_on_public.value, 0.0);
    let exp_fls_json = sonic_rs::to_string(&exp_fls_on_public).expect("exp fls json");
    assert!(
        !exp_fls_json.contains("nuclear-launch-code-999"),
        "FLS query term leaked in explain: {exp_fls_json}"
    );
    assert!(
        !exp_fls_json.contains("secret"),
        "FLS field name leaked in explain: {exp_fls_json}"
    );

    // The same clause below a condition that fails: neither its text nor its field is shown.
    let term = |field: &str, value: &str| {
        Query::Term(TermQuery {
            doc_freq: None,
            field: field.to_owned(),
            value: TermValue::String(value.to_owned()),
            boost: 1.0,
        })
    };
    let failing = Query::Bool(BoolQuery {
        must: vec![
            term("secret", "nuclear-launch-code-999"),
            term("email", "sec@example.com"),
            term("tenant", "nobody"),
        ],
        ..BoolQuery::default()
    });
    let plan = PreparedShardPlan::prepare_unfolded(
        &failing,
        &[seg.as_ref()],
        &[seg.as_ref()],
        &sec,
        &analyzers,
        Default::default(),
    )
    .expect("prepare failing plan");
    let failure = explain_document(&plan, seg.as_ref(), 0, None, None, &sec, &analyzers);
    assert_eq!(failure.value, 0.0);
    let failure = sonic_rs::to_string(&failure).expect("failure json");
    assert!(failure.contains("Failure to meet condition"), "{failure}");
    let text = quorix_search::lucene::query_text(
        &failing,
        &quorix_common::IndexMapping::default(),
        &[seg.as_ref()],
        &sec,
        &analyzers,
    );
    for hidden in [
        "nuclear-launch-code-999",
        "secret",
        "sec@example.com",
        "email",
    ] {
        assert!(!failure.contains(hidden), "{hidden} in {failure}");
        assert!(!text.contains(hidden), "{hidden} in {text}");
    }

    // Painless doc['secret'] and params._source.secret under FLS exclusion return empty cleanly.
    let mut bridge = SegmentDocValuesBridge::all_scoped_fields(seg.as_ref(), &sec);
    let _loaded = bridge.load_doc(1);
    let mut doc_script = CompiledSearchScript::compile(
        &ScriptSpec::painless(r#"doc['secret'].size() == 0 ? "" : doc['secret'].value"#),
        ScriptContext::Field,
    )
    .expect("compile doc script");
    let doc_val = bridge
        .with_provider(|p| {
            doc_script.eval_on_provider_with_source(
                Some(p),
                Some(&sec),
                1.0,
                &[],
                None,
                Some(&src_secret),
                None,
            )
        })
        .expect("eval doc['secret']");
    let doc_dbg = format!("{doc_val:?}");
    assert!(
        !doc_dbg.contains("nuclear-launch-code-999"),
        "FLS secret leaked via doc['secret']: {doc_dbg}"
    );

    let mut src_script = CompiledSearchScript::compile(
        &ScriptSpec::painless(
            r#"params._source.containsKey('secret') ? params._source.secret : """#,
        ),
        ScriptContext::Field,
    )
    .expect("compile src script");
    let src_val = bridge
        .with_provider(|p| {
            src_script.eval_on_provider_with_source(
                Some(p),
                Some(&sec),
                1.0,
                &[],
                None,
                Some(&src_secret),
                None,
            )
        })
        .expect("eval params._source.secret");
    let src_dbg = format!("{src_val:?}");
    assert!(
        !src_dbg.contains("nuclear-launch-code-999"),
        "FLS secret leaked via params._source.secret: {src_dbg}"
    );

    // Highlighter on FLS-excluded field returns empty cleanly.
    let hl_ctx = HighlightContext::with_segment(&analyzers, &sec, seg.as_ref(), 1);
    let hl_req = HighlightRequest::default();
    let hl = highlight_field(
        "secret",
        "nuclear-launch-code-999",
        plan.optimized_query(),
        &hl_req,
        &hl_ctx,
    )
    .expect("highlight_field");
    assert!(
        hl.is_empty(),
        "FLS-excluded field leaked in highlighter: {hl:?}"
    );
}
