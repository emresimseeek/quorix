//! End-to-end integration tests for OpenSearch 3.10.1 `derived` fields across `fields`,
//! two-phase `query` (`prefilter_field`), `sort`, `aggs` (`terms` + `sum`/`stats` + `histogram`),
//! and fail-closed FLS/masking of `params._source`.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{
    FieldId, FieldMaskingRule, FlsPolicy, MaskingAlgorithm, PoolConfig, PrimaryTerm,
    SecurityContext, SegmentUlid, SeqNo, ThreadPoolRegistry, ThreadPoolRegistryConfig,
};
use quorix_index::{
    DerivedFieldSpec, DerivedFieldType, DocValuesSectionWriter, FieldBm25Stats, FieldInfoEntry,
    FieldInfosProto, IdEntry, IdPrimaryIndexWriter, NormsWriter, PostingInput,
    PostingsSectionWriter, QsegReader, QsegSegmentReader, QsegWriter, SectionKind, SegmentReader,
    StoredFieldsWriter, TermDictSectionWriter, TermMeta, int_to_byte4,
    parse_derived_mappings_from_body,
};
use quorix_query::{AnalyzerRegistry, MatchAllQuery, Query, TermQuery, TermValue};
use quorix_search::{
    FieldValue, LocalSearchCoordinator, SearchRequest, SortOrder, agg_derived_histogram,
    agg_derived_stats, agg_derived_terms, execute_derived_query_on_segment,
    sort_docs_by_derived_field,
};

struct TestDoc {
    id: &'static str,
    tag: &'static str,
    price: i64,
    source_json: &'static str,
}

fn build_segment(docs: &[TestDoc]) -> Arc<dyn SegmentReader> {
    let doc_count = docs.len() as u32;
    let mut bytes = [0u8; 16];
    bytes[0] = 0xD2;
    let ulid = SegmentUlid::from_bytes(bytes);
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("QsegWriter::new");

    let mut postings_map: BTreeMap<String, Vec<PostingInput>> = BTreeMap::new();
    let mut norms = Vec::with_capacity(docs.len());
    for (idx, doc) in docs.iter().enumerate() {
        postings_map
            .entry(doc.tag.to_owned())
            .or_default()
            .push(PostingInput {
                doc_id: idx as u32,
                freq: 1,
                norm: 1,
            });
        norms.push(int_to_byte4(1));
    }

    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "tag".to_owned(),
                field_type: "keyword".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: true,
                stored: false,
                norms: true,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 2,
                name: "price".to_owned(),
                field_type: "long".to_owned(),
                multi_valued: false,
                indexed: false,
                doc_values: true,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
        ],
    })
    .expect("field infos");
    qseg.set_field_stats(vec![FieldBm25Stats {
        field_id: 1,
        doc_count: u64::from(doc_count),
        sum_total_term_freq: u64::from(doc_count),
        sum_doc_freq: u64::from(doc_count),
    }]);

    let mut pw = PostingsSectionWriter::new();
    let mut td = TermDictSectionWriter::new();
    let mut entries = Vec::new();
    for (term, list) in &postings_map {
        let pmeta = pw.write_term(list, true).expect("write postings");
        entries.push((term.as_bytes().to_vec(), TermMeta::from(&pmeta)));
    }
    td.write_field(
        1,
        u64::from(doc_count),
        entries.iter().map(|(k, m)| (k.as_slice(), *m)),
    )
    .expect("write term dict");
    qseg.add_section(SectionKind::Postings, pw.finish())
        .expect("postings");
    let (td_bytes, _) = td.finish().expect("finish term dict");
    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("term dict");

    let mut nw = NormsWriter::new(doc_count).expect("norms writer");
    nw.add_field(FieldId::new(1), norms).expect("add norms");
    nw.finish_into_qseg(&mut qseg).expect("write norms");

    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    let prices: Vec<Option<i64>> = docs.iter().map(|d| Some(d.price)).collect();
    let tags: Vec<Option<&[u8]>> = docs.iter().map(|d| Some(d.tag.as_bytes())).collect();
    dv.add_sorted_keyword_column(FieldId::new(1), &tags)
        .expect("tag dv");
    dv.add_i64_column(FieldId::new(2), &prices)
        .expect("price dv");
    dv.write_to_qseg(&mut qseg).expect("write dv");

    let mut sf = StoredFieldsWriter::with_defaults();
    for doc in docs {
        sf.append_raw_utf8(doc.source_json.as_bytes())
            .expect("append source");
    }
    sf.finish_into_qseg(&mut qseg).expect("write stored fields");

    let mut idw = IdPrimaryIndexWriter::new();
    for (idx, doc) in docs.iter().enumerate() {
        let entry = IdEntry::new(
            idx as u32,
            1,
            SeqNo::new((idx + 1) as u64).expect("seq_no"),
            PrimaryTerm::new(1),
        )
        .expect("id entry");
        idw.add(doc.id.to_owned(), entry).expect("add id");
    }
    idw.write_to_qseg(&mut qseg).expect("write id index");

    let (raw, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("segment reader"))
}

fn make_docs() -> Vec<TestDoc> {
    vec![
        TestDoc {
            id: "1",
            tag: "books",
            price: 15,
            source_json: r#"{"tag":"books","price":15,"secret":"s1","email":"a@x.com"}"#,
        },
        TestDoc {
            id: "2",
            tag: "electronics",
            price: 200,
            source_json: r#"{"tag":"electronics","price":200,"secret":"s2","email":"b@x.com"}"#,
        },
        TestDoc {
            id: "3",
            tag: "electronics",
            price: 50,
            source_json: r#"{"tag":"electronics","price":50,"secret":"s3","email":"c@x.com"}"#,
        },
        TestDoc {
            id: "4",
            tag: "clothing",
            price: 120,
            source_json: r#"{"tag":"clothing","price":120,"secret":"s4","email":"d@x.com"}"#,
        },
    ]
}

#[test]
fn derived_fields_in_search_coordinator_and_fls_masking() {
    let seg = build_segment(&make_docs());
    let pools = Arc::new(
        ThreadPoolRegistry::new(
            ThreadPoolRegistryConfig::default_for_cores(1)
                .with_search(PoolConfig::new(1, 32).unwrap()),
        )
        .unwrap(),
    );
    let coordinator = LocalSearchCoordinator::new(pools);
    let analyzers = AnalyzerRegistry::with_builtins();

    // Request-level derived field reading FLS-scoped & masked params._source.
    let mut req = SearchRequest::new("shop", Query::MatchAll(MatchAllQuery::default()));
    req.fields = vec![
        "tier".to_owned(),
        "safe_secret".to_owned(),
        "masked_email".to_owned(),
    ];
    req.derived.insert(
        "tier".to_owned(),
        DerivedFieldSpec::new(
            DerivedFieldType::Keyword,
            "emit(params._source.price >= 100 ? 'high' : 'low')",
        ),
    );
    req.derived.insert(
        "safe_secret".to_owned(),
        DerivedFieldSpec::new(
            DerivedFieldType::Keyword,
            "emit(params._source.containsKey('secret') ? 'LEAK' : 'hidden')",
        ),
    );
    req.derived.insert(
        "masked_email".to_owned(),
        DerivedFieldSpec::new(DerivedFieldType::Keyword, "emit(params._source.email)"),
    );

    let sec = SecurityContext::unrestricted()
        .with_fls(FlsPolicy::Exclude(vec!["secret".to_owned()]))
        .with_masking_rule(FieldMaskingRule::new("email", MaskingAlgorithm::Redact));

    let resp = coordinator
        .search(
            &[seg],
            &req,
            &analyzers,
            &sec,
            quorix_common::CancellationToken::new(),
        )
        .unwrap();
    assert_eq!(resp.hits.len(), 4);

    let by_id: BTreeMap<&str, &quorix_search::SearchHitDocument> =
        resp.hits.iter().map(|h| (h.id.as_str(), h)).collect();
    assert_eq!(
        by_id["1"].fields.get("tier"),
        Some(&vec![FieldValue::Keyword("low".to_owned())])
    );
    assert_eq!(
        by_id["2"].fields.get("tier"),
        Some(&vec![FieldValue::Keyword("high".to_owned())])
    );
    assert_eq!(
        by_id["2"].fields.get("safe_secret"),
        Some(&vec![FieldValue::Keyword("hidden".to_owned())])
    );
    assert_eq!(
        by_id["2"].fields.get("masked_email"),
        Some(&vec![FieldValue::Keyword("[REDACTED]".to_owned())])
    );
}

#[test]
fn derived_two_phase_prefilter_skips_non_matching_docs() {
    let seg = build_segment(&make_docs());
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    // Parse mapping-level derived field with prefilter_field = "tag".
    let defs = parse_derived_mappings_from_body(
        br#"{
            "mappings": {
                "derived": {
                    "elec_tag": {
                        "type": "keyword",
                        "prefilter_field": "tag",
                        "script": {
                            "source": "emit(params._source.tag)"
                        }
                    }
                }
            }
        }"#,
    )
    .unwrap();
    let spec = &defs["elec_tag"];

    // Only docs 2 and 3 have tag == "electronics".
    // Phase-1 prefilter MUST prune docs 1 and 4 so script runs ONLY 2 times (not 4)!
    let query = Query::Term(TermQuery {
        doc_freq: None,
        field: "elec_tag".to_owned(),
        value: TermValue::String("electronics".to_owned()),
        boost: 1.0,
    });
    let res =
        execute_derived_query_on_segment(seg.as_ref(), "elec_tag", spec, &query, &sec, &analyzers)
            .unwrap();
    assert_eq!(res.prefilter_candidates, 2);
    assert_eq!(res.script_invocations, 2);
    assert_eq!(res.matching_docs, vec![1, 2]);
}

#[test]
fn derived_sort_and_aggs_terms_stats_histogram() {
    let seg = build_segment(&make_docs());
    let sec = SecurityContext::unrestricted();
    let doc_ids = [0, 1, 2, 3];

    let price_spec = DerivedFieldSpec::new(DerivedFieldType::Long, "emit(params._source.price)");
    let ordered_desc = sort_docs_by_derived_field(
        seg.as_ref(),
        &doc_ids,
        "d_price",
        &price_spec,
        SortOrder::Desc,
        &sec,
    )
    .unwrap();
    assert_eq!(ordered_desc, vec![1, 3, 2, 0]);

    let ordered_asc = sort_docs_by_derived_field(
        seg.as_ref(),
        &doc_ids,
        "d_price",
        &price_spec,
        SortOrder::Asc,
        &sec,
    )
    .unwrap();
    assert_eq!(ordered_asc, vec![0, 2, 3, 1]);

    // terms agg on derived tier
    let tier_spec = DerivedFieldSpec::new(
        DerivedFieldType::Keyword,
        "emit(params._source.price >= 100 ? 'high' : 'low')",
    );
    let terms = agg_derived_terms(seg.as_ref(), &doc_ids, "tier", &tier_spec, 10, &sec).unwrap();
    assert_eq!(terms, vec![("high".to_owned(), 2), ("low".to_owned(), 2)]);

    // sum / stats agg on derived price
    let stats = agg_derived_stats(seg.as_ref(), &doc_ids, "d_price", &price_spec, &sec).unwrap();
    assert_eq!(stats.count, 4);
    assert!((stats.sum - 385.0).abs() < 1e-9);
    assert_eq!(stats.min, Some(15.0));
    assert_eq!(stats.max, Some(200.0));
    assert!((stats.avg.unwrap() - 96.25).abs() < 1e-9);

    // histogram agg with interval 100
    let hist =
        agg_derived_histogram(seg.as_ref(), &doc_ids, "d_price", &price_spec, 100.0, &sec).unwrap();
    assert_eq!(hist, vec![(0.0, 2), (100.0, 1), (200.0, 1)]);
}
