//! Integration tests for `completion`, `context`, `term`, `phrase` suggesters and reverse-search
//! `PercolatorIndex`.

#![deny(unsafe_code)]

#[cfg(not(miri))]
use quorix_common::{
    DlsFilter, FieldId, FixedBitset, FlsPolicy, PrimaryTerm, SecurityContext, SegmentUlid, SeqNo,
};
use quorix_index::{
    DlsBitsetProvider, FieldBm25Stats, FieldInfoEntry, FieldInfosProto, IdEntry,
    IdPrimaryIndexWriter, IndexOptions, NormsWriter, PositionOccurrence, PositionsSectionWriter,
    PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader, QsegWriter, SectionKind,
    SegmentReader, TermDictSectionWriter, TermMeta, int_to_byte4,
};
use quorix_query::{
    AnalyzerRegistry, BoolQuery, ExistsQuery, MatchAllQuery, MatchOperator, MatchPhraseQuery,
    MatchQuery, PrefixQuery, Query, RangeBound, RangeQuery, RangeValue, TermQuery, TermValue,
    ZeroTermsQuery,
};
use quorix_search::{
    CategoryContextFilter, CollateOptions, CompletionEntry, CompletionFieldInfo,
    CompletionFieldLookup, CompletionFuzzy, CompletionIndex, CompletionRegistry,
    CompletionSuggestSpec, GeoContextFilter, GeoPoint, PercolatedQuery, PercolatorDocument,
    PercolatorFieldType, PercolatorIndex, PhraseSuggestSpec, SuggestHighlight, SuggestMode,
    SuggestRequest, SuggestSort, TermSuggestSpec, execute_phrase_suggest, execute_search_suggest,
    execute_suggest, execute_term_suggest,
};
use std::collections::BTreeMap;
use std::sync::Arc;

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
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

/// Builds a segment with a single `body` text field carrying full `POSITIONS_OFFSETS` and `NORMS`.
fn build_text_segment(
    seed: u64,
    docs: &[(&str, &[&str])],
    dls_hidden: &[u32],
) -> Arc<dyn SegmentReader> {
    let doc_count = docs.len() as u32;
    let ulid = ulid_from_seed(seed);
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("QsegWriter::new");

    let mut term_docs: BTreeMap<String, Vec<(u32, Vec<PositionOccurrence>)>> = BTreeMap::new();
    let mut norms = Vec::with_capacity(docs.len());
    let mut doc_with_terms = 0_u64;
    let mut sum_tf = 0_u64;

    for (doc_idx, &(_id, tokens)) in docs.iter().enumerate() {
        let doc_id = doc_idx as u32;
        if !tokens.is_empty() {
            doc_with_terms += 1;
            sum_tf += tokens.len() as u64;
            norms.push(int_to_byte4(tokens.len() as u32));
            let mut per_term: BTreeMap<&str, Vec<PositionOccurrence>> = BTreeMap::new();
            for (pos, &tok) in tokens.iter().enumerate() {
                per_term
                    .entry(tok)
                    .or_default()
                    .push(PositionOccurrence::position_only(pos as u32));
            }
            for (tok, occs) in per_term {
                term_docs
                    .entry(tok.to_owned())
                    .or_default()
                    .push((doc_id, occs));
            }
        } else {
            norms.push(0);
        }
    }

    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![FieldInfoEntry {
            field_id: 1,
            name: "body".to_owned(),
            field_type: "text".to_owned(),
            multi_valued: false,
            indexed: true,
            doc_values: false,
            stored: false,
            norms: true,
            has_positions: true,
            has_offsets: false,
            analyzer: Some("standard".to_owned()),
            similarity: None,
        }],
    })
    .expect("field_infos");
    qseg.set_field_stats(vec![FieldBm25Stats {
        field_id: 1,
        doc_count: doc_with_terms,
        sum_total_term_freq: sum_tf,
        sum_doc_freq: term_docs.values().map(|v| v.len() as u64).sum(),
    }]);

    let mut postings_writer = PostingsSectionWriter::new();
    let mut positions_writer = PositionsSectionWriter::new();
    let mut td_writer = TermDictSectionWriter::new();
    let mut td_field = td_writer
        .begin_field(1, u64::from(doc_count))
        .expect("begin_field");

    for (term, list) in &term_docs {
        let p_inputs: Vec<PostingInput> = list
            .iter()
            .map(|(doc_id, occs)| {
                PostingInput::new(*doc_id, occs.len() as u32, norms[*doc_id as usize])
            })
            .collect();
        let pmeta = postings_writer
            .write_term(&p_inputs, true)
            .expect("postings");
        let pos_meta = positions_writer
            .write_term(
                IndexOptions::Positions,
                list.iter().map(|(d, occs)| (*d, occs.as_slice())),
            )
            .expect("positions");
        let meta = TermMeta::from(&pmeta)
            .with_positions_meta(&pos_meta)
            .expect("with_positions_meta");
        td_field
            .add_term(term.as_bytes(), meta)
            .expect("td add_term");
    }
    td_field.finish().expect("td finish");

    let mut norms_writer = NormsWriter::new(doc_count).expect("norms writer");
    norms_writer
        .add_field(FieldId::new(1), norms)
        .expect("add norms");

    let mut id_writer = IdPrimaryIndexWriter::new();
    for (doc_idx, &(id, _)) in docs.iter().enumerate() {
        let entry = IdEntry::new(
            doc_idx as u32,
            1,
            SeqNo::new((doc_idx + 1) as u64).expect("seq_no"),
            PrimaryTerm::new(1),
        )
        .expect("id entry");
        id_writer.add(id.to_owned(), entry).expect("id insert");
    }

    let (td_bytes, _) = td_writer.finish().expect("td");
    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("add td");
    qseg.add_section(SectionKind::Postings, postings_writer.finish())
        .expect("add post");
    qseg.add_section(
        SectionKind::PositionsOffsets,
        positions_writer.finish().expect("pos"),
    )
    .expect("add pos");
    norms_writer.finish_into_qseg(&mut qseg).expect("add norms");
    id_writer.write_to_qseg(&mut qseg).expect("add id index");

    let (bytes, _) = qseg.into_bytes().expect("qseg into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));
    let dls_provider: Option<Arc<dyn DlsBitsetProvider>> = if dls_hidden.is_empty() {
        None
    } else {
        let mut allowed = FixedBitset::new_all_set(doc_count);
        for &hidden in dls_hidden {
            allowed.clear(hidden);
        }
        Some(Arc::new(StaticDlsProvider {
            allowed: Arc::new(allowed),
        }))
    };

    Arc::new(QsegSegmentReader::from_qseg(reader, None, dls_provider).expect("from_qseg"))
}

#[test]
fn completion_exact_fuzzy_weights_and_skip_duplicates() {
    let seg = build_text_segment(
        101,
        &[
            ("d0", &["rust"]),
            ("d1", &["rust"]),
            ("d2", &["rust"]),
            ("d3", &["rust"]),
        ],
        &[],
    );
    let segments = vec![seg];
    let sec = SecurityContext::unrestricted();

    let index = CompletionIndex::build(
        "suggest_title",
        vec![
            CompletionEntry::new("rustlang", 10, 0, 0, "d0"),
            CompletionEntry::new("rustacean", 50, 0, 1, "d1"),
            CompletionEntry::new("rustacean guide", 50, 0, 2, "d2").with_output("rustacean"),
            CompletionEntry::new("rocket", 30, 0, 3, "d3"),
        ],
    )
    .expect("build completion index");

    // Exact prefix + weight ordering + skip_duplicates.
    let spec = CompletionSuggestSpec::new("suggest_title")
        .with_size(5)
        .with_skip_duplicates(true);
    let res = index
        .suggest("rus", &spec, &segments, &sec)
        .expect("suggest");
    let texts: Vec<&str> = res.options.iter().map(|o| o.text.as_str()).collect();
    assert_eq!(texts, vec!["rustacean", "rustlang"]);

    // Without skip_duplicates, both "rustacean" entries appear.
    let spec_dup = CompletionSuggestSpec::new("suggest_title")
        .with_size(5)
        .with_skip_duplicates(false);
    let res_dup = index
        .suggest("rus", &spec_dup, &segments, &sec)
        .expect("suggest");
    assert_eq!(res_dup.options.len(), 3);

    // Fuzzy typo match ("rustecan" -> "rustacean" with transposition/edit).
    let spec_fuzzy = CompletionSuggestSpec::new("suggest_title")
        .with_size(3)
        .with_skip_duplicates(true)
        .with_fuzzy(CompletionFuzzy {
            fuzziness: 2,
            transpositions: true,
            min_length: 3,
            prefix_length: 1,
            unicode_aware: false,
        });
    let res_fuzzy = index
        .suggest("ruztac", &spec_fuzzy, &segments, &sec)
        .expect("fuzzy suggest");
    assert_eq!(
        res_fuzzy.options.first().map(|o| o.text.as_str()),
        Some("rustacean")
    );
}

#[test]
fn completion_context_category_and_geo_filtering_and_boost() {
    let seg = build_text_segment(
        102,
        &[("c0", &["cafe"]), ("c1", &["cafe"]), ("c2", &["cafe"])],
        &[],
    );
    let segments = vec![seg];
    let sec = SecurityContext::unrestricted();

    let index = CompletionIndex::build(
        "place",
        vec![
            CompletionEntry::new("cafe blue", 10, 0, 0, "c0")
                .with_category_context("cat", vec!["coffee".to_owned()])
                .with_geo_context("loc", vec![GeoPoint::new(41.0082, 28.9784)]), // Istanbul
            CompletionEntry::new("cafe green", 20, 0, 1, "c1")
                .with_category_context("cat", vec!["tea".to_owned()])
                .with_geo_context("loc", vec![GeoPoint::new(41.0151, 28.9795)]), // Istanbul (~0.8 km)
            CompletionEntry::new("cafe far", 100, 0, 2, "c2")
                .with_category_context("cat", vec!["coffee".to_owned()])
                .with_geo_context("loc", vec![GeoPoint::new(51.5074, -0.1278)]), // London
        ],
    )
    .expect("build place index");

    // Category filter with boost makes "coffee" outrank higher-weight "tea".
    let spec_cat = CompletionSuggestSpec::new("place").with_category_contexts(
        "cat",
        vec![
            CategoryContextFilter::new("coffee").with_boost(5.0),
            CategoryContextFilter::new("tea").with_boost(1.0),
        ],
    );
    let res_cat = index
        .suggest("cafe", &spec_cat, &segments, &sec)
        .expect("cat suggest");
    let cat_ids: Vec<&str> = res_cat
        .options
        .iter()
        .filter_map(|o| o.id.as_deref())
        .collect();
    // c2 (100*5=500), c0 (10*5=50), c1 (20*1=20)
    assert_eq!(cat_ids, vec!["c2", "c0", "c1"]);

    // Geo filter around Istanbul (precision 5 km) excludes London (c2).
    let spec_geo = CompletionSuggestSpec::new("place").with_geo_contexts(
        "loc",
        vec![GeoContextFilter::new(GeoPoint::new(41.0100, 28.9780), 5.0)],
    );
    let res_geo = index
        .suggest("cafe", &spec_geo, &segments, &sec)
        .expect("geo suggest");
    let geo_ids: Vec<&str> = res_geo
        .options
        .iter()
        .filter_map(|o| o.id.as_deref())
        .collect();
    assert_eq!(geo_ids, vec!["c1", "c0"]);
}

#[test]
fn completion_dls_prevents_leak_and_fls_rejects_denied_field() {
    // Doc 1 is hidden by DLS.
    let seg = build_text_segment(103, &[("pub", &["public"]), ("sec", &["secret"])], &[1]);
    let segments = vec![seg];

    let index = CompletionIndex::build(
        "title_suggest",
        vec![
            CompletionEntry::new("public project", 10, 0, 0, "pub"),
            CompletionEntry::new("secret merger", 999, 0, 1, "sec"),
        ],
    )
    .expect("build index");

    let dls_sec = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
        expr_hash: 42,
        raw_query_json: r#"{"term":{"public":true}}"#.to_owned(),
        has_user_substitution: false,
    });

    let spec = CompletionSuggestSpec::new("title_suggest").with_size(10);
    let res = index
        .suggest("sec", &spec, &segments, &dls_sec)
        .expect("dls suggest");
    assert!(
        res.options.is_empty(),
        "DLS-forbidden document suggestion MUST NOT leak"
    );

    // Without segments under active DLS, fail closed (empty).
    let res_empty = index
        .suggest("pub", &spec, &[], &dls_sec)
        .expect("fail closed");
    assert!(res_empty.options.is_empty());

    // FLS denies access to `title_suggest`.
    let fls_sec = SecurityContext::unrestricted()
        .with_fls(FlsPolicy::Exclude(vec!["title_suggest".to_owned()]));
    let err = index
        .suggest("pub", &spec, &segments, &fls_sec)
        .expect_err("FLS must reject");
    assert!(matches!(err, quorix_common::QuorixError::Forbidden { .. }));
}

#[test]
fn term_suggester_modes_and_sort_and_json_roundtrip() {
    let seg = build_text_segment(
        104,
        &[
            ("d0", &["search", "engine"]),
            ("d1", &["search", "engines"]),
            ("d2", &["search", "engines"]),
            ("d3", &["search", "engines"]),
            ("d4", &["searching"]),
        ],
        &[],
    );
    let segments = vec![seg];
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    // `missing`: "serach" is missing -> suggests "search".
    let missing_spec = TermSuggestSpec::new("body")
        .with_suggest_mode(SuggestMode::Missing)
        .with_sort(SuggestSort::Score)
        .with_max_edits(2)
        .with_min_word_length(3)
        .with_max_term_freq(100.0);
    let res = execute_term_suggest("serach", &missing_spec, &segments, &analyzers, &sec)
        .expect("term suggest missing");
    assert_eq!(res.len(), 1);
    assert_eq!(
        res[0].options.first().map(|o| o.text.as_str()),
        Some("search")
    );

    // `missing` on an existing word "engine" -> empty options.
    let res_existing = execute_term_suggest("engine", &missing_spec, &segments, &analyzers, &sec)
        .expect("term suggest existing");
    assert!(res_existing[0].options.is_empty());

    // `popular` on "engine" (df=1) -> suggests "engines" (df=3).
    let popular_spec = TermSuggestSpec::new("body")
        .with_suggest_mode(SuggestMode::Popular)
        .with_sort(SuggestSort::Frequency)
        .with_max_edits(1)
        .with_min_word_length(3)
        .with_max_term_freq(100.0);
    let res_pop = execute_term_suggest("engine", &popular_spec, &segments, &analyzers, &sec)
        .expect("term suggest popular");
    assert_eq!(
        res_pop[0].options.first().map(|o| o.text.as_str()),
        Some("engines")
    );
    assert_eq!(res_pop[0].options[0].freq, Some(3));

    // `always` on "engines" (df=3) -> still suggests "engine" (distance 1).
    let always_spec = TermSuggestSpec::new("body")
        .with_suggest_mode(SuggestMode::Always)
        .with_max_edits(2)
        .with_min_word_length(3)
        .with_max_term_freq(100.0);
    let res_always = execute_term_suggest("engines", &always_spec, &segments, &analyzers, &sec)
        .expect("term suggest always");
    assert_eq!(
        res_always[0].options.first().map(|o| o.text.as_str()),
        Some("engine")
    );

    // JSON request parsing + `execute_suggest` + JSON response serialization.
    let req_json = br#"{
        "text": "serach",
        "suggest": {
            "my_term": {
                "term": {
                    "field": "body",
                    "suggest_mode": "missing",
                    "max_edits": 2,
                    "min_word_length": 3,
                    "max_term_freq": 100
                }
            }
        }
    }"#;
    let req = SuggestRequest::from_json_bytes(req_json).expect("parse suggest json");
    let mut comp_reg = CompletionRegistry::new();
    comp_reg.insert(Arc::new(
        CompletionIndex::build("unused", vec![]).expect("empty"),
    ));
    let resp = execute_suggest(&req, &segments, Some(&comp_reg), &analyzers, &sec)
        .expect("execute_suggest");
    let out_bytes = resp.to_json_bytes().expect("serialize suggest response");
    let out_str = String::from_utf8(out_bytes).expect("utf8");
    assert!(out_str.contains("\"my_term\""));
    assert!(out_str.contains("\"search\""));
}

#[test]
fn term_suggester_counts_only_visible_documents() {
    let docs: [(&str, &[&str]); 4] = [
        ("d0", &["search"]),
        ("d1", &["search"]),
        ("d2", &["search"]),
        ("d3", &["serial"]),
    ];
    let segments = vec![build_text_segment(106, &docs, &[1, 3])];
    let analyzers = AnalyzerRegistry::with_builtins();
    let suggest = |text: &str, sec: &SecurityContext| -> Vec<(String, Option<u64>)> {
        let spec = TermSuggestSpec::new("body").with_max_term_freq(100.0);
        let entries = execute_term_suggest(text, &spec, &segments, &analyzers, sec).expect("term");
        let options = entries[0].options.iter();
        options.map(|o| (o.text.clone(), o.freq)).collect()
    };
    let open = SecurityContext::unrestricted();
    let limited = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
        expr_hash: 43,
        raw_query_json: r#"{"term":{"public":true}}"#.to_owned(),
        has_user_substitution: false,
    });
    assert_eq!(suggest("serach", &open)[0], ("search".to_owned(), Some(3)));
    assert_eq!(
        suggest("serach", &limited)[0],
        ("search".to_owned(), Some(2))
    );
    // A word that only hidden documents have is no suggestion.
    assert_eq!(suggest("seriall", &open)[0], ("serial".to_owned(), Some(1)));
    assert!(suggest("seriall", &limited).is_empty());
}

#[test]
fn phrase_suggester_bigram_collation_and_highlight() {
    let seg = build_text_segment(
        105,
        &[
            ("d0", &["rust", "search", "engine"]),
            ("d1", &["rust", "search", "engine"]),
            ("d2", &["rust", "search", "engine"]),
            ("d3", &["fast", "search", "index"]),
        ],
        &[],
    );
    let segments = vec![seg];
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    let spec = PhraseSuggestSpec::new("body")
        .with_size(3)
        .with_gram_size(2)
        .with_max_errors(2.0)
        .with_highlight(SuggestHighlight::new("<em>", "</em>"))
        .with_collate(CollateOptions::matching("body", true, true));

    let res = execute_phrase_suggest("ruzt serach engine", &spec, &segments, &analyzers, &sec)
        .expect("phrase suggest");
    assert_eq!(res.len(), 1);
    let found: Vec<(&str, Option<&str>, f32, Option<bool>)> = res[0]
        .options
        .iter()
        .map(|o| {
            (
                o.text.as_str(),
                o.highlighted.as_deref(),
                o.score,
                o.collate_match,
            )
        })
        .collect();
    // Expected values come from OpenSearch 3.10.1 over the same four documents.
    assert_eq!(
        found,
        vec![
            (
                "rust search engine",
                Some("<em>rust search</em> engine"),
                0.0601729,
                Some(true)
            ),
            (
                "ruzt search engine",
                Some("ruzt <em>search</em> engine"),
                0.0365187,
                Some(false)
            ),
            (
                "rust serach engine",
                Some("<em>rust</em> serach engine"),
                0.031663258,
                Some(false)
            ),
        ]
    );
}

#[test]
fn percolator_parity_against_brute_force_across_query_types() {
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    let mut perc = PercolatorIndex::new();
    perc.register_field_type("title", PercolatorFieldType::Text)
        .register_field_type("category", PercolatorFieldType::Keyword)
        .register_field_type("price", PercolatorFieldType::Long)
        .register_field_type("in_stock", PercolatorFieldType::Bool);

    let queries = vec![
        (
            "q_term_kw",
            Query::Term(TermQuery {
                doc_freq: None,
                field: "category".to_owned(),
                value: TermValue::String("electronics".to_owned()),
                boost: 1.0,
            }),
        ),
        (
            "q_match_and",
            Query::Match(MatchQuery {
                fuzzy: None,
                lenient: false,
                field: "title".to_owned(),
                query: "wireless headphones".to_owned(),
                operator: MatchOperator::And,
                minimum_should_match: None,
                analyzer: None,
                zero_terms_query: ZeroTermsQuery::None,
                boost: 1.5,
                auto_generate_synonyms_phrase_query: true,
            }),
        ),
        (
            "q_match_or",
            Query::Match(MatchQuery {
                fuzzy: None,
                lenient: false,
                field: "title".to_owned(),
                query: "bluetooth laptop".to_owned(),
                operator: MatchOperator::Or,
                minimum_should_match: None,
                analyzer: None,
                zero_terms_query: ZeroTermsQuery::None,
                boost: 1.0,
                auto_generate_synonyms_phrase_query: true,
            }),
        ),
        (
            "q_phrase",
            Query::MatchPhrase(MatchPhraseQuery {
                field: "title".to_owned(),
                query: "noise cancelling".to_owned(),
                slop: 0,
                analyzer: None,
                zero_terms_query: ZeroTermsQuery::None,
                boost: 2.0,
            }),
        ),
        (
            "q_range_hit",
            Query::Range(RangeQuery {
                relation: quorix_query::RangeRelation::Intersects,
                field: "price".to_owned(),
                lower: RangeBound::Included(RangeValue::Int(100)),
                upper: RangeBound::Included(RangeValue::Int(300)),
                boost: 1.0,
            }),
        ),
        (
            "q_range_miss",
            Query::Range(RangeQuery {
                relation: quorix_query::RangeRelation::Intersects,
                field: "price".to_owned(),
                lower: RangeBound::Included(RangeValue::Int(500)),
                upper: RangeBound::Unbounded,
                boost: 1.0,
            }),
        ),
        (
            "q_prefix",
            Query::Prefix(PrefixQuery {
                rewrite: quorix_query::RewriteMode::ConstantScore,
                field: "category".to_owned(),
                value: "elec".to_owned(),
                boost: 1.0,
            }),
        ),
        (
            "q_exists",
            Query::Exists(ExistsQuery {
                field: "in_stock".to_owned(),
                boost: 1.0,
                is_leaf: false,
            }),
        ),
        (
            "q_bool",
            Query::Bool(BoolQuery {
                must: vec![Query::Term(TermQuery {
                    doc_freq: None,
                    field: "category".to_owned(),
                    value: TermValue::String("electronics".to_owned()),
                    boost: 1.0,
                })],
                filter: vec![Query::Term(TermQuery {
                    doc_freq: None,
                    field: "in_stock".to_owned(),
                    value: TermValue::Bool(true),
                    boost: 1.0,
                })],
                should: vec![],
                must_not: vec![Query::Term(TermQuery {
                    doc_freq: None,
                    field: "title".to_owned(),
                    value: TermValue::String("refurbished".to_owned()),
                    boost: 1.0,
                })],
                minimum_should_match: None,
                boost: 1.0,
            }),
        ),
        ("q_match_all", Query::MatchAll(MatchAllQuery { boost: 1.0 })),
        ("q_match_none", Query::match_none()),
    ];

    for (id, q) in queries {
        perc.register(
            PercolatedQuery::new(id, q).with_metadata("test"),
            &analyzers,
        )
        .expect("register query");
    }

    let doc_json = br#"{
        "title": "Wireless noise cancelling headphones",
        "category": "electronics",
        "price": 199,
        "in_stock": true
    }"#;
    let doc = PercolatorDocument::from_json_bytes(doc_json).expect("parse doc");

    let fast = perc.percolate(&doc, &analyzers, &sec).expect("percolate");
    let brute = perc
        .percolate_brute_force(&doc, &analyzers, &sec)
        .expect("brute force");

    assert_eq!(fast.len(), brute.len());
    for (a, b) in fast.iter().zip(brute.iter()) {
        assert_eq!(a.id, b.id);
        assert!((a.score - b.score).abs() < 1e-6);
    }

    let ids: Vec<&str> = fast.iter().map(|m| m.id.as_str()).collect();
    assert!(ids.contains(&"q_term_kw"));
    assert!(ids.contains(&"q_match_and"));
    assert!(ids.contains(&"q_phrase"));
    assert!(ids.contains(&"q_range_hit"));
    assert!(ids.contains(&"q_prefix"));
    assert!(ids.contains(&"q_exists"));
    assert!(ids.contains(&"q_bool"));
    assert!(ids.contains(&"q_match_all"));
    assert!(!ids.contains(&"q_match_or"));
    assert!(!ids.contains(&"q_range_miss"));
    assert!(!ids.contains(&"q_match_none"));
}

#[cfg(not(miri))]
#[test]
fn percolator_10k_stored_queries_parity() {
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    let mut perc = PercolatorIndex::new();
    perc.register_field_type("message", PercolatorFieldType::Text);

    const N: usize = 10_000;
    for i in 0..N {
        let term = if i == 42 || i == 7_777 {
            "quorix"
        } else {
            &format!("token_{i}")
        };
        let q = Query::Match(MatchQuery {
            fuzzy: None,
            lenient: false,
            field: "message".to_owned(),
            query: format!("{term} alert"),
            operator: MatchOperator::And,
            minimum_should_match: None,
            analyzer: None,
            zero_terms_query: ZeroTermsQuery::None,
            boost: 1.0,
            auto_generate_synonyms_phrase_query: true,
        });
        perc.register(PercolatedQuery::new(format!("rule_{i}"), q), &analyzers)
            .expect("register");
    }

    let mut doc = PercolatorDocument::new();
    doc.add_text("message", "critical quorix alert triggered");

    let fast = perc
        .percolate(&doc, &analyzers, &sec)
        .expect("percolate 10k");

    let brute = perc
        .percolate_brute_force(&doc, &analyzers, &sec)
        .expect("brute force 10k");

    assert_eq!(fast.len(), 2);
    assert_eq!(fast, brute);
}

fn plain_completion_field_info() -> CompletionFieldInfo {
    CompletionFieldInfo {
        contexts: Vec::new(),
        analyzer: "simple".to_owned(),
        search_analyzer: "simple".to_owned(),
        preserve_separators: true,
        preserve_position_increments: true,
    }
}

fn plain_completion_field() -> CompletionFieldLookup {
    CompletionFieldLookup::Completion(plain_completion_field_info())
}

fn search_suggest_request(json: &str) -> SuggestRequest {
    SuggestRequest {
        text: None,
        suggest: sonic_rs::from_str(json).expect("suggest clauses"),
    }
}

#[test]
fn search_suggest_builds_completion_from_segments_with_regex_dls_and_fls() {
    let seg = build_text_segment(
        110,
        &[
            ("pub", &["public"]),
            ("sec", &["secret"]),
            ("pro", &["project"]),
        ],
        &[1],
    );
    let segments = vec![seg];
    let labels = vec!["idx".to_owned()];
    let analyzers = AnalyzerRegistry::with_builtins();
    let mapped = |field: &str| field == "body";
    let no_contexts = |_: &str, _: &str| plain_completion_field();
    let request = search_suggest_request(
        r#"{
            "by_prefix": {"prefix": "pu", "completion": {"field": "body"}},
            "by_regex": {"regex": "pu.*c", "completion": {"field": "body"}},
            "hidden": {"prefix": "se", "completion": {"field": "body"}},
            "typo": {"text": "publik", "term": {"field": "body"}}
        }"#,
    );

    let sec = SecurityContext::unrestricted();
    let out = execute_search_suggest(
        &request,
        &segments,
        &labels,
        &analyzers,
        &sec,
        &mapped,
        &no_contexts,
        &|_| None,
    )
    .expect("suggest");
    let prefix = &out.suggest["by_prefix"][0].options;
    assert_eq!(prefix.len(), 1);
    assert_eq!(prefix[0].text, "public");
    assert_eq!(prefix[0].id.as_deref(), Some("pub"));
    assert_eq!(prefix[0].index.as_deref(), Some("idx"));
    let regex = &out.suggest["by_regex"][0];
    assert_eq!(regex.text, "pu.*c");
    assert_eq!(
        regex.options.len(),
        1,
        "only [public] starts with the pattern"
    );
    // Document 1 is hidden by DLS on the secret-bearing segment only for restricted callers.
    assert_eq!(out.suggest["hidden"][0].options[0].text, "secret");
    assert_eq!(out.suggest["typo"][0].options[0].text, "public");

    let dls_sec = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
        expr_hash: 7,
        raw_query_json: r#"{"term":{"public":true}}"#.to_owned(),
        has_user_substitution: false,
    });
    let out = execute_search_suggest(
        &request,
        &segments,
        &labels,
        &analyzers,
        &dls_sec,
        &mapped,
        &no_contexts,
        &|_| None,
    )
    .expect("dls suggest");
    assert!(
        out.suggest["hidden"][0].options.is_empty(),
        "DLS hidden doc must not leak"
    );

    // A field hidden by FLS behaves like an unmapped one: no options for term, error otherwise.
    let fls_sec =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["body".to_owned()]));
    let term_only =
        search_suggest_request(r#"{"typo": {"text": "publik", "term": {"field": "body"}}}"#);
    let out = execute_search_suggest(
        &term_only,
        &segments,
        &labels,
        &analyzers,
        &fls_sec,
        &mapped,
        &no_contexts,
        &|_| None,
    )
    .expect("fls term");
    assert!(out.suggest["typo"][0].options.is_empty());
    let completion_only =
        search_suggest_request(r#"{"c": {"prefix": "pu", "completion": {"field": "body"}}}"#);
    let err = execute_search_suggest(
        &completion_only,
        &segments,
        &labels,
        &analyzers,
        &fls_sec,
        &mapped,
        &no_contexts,
        &|_| None,
    )
    .expect_err("fls completion");
    assert_eq!(
        shard_cause(&err),
        "illegal_argument_exception (400): no mapping found for field [body]"
    );
}

/// Type and reason of the shard failure in `err`.
fn shard_cause(err: &quorix_common::QuorixError) -> String {
    let quorix_common::QuorixError::ShardFailed { failure, .. } = err else {
        panic!("no shard failure: {err:?}");
    };
    failure.cause.to_string()
}

#[test]
fn completion_orders_by_weight_and_applies_category_and_geo_contexts() {
    use quorix_index::{CompletionContextDef, CompletionContextKind, encode_completion_term};

    let ctx = |value: &str| vec![("p".to_owned(), value.to_owned())];
    let owned: Vec<(String, String)> = (0..4)
        .map(|i| {
            (
                format!("d{i}"),
                encode_completion_term(
                    &format!("fox {i}"),
                    i,
                    &ctx(if i % 2 == 0 { "a" } else { "b" }),
                ),
            )
        })
        .collect();
    let docs: Vec<(&str, Vec<&str>)> = owned
        .iter()
        .map(|(id, term)| (id.as_str(), vec![term.as_str()]))
        .collect();
    let docs_ref: Vec<(&str, &[&str])> = docs.iter().map(|(i, t)| (*i, t.as_slice())).collect();
    let segments = vec![build_text_segment(120, &docs_ref, &[])];
    let labels = vec!["idx".to_owned()];
    let analyzers = AnalyzerRegistry::with_builtins();
    let mapped = |field: &str| field == "body";
    let defs = |_: &str, _: &str| {
        let mut field = plain_completion_field_info();
        field.contexts = vec![CompletionContextDef {
            name: "p".to_owned(),
            kind: CompletionContextKind::Category,
            path: None,
            precision: 0,
        }];
        CompletionFieldLookup::Completion(field)
    };
    let sec = SecurityContext::unrestricted();

    let run = |json: &str| {
        execute_search_suggest(
            &search_suggest_request(json),
            &segments,
            &labels,
            &analyzers,
            &sec,
            &mapped,
            &defs,
            &|_| None,
        )
    };

    let out = run(r#"{"s":{"prefix":"fo","completion":{"field":"body","contexts":{"p":["a"]}}}}"#)
        .expect("category");
    let options = &out.suggest["s"][0].options;
    let texts: Vec<&str> = options.iter().map(|o| o.text.as_str()).collect();
    assert_eq!(texts, vec!["fox 2", "fox 0"]);
    assert_eq!(options[0].score, 2.0);
    assert_eq!(
        options[0].contexts,
        Some(vec![("p".to_owned(), vec!["a".to_owned()])])
    );

    // Boosts multiply the weight.
    let out = run(
        r#"{"s":{"prefix":"fo","completion":{"field":"body","contexts":{"p":[{"context":"b","boost":3},{"context":"a"}]}}}}"#,
    )
    .expect("boost");
    let scores: Vec<(String, f32)> = out.suggest["s"][0]
        .options
        .iter()
        .map(|o| (o.text.clone(), o.score))
        .collect();
    assert_eq!(
        scores,
        vec![
            ("fox 3".to_owned(), 9.0),
            ("fox 1".to_owned(), 3.0),
            ("fox 2".to_owned(), 2.0),
            ("fox 0".to_owned(), 1.0)
        ]
    );

    // Prefix clause matches longer context values only when asked to.
    let out = run(
        r#"{"s":{"prefix":"fo","completion":{"field":"body","contexts":{"p":[{"context":"","prefix":true}]}}}}"#,
    )
    .expect("prefix");
    assert_eq!(out.suggest["s"][0].options.len(), 4);

    let err = run(r#"{"s":{"prefix":"fo","completion":{"field":"body"}}}"#)
        .expect_err("contexts are mandatory");
    assert_eq!(
        shard_cause(&err),
        "illegal_argument_exception (400): Missing mandatory contexts in context query"
    );
}
