//! Comprehensive integration & fuzz tests for query string parsers:
//! `query_string` & `simple_query_string` lexers, parsers, field expansion, FLS enforcement,
//! and 100,000-input deterministic adversarial fuzzing.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{
    DlsFilter, FieldId, FixedBitset, FlsPolicy, QuorixError, SecurityContext, SegmentUlid,
};
use quorix_index::{
    DlsBitsetProvider, FieldBm25Stats, FieldInfoEntry, FieldInfosProto, IndexOptions, NormsWriter,
    PositionOccurrence, PositionsSectionWriter, PostingInput, PostingsSectionWriter, QsegReader,
    QsegSegmentReader, QsegWriter, SectionKind, TermDictSectionWriter, TermMeta, int_to_byte4,
};
use quorix_query::{
    Fuzziness, MatchOperator, MultiMatchType, Query, QueryExecOptions, QueryStringParseOptions,
    RangeBound, RangeValue, ResolvedField, RewriteMode, SimpleQueryStringFlags,
    SimpleQueryStringParseOptions, execute_query_on_segment, expand_query_string_fields,
    parse_query_dsl, parse_query_string, parse_query_string_expr, parse_simple_query_string_flags,
    parse_simple_query_string_infallible, wildcard_match_field,
};

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

fn tokenize_simple(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase)
        .collect()
}

fn add_text_field(
    field_id: FieldId,
    texts: &[&str],
    postings_writer: &mut PostingsSectionWriter,
    positions_writer: &mut PositionsSectionWriter,
    td_writer: &mut TermDictSectionWriter,
    norms_writer: &mut NormsWriter,
) -> FieldBm25Stats {
    let doc_count_total = texts.len() as u32;
    let mut terms: BTreeMap<String, BTreeMap<u32, Vec<PositionOccurrence>>> = BTreeMap::new();
    let mut norm_bytes: Vec<u8> = Vec::with_capacity(texts.len());
    let mut doc_count = 0_u64;
    let mut sum_ttf = 0_u64;

    for (doc_id, text) in texts.iter().enumerate() {
        let doc_id = doc_id as u32;
        let toks = tokenize_simple(text);
        if toks.is_empty() {
            norm_bytes.push(0);
            continue;
        }
        doc_count += 1;
        sum_ttf += toks.len() as u64;
        norm_bytes.push(int_to_byte4(toks.len() as u32));
        for (pos, tok) in toks.into_iter().enumerate() {
            terms
                .entry(tok)
                .or_default()
                .entry(doc_id)
                .or_default()
                .push(PositionOccurrence::position_only(pos as u32));
        }
    }

    let mut td_entries: Vec<(Vec<u8>, TermMeta)> = Vec::new();
    let mut sum_df = 0_u64;
    for (term, doc_map) in &terms {
        let mut posting_inputs = Vec::with_capacity(doc_map.len());
        let mut pos_inputs: Vec<(u32, Vec<PositionOccurrence>)> = Vec::with_capacity(doc_map.len());
        for (&doc_id, occs) in doc_map {
            let mut sorted = occs.clone();
            sorted.sort_by_key(|o| o.position);
            let tf = sorted.len() as u32;
            posting_inputs.push(PostingInput::new(doc_id, tf, norm_bytes[doc_id as usize]));
            pos_inputs.push((doc_id, sorted));
        }
        sum_df += posting_inputs.len() as u64;
        let p_meta = postings_writer
            .write_term(&posting_inputs, true)
            .expect("write_term postings");
        let pos_meta = positions_writer
            .write_term(
                IndexOptions::Positions,
                pos_inputs.iter().map(|(d, v)| (*d, v.as_slice())),
            )
            .expect("write_term positions");
        let term_meta = TermMeta::from(&p_meta)
            .with_positions_meta(&pos_meta)
            .expect("with_positions_meta");
        td_entries.push((term.as_bytes().to_vec(), term_meta));
    }

    td_writer
        .write_field(
            field_id.as_u32(),
            u64::from(doc_count_total),
            td_entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .expect("write_field");
    norms_writer
        .add_field(field_id, norm_bytes)
        .expect("add_field norms");

    FieldBm25Stats {
        field_id: field_id.as_u32(),
        doc_count,
        sum_total_term_freq: sum_ttf,
        sum_doc_freq: sum_df,
    }
}

struct StaticDls(Arc<FixedBitset>);

impl DlsBitsetProvider for StaticDls {
    fn dls_bitset(
        &self,
        _segment_ulid: SegmentUlid,
        _sec: &SecurityContext,
    ) -> Option<Arc<FixedBitset>> {
        Some(Arc::clone(&self.0))
    }
}

fn build_test_segment() -> QsegSegmentReader {
    build_test_segment_with_dls(None)
}

fn build_test_segment_with_dls(dls: Option<Arc<FixedBitset>>) -> QsegSegmentReader {
    let titles = [
        "Rust search engine",
        "OpenSearch Lucene guide",
        "Distributed raft store",
    ];
    let title_v2 = [
        "vector hnsw index",
        "query string parser",
        "secret token leak",
    ];
    let bodies = [
        "fast safe systems programming",
        "full text inverted index",
        "consensus replication protocol",
    ];
    let secrets = ["classifiedalpha", "classifiedbeta", "classifiedgamma"];

    let ulid = ulid_from_seed(44);
    let mut qseg = QsegWriter::new(ulid, 3).expect("QsegWriter::new");

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 0,
                name: "title".to_owned(),
                field_type: "text".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: true,
                has_positions: true,
                has_offsets: false,
                analyzer: Some("standard".to_owned()),
                similarity: Some("BM25".to_owned()),
            },
            FieldInfoEntry {
                field_id: 1,
                name: "title1".to_owned(),
                field_type: "text".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: true,
                has_positions: true,
                has_offsets: false,
                analyzer: Some("standard".to_owned()),
                similarity: Some("BM25".to_owned()),
            },
            FieldInfoEntry {
                field_id: 2,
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
                similarity: Some("BM25".to_owned()),
            },
            FieldInfoEntry {
                field_id: 3,
                name: "secret".to_owned(),
                field_type: "text".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: true,
                has_positions: true,
                has_offsets: false,
                analyzer: Some("standard".to_owned()),
                similarity: Some("BM25".to_owned()),
            },
        ],
    };
    qseg.add_field_infos(&field_infos).expect("add_field_infos");

    let mut postings_writer = PostingsSectionWriter::new();
    let mut positions_writer = PositionsSectionWriter::new();
    let mut td_writer = TermDictSectionWriter::new();
    let mut norms_writer = NormsWriter::new(3).expect("NormsWriter::new");

    let bm25_stats = vec![
        add_text_field(
            FieldId::new(0),
            &titles,
            &mut postings_writer,
            &mut positions_writer,
            &mut td_writer,
            &mut norms_writer,
        ),
        add_text_field(
            FieldId::new(1),
            &title_v2,
            &mut postings_writer,
            &mut positions_writer,
            &mut td_writer,
            &mut norms_writer,
        ),
        add_text_field(
            FieldId::new(2),
            &bodies,
            &mut postings_writer,
            &mut positions_writer,
            &mut td_writer,
            &mut norms_writer,
        ),
        add_text_field(
            FieldId::new(3),
            &secrets,
            &mut postings_writer,
            &mut positions_writer,
            &mut td_writer,
            &mut norms_writer,
        ),
    ];

    let (td_bytes, _) = td_writer.finish().expect("td finish");
    let postings_bytes = postings_writer.finish();
    let positions_bytes = positions_writer.finish().expect("positions finish");

    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("add td");
    qseg.add_section(SectionKind::Postings, postings_bytes)
        .expect("add postings");
    qseg.add_section(SectionKind::PositionsOffsets, positions_bytes)
        .expect("add positions");
    norms_writer.finish_into_qseg(&mut qseg).expect("add norms");
    qseg.set_field_stats(bm25_stats);

    let (bytes, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));
    let provider: Option<Arc<dyn DlsBitsetProvider>> =
        dls.map(|bits| Arc::new(StaticDls(bits)) as Arc<dyn DlsBitsetProvider>);
    QsegSegmentReader::from_qseg(reader, None, provider).expect("from_qseg")
}

// ============================================================================
// 1. DSL SAX parsing (all OpenSearch 3.10.1 options)
// ============================================================================

#[test]
fn query_string_dsl_parses_all_options() {
    let json = r#"{
        "query_string": {
            "query": "(quick OR brown) AND fox",
            "default_field": "body",
            "fields": ["title^3", "body*"],
            "default_operator": "AND",
            "type": "most_fields",
            "tie_breaker": 0.3,
            "analyzer": "standard",
            "allow_leading_wildcard": false,
            "analyze_wildcard": true,
            "auto_generate_synonyms_phrase_query": false,
            "boost": 2.5,
            "enable_position_increments": false,
            "fuzziness": "1",
            "fuzzy_max_expansions": 25,
            "fuzzy_prefix_length": 2,
            "fuzzy_transpositions": false,
            "lenient": true,
            "max_determinized_states": 5000,
            "minimum_should_match": "75%",
            "phrase_slop": 2,
            "quote_analyzer": "keyword",
            "quote_field_suffix": ".exact",
            "rewrite": "constant_score_boolean",
            "time_zone": "UTC",
            "_name": "qs_test"
        }
    }"#;
    let q = parse_query_dsl(json).expect("parse query_string DSL");
    let Query::QueryString(qs) = q else {
        panic!("expected Query::QueryString, got {q:?}");
    };
    assert_eq!(qs.query, "(quick OR brown) AND fox");
    assert_eq!(qs.default_field.as_deref(), Some("body"));
    assert_eq!(qs.fields, vec!["title^3", "body*"]);
    assert_eq!(qs.default_operator, MatchOperator::And);
    assert_eq!(qs.query_type, MultiMatchType::MostFields);
    assert!((qs.tie_breaker - 0.3).abs() < 1e-6);
    assert_eq!(qs.analyzer.as_deref(), Some("standard"));
    assert!(!qs.allow_leading_wildcard);
    assert!(qs.analyze_wildcard);
    assert!(!qs.auto_generate_synonyms_phrase_query);
    assert!((qs.boost - 2.5).abs() < 1e-6);
    assert!(!qs.enable_position_increments);
    assert_eq!(qs.fuzziness, Fuzziness::EditDistance(1));
    assert_eq!(qs.fuzzy_max_expansions, 25);
    assert_eq!(qs.fuzzy_prefix_length, 2);
    assert!(!qs.fuzzy_transpositions);
    assert_eq!(qs.lenient, Some(true));
    assert_eq!(qs.max_determinized_states, 5000);
    assert!(qs.minimum_should_match.is_some());
    assert_eq!(qs.phrase_slop, 2);
    assert_eq!(qs.quote_analyzer.as_deref(), Some("keyword"));
    assert_eq!(qs.quote_field_suffix.as_deref(), Some(".exact"));
    assert_eq!(qs.rewrite, RewriteMode::ConstantScoreBoolean);
    assert_eq!(qs.time_zone.as_deref(), Some("UTC"));
    assert_eq!(qs.name.as_deref(), Some("qs_test"));
}

#[test]
fn simple_query_string_dsl_parses_all_options() {
    let json = r#"{
        "simple_query_string": {
            "query": "\"fried eggs\" +(eggplant | potato) -frittata",
            "fields": ["title^5", "body"],
            "default_operator": "AND",
            "analyzer": "standard",
            "analyze_wildcard": true,
            "auto_generate_synonyms_phrase_query": false,
            "flags": "AND|OR|NOT|PHRASE|PRECEDENCE|PREFIX|FUZZY|NEAR|SLOP|ESCAPE|WHITESPACE",
            "fuzzy_max_expansions": 30,
            "fuzzy_prefix_length": 1,
            "fuzzy_transpositions": false,
            "lenient": true,
            "minimum_should_match": 2,
            "quote_field_suffix": ".exact",
            "boost": 1.5,
            "_name": "sqs_test"
        }
    }"#;
    let q = parse_query_dsl(json).expect("parse simple_query_string DSL");
    let Query::SimpleQueryString(sqs) = q else {
        panic!("expected Query::SimpleQueryString, got {q:?}");
    };
    assert_eq!(sqs.fields, vec!["title^5", "body"]);
    assert_eq!(sqs.default_operator, MatchOperator::And);
    assert!(sqs.analyze_wildcard);
    assert!(!sqs.auto_generate_synonyms_phrase_query);
    assert_eq!(sqs.flags, SimpleQueryStringFlags::ALL);
    assert_eq!(sqs.fuzzy_max_expansions, 30);
    assert_eq!(sqs.fuzzy_prefix_length, 1);
    assert!(!sqs.fuzzy_transpositions);
    assert_eq!(sqs.lenient, Some(true));
    assert!(sqs.minimum_should_match.is_some());
    assert_eq!(sqs.quote_field_suffix.as_deref(), Some(".exact"));
    assert!((sqs.boost - 1.5).abs() < 1e-6);
    assert_eq!(sqs.name.as_deref(), Some("sqs_test"));
}

#[test]
fn dsl_rejects_missing_query_and_unknown_options() {
    assert!(matches!(
        parse_query_dsl(r#"{"query_string": {"default_field": "body"}}"#),
        Err(QuorixError::Parsing { .. })
    ));
    assert!(matches!(
        parse_query_dsl(r#"{"query_string": {"query": "a", "bogus": true}}"#),
        Err(QuorixError::Parsing { .. })
    ));
    assert!(matches!(
        parse_query_dsl(r#"{"simple_query_string": {"fields": ["body"]}}"#),
        Err(QuorixError::Parsing { .. })
    ));
    assert!(matches!(
        parse_query_dsl(r#"{"simple_query_string": {"query": "a", "flags": "INVALID"}}"#),
        Err(QuorixError::IllegalArgument { .. })
    ));
}

// ============================================================================
// 2. query_string full syntax matrix
// ============================================================================

fn default_qs_opts() -> QueryStringParseOptions {
    QueryStringParseOptions {
        default_fields: vec![ResolvedField {
            name: "body".to_owned(),
            boost: 1.0,
        }],
        visible_fields: vec![
            "title".to_owned(),
            "title1".to_owned(),
            "body".to_owned(),
            "age".to_owned(),
            "status".to_owned(),
        ],
        ..QueryStringParseOptions::default()
    }
}

#[test]
fn query_string_wildcard_is_lowercased_on_analyzed_fields_only() {
    let mut opts = default_qs_opts();
    opts.normalized_fields = vec!["body".to_owned()];
    match parse_query_string_expr("body:BA*", &opts).expect("parse") {
        Query::Wildcard(w) => assert_eq!(w.value, "ba*"),
        other => panic!("expected Wildcard, got {other:?}"),
    }
    match parse_query_string_expr("title:BA*", &opts).expect("parse") {
        Query::Wildcard(w) => assert_eq!(w.value, "BA*"),
        other => panic!("expected Wildcard, got {other:?}"),
    }
}

#[test]
fn query_string_boolean_groups_and_prefixes() {
    let opts = default_qs_opts();
    let q = parse_query_string_expr("(+alpha -beta) AND (title:rust || body:search)", &opts)
        .expect("parse bool");
    assert!(matches!(q, Query::Bool(_)));

    let q_and = parse_query_string_expr("alpha && beta", &opts).expect("parse &&");
    match q_and {
        Query::Bool(b) => assert_eq!(b.must.len(), 2),
        other => panic!("expected Bool, got {other:?}"),
    }

    let q_not = parse_query_string_expr("!secret", &opts).expect("parse !");
    match q_not {
        Query::Bool(b) => assert_eq!(b.must_not.len(), 1),
        other => panic!("expected Bool, got {other:?}"),
    }

    let q_fg = parse_query_string_expr("title:(a OR b)^2.5", &opts).expect("parse field group");
    assert!((q_fg.boost() - 2.5).abs() < 1e-6);

    let q_wild_field =
        parse_query_string_expr("title*:(rust AND engine)", &opts).expect("parse wildcard field");
    assert!(matches!(q_wild_field, Query::Bool(_)));
}

#[test]
fn query_string_ranges_and_comparisons() {
    let opts = default_qs_opts();
    let inc = parse_query_string_expr("age:[10 TO 20]", &opts).expect("inclusive range");
    match inc {
        Query::Range(r) => {
            assert_eq!(r.field, "age");
            assert_eq!(r.lower, RangeBound::Included(RangeValue::Int(10)));
            assert_eq!(r.upper, RangeBound::Included(RangeValue::Int(20)));
        }
        other => panic!("expected Range, got {other:?}"),
    }

    let exc = parse_query_string_expr("age:{10 TO 20}", &opts).expect("exclusive range");
    match exc {
        Query::Range(r) => {
            assert_eq!(r.lower, RangeBound::Excluded(RangeValue::Int(10)));
            assert_eq!(r.upper, RangeBound::Excluded(RangeValue::Int(20)));
        }
        other => panic!("expected Range, got {other:?}"),
    }

    let mixed = parse_query_string_expr("age:[10 TO 20}", &opts).expect("mixed range");
    match mixed {
        Query::Range(r) => {
            assert_eq!(r.lower, RangeBound::Included(RangeValue::Int(10)));
            assert_eq!(r.upper, RangeBound::Excluded(RangeValue::Int(20)));
        }
        other => panic!("expected Range, got {other:?}"),
    }

    let open = parse_query_string_expr("age:[10 TO *]", &opts).expect("open upper range");
    match open {
        Query::Range(r) => {
            assert_eq!(r.lower, RangeBound::Included(RangeValue::Int(10)));
            assert_eq!(r.upper, RangeBound::Unbounded);
        }
        other => panic!("expected Range, got {other:?}"),
    }

    for (expr, lo, hi) in [
        (
            "age:>10",
            RangeBound::Excluded(RangeValue::Int(10)),
            RangeBound::Unbounded,
        ),
        (
            "age:>=10",
            RangeBound::Included(RangeValue::Int(10)),
            RangeBound::Unbounded,
        ),
        (
            "age:<20",
            RangeBound::Unbounded,
            RangeBound::Excluded(RangeValue::Int(20)),
        ),
        (
            "age:<=20",
            RangeBound::Unbounded,
            RangeBound::Included(RangeValue::Int(20)),
        ),
    ] {
        let q = parse_query_string_expr(expr, &opts).expect(expr);
        match q {
            Query::Range(r) => {
                assert_eq!(r.lower, lo, "expr={expr}");
                assert_eq!(r.upper, hi, "expr={expr}");
            }
            other => panic!("expected Range for {expr}, got {other:?}"),
        }
    }
}

#[test]
fn quoted_phrases_search_the_suffixed_field_when_it_exists() {
    let mut opts = default_qs_opts();
    opts.quote_field_suffix = Some(".exact".to_owned());
    opts.visible_fields.push("title.exact".to_owned());
    for (text, field) in [
        ("title:\"quick brown\"", "title.exact"),
        ("status:\"quick brown\"", "status"),
    ] {
        match parse_query_string_expr(text, &opts).expect(text) {
            Query::MatchPhrase(phrase) => assert_eq!(phrase.field, field, "{text}"),
            other => panic!("expected MatchPhrase for {text}, got {other:?}"),
        }
    }
}

#[test]
fn query_string_phrase_regex_wildcard_fuzzy_exists_escapes() {
    let mut opts = default_qs_opts();
    opts.quote_field_suffix = Some(".exact".to_owned());

    let phrase = parse_query_string_expr(r#"title:"quick brown"~2^1.5"#, &opts).expect("phrase");
    match phrase {
        Query::MatchPhrase(p) => {
            assert_eq!(p.field, "title");
            assert_eq!(p.query, "quick brown");
            assert_eq!(p.slop, 2);
            assert!((p.boost - 1.5).abs() < 1e-6);
        }
        other => panic!("expected MatchPhrase, got {other:?}"),
    }

    let regex = parse_query_string_expr("title:/[a-z]+/", &opts).expect("regex");
    match regex {
        Query::Regexp(r) => assert_eq!(r.value, "[a-z]+"),
        other => panic!("expected Regexp, got {other:?}"),
    }

    let wild = parse_query_string_expr("title:foo*", &opts).expect("wildcard");
    match wild {
        Query::Wildcard(w) => assert_eq!(w.value, "foo*"),
        other => panic!("expected Wildcard, got {other:?}"),
    }

    let fuzzy = parse_query_string_expr("title:roam~1", &opts).expect("fuzzy");
    match fuzzy {
        Query::Fuzzy(f) => {
            assert_eq!(f.value, "roam");
            assert_eq!(f.fuzziness, Fuzziness::EditDistance(1));
        }
        other => panic!("expected Fuzzy, got {other:?}"),
    }

    let exists = parse_query_string_expr("_exists_:title", &opts).expect("exists");
    match exists {
        Query::Exists(e) => assert_eq!(e.field, "title"),
        other => panic!("expected Exists, got {other:?}"),
    }

    let escaped = parse_query_string_expr(r"title:a\+b\:c", &opts).expect("escaped");
    match escaped {
        Query::Match(m) => assert_eq!(m.query, "a+b:c"),
        other => panic!("expected Match, got {other:?}"),
    }

    opts.allow_leading_wildcard = false;
    assert!(matches!(
        parse_query_string_expr("title:*foo", &opts),
        Err(QuorixError::Parsing { .. })
    ));

    opts.allow_leading_wildcard = true;
    opts.analyze_wildcard = true;
    let aw = parse_query_string_expr("title:FOO*", &opts).expect("analyze_wildcard");
    match aw {
        Query::Wildcard(w) => {
            assert_eq!(w.value, "foo*");
            assert!(w.case_insensitive);
        }
        other => panic!("expected Wildcard, got {other:?}"),
    }
}

#[test]
fn query_string_invalid_syntax_returns_parsing_error() {
    let opts = default_qs_opts();
    let deep = format!("{}a{}", "(".repeat(80), ")".repeat(80));
    for bad in [
        "(a AND b",
        "a AND b)",
        "()",
        r#"title:"unclosed"#,
        "title:/unclosed",
        "age:[1 TO 2",
        "age:[1 2]",
        "a AND",
        "a OR",
        "+",
        "-",
        "title:foo^notanumber",
        deep.as_str(),
    ] {
        assert!(
            matches!(
                parse_query_string_expr(bad, &opts),
                Err(QuorixError::Parsing { .. })
            ),
            "expected Parsing error for {bad:?}"
        );
    }
}

// ============================================================================
// 3. Field wildcard expansion (*, ?) & fail-closed FLS + end-to-end execution
// ============================================================================

#[test]
fn wildcard_match_field_supports_star_and_question_utf8() {
    assert!(wildcard_match_field("title*", "title"));
    assert!(wildcard_match_field("title*", "title1"));
    assert!(wildcard_match_field("title?", "title1"));
    assert!(!wildcard_match_field("title?", "title"));
    assert!(wildcard_match_field("t?tle", "title"));
    assert!(wildcard_match_field("başlık?", "başlık1"));
}

#[test]
fn fls_hides_secret_field_from_wildcard_and_execution() {
    let seg = build_test_segment();
    let mut fls_sec = SecurityContext::unrestricted();
    fls_sec.fls = FlsPolicy::Exclude(vec!["secret".to_owned()]);
    let expanded =
        expand_query_string_fields(&["*".to_owned()], None, &[&seg], &fls_sec).expect("expand");
    assert!(expanded.iter().any(|f| f.name == "title"));
    assert!(expanded.iter().any(|f| f.name == "title1"));
    assert!(expanded.iter().any(|f| f.name == "body"));
    assert!(
        !expanded.iter().any(|f| f.name == "secret"),
        "FLS must hide secret field from wildcard expansion"
    );

    let analyzers = AnalyzerRegistry::with_builtins();
    let q_secret =
        parse_query_dsl(r#"{"query_string": {"query": "classifiedalpha", "fields": ["*"]}}"#)
            .expect("parse");
    let res = execute_query_on_segment(
        &q_secret,
        &seg,
        &fls_sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("exec");
    assert!(res.hits.is_empty(), "FLS must block hits from secret field");

    // Visible query works end-to-end.
    let q_visible = parse_query_dsl(r#"{"query_string": {"query": "title:rust AND body:safe"}}"#)
        .expect("parse");
    let res = execute_query_on_segment(
        &q_visible,
        &seg,
        &fls_sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("exec");
    assert_eq!(res.hits.len(), 1);
    assert_eq!(res.hits[0].doc_id, 0);

    // simple_query_string works end-to-end.
    let sqs = parse_query_dsl(
        r#"{"simple_query_string": {"query": "+rust -classifiedalpha", "fields": ["title*", "body"]}}"#,
    )
    .expect("parse sqs");
    let res_sqs = execute_query_on_segment(
        &sqs,
        &seg,
        &fls_sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("exec sqs");
    // OpenSearch 3.10.1 parity: under default OR operator, leading `+` is ignored and
    // standalone `-classifiedalpha` evaluates as `(+*:* -classifiedalpha)` per field, so all
    // 3 docs match with doc 0 ranked first.
    assert_eq!(res_sqs.hits.len(), 3);
    assert_eq!(res_sqs.hits[0].doc_id, 0);
    assert!(res_sqs.hits[0].score > res_sqs.hits[1].score);

    // `?` single-char wildcard expands to `title1` only.
    let expanded_q = expand_query_string_fields(&["title?".to_owned()], None, &[&seg], &fls_sec)
        .expect("expand title?");
    assert_eq!(expanded_q.len(), 1);
    assert_eq!(expanded_q[0].name, "title1");
}

#[test]
fn query_string_bare_star_matches_all_and_respects_fls_dls() {
    let mut allowed = FixedBitset::new_empty(3);
    allowed.set(1);
    let seg = build_test_segment_with_dls(Some(Arc::new(allowed)));
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted()
        .with_fls(FlsPolicy::Exclude(vec!["secret".to_owned()]))
        .with_dls(DlsFilter::Predicate {
            expr_hash: 1,
            raw_query_json: r#"{"term":{"title":"rust"}}"#.to_owned(),
            has_user_substitution: false,
        });

    let Query::QueryString(qs_bare) =
        parse_query_dsl(r#"{"query_string":{"query":"*"}}"#).expect("parse *")
    else {
        panic!("expected query_string");
    };
    let parsed_bare = parse_query_string(&qs_bare, &[&seg], &sec, &analyzers).expect("lower *");
    assert!(matches!(parsed_bare, Query::MatchAll(_)), "{parsed_bare:?}");
    let res = execute_query_on_segment(
        &parsed_bare,
        &seg,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("exec *");
    assert_eq!(res.hits.len(), 1);
    assert_eq!(res.hits[0].doc_id, 1);

    let Query::QueryString(qs_pair) =
        parse_query_dsl(r#"{"query_string":{"query":"*:*"}}"#).expect("parse *:*")
    else {
        panic!("expected query_string");
    };
    assert!(matches!(
        parse_query_string(&qs_pair, &[&seg], &sec, &analyzers).expect("lower *:*"),
        Query::MatchAll(_)
    ));

    // A prefix targeting an FLS-hidden field must fail closed to MatchNone, never MatchAll.
    let Query::QueryString(qs_hidden) =
        parse_query_dsl(r#"{"query_string":{"query":"secret:*"}}"#).expect("parse secret:*")
    else {
        panic!("expected query_string");
    };
    let parsed_hidden =
        parse_query_string(&qs_hidden, &[&seg], &sec, &analyzers).expect("lower secret:*");
    assert!(
        matches!(parsed_hidden, Query::MatchNone(_)),
        "{parsed_hidden:?}"
    );

    // Explicit `fields` keeps `Exists` semantics.
    let Query::QueryString(qs_explicit) =
        parse_query_dsl(r#"{"query_string":{"query":"*","fields":["body"]}}"#)
            .expect("parse explicit")
    else {
        panic!("expected query_string");
    };
    assert!(matches!(
        parse_query_string(&qs_explicit, &[&seg], &sec, &analyzers).expect("lower explicit"),
        Query::Exists(_)
    ));
}

// ============================================================================
// 4. simple_query_string flags matrix
// ============================================================================

#[test]
fn simple_query_string_flags_matrix() {
    for (spec, expected) in [
        ("NONE", SimpleQueryStringFlags::NONE),
        ("ALL", SimpleQueryStringFlags::ALL),
        ("AND", SimpleQueryStringFlags::AND),
        ("OR", SimpleQueryStringFlags::OR),
        ("NOT", SimpleQueryStringFlags::NOT),
        ("PREFIX", SimpleQueryStringFlags::PREFIX),
        ("PHRASE", SimpleQueryStringFlags::PHRASE),
        ("PRECEDENCE", SimpleQueryStringFlags::PRECEDENCE),
        ("ESCAPE", SimpleQueryStringFlags::ESCAPE),
        ("WHITESPACE", SimpleQueryStringFlags::WHITESPACE),
        ("FUZZY", SimpleQueryStringFlags::FUZZY),
        ("NEAR", SimpleQueryStringFlags::NEAR),
        ("SLOP", SimpleQueryStringFlags::SLOP),
        (
            "AND|OR|PREFIX",
            SimpleQueryStringFlags::AND
                .union(SimpleQueryStringFlags::OR)
                .union(SimpleQueryStringFlags::PREFIX),
        ),
    ] {
        assert_eq!(
            parse_simple_query_string_flags(spec).expect(spec),
            expected,
            "flag spec {spec}"
        );
    }

    let base = SimpleQueryStringParseOptions {
        default_fields: vec![ResolvedField {
            name: "body".to_owned(),
            boost: 1.0,
        }],
        ..SimpleQueryStringParseOptions::default()
    };

    // With NONE flags, operators are literal text.
    let none_opts = SimpleQueryStringParseOptions {
        flags: SimpleQueryStringFlags::NONE,
        ..base.clone()
    };
    let q_lit = parse_simple_query_string_infallible("+foo|bar -baz", &none_opts);
    match q_lit {
        Query::Match(m) => assert_eq!(m.query, "+foo|bar -baz"),
        other => panic!("expected literal Match with NONE flags, got {other:?}"),
    }

    // With PREFIX flag.
    let q_pref = parse_simple_query_string_infallible("pre*", &base);
    assert!(matches!(q_pref, Query::Prefix(_)));

    // With FUZZY flag.
    let q_fuz = parse_simple_query_string_infallible("roam~1", &base);
    assert!(matches!(q_fuz, Query::Fuzzy(_)));

    // With PHRASE + SLOP flags.
    let q_phr = parse_simple_query_string_infallible(r#""quick fox"~3"#, &base);
    match q_phr {
        Query::MatchPhrase(p) => {
            assert_eq!(p.query, "quick fox");
            assert_eq!(p.slop, 3);
        }
        other => panic!("expected MatchPhrase, got {other:?}"),
    }
}

// ============================================================================
// 5. Deterministic 100,000-input fuzz test for simple_query_string
// ============================================================================

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

#[test]
fn simple_query_string_fuzz_never_panics_or_errors() {
    #[cfg(miri)]
    const ITERS: usize = 500;
    #[cfg(not(miri))]
    const ITERS: usize = 100_000;

    const ALPHABET: &[char] = &[
        'a', 'b', 'Z', '0', '9', '+', '|', '-', '"', '(', ')', '\\', '*', '~', ' ', '\t', '\n',
        '\0', '\x01', '\x1f', ':', '^', '[', ']', '{', '}', '/', '!', '&', '?', 'İ', 'ı', 'ş',
        '🦀', '🔥', '\u{202E}', // RTL override
        '\u{0645}', // Arabic letter
    ];

    let opts = SimpleQueryStringParseOptions {
        default_fields: vec![
            ResolvedField {
                name: "title".to_owned(),
                boost: 2.0,
            },
            ResolvedField {
                name: "body".to_owned(),
                boost: 1.0,
            },
        ],
        flags: SimpleQueryStringFlags::ALL,
        ..SimpleQueryStringParseOptions::default()
    };

    let mut rng = XorShift64(0xDEAD_BEEF_CAFE_BABE);

    // Explicit pathological corner cases first.
    let edge_cases = [
        "",
        "\"\"\"",
        "\\",
        "\\\\\\\\",
        "((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((",
        "))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))",
        "+|-~*\"()\\",
        "\0\0\0\0",
        "~9999999999999999999999999",
        "\"unclosed \0 🦀 \u{202E} text",
    ];
    for case in edge_cases {
        let _ = parse_simple_query_string_infallible(case, &opts);
    }

    let mut buf = String::with_capacity(64);
    for _ in 0..ITERS {
        buf.clear();
        let len = (rng.next_u64() % 48) as usize;
        for _ in 0..len {
            let idx = (rng.next_u64() as usize) % ALPHABET.len();
            buf.push(ALPHABET[idx]);
        }
        let _ = parse_simple_query_string_infallible(&buf, &opts);
    }
}

// ---------------------------------------------------------------------------
// simple_query_string: operator tree built like Lucene `SimpleQueryParser`
// ---------------------------------------------------------------------------

fn sqs_opts(fields: &[&str]) -> SimpleQueryStringParseOptions {
    SimpleQueryStringParseOptions {
        default_fields: fields
            .iter()
            .map(|name| ResolvedField {
                name: (*name).to_owned(),
                boost: 1.0,
            })
            .collect(),
        ..SimpleQueryStringParseOptions::default()
    }
}

#[test]
fn sqs_infix_plus_nests_and_negation_stays_optional() {
    // `fox + quick -lazy` is `[(+fox +quick), (*:* -lazy)]` with both top clauses optional.
    let q = parse_simple_query_string_infallible("fox + quick -lazy", &sqs_opts(&["t"]));
    let Query::Bool(top) = q else {
        panic!("expected top-level bool")
    };
    assert!(top.must.is_empty() && top.must_not.is_empty());
    assert_eq!(top.should.len(), 2);
    let Query::Bool(and_node) = &top.should[0] else {
        panic!("expected nested AND node")
    };
    assert_eq!(and_node.must.len(), 2);
    assert!(and_node.should.is_empty());
    let Query::Bool(negation) = &top.should[1] else {
        panic!("expected negation wrapper")
    };
    assert_eq!(negation.must_not.len(), 1);
}

#[test]
fn sqs_negation_must_directly_precede_its_term() {
    // `- fox`: the whitespace resets the negation, so `fox` is a plain term.
    let q = parse_simple_query_string_infallible("- fox", &sqs_opts(&["t"]));
    assert!(matches!(q, Query::Match(_)));
}

#[test]
fn sqs_multi_field_terms_sum_and_phrases_take_the_best_field() {
    let term = parse_simple_query_string_infallible("quick", &sqs_opts(&["title", "body"]));
    let Query::Bool(sum) = term else {
        panic!("expected sum across fields")
    };
    assert_eq!(sum.should.len(), 2);
    let phrase =
        parse_simple_query_string_infallible("\"brown fox\"", &sqs_opts(&["title", "body"]));
    let Query::DisMax(best) = phrase else {
        panic!("expected dis_max across fields")
    };
    assert!(best.tie_breaker.abs() < f32::EPSILON);
}

#[test]
fn sqs_unmatched_open_parenthesis_is_ignored() {
    let q = parse_simple_query_string_infallible("(fox", &sqs_opts(&["t"]));
    assert!(matches!(q, Query::Match(_)));
}

#[test]
fn range_bounds_round_partial_dates_by_the_side_they_exclude() {
    let bounds = |body: &str| match parse_query_dsl(body).expect("range") {
        Query::Range(q) => (q.lower, q.upper),
        other => panic!("not a range: {other:?}"),
    };
    let feb_start = 1_612_137_600_000_i64;
    let (lower, upper) = bounds(r#"{"range":{"dt":{"gte":"2021-02","lte":"2021-02"}}}"#);
    assert_eq!(
        lower,
        RangeBound::Included(RangeValue::DateMillis(feb_start))
    );
    // The rounded-up edge keeps its text: `date_nanos` fields need the digits below the
    // millisecond, so the field type resolves it.
    let text = || RangeValue::Keyword("2021-02".to_owned());
    assert_eq!(upper, RangeBound::Included(text()));
    let (lower, upper) = bounds(r#"{"range":{"dt":{"gt":"2021-02","lt":"2021-02"}}}"#);
    assert_eq!(lower, RangeBound::Excluded(text()));
    assert_eq!(
        upper,
        RangeBound::Excluded(RangeValue::DateMillis(feb_start))
    );
    let (lower, _) = bounds(r#"{"range":{"dt":{"gte":"2021-02||/M"}}}"#);
    assert_eq!(
        lower,
        RangeBound::Included(RangeValue::DateMillis(feb_start))
    );
    let (lower, upper) = bounds(r#"{"range":{"bo":{"gte":true,"lte":"true"}}}"#);
    assert_eq!(
        lower,
        RangeBound::Included(RangeValue::Keyword("true".to_owned()))
    );
    assert_eq!(
        upper,
        RangeBound::Included(RangeValue::Keyword("true".to_owned()))
    );
    let (lower, _) = bounds(r#"{"range":{"dn":{"gte":"2024-01-05T00:00:00.000000004Z"}}}"#);
    assert_eq!(
        lower,
        RangeBound::Included(RangeValue::Keyword(
            "2024-01-05T00:00:00.000000004Z".to_owned()
        ))
    );
}

#[test]
fn leading_plus_and_minus_mark_the_first_clause() {
    let opts = QueryStringParseOptions::default();
    let must = |q: &str| match parse_query_string_expr(q, &opts).expect("parse") {
        Query::Bool(b) => (b.must.len(), b.should.len(), b.must_not.len()),
        other => panic!("not a bool: {other:?}"),
    };
    assert_eq!(must("+quick +fox"), (2, 0, 0));
    assert_eq!(must("-fox quick"), (0, 1, 1));
    assert_eq!(must("+quick fox"), (1, 1, 0));
}

#[test]
fn simple_query_string_alternating_operators_stay_bounded() {
    fn bool_depth(q: &Query) -> usize {
        match q {
            Query::Bool(b) => {
                let child = b
                    .must
                    .iter()
                    .chain(&b.should)
                    .chain(&b.must_not)
                    .map(bool_depth)
                    .max()
                    .unwrap_or(0);
                child + 1
            }
            _ => 0,
        }
    }
    let expr = "a + b | ".repeat(1_000) + "c";
    let opts = SimpleQueryStringParseOptions {
        default_fields: vec![ResolvedField {
            name: "t".to_owned(),
            boost: 1.0,
        }],
        ..SimpleQueryStringParseOptions::default()
    };
    let q = parse_simple_query_string_infallible(&expr, &opts);
    assert!(
        bool_depth(&q) <= quorix_query::MAX_QUERY_STRING_DEPTH + 2,
        "tree depth exceeded bound: {}",
        bool_depth(&q)
    );
}

#[test]
fn query_string_wildcard_preserves_turkish_and_asciifolding() {
    use quorix_analysis::{Analyzer, AsciiFoldingFilter, IcuLowercaseFilter, StandardTokenizer};
    use quorix_query::QueryStringQuery;

    let mut analyzers = AnalyzerRegistry::with_builtins();
    let tr = Analyzer::builder(StandardTokenizer::new())
        .token_filter(IcuLowercaseFilter::turkish())
        .build();
    analyzers.register_analyzer("tr_custom", Arc::new(tr));
    let tr_ascii = Analyzer::builder(StandardTokenizer::new())
        .token_filter(IcuLowercaseFilter::turkish())
        .token_filter(AsciiFoldingFilter::new())
        .build();
    analyzers.register_analyzer("tr_ascii", Arc::new(tr_ascii));

    let mut qseg = QsegWriter::new(ulid_from_seed(999), 1).expect("writer");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 0,
                name: "tr_body".to_owned(),
                field_type: "text".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: true,
                has_positions: true,
                has_offsets: false,
                analyzer: Some("tr_custom".to_owned()),
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 1,
                name: "tr_ascii".to_owned(),
                field_type: "text".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: true,
                has_positions: true,
                has_offsets: false,
                analyzer: Some("tr_ascii".to_owned()),
                similarity: None,
            },
        ],
    })
    .expect("field infos");
    let (bytes, _) = qseg.into_bytes().expect("bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open"));
    let seg = QsegSegmentReader::from_qseg(reader, None, None).expect("seg");
    let sec = SecurityContext::unrestricted();

    for (field, expr, expected) in [
        ("tr_body", "\u{0130}ST*", "ist*"),
        ("tr_body", "I\u{015e}*", "\u{0131}\u{015f}*"),
        ("tr_ascii", "\u{015e}\u{0130}R*", "sir*"),
    ] {
        let qs = QueryStringQuery {
            default_field: Some(field.to_owned()),
            ..QueryStringQuery::new(expr)
        };
        let lowered = parse_query_string(&qs, &[&seg], &sec, &analyzers).expect("parse");
        match lowered {
            Query::Wildcard(w) => assert_eq!(w.value, expected, "{field} {expr}"),
            other => panic!("expected Wildcard for {field} {expr}, got {other:?}"),
        }
    }
}
