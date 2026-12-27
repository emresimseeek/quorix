//! Comprehensive integration tests for automaton term queries:
//! `terms_set`, `wildcard`, `regexp` (Lucene DFA), and `fuzzy` (Levenshtein / Damerau-Levenshtein)
//! queries, rewrite modes, pathological DFA rejection, CBO integration, and FLS/DLS fail-closed
//! enforcement.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{
    DlsFilter, FieldId, FixedBitset, FlsPolicy, QuorixError, SecurityContext, SegmentUlid,
};
use quorix_index::{
    DlsBitsetProvider, DocValuesSectionWriter, FieldBm25Stats, FieldInfoEntry, FieldInfosProto,
    NormsWriter, PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader, QsegWriter,
    SectionKind, TermDictSectionWriter, TermMeta, extract_wildcard_trigrams, int_to_byte4,
};
use quorix_query::{
    Fuzziness, Query, QueryExecOptions, RegexpFlags, RewriteMode, StaticQueryCostStats, TermValue,
    estimate_cost, execute_query_on_segment, execute_query_on_shard, optimize_query,
    parse_query_dsl,
};

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

struct TestDoc {
    tags: Vec<&'static str>,
    required_matches: Option<i64>,
    code: &'static str,
    raw_path: &'static str,
}

fn build_test_segment(docs: &[TestDoc]) -> QsegSegmentReader {
    build_test_segment_with_dls(docs, None)
}

struct StaticDlsProvider(Arc<FixedBitset>);

impl DlsBitsetProvider for StaticDlsProvider {
    fn dls_bitset(
        &self,
        _segment_ulid: SegmentUlid,
        _sec: &SecurityContext,
    ) -> Option<Arc<FixedBitset>> {
        Some(Arc::clone(&self.0))
    }
}

fn build_test_segment_with_dls(
    docs: &[TestDoc],
    dls: Option<Arc<FixedBitset>>,
) -> QsegSegmentReader {
    let doc_count = docs.len() as u32;
    // Term statistics are cached by segment, so every segment needs an id of its own.
    static NEXT_SEGMENT: AtomicU64 = AtomicU64::new(41_001);
    let ulid = ulid_from_seed(NEXT_SEGMENT.fetch_add(1, Ordering::Relaxed));
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("QsegWriter::new");

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "tags".to_owned(),
                field_type: "keyword".to_owned(),
                multi_valued: true,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: true,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: Some("BM25".to_owned()),
            },
            FieldInfoEntry {
                field_id: 2,
                name: "required_matches".to_owned(),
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
            FieldInfoEntry {
                field_id: 3,
                name: "code".to_owned(),
                field_type: "keyword".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: true,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: Some("BM25".to_owned()),
            },
            FieldInfoEntry {
                field_id: 4,
                name: "raw_path".to_owned(),
                field_type: "wildcard".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: true,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: Some("BM25".to_owned()),
            },
        ],
    };
    qseg.add_field_infos(&field_infos).expect("add_field_infos");

    let mut postings_writer = PostingsSectionWriter::new();
    let mut td_writer = TermDictSectionWriter::new();
    let mut dv_writer = DocValuesSectionWriter::new(doc_count).expect("dv_writer");
    let mut norms_writer = NormsWriter::new(doc_count).expect("norms_writer");

    let mut tags_terms: BTreeMap<&str, BTreeMap<u32, u32>> = BTreeMap::new();
    let mut tags_norms = Vec::with_capacity(docs.len());
    let mut tags_sum_ttf = 0_u64;
    let mut tags_doc_count = 0_u64;

    let mut req_vals: Vec<Option<i64>> = Vec::with_capacity(docs.len());

    let mut code_terms: BTreeMap<&str, Vec<u32>> = BTreeMap::new();
    let mut code_norms = Vec::with_capacity(docs.len());

    let mut path_terms: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    let mut path_norms = Vec::with_capacity(docs.len());

    for (doc_id, doc) in docs.iter().enumerate() {
        let doc_id = doc_id as u32;
        if !doc.tags.is_empty() {
            tags_doc_count += 1;
        }
        let dl = doc.tags.len().max(1) as u32;
        tags_norms.push(int_to_byte4(dl));
        tags_sum_ttf += doc.tags.len() as u64;
        for &t in &doc.tags {
            *tags_terms.entry(t).or_default().entry(doc_id).or_default() += 1;
        }

        req_vals.push(doc.required_matches);

        code_terms.entry(doc.code).or_default().push(doc_id);
        code_norms.push(int_to_byte4(1));

        // Index both the exact value and extracted 3-grams for `wildcard` field type.
        path_terms
            .entry(doc.raw_path.to_owned())
            .or_default()
            .push(doc_id);
        for gram in extract_wildcard_trigrams(doc.raw_path) {
            if gram != doc.raw_path {
                path_terms.entry(gram).or_default().push(doc_id);
            }
        }
        path_norms.push(int_to_byte4(1));
    }

    // Field 1: tags
    let mut tags_entries = Vec::with_capacity(tags_terms.len());
    let mut tags_sum_df = 0_u64;
    for (term, per_doc) in &tags_terms {
        let inputs: Vec<PostingInput> = per_doc
            .iter()
            .map(|(&d, &tf)| PostingInput::new(d, tf, tags_norms[d as usize]))
            .collect();
        tags_sum_df += inputs.len() as u64;
        let p_meta = postings_writer
            .write_term(&inputs, true)
            .expect("write_term tags");
        tags_entries.push((term.as_bytes().to_vec(), TermMeta::from(&p_meta)));
    }
    td_writer
        .write_field(
            1,
            u64::from(doc_count),
            tags_entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .expect("write_field tags");

    // Field 2: required_matches DocValues
    dv_writer
        .add_i64_column(FieldId::new(2), &req_vals)
        .expect("dv required_matches");

    // Field 3: code
    let mut code_entries = Vec::with_capacity(code_terms.len());
    for (term, doc_ids) in &code_terms {
        let inputs: Vec<PostingInput> = doc_ids
            .iter()
            .map(|&d| PostingInput::new(d, 1, code_norms[d as usize]))
            .collect();
        let p_meta = postings_writer
            .write_term(&inputs, true)
            .expect("write_term code");
        code_entries.push((term.as_bytes().to_vec(), TermMeta::from(&p_meta)));
    }
    td_writer
        .write_field(
            3,
            u64::from(doc_count),
            code_entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .expect("write_field code");

    // Field 4: raw_path (wildcard)
    let mut path_entries = Vec::with_capacity(path_terms.len());
    for (term, doc_ids) in &path_terms {
        let mut sorted = doc_ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        let inputs: Vec<PostingInput> = sorted
            .iter()
            .map(|&d| PostingInput::new(d, 1, path_norms[d as usize]))
            .collect();
        let p_meta = postings_writer
            .write_term(&inputs, true)
            .expect("write_term raw_path");
        path_entries.push((term.as_bytes().to_vec(), TermMeta::from(&p_meta)));
    }
    td_writer
        .write_field(
            4,
            u64::from(doc_count),
            path_entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .expect("write_field raw_path");

    norms_writer
        .add_field(FieldId::new(1), tags_norms)
        .expect("norms tags");
    norms_writer
        .add_field(FieldId::new(3), code_norms)
        .expect("norms code");
    norms_writer
        .add_field(FieldId::new(4), path_norms)
        .expect("norms raw_path");

    let (td_bytes, _) = td_writer.finish().expect("td");
    let postings_bytes = postings_writer.finish();
    let (dv_bytes, _) = dv_writer.finish().expect("doc_values");

    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("add td");
    qseg.add_section(SectionKind::Postings, postings_bytes)
        .expect("add postings");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");
    norms_writer.finish_into_qseg(&mut qseg).expect("add norms");

    qseg.set_field_stats(vec![
        FieldBm25Stats {
            field_id: 1,
            doc_count: tags_doc_count,
            sum_doc_freq: tags_sum_df,
            sum_total_term_freq: tags_sum_ttf,
        },
        FieldBm25Stats {
            field_id: 3,
            doc_count: u64::from(doc_count),
            sum_doc_freq: u64::from(doc_count),
            sum_total_term_freq: u64::from(doc_count),
        },
        FieldBm25Stats {
            field_id: 4,
            doc_count: u64::from(doc_count),
            sum_doc_freq: u64::from(doc_count),
            sum_total_term_freq: u64::from(doc_count),
        },
    ]);
    let (qseg_bytes, _) = qseg.into_bytes().expect("into_bytes");
    let qseg_reader = Arc::new(QsegReader::open_bytes(qseg_bytes).expect("open_bytes"));
    let dls_provider = dls.map(|b| Arc::new(StaticDlsProvider(b)) as Arc<dyn DlsBitsetProvider>);
    QsegSegmentReader::from_qseg(qseg_reader, None, dls_provider).expect("from_qseg")
}

fn sample_docs() -> Vec<TestDoc> {
    vec![
        TestDoc {
            tags: vec!["rust", "search", "fast"],
            required_matches: Some(2),
            code: "item-10",
            raw_path: "/var/log/nginx/access.log",
        },
        TestDoc {
            tags: vec!["rust", "java"],
            required_matches: Some(2),
            code: "item-100",
            raw_path: "/var/log/nginx/error.log",
        },
        TestDoc {
            tags: vec!["search", "vector"],
            required_matches: Some(1),
            code: "item-42",
            raw_path: "/etc/quorix/quorix.yml",
        },
        TestDoc {
            tags: vec!["go", "cloud"],
            required_matches: Some(1),
            code: "alpha-beta",
            raw_path: "/home/user/a*b?c.txt",
        },
        TestDoc {
            tags: vec!["rust", "search"],
            required_matches: None,
            code: "ab",
            raw_path: "/tmp/file1.tmp",
        },
        TestDoc {
            tags: vec!["rust", "search"],
            required_matches: Some(2),
            code: "ba",
            raw_path: "/tmp/FILE2.TMP",
        },
        TestDoc {
            tags: vec!["rust", "search", "vector"],
            required_matches: Some(3),
            code: "barfoobaz",
            raw_path: "/opt/app/service.rs",
        },
        TestDoc {
            tags: vec!["rust", "cloud"],
            required_matches: Some(2),
            code: "foobazbar",
            raw_path: "/opt/app/handler.rs",
        },
    ]
}

fn hit_doc_ids(res: &quorix_query::QueryExecutionResult) -> Vec<u32> {
    let mut ids: Vec<u32> = res.hits.iter().map(|h| h.doc_id).collect();
    ids.sort_unstable();
    ids
}

#[test]
fn terms_set_with_minimum_should_match_field() {
    let seg = build_test_segment(&sample_docs());
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();

    // Note duplicate "rust" in terms list — it counts twice, as in Lucene's CoveringQuery.
    let dsl = r#"{
        "terms_set": {
            "tags": {
                "terms": ["rust", "rust", "search", "vector"],
                "minimum_should_match_field": "required_matches",
                "boost": 1.5,
                "_name": "ts_test"
            }
        }
    }"#;
    let query = parse_query_dsl(dsl).expect("parse terms_set");
    let res = execute_query_on_segment(&query, &seg, &sec, &analyzers, QueryExecOptions::default())
        .expect("exec terms_set");

    // Doc 0: matches {rust, search} (2 >= 2) -> HIT
    // Doc 1: matches {rust} twice (2 >= 2) -> HIT
    // Doc 2: matches {search, vector} (2 >= 1) -> HIT
    // Doc 3: matches {} (0 < 1) -> MISS
    // Doc 4: required_matches = None -> MISS
    // Doc 5: matches {rust, search} (2 >= 2) -> HIT
    // Doc 6: matches {rust, search, vector} (3 >= 3) -> HIT
    // Doc 7: matches {rust} twice (2 >= 2) -> HIT
    assert_eq!(hit_doc_ids(&res), vec![0, 1, 2, 5, 6, 7]);
    // Doc 6 matched 3 terms, should outscore doc 0/5 which matched 2 terms.
    assert_eq!(res.hits[0].doc_id, 6);
    assert!(res.hits[0].score > res.hits[1].score);
}

#[test]
fn terms_set_runs_the_script_for_every_document() {
    let seg = build_test_segment(&sample_docs());
    let ids = |script: &str| {
        let query = parse_query_dsl(&format!(
            r#"{{"terms_set":{{"tags":{{"terms":["rust","search","vector"],"minimum_should_match_script":{{"source":"{script}"}}}}}}}}"#
        ))
        .expect("parse terms_set");
        let res = execute_query_on_segment(
            &query,
            &seg,
            &SecurityContext::unrestricted(),
            &AnalyzerRegistry::with_builtins(),
            QueryExecOptions::default(),
        )
        .expect("exec terms_set");
        hit_doc_ids(&res)
    };
    assert_eq!(ids("params.num_terms"), vec![6]);
    assert_eq!(ids("params.num_terms - 1"), vec![0, 2, 4, 5, 6]);
    // A count below one still needs one match.
    assert_eq!(ids("0"), vec![0, 1, 2, 4, 5, 6, 7]);
}

fn one_code(code: &'static str) -> TestDoc {
    TestDoc {
        tags: Vec::new(),
        required_matches: None,
        code,
        raw_path: "/",
    }
}

#[test]
fn best_terms_are_chosen_over_all_segments() {
    // The first segment alone would keep "abd" and "abe".
    let first = build_test_segment(&[one_code("abd"), one_code("abe"), one_code("zz")]);
    let second = build_test_segment(&[one_code("abc"), one_code("abd"), one_code("zz")]);
    let run = |dsl: &str| {
        execute_query_on_shard(
            &parse_query_dsl(dsl).expect("parse"),
            &[&first, &second],
            &SecurityContext::unrestricted(),
            &AnalyzerRegistry::with_builtins(),
            QueryExecOptions::default(),
        )
        .expect("exec")
        .hits
    };
    let hits = run(r#"{"prefix":{"code":{"value":"ab","rewrite":"top_terms_2"}}}"#);
    assert_eq!(hits.len(), 3, "abc once and abd twice");
    // "abc" is in one document of the shard and "abd" in two.
    assert!(hits[0].score > hits[1].score);
    assert_eq!(hits[1].score, hits[2].score);

    // Blended frequencies score both terms alike.
    let hits = run(r#"{"prefix":{"code":{"value":"ab","rewrite":"top_terms_blended_freqs_2"}}}"#);
    assert_eq!(hits.len(), 3);
    assert_eq!(hits[0].score, hits[2].score);

    assert_eq!(run(r#"{"prefix":{"code":"ab"}}"#).len(), 4);
    assert!(parse_query_dsl(r#"{"prefix":{"code":{"value":"ab","rewrite":"nope"}}}"#).is_err());
}

#[test]
fn only_excluding_clauses_match_nothing_without_adjust_pure_negative() {
    let seg = build_test_segment(&sample_docs());
    let count = |adjust: bool| {
        let query = parse_query_dsl(&format!(
            r#"{{"bool":{{"must_not":[{{"term":{{"tags":"rust"}}}}],"adjust_pure_negative":{adjust}}}}}"#
        ))
        .expect("parse");
        execute_query_on_segment(
            &query,
            &seg,
            &SecurityContext::unrestricted(),
            &AnalyzerRegistry::with_builtins(),
            QueryExecOptions::default(),
        )
        .expect("exec")
        .hits
        .len()
    };
    assert_eq!(count(true), 2);
    assert_eq!(count(false), 0);
}

#[test]
fn wildcard_escapes_case_insensitive_and_trigram_fast_path() {
    let seg = build_test_segment(&sample_docs());
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();

    // Shorthand leading-literal prefix wildcard.
    let q1 = parse_query_dsl(r#"{ "wildcard": { "code": "item-*" } }"#).unwrap();
    let r1 =
        execute_query_on_segment(&q1, &seg, &sec, &analyzers, QueryExecOptions::default()).unwrap();
    assert_eq!(hit_doc_ids(&r1), vec![0, 1, 2]);
    assert!((r1.hits[0].score - 1.0).abs() < 1e-6);

    // Escaped wildcard literals on `wildcard` field type.
    let q2 = parse_query_dsl(r#"{ "wildcard": { "raw_path": { "wildcard": "*a\\*b\\?c*" } } }"#)
        .unwrap();
    let r2 =
        execute_query_on_segment(&q2, &seg, &sec, &analyzers, QueryExecOptions::default()).unwrap();
    assert_eq!(hit_doc_ids(&r2), vec![3]);

    // Case-insensitive match on `wildcard` field type.
    let q3 = parse_query_dsl(
        r#"{ "wildcard": { "raw_path": { "value": "/tmp/file?.tmp", "case_insensitive": true, "boost": 2.5 } } }"#,
    )
    .unwrap();
    let r3 =
        execute_query_on_segment(&q3, &seg, &sec, &analyzers, QueryExecOptions::default()).unwrap();
    assert_eq!(hit_doc_ids(&r3), vec![4, 5]);
    assert!((r3.hits[0].score - 2.5).abs() < 1e-6);

    // Substring trigram fast-path on `wildcard` field type.
    let q4 = parse_query_dsl(r#"{ "wildcard": { "raw_path": "*nginx*" } }"#).unwrap();
    let r4 =
        execute_query_on_segment(&q4, &seg, &sec, &analyzers, QueryExecOptions::default()).unwrap();
    assert_eq!(hit_doc_ids(&r4), vec![0, 1]);
}

#[test]
fn regexp_lucene_syntax_intervals_intersection_complement() {
    let seg = build_test_segment(&sample_docs());
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();

    // Interval <10-99> anchored full-term match (excludes item-100!).
    let q_int = parse_query_dsl(
        r#"{ "regexp": { "code": { "value": "item-<10-99>", "flags": "INTERVAL" } } }"#,
    )
    .unwrap();
    let r_int =
        execute_query_on_segment(&q_int, &seg, &sec, &analyzers, QueryExecOptions::default())
            .unwrap();
    assert_eq!(hit_doc_ids(&r_int), vec![0, 2]);

    // Intersection & anystring.
    let q_and = parse_query_dsl(
        r#"{ "regexp": { "code": { "value": "[a-z]+&@foo@", "flags": "INTERSECTION|ANYSTRING" } } }"#,
    )
    .unwrap();
    let r_and =
        execute_query_on_segment(&q_and, &seg, &sec, &analyzers, QueryExecOptions::default())
            .unwrap();
    assert_eq!(hit_doc_ids(&r_and), vec![6, 7]);

    // Complement.
    let q_comp = parse_query_dsl(
        r#"{ "regexp": { "code": { "value": "~(item-.*|ab|ba|alpha-beta|foobazbar)", "flags": "COMPLEMENT" } } }"#,
    )
    .unwrap();
    let r_comp =
        execute_query_on_segment(&q_comp, &seg, &sec, &analyzers, QueryExecOptions::default())
            .unwrap();
    assert_eq!(hit_doc_ids(&r_comp), vec![6]);

    // Parse check for flags bitmask.
    assert_eq!(
        RegexpFlags::parse("COMPLEMENT|INTERVAL"),
        Some(RegexpFlags::parse("INTERVAL|COMPLEMENT").unwrap())
    );
}

#[test]
fn regexp_pathological_pattern_fails_with_too_complex() {
    let handle = std::thread::Builder::new()
        .stack_size(quorix_common::WORKER_THREAD_STACK_SIZE)
        .spawn(|| {
            let q = parse_query_dsl(
                r#"{ "regexp": { "code": { "value": ".*a.{20}", "max_determinized_states": 10000 } } }"#,
            )
            .unwrap();
            let sec = SecurityContext::unrestricted();
            let analyzers = AnalyzerRegistry::with_builtins();

            // Even on an empty shard, pathological regex must fail immediately with 400 too_complex_to_determinize_exception.
            let err =
                execute_query_on_shard(&q, &[], &sec, &analyzers, QueryExecOptions::default())
                    .unwrap_err();

            assert!(matches!(err, QuorixError::TooComplexToDeterminize { .. }));
            assert_eq!(err.status_code(), 400);
            assert_eq!(
                err.to_envelope().error.error_type,
                "too_complex_to_determinize_exception"
            );

            // Nested repeat counts must fail immediately even when the request asks for a huge state limit.
            let nested_repeat = parse_query_dsl(
                r#"{ "regexp": { "code": { "value": "((a{1,900}){1,900}){1,900}b", "max_determinized_states": 100000000 } } }"#,
            )
            .unwrap();
            let err = execute_query_on_shard(
                &nested_repeat,
                &[],
                &sec,
                &analyzers,
                QueryExecOptions::default(),
            )
            .unwrap_err();
            assert!(matches!(err, QuorixError::TooComplexToDeterminize { .. }));
            assert_eq!(err.status_code(), 400);

            // Deeply nested groups must fail cleanly while iterative complements and 1k/2k repeats succeed.
            let groups = format!("{}a{}", "(".repeat(5_000), ")".repeat(5_000));
            let err =
                quorix_query::compile_regexp(&groups, RegexpFlags::ALL, false, 10_000).unwrap_err();
            assert!(matches!(err, QuorixError::TooComplexToDeterminize { .. }));

            let comps = format!("{}a", "~".repeat(200));
            assert!(quorix_query::compile_regexp(&comps, RegexpFlags::ALL, false, 10_000).is_ok());
            assert!(
                quorix_query::compile_regexp("a{1,1000}b", RegexpFlags::ALL, false, 10_000).is_ok()
            );
            assert!(
                quorix_query::compile_regexp("a{1,2000}b", RegexpFlags::ALL, false, 10_000).is_ok()
            );
        })
        .expect("spawn");
    handle.join().expect("thread must not overflow");
}

#[test]
fn fuzzy_transpositions_auto_prefix_and_max_expansions() {
    let seg = build_test_segment(&sample_docs());
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();

    // Damerau-Levenshtein: "ab" -> "ba" is distance 1 with transpositions=true.
    let q_trans_on = parse_query_dsl(
        r#"{ "fuzzy": { "code": { "value": "ab", "fuzziness": 1, "transpositions": true } } }"#,
    )
    .unwrap();
    let r_on = execute_query_on_segment(
        &q_trans_on,
        &seg,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    assert_eq!(hit_doc_ids(&r_on), vec![4, 5]);

    // Standard Levenshtein: "ab" -> "ba" is distance 2, so fuzziness=1 matches only "ab".
    let q_trans_off = parse_query_dsl(
        r#"{ "fuzzy": { "code": { "value": "ab", "fuzziness": 1, "transpositions": false } } }"#,
    )
    .unwrap();
    let r_off = execute_query_on_segment(
        &q_trans_off,
        &seg,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    assert_eq!(hit_doc_ids(&r_off), vec![4]);

    // AUTO:3,6 on "ab" (len 2) => max_edits = 0 => exact only.
    let q_auto_short =
        parse_query_dsl(r#"{ "fuzzy": { "code": { "value": "ab", "fuzziness": "AUTO:3,6" } } }"#)
            .unwrap();
    let r_short = execute_query_on_segment(
        &q_auto_short,
        &seg,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    assert_eq!(hit_doc_ids(&r_short), vec![4]);

    // prefix_length + max_expansions cap.
    let q_cap = parse_query_dsl(
        r#"{ "fuzzy": { "code": { "value": "item-11", "fuzziness": 2, "prefix_length": 5, "max_expansions": 1 } } }"#,
    )
    .unwrap();
    let r_cap =
        execute_query_on_segment(&q_cap, &seg, &sec, &analyzers, QueryExecOptions::default())
            .unwrap();
    assert_eq!(r_cap.hits.len(), 1);
    assert_eq!(r_cap.hits[0].doc_id, 0); // "item-10" (dist 1) beats "item-100" (dist 2)

    assert_eq!(Fuzziness::parse("AUTO"), Some(Fuzziness::default()));
    // Larger and fractional distances are cut like OpenSearch does.
    assert_eq!(Fuzziness::parse("3"), Some(Fuzziness::EditDistance(2)));
    assert_eq!(Fuzziness::parse("1.5"), Some(Fuzziness::EditDistance(1)));
    assert_eq!(Fuzziness::parse("-1"), None);
    assert_eq!(Fuzziness::parse("abc"), None);
}

#[test]
fn rewrite_modes_produce_expected_scores() {
    let seg = build_test_segment(&sample_docs());
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();

    for (mode, expected) in [
        ("constant_score", RewriteMode::ConstantScore),
        ("constant_score_boolean", RewriteMode::ConstantScoreBoolean),
        ("scoring_boolean", RewriteMode::ScoringBoolean),
        ("top_terms_2", RewriteMode::TopTerms(2)),
        ("top_terms_boost_2", RewriteMode::TopTermsBoost(2)),
        (
            "top_terms_blended_freqs_2",
            RewriteMode::TopTermsBlendedFreqs(2),
        ),
    ] {
        let dsl = format!(
            r#"{{ "wildcard": {{ "code": {{ "value": "item-*", "rewrite": "{mode}", "boost": 2.0 }} }} }}"#
        );
        let q = parse_query_dsl(&dsl).unwrap();
        match &q {
            Query::Wildcard(wq) => assert_eq!(wq.rewrite, expected),
            _ => panic!("expected Wildcard"),
        }
        let r = execute_query_on_segment(&q, &seg, &sec, &analyzers, QueryExecOptions::default())
            .unwrap();
        let expected_ids = match expected {
            RewriteMode::TopTerms(2)
            | RewriteMode::TopTermsBoost(2)
            | RewriteMode::TopTermsBlendedFreqs(2) => vec![0, 1],
            _ => vec![0, 1, 2],
        };
        assert_eq!(hit_doc_ids(&r), expected_ids);
        for hit in &r.hits {
            assert!(hit.score > 0.0);
        }
    }

    // top_terms_boost_1 with fuzzy boosts exact match (1.0) > edit distance 1 (0.5).
    let q_boost = parse_query_dsl(
        r#"{ "fuzzy": { "code": { "value": "ab", "fuzziness": 1, "rewrite": "top_terms_boost_2", "boost": 2.0 } } }"#,
    )
    .unwrap();
    let r_boost = execute_query_on_segment(
        &q_boost,
        &seg,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    assert_eq!(r_boost.hits.len(), 2);
    assert_eq!(r_boost.hits[0].doc_id, 4); // exact "ab" -> 2.0 * 1.0 = 2.0
    assert!((r_boost.hits[0].score - 2.0).abs() < 1e-5);
    assert_eq!(r_boost.hits[1].doc_id, 5); // "ba" (dist 1, len 2) -> 2.0 * 0.5 = 1.0
    assert!((r_boost.hits[1].score - 1.0).abs() < 1e-5);
}

#[test]
fn cbo_folds_empty_terms_set_and_orders_automaton_after_term() {
    let mut stats = StaticQueryCostStats::new(1000);
    stats.insert_term_df("code", "item-10", 5);

    let empty_ts = parse_query_dsl(r#"{ "terms_set": { "tags": { "terms": [] } } }"#).unwrap();
    assert!(optimize_query(empty_ts, &stats).is_match_none());

    let cheap = Query::Term(quorix_query::TermQuery {
        doc_freq: None,
        field: "code".to_owned(),
        value: TermValue::String("item-10".to_owned()),
        boost: 1.0,
    });
    let exp_re = parse_query_dsl(r#"{ "regexp": { "code": "item-.*" } }"#).unwrap();
    assert!(estimate_cost(&cheap, &stats) < estimate_cost(&exp_re, &stats));
}

#[test]
fn fls_and_dls_fail_closed_across_all_four_queries() {
    let seg = build_test_segment(&sample_docs());
    let analyzers = AnalyzerRegistry::with_builtins();

    // FLS denying `required_matches` must make `terms_set` return 0 hits.
    let fls_deny_req = SecurityContext::unrestricted()
        .with_fls(FlsPolicy::Exclude(["required_matches".to_owned()].into()));
    let q_ts = parse_query_dsl(
        r#"{ "terms_set": { "tags": { "terms": ["rust", "search"], "minimum_should_match_field": "required_matches" } } }"#,
    )
    .unwrap();
    let r_ts = execute_query_on_segment(
        &q_ts,
        &seg,
        &fls_deny_req,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    assert!(r_ts.hits.is_empty());

    // FLS denying `code` must make wildcard, regexp, and fuzzy return 0 hits.
    let fls_deny_code =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(["code".to_owned()].into()));
    for dsl in [
        r#"{ "wildcard": { "code": "item-*" } }"#,
        r#"{ "regexp": { "code": "item-.*" } }"#,
        r#"{ "fuzzy": { "code": "ab" } }"#,
    ] {
        let q = parse_query_dsl(dsl).unwrap();
        let r = execute_query_on_segment(
            &q,
            &seg,
            &fls_deny_code,
            &analyzers,
            QueryExecOptions::default(),
        )
        .unwrap();
        assert!(r.hits.is_empty(), "expected 0 hits for {dsl}");
    }

    // DLS permitting only doc 2 must filter all queries strictly to doc 2.
    let mut dls = FixedBitset::new_empty(8);
    dls.set(2);
    let seg_dls = build_test_segment_with_dls(&sample_docs(), Some(Arc::new(dls)));
    let sec_dls = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
        expr_hash: 1,
        raw_query_json: r#"{"term":{"code":"item-42"}}"#.to_owned(),
        has_user_substitution: false,
    });
    for dsl in [
        r#"{ "terms_set": { "tags": { "terms": ["search", "vector"], "minimum_should_match_field": "required_matches" } } }"#,
        r#"{ "wildcard": { "code": "item-*" } }"#,
        r#"{ "regexp": { "code": "item-.*" } }"#,
        r#"{ "fuzzy": { "code": "item-41" } }"#,
    ] {
        let q = parse_query_dsl(dsl).unwrap();
        let r = execute_query_on_segment(
            &q,
            &seg_dls,
            &sec_dls,
            &analyzers,
            QueryExecOptions::default(),
        )
        .unwrap();
        assert_eq!(hit_doc_ids(&r), vec![2], "expected only doc 2 for {dsl}");
    }
}
