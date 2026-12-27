//! Integration tests for highlighters:
//! `unified`, `fvh`, and `plain` highlighters using UTF-16 `POSITIONS_OFFSETS` (with automatic
//! `quorix-analysis` re-analysis fallback), ICU4J 2.4 sentence/word breaking, BM25 passage scoring,
//! zero-DOM highlight request parsing, and fail-closed `SecurityContext` FLS/masking gates.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_analysis::{AnalysisScratch, AnalyzerRegistry, TokenStream as _};
use quorix_common::{
    FieldId, FieldMaskingRule, FlsPolicy, MaskingAlgorithm, SecurityContext, SegmentUlid,
};
use quorix_index::{
    DocValuesSectionWriter, FieldBm25Stats, FieldInfoEntry, FieldInfosProto, IndexOptions,
    NormsWriter, PositionOccurrence, PositionsSectionWriter, PostingInput, PostingsSectionWriter,
    QsegReader, QsegSegmentReader, QsegWriter, SectionKind, TermDictSectionWriter, TermMeta,
    int_to_byte4,
};
use quorix_query::{
    BoundaryScanner, HighlightContext, HighlightFieldConfig, HighlightOrder, HighlightRequest,
    HighlightResult, HighlightType, Query, compute_boundaries, highlight_document,
    highlight_document_values, highlight_field, parse_highlight_request, parse_query_dsl,
    truncate_utf16_safe, utf16_len, utf16_span_to_byte_range,
};

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

/// Builds a real immutable `.qseg` segment where `body` is indexed with `IndexOptions::Offsets`
/// (or `IndexOptions::Positions` when `with_offsets == false`) using `AnalyzerRegistry`.
fn build_highlight_segment(
    docs: &[&str],
    analyzer_name: &str,
    with_offsets: bool,
) -> QsegSegmentReader {
    let registry = AnalyzerRegistry::with_builtins();
    let analyzer = registry.get(analyzer_name).expect("analyzer");
    let doc_count = docs.len() as u32;
    let mut qseg = QsegWriter::new(ulid_from_seed(160_001), doc_count).expect("QsegWriter::new");

    let field_infos = FieldInfosProto {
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
            has_offsets: with_offsets,
            analyzer: Some(analyzer_name.to_owned()),
            similarity: Some("BM25".to_owned()),
        }],
    };
    qseg.add_field_infos(&field_infos).expect("add_field_infos");

    let mut postings_writer = PostingsSectionWriter::new();
    let mut positions_writer = PositionsSectionWriter::new();
    let mut td_writer = TermDictSectionWriter::new();
    let dv_writer = DocValuesSectionWriter::new(doc_count).expect("dv_writer");
    let mut norms_writer = NormsWriter::new(doc_count).expect("norms_writer");

    let mut body_terms: BTreeMap<String, BTreeMap<u32, Vec<PositionOccurrence>>> = BTreeMap::new();
    let mut body_norms: Vec<u8> = Vec::with_capacity(docs.len());
    let mut body_sum_ttf = 0_u64;
    let mut body_doc_count = 0_u64;

    for (doc_id, text) in docs.iter().enumerate() {
        let doc_id = doc_id as u32;
        let mut scratch = AnalysisScratch::with_capacity(
            text.len(),
            16,
            analyzer.char_filter_count(),
            analyzer.token_filter_count(),
        );
        let mut stream = analyzer.pipeline(text, &mut scratch);
        let mut pos = 0_u32;
        let mut token_count = 0_u32;
        while let Some(tok) = stream.next_token() {
            pos = pos.saturating_add(tok.pos_inc);
            token_count += 1;
            let occ = if with_offsets {
                PositionOccurrence::with_offsets(pos, tok.start_utf16, tok.end_utf16)
            } else {
                PositionOccurrence::position_only(pos)
            };
            body_terms
                .entry(tok.text.to_owned())
                .or_default()
                .entry(doc_id)
                .or_default()
                .push(occ);
        }
        if token_count > 0 {
            body_doc_count += 1;
        }
        let dl = token_count.max(1);
        body_norms.push(int_to_byte4(dl));
        body_sum_ttf += u64::from(dl);
    }

    let index_opts = if with_offsets {
        IndexOptions::Offsets
    } else {
        IndexOptions::Positions
    };

    let mut entries: Vec<(Vec<u8>, TermMeta)> = Vec::with_capacity(body_terms.len());
    let mut sum_df = 0_u64;
    for (term, per_doc) in &body_terms {
        let mut posting_inputs = Vec::with_capacity(per_doc.len());
        let mut pos_inputs: Vec<(u32, Vec<PositionOccurrence>)> = Vec::with_capacity(per_doc.len());
        for (&doc_id, occs) in per_doc {
            posting_inputs.push(PostingInput::new(
                doc_id,
                occs.len() as u32,
                body_norms[doc_id as usize],
            ));
            pos_inputs.push((doc_id, occs.clone()));
        }
        sum_df += posting_inputs.len() as u64;
        let p_meta = postings_writer
            .write_term(&posting_inputs, true)
            .expect("write postings");
        let pos_meta = positions_writer
            .write_term(
                index_opts,
                pos_inputs.iter().map(|(d, v)| (*d, v.as_slice())),
            )
            .expect("write positions");
        let t_meta = TermMeta::from(&p_meta)
            .with_positions_meta(&pos_meta)
            .expect("with_positions_meta");
        entries.push((term.as_bytes().to_vec(), t_meta));
    }

    td_writer
        .write_field(
            1,
            u64::from(doc_count),
            entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .expect("write_field");
    norms_writer
        .add_field(FieldId::new(1), body_norms)
        .expect("norms");

    let (td_bytes, _) = td_writer.finish().expect("td finish");
    let postings_bytes = postings_writer.finish();
    let positions_bytes = positions_writer.finish().expect("positions finish");
    let (dv_bytes, _) = dv_writer.finish().expect("dv finish");

    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("add td");
    qseg.add_section(SectionKind::Postings, postings_bytes)
        .expect("add postings");
    qseg.add_section(SectionKind::PositionsOffsets, positions_bytes)
        .expect("add positions");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");
    norms_writer.finish_into_qseg(&mut qseg).expect("add norms");

    qseg.set_field_stats(vec![FieldBm25Stats {
        field_id: 1,
        doc_count: body_doc_count,
        sum_doc_freq: sum_df,
        sum_total_term_freq: body_sum_ttf,
    }]);

    let (bytes, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));
    QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg")
}

#[test]
fn utf16_surrogate_pair_and_multibyte_boundaries_never_split() {
    let text = "🚀 İstanbul 東京タワー 👨‍👩‍👧‍👦 ok";
    // Rocket is 2 UTF-16 code units (4 UTF-8 bytes). Landing inside its surrogate pair (1)
    // must snap cleanly to char boundaries without panicking or splitting bytes.
    let (s_b, e_b) = utf16_span_to_byte_range(text, 1, 2).expect("valid snapped span");
    assert_eq!(&text[s_b..e_b], "🚀");

    // Truncating inside the surrogate pair yields empty string rather than invalid UTF-8.
    assert_eq!(truncate_utf16_safe(text, 1), "");
    assert_eq!(truncate_utf16_safe(text, 2), "🚀");

    let total = utf16_len(text);
    assert_eq!(total as usize, text.encode_utf16().count());
}

#[test]
fn all_three_highlighters_ascii_turkish_cjk_emoji() {
    let registry = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    // 1. ASCII + Turkish (İ/ı)
    let tr_text = "İstanbul boğazı çok güzel. Iğdır ovası güneşli.";
    let tr_query = parse_query_dsl(r#"{"match":{"body":"istanbul"}}"#).unwrap();
    let tr_seg = build_highlight_segment(&[tr_text], "turkish", true);
    let tr_ctx = HighlightContext {
        analyzer_registry: &registry,
        sec: &sec,
        segment: None,
        doc_id: None,
        default_analyzer: "turkish",
        offset_term_vectors: None,
        field_analyzer: None,
        phrases_as_terms: None,
        stored_offsets: None,
    };
    let tr_fvh_ctx = HighlightContext {
        analyzer_registry: &registry,
        sec: &sec,
        segment: Some(&tr_seg),
        doc_id: Some(0),
        default_analyzer: "turkish",
        offset_term_vectors: None,
        field_analyzer: None,
        phrases_as_terms: None,
        stored_offsets: None,
    };

    for htype in [
        HighlightType::Unified,
        HighlightType::Fvh,
        HighlightType::Plain,
    ] {
        let req = HighlightRequest {
            highlight_type: htype,
            ..Default::default()
        };
        let active_ctx = if htype == HighlightType::Fvh {
            &tr_fvh_ctx
        } else {
            &tr_ctx
        };
        let frags = highlight_field("body", tr_text, &tr_query, &req, active_ctx).unwrap();
        assert!(!frags.is_empty(), "expected highlight for {htype:?}");
        assert!(
            frags[0].contains("<em>İstanbul</em>"),
            "unexpected Turkish highlight for {htype:?}: {:?}",
            frags[0]
        );
    }

    // 2. CJK (東京タワー)
    let cjk_text = "今日は東京タワーを見に行きました。とても綺麗でした。";
    let cjk_query = parse_query_dsl(r#"{"match":{"body":"東京"}}"#).unwrap();
    let cjk_seg = build_highlight_segment(&[cjk_text], "standard", true);
    let ctx = HighlightContext::without_segment(&registry, &sec);
    let cjk_fvh_ctx = HighlightContext::with_segment(&registry, &sec, &cjk_seg, 0);
    for htype in [
        HighlightType::Unified,
        HighlightType::Fvh,
        HighlightType::Plain,
    ] {
        let req = HighlightRequest {
            highlight_type: htype,
            ..Default::default()
        };
        let active_ctx = if htype == HighlightType::Fvh {
            &cjk_fvh_ctx
        } else {
            &ctx
        };
        let frags = highlight_field("body", cjk_text, &cjk_query, &req, active_ctx).unwrap();
        assert!(!frags.is_empty(), "expected CJK highlight for {htype:?}");
        assert!(frags[0].contains("<em>東</em>") || frags[0].contains("<em>東京</em>"));
    }

    // 3. 4-byte emoji + ZWJ sequence before match term
    let emoji_text = "🚀👨‍👩‍👧‍👦 Search engine rust speed test.";
    let emoji_query = parse_query_dsl(r#"{"match":{"body":"rust"}}"#).unwrap();
    let emoji_seg = build_highlight_segment(&[emoji_text], "standard", true);
    let emoji_fvh_ctx = HighlightContext::with_segment(&registry, &sec, &emoji_seg, 0);
    for htype in [
        HighlightType::Unified,
        HighlightType::Fvh,
        HighlightType::Plain,
    ] {
        let req = HighlightRequest {
            highlight_type: htype,
            ..Default::default()
        };
        let active_ctx = if htype == HighlightType::Fvh {
            &emoji_fvh_ctx
        } else {
            &ctx
        };
        let frags = highlight_field("body", emoji_text, &emoji_query, &req, active_ctx).unwrap();
        assert!(!frags.is_empty(), "expected emoji highlight for {htype:?}");
        assert!(
            frags[0].contains("<em>rust</em>"),
            "expected <em>rust</em> after emoji/ZWJ for {htype:?}: {:?}",
            frags[0]
        );
        assert!(frags[0].contains("🚀") && frags[0].contains("👨‍👩‍👧‍👦"));
    }
}

#[test]
fn indexed_positions_offsets_fast_path_and_reanalysis_fallback() {
    let docs = [
        "🚀 Quorix delivers fast search. Rust powers zero JVM overhead.",
        "Another document without the target term.",
    ];
    let registry = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let query = parse_query_dsl(r#"{"match":{"body":"rust"}}"#).unwrap();

    // Fast path: indexed with IndexOptions::Offsets.
    let seg_offsets = build_highlight_segment(&docs, "standard", true);
    let ctx_fast = HighlightContext::with_segment(&registry, &sec, &seg_offsets, 0);
    let req = HighlightRequest::default();
    let fast_frags = highlight_field("body", docs[0], &query, &req, &ctx_fast).unwrap();
    assert_eq!(fast_frags.len(), 1);
    assert_eq!(fast_frags[0], "<em>Rust</em> powers zero JVM overhead.");

    // Fallback path: indexed with IndexOptions::Positions (no offsets stored).
    let seg_pos_only = build_highlight_segment(&docs, "standard", false);
    let ctx_fallback = HighlightContext::with_segment(&registry, &sec, &seg_pos_only, 0);
    let fb_frags = highlight_field("body", docs[0], &query, &req, &ctx_fallback).unwrap();
    assert_eq!(fb_frags, fast_frags);
}

#[test]
fn fvh_rejects_field_without_term_vectors_and_unified_cycles_tags() {
    let registry = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let ctx = HighlightContext::without_segment(&registry, &sec);

    let text = "Quorix search engine runs fast in Rust.";
    let query = parse_query_dsl(r#"{"match":{"body":"quorix rust"}}"#).unwrap();
    let fvh_req = parse_highlight_request(
        r#"{
            "type": "fvh",
            "pre_tags": ["<b class='t1'>", "<b class='t2'>"],
            "post_tags": ["</b>", "</b>"],
            "number_of_fragments": 0,
            "fields": { "body": {} }
        }"#,
    )
    .unwrap();

    let err = highlight_document(|f| (f == "body").then_some(text), &query, &fvh_req, &ctx)
        .expect_err("fvh without term vector offsets must fail");
    assert!(
        err.to_string()
            .contains("term vector with position offsets"),
        "unexpected error: {err}"
    );

    let unified_req = parse_highlight_request(
        r#"{
            "type": "unified",
            "pre_tags": ["<b class='t1'>", "<b class='t2'>"],
            "post_tags": ["</b>", "</b>"],
            "number_of_fragments": 0,
            "fields": { "body": {} }
        }"#,
    )
    .unwrap();
    let res: HighlightResult = highlight_document(
        |f| (f == "body").then_some(text),
        &query,
        &unified_req,
        &ctx,
    )
    .unwrap();
    let frag = &res.get("body").unwrap()[0];
    // OpenSearch 3.10.1 parity: unified highlighter uses pre_tags[0]/post_tags[0] for all terms.
    assert!(frag.contains("<b class='t1'>Quorix</b>"), "got: {frag}");
    assert!(frag.contains("<b class='t1'>Rust</b>"), "got: {frag}");
}

#[test]
fn boundary_scanners_number_of_fragments_zero_and_no_match_size() {
    let registry = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let ctx = HighlightContext::without_segment(&registry, &sec);

    let text = "First sentence here. Second sentence mentions quorix. Third sentence is plain.";
    let b_sent = compute_boundaries(text, BoundaryScanner::Sentence);
    let b_word = compute_boundaries(text, BoundaryScanner::Word);
    let b_chars = compute_boundaries(text, BoundaryScanner::Chars);
    assert!(b_sent.len() < b_word.len());
    assert!(b_word.len() < b_chars.len());

    let query = parse_query_dsl(r#"{"match":{"body":"quorix"}}"#).unwrap();

    // number_of_fragments = 0 returns the entire field with highlights.
    let req_full = HighlightRequest {
        number_of_fragments: 0,
        ..Default::default()
    };
    let frags = highlight_field("body", text, &query, &req_full, &ctx).unwrap();
    assert_eq!(frags.len(), 1);
    assert_eq!(
        frags[0],
        "First sentence here. Second sentence mentions <em>quorix</em>. Third sentence is plain."
    );

    // The passage ends at the last word of the matching sentence that fits.
    let req_sent = HighlightRequest {
        fragment_size: 20,
        boundary_scanner: BoundaryScanner::Sentence,
        ..Default::default()
    };
    let frags = highlight_field("body", text, &query, &req_sent, &ctx).unwrap();
    assert_eq!(frags[0], "Second sentence mentions <em>quorix</em>");

    // no_match_size returns a safe prefix when nothing matches.
    let miss_query = parse_query_dsl(r#"{"match":{"body":"nonexistent"}}"#).unwrap();
    let req_miss = HighlightRequest {
        no_match_size: 14,
        ..Default::default()
    };
    let frags = highlight_field("body", text, &miss_query, &req_miss, &ctx).unwrap();
    assert_eq!(frags, vec!["First sentence"]);
}

#[test]
fn require_field_match_highlight_query_and_order() {
    let registry = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let ctx = HighlightContext::without_segment(&registry, &sec);

    let text = "Intro sentence mentions alpha once. High score sentence has alpha and beta alpha.";
    let title_query = parse_query_dsl(r#"{"match":{"title":"alpha"}}"#).unwrap();

    // require_field_match = true (default): title query does NOT highlight body.
    let req_strict = HighlightRequest::default();
    assert!(
        highlight_field("body", text, &title_query, &req_strict, &ctx)
            .unwrap()
            .is_empty()
    );

    // require_field_match = false: title query DOES highlight body.
    let req_loose = HighlightRequest {
        require_field_match: false,
        ..Default::default()
    };
    let frags = highlight_field("body", text, &title_query, &req_loose, &ctx).unwrap();
    assert!(!frags.is_empty());
    assert!(frags[0].contains("<em>alpha</em>"));

    // highlight_query overrides the search query.
    let req_override = HighlightRequest {
        highlight_query: Some(Box::new(
            parse_query_dsl(r#"{"match":{"body":"beta"}}"#).unwrap(),
        )),
        ..Default::default()
    };
    let frags = highlight_field("body", text, &title_query, &req_override, &ctx).unwrap();
    assert_eq!(frags.len(), 1);
    assert!(frags[0].contains("<em>beta</em>"));

    // order = score puts the passage with both terms first.
    let multi_query = parse_query_dsl(r#"{"match":{"body":"alpha beta"}}"#).unwrap();
    let req_score = HighlightRequest {
        fragment_size: 30,
        order: HighlightOrder::Score,
        ..Default::default()
    };
    let frags = highlight_field("body", text, &multi_query, &req_score, &ctx).unwrap();
    assert_eq!(
        frags,
        vec![
            "<em>beta</em> <em>alpha</em>.",
            "Intro sentence mentions <em>alpha</em> once",
            "High score sentence has <em>alpha</em> and",
        ]
    );
}

#[test]
fn query_types_prefix_wildcard_fuzzy_phrase_span_intervals() {
    let registry = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let ctx = HighlightContext::without_segment(&registry, &sec);
    let text = "Distributed search engine supports fast indexing and fuzzy matching.";
    let req = HighlightRequest::default();

    let queries = [
        r#"{"term":{"body":"engine"}}"#,
        r#"{"terms":{"body":["search","indexing"]}}"#,
        r#"{"prefix":{"body":"distr"}}"#,
        r#"{"wildcard":{"body":"ind*ing"}}"#,
        r#"{"fuzzy":{"body":{"value":"engne","fuzziness":1}}}"#,
        r#"{"match_phrase":{"body":"search engine"}}"#,
        r#"{"multi_match":{"query":"fast","fields":["body^2","title"]}}"#,
        r#"{"span_term":{"body":"supports"}}"#,
        r#"{"intervals":{"body":{"match":{"query":"fuzzy matching"}}}}"#,
    ];

    for q_json in queries {
        let q: Query = parse_query_dsl(q_json).unwrap();
        let frags = highlight_field("body", text, &q, &req, &ctx).unwrap();
        assert!(!frags.is_empty(), "expected highlight for {q_json}");
        assert!(
            frags[0].contains("<em>"),
            "missing <em> for {q_json}: {:?}",
            frags[0]
        );
    }
}

#[test]
fn fail_closed_fls_and_masking_suppress_highlights() {
    let registry = AnalyzerRegistry::with_builtins();
    let query = parse_query_dsl(r#"{"match":{"secret":"password"}}"#).unwrap();
    let mut req = HighlightRequest::default();
    req.fields
        .insert("secret".to_owned(), HighlightFieldConfig::default());
    req.fields
        .insert("public".to_owned(), HighlightFieldConfig::default());

    let fields = |name: &str| match name {
        "secret" => Some("my secret password token"),
        "public" => Some("public password documentation"),
        _ => None,
    };

    // FLS denies "secret".
    let sec_fls =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Include(vec!["public".to_owned()]));
    let ctx_fls = HighlightContext::without_segment(&registry, &sec_fls);
    let res_fls = highlight_document(fields, &query, &req, &ctx_fls).unwrap();
    assert!(res_fls.get("secret").is_none());

    // Masking rule covers "secret".
    let sec_mask = SecurityContext::unrestricted().with_masking(vec![FieldMaskingRule::new(
        "secret",
        MaskingAlgorithm::Sha256Hash,
    )]);
    let ctx_mask = HighlightContext::without_segment(&registry, &sec_mask);
    assert!(
        highlight_field(
            "secret",
            "my secret password token",
            &query,
            &req,
            &ctx_mask
        )
        .unwrap()
        .is_empty()
    );
}

#[test]
fn every_value_of_a_multi_valued_field_is_highlighted() {
    let registry = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let ctx = HighlightContext::without_segment(&registry, &sec);
    let query = parse_query_dsl(r#"{"match":{"body":"fox"}}"#).unwrap();
    let request = parse_highlight_request(r#"{"fields":{"body":{}}}"#).unwrap();
    let values = vec!["one quick fox", "no match here", "another fox"];
    let res = highlight_document_values(
        |f| (f == "body").then(|| values.clone()),
        &query,
        &request,
        &ctx,
    )
    .unwrap();
    assert_eq!(
        res.get("body").unwrap(),
        &["one quick <em>fox</em>", "another <em>fox</em>"]
    );
}

#[test]
fn unified_phrase_keeps_to_matches_and_bounds_passages_like_opensearch() {
    let registry = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let ctx = HighlightContext::without_segment(&registry, &sec);
    let text = "a quick, brown fox. Another quick fox! And the lazy dog? Quick brown dogs run.";
    let query = parse_query_dsl(r#"{"match_phrase":{"body":"quick fox"}}"#).unwrap();
    let request = parse_highlight_request(
        r#"{"fields":{"body":{"type":"unified","fragment_size":40,"number_of_fragments":1}}}"#,
    )
    .unwrap();
    let frags = quorix_query::highlight_field("body", text, &query, &request, &ctx).unwrap();
    assert_eq!(
        frags,
        ["Another <em>quick</em> <em>fox</em>! And the lazy dog?"]
    );

    let long = "the quick brown fox jumps over the lazy dog and the quick fox runs away from the lazy brown dog again and again";
    let query = parse_query_dsl(r#"{"match":{"body":"fox"}}"#).unwrap();
    let request = parse_highlight_request(r#"{"fields":{"body":{"type":"unified"}}}"#).unwrap();
    let frags = quorix_query::highlight_field("body", long, &query, &request, &ctx).unwrap();
    assert_eq!(
        frags,
        [
            "the quick brown <em>fox</em> jumps over the lazy dog and the quick <em>fox</em> runs away from the lazy brown dog again"
        ]
    );
}

#[test]
fn plain_phrase_on_a_stemmed_field_uses_the_mapped_analyzer() {
    let registry = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let lookup = |field: &str| (field == "body").then(|| ("english".to_owned(), None));
    let mut ctx = HighlightContext::without_segment(&registry, &sec);
    ctx.field_analyzer = Some(&lookup);
    let query = parse_query_dsl(r#"{"match_phrase":{"body":"fox quick"}}"#).unwrap();
    let request = parse_highlight_request(r#"{"fields":{"body":{"type":"plain"}}}"#).unwrap();
    let frags =
        quorix_query::highlight_field("body", "The foxes quick jumped", &query, &request, &ctx)
            .unwrap();
    assert_eq!(frags, ["The <em>foxes</em> <em>quick</em> jumped"]);
}

#[test]
fn unknown_highlight_options_are_rejected() {
    assert!(parse_highlight_request(r#"{"fields":{"body":{"encoder":"html"}}}"#).is_err());
    assert!(parse_highlight_request(r#"{"fields":{"body":{"max_analyzed_offset":5}}}"#).is_err());
    assert!(parse_highlight_request(r#"{"encoder":"html","fields":{"body":{}}}"#).is_ok());
}

#[test]
fn quoted_query_string_phrases_mark_only_phrase_matches() {
    let registry = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let ctx = HighlightContext::without_segment(&registry, &sec);
    let query = parse_query_dsl(
        r#"{"query_string":{"query":"\"quick fox\" OR lazy","default_field":"body"}}"#,
    )
    .unwrap();
    let request = parse_highlight_request(r#"{"fields":{"body":{"type":"plain"}}}"#).unwrap();
    let frags =
        quorix_query::highlight_field("body", "Quick FOX quick fox QUICK", &query, &request, &ctx)
            .unwrap();
    assert_eq!(
        frags,
        ["<em>Quick</em> <em>FOX</em> <em>quick</em> <em>fox</em> QUICK"]
    );
}

#[test]
fn unified_word_scanner_apostrophe_and_hyphen_breaks() {
    let mut registry = AnalyzerRegistry::with_builtins();
    let analyzer =
        quorix_analysis::Analyzer::builder(quorix_analysis::StandardTokenizer::default())
            .char_filter(
                quorix_analysis::PatternReplaceCharFilter::new("['\u{2018}\u{2019}\u{02bc}-]", " ")
                    .expect("pattern_replace"),
            )
            .token_filter(quorix_analysis::LowercaseTokenFilter)
            .build();
    registry.register_analyzer("apos_split", std::sync::Arc::new(analyzer));
    let sec = SecurityContext::unrestricted();
    let lookup = |field: &str| (field == "headline").then(|| ("apos_split".to_owned(), None));
    let mut ctx = HighlightContext::without_segment(&registry, &sec);
    ctx.field_analyzer = Some(&lookup);
    let query = parse_query_dsl(r#"{"match":{"headline":{"query":"kai'ren","operator":"and"}}}"#)
        .expect("query");
    let request = parse_highlight_request(
        r#"{"fields":{"headline":{"type":"unified","pre_tags":["<mark>"],"post_tags":["</mark>"]}},"boundary_scanner":"word","boundary_max_scan":20}"#,
    )
    .expect("highlight");

    let right_quote =
        highlight_field("headline", "Kai\u{2019}ren note", &query, &request, &ctx).unwrap();
    assert_eq!(right_quote, ["<mark>Kai</mark>", "<mark>ren</mark>"]);

    let ascii_apos = highlight_field("headline", "Kai'ren note", &query, &request, &ctx).unwrap();
    assert_eq!(ascii_apos, ["<mark>Kai</mark>'<mark>ren</mark>"]);

    let hyphen = highlight_field("headline", "Kai-ren note", &query, &request, &ctx).unwrap();
    assert_eq!(hyphen, ["<mark>Kai</mark>-<mark>ren</mark>"]);
}

#[test]
fn unified_sentence_rules_newlines_digits_para_sep_and_prefix_grouping() {
    let registry = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let ctx = HighlightContext::without_segment(&registry, &sec);

    // Line breaks are whitespace, digits after periods do not break, and single-value U+2029
    // expands when the combined text fits within fragment_size.
    let text = "Alpha line\nBeta line.\n\n72 Gamma.\u{2029}Delta alpha";
    let query = parse_query_dsl(r#"{"match":{"body":"alpha"}}"#).unwrap();
    let req = parse_highlight_request(
        r#"{"fields":{"body":{"type":"unified","fragment_size":150,"number_of_fragments":2}}}"#,
    )
    .unwrap();
    let frags = highlight_field("body", text, &query, &req, &ctx).unwrap();
    assert_eq!(
        frags,
        ["<em>Alpha</em> line\nBeta line.\n\n72 Gamma.\u{2029}Delta <em>alpha</em>"]
    );

    // Expanded prefix terms share one clause frequency, so a single occurrence of a rare
    // expansion does not outscore a passage with a repeated expansion.
    let p_text =
        "First sentence mentions batch and batch again. Second sentence mentions bato once.";
    let p_query = parse_query_dsl(r#"{"prefix":{"body":"bat"}}"#).unwrap();
    let p_req = parse_highlight_request(
        r#"{"order":"score","fields":{"body":{"type":"unified","fragment_size":80,"number_of_fragments":1}}}"#,
    )
    .unwrap();
    let p_frags = highlight_field("body", p_text, &p_query, &p_req, &ctx).unwrap();
    assert_eq!(
        p_frags,
        ["First sentence mentions <em>batch</em> and <em>batch</em> again."]
    );
}

#[test]
fn fvh_with_segment_requires_offsets_and_respects_term_vector_override() {
    let docs = ["Quorix delivers fast search in Rust."];
    let registry = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let query = parse_query_dsl(r#"{"match":{"body":"rust"}}"#).unwrap();
    let fvh_req = parse_highlight_request(r#"{"type":"fvh","fields":{"body":{}}}"#).unwrap();

    // Positions-only segment without term_vector offsets must be rejected by FVH.
    let seg_pos_only = build_highlight_segment(&docs, "standard", false);
    let ctx_no_tv = HighlightContext::with_segment(&registry, &sec, &seg_pos_only, 0);
    let err = highlight_field("body", docs[0], &query, &fvh_req, &ctx_no_tv)
        .expect_err("positions-only field without term vectors must fail for fvh");
    assert!(
        err.to_string()
            .contains("term vector with position offsets"),
        "unexpected error: {err}"
    );

    // Explicit term_vector offset capability allows FVH even when the segment lacks index offsets.
    let mut ctx_with_tv = HighlightContext::with_segment(&registry, &sec, &seg_pos_only, 0);
    let has_tv = |f: &str| f == "body";
    ctx_with_tv.offset_term_vectors = Some(&has_tv);
    let frags = highlight_field("body", docs[0], &query, &fvh_req, &ctx_with_tv).unwrap();
    assert_eq!(frags, ["Quorix delivers fast search in <em>Rust</em>."]);
}

#[test]
fn passage_score_matches_between_stored_offsets_and_reanalysis() {
    let docs = [
        "alpha beta gamma alpha delta.",
        "alpha other words.",
        "other other other.",
    ];
    let registry = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let query = parse_query_dsl(r#"{"match":{"body":"alpha beta"}}"#).unwrap();
    let extracted = quorix_query::extract_query_terms(&query, "body", true, &registry, "standard");

    let seg_offsets = build_highlight_segment(&docs, "standard", true);
    let stored = quorix_query::extract_spans_from_positions_offsets(
        &seg_offsets,
        0,
        "body",
        docs[0],
        &extracted,
        &sec,
    )
    .unwrap()
    .expect("stored offsets");
    let reanalyzed =
        quorix_query::extract_spans_by_reanalysis(docs[0], &extracted, &registry, "standard");

    assert_eq!(stored, reanalyzed);
    let s1 = quorix_query::score_passage(docs[0], 0, docs[0].len(), &stored);
    let s2 = quorix_query::score_passage(docs[0], 0, docs[0].len(), &reanalyzed);
    assert_eq!(s1.to_bits(), s2.to_bits());
}

#[test]
fn single_pass_phrase_plain_no_match_and_max_analyzer_offset() {
    let registry = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let ctx = HighlightContext::without_segment(&registry, &sec);

    // Plain phrase highlighter marks only matched phrase positions in one pass, and returns
    // the token-aligned no_match_size excerpt when the phrase does not occur.
    let phrase_q = parse_query_dsl(r#"{"match_phrase":{"body":"quick fox"}}"#).unwrap();
    let plain_req = parse_highlight_request(
        r#"{"fields":{"body":{"type":"plain","fragment_size":10,"no_match_size":12}}}"#,
    )
    .unwrap();
    assert_eq!(
        highlight_field("body", "quick fox quick dog", &phrase_q, &plain_req, &ctx).unwrap(),
        ["<em>quick</em> <em>fox</em> quick dog"]
    );
    assert_eq!(
        highlight_field("body", "quick brown lazy dog", &phrase_q, &plain_req, &ctx).unwrap(),
        ["quick brown"]
    );

    // Unified phrase with max_analyzer_offset stops at the limit so a phrase straddling it
    // does not match.
    let limit_req = parse_highlight_request(
        r#"{"fields":{"body":{"type":"unified","max_analyzer_offset":5}}}"#,
    )
    .unwrap();
    assert!(
        highlight_field("body", "quick fox", &phrase_q, &limit_req, &ctx)
            .unwrap()
            .is_empty()
    );
    let within_req = parse_highlight_request(
        r#"{"fields":{"body":{"type":"unified","max_analyzer_offset":6}}}"#,
    )
    .unwrap();
    assert_eq!(
        highlight_field("body", "quick fox", &phrase_q, &within_req, &ctx).unwrap(),
        ["<em>quick</em> <em>fox</em>"]
    );
}
