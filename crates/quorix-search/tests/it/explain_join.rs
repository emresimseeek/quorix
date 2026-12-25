//! Unit tests for join explanations (`has_child` / `has_parent`) and explain text fixes.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::{
    CancellationToken, FieldId, IndexMapping, PrimaryTerm, SecurityContext, SegmentUlid, SeqNo,
};
use quorix_index::{
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, IdEntry, IdPrimaryIndexWriter,
    QsegReader, QsegSegmentReader, QsegWriter, SectionKind, SegmentReader,
};
use quorix_query::{AnalyzerRegistry, NestedScoreMode, PreparedShardPlan, Query, parse_query_dsl};
use quorix_search::lucene::query_text;
use quorix_search::{explain_document, explain_hit};

fn ulid(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

fn build_join_segment() -> Arc<dyn SegmentReader> {
    // Doc 0: parent "p1" (score via rank_feature or constant boost),
    // Doc 1: child "c1" of p1 (price 2), Doc 2: child "c2" of p1 (price 6).
    let doc_count = 3_u32;
    let mut qseg = QsegWriter::new(ulid(105_031), doc_count).expect("qseg writer");
    let field = |id: u32, name: &str, field_type: &str| FieldInfoEntry {
        field_id: id,
        name: name.to_owned(),
        field_type: field_type.to_owned(),
        multi_valued: false,
        indexed: false,
        doc_values: true,
        stored: false,
        norms: false,
        has_positions: false,
        has_offsets: false,
        analyzer: None,
        similarity: None,
    };
    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field(1, "j", "join"),
            field(2, "k", "keyword"),
            field(3, "p", "long"),
        ],
    };
    qseg.add_field_infos(&field_infos).expect("field infos");

    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    let joins: Vec<Option<&[u8]>> = vec![Some(b"par"), Some(b"chi#p1"), Some(b"chi#p1")];
    dv.add_sorted_keyword_column(FieldId::new(1), &joins)
        .expect("join dv");
    let kws: Vec<Option<&[u8]>> = vec![Some(b"k1"), Some(b"c"), Some(b"c")];
    dv.add_sorted_keyword_column(FieldId::new(2), &kws)
        .expect("kw dv");
    let prices: Vec<Option<i64>> = vec![Some(4), Some(2), Some(6)];
    dv.add_i64_column(FieldId::new(3), &prices)
        .expect("price dv");
    let (dv_bytes, _) = dv.finish().expect("dv finish");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");

    let mut id_idx = IdPrimaryIndexWriter::new();
    for (doc_id, id) in [(0, "p1"), (1, "c1"), (2, "c2")] {
        let seq_no = SeqNo::new(u64::from(doc_id)).expect("seq no");
        let entry = IdEntry::new(doc_id, 1, seq_no, PrimaryTerm::INITIAL).expect("id entry");
        id_idx.add(id, entry).expect("add id");
    }
    let id_bytes = id_idx.finish().expect("id bytes");
    qseg.add_section(SectionKind::IdPrimaryIndex, id_bytes)
        .expect("add id");

    let (raw, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open_bytes"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg"))
}

fn eval_doc_score(
    plan: &PreparedShardPlan,
    seg: &dyn SegmentReader,
    doc_id: u32,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> Option<f32> {
    let mut got = None;
    plan.eval_segment_window_range_public(
        seg,
        0,
        0,
        1,
        sec,
        analyzers,
        &CancellationToken::new(),
        true,
        |_, mask, scores| {
            if mask.is_set(doc_id as usize) {
                got = Some(scores.0[doc_id as usize]);
            }
            Ok(())
        },
    )
    .expect("eval");
    got
}

#[test]
fn has_child_explain_matches_hit_score_for_every_score_mode() {
    let seg = build_join_segment();
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();
    let mapping = quorix_index::parse_mapping_body(
        "join_idx",
        br#"{"properties":{"j":{"type":"join","relations":{"par":"chi"}},"k":{"type":"keyword"},"p":{"type":"long"}}}"#,
    )
    .expect("join mapping");

    // Child scores from field_value_factor on p are 2.0 (c1) and 6.0 (c2).
    let cases = [
        (NestedScoreMode::None, "none", 1.0_f32, 1.0_f32, false),
        (NestedScoreMode::None, "none", 2.0_f32, 2.0_f32, false),
        (NestedScoreMode::Sum, "sum", 1.0_f32, 8.0_f32, true),
        (NestedScoreMode::Sum, "sum", 2.0_f32, 16.0_f32, true),
        (NestedScoreMode::Avg, "avg", 1.0_f32, 4.0_f32, true),
        (NestedScoreMode::Avg, "avg", 2.0_f32, 8.0_f32, true),
        (NestedScoreMode::Min, "min", 1.0_f32, 2.0_f32, true),
        (NestedScoreMode::Min, "min", 2.0_f32, 4.0_f32, true),
        (NestedScoreMode::Max, "max", 1.0_f32, 6.0_f32, true),
        (NestedScoreMode::Max, "max", 2.0_f32, 12.0_f32, true),
    ];

    for (mode, mode_name, boost, expected, expects_boost_suffix) in cases {
        let dsl = format!(
            r#"{{"has_child":{{"type":"chi","score_mode":"{mode_name}","boost":{boost},"query":{{"function_score":{{"query":{{"term":{{"k":"c"}}}},"field_value_factor":{{"field":"p"}},"boost_mode":"replace"}}}}}}}}"#
        );
        let query = parse_query_dsl(&dsl).expect("parse has_child");
        assert!(matches!(query, Query::HasChild(ref q) if q.score_mode == mode));
        let plan = PreparedShardPlan::prepare_unfolded(
            &query,
            &[seg.as_ref()],
            &[seg.as_ref()],
            &sec,
            &analyzers,
            Default::default(),
        )
        .expect("prepare");

        let hit_score = eval_doc_score(&plan, seg.as_ref(), 0, &sec, &analyzers)
            .expect("parent doc 0 must match");
        assert_eq!(hit_score, expected, "mode={mode_name} boost={boost}");

        let exp = explain_document(
            &plan,
            seg.as_ref(),
            0,
            Some(hit_score),
            Some(&mapping),
            &sec,
            &analyzers,
        );
        assert_eq!(exp.value, hit_score, "mode={mode_name} boost={boost}");
        assert!(
            exp.description.starts_with("A match, join value p1"),
            "unexpected description {:?}",
            exp.description
        );
        if expects_boost_suffix && boost != 1.0 {
            assert!(
                exp.description.ends_with("^2.0"),
                "expected boost suffix in {:?}",
                exp.description
            );
        } else {
            assert!(
                !exp.description.contains('^'),
                "unexpected boost suffix in {:?}",
                exp.description
            );
        }

        // Child doc 1 must not match has_child.
        let child_exp = explain_document(
            &plan,
            seg.as_ref(),
            1,
            None,
            Some(&mapping),
            &sec,
            &analyzers,
        );
        assert_eq!(child_exp.value, 0.0);
        assert!(child_exp.description.starts_with("Not a match"));
    }
}

#[test]
fn has_parent_explain_matches_hit_score_for_score_true_and_false() {
    let seg = build_join_segment();
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();
    let mapping = quorix_index::parse_mapping_body(
        "join_idx",
        br#"{"properties":{"j":{"type":"join","relations":{"par":"chi"}},"k":{"type":"keyword"},"p":{"type":"long"}}}"#,
    )
    .expect("join mapping");

    // Parent score from field_value_factor on p is 4.0 (p1).
    for (score_flag, boost, expected) in [
        (false, 1.0_f32, 1.0_f32),
        (false, 2.0_f32, 2.0_f32),
        (true, 1.0_f32, 4.0_f32),
        (true, 2.0_f32, 8.0_f32),
    ] {
        let dsl = format!(
            r#"{{"has_parent":{{"parent_type":"par","score":{score_flag},"boost":{boost},"query":{{"function_score":{{"query":{{"term":{{"k":"k1"}}}},"field_value_factor":{{"field":"p"}},"boost_mode":"replace"}}}}}}}}"#
        );
        let query = parse_query_dsl(&dsl).expect("parse has_parent");
        let plan = PreparedShardPlan::prepare_unfolded(
            &query,
            &[seg.as_ref()],
            &[seg.as_ref()],
            &sec,
            &analyzers,
            Default::default(),
        )
        .expect("prepare");

        let hit_score = eval_doc_score(&plan, seg.as_ref(), 1, &sec, &analyzers)
            .expect("child doc 1 must match");
        assert_eq!(hit_score, expected, "score={score_flag} boost={boost}");

        let exp = explain_document(
            &plan,
            seg.as_ref(),
            1,
            Some(hit_score),
            Some(&mapping),
            &sec,
            &analyzers,
        );
        assert_eq!(exp.value, hit_score, "score={score_flag} boost={boost}");
        assert!(
            exp.description.starts_with("A match, join value p1"),
            "unexpected description {:?}",
            exp.description
        );
        if score_flag && boost != 1.0 {
            assert!(
                exp.description.ends_with("^2.0"),
                "expected boost suffix in {:?}",
                exp.description
            );
        } else {
            assert!(
                !exp.description.contains('^'),
                "unexpected boost suffix in {:?}",
                exp.description
            );
        }

        // Parent doc 0 must not match has_parent.
        let parent_exp = explain_document(
            &plan,
            seg.as_ref(),
            0,
            None,
            Some(&mapping),
            &sec,
            &analyzers,
        );
        assert_eq!(parent_exp.value, 0.0);
        assert!(parent_exp.description.starts_with("Not a match"));
    }
}

#[test]
fn explain_text_fixes_for_query_string_star_intervals_regexp_and_filter_name() {
    let seg = build_join_segment();
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();
    let mapping = IndexMapping::default();

    let qs_star = parse_query_dsl(r#"{"query_string":{"query":"*"}}"#).expect("qs_star");
    assert_eq!(
        query_text(&qs_star, &mapping, &[seg.as_ref()], &sec, &analyzers),
        "*:*"
    );

    let iv_rx =
        parse_query_dsl(r#"{"intervals":{"k":{"regexp":{"pattern":"fo.*"}}}}"#).expect("iv_rx");
    assert_eq!(
        query_text(&iv_rx, &mapping, &[seg.as_ref()], &sec, &analyzers),
        r#"k:MultiTerm("fo"(.)*)"#
    );

    let fs_nm = parse_query_dsl(
        r#"{"function_score":{"query":{"match_all":{}},"functions":[{"filter":{"term":{"k":{"value":"k1","_name":"f1"}}},"weight":2}]}}"#,
    )
    .expect("fs_nm");
    let plan = PreparedShardPlan::prepare_unfolded(
        &fs_nm,
        &[seg.as_ref()],
        &[seg.as_ref()],
        &sec,
        &analyzers,
        Default::default(),
    )
    .expect("prepare");
    let exp = explain_hit(&plan, seg.as_ref(), 0, 2.0, &sec, &analyzers);
    let json = sonic_rs::to_string(&exp).expect("json");
    assert!(
        json.contains("match filter(_name: f1): ConstantScore(k:k1)"),
        "missing filter name in {json}"
    );
}
