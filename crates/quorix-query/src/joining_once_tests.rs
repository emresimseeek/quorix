//! Deterministic counter, lazy-resolution, breaker, cancellation, and parity tests for #220.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{
    BreakerLimits, CancellationToken, CircuitBreakerRegistry, FieldId, MemoryBudget, MemoryProfile,
    PrimaryTerm, QuorixError, SecurityContext, SegmentUlid, SeqNo,
};
use quorix_index::{
    BlockJoinBlock, BlockJoinWriter, DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto,
    IdEntry, IdPrimaryIndexWriter, IndexOptions, LiveDocs, PositionOccurrence,
    PositionsSectionWriter, PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind, TermDictSectionWriter, TermMeta,
};

use crate::bm25::Bm25Params;
use crate::dsl::{NestedScoreMode, Query, parse_query_dsl};
use crate::exec::{
    PreparedShardPlan, QueryExecOptions, execute_query_on_segment, reset_test_knn_score_resolves,
    test_knn_score_resolves,
};
use crate::intervals::{reset_test_interval_script_compiles, test_interval_script_compiles};
use crate::joining::{
    nested_match_groups_mode_for_test, reset_test_join_counters, test_join_resolves,
    test_nested_child_windows, test_nested_plan_resolves,
};
use crate::multi_field::{
    eval_combined_fields_window, eval_cross_fields_window, reset_test_multi_field_resolves,
    test_combined_fields_resolves, test_cross_fields_resolves,
};

static COUNTER_LOCK: Mutex<()> = Mutex::new(());

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn kw_field(id: u32, name: &str) -> FieldInfoEntry {
    FieldInfoEntry {
        field_id: id,
        name: name.to_owned(),
        field_type: "keyword".to_owned(),
        multi_valued: false,
        indexed: true,
        doc_values: true,
        stored: false,
        norms: false,
        has_positions: false,
        has_offsets: false,
        analyzer: None,
        similarity: None,
    }
}

fn text_field(id: u32, name: &str, positions: bool) -> FieldInfoEntry {
    FieldInfoEntry {
        field_id: id,
        name: name.to_owned(),
        field_type: "text".to_owned(),
        multi_valued: false,
        indexed: true,
        doc_values: false,
        stored: false,
        norms: true,
        has_positions: positions,
        has_offsets: false,
        analyzer: Some("standard".to_owned()),
        similarity: None,
    }
}

fn write_inverted_field(
    pw: &mut PostingsSectionWriter,
    tw: &mut TermDictSectionWriter,
    field_id: u32,
    total_docs: u32,
    terms: BTreeMap<Vec<u8>, Vec<PostingInput>>,
) {
    let mut entries = BTreeMap::new();
    for (term, posts) in terms {
        if !posts.is_empty() {
            let meta = pw.write_term(&posts, false).expect("write term");
            entries.insert(term, TermMeta::from(&meta));
        }
    }
    tw.write_field(
        field_id,
        u64::from(total_docs),
        entries.iter().map(|(k, m)| (k.as_slice(), *m)),
    )
    .expect("write field dict");
}

fn build_multi_window_nested_segment(parents: u32) -> QsegSegmentReader {
    let total_docs = parents * 3;
    let id = SegmentUlid::from_bytes([0x41; 16]);
    let mut qseg = QsegWriter::new(id, total_docs).expect("qseg");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![
            kw_field(1, "root_tag"),
            kw_field(2, "items.k"),
            kw_field(3, "_quorix_nested_path"),
        ],
    })
    .expect("fields");

    let mut root_posts: BTreeMap<Vec<u8>, Vec<PostingInput>> = BTreeMap::new();
    let mut k_posts: BTreeMap<Vec<u8>, Vec<PostingInput>> = BTreeMap::new();
    let mut path_posts: BTreeMap<Vec<u8>, Vec<PostingInput>> = BTreeMap::new();
    let mut blocks = Vec::with_capacity(parents as usize);
    for p in 0..parents {
        let c0 = p * 3;
        let c1 = c0 + 1;
        let parent = c0 + 2;
        blocks.push(BlockJoinBlock::new(c0, parent).expect("block"));
        root_posts
            .entry(if p % 5 == 0 {
                b"hit".to_vec()
            } else {
                b"other".to_vec()
            })
            .or_default()
            .push(PostingInput::new(parent, 1, 0));
        path_posts
            .entry(b"items".to_vec())
            .or_default()
            .push(PostingInput::new(c0, 1, 0));
        path_posts
            .entry(b"items".to_vec())
            .or_default()
            .push(PostingInput::new(c1, 1, 0));
        k_posts
            .entry(if p % 3 == 0 {
                b"a".to_vec()
            } else {
                b"b".to_vec()
            })
            .or_default()
            .push(PostingInput::new(c0, 1, 0));
        k_posts
            .entry(if p % 4 == 0 {
                b"a".to_vec()
            } else {
                b"c".to_vec()
            })
            .or_default()
            .push(PostingInput::new(c1, 1, 0));
    }

    let mut pw = PostingsSectionWriter::new();
    let mut tw = TermDictSectionWriter::new();
    write_inverted_field(&mut pw, &mut tw, 1, total_docs, root_posts);
    write_inverted_field(&mut pw, &mut tw, 2, total_docs, k_posts);
    write_inverted_field(&mut pw, &mut tw, 3, total_docs, path_posts);
    let (td, _) = tw.finish().expect("dict");
    qseg.add_section(SectionKind::TermDictFst, td)
        .expect("dict sec");
    qseg.add_section(SectionKind::Postings, pw.finish())
        .expect("post sec");
    BlockJoinWriter::from_blocks(total_docs, &blocks)
        .expect("bj")
        .write_to_qseg(&mut qseg)
        .expect("write bj");

    let (raw, _) = qseg.into_bytes().expect("bytes");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open"));
    QsegSegmentReader::from_qseg(reader, None, None).expect("seg")
}

/// Builds a randomized 2-level nested segment (`a` -> `a.b`, plus sibling `c`) with deletes,
/// spanning multiple 1024-doc windows.
fn build_random_two_level_nested_segment(seed: u64, root_count: u32) -> QsegSegmentReader {
    let mut rng = SplitMix64(seed);
    let mut next_doc = 0_u32;
    let mut root_blocks = Vec::new();
    let mut level1_parents = Vec::new();
    let mut a_posts: BTreeMap<Vec<u8>, Vec<PostingInput>> = BTreeMap::new();
    let mut b_posts: BTreeMap<Vec<u8>, Vec<PostingInput>> = BTreeMap::new();
    let mut b_flag_posts: BTreeMap<Vec<u8>, Vec<PostingInput>> = BTreeMap::new();
    let mut c_posts: BTreeMap<Vec<u8>, Vec<PostingInput>> = BTreeMap::new();
    let mut path_posts: BTreeMap<Vec<u8>, Vec<PostingInput>> = BTreeMap::new();
    let mut deleted = Vec::new();
    let tokens = [b"t0".as_slice(), b"t1", b"t2", b"t3"];

    for _ in 0..root_count {
        let block_start = next_doc;
        let a_count = 1 + rng.next_usize(3);
        for _ in 0..a_count {
            let b_count = rng.next_usize(3);
            for _ in 0..b_count {
                let d = next_doc;
                next_doc += 1;
                path_posts
                    .entry(b"a.b".to_vec())
                    .or_default()
                    .push(PostingInput::new(d, 1, 0));
                let tok = tokens[rng.next_usize(tokens.len())];
                b_posts
                    .entry(tok.to_vec())
                    .or_default()
                    .push(PostingInput::new(d, 1, 0));
                let flag: &[u8] = if rng.next_usize(2) == 0 {
                    b"yes"
                } else {
                    b"no"
                };
                b_flag_posts
                    .entry(flag.to_vec())
                    .or_default()
                    .push(PostingInput::new(d, 1, 0));
                if rng.next_usize(7) == 0 {
                    deleted.push(d);
                }
            }
            let a_doc = next_doc;
            next_doc += 1;
            level1_parents.push(a_doc);
            path_posts
                .entry(b"a".to_vec())
                .or_default()
                .push(PostingInput::new(a_doc, 1, 0));
            let tok = tokens[rng.next_usize(tokens.len())];
            a_posts
                .entry(tok.to_vec())
                .or_default()
                .push(PostingInput::new(a_doc, 1, 0));
            if rng.next_usize(9) == 0 {
                deleted.push(a_doc);
            }
        }
        if rng.next_usize(2) == 0 {
            let c_doc = next_doc;
            next_doc += 1;
            level1_parents.push(c_doc);
            path_posts
                .entry(b"c".to_vec())
                .or_default()
                .push(PostingInput::new(c_doc, 1, 0));
            let tok = tokens[rng.next_usize(tokens.len())];
            c_posts
                .entry(tok.to_vec())
                .or_default()
                .push(PostingInput::new(c_doc, 1, 0));
        }
        let root_doc = next_doc;
        next_doc += 1;
        level1_parents.push(root_doc);
        root_blocks.push(BlockJoinBlock::new(block_start, root_doc).expect("root block"));
        if rng.next_usize(10) == 0 {
            deleted.push(root_doc);
        }
    }

    let total_docs = next_doc;
    let id = SegmentUlid::from_bytes([0x42; 16]);
    let mut qseg = QsegWriter::new(id, total_docs).expect("qseg");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![
            kw_field(1, "a.k"),
            kw_field(2, "a.b.k"),
            kw_field(3, "a.b.flag"),
            kw_field(4, "c.k"),
            kw_field(5, "_quorix_nested_path"),
        ],
    })
    .expect("fields");
    let mut pw = PostingsSectionWriter::new();
    let mut tw = TermDictSectionWriter::new();
    write_inverted_field(&mut pw, &mut tw, 1, total_docs, a_posts);
    write_inverted_field(&mut pw, &mut tw, 2, total_docs, b_posts);
    write_inverted_field(&mut pw, &mut tw, 3, total_docs, b_flag_posts);
    write_inverted_field(&mut pw, &mut tw, 4, total_docs, c_posts);
    write_inverted_field(&mut pw, &mut tw, 5, total_docs, path_posts);
    let (td, _) = tw.finish().expect("dict");
    qseg.add_section(SectionKind::TermDictFst, td)
        .expect("dict sec");
    qseg.add_section(SectionKind::Postings, pw.finish())
        .expect("post sec");

    let mut bj = BlockJoinWriter::from_blocks(total_docs, &root_blocks).expect("bj");
    bj.add_nested_level(&level1_parents).expect("level1");
    bj.write_to_qseg(&mut qseg).expect("write bj");

    let (raw, _) = qseg.into_bytes().expect("bytes");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open"));
    let mut live = LiveDocs::new_all_live(id, total_docs).expect("live");
    for d in deleted {
        live.delete(d).expect("del");
    }
    QsegSegmentReader::from_qseg(reader, Some(Arc::new(live)), None).expect("seg")
}

fn build_multi_window_join_segment(parents: u32) -> QsegSegmentReader {
    let total_docs = parents * 3;
    let id = SegmentUlid::from_bytes([0x43; 16]);
    let mut qseg = QsegWriter::new(id, total_docs).expect("qseg");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![
            kw_field(1, "join_field"),
            kw_field(2, "tag"),
            kw_field(3, "text_val"),
        ],
    })
    .expect("fields");

    let mut join_dv: Vec<Option<String>> = vec![None; total_docs as usize];
    let mut tag_posts: BTreeMap<Vec<u8>, Vec<PostingInput>> = BTreeMap::new();
    let mut text_posts: BTreeMap<Vec<u8>, Vec<PostingInput>> = BTreeMap::new();
    let mut ids = IdPrimaryIndexWriter::new();

    for p in 0..parents {
        let p_doc = p * 3;
        let c0 = p_doc + 1;
        let c1 = p_doc + 2;
        let pid = format!("p{p}");
        join_dv[p_doc as usize] = Some("question".to_owned());
        join_dv[c0 as usize] = Some(format!("answer#{pid}"));
        join_dv[c1 as usize] = Some(format!("answer#{pid}"));
        ids.add(
            &pid,
            IdEntry::new(
                p_doc,
                1,
                SeqNo::new(u64::from(p_doc)).expect("seq"),
                PrimaryTerm::INITIAL,
            )
            .expect("entry"),
        )
        .expect("id");
        tag_posts
            .entry(if p % 2 == 0 {
                b"even".to_vec()
            } else {
                b"odd".to_vec()
            })
            .or_default()
            .push(PostingInput::new(p_doc, 1, 0));
        text_posts
            .entry(if p % 3 == 0 {
                b"hit".to_vec()
            } else {
                b"miss".to_vec()
            })
            .or_default()
            .push(PostingInput::new(c0, 1, 0));
        text_posts
            .entry(if p % 4 == 0 {
                b"hit".to_vec()
            } else {
                b"miss".to_vec()
            })
            .or_default()
            .push(PostingInput::new(c1, 1, 0));
    }

    let mut dv = DocValuesSectionWriter::new(total_docs).expect("dv");
    let join_refs: Vec<Option<&[u8]>> = join_dv
        .iter()
        .map(|s| s.as_deref().map(str::as_bytes))
        .collect();
    dv.add_sorted_keyword_column(FieldId::new(1), &join_refs)
        .expect("join dv");
    let (dv_bytes, _) = dv.finish().expect("dv finish");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("dv sec");

    let mut pw = PostingsSectionWriter::new();
    let mut tw = TermDictSectionWriter::new();
    write_inverted_field(&mut pw, &mut tw, 2, total_docs, tag_posts);
    write_inverted_field(&mut pw, &mut tw, 3, total_docs, text_posts);
    let (td, _) = tw.finish().expect("dict");
    qseg.add_section(SectionKind::TermDictFst, td)
        .expect("dict sec");
    qseg.add_section(SectionKind::Postings, pw.finish())
        .expect("post sec");
    qseg.add_section(SectionKind::IdPrimaryIndex, ids.finish().expect("ids"))
        .expect("id sec");

    let (raw, _) = qseg.into_bytes().expect("bytes");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open"));
    QsegSegmentReader::from_qseg(reader, None, None).expect("seg")
}

fn build_multi_window_text_segment(docs: u32) -> QsegSegmentReader {
    let id = SegmentUlid::from_bytes([0x44; 16]);
    let mut qseg = QsegWriter::new(id, docs).expect("qseg");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![text_field(1, "title", true), text_field(2, "body", false)],
    })
    .expect("fields");

    let mut pw = PostingsSectionWriter::new();
    let mut posw = PositionsSectionWriter::new();
    let mut tw = TermDictSectionWriter::new();

    let mut title_alpha = Vec::new();
    let mut title_beta = Vec::new();
    let mut body_alpha = Vec::new();
    let mut body_beta = Vec::new();
    for d in 0..docs {
        if d % 2 == 0 {
            title_alpha.push(PostingInput::new(d, 1, 0));
        }
        if d % 3 == 0 {
            title_beta.push(PostingInput::new(d, 1, 1));
        }
        if d % 5 == 0 {
            body_alpha.push(PostingInput::new(d, 1, 0));
        }
        if d % 4 == 0 {
            body_beta.push(PostingInput::new(d, 1, 0));
        }
    }

    let mut t_entries = BTreeMap::new();
    for (term, posts, pos) in [
        (b"alpha".as_slice(), title_alpha, 0u32),
        (b"beta".as_slice(), title_beta, 1u32),
    ] {
        let p_meta = pw.write_term(&posts, false).expect("post");
        let occs = [PositionOccurrence::position_only(pos)];
        let pos_meta = posw
            .write_term(
                IndexOptions::Positions,
                posts.iter().map(|p| (p.doc_id, occs.as_slice())),
            )
            .expect("pos");
        t_entries.insert(
            term.to_vec(),
            TermMeta::from(&p_meta)
                .with_positions_meta(&pos_meta)
                .expect("with_positions_meta"),
        );
    }
    tw.write_field(
        1,
        u64::from(docs),
        t_entries.iter().map(|(k, m)| (k.as_slice(), *m)),
    )
    .expect("title dict");

    let mut body_terms = BTreeMap::new();
    body_terms.insert(b"alpha".to_vec(), body_alpha);
    body_terms.insert(b"beta".to_vec(), body_beta);
    write_inverted_field(&mut pw, &mut tw, 2, docs, body_terms);

    let (td, _) = tw.finish().expect("dict");
    qseg.add_section(SectionKind::TermDictFst, td)
        .expect("dict sec");
    qseg.add_section(SectionKind::Postings, pw.finish())
        .expect("post sec");
    qseg.add_section(
        SectionKind::PositionsOffsets,
        posw.finish().expect("finish positions"),
    )
    .expect("pos sec");

    let (raw, _) = qseg.into_bytes().expect("bytes");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open"));
    QsegSegmentReader::from_qseg(reader, None, None).expect("seg")
}

fn agg_old_nested(mode: NestedScoreMode, children: &[(u32, f32)], boost: f32) -> f32 {
    let base = match mode {
        NestedScoreMode::None => 0.0,
        NestedScoreMode::Sum => children.iter().map(|(_, s)| f64::from(*s)).sum::<f64>() as f32,
        NestedScoreMode::Avg => {
            if children.is_empty() {
                0.0
            } else {
                (children.iter().map(|(_, s)| f64::from(*s)).sum::<f64>() / children.len() as f64)
                    as f32
            }
        }
        NestedScoreMode::Min => children
            .iter()
            .map(|(_, s)| *s)
            .fold(f32::INFINITY, f32::min),
        NestedScoreMode::Max => children
            .iter()
            .map(|(_, s)| *s)
            .fold(f32::NEG_INFINITY, f32::max),
    };
    base * boost
}

#[test]
fn nested_block_join_resolves_once_and_caches_boundary_child_windows() {
    let _guard = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let seg = build_multi_window_nested_segment(1_500); // 4,500 docs = 5 windows of 1,024
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let q = parse_query_dsl(r#"{"nested":{"path":"items","query":{"term":{"items.k":"a"}}}}"#)
        .expect("parse");

    reset_test_join_counters();
    let res = execute_query_on_segment(&q, &seg, &sec, &analyzers, QueryExecOptions::default())
        .expect("exec");
    assert!(!res.hits.is_empty());
    assert_eq!(test_nested_plan_resolves(), 1);
    assert_eq!(test_nested_child_windows(), 4_500_usize.div_ceil(1_024));
}

#[test]
fn nested_and_joins_skip_resolution_when_must_term_misses() {
    let _guard = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    let nested_seg = build_multi_window_nested_segment(1_200);
    let q_nested = parse_query_dsl(
        r#"{"bool":{"must":[{"term":{"root_tag":"missing"}},{"nested":{"path":"items","query":{"term":{"items.k":"a"}}}}]}}"#,
    )
    .expect("parse");
    reset_test_join_counters();
    let res = execute_query_on_segment(
        &q_nested,
        &nested_seg,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("exec");
    assert!(res.hits.is_empty());
    assert_eq!(test_nested_plan_resolves(), 0);

    let join_seg = build_multi_window_join_segment(900);
    for dsl in [
        r#"{"bool":{"must":[{"term":{"tag":"missing"}},{"has_child":{"type":"answer","query":{"term":{"text_val":"hit"}}}}]}}"#,
        r#"{"bool":{"must":[{"term":{"tag":"missing"}},{"has_parent":{"parent_type":"question","query":{"term":{"tag":"even"}}}}]}}"#,
        r#"{"bool":{"must":[{"term":{"tag":"missing"}},{"parent_id":{"type":"answer","id":"p0"}}]}}"#,
    ] {
        let q = parse_query_dsl(dsl).expect("parse");
        let mut shard_stats = crate::exec::ShardStatsView::from_segments(&[&join_seg], &sec);
        let plan = PreparedShardPlan::from_lowered(
            q,
            &mut shard_stats,
            &[&join_seg],
            &sec,
            &analyzers,
            Bm25Params::default(),
        )
        .expect("plan");
        reset_test_join_counters();
        let mut hits = Vec::new();
        plan.eval_segment_window_range(
            &join_seg,
            &sec,
            &analyzers,
            true,
            None,
            0,
            3,
            None,
            None,
            None,
            None,
            |base_doc, mask, _| {
                mask.for_each_active(|rel| hits.push(base_doc + u32::from(rel)));
                Ok(())
            },
        )
        .expect("exec");
        assert!(hits.is_empty());
        assert_eq!(test_join_resolves(), 0, "dsl={dsl}");
    }
}

#[test]
fn nested_parity_against_old_eval_multi_level_deletes_score_modes_and_bool() {
    let _guard = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let seg = build_random_two_level_nested_segment(0x220_CAFE, 260);
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let bm25 = Bm25Params::default();

    let modes = [
        ("none", NestedScoreMode::None),
        ("sum", NestedScoreMode::Sum),
        ("avg", NestedScoreMode::Avg),
        ("min", NestedScoreMode::Min),
        ("max", NestedScoreMode::Max),
    ];

    for (mode_str, mode_enum) in modes {
        let dsl = format!(
            r#"{{"nested":{{"path":"a.b","score_mode":"{mode_str}","boost":1.7,"query":{{"bool":{{"must":[{{"term":{{"a.b.k":"t0"}}}}],"filter":[{{"term":{{"a.b.flag":"yes"}}}}]}}}}}}}}"#
        );
        let q = parse_query_dsl(&dsl).expect("parse");
        let Query::Nested(ref nq) = q else {
            unreachable!();
        };
        let old_groups =
            nested_match_groups_mode_for_test(nq, &seg, &sec, &analyzers, bm25, 0).expect("old");
        let old_map: BTreeMap<u32, f32> = old_groups
            .into_iter()
            .map(|(p, c)| (p, agg_old_nested(mode_enum, &c, 1.7)))
            .collect();

        let new_res =
            execute_query_on_segment(&q, &seg, &sec, &analyzers, QueryExecOptions::default())
                .expect("new");
        let new_map: BTreeMap<u32, f32> = new_res
            .hits
            .into_iter()
            .map(|h| (h.doc_id, h.score))
            .collect();
        assert_eq!(
            old_map.keys().collect::<Vec<_>>(),
            new_map.keys().collect::<Vec<_>>(),
            "mode={mode_str}"
        );
        for (&doc, &old_s) in &old_map {
            let new_s = new_map[&doc];
            assert!(
                (old_s - new_s).abs() <= 1e-4,
                "mode={mode_str} doc={doc} old={old_s} new={new_s}"
            );
        }
    }

    // Nested-inside-nested (`a` -> `a.b`) with `must_not` on `c`.
    let dsl_nested_in_nested = r#"{
        "bool": {
            "must": [{
                "nested": {
                    "path": "a",
                    "score_mode": "sum",
                    "query": {
                        "nested": {
                            "path": "a.b",
                            "score_mode": "avg",
                            "query": {
                                "bool": {
                                    "must": [{"term": {"a.b.k": "t1"}}],
                                    "must_not": [{"term": {"a.b.flag": "no"}}]
                                }
                            }
                        }
                    }
                }
            }],
            "must_not": [{
                "nested": {
                    "path": "c",
                    "query": {"term": {"c.k": "t2"}}
                }
            }]
        }
    }"#;
    let q_nn = parse_query_dsl(dsl_nested_in_nested).expect("parse");
    let Query::Bool(ref b) = q_nn else {
        unreachable!();
    };
    let Query::Nested(ref outer_nq) = b.must[0] else {
        unreachable!();
    };
    let Query::Nested(ref excl_nq) = b.must_not[0] else {
        unreachable!();
    };
    let old_outer = nested_match_groups_mode_for_test(outer_nq, &seg, &sec, &analyzers, bm25, 0)
        .expect("old outer");
    let old_excl: std::collections::HashSet<u32> =
        nested_match_groups_mode_for_test(excl_nq, &seg, &sec, &analyzers, bm25, 0)
            .expect("old excl")
            .into_iter()
            .map(|(p, _)| p)
            .collect();
    let old_map: BTreeMap<u32, f32> = old_outer
        .into_iter()
        .filter(|(p, _)| !old_excl.contains(p))
        .map(|(p, c)| (p, agg_old_nested(NestedScoreMode::Sum, &c, 1.0)))
        .collect();
    let new_res =
        execute_query_on_segment(&q_nn, &seg, &sec, &analyzers, QueryExecOptions::default())
            .expect("new");
    let new_map: BTreeMap<u32, f32> = new_res
        .hits
        .into_iter()
        .map(|h| (h.doc_id, h.score))
        .collect();
    assert_eq!(
        old_map.keys().collect::<Vec<_>>(),
        new_map.keys().collect::<Vec<_>>()
    );
    for (&doc, &old_s) in &old_map {
        let new_s = new_map[&doc];
        assert!(
            (old_s - new_s).abs() <= 1e-4,
            "doc={doc} old={old_s} new={new_s}"
        );
    }
}

#[test]
fn has_child_has_parent_parent_id_resolve_once_per_segment() {
    let _guard = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let seg = build_multi_window_join_segment(900); // 2,700 docs = 3 windows
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    for (dsl, expected_score) in [
        (
            r#"{"has_child":{"type":"answer","score_mode":"none","boost":2.5,"query":{"term":{"text_val":"hit"}}}}"#,
            Some(2.5_f32),
        ),
        (
            r#"{"has_parent":{"parent_type":"question","score":false,"boost":1.5,"query":{"term":{"tag":"even"}}}}"#,
            Some(1.5_f32),
        ),
        (
            r#"{"parent_id":{"type":"answer","id":"p12","boost":3.0}}"#,
            Some(3.0_f32),
        ),
    ] {
        let q = parse_query_dsl(dsl).expect("parse");
        // Use `from_lowered` directly so `has_child`/`has_parent` keep `resolved: None`,
        // exercising the lazy once-per-segment join resolution path.
        let mut shard_stats = crate::exec::ShardStatsView::from_segments(&[&seg], &sec);
        let plan = PreparedShardPlan::from_lowered(
            q,
            &mut shard_stats,
            &[&seg],
            &sec,
            &analyzers,
            Bm25Params::default(),
        )
        .expect("plan");
        reset_test_join_counters();
        let mut hits = Vec::new();
        plan.eval_segment_window_range(
            &seg,
            &sec,
            &analyzers,
            true,
            None,
            0,
            3,
            None,
            None,
            None,
            None,
            |base_doc, mask, scores| {
                mask.for_each_active(|rel| {
                    hits.push((base_doc + u32::from(rel), scores.0[usize::from(rel)]));
                });
                Ok(())
            },
        )
        .expect("exec");
        assert!(!hits.is_empty(), "dsl={dsl}");
        assert_eq!(test_join_resolves(), 1, "dsl={dsl}");
        if let Some(s) = expected_score {
            for &(_, score) in &hits {
                assert!((score - s).abs() <= 1e-5, "dsl={dsl} score={score}");
            }
        }
    }
}

#[test]
fn intervals_script_and_multi_field_resolve_once_per_segment() {
    let _guard = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let seg = build_multi_window_text_segment(2_500); // 3 windows
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    // intervals script filter
    let q_iv = parse_query_dsl(
        r#"{"intervals":{"title":{"match":{"query":"alpha","filter":{"script":{"source":"interval.start >= 0"}}}}}}"#,
    )
    .expect("parse intervals");
    reset_test_interval_script_compiles();
    let res_iv =
        execute_query_on_segment(&q_iv, &seg, &sec, &analyzers, QueryExecOptions::default())
            .expect("exec intervals");
    assert!(!res_iv.hits.is_empty());
    assert_eq!(test_interval_script_compiles(), 1);

    // cross_fields
    let q_cf = parse_query_dsl(
        r#"{"multi_match":{"query":"alpha beta","fields":["title","body"],"type":"cross_fields"}}"#,
    )
    .expect("parse cross_fields");
    reset_test_multi_field_resolves();
    let res_cf =
        execute_query_on_segment(&q_cf, &seg, &sec, &analyzers, QueryExecOptions::default())
            .expect("exec cross_fields");
    assert!(!res_cf.hits.is_empty());
    assert_eq!(test_cross_fields_resolves(), 1);

    // combined_fields
    let q_comb =
        parse_query_dsl(r#"{"combined_fields":{"query":"alpha beta","fields":["title","body"]}}"#)
            .expect("parse combined_fields");
    reset_test_multi_field_resolves();
    let res_comb =
        execute_query_on_segment(&q_comb, &seg, &sec, &analyzers, QueryExecOptions::default())
            .expect("exec combined_fields");
    assert!(!res_comb.hits.is_empty());
    assert_eq!(test_combined_fields_resolves(), 1);

    // Also confirm direct fallback helpers still work cleanly on window 0.
    let mut stats = crate::exec::QueryExecutionStats::default();
    let mut out_mask = crate::batch::SelectionMask::new_empty();
    let mut out_scores = crate::batch::ScoreBuffer::new();
    let active = crate::batch::SelectionMask::new_all();
    let empty_f = std::collections::HashMap::new();
    let empty_t = std::collections::HashMap::new();
    let Query::MultiMatch(ref mm) = q_cf else {
        unreachable!();
    };
    eval_cross_fields_window(
        mm,
        &seg,
        &sec,
        &analyzers,
        Bm25Params::default(),
        &empty_f,
        &empty_t,
        0,
        &active,
        true,
        &mut out_mask,
        &mut out_scores,
        &mut stats,
    )
    .expect("direct cross_fields");
    assert!(!out_mask.is_empty());
    let Query::CombinedFields(ref cf) = q_comb else {
        unreachable!();
    };
    eval_combined_fields_window(
        cf,
        &seg,
        &sec,
        &analyzers,
        Bm25Params::default(),
        &empty_f,
        &empty_t,
        0,
        &active,
        true,
        &mut out_mask,
        &mut out_scores,
        &mut stats,
    )
    .expect("direct combined_fields");
    assert!(!out_mask.is_empty());
}

#[test]
fn nested_and_join_enforce_request_breaker_and_cancellation() {
    let _guard = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let budget = MemoryBudget::from_total_bytes(64 * 1024 * 1024, MemoryProfile::Balanced);
    let tiny = CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            request: 64,
            ..BreakerLimits::from_budget(&budget)
        },
        0,
    );

    let nested_seg = build_multi_window_nested_segment(1_200);
    let q_nested =
        parse_query_dsl(r#"{"nested":{"path":"items","query":{"term":{"items.k":"a"}}}}"#)
            .expect("parse");
    let plan = PreparedShardPlan::prepare(
        &q_nested,
        &[&nested_seg],
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("plan")
    .with_breakers(Some(tiny.clone()));
    let err = plan.eval_segment_window_range(
        &nested_seg,
        &sec,
        &analyzers,
        true,
        None,
        0,
        4,
        None,
        None,
        None,
        None,
        |_, _, _| Ok(()),
    );
    assert!(
        matches!(err, Err(QuorixError::CircuitBreaking { .. })),
        "expected breaker error for nested on_path, got {err:?}"
    );

    let join_seg = build_multi_window_join_segment(900);
    let q_pid = parse_query_dsl(r#"{"parent_id":{"type":"answer","id":"p12"}}"#).expect("parse");
    let plan_pid = PreparedShardPlan::prepare(
        &q_pid,
        &[&join_seg],
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("plan")
    .with_breakers(Some(tiny));
    let err = plan_pid.eval_segment_window_range(
        &join_seg,
        &sec,
        &analyzers,
        true,
        None,
        0,
        3,
        None,
        None,
        None,
        None,
        |_, _, _| Ok(()),
    );
    assert!(
        matches!(err, Err(QuorixError::CircuitBreaking { .. })),
        "expected breaker error for parent_id bitset, got {err:?}"
    );

    let cancel = CancellationToken::new();
    cancel.cancel();
    let plan_ok = PreparedShardPlan::prepare(
        &q_nested,
        &[&nested_seg],
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("plan");
    let err = plan_ok.eval_segment_window_range(
        &nested_seg,
        &sec,
        &analyzers,
        true,
        Some(&cancel),
        0,
        4,
        None,
        None,
        None,
        None,
        |_, _, _| Ok(()),
    );
    assert!(
        matches!(err, Err(QuorixError::TaskCancelled { .. })),
        "expected TaskCancelled, got {err:?}"
    );
    let _ = (reset_test_knn_score_resolves, test_knn_score_resolves);
}

#[test]
fn nested_three_level_and_skipped_level_parity() {
    let _guard = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = SplitMix64(0x333_BEEF);
    let mut next_doc = 0_u32;
    let mut root_blocks = Vec::new();
    let mut level1_parents = Vec::new();
    let mut level2_parents = Vec::new();
    let mut path_posts: BTreeMap<Vec<u8>, Vec<PostingInput>> = BTreeMap::new();
    let mut c_posts: BTreeMap<Vec<u8>, Vec<PostingInput>> = BTreeMap::new();
    let mut deleted = Vec::new();

    for _ in 0..80_u32 {
        let block_start = next_doc;
        let a_count = 1 + rng.next_usize(2);
        for _ in 0..a_count {
            let b_count = 1 + rng.next_usize(2);
            for _ in 0..b_count {
                let c_count = 1 + rng.next_usize(2);
                for _ in 0..c_count {
                    let d = next_doc;
                    next_doc += 1;
                    path_posts
                        .entry(b"a.b.c".to_vec())
                        .or_default()
                        .push(PostingInput::new(d, 1, 0));
                    let tok = if rng.next_usize(2) == 0 {
                        b"t0".to_vec()
                    } else {
                        b"t1".to_vec()
                    };
                    c_posts
                        .entry(tok)
                        .or_default()
                        .push(PostingInput::new(d, 1, 0));
                    if rng.next_usize(8) == 0 {
                        deleted.push(d);
                    }
                }
                let b_doc = next_doc;
                next_doc += 1;
                level2_parents.push(b_doc);
                path_posts
                    .entry(b"a.b".to_vec())
                    .or_default()
                    .push(PostingInput::new(b_doc, 1, 0));
                if rng.next_usize(9) == 0 {
                    deleted.push(b_doc);
                }
            }
            let a_doc = next_doc;
            next_doc += 1;
            level1_parents.push(a_doc);
            level2_parents.push(a_doc);
            path_posts
                .entry(b"a".to_vec())
                .or_default()
                .push(PostingInput::new(a_doc, 1, 0));
            if rng.next_usize(10) == 0 {
                deleted.push(a_doc);
            }
        }
        let root_doc = next_doc;
        next_doc += 1;
        level1_parents.push(root_doc);
        level2_parents.push(root_doc);
        root_blocks.push(BlockJoinBlock::new(block_start, root_doc).expect("root block"));
        if rng.next_usize(11) == 0 {
            deleted.push(root_doc);
        }
    }

    let total_docs = next_doc;
    let id = SegmentUlid::from_bytes([0x45; 16]);
    let mut qseg = QsegWriter::new(id, total_docs).expect("qseg");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![kw_field(1, "a.b.c.k"), kw_field(2, "_quorix_nested_path")],
    })
    .expect("fields");
    let mut pw = PostingsSectionWriter::new();
    let mut tw = TermDictSectionWriter::new();
    write_inverted_field(&mut pw, &mut tw, 1, total_docs, c_posts);
    write_inverted_field(&mut pw, &mut tw, 2, total_docs, path_posts);
    let (td, _) = tw.finish().expect("dict");
    qseg.add_section(SectionKind::TermDictFst, td)
        .expect("dict sec");
    qseg.add_section(SectionKind::Postings, pw.finish())
        .expect("post sec");

    let mut bj = BlockJoinWriter::from_blocks(total_docs, &root_blocks).expect("bj");
    bj.add_nested_level(&level1_parents).expect("level1");
    bj.add_nested_level(&level2_parents).expect("level2");
    bj.write_to_qseg(&mut qseg).expect("write bj");

    let (raw, _) = qseg.into_bytes().expect("bytes");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open"));
    let mut live = LiveDocs::new_all_live(id, total_docs).expect("live");
    for d in deleted {
        live.delete(d).expect("del");
    }
    let seg = QsegSegmentReader::from_qseg(reader, Some(Arc::new(live)), None).expect("seg");
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let bm25 = Bm25Params::default();

    for (label, dsl) in [
        (
            "skip a.b (a -> a.b.c match_all)",
            r#"{"nested":{"path":"a","query":{"nested":{"path":"a.b.c","query":{"match_all":{}}}}}}"#,
        ),
        (
            "full 3 levels (a -> a.b -> a.b.c)",
            r#"{"nested":{"path":"a","query":{"nested":{"path":"a.b","query":{"nested":{"path":"a.b.c","query":{"term":{"a.b.c.k":"t0"}}}}}}}}"#,
        ),
        (
            "start at a.b (a.b -> a.b.c)",
            r#"{"nested":{"path":"a.b","query":{"nested":{"path":"a.b.c","query":{"term":{"a.b.c.k":"t0"}}}}}}"#,
        ),
        (
            "direct top-level a.b.c",
            r#"{"nested":{"path":"a.b.c","query":{"term":{"a.b.c.k":"t0"}}}}"#,
        ),
    ] {
        let q = parse_query_dsl(dsl).expect("parse");
        let Query::Nested(ref nq) = q else {
            unreachable!();
        };
        let old_docs: Vec<u32> =
            nested_match_groups_mode_for_test(nq, &seg, &sec, &analyzers, bm25, 0)
                .expect("old")
                .into_iter()
                .map(|(p, _)| p)
                .collect();
        assert!(!old_docs.is_empty(), "{label} should have live hits");
        let new_res =
            execute_query_on_segment(&q, &seg, &sec, &analyzers, QueryExecOptions::default())
                .expect("new");
        let new_docs: Vec<u32> = new_res.hits.into_iter().map(|h| h.doc_id).collect();
        assert_eq!(old_docs, new_docs, "parity failed for {label}");
    }
}

fn build_kw_terms_segment(ulid_byte: u8, terms: &[&str]) -> QsegSegmentReader {
    let total_docs = terms.len() as u32;
    let id = SegmentUlid::from_bytes([ulid_byte; 16]);
    let mut qseg = QsegWriter::new(id, total_docs).expect("qseg");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![kw_field(1, "k")],
    })
    .expect("fields");
    let mut posts: BTreeMap<Vec<u8>, Vec<PostingInput>> = BTreeMap::new();
    for (doc, term) in terms.iter().enumerate() {
        posts
            .entry(term.as_bytes().to_vec())
            .or_default()
            .push(PostingInput::new(doc as u32, 1, 0));
    }
    let mut pw = PostingsSectionWriter::new();
    let mut tw = TermDictSectionWriter::new();
    write_inverted_field(&mut pw, &mut tw, 1, total_docs, posts);
    let (td, _) = tw.finish().expect("dict");
    qseg.add_section(SectionKind::TermDictFst, td)
        .expect("dict sec");
    qseg.add_section(SectionKind::Postings, pw.finish())
        .expect("post sec");
    let (raw, _) = qseg.into_bytes().expect("bytes");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open"));
    QsegSegmentReader::from_qseg(reader, None, None).expect("seg")
}

#[test]
fn shard_multi_term_rewrite_bounded_heap_clause_limit_cancel_and_single_walk() {
    let _guard = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let seg0_terms: Vec<String> = (0..10).map(|i| format!("z{i:02}")).collect();
    let seg1_terms: Vec<String> = (0..10).map(|i| format!("a{i:02}")).collect();
    let seg0_refs: Vec<&str> = seg0_terms.iter().map(String::as_str).collect();
    let seg1_refs: Vec<&str> = seg1_terms.iter().map(String::as_str).collect();
    let seg0 = build_kw_terms_segment(0x51, &seg0_refs);
    let seg1 = build_kw_terms_segment(0x52, &seg1_refs);
    let segs: [&dyn quorix_index::SegmentReader; 2] = [&seg0, &seg1];
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();

    // Bounded k-way merge picks global best terms (`a00`, `a01`) without retaining all terms.
    let q_top = parse_query_dsl(r#"{"wildcard":{"k":{"value":"*","rewrite":"top_terms_2"}}}"#)
        .expect("parse");
    crate::multi_term::reset_test_shard_rewrite_max_retained();
    let rewritten =
        crate::exec::rewrite_multi_terms_on_shard(&q_top, &segs, &sec, None, None).expect("rw");
    assert!(
        crate::multi_term::test_shard_rewrite_max_retained() <= segs.len() + 2,
        "retained={}",
        crate::multi_term::test_shard_rewrite_max_retained()
    );
    let Query::Bool(b) = rewritten else {
        panic!("expected bool rewrite, got {rewritten:?}");
    };
    let chosen: Vec<String> = b
        .should
        .iter()
        .map(|c| match c {
            Query::Term(t) => t.value.as_term_string().into_owned(),
            other => panic!("expected term leaf, got {other:?}"),
        })
        .collect();
    assert_eq!(chosen, vec!["a00", "a01"]);

    // `constant_score_boolean` reuses the expanded terms and does NOT walk the dict a second time.
    let q_csb =
        parse_query_dsl(r#"{"wildcard":{"k":{"value":"*","rewrite":"constant_score_boolean"}}}"#)
            .expect("parse");
    let rewritten_csb =
        crate::exec::rewrite_multi_terms_on_shard(&q_csb, &segs, &sec, None, None).expect("rw");
    crate::automaton::reset_test_dict_walks();
    let res = execute_query_on_segment(
        &rewritten_csb,
        &seg0,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("exec");
    assert_eq!(res.hits.len(), 10);
    assert_eq!(crate::automaton::test_dict_walks(), 0);

    // Cancel aborts shard rewrite immediately.
    let cancel = CancellationToken::new();
    cancel.cancel();
    let err = crate::exec::rewrite_multi_terms_on_shard(&q_top, &segs, &sec, Some(&cancel), None);
    assert!(matches!(err, Err(QuorixError::TaskCancelled { .. })));

    // >1,024 unique terms fails during walk with too_many_clauses.
    let many: Vec<String> = (0..1_050).map(|i| format!("t{i:04}")).collect();
    let many_refs: Vec<&str> = many.iter().map(String::as_str).collect();
    let seg_many = build_kw_terms_segment(0x53, &many_refs);
    let err = crate::exec::rewrite_multi_terms_on_shard(&q_csb, &[&seg_many], &sec, None, None);
    assert!(
        err.is_err() && format!("{:?}", err.unwrap_err()).contains("too_many_clauses"),
        "expected too_many_clauses error"
    );
}

#[test]
fn nested_child_geo_shape_cache_lives_for_segment_plan() {
    let _guard = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 1 root parent with 2,500 nested children spanning 3 child windows of 1,024.
    let children = 2_500_u32;
    let total_docs = children + 1;
    let id = SegmentUlid::from_bytes([0x54; 16]);
    let mut qseg = QsegWriter::new(id, total_docs).expect("qseg");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![
            kw_field(1, "_quorix_nested_path"),
            FieldInfoEntry {
                field_id: 2,
                name: "items.area".to_owned(),
                field_type: "geo_shape".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
        ],
    })
    .expect("fields");
    let mut path_posts = BTreeMap::new();
    path_posts.insert(
        b"items".to_vec(),
        (0..children).map(|d| PostingInput::new(d, 1, 0)).collect(),
    );
    let mut pw = PostingsSectionWriter::new();
    let mut tw = TermDictSectionWriter::new();
    write_inverted_field(&mut pw, &mut tw, 1, total_docs, path_posts);
    let (td, _) = tw.finish().expect("dict");
    qseg.add_section(SectionKind::TermDictFst, td)
        .expect("dict sec");
    qseg.add_section(SectionKind::Postings, pw.finish())
        .expect("post sec");
    BlockJoinWriter::from_blocks(
        total_docs,
        &[BlockJoinBlock::new(0, children).expect("block")],
    )
    .expect("bj")
    .write_to_qseg(&mut qseg)
    .expect("write bj");
    let (raw, _) = qseg.into_bytes().expect("bytes");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open"));
    let seg = QsegSegmentReader::from_qseg(reader, None, None).expect("seg");
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    let q = parse_query_dsl(
        r#"{"nested":{"path":"items","query":{"geo_shape":{"items.area":{"shape":{"type":"envelope","coordinates":[[-74.1,40.9],[-73.8,40.6]]},"relation":"WITHIN"}}}}}"#,
    )
    .expect("parse");
    reset_test_join_counters();
    crate::exec::reset_test_geo_shape_bitset_evals();
    let _ = execute_query_on_segment(&q, &seg, &sec, &analyzers, QueryExecOptions::default())
        .expect("exec");
    assert_eq!(test_nested_child_windows(), 3);
    assert_eq!(crate::exec::test_geo_shape_bitset_evals(), 1);
}
