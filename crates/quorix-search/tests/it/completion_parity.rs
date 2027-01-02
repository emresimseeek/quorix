//! Generated parity tests comparing the companion-backed completion lookup against the
//! exhaustive reference lookup across segments, merges, deletes, contexts, fuzzy, regex,
//! `skip_duplicates`, multi-byte/astral text, DLS, FLS, and fallback for old segments.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{DlsFilter, FieldId, FixedBitset, FlsPolicy, SecurityContext, SegmentUlid};
use quorix_index::{
    COMPLETION_LEAF_TAG, CompactionOptions, CompactionResult, CompletionContextDef,
    CompletionContextKind, CompletionSummaryBuilder, DlsBitsetProvider, FieldInfoEntry,
    FieldInfosProto, INDEX_COMPLETION_SUFFIX, IdEntry, IdPrimaryIndexWriter, LiveDocs,
    MergeSegmentInput, PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind, SegmentReader, TermDictSectionWriter, TermMeta, compact_segments,
    completion_leaf_weight, encode_completion_leaf, encode_completion_term, join_completion_tokens,
};
use quorix_query::{AnalyzerRegistry, analyze_suggest_tokens};
use quorix_search::suggest::completion_lookup::{lookup_index, lookup_index_exhaustive};
use quorix_search::{
    CompletionFieldInfo, CompletionFuzzy, CompletionLookupParams, CompletionSuggestSpec,
    ContextFilterValue, ContextQueryItem, ContextQueryValue, FUZZINESS_AUTO, LookupHit,
};

fn ulid(seed: u64) -> SegmentUlid {
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&seed.to_be_bytes());
    b[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(b)
}

struct StaticDls(Arc<FixedBitset>);

impl DlsBitsetProvider for StaticDls {
    fn dls_bitset(&self, _: SegmentUlid, _: &SecurityContext) -> Option<Arc<FixedBitset>> {
        Some(Arc::clone(&self.0))
    }
}

type InputSpec = (String, u32, Vec<(String, String)>);
type HitKey = (String, u32, usize, u32, Vec<(String, Vec<String>)>);

struct DocSpec {
    id: String,
    inputs: Vec<InputSpec>,
    deleted: bool,
}

fn build_completion_qseg(
    seed: u64,
    field_name: &str,
    docs: &[DocSpec],
    context_defs: &[CompletionContextDef],
    with_companion: bool,
    analyzers: &AnalyzerRegistry,
) -> (Arc<QsegReader>, LiveDocs) {
    build_completion_qseg_marked(
        seed,
        field_name,
        docs,
        context_defs,
        with_companion,
        with_companion,
        None,
        analyzers,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_completion_qseg_marked(
    seed: u64,
    field_name: &str,
    docs: &[DocSpec],
    context_defs: &[CompletionContextDef],
    with_companion: bool,
    mark_valid: bool,
    omit_from_companion_doc: Option<u32>,
    analyzers: &AnalyzerRegistry,
) -> (Arc<QsegReader>, LiveDocs) {
    let doc_count = docs.len() as u32;
    let mut qseg = QsegWriter::new(ulid(seed), doc_count).expect("QsegWriter::new");
    let mut raw_terms: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    let mut comp_terms: BTreeMap<Vec<u8>, Vec<u32>> = BTreeMap::new();
    let mut id_writer = IdPrimaryIndexWriter::new();

    for (idx, doc) in docs.iter().enumerate() {
        let doc_id = idx as u32;
        id_writer
            .add(
                doc.id.clone(),
                IdEntry::new(
                    doc_id,
                    1,
                    quorix_common::SeqNo::new(u64::from(doc_id)).expect("seq"),
                    quorix_common::PrimaryTerm::new(1),
                )
                .expect("id entry"),
            )
            .expect("id insert");
        for (input, weight, contexts) in &doc.inputs {
            let encoded = encode_completion_term(input, *weight, contexts);
            raw_terms.entry(encoded).or_default().push(doc_id);
            if with_companion && omit_from_companion_doc != Some(doc_id) {
                let tokens = analyze_suggest_tokens(analyzers, "simple", input).expect("analyze");
                let refs: Vec<(&str, u32)> = tokens
                    .iter()
                    .map(|t| (t.term.as_str(), t.pos_inc))
                    .collect();
                let mut keys = join_completion_tokens(&refs, true, true);
                keys.retain(|k| !k.is_empty());
                for (form_idx, key) in keys.iter().enumerate() {
                    let earlier: Vec<&[u8]> = keys[..form_idx].iter().map(Vec::as_slice).collect();
                    if context_defs.is_empty() {
                        let leaf = encode_completion_leaf(None, key, *weight, input, &earlier);
                        comp_terms.entry(leaf).or_default().push(doc_id);
                    } else {
                        for (cname, cval) in contexts {
                            let cidx = context_defs
                                .iter()
                                .position(|d| &d.name == cname)
                                .expect("ctx def");
                            let leaf = encode_completion_leaf(
                                Some((cidx as u8, cval.as_bytes())),
                                key,
                                *weight,
                                input,
                                &earlier,
                            );
                            comp_terms.entry(leaf).or_default().push(doc_id);
                        }
                    }
                }
            }
        }
    }

    let mut postings = PostingsSectionWriter::new();
    let mut term_dict = TermDictSectionWriter::new();
    let mut fields = vec![FieldInfoEntry {
        field_id: 1,
        name: field_name.to_owned(),
        field_type: "completion".to_owned(),
        multi_valued: true,
        indexed: true,
        doc_values: false,
        stored: false,
        norms: false,
        has_positions: false,
        has_offsets: false,
        analyzer: Some("simple".to_owned()),
        similarity: None,
    }];

    let mut raw_entries: Vec<(Vec<u8>, TermMeta)> = Vec::new();
    for (term, mut dlist) in raw_terms {
        dlist.sort_unstable();
        dlist.dedup();
        let inputs: Vec<PostingInput> = dlist.iter().map(|&d| PostingInput::new(d, 1, 0)).collect();
        let meta = postings.write_term(&inputs, true).expect("raw postings");
        raw_entries.push((term.into_bytes(), TermMeta::from(&meta)));
    }
    term_dict
        .write_field(
            1,
            u64::from(doc_count),
            raw_entries.iter().map(|(b, m)| (b.as_slice(), *m)),
        )
        .expect("write raw field");

    if with_companion {
        fields.push(FieldInfoEntry {
            field_id: 2,
            name: format!("{field_name}{INDEX_COMPLETION_SUFFIX}"),
            field_type: "keyword".to_owned(),
            multi_valued: true,
            indexed: true,
            doc_values: false,
            stored: false,
            norms: false,
            has_positions: false,
            has_offsets: false,
            analyzer: None,
            similarity: None,
        });
        let mut comp_entries: Vec<(Vec<u8>, TermMeta)> = Vec::new();
        let mut summary_builder = CompletionSummaryBuilder::new();
        for (term, mut dlist) in comp_terms {
            assert_eq!(term.first(), Some(&COMPLETION_LEAF_TAG));
            dlist.sort_unstable();
            dlist.dedup();
            let first_doc = dlist[0];
            let inputs: Vec<PostingInput> =
                dlist.iter().map(|&d| PostingInput::new(d, 1, 0)).collect();
            let meta = postings.write_term(&inputs, false).expect("comp postings");
            if let Some(w) = completion_leaf_weight(&term) {
                summary_builder.push(&term[1..], w, first_doc);
            }
            comp_entries.push((term, TermMeta::from(&meta)));
        }
        for (summary_term, anchor_doc) in summary_builder.finish() {
            let single = [PostingInput::new(anchor_doc, 1, 0)];
            let meta = postings
                .write_term(&single, false)
                .expect("summary postings");
            comp_entries.push((summary_term, TermMeta::from(&meta)));
        }
        term_dict
            .write_field(
                2,
                u64::from(doc_count),
                comp_entries.iter().map(|(b, m)| (b.as_slice(), *m)),
            )
            .expect("write companion field");
        if mark_valid {
            qseg.add_valid_completion_companion(2);
        }
    }

    qseg.add_field_infos(&FieldInfosProto {
        fields,
        schema_version: 1,
    })
    .expect("field infos");
    qseg.add_section(SectionKind::Postings, postings.finish())
        .expect("postings section");
    let (td_bytes, _) = term_dict.finish().expect("term dict finish");
    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("term dict section");
    id_writer.write_to_qseg(&mut qseg).expect("add id index");
    let (bytes, _) = qseg.into_bytes().expect("qseg finish");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("QsegReader::open_bytes"));

    let mut live = LiveDocs::new_all_live(reader.segment_ulid(), doc_count).expect("live docs");
    for (idx, doc) in docs.iter().enumerate() {
        if doc.deleted {
            live.delete(idx as u32).expect("delete");
        }
    }
    (reader, live)
}

fn to_reader(qseg: Arc<QsegReader>, live: LiveDocs, dls_hidden: &[u32]) -> Arc<dyn SegmentReader> {
    let dls = if dls_hidden.is_empty() {
        None
    } else {
        let mut allowed = FixedBitset::new_all_set(qseg.doc_count());
        for &d in dls_hidden {
            allowed.clear(d);
        }
        Some(Arc::new(StaticDls(Arc::new(allowed))) as Arc<dyn DlsBitsetProvider>)
    };
    Arc::new(QsegSegmentReader::from_qseg(qseg, Some(Arc::new(live)), dls).expect("segment reader"))
}

fn hits_key(hits: &[LookupHit]) -> Vec<HitKey> {
    hits.iter()
        .map(|h| {
            (
                h.text.clone(),
                h.score.to_bits(),
                h.segment,
                h.doc,
                h.contexts.clone(),
            )
        })
        .collect()
}

fn assert_parity(
    label: &str,
    spec: &CompletionSuggestSpec,
    info: &CompletionFieldInfo,
    params: &CompletionLookupParams<'_>,
    segments: &[Arc<dyn SegmentReader>],
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
) {
    let members: Vec<usize> = (0..segments.len()).collect();
    let fast = lookup_index(spec, info, params, segments, &members, analyzers, sec)
        .unwrap_or_else(|e| panic!("{label}: fast failed: {e}"));
    let slow = lookup_index_exhaustive(spec, info, params, segments, &members, analyzers, sec)
        .unwrap_or_else(|e| panic!("{label}: exhaustive failed: {e}"));
    assert_eq!(
        hits_key(&fast),
        hits_key(&slow),
        "mismatch on {label}\nfast: {fast:?}\nslow: {slow:?}"
    );
}

fn gen_plain_docs(seg_idx: u32, count: u32) -> Vec<DocSpec> {
    let words = [
        "alpha",
        "apricot",
        "apple",
        "avocado",
        "amber",
        "azure",
        "bison",
        "berry",
        "çalış",
        "istanbul",
        "日本",
        "a\u{1F600}",
    ];
    let mut docs = Vec::with_capacity(count as usize);
    for i in 0..count {
        let seed = seg_idx
            .wrapping_mul(1000)
            .wrapping_add(i)
            .wrapping_mul(2654435761);
        let w1 = match i % 5 {
            0 => 0,
            1 => 1,
            2 => 5,
            3 => seed % 20,
            _ => (seed >> 8) % 500,
        };
        let base = words[(i as usize) % words.len()];
        let input1 = match i % 4 {
            0 => format!("{base} {i:03}"),
            1 => base.to_uppercase(),
            2 => base.to_owned(),
            _ => format!("{base} pie"),
        };
        let mut inputs = vec![(input1, w1, Vec::new())];
        if i % 3 == 0 {
            let b2 = words[((i + 1) as usize) % words.len()];
            inputs.push((format!("{b2} {i:03}"), (seed >> 16) % 10, Vec::new()));
        }
        // Delete summary anchor candidates (multiples of 64) and assorted docs.
        let deleted = i % 11 == 0 || i == 0 || i == 64 || i == 128;
        docs.push(DocSpec {
            id: format!("s{seg_idx}_d{i}"),
            inputs,
            deleted,
        });
    }
    docs
}

fn gen_context_docs(seg_idx: u32, count: u32) -> Vec<DocSpec> {
    let cats = ["us", "usa", "uk", "eu", "de", "tr"];
    let words = [
        "alpha", "apple", "apricot", "auto", "berlin", "boston", "çay",
    ];
    let mut docs = Vec::with_capacity(count as usize);
    for i in 0..count {
        let mut ctxs = vec![("cat".to_owned(), cats[(i as usize) % cats.len()].to_owned())];
        if i % 2 == 0 {
            ctxs.push((
                "cat".to_owned(),
                cats[((i + 1) as usize) % cats.len()].to_owned(),
            ));
        }
        let w = match i % 4 {
            0 => 0,
            1 => 3,
            _ => (i * 17) % 100,
        };
        let word = words[(i as usize) % words.len()];
        docs.push(DocSpec {
            id: format!("c{seg_idx}_d{i}"),
            inputs: vec![(format!("{word} {i:02}"), w, ctxs)],
            deleted: i % 9 == 0 || i == 64,
        });
    }
    docs
}

#[test]
fn companion_matches_exhaustive_plain_multi_seg_merge_deletes_dls_fls() {
    let analyzers = AnalyzerRegistry::with_builtins();
    let info = CompletionFieldInfo {
        contexts: Vec::new(),
        analyzer: "simple".to_owned(),
        search_analyzer: "simple".to_owned(),
        preserve_separators: true,
        preserve_position_increments: true,
    };

    let d0 = gen_plain_docs(0, 150);
    let d1 = gen_plain_docs(1, 150);
    let d2 = gen_plain_docs(2, 40);
    let (q0, l0) = build_completion_qseg(1, "suggest", &d0, &[], true, &analyzers);
    let (q1, l1) = build_completion_qseg(2, "suggest", &d1, &[], true, &analyzers);
    let (q2_old, l2_old) = build_completion_qseg(3, "suggest", &d2, &[], false, &analyzers);

    // Merged segment from two companion segments (summary levels rebuilt from surviving leaves).
    let (merged_qseg, merged_live) = {
        let res = compact_segments(
            &[
                MergeSegmentInput::new(Arc::clone(&q0), l0.clone()).expect("in0"),
                MergeSegmentInput::new(Arc::clone(&q1), l1.clone()).expect("in1"),
            ],
            ulid(10),
            &CompactionOptions::default(),
        )
        .expect("compact new+new");
        let CompactionResult::Merged { writer, .. } = res else {
            panic!("expected merged segment");
        };
        let (bytes, _) = writer.into_bytes().expect("merged bytes");
        let q = Arc::new(QsegReader::open_bytes(bytes).expect("open merged"));
        let l = LiveDocs::new_all_live(q.segment_ulid(), q.doc_count()).expect("merged live");
        (q, l)
    };

    // Merging an old segment (no companion) with a new segment drops the companion cleanly.
    let mixed_merged_reader = {
        let res = compact_segments(
            &[
                MergeSegmentInput::new(Arc::clone(&q0), l0.clone()).expect("in0"),
                MergeSegmentInput::new(Arc::clone(&q2_old), l2_old.clone()).expect("in2"),
            ],
            ulid(11),
            &CompactionOptions::default(),
        )
        .expect("compact new+old");
        let CompactionResult::Merged { writer, .. } = res else {
            panic!("expected mixed merged segment");
        };
        let (bytes, _) = writer.into_bytes().expect("mixed bytes");
        let q = Arc::new(QsegReader::open_bytes(bytes).expect("open mixed merged"));
        let l = LiveDocs::new_all_live(q.segment_ulid(), q.doc_count()).expect("mixed live");
        to_reader(q, l, &[])
    };

    let sec = SecurityContext::unrestricted();
    assert!(
        mixed_merged_reader
            .completion_companion("suggest", &sec)
            .is_none(),
        "merging old + new segment must drop incomplete companion"
    );

    let r0 = to_reader(Arc::clone(&q0), l0.clone(), &[]);
    let r1 = to_reader(Arc::clone(&q1), l1.clone(), &[]);
    let r2_old = to_reader(Arc::clone(&q2_old), l2_old.clone(), &[]);
    let rm = to_reader(Arc::clone(&merged_qseg), merged_live.clone(), &[]);

    assert!(r0.completion_companion("suggest", &sec).is_some());
    assert!(rm.completion_companion("suggest", &sec).is_some());
    assert!(r2_old.completion_companion("suggest", &sec).is_none());

    // Companion field stays completely hidden from normal lookups and field listings.
    let comp_name = format!("suggest{INDEX_COMPLETION_SUFFIX}");
    assert_eq!(r0.field_id_by_name(&comp_name, &sec), None);
    assert_eq!(r0.field_info(FieldId::new(2), &sec), None);
    assert!(!r0.scoped_field_names(&sec).contains(&comp_name));

    let layouts: Vec<(&str, Vec<Arc<dyn SegmentReader>>)> = vec![
        ("new_multi", vec![Arc::clone(&r0), Arc::clone(&r1)]),
        ("merged", vec![rm]),
        ("mixed_old_new", vec![r0, r2_old, r1]),
        ("mixed_merged", vec![mixed_merged_reader]),
    ];

    let prefixes = ["a", "ap", "app", "b", "i", "ç", "日", "zzz"];
    let fuzzy_configs: Vec<(&str, Option<CompletionFuzzy>)> = vec![
        ("exact", None),
        (
            "f1_p1",
            Some(CompletionFuzzy {
                fuzziness: 1,
                transpositions: true,
                min_length: 3,
                prefix_length: 1,
                unicode_aware: false,
            }),
        ),
        (
            "f2_p0_notrans",
            Some(CompletionFuzzy {
                fuzziness: 2,
                transpositions: false,
                min_length: 1,
                prefix_length: 0,
                unicode_aware: false,
            }),
        ),
        (
            "fauto_uni",
            Some(CompletionFuzzy {
                fuzziness: FUZZINESS_AUTO,
                transpositions: true,
                min_length: 1,
                prefix_length: 1,
                unicode_aware: true,
            }),
        ),
    ];

    for (layout_name, segs) in &layouts {
        for &prefix in &prefixes {
            for (fname, fuzzy) in &fuzzy_configs {
                for &skip_duplicates in &[false, true] {
                    for &size in &[1usize, 5, 15] {
                        let mut spec = CompletionSuggestSpec::new("suggest")
                            .with_size(size)
                            .with_skip_duplicates(skip_duplicates);
                        spec.fuzzy = fuzzy.clone();
                        let params = CompletionLookupParams {
                            prefix: Some(prefix),
                            regex: None,
                            text: None,
                        };
                        let label = format!(
                            "{layout_name} p={prefix} {fname} dedup={skip_duplicates} size={size}"
                        );
                        assert_parity(&label, &spec, &info, &params, segs, &analyzers, &sec);
                    }
                }
            }
        }
        // Regex parity
        for pattern in ["a.*", "ap.*pie", "b.*", ".*00.*"] {
            for &skip_duplicates in &[false, true] {
                let spec = CompletionSuggestSpec::new("suggest")
                    .with_size(10)
                    .with_skip_duplicates(skip_duplicates);
                let params = CompletionLookupParams {
                    prefix: None,
                    regex: Some(pattern),
                    text: None,
                };
                assert_parity(
                    &format!("{layout_name} regex={pattern} dedup={skip_duplicates}"),
                    &spec,
                    &info,
                    &params,
                    segs,
                    &analyzers,
                    &sec,
                );
            }
        }
    }

    // DLS hiding summary anchors and tied documents.
    let dls_sec = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
        expr_hash: 1,
        raw_query_json: r#"{"match_all":{}}"#.to_owned(),
        has_user_substitution: false,
    });
    let dls_seg = to_reader(Arc::clone(&q0), l0, &[1, 2, 3, 64, 65, 66]);
    for &prefix in &["a", "ap"] {
        let mut spec = CompletionSuggestSpec::new("suggest").with_size(7);
        spec.fuzzy = Some(CompletionFuzzy::default());
        let params = CompletionLookupParams {
            prefix: Some(prefix),
            regex: None,
            text: None,
        };
        assert_parity(
            &format!("dls p={prefix}"),
            &spec,
            &info,
            &params,
            &[Arc::clone(&dls_seg)],
            &analyzers,
            &dls_sec,
        );
    }

    // FLS include: ["suggest"] keeps companion usable; exclude: ["suggest"] rejects.
    let fls_allow =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Include(vec!["suggest".to_owned()]));
    let allow_seg = to_reader(
        Arc::clone(&q0),
        LiveDocs::new_all_live(q0.segment_ulid(), q0.doc_count()).expect("l"),
        &[],
    );
    assert!(
        allow_seg
            .completion_companion("suggest", &fls_allow)
            .is_some()
    );
    assert_parity(
        "fls_allow",
        &CompletionSuggestSpec::new("suggest").with_size(5),
        &info,
        &CompletionLookupParams {
            prefix: Some("a"),
            regex: None,
            text: None,
        },
        &[Arc::clone(&allow_seg)],
        &analyzers,
        &fls_allow,
    );

    let fls_deny =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["suggest".to_owned()]));
    assert!(
        allow_seg
            .completion_companion("suggest", &fls_deny)
            .is_none()
    );
    let denied = lookup_index(
        &CompletionSuggestSpec::new("suggest").with_size(5),
        &info,
        &CompletionLookupParams {
            prefix: Some("a"),
            regex: None,
            text: None,
        },
        &[allow_seg],
        &[0],
        &analyzers,
        &fls_deny,
    );
    assert!(denied.is_err());
}

#[test]
fn unmarked_companion_falls_back_to_scan_and_is_dropped_by_merge() {
    let analyzers = AnalyzerRegistry::with_builtins();
    let info = CompletionFieldInfo {
        contexts: Vec::new(),
        analyzer: "simple".to_owned(),
        search_analyzer: "simple".to_owned(),
        preserve_separators: true,
        preserve_position_increments: true,
    };
    let docs = vec![
        DocSpec {
            id: "a".to_owned(),
            inputs: vec![("alpha kept".to_owned(), 10, Vec::new())],
            deleted: false,
        },
        DocSpec {
            id: "b".to_owned(),
            // Deliberately omitted from the companion field to prove the scan runs.
            inputs: vec![("amber missing from companion".to_owned(), 99, Vec::new())],
            deleted: false,
        },
    ];
    let (qseg, live) =
        build_completion_qseg_marked(99, "suggest", &docs, &[], true, false, Some(1), &analyzers);
    let sec = SecurityContext::unrestricted();
    assert!(
        qseg.footer().valid_completion_companions.is_empty(),
        "test segment must lack the companion marker"
    );
    let reader = to_reader(Arc::clone(&qseg), live.clone(), &[]);
    assert!(
        reader.completion_companion("suggest", &sec).is_none(),
        "unmarked companion must not be trusted"
    );

    let spec = CompletionSuggestSpec::new("suggest").with_size(5);
    let params = CompletionLookupParams {
        prefix: Some("a"),
        regex: None,
        text: None,
    };
    let hits = lookup_index(&spec, &info, &params, &[reader], &[0], &analyzers, &sec)
        .expect("lookup falls back to scan");
    assert_eq!(hits[0].text, "amber missing from companion");
    assert_eq!(hits[0].score, 99.0);
    assert_parity(
        "unmarked_companion",
        &spec,
        &info,
        &params,
        &[to_reader(Arc::clone(&qseg), live.clone(), &[])],
        &analyzers,
        &sec,
    );

    // Force-merge drops the unmarked companion instead of carrying it forward.
    let res = compact_segments(
        &[MergeSegmentInput::new(qseg, live).expect("merge input")],
        ulid(100),
        &CompactionOptions::default(),
    )
    .expect("compact unmarked companion");
    let CompactionResult::Merged { writer, .. } = res else {
        panic!("expected merged segment");
    };
    let (bytes, _) = writer.into_bytes().expect("merged bytes");
    let merged = Arc::new(QsegReader::open_bytes(bytes).expect("open merged"));
    assert!(merged.footer().valid_completion_companions.is_empty());
    let comp_name = format!("suggest{INDEX_COMPLETION_SUFFIX}");
    let infos = merged
        .read_field_infos()
        .expect("read infos")
        .expect("infos present");
    assert!(
        infos.fields.iter().all(|f| f.name != comp_name),
        "merge must drop unmarked companion field"
    );
}

#[test]
fn companion_matches_exhaustive_contexts_prefix_boost_and_overlap() {
    let analyzers = AnalyzerRegistry::with_builtins();
    let defs = vec![CompletionContextDef {
        name: "cat".to_owned(),
        kind: CompletionContextKind::Category,
        path: None,
        precision: 0,
    }];
    let info = CompletionFieldInfo {
        contexts: defs.clone(),
        analyzer: "simple".to_owned(),
        search_analyzer: "simple".to_owned(),
        preserve_separators: true,
        preserve_position_increments: true,
    };
    let d0 = gen_context_docs(0, 140);
    let d1 = gen_context_docs(1, 140);
    let (q0, l0) = build_completion_qseg(21, "suggest", &d0, &defs, true, &analyzers);
    let (q1, l1) = build_completion_qseg(22, "suggest", &d1, &defs, true, &analyzers);
    let segs = vec![to_reader(q0, l0, &[]), to_reader(q1, l1, &[])];
    let sec = SecurityContext::unrestricted();

    let ctx_queries: Vec<(&str, Vec<ContextQueryItem>)> = vec![
        (
            "exact_us",
            vec![ContextQueryItem {
                context: ContextQueryValue::Text("us".to_owned()),
                boost: 1,
                prefix: false,
                precision: None,
                neighbours: Vec::new(),
            }],
        ),
        (
            "prefix_u_overlap_usa_boost",
            vec![
                ContextQueryItem {
                    context: ContextQueryValue::Text("u".to_owned()),
                    boost: 2,
                    prefix: true,
                    precision: None,
                    neighbours: Vec::new(),
                },
                ContextQueryItem {
                    context: ContextQueryValue::Text("usa".to_owned()),
                    boost: 5,
                    prefix: false,
                    precision: None,
                    neighbours: Vec::new(),
                },
            ],
        ),
        (
            "multi_boost",
            vec![
                ContextQueryItem {
                    context: ContextQueryValue::Text("eu".to_owned()),
                    boost: 3,
                    prefix: false,
                    precision: None,
                    neighbours: Vec::new(),
                },
                ContextQueryItem {
                    context: ContextQueryValue::Text("tr".to_owned()),
                    boost: 7,
                    prefix: false,
                    precision: None,
                    neighbours: Vec::new(),
                },
            ],
        ),
    ];

    for (qname, items) in &ctx_queries {
        for &prefix in &["a", "ap", "b", "ç"] {
            for &skip_duplicates in &[false, true] {
                for &fuzzy_on in &[false, true] {
                    let mut spec = CompletionSuggestSpec::new("suggest")
                        .with_size(6)
                        .with_skip_duplicates(skip_duplicates);
                    spec.contexts
                        .insert("cat".to_owned(), ContextFilterValue::Queries(items.clone()));
                    if fuzzy_on {
                        spec.fuzzy = Some(CompletionFuzzy::default());
                    }
                    let params = CompletionLookupParams {
                        prefix: Some(prefix),
                        regex: None,
                        text: None,
                    };
                    assert_parity(
                        &format!("ctx={qname} p={prefix} dedup={skip_duplicates} fuzzy={fuzzy_on}"),
                        &spec,
                        &info,
                        &params,
                        &segs,
                        &analyzers,
                        &sec,
                    );
                }
            }
        }
    }
}

#[test]
fn p2_f1_context_hex_keys_match_exhaustive() {
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let ctx_defs = vec![
        CompletionContextDef {
            name: "other".to_owned(),
            kind: CompletionContextKind::Category,
            path: None,
            precision: 0,
        },
        CompletionContextDef {
            name: "cat".to_owned(),
            kind: CompletionContextKind::Category,
            path: None,
            precision: 0,
        },
    ];
    let info = CompletionFieldInfo {
        analyzer: "keyword".to_owned(),
        search_analyzer: "keyword".to_owned(),
        preserve_separators: true,
        preserve_position_increments: true,
        contexts: ctx_defs.clone(),
    };

    let mut docs = Vec::new();
    // Block 0: 64 low-weight "f" keys ending below "ffffffff0"
    for i in 0..64_u32 {
        docs.push(DocSpec {
            id: format!("b0_{i}"),
            inputs: vec![(
                format!("fa{:06}", i),
                10,
                vec![("cat".to_owned(), "us".to_owned())],
            )],
            deleted: false,
        });
    }
    // Block 1: "ffffffff0" (real weight 50_000, misparsed by auto as u32::MAX - 0xffffffff = 0)
    // plus 63 filler docs with weight 1 so Block 1's summary max_weight is 1.
    docs.push(DocSpec {
        id: "target_fff".to_owned(),
        inputs: vec![(
            "ffffffff0".to_owned(),
            50_000,
            vec![("cat".to_owned(), "us".to_owned())],
        )],
        deleted: false,
    });
    for i in 0..63_u32 {
        docs.push(DocSpec {
            id: format!("b1_{i}"),
            inputs: vec![(
                format!("ffg{:05}", i),
                1,
                vec![("cat".to_owned(), "us".to_owned())],
            )],
            deleted: false,
        });
    }
    // Block 2: a plain leaf with weight 100 that pops ahead of corrupted Block 1 (max_weight=1).
    docs.push(DocSpec {
        id: "decoy".to_owned(),
        inputs: vec![(
            "fzz_decoy".to_owned(),
            100,
            vec![("cat".to_owned(), "us".to_owned())],
        )],
        deleted: false,
    });

    // Directly build using the keyword analyzer so digits '0'/'1' stay intact in analyzed keys.
    let doc_count = docs.len() as u32;
    let mut qseg = QsegWriter::new(ulid(901), doc_count).expect("QsegWriter::new");
    let mut raw_terms: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    let mut comp_terms: BTreeMap<Vec<u8>, Vec<u32>> = BTreeMap::new();
    let mut id_writer = IdPrimaryIndexWriter::new();
    for (idx, doc) in docs.iter().enumerate() {
        let doc_id = idx as u32;
        id_writer
            .add(
                doc.id.clone(),
                IdEntry::new(
                    doc_id,
                    1,
                    quorix_common::SeqNo::new(u64::from(doc_id)).expect("seq"),
                    quorix_common::PrimaryTerm::new(1),
                )
                .expect("id entry"),
            )
            .expect("id insert");
        for (input, weight, contexts) in &doc.inputs {
            raw_terms
                .entry(encode_completion_term(input, *weight, contexts))
                .or_default()
                .push(doc_id);
            for (cname, cval) in contexts {
                let cidx = ctx_defs.iter().position(|d| &d.name == cname).expect("ctx");
                let leaf = encode_completion_leaf(
                    Some((cidx as u8, cval.as_bytes())),
                    input.as_bytes(),
                    *weight,
                    input,
                    &[],
                );
                comp_terms.entry(leaf).or_default().push(doc_id);
            }
        }
    }
    let mut postings = PostingsSectionWriter::new();
    let mut term_dict = TermDictSectionWriter::new();
    let fields = vec![
        FieldInfoEntry {
            field_id: 1,
            name: "suggest".to_owned(),
            field_type: "completion".to_owned(),
            multi_valued: true,
            indexed: true,
            doc_values: false,
            stored: false,
            norms: false,
            has_positions: false,
            has_offsets: false,
            analyzer: Some("keyword".to_owned()),
            similarity: None,
        },
        FieldInfoEntry {
            field_id: 2,
            name: format!("suggest{INDEX_COMPLETION_SUFFIX}"),
            field_type: "keyword".to_owned(),
            multi_valued: true,
            indexed: true,
            doc_values: false,
            stored: false,
            norms: false,
            has_positions: false,
            has_offsets: false,
            analyzer: None,
            similarity: None,
        },
    ];
    let mut raw_entries = Vec::new();
    for (term, mut dlist) in raw_terms {
        dlist.sort_unstable();
        dlist.dedup();
        let inputs: Vec<PostingInput> = dlist.iter().map(|&d| PostingInput::new(d, 1, 0)).collect();
        let meta = postings.write_term(&inputs, true).expect("raw postings");
        raw_entries.push((term.into_bytes(), TermMeta::from(&meta)));
    }
    term_dict
        .write_field(
            1,
            u64::from(doc_count),
            raw_entries.iter().map(|(b, m)| (b.as_slice(), *m)),
        )
        .expect("write raw");
    let mut comp_entries = Vec::new();
    let mut summary_builder = CompletionSummaryBuilder::new();
    for (term, mut dlist) in comp_terms {
        dlist.sort_unstable();
        dlist.dedup();
        let first_doc = dlist[0];
        let inputs: Vec<PostingInput> = dlist.iter().map(|&d| PostingInput::new(d, 1, 0)).collect();
        let meta = postings.write_term(&inputs, false).expect("comp postings");
        if let Some(w) = completion_leaf_weight(&term) {
            summary_builder.push(&term[1..], w, first_doc);
        }
        comp_entries.push((term, TermMeta::from(&meta)));
    }
    for (summary_term, anchor_doc) in summary_builder.finish() {
        let single = [PostingInput::new(anchor_doc, 1, 0)];
        let meta = postings
            .write_term(&single, false)
            .expect("summary postings");
        comp_entries.push((summary_term, TermMeta::from(&meta)));
    }
    term_dict
        .write_field(
            2,
            u64::from(doc_count),
            comp_entries.iter().map(|(b, m)| (b.as_slice(), *m)),
        )
        .expect("write comp");
    qseg.add_valid_completion_companion(2);
    qseg.add_field_infos(&FieldInfosProto {
        fields,
        schema_version: 1,
    })
    .expect("field infos");
    qseg.add_section(SectionKind::Postings, postings.finish())
        .expect("postings");
    let (td_bytes, _) = term_dict.finish().expect("td");
    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("td sec");
    id_writer.write_to_qseg(&mut qseg).expect("ids");
    let (bytes, _) = qseg.into_bytes().expect("finish");
    let qseg = Arc::new(QsegReader::open_bytes(bytes).expect("open"));
    let mut live = LiveDocs::new_all_live(qseg.segment_ulid(), doc_count).expect("live");
    for (idx, doc) in docs.iter().enumerate() {
        if doc.deleted {
            live.delete(idx as u32).expect("delete");
        }
    }
    let segs = vec![to_reader(qseg, live, &[])];

    for &prefix in &["", "d", "deadbeef0", "f", "ffffffff0", "a"] {
        for &size in &[1_usize, 3, 10] {
            for &skip_duplicates in &[false, true] {
                let mut spec = CompletionSuggestSpec::new("suggest")
                    .with_size(size)
                    .with_skip_duplicates(skip_duplicates);
                spec.shard_size = Some(size);
                spec.contexts.insert(
                    "cat".to_owned(),
                    ContextFilterValue::Queries(vec![ContextQueryItem {
                        context: ContextQueryValue::Text("us".to_owned()),
                        boost: 1,
                        prefix: false,
                        precision: None,
                        neighbours: Vec::new(),
                    }]),
                );
                let params = CompletionLookupParams {
                    prefix: Some(prefix),
                    regex: None,
                    text: None,
                };
                assert_parity(
                    &format!("f1 p={prefix} size={size} dedup={skip_duplicates}"),
                    &spec,
                    &info,
                    &params,
                    &segs,
                    &analyzers,
                    &sec,
                );
            }
        }
    }
}

#[test]
fn p2_f2_stacked_synonyms_sharing_order_match_exhaustive() {
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let info = CompletionFieldInfo {
        analyzer: "simple".to_owned(),
        search_analyzer: "simple".to_owned(),
        preserve_separators: true,
        preserve_position_increments: true,
        contexts: Vec::new(),
    };

    // Build a segment manually with stacked synonym leaf `earlier_forms = ["new york"]` on doc 0
    // sharing order `"ny"` with doc 1 (weight 10, no earlier_forms), while doc 2 `"nz"` has weight 50.
    let doc_count = 3_u32;
    let mut qseg = QsegWriter::new(ulid(902), doc_count).expect("QsegWriter::new");
    let mut id_writer = IdPrimaryIndexWriter::new();
    let mut raw_terms: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    let mut comp_terms: BTreeMap<Vec<u8>, Vec<u32>> = BTreeMap::new();

    let entries = [
        (
            "d0",
            "NY",
            100_u32,
            b"ny".as_slice(),
            vec![b"new york".as_slice()],
        ),
        ("d1", "ny", 10_u32, b"ny".as_slice(), vec![]),
        ("d2", "nz", 50_u32, b"nz".as_slice(), vec![]),
    ];
    for (i, (id, input, weight, key, earlier)) in entries.iter().enumerate() {
        let doc_id = i as u32;
        id_writer
            .add(
                (*id).to_owned(),
                IdEntry::new(
                    doc_id,
                    1,
                    quorix_common::SeqNo::new(u64::from(doc_id)).expect("seq"),
                    quorix_common::PrimaryTerm::new(1),
                )
                .expect("id entry"),
            )
            .expect("id insert");
        let encoded = encode_completion_term(input, *weight, &[]);
        raw_terms.entry(encoded).or_default().push(doc_id);
        let leaf = encode_completion_leaf(None, key, *weight, input, earlier);
        comp_terms.entry(leaf).or_default().push(doc_id);
    }

    let mut postings = PostingsSectionWriter::new();
    let mut term_dict = TermDictSectionWriter::new();
    let fields = vec![
        FieldInfoEntry {
            field_id: 1,
            name: "suggest".to_owned(),
            field_type: "completion".to_owned(),
            multi_valued: true,
            indexed: true,
            doc_values: false,
            stored: false,
            norms: false,
            has_positions: false,
            has_offsets: false,
            analyzer: Some("simple".to_owned()),
            similarity: None,
        },
        FieldInfoEntry {
            field_id: 2,
            name: format!("suggest{INDEX_COMPLETION_SUFFIX}"),
            field_type: "keyword".to_owned(),
            multi_valued: true,
            indexed: true,
            doc_values: false,
            stored: false,
            norms: false,
            has_positions: false,
            has_offsets: false,
            analyzer: None,
            similarity: None,
        },
    ];
    let mut raw_entries = Vec::new();
    for (term, dlist) in raw_terms {
        let inputs: Vec<PostingInput> = dlist.iter().map(|&d| PostingInput::new(d, 1, 0)).collect();
        let meta = postings.write_term(&inputs, true).expect("raw postings");
        raw_entries.push((term.into_bytes(), TermMeta::from(&meta)));
    }
    term_dict
        .write_field(
            1,
            u64::from(doc_count),
            raw_entries.iter().map(|(b, m)| (b.as_slice(), *m)),
        )
        .expect("raw field");
    let mut comp_entries = Vec::new();
    for (term, dlist) in comp_terms {
        let inputs: Vec<PostingInput> = dlist.iter().map(|&d| PostingInput::new(d, 1, 0)).collect();
        let meta = postings.write_term(&inputs, false).expect("comp postings");
        comp_entries.push((term, TermMeta::from(&meta)));
    }
    term_dict
        .write_field(
            2,
            u64::from(doc_count),
            comp_entries.iter().map(|(b, m)| (b.as_slice(), *m)),
        )
        .expect("comp field");
    qseg.add_valid_completion_companion(2);
    qseg.add_field_infos(&FieldInfosProto {
        fields,
        schema_version: 1,
    })
    .expect("field infos");
    qseg.add_section(SectionKind::Postings, postings.finish())
        .expect("postings");
    let (td_bytes, _) = term_dict.finish().expect("td");
    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("td sec");
    id_writer.write_to_qseg(&mut qseg).expect("ids");
    let (bytes, _) = qseg.into_bytes().expect("finish");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open"));
    let live = LiveDocs::new_all_live(reader.segment_ulid(), doc_count).expect("live");
    let segs = vec![to_reader(reader, live, &[])];

    // Fast path must pop OrderGroup("ny") (upper 100), filter d0 via earlier_forms ("new york"
    // matches prefix "n"), and NOT stream d1 (weight 10) before d2 ("nz", weight 50).
    for &size in &[1_usize, 2, 3] {
        for &skip_duplicates in &[false, true] {
            let mut spec = CompletionSuggestSpec::new("suggest")
                .with_size(size)
                .with_skip_duplicates(skip_duplicates);
            spec.shard_size = Some(size);
            let params = CompletionLookupParams {
                prefix: Some("n"),
                regex: None,
                text: None,
            };
            let fast =
                lookup_index(&spec, &info, &params, &segs, &[0], &analyzers, &sec).expect("fast");
            assert_eq!(
                fast[0].text,
                "nz",
                "f2 size={size} dedup={skip_duplicates}: expected nz (50) before ny (10), got {:?}",
                fast.iter().map(|h| (&h.text, h.score)).collect::<Vec<_>>()
            );
            assert_eq!(fast[0].score, 50.0);
        }
    }
}

#[test]
fn p2_f3_non_ascii_fuzzy_scores_use_code_points() {
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let info = CompletionFieldInfo {
        analyzer: "simple".to_owned(),
        search_analyzer: "simple".to_owned(),
        preserve_separators: true,
        preserve_position_increments: true,
        contexts: Vec::new(),
    };
    let docs = vec![
        DocSpec {
            id: "tr1".to_owned(),
            inputs: vec![("şirketler".to_owned(), 10, vec![])],
            deleted: false,
        },
        DocSpec {
            id: "fr1".to_owned(),
            inputs: vec![("café".to_owned(), 10, vec![])],
            deleted: false,
        },
    ];
    let (qseg, live) = build_completion_qseg(903, "suggest", &docs, &[], true, &analyzers);
    let segs = vec![to_reader(qseg, live, &[])];

    let fuzzy = CompletionFuzzy {
        unicode_aware: true,
        min_length: 3,
        prefix_length: 1,
        ..Default::default()
    };
    let spec = CompletionSuggestSpec::new("suggest")
        .with_size(5)
        .with_fuzzy(fuzzy);

    // With unicode_aware=true and default AUTO fuzziness (max_edits=1), the shortest
    // accepted prefix of "şirketler" for "şirket" is "şirke" (5 code points,
    // path_score(10, 5) = 50.0), not 0 bytes (path_score(10, 0) = 10.0).
    let params_tr = CompletionLookupParams {
        prefix: Some("şirket"),
        regex: None,
        text: None,
    };
    let fast_tr =
        lookup_index(&spec, &info, &params_tr, &segs, &[0], &analyzers, &sec).expect("fast");
    let exh_tr = lookup_index_exhaustive(&spec, &info, &params_tr, &segs, &[0], &analyzers, &sec)
        .expect("exh");
    assert_eq!(fast_tr.len(), 1);
    assert_eq!(exh_tr.len(), 1);
    assert!(
        (fast_tr[0].score - 50.0).abs() < 1e-4,
        "fast unicode_aware score for şirket -> şirketler: got {}, expected 50.0",
        fast_tr[0].score
    );
    assert!(
        (exh_tr[0].score - 50.0).abs() < 1e-4,
        "exhaustive unicode_aware score for şirket -> şirketler: got {}, expected 50.0",
        exh_tr[0].score
    );

    let params_fr = CompletionLookupParams {
        prefix: Some("café"),
        regex: None,
        text: None,
    };
    let fast_fr =
        lookup_index(&spec, &info, &params_fr, &segs, &[0], &analyzers, &sec).expect("fast");
    let exh_fr = lookup_index_exhaustive(&spec, &info, &params_fr, &segs, &[0], &analyzers, &sec)
        .expect("exh");
    // AUTO fuzziness is max_edits=1 -> shortest accepted prefix is "caf" (3 code points,
    // path_score(10, 3) = 30.0).
    assert!(
        (fast_fr[0].score - 30.0).abs() < 1e-4,
        "fast unicode_aware score for café -> café: got {}, expected 30.0",
        fast_fr[0].score
    );
    assert!(
        (exh_fr[0].score - 30.0).abs() < 1e-4,
        "exhaustive unicode_aware score for café -> café: got {}, expected 30.0",
        exh_fr[0].score
    );
}
