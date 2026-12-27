//! Deterministic segment-byte parity and memory measurement for `TermDictArena` and flush
//! encoding across repeated terms, long shared-prefix terms, empty values, multi-valued gaps,
//! nested documents, duplicate ids, in-buffer deletes, all four `index_options`, non-ASCII text,
//! and index sorting.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use quorix_analysis::{Analyzer, TokenEmitter, TokenFilter, TokenRef, WhitespaceTokenizer};
use quorix_common::{
    FieldId, PrimaryTerm, QuorixClock, SegmentUlid, SeqNo, ShardId, SimClock, SimRng,
};
use quorix_http::segment_sink::SearchSegmentSink;
use quorix_index::dwpt::{
    ConcurrencyCheck, DocOpType, DwptBuffer, DwptDocument, DwptFieldValue, DwptFlushSink, DwptPool,
    DwptPoolConfig, NestedChild, TextFieldOptions,
};
use quorix_index::id_index::DocumentId;
use quorix_index::{
    IndexSortMissing, IndexSortMode, IndexSortOrder, IndexSortPlan, IndexSortSpec, QsegReader,
    SectionKind, SegmentIndexSortField,
};

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

struct DupSynonymFilter;

impl TokenFilter for DupSynonymFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
        if token.text == "fast" {
            out.emit_synonym(token, "quick", 1);
        }
    }
}

struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        ((self.next_u64() >> 33) as usize) % bound
    }
}

fn fixed_ulid(seed: u64) -> SegmentUlid {
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&seed.to_be_bytes());
    b[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(b)
}

fn golden_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("tmp")
        .join("compact-terms-golden")
}

fn compare_or_save(name: &str, bytes: &[u8]) {
    let mode = std::env::var("COMPACT_GOLDEN_MODE").unwrap_or_default();
    if mode.is_empty() {
        return;
    }
    let dir = golden_dir();
    let path = dir.join(format!("{name}.qseg"));
    if mode == "write" {
        fs::create_dir_all(&dir).expect("create golden dir");
        fs::write(&path, bytes).expect("write golden qseg");
        eprintln!(
            "GOLDEN WRITE {name}: len={} fnv={:#018x}",
            bytes.len(),
            fnv1a_64(bytes)
        );
    } else if mode == "verify" {
        let expected = fs::read(&path).expect("read golden qseg");
        if expected != bytes {
            let old_r = QsegReader::open_owned(expected.clone()).expect("old qseg");
            let new_r = QsegReader::open_owned(bytes.to_vec()).expect("new qseg");
            let mut details = format!(
                "len old={} new={}, fnv old={:#018x} new={:#018x}\n",
                expected.len(),
                bytes.len(),
                fnv1a_64(&expected),
                fnv1a_64(bytes)
            );
            for kind in [
                SectionKind::FieldInfos,
                SectionKind::TermDictFst,
                SectionKind::Postings,
                SectionKind::PositionsOffsets,
                SectionKind::DocValues,
                SectionKind::BkdPoints,
                SectionKind::StoredFields,
                SectionKind::Norms,
                SectionKind::IdPrimaryIndex,
                SectionKind::BlockJoinMeta,
            ] {
                let ob = old_r.section_bytes(kind).unwrap_or(&[]);
                let nb = new_r.section_bytes(kind).unwrap_or(&[]);
                if ob != nb {
                    details.push_str(&format!(
                        "  DIFF {kind:?}: len old={} new={} fnv old={:#018x} new={:#018x}\n",
                        ob.len(),
                        nb.len(),
                        fnv1a_64(ob),
                        fnv1a_64(nb)
                    ));
                }
            }
            panic!("golden mismatch for {name}:\n{details}");
        }
        eprintln!(
            "GOLDEN VERIFY OK {name}: len={} fnv={:#018x}",
            bytes.len(),
            fnv1a_64(bytes)
        );
    }
}

fn configure_dwpt(dwpt: &mut DwptBuffer) {
    let syn = Arc::new(
        Analyzer::builder(WhitespaceTokenizer::new())
            .token_filter(DupSynonymFilter)
            .build(),
    );
    dwpt.set_field_text_options(
        FieldId::new(0),
        TextFieldOptions {
            norms: false,
            freqs: false,
            positions: false,
            offsets: false,
            ..TextFieldOptions::default()
        },
    );
    dwpt.set_field_text_options(
        FieldId::new(1),
        TextFieldOptions {
            norms: true,
            freqs: true,
            positions: false,
            offsets: false,
            ..TextFieldOptions::default()
        },
    );
    // Field 2 uses default positions-only with norms.
    dwpt.set_field_text_options(
        FieldId::new(3),
        TextFieldOptions {
            norms: true,
            freqs: true,
            positions: true,
            offsets: false,
            position_increment_gap: Some(5),
            ..TextFieldOptions::default()
        },
    );
    dwpt.set_field_analyzer(FieldId::new(3), "ws_syn", syn);
    dwpt.set_field_text_options(
        FieldId::new(4),
        TextFieldOptions {
            norms: true,
            freqs: true,
            positions: true,
            offsets: true,
            ..TextFieldOptions::default()
        },
    );
}

fn build_rich_dwpt(seed: u64, with_nested: bool) -> DwptBuffer {
    let mut dwpt = DwptBuffer::new(fixed_ulid(seed));
    configure_dwpt(&mut dwpt);
    let mut rng = Lcg(0xC0DE_5EED_1234_5678 ^ seed);
    let vocab: Vec<String> = vec![
        "the".into(),
        "a".into(),
        "fast".into(),
        "quick".into(),
        "rust".into(),
        "search".into(),
        "İstanbul".into(),
        "ışık".into(),
        "日本語".into(),
        "🚀🔥".into(),
        "prefix01_short".into(),
        "prefix01_alpha_beta_gamma".into(),
        format!("prefix01_{}", "x".repeat(96)),
        format!("prefix01_{}", "y".repeat(240)),
        "prefix01_中文_end".into(),
        "z".into(),
        "z0".into(),
        "z\u{00e9}".into(),
    ];

    let mut seq = 0u64;
    for i in 0..220u32 {
        let mut words = Vec::new();
        // Guarantee "the" appears across >128 docs (exercises BP128 + skip list + larger slices).
        let rep = 1 + rng.next_usize(4);
        for _ in 0..rep {
            words.push("the".to_owned());
        }
        let extra = rng.next_usize(14);
        for _ in 0..extra {
            words.push(vocab[rng.next_usize(vocab.len())].clone());
        }
        if i % 7 == 0 {
            words.push(format!("hapax_{i}_{}", "a".repeat(i as usize % 30)));
        }
        let text_a = if i % 11 == 0 {
            String::new()
        } else if i % 13 == 0 {
            "   ".to_owned()
        } else {
            words.join(" ")
        };
        let text_b = if i % 3 == 0 {
            "fast rust İstanbul 🚀🔥 日本語 ışık".to_owned()
        } else {
            "the prefix01_alpha_beta_gamma z0".to_owned()
        };
        let kw_a = if i % 9 == 0 {
            "".to_owned()
        } else if i % 10 == 0 {
            format!("kw\0part_{i}")
        } else if i % 5 == 0 {
            "prefix01_kw_repeat".to_owned()
        } else {
            format!("kw_{}", "k".repeat((i as usize % 80) + 1))
        };
        let sort_val = ((i as i64 * 37) % 97) - 48;
        let fields = [
            (FieldId::new(0), "f_docs", DwptFieldValue::Text(&text_a)),
            (FieldId::new(1), "f_freqs", DwptFieldValue::Text(&text_a)),
            (FieldId::new(2), "f_pos", DwptFieldValue::Text(&text_a)),
            (FieldId::new(2), "f_pos", DwptFieldValue::Text(&text_b)),
            (FieldId::new(3), "f_pos_gap", DwptFieldValue::Text(&text_a)),
            (FieldId::new(3), "f_pos_gap", DwptFieldValue::Text(&text_b)),
            (FieldId::new(4), "f_off", DwptFieldValue::Text(&text_a)),
            (FieldId::new(4), "f_off", DwptFieldValue::Text(&text_b)),
            (FieldId::new(5), "f_kw", DwptFieldValue::Keyword(&kw_a)),
            (FieldId::new(5), "f_kw", DwptFieldValue::Keyword(&kw_a)),
            (
                FieldId::new(6),
                "f_bool",
                DwptFieldValue::Boolean(i % 2 == 0),
            ),
            (
                FieldId::new(6),
                "f_bool",
                DwptFieldValue::Boolean(i % 2 == 0),
            ),
            (FieldId::new(7), "sort_num", DwptFieldValue::Long(sort_val)),
        ];
        let raw = format!(r#"{{"i":{i},"s":{sort_val}}}"#);
        let id_str = if i == 15 {
            "dup-id".to_owned()
        } else {
            format!("doc-{i:04}")
        };
        let doc = DwptDocument {
            id: DocumentId::user_provided(id_str).expect("id"),
            op_type: DocOpType::Index,
            concurrency: ConcurrencyCheck::None,
            primary_term: PrimaryTerm::INITIAL,
            fields: &fields,
            raw_source: raw.as_bytes(),
        };
        if with_nested && i == 20 {
            let child_fields_1 = [
                (
                    FieldId::new(2),
                    "f_pos",
                    DwptFieldValue::Text("nested child one the"),
                ),
                (FieldId::new(7), "sort_num", DwptFieldValue::Long(5)),
            ];
            let child_fields_2 = [
                (
                    FieldId::new(2),
                    "f_pos",
                    DwptFieldValue::Text("deep leaf nested 🚀"),
                ),
                (FieldId::new(7), "sort_num", DwptFieldValue::Long(6)),
            ];
            let children: Vec<NestedChild<'_>> = vec![
                (br#"{"d":2}"#.as_slice(), 2u8, child_fields_2.as_slice()),
                (br#"{"d":1}"#.as_slice(), 1u8, child_fields_1.as_slice()),
            ];
            dwpt.index_document_with_nested_children(
                &doc,
                &children,
                SeqNo::new(seq).expect("seq"),
                1,
            )
            .expect("index nested");
            seq += 1;
        } else {
            dwpt.index_document(&doc, SeqNo::new(seq).expect("seq"), 1)
                .expect("index");
            seq += 1;
        }
    }
    // Duplicate id in the same buffer.
    let dup_fields = [
        (
            FieldId::new(0),
            "f_docs",
            DwptFieldValue::Text("updated dup"),
        ),
        (
            FieldId::new(1),
            "f_freqs",
            DwptFieldValue::Text("updated dup"),
        ),
        (
            FieldId::new(2),
            "f_pos",
            DwptFieldValue::Text("updated dup the"),
        ),
        (
            FieldId::new(4),
            "f_off",
            DwptFieldValue::Text("updated dup 🚀"),
        ),
        (FieldId::new(7), "sort_num", DwptFieldValue::Long(-99)),
    ];
    let dup_doc = DwptDocument {
        id: DocumentId::user_provided("dup-id").expect("id"),
        op_type: DocOpType::Index,
        concurrency: ConcurrencyCheck::None,
        primary_term: PrimaryTerm::INITIAL,
        fields: &dup_fields,
        raw_source: br#"{"dup":2}"#,
    };
    dwpt.index_document(&dup_doc, SeqNo::new(seq).expect("seq"), 2)
        .expect("dup");
    dwpt
}

fn verify_arena_invariants(dwpt: &DwptBuffer) {
    let f_pos = dwpt.field(FieldId::new(2)).expect("f_pos");
    let arena = f_pos.term_dict();
    assert!(!arena.has_offsets());
    let sorted = arena.sorted_term_ids();
    assert_eq!(sorted.len(), arena.term_count());
    for pair in sorted.windows(2) {
        let a = arena.term_bytes(pair[0]).expect("term a");
        let b = arena.term_bytes(pair[1]).expect("term b");
        assert!(a < b, "unsorted terms: {a:?} >= {b:?}");
    }
    let f_off = dwpt.field(FieldId::new(4)).expect("f_off");
    assert!(f_off.term_dict().has_offsets());
    let f_kw = dwpt.field(FieldId::new(5)).expect("f_kw");
    assert!(f_kw.term_dict().lookup_term("kw\0part_10").is_some());
    assert!(f_kw.term_dict().lookup_term("").is_some());
}

#[test]
fn flushed_segment_matches_golden_across_all_index_options_and_edge_cases() {
    // 1. Unsorted with nested children + duplicate id.
    let dwpt = build_rich_dwpt(0x11, true);
    verify_arena_invariants(&dwpt);
    let sink = SearchSegmentSink::with_capture(true);
    let info = sink.flush_dwpt(&dwpt).expect("flush unsorted");
    let (bytes, _) = sink.take_captured(info.segment_ulid).expect("captured");
    compare_or_save("unsorted_rich", &bytes);
    let reader = QsegReader::open_owned(bytes.to_vec()).expect("reopen");
    assert_eq!(reader.doc_count(), 222);

    // 2. Index-sorted without nested children.
    let dwpt_sorted = build_rich_dwpt(0x22, false);
    let sink_sorted = SearchSegmentSink::with_capture(true);
    sink_sorted.set_index_sort(Some(IndexSortPlan {
        spec: IndexSortSpec::new(vec![SegmentIndexSortField::new(
            "sort_num",
            IndexSortOrder::Asc,
            IndexSortMissing::Last,
        )])
        .expect("sort spec"),
        modes: vec![IndexSortMode::Min],
    }));
    let info_s = sink_sorted.flush_dwpt(&dwpt_sorted).expect("flush sorted");
    let (bytes_s, _) = sink_sorted
        .take_captured(info_s.segment_ulid)
        .expect("captured");
    compare_or_save("sorted_rich", &bytes_s);

    // 3. DwptPool with duplicate ids and in-buffer delete tombstone.
    let sink_pool = Arc::new(SearchSegmentSink::with_capture(true));
    let cfg = DwptPoolConfig::new("idx", ShardId::new(0), 64 * 1024 * 1024)
        .with_max_active_dwpts(1)
        .with_doc_lock_stripes(64)
        .with_version_map_shards(16);
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let pool = DwptPool::with_clock_and_rng(
        cfg,
        Arc::clone(&sink_pool) as Arc<dyn DwptFlushSink>,
        clock,
        Box::new(SimRng::from_seed(11)),
        Box::new(SimRng::from_seed(22)),
    )
    .expect("pool");
    for i in 0..40u32 {
        let id = if i == 10 {
            "same".to_owned()
        } else {
            format!("p-{i:03}")
        };
        let txt = format!("alpha beta the gamma {i} İstanbul");
        let fields = [(FieldId::new(0), "body", DwptFieldValue::Text(&txt))];
        let doc = DwptDocument {
            id: DocumentId::user_provided(id).expect("id"),
            op_type: DocOpType::Index,
            concurrency: ConcurrencyCheck::None,
            primary_term: PrimaryTerm::INITIAL,
            fields: &fields,
            raw_source: br#"{"a":1}"#,
        };
        pool.index_document(&doc).expect("pool index");
    }
    let dup_fields = [(
        FieldId::new(0),
        "body",
        DwptFieldValue::Text("alpha replaced"),
    )];
    let dup_doc = DwptDocument {
        id: DocumentId::user_provided("p-005").expect("id"),
        op_type: DocOpType::Index,
        concurrency: ConcurrencyCheck::None,
        primary_term: PrimaryTerm::INITIAL,
        fields: &dup_fields,
        raw_source: br#"{"a":2}"#,
    };
    pool.index_document(&dup_doc).expect("pool dup");
    pool.delete_document("p-007", PrimaryTerm::INITIAL, ConcurrencyCheck::None)
        .expect("pool del");
    let flushed = pool.refresh().expect("refresh");
    assert_eq!(flushed.len(), 1);
    let (bytes_p, _) = sink_pool
        .take_captured(flushed[0].segment_ulid)
        .expect("captured pool");
    compare_or_save("pool_dup_delete", &bytes_p);
}

#[test]
#[ignore = "micro measurement run explicitly with --ignored --nocapture"]
fn measure_term_dict_bytes_per_occurrence_and_speed() {
    let mut rng = Lcg(0xBEEF_CAFE_2026_1227);
    let vocab_size = 8_000usize;
    let vocab: Vec<String> = (0..vocab_size)
        .map(|i| {
            if i < 20 {
                format!("sw{i}")
            } else {
                format!("term_{i:05}")
            }
        })
        .collect();

    // Sample Zipf-like token stream: 500 docs x 1,500 tokens = 750,000 occurrences.
    let doc_count = 500u32;
    let tokens_per_doc = 1_500usize;
    let mut docs_text = Vec::with_capacity(doc_count as usize);
    for _ in 0..doc_count {
        let mut s = String::with_capacity(tokens_per_doc * 10);
        for t in 0..tokens_per_doc {
            if t > 0 {
                s.push(' ');
            }
            let r = rng.next_usize(100);
            let idx = if r < 35 {
                rng.next_usize(20)
            } else if r < 70 {
                20 + rng.next_usize(500)
            } else {
                520 + rng.next_usize(vocab_size - 520)
            };
            s.push_str(&vocab[idx]);
        }
        docs_text.push(s);
    }

    for (label, offsets) in [("positions_only", false), ("with_offsets", true)] {
        let mut dwpt = DwptBuffer::new(fixed_ulid(if offsets { 2 } else { 1 }));
        dwpt.set_field_text_options(
            FieldId::new(0),
            TextFieldOptions {
                offsets,
                ..TextFieldOptions::default()
            },
        );
        let t0 = Instant::now();
        for (i, text) in docs_text.iter().enumerate() {
            let fields = [(FieldId::new(0), "body", DwptFieldValue::Text(text))];
            let doc = DwptDocument {
                id: DocumentId::user_provided(format!("t-{i}")).expect("id"),
                op_type: DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::INITIAL,
                fields: &fields,
                raw_source: text.as_bytes(),
            };
            dwpt.index_document(&doc, SeqNo::new(i as u64).expect("seq"), 1)
                .expect("index");
        }
        let idx_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let f = dwpt.field(FieldId::new(0)).expect("body");
        let td = f.term_dict();
        let cap = td.capacity_bytes();
        let occs = td.position_count();
        let postings = td.posting_count();
        let terms = td.term_count();
        let est = dwpt.estimated_bytes();
        let docs_per_204m = (204.8 * 1024.0 * 1024.0) / (est as f64 / f64::from(doc_count));
        let t1 = Instant::now();
        let sink = SearchSegmentSink::with_capture(false);
        let _ = sink.flush_dwpt(&dwpt).expect("flush");
        let flush_ms = t1.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "MEASURE {label}: docs={doc_count} terms={terms} postings={postings} occs={occs} \
             td_cap_mib={:.2} bytes_per_occ={:.2} est_mib={:.2} proj_docs_per_204mib={:.0} \
             idx_ms={idx_ms:.1} flush_ms={flush_ms:.1}",
            cap as f64 / (1024.0 * 1024.0),
            cap as f64 / occs as f64,
            est as f64 / (1024.0 * 1024.0),
            docs_per_204m,
        );
    }
}
