//! 100,000-document hot-path performance regression tests for query execution.
//!
//! Verifies exact result sets and bounded execution time for:
//! - `match_phrase` (persistent lockstep positions readers + bulk posting intersection)
//! - `bool` with term filters + numeric range filters (Doc Values SIMD / cached BKD bitsets)
//! - match / top-k routing fast paths

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{FieldId, SecurityContext, SegmentUlid};
use quorix_index::{
    BkdFieldBuilder, BkdKeyKind, BkdSectionWriter, DocValuesSectionWriter, FieldBm25Stats,
    FieldInfoEntry, FieldInfosProto, IndexOptions, NormsWriter, PositionOccurrence,
    PositionsSectionWriter, PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind, TermDictSectionWriter, TermMeta, int_to_byte4,
};
use quorix_query::{
    QueryExecOptions, execute_query_on_segment, execute_top_k_on_segment, parse_query_dsl,
};

#[cfg(miri)]
const DOCS: u32 = 256;
#[cfg(not(miri))]
const DOCS: u32 = 100_000;

fn ulid(seed: u64) -> SegmentUlid {
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&seed.to_be_bytes());
    b[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(b)
}

fn field_entry(
    fid: u32,
    name: &str,
    field_type: &str,
    indexed: bool,
    dv: bool,
    norms: bool,
    positions: bool,
) -> FieldInfoEntry {
    FieldInfoEntry {
        field_id: fid,
        name: name.to_owned(),
        field_type: field_type.to_owned(),
        multi_valued: false,
        indexed,
        doc_values: dv,
        stored: false,
        norms,
        has_positions: positions,
        has_offsets: false,
        analyzer: if field_type == "text" {
            Some("standard".to_owned())
        } else {
            None
        },
        similarity: if field_type == "text" {
            Some("BM25".to_owned())
        } else {
            None
        },
    }
}

const TITLE_FILLERS: &[&str] = &[
    "coffee", "barista", "grinder", "roaster", "morning", "latte", "brew", "crema",
];
const DESC_FILLERS: &[&str] = &[
    "shoes", "runner", "training", "race", "road", "mountain", "gear", "socks",
];

fn price_of(d: u32) -> i64 {
    (u64::from(d).wrapping_mul(37) % 10_000) as i64
}

fn size_of(d: u32) -> i64 {
    (u64::from(d).wrapping_mul(13) % 50) as i64
}

fn build_segment() -> QsegSegmentReader {
    let doc_count = DOCS;
    let id = ulid(42_100);
    let mut qseg = QsegWriter::new(id, doc_count).expect("qseg writer");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field_entry(1, "title", "text", true, false, true, false),
            field_entry(2, "description", "text", true, false, true, true),
            field_entry(3, "status", "keyword", true, true, false, false),
            field_entry(4, "tag", "keyword", true, true, false, false),
            field_entry(5, "price", "long", true, true, false, false),
            field_entry(6, "size", "long", true, false, false, false),
        ],
    })
    .expect("field infos");

    let mut title_map: BTreeMap<&'static str, BTreeMap<u32, Vec<u32>>> = BTreeMap::new();
    let mut desc_map: BTreeMap<&'static str, BTreeMap<u32, Vec<u32>>> = BTreeMap::new();
    let mut status_map: BTreeMap<&'static str, Vec<u32>> = BTreeMap::new();
    let mut tag_map: BTreeMap<&'static str, Vec<u32>> = BTreeMap::new();
    let mut title_norms = Vec::with_capacity(doc_count as usize);
    let mut desc_norms = Vec::with_capacity(doc_count as usize);
    let mut title_dc = 0_u64;
    let mut title_ttf = 0_u64;
    let mut desc_dc = 0_u64;
    let mut desc_ttf = 0_u64;
    let mut prices: Vec<Option<i64>> = Vec::with_capacity(doc_count as usize);
    let mut sizes: Vec<Option<i64>> = Vec::with_capacity(doc_count as usize);

    for d in 0..doc_count {
        let mut title: Vec<&'static str> = Vec::with_capacity(4);
        if d % 2 == 0 {
            title.push("espresso");
        }
        if d % 3 == 0 {
            title.push("machine");
        }
        title.push(TITLE_FILLERS[(d as usize) % TITLE_FILLERS.len()]);
        let tlen = title.len() as u32;
        title_norms.push(int_to_byte4(tlen));
        title_dc += 1;
        title_ttf += u64::from(tlen);
        for (pos, term) in title.iter().enumerate() {
            title_map
                .entry(*term)
                .or_default()
                .entry(d)
                .or_default()
                .push(pos as u32);
        }

        let desc: Vec<&'static str> = if d % 37 == 0 {
            vec!["marathon", "trail", "running"]
        } else {
            let base = (d as usize) % DESC_FILLERS.len();
            vec![
                DESC_FILLERS[base],
                DESC_FILLERS[(base + 1) % DESC_FILLERS.len()],
                DESC_FILLERS[(base + 2) % DESC_FILLERS.len()],
                DESC_FILLERS[(base + 3) % DESC_FILLERS.len()],
            ]
        };
        let dlen = desc.len() as u32;
        desc_norms.push(int_to_byte4(dlen));
        desc_dc += 1;
        desc_ttf += u64::from(dlen);
        for (pos, term) in desc.iter().enumerate() {
            desc_map
                .entry(*term)
                .or_default()
                .entry(d)
                .or_default()
                .push(pos as u32);
        }

        let status = if d % 2 == 0 { "active" } else { "archived" };
        status_map.entry(status).or_default().push(d);
        let tag = if d % 6 == 0 { "a" } else { "b" };
        tag_map.entry(tag).or_default().push(d);
        prices.push(Some(price_of(d)));
        sizes.push(Some(size_of(d)));
    }

    let mut postings_writer = PostingsSectionWriter::new();
    let mut positions_writer = PositionsSectionWriter::new();
    let mut term_dict_writer = TermDictSectionWriter::new();

    let mut write_text_field = |fid: u32,
                                map: &BTreeMap<&'static str, BTreeMap<u32, Vec<u32>>>,
                                norms: &[u8],
                                with_positions: bool| {
        let mut entries: Vec<(Vec<u8>, TermMeta)> = Vec::with_capacity(map.len());
        for (term, per_doc) in map {
            let mut postings = Vec::with_capacity(per_doc.len());
            let mut pos_inputs = Vec::with_capacity(per_doc.len());
            for (&d, positions) in per_doc {
                let tf = positions.len() as u32;
                postings.push(PostingInput::new(d, tf, norms[d as usize]));
                let occs: Vec<PositionOccurrence> = positions
                    .iter()
                    .map(|&p| PositionOccurrence::position_only(p))
                    .collect();
                pos_inputs.push((d, occs));
            }
            let pmeta = postings_writer
                .write_term(&postings, true)
                .expect("write postings");
            let mut meta = TermMeta::from(&pmeta);
            if with_positions {
                let posmeta = positions_writer
                    .write_term(
                        IndexOptions::Positions,
                        pos_inputs.iter().map(|(d, v)| (*d, v.as_slice())),
                    )
                    .expect("write positions");
                meta = meta.with_positions_meta(&posmeta).expect("positions meta");
            }
            entries.push((term.as_bytes().to_vec(), meta));
        }
        term_dict_writer
            .write_field(
                fid,
                u64::from(doc_count),
                entries.iter().map(|(k, m)| (k.as_slice(), *m)),
            )
            .expect("write field");
    };

    write_text_field(1, &title_map, &title_norms, false);
    write_text_field(2, &desc_map, &desc_norms, true);

    for (fid, map) in [(3_u32, &status_map), (4_u32, &tag_map)] {
        let mut entries: Vec<(Vec<u8>, TermMeta)> = Vec::with_capacity(map.len());
        for (term, docs) in map {
            let postings: Vec<PostingInput> =
                docs.iter().map(|&d| PostingInput::new(d, 1, 0)).collect();
            let pmeta = postings_writer
                .write_term(&postings, false)
                .expect("write keyword postings");
            entries.push((term.as_bytes().to_vec(), TermMeta::from(&pmeta)));
        }
        term_dict_writer
            .write_field(
                fid,
                u64::from(doc_count),
                entries.iter().map(|(k, m)| (k.as_slice(), *m)),
            )
            .expect("write keyword field");
    }

    let (term_dict_bytes, _) = term_dict_writer.finish().expect("term dict");
    let postings_bytes = postings_writer.finish();
    let positions_bytes = positions_writer.finish().expect("positions");

    let mut dv_writer = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    let status_vals: Vec<Option<&str>> = (0..doc_count)
        .map(|d| Some(if d % 2 == 0 { "active" } else { "archived" }))
        .collect();
    let tag_vals: Vec<Option<&str>> = (0..doc_count)
        .map(|d| Some(if d % 6 == 0 { "a" } else { "b" }))
        .collect();
    dv_writer
        .add_sorted_keyword_column(FieldId::new(3), &status_vals)
        .expect("status dv");
    dv_writer
        .add_sorted_keyword_column(FieldId::new(4), &tag_vals)
        .expect("tag dv");
    dv_writer
        .add_i64_column(FieldId::new(5), &prices)
        .expect("price dv");
    dv_writer
        .add_i64_column(FieldId::new(6), &sizes)
        .expect("size dv");
    let (dv_bytes, _) = dv_writer.finish().expect("dv finish");

    let mut bkd_writer = BkdSectionWriter::new();
    let mut price_bkd =
        BkdFieldBuilder::with_max_points_in_leaf(FieldId::new(5), BkdKeyKind::I64, 16)
            .expect("price bkd");
    for (d, p) in prices.iter().enumerate() {
        if let Some(v) = p {
            price_bkd.add_i64(d as u32, *v).expect("add price");
        }
    }
    bkd_writer
        .add_field_builder(price_bkd)
        .expect("add price bkd");
    let bkd_bytes = bkd_writer.finish().expect("bkd finish");

    let mut norms_writer = NormsWriter::new(doc_count).expect("norms writer");
    norms_writer
        .add_field(FieldId::new(1), title_norms)
        .expect("title norms");
    norms_writer
        .add_field(FieldId::new(2), desc_norms)
        .expect("desc norms");

    qseg.set_field_stats(vec![
        FieldBm25Stats {
            field_id: 1,
            doc_count: title_dc,
            sum_total_term_freq: title_ttf,
            sum_doc_freq: title_map.values().map(|m| m.len() as u64).sum(),
        },
        FieldBm25Stats {
            field_id: 2,
            doc_count: desc_dc,
            sum_total_term_freq: desc_ttf,
            sum_doc_freq: desc_map.values().map(|m| m.len() as u64).sum(),
        },
    ]);
    qseg.add_section(SectionKind::TermDictFst, term_dict_bytes)
        .expect("add term dict");
    qseg.add_section(SectionKind::Postings, postings_bytes)
        .expect("add postings");
    qseg.add_section(SectionKind::PositionsOffsets, positions_bytes)
        .expect("add positions");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");
    qseg.add_section(SectionKind::BkdPoints, bkd_bytes)
        .expect("add bkd");
    norms_writer.finish_into_qseg(&mut qseg).expect("add norms");

    let (raw, _) = qseg.into_bytes().expect("qseg bytes");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
    QsegSegmentReader::from_qseg(reader, None, None).expect("segment reader")
}

fn budget(debug_ms: u64, release_ms: u64) -> Duration {
    Duration::from_millis(if cfg!(debug_assertions) {
        debug_ms
    } else {
        release_ms
    })
}

#[test]
fn hundred_k_match_phrase_bool_ranges_and_topk_match_fast_and_exact() {
    let seg = build_segment();
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();
    let opts = QueryExecOptions::default();

    // 1. match_phrase: exact contiguous phrase in `description`.
    let phrase_q = parse_query_dsl(r#"{"match_phrase":{"description":"marathon trail running"}}"#)
        .expect("parse phrase");
    let t = Instant::now();
    let phrase_res =
        execute_query_on_segment(&phrase_q, &seg, &sec, &analyzers, opts).expect("exec phrase");
    let phrase_elapsed = t.elapsed();
    let expected_phrase: Vec<u32> = (0..DOCS).filter(|d| d % 37 == 0).collect();
    let mut got_phrase: Vec<u32> = phrase_res.hits.iter().map(|h| h.doc_id).collect();
    got_phrase.sort_unstable();
    assert_eq!(got_phrase, expected_phrase);
    assert_eq!(
        phrase_res.stats.positions_decoded_docs,
        expected_phrase.len() as u64
    );

    // 2. bool must-match + 2 term filters + 2 numeric range filters.
    let bool_q = parse_query_dsl(
        r#"{
            "bool": {
                "must": [{"match": {"title": "espresso"}}],
                "filter": [
                    {"term": {"status": "active"}},
                    {"term": {"tag": "a"}},
                    {"range": {"price": {"gte": 100, "lte": 5000}}},
                    {"range": {"size": {"gte": 5, "lte": 40}}}
                ]
            }
        }"#,
    )
    .expect("parse bool");
    let t = Instant::now();
    let bool_res =
        execute_query_on_segment(&bool_q, &seg, &sec, &analyzers, opts).expect("exec bool");
    let bool_elapsed = t.elapsed();
    let expected_bool: Vec<u32> = (0..DOCS)
        .filter(|&d| {
            d % 6 == 0 && (100..=5000).contains(&price_of(d)) && (5..=40).contains(&size_of(d))
        })
        .collect();
    let mut got_bool: Vec<u32> = bool_res.hits.iter().map(|h| h.doc_id).collect();
    got_bool.sort_unstable();
    assert_eq!(got_bool, expected_bool);

    // 3. match_fulltext top-k uses the MaxScore fast path for 2-clause disjunctions.
    let match_q =
        parse_query_dsl(r#"{"match":{"title":"Espresso Machine"}}"#).expect("parse match");
    let t = Instant::now();
    let mut top_opts = quorix_query::TopKSearchOptions::new(&analyzers, &sec);
    top_opts.size = 20;
    let top_res = execute_top_k_on_segment(&match_q, &seg, top_opts).expect("exec top-k match");
    let match_elapsed = t.elapsed();
    assert_eq!(top_res.hits.len(), 20);
    assert_eq!(
        top_res.strategy,
        quorix_query::DisjunctionStrategy::MaxScoreBulk
    );
    assert_eq!(top_res.total_hits.value, 10_000.min(u64::from(DOCS)));
    assert_eq!(
        top_res.total_hits.relation,
        quorix_query::TotalHitsRelation::Gte
    );

    #[cfg(not(miri))]
    {
        assert!(
            phrase_elapsed < budget(300, 20),
            "match_phrase on {DOCS} docs took {phrase_elapsed:?}"
        );
        assert!(
            bool_elapsed < budget(500, 20),
            "bool_filter_range on {DOCS} docs took {bool_elapsed:?}"
        );
        assert!(
            match_elapsed < budget(300, 20),
            "match top-k on {DOCS} docs took {match_elapsed:?}"
        );
    }
}
