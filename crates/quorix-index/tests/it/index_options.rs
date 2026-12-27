//! Integration tests for text `index_options` (`docs`, `freqs`, `positions`, `offsets`) in
//! `DwptBuffer` and mixed-segment merges.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{FieldId, PrimaryTerm, SegmentUlid, SeqNo};
use quorix_index::{
    CompactionOptions, CompactionResult, ConcurrencyCheck, DocOpType, DocumentId, DwptBuffer,
    DwptDocument, DwptFieldValue, FieldInfoEntry, FieldInfosProto, IndexOptions, LiveDocs,
    MergeSegmentInput, PositionOccurrence, PositionsSectionReader, PositionsSectionWriter,
    PostingInput, PostingsSectionWriter, QsegReader, QsegWriter, SectionKind,
    TERM_FLAG_HAS_OFFSETS, TERM_FLAG_HAS_POSITIONS, TermDictSectionReader, TermDictSectionWriter,
    TermMeta, TextFieldOptions, compact_segments,
};
use quorix_storage::MmapSlice;

fn ulid(seed: u64) -> SegmentUlid {
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&seed.to_be_bytes());
    b[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(b)
}

#[test]
fn dwpt_buffer_honours_index_options_and_avoids_offset_storage_by_default() {
    let mut dwpt = DwptBuffer::new(ulid(1));
    dwpt.set_field_text_options(
        FieldId::new(0),
        TextFieldOptions {
            freqs: false,
            positions: false,
            ..TextFieldOptions::default()
        },
    );
    dwpt.set_field_text_options(
        FieldId::new(1),
        TextFieldOptions {
            positions: false,
            ..TextFieldOptions::default()
        },
    );
    // Field 2 uses default `TextFieldOptions` (positions only).
    dwpt.set_field_text_options(
        FieldId::new(3),
        TextFieldOptions {
            offsets: true,
            ..TextFieldOptions::default()
        },
    );
    let text = "alpha beta alpha gamma delta epsilon";
    let fields = [
        (FieldId::new(0), "docs_only", DwptFieldValue::Text(text)),
        (FieldId::new(1), "freqs_only", DwptFieldValue::Text(text)),
        (FieldId::new(2), "pos_only", DwptFieldValue::Text(text)),
        (FieldId::new(3), "with_offsets", DwptFieldValue::Text(text)),
    ];
    let doc = DwptDocument {
        id: DocumentId::user_provided("d1").expect("id"),
        op_type: DocOpType::Index,
        concurrency: ConcurrencyCheck::None,
        primary_term: PrimaryTerm::INITIAL,
        fields: &fields,
        raw_source: b"{}",
    };
    dwpt.index_document(&doc, SeqNo::new(0).expect("seq"), 1)
        .expect("index");

    let f_docs = dwpt.field(FieldId::new(0)).expect("docs");
    assert!(!f_docs.to_field_info().has_positions && !f_docs.to_field_info().has_offsets);
    assert_eq!(f_docs.term_dict().position_count(), 0);
    assert_eq!(
        f_docs.to_bm25_stats().expect("stats").sum_total_term_freq,
        5
    );

    let f_freqs = dwpt.field(FieldId::new(1)).expect("freqs");
    assert!(!f_freqs.to_field_info().has_positions && !f_freqs.to_field_info().has_offsets);
    assert_eq!(f_freqs.term_dict().position_count(), 0);
    assert_eq!(
        f_freqs.to_bm25_stats().expect("stats").sum_total_term_freq,
        6
    );

    let f_pos = dwpt.field(FieldId::new(2)).expect("pos");
    assert!(f_pos.to_field_info().has_positions && !f_pos.to_field_info().has_offsets);
    assert!(!f_pos.term_dict().has_offsets());
    assert_eq!(f_pos.term_dict().position_count(), 6);
    assert_eq!(
        f_pos.term_dict().positions_for_term_doc("beta", 0),
        vec![(1, 0, 0)]
    );

    let f_off = dwpt.field(FieldId::new(3)).expect("off");
    assert!(f_off.to_field_info().has_positions && f_off.to_field_info().has_offsets);
    assert!(f_off.term_dict().has_offsets());
    assert_eq!(
        f_off.term_dict().positions_for_term_doc("beta", 0),
        vec![(1, 6, 10)]
    );

    assert!(
        f_pos.term_dict().capacity_bytes() < f_off.term_dict().capacity_bytes(),
        "positions-only field must not allocate offset storage: pos={} off={}",
        f_pos.term_dict().capacity_bytes(),
        f_off.term_dict().capacity_bytes(),
    );
}

fn build_single_field_segment(
    seg_ulid: SegmentUlid,
    index_options: IndexOptions,
    terms: &[(&str, u32)],
) -> Arc<QsegReader> {
    let mut qw = QsegWriter::new(seg_ulid, 1).expect("writer");
    qw.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![FieldInfoEntry {
            field_id: 1,
            name: "body".to_owned(),
            field_type: "text".to_owned(),
            multi_valued: false,
            indexed: true,
            doc_values: false,
            stored: false,
            norms: false,
            has_positions: index_options.has_positions(),
            has_offsets: index_options.has_offsets(),
            analyzer: Some("standard".to_owned()),
            similarity: Some("BM25".to_owned()),
        }],
    })
    .expect("field infos");

    let mut post_w = PostingsSectionWriter::new();
    let mut pos_w = PositionsSectionWriter::new();
    let mut td_w = TermDictSectionWriter::new();
    let has_freqs = index_options != IndexOptions::Docs;
    let mut entries = Vec::with_capacity(terms.len());
    for &(term, pos) in terms {
        let pm = post_w
            .write_term(&[PostingInput::new(0, 1, 0)], has_freqs)
            .expect("posting");
        let mut meta = TermMeta::from(&pm);
        if index_options.has_positions() {
            let occ = if index_options.has_offsets() {
                PositionOccurrence::with_offsets(pos, pos * 5, pos * 5 + 4)
            } else {
                PositionOccurrence::position_only(pos)
            };
            let pos_meta = pos_w
                .write_term(index_options, [(0, [occ].as_slice())])
                .expect("pos");
            meta = meta.with_positions_meta(&pos_meta).expect("attach pos");
        }
        entries.push((term.as_bytes().to_vec(), meta));
    }
    td_w.write_field(1, 1, entries.iter().map(|(k, m)| (k.as_slice(), *m)))
        .expect("td");
    qw.add_section(SectionKind::TermDictFst, td_w.finish().expect("td fin").0)
        .expect("s1");
    qw.add_section(SectionKind::Postings, post_w.finish())
        .expect("s2");
    if !pos_w.is_empty() {
        qw.add_section(
            SectionKind::PositionsOffsets,
            pos_w.finish().expect("pos fin"),
        )
        .expect("s3");
    }
    let (bytes, _) = qw.into_bytes().expect("bytes");
    Arc::new(QsegReader::open_slice(MmapSlice::from_memory(Arc::from(bytes))).expect("open"))
}

#[test]
fn mixed_merges_drop_dead_offset_and_position_streams_for_all_terms() {
    let seg_off = build_single_field_segment(
        ulid(10),
        IndexOptions::Offsets,
        &[("common", 0), ("old_only", 1)],
    );
    let seg_pos = build_single_field_segment(
        ulid(11),
        IndexOptions::Positions,
        &[("common", 2), ("new_only", 3)],
    );
    let seg_docs = build_single_field_segment(ulid(12), IndexOptions::Docs, &[("common", 0)]);

    let options = CompactionOptions {
        merge_parallelism: 1,
        ..CompactionOptions::default()
    };

    // Merging offsets + positions must strip offsets from every term, including `old_only`.
    let inputs = vec![
        MergeSegmentInput::new(
            Arc::clone(&seg_off),
            LiveDocs::new_all_live(ulid(10), 1).expect("ld"),
        )
        .expect("in off"),
        MergeSegmentInput::new(
            Arc::clone(&seg_pos),
            LiveDocs::new_all_live(ulid(11), 1).expect("ld"),
        )
        .expect("in pos"),
    ];
    let CompactionResult::Merged { writer, .. } =
        compact_segments(&inputs, ulid(20), &options).expect("merge off+pos")
    else {
        panic!("expected merged segment");
    };
    let (bytes, _) = writer.into_bytes().expect("bytes");
    let merged = QsegReader::open_slice(MmapSlice::from_memory(Arc::from(bytes))).expect("open");
    let fi = merged.read_field_infos().expect("fi").expect("some fi");
    assert!(fi.fields[0].has_positions && !fi.fields[0].has_offsets);

    let td = TermDictSectionReader::open_from_qseg(&merged).expect("td");
    let pos_r = PositionsSectionReader::open(
        merged
            .section_bytes(SectionKind::PositionsOffsets)
            .expect("pos section"),
    )
    .expect("pos_r");
    let body = td.field(1).expect("field").expect("some field");
    let mut terms = BTreeMap::new();
    let mut it = body.iter_all();
    while let Some((t, m)) = it.next_ref().expect("next") {
        terms.insert(String::from_utf8(t.to_vec()).expect("utf8"), m);
    }
    for name in ["common", "new_only", "old_only"] {
        let meta = terms[name];
        assert_ne!(meta.flags & TERM_FLAG_HAS_POSITIONS, 0, "{name}");
        assert_eq!(meta.flags & TERM_FLAG_HAS_OFFSETS, 0, "{name}");
        assert_eq!(meta.start_offsets_len, 0, "{name}");
        assert_eq!(meta.len_offsets_len, 0, "{name}");
    }
    let mut occs = Vec::new();
    let mut old_only_reader = pos_r
        .open_term(&terms["old_only"].to_term_positions_meta())
        .expect("old_only");
    old_only_reader
        .collect_doc_occurrences(1, &mut occs)
        .expect("read");
    assert_eq!(occs, [PositionOccurrence::position_only(1)]);

    // Old offsets segment stays readable with its original offsets intact.
    let old_td = TermDictSectionReader::open_from_qseg(&seg_off).expect("old td");
    let old_meta = old_td
        .field(1)
        .expect("old f")
        .expect("some")
        .seek_exact(b"old_only")
        .expect("seek")
        .expect("found");
    assert_ne!(old_meta.flags & TERM_FLAG_HAS_OFFSETS, 0);

    // Merging positions + docs drops positions from every term and omits empty Section 3.
    let inputs_pd = vec![
        MergeSegmentInput::new(
            Arc::clone(&seg_pos),
            LiveDocs::new_all_live(ulid(11), 1).expect("ld"),
        )
        .expect("in pos"),
        MergeSegmentInput::new(
            Arc::clone(&seg_docs),
            LiveDocs::new_all_live(ulid(12), 1).expect("ld"),
        )
        .expect("in docs"),
    ];
    let CompactionResult::Merged { writer, .. } =
        compact_segments(&inputs_pd, ulid(21), &options).expect("merge pos+docs")
    else {
        panic!("expected merged segment");
    };
    let (bytes_pd, _) = writer.into_bytes().expect("bytes");
    let merged_pd =
        QsegReader::open_slice(MmapSlice::from_memory(Arc::from(bytes_pd))).expect("open");
    let fi_pd = merged_pd.read_field_infos().expect("fi").expect("some fi");
    assert!(!fi_pd.fields[0].has_positions && !fi_pd.fields[0].has_offsets);
    assert!(
        merged_pd
            .section_entry(SectionKind::PositionsOffsets)
            .is_none(),
        "empty PositionsOffsets section should not be emitted"
    );
    let td_pd = TermDictSectionReader::open_from_qseg(&merged_pd).expect("td");
    let body_pd = td_pd.field(1).expect("field").expect("some field");
    let mut it_pd = body_pd.iter_all();
    while let Some((t, m)) = it_pd.next_ref().expect("next") {
        assert_eq!(
            m.flags & TERM_FLAG_HAS_POSITIONS,
            0,
            "term {:?}",
            String::from_utf8_lossy(t)
        );
    }
}
