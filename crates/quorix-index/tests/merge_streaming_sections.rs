//! Equivalence tests for the streaming merge paths: block-wise doc-values columns, the k-way
//! `_id` merge, the k-way BKD leaf merge and the arena-backed writers they feed.
//!
//! Every merged section is compared byte for byte with the section a one-shot writer produces
//! from the expected live values.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

use std::collections::BTreeSet;
use std::sync::Arc;

use quorix_common::{FieldId, PrimaryTerm, SegmentUlid, SeqNo};
use quorix_index::{
    BkdFieldBuilder, BkdKeyKind, BkdSectionWriter, ColumnBlockStream, ColumnKind,
    CompactionOptions, CompactionResult, DOC_VALUES_BLOCK_DOCS, DocValuesSectionWriter,
    FrontCodedDictBuilder, IdEntry, IdIndexError, IdPrimaryIndexReader, IdPrimaryIndexWriter,
    KeywordDictionary, LiveDocs, MISSING_KEYWORD_ORDINAL, MergeSegmentInput, QsegReader,
    QsegWriter, SectionKind, SortedIdTable, compact_segments, encode_front_coded_dict,
    maybe_compress_doc_values_zstd,
};
use quorix_storage::MmapSlice;

const KEYWORD_FIELD: u32 = 1;
const NUMBER_FIELD: u32 = 2;
const POINT_FIELD: u32 = 3;

fn ulid(seed: u8) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    for (i, slot) in bytes.iter_mut().enumerate() {
        *slot = seed.wrapping_add((i as u8).wrapping_mul(13));
    }
    SegmentUlid::from_bytes(bytes)
}

fn seq(v: u64) -> SeqNo {
    SeqNo::new(v).expect("seq_no")
}

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn nullable_i64s(count: usize, seed: u64) -> Vec<Option<i64>> {
    let mut state = seed;
    (0..count)
        .map(|i| {
            let r = xorshift(&mut state);
            match i / 1500 % 3 {
                0 => (!r.is_multiple_of(5)).then_some((r % 2000) as i64 - 1000),
                1 => Some(42),
                _ => None,
            }
        })
        .collect()
}

#[test]
fn streamed_single_valued_columns_match_one_shot_columns() {
    // 9_500 docs: two full blocks plus a short tail, with const, bitmap and all-missing blocks.
    let count = 2 * DOC_VALUES_BLOCK_DOCS + 1_308;
    let i64s = nullable_i64s(count, 7);
    let u64s: Vec<Option<u64>> = i64s.iter().map(|v| v.map(|x| (x + 1000) as u64)).collect();
    let f64s: Vec<Option<f64>> = i64s.iter().map(|v| v.map(|x| x as f64 / 8.0)).collect();
    let bools: Vec<Option<bool>> = i64s.iter().map(|v| v.map(|x| x % 2 == 0)).collect();

    let n = u32::try_from(count).unwrap();
    let mut one_shot = DocValuesSectionWriter::new(n).unwrap();
    one_shot.add_i64_column(FieldId::new(1), &i64s).unwrap();
    one_shot
        .add_date_millis_column(FieldId::new(2), &i64s)
        .unwrap();
    one_shot.add_u64_column(FieldId::new(3), &u64s).unwrap();
    one_shot.add_f64_column(FieldId::new(4), &f64s).unwrap();
    one_shot.add_bool_column(FieldId::new(5), &bools).unwrap();

    let mut streamed = DocValuesSectionWriter::new(n).unwrap();
    let mut s1 = ColumnBlockStream::new();
    let mut s2 = ColumnBlockStream::new();
    let mut s3 = ColumnBlockStream::new();
    let mut s4 = ColumnBlockStream::new();
    let mut s5 = ColumnBlockStream::new();
    for start in (0..count).step_by(DOC_VALUES_BLOCK_DOCS) {
        let end = (start + DOC_VALUES_BLOCK_DOCS).min(count);
        streamed.push_i64_block(&mut s1, &i64s[start..end]).unwrap();
        streamed.push_i64_block(&mut s2, &i64s[start..end]).unwrap();
        streamed.push_u64_block(&mut s3, &u64s[start..end]).unwrap();
        streamed.push_f64_block(&mut s4, &f64s[start..end]).unwrap();
        streamed
            .push_bool_block(&mut s5, &bools[start..end])
            .unwrap();
    }
    assert_eq!(s1.doc_count(), count as u64);
    streamed
        .add_streamed_column(FieldId::new(1), ColumnKind::NumericI64, false, s1)
        .unwrap();
    streamed
        .add_streamed_column(FieldId::new(2), ColumnKind::DateMillis, false, s2)
        .unwrap();
    streamed
        .add_streamed_column(FieldId::new(3), ColumnKind::NumericU64, false, s3)
        .unwrap();
    streamed
        .add_streamed_column(FieldId::new(4), ColumnKind::NumericF64, false, s4)
        .unwrap();
    streamed
        .add_streamed_column(FieldId::new(5), ColumnKind::Boolean, false, s5)
        .unwrap();

    let (expected, expected_summary) = one_shot.finish().unwrap();
    let (actual, actual_summary) = streamed.finish().unwrap();
    assert_eq!(actual, expected);
    assert_eq!(actual_summary.columns, expected_summary.columns);
}

#[test]
fn streamed_multi_valued_columns_match_one_shot_columns() {
    let count = DOC_VALUES_BLOCK_DOCS + 700;
    let mut state = 99u64;
    let rows: Vec<Vec<i64>> = (0..count)
        .map(|i| {
            let r = xorshift(&mut state);
            if i % 9 == 0 {
                Vec::new()
            } else {
                (0..(r % 4 + 1))
                    .map(|k| (r % 500) as i64 + k as i64)
                    .collect()
            }
        })
        .collect();
    let bool_rows: Vec<Vec<bool>> = rows
        .iter()
        .map(|row| row.iter().map(|v| v % 2 == 0).collect())
        .collect();

    let n = u32::try_from(count).unwrap();
    let mut one_shot = DocValuesSectionWriter::new(n).unwrap();
    one_shot
        .add_multi_i64_column(FieldId::new(1), &rows)
        .unwrap();
    one_shot
        .add_multi_bool_column(FieldId::new(2), &bool_rows)
        .unwrap();

    let mut streamed = DocValuesSectionWriter::new(n).unwrap();
    let mut s1 = ColumnBlockStream::new();
    let mut s2 = ColumnBlockStream::new();
    for start in (0..count).step_by(DOC_VALUES_BLOCK_DOCS) {
        let end = (start + DOC_VALUES_BLOCK_DOCS).min(count);
        streamed
            .push_multi_i64_block(&mut s1, &rows[start..end])
            .unwrap();
        streamed
            .push_multi_bool_block(&mut s2, &bool_rows[start..end])
            .unwrap();
    }
    streamed
        .add_streamed_column(FieldId::new(1), ColumnKind::NumericI64, true, s1)
        .unwrap();
    streamed
        .add_streamed_column(FieldId::new(2), ColumnKind::Boolean, true, s2)
        .unwrap();

    assert_eq!(streamed.finish().unwrap().0, one_shot.finish().unwrap().0);
}

#[test]
fn column_stream_rejects_blocks_after_a_short_block_and_wrong_totals() {
    let writer = DocValuesSectionWriter::new(10).unwrap();
    let mut stream = ColumnBlockStream::new();
    writer.push_i64_block(&mut stream, &[Some(1); 4]).unwrap();
    assert!(writer.push_i64_block(&mut stream, &[Some(1); 4]).is_err());
    assert!(writer.push_i64_block(&mut stream, &[]).is_err());

    let mut writer = DocValuesSectionWriter::new(10).unwrap();
    assert!(
        writer
            .add_streamed_column(FieldId::new(1), ColumnKind::NumericI64, false, stream)
            .is_err(),
        "4 pushed documents must not fill a 10-document section"
    );
}

#[test]
fn keyword_columns_from_ordinals_match_one_shot_columns() {
    let terms: Vec<&[u8]> = vec![b"", b"alpha", b"alphabet", b"beta", "ığdır".as_bytes()];
    let count = DOC_VALUES_BLOCK_DOCS + 321;
    let mut state = 5u64;
    let picks: Vec<Option<usize>> = (0..count)
        .map(|_| {
            let r = xorshift(&mut state);
            (!r.is_multiple_of(6)).then_some((r >> 8) as usize % terms.len())
        })
        .collect();

    let mut dict = FrontCodedDictBuilder::new();
    for term in &terms {
        dict.push(term).unwrap();
    }
    let dict: KeywordDictionary = dict.finish().unwrap();
    assert_eq!(dict.as_bytes(), encode_front_coded_dict(&terms).unwrap());

    let n = u32::try_from(count).unwrap();
    let values: Vec<Option<&[u8]>> = picks.iter().map(|p| p.map(|i| terms[i])).collect();
    let ords: Vec<u32> = picks
        .iter()
        .map(|p| p.map_or(MISSING_KEYWORD_ORDINAL, |i| i as u32))
        .collect();
    let mut expected = DocValuesSectionWriter::new(n).unwrap();
    expected
        .add_sorted_keyword_column(FieldId::new(1), &values)
        .unwrap();
    let mut actual = DocValuesSectionWriter::new(n).unwrap();
    actual
        .add_sorted_keyword_column_from_ordinals(FieldId::new(1), &dict, &ords, 0)
        .unwrap();

    // Multi-valued: a doc carries 0..3 terms in picked order, repeats included.
    let rows: Vec<Vec<&[u8]>> = picks
        .iter()
        .enumerate()
        .map(|(i, p)| match p {
            None => Vec::new(),
            Some(first) => (0..(i % 3) + 1)
                .map(|k| terms[(first + k) % terms.len()])
                .collect(),
        })
        .collect();
    let counts: Vec<u32> = rows.iter().map(|r| r.len() as u32).collect();
    let flat: Vec<u32> = rows
        .iter()
        .flatten()
        .map(|t| terms.iter().position(|x| x == t).unwrap() as u32)
        .collect();
    expected
        .add_sorted_keyword_multi_column(FieldId::new(2), &rows)
        .unwrap();
    actual
        .add_sorted_keyword_multi_column_from_ordinals(FieldId::new(2), &dict, &counts, &flat, 0)
        .unwrap();

    assert_eq!(actual.finish().unwrap().0, expected.finish().unwrap().0);

    let mut out_of_range = DocValuesSectionWriter::new(1).unwrap();
    assert!(
        out_of_range
            .add_sorted_keyword_column_from_ordinals(FieldId::new(1), &dict, &[99], 0)
            .is_err()
    );
}

#[test]
fn front_coded_dict_builder_rejects_unsorted_and_duplicate_terms() {
    let mut builder = FrontCodedDictBuilder::new();
    builder.push(b"b").unwrap();
    assert!(builder.push(b"b").is_err());
    assert!(builder.push(b"a").is_err());
    let empty = FrontCodedDictBuilder::new().finish().unwrap();
    assert_eq!(empty.term_count(), 0);
    assert_eq!(
        empty.as_bytes(),
        encode_front_coded_dict::<&[u8]>(&[]).unwrap()
    );
}

#[test]
fn sorted_id_table_encodes_like_the_unsorted_writer() {
    for count in [0usize, 1, 4_095, 4_096, 4_097, 9_000] {
        let mut writer = IdPrimaryIndexWriter::new();
        let mut table = SortedIdTable::default();
        for i in 0..count {
            let id = format!("doc-{i:07}");
            let entry = IdEntry::new(
                i as u32,
                (i % 5) as u64 + 1,
                seq(i as u64 * 3),
                PrimaryTerm::new(1),
            )
            .unwrap();
            writer.add(id.clone(), entry).unwrap();
            table.push(&id, entry).unwrap();
        }
        assert_eq!(table.len(), count);
        assert_eq!(
            table.encode(10).unwrap(),
            writer.finish().unwrap(),
            "{count}"
        );
    }
}

#[test]
fn sorted_id_table_rejects_duplicate_and_out_of_order_ids() {
    let entry = IdEntry::new(0, 1, seq(1), PrimaryTerm::new(1)).unwrap();
    let mut table = SortedIdTable::default();
    table.push("b", entry).unwrap();
    assert!(matches!(
        table.push("b", entry),
        Err(IdIndexError::DuplicateId { .. })
    ));
    assert!(matches!(
        table.push("a", entry),
        Err(IdIndexError::CorruptSection { .. })
    ));
    assert!(table.encode(0).is_err());
    assert_eq!(table.get(0).map(|(id, _)| id), Some("b"));
}

#[test]
fn bkd_builder_from_sorted_points_encodes_like_incremental_adds() {
    let field = FieldId::new(1);
    let mut state = 17u64;
    // Multi-valued docs, repeated keys and enough points for several leaves.
    let points: Vec<(u32, i64)> = (0..4_000u32)
        .map(|i| (i / 2, (xorshift(&mut state) % 600) as i64 - 300))
        .collect();

    let mut incremental = BkdSectionWriter::new();
    incremental.add_i64_field(field, &points).unwrap();
    let expected = incremental.finish().unwrap();

    let mut keyed: Vec<(u64, u32)> = points
        .iter()
        .map(|&(doc, v)| (u64::from_be_bytes(quorix_index::encode_i64_key(v)), doc))
        .collect();
    let distinct: BTreeSet<u32> = keyed.iter().map(|p| p.1).collect();

    // Unsorted input with hints dropped, then sorted input with both hints.
    for (presorted, hint) in [(false, None), (true, Some(distinct.len() as u32))] {
        if presorted {
            keyed.sort_unstable();
        }
        let builder =
            BkdFieldBuilder::from_points(field, BkdKeyKind::I64, keyed.clone(), presorted, hint)
                .unwrap();
        let mut writer = BkdSectionWriter::new();
        writer.add_field_builder(builder).unwrap();
        assert_eq!(writer.finish().unwrap(), expected, "presorted={presorted}");
    }

    // Adding a point to a hinted builder discards the hints instead of corrupting the count.
    keyed.sort_unstable();
    let mut hinted = BkdFieldBuilder::from_points(
        field,
        BkdKeyKind::I64,
        keyed,
        true,
        Some(distinct.len() as u32),
    )
    .unwrap();
    hinted.add_i64(5_000, -1).unwrap();
    let mut extended = points.clone();
    extended.push((5_000, -1));
    let mut oracle = BkdSectionWriter::new();
    oracle.add_i64_field(field, &extended).unwrap();
    let mut writer = BkdSectionWriter::new();
    writer.add_field_builder(hinted).unwrap();
    assert_eq!(writer.finish().unwrap(), oracle.finish().unwrap());
}

struct SegmentSpec<'a> {
    ulid: SegmentUlid,
    keywords: Vec<Option<&'a str>>,
    numbers: Vec<Option<i64>>,
    /// `(id, seq_no)` per doc.
    ids: Vec<(String, u64)>,
    points: Vec<(u32, i64)>,
}

fn build_segment(spec: &SegmentSpec<'_>) -> Arc<QsegReader> {
    let docs = u32::try_from(spec.keywords.len()).unwrap();
    let mut qseg = QsegWriter::new(spec.ulid, docs).unwrap();

    let mut dv = DocValuesSectionWriter::new(docs).unwrap();
    dv.add_sorted_keyword_column(FieldId::new(KEYWORD_FIELD), &spec.keywords)
        .unwrap();
    dv.add_i64_column(FieldId::new(NUMBER_FIELD), &spec.numbers)
        .unwrap();
    dv.write_to_qseg(&mut qseg).unwrap();

    let mut bkd = BkdSectionWriter::new();
    bkd.add_i64_field(FieldId::new(POINT_FIELD), &spec.points)
        .unwrap();
    qseg.add_section(SectionKind::BkdPoints, bkd.finish().unwrap())
        .unwrap();

    let mut ids = IdPrimaryIndexWriter::new();
    for (doc, (id, seq_no)) in spec.ids.iter().enumerate() {
        ids.add(
            id.clone(),
            IdEntry::new(doc as u32, 1, seq(*seq_no), PrimaryTerm::new(1)).unwrap(),
        )
        .unwrap();
    }
    ids.write_to_qseg(&mut qseg).unwrap();

    let (bytes, _) = qseg.into_bytes().unwrap();
    Arc::new(QsegReader::open_slice(MmapSlice::from_memory(Arc::from(bytes))).unwrap())
}

#[test]
fn merged_sections_match_one_shot_sections_for_live_documents() {
    // Segment A: doc 2 is deleted and holds the only "z"; segment B re-uses id "k1" with a newer
    // seq_no, so A's "k1" survives only as a superseded location.
    let big = 3_000u32;
    let a = SegmentSpec {
        ulid: ulid(1),
        keywords: vec![Some("b"), Some("a"), Some("z"), Some("a"), None],
        numbers: vec![Some(10), None, Some(-5), Some(7), Some(7)],
        ids: (0..5u64).map(|d| (format!("k{d}"), d)).collect(),
        points: (0..big).map(|d| (d % 5, i64::from(d % 97))).collect(),
    };
    let b = SegmentSpec {
        ulid: ulid(2),
        keywords: vec![Some("c"), Some("a"), None],
        numbers: vec![None, Some(100), Some(3)],
        ids: vec![
            ("k1".to_owned(), 10),
            ("k5".to_owned(), 11),
            ("k6".to_owned(), 12),
        ],
        points: (0..big).map(|d| (d % 3, i64::from(d % 89))).collect(),
    };
    let (qa, qb) = (build_segment(&a), build_segment(&b));
    let mut live_a = LiveDocs::new_all_live(a.ulid, 5).unwrap();
    live_a.delete(2).unwrap();
    live_a.delete(4).unwrap();
    let live_b = LiveDocs::new_all_live(b.ulid, 3).unwrap();
    let inputs = vec![
        MergeSegmentInput::new(qa, live_a).unwrap(),
        MergeSegmentInput::new(qb, live_b).unwrap(),
    ];

    let CompactionResult::Merged {
        writer,
        live_doc_count,
        ..
    } = compact_segments(&inputs, ulid(9), &CompactionOptions::default()).unwrap()
    else {
        panic!("expected a merged segment");
    };
    assert_eq!(live_doc_count, 6);
    let (bytes, _) = writer.into_bytes().unwrap();
    let merged = QsegReader::open_slice(MmapSlice::from_memory(Arc::from(bytes))).unwrap();

    // Live docs in merged order: A0 A1 A3 B0 B1 B2.
    let keywords: Vec<Option<&str>> =
        vec![Some("b"), Some("a"), Some("a"), Some("c"), Some("a"), None];
    let numbers: Vec<Option<i64>> = vec![Some(10), None, Some(7), None, Some(100), Some(3)];
    let mut dv = DocValuesSectionWriter::new(6).unwrap();
    dv.add_sorted_keyword_column(FieldId::new(KEYWORD_FIELD), &keywords)
        .unwrap();
    dv.add_i64_column(FieldId::new(NUMBER_FIELD), &numbers)
        .unwrap();
    let (raw, _) = dv.finish().unwrap();
    let expected_dv = maybe_compress_doc_values_zstd(raw);
    assert_eq!(
        merged.verify_section(SectionKind::DocValues).unwrap(),
        expected_dv.as_slice()
    );

    let old_to_new = |seg: usize, doc: u32| -> Option<u32> {
        match (seg, doc) {
            (0, 0) => Some(0),
            (0, 1) => Some(1),
            (0, 3) => Some(2),
            (1, d) => Some(3 + d),
            _ => None,
        }
    };
    let mut expected_points: Vec<(u32, i64)> = Vec::new();
    for (seg, spec) in [&a, &b].into_iter().enumerate() {
        for &(doc, value) in &spec.points {
            if let Some(new_doc) = old_to_new(seg, doc) {
                expected_points.push((new_doc, value));
            }
        }
    }
    let mut oracle = BkdSectionWriter::new();
    oracle
        .add_i64_field(FieldId::new(POINT_FIELD), &expected_points)
        .unwrap();
    assert_eq!(
        merged.verify_section(SectionKind::BkdPoints).unwrap(),
        oracle.finish().unwrap().as_slice()
    );

    // Winners: k0, k1 (from B, seq 10), k3, k5, k6; k2 and k4 were deleted.
    let mut expected_ids = IdPrimaryIndexWriter::new();
    for (id, doc, seq_no) in [
        ("k0", 0u32, 0u64),
        ("k1", 3, 10),
        ("k3", 2, 3),
        ("k5", 4, 11),
        ("k6", 5, 12),
    ] {
        expected_ids
            .add(
                id,
                IdEntry::new(doc, 1, seq(seq_no), PrimaryTerm::new(1)).unwrap(),
            )
            .unwrap();
    }
    assert_eq!(
        merged.verify_section(SectionKind::IdPrimaryIndex).unwrap(),
        expected_ids.finish().unwrap().as_slice()
    );
    let reader = IdPrimaryIndexReader::from_qseg(&merged).unwrap();
    assert_eq!(reader.lookup("k1").unwrap().doc_id, 3);
}
