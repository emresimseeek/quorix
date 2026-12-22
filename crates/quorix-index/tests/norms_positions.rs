//! Integration tests for `.qseg` Section 8 (`NORMS`) and Section 3 (`POSITIONS_OFFSETS`)
//!.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_analysis::{
    AnalysisScratch, Analyzer, AsciiFoldingFilter, StandardTokenizer, TokenStream,
};
use quorix_common::{FieldId, SegmentUlid};
use quorix_index::{
    BYTE4_TO_INT_LUT, IndexOptions, NORMS_ALIGN_BYTES, NORMS_FIELD_ENTRY_LEN, NORMS_V1_HEADER_LEN,
    NormsError, NormsReader, NormsWriter, POSITIONS_HEADER_LEN, PositionOccurrence, PositionsError,
    PositionsSectionReader, PositionsSectionWriter, QsegReader, QsegWriter, SectionKind,
    byte4_to_int, compute_effective_length_from_stream, encode_doc_length_norm, int_to_byte4,
};
use quorix_storage::{MmapSlice, crc32c};

/// Complete 256-entry Apache Lucene 10.6.0 `SmallFloat.byte4ToInt` reference table.
const LUCENE_10_6_REFERENCE_TABLE: [u32; 256] = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    39,
    40,
    42,
    44,
    46,
    48,
    50,
    52,
    54,
    56,
    60,
    64,
    68,
    72,
    76,
    80,
    84,
    88,
    96,
    104,
    112,
    120,
    128,
    136,
    144,
    152,
    168,
    184,
    200,
    216,
    232,
    248,
    264,
    280,
    312,
    344,
    376,
    408,
    440,
    472,
    504,
    536,
    600,
    664,
    728,
    792,
    856,
    920,
    984,
    1_048,
    1_176,
    1_304,
    1_432,
    1_560,
    1_688,
    1_816,
    1_944,
    2_072,
    2_328,
    2_584,
    2_840,
    3_096,
    3_352,
    3_608,
    3_864,
    4_120,
    4_632,
    5_144,
    5_656,
    6_168,
    6_680,
    7_192,
    7_704,
    8_216,
    9_240,
    10_264,
    11_288,
    12_312,
    13_336,
    14_360,
    15_384,
    16_408,
    18_456,
    20_504,
    22_552,
    24_600,
    26_648,
    28_696,
    30_744,
    32_792,
    36_888,
    40_984,
    45_080,
    49_176,
    53_272,
    57_368,
    61_464,
    65_560,
    73_752,
    81_944,
    90_136,
    98_328,
    106_520,
    114_712,
    122_904,
    131_096,
    147_480,
    163_864,
    180_248,
    196_632,
    213_016,
    229_400,
    245_784,
    262_168,
    294_936,
    327_704,
    360_472,
    393_240,
    426_008,
    458_776,
    491_544,
    524_312,
    589_848,
    655_384,
    720_920,
    786_456,
    851_992,
    917_528,
    983_064,
    1_048_600,
    1_179_672,
    1_310_744,
    1_441_816,
    1_572_888,
    1_703_960,
    1_835_032,
    1_966_104,
    2_097_176,
    2_359_320,
    2_621_464,
    2_883_608,
    3_145_752,
    3_407_896,
    3_670_040,
    3_932_184,
    4_194_328,
    4_718_616,
    5_242_904,
    5_767_192,
    6_291_480,
    6_815_768,
    7_340_056,
    7_864_344,
    8_388_632,
    9_437_208,
    10_485_784,
    11_534_360,
    12_582_936,
    13_631_512,
    14_680_088,
    15_728_664,
    16_777_240,
    18_874_392,
    20_971_544,
    23_068_696,
    25_165_848,
    27_263_000,
    29_360_152,
    31_457_304,
    33_554_456,
    37_748_760,
    41_943_064,
    46_137_368,
    50_331_672,
    54_525_976,
    58_720_280,
    62_914_584,
    67_108_888,
    75_497_496,
    83_886_104,
    92_274_712,
    100_663_320,
    109_051_928,
    117_440_536,
    125_829_144,
    134_217_752,
    150_994_968,
    167_772_184,
    184_549_400,
    201_326_616,
    218_103_832,
    234_881_048,
    251_658_264,
    268_435_480,
    301_989_912,
    335_544_344,
    369_098_776,
    402_653_208,
    436_207_640,
    469_762_072,
    503_316_504,
    536_870_936,
    603_979_800,
    671_088_664,
    738_197_528,
    805_306_392,
    872_415_256,
    939_524_120,
    1_006_632_984,
    1_073_741_848,
    1_207_959_576,
    1_342_177_304,
    1_476_395_032,
    1_610_612_760,
    1_744_830_488,
    1_879_048_216,
    2_013_265_944,
];

fn standard_folding_analyzer() -> Analyzer {
    Analyzer::builder(StandardTokenizer::new())
        .token_filter(AsciiFoldingFilter::with_preserve_original(true))
        .build()
}

fn slice_utf16(text: &str, start_utf16: u32, end_utf16: u32) -> String {
    let units: Vec<u16> = text.encode_utf16().collect();
    String::from_utf16(&units[start_utf16 as usize..end_utf16 as usize])
        .expect("valid UTF-16 token boundaries")
}

/// Analyzes multi-valued text values with `position_increment_gap` and `offset_gap`, returning
/// `(pos_increments, per_term_occurrences)`.
fn analyze_multivalued(
    analyzer: &Analyzer,
    values: &[&str],
    position_increment_gap: u32,
    offset_gap: u32,
) -> (Vec<u32>, BTreeMap<String, Vec<PositionOccurrence>>) {
    let mut scratch = AnalysisScratch::new();
    let mut pos_incs = Vec::new();
    let mut per_term: BTreeMap<String, Vec<PositionOccurrence>> = BTreeMap::new();

    let mut pos_cursor: Option<u32> = None;
    let mut base_utf16 = 0u32;

    for (val_idx, &value) in values.iter().enumerate() {
        let mut first_in_value = true;
        let mut stream = analyzer.pipeline(value, &mut scratch);
        while let Some(tok) = stream.next_token() {
            let eff_pos_inc = if first_in_value && val_idx > 0 {
                tok.pos_inc.saturating_add(position_increment_gap)
            } else {
                tok.pos_inc
            };
            let pos = match pos_cursor {
                None => tok.pos_inc.saturating_sub(1),
                Some(prev) => prev.saturating_add(eff_pos_inc),
            };
            pos_cursor = Some(pos);
            pos_incs.push(eff_pos_inc);
            first_in_value = false;

            let start = base_utf16 + tok.start_utf16;
            let end = base_utf16 + tok.end_utf16;
            per_term
                .entry(tok.text.to_owned())
                .or_default()
                .push(PositionOccurrence::with_offsets(pos, start, end));
        }

        let val_utf16_len = u32::try_from(value.encode_utf16().count()).expect("fits in u32");
        base_utf16 += val_utf16_len;
        if val_idx + 1 < values.len() {
            base_utf16 += offset_gap;
        }
    }

    (pos_incs, per_term)
}

#[test]
fn lucene_10_6_small_float_reference_monotonicity_and_clamping() {
    for (idx, &expected) in LUCENE_10_6_REFERENCE_TABLE.iter().enumerate() {
        let b = idx as u8;
        assert_eq!(BYTE4_TO_INT_LUT[idx], expected, "LUT mismatch at b={b}");
        assert_eq!(byte4_to_int(b), expected, "byte4_to_int mismatch at b={b}");
        assert_eq!(int_to_byte4(expected), b, "round-trip mismatch at b={b}");
    }

    let mut prev_enc = int_to_byte4(0);
    for len in 1..=4096u32 {
        let enc = int_to_byte4(len);
        assert!(
            enc >= prev_enc,
            "int_to_byte4 must be non-decreasing at {len}"
        );
        prev_enc = enc;
    }

    assert_eq!(int_to_byte4(i32::MAX as u32), 255);
    assert_eq!(int_to_byte4((i32::MAX as u32) + 1), 255);
    assert_eq!(int_to_byte4(u32::MAX), 255);
}

#[test]
fn discount_overlaps_with_real_ascii_folding_preserve_original() {
    let analyzer = standard_folding_analyzer();
    let mut scratch = AnalysisScratch::new();

    let accented = "café naïve résumé über straße";
    let plain = "cafe naive resume uber strasse";

    let mut stream = analyzer.pipeline(accented, &mut scratch);
    let mut accented_incs = Vec::new();
    while let Some(tok) = stream.next_token() {
        accented_incs.push(tok.pos_inc);
    }
    assert!(
        accented_incs.contains(&0),
        "AsciiFoldingFilter(preserve_original=true) must emit overlapping pos_inc == 0 tokens: {accented_incs:?}"
    );
    assert_eq!(accented_incs.len(), 10);

    let mut s_acc_true = analyzer.pipeline(accented, &mut scratch);
    let len_acc_true = compute_effective_length_from_stream(&mut s_acc_true, true);
    let mut s_acc_false = analyzer.pipeline(accented, &mut scratch);
    let len_acc_false = compute_effective_length_from_stream(&mut s_acc_false, false);

    let mut s_plain_true = analyzer.pipeline(plain, &mut scratch);
    let len_plain_true = compute_effective_length_from_stream(&mut s_plain_true, true);
    let mut s_plain_false = analyzer.pipeline(plain, &mut scratch);
    let len_plain_false = compute_effective_length_from_stream(&mut s_plain_false, false);

    assert_eq!(len_acc_true, 5);
    assert_eq!(len_plain_true, 5);
    assert_eq!(len_acc_false, 10);
    assert_eq!(len_plain_false, 5);

    assert_eq!(
        encode_doc_length_norm(accented_incs.iter().copied(), true),
        int_to_byte4(5)
    );
    assert_eq!(
        encode_doc_length_norm(accented_incs.iter().copied(), false),
        int_to_byte4(10)
    );
    assert!(
        encode_doc_length_norm(accented_incs.iter().copied(), false)
            > encode_doc_length_norm(accented_incs, true)
    );
}

#[test]
fn qseg_round_trip_with_unicode_emojis_overlaps_gaps_and_block_counts() {
    let analyzer = standard_folding_analyzer();

    // Document 0: emojis (surrogate pairs) + foldable diacritics + multi-valued gap=100.
    let doc0_vals = ["🚀 café 👨‍👩‍👧‍👦 naïve", "über straße café"];
    let doc0_joined = doc0_vals.join(" ");
    let (doc0_incs, doc0_terms) = analyze_multivalued(&analyzer, &doc0_vals, 100, 1);

    // Verify exact UTF-16 slice fidelity for the analyzed emoji & diacritic tokens.
    let cafe_doc0 = doc0_terms.get("cafe").expect("folded 'cafe' token");
    assert_eq!(cafe_doc0.len(), 2);
    assert_eq!(
        slice_utf16(
            &doc0_joined,
            cafe_doc0[0].start_utf16.expect("start"),
            cafe_doc0[0].end_utf16.expect("end"),
        ),
        "café"
    );
    // Second value starts after `position_increment_gap = 100` (pos >= 100).
    assert!(cafe_doc0[1].position >= 100);
    assert_eq!(
        slice_utf16(
            &doc0_joined,
            cafe_doc0[1].start_utf16.expect("start"),
            cafe_doc0[1].end_utf16.expect("end"),
        ),
        "café"
    );
    // "🚀" takes 2 UTF-16 code units + " " takes 1 => "café" starts at UTF-16 offset 3.
    assert_eq!(cafe_doc0[0].start_utf16, Some(3));
    assert_eq!(cafe_doc0[0].end_utf16, Some(7));

    // Same-position overlapping duplicate occurrences (pos_delta == 0, start_delta == 0).
    let same_pos_overlap = vec![
        PositionOccurrence::with_offsets(0, 3, 7),
        PositionOccurrence::with_offsets(0, 3, 7),
        PositionOccurrence::with_offsets(1, 8, 13),
    ];

    // Occurrence-count sweep across SIMD-BP128 block boundaries: 1, 7, 127, 128, 129, 523.
    type TermDocs = Vec<(u32, Vec<PositionOccurrence>)>;
    let counts = [1usize, 7, 127, 128, 129, 523];
    let mut generated_terms: Vec<(usize, TermDocs)> = Vec::new();
    for &total in &counts {
        let mut docs = Vec::new();
        let mut remaining = total;
        let mut doc_id = 0u32;
        while remaining > 0 {
            let take = remaining.min((doc_id as usize % 7) + 1);
            let mut occs = Vec::with_capacity(take);
            let mut pos = (doc_id % 5) + 1;
            let mut start = (doc_id % 11) * 2;
            for j in 0..take {
                if j > 0 && j % 3 == 0 {
                    // Exercise pos_inc == 0 with identical (start, end) mid-doc!
                    let prev = occs[j - 1];
                    occs.push(prev);
                } else {
                    let span = ((doc_id + j as u32) % 9) + 1;
                    occs.push(PositionOccurrence::with_offsets(pos, start, start + span));
                    pos += ((j as u32) % 4) + 1;
                    start += span + 1;
                }
            }
            docs.push((doc_id, occs));
            remaining -= take;
            doc_id += 1;
        }
        generated_terms.push((total, docs));
    }

    let mut pos_writer = PositionsSectionWriter::new();
    let doc0_cafe_meta = pos_writer
        .write_term(IndexOptions::Offsets, [(0, cafe_doc0.as_slice())])
        .expect("doc0 cafe");
    let overlap_meta = pos_writer
        .write_term(IndexOptions::Offsets, [(0, same_pos_overlap.as_slice())])
        .expect("same-pos overlap");
    let mut sweep_metas = Vec::new();
    for (_, docs) in &generated_terms {
        let refs: Vec<(u32, &[PositionOccurrence])> =
            docs.iter().map(|(d, v)| (*d, v.as_slice())).collect();
        sweep_metas.push(
            pos_writer
                .write_term(IndexOptions::Offsets, refs)
                .expect("write sweep term"),
        );
    }

    let mut norms_writer = NormsWriter::new(2).expect("norms writer");
    norms_writer
        .add_field(
            FieldId::new(0),
            vec![
                encode_doc_length_norm(doc0_incs.iter().copied(), true),
                encode_doc_length_norm(doc0_incs.iter().copied(), false),
            ],
        )
        .expect("norms field");

    let ulid = SegmentUlid::from_bytes([0x33; 16]);
    let mut qseg_writer = QsegWriter::new(ulid, 2).expect("qseg writer");
    pos_writer
        .finish_into_qseg(&mut qseg_writer)
        .expect("add Section 3");
    norms_writer
        .finish_into_qseg(&mut qseg_writer)
        .expect("add Section 8");

    let (bundle, _summary) = qseg_writer.into_bytes().expect("serialize qseg");
    let qseg = QsegReader::open_slice(MmapSlice::from_bytes(bundle)).expect("open qseg");
    qseg.verify_section(SectionKind::PositionsOffsets)
        .expect("verify Section 3 xxh3");
    qseg.verify_section(SectionKind::Norms)
        .expect("verify Section 8 xxh3");

    let norms_decoded = quorix_index::decode_norms_bytes(
        qseg.section_bytes(SectionKind::Norms).expect("norms bytes"),
    )
    .expect("decode norms");
    let norms_reader = NormsReader::open(&norms_decoded).expect("open norms");
    norms_reader.verify_all_fields().expect("verify norms");
    assert_eq!(
        norms_reader.decoded_length(FieldId::new(0), 0),
        Some(doc0_incs.iter().filter(|&&inc| inc > 0).count() as u32)
    );
    assert_eq!(
        norms_reader.decoded_length(FieldId::new(0), 1),
        Some(doc0_incs.len() as u32)
    );

    let pos_decoded = quorix_index::decode_positions_bytes(
        qseg.section_bytes(SectionKind::PositionsOffsets)
            .expect("pos bytes"),
    )
    .expect("decode pos");
    let pos_section = PositionsSectionReader::open(&pos_decoded).expect("open positions");
    pos_section.verify_payload().expect("verify payload hash");

    let mut reader = pos_section
        .open_term(&doc0_cafe_meta)
        .expect("open doc0 cafe");
    let mut decoded = Vec::new();
    reader
        .collect_doc_occurrences(cafe_doc0.len() as u32, &mut decoded)
        .expect("collect doc0 cafe");
    assert_eq!(&decoded, cafe_doc0);

    let mut overlap_reader = pos_section.open_term(&overlap_meta).expect("open overlap");
    overlap_reader.begin_doc(same_pos_overlap.len() as u32);
    for expected in &same_pos_overlap {
        assert_eq!(
            overlap_reader.next_occurrence().expect("next"),
            Some(*expected)
        );
    }
    assert_eq!(overlap_reader.next_occurrence().expect("end of doc"), None);

    // Verify exact reconstruction across 1, 7, 127, 128, 129, 523 via both APIs.
    for ((expected_total, docs), meta) in generated_terms.iter().zip(&sweep_metas) {
        assert_eq!(meta.total_term_freq, *expected_total as u64);

        let mut r_next = pos_section.open_term(meta).expect("open next");
        for (_, expected_occs) in docs {
            r_next.begin_doc(expected_occs.len() as u32);
            for expected in expected_occs {
                assert_eq!(r_next.next_occurrence().expect("next"), Some(*expected));
            }
            assert_eq!(r_next.next_occurrence().expect("none"), None);
        }
        assert_eq!(r_next.remaining_total(), 0);

        let mut r_collect = pos_section.open_term(meta).expect("open collect");
        let mut buf = Vec::new();
        for (_, expected_occs) in docs {
            r_collect
                .collect_doc_occurrences(expected_occs.len() as u32, &mut buf)
                .expect("collect");
            assert_eq!(&buf, expected_occs);
        }
        assert_eq!(r_collect.remaining_total(), 0);
    }
}

#[test]
fn skip_occurrences_skips_full_bp128_blocks_in_o1() {
    // Build 523 occurrences (4 full 128-occurrence blocks + 11-occurrence tail) across docs.
    let mut docs: Vec<(u32, Vec<PositionOccurrence>)> = Vec::new();
    let mut flat_ranges: Vec<(u64, u32, Vec<PositionOccurrence>)> = Vec::new();
    let mut global_idx = 0u64;
    let mut doc_id = 0u32;
    while global_idx < 523 {
        let tf = ((523 - global_idx) as usize).min((doc_id as usize % 9) + 1);
        let mut occs = Vec::with_capacity(tf);
        let mut pos = (doc_id % 7) + 1;
        let mut start = doc_id * 3;
        for j in 0..tf {
            let span = ((doc_id + j as u32) % 5) + 1;
            occs.push(PositionOccurrence::with_offsets(pos, start, start + span));
            pos += (j as u32 % 3) + 1;
            start += span + 2;
        }
        flat_ranges.push((global_idx, doc_id, occs.clone()));
        docs.push((doc_id, occs));
        global_idx += tf as u64;
        doc_id += 1;
    }

    let mut writer = PositionsSectionWriter::new();
    let refs: Vec<(u32, &[PositionOccurrence])> =
        docs.iter().map(|(d, v)| (*d, v.as_slice())).collect();
    let meta = writer
        .write_term(IndexOptions::Offsets, refs)
        .expect("write term");
    let bytes = writer.finish().expect("finish");
    let section = PositionsSectionReader::open(&bytes).expect("open");

    // Pick target docs covering: 0 skip, mid-block 0, exact >= 128 boundary,
    // across 3+ full blocks into block 3, and inside the trailing VINT_TAIL (>= 512).
    let targets = [
        flat_ranges.first().expect("first"),
        flat_ranges
            .iter()
            .find(|(off, _, _)| *off >= 40 && *off < 120)
            .expect("mid block 0"),
        flat_ranges
            .iter()
            .find(|(off, _, _)| *off >= 128 && *off < 160)
            .expect("block 1"),
        flat_ranges
            .iter()
            .find(|(off, _, _)| *off >= 390 && *off < 450)
            .expect("block 3"),
        flat_ranges
            .iter()
            .find(|(off, _, _)| *off >= 512)
            .expect("vint tail"),
    ];

    for (target_idx, (skip_count, _, expected_occs)) in targets.iter().enumerate() {
        let mut reader = section.open_term(&meta).expect("open");
        reader.skip_occurrences(*skip_count).expect("skip");
        if *skip_count >= 390 {
            assert!(
                reader.blocks_skipped() >= 2,
                "expected O(1) whole-block skips when jumping to offset {skip_count}, got {}",
                reader.blocks_skipped()
            );
        }
        let mut actual = Vec::new();
        reader
            .collect_doc_occurrences(expected_occs.len() as u32, &mut actual)
            .expect("collect target doc");
        assert_eq!(
            &actual, expected_occs,
            "mismatch after skipping {skip_count} (target #{target_idx})"
        );
    }

    // Skipping past total_term_freq must fail cleanly.
    let mut reader = section.open_term(&meta).expect("open");
    assert_eq!(
        reader.skip_occurrences(524),
        Err(PositionsError::SkipOutOfBounds {
            requested: 524,
            remaining: 523,
        })
    );
}

#[test]
fn all_four_index_options_modes_match_spec() {
    let occs = [
        PositionOccurrence::with_offsets(0, 0, 4),
        PositionOccurrence::with_offsets(2, 5, 11),
        PositionOccurrence::with_offsets(2, 5, 11),
    ];

    let mut writer = PositionsSectionWriter::new();
    let m_docs = writer
        .write_term(IndexOptions::Docs, [(0, occs.as_slice())])
        .expect("docs");
    let m_freqs = writer
        .write_term(IndexOptions::Freqs, [(0, occs.as_slice())])
        .expect("freqs");
    let m_pos = writer
        .write_term(IndexOptions::Positions, [(0, occs.as_slice())])
        .expect("positions");
    let m_off = writer
        .write_term(IndexOptions::Offsets, [(0, occs.as_slice())])
        .expect("offsets");

    assert_eq!(
        (
            m_docs.pos_len,
            m_docs.start_offsets_len,
            m_docs.len_offsets_len
        ),
        (0, 0, 0)
    );
    assert_eq!(
        (
            m_freqs.pos_len,
            m_freqs.start_offsets_len,
            m_freqs.len_offsets_len
        ),
        (0, 0, 0)
    );
    assert!(m_pos.pos_len > 0);
    assert_eq!((m_pos.start_offsets_len, m_pos.len_offsets_len), (0, 0));
    assert!(m_off.pos_len > 0);
    assert!(m_off.start_offsets_len > 0);
    assert!(m_off.len_offsets_len > 0);

    let bytes = writer.finish().expect("finish");
    let section = PositionsSectionReader::open(&bytes).expect("open");
    section.verify_payload().expect("verify payload");

    assert_eq!(
        section.open_term(&m_docs).unwrap_err(),
        PositionsError::PositionsNotIndexed {
            index_options: IndexOptions::Docs
        }
    );
    assert_eq!(
        section.open_term(&m_freqs).unwrap_err(),
        PositionsError::PositionsNotIndexed {
            index_options: IndexOptions::Freqs
        }
    );

    let mut r_pos = section.open_term(&m_pos).expect("open pos");
    let mut got_pos = Vec::new();
    r_pos
        .collect_doc_occurrences(occs.len() as u32, &mut got_pos)
        .expect("collect pos");
    assert_eq!(
        got_pos,
        vec![
            PositionOccurrence::position_only(0),
            PositionOccurrence::position_only(2),
            PositionOccurrence::position_only(2),
        ]
    );

    let mut r_off = section.open_term(&m_off).expect("open off");
    let mut got_off = Vec::new();
    r_off
        .collect_doc_occurrences(occs.len() as u32, &mut got_off)
        .expect("collect off");
    assert_eq!(got_off, occs);
}

#[test]
fn norms_slices_are_64b_aligned_for_non_aligned_doc_counts() {
    for doc_count in [7u32, 13, 65] {
        let mut norms_writer = NormsWriter::new(doc_count).expect("norms writer");
        let fids = [FieldId::new(1), FieldId::new(5), FieldId::new(42)];
        for (i, &fid) in fids.iter().enumerate() {
            let values: Vec<u8> = (0..doc_count)
                .map(|d| int_to_byte4(d + (i as u32) * 10 + 1))
                .collect();
            norms_writer.add_field(fid, values).expect("add field");
        }

        let ulid = SegmentUlid::from_bytes([doc_count as u8; 16]);
        let mut qseg_writer = QsegWriter::new(ulid, doc_count).expect("qseg writer");
        norms_writer
            .finish_into_qseg(&mut qseg_writer)
            .expect("add norms");

        let (bundle, _) = qseg_writer.into_bytes().expect("serialize");
        let qseg = QsegReader::open_slice(MmapSlice::from_bytes(bundle)).expect("open qseg");
        let qseg_entry = qseg.section_entry(SectionKind::Norms).expect("norms entry");
        let section_bytes = qseg.section_bytes(SectionKind::Norms).expect("norms bytes");
        let norms_decoded = quorix_index::decode_norms_bytes(section_bytes).expect("decode norms");
        let is_compressed = matches!(norms_decoded, std::borrow::Cow::Owned(_));
        let norms_reader = NormsReader::open(&norms_decoded).expect("open norms");

        for fid in fids {
            let entry = norms_reader.entry(fid).expect("entry");
            assert!(
                entry.offset.is_multiple_of(NORMS_ALIGN_BYTES as u64),
                "doc_count={doc_count} field={fid} offset={} not 64B-aligned",
                entry.offset
            );
            assert!(
                (qseg_entry.offset + entry.offset).is_multiple_of(NORMS_ALIGN_BYTES as u64),
                "qseg-absolute offset not 64B-aligned"
            );
            let slice = norms_reader.norms_slice(fid).expect("slice");
            if !is_compressed {
                let rel_ptr_offset = slice.as_ptr().addr() - section_bytes.as_ptr().addr();
                assert_eq!(rel_ptr_offset as u64, entry.offset);
                assert!(
                    rel_ptr_offset.is_multiple_of(NORMS_ALIGN_BYTES),
                    "relative pointer offset {rel_ptr_offset} not 64B-aligned"
                );
            }
            norms_reader.verify_field(fid).expect("verify field");
        }
    }
}

#[test]
fn corruption_detection_covers_norms_and_positions_sections() {
    // Section 8 NORMS corruption checks.
    let mut norms_writer = NormsWriter::new(5).expect("writer");
    norms_writer
        .add_field(FieldId::new(2), vec![1, 2, 3, 4, 5])
        .expect("f2");
    norms_writer
        .add_field(FieldId::new(7), vec![6, 7, 8, 9, 10])
        .expect("f7");
    let norms_bytes = norms_writer.finish().expect("finish");

    let mut bad = norms_bytes.clone();
    bad[0] = b'Z';
    assert!(matches!(
        NormsReader::open(&bad),
        Err(NormsError::BadMagic { .. })
    ));

    let mut bad = norms_bytes.clone();
    bad[4..6].copy_from_slice(&9u16.to_le_bytes());
    assert!(matches!(
        NormsReader::open(&bad),
        Err(NormsError::UnsupportedVersion { version: 9 })
    ));

    let mut bad = norms_bytes.clone();
    bad[24] ^= 0x55;
    assert!(matches!(
        NormsReader::open(&bad),
        Err(NormsError::HeaderCrcMismatch { .. })
    ));

    // Non-zero reserved field with recomputed valid header CRC32C.
    let mut bad = norms_bytes.clone();
    bad[6..8].copy_from_slice(&1u16.to_le_bytes());
    let crc = crc32c(&bad[..24]);
    bad[24..28].copy_from_slice(&crc.to_le_bytes());
    assert!(matches!(
        NormsReader::open(&bad),
        Err(NormsError::NonZeroReserved {
            field: "reserved0",
            ..
        })
    ));

    // Unsorted directory entry (field_id 2 after field_id 7).
    let mut bad = norms_bytes.clone();
    bad[NORMS_V1_HEADER_LEN..NORMS_V1_HEADER_LEN + 4].copy_from_slice(&7u32.to_le_bytes());
    bad[NORMS_V1_HEADER_LEN + NORMS_FIELD_ENTRY_LEN
        ..NORMS_V1_HEADER_LEN + NORMS_FIELD_ENTRY_LEN + 4]
        .copy_from_slice(&2u32.to_le_bytes());
    assert!(matches!(
        NormsReader::open(&bad),
        Err(NormsError::UnsortedDirectory { .. })
    ));

    // Unaligned field offset.
    let mut bad = norms_bytes.clone();
    bad[NORMS_V1_HEADER_LEN + 8..NORMS_V1_HEADER_LEN + 16].copy_from_slice(&129u64.to_le_bytes());
    assert!(matches!(
        NormsReader::open(&bad),
        Err(NormsError::UnalignedFieldOffset { .. })
    ));

    // Non-zero padding byte between directory and field 2.
    let mut bad = norms_bytes.clone();
    bad[NORMS_V1_HEADER_LEN + 2 * NORMS_FIELD_ENTRY_LEN + 1] = 1;
    assert!(matches!(
        NormsReader::open(&bad),
        Err(NormsError::NonZeroPadding { .. })
    ));

    // Truncated NORMS payload.
    assert!(matches!(
        NormsReader::open(&norms_bytes[..norms_bytes.len() - 1]),
        Err(NormsError::InvalidFieldSpan { .. })
    ));

    // Bad field_xxh3_64.
    let mut bad = norms_bytes.clone();
    let f2_off = NormsReader::open(&norms_bytes)
        .expect("open")
        .entry(FieldId::new(2))
        .expect("entry")
        .offset as usize;
    bad[f2_off] ^= 0x80;
    assert!(matches!(
        NormsReader::open(&bad)
            .expect("structural open")
            .verify_field(FieldId::new(2)),
        Err(NormsError::FieldChecksumMismatch { .. })
    ));

    // Section 3 POSITIONS_OFFSETS corruption checks.
    let mut occs = Vec::with_capacity(140);
    for i in 0..140u32 {
        occs.push(PositionOccurrence::with_offsets(i * 2, i * 5, i * 5 + 3));
    }
    let mut pos_writer = PositionsSectionWriter::new();
    let meta = pos_writer
        .write_term(IndexOptions::Offsets, [(0, occs.as_slice())])
        .expect("write");
    let pos_bytes = pos_writer.finish().expect("finish");

    let mut bad = pos_bytes.clone();
    bad[0] = b'X';
    assert!(matches!(
        PositionsSectionReader::open(&bad),
        Err(PositionsError::BadMagic { .. })
    ));

    let mut bad = pos_bytes.clone();
    bad[4..6].copy_from_slice(&3u16.to_le_bytes());
    assert!(matches!(
        PositionsSectionReader::open(&bad),
        Err(PositionsError::UnsupportedVersion { version: 3 })
    ));

    let mut bad = pos_bytes.clone();
    bad[24] ^= 0x11;
    assert!(matches!(
        PositionsSectionReader::open(&bad),
        Err(PositionsError::HeaderCrcMismatch { .. })
    ));

    // Non-zero reserved2 with valid CRC32C.
    let mut bad = pos_bytes.clone();
    bad[28..32].copy_from_slice(&42u32.to_le_bytes());
    assert!(matches!(
        PositionsSectionReader::open(&bad),
        Err(PositionsError::NonZeroReserved {
            field: "reserved2",
            ..
        })
    ));

    // Payload XXH3-64 mismatch.
    let mut bad = pos_bytes.clone();
    bad[POSITIONS_HEADER_LEN] ^= 0x01;
    assert!(matches!(
        PositionsSectionReader::open(&bad)
            .expect("header open")
            .verify_payload(),
        Err(PositionsError::PayloadChecksumMismatch { .. })
    ));

    // Invalid bit_width > 32 in SIMD-BP128 block.
    let mut bad = pos_bytes.clone();
    bad[meta.pos_offset as usize] = 33;
    let sec = PositionsSectionReader::open(&bad).expect("header open");
    let mut r = sec.open_term(&meta).expect("open term");
    r.begin_doc(140);
    assert_eq!(
        r.next_occurrence(),
        Err(PositionsError::InvalidBitWidth { bit_width: 33 })
    );
    let mut r_skip = sec.open_term(&meta).expect("open term skip");
    assert_eq!(
        r_skip.skip_occurrences(128),
        Err(PositionsError::InvalidBitWidth { bit_width: 33 })
    );

    // Truncated SIMD-BP128 block.
    let mut trunc_meta = meta;
    trunc_meta.pos_len = 2;
    let sec_ok = PositionsSectionReader::open(&pos_bytes).expect("open");
    let mut r_trunc = sec_ok.open_term(&trunc_meta).expect("open trunc");
    r_trunc.begin_doc(140);
    assert_eq!(
        r_trunc.next_occurrence(),
        Err(PositionsError::TruncatedStream {
            stream: "positions"
        })
    );
    let mut r_trunc_skip = sec_ok.open_term(&trunc_meta).expect("open trunc skip");
    assert_eq!(
        r_trunc_skip.skip_occurrences(128),
        Err(PositionsError::TruncatedStream {
            stream: "positions"
        })
    );

    // Truncated VINT_TAIL.
    let mut tail_writer = PositionsSectionWriter::new();
    let tail_occs = [
        PositionOccurrence::position_only(0),
        PositionOccurrence::position_only(200),
    ];
    let mut tail_meta = tail_writer
        .write_term(IndexOptions::Positions, [(0, tail_occs.as_slice())])
        .expect("write tail");
    let tail_bytes = tail_writer.finish().expect("finish tail");
    tail_meta.pos_len -= 1;
    let tail_sec = PositionsSectionReader::open(&tail_bytes).expect("open tail");
    let mut r_tail = tail_sec.open_term(&tail_meta).expect("open tail term");
    r_tail.begin_doc(2);
    assert!(matches!(
        r_tail.next_occurrence(),
        Err(PositionsError::Varint(_) | PositionsError::TruncatedStream { .. })
    ));
}
