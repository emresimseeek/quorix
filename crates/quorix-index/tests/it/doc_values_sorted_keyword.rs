//! Integration tests for `.qseg` Section 4 (`DOC_VALUES`) front-coded sorted keyword Doc Values
//! (`ColumnKind::SortedKeyword = 10`).
//!
//! Strictly 100% safe Rust (zero `unsafe`).

use quorix_common::{FieldId, SELECTION_MASK_DOCS, SELECTION_MASK_WORDS, SegmentUlid};
use quorix_index::doc_values::{
    DOC_VALUES_ALIGN, DOC_VALUES_BLOCK_DOCS, DOC_VALUES_HEADER_LEN, DocValuesError,
    DocValuesSectionReader, DocValuesSectionWriter, FRONT_CODE_BLOCK_SIZE,
    FRONT_CODED_DICT_HEADER_LEN, FrontCodedDict, ORDINAL_BLOCK_HEADER_LEN, OrdinalEncoding,
    PresenceKind, SORTED_KEYWORD_HEADER_LEN, encode_front_coded_dict,
};
use quorix_index::postings::{Bp128Codec, encode_varint_u32};
use quorix_index::qseg::{FieldInfoEntry, FieldInfosProto, QsegReader, QsegWriter, SectionKind};
use quorix_storage::{MmapSlice, crc32c};
use xxhash_rust::xxh3::xxh3_64;

#[cfg(miri)]
const LARGE_DOCS: usize = 5_000;
#[cfg(not(miri))]
const LARGE_DOCS: usize = 500_000;

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn mask_contains(mask: &[u64; SELECTION_MASK_WORDS], offset: usize) -> bool {
    ((mask[offset / 64] >> (offset % 64)) & 1) != 0
}

fn build_mixed_utf8_vocab() -> Vec<String> {
    let mut vocab: Vec<String> = vec![
        String::new(),
        "İstanbul".to_owned(),
        "İstanbul/Boğaziçi".to_owned(),
        "İstanbul/Kadıköy".to_owned(),
        "ılgaz".to_owned(),
        "ğüneş".to_owned(),
        "şişli".to_owned(),
        "ÇİĞDEM".to_owned(),
        "東京".to_owned(),
        "東京都".to_owned(),
        "東京都渋谷区".to_owned(),
        "東京都新宿区".to_owned(),
        "日本語".to_owned(),
        "🚀".to_owned(),
        "🚀/launch".to_owned(),
        "👨‍👩‍👧‍👦".to_owned(),
        "🇹🇷".to_owned(),
    ];

    let long_prefix_a = "service/eu-central-1/prod/ingress/edge/".repeat(9); // 351 B
    let long_prefix_b = "analytics/events/warehouse/partition/".repeat(12); // 444 B
    for i in 0..32 {
        vocab.push(format!("{long_prefix_a}node-{i:04}/status-ok"));
        vocab.push(format!("{long_prefix_b}shard-{i:04}/segment-001"));
    }

    let regions = ["us-east-1", "us-west-2", "eu-west-1", "ap-northeast-1"];
    let envs = ["prod", "staging", "dev", "canary"];
    #[cfg(miri)]
    let path_count = 64usize;
    #[cfg(not(miri))]
    let path_count = 1_024usize;
    for i in 0..path_count {
        let region = regions[i % regions.len()];
        let env = envs[(i / 4) % envs.len()];
        vocab.push(format!(
            "cluster/{region}/{env}/service-{:03}/endpoint-{i:04}",
            i / 8
        ));
    }

    vocab.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
    vocab.dedup();
    vocab
}

fn patch_column_checksum(section: &mut [u8], dir_idx: usize) {
    let entry_start = DOC_VALUES_HEADER_LEN + dir_idx * 40;
    let off = u64::from_le_bytes(
        section[entry_start + 16..entry_start + 24]
            .try_into()
            .expect("off"),
    ) as usize;
    let len = u64::from_le_bytes(
        section[entry_start + 24..entry_start + 32]
            .try_into()
            .expect("len"),
    ) as usize;
    let digest = xxh3_64(&section[off..off + len]);
    section[entry_start + 32..entry_start + 40].copy_from_slice(&digest.to_le_bytes());
}

fn recompute_dict_and_col_crcs(col: &mut [u8]) {
    let dict_off = u64::from_le_bytes(col[24..32].try_into().expect("dict_off")) as usize;
    let dict_len = u64::from_le_bytes(col[32..40].try_into().expect("dict_len")) as usize;
    let dict_crc = crc32c(&col[dict_off..dict_off + 32]);
    col[dict_off + 32..dict_off + 36].copy_from_slice(&dict_crc.to_le_bytes());
    let _ = dict_len;
    let col_crc = crc32c(&col[..56]);
    col[56..60].copy_from_slice(&col_crc.to_le_bytes());
}

fn field_info(field_id: u32, name: &str, field_type: &str, multi_valued: bool) -> FieldInfoEntry {
    FieldInfoEntry {
        field_id,
        name: name.to_owned(),
        field_type: field_type.to_owned(),
        multi_valued,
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

#[test]
fn sorted_keyword_500k_mixed_utf8_sparse_and_multi_valued() {
    let vocab = build_mixed_utf8_vocab();
    assert!(vocab.iter().any(|s| s.is_empty()));
    assert!(vocab.iter().any(|s| s.len() > 256));
    assert!(vocab.iter().any(|s| s == "İstanbul"));
    assert!(vocab.iter().any(|s| s == "日本語"));
    assert!(vocab.iter().any(|s| s == "👨‍👩‍👧‍👦"));

    let mut rng = 0x517C_C1B7_2722_0A95_u64;
    let const_term = "İstanbul".to_owned();

    // Mixed single-valued column covering AllPresent+BP128, AllMissing, Bitmap+BP128,
    // AllPresent+Const, and Bitmap+Const blocks (in 500k mode every block kind appears).
    let mut single_mixed: Vec<Option<&str>> = Vec::with_capacity(LARGE_DOCS);
    let mut all_missing: Vec<Option<&str>> = Vec::with_capacity(LARGE_DOCS);
    let mut const_only: Vec<Option<&str>> = Vec::with_capacity(LARGE_DOCS);
    let mut const_sparse: Vec<Option<&str>> = Vec::with_capacity(LARGE_DOCS);
    let mut multi_col: Vec<Vec<&str>> = Vec::with_capacity(LARGE_DOCS);

    for i in 0..LARGE_DOCS {
        let block = i / DOC_VALUES_BLOCK_DOCS;
        let local = i % DOC_VALUES_BLOCK_DOCS;
        let pick = (xorshift64(&mut rng) as usize) % vocab.len();
        let sv = match block % 5 {
            0 => Some(vocab[pick].as_str()),
            1 => {
                if cfg!(miri) {
                    if local.is_multiple_of(3) {
                        Some(vocab[pick].as_str())
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            2 => {
                if local.is_multiple_of(4) {
                    None
                } else {
                    Some(vocab[pick].as_str())
                }
            }
            3 => Some(const_term.as_str()),
            _ => {
                if local.is_multiple_of(5) {
                    Some(const_term.as_str())
                } else {
                    None
                }
            }
        };
        single_mixed.push(sv);
        all_missing.push(None);
        const_only.push(Some(const_term.as_str()));
        const_sparse.push(if block == 0 {
            None
        } else if local.is_multiple_of(3) {
            Some(const_term.as_str())
        } else {
            None
        });

        let mv_len = match block % 3 {
            0 => ((xorshift64(&mut rng) as usize) % 5) + 1, // AllPresent (1..=5)
            1 => {
                if cfg!(miri) {
                    (xorshift64(&mut rng) as usize) % 6 // Bitmap (0..=5)
                } else {
                    0 // AllMissing block
                }
            }
            _ => (xorshift64(&mut rng) as usize) % 6, // Bitmap (0..=5)
        };
        let mut row = Vec::with_capacity(mv_len);
        for _ in 0..mv_len {
            let idx = (xorshift64(&mut rng) as usize) % vocab.len();
            row.push(vocab[idx].as_str());
        }
        multi_col.push(row);
    }

    let mut writer = DocValuesSectionWriter::new(LARGE_DOCS as u32).expect("writer");
    writer
        .add_sorted_keyword_column(FieldId::new(1), &single_mixed)
        .expect("single_mixed");
    writer
        .add_sorted_keyword_column(FieldId::new(2), &all_missing)
        .expect("all_missing");
    writer
        .add_sorted_keyword_column(FieldId::new(3), &const_only)
        .expect("const_only");
    writer
        .add_sorted_keyword_column(FieldId::new(4), &const_sparse)
        .expect("const_sparse");
    writer
        .add_sorted_keyword_multi_column(FieldId::new(5), &multi_col)
        .expect("multi_col");
    let (bytes, summary) = writer.finish().expect("finish");

    let section = DocValuesSectionReader::open(&bytes).expect("open section");
    section.verify_all_columns().expect("checksums");

    let r_mixed = section
        .sorted_keyword_column(FieldId::new(1))
        .expect("open mixed");
    let r_missing = section
        .sorted_keyword_column(FieldId::new(2))
        .expect("open missing");
    let r_const = section
        .sorted_keyword_column(FieldId::new(3))
        .expect("open const");
    let r_const_sparse = section
        .sorted_keyword_column(FieldId::new(4))
        .expect("open const sparse");
    let r_multi = section
        .sorted_keyword_column(FieldId::new(5))
        .expect("open multi");

    // Verify presence & encoding diversity under both 500k and 5k Miri.
    assert_eq!(
        r_missing
            .single_valued_block_header(0)
            .expect("m0")
            .presence(),
        Ok(PresenceKind::AllMissing)
    );
    assert_eq!(r_missing.term_count(), 0);
    assert_eq!(
        r_const
            .single_valued_block_header(0)
            .expect("c0")
            .encoding_kind(),
        Ok(OrdinalEncoding::Const)
    );
    assert_eq!(
        r_const
            .single_valued_block_header(0)
            .expect("c0")
            .presence(),
        Ok(PresenceKind::AllPresent)
    );
    assert_eq!(
        r_const_sparse
            .single_valued_block_header(0)
            .expect("cs0")
            .presence(),
        Ok(PresenceKind::AllMissing)
    );
    assert_eq!(
        r_const_sparse
            .single_valued_block_header(1)
            .expect("cs1")
            .presence(),
        Ok(PresenceKind::Bitmap)
    );
    assert_eq!(
        r_const_sparse
            .single_valued_block_header(1)
            .expect("cs1")
            .encoding_kind(),
        Ok(OrdinalEncoding::Const)
    );
    #[cfg(not(miri))]
    {
        assert_eq!(
            r_mixed
                .single_valued_block_header(1)
                .expect("b1")
                .presence(),
            Ok(PresenceKind::AllMissing)
        );
        assert_eq!(
            r_mixed
                .single_valued_block_header(3)
                .expect("b3")
                .encoding_kind(),
            Ok(OrdinalEncoding::Const)
        );
        assert_eq!(
            r_mixed
                .single_valued_block_header(4)
                .expect("b4")
                .presence(),
            Ok(PresenceKind::Bitmap)
        );
        assert_eq!(
            r_mixed
                .single_valued_block_header(4)
                .expect("b4")
                .encoding_kind(),
            Ok(OrdinalEncoding::Const)
        );
    }

    // Collect actual sorted terms from r_mixed dictionary and verify strict monotonicity.
    let dict = r_mixed.dict();
    let mut dict_terms: Vec<Vec<u8>> = Vec::with_capacity(dict.term_count() as usize);
    let mut raw_dict_bytes = 0usize;
    let mut iter = dict.iter();
    while let Some((ord, term)) = iter.next_term() {
        assert_eq!(ord as usize, dict_terms.len());
        if let Some(prev) = dict_terms.last() {
            assert!(prev.as_slice() < term, "non-monotonic dict at ord {ord}");
        }
        raw_dict_bytes += term.len();
        dict_terms.push(term.to_vec());
    }
    assert_eq!(dict_terms.len(), dict.term_count() as usize);
    assert_eq!(dict_terms.len(), vocab.len());

    // Exact ord -> bytes via anchor_bytes, decode_ord_into, and get_term_owned.
    let mut scratch = Vec::with_capacity(dict.max_term_len() as usize);
    for (b, chunk) in dict_terms.chunks(FRONT_CODE_BLOCK_SIZE).enumerate() {
        assert_eq!(dict.anchor_bytes(b), Some(chunk[0].as_slice()));
    }
    for (ord, expected) in dict_terms.iter().enumerate() {
        dict.decode_ord_into(ord as u32, &mut scratch)
            .expect("decode_ord_into");
        assert_eq!(scratch.as_slice(), expected.as_slice());
        assert_eq!(r_mixed.lookup_term(expected), Ok(ord as u32));
        if ord.is_multiple_of(31) {
            assert_eq!(dict.get_term_owned(ord as u32).expect("owned"), *expected);
        }
    }

    // Verify Err(insert_pos) across boundaries, prefixes, Turkish/CJK/emoji, and >256B keys.
    let mut probes: Vec<Vec<u8>> = vec![
        b"\x01".to_vec(),
        b"cluster/".to_vec(),
        b"cluster/ap-northeast-1/prod/service-000/endpoint-0000!".to_vec(),
        b"cluster/zz-nonexistent".to_vec(),
        "İstanbul/".as_bytes().to_vec(),
        "ğ".as_bytes().to_vec(),
        "東京!".as_bytes().to_vec(),
        "🚀/a".as_bytes().to_vec(),
        "🚀/z".as_bytes().to_vec(),
        format!(
            "{}node-0000/status-oa",
            "service/eu-central-1/prod/ingress/edge/".repeat(9)
        )
        .into_bytes(),
        format!(
            "{}node-0000/status-oz",
            "service/eu-central-1/prod/ingress/edge/".repeat(9)
        )
        .into_bytes(),
        format!(
            "{}shard-9999/segment-001",
            "analytics/events/warehouse/partition/".repeat(12)
        )
        .into_bytes(),
        b"\xff\xff\xff".to_vec(),
    ];
    for b in (0..dict.block_count() as usize).step_by(3) {
        let mut p = dict.anchor_bytes(b).expect("anchor").to_vec();
        p.push(0x00);
        probes.push(p);
    }
    for probe in &probes {
        let expected = dict_terms
            .binary_search_by(|t| t.as_slice().cmp(probe.as_slice()))
            .map(|i| i as u32)
            .map_err(|i| i as u32);
        assert_eq!(r_mixed.lookup_term(probe), expected);
    }

    // Full doc -> ordinals verification via extract_ordinals_batch_1024 (all LARGE_DOCS).
    let full = [u64::MAX; SELECTION_MASK_WORDS];
    let mut pres = [0u64; SELECTION_MASK_WORDS];
    let mut ords = [0u32; SELECTION_MASK_DOCS as usize];
    for base in (0..LARGE_DOCS).step_by(SELECTION_MASK_DOCS as usize) {
        let end = (base + SELECTION_MASK_DOCS as usize).min(LARGE_DOCS);
        let active = r_mixed
            .extract_ordinals_batch_1024(base as u32, &full, &mut pres, &mut ords)
            .expect("extract mixed");
        let mut exp_active = 0u32;
        for i in 0..(end - base) {
            match single_mixed[base + i] {
                Some(s) => {
                    exp_active += 1;
                    assert!(mask_contains(&pres, i));
                    assert_eq!(dict_terms[ords[i] as usize].as_slice(), s.as_bytes());
                }
                None => {
                    assert!(!mask_contains(&pres, i));
                }
            }
        }
        assert_eq!(active, exp_active);
    }

    // Unaligned base_doc + sparse live_mask check for single-valued & multi-valued.
    let sparse_live = [0xA5A5_5A5A_0F0F_F0F0_u64; SELECTION_MASK_WORDS];
    let unaligned_base = 1003u32;
    let active_u = r_mixed
        .extract_ordinals_batch_1024(unaligned_base, &sparse_live, &mut pres, &mut ords)
        .expect("unaligned extract");
    let mut exp_u = 0u32;
    for i in 0..SELECTION_MASK_DOCS as usize {
        let doc = unaligned_base as usize + i;
        if doc < LARGE_DOCS
            && mask_contains(&sparse_live, i)
            && let Some(s) = single_mixed[doc]
        {
            exp_u += 1;
            assert!(mask_contains(&pres, i));
            assert_eq!(dict_terms[ords[i] as usize].as_slice(), s.as_bytes());
        } else {
            assert!(!mask_contains(&pres, i));
        }
    }
    assert_eq!(active_u, exp_u);

    // Full multi-valued verification via for_each_batch_1024_ordinals across all LARGE_DOCS.
    // SortedKeyword stores sorted unique terms per doc (Lucene SortedSetDocValues semantics).
    let multi_col_sorted: Vec<Vec<&str>> = multi_col
        .iter()
        .map(|doc| {
            let mut v = doc.clone();
            v.sort_unstable();
            v.dedup();
            v
        })
        .collect();
    let mv_dict = r_multi.dict();
    let mut mv_terms: Vec<Vec<u8>> = Vec::with_capacity(mv_dict.term_count() as usize);
    let mut mv_iter = mv_dict.iter();
    while let Some((_, t)) = mv_iter.next_term() {
        mv_terms.push(t.to_vec());
    }
    let mut cur_doc = 0u32;
    let mut cur_pos = 0usize;
    let mut total_mv_pairs = 0usize;
    for base in (0..LARGE_DOCS).step_by(SELECTION_MASK_DOCS as usize) {
        r_multi
            .for_each_batch_1024_ordinals(base as u32, &full, |doc_id, ord| {
                if doc_id != cur_doc {
                    cur_doc = doc_id;
                    cur_pos = 0;
                }
                let expected = multi_col_sorted[doc_id as usize][cur_pos];
                assert_eq!(mv_terms[ord as usize].as_slice(), expected.as_bytes());
                cur_pos += 1;
                total_mv_pairs += 1;
            })
            .expect("for_each mv");
    }
    let expected_mv_pairs: usize = multi_col_sorted.iter().map(Vec::len).sum();
    assert_eq!(total_mv_pairs, expected_mv_pairs);

    // Spot-check single-doc doc_ordinals API (full check at edges + stride).
    let mut doc_buf = Vec::new();
    for doc_id in 0..LARGE_DOCS {
        #[cfg(miri)]
        let check = doc_id < 16 || doc_id.is_multiple_of(509) || doc_id + 8 >= LARGE_DOCS;
        #[cfg(not(miri))]
        let check = doc_id < 64 || doc_id.is_multiple_of(197) || doc_id + 64 >= LARGE_DOCS;
        if check {
            r_mixed
                .doc_ordinals(doc_id as u32, &mut doc_buf)
                .expect("doc_ordinals single");
            match single_mixed[doc_id] {
                None => assert!(doc_buf.is_empty()),
                Some(s) => {
                    assert_eq!(doc_buf.len(), 1);
                    assert_eq!(dict_terms[doc_buf[0] as usize].as_slice(), s.as_bytes());
                }
            }
            r_multi
                .doc_ordinals(doc_id as u32, &mut doc_buf)
                .expect("doc_ordinals mv");
            assert_eq!(doc_buf.len(), multi_col_sorted[doc_id].len());
            for (&ord, &s) in doc_buf.iter().zip(&multi_col_sorted[doc_id]) {
                assert_eq!(mv_terms[ord as usize].as_slice(), s.as_bytes());
            }
        }
    }

    // Also test unaligned for_each_batch_1024_ordinals on multi-valued.
    let mut unaligned_pairs = 0usize;
    let mut mv_pos_map = 0usize;
    let mut last_doc = u32::MAX;
    r_multi
        .for_each_batch_1024_ordinals(unaligned_base, &sparse_live, |doc_id, ord| {
            let offset = doc_id as usize - unaligned_base as usize;
            assert!(mask_contains(&sparse_live, offset));
            if doc_id != last_doc {
                last_doc = doc_id;
                mv_pos_map = 0;
            }
            assert_eq!(
                mv_terms[ord as usize].as_slice(),
                multi_col_sorted[doc_id as usize][mv_pos_map].as_bytes()
            );
            mv_pos_map += 1;
            unaligned_pairs += 1;
        })
        .expect("unaligned mv for_each");
    let exp_unaligned_pairs: usize = (0..SELECTION_MASK_DOCS as usize)
        .filter(|&i| unaligned_base as usize + i < LARGE_DOCS && mask_contains(&sparse_live, i))
        .map(|i| multi_col_sorted[unaligned_base as usize + i].len())
        .sum();
    assert_eq!(unaligned_pairs, exp_unaligned_pairs);

    let mixed_stats = &summary.columns[0];
    let mv_stats = &summary.columns[4];
    eprintln!(
        "stats ({LARGE_DOCS} docs, {} unique terms): dict raw={}B encoded={}B ratio={:.2}x | single_mixed raw={}B encoded={}B ratio={:.2}x | multi raw={}B encoded={}B ratio={:.2}x",
        dict.term_count(),
        raw_dict_bytes,
        dict.dict_bytes_len(),
        raw_dict_bytes as f64 / dict.dict_bytes_len() as f64,
        mixed_stats.raw_bytes,
        mixed_stats.data_len,
        mixed_stats.compression_ratio(),
        mv_stats.raw_bytes,
        mv_stats.data_len,
        mv_stats.compression_ratio(),
    );
}

#[test]
fn sorted_keyword_multi_valued_sub_block_crossing_and_empty_segment() {
    // 0-doc segment round-trip.
    let empty_single: Vec<Option<&str>> = Vec::new();
    let empty_mv: Vec<Vec<&str>> = Vec::new();
    let mut w_empty = DocValuesSectionWriter::new(0).expect("w_empty");
    w_empty
        .add_sorted_keyword_column(FieldId::new(1), &empty_single)
        .expect("empty single");
    w_empty
        .add_sorted_keyword_multi_column(FieldId::new(2), &empty_mv)
        .expect("empty mv");
    let (empty_bytes, _) = w_empty.finish().expect("finish empty");
    let s_empty = DocValuesSectionReader::open(&empty_bytes).expect("open empty");
    let r_es = s_empty
        .sorted_keyword_column(FieldId::new(1))
        .expect("r_es");
    let r_em = s_empty
        .sorted_keyword_column(FieldId::new(2))
        .expect("r_em");
    assert_eq!(r_es.doc_count(), 0);
    assert_eq!(r_es.term_count(), 0);
    assert_eq!(r_es.block_count(), 0);
    assert_eq!(r_em.doc_count(), 0);
    assert!(r_em.is_multi_valued());

    // Multi-valued doc crossing the 4096-ordinal sub-block boundary (distinct terms, since
    // SortedKeyword deduplicates per doc).
    let mut boundary_docs: Vec<Vec<String>> =
        (0..DOC_VALUES_BLOCK_DOCS).map(|_| Vec::new()).collect();
    boundary_docs[0] = (0..4090).map(|i| format!("tag/{i:04}")).collect();
    boundary_docs[1] = (0..25).map(|i| format!("extra/{i:04}")).collect();
    boundary_docs[2] = vec!["tail/last".to_owned()];

    let mut w_cross = DocValuesSectionWriter::new(DOC_VALUES_BLOCK_DOCS as u32).expect("w_cross");
    w_cross
        .add_sorted_keyword_multi_column(FieldId::new(1), &boundary_docs)
        .expect("cross col");
    let (cross_bytes, _) = w_cross.finish().expect("finish cross");
    let s_cross = DocValuesSectionReader::open(&cross_bytes).expect("open cross");
    let r_cross = s_cross
        .sorted_keyword_column(FieldId::new(1))
        .expect("r_cross");
    assert_eq!(
        r_cross
            .multi_valued_block_header(0)
            .expect("hdr")
            .sub_block_count,
        2
    );

    let mut out = Vec::new();
    let mut term = Vec::new();
    for doc_id in 0..4u32 {
        r_cross
            .doc_ordinals(doc_id, &mut out)
            .expect("doc_ordinals");
        assert_eq!(out.len(), boundary_docs[doc_id as usize].len());
        for (&ord, expected) in out.iter().zip(&boundary_docs[doc_id as usize]) {
            r_cross
                .dict()
                .decode_ord_into(ord, &mut term)
                .expect("term");
            assert_eq!(term.as_slice(), expected.as_bytes());
        }
    }
    let full = [u64::MAX; SELECTION_MASK_WORDS];
    let mut count_doc1 = 0usize;
    r_cross
        .for_each_batch_1024_ordinals(0, &full, |doc_id, ord| {
            if doc_id == 1 {
                r_cross
                    .dict()
                    .decode_ord_into(ord, &mut term)
                    .expect("term");
                assert_eq!(term.as_slice(), boundary_docs[1][count_doc1].as_bytes());
                count_doc1 += 1;
            }
        })
        .expect("for_each");
    assert_eq!(count_doc1, 25);
}

#[test]
fn sorted_keyword_qseg_v12_bundle_coexistence_with_numeric() {
    let n = DOC_VALUES_BLOCK_DOCS + 137;
    let timestamps: Vec<Option<i64>> = (0..n)
        .map(|i| {
            if i.is_multiple_of(5) {
                None
            } else {
                Some(1_765_000_000_000 + (i as i64) * 1_000)
            }
        })
        .collect();
    let multi_nums: Vec<Vec<i64>> = (0..n)
        .map(|i| {
            if i.is_multiple_of(4) {
                vec![]
            } else {
                vec![i as i64 * 10, i as i64 * 10 + 5]
            }
        })
        .collect();
    let kw_single: Vec<Option<String>> = (0..n)
        .map(|i| {
            if i.is_multiple_of(3) {
                None
            } else {
                Some(format!("env/prod/region-{}", i % 7))
            }
        })
        .collect();
    let kw_multi: Vec<Vec<String>> = (0..n)
        .map(|i| match i % 4 {
            0 => vec![],
            1 => vec!["İstanbul".to_owned()],
            2 => vec!["alpha".to_owned(), "日本語".to_owned()],
            _ => vec!["🚀".to_owned(), "alpha".to_owned(), "zeta".to_owned()],
        })
        .collect();

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field_info(1, "@timestamp", "date", false),
            field_info(2, "latency_buckets", "long", true),
            field_info(3, "env_path", "keyword", false),
            field_info(4, "tags", "keyword", true),
        ],
    };

    let mut dv = DocValuesSectionWriter::new(n as u32).expect("dv");
    dv.add_date_millis_column(FieldId::new(1), &timestamps)
        .expect("ts");
    dv.add_multi_i64_column(FieldId::new(2), &multi_nums)
        .expect("mv num");
    dv.add_sorted_keyword_column(FieldId::new(3), &kw_single)
        .expect("kw single");
    dv.add_sorted_keyword_multi_column(FieldId::new(4), &kw_multi)
        .expect("kw multi");
    dv.validate_against_field_infos(&field_infos)
        .expect("field infos parity");

    let ulid = SegmentUlid::from_bytes([0xAB; 16]);
    let mut qseg_writer = QsegWriter::new(ulid, n as u32).expect("qseg");
    qseg_writer
        .add_field_infos(&field_infos)
        .expect("field infos");
    dv.write_to_qseg(&mut qseg_writer).expect("write dv");
    let (bundle, summary) = qseg_writer.into_bytes().expect("bundle");

    let qseg = QsegReader::open_slice(MmapSlice::from_bytes(bundle)).expect("open qseg");
    assert_eq!(
        qseg.verify_full_file_xxh3_128().expect("file hash"),
        summary.file_xxh3_128
    );
    qseg.verify_section(SectionKind::DocValues)
        .expect("verify section 4");
    let dv_entry = qseg
        .section_entry(SectionKind::DocValues)
        .expect("dv entry");
    assert_eq!(dv_entry.offset % 4096, 0);

    let dv_decoded = quorix_index::decode_doc_values_bytes(
        qseg.section_bytes(SectionKind::DocValues)
            .expect("dv bytes"),
    )
    .expect("decode dv");
    let section = DocValuesSectionReader::open(&dv_decoded).expect("open dv");
    section.verify_all_columns().expect("verify all cols");

    // Numeric readback.
    let ts_col = section
        .open_numeric_column(FieldId::new(1))
        .expect("ts col");
    assert_eq!(ts_col.data_offset() % DOC_VALUES_ALIGN as u64, 0);
    let full = [u64::MAX; SELECTION_MASK_WORDS];
    let mut pres = [0u64; SELECTION_MASK_WORDS];
    let mut ts_vals = [0i64; SELECTION_MASK_DOCS as usize];
    ts_col
        .extract_batch_1024_i64(0, &full, &mut pres, &mut ts_vals)
        .expect("extract ts");
    for i in 0..128 {
        assert_eq!(mask_contains(&pres, i), timestamps[i].is_some());
        if let Some(expected) = timestamps[i] {
            assert_eq!(ts_vals[i], expected);
        }
    }
    let mv_num_col = section
        .open_numeric_column(FieldId::new(2))
        .expect("mv num");
    assert_eq!(
        mv_num_col
            .iter_doc_values_i64(1)
            .expect("doc1")
            .collect::<Vec<_>>(),
        multi_nums[1]
    );

    // Sorted keyword coexistence + 64B alignment + readback.
    let kw_s = section
        .sorted_keyword_column(FieldId::new(3))
        .expect("kw s");
    let kw_m = section
        .sorted_keyword_column(FieldId::new(4))
        .expect("kw m");
    for col in [&kw_s, &kw_m] {
        assert_eq!(col.data_offset() % DOC_VALUES_ALIGN as u64, 0);
        for b in 0..col.block_count() {
            assert_eq!(col.block_section_offset(b).expect("b off") % 64, 0);
            if let Some(bmp_off) = col
                .block_presence_bitmap_section_offset(b)
                .expect("bmp off")
            {
                assert_eq!(bmp_off % 64, 0);
            }
        }
    }
    // Verify ALL n docs using batch APIs.
    let mut kw_s_ords = [0u32; SELECTION_MASK_DOCS as usize];
    let mut buf = Vec::new();
    for base in (0..n).step_by(SELECTION_MASK_DOCS as usize) {
        let end = (base + SELECTION_MASK_DOCS as usize).min(n);
        kw_s.extract_ordinals_batch_1024(base as u32, &full, &mut pres, &mut kw_s_ords)
            .expect("extract kw_s");
        for i in 0..(end - base) {
            match &kw_single[base + i] {
                None => assert!(!mask_contains(&pres, i)),
                Some(s) => {
                    assert!(mask_contains(&pres, i));
                    kw_s.dict()
                        .decode_ord_into(kw_s_ords[i], &mut buf)
                        .expect("dec");
                    assert_eq!(buf.as_slice(), s.as_bytes());
                }
            }
        }
    }
    let kw_multi_sorted: Vec<Vec<String>> = kw_multi
        .iter()
        .map(|doc| {
            let mut v = doc.clone();
            v.sort();
            v.dedup();
            v
        })
        .collect();
    let mut mv_last_doc = u32::MAX;
    let mut mv_pos = 0usize;
    let mut mv_seen = 0usize;
    for base in (0..n).step_by(SELECTION_MASK_DOCS as usize) {
        kw_m.for_each_batch_1024_ordinals(base as u32, &full, |doc_id, ord| {
            if doc_id != mv_last_doc {
                mv_last_doc = doc_id;
                mv_pos = 0;
            }
            kw_m.dict().decode_ord_into(ord, &mut buf).expect("dec");
            assert_eq!(
                buf.as_slice(),
                kw_multi_sorted[doc_id as usize][mv_pos].as_bytes()
            );
            mv_pos += 1;
            mv_seen += 1;
        })
        .expect("for_each kw_m");
    }
    assert_eq!(mv_seen, kw_multi_sorted.iter().map(Vec::len).sum::<usize>());

    // Single-doc doc_ordinals verification (all docs outside Miri; edges + stride under Miri).
    let mut ords = Vec::new();
    for doc_id in 0..n {
        #[cfg(miri)]
        let check = doc_id < 16 || doc_id.is_multiple_of(509) || doc_id + 8 >= n;
        #[cfg(not(miri))]
        let check = true;
        if check {
            kw_s.doc_ordinals(doc_id as u32, &mut ords)
                .expect("kw s doc");
            match &kw_single[doc_id] {
                None => assert!(ords.is_empty()),
                Some(s) => {
                    assert_eq!(ords.len(), 1);
                    kw_s.dict().decode_ord_into(ords[0], &mut buf).expect("dec");
                    assert_eq!(buf.as_slice(), s.as_bytes());
                }
            }
            kw_m.doc_ordinals(doc_id as u32, &mut ords)
                .expect("kw m doc");
            assert_eq!(ords.len(), kw_multi_sorted[doc_id].len());
            for (&ord, s) in ords.iter().zip(&kw_multi_sorted[doc_id]) {
                kw_m.dict().decode_ord_into(ord, &mut buf).expect("dec");
                assert_eq!(buf.as_slice(), s.as_bytes());
            }
        }
    }
}

#[test]
fn sorted_keyword_corruption_rejection() {
    // Prepare 20 unique terms (>= 2 front-coded blocks) with shared prefix.
    let terms: Vec<String> = (0..20).map(|i| format!("key_{i:02}_val")).collect();
    let single: Vec<Option<&str>> = (0..200usize)
        .map(|i| {
            if i.is_multiple_of(7) {
                None
            } else {
                Some(terms[i % terms.len()].as_str())
            }
        })
        .collect();
    let const_col: Vec<Option<&str>> = vec![Some("single_term"); 200];
    let mv_col: Vec<Vec<&str>> = (0..200)
        .map(|i| vec![terms[i % terms.len()].as_str()])
        .collect();
    let num_col: Vec<i64> = (0..200).map(|i| i as i64).collect();

    let mut w = DocValuesSectionWriter::new(200).expect("w");
    w.add_sorted_keyword_column(FieldId::new(1), &single)
        .expect("single");
    w.add_sorted_keyword_column(FieldId::new(2), &const_col)
        .expect("const");
    w.add_sorted_keyword_multi_column(FieldId::new(3), &mv_col)
        .expect("mv");
    w.add_dense_i64_column(FieldId::new(4), &num_col)
        .expect("num");
    let (valid, _) = w.finish().expect("finish");

    let entry_off = |buf: &[u8], idx: usize| -> (usize, usize) {
        let s = DOC_VALUES_HEADER_LEN + idx * 40;
        let off = u64::from_le_bytes(buf[s + 16..s + 24].try_into().unwrap()) as usize;
        let len = u64::from_le_bytes(buf[s + 24..s + 32].try_into().unwrap()) as usize;
        (off, len)
    };

    // 1. Bad QDV1 magic & CRC32C.
    let mut bad_qdv_magic = valid.clone();
    bad_qdv_magic[0] = b'Z';
    assert!(matches!(
        DocValuesSectionReader::open(&bad_qdv_magic),
        Err(DocValuesError::BadMagic { .. })
    ));
    let mut bad_qdv_crc = valid.clone();
    bad_qdv_crc[8] ^= 1;
    assert!(matches!(
        DocValuesSectionReader::open(&bad_qdv_crc),
        Err(DocValuesError::HeaderCrcMismatch { .. })
    ));

    // 2. Bad column_xxh3_64.
    let mut bad_hash = valid.clone();
    let (c0_off, c0_len) = entry_off(&valid, 0);
    bad_hash[c0_off] ^= 0xFF;
    let s = DocValuesSectionReader::open(&bad_hash).expect("open dir");
    assert!(matches!(
        s.sorted_keyword_column(FieldId::new(1)),
        Err(DocValuesError::ColumnChecksumMismatch { field_id: 1, .. })
    ));

    // 3. Bad QSK1 magic & CRC32C (with patched column hash).
    let mut bad_qsk_magic = valid.clone();
    bad_qsk_magic[c0_off] = b'X';
    patch_column_checksum(&mut bad_qsk_magic, 0);
    let s = DocValuesSectionReader::open(&bad_qsk_magic).expect("dir");
    assert!(matches!(
        s.sorted_keyword_column(FieldId::new(1)),
        Err(DocValuesError::BadMagic { .. })
    ));
    let mut bad_qsk_crc = valid.clone();
    bad_qsk_crc[c0_off + 8] ^= 1;
    patch_column_checksum(&mut bad_qsk_crc, 0);
    let s = DocValuesSectionReader::open(&bad_qsk_crc).expect("dir");
    assert!(matches!(
        s.sorted_keyword_column(FieldId::new(1)),
        Err(DocValuesError::HeaderCrcMismatch { .. })
    ));

    // 4. Bad QFD1 magic & CRC32C.
    let mut bad_qfd_magic = valid.clone();
    bad_qfd_magic[c0_off + SORTED_KEYWORD_HEADER_LEN] = b'X';
    patch_column_checksum(&mut bad_qfd_magic, 0);
    let s = DocValuesSectionReader::open(&bad_qfd_magic).expect("dir");
    assert!(matches!(
        s.sorted_keyword_column(FieldId::new(1)),
        Err(DocValuesError::BadMagic { .. })
    ));
    let mut bad_qfd_crc = valid.clone();
    bad_qfd_crc[c0_off + SORTED_KEYWORD_HEADER_LEN + 8] ^= 1;
    patch_column_checksum(&mut bad_qfd_crc, 0);
    let s = DocValuesSectionReader::open(&bad_qfd_crc).expect("dir");
    assert!(matches!(
        s.sorted_keyword_column(FieldId::new(1)),
        Err(DocValuesError::HeaderCrcMismatch { .. })
    ));

    // 5. Out-of-order dictionary tests (direct QFD1 payloads + encode rejections).
    assert!(encode_front_coded_dict(&[b"beta".as_slice(), b"alpha".as_slice()]).is_err());
    assert!(encode_front_coded_dict(&[b"dup", b"dup"]).is_err());
    let dict_raw = encode_front_coded_dict(&terms).expect("dict");
    let block1_rel = u64::from_le_bytes(
        dict_raw[FRONT_CODED_DICT_HEADER_LEN + 8..FRONT_CODED_DICT_HEADER_LEN + 16]
            .try_into()
            .unwrap(),
    ) as usize;
    let blocks_base = FRONT_CODED_DICT_HEADER_LEN + 3 * 8;
    // (a) Cross-block anchor made smaller than previous term ("key_16_val" -> "key_00_val").
    let mut ooo_anchor = dict_raw.clone();
    ooo_anchor[blocks_base + block1_rel + 1..blocks_base + block1_rel + 11]
        .copy_from_slice(b"key_00_val");
    assert!(matches!(
        FrontCodedDict::open(&ooo_anchor),
        Err(DocValuesError::CorruptBlock { .. })
    ));
    // (b) In-block out-of-order delta suffix (mutate block 0 slot 1 first suffix byte '1' -> '0').
    let mut ooo_suffix = dict_raw.clone();
    // Block 0: [10]["key_00_val"][5][5]["1_val"]
    let slot1_suffix_byte = blocks_base + 1 + 10 + 2;
    ooo_suffix[slot1_suffix_byte] = b'0';
    assert!(matches!(
        FrontCodedDict::open(&ooo_suffix),
        Err(DocValuesError::CorruptBlock { .. })
    ));
    // (c) Non-canonical zero-length suffix crafted manually.
    let mut zero_suffix = Vec::new();
    let mut blocks = Vec::new();
    encode_varint_u32(3, &mut blocks);
    blocks.extend_from_slice(b"abc");
    encode_varint_u32(3, &mut blocks);
    encode_varint_u32(0, &mut blocks);
    let d_hdr = quorix_index::doc_values::FrontCodedDictHeader::new(2, 3, blocks.len() as u64)
        .expect("hdr");
    zero_suffix.extend_from_slice(&d_hdr.to_le_bytes());
    zero_suffix.extend_from_slice(&0u64.to_le_bytes());
    zero_suffix.extend_from_slice(&(blocks.len() as u64).to_le_bytes());
    zero_suffix.extend_from_slice(&blocks);
    assert!(matches!(
        FrontCodedDict::open(&zero_suffix),
        Err(DocValuesError::CorruptBlock { .. })
    ));

    // 6. Truncated dictionary block.
    let mut trunc_dict = dict_raw.clone();
    trunc_dict.truncate(dict_raw.len() - 3);
    assert!(matches!(
        FrontCodedDict::open(&trunc_dict),
        Err(DocValuesError::SectionTooShort { .. })
    ));

    // 7. Invalid ordinal >= term_count in CONST block.
    let mut bad_const = valid.clone();
    let (c1_off, _) = entry_off(&valid, 1);
    let c1_ord_off =
        u64::from_le_bytes(bad_const[c1_off + 40..c1_off + 48].try_into().unwrap()) as usize;
    let c1_blk0 = c1_off + c1_ord_off + 64; // skip padded [u64; 2] table
    bad_const[c1_blk0 + 8..c1_blk0 + 12].copy_from_slice(&1u32.to_le_bytes()); // term_count == 1
    patch_column_checksum(&mut bad_const, 1);
    let s = DocValuesSectionReader::open(&bad_const).expect("dir");
    let r_bad_const = s
        .sorted_keyword_column(FieldId::new(2))
        .expect("col hdr ok");
    assert!(matches!(
        r_bad_const.single_valued_block_header(0),
        Err(DocValuesError::CorruptBlock { .. })
    ));

    // 8. Invalid ordinal >= term_count in single-valued BP128 block (20 terms -> 5-bit width, values 20..31 fit in 5 bits!).
    let mut bad_bp = valid.clone();
    let c0_ord_off =
        u64::from_le_bytes(bad_bp[c0_off + 40..c0_off + 48].try_into().unwrap()) as usize;
    let c0_blk0 = c0_off + c0_ord_off + 64;
    let c0_payload = c0_blk0 + ORDINAL_BLOCK_HEADER_LEN + 512; // Bitmap presence
    bad_bp[c0_payload..c0_payload + 80].fill(0xFF); // forces decoded ordinals = 31 >= 20
    patch_column_checksum(&mut bad_bp, 0);
    let s = DocValuesSectionReader::open(&bad_bp).expect("dir");
    let r_bad_bp = s.sorted_keyword_column(FieldId::new(1)).expect("open ok");
    let full = [u64::MAX; SELECTION_MASK_WORDS];
    let mut pres = [0u64; SELECTION_MASK_WORDS];
    let mut ords = [0u32; SELECTION_MASK_DOCS as usize];
    assert!(matches!(
        r_bad_bp.extract_ordinals_batch_1024(0, &full, &mut pres, &mut ords),
        Err(DocValuesError::CorruptBlock { .. })
    ));

    // 9. Invalid ordinal >= term_count in multi-valued sub-block.
    let mut bad_mv = valid.clone();
    let (c2_off, _) = entry_off(&valid, 2);
    let c2_ord_off =
        u64::from_le_bytes(bad_mv[c2_off + 40..c2_off + 48].try_into().unwrap()) as usize;
    let c2_blk0 = c2_off + c2_ord_off + 64;
    // AllPresent multi-valued block: 64B MultiValuedBlockHeader + counts_bp (padded to 64B) + padded offset table (64B) + sub-block 0.
    let counts_bw0 = bad_mv[c2_blk0 + 32];
    let counts_bw1 = bad_mv[c2_blk0 + 33];
    let counts_bytes = (usize::from(counts_bw0) + usize::from(counts_bw1)) * 16;
    let table_start = (64 + counts_bytes).next_multiple_of(DOC_VALUES_ALIGN);
    let sub0_rel = u64::from_le_bytes(
        bad_mv[c2_blk0 + table_start..c2_blk0 + table_start + 8]
            .try_into()
            .unwrap(),
    ) as usize;
    let sub0_payload = c2_blk0 + sub0_rel + ORDINAL_BLOCK_HEADER_LEN;
    bad_mv[sub0_payload..sub0_payload + 80].fill(0xFF);
    patch_column_checksum(&mut bad_mv, 2);
    let s = DocValuesSectionReader::open(&bad_mv).expect("dir");
    let r_bad_mv = s
        .sorted_keyword_column(FieldId::new(3))
        .expect("open mv ok");
    assert!(matches!(
        r_bad_mv.for_each_batch_1024_ordinals(0, &full, |_, _| {}),
        Err(DocValuesError::CorruptBlock { .. })
    ));

    // 10. Truncated ordinal block.
    let mut trunc_col = valid.clone();
    let (c0_off2, _) = entry_off(&valid, 0);
    let c0_end = c0_off2 + c0_len;
    let s_off = DOC_VALUES_HEADER_LEN;
    let new_len = (c0_len - 16) as u64;
    trunc_col[s_off + 24..s_off + 32].copy_from_slice(&new_len.to_le_bytes());
    let _ = c0_end;
    let _ = recompute_dict_and_col_crcs;
    patch_column_checksum(&mut trunc_col, 0);
    let s = DocValuesSectionReader::open(&trunc_col).expect("dir");
    assert!(matches!(
        s.sorted_keyword_column(FieldId::new(1)),
        Err(DocValuesError::SectionTooShort { .. })
    ));

    // 11. Non-zero presence bitmap tail bits (200 docs -> byte 25..512 must be 0).
    let mut bad_tail = valid.clone();
    bad_tail[c0_blk0 + ORDINAL_BLOCK_HEADER_LEN + 25] = 0x01;
    patch_column_checksum(&mut bad_tail, 0);
    let s = DocValuesSectionReader::open(&bad_tail).expect("dir");
    let r_tail = s.sorted_keyword_column(FieldId::new(1)).expect("open ok");
    assert!(matches!(
        r_tail.single_valued_block_header(0),
        Err(DocValuesError::CorruptBlock { .. })
    ));

    // 12. ColumnKindMismatch, MultiValuedMismatch, DocIdOutOfRange, and codec mismatch.
    let s_valid = DocValuesSectionReader::open(&valid).expect("open valid");
    assert!(matches!(
        s_valid.sorted_keyword_column(FieldId::new(4)),
        Err(DocValuesError::ColumnKindMismatch { .. })
    ));
    assert!(matches!(
        s_valid.open_numeric_column(FieldId::new(1)),
        Err(DocValuesError::ColumnKindMismatch { .. })
    ));
    let r_mv = s_valid
        .sorted_keyword_column_with_codec(FieldId::new(3), Bp128Codec::scalar())
        .expect("mv");
    assert!(matches!(
        r_mv.extract_ordinals_batch_1024(0, &full, &mut pres, &mut ords),
        Err(DocValuesError::MultiValuedMismatch { .. })
    ));
    let r_s = s_valid.sorted_keyword_column(FieldId::new(1)).expect("s");
    let mut out = Vec::new();
    assert!(matches!(
        r_s.doc_ordinals(200, &mut out),
        Err(DocValuesError::DocIdOutOfRange {
            doc_id: 200,
            doc_count: 200
        })
    ));
}

#[test]
fn sorted_keyword_cached_block_and_chunk_skipping_match_a_fresh_reader() {
    const DOCS: usize = 3 * DOC_VALUES_BLOCK_DOCS + 700;
    let terms: Vec<String> = (0..DOCS)
        .map(|i| format!("term-{:03}", (i * 7 + i / 13) % 40))
        .collect();
    let values: Vec<Option<&str>> = terms.iter().map(|t| Some(t.as_str())).collect();
    let mut writer = DocValuesSectionWriter::new(DOCS as u32).expect("writer");
    writer
        .add_sorted_keyword_column(FieldId::new(1), &values)
        .expect("column");
    let (bytes, _) = writer.finish().expect("finish");
    let section = DocValuesSectionReader::open(&bytes).expect("open section");

    let full = [u64::MAX; SELECTION_MASK_WORDS];
    // Only chunks 3 and 6 (128 docs each) of every window carry selected documents.
    let mut sparse = [0_u64; SELECTION_MASK_WORDS];
    sparse[6] = 0x00FF_00FF_00FF_00FF;
    sparse[7] = 1;
    sparse[12] = u64::MAX;

    // One reader walks every window in order (the block stays open across windows); the
    // reference opens a fresh reader per window.
    let walking = section
        .sorted_keyword_column(FieldId::new(1))
        .expect("walk");
    let mut base = 0_u32;
    while (base as usize) < DOCS {
        for live in [&full, &sparse] {
            let fresh = section
                .sorted_keyword_column(FieldId::new(1))
                .expect("fresh");
            let mut p_walk = [0_u64; SELECTION_MASK_WORDS];
            let mut o_walk = [0_u32; SELECTION_MASK_DOCS as usize];
            let mut p_ref = [0_u64; SELECTION_MASK_WORDS];
            let mut o_ref = [0_u32; SELECTION_MASK_DOCS as usize];
            let n_walk = walking
                .extract_ordinals_batch_1024(base, live, &mut p_walk, &mut o_walk)
                .expect("walking extract");
            let n_ref = fresh
                .extract_ordinals_batch_1024(base, &full, &mut p_ref, &mut o_ref)
                .expect("reference extract");
            assert!(n_walk <= n_ref);
            for off in 0..SELECTION_MASK_DOCS as usize {
                let doc = base as usize + off;
                let selected = doc < DOCS && mask_contains(live, off);
                assert_eq!(mask_contains(&p_walk, off), selected, "doc {doc}");
                if selected {
                    assert_eq!(o_walk[off], o_ref[off], "doc {doc}");
                    let term = walking.dict().get_term_owned(o_walk[off]).expect("term");
                    assert_eq!(term.as_slice(), terms[doc].as_bytes(), "doc {doc}");
                } else if std::ptr::eq(live, &sparse)
                    && live[(off / 128) * 2] == 0
                    && live[(off / 128) * 2 + 1] == 0
                {
                    // Chunks without a selected document are skipped and stay zeroed.
                    assert_eq!(o_walk[off], 0, "doc {doc}");
                }
            }
        }
        base += SELECTION_MASK_DOCS;
    }
}
