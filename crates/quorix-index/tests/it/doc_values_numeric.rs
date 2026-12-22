//! Integration tests for `.qseg` Section 4 (`DOC_VALUES`) 64B columnar numeric, date, and
//! boolean Doc Values.
//!
//! Strictly 100% safe Rust (zero `unsafe`).

use quorix_common::{FieldId, SELECTION_MASK_DOCS, SELECTION_MASK_WORDS, SegmentUlid};
use quorix_index::doc_values::{
    ColumnKind, DOC_VALUES_ALIGN, DOC_VALUES_BLOCK_DOCS, DOC_VALUES_HEADER_LEN, DocValuesError,
    DocValuesSectionHeader, DocValuesSectionReader, DocValuesSectionWriter,
    FIELD_COLUMN_DIR_ENTRY_LEN, NUMERIC_BLOCK_HEADER_LEN, NumericEncoding, PresenceKind,
};
use quorix_index::postings::Bp128Codec;
use quorix_index::qseg::{FieldInfoEntry, FieldInfosProto, QsegReader, QsegWriter, SectionKind};
use quorix_storage::{MmapSlice, crc32c};
use xxhash_rust::xxh3::xxh3_64;

#[cfg(miri)]
const LARGE_DOCS: usize = 5_000;
#[cfg(not(miri))]
const LARGE_DOCS: usize = 100_000;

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

fn set_mask_bit(mask: &mut [u64; SELECTION_MASK_WORDS], offset: usize) {
    mask[offset / 64] |= 1u64 << (offset % 64);
}

#[test]
fn doc_values_single_valued_i64_sparse_const_missing_extremes() {
    let mut dense = Vec::with_capacity(LARGE_DOCS);
    let mut sparse = Vec::with_capacity(LARGE_DOCS);
    let const_col = vec![Some(-987_654_321_i64); LARGE_DOCS];
    let missing_col: Vec<Option<i64>> = vec![None; LARGE_DOCS];
    let mut extremes = Vec::with_capacity(LARGE_DOCS);

    let mut rng = 0x1234_5678_9ABC_DEF0_u64;
    for i in 0..LARGE_DOCS {
        let v = (i as i64) * 250 - 50_000;
        dense.push(v);
        if i % 20 == 0 {
            sparse.push(Some(v));
        } else {
            sparse.push(None);
        }
        let ex = match i % 5 {
            0 => i64::MIN,
            1 => i64::MAX,
            2 => 0,
            3 => i64::MIN + 1,
            _ => i64::MAX - 1,
        };
        let _ = xorshift64(&mut rng);
        extremes.push(Some(ex));
    }

    let mut writer = DocValuesSectionWriter::new(LARGE_DOCS as u32).expect("writer");
    writer
        .add_dense_i64_column(FieldId::new(1), &dense)
        .expect("dense");
    writer
        .add_i64_column(FieldId::new(2), &sparse)
        .expect("sparse");
    writer
        .add_i64_column(FieldId::new(3), &const_col)
        .expect("const");
    writer
        .add_i64_column(FieldId::new(4), &missing_col)
        .expect("missing");
    writer
        .add_i64_column(FieldId::new(5), &extremes)
        .expect("extremes");

    let (bytes, summary) = writer.finish().expect("finish");
    let const_stats = &summary.columns[2];
    assert_eq!(
        const_stats.count_for(NumericEncoding::Const),
        LARGE_DOCS.div_ceil(DOC_VALUES_BLOCK_DOCS)
    );
    let missing_stats = &summary.columns[3];
    assert_eq!(missing_stats.encoding_counts, [0; 4]);

    let section = DocValuesSectionReader::open(&bytes).expect("open");
    section.verify_all_columns().expect("checksums");

    let r_dense = section.open_numeric_column(FieldId::new(1)).expect("dense");
    let r_sparse = section
        .open_numeric_column(FieldId::new(2))
        .expect("sparse");
    let r_const = section.open_numeric_column(FieldId::new(3)).expect("const");
    let r_missing = section
        .open_numeric_column(FieldId::new(4))
        .expect("missing");
    let r_ext = section
        .open_numeric_column(FieldId::new(5))
        .expect("extremes");

    for b in 0..r_const.block_count() {
        let hdr = r_const.single_valued_block_header(b).expect("const hdr");
        assert_eq!(hdr.encoding_kind(), Ok(NumericEncoding::Const));
        assert_eq!(hdr.payload_len, 0);
        assert_eq!(hdr.presence(), Ok(PresenceKind::AllPresent));
        let mhdr = r_missing
            .single_valued_block_header(b)
            .expect("missing hdr");
        assert_eq!(mhdr.presence(), Ok(PresenceKind::AllMissing));
        assert_eq!(mhdr.payload_len, 0);
    }

    let full = [u64::MAX; SELECTION_MASK_WORDS];
    let mut pres = [0u64; SELECTION_MASK_WORDS];
    let mut vals = [0i64; SELECTION_MASK_DOCS as usize];
    for base in (0..LARGE_DOCS).step_by(SELECTION_MASK_DOCS as usize) {
        let end = (base + SELECTION_MASK_DOCS as usize).min(LARGE_DOCS);
        let cnt_d = r_dense
            .extract_batch_1024_i64(base as u32, &full, &mut pres, &mut vals)
            .expect("dense batch");
        assert_eq!(cnt_d as usize, end - base);
        for i in 0..(end - base) {
            assert!(mask_contains(&pres, i));
            assert_eq!(vals[i], dense[base + i]);
        }

        let cnt_s = r_sparse
            .extract_batch_1024_i64(base as u32, &full, &mut pres, &mut vals)
            .expect("sparse batch");
        let mut expected_present = 0u32;
        for i in 0..(end - base) {
            match sparse[base + i] {
                Some(ev) => {
                    expected_present += 1;
                    assert!(mask_contains(&pres, i));
                    assert_eq!(vals[i], ev);
                }
                None => {
                    assert!(!mask_contains(&pres, i));
                }
            }
        }
        assert_eq!(cnt_s, expected_present);

        let cnt_c = r_const
            .extract_batch_1024_i64(base as u32, &full, &mut pres, &mut vals)
            .expect("const batch");
        assert_eq!(cnt_c as usize, end - base);
        for &v in vals.iter().take(end - base) {
            assert_eq!(v, -987_654_321);
        }

        let cnt_m = r_missing
            .extract_batch_1024_i64(base as u32, &full, &mut pres, &mut vals)
            .expect("missing batch");
        assert_eq!(cnt_m, 0);
        assert_eq!(pres, [0u64; SELECTION_MASK_WORDS]);

        let cnt_e = r_ext
            .extract_batch_1024_i64(base as u32, &full, &mut pres, &mut vals)
            .expect("extremes batch");
        assert_eq!(cnt_e as usize, end - base);
        for i in 0..(end - base) {
            assert_eq!(Some(vals[i]), extremes[base + i]);
        }
    }
}

#[test]
fn doc_values_timestamp_millis_gcd_for_bp_compression_ratio() {
    // Realistic millisecond-granularity `@timestamp` stream (1s cadence + small jitter in 10ms ticks).
    let mut rng = 0xCAFE_BABE_DEAD_BEEF_u64;
    let base_ms = 1_765_000_000_000_i64;
    let mut timestamps = Vec::with_capacity(LARGE_DOCS);
    for i in 0..LARGE_DOCS {
        let jitter = (xorshift64(&mut rng) % 100) as i64 * 100;
        timestamps.push(base_ms + (i as i64) * 1_000 + jitter);
    }

    let mut writer = DocValuesSectionWriter::new(LARGE_DOCS as u32).expect("writer");
    writer
        .add_dense_date_millis_column(FieldId::new(10), &timestamps)
        .expect("date");
    let (bytes, summary) = writer.finish().expect("finish");
    let stats = &summary.columns[0];
    let ratio = stats.compression_ratio();
    assert_eq!(
        stats.count_for(NumericEncoding::GcdForBp),
        LARGE_DOCS.div_ceil(DOC_VALUES_BLOCK_DOCS)
    );
    assert!(
        ratio >= 3.0,
        "expected >= 3.0x compression ratio on millisecond timestamps, got {ratio:.2}x (raw={}B, encoded={}B)",
        stats.raw_bytes,
        stats.data_len
    );
    eprintln!(
        "timestamp DateMillis ({LARGE_DOCS} docs): raw={}B, encoded={}B, ratio={ratio:.2}x",
        stats.raw_bytes, stats.data_len
    );

    let section = DocValuesSectionReader::open(&bytes).expect("open");
    let reader = section.open_numeric_column(FieldId::new(10)).expect("col");
    assert_eq!(reader.column_kind(), ColumnKind::DateMillis);

    let full = [u64::MAX; SELECTION_MASK_WORDS];
    let mut pres = [0u64; SELECTION_MASK_WORDS];
    let mut vals = [0i64; SELECTION_MASK_DOCS as usize];
    for base in (0..LARGE_DOCS).step_by(SELECTION_MASK_DOCS as usize) {
        let end = (base + SELECTION_MASK_DOCS as usize).min(LARGE_DOCS);
        let cnt = reader
            .extract_batch_1024_i64(base as u32, &full, &mut pres, &mut vals)
            .expect("extract");
        assert_eq!(cnt as usize, end - base);
        assert_eq!(&vals[..end - base], &timestamps[base..end]);
    }
}

#[test]
fn doc_values_multi_valued_round_trip_and_sub_block_crossing() {
    let mut multi_i64: Vec<Vec<i64>> = Vec::with_capacity(LARGE_DOCS);
    let mut rng = 0x0F0F_F0F0_1357_2468_u64;
    for i in 0..LARGE_DOCS {
        let len = match i % 7 {
            0 => 0,
            1 | 2 => 1,
            3 | 4 => 3,
            5 => 5,
            _ => 2,
        };
        let mut row = Vec::with_capacity(len);
        for k in 0..len {
            let v = ((i as i64) * 17 + (k as i64) * 3 - 500) * 10;
            let _ = xorshift64(&mut rng);
            row.push(v);
        }
        multi_i64.push(row);
    }
    // Force a single document in block 0 to cross the 4096-value sub-block boundary.
    let mut boundary_docs: Vec<Vec<i64>> = (0..4096).map(|_| Vec::new()).collect();
    boundary_docs[0] = (0..4090).map(|x| x * 10).collect();
    boundary_docs[1] = (0..25).map(|x| 50_000 + x * 10).collect();
    boundary_docs[2] = vec![99_990];

    let mut w_large = DocValuesSectionWriter::new(LARGE_DOCS as u32).expect("writer");
    w_large
        .add_multi_i64_column(FieldId::new(1), &multi_i64)
        .expect("multi_i64");
    let (bytes_large, _) = w_large.finish().expect("finish large");
    let s_large = DocValuesSectionReader::open(&bytes_large).expect("open large");
    let r_large = s_large.open_numeric_column(FieldId::new(1)).expect("col");
    assert!(r_large.is_multi_valued());

    for (doc_id, expected) in multi_i64.iter().enumerate() {
        #[cfg(miri)]
        let check = doc_id < 16 || doc_id % 509 == 0 || doc_id + 8 >= LARGE_DOCS;
        #[cfg(not(miri))]
        let check = doc_id < 512 || doc_id % 137 == 0 || doc_id + 64 >= LARGE_DOCS;
        if check {
            let got: Vec<i64> = r_large
                .iter_doc_values_i64(doc_id as u32)
                .expect("iter")
                .collect();
            assert_eq!(&got, expected, "doc_id={doc_id}");
        }
    }

    let full = [u64::MAX; SELECTION_MASK_WORDS];
    let mut visited = 0usize;
    r_large
        .for_each_batch_1024_i64(1024, &full, |doc_id, vals| {
            assert_eq!(vals, multi_i64[doc_id as usize].as_slice());
            visited += 1;
        })
        .expect("for_each");
    let expected_visited = multi_i64[1024..2048.min(LARGE_DOCS)]
        .iter()
        .filter(|v| !v.is_empty())
        .count();
    assert_eq!(visited, expected_visited);

    // Sub-block crossing verification.
    let mut w_cross = DocValuesSectionWriter::new(4096).expect("cross writer");
    w_cross
        .add_multi_i64_column(FieldId::new(2), &boundary_docs)
        .expect("cross col");
    let (bytes_cross, _) = w_cross.finish().expect("finish cross");
    let s_cross = DocValuesSectionReader::open(&bytes_cross).expect("open cross");
    let r_cross = s_cross.open_numeric_column(FieldId::new(2)).expect("cross");
    assert_eq!(
        r_cross
            .iter_doc_values_i64(0)
            .expect("d0")
            .collect::<Vec<_>>(),
        boundary_docs[0]
    );
    assert_eq!(
        r_cross
            .iter_doc_values_i64(1)
            .expect("d1")
            .collect::<Vec<_>>(),
        boundary_docs[1]
    );
    assert_eq!(
        r_cross
            .iter_doc_values_i64(2)
            .expect("d2")
            .collect::<Vec<_>>(),
        boundary_docs[2]
    );
    assert!(r_cross.iter_doc_values_i64(3).expect("d3").next().is_none());

    let mut out_mask = [0u64; SELECTION_MASK_WORDS];
    let hits = r_cross
        .eval_range_1024_i64(
            0,
            &full,
            Some(50_000),
            Some(50_000),
            true,
            true,
            &mut out_mask,
        )
        .expect("eval cross");
    assert_eq!(hits, 1);
    assert!(mask_contains(&out_mask, 1));
}

#[test]
fn doc_values_low_cardinality_table_dict_i64_u64_f64() {
    let i64_palette: Vec<i64> = (0..64)
        .map(|i| (i as i64 - 32).wrapping_mul(1_000_000_000_039) + (i as i64 & 1))
        .collect();
    let u64_palette: Vec<u64> = (0..32)
        .map(|i| u64::MAX - (i as u64).wrapping_mul(999_999_999_989) - (i as u64 & 1))
        .collect();
    let f64_palette: Vec<f64> = (0..19)
        .map(|i| {
            if i == 0 {
                -0.0
            } else if i == 1 {
                0.0
            } else {
                (i as f64) * std::f64::consts::PI - 25.0
            }
        })
        .collect();

    let n = DOC_VALUES_BLOCK_DOCS * 2 + 37;
    let i64_vals: Vec<i64> = (0..n).map(|i| i64_palette[i % i64_palette.len()]).collect();
    let u64_vals: Vec<u64> = (0..n).map(|i| u64_palette[i % u64_palette.len()]).collect();
    let f64_vals: Vec<f64> = (0..n).map(|i| f64_palette[i % f64_palette.len()]).collect();

    let mut writer = DocValuesSectionWriter::new(n as u32).expect("writer");
    writer
        .add_dense_i64_column(FieldId::new(1), &i64_vals)
        .expect("i64");
    writer
        .add_dense_u64_column(FieldId::new(2), &u64_vals)
        .expect("u64");
    writer
        .add_dense_f64_column(FieldId::new(3), &f64_vals)
        .expect("f64");
    let (bytes, summary) = writer.finish().expect("finish");

    for col in &summary.columns {
        assert!(
            col.count_for(NumericEncoding::TableDict) >= 2,
            "full 4096-doc blocks for field {} should select TABLE_DICT (got {})",
            col.field_id,
            col.count_for(NumericEncoding::TableDict)
        );
    }

    let section = DocValuesSectionReader::open(&bytes).expect("open");
    let ri = section.open_numeric_column(FieldId::new(1)).expect("ri");
    let ru = section.open_numeric_column(FieldId::new(2)).expect("ru");
    let rf = section.open_numeric_column(FieldId::new(3)).expect("rf");
    for col in [&ri, &ru, &rf] {
        assert_eq!(
            col.single_valued_block_header(0)
                .expect("b0")
                .encoding_kind(),
            Ok(NumericEncoding::TableDict)
        );
        assert_eq!(
            col.single_valued_block_header(1)
                .expect("b1")
                .encoding_kind(),
            Ok(NumericEncoding::TableDict)
        );
    }

    let full = [u64::MAX; SELECTION_MASK_WORDS];
    let mut pres = [0u64; SELECTION_MASK_WORDS];
    let mut bi = [0i64; SELECTION_MASK_DOCS as usize];
    let mut bu = [0u64; SELECTION_MASK_DOCS as usize];
    let mut bf = [0.0_f64; SELECTION_MASK_DOCS as usize];
    for base in (0..n).step_by(SELECTION_MASK_DOCS as usize) {
        let len = (n - base).min(SELECTION_MASK_DOCS as usize);
        ri.extract_batch_1024_i64(base as u32, &full, &mut pres, &mut bi)
            .expect("bi");
        ru.extract_batch_1024_u64(base as u32, &full, &mut pres, &mut bu)
            .expect("bu");
        rf.extract_batch_1024_f64(base as u32, &full, &mut pres, &mut bf)
            .expect("bf");
        assert_eq!(&bi[..len], &i64_vals[base..base + len]);
        assert_eq!(&bu[..len], &u64_vals[base..base + len]);
        for i in 0..len {
            assert_eq!(bf[i].to_bits(), f64_vals[base + i].to_bits());
        }
    }
}

#[test]
fn doc_values_high_entropy_f64_raw_64b_and_special_bits() {
    let mut rng = 0xDEAD_BEEF_1122_3344_u64;
    let mut vals = Vec::with_capacity(LARGE_DOCS);
    let specials = [
        -0.0_f64,
        0.0_f64,
        f64::MIN_POSITIVE / 2.0,
        -(f64::MIN_POSITIVE / 2.0),
        f64::MIN,
        f64::MAX,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::from_bits(0x7FF8_0000_0000_0042),
    ];
    for i in 0..LARGE_DOCS {
        if i < specials.len() {
            vals.push(specials[i]);
        } else {
            let bits = xorshift64(&mut rng);
            let f = f64::from_bits(bits);
            vals.push(f);
        }
    }

    let mut u64_vals = Vec::with_capacity(LARGE_DOCS);
    for i in 0..LARGE_DOCS {
        let v = match i {
            0 => 0,
            1 => u64::MAX,
            2 => u64::MAX - 1,
            _ => xorshift64(&mut rng),
        };
        u64_vals.push(v);
    }

    let mut writer = DocValuesSectionWriter::new(LARGE_DOCS as u32).expect("writer");
    writer
        .add_dense_f64_column(FieldId::new(1), &vals)
        .expect("f64");
    writer
        .add_dense_u64_column(FieldId::new(2), &u64_vals)
        .expect("u64");
    let (bytes, summary) = writer.finish().expect("finish");
    assert_eq!(
        summary.columns[0].count_for(NumericEncoding::Raw64B),
        LARGE_DOCS.div_ceil(DOC_VALUES_BLOCK_DOCS)
    );
    assert_eq!(
        summary.columns[1].count_for(NumericEncoding::Raw64B),
        LARGE_DOCS.div_ceil(DOC_VALUES_BLOCK_DOCS)
    );

    let section = DocValuesSectionReader::open(&bytes).expect("open");
    let rf = section.open_numeric_column(FieldId::new(1)).expect("rf");
    let ru = section.open_numeric_column(FieldId::new(2)).expect("ru");

    for b in 0..rf.block_count() {
        assert_eq!(rf.block_payload_section_offset(b).expect("off") % 64, 0);
        assert_eq!(ru.block_payload_section_offset(b).expect("off") % 64, 0);
    }

    let full = [u64::MAX; SELECTION_MASK_WORDS];
    let mut pres = [0u64; SELECTION_MASK_WORDS];
    let mut bf = [0.0_f64; SELECTION_MASK_DOCS as usize];
    let mut bu = [0u64; SELECTION_MASK_DOCS as usize];
    for base in (0..LARGE_DOCS).step_by(SELECTION_MASK_DOCS as usize) {
        let len = (LARGE_DOCS - base).min(SELECTION_MASK_DOCS as usize);
        rf.extract_batch_1024_f64(base as u32, &full, &mut pres, &mut bf)
            .expect("bf");
        ru.extract_batch_1024_u64(base as u32, &full, &mut pres, &mut bu)
            .expect("bu");
        for i in 0..len {
            assert_eq!(
                bf[i].to_bits(),
                vals[base + i].to_bits(),
                "f64 bit mismatch at doc {}",
                base + i
            );
            assert_eq!(bu[i], u64_vals[base + i]);
        }
    }
}

#[test]
fn doc_values_boolean_round_trip_all_variants() {
    let n = DOC_VALUES_BLOCK_DOCS + 17;
    let mixed: Vec<bool> = (0..n).map(|i| (i % 3 == 0) ^ (i % 7 == 0)).collect();
    let sparse: Vec<Option<bool>> = (0..n)
        .map(|i| if i % 10 == 0 { Some(i % 20 == 0) } else { None })
        .collect();
    let all_true = vec![true; n];
    let all_false = vec![false; n];
    let multi_bool: Vec<Vec<bool>> = (0..n)
        .map(|i| match i % 4 {
            0 => vec![],
            1 => vec![true],
            2 => vec![false, true],
            _ => vec![true, false, true],
        })
        .collect();

    let mut writer = DocValuesSectionWriter::new(n as u32).expect("writer");
    writer
        .add_dense_bool_column(FieldId::new(1), &mixed)
        .expect("mixed");
    writer
        .add_bool_column(FieldId::new(2), &sparse)
        .expect("sparse");
    writer
        .add_dense_bool_column(FieldId::new(3), &all_true)
        .expect("all_true");
    writer
        .add_dense_bool_column(FieldId::new(4), &all_false)
        .expect("all_false");
    writer
        .add_multi_bool_column(FieldId::new(5), &multi_bool)
        .expect("multi_bool");

    let (bytes, _) = writer.finish().expect("finish");
    let section = DocValuesSectionReader::open(&bytes).expect("open");
    let r_mixed = section.open_numeric_column(FieldId::new(1)).expect("m");
    let r_sparse = section.open_numeric_column(FieldId::new(2)).expect("s");
    let r_true = section.open_numeric_column(FieldId::new(3)).expect("t");
    let r_false = section.open_numeric_column(FieldId::new(4)).expect("f");
    let r_multi = section.open_numeric_column(FieldId::new(5)).expect("mb");

    // Block 0 (4096 mixed bools) -> GCD_FOR_BP (1-bit packed); tail block (17 bools) -> RAW_64B (17B < 16B? wait: 16B < 17B -> still GCD_FOR_BP!).
    assert_eq!(
        r_mixed
            .single_valued_block_header(0)
            .expect("hdr0")
            .encoding_kind(),
        Ok(NumericEncoding::GcdForBp)
    );
    assert_eq!(
        r_true
            .single_valued_block_header(0)
            .expect("ht")
            .encoding_kind(),
        Ok(NumericEncoding::Const)
    );
    assert_eq!(
        r_false
            .single_valued_block_header(0)
            .expect("hf")
            .encoding_kind(),
        Ok(NumericEncoding::Const)
    );

    let full = [u64::MAX; SELECTION_MASK_WORDS];
    let mut pres = [0u64; SELECTION_MASK_WORDS];
    let mut buf = [false; SELECTION_MASK_DOCS as usize];
    for base in (0..n).step_by(SELECTION_MASK_DOCS as usize) {
        let len = (n - base).min(SELECTION_MASK_DOCS as usize);
        r_mixed
            .extract_batch_1024_bool(base as u32, &full, &mut pres, &mut buf)
            .expect("mixed");
        assert_eq!(&buf[..len], &mixed[base..base + len]);

        r_sparse
            .extract_batch_1024_bool(base as u32, &full, &mut pres, &mut buf)
            .expect("sparse");
        for i in 0..len {
            match sparse[base + i] {
                Some(b) => {
                    assert!(mask_contains(&pres, i));
                    assert_eq!(buf[i], b);
                }
                None => assert!(!mask_contains(&pres, i)),
            }
        }

        r_true
            .extract_batch_1024_bool(base as u32, &full, &mut pres, &mut buf)
            .expect("true");
        assert!(buf[..len].iter().all(|&b| b));

        r_false
            .extract_batch_1024_bool(base as u32, &full, &mut pres, &mut buf)
            .expect("false");
        assert!(buf[..len].iter().all(|&b| !b));
    }

    for (doc_id, expected) in multi_bool.iter().enumerate() {
        if !(300..4090).contains(&doc_id) {
            let got: Vec<bool> = r_multi
                .iter_doc_values_bool(doc_id as u32)
                .expect("mb iter")
                .collect();
            assert_eq!(&got, expected);
        }
    }

    // Also test a tiny 10-doc mixed boolean block selects RAW_64B (10B < 16B).
    let tiny: Vec<bool> = (0..10).map(|i| i % 2 == 0).collect();
    let mut w_tiny = DocValuesSectionWriter::new(10).expect("tiny");
    w_tiny
        .add_dense_bool_column(FieldId::new(1), &tiny)
        .expect("tiny col");
    let (b_tiny, _) = w_tiny.finish().expect("finish tiny");
    let s_tiny = DocValuesSectionReader::open(&b_tiny).expect("open tiny");
    let r_tiny = s_tiny.open_numeric_column(FieldId::new(1)).expect("rt");
    assert_eq!(
        r_tiny
            .single_valued_block_header(0)
            .expect("ht")
            .encoding_kind(),
        Ok(NumericEncoding::Raw64B)
    );
    assert_eq!(
        r_tiny.raw_bool_slice(0).expect("raw").expect("some").len(),
        10
    );
}

#[test]
fn doc_values_eval_range_1024_exhaustive_equivalence() {
    let n = DOC_VALUES_BLOCK_DOCS + 257;
    let gcd_step = 17_i64;
    let gcd_base = -500_i64;
    let const_vals = vec![Some(1_000_i64); n];
    let missing_vals: Vec<Option<i64>> = vec![None; n];
    let gcd_vals: Vec<Option<i64>> = (0..n)
        .map(|i| {
            if i % 9 == 0 {
                None
            } else {
                Some(gcd_base + ((i as i64) % 300) * gcd_step)
            }
        })
        .collect();
    let dict_palette: Vec<i64> = (0..12)
        .map(|i| (i as i64 - 6) * 100_000_000_003 + (i as i64 & 1))
        .collect();
    let dict_vals: Vec<Option<i64>> = (0..n)
        .map(|i| {
            if i % 11 == 0 {
                None
            } else {
                Some(dict_palette[i % dict_palette.len()])
            }
        })
        .collect();
    let mut rng = 0x55AA_55AA_1234_9876_u64;
    let raw_vals: Vec<Option<i64>> = (0..n)
        .map(|i| {
            if i == 0 {
                Some(i64::MIN)
            } else if i == 1 {
                Some(i64::MAX)
            } else if i % 13 == 0 {
                None
            } else {
                Some(xorshift64(&mut rng) as i64)
            }
        })
        .collect();
    let multi_vals: Vec<Vec<i64>> = (0..n)
        .map(|i| match i % 5 {
            0 => vec![],
            1 => vec![gcd_base + 2 * gcd_step],
            2 => vec![gcd_base, gcd_base + 5 * gcd_step],
            3 => vec![
                gcd_base + gcd_step,
                gcd_base + 10 * gcd_step,
                gcd_base + 11 * gcd_step,
            ],
            _ => vec![gcd_base + 3 * gcd_step],
        })
        .collect();

    let u64_vals: Vec<Option<u64>> = (0..n)
        .map(|i| {
            if i == 0 {
                Some(0)
            } else if i == 1 {
                Some(u64::MAX)
            } else if i % 7 == 0 {
                None
            } else {
                Some(1_000 + ((i as u64) % 200) * 19)
            }
        })
        .collect();
    let f64_vals: Vec<Option<f64>> = (0..n)
        .map(|i| match i {
            0 => Some(-0.0),
            1 => Some(0.0),
            2 => Some(f64::NAN),
            3 => Some(f64::NEG_INFINITY),
            4 => Some(f64::INFINITY),
            _ if i % 17 == 0 => None,
            _ => Some((i as f64 - 2000.0) * 0.375),
        })
        .collect();

    let mut writer = DocValuesSectionWriter::new(n as u32).expect("writer");
    writer
        .add_i64_column(FieldId::new(1), &const_vals)
        .expect("c");
    writer
        .add_i64_column(FieldId::new(2), &missing_vals)
        .expect("m");
    writer
        .add_i64_column(FieldId::new(3), &gcd_vals)
        .expect("g");
    writer
        .add_i64_column(FieldId::new(4), &dict_vals)
        .expect("d");
    writer
        .add_i64_column(FieldId::new(5), &raw_vals)
        .expect("r");
    writer
        .add_multi_i64_column(FieldId::new(6), &multi_vals)
        .expect("mv");
    writer
        .add_u64_column(FieldId::new(7), &u64_vals)
        .expect("u64");
    writer
        .add_f64_column(FieldId::new(8), &f64_vals)
        .expect("f64");
    let (bytes, _) = writer.finish().expect("finish");

    let section = DocValuesSectionReader::open(&bytes).expect("open");
    assert_eq!(
        section
            .open_numeric_column(FieldId::new(1))
            .unwrap()
            .single_valued_block_header(0)
            .unwrap()
            .encoding_kind(),
        Ok(NumericEncoding::Const)
    );
    assert_eq!(
        section
            .open_numeric_column(FieldId::new(3))
            .unwrap()
            .single_valued_block_header(0)
            .unwrap()
            .encoding_kind(),
        Ok(NumericEncoding::GcdForBp)
    );
    assert_eq!(
        section
            .open_numeric_column(FieldId::new(4))
            .unwrap()
            .single_valued_block_header(0)
            .unwrap()
            .encoding_kind(),
        Ok(NumericEncoding::TableDict)
    );
    assert_eq!(
        section
            .open_numeric_column(FieldId::new(5))
            .unwrap()
            .single_valued_block_header(0)
            .unwrap()
            .encoding_kind(),
        Ok(NumericEncoding::Raw64B)
    );

    let mut live_subset = [0u64; SELECTION_MASK_WORDS];
    for i in 0..SELECTION_MASK_DOCS as usize {
        if i % 3 != 1 {
            set_mask_bit(&mut live_subset, i);
        }
    }
    #[cfg(not(miri))]
    let live_masks: &[[u64; SELECTION_MASK_WORDS]] =
        &[[u64::MAX; SELECTION_MASK_WORDS], live_subset];
    #[cfg(miri)]
    let live_masks: &[[u64; SELECTION_MASK_WORDS]] = &[live_subset];

    let i64_ranges = [
        (None, None, true, true),
        (Some(i64::MIN), Some(i64::MAX), true, true),
        (Some(i64::MIN), Some(i64::MIN), true, true),
        (Some(i64::MAX), Some(i64::MAX), true, true),
        (Some(i64::MAX), None, false, true),
        (None, Some(i64::MIN), true, false),
        (
            Some(gcd_base - 1),
            Some(gcd_base + gcd_step + 1),
            true,
            true,
        ),
        (
            Some(gcd_base + 1),
            Some(gcd_base + gcd_step - 1),
            true,
            true,
        ),
        (Some(gcd_base), Some(gcd_base + gcd_step), false, false),
        (Some(gcd_base), Some(gcd_base + gcd_step), true, false),
        (Some(gcd_base), Some(gcd_base + gcd_step), false, true),
        (
            Some(gcd_base + 1),
            Some(gcd_base + 5 * gcd_step),
            true,
            true,
        ),
        (Some(1_000), Some(1_000), true, true),
        (Some(1_000), Some(1_000), false, false),
        (Some(dict_palette[3]), Some(dict_palette[8]), true, false),
        (Some(500), Some(-500), true, true),
    ];

    let cols: &[(u32, &[Option<i64>])] = &[
        (1, &const_vals),
        (2, &missing_vals),
        (3, &gcd_vals),
        (4, &dict_vals),
        (5, &raw_vals),
    ];
    #[cfg(not(miri))]
    let bases: &[u32] = &[0, 1024, 4096, 137];
    #[cfg(miri)]
    let bases: &[u32] = &[0, 4096, 137];

    for &(fid, oracle) in cols {
        let r_host = section
            .open_numeric_column_with_codec(FieldId::new(fid), Bp128Codec::new())
            .expect("host");
        #[cfg(not(miri))]
        let r_scalar = section
            .open_numeric_column_with_codec(FieldId::new(fid), Bp128Codec::scalar())
            .expect("scalar");
        for &base in bases {
            for live in live_masks {
                for (r_idx, &(lo, hi, lo_inc, hi_inc)) in i64_ranges.iter().enumerate() {
                    #[cfg(miri)]
                    if base == 137 && !matches!(r_idx, 0 | 6 | 7 | 11) {
                        continue;
                    }
                    let _ = r_idx;
                    let mut mask_host = [0u64; SELECTION_MASK_WORDS];
                    let c_host = r_host
                        .eval_range_1024_i64(base, live, lo, hi, lo_inc, hi_inc, &mut mask_host)
                        .expect("host eval");
                    #[cfg(not(miri))]
                    {
                        let mut mask_scalar = [0u64; SELECTION_MASK_WORDS];
                        let c_scalar = r_scalar
                            .eval_range_1024_i64(
                                base,
                                live,
                                lo,
                                hi,
                                lo_inc,
                                hi_inc,
                                &mut mask_scalar,
                            )
                            .expect("scalar eval");
                        assert_eq!(mask_host, mask_scalar, "SIMD vs scalar mismatch fid={fid}");
                        assert_eq!(c_host, c_scalar);
                    }

                    let mut expected = [0u64; SELECTION_MASK_WORDS];
                    let limit = (n - base as usize).min(SELECTION_MASK_DOCS as usize);
                    for i in 0..limit {
                        if !mask_contains(live, i) {
                            continue;
                        }
                        if let Some(v) = oracle[base as usize + i] {
                            let lo_ok = lo.is_none_or(|x| if lo_inc { v >= x } else { v > x });
                            let hi_ok = hi.is_none_or(|y| if hi_inc { v <= y } else { v < y });
                            if lo_ok && hi_ok {
                                set_mask_bit(&mut expected, i);
                            }
                        }
                    }
                    assert_eq!(
                        mask_host, expected,
                        "mismatch fid={fid} base={base} lo={lo:?} hi={hi:?} ({lo_inc},{hi_inc})"
                    );
                    assert_eq!(c_host, expected.iter().map(|w| w.count_ones()).sum::<u32>());
                }
            }
        }
    }

    // Multi-valued equivalence.
    let r_mv = section.open_numeric_column(FieldId::new(6)).expect("mv");
    #[cfg(not(miri))]
    let mv_bases: &[u32] = bases;
    #[cfg(miri)]
    let mv_bases: &[u32] = &[0, 137];
    for &base in mv_bases {
        for live in live_masks {
            for (r_idx, &(lo, hi, lo_inc, hi_inc)) in i64_ranges.iter().enumerate() {
                #[cfg(miri)]
                if !matches!(r_idx, 0 | 6 | 7 | 8 | 11 | 15) {
                    continue;
                }
                let _ = r_idx;
                let mut out = [0u64; SELECTION_MASK_WORDS];
                let cnt = r_mv
                    .eval_range_1024_i64(base, live, lo, hi, lo_inc, hi_inc, &mut out)
                    .expect("mv eval");
                let mut expected = [0u64; SELECTION_MASK_WORDS];
                let limit = (n - base as usize).min(SELECTION_MASK_DOCS as usize);
                for i in 0..limit {
                    if !mask_contains(live, i) {
                        continue;
                    }
                    if multi_vals[base as usize + i].iter().any(|&v| {
                        lo.is_none_or(|x| if lo_inc { v >= x } else { v > x })
                            && hi.is_none_or(|y| if hi_inc { v <= y } else { v < y })
                    }) {
                        set_mask_bit(&mut expected, i);
                    }
                }
                assert_eq!(out, expected, "mv mismatch base={base}");
                assert_eq!(cnt, expected.iter().map(|w| w.count_ones()).sum::<u32>());
            }
        }
    }

    // u64 equivalence.
    let r_u64 = section.open_numeric_column(FieldId::new(7)).expect("u64");
    let u64_ranges = [
        (None, None, true, true),
        (Some(0), Some(u64::MAX), true, true),
        (Some(1_001), Some(1_018), true, true),
        (Some(1_000), Some(1_019), false, false),
        (Some(u64::MAX), None, true, true),
        (Some(u64::MAX), None, false, true),
    ];
    for &(lo, hi, lo_inc, hi_inc) in &u64_ranges {
        let mut out = [0u64; SELECTION_MASK_WORDS];
        let cnt = r_u64
            .eval_range_1024_u64(0, &live_masks[0], lo, hi, lo_inc, hi_inc, &mut out)
            .expect("u64 eval");
        let mut expected = [0u64; SELECTION_MASK_WORDS];
        for (i, opt) in u64_vals
            .iter()
            .enumerate()
            .take(SELECTION_MASK_DOCS as usize)
        {
            if !mask_contains(&live_masks[0], i) {
                continue;
            }
            if let Some(v) = *opt {
                let lo_ok = lo.is_none_or(|x| if lo_inc { v >= x } else { v > x });
                let hi_ok = hi.is_none_or(|y| if hi_inc { v <= y } else { v < y });
                if lo_ok && hi_ok {
                    set_mask_bit(&mut expected, i);
                }
            }
        }
        assert_eq!(out, expected);
        assert_eq!(cnt, expected.iter().map(|w| w.count_ones()).sum::<u32>());
    }

    // f64 equivalence (including -0.0 == +0.0 and NaN).
    let r_f64 = section.open_numeric_column(FieldId::new(8)).expect("f64");
    let f64_ranges = [
        (None, None, true, true),
        (Some(0.0), Some(0.0), true, true),
        (Some(0.0), Some(100.0), false, true),
        (Some(-500.0), Some(500.0), true, false),
        (Some(f64::NEG_INFINITY), Some(f64::INFINITY), true, true),
    ];
    for &(lo, hi, lo_inc, hi_inc) in &f64_ranges {
        let mut out = [0u64; SELECTION_MASK_WORDS];
        let cnt = r_f64
            .eval_range_1024_f64(0, &live_masks[0], lo, hi, lo_inc, hi_inc, &mut out)
            .expect("f64 eval");
        let mut expected = [0u64; SELECTION_MASK_WORDS];
        for (i, opt) in f64_vals
            .iter()
            .enumerate()
            .take(SELECTION_MASK_DOCS as usize)
        {
            if !mask_contains(&live_masks[0], i) {
                continue;
            }
            if let Some(v) = *opt {
                let lo_ok = lo.is_none_or(|x| if lo_inc { v >= x } else { v > x });
                let hi_ok = hi.is_none_or(|y| if hi_inc { v <= y } else { v < y });
                if lo_ok && hi_ok {
                    set_mask_bit(&mut expected, i);
                }
            }
        }
        assert_eq!(out, expected);
        assert_eq!(cnt, expected.iter().map(|w| w.count_ones()).sum::<u32>());
    }
}

#[test]
fn doc_values_qseg_bundle_round_trip_and_64b_alignment() {
    let n = DOC_VALUES_BLOCK_DOCS + 129;
    let sparse_ts: Vec<Option<i64>> = (0..n)
        .map(|i| {
            if i % 4 == 0 {
                None
            } else {
                Some(1_700_000_000_000 + (i as i64) * 500)
            }
        })
        .collect();
    let mut rng = 0xABC1_2345_6789_DEF0_u64;
    let raw_scores: Vec<Option<f64>> = (0..n)
        .map(|i| {
            if i % 5 == 0 {
                None
            } else {
                Some(f64::from_bits(xorshift64(&mut rng) | 0x3FF0_0000_0000_0000))
            }
        })
        .collect();
    let multi_ids: Vec<Vec<u64>> = (0..n)
        .map(|i| {
            if i % 3 == 0 {
                vec![]
            } else {
                vec![i as u64, (i as u64) + 100]
            }
        })
        .collect();

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "@timestamp".to_owned(),
                field_type: "date".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: true,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 2,
                name: "score".to_owned(),
                field_type: "double".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: true,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 3,
                name: "labels".to_owned(),
                field_type: "unsigned_long".to_owned(),
                multi_valued: true,
                indexed: true,
                doc_values: true,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 10,
                name: "keyword_reserved".to_owned(),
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
            },
        ],
    };

    let mut dv_writer = DocValuesSectionWriter::new(n as u32).expect("dv");
    dv_writer
        .add_date_millis_column(FieldId::new(1), &sparse_ts)
        .expect("ts");
    dv_writer
        .add_f64_column(FieldId::new(2), &raw_scores)
        .expect("score");
    dv_writer
        .add_multi_u64_column(FieldId::new(3), &multi_ids)
        .expect("labels");
    // Reserve SortedKeyword coexistence inside the same QDV1 Section 4 container.
    dv_writer
        .add_raw_column(
            FieldId::new(10),
            ColumnKind::SortedKeyword,
            false,
            1,
            b"PLACEHOLDER_VALUE".to_vec(),
        )
        .expect("sorted kw");
    dv_writer
        .validate_against_field_infos(&field_infos)
        .expect("field infos parity");

    let ulid = SegmentUlid::from_bytes([0x33; 16]);
    let mut qseg_writer = QsegWriter::new(ulid, n as u32).expect("qseg");
    qseg_writer
        .add_field_infos(&field_infos)
        .expect("add field infos");
    dv_writer
        .write_to_qseg(&mut qseg_writer)
        .expect("write doc values");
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
    let section = DocValuesSectionReader::open(&dv_decoded).expect("open section 4");
    section.verify_all_columns().expect("verify all cols");
    assert_eq!(
        section.raw_column_bytes(FieldId::new(10)).expect("kw"),
        b"PLACEHOLDER_VALUE"
    );
    assert!(matches!(
        section.open_numeric_column(FieldId::new(10)),
        Err(DocValuesError::ColumnKindMismatch {
            found: ColumnKind::SortedKeyword,
            ..
        })
    ));

    for fid in [1u32, 2, 3] {
        let col = section
            .open_numeric_column(FieldId::new(fid))
            .expect("open col");
        assert_eq!(col.data_offset() % DOC_VALUES_ALIGN as u64, 0);
        for b in 0..col.block_count() {
            assert_eq!(col.block_section_offset(b).expect("block off") % 64, 0);
            if let Some(bmp_off) = col
                .block_presence_bitmap_section_offset(b)
                .expect("bmp off")
            {
                assert_eq!(bmp_off % 64, 0);
            }
            if !col.is_multi_valued() {
                assert_eq!(
                    col.block_payload_section_offset(b).expect("pay off") % 64,
                    0
                );
            }
        }
    }
}

#[test]
fn doc_values_corruption_detection() {
    let vals: Vec<Option<i64>> = (0..128)
        .map(|i| if i % 4 == 0 { None } else { Some(i * 10) })
        .collect();
    let f64_vals: Vec<f64> = (0..128).map(|i| i as f64 * 1.25).collect();
    let bool_vals: Vec<bool> = (0..10).map(|i| i % 2 == 0).collect();
    let dict_vals: Vec<i64> = (0..128).map(|i| (i % 4) * 1_000_000_000).collect();

    let mut w = DocValuesSectionWriter::new(128).expect("w");
    w.add_i64_column(FieldId::new(1), &vals).expect("i64");
    w.add_dense_f64_column(FieldId::new(2), &f64_vals)
        .expect("f64");
    w.add_dense_i64_column(FieldId::new(3), &dict_vals)
        .expect("dict");
    let (valid, _) = w.finish().expect("finish");

    // 1. Bad magic.
    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    assert!(matches!(
        DocValuesSectionReader::open(&bad_magic),
        Err(DocValuesError::BadMagic { .. })
    ));

    // 2. Bad format version.
    let mut bad_ver = valid.clone();
    bad_ver[4..6].copy_from_slice(&99u16.to_le_bytes());
    assert!(matches!(
        DocValuesSectionReader::open(&bad_ver),
        Err(DocValuesError::UnsupportedFormatVersion { version: 99 })
    ));

    // 3. Bad header CRC32C.
    let mut bad_crc = valid.clone();
    bad_crc[8] ^= 0x01;
    assert!(matches!(
        DocValuesSectionReader::open(&bad_crc),
        Err(DocValuesError::HeaderCrcMismatch { .. })
    ));

    // 4. Non-zero header reserved0 with valid CRC.
    let mut bad_res = valid.clone();
    bad_res[6] = 1;
    let new_crc = crc32c(&bad_res[..24]);
    bad_res[24..28].copy_from_slice(&new_crc.to_le_bytes());
    assert!(matches!(
        DocValuesSectionReader::open(&bad_res),
        Err(DocValuesError::NonZeroReserved {
            field: "reserved0",
            ..
        })
    ));

    // 5. Truncated header / directory / block.
    assert!(matches!(
        DocValuesSectionReader::open(&valid[..16]),
        Err(DocValuesError::SectionTooShort { .. })
    ));
    assert!(matches!(
        DocValuesSectionReader::open(&valid[..DOC_VALUES_HEADER_LEN + 8]),
        Err(DocValuesError::SectionTooShort { .. })
    ));

    // 6. Unsorted / duplicate field_id in directory.
    let mut dup_fid = valid.clone();
    let e2_start = DOC_VALUES_HEADER_LEN + FIELD_COLUMN_DIR_ENTRY_LEN;
    dup_fid[e2_start..e2_start + 4].copy_from_slice(&1u32.to_le_bytes());
    assert!(matches!(
        DocValuesSectionReader::open(&dup_fid),
        Err(DocValuesError::InvalidDirectory { .. })
    ));

    // 7. Unaligned data_offset.
    let mut unaligned = valid.clone();
    let off_pos = DOC_VALUES_HEADER_LEN + 16;
    let orig_off = u64::from_le_bytes(unaligned[off_pos..off_pos + 8].try_into().unwrap());
    unaligned[off_pos..off_pos + 8].copy_from_slice(&(orig_off + 8).to_le_bytes());
    assert!(matches!(
        DocValuesSectionReader::open(&unaligned),
        Err(DocValuesError::InvalidDirectory { .. })
    ));

    // 8. Bad column_xxh3_64.
    let mut bad_hash = valid.clone();
    bad_hash[orig_off as usize] ^= 0xFF;
    let s = DocValuesSectionReader::open(&bad_hash).expect("dir ok");
    assert!(matches!(
        s.open_numeric_column(FieldId::new(1)),
        Err(DocValuesError::ColumnChecksumMismatch { field_id: 1, .. })
    ));

    // 9. Invalid encoding tag with recomputed column hash.
    let mut bad_enc = valid.clone();
    let block_off = orig_off as usize + 64; // skip padded [u64; 2] table
    bad_enc[block_off] = 99;
    patch_col_hash(&mut bad_enc, 0);
    let s = DocValuesSectionReader::open(&bad_enc).expect("open");
    let r = s.open_numeric_column(FieldId::new(1)).expect("open col");
    assert!(matches!(
        r.single_valued_block_header(0),
        Err(DocValuesError::InvalidEncodingTag { raw: 99 })
    ));

    // 10. Invalid presence kind with recomputed hash.
    let mut bad_pres = valid.clone();
    bad_pres[block_off + 3] = 7;
    patch_col_hash(&mut bad_pres, 0);
    let s = DocValuesSectionReader::open(&bad_pres).expect("open");
    let r = s.open_numeric_column(FieldId::new(1)).expect("open col");
    assert!(matches!(
        r.single_valued_block_header(0),
        Err(DocValuesError::InvalidPresenceKind { raw: 7 })
    ));

    // 11. Invalid Boolean byte (> 1) in RAW_64B.
    let mut wb = DocValuesSectionWriter::new(10).expect("wb");
    wb.add_dense_bool_column(FieldId::new(1), &bool_vals)
        .expect("b");
    let (mut b_bytes, _) = wb.finish().expect("finish");
    let b_col_off = u64::from_le_bytes(
        b_bytes[DOC_VALUES_HEADER_LEN + 16..DOC_VALUES_HEADER_LEN + 24]
            .try_into()
            .unwrap(),
    ) as usize;
    b_bytes[b_col_off + 64 + NUMERIC_BLOCK_HEADER_LEN] = 2;
    patch_col_hash(&mut b_bytes, 0);
    let sb = DocValuesSectionReader::open(&b_bytes).expect("open b");
    let rb = sb.open_numeric_column(FieldId::new(1)).expect("rb");
    assert!(matches!(
        rb.iter_doc_values_bool(0),
        Err(DocValuesError::InvalidBooleanValue { byte: 2, .. })
    ));

    // 12. GCD_FOR_BP tag injected into NumericF64 block header.
    let mut bad_f64 = valid.clone();
    let e1 = DOC_VALUES_HEADER_LEN + FIELD_COLUMN_DIR_ENTRY_LEN;
    let f64_col_off = u64::from_le_bytes(bad_f64[e1 + 16..e1 + 24].try_into().unwrap()) as usize;
    let f64_blk_off = f64_col_off + 64;
    bad_f64[f64_blk_off] = NumericEncoding::GcdForBp.as_u8();
    bad_f64[f64_blk_off + 16..f64_blk_off + 24].copy_from_slice(&1u64.to_le_bytes());
    patch_col_hash(&mut bad_f64, 1);
    let sf = DocValuesSectionReader::open(&bad_f64).expect("open sf");
    let rf = sf.open_numeric_column(FieldId::new(2)).expect("rf");
    assert!(matches!(
        rf.single_valued_block_header(0),
        Err(DocValuesError::CorruptBlock { .. })
    ));

    // 13. TABLE_DICT out-of-bounds ordinal (3 coprime huge values -> TABLE_DICT with dict_len = 3).
    let palette3 = [0_i64, 1_000_000_000_003_i64, 2_000_000_000_007_i64];
    let dict3: Vec<i64> = (0..128).map(|i| palette3[i % 3]).collect();
    let mut wd3 = DocValuesSectionWriter::new(128).expect("wd3");
    wd3.add_dense_i64_column(FieldId::new(1), &dict3)
        .expect("d3");
    let (mut d3_bytes, _) = wd3.finish().expect("finish d3");
    let d3_col_off = u64::from_le_bytes(
        d3_bytes[DOC_VALUES_HEADER_LEN + 16..DOC_VALUES_HEADER_LEN + 24]
            .try_into()
            .unwrap(),
    ) as usize;
    let d3_blk_off = d3_col_off + 64;
    // Set ordinal stream bytes to 0xFF so every unpacked 2-bit ordinal is 3 (>= dict_len 3).
    let d3_pay_off = d3_blk_off + NUMERIC_BLOCK_HEADER_LEN + 64;
    let d3_bw = d3_bytes[d3_blk_off + 32] as usize;
    for byte in &mut d3_bytes[d3_pay_off..d3_pay_off + d3_bw * 16] {
        *byte = 0xFF;
    }
    patch_col_hash(&mut d3_bytes, 0);
    let sd3 = DocValuesSectionReader::open(&d3_bytes).expect("open sd3");
    let rd3 = sd3.open_numeric_column(FieldId::new(1)).expect("rd3");
    assert!(matches!(
        rd3.iter_doc_values_i64(0),
        Err(DocValuesError::DictOrdinalOutOfBounds {
            ordinal: 3,
            dict_len: 3,
            ..
        })
    ));

    // 14. Truncated block payload.
    let mut trunc = valid.clone();
    let e0_len_pos = DOC_VALUES_HEADER_LEN + 24;
    let orig_len = u64::from_le_bytes(trunc[e0_len_pos..e0_len_pos + 8].try_into().unwrap());
    trunc[e0_len_pos..e0_len_pos + 8].copy_from_slice(&(orig_len - 16).to_le_bytes());
    patch_col_hash(&mut trunc, 0);
    let st = DocValuesSectionReader::open(&trunc).expect("open st");
    assert!(matches!(
        st.open_numeric_column(FieldId::new(1)),
        Err(DocValuesError::CorruptBlock { .. })
    ));

    // 15. Dirty tail bit in 512B presence bitmap (doc_count = 128 => bit 128 in word 2 must be 0).
    let mut dirty_bmp = valid.clone();
    let bmp_off = orig_off as usize + 64 + NUMERIC_BLOCK_HEADER_LEN;
    dirty_bmp[bmp_off + 16] |= 1;
    patch_col_hash(&mut dirty_bmp, 0);
    let sd = DocValuesSectionReader::open(&dirty_bmp).expect("open sd");
    let rd = sd.open_numeric_column(FieldId::new(1)).expect("rd");
    assert!(matches!(
        rd.single_valued_block_header(0),
        Err(DocValuesError::CorruptBlock { .. })
    ));

    // 16. Valid header smoke check.
    let hdr = DocValuesSectionHeader::decode_slice(&valid).expect("hdr");
    assert_eq!(hdr.doc_count, 128);
}

fn patch_col_hash(section: &mut [u8], entry_idx: usize) {
    let e = DOC_VALUES_HEADER_LEN + entry_idx * FIELD_COLUMN_DIR_ENTRY_LEN;
    let off = u64::from_le_bytes(section[e + 16..e + 24].try_into().unwrap()) as usize;
    let len = u64::from_le_bytes(section[e + 24..e + 32].try_into().unwrap()) as usize;
    let hash = xxh3_64(&section[off..off + len]);
    section[e + 32..e + 40].copy_from_slice(&hash.to_le_bytes());
}

#[test]
fn numeric_cached_block_and_chunk_skipping_match_a_fresh_reader() {
    const DOCS: usize = 3 * DOC_VALUES_BLOCK_DOCS + 700;
    // Irregular values so blocks use BP128 rather than CONST/TABLE_DICT.
    let values: Vec<i64> = (0..DOCS)
        .map(|i| ((i as i64) * 7919) % 100_003 - 50_000)
        .collect();
    let mut writer = DocValuesSectionWriter::new(DOCS as u32).expect("writer");
    writer
        .add_dense_i64_column(FieldId::new(1), &values)
        .expect("column");
    let (bytes, _) = writer.finish().expect("finish");
    let section = DocValuesSectionReader::open(&bytes).expect("open");

    let full = [u64::MAX; SELECTION_MASK_WORDS];
    // Only chunks 1 and 5 (128 docs each) of every window carry selected documents.
    let mut sparse = [0_u64; SELECTION_MASK_WORDS];
    sparse[2] = u64::MAX;
    sparse[3] = 0xF0F0;
    sparse[10] = 1 << 7;

    // One reader walks every window in order (the block stays open across windows); the
    // reference opens a fresh reader per window.
    let walking = section.open_numeric_column(FieldId::new(1)).expect("walk");
    for base in (0..DOCS).step_by(SELECTION_MASK_DOCS as usize) {
        for live in [&full, &sparse] {
            let fresh = section.open_numeric_column(FieldId::new(1)).expect("fresh");
            let mut p_walk = [0_u64; SELECTION_MASK_WORDS];
            let mut v_walk = [0_i64; SELECTION_MASK_DOCS as usize];
            let mut p_ref = [0_u64; SELECTION_MASK_WORDS];
            let mut v_ref = [0_i64; SELECTION_MASK_DOCS as usize];
            walking
                .extract_batch_1024_i64(base as u32, live, &mut p_walk, &mut v_walk)
                .expect("walking extract");
            fresh
                .extract_batch_1024_i64(base as u32, &full, &mut p_ref, &mut v_ref)
                .expect("reference extract");
            for off in 0..SELECTION_MASK_DOCS as usize {
                let doc = base + off;
                let selected = doc < DOCS && mask_contains(live, off);
                assert_eq!(mask_contains(&p_walk, off), selected, "doc {doc}");
                if selected {
                    assert_eq!(v_walk[off], values[doc], "doc {doc}");
                    assert_eq!(v_walk[off], v_ref[off], "doc {doc}");
                }
            }
        }
    }
}
