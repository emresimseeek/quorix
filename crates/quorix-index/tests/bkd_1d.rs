//! Integration tests for 1D order-preserving BKD-Tree.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

use std::ops::Bound;

use quorix_common::{
    BitsetView, FieldId, FixedBitset, QuorixRng, SELECTION_MASK_DOCS, SELECTION_MASK_WORDS,
    SegmentUlid, SimRng,
};
use quorix_index::{
    BKD_FIELD_DIR_ENTRY_LEN, BKD_INNER_HEADER_LEN, BKD_INNER_NODE_LEN, BKD_LEAF_ALIGN,
    BKD_LEAF_HEADER_LEN, BKD_SECTION_HEADER_LEN, BkdError, BkdFieldBuilder, BkdKeyKind,
    BkdPointBuffer, BkdRangeQuery, BkdSectionReader, BkdSectionWriter, DEFAULT_MAX_POINTS_IN_LEAF,
    FieldInfoEntry, FieldInfosProto, QsegReader, QsegWriter, SectionKind, encode_date_millis_key,
    encode_f64_key, encode_i64_key, encode_u64_key,
};
use quorix_storage::MmapSlice;

#[cfg(not(miri))]
const SCALE_POINT_COUNT: usize = 120_000;
#[cfg(miri)]
const SCALE_POINT_COUNT: usize = 2_048;

#[cfg(not(miri))]
const RANDOM_POINT_COUNT: usize = 5_000;
#[cfg(miri)]
const RANDOM_POINT_COUNT: usize = 300;

fn brute_force_bitset(
    points: &[([u8; 8], u32)],
    doc_len: u32,
    query: &BkdRangeQuery,
) -> FixedBitset {
    let mut expected = FixedBitset::new_empty(doc_len);
    for &(key, doc_id) in points {
        if query.matches_key(key) {
            expected.set(doc_id);
        }
    }
    expected
}

fn brute_force_count(points: &[([u8; 8], u32)], query: &BkdRangeQuery) -> u64 {
    points
        .iter()
        .filter(|&&(key, _)| query.matches_key(key))
        .count() as u64
}

fn assert_query_matches_brute_force(
    reader: &quorix_index::BkdFieldReader<'_>,
    points: &[([u8; 8], u32)],
    doc_len: u32,
    query: &BkdRangeQuery,
    expect_pure_inside: bool,
) {
    let expected_bs = brute_force_bitset(points, doc_len, query);
    let expected_count = brute_force_count(points, query);

    let mut actual_bs = FixedBitset::new_empty(doc_len);
    let stats = reader
        .intersect_range_bitset(query, &mut actual_bs)
        .expect("intersect_range_bitset");
    assert_eq!(
        actual_bs, expected_bs,
        "bitset mismatch for query {query:?}"
    );
    assert_eq!(
        stats.docs_matched,
        u64::from(expected_bs.count_ones()),
        "docs_matched mismatch for query {query:?}"
    );
    assert!(
        stats.leaves_crossed <= 2,
        "1D range query crossed {} leaves (> 2): {stats:?}",
        stats.leaves_crossed
    );
    assert_eq!(
        stats.leaves_visited,
        stats.leaves_inside + stats.leaves_crossed
    );
    if expect_pure_inside {
        assert_eq!(stats.leaves_crossed, 0);
        assert_eq!(stats.points_compared, 0);
    }
    if stats.leaves_crossed == 0 {
        assert_eq!(stats.points_compared, 0);
    }

    let (count, count_stats) = reader
        .count_range_with_stats(query)
        .expect("count_range_with_stats");
    assert_eq!(count, expected_count, "count mismatch for query {query:?}");
    assert!(count_stats.leaves_crossed <= 2);
    assert_eq!(count_stats.docs_matched, expected_count);
    if expect_pure_inside || count_stats.leaves_crossed == 0 {
        assert_eq!(count_stats.points_compared, 0);
    }

    // Verify 1024-doc micro-batch windows reconstruct the exact same bitset.
    let mut reconstructed = FixedBitset::new_empty(doc_len);
    let mut base_doc = 0_u32;
    while base_doc < doc_len {
        let mut mask = [0_u64; SELECTION_MASK_WORDS];
        let win_stats = reader
            .intersect_range_window_1024(query, base_doc, &mut mask)
            .expect("intersect_range_window_1024");
        assert!(win_stats.leaves_crossed <= 2);
        if win_stats.leaves_crossed == 0 {
            assert_eq!(win_stats.points_compared, 0);
        }
        let mut win_ones = 0_u64;
        for (word_idx, &word) in mask.iter().enumerate() {
            win_ones += u64::from(word.count_ones());
            let mut bits = word;
            while bits != 0 {
                let tz = bits.trailing_zeros();
                let doc_id = base_doc + (word_idx as u32) * 64 + tz;
                assert!(doc_id < doc_len, "window set out-of-range doc_id {doc_id}");
                reconstructed.set(doc_id);
                bits &= bits - 1;
            }
        }
        assert_eq!(win_stats.docs_matched, win_ones);
        base_doc = base_doc.saturating_add(SELECTION_MASK_DOCS);
    }
    assert_eq!(
        reconstructed, expected_bs,
        "window_1024 reconstruction mismatch for query {query:?}"
    );
}

#[test]
fn bkd_1d_i64_adversarial_duplicates_and_multivalued() {
    let field_id = FieldId::new(1);
    let doc_len = 600_u32;
    let mut raw_points: Vec<(u32, i64)> = vec![
        (0, i64::MIN),
        (1, i64::MIN),
        (2, i64::MIN + 1),
        (3, -1),
        (3, 0), // multi-valued doc
        (3, 1), // multi-valued doc
        (4, 0),
        (5, 1),
        (6, i64::MAX - 1),
        (7, i64::MAX),
        (8, i64::MAX),
    ];
    // Cluster of duplicate key 42 spanning > 3 leaves with max_points_in_leaf = 16.
    for d in (9..100).rev() {
        raw_points.push((d, 42));
        if d % 3 == 0 {
            raw_points.push((d, 42)); // duplicate (doc_id, key) multi-valued entry!
        }
    }
    // Add out-of-order pseudo-random values across docs.
    let mut rng = SimRng::from_seed(0xB0D1_1D64);
    for _ in 0..400 {
        let doc = rng.next_u32() % doc_len;
        let val = match rng.next_u32() % 5 {
            0 => i64::MIN + i64::from(rng.next_u32() % 10),
            1 => -50 + i64::from(rng.next_u32() % 100),
            2 => 42,
            3 => i64::MAX - i64::from(rng.next_u32() % 10),
            _ => rng.next_u64() as i64,
        };
        raw_points.push((doc, val));
    }

    let mut builder =
        BkdFieldBuilder::with_max_points_in_leaf(field_id, BkdKeyKind::I64, 16).expect("builder");
    for &(doc, val) in &raw_points {
        builder.add_i64(doc, val).expect("add_i64");
    }
    let mut writer = BkdSectionWriter::new();
    writer.add_field_builder(builder).expect("add field");
    let section_bytes = writer.finish().expect("finish");

    let section = BkdSectionReader::open(&section_bytes).expect("open");
    let reader = section.field(field_id).expect("field").expect("present");
    let encoded: Vec<([u8; 8], u32)> = raw_points
        .iter()
        .map(|&(d, v)| (encode_i64_key(v), d))
        .collect();
    assert_eq!(reader.point_count(), raw_points.len() as u64);

    let queries = [
        BkdRangeQuery::all(),
        BkdRangeQuery::empty(),
        BkdRangeQuery::from_i64(Bound::Excluded(i64::MAX), Bound::Unbounded),
        BkdRangeQuery::from_i64(Bound::Unbounded, Bound::Excluded(i64::MIN)),
        BkdRangeQuery::exact_i64(i64::MIN),
        BkdRangeQuery::exact_i64(i64::MAX),
        BkdRangeQuery::exact_i64(0),
        BkdRangeQuery::exact_i64(42),
        BkdRangeQuery::from_i64(Bound::Included(-5), Bound::Included(5)),
        BkdRangeQuery::from_i64(Bound::Excluded(-1), Bound::Excluded(1)),
        BkdRangeQuery::from_i64(Bound::Included(42), Bound::Included(42)),
        BkdRangeQuery::from_i64(Bound::Excluded(41), Bound::Excluded(43)),
        BkdRangeQuery::from_i64(Bound::Included(-100), Bound::Unbounded),
        BkdRangeQuery::from_i64(Bound::Unbounded, Bound::Included(100)),
        BkdRangeQuery::from_i64(Bound::Included(10), Bound::Included(-10)),
    ];
    for (idx, query) in queries.iter().enumerate() {
        assert_query_matches_brute_force(&reader, &encoded, doc_len, query, idx == 0);
    }

    // Verify exact interior multi-leaf duplicate cluster hits pure CELL_INSIDE_QUERY.
    let mut bs = FixedBitset::new_empty(doc_len);
    let stats = reader
        .intersect_range_bitset(&BkdRangeQuery::exact_i64(42), &mut bs)
        .expect("exact 42");
    assert!(stats.leaves_inside >= 1);
}

#[test]
fn bkd_1d_u64_f64_and_date_equivalence() {
    let mut writer = BkdSectionWriter::with_max_points_in_leaf(32).expect("writer");
    let mut rng = SimRng::from_seed(0x0C0D_E5EE_D187);

    // u64 field
    let u64_fid = FieldId::new(10);
    let mut u64_pts: Vec<(u32, u64)> = vec![
        (0, 0),
        (1, 1),
        (2, i64::MAX as u64),
        (3, (i64::MAX as u64) + 1),
        (4, u64::MAX - 1),
        (5, u64::MAX),
    ];
    for i in 0..RANDOM_POINT_COUNT {
        let doc = (i as u32) % 1200;
        let val = match rng.next_u32() % 4 {
            0 => rng.next_u64() % 50,
            1 => (i64::MAX as u64).wrapping_add(rng.next_u64() % 50),
            2 => u64::MAX - (rng.next_u64() % 50),
            _ => rng.next_u64(),
        };
        u64_pts.push((doc, val));
    }
    writer.add_u64_field(u64_fid, &u64_pts).expect("add u64");

    // f64 field with every special IEEE-754 value and NaN variants excluded on insert.
    let f64_fid = FieldId::new(20);
    let specials = [
        f64::NEG_INFINITY,
        -f64::MAX,
        -1.0,
        -f64::MIN_POSITIVE,
        -f64::from_bits(1),
        -0.0,
        0.0,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1.0,
        f64::MAX,
        f64::INFINITY,
        f64::NAN,
        -f64::NAN,
        f64::from_bits(0x7FF0_0000_0000_0001),
    ];
    let mut f64_pts: Vec<(u32, f64)> = Vec::new();
    for (idx, &v) in specials.iter().enumerate() {
        f64_pts.push((idx as u32, v));
    }
    for i in 0..RANDOM_POINT_COUNT {
        let doc = (i as u32) % 1200;
        let val = match rng.next_u32() % 8 {
            0 => -0.0,
            1 => 0.0,
            2 => f64::NAN,
            3 => f64::NEG_INFINITY,
            4 => f64::INFINITY,
            _ => ((rng.next_u64() % 200_000) as f64 - 100_000.0) / 100.0,
        };
        f64_pts.push((doc, val));
    }
    writer.add_f64_field(f64_fid, &f64_pts).expect("add f64");

    // date_millis field (including pre-1970 negative timestamps)
    let date_fid = FieldId::new(30);
    let mut date_pts: Vec<(u32, i64)> = vec![
        (0, -2_208_988_800_000), // 1900-01-01
        (1, -1),
        (2, 0),
        (3, 1_700_000_000_000),
        (4, 4_102_444_800_000), // 2100-01-01
    ];
    for i in 0..RANDOM_POINT_COUNT {
        let doc = (i as u32) % 1200;
        let millis = -86_400_000_000_i64 + (rng.next_u64() % 2_000_000_000_000) as i64;
        date_pts.push((doc, millis));
    }
    writer
        .add_date_millis_field(date_fid, &date_pts)
        .expect("add date");

    let section_bytes = writer.finish().expect("finish");
    let section = BkdSectionReader::open(&section_bytes).expect("open");

    // Verify u64
    let u64_reader = section.field(u64_fid).expect("u64").expect("present");
    let u64_encoded: Vec<([u8; 8], u32)> = u64_pts
        .iter()
        .map(|&(d, v)| (encode_u64_key(v), d))
        .collect();
    for q in [
        BkdRangeQuery::all(),
        BkdRangeQuery::from_u64(Bound::Unbounded, Bound::Excluded(0)),
        BkdRangeQuery::from_u64(Bound::Excluded(u64::MAX), Bound::Unbounded),
        BkdRangeQuery::from_u64(
            Bound::Included(i64::MAX as u64),
            Bound::Included((i64::MAX as u64) + 10),
        ),
        BkdRangeQuery::from_u64(Bound::Excluded(10), Bound::Included(u64::MAX - 10)),
        BkdRangeQuery::exact_u64(u64::MAX),
    ] {
        assert_query_matches_brute_force(&u64_reader, &u64_encoded, 1200, &q, false);
    }

    // Verify f64 (NaN excluded on insert; NaN queries return empty; -0.0 == +0.0)
    let f64_reader = section.field(f64_fid).expect("f64").expect("present");
    let f64_encoded: Vec<([u8; 8], u32)> = f64_pts
        .iter()
        .filter_map(|&(d, v)| encode_f64_key(v).map(|k| (k, d)))
        .collect();
    assert_eq!(f64_reader.point_count(), f64_encoded.len() as u64);
    for q in [
        BkdRangeQuery::all(),
        BkdRangeQuery::exact_f64(f64::NAN),
        BkdRangeQuery::from_f64(Bound::Included(f64::NAN), Bound::Unbounded),
        BkdRangeQuery::from_f64(Bound::Unbounded, Bound::Included(f64::NAN)),
        BkdRangeQuery::exact_f64(0.0),
        BkdRangeQuery::exact_f64(-0.0),
        BkdRangeQuery::from_f64(Bound::Included(0.0), Bound::Unbounded),
        BkdRangeQuery::from_f64(Bound::Unbounded, Bound::Included(0.0)),
        BkdRangeQuery::from_f64(Bound::Excluded(-0.0), Bound::Unbounded),
        BkdRangeQuery::from_f64(Bound::Unbounded, Bound::Excluded(0.0)),
        BkdRangeQuery::from_f64(
            Bound::Included(-f64::from_bits(1)),
            Bound::Included(f64::from_bits(1)),
        ),
        BkdRangeQuery::from_f64(Bound::Included(-1.0), Bound::Excluded(1.0)),
        BkdRangeQuery::from_f64(Bound::Included(f64::NEG_INFINITY), Bound::Included(-100.0)),
        BkdRangeQuery::from_f64(Bound::Included(100.0), Bound::Included(f64::INFINITY)),
    ] {
        assert_query_matches_brute_force(&f64_reader, &f64_encoded, 1200, &q, false);
    }

    // Verify exact count of -0.0 and +0.0 matches together.
    let expected_zeros = f64_pts.iter().filter(|&&(_, v)| v == 0.0).count() as u64;
    assert_eq!(
        f64_reader
            .count_range(&BkdRangeQuery::exact_f64(0.0))
            .expect("zero count"),
        expected_zeros
    );
    assert_eq!(
        f64_reader
            .count_range(&BkdRangeQuery::exact_f64(-0.0))
            .expect("neg zero count"),
        expected_zeros
    );

    // Verify date_millis
    let date_reader = section.field(date_fid).expect("date").expect("present");
    let date_encoded: Vec<([u8; 8], u32)> = date_pts
        .iter()
        .map(|&(d, v)| (encode_date_millis_key(v), d))
        .collect();
    for q in [
        BkdRangeQuery::all(),
        BkdRangeQuery::from_date_millis(Bound::Included(-1), Bound::Included(1_000_000)),
        BkdRangeQuery::from_date_millis(Bound::Unbounded, Bound::Excluded(0)),
        BkdRangeQuery::exact_date_millis(1_700_000_000_000),
    ] {
        assert_query_matches_brute_force(&date_reader, &date_encoded, 1200, &q, false);
    }
}

#[test]
fn bkd_exhaustive_leaf_counts_and_bp128_boundaries() {
    let field_id = FieldId::new(7);
    // Exhaustive complete-binary-tree shapes for 1..=40 leaves (max_points_in_leaf = 4).
    for n in 1..=160_usize {
        let mut pts = Vec::with_capacity(n);
        let mut encoded = Vec::with_capacity(n);
        for i in 0..n {
            let doc = i as u32;
            let val = ((i * 37) % 101) as i64 - 50;
            pts.push((doc, val));
            encoded.push((encode_i64_key(val), doc));
        }
        let mut builder = BkdFieldBuilder::with_max_points_in_leaf(field_id, BkdKeyKind::I64, 4)
            .expect("builder");
        for &(d, v) in &pts {
            builder.add_i64(d, v).expect("add");
        }
        let mut writer = BkdSectionWriter::new();
        writer.add_field_builder(builder).expect("add field");
        let bytes = writer.finish().expect("finish");
        let section = BkdSectionReader::open(&bytes).expect("open");
        let reader = section.field(field_id).expect("field").expect("present");
        assert_eq!(reader.leaf_count(), n.div_ceil(4));

        assert_query_matches_brute_force(&reader, &encoded, n as u32, &BkdRangeQuery::all(), true);
        assert_query_matches_brute_force(
            &reader,
            &encoded,
            n as u32,
            &BkdRangeQuery::from_i64(Bound::Included(-20), Bound::Included(20)),
            false,
        );
    }

    // Exact 128-doc BP128 block and 512-point leaf boundaries.
    for n in [1_usize, 127, 128, 129, 511, 512, 513, 1024, 1025, 1536] {
        let mut pts = Vec::with_capacity(n);
        let mut encoded = Vec::with_capacity(n);
        for i in 0..n {
            let doc = (i as u32) * 2;
            let val = (i as i64) * 10 - 5_000;
            pts.push((doc, val));
            encoded.push((encode_i64_key(val), doc));
        }
        let mut writer = BkdSectionWriter::new();
        writer.add_i64_field(field_id, &pts).expect("add");
        let bytes = writer.finish().expect("finish");
        let section = BkdSectionReader::open(&bytes).expect("open");
        let reader = section.field(field_id).expect("field").expect("present");
        assert_eq!(reader.leaf_count(), n.div_ceil(DEFAULT_MAX_POINTS_IN_LEAF));
        assert_query_matches_brute_force(
            &reader,
            &encoded,
            (n as u32) * 2,
            &BkdRangeQuery::all(),
            true,
        );
        assert_query_matches_brute_force(
            &reader,
            &encoded,
            (n as u32) * 2,
            &BkdRangeQuery::from_i64(Bound::Included(-2_500), Bound::Included(2_500)),
            false,
        );
    }
}

#[test]
fn bkd_empty_section_empty_fields_and_bounds_safety() {
    // Empty section (0 fields).
    let empty_bytes = BkdSectionWriter::new().finish().expect("finish empty");
    let empty_section = BkdSectionReader::open(&empty_bytes).expect("open empty");
    assert_eq!(empty_section.field_count(), 0);
    assert!(
        empty_section
            .field(FieldId::new(1))
            .expect("lookup")
            .is_none()
    );

    // Section with empty i64 field and all-NaN f64 field.
    let mut writer = BkdSectionWriter::new();
    writer
        .add_i64_field(FieldId::new(1), &[])
        .expect("empty i64");
    writer
        .add_f64_field(FieldId::new(2), &[(0, f64::NAN), (1, -f64::NAN)])
        .expect("all-nan f64");
    writer
        .add_i64_field(FieldId::new(3), &[(10, 100)])
        .expect("single point");
    let bytes = writer.finish().expect("finish");
    let section = BkdSectionReader::open(&bytes).expect("open");

    let empty_f = section.field(FieldId::new(1)).expect("f1").expect("some");
    assert_eq!(empty_f.point_count(), 0);
    assert_eq!(empty_f.leaf_count(), 0);
    assert_eq!(empty_f.inner_index_ratio(), 0.0);
    assert_eq!(
        empty_f.count_range(&BkdRangeQuery::all()).expect("count"),
        0
    );

    let nan_f = section.field(FieldId::new(2)).expect("f2").expect("some");
    assert_eq!(nan_f.point_count(), 0);
    assert_eq!(nan_f.doc_count(), 0);

    // Undersized FixedBitset returns Err(DocIdOutOfBounds) instead of panicking.
    let single_f = section.field(FieldId::new(3)).expect("f3").expect("some");
    let mut too_small = FixedBitset::new_empty(5);
    assert!(matches!(
        single_f.intersect_range_bitset(&BkdRangeQuery::all(), &mut too_small),
        Err(BkdError::DocIdOutOfBounds {
            doc_id: 10,
            bitset_len: 5
        })
    ));

    // Near-u32::MAX base_doc window query must not overflow.
    let mut mask = [0_u64; SELECTION_MASK_WORDS];
    let stats = single_f
        .intersect_range_window_1024(&BkdRangeQuery::all(), u32::MAX - 10, &mut mask)
        .expect("near u32::MAX window");
    assert_eq!(stats.docs_matched, 0);
    assert_eq!(mask, [0_u64; SELECTION_MASK_WORDS]);
}

#[test]
fn bkd_scale_inner_index_ratio_under_half_percent() {
    let field_id = FieldId::new(100);
    let mut rng = SimRng::from_seed(0x5CA1_E187_0001);
    let mut pts = Vec::with_capacity(SCALE_POINT_COUNT);
    let mut encoded = Vec::with_capacity(SCALE_POINT_COUNT);
    for doc_id in 0..SCALE_POINT_COUNT as u32 {
        let val = rng.next_u64() as i64;
        pts.push((doc_id, val));
        encoded.push((encode_i64_key(val), doc_id));
    }

    let mut writer = BkdSectionWriter::new();
    writer.add_i64_field(field_id, &pts).expect("add");
    let bytes = writer.finish().expect("finish");
    let section = BkdSectionReader::open(&bytes).expect("open");
    let reader = section.field(field_id).expect("field").expect("present");

    assert!(
        reader.inner_index_ratio() < 0.005,
        "inner_index_ratio {} exceeded 0.005 (inner={}B, leaves={}B)",
        reader.inner_index_ratio(),
        reader.inner_len(),
        reader.leaves_len()
    );

    let full_stats = reader
        .intersect_range_bitset(
            &BkdRangeQuery::all(),
            &mut FixedBitset::new_empty(SCALE_POINT_COUNT as u32),
        )
        .expect("full range");
    assert_eq!(full_stats.leaves_crossed, 0);
    assert_eq!(full_stats.points_compared, 0);
    assert_eq!(full_stats.docs_matched, SCALE_POINT_COUNT as u64);

    // Check several selectivities against brute force.
    let ranges = [
        (0_i64, i64::MAX / 1000),               // ~0.05%
        (0_i64, i64::MAX / 5),                  // ~10%
        (i64::MIN / 2, i64::MAX / 2),           // ~50%
        (i64::MIN / 10 * 9, i64::MAX / 10 * 9), // ~90%
    ];
    for (lo, hi) in ranges {
        let q = BkdRangeQuery::from_i64(Bound::Included(lo), Bound::Included(hi));
        let mut bs = FixedBitset::new_empty(SCALE_POINT_COUNT as u32);
        let stats = reader.intersect_range_bitset(&q, &mut bs).expect("range");
        assert!(stats.leaves_crossed <= 2);
        let expected = brute_force_bitset(&encoded, SCALE_POINT_COUNT as u32, &q);
        assert_eq!(bs, expected);
        assert_eq!(
            reader.count_range(&q).expect("count"),
            brute_force_count(&encoded, &q)
        );
    }
}

#[test]
fn bkd_qseg_v12_bundle_round_trip_with_dwpt_buffer() {
    let mut writer = BkdSectionWriter::new();
    let i64_buf = BkdPointBuffer::Int64(vec![(0, -100), (1, 0), (2, 100)]);
    let u64_buf = BkdPointBuffer::Uint64(vec![(0, 5), (1, u64::MAX)]);
    let f64_buf = BkdPointBuffer::Float64(vec![(0, -0.0), (1, 3.25), (2, f64::NAN)]);
    let date_buf = BkdPointBuffer::Int64(vec![(0, 1_700_000_000_000), (2, 1_700_000_005_000)]);

    writer
        .add_dwpt_buffer(FieldId::new(1), BkdKeyKind::I64, &i64_buf)
        .expect("i64");
    writer
        .add_dwpt_buffer(FieldId::new(2), BkdKeyKind::U64, &u64_buf)
        .expect("u64");
    writer
        .add_dwpt_buffer(FieldId::new(3), BkdKeyKind::F64, &f64_buf)
        .expect("f64");
    writer
        .add_dwpt_buffer(FieldId::new(4), BkdKeyKind::DateMillis, &date_buf)
        .expect("date");
    let bkd_payload = writer.finish().expect("finish bkd");

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "count".to_owned(),
                field_type: "long".to_owned(),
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
                name: "bytes".to_owned(),
                field_type: "unsigned_long".to_owned(),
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
                field_id: 4,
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
        ],
    };

    let ulid = SegmentUlid::from_bytes([0x42; 16]);
    let mut qseg_writer = QsegWriter::new(ulid, 3).expect("qseg writer");
    qseg_writer
        .add_field_infos(&field_infos)
        .expect("add field infos");
    qseg_writer
        .add_section(SectionKind::BkdPoints, bkd_payload)
        .expect("add bkd section");
    let (bundle_bytes, _) = qseg_writer.to_bytes().expect("to_bytes");

    let qseg_reader = QsegReader::open_slice(MmapSlice::from_bytes(bundle_bytes)).expect("open");
    let bkd_reader = BkdSectionReader::open_from_qseg_verified(&qseg_reader).expect("verify bkd");
    assert_eq!(bkd_reader.field_count(), 4);

    assert_eq!(
        bkd_reader
            .field(FieldId::new(1))
            .expect("f1")
            .expect("some")
            .count_range(&BkdRangeQuery::from_i64(
                Bound::Included(0),
                Bound::Unbounded
            ))
            .expect("count"),
        2
    );
    assert_eq!(
        bkd_reader
            .field(FieldId::new(2))
            .expect("f2")
            .expect("some")
            .count_range(&BkdRangeQuery::exact_u64(u64::MAX))
            .expect("count"),
        1
    );
    assert_eq!(
        bkd_reader
            .field(FieldId::new(3))
            .expect("f3")
            .expect("some")
            .count_range(&BkdRangeQuery::exact_f64(0.0))
            .expect("count"),
        1
    );
    assert_eq!(
        bkd_reader
            .field(FieldId::new(4))
            .expect("f4")
            .expect("some")
            .count_range(&BkdRangeQuery::from_date_millis(
                Bound::Included(1_700_000_000_000),
                Bound::Included(1_700_000_005_000)
            ))
            .expect("count"),
        2
    );
}

#[test]
fn bkd_rejects_corrupted_headers_directory_checksums_and_leaves() {
    let mut writer = BkdSectionWriter::with_max_points_in_leaf(128).expect("writer");
    let mut pts = Vec::with_capacity(384);
    for i in 0..384_u32 {
        pts.push((i, i64::from(i) * 100));
    }
    writer.add_i64_field(FieldId::new(1), &pts).expect("f1");
    writer.add_i64_field(FieldId::new(2), &pts).expect("f2");
    let valid = writer.finish().expect("finish");
    let section = BkdSectionReader::open(&valid).expect("open valid");
    let entry1 = section.field_entries()[0];

    // 1. Truncated section
    assert!(matches!(
        BkdSectionReader::open(&valid[..BKD_SECTION_HEADER_LEN - 1]),
        Err(BkdError::TruncatedData { .. })
    ));

    // 2. Bad magic
    let mut bad = valid.clone();
    bad[0] ^= 0xFF;
    assert!(matches!(
        BkdSectionReader::open(&bad),
        Err(BkdError::InvalidMagic { .. })
    ));

    // 3. Unsupported version
    let mut bad = valid.clone();
    bad[4..6].copy_from_slice(&99_u16.to_le_bytes());
    assert!(matches!(
        BkdSectionReader::open(&bad),
        Err(BkdError::UnsupportedFormatVersion { found: 99 })
    ));

    // 4. Non-zero reserved byte
    let mut bad = valid.clone();
    bad[6] = 1;
    assert!(matches!(
        BkdSectionReader::open(&bad),
        Err(BkdError::NonZeroReserved { .. })
    ));

    // 5. Header CRC32C flip
    let mut bad = valid.clone();
    bad[24] ^= 0x01;
    assert!(matches!(
        BkdSectionReader::open(&bad),
        Err(BkdError::HeaderCrcMismatch { .. })
    ));

    // 6. Unsorted / duplicate directory
    let mut bad = valid.clone();
    let dir2 = BKD_SECTION_HEADER_LEN + BKD_FIELD_DIR_ENTRY_LEN;
    bad[dir2..dir2 + 4].copy_from_slice(&1_u32.to_le_bytes());
    assert!(matches!(
        BkdSectionReader::open(&bad),
        Err(BkdError::UnsortedFieldDirectory { prev: 1, next: 1 })
    ));

    // 7. field_xxh3_64 flip in inner node
    let mut bad = valid.clone();
    bad[entry1.inner_offset as usize + BKD_INNER_HEADER_LEN + 1] ^= 0x80;
    let sec = BkdSectionReader::open(&bad).expect("open header ok");
    assert!(matches!(
        sec.field(FieldId::new(1)),
        Err(BkdError::FieldChecksumMismatch { .. })
    ));

    // 8. field_xxh3_64 flip in leaf payload
    let mut bad = valid.clone();
    bad[entry1.leaves_offset as usize + BKD_LEAF_HEADER_LEN] ^= 0x01;
    let sec = BkdSectionReader::open(&bad).expect("open header ok");
    assert!(matches!(
        sec.field(FieldId::new(1)),
        Err(BkdError::FieldChecksumMismatch { .. })
    ));

    // 9. Corrupt inner split_dim detected even on field_unverified
    let mut bad = valid.clone();
    bad[entry1.inner_offset as usize + BKD_INNER_HEADER_LEN] = 1;
    let sec = BkdSectionReader::open(&bad).expect("open header ok");
    assert!(matches!(
        sec.field_unverified(FieldId::new(1)),
        Err(BkdError::CorruptInnerTree { .. })
    ));

    // 10. Structural leaf corruption detected via field_unverified:
    // common_prefix_len = 9 (checked by both full bitset traversal and leaf-crossing count).
    let mut bad = valid.clone();
    bad[entry1.leaves_offset as usize + 2] = 9;
    let sec = BkdSectionReader::open(&bad).expect("open header ok");
    let f = sec
        .field_unverified(FieldId::new(1))
        .expect("unverified ok")
        .expect("some");
    let mut bs = FixedBitset::new_empty(384);
    assert!(matches!(
        f.intersect_range_bitset(&BkdRangeQuery::all(), &mut bs),
        Err(BkdError::CorruptLeaf { .. })
    ));
    assert!(matches!(
        f.count_range(&BkdRangeQuery::exact_i64(0)),
        Err(BkdError::CorruptLeaf { .. })
    ));

    // 11. Non-zero leaf flags
    let mut bad = valid.clone();
    bad[entry1.leaves_offset as usize + 3] = 0x02;
    let sec = BkdSectionReader::open(&bad).expect("open header ok");
    let f = sec
        .field_unverified(FieldId::new(1))
        .expect("unverified ok")
        .expect("some");
    let mut bs = FixedBitset::new_empty(384);
    assert!(matches!(
        f.intersect_range_bitset(&BkdRangeQuery::all(), &mut bs),
        Err(BkdError::CorruptLeaf { .. })
    ));
    assert!(matches!(
        f.count_range(&BkdRangeQuery::exact_i64(0)),
        Err(BkdError::CorruptLeaf { .. })
    ));

    // 12. Invalid BP128 bit_width = 33 in leaf doc stream
    let mut bad = valid.clone();
    bad[entry1.leaves_offset as usize + BKD_LEAF_HEADER_LEN] = 33;
    let sec = BkdSectionReader::open(&bad).expect("open header ok");
    let f = sec
        .field_unverified(FieldId::new(1))
        .expect("unverified ok")
        .expect("some");
    let mut bs = FixedBitset::new_empty(384);
    assert!(matches!(
        f.intersect_range_bitset(&BkdRangeQuery::all(), &mut bs),
        Err(BkdError::Bp128(_))
    ));

    // 13. Truncated leaf length (leaves_len shrunk by 64B)
    let mut bad = valid.clone();
    let new_leaves_len = entry1.leaves_len - BKD_LEAF_ALIGN as u64;
    let dir1_leaves_len_off = BKD_SECTION_HEADER_LEN + 64;
    bad[dir1_leaves_len_off..dir1_leaves_len_off + 8]
        .copy_from_slice(&new_leaves_len.to_le_bytes());
    let sec = BkdSectionReader::open(&bad).expect("open header ok");
    let f = sec
        .field_unverified(FieldId::new(1))
        .expect("unverified ok")
        .expect("some");
    let mut bs = FixedBitset::new_empty(384);
    assert!(matches!(
        f.intersect_range_bitset(&BkdRangeQuery::all(), &mut bs),
        Err(BkdError::CorruptLeaf { .. })
    ));
    assert!(matches!(
        f.count_range(&BkdRangeQuery::exact_i64(38_300)),
        Err(BkdError::CorruptLeaf { .. })
    ));

    // Verify expected inner tree overhead formula for 3 leaves.
    let expected_inner = BKD_INNER_HEADER_LEN + 2 * BKD_INNER_NODE_LEN + 3 * 4;
    assert_eq!(entry1.inner_len as usize, expected_inner);
}

fn build_single_valued_i64(
    field_id: FieldId,
    values: &[i64],
    doc_of: impl Fn(usize) -> u32,
) -> (Vec<u8>, Vec<([u8; 8], u32)>) {
    let pts: Vec<(u32, i64)> = values
        .iter()
        .enumerate()
        .map(|(i, &v)| (doc_of(i), v))
        .collect();
    let encoded = pts.iter().map(|&(d, v)| (encode_i64_key(v), d)).collect();
    let mut writer = BkdSectionWriter::new();
    writer.add_i64_field(field_id, &pts).expect("add");
    (writer.finish().expect("finish"), encoded)
}

#[test]
fn bkd_complement_bitset_matches_forward_bitset() {
    let field_id = FieldId::new(11);
    for n in [
        1_usize, 2, 63, 64, 65, 127, 128, 129, 511, 512, 513, 1_025, 2_049, 5_000,
    ] {
        // Docs are a permutation of 0..n so leaf doc streams are not simply ascending runs.
        let values: Vec<i64> = (0..n).map(|i| ((i * 37) % 101) as i64 - 50).collect();
        let (bytes, encoded) =
            build_single_valued_i64(field_id, &values, |i| ((i * 7 + 3) % n) as u32);
        let mut seen = vec![false; n];
        for &(_, d) in &encoded {
            seen[d as usize] = true;
        }
        if seen.iter().any(|s| !s) {
            continue; // `(i * 7 + 3) % n` is only a permutation when gcd(7, n) == 1.
        }
        let section = BkdSectionReader::open(&bytes).expect("open");
        let reader = section.field(field_id).expect("field").expect("present");
        let max_doc = n as u32;
        let queries = [
            BkdRangeQuery::all(),
            BkdRangeQuery::from_i64(Bound::Included(-45), Bound::Included(45)),
            BkdRangeQuery::from_i64(Bound::Excluded(-50), Bound::Unbounded),
            BkdRangeQuery::from_i64(Bound::Unbounded, Bound::Excluded(49)),
            BkdRangeQuery::from_i64(Bound::Included(-30), Bound::Included(i64::MAX)),
            BkdRangeQuery::from_i64(Bound::Included(i64::MIN), Bound::Included(30)),
            BkdRangeQuery::from_i64(Bound::Included(-1), Bound::Included(1)),
            BkdRangeQuery::exact_i64(0),
        ];
        for q in &queries {
            let expected = brute_force_bitset(&encoded, max_doc, q);
            let matched = brute_force_count(&encoded, q);
            let outside = n as u64 - matched;
            let got = reader
                .intersect_range_bitset_by_complement(q, max_doc, u64::MAX)
                .expect("complement");
            if matched == 0 {
                assert!(got.is_none(), "n={n} q={q:?}");
                continue;
            }
            let (bs, stats) = got.expect("complement applies");
            assert_eq!(bs, expected, "n={n} q={q:?}");
            assert_eq!(stats.docs_matched, matched);
            assert_eq!(
                bs.count_ones() + outside as u32,
                max_doc,
                "tail bits must stay clear"
            );
            // The outside budget is enforced exactly.
            assert!(
                reader
                    .intersect_range_bitset_by_complement(q, max_doc, outside)
                    .expect("budget equal")
                    .is_some()
            );
            if outside > 0 {
                assert!(
                    reader
                        .intersect_range_bitset_by_complement(q, max_doc, outside - 1)
                        .expect("budget below")
                        .is_none()
                );
            }
        }
    }
}

#[test]
fn bkd_complement_bitset_rejects_unprovable_preconditions() {
    let field_id = FieldId::new(12);
    let q = BkdRangeQuery::from_i64(Bound::Included(-10), Bound::Included(10));
    let values: Vec<i64> = (0..300).map(|i| (i % 41) - 20).collect();

    // Single valued over every doc: applies, but not for a different max_doc.
    let (bytes, _) = build_single_valued_i64(field_id, &values, |i| i as u32);
    let section = BkdSectionReader::open(&bytes).expect("open");
    let reader = section.field(field_id).expect("field").expect("present");
    assert!(
        reader
            .intersect_range_bitset_by_complement(&q, 300, u64::MAX)
            .expect("ok")
            .is_some()
    );
    for wrong_max_doc in [0_u32, 299, 301, 600] {
        assert!(
            reader
                .intersect_range_bitset_by_complement(&q, wrong_max_doc, u64::MAX)
                .expect("ok")
                .is_none(),
            "max_doc {wrong_max_doc}"
        );
    }

    // Gaps in the doc id space: point_count != max_doc.
    let (bytes, _) = build_single_valued_i64(field_id, &values, |i| (i as u32) * 2);
    let section = BkdSectionReader::open(&bytes).expect("open");
    let reader = section.field(field_id).expect("field").expect("present");
    assert!(
        reader
            .intersect_range_bitset_by_complement(&q, 600, u64::MAX)
            .expect("ok")
            .is_none()
    );

    // Multi-valued: doc 0 carries two points, so doc_count < point_count == max_doc.
    let mut pts: Vec<(u32, i64)> = (0..300).map(|i| (i as u32, (i % 41) - 20)).collect();
    pts[299].0 = 0;
    let mut writer = BkdSectionWriter::new();
    writer.add_i64_field(field_id, &pts).expect("add");
    let bytes = writer.finish().expect("finish");
    let section = BkdSectionReader::open(&bytes).expect("open");
    let reader = section.field(field_id).expect("field").expect("present");
    assert!(
        reader
            .intersect_range_bitset_by_complement(&q, 300, u64::MAX)
            .expect("ok")
            .is_none()
    );

    // Empty tree.
    let mut writer = BkdSectionWriter::new();
    writer.add_i64_field(field_id, &[]).expect("add");
    let bytes = writer.finish().expect("finish");
    let section = BkdSectionReader::open(&bytes).expect("open");
    let reader = section.field(field_id).expect("field").expect("present");
    assert!(
        reader
            .intersect_range_bitset_by_complement(&q, 0, u64::MAX)
            .expect("ok")
            .is_none()
    );
}

#[test]
fn bkd_forward_bitset_counts_only_newly_set_bits_and_rejects_short_bitsets() {
    let field_id = FieldId::new(13);
    let values: Vec<i64> = (0..1_000).map(|i| (i % 10) as i64).collect();
    let (bytes, encoded) = build_single_valued_i64(field_id, &values, |i| i as u32);
    let section = BkdSectionReader::open(&bytes).expect("open");
    let reader = section.field(field_id).expect("field").expect("present");
    let q = BkdRangeQuery::from_i64(Bound::Included(0), Bound::Included(4));

    // Pre-set bits inside and outside the range: only new bits are counted.
    let mut bs = FixedBitset::new_empty(1_000);
    bs.set(0);
    bs.set(5);
    bs.set(999);
    let stats = reader.intersect_range_bitset(&q, &mut bs).expect("range");
    let mut expected = brute_force_bitset(&encoded, 1_000, &q);
    assert_eq!(stats.docs_matched, u64::from(expected.count_ones()) - 1);
    expected.set(5);
    expected.set(999);
    assert_eq!(bs, expected);

    // A bitset shorter than the largest matching doc id is an error, never a panic.
    let mut short = FixedBitset::new_empty(999);
    assert!(matches!(
        reader.intersect_range_bitset(&BkdRangeQuery::all(), &mut short),
        Err(BkdError::DocIdOutOfBounds { .. })
    ));
}

#[test]
fn bkd_read_leaf_points_ascends_by_key_and_covers_every_point() {
    let field_id = FieldId::new(12);
    for n in [1_usize, 2, 16, 17, 129, 700, 3_001] {
        // Heavy duplicate keys (100 distinct values) span several leaves with 16 points each.
        let values: Vec<i64> = (0..n).map(|i| ((i * 37) % 100) as i64 - 50).collect();
        let pts: Vec<(u32, i64)> = values
            .iter()
            .enumerate()
            .map(|(i, &v)| (((i * 7 + 3) % n) as u32, v))
            .collect();
        let mut seen = vec![false; n];
        for &(d, _) in &pts {
            seen[d as usize] = true;
        }
        let single_valued = seen.iter().all(|&s| s);
        let mut writer = BkdSectionWriter::with_max_points_in_leaf(16).expect("writer");
        writer.add_i64_field(field_id, &pts).expect("add");
        let bytes = writer.finish().expect("finish");
        let section = BkdSectionReader::open(&bytes).expect("open");
        let reader = section.field(field_id).expect("field").expect("present");
        assert_eq!(reader.is_single_valued(), single_valued, "n={n}");

        let mut docs = Vec::new();
        let mut keys = Vec::new();
        let mut got: Vec<(u64, u32)> = Vec::new();
        let mut prev_max = 0_u64;
        for leaf in 0..reader.leaf_count() {
            let read = reader
                .read_leaf_points(leaf, &mut docs, &mut keys)
                .expect("leaf");
            assert_eq!(read, docs.len());
            assert_eq!(docs.len(), keys.len());
            let min = keys.iter().copied().min().expect("non-empty leaf");
            let max = keys.iter().copied().max().expect("non-empty leaf");
            assert!(leaf == 0 || prev_max <= min, "n={n} leaf {leaf} overlaps");
            prev_max = max;
            got.extend(keys.iter().copied().zip(docs.iter().copied()));
        }
        let mut expected: Vec<(u64, u32)> = pts
            .iter()
            .map(|&(d, v)| (u64::from_be_bytes(encode_i64_key(v)), d))
            .collect();
        got.sort_unstable();
        expected.sort_unstable();
        assert_eq!(got, expected, "n={n}");
        assert!(
            reader
                .read_leaf_points(reader.leaf_count(), &mut docs, &mut keys)
                .is_err()
        );
    }
}
