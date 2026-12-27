//! Integration tests for block-join and index sort:
//! - Section 9 (`BLOCK_JOIN_META`) round-trip, 64B alignment, multi-level nesting, corruption checks
//! - O(1) `ParentBitset` navigation (`next_parent`, `child_range`, `block_range`)
//! - Atomic child tombstones (`LiveDocs::delete_block`, `MergeDeleteQueue::record_block_delete`)
//! - Contiguous Block-Join merge preservation & zero orphaned children on concurrent parent delete
//! - Index sorting (`IndexSortSpec`, `is_prefix_compatible`, flush permutation, k-way sorted merge)
//! - Prefix-compatible early termination (`scan_sorted_top_k`) & fail-closed `SecurityContext`

use std::sync::Arc;

use quorix_common::{
    BitsetView, DlsFilter, FieldId, FixedBitset, FlsPolicy, SecurityContext, SegmentUlid,
};
use quorix_index::index_sort::IndexSortField;
use quorix_index::{
    BLOCK_JOIN_BITSET_ALIGN, BLOCK_JOIN_MAGIC, BlockJoinBlock, BlockJoinError, BlockJoinReader,
    BlockJoinWriter, CODEC_FLAG_SORTED, CompactionOptions, CompactionResult, DELETED_DOC_ID,
    DlsBitsetProvider, DocValuesSectionReader, DocValuesSectionWriter, FieldIdRegistry,
    FieldInfoEntry, FieldInfosProto, IndexSortMissing, IndexSortSpec, LiveDocs, MergeDeleteQueue,
    MergeSegmentInput, QsegReader, QsegSegmentReader, QsegWriter, SectionKind, SegmentReader,
    SortKeyValue, compact_segments, compact_segments_sorted, compute_block_join_sort_permutation,
    compute_doc_sort_permutation, remap_parent_bitset,
};

fn ulid(seed: u8) -> SegmentUlid {
    SegmentUlid::from_bytes([seed; 16])
}

fn open_qseg_from_writer(writer: &QsegWriter) -> Arc<QsegReader> {
    let (bytes, _) = writer.to_bytes().expect("encode qseg");
    Arc::new(QsegReader::open_bytes(bytes).expect("open qseg"))
}

fn build_block_join_segment(
    seg_ulid: SegmentUlid,
    blocks: &[BlockJoinBlock],
    doc_timestamps: &[i64],
    sort_spec: Option<IndexSortSpec>,
    nested_level_1: Option<&[u32]>,
) -> Arc<QsegReader> {
    let doc_count = doc_timestamps.len() as u32;
    let mut writer = QsegWriter::new(seg_ulid, doc_count).expect("qseg writer");
    writer
        .add_field_infos(&FieldInfosProto {
            schema_version: 1,
            fields: vec![
                FieldInfoEntry {
                    field_id: 1,
                    name: "@timestamp".to_owned(),
                    field_type: "long".to_owned(),
                    multi_valued: false,
                    indexed: false,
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
                    name: "secret".to_owned(),
                    field_type: "long".to_owned(),
                    multi_valued: false,
                    indexed: false,
                    doc_values: true,
                    stored: false,
                    norms: false,
                    has_positions: false,
                    has_offsets: false,
                    analyzer: None,
                    similarity: None,
                },
            ],
        })
        .expect("field infos");

    let mut dv_writer = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    dv_writer
        .add_i64_column(
            FieldId::new(1),
            &doc_timestamps.iter().copied().map(Some).collect::<Vec<_>>(),
        )
        .expect("add @timestamp dv");
    let (dv_bytes, _) = dv_writer.finish().expect("encode dv");
    writer
        .add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv section");

    let mut bj_writer = BlockJoinWriter::from_blocks(doc_count, blocks).expect("bj writer");
    if let Some(level1) = nested_level_1 {
        bj_writer.add_nested_level(level1).expect("add level 1");
    }
    if let Some(spec) = sort_spec {
        bj_writer
            .set_index_sort_spec(spec)
            .expect("set bj sort spec");
        writer.set_codec_flags(CODEC_FLAG_SORTED);
    }
    bj_writer
        .write_to_qseg(&mut writer)
        .expect("write block_join");

    open_qseg_from_writer(&writer)
}

struct StaticDlsProvider {
    allowed: Arc<FixedBitset>,
}

impl DlsBitsetProvider for StaticDlsProvider {
    fn dls_bitset(
        &self,
        _segment_ulid: SegmentUlid,
        _sec: &SecurityContext,
    ) -> Option<Arc<FixedBitset>> {
        Some(Arc::clone(&self.allowed))
    }
}

#[test]
fn section9_round_trip_multilevel_alignment_and_o1_lookup() {
    // 3 root blocks across 8 docs:
    // block 0: [child 0, child 1, parent 2]
    // block 1: [parent 3] (childless parent)
    // block 2: [child 4, child 5, child 6, parent 7]
    let blocks = vec![
        BlockJoinBlock::new(0, 2).expect("b0"),
        BlockJoinBlock::new(3, 3).expect("b1"),
        BlockJoinBlock::new(4, 7).expect("b2"),
    ];
    let spec = IndexSortSpec::new(vec![
        IndexSortField::desc("@timestamp").with_missing(IndexSortMissing::Last),
    ])
    .expect("spec");
    // Multi-level nested boundaries inside block 2: sub-parent at 5 and 7 (plus 2, 3)
    let level1 = [2u32, 3, 5, 7];
    let qseg = build_block_join_segment(
        ulid(0x11),
        &blocks,
        &[100, 100, 300, 200, 10, 20, 30, 100],
        Some(spec.clone()),
        Some(&level1),
    );

    let raw = qseg
        .section_bytes(SectionKind::BlockJoinMeta)
        .expect("section 9 bytes");
    assert_eq!(&raw[0..4], &BLOCK_JOIN_MAGIC);

    let reader = BlockJoinReader::open_from_qseg(&qseg).expect("open section 9");
    assert_eq!(reader.doc_count(), 8);
    assert_eq!(reader.level_count(), 2);
    assert_eq!(reader.index_sort_spec(), Some(&spec));
    for lvl in 0..2 {
        let offset = reader.level_bitset_offset(lvl).expect("level offset");
        assert_eq!(offset % BLOCK_JOIN_BITSET_ALIGN, 0, "64B alignment");
        assert!(reader.is_level_zero_copy(lvl), "expected zero-copy borrow");
    }

    // O(1) root parent lookups
    assert_eq!(reader.next_parent(0, 0), Some(2));
    assert_eq!(reader.next_parent(0, 1), Some(2));
    assert_eq!(reader.next_parent(0, 2), Some(2));
    assert_eq!(reader.next_parent(0, 3), Some(3));
    assert_eq!(reader.next_parent(0, 4), Some(7));
    assert_eq!(reader.next_parent(0, 7), Some(7));
    assert_eq!(reader.next_parent(0, 8), None);

    // child_range / block_range
    assert_eq!(reader.child_range(0, 2), Some(0..=1));
    assert_eq!(reader.block_range(0, 2), Some(0..=2));
    assert_eq!(reader.child_range(0, 3), None);
    assert_eq!(reader.block_range(0, 3), Some(3..=3));
    assert_eq!(reader.child_range(0, 7), Some(4..=6));
    assert_eq!(reader.block_range(0, 7), Some(4..=7));

    // Level 1 nested parent lookups
    assert_eq!(reader.next_parent(1, 4), Some(5));
    assert_eq!(reader.child_range(1, 5), Some(4..=4));
    assert_eq!(reader.next_parent(1, 6), Some(7));
    assert_eq!(reader.child_range(1, 7), Some(6..=6));
}

#[test]
fn section9_corruption_and_invalid_block_invariants() {
    // Reject non-contiguous / uncovered blocks
    assert!(matches!(
        BlockJoinWriter::from_blocks(
            5,
            &[
                BlockJoinBlock::new(0, 1).expect("b0"),
                BlockJoinBlock::new(3, 4).expect("b1"),
            ]
        ),
        Err(BlockJoinError::InvalidBlock { .. })
    ));
    assert!(matches!(
        BlockJoinWriter::from_blocks(4, &[BlockJoinBlock::new(0, 2).expect("b0")]),
        Err(BlockJoinError::InvalidBlock { .. })
    ));
    assert!(BlockJoinBlock::new(3, 2).is_err());

    let writer = BlockJoinWriter::from_blocks(
        4,
        &[
            BlockJoinBlock::new(0, 1).expect("b0"),
            BlockJoinBlock::new(2, 3).expect("b1"),
        ],
    )
    .expect("writer");
    let valid = writer.encode().expect("encode");

    // Bad magic
    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    assert!(matches!(
        BlockJoinReader::open(&bad_magic),
        Err(BlockJoinError::BadMagic { .. })
    ));

    // Bad version
    let mut bad_ver = valid.clone();
    bad_ver[4] = 99;
    assert!(matches!(
        BlockJoinReader::open(&bad_ver),
        Err(BlockJoinError::UnsupportedVersion { .. })
    ));

    // Header CRC mismatch
    let mut bad_crc = valid.clone();
    bad_crc[8] ^= 0x01;
    assert!(matches!(
        BlockJoinReader::open(&bad_crc),
        Err(BlockJoinError::HeaderCrcMismatch { .. })
    ));

    // Trailer XXH3-64 mismatch
    let mut bad_trailer = valid.clone();
    let last = bad_trailer.len() - 1;
    bad_trailer[last] ^= 0xFF;
    assert!(matches!(
        BlockJoinReader::open(&bad_trailer),
        Err(BlockJoinError::TrailerChecksumMismatch { .. })
    ));

    // Truncated payload
    assert!(matches!(
        BlockJoinReader::open(&valid[..32]),
        Err(BlockJoinError::Truncated { .. })
    ));

    // Verify dirty tail bit detection when recomputing header CRC + trailer
    let mut dirty_tail = valid;
    let reader = BlockJoinReader::open(&dirty_tail).expect("valid");
    let off = reader.level_bitset_offset(0).expect("offset");
    dirty_tail[off] |= 1 << 4; // doc_count == 4, bit 4 is an invalid tail bit
    let end = dirty_tail.len() - 8;
    let new_xxh3 = xxhash_rust::xxh3::xxh3_64(&dirty_tail[..end]);
    dirty_tail[end..].copy_from_slice(&new_xxh3.to_le_bytes());
    assert!(matches!(
        BlockJoinReader::open(&dirty_tail),
        Err(BlockJoinError::NonZeroTailBits { .. })
    ));
}

#[test]
fn atomic_child_tombstones_and_concurrent_merge_zero_orphans() {
    let seg_a_ulid = ulid(0x21);
    let seg_b_ulid = ulid(0x22);

    // seg_a: [c0, c1, p2], [c3, p4]
    let seg_a = build_block_join_segment(
        seg_a_ulid,
        &[
            BlockJoinBlock::new(0, 2).expect("a0"),
            BlockJoinBlock::new(3, 4).expect("a1"),
        ],
        &[10, 10, 10, 20, 20],
        None,
        None,
    );
    // seg_b: [c0, c1, p2]
    let seg_b = build_block_join_segment(
        seg_b_ulid,
        &[BlockJoinBlock::new(0, 2).expect("b0")],
        &[30, 30, 30],
        None,
        None,
    );

    let bj_a = BlockJoinReader::open_from_qseg(&seg_a).expect("bj_a");
    let pb_a = bj_a.parent_bitset(0).expect("pb_a");

    // Pre-merge atomic block delete on parent 2 removes [0, 1, 2].
    let mut live_a = LiveDocs::new_all_live(seg_a_ulid, 5).expect("live_a");
    let deleted = live_a.delete_block(&pb_a, 2).expect("delete_block");
    assert_eq!(deleted, 3);
    assert!(live_a.is_deleted(0) && live_a.is_deleted(1) && live_a.is_deleted(2));
    assert!(live_a.is_live(3) && live_a.is_live(4));

    // delete_parent_and_children rejects invalid parent in delete_block
    assert!(live_a.delete_block(&pb_a, 3).is_err());

    let live_b = LiveDocs::new_all_live(seg_b_ulid, 3).expect("live_b");

    // Simulate active merge with concurrent atomic block delete on seg_b's parent 2.
    let queue = MergeDeleteQueue::new();
    let merge_id = queue
        .register_merge(&[seg_a_ulid, seg_b_ulid])
        .expect("register");

    let out_ulid = ulid(0x2F);
    let result = compact_segments(
        &[
            MergeSegmentInput::new(Arc::clone(&seg_a), live_a).expect("in_a"),
            MergeSegmentInput::new(Arc::clone(&seg_b), live_b).expect("in_b"),
        ],
        out_ulid,
        &CompactionOptions::default(),
    )
    .expect("compact");

    let CompactionResult::Merged {
        writer,
        remap,
        live_doc_count,
        reclaimed_deletes,
        ..
    } = result
    else {
        panic!("expected merged segment");
    };
    assert_eq!(live_doc_count, 5); // seg_a [3,4] + seg_b [0,1,2]
    assert_eq!(reclaimed_deletes, 3);
    assert_eq!(remap.map(seg_a_ulid, 0), Some(DELETED_DOC_ID));
    assert_eq!(remap.map(seg_a_ulid, 1), Some(DELETED_DOC_ID));
    assert_eq!(remap.map(seg_a_ulid, 2), Some(DELETED_DOC_ID));
    assert_eq!(remap.map(seg_a_ulid, 3), Some(0));
    assert_eq!(remap.map(seg_a_ulid, 4), Some(1));
    assert_eq!(remap.map(seg_b_ulid, 0), Some(2));
    assert_eq!(remap.map(seg_b_ulid, 1), Some(3));
    assert_eq!(remap.map(seg_b_ulid, 2), Some(4));

    let bj_b = BlockJoinReader::open_from_qseg(&seg_b).expect("bj_b");
    let pb_b = bj_b.parent_bitset(0).expect("pb_b");
    assert!(queue.record_block_delete(seg_b_ulid, &pb_b, 2));

    let mut merged_live = LiveDocs::new_all_live(out_ulid, live_doc_count).expect("merged_live");
    let report = queue
        .drain_and_apply(merge_id, &remap, &mut merged_live)
        .expect("drain");
    assert_eq!(report.drained_events, 3);
    assert_eq!(report.newly_deleted, 3);

    // Zero orphaned children remain visible in merged segment!
    let merged_qseg = open_qseg_from_writer(&writer);
    let merged_bj = BlockJoinReader::open_from_qseg(&merged_qseg).expect("merged_bj");
    assert_eq!(merged_bj.child_range(0, 1), Some(0..=0));
    assert_eq!(merged_bj.child_range(0, 4), Some(2..=3));
    assert!(merged_live.is_live(0) && merged_live.is_live(1));
    assert!(merged_live.is_deleted(2) && merged_live.is_deleted(3) && merged_live.is_deleted(4));
}

#[test]
fn index_sort_flush_permutation_and_kway_sorted_merge_preserve_block_join() {
    let spec = IndexSortSpec::new(vec![IndexSortField::asc("@timestamp")]).expect("spec");

    // Verify flat permutation with missing placement.
    let flat_keys = vec![
        vec![SortKeyValue::I64(30)],
        vec![SortKeyValue::Missing],
        vec![SortKeyValue::I64(10)],
        vec![SortKeyValue::I64(20)],
    ];
    let perm = compute_doc_sort_permutation(&flat_keys, &spec).expect("perm");
    assert_eq!(perm, vec![2, 3, 0, 1]);

    // Verify Block-Join flush permutation keeps blocks contiguous and sorts by root parent key.
    let mut root_bits = FixedBitset::new_empty(5);
    root_bits.set(2); // block A: [0, 1, 2], parent key = 500
    root_bits.set(4); // block B: [3, 4], parent key = 100
    let pb = quorix_common::ParentBitset::new(root_bits.as_view());
    let bj_keys = vec![
        vec![SortKeyValue::I64(999)], // child of A (ignored!)
        vec![SortKeyValue::I64(888)], // child of A (ignored!)
        vec![SortKeyValue::I64(500)], // parent A
        vec![SortKeyValue::I64(777)], // child of B (ignored!)
        vec![SortKeyValue::I64(100)], // parent B
    ];
    let bj_perm = compute_block_join_sort_permutation(&bj_keys, &pb, &spec).expect("bj_perm");
    assert_eq!(bj_perm, vec![3, 4, 0, 1, 2]);
    let remapped_pb = remap_parent_bitset(&pb, &bj_perm);
    assert!(remapped_pb.contains(1)); // parent B moved to 1
    assert!(remapped_pb.contains(4)); // parent A moved to 4
    assert!(!remapped_pb.contains(0) && !remapped_pb.contains(2) && !remapped_pb.contains(3));

    // K-way sorted merge of two pre-sorted Block-Join segments:
    // seg1: [c0, p1 (ts=100)], [c2, c3, p4 (ts=400)]
    // seg2: [c0, p1 (ts=200)], [p2 (ts=300)]
    let seg1_ulid = ulid(0x31);
    let seg2_ulid = ulid(0x32);
    let seg1 = build_block_join_segment(
        seg1_ulid,
        &[
            BlockJoinBlock::new(0, 1).expect("s1b0"),
            BlockJoinBlock::new(2, 4).expect("s1b1"),
        ],
        &[100, 100, 400, 400, 400],
        Some(spec.clone()),
        None,
    );
    let seg2 = build_block_join_segment(
        seg2_ulid,
        &[
            BlockJoinBlock::new(0, 1).expect("s2b0"),
            BlockJoinBlock::new(2, 2).expect("s2b1"),
        ],
        &[200, 200, 300],
        Some(spec.clone()),
        None,
    );
    let keys1 = [100i64, 100, 400, 400, 400]
        .into_iter()
        .map(|t| vec![SortKeyValue::I64(t)])
        .collect::<Vec<_>>();
    let keys2 = [200i64, 200, 300]
        .into_iter()
        .map(|t| vec![SortKeyValue::I64(t)])
        .collect::<Vec<_>>();

    let out_ulid = ulid(0x3F);
    let CompactionResult::Merged { writer, .. } = compact_segments_sorted(
        &[
            MergeSegmentInput::new(seg1, LiveDocs::new_all_live(seg1_ulid, 5).expect("live1"))
                .expect("in1"),
            MergeSegmentInput::new(seg2, LiveDocs::new_all_live(seg2_ulid, 3).expect("live2"))
                .expect("in2"),
        ],
        out_ulid,
        &spec,
        &[keys1, keys2],
        &CompactionOptions::default(),
    )
    .expect("sorted merge") else {
        panic!("expected merged");
    };

    let merged_qseg = open_qseg_from_writer(&writer);
    assert!(merged_qseg.header().is_sorted());
    assert_eq!(
        IndexSortSpec::from_proto(&merged_qseg.footer().index_sort_spec).expect("footer spec"),
        spec
    );

    // Check merged timestamps are globally sorted: [100, 100, 200, 200, 300, 400, 400, 400]
    let dv_decoded = quorix_index::decode_doc_values_bytes(
        merged_qseg
            .section_bytes(SectionKind::DocValues)
            .expect("dv bytes"),
    )
    .expect("decode dv");
    let dv = DocValuesSectionReader::open(&dv_decoded).expect("dv");
    let ts_col = dv.open_numeric_column(FieldId::new(1)).expect("ts col");
    let ts_vals: Vec<i64> = (0..8)
        .map(|d| {
            ts_col
                .iter_doc_values_i64(d)
                .expect("iter i64")
                .next()
                .expect("present")
        })
        .collect();
    assert_eq!(ts_vals, vec![100, 100, 200, 200, 300, 400, 400, 400]);

    // Check merged Block-Join boundaries: parents at 1, 3, 4, 7
    let bj = BlockJoinReader::open_from_qseg(&merged_qseg).expect("merged bj");
    assert_eq!(bj.child_range(0, 1), Some(0..=0));
    assert_eq!(bj.child_range(0, 3), Some(2..=2));
    assert_eq!(bj.child_range(0, 4), None);
    assert_eq!(bj.child_range(0, 7), Some(5..=6));
}

#[test]
fn merge_drops_orphaned_children_even_if_only_parent_bit_cleared() {
    let seg_ulid = ulid(0x41);
    let seg = build_block_join_segment(
        seg_ulid,
        &[
            BlockJoinBlock::new(0, 2).expect("b0"),
            BlockJoinBlock::new(3, 4).expect("b1"),
        ],
        &[10, 10, 10, 20, 20],
        None,
        None,
    );
    // Intentionally delete ONLY parent 2 (simulating a buggy/partial .del state).
    let mut live = LiveDocs::new_all_live(seg_ulid, 5).expect("live");
    live.delete(2).expect("delete parent only");

    let CompactionResult::Merged {
        writer,
        live_doc_count,
        ..
    } = compact_segments(
        &[MergeSegmentInput::new(seg, live).expect("in")],
        ulid(0x4F),
        &CompactionOptions::default(),
    )
    .expect("compact")
    else {
        panic!("expected merged");
    };
    // Compaction MUST drop children 0 and 1 along with deleted parent 2.
    assert_eq!(live_doc_count, 2);
    let merged = open_qseg_from_writer(&writer);
    let bj = BlockJoinReader::open_from_qseg(&merged).expect("bj");
    assert_eq!(bj.child_range(0, 1), Some(0..=0));
}

#[test]
fn early_termination_and_fail_closed_security_context() {
    let _ = FieldIdRegistry::default(); // keep registry referenced if needed
    let spec = IndexSortSpec::new(vec![IndexSortField::desc("@timestamp")]).expect("spec");
    let timestamps: Vec<i64> = (0..100).rev().collect();
    let blocks = vec![
        BlockJoinBlock::new(0, 2).expect("b0"),
        BlockJoinBlock::new(3, 99).expect("b1"),
    ];
    let qseg = build_block_join_segment(ulid(0x51), &blocks, &timestamps, Some(spec), None);

    let mut live = LiveDocs::new_all_live(ulid(0x51), 100).expect("live");
    live.delete(0).expect("del 0");
    live.delete(1).expect("del 1");

    // DLS permits docs [1, 2, 4, 5, 6, 7]
    let mut dls_bits = FixedBitset::new_empty(100);
    for d in [1u32, 2, 4, 5, 6, 7] {
        dls_bits.set(d);
    }
    let provider: Arc<dyn DlsBitsetProvider> = Arc::new(StaticDlsProvider {
        allowed: Arc::new(dls_bits),
    });

    let reader = QsegSegmentReader::from_qseg(qseg, Some(Arc::new(live)), Some(provider))
        .expect("segment reader");

    // 1) Prefix-compatible early termination with unrestricted SecurityContext
    let open_sec = SecurityContext::unrestricted();
    let scan = reader
        .scan_sorted_top_k(&[IndexSortField::desc("@timestamp")], 1, 3, &open_sec)
        .expect("prefix compatible");
    assert_eq!(scan.doc_ids, vec![3, 4, 5]); // docs 0,1 are deleted; doc 2 is live index 0
    assert_eq!(scan.docs_scanned, 4); // terminated immediately at doc 5!
    assert!(scan.terminated_early);

    // 2) Incompatible sort returns None (falls back to full scan)
    assert!(
        reader
            .scan_sorted_top_k(&[IndexSortField::asc("@timestamp")], 0, 10, &open_sec)
            .is_none()
    );

    // 3) DLS active: sees only live & DLS-permitted docs [2, 4, 5, 6, 7]
    let dls_sec = SecurityContext {
        dls: DlsFilter::Predicate {
            expr_hash: 0xAA,
            raw_query_json: "{\"term\":{\"tenant\":\"a\"}}".to_owned(),
            has_user_substitution: false,
        },
        ..SecurityContext::unrestricted()
    };
    let dls_scan = reader
        .scan_sorted_top_k(&[IndexSortField::desc("@timestamp")], 0, 3, &dls_sec)
        .expect("dls scan");
    assert_eq!(dls_scan.doc_ids, vec![2, 4, 5]);
    assert!(dls_scan.terminated_early);

    let scoped_bj = reader.block_join(&dls_sec).expect("scoped bj");
    assert!(!scoped_bj.is_parent_live(0, 99)); // parent 99 denied by DLS
    assert_eq!(scoped_bj.next_live_parent(0, 4), None); // child 4's parent denied
    assert!(scoped_bj.live_children(0, 99).is_empty());
    assert!(scoped_bj.is_parent_live(0, 2)); // parent 2 live & permitted
    assert_eq!(scoped_bj.live_children(0, 2), Vec::<u32>::new()); // 0,1 deleted

    // 4) DLS active WITHOUT provider fails closed (0 visible docs)
    let no_provider_reader = reader.with_dls_provider(None);
    let closed_scan = no_provider_reader
        .scan_sorted_top_k(&[IndexSortField::desc("@timestamp")], 0, 10, &dls_sec)
        .expect("fail-closed scan");
    assert!(closed_scan.doc_ids.is_empty());
    assert_eq!(closed_scan.docs_scanned, 0);

    // 5) FLS denying sort field fails closed (returns None)
    let fls_sec = SecurityContext {
        fls: FlsPolicy::Exclude(vec!["@timestamp".to_owned()]),
        ..SecurityContext::unrestricted()
    };
    assert!(reader.index_sort_spec(&fls_sec).is_none());
    assert!(
        reader
            .scan_sorted_top_k(&[IndexSortField::desc("@timestamp")], 0, 5, &fls_sec)
            .is_none()
    );
}

#[test]
fn sort_keys_are_read_from_doc_values_and_a_sorted_merge_orders_an_unsorted_segment() {
    let spec = IndexSortSpec::new(vec![IndexSortField::asc("@timestamp")]).expect("spec");
    let seg_ulid = ulid(0x51);
    let stamps = [300i64, 100, 200];
    let seg = build_block_join_segment(
        seg_ulid,
        &[
            BlockJoinBlock::new(0, 0).expect("b0"),
            BlockJoinBlock::new(1, 1).expect("b1"),
            BlockJoinBlock::new(2, 2).expect("b2"),
        ],
        &stamps,
        None,
        None,
    );
    let plan = quorix_index::IndexSortPlan {
        spec: spec.clone(),
        modes: vec![quorix_index::IndexSortMode::Min],
    };
    let keys = quorix_index::sort_keys_from_qseg(&seg, &plan).expect("keys");
    assert_eq!(
        keys,
        stamps
            .iter()
            .map(|t| vec![SortKeyValue::I64(*t)])
            .collect::<Vec<_>>()
    );

    let CompactionResult::Merged { writer, .. } = compact_segments_sorted(
        &[MergeSegmentInput::new(
            Arc::clone(&seg),
            LiveDocs::new_all_live(seg_ulid, 3).expect("live"),
        )
        .expect("input")],
        ulid(0x5F),
        &spec,
        &[keys],
        &CompactionOptions::default(),
    )
    .expect("sorted merge") else {
        panic!("expected merged");
    };
    let merged = open_qseg_from_writer(&writer);
    let decoded = quorix_index::decode_doc_values_bytes(
        merged.section_bytes(SectionKind::DocValues).expect("dv"),
    )
    .expect("decode");
    let dv = DocValuesSectionReader::open(&decoded).expect("dv reader");
    let col = dv.open_numeric_column(FieldId::new(1)).expect("column");
    let merged_stamps: Vec<i64> = (0..3)
        .map(|d| {
            col.iter_doc_values_i64(d)
                .expect("iter")
                .next()
                .expect("value")
        })
        .collect();
    assert_eq!(merged_stamps, vec![100, 200, 300]);
}

#[test]
fn sorted_merge_with_spill_dir_matches_unsorted_positions_and_offsets() {
    use quorix_index::{
        IndexOptions, PositionOccurrence, PositionsSectionReader, PositionsSectionWriter,
        PostingInput, PostingsSectionReader, PostingsSectionWriter, TermDictSectionReader,
        TermDictSectionWriter, TermMeta,
    };

    struct DirGuard(std::path::PathBuf);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn build_text_seg(
        seg_ulid: SegmentUlid,
        stamps: &[i64],
        occs_per_doc: &[Vec<PositionOccurrence>],
    ) -> Arc<QsegReader> {
        let doc_count = stamps.len() as u32;
        let mut pw = PostingsSectionWriter::new();
        let postings: Vec<PostingInput> = (0..doc_count)
            .map(|d| PostingInput::new(d, occs_per_doc[d as usize].len() as u32, 0))
            .collect();
        let pm = pw
            .write_term_auto(&postings, true, doc_count, Default::default())
            .expect("postings");
        let mut posw = PositionsSectionWriter::new();
        let posm = posw
            .write_term(
                IndexOptions::Offsets,
                (0..doc_count).map(|d| (d, occs_per_doc[d as usize].as_slice())),
            )
            .expect("positions");
        let mut tw = TermDictSectionWriter::new();
        let mut fw = tw.begin_field(2, doc_count as u64).expect("field");
        let meta = TermMeta::from(&pm)
            .with_positions_meta(&posm)
            .expect("merge meta");
        fw.add_term(b"common", meta).expect("add term");
        fw.finish().expect("finish field");
        let (td_bytes, _) = tw.finish().expect("td bytes");
        let post_bytes = pw.finish();
        let pos_bytes = posw.finish().expect("pos bytes");

        let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv");
        dv.add_dense_i64_column(FieldId::new(1), stamps)
            .expect("ts col");
        let (dv_bytes, _) = dv.finish().expect("dv bytes");

        let mut qseg = QsegWriter::new(seg_ulid, doc_count).expect("qseg");
        qseg.add_field_infos(&FieldInfosProto {
            schema_version: 1,
            fields: vec![
                FieldInfoEntry {
                    field_id: 1,
                    name: "ts".to_owned(),
                    field_type: "long".to_owned(),
                    multi_valued: false,
                    indexed: false,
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
                    name: "body".to_owned(),
                    field_type: "text".to_owned(),
                    multi_valued: false,
                    indexed: true,
                    doc_values: false,
                    stored: false,
                    norms: false,
                    has_positions: true,
                    has_offsets: true,
                    analyzer: None,
                    similarity: None,
                },
            ],
        })
        .expect("fi");
        qseg.add_section(SectionKind::TermDictFst, td_bytes)
            .expect("add td");
        qseg.add_section(SectionKind::Postings, post_bytes)
            .expect("add post");
        qseg.add_section(SectionKind::PositionsOffsets, pos_bytes)
            .expect("add pos");
        qseg.add_section(SectionKind::DocValues, dv_bytes)
            .expect("add dv");
        open_qseg_from_writer(&qseg)
    }

    fn extract_by_ts(qseg: &QsegReader) -> Vec<(i64, Vec<PositionOccurrence>)> {
        let dv = DocValuesSectionReader::open(qseg.section_bytes(SectionKind::DocValues).unwrap())
            .unwrap();
        let col = dv.open_numeric_column(FieldId::new(1)).unwrap();
        let td = TermDictSectionReader::open(qseg.section_bytes(SectionKind::TermDictFst).unwrap())
            .unwrap();
        let meta = td
            .field(2)
            .unwrap()
            .unwrap()
            .seek_exact(b"common")
            .unwrap()
            .unwrap();
        let pr = PostingsSectionReader::new(qseg.section_bytes(SectionKind::Postings).unwrap());
        let posr = PositionsSectionReader::open(
            qseg.section_bytes(SectionKind::PositionsOffsets).unwrap(),
        )
        .unwrap();
        let mut cursor = pr.open_term_cursor(meta.to_term_posting_meta()).unwrap();
        let mut pos_stream = posr.open_term(&meta.to_term_positions_meta()).unwrap();
        let mut out = Vec::new();
        let mut scratch = Vec::new();
        loop {
            let doc = cursor.next_doc();
            if doc == quorix_index::NO_MORE_DOCS {
                break;
            }
            pos_stream
                .collect_doc_occurrences(cursor.freq(), &mut scratch)
                .unwrap();
            let ts = col.iter_doc_values_i64(doc).unwrap().next().unwrap();
            out.push((ts, scratch.clone()));
        }
        out.sort_by_key(|(ts, _)| *ts);
        out
    }

    let s1 = build_text_seg(
        ulid(0x71),
        &[40, 10, 30],
        &[
            vec![PositionOccurrence::with_offsets(0, 0, 6)],
            vec![
                PositionOccurrence::with_offsets(1, 2, 8),
                PositionOccurrence::with_offsets(4, 15, 21),
            ],
            vec![PositionOccurrence::with_offsets(0, 1, 7)],
        ],
    );
    let s2 = build_text_seg(
        ulid(0x72),
        &[20, 50],
        &[
            vec![
                PositionOccurrence::with_offsets(2, 5, 11),
                PositionOccurrence::with_offsets(5, 20, 26),
            ],
            vec![PositionOccurrence::with_offsets(3, 9, 15)],
        ],
    );
    let keys1: Vec<Vec<SortKeyValue>> = [40i64, 10, 30]
        .into_iter()
        .map(|t| vec![SortKeyValue::I64(t)])
        .collect();
    let keys2: Vec<Vec<SortKeyValue>> = [20i64, 50]
        .into_iter()
        .map(|t| vec![SortKeyValue::I64(t)])
        .collect();
    let inputs = [
        MergeSegmentInput::new(s1, LiveDocs::new_all_live(ulid(0x71), 3).unwrap()).unwrap(),
        MergeSegmentInput::new(s2, LiveDocs::new_all_live(ulid(0x72), 2).unwrap()).unwrap(),
    ];

    let unsorted = compact_segments(&inputs, ulid(0x7A), &CompactionOptions::default()).unwrap();
    let CompactionResult::Merged {
        writer: unsorted_w, ..
    } = unsorted
    else {
        panic!("expected merged");
    };
    let unsorted_qseg = open_qseg_from_writer(&unsorted_w);

    let dir = std::env::temp_dir().join(format!("quorix-sorted-merge-it-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let _tmp = DirGuard(dir.clone());
    let spec = IndexSortSpec::new(vec![IndexSortField::asc("ts")]).unwrap();
    let opts = CompactionOptions {
        spill_dir: Some(dir),
        ..CompactionOptions::default()
    };
    let sorted =
        compact_segments_sorted(&inputs, ulid(0x7B), &spec, &[keys1, keys2], &opts).unwrap();
    let CompactionResult::Merged {
        writer: sorted_w, ..
    } = sorted
    else {
        panic!("expected merged");
    };
    let sorted_qseg = open_qseg_from_writer(&sorted_w);

    assert_eq!(extract_by_ts(&sorted_qseg), extract_by_ts(&unsorted_qseg));
}
