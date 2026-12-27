//! Integration tests for `.del` tombstones, `MergeDeleteQueue`, `TieredMergePolicy`,
//! multi-section `.qseg` compaction parity, all-deleted drops, and concurrent delete/merge
//! stress on `PoolKind::Merge`.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks), Miri-compatible.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use quorix_common::{
    BitsetView, EffectiveLiveDocs, FieldId, FixedBitset, PrimaryTerm, QuorixError, QuorixRng,
    SecurityContext, SegmentUlid, SeqNo, SimRng, ThreadPoolRegistry,
};
use quorix_index::{
    BkdFieldBuilder, BkdKeyKind, BkdRangeQuery, BkdSectionReader, BkdSectionWriter,
    CompactionOptions, CompactionResult, ConcurrencyCheck, DEL_DENSE_ALIGN_BYTES,
    DEL_FORMAT_VERSION, DEL_HEADER_LEN, DEL_MAGIC, DEL_TRAILER_LEN, DELETED_DOC_ID,
    DelAwareSegmentVerifier, DelEncoding, DelError, DelHeader, DeleteApplyOutcome,
    DenseBitsetConfig, DocIdRemap, DocOpType, DocValuesSectionReader, DocValuesSectionWriter,
    DocumentId, DwptBuffer, DwptDocument, DwptFieldValue, FieldBm25Stats, FieldInfoEntry,
    FieldInfosProto, FieldMinMaxStats, IdEntry, IdPrimaryIndexReader, IdPrimaryIndexWriter,
    IndexOptions, LiveDocs, MergeDeleteQueue, MergePoolHandle, MergeSegmentInput, NO_MORE_DOCS,
    NormsReader, NormsWriter, PositionOccurrence, PositionsSectionReader, PositionsSectionWriter,
    PostingInput, PostingsSectionReader, PostingsSectionWriter, QsegReader, QsegWriter,
    SectionKind, SegmentMergeInfo, ShardMergeCoordinator, StoredCompressionCodec,
    StoredFieldsConfig, StoredFieldsReader, StoredFieldsWriter, TERM_FLAG_HAS_FREQS,
    TERM_FLAG_HAS_OFFSETS, TERM_FLAG_HAS_POSITIONS, TermDictSectionReader, TermDictSectionWriter,
    TermMeta, TieredMergeConfig, TieredMergePolicy, compact_segments, compact_segments_on_pool,
    del_filename, del_temp_filename, dense_payload_bytes, encode_norms_section,
    encode_stored_fields_section, parse_del_filename, qseg_filename, select_del_encoding,
};
use quorix_storage::{
    AlignedBufPool, CommitMeta, MmapSlice, NoPinnedSegments, OpenFlags, PAGE_SIZE, RandomReadWrite,
    SegmentFileRef, ShardCommitManager, SimStorageIo, StorageIo, SyncMode, WalReplayOptions,
    crc32c, recover_shard,
};
use roaring::RoaringBitmap;
use xxhash_rust::xxh3::xxh3_64;

fn new_rt() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("tokio current_thread runtime")
}

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

fn seq_no(v: u64) -> SeqNo {
    SeqNo::new(v).expect("valid SeqNo")
}

async fn write_file_bytes(
    io: &SimStorageIo,
    buf_pool: &Arc<AlignedBufPool>,
    path: &std::path::Path,
    bytes: &[u8],
) {
    let file = io
        .open_buffered(path, OpenFlags::create_truncate())
        .await
        .expect("open buffered for write");
    let mut offset = 0usize;
    while offset < bytes.len() {
        let mut buf = buf_pool.acquire(PAGE_SIZE);
        let take = (bytes.len() - offset).min(buf.cap());
        buf.copy_from_slice(&bytes[offset..offset + take]);
        let is_last = offset + take == bytes.len();
        let sync = if is_last {
            SyncMode::Dsync
        } else {
            SyncMode::None
        };
        let (res, returned) = file.write_at(offset as u64, buf, sync).await;
        drop(returned);
        let written = res.expect("write_at succeeds");
        assert_eq!(written, take);
        offset += written;
    }
    drop(file);
}

fn make_minimal_qseg(
    ulid: SegmentUlid,
    id_prefix: &str,
    doc_count: u32,
) -> (Vec<u8>, SegmentFileRef) {
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("new qseg writer");
    let mut id_writer = IdPrimaryIndexWriter::new();

    #[cfg(not(miri))]
    let (mut sf, mut td, mut postings, mut all_postings) = (
        StoredFieldsWriter::new(
            StoredFieldsConfig::default()
                .with_compression(StoredCompressionCodec::Lz4)
                .with_target_block_bytes(256),
        )
        .expect("stored fields writer"),
        TermDictSectionWriter::new(),
        PostingsSectionWriter::new(),
        Vec::with_capacity(doc_count as usize),
    );

    for d in 0..doc_count {
        let id = format!("{id_prefix}-{d:05}");
        #[cfg(not(miri))]
        {
            let src = format!(r#"{{"id":"{id}","seg":"{id_prefix}","doc":{d}}}"#);
            sf.append_raw_utf8(src.as_bytes()).expect("append source");
            all_postings.push(PostingInput::new(d, 1, 0));
        }
        id_writer
            .add(
                id,
                IdEntry::new(d, 1, seq_no(u64::from(d)), PrimaryTerm::new(1)).expect("id entry"),
            )
            .expect("add id");
    }

    #[cfg(not(miri))]
    {
        if doc_count > 0 {
            let pmeta = postings
                .write_term(&all_postings, true)
                .expect("write postings");
            td.write_field(
                1,
                u64::from(doc_count),
                std::iter::once((id_prefix.as_bytes(), TermMeta::from(&pmeta))),
            )
            .expect("write term dict");
            qseg.add_section(SectionKind::TermDictFst, td.finish().expect("td finish").0)
                .expect("add td");
            qseg.add_section(SectionKind::Postings, postings.finish())
                .expect("add postings");
        }

        let sf_bytes = sf.finish().expect("sf finish");
        qseg.add_section(SectionKind::StoredFields, sf_bytes)
            .expect("add sf");
        qseg.add_field_infos(&FieldInfosProto {
            fields: vec![FieldInfoEntry {
                field_id: 1,
                name: "tag".to_owned(),
                field_type: "keyword".to_owned(),
                indexed: true,
                doc_values: false,
                stored: true,
                multi_valued: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            }],
            schema_version: 1,
        })
        .expect("add field infos");
    }

    id_writer.write_to_qseg(&mut qseg).expect("write id index");

    let (bytes, summary) = qseg.into_bytes().expect("finish qseg");
    let seg_ref = summary.to_segment_file_ref();
    (bytes, seg_ref)
}

fn recompute_del_checksums(bytes: &mut [u8]) {
    let crc = crc32c(&bytes[0..DEL_HEADER_LEN - 4]);
    bytes[DEL_HEADER_LEN - 4..DEL_HEADER_LEN].copy_from_slice(&crc.to_le_bytes());
    let payload_end = bytes.len() - DEL_TRAILER_LEN;
    let hash = xxh3_64(&bytes[0..payload_end]);
    bytes[payload_end..].copy_from_slice(&hash.to_le_bytes());
}

fn make_merge_pool(threads: usize) -> (Arc<ThreadPoolRegistry>, MergePoolHandle) {
    let cores = if cfg!(miri) { 1 } else { threads.max(2) };
    let registry = Arc::new(ThreadPoolRegistry::with_default_for_cores(cores).expect("registry"));
    let pool = MergePoolHandle::from_registry(Arc::clone(&registry));
    (registry, pool)
}

#[test]
fn del_filename_format_and_strict_parser() {
    let ulid = ulid_from_seed(42);
    let fname = del_filename(ulid, 0x0123_4567_89ab_cdef);
    assert!(fname.starts_with("seg_"));
    assert!(fname.ends_with("_0123456789abcdef.del"));
    assert_eq!(
        parse_del_filename(&fname),
        Some((ulid, 0x0123_4567_89ab_cdef))
    );

    let tmp = del_temp_filename(ulid, 7);
    assert_eq!(tmp, format!("{}.tmp", del_filename(ulid, 7)));
    assert_eq!(parse_del_filename(&tmp), None);

    let ulid_str = ulid.to_string();
    assert_eq!(
        parse_del_filename(&format!(
            "seg_{}_0000000000000001.del",
            ulid_str.to_ascii_lowercase()
        )),
        None
    );
    assert_eq!(
        parse_del_filename(&format!("seg_{ulid_str}_00000000000000AB.del")),
        None
    );
    for bad in ['O', 'I', 'L', 'o', 'i', 'l', 'U', 'u'] {
        let mut chars: Vec<char> = ulid_str.chars().collect();
        chars[5] = bad;
        let bad_ulid: String = chars.into_iter().collect();
        assert_eq!(
            parse_del_filename(&format!("seg_{bad_ulid}_0000000000000001.del")),
            None,
            "alias char {bad:?} must be rejected"
        );
    }
    assert_eq!(
        parse_del_filename(&format!("bad_{ulid_str}_0000000000000001.del")),
        None
    );
    assert_eq!(
        parse_del_filename(&format!("seg_{ulid_str}_0000000000000001.qseg")),
        None
    );
    assert_eq!(
        parse_del_filename(&format!("seg_{ulid_str}_000000000000001.del")),
        None
    );
    assert_eq!(
        parse_del_filename(&format!("seg_{ulid_str}_00000000000000001.del")),
        None
    );
    assert_eq!(
        parse_del_filename(&format!("seg_{}_0000000000000001.del", &ulid_str[..25])),
        None
    );
    assert_eq!(parse_del_filename(""), None);
}

#[test]
fn live_docs_sparse_dense_5pct_boundary_and_storage_roundtrip() {
    let cases: &[(u32, u32, DelEncoding)] = &[
        (0, 0, DelEncoding::DenseBitset64B),
        (20, 0, DelEncoding::SparseRoaring),
        (20, 1, DelEncoding::DenseBitset64B),
        (21, 1, DelEncoding::SparseRoaring),
        (21, 2, DelEncoding::DenseBitset64B),
        (63, 3, DelEncoding::SparseRoaring),
        (63, 4, DelEncoding::DenseBitset64B),
        (65, 3, DelEncoding::SparseRoaring),
        (65, 4, DelEncoding::DenseBitset64B),
        (100, 4, DelEncoding::SparseRoaring),
        (100, 5, DelEncoding::DenseBitset64B),
        (513, 25, DelEncoding::SparseRoaring),
        (513, 26, DelEncoding::DenseBitset64B),
    ];

    let rt = new_rt();
    let io = SimStorageIo::new();
    let buf_pool = AlignedBufPool::new();
    let shard_dir = PathBuf::from("/shard_del_boundary");
    io.create_dir_all(&shard_dir).expect("create dir");

    for &(doc_count, deleted_count, expected_enc) in cases {
        assert_eq!(
            select_del_encoding(doc_count, deleted_count),
            expected_enc,
            "encoding mismatch for doc_count={doc_count}, deleted_count={deleted_count}"
        );
        let ulid = ulid_from_seed(u64::from(doc_count) * 1000 + u64::from(deleted_count) + 1);
        let mut ld = LiveDocs::new_all_live(ulid, doc_count).expect("new_all_live");
        assert!(ld.live_bitset().is_none(), "all-live returns None view");
        for d in 0..deleted_count {
            assert!(ld.delete(d).expect("delete doc"));
            assert!(!ld.delete(d).expect("idempotent delete"));
        }
        assert_eq!(ld.deleted_count(), deleted_count);
        assert_eq!(ld.live_doc_count(), doc_count - deleted_count);
        assert_eq!(ld.live_bitset().is_some(), deleted_count > 0);

        let eff = EffectiveLiveDocs::from_parts(doc_count, ld.live_bitset(), None);
        for d in 0..doc_count {
            assert_eq!(eff.is_live(d), d >= deleted_count);
        }

        let del_gen = u64::from(deleted_count) + 1;
        ld.set_del_gen(del_gen);
        let (encoded, hdr) = ld.encode_bytes().expect("encode");
        assert_eq!(hdr.encoding_kind().expect("encoding"), expected_enc);
        if expected_enc == DelEncoding::DenseBitset64B {
            let expected_payload = dense_payload_bytes(doc_count);
            assert_eq!(expected_payload % DEL_DENSE_ALIGN_BYTES, 0);
            assert_eq!(hdr.payload_len as usize, expected_payload);
            assert_eq!(
                encoded.len(),
                DEL_HEADER_LEN + expected_payload + DEL_TRAILER_LEN
            );
        }

        let (decoded, dec_hdr) =
            LiveDocs::decode_bytes_for_segment(&encoded, ulid, doc_count, Some(del_gen))
                .expect("decode_bytes_for_segment");
        assert_eq!(dec_hdr, hdr);
        assert_eq!(decoded.live_doc_count(), doc_count - deleted_count);
        assert_eq!(decoded.deleted_count(), deleted_count);
        for d in 0..doc_count {
            assert_eq!(decoded.is_live(d), d >= deleted_count);
        }

        let summary = rt
            .block_on(ld.write_to_storage(&io, &buf_pool, &shard_dir))
            .expect("write_to_storage");
        let (reloaded, reloaded_hdr) = rt
            .block_on(LiveDocs::read_from_storage(&io, &buf_pool, &summary.path))
            .expect("read_from_storage");
        assert_eq!(reloaded_hdr, hdr);
        assert_eq!(reloaded.live_doc_count(), ld.live_doc_count());
    }
    assert_eq!(buf_pool.stats().checked_out, 0);
}

#[test]
fn del_decode_rejects_all_corruption_classes() {
    let ulid = ulid_from_seed(99);
    let mut sparse = LiveDocs::new_all_live(ulid, 100).expect("sparse live docs");
    sparse.set_del_gen(3);
    sparse.delete(1).expect("del 1");
    sparse.delete(50).expect("del 50");
    let (sparse_bytes, _) = sparse.encode_bytes().expect("encode sparse");

    let mut dense = LiveDocs::new_all_live(ulid, 65).expect("dense live docs");
    dense.set_del_gen(9);
    for d in [0, 3, 17, 63, 64] {
        dense.delete(d).expect("del");
    }
    let (dense_bytes, _) = dense.encode_bytes().expect("encode dense");

    // 1. Truncated & trailing bytes.
    assert!(matches!(
        LiveDocs::decode_bytes(&sparse_bytes[..10]),
        Err(DelError::Truncated { .. })
    ));
    let mut trailing = sparse_bytes.clone();
    trailing.push(0xAA);
    assert!(matches!(
        LiveDocs::decode_bytes(&trailing),
        Err(DelError::TrailingBytes { .. })
    ));

    // 2. Bad magic.
    let mut bad_magic = sparse_bytes.clone();
    bad_magic[0..4].copy_from_slice(b"NOPE");
    recompute_del_checksums(&mut bad_magic);
    assert!(matches!(
        LiveDocs::decode_bytes(&bad_magic),
        Err(DelError::BadMagic { .. })
    ));

    // 3. Bad version.
    let mut bad_ver = sparse_bytes.clone();
    bad_ver[4..6].copy_from_slice(&(DEL_FORMAT_VERSION + 1).to_le_bytes());
    recompute_del_checksums(&mut bad_ver);
    assert!(matches!(
        LiveDocs::decode_bytes(&bad_ver),
        Err(DelError::UnsupportedVersion { .. })
    ));

    // 4. Bad encoding.
    let mut bad_enc = sparse_bytes.clone();
    bad_enc[6] = 9;
    recompute_del_checksums(&mut bad_enc);
    assert!(matches!(
        LiveDocs::decode_bytes(&bad_enc),
        Err(DelError::UnsupportedEncoding { encoding: 9 })
    ));

    // 5. Non-zero flags & non-zero reserved.
    let mut bad_flags = sparse_bytes.clone();
    bad_flags[7] = 1;
    recompute_del_checksums(&mut bad_flags);
    assert!(matches!(
        LiveDocs::decode_bytes(&bad_flags),
        Err(DelError::NonZeroFlags { flags: 1 })
    ));

    let mut bad_res = sparse_bytes.clone();
    bad_res[52] = 0xFF;
    recompute_del_checksums(&mut bad_res);
    assert!(matches!(
        LiveDocs::decode_bytes(&bad_res),
        Err(DelError::NonZeroReserved)
    ));

    // 6. Bad header CRC32C & bad trailer XXH3-64.
    let mut bad_crc = sparse_bytes.clone();
    bad_crc[60] ^= 0x01;
    assert!(matches!(
        LiveDocs::decode_bytes(&bad_crc),
        Err(DelError::HeaderCrcMismatch { .. })
    ));

    let mut bad_xxh = sparse_bytes.clone();
    let last = bad_xxh.len() - 1;
    bad_xxh[last] ^= 0x01;
    assert!(matches!(
        LiveDocs::decode_bytes(&bad_xxh),
        Err(DelError::TrailerChecksumMismatch { .. })
    ));

    // 7. doc_count > i32::MAX and deleted_count > doc_count.
    let mut bad_doc_cnt = sparse_bytes.clone();
    bad_doc_cnt[32..36].copy_from_slice(&(i32::MAX as u32 + 1).to_le_bytes());
    recompute_del_checksums(&mut bad_doc_cnt);
    assert!(matches!(
        LiveDocs::decode_bytes(&bad_doc_cnt),
        Err(DelError::CorruptDocCount { .. })
    ));

    let mut bad_del_cnt = sparse_bytes.clone();
    bad_del_cnt[36..40].copy_from_slice(&101u32.to_le_bytes());
    recompute_del_checksums(&mut bad_del_cnt);
    assert!(matches!(
        LiveDocs::decode_bytes(&bad_del_cnt),
        Err(DelError::DeletedCountExceedsDocCount { .. })
    ));

    // 8. Roaring out-of-bounds, count mismatch, and trailing bytes inside payload.
    let mut oob_bm = RoaringBitmap::new();
    oob_bm.insert(1);
    oob_bm.insert(100);
    let mut oob_payload = Vec::new();
    oob_bm.serialize_into(&mut oob_payload).expect("serialize");
    let hdr = DelHeader::new(
        ulid,
        3,
        100,
        2,
        DelEncoding::SparseRoaring,
        oob_payload.len() as u64,
    )
    .expect("hdr");
    let mut oob_file = hdr.to_le_bytes().to_vec();
    oob_file.extend_from_slice(&oob_payload);
    oob_file.extend_from_slice(&0u64.to_le_bytes());
    recompute_del_checksums(&mut oob_file);
    assert!(matches!(
        LiveDocs::decode_bytes(&oob_file),
        Err(DelError::RoaringDocIdOutOfRange {
            doc_id: 100,
            doc_count: 100
        })
    ));

    let mut mismatch_bm = RoaringBitmap::new();
    mismatch_bm.insert(1);
    let mut mm_payload = Vec::new();
    mismatch_bm
        .serialize_into(&mut mm_payload)
        .expect("serialize");
    let hdr_mm = DelHeader::new(
        ulid,
        3,
        100,
        2,
        DelEncoding::SparseRoaring,
        mm_payload.len() as u64,
    )
    .expect("hdr");
    let mut mm_file = hdr_mm.to_le_bytes().to_vec();
    mm_file.extend_from_slice(&mm_payload);
    mm_file.extend_from_slice(&0u64.to_le_bytes());
    recompute_del_checksums(&mut mm_file);
    assert!(matches!(
        LiveDocs::decode_bytes(&mm_file),
        Err(DelError::DeletedCountMismatch {
            expected: 2,
            actual: 1
        })
    ));

    let mut roaring_trail = mm_payload.clone();
    roaring_trail.push(0x00);
    let hdr_rt = DelHeader::new(
        ulid,
        3,
        100,
        1,
        DelEncoding::SparseRoaring,
        roaring_trail.len() as u64,
    )
    .expect("hdr");
    let mut rt_file = hdr_rt.to_le_bytes().to_vec();
    rt_file.extend_from_slice(&roaring_trail);
    rt_file.extend_from_slice(&0u64.to_le_bytes());
    recompute_del_checksums(&mut rt_file);
    assert!(matches!(
        LiveDocs::decode_bytes(&rt_file),
        Err(DelError::CorruptRoaringPayload { .. })
    ));

    // 9. Dense non-zero tail bits, non-zero padding word, and popcount mismatch.
    let mut bad_tail = dense_bytes.clone();
    bad_tail[DEL_HEADER_LEN + 8] |= 0x02;
    recompute_del_checksums(&mut bad_tail);
    assert!(matches!(
        LiveDocs::decode_bytes(&bad_tail),
        Err(DelError::NonZeroTailBits { .. })
    ));

    let mut bad_pad = dense_bytes.clone();
    bad_pad[DEL_HEADER_LEN + 16] |= 0x01;
    recompute_del_checksums(&mut bad_pad);
    assert!(matches!(
        LiveDocs::decode_bytes(&bad_pad),
        Err(DelError::NonZeroPaddingWord { .. })
    ));

    let mut bad_pop = dense_bytes.clone();
    bad_pop[DEL_HEADER_LEN + 1] |= 1 << 2;
    recompute_del_checksums(&mut bad_pop);
    assert!(matches!(
        LiveDocs::decode_bytes(&bad_pop),
        Err(DelError::DeletedCountMismatch {
            expected: 5,
            actual: 6
        })
    ));

    // 10. Segment metadata mismatch on decode_bytes_for_segment.
    assert!(matches!(
        LiveDocs::decode_bytes_for_segment(&sparse_bytes, ulid_from_seed(100), 100, Some(3)),
        Err(DelError::MetadataMismatch {
            field: "segment_ulid",
            ..
        })
    ));
    assert!(matches!(
        LiveDocs::decode_bytes_for_segment(&sparse_bytes, ulid, 99, Some(3)),
        Err(DelError::MetadataMismatch {
            field: "doc_count",
            ..
        })
    ));
    assert!(matches!(
        LiveDocs::decode_bytes_for_segment(&sparse_bytes, ulid, 100, Some(4)),
        Err(DelError::MetadataMismatch {
            field: "del_gen",
            ..
        })
    ));

    assert_eq!(DEL_MAGIC, *b"QDEL");
}

#[test]
fn tiered_merge_policy_rules_active_exclusion_and_doc_cap() {
    assert!(
        TieredMergePolicy::new(TieredMergeConfig::default().with_max_merge_at_once(1)).is_err()
    );
    assert!(
        TieredMergePolicy::new(TieredMergeConfig::default().with_segments_per_tier(1.5)).is_err()
    );
    assert!(
        TieredMergePolicy::new(TieredMergeConfig::default().with_floor_segment_bytes(0)).is_err()
    );
    assert!(
        TieredMergePolicy::new(TieredMergeConfig::default().with_deletes_pct_allowed(0.0)).is_err()
    );
    assert!(
        TieredMergePolicy::new(
            TieredMergeConfig::default().with_max_merged_doc_count(i32::MAX as u32 + 1)
        )
        .is_err()
    );

    let cfg = TieredMergeConfig::default()
        .with_max_merge_at_once(4)
        .with_segments_per_tier(3.0)
        .with_floor_segment_bytes(1024)
        .with_max_merged_segment_bytes(1024 * 1024);
    let policy = TieredMergePolicy::new(cfg).expect("policy");
    let segs: Vec<SegmentMergeInfo> = (0..10u64)
        .map(|i| SegmentMergeInfo {
            segment_ulid: ulid_from_seed(i + 1),
            size_bytes: 2048 + (i % 3) * 256,
            doc_count: 100,
            deleted_count: if i < 2 { 40 } else { 5 },
        })
        .collect();
    let merges_a = policy
        .find_merges(&segs, &BTreeSet::new())
        .expect("find_merges a");
    let merges_b = policy
        .find_merges(&segs, &BTreeSet::new())
        .expect("find_merges b");
    assert!(!merges_a.is_empty());
    assert_eq!(
        merges_a.len(),
        merges_b.len(),
        "policy must return deterministic candidate count"
    );
    for (a, b) in merges_a.iter().zip(merges_b.iter()) {
        assert_eq!(a.segments, b.segments, "policy must be deterministic");
        assert_eq!(a.estimated_merged_bytes, b.estimated_merged_bytes);
        assert_eq!(a.estimated_merged_docs, b.estimated_merged_docs);
        assert_eq!(a.reclaimed_deletes, b.reclaimed_deletes);
        assert!(
            (a.score - b.score).abs() <= 1e-12,
            "policy score drifted beyond ULP tolerance: {} vs {}",
            a.score,
            b.score
        );
    }

    let mut seen = BTreeSet::new();
    for m in &merges_a {
        assert!(m.segments.len() >= 2 && m.segments.len() <= 4);
        for &u in &m.segments {
            assert!(seen.insert(u), "merge candidates must be non-overlapping");
        }
    }

    let queue = MergeDeleteQueue::new();
    let active_pair = [segs[0].segment_ulid, segs[1].segment_ulid];
    let _mid = queue.register_merge(&active_pair).expect("register");
    let merges_filtered = policy
        .find_merges_with_queue(&segs, &queue)
        .expect("filtered");
    for m in &merges_filtered {
        for &u in &m.segments {
            assert!(
                !active_pair.contains(&u),
                "active merge segment must be excluded"
            );
        }
    }

    let cap_policy = TieredMergePolicy::new(
        TieredMergeConfig::default()
            .with_max_merge_at_once(4)
            .with_segments_per_tier(2.0)
            .with_floor_segment_bytes(1024)
            .with_max_merged_segment_bytes(100 * 1024 * 1024 * 1024)
            .with_max_merged_doc_count(i32::MAX as u32),
    )
    .expect("cap policy");
    let giant_segs = vec![
        SegmentMergeInfo {
            segment_ulid: ulid_from_seed(101),
            size_bytes: 100 * 1024 * 1024,
            doc_count: 1_200_000_000,
            deleted_count: 0,
        },
        SegmentMergeInfo {
            segment_ulid: ulid_from_seed(102),
            size_bytes: 100 * 1024 * 1024,
            doc_count: 1_200_000_000,
            deleted_count: 0,
        },
        SegmentMergeInfo {
            segment_ulid: ulid_from_seed(103),
            size_bytes: 100 * 1024 * 1024,
            doc_count: 100_000_000,
            deleted_count: 0,
        },
    ];
    for m in cap_policy
        .find_merges(&giant_segs, &BTreeSet::new())
        .expect("cap merges")
    {
        assert!(m.estimated_merged_docs <= i32::MAX as u32);
    }

    let dead_seg = SegmentMergeInfo {
        segment_ulid: ulid_from_seed(200),
        size_bytes: 4096,
        doc_count: 50,
        deleted_count: 50,
    };
    let drop_merges = policy
        .find_merges(&[dead_seg], &BTreeSet::new())
        .expect("drop merge");
    assert_eq!(drop_merges.len(), 1);
    assert_eq!(drop_merges[0].segments, vec![dead_seg.segment_ulid]);
    assert_eq!(drop_merges[0].estimated_merged_docs, 0);
    assert_eq!(drop_merges[0].reclaimed_deletes, 50);

    let del_policy = TieredMergePolicy::new(
        TieredMergeConfig::default()
            .with_max_merge_at_once(5)
            .with_segments_per_tier(10.0)
            .with_deletes_pct_allowed(20.0)
            .with_reclaim_deletes_weight(2.0),
    )
    .expect("del policy");
    let del_segs = vec![
        SegmentMergeInfo {
            segment_ulid: ulid_from_seed(301),
            size_bytes: 10_000,
            doc_count: 100,
            deleted_count: 45,
        },
        SegmentMergeInfo {
            segment_ulid: ulid_from_seed(302),
            size_bytes: 10_000,
            doc_count: 100,
            deleted_count: 45,
        },
    ];
    let del_merges = del_policy
        .find_merges(&del_segs, &BTreeSet::new())
        .expect("del merges");
    assert!(!del_merges.is_empty());
    let total_reclaimed: u64 = del_merges.iter().map(|m| m.reclaimed_deletes).sum();
    assert_eq!(total_reclaimed, 90);
}

#[test]
fn merge_delete_queue_rejects_double_merge_and_aborts_cleanly() {
    let u1 = ulid_from_seed(10);
    let u2 = ulid_from_seed(11);
    let u3 = ulid_from_seed(12);
    let out = ulid_from_seed(13);

    let queue = MergeDeleteQueue::new();
    let m1 = queue.register_merge(&[u1, u2]).expect("register m1");
    assert!(queue.is_segment_merging(u1));
    assert!(queue.is_segment_merging(u2));
    assert!(!queue.is_segment_merging(u3));

    let err = queue
        .register_merge(&[u2, u3])
        .expect_err("overlap must fail");
    assert!(matches!(err, QuorixError::IllegalArgument { .. }));
    assert!(!queue.is_segment_merging(u3));

    assert!(queue.record_delete(u1, 1));
    assert!(queue.record_delete(u2, 0));
    assert!(!queue.record_delete(u3, 0));
    assert_eq!(queue.pending_delete_count(m1), Some(2));

    assert_eq!(queue.abort_merge(m1).expect("abort"), 2);
    assert!(!queue.is_segment_merging(u1));
    assert!(!queue.is_segment_merging(u2));
    assert_eq!(queue.stats().total_aborted_merges, 1);

    let m2 = queue.register_merge(&[u1, u2]).expect("register m2");
    assert!(queue.record_delete(u1, 0));
    assert!(queue.record_delete(u1, 2));
    let remap = DocIdRemap::new(
        out,
        2,
        vec![
            (u1, vec![0, 1, DELETED_DOC_ID]),
            (u2, vec![DELETED_DOC_ID, DELETED_DOC_ID]),
        ],
    )
    .expect("remap");
    let mut merged_ld = LiveDocs::new_all_live(out, 2).expect("merged_ld");
    let report = queue
        .drain_and_apply(m2, &remap, &mut merged_ld)
        .expect("drain");
    assert_eq!(report.drained_events, 2);
    assert_eq!(report.newly_deleted, 1);
    assert_eq!(report.already_dropped_during_compaction, 1);
    assert!(merged_ld.is_deleted(0));
    assert!(merged_ld.is_live(1));
    assert_eq!(queue.stats().total_committed_merges, 1);
    assert_eq!(queue.stats().total_applied_deletes, 1);
}

#[test]
fn merge_multi_section_compaction_parity_all_formats() {
    let seg_a_ulid = ulid_from_seed(501);
    let seg_b_ulid = ulid_from_seed(502);
    let seg_c_ulid = ulid_from_seed(503);
    let out_ulid = ulid_from_seed(599);

    let seg_a_docs = 6u32;
    let mut qa = QsegWriter::new(seg_a_ulid, seg_a_docs).expect("qa");
    let mut td_a = TermDictSectionWriter::new();
    let mut post_a = PostingsSectionWriter::new();
    let mut pos_a = PositionsSectionWriter::new();
    let dense_cfg = DenseBitsetConfig {
        chunk_min_docs: 2,
        min_doc_freq: 3,
        min_segment_density: 0.0,
    };

    let alpha_posts = [
        PostingInput::new(0, 2, 0),
        PostingInput::new(1, 1, 0),
        PostingInput::new(4, 1, 0),
    ];
    let alpha_pmeta = post_a
        .write_term_auto(&alpha_posts, true, seg_a_docs, dense_cfg)
        .expect("alpha post");
    let alpha_pos = pos_a
        .write_term(
            IndexOptions::Offsets,
            [
                (
                    0,
                    [
                        PositionOccurrence {
                            position: 0,
                            start_utf16: Some(0),
                            end_utf16: Some(5),
                        },
                        PositionOccurrence {
                            position: 3,
                            start_utf16: Some(12),
                            end_utf16: Some(17),
                        },
                    ]
                    .as_slice(),
                ),
                (
                    1,
                    [PositionOccurrence {
                        position: 1,
                        start_utf16: Some(4),
                        end_utf16: Some(9),
                    }]
                    .as_slice(),
                ),
                (
                    4,
                    [PositionOccurrence {
                        position: 2,
                        start_utf16: Some(8),
                        end_utf16: Some(13),
                    }]
                    .as_slice(),
                ),
            ],
        )
        .expect("alpha pos");
    let alpha_meta = TermMeta::from(&alpha_pmeta)
        .with_positions_meta(&alpha_pos)
        .expect("alpha meta");

    let common_posts_a: Vec<PostingInput> = (0..seg_a_docs)
        .map(|d| PostingInput::new(d, 1, 0))
        .collect();
    let common_pmeta_a = post_a
        .write_term_auto(&common_posts_a, true, seg_a_docs, dense_cfg)
        .expect("common post a");
    let common_occ_a: Vec<(u32, Vec<PositionOccurrence>)> = (0..seg_a_docs)
        .map(|d| {
            (
                d,
                vec![PositionOccurrence {
                    position: 5,
                    start_utf16: Some(20),
                    end_utf16: Some(26),
                }],
            )
        })
        .collect();
    let common_pos_a = pos_a
        .write_term(
            IndexOptions::Offsets,
            common_occ_a.iter().map(|(d, v)| (*d, v.as_slice())),
        )
        .expect("common pos a");
    let common_meta_a = TermMeta::from(&common_pmeta_a)
        .with_positions_meta(&common_pos_a)
        .expect("common meta a");

    td_a.write_field(
        1,
        u64::from(seg_a_docs),
        [
            ("alpha".as_bytes(), alpha_meta),
            ("common".as_bytes(), common_meta_a),
        ],
    )
    .expect("td_a");

    let mut norms_a = NormsWriter::new(seg_a_docs).expect("norms_a");
    norms_a
        .add_field_from_lengths(FieldId::new(1), &[10, 20, 30, 40, 50, 60])
        .expect("add norm a");

    let mut dv_a = DocValuesSectionWriter::new(seg_a_docs).expect("dv_a");
    dv_a.add_i64_column(
        FieldId::new(10),
        &[Some(-10), Some(1), Some(20), None, Some(40), Some(50)],
    )
    .expect("i64 a");
    dv_a.add_u64_column(
        FieldId::new(11),
        &[Some(10), Some(20), Some(30), Some(40), Some(50), Some(60)],
    )
    .expect("u64 a");
    dv_a.add_f64_column(
        FieldId::new(12),
        &[Some(-1.5), Some(0.0), Some(2.5), None, Some(4.5), Some(5.5)],
    )
    .expect("f64 a");
    dv_a.add_bool_column(
        FieldId::new(13),
        &[
            Some(true),
            Some(false),
            Some(true),
            None,
            Some(false),
            Some(true),
        ],
    )
    .expect("bool a");
    dv_a.add_date_millis_column(
        FieldId::new(14),
        &[
            Some(1000),
            Some(2000),
            Some(3000),
            Some(4000),
            Some(5000),
            Some(6000),
        ],
    )
    .expect("date a");
    dv_a.add_sorted_keyword_column(
        FieldId::new(15),
        &[
            Some("rust"),
            Some("deleted"),
            Some("search"),
            None,
            Some("alpha"),
            Some("rust"),
        ],
    )
    .expect("kw a");

    let mut bkd_a = BkdSectionWriter::new();
    let mut b10 = BkdFieldBuilder::new(FieldId::new(10), BkdKeyKind::I64);
    let mut b11 = BkdFieldBuilder::new(FieldId::new(11), BkdKeyKind::U64);
    let mut b12 = BkdFieldBuilder::new(FieldId::new(12), BkdKeyKind::F64);
    let mut b14 = BkdFieldBuilder::new(FieldId::new(14), BkdKeyKind::DateMillis);
    for d in 0..seg_a_docs {
        b10.add_i64(d, (d as i64) * 10 - 10).expect("b10");
        b11.add_u64(d, u64::from(d + 1) * 10).expect("b11");
        b12.add_f64(d, (d as f64) * 1.5 - 1.5).expect("b12");
        b14.add_date_millis(d, (d as i64 + 1) * 1000).expect("b14");
    }
    bkd_a.add_field_builder(b10).expect("add b10");
    bkd_a.add_field_builder(b11).expect("add b11");
    bkd_a.add_field_builder(b12).expect("add b12");
    bkd_a.add_field_builder(b14).expect("add b14");

    let mut sf_a = StoredFieldsWriter::new(
        StoredFieldsConfig::default()
            .with_compression(StoredCompressionCodec::Lz4)
            .with_target_block_bytes(128),
    )
    .expect("sf_a");
    let mut id_a = IdPrimaryIndexWriter::new();
    for d in 0..seg_a_docs {
        sf_a.append_raw_utf8(format!(r#"{{"src":"A","d":{d}}}"#).as_bytes())
            .expect("sf_a doc");
        let id = if d == 2 {
            "shared-dup".to_owned()
        } else {
            format!("a-{d}")
        };
        id_a.add(
            id,
            IdEntry::new(d, 1, seq_no(u64::from(d)), PrimaryTerm::new(1)).expect("e"),
        )
        .expect("id_a");
    }

    qa.add_field_infos(&FieldInfosProto {
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "body".to_owned(),
                field_type: "text".to_owned(),
                indexed: true,
                doc_values: false,
                stored: false,
                multi_valued: false,
                norms: true,
                has_positions: true,
                has_offsets: true,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 15,
                name: "tag".to_owned(),
                field_type: "keyword".to_owned(),
                indexed: false,
                doc_values: true,
                stored: false,
                multi_valued: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
        ],
        schema_version: 1,
    })
    .expect("fi a");
    qa.add_section(SectionKind::TermDictFst, td_a.finish().expect("td_a").0)
        .expect("s1");
    qa.add_section(SectionKind::Postings, post_a.finish())
        .expect("s2");
    qa.add_section(
        SectionKind::PositionsOffsets,
        pos_a.finish().expect("pos_a"),
    )
    .expect("s3");
    dv_a.write_to_qseg(&mut qa).expect("s4");
    qa.add_section(SectionKind::BkdPoints, bkd_a.finish().expect("bkd_a"))
        .expect("s5");
    qa.add_section(SectionKind::StoredFields, sf_a.finish().expect("sf_a"))
        .expect("s7");
    qa.add_section(SectionKind::Norms, norms_a.finish().expect("norms_a"))
        .expect("s8");
    id_a.write_to_qseg(&mut qa).expect("s10");
    let (bytes_a, _) = qa.into_bytes().expect("qa bytes");

    let mut dwpt_b = DwptBuffer::new(seg_b_ulid);
    for d in 0..4u32 {
        let id = if d == 0 {
            "shared-dup".to_owned()
        } else {
            format!("b-{d}")
        };
        let body = if d == 2 {
            "common zeta"
        } else {
            "common alpha"
        };
        let src = format!(r#"{{"src":"B","d":{d}}}"#);
        let doc = DwptDocument {
            id: DocumentId::user_provided(id).expect("doc id"),
            op_type: DocOpType::Index,
            concurrency: ConcurrencyCheck::None,
            primary_term: PrimaryTerm::new(1),
            fields: &[
                (FieldId::new(1), "body", DwptFieldValue::Text(body)),
                (FieldId::new(10), "i", DwptFieldValue::Long(100 + d as i64)),
            ],
            raw_source: src.as_bytes(),
        };
        dwpt_b
            .index_document(&doc, seq_no(20 + u64::from(d)), 2)
            .expect("index dwpt b");
    }
    let dwpt_qsrc = encode_stored_fields_section(&dwpt_b).expect("dwpt qsrc");
    let dwpt_qnrm = encode_norms_section(&dwpt_b).expect("dwpt qnrm");
    assert_eq!(&dwpt_qsrc[0..4], b"QSRC");

    let mut qb = QsegWriter::new(seg_b_ulid, 4).expect("qb");
    let mut td_b = TermDictSectionWriter::new();
    let mut post_b = PostingsSectionWriter::new();
    let mut pos_b = PositionsSectionWriter::new();

    let alpha_b = [
        PostingInput::new(0, 1, 0),
        PostingInput::new(1, 1, 0),
        PostingInput::new(3, 1, 0),
    ];
    let apmeta_b = post_b
        .write_term_auto(&alpha_b, true, 4, dense_cfg)
        .expect("am_b");
    let ap_b = pos_b
        .write_term(
            IndexOptions::Positions,
            [
                (0, [PositionOccurrence::position_only(2)].as_slice()),
                (1, [PositionOccurrence::position_only(2)].as_slice()),
                (3, [PositionOccurrence::position_only(2)].as_slice()),
            ],
        )
        .expect("ap_b");
    let am_b = TermMeta::from(&apmeta_b)
        .with_positions_meta(&ap_b)
        .expect("am_b");

    let common_b: Vec<PostingInput> = (0..4).map(|d| PostingInput::new(d, 1, 0)).collect();
    let cpmeta_b = post_b
        .write_term_auto(&common_b, true, 4, dense_cfg)
        .expect("cm_b");
    const POS0: &[PositionOccurrence] = &[PositionOccurrence::position_only(0)];
    let cp_b = pos_b
        .write_term(IndexOptions::Positions, (0..4u32).map(|d| (d, POS0)))
        .expect("cp_b");
    let cm_b = TermMeta::from(&cpmeta_b)
        .with_positions_meta(&cp_b)
        .expect("cm_b");

    let zeta_b = [PostingInput::new(2, 1, 0)];
    let zpmeta_b = post_b.write_term(&zeta_b, true).expect("zm_b");
    let zp_b = pos_b
        .write_term(
            IndexOptions::Positions,
            [(2, [PositionOccurrence::position_only(1)].as_slice())],
        )
        .expect("zp_b");
    let zm_b = TermMeta::from(&zpmeta_b)
        .with_positions_meta(&zp_b)
        .expect("zm_b");

    td_b.write_field(
        1,
        4,
        [
            ("alpha".as_bytes(), am_b),
            ("common".as_bytes(), cm_b),
            ("zeta".as_bytes(), zm_b),
        ],
    )
    .expect("td_b");

    let mut dv_b = DocValuesSectionWriter::new(4).expect("dv_b");
    dv_b.add_multi_i64_column(
        FieldId::new(10),
        &[vec![100, 101], vec![102], vec![], vec![103, 104]],
    )
    .expect("multi i64 b");
    dv_b.add_multi_u64_column(
        FieldId::new(11),
        &[vec![1000], vec![2000, 2001], vec![3000], vec![4000]],
    )
    .expect("multi u64 b");
    dv_b.add_multi_f64_column(
        FieldId::new(12),
        &[vec![10.5], vec![20.5, 21.5], vec![], vec![40.5]],
    )
    .expect("multi f64 b");
    dv_b.add_multi_bool_column(
        FieldId::new(13),
        &[vec![true, false], vec![true], vec![false], vec![]],
    )
    .expect("multi bool b");
    dv_b.add_multi_date_millis_column(
        FieldId::new(14),
        &[
            vec![10_000, 10_001],
            vec![20_000],
            vec![30_000],
            vec![40_000],
        ],
    )
    .expect("multi date b");
    dv_b.add_sorted_keyword_multi_column(
        FieldId::new(15),
        &[
            vec!["beta", "rust"],
            vec!["gamma"],
            vec![],
            vec!["alpha", "zeta"],
        ],
    )
    .expect("multi kw b");

    let mut bkd_b = BkdSectionWriter::new();
    let mut b10_b = BkdFieldBuilder::new(FieldId::new(10), BkdKeyKind::I64);
    b10_b.add_i64(0, 100).expect("b10_b");
    b10_b.add_i64(3, 103).expect("b10_b");
    bkd_b.add_field_builder(b10_b).expect("bkd_b add");

    let mut id_b = IdPrimaryIndexWriter::new();
    for d in 0..4u32 {
        let id = if d == 0 {
            "shared-dup".to_owned()
        } else {
            format!("b-{d}")
        };
        id_b.add(
            id,
            IdEntry::new(d, 2, seq_no(20 + u64::from(d)), PrimaryTerm::new(1)).expect("e"),
        )
        .expect("id_b");
    }

    qb.add_field_infos(&FieldInfosProto {
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "body".to_owned(),
                field_type: "text".to_owned(),
                indexed: true,
                doc_values: false,
                stored: false,
                multi_valued: false,
                norms: true,
                has_positions: true,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 15,
                name: "tag".to_owned(),
                field_type: "keyword".to_owned(),
                indexed: false,
                doc_values: true,
                stored: false,
                multi_valued: true,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
        ],
        schema_version: 1,
    })
    .expect("fi b");
    qb.add_section(SectionKind::TermDictFst, td_b.finish().expect("td_b").0)
        .expect("s1");
    qb.add_section(SectionKind::Postings, post_b.finish())
        .expect("s2");
    qb.add_section(
        SectionKind::PositionsOffsets,
        pos_b.finish().expect("pos_b"),
    )
    .expect("s3");
    dv_b.write_to_qseg(&mut qb).expect("s4");
    qb.add_section(SectionKind::BkdPoints, bkd_b.finish().expect("bkd_b"))
        .expect("s5");
    qb.add_section(SectionKind::StoredFields, dwpt_qsrc)
        .expect("s7");
    qb.add_section(SectionKind::Norms, dwpt_qnrm).expect("s8");
    id_b.write_to_qseg(&mut qb).expect("s10");
    let (bytes_b, _) = qb.into_bytes().expect("qb bytes");

    let mut inputs = vec![];
    let reader_a =
        Arc::new(QsegReader::open_slice(MmapSlice::from_memory(Arc::from(bytes_a))).expect("ra"));
    let mut ld_a = LiveDocs::new_all_live(seg_a_ulid, seg_a_docs).expect("ld_a");
    ld_a.delete(1).expect("del a-1");
    inputs.push(MergeSegmentInput::new(reader_a, ld_a).expect("in_a"));

    let reader_b =
        Arc::new(QsegReader::open_slice(MmapSlice::from_memory(Arc::from(bytes_b))).expect("rb"));
    let mut ld_b = LiveDocs::new_all_live(seg_b_ulid, 4).expect("ld_b");
    ld_b.delete(2).expect("del b-2");
    inputs.push(MergeSegmentInput::new(reader_b, ld_b).expect("in_b"));

    #[cfg(not(miri))]
    {
        let mut qc = QsegWriter::new(seg_c_ulid, 2).expect("qc");
        let mut sf_c = StoredFieldsWriter::new(
            StoredFieldsConfig::default().with_compression(StoredCompressionCodec::Zstd),
        )
        .expect("sf_c");
        let mut id_c = IdPrimaryIndexWriter::new();
        for d in 0..2u32 {
            sf_c.append_raw_utf8(format!(r#"{{"src":"C","d":{d}}}"#).as_bytes())
                .expect("sf_c");
            id_c.add(
                format!("c-{d}"),
                IdEntry::new(d, 1, seq_no(50 + u64::from(d)), PrimaryTerm::new(1)).expect("ec"),
            )
            .expect("id_c");
        }
        qc.add_section(
            SectionKind::StoredFields,
            sf_c.finish().expect("sf_c finish"),
        )
        .expect("s7c");
        id_c.write_to_qseg(&mut qc).expect("s10c");
        let (bytes_c, _) = qc.into_bytes().expect("qc bytes");
        let reader_c = Arc::new(
            QsegReader::open_slice(MmapSlice::from_memory(Arc::from(bytes_c))).expect("rc"),
        );
        let mut ld_c = LiveDocs::new_all_live(seg_c_ulid, 2).expect("ld_c");
        ld_c.delete(1).expect("del c-1");
        inputs.push(MergeSegmentInput::new(reader_c, ld_c).expect("in_c"));
    }
    #[cfg(miri)]
    let _ = seg_c_ulid;

    let options = CompactionOptions {
        stored_fields_config: StoredFieldsConfig::default()
            .with_compression(StoredCompressionCodec::Lz4)
            .with_target_block_bytes(256),
        term_dict_config: quorix_index::TermDictConfig::default(),
        dense_bitset_config: dense_cfg,
        id_bloom_bits_per_key: 10,
        star_tree_config: None,
        merge_parallelism: 1,
        cancel: None,
        breakers: None,
        spill_dir: None,
        id_doc_table: true,
    };

    let result = compact_segments(&inputs, out_ulid, &options).expect("compact");
    let CompactionResult::Merged {
        writer,
        remap,
        input_doc_count,
        live_doc_count,
        reclaimed_deletes,
        ..
    } = result
    else {
        panic!("expected CompactionResult::Merged");
    };
    let (qseg_bytes, _) = writer.into_bytes().expect("finish merged qseg");

    // Running the sections concurrently must produce exactly the same file.
    for parallelism in [2, 4, 8] {
        let parallel_options = CompactionOptions {
            merge_parallelism: parallelism,
            ..options.clone()
        };
        let CompactionResult::Merged {
            writer: parallel_writer,
            timings,
            ..
        } = compact_segments(&inputs, out_ulid, &parallel_options).expect("parallel compact")
        else {
            panic!("expected CompactionResult::Merged");
        };
        assert_eq!(timings.parallelism, parallelism);
        let (parallel_bytes, _) = parallel_writer.into_bytes().expect("parallel qseg");
        assert_eq!(
            parallel_bytes, qseg_bytes,
            "merge_parallelism={parallelism} changed the merged bytes"
        );
    }

    let expected_live = if cfg!(miri) { 7u32 } else { 8u32 };
    let expected_in = if cfg!(miri) { 10u32 } else { 12u32 };
    assert_eq!(input_doc_count, expected_in);
    assert_eq!(live_doc_count, expected_live);
    assert_eq!(reclaimed_deletes, expected_in - expected_live);
    assert_eq!(remap.map(seg_a_ulid, 1), Some(DELETED_DOC_ID));
    assert_eq!(remap.map(seg_a_ulid, 2), Some(DELETED_DOC_ID));
    assert_eq!(remap.map(seg_b_ulid, 2), Some(DELETED_DOC_ID));

    let merged_arc: Arc<[u8]> = Arc::from(qseg_bytes);
    let merged = QsegReader::open_slice(MmapSlice::from_memory(Arc::clone(&merged_arc)))
        .expect("open merged");
    assert_eq!(merged.segment_ulid(), out_ulid);
    assert_eq!(merged.doc_count(), live_doc_count);

    // 1. FIELD_INFOS: field 15 promoted to multi_valued, field 1 downgraded Offsets -> Positions.
    let fi = merged
        .read_field_infos()
        .expect("field infos")
        .expect("some fi");
    let f1 = fi.fields.iter().find(|f| f.field_id == 1).expect("f1");
    assert!(f1.has_positions && !f1.has_offsets);
    let f15 = fi.fields.iter().find(|f| f.field_id == 15).expect("f15");
    assert!(f15.multi_valued);

    // 2. TERM_DICT_FST + POSTINGS + POSITIONS_OFFSETS.
    let td_r = TermDictSectionReader::open_from_qseg(&merged).expect("td_r");
    let post_r =
        PostingsSectionReader::new(merged.section_bytes(SectionKind::Postings).expect("post"));
    let pos_r = PositionsSectionReader::open(
        merged
            .section_bytes(SectionKind::PositionsOffsets)
            .expect("pos"),
    )
    .expect("pos_r");
    let body_td = td_r.field(1).expect("body td").expect("some");
    let mut terms = BTreeMap::new();
    let mut iter = body_td.iter_all();
    while let Some((t, m)) = iter.next_ref().expect("next") {
        terms.insert(String::from_utf8(t.to_vec()).expect("utf8"), m);
    }
    assert!(
        !terms.contains_key("zeta"),
        "term only in deleted doc must be dropped"
    );
    assert_eq!(terms["alpha"].doc_freq, 5); // A:{0,4}->0,2 and B:{0,1,3}->4,5,6
    assert_eq!(terms["common"].doc_freq, 7); // A:4 + B:3
    assert_eq!(terms["alpha"].flags & TERM_FLAG_HAS_OFFSETS, 0);
    assert_ne!(terms["alpha"].flags & TERM_FLAG_HAS_POSITIONS, 0);
    assert_ne!(terms["alpha"].flags & TERM_FLAG_HAS_FREQS, 0);

    let mut cur = post_r
        .open_term_cursor(terms["alpha"].to_term_posting_meta())
        .expect("cursor");
    let mut alpha_docs = Vec::new();
    loop {
        let d = cur.next_doc();
        if d == NO_MORE_DOCS {
            break;
        }
        alpha_docs.push((d, cur.freq()));
    }
    assert_eq!(alpha_docs, vec![(0, 2), (2, 1), (4, 1), (5, 1), (6, 1)]);

    let mut pos_cur = pos_r
        .open_term(&terms["alpha"].to_term_positions_meta())
        .expect("pos_cur");
    let mut occ = Vec::new();
    pos_cur.collect_doc_occurrences(2, &mut occ).expect("p0");
    assert_eq!(
        occ,
        vec![
            PositionOccurrence::position_only(0),
            PositionOccurrence::position_only(3),
        ]
    );
    occ.clear();
    pos_cur.collect_doc_occurrences(1, &mut occ).expect("p3");
    assert_eq!(occ, vec![PositionOccurrence::position_only(2)]);

    // 3. DOC_VALUES (all 6 ColumnKinds promoted to multi-valued).
    let dv_decoded = quorix_index::decode_doc_values_bytes(
        merged
            .section_bytes(SectionKind::DocValues)
            .expect("dv bytes"),
    )
    .expect("decode dv");
    let dv_r = DocValuesSectionReader::open(&dv_decoded).expect("dv_r");
    dv_r.verify_all_columns().expect("dv checksums");
    assert_eq!(
        dv_r.open_numeric_column(FieldId::new(10))
            .expect("c10")
            .iter_doc_values_i64(0)
            .expect("i")
            .collect::<Vec<_>>(),
        vec![-10]
    );
    assert_eq!(
        dv_r.open_numeric_column(FieldId::new(10))
            .expect("c10")
            .iter_doc_values_i64(4)
            .expect("i")
            .collect::<Vec<_>>(),
        vec![100, 101]
    );
    assert_eq!(
        dv_r.open_numeric_column(FieldId::new(11))
            .expect("c11")
            .iter_doc_values_u64(5)
            .expect("i")
            .collect::<Vec<_>>(),
        vec![2000, 2001]
    );
    assert_eq!(
        dv_r.open_numeric_column(FieldId::new(12))
            .expect("c12")
            .iter_doc_values_f64(0)
            .expect("i")
            .collect::<Vec<_>>(),
        vec![-1.5]
    );
    assert_eq!(
        dv_r.open_numeric_column(FieldId::new(13))
            .expect("c13")
            .iter_doc_values_bool(4)
            .expect("i")
            .collect::<Vec<_>>(),
        vec![true, false]
    );
    assert_eq!(
        dv_r.open_numeric_column(FieldId::new(14))
            .expect("c14")
            .iter_doc_values_i64(4)
            .expect("i")
            .collect::<Vec<_>>(),
        vec![10_000, 10_001]
    );
    let kw_r = dv_r.sorted_keyword_column(FieldId::new(15)).expect("c15");
    let mut ords = Vec::new();
    kw_r.doc_ordinals(4, &mut ords).expect("doc 4 ords");
    let kw5: Vec<String> = ords
        .iter()
        .map(|&o| String::from_utf8(kw_r.dict().get_term_owned(o).expect("term")).expect("utf8"))
        .collect();
    assert_eq!(kw5, vec!["beta", "rust"]);

    // 4. BKD_POINTS (all 4 key kinds).
    let bkd_r = BkdSectionReader::open(merged.section_bytes(SectionKind::BkdPoints).expect("bkd"))
        .expect("bkd_r");
    let mut bkd_bs = FixedBitset::new_empty(live_doc_count);
    bkd_r
        .field(FieldId::new(10))
        .expect("f10")
        .expect("some f10")
        .intersect_range_bitset(
            &BkdRangeQuery::from_i64(Bound::Included(100), Bound::Included(103)),
            &mut bkd_bs,
        )
        .expect("range");
    assert_eq!(bkd_bs.count_ones(), 2);
    assert!(bkd_bs.contains(4) && bkd_bs.contains(6));
    let mut u_bs = FixedBitset::new_empty(live_doc_count);
    bkd_r
        .field(FieldId::new(11))
        .expect("f11")
        .expect("some f11")
        .intersect_range_bitset(
            &BkdRangeQuery::from_u64(Bound::Included(50), Bound::Included(60)),
            &mut u_bs,
        )
        .expect("u64");
    assert_eq!(u_bs.count_ones(), 2);
    let mut f_bs = FixedBitset::new_empty(live_doc_count);
    bkd_r
        .field(FieldId::new(12))
        .expect("f12")
        .expect("some f12")
        .intersect_range_bitset(
            &BkdRangeQuery::from_f64(Bound::Included(4.0), Bound::Included(6.0)),
            &mut f_bs,
        )
        .expect("f64");
    assert_eq!(f_bs.count_ones(), 2);
    let mut d_bs = FixedBitset::new_empty(live_doc_count);
    bkd_r
        .field(FieldId::new(14))
        .expect("f14")
        .expect("some f14")
        .intersect_range_bitset(
            &BkdRangeQuery::from_date_millis(Bound::Included(5000), Bound::Included(6000)),
            &mut d_bs,
        )
        .expect("date");
    assert_eq!(d_bs.count_ones(), 2);

    // 5. STORED_FIELDS (canonical QSTF unifying QSTF + QSRC [+ Zstd]).
    let sf_entry = merged
        .section_entry(SectionKind::StoredFields)
        .expect("sf entry");
    let rt = new_rt();
    let io = SimStorageIo::new();
    let pool = AlignedBufPool::new();
    let p = PathBuf::from(format!("/{}", qseg_filename(out_ulid)));
    rt.block_on(write_file_bytes(&io, &pool, &p, &merged_arc));
    let file = rt
        .block_on(io.open_buffered(&p, OpenFlags::read_only()))
        .expect("open");
    let sf_r = rt
        .block_on(StoredFieldsReader::open_from_qseg_entry(
            file,
            sf_entry,
            pool.clone(),
        ))
        .expect("sf_r");
    let all_ids: Vec<u32> = (0..live_doc_count).collect();
    let srcs = rt
        .block_on(sf_r.fetch_stored_sources(&all_ids, &SecurityContext::unrestricted()))
        .expect("fetch");
    assert_eq!(srcs[0].as_deref(), Some(br#"{"src":"A","d":0}"#.as_slice()));
    assert_eq!(srcs[4].as_deref(), Some(br#"{"src":"B","d":0}"#.as_slice()));
    #[cfg(not(miri))]
    assert_eq!(srcs[7].as_deref(), Some(br#"{"src":"C","d":0}"#.as_slice()));

    // 6. NORMS (unified 32B QNRM).
    let norms_r = NormsReader::open(merged.section_bytes(SectionKind::Norms).expect("norms"))
        .expect("norms_r");
    assert_eq!(norms_r.doc_count(), live_doc_count);
    assert!(norms_r.norms_slice(FieldId::new(1)).is_some());

    // 7. ID_PRIMARY_INDEX (dedup kept highest seq_no/version: B doc 0 -> new_doc 4).
    let id_r = IdPrimaryIndexReader::open(
        merged
            .section_bytes(SectionKind::IdPrimaryIndex)
            .expect("id"),
    )
    .expect("id_r");
    let dup = id_r.lookup("shared-dup").expect("dup entry");
    assert_eq!(dup.doc_id, 4);
    assert_eq!(dup.version, 2);
    assert_eq!(dup.seq_no, seq_no(20));
    assert!(id_r.lookup("a-1").is_none());
    assert!(id_r.lookup("b-2").is_none());

    // 8. Footer BM25 & min/max stats.
    let bm25: &FieldBm25Stats = merged
        .footer()
        .field_stats
        .iter()
        .find(|s| s.field_id == 1)
        .expect("bm25");
    assert_eq!(bm25.doc_count, 7);
    let mm10: &FieldMinMaxStats = merged
        .footer()
        .min_max_stats
        .iter()
        .find(|s| s.field_id == 10)
        .expect("mm10");
    assert_eq!(mm10.min_i64, Some(-10));
    assert_eq!(mm10.max_i64, Some(104));
    assert_eq!(pool.stats().checked_out, 0);
}

#[test]
fn all_docs_deleted_merge_drops_segments() {
    let rt = new_rt();
    let io = Arc::new(SimStorageIo::new());
    let buf_pool = AlignedBufPool::new();
    let shard_dir = PathBuf::from("/shard_all_deleted");
    let wal_dir = PathBuf::from("/shard_all_deleted/wal");
    let shard_uuid = [7u8; 16];
    io.create_dir_all(&wal_dir).expect("create dirs");

    let u1 = ulid_from_seed(701);
    let u2 = ulid_from_seed(702);
    let out1 = ulid_from_seed(799);
    let (b1, r1) = make_minimal_qseg(u1, "s1", 5);
    let (b2, r2) = make_minimal_qseg(u2, "s2", 5);
    rt.block_on(write_file_bytes(
        &io,
        &buf_pool,
        &shard_dir.join(&r1.qseg_filename),
        &b1,
    ));
    rt.block_on(write_file_bytes(
        &io,
        &buf_pool,
        &shard_dir.join(&r2.qseg_filename),
        &b2,
    ));

    let mgr = ShardCommitManager::new(
        Arc::clone(&io),
        Arc::clone(&buf_pool),
        shard_dir.clone(),
        shard_uuid,
        None,
    );
    let meta0 = CommitMeta::new(
        1,
        shard_uuid,
        PrimaryTerm::new(1),
        seq_no(10),
        seq_no(10),
        0,
        vec![r1, r2],
    );
    rt.block_on(mgr.commit_next(&meta0, &[], None, &NoPinnedSegments))
        .expect("seed commit");

    let (_reg, pool) = make_merge_pool(2);
    let coord = rt
        .block_on(ShardMergeCoordinator::from_commit_meta(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            shard_dir.clone(),
            meta0,
            pool,
            TieredMergePolicy::with_defaults(),
            CompactionOptions::default(),
        ))
        .expect("coord");

    for d in 0..5u32 {
        assert!(matches!(
            coord.apply_delete(u1, d).expect("del u1"),
            DeleteApplyOutcome::Deleted { .. }
        ));
        assert!(matches!(
            coord.apply_delete(u2, d).expect("del u2"),
            DeleteApplyOutcome::Deleted { .. }
        ));
    }

    let report = rt
        .block_on(coord.execute_merge(&[u1, u2], out1, None, &NoPinnedSegments))
        .expect("all-deleted merge");
    assert_eq!(report.output_segment, None);
    assert_eq!(report.final_live_doc_count, 0);
    assert!(coord.current_commit_meta().segments.is_empty());

    let verifier = DelAwareSegmentVerifier::new(Arc::clone(&buf_pool));
    let recovered = rt
        .block_on(recover_shard(
            io.as_ref(),
            &buf_pool,
            &shard_dir,
            &wal_dir,
            shard_uuid,
            &verifier,
            WalReplayOptions::default(),
        ))
        .expect("recover");
    assert!(recovered.commit_meta.expect("meta").segments.is_empty());
    assert_eq!(buf_pool.stats().checked_out, 0);
}

#[test]
fn concurrent_deletes_and_merges_stress_zero_zombies() {
    const SEG_COUNT: usize = if cfg!(miri) { 3 } else { 6 };
    const DOCS_PER_SEG: u32 = if cfg!(miri) { 24 } else { 2_000 };
    const TOTAL_OPS: usize = if cfg!(miri) { 240 } else { 10_000 };

    let rt = new_rt();
    let io = Arc::new(SimStorageIo::new());
    let buf_pool = AlignedBufPool::new();
    let shard_dir = PathBuf::from("/shard_stress");
    let wal_dir = PathBuf::from("/shard_stress/wal");
    let shard_uuid = [0x5Au8; 16];
    io.create_dir_all(&wal_dir).expect("dirs");

    let mut seg_refs = Vec::with_capacity(SEG_COUNT);
    let mut initial_ulids = Vec::with_capacity(SEG_COUNT);
    let mut id_origin: BTreeMap<String, (SegmentUlid, u32)> = BTreeMap::new();
    let mut all_targets: Vec<(SegmentUlid, u32)> =
        Vec::with_capacity(SEG_COUNT * DOCS_PER_SEG as usize);

    for i in 0..SEG_COUNT {
        let ulid = ulid_from_seed(1000 + i as u64);
        let prefix = format!("sg{i}");
        let (bytes, seg_ref) = make_minimal_qseg(ulid, &prefix, DOCS_PER_SEG);
        rt.block_on(write_file_bytes(
            &io,
            &buf_pool,
            &shard_dir.join(&seg_ref.qseg_filename),
            &bytes,
        ));
        for d in 0..DOCS_PER_SEG {
            id_origin.insert(format!("{prefix}-{d:05}"), (ulid, d));
            all_targets.push((ulid, d));
        }
        initial_ulids.push(ulid);
        seg_refs.push(seg_ref);
    }

    let mgr = ShardCommitManager::new(
        Arc::clone(&io),
        Arc::clone(&buf_pool),
        shard_dir.clone(),
        shard_uuid,
        None,
    );
    let meta0 = CommitMeta::new(
        1,
        shard_uuid,
        PrimaryTerm::new(1),
        seq_no(100),
        seq_no(100),
        0,
        seg_refs,
    );
    rt.block_on(mgr.commit_next(&meta0, &[], None, &NoPinnedSegments))
        .expect("seed");

    let (registry, merge_pool_handle) = make_merge_pool(2);
    let coord = Arc::new(
        rt.block_on(ShardMergeCoordinator::from_commit_meta(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            shard_dir.clone(),
            meta0,
            merge_pool_handle.clone(),
            TieredMergePolicy::with_defaults(),
            CompactionOptions::default(),
        ))
        .expect("coord"),
    );

    // Phase A: Deterministic in-flight merge queue check guarantees total_applied_deletes > 0
    // on the real PoolKind::Merge pool even on ultra-fast hosts.
    {
        let queue = MergeDeleteQueue::new();
        let active_pair = [initial_ulids[0], initial_ulids[1]];
        let mid = queue
            .register_merge(&active_pair)
            .expect("register deterministic");
        let snap = coord.snapshot_active_segments();
        let inputs: Vec<MergeSegmentInput> = snap
            .into_iter()
            .filter(|s| active_pair.contains(&s.qseg.segment_ulid()))
            .map(|s| MergeSegmentInput::new(s.qseg, s.live_docs).expect("input"))
            .collect();
        let det_out = ulid_from_seed(9999);
        let res = rt
            .block_on(compact_segments_on_pool(
                &merge_pool_handle,
                inputs,
                det_out,
                CompactionOptions::default(),
            ))
            .expect("pool compact");
        assert!(queue.record_delete(active_pair[0], 0));
        let CompactionResult::Merged {
            remap,
            live_doc_count,
            ..
        } = res
        else {
            panic!("expected merged");
        };
        let mut ld = LiveDocs::new_all_live(det_out, live_doc_count).expect("ld");
        let drain = queue.drain_and_apply(mid, &remap, &mut ld).expect("drain");
        assert_eq!(drain.newly_deleted, 1);
        assert_eq!(queue.stats().total_applied_deletes, 1);
    }

    // Phase B: Concurrent deletes/updates racing with chained merges executing on PoolKind::Merge.
    let deleted_truth: Arc<Mutex<BTreeSet<(SegmentUlid, u32)>>> =
        Arc::new(Mutex::new(BTreeSet::new()));
    let stop_flag = Arc::new(AtomicBool::new(false));
    let worker_count = 2usize;
    let ops_per_worker = TOTAL_OPS / worker_count;
    let targets = Arc::new(all_targets);

    let mut handles = Vec::with_capacity(worker_count);
    for w in 0..worker_count {
        let coord_w = Arc::clone(&coord);
        let truth_w = Arc::clone(&deleted_truth);
        let targets_w = Arc::clone(&targets);
        let stop_w = Arc::clone(&stop_flag);
        handles.push(std::thread::spawn(move || {
            let mut rng = SimRng::from_seed(0xD1B5_4A32_D192_ED03u64 ^ ((w as u64 + 1) * 101));
            for op in 0..ops_per_worker {
                let idx = (rng.next_u64() as usize) % targets_w.len();
                let (seg, doc) = targets_w[idx];
                let res = coord_w
                    .apply_delete(seg, doc)
                    .expect("apply_delete succeeds without _id lookup");
                assert!(matches!(
                    res,
                    DeleteApplyOutcome::Deleted { .. } | DeleteApplyOutcome::AlreadyDeleted
                ));
                truth_w.lock().expect("truth lock").insert((seg, doc));
                if op % 64 == 0 && !stop_w.load(Ordering::Relaxed) {
                    std::thread::yield_now();
                }
            }
        }));
    }

    let mut active_chain = initial_ulids.clone();
    let mut next_out_seed = 2000u64;
    while active_chain.len() >= 2 {
        let a = active_chain.remove(0);
        let b = active_chain.remove(0);
        let out = ulid_from_seed(next_out_seed);
        next_out_seed += 1;
        let report = rt
            .block_on(coord.execute_merge(&[a, b], out, None, &NoPinnedSegments))
            .expect("chained execute_merge");
        if let Some(out_ulid) = report.output_segment {
            active_chain.push(out_ulid);
        }
    }
    stop_flag.store(true, Ordering::Relaxed);

    for h in handles {
        h.join().expect("deleter thread finished");
    }

    rt.block_on(coord.flush_pending_deletes(None, &NoPinnedSegments))
        .expect("flush");
    let expected_deleted = deleted_truth.lock().expect("truth").clone();
    let expected_live_ids: BTreeSet<String> = id_origin
        .iter()
        .filter(|(_, pair)| !expected_deleted.contains(*pair))
        .map(|(id, _)| id.clone())
        .collect();

    let verifier = DelAwareSegmentVerifier::new(Arc::clone(&buf_pool));
    let recovered = rt
        .block_on(recover_shard(
            io.as_ref(),
            &buf_pool,
            &shard_dir,
            &wal_dir,
            shard_uuid,
            &verifier,
            WalReplayOptions::default(),
        ))
        .expect("recover after stress");
    let final_meta = recovered.commit_meta.expect("final commit meta");

    let mut observed_live_ids = BTreeSet::new();
    for seg_ref in &final_meta.segments {
        let qseg = rt
            .block_on(QsegReader::open_from_storage(
                io.as_ref(),
                &shard_dir.join(&seg_ref.qseg_filename),
            ))
            .expect("reopen qseg");
        let ld = if let Some(del_name) = &seg_ref.del_filename {
            rt.block_on(LiveDocs::read_from_storage(
                io.as_ref(),
                &buf_pool,
                &shard_dir.join(del_name),
            ))
            .expect("reopen del")
            .0
        } else {
            LiveDocs::new_all_live(qseg.segment_ulid(), qseg.doc_count()).expect("all live")
        };
        assert_eq!(ld.live_doc_count(), seg_ref.live_doc_count);
        let id_r = IdPrimaryIndexReader::open(
            qseg.section_bytes(SectionKind::IdPrimaryIndex).expect("id"),
        )
        .expect("id_r");
        for item in id_r.iter() {
            let (id_str, entry) = item.expect("id item");
            if ld.is_live(entry.doc_id) {
                assert!(
                    !expected_deleted.contains(&id_origin[id_str]),
                    "ZOMBIE RESURRECTION detected for _id={id_str}"
                );
                assert!(
                    observed_live_ids.insert(id_str.to_owned()),
                    "duplicate live _id across segments"
                );
            }
        }
    }

    assert_eq!(
        observed_live_ids, expected_live_ids,
        "exact live _id set must match ground truth"
    );
    let merge_stats = registry
        .stats()
        .into_iter()
        .find(|s| s.name == "merge")
        .expect("merge pool stats");
    assert!(
        merge_stats.completed > 0,
        "compaction must execute on PoolKind::Merge"
    );
    assert_eq!(buf_pool.stats().checked_out, 0);
}
