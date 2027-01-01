//! Real-I/O integration tests for `commit_<gen:016x>.qmeta` atomic commits and shard crash
//! recovery.

#![cfg(all(not(miri), any(target_os = "linux", target_os = "macos")))]
#![deny(unsafe_code)]

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use quorix_common::{PrimaryTerm, SegmentUlid, SeqNo};
use quorix_storage::{
    AlignedBufPool, CommitMeta, GroupCommitConfig, GroupCommitWal, NativeStorageIo,
    NoPinnedSegments, PAGE_SIZE, QSEG_FORMAT_VERSION, QSEG_MAGIC, QSEG_TRAILER_LEN,
    QSEG_TRAILER_MAGIC, QsegHeaderTrailerVerifier, ReactorConfig, RetireStats, SegmentCorruption,
    SegmentFileRef, ShardCommitManager, ShardRecoveryError, WAL_BLOCK_SIZE, WalRecord,
    WalReplayOptions, WalSegmentPool, WalSegmentPoolConfig, commit_meta_filename,
    commit_meta_temp_filename, crc32c, decode_commit_meta, encode_commit_meta, recover_shard,
    wal_alloc_temp_filename, wal_segment_filename,
};
use xxhash_rust::xxh3::Xxh3;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(name: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let pid = std::process::id();
        let path =
            std::env::temp_dir().join(format!("quorix_commit_qmeta_{name}_{pid}_{seq}_{nanos}"));
        std::fs::create_dir_all(&path).expect("create temp shard dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn make_native_io() -> Arc<NativeStorageIo> {
    Arc::new(
        NativeStorageIo::new(
            ReactorConfig::default()
                .with_worker_count(2)
                .with_max_inflight_per_reactor(256),
        )
        .expect("init NativeStorageIo"),
    )
}

fn build_valid_qseg(ulid: [u8; 16], footer_payload: &[u8]) -> Vec<u8> {
    let footer_offset = PAGE_SIZE;
    let data_end = (footer_offset + footer_payload.len()).next_multiple_of(PAGE_SIZE);
    let file_len = data_end + PAGE_SIZE;
    let mut bytes = vec![0u8; file_len];

    bytes[0..12].copy_from_slice(&QSEG_MAGIC);
    bytes[12..14].copy_from_slice(&QSEG_FORMAT_VERSION.to_le_bytes());
    bytes[16..32].copy_from_slice(&ulid);
    let hdr_crc = crc32c(&bytes[0..60]);
    bytes[60..64].copy_from_slice(&hdr_crc.to_le_bytes());

    bytes[footer_offset..footer_offset + footer_payload.len()].copy_from_slice(footer_payload);
    let mut hasher = Xxh3::new();
    hasher.update(footer_payload);
    let footer_hash = hasher.digest();

    let trl = file_len - QSEG_TRAILER_LEN;
    bytes[trl..trl + 8].copy_from_slice(&(footer_offset as u64).to_le_bytes());
    bytes[trl + 8..trl + 12].copy_from_slice(&(footer_payload.len() as u32).to_le_bytes());
    bytes[trl + 12..trl + 16].copy_from_slice(&QSEG_TRAILER_MAGIC);
    bytes[trl + 16..trl + 24].copy_from_slice(&footer_hash.to_le_bytes());
    bytes
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_disk_commit_lifecycle_pins_wal_retire_and_recovery() {
    let dir = TempDir::new("lifecycle");
    let wal_dir = dir.path.join("wal");
    std::fs::create_dir_all(&wal_dir).expect("create wal dir");

    let io = make_native_io();
    let buf_pool = AlignedBufPool::with_capacity(8);
    let shard_uuid = [0xD1; 16];
    let seg_size = (WAL_BLOCK_SIZE * 4) as u64;

    let wal_pool = Arc::new(
        WalSegmentPool::new(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            wal_dir.clone(),
            WalSegmentPoolConfig::default()
                .with_segment_size(seg_size)
                .with_max_recycled_segments(4),
        )
        .expect("wal pool"),
    );

    let wal = GroupCommitWal::open(
        Arc::clone(&wal_pool),
        GroupCommitConfig::new(shard_uuid)
            .with_segment_size(seg_size)
            .with_max_frame_bytes(WAL_BLOCK_SIZE)
            .with_max_linger(Duration::from_millis(1)),
    )
    .await
    .expect("open wal");

    for seq in 1..=6u64 {
        let rec = WalRecord::index(
            SeqNo::new(seq).expect("seq"),
            PrimaryTerm::new(1),
            1,
            None,
            format!("doc-{seq}"),
            vec![b'x'; 2000],
        );
        wal.append(1, rec).await.expect("append wal");
    }
    let active_wal = wal_pool.list_active_segments().await.expect("list wal");
    assert!(
        active_wal.len() >= 2,
        "expected rotation into multiple WAL segments"
    );
    let latest_wal_gen = active_wal.last().expect("latest wal").0;
    wal.shutdown().await.expect("shutdown wal");

    let mgr = ShardCommitManager::new(
        Arc::clone(&io),
        Arc::clone(&buf_pool),
        dir.path.clone(),
        shard_uuid,
        None,
    );

    // Commit gen 1 with seg_1 (.qseg + .qvec + .del).
    let ulid1 = [0x11; 16];
    let seg1_bytes = build_valid_qseg(ulid1, b"footer-seg-1");
    let seg1_path = dir.path.join("seg_1.qseg");
    let seg1_qvec = dir.path.join("seg_1.qvec");
    let seg1_del = dir.path.join("seg_1_1.del");
    std::fs::write(&seg1_path, &seg1_bytes).expect("write seg1");
    std::fs::write(&seg1_qvec, vec![0xAA; 128]).expect("write qvec1");
    std::fs::write(&seg1_del, vec![0xBB; 64]).expect("write del1");

    let meta1 = CommitMeta::new(
        1,
        shard_uuid,
        PrimaryTerm::new(1),
        SeqNo::new(2).expect("cp"),
        SeqNo::new(3).expect("max"),
        0,
        vec![
            SegmentFileRef::new(
                SegmentUlid::from_bytes(ulid1),
                "seg_1.qseg",
                10,
                9,
                seg1_bytes.len() as u64,
            )
            .with_qvec_filename("seg_1.qvec")
            .with_del_filename("seg_1_1.del", 1),
        ],
    );
    mgr.commit_next(
        &meta1,
        &[seg1_path.clone(), seg1_qvec.clone(), seg1_del.clone()],
        Some(&wal_pool),
        &NoPinnedSegments,
    )
    .await
    .expect("commit 1");

    // Commit gen 2 with seg_2.
    let ulid2 = [0x22; 16];
    let seg2_bytes = build_valid_qseg(ulid2, b"footer-seg-2");
    let seg2_path = dir.path.join("seg_2.qseg");
    std::fs::write(&seg2_path, &seg2_bytes).expect("write seg2");
    let meta2 = CommitMeta::new(
        2,
        shard_uuid,
        PrimaryTerm::new(1),
        SeqNo::new(4).expect("cp"),
        SeqNo::new(4).expect("max"),
        0,
        vec![SegmentFileRef::new(
            SegmentUlid::from_bytes(ulid2),
            "seg_2.qseg",
            20,
            20,
            seg2_bytes.len() as u64,
        )],
    );
    mgr.commit_next(&meta2, &[seg2_path], Some(&wal_pool), &NoPinnedSegments)
        .await
        .expect("commit 2");
    assert!(seg1_path.exists(), "gen 1 retained alongside gen 2");

    // Commit gen 3 with seg_3, pinning seg_1.qseg and retiring WAL below latest_wal_gen.
    let ulid3 = [0x33; 16];
    let seg3_bytes = build_valid_qseg(ulid3, b"footer-seg-3");
    let seg3_path = dir.path.join("seg_3.qseg");
    std::fs::write(&seg3_path, &seg3_bytes).expect("write seg3");
    let meta3 = CommitMeta::new(
        3,
        shard_uuid,
        PrimaryTerm::new(1),
        SeqNo::new(6).expect("cp"),
        SeqNo::new(6).expect("max"),
        latest_wal_gen,
        vec![SegmentFileRef::new(
            SegmentUlid::from_bytes(ulid3),
            "seg_3.qseg",
            30,
            30,
            seg3_bytes.len() as u64,
        )],
    );
    let mut pins = HashSet::new();
    pins.insert("seg_1.qseg".to_owned());
    let report3 = mgr
        .commit_next(&meta3, &[seg3_path], Some(&wal_pool), &pins)
        .await
        .expect("commit 3");
    assert_eq!(report3.skipped_pinned_files, vec![seg1_path.clone()]);
    assert!(seg1_path.exists());
    assert!(!seg1_qvec.exists());
    assert!(!seg1_del.exists());
    assert!(!dir.path.join(commit_meta_filename(1)).exists());
    assert_eq!(
        report3.retired_wal_segments,
        Some(RetireStats {
            recycled: active_wal.len() - 1,
            deleted: 0
        })
    );
    assert!(!wal_dir.join(wal_segment_filename(0)).exists());

    // Simulate orphan temps left by a crash and recover on real filesystem.
    let tmp_commit = dir.path.join(commit_meta_temp_filename(4));
    let tmp_wal = wal_dir.join(wal_alloc_temp_filename(99));
    std::fs::write(&tmp_commit, b"truncated").expect("seed tmp commit");
    std::fs::write(&tmp_wal, b"truncated").expect("seed tmp wal");

    let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
    let state = recover_shard(
        io.as_ref(),
        &buf_pool,
        &dir.path,
        &wal_dir,
        shard_uuid,
        &verifier,
        WalReplayOptions::default(),
    )
    .await
    .expect("recover shard");

    assert!(!state.is_fresh_shard);
    assert_eq!(state.commit_meta, Some(meta3));
    assert!(state.skipped_corrupt_commits.is_empty());
    assert!(!tmp_commit.exists());
    assert!(!tmp_wal.exists());
    assert_eq!(state.cleaned_tmp_files.len(), 2);
    assert!(state.wal_replay.is_clean());
    assert_eq!(state.wal_replay.records().count(), 2);
    assert_eq!(buf_pool.stats().checked_out, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_disk_fresh_shard_without_wal_dir_and_orphan_cleanup() {
    let dir = TempDir::new("fresh");
    let wal_dir = dir.path.join("missing_wal");
    let orphan = dir.path.join("partial_flush.qseg.tmp");
    std::fs::write(&orphan, b"orphan").expect("write orphan");

    let io = make_native_io();
    let buf_pool = AlignedBufPool::with_capacity(4);
    let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));

    let state = recover_shard(
        io.as_ref(),
        &buf_pool,
        &dir.path,
        &wal_dir,
        [0xE2; 16],
        &verifier,
        WalReplayOptions::default(),
    )
    .await
    .expect("fresh recover");

    assert!(state.is_fresh_shard);
    assert!(state.commit_meta.is_none());
    assert_eq!(state.cleaned_tmp_files, vec![orphan.clone()]);
    assert!(!orphan.exists());
    assert!(state.wal_replay.is_clean());
    assert_eq!(state.wal_replay.records().count(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_disk_corrupt_latest_qmeta_falls_back_to_previous_gen() {
    let dir = TempDir::new("fallback");
    let wal_dir = dir.path.join("wal");
    std::fs::create_dir_all(&wal_dir).expect("create wal dir");
    let io = make_native_io();
    let buf_pool = AlignedBufPool::with_capacity(4);
    let shard_uuid = [0xF3; 16];
    // The log since the older commit is still there: only then may that commit be opened.
    let wal_pool = Arc::new(
        WalSegmentPool::new(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            wal_dir.clone(),
            WalSegmentPoolConfig::default(),
        )
        .expect("wal pool"),
    );
    let wal = GroupCommitWal::open(wal_pool, GroupCommitConfig::new(shard_uuid))
        .await
        .expect("open wal");
    let record = WalRecord::index(
        SeqNo::new(1).expect("seq"),
        PrimaryTerm::new(1),
        1,
        None,
        "doc-1".to_owned(),
        vec![b'x'; 16],
    );
    wal.append(1, record).await.expect("append");
    wal.shutdown().await.expect("shutdown wal");

    let mgr = ShardCommitManager::new(
        Arc::clone(&io),
        Arc::clone(&buf_pool),
        dir.path.clone(),
        shard_uuid,
        None,
    );
    let meta1 = CommitMeta::new(
        1,
        shard_uuid,
        PrimaryTerm::new(1),
        SeqNo::new(0).expect("cp"),
        SeqNo::new(0).expect("max"),
        1,
        Vec::new(),
    );
    let meta2 = CommitMeta::new(
        2,
        shard_uuid,
        PrimaryTerm::new(1),
        SeqNo::new(1).expect("cp"),
        SeqNo::new(1).expect("max"),
        1,
        Vec::new(),
    );
    mgr.commit_next(&meta1, &[], None, &NoPinnedSegments)
        .await
        .expect("commit 1");
    mgr.commit_next(&meta2, &[], None, &NoPinnedSegments)
        .await
        .expect("commit 2");

    // Flip a byte in commit gen 2 on real disk.
    let commit2_path = dir.path.join(commit_meta_filename(2));
    let mut raw = std::fs::read(&commit2_path).expect("read commit 2");
    raw[10] ^= 0x55;
    std::fs::write(&commit2_path, raw).expect("write corrupt commit 2");

    let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
    let recovered = recover_shard(
        io.as_ref(),
        &buf_pool,
        &dir.path,
        &wal_dir,
        shard_uuid,
        &verifier,
        WalReplayOptions::default(),
    )
    .await
    .expect("fallback recover");

    assert_eq!(recovered.commit_meta, Some(meta1));
    assert_eq!(recovered.skipped_corrupt_commits.len(), 1);
    assert_eq!(recovered.skipped_corrupt_commits[0].0, 2);
    assert_eq!(recovered.wal_replay.records().count(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_disk_qseg_header_trailer_and_missing_del_quarantine() {
    let dir = TempDir::new("quarantine");
    let wal_dir = dir.path.join("wal");
    std::fs::create_dir_all(&wal_dir).expect("create wal dir");
    let io = make_native_io();
    let buf_pool = AlignedBufPool::with_capacity(4);
    let shard_uuid = [0x42; 16];
    let ulid = [0x88; 16];

    let valid_qseg = build_valid_qseg(ulid, b"real-disk-footer-bytes");
    let qseg_path = dir.path.join("seg_01.qseg");
    let del_path = dir.path.join("seg_01_1.del");
    std::fs::write(&qseg_path, &valid_qseg).expect("write qseg");
    std::fs::write(&del_path, vec![1u8; 32]).expect("write del");

    let meta = CommitMeta::new(
        1,
        shard_uuid,
        PrimaryTerm::new(1),
        SeqNo::new(1).expect("cp"),
        SeqNo::new(1).expect("max"),
        0,
        vec![
            SegmentFileRef::new(
                SegmentUlid::from_bytes(ulid),
                "seg_01.qseg",
                5,
                4,
                valid_qseg.len() as u64,
            )
            .with_del_filename("seg_01_1.del", 1),
        ],
    );
    std::fs::write(
        dir.path.join(commit_meta_filename(1)),
        encode_commit_meta(&meta).expect("encode meta"),
    )
    .expect("write commit");

    let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));

    // Corrupt header CRC32C.
    let mut bad_hdr = valid_qseg.clone();
    bad_hdr[60] ^= 0x80;
    std::fs::write(&qseg_path, bad_hdr).expect("write bad hdr");
    let err = recover_shard(
        io.as_ref(),
        &buf_pool,
        &dir.path,
        &wal_dir,
        shard_uuid,
        &verifier,
        WalReplayOptions::default(),
    )
    .await
    .expect_err("header crc quarantine");
    assert!(matches!(
        err,
        ShardRecoveryError::QuarantineRequired { corrupted_segments, .. }
            if matches!(corrupted_segments.as_slice(), [SegmentCorruption::HeaderCrcMismatch { .. }])
    ));

    // Corrupt trailer footer_xxh3_64.
    let mut bad_trl = valid_qseg.clone();
    let trl = bad_trl.len() - QSEG_TRAILER_LEN;
    bad_trl[trl + 16] ^= 0x80;
    std::fs::write(&qseg_path, bad_trl).expect("write bad trl");
    let err = recover_shard(
        io.as_ref(),
        &buf_pool,
        &dir.path,
        &wal_dir,
        shard_uuid,
        &verifier,
        WalReplayOptions::default(),
    )
    .await
    .expect_err("footer hash quarantine");
    assert!(matches!(
        err,
        ShardRecoveryError::QuarantineRequired { corrupted_segments, .. }
            if matches!(corrupted_segments.as_slice(), [SegmentCorruption::FooterChecksumMismatch { .. }])
    ));

    // Restore valid .qseg, delete .del.
    std::fs::write(&qseg_path, &valid_qseg).expect("restore qseg");
    std::fs::remove_file(&del_path).expect("remove del");
    let err = recover_shard(
        io.as_ref(),
        &buf_pool,
        &dir.path,
        &wal_dir,
        shard_uuid,
        &verifier,
        WalReplayOptions::default(),
    )
    .await
    .expect_err("missing del quarantine");
    assert!(matches!(
        err,
        ShardRecoveryError::QuarantineRequired { corrupted_segments, .. }
            if matches!(corrupted_segments.as_slice(), [SegmentCorruption::MissingAuxiliaryFile { .. }])
    ));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_disk_large_commit_meta_multichunk_roundtrip() {
    let dir = TempDir::new("large_qmeta");
    let wal_dir = dir.path.join("wal");
    let io = make_native_io();
    let buf_pool = AlignedBufPool::with_capacity(4);
    let shard_uuid = [0x99; 16];

    let mut segs = Vec::with_capacity(140);
    for i in 0..140u16 {
        let mut ulid = [0u8; 16];
        ulid[14..16].copy_from_slice(&i.to_be_bytes());
        segs.push(
            SegmentFileRef::new(
                SegmentUlid::from_bytes(ulid),
                format!("seg_{i:04}.qseg"),
                10,
                10,
                8192,
            )
            .with_qvec_filename(format!("seg_{i:04}.qvec"))
            .with_del_filename(format!("seg_{i:04}_1.del"), 1)
            .with_qseg_file_xxh3_128([i as u8; 16]),
        );
    }
    let meta = CommitMeta::new(
        1,
        shard_uuid,
        PrimaryTerm::new(2),
        SeqNo::new(1400).expect("cp"),
        SeqNo::new(1400).expect("max"),
        0,
        segs,
    );
    let encoded_len = encode_commit_meta(&meta).expect("encode").len();
    assert!(encoded_len > 8192);

    let mgr = ShardCommitManager::new(
        Arc::clone(&io),
        Arc::clone(&buf_pool),
        dir.path.clone(),
        shard_uuid,
        None,
    );
    let report = mgr
        .commit_next(&meta, &[], None, &NoPinnedSegments)
        .await
        .expect("commit large");
    let bytes = std::fs::read(&report.commit_path).expect("read large qmeta");
    assert_eq!(decode_commit_meta(&bytes).expect("decode large"), meta);
    assert!(!wal_dir.exists());
    assert_eq!(buf_pool.stats().checked_out, 0);
}
