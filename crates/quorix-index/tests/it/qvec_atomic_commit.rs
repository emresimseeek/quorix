//! Integration tests for `.qseg` Section 6 non-duplication and `.qvec` atomic commit /
//! crash recovery.
//!
//! Scales sizes appropriately so Miri executes cleanly and quickly.

use std::collections::BTreeSet;
use std::future::Future;
use std::path::Path;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use quorix_common::{PrimaryTerm, SegmentUlid, SeqNo};
use quorix_index::{
    OnDiskQvecFieldRef, QsegAndQvecIntegrityVerifier, QsegWriter, SectionKind, VectorLayoutKind,
    VectorSectionReader, VectorSectionWriter, cleanup_orphaned_merge_artifacts, qseg_filename,
    qvec_filename,
};
use quorix_storage::{
    AlignedBufPool, CommitMeta, NoPinnedSegments, OpenFlags, RandomReadWrite, SegmentFileRef,
    SegmentPinSet, ShardCommitManager, ShardRecoveryError, SimFaultKind, SimFaultOp, SimFaultRule,
    SimStorageIo, StorageIo, SyncMode, WalReplayOptions, recover_shard,
};
use quorix_vector::{
    DistanceMetric, QVEC_SECTOR_SIZE, QvecFieldInput, QvecVectorEncoding, QvecWriter,
};

fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(val) => val,
        Poll::Pending => panic!("SimStorageIo future unexpectedly returned Pending"),
    }
}

fn ulid(seed: u8) -> SegmentUlid {
    SegmentUlid::from_bytes([seed; 16])
}

const SHARD_UUID: [u8; 16] = [0xAB; 16];

fn seq_no(v: u64) -> SeqNo {
    SeqNo::new(v).expect("valid seq_no")
}

#[allow(clippy::too_many_arguments)]
fn write_qseg_with_on_disk_ref(
    io: &SimStorageIo,
    pool: &Arc<AlignedBufPool>,
    shard_dir: &Path,
    seg_ulid: SegmentUlid,
    qvec_name: &str,
    dim: u32,
    node_count: u32,
    max_degree: u32,
) -> (String, u64) {
    let mut vec_writer = VectorSectionWriter::new();
    vec_writer
        .add_on_disk_qvec_field(OnDiskQvecFieldRef::new(
            "embedding",
            qvec_name,
            1,
            QvecVectorEncoding::Fp16,
            DistanceMetric::L2,
            dim,
            node_count,
            max_degree,
            None,
        ))
        .unwrap();
    let section_bytes = vec_writer.encode().unwrap();

    // Non-duplication check: Section 6 holds only metadata ref (<= 512 B, raw_fp32_len == 0).
    assert!(
        section_bytes.len() <= 512,
        "Section 6 ({} B) must contain only metadata ref",
        section_bytes.len()
    );
    let raw_fp16_bytes = (dim as usize) * (node_count as usize) * 2;
    if raw_fp16_bytes > 512 {
        assert!(
            section_bytes.len() < raw_fp16_bytes,
            "Section 6 ({} B) must not duplicate raw FP16 vectors ({raw_fp16_bytes} B)",
            section_bytes.len()
        );
    }

    let mut qseg = QsegWriter::new(seg_ulid, node_count).unwrap();
    qseg.add_section(SectionKind::Vectors, section_bytes)
        .unwrap();
    let name = qseg_filename(seg_ulid);
    let path = shard_dir.join(&name);
    let summary = block_on(qseg.write_to_storage(io, pool, &path)).unwrap();
    (name, summary.file_len)
}

fn write_valid_qvec(
    io: &SimStorageIo,
    pool: &Arc<AlignedBufPool>,
    shard_dir: &Path,
    seg_ulid: SegmentUlid,
    dim: usize,
    node_count: usize,
    max_degree: usize,
) -> String {
    let name = qvec_filename(seg_ulid);
    let path = shard_dir.join(&name);
    let vectors: Vec<f32> = (0..node_count * dim).map(|i| (i as f32) * 0.25).collect();
    let neighbors = vec![Vec::new(); node_count];
    let doc_ids: Vec<u32> = (0..node_count).map(|i| i as u32).collect();

    let mut writer = QvecWriter::new(seg_ulid.to_bytes());
    writer
        .add_field(QvecFieldInput {
            field_id: 1,
            dim,
            max_degree,
            encoding: QvecVectorEncoding::Fp16,
            metric: DistanceMetric::L2,
            score_transform: None,
            medoid_node_id: 0,
            doc_ids,
            vectors,
            neighbors,
        })
        .unwrap();
    block_on(writer.write_to_path(io, pool, &path)).unwrap();
    name
}

fn flip_qvec_byte(io: &SimStorageIo, pool: &Arc<AlignedBufPool>, path: &Path, offset: u64) {
    block_on(async {
        let sector_off = (offset / QVEC_SECTOR_SIZE as u64) * QVEC_SECTOR_SIZE as u64;
        let in_sector = (offset - sector_off) as usize;
        let file = io.open_direct(path, OpenFlags::read_write()).await.unwrap();
        let buf = pool.acquire(QVEC_SECTOR_SIZE);
        let (res, mut buf) = file.read_at(sector_off, QVEC_SECTOR_SIZE, buf).await;
        assert_eq!(res.unwrap(), QVEC_SECTOR_SIZE);
        let mut bytes = buf.as_slice().to_vec();
        bytes[in_sector] ^= 0x40;
        buf.copy_from_slice(&bytes);
        let (res, _buf) = file.write_at(sector_off, buf, SyncMode::None).await;
        assert_eq!(res.unwrap(), QVEC_SECTOR_SIZE);
        file.fsync().await.unwrap();
    });
}

fn list_filenames(io: &SimStorageIo, dir: &Path) -> BTreeSet<String> {
    block_on(io.read_dir(dir))
        .unwrap()
        .into_iter()
        .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .collect()
}

struct StaticPins {
    pinned: BTreeSet<String>,
}

impl SegmentPinSet for StaticPins {
    fn is_pinned(&self, filename: &str) -> bool {
        self.pinned.contains(filename)
    }
}

#[test]
fn on_disk_section6_stores_zero_raw_vectors() {
    let seg_ulid = ulid(0x11);
    let qvec_name = qvec_filename(seg_ulid);
    assert!(qvec_name.starts_with("seg_"));
    assert!(qvec_name.ends_with(".qvec"));
    assert_eq!(qvec_name.len(), 4 + 32 + 5);

    let mut writer = VectorSectionWriter::new();
    let mut bad_ref = OnDiskQvecFieldRef::new(
        "vec",
        &qvec_name,
        1,
        QvecVectorEncoding::Fp16,
        DistanceMetric::L2,
        1536,
        100,
        64,
        None,
    );
    bad_ref.raw_fp32_len = 16;
    assert!(writer.add_on_disk_qvec_field(bad_ref).is_err());

    let good_ref = OnDiskQvecFieldRef::new(
        "vec",
        &qvec_name,
        1,
        QvecVectorEncoding::Fp16,
        DistanceMetric::L2,
        1536,
        100,
        64,
        None,
    );
    writer.add_on_disk_qvec_field(good_ref.clone()).unwrap();
    let encoded = writer.encode().unwrap();

    // Directory layout tag must equal OnDiskQvec (4).
    let layout_raw = u32::from_le_bytes(encoded[64..68].try_into().unwrap());
    assert_eq!(layout_raw, VectorLayoutKind::OnDiskQvec as u32);
    assert!(encoded.len() < 512);

    let decoded = VectorSectionReader::decode(&encoded).unwrap();
    assert_eq!(decoded.len(), 1);
    assert!(!decoded.is_empty());
    let roundtrip = decoded.on_disk_qvec_field("vec").unwrap();
    assert_eq!(roundtrip, &good_ref);
    assert_eq!(roundtrip.raw_fp32_len, 0);
}

#[test]
fn atomic_commit_and_power_loss_preserves_qseg_and_qvec() {
    let io = Arc::new(SimStorageIo::new());
    let pool = Arc::new(AlignedBufPool::with_capacity(8));
    let shard_dir = Path::new("/shard_ok");
    let wal_dir = Path::new("/shard_ok_wal");
    io.create_dir_all(shard_dir).unwrap();
    io.create_dir_all(wal_dir).unwrap();

    let seg_ulid = ulid(0x01);
    let dim = if cfg!(miri) { 64 } else { 256 };

    let qvec_name = write_valid_qvec(&io, &pool, shard_dir, seg_ulid, dim, 4, 8);
    let (qseg_name, qseg_len) = write_qseg_with_on_disk_ref(
        &io, &pool, shard_dir, seg_ulid, &qvec_name, dim as u32, 4, 8,
    );

    let seg_ref = SegmentFileRef::new(seg_ulid, qseg_name.clone(), 4, 4, qseg_len)
        .with_qvec_filename(qvec_name.clone());
    let manager = ShardCommitManager::new(
        Arc::clone(&io),
        Arc::clone(&pool),
        shard_dir.to_path_buf(),
        SHARD_UUID,
        None,
    );
    let meta = CommitMeta::new(
        1,
        SHARD_UUID,
        PrimaryTerm::new(1),
        seq_no(4),
        seq_no(4),
        0,
        vec![seg_ref],
    );
    let new_files = vec![shard_dir.join(&qseg_name), shard_dir.join(&qvec_name)];
    block_on(manager.commit_next(&meta, &new_files, None, &NoPinnedSegments)).unwrap();

    // Simulate power loss after durable commit.
    let _report = io.simulate_power_loss(42);

    let verifier = QsegAndQvecIntegrityVerifier::new(Arc::clone(&pool));
    let recovered = block_on(recover_shard(
        io.as_ref(),
        &pool,
        shard_dir,
        wal_dir,
        SHARD_UUID,
        &verifier,
        WalReplayOptions::default(),
    ))
    .unwrap();
    let rec_meta = recovered.commit_meta.expect("recovered commit meta");
    assert_eq!(rec_meta.commit_gen, 1);
    assert_eq!(
        rec_meta.segments[0].qvec_filename.as_deref(),
        Some(qvec_name.as_str())
    );
    assert_eq!(io.stats().mmaps, 0, ".qvec must never be mmapped");
}

#[test]
fn crash_before_qmeta_rename_recovers_prior_commit_and_removes_orphan_qvec() {
    let io = Arc::new(SimStorageIo::new());
    let pool = Arc::new(AlignedBufPool::with_capacity(8));
    let shard_dir = Path::new("/shard_crash");
    let wal_dir = Path::new("/shard_crash_wal");
    io.create_dir_all(shard_dir).unwrap();
    io.create_dir_all(wal_dir).unwrap();

    let manager = ShardCommitManager::new(
        Arc::clone(&io),
        Arc::clone(&pool),
        shard_dir.to_path_buf(),
        SHARD_UUID,
        None,
    );
    let verifier = QsegAndQvecIntegrityVerifier::new(Arc::clone(&pool));

    // Generation 1 commits cleanly.
    let u1 = ulid(0x10);
    let qvec1 = write_valid_qvec(&io, &pool, shard_dir, u1, 64, 2, 8);
    let (qseg1, len1) = write_qseg_with_on_disk_ref(&io, &pool, shard_dir, u1, &qvec1, 64, 2, 8);
    let meta1 = CommitMeta::new(
        1,
        SHARD_UUID,
        PrimaryTerm::new(1),
        seq_no(2),
        seq_no(2),
        0,
        vec![SegmentFileRef::new(u1, qseg1.clone(), 2, 2, len1).with_qvec_filename(qvec1.clone())],
    );
    let new_files1 = vec![shard_dir.join(&qseg1), shard_dir.join(&qvec1)];
    block_on(manager.commit_next(&meta1, &new_files1, None, &NoPinnedSegments)).unwrap();

    // Generation 2 writes .qvec + .qseg then crashes during atomic_rename of commit_2.qmeta.
    let u2 = ulid(0x20);
    let qvec2 = write_valid_qvec(&io, &pool, shard_dir, u2, 64, 2, 8);
    let (qseg2, len2) = write_qseg_with_on_disk_ref(&io, &pool, shard_dir, u2, &qvec2, 64, 2, 8);
    let meta2 = CommitMeta::new(
        2,
        SHARD_UUID,
        PrimaryTerm::new(1),
        seq_no(4),
        seq_no(4),
        0,
        vec![SegmentFileRef::new(u2, qseg2.clone(), 2, 2, len2).with_qvec_filename(qvec2.clone())],
    );

    io.inject_fault(SimFaultRule {
        op: SimFaultOp::AtomicRename,
        kind: SimFaultKind::Io,
        path_contains: Some("commit_0000000000000002.qmeta".to_owned()),
        remaining: Some(1),
    });
    let new_files2 = vec![shard_dir.join(&qseg2), shard_dir.join(&qvec2)];
    assert!(block_on(manager.commit_next(&meta2, &new_files2, None, &NoPinnedSegments)).is_err());
    io.clear_faults();

    let recovered = block_on(recover_shard(
        io.as_ref(),
        &pool,
        shard_dir,
        wal_dir,
        SHARD_UUID,
        &verifier,
        WalReplayOptions::default(),
    ))
    .unwrap();
    let rec_meta = recovered.commit_meta.expect("recovered commit meta");
    assert_eq!(rec_meta.commit_gen, 1);

    let cleanup = block_on(cleanup_orphaned_merge_artifacts(
        io.as_ref(),
        shard_dir,
        Some(&rec_meta),
        &NoPinnedSegments,
    ))
    .unwrap();
    assert_eq!(cleanup.removed_files.len(), 2);

    let files = list_filenames(&io, shard_dir);
    assert!(files.contains(&qvec1));
    assert!(files.contains(&qseg1));
    assert!(!files.contains(&qvec2));
    assert!(!files.contains(&qseg2));
}

#[test]
fn corrupted_qvec_or_ulid_mismatch_triggers_quarantine() {
    let pool = Arc::new(AlignedBufPool::with_capacity(8));
    let shard_dir = Path::new("/shard_corrupt");
    let wal_dir = Path::new("/shard_corrupt_wal");
    let verifier = QsegAndQvecIntegrityVerifier::new(Arc::clone(&pool));

    // Case A: header CRC corruption.
    {
        let io = Arc::new(SimStorageIo::new());
        io.create_dir_all(shard_dir).unwrap();
        io.create_dir_all(wal_dir).unwrap();
        let u1 = ulid(0x31);
        let qvec1 = write_valid_qvec(&io, &pool, shard_dir, u1, 32, 2, 4);
        let (qseg1, len1) =
            write_qseg_with_on_disk_ref(&io, &pool, shard_dir, u1, &qvec1, 32, 2, 4);
        let manager = ShardCommitManager::new(
            Arc::clone(&io),
            Arc::clone(&pool),
            shard_dir.to_path_buf(),
            SHARD_UUID,
            None,
        );
        let meta = CommitMeta::new(
            1,
            SHARD_UUID,
            PrimaryTerm::new(1),
            seq_no(2),
            seq_no(2),
            0,
            vec![
                SegmentFileRef::new(u1, qseg1.clone(), 2, 2, len1)
                    .with_qvec_filename(qvec1.clone()),
            ],
        );
        let new_files = vec![shard_dir.join(&qseg1), shard_dir.join(&qvec1)];
        block_on(manager.commit_next(&meta, &new_files, None, &NoPinnedSegments)).unwrap();
        flip_qvec_byte(&io, &pool, &shard_dir.join(&qvec1), 20);
        let err = block_on(recover_shard(
            io.as_ref(),
            &pool,
            shard_dir,
            wal_dir,
            SHARD_UUID,
            &verifier,
            WalReplayOptions::default(),
        ))
        .expect_err("must quarantine corrupted .qvec header");
        assert!(matches!(err, ShardRecoveryError::QuarantineRequired { .. }));
    }

    // Case B: mismatched segment ULID inside .qvec header.
    {
        let io = Arc::new(SimStorageIo::new());
        io.create_dir_all(shard_dir).unwrap();
        io.create_dir_all(wal_dir).unwrap();
        let u_seg = ulid(0x41);
        let u_other = ulid(0x42);
        let wrong_qvec_path = shard_dir.join(qvec_filename(u_other));
        let expected_qvec_name = qvec_filename(u_seg);
        let _ = write_valid_qvec(&io, &pool, shard_dir, u_other, 32, 2, 4);
        block_on(io.atomic_rename(&wrong_qvec_path, &shard_dir.join(&expected_qvec_name))).unwrap();
        let (qseg1, len1) = write_qseg_with_on_disk_ref(
            &io,
            &pool,
            shard_dir,
            u_seg,
            &expected_qvec_name,
            32,
            2,
            4,
        );
        let manager = ShardCommitManager::new(
            Arc::clone(&io),
            Arc::clone(&pool),
            shard_dir.to_path_buf(),
            SHARD_UUID,
            None,
        );
        let meta = CommitMeta::new(
            1,
            SHARD_UUID,
            PrimaryTerm::new(1),
            seq_no(2),
            seq_no(2),
            0,
            vec![
                SegmentFileRef::new(u_seg, qseg1.clone(), 2, 2, len1)
                    .with_qvec_filename(expected_qvec_name.clone()),
            ],
        );
        let new_files = vec![shard_dir.join(&qseg1), shard_dir.join(&expected_qvec_name)];
        block_on(manager.commit_next(&meta, &new_files, None, &NoPinnedSegments)).unwrap();
        let err = block_on(recover_shard(
            io.as_ref(),
            &pool,
            shard_dir,
            wal_dir,
            SHARD_UUID,
            &verifier,
            WalReplayOptions::default(),
        ))
        .expect_err("must quarantine ULID mismatch");
        assert!(matches!(err, ShardRecoveryError::QuarantineRequired { .. }));
    }
}

#[test]
fn superseded_qvec_gc_respects_pin_set() {
    let io = Arc::new(SimStorageIo::new());
    let pool = Arc::new(AlignedBufPool::with_capacity(8));
    let shard_dir = Path::new("/shard_gc");
    io.create_dir_all(shard_dir).unwrap();

    let manager = ShardCommitManager::new(
        Arc::clone(&io),
        Arc::clone(&pool),
        shard_dir.to_path_buf(),
        SHARD_UUID,
        None,
    )
    .with_retain_previous_commits(0);

    // Commit 1 with seg u1.
    let u1 = ulid(0x51);
    let qvec1 = write_valid_qvec(&io, &pool, shard_dir, u1, 32, 2, 4);
    let (qseg1, len1) = write_qseg_with_on_disk_ref(&io, &pool, shard_dir, u1, &qvec1, 32, 2, 4);
    let meta1 = CommitMeta::new(
        1,
        SHARD_UUID,
        PrimaryTerm::new(1),
        seq_no(2),
        seq_no(2),
        0,
        vec![SegmentFileRef::new(u1, qseg1.clone(), 2, 2, len1).with_qvec_filename(qvec1.clone())],
    );
    let new_files1 = vec![shard_dir.join(&qseg1), shard_dir.join(&qvec1)];
    block_on(manager.commit_next(&meta1, &new_files1, None, &NoPinnedSegments)).unwrap();

    // Commit 2 replaces u1 with u2 while u1's .qvec is pinned.
    let u2 = ulid(0x52);
    let qvec2 = write_valid_qvec(&io, &pool, shard_dir, u2, 32, 2, 4);
    let (qseg2, len2) = write_qseg_with_on_disk_ref(&io, &pool, shard_dir, u2, &qvec2, 32, 2, 4);
    let meta2 = CommitMeta::new(
        2,
        SHARD_UUID,
        PrimaryTerm::new(1),
        seq_no(4),
        seq_no(4),
        0,
        vec![SegmentFileRef::new(u2, qseg2.clone(), 2, 2, len2).with_qvec_filename(qvec2.clone())],
    );
    let pins = StaticPins {
        pinned: [qvec1.clone()].into_iter().collect(),
    };
    let new_files2 = vec![shard_dir.join(&qseg2), shard_dir.join(&qvec2)];
    block_on(manager.commit_next(&meta2, &new_files2, None, &pins)).unwrap();
    assert!(
        list_filenames(&io, shard_dir).contains(&qvec1),
        "pinned superseded .qvec must be retained"
    );

    // Commit 3 replaces u2 with u3 without pins -> u1's .qvec is removed.
    let u3 = ulid(0x53);
    let qvec3 = write_valid_qvec(&io, &pool, shard_dir, u3, 32, 2, 4);
    let (qseg3, len3) = write_qseg_with_on_disk_ref(&io, &pool, shard_dir, u3, &qvec3, 32, 2, 4);
    let meta3 = CommitMeta::new(
        3,
        SHARD_UUID,
        PrimaryTerm::new(1),
        seq_no(6),
        seq_no(6),
        0,
        vec![SegmentFileRef::new(u3, qseg3.clone(), 2, 2, len3).with_qvec_filename(qvec3.clone())],
    );
    let new_files3 = vec![shard_dir.join(&qseg3), shard_dir.join(&qvec3)];
    block_on(manager.commit_next(&meta3, &new_files3, None, &NoPinnedSegments)).unwrap();
    let files = list_filenames(&io, shard_dir);
    assert!(
        !files.contains(&qvec1),
        "unpinned superseded .qvec must be deleted"
    );
    assert!(files.contains(&qvec3));
}
