//! Crash-consistency Deterministic Simulation Testing (DST) for merge compaction, `.del`
//! persistence, `commit_<gen>.qmeta` atomic publication, `recover_shard`, and startup
//! `cleanup_orphaned_merge_artifacts`.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks), zero OS syscalls,
//! Miri-compatible.

#![deny(unsafe_code)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[cfg(not(miri))]
use quorix_common::ThreadPoolRegistry;
#[cfg(miri)]
use quorix_common::{BoundedCpuPool, PoolConfig, PoolKind};
use quorix_common::{PrimaryTerm, QuorixRng, SegmentUlid, SeqNo, SimRng};
use quorix_index::{
    CompactionOptions, DelAwareSegmentVerifier, DeleteApplyOutcome, IdEntry, IdPrimaryIndexReader,
    IdPrimaryIndexWriter, LiveDocs, MergePoolHandle, QsegReader, QsegWriter, SectionKind,
    ShardMergeCoordinator, TieredMergePolicy, cleanup_orphaned_merge_artifacts, del_filename,
    del_temp_filename, qseg_filename,
};
#[cfg(not(miri))]
use quorix_index::{
    FieldInfoEntry, FieldInfosProto, PostingInput, PostingsSectionWriter, StoredCompressionCodec,
    StoredFieldsConfig, StoredFieldsWriter, TermDictSectionWriter, TermMeta,
};
#[cfg(not(miri))]
use quorix_storage::QsegHeaderTrailerVerifier;
use quorix_storage::{
    AlignedBufPool, CommitMeta, NoPinnedSegments, OpenFlags, PAGE_SIZE, RandomReadWrite,
    SegmentFileRef, SegmentPinSet, ShardCommitManager, SimFaultConfig, SimFaultKind, SimFaultOp,
    SimFaultRule, SimStorageIo, StorageIo, SyncMode, WalReplayOptions, is_orphan_temp_filename,
    recover_shard,
};

const DST_SEEDS: u64 = if cfg!(miri) { 3 } else { 200 };

fn make_merge_pool() -> MergePoolHandle {
    #[cfg(miri)]
    {
        let pool = BoundedCpuPool::new(PoolKind::Merge, PoolConfig::new(1, 16).expect("cfg"))
            .expect("merge pool");
        MergePoolHandle::from_pool(Arc::new(pool)).expect("merge handle")
    }
    #[cfg(not(miri))]
    {
        let registry = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("registry"));
        MergePoolHandle::from_registry(registry)
    }
}

fn new_rt() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("tokio current_thread runtime")
}

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0xBF58_476D_1CE4_E5B9).to_be_bytes());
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
        .expect("open buffered");
    let mut offset = 0usize;
    while offset < bytes.len() {
        let mut buf = buf_pool.acquire(PAGE_SIZE);
        let take = (bytes.len() - offset).min(buf.cap());
        buf.copy_from_slice(&bytes[offset..offset + take]);
        let sync = if offset + take == bytes.len() {
            SyncMode::Dsync
        } else {
            SyncMode::None
        };
        let (res, ret) = file.write_at(offset as u64, buf, sync).await;
        drop(ret);
        let written = res.expect("write_at");
        assert_eq!(written, take);
        offset += written;
    }
    drop(file);
}

fn build_segment(ulid: SegmentUlid, prefix: &str, doc_count: u32) -> (Vec<u8>, SegmentFileRef) {
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("qseg");
    let mut id_w = IdPrimaryIndexWriter::new();
    #[cfg(not(miri))]
    let (mut sf, mut post_w, mut td_w, mut postings) = (
        StoredFieldsWriter::new(
            StoredFieldsConfig::default()
                .with_compression(StoredCompressionCodec::Lz4)
                .with_target_block_bytes(256),
        )
        .expect("sf"),
        PostingsSectionWriter::new(),
        TermDictSectionWriter::new(),
        Vec::with_capacity(doc_count as usize),
    );

    for d in 0..doc_count {
        let id = format!("{prefix}-{d:03}");
        #[cfg(not(miri))]
        {
            sf.append_raw_utf8(format!(r#"{{"id":"{id}"}}"#).as_bytes())
                .expect("append");
            postings.push(PostingInput::new(d, 1, 0));
        }
        id_w.add(
            id,
            IdEntry::new(d, 1, seq_no(u64::from(d)), PrimaryTerm::new(1)).expect("e"),
        )
        .expect("id");
    }
    #[cfg(not(miri))]
    {
        if doc_count > 0 {
            let pm = post_w.write_term(&postings, true).expect("pm");
            td_w.write_field(
                1,
                u64::from(doc_count),
                std::iter::once((prefix.as_bytes(), TermMeta::from(&pm))),
            )
            .expect("td");
            qseg.add_section(
                SectionKind::TermDictFst,
                td_w.finish().expect("td finish").0,
            )
            .expect("s1");
            qseg.add_section(SectionKind::Postings, post_w.finish())
                .expect("s2");
        }
        qseg.add_section(SectionKind::StoredFields, sf.finish().expect("sf finish"))
            .expect("s7");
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
        .expect("fi");
    }
    id_w.write_to_qseg(&mut qseg).expect("s10");
    let (bytes, summary) = qseg.into_bytes().expect("bytes");
    (bytes, summary.to_segment_file_ref())
}

fn read_live_ids_from_commit(
    rt: &tokio::runtime::Runtime,
    io: &SimStorageIo,
    buf_pool: &Arc<AlignedBufPool>,
    shard_dir: &std::path::Path,
    meta: &CommitMeta,
) -> BTreeSet<String> {
    let mut ids = BTreeSet::new();
    for seg_ref in &meta.segments {
        let qseg = rt
            .block_on(QsegReader::open_from_storage(
                io,
                &shard_dir.join(&seg_ref.qseg_filename),
            ))
            .expect("open recovered qseg");
        assert_eq!(qseg.doc_count(), seg_ref.doc_count);
        let ld = if let Some(del_name) = &seg_ref.del_filename {
            rt.block_on(LiveDocs::read_from_storage(
                io,
                buf_pool,
                &shard_dir.join(del_name),
            ))
            .expect("open recovered del")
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
            let (id, entry) = item.expect("id entry");
            if ld.is_live(entry.doc_id) {
                assert!(
                    ids.insert(id.to_owned()),
                    "duplicate live id after recovery"
                );
            }
        }
    }
    ids
}

#[allow(clippy::too_many_arguments)]
fn seed_shard(
    rt: &tokio::runtime::Runtime,
    io: &Arc<SimStorageIo>,
    buf_pool: &Arc<AlignedBufPool>,
    shard_dir: &Path,
    wal_dir: &Path,
    shard_uuid: [u8; 16],
    base_seed: u64,
    docs_per_seg: u32,
) -> (Vec<SegmentUlid>, CommitMeta, BTreeSet<String>) {
    io.create_dir_all(wal_dir).expect("create dirs");
    let mut refs = Vec::new();
    let mut ulids = Vec::new();
    let mut ids = BTreeSet::new();
    for i in 0..2u64 {
        let u = ulid_from_seed(base_seed + i);
        let prefix = format!("s{i}");
        let (bytes, r) = build_segment(u, &prefix, docs_per_seg);
        rt.block_on(write_file_bytes(
            io,
            buf_pool,
            &shard_dir.join(&r.qseg_filename),
            &bytes,
        ));
        for d in 0..docs_per_seg {
            ids.insert(format!("{prefix}-{d:03}"));
        }
        ulids.push(u);
        refs.push(r);
    }
    let mgr = ShardCommitManager::new(
        Arc::clone(io),
        Arc::clone(buf_pool),
        shard_dir.to_path_buf(),
        shard_uuid,
        None,
    );
    let meta = CommitMeta::new(
        1,
        shard_uuid,
        PrimaryTerm::new(1),
        seq_no(20),
        seq_no(20),
        0,
        refs,
    );
    rt.block_on(mgr.commit_next(&meta, &[], None, &NoPinnedSegments))
        .expect("seed commit");
    rt.block_on(io.fsync_dir(shard_dir))
        .expect("fsync seed dir");
    (ulids, meta, ids)
}

#[test]
fn targeted_fault_injection_across_every_merge_and_commit_phase() {
    #[cfg(not(miri))]
    let cases: &[(&str, SimFaultRule)] = &[
        (
            "qseg_tmp_write_eio",
            SimFaultRule::one_shot(SimFaultOp::WriteAt, SimFaultKind::Io)
                .with_path_filter(".qseg.tmp"),
        ),
        (
            "qseg_tmp_write_enospc",
            SimFaultRule::one_shot(SimFaultOp::WriteAt, SimFaultKind::NoSpace)
                .with_path_filter(".qseg.tmp"),
        ),
        (
            "qseg_tmp_fsync_eio",
            SimFaultRule::one_shot(SimFaultOp::Fsync, SimFaultKind::Io)
                .with_path_filter(".qseg.tmp"),
        ),
        (
            "qseg_tmp_rename_eio",
            SimFaultRule::one_shot(SimFaultOp::AtomicRename, SimFaultKind::Io)
                .with_path_filter(".qseg.tmp"),
        ),
        (
            "qseg_dir_fsync_eio",
            SimFaultRule::one_shot(SimFaultOp::FsyncDir, SimFaultKind::Io),
        ),
        (
            "del_tmp_write_eio",
            SimFaultRule::one_shot(SimFaultOp::WriteAt, SimFaultKind::Io)
                .with_path_filter(".del.tmp"),
        ),
        (
            "del_tmp_write_enospc",
            SimFaultRule::one_shot(SimFaultOp::WriteAt, SimFaultKind::NoSpace)
                .with_path_filter(".del.tmp"),
        ),
        (
            "del_tmp_fsync_eio",
            SimFaultRule::one_shot(SimFaultOp::Fsync, SimFaultKind::Io)
                .with_path_filter(".del.tmp"),
        ),
        (
            "del_tmp_rename_eio",
            SimFaultRule::one_shot(SimFaultOp::AtomicRename, SimFaultKind::Io)
                .with_path_filter(".del.tmp"),
        ),
        (
            "qmeta_tmp_write_eio",
            SimFaultRule::one_shot(SimFaultOp::WriteAt, SimFaultKind::Io)
                .with_path_filter(".qmeta.tmp"),
        ),
        (
            "qmeta_tmp_write_enospc",
            SimFaultRule::one_shot(SimFaultOp::WriteAt, SimFaultKind::NoSpace)
                .with_path_filter(".qmeta.tmp"),
        ),
        (
            "qmeta_tmp_fsync_eio",
            SimFaultRule::one_shot(SimFaultOp::Fsync, SimFaultKind::Io)
                .with_path_filter(".qmeta.tmp"),
        ),
        (
            "qmeta_tmp_rename_eio",
            SimFaultRule::one_shot(SimFaultOp::AtomicRename, SimFaultKind::Io)
                .with_path_filter(".qmeta.tmp"),
        ),
        (
            "qmeta_dir_fsync_eio",
            SimFaultRule::one_shot(SimFaultOp::FsyncDir, SimFaultKind::Io)
                .with_path_filter("shard_fault"),
        ),
    ];
    #[cfg(miri)]
    let cases: &[(&str, SimFaultRule)] = &[
        (
            "qseg_tmp_write_enospc",
            SimFaultRule::one_shot(SimFaultOp::WriteAt, SimFaultKind::NoSpace)
                .with_path_filter(".qseg.tmp"),
        ),
        (
            "del_tmp_fsync_eio",
            SimFaultRule::one_shot(SimFaultOp::Fsync, SimFaultKind::Io)
                .with_path_filter(".del.tmp"),
        ),
        (
            "qmeta_tmp_rename_eio",
            SimFaultRule::one_shot(SimFaultOp::AtomicRename, SimFaultKind::Io)
                .with_path_filter(".qmeta.tmp"),
        ),
    ];

    let rt = new_rt();
    let merge_pool = make_merge_pool();
    let docs_per_seg = if cfg!(miri) { 2 } else { 10 };

    for (idx, (label, rule)) in cases.iter().enumerate() {
        let io = Arc::new(SimStorageIo::new());
        let buf_pool = AlignedBufPool::new();
        let shard_dir = PathBuf::from(format!("/shard_fault_{label}"));
        let wal_dir = shard_dir.join("wal");
        let shard_uuid = [(idx + 1) as u8; 16];
        let (ulids, meta0, initial_ids) = seed_shard(
            &rt,
            &io,
            &buf_pool,
            &shard_dir,
            &wal_dir,
            shard_uuid,
            100 + idx as u64 * 10,
            docs_per_seg,
        );

        let coord = rt
            .block_on(ShardMergeCoordinator::from_commit_meta(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                shard_dir.clone(),
                meta0,
                merge_pool.clone(),
                TieredMergePolicy::with_defaults(),
                CompactionOptions::default(),
            ))
            .expect("coord");

        assert!(matches!(
            coord.apply_delete(ulids[0], 0).expect("del"),
            DeleteApplyOutcome::Deleted { .. }
        ));
        assert!(matches!(
            coord.apply_delete(ulids[0], 1).expect("del"),
            DeleteApplyOutcome::Deleted { .. }
        ));
        let mut expected_post_del = initial_ids.clone();
        expected_post_del.remove("s0-000");
        expected_post_del.remove("s0-001");

        io.inject_fault(rule.clone());
        let op_res = if label.starts_with("del_tmp_") {
            rt.block_on(coord.flush_pending_deletes(None, &NoPinnedSegments))
                .map(|_| ())
        } else {
            let out = ulid_from_seed(500 + idx as u64);
            rt.block_on(coord.execute_merge(&ulids, out, None, &NoPinnedSegments))
                .map(|_| ())
        };
        assert!(
            op_res.is_err(),
            "fault rule '{label}' must trigger an error"
        );
        io.clear_faults();

        // Simulate abrupt power loss and recover with both verifiers.
        let _ = io.simulate_power_loss(0xCAFE_BABE_0000_0000u64 + idx as u64);

        let del_verifier = DelAwareSegmentVerifier::new(Arc::clone(&buf_pool));
        let rec_del = rt
            .block_on(recover_shard(
                io.as_ref(),
                &buf_pool,
                &shard_dir,
                &wal_dir,
                shard_uuid,
                &del_verifier,
                WalReplayOptions::default(),
            ))
            .expect("recover with DelAwareSegmentVerifier");
        let meta_rec = rec_del.commit_meta.expect("valid commit meta");
        #[cfg(not(miri))]
        {
            let qseg_verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
            let rec_qseg = rt
                .block_on(recover_shard(
                    io.as_ref(),
                    &buf_pool,
                    &shard_dir,
                    &wal_dir,
                    shard_uuid,
                    &qseg_verifier,
                    WalReplayOptions::default(),
                ))
                .expect("recover with QsegHeaderTrailerVerifier");
            assert_eq!(meta_rec, rec_qseg.commit_meta.expect("same meta"));
        }
        let recovered_ids =
            read_live_ids_from_commit(&rt, io.as_ref(), &buf_pool, &shard_dir, &meta_rec);
        assert!(
            recovered_ids == initial_ids || recovered_ids == expected_post_del,
            "case '{label}' recovered unexpected id set: {recovered_ids:?}"
        );

        let _cleanup = rt
            .block_on(cleanup_orphaned_merge_artifacts(
                io.as_ref(),
                &shard_dir,
                Some(&meta_rec),
                &NoPinnedSegments,
            ))
            .expect("cleanup");

        let referenced = meta_rec.referenced_filenames();
        for entry in rt.block_on(io.read_dir(&shard_dir)).expect("read_dir") {
            let name = entry.file_name().and_then(|n| n.to_str()).expect("utf8");
            if name == "wal" || name.ends_with(".qmeta") {
                continue;
            }
            assert!(
                !is_orphan_temp_filename(name),
                "orphan temp survived cleanup: {name}"
            );
            assert!(
                referenced.contains(name),
                "unreferenced artifact survived cleanup in case '{label}': {name}"
            );
        }
        assert_eq!(
            coord.delete_queue().active_merge_count(),
            0,
            "failed merge must abort cleanly"
        );
        assert_eq!(buf_pool.stats().checked_out, 0);
    }
}

#[test]
fn multi_seed_probabilistic_merge_crash_dst() {
    let rt = new_rt();
    let merge_pool = make_merge_pool();
    let docs_per_seg = if cfg!(miri) { 3 } else { 8 };
    let mut injected_failures = 0usize;
    let mut clean_commits = 0usize;

    for seed in 0..DST_SEEDS {
        let mut rng = SimRng::from_seed(0x9E37_79B9_7F4A_7C15u64 ^ seed.wrapping_mul(1_000_003));
        let io = Arc::new(SimStorageIo::new());
        let buf_pool = AlignedBufPool::new();
        let shard_dir = PathBuf::from(format!("/dst_shard_{seed}"));
        let wal_dir = shard_dir.join("wal");
        let shard_uuid = [((seed % 250) + 1) as u8; 16];

        let (ulids, meta0, initial_ids) = seed_shard(
            &rt,
            &io,
            &buf_pool,
            &shard_dir,
            &wal_dir,
            shard_uuid,
            10_000 + seed * 100,
            docs_per_seg,
        );

        let coord = rt
            .block_on(ShardMergeCoordinator::from_commit_meta(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                shard_dir.clone(),
                meta0,
                merge_pool.clone(),
                TieredMergePolicy::with_defaults(),
                CompactionOptions::default(),
            ))
            .expect("coord");

        let mut after_del_ids = initial_ids.clone();
        for &(seg_idx, doc_id) in &[(0usize, 0u32), (1, 1)] {
            coord.apply_delete(ulids[seg_idx], doc_id).expect("del");
            after_del_ids.remove(&format!("s{seg_idx}-{doc_id:03}"));
        }

        let mut fault_cfg = SimFaultConfig::disabled();
        fault_cfg.seed = rng.next_u64();
        fault_cfg.write_eio_ppm = 120_000;
        fault_cfg.write_enospc_ppm = 60_000;
        fault_cfg.fsync_eio_ppm = 120_000;
        fault_cfg.fsync_dir_eio_ppm = 120_000;
        fault_cfg.rename_eio_ppm = 120_000;
        io.set_fault_config(fault_cfg);

        let mut valid_states = vec![initial_ids, after_del_ids.clone()];
        let out1 = ulid_from_seed(50_000 + seed);
        match rt.block_on(coord.flush_pending_deletes(None, &NoPinnedSegments)) {
            Ok(_) => clean_commits += 1,
            Err(_) => injected_failures += 1,
        }
        if rt
            .block_on(coord.execute_merge(&ulids, out1, None, &NoPinnedSegments))
            .is_err()
        {
            injected_failures += 1;
        } else {
            clean_commits += 1;
            valid_states.push(after_del_ids);
        }

        io.set_fault_config(SimFaultConfig::disabled());
        let _ = io.simulate_power_loss(rng.next_u64());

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
            .expect("recover must never fail with corruption");
        let meta_rec = recovered.commit_meta.expect("commit meta preserved");
        let rec_ids = read_live_ids_from_commit(&rt, io.as_ref(), &buf_pool, &shard_dir, &meta_rec);
        assert!(
            valid_states.contains(&rec_ids),
            "seed {seed} recovered invalid document set: {rec_ids:?}"
        );

        rt.block_on(cleanup_orphaned_merge_artifacts(
            io.as_ref(),
            &shard_dir,
            Some(&meta_rec),
            &NoPinnedSegments,
        ))
        .expect("cleanup");
        let referenced = meta_rec.referenced_filenames();
        for entry in rt.block_on(io.read_dir(&shard_dir)).expect("read_dir") {
            let name = entry.file_name().and_then(|n| n.to_str()).expect("utf8");
            if name == "wal" || name.ends_with(".qmeta") {
                continue;
            }
            assert!(
                !is_orphan_temp_filename(name),
                "seed {seed}: orphan temp remained: {name}"
            );
            assert!(
                referenced.contains(name),
                "seed {seed}: orphan artifact remained: {name}"
            );
        }
        assert_eq!(buf_pool.stats().checked_out, 0);
    }

    assert!(injected_failures > 0, "DST must exercise fault paths");
    assert!(clean_commits > 0, "DST must also observe clean commits");
}

struct SinglePinnedSet {
    pinned: String,
}

impl SegmentPinSet for SinglePinnedSet {
    fn is_pinned(&self, filename: &str) -> bool {
        filename == self.pinned
    }
}

#[test]
fn cleanup_orphaned_merge_artifacts_respects_segment_pins() {
    let rt = new_rt();
    let io = SimStorageIo::new();
    let buf_pool = AlignedBufPool::new();
    let shard_dir = PathBuf::from("/shard_pins");
    io.create_dir_all(&shard_dir).expect("mkdir");

    let live_u = ulid_from_seed(9001);
    let orphan_u = ulid_from_seed(9002);
    let pinned_u = ulid_from_seed(9003);
    #[cfg(not(miri))]
    let ((live_bytes, live_ref), (orphan_bytes, orphan_ref), (pinned_bytes, pinned_ref)) = (
        build_segment(live_u, "live", 3),
        build_segment(orphan_u, "orph", 2),
        build_segment(pinned_u, "pin", 2),
    );
    #[cfg(miri)]
    let ((live_bytes, live_ref), (orphan_bytes, orphan_ref), (pinned_bytes, pinned_ref)) = (
        (
            b"live-qseg".to_vec(),
            SegmentFileRef::new(live_u, qseg_filename(live_u), 3, 3, 9),
        ),
        (
            b"orphan-qseg".to_vec(),
            SegmentFileRef::new(orphan_u, qseg_filename(orphan_u), 2, 2, 11),
        ),
        (
            b"pinned-qseg".to_vec(),
            SegmentFileRef::new(pinned_u, qseg_filename(pinned_u), 2, 2, 11),
        ),
    );

    rt.block_on(write_file_bytes(
        &io,
        &buf_pool,
        &shard_dir.join(&live_ref.qseg_filename),
        &live_bytes,
    ));
    rt.block_on(write_file_bytes(
        &io,
        &buf_pool,
        &shard_dir.join(&orphan_ref.qseg_filename),
        &orphan_bytes,
    ));
    rt.block_on(write_file_bytes(
        &io,
        &buf_pool,
        &shard_dir.join(&pinned_ref.qseg_filename),
        &pinned_bytes,
    ));
    rt.block_on(write_file_bytes(
        &io,
        &buf_pool,
        &shard_dir.join(del_filename(orphan_u, 1)),
        b"orphan-del",
    ));
    rt.block_on(write_file_bytes(
        &io,
        &buf_pool,
        &shard_dir.join(del_temp_filename(orphan_u, 2)),
        b"orphan-tmp",
    ));
    rt.block_on(write_file_bytes(
        &io,
        &buf_pool,
        &shard_dir.join(format!("{}.tmp", qseg_filename(orphan_u))),
        b"qseg-tmp",
    ));

    let meta = CommitMeta::new(
        1,
        [9u8; 16],
        PrimaryTerm::new(1),
        seq_no(3),
        seq_no(3),
        0,
        vec![live_ref.clone()],
    );
    let pins = SinglePinnedSet {
        pinned: pinned_ref.qseg_filename.clone(),
    };
    let report = rt
        .block_on(cleanup_orphaned_merge_artifacts(
            &io,
            &shard_dir,
            Some(&meta),
            &pins,
        ))
        .expect("cleanup");
    assert!(report.dir_fsynced);
    assert_eq!(report.removed_files.len(), 4);
    assert_eq!(
        report.skipped_pinned_files,
        vec![shard_dir.join(&pinned_ref.qseg_filename)]
    );

    let remaining: BTreeSet<String> = rt
        .block_on(io.read_dir(&shard_dir))
        .expect("read_dir")
        .into_iter()
        .filter_map(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(ToOwned::to_owned)
        })
        .collect();
    assert_eq!(
        remaining,
        BTreeSet::from([live_ref.qseg_filename, pinned_ref.qseg_filename])
    );
    assert_eq!(buf_pool.stats().checked_out, 0);
}
