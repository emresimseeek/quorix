//! Real-I/O integration tests for recycled WAL segment allocation and MPSC group-commit.

#![cfg(all(not(miri), any(target_os = "linux", target_os = "macos")))]
#![deny(unsafe_code)]

use std::collections::BTreeSet;
use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use quorix_common::{PrimaryTerm, SeqNo};
use quorix_storage::{
    AlignedBufPool, DEFAULT_WAL_SEGMENT_SIZE, GroupCommitConfig, GroupCommitWal, NativeStorageIo,
    RandomReadWrite, ReactorConfig, RetireStats, TruncationReason, WAL_BLOCK_SIZE, WAL_MAGIC,
    WalRecord, WalReplayOptions, WalSegmentPool, WalSegmentPoolConfig, WalWriter, replay_wal_dir,
    wal_alloc_temp_filename, wal_recycle_filename, wal_segment_filename,
};
use tokio::sync::Barrier;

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
        let path = std::env::temp_dir().join(format!("quorix_wal_gc_{name}_{pid}_{seq}_{nanos}"));
        std::fs::create_dir_all(&path).expect("create temp wal dir");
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

fn make_record(seq: u64, term: u64, id: &str, source: Vec<u8>) -> WalRecord {
    WalRecord::index(
        SeqNo::new(seq).expect("valid seq_no"),
        PrimaryTerm::new(term),
        1,
        None,
        id,
        source,
    )
}

fn deterministic_payload(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add((i.wrapping_mul(31) ^ (i >> 7)) as u8))
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_64_writers_batching_rotations_and_clean_recovery() {
    let dir = TempDir::new("concurrent64");
    let io = make_native_io();
    let buf_pool = AlignedBufPool::with_capacity(16);
    let shard = [0xA1; 16];
    let seg_size = 64 * 1024u64;

    let seg_pool = Arc::new(
        WalSegmentPool::new(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            dir.path.clone(),
            WalSegmentPoolConfig::default()
                .with_segment_size(seg_size)
                .with_max_recycled_segments(4),
        )
        .expect("segment pool"),
    );

    let wal = Arc::new(
        GroupCommitWal::open(
            Arc::clone(&seg_pool),
            GroupCommitConfig::new(shard)
                .with_segment_size(seg_size)
                .with_max_frame_bytes(16 * 1024)
                .with_max_batch_ops(64)
                .with_queue_capacity(256)
                .with_max_linger(Duration::from_millis(2)),
        )
        .await
        .expect("open group commit wal"),
    );

    const WRITERS: usize = 64;
    const OPS_PER_WRITER: usize = 5;
    let barrier = Arc::new(Barrier::new(WRITERS));
    let mut handles = Vec::with_capacity(WRITERS);

    for tid in 0..WRITERS {
        let wal = Arc::clone(&wal);
        let barrier = Arc::clone(&barrier);
        handles.push(tokio::spawn(async move {
            let mut acked = Vec::with_capacity(OPS_PER_WRITER);
            for iter in 0..OPS_PER_WRITER {
                if iter == 0 {
                    barrier.wait().await;
                }
                let seq = (tid * OPS_PER_WRITER + iter) as u64;
                let rec = make_record(
                    seq,
                    1,
                    &format!("w{tid}-i{iter}"),
                    deterministic_payload(1024, (tid ^ iter) as u8),
                );
                wal.append(1, rec).await.expect("append succeeds");
                acked.push(seq);
            }
            acked
        }));
    }

    let mut expected_seqs = BTreeSet::new();
    for handle in handles {
        for seq in handle.await.expect("writer task panicked") {
            assert!(expected_seqs.insert(seq as i64));
        }
    }
    assert_eq!(expected_seqs.len(), WRITERS * OPS_PER_WRITER);

    let stats = wal.stats();
    assert_eq!(stats.records_committed, (WRITERS * OPS_PER_WRITER) as u64);
    // Batch sizes depend on arrival order; the unit test in `wal::group_commit`
    // plays the batching order by hand.
    assert!(
        stats.segment_rotations >= 2,
        "expected >= 2 WAL rotations: {stats:?}"
    );

    let owned = Arc::try_unwrap(wal).expect("single Arc owner");
    owned.shutdown().await.expect("shutdown");

    let replay = replay_wal_dir(
        io.as_ref(),
        &buf_pool,
        &dir.path,
        shard,
        1,
        WalReplayOptions::default(),
    )
    .await
    .expect("replay_wal_dir");
    assert!(
        replay.is_clean(),
        "replay truncation: {:?}",
        replay.truncation
    );

    let recovered_seqs: BTreeSet<i64> = replay.records().map(|r| r.seq_no.as_i64()).collect();
    assert_eq!(recovered_seqs, expected_seqs);
    assert_eq!(buf_pool.stats().checked_out, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn recycled_wal_stale_frame_safety_without_rezeroing() {
    let dir = TempDir::new("recycle_stale");
    let io = make_native_io();
    let buf_pool = AlignedBufPool::with_capacity(8);
    let shard = [0xB2; 16];
    let seg_size = (WAL_BLOCK_SIZE * 4) as u64; // 16 KiB = 4 frames per segment

    let seg_pool = Arc::new(
        WalSegmentPool::new(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            dir.path.clone(),
            WalSegmentPoolConfig::default()
                .with_segment_size(seg_size)
                .with_max_recycled_segments(2),
        )
        .expect("segment pool"),
    );
    let cfg = GroupCommitConfig::new(shard)
        .with_segment_size(seg_size)
        .with_max_frame_bytes(WAL_BLOCK_SIZE);
    let mut writer = WalWriter::open(Arc::clone(&seg_pool), cfg)
        .await
        .expect("writer");

    // Fill gen 1 (4 frames) and gen 2 (4 frames).
    for i in 0..8u64 {
        let rec = make_record(
            i,
            1,
            &format!("doc-{i}"),
            deterministic_payload(128, i as u8),
        );
        writer
            .append_records(1, std::slice::from_ref(&rec))
            .await
            .expect("append");
    }
    assert_eq!(writer.current_wal_gen(), 2);

    // Retire gen 1 into the recycle pool and confirm stale QWAL magic remains un-zeroed on disk.
    let retired = writer.retire_before(2).await.expect("retire gen 1");
    assert_eq!(
        retired,
        RetireStats {
            recycled: 1,
            deleted: 0
        }
    );
    let recycled_path = std::fs::read_dir(&dir.path)
        .expect("read_dir")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("wal_recycle_") && n.ends_with(".qwal"))
        })
        .expect("recycled file exists");
    let recycled_bytes = std::fs::read(&recycled_path).expect("read recycled file");
    assert_eq!(recycled_bytes.len(), seg_size as usize);
    assert_eq!(
        &recycled_bytes[WAL_BLOCK_SIZE..WAL_BLOCK_SIZE + 4],
        &WAL_MAGIC
    );

    // Rotating to gen 3 must reuse the recycled segment without re-zeroing offset 4096+.
    let gen3_rec = make_record(100, 1, "gen3-only", b"fresh-gen-3".to_vec());
    let receipt = writer
        .append_records(1, std::slice::from_ref(&gen3_rec))
        .await
        .expect("append gen 3");
    assert_eq!(receipt.start_wal_gen, 3);
    assert_eq!(receipt.start_frame_offset, 0);
    assert!(writer.active_segment_reused());

    let gen3_bytes = std::fs::read(dir.path.join(wal_segment_filename(3))).expect("read gen 3");
    assert_eq!(&gen3_bytes[WAL_BLOCK_SIZE..WAL_BLOCK_SIZE + 4], &WAL_MAGIC);

    // Replay from min_wal_gen = 3 must recover ONLY gen3_rec and stop cleanly at offset 4096.
    let replay = replay_wal_dir(
        io.as_ref(),
        &buf_pool,
        &dir.path,
        shard,
        3,
        WalReplayOptions::default(),
    )
    .await
    .expect("replay gen 3");
    let trunc = replay
        .truncation
        .as_ref()
        .expect("stale gen-1 frame must halt replay");
    assert_eq!(trunc.wal_gen, 3);
    assert_eq!(trunc.offset, WAL_BLOCK_SIZE as u64);
    assert!(matches!(
        trunc.reason,
        TruncationReason::TrailerChecksumMismatch { .. }
    ));
    assert_eq!(replay.valid_tail_offset(3), Some(WAL_BLOCK_SIZE as u64));
    assert_eq!(replay.into_records(), vec![gen3_rec]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cross_wal_gen_continuation_chain_via_group_commit() {
    let dir = TempDir::new("continuation");
    let io = make_native_io();
    let buf_pool = AlignedBufPool::with_capacity(8);
    let shard = [0xC3; 16];
    let seg_size = (WAL_BLOCK_SIZE * 4) as u64; // 16 KiB segments

    let seg_pool = Arc::new(
        WalSegmentPool::new(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            dir.path.clone(),
            WalSegmentPoolConfig::default().with_segment_size(seg_size),
        )
        .expect("segment pool"),
    );

    let wal = GroupCommitWal::open(
        Arc::clone(&seg_pool),
        GroupCommitConfig::new(shard)
            .with_segment_size(seg_size)
            .with_max_frame_bytes(WAL_BLOCK_SIZE),
    )
    .await
    .expect("open wal");

    let lead = make_record(0, 3, "lead", b"before".to_vec());
    // ~42 KiB payload spans >= 11 frames across >= 3 16-KiB segments.
    let big = make_record(1, 3, "big-cont", deterministic_payload(42_000, 0x7E));
    let tail = make_record(2, 3, "tail", b"after".to_vec());

    let r_lead = wal.append(3, lead.clone()).await.expect("lead");
    assert_eq!(r_lead.frame_count, 1);

    let r_big = wal.append(3, big.clone()).await.expect("big");
    assert!(r_big.frame_count >= 10);
    assert!(
        r_big.end_wal_gen >= r_big.start_wal_gen + 2,
        "expected CONTINUATION spanning >= 3 segments, got {r_big:?}"
    );

    let r_tail = wal.append(3, tail.clone()).await.expect("tail");
    assert_eq!(r_tail.frame_count, 1);

    assert_eq!(wal.stats().continuation_chains, 1);
    wal.shutdown().await.expect("shutdown");

    let replay = replay_wal_dir(
        io.as_ref(),
        &buf_pool,
        &dir.path,
        shard,
        1,
        WalReplayOptions::default(),
    )
    .await
    .expect("replay");
    assert!(
        replay.is_clean(),
        "replay truncation: {:?}",
        replay.truncation
    );
    assert_eq!(replay.entries.len(), 3);
    assert_eq!(replay.entries[1].frame_count, r_big.frame_count);
    assert_eq!(replay.into_records(), vec![lead, big, tail]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn single_frame_non_splitting_rotation() {
    let dir = TempDir::new("non_split");
    let io = make_native_io();
    let buf_pool = AlignedBufPool::with_capacity(8);
    let shard = [0xD4; 16];
    let seg_size = (WAL_BLOCK_SIZE * 4) as u64; // 16 KiB

    let seg_pool = Arc::new(
        WalSegmentPool::new(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            dir.path.clone(),
            WalSegmentPoolConfig::default().with_segment_size(seg_size),
        )
        .expect("segment pool"),
    );
    let mut writer = WalWriter::open(
        Arc::clone(&seg_pool),
        GroupCommitConfig::new(shard)
            .with_segment_size(seg_size)
            .with_max_frame_bytes(seg_size as usize),
    )
    .await
    .expect("writer");

    // ~10 KiB payload -> 12 KiB frame, leaving 4 KiB in gen 1.
    let first = make_record(0, 1, "first-12k", deterministic_payload(10_000, 0x12));
    let r1 = writer
        .append_records(1, std::slice::from_ref(&first))
        .await
        .expect("write first");
    assert_eq!(r1.start_wal_gen, 1);
    assert_eq!(r1.start_frame_offset, 0);
    assert_eq!(r1.frame_count, 1);
    assert_eq!(r1.bytes_written, (WAL_BLOCK_SIZE * 3) as u64);

    // ~6 KiB payload -> 8 KiB frame > remaining 4 KiB -> rotates to gen 2 offset 0 without split.
    let second = make_record(1, 1, "second-8k", deterministic_payload(6_000, 0x34));
    let r2 = writer
        .append_records(1, std::slice::from_ref(&second))
        .await
        .expect("write second");
    assert_eq!(r2.start_wal_gen, 2);
    assert_eq!(r2.start_frame_offset, 0);
    assert_eq!(r2.frame_count, 1);
    assert_eq!(r2.bytes_written, (WAL_BLOCK_SIZE * 2) as u64);

    let replay = replay_wal_dir(
        io.as_ref(),
        &buf_pool,
        &dir.path,
        shard,
        1,
        WalReplayOptions::default(),
    )
    .await
    .expect("replay");
    assert!(replay.is_clean());
    assert_eq!(replay.entries.len(), 2);
    assert_eq!(replay.entries[0].frame_count, 1);
    assert_eq!(replay.entries[1].frame_count, 1);
    assert_eq!(replay.into_records(), vec![first, second]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_64mib_segment_preallocate_retire_and_recycle_smoke() {
    let dir = TempDir::new("64mib_smoke");
    let io = make_native_io();
    let buf_pool = AlignedBufPool::with_capacity(4);

    let seg_pool = WalSegmentPool::new(
        Arc::clone(&io),
        Arc::clone(&buf_pool),
        dir.path.clone(),
        WalSegmentPoolConfig::default(),
    )
    .expect("64 MiB default pool");
    assert_eq!(seg_pool.config().segment_size, DEFAULT_WAL_SEGMENT_SIZE);

    let seg1 = seg_pool
        .acquire_segment(1)
        .await
        .expect("acquire 64 MiB gen 1");
    assert!(!seg1.reused);
    assert_eq!(
        seg1.file.len().await.expect("gen 1 len"),
        DEFAULT_WAL_SEGMENT_SIZE
    );
    drop(seg1);

    // Verify all 64 MiB bytes on disk are strictly zero-filled.
    let mut f = std::fs::File::open(dir.path.join(wal_segment_filename(1))).expect("open gen 1");
    let mut chunk = vec![0u8; 1024 * 1024];
    let mut total = 0u64;
    loop {
        let n = f.read(&mut chunk).expect("read chunk");
        if n == 0 {
            break;
        }
        assert!(
            chunk[..n].iter().all(|&b| b == 0),
            "non-zero byte in fresh 64 MiB WAL"
        );
        total += n as u64;
    }
    assert_eq!(total, DEFAULT_WAL_SEGMENT_SIZE);

    let seg2 = seg_pool
        .acquire_segment(2)
        .await
        .expect("acquire 64 MiB gen 2");
    assert!(!seg2.reused);
    assert_eq!(
        seg2.file.len().await.expect("gen 2 len"),
        DEFAULT_WAL_SEGMENT_SIZE
    );
    drop(seg2);

    let retired = seg_pool
        .retire_obsolete_segments(2)
        .await
        .expect("retire gen 1");
    assert_eq!(
        retired,
        RetireStats {
            recycled: 1,
            deleted: 0
        }
    );

    let seg3 = seg_pool
        .acquire_segment(3)
        .await
        .expect("acquire recycled gen 3");
    assert!(seg3.reused);
    assert_eq!(
        seg3.file.len().await.expect("gen 3 len"),
        DEFAULT_WAL_SEGMENT_SIZE
    );
    assert_eq!(seg_pool.stats().allocated_fresh, 2);
    assert_eq!(seg_pool.stats().reused_recycled, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn orphan_temp_cleanup_and_post_recovery_resumption() {
    let dir = TempDir::new("orphan_resume");
    let io = make_native_io();
    let buf_pool = AlignedBufPool::with_capacity(8);
    let shard = [0xE5; 16];
    let seg_size = (WAL_BLOCK_SIZE * 4) as u64; // 16 KiB = 4 frames per segment

    // Phase 1: write 2 valid frames into gen 1 (leaving offsets 8192 and 12288 zeroed).
    let pool_a = Arc::new(
        WalSegmentPool::new(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            dir.path.clone(),
            WalSegmentPoolConfig::default().with_segment_size(seg_size),
        )
        .expect("pool a"),
    );
    let cfg = GroupCommitConfig::new(shard)
        .with_segment_size(seg_size)
        .with_max_frame_bytes(WAL_BLOCK_SIZE);
    let mut writer_a = WalWriter::open(Arc::clone(&pool_a), cfg)
        .await
        .expect("writer a");
    let r1 = make_record(0, 1, "pre-1", b"alpha".to_vec());
    let r2 = make_record(1, 1, "pre-2", b"beta".to_vec());
    writer_a
        .append_records(1, std::slice::from_ref(&r1))
        .await
        .expect("append r1");
    writer_a
        .append_records(1, std::slice::from_ref(&r2))
        .await
        .expect("append r2");
    drop(writer_a);
    drop(pool_a);

    // Plant orphan temporary allocation files and an existing properly sized recycled segment.
    std::fs::write(
        dir.path.join(wal_alloc_temp_filename(0xaa)),
        vec![0xFF; 512],
    )
    .expect("seed orphan temp 1");
    std::fs::write(dir.path.join("wal_alloc_partial.tmp"), vec![0xEE; 128])
        .expect("seed orphan temp 2");
    std::fs::write(
        dir.path.join(wal_recycle_filename(5)),
        vec![0u8; seg_size as usize],
    )
    .expect("seed recycled segment");

    // Phase 2: restart, clean orphans, reload recycled segment, replay, and resume in-place.
    let pool_b = Arc::new(
        WalSegmentPool::new(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            dir.path.clone(),
            WalSegmentPoolConfig::default().with_segment_size(seg_size),
        )
        .expect("pool b"),
    );
    let cleaned = pool_b
        .cleanup_orphan_temps()
        .await
        .expect("cleanup orphans");
    assert_eq!(cleaned, 2);
    assert_eq!(pool_b.stats().recycled_available, 1);
    assert!(!dir.path.join(wal_alloc_temp_filename(0xaa)).exists());
    assert!(!dir.path.join("wal_alloc_partial.tmp").exists());

    let recovered = replay_wal_dir(
        io.as_ref(),
        &buf_pool,
        &dir.path,
        shard,
        1,
        WalReplayOptions::default(),
    )
    .await
    .expect("replay before resume");
    assert!(recovered.is_clean());
    let resume_gen = recovered.segments.last().expect("gen 1 segment").wal_gen;
    let resume_offset = recovered
        .valid_tail_offset(resume_gen)
        .expect("tail offset");
    let resume_lsn = recovered.last_lsn.expect("last lsn") + 1;
    assert_eq!((resume_gen, resume_offset, resume_lsn), (1, 8192, 3));

    let wal = GroupCommitWal::open(
        Arc::clone(&pool_b),
        cfg.with_initial_wal_gen(resume_gen)
            .with_initial_offset(resume_offset)
            .with_initial_lsn(resume_lsn),
    )
    .await
    .expect("resume group commit wal");

    // Write 3 more frames: 2 fill gen 1 (8192, 12288) and the 3rd rotates to gen 2 reusing recycled file.
    let r3 = make_record(2, 1, "post-1", b"gamma".to_vec());
    let r4 = make_record(3, 1, "post-2", b"delta".to_vec());
    let r5 = make_record(4, 1, "post-3", b"epsilon".to_vec());
    wal.append(1, r3.clone()).await.expect("append r3");
    wal.append(1, r4.clone()).await.expect("append r4");
    let rec5 = wal.append(1, r5.clone()).await.expect("append r5");
    assert_eq!(rec5.start_wal_gen, 2);
    assert_eq!(rec5.start_frame_offset, 0);
    assert_eq!(pool_b.stats().reused_recycled, 1);

    wal.shutdown().await.expect("shutdown");

    let final_replay = replay_wal_dir(
        io.as_ref(),
        &buf_pool,
        &dir.path,
        shard,
        1,
        WalReplayOptions::default(),
    )
    .await
    .expect("final replay");
    assert!(final_replay.is_clean());
    assert_eq!(final_replay.into_records(), vec![r1, r2, r3, r4, r5]);
    assert_eq!(buf_pool.stats().checked_out, 0);
}

/// An append starts in the rest of the active file only when all of it fits there.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_append_that_needs_another_file_starts_at_its_beginning() {
    let dir = TempDir::new("append_start");
    let io = make_native_io();
    let buf_pool = AlignedBufPool::with_capacity(8);
    let shard = [0xD9; 16];
    let block = WAL_BLOCK_SIZE as u64;
    let seg_size = block * 4;
    let seg_pool = Arc::new(
        WalSegmentPool::new(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            dir.path.clone(),
            WalSegmentPoolConfig::default()
                .with_segment_size(seg_size)
                .with_max_recycled_segments(2),
        )
        .expect("segment pool"),
    );
    let mut writer = WalWriter::open(
        Arc::clone(&seg_pool),
        GroupCommitConfig::new(shard)
            .with_segment_size(seg_size)
            .with_max_frame_bytes(WAL_BLOCK_SIZE),
    )
    .await
    .expect("writer");
    // Each frame of one block holds a bit less than the block, so `blocks` frames are needed.
    let record = |seq: u64, blocks: usize| {
        make_record(
            seq,
            1,
            "r",
            deterministic_payload(blocks * WAL_BLOCK_SIZE - 1024, 0x5C),
        )
    };
    let mut written = Vec::new();
    // (blocks, file and offset of the first frame, file of the last one)
    let cases = [
        // The first file of the log, larger than a file.
        (6, 1, 0, 2),
        // Fits exactly into the two blocks that are left.
        (2, 2, 2 * block, 2),
        // The offset is at the end of the file.
        (1, 3, 0, 3),
        // One block more than the three that are left: nothing is written into them.
        (4, 4, 0, 4),
        // Larger than a file.
        (5, 5, 0, 6),
        // Larger than a file again, while the last file of the chain has room left.
        (5, 7, 0, 8),
    ];
    for (seq, (blocks, start_gen, start_offset, end_gen)) in cases.into_iter().enumerate() {
        let rec = record(seq as u64, blocks);
        let receipt = writer
            .append_records(1, std::slice::from_ref(&rec))
            .await
            .expect("append");
        assert_eq!(
            (
                receipt.start_wal_gen,
                receipt.start_frame_offset,
                receipt.end_wal_gen
            ),
            (start_gen, start_offset, end_gen),
            "append {seq}"
        );
        written.push(rec);
    }

    // Retired files are used again with their old frames; an early rotation into one leaves
    // nothing that replay takes for a record.
    writer.retire_before(7).await.expect("retire");
    for seq in 6..9_u64 {
        let rec = record(seq, 3);
        writer
            .append_records(1, std::slice::from_ref(&rec))
            .await
            .expect("append into a recycled file");
        written.push(rec);
    }
    let replay = replay_wal_dir(
        io.as_ref(),
        &buf_pool,
        &dir.path,
        shard,
        7,
        WalReplayOptions::default(),
    )
    .await
    .expect("replay");
    // The old frames in the rest of the last file end the log; they are not damage.
    assert!(
        replay
            .truncation
            .as_ref()
            .is_none_or(|t| t.wal_gen == 10 && !t.is_interior_corruption),
        "{:?}",
        replay.truncation
    );
    assert_eq!(replay.into_records(), written.split_off(5));
}
