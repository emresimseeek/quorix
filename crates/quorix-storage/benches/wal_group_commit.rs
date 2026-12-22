//! Baseline Criterion benchmark for 4KB WAL frame encode/decode and `GroupCommitWal`
//! over deterministic in-memory `SimStorageIo`.

#![deny(unsafe_code)]

use std::hint::black_box;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use quorix_common::{PrimaryTerm, SeqNo};
use quorix_storage::aligned_buf::{AlignedBuf, AlignedBufPool};
use quorix_storage::sim::SimStorageIo;
use quorix_storage::wal::{
    FLAG_NONE, GroupCommitConfig, GroupCommitWal, WAL_BLOCK_SIZE, WalFrameContext, WalFrameMeta,
    WalRecord, WalSegmentPool, WalSegmentPoolConfig, decode_frame, encode_frame_into_aligned_buf,
    encode_records,
};

fn bench_wal_group_commit(c: &mut Criterion) {
    let shard_uuid = [0x51u8; 16];
    let records = vec![
        WalRecord::index(
            SeqNo::new(1).expect("valid seq_no"),
            PrimaryTerm::new(1),
            1,
            None,
            "doc-0001",
            br#"{"title":"quorix wal benchmark","count":42,"ok":true}"#.to_vec(),
        ),
        WalRecord::index(
            SeqNo::new(2).expect("valid seq_no"),
            PrimaryTerm::new(1),
            1,
            None,
            "doc-0002",
            br#"{"title":"second record payload","count":99,"ok":false}"#.to_vec(),
        ),
    ];
    let payload = encode_records(&records).expect("encode records");
    let ctx = WalFrameContext {
        shard_uuid,
        wal_gen: 1,
        frame_offset: 0,
    };
    let meta = WalFrameMeta {
        flags: FLAG_NONE,
        record_count: records.len() as u32,
        lsn: 1,
        term: 1,
    };
    let mut aligned = AlignedBuf::new_unpooled(WAL_BLOCK_SIZE * 2);

    let mut group = c.benchmark_group("wal_group_commit");
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(2));
    group.sample_size(30);

    group.bench_function("frame_roundtrip_4k", |b| {
        b.iter(|| {
            let layout = encode_frame_into_aligned_buf(
                &mut aligned,
                black_box(ctx),
                black_box(meta),
                black_box(&payload),
            )
            .expect("encode frame");
            let decoded = decode_frame(
                black_box(&aligned.as_slice()[..layout.frame_bytes]),
                black_box(ctx),
                true,
            )
            .expect("decode frame");
            black_box(decoded.payload.len())
        });
    });

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");

    let (wal, mut seq_counter) = rt.block_on(async {
        let io = Arc::new(SimStorageIo::new());
        let wal_dir = PathBuf::from("/bench-wal");
        io.create_dir_all(&wal_dir).expect("create wal dir");
        let buf_pool = AlignedBufPool::new();
        let seg_size = 64 * 1024 * 1024;
        let pool_cfg = WalSegmentPoolConfig::default()
            .with_segment_size(seg_size)
            .with_max_recycled_segments(2);
        let pool = Arc::new(WalSegmentPool::new(io, buf_pool, wal_dir, pool_cfg).expect("pool"));
        let mut cfg = GroupCommitConfig::new(shard_uuid);
        cfg.segment_size = seg_size;
        cfg.max_linger = Duration::ZERO;
        let wal = GroupCommitWal::open(pool, cfg)
            .await
            .expect("open group commit wal");
        (wal, 1_u64)
    });

    let term = PrimaryTerm::new(1);
    let source = br#"{"title":"group commit payload","value":12345,"active":true}"#.to_vec();
    group.bench_function("group_commit_single_record_sim", |b| {
        b.iter(|| {
            let seq = SeqNo::new(seq_counter).expect("valid seq_no");
            seq_counter += 1;
            let rec = WalRecord::index(seq, term, 1, None, "doc-bench", source.clone());
            let receipt = rt
                .block_on(wal.append_batch(1, vec![rec]))
                .expect("append wal batch");
            black_box(receipt.end_lsn)
        });
    });

    drop(wal);
    group.finish();
}

criterion_group!(benches, bench_wal_group_commit);
criterion_main!(benches);
