//! Integration tests for `O_DIRECT`-only `.qvec` fixed 4KB sector format.
//!
//! Scales vector dimensions/counts down under `cfg!(miri)` so Miri completes rapidly.

use std::future::Future;
use std::path::Path;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use quorix_storage::{
    AlignedBufPool, OpenFlags, RandomReadWrite, SimStorageIo, StorageIo, SyncMode,
};
use quorix_vector::{
    DistanceMetric, KnnDataType, KnnEngine, KnnSpaceType, QVEC_EMPTY_NEIGHBOR, QVEC_FORMAT_VERSION,
    QVEC_MAGIC, QVEC_SECTOR_SIZE, QVEC_TRAILER_MAGIC, QvecFieldInput, QvecReader, QvecSectorLayout,
    QvecVectorEncoding, QvecWriter, ScoreTransform, f16_bits_to_f32, f32_to_f16_bits,
};

fn block_on_sync<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(val) => val,
        Poll::Pending => panic!("SimStorageIo future unexpectedly returned Pending"),
    }
}

fn make_ulid(seed: u8) -> [u8; 16] {
    let mut ulid = [0u8; 16];
    for (i, b) in ulid.iter_mut().enumerate() {
        *b = seed.wrapping_add(i as u8);
    }
    ulid
}

fn sample_vector(node_id: usize, dim: usize) -> Vec<f32> {
    (0..dim)
        .map(|d| ((node_id * 31 + d * 7) % 100) as f32 / 16.0 - 3.0)
        .collect()
}

fn flip_byte_direct(io: &SimStorageIo, pool: &Arc<AlignedBufPool>, path: &Path, offset: u64) {
    block_on_sync(async {
        let sector_off = (offset / QVEC_SECTOR_SIZE as u64) * QVEC_SECTOR_SIZE as u64;
        let in_sector = (offset - sector_off) as usize;
        let file = io
            .open_direct(path, OpenFlags::read_write())
            .await
            .expect("open_direct");
        let buf = pool.acquire(QVEC_SECTOR_SIZE);
        let (res, mut buf) = file.read_at(sector_off, QVEC_SECTOR_SIZE, buf).await;
        assert_eq!(res.expect("read"), QVEC_SECTOR_SIZE);
        let mut bytes = buf.as_slice().to_vec();
        bytes[in_sector] ^= 0x01;
        buf.copy_from_slice(&bytes);
        let (res, _buf) = file.write_at(sector_off, buf, SyncMode::None).await;
        assert_eq!(res.expect("write"), QVEC_SECTOR_SIZE);
        file.fsync().await.expect("fsync");
    });
}

#[test]
fn sector_packing_geometry_matches_spec() {
    let l1536 = QvecSectorLayout::compute(1536, 64, QvecVectorEncoding::Fp16).unwrap();
    assert_eq!(l1536.node_bytes, 1536 * 2 + 64 * 4);
    assert_eq!(l1536.node_bytes, 3328);
    assert!(l1536.node_bytes <= QVEC_SECTOR_SIZE);
    assert_eq!(l1536.nodes_per_sector, 1);
    assert_eq!(l1536.sectors_per_node, 1);
    assert_eq!(l1536.sector_count(5), 5);

    let l768 = QvecSectorLayout::compute(768, 64, QvecVectorEncoding::Fp16).unwrap();
    assert_eq!(l768.node_bytes, 1792);
    assert_eq!(l768.nodes_per_sector, 2);
    assert_eq!(l768.sectors_per_node, 1);
    assert_eq!(l768.sector_count(5), 3);

    let l384 = QvecSectorLayout::compute(384, 64, QvecVectorEncoding::Fp16).unwrap();
    assert_eq!(l384.node_bytes, 1024);
    assert_eq!(l384.nodes_per_sector, 4);
    assert_eq!(l384.sectors_per_node, 1);
    assert_eq!(l384.sector_count(5), 2);
    assert_eq!(l384.node_location(0), (0, 0));
    assert_eq!(l384.node_location(3), (0, 3072));
    assert_eq!(l384.node_location(4), (1, 0));

    // FP32 high-dim fallback: node_bytes > 4096 => 1 node per multi-sector span.
    let l_fp32 = QvecSectorLayout::compute(1536, 64, QvecVectorEncoding::Fp32).unwrap();
    assert_eq!(l_fp32.node_bytes, 1536 * 4 + 64 * 4);
    assert_eq!(l_fp32.nodes_per_sector, 1);
    assert_eq!(l_fp32.sectors_per_node, 2);
    assert_eq!(l_fp32.sector_count(3), 6);
    assert_eq!(l_fp32.node_location(0), (0, 0));
    assert_eq!(l_fp32.node_location(1), (2, 0));
}

#[test]
fn round_trip_fp16_and_deduplicated_batch_read_on_sim() {
    let io = SimStorageIo::new();
    io.create_dir_all(Path::new("/shard")).unwrap();
    let pool = AlignedBufPool::with_capacity(8);
    let path = Path::new("/shard/seg_01.qvec");
    let ulid = make_ulid(7);

    // 384D FP16 + 64 neighbors = 1024 B => 4 nodes per 4KB sector.
    // Under Miri use smaller dim (64D FP16 + 16 = 192 B => 21 nodes/sector) for speed.
    let (dim, max_degree, node_count) = if cfg!(miri) {
        (64usize, 16usize, 6usize)
    } else {
        (384usize, 64usize, 6usize)
    };
    let doc_ids: Vec<u32> = (0..node_count).map(|i| (i * 10 + 3) as u32).collect();
    let mut vectors = Vec::with_capacity(node_count * dim);
    let mut neighbors = Vec::with_capacity(node_count);
    for i in 0..node_count {
        vectors.extend_from_slice(&sample_vector(i, dim));
        let mut nbrs = Vec::new();
        for j in 0..node_count.min(3) {
            if j != i {
                nbrs.push(j as u32);
            }
        }
        neighbors.push(nbrs);
    }

    let transform =
        ScoreTransform::new(KnnEngine::Lucene, KnnSpaceType::L2, KnnDataType::Float).unwrap();
    let mut writer = QvecWriter::new(ulid);
    writer
        .add_field(QvecFieldInput {
            field_id: 9,
            dim,
            max_degree,
            encoding: QvecVectorEncoding::Fp16,
            metric: DistanceMetric::L2,
            score_transform: Some(transform),
            medoid_node_id: 1,
            doc_ids: doc_ids.clone(),
            vectors: vectors.clone(),
            neighbors: neighbors.clone(),
        })
        .unwrap();

    let summary = block_on_sync(writer.write_to_path(&io, &pool, path)).unwrap();
    assert_eq!(summary.file_size_bytes % QVEC_SECTOR_SIZE as u64, 0);
    assert_eq!(io.stats().mmaps, 0, ".qvec must NEVER be mmapped");

    let reader = block_on_sync(QvecReader::open(&io, Arc::clone(&pool), path)).unwrap();
    assert_eq!(reader.header().magic, QVEC_MAGIC);
    assert_eq!(reader.header().format_version, QVEC_FORMAT_VERSION);
    assert_eq!(reader.header().segment_ulid, ulid);
    assert_eq!(reader.header().sector_size, QVEC_SECTOR_SIZE as u32);
    assert_eq!(reader.trailer().magic_end, QVEC_TRAILER_MAGIC);
    assert_eq!(reader.file_xxh3_128(), summary.file_xxh3_128);
    assert_eq!(reader.field_by_id(9).unwrap().0, 0);
    assert_eq!(reader.doc_id(0, 2), Some(doc_ids[2]));
    assert_eq!(reader.fields()[0].score_transform, Some(transform));

    // Co-located nodes 0 and 1 MUST share a single 4KB sector read in read_nodes_batch.
    let (batch, stats) = block_on_sync(reader.read_nodes_batch(0, &[0, 1])).unwrap();
    assert_eq!(stats.nodes_requested, 2);
    assert_eq!(stats.batch_calls, 1);
    assert_eq!(stats.unique_sectors_read, 1);
    assert_eq!(stats.bytes_read, QVEC_SECTOR_SIZE);
    assert_eq!(batch.len(), 2);

    for (expected_id, rec) in [0usize, 1usize].into_iter().zip(batch.iter()) {
        assert_eq!(rec.node_id, expected_id as u32);
        let expected_vec: Vec<f32> = vectors[expected_id * dim..(expected_id + 1) * dim]
            .iter()
            .map(|&v| f16_bits_to_f32(f32_to_f16_bits(v)))
            .collect();
        assert_eq!(rec.vector, expected_vec);
        assert_eq!(rec.neighbors.len(), max_degree);
        let active: Vec<u32> = rec.active_neighbors().collect();
        assert_eq!(active, neighbors[expected_id]);
        for &pad in &rec.neighbors[active.len()..] {
            assert_eq!(pad, QVEC_EMPTY_NEIGHBOR);
        }
    }

    // Single-node read matches.
    let single = block_on_sync(reader.read_node(0, node_count as u32 - 1)).unwrap();
    assert_eq!(single.node_id, node_count as u32 - 1);

    // Full-file XXH3-128 scrub passes.
    block_on_sync(reader.verify_full_file_xxh3_128()).unwrap();
    assert_eq!(io.stats().mmaps, 0, ".qvec must NEVER be mmapped");
}

#[test]
fn round_trip_fp32_multi_sector_on_sim() {
    let io = SimStorageIo::new();
    io.create_dir_all(Path::new("/shard")).unwrap();
    let pool = AlignedBufPool::with_capacity(8);
    let path = Path::new("/shard/seg_fp32.qvec");
    let ulid = make_ulid(21);

    // 1024D FP32 + 16 = 4160 B > 4096 B => 2 sectors per node.
    // Under Miri test a smaller multi-sector case by keeping dim=1024, node_count=2.
    let dim = 1024usize;
    let max_degree = 16usize;
    let node_count = 2usize;
    let mut vectors = Vec::with_capacity(node_count * dim);
    for i in 0..node_count {
        vectors.extend_from_slice(&sample_vector(i, dim));
    }
    let neighbors = vec![vec![1], vec![0]];

    let mut writer = QvecWriter::new(ulid);
    writer
        .add_field(QvecFieldInput {
            field_id: 2,
            dim,
            max_degree,
            encoding: QvecVectorEncoding::Fp32,
            metric: DistanceMetric::InnerProduct,
            score_transform: None,
            medoid_node_id: 0,
            doc_ids: vec![10, 20],
            vectors: vectors.clone(),
            neighbors,
        })
        .unwrap();

    let summary = block_on_sync(writer.write_to_path(&io, &pool, path)).unwrap();
    assert_eq!(summary.fields[0].sectors_per_node, 2);
    assert_eq!(summary.fields[0].nodes_per_sector, 1);
    assert_eq!(summary.fields[0].sector_count, 4);

    let reader = block_on_sync(QvecReader::open(&io, Arc::clone(&pool), path)).unwrap();
    let rec = block_on_sync(reader.read_node(0, 1)).unwrap();
    assert_eq!(rec.vector, vectors[dim..2 * dim]);
    assert_eq!(rec.active_neighbors().collect::<Vec<_>>(), vec![0]);
    block_on_sync(reader.verify_full_file_xxh3_128()).unwrap();
}

#[test]
fn detects_corruption_in_header_footer_trailer_alignment_and_data() {
    let pool = AlignedBufPool::with_capacity(4);
    let ulid = make_ulid(5);
    let dim = 16usize;
    let max_degree = 8usize;

    let build = |io: &SimStorageIo, path: &Path| {
        let mut writer = QvecWriter::new(ulid);
        writer
            .add_field(QvecFieldInput {
                field_id: 1,
                dim,
                max_degree,
                encoding: QvecVectorEncoding::Fp16,
                metric: DistanceMetric::Cosine,
                score_transform: None,
                medoid_node_id: 0,
                doc_ids: vec![0, 1],
                vectors: sample_vector(0, dim * 2),
                neighbors: vec![vec![1], vec![0]],
            })
            .unwrap();
        block_on_sync(writer.write_to_path(io, &pool, path)).unwrap()
    };

    // 1. Header CRC32C corruption.
    {
        let io = SimStorageIo::new();
        let path = Path::new("/hdr.qvec");
        build(&io, path);
        flip_byte_direct(&io, &pool, path, 20);
        let err = block_on_sync(QvecReader::open(&io, Arc::clone(&pool), path))
            .err()
            .expect("must fail header CRC");
        assert!(err.to_string().contains("CRC32C"), "unexpected err: {err}");
    }

    // 2. Footer XXH3-64 corruption.
    {
        let io = SimStorageIo::new();
        let path = Path::new("/ftr.qvec");
        let summary = build(&io, path);
        let footer_byte = summary.file_size_bytes - QVEC_SECTOR_SIZE as u64 + 4;
        flip_byte_direct(&io, &pool, path, footer_byte);
        let err = block_on_sync(QvecReader::open(&io, Arc::clone(&pool), path))
            .err()
            .expect("must fail footer XXH3-64");
        assert!(err.to_string().contains("XXH3-64"), "unexpected err: {err}");
    }

    // 3. Trailer magic corruption.
    {
        let io = SimStorageIo::new();
        let path = Path::new("/trl.qvec");
        let summary = build(&io, path);
        flip_byte_direct(&io, &pool, path, summary.file_size_bytes - 64 + 12);
        let err = block_on_sync(QvecReader::open(&io, Arc::clone(&pool), path))
            .err()
            .expect("must fail trailer magic");
        assert!(
            err.to_string().contains("trailer magic"),
            "unexpected err: {err}"
        );
    }

    // 4. Data sector bitflip caught by full-file XXH3-128 scrub.
    {
        let io = SimStorageIo::new();
        let path = Path::new("/data.qvec");
        build(&io, path);
        flip_byte_direct(&io, &pool, path, QVEC_SECTOR_SIZE as u64 + 3);
        let reader = block_on_sync(QvecReader::open(&io, Arc::clone(&pool), path)).unwrap();
        let err = block_on_sync(reader.verify_full_file_xxh3_128())
            .expect_err("must fail XXH3-128 scrub");
        assert!(
            err.to_string().contains("XXH3-128"),
            "unexpected err: {err}"
        );
    }

    // 5. Unaligned file size rejected.
    {
        let io = SimStorageIo::new();
        let path = Path::new("/unaligned.qvec");
        block_on_sync(async {
            let file = io
                .open_buffered(path, OpenFlags::create_truncate())
                .await
                .unwrap();
            let mut buf = pool.acquire(QVEC_SECTOR_SIZE);
            buf.copy_from_slice(&[0u8; 100]);
            let (res, _buf) = file.write_at(0, buf, SyncMode::None).await;
            res.unwrap();
        });
        let err = block_on_sync(QvecReader::open(&io, Arc::clone(&pool), path))
            .err()
            .expect("must reject unaligned file size");
        assert!(
            err.to_string().contains("4KB-aligned"),
            "unexpected err: {err}"
        );
    }
}

#[cfg(not(miri))]
#[test]
fn round_trip_on_real_filesystem_direct_io() {
    use quorix_storage::{NativeStorageIo, ReactorConfig};

    let temp_dir = std::env::temp_dir().join(format!(
        "quorix_qvec_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&temp_dir).unwrap();
    let path = temp_dir.join("seg_fs.qvec");

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let io = NativeStorageIo::new(ReactorConfig::default().with_worker_count(1)).unwrap();
        let pool = AlignedBufPool::with_capacity(4);
        let ulid = make_ulid(33);
        let dim = 384usize;
        let max_degree = 64usize;

        let mut writer = QvecWriter::new(ulid);
        writer
            .add_field(QvecFieldInput {
                field_id: 7,
                dim,
                max_degree,
                encoding: QvecVectorEncoding::Fp16,
                metric: DistanceMetric::L2,
                score_transform: None,
                medoid_node_id: 0,
                doc_ids: vec![5, 11, 22],
                vectors: sample_vector(0, dim * 3),
                neighbors: vec![vec![1, 2], vec![0, 2], vec![0, 1]],
            })
            .unwrap();

        let summary = writer.write_to_path(&io, &pool, &path).await.unwrap();
        let reader = QvecReader::open(&io, Arc::clone(&pool), &path)
            .await
            .unwrap();
        assert_eq!(reader.file_len(), summary.file_size_bytes);
        let (batch, stats) = reader.read_nodes_batch(0, &[0, 2]).await.unwrap();
        assert_eq!(stats.unique_sectors_read, 1);
        assert_eq!(batch.len(), 2);
        reader.verify_full_file_xxh3_128().await.unwrap();
    });

    let _ = std::fs::remove_dir_all(&temp_dir);
}
