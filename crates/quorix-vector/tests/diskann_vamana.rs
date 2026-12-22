//! Integration tests for DiskANN / Vamana graph builder, chunked merge, compact RAM
//! quantized codes, and shard-level global best-first beam scheduler.
//!
//! Scales dataset sizes down under `cfg!(miri)` so Miri completes quickly while still exercising
//! every `AlignedBuf`, `read_batch`, cancellation, and multi-segment path.

use std::collections::HashSet;
use std::future::Future;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::task::{Context, Poll, Waker};

use quorix_common::{
    BitsetView, CancellationToken, FixedBitset, KnnCompressionLevel, KnnDataType, KnnEngine,
    KnnSpaceType, QuorixError, QuorixResult,
};
use quorix_storage::{
    AlignedBuf, AlignedBufPool, OpenFlags, RandomReadWrite, SimStorageIo, StorageIo, SyncMode,
};
use quorix_vector::{
    BeamSearchParams, DiskAnnRamCodes, DiskAnnSegment, DistanceMetric, ExactSimdBackend,
    GlobalBeamScheduler, HnswBuildLimiter, QvecReader, QvecVectorEncoding, ScoreTransform,
    VamanaConfig, build_diskann_artifacts, build_vamana, build_vamana_chunked, l2_squared_f32_simd,
    write_diskann_segment,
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

/// Simple deterministic PRNG for synthetic clustered vectors.
struct TestRng(u64);

impl TestRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    fn next_signed(&mut self) -> f32 {
        self.next_unit() * 2.0 - 1.0
    }
}

fn generate_clustered_dataset(
    n: usize,
    dim: usize,
    num_clusters: usize,
    seed: u64,
    spread: f32,
) -> Vec<f32> {
    let mut rng = TestRng(seed);
    let mut centers = vec![0.0_f32; num_clusters * dim];
    for c in &mut centers {
        *c = rng.next_signed() * 4.0;
    }
    let mut flat = vec![0.0_f32; n * dim];
    for i in 0..n {
        let cluster = i % num_clusters;
        let c_base = cluster * dim;
        let v_base = i * dim;
        for d in 0..dim {
            flat[v_base + d] = centers[c_base + d] + rng.next_signed() * spread;
        }
    }
    flat
}

fn brute_force_top_k_l2(flat: &[f32], dim: usize, query: &[f32], k: usize) -> Vec<u32> {
    let backend = ExactSimdBackend::detect();
    let mut scored: Vec<(f32, u32)> = flat
        .chunks_exact(dim)
        .enumerate()
        .map(|(idx, row)| (l2_squared_f32_simd(row, query, backend), idx as u32))
        .collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    scored.into_iter().take(k).map(|(_, id)| id).collect()
}

fn recall_at_k(truth: &[u32], approx: &[u32]) -> f32 {
    if truth.is_empty() {
        return 1.0;
    }
    let set: HashSet<u32> = truth.iter().copied().collect();
    let hits = approx.iter().filter(|id| set.contains(id)).count();
    hits as f32 / truth.len() as f32
}

/// Wrapper around a direct file handle that cancels a [`CancellationToken`] on the first
/// `read_batch` invocation to verify mid-beam cancellation cleanup.
struct CancellingDirectFile<F: RandomReadWrite> {
    inner: F,
    cancel: CancellationToken,
    armed: AtomicBool,
    batch_calls: AtomicUsize,
}

impl<F: RandomReadWrite> RandomReadWrite for CancellingDirectFile<F> {
    async fn read_at(
        &self,
        offset: u64,
        len: usize,
        buf: AlignedBuf,
    ) -> (QuorixResult<usize>, AlignedBuf) {
        self.inner.read_at(offset, len, buf).await
    }

    async fn read_batch(
        &self,
        ops: Vec<(u64, usize, AlignedBuf)>,
    ) -> Vec<(QuorixResult<usize>, AlignedBuf)> {
        self.batch_calls.fetch_add(1, Ordering::Relaxed);
        let res = self.inner.read_batch(ops).await;
        if self.armed.load(Ordering::Relaxed) {
            self.cancel.cancel();
        }
        res
    }

    async fn write_at(
        &self,
        offset: u64,
        buf: AlignedBuf,
        sync: SyncMode,
    ) -> (QuorixResult<usize>, AlignedBuf) {
        self.inner.write_at(offset, buf, sync).await
    }

    async fn fsync(&self) -> QuorixResult<()> {
        self.inner.fsync().await
    }

    async fn len(&self) -> QuorixResult<u64> {
        self.inner.len().await
    }
}

fn new_test_io() -> SimStorageIo {
    let io = SimStorageIo::new();
    io.create_dir_all(Path::new("/diskann"))
        .expect("create /diskann");
    io
}

#[test]
fn ram_bytes_projection_1m_768d_32x_under_150mb() {
    let bytes_32x = DiskAnnRamCodes::estimate_ram_bytes(1_000_000, 768, KnnCompressionLevel::X32);
    assert_eq!(bytes_32x, 104_000_000);
    assert!(bytes_32x <= 150_000_000);

    // Strictly monotonic as compression decreases.
    let bytes_16x = DiskAnnRamCodes::estimate_ram_bytes(1_000_000, 768, KnnCompressionLevel::X16);
    let bytes_8x = DiskAnnRamCodes::estimate_ram_bytes(1_000_000, 768, KnnCompressionLevel::X8);
    let bytes_4x = DiskAnnRamCodes::estimate_ram_bytes(1_000_000, 768, KnnCompressionLevel::X4);
    let bytes_2x = DiskAnnRamCodes::estimate_ram_bytes(1_000_000, 768, KnnCompressionLevel::X2);
    let bytes_1x = DiskAnnRamCodes::estimate_ram_bytes(1_000_000, 768, KnnCompressionLevel::X1);
    assert!(bytes_32x < bytes_16x);
    assert!(bytes_16x < bytes_8x);
    assert!(bytes_8x < bytes_4x);
    assert!(bytes_4x < bytes_2x);
    assert!(bytes_2x < bytes_1x);
}

#[test]
fn vamana_single_segment_recall_iops_and_determinism() {
    let (n, dim, r, l_build, l_search, num_queries) = if cfg!(miri) {
        (48, 16, 12, 24, 32, 4)
    } else {
        (2_000, 64, 48, 100, 120, 20)
    };
    let flat = generate_clustered_dataset(n, dim, 12, 0x106_0001, 0.35);
    let doc_ids: Vec<u32> = (0..n as u32).collect();
    let config = VamanaConfig {
        max_degree: r,
        search_list_size: l_build,
        alpha: 1.2,
        beam_width: 8,
        compression_level: KnnCompressionLevel::X32,
        qvec_encoding: QvecVectorEncoding::Fp16,
        metric: DistanceMetric::L2,
        score_transform: None,
        chunk_size: n,
        seed: 0xABCD_0106,
    };

    // Strict determinism for identical seed.
    let g1 = build_vamana(&flat, dim, &config).expect("vamana g1");
    let g2 = build_vamana(&flat, dim, &config).expect("vamana g2");
    assert_eq!(g1, g2);
    for nbrs in &g1.neighbors {
        assert!(nbrs.len() <= r);
    }

    let io = new_test_io();
    let pool = AlignedBufPool::new();
    let path = Path::new("/diskann/seg0.qvec");

    let (graph, ram_codes, summary) = block_on_sync(write_diskann_segment(
        &io,
        &pool,
        path,
        make_ulid(1),
        10,
        doc_ids,
        &flat,
        dim,
        &config,
        None,
    ))
    .expect("write_diskann_segment");
    assert_eq!(graph, g1);
    assert!(summary.file_size_bytes > 0);
    assert_eq!(ram_codes.len(), n);

    let reader = Arc::new(block_on_sync(QvecReader::open(&io, pool, path)).expect("open .qvec"));
    let seg = DiskAnnSegment::from_reader(reader, 0, ram_codes).expect("DiskAnnSegment");

    let mut total_recall = 0.0_f32;
    let mut max_io_calls = 0usize;
    let params = BeamSearchParams::new(10)
        .with_l_search(l_search)
        .with_beam_width(12);

    let segs = [seg];
    for q_idx in 0..num_queries {
        let base = ((q_idx * 7) % n) * dim;
        let mut query = flat[base..base + dim].to_vec();
        query[0] += 0.05;
        let truth = brute_force_top_k_l2(&flat, dim, &query, 10);
        let (hits, stats) =
            block_on_sync(GlobalBeamScheduler::search(&segs, &query, &params, None))
                .expect("beam search");
        assert_eq!(hits.len(), 10);
        let got: Vec<u32> = hits.iter().map(|h| h.doc_id).collect();
        total_recall += recall_at_k(&truth, &got);
        max_io_calls = max_io_calls.max(stats.batch_io_calls);
        assert!(stats.unique_sectors_read > 0);
        assert!(stats.nodes_expanded >= 10);
    }

    let avg_recall = total_recall / num_queries as f32;
    assert!(
        avg_recall >= 0.95,
        "expected avg recall@10 >= 0.95, got {avg_recall:.3}"
    );
    assert!(
        max_io_calls <= 25,
        "expected batch_io_calls <= 25 per query, got {max_io_calls}"
    );
}

#[test]
fn multi_segment_global_beam_scheduler() {
    let (per_seg, dim, r, l_build, l_search, num_queries) = if cfg!(miri) {
        (16, 16, 8, 16, 20, 3)
    } else {
        (700, 64, 48, 100, 220, 15)
    };
    let num_segs = 3usize;
    let total = per_seg * num_segs;
    let flat_all = generate_clustered_dataset(total, dim, 9, 0x2026_0106, 0.35);

    let io = new_test_io();
    let pool = AlignedBufPool::new();
    let limiter = HnswBuildLimiter::new(2);
    let mut segs = Vec::with_capacity(num_segs);

    for seg_idx in 0..num_segs {
        let start = seg_idx * per_seg;
        let end = start + per_seg;
        let seg_flat = &flat_all[start * dim..end * dim];
        let doc_ids: Vec<u32> = (start as u32..end as u32).collect();
        let config = VamanaConfig {
            max_degree: r,
            search_list_size: l_build,
            alpha: 1.2,
            beam_width: 8,
            compression_level: KnnCompressionLevel::X32,
            qvec_encoding: QvecVectorEncoding::Fp16,
            metric: DistanceMetric::L2,
            score_transform: None,
            chunk_size: per_seg,
            seed: 0x3000 + seg_idx as u64,
        };
        let path_str = format!("/diskann/multi_{seg_idx}.qvec");
        let path = Path::new(&path_str);
        let permit = limiter.try_acquire().expect("permit");
        let (_g, ram_codes, _sum) = block_on_sync(write_diskann_segment(
            &io,
            &pool,
            path,
            make_ulid(10 + seg_idx as u8),
            1,
            doc_ids,
            seg_flat,
            dim,
            &config,
            Some(&permit),
        ))
        .expect("write segment");
        drop(permit);

        let reader =
            Arc::new(block_on_sync(QvecReader::open(&io, Arc::clone(&pool), path)).expect("open"));
        segs.push(DiskAnnSegment::from_reader(reader, 0, ram_codes).expect("segment"));
    }

    let params = BeamSearchParams::new(10)
        .with_l_search(l_search)
        .with_beam_width(16);
    let mut total_recall = 0.0_f32;
    let mut seen_segs: HashSet<usize> = HashSet::new();

    for q_idx in 0..num_queries {
        let base = ((q_idx * 13) % total) * dim;
        let mut query = flat_all[base..base + dim].to_vec();
        query[0] += 0.04;
        let truth = brute_force_top_k_l2(&flat_all, dim, &query, 10);
        let (hits, stats) =
            block_on_sync(GlobalBeamScheduler::search(&segs, &query, &params, None))
                .expect("multi-segment beam search");
        assert_eq!(hits.len(), 10);
        for h in &hits {
            seen_segs.insert(h.seg_idx);
        }
        let got: Vec<u32> = hits.iter().map(|h| h.doc_id).collect();
        total_recall += recall_at_k(&truth, &got);
        assert!(stats.batch_io_calls >= 1);
    }

    let avg_recall = total_recall / num_queries as f32;
    assert!(
        avg_recall >= 0.95,
        "expected multi-segment avg recall@10 >= 0.95, got {avg_recall:.3}"
    );
    assert!(
        seen_segs.len() >= 2,
        "expected hits across multiple segments"
    );
}

#[test]
fn chunked_vamana_build_and_merge_parity() {
    let (n, dim, chunk_size, r, l_build) = if cfg!(miri) {
        (36, 16, 12, 8, 16)
    } else {
        (600, 32, 200, 32, 64)
    };
    let flat = generate_clustered_dataset(n, dim, 6, 0xC40C_0106, 0.35);
    let config = VamanaConfig {
        max_degree: r,
        search_list_size: l_build,
        alpha: 1.2,
        beam_width: 8,
        compression_level: KnnCompressionLevel::X8,
        qvec_encoding: QvecVectorEncoding::Fp16,
        metric: DistanceMetric::L2,
        score_transform: None,
        chunk_size,
        seed: 0x7777,
    };

    let chunked = build_vamana_chunked(&flat, dim, &config).expect("chunked build");
    assert_eq!(chunked.chunk_count, n.div_ceil(chunk_size));
    assert!(chunked.chunk_count > 1);
    assert_eq!(chunked.node_count(), n);
    for nbrs in &chunked.neighbors {
        assert!(nbrs.len() <= r);
        for &nid in nbrs {
            assert!((nid as usize) < n);
        }
    }

    // Verify automatic dispatch via build_vamana triggers chunked build.
    let auto = build_vamana(&flat, dim, &config).expect("auto chunked build");
    assert_eq!(auto, chunked);
}

#[test]
fn all_compression_levels_roundtrip() {
    let (n, dim, r, l_build) = if cfg!(miri) {
        (24, 16, 8, 16)
    } else {
        (128, 32, 16, 32)
    };
    let flat = generate_clustered_dataset(n, dim, 4, 0x5555, 0.3);
    let doc_ids: Vec<u32> = (0..n as u32).collect();
    let io = new_test_io();
    let pool = AlignedBufPool::new();

    for (idx, level) in [
        KnnCompressionLevel::X32,
        KnnCompressionLevel::X16,
        KnnCompressionLevel::X8,
        KnnCompressionLevel::X4,
        KnnCompressionLevel::X2,
        KnnCompressionLevel::X1,
    ]
    .into_iter()
    .enumerate()
    {
        let config = VamanaConfig {
            max_degree: r,
            search_list_size: l_build,
            compression_level: level,
            chunk_size: n,
            seed: 0x100 + idx as u64,
            ..VamanaConfig::default()
        };
        let path_str = format!("/diskann/level_{}.qvec", level.as_str());
        let path = Path::new(&path_str);
        let (_g, ram_codes, _sum) = block_on_sync(write_diskann_segment(
            &io,
            &pool,
            path,
            make_ulid(40 + idx as u8),
            1,
            doc_ids.clone(),
            &flat,
            dim,
            &config,
            None,
        ))
        .expect("write level segment");
        assert_eq!(ram_codes.compression_level(), level);
        assert!(ram_codes.ram_bytes() > 0);

        let reader =
            Arc::new(block_on_sync(QvecReader::open(&io, Arc::clone(&pool), path)).expect("open"));
        let seg = DiskAnnSegment::from_reader(reader, 0, ram_codes).expect("seg");
        let query = &flat[..dim];
        let params = BeamSearchParams::new(5).with_l_search(16);
        let (hits, _stats) =
            block_on_sync(GlobalBeamScheduler::search(&[seg], query, &params, None))
                .expect("search level");
        assert_eq!(hits.len(), 5);
        assert_eq!(hits[0].doc_id, 0);
    }
}

#[test]
fn cancellation_token_pre_and_mid_beam_clean() {
    let (n, dim, r, l_build) = if cfg!(miri) {
        (32, 16, 8, 16)
    } else {
        (256, 32, 16, 32)
    };
    let flat = generate_clustered_dataset(n, dim, 4, 0x9999, 0.3);
    let doc_ids: Vec<u32> = (0..n as u32).collect();
    let config = VamanaConfig {
        max_degree: r,
        search_list_size: l_build,
        chunk_size: n,
        ..VamanaConfig::default()
    };

    let io = new_test_io();
    let pool = AlignedBufPool::new();
    let path = Path::new("/diskann/cancel.qvec");

    let (_g, ram_codes, _sum) = block_on_sync(write_diskann_segment(
        &io,
        &pool,
        path,
        make_ulid(99),
        1,
        doc_ids,
        &flat,
        dim,
        &config,
        None,
    ))
    .expect("write cancel segment");

    let raw_file =
        block_on_sync(io.open_direct(path, OpenFlags::read_only())).expect("open direct");
    let token = CancellationToken::new();
    let wrapped_file = CancellingDirectFile {
        inner: raw_file,
        cancel: token.clone(),
        armed: AtomicBool::new(false),
        batch_calls: AtomicUsize::new(0),
    };
    let reader = Arc::new(
        block_on_sync(QvecReader::from_open_direct_file(
            wrapped_file,
            Arc::clone(&pool),
        ))
        .expect("reader from wrapped file"),
    );
    let seg = DiskAnnSegment::from_reader(reader, 0, ram_codes).expect("segment");

    // 1. Pre-cancelled token aborts before submitting any read_batch.
    let pre = CancellationToken::new();
    pre.cancel();
    let params_pre = BeamSearchParams::new(5).with_cancel(pre);
    let err = block_on_sync(GlobalBeamScheduler::search(
        std::slice::from_ref(&seg),
        &flat[..dim],
        &params_pre,
        None,
    ))
    .expect_err("expected pre-cancellation error");
    assert!(matches!(err, QuorixError::TaskCancelled { .. }));

    // 2. Mid-beam cancellation triggers after first read_batch returns.
    let params_mid = BeamSearchParams::new(5).with_cancel(token);
    // Arm cancellation via a fresh reader wrapping another handle.
    let raw_file2 =
        block_on_sync(io.open_direct(path, OpenFlags::read_only())).expect("open direct 2");
    let mid_token = CancellationToken::new();
    let wrapped2 = CancellingDirectFile {
        inner: raw_file2,
        cancel: mid_token.clone(),
        armed: AtomicBool::new(true),
        batch_calls: AtomicUsize::new(0),
    };
    let reader2 = Arc::new(
        block_on_sync(QvecReader::from_open_direct_file(wrapped2, pool)).expect("reader2"),
    );
    let (_g2, ram_codes2) = build_diskann_artifacts(&flat, dim, &config, None).expect("artifacts2");
    let seg2 = DiskAnnSegment::from_reader(reader2, 0, ram_codes2).expect("seg2");
    let params_mid2 = BeamSearchParams::new(5).with_cancel(mid_token);
    let err2 = block_on_sync(GlobalBeamScheduler::search(
        &[seg2],
        &flat[..dim],
        &params_mid2,
        None,
    ))
    .expect_err("expected mid-beam cancellation error");
    assert!(matches!(err2, QuorixError::TaskCancelled { .. }));
    let _ = params_mid;
}

#[test]
fn score_transform_applied_once_across_engines() {
    let (n, dim, r, l_build) = if cfg!(miri) {
        (24, 16, 8, 16)
    } else {
        (64, 32, 16, 32)
    };
    let flat = generate_clustered_dataset(n, dim, 4, 0x4242, 0.3);
    let doc_ids: Vec<u32> = (0..n as u32).collect();
    let io = new_test_io();
    let pool = AlignedBufPool::new();

    for (idx, engine) in [KnnEngine::Lucene, KnnEngine::Faiss, KnnEngine::Nmslib]
        .into_iter()
        .enumerate()
    {
        let transform =
            ScoreTransform::new(engine, KnnSpaceType::L2, KnnDataType::Float).expect("transform");
        let config = VamanaConfig {
            max_degree: r,
            search_list_size: l_build,
            metric: DistanceMetric::L2,
            score_transform: Some(transform),
            chunk_size: n,
            ..VamanaConfig::default()
        };
        let path_str = format!("/diskann/score_{}.qvec", engine.as_str());
        let path = Path::new(&path_str);
        let (_g, ram_codes, _sum) = block_on_sync(write_diskann_segment(
            &io,
            &pool,
            path,
            make_ulid(70 + idx as u8),
            1,
            doc_ids.clone(),
            &flat,
            dim,
            &config,
            None,
        ))
        .expect("write segment");
        let reader =
            Arc::new(block_on_sync(QvecReader::open(&io, Arc::clone(&pool), path)).expect("open"));
        let seg = DiskAnnSegment::from_reader(reader, 0, ram_codes).expect("seg");

        let query = &flat[..dim];
        let params = BeamSearchParams::new(5).with_l_search(16);
        let (hits, _stats) =
            block_on_sync(GlobalBeamScheduler::search(&[seg], query, &params, None))
                .expect("search");
        assert_eq!(hits.len(), 5);
        for hit in hits {
            let expected = transform.score_from_internal(-hit.distance);
            assert!(
                (hit.score - expected).abs() <= 1e-6,
                "score mismatch for engine {engine:?}: got {} expected {expected}",
                hit.score
            );
        }
    }
}

#[test]
fn live_docs_bitset_filter_skips_deleted_docs() {
    let (n, dim, r, l_build) = if cfg!(miri) {
        (24, 16, 8, 16)
    } else {
        (64, 32, 16, 32)
    };
    let flat = generate_clustered_dataset(n, dim, 4, 0x8888, 0.3);
    let doc_ids: Vec<u32> = (0..n as u32).collect();
    let config = VamanaConfig {
        max_degree: r,
        search_list_size: l_build,
        chunk_size: n,
        ..VamanaConfig::default()
    };
    let io = new_test_io();
    let pool = AlignedBufPool::new();
    let path = Path::new("/diskann/live_docs.qvec");
    let (_g, ram_codes, _sum) = block_on_sync(write_diskann_segment(
        &io,
        &pool,
        path,
        make_ulid(88),
        1,
        doc_ids,
        &flat,
        dim,
        &config,
        None,
    ))
    .expect("write");
    let reader = Arc::new(block_on_sync(QvecReader::open(&io, pool, path)).expect("open"));
    let seg = DiskAnnSegment::from_reader(reader, 0, ram_codes).expect("seg");

    let mut live = FixedBitset::new_empty(n as u32);
    for id in 0..n as u32 {
        if id != 0 {
            live.set(id);
        }
    }
    let live_slice: [Option<&dyn BitsetView>; 1] = [Some(&live)];
    let params = BeamSearchParams::new(5).with_l_search(16);
    let (hits, _stats) = block_on_sync(GlobalBeamScheduler::search(
        &[seg],
        &flat[..dim],
        &params,
        Some(&live_slice),
    ))
    .expect("search with live_docs");
    assert_eq!(hits.len(), 5);
    assert!(hits.iter().all(|h| h.doc_id != 0));
}
