//! Integration tests for `on_disk` RAM RaBitQ `RoaringBitmap` fast-path (`graph_hop_iops == 0`)
//! and above-threshold bitmap-filtered Vamana beam fallback.
//!
//! Scales dataset sizes down under `cfg!(miri)` so Miri completes quickly while exercising
//! every `AlignedBuf`, `read_batch`, adaptive beam, and `ScoreTransform` path.

use std::collections::HashSet;
use std::future::Future;
use std::path::Path;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};
use std::time::Instant;

use quorix_common::{
    CancellationToken, KnnCompressionLevel, KnnDataType, KnnEngine, KnnSpaceType, QuorixError,
};
use quorix_storage::{AlignedBufPool, SimFile, SimStorageIo};
use quorix_vector::{
    DiskAnnRamCodes, DiskAnnSegment, DistanceMetric, ExactSimdBackend, FilteredDiskAnnParams,
    OnDiskFilterPath, QvecReader, QvecVectorEncoding, ScoreTransform, VamanaConfig,
    compute_adaptive_beam_params, cosine_similarity_f32_simd, dot_f32_simd, l2_squared_f32_simd,
    search_on_disk_filtered, write_diskann_segment,
};
use roaring::RoaringBitmap;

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
        *c = rng.next_signed() * 3.0;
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

fn brute_force_top_k_filtered(
    flat: &[f32],
    dim: usize,
    query: &[f32],
    allowed: &RoaringBitmap,
    metric: DistanceMetric,
    k: usize,
) -> Vec<(u32, f32)> {
    let backend = ExactSimdBackend::detect();
    let mut scored: Vec<(f32, u32)> = allowed
        .iter()
        .map(|node_id| {
            let start = node_id as usize * dim;
            let row = &flat[start..start + dim];
            let dist = match metric {
                DistanceMetric::L2 => l2_squared_f32_simd(row, query, backend),
                DistanceMetric::Cosine => 1.0 - cosine_similarity_f32_simd(row, query, backend),
                DistanceMetric::InnerProduct => -dot_f32_simd(row, query, backend),
            };
            (dist, node_id)
        })
        .collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    scored.into_iter().take(k).map(|(d, id)| (id, d)).collect()
}

fn recall_at_k(truth: &[u32], approx: &[u32]) -> f32 {
    if truth.is_empty() {
        return 1.0;
    }
    let set: HashSet<u32> = truth.iter().copied().collect();
    let hits = approx.iter().filter(|id| set.contains(id)).count();
    hits as f32 / truth.len() as f32
}

#[allow(clippy::too_many_arguments)]
fn build_sim_segment(
    flat: &[f32],
    doc_ids: &[u32],
    dim: usize,
    metric: DistanceMetric,
    encoding: QvecVectorEncoding,
    compression: KnnCompressionLevel,
    score_transform: Option<ScoreTransform>,
    seed: u64,
    ulid_seed: u8,
) -> (SimStorageIo, Arc<AlignedBufPool>, DiskAnnSegment<SimFile>) {
    let n = doc_ids.len();
    let config = VamanaConfig {
        max_degree: 24,
        search_list_size: 48,
        alpha: 1.2,
        compression_level: compression,
        qvec_encoding: encoding,
        metric,
        score_transform,
        seed,
        ..VamanaConfig::default()
    };
    let io = SimStorageIo::new();
    io.create_dir_all(Path::new("/diskann"))
        .expect("create /diskann");
    let pool = AlignedBufPool::new();
    let path = Path::new("/diskann/seg_filtered.qvec");

    let (_graph, ram_codes, _summary) = block_on_sync(write_diskann_segment(
        &io,
        &pool,
        path,
        make_ulid(ulid_seed),
        11,
        doc_ids.to_vec(),
        flat,
        dim,
        &config,
        None,
    ))
    .expect("write_diskann_segment");

    let reader = Arc::new(block_on_sync(QvecReader::open(&io, pool.clone(), path)).expect("open"));
    let seg = DiskAnnSegment::from_reader(reader, 0, ram_codes).expect("DiskAnnSegment");
    assert_eq!(seg.node_count() as usize, n);
    (io, pool, seg)
}

#[test]
fn ram_rabitq_fast_path_zero_graph_iops_and_high_recall() {
    let n = if cfg!(miri) { 128 } else { 2_000 };
    let dim = if cfg!(miri) { 64 } else { 128 };
    let k = 10;
    let flat = generate_clustered_dataset(n, dim, 12, 0x1070_0001, 0.35);
    let doc_ids: Vec<u32> = (0..n as u32).map(|i| i * 2 + 1).collect();

    let (_io, _pool, seg) = build_sim_segment(
        &flat,
        &doc_ids,
        dim,
        DistanceMetric::L2,
        QvecVectorEncoding::Fp32,
        KnnCompressionLevel::X32,
        None,
        42,
        1,
    );

    // 10% selectivity (<= 20% and <= 500K) must pick RamRabitqFastPath with 0 graph-hop IOPS.
    let mut allowed = RoaringBitmap::new();
    for node_id in (0..n as u32).step_by(10) {
        allowed.insert(node_id);
    }

    let queries = if cfg!(miri) { 2 } else { 20 };
    let params = FilteredDiskAnnParams::new(k)
        .with_rescore_oversample(5)
        .with_rescore_min_candidates(64);

    let mut total_recall = 0.0_f32;
    for q in 0..queries {
        let base = (q * 10) % n;
        let query = &flat[base * dim..(base + 1) * dim];
        let truth: Vec<u32> =
            brute_force_top_k_filtered(&flat, dim, query, &allowed, DistanceMetric::L2, k)
                .into_iter()
                .map(|(id, _)| id)
                .collect();

        let (hits, stats) = block_on_sync(search_on_disk_filtered(&seg, query, &allowed, &params))
            .expect("fast-path search");

        assert_eq!(stats.path, OnDiskFilterPath::RamRabitqFastPath);
        assert_eq!(
            stats.graph_hop_iops, 0,
            "fast-path must issue 0 graph-hop IOPS"
        );
        assert_eq!(
            stats.rescore_read_ops, 1,
            "fast-path must issue a single batched .qvec read_batch"
        );
        assert_eq!(stats.candidates_scanned, allowed.len() as usize);
        assert_eq!(stats.matching_cardinality, allowed.len());
        assert_eq!(stats.total_nodes, n as u64);
        assert_eq!(stats.beam_steps, 0);
        assert_eq!(hits.len(), k);

        for hit in &hits {
            assert!(
                allowed.contains(hit.node_id),
                "fast-path returned disallowed node {}",
                hit.node_id
            );
            assert_eq!(hit.doc_id, doc_ids[hit.node_id as usize]);
        }

        let got: Vec<u32> = hits.iter().map(|h| h.node_id).collect();
        total_recall += recall_at_k(&truth, &got);
    }

    let avg_recall = total_recall / queries as f32;
    assert!(
        avg_recall >= 0.96,
        "RAM RaBitQ fast-path average recall@{k} = {avg_recall:.4} < 0.96"
    );
}

#[test]
fn above_threshold_routes_to_adaptive_vamana_beam_without_leakage() {
    let n = if cfg!(miri) { 96 } else { 800 };
    let dim = 64;
    let k = 8;
    let flat = generate_clustered_dataset(n, dim, 8, 0x1070_0002, 0.4);
    let doc_ids: Vec<u32> = (0..n as u32).collect();

    let (_io, _pool, seg) = build_sim_segment(
        &flat,
        &doc_ids,
        dim,
        DistanceMetric::L2,
        QvecVectorEncoding::Fp32,
        KnnCompressionLevel::X32,
        None,
        77,
        2,
    );

    // 50% selectivity (> 20% default) must route to DiskVamanaBeam with adaptive expansion.
    let mut allowed = RoaringBitmap::new();
    for node_id in (0..n as u32).filter(|id| id % 2 == 0) {
        allowed.insert(node_id);
    }
    let query = &flat[0..dim];
    let params = FilteredDiskAnnParams::new(k)
        .with_beam_width(6)
        .with_l_search(32);

    let (eff_bw, eff_l) = compute_adaptive_beam_params(6, 32, k, 0.5);
    assert!(eff_bw > 6, "adaptive beam width should expand at 50% sel");
    assert!(eff_l > 32, "adaptive L_search should expand at 50% sel");

    let (hits, stats) = block_on_sync(search_on_disk_filtered(&seg, query, &allowed, &params))
        .expect("beam fallback search");

    assert_eq!(stats.path, OnDiskFilterPath::DiskVamanaBeam);
    assert!(stats.graph_hop_iops > 0, "beam path must traverse graph");
    assert_eq!(stats.rescore_read_ops, 0);
    assert!(stats.beam_steps > 0);
    assert_eq!(stats.effective_beam_width, eff_bw);
    assert_eq!(stats.effective_l_search, eff_l);
    assert_eq!(hits.len(), k);

    for hit in &hits {
        assert!(
            allowed.contains(hit.node_id),
            "beam path leaked disallowed node {}",
            hit.node_id
        );
    }
}

#[test]
fn edge_cases_empty_zero_k_and_matching_below_k() {
    let n = 64;
    let dim = 64;
    let flat = generate_clustered_dataset(n, dim, 4, 0x1070_0003, 0.3);
    let doc_ids: Vec<u32> = (0..n as u32).collect();

    let (_io, _pool, seg) = build_sim_segment(
        &flat,
        &doc_ids,
        dim,
        DistanceMetric::L2,
        QvecVectorEncoding::Fp32,
        KnnCompressionLevel::X32,
        None,
        99,
        3,
    );
    let query = &flat[0..dim];

    // 1. Empty bitmap -> Empty path, 0 IOPS.
    let empty = RoaringBitmap::new();
    let (hits, stats) = block_on_sync(search_on_disk_filtered(
        &seg,
        query,
        &empty,
        &FilteredDiskAnnParams::new(10),
    ))
    .expect("empty bitmap");
    assert!(hits.is_empty());
    assert_eq!(stats.path, OnDiskFilterPath::Empty);
    assert_eq!(stats.graph_hop_iops, 0);
    assert_eq!(stats.rescore_read_ops, 0);

    // 2. k == 0 -> Empty path, 0 IOPS.
    let all: RoaringBitmap = (0..n as u32).collect();
    let (hits, stats) = block_on_sync(search_on_disk_filtered(
        &seg,
        query,
        &all,
        &FilteredDiskAnnParams::new(0),
    ))
    .expect("k == 0");
    assert!(hits.is_empty());
    assert_eq!(stats.path, OnDiskFilterPath::Empty);
    assert_eq!(stats.graph_hop_iops, 0);
    assert_eq!(stats.rescore_read_ops, 0);

    // 3. matching_count < k -> returns all matching docs only.
    let mut small = RoaringBitmap::new();
    small.insert(3);
    small.insert(17);
    small.insert(42);
    let (hits, stats) = block_on_sync(search_on_disk_filtered(
        &seg,
        query,
        &small,
        &FilteredDiskAnnParams::new(10),
    ))
    .expect("small bitmap");
    assert_eq!(stats.path, OnDiskFilterPath::RamRabitqFastPath);
    assert_eq!(stats.graph_hop_iops, 0);
    assert_eq!(stats.rescore_read_ops, 1);
    assert_eq!(hits.len(), 3);
    for hit in &hits {
        assert!(small.contains(hit.node_id));
    }

    // 4. Out-of-bounds node IDs in bitmap are ignored safely.
    let mut oob = RoaringBitmap::new();
    oob.insert(500);
    oob.insert(999);
    let (hits, stats) = block_on_sync(search_on_disk_filtered(
        &seg,
        query,
        &oob,
        &FilteredDiskAnnParams::new(5),
    ))
    .expect("oob bitmap");
    assert!(hits.is_empty());
    assert_eq!(stats.path, OnDiskFilterPath::Empty);
    assert_eq!(stats.matching_cardinality, 0);
    assert_eq!(stats.graph_hop_iops, 0);
    assert_eq!(stats.rescore_read_ops, 0);

    // 5. Pre-cancelled token stops immediately before any I/O.
    let cancel = CancellationToken::new();
    cancel.cancel();
    let err = block_on_sync(search_on_disk_filtered(
        &seg,
        query,
        &small,
        &FilteredDiskAnnParams::new(3).with_cancel(cancel),
    ))
    .expect_err("cancelled must fail");
    assert!(matches!(err, QuorixError::TaskCancelled { .. }));
}

#[test]
fn score_transforms_applied_strictly_once_across_all_spaces() {
    let n = 120;
    let dim = 64;
    let flat = generate_clustered_dataset(n, dim, 6, 0x1070_0004, 0.25);
    let doc_ids: Vec<u32> = (0..n as u32).collect();
    let query = &flat[0..dim];

    let mut allowed = RoaringBitmap::new();
    for node_id in (0..n as u32).step_by(6) {
        allowed.insert(node_id);
    }

    let cases = [
        (
            DistanceMetric::L2,
            ScoreTransform::new(KnnEngine::Lucene, KnnSpaceType::L2, KnnDataType::Float)
                .expect("l2 transform"),
        ),
        (
            DistanceMetric::Cosine,
            ScoreTransform::new(
                KnnEngine::Lucene,
                KnnSpaceType::CosineSimil,
                KnnDataType::Float,
            )
            .expect("cosine transform"),
        ),
        (
            DistanceMetric::InnerProduct,
            ScoreTransform::new(
                KnnEngine::Lucene,
                KnnSpaceType::InnerProduct,
                KnnDataType::Float,
            )
            .expect("ip transform"),
        ),
    ];

    for (idx, (metric, transform)) in cases.into_iter().enumerate() {
        let (_io, _pool, seg) = build_sim_segment(
            &flat,
            &doc_ids,
            dim,
            metric,
            QvecVectorEncoding::Fp32,
            KnnCompressionLevel::X32,
            Some(transform),
            123 + idx as u64,
            10 + idx as u8,
        );

        let params =
            FilteredDiskAnnParams::new(5).with_rescore_min_candidates(allowed.len() as usize);
        let (hits, stats) = block_on_sync(search_on_disk_filtered(&seg, query, &allowed, &params))
            .expect("scored fast-path");
        assert_eq!(stats.path, OnDiskFilterPath::RamRabitqFastPath);
        assert_eq!(stats.graph_hop_iops, 0);
        assert_eq!(hits.len(), 5);

        let truth = brute_force_top_k_filtered(&flat, dim, query, &allowed, metric, 5);
        for (hit, (expected_node, expected_dist)) in hits.iter().zip(truth.iter()) {
            assert_eq!(hit.node_id, *expected_node);
            let internal = match metric {
                DistanceMetric::L2 | DistanceMetric::InnerProduct => -expected_dist,
                DistanceMetric::Cosine => 1.0 - expected_dist,
            };
            let expected_score = transform.score_from_internal(internal);
            assert!(
                (hit.score - expected_score).abs() < 1e-4,
                "metric {metric:?}: got score {}, expected {} (single transform)",
                hit.score,
                expected_score
            );
        }
    }
}

#[test]
#[ignore = "large 200K vector latency sanity test; run in release mode"]
fn ram_rabitq_fast_path_200k_latency_sanity() {
    let n = 200_000usize;
    let dim = 64usize;
    let flat = generate_clustered_dataset(n, dim, 32, 0x200_000, 0.3);
    let ram_codes = DiskAnnRamCodes::build_from_flat(&flat, dim, KnnCompressionLevel::X32, 64, 42)
        .expect("build 200K RaBitQ1 codes");

    // 200K * 10% = 20K matches; scan time sanity check.
    let mut allowed = RoaringBitmap::new();
    for i in (0..n as u32).step_by(10) {
        allowed.insert(i);
    }
    let query = &flat[0..dim];
    let prepared = ram_codes.prepare_query(query).expect("prepare");
    let start = Instant::now();
    let mut best = f32::INFINITY;
    for node_id in allowed.iter() {
        let d = ram_codes.approx_distance(&prepared, node_id, DistanceMetric::L2);
        if d < best {
            best = d;
        }
    }
    let elapsed = start.elapsed();
    assert!(best.is_finite());
    assert!(
        elapsed.as_millis() < 200,
        "20K RaBitQ1 scan took {elapsed:?} (expected << 200ms in release)"
    );
}
