//! Acceptance tests for automatic `ef_search` tombstone inflation and centroid drift
//! requantization.

#![deny(unsafe_code)]

use std::collections::HashSet;

use quorix_vector::{
    DEFAULT_CENTROID_DRIFT_THRESHOLD, DistanceMetric, FilteredSearchParams, HnswBuildLimiter,
    HnswConfig, HnswIndex, HnswQuantization, SegmentCentroidStats, evaluate_centroid_drift,
    inflate_ef_search_for_deletes, rebuild_hnsw_with_drift_check, requantize_merged_vectors,
};
use roaring::RoaringBitmap;

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_signed(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn gen_shifted_vectors(count: usize, dim: usize, shift: &[f32], seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    let mut out = Vec::with_capacity(count * dim);
    for _ in 0..count {
        for &s in shift.iter().take(dim) {
            out.push(s + rng.next_signed() * 0.45);
        }
    }
    out
}

fn exact_top_k_l2(
    flat: &[f32],
    dim: usize,
    allowed: &RoaringBitmap,
    query: &[f32],
    k: usize,
) -> HashSet<u32> {
    let mut dists: Vec<(u32, f32)> = allowed
        .iter()
        .map(|id| {
            let row = &flat[id as usize * dim..(id as usize + 1) * dim];
            let d2: f32 = row
                .iter()
                .zip(query.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum();
            (id, d2)
        })
        .collect();
    dists.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    dists.into_iter().take(k).map(|(id, _)| id).collect()
}

fn compute_recall_at_k(
    index: &HnswIndex,
    flat: &[f32],
    dim: usize,
    allowed: &RoaringBitmap,
    queries: &[Vec<f32>],
    params: &FilteredSearchParams,
) -> f64 {
    let k = params.base.k;
    let mut total_hits = 0usize;
    let mut total_expected = 0usize;
    for q in queries {
        let exact = exact_top_k_l2(flat, dim, allowed, q, k);
        let (hits, _stats) = index
            .search_filtered_with_raw_fp32(q, allowed, Some(flat), params)
            .expect("filtered search succeeds");
        for &(id, _) in &hits {
            if exact.contains(&id) {
                total_hits += 1;
            }
        }
        total_expected += exact.len();
    }
    total_hits as f64 / total_expected.max(1) as f64
}

#[test]
fn inflate_ef_search_edge_cases_and_formula() {
    assert_eq!(inflate_ef_search_for_deletes(0, 0.25, 400), 0);
    assert_eq!(inflate_ef_search_for_deletes(100, 0.0, 400), 100);
    assert_eq!(inflate_ef_search_for_deletes(100, -0.5, 400), 100);
    assert_eq!(inflate_ef_search_for_deletes(100, f64::NAN, 400), 100);
    assert_eq!(inflate_ef_search_for_deletes(100, f64::INFINITY, 400), 100);
    assert_eq!(inflate_ef_search_for_deletes(100, 0.25, 400), 134);
    assert_eq!(inflate_ef_search_for_deletes(100, 0.50, 400), 200);
    assert_eq!(inflate_ef_search_for_deletes(100, 0.90, 400), 400);
    assert_eq!(inflate_ef_search_for_deletes(100, 1.0, 400), 400);
    assert_eq!(inflate_ef_search_for_deletes(100, 1.5, 400), 400);
    // Never shrink below requested ef_search when max_cap < ef_search.
    assert_eq!(inflate_ef_search_for_deletes(100, 0.25, 50), 100);
}

#[test]
fn delete_25_percent_preserves_recall_with_ef_inflation() {
    let dim = if cfg!(miri) { 8 } else { 32 };
    let count = if cfg!(miri) { 40 } else { 600 };
    let k = if cfg!(miri) { 5 } else { 10 };
    let ef_search = if cfg!(miri) { 16 } else { 48 };
    let query_count = if cfg!(miri) { 3 } else { 25 };

    let zero_shift = vec![0.0f32; dim];
    let flat = gen_shifted_vectors(count, dim, &zero_shift, 0x1029_3847);
    let config = HnswConfig {
        m: if cfg!(miri) { 6 } else { 16 },
        ef_construction: if cfg!(miri) { 24 } else { 128 },
        metric: DistanceMetric::L2,
        quantization: HnswQuantization::RaBitQ4,
        block_size: 64,
        seed: 0xfeed_face,
        num_threads: 1,
    };
    let index = HnswIndex::build_from_flat(&flat, dim, config).expect("build HNSW");

    // Delete 25% of vectors uniformly.
    let mut live = RoaringBitmap::new();
    for id in 0..count as u32 {
        if id % 4 != 0 {
            live.insert(id);
        }
    }
    let del_ratio = 1.0 - (live.len() as f64 / count as f64);
    assert!((del_ratio - 0.25).abs() < 0.03);

    let queries: Vec<Vec<f32>> = (0..query_count)
        .map(|i| {
            let idx = (i * 17 + 3) % count;
            flat[idx * dim..(idx + 1) * dim].to_vec()
        })
        .collect();

    let params = FilteredSearchParams::new(k)
        .with_ef_search(ef_search)
        .with_brute_force_threshold(0) // Force HNSW/ACORN-1 traversal so inflation is exercised.
        .with_delete_ratio(del_ratio);
    let recall = compute_recall_at_k(&index, &flat, dim, &live, &queries, &params);
    if !cfg!(miri) {
        assert!(
            recall >= 0.95,
            "expected recall@{k} >= 0.95 at 25% deletes with ef_search inflation, got {recall:.4}"
        );
    } else {
        assert!(recall > 0.0, "expected positive recall under Miri");
    }
}

#[test]
fn centroid_drift_stats_merge_and_zero_norm() {
    let dim = 4;
    let a = [1.0f32, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0];
    let b = [0.0f32, 2.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0];
    let stats_a = SegmentCentroidStats::from_flat(&a, dim).expect("stats_a");
    let stats_b = SegmentCentroidStats::from_flat(&b, dim).expect("stats_b");
    let merged = SegmentCentroidStats::merge(&[&stats_a, &stats_b]).expect("merge");
    assert_eq!(merged.live_count, 4);
    assert!((merged.mean[0] - 1.0).abs() < 1e-6);
    assert!((merged.mean[1] - 1.5).abs() < 1e-6);

    let empty = SegmentCentroidStats::from_flat(&[], dim).expect("empty");
    assert_eq!(empty.compute_drift_ratio(&[1.0; 4]).expect("drift"), 0.0);

    let decision = evaluate_centroid_drift(&merged, &[1.0, 1.5, 0.0, 0.0], 0.25).expect("eval");
    assert!(!decision.should_requantize);
    assert!(decision.drift_ratio < 1e-5);
}

#[test]
fn centroid_drift_triggers_requantization_and_stable_reuses_seed() {
    let dim = if cfg!(miri) { 8 } else { 32 };
    let count = if cfg!(miri) { 32 } else { 400 };
    let k = if cfg!(miri) { 4 } else { 10 };
    let query_count = if cfg!(miri) { 2 } else { 20 };

    let origin = vec![0.0f32; dim];
    let initial_flat = gen_shifted_vectors(count, dim, &origin, 0xaa11_bb22);
    let initial_stats = SegmentCentroidStats::from_flat(&initial_flat, dim).expect("init stats");

    let config = HnswConfig {
        m: if cfg!(miri) { 6 } else { 16 },
        ef_construction: if cfg!(miri) { 20 } else { 128 },
        metric: DistanceMetric::L2,
        quantization: HnswQuantization::RaBitQ4,
        block_size: 64,
        seed: 0x51a7_0069,
        num_threads: 1,
    };

    // 1. Stable distribution: drift_ratio <= 0.25 reuses (centroid, fht_seed).
    let stable_flat = gen_shifted_vectors(count, dim, &origin, 0xcc33_dd44);
    let stable = rebuild_hnsw_with_drift_check(
        &stable_flat,
        dim,
        &initial_stats.mean,
        config,
        Some(DEFAULT_CENTROID_DRIFT_THRESHOLD),
    )
    .expect("stable rebuild");
    assert!(!stable.requantized);
    assert!(!stable.decision.should_requantize);
    assert_eq!(stable.fht_seed, config.seed);
    assert_eq!(stable.centroid, initial_stats.mean);

    // 2. Shifted distribution: ||c_live - c_shard|| / avg_norm > 0.25 triggers requantization.
    let shifted_center = vec![1.5f32; dim];
    let shifted_flat = gen_shifted_vectors(count, dim, &shifted_center, 0xee55_ff66);
    let limiter = HnswBuildLimiter::new(1);
    let drifted = requantize_merged_vectors(
        &shifted_flat,
        dim,
        &initial_stats.mean,
        config,
        Some(DEFAULT_CENTROID_DRIFT_THRESHOLD),
        &limiter,
    )
    .expect("drifted rebuild");
    assert!(drifted.requantized);
    assert!(drifted.decision.should_requantize);
    assert!(drifted.decision.drift_ratio > DEFAULT_CENTROID_DRIFT_THRESHOLD);
    assert_ne!(drifted.fht_seed, config.seed);
    assert_ne!(drifted.centroid, initial_stats.mean);

    let all_live: RoaringBitmap = (0..count as u32).collect();
    let queries: Vec<Vec<f32>> = (0..query_count)
        .map(|i| {
            let idx = (i * 11 + 1) % count;
            shifted_flat[idx * dim..(idx + 1) * dim].to_vec()
        })
        .collect();
    let params = FilteredSearchParams::new(k)
        .with_ef_search(if cfg!(miri) { 16 } else { 64 })
        .with_brute_force_threshold(0)
        .with_delete_ratio(0.0);
    let recall = compute_recall_at_k(
        &drifted.index,
        &shifted_flat,
        dim,
        &all_live,
        &queries,
        &params,
    );
    if !cfg!(miri) {
        assert!(
            recall >= 0.95,
            "expected recall@{k} >= 0.95 after drift requantization, got {recall:.4}"
        );
    } else {
        assert!(recall > 0.0, "expected positive recall under Miri");
    }
}
