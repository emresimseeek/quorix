//! Integration tests for the cost-based filtered k-NN planner & adaptive ACORN-1.

#![deny(unsafe_code)]

use quorix_common::{CancellationToken, QuorixError};
use quorix_vector::ExactSimdBackend;
use quorix_vector::{
    DistanceMetric, FilterExecutionMode, FilteredPlanStrategy, FilteredSearchParams, HnswConfig,
    HnswIndex, HnswQuantization, RadialConstraint, l2_squared_f32_simd,
};
use roaring::RoaringBitmap;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_signed(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }

    fn next_unit(&mut self, dim: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..dim).map(|_| self.next_signed()).collect();
        let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1.0e-20);
        for x in &mut v {
            *x /= norm;
        }
        v
    }
}

fn generate_clustered(dim: usize, n: usize, clusters: usize, seed: u64) -> Vec<f32> {
    let mut rng = SplitMix64(seed);
    let bias = rng.next_unit(dim);
    let centers: Vec<Vec<f32>> = (0..clusters).map(|_| rng.next_unit(dim)).collect();
    let noise = 0.6f32 / ((dim as f32) / 3.0).sqrt();
    let mut flat = Vec::with_capacity(n * dim);
    for row in 0..n {
        let c = &centers[row % clusters];
        let mut v: Vec<f32> = (0..dim)
            .map(|i| c[i] + rng.next_signed() * noise + 0.35 * bias[i])
            .collect();
        let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1.0e-20);
        for x in &mut v {
            *x /= norm;
        }
        flat.extend_from_slice(&v);
    }
    flat
}

#[test]
fn planner_switches_between_exact_bruteforce_acorn1_and_unfiltered() {
    let dim = 64;
    let n = if cfg!(miri) { 16 } else { 200 };
    let m = if cfg!(miri) { 4 } else { 8 };
    let ef_c = if cfg!(miri) { 12 } else { 48 };
    let k = if cfg!(miri) { 3 } else { 10 };
    let threshold = if cfg!(miri) { 4 } else { 25 };

    let flat = generate_clustered(dim, n, 8, 0x6300_0001);
    let index = HnswIndex::build_from_flat(
        &flat,
        dim,
        HnswConfig {
            m,
            ef_construction: ef_c,
            metric: DistanceMetric::L2,
            quantization: HnswQuantization::RaBitQ4,
            block_size: 64,
            seed: 63,
            num_threads: 1,
        },
    )
    .expect("build hnsw");

    let query = &flat[0..dim];

    // 1. Empty bitmap returns empty immediately with zero distance computations.
    let empty = RoaringBitmap::new();
    let (hits, stats) = index
        .search_filtered(
            query,
            &empty,
            &FilteredSearchParams::new(k).with_brute_force_threshold(threshold),
        )
        .expect("empty");
    assert!(hits.is_empty());
    assert_eq!(stats.distance_computations, 0);

    // 2. Cardinality <= threshold selects ExactBruteForce with 100% exact recall.
    let mut small = RoaringBitmap::new();
    let step = if cfg!(miri) { 4 } else { 10 };
    for i in (0..n as u32).step_by(step) {
        small.insert(i);
    }
    assert!((small.len() as usize) <= threshold);
    let params_bf = FilteredSearchParams::new(k)
        .with_brute_force_threshold(threshold)
        .with_oversample_factor(1.0);
    let (hits_bf, stats_bf) = index
        .search_filtered_with_raw_fp32(query, &small, Some(&flat), &params_bf)
        .expect("bf");
    assert_eq!(stats_bf.strategy, FilteredPlanStrategy::ExactBruteForce);
    assert_eq!(stats_bf.distance_computations, small.len() as usize);
    assert_eq!(hits_bf.len(), k.min(small.len() as usize));
    assert_eq!(hits_bf[0].0, 0);
    assert!(hits_bf[0].1.abs() < 1.0e-5);

    // Ground truth check for ExactBruteForce.
    let backend = ExactSimdBackend::detect();
    let mut truth: Vec<(u32, f32)> = small
        .iter()
        .map(|i| {
            let row = &flat[i as usize * dim..(i as usize + 1) * dim];
            (i, -l2_squared_f32_simd(query, row, backend))
        })
        .collect();
    truth.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    truth.truncate(k);
    assert_eq!(
        hits_bf.iter().map(|&(i, _)| i).collect::<Vec<_>>(),
        truth.iter().map(|&(i, _)| i).collect::<Vec<_>>()
    );

    // 3. Cardinality > threshold and < n selects AdaptiveAcorn1 (and expands 2-hop on sparse filter).
    let mut sparse = RoaringBitmap::new();
    let sparse_step = if cfg!(miri) { 2 } else { 5 };
    for i in (0..n as u32).step_by(sparse_step) {
        sparse.insert(i);
    }
    assert!((sparse.len() as usize) > threshold && (sparse.len() as usize) < n);
    let params_acorn = FilteredSearchParams::new(k)
        .with_ef_search(if cfg!(miri) { 12 } else { 64 })
        .with_brute_force_threshold(threshold)
        .with_oversample_factor(1.0);
    let (hits_acorn, stats_acorn) = index
        .search_filtered_with_raw_fp32(query, &sparse, Some(&flat), &params_acorn)
        .expect("acorn");
    assert_eq!(stats_acorn.strategy, FilteredPlanStrategy::AdaptiveAcorn1);
    if !cfg!(miri) {
        assert!(stats_acorn.two_hop_expansions > 0);
    }
    assert!(hits_acorn.iter().all(|&(id, _)| sparse.contains(id)));
    assert_eq!(hits_acorn[0].0, 0);

    // 4. All vectors eligible selects UnfilteredHnsw.
    let mut all = RoaringBitmap::new();
    all.insert_range(0..n as u32);
    let (hits_all, stats_all) = index
        .search_filtered(
            query,
            &all,
            &FilteredSearchParams::new(k)
                .with_ef_search(if cfg!(miri) { 12 } else { 48 })
                .with_brute_force_threshold(threshold)
                .with_oversample_factor(1.0),
        )
        .expect("unfiltered");
    assert_eq!(stats_all.strategy, FilteredPlanStrategy::UnfilteredHnsw);
    assert_eq!(hits_all.len(), k);
}

#[test]
fn radial_filters_post_filter_dls_and_cancellation() {
    let dim = 64;
    let n = if cfg!(miri) { 12 } else { 80 };
    let flat = generate_clustered(dim, n, 4, 0x6300_0002);
    let index = HnswIndex::build_from_flat(
        &flat,
        dim,
        HnswConfig {
            m: if cfg!(miri) { 4 } else { 8 },
            ef_construction: if cfg!(miri) { 12 } else { 32 },
            metric: DistanceMetric::L2,
            quantization: HnswQuantization::Fp32,
            block_size: 64,
            seed: 9,
            num_threads: 1,
        },
    )
    .expect("build");

    let query = &flat[0..dim];
    let mut all = RoaringBitmap::new();
    all.insert_range(0..n as u32);

    // MaxDistance(0.001) must only keep exact/near-zero L2^2 match (node 0).
    let (radial_hits, _) = index
        .search_filtered(
            query,
            &all,
            &FilteredSearchParams::radial_only(RadialConstraint::MaxDistance(0.001))
                .with_brute_force_threshold(n),
        )
        .expect("radial max_distance");
    assert!(!radial_hits.is_empty());
    assert!(radial_hits.iter().all(|&(_, score)| -score <= 0.001));
    assert_eq!(radial_hits[0].0, 0);

    // MinScore(-0.001) matches the same constraint on L2 (score = -l2_sq).
    let (min_hits, _) = index
        .search_filtered(
            query,
            &all,
            &FilteredSearchParams::radial_only(RadialConstraint::MinScore(-0.001))
                .with_brute_force_threshold(n),
        )
        .expect("radial min_score");
    assert!(min_hits.iter().all(|&(_, score)| score >= -0.001));
    assert_eq!(min_hits[0].0, 0);

    // PostFilter mode MUST STILL enforce mandatory_live_and_dls (node 0 excluded).
    let mut dls_live = all.clone();
    dls_live.remove(0);
    let mut user_filter = RoaringBitmap::new();
    user_filter.insert(0);
    user_filter.insert(1);
    user_filter.insert(2);
    let (post_hits, _) = index
        .search_post_filtered(
            query,
            &dls_live,
            Some(&user_filter),
            &FilteredSearchParams::new(5)
                .with_filter_mode(FilterExecutionMode::PostFilter)
                .with_brute_force_threshold(0)
                .with_ef_search(n)
                .with_oversample_factor(1.0),
        )
        .expect("post filter");
    assert!(post_hits.iter().all(|&(id, _)| id != 0));
    assert!(post_hits.iter().all(|&(id, _)| user_filter.contains(id)));

    // Cooperative CancellationToken check in both ExactBruteForce and AdaptiveAcorn1.
    let cancel = CancellationToken::new();
    cancel.cancel();
    assert!(matches!(
        index.search_filtered(
            query,
            &all,
            &FilteredSearchParams::new(3)
                .with_brute_force_threshold(n)
                .with_cancel(cancel.clone())
        ),
        Err(QuorixError::TaskCancelled { .. })
    ));
    assert!(matches!(
        index.search_filtered(
            query,
            &dls_live,
            &FilteredSearchParams::new(3)
                .with_brute_force_threshold(0)
                .with_cancel(cancel)
        ),
        Err(QuorixError::TaskCancelled { .. })
    ));
}
