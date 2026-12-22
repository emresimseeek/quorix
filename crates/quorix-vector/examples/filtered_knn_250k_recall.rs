//! 250K-vector selectivity recall proof for the filtered k-NN planner & adaptive ACORN-1.
//!
//! Run with:
//! `cargo run --release -p quorix-vector --example filtered_knn_250k_recall`

use std::collections::HashSet;
use std::time::Instant;

use quorix_vector::{
    DEFAULT_EXACT_BRUTE_FORCE_THRESHOLD, DistanceMetric, ExactSimdBackend, FilteredPlanStrategy,
    FilteredSearchParams, HnswConfig, HnswIndex, HnswQuantization, l2_squared_f32_simd,
};
use roaring::RoaringBitmap;

const N_VECTORS: usize = 250_000;
const DIM: usize = 128;
const N_QUERIES: usize = 50;
const K: usize = 10;
const EF_SEARCH: usize = 100;
const OVERSAMPLE: f32 = 3.0;
const MIN_RECALL: f64 = 0.95;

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

fn generate_dataset() -> (Vec<f32>, Vec<Vec<f32>>) {
    let mut rng = SplitMix64(0x0025_0000_0128);
    let clusters = 128usize;
    let bias = rng.next_unit(DIM);
    let centers: Vec<Vec<f32>> = (0..clusters).map(|_| rng.next_unit(DIM)).collect();
    let noise = 0.7f32 / ((DIM as f32) / 3.0).sqrt();

    let mut flat = Vec::with_capacity(N_VECTORS * DIM);
    let mut queries = Vec::with_capacity(N_QUERIES);
    for row in 0..(N_VECTORS + N_QUERIES) {
        let c = &centers[row % clusters];
        let mut v: Vec<f32> = (0..DIM)
            .map(|i| c[i] + rng.next_signed() * noise + 0.35 * bias[i])
            .collect();
        let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1.0e-20);
        for x in &mut v {
            *x /= norm;
        }
        if row < N_VECTORS {
            flat.extend_from_slice(&v);
        } else {
            queries.push(v);
        }
    }
    (flat, queries)
}

fn build_filter_bitmap(target_count: usize, seed: u64) -> RoaringBitmap {
    let mut rng = SplitMix64(seed);
    let mut bm = RoaringBitmap::new();
    let target = target_count.min(N_VECTORS);
    // Use deterministic stride + slight jitter for uncorrelated selectivity across clusters.
    if target == N_VECTORS {
        bm.insert_range(0..N_VECTORS as u32);
        return bm;
    }
    let threshold = ((target as u128) * (u64::MAX as u128) / (N_VECTORS as u128)) as u64;
    for id in 0..N_VECTORS as u32 {
        if rng.next_u64() <= threshold {
            bm.insert(id);
        }
    }
    let mut cursor = 0u32;
    while (bm.len() as usize) < target && cursor < N_VECTORS as u32 {
        bm.insert(cursor);
        cursor += 1;
    }
    while (bm.len() as usize) > target {
        if let Some(last) = bm.max() {
            bm.remove(last);
        }
    }
    bm
}

fn main() {
    let (flat, queries) = generate_dataset();
    let cfg = HnswConfig {
        m: 16,
        ef_construction: 128,
        metric: DistanceMetric::L2,
        quantization: HnswQuantization::RaBitQ4,
        block_size: 128,
        seed: 0x6300_0250,
        num_threads: 8,
    };

    let t_build = Instant::now();
    let index = HnswIndex::build_from_flat(&flat, DIM, cfg).expect("build 250k hnsw");
    let build_s = t_build.elapsed().as_secs_f64();
    println!(
        "Built 250K x {DIM}D HNSW (RaBitQ4, M=16, efC=128, threads=8) in {build_s:.2}s (hot={:.1} MiB)",
        index.memory_footprint_bytes() as f64 / (1024.0 * 1024.0)
    );

    let backend = ExactSimdBackend::detect();
    let selectivities: &[(&str, usize)] = &[
        ("0.1%", 250),
        ("1%", 2_500),
        ("5%", 12_500),
        ("10%", 25_001),
        ("20%", 50_000),
        ("50%", 125_000),
    ];

    let params = FilteredSearchParams::new(K)
        .with_ef_search(EF_SEARCH)
        .with_oversample_factor(OVERSAMPLE)
        .with_brute_force_threshold(DEFAULT_EXACT_BRUTE_FORCE_THRESHOLD);

    println!(
        "{:<6} {:>9} {:<16} {:>9} {:>10} {:>12} {:>10}",
        "Sel", "Eligible", "Strategy", "Recall@10", "Avg(ms)", "AvgDistComp", "Avg2Hop"
    );

    for (idx, &(label, target_count)) in selectivities.iter().enumerate() {
        let bm = build_filter_bitmap(target_count, 0xfeed_0000 + idx as u64);
        let mut hits_total = 0usize;
        let mut dist_total = 0usize;
        let mut two_hop_total = 0usize;
        let mut strategy = FilteredPlanStrategy::ExactBruteForce;
        let mut search_ns = 0u128;

        for q in &queries {
            let mut truth: Vec<(u32, f32)> = bm
                .iter()
                .map(|id| {
                    let row = &flat[id as usize * DIM..(id as usize + 1) * DIM];
                    (id, l2_squared_f32_simd(q, row, backend))
                })
                .collect();
            truth.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            let truth_set: HashSet<u32> = truth.into_iter().take(K).map(|(id, _)| id).collect();

            let t0 = Instant::now();
            let (got, stats) = index
                .search_filtered_with_raw_fp32(q, &bm, Some(&flat), &params)
                .expect("filtered search");
            search_ns += t0.elapsed().as_nanos();
            strategy = stats.strategy;
            dist_total += stats.distance_computations;
            two_hop_total += stats.two_hop_expansions;

            hits_total += got
                .iter()
                .filter(|&&(id, _)| truth_set.contains(&id))
                .count();
        }

        let recall = hits_total as f64 / (N_QUERIES * K) as f64;
        let avg_ms = (search_ns as f64 / N_QUERIES as f64) / 1.0e6;
        let avg_dist = dist_total / N_QUERIES;
        let avg_2hop = two_hop_total / N_QUERIES;
        let eligible = bm.len();
        println!(
            "{label:<6} {eligible:>9} {strategy:<16?} {recall:>9.4} {avg_ms:>10.3} {avg_dist:>12} {avg_2hop:>10}"
        );
        assert!(
            recall >= MIN_RECALL,
            "recall@10={recall:.4} < {MIN_RECALL:.2} at selectivity {label} ({strategy:?})"
        );
    }
}
