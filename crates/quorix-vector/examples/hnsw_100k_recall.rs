//! Release recall proof for in-memory HNSW:
//! 100,000-vector 768D HNSW index achieving >= 96% recall@10 with `ef_search = 100`
//! and deterministic serialization round-trip.

#![deny(unsafe_code)]

use std::collections::HashSet;
use std::time::Instant;

use quorix_vector::{
    DistanceMetric, ExactSimdBackend, HnswConfig, HnswIndex, HnswQuantization, HnswSearchParams,
    l2_squared_f32_simd,
};

const N_VECTORS: usize = 100_000;
const DIM: usize = 768;
const N_QUERIES: usize = 40;
const K: usize = 10;
const EF_SEARCH: usize = 100;
const OVERSAMPLE: f32 = 3.0;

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
    let mut rng = SplitMix64(0x0010_0000_0768);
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

fn main() {
    let (flat, queries) = generate_dataset();
    let cfg = HnswConfig {
        m: 16,
        ef_construction: 128,
        metric: DistanceMetric::L2,
        quantization: HnswQuantization::RaBitQ4,
        block_size: 256,
        seed: 0x61a7_0061,
        num_threads: 8,
    };

    let t_build = Instant::now();
    let index = HnswIndex::build_from_flat(&flat, DIM, cfg).expect("build 100k hnsw");
    let build_s = t_build.elapsed().as_secs_f64();

    // Serialization round-trip check.
    let encoded = index.encode_bytes();
    let decoded = HnswIndex::decode_bytes(&encoded).expect("decode 100k hnsw");
    assert_eq!(decoded.encode_bytes(), encoded, "round-trip bytes mismatch");

    let backend = ExactSimdBackend::detect();
    let params = HnswSearchParams::new(K)
        .with_ef_search(EF_SEARCH)
        .with_oversample_factor(OVERSAMPLE);

    let t_search = Instant::now();
    let mut hits = 0usize;
    for q in &queries {
        let mut truth: Vec<(usize, f32)> = flat
            .as_chunks::<DIM>()
            .0
            .iter()
            .enumerate()
            .map(|(i, row)| (i, l2_squared_f32_simd(q, row, backend)))
            .collect();
        truth.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let truth_set: HashSet<u32> = truth.into_iter().take(K).map(|(i, _)| i as u32).collect();

        let cands = decoded.search(q, &params).expect("search");
        let mut rescored: Vec<(u32, f32)> = cands
            .into_iter()
            .map(|(node, _)| {
                let row = &flat[node as usize * DIM..(node as usize + 1) * DIM];
                (node, l2_squared_f32_simd(q, row, backend))
            })
            .collect();
        rescored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        hits += rescored
            .iter()
            .take(K)
            .filter(|(node, _)| truth_set.contains(node))
            .count();
    }
    let _search_elapsed = t_search.elapsed();
    let recall = hits as f64 / (N_QUERIES * K) as f64;
    let hot_mb = index.memory_footprint_bytes() as f64 / (1024.0 * 1024.0);
    let ser_mb = encoded.len() as f64 / (1024.0 * 1024.0);

    // Measure pure HNSW search QPS (excluding brute-force ground truth).
    let t_q = Instant::now();
    for q in &queries {
        let _ = decoded.search(q, &params).expect("search");
    }
    let q_ms = t_q.elapsed().as_secs_f64() * 1000.0 / N_QUERIES as f64;

    println!(
        "100K x 768D HNSW (RaBitQ4, M={}, efC={}, efS={EF_SEARCH}, threads={}): build={build_s:.2}s, hot={hot_mb:.1} MiB, serialized={ser_mb:.1} MiB, avg_search={q_ms:.2} ms, recall@{K}={recall:.4}",
        cfg.m, cfg.ef_construction, cfg.num_threads
    );
    assert!(
        recall >= 0.96,
        "100K 768D HNSW recall@{K}={recall:.4} below 0.96 target"
    );
}
