//! Release timing comparison for NRT flat vs HNSW:
//! Indexing 100,000 768D vectors in 10 x 10K NRT flat FastScan segments vs building a
//! standard M=16, efConstruction=64 HNSW graph on flush.

#![deny(unsafe_code)]

use std::collections::BinaryHeap;
use std::time::Instant;

use quorix_vector::{ExactSimdBackend, FastScanFlatStore, RaBitQBits, l2_squared_f32_simd};

const TOTAL_VECTORS: usize = 100_000;
const SEGMENT_SIZE: usize = 10_000;
const DIM: usize = 768;
const M: usize = 16;
const EF_CONSTRUCTION: usize = 64;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let bits = ((z ^ (z >> 31)) >> 40) as u32;
        (bits as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
}

#[derive(Clone, Copy)]
struct OrdDist(f32, usize);

impl PartialEq for OrdDist {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits() && self.1 == other.1
    }
}

impl Eq for OrdDist {}

impl PartialOrd for OrdDist {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdDist {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .total_cmp(&other.0)
            .then_with(|| self.1.cmp(&other.1))
    }
}

/// Minimal single-layer HNSW builder baseline (`M=16, efConstruction=64`, NEON L2).
fn build_hnsw_flush_baseline(flat: &[f32], n: usize, dim: usize) -> usize {
    let backend = ExactSimdBackend::detect();
    let mut adj: Vec<Vec<u32>> = vec![Vec::with_capacity(M * 2); n];
    let mut visited = vec![0u32; n];
    let mut stamp = 0u32;
    let mut edge_count = 0usize;

    for i in 1..n {
        stamp = stamp.wrapping_add(1);
        let qi = &flat[i * dim..(i + 1) * dim];
        let mut entry = i - 1;
        let mut entry_d = l2_squared_f32_simd(qi, &flat[entry * dim..(entry + 1) * dim], backend);

        // Greedy beam search (`ef = EF_CONSTRUCTION`) starting from recent node.
        let mut candidates = BinaryHeap::new(); // min-heap via negated distance
        let mut best: BinaryHeap<OrdDist> = BinaryHeap::with_capacity(EF_CONSTRUCTION + 1); // max-heap
        visited[entry] = stamp;
        candidates.push(OrdDist(-entry_d, entry));
        best.push(OrdDist(entry_d, entry));

        while let Some(OrdDist(neg_d, u)) = candidates.pop() {
            let d = -neg_d;
            if best.len() >= EF_CONSTRUCTION
                && let Some(worst) = best.peek()
                && d > worst.0
            {
                break;
            }
            for &nb_u32 in &adj[u] {
                let nb = nb_u32 as usize;
                if visited[nb] == stamp {
                    continue;
                }
                visited[nb] = stamp;
                let nd = l2_squared_f32_simd(qi, &flat[nb * dim..(nb + 1) * dim], backend);
                if best.len() < EF_CONSTRUCTION || best.peek().is_none_or(|w| nd < w.0) {
                    candidates.push(OrdDist(-nd, nb));
                    best.push(OrdDist(nd, nb));
                    if best.len() > EF_CONSTRUCTION {
                        best.pop();
                    }
                }
            }
            entry = u;
            entry_d = d;
        }
        let _ = (entry, entry_d);

        let mut neighbors: Vec<OrdDist> = best.into_vec();
        neighbors.sort();
        neighbors.truncate(M);
        for OrdDist(_, nb) in neighbors {
            adj[i].push(nb as u32);
            adj[nb].push(i as u32);
            edge_count += 2;
            if adj[nb].len() > M * 2 {
                adj[nb].truncate(M * 2);
            }
        }
    }
    edge_count
}

fn main() {
    let mut rng = SplitMix64(0x100_000_768);
    let mut flat = Vec::with_capacity(SEGMENT_SIZE * DIM);
    for _ in 0..(SEGMENT_SIZE * DIM) {
        flat.push(rng.next_f32());
    }

    // Time 10 x 10K NRT flat FastScan flushes = 100,000 768D vectors.
    let t_flat = Instant::now();
    let mut total_blocks = 0usize;
    for seg in 0..(TOTAL_VECTORS / SEGMENT_SIZE) {
        let store =
            FastScanFlatStore::build_from_flat(&flat, DIM, RaBitQBits::One, 256, 0x42 + seg as u64)
                .expect("flat fastscan build");
        total_blocks += store.num_blocks();
    }
    let flat_elapsed = t_flat.elapsed();
    let per_seg_flat_ms = flat_elapsed.as_secs_f64() * 1000.0 / 10.0;

    // Measure 1 x 10K HNSW flush (extrapolated x10 for 100K, since each 10K segment builds
    // independently on flush).
    let t_hnsw = Instant::now();
    let edges = build_hnsw_flush_baseline(&flat, SEGMENT_SIZE, DIM);
    let hnsw_one_seg = t_hnsw.elapsed();
    let hnsw_100k_est = hnsw_one_seg.as_secs_f64() * 10.0;
    let speedup = hnsw_100k_est / flat_elapsed.as_secs_f64();

    println!(
        "NRT Flat FastScan 100K x 768D (10x10K): {:.3}s ({:.1} ms / 10K flush, blocks={total_blocks})",
        flat_elapsed.as_secs_f64(),
        per_seg_flat_ms
    );
    println!(
        "HNSW-on-flush baseline (M={M}, efC={EF_CONSTRUCTION}, 10K={:.3}s, 100K={:.3}s, edges={edges})",
        hnsw_one_seg.as_secs_f64(),
        hnsw_100k_est
    );
    println!("Speedup: {:.2}x (target >= 5.0x)", speedup);
    assert!(
        speedup >= 5.0,
        "NRT flat speedup {speedup:.2}x below 5.0x target"
    );
}
