//! Integration tests for parent-diversified nested k-NN via `quorix-common::ParentBitset`.

#![deny(unsafe_code)]

use std::collections::HashSet;

use quorix_common::{FixedBitset, ParentBitset};
use quorix_vector::{
    DistanceMetric, FastScanBackend, FastScanFlatStore, FilteredPlanStrategy, FilteredSearchParams,
    HnswConfig, HnswIndex, HnswQuantization, RaBitQBits,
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
}

/// Builds `num_parents` parent documents each owning `chunks_per_parent` contiguous child docs
/// laid out as `[child_0..child_{m-1}, parent]`, where Parent 0's chunks are all closest to `query`.
fn build_nested_dataset(
    num_parents: usize,
    chunks_per_parent: usize,
    dim: usize,
) -> (Vec<f32>, Vec<u32>, FixedBitset, Vec<f32>) {
    let mut rng = SplitMix64(0x6500_0001);
    let mut query = vec![0.0f32; dim];
    query[0] = 1.0;

    let total_docs = (num_parents * (chunks_per_parent + 1)) as u32;
    let mut parent_bits = FixedBitset::new_empty(total_docs);
    let mut flat = Vec::with_capacity(num_parents * chunks_per_parent * dim);
    let mut doc_ids = Vec::with_capacity(num_parents * chunks_per_parent);

    for p in 0..num_parents {
        let base_doc = (p * (chunks_per_parent + 1)) as u32;
        let parent_doc = base_doc + chunks_per_parent as u32;
        parent_bits.set(parent_doc);

        // Parent 0 sits right at the query; higher parents drift monotonically further away.
        let angle = (p as f32) * 0.06;
        let c0 = angle.cos();
        let c1 = angle.sin();
        for c in 0..chunks_per_parent {
            let mut v = vec![0.0f32; dim];
            v[0] = c0 - (c as f32) * 0.0005;
            v[1] = c1 + (c as f32) * 0.0005;
            for x in v.iter_mut().skip(2) {
                *x = rng.next_signed() * 0.001;
            }
            let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1.0e-20);
            for x in &mut v {
                *x /= norm;
            }
            flat.extend_from_slice(&v);
            doc_ids.push(base_doc + c as u32);
        }
    }

    (flat, doc_ids, parent_bits, query)
}

#[test]
fn hnsw_and_fastscan_parent_diversification_return_exact_k_distinct_parents() {
    let num_parents = if cfg!(miri) { 6 } else { 40 };
    let chunks_per_parent = if cfg!(miri) { 5 } else { 25 };
    let dim = 64usize;
    let k = if cfg!(miri) { 4 } else { 10 };
    let inner_hits = 3usize;

    let (flat, doc_ids, parent_bits, query) =
        build_nested_dataset(num_parents, chunks_per_parent, dim);
    let parent_view = ParentBitset::new(parent_bits.as_view());
    let n_children = doc_ids.len();

    let hnsw = HnswIndex::build_from_flat(
        &flat,
        dim,
        HnswConfig {
            m: if cfg!(miri) { 4 } else { 16 },
            ef_construction: if cfg!(miri) { 12 } else { 64 },
            metric: DistanceMetric::L2,
            quantization: HnswQuantization::Fp32,
            block_size: 64,
            seed: 65,
            num_threads: 1,
        },
    )
    .expect("build hnsw");

    // 1. ExactBruteForce branch.
    let params_bf = FilteredSearchParams::new(k)
        .with_brute_force_threshold(n_children)
        .with_oversample_factor(1.0);
    let (hits_bf, stats_bf) = hnsw
        .search_parent_diversified(&query, &doc_ids, parent_view, None, &params_bf, inner_hits)
        .expect("bf nested");
    assert_eq!(stats_bf.strategy, FilteredPlanStrategy::ExactBruteForce);
    assert_eq!(hits_bf.len(), k);
    let parents_bf: HashSet<u32> = hits_bf.iter().map(|h| h.parent_doc_id).collect();
    assert_eq!(parents_bf.len(), k);
    assert_eq!(hits_bf[0].parent_doc_id, chunks_per_parent as u32);
    for hit in &hits_bf {
        assert_eq!(hit.matched_children.len(), inner_hits);
        for pair in hit.matched_children.windows(2) {
            assert!(pair[0].2 >= pair[1].2);
        }
    }

    // 2. Graph traversal branch (UnfilteredHnsw / AdaptiveAcorn1) MUST NOT collapse to 1 parent.
    let mut allowed = RoaringBitmap::new();
    allowed.insert_range(0..n_children as u32);
    let params_graph = FilteredSearchParams::new(k)
        .with_ef_search(if cfg!(miri) { 12 } else { 64 })
        .with_brute_force_threshold(0)
        .with_oversample_factor(1.0);
    let (hits_graph, stats_graph) = hnsw
        .search_parent_diversified(
            &query,
            &doc_ids,
            parent_view,
            Some(&allowed),
            &params_graph,
            inner_hits,
        )
        .expect("graph nested");
    assert_eq!(stats_graph.strategy, FilteredPlanStrategy::UnfilteredHnsw);
    assert_eq!(hits_graph.len(), k);
    let parents_graph: HashSet<u32> = hits_graph.iter().map(|h| h.parent_doc_id).collect();
    assert_eq!(parents_graph.len(), k);
    assert_eq!(hits_graph[0].parent_doc_id, chunks_per_parent as u32);

    // 3. AdaptiveAcorn1 branch (exclude the very last parent's children).
    let mut filtered = allowed;
    filtered.remove((n_children - 1) as u32);
    let (hits_acorn, stats_acorn) = hnsw
        .search_parent_diversified(
            &query,
            &doc_ids,
            parent_view,
            Some(&filtered),
            &params_graph,
            inner_hits,
        )
        .expect("acorn nested");
    assert_eq!(stats_acorn.strategy, FilteredPlanStrategy::AdaptiveAcorn1);
    assert_eq!(hits_acorn.len(), k);
    let parents_acorn: HashSet<u32> = hits_acorn.iter().map(|h| h.parent_doc_id).collect();
    assert_eq!(parents_acorn.len(), k);

    // 4. Flat FastScan path.
    let fastscan =
        FastScanFlatStore::build_from_flat(&flat, dim, RaBitQBits::Four, 64, 65).expect("fastscan");
    let hits_fs = fastscan
        .search_parent_diversified(
            &query,
            &doc_ids,
            parent_view,
            k,
            DistanceMetric::L2,
            FastScanBackend::detect(),
            |_| true,
            inner_hits,
        )
        .expect("fastscan nested");
    assert_eq!(hits_fs.len(), k);
    let parents_fs: HashSet<u32> = hits_fs.iter().map(|h| h.parent_doc_id).collect();
    assert_eq!(parents_fs.len(), k);
    for hit in &hits_fs {
        assert_eq!(hit.matched_children.len(), inner_hits);
    }
}
