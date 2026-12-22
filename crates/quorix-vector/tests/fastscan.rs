//! Integration tests for 32-vector transposed 64B FastScan and IVF posting lists.

#![deny(unsafe_code)]

use std::collections::HashSet;

use quorix_common::SimdCaps;
use quorix_vector::{
    DistanceMetric, FASTSCAN_BLOCK_ALIGN, FastScanBackend, FastScanFlatStore, IvfFastScanIndex,
    NRT_FLAT_FASTSCAN_MAX_VECTORS, QuantizedLut4, RaBitQBits, RaBitQStore,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_signed_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }

    fn next_unit_vec(&mut self, dim: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..dim).map(|_| self.next_signed_f32()).collect();
        let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1.0e-20);
        for x in &mut v {
            *x /= norm;
        }
        v
    }
}

fn generate_clustered_dataset(
    dim: usize,
    n_vectors: usize,
    n_queries: usize,
    clusters: usize,
    seed: u64,
) -> (Vec<f32>, Vec<Vec<f32>>) {
    let mut rng = SplitMix64(seed);
    let bias = rng.next_unit_vec(dim);
    let centers: Vec<Vec<f32>> = (0..clusters).map(|_| rng.next_unit_vec(dim)).collect();
    let noise = 0.7f32 / ((dim as f32) / 3.0).sqrt();
    let mut dataset = Vec::with_capacity(n_vectors * dim);
    let mut queries = Vec::with_capacity(n_queries);
    for row in 0..(n_vectors + n_queries) {
        let center = &centers[row % clusters];
        let mut v: Vec<f32> = (0..dim)
            .map(|i| center[i] + rng.next_signed_f32() * noise + 0.35 * bias[i])
            .collect();
        let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1.0e-20);
        for x in &mut v {
            *x /= norm;
        }
        if row < n_vectors {
            dataset.extend_from_slice(&v);
        } else {
            queries.push(v);
        }
    }
    (dataset, queries)
}

fn exact_score(a: &[f32], b: &[f32], metric: DistanceMetric) -> f32 {
    match metric {
        DistanceMetric::L2 => -a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = x - y;
                d * d
            })
            .sum::<f32>(),
        DistanceMetric::InnerProduct => a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum(),
        DistanceMetric::Cosine => {
            let dot: f32 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
            let na: f32 = a.iter().map(|&x| x * x).sum::<f32>().sqrt();
            let nb: f32 = b.iter().map(|&x| x * x).sum::<f32>().sqrt();
            let denom = na * nb;
            if denom <= 1.0e-20 { 0.0 } else { dot / denom }
        }
    }
}

#[test]
fn fastscan_transposed_matches_untransposed_100_percent_and_is_64b_aligned() {
    assert_eq!(NRT_FLAT_FASTSCAN_MAX_VECTORS, 10_000);
    let dims: &[usize] = if cfg!(miri) {
        &[64, 65]
    } else {
        &[64, 65, 127, 384, 768, 1536]
    };
    let counts: &[usize] = if cfg!(miri) {
        &[1, 31, 33]
    } else {
        &[1, 31, 32, 33, 64, 100]
    };
    let backends = [
        FastScanBackend::Avx512Bw,
        FastScanBackend::Avx2Vpshufb,
        FastScanBackend::NeonVtbl,
        FastScanBackend::Scalar,
    ];

    for &dim in dims {
        for &count in counts {
            let (dataset, queries) =
                generate_clustered_dataset(dim, count, 1, 8, 0x5800 + dim as u64);
            let query = &queries[0];

            for bits in [RaBitQBits::One, RaBitQBits::Two, RaBitQBits::Four] {
                let rabitq =
                    RaBitQStore::build_from_flat(&dataset, dim, bits, 256, 77).expect("rabitq");
                let fs = FastScanFlatStore::from_rabitq_store(&rabitq);

                assert_eq!(fs.len(), count);
                assert_eq!(fs.blocks().as_ptr() as usize % FASTSCAN_BLOCK_ALIGN, 0);
                assert_eq!(fs.block_stride_bytes() % FASTSCAN_BLOCK_ALIGN, 0);

                let q_rot = fs.rotator().rotate_centered(query).expect("rotate");
                let lut_q = QuantizedLut4::from_rotated(&q_rot, bits).expect("lut");
                let expected_sums: Vec<u32> = (0..count)
                    .map(|i| lut_q.eval_untransposed(rabitq.code(i)).0)
                    .collect();

                for backend in backends {
                    let got_sums = fs.accumulate_raw_sums(&lut_q, backend);
                    assert_eq!(
                        got_sums, expected_sums,
                        "raw sum mismatch dim={dim} count={count} bits={bits:?} backend={backend}"
                    );
                }

                // Verify bit-identical metric scores across all backends vs scalar.
                for metric in [
                    DistanceMetric::L2,
                    DistanceMetric::InnerProduct,
                    DistanceMetric::Cosine,
                ] {
                    let p_scalar = fs
                        .prepare_query_with_backend(query, FastScanBackend::Scalar)
                        .expect("p scalar");
                    let ref_scores = fs.score_all_blocks(&p_scalar, metric);
                    for backend in backends {
                        let p_b = fs
                            .prepare_query_with_backend(query, backend)
                            .expect("p backend");
                        let got_scores = fs.score_all_blocks(&p_b, metric);
                        let ref_bits: Vec<u32> = ref_scores.iter().map(|v| v.to_bits()).collect();
                        let got_bits: Vec<u32> = got_scores.iter().map(|v| v.to_bits()).collect();
                        assert_eq!(got_bits, ref_bits, "score mismatch {metric:?} {backend}");
                    }
                }
            }
        }
    }

    // Verify backend resolution does not assume avx512bw without live host check.
    let caps = SimdCaps {
        avx512f: true,
        avx2: true,
        ..SimdCaps::scalar()
    };
    assert!(FastScanBackend::effective_for_caps(caps).is_executable_on_host());
    #[cfg(all(not(miri), target_arch = "aarch64"))]
    assert_eq!(FastScanBackend::detect(), FastScanBackend::NeonVtbl);
    #[cfg(miri)]
    assert_eq!(FastScanBackend::detect(), FastScanBackend::Scalar);
}

#[test]
fn fastscan_flat_and_ivf_recall_at_10_after_rescoring() {
    let (dim, count, n_queries, k, nlist, nprobe) = if cfg!(miri) {
        (64, 48, 2, 4, 4, 2)
    } else {
        (768, 512, 12, 10, 16, 4)
    };
    let (dataset, queries) =
        generate_clustered_dataset(dim, count, n_queries, nlist, 0x58_f00d_u64);
    let rescore_k = (3 * k).min(count);

    for bits in [RaBitQBits::One, RaBitQBits::Two, RaBitQBits::Four] {
        let fs = FastScanFlatStore::build_from_flat(&dataset, dim, bits, 256, 33).expect("fs");
        let mut hits = 0usize;
        for q in &queries {
            let mut truth: Vec<(usize, f32)> = dataset
                .chunks_exact(dim)
                .enumerate()
                .map(|(i, row)| (i, exact_score(q, row, DistanceMetric::L2)))
                .collect();
            truth.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let truth_set: HashSet<usize> = truth.into_iter().take(k).map(|(i, _)| i).collect();

            let cands = fs
                .search_top_k(q, rescore_k, DistanceMetric::L2)
                .expect("fs search");
            let mut rescored: Vec<(usize, f32)> = cands
                .into_iter()
                .map(|(i, _)| {
                    (
                        i,
                        exact_score(q, &dataset[i * dim..(i + 1) * dim], DistanceMetric::L2),
                    )
                })
                .collect();
            rescored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            hits += rescored
                .iter()
                .take(k)
                .filter(|(i, _)| truth_set.contains(i))
                .count();
        }
        let recall = hits as f32 / (n_queries * k) as f32;
        let min_recall = if cfg!(miri) { 0.5 } else { 0.95 };
        assert!(
            recall >= min_recall,
            "FastScan bits={bits:?} recall@{k}={recall:.4} < {min_recall}"
        );
    }

    let ivf = IvfFastScanIndex::build_from_flat(&dataset, dim, nlist, RaBitQBits::Four, 256, 44)
        .expect("ivf");
    assert!(ivf.num_clusters() > 0 && ivf.num_clusters() <= nlist);
    let mut hits = 0usize;
    for q in &queries {
        let mut truth: Vec<(usize, f32)> = dataset
            .chunks_exact(dim)
            .enumerate()
            .map(|(i, row)| (i, exact_score(q, row, DistanceMetric::L2)))
            .collect();
        truth.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let truth_set: HashSet<usize> = truth.into_iter().take(k).map(|(i, _)| i).collect();

        let cands = ivf
            .search(q, rescore_k, nprobe, DistanceMetric::L2)
            .expect("ivf search");
        let mut rescored: Vec<(usize, f32)> = cands
            .into_iter()
            .map(|(doc_id, _)| {
                let i = doc_id as usize;
                (
                    i,
                    exact_score(q, &dataset[i * dim..(i + 1) * dim], DistanceMetric::L2),
                )
            })
            .collect();
        rescored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        hits += rescored
            .iter()
            .take(k)
            .filter(|(i, _)| truth_set.contains(i))
            .count();
    }
    let ivf_recall = hits as f32 / (n_queries * k) as f32;
    let min_ivf = if cfg!(miri) { 0.5 } else { 0.90 };
    assert!(
        ivf_recall >= min_ivf,
        "IVF FastScan recall@{k}={ivf_recall:.4} < {min_ivf}"
    );
}
