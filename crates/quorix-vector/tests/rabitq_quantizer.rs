//! Integration tests for the centroid-centered Block-FHT RaBitQ/OSQ quantizer and SoA factors.

#![deny(unsafe_code)]

use quorix_vector::{
    CentroidRotator, DistanceMetric, Fp16Store, RaBitQBits, RaBitQFactors, RaBitQStore, Sq8Store,
    f16_bits_to_f32, f16_is_nan, f32_to_f16_bits,
};

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform float in `[-1, 1)`.
    fn next_signed(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        let unit = bits as f32 / ((1u32 << 24) as f32);
        unit * 2.0 - 1.0
    }
}

fn normalize_in_place(values: &mut [f32]) {
    let mut norm_sq = 0.0f32;
    for &value in values.iter() {
        norm_sq += value * value;
    }
    let inv = 1.0f32 / norm_sq.sqrt().max(1.0e-20);
    for value in values.iter_mut() {
        *value *= inv;
    }
}

fn random_unit(rng: &mut SplitMix64, dim: usize) -> Vec<f32> {
    let mut vector: Vec<f32> = (0..dim).map(|_| rng.next_signed()).collect();
    normalize_in_place(&mut vector);
    vector
}

/// Generates normalized, clustered, anisotropic-ish "Cohere-like" embeddings.
fn generate_dataset(
    dim: usize,
    n_vectors: usize,
    n_queries: usize,
    seed: u64,
) -> (Vec<f32>, Vec<f32>) {
    let mut rng = SplitMix64::new(seed);
    let cluster_count = 64usize;
    let global_bias = random_unit(&mut rng, dim);
    let centers: Vec<Vec<f32>> = (0..cluster_count)
        .map(|_| random_unit(&mut rng, dim))
        .collect();
    let total = n_vectors + n_queries;
    let mut vectors = Vec::with_capacity(total * dim);
    let mut queries = Vec::with_capacity(n_queries * dim);
    let noise_scale = 0.7f32 / ((dim as f32) / 3.0).sqrt();

    for row in 0..total {
        let center = &centers[row % cluster_count];
        let mut value = Vec::with_capacity(dim);
        for coord in 0..dim {
            let noise = rng.next_signed() * noise_scale;
            value.push(center[coord] + noise + 0.35 * global_bias[coord]);
        }
        normalize_in_place(&mut value);
        if row < n_vectors {
            vectors.extend_from_slice(&value);
        } else {
            queries.extend_from_slice(&value);
        }
    }
    (vectors, queries)
}

fn exact_l2_squared(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right.iter())
        .map(|(&a, &b)| {
            let diff = a - b;
            diff * diff
        })
        .sum()
}

fn exact_score(
    flat: &[f32],
    dim: usize,
    index: usize,
    query: &[f32],
    metric: DistanceMetric,
) -> f32 {
    let vector = &flat[index * dim..(index + 1) * dim];
    match metric {
        DistanceMetric::L2 => -exact_l2_squared(vector, query),
        DistanceMetric::InnerProduct => vector.iter().zip(query.iter()).map(|(&a, &b)| a * b).sum(),
        DistanceMetric::Cosine => {
            let mut dot = 0.0f32;
            let mut v_norm = 0.0f32;
            let mut q_norm = 0.0f32;
            for (&a, &b) in vector.iter().zip(query.iter()) {
                dot += a * b;
                v_norm += a * a;
                q_norm += b * b;
            }
            dot / (v_norm * q_norm).sqrt().max(1.0e-20)
        }
    }
}

fn exact_top_k(
    flat: &[f32],
    dim: usize,
    count: usize,
    query: &[f32],
    k: usize,
    metric: DistanceMetric,
) -> Vec<usize> {
    let mut scored: Vec<(usize, f32)> = (0..count)
        .map(|index| (index, exact_score(flat, dim, index, query, metric)))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(k);
    scored.into_iter().map(|(index, _)| index).collect()
}

fn recall_from_ranked(exact: &[usize], got: &[usize]) -> f64 {
    let hits = exact.iter().filter(|index| got.contains(index)).count();
    hits as f64 / exact.len() as f64
}

fn run_rescore_recall(dim: usize, n_vectors: usize, n_queries: usize, rescore: usize) -> f64 {
    let (db, queries) = generate_dataset(dim, n_vectors, n_queries, 0xc0ff_ee00 + dim as u64);
    let store =
        RaBitQStore::build_from_flat(&db, dim, RaBitQBits::One, 256, 0x005e_ed52).expect("store");
    let mut total_recall = 0.0f64;
    for query_index in 0..n_queries {
        let query = &queries[query_index * dim..(query_index + 1) * dim];
        let exact = exact_top_k(&db, dim, n_vectors, query, 10, DistanceMetric::L2);
        let candidates = store
            .search_top_k(query, rescore.min(n_vectors), DistanceMetric::L2)
            .expect("search");
        let mut rescored: Vec<(usize, f32)> = candidates
            .into_iter()
            .map(|(index, _)| {
                let vector = &db[index * dim..(index + 1) * dim];
                (index, exact_l2_squared(vector, query))
            })
            .collect();
        rescored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let got: Vec<usize> = rescored
            .into_iter()
            .take(10)
            .map(|(index, _)| index)
            .collect();
        total_recall += recall_from_ranked(&exact, &got);
    }
    total_recall / n_queries as f64
}

#[test]
fn rabitq_1bit_recall_at_10_after_rescoring_768d() {
    let (dim, n_vectors, n_queries, rescore) = if cfg!(miri) {
        (64, 32, 2, 24)
    } else {
        (768, 20_000, 20, 3_000)
    };
    let recall = run_rescore_recall(dim, n_vectors, n_queries, rescore);
    eprintln!(
        "768D 1-bit RaBitQ recall@10 after {rescore} rescoring (n={n_vectors}, q={n_queries}): {recall:.4}"
    );
    assert!(recall >= 0.95, "768D recall@10 {recall} below 0.95");
}

#[test]
fn rabitq_1bit_recall_at_10_after_rescoring_1536d() {
    let (dim, n_vectors, n_queries, rescore) = if cfg!(miri) {
        (128, 32, 2, 24)
    } else {
        (1536, 20_000, 20, 3_000)
    };
    let recall = run_rescore_recall(dim, n_vectors, n_queries, rescore);
    eprintln!(
        "1536D 1-bit RaBitQ recall@10 after {rescore} rescoring (n={n_vectors}, q={n_queries}): {recall:.4}"
    );
    assert!(recall >= 0.95, "1536D recall@10 {recall} below 0.95");
}

#[test]
fn rabitq_one_bit_memory_overhead_and_fp32_ratio() {
    assert_eq!(std::mem::size_of::<RaBitQFactors>(), 8);
    let n = if cfg!(miri) { 64 } else { 2048 };
    let dims: &[usize] = if cfg!(miri) { &[64, 128] } else { &[768, 1536] };
    for &dim in dims {
        let (db, _) = generate_dataset(dim, n, 0, 0xabc0 + dim as u64);
        let store = RaBitQStore::build_from_flat(&db, dim, RaBitQBits::One, 256, 7).expect("store");
        assert_eq!(store.len(), n);
        assert_eq!(store.bytes_per_vector(), dim / 8);
        assert_eq!(store.codes().len(), n * (dim / 8));
        assert_eq!(store.factors().len(), n);

        let raw_bytes = n * (dim / 8 + 8);
        let actual_bytes = store.memory_footprint_bytes();
        let overhead = actual_bytes as f64 / raw_bytes as f64 - 1.0;
        let fp32_bytes = n * dim * 4;
        let fp32_ratio = actual_bytes as f64 / fp32_bytes as f64;
        eprintln!(
            "{dim}D 1-bit RaBitQ + SoA factors: {actual_bytes} bytes vs raw {raw_bytes} (overhead {:.4}%), ratio vs FP32 {:.4}",
            overhead * 100.0,
            fp32_ratio
        );
        assert!(
            (0.0..0.05).contains(&overhead),
            "overhead {overhead} not < 5%"
        );
        assert!(
            (actual_bytes as f64) < (fp32_bytes as f64) / 3.0,
            "memory ratio {fp32_ratio} not < 1/3"
        );
    }
}

#[test]
fn block_fht_orthogonality_within_1e4() {
    let dims: &[usize] = if cfg!(miri) {
        &[64, 128]
    } else {
        &[384, 768, 1024, 1536, 1000]
    };
    let blocks: &[usize] = if cfg!(miri) { &[64] } else { &[64, 128, 256] };
    for &dim in dims {
        let mut rng = SplitMix64::new(0x1234 + dim as u64);
        let input = random_unit(&mut rng, dim);
        let input_norm: f32 = input.iter().map(|x| x * x).sum::<f32>().sqrt();
        for &block_size in blocks {
            let rotator = CentroidRotator::new(dim, block_size, 99).expect("rotator");
            let rotated = rotator.rotate_centered(&input).expect("rotate");
            let rotated_norm: f32 = rotated.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(
                (input_norm - rotated_norm).abs() < 1.0e-4,
                "orthogonality error dim={dim} block={block_size}: {input_norm} vs {rotated_norm}"
            );
        }
    }
}

#[test]
fn f16_edge_case_round_trips() {
    assert_eq!(f32_to_f16_bits(0.0), 0x0000);
    assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
    assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7c00);
    assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xfc00);
    assert!(f16_is_nan(f32_to_f16_bits(f32::NAN)));
    assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
    assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
    assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
    let min_subnormal = f32::from_bits(0x3380_0000);
    assert_eq!(f16_bits_to_f32(0x0001), min_subnormal);
    assert_eq!(f32_to_f16_bits(min_subnormal), 0x0001);
    assert_eq!(f16_bits_to_f32(0x03ff), 1023.0 * min_subnormal);
    assert_eq!(f32_to_f16_bits(65520.0), 0x7c00);
    assert_eq!(f32_to_f16_bits(-1.0e9), 0xfc00);
    assert_eq!(f32_to_f16_bits(1.0e-20), 0x0000);
    assert_eq!(f32_to_f16_bits(-1.0e-20), 0x8000);
}

#[test]
fn distance_rank_parity_all_quantizers_and_metrics() {
    let dim = if cfg!(miri) { 64 } else { 384 };
    let n_vectors = if cfg!(miri) { 32 } else { 512 };
    let n_queries = if cfg!(miri) { 2 } else { 8 };
    let k = if cfg!(miri) { 5 } else { 10 };
    let (db, queries) = generate_dataset(dim, n_vectors, n_queries, 0x9e37 + dim as u64);

    let rabitq1 = RaBitQStore::build_from_flat(&db, dim, RaBitQBits::One, 128, 1).expect("r1");
    let rabitq2 = RaBitQStore::build_from_flat(&db, dim, RaBitQBits::Two, 128, 1).expect("r2");
    let rabitq4 = RaBitQStore::build_from_flat(&db, dim, RaBitQBits::Four, 128, 1).expect("r4");
    let sq8 = Sq8Store::build_from_flat(&db, dim, 128, 1).expect("sq8");
    let fp16 = Fp16Store::build_from_flat(&db, dim, 128, 1).expect("fp16");

    let quantizers: [(&str, f64); 5] = if cfg!(miri) {
        [
            ("fp16", 0.6),
            ("sq8", 0.6),
            ("4-bit", 0.4),
            ("2-bit", 0.3),
            ("1-bit", 0.2),
        ]
    } else {
        [
            ("fp16", 0.98),
            ("sq8", 0.95),
            ("4-bit", 0.90),
            ("2-bit", 0.85),
            ("1-bit", 0.80),
        ]
    };

    for metric in [
        DistanceMetric::L2,
        DistanceMetric::InnerProduct,
        DistanceMetric::Cosine,
    ] {
        for (name, min_recall) in quantizers {
            let mut total_recall = 0.0f64;
            for query_index in 0..n_queries {
                let query = &queries[query_index * dim..(query_index + 1) * dim];
                let exact = exact_top_k(&db, dim, n_vectors, query, k, metric);
                let estimated: Vec<usize> = match name {
                    "fp16" => fp16
                        .search_top_k(query, k, metric)
                        .expect("search")
                        .into_iter()
                        .map(|(i, _)| i)
                        .collect(),
                    "sq8" => sq8
                        .search_top_k(query, k, metric)
                        .expect("search")
                        .into_iter()
                        .map(|(i, _)| i)
                        .collect(),
                    "4-bit" => rabitq4
                        .search_top_k(query, k, metric)
                        .expect("search")
                        .into_iter()
                        .map(|(i, _)| i)
                        .collect(),
                    "2-bit" => rabitq2
                        .search_top_k(query, k, metric)
                        .expect("search")
                        .into_iter()
                        .map(|(i, _)| i)
                        .collect(),
                    _ => rabitq1
                        .search_top_k(query, k, metric)
                        .expect("search")
                        .into_iter()
                        .map(|(i, _)| i)
                        .collect(),
                };
                total_recall += recall_from_ranked(&exact, &estimated);
            }
            let recall = total_recall / n_queries as f64;
            eprintln!("rank parity {:?} {name}: recall@{k} = {recall:.4}", metric);
            assert!(
                recall >= min_recall,
                "rank parity failed for {:?} {name}: {recall} < {min_recall}",
                metric
            );
        }
    }
}
