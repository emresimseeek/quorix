//! Integration tests for 1-bit 4-bitplane SIMD kernels and dispatch gating.

use std::collections::HashSet;

use quorix_common::SimdCaps;
use quorix_vector::simd_bitplane::{
    dot_4bitplane_with_popcount_harley_seal_portable, popcount_bytes_harley_seal_portable,
};
use quorix_vector::{
    BitplaneBackend, DistanceMetric, QuantizedBitplane4, RaBitQBits, RaBitQFactors, RaBitQStore,
    VectorError, dot_4bitplane, dot_4bitplane_with_popcount, popcount_and, popcount_bytes,
};

struct Xorshift64(u64);

impl Xorshift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }

    fn next_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }

    fn next_vec(&mut self, dim: usize, offset: f32) -> Vec<f32> {
        let mut v: Vec<f32> = (0..dim).map(|_| self.next_f32() + offset).collect();
        let norm: f32 = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in &mut v {
                *x /= norm;
            }
        }
        v
    }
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

fn exact_top_k(
    dataset: &[f32],
    dim: usize,
    query: &[f32],
    k: usize,
    metric: DistanceMetric,
) -> Vec<usize> {
    let mut scored: Vec<(usize, f32)> = dataset
        .chunks_exact(dim)
        .enumerate()
        .map(|(i, row)| (i, exact_score(query, row, metric)))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(k);
    scored.into_iter().map(|(i, _)| i).collect()
}

fn rescored_recall(
    store: &RaBitQStore,
    dataset: &[f32],
    dim: usize,
    queries: &[Vec<f32>],
    k: usize,
    rescore_k: usize,
    metric: DistanceMetric,
) -> f32 {
    let mut hits = 0usize;
    let total = queries.len() * k;
    for q in queries {
        let truth: HashSet<usize> = exact_top_k(dataset, dim, q, k, metric)
            .into_iter()
            .collect();
        let candidates = store
            .search_top_k_bitplane4(q, rescore_k, metric)
            .expect("bitplane search");
        let mut rescored: Vec<(usize, f32)> = candidates
            .into_iter()
            .map(|(idx, _)| {
                let row = &dataset[idx * dim..(idx + 1) * dim];
                (idx, exact_score(q, row, metric))
            })
            .collect();
        rescored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        rescored.truncate(k);
        hits += rescored
            .iter()
            .filter(|(idx, _)| truth.contains(idx))
            .count();
    }
    hits as f32 / total as f32
}

#[test]
fn popcount_and_4bitplane_are_bit_identical_across_dims_64_to_8192() {
    let dims: &[usize] = if cfg!(miri) {
        &[64, 65, 127, 128, 256, 768]
    } else {
        &[
            64, 65, 72, 96, 127, 128, 192, 255, 256, 384, 511, 512, 768, 1024, 1536, 2048, 3072,
            4096, 4103, 8192,
        ]
    };

    let all_backends = [
        BitplaneBackend::Avx512Vpopcntdq,
        BitplaneBackend::Avx2HarleySeal,
        BitplaneBackend::NeonVcnt,
        BitplaneBackend::Scalar,
    ];

    let mut rng = Xorshift64(0x5eed_5412_cafe_babe);
    for &dim in dims {
        let len = dim.div_ceil(8);
        let code: Vec<u8> = (0..len).map(|_| rng.next_u8()).collect();
        let p0: Vec<u8> = (0..len).map(|_| rng.next_u8()).collect();
        let p1: Vec<u8> = (0..len).map(|_| rng.next_u8()).collect();
        let p2: Vec<u8> = (0..len).map(|_| rng.next_u8()).collect();
        let p3: Vec<u8> = (0..len).map(|_| rng.next_u8()).collect();
        let planes = [p0.as_slice(), p1.as_slice(), p2.as_slice(), p3.as_slice()];

        let ref_pop = code.iter().map(|b| b.count_ones()).sum::<u32>();
        let ref_and = code
            .iter()
            .zip(p0.iter())
            .map(|(a, b)| (a & b).count_ones())
            .sum::<u32>();
        let ref_dot = planes
            .iter()
            .enumerate()
            .map(|(shift, plane)| {
                let p: u32 = code
                    .iter()
                    .zip(plane.iter())
                    .map(|(a, b)| (a & b).count_ones())
                    .sum();
                p << shift
            })
            .sum::<u32>();

        assert_eq!(
            popcount_bytes_harley_seal_portable(&code),
            ref_pop,
            "dim={dim}"
        );
        let hs = dot_4bitplane_with_popcount_harley_seal_portable(&code, planes);
        assert_eq!(hs.code_popcount, ref_pop, "dim={dim}");
        assert_eq!(hs.weighted_dot, ref_dot, "dim={dim}");

        for backend in all_backends {
            assert_eq!(
                popcount_bytes(&code, backend),
                ref_pop,
                "dim={dim} backend={backend}"
            );
            assert_eq!(
                popcount_and(&code, &p0, backend),
                ref_and,
                "dim={dim} backend={backend}"
            );
            assert_eq!(
                dot_4bitplane(&code, planes, backend),
                ref_dot,
                "dim={dim} backend={backend}"
            );
            let accum = dot_4bitplane_with_popcount(&code, planes, backend);
            assert_eq!(accum.code_popcount, ref_pop, "dim={dim} backend={backend}");
            assert_eq!(accum.weighted_dot, ref_dot, "dim={dim} backend={backend}");
        }
    }
}

#[test]
fn feature_mask_never_selects_vpopcntdq_from_avx512f_alone() {
    let skylake_x = SimdCaps {
        avx512f: true,
        avx512vpopcntdq: false,
        avx512vnni: false,
        avx2: true,
        neon: false,
        dotprod: false,
    };
    assert_eq!(
        BitplaneBackend::resolve(skylake_x),
        BitplaneBackend::Avx2HarleySeal
    );
    assert!(BitplaneBackend::effective_for_caps(skylake_x).is_executable_on_host());
    assert_ne!(
        BitplaneBackend::effective_for_caps(skylake_x),
        BitplaneBackend::Avx512Vpopcntdq
    );

    let avx512f_only = SimdCaps {
        avx512f: true,
        avx512vpopcntdq: false,
        avx512vnni: false,
        avx2: false,
        neon: false,
        dotprod: false,
    };
    assert_eq!(
        BitplaneBackend::resolve(avx512f_only),
        BitplaneBackend::Scalar
    );
    assert_eq!(
        BitplaneBackend::effective_for_caps(avx512f_only),
        BitplaneBackend::Scalar
    );

    let vpop_without_f = SimdCaps {
        avx512f: false,
        avx512vpopcntdq: true,
        avx512vnni: false,
        avx2: true,
        neon: false,
        dotprod: false,
    };
    assert_eq!(
        BitplaneBackend::resolve(vpop_without_f),
        BitplaneBackend::Avx2HarleySeal
    );

    let icelake = SimdCaps {
        avx512f: true,
        avx512vpopcntdq: true,
        avx512vnni: true,
        avx2: true,
        neon: false,
        dotprod: false,
    };
    assert_eq!(
        BitplaneBackend::resolve(icelake),
        BitplaneBackend::Avx512Vpopcntdq
    );
    assert!(BitplaneBackend::effective_for_caps(icelake).is_executable_on_host());

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    assert_eq!(BitplaneBackend::detect(), BitplaneBackend::NeonVcnt);

    #[cfg(miri)]
    assert_eq!(BitplaneBackend::detect(), BitplaneBackend::Scalar);

    // Every backend variant executes safely (with fallback on non-host variants).
    let code = vec![0xa5u8; 96];
    let plane = vec![0x3cu8; 96];
    let planes = [plane.as_slice(); 4];
    for backend in [
        BitplaneBackend::Avx512Vpopcntdq,
        BitplaneBackend::Avx2HarleySeal,
        BitplaneBackend::NeonVcnt,
        BitplaneBackend::Scalar,
    ] {
        assert_eq!(
            popcount_bytes(&code, backend),
            popcount_bytes(&code, BitplaneBackend::Scalar)
        );
        assert_eq!(
            dot_4bitplane(&code, planes, backend),
            dot_4bitplane(&code, planes, BitplaneBackend::Scalar)
        );
    }
}

#[test]
fn rabitq_bitplane4_zero_copy_layout_validation_and_backend_bit_parity() {
    let dim = if cfg!(miri) { 64 } else { 768 };
    let count = if cfg!(miri) { 12 } else { 64 };
    let mut rng = Xorshift64(0x1234_5678_9abc_def0);
    let mut dataset = Vec::with_capacity(count * dim);
    for _ in 0..count {
        dataset.extend_from_slice(&rng.next_vec(dim, 0.25));
    }

    let store_1bit =
        RaBitQStore::build_from_flat(&dataset, dim, RaBitQBits::One, 256, 42).expect("1-bit");
    assert_eq!(store_1bit.codes().len(), count * dim.div_ceil(8));
    assert_eq!(store_1bit.factors().len(), count);
    assert_eq!(std::mem::size_of::<RaBitQFactors>(), 8);

    // Reject 2-bit and 4-bit stores cleanly.
    let store_2bit =
        RaBitQStore::build_from_flat(&dataset, dim, RaBitQBits::Two, 256, 42).expect("2-bit");
    let store_4bit =
        RaBitQStore::build_from_flat(&dataset, dim, RaBitQBits::Four, 256, 42).expect("4-bit");
    let query = rng.next_vec(dim, 0.25);
    assert_eq!(
        store_2bit.prepare_query_bitplane4(&query).unwrap_err(),
        VectorError::UnsupportedBitplaneBits {
            expected: 1,
            actual: 2,
        }
    );
    assert_eq!(
        store_4bit.prepare_query_bitplane4(&query).unwrap_err(),
        VectorError::UnsupportedBitplaneBits {
            expected: 1,
            actual: 4,
        }
    );

    // Bit-identical f32 outputs between detected host SIMD backend and scalar reference.
    let p_detect = store_1bit
        .prepare_query_bitplane4_with_backend(&query, BitplaneBackend::detect())
        .expect("detect");
    let p_scalar = store_1bit
        .prepare_query_bitplane4_with_backend(&query, BitplaneBackend::Scalar)
        .expect("scalar");
    for i in 0..count {
        assert_eq!(
            store_1bit
                .estimate_centered_inner_product_bitplane4(&p_detect, i)
                .to_bits(),
            store_1bit
                .estimate_centered_inner_product_bitplane4(&p_scalar, i)
                .to_bits()
        );
        assert_eq!(
            store_1bit
                .estimate_inner_product_bitplane4(&p_detect, i)
                .to_bits(),
            store_1bit
                .estimate_inner_product_bitplane4(&p_scalar, i)
                .to_bits()
        );
        assert_eq!(
            store_1bit
                .estimate_l2_squared_bitplane4(&p_detect, i)
                .to_bits(),
            store_1bit
                .estimate_l2_squared_bitplane4(&p_scalar, i)
                .to_bits()
        );
        assert_eq!(
            store_1bit
                .estimate_cosine_similarity_bitplane4(&p_detect, i)
                .to_bits(),
            store_1bit
                .estimate_cosine_similarity_bitplane4(&p_scalar, i)
                .to_bits()
        );
    }
}

#[test]
fn edge_cases_zero_constant_and_dirty_padding_bits() {
    for &dim in &[65usize, 127, 773] {
        let mut rng = Xorshift64(dim as u64 ^ 0xdead_beef);
        let values: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let qp = QuantizedBitplane4::from_rotated(&values).expect("qp");
        let len = dim.div_ceil(8);
        let rem = dim % 8;
        let valid_mask = (1u8 << rem) - 1;

        let mut clean: Vec<u8> = (0..len).map(|_| rng.next_u8()).collect();
        let mut dirty = clean.clone();
        clean[len - 1] &= valid_mask;
        dirty[len - 1] |= !valid_mask;

        assert_eq!(
            qp.dot_with_code(&clean, BitplaneBackend::detect()),
            qp.dot_with_code(&dirty, BitplaneBackend::detect())
        );
        assert_eq!(
            qp.dot_with_code(&clean, BitplaneBackend::Scalar),
            qp.dot_with_code(&dirty, BitplaneBackend::Scalar)
        );
    }

    let dim = 64;
    let mut dataset = vec![0.0f32; dim];
    dataset.extend(vec![1.0f32; dim]);
    dataset.extend((0..dim).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }));
    let store = RaBitQStore::build_from_flat(&dataset, dim, RaBitQBits::One, 64, 7).expect("store");

    for query in [vec![0.0f32; dim], vec![2.5f32; dim]] {
        let prepared = store.prepare_query_bitplane4(&query).expect("prepare");
        for i in 0..store.len() {
            assert!(store.estimate_l2_bitplane4(&prepared, i).is_finite());
            assert!(
                store
                    .estimate_inner_product_bitplane4(&prepared, i)
                    .is_finite()
            );
            let cos = store.estimate_cosine_similarity_bitplane4(&prepared, i);
            assert!(cos.is_finite() && (-1.0..=1.0).contains(&cos));
        }
    }
}

fn generate_clustered_dataset(
    dim: usize,
    n_vectors: usize,
    n_queries: usize,
    seed: u64,
) -> (Vec<f32>, Vec<Vec<f32>>) {
    let mut rng = Xorshift64(seed);
    let cluster_count = if cfg!(miri) { 8 } else { 32 };
    let global_bias = rng.next_vec(dim, 0.0);
    let centers: Vec<Vec<f32>> = (0..cluster_count).map(|_| rng.next_vec(dim, 0.0)).collect();
    let noise_scale = 0.7f32 / ((dim as f32) / 3.0).sqrt();
    let total = n_vectors + n_queries;
    let mut dataset = Vec::with_capacity(n_vectors * dim);
    let mut queries = Vec::with_capacity(n_queries);

    for row in 0..total {
        let center = &centers[row % cluster_count];
        let mut v: Vec<f32> = (0..dim)
            .map(|c| center[c] + rng.next_f32() * noise_scale + 0.35 * global_bias[c])
            .collect();
        let norm: f32 = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in &mut v {
                *x /= norm;
            }
        }
        if row < n_vectors {
            dataset.extend_from_slice(&v);
        } else {
            queries.push(v);
        }
    }
    (dataset, queries)
}

#[test]
fn recall_at_10_after_3k_rescoring_768d_and_1536d() {
    let configs: &[(usize, usize, usize, usize)] = if cfg!(miri) {
        &[(64, 40, 2, 5)]
    } else {
        &[(768, 400, 12, 10), (1536, 300, 10, 10)]
    };

    for &(dim, count, num_queries, k) in configs {
        let (dataset, queries) = generate_clustered_dataset(
            dim,
            count,
            num_queries,
            (dim as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
        );

        let store =
            RaBitQStore::build_from_flat(&dataset, dim, RaBitQBits::One, 256, 101).expect("store");
        let rescore_k = (3 * k).min(count);

        for metric in [
            DistanceMetric::L2,
            DistanceMetric::InnerProduct,
            DistanceMetric::Cosine,
        ] {
            let recall = rescored_recall(&store, &dataset, dim, &queries, k, rescore_k, metric);
            assert!(
                recall >= 0.95,
                "dim={dim} metric={metric:?} recall@{k} after {rescore_k} rescoring = {recall:.4} < 0.95"
            );
        }
    }
}
