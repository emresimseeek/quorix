//! Integration tests for 2/4-bit RaBitQ, SQ8, FP32, FP16 & Hamming SIMD kernels.

#![deny(unsafe_code)]

use std::collections::HashSet;

use quorix_common::SimdCaps;
use quorix_vector::{
    BitplaneBackend, DistanceMetric, ExactSimdBackend, Fp16Store, RaBitQBits, RaBitQStore,
    SimdDotBackend, Sq8Store, TwoStageRaBitQ4Store, VectorError, cosine_similarity_f32_f16_simd,
    cosine_similarity_f32_simd, decompose_4bit_level, dot_2bit_packed_u8, dot_4bit_packed_u8,
    dot_f16_f16_simd, dot_f32_f16_simd, dot_f32_simd, dot_u8_i8, dot_u8_u8, dot_u8_u8_with_sum_a,
    f16_bits_to_f32, f32_to_f16_bits, hamming_distance_bytes, l2_f32_simd, l2_squared_f16_f16_simd,
    l2_squared_f32_f16_simd, l2_squared_f32_simd,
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

    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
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
    seed: u64,
) -> (Vec<f32>, Vec<Vec<f32>>) {
    let mut rng = SplitMix64(seed);
    let clusters = if cfg!(miri) { 8 } else { 32 };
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
fn feature_mask_gates_vnni_and_neon_dotprod_independently() {
    let avx512f_no_vnni_with_avx2 = SimdCaps {
        avx512f: true,
        avx512vpopcntdq: false,
        avx512vnni: false,
        avx2: true,
        neon: false,
        dotprod: false,
    };
    assert_eq!(
        SimdDotBackend::resolve(avx512f_no_vnni_with_avx2),
        SimdDotBackend::Avx2Vpmaddubsw
    );
    assert!(SimdDotBackend::effective_for_caps(avx512f_no_vnni_with_avx2).is_executable_on_host());

    let avx512_vnni = SimdCaps {
        avx512f: true,
        avx512vnni: true,
        avx2: true,
        ..SimdCaps::scalar()
    };
    assert_eq!(
        SimdDotBackend::resolve(avx512_vnni),
        SimdDotBackend::Avx512Vnni
    );

    let neon_no_dotprod = SimdCaps {
        neon: true,
        dotprod: false,
        ..SimdCaps::scalar()
    };
    assert_eq!(
        SimdDotBackend::resolve(neon_no_dotprod),
        SimdDotBackend::NeonBaseline
    );

    let neon_dotprod = SimdCaps {
        neon: true,
        dotprod: true,
        ..SimdCaps::scalar()
    };
    assert_eq!(
        SimdDotBackend::resolve(neon_dotprod),
        SimdDotBackend::NeonUdot
    );

    #[cfg(miri)]
    {
        assert_eq!(SimdDotBackend::detect(), SimdDotBackend::Scalar);
        assert_eq!(ExactSimdBackend::detect(), ExactSimdBackend::Scalar);
    }

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    {
        assert_eq!(ExactSimdBackend::detect(), ExactSimdBackend::Neon);
        assert!(SimdDotBackend::detect().is_executable_on_host());
    }
}

#[test]
fn integer_quant_and_hamming_kernels_are_bit_identical_across_all_dims() {
    let dims: &[usize] = if cfg!(miri) {
        &[1, 7, 15, 16, 31, 32, 63, 64, 65, 129]
    } else {
        &[
            1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 127, 128, 255, 384, 768, 1024, 1536,
            1537, 2048, 3072, 4096,
        ]
    };

    let dot_backends = [
        SimdDotBackend::Avx512Vnni,
        SimdDotBackend::Avx2Vpmaddubsw,
        SimdDotBackend::NeonUdot,
        SimdDotBackend::NeonBaseline,
        SimdDotBackend::Scalar,
    ];
    let hamming_backends = [
        BitplaneBackend::Avx512Vpopcntdq,
        BitplaneBackend::Avx2HarleySeal,
        BitplaneBackend::NeonVcnt,
        BitplaneBackend::Scalar,
    ];

    let mut rng = SplitMix64(0x56a1_2345_6789_abcd);
    for &dim in dims {
        let mut a: Vec<u8> = (0..dim).map(|_| rng.next_u8()).collect();
        let mut b: Vec<u8> = (0..dim).map(|_| rng.next_u8()).collect();
        let mut bs: Vec<i8> = (0..dim).map(|_| rng.next_u8() as i8).collect();
        // Inject saturating extremes (255 * 255 and 255 * -128).
        if dim >= 2 {
            a[0] = 255;
            b[0] = 255;
            bs[0] = -128;
            a[1] = 255;
            b[1] = 0;
            bs[1] = 127;
        }

        let ref_u8 = dot_u8_u8_with_sum_a(&a, &b, SimdDotBackend::Scalar);
        let ref_i8 = dot_u8_i8(&a, &bs, SimdDotBackend::Scalar);

        let packed4: Vec<u8> = (0..dim.div_ceil(2)).map(|_| rng.next_u8()).collect();
        let packed2: Vec<u8> = (0..dim.div_ceil(4)).map(|_| rng.next_u8()).collect();
        let ref_4bit = dot_4bit_packed_u8(&packed4, &b, dim, SimdDotBackend::Scalar);
        let ref_2bit = dot_2bit_packed_u8(&packed2, &b, dim, SimdDotBackend::Scalar);

        for backend in dot_backends {
            assert_eq!(
                dot_u8_u8(&a, &b, backend),
                ref_u8.dot,
                "dot_u8_u8 dim={dim} backend={backend}"
            );
            assert_eq!(
                dot_u8_u8_with_sum_a(&a, &b, backend),
                ref_u8,
                "dot_u8_u8_with_sum_a dim={dim} backend={backend}"
            );
            assert_eq!(
                dot_u8_i8(&a, &bs, backend),
                ref_i8,
                "dot_u8_i8 dim={dim} backend={backend}"
            );
            assert_eq!(
                dot_4bit_packed_u8(&packed4, &b, dim, backend),
                ref_4bit,
                "dot_4bit dim={dim} backend={backend}"
            );
            assert_eq!(
                dot_2bit_packed_u8(&packed2, &b, dim, backend),
                ref_2bit,
                "dot_2bit dim={dim} backend={backend}"
            );
        }

        let ref_hamming = hamming_distance_bytes(&a, &b, BitplaneBackend::Scalar);
        for backend in hamming_backends {
            assert_eq!(
                hamming_distance_bytes(&a, &b, backend),
                ref_hamming,
                "hamming dim={dim} backend={backend}"
            );
        }
    }
}

#[test]
fn fp32_and_fp16_exact_simd_match_scalar_within_1e5() {
    let dims: &[usize] = if cfg!(miri) {
        &[1, 7, 16, 33, 65]
    } else {
        &[
            1, 7, 8, 15, 16, 17, 31, 63, 64, 65, 127, 384, 768, 1536, 1537, 3072,
        ]
    };

    let backends = [
        ExactSimdBackend::Avx512F,
        ExactSimdBackend::Avx2Fma,
        ExactSimdBackend::Neon,
        ExactSimdBackend::Scalar,
    ];

    let mut rng = SplitMix64(0xf32f_1600_1234_5678);
    for &dim in dims {
        let a = rng.next_unit_vec(dim);
        let b = rng.next_unit_vec(dim);
        let ah: Vec<u16> = a.iter().map(|&v| f32_to_f16_bits(v)).collect();
        let bh: Vec<u16> = b.iter().map(|&v| f32_to_f16_bits(v)).collect();

        let ref_dot = dot_f32_simd(&a, &b, ExactSimdBackend::Scalar);
        let ref_l2sq = l2_squared_f32_simd(&a, &b, ExactSimdBackend::Scalar);
        let ref_l2 = l2_f32_simd(&a, &b, ExactSimdBackend::Scalar);
        let ref_cos = cosine_similarity_f32_simd(&a, &b, ExactSimdBackend::Scalar);

        let ref_dot_h = dot_f32_f16_simd(&a, &bh, ExactSimdBackend::Scalar);
        let ref_l2sq_h = l2_squared_f32_f16_simd(&a, &bh, ExactSimdBackend::Scalar);
        let ref_cos_h = cosine_similarity_f32_f16_simd(&a, &bh, ExactSimdBackend::Scalar);

        let ref_dot_hh = dot_f16_f16_simd(&ah, &bh, ExactSimdBackend::Scalar);
        let ref_l2sq_hh = l2_squared_f16_f16_simd(&ah, &bh, ExactSimdBackend::Scalar);

        for backend in backends {
            assert!(
                (dot_f32_simd(&a, &b, backend) - ref_dot).abs() < 1.0e-5,
                "dim={dim}"
            );
            assert!(
                (l2_squared_f32_simd(&a, &b, backend) - ref_l2sq).abs() < 1.0e-5,
                "dim={dim}"
            );
            assert!(
                (l2_f32_simd(&a, &b, backend) - ref_l2).abs() < 1.0e-5,
                "dim={dim}"
            );
            assert!(
                (cosine_similarity_f32_simd(&a, &b, backend) - ref_cos).abs() < 1.0e-5,
                "dim={dim}"
            );
            assert!(
                (dot_f32_f16_simd(&a, &bh, backend) - ref_dot_h).abs() < 1.0e-5,
                "dim={dim}"
            );
            assert!(
                (l2_squared_f32_f16_simd(&a, &bh, backend) - ref_l2sq_h).abs() < 1.0e-5,
                "dim={dim}"
            );
            assert!(
                (cosine_similarity_f32_f16_simd(&a, &bh, backend) - ref_cos_h).abs() < 1.0e-5,
                "dim={dim}"
            );
            assert!(
                (dot_f16_f16_simd(&ah, &bh, backend) - ref_dot_hh).abs() < 1.0e-5,
                "dim={dim}"
            );
            assert!(
                (l2_squared_f16_f16_simd(&ah, &bh, backend) - ref_l2sq_hh).abs() < 1.0e-5,
                "dim={dim}"
            );
        }

        // Verify hardware FP16 conversion matches pure safe Rust decoder on random finite values.
        let sample_bits: Vec<u16> = (0..16)
            .map(|_| f32_to_f16_bits(rng.next_signed_f32()))
            .collect();
        let unit_ones = vec![1.0f32; 16];
        let manual_sum: f32 = sample_bits.iter().map(|&h| f16_bits_to_f32(h)).sum();
        assert!(
            (dot_f32_f16_simd(&unit_ones, &sample_bits, ExactSimdBackend::detect()) - manual_sum)
                .abs()
                < 1.0e-5
        );
    }
}

#[test]
fn decompose_4bit_level_is_algebraically_exact() {
    for idx in 0u8..16 {
        let (msb, rem3) = decompose_4bit_level(idx);
        let expected = 2 * i32::from(idx) - 15;
        let reconstructed = 8 * (2 * i32::from(msb) - 1) + (2 * i32::from(rem3) - 7);
        assert_eq!(reconstructed, expected, "idx={idx}");
    }
}

#[test]
fn stores_simd_parity_and_two_stage_recall() {
    let dim = if cfg!(miri) { 64 } else { 768 };
    let count = if cfg!(miri) { 24 } else { 256 };
    let n_queries = if cfg!(miri) { 2 } else { 8 };
    let k = if cfg!(miri) { 4 } else { 10 };
    let (dataset, queries) = generate_clustered_dataset(dim, count, n_queries, 0x56c0_ffee);

    // 1-bit store rejects prepare_query_simd.
    let r1 = RaBitQStore::build_from_flat(&dataset, dim, RaBitQBits::One, 256, 17).expect("r1");
    assert_eq!(
        r1.prepare_query_simd(&queries[0]).unwrap_err(),
        VectorError::UnsupportedSimdDotBits { actual: 1 }
    );

    // 2-bit and 4-bit RaBitQ + SQ8 SIMD match scalar bit-for-bit.
    for bits in [RaBitQBits::Two, RaBitQBits::Four] {
        let store = RaBitQStore::build_from_flat(&dataset, dim, bits, 256, 17).expect("rabitq");
        let pq_s = store
            .prepare_query_simd_with_backend(&queries[0], SimdDotBackend::Scalar)
            .expect("scalar");
        let pq_d = store
            .prepare_query_simd_with_backend(&queries[0], SimdDotBackend::detect())
            .expect("detect");
        for i in 0..count {
            assert_eq!(
                store.estimate_l2_squared_simd(&pq_d, i).to_bits(),
                store.estimate_l2_squared_simd(&pq_s, i).to_bits()
            );
            assert_eq!(
                store.estimate_inner_product_simd(&pq_d, i).to_bits(),
                store.estimate_inner_product_simd(&pq_s, i).to_bits()
            );
            assert_eq!(
                store.estimate_cosine_similarity_simd(&pq_d, i).to_bits(),
                store.estimate_cosine_similarity_simd(&pq_s, i).to_bits()
            );
        }
    }

    let sq8 = Sq8Store::build_from_flat(&dataset, dim, 256, 17).expect("sq8");
    let sq_s = sq8
        .prepare_query_simd_with_backend(&queries[0], SimdDotBackend::Scalar)
        .expect("sq scalar");
    let sq_d = sq8
        .prepare_query_simd_with_backend(&queries[0], SimdDotBackend::detect())
        .expect("sq detect");
    for i in 0..count {
        assert_eq!(
            sq8.estimate_l2_squared_simd(&sq_d, i).to_bits(),
            sq8.estimate_l2_squared_simd(&sq_s, i).to_bits()
        );
        assert_eq!(
            sq8.estimate_inner_product_simd(&sq_d, i).to_bits(),
            sq8.estimate_inner_product_simd(&sq_s, i).to_bits()
        );
        assert_eq!(
            sq8.estimate_cosine_similarity_simd(&sq_d, i).to_bits(),
            sq8.estimate_cosine_similarity_simd(&sq_s, i).to_bits()
        );
    }

    // FP16 SIMD matches scalar within 1e-5.
    let fp16 = Fp16Store::build_from_flat(&dataset, dim, 256, 17).expect("fp16");
    let fp_q = fp16.prepare_query(&queries[0]).expect("fp16 q");
    for i in 0..count {
        assert!(
            (fp16.estimate_l2_squared_simd(&fp_q, i, ExactSimdBackend::detect())
                - fp16.estimate_l2_squared_simd(&fp_q, i, ExactSimdBackend::Scalar))
            .abs()
                < 1.0e-5
        );
        assert!(
            (fp16.estimate_cosine_similarity_simd(&fp_q, i, ExactSimdBackend::detect())
                - fp16.estimate_cosine_similarity_simd(&fp_q, i, ExactSimdBackend::Scalar))
            .abs()
                < 1.0e-5
        );
    }

    // Two-stage 1-bit pre-screen + 4-bit refinement recall@k.
    let two_stage = TwoStageRaBitQ4Store::build_from_flat(&dataset, dim, 256, 17).expect("2stage");
    let mut hits = 0usize;
    for q in &queries {
        let mut truth: Vec<(usize, f32)> = dataset
            .chunks_exact(dim)
            .enumerate()
            .map(|(i, row)| (i, exact_score(q, row, DistanceMetric::L2)))
            .collect();
        truth.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let truth_set: HashSet<usize> = truth.into_iter().take(k).map(|(i, _)| i).collect();
        let got = two_stage
            .search_two_stage(q, k, (4 * k).min(count), DistanceMetric::L2)
            .expect("2stage search");
        hits += got.iter().filter(|(i, _)| truth_set.contains(i)).count();
    }
    let recall = hits as f32 / (n_queries * k) as f32;
    let min_recall = if cfg!(miri) { 0.5 } else { 0.90 };
    assert!(
        recall >= min_recall,
        "two-stage recall@{k} = {recall:.4} < {min_recall}"
    );
}
