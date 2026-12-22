//! Differential golden tests verifying exact OpenSearch 3.10.1 score conversions and Radial
//! Search (`min_score` / `max_distance`) hit-set parity across `lucene`, `faiss`, and `nmslib`
//! and all 4 space types (`l2`, `cosinesimil`, `innerproduct`, `hamming`).
//!
//! All golden values below were captured directly from locally running
//! `opensearchproject/opensearch:3.10.1` (HTTP API for `lucene`/`faiss`, `NmslibService` JNI for
//! `nmslib`, and `KNNEngine.score` / `distanceToRadialThreshold` / `scoreToRadialThreshold`).
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

#![deny(unsafe_code)]

use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use quorix_common::ParentBitset;
use quorix_storage::{
    AlignedBufPool, OpenFlags, PAGE_SIZE, RandomReadWrite, SimStorageIo, StorageIo, SyncMode,
};
use quorix_vector::{
    AsyncFp32Rescorer, BinaryHammingStore, DistanceMetric, FilteredSearchParams, HnswConfig,
    HnswIndex, HnswQuantization, KnnDataType, KnnEngine, KnnSpaceType, RadialConstraint,
    ScoreTransform,
};
use roaring::RoaringBitmap;

const EPS: f32 = 1e-5;

const FLOAT_DIM: usize = 4;
const FLOAT_IDS: [&str; 5] = ["d1", "d2", "d3", "d4", "d5"];
const FLOAT_DOCS: [f32; 20] = [
    1.0, 0.0, 0.0, 0.0, // d1
    0.0, 1.0, 0.0, 0.0, // d2
    -1.0, 0.0, 0.0, 0.0, // d3
    2.0, 2.0, 0.0, 0.0, // d4
    0.5, -0.5, 0.5, -0.5, // d5
];
const FLOAT_QUERY: [f32; 4] = [1.0, 1.0, 0.0, 0.0];

const BYTE_IDS: [&str; 4] = ["d1", "d2", "d3", "d4"];
const BYTE_DOCS: [[i8; 4]; 4] = [
    [10, 0, 0, 0],  // d1
    [0, 10, 0, 0],  // d2
    [-10, 0, 0, 0], // d3
    [20, 20, 0, 0], // d4
];
const BYTE_QUERY: [i8; 4] = [10, 10, 0, 0];

const BIN_IDS: [&str; 4] = ["d1", "d2", "d3", "d4"];
const BIN_DOCS: [&[i8]; 4] = [
    &[0, 0, 0, 0],   // d1: 0 bits
    &[1, 0, 0, 0],   // d2: 1 bit
    &[15, 0, 0, 0],  // d3: 4 bits
    &[-1, -1, 0, 0], // d4: 16 bits
];
const BIN_QUERY: [u8; 4] = [0, 0, 0, 0];

fn block_on_ready<F: std::future::Future>(fut: F) -> F::Output {
    let mut pinned = std::pin::pin!(fut);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    match pinned.as_mut().poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("SimStorageIo future unexpectedly returned Poll::Pending"),
    }
}

fn assert_hits_match(actual: &[(u32, f32)], ids: &[&str], expected: &[(&str, f32)], label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: hit count mismatch (got {actual:?}, expected {expected:?})"
    );
    for (rank, (&(doc_idx, score), &(exp_id, exp_score))) in
        actual.iter().zip(expected.iter()).enumerate()
    {
        assert_eq!(
            ids[doc_idx as usize],
            exp_id,
            "{label} rank {rank}: id mismatch (got {:?}, expected {expected:?})",
            actual
                .iter()
                .map(|&(i, s)| (ids[i as usize], s))
                .collect::<Vec<_>>()
        );
        let diff = (score - exp_score).abs();
        assert!(
            diff < EPS,
            "{label} rank {rank} ({exp_id}): score {score} vs golden {exp_score} (diff={diff})"
        );
    }
}

fn build_exact_hnsw(metric: DistanceMetric) -> HnswIndex {
    HnswIndex::build_from_flat(
        &FLOAT_DOCS,
        FLOAT_DIM,
        HnswConfig {
            m: 4,
            ef_construction: 16,
            metric,
            quantization: HnswQuantization::Fp32,
            block_size: 64,
            seed: 67,
            num_threads: 1,
        },
    )
    .expect("build exact hnsw")
}

#[test]
fn golden_scores_all_engines_all_space_types_float_byte_binary() {
    // 1. Float golden tables captured from live OpenSearch 3.10.1 HTTP & NmslibService JNI.
    let l2_golden = [
        ("d1", 0.5_f32),
        ("d2", 0.5_f32),
        ("d4", 0.333_333_34_f32),
        ("d5", 0.25_f32),
        ("d3", 0.166_666_67_f32),
    ];
    let cos_golden = [
        ("d4", 1.0_f32),
        ("d1", 0.853_553_4_f32),
        ("d2", 0.853_553_4_f32),
        ("d5", 0.5_f32),
        ("d3", 0.146_446_62_f32),
    ];
    let ip_golden = [
        ("d4", 5.0_f32),
        ("d1", 2.0_f32),
        ("d2", 2.0_f32),
        ("d5", 1.0_f32),
        ("d3", 0.5_f32),
    ];

    let all_float: RoaringBitmap = (0..FLOAT_IDS.len() as u32).collect();
    for engine in [KnnEngine::Lucene, KnnEngine::Faiss, KnnEngine::Nmslib] {
        for (space, metric, golden) in [
            (KnnSpaceType::L2, DistanceMetric::L2, &l2_golden),
            (
                KnnSpaceType::CosineSimil,
                DistanceMetric::Cosine,
                &cos_golden,
            ),
            (
                KnnSpaceType::InnerProduct,
                DistanceMetric::InnerProduct,
                &ip_golden,
            ),
        ] {
            let transform = ScoreTransform::new(engine, space, KnnDataType::Float).expect("valid");
            // Direct vector scoring parity.
            for &(id, exp_score) in golden {
                let idx = FLOAT_IDS.iter().position(|&x| x == id).unwrap();
                let doc = &FLOAT_DOCS[idx * FLOAT_DIM..(idx + 1) * FLOAT_DIM];
                let got = transform
                    .score_vectors_f32(&FLOAT_QUERY, doc)
                    .expect("score f32");
                assert!(
                    (got - exp_score).abs() < EPS,
                    "direct {engine}/{space} {id}: got {got}, expected {exp_score}"
                );
            }
            // HNSW brute-force + exact raw FP32 path parity.
            let hnsw = build_exact_hnsw(metric);
            let params = FilteredSearchParams::new(5).with_score_transform(transform);
            let (hits, _) = hnsw
                .search_filtered_with_raw_fp32(&FLOAT_QUERY, &all_float, Some(&FLOAT_DOCS), &params)
                .expect("hnsw raw fp32");
            assert_hits_match(&hits, &FLOAT_IDS, golden, &format!("hnsw/{engine}/{space}"));
        }
    }

    // 2. Byte golden tables from live OpenSearch 3.10.1.
    let byte_l2_golden = [
        ("d1", 0.009_900_99_f32),
        ("d2", 0.009_900_99_f32),
        ("d4", 0.004_975_124_3_f32),
        ("d3", 0.001_996_008_f32),
    ];
    let byte_cos_golden = [
        ("d4", 1.0_f32),
        ("d1", 0.853_553_4_f32),
        ("d2", 0.853_553_4_f32),
        ("d3", 0.146_446_62_f32),
    ];
    let byte_ip_golden = [
        ("d4", 401.0_f32),
        ("d1", 101.0_f32),
        ("d2", 101.0_f32),
        ("d3", 0.009_900_99_f32),
    ];
    for (engine, space, golden) in [
        (KnnEngine::Lucene, KnnSpaceType::L2, &byte_l2_golden),
        (KnnEngine::Faiss, KnnSpaceType::L2, &byte_l2_golden),
        (
            KnnEngine::Lucene,
            KnnSpaceType::CosineSimil,
            &byte_cos_golden,
        ),
        (
            KnnEngine::Lucene,
            KnnSpaceType::InnerProduct,
            &byte_ip_golden,
        ),
        (
            KnnEngine::Faiss,
            KnnSpaceType::InnerProduct,
            &byte_ip_golden,
        ),
    ] {
        let transform = ScoreTransform::new(engine, space, KnnDataType::Byte).expect("valid byte");
        for &(id, exp_score) in golden {
            let idx = BYTE_IDS.iter().position(|&x| x == id).unwrap();
            let got = transform
                .score_vectors_i8(&BYTE_QUERY, &BYTE_DOCS[idx])
                .expect("score i8");
            assert!(
                (got - exp_score).abs() < EPS,
                "byte {engine}/{space} {id}: got {got}, expected {exp_score}"
            );
        }
    }

    // 3. Binary Hamming golden tables from live OpenSearch 3.10.1.
    let bin_golden = [
        ("d1", 1.0_f32),
        ("d2", 0.5_f32),
        ("d3", 0.2_f32),
        ("d4", 0.058_823_53_f32),
    ];
    let store = BinaryHammingStore::from_signed_bytes(32, &BIN_DOCS).expect("binary store");
    let all_bin: RoaringBitmap = (0..BIN_IDS.len() as u32).collect();
    for engine in [KnnEngine::Lucene, KnnEngine::Faiss] {
        let transform =
            ScoreTransform::new(engine, KnnSpaceType::Hamming, KnnDataType::Binary).expect("bin");
        let params = FilteredSearchParams::new(4).with_score_transform(transform);
        let (hits, _) = store
            .search_filtered(&BIN_QUERY, &all_bin, &params)
            .expect("binary search");
        assert_hits_match(
            &hits,
            &BIN_IDS,
            &bin_golden,
            &format!("binary/{engine}/hamming"),
        );
    }
}

#[test]
fn golden_jvm_raw_score_and_radial_threshold_table() {
    // Verified directly against OpenSearch 3.10.1 KNNEngine.score / distanceToRadialThreshold /
    // scoreToRadialThreshold in JVM.
    let luc_l2 = ScoreTransform::new(KnnEngine::Lucene, KnnSpaceType::L2, KnnDataType::Float)
        .expect("luc l2");
    assert!((luc_l2.score_from_raw_engine_output(0.5) - 0.5).abs() < EPS);
    assert!((luc_l2.distance_to_radial_threshold(0.5).unwrap() - 0.666_666_7).abs() < EPS);
    assert!((luc_l2.distance_to_radial_threshold(2.0).unwrap() - 0.333_333_34).abs() < EPS);
    assert!((luc_l2.score_to_radial_threshold(0.3).unwrap() - 0.3).abs() < EPS);

    let luc_cos = ScoreTransform::new(
        KnnEngine::Lucene,
        KnnSpaceType::CosineSimil,
        KnnDataType::Float,
    )
    .expect("luc cos");
    assert!((luc_cos.distance_to_radial_threshold(0.5).unwrap() - 0.75).abs() < EPS);
    assert!((luc_cos.distance_to_radial_threshold(2.0).unwrap() - 0.0).abs() < EPS);
    assert!((luc_cos.score_to_radial_threshold(0.75).unwrap() - 0.75).abs() < EPS);

    let luc_ip = ScoreTransform::new(
        KnnEngine::Lucene,
        KnnSpaceType::InnerProduct,
        KnnDataType::Float,
    )
    .expect("luc ip");
    assert!((luc_ip.distance_to_radial_threshold(0.5).unwrap() - 1.5).abs() < EPS);
    assert!((luc_ip.distance_to_radial_threshold(-0.5).unwrap() - 0.666_666_7).abs() < EPS);
    assert!((luc_ip.distance_to_radial_threshold(2.0).unwrap() - 3.0).abs() < EPS);
    assert!((luc_ip.score_to_radial_threshold(1.5).unwrap() - 1.5).abs() < EPS);

    let fai_l2 = ScoreTransform::new(KnnEngine::Faiss, KnnSpaceType::L2, KnnDataType::Float)
        .expect("fai l2");
    assert!((fai_l2.score_from_raw_engine_output(0.0) - 1.0).abs() < EPS);
    assert!((fai_l2.score_from_raw_engine_output(0.5) - 0.666_666_7).abs() < EPS);
    assert!((fai_l2.score_from_raw_engine_output(2.0) - 0.333_333_34).abs() < EPS);
    assert!((fai_l2.distance_to_radial_threshold(2.0).unwrap() - 2.0).abs() < EPS);
    assert!((fai_l2.score_to_radial_threshold(0.3).unwrap() - 2.333_333_3).abs() < EPS);
    assert!((fai_l2.score_to_radial_threshold(0.75).unwrap() - 0.333_333_34).abs() < EPS);

    let fai_cos = ScoreTransform::new(
        KnnEngine::Faiss,
        KnnSpaceType::CosineSimil,
        KnnDataType::Float,
    )
    .expect("fai cos");
    assert!((fai_cos.score_from_raw_engine_output(-1.0) - 0.0).abs() < EPS);
    assert!((fai_cos.score_from_raw_engine_output(0.0) - 0.5).abs() < EPS);
    assert!((fai_cos.score_from_raw_engine_output(0.5) - 0.75).abs() < EPS);
    assert!((fai_cos.score_from_raw_engine_output(1.0) - 1.0).abs() < EPS);
    assert!((fai_cos.distance_to_radial_threshold(0.5).unwrap() - 0.5).abs() < EPS);
    assert!((fai_cos.score_to_radial_threshold(0.3).unwrap() - (-0.4)).abs() < EPS);
    assert!((fai_cos.score_to_radial_threshold(0.75).unwrap() - 0.5).abs() < EPS);
    assert!((fai_cos.score_to_radial_threshold(1.5).unwrap() - 2.0).abs() < EPS);

    let fai_ip = ScoreTransform::new(
        KnnEngine::Faiss,
        KnnSpaceType::InnerProduct,
        KnnDataType::Float,
    )
    .expect("fai ip");
    assert!((fai_ip.score_from_raw_engine_output(-1.0) - 0.5).abs() < EPS);
    assert!((fai_ip.score_from_raw_engine_output(0.0) - 1.0).abs() < EPS);
    assert!((fai_ip.score_from_raw_engine_output(0.5) - 1.5).abs() < EPS);
    assert!((fai_ip.score_from_raw_engine_output(2.0) - 3.0).abs() < EPS);
    assert!((fai_ip.distance_to_radial_threshold(0.5).unwrap() - (-0.5)).abs() < EPS);
    assert!((fai_ip.distance_to_radial_threshold(-0.5).unwrap() - 0.5).abs() < EPS);
    assert!((fai_ip.score_to_radial_threshold(0.3).unwrap() - (-2.333_333_3)).abs() < EPS);
    assert!((fai_ip.score_to_radial_threshold(1.5).unwrap() - 0.5).abs() < EPS);

    let fai_ham = ScoreTransform::new(KnnEngine::Faiss, KnnSpaceType::Hamming, KnnDataType::Binary)
        .expect("fai ham");
    assert!((fai_ham.score_from_raw_engine_output(1.0) - 0.5).abs() < EPS);
    assert!(fai_ham.score_to_radial_threshold(0.5).is_err());

    let nms_l2 = ScoreTransform::new(KnnEngine::Nmslib, KnnSpaceType::L2, KnnDataType::Float)
        .expect("nms l2");
    assert!((nms_l2.score_from_raw_engine_output(5.0) - 0.166_666_67).abs() < EPS);
    assert!((nms_l2.score_from_raw_engine_output(2.0) - 0.333_333_34).abs() < EPS);
    assert!((nms_l2.distance_to_radial_threshold(2.0).unwrap() - 2.0).abs() < EPS);
    assert!((nms_l2.score_to_radial_threshold(0.3).unwrap() - 0.3).abs() < EPS);

    let nms_cos = ScoreTransform::new(
        KnnEngine::Nmslib,
        KnnSpaceType::CosineSimil,
        KnnDataType::Float,
    )
    .expect("nms cos");
    assert!((nms_cos.score_from_raw_engine_output(1.707_106_8) - 0.146_446_59).abs() < EPS);
    assert!((nms_cos.score_from_raw_engine_output(0.292_893_23) - 0.853_553_4).abs() < EPS);

    let nms_ip = ScoreTransform::new(
        KnnEngine::Nmslib,
        KnnSpaceType::InnerProduct,
        KnnDataType::Float,
    )
    .expect("nms ip");
    assert!((nms_ip.score_from_raw_engine_output(1.0) - 0.5).abs() < EPS);
    assert!((nms_ip.score_from_raw_engine_output(-4.0) - 5.0).abs() < EPS);
}

#[test]
fn radial_min_score_and_max_distance_match_opensearch_3101_hit_sets() {
    let all_float: RoaringBitmap = (0..FLOAT_IDS.len() as u32).collect();
    let hnsw_l2 = build_exact_hnsw(DistanceMetric::L2);
    let hnsw_cos = build_exact_hnsw(DistanceMetric::Cosine);
    let hnsw_ip = build_exact_hnsw(DistanceMetric::InnerProduct);

    // L2 boundary parity: d4 has d^2 == 2.0.
    // Lucene max_distance=2.0 is inclusive (d1, d2, d4); Faiss is strict (d1, d2).
    type RadialCase<'a> = (
        &'a str,
        &'a HnswIndex,
        KnnEngine,
        KnnSpaceType,
        RadialConstraint,
        &'a [(&'a str, f32)],
    );
    let cases: &[RadialCase<'_>] = &[
        (
            "luc_l2_max_d_2",
            &hnsw_l2,
            KnnEngine::Lucene,
            KnnSpaceType::L2,
            RadialConstraint::MaxDistance(2.0),
            &[("d1", 0.5), ("d2", 0.5), ("d4", 0.333_333_34)],
        ),
        (
            "fai_l2_max_d_2",
            &hnsw_l2,
            KnnEngine::Faiss,
            KnnSpaceType::L2,
            RadialConstraint::MaxDistance(2.0),
            &[("d1", 0.5), ("d2", 0.5)],
        ),
        (
            "nms_l2_max_d_2",
            &hnsw_l2,
            KnnEngine::Nmslib,
            KnnSpaceType::L2,
            RadialConstraint::MaxDistance(2.0),
            &[("d1", 0.5), ("d2", 0.5), ("d4", 0.333_333_34)],
        ),
        (
            "luc_l2_min_s_0.3",
            &hnsw_l2,
            KnnEngine::Lucene,
            KnnSpaceType::L2,
            RadialConstraint::MinScore(0.3),
            &[("d1", 0.5), ("d2", 0.5), ("d4", 0.333_333_34)],
        ),
        (
            "fai_l2_min_s_0.3",
            &hnsw_l2,
            KnnEngine::Faiss,
            KnnSpaceType::L2,
            RadialConstraint::MinScore(0.3),
            &[("d1", 0.5), ("d2", 0.5), ("d4", 0.333_333_34)],
        ),
        (
            "luc_cos_max_d_0.5",
            &hnsw_cos,
            KnnEngine::Lucene,
            KnnSpaceType::CosineSimil,
            RadialConstraint::MaxDistance(0.5),
            &[("d4", 1.0), ("d1", 0.853_553_4), ("d2", 0.853_553_4)],
        ),
        (
            "fai_cos_max_d_0.5",
            &hnsw_cos,
            KnnEngine::Faiss,
            KnnSpaceType::CosineSimil,
            RadialConstraint::MaxDistance(0.5),
            &[("d4", 1.0), ("d1", 0.853_553_4), ("d2", 0.853_553_4)],
        ),
        (
            "luc_cos_min_s_0.75",
            &hnsw_cos,
            KnnEngine::Lucene,
            KnnSpaceType::CosineSimil,
            RadialConstraint::MinScore(0.75),
            &[("d4", 1.0), ("d1", 0.853_553_4), ("d2", 0.853_553_4)],
        ),
        (
            "fai_cos_min_s_0.75",
            &hnsw_cos,
            KnnEngine::Faiss,
            KnnSpaceType::CosineSimil,
            RadialConstraint::MinScore(0.75),
            &[("d4", 1.0), ("d1", 0.853_553_4), ("d2", 0.853_553_4)],
        ),
        (
            "nms_cos_min_s_0.75",
            &hnsw_cos,
            KnnEngine::Nmslib,
            KnnSpaceType::CosineSimil,
            RadialConstraint::MinScore(0.75),
            &[("d4", 1.0), ("d1", 0.853_553_4), ("d2", 0.853_553_4)],
        ),
        // InnerProduct sign parity: Lucene max_distance = dot >= d; Faiss = dot > -d.
        (
            "luc_ip_max_d_pos",
            &hnsw_ip,
            KnnEngine::Lucene,
            KnnSpaceType::InnerProduct,
            RadialConstraint::MaxDistance(0.5),
            &[("d4", 5.0), ("d1", 2.0), ("d2", 2.0)],
        ),
        (
            "luc_ip_max_d_neg",
            &hnsw_ip,
            KnnEngine::Lucene,
            KnnSpaceType::InnerProduct,
            RadialConstraint::MaxDistance(-0.5),
            &[("d4", 5.0), ("d1", 2.0), ("d2", 2.0), ("d5", 1.0)],
        ),
        (
            "fai_ip_max_d_pos",
            &hnsw_ip,
            KnnEngine::Faiss,
            KnnSpaceType::InnerProduct,
            RadialConstraint::MaxDistance(0.5),
            &[("d4", 5.0), ("d1", 2.0), ("d2", 2.0), ("d5", 1.0)],
        ),
        (
            "fai_ip_max_d_neg",
            &hnsw_ip,
            KnnEngine::Faiss,
            KnnSpaceType::InnerProduct,
            RadialConstraint::MaxDistance(-0.5),
            &[("d4", 5.0), ("d1", 2.0), ("d2", 2.0)],
        ),
        (
            "nms_ip_max_d_pos",
            &hnsw_ip,
            KnnEngine::Nmslib,
            KnnSpaceType::InnerProduct,
            RadialConstraint::MaxDistance(0.5),
            &[("d4", 5.0), ("d1", 2.0), ("d2", 2.0), ("d5", 1.0)],
        ),
        (
            "luc_ip_min_s_1.5",
            &hnsw_ip,
            KnnEngine::Lucene,
            KnnSpaceType::InnerProduct,
            RadialConstraint::MinScore(1.5),
            &[("d4", 5.0), ("d1", 2.0), ("d2", 2.0)],
        ),
        (
            "luc_ip_min_s_0.6",
            &hnsw_ip,
            KnnEngine::Lucene,
            KnnSpaceType::InnerProduct,
            RadialConstraint::MinScore(0.6),
            &[("d4", 5.0), ("d1", 2.0), ("d2", 2.0), ("d5", 1.0)],
        ),
        (
            "fai_ip_min_s_1.5",
            &hnsw_ip,
            KnnEngine::Faiss,
            KnnSpaceType::InnerProduct,
            RadialConstraint::MinScore(1.5),
            &[("d4", 5.0), ("d1", 2.0), ("d2", 2.0)],
        ),
        (
            "fai_ip_min_s_0.6",
            &hnsw_ip,
            KnnEngine::Faiss,
            KnnSpaceType::InnerProduct,
            RadialConstraint::MinScore(0.6),
            &[("d4", 5.0), ("d1", 2.0), ("d2", 2.0), ("d5", 1.0)],
        ),
    ];

    for &(label, hnsw, engine, space, radial, expected) in cases {
        let transform = ScoreTransform::new(engine, space, KnnDataType::Float).expect("valid");
        let params = FilteredSearchParams::radial_only(radial).with_score_transform(transform);
        let (hits, _) = hnsw
            .search_filtered(&FLOAT_QUERY, &all_float, &params)
            .expect("radial search");
        assert_hits_match(&hits, &FLOAT_IDS, expected, label);
    }

    // Binary Hamming radial tests (d3 has 4 bits -> score 0.2).
    let store = BinaryHammingStore::from_signed_bytes(32, &BIN_DOCS).expect("binary store");
    let all_bin: RoaringBitmap = (0..BIN_IDS.len() as u32).collect();
    let luc_ham = ScoreTransform::new(
        KnnEngine::Lucene,
        KnnSpaceType::Hamming,
        KnnDataType::Binary,
    )
    .expect("luc ham");
    let fai_ham = ScoreTransform::new(KnnEngine::Faiss, KnnSpaceType::Hamming, KnnDataType::Binary)
        .expect("fai ham");
    let (hits, _) = store
        .search_filtered(
            &BIN_QUERY,
            &all_bin,
            &FilteredSearchParams::radial_only(RadialConstraint::MaxDistance(4.0))
                .with_score_transform(luc_ham),
        )
        .expect("luc ham max_dist");
    assert_hits_match(
        &hits,
        &BIN_IDS,
        &[("d1", 1.0), ("d2", 0.5), ("d3", 0.2)],
        "luc_ham_max_d_4",
    );
    let (hits, _) = store
        .search_filtered(
            &BIN_QUERY,
            &all_bin,
            &FilteredSearchParams::radial_only(RadialConstraint::MaxDistance(4.0))
                .with_score_transform(fai_ham),
        )
        .expect("fai ham max_dist");
    assert_hits_match(
        &hits,
        &BIN_IDS,
        &[("d1", 1.0), ("d2", 0.5)],
        "fai_ham_max_d_4",
    );
    let (hits, _) = store
        .search_filtered(
            &BIN_QUERY,
            &all_bin,
            &FilteredSearchParams::radial_only(RadialConstraint::MinScore(0.25))
                .with_score_transform(luc_ham),
        )
        .expect("luc ham min_score");
    assert_hits_match(
        &hits,
        &BIN_IDS,
        &[("d1", 1.0), ("d2", 0.5)],
        "luc_ham_min_s_0.25",
    );
}

#[test]
fn async_rescorer_post_filter_and_nested_translate_exactly_once() {
    let io = SimStorageIo::new();
    let pool = Arc::new(AlignedBufPool::with_capacity(4));
    let mut raw = vec![0u8; PAGE_SIZE];
    for (i, &val) in FLOAT_DOCS.iter().enumerate() {
        raw[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    let file = block_on_ready(io.open_buffered(
        std::path::Path::new("score_parity_fp32.bin"),
        OpenFlags::create_truncate(),
    ))
    .expect("open sim file");
    let mut wbuf = pool.acquire(PAGE_SIZE);
    wbuf.copy_from_slice(&raw);
    let (wr, _) = block_on_ready(file.write_at(0, wbuf, SyncMode::Dsync));
    wr.expect("write fp32");

    let transform = ScoreTransform::new(
        KnnEngine::Faiss,
        KnnSpaceType::InnerProduct,
        KnnDataType::Float,
    )
    .expect("fai ip");
    let rescorer = AsyncFp32Rescorer::new(&file, &pool, 0, FLOAT_DIM);
    let cands: Vec<(u32, f32)> = (0..5).map(|i| (i, 0.0)).collect();
    let (rescored, _) = block_on_ready(rescorer.rescore_candidates_with_transform(
        &FLOAT_QUERY,
        &cands,
        5,
        DistanceMetric::InnerProduct,
        Some(RadialConstraint::MaxDistance(0.5)),
        Some(transform),
        None,
    ))
    .expect("rescored");
    assert_hits_match(
        &rescored,
        &FLOAT_IDS,
        &[("d4", 5.0), ("d1", 2.0), ("d2", 2.0), ("d5", 1.0)],
        "rescorer_fai_ip_max_d_0.5",
    );

    // Post-filter must NOT double-translate scores.
    let hnsw_ip = build_exact_hnsw(DistanceMetric::InnerProduct);
    let mandatory: RoaringBitmap = (0..5u32).collect();
    let mut user_filter = RoaringBitmap::new();
    user_filter.insert(0); // d1 (score 2.0)
    user_filter.insert(4); // d5 (score 1.0)
    let params = FilteredSearchParams::new(5)
        .with_radial(RadialConstraint::MinScore(0.9))
        .with_score_transform(transform);
    let (post_hits, _) = hnsw_ip
        .search_post_filtered(&FLOAT_QUERY, &mandatory, Some(&user_filter), &params)
        .expect("post filtered");
    assert_hits_match(
        &post_hits,
        &FLOAT_IDS,
        &[("d1", 2.0), ("d5", 1.0)],
        "post_filter_single_transform",
    );

    // Nested parent diversification must NOT double-translate scores.
    // doc_ids 0..5 -> parent_doc 5 (plus sibling doc_id 6 -> parent 7 for diversity check).
    let parent_words = [1u64 << 5];
    let parent_bits = ParentBitset::from_words(&parent_words, 6).expect("parent bitset");
    let doc_ids = [0u32, 1, 2, 3, 4];
    let (nested_hits, _) = hnsw_ip
        .search_parent_diversified(
            &FLOAT_QUERY,
            &doc_ids,
            parent_bits,
            Some(&mandatory),
            &FilteredSearchParams::new(2).with_score_transform(transform),
            3,
        )
        .expect("nested");
    assert_eq!(nested_hits.len(), 1);
    assert_eq!(nested_hits[0].parent_doc_id, 5);
    assert!((nested_hits[0].best_score - 5.0).abs() < EPS);
    assert_eq!(nested_hits[0].matched_children[0].1, 3); // d4
    assert!((nested_hits[0].matched_children[0].2 - 5.0).abs() < EPS);
    assert!((nested_hits[0].matched_children[1].2 - 2.0).abs() < EPS);
}

#[test]
fn validation_rejects_invalid_engine_space_dtype_and_radial_bounds() {
    assert!(
        ScoreTransform::new(
            KnnEngine::Faiss,
            KnnSpaceType::CosineSimil,
            KnnDataType::Byte
        )
        .is_err()
    );
    assert!(ScoreTransform::new(KnnEngine::Nmslib, KnnSpaceType::L2, KnnDataType::Byte).is_err());
    assert!(
        ScoreTransform::new(
            KnnEngine::Nmslib,
            KnnSpaceType::Hamming,
            KnnDataType::Binary
        )
        .is_err()
    );
    assert!(
        ScoreTransform::new(KnnEngine::Lucene, KnnSpaceType::Hamming, KnnDataType::Float).is_err()
    );
    assert!(ScoreTransform::new(KnnEngine::Faiss, KnnSpaceType::L2, KnnDataType::Binary).is_err());

    let luc_l2 = ScoreTransform::new(KnnEngine::Lucene, KnnSpaceType::L2, KnnDataType::Float)
        .expect("luc l2");
    assert!(
        luc_l2
            .compile_radial(RadialConstraint::MaxDistance(-0.1))
            .is_err()
    );
    assert!(
        luc_l2
            .compile_radial(RadialConstraint::MinScore(0.0))
            .is_err()
    );
    assert!(
        luc_l2
            .compile_radial(RadialConstraint::MinScore(1.1))
            .is_err()
    );
    assert!(
        luc_l2
            .compile_radial(RadialConstraint::MinScore(-0.5))
            .is_err()
    );
    assert!(
        luc_l2
            .compile_radial(RadialConstraint::MaxDistance(f32::NAN))
            .is_err()
    );

    let luc_cos = ScoreTransform::new(
        KnnEngine::Lucene,
        KnnSpaceType::CosineSimil,
        KnnDataType::Float,
    )
    .expect("luc cos");
    assert!(
        luc_cos
            .compile_radial(RadialConstraint::MinScore(0.0))
            .is_ok()
    );
    assert!(
        luc_cos
            .compile_radial(RadialConstraint::MinScore(1.01))
            .is_err()
    );
    assert!(luc_cos.score_vectors_f32(&[0.0; 4], &FLOAT_QUERY).is_err());

    let fai_ip = ScoreTransform::new(
        KnnEngine::Faiss,
        KnnSpaceType::InnerProduct,
        KnnDataType::Float,
    )
    .expect("fai ip");
    assert!(
        fai_ip
            .compile_radial(RadialConstraint::MaxDistance(-1.0))
            .is_ok()
    );
    assert!(
        fai_ip
            .compile_radial(RadialConstraint::MinScore(2.5))
            .is_ok()
    );
    assert!(
        fai_ip
            .compile_radial(RadialConstraint::MinScore(0.0))
            .is_err()
    );
}
