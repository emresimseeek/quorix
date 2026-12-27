//! Acceptance tests for tiered vector delete reclamation (20% / 30-35%),
//! merge-time reclaim with drift-checked RaBitQ requantization, ScoreTransform preservation,
//! DLS/FLS enforcement, and bounded HNSW build concurrency.

#![deny(unsafe_code)]

use std::collections::BTreeSet;

use quorix_common::{
    EffectiveLiveDocs, FieldId, FixedBitset, FlsPolicy, SecurityContext, SegmentUlid,
};
use quorix_index::merge::{
    DEFAULT_LARGE_VECTOR_RECLAIM_RATIO, DEFAULT_SMALL_VECTOR_RECLAIM_RATIO,
    LARGE_VECTOR_SEGMENT_THRESHOLD, SegmentMergeInfo, VectorDeleteReclaimPolicy,
};
use quorix_index::vectors::{
    VectorMergeRequest, VectorMergeSource, VectorSectionReader, VectorSectionWriter,
    merge_hnsw_vector_segments,
};
use quorix_vector::{
    DistanceMetric, FilteredSearchParams, HnswBuildLimiter, HnswConfig, HnswQuantization,
    KnnDataType, KnnEngine, KnnSpaceType, ScoreTransform,
};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_signed(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn gen_vectors(count: usize, dim: usize, shift: f32, seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    let mut out = Vec::with_capacity(count * dim);
    for _ in 0..count * dim {
        out.push(shift + rng.next_signed() * 0.4);
    }
    out
}

#[test]
fn tiered_vector_delete_reclaim_thresholds() {
    let policy = VectorDeleteReclaimPolicy::default();
    assert_eq!(
        policy.large_segment_threshold,
        LARGE_VECTOR_SEGMENT_THRESHOLD
    );
    assert!((policy.small_delete_ratio - DEFAULT_SMALL_VECTOR_RECLAIM_RATIO).abs() < 1e-12);
    assert!((policy.large_delete_ratio - DEFAULT_LARGE_VECTOR_RECLAIM_RATIO).abs() < 1e-12);

    // Small/medium (< 100K): reclaim strictly above 20%.
    assert!(!policy.should_reclaim(50_000, 10_000)); // exactly 20%
    assert!(policy.should_reclaim(50_000, 10_001)); // > 20%

    // Large / .qvec (>= 100K): default 32%, configurable in 30..=35%.
    assert!(!policy.should_reclaim(100_000, 32_000)); // exactly 32%
    assert!(policy.should_reclaim(100_000, 32_001)); // > 32%
    assert!(!policy.should_reclaim(200_000, 50_000)); // 25% < 32%

    // Validation bounds for large_delete_ratio (0.30..=0.35).
    assert!(VectorDeleteReclaimPolicy::new(100_000, 0.20, 0.29).is_err());
    assert!(VectorDeleteReclaimPolicy::new(100_000, 0.20, 0.36).is_err());
    let custom = VectorDeleteReclaimPolicy::new(100_000, 0.20, 0.35).expect("valid custom");
    assert!(!custom.should_reclaim(100_000, 34_000));
    assert!(custom.should_reclaim(100_000, 35_001));

    // Selection skips active merges.
    let seg_a = SegmentUlid::from_bytes([1u8; 16]);
    let seg_b = SegmentUlid::from_bytes([2u8; 16]);
    let seg_c = SegmentUlid::from_bytes([3u8; 16]);
    let info = |ulid| SegmentMergeInfo {
        segment_ulid: ulid,
        size_bytes: 1024,
        doc_count: 100,
        deleted_count: 25,
    };
    let mut active = BTreeSet::new();
    active.insert(seg_b);
    let selected = policy.select_reclaim_segments(
        &[
            (info(seg_a), 50_000, 12_500),
            (info(seg_b), 50_000, 12_500),
            (info(seg_c), 120_000, 30_000),
        ],
        &active,
    );
    assert_eq!(selected, vec![seg_a]);
}

#[test]
fn vector_merge_reclaims_deletes_preserves_transform_and_dls_fls() {
    let dim = if cfg!(miri) { 8 } else { 16 };
    let seg1_count = if cfg!(miri) { 12 } else { 40 };
    let seg2_count = if cfg!(miri) { 12 } else { 40 };

    let seg1_vecs = gen_vectors(seg1_count, dim, 2.0, 0x1111_2222);
    let seg2_vecs = gen_vectors(seg2_count, dim, 2.0, 0x3333_4444);
    let seg1_doc_ids: Vec<u32> = (0..seg1_count as u32).collect();
    let seg2_doc_ids: Vec<u32> = (0..seg2_count as u32).collect();

    // Tombstone every 4th doc in seg1 and every 3rd doc in seg2.
    let mut seg1_live_bits = FixedBitset::new_all_set(seg1_count as u32);
    let mut seg1_expected_live = 0usize;
    for d in 0..seg1_count as u32 {
        if d % 4 == 0 {
            seg1_live_bits.clear(d);
        } else {
            seg1_expected_live += 1;
        }
    }
    let mut seg2_live_bits = FixedBitset::new_all_set(seg2_count as u32);
    let mut seg2_expected_live = 0usize;
    for d in 0..seg2_count as u32 {
        if d % 3 == 0 {
            seg2_live_bits.clear(d);
        } else {
            seg2_expected_live += 1;
        }
    }
    let seg1_live =
        EffectiveLiveDocs::from_parts(seg1_count as u32, Some(seg1_live_bits.as_view()), None);
    let seg2_live =
        EffectiveLiveDocs::from_parts(seg2_count as u32, Some(seg2_live_bits.as_view()), None);

    let transform = ScoreTransform::new(KnnEngine::Lucene, KnnSpaceType::L2, KnnDataType::Float)
        .expect("score transform");
    let config = HnswConfig {
        m: 6,
        ef_construction: if cfg!(miri) { 16 } else { 48 },
        metric: DistanceMetric::L2,
        quantization: HnswQuantization::RaBitQ4,
        block_size: 64,
        seed: 0x0bad_c0de,
        num_threads: 1,
    };
    let ref_centroid = vec![0.0f32; dim]; // Shifted relative to +2.0 live vectors -> triggers drift.
    let limiter = HnswBuildLimiter::new(1);

    let sources = [
        VectorMergeSource {
            doc_ids: &seg1_doc_ids,
            raw_fp32: &seg1_vecs,
            live_docs: &seg1_live,
            merged_doc_id_offset: 0,
        },
        VectorMergeSource {
            doc_ids: &seg2_doc_ids,
            raw_fp32: &seg2_vecs,
            live_docs: &seg2_live,
            merged_doc_id_offset: seg1_count as u32,
        },
    ];
    let req = VectorMergeRequest {
        field_name: "embedding",
        dim,
        config,
        reference_centroid: &ref_centroid,
        drift_threshold: None,
        score_transform: Some(transform),
    };

    let merged = merge_hnsw_vector_segments(&sources, &req, &limiter).expect("merge vectors");
    let expected_live = seg1_expected_live + seg2_expected_live;
    let expected_reclaimed = seg1_count + seg2_count - expected_live;
    assert_eq!(merged.doc_ids.len(), expected_live);
    assert_eq!(merged.index.len(), expected_live);
    assert_eq!(merged.reclaimed_vectors, expected_reclaimed);
    assert!(merged.requantized);
    assert_ne!(merged.fht_seed, config.seed);
    assert_eq!(merged.score_transform, Some(transform));

    // Encode to fresh checksummed Section 6 and decode back.
    let mut writer = VectorSectionWriter::new();
    merged
        .write_to_section(&mut writer, false)
        .expect("write merged field");
    let encoded = writer.encode().expect("encode Section 6");
    let reader = VectorSectionReader::decode(&encoded).expect("decode Section 6");
    let hnsw = reader.hnsw_field("embedding").expect("embedding field");
    assert_eq!(hnsw.score_transform, Some(transform));
    assert_eq!(hnsw.doc_ids.len(), expected_live);

    // Enforce DLS on merged reader and confirm effective_delete_ratio reflects DLS.
    let max_merged_doc = (seg1_count + seg2_count) as u32;
    let mut dls_mask = FixedBitset::new_all_set(max_merged_doc);
    for (i, &d) in merged.doc_ids.iter().enumerate() {
        if i % 2 != 0 {
            dls_mask.clear(d);
        }
    }
    let eff_live = EffectiveLiveDocs::from_parts(max_merged_doc, None, Some(dls_mask.as_view()));
    let allow_ctx = SecurityContext::unrestricted();
    let scoped = reader
        .scoped_vector_reader(
            &allow_ctx,
            eff_live.clone(),
            FieldId::new(0),
            "embedding",
            None,
        )
        .expect("scoped reader allowed");
    let ratio = scoped.effective_delete_ratio();
    assert!(
        (ratio - 0.5).abs() < 0.05,
        "expected ~0.5 effective delete ratio under 50% DLS, got {ratio}"
    );
    let (hits, _stats) = scoped
        .search_filtered(
            &merged.live_fp32[0..dim],
            None,
            &FilteredSearchParams::new(5).with_ef_search(24),
        )
        .expect("scoped filtered search");
    for (doc_id, _score) in hits {
        assert!(eff_live.is_live(doc_id), "DLS leaked doc {doc_id}");
    }

    // Fail-closed FLS denial hides field completely.
    let deny_ctx =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["embedding".to_owned()]));
    assert!(
        reader
            .scoped_vector_reader(
                &deny_ctx,
                eff_live.clone(),
                FieldId::new(0),
                "embedding",
                None
            )
            .is_none()
    );
}

#[test]
fn vector_merge_respects_hnsw_build_limiter() {
    let limiter = HnswBuildLimiter::new(1);
    let _held =
        VectorDeleteReclaimPolicy::try_acquire_build_permit(&limiter).expect("first permit");
    assert!(VectorDeleteReclaimPolicy::try_acquire_build_permit(&limiter).is_err());

    let dim = 4;
    let vecs = [1.0f32; 4];
    let doc_ids = [0u32];
    let live = EffectiveLiveDocs::from_parts(1, None, None);
    let config = HnswConfig {
        m: 4,
        ef_construction: 8,
        metric: DistanceMetric::L2,
        quantization: HnswQuantization::RaBitQ4,
        block_size: 64,
        seed: 7,
        num_threads: 1,
    };
    let sources = [VectorMergeSource {
        doc_ids: &doc_ids,
        raw_fp32: &vecs,
        live_docs: &live,
        merged_doc_id_offset: 0,
    }];
    let req = VectorMergeRequest {
        field_name: "v",
        dim,
        config,
        reference_centroid: &[1.0; 4],
        drift_threshold: None,
        score_transform: None,
    };
    let err = merge_hnsw_vector_segments(&sources, &req, &limiter)
        .expect_err("must fail when limiter exhausted");
    assert!(err.to_string().contains("build limit"));
}
