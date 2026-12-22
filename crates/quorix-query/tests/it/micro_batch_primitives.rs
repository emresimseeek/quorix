//! Integration tests for 1024-doc L1d micro-batch primitives, `SelectionMask` SIMD parity,
//! `MicroBatchScratch` arena accounting, and `BulkAccumScorer` / `BlockMaxIterator` contracts.

use core::mem::{align_of, size_of};
use std::sync::Arc;

use pulp::Arch;
use quorix_common::{
    BitsetView, BoundedQueryArena, BreakerKind, BreakerLimits, CACHE_LINE_ALIGN,
    CircuitBreakerRegistry, EffectiveLiveDocs, FixedBitset, SELECTION_MASK_DOCS,
    SELECTION_MASK_WORDS,
};
use quorix_query::{
    ActiveDocIds, BlockMaxIterator, Bm25NormLut, BulkAccumScorer, HOT_WORKING_SET_BYTES,
    HOT_WORKING_SET_MAX_BYTES, MICRO_BATCH_DOCS, MICRO_BATCH_WORDS, MicroBatchBuffers,
    MicroBatchScratch, NO_MORE_DOCS, NORM_LUT_LEN, ScoreBuffer, SelectionMask, align_window_base,
    default_simd_arch, valid_docs_in_window, valid_tail_mask, window_end,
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

    fn next_mask(&mut self) -> SelectionMask {
        let mut words = [0_u64; MICRO_BATCH_WORDS];
        for word in &mut words {
            *word = self.next_u64();
        }
        SelectionMask::from_words(words)
    }
}

fn mask_from_indices(indices: &[usize]) -> SelectionMask {
    let mut mask = SelectionMask::new_empty();
    for &idx in indices {
        mask.set(idx);
    }
    mask
}

fn test_registry(request_limit: u64, parent_limit: u64) -> Arc<CircuitBreakerRegistry> {
    let limits = BreakerLimits {
        parent: parent_limit,
        request: request_limit,
        in_flight_requests: parent_limit,
        fielddata: parent_limit,
        knn: parent_limit,
        script: parent_limit,
    };
    Arc::new(CircuitBreakerRegistry::with_batch_size(limits, 0))
}

#[test]
fn layout_footprint_and_common_constants_match() {
    assert_eq!(MICRO_BATCH_DOCS, SELECTION_MASK_DOCS as usize);
    assert_eq!(MICRO_BATCH_WORDS, SELECTION_MASK_WORDS);
    assert_eq!(MICRO_BATCH_DOCS, 1024);
    assert_eq!(MICRO_BATCH_WORDS, 16);
    assert_eq!(NORM_LUT_LEN, 256);

    assert_eq!(size_of::<SelectionMask>(), 128);
    assert_eq!(size_of::<ActiveDocIds>(), 2048);
    assert_eq!(size_of::<ScoreBuffer>(), 4096);
    assert_eq!(size_of::<Bm25NormLut>(), 1024);
    assert_eq!(
        size_of::<SelectionMask>()
            + size_of::<ActiveDocIds>()
            + size_of::<ScoreBuffer>()
            + size_of::<Bm25NormLut>(),
        7296
    );
    assert_eq!(HOT_WORKING_SET_BYTES, 7296);
    const {
        assert!(HOT_WORKING_SET_BYTES <= HOT_WORKING_SET_MAX_BYTES);
    }
    assert_eq!(MicroBatchScratch::working_set_bytes(), 7296);
    assert_eq!(size_of::<MicroBatchBuffers>(), 7296);

    assert_eq!(align_of::<SelectionMask>(), CACHE_LINE_ALIGN);
    assert_eq!(align_of::<ActiveDocIds>(), CACHE_LINE_ALIGN);
    assert_eq!(align_of::<ScoreBuffer>(), CACHE_LINE_ALIGN);
    assert_eq!(align_of::<Bm25NormLut>(), CACHE_LINE_ALIGN);
    assert_eq!(align_of::<MicroBatchBuffers>(), CACHE_LINE_ALIGN);
}

#[test]
fn selection_mask_bitwise_simd_matches_scalar_and_oracle() {
    let runtime_arch = default_simd_arch();

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    assert!(
        !matches!(runtime_arch, Arch::Scalar),
        "expected NEON runtime dispatch on aarch64"
    );

    let boundary = mask_from_indices(&[0, 1, 63, 64, 65, 127, 128, 511, 512, 1022, 1023]);
    let sparse_a = mask_from_indices(&[0, 63, 127, 255, 512, 777, 1023]);
    let sparse_b = mask_from_indices(&[1, 63, 64, 255, 513, 777, 1022]);
    let alt_even = SelectionMask::from_words([0x5555_5555_5555_5555_u64; MICRO_BATCH_WORDS]);
    let alt_odd = SelectionMask::from_words([0xAAAA_AAAA_AAAA_AAAA_u64; MICRO_BATCH_WORDS]);
    let dense = {
        let mut m = SelectionMask::new_all();
        for idx in (0..MICRO_BATCH_DOCS).step_by(7) {
            m.clear(idx);
        }
        m
    };

    let mut pairs = vec![
        (SelectionMask::new_empty(), SelectionMask::new_empty()),
        (SelectionMask::new_empty(), SelectionMask::new_all()),
        (SelectionMask::new_all(), SelectionMask::new_all()),
        (boundary, sparse_a),
        (sparse_a, sparse_b),
        (alt_even, alt_odd),
        (dense, boundary),
        (dense, alt_even),
    ];

    let mut rng = Xorshift64(0x9E37_79B9_7F4A_7C15);
    for _ in 0..8 {
        pairs.push((rng.next_mask(), rng.next_mask()));
    }

    for (case_idx, (lhs, rhs)) in pairs.into_iter().enumerate() {
        let mut oracle_and = [0_u64; MICRO_BATCH_WORDS];
        let mut oracle_or = [0_u64; MICRO_BATCH_WORDS];
        let mut oracle_and_not = [0_u64; MICRO_BATCH_WORDS];
        let mut oracle_not = [0_u64; MICRO_BATCH_WORDS];
        for i in 0..MICRO_BATCH_WORDS {
            oracle_and[i] = lhs.0[i] & rhs.0[i];
            oracle_or[i] = lhs.0[i] | rhs.0[i];
            oracle_and_not[i] = lhs.0[i] & !rhs.0[i];
            oracle_not[i] = !lhs.0[i];
        }

        // In-place operations: default runtime dispatch vs explicit Arch::Scalar vs oracle.
        let mut simd_and = lhs;
        let mut scalar_and = lhs;
        simd_and.and_assign(&rhs);
        scalar_and.and_assign_with_arch(&rhs, Arch::Scalar);
        assert_eq!(simd_and.0, oracle_and, "and_assign oracle case {case_idx}");
        assert_eq!(simd_and, scalar_and, "and_assign parity case {case_idx}");

        let mut simd_or = lhs;
        let mut scalar_or = lhs;
        simd_or.or_assign(&rhs);
        scalar_or.or_assign_with_arch(&rhs, Arch::Scalar);
        assert_eq!(simd_or.0, oracle_or, "or_assign oracle case {case_idx}");
        assert_eq!(simd_or, scalar_or, "or_assign parity case {case_idx}");

        let mut simd_and_not = lhs;
        let mut scalar_and_not = lhs;
        simd_and_not.and_not_assign(&rhs);
        scalar_and_not.and_not_assign_with_arch(&rhs, Arch::Scalar);
        assert_eq!(
            simd_and_not.0, oracle_and_not,
            "and_not_assign oracle case {case_idx}"
        );
        assert_eq!(
            simd_and_not, scalar_and_not,
            "and_not_assign parity case {case_idx}"
        );

        let mut simd_not = lhs;
        let mut scalar_not = lhs;
        simd_not.not_assign();
        scalar_not.not_assign_with_arch(Arch::Scalar);
        assert_eq!(simd_not.0, oracle_not, "not_assign oracle case {case_idx}");
        assert_eq!(simd_not, scalar_not, "not_assign parity case {case_idx}");

        // Out-of-place operations with explicit runtime_arch vs Arch::Scalar vs oracle.
        let mut out_simd = SelectionMask::new_all();
        let mut out_scalar = SelectionMask::new_empty();
        lhs.and_into_with_arch(&rhs, &mut out_simd, runtime_arch);
        lhs.and_into_with_arch(&rhs, &mut out_scalar, Arch::Scalar);
        assert_eq!(out_simd.0, oracle_and, "and_into oracle case {case_idx}");
        assert_eq!(out_simd, out_scalar, "and_into parity case {case_idx}");
        lhs.and_into(&rhs, &mut out_scalar);
        assert_eq!(out_scalar.0, oracle_and);

        lhs.or_into_with_arch(&rhs, &mut out_simd, runtime_arch);
        lhs.or_into_with_arch(&rhs, &mut out_scalar, Arch::Scalar);
        assert_eq!(out_simd.0, oracle_or, "or_into oracle case {case_idx}");
        assert_eq!(out_simd, out_scalar, "or_into parity case {case_idx}");
        lhs.or_into(&rhs, &mut out_scalar);
        assert_eq!(out_scalar.0, oracle_or);

        lhs.and_not_into_with_arch(&rhs, &mut out_simd, runtime_arch);
        lhs.and_not_into_with_arch(&rhs, &mut out_scalar, Arch::Scalar);
        assert_eq!(
            out_simd.0, oracle_and_not,
            "and_not_into oracle case {case_idx}"
        );
        assert_eq!(out_simd, out_scalar, "and_not_into parity case {case_idx}");
        lhs.and_not_into(&rhs, &mut out_scalar);
        assert_eq!(out_scalar.0, oracle_and_not);

        lhs.not_into_with_arch(&mut out_simd, runtime_arch);
        lhs.not_into_with_arch(&mut out_scalar, Arch::Scalar);
        assert_eq!(out_simd.0, oracle_not, "not_into oracle case {case_idx}");
        assert_eq!(out_simd, out_scalar, "not_into parity case {case_idx}");
        lhs.not_into(&mut out_scalar);
        assert_eq!(out_scalar.0, oracle_not);
    }
}

#[test]
fn active_doc_ids_and_for_each_active_match_order_and_count() {
    let mut dense = SelectionMask::new_all();
    for idx in (0..MICRO_BATCH_DOCS).step_by(3) {
        dense.clear(idx);
    }

    let masks = [
        SelectionMask::new_empty(),
        mask_from_indices(&[0]),
        mask_from_indices(&[1023]),
        mask_from_indices(&[0, 63, 64, 127, 511, 512, 1022, 1023]),
        SelectionMask::from_words([0x5555_5555_5555_5555_u64; MICRO_BATCH_WORDS]),
        dense,
        SelectionMask::new_all(),
    ];

    let mut active_buf = ActiveDocIds::new();
    let mut raw_buf = [0_u16; MICRO_BATCH_DOCS];

    for (case_idx, mask) in masks.into_iter().enumerate() {
        let expected: Vec<u16> = (0..MICRO_BATCH_DOCS)
            .filter(|&i| mask.is_set(i))
            .map(|i| i as u16)
            .collect();

        // Fill sentinel values to verify only `0..count` is meaningful.
        active_buf.as_mut_slice().fill(u16::MAX);
        raw_buf.fill(u16::MAX);

        let count_struct = mask.materialize_active(&mut active_buf);
        let count_raw = mask.materialize_active_doc_ids(&mut raw_buf);
        let mut visited = Vec::new();
        mask.for_each_active(|doc| visited.push(doc));

        assert_eq!(count_struct, expected.len(), "case {case_idx}");
        assert_eq!(count_raw, expected.len(), "case {case_idx}");
        assert_eq!(
            mask.count_ones() as usize,
            expected.len(),
            "case {case_idx}"
        );
        assert_eq!(
            &active_buf.as_slice()[..count_struct],
            expected.as_slice(),
            "materialize_active case {case_idx}"
        );
        assert_eq!(
            &raw_buf[..count_raw],
            expected.as_slice(),
            "materialize_active_doc_ids case {case_idx}"
        );
        assert_eq!(visited, expected, "for_each_active case {case_idx}");
        assert_eq!(
            mask.first_set_bit(),
            expected.first().copied(),
            "first_set_bit case {case_idx}"
        );
        assert_eq!(mask.is_empty(), expected.is_empty());
        assert_eq!(mask.is_full(), expected.len() == MICRO_BATCH_DOCS);
    }
}

#[test]
fn selection_mask_from_effective_live_docs_aligned_and_unaligned() {
    let max_doc = 2300_u32;
    let mut live = FixedBitset::new_all_set(max_doc);
    let mut dls = FixedBitset::new_empty(max_doc);

    for doc in 0..max_doc {
        if doc % 5 == 0 {
            live.clear(doc);
        }
        if doc % 3 == 0 || doc % 11 == 0 {
            dls.set(doc);
        }
    }

    let variants = [
        EffectiveLiveDocs::from_parts(max_doc, None, None),
        EffectiveLiveDocs::from_parts(max_doc, Some(live.as_view()), None),
        EffectiveLiveDocs::from_parts(max_doc, None, Some(dls.as_view())),
        EffectiveLiveDocs::from_parts(max_doc, Some(live.as_view()), Some(dls.as_view())),
    ];

    let base_docs = [0_u32, 1, 17, 63, 64, 65, 1023, 1024, 1500, 2299, 2300, 5000];

    for (variant_idx, eff) in variants.into_iter().enumerate() {
        let mut reusable = SelectionMask::new_all();
        for base_doc in base_docs {
            let (mask, count) = SelectionMask::from_effective_live_docs(&eff, base_doc);
            let count_reuse = reusable.fill_from_effective_live_docs(&eff, base_doc);
            assert_eq!(mask, reusable, "variant {variant_idx} base {base_doc}");
            assert_eq!(count, count_reuse, "variant {variant_idx} base {base_doc}");
            assert_eq!(mask.count_ones(), count);

            for rel in 0..MICRO_BATCH_DOCS {
                let abs_doc = base_doc.saturating_add(rel as u32);
                let expected = abs_doc < max_doc && eff.contains(abs_doc);
                assert_eq!(
                    mask.is_set(rel),
                    expected,
                    "variant {variant_idx} base {base_doc} rel {rel} abs {abs_doc}"
                );
            }
        }
    }
}

#[test]
fn micro_batch_scratch_alignment_billing_reset_and_over_budget() {
    let exact_bytes = HOT_WORKING_SET_BYTES as u64;
    assert_eq!(exact_bytes, 7296);

    // 1. Happy path: 64B alignment, exact BreakerKind::Request billing, disjoint mutation, reset.
    let registry = test_registry(exact_bytes, exact_bytes);
    let mut arena = BoundedQueryArena::new(Arc::clone(&registry)).expect("create arena");

    {
        let mut scratch = MicroBatchScratch::allocate(&mut arena).expect("allocate scratch");
        assert_eq!(
            (scratch.selection_mask as *const SelectionMask).addr() % CACHE_LINE_ALIGN,
            0
        );
        assert_eq!(
            (scratch.active_doc_ids as *const ActiveDocIds).addr() % CACHE_LINE_ALIGN,
            0
        );
        assert_eq!(
            (scratch.score_buffer as *const ScoreBuffer).addr() % CACHE_LINE_ALIGN,
            0
        );
        assert_eq!(
            (scratch.bm25_norm_lut as *const Bm25NormLut).addr() % CACHE_LINE_ALIGN,
            0
        );

        assert_eq!(registry.estimated_bytes(BreakerKind::Request), exact_bytes);
        assert_eq!(registry.estimated_bytes(BreakerKind::Parent), exact_bytes);

        scratch.selection_mask.set(42);
        scratch.active_doc_ids.0[0] = 42;
        scratch.score_buffer.0[42] = 3.25;
        scratch.bm25_norm_lut.0[7] = 1.75;

        // `reset_window` clears selection_mask and score_buffer while retaining bm25_norm_lut.
        scratch.reset_window();
        assert!(scratch.selection_mask.is_empty());
        assert_eq!(scratch.score_buffer.0[42], 0.0);
        assert_eq!(scratch.bm25_norm_lut.get(7), 1.75);
        assert_eq!(scratch.active_doc_ids.0[0], 42);

        scratch.clear_all();
        assert_eq!(scratch.active_doc_ids.0[0], 0);
        assert_eq!(scratch.bm25_norm_lut.get(7), 0.0);
    }

    assert_eq!(arena.allocated_bytes(), HOT_WORKING_SET_BYTES);
    assert_eq!(arena.reserved_bytes(), exact_bytes);

    arena.reset();
    assert_eq!(arena.allocated_bytes(), 0);
    assert_eq!(arena.reserved_bytes(), 0);
    assert_eq!(registry.estimated_bytes(BreakerKind::Request), 0);
    assert_eq!(registry.estimated_bytes(BreakerKind::Parent), 0);

    // Reallocation with a preloaded norm LUT succeeds after reset.
    let mut lut = Bm25NormLut::zeroed();
    lut.as_mut_slice()[12] = 2.5;
    {
        let scratch = MicroBatchScratch::allocate_with_norm_lut(&mut arena, lut)
            .expect("reallocate scratch with lut");
        assert_eq!(scratch.bm25_norm_lut.get(12), 2.5);
        assert!(scratch.selection_mask.is_empty());
    }
    assert_eq!(arena.allocated_bytes(), HOT_WORKING_SET_BYTES);
    drop(arena);
    assert_eq!(registry.estimated_bytes(BreakerKind::Request), 0);
    assert_eq!(registry.estimated_bytes(BreakerKind::Parent), 0);

    // 2. Over-budget Request limits reject cleanly with 429 and zero leakage.
    for request_limit in [4096_u64, exact_bytes - 1] {
        let tight = test_registry(request_limit, exact_bytes * 2);
        let mut tight_arena =
            BoundedQueryArena::new(Arc::clone(&tight)).expect("create tight arena");
        let err = MicroBatchScratch::allocate(&mut tight_arena)
            .expect_err("over-budget request must trip breaker");
        assert_eq!(err.status_code(), 429);
        assert_eq!(err.error_type(), "circuit_breaking_exception");
        assert_eq!(tight_arena.allocated_bytes(), 0);
        assert_eq!(tight_arena.reserved_bytes(), 0);
        assert_eq!(tight.estimated_bytes(BreakerKind::Request), 0);
        assert_eq!(tight.estimated_bytes(BreakerKind::Parent), 0);
    }

    // 3. Over-budget Parent limit rejects cleanly without leaking existing reservations.
    let parent_tight = test_registry(exact_bytes * 2, exact_bytes);
    let _other = parent_tight
        .reserve(BreakerKind::Knn, 1)
        .expect("reserve 1 byte in knn");
    let mut parent_arena =
        BoundedQueryArena::new(Arc::clone(&parent_tight)).expect("create parent-limited arena");
    let err = MicroBatchScratch::allocate(&mut parent_arena)
        .expect_err("over-budget parent must trip breaker");
    assert_eq!(err.status_code(), 429);
    assert_eq!(err.error_type(), "circuit_breaking_exception");
    assert_eq!(parent_arena.allocated_bytes(), 0);
    assert_eq!(parent_arena.reserved_bytes(), 0);
    assert_eq!(parent_tight.estimated_bytes(BreakerKind::Request), 0);
    assert_eq!(parent_tight.estimated_bytes(BreakerKind::Parent), 1);
}

struct MockBulkScorer {
    postings: Vec<(u32, f32)>,
}

impl BulkAccumScorer for MockBulkScorer {
    fn accum_window(
        &mut self,
        base_doc: u32,
        live_mask: &SelectionMask,
        out_mask: &mut SelectionMask,
        out_scores: &mut [f32; MICRO_BATCH_DOCS],
        min_score: f32,
    ) -> u32 {
        let win_end = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);
        let mut matched = 0_u32;
        out_mask.clear_all();

        for &(doc_id, score) in &self.postings {
            if doc_id < base_doc || doc_id >= win_end {
                continue;
            }
            let rel = (doc_id - base_doc) as usize;
            if !live_mask.is_set(rel) || score < min_score {
                continue;
            }
            out_mask.set(rel);
            out_scores[rel] += score;
            matched += 1;
        }
        matched
    }

    fn advance_window(&mut self, target_base_doc: u32) -> Option<u32> {
        let aligned_target = align_window_base(target_base_doc);
        self.postings
            .iter()
            .map(|&(doc_id, _)| align_window_base(doc_id))
            .find(|&win_base| win_base >= aligned_target)
    }
}

#[test]
fn bulk_accum_scorer_dyn_in_place_accumulation_and_advance_window() {
    let registry = test_registry(16 * 1024, 32 * 1024);
    let mut arena = BoundedQueryArena::new(registry).expect("arena");
    let scratch = MicroBatchScratch::allocate(&mut arena).expect("scratch");

    let mut scorer_a: Box<dyn BulkAccumScorer> = Box::new(MockBulkScorer {
        postings: vec![(5, 1.5), (10, 0.4), (64, 2.0), (1024, 3.0), (2050, 4.0)],
    });
    let mut scorer_b_raw = MockBulkScorer {
        postings: vec![(5, 2.25), (64, 0.5), (1023, 1.25), (1024, 1.0)],
    };
    let scorer_b: &mut dyn BulkAccumScorer = &mut scorer_b_raw;

    assert_eq!(scorer_a.advance_window(0), Some(0));
    assert_eq!(scorer_a.advance_window(100), Some(0));
    assert_eq!(scorer_a.advance_window(1024), Some(1024));
    assert_eq!(scorer_a.advance_window(1025), Some(1024));
    assert_eq!(scorer_a.advance_window(1500), Some(1024));
    assert_eq!(scorer_a.advance_window(2048), Some(2048));
    assert_eq!(scorer_a.advance_window(3072), None);

    let max_doc = 1025_u32;
    let base_doc = 0_u32;
    assert_eq!(window_end(base_doc, max_doc), 1024);
    let mut live_mask = valid_tail_mask(valid_docs_in_window(base_doc, max_doc));
    live_mask.clear(64); // tombstone doc 64

    let mut union_mask = SelectionMask::new_empty();
    let count_a = scorer_a.accum_window(
        base_doc,
        &live_mask,
        scratch.selection_mask,
        scratch.score_buffer.as_mut_array(),
        1.0, // read-only min_score prunes doc 10 (score 0.4)
    );
    assert_eq!(count_a, 1);
    union_mask.or_assign(scratch.selection_mask);

    let count_b = scorer_b.accum_window(
        base_doc,
        &live_mask,
        scratch.selection_mask,
        scratch.score_buffer.as_mut_array(),
        1.0,
    );
    assert_eq!(count_b, 2);
    union_mask.or_assign(scratch.selection_mask);

    let n = union_mask.materialize_active(scratch.active_doc_ids);
    assert_eq!(&scratch.active_doc_ids.as_slice()[..n], &[5, 1023]);
    assert_eq!(scratch.score_buffer.0[5], 3.75); // 1.5 + 2.25 in-place accumulation
    assert_eq!(scratch.score_buffer.0[10], 0.0); // pruned by min_score
    assert_eq!(scratch.score_buffer.0[64], 0.0); // masked by live_mask
    assert_eq!(scratch.score_buffer.0[1023], 1.25);
    assert_eq!(scratch.score_buffer.0[0], 0.0);
}

struct MockBlock {
    up_to: u32,
    max_score: f32,
    docs: Vec<(u32, f32)>,
}

struct MockBlockMaxIterator {
    blocks: Vec<MockBlock>,
    block_idx: usize,
    doc_idx: usize,
}

impl MockBlockMaxIterator {
    fn new(blocks: Vec<MockBlock>) -> Self {
        Self {
            blocks,
            block_idx: 0,
            doc_idx: 0,
        }
    }
}

impl BlockMaxIterator for MockBlockMaxIterator {
    fn doc(&self) -> u32 {
        self.blocks
            .get(self.block_idx)
            .and_then(|b| b.docs.get(self.doc_idx))
            .map_or(NO_MORE_DOCS, |&(doc_id, _)| doc_id)
    }

    fn advance(&mut self, target: u32) -> u32 {
        while let Some(block) = self.blocks.get(self.block_idx) {
            if block.up_to < target {
                self.block_idx += 1;
                self.doc_idx = 0;
                continue;
            }
            while let Some(&(doc_id, _)) = block.docs.get(self.doc_idx) {
                if doc_id >= target {
                    return doc_id;
                }
                self.doc_idx += 1;
            }
            self.block_idx += 1;
            self.doc_idx = 0;
        }
        NO_MORE_DOCS
    }

    fn advance_shallow(&mut self, target: u32) -> u32 {
        let mut idx = self.block_idx;
        while let Some(block) = self.blocks.get(idx) {
            if block.up_to >= target {
                if idx != self.block_idx {
                    self.block_idx = idx;
                    self.doc_idx = 0;
                }
                return block.up_to;
            }
            idx += 1;
        }
        self.block_idx = self.blocks.len();
        self.doc_idx = 0;
        NO_MORE_DOCS
    }

    fn max_score(&self, up_to: u32) -> f32 {
        let mut max_s = 0.0_f32;
        for block in &self.blocks[self.block_idx..] {
            if block.max_score > max_s {
                max_s = block.max_score;
            }
            if block.up_to >= up_to {
                break;
            }
        }
        max_s
    }

    fn score(&self) -> f32 {
        self.blocks
            .get(self.block_idx)
            .and_then(|b| b.docs.get(self.doc_idx))
            .map_or(0.0, |&(_, score)| score)
    }
}

#[test]
fn block_max_iterator_dyn_shallow_skip_max_score_and_exhaustion() {
    let mut boxed: Box<dyn BlockMaxIterator> = Box::new(MockBlockMaxIterator::new(vec![
        MockBlock {
            up_to: 127,
            max_score: 0.5,
            docs: vec![(10, 0.3), (100, 0.5)],
        },
        MockBlock {
            up_to: 255,
            max_score: 3.5,
            docs: vec![(140, 2.0), (200, 3.5)],
        },
        MockBlock {
            up_to: 383,
            max_score: 1.5,
            docs: vec![(300, 1.5)],
        },
    ]));

    let iter: &mut dyn BlockMaxIterator = &mut boxed;
    assert_eq!(iter.doc(), 10);
    assert!(iter.max_score(127) >= iter.score());
    assert_eq!(iter.max_score(127), 0.5);

    // Threshold 1.0 skips the entire first block after shallow inspection.
    let mut up_to = iter.advance_shallow(iter.doc());
    assert_eq!(up_to, 127);
    assert!(iter.max_score(up_to) < 1.0);
    up_to = iter.advance_shallow(up_to + 1);
    assert_eq!(up_to, 255);
    assert_eq!(iter.max_score(up_to), 3.5);
    assert_eq!(iter.advance(128), 140);
    assert_eq!(iter.score(), 2.0);
    assert!(iter.max_score(up_to) >= iter.score());

    // Span query across blocks 1 and 2 returns maximum upper bound across range.
    assert_eq!(iter.max_score(383), 3.5);
    assert_eq!(iter.advance(200), 200);
    assert_eq!(iter.score(), 3.5);
    assert_eq!(iter.advance(201), 300);
    assert_eq!(iter.score(), 1.5);
    assert!(iter.max_score(383) >= iter.score());

    assert_eq!(iter.advance_shallow(400), NO_MORE_DOCS);
    assert_eq!(iter.doc(), NO_MORE_DOCS);
    assert_eq!(iter.advance(500), NO_MORE_DOCS);
    assert_eq!(iter.score(), 0.0);
}
