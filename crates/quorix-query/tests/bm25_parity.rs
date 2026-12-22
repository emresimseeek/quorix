//! Differential parity tests for the Lucene 10 / OpenSearch 3.10.1 shard-level SIMD BM25 scorer
//!.
//!
//! The scorer is compared against two oracles:
//! - [`score_oracle_f64`]: full-precision `f64` evaluation of the Lucene formula.
//! - [`score_oracle_lucene10_f32`]: the exact `f32` Lucene 10 evaluation order (`f64` `idf` /
//!   `avgdl`, `f32` `weight` and norm table entry, one `f32` `weight * tf / (tf + norm)`).
//!
//! Under Miri, `f64::ln` is deliberately perturbed by a few ULPs per call, so bit-exact
//! comparisons between independently computed `idf` values relax to a small ULP budget there.

use pulp::Arch;
use quorix_index::{
    FieldBm25Stats, Impact, ImpactFrontier, byte4_to_int, compute_effective_length,
    encode_doc_length_norm, int_to_byte4,
};
use quorix_query::{
    ActiveDocIds, Bm25NormLut, Bm25Params, Bm25Scorer, MICRO_BATCH_DOCS, NORM_LUT_LEN,
    OMITTED_NORM_BYTE, STAGING_LANES, ScoreBuffer, ShardFieldStats, TermBm25Stats, compute_avgdl,
    compute_idf, default_simd_arch, score_oracle_f64, score_oracle_lucene10_f32,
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

    fn below(&mut self, bound: u64) -> u64 {
        self.next_u64() % bound
    }
}

fn ulp_distance(a: f32, b: f32) -> u32 {
    fn key(x: f32) -> i64 {
        let bits = x.to_bits() as i32;
        if bits < 0 {
            i64::from(i32::MIN) - i64::from(bits)
        } else {
            i64::from(bits)
        }
    }
    key(a).abs_diff(key(b)) as u32
}

/// Bit-exact outside Miri; within 4 ULP under Miri (perturbed `ln`).
fn assert_same_f32(got: f32, want: f32, ctx: &str) {
    if cfg!(miri) {
        assert!(
            ulp_distance(got, want) <= 4,
            "{ctx}: got {got:e} want {want:e} ({} ULP)",
            ulp_distance(got, want)
        );
    } else {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{ctx}: got {got:e} want {want:e}"
        );
    }
}

fn term(doc_count: u64, doc_freq: u64, sum_ttf: i64, boost: f32) -> TermBm25Stats {
    TermBm25Stats::new(ShardFieldStats::new(doc_count, sum_ttf), doc_freq, boost)
}

fn scorer(params: Bm25Params, stats: TermBm25Stats) -> Bm25Scorer {
    Bm25Scorer::new(params, stats).expect("valid scorer")
}

fn scalar_twin(scorer: &Bm25Scorer) -> Bm25Scorer {
    scorer.rebind_arch(Arch::Scalar)
}

fn assert_bits_eq(a: &[f32], b: &[f32], ctx: &str) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{ctx}: lane {i}: {x:e} vs {y:e}");
    }
}

fn tf_samples() -> Vec<u32> {
    let mut v: Vec<u32> = if cfg!(miri) {
        vec![1, 2, 3, 7, 16, 100]
    } else {
        (1..=64).collect()
    };
    v.extend_from_slice(&[
        127, 128, 255, 256, 1_000, 4_095, 65_535, 1_000_000, 16_777_216,
    ]);
    if !cfg!(miri) {
        v.extend_from_slice(&[100, 500, 10_000, 100_000, 10_000_000, 1 << 30, u32::MAX]);
    }
    v
}

fn standard_stats() -> Vec<TermBm25Stats> {
    vec![
        term(1_000_000, 1, 9_500_000, 1.0),
        term(1_000_000, 100, 9_500_000, 1.0),
        term(1_000_000, 500_000, 9_500_000, 1.0),
        term(1_000_000, 1_000_000, 9_500_000, 1.0),
        term(37, 5, 120, 1.0),
        term(10_000, 100, 80_000, 2.5),
        term(1, 1, 3, 1.0),
    ]
}

#[test]
fn single_term_all_norm_bytes_wide_tf_range() {
    let params = Bm25Params::default();
    let mut max_abs = 0.0_f64;
    let stat_count = if cfg!(miri) { 2 } else { usize::MAX };
    for stats in standard_stats().into_iter().take(stat_count) {
        let s = scorer(params, stats);
        for &tf in &tf_samples() {
            for norm in (0..=u8::MAX).step_by(if cfg!(miri) { 17 } else { 1 }) {
                let got = s.score_single(tf, norm);
                let want_f32 = score_oracle_lucene10_f32(params, stats, tf, norm);
                let want_f64 = score_oracle_f64(params, stats, tf, norm);
                assert_same_f32(got, want_f32, &format!("tf={tf} norm={norm} {stats:?}"));
                assert!(got.is_finite());
                let delta = (f64::from(got) - want_f64).abs();
                assert!(
                    delta < 1e-5,
                    "abs delta {delta:e} >= 1e-5 at tf={tf} norm={norm} {stats:?}"
                );
                max_abs = max_abs.max(delta);
            }
        }
    }
    assert!(max_abs < 1e-5, "max abs delta {max_abs:e}");
}

#[test]
fn dense_batch_matches_single_and_oracles_for_every_norm_byte() {
    let params = Bm25Params::default();
    let stats = term(250_000, 777, 3_000_000, 1.0);
    let s = scorer(params, stats);

    let mut norms = [0_u8; MICRO_BATCH_DOCS];
    let mut tfs = [0_u32; MICRO_BATCH_DOCS];
    for tf_base in [1_u32, 2, 5, 31, 1_000] {
        for i in 0..MICRO_BATCH_DOCS {
            norms[i] = (i % NORM_LUT_LEN) as u8;
            tfs[i] = tf_base + (i / NORM_LUT_LEN) as u32;
        }
        let mut out = ScoreBuffer::new();
        s.score_dense_1024(&norms, &tfs, &mut out);
        for i in 0..MICRO_BATCH_DOCS {
            assert_eq!(
                out.0[i].to_bits(),
                s.score_single(tfs[i], norms[i]).to_bits()
            );
            let want = score_oracle_lucene10_f32(params, stats, tfs[i], norms[i]);
            assert_same_f32(out.0[i], want, "dense vs f32 oracle");
            let want64 = score_oracle_f64(params, stats, tfs[i], norms[i]);
            assert!((f64::from(out.0[i]) - want64).abs() < 1e-5);
        }
    }
}

#[test]
fn multi_term_disjunction_accumulates_in_place() {
    let params = Bm25Params::default();
    let field = ShardFieldStats::new(120_000, 1_100_000);
    let terms = [
        TermBm25Stats::new(field, 10, 1.0),
        TermBm25Stats::new(field, 1_000, 1.0),
        TermBm25Stats::new(field, 60_000, 1.5),
        TermBm25Stats::new(field, 119_999, 1.0),
        TermBm25Stats::new(field, 3, 4.0),
    ];
    let scorers: Vec<Bm25Scorer> = terms.iter().map(|&t| scorer(params, t)).collect();

    let mut rng = Xorshift64(0x9E37_79B9_7F4A_7C15);
    let mut norms = [0_u8; MICRO_BATCH_DOCS];
    for n in &mut norms {
        *n = rng.below(256) as u8;
    }
    let tf_lists: Vec<[u32; MICRO_BATCH_DOCS]> = terms
        .iter()
        .map(|_| {
            let mut tfs = [0_u32; MICRO_BATCH_DOCS];
            for t in &mut tfs {
                *t = 1 + rng.below(30) as u32;
            }
            tfs
        })
        .collect();

    let mut acc = ScoreBuffer::new();
    let mut expected_f32 = [0.0_f32; MICRO_BATCH_DOCS];
    let mut expected_f64 = [0.0_f64; MICRO_BATCH_DOCS];
    for (ti, s) in scorers.iter().enumerate() {
        s.score_dense_1024_accum(&norms, &tf_lists[ti], &mut acc);
        for i in 0..MICRO_BATCH_DOCS {
            expected_f32[i] += s.score_single(tf_lists[ti][i], norms[i]);
            expected_f64[i] += score_oracle_f64(params, terms[ti], tf_lists[ti][i], norms[i]);
        }
    }
    assert_bits_eq(&acc.0, &expected_f32, "dense accum vs sequential f32");
    for i in 0..MICRO_BATCH_DOCS {
        assert!(
            (f64::from(acc.0[i]) - expected_f64[i]).abs() < 1e-5,
            "lane {i}: {} vs {}",
            acc.0[i],
            expected_f64[i]
        );
    }

    // Indexed accumulation over a scattered doc-id list yields the same per-lane sums.
    let seg_norms: Vec<u8> = (0..4096_u32)
        .map(|d| (d.wrapping_mul(37) % 256) as u8)
        .collect();
    let doc_ids: Vec<u32> = (0..MICRO_BATCH_DOCS as u32).map(|i| i * 4 + 1).collect();
    let mut idx_acc = ScoreBuffer::new();
    let mut idx_expected = [0.0_f32; MICRO_BATCH_DOCS];
    for (ti, s) in scorers.iter().enumerate() {
        s.score_indexed_batch_accum(&doc_ids, &seg_norms, &tf_lists[ti], &mut idx_acc);
        for i in 0..MICRO_BATCH_DOCS {
            idx_expected[i] += s.score_single(tf_lists[ti][i], seg_norms[doc_ids[i] as usize]);
        }
    }
    assert_bits_eq(&idx_acc.0, &idx_expected, "indexed accum vs sequential f32");
}

#[test]
fn high_boost_exact_f32_and_tight_error_on_extreme_scores() {
    let params = Bm25Params::default();
    for boost in [100.0_f32, 1000.0_f32] {
        // Common terms (idf ~ 1e-3): scores stay O(1), so absolute error is far below 1e-5.
        let common = term(1_000_000, 999_000, 9_000_000, boost);
        let sc = scorer(params, common);
        for &tf in &tf_samples() {
            for norm in (0..=u8::MAX)
                .step_by(if cfg!(miri) { 51 } else { 5 })
                .chain([255])
            {
                let got = sc.score_single(tf, norm);
                let want = score_oracle_lucene10_f32(params, common, tf, norm);
                assert_same_f32(got, want, &format!("boost={boost} tf={tf} norm={norm}"));
                let delta = (f64::from(got) - score_oracle_f64(params, common, tf, norm)).abs();
                assert!(
                    delta < 1e-5,
                    "boost={boost} tf={tf} norm={norm} delta={delta:e}"
                );
            }
        }

        // Extreme terms: scores reach thousands, so bound the error relatively (and in ULPs).
        let extreme = term(10_000, 100, 90_000, boost);
        let sx = scorer(params, extreme);
        let mut max_score = 0.0_f32;
        for &tf in &tf_samples() {
            for norm in (0..=u8::MAX).step_by(if cfg!(miri) { 17 } else { 1 }) {
                let got = sx.score_single(tf, norm);
                let want = score_oracle_lucene10_f32(params, extreme, tf, norm);
                assert_same_f32(
                    got,
                    want,
                    &format!("extreme boost={boost} tf={tf} norm={norm}"),
                );
                let want64 = score_oracle_f64(params, extreme, tf, norm);
                let rel = (f64::from(got) - want64).abs() / want64;
                assert!(
                    rel < 1e-6,
                    "rel {rel:e} at boost={boost} tf={tf} norm={norm}"
                );
                let ulps = ulp_distance(got, want64 as f32);
                // Saturated (~weight) extreme scores stay within 2 ULP of the f64 oracle; the
                // unsaturated range may accumulate up to 4 ULP from f32 weight/norm narrowing.
                let budget = if f64::from(got) >= 0.5 * f64::from(sx.weight()) {
                    2
                } else {
                    4
                };
                assert!(
                    ulps <= budget,
                    "{ulps} ULP at boost={boost} tf={tf} norm={norm}"
                );
                max_score = max_score.max(got);
            }
        }
        if boost == 1000.0 {
            assert!(
                max_score > 4_000.0,
                "expected ~4600 scores, got {max_score}"
            );
        }
    }
}

#[test]
fn empty_field_guards_yield_unit_avgdl_and_finite_scores() {
    assert_eq!(compute_avgdl(0, 0), 1.0);
    assert_eq!(compute_avgdl(-5, 100), 1.0);
    assert_eq!(compute_avgdl(0, 100), 1.0);
    assert_eq!(compute_avgdl(100, 0), 1.0);
    assert_eq!(compute_avgdl(300, 100), 3.0);

    let params = Bm25Params::default();
    for stats in [
        term(0, 0, 0, 1.0),
        term(0, 0, -1, 2.0),
        term(500, 10, -1, 2.5),
        term(500, 10, 0, 1.0),
        term(0, 0, 100, 1.0),
    ] {
        let s = scorer(params, stats);
        assert_eq!(s.avgdl(), 1.0, "{stats:?}");
        assert!(s.idf().is_finite());
        for &tf in &[1_u32, 2, 10, 1_000] {
            for norm in 0..=u8::MAX {
                let got = s.score_single(tf, norm);
                assert!(
                    got.is_finite() && got >= 0.0,
                    "{stats:?} tf={tf} norm={norm}: {got}"
                );
                let want = score_oracle_lucene10_f32(params, stats, tf, norm);
                assert_same_f32(got, want, "empty-field f32 oracle");
            }
        }
        let mut out = ScoreBuffer::new();
        let norms = [7_u8; MICRO_BATCH_DOCS];
        let tfs = [3_u32; MICRO_BATCH_DOCS];
        s.score_dense_1024(&norms, &tfs, &mut out);
        assert!(out.0.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn unmerged_deleted_docs_stay_in_shard_statistics() {
    // Segment A had 40 docs, 10 of them tombstoned but not yet merged away (stats unchanged).
    let seg_a = FieldBm25Stats {
        field_id: 3,
        doc_count: 40,
        sum_total_term_freq: 400,
        sum_doc_freq: 200,
    };
    let seg_b = FieldBm25Stats {
        field_id: 3,
        doc_count: 60,
        sum_total_term_freq: 900,
        sum_doc_freq: 300,
    };
    let shard = ShardFieldStats::from_segment_stats([&seg_a, &seg_b]);
    assert_eq!(shard.doc_count, 100, "deleted docs must remain counted");
    assert_eq!(shard.sum_total_term_freq, 1_300);
    assert_eq!(shard.avgdl(), 13.0);

    let live_only = ShardFieldStats::new(90, 1_300 - 10 * 10);
    assert_ne!(shard, live_only);

    let params = Bm25Params::default();
    let with_deleted = scorer(params, TermBm25Stats::new(shard, 20, 1.0));
    let without_deleted = scorer(params, TermBm25Stats::new(live_only, 20, 1.0));
    assert_eq!(with_deleted.avgdl(), 13.0);
    assert_ne!(
        with_deleted.weight().to_bits(),
        without_deleted.weight().to_bits()
    );

    let want_idf = (1.0_f64 + (100.0 - 20.0 + 0.5) / (20.0 + 0.5)).ln();
    assert!((with_deleted.idf() - want_idf).abs() < 1e-9);
    assert!((compute_idf(100, 20) - want_idf).abs() < 1e-9);

    // Saturating, order-insensitive aggregation.
    let huge = FieldBm25Stats {
        field_id: 3,
        doc_count: u64::MAX,
        sum_total_term_freq: u64::MAX,
        sum_doc_freq: 0,
    };
    let sat = ShardFieldStats::from_segment_stats([&huge, &seg_a]);
    assert_eq!(sat.doc_count, u64::MAX);
    assert_eq!(sat.sum_total_term_freq, i64::MAX);
    assert_eq!(
        ShardFieldStats::from_segment_stats([&seg_b, &seg_a]),
        ShardFieldStats::from_segment_stats([&seg_a, &seg_b])
    );
}

#[test]
fn discount_overlaps_norm_parity() {
    // 5 token positions; two synonyms (pos_inc == 0) overlap and are discounted.
    let pos_incs = [1_u32, 1, 0, 1, 0, 1];
    assert_eq!(compute_effective_length(pos_incs, true), 4);
    assert_eq!(compute_effective_length(pos_incs, false), 6);
    let discounted = encode_doc_length_norm(pos_incs, true);
    let undiscounted = encode_doc_length_norm(pos_incs, false);
    assert_eq!(discounted, int_to_byte4(4));
    assert_eq!(undiscounted, int_to_byte4(6));
    assert!(discounted < undiscounted);

    let params = Bm25Params::default();
    let stats = term(1_000, 25, 4_000, 1.0);
    let s = scorer(params, stats);
    let a = s.score_single(2, discounted);
    let b = s.score_single(2, undiscounted);
    assert!(a > b, "shorter effective length must score higher");
    assert_same_f32(
        a,
        score_oracle_lucene10_f32(params, stats, 2, discounted),
        "discounted",
    );
    assert_same_f32(
        b,
        score_oracle_lucene10_f32(params, stats, 2, undiscounted),
        "undiscounted",
    );

    // Long field lengths quantize through SmallFloat identically on both paths.
    for len in [0_u32, 1, 24, 40, 41, 100, 1_000, 65_535, 1_000_000] {
        let incs = vec![1_u32; len.min(5_000) as usize];
        let byte = encode_doc_length_norm(incs.iter().copied(), true);
        assert_eq!(byte, int_to_byte4(len.min(5_000)));
        assert_eq!(
            s.score_single(1, byte).to_bits(),
            s.score_single(1, int_to_byte4(len.min(5_000))).to_bits()
        );
    }

    // Omitted norms score as a constant length of one token.
    assert_eq!(OMITTED_NORM_BYTE, int_to_byte4(1));
    assert_eq!(byte4_to_int(OMITTED_NORM_BYTE), 1);
}

#[test]
fn custom_k1_b_edge_cases_and_rejection() {
    let stats = term(50_000, 400, 600_000, 1.0);

    // k1 = 0: norm table is all zeros -> score collapses to ~weight for any tf >= 1.
    let k0 = scorer(Bm25Params::new(0.0, 0.75).unwrap(), stats);
    assert!(k0.norm_lut().as_slice().iter().all(|&v| v == 0.0));
    for tf in [1_u32, 2, 3, 17, 1_000] {
        for norm in [0_u8, 1, 100, 255] {
            let got = k0.score_single(tf, norm);
            assert!(ulp_distance(got, k0.weight()) <= 1, "tf={tf} norm={norm}");
            let want = score_oracle_lucene10_f32(k0.params(), stats, tf, norm);
            assert_same_f32(got, want, "k1=0");
        }
    }

    // b = 0: norm is independent of the norm byte (k1 constant).
    let b0 = scorer(Bm25Params::new(1.2, 0.0).unwrap(), stats);
    let first = b0.norm_lut().0[0];
    assert!(b0.norm_lut().as_slice().iter().all(|&v| v == first));
    assert_eq!(first, 1.2_f32);
    assert_eq!(
        b0.score_single(3, 0).to_bits(),
        b0.score_single(3, 255).to_bits()
    );

    // b = 1: full length normalization.
    let b1 = scorer(Bm25Params::new(1.2, 1.0).unwrap(), stats);
    assert_eq!(b1.norm_lut().0[0], 0.0);
    for norm in 1..=u8::MAX {
        assert!(b1.norm_lut().0[usize::from(norm)] > 0.0);
    }

    for params in [
        Bm25Params::new(0.0, 0.0).unwrap(),
        Bm25Params::new(0.0, 1.0).unwrap(),
        Bm25Params::new(1.2, 0.0).unwrap(),
        Bm25Params::new(1.2, 1.0).unwrap(),
        Bm25Params::new(2.0, 0.3).unwrap(),
        Bm25Params::new(1_000.0, 0.9).unwrap(),
    ] {
        let s = scorer(params, stats);
        for tf in [1_u32, 2, 5, 100] {
            for norm in 0..=u8::MAX {
                let got = s.score_single(tf, norm);
                assert!(got.is_finite());
                assert_same_f32(
                    got,
                    score_oracle_lucene10_f32(params, stats, tf, norm),
                    "edge",
                );
                let d = (f64::from(got) - score_oracle_f64(params, stats, tf, norm)).abs();
                assert!(d < 1e-5, "{params:?} tf={tf} norm={norm} d={d:e}");
            }
        }
    }

    // Table entries match the f64 formula narrowed to f32.
    let avgdl = compute_avgdl(600_000, 50_000);
    let lut = Bm25NormLut::from_params(Bm25Params::default(), avgdl);
    for byte in 0..=u8::MAX {
        let want = (1.2_f32 as f64
            * (1.0 - 0.75_f32 as f64 + 0.75_f32 as f64 * f64::from(byte4_to_int(byte)) / avgdl))
            as f32;
        assert_eq!(lut.get(byte).to_bits(), want.to_bits());
    }

    // Invalid parameters are rejected by both the constructor and the scorer.
    for (k1, b) in [
        (-1.0_f32, 0.5_f32),
        (f32::NAN, 0.5),
        (f32::INFINITY, 0.5),
        (f32::NEG_INFINITY, 0.5),
        (1.2, -0.0001),
        (1.2, 1.0001),
        (1.2, f32::NAN),
        (1.2, f32::INFINITY),
    ] {
        assert!(Bm25Params::new(k1, b).is_err(), "k1={k1} b={b}");
        assert!(
            Bm25Scorer::new(Bm25Params { k1, b }, stats).is_err(),
            "k1={k1} b={b}"
        );
    }
    assert!(Bm25Scorer::new(Bm25Params::default(), term(10, 11, 100, 1.0)).is_err());
    assert!(Bm25Scorer::new(Bm25Params::default(), term(10, 1, 100, -1.0)).is_err());
    assert!(Bm25Scorer::new(Bm25Params::default(), term(10, 1, 100, f32::INFINITY)).is_err());
    assert_eq!(Bm25Params::default(), Bm25Params { k1: 1.2, b: 0.75 });
}

#[test]
fn impact_scores_and_upper_bounds_are_monotone() {
    let all_params = [
        Bm25Params::default(),
        Bm25Params::new(0.0, 0.75).unwrap(),
        Bm25Params::new(1.2, 0.0).unwrap(),
        Bm25Params::new(1.2, 1.0).unwrap(),
        Bm25Params::new(3.0, 0.4).unwrap(),
    ];
    let tf_max: u32 = if cfg!(miri) { 24 } else { 4_000 };
    for params in all_params {
        for stats in [
            term(1_000_000, 3, 8_000_000, 1.0),
            term(500, 250, 4_000, 7.5),
        ] {
            let s = scorer(params, stats);

            // Non-increasing in norm byte (longer docs score lower) and the LUT is monotone.
            for pair in s.norm_lut().as_slice().windows(2) {
                assert!(pair[0] <= pair[1]);
            }
            for tf in [1_u32, 2, 9, 100] {
                for norm in 1..=u8::MAX {
                    assert!(s.score_single(tf, norm - 1) >= s.score_single(tf, norm));
                }
            }

            // tf direction: near-monotone in f32 (at most a few ULP of rounding jitter) and the
            // upper bound at tf dominates every score at tf' <= tf, exhaustively for each norm.
            for norm in 0..=u8::MAX {
                let mut running_max = 0.0_f32;
                for tf in 1..=tf_max {
                    let cur = s.score_single(tf, norm);
                    assert!(
                        ulp_distance(cur.max(running_max), running_max) <= 2 || cur >= running_max,
                        "{params:?} norm={norm} tf={tf}: {cur} far below {running_max}"
                    );
                    running_max = running_max.max(cur);
                    let ub = s.max_score_upper_bound(tf, norm);
                    assert!(
                        ub >= running_max,
                        "{params:?} norm={norm} tf={tf}: ub {ub} < running max {running_max}"
                    );
                    assert!(ub >= cur);
                    assert!(
                        f64::from(ub) <= f64::from(cur) * 1.000_01 + 1e-30,
                        "bound too loose: ub {ub} vs score {cur}"
                    );
                }
            }
            // The upper bound is non-increasing in the norm byte.
            for tf in [1_u32, 3, 50, 3_000] {
                for norm in 1..=u8::MAX {
                    assert!(
                        s.max_score_upper_bound(tf, norm - 1) >= s.max_score_upper_bound(tf, norm)
                    );
                }
            }

            // (max_tf, min_norm) upper-bounds every dominated pair.
            let mut rng = Xorshift64(0xDEAD_BEEF_CAFE_F00D);
            for _ in 0..(if cfg!(miri) { 50 } else { 2_000 }) {
                let max_tf = 1 + rng.below(100_000) as u32;
                let min_norm = rng.below(256) as u8;
                let ub = s.max_score_upper_bound(max_tf, min_norm);
                let exact = s.score_impact(Impact::new(max_tf, min_norm));
                assert!(ub >= exact);
                assert!(f64::from(ub) <= f64::from(exact) * 1.000_01);
                for _ in 0..16 {
                    let tf = 1 + rng.below(u64::from(max_tf)) as u32;
                    let norm = min_norm + rng.below(256 - u64::from(min_norm)) as u8;
                    assert!(
                        ub >= s.score_single(tf, norm),
                        "{params:?} ub {ub} < score({tf},{norm}) with bound ({max_tf},{min_norm})"
                    );
                }
            }

            // Frontier maximum dominates every pushed pair.
            let mut frontier = ImpactFrontier::new();
            let mut pairs = Vec::new();
            for _ in 0..200 {
                let tf = 1 + rng.below(5_000) as u32;
                let norm = rng.below(256) as u8;
                frontier.push(tf, norm);
                pairs.push((tf, norm));
            }
            let fmax = s.max_score_from_frontier(&frontier);
            assert!(frontier.verify_invariants());
            let direct = pairs
                .iter()
                .map(|&(tf, norm)| s.score_single(tf, norm))
                .fold(0.0_f32, f32::max);
            assert!(fmax >= direct, "frontier max {fmax} < direct max {direct}");
            assert!(
                f64::from(fmax) <= f64::from(direct) * 1.000_01,
                "frontier bound too loose"
            );
            assert_eq!(
                s.max_score_from_impacts(frontier.as_slice()).to_bits(),
                fmax.to_bits()
            );
        }
    }

    let s = scorer(Bm25Params::default(), term(100, 10, 1_000, 1.0));
    assert_eq!(s.max_score_from_impacts(&[]), 0.0);
    assert_eq!(s.max_score_from_frontier(&ImpactFrontier::new()), 0.0);
    let impacts = [
        Impact::new(1, 200),
        Impact::new(5, 40),
        Impact::new(30, 100),
    ];
    let best = s.max_score_from_impacts(&impacts);
    for imp in impacts {
        assert!(best >= s.score_impact(imp));
    }
}

fn random_window(rng: &mut Xorshift64) -> ([u8; MICRO_BATCH_DOCS], [u32; MICRO_BATCH_DOCS]) {
    let mut norms = [0_u8; MICRO_BATCH_DOCS];
    let mut tfs = [0_u32; MICRO_BATCH_DOCS];
    for i in 0..MICRO_BATCH_DOCS {
        norms[i] = rng.below(256) as u8;
        tfs[i] = match rng.below(8) {
            0 => 1 + rng.below(1_000_000) as u32,
            1 | 2 => 1 + rng.below(100) as u32,
            _ => 1 + rng.below(6) as u32,
        };
    }
    (norms, tfs)
}

fn random_buffer(rng: &mut Xorshift64) -> ScoreBuffer {
    let mut buf = ScoreBuffer::new();
    for v in &mut buf.0 {
        *v = rng.below(10_000) as f32 / 97.0;
    }
    buf
}

fn random_active(rng: &mut Xorshift64, len: usize) -> ActiveDocIds {
    // Strictly ascending relative doc ids, like `SelectionMask::materialize_active`.
    let mut ids = ActiveDocIds::new();
    let mut chosen = [false; MICRO_BATCH_DOCS];
    let mut picked = 0;
    while picked < len {
        let rel = rng.below(MICRO_BATCH_DOCS as u64) as usize;
        if !chosen[rel] {
            chosen[rel] = true;
            picked += 1;
        }
    }
    let mut n = 0;
    for (rel, &c) in chosen.iter().enumerate() {
        if c {
            ids.0[n] = rel as u16;
            n += 1;
        }
    }
    ids
}

fn active_lengths() -> Vec<usize> {
    if cfg!(miri) {
        vec![0, 1, 17, 64]
    } else {
        vec![0, 1, 2, 15, 16, 17, 31, 33, 100, 511, 1000, 1023, 1024]
    }
}

#[test]
fn simd_is_bit_exact_with_scalar_for_every_scoring_method() {
    let params = Bm25Params::default();
    let stats = term(300_000, 4_321, 2_700_000, 3.0);
    let simd = Bm25Scorer::with_arch(params, stats, default_simd_arch()).unwrap();
    let scalar = scalar_twin(&simd);
    let mut rng = Xorshift64(0x1234_5678_9ABC_DEF1);
    let rounds = if cfg!(miri) { 1 } else { 8 };

    for round in 0..rounds {
        let (norms, tfs) = random_window(&mut rng);
        let base = random_buffer(&mut rng);

        // dense overwrite + accumulate
        let (mut a, mut b) = (base, base);
        simd.score_dense_1024(&norms, &tfs, &mut a);
        scalar.score_dense_1024(&norms, &tfs, &mut b);
        assert_bits_eq(&a.0, &b.0, "dense");
        for i in 0..MICRO_BATCH_DOCS {
            assert_eq!(
                a.0[i].to_bits(),
                simd.score_single(tfs[i], norms[i]).to_bits()
            );
        }
        let (mut a, mut b) = (base, base);
        simd.score_dense_1024_accum(&norms, &tfs, &mut a);
        scalar.score_dense_1024_accum(&norms, &tfs, &mut b);
        assert_bits_eq(&a.0, &b.0, "dense accum");
        for i in 0..MICRO_BATCH_DOCS {
            let want = base.0[i] + simd.score_single(tfs[i], norms[i]);
            assert_eq!(a.0[i].to_bits(), want.to_bits());
        }

        for len in active_lengths() {
            let active = random_active(&mut rng, len);
            let active_tfs: Vec<u32> = (0..len).map(|_| 1 + rng.below(50) as u32).collect();
            let rel: Vec<usize> = active.0[..len].iter().map(|&r| usize::from(r)).collect();
            let const_tf = 1 + rng.below(9) as u32;

            // masked overwrite: active lanes scored, inactive lanes untouched.
            let (mut a, mut b) = (base, base);
            simd.score_window_1024_masked(&active, len, &norms, &active_tfs, &mut a);
            scalar.score_window_1024_masked(&active, len, &norms, &active_tfs, &mut b);
            assert_bits_eq(&a.0, &b.0, &format!("masked len={len} round={round}"));
            let mut want = base;
            for (i, &r) in rel.iter().enumerate() {
                want.0[r] = simd.score_single(active_tfs[i], norms[r]);
            }
            assert_bits_eq(&a.0, &want.0, &format!("masked vs single len={len}"));

            // masked accumulate
            let (mut a, mut b) = (base, base);
            simd.score_window_1024_masked_accum(&active, len, &norms, &active_tfs, &mut a);
            scalar.score_window_1024_masked_accum(&active, len, &norms, &active_tfs, &mut b);
            assert_bits_eq(&a.0, &b.0, &format!("masked accum len={len}"));
            let mut want = base;
            for (i, &r) in rel.iter().enumerate() {
                want.0[r] += simd.score_single(active_tfs[i], norms[r]);
            }
            assert_bits_eq(&a.0, &want.0, &format!("masked accum vs single len={len}"));

            // constant tf overwrite + accumulate
            let (mut a, mut b) = (base, base);
            simd.score_window_constant_tf(&active, len, &norms, const_tf, &mut a);
            scalar.score_window_constant_tf(&active, len, &norms, const_tf, &mut b);
            assert_bits_eq(&a.0, &b.0, &format!("const tf len={len}"));
            let mut want = base;
            for &r in &rel {
                want.0[r] = simd.score_single(const_tf, norms[r]);
            }
            assert_bits_eq(&a.0, &want.0, &format!("const tf vs single len={len}"));

            let (mut a, mut b) = (base, base);
            simd.score_window_constant_tf_accum(&active, len, &norms, const_tf, &mut a);
            scalar.score_window_constant_tf_accum(&active, len, &norms, const_tf, &mut b);
            assert_bits_eq(&a.0, &b.0, &format!("const tf accum len={len}"));
            let mut want = base;
            for &r in &rel {
                want.0[r] += simd.score_single(const_tf, norms[r]);
            }
            assert_bits_eq(
                &a.0,
                &want.0,
                &format!("const tf accum vs single len={len}"),
            );
        }

        // indexed batches over a segment-wide norm array (including ragged tails)
        let seg_norms: Vec<u8> = (0..50_000).map(|_| rng.below(256) as u8).collect();
        let lens: &[usize] = if cfg!(miri) {
            &[0, 1, 16, 37]
        } else {
            &[0, 1, 15, 16, 17, 63, 127, 128, 129, 500, 1023, 1024]
        };
        for &len in lens {
            let doc_ids: Vec<u32> = (0..len).map(|_| rng.below(50_000) as u32).collect();
            let itfs: Vec<u32> = (0..len).map(|_| 1 + rng.below(40) as u32).collect();

            let (mut a, mut b) = (base, base);
            simd.score_indexed_batch(&doc_ids, &seg_norms, &itfs, &mut a);
            scalar.score_indexed_batch(&doc_ids, &seg_norms, &itfs, &mut b);
            assert_bits_eq(&a.0, &b.0, &format!("indexed len={len}"));
            for i in 0..len {
                let want = simd.score_single(itfs[i], seg_norms[doc_ids[i] as usize]);
                assert_eq!(a.0[i].to_bits(), want.to_bits(), "indexed lane {i}");
            }
            assert_bits_eq(
                &a.0[len..],
                &base.0[len..],
                "indexed leaves lanes >= len alone",
            );

            let (mut a, mut b) = (base, base);
            simd.score_indexed_batch_accum(&doc_ids, &seg_norms, &itfs, &mut a);
            scalar.score_indexed_batch_accum(&doc_ids, &seg_norms, &itfs, &mut b);
            assert_bits_eq(&a.0, &b.0, &format!("indexed accum len={len}"));
            for i in 0..len {
                let want = base.0[i] + simd.score_single(itfs[i], seg_norms[doc_ids[i] as usize]);
                assert_eq!(a.0[i].to_bits(), want.to_bits(), "indexed accum lane {i}");
            }
        }
    }
}

#[test]
fn constant_tf_one_equals_masked_with_unit_tfs() {
    let params = Bm25Params::default();
    let s = scorer(params, term(10_000, 50, 70_000, 1.0));
    let mut rng = Xorshift64(0xABCD_EF01_2345_6789);
    let (norms, _) = random_window(&mut rng);
    for len in active_lengths() {
        let active = random_active(&mut rng, len);
        let ones = vec![1_u32; len];
        let (mut a, mut b) = (ScoreBuffer::new(), ScoreBuffer::new());
        s.score_window_constant_tf(&active, len, &norms, 1, &mut a);
        s.score_window_1024_masked(&active, len, &norms, &ones, &mut b);
        assert_bits_eq(&a.0, &b.0, "constant tf==1 vs masked");
    }
}

#[test]
fn nonzero_scores_only_on_active_lanes_and_miri_safe_arch() {
    let s = scorer(Bm25Params::default(), term(1_000, 10, 8_000, 1.0));
    let mut active = ActiveDocIds::new();
    let rel = [0_u16, 5, 63, 64, 1023];
    active.0[..rel.len()].copy_from_slice(&rel);
    let norms = [10_u8; MICRO_BATCH_DOCS];
    let mut out = ScoreBuffer::new();
    s.score_window_1024_masked(&active, rel.len(), &norms, &[1, 2, 3, 4, 5], &mut out);
    for (i, &v) in out.0.iter().enumerate() {
        if rel.contains(&(i as u16)) {
            assert!(v > 0.0, "lane {i}");
        } else {
            assert_eq!(v, 0.0, "lane {i}");
        }
    }
    assert_eq!(STAGING_LANES, 16);
    #[cfg(miri)]
    assert!(matches!(s.arch(), Arch::Scalar));
}

#[test]
#[should_panic(expected = "active_len")]
fn masked_rejects_active_len_overflow() {
    let s = scorer(Bm25Params::default(), term(100, 1, 500, 1.0));
    let mut out = ScoreBuffer::new();
    s.score_window_1024_masked(
        &ActiveDocIds::new(),
        MICRO_BATCH_DOCS + 1,
        &[0; MICRO_BATCH_DOCS],
        &[],
        &mut out,
    );
}

#[test]
#[should_panic(expected = "length mismatch")]
fn indexed_rejects_length_mismatch() {
    let s = scorer(Bm25Params::default(), term(100, 1, 500, 1.0));
    let mut out = ScoreBuffer::new();
    s.score_indexed_batch(&[0, 1], &[0, 0], &[1], &mut out);
}
