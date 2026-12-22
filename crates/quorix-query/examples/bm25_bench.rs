//! Release benchmark for the Lucene 10 shard-level SIMD BM25 scorer.
//!
//! Scores 1024-doc micro-batch windows with [`Bm25Scorer::score_dense_1024`] and compares against
//! two scalar baselines:
//!
//! 1. **Lucene per-doc scalar baseline** — for every document decodes the norm byte
//!    (`byte4_to_int`), evaluates `1 / (k1 * ((1 - b) + b * dl / avgdl))` in `f32`, and scores
//!    `weight - weight / (1 + freq * inverse)`. Nothing is cached across documents, like a naive
//!    port of the Lucene formula.
//! 2. **Anti-autovectorized scalar `norm_lut` loop** — one precomputed-table lookup plus a scalar
//!    division per document, with `black_box` forcing each score to be materialized so LLVM cannot
//!    auto-vectorize the loop.
//!
//! All three paths must be bit-exact before any timing starts. The process exits non-zero when the
//! SIMD path is not at least [`REQUIRED_SPEEDUP`]x faster than the Lucene per-doc baseline, or not
//! at least `min(4, 0.7 x f32 lanes)`x faster than the scalar `norm_lut` loop.
//!
//! The second threshold is lane-aware because the scalar `norm_lut` loop already avoids all
//! table recomputation: the remaining work is one scalar division per document, so the SIMD
//! ceiling is the number of `f32` lanes (`4` on 128-bit NEON, `8` on AVX2, `16` on AVX-512).
//!
//! ```text
//! cargo run --release -p quorix-query --example bm25_bench
//! ```

use std::hint::black_box;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use pulp::{Simd, WithSimd};
use quorix_index::byte4_to_int;
use quorix_query::{
    ActiveDocIds, Bm25Params, Bm25Scorer, MICRO_BATCH_DOCS, ScoreBuffer, ShardFieldStats,
    TermBm25Stats,
};

/// Minimum required SIMD speedup versus each scalar baseline.
const REQUIRED_SPEEDUP: f64 = 4.0;
/// Number of distinct 1024-doc windows cycled through (`16 x 5 KiB` stays cache resident).
const WINDOWS: usize = 16;
/// Wall-clock budget of one timed round.
const ROUND_BUDGET: Duration = Duration::from_millis(250);
/// Timed rounds per benchmark; the fastest round is reported.
const ROUNDS: usize = 7;

/// Reports the `f32` lane count of the dispatched SIMD back-end.
struct LaneProbe;

impl WithSimd for LaneProbe {
    type Output = usize;

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) -> usize {
        S::F32_LANES
    }
}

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

struct Window {
    norms: [u8; MICRO_BATCH_DOCS],
    tfs: [u32; MICRO_BATCH_DOCS],
}

/// Naive per-document Lucene formula: decode norm byte, compute the norm term in `f64`, divide.
#[inline(never)]
fn lucene_scalar_per_doc(
    k1: f32,
    b: f32,
    avgdl: f32,
    weight: f32,
    window: &Window,
    out: &mut [f32; MICRO_BATCH_DOCS],
) {
    for i in 0..MICRO_BATCH_DOCS {
        let doc_len = byte4_to_int(black_box(window.norms[i])) as f32;
        let inverse = 1.0_f32 / (k1 * ((1.0_f32 - b) + b * doc_len / avgdl));
        let freq = window.tfs[i] as f32;
        out[i] = black_box(weight - weight / (1.0_f32 + freq * inverse));
    }
}

/// Scalar table-lookup loop that LLVM cannot auto-vectorize (`black_box` on every score).
#[inline(never)]
fn scalar_lut_no_autovec(
    lut: &[f32; 256],
    weight: f32,
    window: &Window,
    out: &mut [f32; MICRO_BATCH_DOCS],
) {
    for i in 0..MICRO_BATCH_DOCS {
        let inverse = lut[usize::from(window.norms[i])];
        let freq = window.tfs[i] as f32;
        out[i] = black_box(weight - weight / (1.0_f32 + freq * inverse));
    }
}

/// Runs `body` repeatedly and returns the best observed nanoseconds per 1024-doc window.
fn measure(mut body: impl FnMut(usize)) -> f64 {
    // Warm-up and calibration.
    let mut iters: usize = 256;
    loop {
        let start = Instant::now();
        for i in 0..iters {
            body(i);
        }
        let elapsed = start.elapsed();
        if elapsed >= ROUND_BUDGET / 8 {
            let scale = ROUND_BUDGET.as_secs_f64() / elapsed.as_secs_f64();
            iters = ((iters as f64) * scale).max(256.0) as usize;
            break;
        }
        iters *= 4;
    }

    let mut best = f64::INFINITY;
    for _ in 0..ROUNDS {
        let start = Instant::now();
        for i in 0..iters {
            body(i);
        }
        let ns = start.elapsed().as_secs_f64() * 1e9 / iters as f64;
        best = best.min(ns);
    }
    best
}

fn report(name: &str, ns_per_window: f64) {
    let ns_per_doc = ns_per_window / MICRO_BATCH_DOCS as f64;
    let mdocs = 1e3 / ns_per_doc;
    println!(
        "{name:<46} {ns_per_window:>10.1} ns/window {ns_per_doc:>8.3} ns/doc {mdocs:>9.1} Mdocs/s"
    );
}

fn main() -> ExitCode {
    let params = Bm25Params::default();
    let field = ShardFieldStats::new(5_000_000, 48_000_000);
    let stats = TermBm25Stats::new(field, 12_345, 1.0);
    let scorer = Bm25Scorer::new(params, stats).expect("valid BM25 scorer");
    let k1 = params.k1;
    let b = params.b;
    let avgdl = scorer.avgdl() as f32;
    let weight = scorer.weight();
    let lut = scorer.norm_lut().0;

    let mut rng = Xorshift64(0x2545_F491_4F6C_DD1D);
    let windows: Vec<Window> = (0..WINDOWS)
        .map(|_| {
            let mut w = Window {
                norms: [0; MICRO_BATCH_DOCS],
                tfs: [0; MICRO_BATCH_DOCS],
            };
            for i in 0..MICRO_BATCH_DOCS {
                w.norms[i] = rng.below(256) as u8;
                w.tfs[i] = match rng.below(10) {
                    0 => 1 + rng.below(500) as u32,
                    1..=3 => 1 + rng.below(20) as u32,
                    _ => 1 + rng.below(4) as u32,
                };
            }
            w
        })
        .collect();

    println!(
        "Lucene 10 shard BM25 | arch = {:?} | k1 = {}, b = {}, avgdl = {avgdl:.4}, weight = {weight}",
        scorer.arch(),
        params.k1,
        params.b
    );

    // 1. Bit-exact parity gate before any timing.
    let mut simd_out = ScoreBuffer::new();
    let mut lucene_out = [0.0_f32; MICRO_BATCH_DOCS];
    let mut lut_out = [0.0_f32; MICRO_BATCH_DOCS];
    for (wi, w) in windows.iter().enumerate() {
        scorer.score_dense_1024(&w.norms, &w.tfs, &mut simd_out);
        lucene_scalar_per_doc(k1, b, avgdl, weight, w, &mut lucene_out);
        scalar_lut_no_autovec(&lut, weight, w, &mut lut_out);
        for i in 0..MICRO_BATCH_DOCS {
            let simd = simd_out.0[i].to_bits();
            if simd != lucene_out[i].to_bits() || simd != lut_out[i].to_bits() {
                eprintln!(
                    "PARITY FAILURE window {wi} lane {i}: simd={:e} lucene={:e} lut={:e}",
                    simd_out.0[i], lucene_out[i], lut_out[i]
                );
                return ExitCode::FAILURE;
            }
        }
    }
    println!(
        "parity: {} windows x {MICRO_BATCH_DOCS} docs bit-exact (SIMD == Lucene per-doc == scalar LUT)",
        windows.len()
    );

    // 2. Timed benchmarks.
    let simd_ns = measure(|i| {
        let w = &windows[i % WINDOWS];
        scorer.score_dense_1024(black_box(&w.norms), black_box(&w.tfs), &mut simd_out);
        black_box(&simd_out);
    });
    let lucene_ns = measure(|i| {
        lucene_scalar_per_doc(k1, b, avgdl, weight, &windows[i % WINDOWS], &mut lucene_out);
        black_box(&lucene_out);
    });
    let lut_ns = measure(|i| {
        scalar_lut_no_autovec(&lut, weight, &windows[i % WINDOWS], &mut lut_out);
        black_box(&lut_out);
    });

    println!();
    report("SIMD score_dense_1024 (pulp, unrolled LUT)", simd_ns);
    report("scalar Lucene per-doc (byte4_to_int + f64)", lucene_ns);
    report("scalar norm_lut loop (anti-autovec)", lut_ns);

    // Informational rows for the remaining entry points.
    let accum_ns = measure(|i| {
        let w = &windows[i % WINDOWS];
        scorer.score_dense_1024_accum(black_box(&w.norms), black_box(&w.tfs), &mut simd_out);
        black_box(&simd_out);
    });
    let half_len = MICRO_BATCH_DOCS / 2;
    let mut half = ActiveDocIds::new();
    for (slot, rel) in half
        .0
        .iter_mut()
        .zip((0..MICRO_BATCH_DOCS as u16).step_by(2))
    {
        *slot = rel;
    }
    let masked_ns = measure(|i| {
        let w = &windows[i % WINDOWS];
        scorer.score_window_1024_masked(
            &half,
            half_len,
            black_box(&w.norms),
            black_box(&w.tfs[..half_len]),
            &mut simd_out,
        );
        black_box(&simd_out);
    });
    let const_ns = measure(|i| {
        let w = &windows[i % WINDOWS];
        scorer.score_window_constant_tf(&half, half_len, black_box(&w.norms), 1, &mut simd_out);
        black_box(&simd_out);
    });
    let seg_norms: Vec<u8> = (0..1_000_000_u32)
        .map(|d| (d.wrapping_mul(2_654_435_761) >> 24) as u8)
        .collect();
    let doc_ids: Vec<u32> = (0..MICRO_BATCH_DOCS as u32)
        .map(|k| k * 977 % 1_000_000)
        .collect();
    let indexed_ns = measure(|i| {
        let w = &windows[i % WINDOWS];
        scorer.score_indexed_batch(
            black_box(&doc_ids),
            &seg_norms,
            black_box(&w.tfs),
            &mut simd_out,
        );
        black_box(&simd_out);
    });
    report("SIMD score_dense_1024_accum (+=)", accum_ns);
    report("SIMD score_window_1024_masked (50% active)", masked_ns);
    report("SIMD score_window_constant_tf (50%, tf=1)", const_ns);
    report("SIMD score_indexed_batch (1M-doc norms)", indexed_ns);

    let lanes = scorer.arch().dispatch(LaneProbe);
    let required_vs_lut = (0.7 * lanes as f64).min(REQUIRED_SPEEDUP);
    let vs_lucene = lucene_ns / simd_ns;
    let vs_lut = lut_ns / simd_ns;
    println!();
    println!("f32 lanes per SIMD register              : {lanes}");
    println!(
        "speedup vs scalar Lucene per-doc baseline : {vs_lucene:>6.2}x (required >= {REQUIRED_SPEEDUP}x)"
    );
    println!(
        "speedup vs scalar anti-autovec norm_lut   : {vs_lut:>6.2}x (required >= {required_vs_lut}x = min(4, 0.7 x {lanes} lanes))"
    );

    let mut ok = true;
    if vs_lucene < REQUIRED_SPEEDUP {
        eprintln!("FAIL: speedup vs Lucene per-doc baseline {vs_lucene:.2}x < {REQUIRED_SPEEDUP}x");
        ok = false;
    }
    if vs_lut < required_vs_lut {
        eprintln!("FAIL: speedup vs scalar LUT baseline {vs_lut:.2}x < {required_vs_lut}x");
        ok = false;
    }
    if ok {
        println!(
            "PASS: SIMD BM25 is >= {REQUIRED_SPEEDUP}x faster than the Lucene per-doc baseline and \
             >= {required_vs_lut}x faster than the scalar norm_lut loop"
        );
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
