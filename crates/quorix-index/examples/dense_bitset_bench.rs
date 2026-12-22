//! Release benchmark comparing 1024-doc `SelectionMask` intersection via
//! `DenseBitsetReader::intersect_window_1024` against bulk `SIMD-BP128` decoding on a
//! 1,000,000-document segment.
//!
//! Run with:
//! `cargo run --release -p quorix-index --example dense_bitset_bench`

#![deny(unsafe_code)]

use std::hint::black_box;
use std::time::Instant;

use quorix_common::{QuorixRng, SELECTION_MASK_DOCS, SELECTION_MASK_WORDS, SimRng};
use quorix_index::{
    BLOCK_LEN, PostingInput, PostingsCursor, PostingsSectionReader, PostingsSectionWriter,
};

const NUM_DOCS: u32 = 1_000_000;
const NUM_WINDOWS: usize = (NUM_DOCS as usize).div_ceil(SELECTION_MASK_DOCS as usize);
const WARMUP_ROUNDS: usize = 5;
const TIMED_ROUNDS: usize = 21;
const INNER_PASSES: usize = 200;
const MIN_SPEEDUP: f64 = 3.0;

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn generate_postings(density_pct: u32, seed: u64) -> Vec<PostingInput> {
    let mut rng = SimRng::from_seed(seed);
    let mut out = Vec::with_capacity((NUM_DOCS as usize * density_pct as usize) / 100 + 1024);
    for doc_id in 0..NUM_DOCS {
        if (rng.next_u32() % 100) < density_pct {
            out.push(PostingInput::new(doc_id, 1, (doc_id % 256) as u8));
        }
    }
    out
}

fn generate_live_masks(seed: u64) -> Vec<[u64; SELECTION_MASK_WORDS]> {
    let mut rng = SimRng::from_seed(seed);
    let mut masks = Vec::with_capacity(NUM_WINDOWS);
    for _ in 0..NUM_WINDOWS {
        let mut mask = [0_u64; SELECTION_MASK_WORDS];
        for word in &mut mask {
            *word = rng.next_u64();
        }
        masks.push(mask);
    }
    masks
}

/// Optimal bulk `SIMD-BP128` scan decoding each 128-doc block once, scattering docIDs into each
/// 1024-doc `SelectionMask`, and intersecting with `live_masks`.
fn bp128_intersect_all_windows(
    cursor: &mut PostingsCursor<'_>,
    live_masks: &[[u64; SELECTION_MASK_WORDS]],
    out_masks: &mut [[u64; SELECTION_MASK_WORDS]],
) -> u64 {
    let mut doc_buf = [0_u32; BLOCK_LEN];
    let mut tf_buf = [0_u32; BLOCK_LEN];
    let mut term_masks = [0_u64; SELECTION_MASK_WORDS];
    let mut cur_window = 0usize;
    let mut total_matches = 0_u64;

    loop {
        let n = cursor.decode_current_block(&mut doc_buf, &mut tf_buf);
        if n == 0 {
            break;
        }
        for &doc_id in &doc_buf[..n] {
            let win = (doc_id >> 10) as usize;
            while cur_window < win {
                if cur_window < out_masks.len() {
                    let live = &live_masks[cur_window];
                    let dst = &mut out_masks[cur_window];
                    for wi in 0..SELECTION_MASK_WORDS {
                        let v = term_masks[wi] & live[wi];
                        dst[wi] = v;
                        total_matches += u64::from(v.count_ones());
                    }
                }
                term_masks = [0_u64; SELECTION_MASK_WORDS];
                cur_window += 1;
            }
            let rel = (doc_id & 1023) as usize;
            term_masks[rel >> 6] |= 1_u64 << (rel & 63);
        }
    }

    while cur_window < out_masks.len() {
        let live = &live_masks[cur_window];
        let dst = &mut out_masks[cur_window];
        for wi in 0..SELECTION_MASK_WORDS {
            let v = term_masks[wi] & live[wi];
            dst[wi] = v;
            total_matches += u64::from(v.count_ones());
        }
        term_masks = [0_u64; SELECTION_MASK_WORDS];
        cur_window += 1;
    }

    total_matches
}

fn bench_density(density_pct: u32, seed: u64, live_masks: &[[u64; SELECTION_MASK_WORDS]]) -> f64 {
    let postings = generate_postings(density_pct, seed);
    let mut writer = PostingsSectionWriter::new();
    let meta_bp = writer.write_term(&postings, false).expect("write bp128");
    let bp_bytes = writer.len() - meta_bp.posting_offset as usize;
    let meta_dense = writer
        .write_term_dense_bitset(&postings, false)
        .expect("write dense");
    let dense_bytes = writer.len() - meta_dense.posting_offset as usize;
    let section = writer.finish();

    let reader = PostingsSectionReader::new(&section);
    let dense = reader.open_dense_bitset(meta_dense).expect("open dense");

    // Verify bit-for-bit parity across all 977 windows prior to timing.
    let mut dense_out = vec![[0_u64; SELECTION_MASK_WORDS]; NUM_WINDOWS];
    let mut bp_out = vec![[0_u64; SELECTION_MASK_WORDS]; NUM_WINDOWS];
    let mut dense_matches = 0_u64;
    for (w, live) in live_masks.iter().enumerate() {
        let mut mask = *live;
        dense_matches += u64::from(dense.intersect_window_1024((w as u32) * 1024, &mut mask));
        dense_out[w] = mask;
    }
    let mut bp_cur = reader.open_cursor(meta_bp).expect("open bp cursor");
    let bp_matches = bp128_intersect_all_windows(&mut bp_cur, live_masks, &mut bp_out);
    assert_eq!(bp_cur.error(), None);
    assert_eq!(dense_matches, bp_matches);
    assert_eq!(dense_out, bp_out);

    // Warmup & timed rounds for DenseBitsetReader::intersect_window_1024.
    let mut dense_samples = Vec::with_capacity(TIMED_ROUNDS);
    let mut scratch_out = vec![[0_u64; SELECTION_MASK_WORDS]; NUM_WINDOWS];
    for round in 0..(WARMUP_ROUNDS + TIMED_ROUNDS) {
        let start = Instant::now();
        let mut acc = 0_u64;
        for _ in 0..INNER_PASSES {
            for (w, live) in live_masks.iter().enumerate() {
                let mut mask = black_box(*live);
                acc += u64::from(dense.intersect_window_1024((w as u32) * 1024, &mut mask));
                scratch_out[w] = mask;
            }
            acc ^= black_box(scratch_out[NUM_WINDOWS - 1][0]);
        }
        let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0 / INNER_PASSES as f64;
        black_box(acc);
        if round >= WARMUP_ROUNDS {
            dense_samples.push(elapsed_ms);
        }
    }

    // Warmup & timed rounds for bulk SIMD-BP128 decode into 1024-doc masks.
    let mut bp_samples = Vec::with_capacity(TIMED_ROUNDS);
    for round in 0..(WARMUP_ROUNDS + TIMED_ROUNDS) {
        let start = Instant::now();
        let mut acc = 0_u64;
        for _ in 0..INNER_PASSES {
            let mut cur = reader.open_cursor(meta_bp).expect("open bp cursor");
            acc += bp128_intersect_all_windows(&mut cur, black_box(live_masks), &mut scratch_out);
            acc ^= black_box(scratch_out[NUM_WINDOWS - 1][0]);
        }
        let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0 / INNER_PASSES as f64;
        black_box(acc);
        if round >= WARMUP_ROUNDS {
            bp_samples.push(elapsed_ms);
        }
    }

    let dense_ms = median_ms(&mut dense_samples);
    let bp_ms = median_ms(&mut bp_samples);
    let speedup = bp_ms / dense_ms;
    let dense_ns_per_win = (dense_ms * 1_000_000.0) / NUM_WINDOWS as f64;
    let bp_ns_per_win = (bp_ms * 1_000_000.0) / NUM_WINDOWS as f64;

    println!(
        "=== density = {density_pct}% (doc_freq = {}, windows = {NUM_WINDOWS}) ===",
        postings.len()
    );
    println!("  SIMD-BP128 bytes:   {bp_bytes} B");
    println!(
        "  DENSE_BITSET bytes: {dense_bytes} B ({:.2}x size vs BP128)",
        dense_bytes as f64 / bp_bytes as f64
    );
    println!("  matched docs:       {dense_matches}");
    println!("  SIMD-BP128 median:  {bp_ms:.4} ms/pass ({bp_ns_per_win:.1} ns/window)");
    println!("  DENSE_BITSET med.:  {dense_ms:.4} ms/pass ({dense_ns_per_win:.1} ns/window)");
    println!("  speedup:            {speedup:.2}x");
    println!();

    assert!(
        speedup >= MIN_SPEEDUP,
        "density {density_pct}% speedup {speedup:.2}x fell below required {MIN_SPEEDUP:.2}x"
    );
    speedup
}

fn main() {
    println!("Quorix DENSE_BITSET vs SIMD-BP128 1024-doc SelectionMask Benchmark");
    println!(
        "  docs: {NUM_DOCS}, windows: {NUM_WINDOWS}, warmup: {WARMUP_ROUNDS}, timed: {TIMED_ROUNDS}, inner passes: {INNER_PASSES}"
    );
    println!();

    let live_masks = generate_live_masks(0xFEED_FACE_1234_5678);
    let s25 = bench_density(25, 0x2525_2525_0000_0001, &live_masks);
    let s50 = bench_density(50, 0x5050_5050_0000_0002, &live_masks);

    println!(
        "PASS: 25% speedup = {s25:.2}x, 50% speedup = {s50:.2}x (threshold >= {MIN_SPEEDUP:.2}x)"
    );
}
