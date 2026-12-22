//! Single-core throughput benchmark for dense SIMD fixed-interval `date_histogram` bucketing
//! on 10,000,000 timestamp values.
//!
//! Run with:
//! ```zsh
//! cargo run --release -p quorix-agg --example date_histogram_10m_bench
//! ```

use std::hint::black_box;
use std::time::Instant;

use quorix_agg::dense_bucket_timestamps_i64;

const NUM_DOCS: usize = 10_000_000;
const INTERVAL_MS: i64 = 3_600_000; // 1 hour
const NUM_BUCKETS: usize = 24 * 365; // 1 year of hourly buckets (8,760 buckets, fits L2/L1)
const ORIGIN_MS: i64 = 1_735_689_600_000; // 2025-01-01T00:00:00Z

fn main() {
    let span_ms = (NUM_BUCKETS as i64) * INTERVAL_MS;
    let mut timestamps = Vec::with_capacity(NUM_DOCS);
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    for _ in 0..NUM_DOCS {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let offset = ((state >> 16) as i64).rem_euclid(span_ms);
        timestamps.push(ORIGIN_MS + offset);
    }

    let mut counts = vec![0_u64; NUM_BUCKETS];

    // Warmup pass.
    let _ = dense_bucket_timestamps_i64(
        black_box(&timestamps[..100_000]),
        ORIGIN_MS,
        INTERVAL_MS,
        &mut counts,
    );
    counts.fill(0);

    // Timed single-core pass over 10,000,000 documents.
    let start = Instant::now();
    let counted =
        dense_bucket_timestamps_i64(black_box(&timestamps), ORIGIN_MS, INTERVAL_MS, &mut counts);
    let elapsed = start.elapsed();

    let total: u64 = counts.iter().sum();
    assert_eq!(counted, NUM_DOCS as u64);
    assert_eq!(total, NUM_DOCS as u64);

    let secs = elapsed.as_secs_f64();
    let mdocs_per_sec = (NUM_DOCS as f64 / secs) / 1_000_000.0;

    println!(
        "date_histogram dense SIMD (10M docs, {NUM_BUCKETS} hourly buckets): {:.2} ms ({mdocs_per_sec:.2} Mdocs/sec single-core)",
        secs * 1000.0
    );

    assert!(
        mdocs_per_sec >= 50.0,
        "expected >= 50 Mdocs/sec single-core in --release, got {mdocs_per_sec:.2} Mdocs/sec"
    );
}
