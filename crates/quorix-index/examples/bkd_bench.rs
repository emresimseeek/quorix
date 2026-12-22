//! Release benchmark for 1D order-preserving BKD-Tree `CELL_INSIDE_QUERY` on 1,000,000 docs
//!.
//!
//! Run with:
//! `cargo run --release -p quorix-index --example bkd_bench`

#![deny(unsafe_code)]

use std::hint::black_box;
use std::ops::Bound;
use std::time::Instant;

use quorix_common::{
    BitsetView, FieldId, FixedBitset, QuorixRng, SELECTION_MASK_DOCS, SELECTION_MASK_WORDS, SimRng,
};
use quorix_index::{
    BkdRangeQuery, BkdSectionReader, BkdSectionWriter, decode_i64_key, encode_i64_key,
};

const NUM_DOCS: usize = 1_000_000;
const WARMUP_ROUNDS: usize = 3;
const TIMED_ROUNDS: usize = 11;
const MIN_SPEEDUP: f64 = 10.0;
const MAX_INNER_INDEX_RATIO: f64 = 0.005;
const WINDOW_BASE_DOC: u32 = 150_000;

struct ScenarioSpec {
    label: &'static str,
    lo_val: i64,
    hi_val: i64,
    use_key_decode_baseline: bool,
    window_base_doc: Option<u32>,
}

struct ScenarioOutcome {
    label: &'static str,
    bitset_speedup: f64,
    count_speedup: f64,
    window_speedup: Option<f64>,
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn brute_force_bitset_scan(keys: &[u64], lo: u64, hi: u64, out: &mut FixedBitset) -> u64 {
    let span = hi - lo;
    let mut matched = 0_u64;
    for (doc_id, &key) in keys.iter().enumerate() {
        if key.wrapping_sub(lo) <= span {
            out.set(doc_id as u32);
            matched += 1;
        }
    }
    matched
}

fn brute_force_count_scan(keys: &[u64], lo: u64, hi: u64) -> u64 {
    let span = hi - lo;
    let mut matched = 0_u64;
    for &key in keys {
        matched += u64::from(key.wrapping_sub(lo) <= span);
    }
    matched
}

fn brute_force_window_1024_scan(
    keys: &[u64],
    lo: u64,
    hi: u64,
    base_doc: u32,
    out_mask: &mut [u64; SELECTION_MASK_WORDS],
) -> u64 {
    let span = hi - lo;
    let base = u64::from(base_doc);
    let window_end = base + u64::from(SELECTION_MASK_DOCS);
    let mut matched = 0_u64;
    for (doc_id, &key) in keys.iter().enumerate() {
        if key.wrapping_sub(lo) <= span {
            let d = doc_id as u64;
            if d >= base && d < window_end {
                let rel = (d - base) as usize;
                out_mask[rel >> 6] |= 1_u64 << (rel & 63);
                matched += 1;
            }
        }
    }
    matched
}

fn key_decode_bitset_scan(
    raw_keys: &[[u8; 8]],
    lo_val: i64,
    hi_val: i64,
    out: &mut FixedBitset,
) -> u64 {
    let mut matched = 0_u64;
    for (doc_id, &key) in raw_keys.iter().enumerate() {
        let val = decode_i64_key(key);
        if val >= lo_val && val <= hi_val {
            out.set(doc_id as u32);
            matched += 1;
        }
    }
    matched
}

fn key_decode_count_scan(raw_keys: &[[u8; 8]], lo_val: i64, hi_val: i64) -> u64 {
    let mut matched = 0_u64;
    for &key in raw_keys {
        let val = decode_i64_key(key);
        matched += u64::from(val >= lo_val && val <= hi_val);
    }
    matched
}

fn run_workload(
    title: &str,
    points: &[(u32, i64)],
    scenarios: &[ScenarioSpec],
) -> Vec<ScenarioOutcome> {
    let field_id = FieldId::new(1);
    let mut encoded_u64 = Vec::with_capacity(points.len());
    let mut raw_keys = Vec::with_capacity(points.len());
    for &(_, val) in points {
        let bytes = encode_i64_key(val);
        encoded_u64.push(u64::from_be_bytes(bytes));
        raw_keys.push(bytes);
    }

    let build_start = Instant::now();
    let mut writer = BkdSectionWriter::new();
    writer.add_i64_field(field_id, points).expect("add field");
    let section_bytes = writer.finish().expect("finish section");
    let build_ms = build_start.elapsed().as_secs_f64() * 1_000.0;

    let section = BkdSectionReader::open(&section_bytes).expect("open section");
    let reader = section
        .field(field_id)
        .expect("verify field")
        .expect("field present");
    let inner_ratio = reader.inner_index_ratio();

    println!("=== {title} ===");
    println!("  docs:               {}", points.len());
    println!("  leaves:             {}", reader.leaf_count());
    println!("  inner bytes:        {}", reader.inner_len());
    println!("  leaves bytes:       {}", reader.leaves_len());
    println!(
        "  inner_index_ratio:  {inner_ratio:.6} ({:.4}%)",
        inner_ratio * 100.0
    );
    println!("  build time:         {build_ms:.2} ms");
    println!();

    assert!(
        inner_ratio < MAX_INNER_INDEX_RATIO,
        "{title}: inner_index_ratio {inner_ratio:.6} exceeded {MAX_INNER_INDEX_RATIO:.6}"
    );

    let mut outcomes = Vec::with_capacity(scenarios.len());

    for spec in scenarios {
        let query =
            BkdRangeQuery::from_i64(Bound::Included(spec.lo_val), Bound::Included(spec.hi_val));
        let (lo_u64, hi_u64) = query.to_inclusive_u64().expect("non-empty range");

        // Correctness checks before timing.
        let mut expected_bs = FixedBitset::new_empty(points.len() as u32);
        let expected_count = if spec.use_key_decode_baseline {
            key_decode_bitset_scan(&raw_keys, spec.lo_val, spec.hi_val, &mut expected_bs)
        } else {
            brute_force_bitset_scan(&encoded_u64, lo_u64, hi_u64, &mut expected_bs)
        };
        let mut bkd_bs = FixedBitset::new_empty(points.len() as u32);
        let stats = reader
            .intersect_range_bitset(&query, &mut bkd_bs)
            .expect("bkd bitset");
        assert_eq!(
            bkd_bs, expected_bs,
            "bitset mismatch in {title} / {}",
            spec.label
        );
        assert_eq!(stats.docs_matched, expected_count);
        assert!(stats.leaves_crossed <= 2);

        let (bkd_count, count_stats) = reader.count_range_with_stats(&query).expect("bkd count");
        assert_eq!(bkd_count, expected_count);
        assert!(count_stats.leaves_crossed <= 2);

        if let Some(base_doc) = spec.window_base_doc {
            let mut expected_mask = [0_u64; SELECTION_MASK_WORDS];
            let expected_win = brute_force_window_1024_scan(
                &encoded_u64,
                lo_u64,
                hi_u64,
                base_doc,
                &mut expected_mask,
            );
            let mut bkd_mask = [0_u64; SELECTION_MASK_WORDS];
            let win_stats = reader
                .intersect_range_window_1024(&query, base_doc, &mut bkd_mask)
                .expect("bkd window");
            assert_eq!(bkd_mask, expected_mask);
            assert_eq!(win_stats.docs_matched, expected_win);
            assert!(win_stats.leaves_crossed <= 2);
        }

        // Warmup.
        for _ in 0..WARMUP_ROUNDS {
            let mut bs = FixedBitset::new_empty(points.len() as u32);
            black_box(
                reader
                    .intersect_range_bitset(black_box(&query), &mut bs)
                    .expect("warmup bkd bitset"),
            );
            if spec.use_key_decode_baseline {
                black_box(key_decode_bitset_scan(
                    black_box(&raw_keys),
                    black_box(spec.lo_val),
                    black_box(spec.hi_val),
                    &mut bs,
                ));
                black_box(key_decode_count_scan(
                    black_box(&raw_keys),
                    black_box(spec.lo_val),
                    black_box(spec.hi_val),
                ));
            } else {
                black_box(brute_force_bitset_scan(
                    black_box(&encoded_u64),
                    black_box(lo_u64),
                    black_box(hi_u64),
                    &mut bs,
                ));
                black_box(brute_force_count_scan(
                    black_box(&encoded_u64),
                    black_box(lo_u64),
                    black_box(hi_u64),
                ));
            }
            black_box(
                reader
                    .count_range_with_stats(black_box(&query))
                    .expect("warmup bkd count"),
            );
            if let Some(base_doc) = spec.window_base_doc {
                let mut mask = [0_u64; SELECTION_MASK_WORDS];
                black_box(
                    reader
                        .intersect_range_window_1024(
                            black_box(&query),
                            black_box(base_doc),
                            &mut mask,
                        )
                        .expect("warmup bkd window"),
                );
                let mut mask2 = [0_u64; SELECTION_MASK_WORDS];
                black_box(brute_force_window_1024_scan(
                    black_box(&encoded_u64),
                    black_box(lo_u64),
                    black_box(hi_u64),
                    black_box(base_doc),
                    &mut mask2,
                ));
            }
        }

        // Timed: intersect_range_bitset
        let mut bkd_bs_ms = Vec::with_capacity(TIMED_ROUNDS);
        let mut scan_bs_ms = Vec::with_capacity(TIMED_ROUNDS);
        for _ in 0..TIMED_ROUNDS {
            let mut bs = FixedBitset::new_empty(points.len() as u32);
            let t0 = Instant::now();
            let s = reader
                .intersect_range_bitset(black_box(&query), &mut bs)
                .expect("bkd bitset");
            bkd_bs_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
            black_box((s.docs_matched, bs.count_ones()));

            let mut bs2 = FixedBitset::new_empty(points.len() as u32);
            let t1 = Instant::now();
            let c = if spec.use_key_decode_baseline {
                key_decode_bitset_scan(
                    black_box(&raw_keys),
                    black_box(spec.lo_val),
                    black_box(spec.hi_val),
                    &mut bs2,
                )
            } else {
                brute_force_bitset_scan(
                    black_box(&encoded_u64),
                    black_box(lo_u64),
                    black_box(hi_u64),
                    &mut bs2,
                )
            };
            scan_bs_ms.push(t1.elapsed().as_secs_f64() * 1_000.0);
            black_box((c, bs2.count_ones()));
        }

        // Timed: count_range_with_stats
        let mut bkd_cnt_ms = Vec::with_capacity(TIMED_ROUNDS);
        let mut scan_cnt_ms = Vec::with_capacity(TIMED_ROUNDS);
        for _ in 0..TIMED_ROUNDS {
            let t0 = Instant::now();
            let (c, s) = reader
                .count_range_with_stats(black_box(&query))
                .expect("bkd count");
            bkd_cnt_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
            black_box((c, s.leaves_visited));

            let t1 = Instant::now();
            let c2 = if spec.use_key_decode_baseline {
                key_decode_count_scan(
                    black_box(&raw_keys),
                    black_box(spec.lo_val),
                    black_box(spec.hi_val),
                )
            } else {
                brute_force_count_scan(
                    black_box(&encoded_u64),
                    black_box(lo_u64),
                    black_box(hi_u64),
                )
            };
            scan_cnt_ms.push(t1.elapsed().as_secs_f64() * 1_000.0);
            black_box(c2);
        }

        // Optional timed: intersect_range_window_1024
        let mut window_line = None;
        let mut window_speedup = None;
        if let Some(base_doc) = spec.window_base_doc {
            let mut bkd_win_ms = Vec::with_capacity(TIMED_ROUNDS);
            let mut scan_win_ms = Vec::with_capacity(TIMED_ROUNDS);
            let mut win_stats_last = stats;
            for _ in 0..TIMED_ROUNDS {
                let mut mask = [0_u64; SELECTION_MASK_WORDS];
                let t0 = Instant::now();
                let s = reader
                    .intersect_range_window_1024(black_box(&query), black_box(base_doc), &mut mask)
                    .expect("bkd window");
                bkd_win_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
                win_stats_last = s;
                black_box((s.docs_matched, mask[0]));

                let mut mask2 = [0_u64; SELECTION_MASK_WORDS];
                let t1 = Instant::now();
                let c = brute_force_window_1024_scan(
                    black_box(&encoded_u64),
                    black_box(lo_u64),
                    black_box(hi_u64),
                    black_box(base_doc),
                    &mut mask2,
                );
                scan_win_ms.push(t1.elapsed().as_secs_f64() * 1_000.0);
                black_box((c, mask2[0]));
            }
            let bkd_win_med = median_ms(&mut bkd_win_ms);
            let scan_win_med = median_ms(&mut scan_win_ms);
            let sp = scan_win_med / bkd_win_med;
            window_speedup = Some(sp);
            window_line = Some(format!(
                "  window_1024@{base_doc}: BKD {bkd_win_med:.4} ms vs linear scan {scan_win_med:.3} ms -> {sp:.1}x speedup (leaves_visited={} inside={} crossed={} docs_matched={})",
                win_stats_last.leaves_visited,
                win_stats_last.leaves_inside,
                win_stats_last.leaves_crossed,
                win_stats_last.docs_matched
            ));
        }

        let bkd_bs_med = median_ms(&mut bkd_bs_ms);
        let scan_bs_med = median_ms(&mut scan_bs_ms);
        let bs_speedup = scan_bs_med / bkd_bs_med;

        let bkd_cnt_med = median_ms(&mut bkd_cnt_ms);
        let scan_cnt_med = median_ms(&mut scan_cnt_ms);
        let cnt_speedup = scan_cnt_med / bkd_cnt_med;

        let baseline_name = if spec.use_key_decode_baseline {
            "key-decode scan"
        } else {
            "linear scan"
        };

        println!("Scenario: {} (baseline: {baseline_name})", spec.label);
        println!(
            "  leaves_visited={} leaves_inside={} leaves_crossed={} points_compared={} docs_matched={}",
            stats.leaves_visited,
            stats.leaves_inside,
            stats.leaves_crossed,
            stats.points_compared,
            stats.docs_matched
        );
        println!(
            "  intersect_bitset:   BKD {bkd_bs_med:.3} ms vs {baseline_name} {scan_bs_med:.3} ms -> {bs_speedup:.2}x speedup"
        );
        println!(
            "  count_range:        BKD {bkd_cnt_med:.4} ms vs {baseline_name} {scan_cnt_med:.3} ms -> {cnt_speedup:.1}x speedup"
        );
        if let Some(line) = window_line {
            println!("{line}");
        }
        println!();

        outcomes.push(ScenarioOutcome {
            label: spec.label,
            bitset_speedup: bs_speedup,
            count_speedup: cnt_speedup,
            window_speedup,
        });
    }

    outcomes
}

fn main() {
    println!("1D BKD-Tree Benchmark\n");

    // Workload 1: Realistic 1M-doc @timestamp time-series with +-4096-doc ingestion jitter.
    let mut ts_rng = SimRng::from_seed(0x715E_5EED_1870_0001);
    let step: i64 = 1_000_000_000_000;
    let jitter_span: u64 = 8_192_000_000_000_001;
    let jitter_half: i64 = 4_096_000_000_000_000;
    let mut ts_points = Vec::with_capacity(NUM_DOCS);
    for doc_id in 0..NUM_DOCS as u32 {
        let jitter = (ts_rng.next_u64() % jitter_span) as i64 - jitter_half;
        let val = i64::from(doc_id) * step + jitter;
        ts_points.push((doc_id, val));
    }
    let ts_scenarios = [
        ScenarioSpec {
            label: "10% selectivity",
            lo_val: 100_000 * step,
            hi_val: 200_000 * step,
            use_key_decode_baseline: false,
            window_base_doc: Some(WINDOW_BASE_DOC),
        },
        ScenarioSpec {
            label: "80% selectivity",
            lo_val: 100_000 * step,
            hi_val: 900_000 * step,
            use_key_decode_baseline: true,
            window_base_doc: None,
        },
    ];
    let ts_outcomes = run_workload(
        "Workload 1: Time-Series @timestamp (+-4096-doc jitter)",
        &ts_points,
        &ts_scenarios,
    );

    // Workload 2: Uniform random 1M-doc i64 (uncorrelated adversarial scatter).
    let mut rand_rng = SimRng::from_seed(0xBEEF_CAFE_1870_0001);
    let domain: u64 = 1_000_000_000_000;
    let mut rand_points = Vec::with_capacity(NUM_DOCS);
    for doc_id in 0..NUM_DOCS as u32 {
        let val = (rand_rng.next_u64() % domain) as i64;
        rand_points.push((doc_id, val));
    }
    let rand_scenarios = [
        ScenarioSpec {
            label: "1% selectivity",
            lo_val: 100_000_000_000_i64,
            hi_val: 110_000_000_000_i64,
            use_key_decode_baseline: false,
            window_base_doc: None,
        },
        ScenarioSpec {
            label: "10% selectivity",
            lo_val: 100_000_000_000_i64,
            hi_val: 200_000_000_000_i64,
            use_key_decode_baseline: false,
            window_base_doc: None,
        },
        ScenarioSpec {
            label: "80% selectivity",
            lo_val: 100_000_000_000_i64,
            hi_val: 900_000_000_000_i64,
            use_key_decode_baseline: true,
            window_base_doc: None,
        },
    ];
    let rand_outcomes = run_workload(
        "Workload 2: Uniform Random i64 (adversarial scatter)",
        &rand_points,
        &rand_scenarios,
    );

    for outcome in ts_outcomes.iter().chain(rand_outcomes.iter()) {
        assert!(
            outcome.count_speedup >= MIN_SPEEDUP,
            "count_range speedup {:.1}x < {MIN_SPEEDUP:.1}x for {}",
            outcome.count_speedup,
            outcome.label
        );
    }

    let ts_window_speedup = ts_outcomes[0]
        .window_speedup
        .expect("Workload 1 10% window_1024 speedup");
    assert!(
        ts_window_speedup >= MIN_SPEEDUP,
        "Workload 1 10% window_1024 speedup {ts_window_speedup:.1}x < {MIN_SPEEDUP:.1}x"
    );

    let rand_one_pct_bitset_speedup = rand_outcomes[0].bitset_speedup;
    assert!(
        rand_one_pct_bitset_speedup >= MIN_SPEEDUP,
        "Workload 2 1% intersect_range_bitset speedup {rand_one_pct_bitset_speedup:.2}x < {MIN_SPEEDUP:.1}x"
    );
}
