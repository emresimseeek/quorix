//! aggregation hot-path Criterion benchmarks.

use std::fmt::Write as _;
use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use quorix_agg::{
    CalendarInterval, HllPlusPlus, SortedTermStream, TermsAggSpec, floor_calendar_ms,
    resolve_time_zone, simd_sum_min_max_f64, streaming_kway_merge_streams,
};
use quorix_common::QuorixResult;

struct BenchStream {
    cur: u64,
    end: u64,
    step: u64,
}

impl SortedTermStream for BenchStream {
    fn next_term(&mut self, out_term: &mut Vec<u8>) -> QuorixResult<Option<u64>> {
        if self.cur >= self.end {
            return Ok(None);
        }
        out_term.clear();
        let mut s = String::with_capacity(9);
        let _ = write!(s, "t{cur:08}", cur = self.cur);
        out_term.extend_from_slice(s.as_bytes());
        let count = (self.cur % 17) + 1;
        self.cur += self.step;
        Ok(Some(count))
    }
}

fn bench_aggs(c: &mut Criterion) {
    c.bench_function("agg_kway_terms_10k/merge_4_segments", |b| {
        b.iter(|| {
            let mut streams = vec![
                BenchStream {
                    cur: 0,
                    end: 10_000,
                    step: 4,
                },
                BenchStream {
                    cur: 1,
                    end: 10_000,
                    step: 4,
                },
                BenchStream {
                    cur: 2,
                    end: 10_000,
                    step: 4,
                },
                BenchStream {
                    cur: 3,
                    end: 10_000,
                    step: 4,
                },
            ];
            let mut spec = TermsAggSpec::new("k");
            spec.size = 10;
            black_box(streaming_kway_merge_streams(&mut streams, &spec, true).expect("merge"))
        });
    });

    let values: Vec<f64> = (0..1024).map(|i| (i as f64) * 1.25).collect();
    c.bench_function("agg_simd_stats_1024/sum_min_max_f64", |b| {
        b.iter(|| black_box(simd_sum_min_max_f64(black_box(&values))));
    });

    c.bench_function("agg_hllpp_10k/insert_and_estimate", |b| {
        b.iter(|| {
            let mut hll = HllPlusPlus::new(3_000);
            for i in 0..10_000_u64 {
                hll.insert_bytes(&i.to_le_bytes());
            }
            black_box(hll.estimate())
        });
    });

    c.bench_function("agg_date_histogram/floor_calendar_month_utc", |b| {
        let base_ms = 1_766_188_800_000_i64;
        let tz = resolve_time_zone(None).expect("utc tz");
        b.iter(|| {
            let mut acc = 0_i64;
            for i in 0..1024_i64 {
                acc = acc.wrapping_add(
                    floor_calendar_ms(base_ms + i * 3_600_000, CalendarInterval::Month, &tz)
                        .expect("floor"),
                );
            }
            black_box(acc)
        });
    });
}

criterion_group!(benches, bench_aggs);
criterion_main!(benches);
