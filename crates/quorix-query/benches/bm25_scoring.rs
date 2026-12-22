//! Baseline Criterion benchmark for Lucene 10 shard-level SIMD BM25 1024-doc micro-batch scoring.

#![deny(unsafe_code)]

use std::hint::black_box;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use quorix_query::{
    Bm25Params, Bm25Scorer, MICRO_BATCH_DOCS, ScoreBuffer, ShardFieldStats, TermBm25Stats,
};

fn bench_lucene10_bm25_scoring(c: &mut Criterion) {
    let field_stats = ShardFieldStats {
        doc_count: 100_000,
        sum_total_term_freq: 2_400_000,
    };
    let term_stats = TermBm25Stats {
        field: field_stats,
        doc_freq: 4_200,
        boost: 1.0,
    };
    let scorer = Bm25Scorer::new(Bm25Params::default(), term_stats).expect("bm25 scorer");

    let mut norms = [0u8; MICRO_BATCH_DOCS];
    let mut tfs = [0u32; MICRO_BATCH_DOCS];
    for i in 0..MICRO_BATCH_DOCS {
        norms[i] = ((i * 7 + 13) % 256) as u8;
        tfs[i] = ((i * 5) % 16 + 1) as u32;
    }
    let mut scores = ScoreBuffer::new();

    let mut group = c.benchmark_group("lucene10_bm25_scoring");
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(2));
    group.sample_size(30);

    group.bench_function("score_dense_1024_simd", |b| {
        b.iter(|| {
            scorer.score_dense_1024(black_box(&norms), black_box(&tfs), black_box(&mut scores));
            black_box(scores.as_slice()[0] + scores.as_slice()[MICRO_BATCH_DOCS - 1])
        });
    });

    group.finish();
}

criterion_group!(benches, bench_lucene10_bm25_scoring);
criterion_main!(benches);
