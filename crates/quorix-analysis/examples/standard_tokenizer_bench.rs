//! Single-core throughput benchmark for [`StandardTokenizer`].
//!
//! Run in release mode:
//! `CARGO_BUILD_JOBS=3 CARGO_INCREMENTAL=0 cargo run --release -p quorix-analysis --example standard_tokenizer_bench`

use std::hint::black_box;
use std::time::Instant;

use quorix_analysis::{
    AnalysisScratch, Analyzer, ResettableTokenStream, StandardTokenizer, TokenStream,
};

const TARGET_BYTES: usize = 64 * 1024 * 1024;
const CORPUS_BYTES: usize = 1024 * 1024;

fn build_corpus(chunks: &[&str]) -> String {
    let mut out = String::with_capacity(CORPUS_BYTES + 1024);
    let mut idx = 0usize;
    while out.len() < CORPUS_BYTES {
        out.push_str(chunks[idx % chunks.len()]);
        out.push('\n');
        idx += 1;
    }
    out
}

fn bench_direct(name: &str, corpus: &str) -> (f64, f64) {
    let tokenizer = StandardTokenizer::new();
    let rounds = (TARGET_BYTES / corpus.len()).max(1);
    let mut stream = tokenizer.stream(corpus);

    // Warmup.
    for _ in 0..4 {
        stream.reset(corpus);
        while let Some(tok) = stream.next_token() {
            black_box(tok.text);
        }
    }

    let start = Instant::now();
    let mut total_tokens = 0u64;
    let mut checksum = 0u64;
    for _ in 0..rounds {
        stream.reset(corpus);
        while let Some(tok) = stream.next_token() {
            total_tokens += 1;
            checksum = checksum.wrapping_add(u64::from(tok.end_utf16));
            black_box(tok.text);
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    black_box(checksum);

    let total_bytes = (corpus.len() * rounds) as f64;
    let mb_per_sec = (total_bytes / (1024.0 * 1024.0)) / elapsed;
    let mtok_per_sec = (total_tokens as f64 / 1_000_000.0) / elapsed;
    println!(
        "{name:32} | {mb_per_sec:7.1} MB/s | {mtok_per_sec:6.2} M tok/s | {:.3}s ({rounds} rounds)",
        elapsed
    );
    (mb_per_sec, mtok_per_sec)
}

fn bench_pipeline(name: &str, corpus: &str) -> (f64, f64) {
    let analyzer = Analyzer::from_tokenizer(StandardTokenizer::new());
    let mut scratch = AnalysisScratch::new();
    let rounds = (TARGET_BYTES / corpus.len()).max(1);

    // Warmup.
    for _ in 0..4 {
        let mut pipe = analyzer.pipeline(corpus, &mut scratch);
        while let Some(tok) = pipe.next_token() {
            black_box(tok.text);
        }
    }

    let start = Instant::now();
    let mut total_tokens = 0u64;
    let mut checksum = 0u64;
    for _ in 0..rounds {
        let mut pipe = analyzer.pipeline(corpus, &mut scratch);
        while let Some(tok) = pipe.next_token() {
            total_tokens += 1;
            checksum = checksum.wrapping_add(u64::from(tok.end_utf16));
            black_box(tok.text);
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    black_box(checksum);

    let total_bytes = (corpus.len() * rounds) as f64;
    let mb_per_sec = (total_bytes / (1024.0 * 1024.0)) / elapsed;
    let mtok_per_sec = (total_tokens as f64 / 1_000_000.0) / elapsed;
    println!(
        "{name:32} | {mb_per_sec:7.1} MB/s | {mtok_per_sec:6.2} M tok/s | {:.3}s ({rounds} rounds)",
        elapsed
    );
    (mb_per_sec, mtok_per_sec)
}

fn main() {
    let english = build_corpus(&[
        "Quorix is a high-performance search engine written from scratch in Rust with zero JVM overhead and predictable tail latency.",
        "Users don't want slow queries; they expect version 3.10.1 parity, exact BM25 scoring, and sub-millisecond indexing at 192.168.1.42.",
        "Check https://opensearch.org/docs/latest/analyzers/standard/ or email search-team@quorix.io for deployment guides and benchmarks.",
        "Throughput matters for bulk ingestion pipelines handling 5000000 documents per minute across multi-core NVMe clusters.",
        "Identifiers like R2D2, B2B, shard_01, and commit_gen_42 stay intact under Lucene UAX29 word break rules.",
    ]);

    let mixed_english_utf8 = build_corpus(&[
        "Quorix is a high-performance search engine written from scratch in Rust with zero JVM overhead and predictable tail latency.",
        "Users don't want slow queries; they expect version 3.10.1 parity, exact BM25 scoring, and sub-millisecond indexing at 192.168.1.42.",
        "Check https://opensearch.org/docs/latest/analyzers/standard/ or email search-team@quorix.io for deployment guides and benchmarks.",
        "Throughput matters for bulk ingestion pipelines handling 5000000 documents per minute across multi-core NVMe clusters.",
        "Identifiers like R2D2, B2B, shard_01, and commit_gen_42 stay intact under Lucene UAX29 word break rules.",
        "Distributed replicas synchronize segments cleanly while keeping caches warm and heap allocations strictly zero in steady state.",
        "İstanbul'un hava durumu çok güzel; Türkiye'nin arama motoru 🚀 東京タワー 日本語ひらがなカタカナ 한국어 การงาน الفيلم שלום.",
    ]);

    let utf8_heavy = build_corpus(&[
        "İstanbul'da hava çok güzel, sıcaklık 23,5°C ve ılgaz şğöüç Türkçe arama motoru.",
        "الفيلم الوثائقي الأول عن ويكيبيديا يسمى الحقيقة بالأرقام Truth in Numbers 2008.",
        "שלום עולם צה\"ל 2026 ואני קורא טקסט בעברית עם ניקוד.",
        "東京タワー 日本語ひらがなカタカナ 我是中国人 한국어 안녕하세요 한글입니다.",
        "การที่ได้ต้องแสดงว่างานดี แล้วเธอจะไปไหน ๑๒๓๔ ສາທາລະນະລັດ ປະຊາທິປະໄຕ.",
        "Release 🚀 👨‍👩‍👧‍👦 🇹🇷 👍🏽 #️⃣ 🏴󠁧󠁢󠁥󠁮󠁧󠁿 poo💩poo 💩中國💩 ©2026 Quorix™.",
    ]);

    println!("Benchmarking StandardTokenizer (single-core, >= 64 MiB per corpus):");
    let _ = bench_direct("direct: pure English ASCII", &english);
    let (mixed_mb_s, _) = bench_direct("direct: mixed English/UTF-8", &mixed_english_utf8);
    let _ = bench_direct("direct: UTF-8 heavy", &utf8_heavy);
    let (pipe_mixed_mb_s, _) = bench_pipeline("pipeline: mixed English/UTF-8", &mixed_english_utf8);

    #[cfg(not(debug_assertions))]
    {
        assert!(
            mixed_mb_s >= 200.0,
            "direct mixed English/UTF-8 throughput {mixed_mb_s:.1} MB/s < 200.0 MB/s"
        );
        assert!(
            pipe_mixed_mb_s >= 200.0,
            "pipeline mixed English/UTF-8 throughput {pipe_mixed_mb_s:.1} MB/s < 200.0 MB/s"
        );
    }
    #[cfg(debug_assertions)]
    {
        let _ = (mixed_mb_s, pipe_mixed_mb_s);
    }
}
