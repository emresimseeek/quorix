//! Release micro-benchmark verifying 10 bit/key Split-Block Bloom FP rate and `<= 10 ns/probe`
//! latency.
//!
//! Run with:
//! `cargo run --release -p quorix-index --example bloom_bench`

#![deny(unsafe_code)]

use std::hint::black_box;
use std::time::Instant;

use quorix_common::{SimClock, SimRng};
use quorix_index::{
    BLOOM_BLOCK_BYTES, DEFAULT_BLOOM_BITS_PER_KEY, FLAKE_ID_ENCODED_LEN, FlakeIdGenerator,
    SplitBlockBloomBuilder, SplitBlockBloomView, hash_doc_id,
};

const NUM_KEYS: usize = 100_000;
const ROUNDS: usize = 50;
const WARMUP_ROUNDS: usize = 5;
const MAX_FP_RATE: f64 = 0.012;
const MAX_NS_PER_PROBE: f64 = 10.0;

fn generate_id_blob(seed: u64, initial_ms: u64, count: usize) -> String {
    let generator = FlakeIdGenerator::new(SimClock::new(initial_ms), SimRng::from_seed(seed));
    let mut blob = String::with_capacity(count * FLAKE_ID_ENCODED_LEN);
    for _ in 0..count {
        let buf = generator.next_id().encode_base64_url();
        let s = std::str::from_utf8(&buf).expect("base64url ASCII is always valid UTF-8");
        blob.push_str(s);
    }
    blob
}

fn align64_copy(src: &[u8]) -> (Vec<u8>, usize) {
    let mut backing = vec![0u8; src.len() + BLOOM_BLOCK_BYTES];
    let rem = backing.as_ptr().addr() % BLOOM_BLOCK_BYTES;
    let offset = (BLOOM_BLOCK_BYTES - rem) % BLOOM_BLOCK_BYTES;
    backing[offset..offset + src.len()].copy_from_slice(src);
    (backing, offset)
}

fn main() {
    let pos_blob = generate_id_blob(0x1111_2222_3333_4444, 1_700_000_000_000, NUM_KEYS);
    let neg_blob = generate_id_blob(0xAAAA_BBBB_CCCC_DDDD, 1_800_000_000_000, NUM_KEYS);

    let pos_keys: Vec<&str> = (0..NUM_KEYS)
        .map(|i| &pos_blob[i * FLAKE_ID_ENCODED_LEN..(i + 1) * FLAKE_ID_ENCODED_LEN])
        .collect();
    let neg_keys: Vec<&str> = (0..NUM_KEYS)
        .map(|i| &neg_blob[i * FLAKE_ID_ENCODED_LEN..(i + 1) * FLAKE_ID_ENCODED_LEN])
        .collect();
    let neg_hashes: Vec<u64> = neg_keys.iter().map(|k| hash_doc_id(k)).collect();

    let mut builder =
        SplitBlockBloomBuilder::with_expected_keys(NUM_KEYS, DEFAULT_BLOOM_BITS_PER_KEY);
    for &key in &pos_keys {
        builder.insert(key);
    }

    let raw = builder.to_block_bytes();
    let block_count = builder.block_count();
    let actual_bpk = (raw.len() * 8) as f64 / NUM_KEYS as f64;
    let (backing, offset) = align64_copy(&raw);
    let view = SplitBlockBloomView::from_bytes(
        &backing[offset..offset + raw.len()],
        DEFAULT_BLOOM_BITS_PER_KEY,
    )
    .expect("zero-copy view");
    assert_eq!(view.as_bytes().as_ptr().addr() % BLOOM_BLOCK_BYTES, 0);

    // Correctness & false-positive checks before timing.
    let mut false_negatives = 0usize;
    for &key in &pos_keys {
        if !view.might_contain(key) {
            false_negatives += 1;
        }
    }
    assert_eq!(false_negatives, 0, "unexpected false negatives");

    let mut false_positives = 0usize;
    for &key in &neg_keys {
        if view.might_contain(key) {
            false_positives += 1;
        }
    }
    let fp_rate = false_positives as f64 / NUM_KEYS as f64;
    assert!(
        fp_rate <= MAX_FP_RATE,
        "FP rate {fp_rate:.5} ({false_positives}/{NUM_KEYS}) exceeded {MAX_FP_RATE:.5}"
    );

    // Benchmark 1: pre-hashed `might_contain_hash(u64)`.
    for _ in 0..WARMUP_ROUNDS {
        let hashes = black_box(neg_hashes.as_slice());
        let view = black_box(view);
        let mut hits = 0usize;
        for &h in hashes {
            hits += usize::from(view.might_contain_hash(h));
        }
        black_box(hits);
    }
    let mut hash_samples = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let hashes = black_box(neg_hashes.as_slice());
        let view = black_box(view);
        let start = Instant::now();
        let mut hits = 0usize;
        for &h in hashes {
            hits += usize::from(view.might_contain_hash(h));
        }
        let elapsed = start.elapsed();
        black_box(hits);
        hash_samples.push(elapsed.as_nanos() as f64 / NUM_KEYS as f64);
    }
    hash_samples.sort_by(f64::total_cmp);
    let median_hash_ns = hash_samples[ROUNDS / 2];

    // Benchmark 2: full `might_contain(&str)` (XXH3-64 + single 64B cache-line Bloom probe).
    for _ in 0..WARMUP_ROUNDS {
        let keys = black_box(neg_keys.as_slice());
        let view = black_box(view);
        let mut hits = 0usize;
        for &key in keys {
            hits += usize::from(view.might_contain(key));
        }
        black_box(hits);
    }
    let mut str_samples = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let keys = black_box(neg_keys.as_slice());
        let view = black_box(view);
        let start = Instant::now();
        let mut hits = 0usize;
        for &key in keys {
            hits += usize::from(view.might_contain(key));
        }
        let elapsed = start.elapsed();
        black_box(hits);
        str_samples.push(elapsed.as_nanos() as f64 / NUM_KEYS as f64);
    }
    str_samples.sort_by(f64::total_cmp);
    let median_str_ns = str_samples[ROUNDS / 2];

    println!("Split-Block Bloom Benchmark (512-bit 8x u64 blocks, 64B aligned)");
    println!("  keys:                 {NUM_KEYS}");
    println!(
        "  blocks:               {block_count} ({} bytes)",
        raw.len()
    );
    println!("  bits/key (actual):    {actual_bpk:.4}");
    println!("  false negatives:      {false_negatives}");
    println!(
        "  false positives:      {false_positives}/{NUM_KEYS} ({:.4}%)",
        fp_rate * 100.0
    );
    println!("  might_contain_hash:   {median_hash_ns:.2} ns/probe (median of {ROUNDS} rounds)");
    println!("  might_contain(&str):  {median_str_ns:.2} ns/probe (median of {ROUNDS} rounds)");

    assert!(
        median_hash_ns <= MAX_NS_PER_PROBE,
        "might_contain_hash {median_hash_ns:.2} ns/probe exceeded {MAX_NS_PER_PROBE:.2} ns/probe"
    );
    assert!(
        median_str_ns <= MAX_NS_PER_PROBE,
        "might_contain(&str) {median_str_ns:.2} ns/probe exceeded {MAX_NS_PER_PROBE:.2} ns/probe"
    );
}
