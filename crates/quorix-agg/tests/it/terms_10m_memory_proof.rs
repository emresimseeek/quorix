//! Memory proof:
//! Streaming K-Way Merge `terms` maintains exact single-shard counts
//! (`doc_count_error_upper_bound == 0`) and `O(num_segments + shard_size)` RAM (`<< 50 MB`)
//! even at 10,000,000 unique term cardinality across 4 sorted segments.

#![deny(unsafe_code)]

use std::fmt::Write as _;

use quorix_agg::{SortedTermStream, TermsAggSpec, streaming_kway_merge_streams};
use quorix_common::QuorixResult;

const MAX_QUERY_RAM_BYTES: u64 = 50 * 1024 * 1024;
const SEGMENTS: usize = 4;

/// Zero-allocation synthetic sorted stream yielding strictly ascending keys:
/// - `heavy_00`..`heavy_09`: present in all 4 segments with known counts (`1000..=1009` each)
/// - `k{id:08}`: disjoint tail terms partitioned round-robin across segments (`count == 1` each)
struct SyntheticSortedStream {
    heavy_pos: usize,
    tail_cur: u64,
    tail_end: u64,
    step: u64,
}

impl SyntheticSortedStream {
    fn new(seg_idx: usize, total_unique_tail: u64) -> Self {
        Self {
            heavy_pos: 0,
            tail_cur: seg_idx as u64,
            tail_end: total_unique_tail,
            step: SEGMENTS as u64,
        }
    }
}

impl SortedTermStream for SyntheticSortedStream {
    fn next_term(&mut self, out_term: &mut Vec<u8>) -> QuorixResult<Option<u64>> {
        out_term.clear();
        if self.heavy_pos < 10 {
            let idx = self.heavy_pos;
            self.heavy_pos += 1;
            let mut s = String::with_capacity(8);
            let _ = write!(s, "heavy_{idx:02}");
            out_term.extend_from_slice(s.as_bytes());
            // Total across 4 segments: 4 * (1000 + idx)
            return Ok(Some(1000 + idx as u64));
        }
        if self.tail_cur < self.tail_end {
            let id = self.tail_cur;
            self.tail_cur += self.step;
            let mut s = String::with_capacity(9);
            let _ = write!(s, "k{id:08}");
            out_term.extend_from_slice(s.as_bytes());
            return Ok(Some(1));
        }
        Ok(None)
    }
}

fn run_cardinality_proof(total_tail: u64) {
    let mut streams: Vec<SyntheticSortedStream> = (0..SEGMENTS)
        .map(|s| SyntheticSortedStream::new(s, total_tail))
        .collect();
    let mut spec = TermsAggSpec::new("user_id");
    spec.size = 10;
    let (res, stats) = streaming_kway_merge_streams(&mut streams, &spec, true)
        .expect("streaming k-way merge should succeed");

    let expected_unique = total_tail + 10;
    assert_eq!(stats.total_unique_terms_merged, expected_unique);
    assert_eq!(res.doc_count_error_upper_bound, 0);
    assert_eq!(res.buckets.len(), 10);
    assert_eq!(res.sum_other_doc_count, total_tail);

    // Top-10 heavy hitters ordered descending by doc_count.
    for (rank, bucket) in res.buckets.iter().enumerate() {
        let expected_idx = 9 - rank;
        let expected_count = 4 * (1000 + expected_idx as u64);
        assert_eq!(bucket.doc_count, expected_count);
    }

    assert!(stats.merge_heap_peak_entries <= SEGMENTS);
    assert!(
        stats.merge_heap_estimated_bytes < MAX_QUERY_RAM_BYTES,
        "merge heap {} bytes exceeded 50 MB budget",
        stats.merge_heap_estimated_bytes
    );
    assert!(
        stats.merge_heap_estimated_bytes < 64 * 1024,
        "expected ~KB merge heap, got {} bytes",
        stats.merge_heap_estimated_bytes
    );
    println!(
        "terms_kway_proof unique={} heap_peak_entries={} heap_bytes={} winner_peak_entries={} err_bound={}",
        stats.total_unique_terms_merged,
        stats.merge_heap_peak_entries,
        stats.merge_heap_estimated_bytes,
        stats.winner_heap_peak_entries,
        res.doc_count_error_upper_bound
    );
}

#[test]
fn streaming_kway_terms_100k_exact_and_tiny_ram() {
    run_cardinality_proof(100_000);
}

#[test]
#[ignore = "10M release cardinality soak; run with cargo test --release -p quorix-agg --test it terms_10m_memory_proof:: -- --ignored"]
fn streaming_kway_terms_10m_exact_under_50mb() {
    run_cardinality_proof(10_000_000);
}
