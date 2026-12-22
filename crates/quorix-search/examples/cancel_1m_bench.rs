//! 1M-document `< 1 ms` cancellation latency acceptance benchmark.
//!
//! Builds a 1,000,000-document multi-segment shard (4 × 250,000 docs), launches an in-flight
//! search across the `search` CPU pool, triggers `CancellationToken::cancel()` from another thread
//! while the search is actively scanning, measures exact wall-clock abort latency from `cancel()`
//! to search return, and asserts latency `< 1 ms`.

#![deny(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use quorix_common::{
    CancellationToken, PoolConfig, QuorixError, SecurityContext, SegmentUlid, ThreadPoolRegistry,
    ThreadPoolRegistryConfig,
};
use quorix_index::{QsegReader, QsegSegmentReader, QsegWriter, SegmentReader};
use quorix_query::{AnalyzerRegistry, Query};
use quorix_search::{LocalSearchCoordinator, SearchRequest, SortSpec};

const NUM_SEGMENTS: usize = 4;
const DOCS_PER_SEGMENT: u32 = 250_000;
const MAX_CANCEL_LATENCY: Duration = Duration::from_millis(1);

fn build_segment(seed: u64, doc_count: u32) -> Arc<dyn SegmentReader> {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    let ulid = SegmentUlid::from_bytes(bytes);

    let qseg = QsegWriter::new(ulid, doc_count).expect("QsegWriter::new");
    let (raw, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("QsegReader::open_bytes"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg"))
}

fn main() {
    let shard: Vec<Arc<dyn SegmentReader>> = (0..NUM_SEGMENTS)
        .map(|i| build_segment((i + 1) as u64, DOCS_PER_SEGMENT))
        .collect();
    let total_docs = (NUM_SEGMENTS as u64) * u64::from(DOCS_PER_SEGMENT);
    println!("Built {NUM_SEGMENTS}-segment shard with {total_docs} documents.");

    let cfg = ThreadPoolRegistryConfig::default_for_cores(4)
        .with_search(PoolConfig::new(4, 64).expect("valid pool config"));
    let pools = Arc::new(ThreadPoolRegistry::new(cfg).expect("pool registry"));
    let coord = LocalSearchCoordinator::new(pools);
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    // Run 5 iterations and verify every single in-flight cancel aborts in < 1 ms.
    let mut max_seen = Duration::ZERO;
    for iter in 0..5 {
        let cancel = CancellationToken::new();
        let cancel_trigger = cancel.clone();
        let started = Arc::new(AtomicBool::new(false));
        let started_worker = Arc::clone(&started);
        let coord_worker = coord.clone();
        let shard_worker = shard.clone();
        let analyzers_worker = analyzers.clone();
        let sec_worker = sec.clone();

        let worker = thread::spawn(move || {
            let mut req = SearchRequest::new("bench", Query::match_all());
            // Use sorted multi-segment path so every 1024-doc window extracts sort keys across
            // all 4 segments concurrently on `PoolKind::Search` (giving a long active scan).
            req.sort = vec![SortSpec::doc_asc()];
            req.size = 100;
            started_worker.store(true, Ordering::Release);
            let res =
                coord_worker.search(&shard_worker, &req, &analyzers_worker, &sec_worker, cancel);
            (res, Instant::now())
        });

        while !started.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        // Let workers actively enter the 1024-doc window scan loop.
        thread::sleep(Duration::from_millis(2));

        let cancel_at = Instant::now();
        cancel_trigger.cancel();

        let (res, finished_at) = worker.join().expect("search thread panicked");
        let abort_latency = finished_at.saturating_duration_since(cancel_at);
        max_seen = max_seen.max(abort_latency);

        match res {
            Err(QuorixError::TaskCancelled { .. }) => {
                println!(
                    "iter {iter}: aborted with TaskCancelled in {:.2} us ({} ns)",
                    abort_latency.as_secs_f64() * 1_000_000.0,
                    abort_latency.as_nanos()
                );
            }
            other => {
                panic!("iter {iter}: expected Err(TaskCancelled), got {other:?}");
            }
        }

        assert!(
            abort_latency < MAX_CANCEL_LATENCY,
            "cancel abort latency {:.2} us exceeded 1000 us (< 1 ms) gate!",
            abort_latency.as_secs_f64() * 1_000_000.0
        );
    }

    println!(
        "PASS: 1M-doc cancellation max abort latency = {:.2} us (< 1000 us)",
        max_seen.as_secs_f64() * 1_000_000.0
    );
}
