//! Integration tests for Section 10 `ID_PRIMARY_INDEX`, SIMD Split-Block Bloom Filter,
//! striped `docIdLock`, and `FlakeId` auto-ID fast-path.

#![deny(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;

use quorix_common::{PrimaryTerm, QuorixError, QuorixRng, SegmentUlid, SeqNo, SimClock, SimRng};
use quorix_index::{
    BLOOM_BLOCK_BYTES, DEFAULT_BLOOM_BITS_PER_KEY, DocIdLockTable, DocumentId,
    FLAKE_ID_ENCODED_LEN, FlakeId, FlakeIdGenerator, IdEntry, IdIndexError, IdPrimaryIndexReader,
    IdPrimaryIndexWriter, IdWritePath, QsegReader, QsegWriter, SectionKind, SplitBlockBloomBuilder,
    SplitBlockBloomView,
};
use quorix_storage::MmapSlice;

fn make_ulid(seed: u8) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    for (i, slot) in bytes.iter_mut().enumerate() {
        *slot = seed.wrapping_add((i as u8).wrapping_mul(11));
    }
    SegmentUlid::from_bytes(bytes)
}

fn aligned_copy(src: &[u8]) -> (Vec<u8>, usize) {
    let mut backing = vec![0u8; src.len() + BLOOM_BLOCK_BYTES];
    let rem = backing.as_ptr().addr() % BLOOM_BLOCK_BYTES;
    let offset = (BLOOM_BLOCK_BYTES - rem) % BLOOM_BLOCK_BYTES;
    backing[offset..offset + src.len()].copy_from_slice(src);
    (backing, offset)
}

#[test]
fn split_block_bloom_fp_rate_and_zero_false_negatives() {
    #[cfg(not(miri))]
    const KEY_COUNT: usize = 100_000;
    #[cfg(miri)]
    const KEY_COUNT: usize = 500;

    #[cfg(not(miri))]
    const MAX_FP_RATE: f64 = 0.012;
    #[cfg(miri)]
    const MAX_FP_RATE: f64 = 0.05;

    let mut builder =
        SplitBlockBloomBuilder::with_expected_keys(KEY_COUNT, DEFAULT_BLOOM_BITS_PER_KEY);
    assert_eq!(builder.bits_per_key(), 10);

    let pos_keys: Vec<String> = (0..KEY_COUNT).map(|i| format!("doc-pos-{i:08}")).collect();
    let neg_keys: Vec<String> = (0..KEY_COUNT).map(|i| format!("doc-neg-{i:08}")).collect();

    for key in &pos_keys {
        builder.insert(key);
    }

    let raw = builder.to_block_bytes();
    let filter = builder.build();
    let (backing, offset) = aligned_copy(&raw);
    let view = SplitBlockBloomView::from_bytes(&backing[offset..offset + raw.len()], 10)
        .expect("zero-copy view");
    assert_eq!(view.as_bytes().as_ptr().addr() % BLOOM_BLOCK_BYTES, 0);

    let mut false_negatives = 0usize;
    for key in &pos_keys {
        if !filter.might_contain(key) || !view.might_contain(key) {
            false_negatives += 1;
        }
    }
    assert_eq!(
        false_negatives, 0,
        "Bloom filter must never drop present keys"
    );

    let mut false_positives = 0usize;
    let mut filter_fp = 0usize;
    for key in &neg_keys {
        let hit_filter = filter.might_contain(key);
        let hit_view = view.might_contain(key);
        assert_eq!(hit_filter, hit_view, "owned filter and view must agree");
        if hit_filter {
            filter_fp += 1;
        }
        if hit_view {
            false_positives += 1;
        }
    }
    assert_eq!(filter_fp, false_positives);

    let fp_rate = false_positives as f64 / KEY_COUNT as f64;
    assert!(
        fp_rate <= MAX_FP_RATE,
        "Bloom FP rate {fp_rate:.5} ({false_positives}/{KEY_COUNT}) exceeded {MAX_FP_RATE:.5}"
    );
}

#[test]
fn qseg_section_10_round_trip_and_bloom_rejects_misses() {
    #[cfg(not(miri))]
    const DOC_COUNT: u32 = 2_000;
    #[cfg(miri)]
    const DOC_COUNT: u32 = 64;

    let ulid = make_ulid(0x33);
    let mut id_writer = IdPrimaryIndexWriter::with_capacity(DOC_COUNT as usize);
    let mut expected: Vec<(String, IdEntry)> = Vec::with_capacity(DOC_COUNT as usize);

    for i in (0..DOC_COUNT).rev() {
        let id = format!("orders-{i:06}");
        let entry = IdEntry::new(
            i,
            u64::from(i % 7) + 1,
            SeqNo::new(u64::from(i) * 3 + 1).expect("valid seq_no"),
            PrimaryTerm::new(u64::from(i % 3) + 1),
        )
        .expect("valid entry");
        id_writer.add(id.clone(), entry).expect("add entry");
        expected.push((id, entry));
    }

    let mut qseg_writer = QsegWriter::new(ulid, DOC_COUNT).expect("qseg writer");
    let section_len = id_writer
        .write_to_qseg(&mut qseg_writer)
        .expect("write section 10");
    assert!(section_len > 64);

    let (bundle, _summary) = qseg_writer.into_bytes().expect("serialize qseg");
    let reader = QsegReader::open_slice(MmapSlice::from_bytes(bundle.clone())).expect("open qseg");
    let _verified = reader
        .verify_section(SectionKind::IdPrimaryIndex)
        .expect("section checksum ok");

    let id_reader = IdPrimaryIndexReader::from_qseg(&reader).expect("open section 10");
    assert_eq!(id_reader.entry_count(), DOC_COUNT);
    assert_eq!(id_reader.bloom().bits_per_key(), 10);
    id_reader.verify_integrity().expect("integrity ok");

    for (id, entry) in &expected {
        let res = id_reader.lookup_with_stats(id);
        assert!(!res.bloom_rejected, "present key {id} falsely rejected");
        assert_eq!(res.entry, Some(*entry));
        assert_eq!(id_reader.lookup(id), Some(*entry));
        assert_eq!(id_reader.try_lookup(id).expect("try_lookup"), Some(*entry));
    }

    #[cfg(not(miri))]
    let absent_count = 2_000usize;
    #[cfg(miri)]
    let absent_count = 64usize;

    let mut rejected = 0usize;
    for i in 0..absent_count {
        let missing = format!("absent-{i:06}");
        let res = id_reader.lookup_with_stats(&missing);
        assert_eq!(res.entry, None, "absent key {missing} must not match");
        if res.bloom_rejected {
            assert_eq!(res.binary_search_probes, 0);
            rejected += 1;
        }
    }
    let reject_rate = rejected as f64 / absent_count as f64;
    assert!(
        reject_rate >= 0.95,
        "expected >= 95% Bloom rejection on misses, got {reject_rate:.4} ({rejected}/{absent_count})"
    );

    // Real-file mmap read verifies 64-byte hardware cache-line alignment of the Bloom block array.
    #[cfg(not(miri))]
    {
        let temp_path = std::env::temp_dir().join(format!(
            "quorix_id_idx_sec10_{}_{}.qseg",
            std::process::id(),
            ulid
        ));
        std::fs::write(&temp_path, &bundle).expect("write temp qseg");
        let mapped = MmapSlice::map_read_only(&temp_path).expect("mmap temp qseg");
        assert!(mapped.is_mmap());
        let mmap_reader = QsegReader::open_slice(mapped).expect("open mmap qseg");
        let mmap_id_idx = IdPrimaryIndexReader::from_qseg(&mmap_reader).expect("open mmap sec 10");
        assert_eq!(
            mmap_id_idx.bloom().as_bytes().as_ptr().addr() % BLOOM_BLOCK_BYTES,
            0,
            "mmap Bloom array must be 64-byte cache-line aligned"
        );
        for (id, entry) in expected.iter().take(64) {
            assert_eq!(mmap_id_idx.lookup(id), Some(*entry));
        }
        let _ = std::fs::remove_file(&temp_path);
    }

    // Missing section returns SectionMissing error convertible to QuorixError::IllegalArgument.
    let empty_qseg = QsegWriter::new(make_ulid(0x99), 0)
        .expect("empty writer")
        .into_bytes()
        .expect("serialize empty")
        .0;
    let empty_reader = QsegReader::open_slice(MmapSlice::from_bytes(empty_qseg)).expect("open");
    let err = IdPrimaryIndexReader::from_qseg(&empty_reader).expect_err("missing section 10");
    assert_eq!(err, IdIndexError::SectionMissing);
    assert!(matches!(
        QuorixError::from(err),
        QuorixError::IllegalArgument { .. }
    ));
}

#[derive(Debug, Clone, Copy)]
struct SimulatedDocState {
    doc_id: u32,
    version: u64,
    seq_no: i64,
    primary_term: u64,
    deleted: bool,
}

#[test]
fn doc_id_lock_concurrent_mutations_preserve_versions_and_seq_no() {
    #[cfg(not(miri))]
    const THREADS: usize = 32;
    #[cfg(miri)]
    const THREADS: usize = 4;

    #[cfg(not(miri))]
    const OPS_PER_THREAD: usize = 250;
    #[cfg(miri)]
    const OPS_PER_THREAD: usize = 16;

    const NUM_IDS: usize = 16;

    let locks = Arc::new(DocIdLockTable::new());
    let store: Arc<Mutex<HashMap<String, SimulatedDocState>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let next_seq = Arc::new(AtomicU64::new(1));
    let next_doc_id = Arc::new(AtomicU64::new(0));
    let committed_ops = Arc::new(AtomicU64::new(0));
    let barrier = Arc::new(Barrier::new(THREADS));

    let ids: Arc<Vec<String>> = Arc::new((0..NUM_IDS).map(|i| format!("hot-doc-{i:02}")).collect());

    let handles: Vec<_> = (0..THREADS)
        .map(|tid| {
            let locks = Arc::clone(&locks);
            let store = Arc::clone(&store);
            let next_seq = Arc::clone(&next_seq);
            let next_doc_id = Arc::clone(&next_doc_id);
            let committed_ops = Arc::clone(&committed_ops);
            let barrier = Arc::clone(&barrier);
            let ids = Arc::clone(&ids);

            thread::spawn(move || {
                let mut rng = SimRng::from_seed(0xC0FF_EE00_u64 + tid as u64);
                barrier.wait();

                for _ in 0..OPS_PER_THREAD {
                    let id = &ids[rng.gen_range_u64(NUM_IDS as u64) as usize];
                    let op = rng.gen_range_u64(4);
                    let _guard = locks.lock(id);

                    // Intentionally release the map mutex between read and write so any missing
                    // per-`_id` exclusion would immediately produce lost updates or version gaps.
                    let snapshot = {
                        let map = store.lock().expect("store lock");
                        map.get(id).copied()
                    };
                    thread::yield_now();

                    let term = 1u64;
                    match (op, snapshot) {
                        // CREATE: succeeds only if absent or deleted.
                        (0, None) => {
                            let seq = next_seq.fetch_add(1, Ordering::Relaxed) as i64;
                            let doc_id = next_doc_id.fetch_add(1, Ordering::Relaxed) as u32;
                            let mut map = store.lock().expect("store lock");
                            let prev = map.insert(
                                id.clone(),
                                SimulatedDocState {
                                    doc_id,
                                    version: 1,
                                    seq_no: seq,
                                    primary_term: term,
                                    deleted: false,
                                },
                            );
                            assert!(prev.is_none(), "lost create exclusion for {id}");
                            committed_ops.fetch_add(1, Ordering::Relaxed);
                        }
                        (0, Some(cur)) if cur.deleted => {
                            let seq = next_seq.fetch_add(1, Ordering::Relaxed) as i64;
                            assert!(seq > cur.seq_no);
                            let mut map = store.lock().expect("store lock");
                            let observed = map.insert(
                                id.clone(),
                                SimulatedDocState {
                                    doc_id: cur.doc_id,
                                    version: cur.version + 1,
                                    seq_no: seq,
                                    primary_term: term,
                                    deleted: false,
                                },
                            );
                            assert_eq!(observed.expect("present").version, cur.version);
                            committed_ops.fetch_add(1, Ordering::Relaxed);
                        }
                        (0, Some(_)) => {
                            // Expected create conflict (document already live).
                        }
                        // UPDATE / UPSERT: increments version strictly by 1.
                        (1, cur_opt) => {
                            let seq = next_seq.fetch_add(1, Ordering::Relaxed) as i64;
                            let (doc_id, new_ver) = match cur_opt {
                                Some(cur) => {
                                    assert!(seq > cur.seq_no);
                                    (cur.doc_id, cur.version + 1)
                                }
                                None => (next_doc_id.fetch_add(1, Ordering::Relaxed) as u32, 1),
                            };
                            let mut map = store.lock().expect("store lock");
                            let prev = map.insert(
                                id.clone(),
                                SimulatedDocState {
                                    doc_id,
                                    version: new_ver,
                                    seq_no: seq,
                                    primary_term: term,
                                    deleted: false,
                                },
                            );
                            assert_eq!(prev.map(|s| s.version).unwrap_or(0) + 1, new_ver);
                            committed_ops.fetch_add(1, Ordering::Relaxed);
                        }
                        // DELETE: marks tombstone and advances version.
                        (2, Some(cur)) if !cur.deleted => {
                            let seq = next_seq.fetch_add(1, Ordering::Relaxed) as i64;
                            assert!(seq > cur.seq_no);
                            let mut map = store.lock().expect("store lock");
                            let prev = map.insert(
                                id.clone(),
                                SimulatedDocState {
                                    doc_id: cur.doc_id,
                                    version: cur.version + 1,
                                    seq_no: seq,
                                    primary_term: term,
                                    deleted: true,
                                },
                            );
                            assert_eq!(prev.expect("present").version, cur.version);
                            committed_ops.fetch_add(1, Ordering::Relaxed);
                        }
                        (2, _) => {}
                        // CONDITIONAL UPDATE (`if_seq_no` + `if_primary_term`).
                        (_, Some(cur)) => {
                            let required_seq = cur.seq_no;
                            let required_term = cur.primary_term;
                            thread::yield_now();
                            let seq = next_seq.fetch_add(1, Ordering::Relaxed) as i64;
                            assert!(seq > required_seq);
                            let mut map = store.lock().expect("store lock");
                            let live = map.get(id).copied().expect("still exists under lock");
                            assert_eq!(live.seq_no, required_seq, "if_seq_no anomaly for {id}");
                            assert_eq!(
                                live.primary_term, required_term,
                                "if_primary_term anomaly for {id}"
                            );
                            map.insert(
                                id.clone(),
                                SimulatedDocState {
                                    doc_id: live.doc_id,
                                    version: live.version + 1,
                                    seq_no: seq,
                                    primary_term: term,
                                    deleted: false,
                                },
                            );
                            committed_ops.fetch_add(1, Ordering::Relaxed);
                        }
                        (_, None) => {}
                    }
                }
            })
        })
        .collect();

    for handle in handles {
        handle.join().expect("worker thread panicked");
    }

    let final_map = store.lock().expect("store lock");
    let sum_versions: u64 = final_map.values().map(|s| s.version).sum();
    assert_eq!(
        sum_versions,
        committed_ops.load(Ordering::Relaxed),
        "lost update detected: sum(versions) != committed_ops"
    );

    // Round-trip final live snapshot through Section 10.
    let mut id_writer = IdPrimaryIndexWriter::new();
    for (id, state) in final_map.iter().filter(|(_, s)| !s.deleted) {
        let entry = IdEntry::new(
            state.doc_id,
            state.version,
            SeqNo::from_raw(state.seq_no).expect("valid seq_no"),
            PrimaryTerm::new(state.primary_term),
        )
        .expect("entry");
        id_writer.add(id.clone(), entry).expect("add");
    }
    let encoded = id_writer.finish().expect("encode final state");
    let reader = IdPrimaryIndexReader::open(&encoded).expect("open final state");
    reader.verify_integrity().expect("integrity ok");
    for (id, state) in final_map.iter().filter(|(_, s)| !s.deleted) {
        let found = reader.lookup(id).expect("present live id");
        assert_eq!(found.doc_id, state.doc_id);
        assert_eq!(found.version, state.version);
        assert_eq!(found.seq_no.as_i64(), state.seq_no);
        assert_eq!(found.primary_term.as_u64(), state.primary_term);
    }
}

#[test]
fn doc_id_lock_many_is_deadlock_free_under_overlapping_batches() {
    #[cfg(not(miri))]
    const THREADS: usize = 32;
    #[cfg(miri)]
    const THREADS: usize = 4;

    #[cfg(not(miri))]
    const ROUNDS: usize = 64;
    #[cfg(miri)]
    const ROUNDS: usize = 8;

    const KEYS: [&str; 12] = [
        "k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7", "k8", "k9", "k10", "k11",
    ];

    let locks = Arc::new(DocIdLockTable::with_stripes(32).expect("32 stripes"));
    let counters: Arc<Vec<Mutex<u64>>> = Arc::new((0..KEYS.len()).map(|_| Mutex::new(0)).collect());
    let barrier = Arc::new(Barrier::new(THREADS));

    let handles: Vec<_> = (0..THREADS)
        .map(|tid| {
            let locks = Arc::clone(&locks);
            let counters = Arc::clone(&counters);
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                let mut rng = SimRng::from_seed(0xDEAD_10CC_u64 + tid as u64);
                barrier.wait();

                for _ in 0..ROUNDS {
                    let i0 = rng.gen_range_u64(KEYS.len() as u64) as usize;
                    let i1 = rng.gen_range_u64(KEYS.len() as u64) as usize;
                    let i2 = rng.gen_range_u64(KEYS.len() as u64) as usize;
                    let batch = [KEYS[i0], KEYS[i1], KEYS[i2], KEYS[i0]];
                    let guard = locks.lock_many(&batch);
                    assert!(!guard.is_empty());

                    let mut unique = [i0, i1, i2].to_vec();
                    unique.sort_unstable();
                    unique.dedup();
                    for idx in unique {
                        *counters[idx].lock().expect("counter lock") += 1;
                    }
                    drop(guard);
                }
            })
        })
        .collect();

    for handle in handles {
        handle.join().expect("lock_many worker panicked");
    }

    let total: u64 = counters
        .iter()
        .map(|c| *c.lock().expect("counter lock"))
        .sum();
    assert!(total >= (THREADS * ROUNDS) as u64);
}

#[test]
fn flake_id_uniqueness_ordering_burst_and_auto_id_fast_path() {
    #[cfg(not(miri))]
    const BURST_COUNT: usize = 70_000;
    #[cfg(miri)]
    const BURST_COUNT: usize = 128;

    #[cfg(not(miri))]
    const THREADS: usize = 16;
    #[cfg(miri)]
    const THREADS: usize = 4;

    #[cfg(not(miri))]
    const PER_THREAD: usize = 2_000;
    #[cfg(miri)]
    const PER_THREAD: usize = 32;

    let clock = SimClock::new(1_750_000_000_000);
    let generator = Arc::new(FlakeIdGenerator::new(clock, SimRng::from_seed(0xF1A4_E1D5)));

    // Same-millisecond burst (> 65,536 rolls cleanly into next logical millisecond in non-Miri).
    let mut prev = None;
    let mut seen_b64 = HashSet::with_capacity(BURST_COUNT);
    for _ in 0..BURST_COUNT {
        let id = generator.next_id();
        if let Some(p) = prev {
            assert!(id > p, "FlakeId must stay strictly monotonic");
        }
        prev = Some(id);

        let encoded = id.to_base64_url_string();
        assert_eq!(encoded.len(), FLAKE_ID_ENCODED_LEN);
        assert!(
            encoded
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        );
        assert_eq!(FlakeId::from_str(&encoded).expect("round-trip"), id);
        assert!(seen_b64.insert(encoded), "duplicate FlakeId in burst");
    }

    // Backward NTP clock jump keeps monotonicity and uniqueness.
    let before_jump = generator.next_id();
    generator.clock().set_unix_ms(1_600_000_000_000);
    let after_jump = generator.next_id();
    assert!(after_jump > before_jump);

    // Multi-thread collision freedom.
    let barrier = Arc::new(Barrier::new(THREADS));
    let handles: Vec<_> = (0..THREADS)
        .map(|_| {
            let generator = Arc::clone(&generator);
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                let mut local = Vec::with_capacity(PER_THREAD);
                for _ in 0..PER_THREAD {
                    local.push(generator.next_id());
                }
                local
            })
        })
        .collect();

    let mut all = HashSet::with_capacity(THREADS * PER_THREAD);
    for handle in handles {
        for id in handle.join().expect("flake worker panicked") {
            assert!(all.insert(id), "concurrent FlakeId collision detected");
        }
    }
    assert_eq!(all.len(), THREADS * PER_THREAD);

    // Verify AutoIdFastPath skips docIdLock, Bloom filter, and sorted _id table lookups.
    let mut seg_writer = IdPrimaryIndexWriter::new();
    for i in 0..32u32 {
        seg_writer
            .add(
                format!("user-doc-{i}"),
                IdEntry::new(
                    i,
                    1,
                    SeqNo::new(u64::from(i)).expect("seq"),
                    PrimaryTerm::INITIAL,
                )
                .expect("entry"),
            )
            .expect("add");
    }
    let seg_bytes = seg_writer.finish().expect("encode");
    let seg_reader = IdPrimaryIndexReader::open(&seg_bytes).expect("open");
    let locks = DocIdLockTable::with_stripes(32).expect("locks");

    let auto_doc = DocumentId::generate(&generator);
    let held_stripe = auto_doc.with_str(|s| locks.lock(s));
    let fast = IdWritePath::resolve(&auto_doc, &locks, &[seg_reader, seg_reader]);
    assert_eq!(fast.path, IdWritePath::AutoIdFastPath);
    assert!(fast.lock_guard.is_none());
    assert_eq!(fast.existing_entry, None);
    assert_eq!(fast.bloom_probes, 0);
    assert_eq!(fast.bloom_rejections, 0);
    assert_eq!(fast.index_lookups, 0);
    drop(held_stripe);

    let user_hit = DocumentId::user_provided("user-doc-7").expect("user hit");
    let hit_res = IdWritePath::resolve(&user_hit, &locks, &[seg_reader]);
    assert_eq!(hit_res.path, IdWritePath::UserIdCheckedPath);
    assert!(hit_res.lock_guard.is_some());
    assert_eq!(hit_res.bloom_probes, 1);
    assert_eq!(hit_res.bloom_rejections, 0);
    assert_eq!(hit_res.index_lookups, 1);
    assert_eq!(hit_res.existing_entry.expect("entry").doc_id, 7);
}
