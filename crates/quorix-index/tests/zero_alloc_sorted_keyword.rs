//! Integration test proving zero heap allocations on steady-state sorted keyword Doc Values
//! dictionary iteration, binary-search lookup (including >256B keys), and 1024-doc batch extraction.
//!
//! Own program: it replaces the global allocator to count allocations.

#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use quorix_common::{FieldId, SELECTION_MASK_DOCS, SELECTION_MASK_WORDS};
use quorix_index::doc_values::{
    DOC_VALUES_BLOCK_DOCS, DocValuesSectionReader, DocValuesSectionWriter,
};

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static TEST_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    // `Cell<bool>` needs no destructor and uses `const` initialization, so TLS lookup stays
    // allocation-free and safe inside `GlobalAlloc` even when tests run threads in parallel.
    static IN_TRACKED_REGION: Cell<bool> = const { Cell::new(false) };
}

fn should_count_current_thread() -> bool {
    TRACKING.load(Ordering::SeqCst) && IN_TRACKED_REGION.try_with(Cell::get).unwrap_or(false)
}

// SAFETY: Every method delegates allocation, deallocation, and reallocation directly to
// `std::alloc::System` with identical `Layout` and pointer arguments, while only updating
// lock-free atomic counters.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if should_count_current_thread() {
            ALLOC_COUNT.fetch_add(1, Ordering::SeqCst);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::SeqCst);
        }
        // SAFETY: Caller upholds `GlobalAlloc::alloc` layout preconditions.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if should_count_current_thread() {
            ALLOC_COUNT.fetch_add(1, Ordering::SeqCst);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::SeqCst);
        }
        // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed` layout preconditions.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller upholds `GlobalAlloc::dealloc` pointer and layout preconditions.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if should_count_current_thread() {
            ALLOC_COUNT.fetch_add(1, Ordering::SeqCst);
            ALLOC_BYTES.fetch_add(new_size, Ordering::SeqCst);
        }
        // SAFETY: Caller upholds `GlobalAlloc::realloc` pointer, layout, and new_size preconditions.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOCATOR: CountingAllocator = CountingAllocator;

struct TrackingGuard;

impl Drop for TrackingGuard {
    fn drop(&mut self) {
        let _ = IN_TRACKED_REGION.try_with(|flag| flag.set(false));
        TRACKING.store(false, Ordering::SeqCst);
    }
}

fn measure_allocs<F, R>(f: F) -> (usize, usize, R)
where
    F: FnOnce() -> R,
{
    let _serial = TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    let result = {
        let _guard = TrackingGuard;
        IN_TRACKED_REGION.with(|flag| flag.set(true));
        TRACKING.store(true, Ordering::SeqCst);
        f()
    };
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    let bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    (count, bytes, result)
}

#[cfg(miri)]
const DOC_COUNT: usize = 2_048;
#[cfg(not(miri))]
const DOC_COUNT: usize = 32_768;

#[cfg(miri)]
const LOOKUP_ITERS: usize = 200;
#[cfg(not(miri))]
const LOOKUP_ITERS: usize = 5_000;

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn build_fixture() -> (Vec<u8>, Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let long_prefix = "org/platform/observability/logs/production/eu-central-1/".repeat(9); // 504 B
    let mut vocab: Vec<String> = vec![
        String::new(),
        "İstanbul".to_owned(),
        "ılgaz".to_owned(),
        "ğüneş".to_owned(),
        "şişli".to_owned(),
        "東京都渋谷区".to_owned(),
        "日本語".to_owned(),
        "🚀".to_owned(),
        "👨‍👩‍👧‍👦".to_owned(),
    ];
    for i in 0..96 {
        vocab.push(format!("app/svc-{:02}/route-{i:04}", i / 8));
    }
    for i in 0..32 {
        vocab.push(format!("{long_prefix}pod-{i:04}/container-main"));
    }
    vocab.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
    vocab.dedup();

    let mut absent_probes: Vec<Vec<u8>> = vec![
        b"app/missing".to_vec(),
        b"\x01".to_vec(),
        "İstanbul!".as_bytes().to_vec(),
        "東京!".as_bytes().to_vec(),
        format!("{long_prefix}pod-0000/container-maim").into_bytes(),
        format!("{long_prefix}pod-0015/container-maiz").into_bytes(),
        format!("{long_prefix}pod-9999/container-main").into_bytes(),
        b"\xff\xff".to_vec(),
    ];
    absent_probes.retain(|p| {
        vocab
            .binary_search_by(|t| t.as_bytes().cmp(p.as_slice()))
            .is_err()
    });

    let mut rng = 0xDEAD_BEEF_1234_5678_u64;
    let mut single: Vec<Option<&str>> = Vec::with_capacity(DOC_COUNT);
    let mut multi: Vec<Vec<&str>> = Vec::with_capacity(DOC_COUNT);
    for i in 0..DOC_COUNT {
        let block = i / DOC_VALUES_BLOCK_DOCS;
        let local = i % DOC_VALUES_BLOCK_DOCS;
        let idx = (xorshift64(&mut rng) as usize) % vocab.len();
        let sv = match block % 4 {
            0 => Some(vocab[idx].as_str()), // AllPresent + BP128
            1 => {
                if local.is_multiple_of(4) {
                    None
                } else {
                    Some(vocab[idx].as_str())
                }
            } // Bitmap + BP128
            2 => None,                      // AllMissing
            _ => Some("İstanbul"),          // AllPresent + Const
        };
        single.push(sv);

        let mv_len = if block % 3 == 1 && local.is_multiple_of(3) {
            0
        } else {
            ((xorshift64(&mut rng) as usize) % 4) + 1
        };
        let mut row = Vec::with_capacity(mv_len);
        for _ in 0..mv_len {
            let p = (xorshift64(&mut rng) as usize) % vocab.len();
            row.push(vocab[p].as_str());
        }
        multi.push(row);
    }

    let mut writer = DocValuesSectionWriter::new(DOC_COUNT as u32).expect("writer");
    writer
        .add_sorted_keyword_column(FieldId::new(1), &single)
        .expect("single");
    writer
        .add_sorted_keyword_multi_column(FieldId::new(2), &multi)
        .expect("multi");
    let (bytes, _) = writer.finish().expect("finish");
    let present_bytes: Vec<Vec<u8>> = vocab.into_iter().map(String::into_bytes).collect();
    (bytes, present_bytes, absent_probes)
}

#[test]
fn zero_alloc_sorted_keyword_counting_allocator_sanity() {
    let (count, bytes, len) = measure_allocs(|| {
        let mut v: Vec<u8> = Vec::with_capacity(64);
        v.push(black_box(42));
        black_box(v.len())
    });
    assert!(count >= 1, "expected at least 1 allocation, got {count}");
    assert!(bytes >= 64, "expected at least 64 bytes, got {bytes}");
    assert_eq!(len, 1);
}

#[test]
fn zero_alloc_sorted_keyword_dict_iter_and_lookup_including_long_keys() {
    let (bytes, present, absent) = build_fixture();
    let section = DocValuesSectionReader::open(&bytes).expect("open");
    let col = section.sorted_keyword_column(FieldId::new(1)).expect("col");
    let dict = col.dict();

    // Construct iterator ONCE outside tracked region (pre-sizes its single internal buffer).
    let mut iter = dict.iter();
    let (iter_count, iter_bytes, seen) = measure_allocs(|| {
        let mut n = 0usize;
        while let Some((ord, term)) = iter.next_term() {
            black_box(ord);
            black_box(term);
            n += 1;
        }
        iter.reset();
        while let Some((ord, term)) = iter.next_term() {
            black_box(ord);
            black_box(term);
            n += 1;
        }
        n
    });
    assert_eq!(iter_count, 0, "dict iter allocated {iter_count} times");
    assert_eq!(iter_bytes, 0, "dict iter allocated {iter_bytes} bytes");
    assert_eq!(seen, dict.term_count() as usize * 2);

    // Random lookup_term for both present and absent keys including >500B keys.
    let (lk_count, lk_bytes, hits) = measure_allocs(|| {
        let mut rng = 0xCAFE_BABE_9876_5432_u64;
        let mut ok_hits = 0usize;
        for step in 0..LOOKUP_ITERS {
            if step.is_multiple_of(3) {
                let probe = &absent[step % absent.len()];
                assert!(dict.lookup_term(probe).is_err());
            } else {
                let idx = (xorshift64(&mut rng) as usize) % present.len();
                let ord = dict.lookup_term(&present[idx]).expect("present");
                black_box(ord);
                ok_hits += 1;
            }
        }
        ok_hits
    });
    assert_eq!(lk_count, 0, "lookup_term allocated {lk_count} times");
    assert_eq!(lk_bytes, 0, "lookup_term allocated {lk_bytes} bytes");
    assert!(hits > 0);

    // Reusable decode_ord_into buffer.
    let mut term_buf = Vec::with_capacity(dict.max_term_len() as usize);
    let (dec_count, dec_bytes, dec_total) = measure_allocs(|| {
        let mut total_len = 0usize;
        for ord in 0..dict.term_count() {
            dict.decode_ord_into(ord, &mut term_buf).expect("dec");
            total_len += term_buf.len();
        }
        total_len
    });
    assert_eq!(dec_count, 0, "decode_ord_into allocated {dec_count} times");
    assert_eq!(dec_bytes, 0, "decode_ord_into allocated {dec_bytes} bytes");
    assert!(dec_total > 0);
}

#[test]
fn zero_alloc_sorted_keyword_batch_and_doc_ordinals() {
    let (bytes, _, _) = build_fixture();
    let section = DocValuesSectionReader::open(&bytes).expect("open");
    let single = section
        .sorted_keyword_column(FieldId::new(1))
        .expect("single");
    let multi = section
        .sorted_keyword_column(FieldId::new(2))
        .expect("multi");

    let full = [u64::MAX; SELECTION_MASK_WORDS];
    let mut pres = [0u64; SELECTION_MASK_WORDS];
    let mut ords = [0u32; SELECTION_MASK_DOCS as usize];

    // 1. Single-valued extract_ordinals_batch_1024 (aligned + unaligned).
    let (ex_count, ex_bytes, ex_sum) = measure_allocs(|| {
        let mut sum = 0u64;
        for base in (0..DOC_COUNT).step_by(SELECTION_MASK_DOCS as usize) {
            let active = single
                .extract_ordinals_batch_1024(base as u32, &full, &mut pres, &mut ords)
                .expect("extract");
            sum = sum.wrapping_add(u64::from(active));
        }
        let unaligned_active = single
            .extract_ordinals_batch_1024(137, &full, &mut pres, &mut ords)
            .expect("unaligned extract");
        sum.wrapping_add(u64::from(unaligned_active))
    });
    assert_eq!(ex_count, 0, "extract_ordinals_batch_1024 allocated");
    assert_eq!(ex_bytes, 0, "extract_ordinals_batch_1024 allocated bytes");
    assert!(ex_sum > 0);

    // 2. Single-valued & multi-valued for_each_batch_1024_ordinals (aligned + unaligned).
    let (fe_count, fe_bytes, fe_sum) = measure_allocs(|| {
        let mut sum = 0u64;
        for base in (0..DOC_COUNT).step_by(SELECTION_MASK_DOCS as usize) {
            single
                .for_each_batch_1024_ordinals(base as u32, &full, |doc_id, ord| {
                    sum = sum.wrapping_add(u64::from(doc_id ^ ord));
                })
                .expect("single for_each");
            multi
                .for_each_batch_1024_ordinals(base as u32, &full, |doc_id, ord| {
                    sum = sum.wrapping_add(u64::from(doc_id ^ ord));
                })
                .expect("multi for_each");
        }
        single
            .for_each_batch_1024_ordinals(137, &full, |doc_id, ord| {
                sum = sum.wrapping_add(u64::from(doc_id ^ ord));
            })
            .expect("single unaligned");
        multi
            .for_each_batch_1024_ordinals(137, &full, |doc_id, ord| {
                sum = sum.wrapping_add(u64::from(doc_id ^ ord));
            })
            .expect("multi unaligned");
        sum
    });
    assert_eq!(fe_count, 0, "for_each_batch_1024_ordinals allocated");
    assert_eq!(fe_bytes, 0, "for_each_batch_1024_ordinals allocated bytes");
    assert!(fe_sum > 0);

    // 3. Single-doc doc_ordinals with a pre-sized reusable Vec<u32>.
    let step = if cfg!(miri) { 127 } else { 17 };
    let mut doc_buf = Vec::with_capacity(16);
    let (do_count, do_bytes, do_sum) = measure_allocs(|| {
        let mut sum = 0usize;
        for doc_id in (0..DOC_COUNT).step_by(step) {
            single
                .doc_ordinals(doc_id as u32, &mut doc_buf)
                .expect("single doc_ordinals");
            sum += doc_buf.len();
            multi
                .doc_ordinals(doc_id as u32, &mut doc_buf)
                .expect("multi doc_ordinals");
            sum += doc_buf.len();
        }
        sum
    });
    assert_eq!(do_count, 0, "doc_ordinals allocated");
    assert_eq!(do_bytes, 0, "doc_ordinals allocated bytes");
    assert!(do_sum > 0);
}
