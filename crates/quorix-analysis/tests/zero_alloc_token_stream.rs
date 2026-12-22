//! Integration test proving zero heap allocations during steady-state token streaming.
//!
//! Own program: it replaces the global allocator to count allocations.

#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use quorix_analysis::{
    AnalysisScratch, Analyzer, AnalyzerRegistry, AsciiFoldingFilter, CharReplaceFilter,
    IcuLowercaseFilter, KeywordTokenizer, LetterTokenizer, LowercaseTokenFilter,
    ResettableTokenStream, StandardTokenizer, StopWordFilter, TokenEmitter, TokenFilter, TokenRef,
    TokenStream, UnicodeCaseFoldFilter, WhitespaceSplitTokenizer, WhitespaceTokenizer,
};

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static TEST_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    // `Cell<bool>` needs no destructor and uses `const` initialization, so TLS lookup stays
    // allocation-free and safe inside `GlobalAlloc` even when `cargo test` runs threads in parallel.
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

struct GraphSynonymFixture;

impl TokenFilter for GraphSynonymFixture {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
        match token.text {
            "ny" => out.emit_synonym(token, "new york", 2),
            "quorix" => out.emit_synonym(token, "search", 1),
            _ => {}
        }
    }
}

fn full_analyzer() -> Analyzer {
    Analyzer::builder(WhitespaceSplitTokenizer::new())
        .char_filter(CharReplaceFilter::new("<b>", ""))
        .char_filter(CharReplaceFilter::new("</b>", ""))
        .token_filter(LowercaseTokenFilter::new())
        .token_filter(StopWordFilter::new(["the", "and", "of", "a"]))
        .token_filter(GraphSynonymFixture)
        .build()
}

const SAMPLE_DOCS: &[&str] = &[
    "<b>The Quorix</b> search engine & NY index",
    "İstanbul ılgaz şğöüç <b>Quorix</b> NY",
    "東京 日本語 <b>the</b> NY and a Rocket 🚀 👨‍👩‍👧‍👦",
    "alpha beta gamma delta epsilon <b>Quorix</b>",
];

fn rounds() -> usize {
    if cfg!(miri) { 3 } else { 50 }
}

fn drain_checksum(stream: &mut impl TokenStream) -> (usize, u64) {
    let mut tokens = 0usize;
    let mut checksum = 0u64;
    while let Some(tok) = stream.next_token() {
        tokens += 1;
        checksum = checksum
            .wrapping_add(tok.text.len() as u64)
            .wrapping_add(u64::from(tok.start_utf16))
            .wrapping_add(u64::from(tok.end_utf16))
            .wrapping_add(u64::from(tok.pos_inc))
            .wrapping_add(u64::from(tok.pos_len));
        black_box(tok.text);
    }
    (tokens, checksum)
}

#[test]
fn counting_allocator_detects_real_allocation() {
    let (count, bytes, len) = measure_allocs(|| {
        let mut buf: Vec<u8> = Vec::with_capacity(64);
        buf.push(black_box(7));
        black_box(buf.len())
    });
    assert!(count >= 1, "expected at least 1 allocation, got {count}");
    assert!(bytes >= 64, "expected at least 64 bytes, got {bytes}");
    assert_eq!(len, 1);
}

#[test]
fn zero_alloc_warmed_pipeline_reset_loop() {
    let analyzer = full_analyzer();
    let mut scratch = AnalysisScratch::new();

    // Warm up every doc once so scratch buffers reach steady-state capacity.
    let mut pipe = analyzer.pipeline("", &mut scratch);
    for doc in SAMPLE_DOCS {
        pipe.reset(doc);
        let _ = drain_checksum(&mut pipe);
    }

    let (count, bytes, (total_tokens, checksum)) = measure_allocs(|| {
        let mut total = 0usize;
        let mut sum = 0u64;
        for _ in 0..rounds() {
            for doc in SAMPLE_DOCS {
                pipe.reset(doc);
                let (n, c) = drain_checksum(&mut pipe);
                total += n;
                sum = sum.wrapping_add(c);
            }
        }
        (total, sum)
    });

    assert_eq!(count, 0, "unexpected allocations during reset loop");
    assert_eq!(bytes, 0, "unexpected allocated bytes during reset loop");
    assert!(total_tokens > 0);
    assert!(checksum > 0);
}

#[test]
fn zero_alloc_fresh_pipeline_over_reused_local_string() {
    let analyzer = full_analyzer();
    let mut scratch = AnalysisScratch::new();
    let mut local_doc = String::with_capacity(256);

    for doc in SAMPLE_DOCS {
        local_doc.clear();
        local_doc.push_str(doc);
        let mut pipe = analyzer.pipeline(&local_doc, &mut scratch);
        let _ = drain_checksum(&mut pipe);
    }

    let (count, bytes, total_tokens) = measure_allocs(|| {
        let mut total = 0usize;
        for _ in 0..rounds() {
            for doc in SAMPLE_DOCS {
                local_doc.clear();
                local_doc.push_str(doc);
                let mut pipe = analyzer.pipeline(&local_doc, &mut scratch);
                let (n, _) = drain_checksum(&mut pipe);
                total += n;
            }
        }
        total
    });

    assert_eq!(count, 0);
    assert_eq!(bytes, 0);
    assert!(total_tokens > 0);
}

#[test]
fn zero_alloc_direct_tokenizer_without_warmup() {
    let tokenizer = WhitespaceSplitTokenizer::new();
    let analyzer = Analyzer::from_tokenizer(tokenizer);
    let mut scratch = AnalysisScratch::new();

    let (count, bytes, total_tokens) = measure_allocs(|| {
        let mut total = 0usize;
        let mut stream = tokenizer.stream(SAMPLE_DOCS[0]);
        for _ in 0..rounds() {
            for doc in SAMPLE_DOCS {
                stream.reset(doc);
                let (n, _) = drain_checksum(&mut stream);
                total += n;

                let mut pipe = analyzer.pipeline(doc, &mut scratch);
                let (m, _) = drain_checksum(&mut pipe);
                total += m;
            }
        }
        total
    });

    assert_eq!(count, 0);
    assert_eq!(bytes, 0);
    assert!(total_tokens > 0);
}

#[test]
fn zero_alloc_presized_scratch_from_first_document() {
    let analyzer = full_analyzer();
    let mut scratch = AnalysisScratch::with_capacity(512, 64, 2, 3);

    let (count, bytes, total_tokens) = measure_allocs(|| {
        let mut total = 0usize;
        for doc in SAMPLE_DOCS {
            let mut pipe = analyzer.pipeline(doc, &mut scratch);
            let (n, _) = drain_checksum(&mut pipe);
            total += n;
        }
        total
    });

    assert_eq!(count, 0);
    assert_eq!(bytes, 0);
    assert!(total_tokens > 0);
}

fn standard_full_analyzer() -> Analyzer {
    Analyzer::builder(StandardTokenizer::with_max_token_length(16))
        .char_filter(CharReplaceFilter::new("<b>", ""))
        .char_filter(CharReplaceFilter::new("</b>", ""))
        .token_filter(LowercaseTokenFilter::new())
        .token_filter(StopWordFilter::new(["the", "and", "of", "a"]))
        .token_filter(GraphSynonymFixture)
        .build()
}

const STANDARD_MULTILINGUAL_DOCS: &[&str] = &[
    "<b>The Quorix</b> search engine & NY index 3.10.1!",
    "İstanbul'un ılgaz şğöüç <b>Quorix</b> NY Türkiye'nin",
    "東京タワー 日本語ひらがなカタカナ 한국어 ไทย 🚀 👨‍👩‍👧‍👦 🇹🇷 👍🏽",
    "الفيلم الوثائقي שלום עולם supercalifragilistic <b>Quorix</b>",
];

#[test]
fn zero_alloc_standard_tokenizer_direct_without_warmup() {
    let tokenizer = StandardTokenizer::with_max_token_length(16);
    let analyzer = Analyzer::from_tokenizer(tokenizer);
    let mut scratch = AnalysisScratch::new();

    let (count, bytes, total_tokens) = measure_allocs(|| {
        let mut total = 0usize;
        let mut stream = tokenizer.stream(STANDARD_MULTILINGUAL_DOCS[0]);
        for _ in 0..rounds() {
            for doc in STANDARD_MULTILINGUAL_DOCS {
                stream.reset(doc);
                let (n, _) = drain_checksum(&mut stream);
                total += n;

                let mut pipe = analyzer.pipeline(doc, &mut scratch);
                let (m, _) = drain_checksum(&mut pipe);
                total += m;
            }
        }
        total
    });

    assert_eq!(count, 0);
    assert_eq!(bytes, 0);
    assert!(total_tokens > 0);
}

#[test]
fn zero_alloc_standard_tokenizer_warmed_pipeline_reset_loop() {
    let analyzer = standard_full_analyzer();
    let mut scratch = AnalysisScratch::new();

    let mut pipe = analyzer.pipeline("", &mut scratch);
    for doc in STANDARD_MULTILINGUAL_DOCS {
        pipe.reset(doc);
        let _ = drain_checksum(&mut pipe);
    }

    let (count, bytes, total_tokens) = measure_allocs(|| {
        let mut total = 0usize;
        for _ in 0..rounds() {
            for doc in STANDARD_MULTILINGUAL_DOCS {
                pipe.reset(doc);
                let (n, _) = drain_checksum(&mut pipe);
                total += n;
            }
        }
        total
    });

    assert_eq!(count, 0);
    assert_eq!(bytes, 0);
    assert!(total_tokens > 0);
}

#[test]
fn zero_alloc_standard_tokenizer_presized_scratch_from_first_document() {
    let analyzer = standard_full_analyzer();
    let mut scratch = AnalysisScratch::with_capacity(512, 64, 2, 3);

    let (count, bytes, total_tokens) = measure_allocs(|| {
        let mut total = 0usize;
        for doc in STANDARD_MULTILINGUAL_DOCS {
            let mut pipe = analyzer.pipeline(doc, &mut scratch);
            let (n, _) = drain_checksum(&mut pipe);
            total += n;
        }
        total
    });

    assert_eq!(count, 0);
    assert_eq!(bytes, 0);
    assert!(total_tokens > 0);
}

#[test]
fn zero_alloc_basic_tokenizers_direct_without_warmup() {
    let ws = WhitespaceTokenizer::with_max_token_length(16);
    let ws_analyzer = Analyzer::from_tokenizer(ws);
    let kw = KeywordTokenizer::new();
    let kw_analyzer = Analyzer::from_tokenizer(kw);
    let letter = LetterTokenizer::with_max_token_length(16);
    let letter_analyzer = Analyzer::from_tokenizer(letter);
    let mut scratch = AnalysisScratch::new();

    let (count, bytes, total_tokens) = measure_allocs(|| {
        let mut total = 0usize;
        let mut ws_stream = ws.stream(STANDARD_MULTILINGUAL_DOCS[0]);
        let mut kw_stream = kw.stream(STANDARD_MULTILINGUAL_DOCS[0]);
        let mut letter_stream = letter.stream(STANDARD_MULTILINGUAL_DOCS[0]);
        for _ in 0..rounds() {
            for doc in STANDARD_MULTILINGUAL_DOCS {
                ws_stream.reset(doc);
                total += drain_checksum(&mut ws_stream).0;
                let mut ws_pipe = ws_analyzer.pipeline(doc, &mut scratch);
                total += drain_checksum(&mut ws_pipe).0;

                kw_stream.reset(doc);
                total += drain_checksum(&mut kw_stream).0;
                let mut kw_pipe = kw_analyzer.pipeline(doc, &mut scratch);
                total += drain_checksum(&mut kw_pipe).0;

                letter_stream.reset(doc);
                total += drain_checksum(&mut letter_stream).0;
                let mut letter_pipe = letter_analyzer.pipeline(doc, &mut scratch);
                total += drain_checksum(&mut letter_pipe).0;
            }
        }
        total
    });

    assert_eq!(count, 0);
    assert_eq!(bytes, 0);
    assert!(total_tokens > 0);
}

#[test]
fn zero_alloc_builtin_registry_analyzers_warmed_reset_loop() {
    let registry = AnalyzerRegistry::with_builtins();
    let names = ["standard", "simple", "whitespace", "keyword", "stop"];
    let analyzers: Vec<_> = names
        .iter()
        .map(|name| registry.resolve(name).expect("builtin analyzer"))
        .collect();
    let mut scratch = AnalysisScratch::new();

    // Warm scratch buffers across every built-in analyzer and doc.
    for analyzer in &analyzers {
        let mut pipe = analyzer.pipeline("", &mut scratch);
        for doc in STANDARD_MULTILINGUAL_DOCS {
            pipe.reset(doc);
            let _ = drain_checksum(&mut pipe);
        }
    }

    let (count, bytes, total_tokens) = measure_allocs(|| {
        let mut total = 0usize;
        for _ in 0..rounds() {
            for analyzer in &analyzers {
                let mut pipe = analyzer.pipeline("", &mut scratch);
                for doc in STANDARD_MULTILINGUAL_DOCS {
                    pipe.reset(doc);
                    total += drain_checksum(&mut pipe).0;
                }
            }
        }
        total
    });

    assert_eq!(count, 0);
    assert_eq!(bytes, 0);
    assert!(total_tokens > 0);
}

#[test]
fn zero_alloc_icu_lowercase_ascii_and_locale_paths_warmed() {
    let root_analyzer = Analyzer::builder(StandardTokenizer::new())
        .token_filter(IcuLowercaseFilter::root())
        .build();
    let tr_analyzer = Analyzer::builder(StandardTokenizer::new())
        .token_filter(IcuLowercaseFilter::turkish())
        .build();
    let greek_analyzer = Analyzer::builder(StandardTokenizer::new())
        .token_filter(IcuLowercaseFilter::greek())
        .build();
    let irish_analyzer = Analyzer::builder(StandardTokenizer::new())
        .token_filter(IcuLowercaseFilter::irish())
        .build();
    let fold_analyzer = Analyzer::builder(StandardTokenizer::new())
        .token_filter(UnicodeCaseFoldFilter::new())
        .build();
    let fold_tr_analyzer = Analyzer::builder(StandardTokenizer::new())
        .token_filter(UnicodeCaseFoldFilter::turkic())
        .build();

    let ascii_docs = ["The QUICK Brown FOXES 123", "the quick brown foxes"];
    let locale_docs = [
        "İSTANBUL IĞDIR ŞİŞLİ ÇİĞDEM ÖĞRETMEN ÜZÜM I\u{0307}ZMİR",
        "Μάϊος ΟΔΌΣ ΑΘΉΝΑ nAthair tÉire Straße",
        "the quick brown foxes",
    ];
    let mut scratch = AnalysisScratch::new();

    for doc in ascii_docs {
        let mut pipe = root_analyzer.pipeline(doc, &mut scratch);
        let _ = drain_checksum(&mut pipe);
    }
    for analyzer in [
        &tr_analyzer,
        &greek_analyzer,
        &irish_analyzer,
        &fold_analyzer,
        &fold_tr_analyzer,
    ] {
        for doc in locale_docs {
            let mut pipe = analyzer.pipeline(doc, &mut scratch);
            let _ = drain_checksum(&mut pipe);
        }
    }

    let (count, bytes, total_tokens) = measure_allocs(|| {
        let mut total = 0usize;
        for _ in 0..rounds() {
            for doc in ascii_docs {
                let mut pipe = root_analyzer.pipeline(doc, &mut scratch);
                total += drain_checksum(&mut pipe).0;
            }
            for analyzer in [
                &tr_analyzer,
                &greek_analyzer,
                &irish_analyzer,
                &fold_analyzer,
                &fold_tr_analyzer,
            ] {
                for doc in locale_docs {
                    let mut pipe = analyzer.pipeline(doc, &mut scratch);
                    total += drain_checksum(&mut pipe).0;
                }
            }
        }
        total
    });

    assert_eq!(count, 0);
    assert_eq!(bytes, 0);
    assert!(total_tokens > 0);
}

#[test]
fn zero_alloc_asciifolding_ascii_and_preserve_original_warmed() {
    let fold_only = Analyzer::builder(WhitespaceTokenizer::new())
        .token_filter(AsciiFoldingFilter::new())
        .build();
    let fold_preserve = Analyzer::builder(WhitespaceTokenizer::new())
        .token_filter(AsciiFoldingFilter::with_preserve_original(true))
        .build();
    let docs = [
        "the quick brown foxes 12345",
        "café straße İstanbul plain 東京",
    ];
    let mut scratch = AnalysisScratch::new();

    for analyzer in [&fold_only, &fold_preserve] {
        for doc in docs {
            let mut pipe = analyzer.pipeline(doc, &mut scratch);
            let _ = drain_checksum(&mut pipe);
        }
    }

    let (count, bytes, total_tokens) = measure_allocs(|| {
        let mut total = 0usize;
        for _ in 0..rounds() {
            for analyzer in [&fold_only, &fold_preserve] {
                for doc in docs {
                    let mut pipe = analyzer.pipeline(doc, &mut scratch);
                    total += drain_checksum(&mut pipe).0;
                }
            }
        }
        total
    });

    assert_eq!(count, 0);
    assert_eq!(bytes, 0);
    assert!(total_tokens > 0);
}
