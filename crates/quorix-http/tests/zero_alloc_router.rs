//! Verifies zero heap allocations on ASCII fast-paths of `PriorityDfaRouter`.
//!
//! Own program: it replaces the global allocator to count allocations.

#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};

use quorix_http::{HttpMethod, MethodMask, PriorityDfaRouter, RouteError};

struct CountingAllocator;

static ACTIVE_COUNTERS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[inline]
fn record_alloc() {
    if ACTIVE_COUNTERS.load(Ordering::Relaxed) == 0 {
        return;
    }
    let _ = TRACKING.try_with(|tracking| {
        if tracking.get() {
            let _ = ALLOC_COUNT.try_with(|count| {
                count.set(count.get() + 1);
            });
        }
    });
}

// SAFETY: Delegates all allocation and deallocation operations directly to
// `std::alloc::System` with identical layouts and pointers, only incrementing a
// non-allocating thread-local counter when explicitly armed.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: Caller satisfies `GlobalAlloc::alloc` preconditions for `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller satisfies `GlobalAlloc::dealloc` preconditions for `System`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: Caller satisfies `GlobalAlloc::alloc_zeroed` preconditions for `System`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        // SAFETY: Caller satisfies `GlobalAlloc::realloc` preconditions for `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

struct TrackingGuard;

impl Drop for TrackingGuard {
    fn drop(&mut self) {
        let _ = TRACKING.try_with(|tracking| tracking.set(false));
        ACTIVE_COUNTERS.fetch_sub(1, Ordering::Relaxed);
    }
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize) {
    ACTIVE_COUNTERS.fetch_add(1, Ordering::Relaxed);
    ALLOC_COUNT.with(|count| count.set(0));
    TRACKING.with(|tracking| tracking.set(true));
    let _guard = TrackingGuard;
    let out = black_box(f());
    let allocs = ALLOC_COUNT.with(Cell::get);
    drop(_guard);
    (out, allocs)
}

#[test]
fn counting_allocator_detects_heap_allocations() {
    let (_boxed, box_allocs) = measure_allocs(|| Box::new(42usize));
    assert!(box_allocs >= 1, "expected Box::new to allocate on heap");

    let router = PriorityDfaRouter::new();
    let (matched, pct_allocs) =
        measure_allocs(|| router.match_route(HttpMethod::Put, "/idx/_doc/folder%2Ffile.txt"));
    let matched = matched.expect("percent-encoded route should match");
    assert_eq!(matched.params.get("id"), Some("folder/file.txt"));
    assert!(
        pct_allocs >= 1,
        "expected percent-encoded slow-path to allocate decoded Cow::Owned segment"
    );
}

#[test]
fn ascii_fast_paths_perform_zero_heap_allocations() {
    let router = PriorityDfaRouter::new();

    let cases = [
        // Root
        (HttpMethod::Get, "/", "/"),
        (HttpMethod::Head, "/", "/"),
        (HttpMethod::Options, "/", "/"),
        // Static actions
        (HttpMethod::Get, "/_search", "/_search"),
        (HttpMethod::Post, "/_bulk", "/_bulk"),
        (HttpMethod::Get, "/_cat/indices", "/_cat/indices"),
        (HttpMethod::Get, "/_cluster/health", "/_cluster/health"),
        // Index _search
        (HttpMethod::Get, "/logs-2026/_search", "/{index}/_search"),
        (HttpMethod::Post, "/logs-2026/_search/", "/{index}/_search"),
        // Meta-index and special segment-0 targets
        (HttpMethod::Get, "/_all/_search", "/{index}/_search"),
        (
            HttpMethod::Get,
            "/_all,-secret-*/_search",
            "/{index}/_search",
        ),
        (HttpMethod::Get, "/-excl,logs-*/_search", "/{index}/_search"),
        (
            HttpMethod::Get,
            "/.opensearch-dashboards/_search",
            "/{index}/_search",
        ),
        (
            HttpMethod::Get,
            "/remoteA:logs-*/_search",
            "/{index}/_search",
        ),
        // Underscore params after action literals
        (HttpMethod::Get, "/idx/_doc/_123", "/{index}/_doc/{id}"),
        (
            HttpMethod::Get,
            "/_mapping/field/_id,_source",
            "/_mapping/field/{fields}",
        ),
        // PATCH security APIs
        (
            HttpMethod::Patch,
            "/_plugins/_security/api/internalusers/alice",
            "/_plugins/_security/api/internalusers/{username}",
        ),
        (
            HttpMethod::Patch,
            "/_opendistro/_security/api/roles/admin",
            "/_opendistro/_security/api/roles/{role}",
        ),
        // Implicit HEAD fallback
        (HttpMethod::Head, "/_search", "/_search"),
    ];

    for (method, uri, expected_template) in cases {
        let (res, allocs) = measure_allocs(|| router.match_route(method, uri));
        let matched = res.unwrap_or_else(|err| panic!("failed for {method} {uri}: {err}"));
        assert_eq!(matched.route.path_template, expected_template);
        assert_eq!(allocs, 0, "expected 0 heap allocations for {method} {uri}");
    }

    let (err_405, allocs_405) =
        measure_allocs(|| router.match_route(HttpMethod::Delete, "/_search"));
    assert_eq!(
        err_405,
        Err(RouteError::MethodNotAllowed {
            allowed: MethodMask::GET | MethodMask::POST,
        })
    );
    assert_eq!(allocs_405, 0, "expected 0 heap allocations for 405 path");

    let (err_404, allocs_404) =
        measure_allocs(|| router.match_route(HttpMethod::Get, "/_does_not_exist"));
    assert_eq!(err_404, Err(RouteError::NotFound));
    assert_eq!(allocs_404, 0, "expected 0 heap allocations for 404 path");
}
