//! Bounded persistent-pool parallelism helpers shared by query, aggregation, and search crates.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use quorix_common::{QuorixError, QuorixResult};

#[cfg(test)]
thread_local! {
    static FORCE_SEQUENTIAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test hook to force sequential execution for parity assertions on the current thread.
#[cfg(test)]
pub(crate) fn set_force_sequential(force: bool) {
    FORCE_SEQUENTIAL.with(|cell| cell.set(force));
}

/// Returns `true` when the current thread has requested sequential execution in tests.
#[inline]
pub(crate) fn sequential_forced() -> bool {
    #[cfg(test)]
    {
        FORCE_SEQUENTIAL.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Minimum total segment document count before multi-segment fan-out is worthwhile.
pub const PARALLEL_MIN_SEGMENT_DOCS: u64 = 16_384;

/// Maximum worker threads used per search or aggregation request.
pub const PARALLEL_MAX_THREADS: usize = 8;

/// Returns the hardware thread count, read once per process.
///
/// `std::thread::available_parallelism` re-reads cgroup files on Linux on every call, which is
/// too expensive for per-request callers.
#[must_use]
pub fn available_cores() -> usize {
    static CORES: OnceLock<usize> = OnceLock::new();
    *CORES.get_or_init(|| {
        thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
    })
}

static IN_FLIGHT_SEARCHES: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// Per-thread registration state: `(nesting depth, in-flight budget returned to the owner)`.
    static REQUEST_REGISTRATION: std::cell::Cell<(u32, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// RAII guard tracking active concurrent searches for load-adaptive intra-segment fan-out.
///
/// The guard is re-entrant per thread: while a guard is alive on a thread, entering again on
/// that same thread (for example the aggregation load scope nested inside a search that already
/// holds a guard) does not increment the in-flight counter a second time and returns the same
/// budget as the outermost guard. The counter is decremented when the outermost guard drops.
/// The guard is deliberately `!Send` so that registration always drops on the thread that made it.
pub struct InFlightSearchGuard {
    _not_send: std::marker::PhantomData<*const ()>,
}

impl InFlightSearchGuard {
    /// Registers the current request and returns `(guard, in_flight)`; nested calls on the same
    /// thread reuse the outermost registration and its `in_flight` budget.
    #[inline]
    #[must_use]
    pub fn enter() -> (Self, usize) {
        let in_flight = REQUEST_REGISTRATION.with(|cell| {
            let (depth, budget) = cell.get();
            if depth > 0 {
                cell.set((depth.saturating_add(1), budget));
                budget
            } else {
                let prev = IN_FLIGHT_SEARCHES.fetch_add(1, Ordering::AcqRel);
                let budget = prev.saturating_add(1);
                cell.set((1, budget));
                budget
            }
        });
        (
            Self {
                _not_send: std::marker::PhantomData,
            },
            in_flight,
        )
    }
}

impl Drop for InFlightSearchGuard {
    #[inline]
    fn drop(&mut self) {
        REQUEST_REGISTRATION.with(|cell| {
            let (depth, budget) = cell.get();
            if depth <= 1 {
                cell.set((0, 0));
                IN_FLIGHT_SEARCHES.fetch_sub(1, Ordering::AcqRel);
            } else {
                cell.set((depth - 1, budget));
            }
        });
    }
}

/// Returns the number of searches currently registered through [`InFlightSearchGuard`].
#[inline]
#[must_use]
pub fn in_flight_searches() -> usize {
    IN_FLIGHT_SEARCHES.load(Ordering::Acquire)
}

fn query_thread_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        if cfg!(miri) {
            return None;
        }
        let cores = available_cores().clamp(1, PARALLEL_MAX_THREADS);
        if cores <= 1 {
            return None;
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(cores)
            .stack_size(quorix_common::WORKER_THREAD_STACK_SIZE)
            .thread_name(|idx| format!("quorix-query-{idx}"))
            .build()
            .ok()
    })
    .as_ref()
}

/// Returns the bounded worker count for `item_count` independent work items.
#[must_use]
pub fn parallel_worker_count(item_count: usize) -> usize {
    if item_count <= 1 || cfg!(miri) {
        return 1;
    }
    let cores = available_cores();
    cores.min(PARALLEL_MAX_THREADS).min(item_count).max(1)
}

/// Returns the load-adapted worker count bounded by `cap`, [`PARALLEL_MAX_THREADS`],
/// `item_count`, and `cores / in_flight.max(1)`.
#[must_use]
pub fn adaptive_worker_count(item_count: usize, cap: usize, in_flight: usize) -> usize {
    if item_count <= 1 || cap <= 1 || cfg!(miri) {
        return 1;
    }
    let cores = available_cores();
    let load = in_flight.max(1);
    let budget = cores / load;
    budget
        .min(cap)
        .min(PARALLEL_MAX_THREADS)
        .min(item_count)
        .max(1)
}

/// Executes `f(worker_idx)` for `worker_idx` in `0..workers` on the persistent query pool,
/// running worker `0` inline on the calling thread and returning results in worker-index order.
///
/// With `workers <= 1` (or under Miri / pool init failure), executes inline on the calling thread.
/// Panics inside any worker are caught and converted to [`QuorixError::Internal`].
pub fn parallel_run_workers<T, F>(workers: usize, f: F) -> Vec<QuorixResult<T>>
where
    T: Send,
    F: Fn(usize) -> QuorixResult<T> + Sync,
{
    if workers == 0 {
        return Vec::new();
    }
    let moment = crate::moment::fixed();
    let invoke = |worker_idx: usize| -> QuorixResult<T> {
        let work = || crate::moment::at(moment, || f(worker_idx));
        match catch_unwind(AssertUnwindSafe(work)) {
            Ok(res) => res,
            Err(_) => Err(QuorixError::Internal {
                reason: format!("parallel query worker {worker_idx} panicked"),
                caused_by: None,
            }),
        }
    };
    if workers == 1 || cfg!(miri) {
        return vec![invoke(0)];
    }
    let Some(pool) = query_thread_pool() else {
        return (0..workers).map(invoke).collect();
    };
    let mut slots: Vec<Option<QuorixResult<T>>> = (0..workers).map(|_| None).collect();
    let invoke_ref = &invoke;
    // `in_place_scope` runs this closure (and therefore worker 0) on the calling thread instead of
    // moving it onto a pool thread and blocking the caller.
    pool.in_place_scope(|scope| {
        let Some((first, rest)) = slots.split_first_mut() else {
            return;
        };
        for (offset, slot) in rest.iter_mut().enumerate() {
            let worker_idx = offset + 1;
            scope.spawn(move |_| {
                *slot = Some(invoke_ref(worker_idx));
            });
        }
        *first = Some(invoke_ref(0));
    });
    slots
        .into_iter()
        .enumerate()
        .map(|(idx, slot)| {
            slot.unwrap_or_else(|| {
                Err(QuorixError::Internal {
                    reason: format!("parallel query worker {idx} did not produce a result"),
                    caused_by: None,
                })
            })
        })
        .collect()
}

/// Maps `f` over `0..item_count` using up to [`PARALLEL_MAX_THREADS`] workers from the
/// persistent query thread pool.
///
/// Results are returned in ascending item-index order so downstream merges remain deterministic.
/// Callers that need strict sequential execution for tiny inputs should check
/// [`PARALLEL_MIN_SEGMENT_DOCS`] before calling this helper.
pub fn parallel_map_indices<T, F>(item_count: usize, f: F) -> Vec<QuorixResult<T>>
where
    T: Send,
    F: Fn(usize) -> QuorixResult<T> + Sync,
{
    if item_count == 0 {
        return Vec::new();
    }
    let workers = parallel_worker_count(item_count);
    if workers <= 1 {
        return (0..item_count).map(&f).collect();
    }

    let next = AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<QuorixResult<T>>>> = (0..item_count)
        .map(|_| std::sync::Mutex::new(None))
        .collect();
    let _ = parallel_run_workers(workers, |_| {
        loop {
            let idx = next.fetch_add(1, Ordering::Relaxed);
            if idx >= item_count {
                break;
            }
            let result = match catch_unwind(AssertUnwindSafe(|| f(idx))) {
                Ok(res) => res,
                Err(_) => Err(QuorixError::Internal {
                    reason: format!(
                        "parallel segment worker panicked while processing index {idx}"
                    ),
                    caused_by: None,
                }),
            };
            if let Some(slot) = slots.get(idx) {
                *slot
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(result);
            }
        }
        Ok(())
    });

    slots
        .into_iter()
        .enumerate()
        .map(|(idx, slot)| {
            slot.into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .unwrap_or_else(|| {
                    Err(QuorixError::Internal {
                        reason: format!(
                            "parallel segment worker panicked while processing index {idx}"
                        ),
                        caused_by: None,
                    })
                })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_zero_runs_on_the_calling_thread_and_order_is_kept() {
        let caller = thread::current().id();
        let out = parallel_run_workers(4, |idx| Ok((idx, thread::current().id())));
        assert_eq!(out.len(), 4);
        for (pos, res) in out.into_iter().enumerate() {
            let (idx, tid) = res.expect("worker result");
            assert_eq!(idx, pos);
            if pos == 0 {
                assert_eq!(tid, caller, "worker 0 must run on the calling thread");
            }
        }
    }

    #[test]
    fn worker_panics_become_errors() {
        let out = parallel_run_workers(3, |idx| {
            assert!(idx != 2, "boom");
            Ok(idx)
        });
        assert!(matches!(out[0], Ok(0)));
        assert!(matches!(out[1], Ok(1)));
        assert!(matches!(out[2], Err(QuorixError::Internal { .. })));
    }

    #[test]
    fn parallel_map_indices_keeps_prior_results_and_errors_when_another_item_panics() {
        // Under work-stealing, a specific index (like 0) is not guaranteed to be followed by a
        // second item on the same thread. By the pigeonhole principle, with strictly more items
        // than PARALLEL_MAX_THREADS, at least one worker must process at least two items.
        // Record the first index each worker returns Err on, then panic on the first second item
        // processed by any worker and verify that worker's earlier Err is preserved.
        thread_local! {
            static FIRST_ERR_IDX: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
        }
        let panicked = std::sync::atomic::AtomicBool::new(false);
        let pair = std::sync::OnceLock::new();
        let items = PARALLEL_MAX_THREADS + 2;
        let out = parallel_map_indices(items, |idx| {
            let prior = FIRST_ERR_IDX.with(std::cell::Cell::get);
            if let Some(first_idx) = prior {
                if !panicked.swap(true, Ordering::AcqRel) {
                    let _ = pair.set((first_idx, idx));
                    panic!("boom on {idx}");
                }
                return Ok(idx);
            }
            FIRST_ERR_IDX.with(|cell| cell.set(Some(idx)));
            Err(QuorixError::IllegalArgument {
                reason: format!("item {idx} error"),
            })
        });
        assert_eq!(out.len(), items);
        let &(err_idx, panic_idx) = pair
            .get()
            .expect("pigeonhole guarantees a worker processes two items");
        assert!(
            matches!(&out[err_idx], Err(QuorixError::IllegalArgument { reason }) if reason == &format!("item {err_idx} error")),
            "item {err_idx} lost its real error: {:?}",
            out[err_idx]
        );
        assert!(
            matches!(&out[panic_idx], Err(QuorixError::Internal { reason, .. }) if reason.contains("panicked")),
            "item {panic_idx} did not report its panic: {:?}",
            out[panic_idx]
        );
        let panic_count = out
            .iter()
            .filter(|r| matches!(r, Err(QuorixError::Internal { reason, .. }) if reason.contains("panicked")))
            .count();
        assert_eq!(
            panic_count, 1,
            "expected exactly 1 panicked item, got {panic_count}: {out:?}"
        );
    }

    #[test]
    fn in_flight_guard_is_reentrant_per_thread() {
        // Run on a fresh thread so the thread-local registration starts clean.
        thread::spawn(|| {
            let (outer, outer_budget) = InFlightSearchGuard::enter();
            assert!(outer_budget >= 1);
            let (inner, inner_budget) = InFlightSearchGuard::enter();
            assert_eq!(
                inner_budget, outer_budget,
                "nested enter must reuse the budget"
            );
            drop(inner);
            // The outer registration must survive the nested drop.
            let (again, again_budget) = InFlightSearchGuard::enter();
            assert_eq!(again_budget, outer_budget);
            drop(again);
            drop(outer);
            // After the outermost drop the thread registers afresh.
            let (fresh, fresh_budget) = InFlightSearchGuard::enter();
            assert!(fresh_budget >= 1);
            drop(fresh);
        })
        .join()
        .expect("thread");
    }
}
