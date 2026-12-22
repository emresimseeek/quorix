//! Bounded budget of helper threads shared by the sections of one segment merge.
//!
//! A merge that may use `parallelism` threads owns one [`ThreadBudget`] with
//! `parallelism - 1` helper permits (the calling thread is the first worker). Work that wants
//! to fan out acquires permits for the time it runs and returns them on drop, so the total
//! number of live merge threads never exceeds `parallelism`, whichever section asks.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::sync::Mutex;
use std::sync::PoisonError;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Counting budget of helper threads; see the module documentation.
#[derive(Debug)]
pub struct ThreadBudget {
    total: usize,
    available: AtomicUsize,
}

/// RAII guard holding `count` helper-thread permits of a [`ThreadBudget`].
#[derive(Debug)]
pub struct ThreadPermits<'a> {
    budget: &'a ThreadBudget,
    count: usize,
}

impl ThreadBudget {
    /// Creates a budget of `helper_threads` helper permits (not counting the calling thread).
    #[must_use]
    pub const fn new(helper_threads: usize) -> Self {
        Self {
            total: helper_threads,
            available: AtomicUsize::new(helper_threads),
        }
    }

    /// Creates a budget for a merge that may run on `parallelism` threads in total.
    #[must_use]
    pub const fn from_parallelism(parallelism: usize) -> Self {
        Self::new(parallelism.saturating_sub(1))
    }

    /// Returns the number of helper permits this budget was created with.
    #[must_use]
    pub const fn helper_threads(&self) -> usize {
        self.total
    }

    /// Returns the number of helper permits currently free.
    #[must_use]
    pub fn available(&self) -> usize {
        self.available.load(Ordering::Acquire)
    }

    /// Takes up to `want` permits without blocking; the guard may hold fewer than `want`
    /// (including zero) when other work is using them.
    #[must_use]
    pub fn try_acquire(&self, want: usize) -> ThreadPermits<'_> {
        let mut taken = 0;
        if want > 0 {
            let update = self
                .available
                .try_update(Ordering::AcqRel, Ordering::Acquire, |free| {
                    taken = free.min(want);
                    Some(free - taken)
                });
            if update.is_err() {
                taken = 0;
            }
        }
        ThreadPermits {
            budget: self,
            count: taken,
        }
    }
}

impl ThreadBudget {
    /// Applies `f` to every item, on the calling thread plus the helper threads this budget
    /// grants right now, and returns the results in item order.
    ///
    /// Items are claimed in ascending order. After a failure no further item is claimed, and the
    /// error of the lowest-indexed failing item is returned, so the outcome does not depend on
    /// scheduling. With no helper available everything runs on the calling thread.
    pub fn map_ordered<T, R, E, F>(&self, items: &[T], f: F) -> Result<Vec<R>, E>
    where
        T: Sync,
        R: Send,
        E: Send,
        F: Fn(&T) -> Result<R, E> + Sync,
    {
        let permits = self.try_acquire(items.len().saturating_sub(1));
        let next = AtomicUsize::new(0);
        let stop = AtomicBool::new(false);
        let done: Mutex<Vec<(usize, Result<R, E>)>> = Mutex::new(Vec::new());
        let work = || {
            let mut local = Vec::new();
            while !stop.load(Ordering::Acquire) {
                let idx = next.fetch_add(1, Ordering::AcqRel);
                let Some(item) = items.get(idx) else {
                    break;
                };
                let outcome = f(item);
                if outcome.is_err() {
                    stop.store(true, Ordering::Release);
                }
                local.push((idx, outcome));
            }
            done.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .extend(local);
        };
        if permits.count() == 0 {
            work();
        } else {
            std::thread::scope(|scope| {
                for _ in 0..permits.count() {
                    scope.spawn(work);
                }
                work();
            });
        }
        drop(permits);

        let mut results = done.into_inner().unwrap_or_else(PoisonError::into_inner);
        results.sort_unstable_by_key(|(idx, _)| *idx);
        results.into_iter().map(|(_, outcome)| outcome).collect()
    }
}

impl ThreadPermits<'_> {
    /// Number of permits held by this guard.
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }
}

impl Drop for ThreadPermits<'_> {
    fn drop(&mut self) {
        if self.count > 0 {
            self.budget
                .available
                .fetch_add(self.count, Ordering::AcqRel);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permits_are_bounded_and_returned_on_drop() {
        let budget = ThreadBudget::from_parallelism(4);
        assert_eq!(budget.helper_threads(), 3);
        let first = budget.try_acquire(2);
        assert_eq!(first.count(), 2);
        let second = budget.try_acquire(5);
        assert_eq!(second.count(), 1);
        let third = budget.try_acquire(1);
        assert_eq!(third.count(), 0);
        assert_eq!(budget.available(), 0);
        drop(first);
        assert_eq!(budget.available(), 2);
        drop(second);
        drop(third);
        assert_eq!(budget.available(), 3);
    }

    #[test]
    fn single_threaded_budget_never_grants_helpers() {
        let budget = ThreadBudget::from_parallelism(1);
        assert_eq!(budget.helper_threads(), 0);
        assert_eq!(budget.try_acquire(8).count(), 0);
        let zero = ThreadBudget::from_parallelism(0);
        assert_eq!(zero.helper_threads(), 0);
    }

    #[test]
    fn map_ordered_keeps_item_order_for_every_budget() {
        let items: Vec<u32> = (0..57).collect();
        for parallelism in [1, 2, 5] {
            let budget = ThreadBudget::from_parallelism(parallelism);
            let out: Result<Vec<u32>, ()> = budget.map_ordered(&items, |&n| Ok(n * 3));
            assert_eq!(
                out.expect("no failure"),
                items.iter().map(|n| n * 3).collect::<Vec<_>>()
            );
            assert_eq!(budget.available(), budget.helper_threads());
        }
        let budget = ThreadBudget::from_parallelism(3);
        let empty: Result<Vec<u32>, ()> = budget.map_ordered(&[] as &[u32], |&n| Ok(n));
        assert_eq!(empty, Ok(Vec::new()));
    }

    #[test]
    fn map_ordered_reports_the_lowest_failing_item() {
        let items: Vec<u32> = (0..64).collect();
        for parallelism in [1, 4] {
            let budget = ThreadBudget::from_parallelism(parallelism);
            let out: Result<Vec<u32>, u32> =
                budget.map_ordered(&items, |&n| if n % 10 == 7 { Err(n) } else { Ok(n) });
            assert_eq!(out, Err(7));
            assert_eq!(budget.available(), budget.helper_threads());
        }
    }

    #[test]
    fn concurrent_acquire_never_exceeds_total() {
        let budget = ThreadBudget::new(3);
        let peak = AtomicUsize::new(0);
        let held = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..200 {
                        let permits = budget.try_acquire(2);
                        let now =
                            held.fetch_add(permits.count(), Ordering::AcqRel) + permits.count();
                        peak.fetch_max(now, Ordering::AcqRel);
                        held.fetch_sub(permits.count(), Ordering::AcqRel);
                    }
                });
            }
        });
        assert!(peak.load(Ordering::Acquire) <= 3);
        assert_eq!(budget.available(), 3);
    }
}
