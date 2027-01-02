//! The moment that `now` in date math stands for.
//!
//! A search reads the clock once: its indices, its aggregations and the other nodes that take part
//! in it must not see different moments, or a rounded `now` could name two days.

use std::cell::Cell;
use std::time::{SystemTime, UNIX_EPOCH};

thread_local! {
    static FIXED: Cell<Option<i64>> = const { Cell::new(None) };
    static CLOCK_READ: Cell<bool> = const { Cell::new(false) };
}

/// Milliseconds since the epoch: the moment of the search that runs on this thread, else the
/// clock.
#[must_use]
pub fn now_millis() -> i64 {
    CLOCK_READ.with(|cell| cell.set(true));
    fixed().unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()
            .and_then(|since| i64::try_from(since.as_millis()).ok())
            .unwrap_or(0)
    })
}

/// Runs `f` and reports whether `now_millis` was called on this thread during `f`.
pub fn track_clock_read<T>(f: impl FnOnce() -> T) -> (T, bool) {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            CLOCK_READ.with(|cell| cell.set(self.0));
        }
    }
    let prev = CLOCK_READ.with(|cell| cell.replace(false));
    let restore = Restore(prev);
    let out = f();
    let read = CLOCK_READ.with(Cell::get);
    drop(restore);
    if read {
        CLOCK_READ.with(|cell| cell.set(true));
    }
    (out, read)
}

/// The moment set by [`at`] on this thread.
#[must_use]
pub fn fixed() -> Option<i64> {
    FIXED.with(Cell::get)
}

/// Runs `f` with `now` standing for `millis`; `None` leaves it to the clock. The workers of
/// [`crate::parallel`] that `f` starts see the same moment.
pub fn at<T>(millis: Option<i64>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<i64>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FIXED.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(FIXED.with(|cell| cell.replace(millis)));
    f()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_moment_holds_for_the_call_and_its_workers() {
        let seen = at(Some(7), || {
            let inner = at(Some(9), now_millis);
            let workers = crate::parallel::parallel_run_workers(3, |_| Ok(now_millis()));
            (inner, workers, now_millis())
        });
        assert_eq!(seen.0, 9);
        assert!(seen.1.into_iter().all(|worker| worker.ok() == Some(7)));
        assert_eq!(seen.2, 7);
        assert_eq!(fixed(), None);
    }
}
