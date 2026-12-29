//! Cooperative allocator trimming (100% safe Rust).
//!
//! Thread-caching allocators such as mimalloc keep free pages in the heap of the thread that
//! allocated them, and only that thread can hand them back to the arena. A collect issued from
//! one thread therefore never reaches the pages parked in another thread's heap.
//!
//! This module provides the thread-agnostic part of the scheme:
//!
//! * a process-wide *collector* function installed once by the binary (it wraps the allocator
//!   specific call and is the only place that needs FFI);
//! * a *collect epoch*: [`request_collect`] bumps it, and every long-lived worker thread calls
//!   [`run_requested_collect`] when it goes idle, which runs the collector once per epoch on that
//!   very thread;
//! * [`TrimScheduler`], the pure idle-detection state machine that decides when to bump the epoch
//!   and when to run the final program-wide purge.
//!
//! Without an installed collector every function is a cheap no-op.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

static COLLECTOR: OnceLock<fn()> = OnceLock::new();
static EPOCH: AtomicU64 = AtomicU64::new(0);
static PRESSURE_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Updates whether the node is currently under real-memory pressure so busy workers only serve
/// collect requests inline when memory is actually tight.
#[inline]
pub fn set_pressure_active(active: bool) {
    if PRESSURE_ACTIVE.load(Ordering::Relaxed) != active {
        PRESSURE_ACTIVE.store(active, Ordering::Release);
    }
}

/// Returns `true` when the most recent real-memory sample crossed the soft pressure mark.
#[inline]
#[must_use]
pub fn pressure_active() -> bool {
    PRESSURE_ACTIVE.load(Ordering::Acquire)
}

thread_local! {
    /// Epoch this thread already collected for. New threads start at the current epoch because
    /// their heap is empty.
    static SEEN_EPOCH: Cell<u64> = Cell::new(EPOCH.load(Ordering::Acquire));
}

/// Installs the allocator-specific collector. Returns `false` when one is already installed.
pub fn install_collector(collector: fn()) -> bool {
    COLLECTOR.set(collector).is_ok()
}

/// Returns `true` once a collector has been installed.
#[must_use]
pub fn collector_installed() -> bool {
    COLLECTOR.get().is_some()
}

/// Asks every cooperating worker thread to run the collector the next time it goes idle.
///
/// Returns the new epoch, or `None` when no collector is installed.
pub fn request_collect() -> Option<u64> {
    COLLECTOR.get()?;
    Some(EPOCH.fetch_add(1, Ordering::AcqRel) + 1)
}

/// Returns `true` when a collect was requested that the calling thread has not served yet.
#[must_use]
pub fn collect_requested() -> bool {
    COLLECTOR.get().is_some() && SEEN_EPOCH.with(|seen| seen.get() != EPOCH.load(Ordering::Acquire))
}

/// Runs the collector on the calling thread if a collect was requested since this thread last
/// served one. Returns `true` when the collector ran. Cheap (one relaxed-class atomic load) when
/// nothing was requested, so it may be called from every idle hook.
pub fn run_requested_collect() -> bool {
    let Some(collector) = COLLECTOR.get() else {
        return false;
    };
    let epoch = EPOCH.load(Ordering::Acquire);
    let due = SEEN_EPOCH.with(|seen| {
        let due = seen.get() != epoch;
        seen.set(epoch);
        due
    });
    if due {
        collector();
    }
    due
}

/// Runs the collector on the calling thread unconditionally (no-op without a collector).
pub fn collect_now() {
    if let Some(collector) = COLLECTOR.get() {
        collector();
    }
}

/// What the periodic tick must do after [`TrimScheduler::observe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrimAction {
    /// Nothing to do.
    None,
    /// The node went idle after activity: bump the epoch and wake idle pool workers.
    WakeWorkers,
    /// Workers had time to return their pages: run the final program-wide purge off the request
    /// path.
    FinalPurge,
}

/// Pure idle-detection state machine driven from an existing periodic tick.
///
/// After activity (`busy` or a changed operation counter) the scheduler waits `idle_after` without
/// further activity, emits [`TrimAction::WakeWorkers`] once, and `settle` later emits
/// [`TrimAction::FinalPurge`] once. New activity cancels a pending final purge and re-arms the
/// cycle. A node that was never active never triggers.
#[derive(Debug, Clone)]
pub struct TrimScheduler {
    idle_after: Duration,
    settle: Duration,
    seen_ops: u64,
    last_activity: Instant,
    dirty: bool,
    woke_at: Option<Instant>,
}

impl TrimScheduler {
    /// Creates a scheduler anchored at `now`.
    #[must_use]
    pub const fn new(idle_after: Duration, settle: Duration, now: Instant) -> Self {
        Self {
            idle_after,
            settle,
            seen_ops: 0,
            last_activity: now,
            dirty: false,
            woke_at: None,
        }
    }

    /// Feeds one tick sample: `ops` is a monotonic counter of write/refresh/merge activity and
    /// `busy` is `true` while a bulk request or merge is running.
    pub fn observe(&mut self, now: Instant, ops: u64, busy: bool) -> TrimAction {
        if busy || ops != self.seen_ops {
            self.seen_ops = ops;
            self.last_activity = now;
            self.dirty = true;
            self.woke_at = None;
            return TrimAction::None;
        }
        if let Some(woke_at) = self.woke_at {
            if now.saturating_duration_since(woke_at) >= self.settle {
                self.woke_at = None;
                return TrimAction::FinalPurge;
            }
            return TrimAction::None;
        }
        if self.dirty && now.saturating_duration_since(self.last_activity) >= self.idle_after {
            self.dirty = false;
            self.woke_at = Some(now);
            return TrimAction::WakeWorkers;
        }
        TrimAction::None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDLE: Duration = Duration::from_secs(2);
    const SETTLE: Duration = Duration::from_millis(500);

    fn at(base: Instant, ms: u64) -> Instant {
        base + Duration::from_millis(ms)
    }

    #[test]
    fn never_active_node_never_triggers() {
        let t0 = Instant::now();
        let mut s = TrimScheduler::new(IDLE, SETTLE, t0);
        for step in 0..40 {
            assert_eq!(s.observe(at(t0, step * 250), 0, false), TrimAction::None);
        }
    }

    #[test]
    fn triggers_once_after_idle_then_final_purge() {
        let t0 = Instant::now();
        let mut s = TrimScheduler::new(IDLE, SETTLE, t0);
        assert_eq!(s.observe(at(t0, 250), 5, true), TrimAction::None);
        assert_eq!(s.observe(at(t0, 500), 9, false), TrimAction::None);
        assert_eq!(s.observe(at(t0, 2_000), 9, false), TrimAction::None);
        assert_eq!(s.observe(at(t0, 2_500), 9, false), TrimAction::WakeWorkers);
        assert_eq!(s.observe(at(t0, 2_750), 9, false), TrimAction::None);
        assert_eq!(s.observe(at(t0, 3_000), 9, false), TrimAction::FinalPurge);
        for step in 0..40 {
            assert_eq!(
                s.observe(at(t0, 3_250 + step * 250), 9, false),
                TrimAction::None
            );
        }
    }

    #[test]
    fn activity_cancels_pending_final_purge_and_rearms() {
        let t0 = Instant::now();
        let mut s = TrimScheduler::new(IDLE, SETTLE, t0);
        assert_eq!(s.observe(at(t0, 0), 1, false), TrimAction::None);
        assert_eq!(s.observe(at(t0, 2_000), 1, false), TrimAction::WakeWorkers);
        assert_eq!(s.observe(at(t0, 2_250), 2, false), TrimAction::None);
        assert_eq!(s.observe(at(t0, 2_750), 2, false), TrimAction::None);
        assert_eq!(s.observe(at(t0, 4_250), 2, false), TrimAction::WakeWorkers);
        assert_eq!(s.observe(at(t0, 4_750), 2, false), TrimAction::FinalPurge);
    }

    #[test]
    fn busy_alone_counts_as_activity() {
        let t0 = Instant::now();
        let mut s = TrimScheduler::new(IDLE, SETTLE, t0);
        for step in 0..20 {
            assert_eq!(s.observe(at(t0, step * 250), 0, true), TrimAction::None);
        }
        // Last busy sample was at 4_750 ms.
        assert_eq!(s.observe(at(t0, 6_250), 0, false), TrimAction::None);
        assert_eq!(s.observe(at(t0, 6_750), 0, false), TrimAction::WakeWorkers);
    }
}
