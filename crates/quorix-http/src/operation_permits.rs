//! The operation permit of a shard.
//!
//! Applying replicated operations holds the permit shared, from the check of the primary term
//! to the end of the apply. Raising the primary term takes it alone, so a batch of an old
//! primary that passed the term check cannot be applied after a newer term was set: the raise
//! waits for it, and every later batch sees the new term. Writers that wait for the exclusive
//! permit go first, so a steady stream of applies cannot starve a raise.

use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Longest time a raise of the term waits for the applies that run.
pub(crate) const EXCLUSIVE_WAIT: Duration = Duration::from_secs(60);

#[derive(Debug, Default)]
struct PermitState {
    shared: usize,
    exclusive: bool,
    exclusive_waiting: usize,
}

/// Shared and exclusive permits of one shard.
#[derive(Debug, Default)]
pub(crate) struct OperationPermits {
    state: Mutex<PermitState>,
    changed: Condvar,
}

/// Held while operations are applied; any number may exist at once.
#[derive(Debug)]
pub(crate) struct SharedPermit<'a> {
    permits: &'a OperationPermits,
}

/// Held while the term changes; nothing else holds a permit meanwhile.
#[derive(Debug)]
pub(crate) struct ExclusivePermit<'a> {
    permits: &'a OperationPermits,
}

impl OperationPermits {
    pub(crate) const fn new() -> Self {
        Self {
            state: Mutex::new(PermitState {
                shared: 0,
                exclusive: false,
                exclusive_waiting: 0,
            }),
            changed: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, PermitState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Takes a shared permit, waiting while the exclusive permit is held or wanted.
    pub(crate) fn acquire_shared(&self) -> SharedPermit<'_> {
        let mut state = self.lock();
        while state.exclusive || state.exclusive_waiting > 0 {
            state = self.changed.wait(state).unwrap_or_else(|p| p.into_inner());
        }
        state.shared += 1;
        SharedPermit { permits: self }
    }

    /// Whether a request for the exclusive permit waits.
    #[cfg(test)]
    pub(crate) fn exclusive_is_waiting(&self) -> bool {
        self.lock().exclusive_waiting > 0
    }

    /// Takes a shared permit if that needs no wait.
    #[cfg(test)]
    pub(crate) fn try_shared(&self) -> Option<SharedPermit<'_>> {
        let mut state = self.lock();
        if state.exclusive || state.exclusive_waiting > 0 {
            return None;
        }
        state.shared += 1;
        Some(SharedPermit { permits: self })
    }

    /// Takes the exclusive permit, waiting until `limit` for the shared ones to end.
    /// `None` when they did not end in time.
    pub(crate) fn acquire_exclusive(&self, limit: Duration) -> Option<ExclusivePermit<'_>> {
        let deadline = Instant::now().checked_add(limit);
        let mut state = self.lock();
        state.exclusive_waiting += 1;
        let acquired = loop {
            if !state.exclusive && state.shared == 0 {
                state.exclusive = true;
                break true;
            }
            let wait = match deadline {
                Some(deadline) => {
                    let left = deadline.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        break false;
                    }
                    left
                }
                None => Duration::from_secs(3600),
            };
            state = self
                .changed
                .wait_timeout(state, wait)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        };
        state.exclusive_waiting -= 1;
        if !acquired {
            // Applies that waited behind this request may go on.
            self.changed.notify_all();
        }
        // Built only when it was acquired: dropping a permit takes the lock held here.
        acquired.then(|| ExclusivePermit { permits: self })
    }

    /// Takes the exclusive permit if that needs no wait.
    #[cfg(test)]
    pub(crate) fn try_exclusive(&self) -> Option<ExclusivePermit<'_>> {
        let mut state = self.lock();
        if state.exclusive || state.shared > 0 {
            return None;
        }
        state.exclusive = true;
        Some(ExclusivePermit { permits: self })
    }
}

impl Drop for SharedPermit<'_> {
    fn drop(&mut self) {
        let mut state = self.permits.lock();
        state.shared -= 1;
        if state.shared == 0 {
            self.permits.changed.notify_all();
        }
    }
}

impl Drop for ExclusivePermit<'_> {
    fn drop(&mut self) {
        let mut state = self.permits.lock();
        state.exclusive = false;
        self.permits.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exclusive_waits_for_shared_and_shared_waits_for_exclusive() {
        let permits = OperationPermits::new();
        let first = permits.try_shared().expect("shared");
        let second = permits.try_shared().expect("a second shared one");
        assert!(permits.try_exclusive().is_none());
        drop(first);
        assert!(permits.try_exclusive().is_none());
        drop(second);
        let exclusive = permits.try_exclusive().expect("exclusive");
        assert!(permits.try_shared().is_none());
        assert!(permits.try_exclusive().is_none());
        drop(exclusive);
        assert!(permits.try_shared().is_some());
    }

    #[test]
    fn exclusive_that_gives_up_leaves_the_permits_usable() {
        let permits = OperationPermits::new();
        let shared = permits.try_shared().expect("shared");
        assert!(permits.acquire_exclusive(Duration::ZERO).is_none());
        // The failed request no longer holds back new applies.
        assert!(permits.try_shared().is_some());
        drop(shared);
        assert!(permits.acquire_exclusive(Duration::ZERO).is_some());
    }

    #[test]
    fn a_waiting_exclusive_request_goes_before_new_shared_ones() {
        let permits = std::sync::Arc::new(OperationPermits::new());
        let shared = permits.try_shared().expect("shared");
        let waiting = std::sync::Arc::clone(&permits);
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            started_tx.send(()).expect("signal");
            let got = waiting.acquire_exclusive(EXCLUSIVE_WAIT);
            got.is_some()
        });
        started_rx.recv().expect("thread started");
        // The thread registers its wish under the lock; wait for that state, not for time.
        let guard = Instant::now();
        while permits.lock().exclusive_waiting == 0 {
            assert!(
                guard.elapsed() < Duration::from_secs(60),
                "the thread never waited"
            );
            std::thread::yield_now();
        }
        assert!(permits.try_shared().is_none());
        drop(shared);
        assert!(handle.join().expect("thread"));
        assert!(permits.try_shared().is_some());
    }
}
