//! Retry wrapper with deterministic exponential backoff + jitter, deadline, and cancellation.
//!
//! [`RetryingObjectStore`] wraps any [`QuorixObjectStore`] and retries ONLY
//! transient retryable errors ([`ObjectStoreError::Throttled503`], [`ObjectStoreError::Timeout`],
//! [`ObjectStoreError::PartialRead`]). CAS conflicts (`412 PreconditionFailed`), `AlreadyExists`,
//! `NotFound`, and `Cancelled` are returned immediately without retrying.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

use std::fmt;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quorix_common::{BoxFuture, OsRng, QuorixClock, QuorixRng, SimRng, SystemClock};
use tokio::sync::watch;

use crate::object_store_client::{
    ObjectMeta, ObjectStoreError, PutCasMode, PutObjectResult, QuorixObjectStore,
};

/// Retry policy for [`RetryingObjectStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObjectRetryPolicy {
    /// Maximum total attempts per operation (includes the initial attempt; minimum 1).
    pub max_attempts: usize,
    /// Base exponential backoff delay in milliseconds.
    pub base_delay_ms: u64,
    /// Maximum backoff delay cap in milliseconds (before jitter).
    pub max_delay_ms: u64,
    /// Overall operation deadline in milliseconds; `0` disables the deadline.
    pub total_deadline_ms: u64,
}

impl Default for ObjectRetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 5,
            base_delay_ms: 25,
            max_delay_ms: 1_000,
            total_deadline_ms: 10_000,
        }
    }
}

impl ObjectRetryPolicy {
    /// Creates a policy with the given limits.
    #[must_use]
    pub const fn new(
        max_attempts: usize,
        base_delay_ms: u64,
        max_delay_ms: u64,
        total_deadline_ms: u64,
    ) -> Self {
        Self {
            max_attempts,
            base_delay_ms,
            max_delay_ms,
            total_deadline_ms,
        }
    }
}

/// Capability token backed by `tokio::sync::watch` that cancels in-flight retries immediately.
#[derive(Debug, Clone)]
pub struct ObjectCancelToken {
    tx: Arc<watch::Sender<bool>>,
    rx: watch::Receiver<bool>,
}

impl Default for ObjectCancelToken {
    fn default() -> Self {
        Self::new()
    }
}

impl ObjectCancelToken {
    /// Creates a fresh non-cancelled token.
    #[must_use]
    pub fn new() -> Self {
        let (tx, rx) = watch::channel(false);
        Self {
            tx: Arc::new(tx),
            rx,
        }
    }

    /// Signals cancellation to all waiters and future retry attempts.
    pub fn cancel(&self) {
        self.tx.send_replace(true);
    }

    /// Returns whether cancellation has been signalled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        *self.rx.borrow()
    }

    /// Subscribes a fresh watch receiver to cancellation transitions.
    #[must_use]
    pub fn subscribe(&self) -> watch::Receiver<bool> {
        self.rx.clone()
    }
}

/// Cumulative retry telemetry reported by [`RetryingObjectStore::stats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ObjectRetryStats {
    /// Total attempts across all operations.
    pub attempts: u64,
    /// Total retries scheduled after retryable failures.
    pub retries: u64,
    /// Total operations that eventually succeeded.
    pub successes: u64,
    /// Total operations that returned an error (retryable or not).
    pub failures: u64,
    /// Total operations aborted by [`ObjectCancelToken`].
    pub cancelled: u64,
    /// Total operations aborted because `total_deadline_ms` elapsed.
    pub deadline_exceeded: u64,
    /// Total scheduled backoff delay in milliseconds.
    pub total_backoff_ms: u64,
    /// Attempt count used by the most recently completed operation.
    pub last_attempts: u64,
}

/// Wrapper adding bounded retries with exponential backoff + jitter to any object store.
pub struct RetryingObjectStore {
    inner: Arc<dyn QuorixObjectStore>,
    policy: ObjectRetryPolicy,
    clock: Arc<dyn QuorixClock>,
    rng: Mutex<Box<dyn QuorixRng + Send>>,
    cancel_token: Mutex<Option<ObjectCancelToken>>,
    stats: Mutex<ObjectRetryStats>,
}

impl fmt::Debug for RetryingObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RetryingObjectStore")
            .field("inner", &self.inner)
            .field("policy", &self.policy)
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl RetryingObjectStore {
    /// Creates a wrapper using a seeded [`SimRng`] for deterministic jitter.
    #[must_use]
    pub fn new(
        inner: Arc<dyn QuorixObjectStore>,
        policy: ObjectRetryPolicy,
        clock: Arc<dyn QuorixClock>,
        seed: u64,
    ) -> Self {
        Self::with_rng(inner, policy, clock, Box::new(SimRng::from_seed(seed)))
    }

    /// Creates a production wrapper using [`SystemClock`] and [`OsRng`].
    #[must_use]
    pub fn production(inner: Arc<dyn QuorixObjectStore>, policy: ObjectRetryPolicy) -> Self {
        Self::with_rng(
            inner,
            policy,
            Arc::new(SystemClock::new()),
            Box::new(OsRng::new()),
        )
    }

    /// Creates a wrapper with a custom injected RNG.
    #[must_use]
    pub fn with_rng(
        inner: Arc<dyn QuorixObjectStore>,
        policy: ObjectRetryPolicy,
        clock: Arc<dyn QuorixClock>,
        rng: Box<dyn QuorixRng + Send>,
    ) -> Self {
        Self {
            inner,
            policy,
            clock,
            rng: Mutex::new(rng),
            cancel_token: Mutex::new(None),
            stats: Mutex::new(ObjectRetryStats::default()),
        }
    }

    /// Attaches a cancellation token to all operations on this wrapper.
    #[must_use]
    pub fn with_cancel_token(self, token: ObjectCancelToken) -> Self {
        self.set_cancel_token(Some(token));
        self
    }

    /// Replaces (or clears) the cancellation token used by this wrapper.
    pub fn set_cancel_token(&self, token: Option<ObjectCancelToken>) {
        *lock(&self.cancel_token) = token;
    }

    /// Returns the policy configured on this wrapper.
    #[must_use]
    pub fn policy(&self) -> ObjectRetryPolicy {
        self.policy
    }

    /// Returns a snapshot of cumulative retry telemetry.
    #[must_use]
    pub fn stats(&self) -> ObjectRetryStats {
        *lock(&self.stats)
    }

    /// Resets cumulative retry telemetry counters.
    pub fn reset_stats(&self) {
        *lock(&self.stats) = ObjectRetryStats::default();
    }

    fn jitter_delay_ms(&self, raw_ms: u64) -> u64 {
        if raw_ms == 0 {
            return 0;
        }
        let low = raw_ms.div_ceil(2);
        let span = raw_ms - low + 1;
        let mut rng = lock(&self.rng);
        low.saturating_add(rng.gen_range_u64(span))
    }

    fn raw_backoff_ms(&self, attempt: u64) -> u64 {
        let exponent = attempt.saturating_sub(1).min(31) as u32;
        let factor = 1u64 << exponent;
        self.policy
            .base_delay_ms
            .saturating_mul(factor)
            .min(self.policy.max_delay_ms)
    }

    fn record_success(&self, attempts: u64) {
        let mut stats = lock(&self.stats);
        stats.attempts = stats.attempts.saturating_add(attempts);
        stats.successes = stats.successes.saturating_add(1);
        stats.last_attempts = attempts;
    }

    fn record_failure(&self, attempts: u64) {
        let mut stats = lock(&self.stats);
        stats.attempts = stats.attempts.saturating_add(attempts);
        stats.failures = stats.failures.saturating_add(1);
        stats.last_attempts = attempts;
    }

    fn record_cancelled(&self, attempts: u64) {
        let mut stats = lock(&self.stats);
        stats.attempts = stats.attempts.saturating_add(attempts);
        stats.cancelled = stats.cancelled.saturating_add(1);
        stats.last_attempts = attempts;
    }

    fn record_deadline(&self, attempts: u64) {
        let mut stats = lock(&self.stats);
        stats.attempts = stats.attempts.saturating_add(attempts);
        stats.deadline_exceeded = stats.deadline_exceeded.saturating_add(1);
        stats.last_attempts = attempts;
    }

    fn record_retry_scheduled(&self) {
        let mut stats = lock(&self.stats);
        stats.retries = stats.retries.saturating_add(1);
    }

    fn record_backoff_ms(&self, delay_ms: u64) {
        let mut stats = lock(&self.stats);
        stats.total_backoff_ms = stats.total_backoff_ms.saturating_add(delay_ms);
    }

    fn execute<'a, T, F>(
        &'a self,
        path: String,
        mut call: F,
    ) -> BoxFuture<'a, Result<T, ObjectStoreError>>
    where
        T: Send + 'a,
        F: FnMut() -> BoxFuture<'a, Result<T, ObjectStoreError>> + Send + 'a,
    {
        Box::pin(async move {
            let policy = self.policy;
            let max_attempts = policy.max_attempts.max(1) as u64;
            let cancel = lock(&self.cancel_token).clone();
            let start_clock_ns = self.clock.monotonic_nanos();
            let mut logical_elapsed_ms: u64 = 0;
            let mut attempts: u64 = 0;

            loop {
                if cancel.as_ref().is_some_and(ObjectCancelToken::is_cancelled) {
                    self.record_cancelled(attempts);
                    return Err(ObjectStoreError::Cancelled { path });
                }

                if policy.total_deadline_ms > 0 {
                    let clock_elapsed_ms =
                        self.clock.monotonic_nanos().saturating_sub(start_clock_ns) / 1_000_000;
                    if clock_elapsed_ms >= policy.total_deadline_ms
                        || logical_elapsed_ms >= policy.total_deadline_ms
                    {
                        self.record_deadline(attempts);
                        return Err(ObjectStoreError::Timeout {
                            path,
                            elapsed_ms: clock_elapsed_ms.max(logical_elapsed_ms),
                        });
                    }
                }

                attempts = attempts.saturating_add(1);
                let result = call().await;
                match result {
                    Ok(value) => {
                        self.record_success(attempts);
                        return Ok(value);
                    }
                    Err(err) => {
                        if !err.is_retryable() || attempts >= max_attempts {
                            self.record_failure(attempts);
                            return Err(err);
                        }

                        let raw_delay_ms = self.raw_backoff_ms(attempts);
                        let delay_ms = self.jitter_delay_ms(raw_delay_ms);
                        if policy.total_deadline_ms > 0 {
                            let next_logical = logical_elapsed_ms.saturating_add(delay_ms);
                            let clock_elapsed_ms =
                                self.clock.monotonic_nanos().saturating_sub(start_clock_ns)
                                    / 1_000_000;
                            if next_logical >= policy.total_deadline_ms
                                || clock_elapsed_ms >= policy.total_deadline_ms
                            {
                                self.record_deadline(attempts);
                                return Err(ObjectStoreError::Timeout {
                                    path,
                                    elapsed_ms: clock_elapsed_ms.max(next_logical),
                                });
                            }
                        }

                        self.record_retry_scheduled();
                        let cancelled = wait_delay_ms(delay_ms, cancel.as_ref()).await;
                        if cancelled || cancel.as_ref().is_some_and(ObjectCancelToken::is_cancelled)
                        {
                            self.record_cancelled(attempts);
                            return Err(ObjectStoreError::Cancelled { path });
                        }
                        self.record_backoff_ms(delay_ms);
                        logical_elapsed_ms = logical_elapsed_ms.saturating_add(delay_ms);
                    }
                }
            }
        })
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

async fn wait_delay_ms(delay_ms: u64, cancel: Option<&ObjectCancelToken>) -> bool {
    if cancel.is_some_and(ObjectCancelToken::is_cancelled) {
        return true;
    }
    if delay_ms == 0 {
        tokio::task::yield_now().await;
        return cancel.is_some_and(ObjectCancelToken::is_cancelled);
    }
    match cancel {
        None => {
            tokio::time::sleep(Duration::from_millis(delay_ms)).await;
            false
        }
        Some(token) => {
            let mut rx = token.subscribe();
            if *rx.borrow() {
                return true;
            }
            let sleep = tokio::time::sleep(Duration::from_millis(delay_ms));
            tokio::pin!(sleep);
            tokio::select! {
                () = &mut sleep => *rx.borrow(),
                changed = rx.changed() => changed.is_ok() && *rx.borrow(),
            }
        }
    }
}

impl QuorixObjectStore for RetryingObjectStore {
    fn put_bytes<'a>(
        &'a self,
        path: &str,
        data: Vec<u8>,
        mode: PutCasMode,
    ) -> BoxFuture<'a, Result<PutObjectResult, ObjectStoreError>> {
        let path_owned = path.to_string();
        let call_path = path_owned.clone();
        self.execute(path_owned, move || {
            let call_path = call_path.clone();
            let data = data.clone();
            self.inner.put_bytes(&call_path, data, mode.clone())
        })
    }

    fn put_multipart<'a>(
        &'a self,
        path: &str,
        chunks: Vec<Vec<u8>>,
        mode: PutCasMode,
    ) -> BoxFuture<'a, Result<PutObjectResult, ObjectStoreError>> {
        let path_owned = path.to_string();
        let call_path = path_owned.clone();
        self.execute(path_owned, move || {
            let call_path = call_path.clone();
            let chunks = chunks.clone();
            self.inner.put_multipart(&call_path, chunks, mode.clone())
        })
    }

    fn get_bytes<'a>(
        &'a self,
        path: &str,
    ) -> BoxFuture<'a, Result<(Vec<u8>, ObjectMeta), ObjectStoreError>> {
        let path_owned = path.to_string();
        let call_path = path_owned.clone();
        self.execute(path_owned, move || {
            let call_path = call_path.clone();
            self.inner.get_bytes(&call_path)
        })
    }

    fn get_range<'a>(
        &'a self,
        path: &str,
        range: Range<u64>,
    ) -> BoxFuture<'a, Result<Vec<u8>, ObjectStoreError>> {
        let path_owned = path.to_string();
        let call_path = path_owned.clone();
        self.execute(path_owned, move || {
            let call_path = call_path.clone();
            self.inner.get_range(&call_path, range.clone())
        })
    }

    fn head<'a>(&'a self, path: &str) -> BoxFuture<'a, Result<ObjectMeta, ObjectStoreError>> {
        let path_owned = path.to_string();
        let call_path = path_owned.clone();
        self.execute(path_owned, move || {
            let call_path = call_path.clone();
            self.inner.head(&call_path)
        })
    }

    fn list_prefix<'a>(
        &'a self,
        prefix: &str,
    ) -> BoxFuture<'a, Result<Vec<ObjectMeta>, ObjectStoreError>> {
        let prefix_owned = prefix.to_string();
        let call_prefix = prefix_owned.clone();
        self.execute(prefix_owned, move || {
            let call_prefix = call_prefix.clone();
            self.inner.list_prefix(&call_prefix)
        })
    }

    fn persist_deletes<'a>(&'a self, prefix: &str) -> BoxFuture<'a, Result<(), ObjectStoreError>> {
        // A failed sync is not retried: a second one can succeed without having written.
        self.inner.persist_deletes(prefix)
    }

    fn delete<'a>(&'a self, path: &str) -> BoxFuture<'a, Result<(), ObjectStoreError>> {
        let path_owned = path.to_string();
        let call_path = path_owned.clone();
        self.execute(path_owned, move || {
            let call_path = call_path.clone();
            self.inner.delete(&call_path)
        })
    }
}
