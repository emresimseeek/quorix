//! Token-bucket rate limiter and live `_rethrottle` registry.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hashbrown::HashMap;
use quorix_common::{CancellationToken, QuorixError, QuorixResult, SecurityContext};
use serde::{Deserialize, Serialize};
use tokio::sync::watch;
use tokio::time::Instant;

use crate::tasks::{NodeTasksInfo, TaskRegistry};

/// Sentinel value representing unlimited throughput (`requests_per_second <= 0`).
pub const UNLIMITED_RPS: f64 = -1.0;

/// Maximum delay added by throttling (`WorkerBulkByScrollTaskState.MAX_THROTTLE_WAIT_TIME`).
pub const MAX_THROTTLE_WAIT_TIME: Duration = Duration::from_secs(3600);

/// Completes once `cancel` is signalled, polling every 25 ms because
/// [`CancellationToken`] is a synchronous atomic flag with no async waker.
pub async fn wait_cancelled(cancel: &CancellationToken) {
    while !cancel.is_cancelled() {
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

/// Normalizes a caller-supplied `requests_per_second` (`<= 0` or non-finite -> `-1.0`).
#[must_use]
pub fn normalize_rps(rps: f64) -> f64 {
    if !rps.is_finite() || rps <= 0.0 {
        UNLIMITED_RPS
    } else {
        rps
    }
}

struct ThrottleState {
    rps: f64,
    next_available: Instant,
    /// When the current sleep started (or was reset by a speedup/equal `_rethrottle`).
    wait_started: Option<Instant>,
    /// Incremented whenever `_rethrottle` reschedules or cancels the active wait.
    generation: u64,
}

struct ThrottleInner {
    state: Mutex<ThrottleState>,
    gen_tx: watch::Sender<u64>,
    throttled_millis: AtomicU64,
    #[cfg(test)]
    before_sleep_hook: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

/// Shared, thread-safe token-bucket rate controller supporting live `_rethrottle`.
#[derive(Clone)]
pub struct ThrottleHandle {
    inner: Arc<ThrottleInner>,
}

impl std::fmt::Debug for ThrottleHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThrottleHandle")
            .field("requests_per_second", &self.requests_per_second())
            .field("throttled_millis", &self.throttled_millis())
            .finish()
    }
}

impl ThrottleHandle {
    /// Creates a new throttle controller with the given requests-per-second rate.
    /// Values `<= 0.0` or non-finite configure unlimited throughput (`-1.0`).
    #[must_use]
    pub fn new(rps: f64) -> Self {
        let normalized = normalize_rps(rps);
        let (gen_tx, _) = watch::channel(0u64);
        Self {
            inner: Arc::new(ThrottleInner {
                state: Mutex::new(ThrottleState {
                    rps: normalized,
                    next_available: Instant::now(),
                    wait_started: None,
                    generation: 0,
                }),
                gen_tx,
                throttled_millis: AtomicU64::new(0),
                #[cfg(test)]
                before_sleep_hook: Mutex::new(None),
            }),
        }
    }

    /// Returns the currently configured rate (`-1.0` when unlimited).
    #[must_use]
    pub fn requests_per_second(&self) -> f64 {
        self.inner
            .state
            .lock()
            .map(|g| g.rps)
            .unwrap_or(UNLIMITED_RPS)
    }

    /// Returns the cumulative milliseconds spent sleeping due to throttling.
    #[must_use]
    pub fn throttled_millis(&self) -> u64 {
        self.inner.throttled_millis.load(Ordering::Relaxed)
    }

    /// Returns the current remaining throttle wait in milliseconds.
    #[must_use]
    pub fn throttled_until_millis(&self) -> u64 {
        let Ok(guard) = self.inner.state.lock() else {
            return 0;
        };
        if guard.wait_started.is_none() || guard.rps <= 0.0 {
            return 0;
        }
        guard
            .next_available
            .saturating_duration_since(Instant::now())
            .as_millis()
            .min(u128::from(u64::MAX)) as u64
    }

    /// Live-updates the rate limit matching OpenSearch `DelayedPrepareBulkRequest.rethrottle`:
    /// - Unlimited (`<= 0`): cancels the current wait immediately without charging elapsed time.
    /// - Lower rate (`0 < new < old`): leaves the current wait intact; applies from the next batch.
    /// - Equal or higher rate (`new >= old`): scales the remaining wait by `old / new` and
    ///   restarts the elapsed wait clock from now.
    pub fn rethrottle(&self, new_rps: f64) {
        let normalized = normalize_rps(new_rps);
        if let Ok(mut guard) = self.inner.state.lock() {
            let old_rps = guard.rps;
            guard.rps = normalized;
            let now = Instant::now();
            if normalized <= 0.0 {
                guard.next_available = now;
                guard.wait_started = None;
                guard.generation = guard.generation.wrapping_add(1);
                // Publish while holding the mutex so a waiter that drops the lock and
                // enters `wait_for` afterwards always observes the new generation.
                self.inner.gen_tx.send_replace(guard.generation);
            } else if guard.next_available > now && old_rps > 0.0 && normalized >= old_rps {
                let remaining = guard.next_available.duration_since(now);
                let scaled = remaining
                    .mul_f64(old_rps / normalized)
                    .min(MAX_THROTTLE_WAIT_TIME);
                guard.next_available = now + scaled;
                if guard.wait_started.is_some() {
                    guard.wait_started = Some(now);
                }
                guard.generation = guard.generation.wrapping_add(1);
                self.inner.gen_tx.send_replace(guard.generation);
            }
        }
    }

    /// Returns the throttle wait duration to add to the next scroll keep-alive so the scroll
    /// context does not expire while waiting on throttling.
    ///
    /// Matches OpenSearch `WorkerBulkByScrollTaskState.throttleWaitTime`, capped at
    /// [`MAX_THROTTLE_WAIT_TIME`]. When a previous batch already scheduled a longer wait, that
    /// remaining wait is honored so shrinking batches cannot expire early either.
    #[must_use]
    pub fn wait_time_for(&self, items: u64) -> Duration {
        let Ok(guard) = self.inner.state.lock() else {
            return Duration::ZERO;
        };
        if !guard.rps.is_finite() || guard.rps <= 0.0 {
            return Duration::ZERO;
        }
        let now = Instant::now();
        let remaining = guard.next_available.saturating_duration_since(now);
        let batch_wait = if items == 0 {
            Duration::ZERO
        } else {
            let secs = (items as f64) / guard.rps;
            if !secs.is_finite() || secs <= 0.0 {
                Duration::ZERO
            } else {
                Duration::try_from_secs_f64(secs).unwrap_or(MAX_THROTTLE_WAIT_TIME)
            }
        };
        remaining.max(batch_wait).min(MAX_THROTTLE_WAIT_TIME)
    }

    /// Acquires permission to process `items` documents under the current rate limit.
    ///
    /// Returns `Ok(slept_ms)` or `Err(QuorixError::TaskCancelled)` if `cancel` fires while waiting.
    pub async fn acquire_batch(&self, items: u64, cancel: &CancellationToken) -> QuorixResult<u64> {
        self.acquire_inner(items, cancel, false).await
    }

    /// Waits for the throttle delay of a completed batch of `items` documents, matching OpenSearch
    /// `WorkerBulkByScrollTaskState`: `throttled_millis` counts a delay only once it completes,
    /// and cancellation zeroes `throttled_until_millis` without adding the interrupted wait.
    pub async fn wait_after_batch(
        &self,
        items: u64,
        cancel: &CancellationToken,
    ) -> QuorixResult<u64> {
        self.acquire_inner(items, cancel, true).await
    }

    async fn acquire_inner(
        &self,
        items: u64,
        cancel: &CancellationToken,
        wait_now: bool,
    ) -> QuorixResult<u64> {
        if items == 0 {
            return Ok(0);
        }

        let mut scheduled_wait = false;
        let mut wait_start = Instant::now();
        let mut seen_gen = 0u64;
        let mut gen_rx = self.inner.gen_tx.subscribe();

        loop {
            if cancel.is_cancelled() {
                if let Ok(mut guard) = self.inner.state.lock() {
                    guard.wait_started = None;
                }
                return Err(QuorixError::TaskCancelled {
                    reason: "task cancelled while throttled".to_owned(),
                });
            }

            let (wait_dur, lock_gen) = {
                let mut guard = self.inner.state.lock().map_err(|_| QuorixError::Internal {
                    reason: "ThrottleHandle mutex poisoned".to_owned(),
                    caused_by: None,
                })?;

                if guard.rps <= 0.0 {
                    guard.wait_started = None;
                    return Ok(0);
                }

                let now = Instant::now();
                let interval =
                    Duration::from_secs_f64((items as f64) / guard.rps).min(MAX_THROTTLE_WAIT_TIME);
                let scheduled = if wait_now && !scheduled_wait {
                    scheduled_wait = true;
                    let next = guard.next_available.max(now) + interval;
                    guard.next_available = next;
                    guard.wait_started = Some(now);
                    wait_start = now;
                    seen_gen = guard.generation;
                    next
                } else if guard.next_available > now {
                    if guard.wait_started.is_none() {
                        guard.wait_started = Some(now);
                        wait_start = now;
                        seen_gen = guard.generation;
                    } else if guard.generation != seen_gen {
                        wait_start = guard.wait_started.unwrap_or(now);
                        seen_gen = guard.generation;
                    }
                    guard.next_available
                } else {
                    now
                };

                if scheduled <= now {
                    if !wait_now {
                        guard.next_available = now + interval;
                    }
                    guard.wait_started = None;
                    return Ok(0);
                }

                (scheduled.duration_since(now), guard.generation)
            };

            #[cfg(test)]
            if let Some(hook) = self
                .inner
                .before_sleep_hook
                .lock()
                .ok()
                .and_then(|mut g| g.take())
            {
                hook();
            }

            tokio::select! {
                () = wait_cancelled(cancel) => {
                    // Only finished delays count in throttled_millis; clear throttled_until_millis.
                    if let Ok(mut guard) = self.inner.state.lock() {
                        guard.wait_started = None;
                    }
                    return Err(QuorixError::TaskCancelled {
                        reason: "task cancelled while throttled".to_owned(),
                    });
                }
                () = tokio::time::sleep(wait_dur) => {
                    let mut guard = self.inner.state.lock().map_err(|_| QuorixError::Internal {
                        reason: "ThrottleHandle mutex poisoned".to_owned(),
                        caused_by: None,
                    })?;
                    if guard.rps <= 0.0 {
                        guard.wait_started = None;
                        return Ok(0);
                    }
                    if guard.generation != seen_gen {
                        // Rescheduled concurrently; loop to wait the new remaining time.
                        continue;
                    }
                    let slept = wait_start.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
                    self.inner.throttled_millis.fetch_add(slept, Ordering::Relaxed);
                    guard.wait_started = None;
                    return Ok(slept);
                }
                _ = gen_rx.wait_for(|&g| g != lock_gen) => {
                    // Rethrottle either set unlimited or rescheduled the wait; loop handles both.
                }
            }
        }
    }
}

/// Response payload returned by `_rethrottle`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RethrottleResponse {
    /// Updated task snapshot grouped by node (matches OpenSearch `_rethrottle` structure).
    pub nodes: BTreeMap<String, NodeTasksInfo>,
    /// Newly applied rate (`-1.0` for unlimited).
    pub requests_per_second: f32,
}

/// Node-local registry binding active task IDs to their live [`ThrottleHandle`].
pub struct RethrottleRegistry {
    handles: Mutex<HashMap<String, ThrottleHandle>>,
}

impl Default for RethrottleRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for RethrottleRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let count = self.handles.lock().map(|g| g.len()).unwrap_or(0);
        f.debug_struct("RethrottleRegistry")
            .field("active_handles", &count)
            .finish()
    }
}

impl RethrottleRegistry {
    /// Creates an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            handles: Mutex::new(HashMap::new()),
        }
    }

    /// Registers `handle` for `task_id`.
    pub fn register(&self, task_id: impl Into<String>, handle: ThrottleHandle) {
        if let Ok(mut guard) = self.handles.lock() {
            guard.insert(task_id.into(), handle);
        }
    }

    /// Removes the throttle handle for `task_id`.
    pub fn unregister(&self, task_id: &str) {
        if let Ok(mut guard) = self.handles.lock() {
            guard.remove(task_id);
        }
    }

    /// Looks up the live [`ThrottleHandle`] for `task_id`.
    #[must_use]
    pub fn get(&self, task_id: &str) -> Option<ThrottleHandle> {
        self.handles
            .lock()
            .ok()
            .and_then(|g| g.get(task_id).cloned())
    }

    /// Live-updates the rate limit of `task_id`, enforcing `SecurityContext` authorization
    /// via `task_registry`.
    pub fn rethrottle(
        &self,
        task_id: &str,
        new_rps: f64,
        task_registry: &TaskRegistry,
        sec: &SecurityContext,
    ) -> QuorixResult<RethrottleResponse> {
        // Authorize via TaskRegistry (returns Forbidden for other tenants, ResourceNotFound if missing).
        let mut task_resp = task_registry.get_task(task_id, true, sec)?;
        let handle = self
            .get(task_id)
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: format!("task [{task_id}] does not support rethrottling"),
            })?;

        handle.rethrottle(new_rps);
        let effective = handle.requests_per_second() as f32;
        if let Some(ref mut status) = task_resp.task.status {
            status.requests_per_second = effective;
            status.throttled_until_millis = handle.throttled_until_millis();
        }

        let node_id = task_resp.task.node.clone();
        let mut tasks = BTreeMap::new();
        tasks.insert(task_id.to_owned(), task_resp.task);

        let mut nodes = BTreeMap::new();
        nodes.insert(
            node_id,
            NodeTasksInfo {
                name: task_registry.node_name().to_owned(),
                roles: Vec::new(),
                tasks,
            },
        );

        Ok(RethrottleResponse {
            nodes,
            requests_per_second: effective,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn acquire_batch_cancels_while_waiting() {
        let throttle = ThrottleHandle::new(1.0);
        let cancel = CancellationToken::new();
        assert!(throttle.acquire_batch(10, &cancel).await.is_ok());
        let cancel_bg = cancel.clone();
        tokio::spawn(async move {
            tokio::task::yield_now().await;
            cancel_bg.cancel();
        });
        let err = throttle
            .acquire_batch(1, &cancel)
            .await
            .expect_err("must cancel");
        assert!(matches!(err, QuorixError::TaskCancelled { .. }));
        assert_eq!(throttle.throttled_millis(), 0);
        assert_eq!(throttle.throttled_until_millis(), 0);
    }

    #[tokio::test]
    async fn wait_after_batch_keeps_finished_delays_and_drops_interrupted_wait() {
        let throttle = ThrottleHandle::new(50.0); // 1 doc = 20ms
        let cancel = CancellationToken::new();
        assert!(throttle.wait_after_batch(3, &cancel).await.is_ok()); // ~60ms finished
        let finished = throttle.throttled_millis();
        assert!(
            finished >= 40,
            "expected finished wait >= 40ms, got {finished}"
        );
        assert_eq!(throttle.throttled_until_millis(), 0);

        let cancel_bg = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            cancel_bg.cancel();
        });
        let err = throttle
            .wait_after_batch(100, &cancel) // 2000ms wait, interrupted at ~50ms
            .await
            .expect_err("must cancel");
        assert!(matches!(err, QuorixError::TaskCancelled { .. }));
        assert_eq!(throttle.throttled_millis(), finished);
        assert_eq!(throttle.throttled_until_millis(), 0);
    }

    #[test]
    fn wait_time_for_matches_rate_and_caps_at_one_hour() {
        let unlimited = ThrottleHandle::new(-1.0);
        assert_eq!(unlimited.wait_time_for(1000), Duration::ZERO);

        let slow = ThrottleHandle::new(1.0);
        assert_eq!(slow.wait_time_for(0), Duration::ZERO);
        assert_eq!(slow.wait_time_for(1000), Duration::from_secs(1000));
        assert_eq!(slow.wait_time_for(10_000), MAX_THROTTLE_WAIT_TIME);
    }

    #[tokio::test(start_paused = true)]
    async fn rethrottle_slowdown_keeps_current_wait_and_applies_next_batch() {
        let throttle = ThrottleHandle::new(25.0); // 10 items = 400ms
        let cancel = CancellationToken::new();
        let bg = throttle.clone();
        let rt_task = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(80)).await;
            bg.rethrottle(1.0); // slowdown: must NOT wake current 400ms wait
            bg.throttled_until_millis()
        });
        let started = Instant::now();
        let slept = throttle.wait_after_batch(10, &cancel).await.expect("ok");
        let elapsed = started.elapsed();
        let until_after_rt = rt_task.await.expect("join");
        assert_eq!(until_after_rt, 320);
        assert_eq!(elapsed, Duration::from_millis(400));
        assert_eq!(slept, 400);
        assert_eq!(throttle.throttled_until_millis(), 0);
        assert_eq!(throttle.wait_time_for(10), Duration::from_secs(10));
    }

    #[tokio::test(start_paused = true)]
    async fn rethrottle_speedup_scales_remaining_wait_and_resets_elapsed() {
        let throttle = ThrottleHandle::new(5.0); // 10 items = 2000ms
        let cancel = CancellationToken::new();
        let bg = throttle.clone();
        let rt_task = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(200)).await;
            bg.rethrottle(50.0); // 10x faster: 1800ms * 0.1 = 180ms
            bg.throttled_until_millis()
        });
        let started = Instant::now();
        let slept = throttle.wait_after_batch(10, &cancel).await.expect("ok");
        let elapsed = started.elapsed();
        let until_after_rt = rt_task.await.expect("join");
        assert_eq!(until_after_rt, 180);
        assert_eq!(elapsed, Duration::from_millis(380));
        // OpenSearch counts only the rescheduled wait duration, not the pre-rethrottle portion.
        assert_eq!(slept, 180);
        assert_eq!(throttle.throttled_millis(), 180);
    }

    #[tokio::test(start_paused = true)]
    async fn rethrottle_unlimited_wakes_immediately_with_zero_throttled_millis() {
        let throttle = ThrottleHandle::new(5.0); // 10 items = 2000ms
        let cancel = CancellationToken::new();
        let bg = throttle.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(120)).await;
            bg.rethrottle(-1.0);
        });
        let started = Instant::now();
        let slept = throttle.wait_after_batch(10, &cancel).await.expect("ok");
        assert_eq!(started.elapsed(), Duration::from_millis(120));
        assert_eq!(slept, 0);
        assert_eq!(throttle.throttled_millis(), 0);
        assert_eq!(throttle.throttled_until_millis(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn rethrottle_equal_rate_keeps_remaining_wait_and_resets_elapsed() {
        let throttle = ThrottleHandle::new(5.0); // 10 items = 2000ms
        let cancel = CancellationToken::new();
        let bg = throttle.clone();
        let rt_task = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(300)).await;
            bg.rethrottle(5.0); // equal rate: 1700ms * 1.0 = 1700ms
            bg.throttled_until_millis()
        });
        let started = Instant::now();
        let slept = throttle.wait_after_batch(10, &cancel).await.expect("ok");
        let until_after_rt = rt_task.await.expect("join");
        assert_eq!(until_after_rt, 1700);
        assert_eq!(started.elapsed(), Duration::from_millis(2000));
        assert_eq!(slept, 1700);
    }

    #[tokio::test(start_paused = true)]
    async fn rethrottle_unlimited_between_wait_calc_and_select_is_not_lost() {
        let throttle = ThrottleHandle::new(5.0); // 10 items = 2000ms
        let cancel = CancellationToken::new();
        let bg = throttle.clone();
        *throttle.inner.before_sleep_hook.lock().expect("lock") =
            Some(Arc::new(move || bg.rethrottle(-1.0)));

        let started = Instant::now();
        let slept = throttle.wait_after_batch(10, &cancel).await.expect("ok");
        assert_eq!(started.elapsed(), Duration::ZERO);
        assert_eq!(slept, 0);
        assert_eq!(throttle.throttled_millis(), 0);
        assert_eq!(throttle.throttled_until_millis(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn rethrottle_speedup_between_wait_calc_and_select_applies_to_current_batch() {
        let throttle = ThrottleHandle::new(5.0); // 10 items = 2000ms
        let cancel = CancellationToken::new();
        let bg = throttle.clone();
        *throttle.inner.before_sleep_hook.lock().expect("lock") =
            Some(Arc::new(move || bg.rethrottle(50.0))); // 10x faster = 200ms

        let started = Instant::now();
        let slept = throttle.wait_after_batch(10, &cancel).await.expect("ok");
        assert_eq!(started.elapsed(), Duration::from_millis(200));
        assert_eq!(slept, 200);
        assert_eq!(throttle.throttled_millis(), 200);
    }
}
