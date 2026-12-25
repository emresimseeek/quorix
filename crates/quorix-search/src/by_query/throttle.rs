//! Token-bucket rate limiter and live `_rethrottle` registry.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use hashbrown::HashMap;
use quorix_common::{CancellationToken, QuorixError, QuorixResult, SecurityContext};
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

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
    throttled_until_ms: u64,
}

struct ThrottleInner {
    state: Mutex<ThrottleState>,
    notify: Notify,
    throttled_millis: AtomicU64,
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
        Self {
            inner: Arc::new(ThrottleInner {
                state: Mutex::new(ThrottleState {
                    rps: normalized,
                    next_available: Instant::now(),
                    throttled_until_ms: 0,
                }),
                notify: Notify::new(),
                throttled_millis: AtomicU64::new(0),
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

    /// Returns the current remaining throttle wait in milliseconds (best-effort snapshot).
    #[must_use]
    pub fn throttled_until_millis(&self) -> u64 {
        self.inner
            .state
            .lock()
            .map(|g| g.throttled_until_ms)
            .unwrap_or(0)
    }

    /// Live-updates the rate limit and wakes any sleeping waiters immediately so speedup
    /// takes effect without waiting for the previous long sleep to expire.
    pub fn rethrottle(&self, new_rps: f64) {
        let normalized = normalize_rps(new_rps);
        if let Ok(mut guard) = self.inner.state.lock() {
            guard.rps = normalized;
            guard.next_available = Instant::now();
            guard.throttled_until_ms = 0;
        }
        self.inner.notify.notify_waiters();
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
        if items == 0 {
            return Ok(0);
        }

        let mut total_slept_ms = 0u64;
        let wait_start = Instant::now();

        loop {
            if cancel.is_cancelled() {
                return Err(QuorixError::TaskCancelled {
                    reason: "task cancelled while throttled".to_owned(),
                });
            }

            let wait_dur = {
                let mut guard = self.inner.state.lock().map_err(|_| QuorixError::Internal {
                    reason: "ThrottleHandle mutex poisoned".to_owned(),
                    caused_by: None,
                })?;

                if guard.rps <= 0.0 {
                    guard.throttled_until_ms = 0;
                    return Ok(total_slept_ms);
                }

                let now = Instant::now();
                let interval = Duration::from_secs_f64((items as f64) / guard.rps);
                let scheduled = if guard.next_available > now {
                    guard.next_available
                } else {
                    now
                };

                if scheduled <= now {
                    guard.next_available = now + interval;
                    guard.throttled_until_ms = 0;
                    return Ok(total_slept_ms);
                }

                let remaining = scheduled.duration_since(now);
                guard.throttled_until_ms = remaining.as_millis().min(u128::from(u64::MAX)) as u64;
                remaining
            };

            let notified = self.inner.notify.notified();
            tokio::select! {
                () = wait_cancelled(cancel) => {
                    let slept = wait_start.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
                    let delta = slept.saturating_sub(total_slept_ms);
                    self.inner.throttled_millis.fetch_add(delta, Ordering::Relaxed);
                    return Err(QuorixError::TaskCancelled {
                        reason: "task cancelled while throttled".to_owned(),
                    });
                }
                () = tokio::time::sleep(wait_dur) => {
                    let slept = wait_start.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
                    let delta = slept.saturating_sub(total_slept_ms);
                    total_slept_ms = slept;
                    self.inner.throttled_millis.fetch_add(delta, Ordering::Relaxed);
                }
                () = notified => {
                    let slept = wait_start.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
                    let delta = slept.saturating_sub(total_slept_ms);
                    total_slept_ms = slept;
                    self.inner.throttled_millis.fetch_add(delta, Ordering::Relaxed);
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
}
