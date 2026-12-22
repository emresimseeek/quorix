//! Per-IP sliding-window authentication rate limiter with bounded memory eviction.
//!
//! Driven by [`QuorixClock`] so both production (`SystemClock`) and deterministic simulation tests
//! (`SimClock`) work identically. Rejects rate-limited IPs in O(1) before requests ever reach the
//! isolated `auth` CPU thread pool.

use std::collections::{HashMap, VecDeque};
use std::net::IpAddr;
use std::sync::{Arc, Mutex};

use quorix_common::QuorixClock;

use crate::auth_pool::AuthError;

/// Default maximum failed authentication attempts allowed per window before lockout.
pub const DEFAULT_MAX_ATTEMPTS_PER_WINDOW: u32 = 10;

/// Default sliding window duration in milliseconds (60 seconds).
pub const DEFAULT_WINDOW_MS: u64 = 60_000;

/// Default lockout duration in milliseconds after exceeding the window threshold (60 seconds).
pub const DEFAULT_LOCKOUT_MS: u64 = 60_000;

/// Default upper bound on tracked IP addresses to prevent memory DoS from spoofed IPs.
pub const DEFAULT_MAX_TRACKED_IPS: usize = 65_536;

/// Configuration for [`IpAuthRateLimiter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IpRateLimitConfig {
    /// Maximum failed attempts permitted within `window_ms` before locking out the IP.
    pub max_attempts_per_window: u32,
    /// Sliding window width in milliseconds.
    pub window_ms: u64,
    /// Lockout duration in milliseconds once `max_attempts_per_window` is reached.
    pub lockout_ms: u64,
    /// Maximum number of IP entries retained in memory at once.
    pub max_tracked_ips: usize,
}

impl Default for IpRateLimitConfig {
    fn default() -> Self {
        Self {
            max_attempts_per_window: DEFAULT_MAX_ATTEMPTS_PER_WINDOW,
            window_ms: DEFAULT_WINDOW_MS,
            lockout_ms: DEFAULT_LOCKOUT_MS,
            max_tracked_ips: DEFAULT_MAX_TRACKED_IPS,
        }
    }
}

struct IpEntry {
    attempts_ms: VecDeque<u64>,
    locked_until_ms: Option<u64>,
    generation: u64,
}

struct LimiterState {
    entries: HashMap<IpAddr, IpEntry>,
    order: VecDeque<(IpAddr, u64)>,
    next_generation: u64,
}

/// Thread-safe, bounded per-IP sliding-window failed-attempt rate limiter.
pub struct IpAuthRateLimiter {
    clock: Arc<dyn QuorixClock>,
    config: IpRateLimitConfig,
    state: Mutex<LimiterState>,
}

impl std::fmt::Debug for IpAuthRateLimiter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IpAuthRateLimiter")
            .field("config", &self.config)
            .field("tracked_ips", &self.tracked_ip_count())
            .finish()
    }
}

impl IpAuthRateLimiter {
    /// Creates a new [`IpAuthRateLimiter`] using the supplied [`QuorixClock`].
    #[must_use]
    pub fn new(clock: Arc<dyn QuorixClock>, config: IpRateLimitConfig) -> Self {
        let initial_cap = config.max_tracked_ips.min(1024);
        Self {
            clock,
            config,
            state: Mutex::new(LimiterState {
                entries: HashMap::with_capacity(initial_cap),
                order: VecDeque::with_capacity(initial_cap),
                next_generation: 0,
            }),
        }
    }

    /// Returns the configured rate-limit parameters.
    #[must_use]
    pub const fn config(&self) -> IpRateLimitConfig {
        self.config
    }

    /// Returns the number of IP addresses currently tracked in memory.
    #[must_use]
    pub fn tracked_ip_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .len()
    }

    /// Checks whether `ip` is currently allowed to attempt authentication.
    ///
    /// Runs in O(1) time and returns `Err(AuthError::RateLimited { retry_after_ms })` if locked.
    pub fn check(&self, ip: IpAddr) -> Result<(), AuthError> {
        let now_ms = self.clock.now_unix_ms();
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if let Some(entry) = guard.entries.get_mut(&ip)
            && let Some(until_ms) = entry.locked_until_ms
        {
            if now_ms < until_ms {
                return Err(AuthError::RateLimited {
                    retry_after_ms: until_ms - now_ms,
                });
            }
            // Lockout expired; clear it lazily on access.
            entry.locked_until_ms = None;
        }
        Ok(())
    }

    /// Records a failed authentication attempt for `ip` and locks it out if the window threshold
    /// is reached.
    pub fn record_failure(&self, ip: IpAddr) {
        if self.config.max_tracked_ips == 0 || self.config.max_attempts_per_window == 0 {
            return;
        }

        let now_ms = self.clock.now_unix_ms();
        let window_start = now_ms.saturating_sub(self.config.window_ms);

        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if !guard.entries.contains_key(&ip) && guard.entries.len() >= self.config.max_tracked_ips {
            evict_one(&mut guard);
        }

        let generation = guard.next_generation;
        guard.next_generation = guard.next_generation.wrapping_add(1);

        let entry = guard.entries.entry(ip).or_insert_with(|| IpEntry {
            attempts_ms: VecDeque::new(),
            locked_until_ms: None,
            generation,
        });
        entry.generation = generation;

        if let Some(until_ms) = entry.locked_until_ms {
            if now_ms >= until_ms {
                entry.locked_until_ms = None;
            } else {
                // Already locked out; keep extending order generation only.
                guard.order.push_back((ip, generation));
                return;
            }
        }

        while let Some(&front) = entry.attempts_ms.front() {
            if front < window_start {
                entry.attempts_ms.pop_front();
            } else {
                break;
            }
        }

        entry.attempts_ms.push_back(now_ms);
        if entry.attempts_ms.len() >= self.config.max_attempts_per_window as usize {
            entry.attempts_ms.clear();
            entry.locked_until_ms = Some(now_ms.saturating_add(self.config.lockout_ms));
        }

        guard.order.push_back((ip, generation));
    }

    /// Clears failure history for `ip` after a successful authentication.
    pub fn record_success(&self, ip: IpAddr) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.entries.remove(&ip);
    }
}

fn evict_one(state: &mut LimiterState) {
    while let Some((candidate_ip, candidate_gen)) = state.order.pop_front() {
        let matches = state
            .entries
            .get(&candidate_ip)
            .is_some_and(|e| e.generation == candidate_gen);
        if matches {
            state.entries.remove(&candidate_ip);
            return;
        }
    }

    // Fallback in the unlikely case order deque was empty while entries is non-empty.
    if let Some(&any_ip) = state.entries.keys().next() {
        state.entries.remove(&any_ip);
    }
}
