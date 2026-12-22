//! Clock-skew-independent request deadline propagated as relative `remaining_timeout_ms`.
//!
//! Deadlines are anchored exclusively to the local monotonic [`tokio::time::Instant`]. No
//! wall-clock (`SystemTime`) value ever crosses the wire, so skewed NTP clocks between the
//! coordinator and a data node cannot prematurely expire a valid request.

use quorix_common::{QuorixError, QuorixResult};
use tokio::time::{Duration, Instant};

/// Monotonic request deadline derived from a relative `remaining_timeout_ms` budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestDeadline {
    deadline: Instant,
}

impl RequestDeadline {
    /// Creates a deadline anchored to the local monotonic clock with `remaining_timeout_ms`
    /// of budget left. A zero budget produces an already-expired deadline.
    #[must_use]
    pub fn from_remaining_ms(remaining_timeout_ms: u32) -> Self {
        let now = Instant::now();
        let budget = Duration::from_millis(u64::from(remaining_timeout_ms));
        let deadline = now.checked_add(budget).unwrap_or(now);
        Self { deadline }
    }

    /// Creates a deadline from an explicit monotonic instant.
    #[must_use]
    pub const fn from_deadline(deadline: Instant) -> Self {
        Self { deadline }
    }

    /// Returns the underlying monotonic deadline instant.
    #[must_use]
    pub const fn deadline(&self) -> Instant {
        self.deadline
    }

    /// Returns the remaining budget, saturating at zero once the deadline has passed.
    #[must_use]
    pub fn remaining(&self) -> Duration {
        self.deadline.saturating_duration_since(Instant::now())
    }

    /// Returns the remaining budget in milliseconds, rounded up for any positive sub-millisecond
    /// remainder and saturating at `0` once expired.
    #[must_use]
    pub fn remaining_ms(&self) -> u32 {
        let remaining = self.remaining();
        if remaining.is_zero() {
            return 0;
        }
        let millis = remaining.as_millis();
        if millis == 0 {
            return 1;
        }
        u32::try_from(millis).unwrap_or(u32::MAX)
    }

    /// Returns `true` once the monotonic deadline has elapsed.
    #[must_use]
    pub fn is_expired(&self) -> bool {
        Instant::now() >= self.deadline
    }

    /// Computes the `remaining_timeout_ms` value to put on the wire for the next hop.
    ///
    /// Fails with [`QuorixError::Timeout`] when the budget is already exhausted or does not
    /// exceed `min_hop_reserve_ms`, avoiding pointless upstream work on an expired request.
    pub fn for_next_hop(&self, min_hop_reserve_ms: u32) -> QuorixResult<u32> {
        let remaining = self.remaining_ms();
        if remaining == 0 || remaining <= min_hop_reserve_ms {
            return Err(QuorixError::Timeout {
                reason: format!(
                    "request deadline expired before next hop (remaining={remaining}ms, reserve={min_hop_reserve_ms}ms)"
                ),
            });
        }
        Ok(remaining)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_remaining_is_expired_and_rejected() {
        let deadline = RequestDeadline::from_remaining_ms(0);
        assert!(deadline.is_expired());
        assert_eq!(deadline.remaining_ms(), 0);
        assert!(matches!(
            deadline.for_next_hop(0),
            Err(QuorixError::Timeout { .. })
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn next_hop_reserve_rejects_insufficient_budget() {
        let deadline = RequestDeadline::from_remaining_ms(1000);
        assert!(deadline.for_next_hop(0).is_ok());
        assert!(matches!(
            deadline.for_next_hop(5000),
            Err(QuorixError::Timeout { .. })
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn remaining_ms_follows_the_clock() {
        let deadline = RequestDeadline::from_remaining_ms(120);
        assert_eq!(deadline.remaining_ms(), 120);
        tokio::time::advance(Duration::from_millis(40)).await;
        assert_eq!(deadline.remaining_ms(), 80);
        assert!(!deadline.is_expired());
        tokio::time::advance(Duration::from_millis(80)).await;
        assert!(deadline.is_expired());
        assert_eq!(deadline.remaining_ms(), 0);
    }
}
