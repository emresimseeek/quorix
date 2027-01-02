//! Cooperative cancellation token with optional monotonic deadline.
//!
//! Designed for zero-allocation polling at every 1024-doc micro-batch boundary so cancelled or
//! timed-out searches abort within `< 50 us`. When no deadline is configured, [`Self::check`]
//! never touches [`Instant::now`], keeping cancellation tests 100% Miri-compatible.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::error::{QuorixError, QuorixResult};

/// Thread-safe cooperative cancellation token with an optional deadline.
#[derive(Clone, Debug, Default)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
    deadline: Option<Instant>,
}

impl CancellationToken {
    /// Creates an active token with no deadline.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an active token that times out at `deadline`.
    #[must_use]
    pub fn with_deadline(deadline: Instant) -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
            deadline: Some(deadline),
        }
    }

    /// Creates an active token that times out after `timeout` from now.
    #[must_use]
    pub fn with_timeout(timeout: Duration) -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
            deadline: Instant::now().checked_add(timeout),
        }
    }

    /// Derives a child token sharing this token's cancellation flag and taking the earlier of
    /// `self.deadline` and `deadline`.
    #[must_use]
    pub fn child_with_deadline(&self, deadline: Instant) -> Self {
        let effective = match self.deadline {
            Some(existing) => existing.min(deadline),
            None => deadline,
        };
        Self {
            cancelled: Arc::clone(&self.cancelled),
            deadline: Some(effective),
        }
    }

    /// Signals cancellation across this token and all clones/children.
    #[inline]
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Returns `true` if [`Self::cancel`] has been called on this token or any linked clone.
    #[inline]
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    /// Returns a reference to the underlying atomic cancellation flag.
    #[inline]
    #[must_use]
    pub fn cancel_flag(&self) -> &AtomicBool {
        &self.cancelled
    }

    /// Returns `true` if a deadline is configured and has elapsed.
    #[inline]
    #[must_use]
    pub fn is_timed_out(&self) -> bool {
        self.deadline.is_some_and(|d| Instant::now() >= d)
    }

    /// Returns the configured deadline, if any.
    #[inline]
    #[must_use]
    pub const fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    /// Checks cancellation and deadline, returning [`QuorixError::TaskCancelled`] or
    /// [`QuorixError::Timeout`] when triggered.
    #[inline]
    pub fn check(&self) -> QuorixResult<()> {
        if self.is_cancelled() {
            return Err(QuorixError::TaskCancelled {
                reason: "search task cancelled".to_owned(),
            });
        }
        if self.is_timed_out() {
            return Err(QuorixError::Timeout {
                reason: "search request timed out".to_owned(),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancel_propagates_across_clones() {
        let root = CancellationToken::new();
        let clone = root.clone();
        assert!(!root.is_cancelled());
        assert!(!clone.is_cancelled());
        assert!(clone.check().is_ok());
        assert_eq!(root.deadline(), None);

        root.cancel();
        assert!(root.is_cancelled());
        assert!(clone.is_cancelled());
        assert!(matches!(
            clone.check(),
            Err(QuorixError::TaskCancelled { .. })
        ));
    }

    #[cfg(not(miri))]
    #[test]
    fn child_with_deadline_picks_earlier_and_times_out() {
        let now = Instant::now();
        let parent = CancellationToken::with_deadline(now + Duration::from_secs(3 * 3600));
        let earlier = now + Duration::from_secs(3600);
        let child = parent.child_with_deadline(earlier);
        assert_eq!(child.deadline(), Some(earlier));
        assert!(child.check().is_ok());

        let later_child = child.child_with_deadline(now + Duration::from_secs(2 * 3600));
        assert_eq!(later_child.deadline(), Some(earlier));

        let expired = CancellationToken::with_deadline(now - Duration::from_millis(1));
        assert!(expired.is_timed_out());
        assert!(matches!(expired.check(), Err(QuorixError::Timeout { .. })));

        // Explicit cancel takes precedence over timeout.
        expired.cancel();
        assert!(matches!(
            expired.check(),
            Err(QuorixError::TaskCancelled { .. })
        ));

        parent.cancel();
        assert!(child.is_cancelled());
        assert!(later_child.is_cancelled());
    }

    #[test]
    fn error_envelopes_for_cancel_and_timeout() {
        let cancel_err = QuorixError::TaskCancelled {
            reason: "cancelled".to_owned(),
        };
        assert_eq!(cancel_err.status_code(), 400);
        assert_eq!(cancel_err.error_type(), "task_cancelled_exception");

        let timeout_err = QuorixError::Timeout {
            reason: "timed out".to_owned(),
        };
        assert_eq!(timeout_err.status_code(), 408);
        assert_eq!(timeout_err.error_type(), "timeout_exception");
    }
}
