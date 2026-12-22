//! Tier-0 -> Tier-1 promotion tracking for Painless scripts.
//!
//! Tier-0 (register bytecode VM) starts immediately and serves the first
//! invocations of a script. Hot scripts are promoted to Tier-1 (Cranelift
//! JIT) once it has been invoked more than 64 times or has processed more than
//! 1,000 documents. This module tracks those counters lock-free with atomics
//! and exposes a small state machine so the Tier-1 compiler can be plugged in
//! asynchronously.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

/// Default invocation threshold: Tier-1 is requested on the 65th call
/// (`calls > 64`).
pub const DEFAULT_PROMOTION_CALL_THRESHOLD: u64 = 64;
/// Default document threshold: Tier-1 is requested on the 1,001st document
/// (`docs > 1_000`).
pub const DEFAULT_PROMOTION_DOC_THRESHOLD: u64 = 1_000;

/// Lifecycle of a script's execution tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TierPromotionState {
    /// Executing compiled Tier-0 register bytecode.
    Tier0 = 0,
    /// A Tier-1 compilation request has been latched; Tier-0 continues to
    /// serve invocations while Tier-1 code is prepared.
    PromotionRequested = 1,
    /// Tier-1 native code is ready and may be used for subsequent calls.
    Tier1Ready = 2,
}

impl TierPromotionState {
    fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::PromotionRequested,
            2 => Self::Tier1Ready,
            _ => Self::Tier0,
        }
    }

    /// Returns `true` when the script is still on Tier-0 (`Tier0` or waiting
    /// for a Tier-1 compilation request to complete).
    #[must_use]
    pub const fn is_tier0(self) -> bool {
        matches!(self, Self::Tier0 | Self::PromotionRequested)
    }

    /// Returns `true` when Tier-1 native code is ready.
    #[must_use]
    pub const fn is_tier1_ready(self) -> bool {
        matches!(self, Self::Tier1Ready)
    }
}

/// Decision returned after recording a call or processed document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PromotionDecision {
    /// Stay on Tier-0; thresholds have not been exceeded (or promotion was
    /// already requested by another thread).
    StayTier0,
    /// This observation crossed a threshold for the first time; the caller
    /// should enqueue Tier-1 compilation. The state is now
    /// [`TierPromotionState::PromotionRequested`].
    RequestPromotion,
}

impl PromotionDecision {
    /// Returns `true` when Tier-1 compilation should be scheduled.
    #[must_use]
    pub const fn should_promote(self) -> bool {
        matches!(self, Self::RequestPromotion)
    }
}

/// Configurable promotion thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromotionConfig {
    /// Maximum Tier-0 invocations before promotion is requested (`calls > threshold`).
    pub call_threshold: u64,
    /// Maximum Tier-0 processed documents before promotion is requested (`docs > threshold`).
    pub doc_threshold: u64,
}

impl Default for PromotionConfig {
    fn default() -> Self {
        Self {
            call_threshold: DEFAULT_PROMOTION_CALL_THRESHOLD,
            doc_threshold: DEFAULT_PROMOTION_DOC_THRESHOLD,
        }
    }
}

impl PromotionConfig {
    /// Creates a config with explicit thresholds.
    #[must_use]
    pub const fn new(call_threshold: u64, doc_threshold: u64) -> Self {
        Self {
            call_threshold,
            doc_threshold,
        }
    }
}

/// Lock-free per-script invocation and document counter with a promotion state
/// machine (`Tier0` -> `PromotionRequested` -> `Tier1Ready`).
#[derive(Debug)]
pub struct InvocationTracker {
    calls: AtomicU64,
    docs: AtomicU64,
    state: AtomicU8,
    config: PromotionConfig,
}

impl Default for InvocationTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl InvocationTracker {
    /// Creates a tracker with the default thresholds (`64` calls, `1_000` docs).
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(PromotionConfig::default())
    }

    /// Creates a tracker with explicit call/document thresholds.
    #[must_use]
    pub fn with_thresholds(call_threshold: u64, doc_threshold: u64) -> Self {
        Self::with_config(PromotionConfig::new(call_threshold, doc_threshold))
    }

    /// Creates a tracker with the supplied config.
    #[must_use]
    pub fn with_config(config: PromotionConfig) -> Self {
        Self {
            calls: AtomicU64::new(0),
            docs: AtomicU64::new(0),
            state: AtomicU8::new(TierPromotionState::Tier0 as u8),
            config,
        }
    }

    /// Returns the configured thresholds.
    #[must_use]
    pub const fn config(&self) -> PromotionConfig {
        self.config
    }

    /// Total invocations observed so far.
    #[must_use]
    pub fn calls(&self) -> u64 {
        self.calls.load(Ordering::Acquire)
    }

    /// Total documents observed so far.
    #[must_use]
    pub fn docs(&self) -> u64 {
        self.docs.load(Ordering::Acquire)
    }

    /// Current promotion state.
    #[must_use]
    pub fn state(&self) -> TierPromotionState {
        TierPromotionState::from_u8(self.state.load(Ordering::Acquire))
    }

    /// Returns `true` when Tier-1 compilation has been requested (or is ready).
    #[must_use]
    pub fn promotion_requested(&self) -> bool {
        self.state() != TierPromotionState::Tier0
    }

    /// Returns `true` when Tier-1 native code is marked ready.
    #[must_use]
    pub fn tier1_ready(&self) -> bool {
        self.state().is_tier1_ready()
    }

    /// Records a single script invocation and evaluates promotion thresholds.
    pub fn record_call(&self) -> PromotionDecision {
        self.calls.fetch_add(1, Ordering::AcqRel);
        self.evaluate()
    }

    /// Records a single processed document and evaluates promotion thresholds.
    pub fn record_doc(&self) -> PromotionDecision {
        self.docs.fetch_add(1, Ordering::AcqRel);
        self.evaluate()
    }

    /// Records `count` processed documents and evaluates promotion thresholds.
    pub fn record_docs(&self, count: u64) -> PromotionDecision {
        self.docs.fetch_add(count, Ordering::AcqRel);
        self.evaluate()
    }

    /// Evaluates the current counters without recording anything.
    pub fn evaluate(&self) -> PromotionDecision {
        let calls = self.calls.load(Ordering::Acquire);
        let docs = self.docs.load(Ordering::Acquire);
        let exceeded = calls > self.config.call_threshold || docs > self.config.doc_threshold;
        if !exceeded {
            return PromotionDecision::StayTier0;
        }
        if self
            .state
            .compare_exchange(
                TierPromotionState::Tier0 as u8,
                TierPromotionState::PromotionRequested as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            PromotionDecision::RequestPromotion
        } else {
            PromotionDecision::StayTier0
        }
    }

    /// Marks Tier-1 native code ready.
    ///
    /// Returns `true` when the state transitioned from
    /// [`TierPromotionState::PromotionRequested`] to
    /// [`TierPromotionState::Tier1Ready`]. A request from `Tier1Ready`
    /// (already ready) returns `false`; compiling without a prior promotion
    /// request also returns `false` unless `force` semantics are requested via
    /// [`Self::force_tier1_ready`].
    pub fn mark_tier1_ready(&self) -> bool {
        self.state
            .compare_exchange(
                TierPromotionState::PromotionRequested as u8,
                TierPromotionState::Tier1Ready as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    /// Forces the tracker into [`TierPromotionState::Tier1Ready`], allowing
    /// eager/offline compilation paths to register native code without waiting
    /// for a threshold crossing.
    pub fn force_tier1_ready(&self) {
        self.state
            .store(TierPromotionState::Tier1Ready as u8, Ordering::Release);
    }

    /// Resets counters and promotion state to the initial Tier-0 state.
    pub fn reset(&self) {
        self.calls.store(0, Ordering::Release);
        self.docs.store(0, Ordering::Release);
        self.state
            .store(TierPromotionState::Tier0 as u8, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_promote_after_64_calls_or_1000_docs() {
        let tracker = InvocationTracker::new();
        assert_eq!(tracker.state(), TierPromotionState::Tier0);
        assert_eq!(tracker.config(), PromotionConfig::default());
        assert_eq!(tracker.config().call_threshold, 64);
        assert_eq!(tracker.config().doc_threshold, 1_000);

        for _ in 0..64 {
            assert_eq!(tracker.record_call(), PromotionDecision::StayTier0);
            assert_eq!(tracker.state(), TierPromotionState::Tier0);
        }
        assert_eq!(tracker.record_call(), PromotionDecision::RequestPromotion);
        assert_eq!(tracker.state(), TierPromotionState::PromotionRequested);
        assert_eq!(tracker.calls(), 65);
        // Further calls stay latched and do not request again.
        assert_eq!(tracker.record_call(), PromotionDecision::StayTier0);
        assert!(tracker.promotion_requested());
        assert!(!tracker.tier1_ready());
        assert!(tracker.mark_tier1_ready());
        assert!(!tracker.mark_tier1_ready());
        assert_eq!(tracker.state(), TierPromotionState::Tier1Ready);
        assert!(tracker.tier1_ready());
    }

    #[test]
    fn document_threshold_promotes_on_1001st_doc() {
        let tracker = InvocationTracker::new();
        assert_eq!(tracker.record_docs(1_000), PromotionDecision::StayTier0);
        assert_eq!(tracker.state(), TierPromotionState::Tier0);
        assert_eq!(tracker.record_doc(), PromotionDecision::RequestPromotion);
        assert_eq!(tracker.docs(), 1_001);
        assert_eq!(tracker.state(), TierPromotionState::PromotionRequested);
    }

    #[test]
    fn configurable_thresholds_and_force_ready() {
        let tracker = InvocationTracker::with_thresholds(2, 5);
        assert_eq!(tracker.record_call(), PromotionDecision::StayTier0);
        assert_eq!(tracker.record_call(), PromotionDecision::StayTier0);
        assert_eq!(tracker.record_call(), PromotionDecision::RequestPromotion);
        tracker.reset();
        assert_eq!(tracker.state(), TierPromotionState::Tier0);
        assert_eq!(tracker.calls(), 0);

        tracker.record_docs(6);
        assert_eq!(tracker.state(), TierPromotionState::PromotionRequested);
        assert!(tracker.mark_tier1_ready());
        assert!(tracker.tier1_ready());

        let eager = InvocationTracker::with_thresholds(u64::MAX, u64::MAX);
        eager.force_tier1_ready();
        assert!(eager.tier1_ready());
    }
}
