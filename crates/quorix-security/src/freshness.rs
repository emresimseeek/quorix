//! Coordinator staleness guard, data-node `security_epoch` barrier, and optional revocation
//! quorum barrier.
//!
//! Every error, timeout, or partition path fails closed with HTTP `503` and OpenSearch error type
//! `"security_exception"`.

use std::fmt;
use std::future::poll_fn;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::Poll;
use std::time::Duration;

use quorix_common::{
    BoxFuture, ClusterStateDelta, MetadataStore, OpenSearchErrorBody, OpenSearchErrorEnvelope,
    QuorixClock, QuorixResult, RootCause,
};
use serde::{Deserialize, Serialize};

/// Default maximum allowable coordinator staleness (`security.max_staleness_ms`, `5_000 ms`).
pub const DEFAULT_MAX_STALENESS_MS: u64 = 5_000;

/// Default timeout for a lagging data node waiting to observe `security_epoch` (`2_000 ms`).
pub const DEFAULT_EPOCH_WAIT_TIMEOUT_MS: u64 = 2_000;

/// OpenSearch error type emitted when coordinator staleness or data-node epoch barriers fail closed.
pub const SECURITY_EXCEPTION_TYPE: &str = "security_exception";

/// HTTP status code emitted when coordinator staleness or data-node epoch barriers fail closed.
pub const SECURITY_FAIL_CLOSED_STATUS: u16 = 503;

/// Configuration governing coordinator staleness checks and data-node `security_epoch` barriers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecurityFreshnessConfig {
    /// Maximum milliseconds since the last leader contact before a coordinator fails closed.
    pub max_staleness_ms: u64,
    /// Maximum milliseconds a data node waits for its local `security_epoch` to catch up.
    pub epoch_wait_timeout_ms: u64,
    /// When `true`, high-security revocations wait for a quorum ACK of the bumped `security_epoch`.
    pub require_quorum_ack_on_revocation: bool,
}

impl Default for SecurityFreshnessConfig {
    fn default() -> Self {
        Self {
            max_staleness_ms: DEFAULT_MAX_STALENESS_MS,
            epoch_wait_timeout_ms: DEFAULT_EPOCH_WAIT_TIMEOUT_MS,
            require_quorum_ack_on_revocation: false,
        }
    }
}

impl SecurityFreshnessConfig {
    /// Overrides `max_staleness_ms`.
    #[must_use]
    pub const fn with_max_staleness_ms(mut self, max_staleness_ms: u64) -> Self {
        self.max_staleness_ms = max_staleness_ms;
        self
    }

    /// Overrides `epoch_wait_timeout_ms`.
    #[must_use]
    pub const fn with_epoch_wait_timeout_ms(mut self, epoch_wait_timeout_ms: u64) -> Self {
        self.epoch_wait_timeout_ms = epoch_wait_timeout_ms;
        self
    }

    /// Enables or disables the quorum-ACK barrier for revocations.
    #[must_use]
    pub const fn with_require_quorum_ack_on_revocation(
        mut self,
        require_quorum_ack_on_revocation: bool,
    ) -> Self {
        self.require_quorum_ack_on_revocation = require_quorum_ack_on_revocation;
        self
    }
}

/// Fail-closed error returned by [`CoordinatorFreshnessGuard`], [`DataNodeEpochBarrier`], and
/// [`RevocationQuorumBarrier`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SecurityFreshnessError {
    /// Coordinator has lost leader contact for longer than `max_staleness_ms` (or never observed
    /// leader contact, i.e., `last_leader_contact_ms == 0`).
    CoordinatorPartitioned {
        /// Elapsed milliseconds since `last_leader_contact_ms` (or `now_ms` when contact is `0`).
        elapsed_ms: u64,
        /// Configured `security.max_staleness_ms` ceiling.
        max_staleness_ms: u64,
        /// Raw `last_leader_contact_ms` reported by [`MetadataStore`].
        last_leader_contact_ms: u64,
        /// Human-readable diagnostic message.
        reason: String,
    },
    /// Data node failed to observe `required_epoch` before `timeout_ms` elapsed.
    EpochWaitTimeout {
        /// Required `security_epoch` stamped by the coordinator.
        required_epoch: u64,
        /// Latest local `security_epoch` observed on the data node.
        observed_epoch: u64,
        /// Configured wait timeout in milliseconds.
        timeout_ms: u64,
        /// Human-readable diagnostic message.
        reason: String,
    },
    /// High-security revocation did not receive quorum acknowledgment before timeout.
    RevocationQuorumFailed {
        /// Target `security_epoch` produced by the leader revocation delta.
        target_epoch: u64,
        /// Number of participant nodes that acknowledged `target_epoch`.
        acked_nodes: usize,
        /// Minimum quorum required to satisfy the barrier.
        required_quorum: usize,
        /// Total participant nodes registered with the barrier.
        total_nodes: usize,
        /// Configured wait timeout in milliseconds.
        timeout_ms: u64,
        /// Human-readable diagnostic message.
        reason: String,
    },
    /// Underlying metadata store returned an error while applying a security delta.
    MetadataError {
        /// Human-readable diagnostic message.
        reason: String,
    },
}

impl SecurityFreshnessError {
    /// Always maps fail-closed security freshness errors to HTTP `503 Service Unavailable`.
    #[must_use]
    pub const fn status_code(&self) -> u16 {
        SECURITY_FAIL_CLOSED_STATUS
    }

    /// Always maps fail-closed security freshness errors to `"security_exception"`.
    #[must_use]
    pub const fn error_type(&self) -> &'static str {
        SECURITY_EXCEPTION_TYPE
    }

    /// Converts this error into an OpenSearch-compatible HTTP `503 security_exception` envelope.
    #[must_use]
    pub fn to_error_envelope(&self) -> OpenSearchErrorEnvelope {
        OpenSearchErrorEnvelope {
            error: OpenSearchErrorBody::from_root_cause(
                RootCause::new(self.error_type(), self.to_string()),
                None,
            ),
            status: self.status_code(),
        }
    }
}

impl fmt::Display for SecurityFreshnessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CoordinatorPartitioned { reason, .. }
            | Self::EpochWaitTimeout { reason, .. }
            | Self::RevocationQuorumFailed { reason, .. }
            | Self::MetadataError { reason } => f.write_str(reason),
        }
    }
}

impl std::error::Error for SecurityFreshnessError {}

/// Verified `security_epoch` stamped onto outgoing Plane 1 / Plane 2 RPC wire headers and HTTP
/// response/request metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StampedSecurityEpoch {
    /// Committed `security_epoch` observed while leader contact was within `max_staleness_ms`.
    pub security_epoch: u64,
    /// Clock timestamp (Unix epoch milliseconds) when freshness was verified.
    pub verified_at_ms: u64,
}

/// Lock-free telemetry counters for coordinator freshness checks and data-node epoch barriers.
#[derive(Debug, Default)]
pub struct SecurityFreshnessStats {
    coordinator_checks: AtomicU64,
    coordinator_fail_closed: AtomicU64,
    data_epoch_fast_hits: AtomicU64,
    data_epoch_waits: AtomicU64,
    data_epoch_timeouts: AtomicU64,
    quorum_revocations: AtomicU64,
}

/// Point-in-time snapshot of [`SecurityFreshnessStats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecurityFreshnessStatsSnapshot {
    /// Total coordinator staleness checks executed.
    pub coordinator_checks: u64,
    /// Coordinator checks rejected fail-closed (`503 security_exception`).
    pub coordinator_fail_closed: u64,
    /// Data-node barrier checks that succeeded immediately on the fast path.
    pub data_epoch_fast_hits: u64,
    /// Data-node barrier checks that waited for `security_epoch` catch-up.
    pub data_epoch_waits: u64,
    /// Data-node barrier waits that timed out or errored fail-closed.
    pub data_epoch_timeouts: u64,
    /// Revocation deltas processed through [`RevocationQuorumBarrier`].
    pub quorum_revocations: u64,
}

impl SecurityFreshnessStats {
    /// Creates zeroed telemetry counters.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Captures a relaxed point-in-time snapshot of all counters.
    #[must_use]
    pub fn snapshot(&self) -> SecurityFreshnessStatsSnapshot {
        SecurityFreshnessStatsSnapshot {
            coordinator_checks: self.coordinator_checks.load(Ordering::Relaxed),
            coordinator_fail_closed: self.coordinator_fail_closed.load(Ordering::Relaxed),
            data_epoch_fast_hits: self.data_epoch_fast_hits.load(Ordering::Relaxed),
            data_epoch_waits: self.data_epoch_waits.load(Ordering::Relaxed),
            data_epoch_timeouts: self.data_epoch_timeouts.load(Ordering::Relaxed),
            quorum_revocations: self.quorum_revocations.load(Ordering::Relaxed),
        }
    }
}

/// Coordinator-side guard enforcing `last_leader_contact_ms` freshness before authorizing requests
/// and stamping `security_epoch` onto outgoing Plane 1 / Plane 2 RPC wire headers.
pub struct CoordinatorFreshnessGuard {
    metadata: Arc<dyn MetadataStore>,
    clock: Arc<dyn QuorixClock>,
    config: SecurityFreshnessConfig,
    stats: Arc<SecurityFreshnessStats>,
}

impl fmt::Debug for CoordinatorFreshnessGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CoordinatorFreshnessGuard")
            .field("config", &self.config)
            .field("stats", &self.stats.snapshot())
            .finish_non_exhaustive()
    }
}

impl CoordinatorFreshnessGuard {
    /// Creates a new [`CoordinatorFreshnessGuard`] backed by `metadata` and `clock`.
    #[must_use]
    pub fn new(
        metadata: Arc<dyn MetadataStore>,
        clock: Arc<dyn QuorixClock>,
        config: SecurityFreshnessConfig,
    ) -> Self {
        Self {
            metadata,
            clock,
            config,
            stats: Arc::new(SecurityFreshnessStats::new()),
        }
    }

    /// Attaches a shared [`SecurityFreshnessStats`] instance.
    #[must_use]
    pub fn with_stats(mut self, stats: Arc<SecurityFreshnessStats>) -> Self {
        self.stats = stats;
        self
    }

    /// Returns the guard configuration.
    #[must_use]
    pub const fn config(&self) -> SecurityFreshnessConfig {
        self.config
    }

    /// Returns the telemetry counters attached to this guard.
    #[must_use]
    pub const fn stats(&self) -> &Arc<SecurityFreshnessStats> {
        &self.stats
    }

    /// Returns the backing metadata store.
    #[must_use]
    pub const fn metadata(&self) -> &Arc<dyn MetadataStore> {
        &self.metadata
    }

    /// Returns the backing clock.
    #[must_use]
    pub const fn clock(&self) -> &Arc<dyn QuorixClock> {
        &self.clock
    }

    /// Verifies that leader contact is within `security.max_staleness_ms` and returns the
    /// [`StampedSecurityEpoch`] to attach to outgoing shard RPCs.
    ///
    /// Fails closed whenever `last_leader_contact_ms == 0` or `elapsed_ms > max_staleness_ms`.
    pub fn verify_fresh(&self) -> Result<StampedSecurityEpoch, SecurityFreshnessError> {
        self.stats
            .coordinator_checks
            .fetch_add(1, Ordering::Relaxed);

        let last_contact_ms = self.metadata.last_leader_contact_ms();
        let now_ms = self.clock.now_unix_ms();

        if last_contact_ms == 0 {
            self.stats
                .coordinator_fail_closed
                .fetch_add(1, Ordering::Relaxed);
            return Err(SecurityFreshnessError::CoordinatorPartitioned {
                elapsed_ms: now_ms,
                max_staleness_ms: self.config.max_staleness_ms,
                last_leader_contact_ms: 0,
                reason: format!(
                    "coordinator security check failed closed: no leader contact recorded (max_staleness_ms={})",
                    self.config.max_staleness_ms
                ),
            });
        }

        let elapsed_ms = now_ms.saturating_sub(last_contact_ms);
        if elapsed_ms > self.config.max_staleness_ms {
            self.stats
                .coordinator_fail_closed
                .fetch_add(1, Ordering::Relaxed);
            return Err(SecurityFreshnessError::CoordinatorPartitioned {
                elapsed_ms,
                max_staleness_ms: self.config.max_staleness_ms,
                last_leader_contact_ms: last_contact_ms,
                reason: format!(
                    "coordinator security check failed closed: leader contact stale by {elapsed_ms}ms (max_staleness_ms={})",
                    self.config.max_staleness_ms
                ),
            });
        }

        let state = self.metadata.current_state();
        Ok(StampedSecurityEpoch {
            security_epoch: state.security_epoch,
            verified_at_ms: now_ms,
        })
    }
}

/// Data-node barrier ensuring local metadata has caught up to the coordinator's stamped
/// `security_epoch` before opening any `SegmentReader`.
pub struct DataNodeEpochBarrier {
    metadata: Arc<dyn MetadataStore>,
    config: SecurityFreshnessConfig,
    stats: Arc<SecurityFreshnessStats>,
}

impl fmt::Debug for DataNodeEpochBarrier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DataNodeEpochBarrier")
            .field("config", &self.config)
            .field("stats", &self.stats.snapshot())
            .finish_non_exhaustive()
    }
}

impl DataNodeEpochBarrier {
    /// Creates a new [`DataNodeEpochBarrier`] backed by `metadata`.
    #[must_use]
    pub fn new(metadata: Arc<dyn MetadataStore>, config: SecurityFreshnessConfig) -> Self {
        Self {
            metadata,
            config,
            stats: Arc::new(SecurityFreshnessStats::new()),
        }
    }

    /// Attaches a shared [`SecurityFreshnessStats`] instance.
    #[must_use]
    pub fn with_stats(mut self, stats: Arc<SecurityFreshnessStats>) -> Self {
        self.stats = stats;
        self
    }

    /// Returns the barrier configuration.
    #[must_use]
    pub const fn config(&self) -> SecurityFreshnessConfig {
        self.config
    }

    /// Returns the telemetry counters attached to this barrier.
    #[must_use]
    pub const fn stats(&self) -> &Arc<SecurityFreshnessStats> {
        &self.stats
    }

    /// Returns the backing metadata store.
    #[must_use]
    pub const fn metadata(&self) -> &Arc<dyn MetadataStore> {
        &self.metadata
    }

    /// Ensures `metadata.current_state().security_epoch >= required_epoch` before returning.
    ///
    /// Uses a zero-wait fast path when the local epoch is already fresh. Fails closed with
    /// [`SecurityFreshnessError::EpochWaitTimeout`] (`503 security_exception`) on timeout or
    /// metadata wait failure.
    pub async fn wait_until_fresh(
        &self,
        required_epoch: u64,
    ) -> Result<u64, SecurityFreshnessError> {
        let current_epoch = self.metadata.current_state().security_epoch;
        if current_epoch >= required_epoch {
            self.stats
                .data_epoch_fast_hits
                .fetch_add(1, Ordering::Relaxed);
            return Ok(current_epoch);
        }

        self.stats.data_epoch_waits.fetch_add(1, Ordering::Relaxed);
        let timeout_ms = self.config.epoch_wait_timeout_ms;
        let wait_result = self
            .metadata
            .wait_for_security_epoch(required_epoch, Duration::from_millis(timeout_ms))
            .await;

        let observed_epoch = self.metadata.current_state().security_epoch;
        match wait_result {
            Ok(()) if observed_epoch >= required_epoch => Ok(observed_epoch),
            Ok(()) => {
                self.stats
                    .data_epoch_timeouts
                    .fetch_add(1, Ordering::Relaxed);
                Err(SecurityFreshnessError::EpochWaitTimeout {
                    required_epoch,
                    observed_epoch,
                    timeout_ms,
                    reason: format!(
                        "data node security_epoch barrier failed closed: wait returned early at epoch {observed_epoch} < required {required_epoch}"
                    ),
                })
            }
            Err(err) => {
                self.stats
                    .data_epoch_timeouts
                    .fetch_add(1, Ordering::Relaxed);
                Err(SecurityFreshnessError::EpochWaitTimeout {
                    required_epoch,
                    observed_epoch,
                    timeout_ms,
                    reason: format!(
                        "data node security_epoch barrier failed closed after {timeout_ms}ms: required epoch {required_epoch}, observed {observed_epoch} ({err})"
                    ),
                })
            }
        }
    }

    /// Awaits [`Self::wait_until_fresh`] and only invokes `open_and_run` once the local node has
    /// caught up to `required_epoch`. On failure, `open_and_run` is never called.
    pub async fn execute_with_epoch_barrier<T, F>(
        &self,
        required_epoch: u64,
        open_and_run: F,
    ) -> Result<T, SecurityFreshnessError>
    where
        F: FnOnce(u64) -> T,
    {
        let observed_epoch = self.wait_until_fresh(required_epoch).await?;
        Ok(open_and_run(observed_epoch))
    }
}

/// Optional quorum-ACK barrier for high-security role/credential revocations.
///
/// Submits the revocation delta via [`MetadataStore::apply_delta`] on the leader store and, when
/// [`SecurityFreshnessConfig::require_quorum_ack_on_revocation`] is enabled, awaits
/// `wait_for_security_epoch` across a majority quorum (`total / 2 + 1`) of registered participant
/// stores.
pub struct RevocationQuorumBarrier {
    leader: Arc<dyn MetadataStore>,
    participants: Vec<Arc<dyn MetadataStore>>,
    config: SecurityFreshnessConfig,
    stats: Arc<SecurityFreshnessStats>,
}

impl fmt::Debug for RevocationQuorumBarrier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RevocationQuorumBarrier")
            .field("participants", &self.participants.len())
            .field("config", &self.config)
            .field("stats", &self.stats.snapshot())
            .finish_non_exhaustive()
    }
}

impl RevocationQuorumBarrier {
    /// Creates a new [`RevocationQuorumBarrier`] with a leader store and participant stores.
    #[must_use]
    pub fn new(
        leader: Arc<dyn MetadataStore>,
        participants: Vec<Arc<dyn MetadataStore>>,
        config: SecurityFreshnessConfig,
    ) -> Self {
        Self {
            leader,
            participants,
            config,
            stats: Arc::new(SecurityFreshnessStats::new()),
        }
    }

    /// Attaches a shared [`SecurityFreshnessStats`] instance.
    #[must_use]
    pub fn with_stats(mut self, stats: Arc<SecurityFreshnessStats>) -> Self {
        self.stats = stats;
        self
    }

    /// Returns the barrier configuration.
    #[must_use]
    pub const fn config(&self) -> SecurityFreshnessConfig {
        self.config
    }

    /// Returns the telemetry counters attached to this barrier.
    #[must_use]
    pub const fn stats(&self) -> &Arc<SecurityFreshnessStats> {
        &self.stats
    }

    /// Returns the registered participant stores.
    #[must_use]
    pub fn participants(&self) -> &[Arc<dyn MetadataStore>] {
        &self.participants
    }

    /// Applies `delta` on the leader store and, when `require_quorum_ack_on_revocation` is `true`,
    /// waits until a majority quorum (`total / 2 + 1`) of `participants` observe the resulting
    /// `security_epoch`.
    ///
    /// Fails closed if the leader apply fails or if a majority cannot be reached before
    /// `epoch_wait_timeout_ms` elapses.
    pub async fn revoke_and_await_quorum(
        &self,
        delta: ClusterStateDelta,
    ) -> Result<u64, SecurityFreshnessError> {
        let outcome = self.leader.apply_delta(delta).await.map_err(|err| {
            SecurityFreshnessError::MetadataError {
                reason: format!("revocation delta apply failed closed: {err}"),
            }
        })?;

        self.stats
            .quorum_revocations
            .fetch_add(1, Ordering::Relaxed);

        let target_epoch = outcome.security_epoch;
        if !self.config.require_quorum_ack_on_revocation || self.participants.is_empty() {
            return Ok(target_epoch);
        }

        let total_nodes = self.participants.len();
        let required_quorum = (total_nodes / 2) + 1;
        let timeout_ms = self.config.epoch_wait_timeout_ms;
        let timeout = Duration::from_millis(timeout_ms);

        let mut pending: Vec<Option<BoxFuture<'_, QuorixResult<()>>>> = self
            .participants
            .iter()
            .map(|p| Some(p.wait_for_security_epoch(target_epoch, timeout)))
            .collect();

        let mut acked_nodes = 0usize;
        let mut failed_nodes = 0usize;
        let mut last_err: Option<String> = None;

        poll_fn(|cx| {
            for slot in &mut pending {
                let Some(fut) = slot.as_mut() else {
                    continue;
                };
                match fut.as_mut().poll(cx) {
                    Poll::Ready(Ok(())) => {
                        *slot = None;
                        acked_nodes += 1;
                    }
                    Poll::Ready(Err(err)) => {
                        *slot = None;
                        failed_nodes += 1;
                        last_err = Some(err.to_string());
                    }
                    Poll::Pending => {}
                }
            }

            if acked_nodes >= required_quorum {
                return Poll::Ready(Ok(target_epoch));
            }

            let remaining = total_nodes - acked_nodes - failed_nodes;
            if acked_nodes + remaining < required_quorum {
                let detail = last_err
                    .as_deref()
                    .map(|e| format!(" ({e})"))
                    .unwrap_or_default();
                return Poll::Ready(Err(SecurityFreshnessError::RevocationQuorumFailed {
                    target_epoch,
                    acked_nodes,
                    required_quorum,
                    total_nodes,
                    timeout_ms,
                    reason: format!(
                        "revocation quorum barrier failed closed for security_epoch {target_epoch}: acked {acked_nodes}/{total_nodes}, required {required_quorum}{detail}"
                    ),
                }));
            }

            Poll::Pending
        })
        .await
    }
}
