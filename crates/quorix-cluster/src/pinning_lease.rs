//! Primary Segment Pinning Leases with chunk-progress renewal, disk watermark eviction,
//! and deferred obsolete file reclamation.
//!
//! Strictly 100% safe Rust. Active multi-GB transfers renew their liveness deadline on every
//! 64 KiB chunk served so healthy transfers never hit a fixed wall-clock timeout.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Mutex;

use quorix_common::{NodeId, QuorixError, QuorixResult};
use quorix_storage::{OpenFlags, RandomReadWrite, StorageIo};
use serde::{Deserialize, Serialize};

use crate::segment_repl::validate_single_file_name;

/// Default stall timeout when a replica produces zero chunk progress (ms).
pub const DEFAULT_STALL_TIMEOUT_MS: u64 = 60_000;

/// Default disk usage ratio marking the Low watermark threshold.
pub const DEFAULT_LOW_WATERMARK: f64 = 0.85;

/// Default disk usage ratio triggering High watermark eviction (`90%`).
pub const DEFAULT_HIGH_WATERMARK: f64 = 0.90;

/// Default disk usage ratio triggering Flood watermark eviction (`95%`).
pub const DEFAULT_FLOOD_WATERMARK: f64 = 0.95;

/// Stable marker embedded in [`QuorixError::ServiceUnavailable`] when a lease is evicted.
pub const LEASE_EVICTED_MARKER: &str = "LeaseEvicted";

/// Constructs a structured retryable `LeaseEvicted` error.
#[must_use]
pub fn lease_evicted_error(lease_id: LeaseId, reason: impl AsRef<str>) -> QuorixError {
    QuorixError::ServiceUnavailable {
        reason: format!(
            "{LEASE_EVICTED_MARKER}: lease {} {}",
            lease_id.0,
            reason.as_ref()
        ),
    }
}

/// Returns `true` if `err` represents a `LeaseEvicted` error from the primary.
#[must_use]
pub fn is_lease_evicted_error(err: &QuorixError) -> bool {
    matches!(err, QuorixError::ServiceUnavailable { reason } if reason.contains(LEASE_EVICTED_MARKER))
}

/// Monotonic identifier for a primary segment pinning lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LeaseId(pub u64);

/// Lifecycle state of a [`SegmentPinningLease`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeaseState {
    /// Lease is active and pinning its referenced segment files.
    Active,
    /// Lease was cleanly released after the transfer completed or aborted.
    Released,
    /// Lease expired under `Low` disk pressure because chunk progress stalled.
    EvictedStall,
    /// Lease was forcefully evicted under `High` or `Flood` disk watermark pressure.
    EvictedWatermark,
}

/// Metadata tracked for a single replica's segment pinning lease on a primary shard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentPinningLease {
    /// Unique lease identifier.
    pub lease_id: LeaseId,
    /// Replica node holding this lease.
    pub replica_node_id: NodeId,
    /// Primary checkpoint generation pinned by this lease.
    pub checkpoint_gen: u64,
    /// Immutable segment filenames (`.qseg`/`.qvec`/`.del`) pinned on disk.
    pub pinned_files: BTreeSet<String>,
    /// Cumulative bytes transferred while holding this lease.
    pub bytes_transferred: u64,
    /// Timestamp (ms) of the last chunk progress event (or lease acquisition).
    pub last_progress_ms: u64,
    /// Maximum idle gap (ms) without chunk progress before considered stalled.
    pub stall_timeout_ms: u64,
    /// Current lifecycle state.
    pub state: LeaseState,
}

impl SegmentPinningLease {
    /// Returns `true` if the replica has made no chunk progress for at least `stall_timeout_ms`.
    #[must_use]
    pub const fn is_stalled(&self, now_ms: u64) -> bool {
        now_ms.saturating_sub(self.last_progress_ms) >= self.stall_timeout_ms
    }
}

/// Disk watermark classification governing primary pinning eviction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DiskWatermarkState {
    /// Below the High watermark: expire only stalled leases.
    Low,
    /// At or above High watermark (`>= 90%`): evict stalled or slowest-progress leases.
    High,
    /// At or above Flood watermark (`>= 95%`): evict all active leases immediately.
    Flood,
}

/// Threshold configuration for [`DiskWatermarkState`] classification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DiskWatermarkConfig {
    /// Informational Low watermark threshold (default `0.85`).
    pub low_threshold: f64,
    /// High watermark threshold (default `0.90`).
    pub high_threshold: f64,
    /// Flood watermark threshold (default `0.95`).
    pub flood_threshold: f64,
}

impl Default for DiskWatermarkConfig {
    fn default() -> Self {
        Self {
            low_threshold: DEFAULT_LOW_WATERMARK,
            high_threshold: DEFAULT_HIGH_WATERMARK,
            flood_threshold: DEFAULT_FLOOD_WATERMARK,
        }
    }
}

impl DiskWatermarkConfig {
    /// Classifies `disk_usage_ratio` into [`DiskWatermarkState`].
    #[must_use]
    pub fn classify(&self, disk_usage_ratio: f64) -> DiskWatermarkState {
        if disk_usage_ratio >= self.flood_threshold {
            DiskWatermarkState::Flood
        } else if disk_usage_ratio >= self.high_threshold {
            DiskWatermarkState::High
        } else {
            DiskWatermarkState::Low
        }
    }
}

/// Telemetry snapshot for [`SegmentPinningLeaseManager`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinningLeaseStats {
    /// Number of currently active pinning leases.
    pub active_leases: usize,
    /// Number of distinct segment files currently pinned (`pin_refcount > 0`).
    pub pinned_files: usize,
    /// Total chunk-progress renewals recorded across all leases.
    pub chunk_renewals: u64,
    /// Total leases evicted under `High` or `Flood` disk watermarks.
    pub watermark_evictions: u64,
    /// Total leases expired due to chunk stall under `Low` disk watermark.
    pub stall_evictions: u64,
    /// Obsolete files awaiting deletion because at least one lease still pins them (or cleanup has not run yet).
    pub deferred_deletions_pending: usize,
    /// Cumulative obsolete files reclaimed from storage.
    pub reclaimed_files: u64,
    /// Cumulative bytes reclaimed from obsolete files.
    pub reclaimed_bytes: u64,
}

/// Result of calling [`SegmentPinningLeaseManager::reclaim_unpinned_files`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReclaimReport {
    /// Obsolete filenames successfully deleted from storage.
    pub reclaimed_files: Vec<String>,
    /// Total byte size deleted.
    pub reclaimed_bytes: u64,
    /// Obsolete filenames skipped because `pin_refcount > 0`.
    pub still_pinned: Vec<String>,
}

#[derive(Debug, Default)]
struct LeaseTable {
    next_lease_id: u64,
    leases: BTreeMap<LeaseId, SegmentPinningLease>,
    pin_refcounts: BTreeMap<String, usize>,
    pending_deletions: BTreeSet<String>,
    chunk_renewals: u64,
    watermark_evictions: u64,
    stall_evictions: u64,
    reclaimed_files: u64,
    reclaimed_bytes: u64,
}

impl LeaseTable {
    fn dec_refcounts(&mut self, files: &BTreeSet<String>) {
        for name in files {
            if let Some(count) = self.pin_refcounts.get_mut(name) {
                if *count <= 1 {
                    self.pin_refcounts.remove(name);
                } else {
                    *count -= 1;
                }
            }
        }
    }

    fn has_obsolete_pin(&self, lease: &SegmentPinningLease) -> bool {
        lease
            .pinned_files
            .iter()
            .any(|f| self.pending_deletions.contains(f))
    }

    fn evict_lease(&mut self, lease_id: LeaseId, new_state: LeaseState) -> bool {
        let Some(lease) = self.leases.get_mut(&lease_id) else {
            return false;
        };
        if lease.state != LeaseState::Active {
            return false;
        }
        lease.state = new_state;
        let files = lease.pinned_files.clone();
        self.dec_refcounts(&files);
        match new_state {
            LeaseState::EvictedStall => {
                self.stall_evictions = self.stall_evictions.saturating_add(1);
            }
            LeaseState::EvictedWatermark => {
                self.watermark_evictions = self.watermark_evictions.saturating_add(1);
            }
            LeaseState::Active | LeaseState::Released => {}
        }
        true
    }
}

/// Manages primary shard segment pinning leases, chunk-progress liveness renewals,
/// disk watermark eviction, and deferred obsolete file reclamation.
#[derive(Debug)]
pub struct SegmentPinningLeaseManager {
    default_stall_timeout_ms: u64,
    watermarks: DiskWatermarkConfig,
    table: Mutex<LeaseTable>,
}

impl Default for SegmentPinningLeaseManager {
    fn default() -> Self {
        Self::new(DEFAULT_STALL_TIMEOUT_MS, DiskWatermarkConfig::default())
    }
}

impl SegmentPinningLeaseManager {
    /// Creates a new [`SegmentPinningLeaseManager`] with explicit stall timeout and watermarks.
    #[must_use]
    pub fn new(default_stall_timeout_ms: u64, watermarks: DiskWatermarkConfig) -> Self {
        Self {
            default_stall_timeout_ms,
            watermarks,
            table: Mutex::new(LeaseTable {
                next_lease_id: 1,
                ..LeaseTable::default()
            }),
        }
    }

    /// Returns the configured [`DiskWatermarkConfig`].
    #[must_use]
    pub const fn watermark_config(&self) -> DiskWatermarkConfig {
        self.watermarks
    }

    /// Classifies `disk_usage_ratio` according to the configured watermarks.
    #[must_use]
    pub fn watermark_state(&self, disk_usage_ratio: f64) -> DiskWatermarkState {
        self.watermarks.classify(disk_usage_ratio)
    }

    /// Acquires a new pinning lease using `default_stall_timeout_ms`.
    pub fn acquire_lease(
        &self,
        replica_node_id: NodeId,
        checkpoint_gen: u64,
        files: impl IntoIterator<Item = String>,
        now_ms: u64,
    ) -> QuorixResult<LeaseId> {
        self.acquire_lease_with_timeout(
            replica_node_id,
            checkpoint_gen,
            files,
            now_ms,
            self.default_stall_timeout_ms,
        )
    }

    /// Acquires a new pinning lease with an explicit `stall_timeout_ms`.
    pub fn acquire_lease_with_timeout(
        &self,
        replica_node_id: NodeId,
        checkpoint_gen: u64,
        files: impl IntoIterator<Item = String>,
        now_ms: u64,
        stall_timeout_ms: u64,
    ) -> QuorixResult<LeaseId> {
        let mut pinned_files = BTreeSet::new();
        for name in files {
            validate_single_file_name(&name)?;
            pinned_files.insert(name);
        }

        let mut table = self
            .table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let lease_id = LeaseId(table.next_lease_id);
        table.next_lease_id = table.next_lease_id.saturating_add(1);

        for name in &pinned_files {
            *table.pin_refcounts.entry(name.clone()).or_insert(0) += 1;
        }

        table.leases.insert(
            lease_id,
            SegmentPinningLease {
                lease_id,
                replica_node_id,
                checkpoint_gen,
                pinned_files,
                bytes_transferred: 0,
                last_progress_ms: now_ms,
                stall_timeout_ms,
                state: LeaseState::Active,
            },
        );

        Ok(lease_id)
    }

    /// Verifies that `lease_id` is still active without incrementing `chunk_renewals`.
    pub fn ensure_active(&self, lease_id: LeaseId) -> QuorixResult<()> {
        let table = self
            .table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(lease) = table.leases.get(&lease_id) else {
            return Err(lease_evicted_error(
                lease_id,
                "not found or already evicted",
            ));
        };
        match lease.state {
            LeaseState::Active => Ok(()),
            LeaseState::Released => Err(lease_evicted_error(lease_id, "already released")),
            LeaseState::EvictedStall => Err(lease_evicted_error(lease_id, "evicted due to stall")),
            LeaseState::EvictedWatermark => Err(lease_evicted_error(
                lease_id,
                "evicted due to disk watermark pressure",
            )),
        }
    }

    /// Renews a lease's liveness deadline upon serving a chunk.
    ///
    /// Healthy replicas downloading multi-GB files never hit a fixed wall-clock expiry as long
    /// as they continue advancing chunk progress within `stall_timeout_ms`.
    pub fn record_chunk_progress(
        &self,
        lease_id: LeaseId,
        chunk_bytes: u64,
        now_ms: u64,
    ) -> QuorixResult<()> {
        let mut table = self
            .table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(lease) = table.leases.get_mut(&lease_id) else {
            return Err(lease_evicted_error(
                lease_id,
                "not found or already evicted",
            ));
        };
        match lease.state {
            LeaseState::Active => {
                lease.last_progress_ms = now_ms;
                lease.bytes_transferred = lease.bytes_transferred.saturating_add(chunk_bytes);
                table.chunk_renewals = table.chunk_renewals.saturating_add(1);
                Ok(())
            }
            LeaseState::Released => Err(lease_evicted_error(lease_id, "already released")),
            LeaseState::EvictedStall => Err(lease_evicted_error(lease_id, "evicted due to stall")),
            LeaseState::EvictedWatermark => Err(lease_evicted_error(
                lease_id,
                "evicted due to disk watermark pressure",
            )),
        }
    }

    /// Cleanly releases an active lease and decrements pin refcounts for its files.
    pub fn release_lease(&self, lease_id: LeaseId) -> Option<SegmentPinningLease> {
        let mut table = self
            .table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let lease = table.leases.get_mut(&lease_id)?;
        if lease.state == LeaseState::Active {
            lease.state = LeaseState::Released;
            let files = lease.pinned_files.clone();
            let snapshot = lease.clone();
            table.dec_refcounts(&files);
            Some(snapshot)
        } else {
            Some(lease.clone())
        }
    }

    /// Returns a snapshot of the requested lease if tracked.
    #[must_use]
    pub fn get_lease(&self, lease_id: LeaseId) -> Option<SegmentPinningLease> {
        self.table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .leases
            .get(&lease_id)
            .cloned()
    }

    /// Returns the number of active leases currently pinning `file_name`.
    #[must_use]
    pub fn pin_refcount(&self, file_name: &str) -> usize {
        self.table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pin_refcounts
            .get(file_name)
            .copied()
            .unwrap_or(0)
    }

    /// Returns `true` if `file_name` is currently pinned by at least one active lease.
    #[must_use]
    pub fn is_file_pinned(&self, file_name: &str) -> bool {
        self.pin_refcount(file_name) > 0
    }

    /// Evaluates disk watermarks and evicts expired/pressured leases:
    /// - `Low` (`< 90%`): evicts only stalled leases (`now_ms - last_progress_ms >= stall_timeout_ms`).
    /// - `High` (`>= 90%`): evicts stalled leases first; if none are stalled, evicts the
    ///   oldest-idle (slowest-progress) active lease (preferring leases pinning obsolete files).
    /// - `Flood` (`>= 95%`): evicts all active leases immediately to protect against `ENOSPC`.
    pub fn evaluate_watermarks_and_reclaim(
        &self,
        disk_usage_ratio: f64,
        now_ms: u64,
    ) -> Vec<LeaseId> {
        let mut table = self
            .table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let state = self.watermarks.classify(disk_usage_ratio);
        let mut evicted = Vec::new();

        match state {
            DiskWatermarkState::Low => {
                let stalled: Vec<LeaseId> = table
                    .leases
                    .values()
                    .filter(|l| l.state == LeaseState::Active && l.is_stalled(now_ms))
                    .map(|l| l.lease_id)
                    .collect();
                for lease_id in stalled {
                    if table.evict_lease(lease_id, LeaseState::EvictedStall) {
                        evicted.push(lease_id);
                    }
                }
            }
            DiskWatermarkState::High => {
                let stalled: Vec<LeaseId> = table
                    .leases
                    .values()
                    .filter(|l| l.state == LeaseState::Active && l.is_stalled(now_ms))
                    .map(|l| l.lease_id)
                    .collect();
                if !stalled.is_empty() {
                    for lease_id in stalled {
                        if table.evict_lease(lease_id, LeaseState::EvictedWatermark) {
                            evicted.push(lease_id);
                        }
                    }
                } else {
                    let candidate = table
                        .leases
                        .values()
                        .filter(|l| l.state == LeaseState::Active)
                        .min_by_key(|l| {
                            let obsolete_rank = u8::from(!table.has_obsolete_pin(l));
                            (
                                obsolete_rank,
                                l.last_progress_ms,
                                l.bytes_transferred,
                                l.lease_id,
                            )
                        })
                        .map(|l| l.lease_id);
                    if let Some(lease_id) = candidate
                        && table.evict_lease(lease_id, LeaseState::EvictedWatermark)
                    {
                        evicted.push(lease_id);
                    }
                }
            }
            DiskWatermarkState::Flood => {
                let all_active: Vec<LeaseId> = table
                    .leases
                    .values()
                    .filter(|l| l.state == LeaseState::Active)
                    .map(|l| l.lease_id)
                    .collect();
                for lease_id in all_active {
                    if table.evict_lease(lease_id, LeaseState::EvictedWatermark) {
                        evicted.push(lease_id);
                    }
                }
            }
        }

        evicted
    }

    /// Queues obsolete `.qseg`/`.qvec`/`.del` files for deferred deletion.
    ///
    /// Files with `pin_refcount > 0` remain untouched on disk until every lease pinning them
    /// releases or is evicted.
    pub fn mark_obsolete_files(&self, files: impl IntoIterator<Item = String>) {
        let mut table = self
            .table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for name in files {
            if validate_single_file_name(&name).is_ok() {
                table.pending_deletions.insert(name);
            }
        }
    }

    /// Deletes all queued obsolete files whose `pin_refcount == 0` from `io`.
    pub async fn reclaim_unpinned_files<S: StorageIo>(
        &self,
        io: &S,
        shard_dir: &Path,
    ) -> QuorixResult<ReclaimReport> {
        let (candidates, still_pinned) = {
            let table = self
                .table
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut unpinned = Vec::new();
            let mut pinned = Vec::new();
            for name in &table.pending_deletions {
                if table.pin_refcounts.get(name).copied().unwrap_or(0) == 0 {
                    unpinned.push(name.clone());
                } else {
                    pinned.push(name.clone());
                }
            }
            (unpinned, pinned)
        };

        let mut reclaimed_files = Vec::new();
        let mut reclaimed_bytes = 0u64;
        let mut cleared_from_queue = Vec::new();

        for name in candidates {
            let path = shard_dir.join(&name);
            let size = match io.open_buffered(&path, OpenFlags::read_only()).await {
                Ok(file) => file.len().await.unwrap_or(0),
                Err(_) => {
                    cleared_from_queue.push(name);
                    continue;
                }
            };
            if io.remove_file(&path).await.is_ok() {
                reclaimed_bytes = reclaimed_bytes.saturating_add(size);
                reclaimed_files.push(name.clone());
                cleared_from_queue.push(name);
            }
        }

        if !reclaimed_files.is_empty() {
            io.fsync_dir(shard_dir).await?;
        }

        if !cleared_from_queue.is_empty() {
            let mut table = self
                .table
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for name in &cleared_from_queue {
                table.pending_deletions.remove(name);
            }
            table.reclaimed_files = table
                .reclaimed_files
                .saturating_add(reclaimed_files.len() as u64);
            table.reclaimed_bytes = table.reclaimed_bytes.saturating_add(reclaimed_bytes);
        }

        Ok(ReclaimReport {
            reclaimed_files,
            reclaimed_bytes,
            still_pinned,
        })
    }

    /// Returns a consistent [`PinningLeaseStats`] snapshot.
    #[must_use]
    pub fn stats(&self) -> PinningLeaseStats {
        let table = self
            .table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let active_leases = table
            .leases
            .values()
            .filter(|l| l.state == LeaseState::Active)
            .count();
        PinningLeaseStats {
            active_leases,
            pinned_files: table.pin_refcounts.len(),
            chunk_renewals: table.chunk_renewals,
            watermark_evictions: table.watermark_evictions,
            stall_evictions: table.stall_evictions,
            deferred_deletions_pending: table.pending_deletions.len(),
            reclaimed_files: table.reclaimed_files,
            reclaimed_bytes: table.reclaimed_bytes,
        }
    }
}
