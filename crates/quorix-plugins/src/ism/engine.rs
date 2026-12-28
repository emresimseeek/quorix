//! ISM policy/state execution engine, in-memory cluster backend, double-fenced rollover CAS,
//! automated lifecycle ticks, explain output, and retry/change-policy operations.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use quorix_common::{NodeId, QuorixClock, QuorixError, QuorixResult, SecurityContext, SystemClock};

use crate::job_user::{JobUser, act_as};

use super::json::{JsonValue, parse_json};
use super::policy::{AliasOp, IsmAction, IsmPolicy};

mod runner;
use crate::scheduler::{FenceRejected, InMemoryJobLockStore, JobLockStore, SlotFenceGuard};
pub use runner::{IsmRunReport, IsmRunSettings};

/// Snapshot record captured by the in-memory backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotRecord {
    /// Snapshot repository.
    pub repository: String,
    /// Snapshot name.
    pub snapshot: String,
    /// Source index name.
    pub index: String,
    /// Creation timestamp in Unix epoch milliseconds.
    pub created_at_ms: u64,
}

/// Notification record captured by the in-memory backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotificationRecord {
    /// Notification destination.
    pub destination: String,
    /// Rendered notification message.
    pub message: String,
    /// Source index name.
    pub index: String,
    /// Send timestamp in Unix epoch milliseconds.
    pub sent_at_ms: u64,
}

/// Shard allocation settings applied by an ISM `allocation` action.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AllocationSettings {
    /// Required node attributes.
    pub require: BTreeMap<String, String>,
    /// Included node attributes.
    pub include: BTreeMap<String, String>,
    /// Excluded node attributes.
    pub exclude: BTreeMap<String, String>,
    /// Optional allocation wait condition (`wait_for`).
    pub wait_for: Option<String>,
}

/// Index metrics exposed to the ISM engine.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IndexMetrics {
    /// Index age in milliseconds.
    pub index_age_ms: u64,
    /// Number of documents.
    pub doc_count: u64,
    /// Total index size in bytes.
    pub size_bytes: u64,
    /// Primary shard size in bytes.
    pub primary_shard_size_bytes: u64,
    /// Monotonic rollover write-index generation used for CAS fencing.
    pub write_index_generation: u64,
    /// Whether writes are blocked.
    pub read_only: bool,
    /// Configured replica count.
    pub replicas: u32,
    /// Current segment count.
    pub segments: u32,
    /// Whether the index is open.
    pub open: bool,
    /// Whether the index has been deleted.
    pub deleted: bool,
    /// Alias write index when metrics were requested through an alias.
    pub alias_write_index: Option<String>,
    /// Number of aliases pointing at the physical index.
    pub alias_count: usize,
    /// Snapshots taken for this index.
    pub snapshots: Vec<SnapshotRecord>,
    /// Notifications emitted for this index.
    pub notifications: Vec<NotificationRecord>,
    /// Stable identifier of the index; empty when the backend has none.
    pub index_uuid: String,
    /// Alias the `rollover` action rolls over (`plugins.index_state_management.rollover_alias`).
    pub rollover_alias: Option<String>,
    /// Data stream the index is a backing index of.
    pub data_stream: Option<String>,
    /// Creation time of the index in Unix epoch milliseconds.
    pub created_at_ms: u64,
    /// Milliseconds since the index was rolled over, when known.
    pub rollover_age_ms: Option<u64>,
}

impl IndexMetrics {
    /// Returns `true` when at least one alias points at the physical index.
    #[must_use]
    pub const fn has_aliases(&self) -> bool {
        self.alias_count > 0
    }
}

/// Mutable per-index state tracked by [`InMemoryIsmCluster`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InMemoryIndexState {
    /// Index age in milliseconds.
    pub index_age_ms: u64,
    /// Number of documents.
    pub doc_count: u64,
    /// Total index size in bytes.
    pub size_bytes: u64,
    /// Primary shard size in bytes.
    pub primary_shard_size_bytes: u64,
    /// Monotonic rollover write-index generation.
    pub write_index_generation: u64,
    /// Whether the index is read-only.
    pub read_only: bool,
    /// Replica count.
    pub replicas: u32,
    /// Segment count.
    pub segments: u32,
    /// Whether the index is open.
    pub open: bool,
    /// Whether the index has been deleted.
    pub deleted: bool,
    /// Alias write index when queried through an alias.
    pub alias_write_index: Option<String>,
    /// Snapshots taken.
    pub snapshots: Vec<SnapshotRecord>,
    /// Notifications emitted.
    pub notifications: Vec<NotificationRecord>,
    /// Number of successful force merges.
    pub force_merge_count: u32,
    /// Number of shrinks performed.
    pub shrink_count: u32,
    /// Number of rollovers performed.
    pub rollover_count: u64,
    /// Applied allocation settings.
    pub allocation: Option<AllocationSettings>,
}

impl Default for InMemoryIndexState {
    fn default() -> Self {
        Self {
            index_age_ms: 0,
            doc_count: 0,
            size_bytes: 0,
            primary_shard_size_bytes: 0,
            write_index_generation: 1,
            read_only: false,
            replicas: 1,
            segments: 1,
            open: true,
            deleted: false,
            alias_write_index: None,
            snapshots: Vec::new(),
            notifications: Vec::new(),
            force_merge_count: 0,
            shrink_count: 0,
            rollover_count: 0,
            allocation: None,
        }
    }
}

impl InMemoryIndexState {
    fn to_metrics(&self, alias_write_index: Option<String>, alias_count: usize) -> IndexMetrics {
        IndexMetrics {
            index_age_ms: self.index_age_ms,
            doc_count: self.doc_count,
            size_bytes: self.size_bytes,
            primary_shard_size_bytes: self.primary_shard_size_bytes,
            write_index_generation: self.write_index_generation,
            read_only: self.read_only,
            replicas: self.replicas,
            segments: self.segments,
            open: self.open,
            deleted: self.deleted,
            alias_write_index,
            alias_count,
            snapshots: self.snapshots.clone(),
            notifications: self.notifications.clone(),
            index_uuid: String::new(),
            rollover_alias: None,
            data_stream: None,
            created_at_ms: 0,
            rollover_age_ms: None,
        }
    }
}

/// Outcome of a successful CAS-fenced rollover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RolloverOutcome {
    /// Name requested by the caller (alias or index).
    pub requested_name: String,
    /// Concrete index that was the write index before rollover.
    pub old_index: String,
    /// Newly created write index.
    pub new_index: String,
    /// Generation observed before rollover.
    pub old_generation: u64,
    /// New generation after atomic increment.
    pub new_generation: u64,
}

/// Error returned by [`IsmClusterBackend::rollover_with_cas`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RolloverCasConflict {
    /// Expected write-index generation did not match the current generation.
    StaleGeneration {
        /// Generation supplied by the caller.
        expected: u64,
        /// Current generation in the backend.
        actual: u64,
    },
    /// Requested alias or index does not exist.
    NotFound {
        /// Missing alias or index name.
        name: String,
    },
    /// Backend failure other than a stale generation conflict.
    BackendError {
        /// Human-readable failure reason.
        reason: String,
    },
}

impl std::fmt::Display for RolloverCasConflict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::StaleGeneration { expected, actual } => write!(
                f,
                "expected write_index_generation {expected} does not match current generation {actual}"
            ),
            Self::NotFound { name } => write!(f, "alias or index [{name}] not found"),
            Self::BackendError { reason } => write!(f, "rollover backend error: {reason}"),
        }
    }
}

impl std::error::Error for RolloverCasConflict {}

/// Shrink action request passed to the cluster backend.
#[derive(Debug, Clone, PartialEq)]
pub struct ShrinkRequest {
    /// Target number of shards.
    pub num_new_shards: Option<u32>,
    /// Maximum shard size in bytes.
    pub max_shard_size_bytes: Option<u64>,
    /// Percentage of source shards to keep.
    pub percentage_of_source_shards: Option<f64>,
    /// Optional target index name template.
    pub target_index_name_template: Option<String>,
}

/// Cluster execution backend consumed by the ISM engine.
pub trait IsmClusterBackend: Send + Sync {
    /// Returns metrics for `index` (resolving aliases as needed), or `None` if unknown.
    fn metrics(&self, index: &str) -> Option<IndexMetrics>;

    /// Atomically rolls over `alias_or_index` only when its write-index generation matches
    /// `expected_write_index_generation`.
    ///
    /// # Errors
    ///
    /// Returns [`RolloverCasConflict::StaleGeneration`] when another owner already advanced the
    /// generation, preventing double rollovers during network splits.
    fn rollover_with_cas(
        &self,
        alias_or_index: &str,
        expected_write_index_generation: u64,
    ) -> Result<RolloverOutcome, RolloverCasConflict>;

    /// Returns the current write-index generation for `alias_or_index`.
    fn write_index_generation(&self, alias_or_index: &str) -> Option<u64> {
        self.metrics(alias_or_index)
            .map(|metrics| metrics.write_index_generation)
    }

    /// Sets the read-only block on `index`.
    ///
    /// # Errors
    ///
    /// Returns a backend error string when the index is missing or the update fails.
    fn set_read_only(&self, _index: &str, _read_only: bool) -> Result<(), String> {
        Ok(())
    }

    /// Sets the replica count for `index`.
    ///
    /// # Errors
    ///
    /// Returns a backend error string when the update fails.
    fn set_replicas(&self, _index: &str, _number_of_replicas: u32) -> Result<(), String> {
        Ok(())
    }

    /// Force-merges `index` to at most `max_num_segments`.
    ///
    /// # Errors
    ///
    /// Returns a backend error string when the merge fails.
    fn force_merge(&self, _index: &str, _max_num_segments: u32) -> Result<(), String> {
        Ok(())
    }

    /// Checks whether a shrink can start before mutating the source index.
    ///
    /// # Errors
    ///
    /// Returns a backend error string when the cluster is not ready to shrink.
    fn check_shrink_ready(&self, _index: &str) -> Result<(), String> {
        Ok(())
    }

    /// Shrinks `index`, returning the resulting target index name.
    ///
    /// # Errors
    ///
    /// Returns a backend error string when the shrink fails.
    fn shrink(&self, index: &str, _request: &ShrinkRequest) -> Result<String, String> {
        Ok(index.to_owned())
    }

    /// Opens `index`.
    ///
    /// # Errors
    ///
    /// Returns a backend error string when the open fails.
    fn open_index(&self, _index: &str) -> Result<(), String> {
        Ok(())
    }

    /// Closes `index`.
    ///
    /// # Errors
    ///
    /// Returns a backend error string when the close fails.
    fn close_index(&self, _index: &str) -> Result<(), String> {
        Ok(())
    }

    /// Deletes `index`.
    ///
    /// # Errors
    ///
    /// Returns a backend error string when the delete fails.
    fn delete_index(&self, _index: &str) -> Result<(), String> {
        Ok(())
    }

    /// Takes a snapshot of `index`.
    ///
    /// # Errors
    ///
    /// Returns a backend error string when the snapshot fails.
    fn take_snapshot(
        &self,
        _index: &str,
        _repository: &str,
        _snapshot: &str,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Sends a notification for `index`.
    ///
    /// # Errors
    ///
    /// Returns a backend error string when notification delivery fails.
    fn send_notification(
        &self,
        _index: &str,
        _destination: &str,
        _message: &str,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Applies allocation settings to `index`.
    ///
    /// # Errors
    ///
    /// Returns a backend error string when allocation fails.
    fn apply_allocation(
        &self,
        _index: &str,
        _allocation: &AllocationSettings,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Sets `index.priority` of `index`.
    ///
    /// # Errors
    ///
    /// Returns a backend error string when the update fails.
    fn set_index_priority(&self, _index: &str, _priority: u32) -> Result<(), String> {
        Ok(())
    }

    /// Applies the `add` and `remove` operations of an `alias` action to `index`.
    ///
    /// # Errors
    ///
    /// Returns a backend error string when an alias update fails.
    fn apply_alias_ops(&self, _index: &str, _ops: &[AliasOp]) -> Result<(), String> {
        Ok(())
    }

    /// Offset of the time zone `zone` from UTC in milliseconds at `epoch_ms`; `None` when the
    /// zone is unknown (UTC is then used).
    fn zone_offset_ms(&self, _zone: &str, _epoch_ms: u64) -> Option<i64> {
        None
    }

    /// Copies non-write aliases from the old index to the rolled-over index.
    ///
    /// # Errors
    ///
    /// Returns a backend error string when alias copying fails.
    fn copy_alias(&self, _old_index: &str, _new_index: &str) -> Result<(), String> {
        Ok(())
    }

    /// Lists candidate concrete index names for `ism_template` auto-attachment.
    fn list_indices(&self) -> Vec<String> {
        Vec::new()
    }

    /// When `index` was created, in milliseconds since the epoch; `None` when it does not exist
    /// (any more). Cheap: no statistics are read, so it is safe for indices that sit on other
    /// nodes.
    fn creation_time_ms(&self, index: &str) -> Option<u64> {
        self.metrics(index)
            .filter(|metrics| !metrics.deleted)
            .map(|metrics| metrics.created_at_ms)
    }

    /// How long ago `index` rolled over away from `alias`; `None` when it never did. A rollover
    /// of another alias does not count.
    fn rollover_age_for_alias_ms(&self, index: &str, _alias: &str) -> Option<u64> {
        self.metrics(index)
            .and_then(|metrics| metrics.rollover_age_ms)
    }

    /// Whether the requester `sec` may manage `index` with a policy.
    fn may_manage(&self, _sec: &SecurityContext, _index: &str) -> bool {
        true
    }

    /// Whether `user`, who owns a policy, may manage `index` with it.
    fn user_may_manage(&self, _user: &JobUser, _index: &str) -> bool {
        true
    }
}

#[derive(Default)]
struct InMemoryClusterInner {
    indices: BTreeMap<String, InMemoryIndexState>,
    aliases: BTreeMap<String, String>,
    alias_generations: BTreeMap<String, u64>,
    rollover_counts: BTreeMap<String, u64>,
}

/// Deterministic in-memory [`IsmClusterBackend`] for tests and default compiled-in plugin use.
#[derive(Clone)]
pub struct InMemoryIsmCluster {
    clock: Arc<dyn QuorixClock>,
    inner: Arc<Mutex<InMemoryClusterInner>>,
}

impl std::fmt::Debug for InMemoryIsmCluster {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f.debug_struct("InMemoryIsmCluster")
            .field("indices", &inner.indices.keys().collect::<Vec<_>>())
            .field("aliases", &inner.aliases)
            .finish()
    }
}

impl InMemoryIsmCluster {
    /// Creates an empty cluster using `clock` for snapshot/notification timestamps.
    #[must_use]
    pub fn new(clock: Arc<dyn QuorixClock>) -> Self {
        Self {
            clock,
            inner: Arc::new(Mutex::new(InMemoryClusterInner::default())),
        }
    }

    /// Creates an empty cluster backed by [`SystemClock`].
    #[must_use]
    pub fn with_system_clock() -> Self {
        Self::new(Arc::new(SystemClock::new()))
    }

    fn lock(&self) -> MutexGuard<'_, InMemoryClusterInner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Creates an index with default metrics when it does not already exist.
    pub fn create_index(&self, name: &str) -> bool {
        let mut inner = self.lock();
        if inner.indices.contains_key(name) {
            return false;
        }
        inner
            .indices
            .insert(name.to_owned(), InMemoryIndexState::default());
        true
    }

    /// Replaces the full state of `name`.
    pub fn set_index_state(&self, name: &str, state: InMemoryIndexState) -> bool {
        let mut inner = self.lock();
        if !inner.indices.contains_key(name) {
            return false;
        }
        inner.indices.insert(name.to_owned(), state);
        true
    }

    /// Inserts or replaces an index state directly.
    pub fn upsert_index_state(&self, name: &str, state: InMemoryIndexState) {
        self.lock().indices.insert(name.to_owned(), state);
    }

    /// Mutates an existing index state in place.
    pub fn mutate_index(&self, name: &str, update: impl FnOnce(&mut InMemoryIndexState)) -> bool {
        let mut inner = self.lock();
        let Some(state) = inner.indices.get_mut(name) else {
            return false;
        };
        update(state);
        true
    }

    /// Returns a snapshot of `name`'s state.
    #[must_use]
    pub fn index_state(&self, name: &str) -> Option<InMemoryIndexState> {
        self.lock().indices.get(name).cloned()
    }

    /// Returns metrics for `name` through an inherent helper mirroring the backend trait.
    #[must_use]
    pub fn inspect_index(&self, name: &str) -> Option<IndexMetrics> {
        let inner = self.lock();
        resolve_metrics_locked(&inner, name)
    }

    /// Registers or updates an alias write target.
    pub fn set_alias_write_index(&self, alias: &str, write_index: &str) {
        let mut inner = self.lock();
        let generation = inner
            .indices
            .get(write_index)
            .map_or(1, |state| state.write_index_generation);
        inner
            .aliases
            .insert(alias.to_owned(), write_index.to_owned());
        inner
            .alias_generations
            .entry(alias.to_owned())
            .or_insert(generation);
    }

    /// Attaches `alias` to the physical index `index`.
    pub fn add_alias(&self, alias: &str, index: &str) {
        self.set_alias_write_index(alias, index);
    }

    /// Removes `alias` from whatever physical index it currently points at.
    pub fn remove_alias(&self, alias: &str) -> bool {
        let mut inner = self.lock();
        inner.alias_generations.remove(alias);
        inner.aliases.remove(alias).is_some()
    }

    /// Lists all aliases pointing at the physical index `index` in sorted order.
    #[must_use]
    pub fn aliases_for_index(&self, index: &str) -> Vec<String> {
        let inner = self.lock();
        let mut aliases: Vec<String> = inner
            .aliases
            .iter()
            .filter(|(_, target)| target.as_str() == index)
            .map(|(alias, _)| alias.clone())
            .collect();
        aliases.sort();
        aliases
    }

    /// Returns the concrete write index behind `alias`.
    #[must_use]
    pub fn alias_write_index(&self, alias: &str) -> Option<String> {
        self.lock().aliases.get(alias).cloned()
    }

    /// Returns how many times rollover succeeded for `alias_or_index`.
    #[must_use]
    pub fn rollover_count(&self, alias_or_index: &str) -> u64 {
        self.lock()
            .rollover_counts
            .get(alias_or_index)
            .copied()
            .unwrap_or(0)
    }

    /// Returns the total number of successful rollovers across all names.
    #[must_use]
    pub fn total_rollover_count(&self) -> u64 {
        self.lock().rollover_counts.values().copied().sum()
    }

    /// Returns whether `name` exists as either an index or alias.
    #[must_use]
    pub fn exists(&self, name: &str) -> bool {
        let inner = self.lock();
        inner.indices.contains_key(name) || inner.aliases.contains_key(name)
    }
}

fn resolve_name_locked(
    inner: &InMemoryClusterInner,
    name: &str,
) -> Option<(String, Option<String>)> {
    if let Some(write_index) = inner.aliases.get(name) {
        return Some((write_index.clone(), Some(name.to_owned())));
    }
    if inner.indices.contains_key(name) {
        return Some((name.to_owned(), None));
    }
    None
}

fn resolve_metrics_locked(inner: &InMemoryClusterInner, name: &str) -> Option<IndexMetrics> {
    let (target, alias) = resolve_name_locked(inner, name)?;
    let state = inner.indices.get(&target)?;
    let alias_count = inner
        .aliases
        .values()
        .filter(|write_index| write_index.as_str() == target)
        .count();
    let mut metrics = state.to_metrics(alias.clone(), alias_count);
    if let Some(alias_name) = alias
        && let Some(generation) = inner.alias_generations.get(&alias_name)
    {
        metrics.write_index_generation = *generation;
    }
    Some(metrics)
}

fn resolve_mutable_target(inner: &InMemoryClusterInner, name: &str) -> Option<String> {
    if let Some(write_index) = inner.aliases.get(name) {
        return Some(write_index.clone());
    }
    if inner.indices.contains_key(name) {
        return Some(name.to_owned());
    }
    None
}

fn next_rollover_index_name(old_index: &str) -> String {
    let bytes = old_index.as_bytes();
    let mut digit_start = bytes.len();
    while digit_start > 0 && bytes[digit_start - 1].is_ascii_digit() {
        digit_start -= 1;
    }
    if digit_start < bytes.len() {
        let prefix = &old_index[..digit_start];
        let digits = &old_index[digit_start..];
        let width = digits.len();
        let next = digits.parse::<u64>().unwrap_or(0).saturating_add(1);
        format!("{prefix}{next:0width$}")
    } else {
        format!("{old_index}-000002")
    }
}

impl IsmClusterBackend for InMemoryIsmCluster {
    fn metrics(&self, index: &str) -> Option<IndexMetrics> {
        let inner = self.lock();
        resolve_metrics_locked(&inner, index)
    }

    fn write_index_generation(&self, alias_or_index: &str) -> Option<u64> {
        let inner = self.lock();
        if let Some(write_index) = inner.aliases.get(alias_or_index) {
            if let Some(generation) = inner.alias_generations.get(alias_or_index) {
                return Some(*generation);
            }
            return inner
                .indices
                .get(write_index)
                .map(|state| state.write_index_generation);
        }
        inner
            .indices
            .get(alias_or_index)
            .map(|state| state.write_index_generation)
    }

    fn rollover_with_cas(
        &self,
        alias_or_index: &str,
        expected_write_index_generation: u64,
    ) -> Result<RolloverOutcome, RolloverCasConflict> {
        let mut inner = self.lock();
        let is_alias = inner.aliases.contains_key(alias_or_index);
        let old_index = if let Some(write_index) = inner.aliases.get(alias_or_index) {
            write_index.clone()
        } else if inner.indices.contains_key(alias_or_index) {
            alias_or_index.to_owned()
        } else {
            return Err(RolloverCasConflict::NotFound {
                name: alias_or_index.to_owned(),
            });
        };

        let current_generation = if is_alias {
            inner
                .alias_generations
                .get(alias_or_index)
                .copied()
                .or_else(|| {
                    inner
                        .indices
                        .get(&old_index)
                        .map(|state| state.write_index_generation)
                })
        } else {
            inner
                .indices
                .get(&old_index)
                .map(|state| state.write_index_generation)
        };
        let Some(actual) = current_generation else {
            return Err(RolloverCasConflict::NotFound { name: old_index });
        };
        if actual != expected_write_index_generation {
            return Err(RolloverCasConflict::StaleGeneration {
                expected: expected_write_index_generation,
                actual,
            });
        }
        let old_state = inner.indices.get(&old_index).cloned().ok_or_else(|| {
            RolloverCasConflict::NotFound {
                name: old_index.clone(),
            }
        })?;
        if old_state.deleted {
            return Err(RolloverCasConflict::NotFound {
                name: old_index.clone(),
            });
        }
        let new_generation = actual.saturating_add(1);
        let new_index = next_rollover_index_name(&old_index);
        if inner
            .indices
            .get(&new_index)
            .is_some_and(|state| !state.deleted)
        {
            return Err(RolloverCasConflict::BackendError {
                reason: format!("rollover target index [{new_index}] already exists"),
            });
        }
        let mut new_state = InMemoryIndexState {
            replicas: old_state.replicas,
            write_index_generation: new_generation,
            open: true,
            deleted: false,
            read_only: false,
            segments: 1,
            ..InMemoryIndexState::default()
        };
        new_state.write_index_generation = new_generation;
        new_state.rollover_count = 0;
        inner.indices.insert(new_index.clone(), new_state);
        if let Some(old_mut) = inner.indices.get_mut(&old_index) {
            old_mut.write_index_generation = new_generation;
            old_mut.rollover_count = old_mut.rollover_count.saturating_add(1);
        }
        if is_alias {
            inner
                .aliases
                .insert(alias_or_index.to_owned(), new_index.clone());
            inner
                .alias_generations
                .insert(alias_or_index.to_owned(), new_generation);
        }
        *inner
            .rollover_counts
            .entry(alias_or_index.to_owned())
            .or_insert(0) += 1;
        Ok(RolloverOutcome {
            requested_name: alias_or_index.to_owned(),
            old_index,
            new_index,
            old_generation: actual,
            new_generation,
        })
    }

    fn set_read_only(&self, index: &str, read_only: bool) -> Result<(), String> {
        let mut inner = self.lock();
        let target = resolve_mutable_target(&inner, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        let state = inner
            .indices
            .get_mut(&target)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        if state.deleted {
            return Err(format!("index [{index}] is deleted"));
        }
        state.read_only = read_only;
        Ok(())
    }

    fn set_replicas(&self, index: &str, number_of_replicas: u32) -> Result<(), String> {
        let mut inner = self.lock();
        let target = resolve_mutable_target(&inner, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        let state = inner
            .indices
            .get_mut(&target)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        if state.deleted {
            return Err(format!("index [{index}] is deleted"));
        }
        state.replicas = number_of_replicas;
        Ok(())
    }

    fn force_merge(&self, index: &str, max_num_segments: u32) -> Result<(), String> {
        let mut inner = self.lock();
        let target = resolve_mutable_target(&inner, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        let state = inner
            .indices
            .get_mut(&target)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        if state.deleted {
            return Err(format!("index [{index}] is deleted"));
        }
        state.segments = max_num_segments.max(1);
        state.force_merge_count = state.force_merge_count.saturating_add(1);
        Ok(())
    }

    fn shrink(&self, index: &str, request: &ShrinkRequest) -> Result<String, String> {
        let mut inner = self.lock();
        let target = resolve_mutable_target(&inner, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        let old_state = inner
            .indices
            .get(&target)
            .cloned()
            .ok_or_else(|| format!("index [{index}] not found"))?;
        if old_state.deleted {
            return Err(format!("index [{index}] is deleted"));
        }
        let new_count = old_state.shrink_count.saturating_add(1);
        let new_name = request
            .target_index_name_template
            .as_ref()
            .map(|template| template.replace("{index}", &target))
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| format!("{target}-shrink-{new_count:06}"));
        let mut new_state = old_state.clone();
        new_state.segments = request.num_new_shards.unwrap_or(new_state.segments).max(1);
        new_state.shrink_count = new_count;
        new_state.deleted = false;
        new_state.read_only = false;
        new_state.open = true;
        new_state.write_index_generation = old_state.write_index_generation;
        inner.indices.insert(new_name.clone(), new_state);
        if let Some(old_mut) = inner.indices.get_mut(&target) {
            old_mut.shrink_count = new_count;
            old_mut.deleted = true;
            old_mut.open = false;
        }
        Ok(new_name)
    }

    fn open_index(&self, index: &str) -> Result<(), String> {
        let mut inner = self.lock();
        let target = resolve_mutable_target(&inner, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        let state = inner
            .indices
            .get_mut(&target)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        if state.deleted {
            return Err(format!("index [{index}] is deleted"));
        }
        state.open = true;
        Ok(())
    }

    fn close_index(&self, index: &str) -> Result<(), String> {
        let mut inner = self.lock();
        let target = resolve_mutable_target(&inner, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        let state = inner
            .indices
            .get_mut(&target)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        if state.deleted {
            return Err(format!("index [{index}] is deleted"));
        }
        state.open = false;
        Ok(())
    }

    fn delete_index(&self, index: &str) -> Result<(), String> {
        let mut inner = self.lock();
        let target = resolve_mutable_target(&inner, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        let state = inner
            .indices
            .get_mut(&target)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        state.deleted = true;
        state.open = false;
        state.read_only = true;
        let aliases_to_remove: Vec<String> = inner
            .aliases
            .iter()
            .filter(|(_, write_index)| **write_index == target)
            .map(|(alias, _)| alias.clone())
            .collect();
        for alias in aliases_to_remove {
            inner.aliases.remove(&alias);
            inner.alias_generations.remove(&alias);
        }
        Ok(())
    }

    fn take_snapshot(&self, index: &str, repository: &str, snapshot: &str) -> Result<(), String> {
        let now_ms = self.clock.now_unix_ms();
        let mut inner = self.lock();
        let target = resolve_mutable_target(&inner, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        let state = inner
            .indices
            .get_mut(&target)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        if state.deleted {
            return Err(format!("index [{index}] is deleted"));
        }
        state.snapshots.push(SnapshotRecord {
            repository: repository.to_owned(),
            snapshot: snapshot.to_owned(),
            index: target,
            created_at_ms: now_ms,
        });
        Ok(())
    }

    fn send_notification(
        &self,
        index: &str,
        destination: &str,
        message: &str,
    ) -> Result<(), String> {
        let now_ms = self.clock.now_unix_ms();
        let mut inner = self.lock();
        let target = resolve_mutable_target(&inner, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        let state = inner
            .indices
            .get_mut(&target)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        if state.deleted {
            return Err(format!("index [{index}] is deleted"));
        }
        state.notifications.push(NotificationRecord {
            destination: destination.to_owned(),
            message: message.to_owned(),
            index: target,
            sent_at_ms: now_ms,
        });
        Ok(())
    }

    fn apply_allocation(&self, index: &str, allocation: &AllocationSettings) -> Result<(), String> {
        let mut inner = self.lock();
        let target = resolve_mutable_target(&inner, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        let state = inner
            .indices
            .get_mut(&target)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        if state.deleted {
            return Err(format!("index [{index}] is deleted"));
        }
        state.allocation = Some(allocation.clone());
        Ok(())
    }

    fn copy_alias(&self, old_index: &str, new_index: &str) -> Result<(), String> {
        let mut inner = self.lock();
        let aliases: Vec<String> = inner
            .aliases
            .iter()
            .filter(|(_, write_index)| write_index.as_str() == old_index)
            .map(|(alias, _)| alias.clone())
            .collect();
        for alias in aliases {
            inner.aliases.insert(alias, new_index.to_owned());
        }
        Ok(())
    }

    fn list_indices(&self) -> Vec<String> {
        let inner = self.lock();
        inner
            .indices
            .iter()
            .filter(|(_, state)| !state.deleted)
            .map(|(name, _)| name.clone())
            .collect()
    }
}

/// Outcome of a CAS-fenced rollover attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RolloverFenceOutcome {
    /// Both the job-slot CAS fence and write-index generation CAS succeeded.
    RolledOver {
        /// Backend rollover result.
        outcome: RolloverOutcome,
        /// Acquired job scheduler slot fence guard.
        fence: SlotFenceGuard,
    },
    /// The job-scheduler CAS slot fence rejected the attempt before touching the backend.
    LockRejected(FenceRejected),
    /// The backend write-index generation CAS rejected the attempt.
    CasConflict(RolloverCasConflict),
}

/// Result of a policy upsert (`PUT`).
#[derive(Debug, Clone, PartialEq)]
pub struct PutPolicyResult {
    /// Stored policy with updated metadata.
    pub policy: IsmPolicy,
    /// Whether the policy was newly created.
    pub created: bool,
}

/// One failed index entry in a batch operation response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailedIndex {
    /// Index name.
    pub index_name: String,
    /// Stable index UUID when available.
    pub index_uuid: Option<String>,
    /// Failure reason.
    pub reason: String,
}

/// Batch operation result shaped like OpenSearch ISM `_add`/`_remove`/`_change_policy` responses.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BatchResult {
    /// Number of indices successfully updated.
    pub updated_indices: usize,
    /// Whether any index failed.
    pub failures: bool,
    /// Failed indices and reasons.
    pub failed_indices: Vec<FailedIndex>,
}

impl BatchResult {
    fn push_failure(&mut self, index_name: impl Into<String>, reason: impl Into<String>) {
        self.push_failure_with_uuid(index_name, None, reason);
    }

    fn push_failure_with_uuid(
        &mut self,
        index_name: impl Into<String>,
        index_uuid: Option<String>,
        reason: impl Into<String>,
    ) {
        self.failures = true;
        self.failed_indices.push(FailedIndex {
            index_name: index_name.into(),
            index_uuid: index_uuid.filter(|u| !u.is_empty()),
            reason: reason.into(),
        });
    }

    /// Serializes the batch result to OpenSearch-compatible JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert(
            "updated_indices",
            JsonValue::u64(self.updated_indices as u64),
        );
        obj.insert("failures", JsonValue::Bool(self.failures));
        obj.insert(
            "failed_indices",
            JsonValue::Array(
                self.failed_indices
                    .iter()
                    .map(|failure| {
                        let mut item = JsonValue::object();
                        item.insert("index_name", JsonValue::string(&failure.index_name));
                        if let Some(uuid) = &failure.index_uuid {
                            item.insert("index_uuid", JsonValue::string(uuid));
                        }
                        item.insert("reason", JsonValue::string(&failure.reason));
                        item
                    })
                    .collect(),
            ),
        );
        obj
    }
}

/// Filter entry for `_change_policy` `include` clauses.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IncludeStateFilter {
    /// Match current ISM state name.
    pub state: Option<String>,
    /// Match current policy identifier.
    pub policy_id: Option<String>,
}

/// Request payload for `_change_policy`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ChangePolicyRequest {
    /// Target policy identifier.
    pub policy_id: String,
    /// Optional target state name.
    pub state: Option<String>,
    /// Optional include filters.
    pub include: Vec<IncludeStateFilter>,
    /// Whether to execute the newly entered policy actions immediately.
    pub immediate: bool,
}

impl IncludeStateFilter {
    fn matches(&self, managed: &ManagedIndex) -> bool {
        if let Some(state) = &self.state
            && managed.current_state != *state
        {
            return false;
        }
        if let Some(policy_id) = &self.policy_id
            && managed.policy_id != *policy_id
        {
            return false;
        }
        true
    }
}

/// Telemetry from one ISM engine tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IsmTickReport {
    /// Tick timestamp in Unix epoch milliseconds.
    pub now_ms: u64,
    /// Number of actions completed.
    pub actions_executed: usize,
    /// Number of state transitions taken.
    pub transitions: usize,
    /// Number of successful rollovers.
    pub rollovers: usize,
    /// Number of actions that entered the failed state.
    pub failures: usize,
    /// Number of indices auto-attached via `ism_template`.
    pub auto_attached: usize,
    /// Number of rollover attempts blocked by the job-slot lock fence.
    pub lock_rejected: usize,
    /// Number of rollover attempts blocked by write-index generation CAS.
    pub cas_conflicts: usize,
}

#[derive(Debug, Clone, PartialEq)]
struct ManagedIndex {
    index_name: String,
    target_index: String,
    policy_id: String,
    current_state: String,
    action_index: usize,
    current_action: Option<String>,
    step: Option<String>,
    failed: bool,
    failure_reason: Option<String>,
    retry_count: u32,
    last_transition_time_ms: Option<u64>,
    state_entered_at_ms: u64,
    action_start_time_ms: Option<u64>,
    step_start_time_ms: Option<u64>,
    rolled_over_to: Option<String>,
    rollover_expected_generation: Option<u64>,
    /// The user whose rights every action of the job runs with.
    user: Option<JobUser>,
    rt: runner::RunMeta,
}

impl ManagedIndex {
    fn to_json(&self) -> JsonValue {
        let opt_str = |v: &Option<String>| v.as_deref().map_or(JsonValue::Null, JsonValue::string);
        let opt_u64 = |v: Option<u64>| v.map_or(JsonValue::Null, JsonValue::u64);
        let mut o = JsonValue::object();
        o.insert("index_name", JsonValue::string(&self.index_name));
        o.insert("target_index", JsonValue::string(&self.target_index));
        o.insert("policy_id", JsonValue::string(&self.policy_id));
        o.insert("current_state", JsonValue::string(&self.current_state));
        o.insert("action_index", JsonValue::u64(self.action_index as u64));
        o.insert("current_action", opt_str(&self.current_action));
        o.insert("step", opt_str(&self.step));
        o.insert("failed", JsonValue::Bool(self.failed));
        o.insert("failure_reason", opt_str(&self.failure_reason));
        o.insert("retry_count", JsonValue::u64(u64::from(self.retry_count)));
        o.insert(
            "last_transition_time_ms",
            opt_u64(self.last_transition_time_ms),
        );
        o.insert(
            "state_entered_at_ms",
            JsonValue::u64(self.state_entered_at_ms),
        );
        o.insert("action_start_time_ms", opt_u64(self.action_start_time_ms));
        o.insert("step_start_time_ms", opt_u64(self.step_start_time_ms));
        o.insert("rolled_over_to", opt_str(&self.rolled_over_to));
        o.insert(
            "rollover_expected_generation",
            opt_u64(self.rollover_expected_generation),
        );
        if let Some(user) = &self.user {
            o.insert("user", JsonValue::string(user.to_text()));
        }
        o.insert("rt", self.rt.to_json());
        o
    }

    fn from_json(v: &JsonValue) -> Result<Self, String> {
        let req = |k: &str| {
            v.get_str(k)
                .map(str::to_owned)
                .ok_or_else(|| format!("managed index missing [{k}]"))
        };
        let opt_str = |k: &str| v.get_str(k).map(str::to_owned);
        Ok(Self {
            index_name: req("index_name")?,
            target_index: req("target_index")?,
            policy_id: req("policy_id")?,
            current_state: req("current_state")?,
            action_index: v.get_u64("action_index").unwrap_or(0) as usize,
            current_action: opt_str("current_action"),
            step: opt_str("step"),
            failed: v.get_bool("failed").unwrap_or(false),
            failure_reason: opt_str("failure_reason"),
            retry_count: v.get_u64("retry_count").unwrap_or(0) as u32,
            last_transition_time_ms: v.get_u64("last_transition_time_ms"),
            state_entered_at_ms: v.get_u64("state_entered_at_ms").unwrap_or(0),
            action_start_time_ms: v.get_u64("action_start_time_ms"),
            step_start_time_ms: v.get_u64("step_start_time_ms"),
            rolled_over_to: opt_str("rolled_over_to"),
            rollover_expected_generation: v.get_u64("rollover_expected_generation"),
            user: v.get_str("user").and_then(JobUser::from_text),
            rt: v
                .get("rt")
                .map(runner::RunMeta::from_json)
                .unwrap_or_default(),
        })
    }

    fn new(
        index_name: String,
        target_index: String,
        policy_id: String,
        state_name: String,
        now_ms: u64,
    ) -> Self {
        Self {
            index_name,
            target_index,
            policy_id,
            current_state: state_name,
            action_index: 0,
            current_action: None,
            step: None,
            failed: false,
            failure_reason: None,
            retry_count: 0,
            last_transition_time_ms: Some(now_ms),
            state_entered_at_ms: now_ms,
            action_start_time_ms: None,
            step_start_time_ms: None,
            rolled_over_to: None,
            rollover_expected_generation: None,
            user: None,
            rt: runner::RunMeta::at_attach(now_ms),
        }
    }
}

#[derive(Default)]
struct EngineState {
    policies: BTreeMap<String, IsmPolicy>,
    /// Raw entries for policies that could not be parsed by this version; kept unchanged for
    /// replication and re-export.
    unreadable_policies: BTreeMap<String, (JsonValue, String)>,
    /// The user who created or last changed each policy.
    policy_users: BTreeMap<String, JobUser>,
    managed: BTreeMap<String, ManagedIndex>,
    analyzer_refresh_counts: BTreeMap<String, u64>,
    /// Last job the runner served; the next round starts after it.
    cursor: String,
    last_scan_ms: u64,
}

enum ActionResult {
    Completed { retarget: Option<String> },
    RolledOver(RolloverOutcome),
    Pending,
    Failed(String),
    Deleted,
}

/// ISM policy and managed-index execution engine.
pub struct IsmEngine {
    backend: Arc<dyn IsmClusterBackend>,
    lock_store: Arc<dyn JobLockStore>,
    node_id: NodeId,
    clock: Arc<dyn QuorixClock>,
    bucket_epoch: AtomicU64,
    state: Mutex<EngineState>,
    native: std::sync::atomic::AtomicBool,
}

impl std::fmt::Debug for IsmEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.lock_state();
        f.debug_struct("IsmEngine")
            .field("node_id", &self.node_id)
            .field("policies", &state.policies.len())
            .field("managed_indices", &state.managed.len())
            .finish()
    }
}

impl IsmEngine {
    /// Creates an engine wired to `backend`, `lock_store`, node identity, and clock.
    #[must_use]
    pub fn new(
        backend: Arc<dyn IsmClusterBackend>,
        lock_store: Arc<dyn JobLockStore>,
        node_id: NodeId,
        clock: Arc<dyn QuorixClock>,
    ) -> Self {
        Self {
            backend,
            lock_store,
            node_id,
            clock,
            bucket_epoch: AtomicU64::new(0),
            state: Mutex::new(EngineState::default()),
            native: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Creates a compiled-in default engine backed by in-memory cluster and job-lock stores.
    #[must_use]
    pub fn in_memory_default() -> Arc<Self> {
        let clock: Arc<dyn QuorixClock> = Arc::new(SystemClock::new());
        let backend = Arc::new(InMemoryIsmCluster::new(Arc::clone(&clock)));
        let lock_store = Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock)));
        let node_id = NodeId::new("local-node").expect("static node id is valid");
        Arc::new(Self::new(backend, lock_store, node_id, clock))
    }

    /// Returns the engine with a fixed `bucket_epoch` for fenced rollover attempts.
    #[must_use]
    pub fn with_bucket_epoch(self, bucket_epoch: u64) -> Self {
        self.bucket_epoch.store(bucket_epoch, Ordering::SeqCst);
        self
    }

    /// Updates the bucket epoch used for future rollover fences.
    pub fn set_bucket_epoch(&self, bucket_epoch: u64) {
        self.bucket_epoch.store(bucket_epoch, Ordering::SeqCst);
    }

    /// Returns the local node identifier.
    #[must_use]
    pub fn node_id(&self) -> &NodeId {
        &self.node_id
    }

    /// Returns the cluster backend.
    #[must_use]
    pub fn backend(&self) -> Arc<dyn IsmClusterBackend> {
        Arc::clone(&self.backend)
    }

    /// Returns the engine's current clock timestamp in Unix epoch milliseconds.
    #[must_use]
    pub fn clock_now_ms(&self) -> u64 {
        self.clock.now_unix_ms()
    }

    /// Returns the job lock store.
    #[must_use]
    pub fn lock_store(&self) -> Arc<dyn JobLockStore> {
        Arc::clone(&self.lock_store)
    }

    fn lock_state(&self) -> MutexGuard<'_, EngineState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Executes a rollover behind both mandatory fences: the scheduler CAS slot lock and the
    /// backend `write_index_generation` compare-and-swap.
    #[must_use]
    pub fn execute_fenced_rollover(
        &self,
        alias_or_index: &str,
        expected_write_index_generation: u64,
        job_id: &str,
        scheduled_slot_ms: u64,
        bucket_epoch: u64,
    ) -> RolloverFenceOutcome {
        let fence = match self.lock_store.try_acquire_slot(
            job_id,
            scheduled_slot_ms,
            &self.node_id,
            bucket_epoch,
        ) {
            Ok(guard) => guard,
            Err(rejected) => return RolloverFenceOutcome::LockRejected(rejected),
        };
        match self
            .backend
            .rollover_with_cas(alias_or_index, expected_write_index_generation)
        {
            Ok(outcome) => RolloverFenceOutcome::RolledOver { outcome, fence },
            Err(conflict) => RolloverFenceOutcome::CasConflict(conflict),
        }
    }

    /// Serializes every policy and the managed-index table as JSON text for durable storage.
    #[must_use]
    pub fn export_state(&self) -> String {
        let state = self.lock_state();
        let mut policies =
            Vec::with_capacity(state.policies.len() + state.unreadable_policies.len());
        for policy in state.policies.values() {
            let mut entry = JsonValue::object();
            entry.insert("seq_no", JsonValue::u64(policy.seq_no));
            entry.insert("primary_term", JsonValue::u64(policy.primary_term));
            entry.insert("policy", policy.to_policy_json());
            if let Some(user) = state.policy_users.get(&policy.policy_id) {
                entry.insert("user", JsonValue::string(user.to_text()));
            }
            policies.push(entry);
        }
        for (raw_entry, _) in state.unreadable_policies.values() {
            policies.push(raw_entry.clone());
        }
        let managed: Vec<JsonValue> = state.managed.values().map(ManagedIndex::to_json).collect();
        let mut root = JsonValue::object();
        root.insert("policies", JsonValue::Array(policies));
        root.insert("managed", JsonValue::Array(managed));
        root.to_json_string()
    }

    /// Replaces all policies and managed indices with state produced by
    /// [`Self::export_state`]. Nothing is changed when the input envelope itself is invalid;
    /// individual unreadable policy entries are kept raw and logged as warnings.
    pub fn import_state(&self, raw: &str) -> Result<(), String> {
        let root = parse_json(raw)?;
        let mut policies = BTreeMap::new();
        let mut unreadable_policies = BTreeMap::new();
        let mut policy_users = BTreeMap::new();
        for (idx, entry) in root
            .get("policies")
            .and_then(JsonValue::as_array)
            .ok_or("missing [policies]")?
            .iter()
            .enumerate()
        {
            let doc = entry.get("policy").ok_or("policy entry without [policy]")?;
            match IsmPolicy::from_json_with_id(doc, None, 0) {
                Ok(mut policy) => {
                    policy.seq_no = entry.get_u64("seq_no").unwrap_or(0);
                    policy.primary_term = entry.get_u64("primary_term").unwrap_or(1);
                    if let Some(user) = entry.get_str("user").and_then(JobUser::from_text) {
                        policy_users.insert(policy.policy_id.clone(), user);
                    }
                    policies.insert(policy.policy_id.clone(), policy);
                }
                Err(err) => {
                    let id = doc
                        .get_str("policy_id")
                        .map_or_else(|| format!("__unreadable_{idx}"), str::to_owned);
                    eprintln!(
                        "quorix: warning: ISM policy [{id}] cannot be read by this version and was kept raw: {err}"
                    );
                    unreadable_policies.insert(id, (entry.clone(), err));
                }
            }
        }
        let mut managed = BTreeMap::new();
        for entry in root
            .get("managed")
            .and_then(JsonValue::as_array)
            .ok_or("missing [managed]")?
        {
            let item = ManagedIndex::from_json(entry)?;
            managed.insert(item.index_name.clone(), item);
        }
        let mut state = self.lock_state();
        state.policies = policies;
        state.unreadable_policies = unreadable_policies;
        state.policy_users = policy_users;
        state.managed = managed;
        Ok(())
    }

    /// Returns the parse error if `policy_id` was preserved raw because this version cannot read it.
    #[must_use]
    pub fn unreadable_policy_error(&self, policy_id: &str) -> Option<String> {
        self.lock_state()
            .unreadable_policies
            .get(policy_id)
            .map(|(_, err)| err.clone())
    }

    /// Removes an unreadable raw policy entry if present.
    #[must_use]
    pub fn remove_unreadable_policy(&self, policy_id: &str) -> bool {
        self.lock_state()
            .unreadable_policies
            .remove(policy_id)
            .is_some()
    }

    /// Returns all policies sorted by policy id.
    #[must_use]
    pub fn list_policies(&self) -> Vec<IsmPolicy> {
        self.lock_state().policies.values().cloned().collect()
    }

    /// Returns one policy by id.
    #[must_use]
    pub fn get_policy(&self, policy_id: &str) -> Option<IsmPolicy> {
        self.lock_state().policies.get(policy_id).cloned()
    }

    /// Returns the number of managed indices.
    #[must_use]
    pub fn managed_index_count(&self) -> usize {
        self.lock_state().managed.len()
    }

    /// Creates a new policy, returning an error if it already exists.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::ResourceAlreadyExists`] when the policy id exists, or
    /// [`QuorixError::IllegalArgument`] when validation fails.
    pub fn create_policy(&self, id: &str, mut policy: IsmPolicy) -> QuorixResult<IsmPolicy> {
        let mut state = self.lock_state();
        if state.policies.contains_key(id) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "policy".to_owned(),
                resource_id: id.to_owned(),
                index_uuid: None,
                reason: format!("policy [{id}] already exists"),
            });
        }
        let now = self.clock.now_unix_ms();
        policy.policy_id = id.to_owned();
        policy.seq_no = 0;
        policy.primary_term = 1;
        policy.last_updated_time_ms = now;
        for template in &mut policy.ism_template {
            if template.last_updated_time_ms.is_none() {
                template.last_updated_time_ms = Some(now);
            }
        }
        policy
            .validate()
            .map_err(|reason| QuorixError::IllegalArgument { reason })?;
        state.policies.insert(id.to_owned(), policy.clone());
        self.auto_attach_locked(&mut state, now);
        Ok(policy)
    }

    /// Creates or updates a policy with optimistic concurrency checks.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::VersionConflict`] when `if_seq_no`/`if_primary_term` do not match,
    /// or [`QuorixError::IllegalArgument`] when validation fails.
    pub fn put_policy(
        &self,
        id: &str,
        policy: IsmPolicy,
        if_seq_no: Option<u64>,
        if_primary_term: Option<u64>,
    ) -> QuorixResult<PutPolicyResult> {
        self.put_policy_as(id, policy, if_seq_no, if_primary_term, None)
    }

    /// Like [`Self::put_policy`]; `user` is stored with the policy, and the jobs that it attaches
    /// through an `ism_template` run with the rights of that user.
    ///
    /// # Errors
    ///
    /// The same errors as [`Self::put_policy`].
    pub fn put_policy_as(
        &self,
        id: &str,
        mut policy: IsmPolicy,
        if_seq_no: Option<u64>,
        if_primary_term: Option<u64>,
        user: Option<JobUser>,
    ) -> QuorixResult<PutPolicyResult> {
        let mut state = self.lock_state();
        let now = self.clock.now_unix_ms();
        policy.policy_id = id.to_owned();
        for template in &mut policy.ism_template {
            if template.last_updated_time_ms.is_none() {
                template.last_updated_time_ms = Some(now);
            }
        }
        policy
            .validate()
            .map_err(|reason| QuorixError::IllegalArgument { reason })?;
        let existing = state.policies.get(id).cloned();
        let created = existing.is_none();
        if let Some(existing) = &existing {
            let conflict_seq = if_seq_no.is_some_and(|seq| seq != existing.seq_no);
            let conflict_term = if_primary_term.is_some_and(|term| term != existing.primary_term);
            if conflict_seq || conflict_term {
                let req_seq = if_seq_no.unwrap_or(existing.seq_no);
                let req_term = if_primary_term.unwrap_or(existing.primary_term);
                return Err(QuorixError::VersionConflict {
                    index: ".opendistro-ism-config".to_owned(),
                    index_uuid: Some("_na_".to_owned()),
                    shard: Some(quorix_common::ShardId::new(0)),
                    reason: format!(
                        "[{id}]: version conflict, required seqNo [{req_seq}], primary term [{req_term}]. current document has seqNo [{}] and primary term [{}]",
                        existing.seq_no, existing.primary_term
                    ),
                });
            }
            policy.seq_no = existing.seq_no.saturating_add(1);
            policy.primary_term = existing.primary_term;
        } else {
            policy.seq_no = 0;
            policy.primary_term = 1;
        }
        policy.last_updated_time_ms = now;
        state.unreadable_policies.remove(id);
        state.policies.insert(id.to_owned(), policy.clone());
        match user {
            Some(user) => {
                state.policy_users.insert(id.to_owned(), user);
            }
            None => {
                state.policy_users.remove(id);
            }
        }
        if !self.is_native() {
            self.auto_attach_locked(&mut state, now);
        }
        Ok(PutPolicyResult { policy, created })
    }

    /// Deletes a policy if it is not attached to managed indices.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::ResourceNotFound`], [`QuorixError::VersionConflict`], or
    /// [`QuorixError::IllegalArgument`].
    pub fn delete_policy(
        &self,
        id: &str,
        if_seq_no: Option<u64>,
        if_primary_term: Option<u64>,
    ) -> QuorixResult<IsmPolicy> {
        let mut state = self.lock_state();
        let Some(existing) = state.policies.get(id).cloned() else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "policy".to_owned(),
                resource_id: id.to_owned(),
                reason: format!("policy [{id}] not found"),
            });
        };
        if let Some(seq) = if_seq_no
            && seq != existing.seq_no
        {
            return Err(QuorixError::VersionConflict {
                index: ".opendistro-ism-config".to_owned(),
                index_uuid: None,
                shard: None,
                reason: format!(
                    "policy [{id}]: version conflict, required seqNo [{seq}], current seqNo [{}]",
                    existing.seq_no
                ),
            });
        }
        if let Some(term) = if_primary_term
            && term != existing.primary_term
        {
            return Err(QuorixError::VersionConflict {
                index: ".opendistro-ism-config".to_owned(),
                index_uuid: None,
                shard: None,
                reason: format!(
                    "policy [{id}]: version conflict, required primary term [{term}], current primary term [{}]",
                    existing.primary_term
                ),
            });
        }
        let attached = state
            .managed
            .values()
            .filter(|managed| managed.policy_id == id)
            .count();
        if attached > 0 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "policy [{id}] is attached to {attached} managed index(es) and cannot be deleted"
                ),
            });
        }
        state.policies.remove(id);
        state.policy_users.remove(id);
        Ok(existing)
    }

    /// Attaches `policy_id` to `indices`.
    #[must_use]
    pub fn attach_policy(&self, indices: &[String], policy_id: &str) -> BatchResult {
        self.attach_policy_as(indices, policy_id, None)
    }

    /// Like [`Self::attach_policy`] for a request of `requester`: indices that the requester may
    /// not manage are left out, and the actions of the jobs run with the rights of the requester.
    #[must_use]
    pub fn attach_policy_as(
        &self,
        indices: &[String],
        policy_id: &str,
        requester: Option<&SecurityContext>,
    ) -> BatchResult {
        let user = requester.and_then(JobUser::of);
        let mut state = self.lock_state();
        let mut result = BatchResult::default();
        let Some(policy) = state.policies.get(policy_id).cloned() else {
            for index in indices {
                result.push_failure(
                    index.clone(),
                    format!("policy [{policy_id}] does not exist"),
                );
            }
            return result;
        };
        let native = self.is_native();
        let now = self.clock.now_unix_ms();
        for index in indices {
            if let Some(sec) = requester
                && !self.backend.may_manage(sec, index)
            {
                continue;
            }
            let Some(metrics) = self.backend.metrics(index) else {
                if !native {
                    result.push_failure(index.clone(), "index not found");
                }
                continue;
            };
            let uuid = (!metrics.index_uuid.is_empty()).then(|| metrics.index_uuid.clone());
            if metrics.deleted {
                if !native {
                    result.push_failure_with_uuid(index.clone(), uuid, "index is deleted");
                }
                continue;
            }
            if state.managed.contains_key(index) {
                result.push_failure_with_uuid(
                    index.clone(),
                    uuid,
                    "This index already has a policy, use the update policy API to update index policies",
                );
                continue;
            }
            let target = metrics
                .alias_write_index
                .clone()
                .unwrap_or_else(|| index.clone());
            if state
                .managed
                .values()
                .any(|managed| managed.target_index == target)
            {
                result.push_failure_with_uuid(
                    index.clone(),
                    uuid,
                    format!("index target [{target}] is already managed by another entry"),
                );
                continue;
            }
            let mut job = ManagedIndex::new(
                index.clone(),
                target,
                policy_id.to_owned(),
                policy.default_state.clone(),
                now,
            );
            job.user.clone_from(&user);
            state.managed.insert(index.clone(), job);
            result.updated_indices += 1;
        }
        result
    }

    /// Removes `indices` from ISM management.
    #[must_use]
    pub fn remove_policy_from_indices(&self, indices: &[String]) -> BatchResult {
        let mut state = self.lock_state();
        let mut result = BatchResult::default();
        for index in indices {
            if state.managed.remove(index).is_some() {
                result.updated_indices += 1;
            } else {
                let uuid = self
                    .backend
                    .metrics(index)
                    .map(|m| m.index_uuid)
                    .filter(|u| !u.is_empty());
                result.push_failure_with_uuid(
                    index.clone(),
                    uuid,
                    "This index does not have a policy to remove",
                );
            }
        }
        result
    }

    /// Changes the policy (and optionally state) for `indices`.
    #[must_use]
    pub fn change_policy(&self, indices: &[String], request: &ChangePolicyRequest) -> BatchResult {
        self.change_policy_as(indices, request, None)
    }

    /// Like [`Self::change_policy`] for a request of `requester`, whose rights the jobs run with
    /// from then on.
    #[must_use]
    pub fn change_policy_as(
        &self,
        indices: &[String],
        request: &ChangePolicyRequest,
        requester: Option<&SecurityContext>,
    ) -> BatchResult {
        let user = requester.and_then(JobUser::of);
        let mut result = BatchResult::default();
        let now = self.clock.now_unix_ms();
        {
            let mut state = self.lock_state();
            let Some(target_policy) = state.policies.get(&request.policy_id).cloned() else {
                for index in indices {
                    result.push_failure(
                        index.clone(),
                        format!("policy [{}] does not exist", request.policy_id),
                    );
                }
                return result;
            };
            if let Some(state_name) = &request.state
                && target_policy.state(state_name).is_none()
            {
                for index in indices {
                    result.push_failure(
                        index.clone(),
                        format!(
                            "state [{state_name}] does not exist in policy [{}]",
                            request.policy_id
                        ),
                    );
                }
                return result;
            }
            for index in indices {
                let Some(managed) = state.managed.get(index).cloned() else {
                    let uuid = self
                        .backend
                        .metrics(index)
                        .map(|m| m.index_uuid)
                        .filter(|u| !u.is_empty());
                    result.push_failure_with_uuid(
                        index.clone(),
                        uuid,
                        "This index is not being managed",
                    );
                    continue;
                };
                if !request.include.is_empty()
                    && !request
                        .include
                        .iter()
                        .any(|filter| filter.matches(&managed))
                {
                    continue;
                }
                let next_state = if let Some(state_name) = &request.state {
                    state_name.clone()
                } else if target_policy.state(&managed.current_state).is_some() {
                    managed.current_state.clone()
                } else {
                    target_policy.default_state.clone()
                };
                let mut updated = managed;
                updated.user.clone_from(&user);
                updated.policy_id = request.policy_id.clone();
                updated.current_state = next_state;
                updated.action_index = 0;
                updated.current_action = None;
                updated.action_start_time_ms = None;
                updated.step = None;
                updated.step_start_time_ms = None;
                updated.failed = false;
                updated.failure_reason = None;
                updated.retry_count = 0;
                updated.rollover_expected_generation = None;
                updated.last_transition_time_ms = Some(now);
                updated.state_entered_at_ms = now;
                let restart_state = updated.current_state.clone();
                updated.rt.restart(now, &restart_state);
                state.managed.insert(index.clone(), updated);
                result.updated_indices += 1;
            }
        }
        if request.immediate && result.updated_indices > 0 && !self.is_native() {
            let _ = self.tick_at(now);
        }
        result
    }

    /// Retries failed managed indices on their next scheduled tick.
    #[must_use]
    pub fn retry_indices(&self, indices: &[String]) -> BatchResult {
        let native = self.is_native();
        let mut state = self.lock_state();
        let mut result = BatchResult::default();
        for index in indices {
            let uuid = self
                .backend
                .metrics(index)
                .map(|m| m.index_uuid)
                .filter(|u| !u.is_empty());
            let Some(managed) = state.managed.get_mut(index) else {
                result.push_failure_with_uuid(
                    index.clone(),
                    uuid,
                    "This index is not being managed.",
                );
                continue;
            };
            if native {
                if managed.rt.retry() {
                    result.updated_indices += 1;
                } else {
                    result.push_failure_with_uuid(
                        index.clone(),
                        uuid,
                        "This index has no metadata information",
                    );
                }
                continue;
            }
            if !managed.failed {
                result.push_failure_with_uuid(
                    index.clone(),
                    uuid,
                    "index is not in a failed state",
                );
                continue;
            }
            managed.failed = false;
            managed.failure_reason = None;
            managed.step = Some("pending".to_owned());
            managed.step_start_time_ms = None;
            managed.retry_count = managed.retry_count.saturating_add(1);
            result.updated_indices += 1;
        }
        result
    }

    /// Refreshes search analyzers for `indices`, recording per-index refresh counters.
    #[must_use]
    pub fn refresh_search_analyzers(&self, indices: &[String]) -> BatchResult {
        let mut state = self.lock_state();
        let mut result = BatchResult::default();
        for index in indices {
            match self.backend.metrics(index) {
                Some(metrics) if !metrics.deleted => {
                    let entry = state
                        .analyzer_refresh_counts
                        .entry(index.clone())
                        .or_insert(0);
                    *entry = entry.saturating_add(1);
                    result.updated_indices += 1;
                }
                _ => result.push_failure(index.clone(), "index not found"),
            }
        }
        result
    }

    /// Returns the analyzer refresh count for `index` (used by diagnostics/tests).
    #[must_use]
    pub fn analyzer_refresh_count(&self, index: &str) -> u64 {
        self.lock_state()
            .analyzer_refresh_counts
            .get(index)
            .copied()
            .unwrap_or(0)
    }

    /// The policy an `ism_template` picks for `index_name`: the highest priority first, and a
    /// policy whose user may not manage the index is passed over.
    fn choose_template(
        &self,
        state: &EngineState,
        index_name: &str,
    ) -> Option<(String, String, Option<JobUser>)> {
        let mut found: Vec<(u32, &String, &IsmPolicy)> = Vec::new();
        for (policy_id, policy) in &state.policies {
            let best = policy
                .ism_template
                .iter()
                .filter(|template| template.matches(index_name))
                .map(|template| template.priority)
                .max();
            if let Some(priority) = best {
                found.push((priority, policy_id, policy));
            }
        }
        found.sort_by_key(|a| std::cmp::Reverse(a.0));
        found.into_iter().find_map(|(_, policy_id, policy)| {
            let user = state.policy_users.get(policy_id);
            if user.is_some_and(|user| !self.backend.user_may_manage(user, index_name)) {
                return None;
            }
            Some((
                policy_id.clone(),
                policy.default_state.clone(),
                user.cloned(),
            ))
        })
    }

    fn auto_attach_locked(&self, state: &mut EngineState, now_ms: u64) -> usize {
        if state.policies.values().all(|p| p.ism_template.is_empty()) {
            return 0;
        }
        let mut attached = 0usize;
        for index in self.backend.list_indices() {
            if state.managed.contains_key(&index) {
                continue;
            }
            if state
                .managed
                .values()
                .any(|managed| managed.target_index == index)
            {
                continue;
            }
            if self.backend.creation_time_ms(&index).is_none() {
                continue;
            }
            let Some((policy_id, default_state, user)) = self.choose_template(state, &index) else {
                continue;
            };
            let mut job = ManagedIndex::new(
                index.clone(),
                index.clone(),
                policy_id,
                default_state,
                now_ms,
            );
            job.user = user;
            state.managed.insert(index, job);
            attached += 1;
        }
        attached
    }

    /// Runs one deterministic engine tick at the current clock time.
    #[must_use]
    pub fn tick(&self) -> IsmTickReport {
        self.tick_at(self.clock.now_unix_ms())
    }

    /// Runs one engine tick at `now_ms`: auto-attaches templates, executes due actions and
    /// rollovers behind double fences, and evaluates transitions.
    #[must_use]
    pub fn tick_at(&self, now_ms: u64) -> IsmTickReport {
        let mut report = IsmTickReport {
            now_ms,
            ..IsmTickReport::default()
        };
        let mut state = self.lock_state();
        report.auto_attached = self.auto_attach_locked(&mut state, now_ms);
        let keys: Vec<String> = state.managed.keys().cloned().collect();
        for key in keys {
            let Some(mut managed) = state.managed.remove(&key) else {
                continue;
            };
            let _acting = act_as(managed.user.as_ref());
            let Some(policy) = state.policies.get(&managed.policy_id).cloned() else {
                managed.failed = true;
                managed.failure_reason =
                    Some(format!("policy [{}] does not exist", managed.policy_id));
                managed.step = Some("failed".to_owned());
                report.failures += 1;
                state.managed.insert(key, managed);
                continue;
            };
            if managed.failed {
                state.managed.insert(key, managed);
                continue;
            }
            let Some(state_def) = policy.state(&managed.current_state).cloned() else {
                managed.failed = true;
                managed.failure_reason = Some(format!(
                    "state [{}] does not exist in policy [{}]",
                    managed.current_state, managed.policy_id
                ));
                managed.step = Some("failed".to_owned());
                report.failures += 1;
                state.managed.insert(key, managed);
                continue;
            };

            let mut extras: Vec<ManagedIndex> = Vec::new();
            let mut remove_original = false;
            let mut pending = false;

            while managed.action_index < state_def.actions.len() {
                let action = state_def.actions[managed.action_index].clone();
                managed.current_action = Some(action.name().to_owned());
                if managed.action_start_time_ms.is_none() {
                    managed.action_start_time_ms = Some(now_ms);
                }
                match self.execute_action(&action, &mut managed, now_ms, &mut report) {
                    ActionResult::Completed { retarget } => {
                        if let Some(new_target) = retarget {
                            managed.target_index = new_target;
                        }
                        managed.action_index += 1;
                        managed.current_action = None;
                        managed.action_start_time_ms = None;
                        managed.step = None;
                        managed.step_start_time_ms = None;
                        report.actions_executed += 1;
                    }
                    ActionResult::Deleted => {
                        report.actions_executed += 1;
                        remove_original = true;
                        break;
                    }
                    ActionResult::RolledOver(outcome) => {
                        report.actions_executed += 1;
                        report.rollovers += 1;
                        managed.rollover_expected_generation = None;
                        managed.rolled_over_to = Some(outcome.new_index.clone());
                        if managed.index_name == outcome.old_index {
                            managed.action_index += 1;
                            managed.current_action = None;
                            managed.action_start_time_ms = None;
                            managed.step = None;
                            managed.step_start_time_ms = None;
                            let mut next = ManagedIndex::new(
                                outcome.new_index.clone(),
                                outcome.new_index.clone(),
                                managed.policy_id.clone(),
                                policy.default_state.clone(),
                                now_ms,
                            );
                            next.user.clone_from(&managed.user);
                            extras.push(next);
                        } else {
                            let mut old_entry = managed.clone();
                            old_entry.index_name = outcome.old_index.clone();
                            old_entry.target_index = outcome.old_index.clone();
                            old_entry.action_index += 1;
                            old_entry.current_action = None;
                            old_entry.action_start_time_ms = None;
                            old_entry.step = None;
                            old_entry.step_start_time_ms = None;
                            old_entry.rollover_expected_generation = None;
                            old_entry.rolled_over_to = Some(outcome.new_index.clone());
                            extras.push(old_entry);

                            managed.target_index = outcome.new_index.clone();
                            managed.current_state = policy.default_state.clone();
                            managed.action_index = 0;
                            managed.current_action = None;
                            managed.action_start_time_ms = None;
                            managed.step = None;
                            managed.step_start_time_ms = None;
                            managed.failed = false;
                            managed.failure_reason = None;
                            managed.retry_count = 0;
                            managed.rollover_expected_generation = None;
                            managed.last_transition_time_ms = Some(now_ms);
                            managed.state_entered_at_ms = now_ms;
                            break;
                        }
                    }
                    ActionResult::Pending => {
                        managed.step = Some("pending".to_owned());
                        managed.step_start_time_ms.get_or_insert(now_ms);
                        pending = true;
                        break;
                    }
                    ActionResult::Failed(reason) => {
                        managed.failed = true;
                        managed.failure_reason = Some(reason);
                        managed.step = Some("failed".to_owned());
                        report.failures += 1;
                        break;
                    }
                }
            }

            if remove_original {
                continue;
            }

            if !pending
                && !managed.failed
                && managed.action_index >= state_def.actions.len()
                && let Some(metrics) = self
                    .backend
                    .metrics(&managed.target_index)
                    .or_else(|| self.backend.metrics(&managed.index_name))
            {
                let state_age_ms = now_ms.saturating_sub(managed.state_entered_at_ms);
                for transition in &state_def.transitions {
                    if transition
                        .conditions
                        .matches_with_state_age(&metrics, now_ms, state_age_ms)
                    {
                        managed.current_state = transition.state_name.clone();
                        managed.action_index = 0;
                        managed.current_action = None;
                        managed.action_start_time_ms = None;
                        managed.step = None;
                        managed.step_start_time_ms = None;
                        managed.rollover_expected_generation = None;
                        managed.last_transition_time_ms = Some(now_ms);
                        managed.state_entered_at_ms = now_ms;
                        report.transitions += 1;
                        break;
                    }
                }
            }

            for extra in extras {
                state
                    .managed
                    .entry(extra.index_name.clone())
                    .or_insert(extra);
            }
            state.managed.insert(key, managed);
        }
        report
    }

    fn execute_action(
        &self,
        action: &IsmAction,
        managed: &mut ManagedIndex,
        now_ms: u64,
        report: &mut IsmTickReport,
    ) -> ActionResult {
        let metrics = self
            .backend
            .metrics(&managed.target_index)
            .or_else(|| self.backend.metrics(&managed.index_name));
        match action {
            IsmAction::Rollover {
                min_size_bytes,
                min_doc_count,
                min_index_age_ms,
                min_primary_shard_size_bytes,
                copy_alias,
            } => {
                let Some(metrics) = metrics else {
                    return ActionResult::Failed(format!(
                        "cannot evaluate rollover: index [{}] metrics unavailable",
                        managed.target_index
                    ));
                };
                if metrics.deleted {
                    return ActionResult::Failed(format!(
                        "cannot evaluate rollover: index [{}] is deleted",
                        managed.target_index
                    ));
                }
                let mut specified = false;
                let mut due = false;
                if let Some(min_age) = min_index_age_ms {
                    specified = true;
                    due |= metrics.index_age_ms >= *min_age;
                }
                if let Some(min_docs) = min_doc_count {
                    specified = true;
                    due |= metrics.doc_count >= *min_docs;
                }
                if let Some(min_size) = min_size_bytes {
                    specified = true;
                    due |= metrics.size_bytes >= *min_size;
                }
                if let Some(min_primary) = min_primary_shard_size_bytes {
                    specified = true;
                    due |= metrics.primary_shard_size_bytes >= *min_primary;
                }
                if specified && !due {
                    return ActionResult::Pending;
                }
                let expected = if let Some(expected) = managed.rollover_expected_generation {
                    expected
                } else {
                    let generation = self
                        .backend
                        .write_index_generation(&managed.index_name)
                        .or_else(|| self.backend.write_index_generation(&managed.target_index))
                        .unwrap_or(metrics.write_index_generation);
                    managed.rollover_expected_generation = Some(generation);
                    generation
                };
                let job_id = rollover_job_id(&managed.index_name);
                let bucket_epoch = self.bucket_epoch.load(Ordering::SeqCst);
                match self.execute_fenced_rollover(
                    &managed.index_name,
                    expected,
                    &job_id,
                    now_ms,
                    bucket_epoch,
                ) {
                    RolloverFenceOutcome::RolledOver { outcome, .. } => {
                        if *copy_alias
                            && let Err(reason) = self
                                .backend
                                .copy_alias(&outcome.old_index, &outcome.new_index)
                        {
                            return ActionResult::Failed(reason);
                        }
                        ActionResult::RolledOver(outcome)
                    }
                    RolloverFenceOutcome::LockRejected(rejected) => {
                        report.lock_rejected += 1;
                        let _ = rejected;
                        ActionResult::Pending
                    }
                    RolloverFenceOutcome::CasConflict(conflict) => {
                        report.cas_conflicts += 1;
                        ActionResult::Failed(format!("rollover CAS conflict: {conflict}"))
                    }
                }
            }
            IsmAction::ReadOnly => match self.backend.set_read_only(&managed.target_index, true) {
                Ok(()) => ActionResult::Completed { retarget: None },
                Err(reason) => ActionResult::Failed(reason),
            },
            IsmAction::ReadWrite => {
                match self.backend.set_read_only(&managed.target_index, false) {
                    Ok(()) => ActionResult::Completed { retarget: None },
                    Err(reason) => ActionResult::Failed(reason),
                }
            }
            IsmAction::ReplicaCount { number_of_replicas } => {
                match self
                    .backend
                    .set_replicas(&managed.target_index, *number_of_replicas)
                {
                    Ok(()) => ActionResult::Completed { retarget: None },
                    Err(reason) => ActionResult::Failed(reason),
                }
            }
            IsmAction::ForceMerge { max_num_segments } => {
                match self
                    .backend
                    .force_merge(&managed.target_index, *max_num_segments)
                {
                    Ok(()) => ActionResult::Completed { retarget: None },
                    Err(reason) => ActionResult::Failed(reason),
                }
            }
            IsmAction::Shrink {
                num_new_shards,
                max_shard_size_bytes,
                percentage_of_source_shards,
                target_index_name_template,
            } => {
                let request = ShrinkRequest {
                    num_new_shards: *num_new_shards,
                    max_shard_size_bytes: *max_shard_size_bytes,
                    percentage_of_source_shards: *percentage_of_source_shards,
                    target_index_name_template: target_index_name_template.clone(),
                };
                match self.backend.shrink(&managed.target_index, &request) {
                    Ok(new_index) => {
                        let retarget = (new_index != managed.target_index).then_some(new_index);
                        ActionResult::Completed { retarget }
                    }
                    Err(reason) => ActionResult::Failed(reason),
                }
            }
            IsmAction::Open => match self.backend.open_index(&managed.target_index) {
                Ok(()) => ActionResult::Completed { retarget: None },
                Err(reason) => ActionResult::Failed(reason),
            },
            IsmAction::Close => match self.backend.close_index(&managed.target_index) {
                Ok(()) => ActionResult::Completed { retarget: None },
                Err(reason) => ActionResult::Failed(reason),
            },
            IsmAction::Delete => match self.backend.delete_index(&managed.target_index) {
                Ok(()) => ActionResult::Deleted,
                Err(reason) => ActionResult::Failed(reason),
            },
            IsmAction::Snapshot {
                repository,
                snapshot,
            } => match self
                .backend
                .take_snapshot(&managed.target_index, repository, snapshot)
            {
                Ok(()) => ActionResult::Completed { retarget: None },
                Err(reason) => ActionResult::Failed(reason),
            },
            IsmAction::IndexPriority { priority } => {
                match self
                    .backend
                    .set_index_priority(&managed.target_index, *priority)
                {
                    Ok(()) => ActionResult::Completed { retarget: None },
                    Err(reason) => ActionResult::Failed(reason),
                }
            }
            IsmAction::Alias { actions } => {
                match self.backend.apply_alias_ops(&managed.target_index, actions) {
                    Ok(()) => ActionResult::Completed { retarget: None },
                    Err(reason) => ActionResult::Failed(reason),
                }
            }
            IsmAction::Notification {
                destination,
                message_template,
                ..
            } => {
                let message = message_template
                    .replace("{{index}}", &managed.target_index)
                    .replace("{{state}}", &managed.current_state)
                    .replace("{{policy_id}}", &managed.policy_id);
                match self
                    .backend
                    .send_notification(&managed.target_index, destination, &message)
                {
                    Ok(()) => ActionResult::Completed { retarget: None },
                    Err(reason) => ActionResult::Failed(reason),
                }
            }
            IsmAction::Allocation {
                require,
                include,
                exclude,
                wait_for,
            } => {
                let allocation = AllocationSettings {
                    require: require.clone(),
                    include: include.clone(),
                    exclude: exclude.clone(),
                    wait_for: wait_for.clone(),
                };
                match self
                    .backend
                    .apply_allocation(&managed.target_index, &allocation)
                {
                    Ok(()) => ActionResult::Completed { retarget: None },
                    Err(reason) => ActionResult::Failed(reason),
                }
            }
        }
    }

    /// Returns OpenSearch-compatible explain JSON for a single index or all managed indices.
    #[must_use]
    pub fn explain_json(&self, index: Option<&str>) -> JsonValue {
        if self.is_native() {
            return self.native_explain(index);
        }
        let state = self.lock_state();
        if let Some(index_name) = index {
            let mut root = JsonValue::object();
            if let Some(managed) = state.managed.get(index_name) {
                root.insert(index_name, self.explain_entry(&state, managed));
            } else {
                let mut entry = JsonValue::object();
                entry.insert("index", JsonValue::string(index_name));
                entry.insert("managed", JsonValue::Bool(false));
                root.insert(index_name, entry);
            }
            root.insert(
                "total_managed_indices",
                JsonValue::u64(state.managed.len() as u64),
            );
            return root;
        }
        let mut root = JsonValue::object();
        for (index_name, managed) in &state.managed {
            root.insert(index_name, self.explain_entry(&state, managed));
        }
        root.insert(
            "total_managed_indices",
            JsonValue::u64(state.managed.len() as u64),
        );
        root
    }

    fn explain_entry(&self, state: &EngineState, managed: &ManagedIndex) -> JsonValue {
        let policy = state.policies.get(&managed.policy_id);
        let state_def = policy.and_then(|p| p.state(&managed.current_state));
        let actions: Vec<JsonValue> = state_def
            .map(|s| {
                s.actions
                    .iter()
                    .map(|a| JsonValue::string(a.name()))
                    .collect()
            })
            .unwrap_or_default();
        let transitions: Vec<JsonValue> = state_def
            .map(|s| {
                s.transitions
                    .iter()
                    .map(|t| JsonValue::string(&t.state_name))
                    .collect()
            })
            .unwrap_or_default();
        let mut state_json = JsonValue::object();
        state_json.insert("name", JsonValue::string(&managed.current_state));
        state_json.insert("actions", JsonValue::Array(actions));
        state_json.insert("transitions", JsonValue::Array(transitions));

        let mut action_json = JsonValue::object();
        action_json.insert(
            "name",
            JsonValue::string(managed.current_action.as_deref().unwrap_or("")),
        );
        if let Some(start) = managed.action_start_time_ms {
            action_json.insert("start_time", JsonValue::u64(start));
        }

        let mut step_json = JsonValue::object();
        step_json.insert(
            "name",
            JsonValue::string(managed.step.as_deref().unwrap_or("")),
        );
        step_json.insert(
            "step_status",
            JsonValue::string(if managed.failed {
                "failed"
            } else {
                managed.step.as_deref().unwrap_or("completed")
            }),
        );
        if let Some(start) = managed.step_start_time_ms {
            step_json.insert("start_time", JsonValue::u64(start));
        }

        let mut info = JsonValue::object();
        if let Some(reason) = &managed.failure_reason {
            info.insert("message", JsonValue::string(reason));
        }

        let mut entry = JsonValue::object();
        entry.insert("index", JsonValue::string(&managed.target_index));
        entry.insert("managed", JsonValue::Bool(true));
        entry.insert("policy_id", JsonValue::string(&managed.policy_id));
        entry.insert("state", state_json);
        entry.insert("action", action_json);
        entry.insert("step", step_json);
        entry.insert(
            "retry_count",
            JsonValue::u64(u64::from(managed.retry_count)),
        );
        entry.insert("failed", JsonValue::Bool(managed.failed));
        entry.insert("info", info);
        if let Some(time) = managed.last_transition_time_ms {
            entry.insert("last_transition_time", JsonValue::u64(time));
        }
        if let Some(target) = &managed.rolled_over_to {
            entry.insert("rolled_over_to", JsonValue::string(target));
        }
        entry
    }

    /// Applies `ism_template` auto-attachment for a newly restored index and returns whether it
    /// was attached.
    ///
    /// When `.opendistro-ism-config` is restored, all previously failed managed indices are
    /// reset so ISM policies cleanly resume execution.
    pub fn post_restore_auto_attach(&self, index_name: &str) -> bool {
        let mut state = self.lock_state();
        if index_name == ".opendistro-ism-config" || index_name.starts_with(".opendistro-ism-") {
            let now = self.clock.now_unix_ms();
            let mut reactivated = false;
            for managed in state.managed.values_mut() {
                if managed.failed {
                    managed.failed = false;
                    managed.failure_reason = None;
                    managed.retry_count = 0;
                }
                managed.last_transition_time_ms = Some(now);
                reactivated = true;
            }
            return reactivated;
        }
        if state.managed.contains_key(index_name) {
            return false;
        }
        let Some((policy_id, default_state, user)) = self.choose_template(&state, index_name)
        else {
            return false;
        };
        let now = self.clock.now_unix_ms();
        let mut job = ManagedIndex::new(
            index_name.to_owned(),
            index_name.to_owned(),
            policy_id,
            default_state,
            now,
        );
        job.user = user;
        state.managed.insert(index_name.to_owned(), job);
        true
    }
}

/// Returns the deterministic scheduler job id used for rollover fencing of `index`.
#[must_use]
pub fn rollover_job_id(index: &str) -> String {
    format!("ism-rollover:{index}")
}

/// Parses an `IsmPolicy` from raw JSON with optional fallback policy id.
///
/// # Errors
///
/// Returns a parse/validation error string.
pub fn parse_policy_json(
    body: &[u8],
    fallback_id: Option<&str>,
    now_ms: u64,
) -> Result<IsmPolicy, String> {
    let text = std::str::from_utf8(body).map_err(|_| "body must be valid UTF-8".to_owned())?;
    let value = parse_json(text)?;
    IsmPolicy::from_json_with_id(&value, fallback_id, now_ms)
}

/// Helper for tests: parses body JSON or returns an error for empty/invalid payloads.
///
/// # Errors
///
/// Returns a JSON parse error string.
pub fn parse_json_body(body: &[u8]) -> Result<JsonValue, String> {
    if body.is_empty() {
        return Ok(JsonValue::object());
    }
    let text = std::str::from_utf8(body).map_err(|_| "body must be valid UTF-8".to_owned())?;
    parse_json(text)
}

/// Returns a sorted set of referenced policy ids for diagnostics.
#[must_use]
pub fn policy_ids(policies: &[IsmPolicy]) -> BTreeSet<String> {
    policies.iter().map(|p| p.policy_id.clone()).collect()
}
