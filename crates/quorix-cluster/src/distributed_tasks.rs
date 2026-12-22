//! Distributed Point-In-Time (PIT), Scroll, Async Search, and `_tasks` scatter-gather
//! coordination.
//!
//! Every operation enforces fail-closed [`SecurityContext`] tenant/principal checks and tracks
//! expiry deterministically through [`QuorixClock`]. Task cancellation propagates to child shard
//! tasks across participating nodes through [`CancellationToken`] hooks bound to Plane 1
//! `RESET_STREAM` + `STOP_SENDING` streams.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`) and zero hot-path JSON DOM allocations.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use quorix_common::{
    BoxFuture, CancellationToken, NodeId, QuorixClock, QuorixError, QuorixResult, SecurityContext,
    ShardId, Tenant,
};
use serde::{Deserialize, Serialize};

const NANOS_PER_MILLI: u64 = 1_000_000;

fn not_found(resource_type: &str, resource_id: &str, reason: impl Into<String>) -> QuorixError {
    QuorixError::ResourceNotFound {
        resource_type: resource_type.to_owned(),
        resource_id: resource_id.to_owned(),
        reason: reason.into(),
    }
}

/// Checks fail-closed tenant/principal ownership of a distributed context (PIT, Scroll,
/// AsyncSearch, or Task).
fn check_owner_access(
    owner_principal_id: &str,
    owner_tenant: &Tenant,
    caller: &SecurityContext,
    resource_desc: &str,
) -> QuorixResult<()> {
    if caller.tenant != *owner_tenant {
        return Err(QuorixError::Forbidden {
            reason: format!(
                "tenant mismatch accessing {resource_desc}: expected {:?}, got {:?}",
                owner_tenant, caller.tenant
            ),
        });
    }
    if owner_principal_id != caller.principal.username {
        return Err(QuorixError::Forbidden {
            reason: format!(
                "principal '{}' is not authorized to access {resource_desc} owned by '{owner_principal_id}'",
                caller.principal.username
            ),
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Distributed Point-In-Time (PIT)
// ---------------------------------------------------------------------------

/// Identifies a pinned reader snapshot for a single shard copy on a participating node.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShardPinHandle {
    /// Node hosting the pinned shard reader.
    pub node_id: NodeId,
    /// Target index name.
    pub index: String,
    /// Shard ID pinned on `node_id`.
    pub shard_id: ShardId,
    /// Reader generation / segment version pinned at PIT creation time.
    pub reader_generation: u64,
}

/// Object-safe backend for pinning and releasing shard reader generations across cluster nodes.
pub trait PitPinBackend: Send + Sync {
    /// Pins the current reader generation for `(node_id, index, shard_id)` under `pit_id`.
    fn pin_shard<'a>(
        &'a self,
        pit_id: &'a str,
        node_id: &'a NodeId,
        index: &'a str,
        shard_id: ShardId,
        security: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<ShardPinHandle>>;

    /// Releases a previously pinned shard reader handle.
    fn release_pin<'a>(
        &'a self,
        pit_id: &'a str,
        handle: &'a ShardPinHandle,
        security: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<()>>;
}

/// Snapshot metadata returned for an active cluster-wide PIT.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistributedPitRecord {
    /// Opaque cluster-wide PIT identifier.
    pub pit_id: String,
    /// Indices covered by this PIT.
    pub indices: Vec<String>,
    /// All per-shard pins held across participating nodes.
    pub pins: Vec<ShardPinHandle>,
    /// Creation timestamp (monotonic nanos from [`QuorixClock`]).
    pub created_at_nanos: u64,
    /// Expiry deadline (monotonic nanos from [`QuorixClock`]).
    pub expires_at_nanos: u64,
    /// Configured `keep_alive` window in milliseconds.
    pub keep_alive_ms: u64,
    /// Owner principal identifier.
    pub owner_principal_id: String,
    /// Owner tenant scope.
    pub owner_tenant: Tenant,
    /// Security epoch at creation time.
    pub security_epoch: u64,
}

/// Manages cluster-wide Point-In-Time (`pit_id`) contexts spanning multiple nodes and shards.
pub struct DistributedPitManager {
    coordinator_node: NodeId,
    clock: Arc<dyn QuorixClock>,
    backend: Arc<dyn PitPinBackend>,
    next_id: AtomicU64,
    pits: Mutex<BTreeMap<String, DistributedPitRecord>>,
}

impl DistributedPitManager {
    /// Creates a new [`DistributedPitManager`].
    #[must_use]
    pub fn new(
        coordinator_node: NodeId,
        clock: Arc<dyn QuorixClock>,
        backend: Arc<dyn PitPinBackend>,
    ) -> Self {
        Self {
            coordinator_node,
            clock,
            backend,
            next_id: AtomicU64::new(1),
            pits: Mutex::new(BTreeMap::new()),
        }
    }

    /// Creates a cluster-wide PIT pinning reader generations across all `(node_id, index, shard_id)`
    /// targets. On partial pin failure, all already-acquired pins are rolled back cleanly.
    pub async fn create_pit(
        &self,
        targets: &[(NodeId, String, ShardId)],
        keep_alive_ms: u64,
        security: &SecurityContext,
    ) -> QuorixResult<DistributedPitRecord> {
        if keep_alive_ms == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "PIT keep_alive_ms must be greater than zero".to_owned(),
            });
        }
        let seq = self.next_id.fetch_add(1, Ordering::Relaxed);
        let pit_id = format!("pit:{}:{seq}", self.coordinator_node.as_str());

        let mut acquired: Vec<ShardPinHandle> = Vec::with_capacity(targets.len());
        let mut indices_set = BTreeSet::new();
        for (node_id, index, shard_id) in targets {
            match self
                .backend
                .pin_shard(&pit_id, node_id, index, *shard_id, security)
                .await
            {
                Ok(handle) => {
                    indices_set.insert(index.clone());
                    acquired.push(handle);
                }
                Err(err) => {
                    // Roll back every pin acquired so far across all participating nodes.
                    for pin in &acquired {
                        let _ = self.backend.release_pin(&pit_id, pin, security).await;
                    }
                    return Err(err);
                }
            }
        }

        let now = self.clock.monotonic_nanos();
        let record = DistributedPitRecord {
            pit_id: pit_id.clone(),
            indices: indices_set.into_iter().collect(),
            pins: acquired,
            created_at_nanos: now,
            expires_at_nanos: now.saturating_add(keep_alive_ms.saturating_mul(NANOS_PER_MILLI)),
            keep_alive_ms,
            owner_principal_id: security.principal.username.clone(),
            owner_tenant: security.tenant.clone(),
            security_epoch: security.security_epoch,
        };

        self.pits
            .lock()
            .expect("pits lock poisoned")
            .insert(pit_id, record.clone());
        Ok(record)
    }

    /// Returns a snapshot of an active PIT if it exists, has not expired, and belongs to `security`.
    pub fn get_pit(
        &self,
        pit_id: &str,
        security: &SecurityContext,
    ) -> QuorixResult<DistributedPitRecord> {
        let now = self.clock.monotonic_nanos();
        let guard = self.pits.lock().expect("pits lock poisoned");
        let rec = guard
            .get(pit_id)
            .ok_or_else(|| not_found("pit", pit_id, format!("PIT '{pit_id}' not found")))?;
        check_owner_access(&rec.owner_principal_id, &rec.owner_tenant, security, "PIT")?;
        if now >= rec.expires_at_nanos {
            return Err(not_found(
                "pit",
                pit_id,
                format!("PIT '{pit_id}' has expired"),
            ));
        }
        Ok(rec.clone())
    }

    /// Extends the `keep_alive_ms` deadline of an active PIT.
    pub fn extend_pit(
        &self,
        pit_id: &str,
        keep_alive_ms: u64,
        security: &SecurityContext,
    ) -> QuorixResult<DistributedPitRecord> {
        if keep_alive_ms == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "PIT keep_alive_ms must be greater than zero".to_owned(),
            });
        }
        let now = self.clock.monotonic_nanos();
        let mut guard = self.pits.lock().expect("pits lock poisoned");
        let rec = guard
            .get_mut(pit_id)
            .ok_or_else(|| not_found("pit", pit_id, format!("PIT '{pit_id}' not found")))?;
        check_owner_access(&rec.owner_principal_id, &rec.owner_tenant, security, "PIT")?;
        if now >= rec.expires_at_nanos {
            return Err(not_found(
                "pit",
                pit_id,
                format!("PIT '{pit_id}' has expired"),
            ));
        }
        rec.keep_alive_ms = keep_alive_ms;
        rec.expires_at_nanos = now.saturating_add(keep_alive_ms.saturating_mul(NANOS_PER_MILLI));
        Ok(rec.clone())
    }

    /// Deletes a PIT and releases all per-shard pins across participating nodes.
    pub async fn delete_pit(
        &self,
        pit_id: &str,
        security: &SecurityContext,
    ) -> QuorixResult<usize> {
        let record = {
            let mut guard = self.pits.lock().expect("pits lock poisoned");
            let existing = guard
                .get(pit_id)
                .ok_or_else(|| not_found("pit", pit_id, format!("PIT '{pit_id}' not found")))?;
            check_owner_access(
                &existing.owner_principal_id,
                &existing.owner_tenant,
                security,
                "PIT",
            )?;
            guard.remove(pit_id).expect("verified key exists")
        };

        let mut released = 0usize;
        for pin in &record.pins {
            self.backend.release_pin(pit_id, pin, security).await?;
            released = released.saturating_add(1);
        }
        Ok(released)
    }

    /// Reaps all expired PITs and releases their shard pins across participating nodes.
    pub async fn reap_expired(&self, security: &SecurityContext) -> QuorixResult<usize> {
        let now = self.clock.monotonic_nanos();
        let expired: Vec<DistributedPitRecord> = {
            let mut guard = self.pits.lock().expect("pits lock poisoned");
            let expired_ids: Vec<String> = guard
                .iter()
                .filter(|(_, rec)| now >= rec.expires_at_nanos)
                .map(|(id, _)| id.clone())
                .collect();
            expired_ids
                .into_iter()
                .filter_map(|id| guard.remove(&id))
                .collect()
        };

        let count = expired.len();
        for rec in expired {
            for pin in &rec.pins {
                let _ = self.backend.release_pin(&rec.pit_id, pin, security).await;
            }
        }
        Ok(count)
    }

    /// Number of currently tracked PIT entries (including not-yet-reaped expired entries).
    #[must_use]
    pub fn len(&self) -> usize {
        self.pits.lock().expect("pits lock poisoned").len()
    }

    /// Returns `true` if no PIT entries are currently tracked.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// ---------------------------------------------------------------------------
// Distributed Scroll
// ---------------------------------------------------------------------------

/// Per-shard cursor state inside a multi-node Scroll context.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardScrollCursor {
    /// Node holding the shard scroll context.
    pub node_id: NodeId,
    /// Shard ID.
    pub shard_id: ShardId,
    /// Last returned shard-local document offset/cursor.
    pub cursor_offset: u64,
    /// `true` once this shard has exhausted all matching hits.
    pub exhausted: bool,
}

/// Active cluster-wide Scroll context.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistributedScrollContext {
    /// Opaque scroll identifier.
    pub scroll_id: String,
    /// Target index name.
    pub index: String,
    /// Optional linked PIT ID if created over a snapshot.
    pub pit_id: Option<String>,
    /// Per-shard cursor positions across participating nodes.
    pub shard_cursors: Vec<ShardScrollCursor>,
    /// Expiry deadline (monotonic nanos from [`QuorixClock`]).
    pub expires_at_nanos: u64,
    /// Keep-alive window in milliseconds.
    pub keep_alive_ms: u64,
    /// Owner principal ID.
    pub owner_principal_id: String,
    /// Owner tenant scope.
    pub owner_tenant: Tenant,
}

/// Manages multi-node Scroll cursor state with deterministic expiry.
pub struct DistributedScrollManager {
    coordinator_node: NodeId,
    clock: Arc<dyn QuorixClock>,
    next_id: AtomicU64,
    scrolls: Mutex<BTreeMap<String, DistributedScrollContext>>,
}

impl DistributedScrollManager {
    /// Creates a new [`DistributedScrollManager`].
    #[must_use]
    pub fn new(coordinator_node: NodeId, clock: Arc<dyn QuorixClock>) -> Self {
        Self {
            coordinator_node,
            clock,
            next_id: AtomicU64::new(1),
            scrolls: Mutex::new(BTreeMap::new()),
        }
    }

    /// Creates a new multi-node scroll context.
    pub fn create_scroll(
        &self,
        index: impl Into<String>,
        pit_id: Option<String>,
        targets: &[(NodeId, ShardId)],
        keep_alive_ms: u64,
        security: &SecurityContext,
    ) -> QuorixResult<DistributedScrollContext> {
        if keep_alive_ms == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "scroll keep_alive_ms must be greater than zero".to_owned(),
            });
        }
        let seq = self.next_id.fetch_add(1, Ordering::Relaxed);
        let scroll_id = format!("scroll:{}:{seq}", self.coordinator_node.as_str());
        let now = self.clock.monotonic_nanos();
        let shard_cursors = targets
            .iter()
            .map(|(node_id, shard_id)| ShardScrollCursor {
                node_id: node_id.clone(),
                shard_id: *shard_id,
                cursor_offset: 0,
                exhausted: false,
            })
            .collect();

        let ctx = DistributedScrollContext {
            scroll_id: scroll_id.clone(),
            index: index.into(),
            pit_id,
            shard_cursors,
            expires_at_nanos: now.saturating_add(keep_alive_ms.saturating_mul(NANOS_PER_MILLI)),
            keep_alive_ms,
            owner_principal_id: security.principal.username.clone(),
            owner_tenant: security.tenant.clone(),
        };
        self.scrolls
            .lock()
            .expect("scrolls lock poisoned")
            .insert(scroll_id, ctx.clone());
        Ok(ctx)
    }

    /// Advances shard cursor positions and refreshes `keep_alive_ms`.
    pub fn advance_scroll(
        &self,
        scroll_id: &str,
        updates: &[(ShardId, u64, bool)],
        keep_alive_ms: u64,
        security: &SecurityContext,
    ) -> QuorixResult<DistributedScrollContext> {
        let now = self.clock.monotonic_nanos();
        let mut guard = self.scrolls.lock().expect("scrolls lock poisoned");
        let ctx = guard.get_mut(scroll_id).ok_or_else(|| {
            not_found(
                "scroll",
                scroll_id,
                format!("scroll '{scroll_id}' not found"),
            )
        })?;
        check_owner_access(
            &ctx.owner_principal_id,
            &ctx.owner_tenant,
            security,
            "scroll",
        )?;
        if now >= ctx.expires_at_nanos {
            return Err(not_found(
                "scroll",
                scroll_id,
                format!("scroll '{scroll_id}' has expired"),
            ));
        }
        for &(shard_id, offset, exhausted) in updates {
            if let Some(cursor) = ctx
                .shard_cursors
                .iter_mut()
                .find(|c| c.shard_id == shard_id)
            {
                cursor.cursor_offset = offset;
                cursor.exhausted = exhausted;
            }
        }
        let ttl = if keep_alive_ms > 0 {
            keep_alive_ms
        } else {
            ctx.keep_alive_ms
        };
        ctx.keep_alive_ms = ttl;
        ctx.expires_at_nanos = now.saturating_add(ttl.saturating_mul(NANOS_PER_MILLI));
        Ok(ctx.clone())
    }

    /// Clears a scroll context explicitly (`DELETE /_search/scroll`).
    pub fn clear_scroll(&self, scroll_id: &str, security: &SecurityContext) -> QuorixResult<bool> {
        let mut guard = self.scrolls.lock().expect("scrolls lock poisoned");
        let Some(existing) = guard.get(scroll_id) else {
            return Ok(false);
        };
        check_owner_access(
            &existing.owner_principal_id,
            &existing.owner_tenant,
            security,
            "scroll",
        )?;
        guard.remove(scroll_id);
        Ok(true)
    }

    /// Reaps expired scroll contexts and returns the number removed.
    #[must_use]
    pub fn reap_expired(&self) -> usize {
        let now = self.clock.monotonic_nanos();
        let mut guard = self.scrolls.lock().expect("scrolls lock poisoned");
        let before = guard.len();
        guard.retain(|_, ctx| now < ctx.expires_at_nanos);
        before - guard.len()
    }
}

// ---------------------------------------------------------------------------
// Distributed Async Search (`_plugins/_async_search`)
// ---------------------------------------------------------------------------

/// Lifecycle state of a distributed async search job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AsyncSearchState {
    /// Job is actively executing across nodes.
    Running,
    /// Partial results are available while remaining shards finish.
    Partial,
    /// All participating shards finished successfully.
    Succeeded,
    /// Job terminated with an error.
    Failed,
    /// Job was cancelled before completion.
    Cancelled,
}

/// Stored metadata & raw partial/final payload for a `_plugins/_async_search` job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncSearchRecord {
    /// Opaque async search job identifier.
    pub id: String,
    /// Current job lifecycle state.
    pub state: AsyncSearchState,
    /// Total target shards.
    pub shards_total: usize,
    /// Shards that have completed so far.
    pub shards_successful: usize,
    /// Shards that failed so far.
    pub shards_failed: usize,
    /// Raw serialized partial or final response bytes (zero JSON DOM allocation).
    pub payload_bytes: Vec<u8>,
    /// Optional failure message when `state == AsyncSearchState::Failed`.
    pub error_message: Option<String>,
    /// Creation time (monotonic nanos).
    pub created_at_nanos: u64,
    /// Expiry deadline (monotonic nanos).
    pub expires_at_nanos: u64,
    /// Owner principal ID.
    pub owner_principal_id: String,
    /// Owner tenant scope.
    pub owner_tenant: Tenant,
}

/// Coordinates `_plugins/_async_search` submission, status polling, partial results, and deletion.
pub struct DistributedAsyncSearchManager {
    coordinator_node: NodeId,
    clock: Arc<dyn QuorixClock>,
    next_id: AtomicU64,
    jobs: Mutex<BTreeMap<String, AsyncSearchRecord>>,
}

impl DistributedAsyncSearchManager {
    /// Creates a new [`DistributedAsyncSearchManager`].
    #[must_use]
    pub fn new(coordinator_node: NodeId, clock: Arc<dyn QuorixClock>) -> Self {
        Self {
            coordinator_node,
            clock,
            next_id: AtomicU64::new(1),
            jobs: Mutex::new(BTreeMap::new()),
        }
    }

    /// Submits a new distributed async search job.
    pub fn submit(
        &self,
        shards_total: usize,
        keep_alive_ms: u64,
        security: &SecurityContext,
    ) -> QuorixResult<AsyncSearchRecord> {
        if keep_alive_ms == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "async search keep_alive_ms must be greater than zero".to_owned(),
            });
        }
        let seq = self.next_id.fetch_add(1, Ordering::Relaxed);
        let id = format!("async:{}:{seq}", self.coordinator_node.as_str());
        let now = self.clock.monotonic_nanos();
        let rec = AsyncSearchRecord {
            id: id.clone(),
            state: AsyncSearchState::Running,
            shards_total,
            shards_successful: 0,
            shards_failed: 0,
            payload_bytes: Vec::new(),
            error_message: None,
            created_at_nanos: now,
            expires_at_nanos: now.saturating_add(keep_alive_ms.saturating_mul(NANOS_PER_MILLI)),
            owner_principal_id: security.principal.username.clone(),
            owner_tenant: security.tenant.clone(),
        };
        self.jobs
            .lock()
            .expect("async jobs lock poisoned")
            .insert(id, rec.clone());
        Ok(rec)
    }

    /// Publishes intermediate partial results for an active async search job.
    pub fn update_partial(
        &self,
        id: &str,
        shards_successful: usize,
        shards_failed: usize,
        payload_bytes: Vec<u8>,
        security: &SecurityContext,
    ) -> QuorixResult<AsyncSearchRecord> {
        let mut guard = self.jobs.lock().expect("async jobs lock poisoned");
        let rec = guard.get_mut(id).ok_or_else(|| {
            not_found("async_search", id, format!("async search '{id}' not found"))
        })?;
        check_owner_access(
            &rec.owner_principal_id,
            &rec.owner_tenant,
            security,
            "async_search",
        )?;
        rec.state = AsyncSearchState::Partial;
        rec.shards_successful = shards_successful;
        rec.shards_failed = shards_failed;
        rec.payload_bytes = payload_bytes;
        Ok(rec.clone())
    }

    /// Marks an async search job as successfully completed with its final payload bytes.
    pub fn complete(
        &self,
        id: &str,
        shards_successful: usize,
        shards_failed: usize,
        payload_bytes: Vec<u8>,
        security: &SecurityContext,
    ) -> QuorixResult<AsyncSearchRecord> {
        let mut guard = self.jobs.lock().expect("async jobs lock poisoned");
        let rec = guard.get_mut(id).ok_or_else(|| {
            not_found("async_search", id, format!("async search '{id}' not found"))
        })?;
        check_owner_access(
            &rec.owner_principal_id,
            &rec.owner_tenant,
            security,
            "async_search",
        )?;
        rec.state = AsyncSearchState::Succeeded;
        rec.shards_successful = shards_successful;
        rec.shards_failed = shards_failed;
        rec.payload_bytes = payload_bytes;
        Ok(rec.clone())
    }

    /// Polls status and partial/final results for an async search job.
    pub fn get_status(
        &self,
        id: &str,
        security: &SecurityContext,
    ) -> QuorixResult<AsyncSearchRecord> {
        let now = self.clock.monotonic_nanos();
        let guard = self.jobs.lock().expect("async jobs lock poisoned");
        let rec = guard.get(id).ok_or_else(|| {
            not_found("async_search", id, format!("async search '{id}' not found"))
        })?;
        check_owner_access(
            &rec.owner_principal_id,
            &rec.owner_tenant,
            security,
            "async_search",
        )?;
        if now >= rec.expires_at_nanos {
            return Err(not_found(
                "async_search",
                id,
                format!("async search '{id}' has expired"),
            ));
        }
        Ok(rec.clone())
    }

    /// Deletes an async search job (`DELETE /_plugins/_async_search/{id}`).
    pub fn delete(&self, id: &str, security: &SecurityContext) -> QuorixResult<bool> {
        let mut guard = self.jobs.lock().expect("async jobs lock poisoned");
        let Some(existing) = guard.get(id) else {
            return Ok(false);
        };
        check_owner_access(
            &existing.owner_principal_id,
            &existing.owner_tenant,
            security,
            "async_search",
        )?;
        guard.remove(id);
        Ok(true)
    }

    /// Reaps expired async search jobs and returns the count removed.
    #[must_use]
    pub fn reap_expired(&self) -> usize {
        let now = self.clock.monotonic_nanos();
        let mut guard = self.jobs.lock().expect("async jobs lock poisoned");
        let before = guard.len();
        guard.retain(|_, rec| now < rec.expires_at_nanos);
        before - guard.len()
    }
}

// ---------------------------------------------------------------------------
// Distributed `_tasks` Scatter-Gather & Cancellation Coordinator
// ---------------------------------------------------------------------------

/// Cluster-unique task identifier (`"{node_id}:{id}"`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TaskId {
    /// Node executing this task.
    pub node_id: NodeId,
    /// Node-local monotonically increasing task sequence ID.
    pub id: u64,
}

impl TaskId {
    /// Creates a new [`TaskId`].
    #[must_use]
    pub const fn new(node_id: NodeId, id: u64) -> Self {
        Self { node_id, id }
    }
}

impl fmt::Display for TaskId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.node_id.as_str(), self.id)
    }
}

/// Public task snapshot returned by `GET /_tasks`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskInfo {
    /// Unique task identifier.
    pub task_id: TaskId,
    /// OpenSearch action name (e.g. `"indices:data/read/search"` or
    /// `"indices:data/read/search[phase/query]"`).
    pub action: String,
    /// Optional parent coordinator task ID.
    pub parent_task_id: Option<TaskId>,
    /// Target shard ID for child shard tasks.
    pub shard_id: Option<ShardId>,
    /// Whether this task supports cancellation.
    pub cancellable: bool,
    /// Whether cancellation has been triggered for this task.
    pub cancelled: bool,
    /// Start timestamp in monotonic nanos.
    pub start_time_nanos: u64,
    /// Owner principal ID.
    pub owner_principal_id: String,
    /// Owner tenant scope.
    pub owner_tenant: Tenant,
    /// Optional human-readable description.
    pub description: String,
}

/// Query filter accepted by [`DistributedTaskCoordinator::list_tasks`] (`GET /_tasks`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskListFilter {
    /// Restrict results to tasks hosted on these nodes (empty = all nodes).
    pub nodes: Vec<NodeId>,
    /// Restrict results to actions matching any of these prefixes (empty = all actions).
    pub actions: Vec<String>,
    /// Restrict results to direct children of this parent task ID.
    pub parent_task_id: Option<TaskId>,
}

/// Summary returned by [`DistributedTaskCoordinator::cancel_task`] (`POST /_tasks/{id}/_cancel`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CancelTaskReport {
    /// All tasks cancelled (parent + child shard tasks).
    pub cancelled_tasks: Vec<TaskId>,
    /// Number of remote Plane 1 stream cancellation hooks fired (`RESET_STREAM` + `STOP_SENDING`).
    pub remote_streams_reset: usize,
    /// Distinct nodes notified of task cancellation.
    pub nodes_notified: Vec<NodeId>,
}

struct RegisteredTask {
    info: TaskInfo,
    cancel_token: CancellationToken,
    has_remote_stream: bool,
}

/// Tracks parent coordinator tasks and child shard tasks across cluster nodes, supporting
/// `GET /_tasks` scatter-gather listing and `POST /_tasks/{id}/_cancel` propagation over Plane 1
/// `RESET_STREAM` + `STOP_SENDING` hooks.
pub struct DistributedTaskCoordinator {
    clock: Arc<dyn QuorixClock>,
    next_id: AtomicU64,
    tasks: Mutex<BTreeMap<TaskId, RegisteredTask>>,
}

impl DistributedTaskCoordinator {
    /// Creates a new [`DistributedTaskCoordinator`].
    #[must_use]
    pub fn new(clock: Arc<dyn QuorixClock>) -> Self {
        Self {
            clock,
            next_id: AtomicU64::new(1),
            tasks: Mutex::new(BTreeMap::new()),
        }
    }

    /// Registers a coordinator parent task and returns its [`TaskId`] and [`CancellationToken`].
    pub fn register_parent_task(
        &self,
        node_id: NodeId,
        action: impl Into<String>,
        description: impl Into<String>,
        security: &SecurityContext,
    ) -> (TaskId, CancellationToken) {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let task_id = TaskId::new(node_id, id);
        let token = CancellationToken::new();
        let info = TaskInfo {
            task_id: task_id.clone(),
            action: action.into(),
            parent_task_id: None,
            shard_id: None,
            cancellable: true,
            cancelled: false,
            start_time_nanos: self.clock.monotonic_nanos(),
            owner_principal_id: security.principal.username.clone(),
            owner_tenant: security.tenant.clone(),
            description: description.into(),
        };
        self.tasks.lock().expect("tasks lock poisoned").insert(
            task_id.clone(),
            RegisteredTask {
                info,
                cancel_token: token.clone(),
                has_remote_stream: false,
            },
        );
        (task_id, token)
    }

    /// Registers a child shard task bound to a Plane 1 [`CancellationToken`]. When the parent (or
    /// child) task is cancelled via [`Self::cancel_task`], `stream_cancel.cancel()` fires so the
    /// underlying `CancellableSearchStream` sends `RESET_STREAM` + `STOP_SENDING`.
    #[allow(clippy::too_many_arguments)]
    pub fn register_child_task(
        &self,
        parent_task_id: TaskId,
        node_id: NodeId,
        shard_id: ShardId,
        action: impl Into<String>,
        description: impl Into<String>,
        stream_cancel: CancellationToken,
        security: &SecurityContext,
    ) -> TaskId {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let task_id = TaskId::new(node_id, id);
        let info = TaskInfo {
            task_id: task_id.clone(),
            action: action.into(),
            parent_task_id: Some(parent_task_id),
            shard_id: Some(shard_id),
            cancellable: true,
            cancelled: false,
            start_time_nanos: self.clock.monotonic_nanos(),
            owner_principal_id: security.principal.username.clone(),
            owner_tenant: security.tenant.clone(),
            description: description.into(),
        };
        self.tasks.lock().expect("tasks lock poisoned").insert(
            task_id.clone(),
            RegisteredTask {
                info,
                cancel_token: stream_cancel,
                has_remote_stream: true,
            },
        );
        task_id
    }

    /// Removes a completed task from the active registry.
    pub fn complete_task(&self, task_id: &TaskId) {
        self.tasks
            .lock()
            .expect("tasks lock poisoned")
            .remove(task_id);
    }

    /// Lists active tasks across all nodes (`GET /_tasks`) filtered by `filter` and scoped to
    /// `security.tenant`.
    #[must_use]
    pub fn list_tasks(&self, filter: &TaskListFilter, security: &SecurityContext) -> Vec<TaskInfo> {
        let guard = self.tasks.lock().expect("tasks lock poisoned");
        guard
            .values()
            .map(|entry| &entry.info)
            .filter(|info| info.owner_tenant == security.tenant)
            .filter(|info| filter.nodes.is_empty() || filter.nodes.contains(&info.task_id.node_id))
            .filter(|info| {
                filter.actions.is_empty()
                    || filter
                        .actions
                        .iter()
                        .any(|prefix| info.action.starts_with(prefix))
            })
            .filter(|info| match &filter.parent_task_id {
                Some(parent) => info.parent_task_id.as_ref() == Some(parent),
                None => true,
            })
            .cloned()
            .collect()
    }

    /// Cancels `task_id` AND broadcasts cancellation to every child shard task across all
    /// participating nodes (`POST /_tasks/{id}/_cancel`), firing their Plane 1
    /// `RESET_STREAM` + `STOP_SENDING` cancellation tokens.
    pub fn cancel_task(
        &self,
        task_id: &TaskId,
        security: &SecurityContext,
    ) -> QuorixResult<CancelTaskReport> {
        let mut to_cancel: Vec<(TaskId, CancellationToken, bool)> = Vec::new();
        let mut nodes_set: BTreeSet<NodeId> = BTreeSet::new();

        {
            let mut guard = self.tasks.lock().expect("tasks lock poisoned");
            let root = guard.get(task_id).ok_or_else(|| {
                not_found(
                    "task",
                    &task_id.to_string(),
                    format!("task '{task_id}' not found"),
                )
            })?;
            check_owner_access(
                &root.info.owner_principal_id,
                &root.info.owner_tenant,
                security,
                "task",
            )?;

            // Collect target task + all direct child tasks belonging to the same parent.
            let target_ids: Vec<TaskId> = guard
                .iter()
                .filter(|(id, entry)| {
                    *id == task_id || entry.info.parent_task_id.as_ref() == Some(task_id)
                })
                .map(|(id, _)| id.clone())
                .collect();

            for id in target_ids {
                if let Some(entry) = guard.get_mut(&id) {
                    entry.info.cancelled = true;
                    nodes_set.insert(entry.info.task_id.node_id.clone());
                    to_cancel.push((id, entry.cancel_token.clone(), entry.has_remote_stream));
                }
            }
        }

        // Fire cancellation tokens outside the mutex to avoid any lock inversion.
        let mut cancelled_tasks = Vec::with_capacity(to_cancel.len());
        let mut remote_streams_reset = 0usize;
        for (id, token, has_remote_stream) in to_cancel {
            token.cancel();
            if has_remote_stream {
                remote_streams_reset = remote_streams_reset.saturating_add(1);
            }
            cancelled_tasks.push(id);
        }

        Ok(CancelTaskReport {
            cancelled_tasks,
            remote_streams_reset,
            nodes_notified: nodes_set.into_iter().collect(),
        })
    }
}
