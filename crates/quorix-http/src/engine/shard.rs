use super::*;

pub(crate) struct PendingDoc {
    pub(crate) seq_no: i64,
    pub(crate) source: Bytes,
    pub(crate) routing: Option<String>,
}

#[derive(Clone)]
pub(crate) struct SegmentEntry {
    pub(crate) ulid: SegmentUlid,
    pub(crate) reader: Arc<QsegSegmentReader>,
    pub(crate) doc_count: u32,
    pub(crate) qseg_bytes_len: u64,
    pub(crate) file_xxh3_128: u128,
    /// Lower bound of the sequence numbers of the deletes that the live docs of this segment
    /// absorbed but no commit persisted (`i64::MAX` when there are none). Until a commit writes
    /// them to a `.del` file (or a merge drops the deleted documents) they live only in memory,
    /// so the WAL records of these deletes must not be retired before.
    pub(crate) del_floor: i64,
    /// Highest sequence number of the deletes and overwrites that the live docs absorbed since a
    /// commit last persisted them (`i64::MIN` when there are none). An overwrite of a published
    /// document may sit in a buffer that is not in a flushed segment yet; its WAL record is not
    /// durable then either, so the live docs are written to a `.del` file only once everything
    /// up to this sequence number is in a flushed segment (see
    /// [`ShardState::durable_seq_floor`]).
    pub(crate) del_max_seq: i64,
    /// `del_gen` of the live docs that the last successful commit persisted in a `.del` file
    /// (`0` when none did). The live docs are dirty while their generation differs.
    pub(crate) persisted_del_gen: u64,
    /// Last persisted `LiveDocs` snapshot kept only while `live_docs_dirty()` is true and a
    /// prior durable snapshot exists, so a merge that cannot yet persist newer dirty deletes
    /// still carries and persists the already-durable deletes before retiring the source.
    pub(crate) persisted_live_docs: Option<Arc<LiveDocs>>,
}

impl SegmentEntry {
    /// `true` when the live docs changed since a commit last persisted them.
    pub(super) fn live_docs_dirty(&self) -> bool {
        self.reader.del_gen() != self.persisted_del_gen
    }

    /// `true` when the live docs changed and every delete they absorbed is backed by operations
    /// up to `durable_seq_floor` that are in flushed segments, so a commit may write them.
    pub(super) fn live_docs_persistable(&self, durable_seq_floor: i64) -> bool {
        self.live_docs_dirty() && self.del_max_seq <= durable_seq_floor
    }

    /// The live docs already made durable by a commit (or carried from a retired source's
    /// durable snapshot), if any.
    pub(super) fn durable_live_docs(&self) -> Option<&LiveDocs> {
        if !self.live_docs_dirty() {
            self.reader.live_docs().map(Arc::as_ref)
        } else {
            self.persisted_live_docs.as_deref()
        }
    }

    /// `true` when `persisted_live_docs` holds a durable carried prefix that has not yet been
    /// committed on this segment (for example after a merge commit failed with `BeforeCommit`).
    pub(super) fn has_uncommitted_durable_live_docs(&self) -> bool {
        self.persisted_live_docs
            .as_deref()
            .is_some_and(|d| d.del_gen() > self.persisted_del_gen)
    }
}

/// Point-in-time write/merge activity of a node, used to detect when it went idle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteActivity {
    /// Monotonic counter over indexed and deleted documents, refreshes and finished merges.
    pub ops: u64,
    /// `true` while a `_bulk` request or a merge is running.
    pub busy: bool,
}

pub(crate) struct ShardState {
    pub(crate) metadata: Arc<IndexMetadata>,
    pub(crate) scratch: MappingScratch,
    pub(crate) arena: DocArenaPool,
    pub(crate) sink: Arc<SearchSegmentSink>,
    pub(crate) segments: Vec<SegmentEntry>,
    pub(crate) registered_flushes: HashSet<SegmentUlid>,
    pub(crate) pending: HashMap<String, PendingDoc>,
    pub(crate) last_refresh_at: Instant,
    /// Highest sequence number `n` for which a refresh saw every operation up to `n` in a
    /// flushed segment of [`Self::segments`] (`-1` before the first refresh). Live docs whose
    /// deletes are all at or below it can be persisted without losing an overwriting document
    /// that is still buffered.
    pub(crate) durable_seq_floor: i64,
    /// Set while the in-memory segment set may be ahead of the durable manifest (a merge
    /// swapped its segments but its commit did not complete); the next refresh writes a commit.
    pub(crate) commit_pending: bool,
    /// Coverage sequence number written by the last successful manifest commit on this shard.
    pub(crate) last_committed_seq_no: Option<u64>,
    /// Superseded segment ULIDs whose physical removal was deferred because the manifest commit
    /// that replaced them returned [`CommitOutcome::VisibleNotDurable`]. Drained only after a
    /// subsequent durable commit succeeds.
    pub(crate) deferred_retire: Vec<SegmentUlid>,
    /// When a commit last persisted live docs (or the shard was created).
    pub(crate) last_live_docs_commit: Instant,
    /// Sorted ULID sets of unregistered merges refused by `FlushedReadersBudget` since the last
    /// budget release or ceiling change, preventing repeated retries of doomed candidates.
    pub(crate) refused_unregistered_merges: HashSet<Vec<SegmentUlid>>,
    pub(crate) refused_budget_gen: u64,
    /// Unregistered merges discarded after compaction because the final output exceeded budget.
    #[cfg(test)]
    pub(crate) discarded_unregistered_merges: u64,
}

impl ShardState {
    /// Bytes of every written segment: the registered ones and those that no refresh has
    /// registered yet. Computed when asked, so that a refresh or write that fails after it wrote
    /// a segment cannot leave an old size behind.
    pub(crate) fn store_size_bytes(&self) -> u64 {
        self.segments
            .iter()
            .map(|s| s.qseg_bytes_len)
            .sum::<u64>()
            .saturating_add(self.sink.unregistered_bytes())
    }
}

/// The shard state during a refresh.
pub(super) enum RefreshState<'s, 'a> {
    /// The caller needs the state to stay as it is until the refresh has ended.
    Held(&'a mut ShardState),
    /// The state is given up while the commit is written and synced, so that writes and gets go
    /// on. The segment set and the live docs cannot change meanwhile: only a refresh and the
    /// publication of a merge change them, and both hold `refresh_lock`.
    Releasable(&'s IndexShard, Option<MutexGuard<'s, ShardState>>),
}

impl RefreshState<'_, '_> {
    pub(super) fn get(&mut self) -> &mut ShardState {
        match self {
            Self::Held(state) => state,
            Self::Releasable(shard, guard) => {
                guard.get_or_insert_with(|| SingleNodeEngine::lock(shard))
            }
        }
    }

    /// Runs `write`, which only writes files, beside the other users of the state.
    pub(super) fn beside<R>(&mut self, write: impl FnOnce() -> R) -> R {
        if let Self::Releasable(_, guard) = self {
            *guard = None;
        }
        write()
    }
}

/// Proof that the caller currently holds `shard.refresh_lock` (must be acquired before
/// `shard.state`, never after). Required by every refresh path that executes `DwptPool::cut`.
pub(crate) struct RefreshGuard<'a>(#[allow(dead_code)] std::sync::MutexGuard<'a, ()>);

impl IndexShard {
    pub(crate) fn lock_refresh(&self) -> RefreshGuard<'_> {
        #[cfg(test)]
        if matches!(
            self.refresh_lock.try_lock(),
            Err(std::sync::TryLockError::WouldBlock)
        ) {
            self.refresh_waiters.fetch_add(1, Ordering::AcqRel);
        }
        RefreshGuard(self.refresh_lock.lock().unwrap_or_else(|p| p.into_inner()))
    }

    pub(crate) fn try_lock_refresh(&self) -> Option<RefreshGuard<'_>> {
        match self.refresh_lock.try_lock() {
            Ok(guard) => Some(RefreshGuard(guard)),
            Err(std::sync::TryLockError::Poisoned(poisoned)) => {
                Some(RefreshGuard(poisoned.into_inner()))
            }
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }
}

pub(crate) fn detached_shard_error(name: &str) -> QuorixError {
    QuorixError::Replication {
        fault: quorix_common::ReplicationFault::NotPrimary,
        reason: format!(
            "this node is no longer holding [{name}] as opened (layout changed); retry"
        ),
    }
}

/// Retires a shard instance: detaches it, waits for any in-flight refresh or merge commit
/// (`refresh_lock`), waits for any in-flight `state` holder, releases both, and drains all
/// in-flight WAL appends (`wal_gate`).
///
/// `state` and `refresh_lock` are dropped before taking `wal_gate.write()` because
/// `apply_replicated_now_of` holds `wal_gate.read()` while locking `state`.
pub(crate) fn retire_shard(shard: &Arc<IndexShard>) {
    shard.detach();
    let refresh_guard = shard.lock_refresh();
    let state_guard = SingleNodeEngine::lock(shard);
    drop(state_guard);
    drop(refresh_guard);
    let wal_guard = shard.wal_gate.write().unwrap_or_else(|e| e.into_inner());
    drop(wal_guard);
}

pub(crate) struct IndexShard {
    pub(crate) name: String,
    pub(crate) uuid: IndexUuid,
    pub(crate) key: ShardKey,
    #[cfg_attr(
        not(any(feature = "all-plugins", feature = "plugin-ism")),
        allow(dead_code)
    )]
    pub(crate) created_at_ms: u64,
    pub(crate) unscoped_mapping: quorix_index::arc_swap::ArcSwap<IndexMapping>,
    pub(crate) metadata_snapshot: quorix_index::arc_swap::ArcSwap<IndexMetadata>,
    /// Thread-safe shard DWPT pool with per-slot locks; accessed outside `state` for concurrent
    /// multi-core `_bulk` indexing.
    pub(crate) pool: Arc<DwptPool>,
    /// Concurrency-safe `FieldIdRegistry` shared across parallel indexers.
    pub(crate) registry: RwLock<FieldIdRegistry>,
    /// Serializes refreshes on this shard so `pool.refresh_with_cut()` can run without holding
    /// `state`. A merge holds it while it publishes, so that commits are written one after the
    /// other although `state` is free meanwhile. The order of the locks of a shard: the merge
    /// exclusion (`compaction_in_progress`), then `refresh_lock`, then `state`, then the stripes
    /// of the version map and the shard table of the storage backend. Nobody who holds one waits
    /// for an earlier one.
    pub(crate) refresh_lock: Mutex<()>,
    /// How often somebody had to wait for `refresh_lock`.
    #[cfg(test)]
    pub(crate) refresh_waiters: std::sync::atomic::AtomicUsize,
    /// How often somebody had to wait for `state`.
    #[cfg(test)]
    pub(crate) state_waiters: std::sync::atomic::AtomicUsize,
    /// Runs once, when a replay has queued its deletes and not applied them.
    #[cfg(test)]
    pub(crate) replay_pause: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    pub(crate) state: Mutex<ShardState>,
    pub(crate) readers: Arc<PublishedReaders>,
    pub(crate) has_unrefreshed_writes: std::sync::atomic::AtomicBool,
    /// Time of the last search on this shard, in milliseconds on the [`monotonic_ms`] clock.
    pub(crate) last_search_ms: AtomicU64,
    /// `index.search.idle.after` in milliseconds; `u64::MAX` when `index.refresh_interval` is set
    /// explicitly, because such a shard never becomes search idle.
    pub(crate) search_idle_after_ms: AtomicU64,
    /// `index.gc_deletes` in milliseconds: how long a delete tombstone keeps the version of a
    /// deleted document.
    pub(crate) gc_deletes_ms: AtomicU64,
    /// Set when a refresh of buffered writes was skipped (or is being forced) because the shard is
    /// search idle; the next search refreshes before it reads. Cleared by every refresh.
    pub(crate) idle_refresh_pending: AtomicBool,
    /// Write count (`index_total + delete_total`) seen by the last skipped idle refresh.
    pub(crate) idle_writes_seen: AtomicU64,
    /// Time, on the [`monotonic_ms`] clock, since which that write count has not changed.
    pub(crate) idle_quiet_since_ms: AtomicU64,
    /// `delete_total` when the last refresh ran: deletes after it are not published yet.
    pub(crate) deletes_at_last_refresh: AtomicU64,
    pub(crate) compaction_in_progress: AtomicBool,
    /// Consecutive background compaction errors or panics on this shard; reset when a merge applies.
    pub(crate) compaction_failures: std::sync::atomic::AtomicU32,
    /// Earliest [`monotonic_ms`] time when another background compaction may spawn after a failure.
    pub(crate) compaction_retry_after_ms: AtomicU64,
    /// Cancel flag of the background merge that runs now, if any.
    pub(crate) running_merge_cancel: Mutex<Option<Arc<AtomicBool>>>,
    /// Force merges waiting for the merge slot: no background merge starts while it is non-zero.
    pub(crate) force_merges_waiting: AtomicUsize,
    /// Set once the index is deleted or the node shuts down: no merge starts and a running one
    /// discards its output instead of publishing it.
    pub(crate) merges_stopped: Arc<AtomicBool>,
    /// Set once this shard instance is removed from the live table (for example during in-place
    /// conversion) so writers that waited on its tracker never write into a detached instance.
    pub(crate) detached: AtomicBool,
    pub(crate) translog_async: AtomicBool,
    /// Set once a bulk WAL append fails on the primary after writing into the DWPT; subsequent
    /// writes, refreshes, flushes, and commits are refused so the poisoned shard is replaced.
    pub(crate) wal_failed: AtomicBool,
    /// The latest error of the log or of opening it again, for the refusals of the shard.
    pub(super) wal_failure: Mutex<String>,
    /// Unique identifier for this shard instance so deferred WAL appends never land in a
    /// reopened replacement shard.
    pub(crate) instance_id: u64,
    /// Persistence handle epoch captured when this shard instance was opened (`0` when untracked).
    pub(crate) persistence_epoch: AtomicU64,
    /// Shared across in-flight WAL appends on this instance; taken exclusively during reopen
    /// after `detached` is set to drain all old-instance appends before reopening the WAL.
    /// When more than one shard's `wal_gate` is held at once, acquire them strictly in ascending
    /// `ShardKey` order.
    pub(crate) wal_gate: std::sync::RwLock<()>,
    /// Primary term, global checkpoint and the operations that are kept for the other copies.
    pub(crate) repl: ShardReplication,
    pub(crate) index_total: AtomicU64,
    pub(crate) delete_total: AtomicU64,
    pub(crate) search_total: AtomicU64,
    pub(crate) refresh_total: AtomicU64,
    pub(crate) flush_total: AtomicU64,
    /// Times, failures and gauges that the statistics endpoints report.
    pub(crate) stats: crate::stats_counters::ShardCounters,
}

impl IndexShard {
    /// Asks the background merge that runs now, if any, to stop and discard its output.
    pub(crate) fn cancel_running_merge(&self) {
        if let Some(flag) = self
            .running_merge_cancel
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
        {
            flag.store(true, Ordering::Release);
        }
    }

    /// Stops the merges of the shard for good: the running ones are cancelled and none starts.
    pub(crate) fn stop_merges(&self) {
        self.merges_stopped.store(true, Ordering::Release);
        self.cancel_running_merge();
    }

    /// Marks this shard instance detached from the live index table and stops its merges.
    pub(crate) fn detach(&self) {
        self.detached.store(true, Ordering::Release);
        self.stop_merges();
    }

    /// `true` once [`Self::detach`] removed this shard instance from the live index table.
    pub(crate) fn is_detached(&self) -> bool {
        self.detached.load(Ordering::Acquire)
    }

    /// Returns the persistence handle epoch captured when this shard instance was opened.
    /// Non-zero whenever node persistence is attached; `0` only in pure in-memory engines.
    pub(crate) fn persistence_epoch(&self) -> u64 {
        self.persistence_epoch.load(Ordering::Acquire)
    }

    /// Error returned when a writer or commit observes a detached shard instance.
    pub(crate) fn detached_error(&self) -> QuorixError {
        detached_shard_error(&self.name)
    }

    /// Marks this shard copy failed after a primary WAL append error and stops its merges.
    /// Returns `true` on the first transition.
    pub(crate) fn mark_wal_failed(&self, cause: &QuorixError) -> bool {
        self.note_wal_failure(cause);
        let first = !self.wal_failed.swap(true, Ordering::AcqRel);
        if first {
            self.stop_merges();
        }
        first
    }

    /// Keeps `cause` as the reason the shard gives from now on.
    pub(crate) fn note_wal_failure(&self, cause: &QuorixError) {
        *self.wal_failure.lock().unwrap_or_else(|p| p.into_inner()) = cause.to_string();
    }

    /// The refusal of a shard whose log failed: `503`, so that clients try again, with the cause.
    pub(crate) fn wal_failed_error(&self, consequence: &str) -> QuorixError {
        let cause = self
            .wal_failure
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        QuorixError::ServiceUnavailable {
            reason: format!(
                "shard [{}][{}] failed after a WAL append error{consequence}: {cause}",
                self.name, self.key.shard
            ),
        }
    }

    /// `true` once a primary WAL append failed on this shard copy.
    pub(crate) fn is_wal_failed(&self) -> bool {
        self.wal_failed.load(Ordering::Acquire)
    }
}

impl SingleNodeEngine {
    /// Number of physical shard engines (units) for `meta`.
    ///
    /// Reads `meta.unit_count()` from cluster state; tests may also opt a single-unit index into
    /// `number_of_shards` physical units via [`Self::enable_multi_shard_for_test`] until the
    /// setting opens.
    pub(crate) fn unit_count_for(&self, meta: &IndexMetadata) -> u32 {
        if meta.is_split() {
            return meta.unit_count();
        }
        if self
            .multi_shard_indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .contains(&meta.name)
        {
            meta.settings.number_of_shards.max(1)
        } else {
            1
        }
    }

    /// Runs `index` with `number_of_shards` physical shard engines (tests only).
    #[doc(hidden)]
    pub fn enable_multi_shard_for_test(&self, index: &str) {
        self.multi_shard_indices
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .insert(index.to_owned());
    }

    /// Sorted mapped field names per physical shard unit of `index` (tests only).
    #[doc(hidden)]
    pub fn unit_mapping_fields_for_test(&self, index: &str) -> QuorixResult<Vec<Vec<String>>> {
        let units = self.shard_units(index)?;
        Ok(units
            .iter()
            .map(|shard| {
                let state = Self::lock(shard);
                let mut names: Vec<String> =
                    state.metadata.mapping.fields.keys().cloned().collect();
                names.sort();
                names
            })
            .collect())
    }

    /// Maximum assigned sequence number per physical shard unit of `index` (tests only).
    #[doc(hidden)]
    pub fn unit_max_seq_nos_for_test(&self, index: &str) -> QuorixResult<Vec<i64>> {
        let units = self.shard_units(index)?;
        Ok(units
            .iter()
            .map(|shard| shard.pool.live_version_map().max_seq_no().as_i64())
            .collect())
    }

    /// Physical shard unit holding document `(id, routing)` for an index with `units` units.
    pub(crate) fn unit_of(
        meta: &IndexMetadata,
        units: u32,
        id: &str,
        routing: Option<&str>,
    ) -> u32 {
        if units <= 1 {
            0
        } else {
            let shard = crate::routing_ops::doc_shard(meta, id, routing);
            debug_assert!(shard < units);
            shard.min(units - 1)
        }
    }

    /// All local shard units of `name` (or of the unique index an alias points to).
    pub(crate) fn shard_units(&self, name: &str) -> QuorixResult<Vec<Arc<IndexShard>>> {
        if let Some(units) = self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(name)
            .cloned()
            && !units.is_empty()
        {
            return Ok(units);
        }
        // Resolve unique alias target (for single-index reads / writes).
        let state = self.store.current_state();
        let mut target = name;
        if let Some(bindings) = state.alias(name) {
            if bindings.len() == 1 {
                if let Some(idx_name) = bindings.keys().next() {
                    if let Some(units) = self
                        .indices
                        .read()
                        .unwrap_or_else(|p| p.into_inner())
                        .get(idx_name)
                        .cloned()
                        && !units.is_empty()
                    {
                        return Ok(units);
                    }
                    target = idx_name;
                }
            } else {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "alias [{name}] has more than one index associated with it [{}], can't execute a single index op",
                        bindings.keys().cloned().collect::<Vec<_>>().join(", ")
                    ),
                });
            }
        }
        if state.index_by_name(target).is_some() {
            return Err(QuorixError::NoLocalCopy {
                index: target.to_owned(),
            });
        }
        Err(QuorixError::IndexNotFound {
            index: name.to_owned(),
            index_uuid: Some("_na_".to_owned()),
        })
    }

    pub(crate) fn shard(&self, name: &str) -> QuorixResult<Arc<IndexShard>> {
        self.shard_units(name)?
            .into_iter()
            .next()
            .ok_or_else(|| QuorixError::NoLocalCopy {
                index: name.to_owned(),
            })
    }

    pub(super) fn no_local_shard_error(name: &str, shard: u32) -> QuorixError {
        QuorixError::NoLocalCopy {
            index: format!("{name}[{shard}]"),
        }
    }

    pub(crate) fn shard_unit(&self, name: &str, unit: u32) -> QuorixResult<Arc<IndexShard>> {
        let units = self.shard_units(name)?;
        units
            .into_iter()
            .find(|s| s.key.shard == unit)
            .ok_or_else(|| Self::no_local_shard_error(name, unit))
    }

    pub(super) fn shard_units_to_write(&self, name: &str) -> QuorixResult<Vec<Arc<IndexShard>>> {
        match self.shard_units(name) {
            Err(QuorixError::NoLocalCopy { .. }) => {
                self.apply_cluster_state()?;
                self.shard_units(name)
                    .map_err(|err| self.refused_write(name, err))
            }
            found => found,
        }
    }

    pub(super) fn pick_unit_for_doc(
        units: &[Arc<IndexShard>],
        unit_count: u32,
        name: &str,
        id: &str,
        routing: Option<&str>,
    ) -> QuorixResult<Arc<IndexShard>> {
        let Some(first) = units.first() else {
            return Err(QuorixError::NoLocalCopy {
                index: name.to_owned(),
            });
        };
        if unit_count <= 1 {
            return units
                .iter()
                .find(|s| s.key.shard == 0)
                .cloned()
                .ok_or_else(|| Self::no_local_shard_error(name, 0));
        }
        let meta = Self::lock(first).metadata.clone();
        let wanted = Self::unit_of(&meta, unit_count, id, routing);
        units
            .iter()
            .find(|s| s.key.shard == wanted)
            .cloned()
            .ok_or_else(|| Self::no_local_shard_error(name, wanted))
    }

    /// Returns `true` if any target index in `scope` declares a `nested` field.
    pub(crate) fn scope_has_nested_fields(&self, scope: &SearchScope) -> bool {
        scope
            .snapshot
            .shards
            .iter()
            .any(|shard| mapping_has_nested_fields(&shard.unscoped_mapping.load()))
    }

    pub(crate) fn shard_for_doc(
        &self,
        name: &str,
        id: &str,
        routing: Option<&str>,
    ) -> QuorixResult<Arc<IndexShard>> {
        let units = self.shard_units(name)?;
        let Some(first) = units.first() else {
            return Err(QuorixError::NoLocalCopy {
                index: name.to_owned(),
            });
        };
        let meta = Self::lock(first).metadata.clone();
        let unit_count = self.unit_count_for(&meta);
        Self::pick_unit_for_doc(&units, unit_count, &meta.name, id, routing)
    }

    pub(super) fn shard_for_doc_to_write(
        &self,
        name: &str,
        id: &str,
        routing: Option<&str>,
    ) -> QuorixResult<Arc<IndexShard>> {
        let units = self.shard_units_to_write(name)?;
        let Some(first) = units.first() else {
            return Err(QuorixError::NoLocalCopy {
                index: name.to_owned(),
            });
        };
        let meta = Self::lock(first).metadata.clone();
        let unit_count = self.unit_count_for(&meta);
        Self::pick_unit_for_doc(&units, unit_count, &meta.name, id, routing)
    }

    /// [`Self::shard`] for a write, called outside all engine locks. A new index is in the
    /// cluster state a moment before its copy is open here (a rollover makes it the write index
    /// at once), so a copy that is missing is looked for again after the engine followed the
    /// state.
    pub(super) fn shard_to_write(&self, name: &str) -> QuorixResult<Arc<IndexShard>> {
        match self.shard(name) {
            Err(QuorixError::NoLocalCopy { .. }) => {
                self.apply_cluster_state()?;
                self.shard(name)
                    .map_err(|err| self.refused_write(name, err))
            }
            found => found,
        }
    }

    pub(crate) fn lock(shard: &IndexShard) -> MutexGuard<'_, ShardState> {
        #[cfg(test)]
        if matches!(
            shard.state.try_lock(),
            Err(std::sync::TryLockError::WouldBlock)
        ) {
            shard.state_waiters.fetch_add(1, Ordering::AcqRel);
        }
        shard.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Real-time (or refreshed-only) document fetch scoped by request [`SecurityContext`].
    ///
    /// The source of the result holds only what the user may see. When a rule limits the index, a
    /// document can be read after the next refresh only: rules are applied to segments.
    /// Refuses a request on one document or one index, `what` of it, when none of the primaries
    /// of `index` is allocated.
    pub(crate) fn check_primaries_of(
        &self,
        index: &str,
        what: impl FnOnce(&str) -> String,
    ) -> QuorixResult<()> {
        let state = self.store.current_state();
        let meta = state.index_by_name(index).or_else(|| {
            let options = TargetOptions {
                ignore_unavailable: true,
                allow_no_indices: true,
            };
            match resolve_targets(&state, Some(index), options)
                .ok()?
                .indices
                .as_slice()
            {
                [only] => state.index_by_name(only),
                _ => None,
            }
        });
        match meta {
            Some(meta) if self.placement().none_active(meta.uuid) => {
                Err(QuorixError::NoShardAvailable {
                    reason: format!("No shard available for [{}]", what(&meta.name)),
                })
            }
            _ => Ok(()),
        }
    }

    /// Pins only the referenced indices of `resolved` for SQL/PPL execution.
    ///
    /// A failed refresh leaves the previous snapshot in place; the error resurfaces on the next
    /// refresh or search. Unreferenced indices are neither refreshed nor pinned.
    pub(crate) fn open_sql_tables(
        &self,
        resolved: &ResolvedTarget,
        sec: &SecurityContext,
    ) -> QuorixResult<(Arc<SearchScope>, SecurityContext)> {
        let open = || {
            let scope = self.pin_targets(resolved.clone(), |_, shard| {
                let _ = self.prepare_shard_for_search(shard);
                Ok(())
            })?;
            self.limit_scope(Arc::new(scope), sec)
        };
        match tokio::runtime::Handle::try_current() {
            Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
                tokio::task::block_in_place(open)
            }
            _ => open(),
        }
    }

    /// Verifies that this node holds every requested physical unit locally and in sync.
    /// Returns [`QuorixError::NoLocalCopy`] listing all missing or out-of-sync `index[shard]`
    /// entries so the coordinator can retry only those units on another copy.
    pub(crate) fn check_local_in_sync_units(
        &self,
        indices: &[String],
        units: &BTreeMap<String, Vec<u32>>,
    ) -> QuorixResult<()> {
        if units.is_empty() {
            return Ok(());
        }
        let state = self.store.current_state();
        let me = self.cluster().local_node_id();
        let mut missing = Vec::new();
        for name in indices {
            let Some(requested) = units.get(name) else {
                continue;
            };
            let meta = state.index_by_name(name);
            for &unit in requested {
                let in_sync = meta.and_then(|m| m.unit_allocation(unit)).is_some_and(|a| {
                    (a.primary.is_none() && a.in_sync.is_empty() && a.recovering.is_empty())
                        || a.in_sync.contains(&me)
                });
                let has_engine = self.shard_unit(name, unit).is_ok();
                if !in_sync || !has_engine {
                    missing.push(format!("{name}[{unit}]"));
                }
            }
        }
        if !missing.is_empty() {
            return Err(QuorixError::NoLocalCopy {
                index: missing.join(","),
            });
        }
        Ok(())
    }

    /// Number of the shard that OpenSearch keeps document `id` of `index` in, without a custom
    /// routing.
    pub(crate) fn shard_of_document(&self, index: &str, id: &str) -> u32 {
        /// Routing slots of an index that can still be split.
        const MIN_ROUTING_SLOTS: u32 = 1_024;
        let shards = self
            .get_index_metadata(index)
            .map_or(1, |meta| meta.settings.number_of_shards.max(1));
        let mut factor = 1;
        while shards.saturating_mul(factor * 2) <= MIN_ROUTING_SLOTS {
            factor *= 2;
        }
        // A split into at least two parts is always possible.
        let factor = factor.max(2);
        quorix_common::calculate_shard_id(id, shards.saturating_mul(factor), factor)
            .map_or(0, |shard| shard.as_u32())
    }
}
