use super::*;

/// How long deletes may stay in the live docs of a shard that flushes nothing before a refresh
/// writes a commit for them: the `.del` files are rewritten whole, so they are not written on
/// every refresh of a delete-only workload, but a restart must not replay the WAL of hours of
/// deletes either.
pub(super) const LIVE_DOCS_COMMIT_INTERVAL: Duration = Duration::from_secs(30);

impl SingleNodeEngine {
    /// Refreshes the shard `unit` of `name`.
    pub(crate) fn refresh_unit_number(&self, name: &str, unit: u32) -> QuorixResult<()> {
        let shard = self.shard_unit(name, unit)?;
        self.refresh_shard(&shard)
    }

    pub(crate) fn refresh_shard(&self, shard: &Arc<IndexShard>) -> QuorixResult<()> {
        let needs_compaction = self.refresh_shard_unlocked(shard, false, |_state| Ok(true))?;
        if needs_compaction {
            self.maybe_spawn_background_compaction(shard);
        }
        Ok(())
    }

    /// Refreshes all local shard units of `name`, making all buffered writes and tombstones visible to search.
    pub fn refresh_index(&self, name: &str) -> QuorixResult<()> {
        for shard in self.shard_units(name)? {
            self.refresh_shard(&shard)?;
        }
        Ok(())
    }

    /// Refreshes every index, continuing past per-index failures and returning the first error.
    pub fn refresh_all(&self) -> QuorixResult<()> {
        let mut first_err = None;
        for name in self.list_index_names() {
            match self.refresh_index(&name) {
                Ok(()) | Err(QuorixError::IndexNotFound { .. }) => {}
                Err(err) if crate::indices_ops::is_closed_error(&err) => {}
                Err(err) => {
                    eprintln!(
                        "level=error component=refresh event=refresh_all_index_failed index={name} error={err}"
                    );
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// Refreshes a single physical shard unit identified by `key`.
    pub fn refresh_unit(&self, key: ShardKey, name: &str) -> QuorixResult<()> {
        let shard = self.shard_unit(name, key.shard)?;
        if shard.key != key {
            return Err(Self::no_local_shard_error(name, key.shard));
        }
        self.refresh_shard(&shard)
    }

    /// Flushes all local shard units of `name` (persists any newly flushed `.qseg` bundles and `commit_<gen>.qmeta`).
    pub fn flush_index(&self, name: &str) -> QuorixResult<()> {
        for shard in self.shard_units(name)? {
            self.flush_shard(&shard)?;
        }
        Ok(())
    }

    /// Flushes a single physical shard unit identified by `key`.
    pub fn flush_unit(&self, key: ShardKey, name: &str) -> QuorixResult<()> {
        let shard = self.shard_unit(name, key.shard)?;
        if shard.key != key {
            return Err(Self::no_local_shard_error(name, key.shard));
        }
        self.flush_shard(&shard)
    }

    pub(crate) fn flush_shard(&self, shard: &Arc<IndexShard>) -> QuorixResult<()> {
        let flush_started = Instant::now();
        let persists_live_docs = self
            .persistence
            .as_ref()
            .is_some_and(|p| p.persists_live_docs());
        let needs_compaction = self.refresh_shard_unlocked(shard, true, |state| {
            // Write a commit when the manifest was never written or seq_no advanced without a
            // new segment or dirty live-docs file (for example, a delete of a missing document),
            // while skipping redundant commits on unchanged repeated flushes.
            let max_seq_no = shard.pool.live_version_map().max_seq_no().as_i64();
            let full_coverage = Self::covered_seq_no(max_seq_no, []);
            if persists_live_docs && state.last_committed_seq_no != Some(full_coverage) {
                state.commit_pending = true;
            }
            Ok(true)
        })?;
        shard.flush_total.fetch_add(1, Ordering::Relaxed);
        shard.stats.on_flush(flush_started.elapsed());
        if needs_compaction {
            self.maybe_spawn_background_compaction(shard);
        }
        Ok(())
    }

    /// Flushes every live index (used during graceful `SIGTERM` / `SIGINT` shutdown), continuing
    /// past per-index failures so one broken shard does not prevent healthy shards from flushing.
    pub fn flush_all(&self) -> QuorixResult<()> {
        let mut first_err = None;
        for name in self.list_index_names() {
            match self.flush_index(&name) {
                Ok(()) | Err(QuorixError::IndexNotFound { .. }) => {}
                Err(err) if crate::indices_ops::is_closed_error(&err) => {}
                Err(err) => {
                    eprintln!(
                        "level=error component=flush event=flush_all_index_failed index={name} error={err}"
                    );
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// Samples write and merge activity across all local shards. Cheap enough for a periodic
    /// tick: one read lock on the shard map plus relaxed atomic loads.
    pub fn write_activity(&self) -> WriteActivity {
        let mut ops = MERGE_SLOT_RELEASES.load(Ordering::Acquire);
        let mut busy = BULK_REQUESTS_IN_FLIGHT.load(Ordering::Acquire) > 0;
        for shard in self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .flatten()
        {
            ops = ops
                .wrapping_add(shard.index_total.load(Ordering::Relaxed))
                .wrapping_add(shard.delete_total.load(Ordering::Relaxed))
                .wrapping_add(shard.refresh_total.load(Ordering::Relaxed));
            busy |= shard.compaction_in_progress.load(Ordering::Acquire);
        }
        WriteActivity { ops, busy }
    }

    /// Flushes buffered `index.translog.durability: async` WAL batches whose index
    /// `index.translog.sync_interval` (default 5 s) has elapsed.
    pub fn flush_due_async_wal(&self) -> QuorixResult<usize> {
        self.flush_due_async_wal_at(Instant::now())
    }

    pub(crate) fn fail_shard_for_async_wal(&self, key: ShardKey, err: &QuorixError) {
        if let Ok(shard) = self.shard_by_key(key) {
            if shard.mark_wal_failed(err) {
                eprintln!(
                    "level=error component=wal event=async_wal_flush_failed index={} shard={} error={err}",
                    shard.name, shard.key.shard
                );
            }
            if let Some(hook) = self.replication_hook.get() {
                hook.fail_primary_shard(shard.key, &shard.name, err);
            } else {
                self.spawn_reopen_wal_failed(shard.key);
            }
        }
    }

    /// Drains any unreported async WAL persistence errors (e.g. from shards evicted when another
    /// shard reached the queue limit) and marks each affected shard failed. Callers must not hold
    /// any shard `wal_gate` lock.
    pub(crate) fn drain_async_wal_errors(&self, p: &dyn NodePersistence) {
        for (key, err) in p.take_async_wal_errors() {
            self.fail_shard_for_async_wal(key, &err);
        }
    }

    /// Flushes async WAL batches that are due as of `now`. Failed writes mark the shard
    /// `wal_failed` and trigger reopen or primary failover like the synchronous WAL path.
    pub fn flush_due_async_wal_at(&self, now: Instant) -> QuorixResult<usize> {
        let Some(p) = self.persistence.clone() else {
            return Ok(0);
        };
        let pending = p.pending_async_wal_shards(now);
        if pending.is_empty() {
            self.drain_async_wal_errors(p.as_ref());
            return Ok(0);
        }
        let mut due_shards = Vec::new();
        for (key, age, _bytes) in pending {
            let Ok(shard) = self.shard_by_key(key) else {
                continue;
            };
            if shard.is_detached() || shard.is_wal_failed() {
                continue;
            }
            let interval_ms = {
                let state = Self::lock(&shard);
                state
                    .metadata
                    .settings
                    .extra
                    .get("index.translog.sync_interval")
                    .and_then(|raw| parse_time_value_ms("index.translog.sync_interval", raw).ok())
                    .unwrap_or(5_000)
            };
            if age >= Duration::from_millis(interval_ms) {
                due_shards.push(shard);
            }
        }
        if due_shards.is_empty() {
            self.drain_async_wal_errors(p.as_ref());
            return Ok(0);
        }
        due_shards.sort_by_key(|shard| shard.key);
        let mut flushed = 0usize;
        let mut errors: BTreeMap<ShardKey, QuorixError> = BTreeMap::new();
        // Flush one shard at a time in key order so a slow disk never holds unrelated shard gates.
        for shard in due_shards {
            let guard = shard.wal_gate.read().unwrap_or_else(|e| e.into_inner());
            if shard.is_detached() || shard.is_wal_failed() {
                continue;
            }
            let shard_errs = p.flush_async_wal(&[shard.key]);
            drop(guard);
            if shard_errs.is_empty() {
                flushed += 1;
            } else {
                for (k, err) in shard_errs {
                    errors.entry(k).or_insert(err);
                }
            }
        }
        for (key, err) in p.take_async_wal_errors() {
            errors.entry(key).or_insert(err);
        }
        for (key, err) in errors {
            self.fail_shard_for_async_wal(key, &err);
        }
        Ok(flushed)
    }

    /// Highest sequence number a commit of segments with `del_floors` may claim as covered, as the
    /// `max_seq_no` of [`NodePersistence::on_segments_flushed`], or [`NO_SEQ_NO_COVERAGE`].
    ///
    /// `settled_seq_no` is the pool's settled sequence number. `del_floors` are the floors of the
    /// segments whose live docs this commit does not persist: the WAL records of deletes (and
    /// overwrites) that only those live docs hold stay replayable until a later commit persists
    /// them or a merge rewrites the segment, so the claim stops below the lowest of them.
    pub(super) fn covered_seq_no(
        settled_seq_no: i64,
        del_floors: impl IntoIterator<Item = i64>,
    ) -> u64 {
        let delete_floor = del_floors.into_iter().min().unwrap_or(i64::MAX);
        u64::try_from(settled_seq_no.min(delete_floor.saturating_sub(1)))
            .unwrap_or(NO_SEQ_NO_COVERAGE)
    }

    /// Writes the `.del` file of every segment whose live docs changed since a commit last
    /// persisted them and whose deletes are all backed by flushed segments (see
    /// [`SegmentEntry::live_docs_persistable`]). Returns the `(segment, del_gen)` pairs to hand
    /// to [`Self::mark_live_docs_persisted`] once the commit that references them succeeded.
    /// Costs nothing when no live docs changed.
    pub(super) fn persist_dirty_live_docs(
        shard: &IndexShard,
        segments: &[SegmentEntry],
        persistence: &dyn NodePersistence,
        durable_seq_floor: i64,
    ) -> QuorixResult<Vec<(SegmentUlid, u64)>> {
        if !persistence.persists_live_docs() {
            return Ok(Vec::new());
        }
        let mut files: Vec<Arc<LiveDocs>> = Vec::new();
        for entry in segments {
            if entry.live_docs_persistable(durable_seq_floor) {
                if let Some(live) = entry.reader.live_docs() {
                    files.push(Arc::clone(live));
                }
            } else if entry.has_uncommitted_durable_live_docs()
                && let Some(durable) = entry.persisted_live_docs.as_ref()
            {
                // The full bitmap still holds deletes above `durable_seq_floor`, so re-stage the
                // durable carried prefix so a commit following a failed merge never drops it.
                files.push(Arc::clone(durable));
            }
        }
        if files.is_empty() {
            return Ok(Vec::new());
        }
        persistence.persist_live_docs(&shard.name, shard.key, shard.persistence_epoch(), &files)?;
        Ok(files
            .iter()
            .map(|live| (live.segment_ulid(), live.del_gen()))
            .collect())
    }

    /// `true` when deletes that only the live docs hold have waited for a commit for
    /// [`LIVE_DOCS_COMMIT_INTERVAL`].
    pub(super) fn live_docs_commit_due(state: &ShardState) -> bool {
        state.last_live_docs_commit.elapsed() >= LIVE_DOCS_COMMIT_INTERVAL
    }

    /// Records that a commit succeeded and persisted the live docs written by
    /// [`Self::persist_dirty_live_docs`]: their deletes no longer pin the WAL. Must run under
    /// the same shard lock as the write, so the generations still match.
    pub(super) fn mark_live_docs_persisted(
        state: &mut ShardState,
        persisted: &[(SegmentUlid, u64)],
    ) {
        state.commit_pending = false;
        if !persisted.is_empty() {
            state.last_live_docs_commit = Instant::now();
        }
        for (ulid, del_gen) in persisted {
            if let Some(entry) = state.segments.iter_mut().find(|s| s.ulid == *ulid) {
                if entry.reader.del_gen() == *del_gen {
                    entry.persisted_del_gen = *del_gen;
                    entry.persisted_live_docs = None;
                    entry.del_floor = i64::MAX;
                    entry.del_max_seq = i64::MIN;
                } else if *del_gen > entry.persisted_del_gen {
                    // A merge persisted a durable carried prefix while newer dirty deletes remain
                    // in memory at a higher `del_gen`.
                    entry.persisted_del_gen = *del_gen;
                }
            }
        }
    }

    /// Saves the live-docs snapshots exposed by a manifest whose `atomic_rename` succeeded even
    /// though `fsync_dir` failed. Leaves `persisted_del_gen`, `del_floor`, and `del_max_seq`
    /// unchanged so the next commit still re-persists and syncs them, while keeping the exposed
    /// snapshot intact if a later unpersistable delete or merge arrives first.
    pub(super) fn record_visible_live_docs(
        state: &mut ShardState,
        persisted: &[(SegmentUlid, u64)],
    ) {
        for (ulid, del_gen) in persisted {
            if let Some(entry) = state.segments.iter_mut().find(|s| s.ulid == *ulid)
                && entry.reader.del_gen() == *del_gen
                && entry
                    .persisted_live_docs
                    .as_deref()
                    .is_none_or(|d| d.del_gen() < *del_gen)
            {
                entry.persisted_live_docs = entry.reader.live_docs().cloned();
            }
        }
    }

    pub(crate) fn refresh_locked(
        shard: &IndexShard,
        refresh_guard: &RefreshGuard<'_>,
        state: &mut ShardState,
        persistence: Option<&dyn NodePersistence>,
    ) -> QuorixResult<()> {
        Self::refresh_locked_with(shard, refresh_guard, state, persistence, false)
    }

    /// Refreshes the shard. A commit is written when a segment was flushed; with
    /// `commit_live_docs` (explicit flush, shutdown) a commit is also written when only the live
    /// docs changed, so the deletes become durable without the WAL.
    pub(crate) fn refresh_locked_with(
        shard: &IndexShard,
        refresh_guard: &RefreshGuard<'_>,
        state: &mut ShardState,
        persistence: Option<&dyn NodePersistence>,
        commit_live_docs: bool,
    ) -> QuorixResult<()> {
        if shard.is_wal_failed() {
            return Err(shard.wal_failed_error(" and cannot be refreshed or committed"));
        }
        // The marks are cleared before the cut, so a write that arrives during the refresh sets
        // them again and is not lost; a refresh that leaves work behind or fails restores them.
        let refresh_started = std::time::Instant::now();
        let had_unrefreshed_writes = shard.has_unrefreshed_writes.swap(false, Ordering::AcqRel);
        let had_idle_refresh_pending = shard.idle_refresh_pending.swap(false, Ordering::AcqRel);
        let deletes_before_cut = shard.delete_total.load(Ordering::Relaxed);
        match Self::refresh_at_cut(shard, refresh_guard, state, persistence, commit_live_docs) {
            Ok(work_left) => {
                shard
                    .deletes_at_last_refresh
                    .store(deletes_before_cut, Ordering::Relaxed);
                if work_left {
                    shard.has_unrefreshed_writes.store(true, Ordering::Release);
                }
                shard.refresh_total.fetch_add(1, Ordering::Relaxed);
                shard.stats.on_refresh(refresh_started.elapsed());
                Ok(())
            }
            Err(err) => {
                if had_unrefreshed_writes {
                    shard.has_unrefreshed_writes.store(true, Ordering::Release);
                }
                if had_idle_refresh_pending {
                    shard.idle_refresh_pending.store(true, Ordering::Release);
                }
                Err(err)
            }
        }
    }

    /// Refreshes a shard while holding `refresh_lock` instead of `state` across
    /// `pool.refresh_with_cut()`, preventing segment flushes and disk syncs from stalling
    /// concurrent writes, `prepare_bulk_targets`, and `begin_primary_write`.
    pub(super) fn refresh_shard_unlocked(
        &self,
        shard: &IndexShard,
        commit_live_docs: bool,
        prepare: impl FnOnce(&mut ShardState) -> QuorixResult<bool>,
    ) -> QuorixResult<bool> {
        let refresh_guard = shard.lock_refresh();
        let should_run = {
            let mut state = Self::lock(shard);
            crate::indices_ops::check_not_closed(&state.metadata)?;
            prepare(&mut state)?
        };
        if !should_run {
            return Ok(false);
        }
        Self::run_refresh_with_guard(
            shard,
            &refresh_guard,
            self.persistence.as_deref(),
            commit_live_docs,
        )
    }

    /// Executes one refresh cut with `shard.refresh_lock` already held and `shard.state` NOT held.
    pub(crate) fn run_refresh_with_guard(
        shard: &IndexShard,
        refresh_guard: &RefreshGuard<'_>,
        persistence: Option<&dyn NodePersistence>,
        commit_live_docs: bool,
    ) -> QuorixResult<bool> {
        if shard.is_wal_failed() {
            return Err(shard.wal_failed_error(" and cannot be refreshed or committed"));
        }
        let refresh_started = std::time::Instant::now();
        let had_unrefreshed_writes = shard.has_unrefreshed_writes.swap(false, Ordering::AcqRel);
        let had_idle_refresh_pending = shard.idle_refresh_pending.swap(false, Ordering::AcqRel);
        let deletes_before_cut = shard.delete_total.load(Ordering::Relaxed);
        let cut = shard.pool.refresh_with_cut();
        let (infos, cut_generation) = match cut {
            Ok(pair) => pair,
            Err(err) => {
                if had_unrefreshed_writes {
                    shard.has_unrefreshed_writes.store(true, Ordering::Release);
                }
                if had_idle_refresh_pending {
                    shard.idle_refresh_pending.store(true, Ordering::Release);
                }
                return Err(err);
            }
        };
        let breakers = shard.readers.breakers();
        let mut prebuilt = match Self::build_unregistered_readers(shard, breakers.as_ref()) {
            Ok(map) => map,
            Err(err) => {
                if had_unrefreshed_writes {
                    shard.has_unrefreshed_writes.store(true, Ordering::Release);
                }
                if had_idle_refresh_pending {
                    shard.idle_refresh_pending.store(true, Ordering::Release);
                }
                return Err(err);
            }
        };
        let (needs_compaction, deferred_mmap, post_commit_err) = {
            let mut state = RefreshState::Releasable(shard, None);
            match Self::finish_refresh_at_cut(
                shard,
                refresh_guard,
                &mut state,
                persistence,
                commit_live_docs,
                infos,
                cut_generation,
                false,
                &mut prebuilt,
                true,
            ) {
                Ok((work_left, deferred, post_commit_err)) => {
                    shard
                        .deletes_at_last_refresh
                        .store(deletes_before_cut, Ordering::Relaxed);
                    if work_left {
                        shard.has_unrefreshed_writes.store(true, Ordering::Release);
                    }
                    shard.refresh_total.fetch_add(1, Ordering::Relaxed);
                    shard.stats.on_refresh(refresh_started.elapsed());
                    (
                        Self::background_merge_wanted(state.get()),
                        deferred,
                        post_commit_err,
                    )
                }
                Err(err) => {
                    if had_unrefreshed_writes {
                        shard.has_unrefreshed_writes.store(true, Ordering::Release);
                    }
                    if had_idle_refresh_pending {
                        shard.idle_refresh_pending.store(true, Ordering::Release);
                    }
                    return Err(err);
                }
            }
        };
        if let Some(p) = persistence
            && !deferred_mmap.is_empty()
        {
            Self::swap_segments_to_mmap(shard, p, &deferred_mmap, breakers.as_ref())?;
        }
        if let Some(err) = post_commit_err {
            return Err(err);
        }
        Ok(needs_compaction)
    }

    /// Builds readers for flushed segments not yet registered on `shard` without holding
    /// `shard.state` while validating sections.
    pub(super) fn build_unregistered_readers(
        shard: &IndexShard,
        breakers: Option<&CircuitBreakerRegistry>,
    ) -> QuorixResult<HashMap<SegmentUlid, Arc<QsegSegmentReader>>> {
        let pending: Vec<(SegmentUlid, Arc<quorix_index::qseg::QsegReader>)> = {
            let state = Self::lock(shard);
            let flushed = state.sink.flushed_ulids();
            let mut out = Vec::new();
            for ulid in flushed.iter() {
                if state.registered_flushes.contains(ulid) {
                    continue;
                }
                if let Some(qseg) = state.sink.reader(*ulid) {
                    out.push((*ulid, qseg));
                }
            }
            out
        };
        let mut built = HashMap::with_capacity(pending.len());
        for (ulid, qseg) in pending {
            let reader = QsegSegmentReader::from_qseg_with_breakers(qseg, None, None, breakers)?;
            built.insert(ulid, Arc::new(reader));
        }
        Ok(built)
    }

    /// Re-opens persisted segments as mmap readers and validates them without holding
    /// `shard.state`, then swaps only entries still present in `state.segments` while keeping
    /// any live-docs deletions attached in the meantime.
    pub(super) fn swap_segments_to_mmap(
        shard: &IndexShard,
        persistence: &dyn NodePersistence,
        ulids: &[SegmentUlid],
        breakers: Option<&CircuitBreakerRegistry>,
    ) -> QuorixResult<()> {
        let mut reopened: Vec<(
            SegmentUlid,
            Arc<quorix_index::qseg::QsegReader>,
            QsegSegmentReader,
        )> = Vec::with_capacity(ulids.len());
        for &ulid in ulids {
            let Some(mmap_qseg) = persistence.open_segment_mmap(&shard.name, shard.key, ulid)?
            else {
                continue;
            };
            let reader = QsegSegmentReader::from_qseg_with_breakers(
                Arc::clone(&mmap_qseg),
                None,
                None,
                breakers,
            )?;
            reopened.push((ulid, mmap_qseg, reader));
        }
        if reopened.is_empty() {
            return Ok(());
        }
        let mut state = Self::lock(shard);
        let mut swapped = false;
        for (ulid, mmap_qseg, reader) in reopened {
            let Some(pos) = state.segments.iter().position(|s| s.ulid == ulid) else {
                continue;
            };
            state.sink.replace_reader(ulid, mmap_qseg);
            let live = state.segments[pos].reader.live_docs().cloned();
            state.segments[pos].reader = Arc::new(reader.try_with_live_docs(live)?);
            swapped = true;
        }
        if swapped {
            Self::publish_readers(shard, &state);
        }
        Ok(())
    }

    /// The refresh itself: publishes everything up to the pool's cut. Returns `true` when work
    /// is left for the next refresh: segments flushed or buffered after the cut, or tombstones
    /// of operations after it.
    pub(super) fn refresh_at_cut(
        shard: &IndexShard,
        refresh_guard: &RefreshGuard<'_>,
        state: &mut ShardState,
        persistence: Option<&dyn NodePersistence>,
        commit_live_docs: bool,
    ) -> QuorixResult<bool> {
        let (infos, cut_generation) = shard.pool.refresh_with_cut()?;
        let mut prebuilt = HashMap::new();
        let (work_left, _, post_commit_err) = Self::finish_refresh_at_cut(
            shard,
            refresh_guard,
            &mut RefreshState::Held(state),
            persistence,
            commit_live_docs,
            infos,
            cut_generation,
            true,
            &mut prebuilt,
            false,
        )?;
        if let Some(err) = post_commit_err {
            return Err(err);
        }
        Ok(work_left)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_refresh_at_cut(
        shard: &IndexShard,
        _refresh_guard: &RefreshGuard<'_>,
        access: &mut RefreshState<'_, '_>,
        persistence: Option<&dyn NodePersistence>,
        commit_live_docs: bool,
        infos: Vec<quorix_index::FlushedSegmentInfo>,
        cut_generation: u64,
        clear_all_pending: bool,
        prebuilt: &mut HashMap<SegmentUlid, Arc<QsegSegmentReader>>,
        defer_mmap_swap: bool,
    ) -> QuorixResult<(bool, Vec<SegmentUlid>, Option<QuorixError>)> {
        let state = access.get();
        // Everything up to this sequence number is in a flushed segment. Documents that a
        // concurrent `_bulk` worker still holds in a checked-out buffer, or that an auto flush
        // has not finished, are above it. It has to be read before the flushed segments are
        // listed: a flush that ends in between only lowers it.
        let unflushed_seq_no = shard.pool.unflushed_floor();
        let flushed = state.sink.flushed_ulids();
        // Segments sealed after the cut hold operations that are not part of this refresh, even
        // when they are flushed already. They stay unregistered until the next refresh, and the
        // commit below must not claim the sequence numbers they hold. Read after the listing:
        // a segment that is listed was recorded when it was sealed.
        let sealed_after_cut = shard.pool.sealed_since_cut();
        let held_floor = sealed_after_cut
            .iter()
            .map(|(_, floor)| *floor)
            .min()
            .unwrap_or(i64::MAX);
        let unflushed_seq_no = unflushed_seq_no.min(held_floor);
        let held_back: HashSet<SegmentUlid> = sealed_after_cut
            .iter()
            .map(|(ulid, _)| *ulid)
            .filter(|ulid| flushed.contains(ulid))
            .collect();
        let file_backed = state.sink.file_store().is_some();
        let prev_commit_pending = state.commit_pending;
        // The segment set this refresh commits. It replaces the one of the state only once the
        // commit is written, so that a failed commit leaves the state as it was.
        let mut segments = state.segments.clone();
        let mut newly_flushed: Vec<(SegmentUlid, u32, Arc<[u8]>, u128)> = Vec::new();
        let mut added_flushes: Vec<(SegmentUlid, (u64, u128), bool)> = Vec::new();
        let mut newly_persisted = false;
        let vmap = shard.pool.live_version_map();
        let restore_added_flushes =
            |state: &mut ShardState,
             added: Vec<(SegmentUlid, (u64, u128), bool)>,
             captured_list: Vec<(SegmentUlid, u32, Arc<[u8]>, u128)>| {
                let mut captured_map: HashMap<SegmentUlid, (Arc<[u8]>, u128)> = captured_list
                    .into_iter()
                    .map(|(ulid, _, bytes, xxh3)| (ulid, (bytes, xxh3)))
                    .collect();
                for (ulid, meta, had_meta) in added {
                    let cap = captured_map.remove(&ulid);
                    if had_meta || cap.is_some() {
                        state.sink.restore_flushed(ulid, meta, cap);
                    }
                }
            };
        for ulid in flushed.iter() {
            if state.registered_flushes.contains(ulid) || held_back.contains(ulid) {
                continue;
            }
            let Some(qseg) = state.sink.reader(*ulid) else {
                restore_added_flushes(state, added_flushes, newly_flushed);
                return Err(internal("flushed segment bundle missing from sink"));
            };
            let doc_count = qseg.doc_count();
            let captured = state.sink.take_captured(*ulid);
            let flushed_meta = state.sink.take_flushed_meta(*ulid);
            let had_meta = flushed_meta.is_some();
            let (qseg_bytes_len, file_xxh3_128) = match (&captured, flushed_meta) {
                (Some((bytes, xxh3)), _) => (bytes.len() as u64, *xxh3),
                (None, Some(meta)) => meta,
                (None, None) => {
                    let info = infos.iter().find(|i| i.segment_ulid == *ulid);
                    (
                        info.map_or(0, |i| i.qseg_bytes_len),
                        info.map_or(0, |i| i.file_xxh3_128),
                    )
                }
            };
            newly_persisted |= file_backed && captured.is_none();
            let reader = match prebuilt
                .remove(ulid)
                .or_else(|| shard.readers.flushed_reader(*ulid))
            {
                Some(ready) => ready,
                None => match QsegSegmentReader::from_qseg_with_breakers(
                    qseg,
                    None,
                    None,
                    shard.readers.breakers().as_ref(),
                ) {
                    Ok(reader) => Arc::new(reader),
                    Err(err) => {
                        if had_meta || captured.is_some() {
                            state.sink.restore_flushed(
                                *ulid,
                                (qseg_bytes_len, file_xxh3_128),
                                captured,
                            );
                        }
                        restore_added_flushes(state, added_flushes, newly_flushed);
                        return Err(err);
                    }
                },
            };
            segments.push(SegmentEntry {
                ulid: *ulid,
                reader,
                doc_count,
                qseg_bytes_len,
                file_xxh3_128,
                del_floor: i64::MAX,
                del_max_seq: i64::MIN,
                persisted_del_gen: 0,
                persisted_live_docs: None,
            });
            added_flushes.push((*ulid, (qseg_bytes_len, file_xxh3_128), had_meta));
            if let Some((bytes, xxh3)) = captured {
                newly_flushed.push((*ulid, doc_count, bytes, xxh3));
            }
        }

        // The deletes reach the live docs before the commit below: a commit never claims a
        // delete that is not part of the segment set it writes (see `covered_seq_no`).
        // Tombstones of operations after the cut stay in the log: their new versions are not
        // published yet, so the old ones stay visible until the next refresh.
        let tombstones = vmap.drain_tombstones_through(cut_generation);
        let mut applied_tombstones: Vec<quorix_index::TombstoneRef> = Vec::new();
        if !tombstones.is_empty() {
            let mut per_segment: BTreeMap<SegmentUlid, (Vec<u32>, i64, i64)> = BTreeMap::new();
            let mut deferred: Vec<quorix_index::TombstoneRef> = Vec::new();
            for t in tombstones {
                if segments.iter().any(|s| s.ulid == t.segment_ulid) {
                    let slot = per_segment
                        .entry(t.segment_ulid)
                        .or_insert_with(|| (Vec::new(), i64::MAX, i64::MIN));
                    slot.0.push(t.doc_id);
                    slot.1 = slot.1.min(t.seq_no.as_i64());
                    slot.2 = slot.2.max(t.seq_no.as_i64());
                    applied_tombstones.push(t);
                } else if state.sink.reader(t.segment_ulid).is_some() {
                    // Flushed after the segment list above was taken: apply it once published.
                    deferred.push(t);
                }
            }
            vmap.requeue_tombstones(deferred);
            let mut apply_err: Option<QuorixError> = None;
            for (ulid, (doc_ids, min_seq_no, max_seq_no)) in per_segment {
                let Some(entry) = segments.iter_mut().find(|s| s.ulid == ulid) else {
                    continue;
                };
                let mut live = match entry.reader.live_docs() {
                    Some(existing) => (**existing).clone(),
                    None => match LiveDocs::new_all_live(ulid, entry.doc_count) {
                        Ok(l) => l,
                        Err(err) => {
                            apply_err = Some(internal(err));
                            break;
                        }
                    },
                };
                let mut bad = false;
                for doc_id in doc_ids {
                    if let Err(err) = live.delete(doc_id) {
                        apply_err = Some(internal(err));
                        bad = true;
                        break;
                    }
                }
                if bad {
                    break;
                }
                if let Err(err) = live.advance_del_gen() {
                    apply_err = Some(internal(err));
                    break;
                }
                let next_reader = match entry.reader.try_with_live_docs(Some(Arc::new(live))) {
                    Ok(r) => Arc::new(r),
                    Err(err) => {
                        apply_err = Some(err);
                        break;
                    }
                };
                if entry.persisted_del_gen > 0 && entry.persisted_live_docs.is_none() {
                    entry.persisted_live_docs = entry.reader.live_docs().cloned();
                }
                entry.reader = next_reader;
                entry.del_floor = entry.del_floor.min(min_seq_no);
                entry.del_max_seq = entry.del_max_seq.max(max_seq_no);
            }
            if let Some(err) = apply_err {
                restore_added_flushes(state, added_flushes, newly_flushed);
                vmap.requeue_tombstones(applied_tombstones);
                return Err(err);
            }
        }

        // Read after the drain, so that the deletes this refresh applied do not lower the claim:
        // they are in the live docs now, and `del_floor` holds the claim back when the commit
        // does not persist those. Every operation up to `unflushed_seq_no` had recorded its
        // tombstone when that floor was read, so one that is not applied (put back above, or
        // later than the cut) is still pending here and keeps the claim below it.
        let settled_seq_no = unflushed_seq_no.min(vmap.pending_tombstone_floor().saturating_sub(1));

        // Live docs that the commit below persists no longer pin the WAL: only the deletes that
        // stay in memory (no persistence of live docs, or no commit) hold the claim back.
        //
        // Every operation up to `unflushed_seq_no` is in a segment that is in `state.segments`
        // now (see above), so the commit below lists the segment of every overwrite that the
        // live docs it persists contain. Deletes above it may belong to a document that is
        // still buffered (and, for `_bulk`, not in the WAL yet): their live docs stay in
        // memory.
        let durable_seq_floor = state.durable_seq_floor.max(unflushed_seq_no);
        let persists_live_docs = persistence.is_some_and(|p| p.persists_live_docs());
        // Deletes alone never write a commit on their own schedule (no flushed segment moves),
        // so one is due after `LIVE_DOCS_COMMIT_INTERVAL` to bound the WAL a restart replays.
        let live_docs_due = commit_live_docs || Self::live_docs_commit_due(state);
        let live_docs_commit = live_docs_due
            && persists_live_docs
            && segments.iter().any(|s| {
                s.live_docs_persistable(durable_seq_floor) || s.has_uncommitted_durable_live_docs()
            });
        let commit_now = !newly_flushed.is_empty()
            || newly_persisted
            || live_docs_commit
            || (state.commit_pending && persistence.is_some());
        let persisting = persists_live_docs && commit_now;
        let covered_seq_no = Self::covered_seq_no(
            settled_seq_no,
            segments
                .iter()
                .filter(|s| !(persisting && s.live_docs_persistable(durable_seq_floor)))
                .map(|s| s.del_floor),
        );
        let term = shard.repl.term();
        let expected_epoch = shard.persistence_epoch();
        if persistence.is_some() && (shard.is_detached() || shard.is_wal_failed()) {
            let err = if shard.is_wal_failed() {
                shard.wal_failed_error(" and is being replaced")
            } else {
                shard.detached_error()
            };
            restore_added_flushes(state, added_flushes, newly_flushed);
            vmap.requeue_tombstones(applied_tombstones);
            return Err(err);
        }
        let written = access.beside(|| -> QuorixResult<_> {
            let Some(p) = persistence else {
                return Ok((Vec::new(), None));
            };
            let persisted = if persisting {
                Self::persist_dirty_live_docs(shard, &segments, p, durable_seq_floor)?
            } else {
                Vec::new()
            };
            if newly_flushed.is_empty() && !commit_now {
                return Ok((persisted, None));
            }
            let active_segments: Vec<(SegmentUlid, u32, u64, u128)> = segments
                .iter()
                .map(|s| (s.ulid, s.doc_count, s.qseg_bytes_len, s.file_xxh3_128))
                .collect();
            let outcome = if newly_flushed.is_empty() {
                // Segment files were written durably when they were flushed; only the manifest
                // commit that references them (and the live docs written above) is left.
                p.on_segments_replaced_with_outcome(
                    &shard.name,
                    shard.key,
                    expected_epoch,
                    &active_segments,
                    covered_seq_no,
                    term,
                )?
            } else {
                let seg_slices: Vec<(SegmentUlid, u32, &[u8], u128)> = newly_flushed
                    .iter()
                    .map(|(ulid, doc_count, bytes, xxh3)| {
                        (*ulid, *doc_count, bytes.as_ref(), *xxh3)
                    })
                    .collect();
                p.on_segments_flushed_with_outcome(
                    &shard.name,
                    shard.key,
                    expected_epoch,
                    &seg_slices,
                    &active_segments,
                    covered_seq_no,
                    term,
                )?
            };
            Ok((persisted, Some(outcome)))
        });
        let state = access.get();
        // A failure before the manifest is exposed leaves the segment set, the live docs and the
        // coverage as they were. Errors after the rename keep the commit, so that no later merge
        // can discard files that the manifest references.
        let (persisted_live_docs, outcome) = match written {
            Ok(written) => written,
            Err(err) => {
                restore_added_flushes(state, added_flushes, newly_flushed);
                state.commit_pending = prev_commit_pending || commit_now;
                vmap.requeue_tombstones(applied_tombstones);
                return Err(err);
            }
        };
        state.segments = segments;
        state
            .registered_flushes
            .extend(added_flushes.iter().map(|(ulid, ..)| *ulid));
        state.durable_seq_floor = state.durable_seq_floor.max(durable_seq_floor);
        let mut post_commit_err: Option<QuorixError> = None;
        let mut committed_newly_flushed = false;
        if let Some(p) = persistence
            && let Some(outcome) = outcome
        {
            Self::apply_refresh_commit_outcome(
                shard,
                state,
                p,
                outcome,
                covered_seq_no,
                &persisted_live_docs,
                &mut post_commit_err,
            );
            committed_newly_flushed = !newly_flushed.is_empty();
        }

        // Publish before swapping heap bundles to mmap so an mmap error cannot leave committed
        // segments unpublished.
        let snapshot: Vec<Arc<QsegSegmentReader>> = state
            .segments
            .iter()
            .map(|s| Arc::clone(&s.reader))
            .collect();
        shard.readers.publish(snapshot);
        // The published readers now serve every id of the segments below, so the version map no
        // longer has to track them.
        let published: HashSet<SegmentUlid> = state.segments.iter().map(|s| s.ulid).collect();
        vmap.retire_published(|ulid| published.contains(&ulid));
        // Deletes that are applied to the published live docs and older than `index.gc_deletes`
        // no longer have to keep their version.
        shard
            .pool
            .prune_deleted(shard.gc_deletes_ms.load(Ordering::Acquire));
        if clear_all_pending {
            state.pending.clear();
            if state.pending.capacity() > PENDING_RETAINED_CAPACITY {
                state.pending.shrink_to(PENDING_RETAINED_CAPACITY);
            }
        } else {
            // Preserve unrefreshed writes that landed after `cut()` while `state` was released,
            // but drop any pending source superseded by a newer sequence number in `vmap`.
            prune_pending_and_shrink(state, &vmap);
        }
        state.last_refresh_at = Instant::now();

        let mut deferred_mmap = Vec::new();
        if committed_newly_flushed && let Some(p) = persistence {
            // Release heap Arc<[u8]> immediately after disk durability and swap to OS mmap.
            if defer_mmap_swap {
                deferred_mmap.reserve(newly_flushed.len());
                for (ulid, _doc_count, bytes, _file_xxh3_128) in newly_flushed {
                    drop(bytes);
                    deferred_mmap.push(ulid);
                }
            } else {
                let mut swapped_mmap = false;
                let mut mmap_err = None;
                for (ulid, _doc_count, bytes, _file_xxh3_128) in newly_flushed {
                    drop(bytes);
                    match p.open_segment_mmap(&shard.name, shard.key, ulid) {
                        Ok(Some(mmap_qseg)) => {
                            match QsegSegmentReader::from_qseg_with_breakers(
                                Arc::clone(&mmap_qseg),
                                state
                                    .segments
                                    .iter()
                                    .find(|s| s.ulid == ulid)
                                    .and_then(|entry| entry.reader.live_docs().cloned()),
                                None,
                                shard.readers.breakers().as_ref(),
                            ) {
                                Ok(reader) => {
                                    state.sink.replace_reader(ulid, mmap_qseg);
                                    if let Some(entry) =
                                        state.segments.iter_mut().find(|s| s.ulid == ulid)
                                    {
                                        entry.reader = Arc::new(reader);
                                        swapped_mmap = true;
                                    }
                                }
                                Err(err) => {
                                    if mmap_err.is_none() {
                                        mmap_err = Some(err);
                                    }
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(err) => {
                            if mmap_err.is_none() {
                                mmap_err = Some(err);
                            }
                        }
                    }
                }
                if swapped_mmap {
                    Self::publish_readers(shard, state);
                }
                if let Some(err) = mmap_err
                    && post_commit_err.is_none()
                {
                    post_commit_err = Some(err);
                }
            }
        }
        Ok((
            !held_back.is_empty()
                || vmap.tombstone_count() > 0
                || shard.pool.has_unflushed_documents(),
            deferred_mmap,
            post_commit_err,
        ))
    }

    /// Applies the outcome of a refresh manifest commit, retiring any previously deferred
    /// segments only after `fsync_dir` made the manifest durable.
    pub(super) fn apply_refresh_commit_outcome(
        shard: &IndexShard,
        state: &mut ShardState,
        p: &dyn NodePersistence,
        outcome: CommitOutcome,
        covered_seq_no: u64,
        persisted_live_docs: &[(SegmentUlid, u64)],
        post_commit_err: &mut Option<QuorixError>,
    ) {
        match outcome {
            CommitOutcome::Committed => {
                state.last_committed_seq_no = Some(covered_seq_no);
                Self::mark_live_docs_persisted(state, persisted_live_docs);
                if let Err(err) = Self::drain_deferred_retire(shard, state, p, &[]) {
                    state.commit_pending = true;
                    if post_commit_err.is_none() {
                        *post_commit_err = Some(err);
                    }
                }
            }
            CommitOutcome::DurableWithMaintenanceError(err) => {
                state.last_committed_seq_no = Some(covered_seq_no);
                Self::mark_live_docs_persisted(state, persisted_live_docs);
                state.commit_pending = true;
                if let Err(retire_err) = Self::drain_deferred_retire(shard, state, p, &[]) {
                    *post_commit_err = Some(retire_err);
                }
                if post_commit_err.is_none() {
                    *post_commit_err = Some(err);
                }
            }
            CommitOutcome::VisibleNotDurable(err) => {
                // Keep `commit_pending` set and do not retire old segments until a later commit
                // completes `fsync_dir`.
                Self::record_visible_live_docs(state, persisted_live_docs);
                state.commit_pending = true;
                if post_commit_err.is_none() {
                    *post_commit_err = Some(err);
                }
            }
        }
    }

    /// Retires `newly_retired` plus any ULIDs previously deferred after a non-durable commit,
    /// skipping any segment still listed in `state.segments`.
    pub(super) fn drain_deferred_retire(
        shard: &IndexShard,
        state: &mut ShardState,
        p: &dyn NodePersistence,
        newly_retired: &[SegmentUlid],
    ) -> QuorixResult<()> {
        if state.deferred_retire.is_empty() && newly_retired.is_empty() {
            return Ok(());
        }
        let mut to_retire = std::mem::take(&mut state.deferred_retire);
        for &ulid in newly_retired {
            if !to_retire.contains(&ulid) {
                to_retire.push(ulid);
            }
        }
        to_retire.retain(|ulid| !state.segments.iter().any(|s| s.ulid == *ulid));
        if to_retire.is_empty() || shard.is_detached() || shard.is_wal_failed() {
            return Ok(());
        }
        p.on_segments_retired(
            &shard.name,
            shard.key,
            shard.persistence_epoch(),
            &to_retire,
        )
    }

    pub(super) fn apply_merge_commit_outcome(
        shard: &IndexShard,
        state: &mut ShardState,
        p: &dyn NodePersistence,
        outcome: CommitOutcome,
        persisted: &[(SegmentUlid, u64)],
        retired_ulids: &[SegmentUlid],
    ) -> QuorixResult<Option<QuorixError>> {
        match outcome {
            CommitOutcome::Committed => {
                Self::mark_live_docs_persisted(state, persisted);
                Self::drain_deferred_retire(shard, state, p, retired_ulids)?;
                Ok(None)
            }
            CommitOutcome::DurableWithMaintenanceError(err) => {
                Self::mark_live_docs_persisted(state, persisted);
                state.commit_pending = true;
                Self::drain_deferred_retire(shard, state, p, retired_ulids)?;
                Ok(Some(err))
            }
            CommitOutcome::VisibleNotDurable(err) => {
                // The old manifest may still win on power loss, so keep all retired segment files
                // on disk until a later commit completes `fsync_dir`.
                Self::record_visible_live_docs(state, persisted);
                state.commit_pending = true;
                for &ulid in retired_ulids {
                    if !state.deferred_retire.contains(&ulid) {
                        state.deferred_retire.push(ulid);
                    }
                }
                Ok(Some(err))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Overwrites that run concurrently with refreshes must never change what a search sees:
    /// the old version stays visible until the new one is published.
    #[test]
    fn overwrites_racing_refreshes_never_change_the_visible_count() {
        const IDS: usize = 200;
        #[cfg(not(miri))]
        const ROUNDS: usize = 25;
        #[cfg(miri)]
        const ROUNDS: usize = 2;
        let engine = small_buffer_engine();
        for i in 0..IDS {
            engine
                .index_doc(
                    "t",
                    Some(&format!("d-{i}")),
                    br#"{"title":"seed","n":0}"#,
                    &WriteOptions::default(),
                )
                .expect("seed");
        }
        engine.refresh_index("t").expect("refresh");
        assert_eq!(count_hits(&engine, "t", r#"{"match_all":{}}"#), IDS as u64);
        let target = engine
            .prepare_bulk_targets("t")
            .expect("target")
            .expect("index exists")
            .into_iter()
            .next()
            .expect("unit 0");

        let writers_left = AtomicUsize::new(2);
        std::thread::scope(|scope| {
            for writer in 0..2usize {
                let engine = &engine;
                let target = &target;
                let writers_left = &writers_left;
                scope.spawn(move || {
                    for round in 0..ROUNDS {
                        let bodies: Vec<Vec<u8>> = (0..IDS)
                            .map(|i| {
                                format!(
                                    r#"{{"title":"round {round} writer {writer} {}","n":{i}}}"#,
                                    "x".repeat(300)
                                )
                                .into_bytes()
                            })
                            .collect();
                        let inputs: Vec<BulkIndexInput<'_>> = bodies
                            .iter()
                            .enumerate()
                            .map(|(i, body)| BulkIndexInput {
                                source: Bytes::copy_from_slice(body),
                                source_str: None,
                                id: Some(Cow::Owned(format!("d-{i}"))),
                                auto_id: None,
                                generated_id: false,
                                create_only: false,
                                if_seq_no: None,
                                if_primary_term: None,
                                version: None,
                                version_type: None,
                                concurrency: ConcurrencyCheck::None,
                            })
                            .collect();
                        let outcomes = engine.bulk_index_documents(target, &inputs, None);
                        assert!(
                            outcomes
                                .iter()
                                .all(|(o, _)| !matches!(o, BulkIndexOutcome::Failed(_)))
                        );
                    }
                    writers_left.fetch_sub(1, Ordering::AcqRel);
                });
            }
            let searcher = scope.spawn(|| {
                while writers_left.load(Ordering::Acquire) > 0 {
                    assert_eq!(
                        count_hits(&engine, "t", r#"{"match_all":{}}"#),
                        IDS as u64,
                        "a search saw a refresh that hid a version before its replacement"
                    );
                }
            });
            while writers_left.load(Ordering::Acquire) > 0 {
                engine.refresh_index("t").expect("refresh");
            }
            searcher.join().expect("searcher");
        });
        engine.refresh_index("t").expect("refresh");
        engine.refresh_index("t").expect("refresh");
        assert_eq!(count_hits(&engine, "t", r#"{"match_all":{}}"#), IDS as u64);
        let shard = engine.shard("t").expect("shard");
        assert_eq!(shard.pool.live_version_map().superseded_len(), 0);
    }

    #[test]
    fn a_failed_refresh_keeps_the_unrefreshed_marks_and_a_clean_one_clears_them() {
        let recorder = CoverageRecorder::new(false);
        let engine = coverage_engine(&recorder);
        engine
            .index_doc("t", Some("a"), br#"{"n":1}"#, &WriteOptions::default())
            .expect("index a");
        let shard = engine.shard("t").expect("shard");
        assert!(shard.has_unrefreshed_writes.load(Ordering::Acquire));
        shard.idle_refresh_pending.store(true, Ordering::Release);

        recorder
            .fail_flushed
            .store(true, std::sync::atomic::Ordering::Relaxed);
        {
            let refresh_guard = shard.lock_refresh();
            let mut state = SingleNodeEngine::lock(&shard);
            SingleNodeEngine::refresh_locked(
                &shard,
                &refresh_guard,
                &mut state,
                engine.persistence.as_deref(),
            )
            .expect_err("the commit fails");
        }
        assert!(shard.has_unrefreshed_writes.load(Ordering::Acquire));
        assert!(shard.idle_refresh_pending.load(Ordering::Acquire));

        recorder
            .fail_flushed
            .store(false, std::sync::atomic::Ordering::Relaxed);
        {
            let refresh_guard = shard.lock_refresh();
            let mut state = SingleNodeEngine::lock(&shard);
            SingleNodeEngine::refresh_locked(
                &shard,
                &refresh_guard,
                &mut state,
                engine.persistence.as_deref(),
            )
            .expect("refresh");
        }
        assert!(!shard.has_unrefreshed_writes.load(Ordering::Acquire));
        assert!(!shard.idle_refresh_pending.load(Ordering::Acquire));
    }

    #[test]
    fn version_map_only_tracks_unpublished_documents() {
        let engine = engine();
        engine
            .create_index(
                "vm",
                br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
            )
            .expect("create");
        let shard = engine.shard("vm").expect("shard");
        let vmap = shard.pool.live_version_map();
        let opts = WriteOptions::default();
        for i in 0..40u32 {
            let source = format!(r#"{{"n":{i}}}"#);
            engine
                .index_doc("vm", Some(&format!("d{i}")), source.as_bytes(), &opts)
                .expect("index");
        }
        assert_eq!(vmap.len(), 40, "unpublished documents are tracked");
        engine.refresh_index("vm").expect("refresh");
        assert_eq!(
            vmap.len(),
            0,
            "published documents are resolved from segments"
        );
        assert_eq!(count_hits(&engine, "vm", r#"{"match_all":{}}"#), 40);

        // Realtime GET resolves version, seq_no and primary term from the segment id table.
        let got = engine
            .get_doc("vm", "d7", true, false)
            .expect("get")
            .expect("d7 exists");
        assert_eq!(got.version, 1);

        // if_seq_no / if_primary_term against a document the map no longer tracks.
        let stale = WriteOptions {
            if_seq_no: Some(got.seq_no + 1_000),
            if_primary_term: Some(got.primary_term),
            ..WriteOptions::default()
        };
        let err = engine
            .index_doc("vm", Some("d7"), br#"{"n":70}"#, &stale)
            .expect_err("stale seq_no");
        assert_eq!(err.status_code(), 409);
        let matching = WriteOptions {
            if_seq_no: Some(got.seq_no),
            if_primary_term: Some(got.primary_term),
            ..WriteOptions::default()
        };
        let updated = engine
            .index_doc("vm", Some("d7"), br#"{"n":70}"#, &matching)
            .expect("matching seq_no");
        assert_eq!((updated.version, updated.result), (2, WriteResult::Updated));
        let create = WriteOptions {
            create_only: true,
            ..WriteOptions::default()
        };
        let err = engine
            .index_doc("vm", Some("d8"), br#"{"n":80}"#, &create)
            .expect_err("create over a published document");
        assert_eq!(err.status_code(), 409);

        // The overwritten copy disappears at the next refresh, leaving exactly one live copy.
        engine.refresh_index("vm").expect("refresh");
        assert_eq!(vmap.len(), 0);
        assert_eq!(count_hits(&engine, "vm", r#"{"match_all":{}}"#), 40);
        assert_eq!(count_hits(&engine, "vm", r#"{"term":{"n":70}}"#), 1);
        assert_eq!(count_hits(&engine, "vm", r#"{"term":{"n":7}}"#), 0);

        // Delete, then re-index before and after a refresh; the tombstone keeps the version.
        let deleted = engine.delete_doc("vm", "d9", &opts).expect("delete");
        assert_eq!((deleted.result, deleted.version), (WriteResult::Deleted, 2));
        let missing = engine.delete_doc("vm", "d9", &opts).expect("second delete");
        assert_eq!(missing.result, WriteResult::NotFound);
        engine.refresh_index("vm").expect("refresh");
        assert_eq!(vmap.len(), 1, "only the delete tombstone is kept");
        assert!(
            engine
                .get_doc("vm", "d9", true, false)
                .expect("get")
                .is_none()
        );
        assert_eq!(count_hits(&engine, "vm", r#"{"match_all":{}}"#), 39);
        let reborn = engine
            .index_doc("vm", Some("d9"), br#"{"n":9}"#, &opts)
            .expect("re-index");
        assert_eq!((reborn.result, reborn.version), (WriteResult::Created, 4));
        engine.refresh_index("vm").expect("refresh");
        assert_eq!(vmap.len(), 0);
        assert_eq!(count_hits(&engine, "vm", r#"{"match_all":{}}"#), 40);

        // A merge relocates the documents; versions and overwrites stay exact afterwards, and
        // the pending tombstone of the overwritten d11 follows its document into the merged
        // segment.
        engine
            .index_doc("vm", Some("d11"), br#"{"n":110}"#, &opts)
            .expect("update before merge");
        engine
            .forcemerge_indices(&["vm".to_owned()], Some(1), false, false)
            .expect("forcemerge");
        assert_eq!(vmap.len(), 1, "the unpublished d11 stays tracked");
        assert_eq!(engine.index_stats("vm").expect("stats").segments_count, 1);
        let merged = engine
            .get_doc("vm", "d7", true, false)
            .expect("get")
            .expect("d7 survives the merge");
        assert_eq!(merged.version, 2);
        let after_merge = WriteOptions {
            if_seq_no: Some(merged.seq_no),
            if_primary_term: Some(merged.primary_term),
            ..WriteOptions::default()
        };
        let again = engine
            .index_doc("vm", Some("d7"), br#"{"n":71}"#, &after_merge)
            .expect("overwrite after merge");
        assert_eq!(again.version, 3);
        engine.refresh_index("vm").expect("refresh");
        assert_eq!(count_hits(&engine, "vm", r#"{"match_all":{}}"#), 40);
        assert_eq!(count_hits(&engine, "vm", r#"{"term":{"n":71}}"#), 1);
        assert_eq!(count_hits(&engine, "vm", r#"{"term":{"n":70}}"#), 0);
        assert_eq!(count_hits(&engine, "vm", r#"{"term":{"n":110}}"#), 1);
        assert_eq!(count_hits(&engine, "vm", r#"{"term":{"n":11}}"#), 0);
        assert_eq!(vmap.len(), 0);
    }

    #[test]
    fn live_docs_with_a_delete_of_a_buffered_overwrite_are_not_persisted() {
        let recorder = CoverageRecorder::new(true);
        let engine = coverage_engine(&recorder);
        let refresh = WriteOptions {
            refresh: RefreshPolicy::Immediate,
            ..WriteOptions::default()
        };
        engine
            .index_doc("t", Some("a"), br#"{"n":1}"#, &refresh)
            .expect("index a");
        engine.delete_doc("t", "a", &refresh).expect("delete a");
        let shard = engine.shard("t").expect("shard");
        {
            // The delete stands for an overwrite whose new document is still buffered.
            let mut state = SingleNodeEngine::lock(&shard);
            let entry = &mut state.segments[0];
            assert!(entry.live_docs_persistable(entry.del_max_seq));
            entry.del_max_seq = i64::MAX;
            assert!(!entry.live_docs_persistable(2));
        }
        engine
            .index_doc("t", Some("b"), br#"{"n":2}"#, &refresh)
            .expect("index b");
        assert!(
            recorder
                .persisted
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty(),
            "the live docs of a delete above the durable floor stay in memory"
        );
        let covered = recorder
            .covered
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        assert_eq!(
            covered.last(),
            Some(&0),
            "the delete must stay replayable from the WAL: {covered:?}"
        );
        {
            let mut state = SingleNodeEngine::lock(&shard);
            state.segments[0].del_max_seq = 1;
        }
        engine
            .index_doc("t", Some("c"), br#"{"n":3}"#, &refresh)
            .expect("index c");
        assert_eq!(
            recorder
                .persisted
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .len(),
            1,
            "persisted once everything the delete depends on is flushed"
        );
        let covered = recorder
            .covered
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        assert_eq!(covered.last(), Some(&3));
    }

    #[test]
    fn delete_only_refreshes_write_a_commit_once_the_interval_passed() {
        let recorder = CoverageRecorder::new(true);
        let engine = coverage_engine(&recorder);
        let refresh = WriteOptions {
            refresh: RefreshPolicy::Immediate,
            ..WriteOptions::default()
        };
        engine
            .index_doc("t", Some("a"), br#"{"n":1}"#, &refresh)
            .expect("index a");
        engine.delete_doc("t", "a", &refresh).expect("delete a");
        assert!(
            recorder
                .persisted
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty(),
            "a delete-only refresh right after a commit writes none"
        );
        let shard = engine.shard("t").expect("shard");
        let refresh_guard = shard.lock_refresh();
        let mut state = SingleNodeEngine::lock(&shard);
        state.last_live_docs_commit = Instant::now()
            .checked_sub(LIVE_DOCS_COMMIT_INTERVAL + Duration::from_secs(1))
            .expect("instant in the past");
        SingleNodeEngine::refresh_locked(
            &shard,
            &refresh_guard,
            &mut state,
            engine.persistence.as_deref(),
        )
        .expect("refresh");
        drop(state);
        drop(refresh_guard);
        assert_eq!(
            recorder
                .persisted
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .len(),
            1,
            "the overdue refresh persisted the delete"
        );
        assert_eq!(
            recorder
                .replaced
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .last(),
            Some(&1),
            "and its commit covers the delete"
        );
    }

    #[test]
    fn a_failed_merge_commit_is_repaired_by_the_next_refresh() {
        let recorder = CoverageRecorder::new(false);
        let engine = coverage_engine(&recorder);
        let refresh = WriteOptions {
            refresh: RefreshPolicy::Immediate,
            ..WriteOptions::default()
        };
        engine
            .index_doc("t", Some("a"), br#"{"n":1}"#, &refresh)
            .expect("index a");
        engine
            .index_doc("t", Some("b"), br#"{"n":2}"#, &refresh)
            .expect("index b");
        let shard = engine.shard("t").expect("shard");
        recorder
            .fail_flushed
            .store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(
            engine
                .forcemerge_shard(&shard, Some(1), false, false)
                .is_err(),
            "the merge commit fails after the in-memory swap"
        );
        assert!(SingleNodeEngine::lock(&shard).commit_pending);
        recorder
            .fail_flushed
            .store(false, std::sync::atomic::Ordering::Relaxed);
        let replaced_before = recorder
            .replaced
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .len();
        let refresh_guard = shard.lock_refresh();
        let mut state = SingleNodeEngine::lock(&shard);
        SingleNodeEngine::refresh_locked(
            &shard,
            &refresh_guard,
            &mut state,
            engine.persistence.as_deref(),
        )
        .expect("refresh");
        assert!(!state.commit_pending);
        drop(state);
        drop(refresh_guard);
        assert_eq!(
            recorder
                .replaced
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .len(),
            replaced_before + 1,
            "the refresh wrote the commit that the merge could not"
        );
    }

    #[test]
    fn covered_seq_no_stops_below_deletes_that_only_live_docs_hold() {
        assert_eq!(SingleNodeEngine::covered_seq_no(7, [i64::MAX, i64::MAX]), 7);
        assert_eq!(SingleNodeEngine::covered_seq_no(7, [i64::MAX, 5]), 4);
        assert_eq!(SingleNodeEngine::covered_seq_no(3, [5]), 3);
        assert_eq!(SingleNodeEngine::covered_seq_no(7, []), 7);
        assert_eq!(
            SingleNodeEngine::covered_seq_no(7, [0]),
            NO_SEQ_NO_COVERAGE,
            "a delete at seq 0 leaves nothing to claim"
        );
        assert_eq!(SingleNodeEngine::covered_seq_no(-1, []), NO_SEQ_NO_COVERAGE);
    }

    #[test]
    fn explicit_flush_commits_manifest_without_new_segments_or_dirty_live_docs() {
        let recorder = CoverageRecorder::new(true);
        let engine = coverage_engine(&recorder);
        engine.create_index("empty-flush", b"{}").expect("create");
        engine.flush_index("empty-flush").expect("flush empty");
        assert!(
            !recorder
                .replaced
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty(),
            "explicit flush on an empty index must write a commit manifest"
        );
        recorder
            .replaced
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        let _ = engine
            .delete_doc("empty-flush", "missing", &WriteOptions::default())
            .expect("delete missing");
        engine
            .flush_index("empty-flush")
            .expect("flush after missing delete");
        assert!(
            !recorder
                .replaced
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty(),
            "explicit flush after a missing delete must write a commit manifest"
        );
    }

    #[test]
    fn unlocked_refresh_drops_stale_pending_source_and_preserves_matching_post_cut_doc() {
        let engine = SingleNodeEngine::new().expect("engine");
        engine
            .index_doc(
                "pending-cut",
                Some("a"),
                br#"{"v":1}"#,
                &WriteOptions::default(),
            )
            .expect("index a v1");
        let shard = engine.shard("pending-cut").expect("shard");
        // Split refresh_with_cut() from finish_refresh_at_cut() to reproduce the unlocked gap.
        let (infos, cut_generation) = shard.pool.refresh_with_cut().expect("cut");

        let v2_res = shard
            .pool
            .index_document(&DwptDocument {
                id: DocumentId::user_provided("a").expect("id a"),
                op_type: DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::new(1),
                fields: &[],
                raw_source: br#"{"v":2}"#,
            })
            .expect("index a v2 into pool");
        let b_res = shard
            .pool
            .index_document(&DwptDocument {
                id: DocumentId::user_provided("b").expect("id b"),
                op_type: DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::new(1),
                fields: &[],
                raw_source: br#"{"v":10}"#,
            })
            .expect("index b into pool");
        {
            let refresh_guard = shard.lock_refresh();
            let mut state = SingleNodeEngine::lock(&shard);
            // Simulate writer "b" finishing its state.pending update before finish_refresh_at_cut,
            // while writer "a" v2 has not updated state.pending yet (still holds v1 source).
            state.pending.insert(
                "b".to_owned(),
                PendingDoc {
                    seq_no: b_res.seq_no.as_i64(),
                    source: Bytes::from_static(br#"{"v":10}"#),
                    routing: None,
                },
            );
            let mut prebuilt = HashMap::new();
            SingleNodeEngine::finish_refresh_at_cut(
                &shard,
                &refresh_guard,
                &mut RefreshState::Held(&mut state),
                engine.persistence.as_deref(),
                false,
                infos,
                cut_generation,
                false,
                &mut prebuilt,
                false,
            )
            .expect("finish refresh");
            assert!(
                !state.pending.contains_key("a"),
                "stale v1 source must not be retained for v2 seq_no {}",
                v2_res.seq_no.as_i64()
            );
            assert!(
                state.pending.contains_key("b"),
                "matching post-cut pending doc must be preserved"
            );
            let read_a = SingleNodeEngine::read_locked(
                &shard,
                &mut state,
                "a",
                true,
                &SecurityContext::unrestricted(),
            )
            .expect("read a")
            .expect("doc a v2 visible from DWPT");
            assert_eq!(read_a.seq_no, v2_res.seq_no.as_i64());
            assert_eq!(
                read_a.source.as_ref(),
                br#"{"v":2}"#,
                "realtime GET must never pair v2 metadata with stale v1 source"
            );
            let read_b = SingleNodeEngine::read_locked(
                &shard,
                &mut state,
                "b",
                true,
                &SecurityContext::unrestricted(),
            )
            .expect("read b")
            .expect("doc b visible");
            assert_eq!(read_b.source.as_ref(), br#"{"v":10}"#);
        }
    }

    #[test]
    fn refresh_units_parallel_rejects_closed_shard_after_poisoned_refresh_lock() {
        let engine = SingleNodeEngine::new().expect("engine");
        engine.enable_multi_shard_for_test("poison-closed");
        engine
            .create_index("poison-closed", br#"{"settings":{"number_of_shards":2}}"#)
            .expect("create");
        let shard0 = engine.shard_unit("poison-closed", 0).expect("shard 0");
        let _ = std::thread::spawn(move || {
            let _guard = shard0.refresh_lock.lock().expect("lock");
            panic!("poison refresh_lock");
        })
        .join();
        engine.close_index("poison-closed").expect("close");
        let err = engine
            .refresh_units_parallel(&[
                ("poison-closed".to_owned(), 0),
                ("poison-closed".to_owned(), 1),
            ])
            .expect_err("closed shard must still be rejected");
        assert!(matches!(err, QuorixError::IndexClosed { .. }), "{err:?}");
    }

    #[test]
    fn refresh_commit_does_not_claim_a_delete_that_only_the_live_docs_hold() {
        let recorder = CoverageRecorder::new(false);
        let engine = coverage_engine(&recorder);
        let refresh = WriteOptions {
            refresh: RefreshPolicy::Immediate,
            ..WriteOptions::default()
        };
        engine
            .index_doc("t", Some("a"), br#"{"n":1}"#, &refresh)
            .expect("index a");
        // The delete (seq 1) hides a document of the committed segment; the live docs are
        // not persisted, so the next commit may not cover it.
        engine.delete_doc("t", "a", &refresh).expect("delete a");
        engine
            .index_doc("t", Some("b"), br#"{"n":2}"#, &refresh)
            .expect("index b");
        let covered = recorder
            .covered
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        assert_eq!(covered.first(), Some(&0), "the first commit covers seq 0");
        assert_eq!(
            covered.last(),
            Some(&0),
            "the commit after the delete must keep the delete replayable: {covered:?}"
        );
    }

    #[test]
    fn refresh_commit_claims_the_overwrite_that_it_applies() {
        for (persists, claim) in [(true, 1), (false, 0)] {
            let recorder = CoverageRecorder::new(persists);
            let engine = coverage_engine(&recorder);
            let refresh = WriteOptions {
                refresh: RefreshPolicy::Immediate,
                ..WriteOptions::default()
            };
            for body in [br#"{"n":1}"#, br#"{"n":2}"#] {
                engine
                    .index_doc("t", Some("a"), body, &refresh)
                    .expect("index a");
            }
            // The overwrite (seq 1) hides the document of the first segment. Only a commit that
            // persists those live docs covers it.
            assert_eq!(
                *recorder.covered.lock().unwrap_or_else(|p| p.into_inner()),
                vec![0, claim],
                "live docs persisted: {persists}"
            );
        }
    }

    #[test]
    fn refresh_commit_claims_a_delete_that_it_persisted() {
        let recorder = CoverageRecorder::new(true);
        let engine = coverage_engine(&recorder);
        let refresh = WriteOptions {
            refresh: RefreshPolicy::Immediate,
            ..WriteOptions::default()
        };
        engine
            .index_doc("t", Some("a"), br#"{"n":1}"#, &refresh)
            .expect("index a");
        engine.delete_doc("t", "a", &refresh).expect("delete a");
        assert!(
            recorder
                .persisted
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty(),
            "a refresh that writes no commit persists nothing"
        );
        engine
            .index_doc("t", Some("b"), br#"{"n":2}"#, &refresh)
            .expect("index b");
        let covered = recorder
            .covered
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        assert_eq!(
            covered,
            vec![0, 2],
            "the commit persisted the delete (seq 1), so it covers it"
        );
        let persisted = recorder
            .persisted
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        assert_eq!(persisted.len(), 1, "one file for the one changed segment");
        assert_eq!(persisted[0].1, 1);
        // Writes without deletes do no live-docs IO.
        engine
            .index_doc("t", Some("c"), br#"{"n":3}"#, &refresh)
            .expect("index c");
        assert_eq!(
            recorder
                .persisted
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .len(),
            1
        );
    }

    #[test]
    fn explicit_flush_commits_deletes_once_and_only_when_they_changed() {
        let recorder = CoverageRecorder::new(true);
        let engine = coverage_engine(&recorder);
        let refresh = WriteOptions {
            refresh: RefreshPolicy::Immediate,
            ..WriteOptions::default()
        };
        engine
            .index_doc("t", Some("a"), br#"{"n":1}"#, &refresh)
            .expect("index a");
        engine.delete_doc("t", "a", &refresh).expect("delete a");
        engine.flush_index("t").expect("flush with a delete");
        assert_eq!(
            recorder
                .replaced
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone(),
            vec![1],
            "the flush commits the delete and claims it"
        );
        engine.flush_index("t").expect("flush without changes");
        assert_eq!(
            recorder
                .replaced
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .len(),
            1,
            "nothing changed: no further commit"
        );
        // A recorder that does not persist live docs never commits for them.
        let plain = CoverageRecorder::new(false);
        let engine = coverage_engine(&plain);
        engine
            .index_doc("t", Some("a"), br#"{"n":1}"#, &refresh)
            .expect("index a");
        engine.delete_doc("t", "a", &refresh).expect("delete a");
        engine.flush_index("t").expect("flush");
        assert!(
            plain
                .replaced
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty()
        );
    }

    #[test]
    fn failed_flush_keeps_docs_visible_to_realtime_reads_and_recovers_on_next_refresh() {
        let p = FaultyPersistence::new(true);
        let engine = faulty_engine(&p);
        engine
            .create_index(
                "a",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        let target = engine
            .prepare_bulk_targets("a")
            .expect("target")
            .expect("index exists")
            .into_iter()
            .next()
            .expect("unit 0");
        let bodies1: Vec<Vec<u8>> = (0..100)
            .map(|k| format!(r#"{{"n":{k}}}"#).into_bytes())
            .collect();
        let inputs1: Vec<BulkIndexInput<'_>> = bodies1
            .iter()
            .enumerate()
            .map(|(k, body)| BulkIndexInput {
                source: Bytes::copy_from_slice(body),
                source_str: None,
                id: Some(Cow::Owned(format!("o{k}"))),
                auto_id: None,
                generated_id: false,
                create_only: false,
                if_seq_no: None,
                if_primary_term: None,
                version: None,
                version_type: None,
                concurrency: ConcurrencyCheck::None,
            })
            .collect();
        let outcomes1 = engine.bulk_index_documents(&target, &inputs1, None);
        assert!(
            outcomes1
                .iter()
                .all(|(o, _)| !matches!(o, BulkIndexOutcome::Failed(_))),
            "initial bulk"
        );
        engine.flush_index("a").expect("initial flush");
        engine.refresh_index("a").expect("initial refresh");
        assert_eq!(count_hits(&engine, "a", r#"{"match_all":{}}"#), 100);

        let bodies2: Vec<Vec<u8>> = (0..100)
            .map(|k| format!(r#"{{"n":{k}}}"#).into_bytes())
            .collect();
        let inputs2: Vec<BulkIndexInput<'_>> = bodies2
            .iter()
            .enumerate()
            .map(|(k, body)| BulkIndexInput {
                source: Bytes::copy_from_slice(body),
                source_str: None,
                id: Some(Cow::Owned(format!("n{k}"))),
                auto_id: None,
                generated_id: false,
                create_only: false,
                if_seq_no: None,
                if_primary_term: None,
                version: None,
                version_type: None,
                concurrency: ConcurrencyCheck::None,
            })
            .collect();
        let outcomes2 = engine.bulk_index_documents(&target, &inputs2, None);
        assert!(
            outcomes2
                .iter()
                .all(|(o, _)| !matches!(o, BulkIndexOutcome::Failed(_))),
            "second bulk"
        );
        for k in 0..10 {
            engine
                .delete_doc("a", &format!("o{k}"), &WriteOptions::default())
                .expect("delete old doc");
        }

        p.state().fail_write_all = true;
        assert!(engine.refresh_index("a").is_err(), "first refresh fails");
        assert!(engine.refresh_index("a").is_err(), "second refresh fails");

        // Realtime reads and version checks must all see the kept buffer and deletes.
        let n5 = engine
            .get_doc("a", "n5", true, false)
            .expect("get n5")
            .expect("n5 visible");
        assert_eq!(n5.source.as_ref(), br#"{"n":5}"#);
        assert!(
            engine
                .get_doc("a", "o5", true, false)
                .expect("get o5")
                .is_none(),
            "deleted o5 must stay gone"
        );
        let tv = engine
            .term_vectors(
                &crate::term_vectors::TermVectorsRequest {
                    index: Some("a".to_owned()),
                    id: Some("n5".to_owned()),
                    realtime: true,
                    ..crate::term_vectors::TermVectorsRequest::default()
                },
                &SecurityContext::unrestricted(),
            )
            .expect("termvectors");
        assert!(tv.found);
        assert!(matches!(
            engine.index_doc(
                "a",
                Some("n5"),
                br#"{"n":999}"#,
                &WriteOptions {
                    create_only: true,
                    ..WriteOptions::default()
                }
            ),
            Err(QuorixError::VersionConflict { .. })
        ));
        let n8 = engine
            .get_doc("a", "n8", true, false)
            .expect("get n8")
            .expect("n8 visible");
        assert!(matches!(
            engine.index_doc(
                "a",
                Some("n8"),
                br#"{"n":999}"#,
                &WriteOptions {
                    if_seq_no: Some(n8.seq_no - 1),
                    if_primary_term: Some(n8.primary_term),
                    ..WriteOptions::default()
                }
            ),
            Err(QuorixError::VersionConflict { .. })
        ));
        engine
            .update_doc(
                "a",
                "n6",
                &UpdateRequest {
                    doc: Some(Bytes::from_static(br#"{"n":600}"#)),
                    ..UpdateRequest::default()
                },
                &WriteOptions::default(),
            )
            .expect("update n6");
        engine
            .delete_doc("a", "n7", &WriteOptions::default())
            .expect("delete n7");
        assert!(
            engine
                .get_doc("a", "n7", true, false)
                .expect("get n7")
                .is_none()
        );

        p.state().fail_write_all = false;
        engine.refresh_index("a").expect("recovery refresh 1");
        engine.refresh_index("a").expect("recovery refresh 2");
        assert_eq!(count_hits(&engine, "a", r#"{"match_all":{}}"#), 189);
        assert_eq!(
            engine
                .get_doc("a", "n6", false, false)
                .expect("get n6")
                .expect("n6 present")
                .source
                .as_ref(),
            br#"{"n":600}"#
        );
        assert!(
            engine
                .get_doc("a", "o5", false, false)
                .expect("o5")
                .is_none()
        );
        assert!(
            engine
                .get_doc("a", "n7", false, false)
                .expect("n7")
                .is_none()
        );
        let last_replaced = *p.state().replaced.last().expect("commit coverage");
        assert!(last_replaced >= 211, "coverage advanced: {last_replaced}");
    }

    // A shard that still replays its log can already be flushed. The replay's deletes must not
    // be undone by the commit that is being written beside it.
    #[test]
    fn a_replay_beside_a_commit_keeps_its_deletes() {
        let p = FaultyPersistence::new(false);
        let engine = faulty_engine(&p);
        let uuid = engine
            .create_index(
                "s",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create")
            .uuid;
        let flushed = WriteOptions::default();
        for version in [br#"{"v":1}"#, br#"{"v":2}"#] {
            engine
                .index_doc("s", Some("a"), version, &flushed)
                .expect("index a");
            engine.flush_index("s").expect("flush");
        }
        // Restored without the live docs, as from a commit that could not write them yet: both
        // versions of the document are live, and the replay has to delete the older one.
        let committed_segments = p.state().committed_segments.clone();
        let bytes = p.state().segments.clone();
        let segments: Vec<(SegmentUlid, std::path::PathBuf, u64, u128)> = committed_segments
            .iter()
            .map(|u| {
                let len = bytes.get(u).map_or(0, |b| b.len() as u64);
                (*u, std::path::PathBuf::from(u.to_string()), len, 0)
            })
            .collect();
        assert_eq!(segments.len(), 2);
        engine
            .restore_unit_from_storage(
                "s",
                ShardKey::whole(uuid),
                segments,
                BTreeMap::new(),
                |path| {
                    let ulid = path.to_string_lossy().parse::<SegmentUlid>().expect("ulid");
                    let bytes = bytes.get(&ulid).cloned().expect("segment bytes");
                    Ok(Arc::new(QsegReader::open_bytes(bytes)?))
                },
            )
            .expect("restore unit");
        let shard = engine.shard("s").expect("shard");

        let (committing, committed) = std::sync::mpsc::channel::<()>();
        let (go_on, released) = std::sync::mpsc::channel::<()>();
        p.state().on_replace = Some(Box::new(move || {
            committing.send(()).expect("the test waits");
            released.recv().expect("released");
        }));
        std::thread::scope(|scope| {
            let flush = scope.spawn(|| engine.flush_index("s"));
            committed.recv().expect("the flush commits");
            let replay = scope.spawn(|| {
                let op = ReplicatedOp {
                    seq_no: 5,
                    primary_term: 1,
                    version: 3,
                    id: "a".to_owned(),
                    kind: OpKind::Delete,
                };
                engine.finish_unit_recovery("s", 0, 1, 1, None, vec![op], false)
            });
            // Until the replay has ended or waits for the flush.
            while !replay.is_finished() && shard.refresh_waiters.load(Ordering::Acquire) == 0 {
                std::thread::yield_now();
            }
            go_on.send(()).expect("the commit waits");
            flush.join().expect("flush thread").expect("flush");
            replay.join().expect("replay thread").expect("replay");
        });
        engine.refresh_index("s").expect("refresh");
        assert_eq!(count_hits(&engine, "s", r#"{"match_all":{}}"#), 0);
    }

    #[test]
    fn refresh_failure_at_each_post_flush_step_preserves_acknowledged_state() {
        let p = FaultyPersistence::new(false);
        let engine = faulty_engine(&p);
        engine
            .create_index(
                "s",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        let imm = WriteOptions {
            refresh: RefreshPolicy::Immediate,
            ..WriteOptions::default()
        };
        engine
            .index_doc("s", Some("a"), br#"{"v":1}"#, &imm)
            .expect("index a");
        engine
            .index_doc("s", Some("b"), br#"{"v":1}"#, &imm)
            .expect("index b");

        let shard = engine.shard("s").expect("shard");
        let seg0 = SingleNodeEngine::lock(&shard).segments[0].ulid;

        // 1. Tombstone apply failure (invalid doc_id) must requeue valid tombstones.
        engine
            .delete_doc("s", "a", &WriteOptions::default())
            .expect("delete a");
        shard
            .pool
            .live_version_map()
            .requeue_tombstones([quorix_index::TombstoneRef {
                segment_ulid: seg0,
                doc_id: u32::MAX,
                seq_no: SeqNo::from_raw(999).expect("seq"),
                nrt_generation: 0,
            }]);
        {
            let refresh_guard = shard.lock_refresh();
            let mut st = SingleNodeEngine::lock(&shard);
            assert!(
                SingleNodeEngine::refresh_locked(
                    &shard,
                    &refresh_guard,
                    &mut st,
                    engine.persistence.as_deref(),
                )
                .is_err()
            );
        }
        // Drain only the bogus tombstone so the valid delete of `a` can be tested cleanly.
        let kept = shard.pool.live_version_map().drain_tombstones();
        let valid: Vec<_> = kept.into_iter().filter(|t| t.doc_id != u32::MAX).collect();
        assert!(!valid.is_empty(), "valid tombstone must have been requeued");
        shard.pool.live_version_map().requeue_tombstones(valid);

        // 2. persist_live_docs failure rolls back segment additions and tombstones.
        engine
            .index_doc("s", Some("c"), br#"{"v":1}"#, &WriteOptions::default())
            .expect("index c");
        p.state().fail_persist_live_docs = true;
        assert!(engine.refresh_index("s").is_err());
        assert_eq!(count_hits(&engine, "s", r#"{"match_all":{}}"#), 2);
        p.state().fail_persist_live_docs = false;

        // 3. on_segments_flushed failure rolls back without double-counting on retry.
        p.state().fail_on_flushed = true;
        assert!(engine.refresh_index("s").is_err());
        assert_eq!(count_hits(&engine, "s", r#"{"match_all":{}}"#), 2);
        p.state().fail_on_flushed = false;

        // 4. open_segment_mmap failure still publishes the already-committed segment.
        p.state().fail_open_mmap = true;
        assert!(engine.refresh_index("s").is_err());
        assert_eq!(
            count_hits(&engine, "s", r#"{"match_all":{}}"#),
            2,
            "b and c must be visible and a deleted even though mmap swap failed"
        );
        p.state().fail_open_mmap = false;

        // 5. on_segments_replaced failure rolls back delete-only commit and retries cleanly.
        engine
            .delete_doc("s", "b", &WriteOptions::default())
            .expect("delete b");
        SingleNodeEngine::lock(&shard).last_live_docs_commit = Instant::now()
            .checked_sub(LIVE_DOCS_COMMIT_INTERVAL + Duration::from_secs(1))
            .expect("past instant");
        p.state().fail_on_replaced = true;
        assert!(engine.refresh_index("s").is_err());
        assert_eq!(count_hits(&engine, "s", r#"{"match_all":{}}"#), 2);
        p.state().fail_on_replaced = false;
        engine.refresh_index("s").expect("final refresh");
        assert_eq!(count_hits(&engine, "s", r#"{"match_all":{}}"#), 1);
        assert!(engine.get_doc("s", "c", false, false).expect("c").is_some());
        assert!(engine.get_doc("s", "a", false, false).expect("a").is_none());
        assert!(engine.get_doc("s", "b", false, false).expect("b").is_none());
    }

    #[test]
    fn post_commit_maintenance_error_keeps_commit_across_merge_and_retries_cleanup() {
        let p = FaultyPersistence::new(false);
        let engine = faulty_engine(&p);
        engine
            .create_index(
                "m",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        engine
            .index_doc("m", Some("a"), br#"{"v":1}"#, &WriteOptions::default())
            .expect("index a");
        p.state().maintenance_err_on_flushed = true;
        assert!(
            engine.refresh_index("m").is_err(),
            "post-commit error is reported"
        );
        let shard = engine.shard("m").expect("shard");
        assert!(
            SingleNodeEngine::lock(&shard).commit_pending,
            "commit_pending stays set so cleanup repeats"
        );
        assert_eq!(
            count_hits(&engine, "m", r#"{"match_all":{}}"#),
            1,
            "committed segment is published"
        );
        let seg_ulid = SingleNodeEngine::lock(&shard).segments[0].ulid;
        assert!(p.state().segments.contains_key(&seg_ulid));
        assert!(p.state().committed_segments.contains(&seg_ulid));

        // Force merge must keep committed segment data intact (never discard as unregistered).
        engine
            .index_doc("m", Some("b"), br#"{"v":2}"#, &WriteOptions::default())
            .expect("index b");
        engine
            .refresh_index("m")
            .expect("second refresh clears pending");
        assert!(!SingleNodeEngine::lock(&shard).commit_pending);
        engine
            .forcemerge_shard(&shard, Some(1), false, false)
            .expect("forcemerge");
        assert_eq!(count_hits(&engine, "m", r#"{"match_all":{}}"#), 2);
    }

    #[test]
    fn failed_flush_on_replica_split_index_and_data_stream_recovers() {
        let p = FaultyPersistence::new(true);
        let engine = faulty_engine(&p);

        // Split index with 2 shards: fail only shard 1.
        engine
            .create_index(
                "sp",
                br#"{"settings":{"number_of_shards":2,"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create split");
        for i in 0..20 {
            engine
                .index_doc(
                    "sp",
                    Some(&format!("id-{i}")),
                    format!(r#"{{"n":{i}}}"#).as_bytes(),
                    &WriteOptions::default(),
                )
                .expect("index split");
        }
        p.state().fail_write_shards.insert(1);
        assert!(engine.refresh_index("sp").is_err());
        for i in 0..20 {
            assert!(
                engine
                    .get_doc("sp", &format!("id-{i}"), true, false)
                    .expect("get")
                    .is_some(),
                "id-{i} must remain visible"
            );
        }
        p.state().fail_write_shards.clear();
        engine.refresh_index("sp").expect("split recovery");
        assert_eq!(count_hits(&engine, "sp", r#"{"match_all":{}}"#), 20);

        // Replica apply + failed refresh + recovery.
        let r_uuid = engine
            .create_index(
                "rep",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"},"mappings":{"properties":{"v":{"type":"long"}}}}"#,
            )
            .expect("create rep")
            .uuid;
        p.state().fail_write_all = true;
        let op = ReplicatedOp {
            seq_no: 0,
            primary_term: 1,
            version: 1,
            id: "r1".to_owned(),
            kind: OpKind::Index {
                source: Bytes::from_static(br#"{"v":42}"#),
                routing: None,
            },
        };
        let rep_err = engine
            .apply_replicated_ops_of(ShardKey::whole(r_uuid), 1, vec![op], true)
            .expect_err("replica refresh must fail");
        assert!(
            rep_err
                .to_string()
                .contains("injected write_segment failure"),
            "unexpected replica error: {rep_err}"
        );
        assert_eq!(
            engine
                .get_doc("rep", "r1", true, false)
                .expect("get r1")
                .expect("r1 visible")
                .source
                .as_ref(),
            br#"{"v":42}"#
        );
        p.state().fail_write_all = false;
        engine.refresh_index("rep").expect("rep recovery");
        assert_eq!(count_hits(&engine, "rep", r#"{"match_all":{}}"#), 1);

        // Data stream failed refresh + recovery.
        engine
            .put_index_template(quorix_common::IndexTemplate {
                name: "ds-fail-tpl".to_owned(),
                index_patterns: vec!["ds-fail*".to_owned()],
                priority: 10,
                composed_of: Vec::new(),
                template: quorix_common::TemplateBody {
                    settings_json: Some(
                        r#"{"number_of_shards":1,"number_of_replicas":0,"refresh_interval":"-1"}"#
                            .to_owned(),
                    ),
                    mappings_json: None,
                    aliases: BTreeMap::new(),
                },
                version: None,
                meta_json: None,
                allow_auto_create: None,
                data_stream: Some(quorix_common::DataStreamSpec::default()),
            })
            .expect("template");
        engine.create_data_stream("ds-fail").expect("create ds");
        p.state().fail_write_all = true;
        let ds_doc = engine
            .index_doc(
                "ds-fail",
                None,
                br#"{"@timestamp":"2026-12-27T12:00:00Z","m":"hi"}"#,
                &WriteOptions::default(),
            )
            .expect("index ds");
        let ds_err = engine
            .refresh_index(&ds_doc.index)
            .expect_err("data stream refresh must fail");
        assert!(
            ds_err
                .to_string()
                .contains("injected write_segment failure"),
            "unexpected ds error: {ds_err}"
        );
        assert!(
            engine
                .get_doc(&ds_doc.index, &ds_doc.id, true, false)
                .expect("get ds doc")
                .is_some()
        );
        p.state().fail_write_all = false;
        engine.refresh_index(&ds_doc.index).expect("ds recovery");
        assert_eq!(count_hits(&engine, &ds_doc.index, r#"{"match_all":{}}"#), 1);
    }

    #[test]
    fn commit_rollback_and_retry_keeps_exact_store_size_bytes() {
        let p = FaultyPersistence::new(false);
        let engine = faulty_engine(&p);
        engine
            .create_index(
                "sz",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        engine
            .index_doc("sz", Some("d0"), br#"{"v":1}"#, &WriteOptions::default())
            .expect("index d0");
        p.state().fail_on_flushed = true;
        assert!(engine.refresh_index("sz").is_err(), "commit fails");
        p.state().fail_on_flushed = false;
        engine.refresh_index("sz").expect("retry succeeds");
        let shard = engine.shard("sz").expect("shard");
        let state = SingleNodeEngine::lock(&shard);
        let expected: u64 = state.segments.iter().map(|s| s.qseg_bytes_len).sum();
        assert!(expected > 0);
        assert_eq!(
            state.store_size_bytes(),
            expected,
            "store_size_bytes must equal registered segment bytes after rollback + retry"
        );
    }

    #[test]
    fn store_size_counts_the_segments_a_failed_refresh_has_written() {
        let p = FaultyPersistence::new(true);
        let engine = faulty_engine(&p);
        engine
            .create_index(
                "part",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        let store_size = || engine.index_stats("part").expect("stats").store_size_bytes;
        let index = |id: &str| {
            engine
                .index_doc("part", Some(id), br#"{"v":1}"#, &WriteOptions::default())
                .expect("index");
        };

        // The buffer of the first refresh is kept, so the second refresh writes two segments.
        index("d0");
        p.state().writes_until_failure = Some(0);
        assert!(
            engine.refresh_index("part").is_err(),
            "no segment is written"
        );
        assert_eq!(store_size(), 0);
        index("d1");
        p.state().writes_until_failure = Some(1);
        assert!(
            engine.refresh_index("part").is_err(),
            "one segment is written"
        );
        assert_eq!(p.state().segments.len(), 1);
        assert_eq!(store_size(), p.bytes_on_disk());

        p.state().writes_until_failure = None;
        engine.refresh_index("part").expect("refresh");
        assert_eq!(p.state().segments.len(), 2);
        assert_eq!(store_size(), p.bytes_on_disk());
        assert_eq!(count_hits(&engine, "part", r#"{"match_all":{}}"#), 2);
    }
}
