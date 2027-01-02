use super::*;

/// The next background merge chosen by the tiered policy.
pub(super) enum PlannedMerge {
    /// Positions in `ShardState::segments`.
    Registered(Vec<usize>),
    /// Flushed segments no refresh has registered yet, in flush order.
    Unregistered(Vec<SegmentUlid>),
}

/// Outcome of a single [`SingleNodeEngine::merge_snapshot_outcome`] call.
pub(super) enum MergeStep {
    Applied,
    /// Unregistered merge was skipped because `FlushedReadersBudget` refused its reservation.
    BudgetRefused,
    Stopped,
}

/// Memory limit of the node, detected once; sizes the background merges.
pub(super) fn merge_memory_limit_bytes() -> u64 {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(quorix_common::detect_memory_limit_bytes)
}

/// Splits `live.len()` segments, given by their live document counts in shard order, into
/// `group_count` runs of consecutive indices with about the same number of live documents. A
/// segment goes to the run that holds the middle of its documents, so the run number never
/// decreases along the shard.
pub(super) fn consecutive_runs(live: &[u64], group_count: usize) -> Vec<Vec<usize>> {
    let len = live.len();
    let group_count = group_count.min(len).max(1);
    let total: u128 = live.iter().map(|&n| u128::from(n)).sum();
    let mut runs: Vec<Vec<usize>> = vec![Vec::new(); group_count];
    let mut seen = 0u128;
    for (idx, &docs) in live.iter().enumerate() {
        let run = if total == 0 {
            idx * group_count / len
        } else {
            let middle_twice = seen * 2 + u128::from(docs);
            usize::try_from(middle_twice * group_count as u128 / (2 * total))
                .unwrap_or(group_count - 1)
                .min(group_count - 1)
        };
        runs[run].push(idx);
        seen += u128::from(docs);
    }
    runs
}

/// Background merges that may run at the same time on the node: one per 2 GiB of memory limit
/// (at least one, at most four), so the merge heap of all shards together stays bounded.
pub(super) fn background_merge_permits() -> usize {
    usize::try_from(merge_memory_limit_bytes() / (2 * 1024 * 1024 * 1024))
        .unwrap_or(4)
        .clamp(1, 4)
}

/// Node-wide limit on concurrent background merges.
pub(super) struct MergePermits {
    pub(super) state: Mutex<MergePermitState>,
    pub(super) released: Condvar,
}

pub(super) struct MergePermitState {
    pub(super) running: usize,
    /// Next waiting position to hand out.
    pub(super) next_ticket: u64,
    /// Waiting position that may claim a slot next: waiters are served in arrival order, so a
    /// shard that merges back to back cannot keep the others waiting.
    pub(super) serving: u64,
    /// Waiting positions whose waiter gave up; `serving` skips them.
    pub(super) abandoned: BTreeSet<u64>,
}

pub(super) static BACKGROUND_MERGES: MergePermits = MergePermits {
    state: Mutex::new(MergePermitState {
        running: 0,
        next_ticket: 0,
        serving: 0,
        abandoned: BTreeSet::new(),
    }),
    released: Condvar::new(),
};

/// A running background merge slot of the node; released on drop.
pub(super) struct MergePermit(&'static MergePermits);

impl MergePermits {
    /// Waits for its turn and until fewer than `limit` background merges run, then claims a slot.
    #[cfg(test)]
    fn acquire(&'static self, limit: usize) -> MergePermit {
        self.acquire_unless(limit, || false)
            .expect("an acquire that never aborts gets a slot")
    }

    /// Like [`Self::acquire`], but gives up its place in the queue and returns `None` as soon as
    /// `abort` returns `true` (checked every few milliseconds while waiting).
    fn acquire_unless(
        &'static self,
        limit: usize,
        abort: impl Fn() -> bool,
    ) -> Option<MergePermit> {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let ticket = state.next_ticket;
        state.next_ticket += 1;
        while state.serving != ticket || state.running >= limit {
            if abort() {
                if state.serving == ticket {
                    Self::advance(&mut state);
                } else {
                    state.abandoned.insert(ticket);
                }
                self.released.notify_all();
                return None;
            }
            state = self
                .released
                .wait_timeout(state, Duration::from_millis(10))
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
        state.running += 1;
        Self::advance(&mut state);
        // The next waiter may fit in a free slot too.
        self.released.notify_all();
        Some(MergePermit(self))
    }

    /// Moves `serving` to the next waiting position that was not abandoned.
    fn advance(state: &mut MergePermitState) {
        state.serving += 1;
        while state.abandoned.remove(&state.serving) {
            state.serving += 1;
        }
    }
}

impl Drop for MergePermit {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(|p| p.into_inner());
        state.running = state.running.saturating_sub(1);
        self.0.released.notify_all();
    }
}

/// Number of merge slots released since process start (background compactions and force merges).
pub(super) static MERGE_SLOT_RELEASES: AtomicU64 = AtomicU64::new(0);

/// Holds a shard's merge slot (`compaction_in_progress`) and releases it on drop.
pub(super) struct MergeExclusion<'a>(&'a AtomicBool);

impl Drop for MergeExclusion<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
        MERGE_SLOT_RELEASES.fetch_add(1, Ordering::AcqRel);
    }
}

impl SingleNodeEngine {
    /// Claims the shard's merge slot, waiting for a running background or force merge to
    /// finish. The slot is released when the returned guard drops.
    pub(super) fn acquire_merge_exclusion(shard: &IndexShard) -> QuorixResult<MergeExclusion<'_>> {
        let deadline = Instant::now() + Self::MERGE_EXCLUSION_WAIT;
        loop {
            if shard
                .compaction_in_progress
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok(MergeExclusion(&shard.compaction_in_progress));
            }
            if Instant::now() >= deadline {
                return Err(internal("timed out waiting for a running segment merge"));
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Claims the shard's merge slot for a force merge without waiting for a background merge
    /// to finish: the running one is cancelled (it stops between terms and blocks and discards
    /// its output) and none starts meanwhile. Another force merge of the shard is waited for.
    pub(super) fn claim_merge_exclusion_from_background(
        shard: &IndexShard,
    ) -> QuorixResult<MergeExclusion<'_>> {
        struct Waiting<'a>(&'a AtomicUsize);
        impl Drop for Waiting<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        // Counted before the running merge is asked to stop, so a background merge that
        // registers its cancel flag later sees the count and gives up on its own.
        shard.force_merges_waiting.fetch_add(1, Ordering::AcqRel);
        let _waiting = Waiting(&shard.force_merges_waiting);
        shard.cancel_running_merge();
        Self::acquire_merge_exclusion(shard)
    }

    /// Longest time a force merge waits for another merge of the same shard to finish.
    pub(super) const MERGE_EXCLUSION_WAIT: Duration = Duration::from_secs(600);

    /// Size-tiered policy that selects background merges (see [`TieredMergePolicy::background`]).
    pub(super) fn background_merge_policy() -> TieredMergePolicy {
        TieredMergePolicy::background_with_max_merged_bytes(
            quorix_index::background_max_merged_segment_bytes(merge_memory_limit_bytes()),
        )
    }

    /// Per-segment sizes and deletes as the merge policy sees them.
    pub(super) fn merge_infos(state: &ShardState) -> Vec<SegmentMergeInfo> {
        state
            .segments
            .iter()
            .map(|seg| SegmentMergeInfo {
                segment_ulid: seg.ulid,
                size_bytes: seg.qseg_bytes_len,
                doc_count: seg.doc_count,
                deleted_count: seg
                    .reader
                    .live_docs()
                    .map_or(0, |ld| ld.deleted_count().min(seg.doc_count)),
            })
            .collect()
    }

    /// Selects the segments of the next background merge, as positions in `state.segments`.
    ///
    /// Segments of similar size are merged once a size tier holds more than its allowance, so a
    /// document is rewritten `O(log n)` times, the segment count stays bounded, and the output
    /// of one merge never exceeds [`quorix_index::BACKGROUND_MAX_MERGED_SEGMENT_BYTES`].
    pub(super) fn plan_background_merge(state: &ShardState) -> QuorixResult<Option<Vec<usize>>> {
        let policy = Self::background_merge_policy();
        if !policy.may_need_merge(state.segments.len()) {
            return Ok(None);
        }
        let infos = Self::merge_infos(state);
        let Some(candidate) = policy.find_background_merge(&infos)? else {
            return Ok(None);
        };
        let mut positions: Vec<usize> = candidate
            .segments
            .iter()
            .filter_map(|ulid| state.segments.iter().position(|s| s.ulid == *ulid))
            .collect();
        positions.sort_unstable();
        Ok((positions.len() >= 2).then_some(positions))
    }

    pub(super) fn refused_merge_key(ulids: &[SegmentUlid]) -> Vec<SegmentUlid> {
        let mut key = ulids.to_vec();
        key.sort_unstable();
        key
    }

    pub(super) fn sync_refused_unregistered(
        state: &mut ShardState,
        budget_gen: u64,
        live_unreg: &[(SegmentUlid, u32, u64)],
    ) {
        if state.refused_budget_gen != budget_gen {
            state.refused_unregistered_merges.clear();
            state.refused_budget_gen = budget_gen;
            return;
        }
        if state.refused_unregistered_merges.is_empty() {
            return;
        }
        let present: HashSet<SegmentUlid> = live_unreg.iter().map(|&(u, _, _)| u).collect();
        state
            .refused_unregistered_merges
            .retain(|key| key.iter().all(|u| present.contains(u)));
    }

    pub(super) fn record_refused_unregistered(
        state: &mut ShardState,
        budget_gen: u64,
        retired: &[SegmentUlid],
    ) {
        if state.refused_budget_gen != budget_gen {
            state.refused_unregistered_merges.clear();
            state.refused_budget_gen = budget_gen;
        }
        if state.refused_unregistered_merges.len() >= MAX_REFUSED_UNREGISTERED_CACHE {
            state.refused_unregistered_merges.clear();
        }
        state
            .refused_unregistered_merges
            .insert(Self::refused_merge_key(retired));
    }

    /// Selects the flushed segments that no refresh has registered yet for the next background
    /// merge, in flush order. Refused candidates are skipped until the budget releases bytes or
    /// its ceiling changes; when a mixed merge does not fit the budget, pure-`flushed` and
    /// pure-untracked subsets are preferred because they need no extra reservation.
    pub(super) fn plan_unregistered_merge(
        state: &ShardState,
        held_after_cut: &HashSet<SegmentUlid>,
        readers: Option<&PublishedReaders>,
        refused: &HashSet<Vec<SegmentUlid>>,
    ) -> QuorixResult<Option<Vec<SegmentUlid>>> {
        let policy = Self::background_merge_policy();
        let flushed = state.sink.unregistered_segments();
        if !policy.may_need_merge(flushed.len()) {
            return Ok(None);
        }
        let flushed_set = readers.map(PublishedReaders::flushed_ulids);
        let on_disk = state.sink.file_store().is_some();
        let fits_and_allowed =
            |group_sizes: &HashMap<SegmentUlid, u64>, selected: &[SegmentUlid]| -> bool {
                if refused.contains(&Self::refused_merge_key(selected)) {
                    return false;
                }
                let (Some(readers), Some(tracked)) = (readers, flushed_set.as_ref()) else {
                    return true;
                };
                if !selected.iter().any(|u| tracked.contains(u)) {
                    return true;
                }
                let est_extra: u64 = selected
                    .iter()
                    .filter(|u| !tracked.contains(u))
                    .map(|u| {
                        if on_disk {
                            NON_FLUSHED_FILE_META_ESTIMATE_BYTES
                        } else {
                            group_sizes
                                .get(u)
                                .copied()
                                .unwrap_or(0)
                                .saturating_add(NON_FLUSHED_HEAP_OVERHEAD_BYTES)
                        }
                    })
                    .fold(0u64, u64::saturating_add);
                readers.budget_can_fit(est_extra)
            };
        let pick_from =
            |group: &[(SegmentUlid, u32, u64)]| -> QuorixResult<Option<Vec<SegmentUlid>>> {
                if !policy.may_need_merge(group.len()) {
                    return Ok(None);
                }
                let group_sizes: HashMap<SegmentUlid, u64> =
                    group.iter().map(|&(u, _, sz)| (u, sz)).collect();
                let infos: Vec<SegmentMergeInfo> = group
                    .iter()
                    .map(|&(segment_ulid, doc_count, size_bytes)| SegmentMergeInfo {
                        segment_ulid,
                        size_bytes,
                        doc_count,
                        deleted_count: 0,
                    })
                    .collect();
                for candidate in policy.find_merges(&infos, &BTreeSet::new())? {
                    if candidate.segments.len() < 2 {
                        continue;
                    }
                    let selected: Vec<SegmentUlid> = group
                        .iter()
                        .map(|&(ulid, _, _)| ulid)
                        .filter(|ulid| candidate.segments.contains(ulid))
                        .collect();
                    if selected.len() >= 2 && fits_and_allowed(&group_sizes, &selected) {
                        return Ok(Some(selected));
                    }
                }
                Ok(None)
            };
        let plan_group =
            |group: &[(SegmentUlid, u32, u64)]| -> QuorixResult<Option<Vec<SegmentUlid>>> {
                if let Some(selected) = pick_from(group)? {
                    return Ok(Some(selected));
                }
                if let Some(tracked) = flushed_set.as_ref() {
                    let (in_flushed, untracked): (Vec<_>, Vec<_>) = group
                        .iter()
                        .copied()
                        .partition(|(ulid, _, _)| tracked.contains(ulid));
                    if !in_flushed.is_empty() && !untracked.is_empty() {
                        if let Some(selected) = pick_from(&in_flushed)? {
                            return Ok(Some(selected));
                        }
                        if let Some(selected) = pick_from(&untracked)? {
                            return Ok(Some(selected));
                        }
                    }
                }
                Ok(None)
            };
        if held_after_cut.is_empty() {
            return plan_group(&flushed);
        }
        let (post, pre): (Vec<_>, Vec<_>) = flushed
            .into_iter()
            .partition(|(ulid, _, _)| held_after_cut.contains(ulid));
        if let Some(selected) = plan_group(&pre)? {
            return Ok(Some(selected));
        }
        plan_group(&post)
    }

    /// The next background merge: registered segments first, then flushed ones that wait for a
    /// refresh.
    pub(super) fn plan_next_merge(
        shard: &IndexShard,
        state: &mut ShardState,
    ) -> QuorixResult<Option<PlannedMerge>> {
        if let Some(positions) = Self::plan_background_merge(state)? {
            return Ok(Some(PlannedMerge::Registered(positions)));
        }
        let live_unreg = state.sink.unregistered_segments();
        Self::sync_refused_unregistered(state, shard.readers.budget_release_gen(), &live_unreg);
        let held = shard.pool.sealed_since_cut_ulids();
        Ok(Self::plan_unregistered_merge(
            state,
            &held,
            Some(&shard.readers),
            &state.refused_unregistered_merges,
        )?
        .map(PlannedMerge::Unregistered))
    }

    /// Whether `state` has a background merge to start (or an unregistered backlog at its cap).
    pub(super) fn background_merge_wanted(state: &ShardState) -> bool {
        if matches!(Self::plan_background_merge(state), Ok(Some(_))) {
            return true;
        }
        if state.sink.unregistered_segments().len() >= MAX_FLUSHED_UNPUBLISHED_SEGMENTS {
            return true;
        }
        matches!(
            Self::plan_unregistered_merge(
                state,
                &HashSet::new(),
                None,
                &state.refused_unregistered_merges,
            ),
            Ok(Some(_))
        )
    }

    pub(super) fn compaction_backoff_ms(failures: u32) -> u64 {
        const BASE_MS: u64 = 1_000;
        const MAX_MS: u64 = 60_000;
        let shift = failures.saturating_sub(1).min(6);
        BASE_MS.saturating_mul(1u64 << shift).min(MAX_MS)
    }

    pub(super) fn record_compaction_failure(shard: &IndexShard, panicked: bool, detail: &str) {
        let failures = shard
            .compaction_failures
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1);
        let pause_ms = Self::compaction_backoff_ms(failures);
        let retry_after = monotonic_ms().saturating_add(pause_ms);
        shard
            .compaction_retry_after_ms
            .store(retry_after, Ordering::Release);
        let event = if panicked {
            "background_compaction_panicked"
        } else {
            "background_compaction_failed"
        };
        eprintln!(
            "level=error component=merge event={event} shard={} failures={failures} retry_in_ms={pause_ms} error={detail}",
            shard.name
        );
    }

    pub(super) fn clear_compaction_failure(shard: &IndexShard) {
        if shard.compaction_failures.swap(0, Ordering::AcqRel) != 0 {
            shard.compaction_retry_after_ms.store(0, Ordering::Release);
        }
    }

    /// Spawns a single background compaction thread for `shard` if one is not already running.
    ///
    /// Must be called **after** `shard.state` is unlocked so segment merges never stall
    /// concurrent `_bulk` or `_search` requests.
    pub(super) fn maybe_spawn_background_compaction(&self, shard: &Arc<IndexShard>) {
        let persistence = self.persistence.clone();
        let shard_for_work = Arc::clone(shard);
        let _ = self.spawn_background_compaction_with(shard, move || {
            Self::run_background_compaction(&shard_for_work, persistence.as_deref())
        });
    }

    pub(super) fn spawn_background_compaction_with<F>(
        &self,
        shard: &Arc<IndexShard>,
        work: F,
    ) -> Option<std::thread::JoinHandle<()>>
    where
        F: FnOnce() -> QuorixResult<()> + Send + 'static,
    {
        if shard.merges_stopped.load(Ordering::Acquire)
            || shard.force_merges_waiting.load(Ordering::Acquire) > 0
        {
            return None;
        }
        let retry_after = shard.compaction_retry_after_ms.load(Ordering::Acquire);
        if retry_after != 0 && monotonic_ms() < retry_after {
            return None;
        }
        if shard
            .compaction_in_progress
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return None;
        }
        struct CompactionGuard(Arc<IndexShard>);
        impl Drop for CompactionGuard {
            fn drop(&mut self) {
                self.0
                    .compaction_in_progress
                    .store(false, Ordering::Release);
                MERGE_SLOT_RELEASES.fetch_add(1, Ordering::AcqRel);
            }
        }

        let shard_clone = Arc::clone(shard);
        let thread_name = format!("quorix-compact-{}", shard.name);
        let spawned = std::thread::Builder::new()
            .name(thread_name)
            .spawn(move || {
                let _guard = CompactionGuard(Arc::clone(&shard_clone));
                let _watch = stats::MergeWatch::begin(&shard_clone);
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)) {
                    Ok(Ok(())) => {}
                    Ok(Err(err)) => {
                        Self::record_compaction_failure(&shard_clone, false, &err.to_string());
                    }
                    Err(payload) => {
                        let msg = payload
                            .downcast_ref::<&str>()
                            .map(|s| (*s).to_owned())
                            .or_else(|| payload.downcast_ref::<String>().cloned())
                            .unwrap_or_else(|| "non-string panic payload".to_owned());
                        Self::record_compaction_failure(&shard_clone, true, &msg);
                    }
                }
            });
        match spawned {
            Ok(handle) => Some(handle),
            Err(err) => {
                shard.compaction_in_progress.store(false, Ordering::Release);
                eprintln!(
                    "quorix: failed to spawn background compaction thread for {}: {err}",
                    shard.name
                );
                None
            }
        }
    }

    /// Runs tiered background segment compaction outside the shard mutex.
    ///
    /// Briefly locks `shard.state` to snapshot merge inputs, executes `compact_segments`
    /// completely lock-free, then re-locks to atomically install the merged segment while
    /// propagating any tombstones added during compaction.
    ///
    /// Each merge registers a cancel flag on the shard. A force merge, the deletion of the index
    /// and the shutdown of the node set it: the merge stops between terms and blocks, its output
    /// is discarded, and no further merge starts while a force merge waits.
    pub(super) fn run_background_compaction(
        shard: &IndexShard,
        persistence: Option<&dyn NodePersistence>,
    ) -> QuorixResult<()> {
        struct RunningMerge<'a>(&'a IndexShard);
        impl Drop for RunningMerge<'_> {
            fn drop(&mut self) {
                *self
                    .0
                    .running_merge_cancel
                    .lock()
                    .unwrap_or_else(|p| p.into_inner()) = None;
            }
        }
        let interrupted = || {
            shard.merges_stopped.load(Ordering::Acquire)
                || shard.force_merges_waiting.load(Ordering::Acquire) > 0
        };
        let mut did_internal_refresh = false;
        loop {
            // Claimed for one merge at a time and before its snapshot, so waiting shards hold no
            // merge inputs and a shard with a steady stream of merges queues behind the others.
            let Some(permit) =
                BACKGROUND_MERGES.acquire_unless(background_merge_permits(), interrupted)
            else {
                break;
            };
            // Registered before the waiting force merges are looked at: a force merge that
            // counts itself first and cancels afterwards either finds this flag or is seen here.
            let cancel = Arc::new(AtomicBool::new(false));
            *shard
                .running_merge_cancel
                .lock()
                .unwrap_or_else(|p| p.into_inner()) = Some(Arc::clone(&cancel));
            let _running = RunningMerge(shard);
            if interrupted() {
                break;
            }
            let mut options = CompactionOptions::default().with_cancel(cancel);
            options.breakers = shard.readers.breakers();
            enum NextAction {
                Merge(MergeSnapshot),
                RefreshBacklog,
                Done,
            }
            let action = {
                let mut state = Self::lock(shard);
                if crate::indices_ops::is_index_closed(&state.metadata) {
                    break;
                }
                options.id_doc_table = state.sink.id_doc_table_enabled();
                match Self::plan_next_merge(shard, &mut state)? {
                    None => {
                        if !did_internal_refresh
                            && state.sink.unregistered_segments().len()
                                >= MAX_FLUSHED_UNPUBLISHED_SEGMENTS
                        {
                            NextAction::RefreshBacklog
                        } else {
                            NextAction::Done
                        }
                    }
                    Some(PlannedMerge::Registered(selected)) => {
                        match Self::snapshot_merge_inputs(shard, &state, &selected)? {
                            Some(snapshot) => NextAction::Merge(snapshot),
                            None => NextAction::Done,
                        }
                    }
                    Some(PlannedMerge::Unregistered(ulids)) => {
                        match Self::snapshot_unregistered_inputs(shard, &state, &ulids)? {
                            Some(snapshot) => NextAction::Merge(snapshot),
                            None => NextAction::Done,
                        }
                    }
                }
            };
            let snapshot = match action {
                NextAction::Done => break,
                NextAction::RefreshBacklog => {
                    did_internal_refresh = true;
                    drop(permit);
                    if let Some(refresh_guard) = shard.try_lock_refresh() {
                        Self::run_refresh_with_guard(shard, &refresh_guard, persistence, false)?;
                        continue;
                    }
                    break;
                }
                NextAction::Merge(snapshot) => snapshot,
            };
            match Self::merge_snapshot_outcome(shard, persistence, snapshot, &options) {
                Ok(MergeStep::Applied) => Self::clear_compaction_failure(shard),
                Ok(MergeStep::BudgetRefused) => {}
                Ok(MergeStep::Stopped) => break,
                Err(QuorixError::TaskCancelled { .. }) => break,
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    /// Splits the segments, in shard order, into `target` runs of consecutive segments with
    /// about the same number of live documents, for forcemerge. Every run keeps the order of its
    /// segments, and the runs keep the order of the shard, so the merged documents stay in
    /// the order they were written in.
    pub(super) fn partition_segment_groups(
        state: &ShardState,
        target: usize,
    ) -> Vec<Vec<SegmentUlid>> {
        let live: Vec<u64> = state
            .segments
            .iter()
            .map(|seg| {
                seg.reader
                    .live_docs()
                    .map_or(u64::from(seg.doc_count), |ld| {
                        u64::from(ld.live_doc_count())
                    })
            })
            .collect();
        consecutive_runs(&live, target)
            .into_iter()
            .map(|run| {
                run.into_iter()
                    .map(|idx| state.segments[idx].ulid)
                    .collect()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn background_compaction_bounds_the_segment_count() {
        let engine = engine();
        engine.create_index("tiers", b"").expect("create");
        for i in 0..40u32 {
            engine
                .index_doc(
                    "tiers",
                    Some(&i.to_string()),
                    format!(r#"{{"n":{i}}}"#).as_bytes(),
                    &WriteOptions::default(),
                )
                .expect("index");
            engine.refresh_index("tiers").expect("refresh");
        }
        let bound = quorix_index::BACKGROUND_SEGMENTS_PER_TIER as u64;
        let deadline = Instant::now() + Duration::from_secs(60);
        let segments = loop {
            let segments = engine.index_stats("tiers").expect("stats").segments_count;
            if segments <= bound || Instant::now() >= deadline {
                break segments;
            }
            std::thread::sleep(Duration::from_millis(25));
        };
        assert!(segments <= bound, "segments {segments} above {bound}");
        assert_eq!(count_hits(&engine, "tiers", r#"{"match_all":{}}"#), 40);
    }

    #[test]
    fn consecutive_runs_keep_the_shard_order_and_balance_the_documents() {
        let runs = consecutive_runs(&[10, 10, 10, 10, 10, 10, 10, 10], 2);
        assert_eq!(runs, vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]);
        // Unequal sizes: no run is out of order and every segment is in exactly one run.
        let live = [3, 90, 5, 7, 6, 4, 80, 2, 1];
        for group_count in 1..=5 {
            let runs = consecutive_runs(&live, group_count);
            let flat: Vec<usize> = runs.iter().flatten().copied().collect();
            assert_eq!(flat, (0..live.len()).collect::<Vec<_>>());
        }
        // One huge segment cannot make a run of its own bigger than the target count.
        let runs = consecutive_runs(&[1000, 1, 1], 2);
        assert_eq!(runs.iter().filter(|r| !r.is_empty()).count(), 2);
        // No live documents at all: spread by position.
        assert_eq!(
            consecutive_runs(&[0, 0, 0, 0], 2),
            vec![vec![0, 1], vec![2, 3]]
        );
        // More runs than segments: one segment per run.
        assert_eq!(consecutive_runs(&[4, 4], 8), vec![vec![0], vec![1]]);
    }

    #[test]
    fn merge_permits_skip_a_waiter_that_gave_up() {
        static PERMITS: MergePermits = MergePermits {
            state: Mutex::new(MergePermitState {
                running: 0,
                next_ticket: 0,
                serving: 0,
                abandoned: BTreeSet::new(),
            }),
            released: Condvar::new(),
        };
        let ticket_count = || {
            PERMITS
                .state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .next_ticket
        };
        let first = PERMITS.acquire(1);
        let give_up = Arc::new(AtomicBool::new(false));
        let quitter = {
            let give_up = Arc::clone(&give_up);
            std::thread::spawn(move || {
                PERMITS
                    .acquire_unless(1, || give_up.load(Ordering::Acquire))
                    .is_none()
            })
        };
        while ticket_count() < 2 {
            std::thread::yield_now();
        }
        let patient = std::thread::spawn(move || {
            let _permit = PERMITS.acquire(1);
        });
        while ticket_count() < 3 {
            std::thread::yield_now();
        }
        give_up.store(true, Ordering::Release);
        assert!(quitter.join().expect("quitter"), "the waiter gave up");
        drop(first);
        patient
            .join()
            .expect("the next waiter is not blocked by the one that left");
        let state = PERMITS.state.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(state.serving, state.next_ticket);
        assert_eq!(state.running, 0);
        assert!(state.abandoned.is_empty());
    }

    #[test]
    fn a_force_merge_cancels_the_running_background_merge_and_blocks_new_ones() {
        let engine = engine();
        engine.create_index("fm_cancel", b"").expect("create");
        let shard = engine.shard("fm_cancel").expect("shard");
        let flag = Arc::new(AtomicBool::new(false));
        *shard
            .running_merge_cancel
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(Arc::clone(&flag));
        // Nothing holds the merge slot, so the claim returns at once and cancels the flag.
        let exclusion = SingleNodeEngine::claim_merge_exclusion_from_background(&shard)
            .expect("claim the slot");
        assert!(
            flag.load(Ordering::Acquire),
            "the running merge was asked to stop"
        );
        assert_eq!(shard.force_merges_waiting.load(Ordering::Acquire), 0);
        drop(exclusion);
        // Deleting the index cancels a merge that runs then and stops all further merges.
        let flag = Arc::new(AtomicBool::new(false));
        *shard
            .running_merge_cancel
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(Arc::clone(&flag));
        engine.delete_index("fm_cancel").expect("delete");
        assert!(flag.load(Ordering::Acquire));
        assert!(shard.merges_stopped.load(Ordering::Acquire));
    }

    #[test]
    fn merge_permits_hand_out_slots_in_arrival_order() {
        static PERMITS: MergePermits = MergePermits {
            state: Mutex::new(MergePermitState {
                running: 0,
                next_ticket: 0,
                serving: 0,
                abandoned: BTreeSet::new(),
            }),
            released: Condvar::new(),
        };
        let first = PERMITS.acquire(1);
        let order = Arc::new(Mutex::new(Vec::new()));
        let waiter = {
            let order = Arc::clone(&order);
            std::thread::spawn(move || {
                let _permit = PERMITS.acquire(1);
                order
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push("waiter");
            })
        };
        // Wait until the waiter has taken its ticket.
        while PERMITS
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .next_ticket
            < 2
        {
            std::thread::yield_now();
        }
        drop(first);
        waiter.join().expect("waiter");
        // The slot that was just released goes to the waiter before a later arrival.
        let _again = PERMITS.acquire(1);
        assert_eq!(*order.lock().unwrap_or_else(|p| p.into_inner()), ["waiter"]);
        let state = PERMITS.state.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(state.serving, state.next_ticket);
        assert_eq!(state.running, 1);
    }

    #[test]
    fn unregistered_merge_of_post_cut_segments_inherits_holdback_and_floor() {
        let p = FaultyPersistence::new(true);
        let store = Arc::new(LocalWalMetadataStore::in_memory(fresh_uuid(), "hb-test"));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("thread pools"));
        let engine = SingleNodeEngine::with_store_and_persistence(
            Arc::clone(&store),
            pools,
            8 * 1024 * 1024,
            Some(Arc::clone(&p) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        let meta = engine
            .create_index(
                "hb",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        let uuid = meta.uuid;
        let imm = WriteOptions {
            refresh: RefreshPolicy::Immediate,
            ..WriteOptions::default()
        };
        engine
            .index_doc("hb", Some("x"), br#"{"v":1}"#, &imm)
            .expect("x v1");
        engine
            .index_doc("hb", Some("y"), br#"{"v":1}"#, &imm)
            .expect("y v1");
        // seq 2 sits before R1's cut and flushes into B1 inside refresh_with_cut().
        engine
            .index_doc("hb", Some("a"), br#"{"v":1}"#, &WriteOptions::default())
            .expect("a");

        let shard = engine.shard("hb").expect("shard");
        let (infos, cut_generation) = shard.pool.refresh_with_cut().expect("cut R1");
        assert_eq!(infos.len(), 1);
        let b1 = infos[0].segment_ulid;

        // Post-cut overwrite x->v2 (seq 3) into B2 and z->v1 (seq 4) into B3.
        engine
            .index_doc("hb", Some("x"), br#"{"v":2}"#, &WriteOptions::default())
            .expect("x v2");
        let b2 = shard
            .pool
            .flush_largest()
            .expect("flush b2")
            .expect("b2 segment")
            .segment_ulid;
        engine
            .index_doc("hb", Some("z"), br#"{"v":1}"#, &WriteOptions::default())
            .expect("z v1");
        let b3 = shard
            .pool
            .flush_largest()
            .expect("flush b3")
            .expect("b3 segment")
            .segment_ulid;

        // Mixing pre-cut B1 with post-cut B2 must be refused without losing either segment.
        let mixed_snap = {
            let state = SingleNodeEngine::lock(&shard);
            SingleNodeEngine::snapshot_unregistered_inputs(&shard, &state, &[b1, b2])
                .expect("snapshot mixed")
                .expect("mixed inputs")
        };
        assert!(
            !SingleNodeEngine::merge_snapshot(
                &shard,
                engine.persistence.as_deref(),
                mixed_snap,
                &CompactionOptions::default(),
            )
            .expect("mixed merge result"),
            "merge mixing pre-cut and post-cut segments must be rejected"
        );

        // Merging post-cut [B2, B3] -> M succeeds and M must inherit holdback + floor 2.
        let post_snap = {
            let state = SingleNodeEngine::lock(&shard);
            SingleNodeEngine::snapshot_unregistered_inputs(&shard, &state, &[b2, b3])
                .expect("snapshot post")
                .expect("post inputs")
        };
        assert!(
            SingleNodeEngine::merge_snapshot(
                &shard,
                engine.persistence.as_deref(),
                post_snap,
                &CompactionOptions::default(),
            )
            .expect("post merge ok"),
            "post-cut merge must succeed"
        );
        let merged_ulid = {
            let state = SingleNodeEngine::lock(&shard);
            state
                .sink
                .unregistered_segments()
                .into_iter()
                .map(|(u, _, _)| u)
                .find(|u| *u != b1)
                .expect("merged unregistered segment M")
        };
        let sealed = shard.pool.sealed_since_cut();
        assert_eq!(
            sealed,
            vec![(merged_ulid, 2)],
            "M must inherit holdback and lowest floor (seq 3 - 1 = 2)"
        );

        // Finish R1: must publish only B1 + S0 (x:v1, y:v1, a) and hold back M completely.
        let mut prebuilt =
            SingleNodeEngine::build_unregistered_readers(&shard, shard.readers.breakers().as_ref())
                .expect("prebuilt");
        let (work_left, _, post_err) = {
            let refresh_guard = shard.lock_refresh();
            let mut state = SingleNodeEngine::lock(&shard);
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
            .expect("finish R1")
        };
        assert!(post_err.is_none());
        assert!(work_left, "held-back M leaves refresh work pending");
        assert_eq!(
            count_hits(&engine, "hb", r#"{"match_all":{}}"#),
            3,
            "search after R1 must show x:v1, y:v1, a with no duplicate x"
        );
        let covered_after_r1 = *p.state().replaced.last().expect("commit after R1");
        assert!(
            covered_after_r1 < 3,
            "commit must stay below post-cut seq 3: {covered_after_r1}"
        );

        // Simulate restart right after R1 from the committed manifest + WAL ops above covered.
        let committed_segs: Vec<(SegmentUlid, Vec<u8>, u128)> = {
            let st = p.state();
            st.committed_segments
                .iter()
                .map(|u| (*u, st.segments.get(u).expect("seg bytes").to_vec(), 0))
                .collect()
        };
        let restart_pools =
            Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("restart pools"));
        let restart_engine = SingleNodeEngine::with_store_and_persistence(
            Arc::clone(&store),
            restart_pools,
            8 * 1024 * 1024,
            None,
        )
        .expect("restart engine");
        restart_engine
            .restore_index_from_disk("hb", uuid, committed_segs)
            .expect("restore");
        restart_engine
            .finish_unit_recovery(
                "hb",
                0,
                i64::try_from(covered_after_r1).expect("i64"),
                1,
                None,
                vec![
                    ReplicatedOp {
                        seq_no: 3,
                        primary_term: 1,
                        version: 2,
                        id: "x".to_owned(),
                        kind: OpKind::Index {
                            source: Bytes::from_static(br#"{"v":2}"#),
                            routing: None,
                        },
                    },
                    ReplicatedOp {
                        seq_no: 4,
                        primary_term: 1,
                        version: 1,
                        id: "z".to_owned(),
                        kind: OpKind::Index {
                            source: Bytes::from_static(br#"{"v":1}"#),
                            routing: None,
                        },
                    },
                ],
                true,
            )
            .expect("finish recovery");
        assert_eq!(
            count_hits(&restart_engine, "hb", r#"{"match_all":{}}"#),
            4,
            "restart right after R1 must show single-version x:v2, y:v1, a, z"
        );
        assert_eq!(
            restart_engine
                .get_doc("hb", "x", false, false)
                .expect("get x")
                .expect("x present")
                .source
                .as_ref(),
            br#"{"v":2}"#
        );

        // Next refresh R2 on the live engine publishes M and deletes x:v1 cleanly.
        engine.refresh_index("hb").expect("R2");
        assert_eq!(count_hits(&engine, "hb", r#"{"match_all":{}}"#), 4);
        assert_eq!(
            engine
                .get_doc("hb", "x", false, false)
                .expect("get x")
                .expect("x present")
                .source
                .as_ref(),
            br#"{"v":2}"#
        );
    }

    #[test]
    fn compaction_failure_backs_off_exponentially_and_resets_on_apply() {
        assert_eq!(SingleNodeEngine::compaction_backoff_ms(1), 1_000);
        assert_eq!(SingleNodeEngine::compaction_backoff_ms(2), 2_000);
        assert_eq!(SingleNodeEngine::compaction_backoff_ms(3), 4_000);
        assert_eq!(SingleNodeEngine::compaction_backoff_ms(6), 32_000);
        assert_eq!(SingleNodeEngine::compaction_backoff_ms(7), 60_000);
        assert_eq!(SingleNodeEngine::compaction_backoff_ms(50), 60_000);

        let engine = engine();
        engine.create_index("bf", b"").expect("create");
        let shard = engine.shard_unit("bf", 0).expect("shard");
        SingleNodeEngine::record_compaction_failure(&shard, true, "simulated panic");
        assert_eq!(shard.compaction_failures.load(Ordering::Acquire), 1);
        assert!(shard.compaction_retry_after_ms.load(Ordering::Acquire) > monotonic_ms());

        // While backed off, spawning must be skipped without claiming the slot.
        engine.maybe_spawn_background_compaction(&shard);
        assert!(!shard.compaction_in_progress.load(Ordering::Acquire));

        SingleNodeEngine::clear_compaction_failure(&shard);
        assert_eq!(shard.compaction_failures.load(Ordering::Acquire), 0);
        assert_eq!(shard.compaction_retry_after_ms.load(Ordering::Acquire), 0);
    }

    #[test]
    fn compaction_panic_releases_slot_and_locks_for_next_merge() {
        let engine = engine();
        engine.create_index("pm", b"").expect("create");
        // No documents yet: a merge that the refreshes start would take the slot of this one.
        let shard = engine.shard_unit("pm", 0).expect("shard");
        let shard_for_panic = Arc::clone(&shard);
        let handle = engine
            .spawn_background_compaction_with(&shard, move || {
                // Hold the same locks a background merge acquires when panicking.
                let _permit = BACKGROUND_MERGES.acquire(background_merge_permits());
                let _cancel_guard = shard_for_panic
                    .running_merge_cancel
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                let _refresh_guard = shard_for_panic.lock_refresh();
                let _state_guard = SingleNodeEngine::lock(&shard_for_panic);
                panic!("simulated panic inside merge hold point");
            })
            .expect("spawned panicked compaction");
        handle.join().expect("catch_unwind kept worker clean");

        assert!(!shard.compaction_in_progress.load(Ordering::Acquire));
        assert_eq!(shard.compaction_failures.load(Ordering::Acquire), 1);
        assert!(shard.compaction_retry_after_ms.load(Ordering::Acquire) > monotonic_ms());

        // Locks poisoned by the panic remain usable through poison recovery.
        assert!(shard.try_lock_refresh().is_some());
        let _state = SingleNodeEngine::lock(&shard);
        drop(_state);
        let _cancel = shard
            .running_merge_cancel
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        drop(_cancel);
        let _permit = BACKGROUND_MERGES.acquire(background_merge_permits());
        drop(_permit);

        for i in 0..40u32 {
            engine
                .index_doc(
                    "pm",
                    Some(&i.to_string()),
                    format!(r#"{{"n":{i}}}"#).as_bytes(),
                    &WriteOptions::default(),
                )
                .expect("index");
            engine.refresh_index("pm").expect("refresh");
        }

        // Once backoff clears, a real second merge on the same shard succeeds and resets failures.
        SingleNodeEngine::clear_compaction_failure(&shard);
        SingleNodeEngine::run_background_compaction(&shard, None).expect("second merge succeeds");
        assert_eq!(shard.compaction_failures.load(Ordering::Acquire), 0);
        assert_eq!(count_hits(&engine, "pm", r#"{"match_all":{}}"#), 40);
    }
}
