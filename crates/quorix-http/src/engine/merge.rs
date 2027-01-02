use super::*;

/// Inputs of one segment merge, captured under the shard lock so the merge can run without it.
pub(super) struct MergeSnapshot {
    pub(super) inputs: Vec<MergeSegmentInput>,
    pub(super) retired_ulids: Vec<SegmentUlid>,
    pub(super) knn_configs: BTreeMap<String, quorix_common::KnnVectorConfig>,
    pub(super) nested_knn_parents: BTreeMap<String, (String, String)>,
    pub(super) index_sort: Option<Arc<quorix_index::IndexSortPlan>>,
    pub(super) file_store: Option<Arc<dyn SegmentFileStore>>,
    /// Lower bound of the sequence numbers of the deletes that reach the sources after the
    /// snapshot: the merged segment carries them in its live docs.
    pub(super) carry_del_floor: i64,
    /// The sources are flushed segments that no refresh had registered when the snapshot was
    /// taken (they are in the sink only).
    pub(super) unregistered: bool,
}

/// A serialised merged segment and the reader opened on it.
pub(super) struct BuiltSegment {
    pub(super) summary: QsegWriteSummary,
    pub(super) qseg: Arc<QsegReader>,
    /// Raw bundle kept only for persistence layers without a [`SegmentFileStore`].
    pub(super) heap_bytes: Option<Arc<[u8]>>,
}

impl SingleNodeEngine {
    /// Stops every merge of the node: running ones are cancelled and discard their output, and
    /// none starts again. Called when the node shuts down.
    pub fn stop_merges(&self) {
        for shard in self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .flatten()
        {
            shard.stop_merges();
        }
    }

    /// Captures the inputs of one merge. Must be called with the shard lock held; the merge
    /// itself then runs without it. Returns `None` when a source segment has no reader.
    pub(super) fn snapshot_merge_inputs(
        shard: &IndexShard,
        state: &ShardState,
        selected_indices: &[usize],
    ) -> QuorixResult<Option<MergeSnapshot>> {
        let mut inputs: Vec<MergeSegmentInput> = Vec::with_capacity(selected_indices.len());
        let mut retired_ulids: Vec<SegmentUlid> = Vec::with_capacity(selected_indices.len());
        for &idx in selected_indices {
            let seg = &state.segments[idx];
            let Some(qseg) = state.sink.reader(seg.ulid) else {
                return Ok(None);
            };
            let live_docs = match seg.reader.live_docs() {
                Some(existing) => (**existing).clone(),
                None => LiveDocs::new_all_live(seg.ulid, seg.doc_count).map_err(internal)?,
            };
            inputs.push(MergeSegmentInput::new(qseg, live_docs)?);
            retired_ulids.push(seg.ulid);
        }
        Ok(Some(MergeSnapshot {
            inputs,
            retired_ulids,
            knn_configs: state.sink.knn_configs(),
            nested_knn_parents: state.sink.nested_knn_parents(),
            index_sort: state.sink.index_sort(),
            file_store: state.sink.file_store(),
            // A delete that reaches a source later is either pending now, still running, or
            // allocated later: all of them are above the settled sequence number.
            carry_del_floor: shard.pool.settled_seq_no().saturating_add(1),
            unregistered: false,
        }))
    }

    /// Captures the inputs of a merge of flushed segments that no refresh has registered yet.
    /// Must be called with the shard lock held. Returns `None` when one of them is gone.
    pub(super) fn snapshot_unregistered_inputs(
        shard: &IndexShard,
        state: &ShardState,
        ulids: &[SegmentUlid],
    ) -> QuorixResult<Option<MergeSnapshot>> {
        let unregistered = state.sink.unregistered_segments();
        let mut inputs: Vec<MergeSegmentInput> = Vec::with_capacity(ulids.len());
        for ulid in ulids {
            let Some(&(_, doc_count, _)) = unregistered.iter().find(|(u, _, _)| u == ulid) else {
                return Ok(None);
            };
            let Some(qseg) = state.sink.reader(*ulid) else {
                return Ok(None);
            };
            let live_docs = LiveDocs::new_all_live(*ulid, doc_count).map_err(internal)?;
            inputs.push(MergeSegmentInput::new(qseg, live_docs)?);
        }
        Ok(Some(MergeSnapshot {
            inputs,
            retired_ulids: ulids.to_vec(),
            knn_configs: state.sink.knn_configs(),
            nested_knn_parents: state.sink.nested_knn_parents(),
            index_sort: state.sink.index_sort(),
            file_store: state.sink.file_store(),
            // Their deletes are pending tombstones that the swap remaps; none reaches a live
            // docs of a source.
            carry_del_floor: shard.pool.settled_seq_no().saturating_add(1),
            unregistered: true,
        }))
    }

    /// Serialises a merged bundle. With a file store the sections stream straight to the
    /// durable file and the reader maps it; otherwise one owned buffer backs the reader, and a
    /// shared copy is kept only when persistence still needs the raw bytes.
    pub(super) fn build_merged_segment(
        writer: QsegWriter,
        file_store: Option<&dyn SegmentFileStore>,
        keep_bytes_for_persistence: bool,
    ) -> QuorixResult<BuiltSegment> {
        if let Some(store) = file_store {
            let (summary, qseg) = store.write_segment(writer)?;
            return Ok(BuiltSegment {
                summary,
                qseg,
                heap_bytes: None,
            });
        }
        let (bytes, summary) = writer.into_bytes().map_err(internal)?;
        if keep_bytes_for_persistence {
            let shared: Arc<[u8]> = Arc::from(bytes);
            let qseg = Arc::new(QsegReader::open_bytes(Arc::clone(&shared))?);
            return Ok(BuiltSegment {
                summary,
                qseg,
                heap_bytes: Some(shared),
            });
        }
        let qseg = Arc::new(QsegReader::open_owned(bytes)?);
        Ok(BuiltSegment {
            summary,
            qseg,
            heap_bytes: None,
        })
    }

    /// Collects the deletes that reached the source segments while the merge ran, remapped to
    /// the merged segment in a single pass. When `collect_durable` is true, also builds the
    /// subset already durable on the source segments (`durable_live_docs`). Must be called with
    /// the shard lock held.
    pub(super) fn propagate_merge_deletes(
        state: &ShardState,
        inputs: &[MergeSegmentInput],
        remap: &quorix_index::DocIdRemap,
        merged: &QsegWriteSummary,
        collect_durable: bool,
    ) -> QuorixResult<(Option<LiveDocs>, Option<LiveDocs>)> {
        let mut full_live: Option<LiveDocs> = None;
        let mut durable_out: Option<LiveDocs> = None;
        for input in inputs {
            let old_ulid = input.qseg.segment_ulid();
            let Some(seg) = state.segments.iter().find(|s| s.ulid == old_ulid) else {
                continue;
            };
            let Some(current_live) = seg.reader.live_docs() else {
                continue;
            };
            if current_live.deleted_count() <= input.live_docs.deleted_count() {
                continue;
            }
            let durable_live = collect_durable
                .then(|| {
                    if seg.del_max_seq <= state.durable_seq_floor {
                        seg.reader.live_docs().map(Arc::as_ref)
                    } else {
                        seg.durable_live_docs()
                    }
                })
                .flatten()
                .filter(|d| d.deleted_count() > input.live_docs.deleted_count());
            for old_doc in 0..input.live_docs.doc_count() {
                if input.live_docs.is_live(old_doc)
                    && current_live.is_deleted(old_doc)
                    && let Some(new_doc) = remap.map(old_ulid, old_doc)
                    && new_doc != quorix_index::DELETED_DOC_ID
                {
                    let ld = match full_live.as_mut() {
                        Some(existing) => existing,
                        None => full_live.insert(
                            LiveDocs::new_all_live(merged.segment_ulid, merged.doc_count)
                                .map_err(internal)?,
                        ),
                    };
                    ld.delete(new_doc).map_err(internal)?;
                    if durable_live.is_some_and(|d| d.is_deleted(old_doc)) {
                        let dld = match durable_out.as_mut() {
                            Some(existing) => existing,
                            None => durable_out.insert(
                                LiveDocs::new_all_live(merged.segment_ulid, merged.doc_count)
                                    .map_err(internal)?,
                            ),
                        };
                        dld.delete(new_doc).map_err(internal)?;
                    }
                }
            }
        }
        if let Some(ref mut ld) = full_live {
            ld.advance_del_gen().map_err(internal)?;
        }
        if let Some(ref mut ld) = durable_out {
            ld.advance_del_gen().map_err(internal)?;
        }
        Ok((full_live, durable_out))
    }

    /// Merges the snapshotted segments into one without holding the shard lock, then takes the
    /// lock only to swap the merged segment in.
    ///
    /// Deletes and updates that land while the merge runs are applied at the swap: deletes that
    /// reached the source segments are remapped onto the merged segment, and the version map
    /// moves its pending tombstones and its entries located in the sources to the merged
    /// segment while all of its stripes are locked. Returns `false` when a source segment
    /// disappeared in the meantime or the merge was cancelled; nothing is changed in that case
    /// and a written output file is removed.
    ///
    /// A merge of flushed segments that no refresh had registered when the snapshot was taken
    /// (see [`Self::snapshot_unregistered_inputs`]) replaces them in the sink, where the next
    /// refresh registers the result, unless a refresh registered them meanwhile: the swap then
    /// follows the registered path.
    ///
    /// The caller must hold the shard's merge exclusion so no other merge touches the sources.
    pub(super) fn merge_snapshot(
        shard: &IndexShard,
        persistence: Option<&dyn NodePersistence>,
        snapshot: MergeSnapshot,
        options: &CompactionOptions,
    ) -> QuorixResult<bool> {
        Ok(matches!(
            Self::merge_snapshot_outcome(shard, persistence, snapshot, options)?,
            MergeStep::Applied
        ))
    }

    pub(super) fn merge_snapshot_outcome(
        shard: &IndexShard,
        persistence: Option<&dyn NodePersistence>,
        snapshot: MergeSnapshot,
        options: &CompactionOptions,
    ) -> QuorixResult<MergeStep> {
        let MergeSnapshot {
            inputs,
            retired_ulids,
            knn_configs,
            nested_knn_parents,
            index_sort,
            file_store,
            carry_del_floor,
            unregistered,
        } = snapshot;
        // Reserve estimated extra budget bytes for mixed unregistered merges before running
        // `compact_segments`, so a budget refusal spends zero compaction CPU or disk I/O.
        let mut pending_flushed = if unregistered {
            match shard
                .readers
                .try_reserve_unregistered_estimate(&retired_ulids, &inputs)
            {
                Some(pending) => Some(pending),
                None => {
                    let mut state = Self::lock(shard);
                    Self::record_refused_unregistered(
                        &mut state,
                        shard.readers.budget_release_gen(),
                        &retired_ulids,
                    );
                    return Ok(MergeStep::BudgetRefused);
                }
            }
        } else {
            None
        };
        let output_ulid = fresh_segment_ulid();
        let mut owned_options;
        let effective_options = match file_store.as_deref().and_then(SegmentFileStore::spill_dir) {
            Some(dir) if options.spill_dir.is_none() => {
                owned_options = options.clone();
                owned_options.spill_dir = Some(dir.to_path_buf());
                &owned_options
            }
            _ => options,
        };
        let result = match &index_sort {
            Some(plan) => {
                let keys = inputs
                    .iter()
                    .map(|input| quorix_index::sort_keys_from_qseg(&input.qseg, plan))
                    .collect::<QuorixResult<Vec<_>>>()?;
                quorix_index::compact_segments_sorted(
                    &inputs,
                    output_ulid,
                    &plan.spec,
                    &keys,
                    effective_options,
                )?
            }
            None => quorix_index::compact_segments(&inputs, output_ulid, effective_options)?,
        };
        // Release mimalloc pages freed during compaction immediately even under continuous load.
        quorix_common::memory_trim::collect_now();
        let vmap = shard.pool.live_version_map();

        match result {
            CompactionResult::AllDeleted { .. } => {
                if options.is_cancelled() || shard.merges_stopped.load(Ordering::Acquire) {
                    return Ok(MergeStep::Stopped);
                }
                // The commit is written without the state lock: the refresh lock keeps a refresh
                // from changing the segment set or writing a commit meanwhile. A replay holds it
                // while it has deletes of segments queued.
                let _commit_order = shard.lock_refresh();
                let mut state = Self::lock(shard);
                if options.is_cancelled()
                    || shard.merges_stopped.load(Ordering::Acquire)
                    || shard.is_detached()
                    || shard.is_wal_failed()
                {
                    return Ok(MergeStep::Stopped);
                }
                if !retired_ulids
                    .iter()
                    .all(|ulid| state.segments.iter().any(|s| s.ulid == *ulid))
                {
                    return Ok(MergeStep::Stopped);
                }
                state.segments.retain(|s| !retired_ulids.contains(&s.ulid));
                state.sink.retire_segments(&retired_ulids);
                for ulid in &retired_ulids {
                    state.registered_flushes.remove(ulid);
                }
                {
                    // Every document of the retired segments was deleted; their pending
                    // tombstones are moot.
                    let mut swap = vmap.begin_segment_swap();
                    swap.remap_tombstones(&retired_ulids, |_, _| None);
                    Self::publish_readers(shard, &state);
                    shard.readers.remove_flushed(&retired_ulids);
                }
                if let Some(p) = persistence {
                    let active_segments: Vec<(SegmentUlid, u32, u64, u128)> = state
                        .segments
                        .iter()
                        .map(|s| (s.ulid, s.doc_count, s.qseg_bytes_len, s.file_xxh3_128))
                        .collect();
                    // The merge commit does not advance the coverage, but it persists the live
                    // docs that changed, so the next refresh commit no longer holds back for them.
                    // The segment set above is already swapped: a failure below leaves the next
                    // refresh to write the commit.
                    state.commit_pending = true;
                    let segments = state.segments.clone();
                    let durable_seq_floor = state.durable_seq_floor;
                    drop(state);
                    let persisted =
                        Self::persist_dirty_live_docs(shard, &segments, p, durable_seq_floor)?;
                    let outcome = p.on_segments_merged_for_epoch(
                        &shard.name,
                        shard.key,
                        shard.persistence_epoch(),
                        &active_segments,
                        shard.repl.term(),
                    )?;
                    let mut state = Self::lock(shard);
                    let post_commit_err = Self::apply_merge_commit_outcome(
                        shard,
                        &mut state,
                        p,
                        outcome,
                        &persisted,
                        &retired_ulids,
                    )?;
                    Self::publish_readers(shard, &state);
                    if let Some(err) = post_commit_err {
                        return Err(err);
                    }
                    return Ok(MergeStep::Applied);
                }
                Self::publish_readers(shard, &state);
                Ok(MergeStep::Applied)
            }
            CompactionResult::Merged {
                mut writer, remap, ..
            } => {
                // Building the output writes the whole file; a cancelled merge skips that work.
                if options.is_cancelled() {
                    return Ok(MergeStep::Stopped);
                }
                if !knn_configs.is_empty() {
                    let cancel_flag = options
                        .cancel
                        .as_deref()
                        .unwrap_or(shard.merges_stopped.as_ref());
                    let (hnsw_budget, max_threads, _) =
                        Self::lock(shard).sink.hnsw_build_controls();
                    match crate::segment_sink::add_merged_vectors_section(
                        &mut writer,
                        &inputs,
                        &remap,
                        &knn_configs,
                        &nested_knn_parents,
                        hnsw_budget.as_deref(),
                        max_threads,
                        Some(cancel_flag),
                    ) {
                        Ok(()) => {}
                        Err(QuorixError::TaskCancelled { .. }) => return Ok(MergeStep::Stopped),
                        Err(e) => return Err(e),
                    }
                }
                let built = match Self::build_merged_segment(
                    writer,
                    file_store.as_deref(),
                    persistence.is_some(),
                ) {
                    Ok(built) => {
                        quorix_common::memory_trim::collect_now();
                        built
                    }
                    Err(_)
                        if options.is_cancelled()
                            || shard.merges_stopped.load(Ordering::Acquire) =>
                    {
                        quorix_common::memory_trim::collect_now();
                        return Ok(MergeStep::Stopped);
                    }
                    Err(err) => {
                        quorix_common::memory_trim::collect_now();
                        return Err(err);
                    }
                };
                let BuiltSegment {
                    summary,
                    qseg,
                    heap_bytes,
                } = built;
                let on_disk = file_store.is_some();
                let discard_output = || {
                    if let Some(store) = file_store.as_deref() {
                        store.discard_segment(summary.segment_ulid);
                    }
                };
                if options.is_cancelled() || shard.merges_stopped.load(Ordering::Acquire) {
                    discard_output();
                    return Ok(MergeStep::Stopped);
                }
                let breakers = shard.readers.breakers();
                // Build and validate the merged reader outside `shard.state` so searches and
                // refreshes do not wait behind section verification (also updates `flushed` for
                // unregistered merges).
                let base_reader = match QsegSegmentReader::from_qseg_with_breakers(
                    Arc::clone(&qseg),
                    None,
                    None,
                    breakers.as_ref(),
                ) {
                    Ok(reader) => Some(reader),
                    Err(err) => {
                        discard_output();
                        return Err(err);
                    }
                };

                // The commit is written without the state lock: the refresh lock keeps a refresh
                // from changing the segment set or writing a commit meanwhile. A replay holds it
                // while it has deletes of segments queued.
                let _commit_order = shard.lock_refresh();
                let mut state = Self::lock(shard);
                if options.is_cancelled()
                    || shard.merges_stopped.load(Ordering::Acquire)
                    || shard.is_detached()
                    || shard.is_wal_failed()
                {
                    drop(state);
                    discard_output();
                    return Ok(MergeStep::Stopped);
                }
                if !retired_ulids
                    .iter()
                    .all(|ulid| state.segments.iter().any(|s| s.ulid == *ulid))
                {
                    if unregistered {
                        if shard.pool.mixes_sealed_since_cut(&retired_ulids) {
                            drop(state);
                            discard_output();
                            return Ok(MergeStep::Stopped);
                        }
                        let covered =
                            match (base_reader.as_ref(), pending_flushed.as_mut()) {
                                (Some(reader), Some(pending)) => shard
                                    .readers
                                    .ensure_reserve_covers(&retired_ulids, reader, pending),
                                (Some(reader), None) => {
                                    pending_flushed =
                                        shard.readers.try_reserve_replace(&retired_ulids, reader);
                                    pending_flushed.is_some()
                                }
                                (None, _) => false,
                            };
                        if !covered {
                            #[cfg(test)]
                            {
                                state.discarded_unregistered_merges =
                                    state.discarded_unregistered_merges.saturating_add(1);
                            }
                            Self::record_refused_unregistered(
                                &mut state,
                                shard.readers.budget_release_gen(),
                                &retired_ulids,
                            );
                            drop(state);
                            drop(pending_flushed);
                            discard_output();
                            return Ok(MergeStep::BudgetRefused);
                        }
                        let pending = pending_flushed.take();
                        if state.sink.replace_unregistered(
                            &retired_ulids,
                            summary.segment_ulid,
                            Arc::clone(&qseg),
                            (summary.file_len, summary.file_xxh3_128),
                            heap_bytes.clone(),
                        ) {
                            // Inherit post-cut holdback and lowest floor so the running refresh
                            // does not publish post-cut documents before their tombstones.
                            shard
                                .pool
                                .replace_sealed_since_cut(&retired_ulids, summary.segment_ulid);
                            Self::relocate_merged_documents(
                                &vmap,
                                &retired_ulids,
                                &remap,
                                summary.segment_ulid,
                                None,
                                || {
                                    if let (Some(reader), Some(pending)) = (base_reader, pending) {
                                        shard.readers.commit_replace_flushed(
                                            &retired_ulids,
                                            Arc::new(reader),
                                            pending,
                                        );
                                    }
                                },
                            );
                            // The sources never reached a commit: their files are only pinned.
                            if let Some(store) = file_store.as_deref() {
                                for ulid in &retired_ulids {
                                    store.discard_segment(*ulid);
                                }
                            }
                            return Ok(MergeStep::Applied);
                        }
                    }
                    drop(state);
                    discard_output();
                    return Ok(MergeStep::Stopped);
                }

                // The carried deletes are the ones the sources absorbed (and the ones that reach
                // the merged segment later raise it again).
                let merged_del_max_seq = state
                    .segments
                    .iter()
                    .filter(|s| retired_ulids.contains(&s.ulid))
                    .map(|s| s.del_max_seq)
                    .max()
                    .unwrap_or(i64::MIN);
                let persists_live = persistence.is_some_and(NodePersistence::persists_live_docs);
                let collect_durable = persists_live && merged_del_max_seq > state.durable_seq_floor;
                let (merged_live, durable_carried) = match Self::propagate_merge_deletes(
                    &state,
                    &inputs,
                    &remap,
                    &summary,
                    collect_durable,
                ) {
                    Ok(pair) => pair,
                    Err(err) => {
                        drop(state);
                        discard_output();
                        return Err(err);
                    }
                };
                let mut merged_live_arc = merged_live.map(Arc::new);
                let mut persisted_carried_live: Option<Arc<LiveDocs>> = None;
                let mut all_carried_durable = false;
                if let Some(ref full_arc) = merged_live_arc
                    && persists_live
                {
                    if merged_del_max_seq <= state.durable_seq_floor {
                        persisted_carried_live = Some(Arc::clone(full_arc));
                        all_carried_durable = true;
                    } else if let Some(durable) = durable_carried {
                        // Newer dirty deletes cannot be persisted yet, but deletes that were
                        // already durable on the retired sources must still be written to the
                        // merged segment's `.del` file before the commit replaces them.
                        if durable.deleted_count() >= full_arc.deleted_count() {
                            let durable_arc = Arc::new(durable);
                            persisted_carried_live = Some(Arc::clone(&durable_arc));
                            merged_live_arc = Some(durable_arc);
                            all_carried_durable = true;
                        } else {
                            let mut full = (**full_arc).clone();
                            if let Err(err) = full.advance_del_gen().map_err(internal) {
                                drop(state);
                                discard_output();
                                return Err(err);
                            }
                            persisted_carried_live = Some(Arc::new(durable));
                            merged_live_arc = Some(Arc::new(full));
                        }
                    }
                }
                let new_reader = match base_reader {
                    Some(base) => match base.try_with_live_docs(merged_live_arc.clone()) {
                        Ok(reader) => Arc::new(reader),
                        Err(err) => {
                            drop(state);
                            discard_output();
                            return Err(err);
                        }
                    },
                    None => match QsegSegmentReader::from_qseg_with_breakers(
                        Arc::clone(&qseg),
                        merged_live_arc.clone(),
                        None,
                        breakers.as_ref(),
                    ) {
                        Ok(reader) => Arc::new(reader),
                        Err(err) => {
                            drop(state);
                            discard_output();
                            return Err(err);
                        }
                    },
                };

                // The merged segment takes the place of the first source: the segment order is
                // the order of the documents, which a later merge keeps (locality compresses).
                let slot = state
                    .segments
                    .iter()
                    .position(|s| retired_ulids.contains(&s.ulid))
                    .unwrap_or(state.segments.len());

                // For persistence layers without a `SegmentFileStore`, write the merged `.qseg`
                // and manifest BEFORE swapping `state.segments` so a failed write leaves memory
                // pointing strictly at segments that exist on disk.
                struct PrePersistedMerge {
                    persisted: Vec<(SegmentUlid, u64)>,
                    outcome: CommitOutcome,
                }
                let mut pre_persisted: Option<PrePersistedMerge> = None;
                if !on_disk
                    && let Some(p) = persistence
                    && let Some(ref shared_bytes) = heap_bytes
                {
                    let mut active_segments: Vec<(SegmentUlid, u32, u64, u128)> =
                        Vec::with_capacity(
                            state.segments.len().saturating_sub(retired_ulids.len()) + 1,
                        );
                    let mut inserted = false;
                    for s in &state.segments {
                        if retired_ulids.contains(&s.ulid) {
                            if !inserted {
                                active_segments.push((
                                    summary.segment_ulid,
                                    summary.doc_count,
                                    summary.file_len,
                                    summary.file_xxh3_128,
                                ));
                                inserted = true;
                            }
                        } else {
                            active_segments.push((
                                s.ulid,
                                s.doc_count,
                                s.qseg_bytes_len,
                                s.file_xxh3_128,
                            ));
                        }
                    }
                    if !inserted {
                        active_segments.push((
                            summary.segment_ulid,
                            summary.doc_count,
                            summary.file_len,
                            summary.file_xxh3_128,
                        ));
                    }
                    state.commit_pending = true;
                    let mut persisted = Self::persist_dirty_live_docs(
                        shard,
                        &state.segments,
                        p,
                        state.durable_seq_floor,
                    )?;
                    // The merged segment is not in `state.segments` yet, so persist its carried
                    // deletes before the manifest references it; otherwise a crash right after the
                    // merge commit resurrects those deleted documents.
                    if p.persists_live_docs()
                        && let Some(ref live) = persisted_carried_live
                    {
                        p.persist_live_docs_for_epoch(
                            &shard.name,
                            shard.key,
                            shard.persistence_epoch(),
                            &[Arc::clone(live)],
                        )?;
                        persisted.push((summary.segment_ulid, live.del_gen()));
                    }
                    let outcome = p.on_merged_segment_flushed_for_epoch(
                        &shard.name,
                        shard.key,
                        shard.persistence_epoch(),
                        summary.segment_ulid,
                        summary.doc_count,
                        shared_bytes,
                        summary.file_xxh3_128,
                        &active_segments,
                        shard.repl.term(),
                    )?;
                    pre_persisted = Some(PrePersistedMerge { persisted, outcome });
                }

                state
                    .sink
                    .register_merged_segment(summary.segment_ulid, Arc::clone(&qseg));
                state.segments.retain(|s| !retired_ulids.contains(&s.ulid));
                let slot = slot.min(state.segments.len());
                let clear_carried_seq =
                    all_carried_durable && merged_del_max_seq > state.durable_seq_floor;
                state.segments.insert(
                    slot,
                    SegmentEntry {
                        ulid: summary.segment_ulid,
                        reader: new_reader,
                        doc_count: summary.doc_count,
                        qseg_bytes_len: summary.file_len,
                        file_xxh3_128: summary.file_xxh3_128,
                        // The merge dropped every delete it saw; only the carried ones remain.
                        del_floor: if merged_live_arc.is_none() || clear_carried_seq {
                            i64::MAX
                        } else {
                            carry_del_floor
                        },
                        del_max_seq: if clear_carried_seq {
                            i64::MIN
                        } else {
                            merged_del_max_seq
                        },
                        persisted_del_gen: 0,
                        persisted_live_docs: persists_live
                            .then_some(persisted_carried_live.clone())
                            .flatten(),
                    },
                );
                state.sink.retire_segments(&retired_ulids);
                for ulid in &retired_ulids {
                    state.registered_flushes.remove(ulid);
                }
                state.registered_flushes.insert(summary.segment_ulid);

                // Hand the tombstones and entries that name a retired segment over to the merged
                // one and publish the new segment set while no writer can hold a stale location.
                Self::relocate_merged_documents(
                    &vmap,
                    &retired_ulids,
                    &remap,
                    summary.segment_ulid,
                    merged_live_arc.as_deref(),
                    || {
                        Self::publish_readers(shard, &state);
                        // Also drop retired ULIDs from `flushed` inside the swap in case a
                        // previous refresh put them in `state.segments` without publishing them.
                        shard.readers.remove_flushed(&retired_ulids);
                    },
                );

                let mut needs_mmap_swap = false;
                let mut post_commit_err: Option<QuorixError> = None;
                if let Some(pre) = pre_persisted {
                    if let Some(p) = persistence {
                        post_commit_err = Self::apply_merge_commit_outcome(
                            shard,
                            &mut state,
                            p,
                            pre.outcome,
                            &pre.persisted,
                            &retired_ulids,
                        )?;
                    }
                    drop(heap_bytes);
                    needs_mmap_swap = true;
                } else if let Some(p) = persistence {
                    let active_segments: Vec<(SegmentUlid, u32, u64, u128)> = state
                        .segments
                        .iter()
                        .map(|s| (s.ulid, s.doc_count, s.qseg_bytes_len, s.file_xxh3_128))
                        .collect();
                    // The merge commit does not advance the coverage, but it persists the live
                    // docs that changed (the merged segment carries the deletes that arrived
                    // while the merge ran), so the next refresh commit does not hold back for them.
                    // The segment set above is already swapped: a failure below leaves the next
                    // refresh to write the commit.
                    state.commit_pending = true;
                    let segments = state.segments.clone();
                    let durable_seq_floor = state.durable_seq_floor;
                    if on_disk {
                        // The merged file is already durable and mapped; only the manifest
                        // that references it is left.
                        drop(state);
                        let persisted =
                            Self::persist_dirty_live_docs(shard, &segments, p, durable_seq_floor)?;
                        let outcome = p.on_segments_merged_for_epoch(
                            &shard.name,
                            shard.key,
                            shard.persistence_epoch(),
                            &active_segments,
                            shard.repl.term(),
                        )?;
                        state = Self::lock(shard);
                        post_commit_err = Self::apply_merge_commit_outcome(
                            shard,
                            &mut state,
                            p,
                            outcome,
                            &persisted,
                            &retired_ulids,
                        )?;
                    } else {
                        Self::persist_dirty_live_docs(shard, &segments, p, durable_seq_floor)?;
                        Self::drain_deferred_retire(shard, &mut state, p, &retired_ulids)?;
                    }
                }
                Self::publish_readers(shard, &state);
                drop(state);
                if needs_mmap_swap && let Some(p) = persistence {
                    Self::swap_segments_to_mmap(
                        shard,
                        p,
                        &[summary.segment_ulid],
                        breakers.as_ref(),
                    )?;
                }
                if let Some(err) = post_commit_err {
                    return Err(err);
                }
                Ok(MergeStep::Applied)
            }
        }
    }

    /// Hands the version map's pending tombstones and its entries located in `retired` over to
    /// the merged segment `merged_ulid`, while every stripe of the map is locked so no writer
    /// can hold a stale location. `while_locked` runs before the stripes are released.
    pub(super) fn relocate_merged_documents(
        vmap: &quorix_index::LiveVersionMap,
        retired: &[SegmentUlid],
        remap: &quorix_index::DocIdRemap,
        merged_ulid: SegmentUlid,
        merged_live: Option<&LiveDocs>,
        while_locked: impl FnOnce(),
    ) {
        let mut swap = vmap.begin_segment_swap();
        swap.remap_tombstones(retired, |ulid, doc| {
            remap
                .map(ulid, doc)
                .filter(|new_doc| *new_doc != quorix_index::DELETED_DOC_ID)
                .map(|new_doc| (merged_ulid, new_doc))
        });
        swap.relocate_entries(retired, |ulid, doc| {
            remap
                .map(ulid, doc)
                .filter(|new_doc| *new_doc != quorix_index::DELETED_DOC_ID)
                .filter(|new_doc| merged_live.is_none_or(|live| live.is_live(*new_doc)))
                .map(|new_doc| (merged_ulid, new_doc))
        });
        while_locked();
    }

    /// Publishes the shard's current segment readers to searchers.
    pub(super) fn publish_readers(shard: &IndexShard, state: &ShardState) {
        let snapshot: Vec<Arc<QsegSegmentReader>> = state
            .segments
            .iter()
            .map(|s| Arc::clone(&s.reader))
            .collect();
        shard.readers.publish(snapshot);
    }

    /// Force-merges a single shard down to at most `max_num_segments` segments.
    ///
    /// The merge runs outside the shard lock (see [`Self::merge_snapshot`]), so indexing,
    /// deletes and searches continue meanwhile. The shard's merge exclusion keeps other merges
    /// of the same segments out.
    pub(crate) fn forcemerge_shard(
        &self,
        shard: &IndexShard,
        max_num_segments: Option<u64>,
        only_expunge_deletes: bool,
        flush: bool,
    ) -> QuorixResult<()> {
        let _exclusion = Self::claim_merge_exclusion_from_background(shard)?;
        let persistence = self.persistence.as_deref();
        let _watch = stats::MergeWatch::begin(shard);
        {
            // Writes and gets go on while the segment is written and synced: only the refresh
            // lock is held for that. The merge takes its inputs afterwards, under the state lock.
            let refresh_guard = shard.lock_refresh();
            if crate::indices_ops::is_index_closed(&Self::lock(shard).metadata) {
                return Ok(());
            }
            if flush {
                let flush_started = std::time::Instant::now();
                // The merge that follows stands in for a background merge the refresh may want.
                Self::run_refresh_with_guard(shard, &refresh_guard, persistence, false)?;
                shard.flush_total.fetch_add(1, Ordering::Relaxed);
                shard.stats.on_flush(flush_started.elapsed());
            }
        }
        let mut options =
            CompactionOptions::for_force_merge().with_cancel(Arc::clone(&shard.merges_stopped));
        options.breakers = Some(self.breaker_registry());
        options.id_doc_table = self.cluster_supports_110_features();
        if only_expunge_deletes {
            let snapshot = {
                let state = Self::lock(shard);
                let selected: Vec<usize> = state
                    .segments
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, seg)| {
                        let dead = seg.reader.live_docs().map_or(0, |ld| ld.deleted_count());
                        (dead > 0).then_some(idx)
                    })
                    .collect();
                if selected.is_empty() {
                    None
                } else {
                    Self::snapshot_merge_inputs(shard, &state, &selected)?
                }
            };
            if let Some(snapshot) = snapshot {
                Self::merge_snapshot(shard, persistence, snapshot, &options)?;
            }
        } else {
            let groups = {
                let state = Self::lock(shard);
                let target = usize::try_from(max_num_segments.unwrap_or(1))
                    .unwrap_or(usize::MAX)
                    .max(1);
                if state.segments.len() > 1 && state.segments.len() > target {
                    Self::partition_segment_groups(&state, target)
                } else {
                    Vec::new()
                }
            };
            for group in groups {
                if group.len() < 2 {
                    continue;
                }
                let snapshot = {
                    let state = Self::lock(shard);
                    if crate::indices_ops::is_index_closed(&state.metadata) {
                        break;
                    }
                    let indices: Vec<usize> = group
                        .iter()
                        .filter_map(|ulid| state.segments.iter().position(|s| s.ulid == *ulid))
                        .collect();
                    if indices.len() >= 2 {
                        Self::snapshot_merge_inputs(shard, &state, &indices)?
                    } else {
                        None
                    }
                };
                if let Some(snapshot) = snapshot {
                    Self::merge_snapshot(shard, persistence, snapshot, &options)?;
                }
            }
        }
        let state = Self::lock(shard);
        Self::publish_readers(shard, &state);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forcemerge_merges_sixteen_flushed_segments_down_to_two() {
        let engine = engine();
        engine
            .create_index(
                "fm16",
                br#"{"mappings":{"properties":{"msg":{"type":"text"},"n":{"type":"long"}}}}"#,
            )
            .expect("create");
        let shard = engine.shard("fm16").expect("shard");
        for i in 0..16u32 {
            let source = format!(r#"{{"msg":"alpha segment {i}","n":{i}}}"#);
            engine
                .index_doc(
                    "fm16",
                    Some(&format!("d{i}")),
                    source.as_bytes(),
                    &WriteOptions::default(),
                )
                .expect("index");
            let mut state = SingleNodeEngine::lock(&shard);
            let _ = shard.pool.refresh().expect("refresh");
            let flushed = state.sink.flushed_ulids();
            for ulid in flushed.iter() {
                if state.registered_flushes.contains(ulid) {
                    continue;
                }
                let qseg = state.sink.reader(*ulid).expect("qseg");
                let doc_count = qseg.doc_count();
                let reader =
                    Arc::new(QsegSegmentReader::from_qseg(qseg, None, None).expect("reader"));
                state.segments.push(SegmentEntry {
                    ulid: *ulid,
                    reader,
                    doc_count,
                    qseg_bytes_len: 0,
                    file_xxh3_128: 0,
                    del_floor: i64::MAX,
                    del_max_seq: i64::MIN,
                    persisted_del_gen: 0,
                    persisted_live_docs: None,
                });
                state.registered_flushes.insert(*ulid);
            }
            let snapshot: Vec<Arc<QsegSegmentReader>> = state
                .segments
                .iter()
                .map(|segment| Arc::clone(&segment.reader))
                .collect();
            shard.readers.publish(snapshot);
            state.pending.clear();
        }
        let before = engine.index_stats("fm16").expect("stats");
        assert_eq!(before.segments_count, 16);
        assert_eq!(before.docs_count, 16);

        let outcome = engine
            .forcemerge_indices(&["fm16".to_owned()], Some(2), false, false)
            .expect("forcemerge");
        assert_eq!(outcome.shards_successful, 1);
        let after = engine.index_stats("fm16").expect("stats");
        assert!(
            after.segments_count <= 2 && after.segments_count >= 1,
            "expected <= 2 segments, got {}",
            after.segments_count
        );
        assert_eq!(after.docs_count, 16);

        let targets = vec!["fm16".to_owned()];
        let search = engine
            .search(
                &targets,
                &SearchRequest::new(
                    "fm16",
                    parse_query_dsl(r#"{"match_all":{}}"#).expect("query"),
                ),
            )
            .expect("search");
        assert_eq!(search.response.total_hits.value, 16);
        let alpha = engine
            .search(
                &targets,
                &SearchRequest::new(
                    "fm16",
                    parse_query_dsl(r#"{"match":{"msg":"alpha"}}"#).expect("query"),
                ),
            )
            .expect("search");
        assert_eq!(alpha.response.total_hits.value, 16);
    }

    #[test]
    fn merge_snapshot_stops_silently_when_file_store_fails_after_stop_merges() {
        struct MissingDirStore;
        impl SegmentFileStore for MissingDirStore {
            fn write_segment(
                &self,
                _writer: QsegWriter,
            ) -> QuorixResult<(QsegWriteSummary, Arc<QsegReader>)> {
                Err(std::io::Error::from(std::io::ErrorKind::NotFound).into())
            }
            fn discard_segment(&self, _ulid: SegmentUlid) {}
        }

        let engine = SingleNodeEngine::new().expect("engine");
        engine
            .create_index(
                "stopped_merge",
                br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
            )
            .expect("index");
        let shard = engine.shard_units("stopped_merge").expect("units")[0].clone();
        engine
            .index_doc(
                "stopped_merge",
                Some("a"),
                br#"{"n":1}"#,
                &WriteOptions::default(),
            )
            .expect("doc a");
        engine.refresh_index("stopped_merge").expect("refresh a");
        engine
            .index_doc(
                "stopped_merge",
                Some("b"),
                br#"{"n":2}"#,
                &WriteOptions::default(),
            )
            .expect("doc b");
        engine.refresh_index("stopped_merge").expect("refresh b");

        let mut snapshot = {
            let state = SingleNodeEngine::lock(&shard);
            SingleNodeEngine::snapshot_merge_inputs(&shard, &state, &[0, 1])
                .expect("snapshot")
                .expect("two segments")
        };
        snapshot.file_store = Some(Arc::new(MissingDirStore));
        shard.detach();
        let options = CompactionOptions::default().with_cancel(Arc::new(AtomicBool::new(false)));
        let merged = SingleNodeEngine::merge_snapshot(&shard, None, snapshot, &options)
            .expect("stopped merge must not error on missing dir");
        assert!(!merged);
        assert_eq!(SingleNodeEngine::lock(&shard).segments.len(), 2);
    }

    #[test]
    fn flushed_segments_merge_while_the_refresh_is_deferred() {
        let engine = small_buffer_engine();
        engine
            .index_doc(
                "t",
                Some("seed"),
                br#"{"title":"seed","n":0}"#,
                &WriteOptions::default(),
            )
            .expect("seed registers the dynamic fields");
        let target = engine
            .prepare_bulk_targets("t")
            .expect("target")
            .expect("index exists")
            .into_iter()
            .next()
            .expect("unit 0");
        let total = 24_000usize;
        let bodies: Vec<Vec<u8>> = (0..total)
            .map(|i| {
                format!(
                    r#"{{"title":"document number {i} {}","n":{i}}}"#,
                    "x".repeat(400)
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
        let outcomes = engine.bulk_index_documents(&target, &inputs, None);
        assert!(
            outcomes
                .iter()
                .all(|(o, _)| !matches!(o, BulkIndexOutcome::Failed(_)))
        );
        let shard = engine.shard("t").expect("shard");
        let flushes = shard.pool.stats().auto_flushes;
        let bound = quorix_index::BACKGROUND_SEGMENTS_PER_TIER;
        assert!(
            flushes as usize > bound,
            "the 1 MiB buffer must flush more than {bound} times, flushed {flushes}"
        );
        // No refresh ran: every flushed segment is still unregistered, and merging brings
        // their number down to the tier allowance.
        let deadline = Instant::now() + Duration::from_secs(60);
        let unregistered = loop {
            let (count, wanted) = {
                let state = SingleNodeEngine::lock(&shard);
                (
                    state.sink.unregistered_segments().len(),
                    SingleNodeEngine::background_merge_wanted(&state),
                )
            };
            let running = shard.compaction_in_progress.load(Ordering::Acquire);
            if !wanted && !running {
                break count;
            }
            if wanted && !running {
                engine.maybe_spawn_background_compaction(&shard);
            }
            assert!(Instant::now() < deadline, "merges did not settle");
            std::thread::sleep(Duration::from_millis(25));
        };
        assert!(
            unregistered <= bound,
            "{unregistered} unregistered segments above the allowance {bound}"
        );
        // Documents of merged segments stay readable and searchable, and the refresh registers
        // the merged segments.
        for i in (0..total).step_by(997) {
            let id = format!("d-{i}");
            let got = engine
                .get_doc("t", &id, true, false)
                .expect("get")
                .unwrap_or_else(|| panic!("acknowledged [{id}] must be found after the merge"));
            assert_eq!(got.id, id);
        }
        engine
            .delete_doc("t", "d-17", &WriteOptions::default())
            .expect("delete");
        engine.refresh_index("t").expect("refresh");
        assert_eq!(
            count_hits_exact(&engine, "t", r#"{"match_all":{}}"#),
            total as u64
        );
        assert!(
            engine
                .get_doc("t", "d-17", true, false)
                .expect("get")
                .is_none()
        );
    }

    // A shard that still replays its log can already be merged. The merge must not retire a
    // segment before the replay has applied the deletes it queued for it.
    #[test]
    fn a_merge_during_a_replay_keeps_its_deletes() {
        let p = FaultyPersistence::new(false);
        let engine = faulty_engine(&p);
        let uuid = engine
            .create_index(
                "s",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create")
            .uuid;
        for (id, doc) in [
            ("a", br#"{"v":1}"#),
            ("b", br#"{"v":1}"#),
            ("a", br#"{"v":2}"#),
        ] {
            engine
                .index_doc("s", Some(id), doc, &WriteOptions::default())
                .expect("index");
            engine.flush_index("s").expect("flush");
        }
        // Restored without the live docs, as from a commit that could not write them yet: both
        // versions of `a` are live, and the replay has to delete the older one.
        let committed = p.state().committed_segments.clone();
        let bytes = p.state().segments.clone();
        let segments: Vec<(SegmentUlid, std::path::PathBuf, u64, u128)> = committed
            .iter()
            .map(|u| {
                let len = bytes.get(u).map_or(0, |b| b.len() as u64);
                (*u, std::path::PathBuf::from(u.to_string()), len, 0)
            })
            .collect();
        assert_eq!(segments.len(), 3);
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

        let (pausing, paused) = std::sync::mpsc::channel::<()>();
        let (go_on, released) = std::sync::mpsc::channel::<()>();
        *shard.replay_pause.lock().expect("pause") = Some(Box::new(move || {
            pausing.send(()).expect("the test waits");
            released.recv().expect("released");
        }));
        std::thread::scope(|scope| {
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
            paused.recv().expect("the replay queues a delete");
            // What a background merge does: take its inputs, then publish. It leaves out the
            // segment with the newer version, so it cannot tell that the older one is stale.
            let merge = scope.spawn(|| {
                let snapshot = {
                    let state = SingleNodeEngine::lock(&shard);
                    SingleNodeEngine::snapshot_merge_inputs(&shard, &state, &[0, 1])
                        .expect("inputs")
                        .expect("the first two segments")
                };
                SingleNodeEngine::merge_snapshot(
                    &shard,
                    engine.persistence.as_deref(),
                    snapshot,
                    &CompactionOptions::default(),
                )
            });
            // Until the merge has ended or waits for the replay.
            while !merge.is_finished() && shard.refresh_waiters.load(Ordering::Acquire) == 0 {
                std::thread::yield_now();
            }
            go_on.send(()).expect("the replay waits");
            replay.join().expect("replay thread").expect("replay");
            merge.join().expect("merge thread").expect("merge");
        });
        engine.refresh_index("s").expect("refresh");
        // `b` is left: both versions of `a` are gone.
        assert_eq!(count_hits(&engine, "s", r#"{"match_all":{}}"#), 1);
    }

    #[test]
    fn pre_persisted_merge_persists_carried_live_docs_before_commit() {
        let p = FaultyPersistence::new(false);
        let engine = faulty_engine(&p);
        let _uuid = engine
            .create_index("s", br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#)
            .expect("create")
            .uuid;
        let shard = engine.shard_to_write("s").expect("shard");
        engine
            .index_doc("s", Some("k5"), br#"{"n":1125}"#, &WriteOptions::default())
            .expect("index k5");
        engine
            .index_doc("s", Some("k1"), br#"{"n":1}"#, &WriteOptions::default())
            .expect("index k1");
        engine.flush_index("s").expect("flush s0");
        engine
            .index_doc("s", Some("k2"), br#"{"n":2}"#, &WriteOptions::default())
            .expect("index k2");
        engine.flush_index("s").expect("flush s1");

        // Snapshot [s0, s1] while k5 is still live in s0.
        let snap = {
            let state = SingleNodeEngine::lock(&shard);
            assert_eq!(state.segments.len(), 2);
            SingleNodeEngine::snapshot_merge_inputs(&shard, &state, &[0, 1])
                .expect("snapshot")
                .expect("some")
        };

        // Update k5 and commit so s0's delete of k5 is persisted and covered by max_seq_no.
        engine
            .index_doc("s", Some("k5"), br#"{"n":1434}"#, &WriteOptions::default())
            .expect("update k5");
        engine.flush_index("s").expect("flush s2");

        let pre_segs = p.state().committed_segments.clone();
        assert_eq!(pre_segs.len(), 3);

        // Complete the merge on the !on_disk (pre_persisted) path.
        let step = SingleNodeEngine::merge_snapshot_outcome(
            &shard,
            Some(p.as_ref()),
            snap,
            &CompactionOptions::default(),
        )
        .expect("merge");
        assert!(matches!(step, MergeStep::Applied));

        let st = p.state();
        let merged_ulid = st
            .committed_segments
            .iter()
            .copied()
            .find(|u| !pre_segs.contains(u))
            .expect("merged segment committed");
        let merged_del = st
            .del_files
            .get(&merged_ulid)
            .expect("merged segment .del file must be persisted before merge commit");
        assert_eq!(
            merged_del.deleted_count(),
            1,
            "carried delete of old k5 must be durable in the merged segment's .del file"
        );
    }

    #[test]
    fn merge_with_unpersistable_dirty_delete_persists_durable_carried_deletes() {
        for use_file_store in [true, false] {
            let p = FaultyPersistence::new(use_file_store);
            let engine = faulty_engine(&p);
            let uuid = engine
                .create_index("s", br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#)
                .expect("create")
                .uuid;
            let shard = engine.shard_to_write("s").expect("shard");

            // Flush s0 = {k12, k1} (seq 0, 1) and s1 = {k2} (seq 2).
            engine
                .apply_replicated_ops(
                    &uuid,
                    1,
                    vec![
                        ReplicatedOp {
                            seq_no: 0,
                            primary_term: 1,
                            version: 1,
                            id: "k12".to_owned(),
                            kind: OpKind::Index {
                                source: Bytes::from_static(br#"{"n":10}"#),
                                routing: None,
                            },
                        },
                        ReplicatedOp {
                            seq_no: 1,
                            primary_term: 1,
                            version: 1,
                            id: "k1".to_owned(),
                            kind: OpKind::Index {
                                source: Bytes::from_static(br#"{"n":20}"#),
                                routing: None,
                            },
                        },
                    ],
                    true,
                )
                .expect("apply s0");
            engine.flush_index("s").expect("flush s0");
            engine
                .apply_replicated_ops(
                    &uuid,
                    1,
                    vec![ReplicatedOp {
                        seq_no: 2,
                        primary_term: 1,
                        version: 1,
                        id: "k2".to_owned(),
                        kind: OpKind::Index {
                            source: Bytes::from_static(br#"{"n":30}"#),
                            routing: None,
                        },
                    }],
                    true,
                )
                .expect("apply s1");
            engine.flush_index("s").expect("flush s1");

            // Snapshot [s0, s1] while k12, k1, and k2 are all live in the merge inputs.
            let snap = {
                let state = SingleNodeEngine::lock(&shard);
                assert_eq!(state.segments.len(), 2);
                SingleNodeEngine::snapshot_merge_inputs(&shard, &state, &[0, 1])
                    .expect("snapshot")
                    .expect("some")
            };

            // Delete k12 (seq 3) and update k2 (seq 4, new copy in s2), then flush so both
            // deletes are persisted in s0/s1's `.del` files and covered by max_seq_no = 4.
            engine
                .apply_replicated_ops(
                    &uuid,
                    1,
                    vec![
                        ReplicatedOp {
                            seq_no: 3,
                            primary_term: 1,
                            version: 2,
                            id: "k12".to_owned(),
                            kind: OpKind::Delete,
                        },
                        ReplicatedOp {
                            seq_no: 4,
                            primary_term: 1,
                            version: 2,
                            id: "k2".to_owned(),
                            kind: OpKind::Index {
                                source: Bytes::from_static(br#"{"n":31}"#),
                                routing: None,
                            },
                        },
                    ],
                    true,
                )
                .expect("delete k12 and update k2");
            engine.flush_index("s").expect("flush s2");

            // Leave a gap at seq 5 and delete k1 at seq 6 so s0 carries an unpersistable dirty
            // delete (`del_max_seq = 6 > durable_seq_floor = 4`).
            engine
                .apply_replicated_ops(
                    &uuid,
                    1,
                    vec![ReplicatedOp {
                        seq_no: 6,
                        primary_term: 1,
                        version: 2,
                        id: "k1".to_owned(),
                        kind: OpKind::Delete,
                    }],
                    true,
                )
                .expect("delete k1 behind gap");
            {
                let state = SingleNodeEngine::lock(&shard);
                assert_eq!(state.durable_seq_floor, 4);
            }

            let pre_segs = p.state().committed_segments.clone();
            assert_eq!(pre_segs.len(), 3);

            // Commit the snapshotted merge [s0, s1] -> merged_ulid.
            let step = SingleNodeEngine::merge_snapshot_outcome(
                &shard,
                Some(p.as_ref()),
                snap,
                &CompactionOptions::default(),
            )
            .expect("merge");
            assert!(matches!(step, MergeStep::Applied));

            let (merged_ulid, merged_del) = {
                let st = p.state();
                let merged_ulid = st
                    .committed_segments
                    .iter()
                    .copied()
                    .find(|u| !pre_segs.contains(u))
                    .expect("merged segment committed");
                let merged_del = st.del_files.get(&merged_ulid).cloned().unwrap_or_else(|| {
                    panic!(
                        "use_file_store={use_file_store}: merged segment .del file must persist durable carried deletes (k12 and old k2)"
                    )
                });
                (merged_ulid, merged_del)
            };
            assert_eq!(
                merged_del.deleted_count(),
                2,
                "use_file_store={use_file_store}: durable carried .del must contain k12 and old k2, not unpersistable k1"
            );

            // The unpersistable delete of k1 must remain dirty in memory until seq 5 arrives.
            {
                let state = SingleNodeEngine::lock(&shard);
                let entry = state
                    .segments
                    .iter()
                    .find(|s| s.ulid == merged_ulid)
                    .expect("merged entry");
                assert!(entry.live_docs_dirty(), "k1 delete must remain dirty");
                assert_eq!(entry.del_max_seq, 6);
                assert_eq!(
                    entry.reader.live_docs().map(|ld| ld.deleted_count()),
                    Some(3)
                );
            }

            // Filling the gap at seq 5 lets the next flush persist k1 as well.
            engine
                .apply_replicated_ops(&uuid, 1, vec![ReplicatedOp::no_op(5, 1)], true)
                .expect("fill gap");
            engine.flush_index("s").expect("flush after gap");
            let final_del = p
                .state()
                .del_files
                .get(&merged_ulid)
                .cloned()
                .expect("final .del");
            assert_eq!(
                final_del.deleted_count(),
                3,
                "use_file_store={use_file_store}: all three deletes must be durable after gap closes"
            );
            let state = SingleNodeEngine::lock(&shard);
            let entry = state
                .segments
                .iter()
                .find(|s| s.ulid == merged_ulid)
                .expect("merged entry");
            assert!(!entry.live_docs_dirty());
        }
    }

    #[test]
    fn merge_before_commit_failure_retries_durable_carried_live_docs_on_next_refresh() {
        let p = FaultyPersistence::new(true);
        let engine = faulty_engine(&p);
        let uuid = engine
            .create_index("s", br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#)
            .expect("create")
            .uuid;
        let shard = engine.shard_to_write("s").expect("shard");

        engine
            .apply_replicated_ops(
                &uuid,
                1,
                vec![
                    ReplicatedOp {
                        seq_no: 0,
                        primary_term: 1,
                        version: 1,
                        id: "k12".to_owned(),
                        kind: OpKind::Index {
                            source: Bytes::from_static(br#"{"n":10}"#),
                            routing: None,
                        },
                    },
                    ReplicatedOp {
                        seq_no: 1,
                        primary_term: 1,
                        version: 1,
                        id: "k1".to_owned(),
                        kind: OpKind::Index {
                            source: Bytes::from_static(br#"{"n":20}"#),
                            routing: None,
                        },
                    },
                ],
                true,
            )
            .expect("apply s0");
        engine.flush_index("s").expect("flush s0");
        engine
            .apply_replicated_ops(
                &uuid,
                1,
                vec![ReplicatedOp {
                    seq_no: 2,
                    primary_term: 1,
                    version: 1,
                    id: "k2".to_owned(),
                    kind: OpKind::Index {
                        source: Bytes::from_static(br#"{"n":30}"#),
                        routing: None,
                    },
                }],
                true,
            )
            .expect("apply s1");
        engine.flush_index("s").expect("flush s1");

        let snap = {
            let state = SingleNodeEngine::lock(&shard);
            SingleNodeEngine::snapshot_merge_inputs(&shard, &state, &[0, 1])
                .expect("snapshot")
                .expect("some")
        };

        // Persist k12 delete (seq 3) and k2 update (seq 4).
        engine
            .apply_replicated_ops(
                &uuid,
                1,
                vec![
                    ReplicatedOp {
                        seq_no: 3,
                        primary_term: 1,
                        version: 2,
                        id: "k12".to_owned(),
                        kind: OpKind::Delete,
                    },
                    ReplicatedOp {
                        seq_no: 4,
                        primary_term: 1,
                        version: 2,
                        id: "k2".to_owned(),
                        kind: OpKind::Index {
                            source: Bytes::from_static(br#"{"n":31}"#),
                            routing: None,
                        },
                    },
                ],
                true,
            )
            .expect("delete k12 and update k2");
        engine.flush_index("s").expect("flush s2");

        // Gap at seq 5 keeps durable_seq_floor = 4 while seq 6 dirties s0.
        engine
            .apply_replicated_ops(
                &uuid,
                1,
                vec![ReplicatedOp {
                    seq_no: 6,
                    primary_term: 1,
                    version: 2,
                    id: "k1".to_owned(),
                    kind: OpKind::Delete,
                }],
                true,
            )
            .expect("delete k1 behind gap");

        let pre_segs = p.state().committed_segments.clone();
        p.state().fail_on_replaced = true;
        let err = SingleNodeEngine::merge_snapshot_outcome(
            &shard,
            Some(p.as_ref()),
            snap,
            &CompactionOptions::default(),
        );
        assert!(err.is_err(), "merge commit must fail with BeforeCommit");
        let merged_ulid = {
            let state = SingleNodeEngine::lock(&shard);
            assert!(state.commit_pending);
            let entry = state
                .segments
                .iter()
                .find(|s| !pre_segs.contains(&s.ulid))
                .expect("merged segment in memory");
            assert_eq!(entry.persisted_del_gen, 0);
            assert!(entry.has_uncommitted_durable_live_docs());
            entry.ulid
        };
        assert!(
            !p.state().del_files.contains_key(&merged_ulid),
            "BeforeCommit dropped the staged .del file for the merged segment"
        );

        // Next refresh must re-write generation 1 before committing the manifest.
        p.state().fail_on_replaced = false;
        engine.refresh_index("s").expect("refresh retry commit");
        let (committed_del, committed_segs) = {
            let st = p.state();
            let del = st
                .del_files
                .get(&merged_ulid)
                .cloned()
                .expect("refresh must re-persist durable carried .del generation 1");
            (del, st.committed_segments.clone())
        };
        assert!(committed_segs.contains(&merged_ulid));
        assert_eq!(committed_del.del_gen(), 1);
        assert_eq!(committed_del.deleted_count(), 2);

        // Simulate restart from the committed files and replay seq 6 (> max_seq_no = 4).
        let by_ulid: BTreeMap<SegmentUlid, Arc<[u8]>> = committed_segs
            .iter()
            .filter_map(|u| p.state().segments.get(u).cloned().map(|b| (*u, b)))
            .collect();
        let recovered_segs: Vec<(SegmentUlid, std::path::PathBuf, u64, u128)> = committed_segs
            .iter()
            .map(|u| {
                let len = by_ulid.get(u).map_or(0, |b| b.len() as u64);
                (*u, std::path::PathBuf::from(u.to_string()), len, 0)
            })
            .collect();
        let recovered_live: BTreeMap<SegmentUlid, LiveDocs> = committed_segs
            .iter()
            .filter_map(|u| p.state().del_files.get(u).cloned().map(|ld| (*u, ld)))
            .collect();
        let store = Arc::new(LocalWalMetadataStore::in_memory(uuid, "reopen"));
        let meta = engine.get_index_metadata("s").expect("meta");
        store
            .apply_delta_sync(ClusterStateDelta::CreateIndex {
                uuid,
                name: "s".to_owned(),
                settings: meta.settings.clone(),
                mapping: meta.mapping.clone(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .expect("create meta");
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
        let reopened = SingleNodeEngine::with_store_and_persistence(
            store,
            pools,
            DEFAULT_INDEXING_BUFFER_BYTES,
            None,
        )
        .expect("reopen engine");
        reopened
            .restore_unit_from_storage(
                "s",
                ShardKey::whole(uuid),
                recovered_segs,
                recovered_live,
                |path| {
                    let ulid = path.to_string_lossy().parse::<SegmentUlid>().expect("ulid");
                    let bytes = by_ulid.get(&ulid).cloned().expect("segment bytes");
                    Ok(Arc::new(QsegReader::open_bytes(bytes)?))
                },
            )
            .expect("restore unit");
        reopened
            .finish_unit_recovery(
                "s",
                0,
                4,
                1,
                None,
                vec![ReplicatedOp {
                    seq_no: 6,
                    primary_term: 1,
                    version: 2,
                    id: "k1".to_owned(),
                    kind: OpKind::Delete,
                }],
                false,
            )
            .expect("finish recovery");
        reopened.refresh_index("s").expect("refresh reopened");
        assert!(
            reopened
                .get_doc("s", "k12", true, false)
                .expect("k12")
                .is_none(),
            "k12 must stay deleted after BeforeCommit -> refresh -> restart"
        );
        assert!(
            reopened
                .get_doc("s", "k1", true, false)
                .expect("k1")
                .is_none(),
            "k1 must be deleted via WAL replay"
        );
        let mut req = SearchRequest::new(
            "s",
            quorix_query::parse_query_dsl(r#"{"match_all":{}}"#).expect("query"),
        );
        req.size = 10;
        let resp = reopened.search(&["s".to_owned()], &req).expect("search");
        assert_eq!(resp.response.hits.len(), 1, "only new k2 must be live");
        assert_eq!(resp.response.hits[0].id, "k2");
        assert_eq!(
            resp.response.hits[0].source.as_deref(),
            Some(br#"{"n":31}"#.as_slice())
        );

        // Verify persisted_del_gen == 1 and k1 stays dirty on the live engine too.
        {
            let state = SingleNodeEngine::lock(&shard);
            let entry = state
                .segments
                .iter()
                .find(|s| s.ulid == merged_ulid)
                .expect("merged entry");
            assert_eq!(entry.persisted_del_gen, 1);
            assert!(entry.live_docs_dirty());
            assert_eq!(entry.del_max_seq, 6);
        }
    }

    #[test]
    fn merge_all_carried_durable_before_commit_failure_survives_new_dirty_delete() {
        let p = FaultyPersistence::new(true);
        let engine = faulty_engine(&p);
        let uuid = engine
            .create_index("s", br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#)
            .expect("create")
            .uuid;
        let shard = engine.shard_to_write("s").expect("shard");

        engine
            .apply_replicated_ops(
                &uuid,
                1,
                vec![
                    ReplicatedOp {
                        seq_no: 0,
                        primary_term: 1,
                        version: 1,
                        id: "k12".to_owned(),
                        kind: OpKind::Index {
                            source: Bytes::from_static(br#"{"n":10}"#),
                            routing: None,
                        },
                    },
                    ReplicatedOp {
                        seq_no: 1,
                        primary_term: 1,
                        version: 1,
                        id: "k1".to_owned(),
                        kind: OpKind::Index {
                            source: Bytes::from_static(br#"{"n":20}"#),
                            routing: None,
                        },
                    },
                ],
                true,
            )
            .expect("apply s0");
        engine.flush_index("s").expect("flush s0");
        engine
            .apply_replicated_ops(
                &uuid,
                1,
                vec![ReplicatedOp {
                    seq_no: 2,
                    primary_term: 1,
                    version: 1,
                    id: "k2".to_owned(),
                    kind: OpKind::Index {
                        source: Bytes::from_static(br#"{"n":30}"#),
                        routing: None,
                    },
                }],
                true,
            )
            .expect("apply s1");
        engine.flush_index("s").expect("flush s1");

        // Snapshot before deleting k12 so the merge carries k12 as an all-durable gen-1 delete.
        let snap = {
            let state = SingleNodeEngine::lock(&shard);
            SingleNodeEngine::snapshot_merge_inputs(&shard, &state, &[0, 1])
                .expect("snapshot")
                .expect("some")
        };
        engine
            .apply_replicated_ops(
                &uuid,
                1,
                vec![ReplicatedOp {
                    seq_no: 3,
                    primary_term: 1,
                    version: 2,
                    id: "k12".to_owned(),
                    kind: OpKind::Delete,
                }],
                true,
            )
            .expect("delete k12");
        engine.flush_index("s").expect("flush k12 delete");

        // Merge fails with BeforeCommit; gen 1 must remain saved in persisted_live_docs.
        let pre_segs = p.state().committed_segments.clone();
        p.state().fail_on_replaced = true;
        let err = SingleNodeEngine::merge_snapshot_outcome(
            &shard,
            Some(p.as_ref()),
            snap,
            &CompactionOptions::default(),
        );
        assert!(err.is_err(), "merge commit must fail with BeforeCommit");
        let merged_ulid = {
            let state = SingleNodeEngine::lock(&shard);
            let entry = state
                .segments
                .iter()
                .find(|s| !pre_segs.contains(&s.ulid))
                .expect("merged entry");
            assert_eq!(entry.persisted_del_gen, 0);
            assert!(entry.has_uncommitted_durable_live_docs());
            entry.ulid
        };
        assert!(!p.state().del_files.contains_key(&merged_ulid));

        // Gap at seq 4 makes seq 5 unpersistable on the merged segment before retry commits.
        engine
            .apply_replicated_ops(
                &uuid,
                1,
                vec![ReplicatedOp {
                    seq_no: 5,
                    primary_term: 1,
                    version: 2,
                    id: "k1".to_owned(),
                    kind: OpKind::Delete,
                }],
                false,
            )
            .expect("delete k1 behind gap");

        p.state().fail_on_replaced = false;
        engine.refresh_index("s").expect("refresh retry");
        let committed_del = p
            .state()
            .del_files
            .get(&merged_ulid)
            .cloned()
            .expect("gen 1 .del must be re-persisted even after a newer unpersistable delete");
        assert_eq!(committed_del.del_gen(), 1);
        assert_eq!(committed_del.deleted_count(), 1);
        let state = SingleNodeEngine::lock(&shard);
        let entry = state
            .segments
            .iter()
            .find(|s| s.ulid == merged_ulid)
            .expect("merged entry");
        assert_eq!(entry.persisted_del_gen, 1);
        assert!(entry.live_docs_dirty());
        assert_eq!(entry.del_max_seq, 5);
    }

    #[test]
    fn visible_not_durable_refresh_preserves_live_docs_across_dirty_delete_and_merge() {
        let p = FaultyPersistence::new(true);
        let engine = faulty_engine(&p);
        let uuid = engine
            .create_index("s", br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#)
            .expect("create")
            .uuid;
        let shard = engine.shard_to_write("s").expect("shard");

        engine
            .apply_replicated_ops(
                &uuid,
                1,
                vec![
                    ReplicatedOp {
                        seq_no: 0,
                        primary_term: 1,
                        version: 1,
                        id: "k1".to_owned(),
                        kind: OpKind::Index {
                            source: Bytes::from_static(br#"{"n":1}"#),
                            routing: None,
                        },
                    },
                    ReplicatedOp {
                        seq_no: 1,
                        primary_term: 1,
                        version: 1,
                        id: "k2".to_owned(),
                        kind: OpKind::Index {
                            source: Bytes::from_static(br#"{"n":2}"#),
                            routing: None,
                        },
                    },
                ],
                true,
            )
            .expect("apply s0");
        engine.flush_index("s").expect("flush s0");
        engine
            .apply_replicated_ops(
                &uuid,
                1,
                vec![ReplicatedOp {
                    seq_no: 2,
                    primary_term: 1,
                    version: 1,
                    id: "k3".to_owned(),
                    kind: OpKind::Index {
                        source: Bytes::from_static(br#"{"n":3}"#),
                        routing: None,
                    },
                }],
                true,
            )
            .expect("apply s1");
        engine.flush_index("s").expect("flush s1");

        let snap = {
            let state = SingleNodeEngine::lock(&shard);
            SingleNodeEngine::snapshot_merge_inputs(&shard, &state, &[0, 1])
                .expect("snapshot")
                .expect("some")
        };

        // Delete k1 at seq 3 and commit with VisibleNotDurable (manifest renamed, fsync failed).
        engine
            .apply_replicated_ops(
                &uuid,
                1,
                vec![ReplicatedOp {
                    seq_no: 3,
                    primary_term: 1,
                    version: 2,
                    id: "k1".to_owned(),
                    kind: OpKind::Delete,
                }],
                true,
            )
            .expect("delete k1");
        p.state().visible_not_durable_on_replaced = true;
        assert!(engine.flush_index("s").is_err(), "fsync failure reported");
        {
            let state = SingleNodeEngine::lock(&shard);
            let s0 = &state.segments[0];
            assert_eq!(s0.persisted_del_gen, 0);
            assert!(s0.has_uncommitted_durable_live_docs());
            assert_eq!(s0.del_floor, 3);
        }

        // Unpersistable delete on s0 (gap at seq 4, delete k2 at seq 5) must keep gen 1 saved.
        engine
            .apply_replicated_ops(
                &uuid,
                1,
                vec![ReplicatedOp {
                    seq_no: 5,
                    primary_term: 1,
                    version: 2,
                    id: "k2".to_owned(),
                    kind: OpKind::Delete,
                }],
                true,
            )
            .expect("delete k2 behind gap");

        let pre_segs = p.state().committed_segments.clone();
        SingleNodeEngine::merge_snapshot(
            &shard,
            Some(p.as_ref()),
            snap,
            &CompactionOptions::default(),
        )
        .expect("merge");
        let merged_ulid = {
            let state = SingleNodeEngine::lock(&shard);
            state
                .segments
                .iter()
                .find(|s| !pre_segs.contains(&s.ulid))
                .expect("merged segment")
                .ulid
        };
        let committed_del = p
            .state()
            .del_files
            .get(&merged_ulid)
            .cloned()
            .expect("merged segment must persist the visible gen-1 delete before replacing s0");
        assert_eq!(committed_del.del_gen(), 1);
        assert_eq!(committed_del.deleted_count(), 1);
    }

    #[test]
    fn merge_carries_persistable_uncommitted_source_deletes_alongside_unpersistable_source() {
        let p = FaultyPersistence::new(true);
        let engine = faulty_engine(&p);
        let uuid = engine
            .create_index("s", br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#)
            .expect("create")
            .uuid;
        let shard = engine.shard_to_write("s").expect("shard");

        engine
            .apply_replicated_ops(
                &uuid,
                1,
                vec![ReplicatedOp {
                    seq_no: 0,
                    primary_term: 1,
                    version: 1,
                    id: "k1".to_owned(),
                    kind: OpKind::Index {
                        source: Bytes::from_static(br#"{"n":1}"#),
                        routing: None,
                    },
                }],
                true,
            )
            .expect("apply s0");
        engine.flush_index("s").expect("flush s0");
        engine
            .apply_replicated_ops(
                &uuid,
                1,
                vec![ReplicatedOp {
                    seq_no: 1,
                    primary_term: 1,
                    version: 1,
                    id: "k2".to_owned(),
                    kind: OpKind::Index {
                        source: Bytes::from_static(br#"{"n":2}"#),
                        routing: None,
                    },
                }],
                true,
            )
            .expect("apply s1");
        engine.flush_index("s").expect("flush s1");

        let snap = {
            let state = SingleNodeEngine::lock(&shard);
            SingleNodeEngine::snapshot_merge_inputs(&shard, &state, &[0, 1])
                .expect("snapshot")
                .expect("some")
        };

        // s0 gets delete at seq 2 (<= durable_seq_floor = 2 after refresh without committing it).
        engine
            .apply_replicated_ops(
                &uuid,
                1,
                vec![ReplicatedOp {
                    seq_no: 2,
                    primary_term: 1,
                    version: 2,
                    id: "k1".to_owned(),
                    kind: OpKind::Delete,
                }],
                true,
            )
            .expect("delete k1");
        engine.refresh_index("s").expect("refresh without commit");
        // Verify s0 is still uncommitted (persisted_del_gen == 0, no persisted_live_docs) yet <= durable_seq_floor.
        {
            let state = SingleNodeEngine::lock(&shard);
            let s0 = &state.segments[0];
            assert_eq!(s0.persisted_del_gen, 0);
            assert!(s0.persisted_live_docs.is_none());
            assert!(s0.del_max_seq <= state.durable_seq_floor);
        }

        // Gap at seq 3 keeps durable_seq_floor = 2 while s1 gets unpersistable delete at seq 4.
        engine
            .apply_replicated_ops(
                &uuid,
                1,
                vec![ReplicatedOp {
                    seq_no: 4,
                    primary_term: 1,
                    version: 2,
                    id: "k2".to_owned(),
                    kind: OpKind::Delete,
                }],
                true,
            )
            .expect("delete k2 behind gap");

        let pre_segs = p.state().committed_segments.clone();
        SingleNodeEngine::merge_snapshot(
            &shard,
            Some(p.as_ref()),
            snap,
            &CompactionOptions::default(),
        )
        .expect("merge");
        let merged_ulid = {
            let state = SingleNodeEngine::lock(&shard);
            state
                .segments
                .iter()
                .find(|s| !pre_segs.contains(&s.ulid))
                .expect("merged segment")
                .ulid
        };
        let committed_del = p
            .state()
            .del_files
            .get(&merged_ulid)
            .cloned()
            .expect("merged segment must persist s0's persistable delete");
        assert_eq!(committed_del.del_gen(), 1);
        assert_eq!(committed_del.deleted_count(), 1);
    }

    #[test]
    fn fielddata_breaker_drops_to_zero_on_delete_close_merge_and_isolates_engines() {
        let make_engine = |tag: &str| {
            let store = Arc::new(LocalWalMetadataStore::in_memory(fresh_uuid(), tag));
            let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
            let engine =
                SingleNodeEngine::with_store_and_persistence(store, pools, 8 * 1024 * 1024, None)
                    .expect("eng");
            let breakers = CircuitBreakerRegistry::from_budget(&MemoryBudget::from_total_bytes(
                64 * 1024 * 1024,
                MemoryProfile::Balanced,
            ));
            engine.set_breakers(breakers.clone());
            (engine, breakers)
        };
        let (eng_a, br_a) = make_engine("brk-a");
        let (eng_b, br_b) = make_engine("brk-b");
        let run_search = |eng: &SingleNodeEngine, name: &str| {
            let req = SearchRequest::new(
                name,
                parse_query_dsl(
                    r#"{"bool":{"filter":[{"term":{"k":"k1"}},{"range":{"n":{"gte":5}}}]}}"#,
                )
                .expect("query"),
            );
            let _ = eng.search(&[name.to_owned()], &req).expect("search");
            let _ = eng.search(&[name.to_owned()], &req).expect("search cached");
        };
        let populate_and_search = |eng: &SingleNodeEngine, name: &str| {
            eng.create_index(
                name,
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"},"mappings":{"properties":{"k":{"type":"keyword"},"n":{"type":"integer"},"t":{"type":"text"}}}}"#,
            )
            .expect("create");
            let target = eng
                .prepare_bulk_targets(name)
                .expect("target")
                .expect("exists")
                .into_iter()
                .next()
                .expect("unit 0");
            for batch in 0..2 {
                let bodies: Vec<Vec<u8>> = (0..400)
                    .map(|i| {
                        let id = batch * 400 + i;
                        format!(r#"{{"k":"k{}","n":{id},"t":"red fox"}}"#, id % 7).into_bytes()
                    })
                    .collect();
                let inputs: Vec<BulkIndexInput<'_>> = bodies
                    .iter()
                    .enumerate()
                    .map(|(i, b)| BulkIndexInput {
                        source: Bytes::copy_from_slice(b),
                        source_str: None,
                        id: Some(Cow::Owned((batch * 400 + i).to_string())),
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
                let _ = eng.bulk_index_documents(&target, &inputs, None);
                eng.refresh_index(name).expect("refresh");
            }
            run_search(eng, name);
            // Also verify request cache entry referencing a live segment is dropped on segment drop.
            let seg_ulids: Vec<(SegmentUlid, u64)> = {
                let state = SingleNodeEngine::lock(&target.shard);
                state.segments.iter().map(|s| (s.ulid, 0)).collect()
            };
            eng.put_request_cache(
                RequestCacheKey {
                    shard_generations: vec![(target.shard.uuid, seg_ulids)],
                    security_epoch: 0,
                    principal_id: String::new(),
                    tenant: quorix_common::Tenant::Global,
                    body: b"q".to_vec(),
                    query_params: String::new(),
                },
                Bytes::from(vec![b'{'; 512]),
            );
        };

        let exact_fielddata = |br: &CircuitBreakerRegistry| {
            br.flush_all_cached_credits();
            br.estimated_bytes(quorix_common::BreakerKind::Fielddata)
        };
        let start_a = exact_fielddata(&br_a);
        let start_b = exact_fielddata(&br_b);
        assert_eq!(start_a, 0);
        assert_eq!(start_b, 0);

        populate_and_search(&eng_a, "a");
        let after_a = exact_fielddata(&br_a);
        assert!(after_a > 0, "node A must bill its own filter/term caches");
        assert_eq!(exact_fielddata(&br_b), 0, "the work of A is billed to B");
        populate_and_search(&eng_b, "b");
        let after_b = exact_fielddata(&br_b);
        assert!(after_b > 0, "node B must bill its own filter/term caches");
        assert_eq!(
            exact_fielddata(&br_a),
            after_a,
            "the work of B is billed to A"
        );

        // Merging retired segments drops their cached filter/request/term-dict entries.
        let shard_a = eng_a.shard("a").expect("shard a");
        eng_a
            .forcemerge_shard(&shard_a, Some(1), false, false)
            .expect("forcemerge a");
        let after_merge_a = exact_fielddata(&br_a);
        assert_eq!(
            after_merge_a, 0,
            "merge must drop retired segments' cached entries ({after_merge_a} vs {after_a})"
        );
        assert_eq!(
            eng_a.request_cache_bytes_of(shard_a.uuid),
            0,
            "request cache entry referencing merged-away segment must be evicted"
        );

        // Closing releases cached bytes even while readers stay open for realtime GET.
        run_search(&eng_a, "a");
        assert!(exact_fielddata(&br_a) > 0);
        eng_a.close_index("a").expect("close a");
        assert_eq!(
            exact_fielddata(&br_a),
            0,
            "close_index must release fielddata breaker bytes"
        );
        assert_eq!(exact_fielddata(&br_b), after_b);

        // Re-opening, searching, and deleting returns both cache stats and breaker bytes to 0.
        drop(shard_a);
        eng_a.open_index("a").expect("open a");
        run_search(&eng_a, "a");
        assert!(exact_fielddata(&br_a) > 0);
        eng_a.delete_index("a").expect("delete a");
        assert_eq!(
            exact_fielddata(&br_a),
            0,
            "delete_index must release fielddata breaker bytes"
        );
        assert_eq!(eng_a.query_cache_stats().memory_size_in_bytes, 0);

        eng_b.delete_index("b").expect("delete b");
        assert_eq!(exact_fielddata(&br_b), 0);
    }
}
