use super::*;

/// Number of `_bulk` requests currently inside [`SingleNodeEngine::bulk_index_documents`].
pub(super) static BULK_REQUESTS_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

/// Data stream metadata captured when resolving a `_bulk` fast-path target.
pub(crate) struct DataStreamBulkTarget {
    pub(crate) name: String,
    pub(crate) timestamp_field: String,
    pub(crate) expected_generation: u64,
}

/// Hoisted per-index `_bulk` target state (resolved once per index per bulk request).
pub(crate) struct BulkIndexTarget {
    pub(crate) shard: Arc<IndexShard>,
    pub(crate) metadata: Arc<IndexMetadata>,
    pub(crate) settings: IndexSettings,
    pub(crate) mapping: Arc<IndexMapping>,
    pub(crate) registry: FieldIdRegistry,
    pub(crate) unit_count: u32,
    pub(crate) data_stream: Option<Arc<DataStreamBulkTarget>>,
    pub(crate) completion_analyzers: Option<Arc<AnalyzerRegistry>>,
}

/// One shard unit's eligible `_bulk` items grouped for parallel indexing.
pub(crate) struct BulkGroup<'a> {
    pub(crate) target: Arc<BulkIndexTarget>,
    pub(crate) inputs: Vec<BulkIndexInput<'a>>,
}

/// One pre-validated delete item handed to the concurrent bulk delete fast path.
pub(crate) struct BulkDeleteInput<'a> {
    pub(crate) id: &'a str,
    pub(crate) concurrency: ConcurrencyCheck,
}

/// One `index`/`create` item handed to the concurrent bulk fast path.
pub(crate) struct BulkIndexInput<'a> {
    pub(crate) source: Bytes,
    pub(crate) source_str: Option<&'a str>,
    pub(crate) id: Option<Cow<'a, str>>,
    pub(crate) auto_id: Option<quorix_index::id_index::FlakeId>,
    pub(crate) generated_id: bool,
    pub(crate) create_only: bool,
    pub(crate) if_seq_no: Option<i64>,
    pub(crate) if_primary_term: Option<u64>,
    pub(crate) version: Option<u64>,
    pub(crate) version_type: Option<String>,
    pub(crate) concurrency: ConcurrencyCheck,
}

impl BulkIndexInput<'_> {
    /// Detaches the input from the request buffers it borrows (`source` is a refcounted slice
    /// and stays shared; only the `_id` is copied) so it can move to a pool worker.
    fn to_static(&self) -> BulkIndexInput<'static> {
        BulkIndexInput {
            source: self.source.clone(),
            source_str: None,
            id: self.id.as_deref().map(|id| Cow::Owned(id.to_owned())),
            auto_id: self.auto_id,
            generated_id: self.generated_id,
            create_only: self.create_only,
            if_seq_no: self.if_seq_no,
            if_primary_term: self.if_primary_term,
            version: self.version,
            version_type: self.version_type.clone(),
            concurrency: self.concurrency,
        }
    }
}

/// Most mapping changes one document write commits before it gives up.
pub(super) const MAPPING_RETRIES: usize = 8;

/// The engine refused an index operation because of a version conflict.
pub(super) fn note_index_failure(shard: &IndexShard, err: &QuorixError) {
    if matches!(err, QuorixError::VersionConflict { .. }) {
        shard.stats.on_index_failed(1);
    }
}

/// Per-document result of the bulk fast path.
pub(crate) enum BulkIndexOutcome {
    /// Indexed via the parallel fast path; state/pending/WAL updated by the caller.
    Indexed {
        outcome: WriteOutcome,
        flushed: bool,
    },
    /// Dynamic mapping discovery (or unregistered field) requires sequential handling.
    NeedsSequential,
    /// Already committed through the sequential fallback path.
    Done(WriteOutcome),
    /// Per-item failure preserving partial-success semantics.
    Failed(QuorixError),
}

pub(super) fn run_bulk_worker(
    target: &BulkIndexTarget,
    inputs: &[BulkIndexInput<'_>],
    preserve_order_on_fallback: bool,
) -> Vec<BulkIndexOutcome> {
    let mut scratch = MappingScratch::new();
    let mapping_engine = MappingEngine::new();
    let shard = &target.shard;
    let mapping = target.mapping.as_ref();
    let settings = &target.settings;
    let registry = &target.registry;
    let mut out = Vec::with_capacity(inputs.len());
    if mapping_has_nested_fields(mapping) {
        out.resize_with(inputs.len(), || BulkIndexOutcome::NeedsSequential);
        return out;
    }
    let mut deferred_rest = false;
    let mut batch = shard.pool.begin_batch();
    for input in inputs {
        if deferred_rest {
            out.push(BulkIndexOutcome::NeedsSequential);
            continue;
        }
        if target.data_stream.is_some() && !input.create_only {
            let mut pool = DocArenaPool::new();
            if let Err(err) = parse_document_dedup(&input.source, &mut pool) {
                out.push(BulkIndexOutcome::Failed(err));
            } else {
                out.push(BulkIndexOutcome::Failed(QuorixError::IllegalArgument {
                    reason: DATA_STREAM_CREATE_ONLY_ERR.to_owned(),
                }));
            }
            continue;
        }
        let prepared = match match (target.data_stream.as_deref(), input.source_str) {
            (Some(ds), Some(raw_str)) => mapping_engine.prepare_document_utf8_for_data_stream(
                &shard.name,
                &ds.name,
                &ds.timestamp_field,
                mapping,
                settings,
                0,
                raw_str,
                &mut scratch,
            ),
            (Some(ds), None) => mapping_engine.prepare_document_for_data_stream(
                &shard.name,
                &ds.name,
                &ds.timestamp_field,
                mapping,
                settings,
                0,
                &input.source,
                &mut scratch,
            ),
            (None, Some(raw_str)) => mapping_engine
                .prepare_document_utf8_with_scratch_and_settings(
                    &shard.name,
                    mapping,
                    settings,
                    0,
                    raw_str,
                    &mut scratch,
                ),
            (None, None) => mapping_engine.prepare_document_with_scratch_and_settings(
                &shard.name,
                mapping,
                settings,
                0,
                &input.source,
                &mut scratch,
            ),
        }
        .map_err(normalize_mapping_limit_error)
        {
            Ok(prepared) => prepared,
            Err(err) => {
                if let QuorixError::Parsing {
                    reason,
                    line,
                    col,
                    caused_by,
                } = err
                {
                    let prefixed = if reason.starts_with(crate::sax::parser::XCONTENT_PARSE_PREFIX)
                    {
                        reason
                    } else {
                        format!("{}{reason}", crate::sax::parser::XCONTENT_PARSE_PREFIX)
                    };
                    out.push(BulkIndexOutcome::Failed(QuorixError::Parsing {
                        reason: prefixed,
                        line,
                        col,
                        caused_by,
                    }));
                } else {
                    out.push(BulkIndexOutcome::Failed(name_document(
                        shard,
                        input.id.as_deref(),
                        err,
                    )));
                }
                continue;
            }
        };
        if prepared.discovered_delta.is_some() || scratch.has_duplicate_keys() {
            out.push(BulkIndexOutcome::NeedsSequential);
            if preserve_order_on_fallback {
                deferred_rest = true;
            }
            continue;
        }
        let Some(mut fields) = resolve_dwpt_fields_snapshot(registry, &prepared) else {
            out.push(BulkIndexOutcome::NeedsSequential);
            if preserve_order_on_fallback {
                deferred_rest = true;
            }
            continue;
        };
        let companion_terms = if let Some(analyzers) = target.completion_analyzers.as_deref() {
            match build_completion_companion_terms(&prepared, mapping, analyzers) {
                Ok(terms) => terms,
                Err(err) => {
                    out.push(BulkIndexOutcome::Failed(name_document(
                        shard,
                        input.id.as_deref(),
                        err,
                    )));
                    continue;
                }
            }
        } else {
            Vec::new()
        };
        let mut resolved_companions = Vec::with_capacity(companion_terms.len());
        let mut missing_companion = false;
        for (name, val) in companion_terms {
            let Some(fid) = registry.get(&name) else {
                missing_companion = true;
                break;
            };
            resolved_companions.push((fid, name, val));
        }
        if missing_companion {
            out.push(BulkIndexOutcome::NeedsSequential);
            if preserve_order_on_fallback {
                deferred_rest = true;
            }
            continue;
        }
        for (fid, name, val) in &resolved_companions {
            fields.push((*fid, name.as_str(), DwptFieldValue::Keyword(val.as_str())));
        }
        let doc_id = match doc_id_for_write(
            input.id.as_deref(),
            input.auto_id,
            input.generated_id,
            &shard.pool,
        ) {
            Ok(doc_id) => doc_id,
            Err(err) => {
                out.push(BulkIndexOutcome::Failed(QuorixError::from(err)));
                continue;
            }
        };
        let doc = DwptDocument {
            id: doc_id,
            op_type: if input.create_only {
                DocOpType::Create
            } else {
                DocOpType::Index
            },
            concurrency: input.concurrency,
            primary_term: PrimaryTerm::new(shard.repl.term()),
            fields: &fields,
            raw_source: &input.source,
        };
        match batch.index_document(&doc) {
            Ok(res) => {
                let flushed = res.auto_flushed_bytes > 0;
                out.push(BulkIndexOutcome::Indexed {
                    outcome: WriteOutcome {
                        index: shard.name.clone(),
                        shard: shard.key.shard,
                        id: res.id,
                        version: res.version,
                        result: match res.result {
                            IndexResultKind::Created => WriteResult::Created,
                            IndexResultKind::Updated => WriteResult::Updated,
                        },
                        seq_no: res.seq_no.as_i64(),
                        primary_term: res.primary_term.as_u64(),
                        forced_refresh: false,
                        shards: ShardAck::single(),
                    },
                    flushed,
                });
            }
            Err(err) => out.push(BulkIndexOutcome::Failed(err)),
        }
    }
    out
}

impl SingleNodeEngine {
    /// Resolves an index, write alias, or data stream into hoisted [`BulkIndexTarget`]s (one per
    /// physical shard unit) for the parallel `_bulk` fast path. Returns `Ok(None)` when the
    /// request must fall back to the sequential write path (missing index or unsupported rules).
    pub(crate) fn prepare_bulk_targets(
        &self,
        index: &str,
    ) -> QuorixResult<Option<Vec<Arc<BulkIndexTarget>>>> {
        let (target_name, data_stream) = {
            let state = self.store.current_state();
            if let Some(ds) = state.data_stream(index) {
                let Some(backing_index) = ds.current_write_index() else {
                    return Ok(None);
                };
                (
                    backing_index.to_owned(),
                    Some(Arc::new(DataStreamBulkTarget {
                        name: ds.name.clone(),
                        timestamp_field: ds.timestamp_field.clone(),
                        expected_generation: ds.generation,
                    })),
                )
            } else if crate::routing_ops::alias_sets_routing(&state, index) {
                return Ok(None);
            } else {
                drop(state);
                let name = match self.resolve_write_alias_target(index)? {
                    Some(target) => target,
                    None => index.to_owned(),
                };
                (name, None)
            }
        };
        let Some(units) = self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&target_name)
            .cloned()
        else {
            return Ok(None);
        };
        if units.is_empty() {
            return Ok(None);
        }
        let metadata = units[0].metadata_snapshot.load_full();
        self.check_write_allowed(&metadata)?;
        let mapping = units[0].unscoped_mapping.load_full();
        // These indices answer to rules the sequential path checks per item.
        if crate::join_field::join_field(&mapping).is_some()
            || crate::doc_checks::is_append_only(&metadata.settings)
            || metadata.mapping.routing_required
            || metadata
                .settings
                .extra
                .contains_key("index.routing_partition_size")
        {
            return Ok(None);
        }
        let unit_count = self.unit_count_for(&metadata);
        let mut out = Vec::with_capacity(units.len());
        for shard in units {
            let unit_mapping = shard.unscoped_mapping.load_full();
            let registry = shard
                .registry
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            let completion_analyzers = mapping_has_completion_fields(&unit_mapping)
                .then(|| self.analyzers_for_index(&shard.name));
            out.push(Arc::new(BulkIndexTarget {
                shard,
                metadata: Arc::clone(&metadata),
                settings: metadata.settings.clone(),
                mapping: unit_mapping,
                registry,
                unit_count,
                data_stream: data_stream.clone(),
                completion_analyzers,
            }));
        }
        Ok(Some(out))
    }

    pub(super) fn data_stream_is_current(&self, target: &BulkIndexTarget) -> bool {
        let Some(ds_target) = target.data_stream.as_deref() else {
            return true;
        };
        self.store
            .current_state()
            .data_stream(&ds_target.name)
            .is_some_and(|ds| {
                ds.generation == ds_target.expected_generation
                    && ds.current_write_index() == Some(target.shard.name.as_str())
            })
    }

    /// Selects the hoisted bulk target for `(id, routing)`.
    /// Returns [`QuorixError::NoLocalCopy`] naming the missing shard when this node does not hold it.
    pub(crate) fn pick_bulk_target(
        targets: &[Arc<BulkIndexTarget>],
        id: &str,
        routing: Option<&str>,
    ) -> QuorixResult<Arc<BulkIndexTarget>> {
        let Some(first) = targets.first() else {
            return Err(QuorixError::NoLocalCopy {
                index: String::new(),
            });
        };
        let unit_count = first.unit_count;
        if unit_count <= 1 {
            return targets
                .iter()
                .find(|t| t.shard.key.shard == 0)
                .cloned()
                .ok_or_else(|| Self::no_local_shard_error(&first.shard.name, 0));
        }
        let wanted = Self::unit_of(&first.metadata, unit_count, id, routing);
        targets
            .iter()
            .find(|t| t.shard.key.shard == wanted)
            .cloned()
            .ok_or_else(|| Self::no_local_shard_error(&first.shard.name, wanted))
    }

    /// Commits a finished shard batch's stats and pending sources under one short `shard.state`
    /// lock and triggers background compaction when an auto-flush occurred.
    pub(super) fn commit_bulk_outcomes(
        &self,
        target: &BulkIndexTarget,
        inputs: &[BulkIndexInput<'_>],
        batch_started: Instant,
        outcomes: &mut Vec<BulkIndexOutcome>,
    ) {
        // Numbers that failed writes consumed become no-ops.
        {
            let _wal_guard = target
                .shard
                .wal_gate
                .read()
                .unwrap_or_else(|e| e.into_inner());
            self.record_burned_seq_nos_locked(&target.shard);
        }
        if let Some(p) = &self.persistence {
            self.drain_async_wal_errors(p.as_ref());
        }
        // Join failure safety: ensure outcomes align 1:1 with inputs.
        if outcomes.len() != inputs.len() {
            outcomes.resize_with(inputs.len(), || {
                BulkIndexOutcome::Failed(internal("bulk indexing worker produced no outcome"))
            });
        }
        let needs_compaction = {
            let mut state = Self::lock(&target.shard);
            let mut flushed_any = false;
            let mut indexed_count = 0u64;
            let mut indexed_bytes = 0u64;
            let mut conflicts = 0u64;
            for (pos, outcome) in outcomes.iter().enumerate() {
                if matches!(
                    outcome,
                    BulkIndexOutcome::Failed(QuorixError::VersionConflict { .. })
                ) {
                    conflicts += 1;
                }
                if let BulkIndexOutcome::Indexed { flushed, .. } = outcome {
                    flushed_any |= *flushed;
                    indexed_count += 1;
                    indexed_bytes += inputs[pos].source.len() as u64;
                }
            }
            target
                .shard
                .stats
                .on_bulk_index(batch_started.elapsed(), indexed_count, indexed_bytes);
            if conflicts > 0 {
                target.shard.stats.on_index_failed(conflicts);
            }
            if flushed_any {
                // Bulk writes serve unrefreshed GETs straight from DWPT buffers rather than
                // duplicating `_source` and `_id` into `state.pending`; only single-doc/replica
                // entries left in `state.pending` need pruning after a flush.
                if !state.pending.is_empty() {
                    let vmap = target.shard.pool.live_version_map();
                    prune_pending_and_shrink(&mut state, &vmap);
                }
            }
            if indexed_count > 0 {
                target
                    .shard
                    .has_unrefreshed_writes
                    .store(true, Ordering::Release);
                target
                    .shard
                    .index_total
                    .fetch_add(indexed_count, Ordering::Relaxed);
            }
            // Flushed segments are merged without waiting for a refresh, which a shard nobody
            // searches defers for as long as the ingest runs.
            flushed_any && Self::background_merge_wanted(&state)
        };
        if needs_compaction {
            self.maybe_spawn_background_compaction(&target.shard);
        }
    }

    pub(super) fn resolve_bulk_outcomes(
        &self,
        target: &BulkIndexTarget,
        inputs: &[BulkIndexInput<'_>],
        outcomes: Vec<BulkIndexOutcome>,
        mut wal_batch: Option<&mut WriteBatch>,
    ) -> Vec<(BulkIndexOutcome, usize)> {
        let mut resolved: Vec<(BulkIndexOutcome, usize)> = Vec::with_capacity(outcomes.len());
        for (input, outcome) in inputs.iter().zip(outcomes) {
            match outcome {
                BulkIndexOutcome::NeedsSequential => {
                    let opts = WriteOptions {
                        create_only: input.create_only,
                        if_seq_no: input.if_seq_no,
                        if_primary_term: input.if_primary_term,
                        version: input.version,
                        version_type: input.version_type.clone(),
                        refresh: RefreshPolicy::None,
                        routing: None,
                        pipeline: Some("_none".to_owned()),
                        pipeline_done: true,
                        generated_id: input.generated_id,
                        user: None,
                        wait_for_active_shards: None,
                        timeout: None,
                        ..Default::default()
                    };
                    let target_name = target
                        .data_stream
                        .as_deref()
                        .map_or(target.shard.name.as_str(), |ds| ds.name.as_str());
                    let result = self.index_doc_canonical_with_auto_id(
                        target_name,
                        input.id.as_deref(),
                        input.auto_id,
                        &input.source,
                        &opts,
                        wal_batch.as_deref_mut(),
                    );
                    let flush_gen = wal_batch.as_deref().map_or(0, |b| b.flushes.len());
                    resolved.push((
                        match result {
                            Ok(outcome) => BulkIndexOutcome::Done(outcome),
                            Err(err) => BulkIndexOutcome::Failed(err),
                        },
                        flush_gen,
                    ));
                }
                other => {
                    if let BulkIndexOutcome::Indexed {
                        outcome: out,
                        flushed,
                    } = other
                    {
                        let flush_gen = if let Some(batch) = wal_batch.as_deref_mut() {
                            batch
                                .touched
                                .insert((target.shard.name.clone(), target.shard.key.shard));
                            self.record_index_op_bytes(
                                batch,
                                &target.shard,
                                &out,
                                &input.source,
                                None,
                                true,
                            );
                            batch.flushes.len()
                        } else {
                            0
                        };
                        resolved.push((
                            BulkIndexOutcome::Indexed {
                                outcome: out,
                                flushed,
                            },
                            flush_gen,
                        ));
                    } else {
                        resolved.push((other, 0));
                    }
                }
            }
        }
        resolved
    }

    /// Runs `task(idx)` for every `idx` in `0..count` across at most `max_workers` workers
    /// sharing the bounded `Write` pool (including the calling thread), never spawning threads
    /// per shard and never touching the `Search` pool.
    pub(super) fn run_indexed_on_write_pool<F>(&self, count: usize, max_workers: usize, task: F)
    where
        F: Fn(usize) + Send + Sync + 'static,
    {
        if count == 0 {
            return;
        }
        let task = Arc::new(task);
        let pool = self.pools.pool(PoolKind::Write);
        let extra = max_workers
            .min(pool.config().threads)
            .min(count)
            .saturating_sub(1);
        if extra == 0 {
            for idx in 0..count {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| task(idx)));
            }
            return;
        }
        let next = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::with_capacity(extra);
        for _ in 0..extra {
            let next = Arc::clone(&next);
            let task = Arc::clone(&task);
            if let Ok(handle) = pool.try_execute(move || {
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= count {
                        break;
                    }
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| task(idx)));
                }
            }) {
                handles.push(handle);
            }
        }
        loop {
            let idx = next.fetch_add(1, Ordering::Relaxed);
            if idx >= count {
                break;
            }
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| task(idx)));
        }
        for handle in handles {
            let _ = handle.wait();
        }
    }

    /// Indexes multiple shard groups of one `_bulk` request concurrently on the bounded `Write`
    /// pool. Permits are acquired in waves on the coordinator thread so a wait on one shard
    /// always flushes and releases previously held permits first (never blocking a drain).
    pub(crate) fn bulk_index_groups(
        &self,
        groups: Vec<BulkGroup<'_>>,
        wal_batch: &mut WriteBatch,
    ) -> Vec<Vec<(BulkIndexOutcome, usize)>> {
        struct InFlight;
        impl Drop for InFlight {
            fn drop(&mut self) {
                BULK_REQUESTS_IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let mut results: Vec<Option<Vec<(BulkIndexOutcome, usize)>>> =
            (0..groups.len()).map(|_| None).collect();
        let mut next_group = 0usize;
        while next_group < groups.len() {
            let mut wave: Vec<usize> = Vec::new();
            let mut need_flush_before_wait = false;
            while next_group < groups.len() {
                let idx = next_group;
                if !self.data_stream_is_current(&groups[idx].target) {
                    let g = &groups[idx];
                    let fallback = (0..g.inputs.len())
                        .map(|_| BulkIndexOutcome::NeedsSequential)
                        .collect();
                    results[idx] = Some(self.resolve_bulk_outcomes(
                        &g.target,
                        &g.inputs,
                        fallback,
                        Some(wal_batch),
                    ));
                    next_group += 1;
                    continue;
                }
                let shard = &groups[idx].target.shard;
                if wal_batch.permits.is_empty() && wave.is_empty() {
                    match self.begin_primary_write(wal_batch, shard, &WriteOptions::default()) {
                        Ok(()) => {
                            wave.push(idx);
                            next_group += 1;
                        }
                        Err(err) => {
                            results[idx] = Some(
                                groups[idx]
                                    .inputs
                                    .iter()
                                    .map(|_| (BulkIndexOutcome::Failed(err.clone()), 0))
                                    .collect(),
                            );
                            next_group += 1;
                        }
                    }
                } else {
                    match self.try_begin_primary_write_now(wal_batch, shard) {
                        Ok(()) => {
                            wave.push(idx);
                            next_group += 1;
                        }
                        Err(QuorixError::UnavailableShards { .. }) => {
                            // Never wait for this shard while holding permits for earlier shards.
                            need_flush_before_wait = true;
                            break;
                        }
                        Err(err) => {
                            results[idx] = Some(
                                groups[idx]
                                    .inputs
                                    .iter()
                                    .map(|_| (BulkIndexOutcome::Failed(err.clone()), 0))
                                    .collect(),
                            );
                            next_group += 1;
                        }
                    }
                }
            }
            if !wave.is_empty() {
                let in_flight = BULK_REQUESTS_IN_FLIGHT.fetch_add(1, Ordering::AcqRel) + 1;
                let _in_flight = InFlight;
                let cores = quorix_query::parallel::available_cores().clamp(2, 8);
                let workers = (cores / in_flight).min(wave.len()).max(1);
                let wave_outcomes: Vec<Vec<BulkIndexOutcome>> = if workers <= 1 {
                    wave.iter()
                        .map(|&idx| {
                            let group = &groups[idx];
                            let started = Instant::now();
                            let _write = group.target.shard.pool.begin_write();
                            let mut out = run_bulk_worker(&group.target, &group.inputs, true);
                            self.commit_bulk_outcomes(
                                &group.target,
                                &group.inputs,
                                started,
                                &mut out,
                            );
                            if quorix_common::memory_trim::pressure_active()
                                && quorix_common::memory_trim::collect_requested()
                            {
                                quorix_common::memory_trim::run_requested_collect();
                            }
                            out
                        })
                        .collect()
                } else {
                    let jobs: Arc<Vec<(Arc<BulkIndexTarget>, Vec<BulkIndexInput<'static>>)>> =
                        Arc::new(
                            wave.iter()
                                .map(|&idx| {
                                    let g = &groups[idx];
                                    (
                                        Arc::clone(&g.target),
                                        g.inputs.iter().map(BulkIndexInput::to_static).collect(),
                                    )
                                })
                                .collect(),
                        );
                    type WaveOutcomeSlot = Mutex<Option<(Instant, Vec<BulkIndexOutcome>)>>;
                    let slots: Arc<Vec<WaveOutcomeSlot>> =
                        Arc::new((0..wave.len()).map(|_| Mutex::new(None)).collect());
                    let job_ref = Arc::clone(&jobs);
                    let slot_ref = Arc::clone(&slots);
                    self.run_indexed_on_write_pool(wave.len(), workers, move |pos| {
                        let started = Instant::now();
                        let (target, inputs) = &job_ref[pos];
                        let _write = target.shard.pool.begin_write();
                        let out = run_bulk_worker(target, inputs, true);
                        *slot_ref[pos].lock().unwrap_or_else(|p| p.into_inner()) =
                            Some((started, out));
                    });
                    wave.iter()
                        .enumerate()
                        .map(|(pos, &idx)| {
                            let group = &groups[idx];
                            let (started, mut out) = slots[pos]
                                .lock()
                                .unwrap_or_else(|p| p.into_inner())
                                .take()
                                .unwrap_or_else(|| {
                                    (
                                        Instant::now(),
                                        group
                                            .inputs
                                            .iter()
                                            .map(|_| {
                                                BulkIndexOutcome::Failed(internal(
                                                    "bulk indexing worker panicked",
                                                ))
                                            })
                                            .collect(),
                                    )
                                });
                            self.commit_bulk_outcomes(
                                &group.target,
                                &group.inputs,
                                started,
                                &mut out,
                            );
                            if quorix_common::memory_trim::pressure_active()
                                && quorix_common::memory_trim::collect_requested()
                            {
                                quorix_common::memory_trim::run_requested_collect();
                            }
                            out
                        })
                        .collect()
                };
                for (&idx, out) in wave.iter().zip(wave_outcomes) {
                    let group = &groups[idx];
                    results[idx] = Some(self.resolve_bulk_outcomes(
                        &group.target,
                        &group.inputs,
                        out,
                        Some(wal_batch),
                    ));
                }
            }
            if need_flush_before_wait && let Err(err) = self.flush_partial_batch(wal_batch) {
                for rem in next_group..groups.len() {
                    if results[rem].is_none() {
                        results[rem] = Some(
                            groups[rem]
                                .inputs
                                .iter()
                                .map(|_| (BulkIndexOutcome::Failed(err.clone()), 0))
                                .collect(),
                        );
                    }
                }
                break;
            }
        }
        results
            .into_iter()
            .zip(&groups)
            .map(|(res, g)| {
                res.unwrap_or_else(|| {
                    g.inputs
                        .iter()
                        .map(|_| (BulkIndexOutcome::Failed(internal("bulk group missing")), 0))
                        .collect()
                })
            })
            .collect()
    }

    /// Refreshes multiple touched shard units on the shared bounded `Write` pool.
    pub(crate) fn refresh_units_parallel(&self, units: &[(String, u32)]) -> QuorixResult<()> {
        if units.len() <= 1 {
            for (index, unit) in units {
                match self.refresh_unit_number(index, *unit) {
                    Ok(()) | Err(QuorixError::IndexNotFound { .. }) => {}
                    Err(err) => return Err(err),
                }
            }
            return Ok(());
        }
        let mut shards = Vec::with_capacity(units.len());
        for (index, unit) in units {
            match self.shard_unit(index, *unit) {
                Ok(shard) => shards.push(shard),
                Err(QuorixError::IndexNotFound { .. }) => {}
                Err(err) => return Err(err),
            }
        }
        if shards.len() <= 1 {
            for shard in &shards {
                match self.refresh_shard(shard) {
                    Ok(()) | Err(QuorixError::IndexNotFound { .. }) => {}
                    Err(err) => return Err(err),
                }
            }
            return Ok(());
        }
        let cores = quorix_query::parallel::available_cores().clamp(2, 8);
        let first_err: Arc<Mutex<Option<QuorixError>>> = Arc::new(Mutex::new(None));
        let compact_shards: Arc<Mutex<Vec<Arc<IndexShard>>>> = Arc::new(Mutex::new(Vec::new()));
        let persistence = self.persistence.clone();
        let shards_arc = Arc::new(shards);
        let err_ref = Arc::clone(&first_err);
        let compact_ref = Arc::clone(&compact_shards);
        let count = shards_arc.len();
        self.run_indexed_on_write_pool(count, cores.min(count), move |idx| {
            let shard = &shards_arc[idx];
            let res = {
                let refresh_guard = shard.lock_refresh();
                let closed = {
                    let state = Self::lock(shard);
                    crate::indices_ops::check_not_closed(&state.metadata)
                };
                match closed {
                    Ok(()) => Self::run_refresh_with_guard(
                        shard,
                        &refresh_guard,
                        persistence.as_deref(),
                        false,
                    ),
                    Err(err) => Err(err),
                }
            };
            match res {
                Ok(needs_compaction) => {
                    if needs_compaction {
                        compact_ref
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .push(Arc::clone(shard));
                    }
                }
                Err(QuorixError::IndexNotFound { .. }) => {}
                Err(err) => {
                    let mut slot = err_ref.lock().unwrap_or_else(|p| p.into_inner());
                    if slot.is_none() {
                        *slot = Some(err);
                    }
                }
            }
        });
        for shard in compact_shards
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .drain(..)
        {
            self.maybe_spawn_background_compaction(&shard);
        }
        if let Some(err) = first_err.lock().unwrap_or_else(|p| p.into_inner()).take() {
            return Err(err);
        }
        Ok(())
    }

    /// Indexes a `_bulk` group against one hoisted target: prepares documents and runs
    /// `DwptPool::index_document` concurrently across the long-lived `write` pool workers (no
    /// `ShardState` lock held), then commits state/pending/WAL metadata in item order. Documents
    /// that discover new dynamic mapping fields fall back to the sequential path.
    /// Each outcome is paired with the flush generation in `wal_batch.flushes` that will report
    /// its WAL error and replication ack.
    pub(crate) fn bulk_index_documents(
        &self,
        target: &Arc<BulkIndexTarget>,
        inputs: &[BulkIndexInput<'_>],
        mut wal_batch: Option<&mut WriteBatch>,
    ) -> Vec<(BulkIndexOutcome, usize)> {
        // Each worker needs enough documents to amortize the hand-off, and concurrent bulk
        // requests already saturate the shard's DWPT slots: fanning every small request out to
        // all cores only oversubscribes threads that then queue on DWPT checkout.
        const MIN_DOCS_PER_WORKER: usize = 128;
        struct InFlight;
        impl Drop for InFlight {
            fn drop(&mut self) {
                BULK_REQUESTS_IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
            }
        }
        if inputs.is_empty() {
            return Vec::new();
        }
        if !self.data_stream_is_current(target) {
            let fallback = (0..inputs.len())
                .map(|_| BulkIndexOutcome::NeedsSequential)
                .collect();
            return self.resolve_bulk_outcomes(target, inputs, fallback, wal_batch);
        }
        let batch_started = Instant::now();
        if let Some(batch) = wal_batch.as_deref_mut()
            && let Err(err) =
                self.begin_primary_write(batch, &target.shard, &WriteOptions::default())
        {
            return inputs
                .iter()
                .map(|_| (BulkIndexOutcome::Failed(err.clone()), 0))
                .collect();
        }
        let in_flight = BULK_REQUESTS_IN_FLIGHT.fetch_add(1, Ordering::AcqRel) + 1;
        let _in_flight = InFlight;
        let cores = quorix_query::parallel::available_cores().clamp(2, 8);
        let workers = (cores / in_flight)
            .min(inputs.len() / MIN_DOCS_PER_WORKER)
            .max(1);
        let mut outcomes: Vec<BulkIndexOutcome> = if workers <= 1 {
            let _write = target.shard.pool.begin_write();
            run_bulk_worker(target, inputs, true)
        } else {
            self.run_bulk_chunks(target, inputs, workers)
        };
        self.commit_bulk_outcomes(target, inputs, batch_started, &mut outcomes);
        self.resolve_bulk_outcomes(target, inputs, outcomes, wal_batch)
    }

    /// Executes a batch of pre-validated deletes targeting one shard unit through the same write
    /// permit, metadata checks, WAL batch, and replication path as sequential deletes, parallelizing
    /// `LiveVersionMap` mutations across the `write` pool when the batch is large enough.
    pub(crate) fn bulk_delete_documents(
        &self,
        target: &Arc<BulkIndexTarget>,
        inputs: &[BulkDeleteInput<'_>],
        wal_batch: &mut WriteBatch,
    ) -> Vec<(QuorixResult<WriteOutcome>, usize, bool)> {
        // Matches `bulk_index_documents` (`MIN_DOCS_PER_WORKER = 128` since 1.1.2): parallel chunks
        // can interleave `_seq_no` within one shard without changing any document outcome.
        const MIN_DELETES_PER_WORKER: usize = 128;
        if inputs.is_empty() {
            return Vec::new();
        }
        if target.data_stream.is_some() {
            let err = QuorixError::IllegalArgument {
                reason: DATA_STREAM_CREATE_ONLY_ERR.to_owned(),
            };
            return inputs
                .iter()
                .map(|_| (Err(err.clone()), 0, false))
                .collect();
        }
        if let Err(err) =
            self.begin_primary_write(wal_batch, &target.shard, &WriteOptions::default())
        {
            return inputs
                .iter()
                .map(|_| (Err(err.clone()), 0, false))
                .collect();
        }
        let flush_gen = wal_batch.flushes.len();
        let shard = &target.shard;
        {
            let state = Self::lock(shard);
            if let Err(err) = self.check_write_allowed(&state.metadata).and_then(|()| {
                crate::doc_checks::check_append_only(&state.metadata, "DELETE", None)
            }) {
                return inputs
                    .iter()
                    .map(|_| (Err(err.clone()), flush_gen, false))
                    .collect();
            }
        }
        let primary_term = PrimaryTerm::new(shard.repl.term());
        let vmap = shard.pool.live_version_map();
        let pool = Arc::clone(&shard.pool);
        let cores = quorix_query::parallel::available_cores().clamp(2, 8);
        let workers = cores.min(inputs.len() / MIN_DELETES_PER_WORKER).max(1);
        let results: Vec<QuorixResult<_>> = if workers <= 1 {
            inputs
                .iter()
                .map(|input| pool.delete_document(input.id, primary_term, input.concurrency))
                .collect()
        } else {
            let chunk_size = inputs.len().div_ceil(workers);
            let chunks: Vec<Vec<(String, ConcurrencyCheck)>> = inputs
                .chunks(chunk_size)
                .map(|c| {
                    c.iter()
                        .map(|input| (input.id.to_owned(), input.concurrency))
                        .collect()
                })
                .collect();
            let slots: Arc<Vec<Mutex<Option<Vec<QuorixResult<_>>>>>> =
                Arc::new((0..chunks.len()).map(|_| Mutex::new(None)).collect());
            let chunks_ref = Arc::new(chunks);
            let chunks_worker = Arc::clone(&chunks_ref);
            let slots_ref = Arc::clone(&slots);
            self.run_indexed_on_write_pool(chunks_ref.len(), workers, move |pos| {
                let done: Vec<QuorixResult<_>> = chunks_worker[pos]
                    .iter()
                    .map(|(id, concurrency)| pool.delete_document(id, primary_term, *concurrency))
                    .collect();
                *slots_ref[pos].lock().unwrap_or_else(|p| p.into_inner()) = Some(done);
            });
            let mut merged = Vec::with_capacity(inputs.len());
            for (pos, chunk) in chunks_ref.iter().enumerate() {
                match slots[pos].lock().unwrap_or_else(|p| p.into_inner()).take() {
                    Some(done) => merged.extend(done),
                    None => {
                        for _ in chunk {
                            merged.push(Err(internal("bulk delete worker panicked")));
                        }
                    }
                }
            }
            merged
        };
        let fallback_seq_no = vmap
            .max_seq_no()
            .as_i64()
            .max(SeqNo::NO_OPS_PERFORMED.as_i64());
        let mut out = Vec::with_capacity(inputs.len());
        let mut any_error = false;
        let mut sequenced_count = 0u64;
        let mut deleted_ids: Vec<&str> = Vec::new();
        let mut total_bytes = 0u64;
        for (input, res) in inputs.iter().zip(results) {
            match res {
                Ok(res) => {
                    let assigned = res.seq_no.is_assigned();
                    let seq_no = if assigned {
                        res.seq_no.as_i64()
                    } else {
                        fallback_seq_no
                    };
                    let outcome = WriteOutcome {
                        index: shard.name.clone(),
                        shard: shard.key.shard,
                        id: input.id.to_owned(),
                        version: res.version,
                        result: match res.result {
                            DeleteResultKind::Deleted => WriteResult::Deleted,
                            DeleteResultKind::NotFound => WriteResult::NotFound,
                        },
                        seq_no,
                        primary_term: res.primary_term.as_u64(),
                        forced_refresh: false,
                        shards: ShardAck::single(),
                    };
                    if assigned {
                        sequenced_count += 1;
                        total_bytes += input.id.len() as u64 + 32;
                        deleted_ids.push(input.id);
                        wal_batch
                            .touched
                            .insert((shard.name.clone(), shard.key.shard));
                        self.record_delete_op(wal_batch, shard, &outcome, true);
                    }
                    out.push((Ok(outcome), flush_gen, assigned));
                }
                Err(err) => {
                    any_error = true;
                    out.push((Err(err), flush_gen, false));
                }
            }
        }
        if !deleted_ids.is_empty() {
            let mut state = Self::lock(shard);
            if !state.pending.is_empty() {
                for id in deleted_ids {
                    state.pending.remove(id);
                }
            }
        }
        if sequenced_count > 0 {
            shard.has_unrefreshed_writes.store(true, Ordering::Release);
            shard
                .delete_total
                .fetch_add(sequenced_count, Ordering::Relaxed);
            shard.stats.on_delete(Duration::ZERO, total_bytes);
        }
        if any_error {
            {
                let _wal_guard = shard.wal_gate.read().unwrap_or_else(|e| e.into_inner());
                self.record_burned_seq_nos_locked(shard);
            }
            if let Some(p) = &self.persistence {
                self.drain_async_wal_errors(p.as_ref());
            }
        }
        out
    }

    /// Splits `inputs` into `workers` contiguous chunks and runs them concurrently: all chunks
    /// but the last go to the `write` pool, the calling thread processes the last one itself, and
    /// a chunk the pool rejects (queue full) also runs on the calling thread. Outcomes are
    /// concatenated in chunk order, so they stay aligned with `inputs`; a panicking chunk fails
    /// only its own items.
    pub(super) fn run_bulk_chunks(
        &self,
        target: &Arc<BulkIndexTarget>,
        inputs: &[BulkIndexInput<'_>],
        workers: usize,
    ) -> Vec<BulkIndexOutcome> {
        enum Part {
            Pooled(quorix_common::TaskHandle<Vec<BulkIndexOutcome>>, usize),
            Ready(Vec<BulkIndexOutcome>),
        }
        let pool = self.pools.pool(PoolKind::Write);
        let workers = workers.min(pool.config().threads + 1).max(1);
        let chunk_size = inputs.len().div_ceil(workers);
        let chunks: Vec<&[BulkIndexInput<'_>]> = inputs.chunks(chunk_size).collect();
        let last = chunks.len() - 1;
        let mut parts: Vec<Option<Part>> = Vec::with_capacity(chunks.len());
        for chunk in &chunks[..last] {
            let owned: Vec<BulkIndexInput<'static>> =
                chunk.iter().map(BulkIndexInput::to_static).collect();
            let worker_target = Arc::clone(target);
            parts.push(
                pool.try_execute(move || run_bulk_worker(&worker_target, &owned, false))
                    .ok()
                    .map(|handle| Part::Pooled(handle, chunk.len())),
            );
        }
        parts.push(None);
        // Rejected chunks and the last chunk run here while the pool works on the others.
        for (part, chunk) in parts.iter_mut().zip(&chunks) {
            if part.is_none() {
                *part = Some(Part::Ready(
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        run_bulk_worker(target, chunk, false)
                    }))
                    .unwrap_or_else(|_| {
                        (0..chunk.len())
                            .map(|_| {
                                BulkIndexOutcome::Failed(internal("bulk indexing worker panicked"))
                            })
                            .collect()
                    }),
                ));
            }
        }
        let mut merged = Vec::with_capacity(inputs.len());
        for part in parts.into_iter().flatten() {
            match part {
                Part::Ready(done) => merged.extend(done),
                Part::Pooled(handle, len) => match handle.wait() {
                    Ok(done) => merged.extend(done),
                    Err(_) => {
                        for _ in 0..len {
                            merged.push(BulkIndexOutcome::Failed(internal(
                                "bulk indexing worker panicked",
                            )));
                        }
                    }
                },
            }
        }
        merged
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_read_only_allow_delete_block_refuses_the_bulk_fast_path_until_it_is_removed() {
        let engine = SingleNodeEngine::new().expect("engine");
        engine.create_index("flood-bulk", b"{}").expect("create");
        let set_block = |value: Option<&str>| {
            let extra = BTreeMap::from([(
                "index.blocks.read_only_allow_delete".to_owned(),
                value.map(str::to_owned),
            )]);
            engine
                .update_settings(
                    "flood-bulk",
                    IndexSettingsUpdate {
                        extra,
                        ..Default::default()
                    },
                )
                .expect("update the block");
        };
        set_block(Some("true"));
        let err = match engine.prepare_bulk_targets("flood-bulk") {
            Ok(_) => panic!("blocked index must reject prepare_bulk_targets"),
            Err(err) => err,
        };
        assert!(matches!(err, QuorixError::ClusterBlock { .. }), "{err:?}");
        set_block(None);
        assert!(
            engine
                .prepare_bulk_targets("flood-bulk")
                .expect("unblocked prepare")
                .is_some()
        );
    }

    #[test]
    fn bulk_post_write_auto_flush_error_still_indexes_wal_and_returns_ok() {
        let p = FaultyPersistence::new(true);
        let store = Arc::new(LocalWalMetadataStore::in_memory(fresh_uuid(), "bw-test"));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("thread pools"));
        let engine = SingleNodeEngine::with_store_and_persistence(
            store,
            pools,
            512 * 1024,
            Some(Arc::clone(&p) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        engine
            .create_index(
                "bw",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        let target = engine
            .prepare_bulk_targets("bw")
            .expect("target")
            .expect("exists")
            .into_iter()
            .next()
            .expect("unit 0");
        let shard = Arc::clone(&target.shard);
        engine
            .index_doc(
                "bw",
                Some("seed"),
                br#"{"t":"seed"}"#,
                &WriteOptions::default(),
            )
            .expect("seed mapping for bulk fast path");
        let target = engine
            .prepare_bulk_targets("bw")
            .expect("target")
            .expect("exists")
            .into_iter()
            .next()
            .expect("unit 0");
        p.state().fail_write_all = true;

        // Index modest docs with unique text tokens until post-write auto-flush fires and fails.
        let mut wal_batch = WriteBatch::default();
        let mut triggered_id: Option<String> = None;
        let bodies: Vec<Vec<u8>> = (0..200)
            .map(|i| {
                let words: String = (0..120).map(|j| format!("t{i}_{j} ")).collect();
                format!(r#"{{"t":"{words}"}}"#).into_bytes()
            })
            .collect();
        for (i, body) in bodies.iter().enumerate() {
            let id = format!("b{i}");
            let input = [BulkIndexInput {
                source: Bytes::copy_from_slice(body),
                source_str: None,
                id: Some(Cow::Borrowed(&id)),
                auto_id: None,
                generated_id: false,
                create_only: false,
                if_seq_no: None,
                if_primary_term: None,
                version: None,
                version_type: None,
                concurrency: ConcurrencyCheck::None,
            }];
            let before = shard.pool.stats().auto_flush_failures;
            let outcomes = engine.bulk_index_documents(&target, &input, Some(&mut wal_batch));
            if shard.pool.stats().auto_flush_failures > before {
                assert!(
                    matches!(outcomes[0].0, BulkIndexOutcome::Indexed { .. }),
                    "item triggering post-write auto-flush error must still be Indexed and WAL-recorded: {}",
                    match &outcomes[0].0 {
                        BulkIndexOutcome::Failed(err) => format!("Failed({err})"),
                        BulkIndexOutcome::NeedsSequential => "NeedsSequential".to_owned(),
                        BulkIndexOutcome::Indexed { .. } | BulkIndexOutcome::Done(_) => {
                            "unexpected".to_owned()
                        }
                    }
                );
                assert!(
                    wal_batch.touched.contains(&("bw".to_owned(), 0)),
                    "WAL batch must record the indexed item"
                );
                triggered_id = Some(id);
                break;
            }
        }
        let triggered_id = triggered_id.expect("expected post-write auto-flush failure");
        p.state().fail_write_all = false;
        engine.refresh_index("bw").expect("recovery refresh");
        assert!(
            engine
                .get_doc("bw", &triggered_id, false, false)
                .expect("get triggered")
                .is_some()
        );
    }

    #[test]
    fn bulk_auto_flush_interleaved_with_refresh_does_not_double_count_store_size() {
        let p = FaultyPersistence::new(true);
        let store = Arc::new(LocalWalMetadataStore::in_memory(
            fresh_uuid(),
            "sz-bulk-test",
        ));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("thread pools"));
        let engine = SingleNodeEngine::with_store_and_persistence(
            store,
            pools,
            512 * 1024,
            Some(Arc::clone(&p) as Arc<dyn NodePersistence>),
        )
        .expect("engine");
        engine
            .create_index(
                "sz_bulk",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"}}"#,
            )
            .expect("create");
        engine
            .index_doc(
                "sz_bulk",
                Some("seed"),
                br#"{"t":"seed"}"#,
                &WriteOptions::default(),
            )
            .expect("seed mapping");
        let target = engine
            .prepare_bulk_targets("sz_bulk")
            .expect("target")
            .expect("exists")
            .into_iter()
            .next()
            .expect("unit 0");
        let bodies: Vec<Vec<u8>> = (0..200)
            .map(|i| {
                let words: String = (0..120).map(|j| format!("w{i}_{j} ")).collect();
                format!(r#"{{"t":"{words}"}}"#).into_bytes()
            })
            .collect();
        let mut flushed_batch: Option<(Vec<BulkIndexInput<'_>>, Vec<BulkIndexOutcome>)> = None;
        for (i, body) in bodies.iter().enumerate() {
            let id = format!("b{i}");
            let input = vec![BulkIndexInput {
                source: Bytes::copy_from_slice(body),
                source_str: None,
                id: Some(Cow::Owned(id)),
                auto_id: None,
                generated_id: false,
                create_only: false,
                if_seq_no: None,
                if_primary_term: None,
                version: None,
                version_type: None,
                concurrency: ConcurrencyCheck::None,
            }];
            let _write = target.shard.pool.begin_write();
            let mut outcomes = run_bulk_worker(&target, &input, true);
            if outcomes
                .iter()
                .any(|o| matches!(o, BulkIndexOutcome::Indexed { flushed: true, .. }))
            {
                flushed_batch = Some((input, outcomes));
                break;
            }
            engine.commit_bulk_outcomes(&target, &input, Instant::now(), &mut outcomes);
        }
        let (input, mut outcomes) =
            flushed_batch.expect("expected bulk worker auto-flush before commit_bulk_outcomes");
        assert!(p.bytes_on_disk() > 0);
        assert_eq!(
            engine
                .index_stats("sz_bulk")
                .expect("stats")
                .store_size_bytes,
            p.bytes_on_disk(),
            "an auto-flushed segment counts before its bulk request is finished"
        );
        // Simulate a refresh registering the auto-flushed segment before commit_bulk_outcomes runs.
        engine
            .refresh_index("sz_bulk")
            .expect("intervening refresh");
        let expected = {
            let state = SingleNodeEngine::lock(&target.shard);
            let sum: u64 = state.segments.iter().map(|s| s.qseg_bytes_len).sum();
            assert!(sum > 0, "refresh must have registered the flushed segment");
            assert_eq!(state.sink.unregistered_bytes(), 0);
            assert_eq!(state.store_size_bytes(), sum);
            sum
        };
        engine.commit_bulk_outcomes(&target, &input, Instant::now(), &mut outcomes);
        let state = SingleNodeEngine::lock(&target.shard);
        assert_eq!(
            state.store_size_bytes(),
            expected,
            "commit_bulk_outcomes must not count a segment already registered by refresh twice"
        );
    }
}
