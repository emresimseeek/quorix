use super::*;

/// Default and final pipeline of an index.
pub(crate) type UpdatePipelines = (Option<String>, Option<String>);

/// Outcome of an update whose document a pipeline dropped.
pub(crate) fn dropped_update_outcome(index: &str, id: &str) -> WriteOutcome {
    WriteOutcome {
        index: index.to_owned(),
        shard: 0,
        id: id.to_owned(),
        version: 0,
        result: WriteResult::Noop,
        seq_no: -1,
        primary_term: 0,
        forced_refresh: false,
        shards: ShardAck::single(),
    }
}

impl SingleNodeEngine {
    /// The user ingest pipelines of `index`, `None` when it has none. Must be called before the
    /// shard is locked.
    pub(crate) fn update_pipelines(
        &self,
        index: &str,
        requested: Option<&str>,
    ) -> Option<UpdatePipelines> {
        let (initial, final_p) = self.resolve_ingest_pipelines(index, requested);
        (initial.is_some() || final_p.is_some()).then_some((initial, final_p))
    }

    /// Runs `pipelines` over `source` (without semantic fields). Returns `None` when a processor
    /// dropped the document.
    pub(crate) fn run_update_pipelines(
        &self,
        pipelines: &UpdatePipelines,
        index: &str,
        id: &str,
        routing: Option<String>,
        source: &[u8],
        caller: Option<&SecurityContext>,
    ) -> QuorixResult<Option<Vec<u8>>> {
        let state = self.store.current_state();
        let out = self.hooks.ingest_write().execute_single(
            self,
            crate::engine_hooks::SingleIngestInput {
                state: &state,
                index,
                id: Some(id),
                routing: routing.as_deref(),
                source,
                initial_pipeline: pipelines.0.as_deref(),
                final_pipeline: pipelines.1.as_deref(),
                seed_opts: None,
                apply_semantic: false,
                fixed_semantic_index: None,
                caller,
            },
        )?;
        Ok((!out.dropped).then_some(out.source))
    }

    /// Resolves `(initial_pipeline, final_pipeline)` IDs for `index` with optional request override.
    #[must_use]
    pub fn resolve_ingest_pipelines(
        &self,
        index: &str,
        override_pipeline: Option<&str>,
    ) -> (Option<String>, Option<String>) {
        let state = self.store.current_state();
        let target_idx = state
            .data_stream(index)
            .and_then(|ds| ds.current_write_index())
            .or_else(|| {
                if state.index_by_name(index).is_some() {
                    return None;
                }
                let bindings = state.alias(index)?;
                state.write_index_for_alias(index).or_else(|| {
                    (bindings.len() == 1)
                        .then(|| bindings.keys().next().map(String::as_str))
                        .flatten()
                })
            })
            .unwrap_or(index);
        let Ok(meta) = self.index_metadata_from_state(target_idx) else {
            let from_template = resolve_template(&state, index)
                .filter(|tpl| tpl.data_stream.is_none())
                .and_then(|tpl| tpl.settings_json)
                .map(|json| template_pipelines(&json))
                .unwrap_or_default();
            let initial = match override_pipeline {
                Some("_none") => None,
                Some(p) => Some(p.to_owned()),
                None => from_template.0.filter(|p| p != "_none"),
            };
            return (initial, from_template.1.filter(|p| p != "_none"));
        };
        let default_p = meta.settings.extra.get("index.default_pipeline").cloned();
        let final_p = meta.settings.extra.get("index.final_pipeline").cloned();
        let initial = match override_pipeline {
            Some("_none") => None,
            Some(p) => Some(p.to_owned()),
            None => default_p.filter(|p| p != "_none"),
        };
        let final_eff = final_p.filter(|p| p != "_none");
        (initial, final_eff)
    }

    /// Executes a partial / upsert update. Returns the write outcome plus the post-update snapshot.
    pub fn update_doc(
        &self,
        index: &str,
        id: &str,
        request: &UpdateRequest,
        opts: &WriteOptions,
    ) -> QuorixResult<(WriteOutcome, Option<DocSnapshot>)> {
        self.update_doc_with_batch(index, id, request, opts, None)
    }

    /// [`Self::update_doc`] that collects its operation for replication in the `_bulk` request's
    /// `batch`; without one the update is replicated before the call returns.
    pub(crate) fn update_doc_with_batch(
        &self,
        index: &str,
        id: &str,
        request: &UpdateRequest,
        opts: &WriteOptions,
        shared: Option<&mut WriteBatch>,
    ) -> QuorixResult<(WriteOutcome, Option<DocSnapshot>)> {
        let mut local = WriteBatch::default();
        let own = shared.is_none();
        let batch = shared.unwrap_or(&mut local);
        let result = self.update_doc_into(index, id, request, opts, batch);
        if !own {
            return result;
        }
        let (outcome, snapshot) = match result {
            Ok(done) => done,
            Err(err) => {
                drop(self.replicate_batch(local));
                return Err(err);
            }
        };
        let outcome = self.finish_single_write(local, Ok(outcome), opts.refresh.refreshes())?;
        Ok((outcome, snapshot))
    }

    pub(super) fn update_doc_into(
        &self,
        index: &str,
        id: &str,
        request: &UpdateRequest,
        opts: &WriteOptions,
        batch: &mut WriteBatch,
    ) -> QuorixResult<(WriteOutcome, Option<DocSnapshot>)> {
        let opts_with_routing = self.with_alias_routing(index, opts)?;
        let opts = &*opts_with_routing;
        if self.store.current_state().data_stream(index).is_some() {
            return Err(QuorixError::IllegalArgument {
                reason: DATA_STREAM_CREATE_ONLY_ERR.to_owned(),
            });
        }
        let target = self.resolve_write_alias_target(index)?;
        if target.is_none() && !self.exists_index(index) {
            self.ensure_index(index)?;
        }
        let shard = self.shard_for_doc_to_write(
            target.as_deref().unwrap_or(index),
            id,
            opts.routing.as_deref(),
        )?;
        let user_concurrency = opts.concurrency()?;
        let pipes = self.update_pipelines(&shard.name, opts.pipeline.as_deref());
        let pre_has_semantic = index_has_semantic_fields(&self.store.current_state(), &shard.name);
        if pre_has_semantic {
            return self.update_doc_semantic(
                &shard,
                id,
                request,
                opts,
                user_concurrency,
                &pipes,
                batch,
            );
        }
        let had_permit = batch.permits.contains_key(&shard.key);
        self.begin_primary_write(batch, &shard, opts)?;
        let mut guard = Self::lock(&shard);
        if let Some(latest) = self.store.current_state().index_by_uuid(&shard.uuid)
            && !Arc::ptr_eq(&guard.metadata, latest)
        {
            self.sync_metadata(&shard, &mut guard)?;
        }
        self.check_write_allowed(&guard.metadata)?;
        crate::routing_ops::check_read(&guard.metadata, id, opts.routing.as_deref())?;
        crate::doc_checks::check_append_only(&guard.metadata, "UPDATE", Some(id))?;
        if quorix_index::mapping_has_semantic_fields(&guard.metadata.mapping) {
            drop(guard);
            if !had_permit {
                batch.permits.remove(&shard.key);
            }
            return self.update_doc_semantic(
                &shard,
                id,
                request,
                opts,
                user_concurrency,
                &pipes,
                batch,
            );
        }
        let initial_meta = Arc::clone(&guard.metadata);
        let state = &mut *guard;

        let unrestricted = SecurityContext::unrestricted();
        let split = self.unit_count_for(&state.metadata) > 1;
        let existing = Self::read_locked(&shard, state, id, true, &unrestricted)?.filter(|doc| {
            split
                || !crate::doc_checks::misrouted(
                    &state.metadata,
                    id,
                    doc.routing.as_deref(),
                    opts.routing.as_deref(),
                )
        });
        // OpenSearch keeps the stored `_routing` of an existing document on `_bulk` updates,
        // while single `_update` replaces it when the request specifies a routing on the same shard.
        let update_routing = if request.via_bulk {
            existing
                .as_ref()
                .map_or_else(|| opts.routing.clone(), |d| d.routing.clone())
        } else {
            opts.routing
                .clone()
                .or_else(|| existing.as_ref().and_then(|d| d.routing.clone()))
        };
        let (outcome, snapshot_source): (WriteOutcome, Vec<u8>) = match existing {
            None => {
                let upsert_source: Vec<u8> = if request.scripted_upsert
                    && let Some(ref script_spec) = request.script
                {
                    let seed = match &request.upsert {
                        Some(upsert) => canonical_source(&mut state.arena, upsert)?,
                        None => b"{}".to_vec(),
                    };
                    // A bulk item runs the pipelines on the upsert document before the script.
                    let seed = match (&pipes, request.via_bulk, &request.upsert) {
                        (Some(p), true, Some(_)) => {
                            match self.run_update_pipelines(
                                p,
                                &shard.name,
                                id,
                                update_routing.clone(),
                                &seed,
                                opts.user.as_ref(),
                            )? {
                                Some(piped) => piped,
                                None => return Ok((dropped_update_outcome(&shard.name, id), None)),
                            }
                        }
                        _ => seed,
                    };
                    let mut mutator =
                        quorix_query::CompiledSourceMutator::compile_update(script_spec)?;
                    let now_millis = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0, |d| d.as_millis().min(i64::MAX as u128) as i64);
                    let mutation = mutator.apply_with_op(
                        &quorix_query::SourceMutationInput {
                            source_json: &seed,
                            id,
                            index: &shard.name,
                            now_millis,
                        },
                        "create",
                    )?;
                    match mutation.op {
                        quorix_query::CtxOp::Noop | quorix_query::CtxOp::Delete => {
                            let noop_out = WriteOutcome {
                                index: shard.name.clone(),
                                shard: shard.key.shard,
                                id: id.to_owned(),
                                version: 0,
                                result: WriteResult::Noop,
                                seq_no: -1,
                                primary_term: shard.repl.term(),
                                forced_refresh: false,
                                shards: ShardAck::single(),
                            };
                            return Ok((noop_out, None));
                        }
                        quorix_query::CtxOp::Index | quorix_query::CtxOp::Create => {
                            mutation.updated_source.unwrap_or(seed)
                        }
                    }
                } else if let Some(upsert) = &request.upsert {
                    let source = canonical_source(&mut state.arena, upsert)?;
                    match &pipes {
                        Some(p) if request.via_bulk => {
                            match self.run_update_pipelines(
                                p,
                                &shard.name,
                                id,
                                update_routing.clone(),
                                &source,
                                opts.user.as_ref(),
                            )? {
                                Some(piped) => piped,
                                None => return Ok((dropped_update_outcome(&shard.name, id), None)),
                            }
                        }
                        _ => source,
                    }
                } else if request.doc_as_upsert {
                    match &request.doc {
                        Some(doc) => {
                            let source = canonical_source(&mut state.arena, doc)?;
                            match &pipes {
                                Some(p) if request.via_bulk => {
                                    match self.run_update_pipelines(
                                        p,
                                        &shard.name,
                                        id,
                                        update_routing.clone(),
                                        &source,
                                        opts.user.as_ref(),
                                    )? {
                                        Some(piped) => piped,
                                        None => {
                                            return Ok((
                                                dropped_update_outcome(&shard.name, id),
                                                None,
                                            ));
                                        }
                                    }
                                }
                                _ => source,
                            }
                        }
                        None => {
                            return Err(QuorixError::ActionRequestValidation {
                                reason: "Validation Failed: 1: script or doc is missing;"
                                    .to_owned(),
                            });
                        }
                    }
                } else {
                    return Err(QuorixError::DocumentMissing {
                        index: shard.name.clone(),
                        index_uuid: Some(shard.uuid.to_hyphenated_string()),
                        shard: Some(ShardId::new(shard.key.shard)),
                        doc_id: id.to_owned(),
                    });
                };
                // A single update indexes its final document through the pipelines.
                let upsert_source = match &pipes {
                    Some(p) if !request.via_bulk => {
                        match self.run_update_pipelines(
                            p,
                            &shard.name,
                            id,
                            update_routing.clone(),
                            &upsert_source,
                            opts.user.as_ref(),
                        )? {
                            Some(piped) => piped,
                            None => return Ok((dropped_update_outcome(&shard.name, id), None)),
                        }
                    }
                    _ => upsert_source,
                };
                let out = self.write_locked(
                    &shard,
                    state,
                    Some(id),
                    &upsert_source,
                    update_routing.as_deref(),
                    true,
                    ConcurrencyCheck::None,
                )?;
                (out, upsert_source)
            }
            Some(current) => {
                if let ConcurrencyCheck::IfSeqNoAndTerm {
                    if_seq_no,
                    if_primary_term,
                } = user_concurrency
                    && (if_seq_no != current.seq_no || if_primary_term != current.primary_term)
                {
                    return Err(QuorixError::VersionConflict {
                        index: shard.name.clone(),
                        index_uuid: Some(shard.uuid.to_hyphenated_string()),
                        shard: Some(ShardId::new(shard.key.shard)),
                        reason: format!(
                            "[{id}]: version conflict, required seqNo [{if_seq_no}], primary term [{if_primary_term}]. current document has seqNo [{}] and primary term [{}]",
                            current.seq_no, current.primary_term
                        ),
                    });
                }
                if let Some(ref script_spec) = request.script {
                    let mut mutator =
                        quorix_query::CompiledSourceMutator::compile_update(script_spec)?;
                    let now_millis = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0, |d| d.as_millis().min(i64::MAX as u128) as i64);
                    let mutation = mutator.apply(&quorix_query::SourceMutationInput {
                        source_json: &current.source,
                        id,
                        index: &shard.name,
                        now_millis,
                    })?;
                    let guard_check = ConcurrencyCheck::IfSeqNoAndTerm {
                        if_seq_no: current.seq_no,
                        if_primary_term: current.primary_term,
                    };
                    match mutation.op {
                        quorix_query::CtxOp::Noop | quorix_query::CtxOp::Create => {
                            let vmap = shard.pool.live_version_map();
                            let entry = vmap.get_or_published(id);
                            (
                                WriteOutcome {
                                    index: shard.name.clone(),
                                    shard: shard.key.shard,
                                    id: id.to_owned(),
                                    version: current.version,
                                    result: WriteResult::Noop,
                                    seq_no: entry.map_or(current.seq_no, |e| e.seq_no.as_i64()),
                                    primary_term: current.primary_term,
                                    forced_refresh: false,
                                    shards: ShardAck::single(),
                                },
                                current.source.to_vec(),
                            )
                        }
                        quorix_query::CtxOp::Delete => {
                            let (out, sequenced) =
                                self.delete_locked(&shard, state, id, guard_check)?;
                            if sequenced {
                                self.record_delete_op(batch, &shard, &out, false);
                            }
                            (out, current.source.to_vec())
                        }
                        quorix_query::CtxOp::Index => {
                            let updated = mutation
                                .updated_source
                                .unwrap_or_else(|| current.source.to_vec());
                            let updated = match &pipes {
                                Some(p) if !request.via_bulk => {
                                    match self.run_update_pipelines(
                                        p,
                                        &shard.name,
                                        id,
                                        update_routing.clone(),
                                        &updated,
                                        opts.user.as_ref(),
                                    )? {
                                        Some(piped) => piped,
                                        None => {
                                            return Ok((
                                                dropped_update_outcome(&shard.name, id),
                                                None,
                                            ));
                                        }
                                    }
                                }
                                _ => updated,
                            };
                            let out = self.write_locked(
                                &shard,
                                state,
                                Some(id),
                                &updated,
                                update_routing.as_deref(),
                                false,
                                guard_check,
                            )?;
                            (out, updated)
                        }
                    }
                } else {
                    let Some(patch) = &request.doc else {
                        return Err(QuorixError::ActionRequestValidation {
                            reason: "Validation Failed: 1: script or doc is missing;".to_owned(),
                        });
                    };
                    // OpenSearch runs the index's default/final pipelines on the patch of a
                    // `_bulk` `update` with `doc_as_upsert: true` even when the document exists.
                    let patch_bytes = match &pipes {
                        Some(p) if request.via_bulk && request.doc_as_upsert => {
                            match self.run_update_pipelines(
                                p,
                                &shard.name,
                                id,
                                update_routing.clone(),
                                patch,
                                opts.user.as_ref(),
                            )? {
                                Some(piped) => std::borrow::Cow::Owned(piped),
                                None => return Ok((dropped_update_outcome(&shard.name, id), None)),
                            }
                        }
                        _ => std::borrow::Cow::Borrowed(patch.as_ref()),
                    };
                    let mut patch_pool = DocArenaPool::new();
                    let patch_doc = parse_document_dedup(&patch_bytes, &mut patch_pool)?;
                    let mut base_pool = DocArenaPool::new();
                    let base_doc = parse_document_dedup(&current.source, &mut base_pool)?;
                    let mut merged = Vec::with_capacity(current.source.len() + patch_bytes.len());
                    merge_objects(&mut merged, &base_doc.root, &patch_doc.root);
                    let mut base_canonical = Vec::with_capacity(current.source.len());
                    crate::json_out::write_dedup_object(&mut base_canonical, &base_doc.root);
                    drop(patch_doc);
                    drop(base_doc);
                    if request.detect_noop && merged == base_canonical {
                        let vmap = shard.pool.live_version_map();
                        let entry = vmap.get_or_published(id);
                        (
                            WriteOutcome {
                                index: shard.name.clone(),
                                shard: shard.key.shard,
                                id: id.to_owned(),
                                version: current.version,
                                result: WriteResult::Noop,
                                seq_no: entry.map_or(current.seq_no, |e| e.seq_no.as_i64()),
                                primary_term: current.primary_term,
                                forced_refresh: false,
                                shards: ShardAck::single(),
                            },
                            merged,
                        )
                    } else {
                        let guard_check = ConcurrencyCheck::IfSeqNoAndTerm {
                            if_seq_no: current.seq_no,
                            if_primary_term: current.primary_term,
                        };
                        let merged = match &pipes {
                            Some(p) if !request.via_bulk => {
                                match self.run_update_pipelines(
                                    p,
                                    &shard.name,
                                    id,
                                    update_routing.clone(),
                                    &merged,
                                    opts.user.as_ref(),
                                )? {
                                    Some(piped) => piped,
                                    None => {
                                        return Ok((dropped_update_outcome(&shard.name, id), None));
                                    }
                                }
                            }
                            _ => merged,
                        };
                        let out = self.write_locked(
                            &shard,
                            state,
                            Some(id),
                            &merged,
                            update_routing.as_deref(),
                            false,
                            guard_check,
                        )?;
                        (out, merged)
                    }
                }
            }
        };
        if outcome.result == WriteResult::Noop {
            shard.stats.noop_update.fetch_add(1, Ordering::Relaxed);
        }
        if matches!(outcome.result, WriteResult::Created | WriteResult::Updated) {
            batch.touched.insert((shard.name.clone(), shard.key.shard));
            self.record_index_op(
                batch,
                &shard,
                &outcome,
                &snapshot_source,
                update_routing.as_deref(),
                false,
            );
        }
        let mapping_changed = self.unit_count_for(&state.metadata) > 1
            && !Arc::ptr_eq(&initial_meta, &state.metadata);
        drop(guard);
        let refreshed = if outcome.result == WriteResult::Noop {
            false
        } else {
            self.finish_write(&shard, opts.refresh)?.0
        };
        if mapping_changed {
            self.apply_cluster_state()?;
        }
        let snapshot = DocSnapshot {
            index: shard.name.clone(),
            id: id.to_owned(),
            version: outcome.version,
            seq_no: outcome.seq_no,
            primary_term: outcome.primary_term,
            source: Bytes::from(snapshot_source),
            routing: update_routing,
        };
        Ok((
            WriteOutcome {
                forced_refresh: refreshed,
                ..outcome
            },
            Some(snapshot),
        ))
    }

    /// Optimistic read -> release -> pipeline/semantic generation -> CAS write loop for indices
    /// with `semantic` fields so remote model calls never hold the exclusive shard mutex.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_doc_semantic(
        &self,
        shard: &Arc<IndexShard>,
        id: &str,
        request: &UpdateRequest,
        opts: &WriteOptions,
        user_concurrency: ConcurrencyCheck,
        pipes: &Option<UpdatePipelines>,
        batch: &mut WriteBatch,
    ) -> QuorixResult<(WriteOutcome, Option<DocSnapshot>)> {
        let max_retries = if user_concurrency.has_precondition() {
            0
        } else if request.retry_on_conflict_given {
            request.retry_on_conflict
        } else {
            MAX_SEMANTIC_UPDATE_RETRIES
        };
        let unrestricted = SecurityContext::unrestricted();
        let mut retries: u32 = 0;

        loop {
            // Phase A: read snapshot under the shard mutex and release immediately.
            let (meta, existing, update_routing) = {
                let mut guard = Self::lock(shard);
                if let Some(latest) = self.store.current_state().index_by_uuid(&shard.uuid)
                    && !Arc::ptr_eq(&guard.metadata, latest)
                {
                    self.sync_metadata(shard, &mut guard)?;
                }
                self.check_write_allowed(&guard.metadata)?;
                crate::routing_ops::check_read(&guard.metadata, id, opts.routing.as_deref())?;
                crate::doc_checks::check_append_only(&guard.metadata, "UPDATE", Some(id))?;
                let split = self.unit_count_for(&guard.metadata) > 1;
                let existing = Self::read_locked(shard, &mut guard, id, true, &unrestricted)?
                    .filter(|doc| {
                        split
                            || !crate::doc_checks::misrouted(
                                &guard.metadata,
                                id,
                                doc.routing.as_deref(),
                                opts.routing.as_deref(),
                            )
                    });
                let update_routing = if request.via_bulk {
                    existing
                        .as_ref()
                        .map_or_else(|| opts.routing.clone(), |d| d.routing.clone())
                } else {
                    opts.routing
                        .clone()
                        .or_else(|| existing.as_ref().and_then(|d| d.routing.clone()))
                };
                (Arc::clone(&guard.metadata), existing, update_routing)
            };

            // Phase B: merge/script, run user pipelines, and generate embeddings without holding
            // the shard mutex.
            let mut arena = DocArenaPool::new();
            let (is_create, expected, candidate_bytes, prev_source, run_user_pipes) = match existing
            {
                None => {
                    let (seed, run_after) = if request.scripted_upsert
                        && let Some(ref script_spec) = request.script
                    {
                        let raw_seed = match &request.upsert {
                            Some(upsert) => canonical_source(&mut arena, upsert)?,
                            None => b"{}".to_vec(),
                        };
                        let raw_seed = match (pipes, request.via_bulk, &request.upsert) {
                            (Some(p), true, Some(_)) => {
                                match self.run_update_pipelines(
                                    p,
                                    &shard.name,
                                    id,
                                    update_routing.clone(),
                                    &raw_seed,
                                    opts.user.as_ref(),
                                )? {
                                    Some(piped) => piped,
                                    None => {
                                        if self.semantic_drop_matches(shard, id, None) {
                                            return Ok((
                                                dropped_update_outcome(&shard.name, id),
                                                None,
                                            ));
                                        }
                                        if !user_concurrency.has_precondition()
                                            && retries < max_retries
                                        {
                                            retries += 1;
                                            continue;
                                        }
                                        return Err(self.semantic_conflict_err(shard, id));
                                    }
                                }
                            }
                            _ => raw_seed,
                        };
                        let mut mutator =
                            quorix_query::CompiledSourceMutator::compile_update(script_spec)?;
                        let now_millis = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map_or(0, |d| d.as_millis().min(i64::MAX as u128) as i64);
                        let mutation = mutator.apply_with_op(
                            &quorix_query::SourceMutationInput {
                                source_json: &raw_seed,
                                id,
                                index: &shard.name,
                                now_millis,
                            },
                            "create",
                        )?;
                        match mutation.op {
                            quorix_query::CtxOp::Noop | quorix_query::CtxOp::Delete => {
                                let noop_out = WriteOutcome {
                                    index: shard.name.clone(),
                                    shard: shard.key.shard,
                                    id: id.to_owned(),
                                    version: 0,
                                    result: WriteResult::Noop,
                                    seq_no: -1,
                                    primary_term: shard.repl.term(),
                                    forced_refresh: false,
                                    shards: ShardAck::single(),
                                };
                                return Ok((noop_out, None));
                            }
                            quorix_query::CtxOp::Index | quorix_query::CtxOp::Create => (
                                mutation.updated_source.unwrap_or(raw_seed),
                                !request.via_bulk,
                            ),
                        }
                    } else if let Some(upsert) = &request.upsert {
                        (canonical_source(&mut arena, upsert)?, true)
                    } else if request.doc_as_upsert {
                        let Some(doc) = &request.doc else {
                            return Err(QuorixError::ActionRequestValidation {
                                reason: "Validation Failed: 1: script or doc is missing;"
                                    .to_owned(),
                            });
                        };
                        (canonical_source(&mut arena, doc)?, true)
                    } else {
                        return Err(QuorixError::DocumentMissing {
                            index: shard.name.clone(),
                            index_uuid: Some(shard.uuid.to_hyphenated_string()),
                            shard: Some(ShardId::new(shard.key.shard)),
                            doc_id: id.to_owned(),
                        });
                    };
                    (true, None, seed, None, run_after && pipes.is_some())
                }
                Some(current) => {
                    if let ConcurrencyCheck::IfSeqNoAndTerm {
                        if_seq_no,
                        if_primary_term,
                    } = user_concurrency
                        && (if_seq_no != current.seq_no || if_primary_term != current.primary_term)
                    {
                        return Err(QuorixError::VersionConflict {
                            index: shard.name.clone(),
                            index_uuid: Some(shard.uuid.to_hyphenated_string()),
                            shard: Some(ShardId::new(shard.key.shard)),
                            reason: format!(
                                "[{id}]: version conflict, required seqNo [{if_seq_no}], primary term [{if_primary_term}]. current document has seqNo [{}] and primary term [{}]",
                                current.seq_no, current.primary_term
                            ),
                        });
                    }
                    let guard_check = ConcurrencyCheck::IfSeqNoAndTerm {
                        if_seq_no: current.seq_no,
                        if_primary_term: current.primary_term,
                    };
                    if let Some(ref script_spec) = request.script {
                        let mut mutator =
                            quorix_query::CompiledSourceMutator::compile_update(script_spec)?;
                        let now_millis = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map_or(0, |d| d.as_millis().min(i64::MAX as u128) as i64);
                        let mutation = mutator.apply(&quorix_query::SourceMutationInput {
                            source_json: &current.source,
                            id,
                            index: &shard.name,
                            now_millis,
                        })?;
                        match mutation.op {
                            quorix_query::CtxOp::Noop | quorix_query::CtxOp::Create => {
                                shard.stats.noop_update.fetch_add(1, Ordering::Relaxed);
                                let outcome = WriteOutcome {
                                    index: shard.name.clone(),
                                    shard: shard.key.shard,
                                    id: id.to_owned(),
                                    version: current.version,
                                    result: WriteResult::Noop,
                                    seq_no: current.seq_no,
                                    primary_term: current.primary_term,
                                    forced_refresh: false,
                                    shards: ShardAck::single(),
                                };
                                return Ok((
                                    outcome,
                                    Some(DocSnapshot {
                                        index: shard.name.clone(),
                                        id: id.to_owned(),
                                        version: current.version,
                                        seq_no: current.seq_no,
                                        primary_term: current.primary_term,
                                        source: current.source,
                                        routing: update_routing,
                                    }),
                                ));
                            }
                            quorix_query::CtxOp::Delete => {
                                let had_permit = batch.permits.contains_key(&shard.key);
                                self.begin_primary_write(batch, shard, opts)?;
                                let mut guard = Self::lock(shard);
                                if let Some(latest) =
                                    self.store.current_state().index_by_uuid(&shard.uuid)
                                    && !Arc::ptr_eq(&guard.metadata, latest)
                                {
                                    self.sync_metadata(shard, &mut guard)?;
                                }
                                self.check_write_allowed(&guard.metadata)?;
                                crate::routing_ops::check_read(
                                    &guard.metadata,
                                    id,
                                    opts.routing.as_deref(),
                                )?;
                                crate::doc_checks::check_append_only(
                                    &guard.metadata,
                                    "UPDATE",
                                    Some(id),
                                )?;
                                let initial_meta = Arc::clone(&guard.metadata);
                                let (out, sequenced) =
                                    match self.delete_locked(shard, &mut guard, id, guard_check) {
                                        Ok(done) => done,
                                        Err(QuorixError::VersionConflict { .. })
                                            if !user_concurrency.has_precondition()
                                                && retries < max_retries =>
                                        {
                                            drop(guard);
                                            if !had_permit {
                                                batch.permits.remove(&shard.key);
                                            }
                                            retries += 1;
                                            continue;
                                        }
                                        Err(err) => return Err(err),
                                    };
                                if sequenced {
                                    self.record_delete_op(batch, shard, &out, false);
                                }
                                let mapping_changed = self.unit_count_for(&guard.metadata) > 1
                                    && !Arc::ptr_eq(&initial_meta, &guard.metadata);
                                drop(guard);
                                let (refreshed, _) = self.finish_write(shard, opts.refresh)?;
                                if mapping_changed {
                                    self.apply_cluster_state()?;
                                }
                                let snapshot = DocSnapshot {
                                    index: shard.name.clone(),
                                    id: id.to_owned(),
                                    version: out.version,
                                    seq_no: out.seq_no,
                                    primary_term: out.primary_term,
                                    source: current.source,
                                    routing: update_routing,
                                };
                                return Ok((
                                    WriteOutcome {
                                        forced_refresh: refreshed,
                                        ..out
                                    },
                                    Some(snapshot),
                                ));
                            }
                            quorix_query::CtxOp::Index => {
                                let updated = mutation
                                    .updated_source
                                    .unwrap_or_else(|| current.source.to_vec());
                                (
                                    false,
                                    Some((current.seq_no, current.primary_term)),
                                    updated,
                                    Some(current.source),
                                    pipes.is_some() && !request.via_bulk,
                                )
                            }
                        }
                    } else {
                        let Some(patch) = &request.doc else {
                            return Err(QuorixError::ActionRequestValidation {
                                reason: "Validation Failed: 1: script or doc is missing;"
                                    .to_owned(),
                            });
                        };
                        let mut patch_pool = DocArenaPool::new();
                        let patch_doc = parse_document_dedup(patch, &mut patch_pool)?;
                        let mut base_pool = DocArenaPool::new();
                        let base_doc = parse_document_dedup(&current.source, &mut base_pool)?;
                        let mut merged = Vec::with_capacity(current.source.len() + patch.len());
                        merge_objects(&mut merged, &base_doc.root, &patch_doc.root);
                        let mut base_canonical = Vec::with_capacity(current.source.len());
                        crate::json_out::write_dedup_object(&mut base_canonical, &base_doc.root);
                        drop(patch_doc);
                        drop(base_doc);
                        if request.detect_noop && merged == base_canonical {
                            shard.stats.noop_update.fetch_add(1, Ordering::Relaxed);
                            let outcome = WriteOutcome {
                                index: shard.name.clone(),
                                shard: shard.key.shard,
                                id: id.to_owned(),
                                version: current.version,
                                result: WriteResult::Noop,
                                seq_no: current.seq_no,
                                primary_term: current.primary_term,
                                forced_refresh: false,
                                shards: ShardAck::single(),
                            };
                            return Ok((
                                outcome,
                                Some(DocSnapshot {
                                    index: shard.name.clone(),
                                    id: id.to_owned(),
                                    version: current.version,
                                    seq_no: current.seq_no,
                                    primary_term: current.primary_term,
                                    source: Bytes::from(merged),
                                    routing: update_routing,
                                }),
                            ));
                        }
                        (
                            false,
                            Some((current.seq_no, current.primary_term)),
                            merged,
                            Some(current.source),
                            pipes.is_some() && !request.via_bulk,
                        )
                    }
                }
            };

            let has_skip_existing = quorix_index::mapping_has_semantic_skip_existing(&meta.mapping);
            let allowed_prev_bytes: Option<Bytes> = if has_skip_existing {
                match prev_source {
                    Some(src) => {
                        let allowed_for_reuse = opts.user.as_ref().is_none_or(|sec| {
                            let names = self.access_names(&shard.name);
                            let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
                            !sec.has_dls()
                                && sec.check_index("indices:data/read/get", &name_refs).is_ok()
                        });
                        if allowed_for_reuse {
                            Some(src)
                        } else if let Some(sec) = opts.user.as_ref() {
                            // Enforce caller DLS / read permissions when deciding reuse.
                            self.load_semantic_existing_sources(
                                &shard.name,
                                &[(id.to_owned(), update_routing.clone())],
                                sec,
                            )?
                            .into_iter()
                            .next()
                            .flatten()
                        } else {
                            None
                        }
                    }
                    None => None,
                }
            } else {
                None
            };
            let state_snap =
                (run_user_pipes && pipes.is_some()).then(|| self.store.current_state());
            let mut before_model = || -> QuorixResult<()> {
                if !batch.permits.is_empty() {
                    self.flush_partial_batch(batch)?;
                }
                Ok(())
            };
            let update_out = self.hooks.ingest_write().apply_update(
                self,
                crate::engine_hooks::UpdateIngestInput {
                    state: state_snap.as_deref(),
                    mapping: &meta.mapping,
                    index: &shard.name,
                    id,
                    routing: update_routing.as_deref(),
                    source: &candidate_bytes,
                    pipelines: if run_user_pipes {
                        pipes.as_ref().map(|p| (p.0.as_deref(), p.1.as_deref()))
                    } else {
                        None
                    },
                    prev_source: allowed_prev_bytes.as_deref(),
                    caller: opts.user.as_ref(),
                },
                &mut before_model,
            )?;
            let final_source = match update_out {
                crate::engine_hooks::UpdateIngestOutput::Dropped => {
                    if self.semantic_drop_matches(shard, id, expected) {
                        return Ok((dropped_update_outcome(&shard.name, id), None));
                    }
                    if !user_concurrency.has_precondition() && retries < max_retries {
                        retries += 1;
                        continue;
                    }
                    return Err(self.semantic_conflict_err(shard, id));
                }
                crate::engine_hooks::UpdateIngestOutput::Applied { source } => {
                    source.unwrap_or(candidate_bytes)
                }
            };

            // Phase C: re-lock and commit with optimistic concurrency check.
            let had_permit = batch.permits.contains_key(&shard.key);
            self.begin_primary_write(batch, shard, opts)?;
            let mut guard = Self::lock(shard);
            if let Some(latest) = self.store.current_state().index_by_uuid(&shard.uuid)
                && !Arc::ptr_eq(&guard.metadata, latest)
            {
                self.sync_metadata(shard, &mut guard)?;
            }
            self.check_write_allowed(&guard.metadata)?;
            crate::routing_ops::check_read(&guard.metadata, id, opts.routing.as_deref())?;
            crate::doc_checks::check_append_only(&guard.metadata, "UPDATE", Some(id))?;
            let initial_meta = Arc::clone(&guard.metadata);
            let write_concurrency = match expected {
                Some((if_seq_no, if_primary_term)) => ConcurrencyCheck::IfSeqNoAndTerm {
                    if_seq_no,
                    if_primary_term,
                },
                None => ConcurrencyCheck::None,
            };
            let outcome = match self.write_locked(
                shard,
                &mut guard,
                Some(id),
                &final_source,
                update_routing.as_deref(),
                is_create,
                write_concurrency,
            ) {
                Ok(out) => out,
                Err(QuorixError::VersionConflict { .. })
                    if !user_concurrency.has_precondition() && retries < max_retries =>
                {
                    drop(guard);
                    if !had_permit {
                        batch.permits.remove(&shard.key);
                    }
                    retries += 1;
                    continue;
                }
                Err(err) => return Err(err),
            };
            if matches!(outcome.result, WriteResult::Created | WriteResult::Updated) {
                batch.touched.insert((shard.name.clone(), shard.key.shard));
                self.record_index_op(
                    batch,
                    shard,
                    &outcome,
                    &final_source,
                    update_routing.as_deref(),
                    false,
                );
            }
            let mapping_changed = self.unit_count_for(&guard.metadata) > 1
                && !Arc::ptr_eq(&initial_meta, &guard.metadata);
            drop(guard);
            let (refreshed, _) = self.finish_write(shard, opts.refresh)?;
            if mapping_changed {
                self.apply_cluster_state()?;
            }
            let snapshot = DocSnapshot {
                index: shard.name.clone(),
                id: id.to_owned(),
                version: outcome.version,
                seq_no: outcome.seq_no,
                primary_term: outcome.primary_term,
                source: Bytes::from(final_source),
                routing: update_routing,
            };
            return Ok((
                WriteOutcome {
                    forced_refresh: refreshed,
                    ..outcome
                },
                Some(snapshot),
            ));
        }
    }

    pub(super) fn semantic_drop_matches(
        &self,
        shard: &IndexShard,
        id: &str,
        expected: Option<(i64, u64)>,
    ) -> bool {
        let _guard = Self::lock(shard);
        let vmap = shard.pool.live_version_map();
        match expected {
            Some((seq, term)) => vmap.get_or_published(id).is_some_and(|e| {
                !e.deleted && e.seq_no.as_i64() == seq && e.primary_term.as_u64() == term
            }),
            None => vmap.get_or_published(id).is_none_or(|e| e.deleted),
        }
    }

    pub(super) fn semantic_conflict_err(&self, shard: &IndexShard, id: &str) -> QuorixError {
        QuorixError::VersionConflict {
            index: shard.name.clone(),
            index_uuid: Some(shard.uuid.to_hyphenated_string()),
            shard: Some(ShardId::new(shard.key.shard)),
            reason: format!("[{id}]: version conflict, document changed while updating"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_merges_detects_noop_and_upserts() {
        let engine = engine();
        engine
            .index_doc(
                "t",
                Some("1"),
                br#"{"a":1,"o":{"x":1,"y":2}}"#,
                &WriteOptions::default(),
            )
            .expect("seed");
        let req = UpdateRequest {
            doc: Some(Bytes::from_static(br#"{"o":{"y":3},"b":true}"#)),
            ..UpdateRequest::default()
        };
        let (out, snap) = engine
            .update_doc("t", "1", &req, &WriteOptions::default())
            .expect("update");
        assert_eq!(out.result, WriteResult::Updated);
        assert_eq!(
            &snap.expect("snapshot").source[..],
            br#"{"a":1,"o":{"x":1,"y":3},"b":true}"#
        );
        let (noop, _) = engine
            .update_doc("t", "1", &req, &WriteOptions::default())
            .expect("noop");
        assert_eq!(noop.result, WriteResult::Noop);
        let missing = engine
            .update_doc("t", "nope", &req, &WriteOptions::default())
            .expect_err("missing");
        assert_eq!(missing.status_code(), 404);
        let upsert = UpdateRequest {
            doc: Some(Bytes::from_static(br#"{"z":1}"#)),
            doc_as_upsert: true,
            ..UpdateRequest::default()
        };
        let (created, _) = engine
            .update_doc("t", "nope", &upsert, &WriteOptions::default())
            .expect("upsert");
        assert_eq!(created.result, WriteResult::Created);
    }
}
