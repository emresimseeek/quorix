use super::*;

/// Resolves a write's [`DocumentId`], keeping the auto-generated fast path when the forwarding
/// node marked the `_id` as freshly generated.
pub(super) fn doc_id_for_write(
    id: Option<&str>,
    auto_id: Option<quorix_index::id_index::FlakeId>,
    generated_id: bool,
    pool: &quorix_index::dwpt::DwptPool,
) -> Result<DocumentId, quorix_index::id_index::IdIndexError> {
    match id {
        Some(id) if generated_id => {
            if let Ok(flake) = id.parse::<quorix_index::id_index::FlakeId>() {
                Ok(DocumentId::auto_generated(flake))
            } else {
                DocumentId::user_provided(id)
            }
        }
        Some(id) => DocumentId::user_provided(id),
        None => match auto_id {
            Some(flake) => Ok(DocumentId::auto_generated(flake)),
            None => Ok(DocumentId::auto_generated(pool.next_auto_id())),
        },
    }
}

/// Result of one attempt to write a document.
pub(super) enum WriteStep {
    /// The document is indexed.
    Done(WriteOutcome),
    /// The document needs these new fields in the mapping first.
    Mapping(DocMappingGroup),
}

/// Adds the id of the document to the error of a field value. A document without an id is
/// refused before it gets one, so the error names the next id.
pub(super) fn name_document(shard: &IndexShard, id: Option<&str>, err: QuorixError) -> QuorixError {
    quorix_index::with_document_id(err, || {
        id.map_or_else(
            || DocumentId::auto_generated(shard.pool.next_auto_id()).to_id_string(),
            str::to_owned,
        )
    })
}

/// Canonicalizes a source slice into raw UTF-8 JSON bytes with last-key-wins deduplication.
pub(super) fn canonical_source(arena: &mut DocArenaPool, source: &[u8]) -> QuorixResult<Vec<u8>> {
    let doc = parse_document_dedup(source, arena)?;
    Ok(match doc.codec_path {
        SourceCodecPath::RawUtf8ZeroReencode { bytes, .. } => bytes.to_vec(),
        SourceCodecPath::ReencodeRequired { .. } => {
            let mut out = Vec::with_capacity(source.len());
            crate::json_out::write_dedup_object(&mut out, &doc.root);
            out
        }
    })
}

/// Returns `true` when `mapping` contains at least one `completion` field (including multi-fields).
pub(super) fn mapping_has_completion_fields(mapping: &IndexMapping) -> bool {
    fn walk(fields: &BTreeMap<String, FieldMapping>) -> bool {
        fields
            .values()
            .any(|f| f.field_type == FieldType::Completion || walk(&f.sub_fields))
    }
    walk(&mapping.fields)
}

/// Builds the hidden `<field>._index_completion` leaf terms (`0x00 ...`) for every completion
/// value in `prepared`, analyzed with the field's index analyzer.
pub(super) fn build_completion_companion_terms(
    prepared: &PreparedDocument<'_>,
    mapping: &IndexMapping,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<Vec<(String, String)>> {
    let mut out = Vec::new();
    for field in &prepared.fields {
        let Some(fm) = mapping.get_field_path(&field.field_name) else {
            continue;
        };
        if fm.field_type != FieldType::Completion {
            continue;
        }
        let quorix_index::MappedValue::Keyword(raw_term) = &field.value else {
            continue;
        };
        let decoded = quorix_index::decode_completion_term(raw_term);
        let analyzer = fm.analyzer.as_deref().unwrap_or("simple");
        let preserve_sep = quorix_index::completion_preserve_separators(fm);
        let preserve_pos = quorix_index::completion_preserve_position_increments(fm);
        let tokens = quorix_query::analyze_suggest_tokens(analyzers, analyzer, decoded.input)?;
        let token_refs: Vec<(&str, u32)> = tokens
            .iter()
            .map(|t| (t.term.as_str(), t.pos_inc))
            .collect();
        let mut keys =
            quorix_index::join_completion_tokens(&token_refs, preserve_sep, preserve_pos);
        keys.retain(|k| !k.is_empty());
        if keys.is_empty() {
            continue;
        }
        let defs = quorix_index::completion_contexts(fm);
        let comp_name = format!(
            "{}{}",
            field.field_name,
            quorix_index::INDEX_COMPLETION_SUFFIX
        );
        for (form_idx, key) in keys.iter().enumerate() {
            let earlier: Vec<&[u8]> = keys[..form_idx].iter().map(Vec::as_slice).collect();
            if defs.is_empty() {
                let leaf = quorix_index::encode_completion_leaf(
                    None,
                    key,
                    decoded.weight,
                    decoded.input,
                    &earlier,
                );
                if let Ok(text) = String::from_utf8(leaf) {
                    out.push((comp_name.clone(), text));
                }
            } else {
                for &(ctx_name, ctx_val) in &decoded.contexts {
                    let Some(ctx_idx) = defs.iter().position(|d| d.name == ctx_name) else {
                        continue;
                    };
                    if ctx_idx > 0x7F {
                        continue;
                    }
                    let leaf = quorix_index::encode_completion_leaf(
                        Some((ctx_idx as u8, ctx_val.as_bytes())),
                        key,
                        decoded.weight,
                        decoded.input,
                        &earlier,
                    );
                    if let Ok(text) = String::from_utf8(leaf) {
                        out.push((comp_name.clone(), text));
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Resolves prepared field names to `FieldId`s against the shard registry, taking only a read
/// lock on the common already-registered path.
pub(super) fn resolve_dwpt_fields<'a>(
    registry: &RwLock<FieldIdRegistry>,
    prepared: &'a PreparedDocument<'_>,
) -> Vec<(FieldId, &'a str, DwptFieldValue<'a>)> {
    {
        let reg = registry.read().unwrap_or_else(|p| p.into_inner());
        if prepared
            .fields
            .iter()
            .all(|field| reg.get(&field.field_name).is_some())
        {
            return prepared
                .fields
                .iter()
                .map(|field| {
                    let id = reg.get(&field.field_name).expect("checked present");
                    (id, field.field_name.as_str(), field.value.as_dwpt_value())
                })
                .collect();
        }
    }
    let mut reg = registry.write().unwrap_or_else(|p| p.into_inner());
    prepared
        .fields
        .iter()
        .map(|field| {
            let id = reg.get_or_assign(&field.field_name);
            (id, field.field_name.as_str(), field.value.as_dwpt_value())
        })
        .collect()
}

/// Lock-free field resolution against a per-worker registry snapshot; returns `None` if a field
/// is not yet registered (caller falls back to sequential dynamic-mapping handling).
pub(super) fn resolve_dwpt_fields_snapshot<'a>(
    registry: &FieldIdRegistry,
    prepared: &'a PreparedDocument<'_>,
) -> Option<Vec<(FieldId, &'a str, DwptFieldValue<'a>)>> {
    let mut fields = Vec::with_capacity(prepared.fields.len());
    for field in &prepared.fields {
        let id = registry.get(&field.field_name)?;
        fields.push((id, field.field_name.as_str(), field.value.as_dwpt_value()));
    }
    Some(fields)
}

pub(super) fn merge_objects(out: &mut Vec<u8>, base: &DedupObject<'_>, patch: &DedupObject<'_>) {
    out.push(b'{');
    let mut first = true;
    for field in base.iter() {
        if !first {
            out.push(b',');
        }
        first = false;
        crate::json_out::write_key(out, field.key);
        match (patch.get(field.key), &field.value) {
            (Some(ArenaValue::Object(p)), ArenaValue::Object(b)) => merge_objects(out, b, p),
            (Some(replacement), _) => write_arena_value(out, replacement),
            (None, original) => write_arena_value(out, original),
        }
    }
    for field in patch.iter() {
        if base.get(field.key).is_some() {
            continue;
        }
        if !first {
            out.push(b',');
        }
        first = false;
        crate::json_out::write_key(out, field.key);
        write_arena_value(out, &field.value);
    }
    out.push(b'}');
}

impl SingleNodeEngine {
    pub(super) fn resolve_write_target(
        &self,
        name: &str,
        effective_create_only: bool,
    ) -> QuorixResult<WriteTarget> {
        let state = self.store.current_state();
        if let Some(ds) = state.data_stream(name) {
            if !effective_create_only {
                return Err(QuorixError::IllegalArgument {
                    reason: DATA_STREAM_CREATE_ONLY_ERR.to_owned(),
                });
            }
            let backing_index = ds
                .current_write_index()
                .ok_or_else(|| internal("data stream has no backing indices"))?
                .to_owned();
            return Ok(WriteTarget::DataStream {
                data_stream: ds.name.clone(),
                timestamp_field: ds.timestamp_field.clone(),
                backing_index,
                expected_generation: ds.generation,
            });
        }
        if let Some(target) = self.resolve_write_alias_target(name)? {
            return Ok(WriteTarget::Index { name: target });
        }
        if self.exists_index(name) {
            return Ok(WriteTarget::Index {
                name: name.to_owned(),
            });
        }
        if let Some(tpl) = resolve_template(&state, name)
            && tpl.data_stream.is_some()
        {
            self.check_auto_create_in_state(&state, name)?;
            if !effective_create_only {
                return Err(QuorixError::IllegalArgument {
                    reason: DATA_STREAM_CREATE_ONLY_ERR.to_owned(),
                });
            }
            match self.create_data_stream(name) {
                Ok(_) | Err(QuorixError::ResourceAlreadyExists { .. }) => {}
                Err(err) => return Err(err),
            }
            let next_state = self.store.current_state();
            if let Some(ds) = next_state.data_stream(name) {
                let backing_index = ds
                    .current_write_index()
                    .ok_or_else(|| internal("data stream has no backing indices"))?
                    .to_owned();
                return Ok(WriteTarget::DataStream {
                    data_stream: ds.name.clone(),
                    timestamp_field: ds.timestamp_field.clone(),
                    backing_index,
                    expected_generation: ds.generation,
                });
            }
        }
        let shard = self.ensure_index(name)?;
        Ok(WriteTarget::Index {
            name: shard.name.clone(),
        })
    }

    /// Indexes (or creates) a document from raw JSON, auto-creating the index or data stream on
    /// first write. Automatically retries on [`QuorixError::StaleWriteIndex`] during concurrent
    /// data stream rollover.
    pub fn index_doc(
        &self,
        index: &str,
        id: Option<&str>,
        source: &[u8],
        opts: &WriteOptions,
    ) -> QuorixResult<WriteOutcome> {
        let outcome = self.index_doc_here(index, id, source, opts);
        self.reroute_refused(
            outcome,
            &crate::remote_write::RemoteWrite {
                index,
                id,
                source: Some(source),
                opts,
            },
        )
    }

    /// [`Self::index_doc`] that never hands the write to another node: a node that is not the
    /// primary refuses it with a replication fault. Used by the node that received a write
    /// from another node, so a write cannot travel in a circle.
    pub fn index_doc_here(
        &self,
        index: &str,
        id: Option<&str>,
        source: &[u8],
        opts: &WriteOptions,
    ) -> QuorixResult<WriteOutcome> {
        let mut batch = WriteBatch::default();
        let result = self.index_doc_into(index, id, source, opts, &mut batch, false);
        self.finish_single_write(batch, result, opts.refresh.refreshes())
    }

    /// [`Self::index_doc_here`] verifying that this node holds physical shard unit `key`.
    pub fn index_unit_doc_here(
        &self,
        key: ShardKey,
        name: &str,
        id: Option<&str>,
        source: &[u8],
        opts: &WriteOptions,
    ) -> QuorixResult<WriteOutcome> {
        let shard = self.shard_unit(name, key.shard)?;
        if shard.key != key {
            return Err(Self::no_local_shard_error(name, key.shard));
        }
        self.index_doc_here(name, id, source, opts)
    }

    /// [`Self::index_doc`] that leaves the WAL record and the operation for the other copies in
    /// `batch`; the caller writes the batch with [`Self::flush_wal_batch`] before it reports the
    /// document as written.
    pub(crate) fn index_doc_with_wal_batch(
        &self,
        index: &str,
        id: Option<&str>,
        source: &[u8],
        opts: &WriteOptions,
        batch: &mut WriteBatch,
    ) -> QuorixResult<WriteOutcome> {
        let outcome = self.index_doc_into(index, id, source, opts, batch, true);
        self.reroute_refused(
            outcome,
            &crate::remote_write::RemoteWrite {
                index,
                id,
                source: Some(source),
                opts,
            },
        )
    }

    pub(super) fn index_doc_into(
        &self,
        index: &str,
        id: Option<&str>,
        source: &[u8],
        opts: &WriteOptions,
        batch: &mut WriteBatch,
        defer_wal: bool,
    ) -> QuorixResult<WriteOutcome> {
        let opts_with_routing = self.with_alias_routing(index, opts)?;
        let opts = &*opts_with_routing;
        let effective_create_only = opts.create_only || id.is_none();
        match self.pipelines_before_creation(index, id, source, opts)? {
            Some(reroute::Rerouted::Dropped(outcome)) => return Ok(*outcome),
            Some(reroute::Rerouted::To {
                index,
                id,
                source,
                opts,
            }) => {
                return self.index_doc_into(
                    &index,
                    id.as_deref(),
                    &source,
                    &opts,
                    batch,
                    defer_wal,
                );
            }
            None => {}
        }
        for attempt in 0..=MAX_STALE_WRITE_INDEX_RETRIES {
            let target = self.resolve_write_target(index, effective_create_only)?;
            let target_name = match &target {
                WriteTarget::Index { name } => name.clone(),
                WriteTarget::DataStream { backing_index, .. } => backing_index.clone(),
            };
            let canonical = {
                let shard = match self.shard_to_write(&target_name) {
                    Ok(s) => s,
                    Err(_) if attempt < MAX_STALE_WRITE_INDEX_RETRIES => continue,
                    Err(e) => return Err(e),
                };
                let mut state = Self::lock(&shard);
                canonical_source(&mut state.arena, source)?
            };
            match self.execute_write_target(&target, id, None, &canonical, opts, batch, defer_wal) {
                Err(err) if err.is_retryable() && attempt < MAX_STALE_WRITE_INDEX_RETRIES => {
                    continue;
                }
                res => return res,
            }
        }
        Err(internal("exceeded max StaleWriteIndex retries"))
    }

    /// Indexes a document whose `canonical` bytes were already deduplicated (`_bulk` fast path).
    /// Automatically retries on [`QuorixError::StaleWriteIndex`] during concurrent data stream
    /// rollover.
    pub fn index_doc_canonical_by_name(
        &self,
        index: &str,
        id: Option<&str>,
        canonical: &[u8],
        opts: &WriteOptions,
    ) -> QuorixResult<WriteOutcome> {
        self.index_doc_canonical_by_name_with_wal_batch(index, id, canonical, opts, None)
    }

    /// [`Self::index_doc_canonical_by_name`] for a `_bulk` item: with a `batch` the WAL record is
    /// queued for the group commit and the operation is collected for replication. Without one
    /// the write is complete, WAL and replication included, when the call returns.
    pub(crate) fn index_doc_canonical_by_name_with_wal_batch(
        &self,
        index: &str,
        id: Option<&str>,
        canonical: &[u8],
        opts: &WriteOptions,
        wal_batch: Option<&mut WriteBatch>,
    ) -> QuorixResult<WriteOutcome> {
        self.index_doc_canonical_with_auto_id(index, id, None, canonical, opts, wal_batch)
    }

    pub(super) fn index_doc_canonical_with_auto_id(
        &self,
        index: &str,
        id: Option<&str>,
        auto_id: Option<quorix_index::id_index::FlakeId>,
        canonical: &[u8],
        opts: &WriteOptions,
        wal_batch: Option<&mut WriteBatch>,
    ) -> QuorixResult<WriteOutcome> {
        let opts_with_routing = self.with_alias_routing(index, opts)?;
        let opts = &*opts_with_routing;
        let mut local = WriteBatch::default();
        let defer_wal = wal_batch.is_some();
        let batch = wal_batch.unwrap_or(&mut local);
        let effective_create_only = opts.create_only || id.is_none();
        let mut result = Err(internal("exceeded max StaleWriteIndex retries"));
        for attempt in 0..=MAX_STALE_WRITE_INDEX_RETRIES {
            let target = match self.resolve_write_target(index, effective_create_only) {
                Ok(target) => target,
                Err(err) => {
                    result = Err(err);
                    break;
                }
            };
            match self.execute_write_target(&target, id, auto_id, canonical, opts, batch, defer_wal)
            {
                Err(err) if err.is_retryable() && attempt < MAX_STALE_WRITE_INDEX_RETRIES => {
                    continue;
                }
                res => {
                    result = res;
                    break;
                }
            }
        }
        if defer_wal {
            result
        } else {
            self.finish_single_write(local, result, opts.refresh.refreshes())
        }
    }

    pub(super) fn route_write_unit(
        &self,
        name: &str,
        id: Option<&str>,
        auto_id: Option<quorix_index::id_index::FlakeId>,
        routing: Option<&str>,
        ensure: bool,
    ) -> QuorixResult<(Arc<IndexShard>, Option<quorix_index::id_index::FlakeId>)> {
        let units = if ensure {
            match self.shard_units(name) {
                Ok(units) => units,
                Err(QuorixError::IndexNotFound { .. } | QuorixError::NoLocalCopy { .. }) => {
                    let first = self.ensure_index(name)?;
                    self.shard_units(&first.name)
                        .map_err(|err| self.refused_write(&first.name, err))?
                }
                Err(err) => return Err(err),
            }
        } else {
            self.shard_units_to_write(name)?
        };
        let Some(first) = units.first() else {
            return Err(QuorixError::NoLocalCopy {
                index: name.to_owned(),
            });
        };
        let meta = Self::lock(first).metadata.clone();
        let unit_count = self.unit_count_for(&meta);
        if unit_count <= 1 {
            let shard = units
                .into_iter()
                .find(|s| s.key.shard == 0)
                .ok_or_else(|| Self::no_local_shard_error(&meta.name, 0))?;
            return Ok((shard, auto_id));
        }
        let (unit, chosen_auto) = match id {
            Some(doc_id) => (Self::unit_of(&meta, unit_count, doc_id, routing), None),
            None => {
                let flake = auto_id.unwrap_or_else(|| first.pool.next_auto_id());
                let id_str = flake.to_base64_url_string();
                (
                    Self::unit_of(&meta, unit_count, &id_str, routing),
                    Some(flake),
                )
            }
        };
        let shard = units
            .into_iter()
            .find(|s| s.key.shard == unit)
            .ok_or_else(|| Self::no_local_shard_error(&meta.name, unit))?;
        Ok((shard, chosen_auto))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_write_target(
        &self,
        target: &WriteTarget,
        id: Option<&str>,
        auto_id: Option<quorix_index::id_index::FlakeId>,
        canonical: &[u8],
        opts: &WriteOptions,
        batch: &mut WriteBatch,
        defer_wal: bool,
    ) -> QuorixResult<WriteOutcome> {
        let concurrency = opts.concurrency()?;
        let state_snapshot = self.store.current_state();
        match target {
            WriteTarget::Index { name } => {
                let (default_pipeline, final_pipeline) = {
                    let shard = self.shard_to_write(name)?;
                    let mut guard = Self::lock(&shard);
                    if let Some(latest) = state_snapshot.index_by_uuid(&shard.uuid)
                        && !Arc::ptr_eq(&guard.metadata, latest)
                    {
                        self.sync_metadata(&shard, &mut guard)?;
                    }
                    self.check_write_allowed_for_opts(&guard.metadata, opts.resize_copy_target)?;
                    (
                        guard
                            .metadata
                            .settings
                            .extra
                            .get("index.default_pipeline")
                            .cloned(),
                        guard
                            .metadata
                            .settings
                            .extra
                            .get("index.final_pipeline")
                            .cloned(),
                    )
                };
                let (initial, final_p) = if opts.pipeline_done {
                    (None, None)
                } else {
                    (
                        match opts.pipeline.as_deref() {
                            Some("_none") => None,
                            Some(p) => Some(p),
                            None => default_pipeline.as_deref().filter(|p| *p != "_none"),
                        },
                        final_pipeline.as_deref().filter(|p| *p != "_none"),
                    )
                };

                let target_has_semantic =
                    !opts.pipeline_done && index_has_semantic_fields(&state_snapshot, name);
                let (eff_index, eff_id, eff_bytes, patched_opts): (
                    String,
                    Option<String>,
                    Vec<u8>,
                    Option<WriteOptions>,
                ) = if initial.is_some() || final_p.is_some() || target_has_semantic {
                    let out = self.hooks.ingest_write().execute_single(
                        self,
                        crate::engine_hooks::SingleIngestInput {
                            state: &state_snapshot,
                            index: name,
                            id,
                            routing: opts.routing.as_deref(),
                            source: canonical,
                            initial_pipeline: initial,
                            final_pipeline: final_p,
                            seed_opts: Some(opts),
                            apply_semantic: !opts.pipeline_done,
                            fixed_semantic_index: None,
                            caller: opts.user.as_ref(),
                        },
                    )?;
                    if out.dropped {
                        return Ok(WriteOutcome {
                            index: out.index,
                            shard: 0,
                            id: out.id.unwrap_or_default(),
                            version: 0,
                            result: WriteResult::Noop,
                            seq_no: -1,
                            primary_term: 0,
                            forced_refresh: false,
                            shards: ShardAck::single(),
                        });
                    }
                    let resolved_index = crate::index_date_math::resolve_text(&out.index)?;
                    (resolved_index, out.id, out.source, out.patched_opts)
                } else {
                    (name.clone(), id.map(str::to_owned), Vec::new(), None)
                };
                let opts = patched_opts.as_ref().unwrap_or(opts);
                let concurrency = if patched_opts.is_some() {
                    opts.concurrency()?
                } else {
                    concurrency
                };
                let (target_shard, chosen_auto) = if eff_index != *name {
                    if let Some(user) = &opts.user
                        && user.access.is_some()
                    {
                        self.hooks
                            .bulk_access()
                            .check_bulk_index(self, user, &eff_index)?;
                    }
                    self.route_write_unit(
                        &eff_index,
                        eff_id.as_deref(),
                        auto_id,
                        opts.routing.as_deref(),
                        true,
                    )?
                } else {
                    self.route_write_unit(
                        name,
                        eff_id.as_deref(),
                        auto_id,
                        opts.routing.as_deref(),
                        false,
                    )?
                };
                let write_bytes = if eff_bytes.is_empty() {
                    canonical
                } else {
                    eff_bytes.as_slice()
                };
                if let Err(err) = self.begin_primary_write(batch, &target_shard, opts) {
                    // The pipeline sent the document to an index that another node leads; the
                    // pipeline is not run again there.
                    if eff_index != *name
                        && crate::remote_write::not_executed(&err)
                        && let Some(writer) = self.remote_writer.get()
                    {
                        let remote_opts = WriteOptions {
                            pipeline: Some("_none".to_owned()),
                            ..opts.clone()
                        };
                        return writer.write(&crate::remote_write::RemoteWrite {
                            index: &eff_index,
                            id: eff_id.as_deref(),
                            source: Some(write_bytes),
                            opts: &remote_opts,
                        });
                    }
                    return Err(err);
                }
                let (guard, outcome) = self.write_releasing_for_mapping(
                    &target_shard,
                    true,
                    opts.resize_copy_target,
                    eff_id.as_deref(),
                    chosen_auto,
                    opts.generated_id && eff_index == *name,
                    write_bytes,
                    opts.routing.as_deref(),
                    opts.create_only,
                    concurrency,
                    !defer_wal,
                )?;
                if outcome.result != WriteResult::Noop {
                    batch
                        .touched
                        .insert((target_shard.name.clone(), target_shard.key.shard));
                }
                self.record_index_op(
                    batch,
                    &target_shard,
                    &outcome,
                    write_bytes,
                    opts.routing.as_deref(),
                    defer_wal,
                );
                let needs_compaction = if opts.refresh.refreshes() {
                    drop(guard);
                    let (_, needs) = self.finish_write(&target_shard, opts.refresh)?;
                    needs
                } else {
                    drop(guard);
                    false
                };
                if needs_compaction {
                    self.maybe_spawn_background_compaction(&target_shard);
                }
                Ok(WriteOutcome {
                    forced_refresh: opts.refresh == RefreshPolicy::Immediate,
                    ..outcome
                })
            }
            WriteTarget::DataStream {
                data_stream,
                timestamp_field,
                backing_index,
                expected_generation,
            } => {
                let current_state = self.store.current_state();
                let Some(ds) = current_state.data_stream(data_stream) else {
                    return Err(QuorixError::ResourceNotFound {
                        resource_type: "data_stream".to_owned(),
                        resource_id: data_stream.clone(),
                        reason: format!("no such data stream [{data_stream}]"),
                    });
                };
                if ds.generation != *expected_generation {
                    return Err(QuorixError::StaleWriteIndex {
                        data_stream: data_stream.clone(),
                        expected_generation: *expected_generation,
                        current_generation: ds.generation,
                        current_write_index: ds
                            .current_write_index()
                            .unwrap_or_default()
                            .to_owned(),
                    });
                }
                if let Some(expected) = opts.resize_copy_target {
                    return Err(QuorixError::IllegalState {
                        reason: format!(
                            "resize target [{backing_index}] was replaced by data stream [{data_stream}] (expected uuid [{expected}])"
                        ),
                    });
                }
                let shard = self.shard_to_write(backing_index)?;
                let (default_pipeline, final_pipeline) = {
                    let mut guard = Self::lock(&shard);
                    if let Some(latest) = current_state.index_by_uuid(&shard.uuid)
                        && !Arc::ptr_eq(&guard.metadata, latest)
                    {
                        self.sync_metadata(&shard, &mut guard)?;
                    }
                    (
                        guard
                            .metadata
                            .settings
                            .extra
                            .get("index.default_pipeline")
                            .cloned(),
                        guard
                            .metadata
                            .settings
                            .extra
                            .get("index.final_pipeline")
                            .cloned(),
                    )
                };
                let (initial, final_p) = if opts.pipeline_done {
                    (None, None)
                } else {
                    (
                        match opts.pipeline.as_deref() {
                            Some("_none") => None,
                            Some(p) => Some(p),
                            None => default_pipeline.as_deref().filter(|p| *p != "_none"),
                        },
                        final_pipeline.as_deref().filter(|p| *p != "_none"),
                    )
                };
                let target_has_semantic =
                    !opts.pipeline_done && index_has_semantic_fields(&current_state, backing_index);
                let (eff_id, eff_bytes): (Option<String>, Vec<u8>) =
                    if initial.is_some() || final_p.is_some() || target_has_semantic {
                        let out = self.hooks.ingest_write().execute_single(
                            self,
                            crate::engine_hooks::SingleIngestInput {
                                state: &current_state,
                                index: backing_index,
                                id,
                                routing: opts.routing.as_deref(),
                                source: canonical,
                                initial_pipeline: initial,
                                final_pipeline: final_p,
                                seed_opts: None,
                                apply_semantic: target_has_semantic,
                                fixed_semantic_index: Some(backing_index),
                                caller: opts.user.as_ref(),
                            },
                        )?;
                        if out.dropped {
                            return Ok(WriteOutcome {
                                index: backing_index.clone(),
                                shard: 0,
                                id: out.id.unwrap_or_default(),
                                version: 0,
                                result: WriteResult::Noop,
                                seq_no: -1,
                                primary_term: 0,
                                forced_refresh: false,
                                shards: ShardAck::single(),
                            });
                        }
                        (out.id, out.source)
                    } else {
                        (id.map(str::to_owned), Vec::new())
                    };
                let write_bytes = if eff_bytes.is_empty() {
                    canonical
                } else {
                    eff_bytes.as_slice()
                };
                // Validate mandatory timestamp field after ingest pipelines (e.g. `date` processor) run.
                validate_data_stream_timestamp(write_bytes, timestamp_field, data_stream)?;
                let (target_shard, chosen_auto) = self.route_write_unit(
                    backing_index,
                    eff_id.as_deref(),
                    auto_id,
                    opts.routing.as_deref(),
                    false,
                )?;
                self.begin_primary_write(batch, &target_shard, opts)?;
                let (guard, outcome) = self.write_releasing_for_mapping(
                    &target_shard,
                    false,
                    None,
                    eff_id.as_deref(),
                    chosen_auto,
                    opts.generated_id,
                    write_bytes,
                    opts.routing.as_deref(),
                    true,
                    concurrency,
                    !defer_wal,
                )?;
                if outcome.result != WriteResult::Noop {
                    batch
                        .touched
                        .insert((target_shard.name.clone(), target_shard.key.shard));
                }
                self.record_index_op(
                    batch,
                    &target_shard,
                    &outcome,
                    write_bytes,
                    opts.routing.as_deref(),
                    defer_wal,
                );
                let needs_compaction = if opts.refresh.refreshes() {
                    drop(guard);
                    let (_, needs) = self.finish_write(&target_shard, opts.refresh)?;
                    needs
                } else {
                    drop(guard);
                    false
                };
                if needs_compaction {
                    self.maybe_spawn_background_compaction(&target_shard);
                }
                Ok(WriteOutcome {
                    forced_refresh: opts.refresh == RefreshPolicy::Immediate,
                    ..outcome
                })
            }
        }
    }

    /// Refreshes `shard` under `refresh_lock` when requested by `refresh`. Callers must NOT hold
    /// `shard.state` so `refresh_lock -> shard.state` ordering is preserved.
    pub(super) fn finish_write(
        &self,
        shard: &IndexShard,
        refresh: RefreshPolicy,
    ) -> QuorixResult<(bool, bool)> {
        if refresh.refreshes() {
            let refresh_guard = shard.lock_refresh();
            // The write is in the pool, so the cut of this refresh holds it; it needs no state
            // frozen over the commit.
            let needs_compaction = Self::run_refresh_with_guard(
                shard,
                &refresh_guard,
                self.persistence.as_deref(),
                false,
            )?;
            // `wait_for` makes the write visible but does not force a refresh.
            return Ok((refresh == RefreshPolicy::Immediate, needs_compaction));
        }
        Ok((false, false))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_locked(
        &self,
        shard: &IndexShard,
        state: &mut ShardState,
        id: Option<&str>,
        canonical: &[u8],
        routing: Option<&str>,
        create_only: bool,
        concurrency: ConcurrencyCheck,
    ) -> QuorixResult<WriteOutcome> {
        self.write_locked_inner(
            shard,
            state,
            id,
            canonical,
            routing,
            create_only,
            concurrency,
            WriteMode::Primary {
                persist_wal: true,
                lenient: false,
            },
        )
    }

    /// Runs [`Self::write_locked_step`] and commits discovered mappings while the caller keeps
    /// the shard lock. For paths that cannot release the lock between steps.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_locked_inner(
        &self,
        shard: &IndexShard,
        state: &mut ShardState,
        id: Option<&str>,
        canonical: &[u8],
        routing: Option<&str>,
        create_only: bool,
        concurrency: ConcurrencyCheck,
        mode: WriteMode,
    ) -> QuorixResult<WriteOutcome> {
        for _ in 0..MAPPING_RETRIES {
            if matches!(mode, WriteMode::Primary { .. }) {
                if shard.is_wal_failed() {
                    return Err(shard.wal_failed_error(" and is being replaced"));
                }
                if shard.is_detached() {
                    return Err(shard.detached_error());
                }
            }
            match self
                .write_locked_step(
                    shard,
                    state,
                    id,
                    None,
                    false,
                    canonical,
                    routing,
                    create_only,
                    concurrency,
                    mode,
                )
                .inspect_err(|err| note_index_failure(shard, err))?
            {
                WriteStep::Done(outcome) => return Ok(outcome),
                WriteStep::Mapping(group) => {
                    self.commit_discovered_mapping(shard, group)?;
                    self.sync_metadata(shard, state)?;
                }
            }
        }
        Err(internal("the mapping of a document did not settle"))
    }

    /// Writes one document under the shard lock. A dynamic mapping change is committed with
    /// the lock released: the follower of the cluster state needs that lock, and the change may
    /// take a round trip through the cluster. Returns the guard of the shard with the outcome.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_releasing_for_mapping<'a>(
        &self,
        shard: &'a IndexShard,
        check_blocks: bool,
        resize_copy_target: Option<IndexUuid>,
        id: Option<&str>,
        auto_id: Option<quorix_index::id_index::FlakeId>,
        generated_id: bool,
        canonical: &[u8],
        routing: Option<&str>,
        create_only: bool,
        concurrency: ConcurrencyCheck,
        persist_wal: bool,
    ) -> QuorixResult<(MutexGuard<'a, ShardState>, WriteOutcome)> {
        for _ in 0..MAPPING_RETRIES {
            let mut guard = Self::lock(shard);
            if shard.is_wal_failed() {
                return Err(shard.wal_failed_error(" and is being replaced"));
            }
            if shard.is_detached() {
                return Err(shard.detached_error());
            }
            if let Some(latest) = self.store.current_state().index_by_uuid(&shard.uuid)
                && !Arc::ptr_eq(&guard.metadata, latest)
            {
                self.sync_metadata(shard, &mut guard)?;
            }
            if check_blocks {
                self.check_write_allowed_for_opts(&guard.metadata, resize_copy_target)?;
                Self::check_routing_rules(shard, &guard.metadata, id, auto_id, routing)?;
                crate::join_field::check_routing(&guard.metadata.mapping, canonical, routing)?;
            }
            match self
                .write_locked_step(
                    shard,
                    &mut guard,
                    id,
                    auto_id,
                    generated_id,
                    canonical,
                    routing,
                    create_only,
                    concurrency,
                    WriteMode::Primary {
                        persist_wal,
                        lenient: resize_copy_target.is_some(),
                    },
                )
                .inspect_err(|err| note_index_failure(shard, err))?
            {
                WriteStep::Done(outcome) => return Ok((guard, outcome)),
                WriteStep::Mapping(group) => {
                    drop(guard);
                    self.commit_discovered_mapping(shard, group)?;
                    self.apply_cluster_state()?;
                }
            }
        }
        Err(internal("the mapping of a document did not settle"))
    }

    /// Commits the fields a document discovered into the mapping of the index.
    pub(super) fn commit_discovered_mapping(
        &self,
        shard: &IndexShard,
        group: DocMappingGroup,
    ) -> QuorixResult<()> {
        let delta = PutMappingDelta::new(shard.uuid, vec![group]);
        let outcome = self
            .store
            .apply_delta_sync(ClusterStateDelta::PutMappingDelta(delta))?;
        if let Some(rej) = outcome.rejected_groups.first() {
            return Err(mapping_rejection_error(&shard.name, &rej.reason));
        }
        Ok(())
    }

    /// The rules of the mapping and settings for the routing of a write.
    pub(super) fn check_routing_rules(
        shard: &IndexShard,
        meta: &IndexMetadata,
        id: Option<&str>,
        auto_id: Option<quorix_index::id_index::FlakeId>,
        routing: Option<&str>,
    ) -> QuorixResult<()> {
        if !meta.mapping.routing_required
            && !meta
                .settings
                .extra
                .contains_key("index.routing_partition_size")
        {
            return Ok(());
        }
        let auto;
        let doc_id = match id {
            Some(id) => id,
            None => {
                let flake = auto_id.unwrap_or_else(|| shard.pool.next_auto_id());
                auto = DocumentId::auto_generated(flake).to_id_string();
                auto.as_str()
            }
        };
        crate::routing_ops::check_write(meta, doc_id, routing)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_locked_step(
        &self,
        shard: &IndexShard,
        state: &mut ShardState,
        id: Option<&str>,
        auto_id: Option<quorix_index::id_index::FlakeId>,
        generated_id: bool,
        canonical: &[u8],
        routing: Option<&str>,
        create_only: bool,
        concurrency: ConcurrencyCheck,
        mode: WriteMode,
    ) -> QuorixResult<WriteStep> {
        if matches!(mode, WriteMode::Primary { .. }) && !create_only {
            crate::doc_checks::check_append_only(&state.metadata, "INDEX", id)?;
        }
        if matches!(mode, WriteMode::Primary { .. }) {
            Self::check_routing_rules(shard, &state.metadata, id, auto_id, routing)?;
        }
        let started = std::time::Instant::now();
        // The term is read once per operation.
        let primary_term = match mode {
            WriteMode::Replicated { term, .. } => PrimaryTerm::new(term.max(1)),
            WriteMode::Primary { .. } => PrimaryTerm::new(shard.repl.term()),
        };
        // 1. Dynamic / strict mapping preparation.
        let has_nested = mapping_has_nested_fields(&state.metadata.mapping);
        let (parent_canonical_owned, extracted_nested_children) = if has_nested {
            crate::nested_split::split_nested_document(canonical, &state.metadata.mapping)
        } else {
            (None, Vec::new())
        };
        crate::nested_split::check_nested_limit(
            extracted_nested_children.len(),
            &state.metadata.settings,
        )?;
        let strict_validation = matches!(mode, WriteMode::Primary { lenient: false, .. });
        let parent_input = parent_canonical_owned.as_deref().unwrap_or(canonical);
        let prepared = MappingEngine::new()
            .with_strict_validation(strict_validation)
            .prepare_document_with_scratch_and_settings(
                &shard.name,
                &state.metadata.mapping,
                &state.metadata.settings,
                0,
                parent_input,
                &mut state.scratch,
            )
            .map_err(normalize_mapping_limit_error)
            .map_err(prefix_xcontent_parse_error)
            .map_err(|err| name_document(shard, id, err))?;
        let mut prepared_nested: Vec<(Vec<u8>, u8, String, PreparedDocument<'static>)> =
            Vec::with_capacity(extracted_nested_children.len());
        // Each nested object is read with the fields that the parts before it added.
        let mut discovered = DiscoveredFields::default();
        if !extracted_nested_children.is_empty()
            && let Some(group) = &prepared.discovered_delta
        {
            discovered.add(&shard.name, &state.metadata, group)?;
        }
        for part in extracted_nested_children {
            let wrapped = crate::nested_split::wrap_in_path(
                &part.path,
                part.own.as_deref().unwrap_or(&part.source),
            );
            let child_prep = MappingEngine::new()
                .with_strict_validation(strict_validation)
                .prepare_document_with_scratch_and_settings(
                    &shard.name,
                    discovered
                        .mapping
                        .as_ref()
                        .unwrap_or(&state.metadata.mapping),
                    &state.metadata.settings,
                    0,
                    &wrapped,
                    &mut state.scratch,
                )
                .map_err(normalize_mapping_limit_error)
                .map_err(prefix_xcontent_parse_error)
                .map_err(|err| name_document(shard, id, err))?;
            if let Some(group) = &child_prep.discovered_delta {
                discovered.add(&shard.name, &state.metadata, group)?;
            }
            prepared_nested.push((part.source, part.depth, part.path, child_prep.into_owned()));
        }
        if let Some(group) = discovered
            .group
            .or_else(|| prepared.discovered_delta.clone())
        {
            if matches!(mode, WriteMode::Replicated { replica: true, .. }) {
                return Err(replica::mapping_missing_error(&shard.name));
            }
            crate::mapping_limits::check_dynamic(&group.fields, &state.metadata.settings)?;
            return Ok(WriteStep::Mapping(group));
        }

        // 2. Index through the DWPT pool. Unflushed overwrites are recorded in
        //    `LiveVersionMap::superseded` and tombstoned when their buffer flushes, so writing
        //    does not force a refresh (which would also publish uncommitted docs when
        //    `index.refresh_interval` is `-1`). For single-document writes the durable WAL append
        //    happens inside the pool pre-commit hook strictly BEFORE the in-memory live version
        //    map/DWPT mutation, so a failed WAL write never leaves phantom un-persisted data.
        let doc_id = doc_id_for_write(id, auto_id, generated_id, &shard.pool)?;
        let doc_id_string = doc_id.to_id_string();
        let pool = Arc::clone(&shard.pool);
        let join_values =
            crate::join_field::join_values(&state.metadata.mapping, canonical, &doc_id_string)?;
        let mut fields = resolve_dwpt_fields(&shard.registry, &prepared);
        let companion_terms: Vec<(FieldId, String, String)> =
            if mapping_has_completion_fields(&state.metadata.mapping) {
                let analyzers = self.analyzers_for_index(&shard.name);
                let raw = build_completion_companion_terms(
                    &prepared,
                    &state.metadata.mapping,
                    &analyzers,
                )?;
                let mut reg = shard.registry.write().unwrap_or_else(|p| p.into_inner());
                raw.into_iter()
                    .map(|(name, val)| (reg.get_or_assign(&name), name, val))
                    .collect()
            } else {
                Vec::new()
            };
        for (fid, name, val) in &companion_terms {
            fields.push((*fid, name.as_str(), DwptFieldValue::Keyword(val.as_str())));
        }
        if let Some(join) = &join_values {
            fields.retain(|(_, name, _)| *name != join.field.as_str());
            let mut registry = shard.registry.write().unwrap_or_else(|p| p.into_inner());
            fields.push((
                registry.get_or_assign(&join.field),
                join.field.as_str(),
                DwptFieldValue::Keyword(join.relation.as_str()),
            ));
            for (link, value) in &join.links {
                fields.push((
                    registry.get_or_assign(link),
                    link.as_str(),
                    DwptFieldValue::Keyword(value.as_str()),
                ));
            }
        }
        if let Some(routing) = routing {
            // Kept for every routed document: reads and hits show `_routing` after a refresh.
            let fid = shard
                .registry
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .get_or_assign(crate::join_field::ROUTING_FIELD);
            fields.push((
                fid,
                crate::join_field::ROUTING_FIELD,
                DwptFieldValue::Keyword(routing),
            ));
        }
        if has_nested {
            let root_fid = shard
                .registry
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .get_or_assign(QUORIX_ROOT_FIELD);
            fields.push((root_fid, QUORIX_ROOT_FIELD, DwptFieldValue::Keyword("1")));
        }
        let path_fid = (!prepared_nested.is_empty()).then(|| {
            shard
                .registry
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .get_or_assign(quorix_query::NESTED_PATH_FIELD)
        });
        let nested_field_vecs: Vec<Vec<(FieldId, &str, DwptFieldValue<'_>)>> = prepared_nested
            .iter()
            .map(|(_, _, path, child_prep)| {
                let mut fields = resolve_dwpt_fields(&shard.registry, child_prep);
                if let Some(fid) = path_fid {
                    fields.push((
                        fid,
                        quorix_query::NESTED_PATH_FIELD,
                        DwptFieldValue::Keyword(path.as_str()),
                    ));
                }
                fields
            })
            .collect();
        let nested_slices: Vec<quorix_index::dwpt::NestedChild<'_>> = prepared_nested
            .iter()
            .zip(nested_field_vecs.iter())
            .map(|((raw, depth, _, _), fvec)| (raw.as_slice(), *depth, fvec.as_slice()))
            .collect();
        let stored_buf: Option<Bytes> = {
            let m = shard.unscoped_mapping.load();
            if m.source_includes.is_empty() && m.source_excludes.is_empty() {
                None
            } else {
                let filter = quorix_search::SourceFilter::Filtered {
                    includes: m.source_includes.clone(),
                    excludes: m.source_excludes.clone(),
                };
                project(&filter, &Bytes::copy_from_slice(canonical))?
            }
        };
        let stored_source: &[u8] = stored_buf.as_deref().unwrap_or(canonical);
        let doc = DwptDocument {
            id: doc_id,
            op_type: if create_only {
                DocOpType::Create
            } else {
                DocOpType::Index
            },
            concurrency,
            primary_term,
            fields: &fields,
            raw_source: stored_source,
        };
        let _write = pool.begin_write();
        let log_failed = std::sync::atomic::AtomicBool::new(false);
        let wal_record = |seq_no: SeqNo, term: PrimaryTerm, version: u64| -> QuorixResult<()> {
            let Some(p) = &self.persistence else {
                return Ok(());
            };
            let appended = p.on_wal_record(
                &shard.name,
                shard.key,
                shard.persistence_epoch(),
                &WalOp {
                    seq_no: u64::try_from(seq_no.as_i64().max(0)).unwrap_or(0),
                    primary_term: term.as_u64(),
                    version,
                    kind: WalOpKind::Index,
                    routing,
                    id: &doc_id_string,
                    source: canonical,
                },
            );
            log_failed.store(appended.is_err(), Ordering::Release);
            appended
        };
        let outcome = match mode {
            WriteMode::Replicated { stamp, .. } => {
                if nested_slices.is_empty() {
                    pool.apply_replicated_document(&doc, stamp)
                } else {
                    pool.apply_replicated_document_with_nested_children(&doc, &nested_slices, stamp)
                }
            }
            WriteMode::Primary {
                persist_wal: true, ..
            } if self.persistence.is_some() => {
                if nested_slices.is_empty() {
                    pool.index_document_with_pre_wal(&doc, wal_record)
                } else {
                    pool.index_document_with_nested_children_and_pre_wal(
                        &doc,
                        &nested_slices,
                        wal_record,
                    )
                }
            }
            WriteMode::Primary { .. } => {
                if nested_slices.is_empty() {
                    pool.index_document(&doc)
                } else {
                    pool.index_document_with_nested_children(&doc, &nested_slices)
                }
            }
        };
        let res = match outcome {
            Ok(res) => res,
            Err(err) => {
                self.record_burned_seq_nos(shard);
                if log_failed.load(Ordering::Acquire) {
                    if let Some(p) = &self.persistence {
                        self.drain_async_wal_errors(p.as_ref());
                    }
                    self.close_log_of_failed_write(shard, &err);
                }
                return Err(err);
            }
        };
        if res.stale {
            drop(nested_slices);
            drop(nested_field_vecs);
            drop(prepared_nested);
            drop(fields);
            drop(prepared);
            return Ok(WriteStep::Done(WriteOutcome {
                index: shard.name.clone(),
                shard: shard.key.shard,
                id: res.id,
                version: res.version,
                result: WriteResult::Noop,
                seq_no: res.seq_no.as_i64(),
                primary_term: res.primary_term.as_u64(),
                forced_refresh: false,
                shards: ShardAck::single(),
            }));
        }
        drop(nested_slices);
        drop(nested_field_vecs);
        drop(prepared_nested);
        drop(fields);
        drop(prepared);

        if res.auto_flushed_bytes > 0 {
            let vmap = shard.pool.live_version_map();
            prune_pending_and_shrink(state, &vmap);
            if vmap.is_unflushed_at(&res.id, res.seq_no) {
                state.pending.insert(
                    res.id.clone(),
                    PendingDoc {
                        seq_no: res.seq_no.as_i64(),
                        source: stored_buf.unwrap_or_else(|| Bytes::copy_from_slice(canonical)),
                        routing: routing.map(str::to_owned),
                    },
                );
            }
        } else {
            state.pending.insert(
                res.id.clone(),
                PendingDoc {
                    seq_no: res.seq_no.as_i64(),
                    source: stored_buf.unwrap_or_else(|| Bytes::copy_from_slice(canonical)),
                    routing: routing.map(str::to_owned),
                },
            );
        }
        shard.has_unrefreshed_writes.store(true, Ordering::Release);
        shard.index_total.fetch_add(1, Ordering::Relaxed);
        shard
            .stats
            .on_index(started.elapsed(), canonical.len() as u64);
        Ok(WriteStep::Done(WriteOutcome {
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
        }))
    }

    /// Deletes a document.
    pub fn delete_doc(
        &self,
        index: &str,
        id: &str,
        opts: &WriteOptions,
    ) -> QuorixResult<WriteOutcome> {
        let outcome = self.delete_doc_here(index, id, opts);
        self.reroute_refused(
            outcome,
            &crate::remote_write::RemoteWrite {
                index,
                id: Some(id),
                source: None,
                opts,
            },
        )
    }

    /// [`Self::delete_doc`] that never hands the write to another node (see
    /// [`Self::index_doc_here`]).
    pub fn delete_doc_here(
        &self,
        index: &str,
        id: &str,
        opts: &WriteOptions,
    ) -> QuorixResult<WriteOutcome> {
        self.delete_doc_with_wal_batch(index, id, opts, None)
    }

    /// [`Self::delete_doc_here`] verifying that this node holds physical shard unit `key`.
    pub fn delete_unit_doc_here(
        &self,
        key: ShardKey,
        name: &str,
        id: &str,
        opts: &WriteOptions,
    ) -> QuorixResult<WriteOutcome> {
        let shard = self.shard_unit(name, key.shard)?;
        if shard.key != key {
            return Err(Self::no_local_shard_error(name, key.shard));
        }
        self.delete_doc_here(name, id, opts)
    }

    /// [`Self::delete_doc`] for a `_bulk` item: with a `batch` the WAL record is queued for the
    /// group commit and the operation is collected for replication.
    pub(crate) fn delete_doc_with_wal_batch(
        &self,
        index: &str,
        id: &str,
        opts: &WriteOptions,
        wal_batch: Option<&mut WriteBatch>,
    ) -> QuorixResult<WriteOutcome> {
        let mut local = WriteBatch::default();
        let defer_wal = wal_batch.is_some();
        let batch = wal_batch.unwrap_or(&mut local);
        let result = self.delete_doc_into(index, id, opts, batch, defer_wal);
        if defer_wal {
            result
        } else {
            self.finish_single_write(local, result, opts.refresh.refreshes())
        }
    }

    /// [`Self::delete_doc`] that leaves the WAL record in `batch` (see
    /// [`Self::index_doc_with_wal_batch`]).
    pub(crate) fn delete_doc_in_batch(
        &self,
        index: &str,
        id: &str,
        opts: &WriteOptions,
        batch: &mut WriteBatch,
    ) -> QuorixResult<WriteOutcome> {
        let outcome = self.delete_doc_into(index, id, opts, batch, true);
        self.reroute_refused(
            outcome,
            &crate::remote_write::RemoteWrite {
                index,
                id: Some(id),
                source: None,
                opts,
            },
        )
    }

    pub(super) fn delete_doc_into(
        &self,
        index: &str,
        id: &str,
        opts: &WriteOptions,
        batch: &mut WriteBatch,
        defer_wal: bool,
    ) -> QuorixResult<WriteOutcome> {
        let opts_with_routing = self.with_alias_routing(index, opts)?;
        let opts = &*opts_with_routing;
        if self.store.current_state().data_stream(index).is_some() {
            return Err(QuorixError::IllegalArgument {
                reason: DATA_STREAM_CREATE_ONLY_ERR.to_owned(),
            });
        }
        let target = self.resolve_write_alias_target(index)?;
        let concurrency = opts.concurrency()?;
        if target.is_none()
            && !self.exists_index(index)
            && matches!(
                concurrency,
                ConcurrencyCheck::Version {
                    version_type: VersionType::External | VersionType::ExternalGte,
                    ..
                }
            )
        {
            self.ensure_index(index)?;
        }
        let shard = self.shard_for_doc_to_write(
            target.as_deref().unwrap_or(index),
            id,
            opts.routing.as_deref(),
        )?;
        self.begin_primary_write(batch, &shard, opts)?;
        let mut state = Self::lock(&shard);
        self.check_write_allowed(&state.metadata)?;
        crate::routing_ops::check_read(&state.metadata, id, opts.routing.as_deref())?;
        crate::doc_checks::check_append_only(&state.metadata, "DELETE", Some(id))?;
        if self.unit_count_for(&state.metadata) <= 1
            && state.metadata.settings.number_of_shards > 1
            && let Some(doc) = Self::read_locked(
                &shard,
                &mut state,
                id,
                true,
                &SecurityContext::unrestricted(),
            )?
            && crate::doc_checks::misrouted(
                &state.metadata,
                id,
                doc.routing.as_deref(),
                opts.routing.as_deref(),
            )
        {
            // The delete reaches a shard that does not hold the document.
            return Ok(WriteOutcome {
                index: shard.name.clone(),
                shard: shard.key.shard,
                id: id.to_owned(),
                version: 1,
                result: WriteResult::NotFound,
                seq_no: 0,
                primary_term: shard.repl.term(),
                forced_refresh: false,
                shards: ShardAck::single(),
            });
        }
        let (outcome, sequenced) =
            self.delete_locked_inner(&shard, &mut state, id, concurrency, !defer_wal)?;
        if sequenced {
            batch.touched.insert((shard.name.clone(), shard.key.shard));
            self.record_delete_op(batch, &shard, &outcome, defer_wal);
        }
        drop(state);
        let (refreshed, needs_compaction) = self.finish_write(&shard, opts.refresh)?;
        if needs_compaction {
            self.maybe_spawn_background_compaction(&shard);
        }
        Ok(WriteOutcome {
            forced_refresh: refreshed,
            ..outcome
        })
    }

    pub(super) fn delete_locked(
        &self,
        shard: &IndexShard,
        state: &mut ShardState,
        id: &str,
        concurrency: ConcurrencyCheck,
    ) -> QuorixResult<(WriteOutcome, bool)> {
        self.delete_locked_inner(shard, state, id, concurrency, true)
    }

    pub(super) fn delete_locked_inner(
        &self,
        shard: &IndexShard,
        state: &mut ShardState,
        id: &str,
        concurrency: ConcurrencyCheck,
        persist_wal: bool,
    ) -> QuorixResult<(WriteOutcome, bool)> {
        if shard.is_wal_failed() {
            return Err(shard.wal_failed_error(" and is being replaced"));
        }
        if shard.is_detached() {
            return Err(shard.detached_error());
        }
        let started = std::time::Instant::now();
        let primary_term = PrimaryTerm::new(shard.repl.term());
        let vmap = shard.pool.live_version_map();
        let pool = Arc::clone(&shard.pool);
        let log_failed = std::sync::atomic::AtomicBool::new(false);
        let res = match &self.persistence {
            Some(p) if persist_wal => pool.delete_document_with_pre_wal(
                id,
                primary_term,
                concurrency,
                |seq_no, term, version| {
                    let appended = p.on_wal_record(
                        &shard.name,
                        shard.key,
                        shard.persistence_epoch(),
                        &WalOp {
                            seq_no: u64::try_from(seq_no.as_i64().max(0)).unwrap_or(0),
                            primary_term: term.as_u64(),
                            version,
                            kind: WalOpKind::Delete,
                            routing: None,
                            id,
                            source: &[],
                        },
                    );
                    log_failed.store(appended.is_err(), Ordering::Release);
                    appended
                },
            ),
            _ => pool.delete_document(id, primary_term, concurrency),
        };
        let res = match res {
            Ok(res) => res,
            Err(err) => {
                self.record_burned_seq_nos(shard);
                if log_failed.load(Ordering::Acquire) {
                    if let Some(p) = &self.persistence {
                        self.drain_async_wal_errors(p.as_ref());
                    }
                    self.close_log_of_failed_write(shard, &err);
                }
                return Err(err);
            }
        };
        state.pending.remove(id);
        shard.has_unrefreshed_writes.store(true, Ordering::Release);
        shard.delete_total.fetch_add(1, Ordering::Relaxed);
        shard
            .stats
            .on_delete(started.elapsed(), id.len() as u64 + 32);
        let seq_no = if res.seq_no.is_assigned() {
            res.seq_no.as_i64()
        } else {
            vmap.max_seq_no()
                .as_i64()
                .max(SeqNo::NO_OPS_PERFORMED.as_i64())
        };
        Ok((
            WriteOutcome {
                index: shard.name.clone(),
                shard: shard.key.shard,
                id: id.to_owned(),
                version: res.version,
                result: match res.result {
                    DeleteResultKind::Deleted => WriteResult::Deleted,
                    DeleteResultKind::NotFound => WriteResult::NotFound,
                },
                seq_no,
                primary_term: res.primary_term.as_u64(),
                forced_refresh: false,
                shards: ShardAck::single(),
            },
            res.seq_no.is_assigned(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_get_refresh_search_delete_roundtrip() {
        let engine = engine();
        let created = engine
            .index_doc(
                "t",
                Some("1"),
                br#"{"title":"hello world","n":1}"#,
                &WriteOptions::default(),
            )
            .expect("index");
        assert_eq!(created.result, WriteResult::Created);
        assert_eq!(created.version, 1);

        // Real-time GET sees the unrefreshed write; _search does not.
        let got = engine
            .get_doc("t", "1", true, false)
            .expect("get")
            .expect("found");
        assert_eq!(&got.source[..], br#"{"title":"hello world","n":1}"#);
        let targets = engine
            .resolve_indices(Some("t"), false, true)
            .expect("resolve");
        let before = engine.search(&targets, &match_all()).expect("search");
        assert_eq!(before.response.total_hits.value, 0);

        engine.refresh_index("t").expect("refresh");
        let after = engine.search(&targets, &match_all()).expect("search");
        assert_eq!(after.response.total_hits.value, 1);
        assert_eq!(after.hit_indices, vec!["t".to_owned()]);

        // Overwrite then delete advance version / seq_no.
        let updated = engine
            .index_doc(
                "t",
                Some("1"),
                br#"{"title":"bye","n":2}"#,
                &WriteOptions::default(),
            )
            .expect("overwrite");
        assert_eq!(updated.result, WriteResult::Updated);
        assert_eq!(updated.version, 2);
        let deleted = engine
            .delete_doc("t", "1", &WriteOptions::default())
            .expect("delete");
        assert_eq!(deleted.result, WriteResult::Deleted);
        assert!(deleted.version > updated.version);
        assert!(
            engine
                .get_doc("t", "1", true, false)
                .expect("get")
                .is_none()
        );
        let missing = engine
            .delete_doc("t", "1", &WriteOptions::default())
            .expect("delete");
        assert_eq!(missing.result, WriteResult::NotFound);

        engine.refresh_index("t").expect("refresh");
        let gone = engine.search(&targets, &match_all()).expect("search");
        assert_eq!(gone.response.total_hits.value, 0);
    }

    #[test]
    fn create_only_conflicts_and_if_seq_no_mismatch_return_409() {
        let engine = engine();
        let opts = WriteOptions {
            create_only: true,
            ..WriteOptions::default()
        };
        engine
            .index_doc("t", Some("a"), br#"{"x":1}"#, &opts)
            .expect("first create");
        let err = engine
            .index_doc("t", Some("a"), br#"{"x":2}"#, &opts)
            .expect_err("duplicate create");
        assert_eq!(err.status_code(), 409);
        let stale = WriteOptions {
            if_seq_no: Some(99),
            if_primary_term: Some(1),
            ..WriteOptions::default()
        };
        let err = engine
            .index_doc("t", Some("a"), br#"{"x":3}"#, &stale)
            .expect_err("stale seq_no");
        assert_eq!(err.status_code(), 409);
    }

    #[test]
    fn wal_failure_does_not_mutate_in_memory_document_state() {
        let persistence = Arc::new(FailingWalPersistence {
            fail: std::sync::atomic::AtomicBool::new(false),
        });
        let store = Arc::new(LocalWalMetadataStore::in_memory(
            fresh_uuid(),
            "wal-failure-test",
        ));
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("thread pools"));
        let engine = SingleNodeEngine::with_store_and_persistence(
            store,
            pools,
            2 * 1024 * 1024,
            Some(Arc::clone(&persistence) as Arc<dyn NodePersistence>),
        )
        .expect("engine");

        let first = engine
            .index_doc(
                "durable",
                Some("1"),
                br#"{"value":"original"}"#,
                &WriteOptions::default(),
            )
            .expect("initial write");
        assert_eq!(first.seq_no, 0);

        persistence
            .fail
            .store(true, std::sync::atomic::Ordering::SeqCst);

        let err = engine
            .index_doc(
                "durable",
                Some("1"),
                br#"{"value":"phantom"}"#,
                &WriteOptions::default(),
            )
            .expect_err("WAL failure must fail write");
        assert_eq!(err.status_code(), 500);

        let current = engine
            .get_doc("durable", "1", true, false)
            .expect("get")
            .expect("original doc still present");
        assert_eq!(&current.source[..], br#"{"value":"original"}"#);
        assert_eq!(current.version, 1);
        assert_eq!(current.seq_no, first.seq_no);

        let err = engine
            .delete_doc("durable", "1", &WriteOptions::default())
            .expect_err("WAL failure must fail delete");
        assert_eq!(err.status_code(), 500);
        assert!(
            engine
                .get_doc("durable", "1", true, false)
                .expect("get")
                .is_some(),
            "failed delete must not remove in-memory doc"
        );

        engine.refresh_index("durable").expect("refresh");
        let targets = engine
            .resolve_indices(Some("durable"), false, true)
            .expect("resolve");
        let result = engine.search(&targets, &match_all()).expect("search");
        assert_eq!(result.response.total_hits.value, 1);
    }

    #[test]
    fn collect_index_docs_waits_for_concurrent_refresh_instead_of_dropping_cut_docs() {
        let p = FaultyPersistence::new(true);
        let engine = faulty_engine(&p);
        engine
            .create_index(
                "src",
                br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"},"mappings":{"properties":{"n":{"type":"long"}}}}"#,
            )
            .expect("create");
        let target = engine
            .prepare_bulk_targets("src")
            .expect("target")
            .expect("exists")
            .into_iter()
            .next()
            .expect("unit 0");
        let bodies: Vec<Vec<u8>> = (0..25)
            .map(|k| format!(r#"{{"n":{k}}}"#).into_bytes())
            .collect();
        let inputs: Vec<BulkIndexInput<'_>> = bodies
            .iter()
            .enumerate()
            .map(|(k, body)| BulkIndexInput {
                source: Bytes::copy_from_slice(body),
                source_str: None,
                id: Some(Cow::Owned(format!("d{k}"))),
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
        assert!(
            SingleNodeEngine::lock(&target.shard).pending.is_empty(),
            "bulk fast path must keep sources in DWPT buffers so the test exercises cut() exclusion"
        );

        let (paused_tx, paused_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = Arc::new(Mutex::new(release_rx));
        let rel = Arc::clone(&release_rx);
        p.state().on_write = Some(Arc::new(move |_| {
            paused_tx.send(()).ok();
            rel.lock()
                .unwrap_or_else(|e| e.into_inner())
                .recv_timeout(Duration::from_secs(30))
                .expect("release refresh");
        }));

        let refresher_engine = Arc::clone(&engine);
        let refresher = std::thread::spawn(move || refresher_engine.refresh_index("src"));
        paused_rx
            .recv_timeout(Duration::from_secs(30))
            .expect("refresh paused inside write_segment after cut");

        // On t3/v110, collect_index_docs acquires only shard.state, bypasses the refresh, and
        // completes immediately with 0 docs because cut() already drained the DWPT buffers.
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let collector_engine = Arc::clone(&engine);
        let collector = std::thread::spawn(move || {
            let res = collector_engine.collect_index_docs("src");
            done_tx.send(res).ok();
        });

        let early = done_rx.recv_timeout(Duration::from_millis(500));
        p.state().on_write = None;
        release_tx.send(()).ok();
        refresher.join().expect("refresher").expect("refresh ok");
        let docs = match early {
            Ok(res) => res.expect("collect ok"),
            Err(_) => done_rx
                .recv_timeout(Duration::from_secs(30))
                .expect("collect finished")
                .expect("collect ok"),
        };
        collector.join().expect("collector");
        assert_eq!(
            docs.len(),
            25,
            "collect_index_docs must not drop documents held in an in-flight refresh cut"
        );
    }
}
