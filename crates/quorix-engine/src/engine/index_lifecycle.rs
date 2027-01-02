use super::*;

impl SingleNodeEngine {
    /// Metadata of an index, or of the one index an alias points to, from the cluster state.
    /// Works on every node, whether it holds a copy or not.
    pub fn index_metadata_from_state(&self, name: &str) -> QuorixResult<Arc<IndexMetadata>> {
        let state = self.store.current_state();
        if let Some(meta) = state.index_by_name(name) {
            return Ok(Arc::clone(meta));
        }
        if let Some(bindings) = state.alias(name) {
            if bindings.len() == 1
                && let Some(meta) = bindings
                    .keys()
                    .next()
                    .and_then(|index| state.index_by_name(index))
            {
                return Ok(Arc::clone(meta));
            }
            if bindings.len() > 1 {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "alias [{name}] has more than one index associated with it [{}], can't execute a single index op",
                        bindings.keys().cloned().collect::<Vec<_>>().join(", ")
                    ),
                });
            }
        }
        Err(QuorixError::IndexNotFound {
            index: name.to_owned(),
            index_uuid: Some("_na_".to_owned()),
        })
    }

    /// `opts` with the routing of the alias `index` names, when the alias has one.
    pub(super) fn with_alias_routing<'a>(
        &self,
        index: &str,
        opts: &'a WriteOptions,
    ) -> QuorixResult<std::borrow::Cow<'a, WriteOptions>> {
        let state = self.store.current_state();
        if state.index_by_name(index).is_some() || state.alias(index).is_none() {
            return Ok(std::borrow::Cow::Borrowed(opts));
        }
        let routing =
            crate::routing_ops::alias_index_routing(&state, index, opts.routing.as_deref())?;
        if routing == opts.routing {
            return Ok(std::borrow::Cow::Borrowed(opts));
        }
        let mut with_routing = opts.clone();
        with_routing.routing = routing;
        Ok(std::borrow::Cow::Owned(with_routing))
    }

    /// The routing that a read through `index` uses: the one of the request, or the one the
    /// alias `index` adds.
    pub fn read_routing(&self, index: &str, routing: Option<&str>) -> QuorixResult<Option<String>> {
        let state = self.store.current_state();
        if state.index_by_name(index).is_some() || state.alias(index).is_none() {
            return Ok(routing.map(str::to_owned));
        }
        crate::routing_ops::alias_index_routing(&state, index, routing)
    }

    /// Refuses a read, delete or update of `id` that names no routing where the mapping of the
    /// index requires one.
    pub fn check_routing_given(
        &self,
        index: &str,
        id: &str,
        routing: Option<&str>,
    ) -> QuorixResult<()> {
        let Ok(shard) = self.shard(index) else {
            return Ok(());
        };
        let meta = Self::lock(&shard).metadata.clone();
        crate::routing_ops::check_read(&meta, id, routing)
    }

    pub(super) fn resolve_write_alias_target(&self, name: &str) -> QuorixResult<Option<String>> {
        let state = self.store.current_state();
        if state.alias(name).is_none() {
            return Ok(None);
        }
        match state.write_index_for_alias(name) {
            Some(target) => Ok(Some(target.to_owned())),
            None => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "no write index is defined for alias [{name}]. The write index may be explicitly disabled using is_write_index=false or the alias points to multiple indices without one being designated as a write index"
                ),
            }),
        }
    }

    /// Returns `true` when `name` exists.
    #[must_use]
    pub fn exists_index(&self, name: &str) -> bool {
        self.store.current_state().index_by_name(name).is_some()
    }

    pub fn list_index_names(&self) -> Vec<String> {
        self.indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .keys()
            .cloned()
            .collect()
    }

    pub(crate) fn build_index_analyzer_registry(
        &self,
        extra: &BTreeMap<String, String>,
    ) -> QuorixResult<Arc<AnalyzerRegistry>> {
        let base = if quorix_analysis::parse_analysis_version(extra)
            >= quorix_analysis::CURRENT_ANALYSIS_VERSION
        {
            Arc::clone(&self.analyzers)
        } else {
            Arc::clone(&self.legacy_analyzers)
        };
        let Some(raw) = extra.get("__quorix_analysis") else {
            return Ok(base);
        };
        let mut registry = (*base).clone();
        let value: serde_json::Value =
            serde_json::from_str(raw).map_err(|err| QuorixError::MapperParsing {
                reason: format!("failed to parse index analysis settings: {err}"),
                index: None,
                caused_by: None,
            })?;
        registry
            .apply_index_settings_json(&value)
            .map_err(|err| match err {
                QuorixError::IllegalArgument { reason } | QuorixError::Parsing { reason, .. } => {
                    QuorixError::IllegalArgument { reason }
                }
                other @ QuorixError::Typed { .. } => other,
                other => QuorixError::IllegalArgument {
                    reason: other.to_string(),
                },
            })?;
        Ok(Arc::new(registry))
    }

    pub fn analyzers_for_index(&self, name: &str) -> Arc<AnalyzerRegistry> {
        if let Some(registry) = self
            .index_analyzers
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(name)
        {
            return Arc::clone(registry);
        }
        Arc::clone(&self.analyzers)
    }

    pub fn analyzers_for_targets(&self, targets: &[String]) -> Arc<AnalyzerRegistry> {
        let guard = self
            .index_analyzers
            .read()
            .unwrap_or_else(|p| p.into_inner());
        for name in targets {
            if let Some(registry) = guard.get(name) {
                return Arc::clone(registry);
            }
        }
        Arc::clone(&self.analyzers)
    }

    pub(crate) fn validate_mapping_analyzers(
        &self,
        index_name: &str,
        mapping: &IndexMapping,
        registry: &AnalyzerRegistry,
    ) -> QuorixResult<()> {
        fn walk(
            index_name: &str,
            fields: &BTreeMap<String, FieldMapping>,
            registry: &AnalyzerRegistry,
        ) -> QuorixResult<()> {
            for field in fields.values() {
                if let Some(analyzer) = field.analyzer.as_deref()
                    && matches!(
                        field.field_type,
                        FieldType::Text
                            | FieldType::MatchOnlyText
                            | FieldType::SearchAsYouType
                            | FieldType::TokenCount
                    )
                    && !registry.contains_analyzer(analyzer)
                {
                    return Err(QuorixError::MapperParsing {
                        reason: format!(
                            "Failed to parse mapping [_doc]: analyzer [{analyzer}] has not been configured in mappings"
                        ),
                        index: Some(index_name.to_owned()),
                        caused_by: Some(Box::new(quorix_common::CausedBy::new(
                            "illegal_argument_exception",
                            format!("analyzer [{analyzer}] has not been configured in mappings"),
                        ))),
                    });
                }
                if let Some(analyzer) = quorix_index::field_search_analyzer(field)
                    && !registry.contains_analyzer(analyzer)
                {
                    return Err(QuorixError::MapperParsing {
                        reason: format!(
                            "Failed to parse mapping [_doc]: analyzer [{analyzer}] has not been configured in mappings"
                        ),
                        index: Some(index_name.to_owned()),
                        caused_by: Some(Box::new(quorix_common::CausedBy::new(
                            "illegal_argument_exception",
                            format!("analyzer [{analyzer}] has not been configured in mappings"),
                        ))),
                    });
                }
                if !field.sub_fields.is_empty() {
                    walk(index_name, &field.sub_fields, registry)?;
                }
            }
            Ok(())
        }
        walk(index_name, &mapping.fields, registry)
    }

    pub(super) fn validate_mapping_normalizers(
        index_name: &str,
        fields: impl IntoIterator<Item = impl std::borrow::Borrow<FieldMapping>>,
        extra: &BTreeMap<String, String>,
    ) -> QuorixResult<()> {
        fn walk(
            index_name: &str,
            field: &FieldMapping,
            extra: &BTreeMap<String, String>,
        ) -> QuorixResult<()> {
            if let Some(normalizer) = quorix_index::field_normalizer(field) {
                let known = normalizer == "lowercase"
                    || extra.contains_key(&format!("__quorix_normalizer.{normalizer}"))
                    || extra.keys().any(|k| {
                        k.starts_with(&format!("index.analysis.normalizer.{normalizer}."))
                    });
                if !known {
                    let leaf = field.name.rsplit('.').next().unwrap_or(&field.name);
                    return Err(QuorixError::MapperParsing {
                        reason: format!(
                            "Failed to parse mapping [_doc]: normalizer [{normalizer}] not found for field [{leaf}]"
                        ),
                        index: Some(index_name.to_owned()),
                        caused_by: None,
                    });
                }
            }
            for sub in field.sub_fields.values() {
                walk(index_name, sub, extra)?;
            }
            Ok(())
        }
        for field in fields {
            walk(index_name, field.borrow(), extra)?;
        }
        Ok(())
    }

    /// Creates an index from an optional `PUT /{index}` body (`mappings` / `settings`).
    ///
    /// Automatically resolves matching composable `_index_template` (with `composed_of`
    /// components) or fallback legacy `_template` entries and merges them beneath explicit
    /// request settings, mappings, and aliases.
    pub fn create_index(&self, name: &str, body: &[u8]) -> QuorixResult<Arc<IndexMetadata>> {
        validate_index_name(name)?;
        // Only what the request itself brings: a template of an earlier version still works.
        if let Ok(own) = self.read_index_settings(body) {
            check_analysis(&own)?;
        }
        self.create_index_routed(name, body, None)
    }

    /// Creates an index; `routing_num_shards` takes over the routing slots of a resize source.
    pub(crate) fn create_index_routed(
        &self,
        name: &str,
        body: &[u8],
        routing_num_shards: Option<u32>,
    ) -> QuorixResult<Arc<IndexMetadata>> {
        self.create_index_routed_mode(name, body, routing_num_shards, true, None, None)
    }

    pub(crate) fn create_index_routed_lenient_with_owner(
        &self,
        name: &str,
        body: &[u8],
        routing_num_shards: Option<u32>,
        target_uuid: Option<IndexUuid>,
        owner: Option<ResizeOwnerSpec>,
    ) -> QuorixResult<Arc<IndexMetadata>> {
        self.create_index_routed_mode(name, body, routing_num_shards, false, target_uuid, owner)
    }

    pub(super) fn create_index_routed_mode(
        &self,
        name: &str,
        body: &[u8],
        routing_num_shards: Option<u32>,
        strict: bool,
        target_uuid: Option<IndexUuid>,
        owner: Option<ResizeOwnerSpec>,
    ) -> QuorixResult<Arc<IndexMetadata>> {
        validate_index_name(name)?;
        let resolved = if strict {
            resolve_template(&self.store.current_state(), name)
        } else {
            None
        };
        let has_request_body = !body.iter().all(u8::is_ascii_whitespace);
        let now_ms = self.clock.now_unix_ms();
        let request_fields = if strict && resolved.is_some() && has_request_body {
            // Validate only what the request brings; stored templates from 1.0.2 must still
            // create indices after an upgrade.
            let req_mapping = parse_create_index_mapping(name, body)?;
            parse_create_settings_at(body, self.default_replicas(), now_ms)?;
            Some(req_mapping.fields)
        } else {
            None
        };
        let merged_body = match &resolved {
            Some(tpl) => merge_create_index_body(tpl, body)?,
            None => body.to_vec(),
        };
        let transformed_body = if strict {
            let cs = self.cluster_settings();
            let state = self.store.current_state();
            self.hooks.semantic().transform_mapping(
                self,
                name,
                &merged_body,
                &cs,
                Some(&state),
                true,
            )?
        } else {
            None
        };
        let mapping_body = transformed_body.as_deref().unwrap_or(&merged_body);
        let (mut mapping, mut settings) = if strict && resolved.is_none() {
            (
                parse_create_index_mapping(name, mapping_body)?,
                parse_create_settings_at(&merged_body, self.default_replicas(), now_ms)?,
            )
        } else if strict {
            (
                parse_create_index_mapping_from_template(name, mapping_body)?,
                parse_create_settings_lenient_at(&merged_body, self.default_replicas(), now_ms)?,
            )
        } else {
            (
                parse_create_index_mapping_lenient(name, &merged_body)?,
                parse_create_settings_lenient_at(&merged_body, self.default_replicas(), now_ms)?,
            )
        };
        crate::routing_ops::check_partitioned_mapping(name, &merged_body, &settings, &mapping)?;
        if let Some(routing) = routing_num_shards {
            settings.routing_num_shards = routing;
            settings.routing_factor = routing / settings.number_of_shards.max(1);
        }
        quorix_index::resolve_field_similarities(
            name,
            mapping.fields.values_mut(),
            &settings.extra,
        )?;
        if let Some(replicas) = crate::allocation::auto_expand_replicas(
            &settings.extra,
            self.node_passes_filters(&settings.extra),
        ) {
            settings.number_of_replicas = replicas;
        }
        self.hooks
            .ingest_write()
            .extract_pipeline_settings(&merged_body, &mut settings.extra);
        self.hooks
            .search_pipeline()
            .extract_settings(&merged_body, &mut settings.extra);
        self.hooks
            .knn_settings()
            .extract_index_settings(&merged_body, &mut settings.extra)?;
        extract_translog_settings(&merged_body, &mut settings.extra)?;
        crate::plugin_index_settings::extract_plugin_index_settings(
            &merged_body,
            &mut settings.extra,
        );
        if strict {
            settings.extra.insert(
                quorix_analysis::ANALYSIS_VERSION_KEY.to_owned(),
                quorix_analysis::CURRENT_ANALYSIS_VERSION.to_string(),
            );
        } else {
            Self::restore_private_analysis_version(&merged_body, &mut settings.extra);
        }
        let registry = self.build_index_analyzer_registry(&settings.extra)?;
        self.validate_mapping_analyzers(name, &mapping, &registry)?;
        if !strict {
            settings.extra.insert(
                crate::indices_ops::RESIZE_IN_PROGRESS_KEY.to_owned(),
                "true".to_owned(),
            );
        }
        if strict {
            if let Some(req_fields) = request_fields.as_ref() {
                Self::validate_mapping_normalizers(name, req_fields.values(), &settings.extra)?;
            } else if resolved.is_none() {
                Self::validate_mapping_normalizers(name, mapping.fields.values(), &settings.extra)?;
            }
        }
        let metadata = self.create_index_with(name, mapping, settings, target_uuid, owner)?;
        let mut combined_aliases: BTreeMap<String, AliasDefinition> =
            resolved.map(|tpl| tpl.aliases).unwrap_or_default();
        if let Some(inline_aliases) = parse_inline_aliases(&merged_body)? {
            for (alias, def) in inline_aliases {
                combined_aliases.insert(alias, def);
            }
        }
        if !combined_aliases.is_empty() {
            let actions: Vec<AliasAction> = combined_aliases
                .into_iter()
                .map(|(alias, definition)| AliasAction::Add {
                    index: name.to_owned(),
                    alias,
                    definition,
                })
                .collect();
            self.update_aliases(actions)?;
        }
        Ok(metadata)
    }

    pub(super) fn create_index_with(
        &self,
        name: &str,
        mapping: IndexMapping,
        settings: IndexSettings,
        target_uuid: Option<IndexUuid>,
        owner: Option<ResizeOwnerSpec>,
    ) -> QuorixResult<Arc<IndexMetadata>> {
        crate::index_settings::validate_new_index(name, &mapping, &settings)?;
        if let Some(existing) = self.store.current_state().index_by_name(name) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index_or_alias".to_owned(),
                resource_id: name.to_owned(),
                index_uuid: Some(existing.uuid.to_hyphenated_string()),
                reason: format!(
                    "index [{name}/{}] already exists",
                    existing.uuid.to_hyphenated_string()
                ),
            });
        }
        self.check_shard_limit(
            &[name],
            u64::from(settings.number_of_shards) * (1 + u64::from(settings.number_of_replicas)),
        )?;
        // In a cluster the metadata store enforces the block, from the placement version on
        // that all nodes agree on; a node on its own has no such version.
        if !self.cluster().is_clustered()
            && quorix_common::cluster_create_index_block(&self.store.current_state()).0
        {
            return Err(QuorixError::ClusterBlock {
                reason: "blocked by: [FORBIDDEN/10/cluster create-index blocked (api)];".to_owned(),
                index: None,
            });
        }
        let uuid = target_uuid.unwrap_or_else(fresh_uuid);
        let split = self.should_split_here(settings.number_of_shards);
        let delta = if let Some(spec) = owner {
            ClusterStateDelta::CreateResizeTarget {
                uuid,
                name: name.to_owned(),
                settings,
                mapping,
                split,
                owner: spec.into_owner(uuid),
            }
        } else if split {
            ClusterStateDelta::CreateSplitIndex {
                uuid,
                name: name.to_owned(),
                settings,
                mapping,
                primary_terms: Vec::new(),
            }
        } else {
            ClusterStateDelta::CreateIndex {
                uuid,
                name: name.to_owned(),
                settings,
                mapping,
                shards: Vec::new(),
                primary_terms: Vec::new(),
            }
        };
        self.store
            .apply_delta_sync(delta)
            .map_err(normalize_mapping_limit_error)?;
        self.apply_cluster_state()?;
        let _ = self.placement();
        self.store
            .current_state()
            .index_by_uuid(&uuid)
            .cloned()
            .ok_or_else(|| internal("created index missing from cluster state"))
    }

    pub(crate) fn build_shard(
        &self,
        name: &str,
        uuid: IndexUuid,
        metadata: Arc<IndexMetadata>,
    ) -> QuorixResult<IndexShard> {
        self.build_shard_unit(name, ShardKey::whole(uuid), metadata, &[])
    }

    /// Returns `true` when every known node in the cluster advertises `compat_110=true`
    /// (always `true` when no nodes are registered yet, e.g. single-node mode).
    pub(crate) fn cluster_supports_110_features(&self) -> bool {
        self.metadata_store()
            .current_state()
            .nodes
            .values()
            .all(|n| quorix_common::node_supports_110_features(n))
    }

    /// Builds one physical shard unit whose field registry keeps the field ids that `stored` names.
    pub(crate) fn build_shard_unit(
        &self,
        name: &str,
        key: ShardKey,
        metadata: Arc<IndexMetadata>,
        stored: &[(u32, String)],
    ) -> QuorixResult<IndexShard> {
        let uuid = key.uuid;
        let persistence_epoch = match &self.persistence {
            Some(p) => {
                let Some(epoch) = p.shard_handle_epoch(key).filter(|&e| e > 0) else {
                    return Err(QuorixError::IllegalState {
                        reason: format!(
                            "cannot build shard [{name}][{}] without an open persistence handle epoch",
                            key.shard
                        ),
                    });
                };
                epoch
            }
            None => 0,
        };
        let file_store = match &self.persistence {
            Some(p) => p.segment_file_store(name, key, persistence_epoch)?,
            None => None,
        };
        let sink = Arc::new(match file_store {
            Some(store) => SearchSegmentSink::with_file_store(store),
            None => SearchSegmentSink::with_capture(self.persistence.is_some()),
        });
        sink.sync_mapping(&metadata.mapping);
        let merges_stopped = Arc::new(AtomicBool::new(false));
        let knn_cache = Arc::clone(&self.knn_cache);
        sink.set_hnsw_build_controls(
            Arc::clone(&self.hnsw_thread_budget),
            Arc::new(move || knn_cache.config().index_thread_qty as usize),
            Arc::clone(&merges_stopped),
        );
        sink.set_index_sort(
            crate::index_settings::index_sort_plan(&metadata.settings.extra, None)
                .ok()
                .flatten(),
        );
        let metadata_store = Arc::clone(self.metadata_store());
        sink.set_id_doc_table_gate(Arc::new(move || {
            metadata_store
                .current_state()
                .nodes
                .values()
                .all(|n| quorix_common::node_supports_110_features(n))
        }));
        // Block-join (`has_child` / `has_parent`) requires parent and child docs to be
        // co-located in the same segment; keep a single active DWPT for join indices while
        // enabling full multi-DWPT parallelism for all other indices.
        let has_join_or_nested = mapping_has_join_or_nested_fields(&metadata.mapping);
        // One active DWPT per core (capped at 8) so concurrent bulk writers do not queue on
        // checkout; flush selection ignores tiny DWPTs, so the 256 MiB buffer still yields
        // segments of tens of MiB that tiered compaction folds together.
        // Indices with `join` or `nested` fields use 1 DWPT so parent+children stay contiguous.
        let max_dwpts = if has_join_or_nested {
            1
        } else {
            std::thread::available_parallelism()
                .map(|n| n.get().clamp(2, 8))
                .unwrap_or(4)
        };
        let config = DwptPoolConfig::new(name, ShardId::new(key.shard), self.indexing_buffer_bytes)
            .with_index_uuid(uuid.to_hyphenated_string())
            .with_max_active_dwpts(max_dwpts)
            .with_version_map_shards(16)
            .with_shared_doc_locks(Arc::clone(&self.doc_locks))
            .with_node_budget(Arc::clone(&self.write_budget));
        let sink_dyn: Arc<dyn DwptFlushSink> = Arc::clone(&sink) as Arc<dyn DwptFlushSink>;
        #[cfg(not(miri))]
        let mut pool_inner = DwptPool::new(config, sink_dyn)?;
        // Miri forbids wall-clock / OS-RNG access under isolation: inject deterministic sources.
        #[cfg(miri)]
        let mut pool_inner = DwptPool::with_clock_and_rng(
            config,
            sink_dyn,
            Arc::new(quorix_common::SimClock::new(1_700_000_000_000)),
            Box::new(quorix_common::SimRng::from_seed(7)),
            Box::new(quorix_common::SimRng::from_seed(11)),
        )?;
        let index_analyzers = self.build_index_analyzer_registry(&metadata.settings.extra)?;
        let registry = FieldIdRegistry::seeded(stored, &metadata.mapping);
        {
            fn collect<'a>(
                prefix: &str,
                fields: &'a BTreeMap<String, FieldMapping>,
                out: &mut Vec<(String, &'a FieldMapping)>,
            ) {
                for (name, field) in fields {
                    let path = if prefix.is_empty() {
                        name.clone()
                    } else {
                        format!("{prefix}.{name}")
                    };
                    out.push((path.clone(), field));
                    if !field.sub_fields.is_empty() {
                        collect(&path, &field.sub_fields, out);
                    }
                }
            }
            let mut all_fields = Vec::new();
            collect("", &metadata.mapping.fields, &mut all_fields);
            for (path, field) in all_fields {
                if let Some(field_id) = registry.get(&path) {
                    if !field.doc_values
                        && !matches!(
                            field.field_type,
                            FieldType::GeoShape | FieldType::XyShape | FieldType::XyPoint
                        )
                    {
                        pool_inner.set_field_doc_values(field_id, false);
                    }
                    if !field.indexed {
                        pool_inner.set_field_indexed(field_id, false);
                    }
                    if field.field_type == FieldType::Ip {
                        pool_inner.set_field_skip_term_dict(field_id, true);
                    }
                    let options = text_field_options_with_subfields(
                        &path,
                        field,
                        &registry,
                        quorix_analysis::parse_analysis_version(&metadata.settings.extra),
                    );
                    if options != quorix_index::TextFieldOptions::default() {
                        pool_inner.set_field_text_options(field_id, &options);
                    }
                    if matches!(
                        field.field_type,
                        FieldType::Text
                            | FieldType::MatchOnlyText
                            | FieldType::SearchAsYouType
                            | FieldType::TokenCount
                    ) && let Some(analyzer_name) = field.analyzer.as_deref()
                        && let Ok(analyzer) = index_analyzers.resolve(analyzer_name)
                    {
                        pool_inner.register_field_analyzer(field_id, analyzer_name, analyzer);
                    }
                }
                if field.field_type == FieldType::Completion
                    && let Some(comp_fid) =
                        registry.get(&format!("{path}{}", quorix_index::INDEX_COMPLETION_SUFFIX))
                {
                    pool_inner.set_field_doc_values(comp_fid, false);
                }
            }
        }
        let pool = Arc::new(pool_inner);
        pool.register_with_node_budget();
        let readers = Arc::new(PublishedReaders::new(Arc::clone(&self.flushed_budget)));
        pool.live_version_map()
            .set_published_lookup(Arc::clone(&readers) as Arc<dyn PublishedIdLookup>);
        {
            let readers_for_flush = Arc::clone(&readers);
            let vmap_for_flush = pool.live_version_map();
            let pools_for_flush = Arc::clone(&self.pools);
            sink.set_on_segment_attached(Arc::new(
                move |ulid, qseg, for_each_batch, single_batch_hashes| {
                    let Ok(reader) = QsegSegmentReader::from_qseg_with_breakers(
                        qseg,
                        None,
                        None,
                        readers_for_flush.breakers().as_ref(),
                    ) else {
                        return;
                    };
                    if readers_for_flush
                        .add_flushed_with_hashes(Arc::new(reader), single_batch_hashes)
                    {
                        let mut dropped = 0usize;
                        let mut saw_batch = false;
                        for_each_batch(&mut |batch_docs, batch_hashes| {
                            saw_batch = true;
                            dropped =
                                dropped.saturating_add(vmap_for_flush.retire_segment_doc_refs(
                                    ulid,
                                    batch_docs,
                                    batch_hashes,
                                ));
                        });
                        if !saw_batch {
                            dropped = vmap_for_flush.retire_published(|u| u == ulid);
                        }
                        maybe_request_retire_trim(dropped, &pools_for_flush);
                    }
                },
            ));
        }
        let translog_async = metadata
            .settings
            .extra
            .get("index.translog.durability")
            .is_some_and(|value| value.eq_ignore_ascii_case("async"));
        let search_idle_after_ms = effective_search_idle_after_ms(&metadata.settings);
        let gc_deletes_ms = effective_gc_deletes_ms(&metadata.settings);
        let unscoped_mapping = quorix_index::arc_swap::ArcSwap::from_pointee(
            quorix_index::mapping_with_normalizer_filters(
                &metadata.mapping,
                &metadata.settings.extra,
            ),
        );
        readers.set_scaled_fields(scaled_field_factors(&metadata.mapping));
        readers.set_field_aliases(alias_field_targets(&metadata.mapping));
        readers.set_date_formats(date_field_formats(&metadata.mapping));
        readers.set_keyword_normalizers(keyword_normalizer_filters(
            &metadata.mapping,
            &metadata.settings.extra,
        ));
        readers.set_constant_keywords(constant_keyword_values(&metadata.mapping));
        readers.set_random_score_salt(random_score_salt(name, key.shard));
        readers.set_term_dict_caches(Arc::clone(&self.term_dict_caches));
        readers.set_filter_cache_slot(Arc::new(self.segment_filter_cache.clone()));
        readers.set_request_cache(Arc::downgrade(&self.request_cache));
        readers.set_breakers(self.breaker_registry());
        if !Arc::ptr_eq(&index_analyzers, &self.analyzers) {
            self.index_analyzers
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .insert(name.to_owned(), index_analyzers);
        }
        Ok(IndexShard {
            name: name.to_owned(),
            uuid,
            key,
            created_at_ms: self.clock.now_unix_ms(),
            unscoped_mapping,
            metadata_snapshot: quorix_index::arc_swap::ArcSwap::from(Arc::clone(&metadata)),
            pool,
            registry: RwLock::new(registry),
            refresh_lock: Mutex::new(()),
            #[cfg(test)]
            refresh_waiters: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            state_waiters: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            replay_pause: Mutex::new(None),
            state: Mutex::new(ShardState {
                metadata,
                scratch: MappingScratch::new(),
                arena: DocArenaPool::new(),
                sink,
                segments: Vec::new(),
                registered_flushes: HashSet::new(),
                pending: HashMap::new(),
                last_refresh_at: Instant::now(),
                durable_seq_floor: -1,
                commit_pending: false,
                last_committed_seq_no: None,
                deferred_retire: Vec::new(),
                last_live_docs_commit: Instant::now(),
                refused_unregistered_merges: HashSet::new(),
                refused_budget_gen: self.flushed_budget.release_gen(),
                #[cfg(test)]
                discarded_unregistered_merges: 0,
            }),
            readers,
            has_unrefreshed_writes: std::sync::atomic::AtomicBool::new(false),
            last_search_ms: AtomicU64::new(monotonic_ms()),
            search_idle_after_ms: AtomicU64::new(search_idle_after_ms),
            gc_deletes_ms: AtomicU64::new(gc_deletes_ms),
            idle_refresh_pending: AtomicBool::new(false),
            idle_writes_seen: AtomicU64::new(0),
            idle_quiet_since_ms: AtomicU64::new(0),
            deletes_at_last_refresh: AtomicU64::new(0),
            compaction_in_progress: AtomicBool::new(false),
            compaction_failures: std::sync::atomic::AtomicU32::new(0),
            compaction_retry_after_ms: AtomicU64::new(0),
            running_merge_cancel: Mutex::new(None),
            force_merges_waiting: AtomicUsize::new(0),
            merges_stopped,
            detached: AtomicBool::new(false),
            translog_async: AtomicBool::new(translog_async),
            wal_failed: AtomicBool::new(false),
            wal_failure: Mutex::new(String::new()),
            instance_id: {
                static NEXT_SHARD_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);
                NEXT_SHARD_INSTANCE_ID.fetch_add(1, Ordering::Relaxed)
            },
            persistence_epoch: AtomicU64::new(persistence_epoch),
            wal_gate: std::sync::RwLock::new(()),
            repl: ShardReplication::new(),
            index_total: AtomicU64::new(0),
            delete_total: AtomicU64::new(0),
            search_total: AtomicU64::new(0),
            refresh_total: AtomicU64::new(0),
            flush_total: AtomicU64::new(0),
            stats: crate::stats_counters::ShardCounters::default(),
        })
    }

    /// Deletes an index and all of its segments.
    pub fn delete_index(&self, name: &str) -> QuorixResult<()> {
        let state = self.store.current_state();
        let Some(meta) = state.index_by_name(name) else {
            return Err(QuorixError::IndexNotFound {
                index: name.to_owned(),
                index_uuid: Some("_na_".to_owned()),
            });
        };
        crate::indices_ops::check_delete_index_allowed(meta)?;
        self.delete_index_by_uuid(meta.uuid)
    }

    /// Deletes the index identified by `index_uuid`, checked at apply time so a recreated index
    /// under the same name is never deleted.
    pub fn delete_index_by_uuid(&self, index_uuid: IndexUuid) -> QuorixResult<()> {
        self.store
            .apply_delta_sync(ClusterStateDelta::DeleteIndex { index_uuid })?;
        self.apply_cluster_state()
    }

    /// Removes an unfinished resize target only if its owner record still matches
    /// `(owner_node_id, owner_process_id)` and its unfinished marker and blocks remain present.
    pub fn remove_resize_target(
        &self,
        target_uuid: IndexUuid,
        owner_node_id: quorix_common::NodeId,
        owner_process_id: String,
        require_owner_absent: bool,
    ) -> QuorixResult<()> {
        self.store
            .apply_delta_sync(ClusterStateDelta::RemoveResizeTarget {
                target_uuid,
                owner_node_id,
                owner_process_id,
                require_owner_absent,
            })?;
        self.apply_cluster_state()
    }

    /// Restores an index from recovered metadata and on-disk `.qseg` files using an mmap-backed
    /// opener closure so recovered segments are NOT copied onto the Rust heap.
    ///
    /// `live_docs` holds the live docs that the last commit persisted, by segment. Each one
    /// must belong to a recovered segment of the same document count: a mismatch fails the
    /// restore instead of silently showing deleted documents.
    pub fn restore_index_from_storage<F>(
        &self,
        name: &str,
        uuid: IndexUuid,
        segments: Vec<(SegmentUlid, std::path::PathBuf, u64, u128)>,
        live_docs: BTreeMap<SegmentUlid, LiveDocs>,
        open_qseg: F,
    ) -> QuorixResult<()>
    where
        F: Fn(&std::path::Path) -> QuorixResult<Arc<quorix_index::qseg::QsegReader>>,
    {
        self.restore_unit_from_storage(name, ShardKey::whole(uuid), segments, live_docs, open_qseg)
    }

    /// Restores one physical shard unit from recovered metadata and on-disk `.qseg` files.
    pub fn restore_unit_from_storage<F>(
        &self,
        name: &str,
        key: ShardKey,
        segments: Vec<(SegmentUlid, std::path::PathBuf, u64, u128)>,
        live_docs: BTreeMap<SegmentUlid, LiveDocs>,
        open_qseg: F,
    ) -> QuorixResult<()>
    where
        F: Fn(&std::path::Path) -> QuorixResult<Arc<quorix_index::qseg::QsegReader>>,
    {
        let shard =
            self.build_restored_unit_from_storage(name, key, segments, live_docs, open_qseg)?;
        let mut indices = self.indices.write().unwrap_or_else(|p| p.into_inner());
        let units = indices.entry(name.to_owned()).or_default();
        units.retain(|existing| existing.key.shard != key.shard);
        units.push(shard);
        units.sort_by_key(|s| s.key.shard);
        Ok(())
    }

    /// Builds and opens a restored shard unit completely outside `self.indices` so callers can
    /// replay its WAL and refresh it before swapping it into place atomically.
    pub(crate) fn build_restored_unit_from_storage<F>(
        &self,
        name: &str,
        key: ShardKey,
        segments: Vec<(SegmentUlid, std::path::PathBuf, u64, u128)>,
        mut live_docs: BTreeMap<SegmentUlid, LiveDocs>,
        open_qseg: F,
    ) -> QuorixResult<Arc<IndexShard>>
    where
        F: Fn(&std::path::Path) -> QuorixResult<Arc<quorix_index::qseg::QsegReader>>,
    {
        let uuid = key.uuid;
        let metadata = self
            .store
            .current_state()
            .index_by_uuid(&uuid)
            .cloned()
            .ok_or_else(|| {
                internal(format!(
                    "recovered index [{name}] missing from cluster state"
                ))
            })?;
        let mut opened = Vec::with_capacity(segments.len());
        let mut stored: Vec<(u32, String)> = Vec::new();
        for (ulid, path, qseg_bytes_len, file_xxh3_128) in segments {
            let qseg = open_qseg(&path)?;
            if let Some(infos) = qseg.read_field_infos()? {
                stored.extend(infos.fields.into_iter().map(|f| (f.field_id, f.name)));
            }
            opened.push((ulid, qseg, qseg_bytes_len, file_xxh3_128));
        }
        let shard = Arc::new(self.build_shard_unit(name, key, metadata, &stored)?);
        {
            let mut state = Self::lock(&shard);
            let mut readers_snapshot = Vec::with_capacity(opened.len());
            for (ulid, qseg, qseg_bytes_len, file_xxh3_128) in opened {
                let doc_count = qseg.doc_count();
                state.sink.register_recovered(ulid, Arc::clone(&qseg));
                state.registered_flushes.insert(ulid);
                let live = live_docs.remove(&ulid).map(Arc::new);
                let persisted_del_gen = live.as_ref().map_or(0, |live| live.del_gen());
                // Validates the live docs against the segment (document count).
                let reader = Arc::new(QsegSegmentReader::from_qseg_with_breakers(
                    qseg,
                    live,
                    None,
                    Some(&self.breaker_registry()),
                )?);
                readers_snapshot.push(Arc::clone(&reader));
                state.segments.push(SegmentEntry {
                    ulid,
                    reader,
                    doc_count,
                    qseg_bytes_len,
                    file_xxh3_128,
                    del_floor: i64::MAX,
                    del_max_seq: i64::MIN,
                    persisted_del_gen,
                    persisted_live_docs: None,
                });
            }
            if let Some(orphan) = live_docs.keys().next() {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "live docs of segment [{orphan}] of index [{name}] do not belong to a recovered segment"
                    ),
                    caused_by: None,
                });
            }
            shard.readers.publish(readers_snapshot);
        }
        Ok(shard)
    }

    /// Restores an index from recovered metadata and `.qseg` bundles on disk.
    pub fn restore_index_from_disk(
        &self,
        name: &str,
        uuid: IndexUuid,
        segments: Vec<(SegmentUlid, Vec<u8>, u128)>,
    ) -> QuorixResult<()> {
        let metadata = self
            .store
            .current_state()
            .index_by_uuid(&uuid)
            .cloned()
            .ok_or_else(|| {
                internal(format!(
                    "recovered index [{name}] missing from cluster state"
                ))
            })?;
        let shard = Arc::new(self.build_shard(name, uuid, metadata)?);
        {
            let mut state = Self::lock(&shard);
            let mut readers_snapshot = Vec::with_capacity(segments.len());
            for (ulid, bytes, file_xxh3_128) in segments {
                let qseg_bytes_len = bytes.len() as u64;
                let qseg = Arc::new(quorix_index::qseg::QsegReader::open_bytes(
                    Arc::<[u8]>::from(bytes),
                )?);
                let doc_count = qseg.doc_count();
                state.sink.register_recovered(ulid, Arc::clone(&qseg));
                state.registered_flushes.insert(ulid);
                let reader = Arc::new(QsegSegmentReader::from_qseg_with_breakers(
                    qseg,
                    None,
                    None,
                    Some(&self.breaker_registry()),
                )?);
                readers_snapshot.push(Arc::clone(&reader));
                state.segments.push(SegmentEntry {
                    ulid,
                    reader,
                    doc_count,
                    qseg_bytes_len,
                    file_xxh3_128,
                    del_floor: i64::MAX,
                    del_max_seq: i64::MIN,
                    persisted_del_gen: 0,
                    persisted_live_docs: None,
                });
            }
            shard.readers.publish(readers_snapshot);
        }
        let mut indices = self.indices.write().unwrap_or_else(|p| p.into_inner());
        indices.insert(name.to_owned(), vec![shard]);
        Ok(())
    }

    /// Returns every live segment entry for `id` across `state.segments` as
    /// `(segment_ulid, doc_id, version, seq_no)`. Uses the cached Bloom filter per segment so
    /// segments that do not hold `id` skip table parsing.
    pub(super) fn live_recovered_segment_entries(
        state: &ShardState,
        id: &str,
    ) -> Vec<(SegmentUlid, u32, u64, i64)> {
        let privilege = quorix_common::InternalSystemPrivilege::acquire_audited_internal(
            "quorix-http WAL replay version resolution",
        );
        let hash = quorix_index::id_index::hash_doc_id(id);
        let mut found = Vec::new();
        for segment in &state.segments {
            if let Some(entry) = segment.reader.lookup_live_id(&privilege, id, hash) {
                found.push((
                    segment.ulid,
                    entry.doc_id,
                    entry.version,
                    entry.seq_no.as_i64(),
                ));
            }
        }
        found
    }

    /// Applies batched tombstones discovered during WAL replay to the recovered segment live docs.
    pub(super) fn apply_recovered_segment_deletes(
        shard: &IndexShard,
        // Held so that no merge publishes between the queuing of a delete and here.
        _refresh_guard: &RefreshGuard<'_>,
        state: &mut ShardState,
        pending_dels: BTreeMap<SegmentUlid, (Vec<u32>, i64, i64)>,
    ) -> QuorixResult<()> {
        if pending_dels.is_empty() {
            return Ok(());
        }
        let mut changed = false;
        for (ulid, (mut doc_ids, min_seq_no, max_seq_no)) in pending_dels {
            let Some(entry) = state.segments.iter_mut().find(|s| s.ulid == ulid) else {
                continue;
            };
            doc_ids.sort_unstable();
            doc_ids.dedup();
            let mut live = match entry.reader.live_docs() {
                Some(existing) => (**existing).clone(),
                None => LiveDocs::new_all_live(ulid, entry.doc_count).map_err(internal)?,
            };
            let mut deleted_any = false;
            for doc_id in doc_ids {
                deleted_any |= live.delete(doc_id).map_err(internal)?;
            }
            if deleted_any {
                live.advance_del_gen().map_err(internal)?;
                if entry.persisted_del_gen > 0 && entry.persisted_live_docs.is_none() {
                    entry.persisted_live_docs = entry.reader.live_docs().cloned();
                }
                entry.reader = Arc::new(entry.reader.try_with_live_docs(Some(Arc::new(live)))?);
                entry.del_floor = entry.del_floor.min(min_seq_no);
                entry.del_max_seq = entry.del_max_seq.max(max_seq_no);
                changed = true;
            }
        }
        if changed {
            state.commit_pending = true;
            shard.has_unrefreshed_writes.store(true, Ordering::Release);
            Self::publish_readers(shard, state);
        }
        Ok(())
    }

    /// The copy to write `name` to, created when the index does not exist. Called outside all
    /// engine locks: another request may have created the index a moment ago.
    pub(super) fn ensure_index(&self, name: &str) -> QuorixResult<Arc<IndexShard>> {
        self.open_or_create_index(name)
            .map_err(|err| self.refused_write(name, err))
    }

    pub(super) fn open_or_create_index(&self, name: &str) -> QuorixResult<Arc<IndexShard>> {
        if let Some(target) = self.resolve_write_alias_target(name)? {
            return self.shard_to_write(&target);
        }
        if let Some(shard) = self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(name)
            .and_then(|units| units.first())
            .cloned()
        {
            return Ok(shard);
        }
        if self.exists_index(name) {
            return self.shard_to_write(name);
        }
        self.check_auto_create(name)?;
        let resolved = resolve_template(&self.store.current_state(), name);
        if let Some(tpl) = &resolved
            && !tpl.allow_auto_create
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "auto-creation of index [{name}] is disabled by template [{}]",
                    tpl.source_name.as_deref().unwrap_or("unknown")
                ),
            });
        }
        match self.create_index(name, b"") {
            Ok(_) | Err(QuorixError::ResourceAlreadyExists { .. }) => self.shard_to_write(name),
            Err(err) => Err(err),
        }
    }

    /// Validates and persists a component template in the metadata WAL.
    pub fn put_component_template(&self, template: ComponentTemplate) -> QuorixResult<()> {
        self.check_component_template(&template)?;
        validate_alias_map_filters(&template.template.aliases)?;
        self.store
            .apply_delta_sync(ClusterStateDelta::PutComponentTemplate(template))?;
        Ok(())
    }

    /// Deletes a component template (fails with 400 if referenced by a composable template).
    pub fn delete_component_template(&self, name: &str) -> QuorixResult<()> {
        self.store
            .apply_delta_sync(ClusterStateDelta::DeleteComponentTemplate {
                name: name.to_owned(),
            })?;
        Ok(())
    }

    /// Validates and persists a composable index template in the metadata WAL.
    pub fn put_index_template(&self, template: IndexTemplate) -> QuorixResult<()> {
        validate_alias_map_filters(&template.template.aliases)?;
        self.check_template_mapping_limits(&template)?;
        self.store
            .apply_delta_sync(ClusterStateDelta::PutIndexTemplate(template))?;
        Ok(())
    }

    pub(crate) fn read_index_settings(&self, body: &[u8]) -> QuorixResult<IndexSettings> {
        parse_create_settings(body, self.default_replicas())
    }

    /// Refuses a template from which no index can be created or whose composed mapping breaks the
    /// mapping limits of its own settings.
    pub(super) fn check_template_mapping_limits(
        &self,
        template: &IndexTemplate,
    ) -> QuorixResult<()> {
        let Some(pattern) = template.index_patterns.first() else {
            return Ok(());
        };
        let mut state = (*self.store.current_state()).clone();
        let mut map = (*state.index_templates).clone();
        map.insert(template.name.clone(), Arc::new(template.clone()));
        state.index_templates = Arc::new(map);
        let probe = pattern.replace('*', "x");
        let Some(resolved) = resolve_template(&state, &probe) else {
            return Ok(());
        };
        if resolved.source_name.as_deref() != Some(template.name.as_str()) {
            return Ok(());
        }
        let invalid = |cause: QuorixError| QuorixError::IllegalArgument {
            reason: match cause {
                QuorixError::IllegalArgument { reason } => format!(
                    "composable template [{}] template after composition is invalid: {reason}",
                    template.name
                ),
                other => other.to_string(),
            },
        };
        let merged = merge_create_index_body(&resolved, b"{}")?;
        let (mapping, settings) = self.check_composed_template(template, &merged)?;
        crate::mapping_limits::check_new_mapping(&mapping, &settings).map_err(invalid)
    }

    /// Deletes a composable index template.
    pub fn delete_index_template(&self, name: &str) -> QuorixResult<()> {
        self.store
            .apply_delta_sync(ClusterStateDelta::DeleteIndexTemplate {
                name: name.to_owned(),
            })?;
        Ok(())
    }

    /// Validates and persists a legacy `_template` entry in the metadata WAL.
    pub fn put_legacy_template(&self, template: LegacyIndexTemplate) -> QuorixResult<()> {
        self.check_legacy_template(&template)?;
        validate_alias_map_filters(&template.aliases)?;
        self.store
            .apply_delta_sync(ClusterStateDelta::PutLegacyTemplate(template))?;
        Ok(())
    }

    /// Deletes a legacy index template.
    pub fn delete_legacy_template(&self, name: &str) -> QuorixResult<()> {
        self.store
            .apply_delta_sync(ClusterStateDelta::DeleteLegacyTemplate {
                name: name.to_owned(),
            })?;
        Ok(())
    }

    /// Atomically validates and commits a batch of alias `add`/`remove`/`remove_index` actions.
    pub fn update_aliases(&self, actions: Vec<AliasAction>) -> QuorixResult<()> {
        let state = self.store.current_state();
        for action in &actions {
            match action {
                AliasAction::Add {
                    alias, definition, ..
                } => {
                    if definition
                        .index_routing
                        .as_deref()
                        .is_some_and(|routing| routing.contains(','))
                    {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "alias [{alias}] has several index routing values associated with it"
                            ),
                        });
                    }
                    validate_alias_filter(definition.filter.as_deref()).map_err(|_| {
                        QuorixError::IllegalArgument {
                            reason: format!("failed to parse filter for alias [{alias}]"),
                        }
                    })?;
                    let removed = actions
                        .iter()
                        .any(|a| matches!(a, AliasAction::RemoveIndex { index } if index == alias));
                    if !removed && state.index_by_name(alias).is_some() {
                        return Err(QuorixError::ResourceAlreadyExists {
                            resource_type: "index_or_alias".to_owned(),
                            resource_id: alias.clone(),
                            index_uuid: None,
                            reason: format!(
                                "__invalid_alias_name__: Invalid alias name [{alias}], an index exists with the same name as the alias"
                            ),
                        });
                    }
                }
                AliasAction::RemoveIndex { .. } | AliasAction::Remove { .. } => {}
            }
        }
        self.store
            .apply_delta_sync(ClusterStateDelta::UpdateAliases { actions })?;
        self.apply_cluster_state()
    }

    /// Refuses the aliases of a resize request before its target exists: an alias that the
    /// cluster would not take afterwards would leave an unfinished target behind.
    pub(crate) fn check_resize_aliases(&self, target: &str, body: &[u8]) -> QuorixResult<()> {
        let state = self.store.current_state();
        for (alias, definition) in parse_inline_aliases(body)?.unwrap_or_default() {
            quorix_common::validate_alias_name(&alias)?;
            if alias == target || state.index_by_name(&alias).is_some() {
                return Err(QuorixError::ResourceAlreadyExists {
                    resource_type: "index_or_alias".to_owned(),
                    resource_id: alias.clone(),
                    index_uuid: None,
                    reason: format!(
                        "__invalid_alias_name__: Invalid alias name [{alias}], an index exists with the same name as the alias"
                    ),
                });
            }
            validate_alias_filter(definition.filter.as_deref()).map_err(|_| {
                QuorixError::IllegalArgument {
                    reason: format!("failed to parse filter for alias [{alias}]"),
                }
            })?;
            let written = state.alias(&alias).and_then(|bindings| {
                bindings
                    .iter()
                    .find(|(_, def)| def.is_write_index == Some(true))
                    .map(|(index, _)| index.clone())
            });
            if let Some(other) = written
                && definition.is_write_index == Some(true)
            {
                return Err(QuorixError::IllegalState {
                    reason: format!(
                        "alias [{alias}] has more than one write index [{target},{other}]"
                    ),
                });
            }
        }
        Ok(())
    }

    /// Returns the current [`IndexMetadata`] of `name`.
    pub fn get_index_metadata(&self, name: &str) -> QuorixResult<Arc<IndexMetadata>> {
        self.index_metadata_from_state(name)
    }

    /// Applies a `PUT /{index}/_mapping` body as a canonical `PutMappingDelta`.
    pub fn update_mapping(&self, name: &str, body: &[u8]) -> QuorixResult<Arc<IndexMetadata>> {
        let meta = self.index_metadata_from_state(name)?;
        crate::indices_ops::check_metadata_write_allowed(&meta)?;
        let index_knn = meta
            .settings
            .extra
            .get("index.knn")
            .is_some_and(|v| v.eq_ignore_ascii_case("true"));
        let cs = self.cluster_settings();
        let state = self.store.current_state();
        let transformed_body =
            self.hooks
                .semantic()
                .transform_mapping(self, name, body, &cs, Some(&state), false)?;
        let effective_body = transformed_body.as_deref().unwrap_or(body);
        let mut delta = parse_put_mapping_delta_with_knn(
            name,
            meta.uuid,
            &meta.mapping,
            effective_body,
            index_knn,
        )?;
        for group in &delta.groups {
            Self::validate_mapping_normalizers(name, &group.fields, &meta.settings.extra)?;
            crate::mapping_limits::check_update(&group.fields, &meta.settings)?;
            crate::mapping_limits::check_update_nested(
                &meta.mapping,
                &group.fields,
                &meta.settings,
            )?;
        }
        for group in &mut delta.groups {
            quorix_index::resolve_field_similarities(
                name,
                group.fields.iter_mut(),
                &meta.settings.extra,
            )?;
        }
        let outcome = self
            .store
            .apply_delta_sync(ClusterStateDelta::PutMappingDelta(delta))?;
        if let Some(rej) = outcome.rejected_groups.first() {
            return Err(mapping_rejection_error(name, &rej.reason));
        }
        self.apply_cluster_state()?;
        self.current_index_metadata(&meta)
    }

    /// The current state's metadata of the index that `meta` describes.
    pub(super) fn current_index_metadata(
        &self,
        meta: &IndexMetadata,
    ) -> QuorixResult<Arc<IndexMetadata>> {
        self.store
            .current_state()
            .index_by_uuid(&meta.uuid)
            .cloned()
            .ok_or_else(|| internal("index missing from cluster state"))
    }

    /// Applies a dynamic settings update.
    pub fn update_settings(
        &self,
        name: &str,
        update: IndexSettingsUpdate,
    ) -> QuorixResult<Arc<IndexMetadata>> {
        let (meta, update) = self.checked_settings_update(name, update)?;
        self.apply_settings_update(name, meta, update)
    }

    /// Checks an update of the settings of `name` without applying it, so that a request over
    /// several indices can refuse before it changes any of them.
    pub fn check_settings_update(
        &self,
        name: &str,
        update: IndexSettingsUpdate,
    ) -> QuorixResult<()> {
        self.checked_settings_update(name, update).map(|_| ())
    }

    pub(super) fn checked_settings_update(
        &self,
        name: &str,
        mut update: IndexSettingsUpdate,
    ) -> QuorixResult<(Arc<IndexMetadata>, IndexSettingsUpdate)> {
        if let Some(value) = update.extra.remove("translog.durability") {
            update
                .extra
                .insert("index.translog.durability".to_owned(), value);
        }
        if let Some(Some(raw)) = update.extra.get("index.translog.durability") {
            crate::index_settings::validate_value("index.translog.durability", raw)?;
            let durability = raw.trim().to_ascii_lowercase();
            update
                .extra
                .insert("index.translog.durability".to_owned(), Some(durability));
        }
        if let Some(value) = update.extra.remove("search.idle.after") {
            update
                .extra
                .insert("index.search.idle.after".to_owned(), value);
        }
        if let Some(Some(raw)) = update.extra.get("index.search.idle.after") {
            parse_time_value_ms("index.search.idle.after", raw)?;
        }
        if let Some(value) = update.extra.remove("gc_deletes") {
            update.extra.insert("index.gc_deletes".to_owned(), value);
        }
        if let Some(Some(raw)) = update.extra.get("index.gc_deletes") {
            parse_gc_deletes_ms(raw)?;
        }
        let meta = self.index_metadata_from_state(name)?;
        if !crate::indices_ops::is_index_closed(&meta) {
            let static_keys: Vec<String> = update
                .extra
                .keys()
                .filter(|key| is_non_dynamic_index_setting(key))
                .map(|key| {
                    if key.starts_with("index.") {
                        key.clone()
                    } else {
                        format!("index.{key}")
                    }
                })
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect();
            if !static_keys.is_empty() {
                let rendered = static_keys.join(", ");
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "Can't update non dynamic settings [[{rendered}]] for open indices [[{}/{}]]",
                        meta.name,
                        meta.uuid.to_hyphenated_string()
                    ),
                });
            }
        } else {
            if let Some(key) = update
                .extra
                .keys()
                .find(|key| crate::index_settings::is_final(key))
            {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "final index setting [{}], not updateable",
                        if key.starts_with("index.") {
                            key.clone()
                        } else {
                            format!("index.{key}")
                        }
                    ),
                });
            }
            let codec = update
                .extra
                .get("index.codec")
                .or_else(|| update.extra.get("codec"))
                .and_then(Option::as_deref)
                .or_else(|| meta.settings.extra.get("index.codec").map(String::as_str));
            for (key, value) in &update.extra {
                if key == quorix_analysis::ANALYSIS_VERSION_KEY
                    || key == &format!("index.{}", quorix_analysis::ANALYSIS_VERSION_KEY)
                {
                    return Err(QuorixError::Typed {
                        status: 400,
                        error_type: "validation_exception".to_owned(),
                        reason: format!(
                            "Validation Failed: 1: private index setting [{key}] can not be set explicitly;"
                        ),
                        caused_by: None,
                    });
                }
                if let Some(raw) = value.as_deref()
                    && !crate::index_settings::is_dynamic(key)
                    && !key.starts_with("__quorix_")
                {
                    let full = if key.starts_with("index.") {
                        key.clone()
                    } else {
                        format!("index.{key}")
                    };
                    crate::setting_values::validate_value_with_context(&full, raw, codec, false)?;
                    self.hooks.knn_settings().validate_index_setting(key, raw)?;
                }
            }
        }
        if update.number_of_replicas.is_none()
            && ["index.auto_expand_replicas", "auto_expand_replicas"]
                .iter()
                .any(|key| matches!(update.extra.get(*key), Some(Some(_))))
        {
            let mut merged = meta.settings.extra.clone();
            for (key, value) in &update.extra {
                match value {
                    Some(value) => merged.insert(key.clone(), value.clone()),
                    None => merged.remove(key),
                };
            }
            update.number_of_replicas =
                crate::allocation::auto_expand_replicas(&merged, self.node_passes_filters(&merged));
        }
        if let Some(replicas) = update.number_of_replicas
            && replicas > meta.settings.number_of_replicas
            && !crate::indices_ops::is_index_closed(&meta)
        {
            self.check_shard_limit(
                &[name],
                u64::from(meta.settings.number_of_shards)
                    * u64::from(replicas - meta.settings.number_of_replicas),
            )?;
        }
        let only_block_or_state = update.number_of_replicas.is_none()
            && update.total_fields_limit.is_none()
            && update.mapping_depth_limit.is_none()
            && update.ignore_malformed.is_none()
            && update.coerce.is_none()
            && update.refresh_interval_ms.is_none()
            && update
                .extra
                .keys()
                .all(|k| k.starts_with("index.blocks.") || k == "index.state");
        if !only_block_or_state {
            crate::indices_ops::check_metadata_write_allowed(&meta)?;
        }
        Ok((meta, update))
    }

    pub(super) fn apply_settings_update(
        &self,
        name: &str,
        meta: Arc<IndexMetadata>,
        update: IndexSettingsUpdate,
    ) -> QuorixResult<Arc<IndexMetadata>> {
        let prev_refresh_ms = meta.settings.refresh_interval_ms;
        let next_refresh_opt = update.refresh_interval_ms;
        // Shards that are placed under the old settings stay placed.
        let _ = self.placement();
        self.store
            .apply_delta_sync(ClusterStateDelta::UpdateSettings {
                index_uuid: meta.uuid,
                update,
            })?;
        self.apply_cluster_state()?;
        if let Some(new_ms) = next_refresh_opt
            && (prev_refresh_ms == u64::MAX || prev_refresh_ms == 0)
            && new_ms > 0
            && new_ms < u64::MAX
        {
            // Make the index immediately eligible on the next periodic refresh tick.
            let elapsed = Duration::from_millis(new_ms);
            if let Ok(units) = self.shard_units(name) {
                let target_time = Instant::now()
                    .checked_sub(elapsed)
                    .unwrap_or_else(Instant::now);
                for shard in units {
                    Self::lock(&shard).last_refresh_at = target_time;
                }
            }
        }
        self.current_index_metadata(&meta)
    }

    pub(crate) fn sync_metadata(
        &self,
        shard: &IndexShard,
        state: &mut ShardState,
    ) -> QuorixResult<()> {
        let cluster = self.store.current_state();
        let metadata = cluster
            .index_by_uuid(&shard.uuid)
            .cloned()
            .ok_or_else(|| internal("index missing from cluster state"))?;
        shard
            .registry
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .sync_from_mapping(&metadata.mapping);
        sync_doc_values_from_mapping(
            shard,
            &metadata.mapping,
            quorix_analysis::parse_analysis_version(&metadata.settings.extra),
        );
        state.sink.sync_mapping(&metadata.mapping);
        state.sink.set_index_sort(
            crate::index_settings::index_sort_plan(&metadata.settings.extra, None)
                .ok()
                .flatten(),
        );
        let translog_async = metadata
            .settings
            .extra
            .get("index.translog.durability")
            .is_some_and(|value| value.eq_ignore_ascii_case("async"));
        shard
            .translog_async
            .store(translog_async, Ordering::Release);
        shard.search_idle_after_ms.store(
            effective_search_idle_after_ms(&metadata.settings),
            Ordering::Release,
        );
        shard.gc_deletes_ms.store(
            effective_gc_deletes_ms(&metadata.settings),
            Ordering::Release,
        );
        shard
            .unscoped_mapping
            .store(Arc::new(quorix_index::mapping_with_normalizer_filters(
                &metadata.mapping,
                &metadata.settings.extra,
            )));
        shard
            .readers
            .set_scaled_fields(scaled_field_factors(&metadata.mapping));
        shard
            .readers
            .set_field_aliases(alias_field_targets(&metadata.mapping));
        shard
            .readers
            .set_date_formats(date_field_formats(&metadata.mapping));
        shard
            .readers
            .set_keyword_normalizers(keyword_normalizer_filters(
                &metadata.mapping,
                &metadata.settings.extra,
            ));
        let closed = crate::indices_ops::is_index_closed(&metadata);
        shard.metadata_snapshot.store(Arc::clone(&metadata));
        state.metadata = metadata;
        if closed {
            self.evict_shard_caches(shard, &state.segments);
        }
        Ok(())
    }

    /// Drops cached filter, request, and term-dictionary entries for a closed shard whose readers
    /// remain open for realtime `GET`.
    pub(super) fn evict_shard_caches(&self, shard: &IndexShard, segments: &[SegmentEntry]) {
        for seg in segments {
            let cache_id = seg.reader.cache_id();
            self.term_dict_caches.evict_segment(cache_id);
            self.segment_filter_cache.evict_segment(cache_id);
            self.filter_cache
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .evict_segment(cache_id);
        }
        self.request_cache
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .evict_index(shard.uuid);
    }

    /// Lists all indices in name order.
    #[must_use]
    pub fn list_indices(&self) -> Vec<IndexSummary> {
        let docs_by_uuid: BTreeMap<IndexUuid, u64> = self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .filter_map(|units| {
                let first = units.first()?;
                let total: u64 = units.iter().map(|s| Self::searchable_docs(s).0).sum();
                Some((first.uuid, total))
            })
            .collect();
        let cluster = self.store.current_state();
        let mut out: Vec<IndexSummary> = cluster
            .indices
            .values()
            .map(|meta| IndexSummary {
                name: meta.name.clone(),
                uuid: meta.uuid,
                docs_count: docs_by_uuid.get(&meta.uuid).copied().unwrap_or(0),
                primary_shards: meta.settings.number_of_shards,
                replicas: meta.settings.number_of_replicas,
            })
            .collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    pub(super) fn searchable_docs(shard: &IndexShard) -> (u64, u64) {
        let readers = shard.readers.snapshot();
        let mut live = 0u64;
        let mut deleted = 0u64;
        for reader in readers.iter() {
            let total = u64::from(reader.doc_count_internal(
                &quorix_common::InternalSystemPrivilege::acquire_audited_internal(
                    "quorix-http engine stats",
                ),
            ));
            let dead = reader
                .live_docs()
                .map_or(0, |ld| u64::from(ld.deleted_count()));
            live += total.saturating_sub(dead);
            deleted += dead;
        }
        (live, deleted)
    }

    /// Returns per-index statistics summed across all local shard units.
    pub fn index_stats(&self, name: &str) -> QuorixResult<IndexStats> {
        let units = self.shard_units(name)?;
        let mut stats = IndexStats {
            docs_count: 0,
            docs_deleted: 0,
            pending_docs: 0,
            segments_count: 0,
            store_size_bytes: 0,
            indexing_index_total: 0,
            indexing_delete_total: 0,
            search_query_total: 0,
            refresh_total: 0,
            flush_total: 0,
            max_seq_no: -1,
            local_checkpoint: -1,
        };
        for (idx, shard) in units.iter().enumerate() {
            let state = Self::lock(shard);
            let (docs_count, docs_deleted) = Self::searchable_docs(shard);
            let vmap = shard.pool.live_version_map();
            stats.docs_count += docs_count;
            stats.docs_deleted += docs_deleted;
            let (pool_docs, _) = shard.pool.unflushed_docs_and_bytes();
            stats.pending_docs += (state.pending.len().max(pool_docs)) as u64;
            stats.segments_count += state.segments.len() as u64;
            stats.store_size_bytes = stats
                .store_size_bytes
                .saturating_add(state.store_size_bytes());
            stats.indexing_index_total += shard.index_total.load(Ordering::Relaxed);
            stats.indexing_delete_total += shard.delete_total.load(Ordering::Relaxed);
            stats.search_query_total += shard.search_total.load(Ordering::Relaxed);
            stats.refresh_total += shard.refresh_total.load(Ordering::Relaxed);
            stats.flush_total += shard.flush_total.load(Ordering::Relaxed);
            let seq = vmap.max_seq_no().as_i64();
            let cp = vmap.local_checkpoint().as_i64();
            if idx == 0 {
                stats.max_seq_no = seq;
                stats.local_checkpoint = cp;
            } else {
                stats.max_seq_no = stats.max_seq_no.max(seq);
                stats.local_checkpoint = stats.local_checkpoint.min(cp);
            }
        }
        Ok(stats)
    }

    /// One row per segment that a point in time keeps, with its index. Empty when the point in
    /// time is gone.
    pub fn pit_segment_rows(&self, pit_id: &str) -> Vec<(String, SegmentRow)> {
        let scope = self
            .search_contexts
            .pit_attachment(pit_id)
            .and_then(|a| a.downcast::<SearchScope>().ok());
        let Some(scope) = scope else {
            return Vec::new();
        };
        let mut rows = Vec::with_capacity(scope.snapshot.readers.len());
        for position in 0..scope.indices.len() {
            for (idx, reader) in scope.snapshot.readers[scope.segment_range(position)]
                .iter()
                .enumerate()
            {
                let row = segment_row(idx, reader, reader.file_len());
                rows.push((scope.indices[position].clone(), row));
            }
        }
        rows
    }

    /// Returns one row per live `.qseg` segment across all local shard units of `name`.
    pub fn segment_rows(&self, name: &str) -> QuorixResult<Vec<SegmentRow>> {
        let units = self.shard_units(name)?;
        let mut rows = Vec::new();
        for shard in units {
            let state = Self::lock(&shard);
            for (idx, seg) in state.segments.iter().enumerate() {
                rows.push(segment_row(idx, &seg.reader, seg.qseg_bytes_len));
            }
        }
        Ok(rows)
    }

    /// Returns node-level statistics.
    #[must_use]
    pub fn node_stats(&self) -> NodeStats {
        let names = self.list_index_names();
        let mut stats = NodeStats {
            indices_count: names.len() as u64,
            docs_count: 0,
            store_size_bytes: 0,
            indexing_index_total: 0,
            search_query_total: 0,
            uptime_ms: u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX),
            thread_pools: self.pools.stats(),
        };
        for name in names {
            if let Ok(s) = self.index_stats(&name) {
                stats.docs_count += s.docs_count;
                stats.store_size_bytes += s.store_size_bytes;
                stats.indexing_index_total += s.indexing_index_total;
                stats.search_query_total += s.search_query_total;
            }
        }
        stats
    }

    /// Executes `_analyze` (optionally against `index` for per-index analyzers).
    pub fn analyze_text(
        &self,
        index: Option<&str>,
        request: &AnalyzeRequest,
        sec: &SecurityContext,
    ) -> QuorixResult<AnalyzeResponse> {
        if let Some(name) = index {
            let meta = self.index_metadata_from_state(name)?;
            crate::indices_ops::check_not_closed(&meta)?;
            let local = self
                .index_analyzers
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .get(&meta.name)
                .cloned();
            let registry = match local {
                Some(registry) => registry,
                None => self.build_index_analyzer_registry(&meta.settings.extra)?,
            };
            let mut effective = request.clone();
            if let Some(field) = request.field.as_deref()
                && effective.analyzer.is_none()
                && effective.tokenizer.is_none()
                && effective.filter.is_none()
                && effective.char_filter.is_none()
            {
                let rules = crate::field_rules::FieldRules::for_index(self, sec, &meta.name);
                let visible = rules.visible_mapping(&meta.mapping);
                let analyzer_name = visible
                    .as_mapping()
                    .get_field_path(field)
                    .map(|fm| {
                        fm.analyzer.clone().unwrap_or_else(|| {
                            if matches!(
                                fm.field_type,
                                FieldType::Keyword
                                    | FieldType::ConstantKeyword
                                    | FieldType::Wildcard
                            ) {
                                "keyword".to_owned()
                            } else {
                                "standard".to_owned()
                            }
                        })
                    })
                    .unwrap_or_else(|| "standard".to_owned());
                effective.analyzer = Some(analyzer_name);
                effective.field = None;
            }
            return registry.analyze(&effective);
        }
        if let Some(name) = request.analyzer.as_deref()
            && !self.analyzers.contains_analyzer(name)
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!("failed to find global analyzer [{name}]"),
            });
        }
        self.analyzers.analyze_without_index(request)
    }
    /// Stops background merges on unit `0` of `uuid` and detaches it from the live index table
    /// without deleting any on-disk files or disturbing open search scopes (scroll / PIT).
    ///
    /// Returns the index name if unit `0` was detached, or `Ok(None)` if the index is absent.
    /// Fails if more than one unit is already open for `uuid`.
    pub fn detach_unit_zero(&self, uuid: IndexUuid) -> QuorixResult<Option<String>> {
        let mut indices = self.indices.write().unwrap_or_else(|p| p.into_inner());
        let found = indices
            .iter()
            .find(|(_, units)| units.first().is_some_and(|s| s.uuid == uuid))
            .map(|(name, units)| (name.clone(), units.len(), units.clone()));
        let Some((name, len, units)) = found else {
            return Ok(None);
        };
        if len != 1 || units[0].key.shard != 0 {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "index [{name}] already holds [{len}] open shard units; cannot detach unit 0"
                ),
            });
        }
        units[0].detach();
        indices.remove(&name);
        drop(indices);
        self.index_analyzers
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&name);
        Ok(Some(name))
    }

    /// Returns `true` when `self.indices` holds unit `unit` for `uuid`.
    #[must_use]
    pub fn is_unit_open(&self, uuid: IndexUuid, unit: u32) -> bool {
        self.indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .any(|units| {
                units.first().is_some_and(|s| s.uuid == uuid)
                    && units.iter().any(|s| s.key.shard == unit)
            })
    }

    /// Returns `true` when `self.indices` holds units `0..expected_units` for `uuid`.
    #[must_use]
    pub fn all_units_open(&self, uuid: IndexUuid, expected_units: u32) -> bool {
        let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
        indices.values().any(|units| {
            units.first().is_some_and(|s| s.uuid == uuid)
                && u32::try_from(units.len()).ok() == Some(expected_units)
                && units
                    .iter()
                    .enumerate()
                    .all(|(i, s)| u32::try_from(i).ok() == Some(s.key.shard))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glob_matching_supports_star() {
        assert!(glob_match("logs-*", "logs-2026"));
        assert!(glob_match("*", "x"));
        assert!(!glob_match("logs-*", "metrics-1"));
        assert!(glob_match("a*c*e", "abcde"));
    }

    #[test]
    fn index_name_validation_rejects_bad_names() {
        assert!(validate_index_name("good-name_1").is_ok());
        assert!(validate_index_name("Upper").is_err());
        assert!(validate_index_name("_hidden").is_err());
        assert!(validate_index_name("a b").is_err());
    }

    #[test]
    fn strict_mapping_rejects_unknown_fields() {
        let engine = engine();
        engine
            .create_index(
                "s",
                br#"{"mappings":{"dynamic":"strict","properties":{"a":{"type":"long"}}}}"#,
            )
            .expect("create");
        engine
            .index_doc("s", Some("1"), br#"{"a":1}"#, &WriteOptions::default())
            .expect("ok");
        let err = engine
            .index_doc("s", Some("2"), br#"{"b":1}"#, &WriteOptions::default())
            .expect_err("strict");
        assert_eq!(err.status_code(), 400);
        assert!(matches!(err, QuorixError::StrictDynamicMapping { .. }));
    }
}
