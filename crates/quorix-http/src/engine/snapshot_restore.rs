//! Creating the indices of a restored snapshot. The definition is the one the snapshot holds,
//! so no index template is applied to it.

use super::*;

/// The data stream a restored backing index is added to.
pub(crate) struct RestoredStream<'a> {
    pub name: &'a str,
    pub timestamp_field: &'a str,
    pub template: &'a str,
    pub hidden: bool,
    pub allow_custom_routing: bool,
    pub created_at_ms: i64,
}

impl SingleNodeEngine {
    /// Restores the internal analysis version recorded by a resize or snapshot body (absent -> v1).
    pub(super) fn restore_private_analysis_version(
        body: &[u8],
        extra: &mut BTreeMap<String, String>,
    ) {
        if let Ok(value) = serde_json::from_slice::<serde_json::Value>(body)
            && let Some(ver) = value
                .get(quorix_analysis::ANALYSIS_VERSION_KEY)
                .and_then(serde_json::Value::as_str)
                .filter(|s| s.parse::<u32>().is_ok())
        {
            extra.insert(
                quorix_analysis::ANALYSIS_VERSION_KEY.to_owned(),
                ver.to_owned(),
            );
        }
    }

    /// Creates the index `name` from the create body of a snapshot, without any template. With
    /// `stream` the index becomes a backing index of that data stream (the stream is created
    /// with the first one). With `split` the index is created with per-shard allocation units.
    pub(crate) fn create_restored_index(
        &self,
        name: &str,
        body: &[u8],
        stream: Option<&RestoredStream<'_>>,
        split: bool,
        primary_terms: Vec<u64>,
    ) -> QuorixResult<Arc<IndexMetadata>> {
        validate_index_name(name)?;
        let mut mapping = parse_create_index_mapping_lenient(name, body)?;
        let mut settings = parse_create_settings_lenient_at(
            body,
            self.default_replicas(),
            self.clock.now_unix_ms(),
        )?;
        quorix_index::resolve_field_similarities(
            name,
            mapping.fields.values_mut(),
            &settings.extra,
        )?;
        self.hooks
            .ingest_write()
            .extract_pipeline_settings(body, &mut settings.extra);
        self.hooks
            .search_pipeline()
            .extract_settings(body, &mut settings.extra);
        self.hooks
            .knn_settings()
            .extract_index_settings(body, &mut settings.extra)?;
        extract_translog_settings(body, &mut settings.extra)?;
        Self::restore_private_analysis_version(body, &mut settings.extra);
        let registry = self.build_index_analyzer_registry(&settings.extra)?;
        self.validate_mapping_analyzers(name, &mapping, &registry)?;

        let Some(stream) = stream else {
            // Preserve the snapshot layout verbatim: unsplit snapshots always restore as one unit
            // even if `SPLIT_INDICES_ENABLED` is turned on later.
            let metadata = if split {
                self.create_split_index_with(name, mapping, settings, primary_terms, None, None)?
            } else {
                self.create_whole_index_with(name, mapping, settings, primary_terms)?
            };
            self.add_inline_aliases(name, body)?;
            return Ok(metadata);
        };

        settings
            .extra
            .insert("index.hidden".to_owned(), "true".to_owned());
        crate::index_settings::validate_new_index(name, &mapping, &settings)?;
        self.check_shard_limit(
            &[name],
            u64::from(settings.number_of_shards) * (1 + u64::from(settings.number_of_replicas)),
        )?;
        let uuid = fresh_uuid();
        let state = self.store.current_state();
        let delta = match state.data_stream(stream.name) {
            None if split => ClusterStateDelta::CreateSplitDataStream {
                data_stream: DataStreamMetadata {
                    name: stream.name.to_owned(),
                    timestamp_field: stream.timestamp_field.to_owned(),
                    generation: 1,
                    backing_indices: vec![name.to_owned()],
                    template: stream.template.to_owned(),
                    hidden: stream.hidden,
                    allow_custom_routing: stream.allow_custom_routing,
                    created_at_ms: stream.created_at_ms,
                },
                backing_uuid: uuid,
                settings,
                mapping,
                primary_terms,
            },
            None => ClusterStateDelta::CreateDataStream {
                data_stream: DataStreamMetadata {
                    name: stream.name.to_owned(),
                    timestamp_field: stream.timestamp_field.to_owned(),
                    generation: 1,
                    backing_indices: vec![name.to_owned()],
                    template: stream.template.to_owned(),
                    hidden: stream.hidden,
                    allow_custom_routing: stream.allow_custom_routing,
                    created_at_ms: stream.created_at_ms,
                },
                backing_uuid: uuid,
                settings,
                mapping,
                shards: Vec::new(),
                primary_terms,
            },
            Some(existing) if split => ClusterStateDelta::RolloverSplitDataStream {
                name: stream.name.to_owned(),
                expected_generation: existing.generation,
                new_backing_index: name.to_owned(),
                new_backing_uuid: uuid,
                settings,
                mapping,
                primary_terms,
            },
            Some(existing) => ClusterStateDelta::RolloverDataStream {
                name: stream.name.to_owned(),
                expected_generation: existing.generation,
                new_backing_index: name.to_owned(),
                new_backing_uuid: uuid,
                settings,
                mapping,
                shards: Vec::new(),
                primary_terms,
            },
        };
        self.store
            .apply_delta_sync(delta)
            .map_err(normalize_mapping_limit_error)?;
        self.apply_cluster_state()?;
        self.store
            .current_state()
            .index_by_uuid(&uuid)
            .cloned()
            .ok_or_else(|| internal("restored index missing from cluster state"))
    }

    /// Creates a split index leniently (for resize targets whose source is already split),
    /// copying routing slots when provided.
    pub(crate) fn create_split_index_routed_lenient_with_owner(
        &self,
        name: &str,
        body: &[u8],
        routing_num_shards: Option<u32>,
        target_uuid: Option<IndexUuid>,
        owner: Option<ResizeOwnerSpec>,
    ) -> QuorixResult<Arc<IndexMetadata>> {
        validate_index_name(name)?;
        let mut mapping = parse_create_index_mapping_lenient(name, body)?;
        let mut settings = parse_create_settings_lenient_at(
            body,
            self.default_replicas(),
            self.clock.now_unix_ms(),
        )?;
        crate::routing_ops::check_partitioned_mapping(name, body, &settings, &mapping)?;
        if let Some(routing) = routing_num_shards {
            settings.routing_num_shards = routing;
            settings.routing_factor = routing / settings.number_of_shards.max(1);
        }
        quorix_index::resolve_field_similarities(
            name,
            mapping.fields.values_mut(),
            &settings.extra,
        )?;
        self.hooks
            .ingest_write()
            .extract_pipeline_settings(body, &mut settings.extra);
        self.hooks
            .search_pipeline()
            .extract_settings(body, &mut settings.extra);
        self.hooks
            .knn_settings()
            .extract_index_settings(body, &mut settings.extra)?;
        extract_translog_settings(body, &mut settings.extra)?;
        crate::plugin_index_settings::extract_plugin_index_settings(body, &mut settings.extra);
        Self::restore_private_analysis_version(body, &mut settings.extra);
        let registry = self.build_index_analyzer_registry(&settings.extra)?;
        self.validate_mapping_analyzers(name, &mapping, &registry)?;
        settings.extra.insert(
            crate::indices_ops::RESIZE_IN_PROGRESS_KEY.to_owned(),
            "true".to_owned(),
        );
        let metadata =
            self.create_split_index_with(name, mapping, settings, Vec::new(), target_uuid, owner)?;
        self.add_inline_aliases(name, body)?;
        Ok(metadata)
    }

    /// Adds the aliases that the body of a new index names.
    fn add_inline_aliases(&self, name: &str, body: &[u8]) -> QuorixResult<()> {
        let actions: Vec<AliasAction> = parse_inline_aliases(body)?
            .unwrap_or_default()
            .into_iter()
            .map(|(alias, definition)| AliasAction::Add {
                index: name.to_owned(),
                alias,
                definition,
            })
            .collect();
        if actions.is_empty() {
            return Ok(());
        }
        self.update_aliases(actions)
    }

    /// Decides at proposal time whether a newly created index or backing index should be split.
    pub(super) fn should_split_here(&self, number_of_shards: u32) -> bool {
        let state = self.store.current_state();
        let clustered = self.cluster().is_clustered() || state.is_clustered_state();
        quorix_common::should_split_new_index(number_of_shards, clustered, state.placement_version)
    }

    fn create_whole_index_with(
        &self,
        name: &str,
        mapping: IndexMapping,
        settings: IndexSettings,
        primary_terms: Vec<u64>,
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
        let uuid = fresh_uuid();
        self.store
            .apply_delta_sync(ClusterStateDelta::CreateIndex {
                uuid,
                name: name.to_owned(),
                settings,
                mapping,
                shards: Vec::new(),
                primary_terms,
            })
            .map_err(normalize_mapping_limit_error)?;
        self.apply_cluster_state()?;
        let _ = self.placement();
        self.store
            .current_state()
            .index_by_uuid(&uuid)
            .cloned()
            .ok_or_else(|| internal("restored index missing from cluster state"))
    }

    fn create_split_index_with(
        &self,
        name: &str,
        mapping: IndexMapping,
        settings: IndexSettings,
        primary_terms: Vec<u64>,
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
        let uuid = target_uuid.unwrap_or_else(fresh_uuid);
        let delta = if let Some(spec) = owner {
            ClusterStateDelta::CreateResizeTarget {
                uuid,
                name: name.to_owned(),
                settings,
                mapping,
                split: true,
                owner: spec.into_owner(uuid),
            }
        } else {
            ClusterStateDelta::CreateSplitIndex {
                uuid,
                name: name.to_owned(),
                settings,
                mapping,
                primary_terms,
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
            .ok_or_else(|| internal("created split index missing from cluster state"))
    }
}
