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
    /// Creates the index `name` from the create body of a snapshot, without any template. With
    /// `stream` the index becomes a backing index of that data stream (the stream is created
    /// with the first one).
    pub(crate) fn create_restored_index(
        &self,
        name: &str,
        body: &[u8],
        stream: Option<&RestoredStream<'_>>,
    ) -> QuorixResult<Arc<IndexMetadata>> {
        validate_index_name(name)?;
        let mut mapping = parse_create_index_mapping_lenient(name, body)?;
        let mut settings = parse_create_settings_lenient(body, self.default_replicas())?;
        quorix_index::resolve_field_similarities(
            name,
            mapping.fields.values_mut(),
            &settings.extra,
        )?;
        crate::ingest::extract_pipeline_settings(body, &mut settings.extra);
        crate::search_pipeline_handler::extract_search_pipeline_settings(body, &mut settings.extra);
        crate::knn_handler::extract_knn_index_settings(body, &mut settings.extra)?;
        extract_translog_settings(body, &mut settings.extra)?;
        let registry = self.build_index_analyzer_registry(&settings.extra)?;
        self.validate_mapping_analyzers(name, &mapping, &registry)?;

        let Some(stream) = stream else {
            let metadata = self.create_index_with(name, mapping, settings)?;
            if let Some(aliases) = parse_inline_aliases(body)? {
                let actions: Vec<AliasAction> = aliases
                    .into_iter()
                    .map(|(alias, definition)| AliasAction::Add {
                        index: name.to_owned(),
                        alias,
                        definition,
                    })
                    .collect();
                if !actions.is_empty() {
                    self.update_aliases(actions)?;
                }
            }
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
            },
            Some(existing) => ClusterStateDelta::RolloverDataStream {
                name: stream.name.to_owned(),
                expected_generation: existing.generation,
                new_backing_index: name.to_owned(),
                new_backing_uuid: uuid,
                settings,
                mapping,
                shards: Vec::new(),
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
}
