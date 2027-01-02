use super::*;

impl SingleNodeEngine {
    /// Rejects a `collapse` field whose type OpenSearch cannot collapse on: only keywords and
    /// integral numbers are accepted, a `scaled_float` is not.
    pub fn validate_collapse_field(
        &self,
        targets: &[String],
        field: &str,
        sec: &SecurityContext,
    ) -> QuorixResult<()> {
        let mut mapped = targets.is_empty();
        let metadata = matches!(
            field,
            "_id" | "_index" | "_routing" | "_seq_no" | "_version" | "_ignored" | "_field_names"
        );
        for target in targets {
            let rules = crate::field_rules::FieldRules::for_index(self, sec, target);
            let resolved = self
                .index_metadata_from_state(target)
                .ok()
                .and_then(|meta| {
                    let visible = rules.visible_mapping(&meta.mapping);
                    let vm = visible.as_mapping();
                    let concrete = resolve_field_alias(vm, field).ok()?;
                    Some(vm.get_field_path(concrete)?.field_type)
                });
            // An object has no type of its own to collapse on, a metadata field a wrong one.
            let Some(field_type) = resolved
                .filter(|t| !matches!(t, FieldType::Object | FieldType::Nested))
                .or_else(|| metadata.then_some(FieldType::Binary))
            else {
                continue;
            };
            mapped = true;
            if !matches!(
                field_type,
                FieldType::Keyword
                    | FieldType::Long
                    | FieldType::Integer
                    | FieldType::Short
                    | FieldType::Byte
                    | FieldType::UnsignedLong
                    | FieldType::Double
                    | FieldType::Float
                    | FieldType::HalfFloat
                    | FieldType::TokenCount
            ) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "unknown type for collapse field `{field}`, only keywords and numbers are accepted"
                    ),
                });
            }
        }
        if mapped {
            Ok(())
        } else {
            Err(QuorixError::IllegalArgument {
                reason: format!("no mapping found for `{field}` in order to collapse on"),
            })
        }
    }

    /// Validates sort clauses against target mappings (unmapped/text fields rejected with 400).
    pub fn validate_sort_specs(
        &self,
        targets: &[String],
        sort: &[quorix_search::SortSpec],
        unmapped_ok: &std::collections::BTreeSet<String>,
        sec: &SecurityContext,
    ) -> QuorixResult<()> {
        if sort.is_empty() {
            return Ok(());
        }
        if sort
            .iter()
            .any(|spec| matches!(&spec.field, quorix_search::SortField::Field(name) if name == "_routing"))
        {
            return Err(crate::routing_ops::fielddata_error());
        }
        for spec in sort {
            match &spec.field {
                quorix_search::SortField::Score
                | quorix_search::SortField::Doc
                | quorix_search::SortField::ShardDoc
                | quorix_search::SortField::Script(_) => {}
                quorix_search::SortField::GeoDistance(geo) => {
                    let unsupported = match spec.mode {
                        quorix_search::SortMode::Sum => Some("sum"),
                        quorix_search::SortMode::Avg => Some("avg"),
                        quorix_search::SortMode::Median => Some("median"),
                        _ => None,
                    };
                    if let Some(mode) = unsupported {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "sort_mode [{mode}] isn't supported for sorting by geo distance"
                            ),
                        });
                    }
                    if geo.ignore_unmapped || unmapped_ok.contains(&geo.field) {
                        continue;
                    }
                    let mut found = false;
                    for idx in targets {
                        let rules = crate::field_rules::FieldRules::for_index(self, sec, idx);
                        if !rules.is_allowed(&geo.field) {
                            continue;
                        }
                        let Ok(shard) = self.shard(idx) else {
                            continue;
                        };
                        let state = Self::lock(&shard);
                        if let Some(field) = state.metadata.mapping.get_field_path(&geo.field) {
                            found = true;
                            if field.field_type != FieldType::GeoPoint {
                                return Err(QuorixError::IllegalArgument {
                                    reason: format!(
                                        "failed to find geo_point field [{}] in order to sort on _geo_distance",
                                        geo.field
                                    ),
                                });
                            }
                        }
                    }
                    if !found {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "no mapping found for [{}] in order to sort on _geo_distance",
                                geo.field
                            ),
                        });
                    }
                }
                quorix_search::SortField::Field(name) => {
                    if matches!(name.as_str(), "_id" | "_index" | "_seq_no") {
                        continue;
                    }
                    if unmapped_ok.contains(name) && spec.unmapped_type.is_none() {
                        continue;
                    }
                    let mut mapped: Option<FieldType> = None;
                    let mut fielddata = false;
                    for idx in targets {
                        let rules = crate::field_rules::FieldRules::for_index(self, sec, idx);
                        let Ok(shard) = self.shard(idx) else {
                            continue;
                        };
                        let state = Self::lock(&shard);
                        let visible = rules.visible_mapping(&state.metadata.mapping);
                        let vm = visible.as_mapping();
                        if let Some(field) = vm.get_field_path(name) {
                            // An object has no values to sort on: it counts as unmapped.
                            if matches!(field.field_type, FieldType::Object | FieldType::Nested) {
                                continue;
                            }
                            mapped = Some(field.field_type);
                            fielddata = quorix_index::field_params(field).fielddata;
                            if fielddata
                                && matches!(
                                    field.field_type,
                                    FieldType::Text
                                        | FieldType::MatchOnlyText
                                        | FieldType::SearchAsYouType
                                )
                            {
                                drop(state);
                                if let Ok(units) = self.shard_units(idx) {
                                    for unit in units {
                                        unit.stats.note_fielddata(name);
                                    }
                                } else {
                                    shard.stats.note_fielddata(name);
                                }
                            }
                            break;
                        }
                        // A path below a `flat_object` is a keyword leaf of it.
                        if quorix_index::is_flat_object_ancestor(vm, name).is_some()
                            && rules.is_allowed(name)
                        {
                            mapped = Some(FieldType::Keyword);
                            break;
                        }
                    }
                    if let quorix_search::SortMissing::Custom(missing) = &spec.missing {
                        let type_name = match (&mapped, &spec.unmapped_type) {
                            (Some(kind), _) => Some(kind.as_str().to_owned()),
                            (None, Some(t)) => Some(t.clone()),
                            _ => None,
                        };
                        if let Some(type_name) = type_name {
                            crate::sort_unmapped::check_numeric_missing(&type_name, missing)?;
                        }
                    }
                    if mapped.is_none()
                        && let Some(type_name) = &spec.unmapped_type
                    {
                        crate::sort_unmapped::check_unmapped_type(type_name)?;
                        continue;
                    }
                    if mapped.is_some()
                        && let Some(nested) = &spec.nested
                    {
                        let is_nested = targets.iter().any(|idx| {
                            let rules = crate::field_rules::FieldRules::for_index(self, sec, idx);
                            self.shard(idx).is_ok_and(|shard| {
                                let state = Self::lock(&shard);
                                rules
                                    .visible_mapping(&state.metadata.mapping)
                                    .as_mapping()
                                    .get_field_path(&nested.path)
                                    .is_some_and(|f| f.field_type == FieldType::Nested)
                            })
                        });
                        if !is_nested {
                            return Err(QuorixError::QueryShard {
                                reason: format!(
                                    "[nested] failed to find nested object under path [{}]",
                                    nested.path
                                ),
                                cause: None,
                            });
                        }
                    }
                    match mapped {
                        None => {
                            return Err(QuorixError::QueryShard {
                                reason: format!(
                                    "No mapping found for [{name}] in order to sort on"
                                ),
                                cause: None,
                            });
                        }
                        Some(
                            FieldType::Text
                            | FieldType::MatchOnlyText
                            | FieldType::SearchAsYouType
                            | FieldType::Semantic,
                        ) if !fielddata => {
                            return Err(QuorixError::IllegalArgument {
                                reason: crate::field_query_checks::no_text_fielddata(name),
                            });
                        }
                        Some(kind @ (FieldType::GeoPoint | FieldType::GeoShape)) => {
                            return Err(QuorixError::IllegalArgument {
                                reason: format!(
                                    "can't sort on {} field without using specific sorting feature, like geo_distance",
                                    kind.as_str()
                                ),
                            });
                        }
                        Some(FieldType::FlatObject) => {
                            return Err(flat_object_root_doc_values_error(name));
                        }
                        Some(kind @ (FieldType::RankFeature | FieldType::RankFeatures)) => {
                            return Err(rank_feature_fielddata_error(kind));
                        }
                        Some(FieldType::Binary) => {
                            return Err(QuorixError::IllegalArgument {
                                reason: "can't sort on binary field".to_owned(),
                            });
                        }
                        Some(FieldType::Completion) => {
                            return Err(QuorixError::IllegalArgument {
                                reason: format!(
                                    "Fielddata is not supported on field [{name}] of type [completion]"
                                ),
                            });
                        }
                        Some(kind) => {
                            let numeric = matches!(
                                kind,
                                FieldType::Long
                                    | FieldType::Integer
                                    | FieldType::Short
                                    | FieldType::Byte
                                    | FieldType::Double
                                    | FieldType::Float
                                    | FieldType::HalfFloat
                                    | FieldType::ScaledFloat
                                    | FieldType::UnsignedLong
                                    | FieldType::Date
                                    | FieldType::DateNanos
                                    | FieldType::Boolean
                            );
                            if let Some(numeric_type) = spec.numeric_type.as_deref() {
                                if !numeric {
                                    return Err(QuorixError::QueryShard {
                                        reason: format!(
                                            "[numeric_type] option cannot be set on a non-numeric field, got {}",
                                            kind.as_str()
                                        ),
                                        cause: None,
                                    });
                                }
                                if numeric_type == "date_nanos"
                                    && !matches!(kind, FieldType::Date | FieldType::DateNanos)
                                {
                                    return Err(QuorixError::IllegalArgument {
                                        reason: "trying to convert a known date time formatter to a nanosecond one, wrong field used?".to_owned(),
                                    });
                                }
                            }
                            if !numeric
                                && matches!(
                                    spec.mode,
                                    quorix_search::SortMode::Sum
                                        | quorix_search::SortMode::Avg
                                        | quorix_search::SortMode::Median
                                )
                            {
                                return Err(QuorixError::QueryShard {
                                    reason:
                                        "we only support AVG, MEDIAN and SUM on number based fields"
                                            .to_owned(),
                                    cause: None,
                                });
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Rejects `docvalue_fields` over `text` fields without `fielddata` and over the root of a
    /// `flat_object`.
    pub fn validate_docvalue_fields(
        &self,
        targets: &[String],
        fields: &[quorix_search::DocValueFieldSpec],
        sec: &SecurityContext,
    ) -> QuorixResult<()> {
        for spec in fields {
            if spec.field == "_routing" {
                return Err(crate::routing_ops::fielddata_error());
            }
            if spec.field.contains('*') {
                continue;
            }
            if !targets.is_empty()
                && targets.iter().all(|idx| {
                    !crate::field_rules::FieldRules::for_index(self, sec, idx)
                        .is_allowed(&spec.field)
                })
            {
                continue;
            }
            if spec.field == "_seq_no"
                && spec
                    .format
                    .as_deref()
                    .is_some_and(|format| format != "use_field_mapping")
            {
                return Err(QuorixError::IllegalArgument {
                    reason: "Field [_seq_no] of type [_seq_no] does not support custom formats"
                        .to_owned(),
                });
            }
            let Some(ft) = self.field_type_for_targets_sec(targets, &spec.field, sec) else {
                continue;
            };
            if matches!(ft, FieldType::Date | FieldType::DateNanos)
                && let Some(format) = spec.format.as_deref()
                && format != "use_field_mapping"
            {
                quorix_index::mapping::date_format_check::validate_date_format(format)
                    .map_err(|reason| QuorixError::IllegalArgument { reason })?;
            }
            match ft {
                FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType
                    if !self.fielddata_enabled_for_targets(targets, &spec.field) =>
                {
                    return Err(QuorixError::IllegalArgument {
                        reason: crate::field_query_checks::no_text_fielddata(&spec.field),
                    });
                }
                FieldType::FlatObject => {
                    return Err(flat_object_root_doc_values_error(&spec.field));
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Lowest value of the numeric index setting `index.<name>` among `targets`; `default` for
    /// indices that do not set it.
    /// Effective `index.max_terms_count` for `targets`.
    #[must_use]
    pub fn max_terms_count(&self, targets: &[String]) -> usize {
        self.index_limit(
            targets,
            "max_terms_count",
            crate::index_settings::DEFAULT_MAX_TERMS_COUNT,
        )
    }

    pub(crate) fn index_limit(&self, targets: &[String], name: &str, default: usize) -> usize {
        targets
            .iter()
            .filter_map(|index| self.index_metadata_from_state(index).ok())
            .map(|meta| crate::index_settings::limit(&meta.settings.extra, name, default))
            .min()
            .unwrap_or(default)
    }

    /// `index.query.default_field` when every index of `targets` sets the same fields.
    pub(crate) fn index_default_fields(&self, targets: &[String]) -> Option<Vec<String>> {
        let mut found: Option<Vec<String>> = None;
        for index in targets {
            let meta = self.index_metadata_from_state(index).ok()?;
            let fields = crate::index_settings::default_fields(&meta.settings.extra)?;
            if found.as_ref().is_some_and(|f| *f != fields) {
                return None;
            }
            found = Some(fields);
        }
        found
    }

    /// Documents can be split into slices by `_id` and by numeric fields with doc values.
    pub fn validate_slice_field(
        &self,
        targets: &[String],
        field: &str,
        sec: &SecurityContext,
    ) -> QuorixResult<()> {
        if field == "_id" {
            return Ok(());
        }
        for target in targets {
            let rules = crate::field_rules::FieldRules::for_index(self, sec, target);
            let mapped = self.shard(target).ok().and_then(|shard| {
                let state = Self::lock(&shard);
                rules
                    .visible_mapping(&state.metadata.mapping)
                    .as_mapping()
                    .get_field_path(field)
                    .map(|f| (f.field_type, f.doc_values))
            });
            let Some((field_type, doc_values)) = mapped else {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("field {field} not found"),
                });
            };
            let numeric = matches!(
                field_type,
                FieldType::Long
                    | FieldType::Integer
                    | FieldType::Short
                    | FieldType::Byte
                    | FieldType::UnsignedLong
                    | FieldType::Double
                    | FieldType::Float
                    | FieldType::HalfFloat
                    | FieldType::ScaledFloat
                    | FieldType::Date
                    | FieldType::DateNanos
                    | FieldType::Boolean
            );
            if !numeric || !doc_values {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("cannot load numeric doc values on {field}"),
                });
            }
        }
        Ok(())
    }

    /// Rejects `script_fields` scripts that read `doc[...]` of an unmapped field or of a `text`
    /// field without fielddata; OpenSearch fails these at runtime for every hit.
    pub fn validate_script_fields(
        &self,
        targets: &[String],
        script_fields: &std::collections::BTreeMap<String, quorix_query::ScriptSpec>,
        sec: &SecurityContext,
    ) -> QuorixResult<()> {
        if script_fields.is_empty() {
            return Ok(());
        }
        for field in quorix_search::sort::script_fields_doc_references(script_fields)? {
            if field.starts_with('_') || field.contains('*') {
                continue;
            }
            let reason = match self.field_or_flat_leaf_type_for_targets_sec(targets, &field, sec) {
                None => format!("No field found for [{field}] in mapping"),
                Some(FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType)
                    if !self.fielddata_enabled_for_targets(targets, &field) =>
                {
                    format!("Fielddata is disabled on [{field}]")
                }
                Some(_) => continue,
            };
            let spec = script_fields
                .values()
                .find(|spec| spec.source.contains(field.as_str()))
                .or_else(|| script_fields.values().next());
            let (source, lang) =
                spec.map_or(("", "painless"), |s| (s.source.as_str(), s.lang.as_str()));
            return Err(quorix_search::quorix_painless::script_failure(
                "runtime error",
                source,
                lang,
                None,
                Some(quorix_common::CausedBy::new(
                    "illegal_argument_exception",
                    reason,
                )),
            ));
        }
        Ok(())
    }

    /// Rejects aggregations over `text` fields without `fielddata: true`.
    pub fn validate_agg_fielddata(
        &self,
        targets: &[String],
        aggs: &quorix_agg::AggTree,
        sec: &SecurityContext,
    ) -> QuorixResult<()> {
        for idx in targets {
            if let Ok(shard) = self.shard(idx) {
                let rules = crate::field_rules::FieldRules::for_index(self, sec, idx);
                let mapping = Self::lock(&shard).metadata.mapping.clone();
                let visible = rules.visible_mapping_cow(&mapping);
                crate::flat_object_aggs::check(&visible, aggs)?;
            }
        }
        let mut fields = Vec::new();
        collect_agg_field_names(aggs, &mut fields);
        if fields.iter().any(|field| field == "_routing") {
            return Err(crate::routing_ops::fielddata_error());
        }
        let mut restricted = Vec::new();
        collect_derived_restricted_aggs(aggs, &mut restricted);
        for (field, agg) in restricted {
            let root = field.split('.').next().unwrap_or(&field);
            for idx in targets {
                let rules = crate::field_rules::FieldRules::for_index(self, sec, idx);
                if !rules.is_allowed(&field) {
                    continue;
                }
                let Ok(shard) = self.shard(idx) else {
                    continue;
                };
                let state = Self::lock(&shard);
                let derived = [field.as_str(), root].iter().any(|name| {
                    state
                        .metadata
                        .mapping
                        .get_field_path(name)
                        .is_some_and(|fm| fm.field_type == FieldType::Derived)
                });
                if !derived {
                    continue;
                }
                let reason = format!(
                    "Field [{field}] of type [derived] is not supported for aggregation [{agg}]"
                );
                return Err(if agg == "geo_distance" {
                    QuorixError::AggregationExecution { reason }
                } else {
                    QuorixError::IllegalArgument { reason }
                });
            }
        }
        let mut global_ordinal_fields = Vec::new();
        collect_global_ordinal_fields(aggs, &mut global_ordinal_fields);
        for field in fields {
            for idx in targets {
                let rules = crate::field_rules::FieldRules::for_index(self, sec, idx);
                if !rules.is_allowed(&field) {
                    continue;
                }
                let Ok(shard) = self.shard(idx) else {
                    continue;
                };
                let state = Self::lock(&shard);
                if let Some(fm) = state.metadata.mapping.get_field_path(&field) {
                    // Global ordinals of a keyword field are kept in field data.
                    let note_field = (fm.field_type == FieldType::Keyword
                        && global_ordinal_fields.contains(&field))
                        || (matches!(
                            fm.field_type,
                            FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType
                        ) && quorix_index::field_params(fm).fielddata);
                    if note_field {
                        drop(state);
                        if let Ok(units) = self.shard_units(idx) {
                            for unit in units {
                                unit.stats.note_fielddata(&field);
                            }
                        } else {
                            shard.stats.note_fielddata(&field);
                        }
                        continue;
                    }
                    if matches!(
                        fm.field_type,
                        FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType
                    ) && !quorix_index::field_params(fm).fielddata
                    {
                        return Err(QuorixError::IllegalArgument {
                            reason: crate::field_query_checks::no_text_fielddata(&field),
                        });
                    }
                    if fm.field_type == FieldType::FlatObject {
                        return Err(flat_object_root_doc_values_error(&field));
                    }
                    if fm.field_type == FieldType::Completion {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "Fielddata is not supported on field [{field}] of type [completion]"
                            ),
                        });
                    }
                    if matches!(
                        fm.field_type,
                        FieldType::RankFeature | FieldType::RankFeatures
                    ) {
                        return Err(rank_feature_fielddata_error(fm.field_type));
                    }
                    break;
                }
            }
        }
        Ok(())
    }

    /// Like [`Self::field_type_for_targets`], and a path below a `flat_object` reads as the
    /// `keyword` leaf it is.
    pub fn field_or_flat_leaf_type_for_targets(
        &self,
        targets: &[String],
        field: &str,
    ) -> Option<FieldType> {
        if let Some(found) = self.field_type_for_targets(targets, field) {
            return Some(found);
        }
        let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
        targets.iter().find_map(|name| {
            let shard = indices.get(name)?.first()?;
            let state = Self::lock(shard);
            quorix_index::is_flat_object_ancestor(&state.metadata.mapping, field)
                .map(|_| FieldType::Keyword)
        })
    }

    /// Whether `fielddata` is enabled on `field` in the first target index that maps it.
    pub(super) fn fielddata_enabled_for_targets(&self, targets: &[String], field: &str) -> bool {
        let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
        targets.iter().any(|name| {
            let Some(shard) = indices.get(name).and_then(|units| units.first()) else {
                return false;
            };
            let state = Self::lock(shard);
            state
                .metadata
                .mapping
                .get_field_path(field)
                .is_some_and(|fm| quorix_index::field_params(fm).fielddata)
        })
    }

    /// Like [`Self::field_or_flat_leaf_type_for_targets`], filtered through each target index's
    /// [`crate::field_rules::FieldRules`] and [`crate::field_rules::VisibleMapping`].
    pub fn field_or_flat_leaf_type_for_targets_sec(
        &self,
        targets: &[String],
        field: &str,
        sec: &SecurityContext,
    ) -> Option<FieldType> {
        if let Some(found) = self.field_type_for_targets_sec(targets, field, sec) {
            return Some(found);
        }
        let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
        targets.iter().find_map(|name| {
            let rules = crate::field_rules::FieldRules::for_index(self, sec, name);
            let shard = indices.get(name)?.first()?;
            let state = Self::lock(shard);
            let visible = rules.visible_mapping(&state.metadata.mapping);
            quorix_index::is_flat_object_ancestor(visible.as_mapping(), field)
                .map(|_| FieldType::Keyword)
        })
    }

    /// Looks up the mapping type of `field` in the first target index where `field` is visible to
    /// `sec`.
    #[must_use]
    pub fn field_type_for_targets_sec(
        &self,
        targets: &[String],
        field: &str,
        sec: &SecurityContext,
    ) -> Option<FieldType> {
        for name in targets {
            let rules = crate::field_rules::FieldRules::for_index(self, sec, name);
            let Ok(meta) = self.index_metadata_from_state(name) else {
                continue;
            };
            let visible = rules.visible_mapping(&meta.mapping);
            if let Some(fm) = visible.as_mapping().get_field_path(field) {
                return Some(fm.field_type);
            }
        }
        None
    }

    /// Looks up the mapping type of `field` in the first target index that maps it.
    #[must_use]
    pub fn field_type_for_targets(&self, targets: &[String], field: &str) -> Option<FieldType> {
        let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
        for name in targets {
            let Some(shard) = indices.get(name).and_then(|units| units.first()) else {
                continue;
            };
            let state = Self::lock(shard);
            if let Some(fm) = state.metadata.mapping.get_field_path(field) {
                return Some(fm.field_type);
            }
        }
        None
    }

    /// Name of the analyzer a search over `field` uses in the first target index that maps it.
    pub(super) fn search_analyzer_for_targets(
        &self,
        targets: &[String],
        field: &str,
    ) -> Option<String> {
        let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
        for name in targets {
            let Some(shard) = indices.get(name).and_then(|units| units.first()) else {
                continue;
            };
            let state = Self::lock(shard);
            if let Some(fm) = state.metadata.mapping.get_field_path(field) {
                return Some(match quorix_index::field_search_analyzer(fm) {
                    Some(search) => search.to_owned(),
                    None => match (&fm.analyzer, fm.field_type) {
                        (Some(analyzer), _) => analyzer.clone(),
                        (None, FieldType::Keyword) => "keyword".to_owned(),
                        (None, _) => "standard".to_owned(),
                    },
                });
            }
        }
        None
    }

    /// Security-scoped variant of [`Self::completion_field_of_index`]: hides fields excluded by
    /// FLS or masked on `index`.
    pub(super) fn completion_field_of_index_sec(
        &self,
        index: &str,
        field: &str,
        sec: &SecurityContext,
    ) -> quorix_search::CompletionFieldLookup {
        let rules = crate::field_rules::FieldRules::for_index(self, sec, index);
        if !rules.is_unmasked(field) {
            return quorix_search::CompletionFieldLookup::Unmapped;
        }
        if let Ok(meta) = self.index_metadata_from_state(index)
            && !rules.is_visible_in_mapping(&meta.mapping, field)
        {
            return quorix_search::CompletionFieldLookup::Unmapped;
        }
        self.completion_field_of_index(index, field)
    }

    /// What `field` is in `index`, with the mapping facts a completion lookup needs.
    pub(super) fn completion_field_of_index(
        &self,
        index: &str,
        field: &str,
    ) -> quorix_search::CompletionFieldLookup {
        use quorix_search::{CompletionFieldInfo, CompletionFieldLookup};
        let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
        let Some(shard) = indices.get(index).and_then(|units| units.first()) else {
            return CompletionFieldLookup::Unmapped;
        };
        let state = Self::lock(shard);
        let Some(fm) = state.metadata.mapping.get_field_path(field) else {
            return CompletionFieldLookup::Unmapped;
        };
        if fm.field_type != FieldType::Completion {
            return CompletionFieldLookup::NotCompletion;
        }
        let analyzer = fm.analyzer.clone().unwrap_or_else(|| "simple".to_owned());
        CompletionFieldLookup::Completion(CompletionFieldInfo {
            contexts: quorix_index::completion_contexts(fm),
            search_analyzer: quorix_index::field_search_analyzer(fm)
                .map_or_else(|| analyzer.clone(), str::to_owned),
            analyzer,
            preserve_separators: quorix_index::completion_preserve_separators(fm),
            preserve_position_increments: quorix_index::completion_preserve_position_increments(fm),
        })
    }
}
