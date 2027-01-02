use super::*;

pub(super) fn ensure_timestamp_field_mapping(mapping: &mut IndexMapping, timestamp_field: &str) {
    if mapping.get_field_path(timestamp_field).is_some() {
        return;
    }
    let parts: Vec<&str> = timestamp_field.split('.').collect();
    if parts.len() == 1 {
        mapping.fields.insert(
            timestamp_field.to_owned(),
            FieldMapping::new(timestamp_field, FieldType::Date),
        );
        return;
    }
    let Some((&leaf, ancestors)) = parts.split_last() else {
        return;
    };
    let mut node = FieldMapping::new(leaf, FieldType::Date);
    for &seg in ancestors.iter().rev() {
        let mut parent = FieldMapping::new(seg, FieldType::Object);
        parent.sub_fields.insert(node.name.clone(), node);
        node = parent;
    }
    mapping.fields.entry(node.name.clone()).or_insert(node);
}

pub(super) fn matches_ds_pattern(name: &str, filter: Option<&str>) -> bool {
    let Some(raw) = filter else {
        return true;
    };
    let raw = raw.trim();
    if raw.is_empty() || raw == "*" || raw == "_all" {
        return true;
    }
    raw.split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .any(|p| wildcard_match(p, name))
}

pub(super) fn validate_data_stream_timestamp(
    canonical: &[u8],
    timestamp_field: &str,
    data_stream: &str,
) -> QuorixResult<()> {
    let mut pool = DocArenaPool::new();
    let parsed = parse_document_dedup(canonical, &mut pool)?;
    let mut current: Option<&ArenaValue<'_>> = None;
    let mut parts = timestamp_field.split('.');
    if let Some(first) = parts.next() {
        current = parsed.root.get(first);
    }
    for seg in parts {
        match current {
            Some(ArenaValue::Object(obj)) => current = obj.get(seg),
            _ => {
                current = None;
                break;
            }
        }
    }
    let valid = match current {
        Some(ArenaValue::Str(s)) => is_valid_timestamp_str(s),
        Some(ArenaValue::Number(n)) => {
            if let Some(v) = n.as_i64() {
                is_valid_timestamp_i64(v)
            } else {
                false
            }
        }
        _ => false,
    };
    if !valid {
        return Err(QuorixError::MapperParsing {
            reason: "failed to parse".to_owned(),
            index: Some(data_stream.to_owned()),
            caused_by: Some(Box::new(quorix_common::CausedBy::new(
                "illegal_argument_exception",
                format!(
                    "documents must contain a single-valued timestamp field '{timestamp_field}' of date type"
                ),
            ))),
        });
    }
    Ok(())
}

pub(crate) fn parse_inline_aliases(
    body: &[u8],
) -> QuorixResult<Option<BTreeMap<String, AliasDefinition>>> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(None);
    }
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(body) else {
        return Ok(None);
    };
    let Some(aliases_obj) = val.get("aliases").and_then(serde_json::Value::as_object) else {
        return Ok(None);
    };
    let mut out = BTreeMap::new();
    for (alias_name, def_val) in aliases_obj {
        let mut def = AliasDefinition::default();
        if let Some(obj) = def_val.as_object() {
            if let Some(f) = obj.get("filter").filter(|v| v.is_object()) {
                def.filter =
                    Some(
                        serde_json::to_string(f).map_err(|err| QuorixError::Internal {
                            reason: format!("failed to serialize alias filter: {err}"),
                            caused_by: None,
                        })?,
                    );
            }
            def.index_routing = obj
                .get("index_routing")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            def.search_routing = obj
                .get("search_routing")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            let routing = obj
                .get("routing")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            if def.index_routing.is_none() {
                def.index_routing = routing.clone();
            }
            if def.search_routing.is_none() {
                def.search_routing = routing;
            }
            def.routing = None;
            def.is_write_index = obj
                .get("is_write_index")
                .and_then(serde_json::Value::as_bool);
            def.is_hidden = obj.get("is_hidden").and_then(serde_json::Value::as_bool);
        }
        out.insert(alias_name.clone(), def);
    }
    Ok(Some(out))
}

/// Converts a mapping-group rejection into the OpenSearch HTTP error surface.
///
/// `total_fields.limit` violations surface as `400 illegal_argument_exception` mentioning the
/// canonical `index.mapping.total_fields.limit` setting name.
/// Fields that the root and the nested objects of one document add to the mapping.
#[derive(Default)]
pub(super) struct DiscoveredFields {
    /// The index mapping with the added fields; `None` while there are none.
    pub(super) mapping: Option<IndexMapping>,
    /// The added fields as one group, so that they are accepted or refused together.
    pub(super) group: Option<DocMappingGroup>,
}

impl DiscoveredFields {
    pub(super) fn add(
        &mut self,
        index: &str,
        metadata: &IndexMetadata,
        group: &DocMappingGroup,
    ) -> QuorixResult<()> {
        let refused = |reason| mapping_rejection_error(index, &reason);
        crate::mapping_limits::check_dynamic(&group.fields, &metadata.settings)?;
        let mapping = self.mapping.get_or_insert_with(|| metadata.mapping.clone());
        let (fields, _, _) = stage_mapping_group(
            group,
            &mapping.fields,
            mapping.total_field_count(),
            metadata.settings.total_fields_limit,
        )
        .map_err(refused)?;
        mapping.fields.extend(fields);

        let mut merged: BTreeMap<String, FieldMapping> = self
            .group
            .take()
            .into_iter()
            .flat_map(|group| group.fields)
            .map(|field| (field.name.clone(), field))
            .collect();
        let (fields, _, _) = stage_mapping_group(group, &merged, 0, usize::MAX).map_err(refused)?;
        merged.extend(fields);
        self.group = Some(DocMappingGroup::new(
            group.doc_group_id,
            merged.into_values().collect(),
        ));
        Ok(())
    }
}

pub(crate) fn mapping_rejection_error(index: &str, reason: &MappingRejectionReason) -> QuorixError {
    match reason {
        MappingRejectionReason::TotalFieldsLimitExceeded {
            limit,
            current,
            attempted,
        } => {
            let _ = (index, current, attempted);
            QuorixError::IllegalArgument {
                reason: format!("Limit of total fields [{limit}] has been exceeded"),
            }
        }
        other => QuorixError::MapperParsing {
            reason: other.to_string(),
            index: Some(index.to_owned()),
            caused_by: None,
        },
    }
}

pub(super) fn prefix_xcontent_parse_error(err: QuorixError) -> QuorixError {
    match err {
        QuorixError::Parsing {
            reason,
            line,
            col,
            caused_by,
        } if !reason.starts_with(crate::sax::parser::XCONTENT_PARSE_PREFIX)
            && !reason.ends_with("in flat_object field value") =>
        {
            QuorixError::Parsing {
                reason: format!("{}{reason}", crate::sax::parser::XCONTENT_PARSE_PREFIX),
                line,
                col,
                caused_by,
            }
        }
        other => other,
    }
}

pub(super) fn normalize_mapping_limit_error(err: QuorixError) -> QuorixError {
    if let QuorixError::MapperParsing {
        ref reason,
        ref index,
        ..
    } = err
        && (reason.contains("limit of total fields") || reason.contains("Limit of nested fields"))
    {
        let _ = index;
        return QuorixError::IllegalArgument {
            reason: reason.replacen("limit of", "Limit of", 1),
        };
    }
    err
}

/// Returns `true` when `key` (canonical dotted setting name) is a static/non-dynamic index
/// setting that cannot be updated on an open index.
pub(super) fn is_non_dynamic_index_setting(key: &str) -> bool {
    crate::index_settings::is_known(key) && !crate::index_settings::is_dynamic(key)
}

/// Validates an OpenSearch index name for creation.
pub fn validate_index_name(name: &str) -> QuorixResult<()> {
    let invalid = |reason: &str| QuorixError::InvalidIndexName {
        index: name.to_owned(),
        reason: format!("Invalid index name [{name}], {reason}"),
    };
    if name.chars().any(|c| {
        matches!(
            c,
            '\\' | '/' | '*' | '?' | '"' | '<' | '>' | '|' | ' ' | ','
        )
    }) {
        return Err(invalid(
            "must not contain the following characters [ , \", *, \\, <, |, ,, >, /, ?]",
        ));
    }
    if name.is_empty() {
        return Err(invalid("must not be empty"));
    }
    if name.contains('#') {
        return Err(invalid("must not contain '#'"));
    }
    if name.contains(':') {
        return Err(invalid("must not contain ':'"));
    }
    if name.starts_with(['_', '-', '+']) {
        return Err(invalid("must not start with '_', '-', or '+'"));
    }
    if name.len() > 255 {
        return Err(invalid(&format!(
            "index name is too long, ({} > 255)",
            name.len()
        )));
    }
    if name == "." || name == ".." {
        return Err(invalid("must not be '.' or '..'"));
    }
    if name.chars().any(|c| c.is_uppercase()) {
        return Err(invalid("must be lowercase"));
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn glob_match(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star, mut mark) = (usize::MAX, 0usize);
    while ti < t.len() {
        if pi < p.len() && p[pi] == b'*' {
            star = pi;
            mark = ti;
            pi += 1;
        } else if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if star != usize::MAX {
            pi = star + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

pub(super) fn validate_alias_filter(filter: Option<&str>) -> QuorixResult<()> {
    if let Some(raw) = filter {
        if raw.trim().is_empty() {
            return Err(QuorixError::Parsing {
                reason: "alias filter must not be empty".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        }
        parse_query_dsl(raw)?;
    }
    Ok(())
}

pub(super) fn validate_alias_map_filters(
    aliases: &BTreeMap<String, AliasDefinition>,
) -> QuorixResult<()> {
    for def in aliases.values() {
        validate_alias_filter(def.filter.as_deref())?;
    }
    Ok(())
}

/// Propagates `doc_values: false` settings from `mapping` into the shard's DWPT pool.
pub(super) fn sync_doc_values_from_mapping(
    shard: &IndexShard,
    mapping: &IndexMapping,
    analysis_version: u32,
) {
    fn walk(
        prefix: &str,
        fields: &BTreeMap<String, FieldMapping>,
        registry: &FieldIdRegistry,
        pool: &DwptPool,
        analysis_version: u32,
    ) {
        for (name, field) in fields {
            let path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            if let Some(field_id) = registry.get(&path) {
                // Shapes keep an internal column that feeds the shape index.
                pool.set_field_doc_values(
                    field_id,
                    field.doc_values
                        || matches!(
                            field.field_type,
                            FieldType::GeoShape | FieldType::XyShape | FieldType::XyPoint
                        ),
                );
                pool.set_field_indexed(field_id, field.indexed);
                pool.set_field_skip_term_dict(field_id, field.field_type == FieldType::Ip);
                pool.set_field_text_options(
                    field_id,
                    &text_field_options_with_subfields(&path, field, registry, analysis_version),
                );
            }
            if field.field_type == FieldType::Completion
                && let Some(comp_fid) =
                    registry.get(&format!("{path}{}", quorix_index::INDEX_COMPLETION_SUFFIX))
            {
                pool.set_field_doc_values(comp_fid, false);
            }
            if !field.sub_fields.is_empty() {
                walk(&path, &field.sub_fields, registry, pool, analysis_version);
            }
        }
    }
    let reg = shard.registry.read().unwrap_or_else(|p| p.into_inner());
    walk("", &mapping.fields, &reg, &shard.pool, analysis_version);
}

pub(super) fn text_field_options_with_subfields(
    path: &str,
    field: &FieldMapping,
    registry: &FieldIdRegistry,
    analysis_version: u32,
) -> quorix_index::TextFieldOptions {
    let mut options = quorix_index::text_field_options(field);
    if field.field_type == FieldType::SearchAsYouType
        && field.indexed
        && analysis_version >= quorix_analysis::CURRENT_ANALYSIS_VERSION
    {
        let max = quorix_index::mapping::field_max_shingle_size(field).clamp(2, 4);
        let shingle_fields = (2..=max)
            .filter_map(|size| Some((size, registry.get(&format!("{path}._{size}gram"))?)))
            .collect();
        if let Some(prefix_fid) =
            registry.get(&format!("{path}{}", quorix_index::INDEX_PREFIX_SUFFIX))
        {
            options.sayt_subfields = Some(quorix_index::SaytSubfieldConfig {
                max_shingle_size: max,
                shingle_fields,
                prefix_field: prefix_fid,
            });
        }
    }
    if field.field_type == FieldType::Text && field.indexed {
        let params = quorix_index::field_params(field);
        if params.index_phrases {
            options.phrase_field =
                registry.get(&format!("{path}{}", quorix_index::FAST_PHRASE_SUFFIX));
        }
        if let Some(cfg) = params.index_prefixes
            && let Some(prefix_fid) =
                registry.get(&format!("{path}{}", quorix_index::INDEX_PREFIX_SUFFIX))
        {
            options.prefix_field = Some((
                prefix_fid,
                u32::try_from(cfg.min_chars.max(1)).unwrap_or(1),
                u32::try_from(cfg.max_chars.max(1)).unwrap_or(1),
            ));
        }
    }
    options
}

pub(super) fn extract_translog_settings(
    body: &[u8],
    extra: &mut BTreeMap<String, String>,
) -> QuorixResult<()> {
    #[derive(serde::Deserialize, Default)]
    struct TranslogBlock {
        durability: Option<String>,
    }
    #[derive(serde::Deserialize, Default)]
    struct IndexBlock {
        translog: Option<TranslogBlock>,
        #[serde(rename = "index.translog.durability", alias = "translog.durability")]
        durability: Option<String>,
    }
    #[derive(serde::Deserialize, Default)]
    struct SettingsBlock {
        translog: Option<TranslogBlock>,
        #[serde(rename = "index.translog.durability", alias = "translog.durability")]
        durability: Option<String>,
        index: Option<IndexBlock>,
    }
    #[derive(serde::Deserialize, Default)]
    struct Body {
        settings: Option<SettingsBlock>,
    }
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(());
    }
    let parsed: Body = serde_json::from_slice(body).map_err(|err| QuorixError::Parsing {
        reason: format!("failed to parse create-index translog settings: {err}"),
        line: None,
        col: None,
        caused_by: None,
    })?;
    let Some(settings) = parsed.settings else {
        return Ok(());
    };
    let mut requested: Option<String> = None;
    if let Some(value) = settings.durability {
        requested = Some(value);
    }
    if let Some(block) = settings.translog
        && let Some(value) = block.durability
    {
        requested = Some(value);
    }
    if let Some(index) = settings.index {
        if let Some(value) = index.durability {
            requested = Some(value);
        }
        if let Some(block) = index.translog
            && let Some(value) = block.durability
        {
            requested = Some(value);
        }
    }
    if let Some(raw) = requested {
        let durability = raw.trim().to_ascii_lowercase();
        if durability != "request" && durability != "async" {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "invalid index.translog.durability [{raw}]: expected [request] or [async]"
                ),
            });
        }
        extra.insert("index.translog.durability".to_owned(), durability);
    }
    Ok(())
}

pub(super) fn is_known_create_setting(short: &str) -> bool {
    crate::index_settings::is_known(short)
}

pub(super) fn validate_create_settings_keys(body: &[u8]) -> QuorixResult<()> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(());
    }
    quorix_index::mapping::schema::check_json_depth(
        None,
        body,
        quorix_index::mapping::schema::MAX_MAPPING_JSON_DEPTH,
    )?;
    let root: serde_json::Value = quorix_index::mapping::schema::deserialize_mapping_json(body)
        .map_err(|err| QuorixError::Parsing {
            reason: format!("failed to parse create-index settings: {err}"),
            line: None,
            col: None,
            caused_by: None,
        })?;
    let Some(settings) = root.get("settings").and_then(serde_json::Value::as_object) else {
        return Ok(());
    };
    fn collect_keys(
        prefix: &str,
        obj: &serde_json::Map<String, serde_json::Value>,
        out: &mut Vec<String>,
    ) {
        for (key, value) in obj {
            let full = if prefix.is_empty() {
                key.clone()
            } else {
                format!("{prefix}.{key}")
            };
            match value.as_object() {
                Some(child) if !child.is_empty() => collect_keys(&full, child, out),
                // An empty group sets nothing.
                Some(_) => {}
                None => out.push(full),
            }
        }
    }
    let mut keys = Vec::new();
    collect_keys("", settings, &mut keys);
    for raw in keys {
        crate::index_settings::reject_unsupported_setting(&raw)?;
        let short = raw.strip_prefix("index.").unwrap_or(&raw);
        if !is_known_create_setting(short) {
            return Err(crate::index_settings::unknown_setting(&raw));
        }
    }
    Ok(())
}

pub(super) fn index_created_at_ms(meta: &IndexMetadata) -> Option<i64> {
    meta.settings
        .extra
        .get("index.creation_date")?
        .parse::<i64>()
        .ok()
}

pub(super) fn age_since_ms(created_at_ms: i64, now_ms: i64) -> u64 {
    u64::try_from(now_ms.saturating_sub(created_at_ms).max(0)).unwrap_or(0)
}

pub(super) fn parse_create_settings(
    body: &[u8],
    default_replicas: u32,
) -> QuorixResult<IndexSettings> {
    parse_create_settings_mode(
        body,
        default_replicas,
        true,
        crate::stats_counters::now_epoch_ms(),
    )
}

pub(super) fn parse_create_settings_at(
    body: &[u8],
    default_replicas: u32,
    default_creation_date_ms: u64,
) -> QuorixResult<IndexSettings> {
    parse_create_settings_mode(body, default_replicas, true, default_creation_date_ms)
}

pub(super) fn parse_create_settings_lenient_at(
    body: &[u8],
    default_replicas: u32,
    default_creation_date_ms: u64,
) -> QuorixResult<IndexSettings> {
    parse_create_settings_mode(body, default_replicas, false, default_creation_date_ms)
}

pub(super) fn parse_create_settings_mode(
    body: &[u8],
    default_replicas: u32,
    strict: bool,
    default_creation_date_ms: u64,
) -> QuorixResult<IndexSettings> {
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Count {
        Num(u32),
        Text(String),
    }
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Flag {
        Bool(bool),
        Text(String),
    }
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Scalar {
        Num(i64),
        Text(String),
    }
    #[derive(serde::Deserialize, Default)]
    struct BlocksBlock {
        #[serde(default)]
        read: Option<Flag>,
        #[serde(default)]
        write: Option<Flag>,
        #[serde(default)]
        read_only: Option<Flag>,
        #[serde(default)]
        read_only_allow_delete: Option<Flag>,
        #[serde(default)]
        metadata: Option<Flag>,
    }

    #[derive(serde::Deserialize, Default)]
    struct LimitBlock {
        #[serde(default)]
        limit: Option<Count>,
    }
    #[derive(serde::Deserialize, Default)]
    struct MappingSettingsBlock {
        #[serde(default)]
        total_fields: Option<LimitBlock>,
        #[serde(default)]
        depth: Option<LimitBlock>,
        #[serde(default)]
        ignore_malformed: Option<Flag>,
        #[serde(default)]
        coerce: Option<Flag>,
    }
    #[derive(serde::Deserialize, Default)]
    struct SettingsBlock {
        #[serde(default, alias = "index.number_of_shards")]
        number_of_shards: Option<Count>,
        #[serde(default, alias = "index.number_of_replicas")]
        number_of_replicas: Option<Count>,
        #[serde(
            default,
            alias = "index.mapping.total_fields.limit",
            alias = "mapping.total_fields.limit"
        )]
        total_fields_limit: Option<Count>,
        #[serde(
            default,
            alias = "index.mapping.depth.limit",
            alias = "mapping.depth.limit"
        )]
        mapping_depth_limit: Option<Count>,
        #[serde(
            default,
            alias = "index.mapping.ignore_malformed",
            alias = "mapping.ignore_malformed"
        )]
        ignore_malformed: Option<Flag>,
        #[serde(default, alias = "index.mapping.coerce", alias = "mapping.coerce")]
        coerce: Option<Flag>,
        #[serde(default)]
        mapping: Option<MappingSettingsBlock>,
        #[serde(default, alias = "index.refresh_interval")]
        refresh_interval: Option<Scalar>,
        #[serde(default, alias = "index.search.idle.after")]
        search_idle_after: Option<Scalar>,
        #[serde(default, alias = "index.gc_deletes")]
        gc_deletes: Option<Scalar>,
        #[serde(default)]
        search: Option<serde_json::Value>,
        #[serde(default, alias = "index.blocks.read")]
        blocks_read: Option<Flag>,
        #[serde(default, alias = "index.blocks.write")]
        blocks_write: Option<Flag>,
        #[serde(default, alias = "index.blocks.read_only")]
        blocks_read_only: Option<Flag>,
        #[serde(default, alias = "index.blocks.read_only_allow_delete")]
        blocks_read_only_allow_delete: Option<Flag>,
        #[serde(default, alias = "index.blocks.metadata")]
        blocks_metadata: Option<Flag>,
        #[serde(default)]
        blocks: Option<BlocksBlock>,
        #[serde(default)]
        analysis: Option<serde_json::Value>,
        #[serde(default)]
        index: Option<Box<SettingsBlock>>,
        /// Settings given as flat dotted keys, such as `index.analysis.analyzer.default.type`.
        #[serde(flatten)]
        flat: std::collections::BTreeMap<String, serde_json::Value>,
    }
    /// The analysis settings of a block: the nested object plus flat `analysis.*` keys.
    fn analysis_of(b: &SettingsBlock) -> Option<serde_json::Value> {
        let mut root = match b.analysis.as_ref() {
            Some(serde_json::Value::Object(map)) => map.clone(),
            _ => serde_json::Map::new(),
        };
        let mut any = !root.is_empty();
        for (key, value) in &b.flat {
            let Some(path) = key
                .strip_prefix("index.analysis.")
                .or_else(|| key.strip_prefix("analysis."))
            else {
                continue;
            };
            let mut cur = &mut root;
            let mut parts = path.split('.').peekable();
            while let Some(part) = parts.next() {
                if parts.peek().is_none() {
                    cur.insert(part.to_owned(), value.clone());
                    any = true;
                } else {
                    let entry = cur
                        .entry(part.to_owned())
                        .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
                    if !entry.is_object() {
                        *entry = serde_json::Value::Object(serde_json::Map::new());
                    }
                    let Some(next) = entry.as_object_mut() else {
                        break;
                    };
                    cur = next;
                }
            }
        }
        any.then_some(serde_json::Value::Object(root))
    }
    #[derive(serde::Deserialize, Default)]
    struct Body {
        #[serde(default)]
        settings: Option<SettingsBlock>,
    }
    fn as_u32(v: &Count) -> Option<u32> {
        match v {
            Count::Num(n) => Some(*n),
            Count::Text(s) => s.parse().ok(),
        }
    }
    fn as_bool(v: &Flag) -> Option<bool> {
        match v {
            Flag::Bool(b) => Some(*b),
            Flag::Text(s) => s.parse().ok(),
        }
    }
    let mut shards = 1u32;
    let mut replicas = default_replicas;
    let mut total_fields_limit: Option<usize> = None;
    let mut mapping_depth_limit: Option<usize> = None;
    let mut ignore_malformed: Option<bool> = None;
    let mut coerce: Option<bool> = None;
    let mut refresh_interval_ms: Option<u64> = None;
    let mut extra: BTreeMap<String, String> = BTreeMap::new();
    let mut flat_analysis: Option<serde_json::Value> = None;
    if !body.iter().all(u8::is_ascii_whitespace) {
        if strict {
            // Validate keys and values before typed deserialization so invalid scalars return
            // OpenSearch's setting error instead of a serde variant mismatch.
            validate_create_settings_keys(body)?;
        }
        quorix_index::mapping::schema::check_json_depth(
            None,
            body,
            quorix_index::mapping::schema::MAX_MAPPING_JSON_DEPTH,
        )?;
        if let Ok(root) =
            quorix_index::mapping::schema::deserialize_mapping_json::<serde_json::Value>(body)
            && let Some(settings) = root.get("settings").and_then(serde_json::Value::as_object)
        {
            if strict {
                crate::index_settings::store_create_settings(settings, &mut extra)?;
            } else {
                crate::index_settings::store_create_settings_lenient(settings, &mut extra);
            }
            if let Some(flat) = crate::analysis_flat::expand_flat_analysis(settings) {
                flat_analysis = Some(flat);
            }
        }
        let parsed: Body =
            quorix_index::mapping::schema::deserialize_mapping_json(body).map_err(|err| {
                let msg = err.to_string();
                if msg.contains("invalid value")
                    || msg.contains("invalid type")
                    || msg.contains("data did not match any variant")
                {
                    QuorixError::IllegalArgument {
                        reason: format!("failed to parse create-index settings: {msg}"),
                    }
                } else {
                    QuorixError::Parsing {
                        reason: format!("failed to parse create-index settings: {msg}"),
                        line: None,
                        col: None,
                        caused_by: None,
                    }
                }
            })?;
        if let Some(block) = parsed.settings {
            let mut blocks = vec![&block];
            if let Some(inner) = block.index.as_deref() {
                blocks.push(inner);
            }
            for b in blocks {
                if let Some(n) = b.number_of_shards.as_ref().and_then(as_u32) {
                    shards = n;
                }
                if let Some(n) = b.number_of_replicas.as_ref().and_then(as_u32) {
                    replicas = n;
                }
                if let Some(n) = b.total_fields_limit.as_ref().and_then(as_u32) {
                    total_fields_limit = Some(n as usize);
                }
                if let Some(n) = b.mapping_depth_limit.as_ref().and_then(as_u32) {
                    mapping_depth_limit = Some(n as usize);
                }
                if let Some(flag) = b.ignore_malformed.as_ref().and_then(as_bool) {
                    ignore_malformed = Some(flag);
                }
                if let Some(flag) = b.coerce.as_ref().and_then(as_bool) {
                    coerce = Some(flag);
                }
                if let Some(raw) = b.refresh_interval.as_ref() {
                    let text = match raw {
                        Scalar::Num(n) => n.to_string(),
                        Scalar::Text(s) => s.clone(),
                    };
                    if strict {
                        refresh_interval_ms = Some(parse_refresh_interval_setting(&text)?);
                    } else if let Some(ms) = parse_refresh_interval_legacy(&text) {
                        refresh_interval_ms = Some(ms);
                    }
                }
                let idle_after = b
                    .search_idle_after
                    .as_ref()
                    .map(|raw| match raw {
                        Scalar::Num(n) => n.to_string(),
                        Scalar::Text(s) => s.clone(),
                    })
                    .or_else(|| {
                        let after = b.search.as_ref()?.get("idle")?.get("after")?;
                        Some(
                            after
                                .as_str()
                                .map_or_else(|| after.to_string(), str::to_owned),
                        )
                    });
                if let Some(text) = idle_after {
                    if strict {
                        parse_time_value_ms("index.search.idle.after", &text)?;
                    }
                    extra.insert("index.search.idle.after".to_owned(), text);
                }
                if let Some(raw) = b.gc_deletes.as_ref() {
                    let text = match raw {
                        Scalar::Num(n) => n.to_string(),
                        Scalar::Text(s) => s.clone(),
                    };
                    if strict {
                        parse_gc_deletes_ms(&text)?;
                    }
                    extra.insert("index.gc_deletes".to_owned(), text);
                }
                for (name, flag) in [
                    ("read", b.blocks_read.as_ref()),
                    ("write", b.blocks_write.as_ref()),
                    ("read_only", b.blocks_read_only.as_ref()),
                    (
                        "read_only_allow_delete",
                        b.blocks_read_only_allow_delete.as_ref(),
                    ),
                    ("metadata", b.blocks_metadata.as_ref()),
                ] {
                    if let Some(flag) = flag.and_then(as_bool) {
                        extra.insert(format!("index.blocks.{name}"), flag.to_string());
                    }
                }
                if let Some(blocks) = b.blocks.as_ref() {
                    for (name, flag) in [
                        ("read", blocks.read.as_ref()),
                        ("write", blocks.write.as_ref()),
                        ("read_only", blocks.read_only.as_ref()),
                        (
                            "read_only_allow_delete",
                            blocks.read_only_allow_delete.as_ref(),
                        ),
                        ("metadata", blocks.metadata.as_ref()),
                    ] {
                        if let Some(flag) = flag.and_then(as_bool) {
                            extra.insert(format!("index.blocks.{name}"), flag.to_string());
                        }
                    }
                }
                if let Some(serde_json::Value::Object(analysis)) = analysis_of(b).as_ref() {
                    if let Ok(serialized) =
                        serde_json::to_string(&serde_json::Value::Object(analysis.clone()))
                    {
                        extra.insert("__quorix_analysis".to_owned(), serialized);
                    }
                    if let Some(normalizers) = analysis
                        .get("normalizer")
                        .and_then(serde_json::Value::as_object)
                    {
                        for (name, def) in normalizers {
                            let filters = match def.get("filter") {
                                Some(serde_json::Value::String(s)) => s.clone(),
                                Some(serde_json::Value::Array(items)) => items
                                    .iter()
                                    .filter_map(serde_json::Value::as_str)
                                    .collect::<Vec<_>>()
                                    .join(","),
                                _ => String::new(),
                            };
                            extra.insert(format!("__quorix_normalizer.{name}"), filters);
                        }
                    }
                }
                if let Some(m) = b.mapping.as_ref() {
                    if let Some(n) = m
                        .total_fields
                        .as_ref()
                        .and_then(|tf| tf.limit.as_ref())
                        .and_then(as_u32)
                    {
                        total_fields_limit = Some(n as usize);
                    }
                    if let Some(n) = m
                        .depth
                        .as_ref()
                        .and_then(|d| d.limit.as_ref())
                        .and_then(as_u32)
                    {
                        mapping_depth_limit = Some(n as usize);
                    }
                    if let Some(flag) = m.ignore_malformed.as_ref().and_then(as_bool) {
                        ignore_malformed = Some(flag);
                    }
                    if let Some(flag) = m.coerce.as_ref().and_then(as_bool) {
                        coerce = Some(flag);
                    }
                }
            }
        }
    }
    if let Some(flat) = flat_analysis {
        let mut base = extra
            .get("__quorix_analysis")
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok())
            .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new()));
        crate::analysis_flat::merge_json(&mut base, flat);
        if let Ok(serialized) = serde_json::to_string(&base) {
            extra.insert("__quorix_analysis".to_owned(), serialized);
        }
    }
    let mut settings = IndexSettings::new(shards, replicas);
    if let Some(limit) = total_fields_limit {
        settings.total_fields_limit = limit;
    }
    if let Some(depth_limit) = mapping_depth_limit {
        settings.mapping_depth_limit = depth_limit;
    }
    if let Some(flag) = ignore_malformed {
        settings.ignore_malformed = flag;
    }
    if let Some(flag) = coerce {
        settings.coerce = flag;
    }
    if let Some(ms) = refresh_interval_ms {
        settings.refresh_interval_ms = ms;
        settings.extra.insert(
            "__quorix_refresh_interval_explicit".to_owned(),
            "true".to_owned(),
        );
    }
    crate::index_settings::validate_analysis_limits(&extra)?;
    let routing_shards = match extra.get("index.number_of_routing_shards") {
        Some(raw) => raw
            .trim()
            .parse::<u32>()
            .map_err(|_| QuorixError::IllegalArgument {
                reason: format!(
                    "Failed to parse value [{raw}] for setting [index.number_of_routing_shards]"
                ),
            })?,
        None => default_routing_shards(shards),
    };
    if routing_shards < shards {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "index.number_of_routing_shards [{routing_shards}] must be >= index.number_of_shards [{shards}]"
            ),
        });
    }
    if routing_shards != shards && !routing_shards.is_multiple_of(shards) {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "the number of source shards [{shards}] must be a factor of [{routing_shards}]"
            ),
        });
    }
    settings.routing_num_shards = routing_shards;
    settings.routing_factor = routing_shards / shards.max(1);
    settings.extra.extend(extra);
    settings.extra.extend(collect_similarity_settings(body));
    settings
        .extra
        .entry("index.creation_date".to_owned())
        .or_insert_with(|| default_creation_date_ms.to_string());
    quorix_index::validate_similarity_settings(&settings.extra)?;
    settings.validate()?;
    Ok(settings)
}

/// The routing shards of a new index: the largest `shards * 2^n` up to 1024, at least one split.
pub(crate) fn default_routing_shards(shards: u32) -> u32 {
    let shards = shards.max(1);
    let log2_shards = 32 - (shards - 1).leading_zeros();
    let splits = 10u32.saturating_sub(log2_shards).max(1);
    shards.saturating_mul(1u32 << splits.min(20))
}

/// Collects the `index.similarity.<name>.<key>` entries of a create-index body as flat settings.
pub(super) fn collect_similarity_settings(body: &[u8]) -> BTreeMap<String, String> {
    fn walk(prefix: &str, value: &serde_json::Value, out: &mut BTreeMap<String, String>) {
        match value {
            serde_json::Value::Object(map) => {
                for (key, child) in map {
                    let full = if prefix.is_empty() {
                        key.clone()
                    } else {
                        format!("{prefix}.{key}")
                    };
                    walk(&full, child, out);
                }
            }
            serde_json::Value::String(text) => {
                out.insert(prefix.to_owned(), text.clone());
            }
            serde_json::Value::Null => {}
            other => {
                out.insert(prefix.to_owned(), other.to_string());
            }
        }
    }
    let mut out = BTreeMap::new();
    if let Ok(root) = serde_json::from_slice::<serde_json::Value>(body)
        && let Some(settings) = root.get("settings")
    {
        let mut flat = BTreeMap::new();
        walk("", settings, &mut flat);
        for (key, value) in flat {
            let full = if key.starts_with("index.") {
                key
            } else {
                format!("index.{key}")
            };
            if full.starts_with("index.similarity.") {
                out.insert(full, value);
            }
        }
    }
    out
}
