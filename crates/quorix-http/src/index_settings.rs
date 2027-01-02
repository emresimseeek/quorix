//! Index settings of OpenSearch: which keys exist, which of them can be changed on an open
//! index, how their values are checked, and the limits an index applies to searches.

use std::collections::BTreeMap;

use quorix_common::{FieldMapping, FieldType, IndexMapping, QuorixError, QuorixResult};
use quorix_index::{
    IndexSortMissing, IndexSortMode, IndexSortOrder, IndexSortPlan, IndexSortSpec,
    SegmentIndexSortField,
};

/// Every index setting OpenSearch registers, with whether an open index accepts an update.
const KNOWN: &[(&str, bool)] = &[
    ("index.aggregation.streaming.min_segment_size", true),
    ("index.allocation.max_retries", true),
    ("index.analyze.max_token_count", true),
    ("index.append_only.enabled", false),
    ("index.auto_expand_replicas", true),
    ("index.auto_expand_search_replicas", true),
    ("index.auto_force_merge.enabled", true),
    ("index.blocks.metadata", true),
    ("index.blocks.read", true),
    ("index.blocks.read_only", true),
    ("index.blocks.read_only_allow_delete", true),
    ("index.blocks.search_only", true),
    ("index.blocks.write", true),
    ("index.bulk.adaptive_shard_selection.enabled", true),
    ("index.check_pending_flush.enabled", false),
    ("index.codec", false),
    ("index.codec.compression_level", false),
    ("index.composite_index", false),
    (
        "index.composite_index.star_tree.default.max_leaf_docs",
        false,
    ),
    (
        "index.composite_index.star_tree.field.default.date_intervals",
        false,
    ),
    (
        "index.composite_index.star_tree.field.default.metrics",
        false,
    ),
    (
        "index.composite_index.star_tree.field.max_base_metrics",
        false,
    ),
    (
        "index.composite_index.star_tree.field.max_date_intervals",
        false,
    ),
    (
        "index.composite_index.star_tree.field.max_dimensions",
        false,
    ),
    ("index.composite_index.star_tree.max_fields", false),
    ("index.composite_store.type", false),
    ("index.compound_format", true),
    ("index.context.created_version", false),
    ("index.context.current_version", false),
    ("index.context_aware.enabled", false),
    (
        "index.context_aware.max_retry_on_lookup_map_acquisition_exception",
        true,
    ),
    ("index.creation_date", false),
    ("index.data_path", false),
    ("index.default_pipeline", true),
    ("index.derived_source.enabled", false),
    ("index.derived_source.translog.enabled", true),
    ("index.final_pipeline", true),
    ("index.flush_after_merge", true),
    ("index.force_memory_term_dictionary", false),
    ("index.format", false),
    ("index.gc_deletes", true),
    ("index.hidden", true),
    ("index.highlight.max_analyzed_offset", true),
    ("index.history.uuid", false),
    ("index.indexing.slowlog.level", true),
    ("index.indexing.slowlog.reformat", true),
    ("index.indexing.slowlog.source", true),
    ("index.indexing.slowlog.threshold.index.debug", true),
    ("index.indexing.slowlog.threshold.index.info", true),
    ("index.indexing.slowlog.threshold.index.trace", true),
    ("index.indexing.slowlog.threshold.index.warn", true),
    ("index.load_fixed_bitset_filters_eagerly", false),
    ("index.mapper.dynamic", true),
    ("index.mapping.coerce", false),
    ("index.mapping.depth.limit", true),
    ("index.mapping.dynamic_properties.lucene_field.limit", true),
    ("index.mapping.field_name_length.limit", true),
    ("index.mapping.ignore_malformed", false),
    ("index.mapping.nested_fields.limit", true),
    ("index.mapping.nested_objects.limit", true),
    ("index.mapping.total_fields.limit", true),
    ("index.max_adjacency_matrix_filters", true),
    ("index.max_docvalue_fields_search", true),
    ("index.max_inner_result_window", true),
    ("index.max_ngram_diff", true),
    ("index.max_refresh_listeners", true),
    ("index.max_regex_length", true),
    ("index.max_rescore_window", true),
    ("index.max_result_window", true),
    ("index.max_script_fields", true),
    ("index.max_shingle_diff", true),
    ("index.max_slices_per_pit", true),
    ("index.max_slices_per_scroll", true),
    ("index.max_terms_count", true),
    ("index.merge.log_byte_size_policy.max_merge_segment", true),
    (
        "index.merge.log_byte_size_policy.max_merge_segment_forced_merge",
        true,
    ),
    ("index.merge.log_byte_size_policy.max_merged_docs", true),
    ("index.merge.log_byte_size_policy.merge_factor", true),
    ("index.merge.log_byte_size_policy.min_merge", true),
    ("index.merge.log_byte_size_policy.no_cfs_ratio", true),
    ("index.merge.policy", false),
    ("index.merge.policy.deletes_pct_allowed", true),
    ("index.merge.policy.expunge_deletes_allowed", true),
    ("index.merge.policy.floor_segment", true),
    ("index.merge.policy.max_merge_at_once", true),
    ("index.merge.policy.max_merged_segment", true),
    ("index.merge.policy.reclaim_deletes_weight", true),
    ("index.merge.policy.segments_per_tier", true),
    ("index.merge.scheduler.auto_throttle", true),
    ("index.merge.scheduler.max_force_merge_mb_per_sec", true),
    ("index.merge.scheduler.max_merge_count", true),
    ("index.merge.scheduler.max_thread_count", true),
    ("index.merge_on_flush.enabled", true),
    ("index.merge_on_flush.max_full_flush_merge_wait_time", true),
    ("index.merge_on_flush.policy", true),
    ("index.number_of_replicas", true),
    ("index.number_of_routing_shards", false),
    ("index.number_of_search_replicas", true),
    ("index.number_of_shards", false),
    ("index.number_of_virtual_shards", false),
    ("index.optimize_auto_generated_id", true),
    ("index.optimize_doc_id_lookup.fuzzy_set.enabled", true),
    (
        "index.optimize_doc_id_lookup.fuzzy_set.false_positive_probability",
        true,
    ),
    ("index.periodic_flush_interval", false),
    ("index.pluggable.dataformat", false),
    ("index.pluggable.dataformat.enabled", false),
    ("index.priority", true),
    ("index.queries.cache.enabled", false),
    ("index.queries.cache.everything", false),
    ("index.query.default_field", true),
    ("index.query.derived_field.enabled", true),
    ("index.query.max_nested_depth", true),
    ("index.query.parse.allow_unmapped_fields", false),
    ("index.percolator.map_unmapped_fields_as_text", false),
    ("index.query_string.lenient", false),
    ("index.read_only", true),
    ("index.read_only_allow_delete", true),
    ("index.recovery.file_based_threshold", false),
    ("index.recovery.type", false),
    ("index.refresh_interval", true),
    ("index.remote_store.auto_restore.enabled", true),
    ("index.remote_store.enabled", false),
    ("index.remote_store.fencing.enabled", true),
    (
        "index.remote_store.flush_on_uncommitted_segments.threshold_size",
        true,
    ),
    ("index.remote_store.segment.path_prefix", false),
    ("index.remote_store.segment.repository", false),
    ("index.remote_store.translog.buffer_interval", true),
    ("index.remote_store.translog.keep_extra_gen", true),
    ("index.remote_store.translog.repository", false),
    ("index.replication.type", false),
    ("index.requests.cache.enable", true),
    ("index.routing.allocation.enable", true),
    ("index.routing.allocation.initial_recovery._id", false),
    (
        "index.routing.allocation.total_primary_shards_per_node",
        true,
    ),
    (
        "index.routing.allocation.total_remote_capable_primary_shards_per_node",
        true,
    ),
    (
        "index.routing.allocation.total_remote_capable_shards_per_node",
        true,
    ),
    ("index.routing.allocation.total_shards_per_node", true),
    ("index.routing.rebalance.enable", true),
    ("index.routing_partition_size", false),
    ("index.knn", false),
    ("index.search.concurrent.max_slice_count", true),
    ("index.search.concurrent_segment_search.enabled", true),
    ("index.search.concurrent_segment_search.mode", true),
    (
        "index.search.concurrent_segment_search.partition_min_segment_size",
        true,
    ),
    (
        "index.search.concurrent_segment_search.partition_strategy",
        true,
    ),
    ("index.search.default_pipeline", true),
    ("index.search.idle.after", true),
    ("index.search.slowlog.level", true),
    ("index.search.slowlog.threshold.fetch.debug", true),
    ("index.search.slowlog.threshold.fetch.info", true),
    ("index.search.slowlog.threshold.fetch.trace", true),
    ("index.search.slowlog.threshold.fetch.warn", true),
    ("index.search.slowlog.threshold.query.debug", true),
    ("index.search.slowlog.threshold.query.info", true),
    ("index.search.slowlog.threshold.query.trace", true),
    ("index.search.slowlog.threshold.query.warn", true),
    ("index.search.star_tree_index.enabled", true),
    ("index.search.throttled", true),
    ("index.searchable_snapshot.index.id", false),
    ("index.searchable_snapshot.repository", false),
    ("index.searchable_snapshot.shard_path_type", false),
    ("index.searchable_snapshot.snapshot_id.name", false),
    ("index.searchable_snapshot.snapshot_id.uuid", false),
    (
        "index.segment_replication.publish_referenced_segments_interval",
        true,
    ),
    ("index.shard.check_on_startup", false),
    ("index.soft_deletes.enabled", false),
    ("index.soft_deletes.retention.operations", true),
    ("index.soft_deletes.retention_lease.period", true),
    ("index.sort.field", false),
    ("index.sort.missing", false),
    ("index.sort.mode", false),
    ("index.sort.order", false),
    ("index.sparse", false),
    ("index.store.data_locality", false),
    ("index.store.factory", false),
    ("index.store.fs.fs_lock", false),
    ("index.store.hybrid.nio.extensions", false),
    ("index.store.preload", false),
    ("index.store.stats_refresh_interval", false),
    ("index.store.type", false),
    ("index.tiering.state", false),
    ("index.translog.batch_append.enabled", true),
    ("index.translog.batch_append.max_operations", true),
    ("index.translog.batch_append.max_size", true),
    ("index.translog.durability", true),
    ("index.translog.flush_threshold_size", true),
    ("index.translog.generation_threshold_size", true),
    ("index.translog.read_forward", false),
    ("index.translog.retention.age", true),
    ("index.translog.retention.size", true),
    ("index.translog.retention.total_files", false),
    ("index.translog.sync_interval", true),
    ("index.unassigned.node_left.delayed_timeout", true),
    ("index.unreferenced_file_cleanup.enabled", true),
    ("index.use_compound_file", false),
    ("index.uuid", false),
    ("index.verified_before_close", false),
    ("index.version.created", false),
    ("index.version.upgraded", false),
    ("index.warm", false),
    ("index.warmer.enabled", true),
    ("index.write.wait_for_active_shards", true),
];

/// Settings of bundled features and groups whose keys are open: prefix and whether an update of
/// an open index is accepted.
const FAMILIES: &[(&str, bool)] = &[
    ("index.analysis.", false),
    ("index.similarity.", false),
    ("index.routing.allocation.include.", true),
    ("index.routing.allocation.exclude.", true),
    ("index.routing.allocation.require.", true),
    ("index.routing.allocation.initial_recovery.", false),
    ("index.resize.source.", false),
    ("index.shrink.source.", false),
    ("index.version.", false),
    ("index.knn", true),
    ("index.plugins.", true),
    ("index.opendistro.", true),
    ("index.tiering.", true),
];

/// Settings that OpenSearch keeps private; they are accepted when an index is created from a
/// snapshot or a template, but cannot be updated.
const PRIVATE: &[&str] = &[
    "index.uuid",
    "index.creation_date",
    "index.creation_date_string",
    "index.history.uuid",
    "index.version.created",
    "index.version.created_string",
    "index.version.upgraded",
    "index.version.upgraded_string",
    "index.merge.enabled",
];

/// Settings that cannot be changed on an index, closed or not.
const FINAL: &[&str] = &[
    "index.number_of_shards",
    "index.number_of_virtual_shards",
    "index.number_of_routing_shards",
    "index.routing_partition_size",
    "index.replication.type",
    "index.append_only.enabled",
    "index.remote_store.enabled",
    "index.sort.field",
    "index.sort.order",
    "index.sort.mode",
    "index.sort.missing",
];

/// Settings whose value is a list.
const LISTS: &[&str] = &[
    "index.sort.field",
    "index.sort.order",
    "index.sort.mode",
    "index.sort.missing",
    "index.query.default_field",
];

/// Settings kept in the index settings as given; the rest are handled where they are parsed.
const STORED: &[&str] = &[
    "index.hidden",
    "index.number_of_routing_shards",
    "index.max_result_window",
    "index.max_inner_result_window",
    "index.max_rescore_window",
    "index.max_script_fields",
    "index.max_docvalue_fields_search",
    "index.max_ngram_diff",
    "index.max_shingle_diff",
    "index.max_terms_count",
    "index.max_regex_length",
    "index.max_adjacency_matrix_filters",
    "index.highlight.max_analyzed_offset",
    "index.analyze.max_token_count",
    "index.mapping.field_name_length.limit",
    "index.append_only.enabled",
    "index.bulk.adaptive_shard_selection.enabled",
    "index.mapping.nested_fields.limit",
    "index.mapping.nested_objects.limit",
    "index.query.max_nested_depth",
    "index.max_slices_per_scroll",
    "index.max_slices_per_pit",
    "index.max_refresh_listeners",
    "index.query.default_field",
    "index.routing_partition_size",
    "index.sort.field",
    "index.sort.order",
    "index.sort.mode",
    "index.sort.missing",
];

/// Default of `index.max_inner_result_window`.
pub(crate) const DEFAULT_MAX_INNER_RESULT_WINDOW: usize = 100;
/// Default of `index.max_script_fields`.
pub(crate) const DEFAULT_MAX_SCRIPT_FIELDS: usize = 32;
/// Default of `index.max_docvalue_fields_search`.
pub(crate) const DEFAULT_MAX_DOCVALUE_FIELDS: usize = 100;
/// Default of `index.max_ngram_diff`.
pub(crate) const DEFAULT_MAX_NGRAM_DIFF: usize = 1;
/// Default of `index.max_shingle_diff`.
pub(crate) const DEFAULT_MAX_SHINGLE_DIFF: usize = 3;
/// Default of `index.max_terms_count`.
pub(crate) const DEFAULT_MAX_TERMS_COUNT: usize = 65_536;
/// Default of `index.max_regex_length`.
pub(crate) const DEFAULT_MAX_REGEX_LENGTH: usize = 1_000;
/// Default of `index.max_adjacency_matrix_filters`.
pub(crate) const DEFAULT_MAX_ADJACENCY_MATRIX_FILTERS: usize = 100;
/// Default of `index.highlight.max_analyzed_offset`.
pub(crate) const DEFAULT_MAX_ANALYZED_OFFSET: usize = 1_000_000;

fn full_key(key: &str) -> String {
    if key.starts_with("index.") {
        key.to_owned()
    } else {
        format!("index.{key}")
    }
}

fn family(key: &str) -> Option<bool> {
    FAMILIES
        .iter()
        .find(|(prefix, _)| key.starts_with(prefix))
        .map(|(_, dynamic)| *dynamic)
}

fn is_slowlog(key: &str) -> bool {
    key.starts_with("index.search.slowlog.") || key.starts_with("index.indexing.slowlog.")
}

/// Whether `key` (with or without the `index.` prefix) is an index setting of OpenSearch or of
/// one of the bundled plugins.
pub(crate) fn is_known(key: &str) -> bool {
    let key = full_key(key);
    KNOWN.iter().any(|(k, _)| *k == key)
        || PRIVATE.contains(&key.as_str())
        || family(&key).is_some()
        || is_slowlog(&key)
}

/// Whether an open index accepts an update of the known setting `key`.
pub(crate) fn is_dynamic(key: &str) -> bool {
    let key = full_key(key);
    if let Some((_, dynamic)) = KNOWN.iter().find(|(k, _)| *k == key) {
        return *dynamic;
    }
    if PRIVATE.contains(&key.as_str()) {
        return false;
    }
    family(&key).unwrap_or(true)
}

/// Whether the setting is fixed once the index exists, closed or not.
pub(crate) fn is_final(key: &str) -> bool {
    FINAL.contains(&full_key(key).as_str())
}

/// Whether the setting is private to OpenSearch.
pub(crate) fn is_private(key: &str) -> bool {
    PRIVATE.contains(&full_key(key).as_str())
}

/// Whether the setting is kept in the index settings under its canonical `index.` key.
pub(crate) fn is_stored(key: &str) -> bool {
    STORED.contains(&full_key(key).as_str())
}

/// Whether the value of the setting is a list (rendered as an array).
pub(crate) fn is_list(key: &str) -> bool {
    LISTS.contains(&full_key(key).as_str())
}

/// Similarity of two keys as Lucene's spell checker computes it: `1 - edits / longer length`.
pub(crate) fn similarity(a: &str, b: &str) -> f32 {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.is_empty() || b.is_empty() {
        return if a.len() == b.len() { 1.0 } else { 0.0 };
    }
    let mut prev: Vec<usize> = (0..=a.len()).collect();
    let mut cur = vec![0usize; a.len() + 1];
    for (j, bc) in b.iter().enumerate() {
        cur[0] = j + 1;
        for (i, ac) in a.iter().enumerate() {
            let cost = usize::from(ac != bc);
            cur[i + 1] = (cur[i] + 1).min(prev[i + 1] + 1).min(prev[i] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    1.0 - prev[a.len()] as f32 / a.len().max(b.len()) as f32
}

/// The error of OpenSearch for a setting it does not know.
pub(crate) fn unknown_setting(key: &str) -> QuorixError {
    let key = full_key(key);
    let mut near: Vec<(f32, &str)> = KNOWN
        .iter()
        .map(|(k, _)| (similarity(&key, k), *k))
        .filter(|(distance, _)| *distance > 0.7)
        .collect();
    near.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    let mut reason = format!("unknown setting [{key}]");
    match near.as_slice() {
        [] => reason.push_str(
            " please check that any required plugins are installed, or check the breaking changes documentation for removed settings",
        ),
        [(_, only)] => reason.push_str(&format!(" did you mean [{only}]?")),
        many => {
            let names: Vec<&str> = many.iter().map(|(_, k)| *k).collect();
            reason.push_str(&format!(" did you mean any of [{}]?", names.join(", ")));
        }
    }
    QuorixError::IllegalArgument { reason }
}

/// Checks a value like the setting of OpenSearch parses it.
pub(crate) fn validate_value(key: &str, value: &str) -> QuorixResult<()> {
    let key = full_key(key);
    crate::setting_values::validate_value(&key, value)
}

/// Reads a list value kept in the settings: a JSON array, or a comma separated text.
pub(crate) fn parse_list(raw: &str) -> Vec<String> {
    let raw = raw.trim();
    if raw.starts_with('[')
        && let Ok(items) = serde_json::from_str::<Vec<serde_json::Value>>(raw)
    {
        return items
            .into_iter()
            .map(|item| match item {
                serde_json::Value::String(s) => s,
                other => other.to_string(),
            })
            .collect();
    }
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

/// The value of an index setting as it is kept in the index settings: lists as a JSON array,
/// numbers and flags as text.
pub(crate) fn canonical_value(key: &str, raw: &str) -> String {
    // A list given as text is echoed as text, like OpenSearch does.
    if is_list(key) && raw.trim_start().starts_with('[') {
        serde_json::to_string(&parse_list(raw)).unwrap_or_else(|_| raw.to_owned())
    } else {
        raw.trim().to_owned()
    }
}

/// The text of a settings value given in a request body.
fn json_text(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(_) => value.to_string(),
        other => other.to_string(),
    }
}

/// Flattens the `settings` object of a create request to `index.`-prefixed keys.
pub(crate) fn flatten_settings(
    settings: &serde_json::Map<String, serde_json::Value>,
) -> Vec<(String, serde_json::Value)> {
    fn walk(
        prefix: &str,
        obj: &serde_json::Map<String, serde_json::Value>,
        out: &mut Vec<(String, serde_json::Value)>,
    ) {
        for (key, value) in obj {
            let full = if prefix.is_empty() {
                key.clone()
            } else {
                format!("{prefix}.{key}")
            };
            match value.as_object() {
                Some(child) if !child.is_empty() => walk(&full, child, out),
                _ => out.push((full_key(&full), value.clone())),
            }
        }
    }
    let mut out = Vec::new();
    walk("", settings, &mut out);
    out
}

/// `Warning` header sent when a request enables `index.derived_source.enabled` (or disables
/// `index.derived_source.translog.enabled`), which Quorix accepts without changing `_source`
/// storage so answers stay exact.
pub(crate) const DERIVED_SOURCE_WARNING: &str = r#"299 OpenSearch-3.10.1 "index.derived_source is accepted but has no effect in Quorix: _source is stored normally and disk usage is unchanged""#;

/// Refuses settings for features that Quorix does not implement.
pub(crate) fn reject_unsupported_setting(key: &str) -> QuorixResult<()> {
    let full = full_key(key);
    if full == "index.ingestion_source" || full.starts_with("index.ingestion_source.") {
        return Err(QuorixError::Typed {
            status: 501,
            error_type: "not_implemented_exception".to_owned(),
            reason: format!(
                "setting [{full}] is not supported: pull-based Kafka ingestion (ingestion_source) is not implemented in Quorix"
            ),
            caused_by: None,
        });
    }
    Ok(())
}

fn value_is_bool(value: &serde_json::Value, expected: bool) -> bool {
    match value {
        serde_json::Value::Bool(b) => *b == expected,
        serde_json::Value::String(s) => {
            s.eq_ignore_ascii_case(if expected { "true" } else { "false" })
        }
        _ => false,
    }
}

fn flat_has_derived_source_override(flat: &[(String, serde_json::Value)]) -> bool {
    flat.iter().any(|(key, value)| {
        let full = full_key(key);
        (full == "index.derived_source.enabled" && value_is_bool(value, true))
            || (full == "index.derived_source.translog.enabled" && value_is_bool(value, false))
    })
}

/// Returns `true` when a `PUT /{index}` request body configures `derived_source` to a non-default
/// value that has no effect in Quorix.
pub(crate) fn create_body_has_derived_source_warning(body: &[u8]) -> bool {
    if !body
        .windows(b"derived_source".len())
        .any(|w| w == b"derived_source")
    {
        return false;
    }
    serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .and_then(|v| {
            v.get("settings")
                .and_then(serde_json::Value::as_object)
                .cloned()
        })
        .is_some_and(|settings| flat_has_derived_source_override(&flatten_settings(&settings)))
}

/// Returns `true` when a `PUT /{index}/_settings` request body configures `derived_source` to a
/// non-default value that has no effect in Quorix.
pub(crate) fn settings_body_has_derived_source_warning(body: &[u8]) -> bool {
    if !body
        .windows(b"derived_source".len())
        .any(|w| w == b"derived_source")
    {
        return false;
    }
    serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .and_then(|v| v.as_object().cloned())
        .is_some_and(|obj| {
            let mut flat = flatten_settings(&obj);
            if !flat.is_empty() && flat.iter().all(|(k, _)| k.starts_with("index.settings.")) {
                for (k, _) in &mut flat {
                    let rest = k["index.settings.".len()..].to_owned();
                    *k = full_key(&rest);
                }
            }
            flat_has_derived_source_override(&flat)
        })
}

/// Checks the `settings` of a template: every key must be an index setting and every value
/// must parse.
pub(crate) fn validate_template_settings(settings: Option<&serde_json::Value>) -> QuorixResult<()> {
    let Some(object) = settings.and_then(serde_json::Value::as_object) else {
        return Ok(());
    };
    let flat = flatten_settings(object);
    let codec = flat
        .iter()
        .find(|(k, v)| k == "index.codec" && !v.is_null())
        .map(|(_, v)| json_text(v));
    for (key, value) in flat {
        if key == quorix_analysis::ANALYSIS_VERSION_KEY
            || key == format!("index.{}", quorix_analysis::ANALYSIS_VERSION_KEY)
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
        reject_unsupported_setting(&key)?;
        if !is_known(&key) {
            return Err(unknown_setting(&key));
        }
        if !value.is_null() {
            if let Some(rest) = key.strip_prefix("index.analysis.normalizer.")
                && let Some((name, param)) = rest.split_once('.')
                && param == "tokenizer"
            {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("Custom normalizer [{name}] cannot configure a tokenizer"),
                });
            }
            crate::setting_values::validate_value_with_context(
                &key,
                &json_text(&value),
                codec.as_deref(),
                false,
            )?;
        }
    }
    Ok(())
}

/// Keeps the settings of a stored template, snapshot, or cloned/resized index without
/// re-validating values against current request rules.
pub(crate) fn store_create_settings_lenient(
    settings: &serde_json::Map<String, serde_json::Value>,
    extra: &mut BTreeMap<String, String>,
) {
    for (key, value) in flatten_settings(settings) {
        if value.is_null() && key == "index.refresh_interval" {
            extra.remove("__quorix_refresh_interval_explicit");
            extra.insert(
                "__quorix_refresh_interval_null".to_owned(),
                "true".to_owned(),
            );
        } else if !value.is_null()
            && key != quorix_analysis::ANALYSIS_VERSION_KEY
            && key != format!("index.{}", quorix_analysis::ANALYSIS_VERSION_KEY)
            && (is_stored(&key) || keeps_at_create(&key))
        {
            extra.insert(key.clone(), canonical_value(&key, &json_text(&value)));
        }
    }
}

/// Validates the settings of a create request and keeps the ones the engine applies in `extra`.
pub(crate) fn store_create_settings(
    settings: &serde_json::Map<String, serde_json::Value>,
    extra: &mut BTreeMap<String, String>,
) -> QuorixResult<()> {
    let flat = flatten_settings(settings);
    let codec = flat
        .iter()
        .find(|(k, v)| k == "index.codec" && !v.is_null())
        .map(|(_, v)| json_text(v));
    for (key, value) in flat {
        if key == quorix_analysis::ANALYSIS_VERSION_KEY
            || key == format!("index.{}", quorix_analysis::ANALYSIS_VERSION_KEY)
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
        reject_unsupported_setting(&key)?;
        let text = json_text(&value);
        if !value.is_null() {
            if let Some(rest) = key.strip_prefix("index.analysis.normalizer.")
                && let Some((name, param)) = rest.split_once('.')
                && param == "tokenizer"
            {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("Custom normalizer [{name}] cannot configure a tokenizer"),
                });
            }
            crate::setting_values::validate_create_value(&key, &text, codec.as_deref())?;
        }
        if value.is_null() && key == "index.refresh_interval" {
            extra.remove("__quorix_refresh_interval_explicit");
            extra.insert(
                "__quorix_refresh_interval_null".to_owned(),
                "true".to_owned(),
            );
        } else if !value.is_null() && (is_stored(&key) || keeps_at_create(&key)) {
            extra.insert(key.clone(), canonical_value(&key, &text));
        }
    }
    Ok(())
}

/// Known settings that a create request keeps as given; the ones the engine reads into typed
/// fields (shards, replicas, refresh interval, mapping limits) and the structured families
/// are handled where they are parsed.
fn keeps_at_create(key: &str) -> bool {
    const TYPED: &[&str] = &[
        "index.number_of_shards",
        "index.number_of_replicas",
        "index.refresh_interval",
        "index.mapping.total_fields.limit",
        "index.mapping.depth.limit",
        "index.mapping.coerce",
        "index.search.idle.after",
        "index.gc_deletes",
    ];
    const FAMILIES: &[&str] = &["index.analysis.", "index.similarity."];
    let key = full_key(key);
    is_known(&key)
        && !is_private(&key)
        && !TYPED.contains(&key.as_str())
        && !FAMILIES.iter().any(|prefix| key.starts_with(prefix))
}

/// The value of `index.<short>` in the index settings (an update keeps the key without prefix).
pub(crate) fn setting<'a>(extra: &'a BTreeMap<String, String>, short: &str) -> Option<&'a str> {
    let short = short.strip_prefix("index.").unwrap_or(short);
    extra
        .get(&format!("index.{short}"))
        .or_else(|| extra.get(short))
        .map(String::as_str)
}

/// A numeric limit of the index, or `default` when the index does not set it.
pub(crate) fn limit(extra: &BTreeMap<String, String>, short: &str, default: usize) -> usize {
    setting(extra, short)
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

/// `index.query.default_field`, or `None` when the index keeps the default of all fields.
pub(crate) fn default_fields(extra: &BTreeMap<String, String>) -> Option<Vec<String>> {
    let fields = parse_list(setting(extra, "query.default_field")?);
    if fields.is_empty() {
        // An empty list names no field, so queries without fields match nothing.
        return Some(vec!["<no default field>".to_owned()]);
    }
    (!fields.iter().any(|f| f == "*")).then_some(fields)
}

fn lookup_field<'a>(mapping: &'a IndexMapping, path: &str) -> Option<&'a FieldMapping> {
    mapping.get_field_path(path)
}

fn list_setting(extra: &BTreeMap<String, String>, short: &str) -> Option<Vec<String>> {
    setting(extra, short).map(parse_list)
}

fn listed(values: &[String]) -> String {
    format!("[{}]", values.join(", "))
}

/// Builds the sort of an index from its settings and checks it against the mapping. Returns
/// `None` for an index without sort.
pub(crate) fn index_sort_plan(
    extra: &BTreeMap<String, String>,
    mapping: Option<&IndexMapping>,
) -> QuorixResult<Option<IndexSortPlan>> {
    let illegal = |reason: String| QuorixError::IllegalArgument { reason };
    let fields = list_setting(extra, "sort.field").unwrap_or_default();
    let orders = list_setting(extra, "sort.order");
    let modes = list_setting(extra, "sort.mode");
    let missings = list_setting(extra, "sort.missing");

    let parsed_orders = orders
        .as_ref()
        .map(|list| {
            list.iter()
                .map(|v| match v.to_ascii_uppercase().as_str() {
                    "ASC" => Ok(IndexSortOrder::Asc),
                    "DESC" => Ok(IndexSortOrder::Desc),
                    _ => Err(illegal(format!("Illegal sort order:{v}"))),
                })
                .collect::<QuorixResult<Vec<_>>>()
        })
        .transpose()?;
    let parsed_modes = modes
        .as_ref()
        .map(|list| {
            list.iter()
                .map(|v| match v.to_ascii_uppercase().as_str() {
                    "MIN" => Ok(IndexSortMode::Min),
                    "MAX" => Ok(IndexSortMode::Max),
                    "SUM" | "AVG" | "MEDIAN" => Err(illegal(format!(
                        "Illegal index sort mode:[{}], must be one of [MAX, MIN]",
                        v.to_ascii_uppercase()
                    ))),
                    _ => Err(illegal(format!("Illegal sort mode: {v}"))),
                })
                .collect::<QuorixResult<Vec<_>>>()
        })
        .transpose()?;
    let parsed_missing = missings
        .as_ref()
        .map(|list| {
            list.iter()
                .map(|v| match v.as_str() {
                    "_last" => Ok(IndexSortMissing::Last),
                    "_first" => Ok(IndexSortMissing::First),
                    _ => Err(illegal(format!(
                        "Illegal missing value:[{v}], must be one of [_last, _first]"
                    ))),
                })
                .collect::<QuorixResult<Vec<_>>>()
        })
        .transpose()?;

    if let (Some(list), Some(parsed)) = (&orders, &parsed_orders)
        && parsed.len() != fields.len()
    {
        return Err(illegal(format!(
            "index.sort.field:{} index.sort.order:{}, size mismatch",
            listed(&fields),
            listed(
                &list
                    .iter()
                    .map(|v| v.to_ascii_lowercase())
                    .collect::<Vec<_>>()
            )
        )));
    }
    if let (Some(list), Some(parsed)) = (&modes, &parsed_modes)
        && parsed.len() != fields.len()
    {
        return Err(illegal(format!(
            "index.sort.field:{} index.sort.mode:{}, size mismatch",
            listed(&fields),
            listed(
                &list
                    .iter()
                    .map(|v| v.to_ascii_uppercase())
                    .collect::<Vec<_>>()
            )
        )));
    }
    if let (Some(list), Some(parsed)) = (&missings, &parsed_missing)
        && parsed.len() != fields.len()
    {
        return Err(illegal(format!(
            "index.sort.field:{} index.sort.missing:{}, size mismatch",
            listed(&fields),
            listed(list)
        )));
    }
    if fields.is_empty() {
        return Ok(None);
    }

    let mut sort_fields = Vec::with_capacity(fields.len());
    let mut sort_modes = Vec::with_capacity(fields.len());
    for (idx, name) in fields.iter().enumerate() {
        let order = parsed_orders
            .as_ref()
            .map_or(IndexSortOrder::Asc, |list| list[idx]);
        let missing = parsed_missing
            .as_ref()
            .map_or(IndexSortMissing::Last, |list| list[idx]);
        let mode = parsed_modes.as_ref().map_or(
            if order.is_descending() {
                IndexSortMode::Max
            } else {
                IndexSortMode::Min
            },
            |list| list[idx],
        );
        if let Some(mapping) = mapping {
            check_sort_field(mapping, name)?;
        }
        // A field listed again sorts nothing more.
        if sort_fields
            .iter()
            .any(|f: &SegmentIndexSortField| f.field_name == *name)
        {
            continue;
        }
        sort_fields.push(SegmentIndexSortField::new(name.clone(), order, missing));
        sort_modes.push(mode);
    }
    Ok(Some(IndexSortPlan {
        spec: IndexSortSpec::new(sort_fields)?,
        modes: sort_modes,
    }))
}

/// The mapping of an index sort field must exist, have doc values and be of a sortable type.
fn check_sort_field(mapping: &IndexMapping, name: &str) -> QuorixResult<()> {
    let Some(field) = lookup_field(mapping, name) else {
        return Err(QuorixError::IllegalArgument {
            reason: format!("unknown index sort field:[{name}]"),
        });
    };
    let no_doc_values = || QuorixError::IllegalArgument {
        reason: format!("docvalues not found for index sort field:[{name}]"),
    };
    match field.field_type {
        FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType => {
            Err(QuorixError::Typed {
                status: 400,
                error_type: "illegal_argument_exception".to_owned(),
                reason: format!("docvalues not found for index sort field:[{name}]"),
                caused_by: Some(Box::new(quorix_common::CausedBy::new(
                    "illegal_argument_exception",
                    format!(
                        "Text fields are not optimised for operations that require per-document field data like aggregations and sorting, so these operations are disabled by default. Please use a keyword field instead. Alternatively, set fielddata=true on [{name}] in order to load field data by uninverting the inverted index. Note that this can use significant memory."
                    ),
                ))),
            })
        }
        FieldType::Binary => Err(no_doc_values()),
        FieldType::Byte
        | FieldType::Short
        | FieldType::Integer
        | FieldType::Long
        | FieldType::Float
        | FieldType::Double
        | FieldType::Date
        | FieldType::DateNanos
        | FieldType::Boolean
        | FieldType::Keyword
        | FieldType::Version
        | FieldType::FlatObject
        | FieldType::Ip => {
            if field.doc_values {
                Ok(())
            } else {
                Err(no_doc_values())
            }
        }
        FieldType::GeoPoint => Err(QuorixError::IllegalArgument {
            reason: "can't sort on geo_point field without using specific sorting feature, like geo_distance"
                .to_owned(),
        }),
        _ => Err(QuorixError::IllegalArgument {
            reason: format!("invalid index sort field:[{name}]"),
        }),
    }
}

/// Checks the settings an index is created with against its name, mapping and shard count.
pub(crate) fn validate_new_index(
    name: &str,
    mapping: &IndexMapping,
    settings: &quorix_common::IndexSettings,
) -> QuorixResult<()> {
    if setting(&settings.extra, "bulk.adaptive_shard_selection.enabled")
        .is_some_and(|value| value.trim() == "true")
        && !crate::doc_checks::is_append_only(settings)
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "index [{name}] is not append-only index, bulk adaptive shard selection is enabled, which is not supported. Please disable bulk adaptive shard selection or set index to append-only index."
            ),
        });
    }
    let partition = limit(&settings.extra, "routing_partition_size", 1);
    if partition != 1 && partition >= settings.routing_num_shards as usize {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "routing partition size [{partition}] should be a positive number less than the number of shards [{}] for [{name}]",
                settings.routing_num_shards
            ),
        });
    }
    if let Some(text) = setting(&settings.extra, "number_of_routing_shards") {
        let shards = settings.number_of_shards;
        let routing = text
            .trim()
            .parse::<u32>()
            .map_err(|_| QuorixError::IllegalArgument {
                reason: format!(
                    "Failed to parse value [{text}] for setting [index.number_of_routing_shards]"
                ),
            })?;
        if routing < shards {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "index.number_of_routing_shards [{routing}] must be >= index.number_of_shards [{shards}]"
                ),
            });
        }
        if shards == 0 || routing % shards != 0 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "the number of source shards [{shards}] must be a factor of [{routing}]"
                ),
            });
        }
    }
    crate::mapping_limits::check_new_mapping(mapping, settings)?;
    index_sort_plan(&settings.extra, Some(mapping))?;
    for field in list_setting(&settings.extra, "sort.field").unwrap_or_default() {
        let nested = field.match_indices('.').any(|(at, _)| {
            lookup_field(mapping, &field[..at])
                .is_some_and(|parent| parent.field_type == FieldType::Nested)
        });
        if nested {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "index sorting on nested fields is not supported: found nested sort field [{field}] in [{name}]"
                ),
            });
        }
    }
    Ok(())
}

fn gram_size(def: &serde_json::Value, key: &str, default: i64) -> i64 {
    match def.get(key) {
        Some(serde_json::Value::Number(n)) => n.as_i64().unwrap_or(default),
        Some(serde_json::Value::String(text)) => text.trim().parse().unwrap_or(default),
        _ => default,
    }
}

fn flag(def: &serde_json::Value, key: &str, default: bool) -> bool {
    match def.get(key) {
        Some(serde_json::Value::Bool(b)) => *b,
        Some(serde_json::Value::String(text)) => text.trim().eq_ignore_ascii_case("true"),
        _ => default,
    }
}

/// Checks the n-gram and shingle definitions of the analysis settings against
/// `index.max_ngram_diff` and `index.max_shingle_diff`.
pub(crate) fn validate_analysis_limits(extra: &BTreeMap<String, String>) -> QuorixResult<()> {
    let Some(analysis) = extra
        .get("__quorix_analysis")
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok())
    else {
        return Ok(());
    };
    check_analysis_limits(&analysis, extra)
}

/// `index.analyze.max_token_count`: an `_analyze` answer with more tokens is refused.
pub(crate) fn check_analyze_token_count(
    response: &quorix_analysis::AnalyzeResponse,
    extra: &BTreeMap<String, String>,
) -> QuorixResult<()> {
    let max = limit(extra, "analyze.max_token_count", 10_000);
    // With `explain` every stage counts its own tokens.
    let count = response
        .tokens
        .as_ref()
        .map(Vec::len)
        .into_iter()
        .chain(response.detail.iter().flat_map(|detail| {
            detail
                .analyzer
                .iter()
                .map(|a| a.tokens.len())
                .chain(detail.tokenizer.iter().map(|t| t.tokens.len()))
                .chain(
                    detail
                        .tokenfilters
                        .iter()
                        .flatten()
                        .map(|filter| filter.tokens.len()),
                )
        }))
        .max()
        .unwrap_or(0);
    if count > max {
        return Err(QuorixError::IllegalState {
            reason: format!(
                "The number of tokens produced by calling _analyze has exceeded the allowed maximum of [{max}]. This limit can be set by changing the [index.analyze.max_token_count] index level setting."
            ),
        });
    }
    Ok(())
}

/// Checks the inline tokenizer and filters of an `_analyze` request against the limits of `extra`
/// (the defaults when the request names no index).
pub(crate) fn validate_inline_analysis_limits(
    request: &quorix_analysis::AnalyzeRequest,
    extra: &BTreeMap<String, String>,
) -> QuorixResult<()> {
    let mut analysis = serde_json::Map::new();
    if let Some(tokenizer) = &request.tokenizer
        && let Ok(value) = serde_json::to_value(tokenizer)
    {
        analysis.insert(
            "tokenizer".to_owned(),
            serde_json::json!({ "inline": value }),
        );
    }
    if let Some(filters) = &request.filter
        && let Ok(serde_json::Value::Array(values)) = serde_json::to_value(filters)
    {
        let defs: serde_json::Map<String, serde_json::Value> = values
            .into_iter()
            .enumerate()
            .map(|(i, v)| (i.to_string(), v))
            .collect();
        analysis.insert("filter".to_owned(), serde_json::Value::Object(defs));
    }
    check_analysis_limits(&serde_json::Value::Object(analysis), extra)
}

fn check_analysis_limits(
    analysis: &serde_json::Value,
    extra: &BTreeMap<String, String>,
) -> QuorixResult<()> {
    let max_ngram_diff = limit(extra, "max_ngram_diff", DEFAULT_MAX_NGRAM_DIFF) as i64;
    let max_shingle_diff = limit(extra, "max_shingle_diff", DEFAULT_MAX_SHINGLE_DIFF) as i64;
    for section in ["tokenizer", "filter"] {
        let Some(defs) = analysis.get(section).and_then(serde_json::Value::as_object) else {
            continue;
        };
        for def in defs.values() {
            let kind = def.get("type").and_then(serde_json::Value::as_str);
            match kind {
                Some("ngram" | "nGram") => {
                    let diff = gram_size(def, "max_gram", 2) - gram_size(def, "min_gram", 1);
                    if diff > max_ngram_diff {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "The difference between max_gram and min_gram in NGram Tokenizer must be less than or equal to: [{max_ngram_diff}] but was [{diff}]. This limit can be set by changing the [index.max_ngram_diff] index level setting."
                            ),
                        });
                    }
                }
                Some("shingle") if section == "filter" => {
                    let diff = gram_size(def, "max_shingle_size", 2)
                        - gram_size(def, "min_shingle_size", 2)
                        + i64::from(flag(def, "output_unigrams", true));
                    if diff > max_shingle_diff {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "In Shingle TokenFilter the difference between max_shingle_size and min_shingle_size (and +1 if outputting unigrams) must be less than or equal to: [{max_shingle_diff}] but was [{diff}]. This limit can be set by changing the [index.max_shingle_diff] index level setting."
                            ),
                        });
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reason(error: QuorixError) -> String {
        match error {
            QuorixError::IllegalArgument { reason } => reason,
            other => other.to_string(),
        }
    }

    #[test]
    fn unknown_setting_is_rejected_with_the_opensearch_text() {
        let reason = reason(unknown_setting("index.no_such_thing"));
        assert!(reason.contains(
            "unknown setting [index.no_such_thing] please check that any required plugins are \
             installed, or check the breaking changes documentation for removed settings"
        ));
    }

    #[test]
    fn limits_are_checked_against_their_minimum() {
        assert!(validate_value("index.max_result_window", "0").is_err());
        assert!(validate_value("index.max_result_window", "5").is_ok());
        let failed = reason(validate_value("index.max_result_window", "x").unwrap_err());
        assert!(failed.contains("Failed to parse value [x] for setting [index.max_result_window]"));
    }

    #[test]
    fn sort_settings_with_mismatching_sizes_are_rejected() {
        let mut extra = BTreeMap::new();
        extra.insert("index.sort.field".to_owned(), "[\"a\",\"b\"]".to_owned());
        extra.insert("index.sort.order".to_owned(), "[\"asc\"]".to_owned());
        let failed = reason(index_sort_plan(&extra, None).unwrap_err());
        assert_eq!(
            failed,
            "index.sort.field:[a, b] index.sort.order:[asc], size mismatch"
        );
    }

    #[test]
    fn limits_use_defaults_and_both_key_forms() {
        let mut extra = BTreeMap::new();
        assert_eq!(limit(&extra, "max_terms_count", 65_536), 65_536);
        extra.insert("max_terms_count".to_owned(), "7".to_owned());
        assert_eq!(limit(&extra, "index.max_terms_count", 65_536), 7);
    }

    #[test]
    fn boolean_settings_accept_only_true_and_false() {
        assert!(validate_value("index.blocks.write", "true").is_ok());
        assert!(validate_value("hidden", "false").is_ok());
        assert!(validate_value("index.hidden", "null").is_ok());
        for key in [
            "index.blocks.write",
            "hidden",
            "index.merge_on_flush.enabled",
        ] {
            let err = validate_value(key, "maybe").unwrap_err();
            assert!(
                err.to_string()
                    .contains("only [true] or [false] are allowed")
            );
        }
        assert!(validate_value("index.refresh_interval", "5s").is_ok());
    }

    #[test]
    fn template_settings_must_name_known_settings() {
        let ok = serde_json::json!({"index": {"number_of_replicas": 0}, "refresh_interval": "1s"});
        assert!(validate_template_settings(Some(&ok)).is_ok());
        let unknown = serde_json::json!({"index.bogus": 1});
        assert!(validate_template_settings(Some(&unknown)).is_err());
        let bad_value = serde_json::json!({"index.hidden": "zz"});
        assert!(validate_template_settings(Some(&bad_value)).is_err());
        assert!(validate_template_settings(None).is_ok());
    }

    #[test]
    fn create_settings_keep_blocks_ignore_malformed_and_null_refresh() {
        let raw = serde_json::json!({
            "blocks.read_only": true,
            "mapping.ignore_malformed": true,
            "refresh_interval": null
        });
        let mut extra = BTreeMap::new();
        store_create_settings(raw.as_object().unwrap(), &mut extra).expect("store");
        assert_eq!(
            extra.get("index.blocks.read_only").map(String::as_str),
            Some("true")
        );
        assert_eq!(
            extra
                .get("index.mapping.ignore_malformed")
                .map(String::as_str),
            Some("true")
        );
        assert!(extra.contains_key("__quorix_refresh_interval_null"));
    }

    #[test]
    fn store_create_settings_lenient_drops_resize_in_progress_marker() {
        let raw = serde_json::json!({
            "__quorix_resize_in_progress": "true",
            "index.__quorix_resize_in_progress": "true",
            "number_of_replicas": 1
        });
        let mut extra = BTreeMap::new();
        store_create_settings_lenient(raw.as_object().unwrap(), &mut extra);
        assert!(
            !extra.contains_key(crate::indices_ops::RESIZE_IN_PROGRESS_KEY),
            "lenient parser must not keep resize marker: {extra:?}"
        );
        assert!(
            !extra.contains_key(&format!(
                "index.{}",
                crate::indices_ops::RESIZE_IN_PROGRESS_KEY
            )),
            "lenient parser must not keep prefixed resize marker: {extra:?}"
        );
    }

    #[test]
    fn stored_ingestion_source_from_121_opens_leniently() {
        let raw = serde_json::json!({
            "index.ingestion_source.type": "kafka",
            "index.ingestion_source.param.topic": "t",
            "index.number_of_replicas": 0
        });
        let mut extra = BTreeMap::new();
        store_create_settings_lenient(raw.as_object().unwrap(), &mut extra);
        assert!(reject_unsupported_setting("index.ingestion_source.type").is_err());
        assert!(!extra.contains_key("index.ingestion_source.type"));
    }

    #[test]
    fn sort_on_text_field_includes_caused_by() {
        let mut mapping = IndexMapping::new();
        mapping
            .fields
            .insert("t".to_owned(), FieldMapping::new("t", FieldType::Text));
        let mut extra = BTreeMap::new();
        extra.insert("index.sort.field".to_owned(), "[\"t\"]".to_owned());
        match index_sort_plan(&extra, Some(&mapping)).unwrap_err() {
            QuorixError::Typed {
                caused_by: Some(cause),
                ..
            } => assert_eq!(cause.error_type, "illegal_argument_exception"),
            other => panic!("expected caused_by illegal_argument_exception, got {other:?}"),
        }
    }
}
