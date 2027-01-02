//! extended Indices, `_field_caps`, `_validate/query` and `_explain` engine operations.
//!
//! All methods operate strictly over [`SingleNodeEngine`] with zero `unsafe`,
//! zero `sonic_rs::Value` / `serde_json::Value` DOM allocations, and fail-closed
//! [`SecurityContext`] FLS filtering on `_field_caps` and `_mapping/field/{fields}`.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use quorix_common::{
    ClusterStateDelta, FieldMapping, FieldType, IndexMetadata, IndexSettings, IndexSettingsUpdate,
    MetadataStore, QuorixError, QuorixResult, SecurityContext, SegmentUlid, ShardKey,
    wildcard_match,
};
use quorix_index::{QsegSegmentReader, SegmentReader, render_mapping_json_with_analyzers};
use quorix_query::{Query, parse_query_dsl};
use quorix_search::ScoreExplanation;

use crate::engine::{
    IndexShard, RefreshPolicy, SingleNodeEngine, WriteOptions, validate_index_name,
};
use crate::json_out::{write_i64, write_json_str, write_key, write_u64};

/// Sentinel prefix used on `QuorixError::IllegalArgument` when rejecting ops on a closed index
/// so [`crate::admin_handler::UnifiedHttpHandler`] can emit the exact OpenSearch
/// `400 index_closed_exception` envelope without touching `quorix-common` or `core_handler.rs`.
pub const INDEX_CLOSED_PREFIX: &str = "index_closed_exception: ";

/// Reports whether `default_search` and `default_search_quote` analyzers exist in `settings.extra`.
pub fn default_search_analyzer_flags(extra: &BTreeMap<String, String>) -> (bool, bool) {
    let Some(raw) = extra.get("__quorix_analysis") else {
        return (false, false);
    };
    let Ok(analysis) = serde_json::from_str::<serde_json::Value>(raw) else {
        return (false, false);
    };
    let analyzers = analysis
        .get("analyzer")
        .and_then(serde_json::Value::as_object);
    (
        analyzers.is_some_and(|a| a.contains_key("default_search")),
        analyzers.is_some_and(|a| a.contains_key("default_search_quote")),
    )
}

/// Setting key storing index open/close state in `IndexSettings.extra`.
pub const INDEX_STATE_KEY: &str = "index.state";
/// Setting value indicating a closed index.
pub const INDEX_STATE_CLOSED: &str = "close";
/// Private setting marking a resize target until all documents are copied.
pub const RESIZE_IN_PROGRESS_KEY: &str = "__quorix_resize_in_progress";

/// Canonical list of supported `PUT /{index}/_block/{block}` block names.
pub const VALID_INDEX_BLOCKS: &[&str] = &[
    "read",
    "write",
    "read_only",
    "read_only_allow_delete",
    "metadata",
];

// ---------------------------------------------------------------------------------------------
// Index state & block guards
// ---------------------------------------------------------------------------------------------

/// Returns `true` when `meta` is marked closed.
#[must_use]
pub fn is_index_closed(meta: &IndexMetadata) -> bool {
    meta.settings
        .extra
        .get(INDEX_STATE_KEY)
        .is_some_and(|v| v == INDEX_STATE_CLOSED)
}

/// Returns `true` when `index.blocks.<block>` is set to `"true"`.
#[must_use]
pub fn has_index_block(meta: &IndexMetadata, block: &str) -> bool {
    let key = format!("index.blocks.{block}");
    meta.settings
        .extra
        .get(&key)
        .is_some_and(|v| v.eq_ignore_ascii_case("true"))
}

/// Returns `true` when `err` represents a closed-index rejection.
#[must_use]
pub fn is_closed_error(err: &QuorixError) -> bool {
    matches!(err, QuorixError::IndexClosed { .. })
}

/// Stable marker embedded in flood-stage `ClusterBlock` errors so the HTTP layer returns `429`.
pub const FLOOD_STAGE_BLOCK_MARKER: &str =
    "TOO_MANY_REQUESTS/12/disk usage exceeded flood-stage watermark";

fn block_error(index: &str, block: &str) -> QuorixError {
    QuorixError::ClusterBlock {
        reason: format!("index [{index}] blocked by: [FORBIDDEN/{block} (api)];"),
        index: Some(index.to_owned()),
    }
}

pub(crate) fn flood_stage_block_error(index: &str) -> QuorixError {
    QuorixError::ClusterBlock {
        reason: format!(
            "index [{index}] blocked by: [{FLOOD_STAGE_BLOCK_MARKER}, index has read-only-allow-delete block];"
        ),
        index: Some(index.to_owned()),
    }
}

/// Rejects if `meta` is closed (`400 index_closed_exception`).
pub fn check_not_closed(meta: &IndexMetadata) -> QuorixResult<()> {
    if is_index_closed(meta) {
        return Err(QuorixError::IndexClosed {
            index: meta.name.clone(),
            index_uuid: meta.uuid.to_hyphenated_string(),
        });
    }
    Ok(())
}

/// Rejects if `meta` is closed or has `index.blocks.read`.
pub fn check_read_allowed(meta: &IndexMetadata) -> QuorixResult<()> {
    check_not_closed(meta)?;
    check_read_block_only(meta)
}

/// Rejects only if `meta` has `index.blocks.read`.
fn check_read_block_only(meta: &IndexMetadata) -> QuorixResult<()> {
    if has_index_block(meta, "read") {
        return Err(block_error(&meta.name, "7/index read"));
    }
    Ok(())
}

/// Returns `true` when `meta` is a resize target whose copy has not finished.
#[must_use]
pub(crate) fn has_resize_in_progress(meta: &IndexMetadata) -> bool {
    meta.settings
        .extra
        .get(RESIZE_IN_PROGRESS_KEY)
        .is_some_and(|v| v.eq_ignore_ascii_case("true"))
}

/// Rejects if `meta` is closed or has any write-blocking flag (allowing internal resize copy
/// writes only when `meta.uuid` matches `resize_copy_target` and [`RESIZE_IN_PROGRESS_KEY`] is
/// set).
pub(crate) fn check_write_allowed_with_resize(
    meta: &IndexMetadata,
    resize_copy_target: Option<quorix_common::IndexUuid>,
) -> QuorixResult<()> {
    check_not_closed(meta)?;
    if let Some(expected) = resize_copy_target
        && meta.uuid != expected
    {
        return Err(QuorixError::IllegalState {
            reason: format!(
                "resize target [{}] was replaced (expected uuid [{expected}], found [{}])",
                meta.name, meta.uuid
            ),
        });
    }
    if has_index_block(meta, "read_only") {
        return Err(block_error(&meta.name, "5/index read-only"));
    }
    if has_index_block(meta, "read_only_allow_delete") {
        return Err(flood_stage_block_error(&meta.name));
    }
    if has_index_block(meta, "write")
        && !(resize_copy_target.is_some() && has_resize_in_progress(meta))
    {
        let desc = if has_resize_in_progress(meta) {
            "8/index write (resize in progress)"
        } else {
            "8/index write"
        };
        return Err(block_error(&meta.name, desc));
    }
    Ok(())
}

/// Rejects if `meta` is closed or has any write-blocking flag.
pub fn check_write_allowed(meta: &IndexMetadata) -> QuorixResult<()> {
    check_write_allowed_with_resize(meta, None)
}

/// Rejects if `meta` has a block that refuses changes of its metadata.
pub(crate) fn check_metadata_write_allowed(meta: &IndexMetadata) -> QuorixResult<()> {
    if has_index_block(meta, "metadata") {
        return Err(block_error(&meta.name, "9/index metadata"));
    }
    if has_index_block(meta, "read_only_allow_delete") {
        return Err(flood_stage_block_error(&meta.name));
    }
    if has_index_block(meta, "read_only") {
        return Err(block_error(&meta.name, "5/index read-only"));
    }
    Ok(())
}

/// Rejects `DELETE /{index}` only when `index.blocks.read_only` (without allow-delete) is active.
/// Closed indices and `read_only_allow_delete` indices are allowed to be deleted.
pub fn check_delete_index_allowed(meta: &IndexMetadata) -> QuorixResult<()> {
    if has_index_block(meta, "read_only") {
        return Err(block_error(&meta.name, "5/index read-only"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Output data structures
// ---------------------------------------------------------------------------------------------

/// Result of `indices.forcemerge`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForceMergeOutcome {
    pub shards_total: u64,
    pub shards_successful: u64,
}

/// One shard failure returned inside `_shards.failures` for broadcast maintenance operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShardOpFailure {
    pub(crate) index: String,
    pub shard: u32,
    pub(crate) node: String,
    pub(crate) status: u16,
    pub(crate) error_type: String,
    pub(crate) reason: String,
}

/// Outcome of a broadcast shard maintenance operation (`_refresh`, `_flush`, `_forcemerge`,
/// `_cache/clear`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BroadcastShardsResult {
    pub(crate) total: u64,
    pub(crate) successful: u64,
    pub(crate) failures: Vec<ShardOpFailure>,
}

impl BroadcastShardsResult {
    /// Returns HTTP 200 unless at least one real shard failure occurred.
    pub fn status_code(&self) -> hyper::StatusCode {
        self.failures
            .first()
            .and_then(|f| hyper::StatusCode::from_u16(f.status).ok())
            .unwrap_or(hyper::StatusCode::OK)
    }

    /// Writes `{"_shards":{"total":...,"successful":...,"failed":...[,"failures":[...]]}}`.
    pub fn write_json(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(b"{\"_shards\":{\"total\":");
        write_u64(out, self.total);
        out.extend_from_slice(b",\"successful\":");
        write_u64(out, self.successful);
        out.extend_from_slice(b",\"failed\":");
        write_u64(out, self.failures.len() as u64);
        if !self.failures.is_empty() {
            out.extend_from_slice(b",\"failures\":[");
            for (i, failure) in self.failures.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                out.extend_from_slice(b"{\"shard\":");
                write_u64(out, u64::from(failure.shard));
                out.extend_from_slice(b",\"index\":");
                write_json_str(out, &failure.index);
                out.extend_from_slice(b",\"node\":");
                write_json_str(out, &failure.node);
                out.extend_from_slice(b",\"reason\":{\"type\":");
                write_json_str(out, &failure.error_type);
                out.extend_from_slice(b",\"reason\":");
                write_json_str(out, &failure.reason);
                out.extend_from_slice(b"}}");
            }
            out.push(b']');
        }
        out.extend_from_slice(b"}}");
    }

    /// Converts the result to a JSON value for asynchronous task results.
    pub fn to_json(&self) -> serde_json::Value {
        let mut out = Vec::with_capacity(96);
        self.write_json(&mut out);
        serde_json::from_slice(&out).unwrap_or_else(|_| {
            serde_json::json!({
                "_shards": {
                    "total": self.total,
                    "successful": self.successful,
                    "failed": self.failures.len(),
                }
            })
        })
    }
}

/// Errors that match OpenSearch `TransportActions.isShardNotAvailableException`: the copy is not
/// started here or disappeared, so it is skipped rather than reported as a shard failure.
fn is_shard_not_available(err: &QuorixError) -> bool {
    matches!(
        err,
        QuorixError::NoLocalCopy { .. }
            | QuorixError::IndexNotFound { .. }
            | QuorixError::NoShardAvailable { .. }
    )
}

/// Runs `op` on every started (or relocating) local shard copy of `targets`. Missing or unstarted
/// copies are skipped so one missing index never hides the results of the other indices on this
/// node; real per-shard errors are recorded in `_shards.failures`.
pub fn run_broadcast_shards<F>(
    engine: &SingleNodeEngine,
    targets: &[String],
    primary_only: bool,
    reject_closed: bool,
    mut op: F,
) -> QuorixResult<BroadcastShardsResult>
where
    F: FnMut(&Arc<IndexShard>) -> QuorixResult<()>,
{
    let view = crate::cluster_view::ClusterView::of(engine);
    if reject_closed {
        for name in targets {
            if let Some(meta) = view.state.index_by_name(name) {
                check_not_closed(meta)?;
            }
        }
    }
    let mut result = BroadcastShardsResult {
        total: view.local_primary_total_copies(targets, primary_only),
        successful: 0,
        failures: Vec::new(),
    };
    let node_id = view.local.id.as_str().to_owned();
    for name in targets {
        let is_split = view
            .state
            .index_by_name(name)
            .is_some_and(|meta| meta.is_split());
        let wanted = view.started_shards_on_local(name, primary_only);
        if matches!(wanted.as_deref(), Some([])) {
            continue;
        }
        let whole_shard_ids = (!is_split).then(|| match &wanted {
            Some(ids) => ids.clone(),
            None => {
                let count = view
                    .index(name)
                    .map_or(1, |index| index.number_of_shards.max(1));
                (0..count).collect()
            }
        });
        let units = match engine.shard_units(name) {
            Ok(units) => units,
            Err(err) if is_shard_not_available(&err) => continue,
            Err(err) => {
                let shard_ids = whole_shard_ids.unwrap_or_else(|| vec![0]);
                for shard_id in shard_ids {
                    result.failures.push(ShardOpFailure {
                        index: name.clone(),
                        shard: shard_id,
                        node: node_id.clone(),
                        status: err.status_code(),
                        error_type: err.error_type().to_owned(),
                        reason: err.formatted_reason().into_owned(),
                    });
                }
                continue;
            }
        };
        if let Some(shard_ids) = whole_shard_ids {
            let Some(shard) = units.first() else {
                continue;
            };
            match op(shard) {
                Ok(()) => result.successful += shard_ids.len() as u64,
                Err(err) if is_shard_not_available(&err) => {}
                Err(err) => {
                    for shard_id in shard_ids {
                        result.failures.push(ShardOpFailure {
                            index: name.clone(),
                            shard: shard_id,
                            node: node_id.clone(),
                            status: err.status_code(),
                            error_type: err.error_type().to_owned(),
                            reason: err.formatted_reason().into_owned(),
                        });
                    }
                }
            }
        } else {
            for shard in units {
                if let Some(allowed) = &wanted
                    && !allowed.contains(&shard.key.shard)
                {
                    continue;
                }
                match op(&shard) {
                    Ok(()) => result.successful += 1,
                    Err(err) if is_shard_not_available(&err) => {}
                    Err(err) => {
                        result.failures.push(ShardOpFailure {
                            index: name.clone(),
                            shard: shard.key.shard,
                            node: node_id.clone(),
                            status: err.status_code(),
                            error_type: err.error_type().to_owned(),
                            reason: err.formatted_reason().into_owned(),
                        });
                    }
                }
            }
        }
    }
    Ok(result)
}

/// Result of `indices.resolve_index`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedIndexInfo {
    pub indices: Vec<ResolvedIndexEntry>,
    pub aliases: Vec<ResolvedAliasEntry>,
    pub data_streams: Vec<ResolvedDataStreamEntry>,
}

/// Single index entry in `GET /_resolve/index/{name}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedIndexEntry {
    pub name: String,
    pub data_stream: Option<String>,
    pub attributes: Vec<&'static str>,
    pub aliases: Vec<String>,
}

/// Single alias entry in `GET /_resolve/index/{name}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedAliasEntry {
    pub name: String,
    pub indices: Vec<String>,
}

/// Single data stream entry in `GET /_resolve/index/{name}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedDataStreamEntry {
    pub name: String,
    pub backing_indices: Vec<String>,
    pub timestamp_field: String,
}

/// Single index segment entry for `GET /_segments`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentInfoEntry {
    pub name: String,
    pub num_docs: u64,
    pub deleted_docs: u64,
    pub size_in_bytes: u64,
    pub memory_in_bytes: u64,
    pub committed: bool,
    pub search: bool,
    pub version: String,
    pub compound: bool,
}

/// Per-shard segment summary for `GET /_segments`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardSegmentsInfo {
    pub shard: u32,
    pub segments: Vec<SegmentInfoEntry>,
}

/// Per-index segment summary for `GET /_segments`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexSegmentsInfo {
    pub index: String,
    pub num_docs: u64,
    pub segments: Vec<SegmentInfoEntry>,
    pub by_unit: Vec<ShardSegmentsInfo>,
}

/// Per-index recovery snapshot for `GET /_recovery`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexRecoveryInfo {
    pub index: String,
    pub num_docs: u64,
    pub size_in_bytes: u64,
    pub unit_bytes: BTreeMap<u32, u64>,
    pub closed: bool,
}

/// Per-index shard store snapshot for `GET /_shard_stores`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexShardStoreInfo {
    pub index: String,
    pub uuid: String,
    pub closed: bool,
}

/// Per-index upgrade snapshot for `GET/POST /_upgrade`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexUpgradeInfo {
    pub index: String,
    pub size_in_bytes: u64,
    pub size_to_sync_in_bytes: u64,
    pub size_in_bytes_upgraded: u64,
}

/// Merged field capability entry for `GET/POST /_field_caps`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldCapEntry {
    pub field_type: String,
    pub searchable: bool,
    pub aggregatable: bool,
    pub indices: Vec<String>,
    pub non_searchable_indices: Vec<String>,
    pub non_aggregatable_indices: Vec<String>,
    /// User `meta` entries of the mappings, merged over the indices.
    pub meta: BTreeMap<String, BTreeSet<String>>,
}

/// Return type of [`SingleNodeEngine::field_caps`].
pub type FieldCapsResult = (
    Vec<String>,
    BTreeMap<String, BTreeMap<String, FieldCapEntry>>,
);

/// Per-field disk usage entry (helper for `_disk_usage`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldDiskUsage {
    pub field: String,
    pub total_in_bytes: u64,
}

/// Per-index disk usage snapshot (helper for `_disk_usage`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexDiskUsage {
    pub index: String,
    pub store_size_in_bytes: u64,
    pub doc_count: u64,
    pub fields: Vec<FieldDiskUsage>,
}

/// Per-index explanation from `indices.validate_query`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidateQueryExplanation {
    pub index: String,
    /// Shard number, set when every shard was asked (`all_shards`).
    pub shard: Option<u32>,
    pub valid: bool,
    pub explanation: String,
    pub error: Option<String>,
}

/// Result of `indices.validate_query`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidateQueryResult {
    pub valid: bool,
    pub shards_total: u64,
    pub shards_successful: u64,
    pub explanations: Vec<ValidateQueryExplanation>,
    pub rewritten: Option<String>,
    /// Why the request could not be read, shown with `explain`.
    pub error: Option<String>,
}

/// Result of `GET/POST /{index}/_explain/{id}`.
#[derive(Debug, Clone)]
pub struct ExplainDocResult {
    pub index: String,
    pub id: String,
    pub matched: bool,
    pub explanation: ScoreExplanation,
}

// ---------------------------------------------------------------------------------------------
// Helpers: flattening mapping fields, field capability flags, SAX helpers
// ---------------------------------------------------------------------------------------------

/// Whether `path` lies below an object that has `disable_objects` (or the mapping has it at the root).
fn inside_disabled_objects(mapping: &quorix_common::IndexMapping, path: &str) -> bool {
    if mapping.disable_objects {
        return true;
    }
    path.match_indices('.').any(|(dot, _)| {
        mapping
            .get_field_path(&path[..dot])
            .is_some_and(|f| f.disable_objects == Some(true))
    })
}

fn collect_flat_fields<'a>(
    prefix: &str,
    fields: &'a BTreeMap<String, FieldMapping>,
    out: &mut BTreeMap<String, &'a FieldMapping>,
) {
    for (name, fm) in fields {
        let full = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}.{name}")
        };
        if !fm.sub_fields.is_empty() && matches!(fm.field_type, FieldType::Object) {
            collect_flat_fields(&full, &fm.sub_fields, out);
        } else {
            out.insert(full.clone(), fm);
            if !fm.sub_fields.is_empty() {
                collect_flat_fields(&full, &fm.sub_fields, out);
            }
        }
    }
}

fn field_type_name(ft: &FieldType) -> &'static str {
    ft.as_str()
}

fn field_capabilities_for_type(ft: &FieldType) -> (bool, bool) {
    match ft {
        FieldType::Text | FieldType::SearchAsYouType | FieldType::Semantic => (true, false),
        FieldType::Binary | FieldType::Object | FieldType::Nested | FieldType::KnnVector => {
            (false, false)
        }
        FieldType::FlatObject => (true, false),
        FieldType::Alias => (true, true),
        _ => (true, true),
    }
}

pub fn matches_any_glob(name: &str, patterns: &[String]) -> bool {
    if patterns.is_empty() {
        return true;
    }
    patterns
        .iter()
        .any(|p| p == "*" || p == "_all" || wildcard_match(p, name))
}

/// The settings and aliases that a resize request carries.
struct ResizeRequest {
    /// Flat settings with the `index.` prefix; `null` values stay as `Value::Null`.
    settings: BTreeMap<String, serde_json::Value>,
    aliases: Option<serde_json::Value>,
}

impl ResizeRequest {
    fn parse(body: &[u8], target: &str) -> QuorixResult<Self> {
        if body.iter().all(u8::is_ascii_whitespace) {
            return Ok(Self {
                settings: BTreeMap::new(),
                aliases: None,
            });
        }
        let root: serde_json::Value =
            serde_json::from_slice(body).map_err(|err| QuorixError::Parsing {
                reason: format!("failed to parse resize request: {err}"),
                line: None,
                col: None,
                caused_by: None,
            })?;
        let settings = match root.get("settings") {
            Some(serde_json::Value::Object(map)) => quorix_index::flatten_index_settings(map),
            _ => BTreeMap::new(),
        };
        let request = Self {
            settings,
            aliases: root.get("aliases").filter(|a| a.is_object()).cloned(),
        };
        request.validate(target)?;
        Ok(request)
    }

    fn flag(&self, key: &str) -> bool {
        self.settings.get(key).is_some_and(|v| match v {
            serde_json::Value::Bool(b) => *b,
            serde_json::Value::String(s) => s.eq_ignore_ascii_case("true"),
            _ => false,
        })
    }

    /// Whether the request names `key`, even with `null` (which clears the copied value).
    fn sets(&self, key: &str) -> bool {
        self.settings.contains_key(key)
    }

    fn shards(&self) -> QuorixResult<Option<u32>> {
        match self.settings.get("index.number_of_shards") {
            None | Some(serde_json::Value::Null) => Ok(None),
            Some(serde_json::Value::Number(n)) => n
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .map(Some)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "invalid integer value for [index.number_of_shards]".to_owned(),
                }),
            Some(serde_json::Value::String(s)) => {
                s.trim()
                    .parse::<u32>()
                    .map(Some)
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!(
                            "Failed to parse value [{s}] for setting [index.number_of_shards]"
                        ),
                    })
            }
            Some(_) => Err(QuorixError::IllegalArgument {
                reason: "invalid value for [index.number_of_shards]".to_owned(),
            }),
        }
    }

    fn validate(&self, target: &str) -> QuorixResult<()> {
        let mut errors: Vec<String> = Vec::new();
        if self.settings.keys().any(|k| k.starts_with("index.sort.")) {
            errors.push("can't override index sort when resizing an index".to_owned());
        }
        if self.sets("index.routing_partition_size") {
            errors.push(
                "cannot provide a routing partition size value when resizing an index".to_owned(),
            );
        }
        if self.flag("index.blocks.read_only") {
            errors.push(format!(
                "target index [{target}] will be blocked by [index.blocks.read_only=true], this will disable metadata writes and cause the shards to be unassigned"
            ));
        }
        if self.flag("index.blocks.metadata") {
            errors.push(format!(
                "target index [{target}] will be blocked by [index.blocks.metadata=true], this will disable metadata writes and cause the shards to be unassigned"
            ));
        }
        if errors.is_empty() {
            return Ok(());
        }
        let numbered: Vec<String> = errors
            .iter()
            .enumerate()
            .map(|(i, e)| format!("{}: {e};", i + 1))
            .collect();
        Err(QuorixError::ActionRequestValidation {
            reason: format!("Validation Failed: {}", numbered.join("")),
        })
    }
}

/// `IndexMetadata.getRoutingFactor` of OpenSearch; `Ok(())` when one count divides the other.
fn routing_factor(source: u32, target: u32) -> QuorixResult<()> {
    if source == target {
        return Ok(());
    }
    let (small, large, word) = if source < target {
        (source, target, "factor")
    } else {
        (target, source, "multiple")
    };
    if small == 0 || large % small != 0 || large / small <= 1 {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "the number of source shards [{source}] must be a {word} of [{target}]"
            ),
        });
    }
    Ok(())
}

/// Validates only the settings carried by a `_clone`, `_shrink`, or `_split` request body so
/// copied source settings from an older version stay lenient while bad request settings fail.
fn validate_resize_request_settings(
    settings: &BTreeMap<String, serde_json::Value>,
) -> QuorixResult<()> {
    let codec = settings.get("index.codec").and_then(|v| {
        (!v.is_null()).then(|| match v {
            serde_json::Value::String(s) => s.clone(),
            other => other.to_string(),
        })
    });
    for (key, value) in settings {
        crate::index_settings::reject_unsupported_setting(key)?;
        if !crate::index_settings::is_known(key) {
            return Err(crate::index_settings::unknown_setting(key));
        }
        if crate::index_settings::is_private(key) {
            return Err(QuorixError::Typed {
                status: 400,
                error_type: "validation_exception".to_owned(),
                reason: format!(
                    "Validation Failed: 1: private index setting [{key}] can not be set explicitly;"
                ),
                caused_by: None,
            });
        }
        if key != "index.number_of_shards"
            && key != "index.number_of_routing_shards"
            && crate::index_settings::is_final(key)
        {
            return Err(QuorixError::Typed {
                status: 400,
                error_type: "settings_exception".to_owned(),
                reason: format!("final index setting [{key}], not updateable"),
                caused_by: None,
            });
        }
        if !value.is_null() {
            let text = match value {
                serde_json::Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            if let Some(rest) = key.strip_prefix("index.analysis.normalizer.")
                && let Some((name, param)) = rest.split_once('.')
                && param == "tokenizer"
            {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("Custom normalizer [{name}] cannot configure a tokenizer"),
                });
            }
            crate::setting_values::validate_create_value(key, &text, codec.as_deref())?;
        }
    }
    Ok(())
}

/// Settings of the source that a resize copies as given (the index's own identity and the
/// number of replicas are not part of it).
fn copyable(key: &str) -> bool {
    !(key.starts_with("__quorix_")
        || matches!(
            key,
            "index.state"
                | "index.number_of_routing_shards"
                | "index.number_of_shards"
                | "index.number_of_replicas"
                | "index.uuid"
                | "index.creation_date"
                | "index.provided_name"
        )
        || key.starts_with("index.version.")
        || key.starts_with("index.resize.")
        || key.starts_with("index.analysis."))
}

/// Id, source and routing of a document that is copied to another index.
pub(crate) type CopiedDoc = (String, Vec<u8>, Option<String>);

/// The create body that makes an index like `meta` again, and its blocks, which are applied
/// once the documents are written.
pub fn snapshot_create_body(meta: &IndexMetadata) -> QuorixResult<ResizeBody> {
    let request = ResizeRequest {
        settings: BTreeMap::from([(
            "index.number_of_replicas".to_owned(),
            serde_json::Value::from(meta.settings.number_of_replicas),
        )]),
        aliases: None,
    };
    build_resize_create_body(meta, meta.settings.number_of_shards, &request)
}

/// Create body of a resize target and the blocks to apply once the documents are copied.
pub(crate) type ResizeBody = (Vec<u8>, Vec<(String, String)>);

/// Prepared target index and deferred block settings returned by
/// [`SingleNodeEngine::prepare_resize_index`].
pub type PreparedResize = (Arc<IndexMetadata>, Vec<(String, String)>);

/// The create body of the target of a resize: the mapping and settings of the source, changed by
/// the request. The blocks of the final settings come back separately, because they are applied
/// once the documents are copied.
fn build_resize_create_body(
    source_meta: &IndexMetadata,
    target_shards: u32,
    request: &ResizeRequest,
) -> QuorixResult<ResizeBody> {
    use serde_json::{Map, Value, json};
    let src = &source_meta.settings;
    let mut flat: BTreeMap<String, Value> = BTreeMap::new();
    for (key, value) in &src.extra {
        if copyable(key) {
            flat.insert(key.clone(), Value::String(value.clone()));
        }
    }
    flat.insert(
        "index.mapping.total_fields.limit".into(),
        json!(src.total_fields_limit),
    );
    flat.insert(
        "index.mapping.depth.limit".into(),
        json!(src.mapping_depth_limit),
    );
    flat.insert(
        "index.mapping.ignore_malformed".into(),
        json!(src.ignore_malformed),
    );
    flat.insert("index.mapping.coerce".into(), json!(src.coerce));
    if src.extra.contains_key("__quorix_refresh_interval_explicit") {
        let text = if src.refresh_interval_ms == u64::MAX {
            "-1".to_owned()
        } else {
            format!("{}ms", src.refresh_interval_ms)
        };
        flat.insert("index.refresh_interval".into(), Value::String(text));
    }
    for (key, value) in &request.settings {
        if value.is_null() {
            flat.remove(key);
        } else {
            flat.insert(key.clone(), value.clone());
        }
    }
    flat.remove("index.number_of_shards");
    flat.remove("index.number_of_routing_shards");

    let mut blocks = Vec::new();
    let mut settings = Map::new();
    for (key, value) in flat {
        if key.starts_with("index.blocks.") {
            let on = match &value {
                Value::Bool(b) => *b,
                Value::String(s) => s.eq_ignore_ascii_case("true"),
                _ => false,
            };
            if on {
                blocks.push((key, "true".to_owned()));
            }
        } else {
            settings.insert(key, value);
        }
    }
    settings.insert("index.number_of_shards".into(), json!(target_shards));
    if let Some(replicas) = request.settings.get("index.number_of_replicas")
        && !replicas.is_null()
    {
        settings.insert("index.number_of_replicas".into(), replicas.clone());
    }
    if let Some(raw) = src.extra.get("__quorix_analysis")
        && let Ok(analysis) = serde_json::from_str::<Value>(raw)
    {
        settings.insert("index".into(), json!({ "analysis": analysis }));
    }
    for (key, value) in &request.settings {
        if key.starts_with("index.analysis.") && !value.is_null() {
            settings.insert(key.clone(), value.clone());
        }
    }
    let mut body = Map::new();
    body.insert("settings".into(), Value::Object(settings));
    if let Some(ver) = src.extra.get(quorix_analysis::ANALYSIS_VERSION_KEY) {
        body.insert(
            quorix_analysis::ANALYSIS_VERSION_KEY.to_owned(),
            Value::String(ver.clone()),
        );
    }
    let (has_ds, has_dsq) = default_search_analyzer_flags(&src.extra);
    body.insert(
        "mappings".into(),
        serde_json::from_str(&render_mapping_json_with_analyzers(
            &source_meta.mapping,
            has_ds,
            has_dsq,
        )?)
        .unwrap_or(Value::Null),
    );
    if let Some(aliases) = &request.aliases {
        body.insert("aliases".into(), aliases.clone());
    }
    let bytes = serde_json::to_vec(&Value::Object(body)).map_err(|err| QuorixError::Internal {
        reason: format!("failed to build the target index: {err}"),
        caused_by: None,
    })?;
    Ok((bytes, blocks))
}

fn build_metadata_fields() -> [(&'static str, &'static str, bool, bool); 12] {
    [
        (
            "_data_stream_timestamp",
            "_data_stream_timestamp",
            false,
            false,
        ),
        ("_doc_count", "long", false, false),
        ("_feature", "_feature", false, false),
        ("_field_names", "_field_names", true, false),
        ("_id", "_id", true, true),
        ("_ignored", "_ignored", true, false),
        ("_index", "_index", true, true),
        ("_nested_path", "_nested_path", true, false),
        ("_routing", "_routing", true, false),
        ("_seq_no", "_seq_no", true, true),
        ("_source", "_source", false, false),
        ("_version", "_version", false, false),
    ]
}

// ---------------------------------------------------------------------------------------------
// SingleNodeEngine extended methods
// ---------------------------------------------------------------------------------------------

impl SingleNodeEngine {
    /// Closes `name` (`POST /{index}/_close`). Closed indices reject search/write with
    /// `400 index_closed_exception`, while allowing metadata, `GET`, `DELETE`, and `_open`.
    pub fn close_index(&self, name: &str) -> QuorixResult<()> {
        let is_open = self
            .store
            .current_state()
            .index_by_name(name)
            .is_some_and(|meta| !is_index_closed(meta));
        if is_open {
            match self.refresh_index(name) {
                Ok(()) => {}
                // In a cluster the primary may live on another node; the HTTP forwarder refreshes
                // shard holders before sending `_close`, and callers such as snapshot restore or
                // ISM also invoke close_index directly on the leader.
                Err(QuorixError::NoLocalCopy { .. }) if self.cluster().is_clustered() => {}
                Err(err) => return Err(err),
            }
        }
        let update = IndexSettingsUpdate::default().set_extra(INDEX_STATE_KEY, INDEX_STATE_CLOSED);
        self.update_settings(name, update)?;
        if let Ok(units) = self.shard_units(name) {
            for shard in units {
                shard.repl.lock_retained().clear_untracked();
            }
        }
        Ok(())
    }

    /// Reopens a closed index (`POST /{index}/_open`).
    pub fn open_index(&self, name: &str) -> QuorixResult<()> {
        if let Some(meta) = self.store.current_state().index_by_name(name)
            && is_index_closed(meta)
        {
            self.check_shard_limit(
                &[name],
                u64::from(meta.settings.number_of_shards)
                    * (1 + u64::from(meta.settings.number_of_replicas)),
            )?;
        }
        let update = IndexSettingsUpdate::default().remove_extra(INDEX_STATE_KEY);
        self.update_settings(name, update)?;
        Ok(())
    }

    /// Adds a block (`read`, `write`, `read_only`, `read_only_allow_delete`, `metadata`)
    /// to `name` (`PUT /{index}/_block/{block}`).
    pub fn add_block(&self, name: &str, block: &str) -> QuorixResult<()> {
        if !VALID_INDEX_BLOCKS.contains(&block) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "unknown block [{block}]; supported blocks are [{}]",
                    VALID_INDEX_BLOCKS.join(", ")
                ),
            });
        }
        let key = format!("index.blocks.{block}");
        let update = IndexSettingsUpdate::default().set_extra(key, "true");
        self.update_settings(name, update)?;
        Ok(())
    }

    /// Copies every live document from `source` to `target` (both flushed segments and buffered
    /// unrefreshed docs) and refreshes `target`, refusing to write if `target` was replaced.
    fn copy_index_docs(
        &self,
        source: &str,
        target: &str,
        target_uuid: quorix_common::IndexUuid,
    ) -> QuorixResult<u64> {
        let docs = self.collect_index_docs(source)?;
        self.write_index_docs(target, target_uuid, docs)
    }

    /// Every live document of `source` across all physical shard units, including buffered ones.
    pub(crate) fn collect_index_docs(&self, source: &str) -> QuorixResult<Vec<CopiedDoc>> {
        let src_units = self.shard_units(source)?;
        if let Some(first) = src_units.first() {
            let expected_units = self
                .store
                .current_state()
                .index_by_uuid(&first.uuid)
                .map_or(src_units.len() as u32, |meta| self.unit_count_for(meta));
            if src_units.len() != expected_units as usize {
                return Err(QuorixError::IllegalState {
                    reason: format!(
                        "cannot resize split index [{source}]: only {} of {expected_units} shard units are local on this node",
                        src_units.len()
                    ),
                });
            }
        }
        let sec = SecurityContext::unrestricted();
        let mut all_docs: Vec<CopiedDoc> = Vec::new();
        for src_shard in src_units {
            // Hold `refresh_lock` and refresh first so no concurrent `cut()` holds documents
            // outside `segments`, `unregistered_segments`, DWPT buffers, and `pending`.
            let refresh_guard = src_shard.lock_refresh();
            let is_open = {
                let state = Self::lock(&src_shard);
                check_not_closed(&state.metadata).is_ok()
            };
            if is_open {
                Self::run_refresh_with_guard(
                    &src_shard,
                    &refresh_guard,
                    self.persistence.as_deref(),
                    false,
                )?;
            }
            let mut state = Self::lock(&src_shard);
            let vmap = src_shard.pool.live_version_map();
            let mut collected: BTreeMap<String, (Vec<u8>, Option<String>)> = BTreeMap::new();
            for seg in &state.segments {
                let id_idx = seg.reader.id_primary_index(&sec);
                let mut pairs = Vec::new();
                for item in id_idx.iter() {
                    let Ok((id, entry)) = item else {
                        continue;
                    };
                    // Validate against the authoritative version (map + flushed + published) so
                    // deleted or superseded documents from out-of-order flushes are skipped.
                    let Some(live) = vmap.get_or_published(id) else {
                        continue;
                    };
                    if live.deleted
                        || live.segment_ulid != Some(seg.ulid)
                        || live.seq_no != entry.seq_no
                    {
                        continue;
                    }
                    pairs.push((id.to_owned(), entry.doc_id));
                }
                if pairs.is_empty() {
                    continue;
                }
                let doc_ids: Vec<u32> = pairs.iter().map(|(_, d)| *d).collect();
                let sources =
                    futures_lite_block_on_stored_sources(seg.reader.as_ref(), &doc_ids, &sec)?;
                for ((id, doc), src_opt) in pairs.into_iter().zip(sources) {
                    if let Some(bytes) = src_opt {
                        let routing = crate::join_field::routing_of(seg.reader.as_ref(), doc, &sec);
                        collected.insert(id, (bytes.to_vec(), routing));
                    }
                }
            }
            // Overlay auto-flushed segments that no refresh has registered yet, validating each
            // candidate with `get_or_published` so out-of-order flushes never overwrite a newer
            // retired version with an older one.
            for (ulid, _, _) in state.sink.unregistered_segments() {
                let Some(flushed) = state.sink.reader(ulid) else {
                    continue;
                };
                let reader = QsegSegmentReader::from_qseg(flushed, None, None)?;
                let id_idx = reader.id_primary_index(&sec);
                let mut pairs = Vec::new();
                for item in id_idx.iter() {
                    let Ok((id, entry)) = item else {
                        continue;
                    };
                    let Some(live) = vmap.get_or_published(id) else {
                        continue;
                    };
                    if live.deleted {
                        collected.remove(id);
                        continue;
                    }
                    if live.segment_ulid != Some(ulid) || live.seq_no != entry.seq_no {
                        continue;
                    }
                    pairs.push((id.to_owned(), entry.doc_id));
                }
                if pairs.is_empty() {
                    continue;
                }
                let doc_ids: Vec<u32> = pairs.iter().map(|(_, d)| *d).collect();
                let sources = futures_lite_block_on_stored_sources(&reader, &doc_ids, &sec)?;
                for ((id, doc), src_opt) in pairs.into_iter().zip(sources) {
                    if let Some(bytes) = src_opt {
                        let routing = crate::join_field::routing_of(&reader, doc, &sec);
                        collected.insert(id, (bytes.to_vec(), routing));
                    }
                }
            }
            // Bulk writes keep unrefreshed sources solely in DWPT buffers until flushed.
            src_shard.pool.collect_unflushed_sources(|id, seq_no, src| {
                if quorix_common::SeqNo::from_raw(seq_no)
                    .ok()
                    .is_some_and(|s| vmap.is_unflushed_at(&id, s))
                {
                    collected.insert(id, (src, None));
                }
            });
            // Overlay pending (unrefreshed) live docs (keeping any explicit routing) and remove
            // tombstoned docs per unit so the same `_id` under two routings in different units is
            // preserved. Validate against `get_or_published` so a stale pending entry never
            // overwrites a newer flushed-and-retired document.
            for (id, pending) in &state.pending {
                if let Some(entry) = vmap.get_or_published(id) {
                    if entry.deleted {
                        collected.remove(id);
                    } else if entry.seq_no.as_i64() == pending.seq_no {
                        collected.insert(
                            id.clone(),
                            (pending.source.to_vec(), pending.routing.clone()),
                        );
                    }
                }
            }
            let _ = &mut state.arena;
            all_docs.extend(
                collected
                    .into_iter()
                    .map(|(id, (src, routing))| (id, src, routing)),
            );
        }
        Ok(all_docs)
    }

    /// Clones a local index unit by unit by copying each pinned commit and its files.
    fn clone_units_via_persistence(
        &self,
        source: &str,
        src_meta: &IndexMetadata,
        target_meta: &IndexMetadata,
    ) -> QuorixResult<u64> {
        const CLONE_CHUNK: usize = 8 * 1024 * 1024;
        let persistence = self
            .persistence
            .as_ref()
            .ok_or_else(|| QuorixError::IllegalState {
                reason: "unit-by-unit clone requires disk persistence".to_owned(),
            })?;
        let unit_count = self.unit_count_for(src_meta);
        let src_units = self.shard_units(source)?;
        if src_units.len() != unit_count as usize {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "cannot clone split index [{source}]: only {} of {unit_count} shard units are local on this node",
                    src_units.len()
                ),
            });
        }
        let mut total_docs = 0u64;
        for unit in 0..unit_count {
            let src_shard = self.shard_unit(source, unit)?;
            {
                let refresh_guard = src_shard.lock_refresh();
                let mut state = Self::lock(&src_shard);
                state.commit_pending = true;
                Self::refresh_locked_with(
                    &src_shard,
                    &refresh_guard,
                    &mut state,
                    self.persistence.as_deref(),
                    true,
                )?;
            }
            let pin = persistence.pin_commit(&src_shard.name, src_shard.key)?;
            let target_key = ShardKey::new(target_meta.uuid, unit);
            let mut store = persistence.begin_recovery(&target_meta.name, target_key)?;
            for file in pin.files() {
                let mut offset = 0u64;
                while offset < file.len {
                    let want = usize::try_from(file.len - offset)
                        .map_or(CLONE_CHUNK, |rem| rem.min(CLONE_CHUNK));
                    let chunk = pin.read(&file.name, offset, want)?;
                    if chunk.is_empty() {
                        return Err(QuorixError::StorageCorruption {
                            reason: format!(
                                "source file [{}] ended at {offset} of {} bytes during clone",
                                file.name, file.len
                            ),
                            caused_by: None,
                        });
                    }
                    store.write(&file.name, offset, &chunk)?;
                    offset += chunk.len() as u64;
                }
            }
            store.seal_restored(pin.commit(), pin.files())?;

            // Quiesce the empty target unit before replacing its directory on disk.
            let stale = {
                let mut indices = self.indices.write().unwrap_or_else(|p| p.into_inner());
                indices.get_mut(&target_meta.name).and_then(|units| {
                    units
                        .iter()
                        .position(|s| s.key == target_key)
                        .map(|idx| units.remove(idx))
                })
            };
            if let Some(stale) = stale {
                stale.detach();
                drop(Self::lock(&stale));
            }
            // Install while `store` is still alive so `DiskRecoveryStore::drop` does not remove
            // the sealed staging directory before the swap.
            let rec = persistence.install_recovered(&target_meta.name, target_key)?;
            drop(store);
            drop(pin);

            let ulids: std::collections::HashMap<std::path::PathBuf, SegmentUlid> = rec
                .segment_paths
                .iter()
                .map(|(ulid, path, _, _)| (path.clone(), *ulid))
                .collect();
            let open = |path: &std::path::Path| {
                let ulid = ulids
                    .get(path)
                    .copied()
                    .ok_or_else(|| QuorixError::Internal {
                        reason: format!("segment file [{}] is not in the commit", path.display()),
                        caused_by: None,
                    })?;
                persistence
                    .open_segment_mmap(&target_meta.name, target_key, ulid)?
                    .ok_or_else(|| QuorixError::StorageCorruption {
                        reason: format!("segment file [{}] is missing", path.display()),
                        caused_by: None,
                    })
            };
            self.restore_unit_from_storage(
                &rec.name,
                target_key,
                rec.segment_paths,
                rec.live_docs,
                open,
            )?;
            self.finish_unit_recovery(
                &rec.name,
                unit,
                rec.committed_max_seq_no,
                rec.primary_term,
                rec.global_checkpoint,
                rec.wal_records,
                true,
            )?;
            let cloned_unit = self.shard_unit(&target_meta.name, unit)?;
            let st = Self::lock(&cloned_unit);
            for seg in &st.segments {
                let dead = seg
                    .reader
                    .live_docs()
                    .map_or(0, |ld| u64::from(ld.deleted_count()));
                total_docs =
                    total_docs.saturating_add(u64::from(seg.doc_count).saturating_sub(dead));
            }
        }
        Ok(total_docs)
    }

    /// Indexes `docs` into `target` (only while `target` still has `target_uuid`) and refreshes
    /// it.
    pub(crate) fn write_index_docs(
        &self,
        target: &str,
        target_uuid: quorix_common::IndexUuid,
        docs: Vec<CopiedDoc>,
    ) -> QuorixResult<u64> {
        let count = docs.len() as u64;
        for (id, src, routing) in docs {
            let opts = WriteOptions {
                refresh: RefreshPolicy::None,
                routing,
                resize_copy_target: Some(target_uuid),
                ..WriteOptions::default()
            };
            self.index_doc_canonical_by_name(target, Some(&id), &src, &opts)?;
        }
        self.refresh_index(target)?;
        Ok(count)
    }

    /// Returns the `(node_id, process_id)` identity stamped on resize owner records created by
    /// this engine.
    pub fn set_resize_identity(&self, node_id: quorix_common::NodeId, process_id: String) {
        self.resize_tracker.set_identity(node_id, process_id);
    }

    /// Builds a [`crate::engine::ResizeOwnerSpec`] for this node's current identity.
    #[must_use]
    pub fn resize_owner_spec(
        &self,
        source_uuid: quorix_common::IndexUuid,
    ) -> crate::engine::ResizeOwnerSpec {
        let (owner_node_id, owner_process_id) = self.resize_tracker.identity();
        let started_at_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX));
        crate::engine::ResizeOwnerSpec {
            source_uuid,
            owner_node_id,
            owner_process_id,
            started_at_ms,
        }
    }

    /// Marks `target_uuid` as actively resizing on this node until the returned guard drops.
    /// Must be called before proposing `CreateResizeTarget`.
    #[must_use]
    pub fn begin_resize(&self, target_uuid: quorix_common::IndexUuid) -> ActiveResizeGuard {
        self.resize_tracker.begin(target_uuid)
    }

    /// Waits up to `timeout` for the reconciler to remove `target_uuid` from committed state.
    pub async fn wait_resize_target_removed(
        &self,
        target_uuid: quorix_common::IndexUuid,
        timeout: std::time::Duration,
    ) {
        let mut rx = self.store.subscribe();
        let deadline = tokio::time::Instant::now() + timeout;
        while self
            .store
            .current_state()
            .indices
            .contains_key(&target_uuid)
        {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return;
            }
            if tokio::time::timeout(remaining, rx.changed()).await.is_err() {
                return;
            }
        }
    }

    /// Read-only check that a clustered node can enter placement version `5` without mutating
    /// cluster state (so invalid resize requests never raise placement version prematurely).
    pub fn check_resize_placement_ready(&self) -> QuorixResult<()> {
        let state = self.store.current_state();
        if !state.is_clustered_state()
            || state.placement_version >= quorix_common::RESIZE_OWNER_PLACEMENT_VERSION
        {
            return Ok(());
        }
        let lagging = lagging_resize_members(&state);
        if state.placement_version == 0 || !lagging.is_empty() {
            return Err(not_ready_for_resize_error(
                state.placement_version,
                &lagging,
            ));
        }
        Ok(())
    }

    /// Ensures a clustered node is at [`quorix_common::RESIZE_OWNER_PLACEMENT_VERSION`], raising
    /// it from `4` to `5` when every Raft member (including absent ones) supports `5`. Refuses
    /// with `ServiceUnavailable` (HTTP `503`) naming lagging members instead of falling back.
    pub fn ensure_resize_placement_version(&self) -> QuorixResult<()> {
        self.check_resize_placement_ready()?;
        let state = self.store.current_state();
        if !state.is_clustered_state()
            || state.placement_version >= quorix_common::RESIZE_OWNER_PLACEMENT_VERSION
        {
            return Ok(());
        }
        let nodes: Vec<quorix_common::NodeId> = state.nodes.keys().cloned().collect();
        match self
            .store
            .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
                version: quorix_common::RESIZE_OWNER_PLACEMENT_VERSION,
                nodes,
            }) {
            Ok(_) => Ok(()),
            Err(err) => {
                let latest = self.store.current_state();
                if latest.placement_version >= quorix_common::RESIZE_OWNER_PLACEMENT_VERSION {
                    return Ok(());
                }
                let latest_lagging = lagging_resize_members(&latest);
                if latest.placement_version == 0 || !latest_lagging.is_empty() {
                    return Err(not_ready_for_resize_error(
                        latest.placement_version,
                        &latest_lagging,
                    ));
                }
                Err(err)
            }
        }
    }

    fn validate_resize_request_inner(
        &self,
        source: &str,
        target: &str,
        body: &[u8],
        mode: TransformMode,
    ) -> QuorixResult<(Arc<IndexMetadata>, u32, ResizeRequest)> {
        validate_index_name(target)?;
        let src_meta = self.get_index_metadata(source)?;
        let request = ResizeRequest::parse(body, target)?;
        validate_resize_request_settings(&request.settings)?;
        self.check_resize_aliases(target, body)?;
        let src_shards = src_meta.settings.number_of_shards;
        let src_routing = src_meta.settings.routing_num_shards;

        if has_index_block(&src_meta, "read_only") && !request.sets("index.blocks.read_only") {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "target index [{target}] will be blocked by [index.blocks.read_only=true] which is copied from the source index [{source}], this will disable metadata writes and cause the shards to be unassigned"
                ),
            });
        }
        let requested = request.shards()?;
        if mode == TransformMode::Split && requested.is_none() {
            return Err(QuorixError::ActionRequestValidation {
                reason:
                    "Validation Failed: 1: index.number_of_shards is required for split operations;"
                        .to_owned(),
            });
        }
        let target_shards = match mode {
            TransformMode::Clone => requested.unwrap_or(src_shards),
            TransformMode::Shrink => requested.unwrap_or(1),
            TransformMode::Split => requested.unwrap_or(src_shards),
        };
        match mode {
            TransformMode::Clone if target_shards != src_shards => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "the number of target shards ({target_shards}) must be the same as the number of source shards ({src_shards})"
                    ),
                });
            }
            TransformMode::Shrink if target_shards == 0 || target_shards > src_shards => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "the number of target shards [{target_shards}] must be less that the number of source shards [{src_shards}]"
                    ),
                });
            }
            TransformMode::Shrink => routing_factor(src_shards, target_shards)?,
            TransformMode::Split if src_shards > target_shards => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "the number of source shards [{src_shards}] must be less that the number of target shards [{target_shards}]"
                    ),
                });
            }
            TransformMode::Split => {
                routing_factor(src_shards, target_shards)?;
                let routing = if src_shards == 1 {
                    target_shards
                } else {
                    src_routing
                };
                if !routing.is_multiple_of(target_shards) {
                    return Err(QuorixError::IllegalState {
                        reason: format!(
                            "the number of routing shards [{routing}] must be a multiple of the target shards [{target_shards}]"
                        ),
                    });
                }
            }
            TransformMode::Clone => {}
        }
        if request.sets("index.number_of_routing_shards")
            && !(mode == TransformMode::Split && src_shards == 1)
        {
            return Err(QuorixError::IllegalArgument {
                reason: "cannot provide index.number_of_routing_shards on resize".to_owned(),
            });
        }
        let state = self.store.current_state();
        if let Some(existing) = state.index_by_name(target) {
            return Err(QuorixError::ResourceAlreadyExists {
                reason: format!("index [{target}/{}] already exists", existing.uuid),
                resource_type: "index_or_alias".to_owned(),
                resource_id: target.to_owned(),
                index_uuid: Some(existing.uuid.to_string()),
            });
        }
        if !has_index_block(&src_meta, "write")
            && !has_index_block(&src_meta, "read_only")
            && !has_index_block(&src_meta, "read_only_allow_delete")
        {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "index {source} must block write operations to resize index. use \"index.blocks.write=true\""
                ),
            });
        }
        if mode == TransformMode::Shrink && src_shards == 1 {
            return Err(QuorixError::IllegalArgument {
                reason: "can't shrink an index with only one shard".to_owned(),
            });
        }
        if state.alias(target).is_some() {
            return Err(QuorixError::InvalidIndexName {
                index: target.to_owned(),
                reason: format!("Invalid index name [{target}], already exists as alias"),
            });
        }
        self.check_resize_placement_ready()?;
        Ok((src_meta, target_shards, request))
    }

    /// Like [`Self::validate_resize_request`], creating the target with an atomic owner record.
    ///
    /// Never falls back to untracked creation: clustered nodes must reach placement version `5`
    /// first, and standalone nodes always record their own ephemeral process id.
    pub fn prepare_resize_index_with_owner(
        &self,
        source: &str,
        target: &str,
        body: &[u8],
        mode: TransformMode,
        target_uuid: Option<quorix_common::IndexUuid>,
        owner: Option<crate::engine::ResizeOwnerSpec>,
    ) -> QuorixResult<PreparedResize> {
        let (src_meta, target_shards, request) =
            self.validate_resize_request_inner(source, target, body, mode)?;
        let src_shards = src_meta.settings.number_of_shards;
        let src_routing = src_meta.settings.routing_num_shards;

        let (create_body, blocks) = build_resize_create_body(&src_meta, target_shards, &request)?;
        let create_body = mark_resize_in_progress(create_body)?;
        self.ensure_resize_placement_version()?;
        let effective_owner = owner.unwrap_or_else(|| self.resize_owner_spec(src_meta.uuid));
        let state = self.store.current_state();
        let routing = (!(mode == TransformMode::Split && src_shards == 1)).then_some(src_routing);
        let clustered = self.cluster().is_clustered();
        let split_target = target_shards > 1
            && (mode == TransformMode::Split || src_meta.is_split())
            && quorix_common::should_split_new_index(
                target_shards,
                clustered,
                state.placement_version,
            );
        let target_meta = if split_target {
            self.create_split_index_routed_lenient_with_owner(
                target,
                &create_body,
                routing,
                target_uuid,
                Some(effective_owner),
            )?
        } else {
            self.create_index_routed_lenient_with_owner(
                target,
                &create_body,
                routing,
                target_uuid,
                Some(effective_owner),
            )?
        };
        Ok((target_meta, blocks))
    }

    /// Lifts the temporary resize marker/blocks and applies the copied write/read-only blocks
    /// to the resized target identified by `index_uuid`, always via [`ClusterStateDelta::FinishResize`].
    pub fn finish_resize_blocks_by_uuid(
        &self,
        index_uuid: quorix_common::IndexUuid,
        blocks: Vec<(String, String)>,
    ) -> QuorixResult<()> {
        let mut update = IndexSettingsUpdate::default()
            .remove_extra(RESIZE_IN_PROGRESS_KEY)
            .remove_extra("index.blocks.read")
            .remove_extra("index.blocks.write");
        for (key, value) in blocks {
            update = update.set_extra(key, value);
        }
        self.store
            .apply_delta_sync(ClusterStateDelta::FinishResize {
                target_uuid: index_uuid,
                update,
            })?;
        self.apply_cluster_state()
    }

    fn validate_and_transform_index(
        &self,
        source: &str,
        target: &str,
        body: &[u8],
        mode: TransformMode,
    ) -> QuorixResult<Arc<IndexMetadata>> {
        let src_meta = self.get_index_metadata(source)?;
        let target_uuid = quorix_common::IndexUuid::generate(&mut quorix_common::OsRng::new());
        let _guard = self.begin_resize(target_uuid);
        let owner = self.resize_owner_spec(src_meta.uuid);
        let (target_meta, blocks) = self.prepare_resize_index_with_owner(
            source,
            target,
            body,
            mode,
            Some(target_uuid),
            Some(owner),
        )?;
        let clustered = self.cluster().is_clustered();
        let cloned_directly = mode == TransformMode::Clone
            && !clustered
            && self.persistence.is_some()
            && src_meta.is_split() == target_meta.is_split()
            && self.unit_count_for(&src_meta) == self.unit_count_for(&target_meta);
        let copy_res = if cloned_directly {
            self.clone_units_via_persistence(source, &src_meta, &target_meta)
        } else {
            self.copy_index_docs(source, target, target_meta.uuid)
        };
        copy_res?;
        self.finish_resize_blocks_by_uuid(target_meta.uuid, blocks)?;
        Ok(target_meta)
    }

    /// Shrinks `source` into a new `target` index with fewer primary shards (`POST/PUT /{index}/_shrink/{target}`).
    pub fn shrink_index(
        &self,
        source: &str,
        target: &str,
        body: &[u8],
    ) -> QuorixResult<Arc<IndexMetadata>> {
        self.validate_and_transform_index(source, target, body, TransformMode::Shrink)
    }

    /// Splits `source` into a new `target` index with more primary shards (`POST/PUT /{index}/_split/{target}`).
    pub fn split_index(
        &self,
        source: &str,
        target: &str,
        body: &[u8],
    ) -> QuorixResult<Arc<IndexMetadata>> {
        self.validate_and_transform_index(source, target, body, TransformMode::Split)
    }

    /// Clones `source` into a new `target` index (`POST/PUT /{index}/_clone/{target}`).
    pub fn clone_index(
        &self,
        source: &str,
        target: &str,
        body: &[u8],
    ) -> QuorixResult<Arc<IndexMetadata>> {
        self.validate_and_transform_index(source, target, body, TransformMode::Clone)
    }

    /// Force-merges `targets` (`POST /_forcemerge`, `POST /{index}/_forcemerge`).
    pub fn forcemerge_indices(
        &self,
        targets: &[String],
        max_num_segments: Option<u64>,
        only_expunge_deletes: bool,
        flush: bool,
    ) -> QuorixResult<ForceMergeOutcome> {
        let mut total = 0u64;
        let mut successful = 0u64;
        for name in targets {
            let shard = self.shard(name)?;
            let state = Self::lock(&shard);
            check_not_closed(&state.metadata)?;
        }
        for name in targets {
            for shard in self.shard_units(name)? {
                total += 1;
                self.forcemerge_shard(&shard, max_num_segments, only_expunge_deletes, flush)?;
                successful += 1;
            }
        }
        Ok(ForceMergeOutcome {
            shards_total: total,
            shards_successful: successful,
        })
    }

    /// Force-merges a single physical shard unit identified by `key`.
    pub fn forcemerge_unit(
        &self,
        key: ShardKey,
        name: &str,
        max_num_segments: Option<u64>,
        only_expunge_deletes: bool,
        flush: bool,
    ) -> QuorixResult<()> {
        let shard = self.shard_unit(name, key.shard)?;
        if shard.key != key {
            return Err(QuorixError::NoLocalCopy {
                index: format!("{name}[{}]", key.shard),
            });
        }
        {
            let state = Self::lock(&shard);
            check_not_closed(&state.metadata)?;
        }
        self.forcemerge_shard(&shard, max_num_segments, only_expunge_deletes, flush)
    }

    /// Clears in-memory caches for `targets` (`POST /_cache/clear`).
    pub fn clear_cache(&self, targets: &[String]) -> QuorixResult<u64> {
        let mut total = 0u64;
        for name in targets {
            let _ = self.shard(name)?;
            let meta = self.get_index_metadata(name)?;
            total += u64::from(meta.settings.number_of_shards);
        }
        self.clear_request_cache();
        Ok(total)
    }

    /// Clears in-memory caches for a single physical shard unit identified by `key`.
    pub fn clear_cache_unit(&self, key: ShardKey, name: &str) -> QuorixResult<u64> {
        let shard = self.shard_unit(name, key.shard)?;
        if shard.key != key {
            return Err(QuorixError::NoLocalCopy {
                index: format!("{name}[{}]", key.shard),
            });
        }
        self.clear_request_cache();
        Ok(1)
    }

    /// Resolves indices, aliases, and data streams matching `name` (`GET /_resolve/index/{name}`).
    #[must_use]
    pub fn resolve_index_info(
        &self,
        name: &str,
        opts: &quorix_index::IndicesOptions,
    ) -> ResolvedIndexInfo {
        let state = self.store.current_state();
        let patterns: Vec<&str> = name
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        let matches = |candidate: &str| {
            patterns
                .iter()
                .any(|p| *p == "*" || *p == "_all" || wildcard_match(p, candidate))
        };

        let mut indices = Vec::new();
        for (idx_name, meta) in state.indices_by_name.iter() {
            if !matches(idx_name) {
                continue;
            }
            let Some(m) = state.index_by_uuid(meta) else {
                continue;
            };
            let closed = is_index_closed(m);
            let hidden = idx_name.starts_with(".ds-")
                || m.settings
                    .extra
                    .get("index.hidden")
                    .is_some_and(|v| v == "true");
            // A name given as is stays in; wildcards follow `expand_wildcards`.
            let named = patterns.iter().any(|p| p == idx_name);
            let shown = named
                || ((if closed {
                    opts.expand_closed
                } else {
                    opts.expand_open
                }) && (!hidden || opts.expand_hidden));
            if !shown {
                continue;
            }
            let mut attributes = vec![if closed { "closed" } else { "open" }];
            if hidden {
                attributes.insert(0, "hidden");
            }
            let mut index_aliases: Vec<String> = state
                .aliases
                .iter()
                .filter(|(_, bindings)| bindings.contains_key(idx_name))
                .map(|(alias, _)| alias.clone())
                .collect();
            index_aliases.sort();
            indices.push(ResolvedIndexEntry {
                data_stream: state
                    .data_streams
                    .values()
                    .find(|ds| ds.backing_indices.contains(idx_name))
                    .map(|ds| ds.name.clone()),
                name: idx_name.clone(),
                attributes,
                aliases: index_aliases,
            });
        }
        indices.sort_by(|a, b| a.name.cmp(&b.name));

        let mut aliases = Vec::new();
        for (alias_name, bindings) in state.aliases.iter() {
            let hidden = !bindings.is_empty()
                && bindings
                    .values()
                    .all(|definition| definition.is_hidden == Some(true));
            let named = patterns.iter().any(|p| p == alias_name);
            if matches(alias_name) && (named || opts.expand_hidden || !hidden) {
                let mut targets: Vec<String> = bindings.keys().cloned().collect();
                targets.sort();
                aliases.push(ResolvedAliasEntry {
                    name: alias_name.clone(),
                    indices: targets,
                });
            }
        }
        aliases.sort_by(|a, b| a.name.cmp(&b.name));

        let mut data_streams = Vec::new();
        for (ds_name, ds) in state.data_streams.iter() {
            if matches(ds_name) {
                data_streams.push(ResolvedDataStreamEntry {
                    name: ds_name.clone(),
                    backing_indices: ds.backing_indices.clone(),
                    timestamp_field: ds.timestamp_field.clone(),
                });
            }
        }
        data_streams.sort_by(|a, b| a.name.cmp(&b.name));

        ResolvedIndexInfo {
            indices,
            aliases,
            data_streams,
        }
    }

    /// Returns FLS-filtered field mappings for `targets` matching `field_patterns`.
    pub fn field_mappings(
        &self,
        targets: &[String],
        field_patterns: &[String],
        sec: &SecurityContext,
    ) -> QuorixResult<BTreeMap<String, BTreeMap<String, FieldMapping>>> {
        let mut out = BTreeMap::new();
        for name in targets {
            let meta = self.get_index_metadata(name)?;
            let rules = crate::field_rules::FieldRules::for_index(self, sec, name);
            let mut flat = BTreeMap::new();
            collect_flat_fields("", &meta.mapping.fields, &mut flat);
            let mut index_fields = BTreeMap::new();
            for (path, fm) in flat {
                if !fm.sub_fields.is_empty() && matches!(fm.field_type, FieldType::Nested) {
                    continue;
                }
                if !rules.is_visible_in_mapping(&meta.mapping, &path) {
                    continue;
                }
                if matches_any_glob(&path, field_patterns) {
                    index_fields.insert(path, fm.clone());
                }
            }
            out.insert(name.clone(), index_fields);
        }
        Ok(out)
    }

    /// Computes merged field capabilities across `targets`, strictly enforcing FLS via `sec`.
    pub fn field_caps(
        &self,
        targets: &[String],
        field_patterns: &[String],
        sec: &SecurityContext,
    ) -> QuorixResult<FieldCapsResult> {
        // Track per-(field, type) presence across target indices.
        #[derive(Default)]
        struct Acc {
            searchable_indices: BTreeSet<String>,
            non_searchable_indices: BTreeSet<String>,
            aggregatable_indices: BTreeSet<String>,
            non_aggregatable_indices: BTreeSet<String>,
            meta: BTreeMap<String, BTreeSet<String>>,
        }

        let mut merged: BTreeMap<String, BTreeMap<String, Acc>> = BTreeMap::new();
        let all_indices: Vec<String> = targets.to_vec();

        // Metadata fields (present on every index and visible to everyone).
        for (field, ftype, searchable, aggregatable) in build_metadata_fields() {
            let hidden = crate::field_rules::is_metadata_field_hidden(sec, field);
            // Without an index there is nothing to describe.
            if all_indices.is_empty() || hidden || !matches_any_glob(field, field_patterns) {
                continue;
            }
            let acc = merged
                .entry(field.to_owned())
                .or_default()
                .entry(ftype.to_owned())
                .or_default();
            for idx in &all_indices {
                if searchable {
                    acc.searchable_indices.insert(idx.clone());
                } else {
                    acc.non_searchable_indices.insert(idx.clone());
                }
                if aggregatable {
                    acc.aggregatable_indices.insert(idx.clone());
                } else {
                    acc.non_aggregatable_indices.insert(idx.clone());
                }
            }
        }

        for name in targets {
            let meta = self.get_index_metadata(name)?;
            let rules = crate::field_rules::FieldRules::for_index(self, sec, name);
            let mut flat = BTreeMap::new();
            collect_flat_fields("", &meta.mapping.fields, &mut flat);
            let mut nested_parents_to_add: BTreeMap<String, &'static str> = BTreeMap::new();
            // A requested path under a `flat_object` that is not itself mapped is reported as the
            // `flat_object` it belongs to.
            for pattern in field_patterns {
                if pattern.contains(['*', '?']) || flat.contains_key(pattern) {
                    continue;
                }
                let mut rest = pattern.as_str();
                while let Some(dot) = rest.rfind('.') {
                    rest = &rest[..dot];
                    if let Some(pfm) = flat.get(rest)
                        && pfm.field_type == FieldType::FlatObject
                    {
                        let fm: &FieldMapping = pfm;
                        flat.insert(pattern.clone(), fm);
                        break;
                    }
                }
            }
            for (path, fm) in flat {
                if !rules.is_visible_in_mapping(&meta.mapping, &path)
                    || !matches_any_glob(&path, field_patterns)
                {
                    continue;
                }
                // OpenSearch includes ancestor `nested` and `object` fields whenever a child
                // field is matched.
                let mut rest = path.as_str();
                while let Some(dot) = rest.rfind('.') {
                    let parent = &rest[..dot];
                    if let Some(pfm) = meta.mapping.get_field_path(parent)
                        && matches!(pfm.field_type, FieldType::Nested | FieldType::Object)
                        && rules.allows_object_or_descendant(parent)
                        && !inside_disabled_objects(&meta.mapping, parent)
                    {
                        let kind = if pfm.field_type == FieldType::Nested {
                            "nested"
                        } else {
                            "object"
                        };
                        nested_parents_to_add.insert(parent.to_owned(), kind);
                    }
                    rest = parent;
                }
                // An alias reports the type and capabilities of its target.
                let fm = if fm.field_type == FieldType::Alias {
                    fm.alias_path
                        .as_deref()
                        .and_then(|target| meta.mapping.get_field_path(target))
                        .unwrap_or(fm)
                } else {
                    fm
                };
                let ftype = if fm.field_type == FieldType::TokenCount {
                    "integer"
                } else {
                    field_type_name(&fm.field_type)
                };
                let (type_searchable, type_aggregatable) =
                    field_capabilities_for_type(&fm.field_type);
                let searchable = type_searchable && fm.indexed;
                let aggregatable = type_aggregatable && fm.doc_values;
                let acc = merged
                    .entry(path)
                    .or_default()
                    .entry(ftype.to_owned())
                    .or_default();
                if let Some(user_meta) = &fm.meta {
                    for (k, v) in user_meta {
                        if !k.starts_with("__quorix_") {
                            acc.meta.entry(k.clone()).or_default().insert(v.clone());
                        }
                    }
                }
                if searchable {
                    acc.searchable_indices.insert(name.clone());
                } else {
                    acc.non_searchable_indices.insert(name.clone());
                }
                if aggregatable {
                    acc.aggregatable_indices.insert(name.clone());
                } else {
                    acc.non_aggregatable_indices.insert(name.clone());
                }
            }
            for (parent, kind) in nested_parents_to_add {
                let acc = merged
                    .entry(parent)
                    .or_default()
                    .entry(kind.to_owned())
                    .or_default();
                acc.non_searchable_indices.insert(name.clone());
                acc.non_aggregatable_indices.insert(name.clone());
            }
        }

        let mut result: BTreeMap<String, BTreeMap<String, FieldCapEntry>> = BTreeMap::new();
        for (field, types) in merged {
            let mut type_map = BTreeMap::new();
            for (ftype, acc) in types {
                let mut indices: BTreeSet<String> = BTreeSet::new();
                indices.extend(acc.searchable_indices.iter().cloned());
                indices.extend(acc.non_searchable_indices.iter().cloned());
                indices.extend(acc.aggregatable_indices.iter().cloned());
                indices.extend(acc.non_aggregatable_indices.iter().cloned());

                // A field is searchable (aggregatable) only when every index agrees.
                let searchable = acc.non_searchable_indices.is_empty();
                let aggregatable = acc.non_aggregatable_indices.is_empty();
                type_map.insert(
                    ftype.clone(),
                    FieldCapEntry {
                        field_type: ftype,
                        searchable,
                        aggregatable,
                        indices: indices.into_iter().collect(),
                        non_searchable_indices: acc.non_searchable_indices.into_iter().collect(),
                        non_aggregatable_indices: acc
                            .non_aggregatable_indices
                            .into_iter()
                            .collect(),
                        meta: acc.meta,
                    },
                );
            }
            result.insert(field, type_map);
        }

        Ok((all_indices, result))
    }

    /// Fails where a search of `index` could not build `query` (`dsl` is its JSON).
    fn check_buildable(
        &self,
        index: &str,
        meta: &IndexMetadata,
        query: &Query,
        dsl: &str,
        sec: &SecurityContext,
    ) -> QuorixResult<()> {
        let rules = crate::field_rules::FieldRules::for_index(self, sec, index);
        let ranges = crate::range_strict::collect(dsl.as_bytes());
        crate::range_strict::check(&rules.visible_mapping(&meta.mapping), &ranges)?;
        // A strict query string fails on a value its field cannot hold. The mapping tells the type, also
        // of documents that no refresh has made searchable yet.
        let Query::QueryString(strict) = query else {
            return Ok(());
        };
        if strict.lenient != Some(false) {
            return Ok(());
        }
        let analyzers = self.analyzers_for_index(index);
        let clauses =
            quorix_query::parse_query_string(strict, &[], rules.as_security_context(), &analyzers)?;
        quorix_query::reject_unfit_values(&clauses, &|field| {
            if !rules.is_allowed(field) {
                return None;
            }
            meta.mapping
                .get_field_path(field)
                .map(|f| f.field_type.as_str().to_owned())
        })
    }

    /// Validates a query across `targets` (`GET/POST /_validate/query`). `query_dsl` is the query
    /// JSON, or the message of the failure to read the request.
    pub fn validate_query(
        &self,
        targets: &[String],
        query_dsl: &Result<String, String>,
        explain: bool,
        rewrite: bool,
        all_shards: bool,
        sec: &SecurityContext,
    ) -> ValidateQueryResult {
        self.validate_query_units(
            targets,
            query_dsl,
            explain,
            rewrite,
            all_shards,
            &BTreeMap::new(),
            sec,
        )
    }

    /// Validates a query across `targets`, restricting split indices to `requested_units` when
    /// provided (one entry per unit when `all_shards=true`, otherwise one unit).
    #[allow(clippy::too_many_arguments)]
    pub fn validate_query_units(
        &self,
        targets: &[String],
        query_dsl: &Result<String, String>,
        explain: bool,
        rewrite: bool,
        all_shards: bool,
        requested_units: &BTreeMap<String, Vec<u32>>,
        sec: &SecurityContext,
    ) -> ValidateQueryResult {
        let parsed: Result<Query, String> = match query_dsl {
            Ok(dsl) => quorix_query::sltr::scoped(self.sltr_resolver(sec), || parse_query_dsl(dsl))
                .map_err(|e| crate::field_query_checks::exception_text(&e)),
            Err(message) => Err(message.clone()),
        };
        // A shard without an allocated copy is counted and did not answer.
        let state = self.store.current_state();
        let placement = self.placement();
        let target_units: Vec<Option<Vec<u32>>> = targets
            .iter()
            .map(|idx| {
                if let Some(req) = requested_units.get(idx) {
                    return Some(if all_shards {
                        req.clone()
                    } else {
                        req.first().copied().into_iter().collect()
                    });
                }
                let meta = state.index_by_name(idx)?;
                if meta.is_split() {
                    let count = self.unit_count_for(meta);
                    return Some(if all_shards {
                        (0..count).collect()
                    } else {
                        let first_active = (0..count)
                            .find(|&u| {
                                meta.unit_allocation(u).is_some_and(|a| {
                                    (a.primary.is_none()
                                        && a.in_sync.is_empty()
                                        && a.recovering.is_empty())
                                        || !a.in_sync.is_empty()
                                })
                            })
                            .unwrap_or(0);
                        vec![first_active]
                    });
                }
                None
            })
            .collect();
        // Every shard answers with `all_shards`, else one shard of each index.
        let shard_counts: Vec<u32> = targets
            .iter()
            .zip(&target_units)
            .map(|(idx, units)| {
                if let Some(list) = units {
                    return list.len() as u32;
                }
                if !all_shards {
                    return 1;
                }
                self.shard(idx).ok().map_or(1, |shard| {
                    Self::lock(&shard).metadata.settings.number_of_shards.max(1)
                })
            })
            .collect();
        let total: u64 = shard_counts.iter().map(|&n| u64::from(n)).sum();
        let answering: u64 = targets
            .iter()
            .zip(&shard_counts)
            .zip(&target_units)
            .map(|((index, &n), units)| {
                let Some(meta) = state.index_by_name(index) else {
                    return u64::from(n);
                };
                if placement.none_active(meta.uuid) {
                    return 0;
                }
                if let Some(list) = units
                    && meta.is_split()
                {
                    return list
                        .iter()
                        .filter(|&&u| {
                            meta.unit_allocation(u).is_none_or(|a| {
                                (a.primary.is_none()
                                    && a.in_sync.is_empty()
                                    && a.recovering.is_empty())
                                    || !a.in_sync.is_empty()
                            })
                        })
                        .count() as u64;
                }
                u64::from(n)
            })
            .sum();
        let mut query = match parsed {
            Ok(query) => query,
            Err(message) => {
                return ValidateQueryResult {
                    valid: false,
                    shards_total: total,
                    shards_successful: answering,
                    explanations: Vec::new(),
                    rewritten: None,
                    error: explain.then_some(message),
                };
            }
        };
        let expensive_errors: Vec<Option<String>> = targets
            .iter()
            .map(|idx| {
                let rules = crate::field_rules::FieldRules::for_index(self, sec, idx);
                let meta = self
                    .shard(idx)
                    .ok()
                    .map(|shard| Arc::clone(&Self::lock(&shard).metadata));
                let registry = self.analyzers_for_index(idx);
                if let Some(meta) = meta.as_deref()
                    && let Err(err) =
                        crate::field_query_checks::check_against_mapping(meta, &query, &rules)
                {
                    return Some(crate::field_query_checks::exception_text(&err));
                }
                // What only building the query finds: date bounds and the values in a query string.
                if let Some(meta) = meta.as_deref()
                    && let Ok(dsl) = query_dsl
                    && let Err(err) = self.check_buildable(idx, meta, &query, dsl, sec)
                {
                    return Some(crate::field_query_checks::exception_text(&err));
                }
                if let Err(err) = quorix_search::rewrite_neural_sparse_queries_with_analyzers(
                    &query,
                    Some(&registry),
                    None,
                ) && !matches!(err, QuorixError::IllegalArgument { ref reason } if reason.contains("cannot be called"))
                {
                    return Some(crate::field_query_checks::exception_text(&err));
                }
                // The limits of every index apply to the query as they do to a search.
                let limits = crate::search_limits::Limits::of(self, std::slice::from_ref(idx));
                if let Err(err) = crate::search_limits::check_query(&query, &limits) {
                    return Some(match err {
                        QuorixError::QueryShard { reason, .. } => reason,
                        other => other.to_string(),
                    });
                }
                if self.allow_expensive_queries() {
                    return None;
                }
                let index = std::slice::from_ref(idx);
                let string_field = |f: &str| self.field_kind_sec(index, f, sec);
                let mut probe = query.clone();
                crate::search_limits::forbid_expensive_query_strings(&mut probe);
                crate::search_limits::check_expensive(&probe, &string_field)
                    .err()
                    .map(|e| match QuorixError::query_creation_failed(e) {
                        QuorixError::QueryShard { reason, .. } => reason,
                        other => other.to_string(),
                    })
            })
            .collect();
        if !self.allow_expensive_queries() {
            crate::search_limits::forbid_expensive_query_strings(&mut query);
        }
        let all_valid = expensive_errors.iter().all(Option::is_none);
        let explanations = if explain || rewrite || all_shards {
            let mut out = Vec::new();
            for (((idx, failure), &shards), units) in targets
                .iter()
                .zip(&expensive_errors)
                .zip(&shard_counts)
                .zip(&target_units)
            {
                let rules = crate::field_rules::FieldRules::for_index(self, sec, idx);
                let idx_sec = rules.as_security_context();
                let meta = self
                    .shard(idx)
                    .ok()
                    .map(|shard| Arc::clone(&Self::lock(&shard).metadata));
                let registry = self.analyzers_for_index(idx);
                if let Some(list) = units {
                    for &unit in list {
                        let explanation = match (&meta, failure) {
                            (Some(meta), None) => {
                                let mut resolved = quorix_index::ResolvedTarget {
                                    indices: vec![idx.clone()],
                                    ..quorix_index::ResolvedTarget::default()
                                };
                                resolved
                                    .index_shards
                                    .insert(idx.clone(), BTreeSet::from([unit]));
                                let scope = self.open_search_scope(resolved).ok();
                                let segments: Vec<&dyn SegmentReader> = scope
                                    .iter()
                                    .flat_map(|scope| scope.snapshot.segments.iter())
                                    .map(AsRef::as_ref)
                                    .collect();
                                let mut unit_query = query.clone();
                                if let Some(scope) = &scope {
                                    let _ = self.rewrite_index_field(
                                        scope,
                                        0,
                                        &mut unit_query,
                                        idx_sec,
                                    );
                                }
                                let unit_query = crate::engine::rewrite_query_for_index_with_rules(
                                    &unit_query,
                                    &meta.mapping,
                                    Some(idx_sec),
                                )
                                .unwrap_or(unit_query);
                                let unit_query =
                                    quorix_search::rewrite_neural_sparse_queries_with_analyzers(
                                        &unit_query,
                                        Some(&registry),
                                        None,
                                    )
                                    .map(|(q, _)| q)
                                    .unwrap_or(unit_query);
                                quorix_search::lucene::query_text(
                                    &unit_query,
                                    &meta.mapping,
                                    &segments,
                                    idx_sec,
                                    &registry,
                                )
                            }
                            _ => String::new(),
                        };
                        out.push(ValidateQueryExplanation {
                            index: idx.clone(),
                            shard: all_shards.then_some(unit),
                            valid: failure.is_none(),
                            explanation,
                            error: failure.clone(),
                        });
                    }
                    continue;
                }
                let explanation = match (&meta, failure) {
                    (Some(meta), None) => {
                        // Default fields of a query string are the ones the user can see.
                        let scope = self.open_targets(std::slice::from_ref(idx)).ok();
                        let segments: Vec<&dyn SegmentReader> = scope
                            .iter()
                            .flat_map(|scope| scope.snapshot.segments.iter())
                            .map(AsRef::as_ref)
                            .collect();
                        let mut query = query.clone();
                        if let Some(scope) = &scope {
                            // A failure shows when the query runs.
                            let _ = self.rewrite_index_field(scope, 0, &mut query, idx_sec);
                        }
                        let query = crate::engine::rewrite_query_for_index_with_rules(
                            &query,
                            &meta.mapping,
                            Some(idx_sec),
                        )
                        .unwrap_or(query);
                        let query = quorix_search::rewrite_neural_sparse_queries_with_analyzers(
                            &query,
                            Some(&registry),
                            None,
                        )
                        .map(|(q, _)| q)
                        .unwrap_or(query);
                        quorix_search::lucene::query_text(
                            &query,
                            &meta.mapping,
                            &segments,
                            idx_sec,
                            &registry,
                        )
                    }
                    _ => String::new(),
                };
                for shard in 0..shards {
                    out.push(ValidateQueryExplanation {
                        index: idx.clone(),
                        shard: all_shards.then_some(shard),
                        valid: failure.is_none(),
                        explanation: explanation.clone(),
                        error: failure.clone(),
                    });
                }
            }
            out
        } else {
            Vec::new()
        };
        ValidateQueryResult {
            valid: all_valid,
            shards_total: total,
            shards_successful: answering,
            explanations,
            rewritten: None,
            error: None,
        }
    }

    /// Explains how `query_dsl` scores document `(index, id)` using `quorix_search::explain_document`.
    pub fn explain_doc(
        &self,
        index: &str,
        id: &str,
        routing: Option<&str>,
        query_dsl: &str,
        sec: &SecurityContext,
    ) -> QuorixResult<ExplainDocResult> {
        self.check_primaries_of(index, |name| {
            format!("explain [{name}][{id}]: routing [null]")
        })?;
        let routing = self.read_routing(index, routing)?;
        let shard = self.shard_for_doc(index, id, routing.as_deref())?;
        let meta = {
            let state = Self::lock(&shard);
            check_read_allowed(&state.metadata)?;
            Arc::clone(&state.metadata)
        };
        let split = self.unit_count_for(&meta) > 1;
        crate::routing_ops::check_read(&meta, id, routing.as_deref())?;
        let mut resolved = quorix_index::ResolvedTarget {
            indices: vec![shard.name.clone()],
            ..quorix_index::ResolvedTarget::default()
        };
        if split {
            resolved
                .index_shards
                .insert(shard.name.clone(), BTreeSet::from([shard.key.shard]));
        }
        let scope = Arc::new(self.open_search_scope(resolved)?);
        let (scope, sec) = self.limit_scope(scope, sec)?;
        let sec = &sec;
        let readers = &scope.snapshot.segments;
        let mut query =
            quorix_query::sltr::scoped(self.sltr_resolver(sec), || parse_query_dsl(query_dsl))?;
        if !self.allow_expensive_queries() {
            let index = std::slice::from_ref(&shard.name);
            let string_field = |f: &str| self.field_kind_sec(index, f, sec);
            crate::search_limits::check_expensive(&query, &string_field)
                .map_err(QuorixError::query_creation_failed)?;
            crate::search_limits::forbid_expensive_query_strings(&mut query);
        }
        let seg_refs: Vec<&dyn SegmentReader> = readers.iter().map(AsRef::as_ref).collect();

        // Find live `(segment_idx, doc_id)` matching `_id`.
        let mut found: Option<(usize, u32)> = None;
        for (seg_idx, seg) in readers.iter().enumerate() {
            if let Some(entry) = seg.id_primary_index(sec).lookup(id) {
                found = Some((seg_idx, entry.doc_id));
            }
        }

        if !split && let Some((seg_idx, doc_id)) = found {
            let stored = crate::join_field::routing_of(
                readers[seg_idx].as_ref(),
                doc_id,
                &SecurityContext::unrestricted(),
            );
            if crate::routing_ops::misrouted(&meta, id, stored.as_deref(), routing.as_deref()) {
                found = None;
            }
        }
        let Some((seg_idx, doc_id)) = found else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "document".to_owned(),
                resource_id: id.to_owned(),
                reason: format!("document [{id}] not found in index [{}]", meta.name),
            });
        };

        // Through a filtered alias the document matches only if it passes the filter, as in a search.
        let target = self.resolve_search_targets(Some(index), false, false)?;
        query =
            crate::engine::wrap_query_with_alias_filters(&query, target.filters_for(&shard.name))?;
        let analyzers = self.analyzers_for_index(&meta.name);
        let rules = scope.rules_for(0, sec);
        // The query a search of this index runs.
        self.rewrite_index_field(&scope, 0, &mut query, sec)?;
        let query =
            crate::engine::rewrite_query_for_index_with_rules(&query, &meta.mapping, Some(rules))?;
        let visible =
            crate::field_rules::FieldRules::from_resolved(rules).visible_mapping(&meta.mapping);
        let query = self.rewrite_neural_for_search_with_mapping_and_analyzers(
            &query,
            Some(visible.as_mapping()),
            Some(&analyzers),
            false,
        )?;
        let cancel = quorix_common::CancellationToken::new();
        let breakers = self.breaker_registry();
        let query = quorix_query::rewrite_knn_on_shard(
            query,
            &quorix_query::KnnRewriteContext {
                segments: &seg_refs,
                sec,
                analyzers: &analyzers,
                cancel: &cancel,
                breakers: Some(&breakers),
                keep_explain_meta: true,
                index_ef_search: None,
            },
        )?;
        let plan = quorix_query::PreparedShardPlan::prepare_unfolded(
            &query,
            &seg_refs,
            &seg_refs,
            sec,
            &analyzers,
            quorix_query::Bm25Params::default(),
        )?;
        // Whether the document matches comes from running the query on it, not from the score.
        let scored = self.coordinator.score_docs(
            readers,
            &query,
            &[(seg_idx, doc_id)],
            &analyzers,
            sec,
            cancel,
        )?;
        let visible = self.visible_mapping(rules, &meta);
        let explanation = quorix_search::explain_document(
            &plan,
            readers[seg_idx].as_ref(),
            doc_id,
            scored.first().copied().flatten(),
            Some(&visible),
            rules,
            &analyzers,
        );
        let matched = scored.first().is_some_and(Option::is_some);
        Ok(ExplainDocResult {
            index: meta.name.clone(),
            id: id.to_owned(),
            matched,
            explanation,
        })
    }

    /// Returns segment metadata for `targets` (`GET /_segments`).
    pub fn segments_info(&self, targets: &[String]) -> QuorixResult<Vec<IndexSegmentsInfo>> {
        let mut out = Vec::with_capacity(targets.len());
        for name in targets {
            let units = self.shard_units(name)?;
            let index_name = units[0].name.clone();
            let mut total_docs = 0u64;
            let mut segments = Vec::new();
            let mut by_unit = Vec::with_capacity(units.len());
            for shard in units {
                let state = Self::lock(&shard);
                let mut unit_segments = Vec::with_capacity(state.segments.len());
                for seg in &state.segments {
                    let num_docs = u64::from(seg.doc_count);
                    total_docs += num_docs;
                    let entry = SegmentInfoEntry {
                        name: format!("_{}", seg.ulid),
                        num_docs,
                        deleted_docs: 0,
                        size_in_bytes: seg.qseg_bytes_len,
                        memory_in_bytes: 0,
                        committed: true,
                        search: true,
                        version: "10.6.0".to_owned(),
                        compound: true,
                    };
                    segments.push(entry.clone());
                    unit_segments.push(entry);
                }
                by_unit.push(ShardSegmentsInfo {
                    shard: shard.key.shard,
                    segments: unit_segments,
                });
            }
            out.push(IndexSegmentsInfo {
                index: index_name,
                num_docs: total_docs,
                segments,
                by_unit,
            });
        }
        Ok(out)
    }

    /// Returns recovery metadata for `targets` (`GET /_recovery`).
    pub fn recovery_info(&self, targets: &[String]) -> QuorixResult<Vec<IndexRecoveryInfo>> {
        let mut out = Vec::with_capacity(targets.len());
        for name in targets {
            let units = self.shard_units(name)?;
            let index_name = units[0].name.clone();
            let mut num_docs = 0u64;
            let mut size_in_bytes = 0u64;
            let mut unit_bytes = BTreeMap::new();
            let mut closed = false;
            for shard in units {
                let state = Self::lock(&shard);
                num_docs += state
                    .segments
                    .iter()
                    .map(|s| u64::from(s.doc_count))
                    .sum::<u64>();
                size_in_bytes = size_in_bytes.saturating_add(state.store_size_bytes());
                unit_bytes.insert(shard.key.shard, state.store_size_bytes());
                closed |= is_index_closed(&state.metadata);
            }
            out.push(IndexRecoveryInfo {
                index: index_name,
                num_docs,
                size_in_bytes,
                unit_bytes,
                closed,
            });
        }
        Ok(out)
    }

    /// Returns shard store metadata for `targets` (`GET /_shard_stores`).
    pub fn shard_stores_info(&self, targets: &[String]) -> QuorixResult<Vec<IndexShardStoreInfo>> {
        let mut out = Vec::with_capacity(targets.len());
        for name in targets {
            let shard = self.shard(name)?;
            let state = Self::lock(&shard);
            out.push(IndexShardStoreInfo {
                index: shard.name.clone(),
                uuid: shard.uuid.to_string(),
                closed: is_index_closed(&state.metadata),
            });
        }
        Ok(out)
    }

    /// Returns upgrade status metadata for `targets` (`GET/POST /_upgrade`).
    pub fn upgrade_info(&self, targets: &[String]) -> QuorixResult<Vec<IndexUpgradeInfo>> {
        let mut out = Vec::with_capacity(targets.len());
        for name in targets {
            let units = self.shard_units(name)?;
            let index_name = units[0].name.clone();
            let mut size_in_bytes = 0u64;
            for shard in units {
                let state = Self::lock(&shard);
                size_in_bytes = size_in_bytes.saturating_add(state.store_size_bytes());
            }
            out.push(IndexUpgradeInfo {
                index: index_name,
                size_in_bytes,
                size_to_sync_in_bytes: 0,
                size_in_bytes_upgraded: 0,
            });
        }
        Ok(out)
    }

    /// Computes per-index and per-field store size estimates (`_disk_usage` helper;
    /// note: `_disk_usage` is not currently present in `OPENAPI_ROUTES`).
    pub fn disk_usage(&self, targets: &[String]) -> QuorixResult<Vec<IndexDiskUsage>> {
        let mut out = Vec::with_capacity(targets.len());
        for name in targets {
            let units = self.shard_units(name)?;
            let index_name = units[0].name.clone();
            let metadata = Self::lock(&units[0]).metadata.clone();
            let mut flat = BTreeMap::new();
            collect_flat_fields("", &metadata.mapping.fields, &mut flat);
            let mut store_size_bytes = 0u64;
            let mut doc_count = 0u64;
            for shard in &units {
                let state = Self::lock(shard);
                store_size_bytes = store_size_bytes.saturating_add(state.store_size_bytes());
                doc_count += state
                    .segments
                    .iter()
                    .map(|s| u64::from(s.doc_count))
                    .sum::<u64>();
            }
            let field_count = flat.len().max(1) as u64;
            let per_field = store_size_bytes / field_count;
            let fields = flat
                .into_keys()
                .map(|field| FieldDiskUsage {
                    field,
                    total_in_bytes: per_field,
                })
                .collect();
            out.push(IndexDiskUsage {
                index: index_name,
                store_size_in_bytes: store_size_bytes,
                doc_count,
                fields,
            });
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransformMode {
    Shrink,
    Split,
    Clone,
}

/// Tracks active resize target UUIDs on one node so the level-triggered reconciler removes only
/// targets that are no longer running here.
pub struct ResizeTracker {
    identity: std::sync::RwLock<(quorix_common::NodeId, String)>,
    active: std::sync::Mutex<std::collections::HashSet<quorix_common::IndexUuid>>,
    notify: Arc<tokio::sync::Notify>,
}

impl ResizeTracker {
    /// Creates a new tracker for `(node_id, process_id)`.
    #[must_use]
    pub fn new(node_id: quorix_common::NodeId, process_id: String) -> Self {
        Self {
            identity: std::sync::RwLock::new((node_id, process_id)),
            active: std::sync::Mutex::new(std::collections::HashSet::new()),
            notify: Arc::new(tokio::sync::Notify::new()),
        }
    }

    /// Updates the `(node_id, process_id)` stamped on newly created resize targets.
    pub fn set_identity(&self, node_id: quorix_common::NodeId, process_id: String) {
        *self.identity.write().unwrap_or_else(|p| p.into_inner()) = (node_id, process_id);
    }

    /// Returns the current `(node_id, process_id)`.
    #[must_use]
    pub fn identity(&self) -> (quorix_common::NodeId, String) {
        self.identity
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Inserts `target_uuid` before `CreateResizeTarget` is proposed and returns a drop guard
    /// that removes it and wakes the reconciler on every exit path.
    #[must_use]
    pub fn begin(self: &Arc<Self>, target_uuid: quorix_common::IndexUuid) -> ActiveResizeGuard {
        self.active
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(target_uuid);
        ActiveResizeGuard {
            tracker: Arc::clone(self),
            target_uuid,
        }
    }

    fn contains(&self, target_uuid: &quorix_common::IndexUuid) -> bool {
        self.active
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(target_uuid)
    }

    fn notify_handle(&self) -> Arc<tokio::sync::Notify> {
        Arc::clone(&self.notify)
    }
}

/// Drop guard keeping a resize target UUID marked active until the operation exits in any way.
pub struct ActiveResizeGuard {
    tracker: Arc<ResizeTracker>,
    target_uuid: quorix_common::IndexUuid,
}

impl Drop for ActiveResizeGuard {
    fn drop(&mut self) {
        self.tracker
            .active
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&self.target_uuid);
        self.tracker.notify.notify_waiters();
    }
}

fn lagging_resize_members(state: &quorix_common::ClusterState) -> Vec<String> {
    let mut lagging: Vec<String> = state
        .nodes
        .values()
        .filter(|n| n.placement_version < quorix_common::RESIZE_OWNER_PLACEMENT_VERSION)
        .map(|n| format!("{}(v{})", n.name, n.placement_version))
        .collect();
    lagging.sort();
    lagging
}

fn not_ready_for_resize_error(current_version: u32, lagging: &[String]) -> QuorixError {
    let detail = if lagging.is_empty() {
        format!("cluster placement version is [{current_version}]")
    } else {
        format!(
            "cluster placement version is [{current_version}]; lagging members: {}",
            lagging.join(", ")
        )
    };
    QuorixError::ServiceUnavailable {
        reason: format!(
            "resize requires placement version [{}] ({detail}); finish upgrading or remove lagging members first",
            quorix_common::RESIZE_OWNER_PLACEMENT_VERSION
        ),
    }
}

/// Selects every `resize_owner/*` entry that should be removed now:
/// - owned by this `(node_id, process_id)` and not actively running (`require_owner_absent = false`);
/// - owned by a node/process that is no longer present, when this node leads or runs standalone
///   (`require_owner_absent = true`).
#[must_use]
pub fn orphaned_resize_targets(
    state: &quorix_common::ClusterState,
    tracker: &ResizeTracker,
    is_leader: bool,
) -> Vec<(quorix_common::ResizeOwner, bool)> {
    let (my_node_id, my_process_id) = tracker.identity();
    let prefix = format!("{}/", quorix_common::RESIZE_OWNER_CUSTOM_KIND);
    let mut out = Vec::new();
    for (key, raw) in state.custom.iter() {
        if !key.starts_with(&prefix) {
            continue;
        }
        let Ok(owner) = serde_json::from_str::<quorix_common::ResizeOwner>(raw) else {
            continue;
        };
        if owner.owner_process_id.is_empty() {
            continue;
        }
        let is_mine = owner.owner_node_id == my_node_id && owner.owner_process_id == my_process_id;
        if is_mine {
            if !tracker.contains(&owner.target_uuid) {
                out.push((owner, false));
            }
        } else if is_leader || !state.is_clustered_state() {
            let alive = state
                .nodes
                .get(&owner.owner_node_id)
                .is_some_and(|n| n.present && n.process_id == owner.owner_process_id);
            if !alive {
                out.push((owner, true));
            }
        }
    }
    out
}

/// Maximum concurrent `RemoveResizeTarget` proposals issued by one node's reconciler.
const MAX_CONCURRENT_RESIZE_REMOVALS: usize = 4;
const RESIZE_RECONCILE_MIN_BACKOFF: std::time::Duration = std::time::Duration::from_millis(200);
const RESIZE_RECONCILE_MAX_BACKOFF: std::time::Duration = std::time::Duration::from_secs(5);
const RESIZE_RECONCILE_IDLE_POLL: std::time::Duration = std::time::Duration::from_secs(2);

fn has_any_resize_owner(state: &quorix_common::ClusterState) -> bool {
    let prefix = format!("{}/", quorix_common::RESIZE_OWNER_CUSTOM_KIND);
    state.custom.keys().any(|k| k.starts_with(&prefix))
}

/// Handle for the node's level-triggered resize orphan reconciler task.
pub struct ResizeReconciler {
    cancel: tokio::sync::watch::Sender<bool>,
    task: tokio::task::JoinHandle<()>,
}

impl ResizeReconciler {
    /// Stops the reconciler and waits for it to finish.
    pub async fn stop(self) {
        let _ = self.cancel.send(true);
        let _ = self.task.await;
    }
}

/// Runs one reconciliation pass over committed `resize_owner` entries, returning
/// `(attempted_any, any_failed)`.
pub async fn reconcile_resize_targets_once<F, Fut>(
    engine: &Arc<SingleNodeEngine>,
    is_leader: bool,
    wait_own_term: F,
) -> (bool, bool)
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = bool>,
{
    let state = engine.store.current_state();
    let candidates = orphaned_resize_targets(&state, &engine.resize_tracker, is_leader);
    if candidates.is_empty() {
        return (false, false);
    }
    let need_own_term = state.is_clustered_state() && candidates.iter().any(|(_, absent)| *absent);
    let own_term_ok = !need_own_term || wait_own_term().await;
    let mut in_flight = tokio::task::JoinSet::new();
    let mut any_failed = !own_term_ok;
    for (owner, require_owner_absent) in candidates {
        if require_owner_absent && !own_term_ok {
            continue;
        }
        while in_flight.len() >= MAX_CONCURRENT_RESIZE_REMOVALS {
            if !matches!(in_flight.join_next().await, Some(Ok(Ok(())))) {
                any_failed = true;
            }
        }
        let eng = Arc::clone(engine);
        in_flight.spawn_blocking(move || {
            eng.remove_resize_target(
                owner.target_uuid,
                owner.owner_node_id,
                owner.owner_process_id,
                require_owner_absent,
            )
        });
    }
    while let Some(res) = in_flight.join_next().await {
        if !matches!(res, Ok(Ok(()))) {
            any_failed = true;
        }
    }
    (true, any_failed)
}

/// Spawns the dedicated level-triggered reconciler task for both clustered and standalone nodes.
pub fn spawn_resize_reconciler<L, W, Fut>(
    engine: Arc<SingleNodeEngine>,
    is_leader: L,
    wait_own_term: W,
) -> ResizeReconciler
where
    L: Fn() -> bool + Send + Sync + 'static,
    W: Fn() -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = bool> + Send + 'static,
{
    let (cancel, mut shutdown) = tokio::sync::watch::channel(false);
    let task = tokio::spawn(async move {
        let mut backoff = RESIZE_RECONCILE_MIN_BACKOFF;
        let mut state_rx = engine.store.subscribe();
        let notify = engine.resize_tracker.notify_handle();
        loop {
            if *shutdown.borrow() {
                break;
            }
            let (attempted, any_failed) =
                reconcile_resize_targets_once(&engine, is_leader(), &wait_own_term).await;
            if attempted {
                let delay = if any_failed {
                    let d = backoff;
                    backoff = (backoff * 2).min(RESIZE_RECONCILE_MAX_BACKOFF);
                    d
                } else {
                    backoff = RESIZE_RECONCILE_MIN_BACKOFF;
                    RESIZE_RECONCILE_MIN_BACKOFF
                };
                tokio::select! {
                    () = tokio::time::sleep(delay) => {}
                    res = state_rx.changed() => { if res.is_err() { break; } }
                    () = notify.notified() => { backoff = RESIZE_RECONCILE_MIN_BACKOFF; }
                    _ = shutdown.changed() => { if *shutdown.borrow() { break; } }
                }
            } else if has_any_resize_owner(&engine.store.current_state()) {
                // Re-check periodically while any resize_owner entry exists so a leadership
                // change (whose Raft blank entry publishes no state version) is still picked up.
                backoff = RESIZE_RECONCILE_MIN_BACKOFF;
                tokio::select! {
                    () = tokio::time::sleep(RESIZE_RECONCILE_IDLE_POLL) => {}
                    res = state_rx.changed() => { if res.is_err() { break; } }
                    () = notify.notified() => {}
                    _ = shutdown.changed() => { if *shutdown.borrow() { break; } }
                }
            } else {
                backoff = RESIZE_RECONCILE_MIN_BACKOFF;
                tokio::select! {
                    res = state_rx.changed() => { if res.is_err() { break; } }
                    () = notify.notified() => {}
                    _ = shutdown.changed() => { if *shutdown.borrow() { break; } }
                }
            }
        }
    });
    ResizeReconciler { cancel, task }
}

/// Polls `SegmentReader::fetch_stored_sources` synchronously for in-memory segment readers.
///
/// `QsegSegmentReader::fetch_stored_sources` resolves immediately via `Box::pin(async { ... })`.
fn futures_lite_block_on_stored_sources(
    reader: &dyn SegmentReader,
    doc_ids: &[u32],
    sec: &SecurityContext,
) -> QuorixResult<Vec<Option<hyper::body::Bytes>>> {
    let mut fut = reader.fetch_stored_sources(doc_ids, sec);
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    match fut.as_mut().poll(&mut cx) {
        std::task::Poll::Ready(res) => res,
        std::task::Poll::Pending => Err(QuorixError::Internal {
            reason: "segment reader fetch_stored_sources unexpectedly yielded Pending".to_owned(),
            caused_by: None,
        }),
    }
}

fn mark_resize_in_progress(create_body: Vec<u8>) -> QuorixResult<Vec<u8>> {
    use serde_json::Value;
    let mut value: Value =
        serde_json::from_slice(&create_body).map_err(|err| QuorixError::Internal {
            reason: format!("failed to mark resize target: {err}"),
            caused_by: None,
        })?;
    let settings = value
        .as_object_mut()
        .and_then(|obj| obj.get_mut("settings"))
        .and_then(Value::as_object_mut)
        .unwrap_or_else(|| unreachable!("build_resize_create_body always emits settings object"));
    settings.insert("index.blocks.read".to_owned(), Value::Bool(true));
    settings.insert("index.blocks.write".to_owned(), Value::Bool(true));
    serde_json::to_vec(&value).map_err(|err| QuorixError::Internal {
        reason: format!("failed to encode resize target: {err}"),
        caused_by: None,
    })
}

// Keep unused imports silent if not referenced directly in all builds.
const _: fn(&mut Vec<u8>, i64) = write_i64;
const _: fn(&mut Vec<u8>, &str) = write_key;
const _: fn(&mut Vec<u8>, u64) = write_u64;
const _: fn(&IndexSettings) -> QuorixResult<()> = IndexSettings::validate;
const _: fn(&ClusterStateDelta) -> bool = |_| true;

#[cfg(test)]
mod resize_guard_tests {
    use super::*;
    use quorix_common::IndexUuid;

    #[test]
    fn interrupted_resize_target_is_blocked_for_clients_and_deletable() {
        let raw = br#"{"settings":{"index.number_of_shards":2},"mappings":{}}"#.to_vec();
        let marked = mark_resize_in_progress(raw).expect("mark");
        let parsed: serde_json::Value = serde_json::from_slice(&marked).expect("json");
        assert_eq!(parsed["settings"]["index.blocks.read"], true);
        assert_eq!(parsed["settings"]["index.blocks.write"], true);
        assert!(parsed["settings"].get(RESIZE_IN_PROGRESS_KEY).is_none());

        let mut settings = IndexSettings::new(2, 0);
        settings
            .extra
            .insert("index.blocks.read".to_owned(), "true".to_owned());
        settings
            .extra
            .insert("index.blocks.write".to_owned(), "true".to_owned());
        settings
            .extra
            .insert(RESIZE_IN_PROGRESS_KEY.to_owned(), "true".to_owned());
        let meta = IndexMetadata {
            uuid: IndexUuid::from_bytes([0x61; 16]),
            name: "dst".to_owned(),
            settings,
            mapping: Default::default(),
            shards: Arc::from([]),
            allocation: Default::default(),
            shard_allocations: Vec::new(),
        };
        assert!(check_read_allowed(&meta).is_err());
        assert!(check_write_allowed(&meta).is_err());
        assert!(check_write_allowed_with_resize(&meta, Some(meta.uuid)).is_ok());
        assert!(check_delete_index_allowed(&meta).is_ok());
    }

    #[test]
    fn resize_finish_and_rollback_check_uuid_at_apply() {
        let engine = SingleNodeEngine::new().expect("engine");
        engine
            .create_index(
                "src",
                br#"{"settings":{"number_of_shards":1,"index.blocks.write":true}}"#,
            )
            .expect("create src");
        let old_uuid = quorix_common::IndexUuid::from_bytes([0x51; 16]);
        let _guard = engine.begin_resize(old_uuid);
        let (target_meta, blocks) = engine
            .prepare_resize_index_with_owner(
                "src",
                "dst",
                b"{}",
                TransformMode::Clone,
                Some(old_uuid),
                None,
            )
            .expect("prepare");
        assert_eq!(target_meta.uuid, old_uuid);
        assert!(
            engine
                .get_index_metadata("dst")
                .expect("dst meta")
                .settings
                .extra
                .contains_key(RESIZE_IN_PROGRESS_KEY)
        );

        // Simulate deleting the target and recreating a different index under the same name.
        engine.delete_index_by_uuid(old_uuid).expect("delete old");
        let recreated = engine
            .create_index("dst", br#"{"settings":{"index.blocks.write":true}}"#)
            .expect("recreate");
        assert_ne!(recreated.uuid, old_uuid);

        assert!(engine.delete_index_by_uuid(old_uuid).is_err());
        assert!(
            engine
                .finish_resize_blocks_by_uuid(old_uuid, blocks)
                .is_err()
        );
        let still_there = engine
            .get_index_metadata("dst")
            .expect("recreated survives");
        assert_eq!(still_there.uuid, recreated.uuid);
        assert_eq!(
            still_there
                .settings
                .extra
                .get("index.blocks.write")
                .map(String::as_str),
            Some("true")
        );
    }

    #[test]
    fn write_index_docs_refuses_replaced_target_uuid() {
        let engine = SingleNodeEngine::new().expect("engine");
        engine
            .create_index("src", br#"{"settings":{"index.blocks.write":true}}"#)
            .expect("create src");
        let old_uuid = quorix_common::IndexUuid::from_bytes([0x52; 16]);
        let _guard = engine.begin_resize(old_uuid);
        let (old_meta, _) = engine
            .prepare_resize_index_with_owner(
                "src",
                "dst",
                b"{}",
                TransformMode::Clone,
                Some(old_uuid),
                None,
            )
            .expect("prepare");
        engine
            .delete_index_by_uuid(old_meta.uuid)
            .expect("delete old");
        let recreated = engine.create_index("dst", b"{}").expect("recreate");
        assert_ne!(recreated.uuid, old_meta.uuid);

        let err = engine
            .write_index_docs(
                "dst",
                old_meta.uuid,
                vec![("1".to_owned(), br#"{"a":1}"#.to_vec(), None)],
            )
            .expect_err("replaced target uuid must be refused");
        assert!(err.to_string().contains("was replaced"), "{err}");
        let count = engine.collect_index_docs("dst").expect("docs").len();
        assert_eq!(count, 0, "replacement index must remain empty");
    }

    #[test]
    fn finish_resize_helper_never_falls_back_to_update_settings() {
        let engine = SingleNodeEngine::new().expect("engine");
        engine
            .create_index(
                "src",
                br#"{"settings":{"number_of_shards":1,"index.blocks.write":true}}"#,
            )
            .expect("create src");
        let tgt_uuid = quorix_common::IndexUuid::from_bytes([0x53; 16]);
        let _guard = engine.begin_resize(tgt_uuid);
        let (target_meta, blocks) = engine
            .prepare_resize_index_with_owner(
                "src",
                "dst",
                b"{}",
                TransformMode::Clone,
                Some(tgt_uuid),
                None,
            )
            .expect("prepare");
        engine
            .finish_resize_blocks_by_uuid(target_meta.uuid, blocks.clone())
            .expect("first finish");
        // User sets write block after finish whose response was lost.
        engine
            .update_settings(
                "dst",
                IndexSettingsUpdate::default().set_extra("index.blocks.write", "true"),
            )
            .expect("user write block");
        // Repeating the finish helper must refuse and preserve the user's write block.
        assert!(
            engine
                .finish_resize_blocks_by_uuid(target_meta.uuid, blocks)
                .is_err(),
            "repeated finish_resize_blocks_by_uuid must never fall back to UpdateSettings"
        );
        let meta = engine.get_index_metadata("dst").expect("dst meta");
        assert_eq!(
            meta.settings
                .extra
                .get("index.blocks.write")
                .map(String::as_str),
            Some("true"),
            "user write block must remain set"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn reconciler_retries_after_timeout_without_state_change() {
        use crate::engine::SyncMetadataStore;
        use quorix_common::{ApplyOutcome, BoxFuture, ClusterState, MetadataStore};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct FailOnceRemoveStore {
            inner: Arc<crate::engine::EngineMetadataStore>,
            removes: AtomicUsize,
        }

        impl MetadataStore for FailOnceRemoveStore {
            fn current_state(&self) -> Arc<ClusterState> {
                self.inner.current_state()
            }
            fn last_leader_contact_ms(&self) -> u64 {
                self.inner.last_leader_contact_ms()
            }
            fn is_caught_up(&self) -> bool {
                self.inner.is_caught_up()
            }
            fn wait_for_security_epoch(
                &self,
                epoch: u64,
                timeout: std::time::Duration,
            ) -> BoxFuture<'_, QuorixResult<()>> {
                self.inner.wait_for_security_epoch(epoch, timeout)
            }
            fn apply_delta(
                &self,
                delta: ClusterStateDelta,
            ) -> BoxFuture<'_, QuorixResult<ApplyOutcome>> {
                let res = self.apply_delta_sync(delta);
                Box::pin(async move { res })
            }
            fn subscribe(&self) -> tokio::sync::watch::Receiver<u64> {
                self.inner.subscribe()
            }
            fn wait_for_state_version(
                &self,
                version: u64,
                timeout: std::time::Duration,
            ) -> BoxFuture<'_, QuorixResult<()>> {
                self.inner.wait_for_state_version(version, timeout)
            }
        }

        impl crate::engine::SyncMetadataStore for FailOnceRemoveStore {
            fn apply_delta_sync(&self, delta: ClusterStateDelta) -> QuorixResult<ApplyOutcome> {
                if matches!(delta, ClusterStateDelta::RemoveResizeTarget { .. })
                    && self.removes.fetch_add(1, Ordering::SeqCst) == 0
                {
                    return Err(QuorixError::Timeout {
                        reason: "simulated timeout".to_owned(),
                    });
                }
                self.inner.apply_delta_sync(delta)
            }
        }

        let base = SingleNodeEngine::new().expect("base");
        base.create_index(
            "src",
            br#"{"settings":{"number_of_shards":1,"index.blocks.write":true}}"#,
        )
        .expect("create src");
        let tgt_uuid = quorix_common::IndexUuid::from_bytes([0x54; 16]);
        let _guard = base.begin_resize(tgt_uuid);
        let (tgt_meta, _) = base
            .prepare_resize_index_with_owner(
                "src",
                "dst",
                b"{}",
                TransformMode::Clone,
                Some(tgt_uuid),
                None,
            )
            .expect("prepare");
        let inner = Arc::clone(base.metadata_store());
        let wrapped = Arc::new(FailOnceRemoveStore {
            inner,
            removes: AtomicUsize::new(0),
        });
        let engine_store = crate::engine::EngineMetadataStore::from_sync(
            Arc::clone(&wrapped) as Arc<dyn crate::engine::SyncMetadataStore>
        );
        let engine = SingleNodeEngine::with_engine_store_and_persistence(
            engine_store,
            Arc::clone(&base.pools),
            crate::engine::DEFAULT_INDEXING_BUFFER_BYTES,
            None,
        )
        .expect("wrapped engine");
        // Different process_id simulates an orphaned target after restart; no membership change follows.
        let reconciler = spawn_resize_reconciler(Arc::clone(&engine), || true, || async { true });
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
        while engine
            .metadata_store()
            .current_state()
            .indices
            .contains_key(&tgt_meta.uuid)
        {
            assert!(
                tokio::time::Instant::now() < deadline,
                "reconciler did not retry after timeout"
            );
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        assert!(wrapped.removes.load(Ordering::SeqCst) >= 2);
        reconciler.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn reconciler_wakes_when_node_becomes_leader_without_state_change() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let base = SingleNodeEngine::new().expect("base");
        base.create_index(
            "src",
            br#"{"settings":{"number_of_shards":1,"index.blocks.write":true}}"#,
        )
        .expect("create src");
        let tgt_uuid = quorix_common::IndexUuid::from_bytes([0x99; 16]);
        let _guard = base.begin_resize(tgt_uuid);
        let (tgt_meta, _) = base
            .prepare_resize_index_with_owner(
                "src",
                "dst",
                b"{}",
                TransformMode::Clone,
                Some(tgt_uuid),
                None,
            )
            .expect("prepare");
        // Wrap in a second engine whose node_id/process_id differ (simulating another node
        // that sees the orphan while it is a follower, then becomes leader without a state change).
        let follower = SingleNodeEngine::with_engine_store_and_persistence(
            Arc::clone(base.metadata_store()),
            Arc::clone(&base.pools),
            crate::engine::DEFAULT_INDEXING_BUFFER_BYTES,
            None,
        )
        .expect("follower");
        // On a node without a cluster every foreign target is an orphan, so two nodes have to be
        // in the state before the reconciler starts.
        let _ = base
            .metadata_store()
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: quorix_common::ClusterNode {
                    id: quorix_common::NodeId::new("a").expect("id"),
                    raft_id: 1,
                    name: "a".to_owned(),
                    control_addr: String::new(),
                    data_addr: String::new(),
                    http_addr: String::new(),
                    roles: vec!["data".to_owned()],
                    version: "1.1.2".to_owned(),
                    attributes: std::collections::BTreeMap::new(),
                    present: true,
                    placement_version: quorix_common::RESIZE_OWNER_PLACEMENT_VERSION,
                    process_id: "a-1".to_owned(),
                },
            });
        let _ = base
            .metadata_store()
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: quorix_common::ClusterNode {
                    id: quorix_common::NodeId::new("b").expect("id"),
                    raft_id: 2,
                    name: "b".to_owned(),
                    control_addr: String::new(),
                    data_addr: String::new(),
                    http_addr: String::new(),
                    roles: vec!["data".to_owned()],
                    version: "1.1.2".to_owned(),
                    attributes: std::collections::BTreeMap::new(),
                    present: true,
                    placement_version: quorix_common::RESIZE_OWNER_PLACEMENT_VERSION,
                    process_id: "b-1".to_owned(),
                },
            });
        let nodes = vec![
            quorix_common::NodeId::new("a").expect("id"),
            quorix_common::NodeId::new("b").expect("id"),
        ];
        base.metadata_store()
            .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
                version: quorix_common::PLACEMENT_VERSION,
                nodes: nodes.clone(),
            })
            .expect("raise v1");
        for (id, raft_id, name, pid) in [("a", 1, "a", "a-1"), ("b", 2, "b", "b-1")] {
            base.metadata_store()
                .apply_delta_sync(ClusterStateDelta::NodeJoined {
                    node: quorix_common::ClusterNode {
                        id: quorix_common::NodeId::new(id).expect("id"),
                        raft_id,
                        name: name.to_owned(),
                        control_addr: String::new(),
                        data_addr: String::new(),
                        http_addr: String::new(),
                        roles: vec!["data".to_owned()],
                        version: "1.1.2".to_owned(),
                        attributes: std::collections::BTreeMap::new(),
                        present: true,
                        placement_version: quorix_common::RESIZE_OWNER_PLACEMENT_VERSION,
                        process_id: pid.to_owned(),
                    },
                })
                .expect("rejoin v5");
        }
        base.metadata_store()
            .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
                version: quorix_common::RESIZE_OWNER_PLACEMENT_VERSION,
                nodes,
            })
            .expect("raise v5");
        let is_leader = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&is_leader);
        let reconciler = spawn_resize_reconciler(
            Arc::clone(&follower),
            move || flag.load(Ordering::SeqCst),
            || async { true },
        );
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        assert!(
            follower
                .metadata_store()
                .current_state()
                .indices
                .contains_key(&tgt_meta.uuid),
            "follower must not remove another node's target"
        );
        // Flip leadership with NO state_version change and NO local guard drop.
        is_leader.store(true, Ordering::SeqCst);
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(7);
        while follower
            .metadata_store()
            .current_state()
            .indices
            .contains_key(&tgt_meta.uuid)
        {
            assert!(
                tokio::time::Instant::now() < deadline,
                "new leader reconciler never woke up without a state change"
            );
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        reconciler.stop().await;
    }

    #[test]
    fn v4_member_refuses_resize_check_and_names_lagging_member() {
        let engine = SingleNodeEngine::new().expect("engine");
        engine
            .create_index(
                "src_v4",
                br#"{"settings":{"number_of_shards":1,"index.blocks.write":true}}"#,
            )
            .expect("create src_v4");
        let join_node = |id: &str, raft_id: u64, present: bool, version: u32| {
            engine
                .metadata_store()
                .apply_delta_sync(ClusterStateDelta::NodeJoined {
                    node: quorix_common::ClusterNode {
                        id: quorix_common::NodeId::new(id).expect("id"),
                        raft_id,
                        name: id.to_owned(),
                        control_addr: String::new(),
                        data_addr: String::new(),
                        http_addr: String::new(),
                        roles: vec!["data".to_owned()],
                        version: "1.1.1".to_owned(),
                        attributes: std::collections::BTreeMap::new(),
                        present,
                        placement_version: version,
                        process_id: format!("{id}-1"),
                    },
                })
                .expect("join node");
        };
        join_node("a", 1, true, quorix_common::RESIZE_OWNER_PLACEMENT_VERSION);
        join_node(
            "old-v4-node",
            2,
            false,
            quorix_common::HISTORY_PLACEMENT_VERSION,
        );
        engine
            .metadata_store()
            .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
                version: quorix_common::PLACEMENT_VERSION,
                nodes: vec![
                    quorix_common::NodeId::new("a").expect("id"),
                    quorix_common::NodeId::new("old-v4-node").expect("id"),
                ],
            })
            .expect("raise v1");
        join_node("a", 1, true, quorix_common::RESIZE_OWNER_PLACEMENT_VERSION);
        join_node(
            "old-v4-node",
            2,
            false,
            quorix_common::HISTORY_PLACEMENT_VERSION,
        );
        engine
            .metadata_store()
            .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
                version: quorix_common::HISTORY_PLACEMENT_VERSION,
                nodes: vec![
                    quorix_common::NodeId::new("a").expect("id"),
                    quorix_common::NodeId::new("old-v4-node").expect("id"),
                ],
            })
            .expect("raise v4");

        // Read-only readiness check (used by sync, async, and ISM resize entry points) refuses
        // with 503 naming the lagging v4 member without creating a target or touching the source.
        let err = engine
            .check_resize_placement_ready()
            .expect_err("v4 member must refuse resize check");
        assert_eq!(err.status_code(), 503, "expected 503, got: {err}");
        assert!(
            err.to_string().contains("old-v4-node"),
            "expected lagging member name in error: {err}"
        );
        let err = engine
            .ensure_resize_placement_version()
            .expect_err("v4 member must refuse resize version raise");
        assert_eq!(err.status_code(), 503, "expected 503, got: {err}");
        assert!(
            err.to_string().contains("old-v4-node"),
            "expected lagging member name in error: {err}"
        );
        assert!(
            engine
                .metadata_store()
                .current_state()
                .index_by_name("dst_v4")
                .is_none()
        );
        assert_eq!(
            engine.metadata_store().current_state().placement_version,
            quorix_common::HISTORY_PLACEMENT_VERSION
        );
    }
}
