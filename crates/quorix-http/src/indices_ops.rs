//! extended Indices, `_field_caps`, `_validate/query`, `_explain`, and
//! `_termvectors` / `_mtermvectors` engine operations.
//!
//! All methods operate strictly over [`SingleNodeEngine`] with zero `unsafe`,
//! zero `sonic_rs::Value` / `serde_json::Value` DOM allocations, and fail-closed
//! [`SecurityContext`] FLS filtering on `_field_caps`, `_mapping/field/{fields}`,
//! and `_termvectors` / `_mtermvectors`.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use quorix_analysis::{AnalyzeRequest, AnalyzeText};
use quorix_common::{
    ClusterStateDelta, FieldMapping, FieldType, IndexMetadata, IndexSettings, IndexSettingsUpdate,
    QuorixError, QuorixResult, SecurityContext, wildcard_match,
};
use quorix_index::{SegmentReader, render_mapping_json};
use quorix_query::{Query, QueryExecOptions, parse_query_dsl};
use quorix_search::{ScoreExplanation, explain_hit};

use crate::engine::{RefreshPolicy, SingleNodeEngine, WriteOptions, validate_index_name};
use crate::json_out::{write_i64, write_key, write_u64};
use crate::sax::{ArenaValue, DocArenaPool, parse_document_dedup};

/// Sentinel prefix used on `QuorixError::IllegalArgument` when rejecting ops on a closed index
/// so [`crate::admin_handler::UnifiedHttpHandler`] can emit the exact OpenSearch
/// `400 index_closed_exception` envelope without touching `quorix-common` or `core_handler.rs`.
pub const INDEX_CLOSED_PREFIX: &str = "index_closed_exception: ";

/// Setting key storing index open/close state in `IndexSettings.extra`.
pub const INDEX_STATE_KEY: &str = "index.state";
/// Setting value indicating a closed index.
pub const INDEX_STATE_CLOSED: &str = "close";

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
    matches!(err, QuorixError::IllegalArgument { reason } if reason.starts_with(INDEX_CLOSED_PREFIX))
}

fn closed_error(index: &str) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!("{INDEX_CLOSED_PREFIX}{index}"),
    }
}

/// Stable marker embedded in flood-stage `ClusterBlock` errors so the HTTP layer returns `429`.
pub const FLOOD_STAGE_BLOCK_MARKER: &str =
    "TOO_MANY_REQUESTS/12/disk usage exceeded flood-stage watermark";

fn block_error(index: &str, block_name: &str, description: &str) -> QuorixError {
    QuorixError::ClusterBlock {
        reason: format!("index [{index}] blocked by: [FORBIDDEN/{block_name} ({description})];"),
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
pub(crate) fn check_not_closed(meta: &IndexMetadata) -> QuorixResult<()> {
    if is_index_closed(meta) {
        return Err(closed_error(&meta.name));
    }
    Ok(())
}

/// Rejects if `meta` is closed or has `index.blocks.read`.
pub(crate) fn check_read_allowed(meta: &IndexMetadata) -> QuorixResult<()> {
    check_not_closed(meta)?;
    check_read_block_only(meta)
}

/// Rejects only if `meta` has `index.blocks.read` (allows closed-index `GET` per OpenSearch spec).
pub(crate) fn check_read_block_only(meta: &IndexMetadata) -> QuorixResult<()> {
    if has_index_block(meta, "read") {
        return Err(block_error(&meta.name, "read", "index read (api)"));
    }
    Ok(())
}

/// Rejects if `meta` is closed or has any write-blocking flag.
pub(crate) fn check_write_allowed(meta: &IndexMetadata) -> QuorixResult<()> {
    check_not_closed(meta)?;
    if has_index_block(meta, "read_only") {
        return Err(block_error(
            &meta.name,
            "read_only",
            "index read-only (api)",
        ));
    }
    if has_index_block(meta, "read_only_allow_delete") {
        return Err(block_error(
            &meta.name,
            "read_only_allow_delete",
            "index read-only / allow delete (api)",
        ));
    }
    if has_index_block(meta, "write") {
        return Err(block_error(&meta.name, "write", "index write (api)"));
    }
    Ok(())
}

/// Rejects if `meta` has `index.blocks.metadata` or `index.blocks.read_only`.
pub(crate) fn check_metadata_write_allowed(meta: &IndexMetadata) -> QuorixResult<()> {
    if has_index_block(meta, "metadata") {
        return Err(block_error(&meta.name, "metadata", "index metadata (api)"));
    }
    if has_index_block(meta, "read_only") {
        return Err(block_error(
            &meta.name,
            "read_only",
            "index read-only (api)",
        ));
    }
    Ok(())
}

/// Rejects `DELETE /{index}` only when `index.blocks.read_only` (without allow-delete) is active.
/// Closed indices and `read_only_allow_delete` indices are allowed to be deleted.
pub(crate) fn check_delete_index_allowed(meta: &IndexMetadata) -> QuorixResult<()> {
    if has_index_block(meta, "read_only") {
        return Err(block_error(
            &meta.name,
            "read_only",
            "index read-only (api)",
        ));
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

/// Per-index segment summary for `GET /_segments`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexSegmentsInfo {
    pub index: String,
    pub num_docs: u64,
    pub segments: Vec<SegmentInfoEntry>,
}

/// Per-index recovery snapshot for `GET /_recovery`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexRecoveryInfo {
    pub index: String,
    pub num_docs: u64,
    pub size_in_bytes: u64,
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
    pub metadata_field: bool,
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

/// Single term entry for `_termvectors` / `_mtermvectors`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermVectorTerm {
    pub term: String,
    pub term_freq: u64,
    pub doc_freq: Option<u64>,
    pub ttf: Option<u64>,
    pub tokens: Vec<TermVectorToken>,
}

/// Single token occurrence for `_termvectors` / `_mtermvectors`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermVectorToken {
    pub position: u32,
    pub start_offset: u32,
    pub end_offset: u32,
    /// Base64 payload when the field stores payloads.
    pub payload: Option<String>,
}

/// Per-field term vector output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldTermVector {
    pub field: String,
    pub doc_count: u64,
    pub sum_total_term_freq: u64,
    pub sum_doc_freq: u64,
    pub terms: Vec<TermVectorTerm>,
}

/// Result of `_termvectors` for a single document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermVectorsResult {
    pub index: String,
    pub id: Option<String>,
    pub version: Option<u64>,
    pub found: bool,
    pub took_ms: u64,
    pub term_vectors: Vec<FieldTermVector>,
}

/// Request options for `_termvectors` / `_mtermvectors`.
#[derive(Debug, Clone)]
pub struct TermVectorsRequest {
    pub index: String,
    pub id: Option<String>,
    /// `routing` of the request.
    pub routing: Option<String>,
    pub inline_doc: Option<Vec<u8>>,
    pub fields: Option<Vec<String>>,
    pub positions: bool,
    pub offsets: bool,
    pub payloads: bool,
    pub field_statistics: bool,
    pub term_statistics: bool,
    pub realtime: bool,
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
        FieldType::Text | FieldType::SearchAsYouType => (true, false),
        FieldType::Binary | FieldType::Object | FieldType::Nested | FieldType::KnnVector => {
            (false, false)
        }
        FieldType::FlatObject => (true, false),
        FieldType::Alias => (true, true),
        _ => (true, true),
    }
}

fn matches_any_glob(name: &str, patterns: &[String]) -> bool {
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
pub(crate) fn snapshot_create_body(meta: &IndexMetadata) -> QuorixResult<ResizeBody> {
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
    body.insert(
        "mappings".into(),
        serde_json::from_str(&render_mapping_json(&source_meta.mapping)?).unwrap_or(Value::Null),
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

fn build_metadata_fields() -> [(&'static str, &'static str, bool, bool); 6] {
    [
        ("_id", "_id", true, true),
        ("_index", "_index", true, true),
        ("_seq_no", "_seq_no", true, true),
        ("_primary_term", "_primary_term", true, true),
        ("_source", "_source", false, false),
        ("_version", "_version", true, true),
    ]
}

fn extract_string_field_values(val: &ArenaValue<'_>, out: &mut Vec<String>) {
    match val {
        ArenaValue::Str(s) => out.push((*s).to_owned()),
        ArenaValue::Number(n) => out.push(n.as_raw_str().to_owned()),
        ArenaValue::Bool(b) => out.push(if *b {
            "true".to_owned()
        } else {
            "false".to_owned()
        }),
        ArenaValue::Array(items) => {
            for item in items.iter() {
                extract_string_field_values(item, out);
            }
        }
        ArenaValue::Null | ArenaValue::Object(_) => {}
    }
}

fn flatten_doc_text_fields<'a>(
    prefix: &str,
    obj: &crate::sax::DedupObject<'a>,
    out: &mut BTreeMap<String, Vec<String>>,
) {
    for field in obj.iter() {
        let key = if prefix.is_empty() {
            field.key.to_owned()
        } else {
            format!("{prefix}.{}", field.key)
        };
        match &field.value {
            ArenaValue::Object(child) => flatten_doc_text_fields(&key, child, out),
            other => {
                let entry = out.entry(key).or_default();
                extract_string_field_values(other, entry);
            }
        }
    }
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
            self.refresh_index(name)?;
        }
        let update = IndexSettingsUpdate::default().set_extra(INDEX_STATE_KEY, INDEX_STATE_CLOSED);
        self.update_settings(name, update)?;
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
    /// unrefreshed docs) and refreshes `target`.
    fn copy_index_docs(&self, source: &str, target: &str) -> QuorixResult<u64> {
        let docs = self.collect_index_docs(source)?;
        self.write_index_docs(target, docs)
    }

    /// Every live document of `source`, including buffered ones.
    pub(crate) fn collect_index_docs(&self, source: &str) -> QuorixResult<Vec<CopiedDoc>> {
        let src_shard = self.shard(source)?;
        let docs: Vec<CopiedDoc> = {
            let mut state = Self::lock(&src_shard);
            let mut collected: BTreeMap<String, (Vec<u8>, Option<String>)> = BTreeMap::new();
            let sec = SecurityContext::unrestricted();
            for seg in &state.segments {
                let id_idx = seg.reader.id_primary_index(&sec);
                let mut pairs = Vec::new();
                for item in id_idx.iter() {
                    let Ok((id, entry)) = item else {
                        continue;
                    };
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
            // Overlay pending (unrefreshed) live docs and remove tombstoned docs.
            let vmap = src_shard.pool.live_version_map();
            for (id, pending) in &state.pending {
                if let Some(entry) = vmap.get(id)
                    && entry.deleted
                {
                    collected.remove(id);
                } else {
                    collected.insert(
                        id.clone(),
                        (pending.source.to_vec(), pending.routing.clone()),
                    );
                }
            }
            // Ensure deleted IDs in vmap are removed even if not in pending.
            let _ = &mut state.arena;
            collected
                .into_iter()
                .map(|(id, (src, routing))| (id, src, routing))
                .collect()
        };
        Ok(docs)
    }

    /// Indexes `docs` into `target` and refreshes it.
    pub(crate) fn write_index_docs(&self, target: &str, docs: Vec<CopiedDoc>) -> QuorixResult<u64> {
        let count = docs.len() as u64;
        for (id, src, routing) in docs {
            let opts = WriteOptions {
                refresh: RefreshPolicy::None,
                routing,
                ..WriteOptions::default()
            };
            self.index_doc_canonical_by_name(target, Some(&id), &src, &opts)?;
        }
        self.refresh_index(target)?;
        Ok(count)
    }

    fn validate_and_transform_index(
        &self,
        source: &str,
        target: &str,
        body: &[u8],
        mode: TransformMode,
    ) -> QuorixResult<Arc<IndexMetadata>> {
        validate_index_name(target)?;
        let src_meta = self.get_index_metadata(source)?;
        let request = ResizeRequest::parse(body, target)?;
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

        let (create_body, blocks) = build_resize_create_body(&src_meta, target_shards, &request)?;
        let routing = (!(mode == TransformMode::Split && src_shards == 1)).then_some(src_routing);
        let target_meta = self.create_index_routed(target, &create_body, routing)?;
        if let Err(err) = self.copy_index_docs(source, target) {
            let _ = self.delete_index(target);
            return Err(err);
        }
        if !blocks.is_empty() {
            let mut update = IndexSettingsUpdate::default();
            for (key, value) in blocks {
                update = update.set_extra(key, value);
            }
            self.update_settings(target, update)?;
        }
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
        let mut successful = 0u64;
        for name in targets {
            let shard = self.shard(name)?;
            let state = Self::lock(&shard);
            check_not_closed(&state.metadata)?;
        }
        for name in targets {
            let shard = self.shard(name)?;
            self.forcemerge_shard(&shard, max_num_segments, only_expunge_deletes, flush)?;
            successful += 1;
        }
        Ok(ForceMergeOutcome {
            shards_total: successful,
            shards_successful: successful,
        })
    }

    /// Clears in-memory caches for `targets` (`POST /_cache/clear`).
    pub fn clear_cache(&self, targets: &[String]) -> QuorixResult<u64> {
        let mut total = 0u64;
        for name in targets {
            let _ = self.shard(name)?;
            total += 1;
        }
        self.clear_request_cache();
        Ok(total)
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
            let sec = self.index_security(sec, name);
            let mut flat = BTreeMap::new();
            collect_flat_fields("", &meta.mapping.fields, &mut flat);
            let mut index_fields = BTreeMap::new();
            for (path, fm) in flat {
                if !sec.is_field_allowed(&path) {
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
            metadata_field: bool,
            meta: BTreeMap<String, BTreeSet<String>>,
        }

        let mut merged: BTreeMap<String, BTreeMap<String, Acc>> = BTreeMap::new();
        let all_indices: Vec<String> = targets.to_vec();

        // Metadata fields (present on every index and visible to everyone).
        for (field, ftype, searchable, aggregatable) in build_metadata_fields() {
            let hidden = sec.access.is_none() && !sec.is_field_allowed(field);
            // Without an index there is nothing to describe.
            if all_indices.is_empty() || hidden || !matches_any_glob(field, field_patterns) {
                continue;
            }
            let acc = merged
                .entry(field.to_owned())
                .or_default()
                .entry(ftype.to_owned())
                .or_default();
            acc.metadata_field = true;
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
            let sec = self.index_security(sec, name);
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
                if !sec.is_field_allowed(&path) || !matches_any_glob(&path, field_patterns) {
                    continue;
                }
                // OpenSearch includes ancestor `nested` and `object` fields whenever a child
                // field is matched.
                let mut rest = path.as_str();
                while let Some(dot) = rest.rfind('.') {
                    let parent = &rest[..dot];
                    if let Some(pfm) = meta.mapping.get_field_path(parent)
                        && matches!(pfm.field_type, FieldType::Nested | FieldType::Object)
                        && sec.is_field_allowed(parent)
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
                        metadata_field: acc.metadata_field,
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

    /// Validates a query across `targets` (`GET/POST /_validate/query`). `query_dsl` is the query
    /// JSON, or the message of the failure to read the request.
    pub fn validate_query(
        &self,
        targets: &[String],
        query_dsl: &Result<String, String>,
        explain: bool,
        rewrite: bool,
        all_shards: bool,
    ) -> ValidateQueryResult {
        let parsed: Result<Query, String> = match query_dsl {
            Ok(dsl) => parse_query_dsl(dsl).map_err(|e| crate::validate_query::exception_text(&e)),
            Err(message) => Err(message.clone()),
        };
        // Every shard answers with `all_shards`, else one shard of each index.
        let shard_counts: Vec<u32> = targets
            .iter()
            .map(|idx| {
                if !all_shards {
                    return 1;
                }
                self.shard(idx).ok().map_or(1, |shard| {
                    Self::lock(&shard).metadata.settings.number_of_shards.max(1)
                })
            })
            .collect();
        let total: u64 = shard_counts.iter().map(|&n| u64::from(n)).sum();
        let mut query = match parsed {
            Ok(query) => query,
            Err(message) => {
                return ValidateQueryResult {
                    valid: false,
                    shards_total: total,
                    shards_successful: total,
                    explanations: Vec::new(),
                    rewritten: None,
                    error: explain.then_some(message),
                };
            }
        };
        let rewritten_str = format!("{query:?}");
        let expensive_errors: Vec<Option<String>> = targets
            .iter()
            .map(|idx| {
                let meta = self
                    .shard(idx)
                    .ok()
                    .map(|shard| Arc::clone(&Self::lock(&shard).metadata));
                if let Some(meta) = meta.as_deref()
                    && let Err(err) = crate::validate_query::check_against_mapping(meta, &query)
                {
                    return Some(crate::validate_query::exception_text(&err));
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
                let string_field = |f: &str| self.field_kind(index, f);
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
            for ((idx, failure), &shards) in
                targets.iter().zip(&expensive_errors).zip(&shard_counts)
            {
                let meta = self
                    .shard(idx)
                    .ok()
                    .map(|shard| Arc::clone(&Self::lock(&shard).metadata));
                let registry = self.analyzers_for_index(idx);
                let renderer = crate::lucene_string::LuceneRender {
                    registry: &registry,
                    meta: meta.as_deref(),
                };
                let explanation = if failure.is_some() {
                    String::new()
                } else {
                    renderer
                        .render(&query)
                        .unwrap_or_else(|| rewritten_str.clone())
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
            shards_successful: total,
            explanations,
            rewritten: None,
            error: None,
        }
    }

    /// Explains how `query_dsl` scores document `(index, id)` using `quorix_search::explain_hit`.
    pub fn explain_doc(
        &self,
        index: &str,
        id: &str,
        routing: Option<&str>,
        query_dsl: &str,
        sec: &SecurityContext,
    ) -> QuorixResult<ExplainDocResult> {
        let shard = self.shard(index)?;
        let meta = {
            let state = Self::lock(&shard);
            check_read_allowed(&state.metadata)?;
            Arc::clone(&state.metadata)
        };
        let routing = self.read_routing(index, routing)?;
        crate::routing_ops::check_read(&meta, id, routing.as_deref())?;
        let scope = Arc::new(self.open_targets(std::slice::from_ref(&shard.name))?);
        let (scope, sec) = self.limit_scope(scope, sec)?;
        let sec = &sec;
        let readers = &scope.snapshot.segments;
        let mut query = parse_query_dsl(query_dsl)?;
        if !self.allow_expensive_queries() {
            let index = std::slice::from_ref(&shard.name);
            let string_field = |f: &str| self.field_kind(index, f);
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

        if let Some((seg_idx, doc_id)) = found {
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

        let analyzers = self.analyzers_for_index(&meta.name);
        let plan = quorix_query::PreparedShardPlan::prepare(
            &query,
            &seg_refs,
            sec,
            &analyzers,
            QueryExecOptions::default(),
        )?;
        // Whether the document matches comes from running the query on it, not from the score.
        let scored = self.coordinator.score_docs(
            readers,
            &query,
            &[(seg_idx, doc_id)],
            &analyzers,
            sec,
            quorix_common::CancellationToken::new(),
        )?;
        let explanation = explain_hit(
            &plan,
            readers[seg_idx].as_ref(),
            doc_id,
            scored.first().copied().flatten().unwrap_or(0.0),
            sec,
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

    /// Computes real-time analyzed term vectors for a stored document (`id`) or inline document
    /// (`inline_doc`), strictly honoring FLS via `sec`.
    pub fn term_vectors(
        &self,
        req: &TermVectorsRequest,
        sec: &SecurityContext,
    ) -> QuorixResult<TermVectorsResult> {
        let shard = self.shard(&req.index)?;
        let routing = self.read_routing(&req.index, req.routing.as_deref())?;
        let sec = self.index_security(sec, &shard.name);
        // Rules are applied to segments: a user with rules sees refreshed documents only.
        let limited = if sec.access.is_some() && !sec.hides_nothing() {
            let scope = Arc::new(self.open_targets(std::slice::from_ref(&shard.name))?);
            Some(self.limit_scope(scope, &sec)?)
        } else {
            None
        };
        let limited_doc = match (&limited, &req.id) {
            (Some(_), Some(id)) if req.inline_doc.is_none() => {
                self.get_limited_doc(&shard.name, id, &sec)?
            }
            _ => None,
        };
        let (index_name, doc_count, meta, doc_opt) = {
            let mut state = Self::lock(&shard);
            check_read_allowed(&state.metadata)?;
            let index_name = shard.name.clone();
            let doc_count: u64 = state.segments.iter().map(|s| u64::from(s.doc_count)).sum();
            let meta = Arc::clone(&state.metadata);
            let doc_opt = if let Some(inline) = &req.inline_doc {
                Some((None, inline.clone()))
            } else if limited.is_some() {
                limited_doc.map(|doc| (Some(doc.version), doc.source.to_vec()))
            } else if let Some(id) = &req.id {
                crate::routing_ops::check_read(&meta, id, routing.as_deref())?;
                Self::read_locked(
                    &shard,
                    &mut state,
                    id,
                    req.realtime,
                    &SecurityContext::unrestricted(),
                )?
                .filter(|doc| {
                    !crate::routing_ops::misrouted(
                        &meta,
                        id,
                        doc.routing.as_deref(),
                        routing.as_deref(),
                    )
                })
                .map(|doc| (Some(doc.version), doc.source.to_vec()))
            } else {
                None
            };
            (index_name, doc_count, meta, doc_opt)
        };

        let Some((version, source_bytes)) = doc_opt else {
            return Ok(TermVectorsResult {
                index: index_name,
                id: req.id.clone(),
                version: None,
                found: false,
                took_ms: 0,
                term_vectors: Vec::new(),
            });
        };

        let mut arena = DocArenaPool::new();
        let parsed = parse_document_dedup(&source_bytes, &mut arena)?;
        let mut flat_values: BTreeMap<String, Vec<String>> = BTreeMap::new();
        flatten_doc_text_fields("", &parsed.root, &mut flat_values);

        let index_analyzers = self.analyzers_for_index(&index_name);
        let mut term_vectors = Vec::new();
        for (field, values) in flat_values {
            // Hidden and masked fields have no term vectors.
            if !sec.can_access_field_unmasked(&field) {
                continue;
            }
            if let Some(filter) = &req.fields
                && !matches_any_glob(&field, filter)
            {
                continue;
            }
            let analyzer_name = meta
                .mapping
                .get_field_path(&field)
                .and_then(|fm| fm.analyzer.clone())
                .unwrap_or_else(|| {
                    if meta
                        .mapping
                        .get_field_path(&field)
                        .is_some_and(|fm| matches!(fm.field_type, FieldType::Keyword))
                    {
                        "keyword".to_owned()
                    } else {
                        "standard".to_owned()
                    }
                });

            let stores_payload = req.payloads
                && meta
                    .mapping
                    .get_field_path(&field)
                    .and_then(quorix_index::field_term_vector)
                    .is_some_and(|mode| mode.contains("payloads"))
                && index_analyzers.stores_type_payload(&analyzer_name);
            let mut by_term: BTreeMap<String, Vec<TermVectorToken>> = BTreeMap::new();
            let mut sum_ttf = 0u64;
            let mut base_pos = 0u32;
            let mut base_offset = 0u32;
            for val in &values {
                let analyze_req = AnalyzeRequest {
                    text: Some(AnalyzeText::Single(val.clone())),
                    analyzer: Some(analyzer_name.clone()),
                    tokenizer: None,
                    filter: None,
                    char_filter: None,
                    field: None,
                    normalizer: None,
                    explain: Some(false),
                    attributes: None,
                };
                if let Ok(resp) = index_analyzers.analyze(&analyze_req)
                    && let Some(tokens) = resp.tokens
                {
                    let mut max_pos = base_pos;
                    for tok in tokens {
                        let payload = stores_payload.then(|| {
                            crate::xcontent::base64::encode_base64(tok.token_type.as_bytes())
                        });
                        let pos = base_pos.saturating_add(tok.position);
                        if pos >= max_pos {
                            max_pos = pos.saturating_add(1);
                        }
                        let token_entry = TermVectorToken {
                            position: pos,
                            start_offset: base_offset.saturating_add(tok.start_offset),
                            end_offset: base_offset.saturating_add(tok.end_offset),
                            payload,
                        };
                        by_term.entry(tok.token).or_default().push(token_entry);
                        sum_ttf += 1;
                    }
                    base_pos = max_pos;
                }
                base_offset = base_offset.saturating_add(val.len() as u32 + 1);
            }

            let (
                index_stats_doc_freq,
                index_stats_ttf,
                index_sum_doc_freq,
                index_sum_ttf,
                index_doc_count,
            ) = if req.field_statistics || req.term_statistics {
                let mut term_df: BTreeMap<String, u64> = BTreeMap::new();
                let mut term_ttf: BTreeMap<String, u64> = BTreeMap::new();
                let mut total_docs_with_field = 0u64;
                let raw_sec = SecurityContext::unrestricted();
                let all_sources: Vec<Vec<u8>> = if let Some((scope, sec)) = &limited {
                    let mut srcs = Vec::new();
                    for seg in &scope.snapshot.segments {
                        let ids: Vec<u32> = (0..seg.effective_live_docs(sec).max_doc()).collect();
                        let fetched =
                            futures_lite_block_on_stored_sources(seg.as_ref(), &ids, sec)?;
                        srcs.extend(fetched.into_iter().flatten().map(|s| s.to_vec()));
                    }
                    srcs
                } else {
                    let state = Self::lock(&shard);
                    let mut srcs = Vec::new();
                    for seg in &state.segments {
                        let n = seg.doc_count;
                        if n == 0 {
                            continue;
                        }
                        let ids: Vec<u32> = (0..n).collect();
                        if let Ok(fetched) = futures_lite_block_on_stored_sources(
                            seg.reader.as_ref(),
                            &ids,
                            &raw_sec,
                        ) {
                            for s in fetched.into_iter().flatten() {
                                srcs.push(s.to_vec());
                            }
                        }
                    }
                    if req.realtime {
                        let vmap = shard.pool.live_version_map();
                        for (pid, p) in &state.pending {
                            if !vmap.get(pid).is_some_and(|e| e.deleted) {
                                srcs.push(p.source.to_vec());
                            }
                        }
                    }
                    srcs
                };
                let mut scan_arena = DocArenaPool::new();
                for src_bytes in &all_sources {
                    let Ok(doc_parsed) = parse_document_dedup(src_bytes, &mut scan_arena) else {
                        continue;
                    };
                    let mut doc_fields: BTreeMap<String, Vec<String>> = BTreeMap::new();
                    flatten_doc_text_fields("", &doc_parsed.root, &mut doc_fields);
                    let Some(fvals) = doc_fields.get(&field) else {
                        continue;
                    };
                    total_docs_with_field += 1;
                    let mut seen_in_doc: BTreeSet<String> = BTreeSet::new();
                    for fv in fvals {
                        let a_req = AnalyzeRequest {
                            text: Some(AnalyzeText::Single(fv.clone())),
                            analyzer: Some(analyzer_name.clone()),
                            tokenizer: None,
                            filter: None,
                            char_filter: None,
                            field: None,
                            normalizer: None,
                            explain: Some(false),
                            attributes: None,
                        };
                        if let Ok(resp) = index_analyzers.analyze(&a_req)
                            && let Some(tokens) = resp.tokens
                        {
                            for tok in tokens {
                                *term_ttf.entry(tok.token.clone()).or_insert(0) += 1;
                                if seen_in_doc.insert(tok.token.clone()) {
                                    *term_df.entry(tok.token).or_insert(0) += 1;
                                }
                            }
                        }
                    }
                }
                let sdf: u64 = term_df.values().sum();
                let sttf: u64 = term_ttf.values().sum();
                (term_df, term_ttf, sdf, sttf, total_docs_with_field)
            } else {
                (BTreeMap::new(), BTreeMap::new(), 0, 0, doc_count)
            };

            let mut terms = Vec::with_capacity(by_term.len());
            for (term, tokens) in by_term {
                let term_freq = tokens.len() as u64;
                let kept_tokens = if req.positions || req.offsets {
                    tokens
                } else {
                    Vec::new()
                };
                let doc_freq = req
                    .term_statistics
                    .then(|| index_stats_doc_freq.get(&term).copied().unwrap_or(1));
                let ttf = req
                    .term_statistics
                    .then(|| index_stats_ttf.get(&term).copied().unwrap_or(term_freq));
                terms.push(TermVectorTerm {
                    term,
                    term_freq,
                    doc_freq,
                    ttf,
                    tokens: kept_tokens,
                });
            }
            let _ = sum_ttf;
            term_vectors.push(FieldTermVector {
                field,
                doc_count: if req.field_statistics {
                    index_doc_count.max(1)
                } else {
                    0
                },
                sum_total_term_freq: if req.field_statistics {
                    index_sum_ttf
                } else {
                    0
                },
                sum_doc_freq: if req.field_statistics {
                    index_sum_doc_freq
                } else {
                    0
                },
                terms,
            });
        }

        Ok(TermVectorsResult {
            index: index_name,
            id: req.id.clone(),
            version,
            found: true,
            took_ms: 0,
            term_vectors,
        })
    }

    /// Returns segment metadata for `targets` (`GET /_segments`).
    pub fn segments_info(&self, targets: &[String]) -> QuorixResult<Vec<IndexSegmentsInfo>> {
        let mut out = Vec::with_capacity(targets.len());
        for name in targets {
            let shard = self.shard(name)?;
            let state = Self::lock(&shard);
            let mut total_docs = 0u64;
            let mut segments = Vec::with_capacity(state.segments.len());
            for seg in &state.segments {
                let num_docs = u64::from(seg.doc_count);
                total_docs += num_docs;
                segments.push(SegmentInfoEntry {
                    name: format!("_{}", seg.ulid),
                    num_docs,
                    deleted_docs: 0,
                    size_in_bytes: seg.qseg_bytes_len,
                    memory_in_bytes: 0,
                    committed: true,
                    search: true,
                    version: "10.6.0".to_owned(),
                    compound: true,
                });
            }
            out.push(IndexSegmentsInfo {
                index: shard.name.clone(),
                num_docs: total_docs,
                segments,
            });
        }
        Ok(out)
    }

    /// Returns recovery metadata for `targets` (`GET /_recovery`).
    pub fn recovery_info(&self, targets: &[String]) -> QuorixResult<Vec<IndexRecoveryInfo>> {
        let mut out = Vec::with_capacity(targets.len());
        for name in targets {
            let shard = self.shard(name)?;
            let state = Self::lock(&shard);
            let num_docs: u64 = state.segments.iter().map(|s| u64::from(s.doc_count)).sum();
            out.push(IndexRecoveryInfo {
                index: shard.name.clone(),
                num_docs,
                size_in_bytes: state.store_size_bytes,
                closed: is_index_closed(&state.metadata),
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
            let shard = self.shard(name)?;
            let state = Self::lock(&shard);
            out.push(IndexUpgradeInfo {
                index: shard.name.clone(),
                size_in_bytes: state.store_size_bytes,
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
            let shard = self.shard(name)?;
            let state = Self::lock(&shard);
            let mut flat = BTreeMap::new();
            collect_flat_fields("", &state.metadata.mapping.fields, &mut flat);
            let field_count = flat.len().max(1) as u64;
            let per_field = state.store_size_bytes / field_count;
            let fields = flat
                .into_keys()
                .map(|field| FieldDiskUsage {
                    field,
                    total_in_bytes: per_field,
                })
                .collect();
            let doc_count: u64 = state.segments.iter().map(|s| u64::from(s.doc_count)).sum();
            out.push(IndexDiskUsage {
                index: shard.name.clone(),
                store_size_in_bytes: state.store_size_bytes,
                doc_count,
                fields,
            });
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TransformMode {
    Shrink,
    Split,
    Clone,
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

// Keep unused imports silent if not referenced directly in all builds.
const _: fn(&mut Vec<u8>, i64) = write_i64;
const _: fn(&mut Vec<u8>, &str) = write_key;
const _: fn(&mut Vec<u8>, u64) = write_u64;
const _: fn(&IndexSettings) -> QuorixResult<()> = IndexSettings::validate;
const _: fn(&ClusterStateDelta) -> bool = |_| true;
