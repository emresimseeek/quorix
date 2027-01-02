//! Admin HTTP handler: `indices` (12 groups), `_cat` (4 groups),
//! `_cluster` (4 groups), and `_nodes` (2 groups) over a real [`SingleNodeEngine`], plus the
//! unified [`UnifiedHttpHandler`] composing [`CoreHttpHandler`] and [`AdminHttpHandler`].
//!
//! Together with this covers all 36 operation groups (`85` routes with
//! `tier == 1` in [`OPENAPI_ROUTES`](crate::router::OPENAPI_ROUTES) plus `bulk_stream`).
//! Any non-core route falls through to [`NotImplementedHandler`], returning a
//! structured `501 not_implemented_exception` OpenSearch error envelope.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hyper::body::Bytes;
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};
use quorix_analysis::AnalyzeRequest;
use quorix_common::{
    BoxFuture, IndexMetadata, IndexSettings, IndexSettingsUpdate, QuorixError, QuorixResult,
};
use quorix_index::render_mapping_json_with_analyzers;

use crate::core_handler::{CoreHttpHandler, NotImplementedHandler};
use crate::engine::{ClusterSettings, NodeStats, SingleNodeEngine};
use crate::handshake::{NodeHandshakeInfo, OPENSEARCH_BUILD_TYPE, OPENSEARCH_COMPAT_VERSION};
use crate::json_out::{
    write_arena_value, write_bool, write_i64, write_json_str, write_key, write_u64,
};
use crate::sax::{ArenaValue, DocArenaPool, parse_document_dedup};
use crate::server::{
    FullBytesBody, HttpHandler, HttpRequestContext, error_response, json_response,
};

const DEFAULT_INDEX_VERSION_CREATED: &str = "137317927";
const DEFAULT_CREATION_DATE_MS: &str = "1700000000000";

/// All 36 OpenAPI operation groups implemented by [`UnifiedHttpHandler`].
pub const CORE_IMPLEMENTED_GROUPS: &[&str] = &[
    // Core (14)
    "bulk",
    "count",
    "create",
    "delete",
    "exists",
    "exists_source",
    "get",
    "get_source",
    "index",
    "info",
    "mget",
    "msearch",
    "search",
    "update",
    // Indices (12)
    "indices.analyze",
    "indices.create",
    "indices.delete",
    "indices.exists",
    "indices.flush",
    "indices.get",
    "indices.get_mapping",
    "indices.get_settings",
    "indices.put_mapping",
    "indices.put_settings",
    "indices.refresh",
    "indices.stats",
    // Cat (4)
    "cat.health",
    "cat.indices",
    "cat.nodes",
    "cat.shards",
    // Cluster (4)
    "cluster.get_settings",
    "cluster.health",
    "cluster.put_settings",
    "cluster.stats",
    // Nodes (2)
    "nodes.info",
    "nodes.stats",
];

/// Complete list of all core and extended operation groups genuinely dispatched across
/// `CoreHttpHandler`, `AdminHttpHandler`, `cat_list_handler`, `templates_handler`,
/// `data_stream_handler`, `indices_ops_handler`, and `ingest_handler`.
///
/// Every entry corresponds to at least one entry in `OPENAPI_ROUTES` (enforced at compile time
/// by `quorix-conformance`).
pub const EXTENDED_IMPLEMENTED_GROUPS: &[&str] = &[
    // Core (15 + 4 root ops = 19)
    "bulk",
    "count",
    "create",
    "delete",
    "exists",
    "exists_source",
    "explain",
    "field_caps",
    "get",
    "get_source",
    "index",
    "info",
    "mget",
    "msearch",
    "mtermvectors",
    "ping",
    "search",
    "termvectors",
    "update",
    // Indices (46)
    "indices.add_block",
    "indices.analyze",
    "indices.clear_cache",
    "indices.clone",
    "indices.close",
    "indices.create",
    "indices.create_data_stream",
    "indices.data_streams_stats",
    "indices.delete",
    "indices.delete_alias",
    "indices.delete_data_stream",
    "indices.delete_index_template",
    "indices.delete_template",
    "indices.exists",
    "indices.exists_alias",
    "indices.exists_index_template",
    "indices.exists_template",
    "indices.flush",
    "indices.forcemerge",
    "indices.get",
    "indices.get_alias",
    "indices.get_data_stream",
    "indices.get_field_mapping",
    "indices.get_index_template",
    "indices.get_mapping",
    "indices.get_settings",
    "indices.get_template",
    "indices.get_upgrade",
    "indices.open",
    "indices.put_alias",
    "indices.put_index_template",
    "indices.put_mapping",
    "indices.put_settings",
    "indices.put_template",
    "indices.recovery",
    "indices.refresh",
    "indices.resolve_index",
    "indices.rollover",
    "indices.segments",
    "indices.shard_stores",
    "indices.shrink",
    "indices.simulate_index_template",
    "indices.simulate_template",
    "indices.split",
    "indices.stats",
    "indices.update_aliases",
    "indices.upgrade",
    "indices.validate_query",
    // Cat (24)
    "cat.aliases",
    "cat.all_pit_segments",
    "cat.allocation",
    "cat.cluster_manager",
    "cat.count",
    "cat.fielddata",
    "cat.health",
    "cat.help",
    "cat.indices",
    "cat.master",
    "cat.nodeattrs",
    "cat.nodes",
    "cat.pending_tasks",
    "cat.pit_segments",
    "cat.plugins",
    "cat.recovery",
    "cat.repositories",
    "cat.segment_replication",
    "cat.segments",
    "cat.shards",
    "cat.snapshots",
    "cat.tasks",
    "cat.templates",
    "cat.thread_pool",
    // List (3)
    "list.help",
    "list.indices",
    "list.shards",
    // Cluster (20)
    "cluster.delete_component_template",
    "cluster.delete_decommission_awareness",
    "cluster.delete_voting_config_exclusions",
    "cluster.delete_weighted_routing",
    "cluster.exists_component_template",
    "cluster.get_component_template",
    "cluster.get_decommission_awareness",
    "cluster.get_settings",
    "cluster.get_weighted_routing",
    "cluster.health",
    "cluster.pending_tasks",
    "cluster.post_voting_config_exclusions",
    "cluster.put_component_template",
    "cluster.put_decommission_awareness",
    "cluster.put_settings",
    "cluster.put_weighted_routing",
    "cluster.remote_info",
    "cluster.reroute",
    "cluster.state",
    "cluster.stats",
    // Cluster allocation / dangling (3)
    "cluster.allocation_explain",
    "dangling_indices.delete_dangling_index",
    "dangling_indices.import_dangling_index",
    "dangling_indices.list_dangling_indices",
    // Nodes (5)
    "nodes.hot_threads",
    "nodes.info",
    "nodes.reload_secure_settings",
    "nodes.stats",
    "nodes.usage",
    // Cross-cluster replication (11)
    "replication.autofollow_stats",
    "replication.create_replication_rule",
    "replication.delete_replication_rule",
    "replication.follower_stats",
    "replication.leader_stats",
    "replication.pause",
    "replication.resume",
    "replication.start",
    "replication.status",
    "replication.stop",
    "replication.update_settings",
    // Workload management (4 query group ops; stats served via extra routes)
    "wlm.create_query_group",
    "wlm.delete_query_group",
    "wlm.get_query_group",
    "wlm.update_query_group",
    // Ingest (5)
    "ingest.delete_pipeline",
    "ingest.get_pipeline",
    "ingest.processor_grok",
    "ingest.put_pipeline",
    "ingest.simulate",
    // Search Pipelines (3)
    "search_pipeline.delete",
    "search_pipeline.get",
    "search_pipeline.put",
    // Scripts & Painless execute (4)
    "delete_script",
    "get_script",
    "put_script",
    "scripts_painless_execute",
    // Remote store (1)
    "remote_store.restore",
    // Ingestion (3)
    "ingestion.get_state",
    "ingestion.pause",
    "ingestion.resume",
];

type Resp = Response<FullBytesBody>;

async fn blocking<T, Fun>(f: Fun) -> QuorixResult<T>
where
    T: Send + 'static,
    Fun: FnOnce() -> QuorixResult<T> + Send + 'static,
{
    match tokio::task::spawn_blocking(f).await {
        Ok(res) => res,
        Err(err) => Err(QuorixError::Internal {
            reason: format!("engine task failed: {err}"),
            caused_by: None,
        }),
    }
}

fn ok_json(status: StatusCode, body: Vec<u8>) -> Resp {
    json_response(status, Bytes::from(body))
}

fn empty(status: StatusCode) -> Resp {
    json_response(status, Bytes::new())
}

fn required_param(ctx: &HttpRequestContext, name: &str) -> QuorixResult<String> {
    ctx.matched
        .param(name)
        .map(str::to_owned)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("missing required path parameter [{name}]"),
        })
}

fn param_bool(params: &BTreeMap<String, String>, name: &str, default: bool) -> QuorixResult<bool> {
    match params.get(name).map(String::as_str) {
        None => Ok(default),
        Some("" | "true") => Ok(true),
        Some("false") => Ok(false),
        Some(other) => Err(QuorixError::IllegalArgument {
            reason: format!(
                "Failed to parse value [{other}] as only [true] or [false] are allowed for parameter [{name}]"
            ),
        }),
    }
}

fn now_epoch_millis() -> u64 {
    #[cfg(not(miri))]
    {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
    }
    #[cfg(miri)]
    {
        1_700_000_000_000
    }
}

fn glob_match(pattern: &str, text: &str) -> bool {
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

fn matches_any_pattern(name: &str, filter: Option<&str>) -> bool {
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
        .any(|p| glob_match(p, name))
}

/// `_shards` of an index level answer: every copy of the indices counts, copies without a node
/// are not successful (as in OpenSearch).
fn local_split_unit_roles(
    index: Option<&crate::cluster_view::IndexView>,
    local_id: &quorix_common::NodeId,
) -> Option<BTreeMap<u32, bool>> {
    let iv = index?;
    let mut roles = BTreeMap::new();
    for routing in &iv.routing {
        if routing.node_id.as_ref() == Some(local_id) {
            roles
                .entry(routing.shard_id.as_u32())
                .and_modify(|primary| *primary |= routing.primary)
                .or_insert(routing.primary);
        }
    }
    Some(roles)
}

fn write_shards_header(out: &mut Vec<u8>, engine: &SingleNodeEngine, names: &[String]) {
    let view = crate::cluster_view::ClusterView::of(engine);
    let counts = view.local_primary_counts(names);
    out.extend_from_slice(b"\"_shards\":{\"total\":");
    write_u64(out, counts.active + counts.initializing + counts.unassigned);
    out.extend_from_slice(b",\"successful\":");
    write_u64(out, counts.active);
    out.extend_from_slice(b",\"failed\":0}");
}

// ---------------------------------------------------------------------------------------------
// Settings flattening / nesting (zero sonic_rs::Value)
// ---------------------------------------------------------------------------------------------

fn flatten_arena_object(
    prefix: &str,
    obj: &crate::sax::DedupObject<'_>,
    out: &mut Vec<(String, Option<String>)>,
) {
    for field in obj.iter() {
        let key = if prefix.is_empty() {
            field.key.to_owned()
        } else {
            format!("{prefix}.{}", field.key)
        };
        match &field.value {
            ArenaValue::Object(nested) => flatten_arena_object(&key, nested, out),
            ArenaValue::Null => out.push((key, None)),
            other => {
                let mut buf = Vec::new();
                write_arena_value(&mut buf, other);
                let raw = String::from_utf8(buf).unwrap_or_else(|_| "null".to_owned());
                out.push((key, Some(raw)));
            }
        }
    }
}

fn unquote_json_scalar(raw: &str) -> String {
    if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        serde_json::from_str::<String>(raw).unwrap_or_else(|_| raw[1..raw.len() - 1].to_owned())
    } else {
        raw.to_owned()
    }
}

/// Renders a map of dotted keys (`key -> raw JSON literal`) either flat or nested as JSON.
pub(crate) fn write_settings_map(
    out: &mut Vec<u8>,
    entries: &BTreeMap<String, String>,
    flat: bool,
) {
    if flat {
        out.push(b'{');
        for (i, (k, raw)) in entries.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            write_key(out, k);
            out.extend_from_slice(raw.as_bytes());
        }
        out.push(b'}');
        return;
    }

    // Build a lightweight nested trie without allocating any JSON DOM.
    enum Node<'a> {
        Leaf(&'a str),
        Map(BTreeMap<String, Node<'a>>),
    }

    fn insert<'a>(map: &mut BTreeMap<String, Node<'a>>, prefix: &str, path: &str, val: &'a str) {
        if let Some((head, tail)) = path.split_once('.') {
            let key = format!("{prefix}{head}");
            // Matches OpenSearch `Settings.processSetting`: if a scalar leaf already exists at
            // `head` (e.g. `index.codec` beside `index.codec.compression_level`), keep the scalar
            // and store the child under a dotted sibling key.
            if matches!(map.get(&key), Some(Node::Leaf(_))) {
                let next_prefix = format!("{key}.");
                insert(map, &next_prefix, tail, val);
                return;
            }
            let entry = map.entry(key).or_insert_with(|| Node::Map(BTreeMap::new()));
            if let Node::Map(sub) = entry {
                insert(sub, "", tail, val);
            }
        } else {
            map.insert(format!("{prefix}{path}"), Node::Leaf(val));
        }
    }

    fn write_node(out: &mut Vec<u8>, map: &BTreeMap<String, Node<'_>>) {
        out.push(b'{');
        for (i, (k, node)) in map.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            write_key(out, k);
            match node {
                Node::Leaf(raw) => out.extend_from_slice(raw.as_bytes()),
                Node::Map(sub) => write_node(out, sub),
            }
        }
        out.push(b'}');
    }

    let mut root = BTreeMap::new();
    for (k, v) in entries {
        insert(&mut root, "", k.as_str(), v.as_str());
    }
    write_node(out, &root);
}

pub(crate) fn index_settings_to_dotted(meta: &IndexMetadata) -> BTreeMap<String, String> {
    let s: &IndexSettings = &meta.settings;
    let mut map = BTreeMap::new();
    let quote = |v: &str| {
        let mut buf = Vec::new();
        write_json_str(&mut buf, v);
        String::from_utf8(buf).unwrap_or_else(|_| "\"\"".to_owned())
    };
    map.insert(
        "index.creation_date".to_owned(),
        quote(DEFAULT_CREATION_DATE_MS),
    );
    map.insert(
        "index.number_of_shards".to_owned(),
        quote(&s.number_of_shards.to_string()),
    );
    map.insert(
        "index.number_of_replicas".to_owned(),
        quote(&s.number_of_replicas.to_string()),
    );
    map.insert("index.provided_name".to_owned(), quote(&meta.name));
    map.insert(
        "index.uuid".to_owned(),
        quote(&meta.uuid.to_hyphenated_string()),
    );
    map.insert(
        "index.version.created".to_owned(),
        quote(DEFAULT_INDEX_VERSION_CREATED),
    );
    if s.refresh_interval_ms != quorix_common::DEFAULT_REFRESH_INTERVAL_MS
        || s.extra.contains_key("__quorix_refresh_interval_explicit")
    {
        map.insert(
            "index.refresh_interval".to_owned(),
            quote(&format_refresh_interval(s.refresh_interval_ms)),
        );
    } else if s.extra.contains_key("__quorix_refresh_interval_null") {
        map.insert("index.refresh_interval".to_owned(), "null".to_owned());
    }
    if s.total_fields_limit != quorix_common::DEFAULT_TOTAL_FIELDS_LIMIT {
        map.insert(
            "index.mapping.total_fields.limit".to_owned(),
            quote(&s.total_fields_limit.to_string()),
        );
    }
    map.insert("index.replication.type".to_owned(), quote("DOCUMENT"));
    for (k, v) in &s.extra {
        if k.starts_with("__quorix_") {
            continue;
        }
        let full_key = if k.starts_with("index.") {
            k.clone()
        } else {
            format!("index.{k}")
        };
        if crate::index_settings::is_list(&full_key) && v.trim_start().starts_with('[') {
            map.insert(full_key, v.clone());
        } else {
            map.insert(full_key, quote(v));
        }
    }
    if let Some(raw) = s.extra.get("__quorix_analysis")
        && let Ok(serde_json::Value::Object(analysis)) =
            serde_json::from_str::<serde_json::Value>(raw)
    {
        fn flatten(prefix: &str, value: &serde_json::Value, out: &mut BTreeMap<String, String>) {
            match value {
                serde_json::Value::Object(map) => {
                    for (k, v) in map {
                        flatten(&format!("{prefix}.{k}"), v, out);
                    }
                }
                serde_json::Value::Number(n) => {
                    out.insert(prefix.to_owned(), format!("\"{n}\""));
                }
                serde_json::Value::Bool(b) => {
                    out.insert(prefix.to_owned(), format!("\"{b}\""));
                }
                other => {
                    if let Ok(serialized) = serde_json::to_string(other) {
                        out.insert(prefix.to_owned(), serialized);
                    }
                }
            }
        }
        for (k, v) in &analysis {
            flatten(&format!("index.analysis.{k}"), v, &mut map);
        }
    }
    if s.extra.get("index.knn").is_some_and(|v| v == "true") {
        // OpenSearch k-NN enables derived source and overrides merge policy defaults on k-NN indices.
        map.entry("index.knn.derived_source.enabled".to_owned())
            .or_insert_with(|| quote("true"));
        map.entry("index.merge.policy.floor_segment".to_owned())
            .or_insert_with(|| quote("2mb"));
        map.entry("index.merge.policy.max_merge_at_once".to_owned())
            .or_insert_with(|| quote("10"));
    }
    map
}

/// Readable creation date and version next to the raw values, for `?human`.
fn add_human_settings(map: &mut BTreeMap<String, String>) {
    let created_ms = map
        .get("index.creation_date")
        .and_then(|raw| raw.trim_matches('"').parse::<i64>().ok());
    if let Some(ms) = created_ms
        && let Ok(stamp) = jiff::Timestamp::from_millisecond(ms)
    {
        let text = stamp.strftime("%Y-%m-%dT%H:%M:%S.%3fZ");
        map.insert(
            "index.creation_date_string".to_owned(),
            format!("\"{text}\""),
        );
    }
    map.insert(
        "index.version.created_string".to_owned(),
        "\"3.10.1\"".to_owned(),
    );
}

/// Takes the settings out of `update` that the index has already set (`preserve_existing`).
fn drop_existing_settings(update: &mut IndexSettingsUpdate, meta: &IndexMetadata) {
    let present = index_settings_to_dotted(meta);
    // The number of replicas is always set on an index.
    update.number_of_replicas = None;
    if present.contains_key("index.refresh_interval") {
        update.refresh_interval_ms = None;
        update.extra.remove("__quorix_refresh_interval_explicit");
    }
    if present.contains_key("index.mapping.total_fields.limit") {
        update.total_fields_limit = None;
    }
    update.extra.retain(|key, _| {
        let full = if key.starts_with("index.") {
            key.clone()
        } else {
            format!("index.{key}")
        };
        !present.contains_key(&full)
    });
}

fn default_index_settings_dotted() -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    map.insert("index.refresh_interval".to_owned(), "\"1s\"".to_owned());
    map.insert(
        "index.mapping.total_fields.limit".to_owned(),
        "\"1000\"".to_owned(),
    );
    map.insert("index.max_result_window".to_owned(), "\"10000\"".to_owned());
    for (key, value) in [
        ("index.max_inner_result_window", "100"),
        ("index.max_rescore_window", "10000"),
        ("index.max_script_fields", "32"),
        ("index.max_docvalue_fields_search", "100"),
        ("index.max_ngram_diff", "1"),
        ("index.max_shingle_diff", "3"),
        ("index.max_terms_count", "65536"),
        ("index.max_regex_length", "1000"),
        ("index.max_adjacency_matrix_filters", "100"),
        ("index.highlight.max_analyzed_offset", "1000000"),
        ("index.analyze.max_token_count", "10000"),
        ("index.query.max_nested_depth", "20"),
        ("index.max_slices_per_scroll", "1024"),
        ("index.max_slices_per_pit", "1024"),
        ("index.max_refresh_listeners", "1000"),
        ("index.routing_partition_size", "1"),
    ] {
        map.insert(key.to_owned(), format!("\"{value}\""));
    }
    map.insert("index.query.default_field".to_owned(), "[\"*\"]".to_owned());
    for key in [
        "index.sort.field",
        "index.sort.order",
        "index.sort.missing",
        "index.sort.mode",
    ] {
        map.insert(key.to_owned(), "[]".to_owned());
    }
    map.insert("index.gc_deletes".to_owned(), "\"60s\"".to_owned());
    map
}

fn format_refresh_interval(ms: u64) -> String {
    if ms == u64::MAX {
        return "-1".to_owned();
    }
    if ms > 0 && ms.is_multiple_of(1000) {
        return format!("{}s", ms / 1000);
    }
    format!("{ms}ms")
}

fn parse_refresh_interval_ms(raw: &str) -> QuorixResult<u64> {
    crate::setting_values::parse_time_ms("index.refresh_interval", raw)
        .map(|v| v.unwrap_or(u64::MAX))
}

fn canonical_extra_setting_key(short: &str) -> String {
    if short.starts_with("index.") {
        short.to_owned()
    } else if short.starts_with("blocks.")
        || matches!(short, "state" | "default_pipeline" | "final_pipeline")
        || crate::index_settings::is_stored(short)
    {
        format!("index.{short}")
    } else {
        short.to_owned()
    }
}

fn parse_index_settings_update(body: &[u8]) -> QuorixResult<IndexSettingsUpdate> {
    let trimmed = body.trim_ascii();
    if trimmed.is_empty() {
        return Ok(IndexSettingsUpdate::default());
    }
    let mut pool = DocArenaPool::new();
    let doc = parse_document_dedup(trimmed, &mut pool)?;
    let mut flat = Vec::new();
    flatten_arena_object("", &doc.root, &mut flat);

    // `{"settings": {...}}` carries the same settings as the object inside.
    if !flat.is_empty() && flat.iter().all(|(key, _)| key.starts_with("settings.")) {
        for (key, _) in &mut flat {
            key.drain(.."settings.".len());
        }
    }
    if flat.is_empty() {
        return Err(QuorixError::ActionRequestValidation {
            reason: "Validation Failed: 1: no settings to update;".to_owned(),
        });
    }
    let codec = flat.iter().find_map(|(key, value)| {
        let short = key.strip_prefix("index.").unwrap_or(key);
        (short == "codec")
            .then_some(value.as_ref())
            .flatten()
            .map(|raw| unquote_json_scalar(raw))
    });
    let mut update = IndexSettingsUpdate::default();
    for (key, value) in flat {
        let short = key.strip_prefix("index.").unwrap_or(&key);
        crate::index_settings::reject_unsupported_setting(short)?;
        // `index.index.x` is a setting named `index.x` below the index prefix.
        if !crate::index_settings::is_known(short) || short.starts_with("index.") {
            return Err(crate::index_settings::unknown_setting(&key));
        }
        // Non-dynamic private settings like `index.creation_date` fall through so
        // `update_settings` reports `Can't update non dynamic settings [...]`.
        if crate::index_settings::is_private(short) && matches!(short, "uuid" | "version.created") {
            return Err(QuorixError::Typed {
                status: 400,
                error_type: "settings_exception".to_owned(),
                reason: format!(
                    "can not update private setting [index.{short}]; this setting is managed by OpenSearch"
                ),
                caused_by: None,
            });
        }
        match (short, value) {
            ("number_of_replicas", Some(raw)) => {
                let s = unquote_json_scalar(&raw);
                crate::index_settings::validate_value("index.number_of_replicas", &s)?;
                let n =
                    s.trim_ascii()
                        .parse::<u32>()
                        .map_err(|_| QuorixError::IllegalArgument {
                            reason: format!(
                                "Failed to parse value [{s}] for setting [index.number_of_replicas]"
                            ),
                        })?;
                update.number_of_replicas = Some(n);
            }
            ("refresh_interval", Some(raw)) => {
                let s = unquote_json_scalar(&raw);
                update.refresh_interval_ms = Some(parse_refresh_interval_ms(&s)?);
                update
                    .extra
                    .insert("__quorix_refresh_interval_null".to_owned(), None);
                update.extra.insert(
                    "__quorix_refresh_interval_explicit".to_owned(),
                    Some("true".to_owned()),
                );
            }
            ("refresh_interval", None) => {
                update.refresh_interval_ms = Some(quorix_common::DEFAULT_REFRESH_INTERVAL_MS);
                update
                    .extra
                    .insert("__quorix_refresh_interval_null".to_owned(), None);
                update
                    .extra
                    .insert("__quorix_refresh_interval_explicit".to_owned(), None);
            }
            ("mapping.total_fields.limit", Some(raw)) => {
                let s = unquote_json_scalar(&raw);
                crate::index_settings::validate_value("index.mapping.total_fields.limit", &s)?;
                let n = s
                    .parse::<usize>()
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!(
                            "failed to parse value [{s}] for [index.mapping.total_fields.limit]"
                        ),
                    })?;
                update.total_fields_limit = Some(n);
            }
            (other, Some(raw)) => {
                let s = unquote_json_scalar(&raw);
                let full = if other.starts_with("index.") {
                    other.to_owned()
                } else {
                    format!("index.{other}")
                };
                // OpenSearch validates `index.store.type` when creating shards, not in settings update,
                // so open-index updates report it as non-dynamic instead of invalid value.
                if other != "store.type" {
                    crate::setting_values::validate_value_with_context(
                        &full,
                        &s,
                        codec.as_deref(),
                        false,
                    )?;
                }
                crate::knn_handler::validate_knn_index_setting(other, &s)?;
                let canonical = canonical_extra_setting_key(other);
                let value = if crate::index_settings::is_stored(other) {
                    crate::index_settings::canonical_value(other, &s)
                } else {
                    s
                };
                // A value from the create request sits under the prefixed key; it must not
                // outlive the update.
                if !canonical.starts_with("index.") {
                    update.extra.insert(format!("index.{canonical}"), None);
                }
                update.extra.insert(canonical, Some(value));
            }
            (other, None) => {
                let canonical = canonical_extra_setting_key(other);
                if !canonical.starts_with("index.") {
                    update.extra.insert(format!("index.{canonical}"), None);
                }
                update.extra.insert(canonical, None);
            }
        }
    }
    Ok(update)
}

// ---------------------------------------------------------------------------------------------
// _stats JSON writers
// ---------------------------------------------------------------------------------------------

fn parse_metric_filter(raw: Option<&str>) -> Option<BTreeSet<String>> {
    let raw = raw?.trim();
    if raw.is_empty() || raw == "_all" {
        return None;
    }
    let set: BTreeSet<String> = raw
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if set.is_empty() || set.contains("_all") {
        None
    } else {
        Some(set)
    }
}

fn write_remote_store_stats_json(out: &mut Vec<u8>, stats: &quorix_cluster::RemoteStoreStats) {
    out.push(b'{');
    write_key(out, "segments_uploaded");
    write_u64(out, stats.segments_uploaded);
    out.push(b',');
    write_key(out, "segments_dedup_skipped");
    write_u64(out, stats.segments_dedup_skipped);
    out.push(b',');
    write_key(out, "segment_upload_bytes");
    write_u64(out, stats.segment_upload_bytes);
    out.push(b',');
    write_key(out, "segments_downloaded");
    write_u64(out, stats.segments_downloaded);
    out.push(b',');
    write_key(out, "segment_download_bytes");
    write_u64(out, stats.segment_download_bytes);
    out.push(b',');
    write_key(out, "checksum_failures");
    write_u64(out, stats.checksum_failures);
    out.push(b',');
    write_key(out, "restores_completed");
    write_u64(out, stats.restores_completed);
    out.push(b',');
    write_key(out, "term_gc_deleted_objects");
    write_u64(out, stats.term_gc_deleted_objects);
    out.push(b'}');
}

/// A stable commit id for the shard level report.
fn commit_id_of(name: &str) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in name.bytes() {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    format!("{hash:016x}{:06x}", name.len())
}

/// The metrics a `_stats` path may name.
const INDEX_METRICS: [&str; 18] = [
    "_all",
    "store",
    "indexing",
    "get",
    "search",
    "merge",
    "flush",
    "refresh",
    "query_cache",
    "fielddata",
    "docs",
    "warmer",
    "completion",
    "segments",
    "translog",
    "suggest",
    "request_cache",
    "recovery",
];

/// Metric list and report options of an indices stats request.
fn indices_stats_options(
    ctx: &HttpRequestContext,
) -> QuorixResult<(Option<BTreeSet<String>>, crate::stats_model::StatsOptions)> {
    let raw = ctx.matched.param("metric");
    let given: Vec<&str> = raw
        .map(|r| {
            r.split(',')
                .map(str::trim)
                .filter(|m| !m.is_empty())
                .collect()
        })
        .unwrap_or_default();
    if let Some(err) = crate::stats_model::unrecognized_metrics(
        &ctx.uri.path().replace("%2C", ","),
        &given,
        &INDEX_METRICS,
    ) {
        return Err(err);
    }
    let metrics: Option<BTreeSet<String>> = if given.is_empty() || given.contains(&"_all") {
        None
    } else {
        let mut set: BTreeSet<String> = given.iter().map(|m| (*m).to_owned()).collect();
        if set.contains("suggest") {
            set.insert("search".to_owned());
        }
        Some(set)
    };
    let list = |name: &str| -> Vec<String> {
        ctx.query
            .extra
            .get(name)
            .map(|v| {
                v.split(',')
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    };
    let fields = list("fields");
    let mut fielddata_fields = list("fielddata_fields");
    fielddata_fields.extend(fields.iter().cloned());
    let mut completion_fields = list("completion_fields");
    completion_fields.extend(fields);
    let opts = crate::stats_model::StatsOptions {
        human: ctx.query.human,
        metrics: metrics.clone(),
        fielddata_fields,
        completion_fields,
        groups: list("groups"),
        include_file_sizes: param_bool(&ctx.query.extra, "include_segment_file_sizes", false)?,
    };
    Ok((metrics, opts))
}

fn want_metric(filter: Option<&BTreeSet<String>>, name: &str) -> bool {
    filter.is_none_or(|f| f.contains(name))
}

// ---------------------------------------------------------------------------------------------
// _cat formatting helpers
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// AdminHttpHandler
// ---------------------------------------------------------------------------------------------

/// handler for `indices` (12 groups), `_cat` (4 groups), `_cluster` (4 groups), and
/// `_nodes` (2 groups) over a [`SingleNodeEngine`].
pub struct AdminHttpHandler<F = NotImplementedHandler> {
    engine: Arc<SingleNodeEngine>,
    info: NodeHandshakeInfo,
    fallback: F,
}

impl<F> std::fmt::Debug for AdminHttpHandler<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdminHttpHandler")
            .field("engine", &self.engine)
            .finish_non_exhaustive()
    }
}

impl AdminHttpHandler<NotImplementedHandler> {
    /// Creates an admin handler whose non-admin routes answer `501 not_implemented_exception`.
    #[must_use]
    pub fn new(engine: Arc<SingleNodeEngine>, info: NodeHandshakeInfo) -> Self {
        Self {
            engine,
            info,
            fallback: NotImplementedHandler,
        }
    }
}

fn sanitize_mapping_properties(props: &mut serde_json::Value) {
    let Some(map) = props.as_object_mut() else {
        return;
    };
    for (_name, def) in map.iter_mut() {
        let Some(obj) = def.as_object_mut() else {
            continue;
        };
        let ty = obj
            .get("type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_owned();
        if matches!(ty.as_str(), "text" | "match_only_text")
            && obj.get("doc_values").and_then(serde_json::Value::as_bool) == Some(true)
        {
            obj.remove("doc_values");
        }
        if let Some(sub) = obj.get_mut("fields") {
            sanitize_mapping_properties(sub);
        }
        if let Some(props) = obj.get_mut("properties") {
            sanitize_mapping_properties(props);
        }
    }
}

fn check_create_index_keys(body: &[u8]) -> QuorixResult<()> {
    let Ok(serde_json::Value::Object(map)) = serde_json::from_slice(body) else {
        return Ok(());
    };
    match map.keys().find(|key| {
        !matches!(
            key.as_str(),
            "settings" | "mappings" | "aliases" | "context"
        )
    }) {
        None => Ok(()),
        Some(key) => Err(QuorixError::ParseException {
            reason: format!("unknown key [{key}] for create index"),
            caused_by: None,
        }),
    }
}

/// A mapping that a new index refuses is reported with the reason once more as its cause.
fn mapping_refused(err: QuorixError) -> QuorixError {
    match err {
        QuorixError::MapperParsing {
            reason,
            index,
            caused_by: None,
        } => {
            let inner = reason
                .strip_prefix("Failed to parse mapping [_doc]: ")
                .unwrap_or(&reason);
            QuorixError::MapperParsing {
                reason: format!("Failed to parse mapping [_doc]: {inner}"),
                index,
                caused_by: Some(Box::new(quorix_common::CausedBy::new(
                    "mapper_parsing_exception",
                    inner,
                ))),
            }
        }
        other => other,
    }
}

fn sanitize_create_index_body(body: &[u8]) -> Vec<u8> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return body.to_vec();
    }
    let Ok(mut value) = serde_json::from_slice::<serde_json::Value>(body) else {
        return body.to_vec();
    };
    if let Some(props) = value
        .get_mut("mappings")
        .and_then(|m| m.get_mut("properties"))
    {
        sanitize_mapping_properties(props);
    }
    serde_json::to_vec(&value).unwrap_or_else(|_| body.to_vec())
}

impl<F> AdminHttpHandler<F> {
    /// Creates an admin handler delegating unmatched routes to `fallback`.
    #[must_use]
    pub const fn with_fallback(
        engine: Arc<SingleNodeEngine>,
        info: NodeHandshakeInfo,
        fallback: F,
    ) -> Self {
        Self {
            engine,
            info,
            fallback,
        }
    }

    /// Returns the backing engine.
    #[must_use]
    pub const fn engine(&self) -> &Arc<SingleNodeEngine> {
        &self.engine
    }

    /// Returns the node handshake info.
    #[must_use]
    pub const fn info(&self) -> &NodeHandshakeInfo {
        &self.info
    }
}

impl<F> AdminHttpHandler<F> {
    // ----- Indices (12 groups) ---------------------------------------------------------------

    async fn op_indices_create(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let index = required_param(ctx, "index")?;
        check_create_index_keys(ctx.effective_body.as_ref())?;
        let body = sanitize_create_index_body(ctx.effective_body.as_ref());
        let explicit = match ctx.query.extra.get("wait_for_active_shards") {
            Some(raw) => crate::cluster_health::parse_active_shards(raw)?,
            None => None,
        };
        let timeout = match ctx.query.extra.get("timeout") {
            Some(raw) => crate::search_dsl::parse_timeout(raw)?,
            None => Some(std::time::Duration::from_secs(30)),
        };
        let engine = Arc::clone(&self.engine);
        let meta = blocking(move || engine.create_index(&index, &body))
            .await
            .map_err(mapping_refused)?;
        let wanted = explicit.or_else(|| {
            meta.settings
                .extra
                .get("index.write.wait_for_active_shards")
                .or_else(|| meta.settings.extra.get("write.wait_for_active_shards"))
                .and_then(|raw| {
                    crate::cluster_health::parse_active_shards(raw)
                        .ok()
                        .flatten()
                })
        });
        let shards_acknowledged = self.await_active_copies(&meta.name, wanted, timeout).await;
        let warn_derived_source = crate::index_settings::create_body_has_derived_source_warning(
            ctx.effective_body.as_ref(),
        );
        let mut out = Vec::with_capacity(96);
        out.extend_from_slice(b"{\"acknowledged\":true,\"shards_acknowledged\":");
        write_bool(&mut out, shards_acknowledged);
        out.extend_from_slice(b",\"index\":");
        write_json_str(&mut out, &meta.name);
        out.push(b'}');
        let mut resp = ok_json(StatusCode::OK, out);
        if warn_derived_source
            && let Ok(val) =
                hyper::header::HeaderValue::from_str(crate::index_settings::DERIVED_SOURCE_WARNING)
        {
            resp.headers_mut().append(hyper::header::WARNING, val);
        }
        Ok(resp)
    }

    /// Whether the new index `name` has the active copies asked for, waiting for them (on state
    /// changes, not by polling) when the request names a count. Without a count the primaries
    /// must be active, and nobody waits.
    async fn await_active_copies(
        &self,
        name: &str,
        wanted: Option<crate::cluster_health::ActiveShards>,
        timeout: Option<std::time::Duration>,
    ) -> bool {
        use crate::cluster_health::ActiveShards;
        let enough = || {
            let view = crate::cluster_view::ClusterView::of(&self.engine);
            crate::cluster_health::index_is_active(
                &view,
                name,
                wanted.unwrap_or(ActiveShards::Count(1)),
            )
        };
        if enough() {
            return true;
        }
        if wanted.is_none() {
            return false;
        }
        let store = Arc::clone(self.engine.metadata_store());
        let mut versions = quorix_common::MetadataStore::subscribe(store.as_ref());
        let mut open_watch = self.engine.cluster().primary_open_watch();
        let limit = timeout.unwrap_or(std::time::Duration::from_secs(3600));
        crate::cluster_health::wait_for_change(&mut versions, open_watch.as_mut(), limit, || {
            if enough() { Ok(()) } else { Err(()) }
        })
        .await
        .is_ok()
    }

    async fn op_indices_delete(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let expr = required_param(ctx, "index")?;
        let opts = crate::index_expr::options_of(
            ctx,
            quorix_index::IndicesOptions {
                expand_closed: true,
                ignore_aliases: true,
                allow_data_streams: false,
                ..quorix_index::IndicesOptions::strict_expand_open()
            },
        )?;
        let engine = Arc::clone(&self.engine);
        blocking(move || {
            engine.fail_destructive(&expr)?;
            let state = engine.metadata_store().current_state();
            if !opts.ignore_unavailable {
                for part in expr.split(',').map(str::trim).filter(|p| !p.is_empty()) {
                    if part.contains('*')
                        || part == "_all"
                        || state.indices_by_name.contains_key(part)
                    {
                        continue;
                    }
                    if state.alias(part).is_none() {
                        continue;
                    }
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "The provided expression [{part}] matches an alias, specify the corresponding concrete indices instead."
                        ),
                    });
                }
            }
            let targets = quorix_index::resolve_indices_with(&state, Some(&expr), &opts)?;
            for ds in state.data_streams.values() {
                if let Some(index) = ds.current_write_index()
                    && targets.iter().any(|name| name == index)
                {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "index [{index}] is the write index for data stream [{}] and cannot be deleted",
                            ds.name
                        ),
                    });
                }
            }
            // All or nothing: a block on one index keeps the others too.
            for meta in targets.iter().filter_map(|name| state.index_by_name(name)) {
                crate::indices_ops::check_delete_index_allowed(meta)?;
            }
            for name in &targets {
                engine.delete_index(name)?;
            }
            Ok(())
        })
        .await?;
        Ok(ok_json(
            StatusCode::OK,
            br#"{"acknowledged":true}"#.to_vec(),
        ))
    }

    async fn op_indices_exists(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let expr = required_param(ctx, "index")?;
        let opts = crate::index_expr::options_of(ctx, crate::index_expr::open_and_closed())?;
        let engine = Arc::clone(&self.engine);
        let exists = blocking(move || {
            let state = engine.metadata_store().current_state();
            match quorix_index::resolve_indices_with(&state, Some(&expr), &opts) {
                Ok(_) => Ok(true),
                Err(QuorixError::IndexNotFound { .. }) => Ok(false),
                Err(err) => Err(err),
            }
        })
        .await?;
        Ok(empty(if exists {
            StatusCode::OK
        } else {
            StatusCode::NOT_FOUND
        }))
    }

    async fn op_indices_get(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let expr = required_param(ctx, "index")?;
        let include_defaults = param_bool(&ctx.query.extra, "include_defaults", false)?;
        let flat_settings = param_bool(&ctx.query.extra, "flat_settings", false)?;
        let engine = Arc::clone(&self.engine);
        let opts =
            crate::index_expr::options_of(ctx, quorix_index::IndicesOptions::strict_expand_open())?;
        let human = crate::index_expr::human_asked(ctx);
        let metas = blocking(move || {
            let state = engine.metadata_store().current_state();
            let targets = quorix_index::resolve_indices_with(&state, Some(&expr), &opts)?;
            targets
                .into_iter()
                .map(|name| engine.get_index_metadata(&name))
                .collect::<QuorixResult<Vec<_>>>()
        })
        .await?;
        let defaults = include_defaults.then(default_index_settings_dotted);
        let mut out = Vec::with_capacity(metas.len() * 256 + 16);
        out.push(b'{');
        let state = self.engine.metadata_store().current_state();
        let mut data_stream_of: BTreeMap<String, String> = BTreeMap::new();
        for ds in state.data_streams.values() {
            for backing in &ds.backing_indices {
                data_stream_of.insert(backing.clone(), ds.name.clone());
            }
        }
        for (i, meta) in metas.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            write_key(&mut out, &meta.name);
            out.extend_from_slice(b"{\"aliases\":");
            let aliases: serde_json::Map<String, serde_json::Value> = state
                .aliases_for_index(&meta.name)
                .iter()
                .map(|(alias, def)| {
                    (
                        alias.clone(),
                        crate::templates_handler::alias_def_to_value(def),
                    )
                })
                .collect();
            out.extend_from_slice(serde_json::Value::Object(aliases).to_string().as_bytes());
            if let Some(ds_name) = data_stream_of.get(&meta.name) {
                out.extend_from_slice(b",\"data_stream\":");
                write_json_str(&mut out, ds_name);
            }
            out.extend_from_slice(b",\"mappings\":");
            let visible = self.engine.visible_mapping(&ctx.security_context, meta);
            let (has_ds, has_dsq) =
                crate::templates_handler::default_search_analyzer_flags(&meta.settings.extra);
            let mapping_json = render_mapping_json_with_analyzers(&visible, has_ds, has_dsq)?;
            if data_stream_of.contains_key(&meta.name) {
                let mut mapping: serde_json::Value =
                    serde_json::from_str(&mapping_json).unwrap_or_else(|_| serde_json::json!({}));
                if let Some(obj) = mapping.as_object_mut() {
                    obj.insert(
                        "_data_stream_timestamp".to_owned(),
                        serde_json::json!({ "enabled": true }),
                    );
                }
                out.extend_from_slice(
                    serde_json::to_string(&mapping)
                        .unwrap_or(mapping_json)
                        .as_bytes(),
                );
            } else {
                out.extend_from_slice(mapping_json.as_bytes());
            }
            out.extend_from_slice(b",\"settings\":");
            let mut dotted = index_settings_to_dotted(meta);
            if human {
                add_human_settings(&mut dotted);
            }
            write_settings_map(&mut out, &dotted, flat_settings);
            if let Some(defs) = &defaults {
                out.extend_from_slice(b",\"defaults\":");
                write_settings_map(&mut out, defs, flat_settings);
            }
            out.push(b'}');
        }
        out.push(b'}');
        Ok(ok_json(StatusCode::OK, out))
    }

    async fn op_indices_get_mapping(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let expr = ctx.matched.param("index").map(str::to_owned);
        let opts =
            crate::index_expr::options_of(ctx, quorix_index::IndicesOptions::strict_expand_open())?;
        let engine = Arc::clone(&self.engine);
        let metas = blocking(move || {
            let targets = quorix_index::resolve_indices_with(
                &engine.metadata_store().current_state(),
                expr.as_deref(),
                &opts,
            )?;
            targets
                .into_iter()
                .map(|name| engine.get_index_metadata(&name))
                .collect::<QuorixResult<Vec<_>>>()
        })
        .await?;
        let mut out = Vec::with_capacity(metas.len() * 128 + 16);
        out.push(b'{');
        let state = self.engine.metadata_store().current_state();
        let mut data_stream_backings: BTreeSet<String> = BTreeSet::new();
        for ds in state.data_streams.values() {
            for backing in &ds.backing_indices {
                data_stream_backings.insert(backing.clone());
            }
        }
        for (i, meta) in metas.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            write_key(&mut out, &meta.name);
            out.extend_from_slice(b"{\"mappings\":");
            let visible = self.engine.visible_mapping(&ctx.security_context, meta);
            let (has_ds, has_dsq) =
                crate::templates_handler::default_search_analyzer_flags(&meta.settings.extra);
            let rendered = render_mapping_json_with_analyzers(&visible, has_ds, has_dsq)?;
            if data_stream_backings.contains(&meta.name) {
                let mut mapping: serde_json::Value =
                    serde_json::from_str(&rendered).unwrap_or_else(|_| serde_json::json!({}));
                if let Some(obj) = mapping.as_object_mut() {
                    obj.insert(
                        "_data_stream_timestamp".to_owned(),
                        serde_json::json!({ "enabled": true }),
                    );
                }
                out.extend_from_slice(
                    serde_json::to_string(&mapping)
                        .unwrap_or(rendered)
                        .as_bytes(),
                );
            } else {
                out.extend_from_slice(rendered.as_bytes());
            }
            out.push(b'}');
        }
        out.push(b'}');
        Ok(ok_json(StatusCode::OK, out))
    }

    async fn op_indices_put_mapping(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let expr = required_param(ctx, "index")?;
        let body = ctx.effective_body.clone();
        let opts = crate::index_expr::options_of(
            ctx,
            quorix_index::IndicesOptions {
                allow_no_indices: false,
                ..quorix_index::IndicesOptions::strict_expand_open()
            },
        )?;
        let engine = Arc::clone(&self.engine);
        blocking(move || {
            let resolved = quorix_index::resolve_indices_with(
                &engine.metadata_store().current_state(),
                Some(&expr),
                &opts,
            );
            let targets = if opts.ignore_unavailable {
                resolved.map_err(crate::doc_checks::missing_index_expression)?
            } else {
                resolved?
            };
            for name in targets {
                engine.update_mapping(&name, &body)?;
            }
            Ok(())
        })
        .await?;
        Ok(ok_json(
            StatusCode::OK,
            br#"{"acknowledged":true}"#.to_vec(),
        ))
    }

    async fn op_indices_get_settings(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let expr = ctx.matched.param("index").map(str::to_owned);
        let name_filter = ctx.matched.param("name").map(str::to_owned);
        let include_defaults = param_bool(&ctx.query.extra, "include_defaults", false)?;
        let flat_settings = param_bool(&ctx.query.extra, "flat_settings", false)?;
        let opts = crate::index_expr::options_of(ctx, crate::index_expr::open_and_closed())?;
        let engine = Arc::clone(&self.engine);
        let metas = blocking(move || {
            let targets = quorix_index::resolve_indices_with(
                &engine.metadata_store().current_state(),
                expr.as_deref(),
                &opts,
            )?;
            targets
                .into_iter()
                .map(|name| engine.get_index_metadata(&name))
                .collect::<QuorixResult<Vec<_>>>()
        })
        .await?;
        let defaults = include_defaults.then(|| {
            default_index_settings_dotted()
                .into_iter()
                .filter(|(k, _)| matches_any_pattern(k, name_filter.as_deref()))
                .collect::<BTreeMap<_, _>>()
        });
        let mut out = Vec::with_capacity(metas.len() * 192 + 16);
        out.push(b'{');
        let mut first = true;
        for meta in &metas {
            let filtered: BTreeMap<String, String> = index_settings_to_dotted(meta)
                .into_iter()
                .filter(|(k, _)| matches_any_pattern(k, name_filter.as_deref()))
                .collect();
            if name_filter.is_some()
                && filtered.is_empty()
                && defaults.as_ref().is_none_or(BTreeMap::is_empty)
            {
                continue;
            }
            if !first {
                out.push(b',');
            }
            first = false;
            write_key(&mut out, &meta.name);
            out.extend_from_slice(b"{\"settings\":");
            write_settings_map(&mut out, &filtered, flat_settings);
            if let Some(defs) = &defaults {
                out.extend_from_slice(b",\"defaults\":");
                write_settings_map(&mut out, defs, flat_settings);
            }
            out.push(b'}');
        }
        out.push(b'}');
        Ok(ok_json(StatusCode::OK, out))
    }

    async fn op_indices_put_settings(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let expr = ctx.matched.param("index").map(str::to_owned);
        let preserve_existing = param_bool(&ctx.query.extra, "preserve_existing", false)?;
        let update = parse_index_settings_update(&ctx.effective_body)?;
        let opts = crate::index_expr::options_of(
            ctx,
            quorix_index::IndicesOptions {
                allow_no_indices: false,
                ..crate::index_expr::open_and_closed()
            },
        )?;
        let engine = Arc::clone(&self.engine);
        blocking(move || {
            let targets = quorix_index::resolve_indices_with(
                &engine.metadata_store().current_state(),
                expr.as_deref(),
                &opts,
            )?;
            let prepared = |name: &str| -> QuorixResult<IndexSettingsUpdate> {
                let mut update = update.clone();
                if preserve_existing {
                    drop_existing_settings(&mut update, &*engine.get_index_metadata(name)?);
                }
                Ok(update)
            };
            for name in &targets {
                engine.check_settings_update(name, prepared(name)?)?;
            }
            for name in targets {
                let mut update = update.clone();
                if preserve_existing {
                    drop_existing_settings(&mut update, &*engine.get_index_metadata(&name)?);
                }
                engine.update_settings(&name, update)?;
            }
            Ok(())
        })
        .await?;
        let warn_derived_source =
            crate::index_settings::settings_body_has_derived_source_warning(&ctx.effective_body);
        let mut resp = ok_json(StatusCode::OK, br#"{"acknowledged":true}"#.to_vec());
        if warn_derived_source
            && let Ok(val) =
                hyper::header::HeaderValue::from_str(crate::index_settings::DERIVED_SOURCE_WARNING)
        {
            resp.headers_mut().append(hyper::header::WARNING, val);
        }
        Ok(resp)
    }

    async fn op_indices_refresh(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let expr = ctx.matched.param("index").map(str::to_owned);
        let opts =
            crate::index_expr::options_of(ctx, quorix_index::IndicesOptions::strict_expand_open())?;
        let engine = Arc::clone(&self.engine);
        let result = blocking(move || {
            let targets = quorix_index::resolve_indices_with(
                &engine.metadata_store().current_state(),
                expr.as_deref(),
                &opts,
            )?;
            crate::indices_ops::run_broadcast_shards(&engine, &targets, false, true, |shard| {
                engine.refresh_shard(shard)
            })
        })
        .await?;
        let mut out = Vec::with_capacity(64);
        result.write_json(&mut out);
        Ok(ok_json(result.status_code(), out))
    }

    async fn op_indices_flush(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let flag =
            |name: &str, default: bool| ctx.query.extra.get(name).map_or(default, |v| v != "false");
        if flag("force", false) && !flag("wait_if_ongoing", true) {
            return Err(QuorixError::ActionRequestValidation {
                reason: "Validation Failed: 1: wait_if_ongoing must be true for a force flush;"
                    .to_owned(),
            });
        }
        let expr = ctx.matched.param("index").map(str::to_owned);
        let opts =
            crate::index_expr::options_of(ctx, quorix_index::IndicesOptions::strict_expand_open())?;
        let engine = Arc::clone(&self.engine);
        let result = blocking(move || {
            let targets = quorix_index::resolve_indices_with(
                &engine.metadata_store().current_state(),
                expr.as_deref(),
                &opts,
            )?;
            crate::indices_ops::run_broadcast_shards(&engine, &targets, false, true, |shard| {
                engine.flush_shard(shard)
            })
        })
        .await?;
        let mut out = Vec::with_capacity(64);
        result.write_json(&mut out);
        Ok(ok_json(result.status_code(), out))
    }

    async fn op_indices_stats(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        use crate::stats_model::{Json, Obj, StatsData};
        let expr = ctx.matched.param("index").map(str::to_owned);
        let resolve_opts =
            crate::index_expr::options_of(ctx, quorix_index::IndicesOptions::strict_expand_open())?;
        let (_, opts) = indices_stats_options(ctx)?;
        let level = ctx
            .query
            .extra
            .get("level")
            .map_or("indices", String::as_str)
            .to_owned();
        if !matches!(level.as_str(), "cluster" | "indices" | "shards") {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "level parameter must be one of [cluster] or [indices] or [shards] but was [{level}]"
                ),
            });
        }
        let forbid_closed = param_bool(&ctx.query.extra, "forbid_closed_indices", true)?;
        let include_unloaded = param_bool(&ctx.query.extra, "include_unloaded_segments", false)?;
        let with_fields = opts
            .metrics
            .as_ref()
            .is_none_or(|m| m.contains("fielddata") || m.contains("completion"));
        let wildcards = ctx
            .query
            .extra
            .get("expand_wildcards")
            .map_or_else(|| "open".to_owned(), Clone::clone);
        let local_only = crate::cat_cluster::is_local_only(&self.engine, ctx);
        let engine = Arc::clone(&self.engine);
        let items = blocking(move || {
            let targets = quorix_index::resolve_indices_with(
                &engine.metadata_store().current_state(),
                expr.as_deref(),
                &resolve_opts,
            )?;
            // A closed index that the request names is an error, one that a pattern finds is not.
            if forbid_closed && !resolve_opts.ignore_unavailable {
                for name in expr.iter().flat_map(|expr| expr.split(',')) {
                    if let Ok(meta) = engine.get_index_metadata(name.trim()) {
                        crate::indices_ops::check_not_closed(&meta)?;
                    }
                }
            }
            let view = crate::cluster_view::ClusterView::of(&engine);
            let local_id = view.local.id.clone();
            let mut out = Vec::with_capacity(targets.len());
            for name in targets {
                if local_only && !view.holds_copy(&name) {
                    continue;
                }
                let meta = engine.get_index_metadata(&name)?;
                let closed = crate::indices_ops::is_index_closed(&meta);
                if closed
                    && (forbid_closed || !wildcards.contains("closed"))
                    && !wildcards.contains("all")
                {
                    continue;
                }
                let is_split = meta.is_split();
                let mut unit_rows = match engine.stats_data_units(&name, with_fields) {
                    Ok(rows) => rows,
                    // A node that holds no copy of the index has no numbers of its own.
                    // Nor has one whose shards are closed.
                    Err(_)
                        if engine.cluster().is_clustered()
                            || !engine.failed_shards_of(meta.uuid).is_empty() =>
                    {
                        Vec::new()
                    }
                    Err(err) => return Err(err),
                };
                let iv = view.index(&name);
                let local_units = (is_split && (local_only || view.data_node_count() >= 2))
                    .then(|| local_split_unit_roles(iv, &local_id))
                    .flatten();
                if let Some(roles) = &local_units {
                    unit_rows.retain(|(unit, _)| roles.contains_key(unit));
                }
                if closed && !include_unloaded {
                    for (_, data) in &mut unit_rows {
                        data.segments_count = 0;
                        data.translog_ops = 0;
                        data.translog_bytes = 0;
                    }
                }
                let mut primary_data = StatsData {
                    max_seq_no: -1,
                    local_checkpoint: -1,
                    global_checkpoint: -1,
                    ..StatsData::default()
                };
                let mut total_data = StatsData {
                    max_seq_no: -1,
                    local_checkpoint: -1,
                    global_checkpoint: -1,
                    ..StatsData::default()
                };
                for (unit, data) in &unit_rows {
                    let is_primary = if !local_only && view.data_node_count() < 2 {
                        true
                    } else if let Some(roles) = &local_units {
                        roles.get(unit).copied().unwrap_or(false)
                    } else {
                        iv.is_none_or(|i| i.allocation.primary.as_ref() == Some(&local_id))
                    };
                    if is_primary {
                        primary_data.add(data);
                    }
                    total_data.add(data);
                }
                primary_data.query_cache = engine.query_cache_stats();
                total_data.query_cache = primary_data.query_cache;
                out.push((
                    name,
                    meta.uuid.to_hyphenated_string(),
                    primary_data,
                    total_data,
                    unit_rows,
                ));
            }
            Ok(out)
        })
        .await?;
        let mut primaries: Vec<(String, String, StatsData)> = Vec::with_capacity(items.len());
        let mut totals: Vec<(String, String, StatsData)> = Vec::with_capacity(items.len());
        let mut unit_rows_by_index: Vec<Vec<(u32, StatsData)>> = Vec::with_capacity(items.len());
        for (name, uuid, primary_data, total_data, unit_rows) in items {
            primaries.push((name.clone(), uuid.clone(), primary_data));
            totals.push((name, uuid, total_data));
            unit_rows_by_index.push(unit_rows);
        }
        // Primaries show the primary copy, totals add every copy; the sizes of copies on other
        // nodes are asked from those nodes unless this node is answering only for its local units.
        if !local_only && self.engine.cluster().is_clustered() {
            let view = crate::cluster_view::ClusterView::of(&self.engine);
            let names: Vec<String> = totals.iter().map(|(name, _, _)| name.clone()).collect();
            let indices = view.select(Some(&names));
            let sizes = crate::cluster_report::gather_copy_sizes(
                &self.engine,
                &view,
                &indices,
                &ctx.headers,
            )
            .await;
            for (name, _, data) in &mut primaries {
                if let Some(index) = view.index(name) {
                    let size = sizes.primary(index);
                    (data.docs_count, data.docs_deleted, data.store_bytes) =
                        (size.docs, size.deleted, size.store);
                }
            }
            for (name, _, data) in &mut totals {
                let size = sizes.total(name);
                (data.docs_count, data.docs_deleted, data.store_bytes) =
                    (size.docs, size.deleted, size.store);
            }
        }
        let qc = self.engine.query_cache_stats();
        let sum = |rows: &[(String, String, StatsData)]| {
            let mut all = StatsData {
                max_seq_no: -1,
                local_checkpoint: -1,
                global_checkpoint: -1,
                query_cache: qc,
                ..StatsData::default()
            };
            for (_, _, d) in rows {
                all.add(d);
            }
            all
        };
        let remote_stats = self.engine.remote_store_stats();
        let names: Vec<String> = totals.iter().map(|(name, _, _)| name.clone()).collect();
        let mut out = Vec::with_capacity(totals.len() * 1024 + 256);
        out.push(b'{');
        write_shards_header(&mut out, &self.engine, &names);
        let h = opts.human;
        let all = Obj::new(h)
            .j(
                "primaries",
                crate::stats_model::render_object(&sum(&primaries), &opts),
            )
            .j(
                "total",
                crate::stats_model::render_object(&sum(&totals), &opts),
            )
            .done();
        out.extend_from_slice(b",\"_all\":");
        all.write(&mut out);
        if level != "cluster" {
            let mut indices = Vec::with_capacity(totals.len());
            for (i, (name, uuid, data)) in totals.iter().enumerate() {
                let mut entry = Obj::new(h)
                    .s("uuid", uuid)
                    .j(
                        "primaries",
                        crate::stats_model::render_object(&primaries[i].2, &opts),
                    )
                    .j("total", crate::stats_model::render_object(data, &opts));
                if level == "shards" {
                    entry = entry.j(
                        "shards",
                        self.shard_level_stats(
                            name,
                            &primaries[i].2,
                            &unit_rows_by_index[i],
                            &opts,
                        ),
                    );
                }
                indices.push((name.clone(), entry.done()));
            }
            out.extend_from_slice(b",\"indices\":");
            Json::Obj(indices).write(&mut out);
        }
        out.extend_from_slice(b",\"remote_store\":");
        write_remote_store_stats_json(&mut out, &remote_stats);
        out.push(b'}');
        Ok(ok_json(StatusCode::OK, out))
    }

    /// The shard section of `level=shards`: each local shard unit copy of the index.
    fn shard_level_stats(
        &self,
        name: &str,
        fallback_data: &crate::stats_model::StatsData,
        unit_rows: &[(u32, crate::stats_model::StatsData)],
        opts: &crate::stats_model::StatsOptions,
    ) -> crate::stats_model::Json {
        use crate::stats_model::{Json, Obj};
        let h = opts.human;
        let node_id = self.engine.local_node().id.to_string();
        let make_copy = |primary: bool, state: &str, data: &crate::stats_model::StatsData| {
            let max = data.max_seq_no.max(0);
            let local_cp = data.local_checkpoint.max(0);
            let global_cp = data.global_checkpoint.max(0);
            let mut copy = vec![(
                "routing".to_owned(),
                Obj::new(h)
                    .s("state", state)
                    .b("primary", primary)
                    .s("node", &node_id)
                    .j("relocating_node", Json::Null)
                    .done(),
            )];
            copy.extend(crate::stats_model::render_sections(data, opts));
            copy.push((
                "commit".to_owned(),
                Obj::new(h)
                    .s("id", &commit_id_of(name))
                    .u("generation", data.flush_total + 1)
                    .j(
                        "user_data",
                        Obj::new(h)
                            .s("local_checkpoint", &data.local_checkpoint.to_string())
                            .s("max_seq_no", &data.max_seq_no.to_string())
                            .done(),
                    )
                    .u("num_docs", data.docs_count)
                    .done(),
            ));
            copy.push((
                "seq_no".to_owned(),
                Obj::new(h)
                    .i("max_seq_no", max)
                    .i("local_checkpoint", local_cp)
                    .i("global_checkpoint", global_cp)
                    .done(),
            ));
            Json::Obj(copy)
        };
        let view = crate::cluster_view::ClusterView::of(&self.engine);
        if let Some(index) = view.index(name).filter(|i| i.is_split()) {
            let by_unit: std::collections::BTreeMap<u32, &crate::stats_model::StatsData> =
                unit_rows.iter().map(|(u, d)| (*u, d)).collect();
            let mut entries = Vec::new();
            for routing in index
                .routing
                .iter()
                .filter(|r| r.node_id.as_ref() == Some(&view.local.id))
            {
                let unit_id = routing.shard_id.as_u32();
                let data = by_unit.get(&unit_id).copied().unwrap_or(fallback_data);
                entries.push((
                    unit_id.to_string(),
                    Json::Arr(vec![make_copy(
                        routing.primary,
                        routing.state.as_str(),
                        data,
                    )]),
                ));
            }
            if !entries.is_empty() {
                return Json::Obj(entries);
            }
        }
        // A closed shard has no copy to list.
        if unit_rows.is_empty() && view.index(name).is_some_and(|i| !i.failed.is_empty()) {
            return Json::Obj(Vec::new());
        }
        let data = unit_rows.first().map_or(fallback_data, |(_, d)| d);
        let primary = view.index(name).is_none_or(|i| {
            view.data_node_count() < 2 || i.allocation.primary.as_ref() == Some(&view.local.id)
        });
        Json::Obj(vec![(
            "0".to_owned(),
            Json::Arr(vec![make_copy(primary, "STARTED", data)]),
        )])
    }

    async fn op_indices_analyze(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let index = ctx.matched.param("index").map(str::to_owned);
        let trimmed = ctx.effective_body.trim_ascii();
        check_analyze_body(trimmed)?;
        let req: AnalyzeRequest =
            serde_json::from_slice(trimmed).map_err(|err| QuorixError::Parsing {
                reason: format!("failed to parse _analyze request body: {err}"),
                line: None,
                col: None,
                caused_by: None,
            })?;
        let engine = Arc::clone(&self.engine);
        let sec = ctx.security_context.clone();
        let resp = blocking(move || {
            if let Some(name) = index.as_deref() {
                engine
                    .check_primaries_of(name, |name| format!("analyze [{name}]: routing [null]"))?;
            }
            let extra = match index.as_deref() {
                Some(name) => engine.get_index_metadata(name)?.settings.extra.clone(),
                None => std::collections::BTreeMap::new(),
            };
            crate::index_settings::validate_inline_analysis_limits(&req, &extra)?;
            let resp = engine.analyze_text(index.as_deref(), &req, &sec)?;
            crate::index_settings::check_analyze_token_count(&resp, &extra)?;
            Ok(resp)
        })
        .await
        .map_err(|err| match err {
            QuorixError::IllegalArgument { reason } if reason.contains("text is missing") => {
                QuorixError::ActionRequestValidation { reason }
            }
            other => other,
        })?;
        let bytes = serde_json::to_vec(&resp).map_err(|err| QuorixError::Internal {
            reason: format!("failed to serialize _analyze response: {err}"),
            caused_by: None,
        })?;
        Ok(ok_json(StatusCode::OK, bytes))
    }

    // ----- Cluster (4 groups) ----------------------------------------------------------------

    async fn op_cluster_health(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let expr = ctx.matched.param("index").map(str::to_owned);
        let level = ctx
            .query
            .extra
            .get("level")
            .map_or("cluster", String::as_str);
        // An unknown level answers like the cluster level.
        let level = if matches!(level, "indices" | "shards") {
            level
        } else {
            "cluster"
        };
        let wait = crate::cluster_health::HealthWait::parse(&ctx.query.extra, expr.is_some())?;
        let index_options =
            crate::index_expr::options_of(ctx, crate::index_expr::open_and_closed())?;
        let store = Arc::clone(self.engine.metadata_store());
        let mut versions = quorix_common::MetadataStore::subscribe(store.as_ref());
        let mut open_watch = self.engine.cluster().primary_open_watch();
        let engine = Arc::clone(&self.engine);
        // Names that do not exist yet are waited for; the answer is red until they do.
        #[allow(clippy::result_large_err)]
        let probe = || {
            let (names, missing) = match expr.as_deref() {
                None => (None, false),
                Some(expr) => match quorix_index::resolve_indices_with(
                    &engine.metadata_store().current_state(),
                    Some(expr),
                    &index_options,
                ) {
                    Ok(names) => (Some(names), false),
                    Err(_) => (Some(Vec::new()), true),
                },
            };
            let health = crate::cluster_view::ClusterView::of(&engine).health(names.as_deref());
            if missing {
                Err(health.for_missing_index())
            } else if wait.is_met(&health) {
                Ok(health)
            } else {
                Err(health)
            }
        };
        let (health, timed_out) = match wait.timeout {
            None => (probe().unwrap_or_else(|h| h), false),
            Some(timeout) => {
                match crate::cluster_health::wait_for_change(
                    &mut versions,
                    open_watch.as_mut(),
                    timeout,
                    probe,
                )
                .await
                {
                    Ok(health) => (health, false),
                    Err(health) => (health, true),
                }
            }
        };
        let mut out = Vec::with_capacity(512);
        health.write_json(&mut out, &self.info.cluster_name, level, timed_out);
        let status = if timed_out {
            StatusCode::REQUEST_TIMEOUT
        } else {
            StatusCode::OK
        };
        Ok(ok_json(status, out))
    }

    async fn op_cluster_get_settings(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let include_defaults = param_bool(&ctx.query.extra, "include_defaults", false)?;
        let flat_settings = param_bool(&ctx.query.extra, "flat_settings", false)?;
        let settings: ClusterSettings = self.engine.cluster_settings();
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(b"{\"persistent\":");
        write_settings_map(&mut out, &settings.persistent, flat_settings);
        out.extend_from_slice(b",\"transient\":");
        write_settings_map(&mut out, &settings.transient, flat_settings);
        if include_defaults {
            let defaults = crate::cluster_settings::defaults(
                &settings,
                &self.info.cluster_name,
                &self.engine.local_node().attributes,
                self.engine.node_auto_create_index().as_deref(),
                self.engine.node_disk_watermarks.get(),
            );
            if !defaults.is_empty() {
                out.extend_from_slice(b",\"defaults\":");
                write_settings_map(&mut out, &defaults, flat_settings);
            }
        }
        out.push(b'}');
        Ok(ok_json(StatusCode::OK, out))
    }

    async fn op_cluster_put_settings(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let flat_settings = param_bool(&ctx.query.extra, "flat_settings", false)?;
        let trimmed = ctx.effective_body.trim_ascii();
        let mut persistent = Vec::new();
        let mut transient = Vec::new();
        if !trimmed.is_empty() {
            let mut pool = DocArenaPool::new();
            let doc = parse_document_dedup(trimmed, &mut pool)?;
            for field in doc.root.iter() {
                match (field.key, &field.value) {
                    ("persistent", ArenaValue::Object(obj)) => {
                        flatten_arena_object("", obj, &mut persistent);
                    }
                    ("transient", ArenaValue::Object(obj)) => {
                        flatten_arena_object("", obj, &mut transient);
                    }
                    // OpenSearch reads no other key either.
                    _ => {}
                }
            }
        }
        if persistent.is_empty() && transient.is_empty() {
            return Err(QuorixError::ActionRequestValidation {
                reason: "Validation Failed: 1: no settings to update;".to_owned(),
            });
        }
        let updated = self
            .engine
            .update_cluster_settings_with_changes(&persistent, &transient)?;
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(b"{\"acknowledged\":true,\"persistent\":");
        write_settings_map(&mut out, &updated.persistent, flat_settings);
        out.extend_from_slice(b",\"transient\":");
        write_settings_map(&mut out, &updated.transient, flat_settings);
        out.push(b'}');
        Ok(ok_json(StatusCode::OK, out))
    }

    async fn op_cluster_stats(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let view = crate::cluster_view::ClusterView::of(&self.engine);
        let nodes = view.resolve_nodes(ctx.matched.param("node_id"));
        let health = view.health(None);
        let indices = view.select(None);
        let sizes =
            crate::cluster_report::gather_copy_sizes(&self.engine, &view, &indices, &ctx.headers)
                .await;
        let answers = crate::nodes_report::collect(
            &self.engine,
            ctx,
            &view,
            &nodes,
            "/_nodes/_local/stats/os,indices",
            true,
            |_| {
                let procs = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
                format!(
                    "{{\"os\":{{\"name\":\"{}\",\"available_processors\":{procs},\"allocated_processors\":{procs}}}}}",
                    std::env::consts::OS
                )
                .into_bytes()
            },
        )
        .await;
        let mut processors = 0_u64;
        let mut os_names: BTreeMap<String, u64> = BTreeMap::new();
        let mut remote_fielddata = 0_u64;
        let mut remote_completion = 0_u64;
        let mut remote_segments = 0_u64;
        for (id, body) in &answers.entries {
            if let Ok(entry) = serde_json::from_slice::<serde_json::Value>(body) {
                processors += entry["os"]["available_processors"].as_u64().unwrap_or(0);
                let name = entry["os"]["name"].as_str().unwrap_or("unknown").to_owned();
                *os_names.entry(name).or_insert(0) += 1;
                if id != &view.local.id {
                    remote_fielddata += entry
                        .pointer("/indices/fielddata/memory_size_in_bytes")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(0);
                    remote_completion += entry
                        .pointer("/indices/completion/size_in_bytes")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(0);
                    remote_segments += entry
                        .pointer("/indices/segments/count")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(0);
                }
            }
        }
        let (mut docs, mut deleted, mut store) = (0_u64, 0_u64, 0_u64);
        for index in &indices {
            let primary = sizes.primary(index);
            docs += primary.docs;
            deleted += primary.deleted;
            store += sizes.total(&index.name).store;
        }
        let metas: Vec<std::sync::Arc<IndexMetadata>> = indices
            .iter()
            .filter_map(|index| view.state.index_by_uuid(&index.uuid).cloned())
            .collect();
        let mut local_stats = crate::stats_model::StatsData {
            query_cache: self.engine.query_cache_stats(),
            ..crate::stats_model::StatsData::default()
        };
        for name in self.engine.list_index_names() {
            if let Ok(data) = self.engine.stats_data(&name, true) {
                local_stats.add(&data);
            }
        }
        local_stats.segments_count = local_stats.segments_count.saturating_add(remote_segments);
        if remote_fielddata > 0 {
            *local_stats.fielddata.entry(String::new()).or_insert(0) += remote_fielddata;
        }
        if remote_completion > 0 {
            *local_stats.completion.entry(String::new()).or_insert(0) += remote_completion;
        }
        let counts = &health.counts;
        let replication = if counts.active_primary == 0 {
            0.0
        } else {
            counts.active.saturating_sub(counts.active_primary) as f64
                / counts.active_primary as f64
        };
        let role_count = |role: &str| {
            nodes
                .iter()
                .filter(|n| answers.entries.iter().any(|(id, _)| id == &n.id))
                .filter(|n| n.roles.iter().any(|r| r == role))
                .count() as u64
        };
        let mut out = Vec::with_capacity(768);
        out.push(b'{');
        crate::node_fanout::write_nodes_header(&mut out, answers.total, &answers.failures);
        out.extend_from_slice(b",\"cluster_name\":");
        write_json_str(&mut out, &self.info.cluster_name);
        out.extend_from_slice(b",\"cluster_uuid\":");
        write_json_str(&mut out, &view.cluster_uuid(&self.info.cluster_uuid));
        out.extend_from_slice(b",\"timestamp\":");
        write_u64(&mut out, now_epoch_millis());
        out.extend_from_slice(b",\"status\":");
        write_json_str(&mut out, health.status.as_str());
        out.extend_from_slice(b",\"indices\":{\"count\":");
        write_u64(&mut out, indices.len() as u64);
        out.extend_from_slice(b",\"shards\":{\"total\":");
        write_u64(&mut out, counts.active);
        out.extend_from_slice(b",\"primaries\":");
        write_u64(&mut out, counts.active_primary);
        out.extend_from_slice(b",\"replication\":");
        crate::cluster_health::write_percent(&mut out, replication);
        crate::cluster_stats::write_shard_spread(&mut out, &indices);
        out.extend_from_slice(b"},\"docs\":{\"count\":");
        write_u64(&mut out, docs);
        out.extend_from_slice(b",\"deleted\":");
        write_u64(&mut out, deleted);
        out.extend_from_slice(b"},\"store\":{\"size_in_bytes\":");
        write_u64(&mut out, store);
        out.extend_from_slice(b",\"reserved_in_bytes\":0}");
        crate::cluster_stats::write_local_sections(&mut out, &local_stats);
        crate::cluster_stats::write_mappings_and_analysis(&mut out, &metas);
        out.extend_from_slice(b"},\"nodes\":{\"count\":{\"total\":");
        write_u64(&mut out, answers.entries.len() as u64);
        out.extend_from_slice(b",\"coordinating_only\":");
        write_u64(
            &mut out,
            nodes
                .iter()
                .filter(|n| n.roles.is_empty() && answers.entries.iter().any(|(id, _)| id == &n.id))
                .count() as u64,
        );
        out.extend_from_slice(b",\"data\":");
        write_u64(
            &mut out,
            nodes
                .iter()
                .filter(|n| n.is_data() && answers.entries.iter().any(|(id, _)| id == &n.id))
                .count() as u64,
        );
        out.extend_from_slice(b",\"ingest\":");
        write_u64(&mut out, role_count("ingest"));
        out.extend_from_slice(b",\"master\":");
        write_u64(&mut out, role_count("cluster_manager"));
        out.extend_from_slice(b",\"cluster_manager\":");
        write_u64(&mut out, role_count("cluster_manager"));
        for role in ["remote_cluster_client", "search", "warm"] {
            out.extend_from_slice(format!(",\"{role}\":").as_bytes());
            write_u64(&mut out, role_count(role));
        }
        out.extend_from_slice(b"},\"versions\":[");
        write_json_str(&mut out, OPENSEARCH_COMPAT_VERSION);
        out.extend_from_slice(b"],\"os\":{\"available_processors\":");
        write_u64(&mut out, processors);
        out.extend_from_slice(b",\"allocated_processors\":");
        write_u64(&mut out, processors);
        out.extend_from_slice(b",\"names\":[");
        for (i, (name, count)) in os_names.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            out.extend_from_slice(b"{\"name\":");
            write_json_str(&mut out, name);
            out.extend_from_slice(b",\"count\":");
            write_u64(&mut out, *count);
            out.push(b'}');
        }
        let answered = answers.entries.len() as u64;
        out.extend_from_slice(
            b"]},\"jvm\":null,\"network_types\":{\"transport_types\":{\"netty4\":",
        );
        write_u64(&mut out, answered);
        out.extend_from_slice(b"},\"http_types\":{\"netty4\":");
        write_u64(&mut out, answered);
        out.extend_from_slice(b"}},\"discovery_types\":{");
        write_json_str(&mut out, if answered > 1 { "zen" } else { "single-node" });
        out.push(b':');
        write_u64(&mut out, answered);
        out.extend_from_slice(b"},\"packaging_types\":[{\"type\":\"tar\",\"count\":");
        write_u64(&mut out, answered);
        out.extend_from_slice(b"}]}}");
        Ok(ok_json(StatusCode::OK, out))
    }

    // ----- Nodes (2 groups) ------------------------------------------------------------------

    async fn op_nodes_info(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        const KNOWN_METRICS: &[&str] = &[
            "settings",
            "os",
            "process",
            "jvm",
            "thread_pool",
            "transport",
            "http",
            "plugins",
            "ingest",
            "aggregations",
            "search_pipelines",
            "_all",
        ];

        let (node_filter, metric_filter) = match (
            ctx.matched.param("node_id"),
            ctx.matched.param("node_id_or_metric"),
            ctx.matched.param("metric"),
        ) {
            (Some(nid), _, metric) => (Some(nid), metric),
            (None, Some(either), None) => {
                let is_metric = either
                    .split(',')
                    .map(str::trim)
                    .all(|part| KNOWN_METRICS.contains(&part));
                if is_metric {
                    (None, Some(either))
                } else {
                    (Some(either), None)
                }
            }
            (None, None, metric) => (None, metric),
            (None, Some(_), Some(metric)) => (None, Some(metric)),
        };

        let metrics = parse_metric_filter(metric_filter);
        let flag = |key: &str| {
            ctx.query
                .extra
                .get(key)
                .is_some_and(|v| v.is_empty() || v == "true")
        };
        let (human, flat) = (ctx.query.human, flag("flat_settings"));
        let view = crate::cluster_view::ClusterView::of(&self.engine);
        let nodes = view.resolve_nodes(node_filter);
        let remote_path = match metric_filter {
            Some(metric) => format!("/_nodes/_local/{metric}"),
            None => "/_nodes/_local".to_owned(),
        };
        let answers = crate::nodes_report::collect(
            &self.engine,
            ctx,
            &view,
            &nodes,
            &remote_path,
            true,
            |node| self.node_info_json(node, metrics.as_ref(), human, flat),
        )
        .await;
        let mut out = Vec::with_capacity(512);
        crate::nodes_report::write_nodes_document(&mut out, &self.info.cluster_name, &answers);
        Ok(ok_json(StatusCode::OK, out))
    }

    fn node_info_json(
        &self,
        node: &quorix_common::ClusterNode,
        metrics: Option<&BTreeSet<String>>,
        human: bool,
        flat: bool,
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(512);
        out.push(b'{');
        write_key(&mut out, "name");
        write_json_str(&mut out, &node.name);
        crate::nodes_report::write_address_fields(&mut out, node);
        out.extend_from_slice(b",\"version\":");
        write_json_str(&mut out, OPENSEARCH_COMPAT_VERSION);
        out.extend_from_slice(b",\"build_type\":");
        write_json_str(&mut out, OPENSEARCH_BUILD_TYPE);
        crate::nodes_report::write_roles(&mut out, node);
        let buffer = crate::host_stats::total_memory() / 10;
        if human {
            out.extend_from_slice(b",\"total_indexing_buffer\":");
            write_json_str(&mut out, &crate::cat_list::format_bytes(buffer, None));
        }
        out.extend_from_slice(b",\"total_indexing_buffer_in_bytes\":");
        write_u64(&mut out, buffer);

        if want_metric(metrics, "settings") {
            if flat {
                out.extend_from_slice(b",\"settings\":{\"client.type\":\"node\",\"cluster.name\":");
                write_json_str(&mut out, &self.info.cluster_name);
                out.extend_from_slice(b",\"node.name\":");
                write_json_str(&mut out, &node.name);
                out.push(b'}');
            } else {
                out.extend_from_slice(
                    b",\"settings\":{\"client\":{\"type\":\"node\"},\"cluster\":{\"name\":",
                );
                write_json_str(&mut out, &self.info.cluster_name);
                out.extend_from_slice(b"},\"node\":{\"name\":");
                write_json_str(&mut out, &node.name);
                out.extend_from_slice(b"}}");
            }
        }
        if want_metric(metrics, "transport") {
            out.extend_from_slice(b",\"transport\":{\"bound_address\":[");
            write_json_str(&mut out, &node.data_addr);
            out.extend_from_slice(b"],\"publish_address\":");
            write_json_str(&mut out, &node.data_addr);
            out.extend_from_slice(b",\"profiles\":{}}");
        }
        if want_metric(metrics, "aggregations") {
            out.extend_from_slice(b",\"aggregations\":{");
            for (i, (name, types)) in crate::node_aggregations::AGGREGATIONS.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_key(&mut out, name);
                out.extend_from_slice(b"{\"types\":[");
                for (j, ty) in types.iter().enumerate() {
                    if j > 0 {
                        out.push(b',');
                    }
                    write_json_str(&mut out, ty);
                }
                out.extend_from_slice(b"]}");
            }
            out.push(b'}');
        }
        if want_metric(metrics, "os") {
            let procs = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
            out.extend_from_slice(b",\"os\":{\"name\":");
            write_json_str(&mut out, std::env::consts::OS);
            out.extend_from_slice(b",\"arch\":");
            write_json_str(&mut out, std::env::consts::ARCH);
            out.extend_from_slice(b",\"available_processors\":");
            write_u64(&mut out, procs as u64);
            out.extend_from_slice(b",\"allocated_processors\":");
            write_u64(&mut out, procs as u64);
            out.push(b'}');
        }
        if want_metric(metrics, "process") {
            out.extend_from_slice(b",\"process\":{\"id\":");
            write_u64(&mut out, u64::from(std::process::id()));
            out.push(b'}');
        }
        if want_metric(metrics, "thread_pool") {
            let pools = self.engine.pools().stats();
            out.extend_from_slice(b",\"thread_pool\":{");
            for (i, pool) in pools.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_key(&mut out, &pool.name);
                out.extend_from_slice(b"{\"type\":\"fixed\",\"size\":");
                write_u64(&mut out, pool.threads as u64);
                out.extend_from_slice(b",\"queue_size\":");
                write_u64(&mut out, pool.queue_capacity as u64);
                out.push(b'}');
            }
            out.push(b'}');
        }
        if want_metric(metrics, "http") {
            out.extend_from_slice(b",\"http\":{\"bound_address\":[");
            write_json_str(&mut out, &node.http_addr);
            out.extend_from_slice(b"],\"publish_address\":");
            write_json_str(&mut out, &node.http_addr);
            out.push(b'}');
        }
        if want_metric(metrics, "plugins") {
            let plugins = self.engine.plugin_registry().list_plugins();
            out.extend_from_slice(b",\"plugins\":[");
            for (i, plugin) in plugins.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                out.push(b'{');
                write_key(&mut out, "name");
                write_json_str(&mut out, &plugin.component);
                out.extend_from_slice(b",\"version\":");
                write_json_str(&mut out, &plugin.version);
                out.extend_from_slice(b",\"opensearch_version\":");
                write_json_str(&mut out, OPENSEARCH_COMPAT_VERSION);
                out.extend_from_slice(b",\"description\":");
                write_json_str(&mut out, &plugin.description);
                out.extend_from_slice(b",\"classname\":");
                write_json_str(&mut out, &plugin.classname);
                out.extend_from_slice(b",\"extended_plugins\":[");
                for (j, ext) in plugin.extended_plugins.iter().enumerate() {
                    if j > 0 {
                        out.push(b',');
                    }
                    write_json_str(&mut out, ext);
                }
                out.extend_from_slice(b"],\"has_native_controller\":");
                write_bool(&mut out, plugin.has_native_controller);
                out.push(b'}');
            }
            out.push(b']');
            crate::node_modules::write_modules(&mut out);
        }
        if want_metric(metrics, "search_pipelines") {
            out.extend_from_slice(b",\"search_pipelines\":");
            out.extend_from_slice(&crate::ingest::node_info::search_pipelines_json());
        }
        if want_metric(metrics, "ingest") {
            out.extend_from_slice(b",\"ingest\":");
            out.extend_from_slice(&crate::ingest::node_info::ingest_json());
        }
        out.push(b'}');
        out
    }

    async fn op_nodes_stats(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let node_filter = ctx.matched.param("node_id");
        let metric_raw = ctx.matched.param("metric");
        let given: Vec<&str> = metric_raw
            .map(|r| {
                r.split(',')
                    .map(str::trim)
                    .filter(|m| !m.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        if let Some(err) =
            crate::stats_model::unrecognized_metrics(ctx.uri.path(), &given, &NODE_METRICS)
        {
            return Err(err);
        }
        let index_metric_raw = ctx.matched.param("index_metric");
        let index_given: Vec<&str> = index_metric_raw
            .map(|r| {
                r.split(',')
                    .map(str::trim)
                    .filter(|m| !m.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        if let Some(err) = crate::stats_model::unrecognized_metrics(
            ctx.uri.path(),
            &index_given,
            &NODE_INDEX_METRICS,
        ) {
            return Err(match err {
                QuorixError::IllegalArgument { reason } => QuorixError::IllegalArgument {
                    reason: reason.replacen("unrecognized metric", "unrecognized index metric", 1),
                },
                other => other,
            });
        }
        if let Some(raw) = ctx.query.extra.get("timeout") {
            crate::hot_threads::check_time(raw)?;
        }
        let level = ctx
            .query
            .extra
            .get("level")
            .map_or("node", String::as_str)
            .to_owned();
        if !matches!(level.as_str(), "node" | "indices" | "shards") {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "level parameter must be one of [node] or [indices] or [shards] but was [{level}]"
                ),
            });
        }
        let metrics = parse_metric_filter(metric_raw);
        let index_metrics: Option<BTreeSet<String>> =
            if index_given.is_empty() || index_given.contains(&"_all") {
                None
            } else {
                Some(index_given.iter().map(|m| (*m).to_owned()).collect())
            };
        let list = |name: &str| -> Vec<String> {
            ctx.query
                .extra
                .get(name)
                .map(|v| {
                    v.split(',')
                        .map(|s| s.trim().to_owned())
                        .filter(|s| !s.is_empty())
                        .collect()
                })
                .unwrap_or_default()
        };
        let fields = list("fields");
        let mut fielddata_fields = list("fielddata_fields");
        fielddata_fields.extend(fields.iter().cloned());
        let mut completion_fields = list("completion_fields");
        completion_fields.extend(fields);
        let opts = crate::stats_model::StatsOptions {
            human: ctx.query.human,
            metrics: index_metrics,
            fielddata_fields,
            completion_fields,
            groups: list("groups"),
            include_file_sizes: param_bool(&ctx.query.extra, "include_segment_file_sizes", false)?,
        };
        let with_fields = opts
            .metrics
            .as_ref()
            .is_none_or(|m| m.contains("fielddata") || m.contains("completion"));
        let view = crate::cluster_view::ClusterView::of(&self.engine);
        let nodes = view.resolve_nodes(node_filter);
        let remote_path = match metric_raw {
            Some(metric) => format!("/_nodes/_local/stats/{metric}"),
            None => "/_nodes/_local/stats".to_owned(),
        };
        let engine = Arc::clone(&self.engine);
        let (stats, per_index): (NodeStats, Vec<(String, crate::stats_model::StatsData)>) =
            blocking(move || {
                let mut per = Vec::new();
                for name in engine.list_index_names() {
                    if let Ok(data) = engine.stats_data(&name, with_fields) {
                        per.push((name, data));
                    }
                }
                Ok((engine.node_stats(), per))
            })
            .await?;
        let mut total = crate::stats_model::StatsData {
            max_seq_no: -1,
            local_checkpoint: -1,
            global_checkpoint: -1,
            query_cache: self.engine.query_cache_stats(),
            ..crate::stats_model::StatsData::default()
        };
        for (_, d) in &per_index {
            total.add(d);
        }
        if self
            .engine
            .cluster_setting("search.request_stats_enabled")
            .as_deref()
            != Some("false")
        {
            total.request = Some(self.engine.request_stats().snapshot());
        }
        let indices = NodeIndexStats {
            total,
            per_index,
            opts,
            level,
        };
        // Credits that idle threads keep for their next request are not memory in use.
        let registry = self.engine.breaker_registry();
        registry.flush_all_cached_credits();
        let breakers = registry.all_stats();
        let local_volumes = self.engine.cluster().local_disk_volumes().or_else(|| {
            (!self.engine.cluster().is_clustered()).then(|| {
                let d = crate::host_stats::disk_usage();
                vec![quorix_common::VolumeDiskSpace {
                    device_id: 0,
                    total_bytes: d.total,
                    available_bytes: d.available,
                }]
            })
        });
        let answers = crate::nodes_report::collect(
            &self.engine,
            ctx,
            &view,
            &nodes,
            &remote_path,
            true,
            |node| {
                node_stats_json(
                    node,
                    &stats,
                    &indices,
                    &breakers,
                    metrics.as_ref(),
                    local_volumes.as_deref(),
                )
            },
        )
        .await;
        let mut out = Vec::with_capacity(768);
        crate::nodes_report::write_nodes_document(&mut out, &self.info.cluster_name, &answers);
        Ok(ok_json(StatusCode::OK, out))
    }
}

/// Everything the `indices` section of the node statistics needs.
struct NodeIndexStats {
    total: crate::stats_model::StatsData,
    per_index: Vec<(String, crate::stats_model::StatsData)>,
    opts: crate::stats_model::StatsOptions,
    level: String,
}

/// The metrics a `_nodes/stats` path may name.
const NODE_METRICS: [&str; 31] = [
    "_all",
    "indices",
    "os",
    "process",
    "jvm",
    "thread_pool",
    "fs",
    "transport",
    "http",
    "breaker",
    "script",
    "discovery",
    "ingest",
    "adaptive_selection",
    "script_cache",
    "indexing_pressure",
    "shard_indexing_pressure",
    "search_backpressure",
    "resource_usage_stats",
    "segment_replication_backpressure",
    "repositories",
    "admission_control",
    "caches",
    "remote_store",
    "pressure",
    "weighted_routing",
    "task_cancellation",
    "search_pipeline",
    "cluster_manager_throttling",
    "concurrency_limiters",
    "native_memory",
];

/// Index metrics a `_nodes/stats` request may filter the `indices` section by.
const NODE_INDEX_METRICS: [&str; 19] = [
    "_all",
    "store",
    "indexing",
    "get",
    "search",
    "merge",
    "flush",
    "refresh",
    "query_cache",
    "fielddata",
    "docs",
    "warmer",
    "completion",
    "segments",
    "translog",
    "suggest",
    "request_cache",
    "recovery",
    "shards",
];

fn node_stats_json(
    node: &quorix_common::ClusterNode,
    stats: &NodeStats,
    indices: &NodeIndexStats,
    breakers: &[quorix_common::BreakerStats],
    metrics: Option<&BTreeSet<String>>,
    local_volumes: Option<&[quorix_common::VolumeDiskSpace]>,
) -> Vec<u8> {
    use crate::stats_model::{Json, Obj};
    let h = indices.opts.human;
    let now = now_epoch_millis();
    let mut out = Vec::with_capacity(2048);
    out.extend_from_slice(b"{\"timestamp\":");
    write_u64(&mut out, now);
    out.extend_from_slice(b",\"name\":");
    write_json_str(&mut out, &node.name);
    crate::nodes_report::write_address_fields(&mut out, node);
    crate::nodes_report::write_roles(&mut out, node);
    let mut sections: Vec<(&str, Json)> = Vec::new();
    let want = |name: &str| want_metric(metrics, name);

    if want("indices") {
        let mut items = crate::stats_model::render_sections(&indices.total, &indices.opts);
        items.push((
            "status_counter".to_owned(),
            Obj::new(h)
                .j(
                    "doc_status",
                    Obj::new(h)
                        .u(
                            "success",
                            indices.total.index_total + indices.total.delete_total,
                        )
                        .u("user_error", indices.total.index_failed)
                        .u("system_failure", 0)
                        .done(),
                )
                .j(
                    "search_response_status",
                    Obj::new(h)
                        .u(
                            "success",
                            indices
                                .total
                                .query_total
                                .saturating_sub(indices.total.query_failed),
                        )
                        .u("user_error", indices.total.query_failed)
                        .u("system_failure", 0)
                        .done(),
                )
                .done(),
        ));
        if indices.level == "indices" || indices.level == "shards" {
            let per: Vec<(String, Json)> = indices
                .per_index
                .iter()
                .map(|(name, d)| {
                    (
                        name.clone(),
                        Json::Obj(crate::stats_model::render_sections(d, &indices.opts)),
                    )
                })
                .collect();
            items.push(("indices".to_owned(), Json::Obj(per)));
        }
        sections.push(("indices", Json::Obj(items)));
    }
    let cpu =
        (want("os") || want("process")).then(|| crate::node_measure::cpu_usage(stats.uptime_ms));
    if want("os") {
        let (m1, m5, m15) = crate::host_stats::load_average();
        let (total, free) = crate::node_measure::machine_memory();
        let used = total - free;
        let pct = |part: u64| (part * 100).checked_div(total).unwrap_or(0);
        sections.push((
            "os",
            Obj::new(h)
                .u("timestamp", now)
                .j(
                    "cpu",
                    Obj::new(h)
                        .u("percent", cpu.map_or(0, |c| c.os_percent))
                        .j(
                            "load_average",
                            Obj::new(h).f("1m", m1).f("5m", m5).f("15m", m15).done(),
                        )
                        .done(),
                )
                .j(
                    "mem",
                    Obj::new(h)
                        .u("total_in_bytes", total)
                        .u("free_in_bytes", free)
                        .u("used_in_bytes", used)
                        .u("free_percent", pct(free))
                        .u("used_percent", pct(used))
                        .done(),
                )
                .j(
                    "swap",
                    Obj::new(h)
                        .u("total_in_bytes", 0)
                        .u("free_in_bytes", 0)
                        .u("used_in_bytes", 0)
                        .done(),
                )
                .done(),
        ));
    }
    if want("process") {
        let (open, max) = crate::host_stats::file_descriptors();
        let cpu = cpu.unwrap_or_default();
        sections.push((
            "process",
            Obj::new(h)
                .u("timestamp", now)
                .u("open_file_descriptors", open)
                .u("max_file_descriptors", max)
                .j(
                    "cpu",
                    Obj::new(h)
                        .u("percent", cpu.process_percent)
                        .u("total_in_millis", cpu.process_total_ms)
                        .done(),
                )
                .j(
                    "mem",
                    Obj::new(h)
                        .u(
                            "total_virtual_in_bytes",
                            crate::node_measure::process_virtual(),
                        )
                        .done(),
                )
                .done(),
        ));
    }
    if want_metric(metrics, "ingest") {
        crate::ingest::node_info::write_ingest_stats(&mut out);
    }
    if want("jvm") {
        let threads = crate::node_measure::thread_count();
        let peak = crate::node_measure::peak_threads(threads);
        let rss = crate::host_stats::process_rss();
        // The process has no heap limit of its own, the memory of the machine is the limit.
        let memory = crate::host_stats::total_memory().max(rss);
        sections.push((
            "jvm",
            Obj::new(h)
                .u("timestamp", now)
                .u("uptime_in_millis", stats.uptime_ms)
                .j(
                    "mem",
                    Obj::new(h)
                        .u("heap_used_in_bytes", rss)
                        .u("heap_used_percent", rss.saturating_mul(100) / memory.max(1))
                        .u("heap_committed_in_bytes", rss)
                        .u("heap_max_in_bytes", memory)
                        .u("non_heap_used_in_bytes", 0)
                        .u("non_heap_committed_in_bytes", 0)
                        .done(),
                )
                .j(
                    "threads",
                    Obj::new(h).u("count", threads).u("peak_count", peak).done(),
                )
                .j(
                    "buffer_pools",
                    Obj::new(h)
                        .j(
                            "direct",
                            Obj::new(h)
                                .u("count", 0)
                                .u("used_in_bytes", 0)
                                .u("total_capacity_in_bytes", 0)
                                .done(),
                        )
                        .j(
                            "mapped",
                            Obj::new(h)
                                .u("count", 0)
                                .u("used_in_bytes", 0)
                                .u("total_capacity_in_bytes", 0)
                                .done(),
                        )
                        .done(),
                )
                .done(),
        ));
    }
    if want("thread_pool") {
        let mut pools = Obj::new(h);
        for pool in &stats.thread_pools {
            pools = pools.j(
                &pool.name,
                Obj::new(h)
                    .u("threads", pool.threads as u64)
                    .u("queue", pool.queue as u64)
                    .u("active", pool.active as u64)
                    .u("rejected", pool.rejected)
                    .u("largest", pool.threads as u64)
                    .u("completed", pool.completed)
                    .done(),
            );
        }
        sections.push(("thread_pool", pools.done()));
    }
    if want("fs") {
        let fs_obj = match local_volumes.filter(|v| !v.is_empty()) {
            Some(vols) => {
                let total_bytes = vols
                    .iter()
                    .fold(0u64, |acc, v| acc.saturating_add(v.total_bytes));
                let avail_bytes = vols
                    .iter()
                    .fold(0u64, |acc, v| acc.saturating_add(v.available_bytes));
                let entry = |o: Obj, total: u64, avail: u64| {
                    o.u("total_in_bytes", total)
                        .u("free_in_bytes", avail)
                        .u("available_in_bytes", avail)
                        .u("cache_reserved_in_bytes", 0)
                };
                let data_entries: Vec<Json> = vols
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        let path = if i == 0 {
                            "data".to_owned()
                        } else {
                            format!("data_{i}")
                        };
                        entry(
                            Obj::new(h)
                                .s("path", &path)
                                .s("mount", "/")
                                .s("type", "local"),
                            v.total_bytes,
                            v.available_bytes,
                        )
                        .done()
                    })
                    .collect();
                Obj::new(h)
                    .u("timestamp", now)
                    .j("total", entry(Obj::new(h), total_bytes, avail_bytes).done())
                    .j("data", Json::Arr(data_entries))
                    .j("io_stats", Obj::new(h).done())
                    .done()
            }
            None => Obj::new(h)
                .u("timestamp", now)
                .j("io_stats", Obj::new(h).done())
                .done(),
        };
        sections.push(("fs", fs_obj));
    }
    if want("transport") {
        sections.push((
            "transport",
            Obj::new(h)
                .u("server_open", 0)
                .u("total_outbound_connections", 0)
                .u("rx_count", 0)
                .u("rx_size_in_bytes", 0)
                .u("tx_count", 0)
                .u("tx_size_in_bytes", 0)
                .done(),
        ));
    }
    if want("http") {
        sections.push(("http", {
            let (open, opened) = crate::node_measure::http_connections();
            Obj::new(h)
                .u("current_open", open)
                .u("total_opened", opened)
                .done()
        }));
    }
    if want("breaker") {
        let mut section = Obj::new(h);
        for (kind, name, overhead) in [
            (quorix_common::BreakerKind::Request, "request", 1.0),
            (quorix_common::BreakerKind::Fielddata, "fielddata", 1.03),
            (
                quorix_common::BreakerKind::InFlightRequests,
                "in_flight_requests",
                2.0,
            ),
            (quorix_common::BreakerKind::Knn, "neural_search", 1.0),
            (quorix_common::BreakerKind::Parent, "parent", 1.0),
        ] {
            let Some(stats) = breakers.iter().find(|b| b.kind == kind) else {
                continue;
            };
            section = section.j(
                name,
                Obj::new(true)
                    .size("limit_size", "limit_size_in_bytes", stats.limit_bytes)
                    .size(
                        "estimated_size",
                        "estimated_size_in_bytes",
                        stats.estimated_bytes,
                    )
                    .f("overhead", overhead)
                    .u("tripped", stats.tripped_count)
                    .done(),
            );
        }
        sections.push(("breakers", section.done()));
    }
    if want("discovery") {
        sections.push((
            "discovery",
            Obj::new(h)
                .j(
                    "cluster_state_queue",
                    Obj::new(h)
                        .u("total", 0)
                        .u("pending", 0)
                        .u("committed", 0)
                        .done(),
                )
                .j(
                    "published_cluster_states",
                    Obj::new(h)
                        .u("full_states", 0)
                        .u("incompatible_diffs", 0)
                        .u("compatible_diffs", 0)
                        .done(),
                )
                .done(),
        ));
    }
    if want("indexing_pressure") {
        let coordinating = indices.total.index_total + indices.total.delete_total;
        sections.push((
            "indexing_pressure",
            Obj::new(h)
                .j(
                    "memory",
                    Obj::new(h)
                        .j(
                            "current",
                            Obj::new(h)
                                .u("combined_coordinating_and_primary_in_bytes", 0)
                                .u("coordinating_in_bytes", 0)
                                .u("primary_in_bytes", 0)
                                .u("replica_in_bytes", 0)
                                .u("all_in_bytes", 0)
                                .done(),
                        )
                        .j(
                            "total",
                            Obj::new(h)
                                .u("combined_coordinating_and_primary_in_bytes", coordinating)
                                .u("coordinating_in_bytes", coordinating)
                                .u("primary_in_bytes", coordinating)
                                .u("replica_in_bytes", 0)
                                .u("all_in_bytes", coordinating)
                                .u("coordinating_rejections", 0)
                                .u("primary_rejections", 0)
                                .u("replica_rejections", 0)
                                .done(),
                        )
                        .u("limit_in_bytes", crate::host_stats::total_memory() / 10)
                        .done(),
                )
                .done(),
        ));
    }
    for (name, json) in sections {
        out.push(b',');
        write_key(&mut out, name);
        json.write(&mut out);
    }
    out.push(b'}');
    out
}

impl<F: HttpHandler> HttpHandler for AdminHttpHandler<F> {
    fn handle(&self, ctx: HttpRequestContext) -> BoxFuture<'_, Resp> {
        Box::pin(async move {
            if let Some(res) =
                crate::cat_list_handler::dispatch_cat_or_list(&self.engine, &self.info, &ctx).await
            {
                return match res {
                    Ok(resp) => resp,
                    Err(err) => error_response(&err),
                };
            }
            let route = ctx.matched.route;
            let result: Option<QuorixResult<Resp>> = match route.operation_group {
                // Indices (12)
                "indices.create" => Some(self.op_indices_create(&ctx).await),
                "indices.delete" => Some(self.op_indices_delete(&ctx).await),
                "indices.exists" => Some(self.op_indices_exists(&ctx).await),
                "indices.get" => Some(self.op_indices_get(&ctx).await),
                "indices.get_mapping" => Some(self.op_indices_get_mapping(&ctx).await),
                "indices.put_mapping" => Some(self.op_indices_put_mapping(&ctx).await),
                "indices.get_settings" => Some(self.op_indices_get_settings(&ctx).await),
                "indices.put_settings" => Some(self.op_indices_put_settings(&ctx).await),
                "indices.refresh" => Some(self.op_indices_refresh(&ctx).await),
                "indices.flush" => Some(self.op_indices_flush(&ctx).await),
                "indices.stats" => Some(self.op_indices_stats(&ctx).await),
                "indices.analyze" => Some(self.op_indices_analyze(&ctx).await),
                // Cluster (4)
                "cluster.health" => Some(self.op_cluster_health(&ctx).await),
                "cluster.get_settings" => Some(self.op_cluster_get_settings(&ctx).await),
                "cluster.put_settings" => Some(self.op_cluster_put_settings(&ctx).await),
                "cluster.stats" => Some(self.op_cluster_stats(&ctx).await),
                // Nodes (4)
                "nodes.usage" => Some(
                    crate::nodes_report::usage(&self.engine, &self.info.cluster_name, &ctx).await,
                ),
                "nodes.hot_threads" => {
                    Some(crate::nodes_report::hot_threads(&self.engine, &ctx).await)
                }
                "nodes.info" => Some(self.op_nodes_info(&ctx).await),
                "nodes.stats" => Some(self.op_nodes_stats(&ctx).await),
                _ => None,
            };
            match result {
                Some(Ok(resp)) => resp,
                Some(Err(err)) => error_response(&err),
                None => {
                    if let Some(res) =
                        crate::templates_handler::dispatch_template_or_alias(&self.engine, &ctx)
                            .await
                    {
                        return match res {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    if let Some(res) = crate::data_stream_handler::dispatch_data_stream_or_rollover(
                        &self.engine,
                        &ctx,
                    )
                    .await
                    {
                        return match res {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    if let Some(res) =
                        crate::indices_ops_handler::dispatch_indices_extended(&self.engine, &ctx)
                            .await
                    {
                        return match res {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    if let Some(res) =
                        crate::ingest_handler::dispatch_ingest(&self.engine, &ctx).await
                    {
                        return match res {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    if let Some(res) =
                        crate::search_pipeline_handler::dispatch_search_pipeline(&self.engine, &ctx)
                            .await
                    {
                        return match res {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    if let Some(res) =
                        crate::scripts_handler::dispatch_scripts(&self.engine, &ctx).await
                    {
                        return match res {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    if let Some(res) =
                        crate::knn_handler::dispatch_knn(&self.engine, &self.info, &ctx).await
                    {
                        return match res {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    if let Some(res) =
                        crate::neural_handler::dispatch_neural(&self.engine, &self.info, &ctx).await
                    {
                        return match res {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    if let Some(res) =
                        crate::ml_handler::dispatch_ml_async(&self.engine, &self.info, &ctx).await
                    {
                        return match res {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    if ctx.matched.route.operation_group == "cluster.remote_info" {
                        return match crate::remote_clusters::op_remote_info_live(&self.engine).await
                        {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    if let Some(res) = crate::cluster_extra_handler::dispatch_cluster_extra(
                        &self.engine,
                        &self.info,
                        &ctx,
                    ) {
                        return match res {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    if let Some(res) = crate::cluster_alloc_handler::dispatch_cluster_alloc(
                        &self.engine,
                        &self.info,
                        &ctx,
                    )
                    .await
                    {
                        return match res {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    if let Some(res) =
                        crate::remote_store_handler::dispatch_remote_store(&self.engine, &ctx).await
                    {
                        return match res {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    if let Some(res) =
                        crate::ingestion_handler::dispatch_ingestion(&self.engine, &ctx).await
                    {
                        return match res {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    if let Some(res) = crate::security_api_handler::dispatch_security_api_for_engine(
                        &self.engine,
                        &ctx,
                    ) {
                        return match res {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    if let Some(res) =
                        crate::sql_ppl_handler::dispatch_sql_ppl(&self.engine, &ctx).await
                    {
                        return match res {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    if let Some(res) =
                        crate::snapshot_handler::dispatch_snapshot(&self.engine, &ctx).await
                    {
                        return match res {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    if let Some(res) = crate::core_extra_handler::dispatch_core_extra(
                        &self.engine,
                        &self.info.cluster_name,
                        &ctx,
                    )
                    .await
                    {
                        return match res {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    if let Some(res) = dispatch_insights_route(&self.engine, &ctx) {
                        return match res {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    if let Some(res) = dispatch_plugin_route(&self.engine, &ctx).await {
                        return match res {
                            Ok(resp) => resp,
                            Err(err) => error_response(&err),
                        };
                    }
                    self.fallback.handle(ctx).await
                }
            }
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Unified UnifiedHttpHandler
// ---------------------------------------------------------------------------------------------

/// Unified HTTP handler covering all 36 operation groups (`85` routes +
/// `bulk_stream`) by composing [`CoreHttpHandler`] over [`AdminHttpHandler`].
///
/// Any unimplemented extended route returns a structured `501 not_implemented_exception`
/// OpenSearch error envelope.
pub struct UnifiedHttpHandler {
    inner: CoreHttpHandler<AdminHttpHandler<NotImplementedHandler>>,
}

impl std::fmt::Debug for UnifiedHttpHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnifiedHttpHandler")
            .field("engine", self.inner.engine())
            .finish_non_exhaustive()
    }
}

impl UnifiedHttpHandler {
    /// Creates a unified HTTP handler backed by `engine` and `info`.
    #[must_use]
    pub fn new(engine: Arc<SingleNodeEngine>, info: NodeHandshakeInfo) -> Self {
        let admin = AdminHttpHandler::new(Arc::clone(&engine), info.clone());
        let inner = CoreHttpHandler::with_fallback(engine, info, admin);
        Self { inner }
    }

    /// Lets the jobs of the node send requests to this handler.
    pub fn bind_jobs(self: &Arc<Self>) {
        #[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
        if let Some(hooks) = crate::alerting_jobs::job_hooks(self.engine()) {
            hooks.bind_handler(Arc::downgrade(self));
        }
        #[cfg(not(any(feature = "all-plugins", feature = "plugin-ism")))]
        let _ = self;
    }

    /// Returns the backing [`SingleNodeEngine`].
    #[must_use]
    pub const fn engine(&self) -> &Arc<SingleNodeEngine> {
        self.inner.engine()
    }

    /// Returns the shared security configuration store backing `/_plugins/_security/*` and
    /// `/_opendistro/_security/*`.
    #[must_use]
    pub fn security_config_store(&self) -> &Arc<quorix_security::SecurityConfigStore> {
        self.inner.engine().security_config_store()
    }
}

impl HttpHandler for UnifiedHttpHandler {
    fn bind_http_security(&self, state: Arc<crate::security_gate::HttpSecurityState>) {
        crate::security_gate::set_http_security_state(self.engine(), state);
    }

    fn handle(&self, mut ctx: HttpRequestContext) -> BoxFuture<'_, Resp> {
        Box::pin(async move {
            if let Err(denied) = crate::access::authorize(self.engine(), &mut ctx) {
                return crate::server::error_response(&denied);
            }
            self.inner.handle(ctx).await
        })
    }
}

// Silence unused import warning for write_bool / write_i64 if not hit directly.
const _: fn(&mut Vec<u8>, bool) = write_bool;
const _: fn(&mut Vec<u8>, i64) = write_i64;

static PLUGINS_DISPATCH_ROUTE: crate::router::RouteDef = crate::router::RouteDef {
    id: 9500,
    method: crate::router::HttpMethod::Get,
    path_template: "/_plugins/*",
    namespace: "plugins",
    operation_id: "plugins.dispatch.0",
    operation_group: "plugins.dispatch",
    tier: 5,
    param_names: &[],
};

const RESERVED_PLUGIN_PREFIXES: &[&str] = &[
    "/_plugins/_security",
    "/_plugins/_sql",
    "/_plugins/_ppl",
    "/_plugins/_knn",
    "/_plugins/_neural",
    "/_plugins/_ml",
    "/_plugins/_query",
];

const PLUGIN_EXTRA_PREFIXES: &[&str] = &[
    "/_plugins/",
    "/_opendistro/_alerting/",
    "/_opendistro/_anomaly_detection/",
];

const PLUGIN_DISPATCH_PREFIXES: &[&str] = &[
    "/_plugins/",
    "/_ltr/",
    "/_opendistro/_ism/",
    "/_opendistro/_refresh_search_analyzers/",
    "/_opendistro/_rollup/",
    "/_opendistro/_alerting/",
    "/_opendistro/_anomaly_detection/",
];

/// Matches custom or dynamically registered `/_plugins/*` and legacy `/_opendistro/_alerting/*`
/// / `/_opendistro/_anomaly_detection/*` paths not present in the generated OpenAPI table while
/// preserving all built-in plugin namespaces.
#[must_use]
pub fn match_plugin_extra_route(path: &str) -> Option<crate::server::MatchedRoute> {
    if !PLUGIN_EXTRA_PREFIXES
        .iter()
        .any(|prefix| path.starts_with(prefix))
    {
        return None;
    }
    if RESERVED_PLUGIN_PREFIXES
        .iter()
        .any(|prefix| path == *prefix || path.starts_with(&format!("{prefix}/")))
    {
        return None;
    }
    Some(crate::server::MatchedRoute {
        route: &PLUGINS_DISPATCH_ROUTE,
        params: Vec::new(),
        allowed_methods: crate::router::MethodMask::from_bits(
            crate::router::MethodMask::GET.bits()
                | crate::router::MethodMask::POST.bits()
                | crate::router::MethodMask::PUT.bits()
                | crate::router::MethodMask::DELETE.bits()
                | crate::router::MethodMask::PATCH.bits()
                | crate::router::MethodMask::HEAD.bits()
                | crate::router::MethodMask::OPTIONS.bits(),
        ),
        is_implicit_head: false,
        is_cors_preflight: false,
    })
}

fn dispatch_insights_route(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    if ctx.matched.route.operation_group != "insights.top_queries"
        && !(ctx.method == hyper::Method::GET && ctx.uri.path() == "/_insights/top_queries")
    {
        return None;
    }
    #[cfg(any(feature = "all-plugins", feature = "plugin-relevance"))]
    {
        let metric_raw = ctx
            .query
            .extra
            .get("type")
            .map_or("latency", String::as_str);
        let metric = match quorix_plugins::TopQueryMetricType::parse(metric_raw) {
            Ok(m) => m,
            Err(reason) => {
                return Some(Err(QuorixError::ActionRequestValidation { reason }));
            }
        };
        let from_ms = match ctx.query.extra.get("from").map(String::as_str) {
            None | Some("") => None,
            Some(raw) => match raw.parse::<u64>() {
                Ok(v) => Some(v),
                Err(_) => {
                    return Some(Err(QuorixError::ActionRequestValidation {
                        reason: format!("invalid [from] timestamp parameter [{raw}]"),
                    }));
                }
            },
        };
        let to_ms = match ctx.query.extra.get("to").map(String::as_str) {
            None | Some("") => None,
            Some(raw) => match raw.parse::<u64>() {
                Ok(v) => Some(v),
                Err(_) => {
                    return Some(Err(QuorixError::ActionRequestValidation {
                        reason: format!("invalid [to] timestamp parameter [{raw}]"),
                    }));
                }
            },
        };
        let verbose = ctx
            .query
            .extra
            .get("verbose")
            .is_some_and(|v| v.eq_ignore_ascii_case("true") || v == "1");
        let payload = engine
            .top_queries_tracker()
            .top_queries_json(metric, from_ms, to_ms, verbose)
            .to_json_bytes();
        let mut resp = Response::new(FullBytesBody::new(Bytes::from(payload)));
        *resp.status_mut() = StatusCode::OK;
        resp.headers_mut().insert(
            CONTENT_TYPE,
            HeaderValue::from_static("application/json; charset=UTF-8"),
        );
        Some(Ok(resp))
    }
    #[cfg(not(any(feature = "all-plugins", feature = "plugin-relevance")))]
    {
        let _ = engine;
        let body = r#"{"error":{"root_cause":[{"type":"not_implemented_exception","reason":"plugin-relevance feature is disabled"}],"type":"not_implemented_exception","reason":"plugin-relevance feature is disabled"},"status":501}"#;
        let mut resp = Response::new(FullBytesBody::new(Bytes::from_static(body.as_bytes())));
        *resp.status_mut() = StatusCode::NOT_IMPLEMENTED;
        resp.headers_mut().insert(
            CONTENT_TYPE,
            HeaderValue::from_static("application/json; charset=UTF-8"),
        );
        Some(Ok(resp))
    }
}

async fn dispatch_plugin_route(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    let path = ctx.uri.path();
    let is_plugin_path = path == "/_ltr"
        || PLUGIN_DISPATCH_PREFIXES
            .iter()
            .any(|prefix| path.starts_with(prefix));
    if !is_plugin_path && ctx.matched.route.operation_group != "plugins.dispatch" {
        return None;
    }
    if RESERVED_PLUGIN_PREFIXES
        .iter()
        .any(|prefix| path == *prefix || path.starts_with(&format!("{prefix}/")))
    {
        return None;
    }

    let mut headers = BTreeMap::new();
    for (name, value) in &ctx.headers {
        if let Ok(v) = value.to_str() {
            headers.insert(name.as_str().to_ascii_lowercase(), v.to_owned());
        }
    }
    let query: BTreeMap<String, String> = ctx
        .query
        .extra
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let req = quorix_plugins::PluginRequest {
        method: ctx.method.as_str().to_ascii_uppercase(),
        path: path.to_owned(),
        query,
        headers,
        body: ctx.effective_body.to_vec(),
        path_params: BTreeMap::new(),
    };
    let sec = ctx.security_context.clone();
    if !matches!(req.method.as_str(), "GET" | "HEAD" | "OPTIONS") {
        let _ = engine.apply_cluster_state();
    }
    let result = engine.plugin_registry().dispatch(req, &sec).await?;
    Some(result.map(|plugin_resp| {
        let status = StatusCode::from_u16(plugin_resp.status).unwrap_or(StatusCode::OK);
        let mut resp = Response::new(FullBytesBody::new(Bytes::from(plugin_resp.body)));
        *resp.status_mut() = status;
        if let Ok(ct) = HeaderValue::from_str(&plugin_resp.content_type) {
            resp.headers_mut().insert(CONTENT_TYPE, ct);
        }
        for (k, v) in plugin_resp.headers {
            if let (Ok(name), Ok(val)) = (
                hyper::header::HeaderName::from_bytes(k.as_bytes()),
                HeaderValue::from_str(&v),
            ) {
                resp.headers_mut().insert(name, val);
            }
        }
        resp
    }))
}

/// Refuses what OpenSearch refuses while it reads an `_analyze` body.
fn check_analyze_body(body: &[u8]) -> QuorixResult<()> {
    let typed = |error_type: &str, reason: String| {
        Err(QuorixError::Typed {
            status: 400,
            error_type: error_type.to_owned(),
            reason,
            caused_by: None,
        })
    };
    if body.is_empty() {
        return typed(
            "parse_exception",
            "request body or source parameter is required".to_owned(),
        );
    }
    let Ok(serde_json::Value::Object(map)) = serde_json::from_slice(body) else {
        return Ok(());
    };
    for (key, value) in &map {
        const KEYS: [&str; 9] = [
            "analyzer",
            "tokenizer",
            "filter",
            "char_filter",
            "text",
            "explain",
            "attributes",
            "field",
            "normalizer",
        ];
        if !KEYS.contains(&key.as_str()) {
            return typed(
                "x_content_parse_exception",
                format!("[analyze_request] unknown field [{key}]"),
            );
        }
        let token = match value {
            serde_json::Value::Null => "VALUE_NULL",
            serde_json::Value::Bool(_) => "VALUE_BOOLEAN",
            serde_json::Value::Number(_) if key == "text" => "VALUE_NUMBER",
            serde_json::Value::Object(_) => "START_OBJECT",
            _ => continue,
        };
        if key == "text" || (key == "analyzer" && token == "START_OBJECT") {
            return typed(
                "x_content_parse_exception",
                format!("[analyze_request] {key} doesn't support values of type: {token}"),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::router::{CORE_ROUTE_COUNT, OPENAPI_ROUTES};

    #[test]
    fn core_implemented_groups_cover_all_85_core_routes() {
        assert_eq!(CORE_IMPLEMENTED_GROUPS.len(), 36);
        let covered: BTreeSet<&str> = CORE_IMPLEMENTED_GROUPS.iter().copied().collect();
        assert_eq!(
            covered.len(),
            36,
            "duplicate entries in CORE_IMPLEMENTED_GROUPS"
        );

        let mut core_count = 0usize;
        let mut missing = Vec::new();
        for route in OPENAPI_ROUTES {
            if route.tier == 1 {
                core_count += 1;
                if !covered.contains(route.operation_group) {
                    missing.push((route.namespace, route.operation_group, route.path_template));
                }
            }
        }
        assert_eq!(core_count, CORE_ROUTE_COUNT);
        assert!(missing.is_empty(), "missing route handlers: {missing:?}");
    }

    #[test]
    fn settings_nesting_and_flattening_roundtrip() {
        let mut map = BTreeMap::new();
        map.insert("index.number_of_shards".to_owned(), "\"1\"".to_owned());
        map.insert("index.number_of_replicas".to_owned(), "\"0\"".to_owned());
        map.insert(
            "index.version.created".to_owned(),
            "\"137317927\"".to_owned(),
        );

        let mut nested = Vec::new();
        write_settings_map(&mut nested, &map, false);
        assert_eq!(
            std::str::from_utf8(&nested).expect("utf8"),
            r#"{"index":{"number_of_replicas":"0","number_of_shards":"1","version":{"created":"137317927"}}}"#
        );

        let mut flat = Vec::new();
        write_settings_map(&mut flat, &map, true);
        assert_eq!(
            std::str::from_utf8(&flat).expect("utf8"),
            r#"{"index.number_of_replicas":"0","index.number_of_shards":"1","index.version.created":"137317927"}"#
        );
    }

    #[test]
    fn parse_refresh_interval_variants() {
        assert_eq!(parse_refresh_interval_ms("1s").expect("1s"), 1000);
        assert_eq!(parse_refresh_interval_ms("500ms").expect("500ms"), 500);
        assert_eq!(parse_refresh_interval_ms("2m").expect("2m"), 120_000);
        assert_eq!(parse_refresh_interval_ms("-1").expect("-1"), u64::MAX);
        assert!(parse_refresh_interval_ms("bogus").is_err());
    }

    #[test]
    fn parse_index_settings_update_supports_nested_and_flat() {
        let update = parse_index_settings_update(
            br#"{"index":{"number_of_replicas":2,"refresh_interval":"5s"}}"#,
        )
        .expect("nested");
        assert_eq!(update.number_of_replicas, Some(2));
        assert_eq!(update.refresh_interval_ms, Some(5000));

        let flat = parse_index_settings_update(
            br#"{"index.number_of_replicas":"3","index.mapping.total_fields.limit":2000}"#,
        )
        .expect("flat");
        assert_eq!(flat.number_of_replicas, Some(3));
        assert_eq!(flat.total_fields_limit, Some(2000));
    }

    #[test]
    fn settings_readback_preserves_codec_leaf_null_refresh_and_knn_defaults() {
        let mut map = BTreeMap::new();
        map.insert("index.codec".to_owned(), "\"zstd_no_dict\"".to_owned());
        map.insert(
            "index.codec.compression_level".to_owned(),
            "\"3\"".to_owned(),
        );
        let mut nested = Vec::new();
        write_settings_map(&mut nested, &map, false);
        assert_eq!(
            std::str::from_utf8(&nested).expect("utf8"),
            r#"{"index":{"codec":"zstd_no_dict","codec.compression_level":"3"}}"#
        );

        let mut settings = IndexSettings::new(1, 0);
        settings.extra.insert(
            "__quorix_refresh_interval_null".to_owned(),
            "true".to_owned(),
        );
        settings.extra.insert(
            "__quorix_analysis".to_owned(),
            r#"{"analyzer":{"a":{}},"foo":{}}"#.to_owned(),
        );
        settings
            .extra
            .insert("index.knn".to_owned(), "true".to_owned());
        let meta = IndexMetadata {
            uuid: quorix_common::IndexUuid::from_bytes([2; 16]),
            name: "idx".to_owned(),
            settings,
            mapping: quorix_common::IndexMapping::new(),
            shards: Arc::from([]),
            allocation: Default::default(),
            shard_allocations: Vec::new(),
        };
        let dotted = index_settings_to_dotted(&meta);
        assert_eq!(
            dotted.get("index.refresh_interval").map(String::as_str),
            Some("null")
        );
        assert!(!dotted.keys().any(|k| k.starts_with("index.analysis")));
        assert_eq!(
            dotted
                .get("index.knn.derived_source.enabled")
                .map(String::as_str),
            Some("\"true\"")
        );
        assert_eq!(
            dotted
                .get("index.merge.policy.floor_segment")
                .map(String::as_str),
            Some("\"2mb\"")
        );
        assert_eq!(
            dotted
                .get("index.merge.policy.max_merge_at_once")
                .map(String::as_str),
            Some("\"10\"")
        );
    }

    #[test]
    fn static_update_validates_values_before_dynamic_check() {
        assert!(
            parse_index_settings_update(br#"{"number_of_shards":0}"#)
                .unwrap_err()
                .to_string()
                .contains("must be >= 1")
        );
        assert!(
            parse_index_settings_update(br#"{"codec.compression_level":99}"#)
                .unwrap_err()
                .to_string()
                .contains("must be <= 6")
        );
        let update =
            parse_index_settings_update(br#"{"number_of_shards":2,"codec.compression_level":2}"#)
                .expect("valid static values parse so engine checks dynamic flag");
        assert!(update.extra.contains_key("number_of_shards"));
        assert!(update.extra.contains_key("codec.compression_level"));
    }

    #[test]
    fn local_split_unit_roles_maps_units_to_primary_in_one_pass() {
        use quorix_common::{
            IndexAllocation, IndexUuid, NodeId, PrimaryTerm, ShardId, ShardRouting, ShardState,
        };
        let n1 = NodeId::new("n1").expect("n1");
        let n2 = NodeId::new("n2").expect("n2");
        let uuid = IndexUuid::from_bytes([0x42; 16]);
        let iv = crate::cluster_view::IndexView {
            name: "s".to_owned(),
            uuid,
            number_of_shards: 3,
            number_of_replicas: 1,
            routing: vec![
                ShardRouting {
                    index_uuid: uuid,
                    shard_id: ShardId::new(0),
                    node_id: Some(n1.clone()),
                    primary: true,
                    state: ShardState::Started,
                    primary_term: PrimaryTerm::new(1),
                },
                ShardRouting {
                    index_uuid: uuid,
                    shard_id: ShardId::new(1),
                    node_id: Some(n2.clone()),
                    primary: true,
                    state: ShardState::Started,
                    primary_term: PrimaryTerm::new(1),
                },
                ShardRouting {
                    index_uuid: uuid,
                    shard_id: ShardId::new(1),
                    node_id: Some(n1.clone()),
                    primary: false,
                    state: ShardState::Started,
                    primary_term: PrimaryTerm::new(1),
                },
                ShardRouting {
                    index_uuid: uuid,
                    shard_id: ShardId::new(2),
                    node_id: Some(n2),
                    primary: true,
                    state: ShardState::Started,
                    primary_term: PrimaryTerm::new(1),
                },
            ],
            allocation: IndexAllocation::default(),
            shard_allocations: vec![IndexAllocation::default(), IndexAllocation::default()],
            failed: std::collections::BTreeSet::new(),
        };
        let roles = local_split_unit_roles(Some(&iv), &n1).expect("roles");
        assert_eq!(roles.len(), 2);
        assert_eq!(roles.get(&0), Some(&true));
        assert_eq!(roles.get(&1), Some(&false));
        assert_eq!(roles.get(&2), None);
    }
}
