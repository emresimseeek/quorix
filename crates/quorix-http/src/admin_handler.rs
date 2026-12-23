//! Admin HTTP handler: `indices` (12 groups), `_cat` (4 groups),
//! `_cluster` (4 groups), and `_nodes` (2 groups) over a real [`SingleNodeEngine`], plus the
//! unified [`UnifiedHttpHandler`] composing [`CoreHttpHandler`] and [`AdminHttpHandler`].
//!
//! Together with this covers all 36 operation groups (`85` routes with
//! `tier == 1` in [`OPENAPI_ROUTES`](crate::router::OPENAPI_ROUTES) plus `bulk_stream`).
//! Any non-core route falls through to [`NotImplementedHandler`], returning a
//! structured `501 not_implemented_exception` OpenSearch error envelope.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hyper::body::Bytes;
use hyper::header::{ACCEPT, CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};
use quorix_analysis::AnalyzeRequest;
use quorix_common::{
    BoxFuture, IndexMetadata, IndexSettings, IndexSettingsUpdate, QuorixError, QuorixResult,
};
use quorix_index::render_mapping_json;

use crate::core_handler::{CoreHttpHandler, NotImplementedHandler};
use crate::engine::{ClusterSettings, IndexStats, NodeStats, SingleNodeEngine};
use crate::handshake::{NodeHandshakeInfo, OPENSEARCH_BUILD_TYPE, OPENSEARCH_COMPAT_VERSION};
use crate::json_out::{
    write_arena_value, write_bool, write_i64, write_json_str, write_key, write_u64,
};
use crate::sax::{ArenaValue, DocArenaPool, parse_document_dedup};
use crate::server::{
    FullBytesBody, HttpHandler, HttpRequestContext, error_response, json_response,
};

const TEXT_PLAIN_CONTENT_TYPE: &str = "text/plain; charset=UTF-8";
const DEFAULT_INDEX_VERSION_CREATED: &str = "137317927";
pub(crate) const DEFAULT_NODE_ID: &str = "quorix-node-1";
const DEFAULT_NODE_IP: &str = "127.0.0.1";
const DEFAULT_TRANSPORT_ADDR: &str = "127.0.0.1:9300";
const DEFAULT_HTTP_ADDR: &str = "127.0.0.1:9200";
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

fn text_response(status: StatusCode, body: String) -> Resp {
    let mut resp = Response::new(FullBytesBody::new(Bytes::from(body)));
    *resp.status_mut() = status;
    resp.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static(TEXT_PLAIN_CONTENT_TYPE),
    );
    resp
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

fn format_hms_utc(epoch_secs: u64) -> String {
    let secs_in_day = epoch_secs % 86_400;
    let h = secs_in_day / 3600;
    let m = (secs_in_day % 3600) / 60;
    let s = secs_in_day % 60;
    format!("{h:02}:{m:02}:{s:02}")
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

fn format_bytes_human(bytes: u64, unit: Option<&str>) -> String {
    match unit.map(|u| u.to_ascii_lowercase()).as_deref() {
        Some("b") => bytes.to_string(),
        Some("k" | "kb") => format!("{}kb", bytes / 1024),
        Some("m" | "mb") => format!("{}mb", bytes / (1024 * 1024)),
        Some("g" | "gb") => format!("{}gb", bytes / (1024 * 1024 * 1024)),
        _ => {
            if bytes >= 1024 * 1024 * 1024 {
                format!("{:.1}gb", (bytes as f64) / (1024.0 * 1024.0 * 1024.0))
            } else if bytes >= 1024 * 1024 {
                format!("{:.1}mb", (bytes as f64) / (1024.0 * 1024.0))
            } else if bytes >= 1024 {
                format!("{:.1}kb", (bytes as f64) / 1024.0)
            } else {
                format!("{bytes}b")
            }
        }
    }
}

fn format_duration_ms(ms: u64) -> String {
    if ms < 1000 {
        format!("{ms}ms")
    } else if ms < 60_000 {
        format!("{}s", ms / 1000)
    } else if ms < 3_600_000 {
        format!("{}m", ms / 60_000)
    } else {
        format!("{}h", ms / 3_600_000)
    }
}

fn write_shards_header(out: &mut Vec<u8>, total: u64) {
    out.extend_from_slice(b"\"_shards\":{\"total\":");
    write_u64(out, total);
    out.extend_from_slice(b",\"successful\":");
    write_u64(out, total);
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
fn write_settings_map(out: &mut Vec<u8>, entries: &BTreeMap<String, String>, flat: bool) {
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
        Map(BTreeMap<&'a str, Node<'a>>),
    }

    fn insert<'a>(map: &mut BTreeMap<&'a str, Node<'a>>, path: &'a str, val: &'a str) {
        if let Some((head, tail)) = path.split_once('.') {
            let entry = map
                .entry(head)
                .or_insert_with(|| Node::Map(BTreeMap::new()));
            if let Node::Map(sub) = entry {
                insert(sub, tail, val);
            } else {
                let mut sub = BTreeMap::new();
                insert(&mut sub, tail, val);
                *entry = Node::Map(sub);
            }
        } else {
            map.insert(path, Node::Leaf(val));
        }
    }

    fn write_node(out: &mut Vec<u8>, map: &BTreeMap<&str, Node<'_>>) {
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
        insert(&mut root, k.as_str(), v.as_str());
    }
    write_node(out, &root);
}

fn index_settings_to_dotted(meta: &IndexMetadata) -> BTreeMap<String, String> {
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
        if crate::index_settings::is_list(&full_key) {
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
                serde_json::Value::Object(map) if !map.is_empty() => {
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
    map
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
    let s = raw.trim();
    if s == "-1" {
        return Ok(u64::MAX);
    }
    if let Some(num) = s.strip_suffix("ms") {
        return num
            .trim()
            .parse::<u64>()
            .map_err(|_| QuorixError::IllegalArgument {
                reason: format!("failed to parse refresh_interval [{raw}]"),
            });
    }
    if let Some(num) = s.strip_suffix('s') {
        return num
            .trim()
            .parse::<u64>()
            .map(|v| v.saturating_mul(1000))
            .map_err(|_| QuorixError::IllegalArgument {
                reason: format!("failed to parse refresh_interval [{raw}]"),
            });
    }
    if let Some(num) = s.strip_suffix('m') {
        return num
            .trim()
            .parse::<u64>()
            .map(|v| v.saturating_mul(60_000))
            .map_err(|_| QuorixError::IllegalArgument {
                reason: format!("failed to parse refresh_interval [{raw}]"),
            });
    }
    s.parse::<u64>().map_err(|_| QuorixError::IllegalArgument {
        reason: format!("failed to parse refresh_interval [{raw}]"),
    })
}

fn canonical_extra_setting_key(short: &str) -> String {
    if short.starts_with("index.") {
        short.to_owned()
    } else if short.starts_with("blocks.")
        || short == "state"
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

    let mut update = IndexSettingsUpdate::default();
    for (key, value) in flat {
        let short = key.strip_prefix("index.").unwrap_or(&key);
        if !crate::index_settings::is_known(short) {
            return Err(crate::index_settings::unknown_setting(short));
        }
        if crate::index_settings::is_private(short) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "can not update private setting [index.{short}]; this setting is managed by OpenSearch"
                ),
            });
        }
        match (short, value) {
            ("number_of_replicas", Some(raw)) => {
                let s = unquote_json_scalar(&raw);
                let n = s.parse::<u32>().map_err(|_| QuorixError::IllegalArgument {
                    reason: format!("failed to parse value [{s}] for [index.number_of_replicas]"),
                })?;
                update.number_of_replicas = Some(n);
            }
            ("refresh_interval", Some(raw)) => {
                let s = unquote_json_scalar(&raw);
                update.refresh_interval_ms = Some(parse_refresh_interval_ms(&s)?);
                update.extra.insert(
                    "__quorix_refresh_interval_explicit".to_owned(),
                    Some("true".to_owned()),
                );
            }
            ("refresh_interval", None) => {
                update.refresh_interval_ms = Some(quorix_common::DEFAULT_REFRESH_INTERVAL_MS);
                update
                    .extra
                    .insert("__quorix_refresh_interval_explicit".to_owned(), None);
            }
            ("mapping.total_fields.limit", Some(raw)) => {
                let s = unquote_json_scalar(&raw);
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
                crate::index_settings::validate_value(other, &s)?;
                crate::knn_handler::validate_knn_index_setting(other, &s)?;
                let canonical = canonical_extra_setting_key(other);
                let value = if crate::index_settings::is_stored(other) {
                    crate::index_settings::canonical_value(other, &s)
                } else {
                    s
                };
                update.extra.insert(canonical, Some(value));
            }
            (other, None) => {
                let canonical = canonical_extra_setting_key(other);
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

fn want_metric(filter: Option<&BTreeSet<String>>, name: &str) -> bool {
    filter.is_none_or(|f| f.contains(name))
}

fn write_index_stats_body(
    out: &mut Vec<u8>,
    stats: &IndexStats,
    metrics: Option<&BTreeSet<String>>,
) {
    out.push(b'{');
    let mut first = true;
    let mut sep = |out: &mut Vec<u8>, key: &str| {
        if !first {
            out.push(b',');
        }
        first = false;
        write_key(out, key);
    };

    if want_metric(metrics, "docs") {
        sep(out, "docs");
        out.extend_from_slice(b"{\"count\":");
        write_u64(out, stats.docs_count);
        out.extend_from_slice(b",\"deleted\":");
        write_u64(out, stats.docs_deleted);
        out.push(b'}');
    }
    if want_metric(metrics, "store") {
        sep(out, "store");
        out.extend_from_slice(b"{\"size_in_bytes\":");
        write_u64(out, stats.store_size_bytes);
        out.extend_from_slice(b",\"reserved_in_bytes\":0}");
    }
    if want_metric(metrics, "indexing") {
        sep(out, "indexing");
        out.extend_from_slice(b"{\"index_total\":");
        write_u64(out, stats.indexing_index_total);
        out.extend_from_slice(
            b",\"index_time_in_millis\":0,\"index_current\":0,\"index_failed\":0,\"delete_total\":",
        );
        write_u64(out, stats.indexing_delete_total);
        out.extend_from_slice(b",\"delete_time_in_millis\":0,\"delete_current\":0,\"noop_update_total\":0,\"is_throttled\":false,\"throttle_time_in_millis\":0}");
    }
    if want_metric(metrics, "search") {
        sep(out, "search");
        out.extend_from_slice(b"{\"open_contexts\":0,\"query_total\":");
        write_u64(out, stats.search_query_total);
        out.extend_from_slice(b",\"query_time_in_millis\":0,\"query_current\":0,\"fetch_total\":");
        write_u64(out, stats.search_query_total);
        out.extend_from_slice(b",\"fetch_time_in_millis\":0,\"fetch_current\":0,\"scroll_total\":0,\"scroll_time_in_millis\":0,\"scroll_current\":0,\"suggest_total\":0,\"suggest_time_in_millis\":0,\"suggest_current\":0}");
    }
    if want_metric(metrics, "refresh") {
        sep(out, "refresh");
        out.extend_from_slice(b"{\"total\":");
        write_u64(out, stats.refresh_total);
        out.extend_from_slice(b",\"total_time_in_millis\":0,\"external_total\":");
        write_u64(out, stats.refresh_total);
        out.extend_from_slice(b",\"external_total_time_in_millis\":0,\"listeners\":0}");
    }
    if want_metric(metrics, "flush") {
        sep(out, "flush");
        out.extend_from_slice(b"{\"total\":");
        write_u64(out, stats.flush_total);
        out.extend_from_slice(b",\"periodic\":0,\"total_time_in_millis\":0}");
    }
    if want_metric(metrics, "segments") {
        sep(out, "segments");
        out.extend_from_slice(b"{\"count\":");
        write_u64(out, stats.segments_count);
        out.extend_from_slice(b",\"memory_in_bytes\":0,\"terms_memory_in_bytes\":0,\"stored_fields_memory_in_bytes\":0,\"term_vectors_memory_in_bytes\":0,\"norms_memory_in_bytes\":0,\"points_memory_in_bytes\":0,\"doc_values_memory_in_bytes\":0,\"index_writer_memory_in_bytes\":0,\"version_map_memory_in_bytes\":0,\"fixed_bit_set_memory_in_bytes\":0,\"max_unsafe_auto_id_timestamp\":-1}");
    }
    out.push(b'}');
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

fn aggregate_stats(items: &[(String, String, IndexStats)]) -> IndexStats {
    let mut total = IndexStats {
        max_seq_no: -1,
        local_checkpoint: -1,
        ..IndexStats::default()
    };
    for (_, _, s) in items {
        total.docs_count += s.docs_count;
        total.docs_deleted += s.docs_deleted;
        total.pending_docs += s.pending_docs;
        total.segments_count += s.segments_count;
        total.store_size_bytes += s.store_size_bytes;
        total.indexing_index_total += s.indexing_index_total;
        total.indexing_delete_total += s.indexing_delete_total;
        total.search_query_total += s.search_query_total;
        total.refresh_total += s.refresh_total;
        total.flush_total += s.flush_total;
        total.max_seq_no = total.max_seq_no.max(s.max_seq_no);
        total.local_checkpoint = total.local_checkpoint.max(s.local_checkpoint);
    }
    total
}

// ---------------------------------------------------------------------------------------------
// _cat formatting helpers
// ---------------------------------------------------------------------------------------------

fn cat_wants_json(ctx: &HttpRequestContext) -> bool {
    if let Some(fmt) = ctx
        .query
        .format
        .as_deref()
        .or_else(|| ctx.query.extra.get("format").map(String::as_str))
    {
        return fmt.eq_ignore_ascii_case("json");
    }
    ctx.headers
        .get(ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|a| a.contains("application/json"))
}

fn cat_verbose(ctx: &HttpRequestContext) -> bool {
    matches!(
        ctx.query.extra.get("v").map(String::as_str),
        Some("" | "true")
    )
}

fn cat_render_table(
    ctx: &HttpRequestContext,
    all_columns: &[&str],
    mut rows: Vec<Vec<String>>,
) -> Resp {
    // Sort by ?s=col[:asc|:desc]
    if let Some(sort_spec) = ctx.query.extra.get("s") {
        let mut keys: Vec<(usize, bool)> = Vec::new();
        for part in sort_spec
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let (col, desc) = match part.split_once(':') {
                Some((c, dir)) => (c, dir.eq_ignore_ascii_case("desc")),
                None => (part, false),
            };
            if let Some(idx) = all_columns.iter().position(|c| *c == col) {
                keys.push((idx, desc));
            }
        }
        if !keys.is_empty() {
            rows.sort_by(|a, b| {
                for &(idx, desc) in &keys {
                    let av = a.get(idx).map_or("", String::as_str);
                    let bv = b.get(idx).map_or("", String::as_str);
                    let ord = match (av.parse::<f64>(), bv.parse::<f64>()) {
                        (Ok(an), Ok(bn)) => an.total_cmp(&bn),
                        _ => av.cmp(bv),
                    };
                    let ord = if desc { ord.reverse() } else { ord };
                    if ord != std::cmp::Ordering::Equal {
                        return ord;
                    }
                }
                std::cmp::Ordering::Equal
            });
        }
    }

    // Column projection via ?h=col1,col2
    let selected: Vec<usize> = match ctx.query.extra.get("h") {
        Some(h) if !h.trim().is_empty() => h
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .filter_map(|col| all_columns.iter().position(|c| *c == col))
            .collect(),
        _ => (0..all_columns.len()).collect(),
    };
    let selected = if selected.is_empty() {
        (0..all_columns.len()).collect()
    } else {
        selected
    };

    if cat_wants_json(ctx) {
        let mut out = Vec::with_capacity(rows.len() * 128 + 8);
        out.push(b'[');
        for (ri, row) in rows.iter().enumerate() {
            if ri > 0 {
                out.push(b',');
            }
            out.push(b'{');
            for (ci, &col_idx) in selected.iter().enumerate() {
                if ci > 0 {
                    out.push(b',');
                }
                write_key(&mut out, all_columns[col_idx]);
                write_json_str(&mut out, row.get(col_idx).map_or("", String::as_str));
            }
            out.push(b'}');
        }
        out.push(b']');
        return ok_json(StatusCode::OK, out);
    }

    let verbose = cat_verbose(ctx);
    let mut widths: Vec<usize> = selected
        .iter()
        .map(|&idx| if verbose { all_columns[idx].len() } else { 0 })
        .collect();
    for row in &rows {
        for (pos, &idx) in selected.iter().enumerate() {
            if let Some(cell) = row.get(idx) {
                widths[pos] = widths[pos].max(cell.len());
            }
        }
    }

    let mut out = String::new();
    if verbose {
        for (pos, &idx) in selected.iter().enumerate() {
            if pos > 0 {
                out.push(' ');
            }
            let _ = write!(out, "{:<width$}", all_columns[idx], width = widths[pos]);
        }
        out.push('\n');
    }
    for row in &rows {
        for (pos, &idx) in selected.iter().enumerate() {
            if pos > 0 {
                out.push(' ');
            }
            let cell = row.get(idx).map_or("", String::as_str);
            let _ = write!(out, "{cell:<width$}", width = widths[pos]);
        }
        out.push('\n');
    }
    text_response(StatusCode::OK, out)
}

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
        if matches!(ty.as_str(), "keyword" | "constant_keyword")
            && let Some(v) = obj.get("ignore_above").and_then(serde_json::Value::as_i64)
            && v < 0
        {
            obj.insert("ignore_above".to_owned(), serde_json::json!(0));
        }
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
        let body = sanitize_create_index_body(ctx.effective_body.as_ref());
        let engine = Arc::clone(&self.engine);
        let meta = blocking(move || engine.create_index(&index, &body)).await?;
        let mut out = Vec::with_capacity(96);
        out.extend_from_slice(b"{\"acknowledged\":true,\"shards_acknowledged\":true,\"index\":");
        write_json_str(&mut out, &meta.name);
        out.push(b'}');
        Ok(ok_json(StatusCode::OK, out))
    }

    async fn op_indices_delete(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let expr = required_param(ctx, "index")?;
        let ignore_unavailable = param_bool(&ctx.query.extra, "ignore_unavailable", false)?;
        let allow_no_indices = param_bool(&ctx.query.extra, "allow_no_indices", true)?;
        let engine = Arc::clone(&self.engine);
        blocking(move || {
            engine.fail_destructive(&expr)?;
            let state = engine.metadata_store().current_state();
            let targets = quorix_index::resolve_delete_targets(
                &state,
                &expr,
                quorix_index::TargetOptions {
                    ignore_unavailable,
                    allow_no_indices,
                },
            )?;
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
        let engine = Arc::clone(&self.engine);
        let exists = blocking(
            move || match engine.resolve_indices(Some(&expr), false, false) {
                Ok(targets) => Ok(!targets.is_empty()),
                Err(QuorixError::IndexNotFound { .. }) => Ok(false),
                Err(err) => Err(err),
            },
        )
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
        let metas = blocking(move || {
            let targets = engine.resolve_indices(Some(&expr), false, true)?;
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
            out.extend_from_slice(b"{\"aliases\":{}");
            if let Some(ds_name) = data_stream_of.get(&meta.name) {
                out.extend_from_slice(b",\"data_stream\":");
                write_json_str(&mut out, ds_name);
            }
            out.extend_from_slice(b",\"mappings\":");
            let visible = self.engine.visible_mapping(&ctx.security_context, meta);
            let mapping_json = render_mapping_json(&visible)?;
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
            let dotted = index_settings_to_dotted(meta);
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
        let engine = Arc::clone(&self.engine);
        let metas = blocking(move || {
            let targets = engine.resolve_indices(expr.as_deref(), false, true)?;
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
            let rendered = render_mapping_json(&visible)?;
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
        let engine = Arc::clone(&self.engine);
        blocking(move || {
            let targets = engine.resolve_indices(Some(&expr), false, true)?;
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
        let engine = Arc::clone(&self.engine);
        let metas = blocking(move || {
            let targets = engine.resolve_indices(expr.as_deref(), false, true)?;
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
        for (i, meta) in metas.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            write_key(&mut out, &meta.name);
            let filtered: BTreeMap<String, String> = index_settings_to_dotted(meta)
                .into_iter()
                .filter(|(k, _)| matches_any_pattern(k, name_filter.as_deref()))
                .collect();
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
        let update = parse_index_settings_update(&ctx.effective_body)?;
        let engine = Arc::clone(&self.engine);
        blocking(move || {
            let targets = engine.resolve_indices(expr.as_deref(), false, true)?;
            for name in targets {
                engine.update_settings(&name, update.clone())?;
            }
            Ok(())
        })
        .await?;
        Ok(ok_json(
            StatusCode::OK,
            br#"{"acknowledged":true}"#.to_vec(),
        ))
    }

    async fn op_indices_refresh(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let expr = ctx.matched.param("index").map(str::to_owned);
        let engine = Arc::clone(&self.engine);
        let count = blocking(move || {
            let targets = engine.resolve_indices(expr.as_deref(), false, true)?;
            let n = targets.len() as u64;
            for name in targets {
                engine.refresh_index(&name)?;
            }
            Ok(n)
        })
        .await?;
        let mut out = Vec::with_capacity(64);
        out.push(b'{');
        write_shards_header(&mut out, count);
        out.push(b'}');
        Ok(ok_json(StatusCode::OK, out))
    }

    async fn op_indices_flush(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let expr = ctx.matched.param("index").map(str::to_owned);
        let engine = Arc::clone(&self.engine);
        let count = blocking(move || {
            let targets = engine.resolve_indices(expr.as_deref(), false, true)?;
            let n = targets.len() as u64;
            for name in targets {
                engine.flush_index(&name)?;
            }
            Ok(n)
        })
        .await?;
        let mut out = Vec::with_capacity(64);
        out.push(b'{');
        write_shards_header(&mut out, count);
        out.push(b'}');
        Ok(ok_json(StatusCode::OK, out))
    }

    async fn op_indices_stats(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let expr = ctx.matched.param("index").map(str::to_owned);
        let metrics = parse_metric_filter(ctx.matched.param("metric"));
        let engine = Arc::clone(&self.engine);
        let items = blocking(move || {
            let targets = engine.resolve_indices(expr.as_deref(), false, true)?;
            let mut out = Vec::with_capacity(targets.len());
            for name in targets {
                let meta = engine.get_index_metadata(&name)?;
                let stats = engine.index_stats(&name)?;
                out.push((name, meta.uuid.to_hyphenated_string(), stats));
            }
            Ok(out)
        })
        .await?;
        let total = aggregate_stats(&items);
        let remote_stats = self.engine.remote_store_stats();
        let mut out = Vec::with_capacity(items.len() * 512 + 256);
        out.push(b'{');
        write_shards_header(&mut out, items.len() as u64);
        out.extend_from_slice(b",\"_all\":{\"primaries\":");
        write_index_stats_body(&mut out, &total, metrics.as_ref());
        out.extend_from_slice(b",\"total\":");
        write_index_stats_body(&mut out, &total, metrics.as_ref());
        out.extend_from_slice(b"},\"indices\":{");
        for (i, (name, uuid, stats)) in items.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            write_key(&mut out, name);
            out.extend_from_slice(b"{\"uuid\":");
            write_json_str(&mut out, uuid);
            out.extend_from_slice(b",\"primaries\":");
            write_index_stats_body(&mut out, stats, metrics.as_ref());
            out.extend_from_slice(b",\"total\":");
            write_index_stats_body(&mut out, stats, metrics.as_ref());
            out.push(b'}');
        }
        out.push(b'}');
        out.extend_from_slice(b",\"remote_store\":");
        write_remote_store_stats_json(&mut out, &remote_stats);
        out.push(b'}');
        Ok(ok_json(StatusCode::OK, out))
    }

    async fn op_indices_analyze(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let index = ctx.matched.param("index").map(str::to_owned);
        let trimmed = ctx.effective_body.trim_ascii();
        let req: AnalyzeRequest = if trimmed.is_empty() {
            AnalyzeRequest::default()
        } else {
            serde_json::from_slice(trimmed).map_err(|err| QuorixError::Parsing {
                reason: format!("failed to parse _analyze request body: {err}"),
                line: None,
                col: None,
                caused_by: None,
            })?
        };
        let engine = Arc::clone(&self.engine);
        let resp = blocking(move || {
            let extra = match index.as_deref() {
                Some(name) => engine.get_index_metadata(name)?.settings.extra.clone(),
                None => std::collections::BTreeMap::new(),
            };
            crate::index_settings::validate_inline_analysis_limits(&req, &extra)?;
            let resp = engine.analyze_text(index.as_deref(), &req)?;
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

    // ----- Cat (4 groups) --------------------------------------------------------------------

    async fn op_cat_health(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let engine = Arc::clone(&self.engine);
        let pri_shards = blocking(move || Ok(engine.list_indices().len() as u64)).await?;
        let now_ms = now_epoch_millis();
        let epoch_secs = now_ms / 1000;
        let ts = format_hms_utc(epoch_secs);
        let cols = &[
            "epoch",
            "timestamp",
            "cluster",
            "status",
            "node.total",
            "node.data",
            "discovered_cluster_manager",
            "shards",
            "pri",
            "relo",
            "init",
            "unassign",
            "pending_tasks",
            "max_task_wait_time",
            "active_shards_percent",
        ];
        let row = vec![
            epoch_secs.to_string(),
            ts,
            self.info.cluster_name.clone(),
            "green".to_owned(),
            "1".to_owned(),
            "1".to_owned(),
            "true".to_owned(),
            pri_shards.to_string(),
            pri_shards.to_string(),
            "0".to_owned(),
            "0".to_owned(),
            "0".to_owned(),
            "0".to_owned(),
            "-".to_owned(),
            "100.0%".to_owned(),
        ];
        Ok(cat_render_table(ctx, cols, vec![row]))
    }

    async fn op_cat_indices(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let expr = ctx.matched.param("index").map(str::to_owned);
        let byte_unit = ctx.query.extra.get("bytes").map(String::as_str);
        let engine = Arc::clone(&self.engine);
        let items = blocking(move || {
            let targets = engine.resolve_indices(expr.as_deref(), false, true)?;
            let mut out = Vec::with_capacity(targets.len());
            for name in targets {
                let meta = engine.get_index_metadata(&name)?;
                let stats = engine.index_stats(&name)?;
                out.push((
                    name,
                    meta.uuid.to_hyphenated_string(),
                    meta.settings.number_of_shards,
                    meta.settings.number_of_replicas,
                    stats,
                ));
            }
            Ok(out)
        })
        .await?;
        let cols = &[
            "health",
            "status",
            "index",
            "uuid",
            "pri",
            "rep",
            "docs.count",
            "docs.deleted",
            "store.size",
            "pri.store.size",
        ];
        let rows = items
            .into_iter()
            .map(|(name, uuid, pri, rep, stats)| {
                let size = format_bytes_human(stats.store_size_bytes, byte_unit);
                vec![
                    "green".to_owned(),
                    "open".to_owned(),
                    name,
                    uuid,
                    pri.to_string(),
                    rep.to_string(),
                    stats.docs_count.to_string(),
                    stats.docs_deleted.to_string(),
                    size.clone(),
                    size,
                ]
            })
            .collect();
        Ok(cat_render_table(ctx, cols, rows))
    }

    async fn op_cat_nodes(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let cols = &[
            "ip",
            "heap.percent",
            "ram.percent",
            "cpu",
            "load_1m",
            "load_5m",
            "load_15m",
            "node.role",
            "cluster_manager",
            "name",
        ];
        let row = vec![
            DEFAULT_NODE_IP.to_owned(),
            "0".to_owned(),
            "0".to_owned(),
            "0".to_owned(),
            "0.00".to_owned(),
            "0.00".to_owned(),
            "0.00".to_owned(),
            "dim".to_owned(),
            "*".to_owned(),
            self.info.name.clone(),
        ];
        Ok(cat_render_table(ctx, cols, vec![row]))
    }

    async fn op_cat_shards(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let expr = ctx.matched.param("index").map(str::to_owned);
        let byte_unit = ctx.query.extra.get("bytes").map(String::as_str);
        let engine = Arc::clone(&self.engine);
        let items = blocking(move || {
            let targets = engine.resolve_indices(expr.as_deref(), false, true)?;
            let mut out = Vec::with_capacity(targets.len());
            for name in targets {
                let stats = engine.index_stats(&name)?;
                out.push((name, stats));
            }
            Ok(out)
        })
        .await?;
        let cols = &[
            "index", "shard", "prirep", "state", "docs", "store", "ip", "node",
        ];
        let rows = items
            .into_iter()
            .map(|(name, stats)| {
                vec![
                    name,
                    "0".to_owned(),
                    "p".to_owned(),
                    "STARTED".to_owned(),
                    stats.docs_count.to_string(),
                    format_bytes_human(stats.store_size_bytes, byte_unit),
                    DEFAULT_NODE_IP.to_owned(),
                    self.info.name.clone(),
                ]
            })
            .collect();
        Ok(cat_render_table(ctx, cols, rows))
    }

    // ----- Cluster (4 groups) ----------------------------------------------------------------

    async fn op_cluster_health(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let expr = ctx.matched.param("index").map(str::to_owned);
        let level = ctx.query.extra.get("level").map(String::as_str);
        let engine = Arc::clone(&self.engine);
        let items = blocking(move || {
            let targets = engine.resolve_indices(expr.as_deref(), false, true)?;
            let mut out = Vec::with_capacity(targets.len());
            for name in targets {
                let meta = engine.get_index_metadata(&name)?;
                out.push((
                    name,
                    meta.settings.number_of_shards,
                    meta.settings.number_of_replicas,
                ));
            }
            Ok(out)
        })
        .await?;
        let shard_count = items.len() as u64;
        let mut out = Vec::with_capacity(512);
        out.push(b'{');
        write_key(&mut out, "cluster_name");
        write_json_str(&mut out, &self.info.cluster_name);
        out.extend_from_slice(b",\"status\":\"green\",\"timed_out\":false,\"number_of_nodes\":1,\"number_of_data_nodes\":1,\"discovered_master\":true,\"discovered_cluster_manager\":true,\"active_primary_shards\":");
        write_u64(&mut out, shard_count);
        out.extend_from_slice(b",\"active_shards\":");
        write_u64(&mut out, shard_count);
        out.extend_from_slice(b",\"relocating_shards\":0,\"initializing_shards\":0,\"unassigned_shards\":0,\"delayed_unassigned_shards\":0,\"number_of_pending_tasks\":0,\"number_of_in_flight_fetch\":0,\"task_max_waiting_in_queue_millis\":0,\"active_shards_percent_as_number\":100.0");

        if matches!(level, Some("indices" | "shards")) {
            out.extend_from_slice(b",\"indices\":{");
            for (i, (name, pri, rep)) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_key(&mut out, name);
                out.extend_from_slice(b"{\"status\":\"green\",\"number_of_shards\":");
                write_u64(&mut out, u64::from(*pri));
                out.extend_from_slice(b",\"number_of_replicas\":");
                write_u64(&mut out, u64::from(*rep));
                out.extend_from_slice(b",\"active_primary_shards\":1,\"active_shards\":1,\"relocating_shards\":0,\"initializing_shards\":0,\"unassigned_shards\":0");
                if level == Some("shards") {
                    out.extend_from_slice(b",\"shards\":{\"0\":{\"status\":\"green\",\"primary_active\":true,\"active_shards\":1,\"relocating_shards\":0,\"initializing_shards\":0,\"unassigned_shards\":0}}");
                }
                out.push(b'}');
            }
            out.push(b'}');
        }
        out.push(b'}');
        Ok(ok_json(StatusCode::OK, out))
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
            let defaults = crate::cluster_settings::defaults(&settings, &self.info.cluster_name);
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
                    (other, _) => {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "unknown cluster settings section [{other}]; expected 'persistent' or 'transient'"
                            ),
                        });
                    }
                }
            }
        }
        if persistent.is_empty() && transient.is_empty() {
            return Err(QuorixError::ActionRequestValidation {
                reason: "Validation Failed: 1: no settings to update;".to_owned(),
            });
        }
        let updated =
            self.engine
                .update_cluster_settings_with_changes(&persistent, &transient, true)?;
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(b"{\"acknowledged\":true,\"persistent\":");
        write_settings_map(&mut out, &updated.persistent, flat_settings);
        out.extend_from_slice(b",\"transient\":");
        write_settings_map(&mut out, &updated.transient, flat_settings);
        out.push(b'}');
        Ok(ok_json(StatusCode::OK, out))
    }

    async fn op_cluster_stats(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let _ = ctx;
        let engine = Arc::clone(&self.engine);
        let stats: NodeStats = blocking(move || Ok(engine.node_stats())).await?;
        let mut out = Vec::with_capacity(512);
        out.extend_from_slice(
            b"{\"_nodes\":{\"total\":1,\"successful\":1,\"failed\":0},\"cluster_name\":",
        );
        write_json_str(&mut out, &self.info.cluster_name);
        out.extend_from_slice(b",\"cluster_uuid\":");
        write_json_str(&mut out, &self.info.cluster_uuid);
        out.extend_from_slice(b",\"timestamp\":");
        write_u64(&mut out, now_epoch_millis());
        out.extend_from_slice(b",\"status\":\"green\",\"indices\":{\"count\":");
        write_u64(&mut out, stats.indices_count);
        out.extend_from_slice(b",\"shards\":{\"total\":");
        write_u64(&mut out, stats.indices_count);
        out.extend_from_slice(b",\"primaries\":");
        write_u64(&mut out, stats.indices_count);
        out.extend_from_slice(b",\"replication\":0.0},\"docs\":{\"count\":");
        write_u64(&mut out, stats.docs_count);
        out.extend_from_slice(b",\"deleted\":0},\"store\":{\"size_in_bytes\":");
        write_u64(&mut out, stats.store_size_bytes);
        out.extend_from_slice(b",\"reserved_in_bytes\":0}},\"nodes\":{\"count\":{\"total\":1,\"coordinating_only\":0,\"data\":1,\"ingest\":1,\"master\":1,\"cluster_manager\":1},\"versions\":[");
        write_json_str(&mut out, OPENSEARCH_COMPAT_VERSION);
        out.extend_from_slice(b"],\"os\":{\"available_processors\":");
        let procs = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        write_u64(&mut out, procs as u64);
        out.extend_from_slice(b",\"allocated_processors\":");
        write_u64(&mut out, procs as u64);
        out.extend_from_slice(b",\"names\":[{\"name\":");
        write_json_str(&mut out, std::env::consts::OS);
        out.extend_from_slice(b",\"count\":1}]},\"jvm\":null}}");
        Ok(ok_json(StatusCode::OK, out))
    }

    // ----- Nodes (2 groups) ------------------------------------------------------------------

    fn node_matches_filter(&self, filter: Option<&str>) -> bool {
        let Some(raw) = filter else {
            return true;
        };
        let raw = raw.trim();
        if raw.is_empty() || raw == "_all" || raw == "_local" || raw == "*" {
            return true;
        }
        raw.split(',').map(str::trim).any(|p| {
            p == "_all"
                || p == "_local"
                || p == DEFAULT_NODE_ID
                || p == self.info.name
                || glob_match(p, DEFAULT_NODE_ID)
                || glob_match(p, &self.info.name)
        })
    }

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
        let matched = self.node_matches_filter(node_filter);
        let total = u64::from(matched);
        let mut out = Vec::with_capacity(512);
        out.extend_from_slice(b"{\"_nodes\":{\"total\":");
        write_u64(&mut out, total);
        out.extend_from_slice(b",\"successful\":");
        write_u64(&mut out, total);
        out.extend_from_slice(b",\"failed\":0},\"cluster_name\":");
        write_json_str(&mut out, &self.info.cluster_name);
        out.extend_from_slice(b",\"nodes\":{");
        if matched {
            write_key(&mut out, DEFAULT_NODE_ID);
            out.push(b'{');
            write_key(&mut out, "name");
            write_json_str(&mut out, &self.info.name);
            out.extend_from_slice(b",\"transport_address\":");
            write_json_str(&mut out, DEFAULT_TRANSPORT_ADDR);
            out.extend_from_slice(b",\"host\":");
            write_json_str(&mut out, DEFAULT_NODE_IP);
            out.extend_from_slice(b",\"ip\":");
            write_json_str(&mut out, DEFAULT_NODE_IP);
            out.extend_from_slice(b",\"version\":");
            write_json_str(&mut out, OPENSEARCH_COMPAT_VERSION);
            out.extend_from_slice(b",\"build_type\":");
            write_json_str(&mut out, OPENSEARCH_BUILD_TYPE);
            out.extend_from_slice(b",\"roles\":[\"cluster_manager\",\"data\",\"ingest\"]");

            if want_metric(metrics.as_ref(), "settings") {
                out.extend_from_slice(b",\"settings\":{\"cluster\":{\"name\":");
                write_json_str(&mut out, &self.info.cluster_name);
                out.extend_from_slice(b"},\"node\":{\"name\":");
                write_json_str(&mut out, &self.info.name);
                out.extend_from_slice(b"}}");
            }
            if want_metric(metrics.as_ref(), "os") {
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
            if want_metric(metrics.as_ref(), "process") {
                out.extend_from_slice(b",\"process\":{\"id\":");
                write_u64(&mut out, u64::from(std::process::id()));
                out.push(b'}');
            }
            if want_metric(metrics.as_ref(), "thread_pool") {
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
            if want_metric(metrics.as_ref(), "http") {
                out.extend_from_slice(b",\"http\":{\"bound_address\":[");
                write_json_str(&mut out, DEFAULT_HTTP_ADDR);
                out.extend_from_slice(b"],\"publish_address\":");
                write_json_str(&mut out, DEFAULT_HTTP_ADDR);
                out.push(b'}');
            }
            if want_metric(metrics.as_ref(), "plugins") {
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
            }
            if want_metric(metrics.as_ref(), "modules") {
                out.extend_from_slice(b",\"modules\":");
                out.extend_from_slice(&crate::ingest::node_info::modules_json());
            }
            if want_metric(metrics.as_ref(), "search_pipelines") {
                out.extend_from_slice(b",\"search_pipelines\":");
                out.extend_from_slice(&crate::ingest::node_info::search_pipelines_json());
            }
            if want_metric(metrics.as_ref(), "ingest") {
                out.extend_from_slice(b",\"ingest\":");
                out.extend_from_slice(&crate::ingest::node_info::ingest_json());
            }
            out.push(b'}');
        }
        out.extend_from_slice(b"}}");
        Ok(ok_json(StatusCode::OK, out))
    }

    async fn op_nodes_stats(&self, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
        let node_filter = ctx.matched.param("node_id");
        let metrics = parse_metric_filter(ctx.matched.param("metric"));
        let matched = self.node_matches_filter(node_filter);
        let total = u64::from(matched);
        let engine = Arc::clone(&self.engine);
        let stats: NodeStats = blocking(move || Ok(engine.node_stats())).await?;
        let mut out = Vec::with_capacity(768);
        out.extend_from_slice(b"{\"_nodes\":{\"total\":");
        write_u64(&mut out, total);
        out.extend_from_slice(b",\"successful\":");
        write_u64(&mut out, total);
        out.extend_from_slice(b",\"failed\":0},\"cluster_name\":");
        write_json_str(&mut out, &self.info.cluster_name);
        out.extend_from_slice(b",\"nodes\":{");
        if matched {
            write_key(&mut out, DEFAULT_NODE_ID);
            out.extend_from_slice(b"{\"timestamp\":");
            write_u64(&mut out, now_epoch_millis());
            out.extend_from_slice(b",\"name\":");
            write_json_str(&mut out, &self.info.name);
            out.extend_from_slice(b",\"roles\":[\"cluster_manager\",\"data\",\"ingest\"]");

            if want_metric(metrics.as_ref(), "indices") {
                out.extend_from_slice(b",\"indices\":{\"docs\":{\"count\":");
                write_u64(&mut out, stats.docs_count);
                out.extend_from_slice(b",\"deleted\":0},\"store\":{\"size_in_bytes\":");
                write_u64(&mut out, stats.store_size_bytes);
                out.extend_from_slice(b",\"reserved_in_bytes\":0},\"indexing\":{\"index_total\":");
                write_u64(&mut out, stats.indexing_index_total);
                out.extend_from_slice(b",\"index_time_in_millis\":0,\"index_current\":0,\"index_failed\":0,\"delete_total\":0,\"delete_time_in_millis\":0},\"search\":{\"query_total\":");
                write_u64(&mut out, stats.search_query_total);
                out.extend_from_slice(
                    b",\"query_time_in_millis\":0,\"query_current\":0,\"fetch_total\":",
                );
                write_u64(&mut out, stats.search_query_total);
                out.extend_from_slice(b",\"fetch_time_in_millis\":0,\"fetch_current\":0}}");
            }
            if want_metric(metrics.as_ref(), "ingest") {
                let (docs, failed, millis) = crate::ingest::ingest_counters();
                out.extend_from_slice(b",\"ingest\":{\"total\":{\"count\":");
                write_u64(&mut out, docs);
                out.extend_from_slice(b",\"time_in_millis\":");
                write_u64(&mut out, millis);
                out.extend_from_slice(b",\"current\":0,\"failed\":");
                write_u64(&mut out, failed);
                out.extend_from_slice(b"},\"pipelines\":{");
                for (i, (id, (count, failed, millis))) in
                    crate::ingest::pipeline_counters().iter().enumerate()
                {
                    if i > 0 {
                        out.push(b',');
                    }
                    write_key(&mut out, id);
                    out.extend_from_slice(b"{\"count\":");
                    write_u64(&mut out, *count);
                    out.extend_from_slice(b",\"time_in_millis\":");
                    write_u64(&mut out, *millis);
                    out.extend_from_slice(b",\"current\":0,\"failed\":");
                    write_u64(&mut out, *failed);
                    out.push(b'}');
                }
                out.extend_from_slice(b"}}");
            }
            if want_metric(metrics.as_ref(), "os") {
                out.extend_from_slice(b",\"os\":{\"timestamp\":");
                write_u64(&mut out, now_epoch_millis());
                out.extend_from_slice(b",\"cpu\":{\"percent\":0,\"load_average\":{\"1m\":0.0,\"5m\":0.0,\"15m\":0.0}}}");
            }
            if want_metric(metrics.as_ref(), "process") {
                out.extend_from_slice(b",\"process\":{\"timestamp\":");
                write_u64(&mut out, now_epoch_millis());
                out.extend_from_slice(b",\"open_file_descriptors\":0,\"max_file_descriptors\":0,\"uptime_in_millis\":");
                write_u64(&mut out, stats.uptime_ms);
                out.extend_from_slice(b",\"uptime\":");
                write_json_str(&mut out, &format_duration_ms(stats.uptime_ms));
                out.push(b'}');
            }
            if want_metric(metrics.as_ref(), "thread_pool") {
                out.extend_from_slice(b",\"thread_pool\":{");
                for (i, pool) in stats.thread_pools.iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    write_key(&mut out, &pool.name);
                    out.extend_from_slice(b"{\"threads\":");
                    write_u64(&mut out, pool.threads as u64);
                    out.extend_from_slice(b",\"queue\":");
                    write_u64(&mut out, pool.queue as u64);
                    out.extend_from_slice(b",\"active\":");
                    write_u64(&mut out, pool.active as u64);
                    out.extend_from_slice(b",\"rejected\":");
                    write_u64(&mut out, pool.rejected);
                    out.extend_from_slice(b",\"largest\":");
                    write_u64(&mut out, pool.threads as u64);
                    out.extend_from_slice(b",\"completed\":");
                    write_u64(&mut out, pool.completed);
                    out.push(b'}');
                }
                out.push(b'}');
            }
            if want_metric(metrics.as_ref(), "fs") {
                out.extend_from_slice(b",\"fs\":{\"timestamp\":");
                write_u64(&mut out, now_epoch_millis());
                out.extend_from_slice(b",\"total\":{\"total_in_bytes\":0,\"free_in_bytes\":0,\"available_in_bytes\":0}}");
            }
            if want_metric(metrics.as_ref(), "http") {
                out.extend_from_slice(b",\"http\":{\"current_open\":1,\"total_opened\":1}");
            }
            if want_metric(metrics.as_ref(), "breakers") {
                out.extend_from_slice(b",\"breakers\":{}");
            }
            out.push(b'}');
        }
        out.extend_from_slice(b"}}");
        Ok(ok_json(StatusCode::OK, out))
    }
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
                // Cat (4)
                "cat.health" => Some(self.op_cat_health(&ctx).await),
                "cat.indices" => Some(self.op_cat_indices(&ctx).await),
                "cat.nodes" => Some(self.op_cat_nodes(&ctx).await),
                "cat.shards" => Some(self.op_cat_shards(&ctx).await),
                // Cluster (4)
                "cluster.health" => Some(self.op_cluster_health(&ctx).await),
                "cluster.get_settings" => Some(self.op_cluster_get_settings(&ctx).await),
                "cluster.put_settings" => Some(self.op_cluster_put_settings(&ctx).await),
                "cluster.stats" => Some(self.op_cluster_stats(&ctx).await),
                // Nodes (2)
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
                        crate::ml_handler::dispatch_ml(&self.engine, &self.info, &ctx)
                    {
                        return match res {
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
    fn handle(&self, mut ctx: HttpRequestContext) -> BoxFuture<'_, Resp> {
        Box::pin(async move {
            if let Err(denied) = crate::access::authorize(self.engine(), &mut ctx) {
                return crate::server::error_response(&denied);
            }
            let resp = self.inner.handle(ctx).await;
            if resp.status() == StatusCode::BAD_REQUEST {
                let body = resp.body().as_bytes();
                if let Ok(text) = std::str::from_utf8(body)
                    && let Some(pos) = text.find(crate::indices_ops::INDEX_CLOSED_PREFIX)
                {
                    let rest = &text[pos + crate::indices_ops::INDEX_CLOSED_PREFIX.len()..];
                    let index_name = rest.split(['"', '\\', ']']).next().unwrap_or("").to_owned();
                    let mut out = Vec::with_capacity(256);
                    out.extend_from_slice(
                        b"{\"error\":{\"root_cause\":[{\"type\":\"index_closed_exception\",\"reason\":\"closed\",\"index\":",
                    );
                    write_json_str(&mut out, &index_name);
                    out.extend_from_slice(
                        b"}],\"type\":\"index_closed_exception\",\"reason\":\"closed\",\"index\":",
                    );
                    write_json_str(&mut out, &index_name);
                    out.extend_from_slice(b"},\"status\":400}");
                    return ok_json(StatusCode::BAD_REQUEST, out);
                }
            }
            resp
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
    fn format_bytes_human_units() {
        assert_eq!(format_bytes_human(512, Some("b")), "512");
        assert_eq!(format_bytes_human(2048, Some("kb")), "2kb");
        assert_eq!(format_bytes_human(2 * 1024 * 1024, Some("mb")), "2mb");
        assert_eq!(format_bytes_human(1024, None), "1.0kb");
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
}
