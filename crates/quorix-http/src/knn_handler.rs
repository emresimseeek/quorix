//! HTTP handlers for all 14 OpenSearch 3.10.1 `_plugins/_knn` / `_opendistro/_knn` OpenAPI
//! operations plus `POST /_plugins/_knn/clear_cache/{index}`.
//!
//! Uses streaming `sonic-rs` SAX parsing via [`DocArenaPool`] and [`json_out`] writers with zero
//! hot-path DOM (`Value`) allocation.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use hyper::body::Bytes;
use hyper::{Response, StatusCode};
use quorix_common::{QuorixError, QuorixResult};
use quorix_index::KnnCacheStats;

use crate::engine::SingleNodeEngine;
use crate::handshake::NodeHandshakeInfo;
use crate::json_out::{write_bool, write_f64, write_json_str, write_key, write_u64};
use crate::router::{HttpMethod, MethodMask, RouteDef};
use crate::sax::{ArenaValue, DocArenaPool, parse_document_dedup};
use crate::server::{
    FullBytesBody, HttpRequestContext, MatchedRoute, OwnedPathParam, json_response,
};

type Resp = Response<FullBytesBody>;

static NEXT_MODEL_SEQ: AtomicU64 = AtomicU64::new(1);

static CLEAR_CACHE_ROUTE: RouteDef = RouteDef {
    id: u16::MAX,
    method: HttpMethod::Post,
    path_template: "/_plugins/_knn/clear_cache/{index}",
    namespace: "knn",
    operation_id: "knn.clear_cache.0",
    operation_group: "knn.clear_cache",
    tier: 3,
    param_names: &["index"],
};

/// Registered k-NN model metadata returned by `_plugins/_knn/models/*` endpoints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KnnModelRecord {
    /// Unique model identifier.
    pub model_id: String,
    /// Model lifecycle state (`"created"`, `"training"`, `"failed"`).
    pub state: String,
    /// Optional human-readable description.
    pub description: String,
    /// Distance space type (`"l2"`, `"cosinesimil"`, `"innerproduct"`, etc.).
    pub space_type: String,
    /// Vector dimension.
    pub dimension: u32,
    /// Method / encoder algorithm (`"ivf"`, `"pq"`, `"rabitq"`, `"hnsw"`).
    pub method_name: String,
    /// Underlying engine (`"quorix"`, `"faiss"`, `"lucene"`, `"nmslib"`).
    pub engine: String,
    /// Training index name.
    pub training_index: String,
    /// Training vector field name.
    pub training_field: String,
    /// Creation timestamp (epoch milliseconds).
    pub timestamp_ms: u64,
    /// Optional serialized model size in bytes.
    pub model_blob_size_in_bytes: u64,
}

fn now_epoch_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn ok_json(status: StatusCode, bytes: Vec<u8>) -> Resp {
    json_response(status, Bytes::from(bytes))
}

async fn blocking<T, Fun>(f: Fun) -> QuorixResult<T>
where
    T: Send + 'static,
    Fun: FnOnce() -> QuorixResult<T> + Send + 'static,
{
    match tokio::task::spawn_blocking(f).await {
        Ok(res) => res,
        Err(err) => Err(QuorixError::Internal {
            reason: format!("k-NN engine task failed: {err}"),
            caused_by: None,
        }),
    }
}

/// Matches the extra `POST /_plugins/_knn/clear_cache/{index}` route which is not listed in the
/// pinned OpenAPI route table.
#[must_use]
pub fn match_knn_extra_route(method: HttpMethod, path: &str) -> Option<MatchedRoute> {
    if method != HttpMethod::Post {
        return None;
    }
    let rest = path.strip_prefix("/_plugins/_knn/clear_cache/")?;
    if rest.is_empty() || rest.contains('/') {
        return None;
    }
    Some(MatchedRoute {
        route: &CLEAR_CACHE_ROUTE,
        params: vec![OwnedPathParam {
            name: "index",
            value: rest.to_owned(),
        }],
        allowed_methods: MethodMask::from_bits(HttpMethod::Post.bit()),
        is_cors_preflight: false,
        is_implicit_head: false,
    })
}

/// Validates a single `index.knn*` setting update (key without the leading `"index."` prefix).
pub fn validate_knn_index_setting(short_key: &str, value: &str) -> QuorixResult<()> {
    match short_key {
        "knn" => {
            value
                .trim()
                .parse::<bool>()
                .map_err(|_| QuorixError::IllegalArgument {
                    reason: format!("failed to parse value [{value}] as boolean for [index.knn]"),
                })?;
        }
        "knn.algo_param.ef_search" => {
            let n = value
                .trim()
                .parse::<u32>()
                .map_err(|_| QuorixError::IllegalArgument {
                    reason: format!(
                        "Failed to parse value [{value}] for setting [index.knn.algo_param.ef_search]"
                    ),
                })?;
            if n < 2 {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "Failed to parse value [{value}] for setting [index.knn.algo_param.ef_search] must be >= 2"
                    ),
                });
            }
        }
        _ => {}
    }
    Ok(())
}

/// Extracts and validates `index.knn` and `index.knn.algo_param.ef_search` from a create-index
/// JSON body using zero-DOM streaming SAX parsing.
pub fn extract_knn_index_settings(
    body: &[u8],
    extra: &mut BTreeMap<String, String>,
) -> QuorixResult<()> {
    let trimmed = body.trim_ascii();
    if trimmed.is_empty() {
        return Ok(());
    }
    let mut pool = DocArenaPool::new();
    let doc = parse_document_dedup(trimmed, &mut pool)?;
    let Some(settings_val) = doc.root.get("settings") else {
        return Ok(());
    };
    let ArenaValue::Object(settings_obj) = settings_val else {
        return Ok(());
    };
    collect_knn_settings("", settings_obj, extra)?;
    Ok(())
}

fn collect_knn_settings(
    prefix: &str,
    obj: &crate::sax::DedupObject<'_>,
    out: &mut BTreeMap<String, String>,
) -> QuorixResult<()> {
    for field in obj.iter() {
        let full = if prefix.is_empty() {
            field.key.to_owned()
        } else {
            format!("{prefix}.{}", field.key)
        };
        let short = full.strip_prefix("index.").unwrap_or(&full);
        match &field.value {
            ArenaValue::Object(child) => {
                collect_knn_settings(&full, child, out)?;
            }
            ArenaValue::Bool(b) => {
                if short == "knn" || short.starts_with("knn.") {
                    let s = if *b { "true" } else { "false" };
                    validate_knn_index_setting(short, s)?;
                    out.insert(short.to_owned(), s.to_owned());
                }
            }
            ArenaValue::Number(num) => {
                if short == "knn" || short.starts_with("knn.") {
                    let s = num.as_raw_str().to_owned();
                    validate_knn_index_setting(short, &s)?;
                    out.insert(short.to_owned(), s);
                }
            }
            ArenaValue::Str(s) => {
                if short == "knn" || short.starts_with("knn.") {
                    validate_knn_index_setting(short, s)?;
                    out.insert(short.to_owned(), (*s).to_owned());
                }
            }
            ArenaValue::Null | ArenaValue::Array(_) => {}
        }
    }
    Ok(())
}

/// Dispatches all 14 OpenAPI `knn.*` operations plus `POST /_plugins/_knn/clear_cache/{index}`.
pub async fn dispatch_knn(
    engine: &Arc<SingleNodeEngine>,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    match ctx.matched.route.operation_group {
        "knn.stats" => Some(op_stats(engine, info, ctx).await),
        "knn.warmup" => Some(op_warmup(engine, ctx).await),
        "knn.clear_cache" => Some(op_clear_cache(engine, ctx).await),
        "knn.train_model" => Some(op_train_model(engine, ctx)),
        "knn.get_model" => Some(op_get_model(engine, ctx)),
        "knn.delete_model" => Some(op_delete_model(engine, ctx)),
        "knn.search_models" => Some(op_search_models(engine, ctx)),
        _ => None,
    }
}

fn parse_stat_filter(raw: Option<&str>) -> Option<BTreeSet<String>> {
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

fn want_stat(filter: Option<&BTreeSet<String>>, name: &str) -> bool {
    filter.is_none_or(|f| f.contains(name))
}

fn write_stat_entry(
    out: &mut Vec<u8>,
    first: &mut bool,
    key: &str,
    write_val: impl FnOnce(&mut Vec<u8>),
) {
    if !*first {
        out.push(b',');
    }
    *first = false;
    write_key(out, key);
    write_val(out);
}

fn write_knn_node_stats(
    out: &mut Vec<u8>,
    stats: &KnnCacheStats,
    model_index_status: &str,
    filter: Option<&BTreeSet<String>>,
) {
    out.push(b'{');
    let mut first = true;
    if want_stat(filter, "graph_memory_usage") {
        write_stat_entry(out, &mut first, "graph_memory_usage", |o| {
            write_u64(o, stats.graph_memory_usage_kb());
        });
    }
    if want_stat(filter, "graph_memory_usage_bytes") {
        write_stat_entry(out, &mut first, "graph_memory_usage_bytes", |o| {
            write_u64(o, stats.graph_memory_usage_bytes);
        });
    }
    if want_stat(filter, "graph_memory_usage_percentage") {
        write_stat_entry(out, &mut first, "graph_memory_usage_percentage", |o| {
            write_f64(o, stats.graph_memory_usage_percentage);
        });
    }
    if want_stat(filter, "cache_capacity_reached") {
        write_stat_entry(out, &mut first, "cache_capacity_reached", |o| {
            write_bool(o, stats.cache_capacity_reached);
        });
    }
    if want_stat(filter, "eviction_count") {
        write_stat_entry(out, &mut first, "eviction_count", |o| {
            write_u64(o, stats.eviction_count);
        });
    }
    if want_stat(filter, "hit_count") {
        write_stat_entry(out, &mut first, "hit_count", |o| {
            write_u64(o, stats.hit_count);
        });
    }
    if want_stat(filter, "miss_count") {
        write_stat_entry(out, &mut first, "miss_count", |o| {
            write_u64(o, stats.miss_count);
        });
    }
    if want_stat(filter, "load_success_count") {
        write_stat_entry(out, &mut first, "load_success_count", |o| {
            write_u64(o, stats.load_success_count);
        });
    }
    if want_stat(filter, "load_exception_count") {
        write_stat_entry(out, &mut first, "load_exception_count", |o| {
            write_u64(o, stats.load_exception_count);
        });
    }
    if want_stat(filter, "total_load_time") {
        write_stat_entry(out, &mut first, "total_load_time", |o| {
            write_u64(o, stats.total_load_time_ns);
        });
    }
    if want_stat(filter, "graph_index_requests") {
        write_stat_entry(out, &mut first, "graph_index_requests", |o| {
            write_u64(o, stats.graph_index_requests);
        });
    }
    if want_stat(filter, "graph_query_requests") {
        write_stat_entry(out, &mut first, "graph_query_requests", |o| {
            write_u64(o, stats.graph_query_requests);
        });
    }
    if want_stat(filter, "knn_query_requests") {
        write_stat_entry(out, &mut first, "knn_query_requests", |o| {
            write_u64(o, stats.knn_query_requests);
        });
    }
    if want_stat(filter, "indices_in_cache") {
        write_stat_entry(out, &mut first, "indices_in_cache", |o| {
            o.push(b'{');
            let mut idx_first = true;
            for (index, ist) in &stats.indices_in_cache {
                if !idx_first {
                    o.push(b',');
                }
                idx_first = false;
                write_key(o, index);
                o.push(b'{');
                write_key(o, "graph_memory_usage");
                write_u64(o, ist.graph_memory_usage_bytes / 1024);
                o.push(b',');
                write_key(o, "graph_memory_usage_bytes");
                write_u64(o, ist.graph_memory_usage_bytes);
                o.push(b',');
                write_key(o, "graph_memory_usage_percentage");
                write_f64(o, ist.graph_memory_usage_percentage);
                o.push(b',');
                write_key(o, "graph_count");
                write_u64(o, ist.graph_count);
                o.push(b'}');
            }
            o.push(b'}');
        });
    }
    if want_stat(filter, "circuit_breaker_triggered") {
        write_stat_entry(out, &mut first, "circuit_breaker_triggered", |o| {
            write_bool(o, stats.circuit_breaker_triggered);
        });
    }
    if want_stat(filter, "circuit_breaker_enabled") {
        write_stat_entry(out, &mut first, "circuit_breaker_enabled", |o| {
            write_bool(o, stats.circuit_breaker_enabled);
        });
    }
    if want_stat(filter, "circuit_breaker_triggered_count") {
        write_stat_entry(out, &mut first, "circuit_breaker_triggered_count", |o| {
            write_u64(o, stats.circuit_breaker_triggered_count);
        });
    }
    if want_stat(filter, "model_index_status") {
        write_stat_entry(out, &mut first, "model_index_status", |o| {
            write_json_str(o, model_index_status);
        });
    }
    if want_stat(filter, "hnsw_graph_bytes") {
        write_stat_entry(out, &mut first, "hnsw_graph_bytes", |o| {
            write_u64(o, stats.hnsw_graph_bytes);
        });
    }
    if want_stat(filter, "rabitq_code_bytes") {
        write_stat_entry(out, &mut first, "rabitq_code_bytes", |o| {
            write_u64(o, stats.rabitq_code_bytes);
        });
    }
    if want_stat(filter, "soa_factor_bytes") {
        write_stat_entry(out, &mut first, "soa_factor_bytes", |o| {
            write_u64(o, stats.soa_factor_bytes);
        });
    }
    out.push(b'}');
}

async fn op_stats(
    engine: &Arc<SingleNodeEngine>,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let filter = parse_stat_filter(ctx.matched.param("stat"));
    let node_id_param = ctx.matched.param("node_id");
    let mut stats = engine.knn_cache().stats();
    engine.merge_live_vector_stats(&mut stats);
    let model_index_status = if engine.list_knn_models().is_empty() {
        "not_exists"
    } else {
        "exists"
    };
    let clustered = engine.cluster().is_clustered();
    let local_only =
        crate::cat_cluster::is_local_only(engine, ctx) || matches!(node_id_param, Some("_local"));
    if clustered && !local_only {
        let view = crate::cluster_view::ClusterView::of(engine);
        let nodes = view.resolve_nodes(node_id_param);
        let remote_path = match ctx.matched.param("stat") {
            Some(stat) => format!("/_plugins/_knn/_local/stats/{stat}"),
            None => "/_plugins/_knn/_local/stats".to_owned(),
        };
        let answers =
            crate::nodes_report::collect(engine, ctx, &view, &nodes, &remote_path, true, |_node| {
                let mut entry = Vec::with_capacity(256);
                write_knn_node_stats(&mut entry, &stats, model_index_status, filter.as_ref());
                entry
            })
            .await;
        let cb_triggered = answers.entries.iter().any(|(_, body)| {
            serde_json::from_slice::<serde_json::Value>(body)
                .ok()
                .and_then(|v| v.get("circuit_breaker_triggered")?.as_bool())
                .unwrap_or(false)
        });
        let mut out = Vec::with_capacity(512);
        out.push(b'{');
        crate::node_fanout::write_nodes_header(&mut out, answers.total, &answers.failures);
        out.extend_from_slice(b",\"cluster_name\":");
        write_json_str(&mut out, &info.cluster_name);
        if want_stat(filter.as_ref(), "circuit_breaker_triggered") {
            out.push(b',');
            write_key(&mut out, "circuit_breaker_triggered");
            write_bool(&mut out, cb_triggered);
        }
        if want_stat(filter.as_ref(), "model_index_status") {
            out.push(b',');
            write_key(&mut out, "model_index_status");
            write_json_str(&mut out, model_index_status);
        }
        out.extend_from_slice(b",\"nodes\":{");
        for (i, (id, body)) in answers.entries.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            write_key(&mut out, id.as_str());
            out.extend_from_slice(body);
        }
        out.extend_from_slice(b"}}");
        return Ok(ok_json(StatusCode::OK, out));
    }

    let local_node = engine.local_node();
    let local_node_id = if clustered {
        local_node.id.as_str()
    } else {
        info.name.as_str()
    };
    let include_local = match node_id_param {
        None | Some("_all") | Some("_local") => true,
        Some(list) => list
            .split(',')
            .map(str::trim)
            .any(|id| id == "_all" || id == "_local" || id == local_node_id),
    };

    let mut out = Vec::with_capacity(512);
    out.extend_from_slice(b"{\"_nodes\":{\"total\":");
    write_u64(&mut out, u64::from(include_local));
    out.extend_from_slice(b",\"successful\":");
    write_u64(&mut out, u64::from(include_local));
    out.extend_from_slice(b",\"failed\":0},\"cluster_name\":");
    write_json_str(&mut out, &info.cluster_name);
    if want_stat(filter.as_ref(), "circuit_breaker_triggered") {
        out.push(b',');
        write_key(&mut out, "circuit_breaker_triggered");
        write_bool(&mut out, stats.circuit_breaker_triggered);
    }
    if want_stat(filter.as_ref(), "model_index_status") {
        out.push(b',');
        write_key(&mut out, "model_index_status");
        write_json_str(&mut out, model_index_status);
    }
    out.extend_from_slice(b",\"nodes\":{");
    if include_local {
        write_key(&mut out, local_node_id);
        write_knn_node_stats(&mut out, &stats, model_index_status, filter.as_ref());
    }
    out.extend_from_slice(b"}}");
    Ok(ok_json(StatusCode::OK, out))
}

fn write_shards_response(total: u64, successful: u64, failed: u64) -> Resp {
    let mut out = Vec::with_capacity(64);
    out.extend_from_slice(b"{\"_shards\":{\"total\":");
    write_u64(&mut out, total);
    out.extend_from_slice(b",\"successful\":");
    write_u64(&mut out, successful);
    out.extend_from_slice(b",\"failed\":");
    write_u64(&mut out, failed);
    out.extend_from_slice(b"}}");
    ok_json(StatusCode::OK, out)
}

async fn op_warmup(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let engine = Arc::clone(engine);
    let sec = ctx.security_context.clone();
    let (total, successful, failed) =
        blocking(move || engine.warmup_knn_indices(expr.as_deref(), &sec)).await?;
    Ok(write_shards_response(total, successful, failed))
}

async fn op_clear_cache(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let expr = ctx.matched.param("index").map(str::to_owned);
    let engine = Arc::clone(engine);
    let (total, successful, failed) =
        blocking(move || engine.clear_knn_cache(expr.as_deref())).await?;
    Ok(write_shards_response(total, successful, failed))
}

fn write_model_json(out: &mut Vec<u8>, m: &KnnModelRecord) {
    out.push(b'{');
    write_key(out, "model_id");
    write_json_str(out, &m.model_id);
    out.push(b',');
    write_key(out, "state");
    write_json_str(out, &m.state);
    out.push(b',');
    write_key(out, "timestamp");
    write_u64(out, m.timestamp_ms);
    out.push(b',');
    write_key(out, "description");
    write_json_str(out, &m.description);
    out.push(b',');
    write_key(out, "space_type");
    write_json_str(out, &m.space_type);
    out.push(b',');
    write_key(out, "dimension");
    write_u64(out, u64::from(m.dimension));
    out.push(b',');
    write_key(out, "method");
    out.push(b'{');
    write_key(out, "name");
    write_json_str(out, &m.method_name);
    out.push(b',');
    write_key(out, "engine");
    write_json_str(out, &m.engine);
    out.push(b'}');
    out.push(b',');
    write_key(out, "training_index");
    write_json_str(out, &m.training_index);
    out.push(b',');
    write_key(out, "training_field");
    write_json_str(out, &m.training_field);
    out.push(b',');
    write_key(out, "model_blob_size_in_bytes");
    write_u64(out, m.model_blob_size_in_bytes);
    out.push(b'}');
}

fn parse_train_request(model_id: String, body: &[u8]) -> QuorixResult<KnnModelRecord> {
    let trimmed = body.trim_ascii();
    let mut description = String::new();
    let mut space_type = "l2".to_owned();
    let mut dimension = 0u32;
    let mut method_name = "ivf".to_owned();
    let mut engine = "quorix".to_owned();
    let mut training_index = String::new();
    let mut training_field = String::new();

    if !trimmed.is_empty() {
        let mut pool = DocArenaPool::new();
        let doc = parse_document_dedup(trimmed, &mut pool)?;
        for field in doc.root.iter() {
            match (field.key, &field.value) {
                ("description", ArenaValue::Str(s)) => description = (*s).to_owned(),
                ("space_type", ArenaValue::Str(s)) => space_type = (*s).to_owned(),
                ("training_index", ArenaValue::Str(s)) => training_index = (*s).to_owned(),
                ("training_field", ArenaValue::Str(s)) => training_field = (*s).to_owned(),
                ("dimension", ArenaValue::Number(n)) => {
                    dimension = n.as_raw_str().parse::<u32>().map_err(|_| {
                        QuorixError::IllegalArgument {
                            reason: format!("invalid dimension [{}]", n.as_raw_str()),
                        }
                    })?;
                }
                ("method", ArenaValue::Object(mobj)) => {
                    for mf in mobj.iter() {
                        match (mf.key, &mf.value) {
                            ("name", ArenaValue::Str(s)) => method_name = (*s).to_owned(),
                            ("engine", ArenaValue::Str(s)) => engine = (*s).to_owned(),
                            ("space_type", ArenaValue::Str(s)) => {
                                space_type = (*s).to_owned();
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if dimension == 0 {
        return Err(QuorixError::IllegalArgument {
            reason: "dimension must be a positive integer".to_owned(),
        });
    }

    Ok(KnnModelRecord {
        model_id,
        state: "created".to_owned(),
        description,
        space_type,
        dimension,
        method_name,
        engine,
        training_index,
        training_field,
        timestamp_ms: now_epoch_millis(),
        model_blob_size_in_bytes: u64::from(dimension).saturating_mul(16),
    })
}

fn op_train_model(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let model_id = match ctx.matched.param("model_id") {
        Some(id) if !id.trim().is_empty() => id.to_owned(),
        _ => {
            let seq = NEXT_MODEL_SEQ.fetch_add(1, Ordering::Relaxed);
            format!("knn-model-{seq}")
        }
    };
    let model = parse_train_request(model_id.clone(), &ctx.effective_body)?;
    engine.register_knn_model(model)?;
    let mut out = Vec::with_capacity(64);
    out.push(b'{');
    write_key(&mut out, "model_id");
    write_json_str(&mut out, &model_id);
    out.push(b'}');
    Ok(ok_json(StatusCode::OK, out))
}

fn op_get_model(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let model_id = ctx
        .matched
        .param("model_id")
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "missing model_id path parameter".to_owned(),
        })?;
    let model = engine.get_knn_model(model_id)?;
    let mut out = Vec::with_capacity(256);
    write_model_json(&mut out, &model);
    Ok(ok_json(StatusCode::OK, out))
}

fn op_delete_model(engine: &Arc<SingleNodeEngine>, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let model_id = ctx
        .matched
        .param("model_id")
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "missing model_id path parameter".to_owned(),
        })?;
    engine.delete_knn_model(model_id)?;
    let mut out = Vec::with_capacity(64);
    out.push(b'{');
    write_key(&mut out, "model_id");
    write_json_str(&mut out, model_id);
    out.push(b',');
    write_key(&mut out, "result");
    write_json_str(&mut out, "deleted");
    out.push(b'}');
    Ok(ok_json(StatusCode::OK, out))
}

fn extract_model_search_filters(body: &[u8]) -> QuorixResult<(Option<String>, usize, usize)> {
    let mut state_filter: Option<String> = None;
    let mut from = 0usize;
    let mut size = 100usize;
    let trimmed = body.trim_ascii();
    if trimmed.is_empty() {
        return Ok((state_filter, from, size));
    }
    let mut pool = DocArenaPool::new();
    let doc = parse_document_dedup(trimmed, &mut pool)?;
    for field in doc.root.iter() {
        match (field.key, &field.value) {
            ("from", ArenaValue::Number(n)) => {
                if let Ok(v) = n.as_raw_str().parse::<usize>() {
                    from = v;
                }
            }
            ("size", ArenaValue::Number(n)) => {
                if let Ok(v) = n.as_raw_str().parse::<usize>() {
                    size = v;
                }
            }
            ("query", ArenaValue::Object(qobj)) => {
                if let Some(ArenaValue::Object(tobj)) = qobj.get("term")
                    && let Some(val) = tobj.get("state")
                {
                    match val {
                        ArenaValue::Str(s) => state_filter = Some((*s).to_owned()),
                        ArenaValue::Object(sobj) => {
                            if let Some(ArenaValue::Str(s)) = sobj.get("value") {
                                state_filter = Some((*s).to_owned());
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    Ok((state_filter, from, size))
}

fn op_search_models(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let (state_filter, from, size) = extract_model_search_filters(&ctx.effective_body)?;
    let all: Vec<KnnModelRecord> = engine
        .list_knn_models()
        .into_iter()
        .filter(|m| state_filter.as_deref().is_none_or(|s| m.state == s))
        .collect();
    let total = all.len() as u64;
    let page: Vec<&KnnModelRecord> = all.iter().skip(from).take(size).collect();

    let mut out = Vec::with_capacity(256 + page.len() * 128);
    out.extend_from_slice(
        b"{\"took\":0,\"timed_out\":false,\"_shards\":{\"total\":1,\"successful\":1,\"failed\":0},\"hits\":{\"total\":{\"value\":",
    );
    write_u64(&mut out, total);
    out.extend_from_slice(b",\"relation\":\"eq\"},\"max_score\":1.0,\"hits\":[");
    for (i, m) in page.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.extend_from_slice(b"{\"_index\":\".plugins-ml-models\",\"_id\":");
        write_json_str(&mut out, &m.model_id);
        out.extend_from_slice(b",\"_score\":1.0,\"_source\":");
        write_model_json(&mut out, m);
        out.push(b'}');
    }
    out.extend_from_slice(b"]}}");
    Ok(ok_json(StatusCode::OK, out))
}
