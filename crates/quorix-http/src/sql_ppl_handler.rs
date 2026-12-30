//! HTTP handlers for OpenSearch SQL (`12` ops), PPL (`8` ops), and query datasources (`5` ops)
//! with `jdbc`, `json`, `csv` (formula-sanitized by default), `raw`, and `yaml` serializers.
//!
//! Routes are bridged to [`quorix_plugins::quorix_sql_ppl`] (keeping the workspace DAG strictly
//! acyclic without a direct `quorix-http -> quorix-sql-ppl` edge).

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;

use hyper::body::Bytes;
use hyper::header::CONTENT_TYPE;
use hyper::{Response, StatusCode};
use quorix_common::{CancellationToken, QuorixError, QuorixResult};
use quorix_plugins::quorix_sql_ppl::{
    DatasourceRecord, LocalIndexMember, LogicalPlan, OutputFormat, PplExecutor, PplLogicalPlan,
    QuorixSqlExecutor, QuorixTableProvider, annotate_explain_sources, collect_ppl_doc_value_fields,
    collect_ppl_tables, collect_sql_doc_value_fields, collect_sql_multi_value_fields,
    collect_sql_tables, explain_ppl_plan, explain_sql_plan, extract_quorix_error, parse_and_lower,
    parse_and_lower_ppl, plan_mentions_index_col_ppl, plan_mentions_index_col_sql,
    serialize_batches, serialize_batches_ppl, substitute_sql_parameters,
};
use serde_json::{Value, json};

use crate::engine::SingleNodeEngine;
use crate::router::{HttpMethod, MethodMask, RouteDef};
use crate::server::{FullBytesBody, HttpRequestContext, MatchedRoute, OwnedPathParam};

type Resp = Response<FullBytesBody>;

/// Total canonical route count covered by this handler (`12` SQL + `8` PPL + `5` datasources).
pub const SQL_PPL_QUERY_ROUTE_COUNT: usize = 25;

// Extra route definitions not present in the generated OpenAPI `OPENAPI_ROUTES` table.
static SQL_CLOSE_UNDERSCORE_ROUTE: RouteDef = RouteDef {
    id: 9001,
    method: HttpMethod::Post,
    path_template: "/_plugins/_sql/_close",
    namespace: "sql",
    operation_id: "sql.close_underscore.0",
    operation_group: "sql.close",
    tier: 5,
    param_names: &[],
};
static SQL_SETTINGS_ROUTE: RouteDef = RouteDef {
    id: 9002,
    method: HttpMethod::Put,
    path_template: "/_plugins/_sql/settings",
    namespace: "sql",
    operation_id: "sql.settings.0",
    operation_group: "sql.settings",
    tier: 5,
    param_names: &[],
};
static OD_SQL_QUERY_ROUTE: RouteDef = RouteDef {
    id: 9003,
    method: HttpMethod::Post,
    path_template: "/_opendistro/_sql",
    namespace: "sql",
    operation_id: "sql.opendistro_query.0",
    operation_group: "sql.query",
    tier: 5,
    param_names: &[],
};
static OD_SQL_EXPLAIN_ROUTE: RouteDef = RouteDef {
    id: 9004,
    method: HttpMethod::Post,
    path_template: "/_opendistro/_sql/_explain",
    namespace: "sql",
    operation_id: "sql.opendistro_explain.0",
    operation_group: "sql.explain",
    tier: 5,
    param_names: &[],
};
static OD_SQL_CLOSE_ROUTE: RouteDef = RouteDef {
    id: 9005,
    method: HttpMethod::Post,
    path_template: "/_opendistro/_sql/_close",
    namespace: "sql",
    operation_id: "sql.opendistro_close.0",
    operation_group: "sql.close",
    tier: 5,
    param_names: &[],
};
static OD_SQL_GET_STATS_ROUTE: RouteDef = RouteDef {
    id: 9006,
    method: HttpMethod::Get,
    path_template: "/_opendistro/_sql/stats",
    namespace: "sql",
    operation_id: "sql.opendistro_get_stats.0",
    operation_group: "sql.get_stats",
    tier: 5,
    param_names: &[],
};
static OD_SQL_POST_STATS_ROUTE: RouteDef = RouteDef {
    id: 9007,
    method: HttpMethod::Post,
    path_template: "/_opendistro/_sql/stats",
    namespace: "sql",
    operation_id: "sql.opendistro_post_stats.0",
    operation_group: "sql.post_stats",
    tier: 5,
    param_names: &[],
};
static OD_SQL_SETTINGS_ROUTE: RouteDef = RouteDef {
    id: 9008,
    method: HttpMethod::Put,
    path_template: "/_opendistro/_sql/settings",
    namespace: "sql",
    operation_id: "sql.opendistro_settings.0",
    operation_group: "sql.settings",
    tier: 5,
    param_names: &[],
};
static PPL_SETTINGS_ROUTE: RouteDef = RouteDef {
    id: 9009,
    method: HttpMethod::Put,
    path_template: "/_plugins/_ppl/settings",
    namespace: "ppl",
    operation_id: "ppl.settings.0",
    operation_group: "ppl.settings",
    tier: 5,
    param_names: &[],
};
static OD_PPL_QUERY_ROUTE: RouteDef = RouteDef {
    id: 9010,
    method: HttpMethod::Post,
    path_template: "/_opendistro/_ppl",
    namespace: "ppl",
    operation_id: "ppl.opendistro_query.0",
    operation_group: "ppl.query",
    tier: 5,
    param_names: &[],
};
static OD_PPL_EXPLAIN_ROUTE: RouteDef = RouteDef {
    id: 9011,
    method: HttpMethod::Post,
    path_template: "/_opendistro/_ppl/_explain",
    namespace: "ppl",
    operation_id: "ppl.opendistro_explain.0",
    operation_group: "ppl.explain",
    tier: 5,
    param_names: &[],
};
static OD_PPL_GET_STATS_ROUTE: RouteDef = RouteDef {
    id: 9012,
    method: HttpMethod::Get,
    path_template: "/_opendistro/_ppl/stats",
    namespace: "ppl",
    operation_id: "ppl.opendistro_get_stats.0",
    operation_group: "ppl.get_stats",
    tier: 5,
    param_names: &[],
};
static OD_PPL_POST_STATS_ROUTE: RouteDef = RouteDef {
    id: 9013,
    method: HttpMethod::Post,
    path_template: "/_opendistro/_ppl/stats",
    namespace: "ppl",
    operation_id: "ppl.opendistro_post_stats.0",
    operation_group: "ppl.post_stats",
    tier: 5,
    param_names: &[],
};

fn extra_match(route: &'static RouteDef, allowed: MethodMask) -> MatchedRoute {
    MatchedRoute {
        route,
        params: Vec::<OwnedPathParam>::new(),
        allowed_methods: allowed,
        is_cors_preflight: false,
        is_implicit_head: false,
    }
}

/// Matches SQL/PPL extra and legacy `/_opendistro/*` routes absent from `OPENAPI_ROUTES`.
#[must_use]
pub fn match_sql_ppl_extra_route(method: HttpMethod, path: &str) -> Option<MatchedRoute> {
    match (method, path) {
        (HttpMethod::Post, "/_plugins/_sql/_close") => {
            Some(extra_match(&SQL_CLOSE_UNDERSCORE_ROUTE, MethodMask::POST))
        }
        (HttpMethod::Put, "/_plugins/_sql/settings") => {
            Some(extra_match(&SQL_SETTINGS_ROUTE, MethodMask::PUT))
        }
        (HttpMethod::Post, "/_opendistro/_sql") => {
            Some(extra_match(&OD_SQL_QUERY_ROUTE, MethodMask::POST))
        }
        (HttpMethod::Post, "/_opendistro/_sql/_explain") => {
            Some(extra_match(&OD_SQL_EXPLAIN_ROUTE, MethodMask::POST))
        }
        (HttpMethod::Post, "/_opendistro/_sql/_close" | "/_opendistro/_sql/close") => {
            Some(extra_match(&OD_SQL_CLOSE_ROUTE, MethodMask::POST))
        }
        (HttpMethod::Get, "/_opendistro/_sql/stats") => Some(extra_match(
            &OD_SQL_GET_STATS_ROUTE,
            MethodMask::GET | MethodMask::POST,
        )),
        (HttpMethod::Post, "/_opendistro/_sql/stats") => Some(extra_match(
            &OD_SQL_POST_STATS_ROUTE,
            MethodMask::GET | MethodMask::POST,
        )),
        (HttpMethod::Put, "/_opendistro/_sql/settings") => {
            Some(extra_match(&OD_SQL_SETTINGS_ROUTE, MethodMask::PUT))
        }
        (HttpMethod::Put, "/_plugins/_ppl/settings") => {
            Some(extra_match(&PPL_SETTINGS_ROUTE, MethodMask::PUT))
        }
        (HttpMethod::Post, "/_opendistro/_ppl") => {
            Some(extra_match(&OD_PPL_QUERY_ROUTE, MethodMask::POST))
        }
        (HttpMethod::Post, "/_opendistro/_ppl/_explain") => {
            Some(extra_match(&OD_PPL_EXPLAIN_ROUTE, MethodMask::POST))
        }
        (HttpMethod::Get, "/_opendistro/_ppl/stats") => Some(extra_match(
            &OD_PPL_GET_STATS_ROUTE,
            MethodMask::GET | MethodMask::POST,
        )),
        (HttpMethod::Post, "/_opendistro/_ppl/stats") => Some(extra_match(
            &OD_PPL_POST_STATS_ROUTE,
            MethodMask::GET | MethodMask::POST,
        )),
        _ => None,
    }
}

/// Dispatches all 25 SQL, PPL, and query datasource operations.
pub(crate) async fn dispatch_sql_ppl(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    let template = ctx.matched.route.path_template;
    if template == "/_opendistro/_sql"
        || template.starts_with("/_opendistro/_sql/")
        || template == "/_opendistro/_ppl"
        || template.starts_with("/_opendistro/_ppl/")
    {
        let method = ctx.matched.route.method.as_str();
        let reason = format!("no handler found for uri [{template}] and method [{method}]");
        return Some(Ok(json_val_response(
            StatusCode::BAD_REQUEST,
            json!({ "error": reason }),
        )));
    }
    if let Some(step) = crate::sql_remote::SqlStepKind::from_headers(&ctx.headers) {
        return Some(Ok(crate::sql_remote::handle_step(engine, ctx, step).await));
    }
    let result = match ctx.matched.route.operation_group {
        "sql.query" => op_sql_query(engine, ctx).await,
        "sql.explain" => op_sql_explain(engine, ctx),
        "sql.close" => op_sql_close(engine, ctx),
        "sql.get_stats" | "sql.post_stats" => return Some(Ok(op_sql_stats(engine))),
        "sql.settings" => op_settings_update(engine, ctx),
        "ppl.query" => op_ppl_query(engine, ctx).await,
        "ppl.explain" => op_ppl_explain(engine, ctx),
        "ppl.get_stats" | "ppl.post_stats" => return Some(Ok(op_ppl_stats(engine))),
        "ppl.settings" => op_settings_update(engine, ctx),
        "query.datasources_create" => op_datasource_create(engine, ctx),
        "query.datasources_list" => return Some(Ok(op_datasource_list(engine))),
        "query.datasource_retrieve" => op_datasource_get(engine, ctx),
        "query.datasources_update" => op_datasource_update(engine, ctx),
        "query.datasource_delete" => op_datasource_delete(engine, ctx),
        _ => return None,
    };
    let is_sql_ppl = matches!(
        ctx.matched.route.operation_group,
        "sql.query"
            | "sql.explain"
            | "sql.close"
            | "sql.settings"
            | "ppl.query"
            | "ppl.explain"
            | "ppl.settings"
    );
    let is_ppl = ctx.matched.route.operation_group.starts_with("ppl.");
    match result {
        Ok(resp) => Some(Ok(resp)),
        Err(err) if is_sql_ppl => Some(Ok(map_sql_ppl_error_response(&err, is_ppl))),
        Err(err) => Some(Err(err)),
    }
}

fn sql_ppl_error_response(status: StatusCode, error_type: &str, reason: &str) -> Resp {
    json_val_response(
        status,
        json!({
            "error": {
                "type": error_type,
                "reason": reason,
                "details": reason,
            },
            "status": status.as_u16(),
        }),
    )
}

fn map_sql_ppl_error_response(err: &QuorixError, is_ppl: bool) -> Resp {
    match err {
        QuorixError::IndexNotFound { index, .. } => sql_ppl_error_response(
            StatusCode::NOT_FOUND,
            "IndexNotFoundException",
            &format!("no such index [{index}]"),
        ),
        QuorixError::Parsing { reason, .. } => {
            let error_type = if reason.contains("Expected keyword `SELECT`")
                || reason.contains("Query must start with")
            {
                "SQLFeatureNotSupportedException"
            } else {
                "SyntaxCheckException"
            };
            sql_ppl_error_response(StatusCode::BAD_REQUEST, error_type, reason)
        }
        QuorixError::IllegalArgument { reason } => {
            if reason.contains("table '") && reason.contains("' not found") {
                sql_ppl_error_response(StatusCode::NOT_FOUND, "IndexNotFoundException", reason)
            } else if reason.contains("Schema error: No field named")
                || reason.starts_with("SemanticCheckException:")
            {
                let clean = reason
                    .strip_prefix("SemanticCheckException: ")
                    .unwrap_or(reason);
                sql_ppl_error_response(StatusCode::BAD_REQUEST, "SemanticCheckException", clean)
            } else if let Some(clean) = reason.strip_prefix("NumberFormatException: ") {
                sql_ppl_error_response(StatusCode::BAD_REQUEST, "NumberFormatException", clean)
            } else if let Some(clean) = reason.strip_prefix("ExpressionEvaluationException: ") {
                sql_ppl_error_response(
                    StatusCode::BAD_REQUEST,
                    "ExpressionEvaluationException",
                    clean,
                )
            } else if reason.starts_with("SyntaxCheckException:") {
                let error_type = if reason.contains("Expected keyword `SELECT`")
                    || reason.contains("Query must start with")
                {
                    "SQLFeatureNotSupportedException"
                } else {
                    "SyntaxCheckException"
                };
                sql_ppl_error_response(StatusCode::BAD_REQUEST, error_type, reason)
            } else if is_ppl && reason.contains("Missing required field 'query'") {
                sql_ppl_error_response(
                    StatusCode::BAD_REQUEST,
                    "illegal_argument_exception",
                    reason,
                )
            } else {
                sql_ppl_error_response(StatusCode::BAD_REQUEST, "IllegalArgumentException", reason)
            }
        }
        QuorixError::Timeout { .. }
        | QuorixError::TaskCancelled { .. }
        | QuorixError::NoLocalCopy { .. }
        | QuorixError::NoShardAvailable { .. }
        | QuorixError::ServiceUnavailable { .. } => sql_ppl_error_response(
            StatusCode::from_u16(err.to_envelope().status)
                .unwrap_or(StatusCode::SERVICE_UNAVAILABLE),
            err.error_type(),
            &err.to_string(),
        ),
        QuorixError::ResourceNotFound { resource_type, .. }
            if matches!(
                resource_type.as_str(),
                "sql_scan_context" | "search_context"
            ) =>
        {
            sql_ppl_error_response(
                StatusCode::from_u16(err.to_envelope().status).unwrap_or(StatusCode::NOT_FOUND),
                err.error_type(),
                &err.to_string(),
            )
        }
        other => sql_ppl_error_response(
            StatusCode::from_u16(other.to_envelope().status).unwrap_or(StatusCode::BAD_REQUEST),
            "IllegalArgumentException",
            &other.to_string(),
        ),
    }
}

fn typed_response(status: StatusCode, content_type: &str, body: String) -> Resp {
    let mut resp = Response::new(FullBytesBody::from(Bytes::from(body)));
    *resp.status_mut() = status;
    if let Ok(hv) = content_type.parse() {
        resp.headers_mut().insert(CONTENT_TYPE, hv);
    }
    resp
}

fn json_val_response(status: StatusCode, val: Value) -> Resp {
    typed_response(status, "application/json; charset=UTF-8", val.to_string())
}

fn parse_body_json(ctx: &HttpRequestContext) -> QuorixResult<Value> {
    let trimmed = ctx.effective_body.trim_ascii();
    if trimmed.is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_slice(trimmed).map_err(|e| QuorixError::IllegalArgument {
        reason: format!("Invalid JSON request body: {e}"),
    })
}

fn resolve_format(ctx: &HttpRequestContext, body: &Value) -> QuorixResult<OutputFormat> {
    let fmt = ctx
        .query
        .format
        .as_deref()
        .or_else(|| body.get("format").and_then(Value::as_str));
    let sanitize = ctx.query.extra.get("sanitize").map(String::as_str);
    OutputFormat::from_params(fmt, sanitize)
        .map_err(|reason| QuorixError::IllegalArgument { reason })
}

fn resolve_sql_timeout(ctx: &HttpRequestContext) -> std::time::Duration {
    ctx.query
        .extra
        .get("timeout")
        .and_then(|raw| {
            let trimmed = raw.trim().to_ascii_lowercase();
            if let Some(ms) = trimmed.strip_suffix("ms") {
                ms.trim()
                    .parse::<u64>()
                    .ok()
                    .map(std::time::Duration::from_millis)
            } else if let Some(s) = trimmed.strip_suffix('s') {
                s.trim()
                    .parse::<u64>()
                    .ok()
                    .map(std::time::Duration::from_secs)
            } else if let Some(m) = trimmed.strip_suffix('m') {
                m.trim()
                    .parse::<u64>()
                    .ok()
                    .map(|v| std::time::Duration::from_secs(v.saturating_mul(60)))
            } else if let Some(h) = trimmed.strip_suffix('h') {
                h.trim()
                    .parse::<u64>()
                    .ok()
                    .map(|v| std::time::Duration::from_secs(v.saturating_mul(3600)))
            } else {
                trimmed
                    .parse::<u64>()
                    .ok()
                    .map(std::time::Duration::from_secs)
            }
        })
        .filter(|d| !d.is_zero())
        .unwrap_or(crate::sql_remote::DEFAULT_SQL_TIMEOUT)
}

fn extend_mapping_multi_value_fields(
    engine: &SingleNodeEngine,
    tables: &[crate::sql_remote::ResolvedSqlTable],
    doc_value_fields: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    fn walk(
        parent: &str,
        fields: &std::collections::BTreeMap<String, quorix_common::metadata::FieldMapping>,
        doc_value_fields: &BTreeSet<String>,
        out: &mut BTreeSet<String>,
    ) {
        for (name, mapping) in fields {
            let path = if parent.is_empty() {
                name.clone()
            } else {
                format!("{parent}.{name}")
            };
            if !mapping.sub_fields.is_empty() {
                walk(&path, &mapping.sub_fields, doc_value_fields, out);
            }
            if mapping.multi_valued
                && matches!(
                    mapping.field_type,
                    quorix_common::metadata::FieldType::Keyword
                        | quorix_common::metadata::FieldType::ConstantKeyword
                        | quorix_common::metadata::FieldType::Ip
                )
                && !doc_value_fields.contains(&path)
            {
                out.insert(path);
            }
        }
    }
    let state = engine.store.current_state();
    for table in tables {
        for idx in &table.resolved.indices {
            if let Some(meta) = state.index_by_name(idx) {
                walk("", &meta.mapping.fields, doc_value_fields, out);
            }
        }
    }
}

fn collect_ppl_scan_mv(plan: &PplLogicalPlan, out: &mut BTreeSet<String>) {
    match plan {
        PplLogicalPlan::Scan {
            multi_value_fields, ..
        } => out.extend(multi_value_fields.iter().cloned()),
        PplLogicalPlan::Join { left, right, .. } | PplLogicalPlan::Append { left, right } => {
            collect_ppl_scan_mv(left, out);
            collect_ppl_scan_mv(right, out);
        }
        PplLogicalPlan::Lookup { input, .. }
        | PplLogicalPlan::Filter { input, .. }
        | PplLogicalPlan::Project { input, .. }
        | PplLogicalPlan::Rename { input, .. }
        | PplLogicalPlan::Eval { input, .. }
        | PplLogicalPlan::Stats { input, .. }
        | PplLogicalPlan::EventStats { input, .. }
        | PplLogicalPlan::StreamStats { input, .. }
        | PplLogicalPlan::Sort { input, .. }
        | PplLogicalPlan::Head { input, .. }
        | PplLogicalPlan::Top { input, .. }
        | PplLogicalPlan::Rare { input, .. }
        | PplLogicalPlan::Dedup { input, .. }
        | PplLogicalPlan::FillNull { input, .. }
        | PplLogicalPlan::Parse { input, .. }
        | PplLogicalPlan::Grok { input, .. }
        | PplLogicalPlan::Rex { input, .. }
        | PplLogicalPlan::Patterns { input, .. }
        | PplLogicalPlan::Spath { input, .. }
        | PplLogicalPlan::MvExpand { input, .. } => collect_ppl_scan_mv(input, out),
        PplLogicalPlan::Explain { plan } => collect_ppl_scan_mv(plan, out),
        PplLogicalPlan::Describe { .. } => {}
    }
}

async fn op_sql_query(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let started = Instant::now();
    let settings = engine.sql_ppl_service.settings();
    if !settings.sql_enabled {
        engine
            .sql_ppl_service
            .sql_stats
            .record(started.elapsed(), false);
        return Err(QuorixError::IllegalArgument {
            reason: "SQL plugin is disabled (plugins.sql.enabled=false)".to_owned(),
        });
    }

    let body = parse_body_json(ctx)?;
    let format = resolve_format(ctx, &body)?;

    // Cursor continuation path: {"cursor": "..."}
    if let Some(cursor_id) = body.get("cursor").and_then(Value::as_str) {
        match engine
            .sql_ppl_service
            .cursors
            .fetch_next(cursor_id, &ctx.security_context)
        {
            Ok((batches, next_cursor, _total)) => {
                engine
                    .sql_ppl_service
                    .sql_stats
                    .record(started.elapsed(), true);
                let page_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
                let (ct, payload) =
                    serialize_batches(&batches, format, page_rows, next_cursor.as_deref());
                return Ok(typed_response(StatusCode::OK, &ct, payload));
            }
            Err(err) => {
                engine
                    .sql_ppl_service
                    .sql_stats
                    .record(started.elapsed(), false);
                return Err(QuorixError::IllegalArgument {
                    reason: err.to_string(),
                });
            }
        }
    }

    let Some(query) = body.get("query").and_then(Value::as_str) else {
        engine
            .sql_ppl_service
            .sql_stats
            .record(started.elapsed(), false);
        return Err(QuorixError::IllegalArgument {
            reason: "Missing required field 'query' or 'cursor'".to_owned(),
        });
    };
    let query = if let Some(params) = body.get("parameters").and_then(Value::as_array) {
        substitute_sql_parameters(query, params)?
    } else {
        query.to_owned()
    };

    let fetch_size = body
        .get("fetch_size")
        .and_then(Value::as_u64)
        .map_or(0usize, |v| v as usize);

    let plan = match parse_and_lower(&query) {
        Ok(p) => p,
        Err(e) => {
            engine
                .sql_ppl_service
                .sql_stats
                .record(started.elapsed(), false);
            return Err(QuorixError::IllegalArgument {
                reason: e.to_string(),
            });
        }
    };
    let mut mv_fields: BTreeSet<String> = collect_sql_multi_value_fields(&plan);
    let sql_dv_fields: BTreeSet<String> = collect_sql_doc_value_fields(&plan);

    let (filter_bytes, filter_query) = if let Some(filter_val) = body.get("filter") {
        let bytes = serde_json::to_vec(filter_val).map_err(|e| QuorixError::IllegalArgument {
            reason: format!("Invalid SQL filter DSL: {e}"),
        })?;
        let parsed = quorix_query::parse_query_dsl_bytes(&bytes)?;
        (Some(bytes), Some(parsed))
    } else {
        (None, None)
    };

    let referenced_tables = collect_sql_tables(&plan);
    let show_tables = matches!(plan, LogicalPlan::ShowTables { .. });
    let describe_all = matches!(
        &plan,
        LogicalPlan::DescribeTables { pattern, .. }
            if pattern.as_ref().is_none_or(|p| p.contains('%'))
    );
    let expose_index_col = !show_tables && !describe_all && plan_mentions_index_col_sql(&plan);
    let executor = QuorixSqlExecutor::new();

    let batches = if show_tables {
        for name in crate::sql_remote::list_searchable_index_names(engine, &ctx.security_context) {
            executor
                .register_index(
                    &name,
                    Vec::new(),
                    ctx.security_context.clone(),
                    BTreeSet::new(),
                )
                .map_err(|e| QuorixError::IllegalArgument {
                    reason: e.to_string(),
                })?;
        }
        executor
            .execute_sql(&query)
            .await
            .map_err(|e| QuorixError::IllegalArgument {
                reason: e.to_string(),
            })?
    } else {
        let resolved_tables = if describe_all {
            crate::sql_remote::resolve_all_describe_tables(engine, &ctx.security_context)?
        } else {
            crate::sql_remote::resolve_sql_tables(
                engine,
                &referenced_tables,
                &ctx.security_context,
            )?
        };
        let any_remote = resolved_tables.iter().any(|t| t.remote);
        extend_mapping_multi_value_fields(engine, &resolved_tables, &sql_dv_fields, &mut mv_fields);
        let cancel = CancellationToken::with_timeout(resolve_sql_timeout(ctx));
        let task_guard = if any_remote {
            let mut spec = quorix_search::TaskSpec::new("indices:data/read/sql")
                .with_cancel_token(cancel.clone());
            spec.target_indices = resolved_tables
                .iter()
                .flat_map(|t| t.resolved.indices.iter().cloned())
                .collect();
            Some(crate::by_query::registry().register(spec, &ctx.security_context))
        } else {
            None
        };
        let token = task_guard.as_ref().map_or(cancel, |g| g.token().clone());
        let mut active_scans = crate::sql_remote::ActiveRemoteScans::new(token.clone());

        let reg_outcome: QuorixResult<()> = async {
            for table in &resolved_tables {
                if table.remote {
                    let source = crate::sql_remote::ClusterUnitSource::open_with_schema(
                        Arc::clone(engine),
                        table.name.clone(),
                        table.units.clone(),
                        ctx.security_context.clone(),
                        mv_fields.clone(),
                        expose_index_col,
                        &ctx.headers,
                        token.clone(),
                    )
                    .await?;
                    active_scans.register(Arc::clone(&source));
                    executor
                        .register_remote_table(
                            &table.name,
                            source,
                            filter_query.clone(),
                            filter_bytes.clone(),
                        )
                        .map_err(|e| QuorixError::IllegalArgument {
                            reason: e.to_string(),
                        })?;
                } else if table.resolved.indices.len() == 1
                    && !table.resolved.has_any_filter()
                    && !expose_index_col
                {
                    let (segments, security, schema) = crate::sql_remote::local_table_with_schema(
                        engine,
                        &table.resolved.indices[0],
                        &ctx.security_context,
                        &mv_fields,
                    )?;
                    let reg_res = if let Some(ref fq) = filter_query {
                        executor.register_index_with_schema_and_query(
                            &table.name,
                            segments,
                            security,
                            mv_fields.clone(),
                            schema,
                            fq.clone(),
                        )
                    } else {
                        executor.register_index_with_schema(
                            &table.name,
                            segments,
                            security,
                            mv_fields.clone(),
                            schema,
                        )
                    };
                    reg_res.map_err(|e| QuorixError::IllegalArgument {
                        reason: e.to_string(),
                    })?;
                } else {
                    let mut members = Vec::with_capacity(table.resolved.indices.len());
                    for idx_name in &table.resolved.indices {
                        let (segments, member_sec, schema) =
                            crate::sql_remote::local_table_with_schema(
                                engine,
                                idx_name,
                                &ctx.security_context,
                                &mv_fields,
                            )?;
                        let base_query = crate::sql_remote::build_member_base_query(
                            filter_query.as_ref(),
                            table.resolved.filters_for(idx_name),
                        )?;
                        let analyzers =
                            engine.analyzers_for_targets(std::slice::from_ref(idx_name));
                        members.push(LocalIndexMember {
                            index_name: idx_name.clone(),
                            segments,
                            security: member_sec,
                            base_query,
                            analyzers,
                            schema: Some(schema),
                        });
                    }
                    executor
                        .register_multi_index(
                            &table.name,
                            members,
                            ctx.security_context.clone(),
                            mv_fields.clone(),
                            expose_index_col,
                        )
                        .map_err(|e| {
                            extract_quorix_error(&e).cloned().unwrap_or_else(|| {
                                QuorixError::IllegalArgument {
                                    reason: e.to_string(),
                                }
                            })
                        })?;
                }
            }
            Ok(())
        }
        .await;
        if let Err(err) = reg_outcome {
            active_scans.close_all().await;
            engine
                .sql_ppl_service
                .sql_stats
                .record(started.elapsed(), false);
            return Err(err);
        }

        let exec_res = executor.execute_sql(&query).await;
        active_scans.close_all().await;
        match exec_res {
            Ok(b) => b,
            Err(e) => {
                engine
                    .sql_ppl_service
                    .sql_stats
                    .record(started.elapsed(), false);
                let error = extract_quorix_error(&e).cloned().unwrap_or_else(|| {
                    QuorixError::IllegalArgument {
                        reason: e.to_string(),
                    }
                });
                return Err(error);
            }
        }
    };

    let (cursor, page_batches, total) = if fetch_size > 0 {
        let breakers = engine.breakers();
        engine.sql_ppl_service.cursors.create_cursor_bounded(
            batches,
            fetch_size,
            settings.cursor_keep_alive(),
            &ctx.security_context,
            &breakers,
        )?
    } else {
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        (None, batches, total)
    };

    engine
        .sql_ppl_service
        .sql_stats
        .record(started.elapsed(), true);
    let (ct, payload) = serialize_batches(&page_batches, format, total, cursor.as_deref());
    Ok(typed_response(StatusCode::OK, &ct, payload))
}

fn op_sql_explain(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let body = parse_body_json(ctx)?;
    let Some(query) = body.get("query").and_then(Value::as_str) else {
        return Err(QuorixError::IllegalArgument {
            reason: "Missing required field 'query'".to_owned(),
        });
    };
    let plan = parse_and_lower(query).map_err(|e| QuorixError::IllegalArgument {
        reason: e.to_string(),
    })?;
    let mut explained = explain_sql_plan(&plan, Some(&format!("{plan:?}")));
    let tables = collect_sql_tables(&plan);
    let sources = crate::sql_remote::explain_sources(engine, &tables, &ctx.security_context);
    annotate_explain_sources(&mut explained, &sources);
    Ok(json_val_response(StatusCode::OK, explained))
}

fn op_sql_close(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let body = parse_body_json(ctx)?;
    let Some(cursor_id) = body.get("cursor").and_then(Value::as_str) else {
        return Err(QuorixError::IllegalArgument {
            reason: "Missing required field 'cursor'".to_owned(),
        });
    };
    let succeeded = engine
        .sql_ppl_service
        .cursors
        .close_cursor(cursor_id, &ctx.security_context);
    Ok(json_val_response(
        StatusCode::OK,
        json!({ "succeeded": succeeded }),
    ))
}

fn op_sql_stats(engine: &SingleNodeEngine) -> Resp {
    let active = engine.sql_ppl_service.cursors.active_count();
    json_val_response(
        StatusCode::OK,
        engine.sql_ppl_service.sql_stats.snapshot_json(active),
    )
}

async fn op_ppl_query(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let started = Instant::now();
    let settings = engine.sql_ppl_service.settings();
    if !settings.ppl_enabled {
        engine
            .sql_ppl_service
            .ppl_stats
            .record(started.elapsed(), false);
        return Err(QuorixError::IllegalArgument {
            reason: "PPL plugin is disabled (plugins.ppl.enabled=false)".to_owned(),
        });
    }

    let body = parse_body_json(ctx)?;
    let format = resolve_format(ctx, &body)?;
    let Some(query) = body.get("query").and_then(Value::as_str) else {
        engine
            .sql_ppl_service
            .ppl_stats
            .record(started.elapsed(), false);
        return Err(QuorixError::IllegalArgument {
            reason: "Missing required field 'query'".to_owned(),
        });
    };

    let ppl_plan = match parse_and_lower_ppl(query) {
        Ok(plan) => plan,
        Err(e) => {
            engine
                .sql_ppl_service
                .ppl_stats
                .record(started.elapsed(), false);
            return Err(QuorixError::Parsing {
                reason: e.to_string(),
                line: None,
                col: None,
                caused_by: None,
            });
        }
    };
    let mut mv_fields = BTreeSet::new();
    collect_ppl_scan_mv(&ppl_plan, &mut mv_fields);
    let referenced_tables = collect_ppl_tables(&ppl_plan);
    let expose_index_col = plan_mentions_index_col_ppl(&ppl_plan);
    let resolved_tables =
        crate::sql_remote::resolve_sql_tables(engine, &referenced_tables, &ctx.security_context)?;
    let ppl_dv_fields = collect_ppl_doc_value_fields(&ppl_plan);
    extend_mapping_multi_value_fields(engine, &resolved_tables, &ppl_dv_fields, &mut mv_fields);
    let any_remote = resolved_tables.iter().any(|t| t.remote);

    let breaker = Arc::new(engine.breakers());
    let mut executor = PplExecutor::new(breaker);
    let cancel = CancellationToken::with_timeout(resolve_sql_timeout(ctx));
    let task_guard = if any_remote {
        let mut spec =
            quorix_search::TaskSpec::new("indices:data/read/ppl").with_cancel_token(cancel.clone());
        spec.target_indices = resolved_tables
            .iter()
            .flat_map(|t| t.resolved.indices.iter().cloned())
            .collect();
        Some(crate::by_query::registry().register(spec, &ctx.security_context))
    } else {
        None
    };
    let token = task_guard.as_ref().map_or(cancel, |g| g.token().clone());
    let mut active_scans = crate::sql_remote::ActiveRemoteScans::new(token.clone());

    let reg_outcome: QuorixResult<()> = async {
        for table in &resolved_tables {
            if table.remote {
                let source = crate::sql_remote::ClusterUnitSource::open_with_schema(
                    Arc::clone(engine),
                    table.name.clone(),
                    table.units.clone(),
                    ctx.security_context.clone(),
                    mv_fields.clone(),
                    expose_index_col,
                    &ctx.headers,
                    token.clone(),
                )
                .await?;
                active_scans.register(Arc::clone(&source));
                executor.register_provider(
                    &table.name,
                    Arc::new(QuorixTableProvider::from_remote(source)),
                );
            } else if table.resolved.indices.len() == 1
                && !table.resolved.has_any_filter()
                && !expose_index_col
            {
                let (segments, security, schema) = crate::sql_remote::local_table_with_schema(
                    engine,
                    &table.resolved.indices[0],
                    &ctx.security_context,
                    &mv_fields,
                )?;
                executor.register_provider(
                    &table.name,
                    Arc::new(QuorixTableProvider::with_schema(
                        segments,
                        security,
                        mv_fields.clone(),
                        schema,
                    )),
                );
            } else {
                let mut members = Vec::with_capacity(table.resolved.indices.len());
                for idx_name in &table.resolved.indices {
                    let (segments, member_sec, schema) =
                        crate::sql_remote::local_table_with_schema(
                            engine,
                            idx_name,
                            &ctx.security_context,
                            &mv_fields,
                        )?;
                    let base_query = crate::sql_remote::build_member_base_query(
                        None,
                        table.resolved.filters_for(idx_name),
                    )?;
                    let analyzers = engine.analyzers_for_targets(std::slice::from_ref(idx_name));
                    members.push(LocalIndexMember {
                        index_name: idx_name.clone(),
                        segments,
                        security: member_sec,
                        base_query,
                        analyzers,
                        schema: Some(schema),
                    });
                }
                executor.register_provider(
                    &table.name,
                    Arc::new(QuorixTableProvider::from_members(
                        members,
                        ctx.security_context.clone(),
                        mv_fields.clone(),
                        expose_index_col,
                    )?),
                );
            }
        }
        Ok(())
    }
    .await;
    if let Err(err) = reg_outcome {
        active_scans.close_all().await;
        engine
            .sql_ppl_service
            .ppl_stats
            .record(started.elapsed(), false);
        return Err(err);
    }

    let exec_res = executor
        .execute_plan(&ppl_plan, &ctx.security_context)
        .await;
    active_scans.close_all().await;
    let batches = match exec_res {
        Ok(b) => b,
        Err(e) => {
            engine
                .sql_ppl_service
                .ppl_stats
                .record(started.elapsed(), false);
            return Err(e);
        }
    };
    let total: usize = batches.iter().map(|b| b.num_rows()).sum();
    engine
        .sql_ppl_service
        .ppl_stats
        .record(started.elapsed(), true);
    let (ct, payload) = serialize_batches_ppl(&batches, format, total, None);
    Ok(typed_response(StatusCode::OK, &ct, payload))
}

fn op_ppl_explain(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let body = parse_body_json(ctx)?;
    let Some(query) = body.get("query").and_then(Value::as_str) else {
        return Err(QuorixError::IllegalArgument {
            reason: "Missing required field 'query'".to_owned(),
        });
    };
    let plan = parse_and_lower_ppl(query).map_err(|e| QuorixError::IllegalArgument {
        reason: e.to_string(),
    })?;
    let mut explained = explain_ppl_plan(&plan, Some(&format!("{plan:?}")));
    let tables = collect_ppl_tables(&plan);
    let sources = crate::sql_remote::explain_sources(engine, &tables, &ctx.security_context);
    annotate_explain_sources(&mut explained, &sources);
    Ok(json_val_response(StatusCode::OK, explained))
}

fn op_ppl_stats(engine: &SingleNodeEngine) -> Resp {
    json_val_response(
        StatusCode::OK,
        engine.sql_ppl_service.ppl_stats.snapshot_json(0),
    )
}

pub(crate) fn update_sql_settings_value(
    engine: &SingleNodeEngine,
    body: &Value,
) -> QuorixResult<Value> {
    let updated = engine.run_custom_write_prepare_sync(
        crate::durable_state::KIND_SQL_SETTINGS,
        crate::durable_state::SQL_SETTINGS_ID,
        || {
            let updated = engine.sql_ppl_service.prepare_settings(body);
            let encoded = updated.to_json().to_string();
            Ok((updated, Some(encoded)))
        },
        |next| engine.sql_ppl_service.replace_settings(next.clone()),
        |raw| engine.apply_sql_settings_raw(raw),
    )?;
    Ok(updated.to_json())
}

fn op_settings_update(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let body = parse_body_json(ctx)?;
    let settings = update_sql_settings_value(engine, &body)?;
    Ok(json_val_response(
        StatusCode::OK,
        json!({
            "acknowledged": true,
            "settings": settings,
        }),
    ))
}

pub(crate) fn parse_datasource_record(body: &Value) -> QuorixResult<DatasourceRecord> {
    let name = body
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "Missing required datasource field 'name'".to_owned(),
        })?
        .to_owned();
    let connector = body
        .get("connector")
        .and_then(Value::as_str)
        .unwrap_or("OPENSEARCH")
        .to_owned();
    let description = body
        .get("description")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let allowed_roles = body
        .get("allowedRoles")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let properties = body.get("properties").cloned().unwrap_or_else(|| json!({}));
    let status = body
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("ACTIVE")
        .to_owned();
    Ok(DatasourceRecord {
        name,
        connector,
        description,
        allowed_roles,
        properties,
        status,
    })
}

fn op_datasource_create(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let body = parse_body_json(ctx)?;
    let record = parse_datasource_record(&body)?;
    let name = record.name.clone();
    engine.run_custom_write_sync(
        crate::durable_state::KIND_DATASOURCE,
        &name,
        || {
            engine
                .sql_ppl_service
                .datasources
                .create(record.clone())
                .map_err(|reason| QuorixError::IllegalArgument { reason })?;
            Ok(((), Some(record.to_stored_json().to_string())))
        },
        |raw| {
            engine.apply_datasource_raw(&name, raw);
            Ok(())
        },
    )?;
    Ok(json_val_response(
        StatusCode::CREATED,
        json!(format!("Created DataSource with name {name}")),
    ))
}

fn op_datasource_list(engine: &SingleNodeEngine) -> Resp {
    let items: Vec<Value> = engine
        .sql_ppl_service
        .datasources
        .list()
        .into_iter()
        .map(|r| r.to_json())
        .collect();
    json_val_response(StatusCode::OK, Value::Array(items))
}

fn datasource_name_param(ctx: &HttpRequestContext) -> QuorixResult<&str> {
    ctx.matched
        .params
        .first()
        .map(|p| p.value.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "Missing datasource_name path parameter".to_owned(),
        })
}

fn op_datasource_get(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let name = datasource_name_param(ctx)?;
    if let Some((_, err)) = engine
        .unreadable_datasources
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .get(name)
    {
        return Err(QuorixError::StorageCorruption {
            reason: format!("query datasource [{name}] cannot be read by this version: {err}"),
            caused_by: None,
        });
    }
    let Some(record) = engine.sql_ppl_service.datasources.get(name) else {
        return Err(QuorixError::ResourceNotFound {
            resource_type: "datasource".to_owned(),
            resource_id: name.to_owned(),
            reason: format!("Datasource [{name}] not found"),
        });
    };
    Ok(json_val_response(StatusCode::OK, record.to_json()))
}

fn op_datasource_update(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let body = parse_body_json(ctx)?;
    let record = parse_datasource_record(&body)?;
    let name = record.name.clone();
    engine.run_custom_write_sync(
        crate::durable_state::KIND_DATASOURCE,
        &name,
        || {
            engine
                .sql_ppl_service
                .datasources
                .update(record.clone())
                .map_err(|_| QuorixError::ResourceNotFound {
                    resource_type: "datasource".to_owned(),
                    resource_id: name.clone(),
                    reason: format!("Datasource [{name}] not found"),
                })?;
            Ok(((), Some(record.to_stored_json().to_string())))
        },
        |raw| {
            engine.apply_datasource_raw(&name, raw);
            Ok(())
        },
    )?;
    Ok(json_val_response(
        StatusCode::OK,
        json!(format!("Updated DataSource with name {name}")),
    ))
}

fn op_datasource_delete(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let name = datasource_name_param(ctx)?;
    engine.run_custom_write_sync(
        crate::durable_state::KIND_DATASOURCE,
        name,
        || {
            let removed_unreadable = engine
                .unreadable_datasources
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .remove(name)
                .is_some();
            if !engine.sql_ppl_service.datasources.delete(name) && !removed_unreadable {
                return Err(QuorixError::ResourceNotFound {
                    resource_type: "datasource".to_owned(),
                    resource_id: name.to_owned(),
                    reason: format!("Datasource [{name}] not found"),
                });
            }
            Ok(((), None))
        },
        |raw| {
            engine.apply_datasource_raw(name, raw);
            Ok(())
        },
    )?;
    Ok(json_val_response(
        StatusCode::OK,
        json!(format!("Deleted DataSource with name {name}")),
    ))
}
