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
use quorix_common::{BreakerLimits, CircuitBreakerRegistry, QuorixError, QuorixResult};
use quorix_plugins::quorix_sql_ppl::{
    DatasourceRecord, OutputFormat, PplExecutor, QuorixSqlExecutor, collect_sql_multi_value_fields,
    explain_ppl_plan, explain_sql_plan, parse_and_lower, parse_and_lower_ppl, serialize_batches,
    serialize_batches_ppl,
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
    engine: &SingleNodeEngine,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    if ctx.matched.route.path_template.starts_with("/_opendistro/") {
        let method = ctx.matched.route.method.as_str();
        let reason = format!(
            "no handler found for uri [{}] and method [{method}]",
            ctx.matched.route.path_template
        );
        return Some(Ok(json_val_response(
            StatusCode::BAD_REQUEST,
            json!({ "error": reason }),
        )));
    }
    let result = match ctx.matched.route.operation_group {
        "sql.query" => op_sql_query(engine, ctx).await,
        "sql.explain" => op_sql_explain(ctx),
        "sql.close" => op_sql_close(engine, ctx),
        "sql.get_stats" | "sql.post_stats" => return Some(Ok(op_sql_stats(engine))),
        "sql.settings" => op_settings_update(engine, ctx),
        "ppl.query" => op_ppl_query(engine, ctx).await,
        "ppl.explain" => op_ppl_explain(ctx),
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
            } else if reason.contains("Schema error: No field named") {
                sql_ppl_error_response(StatusCode::BAD_REQUEST, "SemanticCheckException", reason)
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

async fn op_sql_query(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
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
    let mv_fields: BTreeSet<String> = collect_sql_multi_value_fields(&plan);

    let filter_query = if let Some(filter_val) = body.get("filter") {
        let filter_bytes =
            serde_json::to_vec(filter_val).map_err(|e| QuorixError::IllegalArgument {
                reason: format!("Invalid SQL filter DSL: {e}"),
            })?;
        Some(quorix_query::parse_query_dsl_bytes(&filter_bytes)?)
    } else {
        None
    };

    let executor = QuorixSqlExecutor::new();
    let mut index_tables = engine.index_tables(&query, &ctx.security_context)?;
    let security = index_tables.sec.clone();
    for (name, segments) in std::mem::take(&mut index_tables.tables) {
        let reg_res = if let Some(ref fq) = filter_query {
            executor.register_index_with_query(
                &name,
                segments,
                security.clone(),
                mv_fields.clone(),
                fq.clone(),
            )
        } else {
            executor.register_index(&name, segments, security.clone(), mv_fields.clone())
        };
        reg_res.map_err(|e| QuorixError::IllegalArgument {
            reason: e.to_string(),
        })?;
    }

    let batches = match executor.execute_sql(&query).await {
        Ok(b) => b,
        Err(e) => {
            engine
                .sql_ppl_service
                .sql_stats
                .record(started.elapsed(), false);
            let error = QuorixError::IllegalArgument {
                reason: e.to_string(),
            };
            return Err(index_tables.explain_error(&query, error));
        }
    };

    let (cursor, page_batches, total) = if fetch_size > 0 {
        engine.sql_ppl_service.cursors.create_cursor(
            batches,
            fetch_size,
            settings.cursor_keep_alive(),
            &ctx.security_context,
        )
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

fn sql_parameter_literal(param: &Value) -> QuorixResult<String> {
    let ty = param
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("string")
        .to_ascii_lowercase();
    let value = param.get("value").unwrap_or(&Value::Null);
    if value.is_null() {
        return Ok("NULL".to_owned());
    }
    match ty.as_str() {
        "integer" | "int" | "long" | "short" | "byte" | "float" | "double" | "half_float"
        | "scaled_float" | "unsigned_long" => {
            let num = match value {
                Value::Number(n) => n.to_string(),
                Value::String(s) => s.trim().to_owned(),
                _ => {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("invalid numeric SQL parameter value [{value}]"),
                    });
                }
            };
            if num.parse::<f64>().is_err() {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("invalid numeric SQL parameter value [{num}]"),
                });
            }
            Ok(num)
        }
        "boolean" | "bool" => {
            let b = match value {
                Value::Bool(b) => *b,
                Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                    "true" => true,
                    "false" => false,
                    _ => {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("invalid boolean SQL parameter value [{s}]"),
                        });
                    }
                },
                _ => {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("invalid boolean SQL parameter value [{value}]"),
                    });
                }
            };
            Ok(if b {
                "TRUE".to_owned()
            } else {
                "FALSE".to_owned()
            })
        }
        _ => {
            let raw = match value {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            Ok(format!("'{}'", raw.replace('\'', "''")))
        }
    }
}

fn substitute_sql_parameters(query: &str, params: &[Value]) -> QuorixResult<String> {
    let mut literals = Vec::with_capacity(params.len());
    for param in params {
        literals.push(sql_parameter_literal(param)?);
    }
    let bytes = query.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(query.len() + 16);
    let mut next = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' {
            let quote = b;
            out.push(quote);
            i += 1;
            while i < bytes.len() {
                if bytes[i] == quote {
                    out.push(quote);
                    if i + 1 < bytes.len() && bytes[i + 1] == quote {
                        out.push(quote);
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                out.push(bytes[i]);
                i += 1;
            }
            continue;
        }
        if b == b'?' {
            let Some(lit) = literals.get(next) else {
                return Err(QuorixError::IllegalArgument {
                    reason: "SQL parameter count does not match query placeholders".to_owned(),
                });
            };
            out.extend_from_slice(lit.as_bytes());
            next += 1;
            i += 1;
            continue;
        }
        out.push(b);
        i += 1;
    }
    if next != literals.len() {
        return Err(QuorixError::IllegalArgument {
            reason: "SQL parameter count does not match query placeholders".to_owned(),
        });
    }
    String::from_utf8(out).map_err(|e| QuorixError::IllegalArgument {
        reason: format!("invalid UTF-8 in SQL parameter substitution: {e}"),
    })
}

fn op_sql_explain(ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let body = parse_body_json(ctx)?;
    let Some(query) = body.get("query").and_then(Value::as_str) else {
        return Err(QuorixError::IllegalArgument {
            reason: "Missing required field 'query'".to_owned(),
        });
    };
    let plan = parse_and_lower(query).map_err(|e| QuorixError::IllegalArgument {
        reason: e.to_string(),
    })?;
    Ok(json_val_response(
        StatusCode::OK,
        explain_sql_plan(&plan, Some(&format!("{plan:?}"))),
    ))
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

async fn op_ppl_query(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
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

    let breaker = Arc::new(CircuitBreakerRegistry::from_limits(BreakerLimits {
        parent: 256 * 1024 * 1024,
        request: 256 * 1024 * 1024,
        in_flight_requests: 256 * 1024 * 1024,
        fielddata: 256 * 1024 * 1024,
        knn: 256 * 1024 * 1024,
        script: 256 * 1024 * 1024,
    }));
    let mut executor = PplExecutor::new(breaker);
    let mut index_tables = engine.index_tables(query, &ctx.security_context)?;
    let security = index_tables.sec.clone();
    for (name, segments) in std::mem::take(&mut index_tables.tables) {
        executor.register_index(&name, segments, security.clone(), BTreeSet::new());
    }

    let batches = match executor.execute(query, &security).await {
        Ok(b) => b,
        Err(e) => {
            engine
                .sql_ppl_service
                .ppl_stats
                .record(started.elapsed(), false);
            return Err(index_tables.explain_error(query, e));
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

fn op_ppl_explain(ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let body = parse_body_json(ctx)?;
    let Some(query) = body.get("query").and_then(Value::as_str) else {
        return Err(QuorixError::IllegalArgument {
            reason: "Missing required field 'query'".to_owned(),
        });
    };
    let plan = parse_and_lower_ppl(query).map_err(|e| QuorixError::IllegalArgument {
        reason: e.to_string(),
    })?;
    Ok(json_val_response(
        StatusCode::OK,
        explain_ppl_plan(&plan, Some(&format!("{plan:?}"))),
    ))
}

fn op_ppl_stats(engine: &SingleNodeEngine) -> Resp {
    json_val_response(
        StatusCode::OK,
        engine.sql_ppl_service.ppl_stats.snapshot_json(0),
    )
}

fn op_settings_update(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let body = parse_body_json(ctx)?;
    let updated = engine.sql_ppl_service.update_settings(&body);
    // The other nodes of a cluster follow the state; a restart reads it back.
    engine.persist_own_custom(
        crate::durable_state::KIND_SQL_SETTINGS,
        crate::durable_state::SQL_SETTINGS_ID,
        updated.to_json().to_string(),
    )?;
    Ok(json_val_response(
        StatusCode::OK,
        json!({
            "acknowledged": true,
            "settings": updated.to_json(),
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

fn persist_datasource(engine: &SingleNodeEngine, record: &DatasourceRecord) -> QuorixResult<()> {
    engine.persist_own_custom(
        crate::durable_state::KIND_DATASOURCE,
        &record.name,
        record.to_stored_json().to_string(),
    )
}

fn op_datasource_create(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let body = parse_body_json(ctx)?;
    let record = parse_datasource_record(&body)?;
    let name = record.name.clone();
    engine
        .sql_ppl_service
        .datasources
        .create(record.clone())
        .map_err(|reason| QuorixError::IllegalArgument { reason })?;
    // The other nodes of a cluster follow the state; a restart reads it back.
    if let Err(err) = persist_datasource(engine, &record) {
        engine.sql_ppl_service.datasources.delete(&name);
        return Err(err);
    }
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
    let before = engine.sql_ppl_service.datasources.get(&name);
    engine
        .sql_ppl_service
        .datasources
        .update(record.clone())
        .map_err(|_| QuorixError::ResourceNotFound {
            resource_type: "datasource".to_owned(),
            resource_id: name.clone(),
            reason: format!("Datasource [{name}] not found"),
        })?;
    if let Err(err) = persist_datasource(engine, &record) {
        if let Some(before) = before {
            engine.sql_ppl_service.datasources.upsert(before);
        }
        return Err(err);
    }
    Ok(json_val_response(
        StatusCode::OK,
        json!(format!("Updated DataSource with name {name}")),
    ))
}

fn op_datasource_delete(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let name = datasource_name_param(ctx)?;
    if !engine.sql_ppl_service.datasources.delete(name) {
        return Err(QuorixError::ResourceNotFound {
            resource_type: "datasource".to_owned(),
            resource_id: name.to_owned(),
            reason: format!("Datasource [{name}] not found"),
        });
    }
    engine.remove_own_custom(crate::durable_state::KIND_DATASOURCE, name)?;
    Ok(json_val_response(
        StatusCode::OK,
        json!(format!("Deleted DataSource with name {name}")),
    ))
}
