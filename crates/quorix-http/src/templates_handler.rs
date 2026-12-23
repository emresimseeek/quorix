//! HTTP handlers for composable `_index_template`, `_component_template`, legacy `_template`,
//! `_aliases`, and `_alias` endpoints.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use hyper::body::Bytes;
use hyper::{Response, StatusCode};
use quorix_common::{
    AliasAction, AliasDefinition, ClusterState, ComponentTemplate, DataStreamSpec, IndexTemplate,
    LegacyIndexTemplate, QuorixError, QuorixResult, TemplateBody, wildcard_match,
};
use quorix_index::{ResolvedTemplate, TargetOptions, resolve_targets, resolve_template};
use serde_json::{Map, Value, json};

use crate::engine::SingleNodeEngine;
use crate::server::{FullBytesBody, HttpRequestContext, json_response};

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

fn ok_json_value(status: StatusCode, value: &Value) -> QuorixResult<Resp> {
    let bytes = serde_json::to_vec(value).map_err(|err| QuorixError::Internal {
        reason: format!("failed to serialize template/alias response: {err}"),
        caused_by: None,
    })?;
    Ok(json_response(status, Bytes::from(bytes)))
}

fn ack_ok() -> QuorixResult<Resp> {
    ok_json_value(StatusCode::OK, &json!({ "acknowledged": true }))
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

fn parse_body_object(body: &[u8]) -> QuorixResult<Map<String, Value>> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(Map::new());
    }
    let val: Value = serde_json::from_slice(body).map_err(|err| QuorixError::Parsing {
        reason: format!("failed to parse JSON body: {err}"),
        line: None,
        col: None,
        caused_by: None,
    })?;
    match val {
        Value::Object(map) => Ok(map),
        _ => Err(QuorixError::Parsing {
            reason: "request body must be a JSON object".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        }),
    }
}

fn opt_obj_to_json(val: Option<&Value>) -> QuorixResult<Option<String>> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(_)) => serde_json::to_string(val.unwrap())
            .map(Some)
            .map_err(|err| QuorixError::Internal {
                reason: format!("failed to serialize JSON fragment: {err}"),
                caused_by: None,
            }),
        Some(_) => Err(QuorixError::Parsing {
            reason: "expected JSON object".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        }),
    }
}

fn parse_alias_definition(val: &Value) -> QuorixResult<AliasDefinition> {
    let Some(obj) = val.as_object() else {
        return Err(QuorixError::Parsing {
            reason: "alias definition must be a JSON object".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    };
    let filter = match obj.get("filter") {
        None | Some(Value::Null) => None,
        Some(f) if f.is_object() => {
            Some(
                serde_json::to_string(f).map_err(|err| QuorixError::Internal {
                    reason: format!("failed to serialize alias filter: {err}"),
                    caused_by: None,
                })?,
            )
        }
        Some(_) => {
            return Err(QuorixError::Parsing {
                reason: "alias [filter] must be a JSON object".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        }
    };
    let routing = obj
        .get("routing")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let index_routing = obj
        .get("index_routing")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| routing.clone());
    let search_routing = obj
        .get("search_routing")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or(routing);
    Ok(AliasDefinition {
        filter,
        index_routing,
        search_routing,
        routing: None,
        is_write_index: obj.get("is_write_index").and_then(Value::as_bool),
        is_hidden: obj.get("is_hidden").and_then(Value::as_bool),
    })
}

fn parse_aliases_map(val: Option<&Value>) -> QuorixResult<BTreeMap<String, AliasDefinition>> {
    let mut out = BTreeMap::new();
    let Some(val) = val else {
        return Ok(out);
    };
    let Some(obj) = val.as_object() else {
        return Err(QuorixError::Parsing {
            reason: "[aliases] must be a JSON object".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    };
    for (alias_name, def_val) in obj {
        out.insert(alias_name.clone(), parse_alias_definition(def_val)?);
    }
    Ok(out)
}

fn parse_template_body(val: Option<&Value>) -> QuorixResult<TemplateBody> {
    let Some(val) = val else {
        return Ok(TemplateBody::default());
    };
    let Some(obj) = val.as_object() else {
        return Err(QuorixError::Parsing {
            reason: "[template] must be a JSON object".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    };
    if let Some(mappings) = obj.get("mappings") {
        quorix_index::mapping::validate_template_mapping_dates(mappings)?;
    }
    Ok(TemplateBody {
        settings_json: opt_obj_to_json(obj.get("settings"))?,
        mappings_json: opt_obj_to_json(obj.get("mappings"))?,
        aliases: parse_aliases_map(obj.get("aliases"))?,
    })
}

fn parse_string_list(val: Option<&Value>, field: &str) -> QuorixResult<Vec<String>> {
    match val {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![s.clone()]),
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(s) = item.as_str() else {
                    return Err(QuorixError::Parsing {
                        reason: format!("[{field}] elements must be strings"),
                        line: None,
                        col: None,
                        caused_by: None,
                    });
                };
                out.push(s.to_owned());
            }
            Ok(out)
        }
        Some(_) => Err(QuorixError::Parsing {
            reason: format!("[{field}] must be a string or array of strings"),
            line: None,
            col: None,
            caused_by: None,
        }),
    }
}

fn parse_data_stream_spec(val: Option<&Value>) -> QuorixResult<Option<DataStreamSpec>> {
    let Some(val) = val else {
        return Ok(None);
    };
    let Some(obj) = val.as_object() else {
        return Err(QuorixError::Parsing {
            reason: "[data_stream] must be a JSON object".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    };
    let hidden = obj.get("hidden").and_then(Value::as_bool).unwrap_or(false);
    let allow_custom_routing = obj
        .get("allow_custom_routing")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let timestamp_field = match obj.get("timestamp_field") {
        None | Some(Value::Null) => None,
        Some(Value::Object(tf)) => {
            let name = tf.get("name").and_then(Value::as_str).ok_or_else(|| {
                QuorixError::IllegalArgument {
                    reason: "[data_stream.timestamp_field.name] must be a string".to_owned(),
                }
            })?;
            Some(name.to_owned())
        }
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => {
            return Err(QuorixError::IllegalArgument {
                reason: "[data_stream.timestamp_field] must be an object with [name]".to_owned(),
            });
        }
    };
    Ok(Some(DataStreamSpec {
        hidden,
        allow_custom_routing,
        timestamp_field,
    }))
}

fn alias_def_to_value(def: &AliasDefinition) -> Value {
    let mut obj = Map::new();
    if let Some(f) = &def.filter
        && let Ok(parsed) = serde_json::from_str::<Value>(f)
    {
        obj.insert("filter".to_owned(), parsed);
    }
    if let Some(r) = &def.index_routing {
        obj.insert("index_routing".to_owned(), Value::String(r.clone()));
    }
    if let Some(r) = &def.search_routing {
        obj.insert("search_routing".to_owned(), Value::String(r.clone()));
    }
    if let Some(r) = &def.routing {
        obj.insert("routing".to_owned(), Value::String(r.clone()));
    }
    if let Some(w) = def.is_write_index {
        obj.insert("is_write_index".to_owned(), Value::Bool(w));
    }
    if let Some(h) = def.is_hidden {
        obj.insert("is_hidden".to_owned(), Value::Bool(h));
    }
    Value::Object(obj)
}

fn stringify_setting_values(value: &Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), stringify_setting_values(v)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(stringify_setting_values).collect()),
        Value::Number(n) => Value::String(n.to_string()),
        Value::Bool(b) => Value::String(b.to_string()),
        other => other.clone(),
    }
}

fn normalize_settings_json_for_output(raw: &str) -> Option<Value> {
    let parsed: Value = serde_json::from_str(raw).ok()?;
    let Value::Object(obj) = parsed else {
        return None;
    };
    let inner = match obj.get("index") {
        Some(Value::Object(inner)) => inner.clone(),
        _ => obj,
    };
    Some(json!({ "index": stringify_setting_values(&Value::Object(inner)) }))
}

fn template_body_to_value(body: &TemplateBody) -> Value {
    let mut obj = Map::new();
    if let Some(s) = &body.settings_json
        && let Some(parsed) = normalize_settings_json_for_output(s)
    {
        obj.insert("settings".to_owned(), parsed);
    }
    if let Some(m) = &body.mappings_json
        && let Ok(parsed) = serde_json::from_str::<Value>(m)
    {
        obj.insert("mappings".to_owned(), parsed);
    }
    if !body.aliases.is_empty() {
        let aliases_obj: Map<String, Value> = body
            .aliases
            .iter()
            .map(|(k, v)| (k.clone(), alias_def_to_value(v)))
            .collect();
        obj.insert("aliases".to_owned(), Value::Object(aliases_obj));
    }
    Value::Object(obj)
}

fn resolved_template_to_value(resolved: &ResolvedTemplate) -> Value {
    let mut obj = Map::new();
    if let Some(s) = &resolved.settings_json
        && let Some(parsed) = normalize_settings_json_for_output(s)
    {
        obj.insert("settings".to_owned(), parsed);
    }
    if let Some(m) = &resolved.mappings_json
        && let Ok(parsed) = serde_json::from_str::<Value>(m)
    {
        obj.insert("mappings".to_owned(), parsed);
    }
    let aliases_obj: Map<String, Value> = resolved
        .aliases
        .iter()
        .map(|(k, v)| (k.clone(), alias_def_to_value(v)))
        .collect();
    obj.insert("aliases".to_owned(), Value::Object(aliases_obj));
    Value::Object(obj)
}

fn component_template_to_value(tpl: &ComponentTemplate) -> Value {
    let mut inner = Map::new();
    inner.insert("template".to_owned(), template_body_to_value(&tpl.template));
    if let Some(v) = tpl.version {
        inner.insert("version".to_owned(), Value::Number(v.into()));
    }
    if let Some(meta) = &tpl.meta_json
        && let Ok(parsed) = serde_json::from_str::<Value>(meta)
    {
        inner.insert("_meta".to_owned(), parsed);
    }
    if let Some(flag) = tpl.allow_auto_create {
        inner.insert("allow_auto_create".to_owned(), Value::Bool(flag));
    }
    json!({
        "name": tpl.name,
        "component_template": Value::Object(inner),
    })
}

fn index_template_to_value(tpl: &IndexTemplate) -> Value {
    let mut inner = Map::new();
    inner.insert("index_patterns".to_owned(), json!(tpl.index_patterns));
    inner.insert("priority".to_owned(), json!(tpl.priority));
    inner.insert("composed_of".to_owned(), json!(tpl.composed_of));
    inner.insert("template".to_owned(), template_body_to_value(&tpl.template));
    if let Some(v) = tpl.version {
        inner.insert("version".to_owned(), json!(v));
    }
    if let Some(meta) = &tpl.meta_json
        && let Ok(parsed) = serde_json::from_str::<Value>(meta)
    {
        inner.insert("_meta".to_owned(), parsed);
    }
    if let Some(flag) = tpl.allow_auto_create {
        inner.insert("allow_auto_create".to_owned(), Value::Bool(flag));
    }
    if let Some(ds) = &tpl.data_stream {
        let mut ds_obj = Map::new();
        ds_obj.insert("hidden".to_owned(), Value::Bool(ds.hidden));
        ds_obj.insert(
            "allow_custom_routing".to_owned(),
            Value::Bool(ds.allow_custom_routing),
        );
        if let Some(tf) = &ds.timestamp_field {
            ds_obj.insert("timestamp_field".to_owned(), json!({ "name": tf }));
        }
        inner.insert("data_stream".to_owned(), Value::Object(ds_obj));
    }
    json!({
        "name": tpl.name,
        "index_template": Value::Object(inner),
    })
}

fn legacy_template_to_value(tpl: &LegacyIndexTemplate) -> Value {
    let mut obj = Map::new();
    obj.insert("order".to_owned(), json!(tpl.order));
    obj.insert("index_patterns".to_owned(), json!(tpl.index_patterns));
    obj.insert(
        "settings".to_owned(),
        tpl.settings_json
            .as_deref()
            .and_then(normalize_settings_json_for_output)
            .unwrap_or_else(|| json!({ "index": {} })),
    );
    obj.insert(
        "mappings".to_owned(),
        tpl.mappings_json
            .as_deref()
            .and_then(|m| serde_json::from_str::<Value>(m).ok())
            .unwrap_or_else(|| Value::Object(Map::new())),
    );
    let aliases_obj: Map<String, Value> = tpl
        .aliases
        .iter()
        .map(|(k, v)| (k.clone(), alias_def_to_value(v)))
        .collect();
    obj.insert("aliases".to_owned(), Value::Object(aliases_obj));
    if let Some(v) = tpl.version {
        obj.insert("version".to_owned(), json!(v));
    }
    Value::Object(obj)
}

fn matches_filter(name: &str, filter: Option<&str>) -> bool {
    let Some(raw) = filter else {
        return true;
    };
    let raw = raw.trim();
    if raw.is_empty() || raw == "*" {
        return true;
    }
    raw.split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .any(|p| wildcard_match(p, name))
}

fn is_exact_name(filter: Option<&str>) -> bool {
    match filter {
        None => false,
        Some(raw) => {
            let trimmed = raw.trim();
            !trimmed.is_empty() && !trimmed.contains('*') && !trimmed.contains(',')
        }
    }
}

/// Dispatches all template and alias OpenAPI operation groups.
/// Returns `Ok(None)` if `operation_group` does not belong to templates/aliases.
pub async fn dispatch_template_or_alias(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    let result = match ctx.matched.route.operation_group {
        // Component templates
        "cluster.put_component_template" => op_put_component_template(engine, ctx).await,
        "cluster.get_component_template" => op_get_component_template(engine, ctx).await,
        "cluster.delete_component_template" => op_delete_component_template(engine, ctx).await,
        "cluster.exists_component_template" => op_exists_component_template(engine, ctx).await,
        // Composable index templates
        "indices.put_index_template" => op_put_index_template(engine, ctx).await,
        "indices.get_index_template" => op_get_index_template(engine, ctx).await,
        "indices.delete_index_template" => op_delete_index_template(engine, ctx).await,
        "indices.exists_index_template" => op_exists_index_template(engine, ctx).await,
        "indices.simulate_template" => op_simulate_template(engine, ctx).await,
        "indices.simulate_index_template" => op_simulate_index_template(engine, ctx).await,
        // Legacy templates
        "indices.put_template" => op_put_legacy_template(engine, ctx).await,
        "indices.get_template" => op_get_legacy_template(engine, ctx).await,
        "indices.delete_template" => op_delete_legacy_template(engine, ctx).await,
        "indices.exists_template" => op_exists_legacy_template(engine, ctx).await,
        // Aliases
        "indices.update_aliases" => op_update_aliases(engine, ctx).await,
        "indices.put_alias" => op_put_alias(engine, ctx).await,
        "indices.get_alias" => op_get_alias(engine, ctx).await,
        "indices.delete_alias" => op_delete_alias(engine, ctx).await,
        "indices.exists_alias" => op_exists_alias(engine, ctx).await,
        _ => return None,
    };
    Some(result)
}

// ----- Component Templates -----------------------------------------------------------------

async fn op_put_component_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = required_param(ctx, "name")?;
    let body = ctx.effective_body.clone();
    let engine = Arc::clone(engine);
    blocking(move || {
        let map = parse_body_object(&body)?;
        let template = ComponentTemplate {
            name,
            template: parse_template_body(map.get("template"))?,
            version: map.get("version").and_then(Value::as_i64),
            meta_json: opt_obj_to_json(map.get("_meta"))?,
            allow_auto_create: map.get("allow_auto_create").and_then(Value::as_bool),
        };
        engine.put_component_template(template)?;
        ack_ok()
    })
    .await?
    .pipe_ok()
}

async fn op_get_component_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let filter = ctx.matched.param("name").map(str::to_owned);
    let state = engine.metadata_store().current_state();
    let mut entries: Vec<_> = state
        .component_templates
        .values()
        .filter(|tpl| matches_filter(&tpl.name, filter.as_deref()))
        .cloned()
        .collect();
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    if entries.is_empty() && is_exact_name(filter.as_deref()) {
        let missing = filter.unwrap_or_default();
        return Err(QuorixError::ResourceNotFound {
            resource_type: "component_template".to_owned(),
            resource_id: missing.clone(),
            reason: format!("component template [{missing}] missing"),
        });
    }
    let items: Vec<Value> = entries
        .iter()
        .map(|tpl| component_template_to_value(tpl))
        .collect();
    ok_json_value(StatusCode::OK, &json!({ "component_templates": items }))
}

async fn op_delete_component_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = required_param(ctx, "name")?;
    let engine = Arc::clone(engine);
    blocking(move || {
        engine
            .delete_component_template(&name)
            .map_err(|err| match err {
                QuorixError::ResourceNotFound {
                    resource_type,
                    resource_id,
                    reason,
                } => QuorixError::ResourceNotFound {
                    resource_type,
                    resource_id,
                    reason: format!("__index_template_missing__: {reason}"),
                },
                other => other,
            })
    })
    .await?;
    ack_ok()
}

async fn op_exists_component_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = required_param(ctx, "name")?;
    let exists = engine
        .metadata_store()
        .current_state()
        .component_template(&name)
        .is_some();
    Ok(empty(if exists {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    }))
}

// ----- Composable Index Templates ----------------------------------------------------------

async fn op_put_index_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = required_param(ctx, "name")?;
    let body = ctx.effective_body.clone();
    let engine = Arc::clone(engine);
    blocking(move || {
        let map = parse_body_object(&body)?;
        let template = IndexTemplate {
            name: name.clone(),
            index_patterns: parse_string_list(map.get("index_patterns"), "index_patterns")?,
            priority: map.get("priority").and_then(Value::as_u64).unwrap_or(0),
            composed_of: parse_string_list(map.get("composed_of"), "composed_of")?,
            template: parse_template_body(map.get("template")).map_err(|err| match err {
                QuorixError::MapperParsing { .. } => QuorixError::IllegalArgument {
                    reason: format!(
                        "composable template [{name}] template after composition is invalid"
                    ),
                },
                other => other,
            })?,
            version: map.get("version").and_then(Value::as_i64),
            meta_json: opt_obj_to_json(map.get("_meta"))?,
            allow_auto_create: map.get("allow_auto_create").and_then(Value::as_bool),
            data_stream: parse_data_stream_spec(map.get("data_stream"))?,
        };
        engine.put_index_template(template)
    })
    .await?;
    ack_ok()
}

async fn op_get_index_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let filter = ctx.matched.param("name").map(str::to_owned);
    let state = engine.metadata_store().current_state();
    let mut entries: Vec<_> = state
        .index_templates
        .values()
        .filter(|tpl| matches_filter(&tpl.name, filter.as_deref()))
        .cloned()
        .collect();
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    if entries.is_empty() && is_exact_name(filter.as_deref()) {
        let missing = filter.unwrap_or_default();
        return Err(QuorixError::ResourceNotFound {
            resource_type: "index_template".to_owned(),
            resource_id: missing.clone(),
            reason: format!("index template matching [{missing}] not found"),
        });
    }
    let items: Vec<Value> = entries
        .iter()
        .map(|tpl| index_template_to_value(tpl))
        .collect();
    ok_json_value(StatusCode::OK, &json!({ "index_templates": items }))
}

async fn op_delete_index_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = required_param(ctx, "name")?;
    let engine = Arc::clone(engine);
    blocking(move || {
        engine
            .delete_index_template(&name)
            .map_err(|err| match err {
                QuorixError::ResourceNotFound {
                    resource_type,
                    resource_id,
                    reason,
                } => QuorixError::ResourceNotFound {
                    resource_type,
                    resource_id,
                    reason: format!("__index_template_missing__: {reason}"),
                },
                other => other,
            })
    })
    .await?;
    ack_ok()
}

async fn op_exists_index_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = required_param(ctx, "name")?;
    let exists = engine
        .metadata_store()
        .current_state()
        .index_template(&name)
        .is_some();
    Ok(empty(if exists {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    }))
}

async fn op_simulate_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = ctx.matched.param("name").map(str::to_owned);
    let body = ctx.effective_body.clone();
    let state = engine.metadata_store().current_state();
    let tpl_name = name.unwrap_or_else(|| "_simulated_".to_owned());
    let resolved = if body.iter().all(u8::is_ascii_whitespace) {
        let tpl = state
            .index_template(&tpl_name)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "index_template".to_owned(),
                resource_id: tpl_name.clone(),
                reason: format!("index template [{tpl_name}] missing"),
            })?;
        simulate_single_template(&state, tpl)
    } else {
        let map = parse_body_object(&body)?;
        let tpl = IndexTemplate {
            name: tpl_name,
            index_patterns: parse_string_list(map.get("index_patterns"), "index_patterns")?,
            priority: map.get("priority").and_then(Value::as_u64).unwrap_or(0),
            composed_of: parse_string_list(map.get("composed_of"), "composed_of")?,
            template: parse_template_body(map.get("template"))?,
            version: map.get("version").and_then(Value::as_i64),
            meta_json: opt_obj_to_json(map.get("_meta"))?,
            allow_auto_create: map.get("allow_auto_create").and_then(Value::as_bool),
            data_stream: parse_data_stream_spec(map.get("data_stream"))?,
        };
        simulate_single_template(&state, &tpl)
    };
    ok_json_value(
        StatusCode::OK,
        &json!({
            "template": resolved_template_to_value(&resolved),
            "overlapping": [],
        }),
    )
}

async fn op_simulate_index_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let index_name = required_param(ctx, "name")?;
    let state = engine.metadata_store().current_state();
    let resolved = resolve_template(&state, &index_name).unwrap_or_default();
    ok_json_value(
        StatusCode::OK,
        &json!({
            "template": resolved_template_to_value(&resolved),
            "overlapping": [],
        }),
    )
}

fn simulate_single_template(state: &ClusterState, tpl: &IndexTemplate) -> ResolvedTemplate {
    let mut temp_state = state.clone();
    let mut map = (*temp_state.index_templates).clone();
    map.insert(tpl.name.clone(), Arc::new(tpl.clone()));
    temp_state.index_templates = Arc::new(map);
    if let Some(first_pat) = tpl.index_patterns.first() {
        let probe = first_pat.replace('*', "x");
        if let Some(resolved) = resolve_template(&temp_state, &probe) {
            return resolved;
        }
    }
    ResolvedTemplate::default()
}

// ----- Legacy Templates --------------------------------------------------------------------

async fn op_put_legacy_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = required_param(ctx, "name")?;
    let body = ctx.effective_body.clone();
    let engine = Arc::clone(engine);
    blocking(move || {
        let map = parse_body_object(&body)?;
        let patterns = if map.contains_key("index_patterns") {
            parse_string_list(map.get("index_patterns"), "index_patterns")?
        } else {
            parse_string_list(map.get("template"), "template")?
        };
        if let Some(mappings) = map.get("mappings") {
            quorix_index::mapping::validate_template_mapping_dates(mappings)?;
        }
        let template = LegacyIndexTemplate {
            name,
            index_patterns: patterns,
            order: map.get("order").and_then(Value::as_i64).unwrap_or(0),
            settings_json: opt_obj_to_json(map.get("settings"))?,
            mappings_json: opt_obj_to_json(map.get("mappings"))?,
            aliases: parse_aliases_map(map.get("aliases"))?,
            version: map.get("version").and_then(Value::as_i64),
        };
        engine.put_legacy_template(template)
    })
    .await?;
    ack_ok()
}

async fn op_get_legacy_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let filter = ctx.matched.param("name").map(str::to_owned);
    let state = engine.metadata_store().current_state();
    let mut entries: Vec<_> = state
        .legacy_templates
        .values()
        .filter(|tpl| matches_filter(&tpl.name, filter.as_deref()))
        .cloned()
        .collect();
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    if entries.is_empty() && is_exact_name(filter.as_deref()) {
        let missing = filter.unwrap_or_default();
        return Err(QuorixError::ResourceNotFound {
            resource_type: "index_template".to_owned(),
            resource_id: missing.clone(),
            reason: format!("index_template_missing_exception: [{missing}] missing"),
        });
    }
    let mut out = Map::new();
    for tpl in entries {
        out.insert(tpl.name.clone(), legacy_template_to_value(&tpl));
    }
    ok_json_value(StatusCode::OK, &Value::Object(out))
}

async fn op_delete_legacy_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = required_param(ctx, "name")?;
    let engine = Arc::clone(engine);
    blocking(move || {
        engine
            .delete_legacy_template(&name)
            .map_err(|err| match err {
                QuorixError::ResourceNotFound {
                    resource_type,
                    resource_id,
                    reason,
                } => QuorixError::ResourceNotFound {
                    resource_type,
                    resource_id,
                    reason: format!("__index_template_missing__: {reason}"),
                },
                other => other,
            })
    })
    .await?;
    ack_ok()
}

async fn op_exists_legacy_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = required_param(ctx, "name")?;
    let exists = engine
        .metadata_store()
        .current_state()
        .legacy_template(&name)
        .is_some();
    Ok(empty(if exists {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    }))
}

// ----- Aliases -----------------------------------------------------------------------------

async fn op_update_aliases(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let body = ctx.effective_body.clone();
    let engine = Arc::clone(engine);
    blocking(move || {
        let map = parse_body_object(&body)?;
        let Some(actions_val) = map.get("actions").and_then(Value::as_array) else {
            return Err(QuorixError::Parsing {
                reason: "POST /_aliases body must contain an [actions] array".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        };
        let state = engine.metadata_store().current_state();
        let mut actions = Vec::new();
        for item in actions_val {
            let Some(item_obj) = item.as_object() else {
                return Err(QuorixError::Parsing {
                    reason: "each element of [actions] must be a JSON object".to_owned(),
                    line: None,
                    col: None,
                    caused_by: None,
                });
            };
            if let Some(add) = item_obj.get("add").and_then(Value::as_object) {
                let alias = add
                    .get("alias")
                    .and_then(Value::as_str)
                    .ok_or_else(|| QuorixError::IllegalArgument {
                        reason: "alias action [add] requires [alias]".to_owned(),
                    })?
                    .to_owned();
                let indices = expand_action_indices(&state, add)?;
                let definition = parse_alias_definition(&Value::Object(add.clone()))?;
                for index in indices {
                    actions.push(AliasAction::Add {
                        index,
                        alias: alias.clone(),
                        definition: definition.clone(),
                    });
                }
            } else if let Some(remove) = item_obj.get("remove").and_then(Value::as_object) {
                let alias = remove
                    .get("alias")
                    .and_then(Value::as_str)
                    .ok_or_else(|| QuorixError::IllegalArgument {
                        reason: "alias action [remove] requires [alias]".to_owned(),
                    })?
                    .to_owned();
                let indices = expand_action_indices(&state, remove)?;
                for index in indices {
                    actions.push(AliasAction::Remove {
                        index,
                        alias: alias.clone(),
                    });
                }
            } else if let Some(remove_idx) = item_obj.get("remove_index").and_then(Value::as_object)
            {
                let indices = expand_action_indices(&state, remove_idx)?;
                for index in indices {
                    actions.push(AliasAction::RemoveIndex { index });
                }
            } else {
                return Err(QuorixError::IllegalArgument {
                    reason: "unsupported alias action (expected add, remove, or remove_index)"
                        .to_owned(),
                });
            }
        }
        engine.update_aliases(actions)
    })
    .await?;
    ack_ok()
}

fn expand_action_indices(
    state: &ClusterState,
    obj: &Map<String, Value>,
) -> QuorixResult<Vec<String>> {
    let raw = if let Some(idx) = obj.get("index") {
        parse_string_list(Some(idx), "index")?
    } else if let Some(idxs) = obj.get("indices") {
        parse_string_list(Some(idxs), "indices")?
    } else {
        return Err(QuorixError::IllegalArgument {
            reason: "alias action requires [index] or [indices]".to_owned(),
        });
    };
    let expr = raw.join(",");
    let resolved = resolve_targets(
        state,
        Some(&expr),
        TargetOptions {
            ignore_unavailable: false,
            allow_no_indices: false,
        },
    )?;
    Ok(resolved.indices)
}

/// Indices and alias of a `PUT _alias` request.
pub(crate) struct AliasTarget {
    /// Index expression.
    pub(crate) indices: String,
    /// Name of the alias.
    pub(crate) alias: String,
}

impl AliasTarget {
    /// Reads the target; `index` and `alias` in the body replace the names in the path.
    pub(crate) fn of(ctx: &HttpRequestContext) -> QuorixResult<Self> {
        let body = parse_body_object(&ctx.effective_body)?;
        let name = |member: &str, param: &str| {
            body.get(member)
                .and_then(Value::as_str)
                .or_else(|| ctx.matched.param(param))
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
        };
        let missing = |what: &str| QuorixError::IllegalArgument {
            reason: format!("[{what}] can't be empty"),
        };
        Ok(Self {
            indices: name("index", "index").ok_or_else(|| missing("indices"))?,
            alias: name("alias", "name").ok_or_else(|| missing("aliases"))?,
        })
    }
}

async fn op_put_alias(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let AliasTarget { indices, alias } = AliasTarget::of(ctx)?;
    let body = ctx.effective_body.clone();
    let engine = Arc::clone(engine);
    blocking(move || {
        let state = engine.metadata_store().current_state();
        let resolved = resolve_targets(
            &state,
            Some(&indices),
            TargetOptions {
                ignore_unavailable: false,
                allow_no_indices: false,
            },
        )?;
        let definition = if body.iter().all(u8::is_ascii_whitespace) {
            AliasDefinition::default()
        } else {
            let map = parse_body_object(&body)?;
            parse_alias_definition(&Value::Object(map))?
        };
        let actions: Vec<AliasAction> = resolved
            .indices
            .into_iter()
            .map(|index| AliasAction::Add {
                index,
                alias: alias.clone(),
                definition: definition.clone(),
            })
            .collect();
        engine.update_aliases(actions)
    })
    .await?;
    ack_ok()
}

async fn op_delete_alias(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let index_expr = required_param(ctx, "index")?;
    let alias_name = required_param(ctx, "name")?;
    let engine = Arc::clone(engine);
    blocking(move || {
        let state = engine.metadata_store().current_state();
        let resolved = resolve_targets(
            &state,
            Some(&index_expr),
            TargetOptions {
                ignore_unavailable: false,
                allow_no_indices: false,
            },
        )?;
        let actions: Vec<AliasAction> = resolved
            .indices
            .into_iter()
            .map(|index| AliasAction::Remove {
                index,
                alias: alias_name.clone(),
            })
            .collect();
        engine.update_aliases(actions)
    })
    .await?;
    ack_ok()
}

async fn op_get_alias(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let index_expr = ctx.matched.param("index").map(str::to_owned);
    let alias_filter = ctx.matched.param("name").map(str::to_owned);
    let state = engine.metadata_store().current_state();
    let target_indices = match index_expr.as_deref() {
        Some(expr) => {
            resolve_targets(
                &state,
                Some(expr),
                TargetOptions {
                    ignore_unavailable: false,
                    allow_no_indices: true,
                },
            )?
            .indices
        }
        None => {
            let mut all: Vec<String> = state.indices_by_name.keys().cloned().collect();
            all.sort();
            all
        }
    };

    let mut out = Map::new();
    let mut matched_any_alias = false;
    for idx_name in target_indices {
        let aliases = state.aliases_for_index(&idx_name);
        let filtered: Map<String, Value> = aliases
            .into_iter()
            .filter(|(a_name, _)| matches_filter(a_name, alias_filter.as_deref()))
            .map(|(a_name, def)| (a_name, alias_def_to_value(&def)))
            .collect();
        if !filtered.is_empty() || alias_filter.is_none() {
            if !filtered.is_empty() {
                matched_any_alias = true;
            }
            out.insert(idx_name, json!({ "aliases": Value::Object(filtered) }));
        }
    }

    if !matched_any_alias && is_exact_name(alias_filter.as_deref()) {
        let missing = alias_filter.unwrap_or_default();
        return ok_json_value(
            StatusCode::NOT_FOUND,
            &json!({ "error": format!("alias [{missing}] missing"), "status": 404 }),
        );
    }

    ok_json_value(StatusCode::OK, &Value::Object(out))
}

async fn op_exists_alias(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let index_expr = ctx.matched.param("index").map(str::to_owned);
    let alias_filter = required_param(ctx, "name")?;
    let state = engine.metadata_store().current_state();
    let exists = match index_expr.as_deref() {
        Some(expr) => resolve_targets(
            &state,
            Some(expr),
            TargetOptions {
                ignore_unavailable: true,
                allow_no_indices: true,
            },
        )
        .map(|resolved| {
            resolved.indices.iter().any(|idx| {
                state
                    .aliases_for_index(idx)
                    .keys()
                    .any(|a| matches_filter(a, Some(&alias_filter)))
            })
        })
        .unwrap_or(false),
        None => state
            .aliases
            .keys()
            .any(|a| matches_filter(a, Some(&alias_filter))),
    };
    Ok(empty(if exists {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    }))
}

trait PipeOk {
    fn pipe_ok(self) -> QuorixResult<Resp>;
}

impl PipeOk for Resp {
    fn pipe_ok(self) -> QuorixResult<Resp> {
        Ok(self)
    }
}
