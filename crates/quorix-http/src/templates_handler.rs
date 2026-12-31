//! HTTP handlers for composable `_index_template`, `_component_template`, legacy `_template`,
//! `_aliases`, and `_alias` endpoints.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use hyper::body::Bytes;
use hyper::{Response, StatusCode};
use quorix_common::{
    AliasDefinition, ClusterState, ComponentTemplate, DataStreamSpec, IndexTemplate,
    LegacyIndexTemplate, QuorixError, QuorixResult, TemplateBody, wildcard_match,
};
use quorix_index::ResolvedTemplate;
use serde_json::{Map, Value, json};

use crate::engine::SingleNodeEngine;
use crate::server::{FullBytesBody, HttpRequestContext, json_response};

pub(crate) type Resp = Response<FullBytesBody>;

pub(crate) async fn blocking<T, Fun>(f: Fun) -> QuorixResult<T>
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

pub(crate) fn ok_json_value(status: StatusCode, value: &Value) -> QuorixResult<Resp> {
    let bytes = serde_json::to_vec(value).map_err(|err| QuorixError::Internal {
        reason: format!("failed to serialize template/alias response: {err}"),
        caused_by: None,
    })?;
    Ok(json_response(status, Bytes::from(bytes)))
}

pub(crate) fn ack_ok() -> QuorixResult<Resp> {
    ok_json_value(StatusCode::OK, &json!({ "acknowledged": true }))
}

pub(crate) fn empty(status: StatusCode) -> Resp {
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

pub(crate) fn parse_body_object(body: &[u8]) -> QuorixResult<Map<String, Value>> {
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
    crate::index_settings::validate_template_settings(obj.get("settings"))?;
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

pub(crate) fn alias_def_to_value(def: &AliasDefinition) -> Value {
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

/// The settings of a template as `GET` prints them: strings, nested under `index` or flat.
fn normalize_settings_json_for_output(raw: &str, flat_keys: bool) -> Option<Value> {
    let Value::Object(parsed) = serde_json::from_str::<Value>(raw).ok()? else {
        return None;
    };
    let flat: BTreeMap<String, Value> = quorix_index::flatten_index_settings(&parsed)
        .into_iter()
        .map(|(key, value)| (key, quorix_index::setting_text(&value)))
        .collect();
    if flat_keys {
        return Some(Value::Object(flat.into_iter().collect()));
    }
    let nested = quorix_index::nest_settings(&flat);
    Some(if nested.is_empty() {
        json!({ "index": {} })
    } else {
        Value::Object(nested)
    })
}

/// Whether the request asks for settings as flat `index.x` keys.
fn flat_settings(ctx: &HttpRequestContext) -> bool {
    ctx.query
        .extra
        .get("flat_settings")
        .is_some_and(|value| value.is_empty() || value == "true")
}

fn template_body_to_value(body: &TemplateBody) -> Value {
    let mut obj = Map::new();
    if let Some(s) = &body.settings_json
        && let Some(parsed) = normalize_settings_json_for_output(s, false)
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

fn resolved_template_to_value(resolved: &ResolvedTemplate, flat: bool) -> Value {
    let mut obj = Map::new();
    if let Some(s) = &resolved.settings_json
        && let Some(parsed) = normalize_settings_json_for_output(s, flat)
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

fn legacy_template_to_value(tpl: &LegacyIndexTemplate, flat: bool) -> Value {
    let mut obj = Map::new();
    obj.insert("order".to_owned(), json!(tpl.order));
    obj.insert("index_patterns".to_owned(), json!(tpl.index_patterns));
    obj.insert(
        "settings".to_owned(),
        tpl.settings_json
            .as_deref()
            .and_then(|raw| normalize_settings_json_for_output(raw, flat))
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

/// A lookup by name that finds nothing answers `404`; one without a name never does.
fn lookup_status(ctx: &HttpRequestContext, nothing_found: bool) -> StatusCode {
    if nothing_found && ctx.matched.param("name").is_some() {
        StatusCode::NOT_FOUND
    } else {
        StatusCode::OK
    }
}

fn missing_template(name: &str) -> QuorixError {
    QuorixError::ResourceNotFound {
        resource_type: "index_template".to_owned(),
        resource_id: name.to_owned(),
        reason: format!("__index_template_missing__: index_template [{name}] missing"),
    }
}

fn as_missing(err: QuorixError) -> QuorixError {
    match err {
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
    }
}

/// The templates a delete request names: patterns expand over the existing names and must
/// match something.
fn expand_delete_names(requested: &str, existing: &[String]) -> QuorixResult<Vec<String>> {
    let mut out: Vec<String> = Vec::new();
    for part in requested
        .split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
    {
        if part.contains('*') {
            let before = out.len();
            out.extend(
                existing
                    .iter()
                    .filter(|name| wildcard_match(part, name))
                    .cloned(),
            );
            // Only the lone `*` may find nothing; OpenSearch refuses every other pattern.
            if out.len() == before && requested != "*" {
                return Err(missing_template(part));
            }
        } else {
            out.push(part.to_owned());
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    out.retain(|name| seen.insert(name.clone()));
    Ok(out)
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
        "indices.update_aliases" => crate::alias_api::op_update_aliases(engine, ctx).await,
        "indices.put_alias" => crate::alias_api::op_put_alias(engine, ctx).await,
        "indices.get_alias" => crate::alias_api::op_get_alias(engine, ctx).await,
        "indices.delete_alias" => crate::alias_api::op_delete_alias(engine, ctx).await,
        "indices.exists_alias" => crate::alias_api::op_exists_alias(engine, ctx).await,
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
    let create = ctx
        .query
        .extra
        .get("create")
        .is_some_and(|value| value.is_empty() || value == "true");
    let engine = Arc::clone(engine);
    blocking(move || {
        let map = parse_body_object(&body)?;
        crate::template_checks::check_component_keys(&map)?;
        if !map.contains_key("template") {
            return Err(QuorixError::IllegalArgument {
                reason: "Required [template]".to_owned(),
            });
        }
        let state = engine.metadata_store().current_state();
        if create && state.component_template(&name).is_some() {
            return Err(QuorixError::IllegalArgument {
                reason: format!("component template [{name}] already exists"),
            });
        }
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
            resource_type: String::new(),
            resource_id: missing.clone(),
            reason: format!("component template matching [{missing}] not found"),
        });
    }
    let items: Vec<Value> = entries
        .iter()
        .map(|tpl| component_template_to_value(tpl))
        .collect();
    let status = lookup_status(ctx, items.is_empty());
    ok_json_value(status, &json!({ "component_templates": items }))
}

async fn op_delete_component_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = required_param(ctx, "name")?;
    let engine = Arc::clone(engine);
    blocking(move || {
        let existing: Vec<String> = engine
            .metadata_store()
            .current_state()
            .component_templates
            .keys()
            .cloned()
            .collect();
        for name in expand_delete_names(&name, &existing)? {
            engine
                .delete_component_template(&name)
                .map_err(as_missing)?;
        }
        Ok(())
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
        .component_templates
        .keys()
        .any(|existing| matches_filter(existing, Some(&name)));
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
    let create = ctx
        .query
        .extra
        .get("create")
        .is_some_and(|value| value.is_empty() || value == "true");
    let engine = Arc::clone(engine);
    blocking(move || {
        if create
            && engine
                .metadata_store()
                .current_state()
                .index_template(&name)
                .is_some()
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!("index template [{name}] already exists"),
            });
        }
        let map = parse_body_object(&body)?;
        for key in map.keys() {
            if !matches!(
                key.as_str(),
                "index_patterns"
                    | "template"
                    | "composed_of"
                    | "priority"
                    | "version"
                    | "_meta"
                    | "data_stream"
                    | "allow_auto_create"
            ) {
                return Err(QuorixError::Parsing {
                    reason: format!(
                        "{}Unknown field [{key}] in index template",
                        crate::sax::parser::XCONTENT_PARSE_PREFIX
                    ),
                    line: None,
                    col: None,
                    caused_by: None,
                });
            }
        }
        crate::template_checks::check_template_keys(map.get("template"), "index_template")?;
        if !map.contains_key("index_patterns") {
            return Err(QuorixError::IllegalArgument {
                reason: "Required [index_patterns]".to_owned(),
            });
        }
        if map
            .get("priority")
            .and_then(Value::as_i64)
            .is_some_and(|priority| priority < 0)
        {
            return Err(QuorixError::ActionRequestValidation {
                reason: "Validation Failed: 1: index template priority must be >= 0;".to_owned(),
            });
        }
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
            resource_type: String::new(),
            resource_id: missing.clone(),
            reason: format!("index template matching [{missing}] not found"),
        });
    }
    let items: Vec<Value> = entries
        .iter()
        .map(|tpl| index_template_to_value(tpl))
        .collect();
    let status = lookup_status(ctx, items.is_empty());
    ok_json_value(status, &json!({ "index_templates": items }))
}

async fn op_delete_index_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = required_param(ctx, "name")?;
    let engine = Arc::clone(engine);
    blocking(move || {
        let existing: Vec<String> = engine
            .metadata_store()
            .current_state()
            .index_templates
            .keys()
            .cloned()
            .collect();
        for name in expand_delete_names(&name, &existing)? {
            engine.delete_index_template(&name).map_err(as_missing)?;
        }
        Ok(())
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
        .index_templates
        .keys()
        .any(|existing| matches_filter(existing, Some(&name)));
    Ok(empty(if exists {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    }))
}

/// The template named in the body of a simulate request, if there is a body.
fn simulated_template(name: &str, body: &[u8]) -> QuorixResult<Option<IndexTemplate>> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(None);
    }
    let map = parse_body_object(body)?;
    if !map.contains_key("index_patterns") {
        return Err(QuorixError::IllegalArgument {
            reason: "Required [index_patterns]".to_owned(),
        });
    }
    Ok(Some(IndexTemplate {
        name: name.to_owned(),
        index_patterns: parse_string_list(map.get("index_patterns"), "index_patterns")?,
        priority: map.get("priority").and_then(Value::as_u64).unwrap_or(0),
        composed_of: parse_string_list(map.get("composed_of"), "composed_of")?,
        template: parse_template_body(map.get("template"))?,
        version: map.get("version").and_then(Value::as_i64),
        meta_json: opt_obj_to_json(map.get("_meta"))?,
        allow_auto_create: map.get("allow_auto_create").and_then(Value::as_bool),
        data_stream: parse_data_stream_spec(map.get("data_stream"))?,
    }))
}

/// The templates, composable and legacy, whose patterns overlap `patterns` apart from
/// `candidate`, sorted by name.
fn overlapping_templates(state: &ClusterState, candidate: &str, patterns: &[String]) -> Value {
    let mut found: BTreeMap<&str, &[String]> = BTreeMap::new();
    for tpl in state.legacy_templates.values() {
        if quorix_common::patterns_actually_overlap(patterns, &tpl.index_patterns) {
            found.insert(tpl.name.as_str(), tpl.index_patterns.as_slice());
        }
    }
    for tpl in state.index_templates.values() {
        if tpl.name != candidate
            && quorix_common::patterns_actually_overlap(patterns, &tpl.index_patterns)
        {
            found.insert(tpl.name.as_str(), tpl.index_patterns.as_slice());
        }
    }
    Value::Array(
        found
            .into_iter()
            .map(|(name, patterns)| json!({ "name": name, "index_patterns": patterns }))
            .collect(),
    )
}

fn with_template(state: &ClusterState, tpl: &IndexTemplate) -> Arc<ClusterState> {
    let mut next = state.clone();
    let mut templates = (*next.index_templates).clone();
    templates.insert(tpl.name.clone(), Arc::new(tpl.clone()));
    next.index_templates = Arc::new(templates);
    Arc::new(next)
}

/// Reports whether `default_search` and `default_search_quote` analyzers exist in `settings.extra`.
pub(crate) fn default_search_analyzer_flags(extra: &BTreeMap<String, String>) -> (bool, bool) {
    let Some(raw) = extra.get("__quorix_analysis") else {
        return (false, false);
    };
    let Ok(analysis) = serde_json::from_str::<Value>(raw) else {
        return (false, false);
    };
    let analyzers = analysis.get("analyzer").and_then(Value::as_object);
    (
        analyzers.is_some_and(|a| a.contains_key("default_search")),
        analyzers.is_some_and(|a| a.contains_key("default_search_quote")),
    )
}

fn default_search_flags_in_settings(raw: &str) -> (bool, bool) {
    let Ok(Value::Object(settings)) = serde_json::from_str::<Value>(raw) else {
        return (false, false);
    };
    let analyzers = settings
        .get("index")
        .and_then(|v| v.get("analysis"))
        .or_else(|| settings.get("analysis"))
        .and_then(|v| v.get("analyzer"))
        .and_then(Value::as_object);
    (
        analyzers.is_some_and(|a| a.contains_key("default_search")),
        analyzers.is_some_and(|a| a.contains_key("default_search_quote")),
    )
}

/// Normalizes a composed template mapping through the same parser and renderer as index creation.
fn normalize_simulated_template(mut resolved: ResolvedTemplate) -> QuorixResult<ResolvedTemplate> {
    let Some(raw_mappings) = resolved.mappings_json.as_deref() else {
        return Ok(resolved);
    };
    let trimmed = raw_mappings.trim();
    if trimmed.is_empty() || trimmed == "{}" {
        return Ok(resolved);
    }
    let body = format!(r#"{{"mappings":{trimmed}}}"#);
    let mapping =
        quorix_index::parse_create_index_mapping_from_template("_simulate", body.as_bytes())?;
    let (has_ds, has_dsq) = resolved
        .settings_json
        .as_deref()
        .map(default_search_flags_in_settings)
        .unwrap_or((false, false));
    resolved.mappings_json = Some(quorix_index::render_mapping_json_with_analyzers(
        &mapping, has_ds, has_dsq,
    )?);
    Ok(resolved)
}

async fn op_simulate_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = ctx.matched.param("name").map(str::to_owned);
    let state = engine.metadata_store().current_state();
    let flat = flat_settings(ctx);
    let (state, tpl) = match simulated_template(
        name.as_deref().unwrap_or("_simulated_"),
        &ctx.effective_body,
    )? {
        Some(tpl) => (with_template(&state, &tpl), tpl),
        None => {
            let tpl_name = name.unwrap_or_default();
            let tpl = state
                .index_template(&tpl_name)
                .map(|tpl| (**tpl).clone())
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("unable to simulate template [{tpl_name}] that does not exist"),
                })?;
            (state, tpl)
        }
    };
    let resolved = normalize_simulated_template(quorix_index::resolve_composable(&state, &tpl))?;
    ok_json_value(
        StatusCode::OK,
        &json!({
            "template": resolved_template_to_value(&resolved, flat),
            "overlapping": overlapping_templates(&state, &tpl.name, &tpl.index_patterns),
        }),
    )
}

async fn op_simulate_index_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let index_name = required_param(ctx, "name")?;
    let state = engine.metadata_store().current_state();
    let flat = flat_settings(ctx);
    let state = match simulated_template("simulate_index_template", &ctx.effective_body)? {
        Some(tpl) => with_template(&state, &tpl),
        None => state,
    };
    let winner = state
        .index_templates
        .values()
        .filter(|tpl| {
            tpl.index_patterns
                .iter()
                .any(|pattern| wildcard_match(pattern, &index_name))
        })
        .max_by(|a, b| (a.priority, &a.name).cmp(&(b.priority, &b.name)))
        .cloned();
    let Some(winner) = winner else {
        return ok_json_value(StatusCode::OK, &json!({}));
    };
    let resolved = normalize_simulated_template(quorix_index::resolve_composable(&state, &winner))?;
    ok_json_value(
        StatusCode::OK,
        &json!({
            "template": resolved_template_to_value(&resolved, flat),
            "overlapping": overlapping_templates(&state, &winner.name, &winner.index_patterns),
        }),
    )
}

// ----- Legacy Templates --------------------------------------------------------------------

async fn op_put_legacy_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = required_param(ctx, "name")?;
    let body = ctx.effective_body.clone();
    let create = ctx
        .query
        .extra
        .get("create")
        .is_some_and(|value| value.is_empty() || value == "true");
    let engine = Arc::clone(engine);
    blocking(move || {
        if create
            && engine
                .metadata_store()
                .current_state()
                .legacy_template(&name)
                .is_some()
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!("index_template [{name}] already exists"),
            });
        }
        let map = parse_body_object(&body)?;
        if let Some(key) = map.keys().find(|key| {
            !matches!(
                key.as_str(),
                "index_patterns"
                    | "template"
                    | "order"
                    | "version"
                    | "settings"
                    | "mappings"
                    | "aliases"
            )
        }) {
            return Err(QuorixError::ParseException {
                reason: format!("unknown key [{key}] in the template "),
                caused_by: None,
            });
        }
        let patterns = if map.contains_key("index_patterns") {
            parse_string_list(map.get("index_patterns"), "index_patterns")?
        } else {
            parse_string_list(map.get("template"), "template")?
        };
        if patterns.is_empty() {
            return Err(QuorixError::ActionRequestValidation {
                reason: "Validation Failed: 1: index patterns are missing;".to_owned(),
            });
        }
        crate::index_settings::validate_template_settings(map.get("settings"))?;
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
    let status = lookup_status(ctx, entries.is_empty());
    let mut out = Map::new();
    for tpl in entries {
        out.insert(
            tpl.name.clone(),
            legacy_template_to_value(&tpl, flat_settings(ctx)),
        );
    }
    ok_json_value(status, &Value::Object(out))
}

async fn op_delete_legacy_template(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = required_param(ctx, "name")?;
    let engine = Arc::clone(engine);
    blocking(move || {
        let existing: Vec<String> = engine
            .metadata_store()
            .current_state()
            .legacy_templates
            .keys()
            .cloned()
            .collect();
        for name in expand_delete_names(&name, &existing)? {
            engine.delete_legacy_template(&name).map_err(as_missing)?;
        }
        Ok(())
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
        .legacy_templates
        .keys()
        .any(|existing| matches_filter(existing, Some(&name)));
    Ok(empty(if exists {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    }))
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

trait PipeOk {
    fn pipe_ok(self) -> QuorixResult<Resp>;
}

impl PipeOk for Resp {
    fn pipe_ok(self) -> QuorixResult<Resp> {
        Ok(self)
    }
}
