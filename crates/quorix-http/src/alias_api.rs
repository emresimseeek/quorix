//! `_aliases`, `PUT/DELETE/GET/HEAD _alias`: alias actions resolved the way OpenSearch does
//! (open indices only, alias names are not indices, wildcard and exclusion patterns on alias
//! names, `must_exist`) and applied as one atomic cluster state change.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use hyper::StatusCode;
use quorix_common::{
    AliasAction, AliasDefinition, ClusterState, QuorixError, QuorixResult, wildcard_match,
};
use quorix_index::{IndicesOptions, resolve_indices_with};
use serde_json::{Map, Value, json};

use crate::engine::SingleNodeEngine;
use crate::server::HttpRequestContext;
use crate::templates_handler::{
    Resp, ack_ok, alias_def_to_value, blocking, empty, ok_json_value, parse_body_object,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Add,
    Remove,
    RemoveIndex,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Remove => "remove",
            Self::RemoveIndex => "remove_index",
        }
    }
}

/// One parsed alias action.
struct Spec {
    kind: Kind,
    indices: Vec<String>,
    aliases: Vec<String>,
    definition: AliasDefinition,
    must_exist: Option<bool>,
}

fn bad(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

fn parse_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

fn names_of(value: &Value, field: &str, plural: bool) -> QuorixResult<Vec<String>> {
    let items: Vec<&Value> = match value {
        Value::Array(items) if plural => items.iter().collect(),
        Value::Array(_) => return Err(parse_error(format!("[{field}] must be a string"))),
        other => vec![other],
    };
    if plural && items.is_empty() {
        return Err(bad(format!("[{field}] can't be empty")));
    }
    items
        .into_iter()
        .map(|item| match item.as_str() {
            Some("") if plural => Err(bad(format!("[{field}] can't contain empty string"))),
            Some("") => Err(bad(format!("[{field}] can't be empty string"))),
            Some(text) => crate::index_date_math::resolve_text(text),
            None => Err(parse_error(format!("[{field}] must be a string"))),
        })
        .collect()
}

fn text_of(value: &Value, field: &str) -> QuorixResult<Option<String>> {
    match value {
        Value::Null => Ok(None),
        Value::String(text) => Ok(Some(text.clone())),
        Value::Number(number) => Ok(Some(number.to_string())),
        Value::Bool(flag) => Ok(Some(flag.to_string())),
        _ => Err(parse_error(format!(
            "[{field}] must be a string or a number"
        ))),
    }
}

fn flag_of(value: &Value, field: &str) -> QuorixResult<Option<bool>> {
    match value {
        Value::Null => Ok(None),
        Value::Bool(flag) => Ok(Some(*flag)),
        _ => Err(parse_error(format!("[{field}] must be a boolean"))),
    }
}

/// Reads the fields of one `add`, `remove` or `remove_index` object.
fn parse_spec(kind: Kind, obj: &Map<String, Value>) -> QuorixResult<Spec> {
    let mut spec = Spec {
        kind,
        indices: Vec::new(),
        aliases: Vec::new(),
        definition: AliasDefinition::default(),
        must_exist: None,
    };
    let (mut routing, mut index_routing, mut search_routing) = (None, None, None);
    let (mut have_index, mut have_alias) = (false, false);
    for (field, value) in obj {
        let unsupported = || bad(format!("[{field}] is unsupported for [{}]", kind.name()));
        match field.as_str() {
            "index" | "indices" => {
                if have_index {
                    return Err(bad("Only one of [index] and [indices] is supported"));
                }
                have_index = true;
                spec.indices = names_of(value, field, field == "indices")?;
            }
            "alias" | "aliases" => {
                if kind == Kind::RemoveIndex {
                    return Err(unsupported());
                }
                if have_alias {
                    return Err(bad("Only one of [alias] and [aliases] is supported"));
                }
                have_alias = true;
                spec.aliases = names_of(value, field, field == "aliases")?;
            }
            "filter" if kind == Kind::Add => match value {
                Value::Null => {}
                Value::Object(map) if map.is_empty() => {}
                Value::Object(_) => {
                    spec.definition.filter = Some(value.to_string());
                }
                _ => return Err(parse_error("Problems parsing [filter]")),
            },
            "routing" if kind == Kind::Add => routing = text_of(value, field)?,
            "index_routing" | "indexRouting" | "index-routing" if kind == Kind::Add => {
                index_routing = text_of(value, field)?;
            }
            "search_routing" | "searchRouting" | "search-routing" if kind == Kind::Add => {
                search_routing = text_of(value, field)?;
            }
            "is_write_index" if kind == Kind::Add => {
                spec.definition.is_write_index = flag_of(value, field)?;
            }
            "is_hidden" if kind == Kind::Add => {
                spec.definition.is_hidden = flag_of(value, field)?;
            }
            "must_exist" if kind == Kind::Remove => spec.must_exist = flag_of(value, field)?,
            _ => {
                return Err(parse_error(format!(
                    "[{}] unknown field [{field}]",
                    kind.name()
                )));
            }
        }
    }
    spec.definition.index_routing = index_routing
        .or_else(|| routing.clone())
        .filter(|r| !r.is_empty());
    spec.definition.search_routing = search_routing.or(routing).filter(|r| !r.is_empty());
    Ok(spec)
}

fn validate(spec: &Spec) -> QuorixResult<()> {
    if spec.indices.is_empty() {
        return Err(QuorixError::Parsing {
            reason: format!(
                "{}One of [index] or [indices] is required",
                crate::sax::parser::XCONTENT_PARSE_PREFIX
            ),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    if spec.kind != Kind::RemoveIndex && spec.aliases.is_empty() {
        return Err(QuorixError::Parsing {
            reason: format!(
                "{}One of [alias] or [aliases] is required",
                crate::sax::parser::XCONTENT_PARSE_PREFIX
            ),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    Ok(())
}

fn parse_actions(body: &[u8]) -> QuorixResult<Vec<Spec>> {
    let map = parse_body_object(body)?;
    let Some(items) = map.get("actions").and_then(Value::as_array) else {
        return Err(bad("POST /_aliases body must contain an [actions] array"));
    };
    if items.is_empty() {
        return Err(bad("No action specified"));
    }
    let mut specs = Vec::with_capacity(items.len());
    for item in items {
        let Some(entry) = item.as_object() else {
            return Err(parse_error(
                "each element of [actions] must be a JSON object",
            ));
        };
        let mut found: Option<(Kind, &Map<String, Value>)> = None;
        for (key, value) in entry {
            let kind = match key.as_str() {
                "add" => Kind::Add,
                "remove" => Kind::Remove,
                "remove_index" => Kind::RemoveIndex,
                other => {
                    return Err(QuorixError::Parsing {
                        reason: format!(
                            "{}[aliases] failed to parse field [actions]",
                            crate::sax::parser::XCONTENT_PARSE_PREFIX
                        ),
                        line: None,
                        col: None,
                        caused_by: Some(Box::new(quorix_common::CausedBy::new(
                            "x_content_parse_exception",
                            format!("[alias_action] unknown field [{other}]"),
                        ))),
                    });
                }
            };
            let Some(obj) = value.as_object() else {
                return Err(parse_error(format!("[{key}] must be an object")));
            };
            if found.replace((kind, obj)).is_some() {
                return Err(bad("Too many operations declared on operation entry"));
            }
        }
        let Some((kind, obj)) = found else {
            return Err(parse_error(
                "alias action must declare one of [add], [remove] or [remove_index]",
            ));
        };
        specs.push(parse_spec(kind, obj)?);
    }
    Ok(specs)
}

fn aliases_not_found(names: &[String]) -> QuorixError {
    let joined = names.join(",");
    QuorixError::ResourceNotFound {
        resource_type: "aliases".to_owned(),
        resource_id: joined.clone(),
        reason: format!("aliases [{joined}] missing"),
    }
}

/// Whether `alias` is selected by `patterns` (`-` excludes, `_all` and `*` match everything).
fn selected_by(patterns: &[String], alias: &str) -> bool {
    if patterns.is_empty() {
        return true;
    }
    let mut matched = false;
    for pattern in patterns {
        match pattern.strip_prefix('-') {
            Some(exclude) => {
                if matched {
                    matched = !wildcard_match(exclude, alias);
                }
            }
            None => {
                if !matched {
                    matched = pattern == "_all" || wildcard_match(pattern, alias);
                }
            }
        }
    }
    matched
}

fn action_options() -> IndicesOptions {
    IndicesOptions {
        allow_no_indices: false,
        ignore_aliases: true,
        allow_data_streams: false,
        ..IndicesOptions::strict_expand_open()
    }
}

/// Turns the specs into cluster state actions: removals of indices first, then the rest.
fn plan(state: &ClusterState, specs: &[Spec]) -> QuorixResult<Vec<AliasAction>> {
    let opts = action_options();
    let mut removals = Vec::new();
    let mut changes = Vec::new();
    let mut any_action = false;
    // (index, alias) pairs as the request leaves them, to skip a remove that is already done.
    let mut overlay: BTreeMap<(String, String), bool> = BTreeMap::new();
    let present = |overlay: &BTreeMap<(String, String), bool>, index: &str, alias: &str| {
        overlay
            .get(&(index.to_owned(), alias.to_owned()))
            .copied()
            .unwrap_or_else(|| state.alias(alias).is_some_and(|b| b.contains_key(index)))
    };
    for spec in specs {
        validate(spec)?;
        let resolved = resolve_indices_with(state, Some(&spec.indices.join(",")), &opts)?;
        for index in &resolved {
            if let Some(ds) = state
                .data_streams
                .values()
                .find(|ds| ds.backing_indices.contains(index))
            {
                return Err(bad(format!(
                    "The provided expressions [{}] match a backing index belonging to data stream [{}]. Data streams and their backing indices don't support aliases.",
                    spec.indices.join(","),
                    ds.name
                )));
            }
        }
        for index in resolved {
            match spec.kind {
                Kind::Add => {
                    for alias in &spec.aliases {
                        any_action = true;
                        overlay.insert((index.clone(), alias.clone()), true);
                        changes.push(AliasAction::Add {
                            index: index.clone(),
                            alias: alias.clone(),
                            definition: spec.definition.clone(),
                        });
                    }
                }
                Kind::Remove => {
                    let existing: BTreeSet<String> = state
                        .aliases_for_index(&index)
                        .into_keys()
                        .filter(|alias| selected_by(&spec.aliases, alias))
                        .collect();
                    let names: Vec<String> = match spec.must_exist {
                        Some(false) => spec.aliases.clone(),
                        Some(true) => {
                            if existing.is_empty() {
                                return Err(aliases_not_found(&spec.aliases));
                            }
                            let missing: Vec<String> = spec
                                .aliases
                                .iter()
                                .filter(|wanted| {
                                    !existing.iter().any(|alias| wildcard_match(wanted, alias))
                                })
                                .cloned()
                                .collect();
                            if !missing.is_empty() {
                                return Err(aliases_not_found(&missing));
                            }
                            existing.into_iter().collect()
                        }
                        None => existing.into_iter().collect(),
                    };
                    for alias in names {
                        any_action = true;
                        if present(&overlay, &index, &alias) {
                            overlay.insert((index.clone(), alias.clone()), false);
                            changes.push(AliasAction::Remove {
                                index: index.clone(),
                                alias,
                            });
                        }
                    }
                }
                Kind::RemoveIndex => {
                    any_action = true;
                    removals.push(AliasAction::RemoveIndex { index });
                }
            }
        }
    }
    if !any_action && !specs.is_empty() {
        let originals: BTreeSet<String> = specs
            .iter()
            .flat_map(|spec| spec.aliases.iter().cloned())
            .collect();
        return Err(aliases_not_found(
            &originals.into_iter().collect::<Vec<_>>(),
        ));
    }
    removals.extend(changes);
    Ok(removals)
}

fn apply(engine: &SingleNodeEngine, specs: &[Spec]) -> QuorixResult<()> {
    let state = engine.metadata_store().current_state();
    let actions = plan(&state, specs)?;
    if actions.is_empty() {
        return Ok(());
    }
    engine.update_aliases(actions)
}

pub(crate) async fn op_update_aliases(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let body = ctx.effective_body.clone();
    let engine = Arc::clone(engine);
    blocking(move || apply(&engine, &parse_actions(&body)?)).await?;
    ack_ok()
}

fn split_names(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect()
}

pub(crate) async fn op_put_alias(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let mut indices = split_names(ctx.matched.param("index").unwrap_or_default());
    let mut alias = ctx.matched.param("name").map(str::to_owned);
    let mut fields = Map::new();
    if !ctx.effective_body.iter().all(u8::is_ascii_whitespace) {
        let body = parse_body_object(&ctx.effective_body)?;
        for (field, value) in body {
            match (field.as_str(), &value) {
                ("index", Value::String(text)) => indices = split_names(text),
                ("alias", Value::String(text)) => alias = Some(text.clone()),
                ("index" | "alias", _) => {
                    return Err(parse_error(format!("[{field}] must be a string")));
                }
                ("filter", Value::Object(_)) => {
                    fields.insert(field, value);
                }
                (_, Value::Object(_)) => return Err(bad(format!("unknown field [{field}]"))),
                (_, Value::Array(_)) => {}
                (
                    "routing" | "index_routing" | "indexRouting" | "index-routing"
                    | "search_routing" | "searchRouting" | "search-routing" | "is_write_index"
                    | "is_hidden",
                    _,
                ) => {
                    fields.insert(field, value);
                }
                _ => return Err(bad(format!("unknown field [{field}]"))),
            }
        }
    }
    if indices.is_empty() {
        return Err(bad("[indices] can't be empty"));
    }
    let alias = alias
        .filter(|name| !name.is_empty())
        .ok_or_else(|| bad("[alias] can't be empty string"))?;
    fields.insert("indices".to_owned(), json!(indices));
    fields.insert("alias".to_owned(), json!(alias));
    let spec = parse_spec(Kind::Add, &fields)?;
    let engine = Arc::clone(engine);
    blocking(move || apply(&engine, &[spec])).await?;
    ack_ok()
}

pub(crate) async fn op_delete_alias(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let indices = split_names(ctx.matched.param("index").unwrap_or_default());
    let aliases = split_names(ctx.matched.param("name").unwrap_or_default());
    let spec = Spec {
        kind: Kind::Remove,
        indices,
        aliases,
        definition: AliasDefinition::default(),
        must_exist: None,
    };
    let engine = Arc::clone(engine);
    blocking(move || apply(&engine, &[spec])).await?;
    ack_ok()
}

/// The aliases a `GET _alias` request finds, per index, and the names it asked for in vain.
struct Found {
    per_index: BTreeMap<String, BTreeMap<String, AliasDefinition>>,
    missing: Vec<String>,
}

fn find_aliases(state: &ClusterState, ctx: &HttpRequestContext) -> QuorixResult<Found> {
    let name_param = ctx.matched.param("name");
    let requested: Vec<String> = match name_param {
        None | Some("_all") => Vec::new(),
        Some(raw) => split_names(raw),
    };
    let explicit = name_param.is_some();
    let opts = IndicesOptions {
        expand_closed: true,
        expand_hidden: true,
        allow_data_streams: false,
        ..IndicesOptions::strict_expand_open()
    }
    .with_params(|name| ctx.query.extra.get(name).cloned())?;
    let indices = resolve_indices_with(state, ctx.matched.param("index"), &opts)?;
    let mut per_index = BTreeMap::new();
    for index in indices {
        let aliases: BTreeMap<String, AliasDefinition> = state
            .aliases_for_index(&index)
            .into_iter()
            .filter(|(alias, _)| selected_by(&requested, alias))
            .collect();
        if !explicit || !aliases.is_empty() {
            per_index.insert(index, aliases);
        }
    }
    let returned: BTreeSet<&String> = per_index.values().flat_map(BTreeMap::keys).collect();
    let first_wildcard = requested
        .iter()
        .position(|name| name.contains('*'))
        .unwrap_or(requested.len());
    let mut missing = BTreeSet::new();
    for (i, name) in requested.iter().enumerate() {
        if name == "_all" || name.contains('*') || (i > first_wildcard && name.starts_with('-')) {
            continue;
        }
        let excluded = requested
            .iter()
            .skip((i + 1).max(first_wildcard))
            .filter_map(|later| later.strip_prefix('-'))
            .any(|pattern| pattern == "_all" || wildcard_match(pattern, name));
        if !excluded && !returned.contains(name) {
            missing.insert(name.clone());
        }
    }
    Ok(Found {
        per_index,
        missing: missing.into_iter().collect(),
    })
}

pub(crate) async fn op_get_alias(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let state = engine.metadata_store().current_state();
    let found = find_aliases(&state, ctx)?;
    let mut out = Map::new();
    let status = if found.missing.is_empty() {
        StatusCode::OK
    } else {
        let list = found.missing.join(",");
        let message = if found.missing.len() == 1 {
            format!("alias [{list}] missing")
        } else {
            format!("aliases [{list}] missing")
        };
        out.insert("error".to_owned(), Value::String(message));
        out.insert("status".to_owned(), json!(404));
        StatusCode::NOT_FOUND
    };
    for (index, aliases) in found.per_index {
        let rendered: Map<String, Value> = aliases
            .iter()
            .map(|(name, def)| (name.clone(), alias_def_to_value(def)))
            .collect();
        out.insert(index, json!({ "aliases": rendered }));
    }
    ok_json_value(status, &Value::Object(out))
}

pub(crate) async fn op_exists_alias(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let state = engine.metadata_store().current_state();
    let found = find_aliases(&state, ctx)?;
    Ok(empty(if found.missing.is_empty() {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    }))
}
