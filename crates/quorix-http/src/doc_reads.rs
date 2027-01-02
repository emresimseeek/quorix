//! Reads of single documents: routing and version checks, stored fields and `_mget`.

use std::collections::BTreeMap;

use quorix_common::{IndexMetadata, QuorixError, QuorixResult, SecurityContext};
use quorix_search::SourceFilter;
use serde_json::Value;

use crate::engine::{DocSnapshot, SingleNodeEngine};
use crate::json_out::{write_json_str, write_key};
use crate::search_dsl::source_filter_from_params;

const MGET_SHARD: &str = "indices:data/read/mget[shard]";

/// What a read names besides the document: routing and an expected version.
#[derive(Debug, Default, Clone)]
pub(crate) struct ReadParams {
    pub routing: Option<String>,
    pub version: Option<u64>,
}

impl ReadParams {
    pub(crate) fn from_params(params: &BTreeMap<String, String>) -> QuorixResult<Self> {
        let version = match params.get("version") {
            None => None,
            // -3 is the "any version" marker of OpenSearch.
            Some(raw) if raw.trim() == "-3" => None,
            Some(raw) => Some(
                raw.parse::<u64>()
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!("Failed to parse parameter [version] with value [{raw}]"),
                    })?,
            ),
        };
        check_version_type(params.get("version_type").map(String::as_str))?;
        crate::routing_ops::parse_preference_checked(params.get("preference").map(String::as_str))?;
        Ok(Self {
            routing: params.get("routing").cloned(),
            version,
        })
    }

    /// Applies the routing of the alias the read names and refuses a read without routing where
    /// the mapping requires one.
    pub(crate) fn prepare(
        &mut self,
        engine: &SingleNodeEngine,
        index: &str,
        id: &str,
    ) -> QuorixResult<()> {
        self.routing = engine.read_routing(index, self.routing.as_deref())?;
        engine.check_routing_given(index, id, self.routing.as_deref())
    }

    /// The document as this read sees it: `None` when the routing sends the read to another
    /// shard than the one holding the document, an error when the version differs.
    pub(crate) fn visible(
        &self,
        engine: &SingleNodeEngine,
        snap: DocSnapshot,
    ) -> QuorixResult<Option<DocSnapshot>> {
        let meta = engine.get_index_metadata(&snap.index).ok();
        if let Some(meta) = &meta
            && crate::doc_checks::misrouted(
                meta,
                &snap.id,
                snap.routing.as_deref(),
                self.routing.as_deref(),
            )
        {
            return Ok(None);
        }
        if let Some(expected) = self.version
            && snap.version != expected
        {
            return Err(QuorixError::VersionConflict {
                index: snap.index.clone(),
                index_uuid: meta.map(|m| m.uuid.to_string()),
                shard: Some(quorix_common::ShardId::new(0)),
                reason: format!(
                    "[{}]: version conflict, current version [{}] is different than the one provided [{expected}]",
                    snap.id, snap.version
                ),
            });
        }
        Ok(Some(snap))
    }
}

pub(crate) fn check_version_type(raw: Option<&str>) -> QuorixResult<()> {
    match raw {
        None | Some("internal" | "external" | "external_gt" | "external_gte") => Ok(()),
        Some(other) => Err(QuorixError::IllegalArgument {
            reason: format!("No version type match [{other}]"),
        }),
    }
}

/// Whether the mapping of `index` keeps no `_source` to show.
pub(crate) fn source_hidden(engine: &SingleNodeEngine, index: &str) -> bool {
    engine
        .get_index_metadata(index)
        .is_ok_and(|meta| !meta.mapping.source_enabled)
}

/// The `stored_fields` request list, split on commas.
pub(crate) fn stored_field_names(params: &BTreeMap<String, String>) -> Option<Vec<String>> {
    params.get("stored_fields").map(|raw| {
        raw.split(',')
            .map(|name| name.trim().to_owned())
            .filter(|name| !name.is_empty())
            .collect()
    })
}

/// Whether the answer of a read that asked for `names` holds no `_source`: stored fields replace
/// the source unless the request asks for the source itself.
pub(crate) fn hides_source(names: &Option<Vec<String>>, source_asked: bool) -> bool {
    !source_asked
        && names
            .as_ref()
            .is_some_and(|list| !list.iter().any(|name| name == "_source"))
}

/// Whether the URL parameters ask for the `_source` in some way.
pub(crate) fn source_param_given(params: &BTreeMap<String, String>) -> bool {
    [
        "_source",
        "_source_includes",
        "_source_excludes",
        "_source_include",
        "_source_exclude",
    ]
    .iter()
    .any(|key| params.contains_key(*key))
}

/// The `fields` object of a read with `stored_fields`: the values of the stored fields among
/// `names` that the document has, each as an array. `None` when there is none.
pub(crate) fn stored_fields_json(
    meta: &IndexMetadata,
    source: &[u8],
    names: &[String],
) -> Option<Vec<u8>> {
    let wanted: Vec<&String> = names
        .iter()
        .filter(|name| {
            !matches!(name.as_str(), "_source" | "_routing" | "_none_")
                && meta
                    .mapping
                    .get_field_path(name)
                    .is_some_and(|field| field.stored || field.store == Some(true))
        })
        .collect();
    if wanted.is_empty() {
        return None;
    }
    let root: Value = serde_json::from_slice(source).ok()?;
    let mut out = Vec::new();
    out.push(b'{');
    let mut any = false;
    for name in wanted {
        let mut node = &root;
        let mut found = true;
        for part in name.split('.') {
            match node.get(part) {
                Some(next) => node = next,
                None => {
                    found = false;
                    break;
                }
            }
        }
        if !found || node.is_null() {
            continue;
        }
        if any {
            out.push(b',');
        }
        any = true;
        write_key(&mut out, name);
        match node {
            Value::Array(_) => out.extend_from_slice(node.to_string().as_bytes()),
            single => {
                out.push(b'[');
                out.extend_from_slice(single.to_string().as_bytes());
                out.push(b']');
            }
        }
    }
    out.push(b'}');
    any.then_some(out)
}

/// An error as an item of a multi-document answer, with a `stack_trace` on request.
pub(crate) fn item_error_json(
    err: &QuorixError,
    index: &str,
    trace: bool,
    shard: bool,
    expression: bool,
) -> Vec<u8> {
    let mut envelope = crate::server::err_to_http_envelope(err);
    if expression && matches!(err, QuorixError::IndexNotFound { .. }) {
        envelope.error.resource_type = Some("index_expression".to_owned());
        for cause in &mut envelope.error.root_cause {
            cause.resource_type = Some("index_expression".to_owned());
        }
    }
    let Ok(mut value) = serde_json::to_value(&envelope.error) else {
        return b"{}".to_vec();
    };
    if trace {
        let class: String = envelope
            .error
            .error_type
            .split('_')
            .map(|word| {
                let mut chars = word.chars();
                chars.next().map_or_else(String::new, |first| {
                    first.to_uppercase().collect::<String>() + chars.as_str()
                })
            })
            .collect();
        let place = if shard {
            format!("[[{index}][0]]")
        } else {
            format!("[{index}]")
        };
        let stack = format!("{place} {class}[{}]", envelope.error.reason);
        if let Some(object) = value.as_object_mut() {
            object.insert("stack_trace".to_owned(), Value::String(stack.clone()));
            if let Some(Value::Array(causes)) = object.get_mut("root_cause") {
                for cause in causes {
                    if let Some(cause) = cause.as_object_mut() {
                        cause.insert("stack_trace".to_owned(), Value::String(stack.clone()));
                    }
                }
            }
        }
    }
    serde_json::to_vec(&value).unwrap_or_else(|_| b"{}".to_vec())
}

// ---------------------------------------------------------------------------------------------
// _mget
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Default)]
struct MgetItem {
    index: Option<String>,
    id: Option<String>,
    routing: Option<String>,
    stored_fields: Option<Vec<String>>,
    version: Option<u64>,
    filter: Option<SourceFilter>,
}

fn parsing(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

fn scalar_text(value: &Value) -> Option<String> {
    match value {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn text_list(value: &Value) -> QuorixResult<Vec<String>> {
    match value {
        Value::Array(items) => items
            .iter()
            .map(|item| {
                scalar_text(item)
                    .ok_or_else(|| parsing("unexpected token while parsing source settings"))
            })
            .collect(),
        other => scalar_text(other)
            .map(|text| vec![text])
            .ok_or_else(|| parsing("unexpected token while parsing source settings")),
    }
}

pub(crate) fn source_filter_of(value: &Value) -> QuorixResult<SourceFilter> {
    match value {
        Value::Bool(true) => Ok(SourceFilter::All),
        Value::Bool(false) => Ok(SourceFilter::None),
        Value::String(text) => Ok(SourceFilter::Filtered {
            includes: vec![text.clone()],
            excludes: Vec::new(),
        }),
        Value::Array(_) => Ok(SourceFilter::Filtered {
            includes: text_list(value)?,
            excludes: Vec::new(),
        }),
        Value::Object(map) => {
            let mut includes = Vec::new();
            let mut excludes = Vec::new();
            for (key, entry) in map {
                match key.as_str() {
                    "includes" | "include" => includes.extend(text_list(entry)?),
                    "excludes" | "exclude" => excludes.extend(text_list(entry)?),
                    other => {
                        return Err(parsing(format!(
                            "source definition may not contain [{other}]"
                        )));
                    }
                }
            }
            Ok(SourceFilter::Filtered { includes, excludes })
        }
        _ => Err(parsing("illegal type for _source")),
    }
}

fn parse_item(object: &serde_json::Map<String, Value>) -> QuorixResult<MgetItem> {
    let mut item = MgetItem::default();
    // The Java client writes every option of an item, with `null` for those it does not set.
    for (key, value) in object.iter().filter(|(_, value)| !value.is_null()) {
        match key.as_str() {
            "_index" => {
                item.index = match scalar_text(value) {
                    Some(name) => Some(crate::index_date_math::resolve_text(&name)?),
                    None => None,
                };
            }
            "_id" => item.id = scalar_text(value),
            "routing" => item.routing = scalar_text(value),
            "fields" => {
                return Err(parsing(
                    "Unsupported field [fields] used, expected [stored_fields] instead",
                ));
            }
            "stored_fields" => item.stored_fields = Some(text_list(value)?),
            "version" => {
                let parsed = match value {
                    Value::String(text) => text.trim().parse::<i64>().ok(),
                    other => other.as_i64(),
                };
                item.version = match parsed {
                    Some(-3) => None,
                    Some(n) if n >= 0 => Some(n.unsigned_abs()),
                    _ => {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("Failed to parse [version] with value [{value}]"),
                        });
                    }
                };
            }
            "version_type" => {
                check_version_type(value.as_str())?;
            }
            "_source" => item.filter = Some(source_filter_of(value)?),
            other => {
                return Err(QuorixError::ParseException {
                    reason: format!("failed to parse multi get request. unknown field [{other}]"),
                    caused_by: None,
                });
            }
        }
    }
    Ok(item)
}

fn validation(errors: &[String]) -> QuorixError {
    let mut reason = String::from("Validation Failed: ");
    for (i, error) in errors.iter().enumerate() {
        reason.push_str(&format!("{}: {error};", i + 1));
    }
    QuorixError::ActionRequestValidation { reason }
}

fn parse_mget(
    payload: &[u8],
    default_index: Option<&str>,
    params: &BTreeMap<String, String>,
) -> QuorixResult<Vec<MgetItem>> {
    let trimmed = payload.trim_ascii();
    if trimmed.is_empty() {
        return Err(validation(&["no documents to get".to_owned()]));
    }
    let root: Value = serde_json::from_slice(trimmed).map_err(|err| parsing(format!("{err}")))?;
    let Value::Object(root) = root else {
        return Err(parsing("unexpected token, expected [START_OBJECT]"));
    };
    let default_routing = params.get("routing");
    crate::routing_ops::parse_preference_checked(params.get("preference").map(String::as_str))?;
    let default_stored = stored_field_names(params);
    let mut items: Vec<MgetItem> = Vec::new();
    for (key, value) in &root {
        let Value::Array(entries) = value else {
            return Err(parsing(
                "unexpected token, expected [FIELD_NAME] or [START_ARRAY]",
            ));
        };
        match key.as_str() {
            "docs" => {
                for entry in entries {
                    let Value::Object(object) = entry else {
                        return Err(QuorixError::IllegalArgument {
                            reason: "docs array element should include an object".to_owned(),
                        });
                    };
                    items.push(parse_item(object)?);
                }
            }
            "ids" => {
                for entry in entries {
                    let id = scalar_text(entry).ok_or_else(|| QuorixError::IllegalArgument {
                        reason: "ids array element should only contain ids".to_owned(),
                    })?;
                    items.push(MgetItem {
                        id: Some(id),
                        ..MgetItem::default()
                    });
                }
            }
            other => {
                return Err(parsing(format!(
                    "unknown key [{other}] for a START_ARRAY, expected [docs] or [ids]"
                )));
            }
        }
    }
    let mut errors = Vec::new();
    if items.is_empty() {
        errors.push("no documents to get".to_owned());
    }
    for (i, item) in items.iter_mut().enumerate() {
        if item.index.is_none() {
            item.index = default_index.map(str::to_owned);
        }
        if item.index.is_none() {
            errors.push(format!("index is missing for doc {i}"));
        }
        if item.id.is_none() {
            errors.push(format!("id is missing for doc {i}"));
        }
        if item.routing.is_none() {
            item.routing = default_routing.cloned();
        }
        if item.stored_fields.is_none() {
            item.stored_fields = default_stored.clone();
        }
    }
    if errors.is_empty() {
        Ok(items)
    } else {
        Err(validation(&errors))
    }
}

pub(crate) fn execute_mget(
    engine: &SingleNodeEngine,
    payload: &[u8],
    default_index: Option<&str>,
    params: &BTreeMap<String, String>,
    sec: &SecurityContext,
    error_trace: bool,
) -> QuorixResult<Vec<u8>> {
    let items = parse_mget(payload, default_index, params)?;
    let realtime = crate::core_handler::param_bool(params, "realtime", true)?;
    let refresh = crate::core_handler::param_bool(params, "refresh", false)?;
    let default_filter = source_filter_from_params(params, SourceFilter::All);
    let url_source = source_param_given(params);
    let mut out = Vec::with_capacity(items.len() * 160 + 16);
    out.extend_from_slice(b"{\"docs\":[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        let (Some(index), Some(id)) = (item.index.as_deref(), item.id.as_deref()) else {
            continue;
        };
        let mut reads = ReadParams {
            routing: item.routing.clone(),
            version: item.version,
        };
        let found = crate::access::check_expression(engine, sec, index, &[MGET_SHARD])
            .and_then(|()| reads.prepare(engine, index, id))
            .and_then(|()| {
                engine.get_doc_with_routing(
                    index,
                    id,
                    reads.routing.as_deref(),
                    realtime,
                    refresh,
                    sec,
                )
            })
            .and_then(|snap| match snap {
                Some(snap) => reads.visible(engine, snap),
                None => Ok(None),
            });
        match found {
            Ok(None) => crate::core_handler::write_missing_doc(&mut out, index, id),
            Ok(Some(snap)) => {
                let filter = item.filter.as_ref().unwrap_or(&default_filter);
                let projected =
                    if hides_source(&item.stored_fields, item.filter.is_some() || url_source)
                        || source_hidden(engine, &snap.index)
                    {
                        None
                    } else {
                        match filter {
                            SourceFilter::None => None,
                            f => crate::core_handler::project(f, &snap.source)?,
                        }
                    };
                let fields = item.stored_fields.as_deref().and_then(|names| {
                    let meta = engine.get_index_metadata(&snap.index).ok()?;
                    stored_fields_json(&meta, &snap.source, names)
                });
                crate::core_handler::write_get_doc(
                    &mut out,
                    &snap,
                    projected.as_ref(),
                    fields.as_deref(),
                );
            }
            Err(err) => {
                out.push(b'{');
                write_key(&mut out, "_index");
                write_json_str(&mut out, index);
                out.push(b',');
                write_key(&mut out, "_id");
                write_json_str(&mut out, id);
                out.extend_from_slice(b",\"error\":");
                out.extend_from_slice(&item_error_json(&err, index, error_trace, false, true));
                out.push(b'}');
            }
        }
    }
    out.extend_from_slice(b"]}");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(list: &[&str]) -> Option<Vec<String>> {
        Some(list.iter().map(|name| (*name).to_owned()).collect())
    }

    #[test]
    fn stored_fields_replace_the_source_unless_it_is_asked_for() {
        assert!(hides_source(&names(&["count"]), false));
        assert!(!hides_source(&names(&["count"]), true));
        assert!(!hides_source(&names(&["count", "_source"]), false));
        assert!(!hides_source(&None, false));
    }

    #[test]
    fn version_minus_three_means_any_version() {
        let params: BTreeMap<String, String> = [("version".to_owned(), "-3".to_owned())]
            .into_iter()
            .collect();
        assert_eq!(ReadParams::from_params(&params).unwrap().version, None);
        let params: BTreeMap<String, String> = [("version".to_owned(), "7".to_owned())]
            .into_iter()
            .collect();
        assert_eq!(ReadParams::from_params(&params).unwrap().version, Some(7));
    }
}
