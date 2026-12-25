//! OpenSearch 3.10.1 template precedence & deep-merge resolver.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{
    AliasDefinition, ClusterState, DataStreamSpec, IndexTemplate, QuorixError, QuorixResult,
    wildcard_match,
};

use super::settings_flat::{flatten_index_settings, nest_settings};
use serde_json::{Map, Value};

/// Fully resolved template configuration for a concrete index name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResolvedTemplate {
    /// Winning composable `_index_template` name, if a composable template matched.
    pub source_name: Option<String>,
    /// Matched legacy `_template` names in ascending `order`, when falling back to legacy.
    pub matched_legacy: Vec<String>,
    /// Deep-merged `settings` JSON object string.
    pub settings_json: Option<String>,
    /// Deep-merged `mappings` JSON object string.
    pub mappings_json: Option<String>,
    /// Merged alias definitions keyed by alias name.
    pub aliases: BTreeMap<String, AliasDefinition>,
    /// Whether auto-creating indices matching this template is allowed (default `true`).
    pub allow_auto_create: bool,
    /// Optional `data_stream` block from the winning composable template.
    pub data_stream: Option<DataStreamSpec>,
}

/// Resolves the effective template for `index_name` from `state`.
///
/// Precedence rules (OpenSearch 3.10.1 parity):
/// 1. The highest-`priority` matching composable `_index_template` wins exclusively.
///    Its `composed_of` component templates are applied in listed order, followed by
///    its inline `template` block.
/// 2. Only when NO composable template matches, all matching legacy `_template` entries
///    are merged in ascending `order` (higher `order` overrides lower `order`).
#[must_use]
pub fn resolve_template(state: &ClusterState, index_name: &str) -> Option<ResolvedTemplate> {
    // 1. Check composable index templates.
    let winning = state
        .index_templates
        .values()
        .filter(|tpl| {
            tpl.index_patterns
                .iter()
                .any(|pat| wildcard_match(pat, index_name))
        })
        .max_by(|a, b| (a.priority, &a.name).cmp(&(b.priority, &b.name)));

    if let Some(tpl) = winning {
        return Some(resolve_composable(state, tpl));
    }

    // 2. Fallback to legacy `_template` entries merged in ascending `order`.
    let mut legacy: Vec<_> = state
        .legacy_templates
        .values()
        .filter(|tpl| {
            tpl.index_patterns
                .iter()
                .any(|pat| wildcard_match(pat, index_name))
        })
        .collect();
    if legacy.is_empty() {
        return None;
    }
    legacy.sort_by(|a, b| (a.order, &a.name).cmp(&(b.order, &b.name)));

    let mut settings: Option<BTreeMap<String, Value>> = None;
    let mut mappings: Option<Map<String, Value>> = None;
    let mut aliases: BTreeMap<String, AliasDefinition> = BTreeMap::new();
    let mut matched_legacy = Vec::with_capacity(legacy.len());

    for tpl in &legacy {
        matched_legacy.push(tpl.name.clone());
        merge_opt_settings(&mut settings, tpl.settings_json.as_deref());
        for (alias_name, def) in &tpl.aliases {
            aliases.insert(alias_name.clone(), def.clone());
        }
    }
    // OpenSearch applies legacy templates from highest order down to lowest using mergeDefaults.
    for tpl in legacy.iter().rev() {
        merge_opt_v1_mapping(&mut mappings, tpl.mappings_json.as_deref());
    }

    Some(ResolvedTemplate {
        source_name: None,
        matched_legacy,
        settings_json: settings_to_json(settings),
        mappings_json: mappings.and_then(|m| serde_json::to_string(&Value::Object(m)).ok()),
        aliases,
        allow_auto_create: true,
        data_stream: None,
    })
}

/// The configuration that one composable template gives: its components in order, then its
/// own `template` block.
#[must_use]
pub fn resolve_composable(state: &ClusterState, tpl: &IndexTemplate) -> ResolvedTemplate {
    let mut settings: Option<BTreeMap<String, Value>> = None;
    let mut mappings: Option<Map<String, Value>> = None;
    let mut aliases: BTreeMap<String, AliasDefinition> = BTreeMap::new();
    let mut allow_auto_create = true;

    for comp_name in &tpl.composed_of {
        if let Some(comp) = state.component_template(comp_name) {
            merge_opt_settings(&mut settings, comp.template.settings_json.as_deref());
            merge_opt_v2_mapping(&mut mappings, comp.template.mappings_json.as_deref());
            for (alias_name, def) in &comp.template.aliases {
                aliases.insert(alias_name.clone(), def.clone());
            }
            if let Some(flag) = comp.allow_auto_create {
                allow_auto_create = flag;
            }
        }
    }

    merge_opt_settings(&mut settings, tpl.template.settings_json.as_deref());
    merge_opt_v2_mapping(&mut mappings, tpl.template.mappings_json.as_deref());
    for (alias_name, def) in &tpl.template.aliases {
        aliases.insert(alias_name.clone(), def.clone());
    }
    if let Some(flag) = tpl.allow_auto_create {
        allow_auto_create = flag;
    }

    ResolvedTemplate {
        source_name: Some(tpl.name.clone()),
        matched_legacy: Vec::new(),
        settings_json: settings_to_json(settings),
        mappings_json: mappings.and_then(|m| serde_json::to_string(&Value::Object(m)).ok()),
        aliases,
        allow_auto_create,
        data_stream: tpl.data_stream.clone(),
    }
}

fn settings_to_json(settings: Option<BTreeMap<String, Value>>) -> Option<String> {
    settings.and_then(|flat| serde_json::to_string(&Value::Object(nest_settings(&flat))).ok())
}

/// Adds the settings in `raw` over `target`: the same setting in a later template wins, however
/// the two spell it.
fn merge_opt_settings(target: &mut Option<BTreeMap<String, Value>>, raw: Option<&str>) {
    let Some(raw) = raw else {
        return;
    };
    let Ok(Value::Object(overlay)) = serde_json::from_str::<Value>(raw) else {
        return;
    };
    let flat = flatten_index_settings(&overlay);
    target.get_or_insert_with(BTreeMap::new).extend(flat);
}

/// Deep-merges two optional JSON object strings (`overlay` wins on key conflicts).
pub fn deep_merge_json_objects(
    base_json: Option<&str>,
    overlay_json: Option<&str>,
) -> QuorixResult<Option<String>> {
    let mut base = match base_json {
        None => None,
        Some(raw) if raw.trim().is_empty() => None,
        Some(raw) => Some(parse_json_object(raw)?),
    };
    let overlay = match overlay_json {
        None => None,
        Some(raw) if raw.trim().is_empty() => None,
        Some(raw) => Some(parse_json_object(raw)?),
    };
    match (base.as_mut(), overlay) {
        (None, None) => Ok(None),
        (Some(b), None) => serde_json::to_string(&Value::Object(b.clone()))
            .map(Some)
            .map_err(ser_err),
        (None, Some(o)) => serde_json::to_string(&Value::Object(o))
            .map(Some)
            .map_err(ser_err),
        (Some(b), Some(o)) => {
            deep_merge_maps(b, o);
            serde_json::to_string(&Value::Object(b.clone()))
                .map(Some)
                .map_err(ser_err)
        }
    }
}

/// Produces a merged `PUT /{index}` JSON body combining `resolved` template settings/mappings
/// with explicit request `body` (explicit request keys override template keys).
pub fn merge_create_index_body(
    resolved: &ResolvedTemplate,
    explicit_body: &[u8],
) -> QuorixResult<Vec<u8>> {
    let mut explicit_obj = if explicit_body.iter().all(u8::is_ascii_whitespace) {
        Map::new()
    } else {
        let parsed: Value =
            serde_json::from_slice(explicit_body).map_err(|err| QuorixError::Parsing {
                reason: format!("failed to parse create index body: {err}"),
                line: None,
                col: None,
                caused_by: None,
            })?;
        match parsed {
            Value::Object(map) => map,
            _ => {
                return Err(QuorixError::Parsing {
                    reason: "create index body must be a JSON object".to_owned(),
                    line: None,
                    col: None,
                    caused_by: None,
                });
            }
        }
    };

    if let Some(tpl_settings) = &resolved.settings_json {
        let mut base = flatten_index_settings(&parse_json_object(tpl_settings)?);
        match explicit_obj.remove("settings") {
            Some(Value::Object(req_settings)) => {
                base.extend(flatten_index_settings(&req_settings));
            }
            Some(other) => {
                explicit_obj.insert("settings".to_owned(), other);
            }
            None => {}
        }
        if !explicit_obj.contains_key("settings") {
            explicit_obj.insert("settings".to_owned(), Value::Object(nest_settings(&base)));
        }
    }

    if let Some(tpl_mappings) = &resolved.mappings_json {
        let mut base = parse_json_object(tpl_mappings)?;
        if let Some(Value::Object(req_mappings)) = explicit_obj.remove("mappings") {
            if resolved.source_name.is_some() {
                merge_v2_mapping_maps(&mut base, req_mappings);
            } else {
                let mut content = req_mappings;
                merge_v1_mapping_defaults(&mut content, base);
                base = content;
            }
        }
        explicit_obj.insert("mappings".to_owned(), Value::Object(base));
    }

    serde_json::to_vec(&Value::Object(explicit_obj)).map_err(ser_err)
}

fn parse_json_object(raw: &str) -> QuorixResult<Map<String, Value>> {
    let val: Value = serde_json::from_str(raw).map_err(|err| QuorixError::Parsing {
        reason: format!("invalid template JSON object: {err}"),
        line: None,
        col: None,
        caused_by: None,
    })?;
    match val {
        Value::Object(map) => Ok(map),
        _ => Err(QuorixError::IllegalArgument {
            reason: "template JSON fragment must be an object".to_owned(),
        }),
    }
}

fn merge_opt_v2_mapping(target: &mut Option<Map<String, Value>>, raw: Option<&str>) {
    let Some(raw) = raw else {
        return;
    };
    if raw.trim().is_empty() {
        return;
    }
    let Ok(Value::Object(overlay)) = serde_json::from_str::<Value>(raw) else {
        return;
    };
    match target {
        Some(base) => merge_v2_mapping_maps(base, overlay),
        None => *target = Some(overlay),
    }
}

fn merge_opt_v1_mapping(target: &mut Option<Map<String, Value>>, raw: Option<&str>) {
    let Some(raw) = raw else {
        return;
    };
    if raw.trim().is_empty() {
        return;
    }
    let Ok(Value::Object(defaults)) = serde_json::from_str::<Value>(raw) else {
        return;
    };
    match target {
        Some(content) => merge_v1_mapping_defaults(content, defaults),
        None => *target = Some(defaults),
    }
}

fn single_entry_key(value: &Value) -> Option<&str> {
    let Value::Object(map) = value else {
        return None;
    };
    (map.len() == 1)
        .then(|| map.keys().next().map(String::as_str))
        .flatten()
}

fn all_single_entry_objects(items: &[Value]) -> bool {
    items.iter().all(|v| single_entry_key(v).is_some())
}

/// Merges `overlay` onto `base` matching `RootObjectMapper.doMerge` with `MergeReason.INDEX_TEMPLATE`:
/// `dynamic_templates` entries are replaced in place by name and new names are appended.
fn merge_v2_mapping_maps(base: &mut Map<String, Value>, overlay: Map<String, Value>) {
    for (k, v) in overlay {
        if k == "dynamic_templates"
            && let Some(Value::Array(base_arr)) = base.get_mut(&k)
            && let Value::Array(overlay_arr) = v
        {
            merge_dynamic_templates_v2(base_arr, overlay_arr);
            continue;
        }
        match (base.get_mut(&k), v) {
            (Some(Value::Object(base_sub)), Value::Object(overlay_sub)) => {
                deep_merge_maps(base_sub, overlay_sub);
            }
            (_, val) => {
                base.insert(k, val);
            }
        }
    }
}

fn merge_dynamic_templates_v2(base: &mut Vec<Value>, overlay: Vec<Value>) {
    let mut merged: Vec<Value> = Vec::with_capacity(base.len() + overlay.len());
    for entry in base.drain(..).chain(overlay) {
        let key = single_entry_key(&entry).map(str::to_owned);
        if let Some(key) = key.as_deref()
            && let Some(slot) = merged
                .iter_mut()
                .find(|existing| single_entry_key(existing) == Some(key))
        {
            *slot = entry;
        } else {
            merged.push(entry);
        }
    }
    *base = merged;
}

/// Merges legacy v1 template defaults into `content`, matching `XContentHelper.mergeDefaults`.
fn merge_v1_mapping_defaults(content: &mut Map<String, Value>, defaults: Map<String, Value>) {
    for (k, def_val) in defaults {
        match content.get_mut(&k) {
            None => {
                content.insert(k, def_val);
            }
            Some(Value::Object(c_map)) if def_val.is_object() => {
                let Value::Object(d_map) = def_val else {
                    unreachable!();
                };
                merge_v1_mapping_defaults(c_map, d_map);
            }
            Some(Value::Array(c_arr)) if def_val.is_array() => {
                let Value::Array(d_arr) = def_val else {
                    unreachable!();
                };
                if all_single_entry_objects(c_arr) && all_single_entry_objects(&d_arr) {
                    let mut merged: Vec<Value> = Vec::with_capacity(c_arr.len() + d_arr.len());
                    for entry in c_arr.drain(..) {
                        let key = single_entry_key(&entry).map(str::to_owned);
                        if let Some(key) = key.as_deref()
                            && let Some(slot) =
                                merged.iter_mut().find(|e| single_entry_key(e) == Some(key))
                        {
                            *slot = entry;
                        } else {
                            merged.push(entry);
                        }
                    }
                    for d_entry in d_arr {
                        let key = single_entry_key(&d_entry).map(str::to_owned);
                        if let Some(key) = key.as_deref()
                            && let Some(Value::Object(existing_map)) =
                                merged.iter_mut().find(|e| single_entry_key(e) == Some(key))
                        {
                            let Value::Object(d_map) = d_entry else {
                                unreachable!();
                            };
                            merge_v1_mapping_defaults(existing_map, d_map);
                        } else {
                            merged.push(d_entry);
                        }
                    }
                    *c_arr = merged;
                } else {
                    let mut merged = d_arr;
                    for item in c_arr.drain(..) {
                        if !merged.contains(&item) {
                            merged.push(item);
                        }
                    }
                    *c_arr = merged;
                }
            }
            Some(_) => {}
        }
    }
}

fn deep_merge_maps(base: &mut Map<String, Value>, overlay: Map<String, Value>) {
    for (k, v) in overlay {
        match (base.get_mut(&k), v) {
            (Some(Value::Object(base_sub)), Value::Object(overlay_sub)) => {
                deep_merge_maps(base_sub, overlay_sub);
            }
            (_, val) => {
                base.insert(k, val);
            }
        }
    }
}

fn ser_err(err: serde_json::Error) -> QuorixError {
    QuorixError::Internal {
        reason: format!("failed to serialize merged template JSON: {err}"),
        caused_by: None,
    }
}
