//! Custom routing: required routing, the routing of aliases, and the shards a search looks at.
//!
//! Quorix keeps all documents of an index in one set of segments, whatever `number_of_shards`
//! says. The shard of a document is the one OpenSearch computes from its routing (or its `_id`),
//! and a search that names routing sees only the documents of the selected shards.

use std::collections::{BTreeMap, BTreeSet};

use quorix_common::{
    AliasDefinition, ClusterState, IndexMetadata, QuorixError, QuorixResult, ShardMath,
    wildcard_match,
};
use quorix_index::ResolvedTarget;
use serde_json::{Value, json};

use crate::index_settings::limit;

/// How routing values map to shards in `meta`.
pub(crate) fn math_of(meta: &IndexMetadata) -> ShardMath {
    meta.shard_math()
}

/// `index.routing_partition_size` of the index.
pub(crate) fn partition_size(meta: &IndexMetadata) -> u32 {
    meta.routing_partition_size()
}

/// Physical allocation unit for the document `(id, routing)`: `0` for a whole index,
/// `ShardMath::doc_shard(id, routing)` for a split one.
pub(crate) fn unit_of(meta: &IndexMetadata, id: &str, routing: Option<&str>) -> u32 {
    meta.unit_of(id, routing)
}

/// A partitioned index must require routing in its mapping. OpenSearch checks this when a
/// mapping is merged, so an index created without `mappings` passes here and fails at its first
/// write.
pub(crate) fn check_partitioned_mapping(
    name: &str,
    body: &[u8],
    settings: &quorix_common::IndexSettings,
    mapping: &quorix_common::IndexMapping,
) -> QuorixResult<()> {
    let size = limit(&settings.extra, "routing_partition_size", 1);
    if size > 1 && !mapping.routing_required && has_mappings(body) {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "mapping type [_doc] must have routing required for partitioned index [{name}]"
            ),
        });
    }
    Ok(())
}

/// Whether a create-index body names `mappings`.
fn has_mappings(body: &[u8]) -> bool {
    serde_json::from_slice::<Value>(body)
        .ok()
        .is_some_and(|value| value.get("mappings").is_some_and(|m| !m.is_null()))
}

/// The shard that holds the document `id` written with `routing`.
pub(crate) fn doc_shard(meta: &IndexMetadata, id: &str, routing: Option<&str>) -> u32 {
    math_of(meta).doc_shard(id, routing)
}

/// Whether a read or write that names `request_routing` reaches another shard than the one of
/// the document that was written with `stored_routing`. Disabled for split indices, where each
/// shard is its own engine and documents physically live in their routed unit.
pub(crate) fn misrouted(
    meta: &IndexMetadata,
    id: &str,
    stored_routing: Option<&str>,
    request_routing: Option<&str>,
) -> bool {
    if meta.is_split() || meta.settings.number_of_shards <= 1 || stored_routing == request_routing {
        return false;
    }
    doc_shard(meta, id, stored_routing) != doc_shard(meta, id, request_routing)
}

/// The rules of the mapping for a write: routing where the mapping requires it, and a partitioned
/// index must require it.
pub(crate) fn check_write(
    meta: &IndexMetadata,
    id: &str,
    routing: Option<&str>,
) -> QuorixResult<()> {
    if !meta.mapping.routing_required
        && meta
            .settings
            .extra
            .contains_key("index.routing_partition_size")
        && partition_size(meta) > 1
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "mapping type [_doc] must have routing required for partitioned index [{}]",
                meta.name
            ),
        });
    }
    check_read(meta, id, routing)
}

/// The rule of the mapping for a read, a delete or an update: routing where it is required.
pub(crate) fn check_read(
    meta: &IndexMetadata,
    id: &str,
    routing: Option<&str>,
) -> QuorixResult<()> {
    if meta.mapping.routing_required && routing.is_none() {
        return Err(QuorixError::RoutingMissing {
            index: meta.name.clone(),
            doc_id: id.to_owned(),
        });
    }
    Ok(())
}

/// Tells the queries of `query` that depend on the shards of the index (`more_like_this`
/// references and slices) how the index places documents in shards and which shards are searched.
pub(crate) fn annotate_shards(query: &mut quorix_query::Query, math: ShardMath, searched: &[u32]) {
    use quorix_query::Query;
    match query {
        Query::MoreLikeThis(q) => q.shards = Some(math),
        Query::Slice(q) if q.shards.is_none() => {
            q.layout = Some(quorix_query::SliceLayout {
                shards: searched.to_vec(),
                math,
            });
        }
        Query::Bool(q) => {
            for clause in q
                .must
                .iter_mut()
                .chain(q.filter.iter_mut())
                .chain(q.should.iter_mut())
                .chain(q.must_not.iter_mut())
            {
                annotate_shards(clause, math, searched);
            }
        }
        Query::ConstantScore(q) => annotate_shards(&mut q.filter, math, searched),
        Query::DisMax(q) => {
            for clause in &mut q.queries {
                annotate_shards(clause, math, searched);
            }
        }
        Query::Boosting(q) => {
            annotate_shards(&mut q.positive, math, searched);
            annotate_shards(&mut q.negative, math, searched);
        }
        Query::FunctionScore(q) => annotate_shards(&mut q.query, math, searched),
        Query::ScriptScore(q) => annotate_shards(&mut q.query, math, searched),
        Query::Sltr(q) => {
            let _ = q.visit_queries_mut(|inner| {
                annotate_shards(inner, math, searched);
                Ok(())
            });
        }
        Query::Nested(q) => annotate_shards(&mut q.query, math, searched),
        Query::HasChild(q) => annotate_shards(&mut q.query, math, searched),
        Query::HasParent(q) => annotate_shards(&mut q.query, math, searched),
        _ => {}
    }
}

/// The failure of a sort, an aggregation or a doc values read on `_routing`.
pub(crate) fn fielddata_error() -> QuorixError {
    QuorixError::IllegalArgument {
        reason: "Fielddata is not supported on field [_routing] of type [_routing]".to_owned(),
    }
}

/// The routing an alias gives to writes and reads that name it: the routing of the request when
/// the alias has none, the one of the alias when the request has none or the same one.
pub(crate) fn alias_index_routing(
    state: &ClusterState,
    name: &str,
    routing: Option<&str>,
) -> QuorixResult<Option<String>> {
    let Some(bindings) = state.alias(name) else {
        return Ok(routing.map(str::to_owned));
    };
    let target = state
        .write_index_for_alias(name)
        .and_then(|index| bindings.get(index))
        .or_else(|| {
            (bindings.len() == 1)
                .then(|| bindings.values().next())
                .flatten()
        });
    let alias_routing = target
        .and_then(|def| def.index_routing.as_deref().or(def.routing.as_deref()))
        .filter(|value| !value.is_empty());
    match (alias_routing, routing) {
        (Some(from_alias), Some(given)) if from_alias != given => {
            Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Alias [{name}] has index routing associated with it [{from_alias}], and was provided with routing value [{given}], rejecting operation"
                ),
            })
        }
        (Some(from_alias), _) => Ok(Some(from_alias.to_owned())),
        (None, _) => Ok(routing.map(str::to_owned)),
    }
}

/// Whether writes through `name` get a routing from the alias.
pub(crate) fn alias_sets_routing(state: &ClusterState, name: &str) -> bool {
    state.index_by_name(name).is_none()
        && state.alias(name).is_some_and(|bindings| {
            bindings.values().any(|def| {
                def.index_routing
                    .as_deref()
                    .or(def.routing.as_deref())
                    .is_some_and(|value| !value.is_empty())
            })
        })
}

fn split_values(raw: &str) -> BTreeSet<String> {
    if raw.is_empty() {
        return BTreeSet::new();
    }
    raw.split(',').map(str::to_owned).collect()
}

fn alias_search_values(def: &AliasDefinition) -> BTreeSet<String> {
    def.search_routing
        .as_deref()
        .or(def.routing.as_deref())
        .map(|raw| {
            raw.split(',')
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// A name of a search expression, once the patterns are expanded.
enum Named {
    Index(String),
    Alias(String),
}

fn expand(state: &ClusterState, expr: &str) -> Vec<Named> {
    let mut out = Vec::new();
    for part in expr.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        if part.starts_with('-') || part == "_none" {
            continue;
        }
        if part.contains('*') {
            let mut names: Vec<&String> = state.indices_by_name.keys().collect();
            names.sort();
            out.extend(
                names
                    .into_iter()
                    .filter(|name| wildcard_match(part, name))
                    .map(|name| Named::Index(name.clone())),
            );
            let mut aliases: Vec<&String> = state.aliases.keys().collect();
            aliases.sort();
            for alias in aliases {
                let hidden = state
                    .alias(alias)
                    .is_some_and(|b| b.values().any(|d| d.is_hidden == Some(true)));
                if !hidden && wildcard_match(part, alias) {
                    out.push(Named::Alias(alias.clone()));
                }
            }
        } else if state.index_by_name(part).is_some() {
            out.push(Named::Index(part.to_owned()));
        } else if state.alias(part).is_some() {
            out.push(Named::Alias(part.to_owned()));
        } else if let Some(stream) = state.data_stream(part) {
            out.extend(
                stream
                    .backing_indices
                    .iter()
                    .map(|name| Named::Index(name.clone())),
            );
        }
    }
    out
}

/// The routing values that a search over `expr` looks for in each index: those of the request
/// and those of the aliases it names. An index that is missing from the answer is searched in
/// full.
pub(crate) fn resolve_search_routing(
    state: &ClusterState,
    expr: Option<&str>,
    routing: Option<&str>,
) -> Option<BTreeMap<String, BTreeSet<String>>> {
    let param = routing.map(split_values);
    let raw = expr.map_or("", str::trim);
    if raw.is_empty() || raw == "_all" || raw == "*" {
        let param = param?;
        return Some(
            state
                .indices_by_name
                .keys()
                .map(|name| (name.clone(), param.clone()))
                .collect(),
        );
    }
    let mut routings: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut plain: BTreeSet<String> = BTreeSet::new();
    let mark_plain = |index: &str,
                      plain: &mut BTreeSet<String>,
                      routings: &mut BTreeMap<String, BTreeSet<String>>| {
        if plain.insert(index.to_owned()) {
            match &param {
                Some(param) => {
                    routings.insert(index.to_owned(), param.clone());
                }
                None => {
                    routings.remove(index);
                }
            }
        }
    };
    for named in expand(state, raw) {
        match named {
            Named::Index(index) => mark_plain(&index, &mut plain, &mut routings),
            Named::Alias(alias) => {
                let Some(bindings) = state.alias(&alias) else {
                    continue;
                };
                for (index, def) in bindings.iter() {
                    if plain.contains(index) || state.index_by_name(index).is_none() {
                        continue;
                    }
                    let values = alias_search_values(def);
                    if values.is_empty() {
                        mark_plain(index, &mut plain, &mut routings);
                        continue;
                    }
                    let entry = routings.entry(index.clone()).or_default();
                    entry.extend(values);
                    if let Some(param) = &param {
                        entry.retain(|value| param.contains(value));
                    }
                    if entry.is_empty() {
                        routings.remove(index);
                    }
                }
            }
        }
    }
    (!routings.is_empty()).then_some(routings)
}

/// Rewrites the shorthand `term` of an alias filter the way OpenSearch prints a query.
fn printed_filter(filter: Value) -> Value {
    let Some(term) = filter.get("term").and_then(Value::as_object) else {
        return filter;
    };
    let Some((field, value)) = term.iter().next().filter(|_| term.len() == 1) else {
        return filter;
    };
    if value.is_object() {
        return filter;
    }
    json!({"term": {field: {"value": value, "boost": 1.0}}})
}

/// What `_search_shards` tells about the aliases a request names: for each index the aliases and
/// their filter. An index that the request names itself has neither.
pub(crate) fn search_shards_aliases(
    state: &ClusterState,
    expr: Option<&str>,
) -> BTreeMap<String, Value> {
    let raw = expr.map_or("", str::trim);
    if raw.is_empty() || raw == "_all" {
        return BTreeMap::new();
    }
    let explicit: BTreeSet<&str> = raw
        .split(',')
        .map(str::trim)
        .filter(|part| !part.contains('*'))
        .collect();
    let mut plain: BTreeSet<String> = BTreeSet::new();
    // Indices that a pattern matched are searched whole: their aliases show, but no filter.
    let mut whole: BTreeSet<String> = BTreeSet::new();
    let mut named: BTreeMap<String, (BTreeSet<String>, Vec<Option<String>>)> = BTreeMap::new();
    for item in expand(state, raw) {
        match item {
            Named::Index(index) if explicit.contains(index.as_str()) => {
                plain.insert(index);
            }
            Named::Index(index) => {
                whole.insert(index);
            }
            Named::Alias(alias) => {
                for (index, def) in state.alias(&alias).into_iter().flat_map(|b| b.iter()) {
                    let entry = named.entry(index.clone()).or_default();
                    entry.0.insert(alias.clone());
                    entry.1.push(def.filter.clone());
                }
            }
        }
    }
    let mut out = BTreeMap::new();
    for (index, (aliases, filters)) in named {
        if plain.contains(&index) {
            continue;
        }
        let mut body = json!({"aliases": aliases});
        if !whole.contains(&index) && filters.iter().all(Option::is_some) {
            let mut parsed: Vec<Value> = filters
                .iter()
                .flatten()
                .filter_map(|raw| serde_json::from_str(raw).ok())
                .collect();
            parsed.dedup();
            let filter = match parsed.len() {
                0 => None,
                1 => parsed.pop().map(printed_filter),
                _ => Some(json!({"bool": {
                    "should": parsed.into_iter().map(printed_filter).collect::<Vec<_>>(),
                    "adjust_pure_negative": true,
                    "boost": 1.0,
                }})),
            };
            if let (Some(filter), Some(object)) = (filter, body.as_object_mut()) {
                object.insert("filter".to_owned(), filter);
            }
        }
        out.insert(index, body);
    }
    out
}

/// Limits the shards of `resolved` to those that the slice `id` of `max` reads: slices go to the
/// shards first, and a shard takes no part in a slice that is not its own.
pub(crate) fn restrict_by_slice(
    state: &ClusterState,
    resolved: &mut ResolvedTarget,
    id: u32,
    max: u32,
) {
    if max == 0 {
        return;
    }
    for name in &resolved.indices {
        let Some(meta) = state.index_by_name(name) else {
            continue;
        };
        let total = meta.settings.number_of_shards.max(1);
        let searched: Vec<u32> = match resolved.index_shards.get(name) {
            Some(selected) => selected.iter().copied().collect(),
            None => (0..total).collect(),
        };
        let count = searched.len() as u32;
        let kept: BTreeSet<u32> = searched
            .iter()
            .enumerate()
            .filter(|(ordinal, _)| {
                let ordinal = *ordinal as u32;
                if max >= count {
                    id % count.max(1) == ordinal
                } else {
                    ordinal % max == id
                }
            })
            .map(|(_, shard)| *shard)
            .collect();
        if kept.len() as u32 != total {
            resolved.index_shards.insert(name.clone(), kept);
        }
    }
}

/// Whether an alias named by `expr` carries a search routing.
fn names_search_routing(state: &ClusterState, expr: Option<&str>) -> bool {
    let has_routing = |name: &str| {
        state.alias(name).is_some_and(|bindings| {
            bindings
                .values()
                .any(|def| !alias_search_values(def).is_empty())
        })
    };
    expr.unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty() && !part.starts_with('-'))
        .any(|part| {
            if part.contains('*') {
                state
                    .aliases
                    .keys()
                    .any(|alias| wildcard_match(part, alias) && has_routing(alias))
            } else {
                has_routing(part)
            }
        })
}

/// The shards that `preference=_shards:..` allows; `None` for any other preference.
pub(crate) fn preference_shards(preference: Option<&str>) -> QuorixResult<Option<BTreeSet<u32>>> {
    let Some(pref) = preference else {
        return Ok(None);
    };
    if let Some(rest) = pref.strip_prefix("_shards:") {
        let list = rest.split('|').next().unwrap_or("");
        let mut shards = BTreeSet::new();
        for raw in list.split(',').filter(|part| !part.is_empty()) {
            let shard = raw
                .trim()
                .parse::<u32>()
                .map_err(|_| QuorixError::IllegalArgument {
                    reason: format!("For input string: \"{raw}\""),
                })?;
            shards.insert(shard);
        }
        return Ok(Some(shards));
    }
    if pref.starts_with('_')
        && !matches!(
            pref,
            "_local"
                | "_only_local"
                | "_randomize"
                | "_primary"
                | "_primary_first"
                | "_replica"
                | "_replica_first"
        )
        && !pref.starts_with("_only_nodes:")
        && !pref.starts_with("_prefer_nodes:")
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!("unknown preference [{pref}]"),
        });
    }
    Ok(None)
}

/// The hidden filter that limits a search of `meta` to `selected` shards.
fn shard_filter(meta: &IndexMetadata, selected: &BTreeSet<u32>) -> Value {
    let math = math_of(meta);
    json!({
        "_quorix_shards": {
            "shards": selected.iter().collect::<Vec<_>>(),
            "routing_num_shards": math.routing_num_shards,
            "routing_factor": math.routing_factor,
            "partition_size": math.partition_size,
        }
    })
}

/// Limits `resolved` to the shards that the routing of the request, the search routing of the
/// aliases and a `_shards:` preference select, and returns whether any index was limited.
///
/// Split indices (where `meta.is_split()` is true) only record `index_shards`; they do not add
/// the whole-index `_quorix_shards` filter because unit selection already restricts the search.
pub(crate) fn restrict(
    state: &ClusterState,
    expr: Option<&str>,
    routing: Option<&str>,
    preference: Option<&str>,
    resolved: &mut ResolvedTarget,
) -> QuorixResult<bool> {
    restrict_with(state, expr, routing, preference, resolved, |meta| {
        meta.is_split()
    })
}

/// Like [`restrict`], letting the caller decide which indices already use separate physical shard
/// engines (so test-enabled multi-unit indices also skip whole-index shard emulation).
pub(crate) fn restrict_with(
    state: &ClusterState,
    expr: Option<&str>,
    routing: Option<&str>,
    preference: Option<&str>,
    resolved: &mut ResolvedTarget,
    is_split: impl Fn(&IndexMetadata) -> bool,
) -> QuorixResult<bool> {
    let allowed = preference_shards(preference)?;
    if routing.is_none() && allowed.is_none() && !names_search_routing(state, expr) {
        // The usual search: nothing to limit.
        return Ok(false);
    }
    let routings = resolve_search_routing(state, expr, routing);
    if routings.is_none() && allowed.is_none() {
        return Ok(false);
    }
    let mut limited = false;
    for name in &resolved.indices {
        let Some(meta) = state.index_by_name(name) else {
            continue;
        };
        let total = meta.settings.number_of_shards.max(1);
        let math = math_of(meta);
        let mut selected: BTreeSet<u32> = match routings.as_ref().and_then(|r| r.get(name)) {
            Some(values) => values
                .iter()
                .flat_map(|value| math.search_shards(value))
                .collect(),
            None => (0..total).collect(),
        };
        if let Some(allowed) = &allowed {
            selected.retain(|shard| allowed.contains(shard));
        }
        if selected.len() as u32 >= total {
            continue;
        }
        limited = true;
        if !is_split(meta) {
            let clause = shard_filter(meta, &selected);
            let existing = resolved.index_filters.remove(name).unwrap_or_default();
            let filter = if existing.is_empty() {
                clause
            } else {
                let alternatives: Vec<Value> = existing
                    .iter()
                    .filter_map(|raw| serde_json::from_str(raw).ok())
                    .collect();
                json!({"bool": {"filter": [
                    {"bool": {"should": alternatives, "minimum_should_match": 1}},
                    clause,
                ]}})
            };
            resolved
                .index_filters
                .insert(name.clone(), vec![filter.to_string()]);
        }
        resolved.index_shards.insert(name.clone(), selected);
    }
    Ok(limited)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn math(shards: u32, slots: u32, partition: u32) -> ShardMath {
        ShardMath {
            routing_num_shards: slots,
            routing_factor: slots / shards,
            partition_size: partition,
        }
    }

    #[test]
    fn a_routing_selects_one_shard_and_a_partition_selects_up_to_its_size() {
        let plain = math(5, 640, 1);
        assert_eq!(plain.search_shards("a").len(), 1);
        let shard = plain.search_shards("a")[0];
        assert_eq!(plain.doc_shard("any-id", Some("a")), shard);
        // Without routing the id decides.
        assert_eq!(plain.doc_shard("a", None), shard);
        let partitioned = math(8, 1024, 4);
        let all = partitioned.search_shards("k");
        assert!(!all.is_empty() && all.len() <= 4);
        for id in ["1", "2", "3", "4", "5", "6", "7", "8"] {
            assert!(all.contains(&partitioned.doc_shard(id, Some("k"))));
        }
    }

    #[test]
    fn a_partitioned_index_needs_required_routing_only_when_mappings_are_given() {
        assert!(has_mappings(br#"{"mappings":{}}"#));
        assert!(!has_mappings(br#"{"settings":{}}"#));
        assert!(!has_mappings(b"not json"));
    }

    #[test]
    fn an_alias_filter_prints_the_term_shorthand_in_full() {
        assert_eq!(
            printed_filter(json!({"term": {"f": "v"}})),
            json!({"term": {"f": {"value": "v", "boost": 1.0}}})
        );
        let range = json!({"range": {"n": {"gte": 1}}});
        assert_eq!(printed_filter(range.clone()), range);
    }

    #[test]
    fn shards_preference_lists_the_allowed_shards() {
        assert_eq!(preference_shards(None).unwrap(), None);
        assert_eq!(preference_shards(Some("_local")).unwrap(), None);
        let shards = preference_shards(Some("_shards:0,2|_local"))
            .unwrap()
            .unwrap();
        assert_eq!(shards.into_iter().collect::<Vec<_>>(), vec![0, 2]);
        assert!(preference_shards(Some("_shards:x")).is_err());
    }
}
