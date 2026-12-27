//! Custom routing: required routing, the routing of aliases, and the shards a search looks at.
//!
//! Quorix keeps all documents of an index in one set of segments, whatever `number_of_shards`
//! says. The shard of a document is the one OpenSearch computes from its routing (or its `_id`),
//! and a search that names routing sees only the documents of the selected shards.

use std::collections::{BTreeMap, BTreeSet};

use quorix_common::{
    AliasDefinition, ClusterNode, ClusterState, IndexMetadata, NodeId, QuorixError, QuorixResult,
    ShardMath, wildcard_match,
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

/// Parsed `preference` parameter controlling copy selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SearchPreference {
    /// Own node first, then rotated cluster order.
    Default,
    /// Prefer the local node, falling back to other usable nodes.
    Local,
    /// Restrict execution to the local node only.
    OnlyLocal,
    /// Restrict execution to nodes matching the selectors.
    OnlyNodes(Vec<String>),
    /// Prefer nodes matching the selectors, falling back to other usable nodes.
    PreferNodes(Vec<String>),
    /// Prefer primary copies, falling back to any in-sync copy.
    PrimaryFirst,
    /// Restrict execution to primary copies.
    Primary,
    /// Prefer non-primary copies, falling back to the primary copy.
    ReplicaFirst,
    /// Restrict execution to non-primary copies.
    Replica,
    /// Restrict execution to search-only replica copies.
    SearchReplica,
    /// Custom string: always pick the same copy for the same `(text, index, shard)`.
    Custom(String),
}

fn split_selectors(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

fn parse_inner_preference(raw: &str) -> QuorixResult<SearchPreference> {
    match raw {
        "_local" => Ok(SearchPreference::Local),
        "_only_local" | "_onlyLocal" => Ok(SearchPreference::OnlyLocal),
        "_primary" => Ok(SearchPreference::Primary),
        "_primary_first" | "_primaryFirst" => Ok(SearchPreference::PrimaryFirst),
        "_replica" => Ok(SearchPreference::Replica),
        "_replica_first" | "_replicaFirst" => Ok(SearchPreference::ReplicaFirst),
        "_search_replica" => Ok(SearchPreference::SearchReplica),
        other if other.starts_with("_only_nodes:") => Ok(SearchPreference::OnlyNodes(
            split_selectors(&other["_only_nodes:".len()..]),
        )),
        other if other.starts_with("_prefer_nodes:") => Ok(SearchPreference::PreferNodes(
            split_selectors(&other["_prefer_nodes:".len()..]),
        )),
        "_shards" => Err(QuorixError::IllegalArgument {
            reason: "unknown preference [SHARDS]".to_owned(),
        }),
        other if other.starts_with("_shards:") => Err(QuorixError::IllegalArgument {
            reason: "unknown preference [SHARDS]".to_owned(),
        }),
        other => {
            let pref_type = other.split(':').next().unwrap_or(other);
            Err(QuorixError::IllegalArgument {
                reason: format!("no Preference for [{pref_type}]"),
            })
        }
    }
}

/// Parses and validates an optional `preference` query value into an optional `_shards:` list
/// and copy-selection policy, matching OpenSearch 3.10.1 `Preference.parse` and
/// `OperationRouting.preferenceActiveShardIterator`.
pub fn parse_preference_checked(
    raw: Option<&str>,
) -> QuorixResult<(Option<BTreeSet<u32>>, SearchPreference)> {
    let Some(pref) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok((None, SearchPreference::Default));
    };
    if let Some(after) = pref.strip_prefix("_shards:") {
        let (list, inner) = match after.split_once('|') {
            Some((l, r)) => (l, r.trim()),
            None => (after, ""),
        };
        let mut shards = BTreeSet::new();
        for part in list.split(',').filter(|part| !part.is_empty()) {
            let shard = part
                .trim()
                .parse::<u32>()
                .map_err(|_| QuorixError::IllegalArgument {
                    reason: format!("For input string: \"{part}\""),
                })?;
            shards.insert(shard);
        }
        let policy = if inner.is_empty() {
            SearchPreference::Default
        } else {
            parse_inner_preference(inner)?
        };
        return Ok((Some(shards), policy));
    }
    if pref.starts_with('_') {
        let policy = parse_inner_preference(pref)?;
        return Ok((None, policy));
    }
    Ok((None, SearchPreference::Custom(pref.to_owned())))
}

/// The shards that `preference=_shards:..` allows; `None` for any other preference.
pub(crate) fn preference_shards(preference: Option<&str>) -> QuorixResult<Option<BTreeSet<u32>>> {
    parse_preference_checked(preference).map(|(shards, _)| shards)
}

fn addr_host(addr: &str) -> &str {
    if let Some(rest) = addr.strip_prefix('[')
        && let Some((host, _)) = rest.split_once(']')
    {
        return host;
    }
    addr.rsplit_once(':').map_or(addr, |(host, _)| host)
}

fn is_coordinating_only(node: &ClusterNode) -> bool {
    node.roles.iter().any(|r| r == "coordinating_only")
        || !node
            .roles
            .iter()
            .any(|r| matches!(r.as_str(), "data" | "cluster_manager" | "master" | "ingest"))
}

fn parse_selector_bool(raw: &str) -> bool {
    !raw.eq_ignore_ascii_case("false")
}

/// Resolves `_only_nodes:` / `_prefer_nodes:` selectors in sequence against `nodes`, following
/// OpenSearch 3.10.1 `DiscoveryNodes.resolveNodes` (plus `_id:` and `_name:` wildcards).
#[must_use]
pub fn resolve_node_ids<'a>(
    nodes: impl IntoIterator<Item = &'a ClusterNode> + Clone,
    me: Option<&NodeId>,
    manager: Option<&NodeId>,
    selectors: &[String],
) -> BTreeSet<NodeId> {
    let mut selected = BTreeSet::new();
    for sel in selectors {
        if sel == "_local" {
            if let Some(local) = me {
                selected.insert(local.clone());
            }
            continue;
        }
        if matches!(sel.as_str(), "_master" | "_cluster_manager") {
            if let Some(mgr) = manager {
                selected.insert(mgr.clone());
            }
            continue;
        }
        if nodes.clone().into_iter().any(|n| n.id.as_str() == sel) {
            for node in nodes.clone() {
                if node.id.as_str() == sel {
                    selected.insert(node.id.clone());
                }
            }
            continue;
        }
        for node in nodes.clone() {
            if sel == "_all"
                || wildcard_match(sel, &node.name)
                || wildcard_match(sel, addr_host(&node.data_addr))
                || wildcard_match(sel, addr_host(&node.control_addr))
                || wildcard_match(sel, addr_host(&node.http_addr))
            {
                selected.insert(node.id.clone());
            }
        }
        if let Some((key, pat)) = sel.split_once(':') {
            match key {
                "_id" => {
                    for node in nodes.clone() {
                        if wildcard_match(pat, node.id.as_str()) {
                            selected.insert(node.id.clone());
                        }
                    }
                }
                "_name" => {
                    for node in nodes.clone() {
                        if wildcard_match(pat, &node.name) {
                            selected.insert(node.id.clone());
                        }
                    }
                }
                "data" | "ingest" => {
                    let include = parse_selector_bool(pat);
                    for node in nodes.clone() {
                        if node.roles.iter().any(|r| r == key) {
                            if include {
                                selected.insert(node.id.clone());
                            } else {
                                selected.remove(&node.id);
                            }
                        }
                    }
                }
                "cluster_manager" | "master" => {
                    let include = parse_selector_bool(pat);
                    for node in nodes.clone() {
                        if node
                            .roles
                            .iter()
                            .any(|r| matches!(r.as_str(), "cluster_manager" | "master"))
                        {
                            if include {
                                selected.insert(node.id.clone());
                            } else {
                                selected.remove(&node.id);
                            }
                        }
                    }
                }
                "coordinating_only" => {
                    let include = parse_selector_bool(pat);
                    for node in nodes.clone() {
                        if is_coordinating_only(node) {
                            if include {
                                selected.insert(node.id.clone());
                            } else {
                                selected.remove(&node.id);
                            }
                        }
                    }
                }
                _ => {
                    let include = parse_selector_bool(pat);
                    for node in nodes.clone() {
                        if node
                            .roles
                            .iter()
                            .any(|r| r == key && !matches!(r.as_str(), "data" | "ingest"))
                        {
                            if include {
                                selected.insert(node.id.clone());
                            } else {
                                selected.remove(&node.id);
                            }
                        }
                        if node
                            .attributes
                            .iter()
                            .any(|(ak, av)| wildcard_match(key, ak) && wildcard_match(pat, av))
                        {
                            selected.insert(node.id.clone());
                        }
                    }
                }
            }
        }
    }
    selected
}

/// Error message matching OpenSearch 3.10.1 when `_only_nodes:` selects no usable copy.
#[must_use]
pub fn only_nodes_error(selectors: &[String], index: &str, shard: u32) -> String {
    let noun = if selectors.len() == 1 {
        "criteria"
    } else {
        "criterion"
    };
    format!(
        "no data nodes with {noun} [{}] found for shard: [{index}][{shard}]",
        selectors.join(",")
    )
}

/// Deterministic 64-bit hash used for custom `preference` strings.
#[must_use]
pub fn preference_hash(text: &str, index: &str, shard: u32, node: &NodeId) -> u64 {
    let shard_bytes = shard.to_le_bytes();
    let parts = [
        text.as_bytes(),
        index.as_bytes(),
        &shard_bytes,
        node.as_str().as_bytes(),
    ];
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for part in parts {
        for &byte in part {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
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
/// Indices for which `is_split(meta)` is true (already using separate physical shard engines)
/// only record `index_shards`; they do not add the whole-index `_quorix_shards` filter because
/// unit selection already restricts the search.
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

    #[test]
    fn preference_parsing_matches_opensearch_rules() {
        assert_eq!(
            parse_preference_checked(Some("_onlyLocal")).unwrap(),
            (None, SearchPreference::OnlyLocal)
        );
        assert_eq!(
            parse_preference_checked(Some("_primaryFirst")).unwrap(),
            (None, SearchPreference::PrimaryFirst)
        );
        assert_eq!(
            parse_preference_checked(Some("_replicaFirst")).unwrap(),
            (None, SearchPreference::ReplicaFirst)
        );
        assert_eq!(
            parse_preference_checked(Some("_search_replica")).unwrap(),
            (None, SearchPreference::SearchReplica)
        );
        assert_eq!(
            parse_preference_checked(Some("_shards:1|")).unwrap(),
            (Some(BTreeSet::from([1])), SearchPreference::Default)
        );
        assert_eq!(
            parse_preference_checked(Some("session-42")).unwrap(),
            (None, SearchPreference::Custom("session-42".to_owned()))
        );
        for bad in [
            "_randomize",
            "_bogus",
            "_shards",
            "_shards:0|session-42",
            "_shards:0|_shards:1",
            "_shards:0|_bogus",
            "_only_nodes",
            "_prefer_nodes",
        ] {
            let err = parse_preference_checked(Some(bad)).unwrap_err();
            assert_eq!(err.status_code(), 400, "{bad}: {err}");
        }
        assert_eq!(
            parse_preference_checked(Some("_bogus:1"))
                .unwrap_err()
                .formatted_reason(),
            "no Preference for [_bogus]"
        );
        assert_eq!(
            parse_preference_checked(Some("_shards:0|_shards:1"))
                .unwrap_err()
                .formatted_reason(),
            "unknown preference [SHARDS]"
        );
    }

    #[test]
    fn node_selectors_apply_roles_and_attributes_in_order() {
        let make = |id: &str, name: &str, roles: &[&str], zone: &str| ClusterNode {
            id: NodeId::new(id).unwrap(),
            raft_id: 1,
            name: name.to_owned(),
            control_addr: "127.0.0.1:9300".to_owned(),
            data_addr: "127.0.0.1:9400".to_owned(),
            http_addr: "127.0.0.1:9200".to_owned(),
            roles: roles.iter().map(|r| (*r).to_owned()).collect(),
            version: "1.0.9".to_owned(),
            attributes: BTreeMap::from([("zone".to_owned(), zone.to_owned())]),
            present: true,
            placement_version: 4,
            process_id: String::new(),
        };
        let n1 = make("id-1", "alpha", &["data", "cluster_manager"], "a");
        let n2 = make("id-2", "beta", &["data", "ingest"], "b");
        let nodes = [&n1, &n2];
        let picked = resolve_node_ids(
            nodes,
            Some(&n1.id),
            Some(&n1.id),
            &["_all".to_owned(), "cluster_manager:false".to_owned()],
        );
        assert_eq!(picked, BTreeSet::from([n2.id.clone()]));
        let local = resolve_node_ids(nodes, Some(&n2.id), Some(&n1.id), &["_local".to_owned()]);
        assert_eq!(local, BTreeSet::from([n2.id.clone()]));
        let attr = resolve_node_ids(nodes, Some(&n1.id), Some(&n1.id), &["zo*:a".to_owned()]);
        assert_eq!(attr, BTreeSet::from([n1.id.clone()]));
    }
}
