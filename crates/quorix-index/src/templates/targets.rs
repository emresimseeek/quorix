//! Deterministic target expression resolver supporting exact index names, comma-separated
//! lists, wildcards (`*`), exclusions (`-pattern`), `_all`, `_none`, and aliases.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use quorix_common::{ClusterState, QuorixError, QuorixResult, wildcard_match};

/// Options controlling missing/empty target behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetOptions {
    /// Ignore explicitly named missing indices/aliases instead of returning 404.
    pub ignore_unavailable: bool,
    /// Allow wildcard expressions matching zero indices without returning 404.
    pub allow_no_indices: bool,
}

impl Default for TargetOptions {
    fn default() -> Self {
        Self {
            ignore_unavailable: false,
            allow_no_indices: true,
        }
    }
}

/// Per-index filter accumulator preserving exact alias filter isolation.
#[derive(Debug, Clone, Default)]
struct FilterAccum {
    /// `true` if this index was matched directly or via an unfiltered alias.
    unfiltered: bool,
    /// Raw JSON Query DSL filters from each filtered alias matching this index (OR semantics).
    filters: Vec<String>,
}

/// Result of resolving a target expression against [`ClusterState`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResolvedTarget {
    /// Deduplicated concrete index names in deterministic order.
    pub indices: Vec<String>,
    /// Per-index alias filter JSON DSL strings (empty or absent means unfiltered).
    pub index_filters: BTreeMap<String, Vec<String>>,
    /// Per-index shards that the routing of a request limits the search to (absent means all).
    pub index_shards: BTreeMap<String, BTreeSet<u32>>,
    /// Shards of indices that were left out because none of their primaries is allocated. A
    /// search counts them, neither as successful nor as failed.
    pub unassigned_shards: u32,
}

impl ResolvedTarget {
    /// Returns the filter JSON strings restricting `index`, or empty if unfiltered.
    #[must_use]
    pub fn filters_for(&self, index: &str) -> &[String] {
        self.index_filters
            .get(index)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Returns `true` if any resolved index carries a non-empty alias filter.
    #[must_use]
    pub fn has_any_filter(&self) -> bool {
        !self.index_filters.is_empty()
    }
}

/// Resolves an OpenSearch target expression (`expr`) against `state`.
///
/// Supported forms:
/// - `None`, `""`, `"_all"`, `"*"`: all concrete indices (unfiltered).
/// - `"_none"`: empty target list.
/// - Comma-separated terms evaluated left to right:
///   - `"-<pattern>"`: removes matching concrete indices (linear non-backtracking glob).
///   - `"<pattern>"` containing `*`: matches concrete indices and non-hidden aliases.
///   - exact name: matches a concrete index or an alias (attaching per-index alias filters).
pub fn resolve_targets(
    state: &ClusterState,
    expr: Option<&str>,
    opts: TargetOptions,
) -> QuorixResult<ResolvedTarget> {
    let mut all_indices: Vec<String> = state.indices_by_name.keys().cloned().collect();
    all_indices.sort();

    let raw = expr.unwrap_or("").trim();
    if raw.is_empty() || raw == "_all" || raw == "*" {
        return Ok(ResolvedTarget {
            indices: all_indices,
            index_filters: BTreeMap::new(),
            index_shards: BTreeMap::new(),
            unassigned_shards: 0,
        });
    }
    if raw == "_none" {
        return Ok(ResolvedTarget::default());
    }

    let mut all_aliases: Vec<String> = state.aliases.keys().cloned().collect();
    all_aliases.sort();
    let mut all_data_streams: Vec<String> = state.data_streams.keys().cloned().collect();
    all_data_streams.sort();

    let mut selected: BTreeMap<String, FilterAccum> = BTreeMap::new();

    for part in raw.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        if part == "_none" {
            continue;
        }
        if part == "_all" || part == "*" {
            for name in &all_indices {
                mark_unfiltered(&mut selected, name);
            }
        } else if let Some(exclude) = part.strip_prefix('-') {
            selected.retain(|name, _| !wildcard_match(exclude, name));
        } else if part.contains('*') {
            for name in &all_indices {
                if wildcard_match(part, name) {
                    mark_unfiltered(&mut selected, name);
                }
            }
            for alias_name in &all_aliases {
                if !wildcard_match(part, alias_name) {
                    continue;
                }
                if let Some(bindings) = state.alias(alias_name) {
                    for (idx_name, def) in bindings.iter() {
                        // A hidden alias answers a wildcard only when it starts with a dot.
                        if (def.is_hidden == Some(true) && !part.starts_with('.'))
                            || !state.indices_by_name.contains_key(idx_name)
                        {
                            continue;
                        }
                        apply_alias_binding(&mut selected, idx_name, def.filter.as_deref());
                    }
                }
            }
            for ds_name in &all_data_streams {
                if !wildcard_match(part, ds_name) {
                    continue;
                }
                if let Some(ds) = state.data_stream(ds_name) {
                    if ds.hidden {
                        continue;
                    }
                    for backing in &ds.backing_indices {
                        if state.indices_by_name.contains_key(backing) {
                            mark_unfiltered(&mut selected, backing);
                        }
                    }
                }
            }
        } else if let Some(ds) = state.data_stream(part) {
            for backing in &ds.backing_indices {
                if state.indices_by_name.contains_key(backing) {
                    mark_unfiltered(&mut selected, backing);
                }
            }
        } else if state.indices_by_name.contains_key(part) {
            mark_unfiltered(&mut selected, part);
        } else if let Some(bindings) = state.alias(part) {
            for (idx_name, def) in bindings.iter() {
                if !state.indices_by_name.contains_key(idx_name) {
                    continue;
                }
                apply_alias_binding(&mut selected, idx_name, def.filter.as_deref());
            }
        } else if !opts.ignore_unavailable {
            return Err(QuorixError::IndexNotFound {
                index: part.to_owned(),
                index_uuid: Some("_na_".to_owned()),
            });
        }
    }

    if selected.is_empty() && !opts.allow_no_indices {
        return Err(QuorixError::IndexNotFound {
            index: raw.to_owned(),
            index_uuid: Some("_na_".to_owned()),
        });
    }

    let mut indices = Vec::with_capacity(selected.len());
    let mut index_filters = BTreeMap::new();
    for (name, acc) in selected {
        if !acc.unfiltered && !acc.filters.is_empty() {
            index_filters.insert(name.clone(), acc.filters);
        }
        indices.push(name);
    }

    Ok(ResolvedTarget {
        indices,
        index_filters,
        index_shards: BTreeMap::new(),
        unassigned_shards: 0,
    })
}

/// Resolves the expression of a request that deletes indices. Only names of concrete indices
/// count: a pattern passes over aliases, data streams and hidden indices, and the name of an
/// alias is an error, so nothing is deleted behind another name.
pub fn resolve_delete_targets(
    state: &ClusterState,
    expr: &str,
    opts: TargetOptions,
) -> QuorixResult<Vec<String>> {
    let missing = |name: &str| QuorixError::IndexNotFound {
        index: name.to_owned(),
        index_uuid: Some("_na_".to_owned()),
    };
    let hidden = |name: &str| {
        name.starts_with(".ds-")
            || state.index_by_name(name).is_some_and(|meta| {
                let hidden = meta.settings.extra.get("index.hidden");
                hidden.is_some_and(|value| value == "true")
            })
    };
    let raw = expr.trim();
    let raw = if raw.is_empty() { "_all" } else { raw };
    let mut selected: BTreeSet<String> = BTreeSet::new();
    let mut had_wildcard = false;
    for part in raw.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        if had_wildcard && let Some(exclude) = part.strip_prefix('-') {
            selected.retain(|name| !wildcard_match(exclude, name));
        } else if part == "_all" || part.contains('*') {
            had_wildcard = true;
            let pattern = if part == "_all" { "*" } else { part };
            let matches: Vec<&String> = state
                .indices_by_name
                .keys()
                .filter(|name| wildcard_match(pattern, name))
                .filter(|name| pattern.starts_with('.') || !hidden(name))
                .collect();
            if matches.is_empty() && !opts.allow_no_indices {
                return Err(missing(part));
            }
            selected.extend(matches.into_iter().cloned());
        } else if state.indices_by_name.contains_key(part) {
            selected.insert(part.to_owned());
        } else if opts.ignore_unavailable {
            continue;
        } else if state.alias(part).is_some() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "The provided expression [{part}] matches an alias, specify the corresponding concrete indices instead."
                ),
            });
        } else {
            return Err(missing(part));
        }
    }
    if selected.is_empty() && !opts.allow_no_indices {
        return Err(missing(raw));
    }
    for ds in state.data_streams.values() {
        if let Some(index) = ds.current_write_index()
            && selected.contains(index)
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "index [{index}] is the write index for data stream [{}] and cannot be deleted",
                    ds.name
                ),
            });
        }
    }
    Ok(selected.into_iter().collect())
}

fn mark_unfiltered(selected: &mut BTreeMap<String, FilterAccum>, index_name: &str) {
    let entry = selected.entry(index_name.to_owned()).or_default();
    entry.unfiltered = true;
    entry.filters.clear();
}

fn apply_alias_binding(
    selected: &mut BTreeMap<String, FilterAccum>,
    index_name: &str,
    filter: Option<&str>,
) {
    let entry = selected.entry(index_name.to_owned()).or_default();
    if entry.unfiltered {
        return;
    }
    match filter.map(str::trim).filter(|f| !f.is_empty()) {
        None => {
            entry.unfiltered = true;
            entry.filters.clear();
        }
        Some(f) => {
            if !entry.filters.iter().any(|existing| existing == f) {
                entry.filters.push(f.to_owned());
            }
        }
    }
}
