//! Index expression resolution with the full `IndicesOptions` of OpenSearch: `ignore_unavailable`,
//! `allow_no_indices`, `expand_wildcards` (open, closed, hidden, none), aliases and exclusions.

#![deny(unsafe_code)]

use std::collections::BTreeSet;

use quorix_common::{ClusterState, QuorixError, QuorixResult, wildcard_match};

const STATE_KEY: &str = "index.state";
const HIDDEN_KEY: &str = "index.hidden";

/// Which indices a wildcard expression expands to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndicesOptions {
    /// Skip names that do not exist instead of failing.
    pub ignore_unavailable: bool,
    /// Accept an expression that matches nothing.
    pub allow_no_indices: bool,
    /// Wildcards match open indices.
    pub expand_open: bool,
    /// Wildcards match closed indices.
    pub expand_closed: bool,
    /// Wildcards match hidden indices and aliases.
    pub expand_hidden: bool,
    /// Alias names are not accepted (delete index, remove_index).
    pub ignore_aliases: bool,
    /// An alias may name more than one index.
    pub allow_aliases_to_multiple_indices: bool,
    /// Data stream names are accepted and stand for their backing indices.
    pub allow_data_streams: bool,
}

impl IndicesOptions {
    /// `strictExpandOpen`: open indices, missing names fail, no match is fine.
    #[must_use]
    pub const fn strict_expand_open() -> Self {
        Self {
            ignore_unavailable: false,
            allow_no_indices: true,
            expand_open: true,
            expand_closed: false,
            expand_hidden: false,
            ignore_aliases: false,
            allow_aliases_to_multiple_indices: true,
            allow_data_streams: true,
        }
    }

    /// Reads `ignore_unavailable`, `allow_no_indices` and `expand_wildcards` from the query
    /// parameters; what a request does not set stays as in `self`.
    pub fn with_params(mut self, param: impl Fn(&str) -> Option<String>) -> QuorixResult<Self> {
        let flag = |name: &str, current: bool| -> QuorixResult<bool> {
            match param(name).as_deref() {
                None => Ok(current),
                Some("" | "true") => Ok(true),
                Some("false") => Ok(false),
                Some(other) => Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "Failed to parse value [{other}] as only [true] or [false] are allowed for parameter [{name}]"
                    ),
                }),
            }
        };
        self.ignore_unavailable = flag("ignore_unavailable", self.ignore_unavailable)?;
        self.allow_no_indices = flag("allow_no_indices", self.allow_no_indices)?;
        if let Some(raw) = param("expand_wildcards") {
            let (mut open, mut closed, mut hidden) = (false, false, false);
            for part in raw.split(',').map(str::trim).filter(|p| !p.is_empty()) {
                match part {
                    "open" => open = true,
                    "closed" => closed = true,
                    "hidden" => hidden = true,
                    "all" => (open, closed, hidden) = (true, true, true),
                    "none" => {}
                    other => {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("No valid expand wildcard value [{other}]"),
                        });
                    }
                }
            }
            self.expand_open = open;
            self.expand_closed = closed;
            self.expand_hidden = hidden;
        }
        Ok(self)
    }
}

fn is_closed(state: &ClusterState, name: &str) -> bool {
    state.index_by_name(name).is_some_and(|meta| {
        meta.settings
            .extra
            .get(STATE_KEY)
            .is_some_and(|v| v == "close")
    })
}

fn is_hidden(state: &ClusterState, name: &str) -> bool {
    name.starts_with(".ds-")
        || state.index_by_name(name).is_some_and(|meta| {
            meta.settings
                .extra
                .get(HIDDEN_KEY)
                .is_some_and(|v| v == "true")
        })
}

fn alias_hidden(state: &ClusterState, alias: &str) -> bool {
    state
        .alias(alias)
        .is_some_and(|b| b.values().any(|def| def.is_hidden == Some(true)))
}

fn not_found(name: &str) -> QuorixError {
    QuorixError::IndexNotFound {
        index: name.to_owned(),
        index_uuid: Some("_na_".to_owned()),
    }
}

fn state_allows(state: &ClusterState, opts: &IndicesOptions, name: &str) -> bool {
    if is_closed(state, name) {
        opts.expand_closed
    } else {
        opts.expand_open
    }
}

/// Indices behind one existing name: an index, an alias or a data stream.
fn concrete_of(state: &ClusterState, name: &str, opts: &IndicesOptions) -> Option<Vec<String>> {
    if state.indices_by_name.contains_key(name) {
        return Some(vec![name.to_owned()]);
    }
    if !opts.ignore_aliases
        && let Some(bindings) = state.alias(name)
    {
        return Some(
            bindings
                .keys()
                .filter(|index| state.indices_by_name.contains_key(*index))
                .cloned()
                .collect(),
        );
    }
    if !opts.allow_data_streams {
        return None;
    }
    state.data_stream(name).map(|ds| {
        ds.backing_indices
            .iter()
            .filter(|index| state.indices_by_name.contains_key(*index))
            .cloned()
            .collect()
    })
}

/// Indices that a wildcard pattern (or `_all`) expands to.
fn expand_pattern(
    state: &ClusterState,
    opts: &IndicesOptions,
    pattern: &str,
) -> (BTreeSet<String>, bool) {
    let all = pattern == "_all" || pattern == "*";
    let implicit_hidden = pattern.starts_with('.');
    let mut matched = false;
    let mut out = BTreeSet::new();
    let shown = |hidden: bool| !hidden || opts.expand_hidden || (implicit_hidden && !all);
    for name in state.indices_by_name.keys() {
        if !(all || wildcard_match(pattern, name)) {
            continue;
        }
        matched = true;
        if shown(is_hidden(state, name)) && state_allows(state, opts, name) {
            out.insert(name.clone());
        }
    }
    if all {
        return (out, matched);
    }
    if !opts.ignore_aliases {
        for alias in state.aliases.keys() {
            if !wildcard_match(pattern, alias) {
                continue;
            }
            matched = true;
            if !shown(alias_hidden(state, alias)) {
                continue;
            }
            if let Some(bindings) = state.alias(alias) {
                for index in bindings.keys() {
                    if state.indices_by_name.contains_key(index) && state_allows(state, opts, index)
                    {
                        out.insert(index.clone());
                    }
                }
            }
        }
    }
    for ds in state.data_streams.values() {
        if !opts.allow_data_streams || !wildcard_match(pattern, &ds.name) {
            continue;
        }
        matched = true;
        if !shown(ds.hidden) {
            continue;
        }
        for index in &ds.backing_indices {
            if state.indices_by_name.contains_key(index) && state_allows(state, opts, index) {
                out.insert(index.clone());
            }
        }
    }
    (out, matched)
}

/// Resolves `expr` (comma separated names, patterns, `-exclusions`, `_all`) to concrete index
/// names, in sorted order.
pub fn resolve_indices_with(
    state: &ClusterState,
    expr: Option<&str>,
    opts: &IndicesOptions,
) -> QuorixResult<Vec<String>> {
    let parts: Vec<&str> = expr
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    let expressions: Vec<&str> = if parts.is_empty() {
        vec!["_all"]
    } else {
        parts
    };
    let single = expressions.len() == 1;
    let fail_missing = if single {
        !opts.allow_no_indices
    } else {
        !opts.ignore_unavailable
    };
    let nothing_expands = !opts.expand_open && !opts.expand_closed;
    let mut result: BTreeSet<String> = BTreeSet::new();
    let mut wildcard_seen = false;
    for raw in &expressions {
        let trivial = single && (*raw == "_all" || *raw == "*");
        if trivial && !nothing_expands {
            let (found, _) = expand_pattern(state, opts, raw);
            result.extend(found);
            continue;
        }
        if let Some(found) = concrete_of(state, raw, opts) {
            result.extend(found);
            continue;
        }
        let (name, add) = match raw.strip_prefix('-') {
            Some(rest) if wildcard_seen => (rest, false),
            _ => (*raw, true),
        };
        if name.starts_with('_') && name != "_all" {
            return Err(QuorixError::InvalidIndexName {
                index: name.to_owned(),
                reason: "must not start with '_'.".to_owned(),
            });
        }
        let is_pattern = name.contains('*') || name == "_all";
        if !is_pattern {
            if !add && let Some(found) = concrete_of(state, name, opts) {
                for index in found {
                    result.remove(&index);
                }
                continue;
            }
            if !opts.ignore_unavailable {
                if opts.ignore_aliases && state.alias(name).is_some() {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "The provided expression [{name}] matches an alias, specify the corresponding concrete indices instead."
                        ),
                    });
                }
                return Err(not_found(name));
            }
            continue;
        }
        if nothing_expands {
            if fail_missing {
                return Err(not_found(name));
            }
            continue;
        }
        let (found, matched) = expand_pattern(state, opts, name);
        if add {
            result.extend(found);
        } else {
            for index in found {
                result.remove(&index);
            }
        }
        if !opts.allow_no_indices && !matched {
            return Err(not_found(name));
        }
        wildcard_seen = true;
    }
    if result.is_empty() && !opts.allow_no_indices {
        return Err(not_found(
            expr.filter(|e| !e.trim().is_empty()).unwrap_or("_all"),
        ));
    }
    Ok(result.into_iter().collect())
}
