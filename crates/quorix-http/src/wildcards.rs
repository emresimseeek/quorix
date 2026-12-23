//! `expand_wildcards`, `ignore_unavailable` and `allow_no_indices` for the cluster endpoints that
//! name indices: which of the indices a name or pattern reaches the request keeps.

use std::collections::BTreeMap;

use quorix_common::{QuorixError, QuorixResult};

use crate::engine::SingleNodeEngine;

/// Which states of indices a wildcard reaches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Expansion {
    pub open: bool,
    pub closed: bool,
    pub hidden: bool,
}

impl Expansion {
    /// Parses `expand_wildcards` (a comma separated list of `open`, `closed`, `hidden`, `all`,
    /// `none`); `default` applies when the parameter is absent.
    pub(crate) fn parse(raw: Option<&str>, default: Self) -> QuorixResult<Self> {
        let Some(raw) = raw else {
            return Ok(default);
        };
        let mut out = Self {
            open: false,
            closed: false,
            hidden: false,
        };
        for token in raw.split(',').map(str::trim).filter(|t| !t.is_empty()) {
            match token {
                "open" => out.open = true,
                "closed" => out.closed = true,
                "hidden" => out.hidden = true,
                "all" => {
                    out = Self {
                        open: true,
                        closed: true,
                        hidden: true,
                    };
                }
                "none" => {}
                other => {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("No valid expand wildcard value [{other}]"),
                    });
                }
            }
        }
        Ok(out)
    }
}

fn flag(params: &BTreeMap<String, String>, name: &str, default: bool) -> QuorixResult<bool> {
    match params.get(name).map(String::as_str) {
        None => Ok(default),
        Some("" | "true") => Ok(true),
        Some("false") => Ok(false),
        Some(other) => Err(QuorixError::IllegalArgument {
            reason: format!(
                "Failed to parse value [{other}] as only [true] or [false] are allowed for parameter [{name}]"
            ),
        }),
    }
}

/// The indices `expr` names under the request parameters. Names written out in full are kept
/// whatever their state; the ones a pattern, `_all` or an alias reached are kept when their state
/// is expanded.
pub(crate) fn resolve(
    engine: &SingleNodeEngine,
    expr: Option<&str>,
    params: &BTreeMap<String, String>,
    default: Expansion,
    default_ignore_unavailable: bool,
) -> QuorixResult<Vec<String>> {
    let expansion = Expansion::parse(params.get("expand_wildcards").map(String::as_str), default)?;
    let ignore = flag(params, "ignore_unavailable", default_ignore_unavailable)?;
    let allow_none = flag(params, "allow_no_indices", true)?;
    let names = engine.resolve_indices(expr, ignore, allow_none)?;
    let parts: Vec<&str> = expr
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    let by_name: std::collections::BTreeSet<String> = parts
        .iter()
        .filter(|p| !p.contains('*') && **p != "_all")
        .filter_map(|part| engine.resolve_indices(Some(part), true, true).ok())
        .flatten()
        .collect();
    let patterned = parts.is_empty() || parts.iter().any(|p| p.contains('*') || *p == "_all");
    let state = engine.metadata_store().current_state();
    let kept: Vec<String> = names
        .into_iter()
        .filter(|name| {
            if parts.contains(&name.as_str()) || by_name.contains(name) {
                return true;
            }
            let Some(meta) = state.index_by_name(name) else {
                return true;
            };
            let closed = crate::indices_ops::is_index_closed(meta);
            if closed && !expansion.closed || !closed && !expansion.open {
                return false;
            }
            let hidden = meta
                .settings
                .extra
                .get("index.hidden")
                .is_some_and(|v| v == "true");
            !hidden
                || expansion.hidden
                || parts
                    .iter()
                    .any(|p| p.starts_with('.') && p.contains('*') && name.starts_with('.'))
        })
        .collect();
    if kept.is_empty() && patterned && !allow_none && expr.is_some() {
        return Err(QuorixError::IndexNotFound {
            index: expr.unwrap_or_default().to_owned(),
            index_uuid: None,
        });
    }
    Ok(kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPEN: Expansion = Expansion {
        open: true,
        closed: false,
        hidden: false,
    };

    #[test]
    fn expansion_reads_the_listed_states() {
        let got = Expansion::parse(Some("open,closed"), OPEN).unwrap();
        assert!(got.open && got.closed && !got.hidden);
        let none = Expansion::parse(Some("none"), OPEN).unwrap();
        assert!(!none.open && !none.closed && !none.hidden);
        assert_eq!(Expansion::parse(None, OPEN).unwrap(), OPEN);
        assert!(Expansion::parse(Some("sideways"), OPEN).is_err());
    }
}
