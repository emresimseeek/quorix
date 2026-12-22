//! Multi-role Document-Level Security (DLS) OR-union algebra and injection-safe template
//! substitution.
//!
//! Semantics mirror OpenSearch 3.10.1:
//! - If **any** matching role granting the action on an index has `dls: None`, the effective DLS
//!   is [`EffectiveDls::Unrestricted`].
//! - Otherwise, each role's template is substituted with JSON-safe escaping and combined into an
//!   order-independent OR-union ([`EffectiveDls::UnionQueries`]).
//! - Whenever **any** contributing role template references `${user.name}`, `bypass_cache` is set
//!   to `true` so high-cardinality per-user bitsets never thrash the shared `foyer` DLS cache.

use std::fmt;
use std::sync::Arc;

use quorix_common::{DlsFilter, SecurityContext};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_64;

use crate::rbac::{IndexPermission, UserIdentity};

/// Marker substring identifying high-cardinality per-user DLS templates that must bypass cache.
pub const HIGH_CARDINALITY_USER_TEMPLATE_MARKER: &str = "${user.name}";

/// Error returned while evaluating a DLS clause into a roaring doc-ID bitmap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DlsError {
    /// Underlying clause evaluator failed.
    EvaluationFailed {
        /// Human-readable error message.
        reason: String,
    },
}

impl fmt::Display for DlsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EvaluationFailed { reason } => f.write_str(reason),
        }
    }
}

impl std::error::Error for DlsError {}

/// Effective Document-Level Security policy computed across all matching roles for an index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum EffectiveDls {
    /// At least one matching role grants unrestricted document access (`dls: None`).
    Unrestricted,
    /// OR-union of substituted DLS clauses across matching restricted roles.
    ///
    /// An empty `clauses` vector fails closed and matches zero documents.
    UnionQueries {
        /// Sorted, deduplicated, post-substitution DLS clause JSON strings.
        clauses: Vec<String>,
        /// Order-independent XXH3-64 hash over `clauses`.
        canonical_hash: u64,
        /// `true` when any contributing role template references `${user.name}`.
        bypass_cache: bool,
    },
}

impl EffectiveDls {
    /// Returns `true` when no DLS restriction applies.
    #[must_use]
    pub const fn is_unrestricted(&self) -> bool {
        matches!(self, Self::Unrestricted)
    }

    /// Returns `true` when this DLS policy must bypass the shared `foyer` bitset cache.
    #[must_use]
    pub const fn bypass_cache(&self) -> bool {
        match self {
            Self::Unrestricted => false,
            Self::UnionQueries { bypass_cache, .. } => *bypass_cache,
        }
    }

    /// Returns the canonical post-substitution XXH3-64 hash when DLS is restricted.
    #[must_use]
    pub const fn canonical_hash(&self) -> Option<u64> {
        match self {
            Self::Unrestricted => None,
            Self::UnionQueries { canonical_hash, .. } => Some(*canonical_hash),
        }
    }

    /// Serializes this effective DLS policy into a Query DSL JSON string (`None` if unrestricted).
    #[must_use]
    pub fn raw_union_json(&self) -> Option<String> {
        match self {
            Self::Unrestricted => None,
            Self::UnionQueries { clauses, .. } => match clauses.as_slice() {
                [] => Some(r#"{"match_none":{}}"#.to_owned()),
                [single] => Some(single.clone()),
                many => Some(format!(
                    r#"{{"bool":{{"should":[{}],"minimum_should_match":1}}}}"#,
                    many.join(",")
                )),
            },
        }
    }

    /// Converts this effective DLS policy into a [`DlsFilter`] for [`SecurityContext`].
    #[must_use]
    pub fn to_dls_filter(&self) -> DlsFilter {
        match self {
            Self::Unrestricted => DlsFilter::Unrestricted,
            Self::UnionQueries {
                canonical_hash,
                bypass_cache,
                ..
            } => DlsFilter::Predicate {
                expr_hash: *canonical_hash,
                raw_query_json: self.raw_union_json().unwrap_or_default(),
                has_user_substitution: *bypass_cache,
            },
        }
    }

    /// Injects this effective DLS policy into a [`SecurityContext`].
    #[must_use]
    pub fn inject_into_context(&self, ctx: SecurityContext) -> SecurityContext {
        ctx.with_dls(self.to_dls_filter())
    }
}

/// Returns `true` if `template` references the high-cardinality `${user.name}` placeholder.
#[must_use]
pub fn uses_high_cardinality_user_template(template: &str) -> bool {
    template.contains(HIGH_CARDINALITY_USER_TEMPLATE_MARKER) || template.contains("${user_name}")
}

/// Escapes `raw` so it is safe to embed inside a JSON string literal without breaking out or
/// injecting JSON structure.
#[must_use]
fn escape_json_string_content(raw: &str) -> String {
    match serde_json::to_string(raw) {
        Ok(quoted) => quoted
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or("")
            .to_owned(),
        Err(_) => String::new(),
    }
}

/// Value of the variable `name` for `user`, ready to stand inside a JSON string (`user.roles` and
/// `user.securityRoles` are a list of quoted strings). Dots may be written as underscores.
fn user_variable(name: &str, user: &UserIdentity, security_roles: &[String]) -> Option<String> {
    let quoted = |roles: &[String]| {
        roles
            .iter()
            .map(|role| format!("\"{}\"", escape_json_string_content(role)))
            .collect::<Vec<_>>()
            .join(",")
    };
    match name {
        "user.name" | "user_name" => Some(escape_json_string_content(&user.username)),
        "user.roles" | "user_roles" => Some(quoted(&user.backend_roles)),
        "user.securityRoles" | "user_securityRoles" => Some(quoted(security_roles)),
        _ => user
            .attributes
            .iter()
            .find(|(key, _)| {
                ["attr.internal.", "attr."].iter().any(|prefix| {
                    let full = format!("{prefix}{key}");
                    name == full || name == full.replace('.', "_")
                })
            })
            .map(|(_, value)| escape_json_string_content(value)),
    }
}

/// Replaces the `${...}` variables of an index pattern or document-level query with the values of
/// `user`. Values are escaped for JSON and never expanded again. Returns `None` when a variable has
/// no value for this user.
#[must_use]
pub fn substitute_user_variables(
    template: &str,
    user: &UserIdentity,
    security_roles: &[String],
) -> Option<String> {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(start) = rest.find("${") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + 2..];
        let end = after_open.find('}')?;
        out.push_str(&user_variable(&after_open[..end], user, security_roles)?);
        rest = &after_open[end + 1..];
    }
    out.push_str(rest);
    Some(out)
}

/// Computes an order-independent XXH3-64 canonical hash over a slice of DLS clause strings.
#[must_use]
pub fn canonical_dls_hash(clauses: &[String]) -> u64 {
    let mut canonical: Vec<&str> = clauses
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    canonical.sort_unstable();
    canonical.dedup();

    let mut framed = Vec::new();
    for clause in canonical {
        framed.extend_from_slice(&(clause.len() as u64).to_le_bytes());
        framed.extend_from_slice(clause.as_bytes());
    }
    xxh3_64(&framed)
}

/// Combines the document-level queries of all `matching_permissions`: a document is visible when one
/// of the queries matches it.
///
/// - Permissions without a query do not lift the queries of the others. They only count when no
///   permission carries a query; then the index is unrestricted.
/// - Without any permission no document is visible.
/// - A query with a variable that has no value for `user` matches nothing.
/// - `bypass_cache` is set when a query depends on `${user.name}`.
#[must_use]
pub fn compute_effective_dls(
    matching_permissions: &[IndexPermission],
    user: &UserIdentity,
    security_roles: &[String],
) -> EffectiveDls {
    let templates: Vec<&str> = matching_permissions
        .iter()
        .filter_map(|perm| perm.dls.as_deref())
        .map(str::trim)
        .filter(|template| !template.is_empty())
        .collect();
    if templates.is_empty() && !matching_permissions.is_empty() {
        return EffectiveDls::Unrestricted;
    }

    let mut bypass_cache = false;
    let mut clauses = Vec::with_capacity(templates.len());
    for template in templates {
        bypass_cache |= uses_high_cardinality_user_template(template);
        if let Some(clause) = substitute_user_variables(template, user, security_roles) {
            clauses.push(clause);
        }
    }
    clauses.sort_unstable();
    clauses.dedup();
    let canonical_hash = canonical_dls_hash(&clauses);

    EffectiveDls::UnionQueries {
        clauses,
        canonical_hash,
        bypass_cache,
    }
}

/// Evaluates an [`EffectiveDls`] policy into a [`RoaringBitmap`] capped to `0..max_doc`.
///
/// Returns `Ok(None)` for [`EffectiveDls::Unrestricted`]. For an empty restricted union, fails
/// closed and returns an empty bitmap.
pub fn evaluate_effective_dls_bitmap<F>(
    effective_dls: &EffectiveDls,
    max_doc: u32,
    mut eval_clause: F,
) -> Result<Option<Arc<RoaringBitmap>>, DlsError>
where
    F: FnMut(&str) -> Result<RoaringBitmap, DlsError>,
{
    match effective_dls {
        EffectiveDls::Unrestricted => Ok(None),
        EffectiveDls::UnionQueries { clauses, .. } => {
            let mut union = RoaringBitmap::new();
            for clause in clauses {
                let mut part = eval_clause(clause)?;
                if max_doc < u32::MAX {
                    part.remove_range(max_doc..);
                }
                union |= part;
            }
            Ok(Some(Arc::new(union)))
        }
    }
}
