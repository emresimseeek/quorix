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
    template.contains(HIGH_CARDINALITY_USER_TEMPLATE_MARKER)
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

/// Substitutes `${user.name}`, `${user.roles}`, and `${attr.<key>}` placeholders in a single pass
/// using JSON-safe string escaping.
///
/// Single-pass evaluation ensures that substituted attribute values containing `${...}` are never
/// recursively expanded.
#[must_use]
pub fn substitute_dls_template(template: &str, user: &UserIdentity) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;

    while let Some(start) = rest.find("${") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + 2..];
        let Some(end) = after_open.find('}') else {
            // Unclosed placeholder: emit literally and stop scanning.
            out.push_str(&rest[start..]);
            return out;
        };

        let token = &after_open[..end];
        if token == "user.name" {
            out.push_str(&escape_json_string_content(&user.username));
        } else if token == "user.roles" {
            let joined = user.backend_roles.join(",");
            out.push_str(&escape_json_string_content(&joined));
        } else if let Some(attr_key) = token.strip_prefix("attr.") {
            let value = user
                .attributes
                .get(attr_key)
                .map(String::as_str)
                .unwrap_or("");
            out.push_str(&escape_json_string_content(value));
        } else {
            // Preserve unknown placeholders verbatim without panic or structure injection.
            out.push_str("${");
            out.push_str(token);
            out.push('}');
        }

        rest = &after_open[end + 1..];
    }

    out.push_str(rest);
    out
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

/// Computes the effective multi-role DLS OR-union across all matching permissions for an index.
///
/// - If **any** matching permission has `dls: None`, returns [`EffectiveDls::Unrestricted`].
/// - If `matching_permissions` is empty, fails closed with an empty `UnionQueries` (0 docs).
/// - Otherwise substitutes each template, sorts/deduplicates non-empty clauses, computes
///   `canonical_hash`, and sets `bypass_cache = true` if any contributing template contains
///   `${user.name}`.
#[must_use]
pub fn compute_effective_dls(
    matching_permissions: &[IndexPermission],
    user: &UserIdentity,
) -> EffectiveDls {
    if matching_permissions.is_empty() {
        return EffectiveDls::UnionQueries {
            clauses: Vec::new(),
            canonical_hash: 0,
            bypass_cache: false,
        };
    }

    let mut bypass_cache = false;
    let mut clauses = Vec::with_capacity(matching_permissions.len());

    for perm in matching_permissions {
        let Some(template) = perm.dls.as_deref() else {
            // OpenSearch semantics: unrestricted role takes precedence over any restricted role.
            return EffectiveDls::Unrestricted;
        };

        if uses_high_cardinality_user_template(template) {
            bypass_cache = true;
        }

        let substituted = substitute_dls_template(template, user);
        let trimmed = substituted.trim();
        if !trimmed.is_empty() {
            clauses.push(trimmed.to_owned());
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
