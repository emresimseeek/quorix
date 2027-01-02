//! Single place in `quorix-http` that asks `SecurityContext` about field visibility or masking.
//!
//! A [`SecurityContext`] can hold the unscoped request rules (`fls = Include([])`), per-index
//! rules, or the stripped `enforced_by_segments()` marker. Wrapping lookups here keeps every
//! caller on the resolved rules for one index (including all aliases and its data stream).

#![allow(clippy::disallowed_methods)]

use std::borrow::Cow;

use quorix_common::metadata::{FieldType, IndexMapping};
use quorix_common::{FieldMaskingRule, FlsPolicy, IndexRules, SecurityContext};

use crate::engine::{SearchScope, SingleNodeEngine};

/// Mapping filtered to the fields visible under a single index's [`FieldRules`].
///
/// The inner value is private so callers can only obtain a `VisibleMapping` from
/// [`FieldRules::visible_mapping`], keeping mapping expansion and validation helpers on the
/// caller's visible schema.
#[derive(Debug)]
pub(crate) struct VisibleMapping<'a>(Cow<'a, IndexMapping>);

impl VisibleMapping<'_> {
    /// Borrows the underlying filtered [`IndexMapping`].
    pub(crate) fn as_mapping(&self) -> &IndexMapping {
        &self.0
    }
}

/// Resolved field, document and masking rules for a single index.
#[derive(Debug)]
pub(crate) struct FieldRules<'a>(Cow<'a, SecurityContext>);

impl<'a> FieldRules<'a> {
    /// Resolves the rules of `sec` for `index` using its concrete name, aliases and data stream,
    /// and combines them with any `semantic` field FLS exclusions.
    pub(crate) fn for_index(
        engine: &SingleNodeEngine,
        sec: &'a SecurityContext,
        index: &str,
    ) -> Self {
        if sec.access.is_none() && !sec.has_fls() && !sec.has_masking() {
            return Self(Cow::Borrowed(sec));
        }
        let resolved = if sec.access.is_some() {
            let names = engine.access_names(index);
            let names: Vec<&str> = names.iter().map(String::as_str).collect();
            sec.for_index(&names)
        } else {
            Cow::Borrowed(sec)
        };
        if (resolved.has_fls() || resolved.has_masking())
            && let Ok(meta) = engine.index_metadata_from_state(index)
            && let Some(extra_fls) = semantic_fls_policy(&meta.mapping, &resolved)
        {
            let mut combined = resolved.into_owned();
            combined.fls = combined.fls.and(&extra_fls);
            return Self(Cow::Owned(combined));
        }
        Self(resolved)
    }

    /// Reads the already-resolved rules stored on `scope` for target position `owner`, falling
    /// back to `engine` + `sec` when the scope has no per-index rules (unrestricted requests).
    pub(crate) fn for_scope_owner(
        scope: &'a SearchScope,
        sec: &'a SecurityContext,
        owner: usize,
    ) -> Self {
        Self(Cow::Borrowed(scope.rules_for(owner, sec)))
    }

    /// Reads the already-resolved rules stored on `scope` for `index`, falling back to `sec` when
    /// the scope has no per-index rules.
    pub(crate) fn for_scope_index(
        scope: &'a SearchScope,
        sec: &'a SecurityContext,
        index: &str,
    ) -> Self {
        Self(Cow::Borrowed(scope.rules_for_index(index, sec)))
    }

    /// Prefers `scope`'s stored per-index rules when present; otherwise resolves via `engine`.
    pub(crate) fn for_scope_index_or_engine(
        scope: Option<&'a SearchScope>,
        engine: &SingleNodeEngine,
        sec: &'a SecurityContext,
        index: &str,
    ) -> Self {
        match scope {
            Some(sc) if !sc.snapshot.rules.is_empty() => Self::for_scope_index(sc, sec, index),
            _ => Self::for_index(engine, sec, index),
        }
    }

    /// Wraps rules that were already resolved for a single index (for example inside
    /// `DerivedOverlaySegment` or `user_scope`).
    pub(crate) fn from_resolved(sec: &'a SecurityContext) -> Self {
        Self(Cow::Borrowed(sec))
    }

    /// Resolves the rules for `index` as an owned [`SecurityContext`].
    pub(crate) fn into_owned(self) -> SecurityContext {
        self.0.into_owned()
    }

    /// Borrows the underlying resolved [`SecurityContext`] for lower crates.
    pub(crate) fn as_security_context(&self) -> &SecurityContext {
        &self.0
    }

    /// Returns `true` when no document, field or masking rules apply to this index.
    pub(crate) fn hides_nothing(&self) -> bool {
        self.0.hides_nothing()
    }

    /// Returns `true` when a document rule applies to this index.
    pub(crate) fn has_dls(&self) -> bool {
        self.0.has_dls()
    }

    /// Returns `true` when a field rule applies to this index.
    pub(crate) fn has_fls(&self) -> bool {
        self.0.has_fls()
    }

    /// Returns `true` when a masking rule applies to this index.
    pub(crate) fn has_masking(&self) -> bool {
        self.0.has_masking()
    }

    /// Returns `true` when `field` is permitted by FLS on this index.
    pub(crate) fn is_allowed(&self, field: &str) -> bool {
        self.0.is_field_allowed(field)
    }

    /// Returns the first masking rule matching `field`, if any.
    pub(crate) fn masking_rule_for(&self, field: &str) -> Option<&FieldMaskingRule> {
        self.0.masking_rule_for(field)
    }

    /// Returns `true` when `field` is permitted by FLS and has no masking rule.
    pub(crate) fn is_unmasked(&self, field: &str) -> bool {
        self.0.can_access_field_unmasked(field)
    }

    /// Returns `true` when both an alias/multi-field and its target are permitted by FLS.
    pub(crate) fn is_field_and_target_allowed(&self, field: &str, target: &str) -> bool {
        self.0.is_field_allowed(field) && self.0.is_field_allowed(target)
    }

    /// Returns `true` when both an alias/multi-field and its target are permitted and unmasked.
    pub(crate) fn is_field_and_target_unmasked(&self, field: &str, target: &str) -> bool {
        self.0.can_access_field_unmasked(field) && self.0.can_access_field_unmasked(target)
    }

    /// Returns `true` when FLS or masking could restrict a descendant below `path`.
    pub(crate) fn may_hide_or_mask_descendant(&self, path: &str) -> bool {
        self.0.fls_may_hide_descendant(path) || self.0.may_mask_descendant(path)
    }

    /// Returns `true` when a `flat_object` root at `path` may be exposed as a whole.
    pub(crate) fn is_flat_object_visible(&self, path: &str) -> bool {
        self.0.is_field_allowed(path) && !self.may_hide_or_mask_descendant(path)
    }

    /// Returns `true` when `path` is visible in `mapping`, hiding `flat_object` roots if any
    /// descendant is hidden or masked and hiding aliases whose target is hidden or carries
    /// different masking rules.
    pub(crate) fn is_visible_in_mapping(&self, mapping: &IndexMapping, path: &str) -> bool {
        if !self.0.is_field_allowed(path) {
            return false;
        }
        let Some(field) = mapping.get_field_path(path) else {
            return true;
        };
        match field.field_type {
            FieldType::FlatObject => !self.may_hide_or_mask_descendant(path),
            FieldType::Alias => field.alias_path.as_deref().is_none_or(|target| {
                self.0.is_field_allowed(target)
                    && self.0.masking_rule_for(path) == self.0.masking_rule_for(target)
            }),
            _ => true,
        }
    }

    /// Returns `true` when `field` is an object-like field that is itself allowed or has an FLS
    /// include rule that can match a descendant beneath `path`.
    pub(crate) fn allows_object_or_descendant(&self, path: &str) -> bool {
        fls_allows_object_or_descendant(&self.0.fls, path)
    }

    /// Returns `mapping` wrapped as a [`VisibleMapping`] with hidden fields removed, borrowing
    /// `mapping` unchanged when no FLS rule is active.
    pub(crate) fn visible_mapping<'m>(&self, mapping: &'m IndexMapping) -> VisibleMapping<'m> {
        VisibleMapping(self.visible_mapping_cow(mapping))
    }

    /// Returns `mapping` with fields hidden by these rules removed, borrowing `mapping` unchanged
    /// when neither FLS nor masking rules are active.
    pub(crate) fn visible_mapping_cow<'m>(
        &self,
        mapping: &'m IndexMapping,
    ) -> Cow<'m, IndexMapping> {
        if !self.0.has_fls() && !self.0.has_masking() {
            return Cow::Borrowed(mapping);
        }
        let mut cloned = IndexMapping::clone(mapping);
        retain_visible_mapping("", &mut cloned.fields, self);
        Cow::Owned(cloned)
    }
}

fn retain_visible_mapping(
    parent: &str,
    fields: &mut std::collections::BTreeMap<String, quorix_common::metadata::FieldMapping>,
    rules: &FieldRules<'_>,
) {
    fields.retain(|name, field| {
        let path = if parent.is_empty() {
            name.clone()
        } else {
            format!("{parent}.{name}")
        };
        let had_fields = !field.sub_fields.is_empty();
        retain_visible_mapping(&path, &mut field.sub_fields, rules);
        let is_object = matches!(field.field_type, FieldType::Object | FieldType::Nested);
        if field.field_type == FieldType::Nested {
            // The path stays nested when all fields below it are hidden.
            !field.sub_fields.is_empty() || rules.is_allowed(&path)
        } else if is_object && had_fields {
            !field.sub_fields.is_empty()
        } else if field.field_type == FieldType::FlatObject {
            rules.is_flat_object_visible(&path)
        } else if field.field_type == FieldType::Alias {
            rules.is_allowed(&path)
                && field.alias_path.as_deref().is_none_or(|target| {
                    rules.is_allowed(target)
                        && rules.masking_rule_for(&path) == rules.masking_rule_for(target)
                })
        } else {
            rules.is_allowed(&path)
        }
    });
}

fn fls_allows_object_or_descendant(policy: &FlsPolicy, path: &str) -> bool {
    match policy {
        FlsPolicy::Unrestricted | FlsPolicy::Exclude(_) => policy.is_field_allowed(path),
        FlsPolicy::Include(patterns) => {
            if policy.is_field_allowed(path) {
                return true;
            }
            let prefix = format!("{path}.");
            let depth = path.split('.').count();
            patterns.iter().any(|p| {
                if p.starts_with(&prefix) {
                    return true;
                }
                let pat_prefix: String = p.split('.').take(depth).collect::<Vec<_>>().join(".");
                p.split('.').count() > depth && simple_match(&pat_prefix, path)
            })
        }
        FlsPolicy::AllOf(policies) => policies
            .iter()
            .all(|p| fls_allows_object_or_descendant(p, path)),
    }
}

/// Returns `Some(FlsPolicy::Exclude(...))` hiding every `semantic` field and its generated
/// `*_semantic_info` field whenever the source `semantic` field is disallowed or masked by `sec`.
fn semantic_fls_policy(mapping: &IndexMapping, sec: &SecurityContext) -> Option<FlsPolicy> {
    let rules = FieldRules::from_resolved(sec);
    if (!rules.has_fls() && !rules.has_masking())
        || !quorix_index::mapping_has_semantic_fields(mapping)
    {
        return None;
    }
    let mut excluded = Vec::new();
    for (field_path, info_path) in quorix_index::collect_semantic_info_paths(mapping) {
        if !rules.is_unmasked(&field_path) {
            excluded.push(info_path);
            excluded.push(field_path);
        }
    }
    (!excluded.is_empty()).then_some(FlsPolicy::Exclude(excluded))
}

/// Wildcard matcher supporting `*` segments against a field path.
pub(crate) fn simple_match(pattern: &str, text: &str) -> bool {
    match pattern.split_once('*') {
        None => pattern == text,
        Some((head, rest)) => {
            let Some(mut tail) = text.strip_prefix(head) else {
                return false;
            };
            let mut parts = rest.split('*').peekable();
            while let Some(part) = parts.next() {
                if parts.peek().is_none() {
                    return tail.ends_with(part);
                }
                match tail.find(part) {
                    Some(at) => tail = &tail[at + part.len()..],
                    None => return false,
                }
            }
            true
        }
    }
}

/// Returns `true` when `sec` carries no document, field or masking rules for `names`.
pub(crate) fn are_names_rules_free(sec: &SecurityContext, names: &[&str]) -> bool {
    sec.for_index(names).hides_nothing()
}

/// Returns `true` when `sec` carries no document, field or masking rules for `index`, checking
/// its concrete name, aliases and data stream.
pub(crate) fn is_index_rules_free(
    engine: &SingleNodeEngine,
    sec: &SecurityContext,
    index: &str,
) -> bool {
    if sec.access.is_none() {
        return sec.hides_nothing();
    }
    let names = engine.access_names(index);
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    sec.for_index(&names).hides_nothing()
}

/// Effective [`IndexRules`] of `sec` for the given access `names`.
pub(crate) fn effective_rules(sec: &SecurityContext, names: &[&str]) -> IndexRules {
    let scoped = sec.for_index(names);
    IndexRules {
        dls: scoped.dls.clone(),
        fls: scoped.fls.clone(),
        masking: scoped.masking.clone(),
    }
}

/// Marks `sec` as having its rules enforced by segment readers, preserving `min_doc_count: 0` on
/// unmasked columns when no target index has a DLS rule.
pub(crate) fn enforced_by_segments_with_dls(
    sec: &SecurityContext,
    any_dls: bool,
) -> SecurityContext {
    sec.enforced_by_segments_with_dls(any_dls)
}

/// Returns `sec` with document, field and masking rules removed.
pub(crate) fn without_rules(sec: &SecurityContext) -> SecurityContext {
    sec.without_rules()
}

/// Returns `true` when `sec` has no document, field or masking rules at all (for non-index
/// metadata such as `_cat` columns or caller-identity checks).
pub(crate) fn is_unrestricted(sec: &SecurityContext) -> bool {
    sec.is_unrestricted()
}

/// Returns `true` when the request carries no document, field or masking rules, making the
/// response cacheable across identical requests from the same identity/epoch.
pub(crate) fn allows_request_cache(sec: &SecurityContext) -> bool {
    sec.dls.is_unrestricted() && !sec.has_fls() && !sec.has_masking()
}

/// Returns `true` when filter bitsets may be cached across requests.
pub(crate) fn can_cache_filter(sec: &SecurityContext) -> bool {
    !sec.has_dls() && !sec.has_fls() && !sec.has_masking()
}

/// Returns `true` when a metadata field is visible for a context without an `AccessPolicy`.
pub(crate) fn is_metadata_field_hidden(sec: &SecurityContext, field: &str) -> bool {
    sec.access.is_none() && !sec.is_field_allowed(field)
}

/// Checks whether `sec` holds no rules without looking at a specific index.
pub(crate) fn hides_nothing_raw(sec: &SecurityContext) -> bool {
    sec.hides_nothing()
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    const UNSCOPED_MAPPING_ALLOWLIST: &[&str] = &[
        "by_query.rs",
        "core_handler.rs",
        "derived_overlay.rs",
        "engine/bulk.rs",
        "engine/index_lifecycle.rs",
        "engine/partial_aggs.rs",
        "engine/query_rewrite.rs",
        "engine/replica.rs",
        "engine/search.rs",
        "engine/search_scope.rs",
        "engine/shard.rs",
        "engine/stats.rs",
        "engine/writes.rs",
        "fetch_fields.rs",
        "inner_hits.rs",
        "ltr_sltr.rs",
        "percolate_body.rs",
        "profile.rs",
        "stored_hit_fields.rs",
        "term_vectors.rs",
        "user_scope.rs",
    ];

    fn collect_rs(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_rs(&path, out);
            } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }

    #[test]
    fn unscoped_mapping_and_field_type_helpers_stay_within_allowlist() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        collect_rs(&root, &mut files);
        let mut violations = Vec::new();
        for path in files {
            let rel = path
                .strip_prefix(&root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            if rel == "field_rules.rs" {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("read source");
            if text.contains("unscoped_mapping")
                && !UNSCOPED_MAPPING_ALLOWLIST.contains(&rel.as_str())
            {
                violations.push(format!("{rel}: unexpected unscoped_mapping access"));
            }
            if text.contains("field_or_flat_leaf_type_for_targets(")
                && rel != "engine/field_validation.rs"
            {
                violations.push(format!(
                    "{rel}: use field_or_flat_leaf_type_for_targets_sec"
                ));
            }
            if text.contains(".field_kind(")
                && !matches!(rel.as_str(), "cluster_settings.rs" | "scripts_handler.rs")
            {
                violations.push(format!("{rel}: use field_kind_sec"));
            }
        }
        assert!(
            violations.is_empty(),
            "unscoped mapping or field-type helper violations:\n{}",
            violations.join("\n")
        );
    }
}
