//! Permissions of one authenticated user, compiled from the stored roles.

use std::collections::{BTreeSet, HashMap};
use std::sync::Mutex;

use quorix_common::{
    AccessPolicy, FieldMaskingRule, FlsPolicy, IndexRules, METADATA_FIELDS, MaskingAlgorithm,
    is_valid_field_pattern,
};

use crate::dls::{compute_effective_dls, substitute_user_variables};
use crate::rbac::{
    ActionGroupRegistry, IndexPermission, RoleDefinition, UserIdentity, security_pattern_match,
};
use crate::source_projector::{FieldMaskSpec, parse_masked_field_rule};

/// [`AccessPolicy`] of one user. Compiled once per user and version of the security configuration.
#[derive(Debug)]
pub struct UserAccess {
    user: UserIdentity,
    roles: Vec<String>,
    /// Actions (patterns) granted at cluster level.
    cluster_actions: BTreeSet<String>,
    /// Index permissions of all roles; action groups are resolved, user variables replaced.
    index_permissions: Vec<IndexPermission>,
    has_rules: bool,
    /// Rules per index, by its names joined with a comma.
    rules: Mutex<HashMap<String, IndexRules>>,
}

impl UserAccess {
    /// Compiles the permissions that `roles` grant to `user`.
    #[must_use]
    pub fn new(
        user: UserIdentity,
        roles: &[RoleDefinition],
        action_groups: &ActionGroupRegistry,
    ) -> Self {
        let names: Vec<String> = roles.iter().map(|role| role.name.clone()).collect();
        let expand = |actions: &[String]| -> BTreeSet<String> {
            actions
                .iter()
                .flat_map(|action| action_groups.expand(action))
                .collect()
        };
        let mut cluster_actions = BTreeSet::new();
        let mut index_permissions = Vec::new();
        for role in roles {
            cluster_actions.extend(expand(&role.cluster_permissions));
            for permission in &role.index_permissions {
                index_permissions.push(IndexPermission {
                    index_patterns: permission
                        .index_patterns
                        .iter()
                        .filter_map(|pattern| substitute_user_variables(pattern, &user, &names))
                        .collect(),
                    allowed_actions: expand(&permission.allowed_actions).into_iter().collect(),
                    ..permission.clone()
                });
            }
        }
        let has_rules = index_permissions.iter().any(permission_has_rules);
        Self {
            user,
            roles: names,
            cluster_actions,
            index_permissions,
            has_rules,
            rules: Mutex::new(HashMap::new()),
        }
    }

    /// Names of the roles the user has.
    #[must_use]
    pub fn roles(&self) -> &[String] {
        &self.roles
    }

    fn compile_rules(&self, names: &[&str]) -> IndexRules {
        // Rules apply to every action, also to those that another role grants.
        let matching: Vec<IndexPermission> = self
            .index_permissions
            .iter()
            .filter(|permission| names.iter().any(|name| permission.matches_index(name)))
            .cloned()
            .collect();
        if matching.is_empty() {
            return IndexRules::deny_all();
        }
        IndexRules {
            dls: compute_effective_dls(&matching, &self.user, &self.roles).to_dls_filter(),
            fls: field_policy(matching.iter().flat_map(|permission| &permission.fls)),
            masking: matching
                .iter()
                .flat_map(|permission| &permission.masked_fields)
                .map(|rule| masking_rule(rule))
                .collect(),
        }
    }
}

impl AccessPolicy for UserAccess {
    fn allows_cluster(&self, action: &str) -> bool {
        self.cluster_actions
            .iter()
            .any(|pattern| security_pattern_match(pattern, action))
    }

    fn allows_index(&self, action: &str, names: &[&str]) -> bool {
        self.index_permissions.iter().any(|permission| {
            names.iter().any(|name| permission.matches_index(name))
                && permission
                    .allowed_actions
                    .iter()
                    .any(|pattern| security_pattern_match(pattern, action))
        })
    }

    fn index_rules(&self, names: &[&str]) -> IndexRules {
        if !self.has_rules {
            return IndexRules::default();
        }
        let key = names.join(",");
        let mut rules = self.rules.lock().unwrap_or_else(|p| p.into_inner());
        rules
            .entry(key)
            .or_insert_with(|| self.compile_rules(names))
            .clone()
    }

    fn has_rules(&self) -> bool {
        self.has_rules
    }

    fn has_rules_overlapping(&self, target: &str) -> bool {
        if !self.has_rules {
            return false;
        }
        let normalized_target = target.replace('?', "*");
        self.index_permissions
            .iter()
            .filter(|permission| permission_has_rules(permission))
            .any(|permission| {
                permission.index_patterns.iter().any(|pattern| {
                    if pattern.starts_with('/') && pattern.ends_with('/') {
                        // Cannot prove regex disjointness from an arbitrary wildcard target.
                        return true;
                    }
                    let normalized_pattern = pattern.replace('?', "*");
                    quorix_common::patterns_overlap(&normalized_pattern, &normalized_target)
                })
            })
    }
}

fn permission_has_rules(permission: &IndexPermission) -> bool {
    permission
        .dls
        .as_deref()
        .is_some_and(|dls| !dls.trim().is_empty())
        || !permission.fls.is_empty()
        || !permission.masked_fields.is_empty()
}

/// Combines the field patterns of all roles. `~` and `!` mark hidden fields; as soon as one field is
/// hidden, only the hidden fields count and everything else is visible.
fn field_policy<'a>(patterns: impl Iterator<Item = &'a String>) -> FlsPolicy {
    let mut hidden = Vec::new();
    let mut visible = Vec::new();
    for pattern in patterns {
        match pattern.strip_prefix(['~', '!']) {
            Some(pattern) => hidden.push(pattern.to_owned()),
            None => visible.push(pattern.clone()),
        }
    }
    // A pattern that cannot be read hides everything rather than too little.
    if hidden
        .iter()
        .any(|pattern| !is_valid_field_pattern(pattern))
    {
        return FlsPolicy::Include(Vec::new());
    }
    if !hidden.is_empty() {
        FlsPolicy::Exclude(hidden)
    } else if visible.is_empty() || visible.iter().any(|pattern| pattern == "*") {
        FlsPolicy::Unrestricted
    } else {
        visible.extend(METADATA_FIELDS.iter().map(|&field| field.to_owned()));
        FlsPolicy::Include(visible)
    }
}

/// Reads a `masked_fields` entry. The value of a field with a rule that cannot be applied is left
/// out completely.
fn masking_rule(rule: &str) -> FieldMaskingRule {
    match parse_masked_field_rule(rule) {
        Ok((field, _)) if !is_valid_field_pattern(&field) => {
            FieldMaskingRule::new("*", MaskingAlgorithm::Redact)
        }
        Ok((field, spec)) => FieldMaskingRule::new(
            field,
            match spec {
                FieldMaskSpec::Blake2b256 => MaskingAlgorithm::Blake2bHash,
                FieldMaskSpec::Sha256 => MaskingAlgorithm::Sha256Hash,
                FieldMaskSpec::RegexReplace {
                    pattern,
                    replacement,
                } => MaskingAlgorithm::RegexReplace {
                    pattern: pattern.as_str().to_owned(),
                    replacement,
                },
                FieldMaskSpec::CustomAlgorithm { .. } | FieldMaskSpec::Redact => {
                    MaskingAlgorithm::Redact
                }
            },
        ),
        Err(_) => FieldMaskingRule::new(
            rule.split("::").next().unwrap_or("*").trim(),
            MaskingAlgorithm::Redact,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::{Principal, SecurityContext, Tenant};
    use std::sync::Arc;

    fn role(name: &str, index_permissions: Vec<IndexPermission>) -> RoleDefinition {
        RoleDefinition {
            name: name.to_owned(),
            cluster_permissions: vec!["cluster_composite_ops_ro".to_owned()],
            index_permissions,
            tenant_permissions: Vec::new(),
        }
    }

    fn permission(patterns: &[&str], actions: &[&str]) -> IndexPermission {
        let list = |items: &[&str]| items.iter().map(|s| (*s).to_owned()).collect();
        IndexPermission {
            index_patterns: list(patterns),
            dls: None,
            fls: Vec::new(),
            masked_fields: Vec::new(),
            allowed_actions: list(actions),
        }
    }

    fn access(roles: &[RoleDefinition]) -> UserAccess {
        let user = UserIdentity::new("alice").with_attribute("team", "red");
        UserAccess::new(user, roles, &ActionGroupRegistry::with_builtins())
    }

    #[test]
    fn grants_only_the_actions_of_matching_patterns() {
        let access = access(&[role(
            "r",
            vec![
                permission(&["logs-*", "/metrics-[0-9]+/"], &["read"]),
                permission(&["own-${user.name}", "x-${attr.internal.team}"], &["crud"]),
                permission(&["bad-${attr.internal.missing}"], &["*"]),
            ],
        )]);
        assert!(access.allows_index("indices:data/read/search", &["logs-1"]));
        assert!(access.allows_index("indices:data/read/get", &["metrics-12"]));
        assert!(!access.allows_index("indices:data/read/get", &["metrics-a"]));
        assert!(!access.allows_index("indices:data/write/index", &["logs-1"]));
        assert!(!access.allows_index("indices:admin/delete", &["logs-1"]));
        assert!(access.allows_index("indices:data/write/bulk[s]", &["own-alice"]));
        assert!(access.allows_index("indices:data/write/index", &["x-red"]));
        assert!(!access.allows_index("indices:data/read/get", &["bad-"]));
        // The permission on an alias covers the index behind it.
        assert!(access.allows_index("indices:data/read/search", &["hidden", "logs-alias"]));
        assert!(access.allows_cluster("indices:data/read/msearch"));
        assert!(!access.allows_cluster("cluster:admin/settings/update"));
    }

    #[test]
    fn context_hides_everything_until_it_is_narrowed_to_an_index() {
        let mut restricted = permission(&["logs"], &["read"]);
        restricted.dls = Some(r#"{"term":{"team":"${attr.internal.team}"}}"#.to_owned());
        restricted.fls = vec!["~secret".to_owned()];
        restricted.masked_fields = vec!["email".to_owned()];
        let open = permission(&["open", "logs"], &["read"]);
        let access = Arc::new(access(&[
            role("a", vec![restricted]),
            role("b", vec![open]),
        ]));
        let context =
            SecurityContext::new(Principal::new("alice"), Tenant::Global, 1).with_access(access);

        assert!(context.has_dls());
        assert!(!context.is_field_allowed("anything"));

        // A role without rules does not lift the rules of another role.
        let logs = context.for_index(&["logs"]);
        assert!(matches!(
            &logs.dls,
            quorix_common::DlsFilter::Predicate { raw_query_json, .. }
                if raw_query_json == r#"{"term":{"team":"red"}}"#
        ));
        assert!(!logs.is_field_allowed("secret"));
        assert!(!logs.is_field_allowed("secret.deep"));
        assert!(logs.is_field_allowed("title"));
        assert!(logs.masking_rule_for("email.keyword").is_some());

        assert!(context.for_index(&["open"]).is_unrestricted());
        assert_eq!(
            context.for_index(&["other"]).dls,
            quorix_common::DlsFilter::deny_all()
        );
    }

    #[test]
    fn hidden_fields_win_over_visible_ones() {
        let policy = |patterns: &[&str]| {
            let patterns: Vec<String> = patterns.iter().map(|s| (*s).to_owned()).collect();
            field_policy(patterns.iter())
        };
        assert_eq!(policy(&[]), FlsPolicy::Unrestricted);
        assert_eq!(policy(&["a", "*"]), FlsPolicy::Unrestricted);
        assert!(policy(&["a"]).is_field_allowed("a"));
        assert!(policy(&["a"]).is_field_allowed("_id"));
        assert!(!policy(&["a"]).is_field_allowed("b"));
        assert_eq!(
            policy(&["a", "~b"]),
            FlsPolicy::Exclude(vec!["b".to_owned()])
        );
        assert!(!policy(&["~/b.*/"]).is_field_allowed("bc"));
        assert!(policy(&["~/b.*/"]).is_field_allowed("c"));
        assert_eq!(policy(&["~/(/"]), FlsPolicy::Include(Vec::new()));
        assert!(!policy(&["~us?r"]).is_field_allowed("user.name"));
    }

    #[test]
    fn has_rules_overlapping_detects_wildcard_and_regex_remote_rules() {
        let mut secret = permission(&["east:secret-*"], &["read"]);
        secret.dls = Some(r#"{"term":{"team":"red"}}"#.to_owned());
        let broad = permission(&["east:*"], &["read"]);
        let access = Arc::new(access(&[role("a", vec![secret]), role("b", vec![broad])]));
        let ctx =
            SecurityContext::new(Principal::new("alice"), Tenant::Global, 1).with_access(access);

        assert!(ctx.has_rules_overlapping("east:*"));
        assert!(ctx.has_rules_overlapping("east:secret-1"));
        assert!(ctx.has_rules_overlapping("east:sec?et-1"));
        assert!(!ctx.has_rules_overlapping("east:logs-*"));
        assert!(!ctx.has_rules_overlapping("west:*"));

        let mut regex_rule = permission(&["/^east:p.*/"], &["read"]);
        regex_rule.fls = vec!["~ssn".to_owned()];
        let regex_access = Arc::new(access_from_roles(&[role("r", vec![regex_rule])]));
        let regex_ctx = SecurityContext::new(Principal::new("bob"), Tenant::Global, 1)
            .with_access(regex_access);
        assert!(regex_ctx.has_rules_overlapping("east:logs-*"));
    }

    fn access_from_roles(roles: &[RoleDefinition]) -> UserAccess {
        access(roles)
    }
}
