//! OpenSearch 3.10.1-compatible Role-Based Access Control (RBAC) engine.
//!
//! Provides:
//! - [`ActionGroupRegistry`] with OpenSearch built-in action groups and cycle-safe recursive
//!   custom action-group expansion.
//! - [`RoleDefinition`], [`IndexPermission`], [`TenantPermission`], and [`RoleMapping`] with
//!   wildcard (`*` and `?`) matching.
//! - [`RbacEvaluator`] implementing fail-closed cluster and multi-index authorization, including
//!   exact `do_not_fail_on_forbidden` semantics (`403 security_exception`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use quorix_common::{OpenSearchErrorBody, OpenSearchErrorEnvelope, Principal, RootCause};
use serde::{Deserialize, Serialize};

use crate::freshness::SECURITY_EXCEPTION_TYPE;

/// HTTP status code emitted when RBAC authorization fails closed.
pub const SECURITY_FORBIDDEN_STATUS: u16 = 403;

/// Deterministic, non-backtracking wildcard matcher supporting `*` (zero or more Unicode scalar
/// values) and `?` (exactly one Unicode scalar value).
///
/// Runs in `O(|pattern| * |text|)` worst-case time without exponential backtracking.
#[must_use]
pub fn security_wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star, mut mark) = (usize::MAX, 0usize);

    while ti < t.len() {
        if pi < p.len() && p[pi] == '*' {
            star = pi;
            mark = ti;
            pi += 1;
        } else if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if star != usize::MAX {
            pi = star + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }

    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Matches a pattern of a role: `/.../` is a regular expression over the whole text, anything else
/// uses [`security_wildcard_match`]. An invalid expression matches nothing.
#[must_use]
pub fn security_pattern_match(pattern: &str, text: &str) -> bool {
    match pattern
        .strip_prefix('/')
        .and_then(|rest| rest.strip_suffix('/'))
    {
        Some(expression) => regex::Regex::new(&format!("^(?:{expression})$"))
            .is_ok_and(|expression| expression.is_match(text)),
        None => security_wildcard_match(pattern, text),
    }
}

/// Authenticated user identity evaluated against [`RoleMapping`]s and DLS templates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserIdentity {
    /// Authenticated username (`${user.name}`).
    pub username: String,
    /// Backend roles returned by LDAP/OIDC/SAML/internal user store (`${user.roles}`).
    pub backend_roles: Vec<String>,
    /// Arbitrary key/value user attributes (`${attr.<key>}`).
    pub attributes: BTreeMap<String, String>,
    /// Optional client IP or hostname used for host-based role mappings.
    pub host: Option<String>,
}

impl UserIdentity {
    /// Creates a [`UserIdentity`] with the given username and empty roles/attributes/host.
    #[must_use]
    pub fn new(username: impl Into<String>) -> Self {
        Self {
            username: username.into(),
            backend_roles: Vec::new(),
            attributes: BTreeMap::new(),
            host: None,
        }
    }

    /// Replaces the backend roles list.
    #[must_use]
    pub fn with_backend_roles<I, S>(mut self, roles: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.backend_roles = roles.into_iter().map(Into::into).collect();
        self
    }

    /// Inserts or replaces a single user attribute.
    #[must_use]
    pub fn with_attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes.insert(key.into(), value.into());
        self
    }

    /// Sets the client host or IP address.
    #[must_use]
    pub fn with_host(mut self, host: impl Into<String>) -> Self {
        self.host = Some(host.into());
        self
    }

    /// Converts this identity and its resolved effective roles into a [`Principal`].
    #[must_use]
    pub fn to_principal(&self, effective_roles: Vec<String>) -> Principal {
        let mut principal = Principal::new(self.username.clone())
            .with_roles(effective_roles)
            .with_backend_roles(self.backend_roles.clone());
        for (k, v) in &self.attributes {
            principal = principal.with_attribute(k.clone(), v.clone());
        }
        principal
    }
}

/// Registry of OpenSearch built-in and custom recursive action groups.
///
/// Expansion is iterative and guarded by a visited set so cyclic action-group definitions never
/// overflow the stack or loop indefinitely.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionGroupRegistry {
    groups: BTreeMap<String, Vec<String>>,
}

impl ActionGroupRegistry {
    /// Creates an empty registry with no built-in action groups.
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// Creates a registry pre-populated with OpenSearch 3.10.1 built-in action groups.
    #[must_use]
    pub fn with_builtins() -> Self {
        let mut reg = Self::empty();
        let builtins: &[(&str, &[&str])] = &[
            ("cluster_all", &["cluster:*"]),
            ("crud", &["read", "write"]),
            (
                "search",
                &[
                    "indices:data/read/search*",
                    "indices:data/read/msearch*",
                    "indices:admin/resolve/index",
                    "suggest",
                ],
            ),
            ("data_access", &["indices:data/*", "crud"]),
            (
                "create_index",
                &["indices:admin/create", "indices:admin/mapping/put"],
            ),
            (
                "write",
                &["indices:data/write*", "indices:admin/mapping/put"],
            ),
            ("manage_aliases", &["indices:admin/aliases*"]),
            (
                "read",
                &[
                    "indices:data/read*",
                    "indices:admin/mappings/fields/get*",
                    "indices:admin/resolve/index",
                ],
            ),
            ("indices_all", &["indices:*"]),
            ("delete", &["indices:data/write/delete*"]),
            (
                "cluster_composite_ops",
                &[
                    "indices:data/write/bulk",
                    "indices:admin/aliases*",
                    "indices:data/write/reindex",
                    "cluster_composite_ops_ro",
                ],
            ),
            (
                "cluster_composite_ops_ro",
                &[
                    "indices:data/read/mget",
                    "indices:data/read/msearch",
                    "indices:data/read/mtv",
                    "indices:admin/aliases/exists*",
                    "indices:admin/aliases/get*",
                    "indices:data/read/scroll",
                    "indices:admin/resolve/index",
                ],
            ),
            (
                "get",
                &["indices:data/read/get*", "indices:data/read/mget*"],
            ),
            ("manage", &["indices:monitor/*", "indices:admin/*"]),
            ("cluster_monitor", &["cluster:monitor/*"]),
            (
                "manage_snapshots",
                &["cluster:admin/snapshot/*", "cluster:admin/repository/*"],
            ),
            (
                "index",
                &[
                    "indices:data/write/index*",
                    "indices:data/write/update*",
                    "indices:admin/mapping/put",
                    "indices:data/write/bulk*",
                ],
            ),
            ("unlimited", &["*"]),
            ("indices_monitor", &["indices:monitor/*"]),
            ("suggest", &["indices:data/read/suggest*"]),
            (
                "cluster_manage_index_templates",
                &[
                    "indices:admin/template/*",
                    "indices:admin/index_template/*",
                    "cluster:admin/component_template/*",
                ],
            ),
            (
                "cluster_manage_pipelines",
                &["cluster:admin/ingest/pipeline/*"],
            ),
            (
                "manage_data_streams",
                &[
                    "indices:admin/data_stream/*",
                    "indices:monitor/data_stream/stats",
                ],
            ),
            (
                "manage_point_in_time",
                &[
                    "indices:data/read/point_in_time/create",
                    "indices:data/read/point_in_time/delete",
                    "indices:data/read/point_in_time/readall",
                    "indices:data/read/search",
                    "indices:monitor/point_in_time/segments",
                ],
            ),
            ("kibana_all_write", &["kibana:saved_objects/*/write"]),
            ("kibana_all_read", &["kibana:saved_objects/*/read"]),
        ];

        for (name, members) in builtins {
            reg.register(
                *name,
                members.iter().map(|m| (*m).to_owned()).collect::<Vec<_>>(),
            );
        }
        reg
    }

    /// Registers or replaces a named action group with its member actions or nested group names.
    pub fn register(&mut self, name: impl Into<String>, members: Vec<String>) {
        self.groups.insert(name.into(), members);
    }

    /// Returns the direct members of a registered action group, if present.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&[String]> {
        self.groups.get(name).map(Vec::as_slice)
    }

    /// Expands an action or action-group name into the full set of granted action patterns.
    ///
    /// Guards against cyclic group definitions with a visited set.
    #[must_use]
    pub fn expand(&self, action_or_group: &str) -> BTreeSet<String> {
        let mut expanded = BTreeSet::new();
        let mut visited_groups = BTreeSet::new();
        let mut stack = vec![action_or_group.to_owned()];

        while let Some(current) = stack.pop() {
            if let Some(members) = self.groups.get(&current) {
                if visited_groups.insert(current.clone()) {
                    // Keep the group name itself so callers authorizing directly by group name
                    // (e.g. "read") match cleanly as well.
                    expanded.insert(current);
                    for member in members {
                        stack.push(member.clone());
                    }
                }
            } else {
                expanded.insert(current);
            }
        }

        expanded
    }

    /// Returns `true` if any entry in `granted_patterns` (after recursive, cycle-safe expansion)
    /// matches `requested_action` using wildcard (`*` / `?`) semantics.
    #[must_use]
    pub fn grants_action(&self, granted_patterns: &[String], requested_action: &str) -> bool {
        if requested_action.is_empty() {
            return false;
        }
        for granted in granted_patterns {
            for pattern in self.expand(granted) {
                if security_pattern_match(&pattern, requested_action) {
                    return true;
                }
            }
        }
        false
    }
}

/// Multi-tenancy permission block within a [`RoleDefinition`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TenantPermission {
    /// Wildcard patterns matching tenant names.
    pub tenant_patterns: Vec<String>,
    /// Allowed tenant actions or action groups.
    pub allowed_actions: Vec<String>,
}

/// Index-scoped permission block within a [`RoleDefinition`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexPermission {
    /// Wildcard patterns matching target index names (supports `*` and `?`).
    pub index_patterns: Vec<String>,
    /// Optional Document-Level Security (DLS) query template (`None` = unrestricted).
    pub dls: Option<String>,
    /// Optional Field-Level Security (FLS) field patterns.
    pub fls: Vec<String>,
    /// Optional field masking patterns.
    pub masked_fields: Vec<String>,
    /// Allowed index actions or action groups.
    pub allowed_actions: Vec<String>,
}

impl IndexPermission {
    /// Returns `true` if any pattern in `index_patterns` matches `index`.
    #[must_use]
    pub fn matches_index(&self, index: &str) -> bool {
        self.index_patterns
            .iter()
            .any(|pattern| security_pattern_match(pattern, index))
    }
}

/// OpenSearch RBAC role definition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoleDefinition {
    /// Unique role name.
    pub name: String,
    /// Cluster-level actions or action groups granted by this role.
    pub cluster_permissions: Vec<String>,
    /// Index-level permission entries.
    pub index_permissions: Vec<IndexPermission>,
    /// Tenant-level permission entries.
    pub tenant_permissions: Vec<TenantPermission>,
}

/// Maps a role name to matching backend roles, usernames, and client host patterns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoleMapping {
    /// Target role name in [`RbacEvaluator`].
    pub role_name: String,
    /// Patterns for [`UserIdentity::backend_roles`]; one match is enough.
    pub backend_roles: Vec<String>,
    /// Patterns for [`UserIdentity::backend_roles`] that all have to match.
    #[serde(default)]
    pub and_backend_roles: Vec<String>,
    /// Patterns for [`UserIdentity::username`].
    pub users: Vec<String>,
    /// Patterns for [`UserIdentity::host`].
    pub hosts: Vec<String>,
}

impl RoleMapping {
    /// Returns `true` if this mapping binds `user` to `self.role_name`.
    ///
    /// Empty mappings fail closed (`false`).
    #[must_use]
    pub fn matches_user(&self, user: &UserIdentity) -> bool {
        let has_role = |pattern: &String| {
            user.backend_roles
                .iter()
                .any(|role| security_pattern_match(pattern, role))
        };
        self.users
            .iter()
            .any(|pattern| security_pattern_match(pattern, &user.username))
            || self.backend_roles.iter().any(has_role)
            || (!self.and_backend_roles.is_empty() && self.and_backend_roles.iter().all(has_role))
            || user.host.as_deref().is_some_and(|host| {
                self.hosts
                    .iter()
                    .any(|pattern| security_pattern_match(pattern, host))
            })
    }
}

/// Fail-closed authorization error emitted by [`RbacEvaluator`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RbacError {
    /// User lacks permission for the requested cluster action.
    ClusterForbidden {
        /// Username of the denied caller.
        username: String,
        /// Requested cluster action.
        action: String,
        /// Human-readable reason.
        reason: String,
    },
    /// One or more requested indices are forbidden and `do_not_fail_on_forbidden == false`.
    IndexForbidden {
        /// Username of the denied caller.
        username: String,
        /// Requested index action.
        action: String,
        /// Requested indices that were not authorized.
        forbidden_indices: Vec<String>,
        /// Human-readable reason.
        reason: String,
    },
    /// Zero requested indices were authorized (including empty index requests).
    NoAuthorizedIndices {
        /// Username of the denied caller.
        username: String,
        /// Requested index action.
        action: String,
        /// Original requested indices.
        requested_indices: Vec<String>,
        /// Human-readable reason.
        reason: String,
    },
}

impl RbacError {
    /// Always maps RBAC denials to HTTP `403 Forbidden`.
    #[must_use]
    pub const fn status_code(&self) -> u16 {
        SECURITY_FORBIDDEN_STATUS
    }

    /// Always maps RBAC denials to `"security_exception"`.
    #[must_use]
    pub const fn error_type(&self) -> &'static str {
        SECURITY_EXCEPTION_TYPE
    }

    /// Converts this error into an OpenSearch-compatible HTTP `403 security_exception` envelope.
    #[must_use]
    pub fn to_error_envelope(&self) -> OpenSearchErrorEnvelope {
        OpenSearchErrorEnvelope {
            error: OpenSearchErrorBody::from_root_cause(
                RootCause::new(self.error_type(), self.to_string()),
                None,
            ),
            status: self.status_code(),
        }
    }
}

impl fmt::Display for RbacError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ClusterForbidden { reason, .. }
            | Self::IndexForbidden { reason, .. }
            | Self::NoAuthorizedIndices { reason, .. } => f.write_str(reason),
        }
    }
}

impl std::error::Error for RbacError {}

/// Matching index permission paired with the role name that granted it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatchedIndexPermission {
    /// Effective role name that supplied the matching permission.
    pub role_name: String,
    /// Matched permission block (carries DLS/FLS/masking metadata).
    pub permission: IndexPermission,
}

/// Authorized index scope returned by [`RbacEvaluator::authorize_indices`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorizedIndexScope {
    /// Authorized index name.
    pub index: String,
    /// All matching role permissions that granted the requested action on `index`.
    pub matching_permissions: Vec<MatchedIndexPermission>,
}

impl AuthorizedIndexScope {
    /// Returns references to the raw [`IndexPermission`] blocks for this authorized index.
    #[must_use]
    pub fn permissions(&self) -> Vec<IndexPermission> {
        self.matching_permissions
            .iter()
            .map(|entry| entry.permission.clone())
            .collect()
    }
}

/// Fail-closed RBAC evaluator resolving user roles, action groups, and index permissions.
#[derive(Debug, Clone)]
pub struct RbacEvaluator {
    action_groups: ActionGroupRegistry,
    roles: BTreeMap<String, RoleDefinition>,
    mappings: Vec<RoleMapping>,
}

impl Default for RbacEvaluator {
    fn default() -> Self {
        Self::new(ActionGroupRegistry::with_builtins())
    }
}

impl RbacEvaluator {
    /// Creates an empty evaluator backed by the supplied [`ActionGroupRegistry`].
    #[must_use]
    pub fn new(action_groups: ActionGroupRegistry) -> Self {
        Self {
            action_groups,
            roles: BTreeMap::new(),
            mappings: Vec::new(),
        }
    }

    /// Returns a reference to the underlying [`ActionGroupRegistry`].
    #[must_use]
    pub const fn action_groups(&self) -> &ActionGroupRegistry {
        &self.action_groups
    }

    /// Returns a mutable reference to the underlying [`ActionGroupRegistry`].
    pub const fn action_groups_mut(&mut self) -> &mut ActionGroupRegistry {
        &mut self.action_groups
    }

    /// Returns the role with this `name`.
    #[must_use]
    pub fn role(&self, name: &str) -> Option<&RoleDefinition> {
        self.roles.get(name)
    }

    /// Inserts or replaces a [`RoleDefinition`].
    pub fn add_role(&mut self, role: RoleDefinition) {
        self.roles.insert(role.name.clone(), role);
    }

    /// Appends a [`RoleMapping`].
    pub fn add_role_mapping(&mut self, mapping: RoleMapping) {
        self.mappings.push(mapping);
    }

    /// Resolves the unique effective roles for `user` in deterministic sorted order.
    ///
    /// Role mappings pointing to undefined role names are ignored (fail-closed).
    #[must_use]
    pub fn resolve_roles(&self, user: &UserIdentity) -> Vec<&RoleDefinition> {
        let mut names = BTreeSet::new();
        for mapping in &self.mappings {
            if mapping.matches_user(user) && self.roles.contains_key(&mapping.role_name) {
                names.insert(mapping.role_name.as_str());
            }
        }
        names
            .into_iter()
            .filter_map(|name| self.roles.get(name))
            .collect()
    }

    /// Authorizes a cluster-level `action` for `user`.
    ///
    /// Returns the sorted list of granting role names, or `403 security_exception` if no mapped
    /// role grants `action`.
    pub fn authorize_cluster(
        &self,
        user: &UserIdentity,
        action: &str,
    ) -> Result<Vec<String>, RbacError> {
        let effective_roles = self.resolve_roles(user);
        let granting: Vec<String> = effective_roles
            .into_iter()
            .filter(|role| {
                self.action_groups
                    .grants_action(&role.cluster_permissions, action)
            })
            .map(|role| role.name.clone())
            .collect();

        if granting.is_empty() {
            return Err(RbacError::ClusterForbidden {
                username: user.username.clone(),
                action: action.to_owned(),
                reason: format!(
                    "no permissions for [{action}] and User [name={}]",
                    user.username
                ),
            });
        }
        Ok(granting)
    }

    /// Authorizes an index-level `action` across one or more requested `indices`.
    ///
    /// - When `do_not_fail_on_forbidden == false`: fails closed with `403 security_exception` if
    ///   **any** requested index is forbidden.
    /// - When `do_not_fail_on_forbidden == true`: filters down to the authorized subset, failing
    ///   closed only if zero indices are authorized.
    pub fn authorize_indices(
        &self,
        user: &UserIdentity,
        indices: &[String],
        action: &str,
        do_not_fail_on_forbidden: bool,
    ) -> Result<Vec<AuthorizedIndexScope>, RbacError> {
        if indices.is_empty() {
            return Err(RbacError::NoAuthorizedIndices {
                username: user.username.clone(),
                action: action.to_owned(),
                requested_indices: Vec::new(),
                reason: format!(
                    "no indices authorized for [{action}] and User [name={}]",
                    user.username
                ),
            });
        }

        let effective_roles = self.resolve_roles(user);
        let mut authorized = Vec::new();
        let mut forbidden_indices = Vec::new();

        for index in indices {
            let mut matching_permissions = Vec::new();
            for role in &effective_roles {
                for perm in &role.index_permissions {
                    if perm.matches_index(index)
                        && self
                            .action_groups
                            .grants_action(&perm.allowed_actions, action)
                    {
                        matching_permissions.push(MatchedIndexPermission {
                            role_name: role.name.clone(),
                            permission: perm.clone(),
                        });
                    }
                }
            }

            if matching_permissions.is_empty() {
                forbidden_indices.push(index.clone());
            } else {
                authorized.push(AuthorizedIndexScope {
                    index: index.clone(),
                    matching_permissions,
                });
            }
        }

        if !forbidden_indices.is_empty() && !do_not_fail_on_forbidden {
            return Err(RbacError::IndexForbidden {
                username: user.username.clone(),
                action: action.to_owned(),
                reason: format!(
                    "no permissions for [{action}] and User [name={}] on indices [{}]",
                    user.username,
                    forbidden_indices.join(", ")
                ),
                forbidden_indices,
            });
        }

        if authorized.is_empty() {
            return Err(RbacError::NoAuthorizedIndices {
                username: user.username.clone(),
                action: action.to_owned(),
                requested_indices: indices.to_vec(),
                reason: format!(
                    "no permissions for [{action}] and User [name={}] on any requested index",
                    user.username
                ),
            });
        }

        Ok(authorized)
    }
}
