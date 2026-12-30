//! Type-level Fine-Grained Access Control (FGAC) context and audited internal privilege token.
//!
//! `SegmentReader` and downstream query,
//! vector, and aggregation accessors accept `&SecurityContext` so DLS/FLS/masking invariants are
//! enforced at the reader boundary without breaking refactors when full security evaluation lands.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::QuorixResult;

/// Matches a glob pattern where `*` matches zero or more bytes.
///
/// Because ASCII `*` (`0x2A`) never appears inside multi-byte UTF-8 sequences, byte-wise matching
/// is UTF-8 safe. Backtracking tracks only the most recent `*` for O(1) space and zero heap
/// allocations (immune to exponential ReDoS backtracking).
pub(crate) fn wildcard_match(pattern: &str, text: &str) -> bool {
    let pat = pattern.as_bytes();
    let txt = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_idx: Option<usize> = None;
    let mut match_idx = 0usize;

    while ti < txt.len() {
        if pi < pat.len() && pat[pi] == txt[ti] {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == b'*' {
            star_idx = Some(pi);
            match_idx = ti;
            pi += 1;
        } else if let Some(si) = star_idx {
            pi = si + 1;
            match_idx += 1;
            ti = match_idx;
        } else {
            return false;
        }
    }

    while pi < pat.len() && pat[pi] == b'*' {
        pi += 1;
    }

    pi == pat.len()
}

/// Fields of the engine that every user sees and that are never masked.
pub const METADATA_FIELDS: [&str; 10] = [
    "_doc_count",
    "_field_names",
    "_id",
    "_ignored",
    "_index",
    "_primary_term",
    "_routing",
    "_seq_no",
    "_source",
    "_version",
];

/// The regular expression in a pattern of the form `/.../`.
fn field_expression(pattern: &str) -> Option<&str> {
    pattern.strip_prefix('/')?.strip_suffix('/')
}

/// Whether a field pattern of a role can be read. An invalid regular expression matches nothing.
#[must_use]
pub fn is_valid_field_pattern(pattern: &str) -> bool {
    field_expression(pattern).is_none_or(|expression| whole_text_regex(expression).is_ok())
}

/// Whether a field pattern of a role can match more than one name.
#[must_use]
pub fn is_open_field_pattern(pattern: &str) -> bool {
    pattern.contains(['*', '?']) || field_expression(pattern).is_some()
}

fn whole_text_regex(expression: &str) -> Result<regex::Regex, regex::Error> {
    regex::Regex::new(&format!("^(?:{expression})$"))
}

/// Matches `/.../` patterns. The compiled expressions are kept, since every field of every
/// document is matched.
fn field_regex_match(expression: &str, field: &str) -> bool {
    const MAX_KEPT: usize = 256;
    thread_local! {
        static COMPILED: std::cell::RefCell<hashbrown::HashMap<String, Option<regex::Regex>>> =
            std::cell::RefCell::default();
    }
    COMPILED.with_borrow_mut(|compiled| {
        if !compiled.contains_key(expression) {
            if compiled.len() >= MAX_KEPT {
                compiled.clear();
            }
            compiled.insert(expression.to_owned(), whole_text_regex(expression).ok());
        }
        compiled
            .get(expression)
            .and_then(Option::as_ref)
            .is_some_and(|regex| regex.is_match(field))
    })
}

/// Matches a field pattern of a role: `*` stands for any text, `?` for one character and `/.../`
/// is a regular expression.
fn field_pattern_match(pattern: &str, field: &str) -> bool {
    if let Some(expression) = field_expression(pattern) {
        return field_regex_match(expression, field);
    }
    if !pattern.contains('?') {
        return wildcard_match(pattern, field);
    }
    let mut rest = pattern.chars();
    match rest.next() {
        None => field.is_empty(),
        Some('*') => {
            let rest = rest.as_str();
            field_pattern_match(rest, field)
                || field
                    .char_indices()
                    .any(|(at, c)| field_pattern_match(rest, &field[at + c.len_utf8()..]))
        }
        Some(expected) => {
            let mut chars = field.chars();
            chars
                .next()
                .is_some_and(|c| expected == '?' || expected == c)
                && field_pattern_match(rest.as_str(), chars.as_str())
        }
    }
}

/// Authenticated (or anonymous) principal attached to a [`SecurityContext`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Principal {
    /// Canonical username (empty for anonymous requests).
    pub username: String,
    /// Security plugin role names assigned to the principal.
    pub roles: Vec<String>,
    /// Backend/external identity provider role names.
    pub backend_roles: Vec<String>,
    /// Arbitrary key-value attributes used for `${attr.*}` DLS substitution.
    pub attributes: BTreeMap<String, String>,
}

impl Principal {
    /// Creates a [`Principal`] with the given username and empty roles/attributes.
    #[must_use]
    pub fn new(username: impl Into<String>) -> Self {
        Self {
            username: username.into(),
            roles: Vec::new(),
            backend_roles: Vec::new(),
            attributes: BTreeMap::new(),
        }
    }

    /// Creates an anonymous principal with zero heap allocations.
    #[must_use]
    pub fn anonymous() -> Self {
        Self::default()
    }

    /// Replaces the principal's security roles.
    #[must_use]
    pub fn with_roles(mut self, roles: Vec<String>) -> Self {
        self.roles = roles;
        self
    }

    /// Replaces the principal's backend roles.
    #[must_use]
    pub fn with_backend_roles(mut self, backend_roles: Vec<String>) -> Self {
        self.backend_roles = backend_roles;
        self
    }

    /// Inserts a single attribute key-value pair on the principal.
    #[must_use]
    pub fn with_attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes.insert(key.into(), value.into());
        self
    }
}

/// OpenSearch Dashboards multi-tenancy scope.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Tenant {
    /// Shared global tenant.
    #[default]
    Global,
    /// User-private isolated tenant.
    Private,
    /// Named custom tenant.
    Custom(String),
}

impl Tenant {
    /// Returns `true` if this tenant is [`Tenant::Global`].
    #[must_use]
    pub const fn is_global(&self) -> bool {
        matches!(self, Self::Global)
    }

    /// Returns `true` if this tenant is [`Tenant::Private`].
    #[must_use]
    pub const fn is_private(&self) -> bool {
        matches!(self, Self::Private)
    }
}

/// Document-Level Security (DLS) predicate descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DlsFilter {
    /// No DLS restriction applies.
    #[default]
    Unrestricted,
    /// Active DLS filter serialized as a Query DSL JSON string.
    Predicate {
        /// Hash of the post-substitution union DLS expression for bitset caching.
        expr_hash: u64,
        /// Raw Query DSL JSON representing the effective DLS predicate.
        raw_query_json: String,
        /// Whether the predicate contains high-cardinality `${user.*}` substitution (bypasses cache).
        has_user_substitution: bool,
    },
}

impl DlsFilter {
    /// Returns `true` when no DLS restriction is active.
    #[must_use]
    pub const fn is_unrestricted(&self) -> bool {
        matches!(self, Self::Unrestricted)
    }

    /// Filter that hides every document.
    #[must_use]
    pub fn deny_all() -> Self {
        Self::Predicate {
            expr_hash: 0,
            raw_query_json: r#"{"match_none":{}}"#.to_owned(),
            has_user_substitution: false,
        }
    }

    /// Returns `true` when a DLS predicate is active.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        !self.is_unrestricted()
    }

    /// Returns `true` only when a DLS predicate is active and eligible for bitset caching.
    ///
    /// Predicates containing `${user.*}` substitution bypass the shared DLS
    /// bitset cache to prevent high-cardinality thrashing.
    #[must_use]
    pub const fn allows_bitset_cache(&self) -> bool {
        matches!(
            self,
            Self::Predicate {
                has_user_substitution: false,
                ..
            }
        )
    }

    /// Returns the expression hash when a DLS predicate is active.
    #[must_use]
    pub const fn expr_hash(&self) -> Option<u64> {
        match self {
            Self::Unrestricted => None,
            Self::Predicate { expr_hash, .. } => Some(*expr_hash),
        }
    }
}

/// Field-Level Security (FLS) allow/deny policy with wildcard (`*`) matching.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum FlsPolicy {
    /// All fields are accessible.
    #[default]
    Unrestricted,
    /// Fail-closed allowlist: only fields matching at least one pattern are permitted.
    Include(Vec<String>),
    /// Denylist: fields matching any pattern are denied.
    Exclude(Vec<String>),
    /// Fields that every one of the policies permits. Used when one operation covers indices with
    /// different rules.
    AllOf(Vec<FlsPolicy>),
}

impl FlsPolicy {
    /// Returns `true` when no FLS rule is active.
    #[must_use]
    pub const fn is_unrestricted(&self) -> bool {
        matches!(self, Self::Unrestricted)
    }

    /// Returns `true` when an FLS allowlist or denylist is active.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        !self.is_unrestricted()
    }

    /// Returns `true` if `field` is permitted under this FLS policy.
    ///
    /// A pattern that matches an object covers everything below it, multi-fields included.
    /// An empty [`FlsPolicy::Include`] list fails closed and returns `false` for all fields.
    #[must_use]
    pub fn is_field_allowed(&self, field: &str) -> bool {
        // Hidden bookkeeping fields (routing, nested paths) are no data of the user.
        if field.starts_with("_quorix_") {
            return true;
        }
        let covered = |patterns: &[String]| {
            path_and_parents(field)
                .any(|path| patterns.iter().any(|p| field_pattern_match(p, path)))
        };
        match self {
            Self::Unrestricted => true,
            Self::Include(patterns) => covered(patterns),
            Self::Exclude(patterns) => !covered(patterns),
            Self::AllOf(policies) => policies.iter().all(|p| p.is_field_allowed(field)),
        }
    }

    /// The policy that permits what both `self` and `other` permit.
    #[must_use]
    pub fn and(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Unrestricted, policy) | (policy, Self::Unrestricted) => policy.clone(),
            (a, b) if a == b => a.clone(),
            (a, b) => Self::AllOf(vec![a.clone(), b.clone()]),
        }
    }
}

/// `field` followed by the objects that contain it: `a.b.c`, `a.b`, `a`.
fn path_and_parents(field: &str) -> impl Iterator<Item = &str> {
    std::iter::successors(Some(field), |path| path.rfind('.').map(|dot| &path[..dot]))
}

/// Supported field masking transformations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MaskingAlgorithm {
    /// Deterministic BLAKE2b hash masking.
    Blake2bHash,
    /// Deterministic SHA-256 hash masking.
    Sha256Hash,
    /// Regular-expression search and replace masking.
    RegexReplace {
        /// Pattern matched against the field value.
        pattern: String,
        /// Replacement text substituted for matches.
        replacement: String,
    },
    /// Full redaction of the field value.
    Redact,
}

impl MaskingAlgorithm {
    /// Returns a canonical, collision-free cache key identifying this masking rule.
    #[must_use]
    pub fn cache_key(&self) -> String {
        match self {
            Self::Blake2bHash => "blake2b".to_owned(),
            Self::Sha256Hash => "sha256".to_owned(),
            Self::Redact => "redact".to_owned(),
            Self::RegexReplace {
                pattern,
                replacement,
            } => format!("regex:{}:{pattern}:{replacement}", pattern.len()),
        }
    }
}

/// Field masking rule binding a wildcard field pattern to a [`MaskingAlgorithm`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldMaskingRule {
    /// Field name or glob pattern supporting `*`.
    pub field_pattern: String,
    /// Transformation applied to matching field values.
    pub algorithm: MaskingAlgorithm,
}

impl FieldMaskingRule {
    /// Creates a new [`FieldMaskingRule`].
    #[must_use]
    pub fn new(field_pattern: impl Into<String>, algorithm: MaskingAlgorithm) -> Self {
        Self {
            field_pattern: field_pattern.into(),
            algorithm,
        }
    }

    /// Returns `true` if this rule's pattern matches `field` or an object or field it belongs to.
    #[must_use]
    pub fn matches_field(&self, field: &str) -> bool {
        path_and_parents(field).any(|path| field_pattern_match(&self.field_pattern, path))
    }
}

/// Document, field and masking rules of one user on one index.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IndexRules {
    /// Documents the user may see.
    pub dls: DlsFilter,
    /// Fields the user may see.
    pub fls: FlsPolicy,
    /// Fields the user sees masked.
    pub masking: Vec<FieldMaskingRule>,
}

impl IndexRules {
    /// Rules that hide every document and every field.
    #[must_use]
    pub fn deny_all() -> Self {
        Self {
            dls: DlsFilter::deny_all(),
            fls: FlsPolicy::Include(Vec::new()),
            masking: Vec::new(),
        }
    }

    /// Returns `true` when the rules hide nothing.
    #[must_use]
    pub fn is_unrestricted(&self) -> bool {
        self.dls.is_unrestricted() && self.fls.is_unrestricted() && self.masking.is_empty()
    }
}

/// Permissions of one authenticated user.
///
/// An index is described by all of its names: its own name first, then its aliases and the data
/// stream it belongs to. A role that names an alias covers the indices behind it.
pub trait AccessPolicy: fmt::Debug + Send + Sync {
    /// Returns `true` when a role grants the cluster-level `action`.
    fn allows_cluster(&self, action: &str) -> bool;

    /// Returns `true` when a role grants `action` on the index with these `names`.
    fn allows_index(&self, action: &str, names: &[&str]) -> bool;

    /// Document, field and masking rules for the index with these `names`.
    fn index_rules(&self, names: &[&str]) -> IndexRules;

    /// Returns `true` when any role of the user carries document, field or masking rules.
    fn has_rules(&self) -> bool;

    /// Returns `true` when any document, field or masking rule can match an index covered by
    /// `pattern`.
    fn has_rules_overlapping(&self, pattern: &str) -> bool {
        self.has_rules() && !self.index_rules(&[pattern]).is_unrestricted()
    }
}

/// Shared [`AccessPolicy`] of a request. Two handles are equal when they are the same policy.
#[derive(Debug, Clone)]
pub struct AccessHandle(Arc<dyn AccessPolicy>);

impl PartialEq for AccessHandle {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for AccessHandle {}

/// Request-scoped security context passed to segment readers and execution operators.
///
/// Intentionally does **not** implement [`Default`] so call sites must explicitly opt into
/// [`SecurityContext::unrestricted()`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecurityContext {
    /// Principal executing the request.
    pub principal: Principal,
    /// Active multi-tenancy scope.
    pub tenant: Tenant,
    /// Cluster-wide monotonically increasing security configuration epoch.
    pub security_epoch: u64,
    /// Effective Document-Level Security predicate.
    pub dls: DlsFilter,
    /// Effective Field-Level Security rule set.
    pub fls: FlsPolicy,
    /// Ordered field masking rules (first match wins).
    pub masking: Vec<FieldMaskingRule>,
    /// Optional strict-DLS BM25 IDF mode (`false` = OpenSearch-compatible default).
    pub strict_dls_idf: bool,
    /// When `enforced_by_segments()` marks DLS as enforced by segment readers even though no
    /// concrete index had a DLS rule, allows `min_doc_count: 0` dictionary buckets on unmasked
    /// columns while filter caches are not used.
    #[serde(default)]
    pub allow_min_doc_count_zero_when_enforced: bool,
    /// Permissions of the user; `None` when security is disabled or the work is internal.
    #[serde(skip)]
    pub access: Option<AccessHandle>,
}

impl SecurityContext {
    /// Returns the permissive unrestricted context with zero heap allocations.
    #[must_use]
    pub fn unrestricted() -> Self {
        Self {
            principal: Principal::anonymous(),
            tenant: Tenant::Global,
            security_epoch: 0,
            dls: DlsFilter::Unrestricted,
            fls: FlsPolicy::Unrestricted,
            masking: Vec::new(),
            strict_dls_idf: false,
            allow_min_doc_count_zero_when_enforced: false,
            access: None,
        }
    }

    /// Creates a new [`SecurityContext`] with unrestricted DLS/FLS/masking for the given identity.
    #[must_use]
    pub fn new(principal: Principal, tenant: Tenant, security_epoch: u64) -> Self {
        Self {
            principal,
            tenant,
            security_epoch,
            dls: DlsFilter::Unrestricted,
            fls: FlsPolicy::Unrestricted,
            masking: Vec::new(),
            strict_dls_idf: false,
            allow_min_doc_count_zero_when_enforced: false,
            access: None,
        }
    }

    /// Attaches the permissions of the user.
    ///
    /// When a role of the user carries document, field or masking rules, the context hides
    /// everything until [`Self::for_index`] narrows it to one index. Code that forgets to do so
    /// returns nothing instead of too much.
    #[must_use]
    pub fn with_access(mut self, policy: Arc<dyn AccessPolicy>) -> Self {
        if policy.has_rules() {
            let rules = IndexRules::deny_all();
            self.dls = rules.dls;
            self.fls = rules.fls;
            self.masking = rules.masking;
        }
        self.access = Some(AccessHandle(policy));
        self
    }

    /// The context for work on the index with these `names` (see [`AccessPolicy`]).
    #[must_use]
    pub fn for_index(&self, names: &[&str]) -> Cow<'_, Self> {
        match &self.access {
            Some(access) if access.0.has_rules() => {
                let rules = access.0.index_rules(names);
                let mut scoped = self.clone();
                scoped.dls = rules.dls;
                scoped.fls = rules.fls;
                scoped.masking = rules.masking;
                Cow::Owned(scoped)
            }
            _ => Cow::Borrowed(self),
        }
    }

    /// Returns `true` when any document, field or masking rules can match an index covered by
    /// `pattern`.
    #[must_use]
    pub fn has_rules_overlapping(&self, pattern: &str) -> bool {
        self.access
            .as_ref()
            .is_some_and(|access| access.0.has_rules_overlapping(pattern))
    }

    /// Returns `true` when neither document, field nor masking rules are active.
    #[must_use]
    pub fn hides_nothing(&self) -> bool {
        self.dls.is_unrestricted() && self.fls.is_unrestricted() && self.masking.is_empty()
    }

    /// This context without document, field and masking rules.
    #[must_use]
    pub fn without_rules(&self) -> Self {
        Self {
            dls: DlsFilter::Unrestricted,
            fls: FlsPolicy::Unrestricted,
            masking: Vec::new(),
            allow_min_doc_count_zero_when_enforced: false,
            ..self.clone()
        }
    }

    /// The context for readers of segments that apply the rules of their index themselves.
    ///
    /// It only says that documents are restricted, which keeps the readers away from shared caches
    /// and from statistics over hidden documents. Segments without rules of their own show nothing
    /// for it.
    #[must_use]
    pub fn enforced_by_segments(&self) -> Self {
        self.enforced_by_segments_with_dls(true)
    }

    /// Like [`Self::enforced_by_segments`], preserving `min_doc_count: 0` on unmasked columns when
    /// no target index carries a DLS rule.
    #[must_use]
    pub fn enforced_by_segments_with_dls(&self, any_dls: bool) -> Self {
        Self {
            dls: DlsFilter::deny_all(),
            allow_min_doc_count_zero_when_enforced: !any_dls,
            ..self.without_rules()
        }
    }

    /// Returns `true` when the user may run the cluster-level `action`.
    #[must_use]
    pub fn allows_cluster(&self, action: &str) -> bool {
        self.access
            .as_ref()
            .is_none_or(|access| access.0.allows_cluster(action))
    }

    /// Returns `true` when the user may run `action` on the index with these `names`.
    #[must_use]
    pub fn allows_index(&self, action: &str, names: &[&str]) -> bool {
        self.access
            .as_ref()
            .is_none_or(|access| access.0.allows_index(action, names))
    }

    /// Fails with `403` unless the user may run the cluster-level `action`.
    pub fn check_cluster(&self, action: &str) -> QuorixResult<()> {
        if self.allows_cluster(action) {
            Ok(())
        } else {
            Err(self.missing_permission(action))
        }
    }

    /// Fails with `403` unless the user may run `action` on the index with these `names`.
    pub fn check_index(&self, action: &str, names: &[&str]) -> QuorixResult<()> {
        if self.allows_index(action, names) {
            Ok(())
        } else {
            Err(self.missing_permission(action))
        }
    }

    /// The error for a user without `action`.
    #[must_use]
    pub fn missing_permission(&self, action: &str) -> crate::QuorixError {
        let list = |items: &[String]| items.join(", ");
        crate::QuorixError::Forbidden {
            reason: format!(
                "no permissions for [{action}] and User [name={}, backend_roles=[{}], requestedTenant=null]",
                self.principal.username,
                list(&self.principal.backend_roles)
            ),
        }
    }

    /// Replaces the [`Principal`].
    #[must_use]
    pub fn with_principal(mut self, principal: Principal) -> Self {
        self.principal = principal;
        self
    }

    /// Replaces the [`Tenant`].
    #[must_use]
    pub fn with_tenant(mut self, tenant: Tenant) -> Self {
        self.tenant = tenant;
        self
    }

    /// Sets the `security_epoch`.
    #[must_use]
    pub fn with_epoch(mut self, security_epoch: u64) -> Self {
        self.security_epoch = security_epoch;
        self
    }

    /// Sets the [`DlsFilter`].
    #[must_use]
    pub fn with_dls(mut self, dls: DlsFilter) -> Self {
        self.dls = dls;
        self
    }

    /// Sets the [`FlsPolicy`].
    #[must_use]
    pub fn with_fls(mut self, fls: FlsPolicy) -> Self {
        self.fls = fls;
        self
    }

    /// Replaces all field masking rules.
    #[must_use]
    pub fn with_masking(mut self, masking: Vec<FieldMaskingRule>) -> Self {
        self.masking = masking;
        self
    }

    /// Appends a single [`FieldMaskingRule`].
    #[must_use]
    pub fn with_masking_rule(mut self, rule: FieldMaskingRule) -> Self {
        self.masking.push(rule);
        self
    }

    /// Configures strict-DLS BM25 IDF calculation.
    #[must_use]
    pub fn with_strict_dls_idf(mut self, strict_dls_idf: bool) -> Self {
        self.strict_dls_idf = strict_dls_idf;
        self
    }

    /// Returns `true` when no DLS, FLS, or field masking restrictions are active.
    #[must_use]
    pub fn is_unrestricted(&self) -> bool {
        !self.has_dls() && !self.has_fls() && !self.has_masking()
    }

    /// Returns `true` when a DLS predicate is active.
    #[must_use]
    pub const fn has_dls(&self) -> bool {
        self.dls.is_active()
    }

    /// Returns `true` when an FLS include or exclude rule is active.
    #[must_use]
    pub const fn has_fls(&self) -> bool {
        self.fls.is_active()
    }

    /// Returns `true` when one or more field masking rules are configured.
    #[must_use]
    pub const fn has_masking(&self) -> bool {
        !self.masking.is_empty()
    }

    /// Returns `true` when `star_tree` pre-aggregations are safe to use globally.
    ///
    /// Active DLS, FLS, or field masking forces fallback
    /// to standard segment scanning unless verified per-field via
    /// [`Self::can_use_star_tree_for_fields`].
    #[must_use]
    pub fn can_use_star_tree(&self) -> bool {
        !self.has_dls() && !self.has_fls() && !self.has_masking()
    }

    /// Returns `true` when `star_tree` pre-aggregations are safe for the specific queried fields.
    #[must_use]
    pub fn can_use_star_tree_for_fields<'a>(
        &self,
        fields: impl IntoIterator<Item = &'a str>,
    ) -> bool {
        !self.has_dls()
            && fields
                .into_iter()
                .all(|f| self.can_access_field_unmasked(f))
    }

    /// Returns `true` when segment-header `doc_count` shortcuts do not leak restricted docs.
    #[must_use]
    pub const fn can_use_doc_count_shortcut(&self) -> bool {
        !self.has_dls()
    }

    /// Returns `true` when `terms(min_doc_count: 0)` dictionary scans do not leak restricted terms.
    #[must_use]
    pub const fn can_use_min_doc_count_zero(&self) -> bool {
        !self.has_dls() || self.allow_min_doc_count_zero_when_enforced
    }

    /// Returns `true` when `dfs_query_then_fetch` global statistics do not leak restricted docs.
    #[must_use]
    pub const fn can_use_dfs_query_then_fetch(&self) -> bool {
        !self.has_dls()
    }

    /// Returns `true` when BKD min/max summary shortcuts do not leak restricted docs.
    #[must_use]
    pub const fn can_use_bkd_minmax_shortcut(&self) -> bool {
        !self.has_dls()
    }

    /// Returns `true` when DataFusion metadata pushdown does not leak restricted docs.
    #[must_use]
    pub const fn can_use_metadata_pushdown(&self) -> bool {
        !self.has_dls()
    }

    /// Returns `true` if `field` is allowed by the active [`FlsPolicy`].
    #[must_use]
    pub fn is_field_allowed(&self, field: &str) -> bool {
        self.fls.is_field_allowed(field)
    }

    /// Returns the first [`FieldMaskingRule`] matching `field`, if any.
    #[must_use]
    pub fn masking_rule_for(&self, field: &str) -> Option<&FieldMaskingRule> {
        self.masking.iter().find(|rule| rule.matches_field(field))
    }

    /// Returns `true` if `field` is allowed by FLS and has no matching masking rule.
    #[must_use]
    pub fn can_access_field_unmasked(&self, field: &str) -> bool {
        self.is_field_allowed(field) && self.masking_rule_for(field).is_none()
    }

    /// Returns `true` when FLS could exclude a descendant field below `path`.
    #[must_use]
    pub fn fls_may_hide_descendant(&self, path: &str) -> bool {
        fn check(policy: &FlsPolicy, path: &str) -> bool {
            match policy {
                FlsPolicy::Unrestricted | FlsPolicy::Include(_) => false,
                FlsPolicy::Exclude(pats) => {
                    pats.iter().any(|p| pattern_may_match_descendant(p, path))
                }
                FlsPolicy::AllOf(policies) => policies.iter().any(|p| check(p, path)),
            }
        }
        check(&self.fls, path)
    }

    /// Returns `true` when a masking rule could match a descendant field below `path`.
    #[must_use]
    pub fn may_mask_descendant(&self, path: &str) -> bool {
        self.masking
            .iter()
            .any(|r| pattern_may_match_descendant(&r.field_pattern, path))
    }
}

/// Returns `true` when `pattern` can match some field name strictly under `"{path}."`.
fn pattern_may_match_descendant(pattern: &str, path: &str) -> bool {
    let prefix = format!("{path}.");
    if field_expression(pattern).is_some() {
        // Any regex rule may match any descendant below `path`.
        return true;
    }
    let mut pat = pattern.chars();
    let mut target = prefix.chars();
    loop {
        match (pat.next(), target.next()) {
            (Some('*'), _) => return true,
            (Some('?'), Some(_)) => {}
            (Some(pc), Some(tc)) if pc == tc => {}
            (Some(_), Some(_)) => return false,
            (Some(_), None) => return true,
            (None, _) => return false,
        }
    }
}

/// Zero-sized capability token required by privileged internal segment APIs such as
/// `SegmentReader::doc_count_internal`.
///
/// This type cannot be constructed directly via struct literals, [`Default`], `Clone`, or `Copy`;
/// callers must invoke [`InternalSystemPrivilege::acquire_audited_internal`] with a non-empty
/// audit reason so every bypass of DLS side-channel guards is explicit and greppable.
///
/// ```
/// use quorix_common::InternalSystemPrivilege;
///
/// let token = InternalSystemPrivilege::acquire_audited_internal("segment_merge_scheduler");
/// assert_eq!(core::mem::size_of_val(&token), 0);
/// ```
///
/// Direct struct literal construction with the private field is rejected:
///
/// ```compile_fail
/// use quorix_common::InternalSystemPrivilege;
///
/// let _token = InternalSystemPrivilege { _private: () };
/// ```
///
/// Empty struct literal construction is rejected:
///
/// ```compile_fail
/// use quorix_common::InternalSystemPrivilege;
///
/// let _token = InternalSystemPrivilege {};
/// ```
///
/// `Default` construction is intentionally not implemented:
///
/// ```compile_fail
/// use quorix_common::InternalSystemPrivilege;
///
/// let _token = InternalSystemPrivilege::default();
/// ```
#[derive(Debug)]
pub struct InternalSystemPrivilege {
    _private: (),
}

impl InternalSystemPrivilege {
    /// Acquires an audited [`InternalSystemPrivilege`] token for internal subsystem operations.
    ///
    /// Panics in debug builds if `audit_reason` is empty or whitespace-only.
    #[must_use]
    pub fn acquire_audited_internal(audit_reason: &'static str) -> Self {
        debug_assert!(
            !audit_reason.trim().is_empty(),
            "InternalSystemPrivilege::acquire_audited_internal requires a non-empty audit_reason"
        );
        let _ = audit_reason;
        Self { _private: () }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unrestricted_context_defaults_and_guards() {
        let ctx = SecurityContext::unrestricted();
        assert_eq!(ctx.principal, Principal::anonymous());
        assert!(ctx.tenant.is_global());
        assert!(!ctx.tenant.is_private());
        assert_eq!(ctx.security_epoch, 0);
        assert!(ctx.dls.is_unrestricted());
        assert_eq!(ctx.dls.expr_hash(), None);
        assert!(!ctx.dls.allows_bitset_cache());
        assert!(ctx.fls.is_unrestricted());
        assert!(ctx.masking.is_empty());
        assert!(!ctx.strict_dls_idf);

        assert!(ctx.is_unrestricted());
        assert!(!ctx.has_dls());
        assert!(!ctx.has_fls());
        assert!(!ctx.has_masking());
        assert!(ctx.can_use_star_tree());
        assert!(ctx.can_use_star_tree_for_fields(["@timestamp", "status"]));
        assert!(ctx.can_use_doc_count_shortcut());
        assert!(ctx.can_use_min_doc_count_zero());
        assert!(ctx.can_use_dfs_query_then_fetch());
        assert!(ctx.can_use_bkd_minmax_shortcut());
        assert!(ctx.can_use_metadata_pushdown());
        assert!(ctx.is_field_allowed("anything"));
        assert!(ctx.can_access_field_unmasked("anything"));
        assert!(ctx.masking_rule_for("anything").is_none());
    }

    #[test]
    fn dls_disables_all_side_channel_shortcuts_and_checks_cacheability() {
        let cacheable = DlsFilter::Predicate {
            expr_hash: 0xDEAD_BEEF,
            raw_query_json: r#"{"term":{"org":"acme"}}"#.to_owned(),
            has_user_substitution: false,
        };
        assert!(cacheable.is_active());
        assert!(cacheable.allows_bitset_cache());
        assert_eq!(cacheable.expr_hash(), Some(0xDEAD_BEEF));

        let per_user = DlsFilter::Predicate {
            expr_hash: 42,
            raw_query_json: r#"{"term":{"owner":"${user.name}"}}"#.to_owned(),
            has_user_substitution: true,
        };
        assert!(per_user.is_active());
        assert!(!per_user.allows_bitset_cache());

        let ctx = SecurityContext::new(
            Principal::new("alice")
                .with_roles(vec!["reader".to_owned()])
                .with_backend_roles(vec!["eng".to_owned()])
                .with_attribute("dept", "search"),
            Tenant::Custom("analytics".to_owned()),
            7,
        )
        .with_epoch(9)
        .with_dls(cacheable)
        .with_strict_dls_idf(true);

        assert_eq!(ctx.security_epoch, 9);
        assert!(ctx.strict_dls_idf);
        assert!(!ctx.is_unrestricted());
        assert!(ctx.has_dls());
        assert!(!ctx.has_fls());
        assert!(!ctx.has_masking());
        assert!(!ctx.can_use_star_tree());
        assert!(!ctx.can_use_star_tree_for_fields(["status"]));
        assert!(!ctx.can_use_doc_count_shortcut());
        assert!(!ctx.can_use_min_doc_count_zero());
        assert!(!ctx.can_use_dfs_query_then_fetch());
        assert!(!ctx.can_use_bkd_minmax_shortcut());
        assert!(!ctx.can_use_metadata_pushdown());
        assert!(ctx.is_field_allowed("status"));
    }

    #[test]
    fn fls_include_exclude_and_wildcard_matching() {
        let empty_include = FlsPolicy::Include(Vec::new());
        assert!(empty_include.is_active());
        assert!(!empty_include.is_field_allowed("id"));
        assert!(!empty_include.is_field_allowed(""));
        // The hidden fields of the engine stay readable so that nested and join queries work.
        assert!(empty_include.is_field_allowed("_quorix_nested_path"));
        assert!(!empty_include.is_field_allowed("quorix"));

        let include = FlsPolicy::Include(vec![
            "public.*".to_owned(),
            "user_*_name".to_owned(),
            "exact".to_owned(),
            "kök.*".to_owned(),
        ]);
        assert!(include.is_field_allowed("public.title"));
        assert!(include.is_field_allowed("public."));
        assert!(include.is_field_allowed("user_first_name"));
        assert!(include.is_field_allowed("user__name"));
        assert!(include.is_field_allowed("exact"));
        assert!(include.is_field_allowed("kök.değer"));
        assert!(!include.is_field_allowed("secret.ssn"));
        assert!(!include.is_field_allowed("exact2"));
        assert!(!include.is_field_allowed("user_first_names"));

        let exclude = FlsPolicy::Exclude(vec!["secret.*".to_owned(), "*password*".to_owned()]);
        assert!(exclude.is_field_allowed("public.title"));
        assert!(!exclude.is_field_allowed("secret.key"));
        assert!(!exclude.is_field_allowed("user_password_hash"));
        assert!(!exclude.is_field_allowed("password"));

        let ctx = SecurityContext::unrestricted().with_fls(include);
        assert!(ctx.has_fls());
        assert!(!ctx.is_unrestricted());
        assert!(!ctx.can_use_star_tree());
        assert!(ctx.can_use_star_tree_for_fields(["public.title", "exact"]));
        assert!(!ctx.can_use_star_tree_for_fields(["public.title", "secret.ssn"]));
        assert!(ctx.can_use_doc_count_shortcut());
    }

    #[test]
    fn wildcard_match_handles_adversarial_and_utf8_cases() {
        assert!(wildcard_match("", ""));
        assert!(wildcard_match("*", ""));
        assert!(wildcard_match("***", "abc"));
        assert!(!wildcard_match("", "a"));
        assert!(wildcard_match("a*b*c", "abbc"));
        assert!(wildcard_match("a*b*c", "axxbxxc"));
        assert!(!wildcard_match("a*b*c", "axxbxxd"));
        assert!(wildcard_match("şifre*ı", "şifre_alanı"));
        assert!(!wildcard_match("şifre*ı", "şifre_alan"));

        let adversarial_pat = "*a*a*a*a*a*a*a*a*b";
        let adversarial_txt = "a".repeat(256);
        assert!(!wildcard_match(adversarial_pat, &adversarial_txt));
    }

    #[test]
    fn masking_rules_precedence_and_star_tree_guards() {
        let rules = vec![
            FieldMaskingRule::new("pii.email", MaskingAlgorithm::Sha256Hash),
            FieldMaskingRule::new("pii.*", MaskingAlgorithm::Blake2bHash),
            FieldMaskingRule::new(
                "card.*",
                MaskingAlgorithm::RegexReplace {
                    pattern: r"\d(?=\d{4})".to_owned(),
                    replacement: "*".to_owned(),
                },
            ),
            FieldMaskingRule::new("secret.*", MaskingAlgorithm::Redact),
        ];

        let ctx = SecurityContext::unrestricted()
            .with_masking(rules)
            .with_masking_rule(FieldMaskingRule::new("token", MaskingAlgorithm::Redact));

        assert!(ctx.has_masking());
        assert!(!ctx.is_unrestricted());
        assert!(!ctx.can_use_star_tree());
        assert!(ctx.can_use_star_tree_for_fields(["status", "latency_ms"]));
        assert!(!ctx.can_use_star_tree_for_fields(["status", "pii.email"]));
        assert!(ctx.can_use_doc_count_shortcut());

        assert_eq!(
            ctx.masking_rule_for("pii.email").map(|r| &r.algorithm),
            Some(&MaskingAlgorithm::Sha256Hash)
        );
        assert_eq!(
            ctx.masking_rule_for("pii.phone").map(|r| &r.algorithm),
            Some(&MaskingAlgorithm::Blake2bHash)
        );
        assert!(matches!(
            ctx.masking_rule_for("card.number").map(|r| &r.algorithm),
            Some(MaskingAlgorithm::RegexReplace { .. })
        ));
        assert_eq!(
            ctx.masking_rule_for("secret.api_key").map(|r| &r.algorithm),
            Some(&MaskingAlgorithm::Redact)
        );
        assert_eq!(
            ctx.masking_rule_for("token").map(|r| &r.algorithm),
            Some(&MaskingAlgorithm::Redact)
        );
        assert!(ctx.can_access_field_unmasked("status"));
        assert!(!ctx.can_access_field_unmasked("pii.email"));
    }

    #[test]
    fn security_context_serde_round_trip() {
        let ctx = SecurityContext::new(
            Principal::new("bob")
                .with_roles(vec!["analyst".to_owned()])
                .with_backend_roles(vec!["ldap:ops".to_owned()])
                .with_attribute("region", "eu-central-1"),
            Tenant::Private,
            42,
        )
        .with_dls(DlsFilter::Predicate {
            expr_hash: 999,
            raw_query_json: r#"{"term":{"region":"eu-central-1"}}"#.to_owned(),
            has_user_substitution: false,
        })
        .with_fls(FlsPolicy::Exclude(vec!["internal.*".to_owned()]))
        .with_masking_rule(FieldMaskingRule::new(
            "ip",
            MaskingAlgorithm::RegexReplace {
                pattern: r"\.\d+$".to_owned(),
                replacement: ".0".to_owned(),
            },
        ))
        .with_strict_dls_idf(true);

        let json = serde_json::to_string(&ctx).expect("serialize SecurityContext");
        let decoded: SecurityContext =
            serde_json::from_str(&json).expect("deserialize SecurityContext");
        assert_eq!(decoded, ctx);
    }

    #[test]
    fn internal_system_privilege_is_zst_and_requires_audit_reason() {
        assert_eq!(std::mem::size_of::<InternalSystemPrivilege>(), 0);
        let token = InternalSystemPrivilege::acquire_audited_internal("unit_test_bypass_check");
        assert_eq!(std::mem::size_of_val(&token), 0);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "non-empty audit_reason")]
    fn internal_system_privilege_rejects_empty_reason_in_debug() {
        let _ = InternalSystemPrivilege::acquire_audited_internal("");
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "non-empty audit_reason")]
    fn internal_system_privilege_rejects_whitespace_reason_in_debug() {
        let _ = InternalSystemPrivilege::acquire_audited_internal("   ");
    }

    #[test]
    fn field_patterns_can_be_regular_expressions() {
        let fls = FlsPolicy::Include(vec!["/name_.*/".to_owned(), "title".to_owned()]);
        assert!(fls.is_field_allowed("name_first"));
        assert!(fls.is_field_allowed("title"));
        assert!(!fls.is_field_allowed("my_name_first"));
        assert!(!is_valid_field_pattern("/(/"));
        assert!(is_valid_field_pattern("a*"));
    }

    #[test]
    fn a_masking_rule_covers_multi_fields_and_members() {
        let rule = FieldMaskingRule::new("address", MaskingAlgorithm::Redact);
        assert!(rule.matches_field("address"));
        assert!(rule.matches_field("address.city"));
        assert!(rule.matches_field("address.city.raw"));
        assert!(!rule.matches_field("addresses"));
    }
}
