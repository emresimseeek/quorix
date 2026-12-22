//! rustls mTLS, isolated auth pool, RBAC, and fail-closed SecurityContext FGAC.

#![deny(unsafe_code)]

pub mod audit;
pub mod auth_cache;
pub mod auth_domains;
pub mod auth_pool;
pub mod config_store;
pub mod dls;
pub mod dls_cache;
pub mod fgac;
pub mod freshness;
pub mod metadata_isolation;
pub mod multitenancy;
pub mod on_behalf_of;
pub mod password;
pub mod policy;
pub mod rate_limit;
pub mod rbac;
pub mod source_projector;
mod static_config;
pub mod tls;

pub use audit::{
    ADMIN_MUTATION_RESOURCE_KINDS, AUDIT_FAIL_CLOSED_STATUS, AUDIT_SECURITY_EXCEPTION_TYPE,
    AuditCategory, AuditError, AuditLogOutcome, AuditLogger, AuditLoggerConfig,
    AuditOverflowPolicy, AuditRecord, AuditSink, AuditSinkKind, AuditStats,
    DEFAULT_AUDIT_BLOCK_TIMEOUT_MS, DEFAULT_AUDIT_QUEUE_CAPACITY, ExternalBulkSender,
    ExternalOpenSearchAuditSink, FileAuditSink, InternalIndexAuditSink, InternalIndexWriter,
    WebhookAuditSink, WebhookSender,
};
pub use auth_cache::{
    AuthStats, AuthenticatedUser, BasicAuthenticator, CachedAuthEntry,
    DEFAULT_AUTH_CACHE_MAX_ENTRIES, DEFAULT_AUTH_CACHE_TTL_MS, HmacAuthCache, HmacAuthCacheConfig,
    UserRecord, UserStore,
};
pub use auth_domains::{
    ApiKeyAuthenticator, ApiKeyRecord, ApiKeyScope, AuthBackendKind, AuthDomainAuthenticator,
    AuthDomainChain, AuthDomainConfig, AuthDomainError, AuthOutcome, AuthRequestContext,
    ClientCertAuthenticator, DEFAULT_AUTH_CLOCK_SKEW_SECS, DEFAULT_SAML_MAX_REPLAY_IDS,
    DEFAULT_SIGV4_MAX_CLOCK_SKEW_SECS, HttpAuthenticatorKind, InMemoryLdapDirectory,
    InMemorySecretProvider, JwkKey, JwkKeyMaterial, JwksCache, JwtAlgorithm, JwtConfig,
    JwtOidcAuthenticator, LdapAuthenticator, LdapBindCredentials, LdapConfig, LdapDirectoryClient,
    LdapUserEntry, ProxyAuthenticator, SamlAuthenticator, SamlConfig, SamlIdpKey, SecretProvider,
    SigV4Authenticator, SigV4Config, SigV4Credential, SigV4CredentialStore, base64_decode,
    base64_encode, base64url_decode, base64url_encode, build_signed_saml_response_hmac, sha256_hex,
    sigv4_canonical_request, sigv4_derive_signing_key, sigv4_sign_authorization_header,
};
pub use auth_pool::{
    AuthError, AuthPoolConfig, AuthThreadPool, DEFAULT_AUTH_MAX_QUEUE_DEPTH,
    DEFAULT_AUTH_POOL_THREADS,
};
pub use config_store::{
    DEFAULT_PRINCIPAL, INITIAL_ADMIN_USER, JsonPatchError, MIN_INITIAL_ADMIN_PASSWORD_LEN,
    SECURITY_CONFIG_COLLECTION_KINDS, SECURITY_CONFIG_RESOURCE_KINDS, SecurityAuditCallback,
    SecurityAuditEvent, SecurityConfigError, SecurityConfigMutation, SecurityConfigPersistenceHook,
    SecurityConfigStore, SecurityMutationOutcome, SecurityStatePersister, apply_json_patch,
    canonical_resource_kind, is_collection_kind, validate_initial_admin_password,
};
pub use dls::{
    DlsError, EffectiveDls, HIGH_CARDINALITY_USER_TEMPLATE_MARKER, canonical_dls_hash,
    compute_effective_dls, evaluate_effective_dls_bitmap, substitute_user_variables,
    uses_high_cardinality_user_template,
};
pub use dls_cache::{
    DEFAULT_DLS_CACHE_CAPACITY, DEFAULT_DLS_CACHE_SHARDS, DlsBitsetCache, DlsCacheConfig,
    DlsCacheKey, DlsCacheStats,
};
pub use fgac::{FgacChannelAudit, FgacPolicyGate, IdfSecurityMode};
pub use freshness::{
    CoordinatorFreshnessGuard, DEFAULT_EPOCH_WAIT_TIMEOUT_MS, DEFAULT_MAX_STALENESS_MS,
    DataNodeEpochBarrier, RevocationQuorumBarrier, SECURITY_EXCEPTION_TYPE,
    SECURITY_FAIL_CLOSED_STATUS, SecurityFreshnessConfig, SecurityFreshnessError,
    SecurityFreshnessStats, SecurityFreshnessStatsSnapshot, StampedSecurityEpoch,
};
pub use metadata_isolation::{
    CatIndexEntry, TaskMetadataEntry, filter_aliases, filter_cat_indices, filter_field_caps,
    filter_mapping_fields, filter_stats_indices, filter_tasks_for_principal,
    filter_tasks_for_principal_with_indices, is_fls_field_visible, is_index_authorized,
};
pub use multitenancy::{
    GLOBAL_TENANT_NAME, MultiTenancyResolver, PRIVATE_TENANT_NAME, ResolvedTenant,
    SECURITY_TENANT_HEADER, TenantAccessError, TenantAccessLevel, TenantKind,
    resolve_physical_tenant_index,
};
pub use password::{
    DEFAULT_ARGON2_MEM_KIB, DEFAULT_ARGON2_PARALLELISM, DEFAULT_ARGON2_TIME, DEFAULT_BCRYPT_COST,
    DEFAULT_PBKDF2_ITERATIONS, MAX_PBKDF2_ITERATIONS, PasswordAlgorithm, PasswordError,
    generate_password, hash_password, verify_dummy_password, verify_password,
};
pub use policy::UserAccess;
pub use rate_limit::{
    DEFAULT_LOCKOUT_MS, DEFAULT_MAX_ATTEMPTS_PER_WINDOW, DEFAULT_MAX_TRACKED_IPS,
    DEFAULT_WINDOW_MS, IpAuthRateLimiter, IpRateLimitConfig,
};
pub use rbac::{
    ActionGroupRegistry, AuthorizedIndexScope, IndexPermission, MatchedIndexPermission, RbacError,
    RbacEvaluator, RoleDefinition, RoleMapping, SECURITY_FORBIDDEN_STATUS, TenantPermission,
    UserIdentity, security_pattern_match, security_wildcard_match,
};
pub use source_projector::{
    FieldMaskSpec, MaskHashAlgorithm, SourceProjectorError, StreamingSourceProjector,
    parse_masked_field_rule,
};
pub use tls::{
    ClientAuthMode, DnPattern, HotReloadCertResolver, HttpTlsConfig, NodeDnAllowlist,
    ParsedCertIdentity, ReloadCertsReport, load_root_store_from_pem, parse_x509_subject_and_sans,
    sha256_fingerprint_hex,
};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-security";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[
    quorix_common::CRATE_NAME,
    quorix_index::CRATE_NAME,
    quorix_query::CRATE_NAME,
];

#[cfg(test)]
mod tests {
    use super::CRATE_NAME;

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(CRATE_NAME, "quorix-security");
    }
}
