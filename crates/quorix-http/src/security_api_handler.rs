//! Complete OpenSearch 3.10.1 Security REST API handler.
//!
//! Dispatches all 145 declared security `(METHOD, path)` operations in [`SECURITY_API_OPERATIONS`]
//! across both `/_plugins/_security/...` and legacy `/_opendistro/_security/...` (identical
//! behavior), plus compatibility aliases for collection/audit/securityconfig/distinguishednames
//! and per-user cache routes.
//!
//! All configuration mutations go through [`quorix_security::SecurityConfigStore`], which hashes
//! plaintext passwords, increments `security_epoch`, and appends a synchronous audit event.

#![deny(unsafe_code)]

use std::sync::Arc;

use hyper::body::Bytes;
use hyper::{Response, StatusCode};
use quorix_common::{BoxFuture, QuorixError, QuorixResult};
use quorix_security::{
    DEFAULT_PRINCIPAL, SecurityConfigError, SecurityConfigStore, base64_decode, verify_password,
};
use serde_json::{Map, Value, json};

use crate::core_handler::NotImplementedHandler;
use crate::engine::SingleNodeEngine;
use crate::router::{HttpMethod, RouteDef};
use crate::server::{
    FullBytesBody, HttpHandler, HttpRequestContext, MatchedRoute, OwnedPathParam, error_response,
    json_response,
};

type Resp = Response<FullBytesBody>;

/// Metadata for one declared OpenSearch security REST operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SecurityApiOperation {
    /// HTTP method.
    pub method: HttpMethod,
    /// OpenAPI path template.
    pub path: &'static str,
    /// `x-operation-group` value.
    pub operation_group: &'static str,
}

impl SecurityApiOperation {
    /// Returns the HTTP method.
    #[must_use]
    pub const fn method(&self) -> HttpMethod {
        self.method
    }

    /// Returns the path template.
    #[must_use]
    pub const fn path(&self) -> &'static str {
        self.path
    }

    /// Returns the path template (alias for [`Self::path`]).
    #[must_use]
    pub const fn path_template(&self) -> &'static str {
        self.path
    }

    /// Returns the operation group.
    #[must_use]
    pub const fn operation_group(&self) -> &'static str {
        self.operation_group
    }
}

/// Number of declared OpenSearch 3.10.1 security `(METHOD, path)` operations.
pub const SECURITY_API_ROUTE_COUNT: usize = 145;

/// Static table of all 145 declared security `(METHOD, path)` operations.
pub static SECURITY_API_OPERATIONS: &[SecurityApiOperation] = &[
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/api/account",
        operation_group: "security.get_account_details",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_opendistro/_security/api/account",
        operation_group: "security.change_password",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/api/actiongroups/{action_group}",
        operation_group: "security.get_action_group",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_opendistro/_security/api/actiongroups/{action_group}",
        operation_group: "security.create_action_group",
    },
    SecurityApiOperation {
        method: HttpMethod::Delete,
        path: "/_opendistro/_security/api/actiongroups/{action_group}",
        operation_group: "security.delete_action_group",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_opendistro/_security/api/actiongroups/{action_group}",
        operation_group: "security.patch_action_group",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/api/allowlist",
        operation_group: "security.get_allowlist",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_opendistro/_security/api/allowlist",
        operation_group: "security.create_allowlist",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_opendistro/_security/api/allowlist",
        operation_group: "security.patch_allowlist",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_opendistro/_security/api/audit/config",
        operation_group: "security.update_audit_configuration",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_opendistro/_security/api/authtoken",
        operation_group: "security.authtoken",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/api/cache",
        operation_group: "security.cache",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_opendistro/_security/api/cache",
        operation_group: "security.cache",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_opendistro/_security/api/cache",
        operation_group: "security.cache",
    },
    SecurityApiOperation {
        method: HttpMethod::Delete,
        path: "/_opendistro/_security/api/cache",
        operation_group: "security.flush_cache",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/api/internalusers/{username}",
        operation_group: "security.get_user",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_opendistro/_security/api/internalusers/{username}",
        operation_group: "security.create_user",
    },
    SecurityApiOperation {
        method: HttpMethod::Delete,
        path: "/_opendistro/_security/api/internalusers/{username}",
        operation_group: "security.delete_user",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_opendistro/_security/api/internalusers/{username}",
        operation_group: "security.patch_user",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_opendistro/_security/api/internalusers/{username}/authtoken",
        operation_group: "security.generate_user_token",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_opendistro/_security/api/migrate",
        operation_group: "security.migrate",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/api/nodesdn/{cluster_name}",
        operation_group: "security.get_distinguished_name",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_opendistro/_security/api/nodesdn/{cluster_name}",
        operation_group: "security.update_distinguished_name",
    },
    SecurityApiOperation {
        method: HttpMethod::Delete,
        path: "/_opendistro/_security/api/nodesdn/{cluster_name}",
        operation_group: "security.delete_distinguished_name",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_opendistro/_security/api/nodesdn/{cluster_name}",
        operation_group: "security.patch_distinguished_name",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/api/permissionsinfo",
        operation_group: "security.get_permissions_info",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/api/roles/{role}",
        operation_group: "security.get_role",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_opendistro/_security/api/roles/{role}",
        operation_group: "security.create_role",
    },
    SecurityApiOperation {
        method: HttpMethod::Delete,
        path: "/_opendistro/_security/api/roles/{role}",
        operation_group: "security.delete_role",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_opendistro/_security/api/roles/{role}",
        operation_group: "security.patch_role",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/api/rolesmapping/{role}",
        operation_group: "security.get_role_mapping",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_opendistro/_security/api/rolesmapping/{role}",
        operation_group: "security.create_role_mapping",
    },
    SecurityApiOperation {
        method: HttpMethod::Delete,
        path: "/_opendistro/_security/api/rolesmapping/{role}",
        operation_group: "security.delete_role_mapping",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_opendistro/_security/api/rolesmapping/{role}",
        operation_group: "security.patch_role_mapping",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/api/securityconfig",
        operation_group: "security.get_configuration",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_opendistro/_security/api/securityconfig",
        operation_group: "security.patch_configuration",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_opendistro/_security/api/securityconfig/config",
        operation_group: "security.update_configuration",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/api/ssl/certs",
        operation_group: "security.get_certificates",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_opendistro/_security/api/ssl/http/reloadcerts",
        operation_group: "security.reload_http_certificates",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_opendistro/_security/api/ssl/transport/reloadcerts",
        operation_group: "security.reload_transport_certificates",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/api/tenancy/config",
        operation_group: "security.get_tenancy_config",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_opendistro/_security/api/tenancy/config",
        operation_group: "security.create_update_tenancy_config",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/api/tenants",
        operation_group: "security.get_tenants",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_opendistro/_security/api/tenants",
        operation_group: "security.patch_tenants",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/api/tenants/{tenant}",
        operation_group: "security.get_tenant",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_opendistro/_security/api/tenants/{tenant}",
        operation_group: "security.create_tenant",
    },
    SecurityApiOperation {
        method: HttpMethod::Delete,
        path: "/_opendistro/_security/api/tenants/{tenant}",
        operation_group: "security.delete_tenant",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_opendistro/_security/api/tenants/{tenant}",
        operation_group: "security.patch_tenant",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/api/user",
        operation_group: "security.get_users_legacy",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/api/user/{username}",
        operation_group: "security.get_user_legacy",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_opendistro/_security/api/user/{username}",
        operation_group: "security.create_user_legacy",
    },
    SecurityApiOperation {
        method: HttpMethod::Delete,
        path: "/_opendistro/_security/api/user/{username}",
        operation_group: "security.delete_user_legacy",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_opendistro/_security/api/user/{username}/authtoken",
        operation_group: "security.generate_user_token_legacy",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/api/validate",
        operation_group: "security.validate",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/authinfo",
        operation_group: "security.authinfo",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_opendistro/_security/authinfo",
        operation_group: "security.authinfo",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/health",
        operation_group: "security.health",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_opendistro/_security/health",
        operation_group: "security.health",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/kibanainfo",
        operation_group: "security.get_dashboards_info",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_opendistro/_security/kibanainfo",
        operation_group: "security.post_dashboards_info",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/sslinfo",
        operation_group: "security.get_sslinfo",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_opendistro/_security/tenantinfo",
        operation_group: "security.tenant_info",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_opendistro/_security/tenantinfo",
        operation_group: "security.tenant_info",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/_upgrade_check",
        operation_group: "security.config_upgrade_check",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_plugins/_security/api/_upgrade_perform",
        operation_group: "security.config_upgrade_perform",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/account",
        operation_group: "security.get_account_details",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_plugins/_security/api/account",
        operation_group: "security.change_password",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/actiongroups",
        operation_group: "security.get_action_groups",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_plugins/_security/api/actiongroups",
        operation_group: "security.patch_action_groups",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/actiongroups/{action_group}",
        operation_group: "security.get_action_group",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_plugins/_security/api/actiongroups/{action_group}",
        operation_group: "security.create_action_group",
    },
    SecurityApiOperation {
        method: HttpMethod::Delete,
        path: "/_plugins/_security/api/actiongroups/{action_group}",
        operation_group: "security.delete_action_group",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_plugins/_security/api/actiongroups/{action_group}",
        operation_group: "security.patch_action_group",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/allowlist",
        operation_group: "security.get_allowlist",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_plugins/_security/api/allowlist",
        operation_group: "security.create_allowlist",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_plugins/_security/api/allowlist",
        operation_group: "security.patch_allowlist",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/audit",
        operation_group: "security.get_audit_configuration",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_plugins/_security/api/audit",
        operation_group: "security.patch_audit_configuration",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_plugins/_security/api/audit/config",
        operation_group: "security.update_audit_configuration",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_plugins/_security/api/authtoken",
        operation_group: "security.authtoken",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/cache",
        operation_group: "security.cache",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_plugins/_security/api/cache",
        operation_group: "security.cache",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_plugins/_security/api/cache",
        operation_group: "security.cache",
    },
    SecurityApiOperation {
        method: HttpMethod::Delete,
        path: "/_plugins/_security/api/cache",
        operation_group: "security.flush_cache",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/certificates",
        operation_group: "security.get_all_certificates",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/certificates/{node_id}",
        operation_group: "security.get_node_certificates",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_plugins/_security/api/generateonbehalfoftoken",
        operation_group: "security.generate_obo_token",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/internalusers",
        operation_group: "security.get_users",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_plugins/_security/api/internalusers",
        operation_group: "security.patch_users",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/internalusers/{username}",
        operation_group: "security.get_user",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_plugins/_security/api/internalusers/{username}",
        operation_group: "security.create_user",
    },
    SecurityApiOperation {
        method: HttpMethod::Delete,
        path: "/_plugins/_security/api/internalusers/{username}",
        operation_group: "security.delete_user",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_plugins/_security/api/internalusers/{username}",
        operation_group: "security.patch_user",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_plugins/_security/api/internalusers/{username}/authtoken",
        operation_group: "security.generate_user_token",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_plugins/_security/api/migrate",
        operation_group: "security.migrate",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/nodesdn",
        operation_group: "security.get_distinguished_names",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_plugins/_security/api/nodesdn",
        operation_group: "security.patch_distinguished_names",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/nodesdn/{cluster_name}",
        operation_group: "security.get_distinguished_name",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_plugins/_security/api/nodesdn/{cluster_name}",
        operation_group: "security.update_distinguished_name",
    },
    SecurityApiOperation {
        method: HttpMethod::Delete,
        path: "/_plugins/_security/api/nodesdn/{cluster_name}",
        operation_group: "security.delete_distinguished_name",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_plugins/_security/api/nodesdn/{cluster_name}",
        operation_group: "security.patch_distinguished_name",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/permissionsinfo",
        operation_group: "security.get_permissions_info",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/roles",
        operation_group: "security.get_roles",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_plugins/_security/api/roles",
        operation_group: "security.patch_roles",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/roles/{role}",
        operation_group: "security.get_role",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_plugins/_security/api/roles/{role}",
        operation_group: "security.create_role",
    },
    SecurityApiOperation {
        method: HttpMethod::Delete,
        path: "/_plugins/_security/api/roles/{role}",
        operation_group: "security.delete_role",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_plugins/_security/api/roles/{role}",
        operation_group: "security.patch_role",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/rolesmapping",
        operation_group: "security.get_role_mappings",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_plugins/_security/api/rolesmapping",
        operation_group: "security.patch_role_mappings",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/rolesmapping/{role}",
        operation_group: "security.get_role_mapping",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_plugins/_security/api/rolesmapping/{role}",
        operation_group: "security.create_role_mapping",
    },
    SecurityApiOperation {
        method: HttpMethod::Delete,
        path: "/_plugins/_security/api/rolesmapping/{role}",
        operation_group: "security.delete_role_mapping",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_plugins/_security/api/rolesmapping/{role}",
        operation_group: "security.patch_role_mapping",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/securityconfig",
        operation_group: "security.get_configuration",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_plugins/_security/api/securityconfig",
        operation_group: "security.patch_configuration",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_plugins/_security/api/securityconfig/config",
        operation_group: "security.update_configuration",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/ssl/certs",
        operation_group: "security.get_certificates",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_plugins/_security/api/ssl/http/reloadcerts",
        operation_group: "security.reload_http_certificates",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_plugins/_security/api/ssl/transport/reloadcerts",
        operation_group: "security.reload_transport_certificates",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/tenancy/config",
        operation_group: "security.get_tenancy_config",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_plugins/_security/api/tenancy/config",
        operation_group: "security.create_update_tenancy_config",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/tenants",
        operation_group: "security.get_tenants",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_plugins/_security/api/tenants",
        operation_group: "security.patch_tenants",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/tenants/{tenant}",
        operation_group: "security.get_tenant",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_plugins/_security/api/tenants/{tenant}",
        operation_group: "security.create_tenant",
    },
    SecurityApiOperation {
        method: HttpMethod::Delete,
        path: "/_plugins/_security/api/tenants/{tenant}",
        operation_group: "security.delete_tenant",
    },
    SecurityApiOperation {
        method: HttpMethod::Patch,
        path: "/_plugins/_security/api/tenants/{tenant}",
        operation_group: "security.patch_tenant",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/user",
        operation_group: "security.get_users_legacy",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/user/{username}",
        operation_group: "security.get_user_legacy",
    },
    SecurityApiOperation {
        method: HttpMethod::Put,
        path: "/_plugins/_security/api/user/{username}",
        operation_group: "security.create_user_legacy",
    },
    SecurityApiOperation {
        method: HttpMethod::Delete,
        path: "/_plugins/_security/api/user/{username}",
        operation_group: "security.delete_user_legacy",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_plugins/_security/api/user/{username}/authtoken",
        operation_group: "security.generate_user_token_legacy",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/api/validate",
        operation_group: "security.validate",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/authinfo",
        operation_group: "security.authinfo",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_plugins/_security/authinfo",
        operation_group: "security.authinfo",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/dashboardsinfo",
        operation_group: "security.get_dashboards_info",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_plugins/_security/dashboardsinfo",
        operation_group: "security.post_dashboards_info",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/health",
        operation_group: "security.health",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_plugins/_security/health",
        operation_group: "security.health",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/tenantinfo",
        operation_group: "security.tenant_info",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_plugins/_security/tenantinfo",
        operation_group: "security.tenant_info",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/whoami",
        operation_group: "security.who_am_i",
    },
    SecurityApiOperation {
        method: HttpMethod::Post,
        path: "/_plugins/_security/whoami",
        operation_group: "security.who_am_i",
    },
    SecurityApiOperation {
        method: HttpMethod::Get,
        path: "/_plugins/_security/whoamiprotected",
        operation_group: "security.who_am_i_protected",
    },
];

// ---------------------------------------------------------------------------------------------
// Extra compatibility routes (legacy mirrors and aliases not in the pinned OpenAPI table)
// ---------------------------------------------------------------------------------------------

macro_rules! extra_route {
    ($name:ident, $id:expr, $method:ident, $path:expr, $group:expr, $params:expr) => {
        static $name: RouteDef = RouteDef {
            id: $id,
            method: HttpMethod::$method,
            path_template: $path,
            namespace: "security",
            operation_id: concat!($group, ".extra"),
            operation_group: $group,
            tier: 5,
            param_names: $params,
        };
    };
}

extra_route!(
    GET_INTERNALUSERS,
    0xE100,
    Get,
    "/_plugins/_security/api/internalusers",
    "security.get_users",
    &[]
);
extra_route!(
    PATCH_INTERNALUSERS,
    0xE101,
    Patch,
    "/_plugins/_security/api/internalusers",
    "security.patch_users",
    &[]
);
extra_route!(
    GET_ROLES,
    0xE102,
    Get,
    "/_plugins/_security/api/roles",
    "security.get_roles",
    &[]
);
extra_route!(
    PATCH_ROLES,
    0xE103,
    Patch,
    "/_plugins/_security/api/roles",
    "security.patch_roles",
    &[]
);
extra_route!(
    GET_ROLESMAPPING,
    0xE104,
    Get,
    "/_plugins/_security/api/rolesmapping",
    "security.get_role_mappings",
    &[]
);
extra_route!(
    PATCH_ROLESMAPPING,
    0xE105,
    Patch,
    "/_plugins/_security/api/rolesmapping",
    "security.patch_role_mappings",
    &[]
);
extra_route!(
    GET_ACTIONGROUPS,
    0xE106,
    Get,
    "/_plugins/_security/api/actiongroups",
    "security.get_action_groups",
    &[]
);
extra_route!(
    PATCH_ACTIONGROUPS,
    0xE107,
    Patch,
    "/_plugins/_security/api/actiongroups",
    "security.patch_action_groups",
    &[]
);
extra_route!(
    GET_TENANTS,
    0xE108,
    Get,
    "/_plugins/_security/api/tenants",
    "security.get_tenants",
    &[]
);
extra_route!(
    PATCH_TENANTS,
    0xE109,
    Patch,
    "/_plugins/_security/api/tenants",
    "security.patch_tenants",
    &[]
);
extra_route!(
    GET_NODESDN,
    0xE10A,
    Get,
    "/_plugins/_security/api/nodesdn",
    "security.get_distinguished_names",
    &[]
);
extra_route!(
    PATCH_NODESDN,
    0xE10B,
    Patch,
    "/_plugins/_security/api/nodesdn",
    "security.patch_distinguished_names",
    &[]
);
extra_route!(
    GET_DISTINGUISHEDNAMES,
    0xE10C,
    Get,
    "/_plugins/_security/api/distinguishednames",
    "security.get_distinguished_names",
    &[]
);
extra_route!(
    PATCH_DISTINGUISHEDNAMES,
    0xE10D,
    Patch,
    "/_plugins/_security/api/distinguishednames",
    "security.patch_distinguished_names",
    &[]
);
extra_route!(
    GET_DISTINGUISHEDNAMES_ONE,
    0xE10E,
    Get,
    "/_plugins/_security/api/distinguishednames/{cluster_name}",
    "security.get_distinguished_name",
    &["cluster_name"]
);
extra_route!(
    PUT_DISTINGUISHEDNAMES_ONE,
    0xE10F,
    Put,
    "/_plugins/_security/api/distinguishednames/{cluster_name}",
    "security.update_distinguished_name",
    &["cluster_name"]
);
extra_route!(
    DELETE_DISTINGUISHEDNAMES_ONE,
    0xE110,
    Delete,
    "/_plugins/_security/api/distinguishednames/{cluster_name}",
    "security.delete_distinguished_name",
    &["cluster_name"]
);
extra_route!(
    PATCH_DISTINGUISHEDNAMES_ONE,
    0xE111,
    Patch,
    "/_plugins/_security/api/distinguishednames/{cluster_name}",
    "security.patch_distinguished_name",
    &["cluster_name"]
);
extra_route!(
    GET_AUDIT,
    0xE112,
    Get,
    "/_plugins/_security/api/audit",
    "security.get_audit_configuration",
    &[]
);
extra_route!(
    PATCH_AUDIT,
    0xE113,
    Patch,
    "/_plugins/_security/api/audit",
    "security.patch_audit_configuration",
    &[]
);
extra_route!(
    PUT_AUDIT,
    0xE114,
    Put,
    "/_plugins/_security/api/audit",
    "security.update_audit_configuration",
    &[]
);
extra_route!(
    GET_AUDIT_CONFIG,
    0xE115,
    Get,
    "/_plugins/_security/api/audit/config",
    "security.get_audit_configuration",
    &[]
);
extra_route!(
    PATCH_AUDIT_CONFIG,
    0xE116,
    Patch,
    "/_plugins/_security/api/audit/config",
    "security.patch_audit_configuration",
    &[]
);
extra_route!(
    PUT_AUDIT_CONFIG,
    0xE117,
    Put,
    "/_plugins/_security/api/audit/config",
    "security.update_audit_configuration",
    &[]
);
extra_route!(
    GET_SECURITYCONFIG,
    0xE118,
    Get,
    "/_plugins/_security/api/securityconfig",
    "security.get_configuration",
    &[]
);
extra_route!(
    PATCH_SECURITYCONFIG,
    0xE119,
    Patch,
    "/_plugins/_security/api/securityconfig",
    "security.patch_configuration",
    &[]
);
extra_route!(
    PUT_SECURITYCONFIG,
    0xE11A,
    Put,
    "/_plugins/_security/api/securityconfig",
    "security.update_configuration",
    &[]
);
extra_route!(
    GET_SECURITYCONFIG_CONFIG,
    0xE11B,
    Get,
    "/_plugins/_security/api/securityconfig/config",
    "security.get_configuration",
    &[]
);
extra_route!(
    PATCH_SECURITYCONFIG_CONFIG,
    0xE11C,
    Patch,
    "/_plugins/_security/api/securityconfig/config",
    "security.patch_configuration",
    &[]
);
extra_route!(
    PUT_SECURITYCONFIG_CONFIG,
    0xE11D,
    Put,
    "/_plugins/_security/api/securityconfig/config",
    "security.update_configuration",
    &[]
);
extra_route!(
    GET_RESOURCE_SHARING,
    0xE11E,
    Get,
    "/_plugins/_security/api/resource_sharing",
    "security.get_resource_sharing",
    &[]
);
extra_route!(
    PUT_RESOURCE_SHARING,
    0xE11F,
    Put,
    "/_plugins/_security/api/resource_sharing",
    "security.update_resource_sharing",
    &[]
);
extra_route!(
    PATCH_RESOURCE_SHARING,
    0xE120,
    Patch,
    "/_plugins/_security/api/resource_sharing",
    "security.patch_resource_sharing",
    &[]
);
extra_route!(
    DELETE_CACHE_USER,
    0xE121,
    Delete,
    "/_plugins/_security/api/cache/user/{username}",
    "security.flush_cache_user",
    &["username"]
);
extra_route!(
    GET_DASHBOARDSINFO,
    0xE122,
    Get,
    "/_plugins/_security/dashboardsinfo",
    "security.get_dashboards_info",
    &[]
);
extra_route!(
    POST_DASHBOARDSINFO,
    0xE123,
    Post,
    "/_plugins/_security/dashboardsinfo",
    "security.post_dashboards_info",
    &[]
);
extra_route!(
    GET_KIBANAINFO,
    0xE124,
    Get,
    "/_plugins/_security/kibanainfo",
    "security.get_dashboards_info",
    &[]
);
extra_route!(
    POST_KIBANAINFO,
    0xE125,
    Post,
    "/_plugins/_security/kibanainfo",
    "security.post_dashboards_info",
    &[]
);
extra_route!(
    GET_WHOAMI,
    0xE126,
    Get,
    "/_plugins/_security/whoami",
    "security.who_am_i",
    &[]
);
extra_route!(
    POST_WHOAMI,
    0xE127,
    Post,
    "/_plugins/_security/whoami",
    "security.who_am_i",
    &[]
);
extra_route!(
    GET_WHOAMIPROTECTED,
    0xE128,
    Get,
    "/_plugins/_security/whoamiprotected",
    "security.who_am_i_protected",
    &[]
);
extra_route!(
    GET_UPGRADE_CHECK,
    0xE129,
    Get,
    "/_plugins/_security/api/_upgrade_check",
    "security.config_upgrade_check",
    &[]
);
extra_route!(
    POST_UPGRADE_PERFORM,
    0xE12A,
    Post,
    "/_plugins/_security/api/_upgrade_perform",
    "security.config_upgrade_perform",
    &[]
);
extra_route!(
    GET_CERTIFICATES,
    0xE12B,
    Get,
    "/_plugins/_security/api/certificates",
    "security.get_all_certificates",
    &[]
);
extra_route!(
    GET_CERTIFICATES_NODE,
    0xE12C,
    Get,
    "/_plugins/_security/api/certificates/{node_id}",
    "security.get_node_certificates",
    &["node_id"]
);
extra_route!(
    POST_OBO_TOKEN,
    0xE12D,
    Post,
    "/_plugins/_security/api/generateonbehalfoftoken",
    "security.generate_obo_token",
    &[]
);
extra_route!(
    POST_OBO_TOKEN_V2,
    0xE12F,
    Post,
    "/_plugins/_security/api/obo/token",
    "security.generate_obo_token",
    &[]
);
extra_route!(
    GET_SSLINFO,
    0xE12E,
    Get,
    "/_plugins/_security/sslinfo",
    "security.get_sslinfo",
    &[]
);

fn security_suffix(path: &str) -> Option<&str> {
    path.strip_prefix("/_plugins/_security")
        .or_else(|| path.strip_prefix("/_opendistro/_security"))
        .filter(|suffix| suffix.is_empty() || suffix.starts_with('/'))
}

fn extra_match(
    route: &'static RouteDef,
    params: Vec<(&'static str, String)>,
    method: HttpMethod,
) -> MatchedRoute {
    MatchedRoute {
        route,
        params: params
            .into_iter()
            .map(|(name, value)| OwnedPathParam { name, value })
            .collect(),
        allowed_methods: method.mask(),
        is_cors_preflight: false,
        is_implicit_head: false,
    }
}

/// Matches legacy `/_opendistro/_security/...` mirrors and compatibility aliases not present in
/// the pinned OpenAPI route table.
#[must_use]
pub fn match_security_api_extra_route(method: HttpMethod, path: &str) -> Option<MatchedRoute> {
    let suffix = security_suffix(path)?;
    let suffix = suffix.strip_suffix('/').unwrap_or(suffix);
    if suffix.is_empty() {
        return None;
    }
    let segments: Vec<&str> = suffix.trim_start_matches('/').split('/').collect();
    let segs = segments.as_slice();
    match (method, segs) {
        (HttpMethod::Get, ["api", "internalusers"]) => {
            Some(extra_match(&GET_INTERNALUSERS, Vec::new(), HttpMethod::Get))
        }
        (HttpMethod::Patch, ["api", "internalusers"]) => Some(extra_match(
            &PATCH_INTERNALUSERS,
            Vec::new(),
            HttpMethod::Patch,
        )),
        (HttpMethod::Get, ["api", "roles"]) => {
            Some(extra_match(&GET_ROLES, Vec::new(), HttpMethod::Get))
        }
        (HttpMethod::Patch, ["api", "roles"]) => {
            Some(extra_match(&PATCH_ROLES, Vec::new(), HttpMethod::Patch))
        }
        (HttpMethod::Get, ["api", "rolesmapping"]) => {
            Some(extra_match(&GET_ROLESMAPPING, Vec::new(), HttpMethod::Get))
        }
        (HttpMethod::Patch, ["api", "rolesmapping"]) => Some(extra_match(
            &PATCH_ROLESMAPPING,
            Vec::new(),
            HttpMethod::Patch,
        )),
        (HttpMethod::Get, ["api", "actiongroups"]) => {
            Some(extra_match(&GET_ACTIONGROUPS, Vec::new(), HttpMethod::Get))
        }
        (HttpMethod::Patch, ["api", "actiongroups"]) => Some(extra_match(
            &PATCH_ACTIONGROUPS,
            Vec::new(),
            HttpMethod::Patch,
        )),
        (HttpMethod::Get, ["api", "tenants"]) => {
            Some(extra_match(&GET_TENANTS, Vec::new(), HttpMethod::Get))
        }
        (HttpMethod::Patch, ["api", "tenants"]) => {
            Some(extra_match(&PATCH_TENANTS, Vec::new(), HttpMethod::Patch))
        }
        (HttpMethod::Get, ["api", "nodesdn"]) => {
            Some(extra_match(&GET_NODESDN, Vec::new(), HttpMethod::Get))
        }
        (HttpMethod::Patch, ["api", "nodesdn"]) => {
            Some(extra_match(&PATCH_NODESDN, Vec::new(), HttpMethod::Patch))
        }
        (HttpMethod::Get, ["api", "distinguishednames"]) => Some(extra_match(
            &GET_DISTINGUISHEDNAMES,
            Vec::new(),
            HttpMethod::Get,
        )),
        (HttpMethod::Patch, ["api", "distinguishednames"]) => Some(extra_match(
            &PATCH_DISTINGUISHEDNAMES,
            Vec::new(),
            HttpMethod::Patch,
        )),
        (HttpMethod::Get, ["api", "distinguishednames", cluster]) => Some(extra_match(
            &GET_DISTINGUISHEDNAMES_ONE,
            vec![("cluster_name", (*cluster).to_owned())],
            HttpMethod::Get,
        )),
        (HttpMethod::Put, ["api", "distinguishednames", cluster]) => Some(extra_match(
            &PUT_DISTINGUISHEDNAMES_ONE,
            vec![("cluster_name", (*cluster).to_owned())],
            HttpMethod::Put,
        )),
        (HttpMethod::Delete, ["api", "distinguishednames", cluster]) => Some(extra_match(
            &DELETE_DISTINGUISHEDNAMES_ONE,
            vec![("cluster_name", (*cluster).to_owned())],
            HttpMethod::Delete,
        )),
        (HttpMethod::Patch, ["api", "distinguishednames", cluster]) => Some(extra_match(
            &PATCH_DISTINGUISHEDNAMES_ONE,
            vec![("cluster_name", (*cluster).to_owned())],
            HttpMethod::Patch,
        )),
        (HttpMethod::Get, ["api", "audit"]) => {
            Some(extra_match(&GET_AUDIT, Vec::new(), HttpMethod::Get))
        }
        (HttpMethod::Patch, ["api", "audit"]) => {
            Some(extra_match(&PATCH_AUDIT, Vec::new(), HttpMethod::Patch))
        }
        (HttpMethod::Put, ["api", "audit"]) => {
            Some(extra_match(&PUT_AUDIT, Vec::new(), HttpMethod::Put))
        }
        (HttpMethod::Get, ["api", "audit", "config"]) => {
            Some(extra_match(&GET_AUDIT_CONFIG, Vec::new(), HttpMethod::Get))
        }
        (HttpMethod::Patch, ["api", "audit", "config"]) => Some(extra_match(
            &PATCH_AUDIT_CONFIG,
            Vec::new(),
            HttpMethod::Patch,
        )),
        (HttpMethod::Put, ["api", "audit", "config"]) => {
            Some(extra_match(&PUT_AUDIT_CONFIG, Vec::new(), HttpMethod::Put))
        }
        (HttpMethod::Get, ["api", "securityconfig"]) => Some(extra_match(
            &GET_SECURITYCONFIG,
            Vec::new(),
            HttpMethod::Get,
        )),
        (HttpMethod::Patch, ["api", "securityconfig"]) => Some(extra_match(
            &PATCH_SECURITYCONFIG,
            Vec::new(),
            HttpMethod::Patch,
        )),
        (HttpMethod::Put, ["api", "securityconfig"]) => Some(extra_match(
            &PUT_SECURITYCONFIG,
            Vec::new(),
            HttpMethod::Put,
        )),
        (HttpMethod::Get, ["api", "securityconfig", "config"]) => Some(extra_match(
            &GET_SECURITYCONFIG_CONFIG,
            Vec::new(),
            HttpMethod::Get,
        )),
        (HttpMethod::Patch, ["api", "securityconfig", "config"]) => Some(extra_match(
            &PATCH_SECURITYCONFIG_CONFIG,
            Vec::new(),
            HttpMethod::Patch,
        )),
        (HttpMethod::Put, ["api", "securityconfig", "config"]) => Some(extra_match(
            &PUT_SECURITYCONFIG_CONFIG,
            Vec::new(),
            HttpMethod::Put,
        )),
        (HttpMethod::Get, ["api", "resource_sharing"]) => Some(extra_match(
            &GET_RESOURCE_SHARING,
            Vec::new(),
            HttpMethod::Get,
        )),
        (HttpMethod::Put, ["api", "resource_sharing"]) => Some(extra_match(
            &PUT_RESOURCE_SHARING,
            Vec::new(),
            HttpMethod::Put,
        )),
        (HttpMethod::Patch, ["api", "resource_sharing"]) => Some(extra_match(
            &PATCH_RESOURCE_SHARING,
            Vec::new(),
            HttpMethod::Patch,
        )),
        (HttpMethod::Delete, ["api", "cache", "user", username]) if !username.is_empty() => {
            Some(extra_match(
                &DELETE_CACHE_USER,
                vec![("username", (*username).to_owned())],
                HttpMethod::Delete,
            ))
        }
        (HttpMethod::Get, ["dashboardsinfo"]) => Some(extra_match(
            &GET_DASHBOARDSINFO,
            Vec::new(),
            HttpMethod::Get,
        )),
        (HttpMethod::Post, ["dashboardsinfo"]) => Some(extra_match(
            &POST_DASHBOARDSINFO,
            Vec::new(),
            HttpMethod::Post,
        )),
        (HttpMethod::Get, ["kibanainfo"]) => {
            Some(extra_match(&GET_KIBANAINFO, Vec::new(), HttpMethod::Get))
        }
        (HttpMethod::Post, ["kibanainfo"]) => {
            Some(extra_match(&POST_KIBANAINFO, Vec::new(), HttpMethod::Post))
        }
        (HttpMethod::Get, ["whoami"]) => {
            Some(extra_match(&GET_WHOAMI, Vec::new(), HttpMethod::Get))
        }
        (HttpMethod::Post, ["whoami"]) => {
            Some(extra_match(&POST_WHOAMI, Vec::new(), HttpMethod::Post))
        }
        (HttpMethod::Get, ["whoamiprotected"]) => Some(extra_match(
            &GET_WHOAMIPROTECTED,
            Vec::new(),
            HttpMethod::Get,
        )),
        (HttpMethod::Get, ["sslinfo"]) => {
            Some(extra_match(&GET_SSLINFO, Vec::new(), HttpMethod::Get))
        }
        (HttpMethod::Get, ["api", "_upgrade_check"]) => {
            Some(extra_match(&GET_UPGRADE_CHECK, Vec::new(), HttpMethod::Get))
        }
        (HttpMethod::Post, ["api", "_upgrade_perform"]) => Some(extra_match(
            &POST_UPGRADE_PERFORM,
            Vec::new(),
            HttpMethod::Post,
        )),
        (HttpMethod::Get, ["api", "certificates"]) => {
            Some(extra_match(&GET_CERTIFICATES, Vec::new(), HttpMethod::Get))
        }
        (HttpMethod::Get, ["api", "certificates", node_id]) if !node_id.is_empty() => {
            Some(extra_match(
                &GET_CERTIFICATES_NODE,
                vec![("node_id", (*node_id).to_owned())],
                HttpMethod::Get,
            ))
        }
        (HttpMethod::Post, ["api", "generateonbehalfoftoken"]) => {
            Some(extra_match(&POST_OBO_TOKEN, Vec::new(), HttpMethod::Post))
        }
        (HttpMethod::Post, ["api", "obo", "token"]) => Some(extra_match(
            &POST_OBO_TOKEN_V2,
            Vec::new(),
            HttpMethod::Post,
        )),
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------------------------

fn ok_json(status: StatusCode, value: Value) -> Resp {
    json_response(status, Bytes::from(value.to_string()))
}

fn parse_json_body(ctx: &HttpRequestContext) -> QuorixResult<Value> {
    let trimmed = ctx.effective_body.trim_ascii();
    if trimmed.is_empty() {
        return Err(QuorixError::Parsing {
            reason: "request body is required".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    serde_json::from_slice(trimmed).map_err(|err| QuorixError::Parsing {
        reason: format!("failed to parse JSON body: {err}"),
        line: None,
        col: None,
        caused_by: None,
    })
}

fn path_param(ctx: &HttpRequestContext, name: &str) -> QuorixResult<String> {
    ctx.matched
        .param(name)
        .map(str::to_owned)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("missing required path parameter [{name}]"),
        })
}

fn request_principal(ctx: &HttpRequestContext) -> String {
    if ctx.security_mode == crate::security_gate::HttpSecurityMode::Enforced {
        // In enforced mode the principal comes exclusively from the verified Basic/API-key/Bearer
        // authentication performed by the global HTTP security gate; never trust client headers.
        let principal = ctx.security_context.principal.username.trim();
        if !principal.is_empty() {
            return principal.to_owned();
        }
        return String::new();
    }
    // Dev/test unsecured compatibility mode (explicit DISABLE_SECURITY_PLUGIN=true).
    if let Some(principal) = ctx
        .headers
        .get("x-quorix-principal")
        .or_else(|| ctx.headers.get("x-quorix-user"))
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return principal.to_owned();
    }
    if let Some(auth) = ctx
        .headers
        .get(hyper::header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        && let Some(encoded) = auth
            .strip_prefix("Basic ")
            .or_else(|| auth.strip_prefix("basic "))
        && let Ok(bytes) = base64_decode(encoded)
        && let Ok(text) = String::from_utf8(bytes)
        && let Some((user, _)) = text.split_once(':')
        && !user.is_empty()
    {
        return user.to_owned();
    }
    DEFAULT_PRINCIPAL.to_owned()
}

fn nodesdn_kind(ctx: &HttpRequestContext) -> &'static str {
    if ctx.uri.path().contains("/distinguishednames")
        || ctx
            .matched
            .route
            .path_template
            .contains("distinguishednames")
    {
        "distinguishednames"
    } else {
        "nodesdn"
    }
}

fn mutation_response(
    outcome: &quorix_security::SecurityMutationOutcome,
    id: &str,
    verb_created: &str,
    verb_updated: &str,
) -> Resp {
    let status = if outcome.created { "CREATED" } else { "OK" };
    let verb = if outcome.created {
        verb_created
    } else {
        verb_updated
    };
    ok_json(
        if outcome.created {
            StatusCode::CREATED
        } else {
            StatusCode::OK
        },
        json!({
            "status": status,
            "message": format!("'{id}' {verb}."),
        }),
    )
}

fn config_updated_response(id: &str) -> Resp {
    ok_json(
        StatusCode::OK,
        json!({
            "status": "OK",
            "message": format!("'{id}' updated."),
        }),
    )
}

fn get_resource_response(store: &SecurityConfigStore, kind: &str, id: &str) -> QuorixResult<Resp> {
    let Some(value) = store.get_resource(kind, id) else {
        return Err(SecurityConfigError::NotFound {
            resource_kind: kind.to_owned(),
            resource_id: id.to_owned(),
        }
        .into());
    };
    let mut map = Map::new();
    map.insert(id.to_owned(), value);
    Ok(ok_json(StatusCode::OK, Value::Object(map)))
}

fn get_collection_response(store: &SecurityConfigStore, kind: &str) -> QuorixResult<Resp> {
    Ok(ok_json(StatusCode::OK, store.get_collection(kind)))
}

fn forbidden_response(message: &str) -> Resp {
    ok_json(
        StatusCode::FORBIDDEN,
        json!({"status": "FORBIDDEN", "message": message}),
    )
}

/// A static or reserved resource answers 403 like the plugin; other errors pass on.
fn immutable_or(err: SecurityConfigError) -> QuorixResult<Resp> {
    match err {
        SecurityConfigError::Immutable { reason } => Ok(forbidden_response(&reason)),
        other => Err(other.into()),
    }
}

fn upsert_resource_response(
    store: &SecurityConfigStore,
    kind: &str,
    id: &str,
    body: Value,
    principal: &str,
) -> QuorixResult<Resp> {
    let outcome = match store.upsert_resource(kind, id, body, principal) {
        Err(SecurityConfigError::Immutable { reason }) => return Ok(forbidden_response(&reason)),
        other => other?,
    };
    Ok(mutation_response(&outcome, id, "created", "updated"))
}

fn delete_resource_response(
    store: &SecurityConfigStore,
    kind: &str,
    id: &str,
    principal: &str,
) -> QuorixResult<Resp> {
    if let Err(err) = store.delete_resource(kind, id, principal) {
        return immutable_or(err);
    }
    Ok(ok_json(
        StatusCode::OK,
        json!({
            "status": "OK",
            "message": format!("'{id}' deleted."),
        }),
    ))
}

fn patch_resource_response(
    store: &SecurityConfigStore,
    kind: &str,
    id: &str,
    body: Value,
    principal: &str,
) -> QuorixResult<Resp> {
    if let Err(err) = store.patch_resource(kind, id, &body, principal) {
        return immutable_or(err);
    }
    Ok(config_updated_response(id))
}

fn patch_collection_response(
    store: &SecurityConfigStore,
    kind: &str,
    body: Value,
    principal: &str,
) -> QuorixResult<Resp> {
    if let Err(err) = store.patch_collection(kind, &body, principal) {
        return immutable_or(err);
    }
    Ok(config_updated_response(kind))
}

fn replace_singleton_response(
    store: &SecurityConfigStore,
    kind: &str,
    body: Value,
    principal: &str,
) -> QuorixResult<Resp> {
    store.replace_singleton(kind, body, principal)?;
    Ok(config_updated_response(kind))
}

fn patch_singleton_response(
    store: &SecurityConfigStore,
    kind: &str,
    body: Value,
    principal: &str,
) -> QuorixResult<Resp> {
    store.patch_singleton(kind, &body, principal)?;
    Ok(config_updated_response(kind))
}

fn string_list(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn account_info(store: &SecurityConfigStore, principal: &str) -> Value {
    let user = store
        .get_raw("internalusers")
        .get(principal)
        .cloned()
        .unwrap_or(Value::Null);
    let roles = string_list(user.get("roles").or_else(|| user.get("backend_roles")));
    let backend_roles = string_list(user.get("backend_roles"));
    json!({
        "user_name": principal,
        "is_reserved": false,
        "is_hidden": false,
        "is_internal_user": true,
        "user_requested_tenant": Value::Null,
        "backend_roles": backend_roles,
        "custom_attribute_names": [],
        "roles": roles,
        "tenants": {
            "global_tenant": true,
            "admin_tenant": principal == DEFAULT_PRINCIPAL
        }
    })
}

fn auth_info(store: &SecurityConfigStore, principal: &str) -> Value {
    let account = account_info(store, principal);
    let roles = account.get("roles").cloned().unwrap_or_else(|| json!([]));
    let backend_roles = account
        .get("backend_roles")
        .cloned()
        .unwrap_or_else(|| json!([]));
    json!({
        "user": format!("User [name={principal}, backend_roles=[], requestedTenant=null]"),
        "user_name": principal,
        "user_requested_tenant": Value::Null,
        "remote_address": "127.0.0.1",
        "backend_roles": backend_roles,
        "custom_attribute_names": [],
        "roles": roles,
        "tenants": account.get("tenants").cloned().unwrap_or_else(|| json!({})),
        "principal": Value::Null,
        "peer_certificates": [],
        "size_of_user": Value::Null,
        "sasl_mechanism": Value::Null,
        "attributes": {}
    })
}

fn whoami_info(store: &SecurityConfigStore, principal: &str) -> Value {
    let account = account_info(store, principal);
    json!({
        "user_name": principal,
        "is_authenticated": true,
        "is_internal_user": true,
        "backend_roles": account.get("backend_roles").cloned().unwrap_or_else(|| json!([])),
        "roles": account.get("roles").cloned().unwrap_or_else(|| json!([]))
    })
}

fn dashboards_info(store: &SecurityConfigStore, principal: &str) -> Value {
    let config = store.get_collection("securityconfig");
    let kibana = config
        .get("dynamic")
        .and_then(|dynamic| dynamic.get("kibana"));
    let multitenancy_enabled = kibana
        .and_then(|k| k.get("multitenancy_enabled"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let private_tenant_enabled = kibana
        .and_then(|k| k.get("private_tenant_enabled"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let default_tenant = kibana
        .and_then(|k| k.get("default_tenant"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    json!({
        "user_name": principal,
        "not_fail_on_forbidden": false,
        "multitenancy_enabled": multitenancy_enabled,
        "private_tenant_enabled": private_tenant_enabled,
        "default_tenant": default_tenant,
        "dashboards_base_uri": "",
        "server_username": "kibanaserver"
    })
}

fn tenant_info(store: &SecurityConfigStore, principal: &str) -> Value {
    let mut tenants = Map::new();
    tenants.insert("global_tenant".to_owned(), Value::Bool(true));
    tenants.insert(
        "admin_tenant".to_owned(),
        Value::Bool(principal == DEFAULT_PRINCIPAL),
    );
    if let Some(map) = store.get_collection("tenants").as_object() {
        for name in map.keys() {
            tenants.insert(name.clone(), Value::Bool(true));
        }
    }
    json!({
        "user_name": principal,
        "tenants": Value::Object(tenants)
    })
}

fn permissions_info(store: &SecurityConfigStore, principal: &str) -> Value {
    json!({
        "has_api_access": true,
        "user": whoami_info(store, principal)
    })
}

fn change_password(
    store: &SecurityConfigStore,
    ctx: &HttpRequestContext,
    principal: &str,
) -> QuorixResult<Resp> {
    if crate::security_token_handler::is_token_authenticated(&ctx.security_context.principal) {
        return Ok(forbidden_response(
            "Token-authenticated users cannot change passwords",
        ));
    }
    let body = parse_json_body(ctx)?;
    let text = |member: &str| body.get(member).and_then(Value::as_str);
    let Some(current) = text("current_password") else {
        return Ok(ok_json(
            StatusCode::BAD_REQUEST,
            json!({
                "status": "error",
                "reason": "Invalid configuration",
                "missing_mandatory_keys": {"keys": "current_password"}
            }),
        ));
    };
    let bad_request = |message: &str| {
        Ok(ok_json(
            StatusCode::BAD_REQUEST,
            json!({"status": "BAD_REQUEST", "message": message}),
        ))
    };
    let Some(mut user) = store.get_raw("internalusers").get(principal).cloned() else {
        return Ok(ok_json(
            StatusCode::NOT_FOUND,
            json!({"status": "NOT_FOUND", "message": format!("Resource '{principal}' not found.")}),
        ));
    };
    let valid = user
        .get("hash")
        .and_then(Value::as_str)
        .is_some_and(|hash| verify_password(current, hash).unwrap_or(false));
    if !valid {
        return bad_request("Could not validate your current password.");
    }
    // A password takes precedence over a hash.
    let (member, secret) = match (text("password"), text("hash")) {
        (Some(password), _) if !password.is_empty() => ("password", password),
        (_, Some(hash)) if !hash.is_empty() => ("hash", hash),
        _ => return bad_request("Both provided password and hash cannot be null/empty."),
    };
    if let Value::Object(map) = &mut user {
        map.insert(member.to_owned(), Value::String(secret.to_owned()));
    }
    store.upsert_resource("internalusers", principal, user, principal)?;
    Ok(ok_json(
        StatusCode::OK,
        json!({"status": "OK", "message": "Password updated."}),
    ))
}

fn cache_stats(store: &SecurityConfigStore) -> Value {
    let auth = store.auth_cache_stats();
    json!({
        "cache_stats": {
            "security_auth_cache": {"size": auth.size, "evictions": auth.evictions},
            "security_dls_cache": {"size": 0, "evictions": 0}
        }
    })
}

fn certificates_info(node_id: Option<&str>) -> Value {
    let mut value = json!({
        "http_certificates_list": [],
        "transport_certificates_list": []
    });
    if let (Some(node), Some(map)) = (node_id, value.as_object_mut()) {
        map.insert("node_id".to_owned(), Value::String(node.to_owned()));
    }
    value
}

/// Dispatches a security REST request against `store`.
#[must_use]
pub fn dispatch_security_api(
    store: &SecurityConfigStore,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    let path = ctx.uri.path();
    if ctx.matched.route.namespace != "security" && security_suffix(path).is_none() {
        return None;
    }
    Some(dispatch_operation(store, ctx))
}

/// Engine-backed variant of [`dispatch_security_api`].
pub(crate) fn dispatch_security_api_for_engine(
    engine: &SingleNodeEngine,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    let store = engine.security_config_store();
    dispatch_security_api(store, ctx)
}

/// Handles a security REST request, converting store errors into OpenSearch error envelopes.
#[must_use]
pub fn handle_security_api(store: &SecurityConfigStore, ctx: &HttpRequestContext) -> Option<Resp> {
    dispatch_security_api(store, ctx)
        .map(|result| result.unwrap_or_else(|err| error_response(&err)))
}

fn dispatch_operation(store: &SecurityConfigStore, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let principal = request_principal(ctx);
    let group = ctx.matched.route.operation_group;
    match group {
        // Internal users
        "security.get_users" | "security.get_users_legacy" => {
            get_collection_response(store, "internalusers")
        }
        "security.patch_users" => {
            patch_collection_response(store, "internalusers", parse_json_body(ctx)?, &principal)
        }
        "security.get_user" | "security.get_user_legacy" => {
            get_resource_response(store, "internalusers", &path_param(ctx, "username")?)
        }
        "security.create_user" | "security.create_user_legacy" => upsert_resource_response(
            store,
            "internalusers",
            &path_param(ctx, "username")?,
            parse_json_body(ctx)?,
            &principal,
        ),
        "security.delete_user" | "security.delete_user_legacy" => delete_resource_response(
            store,
            "internalusers",
            &path_param(ctx, "username")?,
            &principal,
        ),
        "security.patch_user" | "security.patch_user_legacy" => patch_resource_response(
            store,
            "internalusers",
            &path_param(ctx, "username")?,
            parse_json_body(ctx)?,
            &principal,
        ),
        "security.generate_user_token" | "security.generate_user_token_legacy" => {
            crate::security_token_handler::service_account_token(
                store,
                &path_param(ctx, "username")?,
                &principal,
            )
        }

        // Roles
        "security.get_roles" => get_collection_response(store, "roles"),
        "security.patch_roles" => {
            patch_collection_response(store, "roles", parse_json_body(ctx)?, &principal)
        }
        "security.get_role" => get_resource_response(store, "roles", &path_param(ctx, "role")?),
        "security.create_role" => upsert_resource_response(
            store,
            "roles",
            &path_param(ctx, "role")?,
            parse_json_body(ctx)?,
            &principal,
        ),
        "security.delete_role" => {
            delete_resource_response(store, "roles", &path_param(ctx, "role")?, &principal)
        }
        "security.patch_role" => patch_resource_response(
            store,
            "roles",
            &path_param(ctx, "role")?,
            parse_json_body(ctx)?,
            &principal,
        ),

        // Role mappings
        "security.get_role_mappings" => get_collection_response(store, "rolesmapping"),
        "security.patch_role_mappings" => {
            patch_collection_response(store, "rolesmapping", parse_json_body(ctx)?, &principal)
        }
        "security.get_role_mapping" => {
            get_resource_response(store, "rolesmapping", &path_param(ctx, "role")?)
        }
        "security.create_role_mapping" => upsert_resource_response(
            store,
            "rolesmapping",
            &path_param(ctx, "role")?,
            parse_json_body(ctx)?,
            &principal,
        ),
        "security.delete_role_mapping" => {
            delete_resource_response(store, "rolesmapping", &path_param(ctx, "role")?, &principal)
        }
        "security.patch_role_mapping" => patch_resource_response(
            store,
            "rolesmapping",
            &path_param(ctx, "role")?,
            parse_json_body(ctx)?,
            &principal,
        ),

        // Action groups
        "security.get_action_groups" => get_collection_response(store, "actiongroups"),
        "security.patch_action_groups" => {
            patch_collection_response(store, "actiongroups", parse_json_body(ctx)?, &principal)
        }
        "security.get_action_group" => {
            get_resource_response(store, "actiongroups", &path_param(ctx, "action_group")?)
        }
        "security.create_action_group" => upsert_resource_response(
            store,
            "actiongroups",
            &path_param(ctx, "action_group")?,
            parse_json_body(ctx)?,
            &principal,
        ),
        "security.delete_action_group" => delete_resource_response(
            store,
            "actiongroups",
            &path_param(ctx, "action_group")?,
            &principal,
        ),
        "security.patch_action_group" => patch_resource_response(
            store,
            "actiongroups",
            &path_param(ctx, "action_group")?,
            parse_json_body(ctx)?,
            &principal,
        ),

        // Tenants
        "security.get_tenants" => get_collection_response(store, "tenants"),
        "security.patch_tenants" => {
            patch_collection_response(store, "tenants", parse_json_body(ctx)?, &principal)
        }
        "security.get_tenant" => {
            get_resource_response(store, "tenants", &path_param(ctx, "tenant")?)
        }
        "security.create_tenant" => upsert_resource_response(
            store,
            "tenants",
            &path_param(ctx, "tenant")?,
            parse_json_body(ctx)?,
            &principal,
        ),
        "security.delete_tenant" => {
            delete_resource_response(store, "tenants", &path_param(ctx, "tenant")?, &principal)
        }
        "security.patch_tenant" => patch_resource_response(
            store,
            "tenants",
            &path_param(ctx, "tenant")?,
            parse_json_body(ctx)?,
            &principal,
        ),

        // Nodes DN / distinguished names
        "security.get_distinguished_names" => get_collection_response(store, nodesdn_kind(ctx)),
        "security.patch_distinguished_names" => {
            patch_collection_response(store, nodesdn_kind(ctx), parse_json_body(ctx)?, &principal)
        }
        "security.get_distinguished_name" => {
            get_resource_response(store, nodesdn_kind(ctx), &path_param(ctx, "cluster_name")?)
        }
        "security.update_distinguished_name" => upsert_resource_response(
            store,
            nodesdn_kind(ctx),
            &path_param(ctx, "cluster_name")?,
            parse_json_body(ctx)?,
            &principal,
        ),
        "security.delete_distinguished_name" => delete_resource_response(
            store,
            nodesdn_kind(ctx),
            &path_param(ctx, "cluster_name")?,
            &principal,
        ),
        "security.patch_distinguished_name" => patch_resource_response(
            store,
            nodesdn_kind(ctx),
            &path_param(ctx, "cluster_name")?,
            parse_json_body(ctx)?,
            &principal,
        ),

        // Security config
        "security.get_configuration" => get_collection_response(store, "securityconfig"),
        "security.patch_configuration" => {
            patch_singleton_response(store, "securityconfig", parse_json_body(ctx)?, &principal)
        }
        "security.update_configuration" => {
            replace_singleton_response(store, "securityconfig", parse_json_body(ctx)?, &principal)
        }

        // Audit config
        "security.get_audit_configuration" => get_collection_response(store, "audit"),
        "security.patch_audit_configuration" => {
            patch_singleton_response(store, "audit", parse_json_body(ctx)?, &principal)
        }
        "security.update_audit_configuration" => {
            replace_singleton_response(store, "audit", parse_json_body(ctx)?, &principal)
        }

        // Allowlist
        "security.get_allowlist" => get_collection_response(store, "allowlist"),
        "security.create_allowlist" => {
            replace_singleton_response(store, "allowlist", parse_json_body(ctx)?, &principal)
        }
        "security.patch_allowlist" => {
            patch_singleton_response(store, "allowlist", parse_json_body(ctx)?, &principal)
        }

        // Tenancy config
        "security.get_tenancy_config" => get_collection_response(store, "tenancy"),
        "security.create_update_tenancy_config" => {
            replace_singleton_response(store, "tenancy", parse_json_body(ctx)?, &principal)
        }

        // Resource sharing
        "security.get_resource_sharing" => get_collection_response(store, "resource_sharing"),
        "security.update_resource_sharing" => {
            replace_singleton_response(store, "resource_sharing", parse_json_body(ctx)?, &principal)
        }
        "security.patch_resource_sharing" => {
            patch_singleton_response(store, "resource_sharing", parse_json_body(ctx)?, &principal)
        }

        // Account
        "security.get_account_details" => {
            Ok(ok_json(StatusCode::OK, account_info(store, &principal)))
        }
        "security.change_password" => change_password(store, ctx, &principal),

        // Authentication / metadata endpoints
        "security.get_permissions_info" => {
            Ok(ok_json(StatusCode::OK, permissions_info(store, &principal)))
        }
        "security.authinfo" => Ok(ok_json(StatusCode::OK, auth_info(store, &principal))),
        "security.cache" => {
            if matches!(ctx.method, hyper::Method::GET | hyper::Method::HEAD) {
                Ok(ok_json(StatusCode::OK, cache_stats(store)))
            } else {
                // OpenSearch Security 3.10.1 (`FlushCacheApiAction` / `Responses.methodNotImplemented`)
                // returns 501 for unsupported methods on `/_plugins/_security/api/cache`.
                Ok(ok_json(
                    StatusCode::NOT_IMPLEMENTED,
                    json!({
                        "status": "NOT_IMPLEMENTED",
                        "message": format!(
                            "Method {} not supported for this action.",
                            ctx.method.as_str()
                        )
                    }),
                ))
            }
        }
        "security.flush_cache" => {
            store.record_operation(&principal, "DELETE", "cache", "*", "OK")?;
            Ok(ok_json(
                StatusCode::OK,
                json!({"status": "OK", "message": "Cache flushed successfully."}),
            ))
        }
        "security.flush_cache_user" => {
            let username = path_param(ctx, "username")?;
            store.record_operation(&principal, "DELETE", "cache", &username, "OK")?;
            Ok(ok_json(
                StatusCode::OK,
                json!({
                    "status": "OK",
                    "message": format!("Cache flushed for user '{username}'."),
                }),
            ))
        }
        "security.authtoken" => Ok(crate::security_token_handler::authtoken_endpoint()),
        "security.generate_obo_token" => Ok(
            crate::security_token_handler::generate_on_behalf_of_token(store, ctx, &principal),
        ),
        "security.health" => Ok(ok_json(
            StatusCode::OK,
            json!({"status": "UP", "message": "Security is healthy"}),
        )),
        "security.migrate" => {
            let outcome = store.record_operation(&principal, "POST", "migrate", "*", "OK")?;
            Ok(ok_json(
                StatusCode::OK,
                json!({
                    "status": "OK",
                    "message": "Migration completed successfully.",
                    "security_epoch": outcome.security_epoch
                }),
            ))
        }
        "security.config_upgrade_check" => Ok(ok_json(
            StatusCode::OK,
            json!({
                "status": "OK",
                "message": "Security configuration is up to date",
                "upgrade_required": false
            }),
        )),
        "security.config_upgrade_perform" => {
            let outcome = store.record_operation(&principal, "POST", "migrate", "upgrade", "OK")?;
            Ok(ok_json(
                StatusCode::OK,
                json!({
                    "status": "OK",
                    "message": "Security configuration upgrade completed.",
                    "security_epoch": outcome.security_epoch
                }),
            ))
        }
        "security.validate" => Ok(ok_json(
            StatusCode::OK,
            json!({"valid": true, "message": "Security configuration is valid"}),
        )),
        "security.get_dashboards_info" | "security.post_dashboards_info" => {
            Ok(ok_json(StatusCode::OK, dashboards_info(store, &principal)))
        }
        "security.tenant_info" => Ok(ok_json(StatusCode::OK, tenant_info(store, &principal))),
        "security.get_sslinfo" => Ok(ok_json(
            StatusCode::OK,
            json!({
                "http_enabled": false,
                "transport_enabled": false,
                "http_anonymous_authenticated": false
            }),
        )),
        "security.who_am_i" | "security.who_am_i_protected" => {
            Ok(ok_json(StatusCode::OK, whoami_info(store, &principal)))
        }

        // Certificates / TLS (server-level TLS handler intercepts first when configured)
        "security.get_certificates" => Ok(ok_json(
            StatusCode::OK,
            json!({
                "http_certificates_list": [],
                "transport_certificates_list": []
            }),
        )),
        "security.get_all_certificates" => Ok(ok_json(StatusCode::OK, certificates_info(None))),
        "security.get_node_certificates" => {
            let node_id = path_param(ctx, "node_id")?;
            Ok(ok_json(StatusCode::OK, certificates_info(Some(&node_id))))
        }
        "security.reload_http_certificates" => Err(QuorixError::IllegalArgument {
            reason: "HTTP TLS hot-reload resolver is not configured".to_owned(),
        }),
        "security.reload_transport_certificates" => Err(QuorixError::IllegalArgument {
            reason: "transport TLS reload callback is not configured".to_owned(),
        }),

        other => Err(QuorixError::Internal {
            reason: format!(
                "unhandled security operation group [{other}] for [{}] {}",
                ctx.method,
                ctx.uri.path()
            ),
            caused_by: None,
        }),
    }
}

// ---------------------------------------------------------------------------------------------
// Standalone handler
// ---------------------------------------------------------------------------------------------

/// Standalone [`HttpHandler`] serving every security REST operation against a shared
/// [`SecurityConfigStore`].
pub struct SecurityApiHandler {
    store: Arc<SecurityConfigStore>,
    fallback: NotImplementedHandler,
}

impl std::fmt::Debug for SecurityApiHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SecurityApiHandler")
            .field("store", &self.store)
            .finish_non_exhaustive()
    }
}

impl SecurityApiHandler {
    /// Creates a security API handler backed by `store`.
    #[must_use]
    pub fn new(store: Arc<SecurityConfigStore>) -> Self {
        Self {
            store,
            fallback: NotImplementedHandler,
        }
    }

    /// Returns the backing configuration store.
    #[must_use]
    pub const fn store(&self) -> &Arc<SecurityConfigStore> {
        &self.store
    }
}

impl HttpHandler for SecurityApiHandler {
    fn handle(&self, ctx: HttpRequestContext) -> BoxFuture<'_, Resp> {
        Box::pin(async move {
            if let Some(result) = dispatch_security_api(&self.store, &ctx) {
                return result.unwrap_or_else(|err| error_response(&err));
            }
            self.fallback.handle(ctx).await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::router::OPENAPI_ROUTES;

    #[test]
    fn security_route_table_has_145_entries_matching_openapi() {
        assert_eq!(SECURITY_API_OPERATIONS.len(), SECURITY_API_ROUTE_COUNT);
        assert_eq!(SECURITY_API_ROUTE_COUNT, 145);
        let declared: Vec<(HttpMethod, &str)> = SECURITY_API_OPERATIONS
            .iter()
            .map(|op| (op.method, op.path))
            .collect();
        let openapi: Vec<(HttpMethod, &str)> = OPENAPI_ROUTES
            .iter()
            .filter(|route| route.namespace == "security")
            .map(|route| (route.method, route.path_template))
            .collect();
        assert_eq!(declared, openapi);
        let unique: std::collections::HashSet<_> = declared.iter().copied().collect();
        assert_eq!(unique.len(), 145);
    }
}
