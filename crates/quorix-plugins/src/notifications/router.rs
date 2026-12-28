//! All 10 OpenSearch 3.10.1 Notifications REST operations exposed through `PluginRouter`.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::{BoxFuture, OpenSearchErrorEnvelope, QuorixError, SecurityContext};

use super::config::{NotificationConfigStore, NotificationConfigType};
use super::delivery::{DeliveryOutcome, NotificationDispatcher, NotificationMessage};
use super::json::{NotifyJson, parse_json_body};
use crate::router::{
    OPENSEARCH_COMPAT_VERSION, PluginKind, PluginMetadata, PluginRequest, PluginResponse,
    PluginRoute, PluginRouter,
};

/// Exact `(METHOD, PATH)` table of all 10 OpenSearch 3.10.1 Notifications endpoints.
pub const NOTIFICATIONS_API_OPERATIONS: &[(&str, &str)] = &[
    ("GET", "/_plugins/_notifications/channels"),
    ("GET", "/_plugins/_notifications/configs"),
    ("POST", "/_plugins/_notifications/configs"),
    ("DELETE", "/_plugins/_notifications/configs"),
    ("GET", "/_plugins/_notifications/configs/{config_id}"),
    ("PUT", "/_plugins/_notifications/configs/{config_id}"),
    ("DELETE", "/_plugins/_notifications/configs/{config_id}"),
    ("GET", "/_plugins/_notifications/feature/test/{config_id}"),
    ("POST", "/_plugins/_notifications/feature/test/{config_id}"),
    ("GET", "/_plugins/_notifications/features"),
];

fn operation_id(method: &str, path: &str) -> String {
    let mut normalized = String::with_capacity(path.len());
    for ch in path.chars() {
        match ch {
            '{' | '}' => {}
            '/' => normalized.push('.'),
            other => normalized.push(other),
        }
    }
    let trimmed = normalized.trim_matches('.');
    format!("notifications.{}.{}", method.to_ascii_lowercase(), trimmed)
}

/// Compiled-in Notifications [`PluginRouter`] implementation.
pub struct NotificationsPluginRouter {
    store: Arc<NotificationConfigStore>,
    dispatcher: Arc<NotificationDispatcher>,
}

impl std::fmt::Debug for NotificationsPluginRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NotificationsPluginRouter")
            .field("routes", &NOTIFICATIONS_API_OPERATIONS.len())
            .field("store", &self.store)
            .field("dispatcher", &self.dispatcher)
            .finish()
    }
}

impl Default for NotificationsPluginRouter {
    fn default() -> Self {
        let store = Arc::new(NotificationConfigStore::default());
        let dispatcher = Arc::new(NotificationDispatcher::new(
            Arc::clone(&store),
            super::delivery::DispatcherConfig::default(),
        ));
        Self::new(store, dispatcher)
    }
}

impl NotificationsPluginRouter {
    /// Creates a Notifications router backed by `store` and `dispatcher`.
    #[must_use]
    pub fn new(
        store: Arc<NotificationConfigStore>,
        dispatcher: Arc<NotificationDispatcher>,
    ) -> Self {
        Self { store, dispatcher }
    }

    /// Returns the underlying config store.
    #[must_use]
    pub fn store(&self) -> Arc<NotificationConfigStore> {
        Arc::clone(&self.store)
    }

    /// Returns the underlying delivery dispatcher.
    #[must_use]
    pub fn dispatcher(&self) -> Arc<NotificationDispatcher> {
        Arc::clone(&self.dispatcher)
    }
}

impl PluginRouter for NotificationsPluginRouter {
    fn metadata(&self) -> PluginMetadata {
        PluginMetadata {
            name: "notifications".to_owned(),
            component: "opensearch-notifications".to_owned(),
            version: OPENSEARCH_COMPAT_VERSION.to_owned(),
            description: "OpenSearch Notifications plugin".to_owned(),
            kind: PluginKind::CompiledIn,
            feature_flag: Some("plugin-alerting".to_owned()),
            namespaces: vec!["/_plugins/_notifications".to_owned()],
            classname: "org.opensearch.notifications.NotificationPlugin".to_owned(),
            extended_plugins: Vec::new(),
            has_native_controller: false,
        }
    }

    fn export_state(&self) -> Option<String> {
        self.store.export_state().ok()
    }

    fn import_state(&self, state: &str) -> Result<(), QuorixError> {
        self.store.import_state(state)
    }

    fn routes(&self) -> Vec<PluginRoute> {
        NOTIFICATIONS_API_OPERATIONS
            .iter()
            .map(|(method, path)| PluginRoute::new(*method, *path, operation_id(method, path)))
            .collect()
    }

    fn mutates_request(&self, req: &PluginRequest) -> bool {
        !matches!(req.method.as_str(), "GET" | "HEAD" | "OPTIONS")
            && !req.path.contains("/feature/test/")
    }

    fn handle<'a>(
        &'a self,
        req: PluginRequest,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, Result<PluginResponse, QuorixError>> {
        Box::pin(async move { Ok(self.dispatch_request(req, sec)) })
    }
}

impl NotificationsPluginRouter {
    fn dispatch_request(&self, req: PluginRequest, sec: &SecurityContext) -> PluginResponse {
        let method = req.method.to_ascii_uppercase();
        let path = req.path.trim_end_matches('/').to_owned();
        let read_only =
            matches!(method.as_str(), "GET" | "HEAD") && !path.contains("/feature/test/");
        if let Err(reason) = authorize(sec, read_only) {
            return error_response(403, "security_exception", &reason);
        }

        let op = match parse_operation(&method, &path, &req.path_params) {
            Ok(op) => op,
            Err(resp) => return resp,
        };
        match op {
            NotifyOp::ListChannels => self.handle_list_channels(),
            NotifyOp::ListFeatures => self.handle_list_features(),
            NotifyOp::ListConfigs => self.handle_list_configs(&req),
            NotifyOp::CreateConfig => self.handle_create_config(&req),
            NotifyOp::DeleteConfigs => self.handle_delete_configs(&req),
            NotifyOp::GetConfig(id) => self.handle_get_config(&id),
            NotifyOp::UpdateConfig(id) => self.handle_update_config(&id, &req),
            NotifyOp::DeleteConfig(id) => self.handle_delete_config(&id),
            NotifyOp::SendTest(id) => self.handle_send_test(&id, &req),
        }
    }

    fn handle_list_channels(&self) -> PluginResponse {
        let configs = self.store.list(None);
        let mut list = Vec::new();
        for cfg in &configs {
            let mut item = NotifyJson::object();
            item.insert("config_id", NotifyJson::string(&cfg.config_id));
            item.insert("name", NotifyJson::string(&cfg.name));
            item.insert("description", NotifyJson::string(&cfg.description));
            item.insert(
                "config_type",
                NotifyJson::string(cfg.config_type().as_str()),
            );
            item.insert("is_enabled", NotifyJson::Bool(cfg.is_enabled));
            list.push(item);
        }
        let mut body = NotifyJson::object();
        body.insert("start_index", NotifyJson::u64(0));
        body.insert("total_hits", NotifyJson::u64(list.len() as u64));
        body.insert("total_hit_relation", NotifyJson::string("eq"));
        body.insert("channel_list", NotifyJson::Array(list));
        json_response(200, &body)
    }

    fn handle_list_features(&self) -> PluginResponse {
        let allowed_config_types = [
            NotificationConfigType::Slack,
            NotificationConfigType::Chime,
            NotificationConfigType::MicrosoftTeams,
            NotificationConfigType::Webhook,
            NotificationConfigType::Email,
            NotificationConfigType::Sns,
            NotificationConfigType::SesAccount,
            NotificationConfigType::SmtpAccount,
            NotificationConfigType::EmailGroup,
        ];
        let mut features = NotifyJson::object();
        features.insert("tooltip_support", NotifyJson::string("true"));
        let mut body = NotifyJson::object();
        body.insert(
            "allowed_config_type_list",
            NotifyJson::Array(
                allowed_config_types
                    .iter()
                    .map(|t| NotifyJson::string(t.as_str()))
                    .collect(),
            ),
        );
        body.insert("plugin_features", features);
        json_response(200, &body)
    }

    fn handle_list_configs(&self, req: &PluginRequest) -> PluginResponse {
        let type_filter = req.query.get("config_type").map(String::as_str);
        let configs = self.store.list(type_filter);
        let mut body = NotifyJson::object();
        body.insert("start_index", NotifyJson::u64(0));
        body.insert("total_hits", NotifyJson::u64(configs.len() as u64));
        body.insert("total_hit_relation", NotifyJson::string("eq"));
        body.insert(
            "config_list",
            NotifyJson::Array(configs.iter().map(|c| c.to_redacted_json()).collect()),
        );
        json_response(200, &body)
    }

    fn handle_create_config(&self, req: &PluginRequest) -> PluginResponse {
        let json = match parse_json_body(&req.body) {
            Ok(v) => v,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        match self.store.create_from_json(&json) {
            Ok(cfg) => {
                let mut body = NotifyJson::object();
                body.insert("config_id", NotifyJson::string(&cfg.config_id));
                json_response(200, &body)
            }
            Err(err) => quorix_error(&err),
        }
    }

    fn handle_delete_configs(&self, req: &PluginRequest) -> PluginResponse {
        let Some(raw_ids) = req.query.get("config_id_list") else {
            return error_response(
                400,
                "illegal_argument_exception",
                "query parameter [config_id_list] is required",
            );
        };
        let ids: Vec<String> = raw_ids
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        if ids.is_empty() {
            return error_response(
                400,
                "illegal_argument_exception",
                "query parameter [config_id_list] must not be empty",
            );
        }
        let (deleted, missing) = self.store.delete_many(&ids);
        let mut status_map = NotifyJson::object();
        for id in &deleted {
            status_map.insert(id, NotifyJson::string("OK"));
        }
        for id in &missing {
            status_map.insert(id, NotifyJson::string("NOT_FOUND"));
        }
        let mut body = NotifyJson::object();
        body.insert("delete_response_list", status_map);
        json_response(200, &body)
    }

    fn handle_get_config(&self, config_id: &str) -> PluginResponse {
        match self.store.get(config_id) {
            Some(cfg) => {
                let mut body = NotifyJson::object();
                body.insert("start_index", NotifyJson::u64(0));
                body.insert("total_hits", NotifyJson::u64(1));
                body.insert("total_hit_relation", NotifyJson::string("eq"));
                body.insert(
                    "config_list",
                    NotifyJson::Array(vec![cfg.to_redacted_json()]),
                );
                json_response(200, &body)
            }
            None => error_response(
                404,
                "status_exception",
                &format!("NotificationConfig {config_id} not found"),
            ),
        }
    }

    fn handle_update_config(&self, config_id: &str, req: &PluginRequest) -> PluginResponse {
        let json = match parse_json_body(&req.body) {
            Ok(v) => v,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        match self.store.update_from_json(config_id, &json) {
            Ok(cfg) => {
                let mut body = NotifyJson::object();
                body.insert("config_id", NotifyJson::string(&cfg.config_id));
                json_response(200, &body)
            }
            Err(err) => quorix_error(&err),
        }
    }

    fn handle_delete_config(&self, config_id: &str) -> PluginResponse {
        match self.store.delete(config_id) {
            Ok(cfg) => {
                let mut status_map = NotifyJson::object();
                status_map.insert(&cfg.config_id, NotifyJson::string("OK"));
                let mut body = NotifyJson::object();
                body.insert("delete_response_list", status_map);
                json_response(200, &body)
            }
            Err(QuorixError::ResourceNotFound { .. }) => error_response(
                404,
                "status_exception",
                &format!("NotificationConfig {config_id} not found"),
            ),
            Err(err) => quorix_error(&err),
        }
    }

    fn handle_send_test(&self, config_id: &str, req: &PluginRequest) -> PluginResponse {
        let json = match parse_json_body(&req.body) {
            Ok(v) => v,
            Err(_) => NotifyJson::object(),
        };
        let title = json
            .get_str("title")
            .unwrap_or("Quorix Test Notification")
            .to_owned();
        let message_text = json
            .get_str("message")
            .unwrap_or("Test message from Quorix Notifications plugin.")
            .to_owned();
        let mut msg = NotificationMessage::new(title, message_text);
        if let Some(key) = json.get_str("idempotency_key") {
            msg = msg.with_idempotency_key(key);
        }

        match self.dispatcher.deliver_now(config_id, &msg) {
            DeliveryOutcome::Delivered {
                status_code,
                attempts,
                idempotency_key,
            } => {
                let mut body = NotifyJson::object();
                body.insert("event_status_list", {
                    let mut entry = NotifyJson::object();
                    entry.insert("config_id", NotifyJson::string(config_id));
                    entry.insert("delivery_status", {
                        let mut ds = NotifyJson::object();
                        ds.insert("status_code", NotifyJson::u64(u64::from(status_code)));
                        ds.insert("status_text", NotifyJson::string("OK"));
                        ds
                    });
                    entry.insert("attempts", NotifyJson::u64(u64::from(attempts)));
                    entry.insert("idempotency_key", NotifyJson::string(idempotency_key));
                    NotifyJson::Array(vec![entry])
                });
                json_response(200, &body)
            }
            DeliveryOutcome::DeadLettered(dlq) => {
                if self.store.get(config_id).is_none() {
                    return error_response(404, "resource_not_found_exception", &dlq.last_error);
                }
                let mut body = NotifyJson::object();
                body.insert("config_id", NotifyJson::string(dlq.config_id));
                body.insert("idempotency_key", NotifyJson::string(dlq.idempotency_key));
                body.insert("attempts", NotifyJson::u64(u64::from(dlq.attempts)));
                body.insert("last_error", NotifyJson::string(dlq.last_error));
                json_response(502, &body)
            }
        }
    }
}

enum NotifyOp {
    ListChannels,
    ListFeatures,
    ListConfigs,
    CreateConfig,
    DeleteConfigs,
    GetConfig(String),
    UpdateConfig(String),
    DeleteConfig(String),
    SendTest(String),
}

fn parse_operation(
    method: &str,
    path: &str,
    path_params: &std::collections::BTreeMap<String, String>,
) -> Result<NotifyOp, PluginResponse> {
    let suffix = path
        .strip_prefix("/_plugins/_notifications")
        .ok_or_else(|| {
            error_response(
                404,
                "resource_not_found_exception",
                "unknown Notifications path",
            )
        })?;
    let segments: Vec<&str> = suffix
        .trim_matches('/')
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();
    let param = |name: &str, fallback_idx: usize| -> String {
        path_params
            .get(name)
            .cloned()
            .or_else(|| segments.get(fallback_idx).map(|s| (*s).to_owned()))
            .unwrap_or_default()
    };

    match (method, segments.as_slice()) {
        ("GET", ["channels"]) => Ok(NotifyOp::ListChannels),
        ("GET", ["features"]) => Ok(NotifyOp::ListFeatures),
        ("GET", ["configs"]) => Ok(NotifyOp::ListConfigs),
        ("POST", ["configs"]) => Ok(NotifyOp::CreateConfig),
        ("DELETE", ["configs"]) => Ok(NotifyOp::DeleteConfigs),
        ("GET", ["configs", _]) => Ok(NotifyOp::GetConfig(param("config_id", 1))),
        ("PUT", ["configs", _]) => Ok(NotifyOp::UpdateConfig(param("config_id", 1))),
        ("DELETE", ["configs", _]) => Ok(NotifyOp::DeleteConfig(param("config_id", 1))),
        ("GET" | "POST", ["feature", "test", _]) => Ok(NotifyOp::SendTest(param("config_id", 2))),
        _ => Err(error_response(
            404,
            "resource_not_found_exception",
            &format!("unsupported Notifications operation {method} {path}"),
        )),
    }
}

fn authorize(sec: &SecurityContext, read_only: bool) -> Result<(), String> {
    if sec.principal.username.is_empty()
        && sec.principal.roles.is_empty()
        && sec.principal.backend_roles.is_empty()
        && sec.is_unrestricted()
    {
        return Ok(());
    }
    let mut roles: Vec<String> = sec
        .principal
        .roles
        .iter()
        .chain(sec.principal.backend_roles.iter())
        .map(|r| r.to_ascii_lowercase())
        .collect();
    if roles.is_empty() && sec.is_unrestricted() && sec.principal.username.is_empty() {
        return Ok(());
    }
    let admin = [
        "all_access",
        "admin",
        "security_manager",
        "notifications_admin",
        "notifications_full_access",
        "alerting_full_access",
        "cluster_manager",
    ];
    if roles.iter().any(|r| admin.contains(&r.as_str())) {
        return Ok(());
    }
    if read_only {
        let readers = [
            "read",
            "viewer",
            "notifications_read",
            "notifications_read_access",
            "readonly",
            "read_only",
        ];
        if roles.iter().any(|r| readers.contains(&r.as_str())) {
            return Ok(());
        }
    }
    roles.sort();
    Err(format!(
        "principal [{}] is not authorized for Notifications operations with roles {:?}",
        sec.principal.username, roles
    ))
}

fn json_response(status: u16, value: &NotifyJson) -> PluginResponse {
    PluginResponse::json(status, value.to_json_string().into_bytes())
}

fn error_response(status: u16, kind: &str, reason: &str) -> PluginResponse {
    let mut root_item = NotifyJson::object();
    root_item.insert("type", NotifyJson::string(kind));
    root_item.insert("reason", NotifyJson::string(reason));
    let mut err = NotifyJson::object();
    err.insert("root_cause", NotifyJson::Array(vec![root_item]));
    err.insert("type", NotifyJson::string(kind));
    err.insert("reason", NotifyJson::string(reason));
    let mut body = NotifyJson::object();
    body.insert("error", err);
    body.insert("status", NotifyJson::u64(u64::from(status)));
    json_response(status, &body)
}

fn quorix_error(err: &QuorixError) -> PluginResponse {
    let envelope = OpenSearchErrorEnvelope::from(err);
    match envelope.to_json_string() {
        Ok(body) => PluginResponse::json(envelope.status, body.into_bytes()),
        Err(_) => error_response(envelope.status, err.error_type(), &format!("{err}")),
    }
}
