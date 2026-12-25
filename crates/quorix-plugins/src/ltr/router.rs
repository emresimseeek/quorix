//! All 47 OpenSearch 3.10.1 Learning to Rank (LTR) REST operations exposed through `PluginRouter`.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::{BoxFuture, QuorixError, SecurityContext};

use super::json::{LtrJson, parse_json_body};
use super::models::{FeatureNorm, ModelType, parse_feature_normalizers};
use super::store::{DEFAULT_STORE_NAME, FeatureDef, FeatureSetDef, LtrEngine, store_index_name};
use crate::router::{
    OPENSEARCH_COMPAT_VERSION, PluginKind, PluginMetadata, PluginRequest, PluginResponse,
    PluginRoute, PluginRouter,
};

/// Exact `(METHOD, PATH)` table of all 47 OpenSearch 3.10.1 Learning to Rank endpoints.
pub const LTR_API_OPERATIONS: &[(&str, &str)] = &[
    // Default store lifecycle & cache (5)
    ("GET", "/_ltr"),
    ("PUT", "/_ltr"),
    ("DELETE", "/_ltr"),
    ("GET", "/_ltr/_cachestats"),
    ("POST", "/_ltr/_clearcache"),
    // Default store features (5)
    ("GET", "/_ltr/_feature"),
    ("GET", "/_ltr/_feature/{id}"),
    ("POST", "/_ltr/_feature/{id}"),
    ("PUT", "/_ltr/_feature/{id}"),
    ("DELETE", "/_ltr/_feature/{id}"),
    // Default store feature sets & helpers (8)
    ("GET", "/_ltr/_featureset"),
    ("GET", "/_ltr/_featureset/{id}"),
    ("POST", "/_ltr/_featureset/{id}"),
    ("PUT", "/_ltr/_featureset/{id}"),
    ("DELETE", "/_ltr/_featureset/{id}"),
    ("POST", "/_ltr/_featureset/{name}/_addfeatures"),
    ("POST", "/_ltr/_featureset/{name}/_addfeatures/{query}"),
    ("POST", "/_ltr/_featureset/{name}/_createmodel"),
    // Default store models (4)
    ("GET", "/_ltr/_model"),
    ("GET", "/_ltr/_model/{id}"),
    ("PUT", "/_ltr/_model/{id}"),
    ("DELETE", "/_ltr/_model/{id}"),
    // Named store lifecycle & cache (4)
    ("GET", "/_ltr/{store}"),
    ("PUT", "/_ltr/{store}"),
    ("DELETE", "/_ltr/{store}"),
    ("POST", "/_ltr/{store}/_clearcache"),
    // Named store features (5)
    ("GET", "/_ltr/{store}/_feature"),
    ("GET", "/_ltr/{store}/_feature/{id}"),
    ("POST", "/_ltr/{store}/_feature/{id}"),
    ("PUT", "/_ltr/{store}/_feature/{id}"),
    ("DELETE", "/_ltr/{store}/_feature/{id}"),
    // Named store feature sets & helpers (8)
    ("GET", "/_ltr/{store}/_featureset"),
    ("GET", "/_ltr/{store}/_featureset/{id}"),
    ("POST", "/_ltr/{store}/_featureset/{id}"),
    ("PUT", "/_ltr/{store}/_featureset/{id}"),
    ("DELETE", "/_ltr/{store}/_featureset/{id}"),
    ("POST", "/_ltr/{store}/_featureset/{name}/_addfeatures"),
    (
        "POST",
        "/_ltr/{store}/_featureset/{name}/_addfeatures/{query}",
    ),
    ("POST", "/_ltr/{store}/_featureset/{name}/_createmodel"),
    // Named store models (4)
    ("GET", "/_ltr/{store}/_model"),
    ("GET", "/_ltr/{store}/_model/{id}"),
    ("PUT", "/_ltr/{store}/_model/{id}"),
    ("DELETE", "/_ltr/{store}/_model/{id}"),
    // Cluster / node stats (4)
    ("GET", "/_plugins/_ltr/stats"),
    ("GET", "/_plugins/_ltr/stats/{stat}"),
    ("GET", "/_plugins/_ltr/{node_id}/stats"),
    ("GET", "/_plugins/_ltr/{node_id}/stats/{stat}"),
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
    format!(
        "ltr.{}.{}",
        method.to_ascii_lowercase(),
        normalized.trim_matches('.')
    )
}

/// Compiled-in Learning to Rank [`PluginRouter`] implementation.
pub struct LtrPluginRouter {
    engine: Arc<LtrEngine>,
}

impl std::fmt::Debug for LtrPluginRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LtrPluginRouter")
            .field("routes", &LTR_API_OPERATIONS.len())
            .field("engine", &self.engine)
            .finish()
    }
}

impl Default for LtrPluginRouter {
    fn default() -> Self {
        Self::new(Arc::new(LtrEngine::new_in_memory()))
    }
}

impl LtrPluginRouter {
    /// Creates an LTR router backed by `engine`.
    #[must_use]
    pub fn new(engine: Arc<LtrEngine>) -> Self {
        Self { engine }
    }

    /// Returns the underlying [`LtrEngine`].
    #[must_use]
    pub fn engine(&self) -> Arc<LtrEngine> {
        Arc::clone(&self.engine)
    }
}

impl PluginRouter for LtrPluginRouter {
    fn metadata(&self) -> PluginMetadata {
        PluginMetadata {
            name: "ltr".to_owned(),
            component: "opensearch-ltr".to_owned(),
            version: OPENSEARCH_COMPAT_VERSION.to_owned(),
            description: "OpenSearch Learning to Rank plugin".to_owned(),
            kind: PluginKind::CompiledIn,
            feature_flag: Some("plugin-ltr".to_owned()),
            namespaces: vec!["/_ltr".to_owned(), "/_plugins/_ltr".to_owned()],
            classname: "org.opensearch.ltr.OpenSearchLearningToRankPlugin".to_owned(),
            extended_plugins: Vec::new(),
            has_native_controller: false,
        }
    }

    fn export_state(&self) -> Option<String> {
        Some(self.engine.export_state())
    }

    fn import_state(&self, state: &str) -> Result<(), QuorixError> {
        self.engine
            .import_state(state)
            .map_err(|reason| QuorixError::IllegalArgument { reason })
    }

    fn routes(&self) -> Vec<PluginRoute> {
        LTR_API_OPERATIONS
            .iter()
            .map(|(method, path)| PluginRoute::new(*method, *path, operation_id(method, path)))
            .collect()
    }

    fn handle<'a>(
        &'a self,
        req: PluginRequest,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, Result<PluginResponse, QuorixError>> {
        Box::pin(async move { Ok(self.dispatch_request(req, sec)) })
    }
}

impl LtrPluginRouter {
    fn dispatch_request(&self, req: PluginRequest, sec: &SecurityContext) -> PluginResponse {
        let method = req.method.to_ascii_uppercase();
        let path = req.path.trim_end_matches('/');
        let read_only = matches!(method.as_str(), "GET" | "HEAD");
        if let Err(reason) = authorize(sec, read_only) {
            return error_response(403, "security_exception", &reason);
        }

        let op = match parse_operation(&method, path) {
            Ok(op) => op,
            Err(resp) => return resp,
        };

        match op {
            LtrOp::ListStores => self.handle_list_stores(),
            LtrOp::CreateStore(store) => self.handle_create_store(&store),
            LtrOp::GetStore(store) => self.handle_get_store(&store),
            LtrOp::DeleteStore(store) => self.handle_delete_store(&store),
            LtrOp::CacheStats => json_response(200, &self.engine.cache_stats().to_json()),
            LtrOp::ClearCache(store) => self.handle_clear_cache(store.as_deref()),
            LtrOp::ListFeatures(store) => self.handle_list_features(&store, &req),
            LtrOp::GetFeature(store, id) => self.handle_get_feature(&store, &id),
            LtrOp::PutFeature(store, id) => self.handle_put_feature(&store, &id, &req, false),
            LtrOp::UpdateFeature(store, id) => self.handle_put_feature(&store, &id, &req, true),
            LtrOp::DeleteFeature(store, id) => self.handle_delete_feature(&store, &id),
            LtrOp::ListFeatureSets(store) => self.handle_list_featuresets(&store, &req),
            LtrOp::GetFeatureSet(store, id) => self.handle_get_featureset(&store, &id),
            LtrOp::PutFeatureSet(store, id) => self.handle_put_featureset(&store, &id, &req, false),
            LtrOp::UpdateFeatureSet(store, id) => {
                self.handle_put_featureset(&store, &id, &req, true)
            }
            LtrOp::DeleteFeatureSet(store, id) => self.handle_delete_featureset(&store, &id),
            LtrOp::AddFeatures(store, name) => self.handle_add_features(&store, &name, &req),
            LtrOp::AddFeaturesByQuery(store, name, query) => {
                self.handle_add_features_by_query(&store, &name, &query)
            }
            LtrOp::CreateModelFromSet(store, name) => {
                self.handle_create_model_from_set(&store, &name, &req)
            }
            LtrOp::ListModels(store) => self.handle_list_models(&store, &req),
            LtrOp::GetModel(store, id) => self.handle_get_model(&store, &id),
            LtrOp::PutModel(store, id) => self.handle_put_model(&store, &id, &req),
            LtrOp::DeleteModel(store, id) => self.handle_delete_model(&store, &id),
            LtrOp::Stats(node_id, stat) => self.handle_stats(node_id.as_deref(), stat.as_deref()),
        }
    }

    fn handle_list_stores(&self) -> PluginResponse {
        let mut resp = LtrJson::object();
        resp.insert("stores", LtrJson::Array(self.engine.list_stores()));
        json_response(200, &resp)
    }

    fn handle_create_store(&self, store: &str) -> PluginResponse {
        let created = self.engine.create_store(store);
        let mut resp = LtrJson::object();
        resp.insert("acknowledged", LtrJson::Bool(true));
        resp.insert("store", LtrJson::string(store));
        resp.insert("index", LtrJson::string(store_index_name(store)));
        resp.insert("created", LtrJson::Bool(created));
        json_response(200, &resp)
    }

    fn handle_get_store(&self, store: &str) -> PluginResponse {
        match self.engine.get_store(store) {
            Some(info) => json_response(200, &info),
            None => error_response(
                404,
                "resource_not_found_exception",
                &format!("LTR store '{store}' not found"),
            ),
        }
    }

    fn handle_delete_store(&self, store: &str) -> PluginResponse {
        match self.engine.delete_store(store) {
            Ok(()) => {
                let mut resp = LtrJson::object();
                resp.insert("acknowledged", LtrJson::Bool(true));
                resp.insert("store", LtrJson::string(store));
                json_response(200, &resp)
            }
            Err(e) => error_response(404, "resource_not_found_exception", &e),
        }
    }

    fn handle_clear_cache(&self, store: Option<&str>) -> PluginResponse {
        let evicted = self.engine.clear_cache(store);
        let mut resp = LtrJson::object();
        resp.insert("acknowledged", LtrJson::Bool(true));
        resp.insert("cleared_entries", LtrJson::u64(evicted as u64));
        json_response(200, &resp)
    }

    fn handle_list_features(&self, store: &str, req: &PluginRequest) -> PluginResponse {
        let prefix = req.query.get("prefix").map(String::as_str);
        let features = self.engine.list_features(store, prefix);
        let hits: Vec<LtrJson> = features
            .iter()
            .map(|f| {
                let mut hit = LtrJson::object();
                hit.insert("_id", LtrJson::string(format!("feature-{}", f.name)));
                hit.insert("_source", f.to_json());
                hit
            })
            .collect();
        hits_response(hits)
    }

    fn handle_get_feature(&self, store: &str, id: &str) -> PluginResponse {
        match self.engine.get_feature(store, id) {
            Some(f) => {
                let mut resp = LtrJson::object();
                resp.insert("_id", LtrJson::string(id));
                resp.insert("found", LtrJson::Bool(true));
                resp.insert("_source", f.to_json());
                json_response(200, &resp)
            }
            None => error_response(
                404,
                "resource_not_found_exception",
                &format!("feature '{id}' not found in store '{store}'"),
            ),
        }
    }

    fn handle_put_feature(
        &self,
        store: &str,
        id: &str,
        req: &PluginRequest,
        is_update: bool,
    ) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        let def = match FeatureDef::from_json(&body, Some(id)) {
            Ok(d) => d,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        match self.engine.put_feature(store, def) {
            Ok(saved) => {
                let status = if is_update { 200 } else { 201 };
                let mut resp = LtrJson::object();
                resp.insert("_id", LtrJson::string(&saved.name));
                resp.insert(
                    "result",
                    LtrJson::string(if is_update { "updated" } else { "created" }),
                );
                resp.insert("_source", saved.to_json());
                json_response(status, &resp)
            }
            Err(e) => error_response(404, "resource_not_found_exception", &e),
        }
    }

    fn handle_delete_feature(&self, store: &str, id: &str) -> PluginResponse {
        match self.engine.delete_feature(store, id) {
            Ok(removed) => {
                let mut resp = LtrJson::object();
                resp.insert("_id", LtrJson::string(removed.name));
                resp.insert("result", LtrJson::string("deleted"));
                json_response(200, &resp)
            }
            Err(e) => error_response(404, "resource_not_found_exception", &e),
        }
    }

    fn handle_list_featuresets(&self, store: &str, req: &PluginRequest) -> PluginResponse {
        let prefix = req.query.get("prefix").map(String::as_str);
        let sets = self.engine.list_featuresets(store, prefix);
        let hits: Vec<LtrJson> = sets
            .iter()
            .map(|fs| {
                let mut hit = LtrJson::object();
                hit.insert("_id", LtrJson::string(format!("featureset-{}", fs.name)));
                hit.insert("_source", fs.to_json());
                hit
            })
            .collect();
        hits_response(hits)
    }

    fn handle_get_featureset(&self, store: &str, id: &str) -> PluginResponse {
        match self.engine.get_featureset(store, id) {
            Some(fs) => {
                let mut resp = LtrJson::object();
                resp.insert("_id", LtrJson::string(id));
                resp.insert("found", LtrJson::Bool(true));
                resp.insert("_source", fs.to_json());
                json_response(200, &resp)
            }
            None => error_response(
                404,
                "resource_not_found_exception",
                &format!("featureset '{id}' not found in store '{store}'"),
            ),
        }
    }

    fn handle_put_featureset(
        &self,
        store: &str,
        id: &str,
        req: &PluginRequest,
        is_update: bool,
    ) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        let def = match FeatureSetDef::from_json(&body, Some(id)) {
            Ok(d) => d,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        match self.engine.put_featureset(store, def) {
            Ok(saved) => {
                let status = if is_update { 200 } else { 201 };
                let mut resp = LtrJson::object();
                resp.insert("_id", LtrJson::string(&saved.name));
                resp.insert(
                    "result",
                    LtrJson::string(if is_update { "updated" } else { "created" }),
                );
                resp.insert("_source", saved.to_json());
                json_response(status, &resp)
            }
            Err(e) => error_response(404, "resource_not_found_exception", &e),
        }
    }

    fn handle_delete_featureset(&self, store: &str, id: &str) -> PluginResponse {
        match self.engine.delete_featureset(store, id) {
            Ok(removed) => {
                let mut resp = LtrJson::object();
                resp.insert("_id", LtrJson::string(removed.name));
                resp.insert("result", LtrJson::string("deleted"));
                json_response(200, &resp)
            }
            Err(e) => error_response(404, "resource_not_found_exception", &e),
        }
    }

    fn handle_add_features(&self, store: &str, name: &str, req: &PluginRequest) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        let arr = match body.get("features").and_then(LtrJson::as_array) {
            Some(a) => a,
            None => {
                return error_response(
                    400,
                    "parsing_exception",
                    "_addfeatures requires a 'features' array",
                );
            }
        };
        let mut features = Vec::with_capacity(arr.len());
        for item in arr {
            match FeatureDef::from_json(item, None) {
                Ok(f) => features.push(f),
                Err(e) => return error_response(400, "parsing_exception", &e),
            }
        }
        match self.engine.add_features_to_set(store, name, features) {
            Ok(updated) => json_response(200, &updated.to_json()),
            Err(e) => error_response(404, "resource_not_found_exception", &e),
        }
    }

    fn handle_add_features_by_query(&self, store: &str, name: &str, query: &str) -> PluginResponse {
        match self.engine.add_features_by_query(store, name, query) {
            Ok(updated) => json_response(200, &updated.to_json()),
            Err(e) => error_response(404, "resource_not_found_exception", &e),
        }
    }

    fn handle_create_model_from_set(
        &self,
        store: &str,
        set_name: &str,
        req: &PluginRequest,
    ) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        let envelope = body
            .get("model")
            .filter(|m| m.get("model").is_some())
            .unwrap_or(&body);
        let model_name = match envelope.get_str("name") {
            Some(n) if !n.trim().is_empty() => n.to_owned(),
            _ => {
                return error_response(
                    400,
                    "parsing_exception",
                    "_createmodel requires a non-empty 'name'",
                );
            }
        };
        let (model_type, def_raw, normalizers) = match extract_model_spec(envelope) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        match self.engine.put_model_with_normalizers(
            store,
            &model_name,
            model_type,
            &def_raw,
            Some(set_name.to_owned()),
            None,
            normalizers,
        ) {
            Ok(stored) => {
                let mut resp = LtrJson::object();
                resp.insert("_id", LtrJson::string(&stored.name));
                resp.insert("result", LtrJson::string("created"));
                resp.insert("featureset_name", LtrJson::string(set_name));
                json_response(201, &resp)
            }
            Err(e) if e.contains("not found") => {
                error_response(404, "resource_not_found_exception", &e)
            }
            Err(e) => error_response(400, "illegal_argument_exception", &e),
        }
    }

    fn handle_list_models(&self, store: &str, req: &PluginRequest) -> PluginResponse {
        let prefix = req.query.get("prefix").map(String::as_str);
        let models = self.engine.list_models(store, prefix);
        let hits: Vec<LtrJson> = models
            .iter()
            .map(|m| {
                let mut hit = LtrJson::object();
                hit.insert("_id", LtrJson::string(format!("model-{}", m.name)));
                hit.insert("_source", m.to_json());
                hit
            })
            .collect();
        hits_response(hits)
    }

    fn handle_get_model(&self, store: &str, id: &str) -> PluginResponse {
        match self.engine.get_model(store, id) {
            Some(m) => {
                let mut resp = LtrJson::object();
                resp.insert("_id", LtrJson::string(id));
                resp.insert("found", LtrJson::Bool(true));
                resp.insert("_source", m.to_json());
                json_response(200, &resp)
            }
            None => error_response(
                404,
                "resource_not_found_exception",
                &format!("model '{id}' not found in store '{store}'"),
            ),
        }
    }

    fn handle_put_model(&self, store: &str, id: &str, req: &PluginRequest) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        let (model_type, def_raw, normalizers) = match extract_model_spec(&body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        let fs_name = body.get_str("featureset_name").map(ToOwned::to_owned);
        let explicit_names = body
            .get("feature_names")
            .and_then(LtrJson::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(LtrJson::as_str)
                    .map(ToOwned::to_owned)
                    .collect()
            });
        match self.engine.put_model_with_normalizers(
            store,
            id,
            model_type,
            &def_raw,
            fs_name,
            explicit_names,
            normalizers,
        ) {
            Ok(stored) => {
                let mut resp = LtrJson::object();
                resp.insert("_id", LtrJson::string(&stored.name));
                resp.insert("result", LtrJson::string("created"));
                resp.insert("type", LtrJson::string(stored.model_type.as_str()));
                json_response(201, &resp)
            }
            Err(e) if e.contains("not found") => {
                error_response(404, "resource_not_found_exception", &e)
            }
            Err(e) => error_response(400, "illegal_argument_exception", &e),
        }
    }

    fn handle_delete_model(&self, store: &str, id: &str) -> PluginResponse {
        match self.engine.delete_model(store, id) {
            Ok(removed) => {
                let mut resp = LtrJson::object();
                resp.insert("_id", LtrJson::string(removed.name));
                resp.insert("result", LtrJson::string("deleted"));
                json_response(200, &resp)
            }
            Err(e) => error_response(404, "resource_not_found_exception", &e),
        }
    }

    fn handle_stats(&self, node_id: Option<&str>, stat: Option<&str>) -> PluginResponse {
        let stats = self.engine.cache_stats().to_json();
        let filtered = if let Some(key) = stat {
            let mut single = LtrJson::object();
            if let Some(v) = stats.get(key) {
                single.insert(key, v.clone());
            }
            single
        } else {
            stats
        };
        if let Some(nid) = node_id {
            let mut nodes = LtrJson::object();
            nodes.insert(nid, filtered);
            let mut resp = LtrJson::object();
            resp.insert("nodes", nodes);
            json_response(200, &resp)
        } else {
            json_response(200, &filtered)
        }
    }
}

fn extract_model_spec(
    body: &LtrJson,
) -> Result<
    (
        ModelType,
        String,
        std::collections::BTreeMap<String, FeatureNorm>,
    ),
    String,
> {
    let model_obj = body
        .get("model")
        .ok_or_else(|| "missing 'model' object".to_owned())?;
    let type_str = model_obj
        .get_str("type")
        .ok_or_else(|| "missing 'model.type'".to_owned())?;
    let model_type = ModelType::parse(type_str)?;
    let def_raw = match model_obj.get("definition") {
        Some(LtrJson::String(s)) => s.clone(),
        Some(other) => other.to_json_string(),
        None => return Err("missing 'model.definition'".to_owned()),
    };
    let normalizers = match model_obj.get("feature_normalizers") {
        Some(v) => parse_feature_normalizers(v)?,
        None => std::collections::BTreeMap::new(),
    };
    Ok((model_type, def_raw, normalizers))
}

enum LtrOp {
    ListStores,
    CreateStore(String),
    GetStore(String),
    DeleteStore(String),
    CacheStats,
    ClearCache(Option<String>),
    ListFeatures(String),
    GetFeature(String, String),
    PutFeature(String, String),
    UpdateFeature(String, String),
    DeleteFeature(String, String),
    ListFeatureSets(String),
    GetFeatureSet(String, String),
    PutFeatureSet(String, String),
    UpdateFeatureSet(String, String),
    DeleteFeatureSet(String, String),
    AddFeatures(String, String),
    AddFeaturesByQuery(String, String, String),
    CreateModelFromSet(String, String),
    ListModels(String),
    GetModel(String, String),
    PutModel(String, String),
    DeleteModel(String, String),
    Stats(Option<String>, Option<String>),
}

fn parse_operation(method: &str, path: &str) -> Result<LtrOp, PluginResponse> {
    let segs: Vec<&str> = path.trim_matches('/').split('/').collect();
    let d = DEFAULT_STORE_NAME.to_owned();

    match (method, segs.as_slice()) {
        // Default store
        ("GET", ["_ltr"]) => Ok(LtrOp::ListStores),
        ("PUT", ["_ltr"]) => Ok(LtrOp::CreateStore(d)),
        ("DELETE", ["_ltr"]) => Ok(LtrOp::DeleteStore(d)),
        ("GET", ["_ltr", "_cachestats"]) => Ok(LtrOp::CacheStats),
        ("POST", ["_ltr", "_clearcache"]) => Ok(LtrOp::ClearCache(None)),

        ("GET", ["_ltr", "_feature"]) => Ok(LtrOp::ListFeatures(d)),
        ("GET", ["_ltr", "_feature", id]) => Ok(LtrOp::GetFeature(d, (*id).to_owned())),
        ("POST", ["_ltr", "_feature", id]) => Ok(LtrOp::UpdateFeature(d, (*id).to_owned())),
        ("PUT", ["_ltr", "_feature", id]) => Ok(LtrOp::PutFeature(d, (*id).to_owned())),
        ("DELETE", ["_ltr", "_feature", id]) => Ok(LtrOp::DeleteFeature(d, (*id).to_owned())),

        ("GET", ["_ltr", "_featureset"]) => Ok(LtrOp::ListFeatureSets(d)),
        ("GET", ["_ltr", "_featureset", id]) => Ok(LtrOp::GetFeatureSet(d, (*id).to_owned())),
        ("POST", ["_ltr", "_featureset", id]) => Ok(LtrOp::UpdateFeatureSet(d, (*id).to_owned())),
        ("PUT", ["_ltr", "_featureset", id]) => Ok(LtrOp::PutFeatureSet(d, (*id).to_owned())),
        ("DELETE", ["_ltr", "_featureset", id]) => Ok(LtrOp::DeleteFeatureSet(d, (*id).to_owned())),
        ("POST", ["_ltr", "_featureset", name, "_addfeatures"]) => {
            Ok(LtrOp::AddFeatures(d, (*name).to_owned()))
        }
        ("POST", ["_ltr", "_featureset", name, "_addfeatures", query]) => Ok(
            LtrOp::AddFeaturesByQuery(d, (*name).to_owned(), (*query).to_owned()),
        ),
        ("POST", ["_ltr", "_featureset", name, "_createmodel"]) => {
            Ok(LtrOp::CreateModelFromSet(d, (*name).to_owned()))
        }

        ("GET", ["_ltr", "_model"]) => Ok(LtrOp::ListModels(d)),
        ("GET", ["_ltr", "_model", id]) => Ok(LtrOp::GetModel(d, (*id).to_owned())),
        ("PUT", ["_ltr", "_model", id]) => Ok(LtrOp::PutModel(d, (*id).to_owned())),
        ("DELETE", ["_ltr", "_model", id]) => Ok(LtrOp::DeleteModel(d, (*id).to_owned())),

        // Stats (match literal "stats" before "{node_id}")
        ("GET", ["_plugins", "_ltr", "stats"]) => Ok(LtrOp::Stats(None, None)),
        ("GET", ["_plugins", "_ltr", "stats", stat]) => {
            Ok(LtrOp::Stats(None, Some((*stat).to_owned())))
        }
        ("GET", ["_plugins", "_ltr", node_id, "stats"]) => {
            Ok(LtrOp::Stats(Some((*node_id).to_owned()), None))
        }
        ("GET", ["_plugins", "_ltr", node_id, "stats", stat]) => Ok(LtrOp::Stats(
            Some((*node_id).to_owned()),
            Some((*stat).to_owned()),
        )),

        // Named store
        ("GET", ["_ltr", store]) => Ok(LtrOp::GetStore((*store).to_owned())),
        ("PUT", ["_ltr", store]) => Ok(LtrOp::CreateStore((*store).to_owned())),
        ("DELETE", ["_ltr", store]) => Ok(LtrOp::DeleteStore((*store).to_owned())),
        ("POST", ["_ltr", store, "_clearcache"]) => {
            Ok(LtrOp::ClearCache(Some((*store).to_owned())))
        }

        ("GET", ["_ltr", store, "_feature"]) => Ok(LtrOp::ListFeatures((*store).to_owned())),
        ("GET", ["_ltr", store, "_feature", id]) => {
            Ok(LtrOp::GetFeature((*store).to_owned(), (*id).to_owned()))
        }
        ("POST", ["_ltr", store, "_feature", id]) => {
            Ok(LtrOp::UpdateFeature((*store).to_owned(), (*id).to_owned()))
        }
        ("PUT", ["_ltr", store, "_feature", id]) => {
            Ok(LtrOp::PutFeature((*store).to_owned(), (*id).to_owned()))
        }
        ("DELETE", ["_ltr", store, "_feature", id]) => {
            Ok(LtrOp::DeleteFeature((*store).to_owned(), (*id).to_owned()))
        }

        ("GET", ["_ltr", store, "_featureset"]) => Ok(LtrOp::ListFeatureSets((*store).to_owned())),
        ("GET", ["_ltr", store, "_featureset", id]) => {
            Ok(LtrOp::GetFeatureSet((*store).to_owned(), (*id).to_owned()))
        }
        ("POST", ["_ltr", store, "_featureset", id]) => Ok(LtrOp::UpdateFeatureSet(
            (*store).to_owned(),
            (*id).to_owned(),
        )),
        ("PUT", ["_ltr", store, "_featureset", id]) => {
            Ok(LtrOp::PutFeatureSet((*store).to_owned(), (*id).to_owned()))
        }
        ("DELETE", ["_ltr", store, "_featureset", id]) => Ok(LtrOp::DeleteFeatureSet(
            (*store).to_owned(),
            (*id).to_owned(),
        )),
        ("POST", ["_ltr", store, "_featureset", name, "_addfeatures"]) => {
            Ok(LtrOp::AddFeatures((*store).to_owned(), (*name).to_owned()))
        }
        ("POST", ["_ltr", store, "_featureset", name, "_addfeatures", query]) => Ok(
            LtrOp::AddFeaturesByQuery((*store).to_owned(), (*name).to_owned(), (*query).to_owned()),
        ),
        ("POST", ["_ltr", store, "_featureset", name, "_createmodel"]) => Ok(
            LtrOp::CreateModelFromSet((*store).to_owned(), (*name).to_owned()),
        ),

        ("GET", ["_ltr", store, "_model"]) => Ok(LtrOp::ListModels((*store).to_owned())),
        ("GET", ["_ltr", store, "_model", id]) => {
            Ok(LtrOp::GetModel((*store).to_owned(), (*id).to_owned()))
        }
        ("PUT", ["_ltr", store, "_model", id]) => {
            Ok(LtrOp::PutModel((*store).to_owned(), (*id).to_owned()))
        }
        ("DELETE", ["_ltr", store, "_model", id]) => {
            Ok(LtrOp::DeleteModel((*store).to_owned(), (*id).to_owned()))
        }

        _ => Err(error_response(
            404,
            "resource_not_found_exception",
            &format!("unsupported LTR endpoint: {method} {path}"),
        )),
    }
}

fn authorize(sec: &SecurityContext, read_only: bool) -> Result<(), String> {
    let roles: Vec<String> = sec
        .principal
        .roles
        .iter()
        .chain(sec.principal.backend_roles.iter())
        .map(|r| r.to_ascii_lowercase())
        .collect();
    if roles.is_empty() && sec.is_unrestricted() && sec.principal.username.is_empty() {
        return Ok(());
    }
    let admins = [
        "all_access",
        "admin",
        "security_manager",
        "ltr_full_access",
        "cluster_manager",
    ];
    if roles.iter().any(|r| admins.contains(&r.as_str())) {
        return Ok(());
    }
    if read_only {
        let readers = ["read", "viewer", "ltr_read_access", "readonly", "read_only"];
        if roles.iter().any(|r| readers.contains(&r.as_str())) {
            return Ok(());
        }
    }
    Err(format!(
        "no permissions for LTR {} operation",
        if read_only { "read" } else { "write" }
    ))
}

fn hits_response(hits: Vec<LtrJson>) -> PluginResponse {
    let mut total = LtrJson::object();
    total.insert("value", LtrJson::u64(hits.len() as u64));
    total.insert("relation", LtrJson::string("eq"));
    let mut hits_obj = LtrJson::object();
    hits_obj.insert("total", total);
    hits_obj.insert("hits", LtrJson::Array(hits));
    let mut resp = LtrJson::object();
    resp.insert("hits", hits_obj);
    json_response(200, &resp)
}

fn json_response(status: u16, body: &LtrJson) -> PluginResponse {
    PluginResponse::json(status, body.to_json_bytes())
}

fn error_response(status: u16, error_type: &str, reason: &str) -> PluginResponse {
    let mut root = LtrJson::object();
    root.insert("type", LtrJson::string(error_type));
    root.insert("reason", LtrJson::string(reason));

    let mut err = LtrJson::object();
    err.insert("root_cause", LtrJson::Array(vec![root.clone()]));
    err.insert("type", LtrJson::string(error_type));
    err.insert("reason", LtrJson::string(reason));

    let mut env = LtrJson::object();
    env.insert("error", err);
    env.insert("status", LtrJson::u64(status as u64));
    json_response(status, &env)
}
