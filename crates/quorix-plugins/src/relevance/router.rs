//! OpenSearch 3.10.1 Search Relevance (25 ops), UBI (1 op), and Insights (1 op) route tables
//! and [`RelevancePluginRouter`] implementation.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{BoxFuture, QuorixError, SecurityContext};

use super::json::{RelJson, escape_json_str, parse_json_body};
use super::ubi::{UbiStore, ubi_init_to_json};
use super::workbench::{
    CreateExperimentRequest, ExperimentType, JudgmentType, QuerySetEntry, RelevanceWorkbench,
};
use crate::router::{
    OPENSEARCH_COMPAT_VERSION, PluginKind, PluginMetadata, PluginRequest, PluginResponse,
    PluginRoute, PluginRouter,
};

/// Exact `(METHOD, PATH)` table of all 25 OpenSearch 3.10.1 Search Relevance endpoints.
pub const SEARCH_RELEVANCE_API_OPERATIONS: &[(&str, &str)] = &[
    ("GET", "/_plugins/_search_relevance/experiments"),
    ("PUT", "/_plugins/_search_relevance/experiments"),
    ("GET", "/_plugins/_search_relevance/experiments/schedule"),
    ("POST", "/_plugins/_search_relevance/experiments/schedule"),
    (
        "GET",
        "/_plugins/_search_relevance/experiments/schedule/{experiment_id}",
    ),
    (
        "DELETE",
        "/_plugins/_search_relevance/experiments/schedule/{experiment_id}",
    ),
    (
        "GET",
        "/_plugins/_search_relevance/experiments/{experiment_id}",
    ),
    (
        "DELETE",
        "/_plugins/_search_relevance/experiments/{experiment_id}",
    ),
    ("GET", "/_plugins/_search_relevance/judgments"),
    ("PUT", "/_plugins/_search_relevance/judgments"),
    ("GET", "/_plugins/_search_relevance/judgments/{judgment_id}"),
    (
        "DELETE",
        "/_plugins/_search_relevance/judgments/{judgment_id}",
    ),
    ("GET", "/_plugins/_search_relevance/query_sets"),
    ("POST", "/_plugins/_search_relevance/query_sets"),
    ("PUT", "/_plugins/_search_relevance/query_sets"),
    (
        "GET",
        "/_plugins/_search_relevance/query_sets/{query_set_id}",
    ),
    (
        "DELETE",
        "/_plugins/_search_relevance/query_sets/{query_set_id}",
    ),
    ("GET", "/_plugins/_search_relevance/search_configurations"),
    ("PUT", "/_plugins/_search_relevance/search_configurations"),
    (
        "GET",
        "/_plugins/_search_relevance/search_configurations/{search_configuration_id}",
    ),
    (
        "DELETE",
        "/_plugins/_search_relevance/search_configurations/{search_configuration_id}",
    ),
    ("GET", "/_plugins/_search_relevance/stats"),
    ("GET", "/_plugins/_search_relevance/stats/{stat}"),
    ("GET", "/_plugins/_search_relevance/{node_id}/stats"),
    ("GET", "/_plugins/_search_relevance/{node_id}/stats/{stat}"),
];

/// Exact `(METHOD, PATH)` table of the OpenSearch 3.10.1 UBI endpoint (1 op).
pub const UBI_API_OPERATIONS: &[(&str, &str)] = &[("POST", "/_plugins/ubi/initialize")];

/// Exact `(METHOD, PATH)` table of the OpenSearch 3.10.1 Query Insights endpoint (1 op).
pub const INSIGHTS_API_OPERATIONS: &[(&str, &str)] = &[("GET", "/_insights/top_queries")];

fn op_id(prefix: &str, method: &str, path: &str) -> String {
    let mut normalized = String::with_capacity(path.len());
    for ch in path.chars() {
        match ch {
            '{' | '}' => {}
            '/' => normalized.push('.'),
            other => normalized.push(other),
        }
    }
    format!(
        "{prefix}.{}.{}",
        method.to_ascii_lowercase(),
        normalized.trim_matches('.')
    )
}

/// Compiled-in [`PluginRouter`] implementing all 25 Search Relevance operations and 1 UBI op.
pub struct RelevancePluginRouter {
    workbench: Arc<RelevanceWorkbench>,
    ubi: Arc<UbiStore>,
}

impl std::fmt::Debug for RelevancePluginRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RelevancePluginRouter")
            .field(
                "search_relevance_ops",
                &SEARCH_RELEVANCE_API_OPERATIONS.len(),
            )
            .field("ubi_ops", &UBI_API_OPERATIONS.len())
            .finish()
    }
}

impl Default for RelevancePluginRouter {
    fn default() -> Self {
        Self::new(
            Arc::new(RelevanceWorkbench::new()),
            Arc::new(UbiStore::default()),
        )
    }
}

impl RelevancePluginRouter {
    /// Creates a new [`RelevancePluginRouter`] backed by `workbench` and `ubi`.
    #[must_use]
    pub fn new(workbench: Arc<RelevanceWorkbench>, ubi: Arc<UbiStore>) -> Self {
        Self { workbench, ubi }
    }

    /// Returns the shared [`RelevanceWorkbench`].
    #[must_use]
    pub fn workbench(&self) -> &Arc<RelevanceWorkbench> {
        &self.workbench
    }

    /// Returns the shared [`UbiStore`].
    #[must_use]
    pub fn ubi(&self) -> &Arc<UbiStore> {
        &self.ubi
    }
}

impl PluginRouter for RelevancePluginRouter {
    fn metadata(&self) -> PluginMetadata {
        PluginMetadata {
            name: "search-relevance".to_owned(),
            component: "opensearch-search-relevance".to_owned(),
            version: OPENSEARCH_COMPAT_VERSION.to_owned(),
            description: "OpenSearch search relevance, UBI, and query insights plugin".to_owned(),
            kind: PluginKind::CompiledIn,
            feature_flag: Some("plugin-relevance".to_owned()),
            namespaces: vec![
                "/_plugins/_search_relevance".to_owned(),
                "/_plugins/ubi".to_owned(),
            ],
            classname: "org.opensearch.searchrelevance.SearchRelevancePlugin".to_owned(),
            extended_plugins: Vec::new(),
            has_native_controller: false,
        }
    }

    fn routes(&self) -> Vec<PluginRoute> {
        let mut routes =
            Vec::with_capacity(SEARCH_RELEVANCE_API_OPERATIONS.len() + UBI_API_OPERATIONS.len());
        for &(method, path) in SEARCH_RELEVANCE_API_OPERATIONS {
            routes.push(PluginRoute::new(
                method,
                path,
                op_id("search_relevance", method, path),
            ));
        }
        for &(method, path) in UBI_API_OPERATIONS {
            routes.push(PluginRoute::new(method, path, op_id("ubi", method, path)));
        }
        routes
    }

    fn handle<'a>(
        &'a self,
        req: PluginRequest,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, Result<PluginResponse, QuorixError>> {
        Box::pin(async move { Ok(self.dispatch(&req, sec)) })
    }
}

impl RelevancePluginRouter {
    fn dispatch(&self, req: &PluginRequest, sec: &SecurityContext) -> PluginResponse {
        let method = req.method.as_str();
        let read_only = method.eq_ignore_ascii_case("GET");
        if let Err(reason) = authorize(sec, read_only) {
            return error_response(403, "security_exception", &reason);
        }

        let path = req.path.trim_end_matches('/');
        if method.eq_ignore_ascii_case("POST") && path == "/_plugins/ubi/initialize" {
            let res = self.ubi.initialize();
            return json_response(200, &ubi_init_to_json(&res));
        }

        let Some(rest) = path.strip_prefix("/_plugins/_search_relevance/") else {
            return error_response(404, "resource_not_found_exception", "route not found");
        };
        let segs: Vec<&str> = rest.split('/').collect();

        match (method, segs.as_slice()) {
            // -- Query Sets -----------------------------------------------------------------
            ("GET", ["query_sets"]) => {
                let search = req.query.get("search").map(String::as_str);
                let items: Vec<RelJson> = self
                    .workbench
                    .list_query_sets(search)
                    .into_iter()
                    .map(|q| hit_envelope("query_set", &q.id, q.to_json()))
                    .collect();
                hits_response(items)
            }
            ("PUT", ["query_sets"]) => self.handle_put_query_set(&req.body),
            ("POST", ["query_sets"]) => self.handle_post_query_set(&req.body),
            ("GET", ["query_sets", id]) => match self.workbench.get_query_set(id) {
                Some(qs) => json_response(200, &qs.to_json()),
                None => not_found("query_set", id),
            },
            ("DELETE", ["query_sets", id]) => {
                if self.workbench.delete_query_set(id) {
                    deleted_response("query_set", id)
                } else {
                    not_found("query_set", id)
                }
            }

            // -- Search Configurations ------------------------------------------------------
            ("GET", ["search_configurations"]) => {
                let search = req.query.get("search").map(String::as_str);
                let items: Vec<RelJson> = self
                    .workbench
                    .list_search_configs(search)
                    .into_iter()
                    .map(|c| hit_envelope("search_configuration", &c.id, c.to_json()))
                    .collect();
                hits_response(items)
            }
            ("PUT", ["search_configurations"]) => self.handle_put_search_config(&req.body),
            ("GET", ["search_configurations", id]) => match self.workbench.get_search_config(id) {
                Some(cfg) => json_response(200, &cfg.to_json()),
                None => not_found("search_configuration", id),
            },
            ("DELETE", ["search_configurations", id]) => {
                if self.workbench.delete_search_config(id) {
                    deleted_response("search_configuration", id)
                } else {
                    not_found("search_configuration", id)
                }
            }

            // -- Judgments ------------------------------------------------------------------
            ("GET", ["judgments"]) => {
                let search = req.query.get("search").map(String::as_str);
                let items: Vec<RelJson> = self
                    .workbench
                    .list_judgments(search)
                    .into_iter()
                    .map(|j| hit_envelope("judgment", &j.id, j.to_json()))
                    .collect();
                hits_response(items)
            }
            ("PUT", ["judgments"]) => self.handle_put_judgment(&req.body),
            ("GET", ["judgments", id]) => match self.workbench.get_judgment(id) {
                Some(j) => json_response(200, &j.to_json()),
                None => not_found("judgment", id),
            },
            ("DELETE", ["judgments", id]) => {
                if self.workbench.delete_judgment(id) {
                    deleted_response("judgment", id)
                } else {
                    not_found("judgment", id)
                }
            }

            // -- Experiments ----------------------------------------------------------------
            ("GET", ["experiments"]) => {
                let items: Vec<RelJson> = self
                    .workbench
                    .list_experiments()
                    .into_iter()
                    .map(|e| hit_envelope("experiment", &e.id, e.to_json()))
                    .collect();
                hits_response(items)
            }
            ("PUT", ["experiments"]) => self.handle_put_experiment(&req.body),
            ("GET", ["experiments", "schedule"]) => {
                let items: Vec<RelJson> = self
                    .workbench
                    .list_scheduled_experiments()
                    .into_iter()
                    .map(|s| hit_envelope("scheduled_experiment", &s.id, s.to_json()))
                    .collect();
                hits_response(items)
            }
            ("POST", ["experiments", "schedule"]) => self.handle_post_schedule(&req.body),
            ("GET", ["experiments", "schedule", id]) => {
                match self.workbench.get_scheduled_experiment(id) {
                    Some(s) => json_response(200, &s.to_json()),
                    None => not_found("scheduled_experiment", id),
                }
            }
            ("DELETE", ["experiments", "schedule", id]) => {
                if self.workbench.delete_scheduled_experiment(id) {
                    deleted_response("scheduled_experiment", id)
                } else {
                    not_found("scheduled_experiment", id)
                }
            }
            ("GET", ["experiments", id]) => match self.workbench.get_experiment(id) {
                Some(e) => json_response(200, &e.to_json()),
                None => not_found("experiment", id),
            },
            ("DELETE", ["experiments", id]) => {
                if self.workbench.delete_experiment(id) {
                    deleted_response("experiment", id)
                } else {
                    not_found("experiment", id)
                }
            }

            // -- Stats ----------------------------------------------------------------------
            ("GET", ["stats"]) => self.handle_stats(None, None),
            ("GET", ["stats", stat]) => self.handle_stats(None, Some(stat)),
            ("GET", [node_id, "stats"]) => self.handle_stats(Some(node_id), None),
            ("GET", [node_id, "stats", stat]) => self.handle_stats(Some(node_id), Some(stat)),

            _ => error_response(
                404,
                "resource_not_found_exception",
                &format!("unrecognized search relevance route: {method} {path}"),
            ),
        }
    }

    fn handle_put_query_set(&self, body: &[u8]) -> PluginResponse {
        let json = match parse_json_body(body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        let name = json.get_str("name").unwrap_or("").to_owned();
        let description = json.get_str("description").unwrap_or("").to_owned();
        let sampling = json.get_str("sampling").unwrap_or("manual").to_owned();
        let entries = parse_query_set_entries(&json);
        match self
            .workbench
            .create_query_set(name, description, sampling, entries)
        {
            Ok(qs) => {
                let mut resp = RelJson::object();
                resp.insert("query_set_id", RelJson::string(&qs.id));
                resp.insert("query_set_result", RelJson::string("CREATED"));
                resp.insert("query_set", qs.to_json());
                json_response(200, &resp)
            }
            Err(e) => error_response(400, "illegal_argument_exception", &e),
        }
    }

    fn handle_post_query_set(&self, body: &[u8]) -> PluginResponse {
        let json = match parse_json_body(body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        let name = json.get_str("name").unwrap_or("").to_owned();
        let description = json.get_str("description").unwrap_or("").to_owned();
        let sampling = json.get_str("sampling").unwrap_or("pptss").to_owned();
        let size = json
            .get("querySetSize")
            .and_then(RelJson::as_u64)
            .unwrap_or(0) as usize;
        let entries = parse_query_set_entries(&json);
        match self
            .workbench
            .sample_query_set(name, description, sampling, size, entries)
        {
            Ok(qs) => {
                let mut resp = RelJson::object();
                resp.insert("query_set_id", RelJson::string(&qs.id));
                resp.insert("query_set_result", RelJson::string("CREATED"));
                resp.insert("query_set", qs.to_json());
                json_response(200, &resp)
            }
            Err(e) => error_response(400, "illegal_argument_exception", &e),
        }
    }

    fn handle_put_search_config(&self, body: &[u8]) -> PluginResponse {
        let json = match parse_json_body(body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        let name = json.get_str("name").unwrap_or("").to_owned();
        let index = json.get_str("index").unwrap_or("").to_owned();
        let query = json.get_str("query").unwrap_or("").to_owned();
        let search_pipeline = json.get_str("searchPipeline").map(str::to_owned);
        match self
            .workbench
            .create_search_config(name, index, query, search_pipeline)
        {
            Ok(cfg) => {
                let mut resp = RelJson::object();
                resp.insert("search_configuration_id", RelJson::string(&cfg.id));
                resp.insert("search_configuration_result", RelJson::string("CREATED"));
                resp.insert("search_configuration", cfg.to_json());
                json_response(200, &resp)
            }
            Err(e) => error_response(400, "illegal_argument_exception", &e),
        }
    }

    fn handle_put_judgment(&self, body: &[u8]) -> PluginResponse {
        let json = match parse_json_body(body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        let name = json.get_str("name").unwrap_or("").to_owned();
        let description = json.get_str("description").unwrap_or("").to_owned();
        let jtype = JudgmentType::parse(json.get_str("type").unwrap_or("IMPORT_JUDGMENT"));
        let mut ratings: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
        if let Some(arr) = json.get("judgmentRatings").and_then(RelJson::as_array) {
            for item in arr {
                let Some(query) = item.get_str("query") else {
                    continue;
                };
                let doc_map = ratings.entry(query.to_owned()).or_default();
                if let Some(r_arr) = item.get("ratings").and_then(RelJson::as_array) {
                    for r in r_arr {
                        if let (Some(doc_id), Some(score)) = (
                            r.get_str("docId"),
                            r.get("rating").and_then(RelJson::as_f64),
                        ) {
                            doc_map.insert(doc_id.to_owned(), score);
                        }
                    }
                }
            }
        }
        let mut metadata = BTreeMap::new();
        if let Some(obj) = json.get("metadata").and_then(RelJson::as_object) {
            for (k, v) in obj {
                if let Some(s) = v.as_str() {
                    metadata.insert(k.clone(), s.to_owned());
                }
            }
        }
        match self
            .workbench
            .create_judgment(name, description, jtype, ratings, metadata)
        {
            Ok(j) => {
                let mut resp = RelJson::object();
                resp.insert("judgment_id", RelJson::string(&j.id));
                resp.insert("judgment_result", RelJson::string("CREATED"));
                resp.insert("judgment", j.to_json());
                json_response(200, &resp)
            }
            Err(e) => error_response(400, "illegal_argument_exception", &e),
        }
    }

    fn handle_put_experiment(&self, body: &[u8]) -> PluginResponse {
        let json = match parse_json_body(body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        let exp_type = match ExperimentType::parse(json.get_str("type").unwrap_or("")) {
            Ok(t) => t,
            Err(e) => return error_response(400, "illegal_argument_exception", &e),
        };
        let query_set_id = json.get_str("querySetId").unwrap_or("").to_owned();
        let search_configuration_list = string_array(&json, "searchConfigurationList");
        let judgment_list = string_array(&json, "judgmentList");
        let size = json.get("size").and_then(RelJson::as_u64).unwrap_or(10) as usize;
        let ranked_results = parse_ranked_results(&json);

        let req = CreateExperimentRequest {
            experiment_type: exp_type,
            query_set_id,
            search_configuration_list,
            judgment_list,
            size,
            ranked_results,
        };
        match self.workbench.create_experiment(req) {
            Ok(exp) => {
                let mut resp = RelJson::object();
                resp.insert("experiment_id", RelJson::string(&exp.id));
                resp.insert("experiment_result", RelJson::string("CREATED"));
                resp.insert("experiment", exp.to_json());
                json_response(200, &resp)
            }
            Err(e) => error_response(400, "illegal_argument_exception", &e),
        }
    }

    fn handle_post_schedule(&self, body: &[u8]) -> PluginResponse {
        let json = match parse_json_body(body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        let experiment_id = json.get_str("experimentId").unwrap_or("").to_owned();
        let cron_expression = json.get_str("cronExpression").unwrap_or("").to_owned();
        let enabled = json
            .get("enabled")
            .and_then(RelJson::as_bool)
            .unwrap_or(true);
        match self
            .workbench
            .create_scheduled_experiment(experiment_id, cron_expression, enabled)
        {
            Ok(sched) => {
                let mut resp = RelJson::object();
                resp.insert("experiment_id", RelJson::string(&sched.id));
                resp.insert("scheduled_experiment", sched.to_json());
                json_response(200, &resp)
            }
            Err(e) => error_response(400, "illegal_argument_exception", &e),
        }
    }

    fn handle_stats(&self, node_id: Option<&str>, stat: Option<&str>) -> PluginResponse {
        let stats = self.workbench.stats().to_json(stat);
        let mut resp = RelJson::object();
        if let Some(nid) = node_id {
            let mut nodes = RelJson::object();
            nodes.insert(nid, stats);
            resp.insert("nodes", nodes);
        } else {
            let mut nodes = RelJson::object();
            nodes.insert("quorix-node-1", stats.clone());
            resp.insert("nodes", nodes);
            resp.insert("cluster_stats", stats);
        }
        json_response(200, &resp)
    }
}

fn parse_query_set_entries(json: &RelJson) -> Vec<QuerySetEntry> {
    let Some(arr) = json.get("querySetQueries").and_then(RelJson::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|item| {
            let query_text = item.get_str("queryText")?.to_owned();
            let reference_answer = item.get_str("referenceAnswer").map(str::to_owned);
            Some(QuerySetEntry {
                query_text,
                reference_answer,
            })
        })
        .collect()
}

fn string_array(json: &RelJson, key: &str) -> Vec<String> {
    json.get(key)
        .and_then(RelJson::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(RelJson::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn parse_ranked_results(json: &RelJson) -> BTreeMap<String, BTreeMap<String, Vec<String>>> {
    let mut out = BTreeMap::new();
    let Some(root) = json.get("rankedResults").and_then(RelJson::as_object) else {
        return out;
    };
    for (cfg_id, q_val) in root {
        let Some(q_obj) = q_val.as_object() else {
            continue;
        };
        let mut q_map = BTreeMap::new();
        for (q_text, docs_val) in q_obj {
            if let Some(arr) = docs_val.as_array() {
                let docs: Vec<String> = arr
                    .iter()
                    .filter_map(RelJson::as_str)
                    .map(str::to_owned)
                    .collect();
                q_map.insert(q_text.clone(), docs);
            }
        }
        out.insert(cfg_id.clone(), q_map);
    }
    out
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
        "search_relevance_full_access",
        "cluster_manager",
    ];
    if roles.iter().any(|r| admins.contains(&r.as_str())) {
        return Ok(());
    }
    if read_only {
        let readers = [
            "read",
            "viewer",
            "search_relevance_read_access",
            "readonly",
            "read_only",
        ];
        if roles.iter().any(|r| readers.contains(&r.as_str())) {
            return Ok(());
        }
    }
    Err(format!(
        "no permissions for search relevance {} operation",
        if read_only { "read" } else { "write" }
    ))
}

fn hit_envelope(resource_type: &str, id: &str, source: RelJson) -> RelJson {
    let mut hit = RelJson::object();
    hit.insert(
        "_index",
        RelJson::string(format!(".plugins-sr-{resource_type}")),
    );
    hit.insert("_id", RelJson::string(id));
    hit.insert("_source", source);
    hit
}

fn hits_response(hits: Vec<RelJson>) -> PluginResponse {
    let mut total = RelJson::object();
    total.insert("value", RelJson::usize(hits.len()));
    total.insert("relation", RelJson::string("eq"));
    let mut hits_obj = RelJson::object();
    hits_obj.insert("total", total);
    hits_obj.insert("hits", RelJson::Array(hits));
    let mut resp = RelJson::object();
    resp.insert("hits", hits_obj);
    json_response(200, &resp)
}

fn deleted_response(resource_type: &str, id: &str) -> PluginResponse {
    let mut resp = RelJson::object();
    resp.insert(
        "_index",
        RelJson::string(format!(".plugins-sr-{resource_type}")),
    );
    resp.insert("_id", RelJson::string(id));
    resp.insert("result", RelJson::string("deleted"));
    json_response(200, &resp)
}

fn not_found(resource_type: &str, id: &str) -> PluginResponse {
    error_response(
        404,
        "resource_not_found_exception",
        &format!("{resource_type} [{id}] not found"),
    )
}

fn json_response(status: u16, value: &RelJson) -> PluginResponse {
    PluginResponse::json(status, value.to_json_bytes())
}

fn error_response(status: u16, error_type: &str, reason: &str) -> PluginResponse {
    let escaped_type = escape_json_str(error_type);
    let escaped_reason = escape_json_str(reason);
    let body = format!(
        "{{\"error\":{{\"root_cause\":[{{\"type\":\"{escaped_type}\",\"reason\":\"{escaped_reason}\"}}],\"type\":\"{escaped_type}\",\"reason\":\"{escaped_reason}\"}},\"status\":{status}}}"
    );
    PluginResponse::json(status, body.into_bytes())
}
