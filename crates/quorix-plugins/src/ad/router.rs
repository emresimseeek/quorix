//! All 30 OpenSearch 3.10.1 Anomaly Detection REST operations exposed through `PluginRouter`.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::{BoxFuture, QuorixError, SecurityContext};

use super::detector::{
    AdEngine, AnomalyDetector, DetectionDateRange, parse_detector_json, validate_detector,
};
use super::json::{AdJson, parse_json_body};
use crate::router::{
    CommitGate, DirectCommit, OPENSEARCH_COMPAT_VERSION, PluginKind, PluginMetadata, PluginRequest,
    PluginResponse, PluginRoute, PluginRouter,
};

/// What a search over all result indices names.
const DEFAULT_RESULT_PATTERN: &str = ".opendistro-anomaly-results*";

/// Exact `(METHOD, PATH)` table of all 30 OpenSearch 3.10.1 Anomaly Detection endpoints.
pub const AD_API_OPERATIONS: &[(&str, &str)] = &[
    // Detectors CRUD & discovery
    ("POST", "/_plugins/_anomaly_detection/detectors"),
    (
        "GET",
        "/_plugins/_anomaly_detection/detectors/{detector_id}",
    ),
    (
        "PUT",
        "/_plugins/_anomaly_detection/detectors/{detector_id}",
    ),
    (
        "DELETE",
        "/_plugins/_anomaly_detection/detectors/{detector_id}",
    ),
    ("POST", "/_plugins/_anomaly_detection/detectors/_search"),
    ("GET", "/_plugins/_anomaly_detection/detectors/_search"),
    ("GET", "/_plugins/_anomaly_detection/detectors/_count"),
    ("POST", "/_plugins/_anomaly_detection/detectors/_count"),
    ("GET", "/_plugins/_anomaly_detection/detectors/_match"),
    ("POST", "/_plugins/_anomaly_detection/detectors/_validate"),
    (
        "POST",
        "/_plugins/_anomaly_detection/detectors/_validate/{validation_type}",
    ),
    (
        "POST",
        "/_plugins/_anomaly_detection/detectors/_suggest/{suggest_type}",
    ),
    // Lifecycle, preview & profiling
    (
        "POST",
        "/_plugins/_anomaly_detection/detectors/{detector_id}/_start",
    ),
    (
        "POST",
        "/_plugins/_anomaly_detection/detectors/{detector_id}/_stop",
    ),
    (
        "POST",
        "/_plugins/_anomaly_detection/detectors/{detector_id}/_preview",
    ),
    ("POST", "/_plugins/_anomaly_detection/detectors/_preview"),
    (
        "GET",
        "/_plugins/_anomaly_detection/detectors/{detector_id}/_profile",
    ),
    (
        "GET",
        "/_plugins/_anomaly_detection/detectors/{detector_id}/_profile/{types}",
    ),
    // Results
    (
        "GET",
        "/_plugins/_anomaly_detection/detectors/results/_search",
    ),
    (
        "POST",
        "/_plugins/_anomaly_detection/detectors/results/_search",
    ),
    (
        "GET",
        "/_plugins/_anomaly_detection/detectors/results/_search/{result_index}",
    ),
    (
        "POST",
        "/_plugins/_anomaly_detection/detectors/results/_search/{result_index}",
    ),
    (
        "POST",
        "/_plugins/_anomaly_detection/detectors/results/_topAnomalies/{detector_id}",
    ),
    // Tasks
    (
        "POST",
        "/_plugins/_anomaly_detection/detectors/tasks/_search",
    ),
    (
        "GET",
        "/_plugins/_anomaly_detection/detectors/tasks/{task_id}",
    ),
    (
        "DELETE",
        "/_plugins/_anomaly_detection/detectors/tasks/{task_id}",
    ),
    // Stats
    ("GET", "/_plugins/_anomaly_detection/stats"),
    ("GET", "/_plugins/_anomaly_detection/stats/{stat}"),
    ("GET", "/_plugins/_anomaly_detection/{node_id}/stats"),
    ("GET", "/_plugins/_anomaly_detection/{node_id}/stats/{stat}"),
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
        "ad.{}.{}",
        method.to_ascii_lowercase(),
        normalized.trim_matches('.')
    )
}

/// Compiled-in Anomaly Detection [`PluginRouter`] implementation.
pub struct AdPluginRouter {
    engine: Arc<AdEngine>,
    commit: std::sync::OnceLock<Arc<dyn CommitGate>>,
}

impl std::fmt::Debug for AdPluginRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdPluginRouter")
            .field("routes", &AD_API_OPERATIONS.len())
            .field("engine", &self.engine)
            .finish()
    }
}

impl Default for AdPluginRouter {
    fn default() -> Self {
        Self::new(Arc::new(AdEngine::new_in_memory()))
    }
}

impl AdPluginRouter {
    /// Creates an Anomaly Detection router backed by `engine`.
    #[must_use]
    pub fn new(engine: Arc<AdEngine>) -> Self {
        Self {
            engine,
            commit: std::sync::OnceLock::new(),
        }
    }

    /// Sets the [`CommitGate`] used around ungated `_stop` and `DELETE` state flips.
    pub fn set_commit_gate(&self, gate: Arc<dyn CommitGate>) {
        let _ = self.commit.set(gate);
    }

    /// Returns the underlying [`AdEngine`].
    #[must_use]
    pub fn engine(&self) -> Arc<AdEngine> {
        Arc::clone(&self.engine)
    }
}

impl PluginRouter for AdPluginRouter {
    fn metadata(&self) -> PluginMetadata {
        PluginMetadata {
            name: "anomaly-detection".to_owned(),
            component: "opensearch-anomaly-detection".to_owned(),
            version: OPENSEARCH_COMPAT_VERSION.to_owned(),
            description: "OpenSearch Random Cut Forest anomaly detection plugin".to_owned(),
            kind: PluginKind::CompiledIn,
            feature_flag: Some("plugin-ad".to_owned()),
            namespaces: vec!["/_plugins/_anomaly_detection".to_owned()],
            classname: "org.opensearch.ad.AnomalyDetectorPlugin".to_owned(),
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
        AD_API_OPERATIONS
            .iter()
            .map(|(method, path)| PluginRoute::new(*method, *path, operation_id(method, path)))
            .collect()
    }

    fn mutates_request(&self, req: &PluginRequest) -> bool {
        let method = req.method.to_ascii_uppercase();
        if matches!(method.as_str(), "GET" | "HEAD" | "OPTIONS") {
            return false;
        }
        !matches!(
            parse_operation(&method, &req.path, req),
            Ok(AdOp::SearchDetectors
                | AdOp::CountDetectors
                | AdOp::MatchDetector
                | AdOp::ValidateDetector(_)
                | AdOp::SuggestDetector(_)
                | AdOp::PreviewDetector(_)
                | AdOp::SearchResults(_)
                | AdOp::TopAnomalies(_)
                | AdOp::SearchTasks
                | AdOp::StopDetector(_)
                | AdOp::DeleteDetector(_))
        )
    }

    fn handle<'a>(
        &'a self,
        req: PluginRequest,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, Result<PluginResponse, QuorixError>> {
        Box::pin(async move {
            let method = req.method.to_ascii_uppercase();
            let path = req.path.trim_end_matches('/');
            if let Ok(op) = parse_operation(&method, path, &req)
                && matches!(op, AdOp::StopDetector(_) | AdOp::DeleteDetector(_))
            {
                if let Err(reason) = authorize(sec, false) {
                    return Ok(error_response(403, "security_exception", &reason));
                }
                let gate: &dyn CommitGate = self.commit.get().map_or(&DirectCommit, |g| g.as_ref());
                let (id, is_stop) = match op {
                    AdOp::StopDetector(id) => (id, true),
                    AdOp::DeleteDetector(id) => (id, false),
                    _ => unreachable!(),
                };
                // Flip state under the writer gate, then run best-effort checkpoint I/O outside.
                let mut res = Err("detector operation skipped".to_owned());
                let committed = gate.commit(Box::new(|| {
                    res = if is_stop {
                        self.engine.stop_detector(&id)
                    } else {
                        self.engine.delete_detector(&id)
                    };
                    res.is_ok()
                }));
                if let Err(err) = committed {
                    return Ok(error_response(
                        503,
                        "service_unavailable_exception",
                        &err.to_string(),
                    ));
                }
                return Ok(match res {
                    Ok(det) if is_stop => {
                        self.engine.flush_checkpoints(
                            Some(&id),
                            1,
                            std::time::Instant::now() + std::time::Duration::from_secs(5),
                        );
                        let mut resp = AdJson::object();
                        resp.insert("_id", AdJson::string(det.detector_id));
                        resp.insert("running", AdJson::Bool(det.running));
                        json_response(200, &resp)
                    }
                    Ok(removed) => {
                        self.engine.delete_detector_checkpoints(&id);
                        let mut obj = AdJson::object();
                        obj.insert("_id", AdJson::string(removed.detector_id));
                        obj.insert("result", AdJson::string("deleted"));
                        json_response(200, &obj)
                    }
                    Err(e) => error_response(404, "resource_not_found_exception", &e),
                });
            }
            Ok(self.dispatch_request(req, sec))
        })
    }

    fn post_restore_hook<'a>(
        &'a self,
        index_name: &'a str,
    ) -> BoxFuture<'a, Result<(), QuorixError>> {
        let _ = self.engine.post_restore_reactivate(index_name);
        Box::pin(async { Ok(()) })
    }
}

impl AdPluginRouter {
    fn dispatch_request(&self, req: PluginRequest, sec: &SecurityContext) -> PluginResponse {
        let method = req.method.to_ascii_uppercase();
        let path = req.path.trim_end_matches('/');
        let read_only = matches!(method.as_str(), "GET" | "HEAD")
            || path.ends_with("/_search")
            || path.ends_with("/_count")
            || path.ends_with("/_match")
            || path.contains("/_profile")
            || path.contains("/stats")
            || path.contains("/results/_search/");
        if let Err(reason) = authorize(sec, read_only) {
            return error_response(403, "security_exception", &reason);
        }

        let op = match parse_operation(&method, path, &req) {
            Ok(op) => op,
            Err(resp) => return resp,
        };

        match op {
            AdOp::CreateDetector => self.handle_create_detector(&req, sec),
            AdOp::GetDetector(id) => self.handle_get_detector(&id),
            AdOp::UpdateDetector(id) => self.handle_update_detector(&id, &req, sec),
            AdOp::DeleteDetector(id) => self.handle_delete_detector(&id),
            AdOp::SearchDetectors => self.handle_search_detectors(),
            AdOp::CountDetectors => self.handle_count_detectors(),
            AdOp::MatchDetector => self.handle_match_detector(&req),
            AdOp::ValidateDetector(vtype) => self.handle_validate(&req, vtype.as_deref()),
            AdOp::SuggestDetector(stype) => self.handle_suggest(&req, &stype),
            AdOp::StartDetector(id) => self.handle_start_detector(&id, &req),
            AdOp::StopDetector(id) => self.handle_stop_detector(&id),
            AdOp::PreviewDetector(id) => self.handle_preview(id.as_deref(), &req),
            AdOp::ProfileDetector(id, types) => self.handle_profile(&id, types.as_deref(), sec),
            AdOp::SearchResults(idx) => self.handle_search_results(idx.as_deref(), &req, sec),
            AdOp::TopAnomalies(id) => self.handle_top_anomalies(&id, &req),
            AdOp::SearchTasks => self.handle_search_tasks(),
            AdOp::GetTask(id) => self.handle_get_task(&id),
            AdOp::DeleteTask(id) => self.handle_delete_task(&id),
            AdOp::Stats(node_id, stat) => self.handle_stats(node_id.as_deref(), stat.as_deref()),
        }
    }

    fn handle_create_detector(&self, req: &PluginRequest, sec: &SecurityContext) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        let mut detector = match parse_detector_json(&body, None) {
            Ok(d) => d,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        detector.creator = Some(sec.clone());
        match self.engine.create_detector(detector) {
            Ok(created) => json_response(201, &created.to_envelope_json()),
            Err(e) => error_response(400, "illegal_argument_exception", &e),
        }
    }

    fn handle_get_detector(&self, detector_id: &str) -> PluginResponse {
        match self.engine.get_detector(detector_id) {
            Some(detector) => json_response(200, &detector.to_envelope_json()),
            None => error_response(
                404,
                "status_exception",
                &format!("Can't find config with id: {detector_id}"),
            ),
        }
    }

    fn handle_update_detector(
        &self,
        detector_id: &str,
        req: &PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        let mut detector = match parse_detector_json(&body, Some(detector_id)) {
            Ok(d) => d,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        detector.creator = Some(sec.clone());
        match self.engine.update_detector(detector_id, detector) {
            Ok(updated) => json_response(200, &updated.to_envelope_json()),
            Err(e) if e.contains("Can't find detector") => {
                error_response(404, "resource_not_found_exception", &e)
            }
            Err(e) if e.starts_with("Job is running:") || e == "Historical is running" => {
                error_response(400, "status_exception", &e)
            }
            Err(e) => error_response(400, "illegal_argument_exception", &e),
        }
    }

    fn handle_delete_detector(&self, detector_id: &str) -> PluginResponse {
        match self.engine.delete_detector(detector_id) {
            Ok(removed) => {
                let mut obj = AdJson::object();
                obj.insert("_id", AdJson::string(removed.detector_id));
                obj.insert("result", AdJson::string("deleted"));
                json_response(200, &obj)
            }
            Err(e) => error_response(404, "resource_not_found_exception", &e),
        }
    }

    fn handle_search_detectors(&self) -> PluginResponse {
        let detectors = self.engine.list_detectors();
        let hits: Vec<AdJson> = detectors
            .iter()
            .map(|d| {
                let mut hit = AdJson::object();
                hit.insert("_id", AdJson::string(&d.detector_id));
                hit.insert("_source", d.to_json());
                hit
            })
            .collect();
        let mut total = AdJson::object();
        total.insert("value", AdJson::u64(detectors.len() as u64));
        total.insert("relation", AdJson::string("eq"));
        let mut hits_obj = AdJson::object();
        hits_obj.insert("total", total);
        hits_obj.insert("hits", AdJson::Array(hits));
        let mut resp = AdJson::object();
        resp.insert("hits", hits_obj);
        json_response(200, &resp)
    }

    fn handle_count_detectors(&self) -> PluginResponse {
        let count = self.engine.list_detectors().len() as u64;
        let mut resp = AdJson::object();
        resp.insert("count", AdJson::u64(count));
        json_response(200, &resp)
    }

    fn handle_match_detector(&self, req: &PluginRequest) -> PluginResponse {
        let name = req.query.get("name").map(String::as_str).unwrap_or("");
        let match_exists = self.engine.list_detectors().iter().any(|d| d.name == name);
        let mut resp = AdJson::object();
        resp.insert("match", AdJson::Bool(match_exists));
        json_response(200, &resp)
    }

    fn handle_validate(&self, req: &PluginRequest, vtype: Option<&str>) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        let mut resp = AdJson::object();
        match parse_detector_json(&body, None).and_then(|d| {
            validate_detector(&d)?;
            Ok(d)
        }) {
            Ok(_) => {
                resp.insert("valid", AdJson::Bool(true));
                if let Some(t) = vtype {
                    resp.insert("validation_type", AdJson::string(t));
                }
                json_response(200, &resp)
            }
            Err(reason) => {
                resp.insert("valid", AdJson::Bool(false));
                let mut err = AdJson::object();
                err.insert("message", AdJson::string(reason));
                if let Some(t) = vtype {
                    err.insert("validation_type", AdJson::string(t));
                }
                resp.insert("detector", err);
                json_response(200, &resp)
            }
        }
    }

    fn handle_suggest(&self, _req: &PluginRequest, suggest_type: &str) -> PluginResponse {
        let mut resp = AdJson::object();
        resp.insert("suggest_type", AdJson::string(suggest_type));
        let mut period = AdJson::object();
        period.insert("interval", AdJson::u64(1));
        period.insert("unit", AdJson::string("Minutes"));
        let mut interval = AdJson::object();
        interval.insert("period", period);
        resp.insert("detection_interval", interval);
        resp.insert("shingle_size", AdJson::u64(8));
        json_response(200, &resp)
    }

    fn handle_start_detector(&self, detector_id: &str, req: &PluginRequest) -> PluginResponse {
        let body = parse_json_body(&req.body).unwrap_or_else(|_| AdJson::object());
        let range = match (
            body.get("start_time").and_then(AdJson::as_u64),
            body.get("end_time").and_then(AdJson::as_u64),
        ) {
            (Some(start), Some(end)) => Some(DetectionDateRange {
                start_time_ms: start,
                end_time_ms: end,
            }),
            _ => None,
        };
        match self.engine.start_detector(detector_id, range) {
            Ok(task) => {
                let mut resp = AdJson::object();
                resp.insert("_id", AdJson::string(detector_id));
                resp.insert("task_id", AdJson::string(task.task_id));
                resp.insert("state", AdJson::string(task.state.as_str()));
                json_response(200, &resp)
            }
            Err(e) => error_response(404, "resource_not_found_exception", &e),
        }
    }

    fn handle_stop_detector(&self, detector_id: &str) -> PluginResponse {
        match self.engine.stop_detector(detector_id) {
            Ok(det) => {
                let mut resp = AdJson::object();
                resp.insert("_id", AdJson::string(det.detector_id));
                resp.insert("running", AdJson::Bool(det.running));
                json_response(200, &resp)
            }
            Err(e) => error_response(404, "resource_not_found_exception", &e),
        }
    }

    fn handle_preview(&self, detector_id: Option<&str>, req: &PluginRequest) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(v) => v,
            Err(e) => return error_response(400, "parsing_exception", &e),
        };
        let detector: AnomalyDetector = if let Some(id) = detector_id {
            match self.engine.get_detector(id) {
                Some(d) => d,
                None => {
                    return error_response(
                        404,
                        "resource_not_found_exception",
                        &format!("Can't find detector with id: {id}"),
                    );
                }
            }
        } else {
            let det_json = body.get("detector").unwrap_or(&body);
            match parse_detector_json(det_json, None) {
                Ok(d) => d,
                Err(e) => return error_response(400, "parsing_exception", &e),
            }
        };

        let samples: Vec<Vec<f64>> = body
            .get("samples")
            .and_then(AdJson::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|row| {
                        row.as_array()
                            .map(|vals| vals.iter().filter_map(AdJson::as_f64).collect::<Vec<_>>())
                    })
                    .collect()
            })
            .unwrap_or_else(|| (0..16).map(|i| vec![10.0 + (i as f64 * 0.1)]).collect());

        let rcf_cfg = detector.rcf_config();
        match self.engine.preview_detector(&rcf_cfg, &samples) {
            Ok(results) => {
                let items: Vec<AdJson> = results
                    .into_iter()
                    .map(|r| {
                        let mut item = AdJson::object();
                        item.insert("anomaly_score", AdJson::f64(r.anomaly_score));
                        item.insert("anomaly_grade", AdJson::f64(r.anomaly_grade));
                        item.insert("confidence", AdJson::f64(r.confidence));
                        item
                    })
                    .collect();
                let mut resp = AdJson::object();
                resp.insert("anomaly_result", AdJson::Array(items));
                json_response(200, &resp)
            }
            Err(e) => error_response(400, "illegal_argument_exception", &e),
        }
    }

    fn handle_profile(
        &self,
        detector_id: &str,
        types: Option<&str>,
        sec: &SecurityContext,
    ) -> PluginResponse {
        /// Points that a model needs before it is trained.
        const REQUIRED_SAMPLES: u64 = 32;
        let Some(det) = self.engine.get_detector(detector_id) else {
            return error_response(
                404,
                "resource_not_found_exception",
                &format!("Can't find detector with id: {detector_id}"),
            );
        };
        let latest = self.engine.list_tasks().into_iter().find(|task| {
            task.detector_id == detector_id && task.is_latest && task.detection_date_range.is_none()
        });
        let updates = self.engine.detector_total_updates(detector_id).unwrap_or(0);
        // A detector that was trained once, or that already scored something, is running.
        let scored = || {
            let enabled = det.enabled_time_ms.unwrap_or(0);
            let body = format!(
                r#"{{"size":1,"query":{{"bool":{{"filter":[{{"term":{{"detector_id":{}}}}},{{"range":{{"anomaly_score":{{"gt":0}}}}}},{{"range":{{"execution_end_time":{{"gte":{enabled}}}}}}}]}}}}}}"#,
                AdJson::string(detector_id).to_json_string()
            );
            let expression = det
                .result_index
                .clone()
                .unwrap_or_else(|| DEFAULT_RESULT_PATTERN.to_owned());
            match self.engine.search_results_raw(&expression, &body, sec) {
                Some(Ok(text)) => parse_json_body(text.as_bytes()).is_ok_and(|v| {
                    v.get("hits")
                        .and_then(|h| h.get("total"))
                        .and_then(|t| t.get("value"))
                        .and_then(AdJson::as_u64)
                        .unwrap_or(0)
                        > 0
                }),
                _ => !self
                    .engine
                    .search_results(Some(detector_id), None, 1)
                    .iter()
                    .all(|r| r.anomaly_score <= 0.0),
            }
        };
        let (state, trained) = if !det.running {
            ("DISABLED", false)
        } else if updates >= REQUIRED_SAMPLES || scored() {
            ("RUNNING", true)
        } else {
            ("INIT", false)
        };
        let tracked_bytes = self.engine.detector_tracked_bytes(detector_id).unwrap_or(0) as u64;
        let wanted: Vec<&str> = types
            .map(|list| list.split(',').map(str::trim).collect())
            .unwrap_or_default();
        let want = |name: &str| wanted.is_empty() || wanted.contains(&name);
        let mut resp = AdJson::object();
        if want("state") {
            resp.insert("state", AdJson::string(state));
        }
        if want("error")
            && let Some(error) = latest.and_then(|task| task.error)
        {
            resp.insert("error", AdJson::string(error));
        }
        let (last_cp_time, last_cp_error, refused) =
            self.engine.detector_checkpoint_status(detector_id);
        if (want("checkpoint") || want("state"))
            && let Some(ts) = last_cp_time
        {
            resp.insert("last_checkpoint_time", AdJson::u64(ts));
        }
        if (want("checkpoint") || want("error"))
            && let Some(err) = last_cp_error
        {
            resp.insert("last_checkpoint_error", AdJson::string(err));
        }
        if (want("checkpoint") || want("error")) && refused > 0 {
            resp.insert("skipped_entities_count", AdJson::u64(refused));
        }
        if !wanted.is_empty() {
            if wanted.contains(&"init_progress") && det.running {
                let mut progress = AdJson::object();
                if trained {
                    progress.insert("percentage", AdJson::string("100%"));
                    progress.insert("estimated_minutes_left", AdJson::u64(0));
                    progress.insert("needed_shingles", AdJson::u64(0));
                } else {
                    let seen = updates.min(REQUIRED_SAMPLES);
                    let needed = REQUIRED_SAMPLES - seen;
                    let percent = (100.0_f32 * seen as f32 / REQUIRED_SAMPLES as f32).min(100.0);
                    progress.insert("percentage", AdJson::string(format!("{percent:.0}%")));
                    progress.insert(
                        "estimated_minutes_left",
                        AdJson::u64(needed * det.detection_interval_minutes),
                    );
                    progress.insert("needed_shingles", AdJson::u64(needed));
                }
                resp.insert("init_progress", progress);
            }
            if wanted.contains(&"total_size_in_bytes") {
                resp.insert("total_size_in_bytes", AdJson::u64(tracked_bytes));
            }
            if wanted.contains(&"shingle_size") {
                resp.insert("shingle_size", AdJson::u64(det.shingle_size as u64));
            }
        }
        json_response(200, &resp)
    }

    fn handle_search_results(
        &self,
        result_index: Option<&str>,
        req: &PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        let expression = result_index.unwrap_or(DEFAULT_RESULT_PATTERN);
        let text = String::from_utf8_lossy(&req.body);
        let body = if text.trim().is_empty() {
            r#"{"query":{"match_all":{}}}"#
        } else {
            text.as_ref()
        };
        if let Some(answer) = self.engine.search_results_raw(expression, body, sec) {
            return match answer {
                Ok(text) => PluginResponse::json(200, text.into_bytes()),
                Err((status, text)) => PluginResponse::json(status, text.into_bytes()),
            };
        }
        let body = parse_json_body(&req.body).unwrap_or_else(|_| AdJson::object());
        let size = body.get("size").and_then(AdJson::as_u64).unwrap_or(100) as usize;
        let detector_id = body
            .get_str("detector_id")
            .or_else(|| req.query.get("detector_id").map(String::as_str));
        let results = self.engine.search_results(detector_id, result_index, size);
        let hits: Vec<AdJson> = results
            .iter()
            .map(|r| {
                let mut hit = AdJson::object();
                hit.insert("_index", AdJson::string(&r.result_index));
                hit.insert("_source", self.engine.result_document(r));
                hit
            })
            .collect();
        let mut total = AdJson::object();
        total.insert("value", AdJson::u64(results.len() as u64));
        total.insert("relation", AdJson::string("eq"));
        let mut hits_obj = AdJson::object();
        hits_obj.insert("total", total);
        hits_obj.insert("hits", AdJson::Array(hits));
        let mut resp = AdJson::object();
        resp.insert("hits", hits_obj);
        json_response(200, &resp)
    }

    fn handle_top_anomalies(&self, detector_id: &str, req: &PluginRequest) -> PluginResponse {
        if self.engine.get_detector(detector_id).is_none() {
            return error_response(
                404,
                "resource_not_found_exception",
                &format!("Can't find detector with id: {detector_id}"),
            );
        }
        let body = parse_json_body(&req.body).unwrap_or_else(|_| AdJson::object());
        let size = body.get("size").and_then(AdJson::as_u64).unwrap_or(10) as usize;
        let anomalies = self.engine.top_anomalies(detector_id, size);
        let mut resp = AdJson::object();
        resp.insert(
            "anomaly_results",
            AdJson::Array(
                anomalies
                    .iter()
                    .map(|r| self.engine.result_document(r))
                    .collect(),
            ),
        );
        json_response(200, &resp)
    }

    fn handle_search_tasks(&self) -> PluginResponse {
        let tasks = self.engine.list_tasks();
        let hits: Vec<AdJson> = tasks
            .iter()
            .map(|t| {
                let mut hit = AdJson::object();
                hit.insert("_id", AdJson::string(&t.task_id));
                hit.insert("_source", t.to_json());
                hit
            })
            .collect();
        let mut total = AdJson::object();
        total.insert("value", AdJson::u64(tasks.len() as u64));
        total.insert("relation", AdJson::string("eq"));
        let mut hits_obj = AdJson::object();
        hits_obj.insert("total", total);
        hits_obj.insert("hits", AdJson::Array(hits));
        let mut resp = AdJson::object();
        resp.insert("hits", hits_obj);
        json_response(200, &resp)
    }

    fn handle_get_task(&self, task_id: &str) -> PluginResponse {
        match self.engine.get_task(task_id) {
            Some(task) => json_response(200, &task.to_json()),
            None => error_response(
                404,
                "resource_not_found_exception",
                &format!("Can't find task with id: {task_id}"),
            ),
        }
    }

    fn handle_delete_task(&self, task_id: &str) -> PluginResponse {
        match self.engine.delete_task(task_id) {
            Ok(task) => {
                let mut resp = AdJson::object();
                resp.insert("_id", AdJson::string(task.task_id));
                resp.insert("result", AdJson::string("deleted"));
                json_response(200, &resp)
            }
            Err(e) => error_response(404, "resource_not_found_exception", &e),
        }
    }

    fn handle_stats(&self, node_id: Option<&str>, stat: Option<&str>) -> PluginResponse {
        let stats_json = self.engine.stats().to_json();
        let mut resp = AdJson::object();
        let filtered = if let Some(stat_key) = stat {
            let mut single = AdJson::object();
            if let Some(val) = stats_json.get(stat_key) {
                single.insert(stat_key, val.clone());
            }
            single
        } else {
            stats_json
        };
        if let Some(nid) = node_id {
            let mut nodes = AdJson::object();
            nodes.insert(nid, filtered);
            resp.insert("nodes", nodes);
        } else {
            resp = filtered;
        }
        json_response(200, &resp)
    }
}

enum AdOp {
    CreateDetector,
    GetDetector(String),
    UpdateDetector(String),
    DeleteDetector(String),
    SearchDetectors,
    CountDetectors,
    MatchDetector,
    ValidateDetector(Option<String>),
    SuggestDetector(String),
    StartDetector(String),
    StopDetector(String),
    PreviewDetector(Option<String>),
    ProfileDetector(String, Option<String>),
    SearchResults(Option<String>),
    TopAnomalies(String),
    SearchTasks,
    GetTask(String),
    DeleteTask(String),
    Stats(Option<String>, Option<String>),
}

fn parse_operation(method: &str, path: &str, req: &PluginRequest) -> Result<AdOp, PluginResponse> {
    let segs: Vec<&str> = path.trim_matches('/').split('/').collect();
    let param = |name: &str| req.path_params.get(name).cloned();

    match (method, segs.as_slice()) {
        ("GET", ["_plugins", "_anomaly_detection", "stats"]) => Ok(AdOp::Stats(None, None)),
        ("GET", ["_plugins", "_anomaly_detection", "stats", _]) => {
            Ok(AdOp::Stats(None, param("stat")))
        }
        ("GET", ["_plugins", "_anomaly_detection", _, "stats"]) => {
            Ok(AdOp::Stats(param("node_id"), None))
        }
        ("GET", ["_plugins", "_anomaly_detection", _, "stats", _]) => {
            Ok(AdOp::Stats(param("node_id"), param("stat")))
        }
        ("POST", ["_plugins", "_anomaly_detection", "detectors"]) => Ok(AdOp::CreateDetector),
        ("GET" | "POST", ["_plugins", "_anomaly_detection", "detectors", "_search"]) => {
            Ok(AdOp::SearchDetectors)
        }
        ("GET" | "POST", ["_plugins", "_anomaly_detection", "detectors", "_count"]) => {
            Ok(AdOp::CountDetectors)
        }
        ("GET", ["_plugins", "_anomaly_detection", "detectors", "_match"]) => {
            Ok(AdOp::MatchDetector)
        }
        ("POST", ["_plugins", "_anomaly_detection", "detectors", "_validate"]) => {
            Ok(AdOp::ValidateDetector(None))
        }
        (
            "POST",
            [
                "_plugins",
                "_anomaly_detection",
                "detectors",
                "_validate",
                _,
            ],
        ) => Ok(AdOp::ValidateDetector(param("validation_type"))),
        ("POST", ["_plugins", "_anomaly_detection", "detectors", "_suggest", _]) => Ok(
            AdOp::SuggestDetector(param("suggest_type").unwrap_or_default()),
        ),
        ("POST", ["_plugins", "_anomaly_detection", "detectors", "_preview"]) => {
            Ok(AdOp::PreviewDetector(None))
        }
        (
            "GET" | "POST",
            [
                "_plugins",
                "_anomaly_detection",
                "detectors",
                "results",
                "_search",
            ],
        ) => Ok(AdOp::SearchResults(None)),
        (
            "GET" | "POST",
            [
                "_plugins",
                "_anomaly_detection",
                "detectors",
                "results",
                "_search",
                _,
            ],
        ) => Ok(AdOp::SearchResults(param("result_index"))),
        (
            "POST",
            [
                "_plugins",
                "_anomaly_detection",
                "detectors",
                "results",
                "_topAnomalies",
                _,
            ],
        ) => Ok(AdOp::TopAnomalies(param("detector_id").unwrap_or_default())),
        (
            "POST",
            [
                "_plugins",
                "_anomaly_detection",
                "detectors",
                "tasks",
                "_search",
            ],
        ) => Ok(AdOp::SearchTasks),
        ("GET", ["_plugins", "_anomaly_detection", "detectors", "tasks", _]) => {
            Ok(AdOp::GetTask(param("task_id").unwrap_or_default()))
        }
        ("DELETE", ["_plugins", "_anomaly_detection", "detectors", "tasks", _]) => {
            Ok(AdOp::DeleteTask(param("task_id").unwrap_or_default()))
        }
        ("POST", ["_plugins", "_anomaly_detection", "detectors", _, "_start"]) => Ok(
            AdOp::StartDetector(param("detector_id").unwrap_or_default()),
        ),
        ("POST", ["_plugins", "_anomaly_detection", "detectors", _, "_stop"]) => {
            Ok(AdOp::StopDetector(param("detector_id").unwrap_or_default()))
        }
        ("POST", ["_plugins", "_anomaly_detection", "detectors", _, "_preview"]) => {
            Ok(AdOp::PreviewDetector(param("detector_id")))
        }
        ("GET", ["_plugins", "_anomaly_detection", "detectors", _, "_profile"]) => Ok(
            AdOp::ProfileDetector(param("detector_id").unwrap_or_default(), None),
        ),
        (
            "GET",
            [
                "_plugins",
                "_anomaly_detection",
                "detectors",
                _,
                "_profile",
                _,
            ],
        ) => Ok(AdOp::ProfileDetector(
            param("detector_id").unwrap_or_default(),
            param("types"),
        )),
        ("GET", ["_plugins", "_anomaly_detection", "detectors", _]) => {
            Ok(AdOp::GetDetector(param("detector_id").unwrap_or_default()))
        }
        ("PUT", ["_plugins", "_anomaly_detection", "detectors", _]) => Ok(AdOp::UpdateDetector(
            param("detector_id").unwrap_or_default(),
        )),
        ("DELETE", ["_plugins", "_anomaly_detection", "detectors", _]) => Ok(AdOp::DeleteDetector(
            param("detector_id").unwrap_or_default(),
        )),
        _ => Err(error_response(
            404,
            "resource_not_found_exception",
            &format!("unsupported anomaly detection endpoint: {method} {path}"),
        )),
    }
}

fn authorize(sec: &SecurityContext, read_only: bool) -> Result<(), String> {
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
    let admins = [
        "all_access",
        "admin",
        "security_manager",
        "anomaly_full_access",
        "ad_admin",
        "cluster_manager",
    ];
    if roles.iter().any(|r| admins.contains(&r.as_str())) {
        return Ok(());
    }
    if read_only {
        let readers = [
            "read",
            "viewer",
            "anomaly_read_access",
            "readonly",
            "read_only",
        ];
        if roles.iter().any(|r| readers.contains(&r.as_str())) {
            return Ok(());
        }
    }
    roles.sort();
    Err(format!(
        "principal [{}] is not authorized for anomaly detection operations with roles {:?}",
        sec.principal.username, roles
    ))
}

fn json_response(status: u16, value: &AdJson) -> PluginResponse {
    PluginResponse::json(status, value.to_json_string().into_bytes())
}

fn error_response(status: u16, kind: &str, reason: &str) -> PluginResponse {
    let mut root_cause_item = AdJson::object();
    root_cause_item.insert("type", AdJson::string(kind));
    root_cause_item.insert("reason", AdJson::string(reason));
    let mut err = AdJson::object();
    err.insert("root_cause", AdJson::Array(vec![root_cause_item]));
    err.insert("type", AdJson::string(kind));
    err.insert("reason", AdJson::string(reason));
    let mut body = AdJson::object();
    body.insert("error", err);
    body.insert("status", AdJson::u64(u64::from(status)));
    json_response(status, &body)
}
