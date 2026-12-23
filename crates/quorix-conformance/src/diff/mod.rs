//! OpenSearch 3.10.1 differential golden diff engine.
//!
//! Replays identical sequences of HTTP requests side-by-side against a target
//! OpenSearch 3.10.1 instance and a Quorix node, masking only genuinely non-deterministic
//! fields while strictly verifying HTTP status codes, media types, error types, hit ordering,
//! `_source` documents, analysis tokens, and BM25 `_score` / `max_score` within `< 1e-5`.

pub mod suite;

use std::collections::BTreeSet;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::client::{ConformanceHttpClient, HttpRequest, HttpResponse};

/// Maximum permitted absolute delta between OpenSearch 3.10.1 and Quorix BM25 scores.
pub const BM25_SCORE_TOLERANCE: f64 = 1e-5;

/// Comparison strictness for JSON object fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffMode {
    /// Both objects must contain the exact same unmasked keys and matching values.
    Strict,
    /// Every unmasked key emitted by Quorix must exist in OpenSearch and match, while
    /// OpenSearch may include additional optional metadata keys (e.g. `provided_name`,
    /// `version.created`). Arrays (including `hits.hits` ordering), `_source` objects,
    /// `tokens`, `error.type`, and `status` are still compared strictly.
    #[default]
    SubsetParity,
}

/// Configuration specifying which genuinely non-deterministic fields are masked during diffing.
///
/// Never masked by default: `version.number`, `version.distribution`, `version.lucene_version`,
/// `error.type`, `status`, `found`, `result`, `hits.total`, `hits.hits[*]._id`,
/// `hits.hits[*]._index`, `hits.hits[*]._source`, `hits.hits[*]._score`, `hits.max_score`,
/// `count`, and `tokens[*].{token,start_offset,end_offset,position}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffMaskConfig {
    /// Exact field names masked anywhere outside `_source` and `tokens`.
    pub masked_keys: BTreeSet<String>,
    /// Dotted JSON paths masked for this step (e.g. `$.name`, `$.settings.index.uuid`).
    pub masked_paths: BTreeSet<String>,
    /// When `true`, also mask `_seq_no` and `_primary_term` (per-step opt-in only).
    pub mask_seq_no_and_primary_term: bool,
    /// When `true`, normalize `_shards` by verifying `failed == 0` and `successful >= 1`
    /// while ignoring shard counts/internal metadata differences.
    pub verify_shards_invariants: bool,
    /// When `true`, ignore dynamic node map keys under `$.nodes` and `$._nodes`.
    pub normalize_node_map_keys: bool,
    /// When `true`, compare `$._score` and `$.*.max_score` numerically using `score_tolerance`.
    pub compare_bm25_scores: bool,
    /// Strict BM25 tolerance (`|opensearch - quorix| < score_tolerance`).
    pub score_tolerance: f64,
    /// Object comparison mode (`Strict` or `SubsetParity`).
    pub mode: DiffMode,
    /// When `true`, check `content-type` media type equality (ignoring charset/parameters).
    pub check_content_type: bool,
    /// When `true`, skip body comparison (e.g. `HEAD` requests).
    pub ignore_body: bool,
    /// When `true`, compare non-JSON body strictly line-for-line after trimming trailing whitespace.
    pub strict_text_body: bool,
}

impl Default for DiffMaskConfig {
    fn default() -> Self {
        let masked_keys = [
            "took",
            "cluster_uuid",
            "node_id",
            "uuid",
            "index_uuid",
            "creation_date",
            "creation_date_string",
            "build_hash",
            "build_date",
            "cluster_name",
            "timestamp",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();

        let masked_paths = [
            "$.name",
            "$.nodes.*.name",
            "$.nodes.*.settings.node.name",
            "$.nodes.*.process.uptime",
            "$.nodes.*.process.uptime_in_millis",
            "$.nodes.*.jvm.uptime",
            "$.nodes.*.jvm.uptime_in_millis",
            "$[0].name",
            "$[0].node",
            "$[0].cluster",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();

        Self {
            masked_keys,
            masked_paths,
            mask_seq_no_and_primary_term: false,
            verify_shards_invariants: true,
            normalize_node_map_keys: true,
            compare_bm25_scores: true,
            score_tolerance: BM25_SCORE_TOLERANCE,
            mode: DiffMode::SubsetParity,
            check_content_type: true,
            ignore_body: false,
            strict_text_body: false,
        }
    }
}

impl DiffMaskConfig {
    /// Enables strict key-set equality on both sides.
    #[must_use]
    pub const fn strict(mut self) -> Self {
        self.mode = DiffMode::Strict;
        self
    }

    /// Opts this step into masking `_seq_no` and `_primary_term`.
    #[must_use]
    pub const fn mask_seq_no_and_primary_term(mut self) -> Self {
        self.mask_seq_no_and_primary_term = true;
        self
    }

    /// Adds an extra dotted JSON path mask (e.g. `$.settings.index.number_of_shards`).
    #[must_use]
    pub fn mask_path(mut self, path: impl Into<String>) -> Self {
        self.masked_paths.insert(path.into());
        self
    }

    /// Adds an extra key name to mask outside `_source` and `tokens`.
    #[must_use]
    pub fn mask_key(mut self, key: impl Into<String>) -> Self {
        self.masked_keys.insert(key.into());
        self
    }

    /// Skips body diffing (for `HEAD` requests).
    #[must_use]
    pub const fn ignore_body(mut self) -> Self {
        self.ignore_body = true;
        self
    }

    /// Overrides BM25 score comparison tolerance.
    #[must_use]
    pub const fn with_score_tolerance(mut self, tolerance: f64) -> Self {
        self.score_tolerance = tolerance;
        self
    }

    /// Returns `true` if `key` at `path` should be skipped during diffing.
    #[must_use]
    pub fn is_masked(&self, key: &str, path: &str, inside_strict_subtree: bool) -> bool {
        if inside_strict_subtree {
            return false;
        }
        if self.mask_seq_no_and_primary_term && matches!(key, "_seq_no" | "_primary_term") {
            return true;
        }
        if self.masked_keys.contains(key) {
            return true;
        }
        if self.masked_paths.contains(path) {
            return true;
        }
        // Wildcard match for `$.nodes.*.name` etc.
        self.masked_paths
            .iter()
            .any(|pattern| path_matches_pattern(pattern, path))
    }
}

fn path_matches_pattern(pattern: &str, path: &str) -> bool {
    if !pattern.contains('*') {
        return pattern == path;
    }
    let pat_parts: Vec<&str> = pattern.split('.').collect();
    let path_parts: Vec<&str> = path.split('.').collect();
    if pat_parts.len() != path_parts.len() {
        return false;
    }
    pat_parts
        .iter()
        .zip(path_parts.iter())
        .all(|(p, a)| *p == "*" || *p == *a)
}

/// Single field-level mismatch produced by the differential diff engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffMismatch {
    /// Human-readable step name where the mismatch occurred.
    pub step: String,
    /// Dotted/indexed JSON or HTTP field path (e.g. `$.status`, `$.hits.hits[0]._score`).
    pub field_path: String,
    /// Value observed from OpenSearch 3.10.1 (formatted or JSON value).
    pub opensearch_value: String,
    /// Value observed from Quorix (formatted or JSON value).
    pub quorix_value: String,
    /// Numeric delta for floating-point mismatches (e.g. BM25 `_score`).
    pub delta: Option<f64>,
    /// Compact unified field-level diff string.
    pub unified_diff: String,
}

impl DiffMismatch {
    /// Constructs a mismatch and formats a compact unified field-level diff.
    #[must_use]
    pub fn new(
        step: impl Into<String>,
        field_path: impl Into<String>,
        opensearch_value: impl Into<String>,
        quorix_value: impl Into<String>,
        delta: Option<f64>,
    ) -> Self {
        let step = step.into();
        let field_path = field_path.into();
        let opensearch_value = opensearch_value.into();
        let quorix_value = quorix_value.into();
        let mut unified_diff = String::new();
        let _ = writeln!(unified_diff, "--- opensearch:{step} {field_path}");
        let _ = writeln!(unified_diff, "+++ quorix:{step} {field_path}");
        let _ = writeln!(unified_diff, "- {opensearch_value}");
        let _ = writeln!(unified_diff, "+ {quorix_value}");
        if let Some(d) = delta {
            let _ = writeln!(unified_diff, "@ delta={d:.8e}");
        }
        Self {
            step,
            field_path,
            opensearch_value,
            quorix_value,
            delta,
            unified_diff,
        }
    }
}

/// Recorded BM25 score comparison for a single hit or `max_score`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreComparison {
    pub step: String,
    pub field_path: String,
    pub doc_id: Option<String>,
    pub opensearch_score: f64,
    pub quorix_score: f64,
    pub delta: f64,
}

/// Outcome of comparing a single differential HTTP step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DifferentialStepResult {
    pub step: String,
    pub method: String,
    pub path: String,
    pub opensearch_status: u16,
    pub quorix_status: u16,
    pub passed: bool,
    pub mismatches: Vec<DiffMismatch>,
    pub scores: Vec<ScoreComparison>,
    pub max_score_delta: f64,
}

/// Aggregated report for a full differential golden-diff suite run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DifferentialReport {
    pub opensearch_url: String,
    pub quorix_url: String,
    pub steps_total: usize,
    pub steps_passed: usize,
    pub steps_failed: usize,
    pub max_score_delta: f64,
    pub score_tolerance: f64,
    pub score_comparisons: Vec<ScoreComparison>,
    pub steps: Vec<DifferentialStepResult>,
}

impl DifferentialReport {
    /// Returns `true` when every step passed and `max_score_delta < score_tolerance`.
    #[must_use]
    pub fn is_green(&self) -> bool {
        self.steps_failed == 0 && self.max_score_delta < self.score_tolerance
    }

    /// Formats a concise human-readable report including the BM25 score table and unified diffs.
    #[must_use]
    pub fn to_summary_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "Quorix vs OpenSearch 3.10.1 Differential Golden Diff");
        let _ = writeln!(out, "  OpenSearch: {}", self.opensearch_url);
        let _ = writeln!(out, "  Quorix:     {}", self.quorix_url);
        let _ = writeln!(
            out,
            "  Steps:      {} passed / {} total ({} failed)",
            self.steps_passed, self.steps_total, self.steps_failed
        );
        let _ = writeln!(
            out,
            "  BM25 delta: max={:.8e} (tolerance < {:.1e})",
            self.max_score_delta, self.score_tolerance
        );
        let _ = writeln!(out);

        for step in &self.steps {
            let tag = if step.passed { "PASS" } else { "FAIL" };
            let _ = writeln!(
                out,
                "[{tag}] {} ({} {}) [os={} qx={}]",
                step.step, step.method, step.path, step.opensearch_status, step.quorix_status
            );
            for mm in &step.mismatches {
                for line in mm.unified_diff.lines() {
                    let _ = writeln!(out, "    {line}");
                }
            }
        }

        if !self.score_comparisons.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "BM25 Score Comparison Table:");
            let _ = writeln!(
                out,
                "  {:<36} {:<10} {:>12} {:>12} {:>12}",
                "Step", "DocID", "OpenSearch", "Quorix", "Delta"
            );
            for sc in &self.score_comparisons {
                let doc = sc.doc_id.as_deref().unwrap_or("max_score");
                let _ = writeln!(
                    out,
                    "  {:<36} {:<10} {:>12.7} {:>12.7} {:>12.2e}",
                    truncate(&sc.step, 36),
                    truncate(doc, 10),
                    sc.opensearch_score,
                    sc.quorix_score,
                    sc.delta
                );
            }
        }

        out
    }
}

fn truncate(s: &str, max_len: usize) -> String {
    if s.chars().count() <= max_len {
        s.to_owned()
    } else {
        s.chars()
            .take(max_len.saturating_sub(1))
            .collect::<String>()
            + "…"
    }
}

/// Output of [`diff_json_responses`].
#[derive(Debug, Clone, Default)]
pub struct JsonDiffOutput {
    pub mismatches: Vec<DiffMismatch>,
    pub scores: Vec<ScoreComparison>,
    pub max_score_delta: f64,
}

/// Diffs two JSON values structurally under `config`, recording all mismatches and BM25 deltas.
#[must_use]
pub fn diff_json_responses(
    step: &str,
    opensearch: &Value,
    quorix: &Value,
    config: &DiffMaskConfig,
) -> JsonDiffOutput {
    let mut out = JsonDiffOutput::default();
    diff_value(step, "$", opensearch, quorix, config, false, None, &mut out);
    out
}

/// Diffs two HTTP responses (status code, `content-type` media type, and body).
#[must_use]
pub fn diff_http_responses(
    step: &str,
    opensearch: &HttpResponse,
    quorix: &HttpResponse,
    config: &DiffMaskConfig,
) -> JsonDiffOutput {
    let mut out = JsonDiffOutput::default();

    if opensearch.status != quorix.status {
        out.mismatches.push(DiffMismatch::new(
            step,
            "http.status",
            opensearch.status.to_string(),
            quorix.status.to_string(),
            None,
        ));
    }

    if config.check_content_type && !config.ignore_body {
        let os_ct = normalize_media_type(opensearch.header("content-type"));
        let qx_ct = normalize_media_type(quorix.header("content-type"));
        if os_ct != qx_ct {
            out.mismatches.push(DiffMismatch::new(
                step,
                "http.headers.content-type",
                os_ct.as_deref().unwrap_or("<missing>"),
                qx_ct.as_deref().unwrap_or("<missing>"),
                None,
            ));
        }
    }

    if config.ignore_body {
        return out;
    }

    let os_empty = opensearch.body.is_empty();
    let qx_empty = quorix.body.is_empty();
    if os_empty && qx_empty {
        return out;
    }

    let os_json = opensearch.body_json();
    let qx_json = quorix.body_json();

    match (os_json, qx_json) {
        (Some(os_val), Some(qx_val)) => {
            diff_value(step, "$", &os_val, &qx_val, config, false, None, &mut out);
        }
        (None, None) => {
            let os_text = opensearch.body_text();
            let qx_text = quorix.body_text();
            if config.strict_text_body && os_text.trim() != qx_text.trim() {
                out.mismatches.push(DiffMismatch::new(
                    step,
                    "http.body",
                    os_text.trim(),
                    qx_text.trim(),
                    None,
                ));
            } else if os_text.trim().is_empty() != qx_text.trim().is_empty() {
                out.mismatches.push(DiffMismatch::new(
                    step,
                    "http.body",
                    if os_text.trim().is_empty() {
                        "<empty>"
                    } else {
                        "<non-empty>"
                    },
                    if qx_text.trim().is_empty() {
                        "<empty>"
                    } else {
                        "<non-empty>"
                    },
                    None,
                ));
            }
        }
        _ => {
            out.mismatches.push(DiffMismatch::new(
                step,
                "http.body",
                truncate(&opensearch.body_text(), 240),
                truncate(&quorix.body_text(), 240),
                None,
            ));
        }
    }

    out
}

fn normalize_media_type(raw: Option<&str>) -> Option<String> {
    raw.map(|v| {
        v.split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase()
    })
}

#[allow(clippy::too_many_arguments)]
fn diff_value(
    step: &str,
    path: &str,
    os_val: &Value,
    qx_val: &Value,
    config: &DiffMaskConfig,
    inside_strict_subtree: bool,
    current_doc_id: Option<&str>,
    out: &mut JsonDiffOutput,
) {
    let key = last_segment_key(path);

    // Handle BM25 score fields with strict numeric tolerance.
    if config.compare_bm25_scores && matches!(key, "_score" | "max_score") {
        match (os_val, qx_val) {
            (Value::Null, Value::Null) => return,
            (Value::Number(os_n), Value::Number(qx_n)) => {
                if let (Some(os_f), Some(qx_f)) = (os_n.as_f64(), qx_n.as_f64()) {
                    let delta = (os_f - qx_f).abs();
                    if delta > out.max_score_delta {
                        out.max_score_delta = delta;
                    }
                    out.scores.push(ScoreComparison {
                        step: step.to_owned(),
                        field_path: path.to_owned(),
                        doc_id: current_doc_id.map(str::to_owned),
                        opensearch_score: os_f,
                        quorix_score: qx_f,
                        delta,
                    });
                    if delta.is_nan() || delta >= config.score_tolerance {
                        out.mismatches.push(DiffMismatch::new(
                            step,
                            path,
                            format!("{os_f:.9}"),
                            format!("{qx_f:.9}"),
                            Some(delta),
                        ));
                    }
                    return;
                }
            }
            _ => {
                out.mismatches.push(DiffMismatch::new(
                    step,
                    path,
                    os_val.to_string(),
                    qx_val.to_string(),
                    None,
                ));
                return;
            }
        }
    }

    // Handle `_shards` invariant check (`failed == 0`, `successful >= 1`).
    if config.verify_shards_invariants
        && key == "_shards"
        && !inside_strict_subtree
        && let (Some(os_obj), Some(qx_obj)) = (os_val.as_object(), qx_val.as_object())
    {
        check_shards_invariant(step, path, "opensearch", os_obj, out);
        check_shards_invariant(step, path, "quorix", qx_obj, out);
        return;
    }

    // Handle dynamic node map keys under `$.nodes` / `$._nodes`.
    if config.normalize_node_map_keys
        && !inside_strict_subtree
        && matches!(path, "$.nodes" | "$._nodes")
        && let (Some(os_obj), Some(qx_obj)) = (os_val.as_object(), qx_val.as_object())
    {
        if path == "$.nodes" {
            let mut os_entries: Vec<(&String, &Value)> = os_obj.iter().collect();
            let mut qx_entries: Vec<(&String, &Value)> = qx_obj.iter().collect();
            os_entries.sort_by_key(|(k, _)| *k);
            qx_entries.sort_by_key(|(k, _)| *k);
            if os_entries.len() != qx_entries.len() {
                out.mismatches.push(DiffMismatch::new(
                    step,
                    path,
                    format!("{} node(s)", os_entries.len()),
                    format!("{} node(s)", qx_entries.len()),
                    None,
                ));
                return;
            }
            for (idx, ((_, os_v), (_, qx_v))) in os_entries.into_iter().zip(qx_entries).enumerate()
            {
                let sub_path = format!("{path}.*[{idx}]");
                diff_value(step, &sub_path, os_v, qx_v, config, false, None, out);
            }
            return;
        }
        // For `$._nodes`, verify `total >= 1`, `successful >= 1`, `failed == 0`.
        check_shards_invariant(step, path, "opensearch", os_obj, out);
        check_shards_invariant(step, path, "quorix", qx_obj, out);
        return;
    }

    match (os_val, qx_val) {
        (Value::Null, Value::Null) => {}
        (Value::Bool(a), Value::Bool(b)) if a == b => {}
        (Value::String(a), Value::String(b)) if a == b => {}
        (Value::Number(a), Value::Number(b)) => {
            if a == b {
                return;
            }
            if let (Some(af), Some(bf)) = (a.as_f64(), b.as_f64())
                && (af - bf).abs() == 0.0
            {
                return;
            }
            out.mismatches.push(DiffMismatch::new(
                step,
                path,
                a.to_string(),
                b.to_string(),
                None,
            ));
        }
        (Value::Array(os_arr), Value::Array(qx_arr)) => {
            if os_arr.len() != qx_arr.len() {
                out.mismatches.push(DiffMismatch::new(
                    step,
                    format!("{path}.length"),
                    os_arr.len().to_string(),
                    qx_arr.len().to_string(),
                    None,
                ));
            }
            let min_len = os_arr.len().min(qx_arr.len());
            for i in 0..min_len {
                let elem_path = format!("{path}[{i}]");
                let elem_doc_id = qx_arr[i]
                    .get("_id")
                    .or_else(|| os_arr[i].get("_id"))
                    .and_then(Value::as_str)
                    .or(current_doc_id);
                let elem_strict = inside_strict_subtree || key == "tokens";
                diff_value(
                    step,
                    &elem_path,
                    &os_arr[i],
                    &qx_arr[i],
                    config,
                    elem_strict,
                    elem_doc_id,
                    out,
                );
            }
        }
        (Value::Object(os_obj), Value::Object(qx_obj)) => {
            let strict_children = inside_strict_subtree || key == "_source";
            let object_mode = if strict_children {
                DiffMode::Strict
            } else {
                config.mode
            };

            let all_keys: BTreeSet<&String> = match object_mode {
                DiffMode::Strict => os_obj.keys().chain(qx_obj.keys()).collect(),
                DiffMode::SubsetParity => qx_obj.keys().collect(),
            };

            for k in all_keys {
                let child_path = format!("{path}.{k}");
                if config.is_masked(k, &child_path, strict_children) {
                    continue;
                }
                match (os_obj.get(k), qx_obj.get(k)) {
                    (Some(os_child), Some(qx_child)) => {
                        let doc_id = qx_obj
                            .get("_id")
                            .or_else(|| os_obj.get("_id"))
                            .and_then(Value::as_str)
                            .or(current_doc_id);
                        diff_value(
                            step,
                            &child_path,
                            os_child,
                            qx_child,
                            config,
                            strict_children,
                            doc_id,
                            out,
                        );
                    }
                    (Some(os_child), None) => {
                        out.mismatches.push(DiffMismatch::new(
                            step,
                            &child_path,
                            os_child.to_string(),
                            "<missing>",
                            None,
                        ));
                    }
                    (None, Some(qx_child)) => {
                        out.mismatches.push(DiffMismatch::new(
                            step,
                            &child_path,
                            "<missing>",
                            qx_child.to_string(),
                            None,
                        ));
                    }
                    (None, None) => {}
                }
            }
        }
        _ => {
            out.mismatches.push(DiffMismatch::new(
                step,
                path,
                os_val.to_string(),
                qx_val.to_string(),
                None,
            ));
        }
    }
}

fn check_shards_invariant(
    step: &str,
    path: &str,
    side: &str,
    obj: &Map<String, Value>,
    out: &mut JsonDiffOutput,
) {
    let failed = obj.get("failed").and_then(Value::as_u64);
    let successful = obj.get("successful").and_then(Value::as_u64);

    if failed != Some(0) {
        out.mismatches.push(DiffMismatch::new(
            step,
            format!("{path}.failed ({side})"),
            if side == "opensearch" {
                format!("{failed:?}")
            } else {
                "0".to_owned()
            },
            if side == "quorix" {
                format!("{failed:?}")
            } else {
                "0".to_owned()
            },
            None,
        ));
    }
    if successful.is_none_or(|s| s < 1) {
        out.mismatches.push(DiffMismatch::new(
            step,
            format!("{path}.successful ({side})"),
            if side == "opensearch" {
                format!("{successful:?}")
            } else {
                ">= 1".to_owned()
            },
            if side == "quorix" {
                format!("{successful:?}")
            } else {
                ">= 1".to_owned()
            },
            None,
        ));
    }
}

fn last_segment_key(path: &str) -> &str {
    let after_dot = path.rsplit('.').next().unwrap_or(path);
    after_dot.split('[').next().unwrap_or(after_dot)
}

/// One HTTP request step inside a [`DifferentialScenario`].
#[derive(Debug, Clone)]
pub struct DifferentialStep {
    pub name: String,
    pub request: HttpRequest,
    pub mask: DiffMaskConfig,
}

impl DifferentialStep {
    /// Creates a new differential step with default [`DiffMaskConfig`].
    #[must_use]
    pub fn new(name: impl Into<String>, request: HttpRequest) -> Self {
        Self {
            name: name.into(),
            request,
            mask: DiffMaskConfig::default(),
        }
    }

    /// Replaces the step's [`DiffMaskConfig`].
    #[must_use]
    pub fn with_mask(mut self, mask: DiffMaskConfig) -> Self {
        self.mask = mask;
        self
    }
}

/// Ordered sequence of differential HTTP steps to replay against both targets.
#[derive(Debug, Clone)]
pub struct DifferentialScenario {
    pub name: String,
    pub steps: Vec<DifferentialStep>,
}

/// Replays identical [`DifferentialScenario`]s against OpenSearch 3.10.1 and Quorix.
#[derive(Debug, Clone)]
pub struct DifferentialRunner {
    opensearch_url: String,
    quorix_url: String,
    opensearch_client: ConformanceHttpClient,
    quorix_client: ConformanceHttpClient,
}

impl DifferentialRunner {
    /// Creates a new runner targeting `opensearch_url` and `quorix_url`.
    #[must_use]
    pub fn new(opensearch_url: impl Into<String>, quorix_url: impl Into<String>) -> Self {
        let opensearch_url = opensearch_url.into();
        let quorix_url = quorix_url.into();
        let opensearch_client = ConformanceHttpClient::new(&opensearch_url);
        let quorix_client = ConformanceHttpClient::new(&quorix_url);
        Self {
            opensearch_url,
            quorix_url,
            opensearch_client,
            quorix_client,
        }
    }

    /// Executes every step in `scenario` sequentially against both targets and collects diffs.
    pub async fn run(&self, scenario: &DifferentialScenario) -> DifferentialReport {
        let mut step_results = Vec::with_capacity(scenario.steps.len());
        let mut all_scores = Vec::new();
        let mut max_score_delta = 0.0_f64;
        let mut steps_passed = 0usize;
        let mut steps_failed = 0usize;

        for step in &scenario.steps {
            let os_res = self.opensearch_client.send(&step.request).await;
            let qx_res = self.quorix_client.send(&step.request).await;

            match (os_res, qx_res) {
                (Ok(os_resp), Ok(qx_resp)) => {
                    let diff = diff_http_responses(&step.name, &os_resp, &qx_resp, &step.mask);
                    if diff.max_score_delta > max_score_delta {
                        max_score_delta = diff.max_score_delta;
                    }
                    all_scores.extend(diff.scores.iter().cloned());
                    let passed = diff.mismatches.is_empty();
                    if passed {
                        steps_passed += 1;
                    } else {
                        steps_failed += 1;
                    }
                    step_results.push(DifferentialStepResult {
                        step: step.name.clone(),
                        method: step.request.method.clone(),
                        path: step.request.uri_target(),
                        opensearch_status: os_resp.status,
                        quorix_status: qx_resp.status,
                        passed,
                        mismatches: diff.mismatches,
                        scores: diff.scores,
                        max_score_delta: diff.max_score_delta,
                    });
                }
                (os_r, qx_r) => {
                    steps_failed += 1;
                    let mut mismatches = Vec::new();
                    let os_err = os_r.as_ref().err().map_or_else(
                        || format!("status {}", os_r.as_ref().unwrap().status),
                        |e| format!("transport error: {e}"),
                    );
                    let qx_err = qx_r.as_ref().err().map_or_else(
                        || format!("status {}", qx_r.as_ref().unwrap().status),
                        |e| format!("transport error: {e}"),
                    );
                    mismatches.push(DiffMismatch::new(
                        &step.name,
                        "http.transport",
                        os_err,
                        qx_err,
                        None,
                    ));
                    step_results.push(DifferentialStepResult {
                        step: step.name.clone(),
                        method: step.request.method.clone(),
                        path: step.request.uri_target(),
                        opensearch_status: os_r.map_or(0, |r| r.status),
                        quorix_status: qx_r.map_or(0, |r| r.status),
                        passed: false,
                        mismatches,
                        scores: Vec::new(),
                        max_score_delta: 0.0,
                    });
                }
            }
        }

        DifferentialReport {
            opensearch_url: self.opensearch_url.clone(),
            quorix_url: self.quorix_url.clone(),
            steps_total: scenario.steps.len(),
            steps_passed,
            steps_failed,
            max_score_delta,
            score_tolerance: BM25_SCORE_TOLERANCE,
            score_comparisons: all_scores,
            steps: step_results,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn masks_non_deterministic_fields_only() {
        let cfg = DiffMaskConfig::default();
        let os = json!({
            "name": "os-node-1",
            "cluster_name": "docker-cluster",
            "cluster_uuid": "abc-123",
            "took": 12,
            "version": {
                "distribution": "opensearch",
                "number": "3.10.1",
                "build_hash": "111",
                "build_date": "2026-01-01T00:00:00Z",
                "lucene_version": "10.6.0"
            },
            "_shards": { "total": 1, "successful": 1, "skipped": 0, "failed": 0 }
        });
        let qx = json!({
            "name": "quorix-node-1",
            "cluster_name": "quorix-cluster",
            "cluster_uuid": "xyz-789",
            "took": 1,
            "version": {
                "distribution": "opensearch",
                "number": "3.10.1",
                "build_hash": "222",
                "build_date": "2026-12-19T00:00:00Z",
                "lucene_version": "10.6.0"
            },
            "_shards": { "total": 1, "successful": 1, "skipped": 0, "failed": 0 }
        });

        let diff = diff_json_responses("root", &os, &qx, &cfg);
        assert!(diff.mismatches.is_empty(), "{:?}", diff.mismatches);
    }

    #[test]
    fn synthetic_bm25_score_delta_over_tolerance_fails() {
        let cfg = DiffMaskConfig::default();
        let os = json!({
            "hits": {
                "max_score": 1.23456,
                "hits": [{ "_id": "1", "_score": 1.23456, "_source": { "title": "rust" } }]
            }
        });
        let qx = json!({
            "hits": {
                "max_score": 1.23456,
                "hits": [{ "_id": "1", "_score": 1.23458, "_source": { "title": "rust" } }]
            }
        });

        let diff = diff_json_responses("bm25_test", &os, &qx, &cfg);
        assert_eq!(diff.mismatches.len(), 1);
        assert_eq!(diff.mismatches[0].field_path, "$.hits.hits[0]._score");
        assert!((diff.max_score_delta - 2e-5).abs() < 1e-12);
        assert!(diff.mismatches[0].unified_diff.contains("delta="));
    }

    #[test]
    fn synthetic_error_type_mismatch_fails() {
        let cfg = DiffMaskConfig::default();
        let os = json!({
            "error": { "type": "parsing_exception", "reason": "bad query" },
            "status": 400
        });
        let qx = json!({
            "error": { "type": "illegal_argument_exception", "reason": "bad query" },
            "status": 400
        });

        let diff = diff_json_responses("err_test", &os, &qx, &cfg);
        assert_eq!(diff.mismatches.len(), 1);
        assert_eq!(diff.mismatches[0].field_path, "$.error.type");
        assert!(
            diff.mismatches[0]
                .unified_diff
                .contains("parsing_exception")
        );
        assert!(
            diff.mismatches[0]
                .unified_diff
                .contains("illegal_argument_exception")
        );
    }

    #[test]
    fn synthetic_http_status_mismatch_fails() {
        let cfg = DiffMaskConfig::default();
        let os = HttpResponse {
            status: 200,
            headers: vec![("content-type".to_owned(), "application/json".to_owned())],
            body: br#"{"found":true}"#.to_vec(),
        };
        let qx = HttpResponse {
            status: 404,
            headers: vec![("content-type".to_owned(), "application/json".to_owned())],
            body: br#"{"found":false}"#.to_vec(),
        };

        let diff = diff_http_responses("status_test", &os, &qx, &cfg);
        assert!(
            diff.mismatches
                .iter()
                .any(|m| m.field_path == "http.status")
        );
    }

    #[test]
    fn synthetic_hit_order_swap_fails() {
        let cfg = DiffMaskConfig::default();
        let os = json!({
            "hits": {
                "hits": [
                    { "_id": "a", "_score": 1.5, "_source": { "k": 1 } },
                    { "_id": "b", "_score": 1.2, "_source": { "k": 2 } }
                ]
            }
        });
        let qx = json!({
            "hits": {
                "hits": [
                    { "_id": "b", "_score": 1.5, "_source": { "k": 1 } },
                    { "_id": "a", "_score": 1.2, "_source": { "k": 2 } }
                ]
            }
        });

        let diff = diff_json_responses("order_test", &os, &qx, &cfg);
        assert!(
            diff.mismatches
                .iter()
                .any(|m| m.field_path == "$.hits.hits[0]._id")
        );
        assert!(
            diff.mismatches
                .iter()
                .any(|m| m.field_path == "$.hits.hits[1]._id")
        );
    }
}
