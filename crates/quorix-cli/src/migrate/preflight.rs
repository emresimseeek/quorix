//! Read-only OpenSearch 3.x compatibility scanner (`quorix migrate preflight`).

use std::collections::BTreeSet;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::http_client::{HttpClientConfig, MigrateHttpClient, MigrateHttpError};

/// Feature compatibility classification emitted by `quorix migrate preflight`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompatibilityLevel {
    /// Drop-in compatible with Quorix.
    Green,
    /// Supported with migration notes or explicit configuration.
    Yellow,
    /// Unsupported blocker requiring adjustment before cutover.
    Red,
}

impl CompatibilityLevel {
    /// Returns the uppercase label used in the human-readable summary table.
    #[must_use]
    pub const fn as_label(self) -> &'static str {
        match self {
            Self::Green => "GREEN",
            Self::Yellow => "YELLOW",
            Self::Red => "RED",
        }
    }
}

/// One classified finding discovered during preflight scanning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightFinding {
    /// Severity / compatibility level.
    pub level: CompatibilityLevel,
    /// Subsystem category (e.g. `mapping`, `analysis`, `ism`, `settings`, `security`, `plugins`).
    pub category: String,
    /// Resource identifier (`index:<name>`, `template:<name>`, `ism:<id>`, etc.).
    pub target: String,
    /// Feature name or key detected.
    pub feature: String,
    /// Human-readable guidance or remediation note.
    pub message: String,
}

/// Summary counts by compatibility level.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightSummary {
    pub green: usize,
    pub yellow: usize,
    pub red: usize,
}

/// Deterministic JSON/text report produced by [`run_preflight`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightReport {
    /// Target cluster URL inspected.
    pub cluster_url: String,
    /// Cluster version reported by `GET /`.
    pub cluster_version: String,
    /// Lucene version reported by `GET /`.
    pub lucene_version: String,
    /// Number of non-system indices discovered.
    pub index_count: usize,
    /// Number of `_index_template` definitions discovered.
    pub template_count: usize,
    /// Number of ISM policies discovered.
    pub ism_policy_count: usize,
    /// Number of security RBAC roles discovered.
    pub security_role_count: usize,
    /// Number of security internal users discovered.
    pub security_user_count: usize,
    /// Summary counts.
    pub summary: PreflightSummary,
    /// Deterministically sorted findings.
    pub findings: Vec<PreflightFinding>,
}

impl PreflightReport {
    /// Returns the CLI exit code: `0` when 0 Red items, `2` when Red blockers exist.
    #[must_use]
    pub fn exit_code(&self) -> u8 {
        if self.summary.red > 0 { 2 } else { 0 }
    }
}

/// Parsed CLI flags for `quorix migrate preflight`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreflightArgs {
    /// Source OpenSearch cluster URL (`--from <url>`).
    pub from: String,
    /// Optional Basic Auth (`--user <user:pass>`).
    pub user: Option<String>,
    /// Optional custom PEM CA certificate (`--ca-cert <path>`).
    pub ca_cert: Option<PathBuf>,
    /// Skip TLS verification (`--insecure`).
    pub insecure: bool,
    /// Emit JSON instead of the human-readable summary table (`--json`).
    pub json: bool,
}

const KNOWN_ISM_ACTIONS: &[&str] = &[
    "rollover",
    "force_merge",
    "read_only",
    "read_write",
    "delete",
    "replica_count",
    "allocation",
    "index_priority",
    "open",
    "close",
    "snapshot",
    "alias",
    "shrink",
];

const KNOWN_ISM_CONDITIONS: &[&str] = &[
    "min_index_age",
    "min_state_age",
    "min_doc_count",
    "min_size",
    "min_primary_shard_size",
    "cron",
    "no_alias",
];

const SUPPORTED_CHAR_FILTERS: &[&str] = &["pattern_replace", "html_strip", "mapping"];
const SUPPORTED_TOKEN_FILTERS: &[&str] = &[
    "lowercase",
    "turkish_lowercase",
    "asciifolding",
    "stop",
    "stemmer",
    "snowball",
    "synonym",
    "synonym_graph",
    "edge_ngram",
    "ngram",
    "shingle",
    "trim",
    "unique",
    "length",
    "word_delimiter",
    "word_delimiter_graph",
    "pattern_replace",
    "flatten_graph",
    "kstem",
    "porter_stem",
    "elision",
    "classic",
    "arabic_normalization",
    "persian_normalization",
    "cjk_width",
];
const SUPPORTED_TOKENIZERS: &[&str] = &[
    "standard",
    "whitespace",
    "keyword",
    "letter",
    "lowercase",
    "edge_ngram",
    "ngram",
    "pattern",
    "path_hierarchy",
    "simple_pattern",
    "simple_pattern_split",
    "uax_url_email",
    "classic",
    "char_group",
];

/// Runs a read-only compatibility scan against a live OpenSearch 3.x cluster.
pub async fn run_preflight(args: &PreflightArgs) -> Result<PreflightReport, MigrateHttpError> {
    let client = MigrateHttpClient::new(
        HttpClientConfig::new(&args.from)
            .with_basic_auth(args.user.clone())
            .with_ca_cert(args.ca_cert.clone())
            .with_insecure(args.insecure),
    )?;
    run_preflight_with_client(&client).await
}

/// Runs a read-only compatibility scan using an existing [`MigrateHttpClient`].
pub async fn run_preflight_with_client(
    client: &MigrateHttpClient,
) -> Result<PreflightReport, MigrateHttpError> {
    let mut findings = Vec::new();
    let mut seen = BTreeSet::new();

    // 1. Cluster version handshake (`GET /`).
    let (root_status, root_json) = client.get_json("/").await?;
    if !root_status.is_success() {
        return Err(MigrateHttpError::Protocol(format!(
            "GET / returned unexpected status [{root_status}]"
        )));
    }
    let cluster_version = root_json
        .pointer("/version/number")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_owned();
    let lucene_version = root_json
        .pointer("/version/lucene_version")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_owned();

    // Always emit the blue-green storage format reminder.
    push_finding(
        &mut findings,
        &mut seen,
        CompatibilityLevel::Yellow,
        "storage",
        "cluster",
        "disk_format",
        "Blue-green cutover required: Quorix uses .qseg immutable segments instead of Lucene segments; use clone-meta + dual-write/reindex + verify.",
    );

    // 2. Cluster settings (`GET /_cluster/settings?include_defaults=false`).
    let (cs_status, cs_json) = client
        .get_json("/_cluster/settings?include_defaults=false")
        .await?;
    if cs_status.is_success() {
        inspect_cluster_settings(&cs_json, &mut findings, &mut seen);
    }

    // 3. Optional plugins check (`GET /_cat/plugins?format=json`).
    if let Ok((pl_status, pl_json)) = client.get_json("/_cat/plugins?format=json").await
        && pl_status.is_success()
    {
        inspect_plugins(&pl_json, &mut findings, &mut seen);
    }

    // 4. Index templates (`GET /_index_template`).
    let mut template_count = 0usize;
    let (tpl_status, tpl_json) = client.get_json("/_index_template").await?;
    if tpl_status.is_success()
        && let Some(arr) = tpl_json.get("index_templates").and_then(Value::as_array)
    {
        template_count = arr.len();
        for entry in arr {
            let name = entry
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("<unnamed>");
            let target = format!("template:{name}");
            push_finding(
                &mut findings,
                &mut seen,
                CompatibilityLevel::Green,
                "template",
                &target,
                "_index_template",
                "Composable index template is drop-in compatible.",
            );
            if let Some(tpl) = entry.get("index_template").and_then(|v| v.get("template")) {
                if let Some(mappings) = tpl.get("mappings") {
                    inspect_mappings(&target, mappings, &mut findings, &mut seen);
                }
                if let Some(settings) = tpl.get("settings") {
                    inspect_settings(&target, settings, &mut findings, &mut seen);
                }
            }
        }
    }

    // 5. Indices inventory, mappings, settings, and aliases.
    let mut index_count = 0usize;
    let (cat_status, cat_json) = client
        .get_json("/_cat/indices?format=json&expand_wildcards=all")
        .await?;
    if cat_status.is_success()
        && let Some(rows) = cat_json.as_array()
    {
        index_count = rows
            .iter()
            .filter_map(|r| r.get("index").and_then(Value::as_str))
            .filter(|name| !name.starts_with('.'))
            .count();
    }

    if let Ok((map_status, map_json)) = client.get_json("/*/_mapping?expand_wildcards=all").await
        && map_status.is_success()
        && let Some(obj) = map_json.as_object()
    {
        for (idx, body) in obj {
            if idx.starts_with('.') {
                continue;
            }
            let target = format!("index:{idx}");
            if let Some(mappings) = body.get("mappings") {
                inspect_mappings(&target, mappings, &mut findings, &mut seen);
            }
        }
    }

    if let Ok((set_status, set_json)) = client.get_json("/*/_settings?expand_wildcards=all").await
        && set_status.is_success()
        && let Some(obj) = set_json.as_object()
    {
        for (idx, body) in obj {
            if idx.starts_with('.') {
                continue;
            }
            let target = format!("index:{idx}");
            if let Some(settings) = body.get("settings") {
                inspect_settings(&target, settings, &mut findings, &mut seen);
            }
        }
    }

    if let Ok((alias_status, alias_json)) = client.get_json("/*/_alias?expand_wildcards=all").await
        && alias_status.is_success()
        && let Some(obj) = alias_json.as_object()
    {
        for (idx, body) in obj {
            if idx.starts_with('.') {
                continue;
            }
            if let Some(aliases) = body.get("aliases").and_then(Value::as_object)
                && !aliases.is_empty()
            {
                push_finding(
                    &mut findings,
                    &mut seen,
                    CompatibilityLevel::Green,
                    "alias",
                    &format!("index:{idx}"),
                    "aliases",
                    "Index aliases are drop-in compatible.",
                );
            }
        }
    }

    // 6. ISM policies (`GET /_plugins/_ism/policies`, gracefully ignore 403/404).
    let mut ism_policy_count = 0usize;
    if let Ok((ism_status, ism_json)) = super::clone_meta::ism_policies(client).await {
        if ism_status.is_success() {
            ism_policy_count = inspect_ism_policies(&ism_json, &mut findings, &mut seen);
        } else if !ism_status.is_forbidden() && !ism_status.is_not_found() {
            push_finding(
                &mut findings,
                &mut seen,
                CompatibilityLevel::Yellow,
                "ism",
                "cluster",
                "ism_api",
                format!("GET /_plugins/_ism/policies returned status {ism_status}."),
            );
        }
    }

    // 7. Security RBAC roles & internalusers (gracefully ignore 403/404).
    let mut security_role_count = 0usize;
    if let Ok((roles_status, roles_json)) = client.get_json("/_plugins/_security/api/roles").await
        && roles_status.is_success()
        && let Some(obj) = roles_json.as_object()
    {
        security_role_count = obj.len();
        if security_role_count > 0 {
            push_finding(
                &mut findings,
                &mut seen,
                CompatibilityLevel::Green,
                "security",
                "cluster",
                "rbac_roles",
                format!("{security_role_count} RBAC role(s) are drop-in compatible."),
            );
        }
    }

    let mut security_user_count = 0usize;
    if let Ok((users_status, users_json)) = client
        .get_json("/_plugins/_security/api/internalusers")
        .await
        && users_status.is_success()
        && let Some(obj) = users_json.as_object()
    {
        security_user_count = obj.len();
        if security_user_count > 0 {
            push_finding(
                &mut findings,
                &mut seen,
                CompatibilityLevel::Green,
                "security",
                "cluster",
                "internalusers",
                format!("{security_user_count} internal user(s) are drop-in compatible."),
            );
        }
    }

    // Check auditlog config if accessible.
    if let Ok((audit_status, audit_json)) = client.get_json("/_plugins/_security/api/audit").await
        && audit_status.is_success()
        && audit_json
            .pointer("/config/audit/type")
            .and_then(Value::as_str)
            == Some("internal_opensearch")
    {
        push_finding(
            &mut findings,
            &mut seen,
            CompatibilityLevel::Yellow,
            "security",
            "cluster",
            "auditlog.internal_opensearch",
            "Verify internal_opensearch auditlog retention settings after cutover.",
        );
    }

    // Deterministic ordering: Red first, then Yellow, then Green; tie-break by category/target/feature.
    findings.sort_by(|a, b| {
        b.level
            .cmp(&a.level)
            .then_with(|| a.category.cmp(&b.category))
            .then_with(|| a.target.cmp(&b.target))
            .then_with(|| a.feature.cmp(&b.feature))
    });

    let mut summary = PreflightSummary::default();
    for f in &findings {
        match f.level {
            CompatibilityLevel::Green => summary.green += 1,
            CompatibilityLevel::Yellow => summary.yellow += 1,
            CompatibilityLevel::Red => summary.red += 1,
        }
    }

    Ok(PreflightReport {
        cluster_url: client.base_url().to_owned(),
        cluster_version,
        lucene_version,
        index_count,
        template_count,
        ism_policy_count,
        security_role_count,
        security_user_count,
        summary,
        findings,
    })
}

fn push_finding(
    findings: &mut Vec<PreflightFinding>,
    seen: &mut BTreeSet<(u8, String, String, String)>,
    level: CompatibilityLevel,
    category: &str,
    target: &str,
    feature: &str,
    message: impl Into<String>,
) {
    let key = (
        level as u8,
        category.to_owned(),
        target.to_owned(),
        feature.to_owned(),
    );
    if seen.insert(key) {
        findings.push(PreflightFinding {
            level,
            category: category.to_owned(),
            target: target.to_owned(),
            feature: feature.to_owned(),
            message: message.into(),
        });
    }
}

fn inspect_cluster_settings(
    json: &Value,
    findings: &mut Vec<PreflightFinding>,
    seen: &mut BTreeSet<(u8, String, String, String)>,
) {
    for scope in ["persistent", "transient"] {
        let Some(obj) = json.get(scope).and_then(Value::as_object) else {
            continue;
        };
        if let Some(val) = lookup_dotted_or_nested(obj, "indices.query.bool.max_clause_count") {
            let num = val
                .as_u64()
                .or_else(|| val.as_str().and_then(|s| s.parse::<u64>().ok()));
            if let Some(n) = num {
                if n > 4096 {
                    push_finding(
                        findings,
                        seen,
                        CompatibilityLevel::Yellow,
                        "settings",
                        "cluster",
                        "max_clause_count",
                        format!(
                            "High max_clause_count={n} ({scope}); verify explicit Quorix memory budget and query limit config."
                        ),
                    );
                } else {
                    push_finding(
                        findings,
                        seen,
                        CompatibilityLevel::Green,
                        "settings",
                        "cluster",
                        "max_clause_count",
                        format!("Dynamic max_clause_count={n} ({scope}) is drop-in compatible."),
                    );
                }
            }
        }
        if let Some(val) = lookup_dotted_or_nested(obj, "audit.type")
            && val.as_str() == Some("internal_opensearch")
        {
            push_finding(
                findings,
                seen,
                CompatibilityLevel::Yellow,
                "security",
                "cluster",
                "auditlog.internal_opensearch",
                "internal_opensearch auditlog sink detected; confirm retention policy in Quorix.",
            );
        }
    }
}

fn inspect_plugins(
    json: &Value,
    findings: &mut Vec<PreflightFinding>,
    seen: &mut BTreeSet<(u8, String, String, String)>,
) {
    let Some(rows) = json.as_array() else {
        return;
    };
    const BUILTIN_PLUGINS: &[&str] = &[
        "opensearch-security",
        "opensearch-index-management",
        "opensearch-alerting",
        "opensearch-anomaly-detection",
        "opensearch-sql",
        "opensearch-knn",
        "opensearch-ml",
        "opensearch-observability",
        "opensearch-security-analytics",
        "opensearch-geospatial",
        "opensearch-flow-framework",
        "opensearch-learning-to-rank",
        "opensearch-notifications",
        "opensearch-notifications-core",
        "opensearch-reports-scheduler",
        "opensearch-job-scheduler",
        "opensearch-asynchronous-search",
        "opensearch-cross-cluster-replication",
        "opensearch-custom-codecs",
        "opensearch-neural-search",
        "opensearch-skills",
        "opensearch-performance-analyzer",
    ];
    for row in rows {
        let Some(component) = row.get("component").and_then(Value::as_str) else {
            continue;
        };
        if !BUILTIN_PLUGINS.contains(&component) {
            push_finding(
                findings,
                seen,
                CompatibilityLevel::Yellow,
                "plugins",
                "cluster",
                component,
                format!(
                    "Custom JVM plugin [{component}] detected; port logic to a Quorix WASM plugin or built-in equivalent."
                ),
            );
        }
    }
}

fn inspect_mappings(
    target: &str,
    mappings: &Value,
    findings: &mut Vec<PreflightFinding>,
    seen: &mut BTreeSet<(u8, String, String, String)>,
) {
    if let Some(dt) = mappings.get("dynamic_templates").and_then(Value::as_array)
        && !dt.is_empty()
    {
        push_finding(
            findings,
            seen,
            CompatibilityLevel::Green,
            "mapping",
            target,
            "dynamic_templates",
            "dynamic_templates are drop-in compatible.",
        );
    }
    if let Some(props) = mappings.get("properties").and_then(Value::as_object) {
        inspect_properties(target, props, findings, seen);
    }
}

fn inspect_properties(
    target: &str,
    props: &serde_json::Map<String, Value>,
    findings: &mut Vec<PreflightFinding>,
    seen: &mut BTreeSet<(u8, String, String, String)>,
) {
    for (field, spec) in props {
        let Some(obj) = spec.as_object() else {
            continue;
        };
        let ftype = obj.get("type").and_then(Value::as_str).unwrap_or("");
        match ftype {
            "join" => {
                push_finding(
                    findings,
                    seen,
                    CompatibilityLevel::Green,
                    "mapping",
                    target,
                    "join",
                    format!("join/has_child field [{field}] is drop-in compatible."),
                );
            }
            "text" | "keyword" | "long" | "integer" | "short" | "byte" | "double" | "float"
            | "half_float" | "scaled_float" | "boolean" | "date" | "date_nanos" | "ip"
            | "geo_point" | "geo_shape" | "nested" | "object" | "binary" | "flattened"
            | "knn_vector" | "rank_feature" | "rank_features" | "dense_vector" | "alias"
            | "wildcard" | "unsigned_long" | "completion" | "search_as_you_type" => {
                push_finding(
                    findings,
                    seen,
                    CompatibilityLevel::Green,
                    "mapping",
                    target,
                    "standard_mappings",
                    "Standard field mappings are drop-in compatible.",
                );
            }
            "" => {}
            other => {
                push_finding(
                    findings,
                    seen,
                    CompatibilityLevel::Yellow,
                    "mapping",
                    target,
                    other,
                    format!(
                        "Field [{field}] uses specialized type [{other}]; verify parity during shadow verify."
                    ),
                );
            }
        }
        if obj.contains_key("copy_to") {
            push_finding(
                findings,
                seen,
                CompatibilityLevel::Green,
                "mapping",
                target,
                "copy_to",
                format!("copy_to on field [{field}] is drop-in compatible."),
            );
        }
        if let Some(sub) = obj.get("properties").and_then(Value::as_object) {
            inspect_properties(target, sub, findings, seen);
        }
        if let Some(fields) = obj.get("fields").and_then(Value::as_object) {
            inspect_properties(target, fields, findings, seen);
        }
    }
}

fn inspect_settings(
    target: &str,
    settings: &Value,
    findings: &mut Vec<PreflightFinding>,
    seen: &mut BTreeSet<(u8, String, String, String)>,
) {
    let Some(root) = settings.as_object() else {
        return;
    };
    let index_obj = root.get("index").and_then(Value::as_object).unwrap_or(root);

    if let Some(limit) = lookup_dotted_or_nested(index_obj, "mapping.total_fields.limit") {
        push_finding(
            findings,
            seen,
            CompatibilityLevel::Green,
            "settings",
            target,
            "total_fields.limit",
            format!("mapping.total_fields.limit={limit} is drop-in compatible."),
        );
    }
    if let Some(interval) = lookup_dotted_or_nested(index_obj, "refresh_interval") {
        push_finding(
            findings,
            seen,
            CompatibilityLevel::Green,
            "settings",
            target,
            "refresh_interval",
            format!("refresh_interval={interval} is drop-in compatible."),
        );
    }

    if let Some(analysis) = index_obj.get("analysis").and_then(Value::as_object) {
        if let Some(char_filters) = analysis.get("char_filter").and_then(Value::as_object) {
            for (name, spec) in char_filters {
                let ctype = spec.get("type").and_then(Value::as_str).unwrap_or("");
                if SUPPORTED_CHAR_FILTERS.contains(&ctype) {
                    push_finding(
                        findings,
                        seen,
                        CompatibilityLevel::Green,
                        "analysis",
                        target,
                        ctype,
                        format!("char_filter [{name}] (type={ctype}) is drop-in compatible."),
                    );
                } else if !ctype.is_empty() {
                    push_finding(
                        findings,
                        seen,
                        CompatibilityLevel::Red,
                        "analysis",
                        target,
                        &format!("char_filter:{ctype}"),
                        format!(
                            "Unsupported custom char_filter [{name}] (type={ctype}); replace with built-in or pattern_replace."
                        ),
                    );
                }
            }
        }

        if let Some(filters) = analysis.get("filter").and_then(Value::as_object) {
            for (name, spec) in filters {
                let ftype = spec.get("type").and_then(Value::as_str).unwrap_or("");
                let lang = spec.get("language").and_then(Value::as_str).unwrap_or("");
                if ftype == "lowercase" && lang.eq_ignore_ascii_case("turkish") {
                    push_finding(
                        findings,
                        seen,
                        CompatibilityLevel::Green,
                        "analysis",
                        target,
                        "turkish_lowercase",
                        format!(
                            "filter [{name}] (lowercase language=turkish) is drop-in compatible via ICU4X."
                        ),
                    );
                } else if SUPPORTED_TOKEN_FILTERS.contains(&ftype) {
                    push_finding(
                        findings,
                        seen,
                        CompatibilityLevel::Green,
                        "analysis",
                        target,
                        ftype,
                        format!("token filter [{name}] (type={ftype}) is drop-in compatible."),
                    );
                } else if !ftype.is_empty() {
                    push_finding(
                        findings,
                        seen,
                        CompatibilityLevel::Red,
                        "analysis",
                        target,
                        &format!("filter:{ftype}"),
                        format!(
                            "Unsupported custom token filter [{name}] (type={ftype}); replace with built-in equivalent."
                        ),
                    );
                }
            }
        }

        if let Some(tokenizers) = analysis.get("tokenizer").and_then(Value::as_object) {
            for (name, spec) in tokenizers {
                let ttype = spec.get("type").and_then(Value::as_str).unwrap_or("");
                if SUPPORTED_TOKENIZERS.contains(&ttype) {
                    push_finding(
                        findings,
                        seen,
                        CompatibilityLevel::Green,
                        "analysis",
                        target,
                        &format!("tokenizer:{ttype}"),
                        format!("tokenizer [{name}] (type={ttype}) is drop-in compatible."),
                    );
                } else if !ttype.is_empty() {
                    push_finding(
                        findings,
                        seen,
                        CompatibilityLevel::Red,
                        "analysis",
                        target,
                        &format!("tokenizer:{ttype}"),
                        format!(
                            "Unsupported custom tokenizer [{name}] (type={ttype}); replace with built-in tokenizer."
                        ),
                    );
                }
            }
        }

        if let Some(normalizers) = analysis.get("normalizer").and_then(Value::as_object)
            && !normalizers.is_empty()
        {
            push_finding(
                findings,
                seen,
                CompatibilityLevel::Green,
                "analysis",
                target,
                "normalizer",
                "Custom normalizer definition(s) are drop-in compatible.",
            );
        }

        if let Some(analyzers) = analysis.get("analyzer").and_then(Value::as_object) {
            for (name, spec) in analyzers {
                let atype = spec.get("type").and_then(Value::as_str).unwrap_or("custom");
                let is_known_builtin = matches!(
                    atype,
                    "custom"
                        | "standard"
                        | "simple"
                        | "whitespace"
                        | "stop"
                        | "keyword"
                        | "pattern"
                        | "fingerprint"
                        | "turkish"
                        | "english"
                        | "german"
                        | "french"
                        | "spanish"
                        | "arabic"
                        | "cjk"
                );
                if !is_known_builtin {
                    push_finding(
                        findings,
                        seen,
                        CompatibilityLevel::Red,
                        "analysis",
                        target,
                        &format!("analyzer:{atype}"),
                        format!("Unsupported custom Java analyzer [{name}] (type={atype})."),
                    );
                }
            }
        }
    }
}

fn inspect_ism_policies(
    json: &Value,
    findings: &mut Vec<PreflightFinding>,
    seen: &mut BTreeSet<(u8, String, String, String)>,
) -> usize {
    let Some(policies) = json.get("policies").and_then(Value::as_array) else {
        return 0;
    };
    for entry in policies {
        let id = entry
            .get("_id")
            .and_then(Value::as_str)
            .unwrap_or("<unnamed>");
        let target = format!("ism:{id}");
        let states = entry
            .pointer("/policy/states")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for state in states {
            if let Some(actions) = state.get("actions").and_then(Value::as_array) {
                for action in actions {
                    if let Some(obj) = action.as_object() {
                        for key in obj.keys() {
                            if key == "timeout" || key == "retry" {
                                continue;
                            }
                            if KNOWN_ISM_ACTIONS.contains(&key.as_str()) {
                                push_finding(
                                    findings,
                                    seen,
                                    CompatibilityLevel::Green,
                                    "ism",
                                    &target,
                                    key,
                                    format!("ISM action [{key}] is drop-in compatible."),
                                );
                            } else {
                                push_finding(
                                    findings,
                                    seen,
                                    CompatibilityLevel::Red,
                                    "ism",
                                    &target,
                                    &format!("action:{key}"),
                                    format!("Unsupported ISM action [{key}] in policy [{id}]."),
                                );
                            }
                        }
                    }
                }
            }
            if let Some(transitions) = state.get("transitions").and_then(Value::as_array) {
                for tr in transitions {
                    if let Some(conds) = tr.get("conditions").and_then(Value::as_object) {
                        for key in conds.keys() {
                            if KNOWN_ISM_CONDITIONS.contains(&key.as_str()) {
                                push_finding(
                                    findings,
                                    seen,
                                    CompatibilityLevel::Green,
                                    "ism",
                                    &target,
                                    key,
                                    format!("ISM condition [{key}] is drop-in compatible."),
                                );
                            } else {
                                push_finding(
                                    findings,
                                    seen,
                                    CompatibilityLevel::Yellow,
                                    "ism",
                                    &target,
                                    &format!("condition:{key}"),
                                    format!(
                                        "Unrecognized ISM condition [{key}] in policy [{id}]; verify behavior."
                                    ),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    policies.len()
}

fn lookup_dotted_or_nested<'a>(
    obj: &'a serde_json::Map<String, Value>,
    dotted: &str,
) -> Option<&'a Value> {
    if let Some(v) = obj.get(dotted) {
        return Some(v);
    }
    let mut cur_map = obj;
    let parts: Vec<&str> = dotted.split('.').collect();
    for (idx, seg) in parts.iter().enumerate() {
        let v = cur_map.get(*seg)?;
        if idx + 1 == parts.len() {
            return Some(v);
        }
        cur_map = v.as_object()?;
    }
    None
}

/// Renders a crisp human-readable summary table for [`PreflightReport`].
#[must_use]
pub fn format_preflight_report(report: &PreflightReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "Quorix Migrate Preflight Report\n\
         Cluster:   {} (OpenSearch {}, Lucene {})\n\
         Inventory: {} indices, {} templates, {} ISM policies, {} roles, {} users\n\
         Summary:   {} GREEN | {} YELLOW | {} RED\n\n",
        report.cluster_url,
        report.cluster_version,
        report.lucene_version,
        report.index_count,
        report.template_count,
        report.ism_policy_count,
        report.security_role_count,
        report.security_user_count,
        report.summary.green,
        report.summary.yellow,
        report.summary.red,
    ));
    out.push_str(&format!(
        "{:<8} {:<10} {:<24} {:<24} {}\n",
        "LEVEL", "CATEGORY", "TARGET", "FEATURE", "MESSAGE"
    ));
    out.push_str(&"-".repeat(96));
    out.push('\n');
    for f in &report.findings {
        out.push_str(&format!(
            "{:<8} {:<10} {:<24} {:<24} {}\n",
            f.level.as_label(),
            f.category,
            f.target,
            f.feature,
            f.message
        ));
    }
    if report.summary.red > 0 {
        out.push_str(&format!(
            "\nResult: BLOCKED ({} RED finding(s) require adjustment before cutover)\n",
            report.summary.red
        ));
    } else {
        out.push_str("\nResult: READY (0 RED blockers)\n");
    }
    out
}
