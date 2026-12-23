//! Search backend abstraction and in-memory FGAC-enforcing backend for alerting monitors.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::RwLock;

use quorix_common::{SecurityContext, Tenant};

use super::json::{JsonValue, parse_json};
use super::monitor::lookup_path;
use super::real::{DocQuery, MonitorInput};

/// Search request issued by the alerting engine under a monitor's creator context.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchRequest {
    /// Target index name patterns.
    pub indices: Vec<String>,
    /// Query DSL body (may be wrapped in `{"query": ...}`).
    pub query: JsonValue,
    /// Maximum number of hits to return.
    pub size: usize,
    /// Optional terms bucket field for bucket-level monitors.
    pub bucket_field: Option<String>,
}

impl SearchRequest {
    /// Creates a `match_all` request with default size `100`.
    #[must_use]
    pub fn new(indices: Vec<String>) -> Self {
        let mut match_all = JsonValue::object();
        match_all.insert("match_all", JsonValue::object());
        Self {
            indices,
            query: match_all,
            size: 100,
            bucket_field: None,
        }
    }

    /// Sets the query DSL body.
    #[must_use]
    pub fn with_query(mut self, query: JsonValue) -> Self {
        self.query = query;
        self
    }

    /// Sets the bucket grouping field.
    #[must_use]
    pub fn with_bucket_field(mut self, field: Option<String>) -> Self {
        self.bucket_field = field;
        self
    }
}

/// One matching document hit.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    /// Concrete index name.
    pub index: String,
    /// Document identifier.
    pub id: String,
    /// Relevance score (deterministic `1.0` for in-memory matches).
    pub score: f64,
    /// Projected document source.
    pub source: JsonValue,
}

impl SearchHit {
    /// Serializes this hit into OpenSearch hit JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("_index", JsonValue::string(&self.index));
        obj.insert("_id", JsonValue::string(&self.id));
        obj.insert("_score", JsonValue::Number(self.score));
        obj.insert("_source", self.source.clone());
        obj
    }
}

/// One terms aggregation bucket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BucketEntry {
    /// Bucket key.
    pub key: String,
    /// Number of documents in the bucket.
    pub doc_count: u64,
}

impl BucketEntry {
    /// Serializes this bucket into JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("key", JsonValue::string(&self.key));
        obj.insert("doc_count", JsonValue::u64(self.doc_count));
        obj
    }
}

/// Result returned by [`AlertingSearchBackend::search`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SearchResult {
    /// Total number of matching documents (before `size` truncation).
    pub total_hits: u64,
    /// Returned hits up to the requested `size`.
    pub hits: Vec<SearchHit>,
    /// Terms buckets when a bucket field was requested.
    pub buckets: Vec<BucketEntry>,
    /// Optional backend error.
    pub error: Option<String>,
}

impl SearchResult {
    /// Serializes this result into an OpenSearch-shaped JSON object suitable for both REST
    /// responses and Mustache context `ctx.results`.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        let mut total = JsonValue::object();
        total.insert("value", JsonValue::u64(self.total_hits));
        total.insert("relation", JsonValue::string("eq"));
        let mut hits_obj = JsonValue::object();
        hits_obj.insert("total", total);
        hits_obj.insert(
            "hits",
            JsonValue::Array(self.hits.iter().map(SearchHit::to_json).collect()),
        );
        obj.insert("hits", hits_obj);
        let buckets_array =
            JsonValue::Array(self.buckets.iter().map(BucketEntry::to_json).collect());
        obj.insert("buckets", buckets_array.clone());
        let mut buckets_agg = JsonValue::object();
        buckets_agg.insert("buckets", buckets_array);
        let mut aggregations = JsonValue::object();
        aggregations.insert("buckets", buckets_agg);
        obj.insert("aggregations", aggregations);
        if let Some(error) = &self.error {
            obj.insert("error", JsonValue::string(error));
        }
        obj
    }
}

/// Object-safe search backend executing monitor queries under a creator [`SecurityContext`].
pub trait AlertingSearchBackend: Send + Sync {
    /// Executes `request` on behalf of `sec`, enforcing DLS/FLS/tenant visibility.
    fn search(&self, request: &SearchRequest, sec: &SecurityContext) -> SearchResult;

    /// Executes `request` and returns the whole response of the search, aggregations included.
    ///
    /// # Errors
    ///
    /// Returns the reason when the search fails.
    fn search_raw(
        &self,
        request: &SearchRequest,
        sec: &SecurityContext,
    ) -> Result<JsonValue, String> {
        let result = self.search(request, sec);
        match result.error {
            Some(error) => Err(error),
            None => Ok(result.to_json()),
        }
    }

    /// Calls a cluster API on behalf of `sec` and returns its response.
    ///
    /// # Errors
    ///
    /// Returns the reason when the call fails or is not available.
    fn cluster_metrics(
        &self,
        _input: &MonitorInput,
        _sec: &SecurityContext,
    ) -> Result<JsonValue, String> {
        Err("cluster metrics are not available".to_owned())
    }

    /// Finds the documents that were written after `checkpoints` and match one of `queries`.
    ///
    /// # Errors
    ///
    /// Returns the reason when a search fails or document-level monitors are not available.
    fn doc_level(
        &self,
        _indices: &[String],
        _queries: &[DocQuery],
        _checkpoints: &BTreeMap<String, u64>,
        _sec: &SecurityContext,
    ) -> Result<DocLevelRun, String> {
        Err("document-level monitors are not available".to_owned())
    }
}

/// A document that matched queries of a document-level monitor.
#[derive(Debug, Clone, PartialEq)]
pub struct DocMatch {
    /// Concrete index of the document.
    pub index: String,
    /// Document identifier.
    pub id: String,
    /// Document source.
    pub source: JsonValue,
    /// Identifiers of the queries that matched.
    pub query_ids: Vec<String>,
}

/// Result of one run of the queries of a document-level monitor.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DocLevelRun {
    /// Matching documents.
    pub matches: Vec<DocMatch>,
    /// Highest sequence number per concrete index that this run has covered.
    pub checkpoints: BTreeMap<String, u64>,
    /// Whether a bound of the run cut it short; the rest follows on the next run.
    pub truncated: bool,
}

/// Document stored in the in-memory alerting backend.
#[derive(Debug, Clone, PartialEq)]
pub struct AlertDocument {
    /// Concrete index name.
    pub index: String,
    /// Document identifier.
    pub id: String,
    /// Document source JSON.
    pub source: JsonValue,
    /// Tenant isolation tag (`"global"`, `"acme"`, `"user:alice"`).
    pub tenant: String,
    /// Optional required principal roles/usernames; empty means visible to tenant members.
    pub allowed_roles: Vec<String>,
}

impl AlertDocument {
    /// Creates a document on the `"global"` tenant with source-derived tenancy metadata.
    #[must_use]
    pub fn new(index: impl Into<String>, id: impl Into<String>, source: JsonValue) -> Self {
        let tenant = source
            .get_str("tenant")
            .map(str::to_owned)
            .unwrap_or_else(|| "global".to_owned());
        let allowed_roles = source
            .get("allowed_roles")
            .and_then(JsonValue::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(JsonValue::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        Self {
            index: index.into(),
            id: id.into(),
            source,
            tenant,
            allowed_roles,
        }
    }

    /// Overrides the tenant tag.
    #[must_use]
    pub fn with_tenant(mut self, tenant: impl Into<String>) -> Self {
        self.tenant = tenant.into();
        self
    }

    /// Overrides the allowed roles list.
    #[must_use]
    pub fn with_allowed_roles(mut self, roles: Vec<String>) -> Self {
        self.allowed_roles = roles;
        self
    }
}

/// In-memory alerting backend enforcing tenant isolation, role visibility, DLS, and FLS.
#[derive(Debug, Default)]
pub struct InMemoryAlertingBackend {
    documents: RwLock<Vec<AlertDocument>>,
}

impl InMemoryAlertingBackend {
    /// Creates an empty backend.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a backend seeded with `documents`.
    #[must_use]
    pub fn with_documents(documents: Vec<AlertDocument>) -> Self {
        Self {
            documents: RwLock::new(documents),
        }
    }

    /// Adds a document to the backend.
    pub fn add_document(&self, document: AlertDocument) {
        self.documents
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(document);
    }

    /// Removes all documents from the backend.
    pub fn clear(&self) {
        self.documents
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Returns a snapshot of stored documents.
    #[must_use]
    pub fn documents(&self) -> Vec<AlertDocument> {
        self.documents
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl AlertingSearchBackend for InMemoryAlertingBackend {
    fn search(&self, request: &SearchRequest, sec: &SecurityContext) -> SearchResult {
        let docs = self
            .documents
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let query = unwrap_query(&request.query);
        let admin = is_admin(sec);
        let mut matched: Vec<&AlertDocument> = Vec::new();
        for doc in docs.iter() {
            if !index_matches(&request.indices, &doc.index) {
                continue;
            }
            if !admin {
                if !index_grants_match(sec, &doc.index) {
                    continue;
                }
                if !tenant_matches(sec, &doc.tenant) {
                    continue;
                }
                if !roles_match(sec, &doc.allowed_roles) {
                    continue;
                }
                if !dls_matches(sec, &doc.source) {
                    continue;
                }
            }
            if !query_matches(query, &doc.source) {
                continue;
            }
            matched.push(doc);
        }
        matched.sort_by(|a, b| a.index.cmp(&b.index).then_with(|| a.id.cmp(&b.id)));
        let total_hits = matched.len() as u64;
        let hits = matched
            .iter()
            .take(request.size)
            .map(|doc| SearchHit {
                index: doc.index.clone(),
                id: doc.id.clone(),
                score: 1.0,
                source: project_source(&doc.source, sec),
            })
            .collect();
        let mut counts: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
        if let Some(field) = &request.bucket_field {
            for doc in &matched {
                let key = doc
                    .source
                    .get(field)
                    .or_else(|| lookup_path(&doc.source, field))
                    .map(plain_key)
                    .unwrap_or_else(|| "null".to_owned());
                *counts.entry(key).or_insert(0) += 1;
            }
        }
        let buckets = counts
            .into_iter()
            .map(|(key, doc_count)| BucketEntry { key, doc_count })
            .collect();
        SearchResult {
            total_hits,
            hits,
            buckets,
            error: None,
        }
    }
}

fn unwrap_query(query: &JsonValue) -> &JsonValue {
    query.get("query").unwrap_or(query)
}

fn plain_key(value: &JsonValue) -> String {
    match value {
        JsonValue::String(text) => text.clone(),
        JsonValue::Number(number) => {
            if number.fract() == 0.0 {
                format!("{}", *number as i64)
            } else {
                format!("{number}")
            }
        }
        JsonValue::Bool(flag) => flag.to_string(),
        JsonValue::Null => "null".to_owned(),
        JsonValue::Array(_) | JsonValue::Object(_) => value.to_json_string(),
    }
}

fn is_admin(sec: &SecurityContext) -> bool {
    if sec.is_unrestricted()
        && sec.principal.username.is_empty()
        && sec.principal.roles.is_empty()
        && sec.principal.backend_roles.is_empty()
    {
        return true;
    }
    let admin_roles = [
        "all_access",
        "admin",
        "security_manager",
        "alerting_admin",
        "manage_alerting",
        "cluster_manager",
        "alerting_full_access",
    ];
    sec.principal
        .roles
        .iter()
        .chain(sec.principal.backend_roles.iter())
        .any(|role| admin_roles.contains(&role.to_ascii_lowercase().as_str()))
}

fn tenant_matches(sec: &SecurityContext, doc_tenant: &str) -> bool {
    match &sec.tenant {
        Tenant::Global => doc_tenant == "global" || doc_tenant.is_empty(),
        Tenant::Private => doc_tenant == format!("user:{}", sec.principal.username),
        Tenant::Custom(name) => doc_tenant == name,
    }
}

fn index_grants_match(sec: &SecurityContext, index: &str) -> bool {
    let grants: Vec<&str> = sec
        .principal
        .roles
        .iter()
        .chain(sec.principal.backend_roles.iter())
        .filter_map(|role| role.strip_prefix("index:"))
        .collect();
    grants.is_empty() || grants.iter().any(|pattern| glob_matches(pattern, index))
}

fn roles_match(sec: &SecurityContext, allowed_roles: &[String]) -> bool {
    if allowed_roles.is_empty() {
        return true;
    }
    allowed_roles.iter().any(|allowed| {
        sec.principal.username == *allowed
            || sec.principal.roles.iter().any(|role| role == allowed)
            || sec
                .principal
                .backend_roles
                .iter()
                .any(|role| role == allowed)
    })
}

fn dls_matches(sec: &SecurityContext, source: &JsonValue) -> bool {
    match &sec.dls {
        quorix_common::DlsFilter::Unrestricted => true,
        quorix_common::DlsFilter::Predicate { raw_query_json, .. } => {
            match parse_json(raw_query_json) {
                Ok(query) => query_matches(unwrap_query(&query), source),
                Err(_) => false,
            }
        }
    }
}

fn project_source(source: &JsonValue, sec: &SecurityContext) -> JsonValue {
    if sec.principal.username.is_empty()
        && sec.principal.roles.is_empty()
        && sec.principal.backend_roles.is_empty()
        && sec.is_unrestricted()
    {
        return source.clone();
    }
    let Some(map) = source.as_object() else {
        return source.clone();
    };
    let mut projected = JsonValue::object();
    for (key, value) in map {
        if !sec.is_field_allowed(key) {
            continue;
        }
        if sec.masking_rule_for(key).is_some() {
            projected.insert(key.clone(), JsonValue::string("[MASKED]"));
        } else {
            projected.insert(key.clone(), value.clone());
        }
    }
    projected
}

fn index_matches(patterns: &[String], index: &str) -> bool {
    if patterns.is_empty() {
        return true;
    }
    patterns.iter().any(|pattern| glob_matches(pattern, index))
}

/// Simple glob matcher where `*` matches any sequence of characters.
#[must_use]
pub fn glob_matches(pattern: &str, text: &str) -> bool {
    let pat: Vec<char> = pattern.chars().collect();
    let txt: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star: Option<usize> = None;
    let mut mark = 0usize;
    while ti < txt.len() {
        if pi < pat.len() && (pat[pi] == '?' || pat[pi] == txt[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == '*' {
            star = Some(pi);
            mark = ti;
            pi += 1;
        } else if let Some(star_idx) = star {
            pi = star_idx + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == '*' {
        pi += 1;
    }
    pi == pat.len()
}

fn field_value<'a>(source: &'a JsonValue, field: &str) -> Option<&'a JsonValue> {
    source
        .get(field)
        .or_else(|| lookup_path(source, field))
        .or_else(|| {
            source
                .get("_source")
                .and_then(|inner| lookup_path(inner, field))
        })
}

fn values_equal(source: &JsonValue, field: &str, expected: &JsonValue) -> bool {
    let Some(actual) = field_value(source, field) else {
        return false;
    };
    if actual == expected {
        return true;
    }
    match (actual, expected) {
        (JsonValue::Number(a), JsonValue::Number(b)) => (a - b).abs() < f64::EPSILON,
        (JsonValue::String(a), JsonValue::String(b)) => a.eq_ignore_ascii_case(b),
        (JsonValue::Bool(a), JsonValue::String(b)) | (JsonValue::String(b), JsonValue::Bool(a)) => {
            a.to_string() == b.to_ascii_lowercase()
        }
        _ => plain_key(actual) == plain_key(expected),
    }
}

/// Evaluates a lightweight Query DSL subset against a document source.
#[must_use]
pub fn query_matches(query: &JsonValue, source: &JsonValue) -> bool {
    let Some(map) = query.as_object() else {
        return true;
    };
    if map.is_empty() {
        return true;
    }
    for (clause, value) in map {
        let matched = match clause.as_str() {
            "match_all" => true,
            "match_none" => false,
            "term" | "match" | "match_phrase" => {
                let ignore_case = clause != "term";
                match_clause(value, source, ignore_case)
            }
            "terms" => terms_clause(value, source),
            "range" => range_clause(value, source),
            "bool" => bool_clause(value, source),
            "query_string" | "simple_query_string" => query_string_clause(value, source),
            "exists" => exists_clause(value, source),
            "wildcard" => wildcard_clause(value, source),
            _ => true,
        };
        if !matched {
            return false;
        }
    }
    true
}

fn match_clause(value: &JsonValue, source: &JsonValue, ignore_case: bool) -> bool {
    let Some(map) = value.as_object() else {
        return false;
    };
    let mut matched = true;
    for (field, expected) in map {
        if field == "boost" || field == "_name" {
            continue;
        }
        let expected_value = expected
            .get("query")
            .or_else(|| expected.get("value"))
            .unwrap_or(expected);
        let Some(actual) = field_value(source, field) else {
            return false;
        };
        matched = if ignore_case {
            let text = plain_key(actual).to_ascii_lowercase();
            let needle = match expected_value {
                JsonValue::String(s) => s.to_ascii_lowercase(),
                other => plain_key(other).to_ascii_lowercase(),
            };
            text == needle || text.contains(&needle)
        } else {
            values_equal(source, field, expected_value)
        };
        if !matched {
            return false;
        }
    }
    matched
}

fn terms_clause(value: &JsonValue, source: &JsonValue) -> bool {
    let Some(map) = value.as_object() else {
        return false;
    };
    for (field, expected) in map {
        let Some(values) = expected.as_array() else {
            return false;
        };
        let any = values.iter().any(|item| {
            let item = item
                .get("value")
                .or_else(|| item.get("query"))
                .unwrap_or(item);
            values_equal(source, field, item)
        });
        if !any {
            return false;
        }
    }
    true
}

fn range_clause(value: &JsonValue, source: &JsonValue) -> bool {
    let Some(map) = value.as_object() else {
        return false;
    };
    for (field, bounds) in map {
        let Some(actual) = field_value(source, field) else {
            return false;
        };
        let Some(bound_map) = bounds.as_object() else {
            return false;
        };
        for (op, bound) in bound_map {
            if matches!(op.as_str(), "format" | "time_zone" | "boost") {
                continue;
            }
            let Some(bound_value) = bound.get("value").unwrap_or(bound).as_f64() else {
                return false;
            };
            let Some(actual_num) = actual.as_f64() else {
                return false;
            };
            let ok = match op.as_str() {
                "gt" => actual_num > bound_value,
                "gte" => actual_num >= bound_value,
                "lt" => actual_num < bound_value,
                "lte" => actual_num <= bound_value,
                _ => true,
            };
            if !ok {
                return false;
            }
        }
    }
    true
}

fn bool_clause(value: &JsonValue, source: &JsonValue) -> bool {
    let clauses = |key: &str| -> Vec<&JsonValue> {
        match value.get(key) {
            Some(JsonValue::Array(items)) => items.iter().collect(),
            Some(single) => vec![single],
            None => Vec::new(),
        }
    };
    let must = clauses("must");
    let filter = clauses("filter");
    let should = clauses("should");
    let must_not = clauses("must_not");
    if must
        .iter()
        .chain(filter.iter())
        .any(|q| !query_matches(q, source))
    {
        return false;
    }
    if must_not.iter().any(|q| query_matches(q, source)) {
        return false;
    }
    if !should.is_empty() && must.is_empty() && filter.is_empty() {
        return should.iter().any(|q| query_matches(q, source));
    }
    true
}

fn query_string_clause(value: &JsonValue, source: &JsonValue) -> bool {
    let query = match value {
        JsonValue::String(text) => text.as_str(),
        other => other.get_str("query").unwrap_or(""),
    };
    for token in query.split_whitespace() {
        if token.eq_ignore_ascii_case("AND") || token.eq_ignore_ascii_case("OR") {
            continue;
        }
        if let Some((field, expected)) = token.split_once(':') {
            let expected = expected.trim_matches('"');
            let Some(actual) = field_value(source, field) else {
                return false;
            };
            let text = plain_key(actual).to_ascii_lowercase();
            if !text.contains(&expected.to_ascii_lowercase()) {
                return false;
            }
        } else {
            let needle = token.trim_matches('"').to_ascii_lowercase();
            let haystack = source.to_json_string().to_ascii_lowercase();
            if !haystack.contains(&needle) {
                return false;
            }
        }
    }
    true
}

fn exists_clause(value: &JsonValue, source: &JsonValue) -> bool {
    let Some(field) = value.get_str("field") else {
        return false;
    };
    field_value(source, field).is_some_and(|v| !matches!(v, JsonValue::Null))
}

fn wildcard_clause(value: &JsonValue, source: &JsonValue) -> bool {
    let Some(map) = value.as_object() else {
        return false;
    };
    for (field, expected) in map {
        let pattern = expected
            .get("value")
            .and_then(JsonValue::as_str)
            .or_else(|| expected.as_str());
        let Some(pattern) = pattern else {
            return false;
        };
        let Some(actual) = field_value(source, field) else {
            return false;
        };
        if !glob_matches(pattern, &plain_key(actual)) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::Principal;

    fn doc(index: &str, id: &str, body: &str) -> AlertDocument {
        AlertDocument::new(index, id, parse_json(body).expect("json"))
    }

    #[test]
    fn tenant_role_and_dls_filters_apply() {
        let backend = InMemoryAlertingBackend::new();
        backend.add_document(doc("logs-1", "1", r#"{"status":"error","org":"acme"}"#));
        backend.add_document(
            doc(
                "logs-1",
                "2",
                r#"{"status":"error","org":"other","tenant":"acme"}"#,
            )
            .with_tenant("acme"),
        );
        backend.add_document(
            doc(
                "logs-1",
                "3",
                r#"{"status":"error","org":"acme","tenant":"global"}"#,
            )
            .with_allowed_roles(vec!["admin".to_owned()]),
        );

        let low = SecurityContext::new(
            Principal::new("alice").with_roles(vec!["logs_reader".to_owned()]),
            Tenant::Global,
            1,
        );
        let request = SearchRequest::new(vec!["logs-*".to_owned()]);
        let result = backend.search(&request, &low);
        assert_eq!(result.total_hits, 1);
        assert_eq!(result.hits[0].id, "1");

        let dls = SecurityContext::new(
            Principal::new("alice").with_roles(vec!["logs_reader".to_owned()]),
            Tenant::Global,
            1,
        )
        .with_dls(quorix_common::DlsFilter::Predicate {
            expr_hash: 1,
            raw_query_json: r#"{"term":{"org":"missing"}}"#.to_owned(),
            has_user_substitution: false,
        });
        assert_eq!(backend.search(&request, &dls).total_hits, 0);
    }
}
