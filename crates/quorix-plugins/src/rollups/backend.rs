//! In-memory source/target document backend with fail-closed FGAC filtering shared by
//! rollup and transform execution engines.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::RwLock;

use quorix_common::{DlsFilter, SecurityContext, Tenant};

use super::json::{JsonValue, parse_json};

/// Document stored in the in-memory rollup/transform backend.
#[derive(Debug, Clone, PartialEq)]
pub struct DataDocument {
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

impl DataDocument {
    /// Creates a document deriving tenancy metadata from the source when present.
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

/// Thread-safe in-memory backend for rollup/transform source and target documents.
#[derive(Debug, Default)]
pub struct InMemoryDataBackend {
    documents: RwLock<Vec<DataDocument>>,
    checkpoints: RwLock<BTreeMap<String, JsonValue>>,
}

impl InMemoryDataBackend {
    /// Creates an empty backend.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a backend seeded with `documents`.
    #[must_use]
    pub fn with_documents(documents: Vec<DataDocument>) -> Self {
        Self {
            documents: RwLock::new(documents),
            checkpoints: RwLock::new(BTreeMap::new()),
        }
    }

    /// Adds a document to the backend.
    pub fn add_document(&self, document: DataDocument) {
        self.documents
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(document);
    }

    /// Inserts or replaces a document by `(index, id)`.
    pub fn upsert_document(&self, index: &str, id: &str, source: JsonValue, tenant: &str) -> bool {
        let mut docs = self
            .documents
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = docs
            .iter_mut()
            .find(|doc| doc.index == index && doc.id == id)
        {
            existing.source = source;
            existing.tenant = tenant.to_owned();
            existing.allowed_roles.clear();
            return false;
        }
        docs.push(DataDocument {
            index: index.to_owned(),
            id: id.to_owned(),
            source,
            tenant: tenant.to_owned(),
            allowed_roles: Vec::new(),
        });
        true
    }

    /// Inserts or replaces a document using the creator context's tenant scope.
    pub fn upsert_document_as(
        &self,
        index: &str,
        id: &str,
        source: JsonValue,
        sec: &SecurityContext,
    ) -> bool {
        let tenant = tenant_wire_name(sec);
        self.upsert_document(index, id, source, &tenant)
    }

    /// Deletes a document by `(index, id)`.
    pub fn delete_document(&self, index: &str, id: &str) -> bool {
        let mut docs = self
            .documents
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let before = docs.len();
        docs.retain(|doc| !(doc.index == index && doc.id == id));
        docs.len() != before
    }

    /// Returns all stored documents.
    #[must_use]
    pub fn documents(&self) -> Vec<DataDocument> {
        self.documents
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Returns all documents in a concrete index.
    #[must_use]
    pub fn documents_in_index(&self, index: &str) -> Vec<DataDocument> {
        let docs = self
            .documents
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        docs.iter()
            .filter(|doc| doc.index == index)
            .cloned()
            .collect()
    }

    /// Returns a single document by `(index, id)`.
    #[must_use]
    pub fn document(&self, index: &str, id: &str) -> Option<DataDocument> {
        self.documents
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .find(|doc| doc.index == index && doc.id == id)
            .cloned()
    }

    /// Returns documents matching `index_pattern` visible under `sec`, with FLS/masking applied.
    #[must_use]
    pub fn visible_documents(
        &self,
        index_pattern: &str,
        sec: &SecurityContext,
    ) -> Vec<DataDocument> {
        let docs = self
            .documents
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let admin = is_admin(sec);
        let mut visible: Vec<DataDocument> = docs
            .iter()
            .filter(|doc| index_pattern_matches(index_pattern, &doc.index))
            .filter(|doc| {
                if admin {
                    true
                } else {
                    visible_to_sec(doc, sec)
                }
            })
            .map(|doc| DataDocument {
                index: doc.index.clone(),
                id: doc.id.clone(),
                source: project_source(&doc.source, sec),
                tenant: doc.tenant.clone(),
                allowed_roles: doc.allowed_roles.clone(),
            })
            .collect();
        visible.sort_by(|a, b| a.index.cmp(&b.index).then_with(|| a.id.cmp(&b.id)));
        visible
    }

    /// Removes all documents and checkpoints.
    pub fn clear(&self) {
        self.documents
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.checkpoints
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Removes all documents in `index`.
    pub fn clear_index(&self, index: &str) {
        self.documents
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|doc| doc.index != index);
    }

    /// Persists an internal checkpoint JSON payload under `key`.
    pub fn put_checkpoint(&self, key: &str, value: JsonValue) {
        self.checkpoints
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key.to_owned(), value);
    }

    /// Loads an internal checkpoint JSON payload.
    #[must_use]
    pub fn get_checkpoint(&self, key: &str) -> Option<JsonValue> {
        self.checkpoints
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(key)
            .cloned()
    }

    /// Removes an internal checkpoint JSON payload.
    pub fn remove_checkpoint(&self, key: &str) {
        self.checkpoints
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(key);
    }
}

/// Returns the tenant wire tag for a [`SecurityContext`].
#[must_use]
pub fn tenant_wire_name(sec: &SecurityContext) -> String {
    match &sec.tenant {
        Tenant::Global => "global".to_owned(),
        Tenant::Private => format!("user:{}", sec.principal.username),
        Tenant::Custom(name) => name.clone(),
    }
}

/// Returns `true` when `sec` has administrative access to plugin resources.
#[must_use]
pub fn is_admin(sec: &SecurityContext) -> bool {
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
        "rollup_admin",
        "manage_rollup",
        "transform_admin",
        "manage_transform",
        "cluster_manager",
        "index_management_admin",
        "plugins_admin",
    ];
    sec.principal
        .roles
        .iter()
        .chain(sec.principal.backend_roles.iter())
        .any(|role| admin_roles.contains(&role.to_ascii_lowercase().as_str()))
}

/// Returns `true` when `doc` is visible under `sec` (tenant, index grant, roles, DLS).
#[must_use]
pub fn visible_to_sec(doc: &DataDocument, sec: &SecurityContext) -> bool {
    if !index_grants_match(sec, &doc.index) {
        return false;
    }
    if !tenant_matches(sec, &doc.tenant) {
        return false;
    }
    if !roles_match(sec, &doc.allowed_roles) {
        return false;
    }
    if !dls_matches(sec, &doc.source) {
        return false;
    }
    true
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
        DlsFilter::Unrestricted => true,
        DlsFilter::Predicate { raw_query_json, .. } => match parse_json(raw_query_json) {
            Ok(query) => query_matches(&query, source),
            Err(_) => false,
        },
    }
}

fn project_source(source: &JsonValue, sec: &SecurityContext) -> JsonValue {
    if is_admin(sec) {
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

fn index_pattern_matches(pattern: &str, index: &str) -> bool {
    if pattern.is_empty() || pattern == "*" {
        return true;
    }
    if pattern == index {
        return true;
    }
    if pattern.contains('*') || pattern.contains('?') {
        glob_matches(pattern, index)
    } else {
        false
    }
}

/// Simple glob matcher where `*` matches any sequence of characters and `?` one character.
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

/// Looks up a possibly dotted field path in a JSON object.
#[must_use]
pub fn lookup_path<'a>(source: &'a JsonValue, field: &str) -> Option<&'a JsonValue> {
    if let Some(value) = source.get(field) {
        return Some(value);
    }
    let mut current = source;
    for segment in field.split('.') {
        current = current.get(segment)?;
    }
    Some(current)
}

/// Returns a field value from a document source (or nested `_source`).
#[must_use]
pub fn field_value<'a>(source: &'a JsonValue, field: &str) -> Option<&'a JsonValue> {
    source
        .get(field)
        .or_else(|| lookup_path(source, field))
        .or_else(|| {
            source
                .get("_source")
                .and_then(|inner| lookup_path(inner, field))
        })
}

/// Returns a numeric field value if present and numeric (or numeric string).
#[must_use]
pub fn field_as_f64(source: &JsonValue, field: &str) -> Option<f64> {
    match field_value(source, field)? {
        JsonValue::Number(number) | JsonValue::Float(number) if number.is_finite() => Some(*number),
        JsonValue::String(text) => text.trim().parse::<f64>().ok().filter(|n| n.is_finite()),
        _ => None,
    }
}

/// Canonical plain string representation of a JSON scalar value.
#[must_use]
pub fn plain_key(value: &JsonValue) -> String {
    match value {
        JsonValue::String(text) => text.clone(),
        JsonValue::Number(number) | JsonValue::Float(number) => {
            if number.fract() == 0.0 && number.abs() < 9_007_199_254_740_992.0 {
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

/// Parses a timestamp value as Unix epoch milliseconds.
#[must_use]
pub fn parse_timestamp_ms(value: &JsonValue) -> Option<i64> {
    match value {
        JsonValue::Number(number) | JsonValue::Float(number) if number.is_finite() => {
            Some(*number as i64)
        }
        JsonValue::String(text) => {
            if let Ok(number) = text.trim().parse::<i64>() {
                return Some(number);
            }
            parse_iso8601_ms(text.trim())
        }
        _ => None,
    }
}

fn parse_iso8601_ms(text: &str) -> Option<i64> {
    let bytes = text.as_bytes();
    if bytes.len() < 19 {
        return None;
    }
    let year: i64 = text.get(0..4)?.parse().ok()?;
    let month: i64 = text.get(5..7)?.parse().ok()?;
    let day: i64 = text.get(8..10)?.parse().ok()?;
    let hour: i64 = text.get(11..13)?.parse().ok()?;
    let minute: i64 = text.get(14..16)?.parse().ok()?;
    let second: i64 = text.get(17..19)?.parse().ok()?;
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
        || !(0..=60).contains(&second)
    {
        return None;
    }
    let mut millis = 0i64;
    if text.as_bytes().get(19) == Some(&b'.') {
        let frac = text.get(20..)?;
        let digits: String = frac.chars().take_while(char::is_ascii_digit).collect();
        if digits.is_empty() {
            return None;
        }
        let mut padded = digits;
        while padded.len() < 3 {
            padded.push('0');
        }
        millis = padded.get(0..3)?.parse().ok()?;
    }
    let days = days_from_civil(year, month, day);
    let secs = days * 86_400 + hour * 3_600 + minute * 60 + second;
    Some(secs * 1_000 + millis)
}

fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = month + if month > 2 { -3 } else { 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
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
