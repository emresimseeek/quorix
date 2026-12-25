//! Fetches the values of `terms` lookups: from one document or from the hits of a query on
//! another index. Reads run with the security context of the search.

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_query::{Query, TermValue, TermsLookupQuery};
use quorix_search::SearchRequest;
use serde_json::Value;

use crate::engine::SingleNodeEngine;

/// Hits a lookup query may read, as OpenSearch bounds it by `max_clause_count`.
const MAX_LOOKUP_HITS: usize = 1_024;

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

/// Collects the scalars found at `path` (dotted names may span object levels) in `value`.
fn extract_at(value: &Value, path: &[&str], out: &mut Vec<TermValue>) {
    if let Value::Array(items) = value {
        for item in items {
            extract_at(item, path, out);
        }
        return;
    }
    if path.is_empty() {
        match value {
            Value::String(s) => out.push(TermValue::String(s.clone())),
            Value::Bool(b) => out.push(TermValue::Bool(*b)),
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    out.push(TermValue::Int(i));
                } else if let Some(u) = n.as_u64() {
                    out.push(TermValue::Uint(u));
                } else if let Some(f) = n.as_f64() {
                    out.push(TermValue::Float(f));
                }
            }
            _ => {}
        }
        return;
    }
    let Value::Object(map) = value else {
        return;
    };
    for split in 1..=path.len() {
        if let Some(child) = map.get(&path[..split].join(".")) {
            extract_at(child, &path[split..], out);
        }
    }
}

fn term_value_to_json(value: TermValue) -> Value {
    match value {
        TermValue::String(s) => Value::String(s),
        TermValue::Bool(b) => Value::Bool(b),
        TermValue::Int(i) => Value::from(i),
        TermValue::Uint(u) => Value::from(u),
        TermValue::Float(f) => serde_json::Number::from_f64(f).map_or(Value::Null, Value::Number),
    }
}

/// Extracts scalar values at dotted `path` from a JSON `_source` document as JSON values.
#[must_use]
pub fn extract_terms_json(source: &[u8], path: &str) -> Vec<Value> {
    let mut values = Vec::new();
    values_from_source(source, path, &mut values);
    values.into_iter().map(term_value_to_json).collect()
}

/// Decodes a base64 roaring bitmap `terms` lookup value into JSON scalar values.
///
/// # Errors
///
/// Returns an error if the bitmap cannot be decoded.
pub fn decode_terms_bitmap(encoded: &str) -> QuorixResult<Vec<Value>> {
    Ok(quorix_query::terms_lookup::decode_bitmap(encoded)?
        .into_iter()
        .map(term_value_to_json)
        .collect())
}

fn values_from_source(source: &[u8], path: &str, out: &mut Vec<TermValue>) {
    if let Ok(doc) = serde_json::from_slice::<Value>(source) {
        let parts: Vec<&str> = path.split('.').collect();
        extract_at(&doc, &parts, out);
    }
}

impl SingleNodeEngine {
    /// Replaces the `terms` lookups of `query` with the values they fetch. Leaves a query
    /// without lookups untouched.
    pub(crate) fn resolve_terms_lookups(
        &self,
        query: &Query,
        sec: &SecurityContext,
    ) -> QuorixResult<Query> {
        if !quorix_query::terms_lookup::contains_terms_lookup(query) {
            return Ok(query.clone());
        }
        let mut shapes = |lookup: &quorix_index::lucene_shape::ShapeLookup, cartesian: bool| {
            self.fetch_indexed_shape(lookup, cartesian, sec)
        };
        quorix_query::terms_lookup::resolve_lookups(
            query,
            &mut |lookup| self.fetch_lookup_values(lookup, sec),
            &mut shapes,
        )
    }

    pub(crate) fn fetch_lookup_values(
        &self,
        lookup: &TermsLookupQuery,
        sec: &SecurityContext,
    ) -> QuorixResult<Vec<TermValue>> {
        let mut values = Vec::new();
        if let Some(id) = &lookup.id {
            if let Some(doc) = self.get_doc_with_security(&lookup.index, id, true, false, sec)? {
                values_from_source(&doc.source, &lookup.path, &mut values);
            }
        } else if let Some(inner) = &lookup.query {
            let inner = self.resolve_terms_lookups(inner, sec)?;
            let targets = [lookup.index.clone()];
            let max_terms = self.index_limit(
                &targets,
                "max_terms_count",
                crate::index_settings::DEFAULT_MAX_TERMS_COUNT,
            );
            let fetch_size = max_terms.min(MAX_LOOKUP_HITS);
            let mut request = SearchRequest::new(lookup.index.clone(), inner);
            request.size = fetch_size;
            request.track_total_hits = quorix_query::TrackTotalHits::Count(fetch_size as u64 + 1);
            let result = self.search_with_security(&targets, &request, sec)?;
            let total = result.response.total_hits.value;
            if total > fetch_size as u64 {
                return Err(illegal(format!(
                    "Terms lookup subquery total hits [{total}] exceed fetch limit [{fetch_size}]; filter may be incomplete."
                )));
            }
            for hit in &result.response.hits {
                if let Some(source) = &hit.source {
                    values_from_source(source, &lookup.path, &mut values);
                }
            }
        }
        if lookup.bitmap {
            let [TermValue::String(encoded)] = values.as_slice() else {
                return Err(illegal(
                    "Invalid value for bitmap type: Expected a single base64 encoded serialized bitmap.",
                ));
            };
            return quorix_query::terms_lookup::decode_bitmap(encoded);
        }
        let max_terms = self.index_limit(
            std::slice::from_ref(&lookup.index),
            "max_terms_count",
            crate::index_settings::DEFAULT_MAX_TERMS_COUNT,
        );
        if values.len() > max_terms {
            return Err(illegal(format!(
                "The number of terms [{}] used in the Terms Query request has exceeded the allowed maximum of [{max_terms}]. This maximum can be set by changing the [index.max_terms_count] index level setting.",
                values.len()
            )));
        }
        Ok(values)
    }
}

impl SingleNodeEngine {
    /// The parts of the shape a query refers to in a document of another index.
    pub(crate) fn fetch_indexed_shape(
        &self,
        lookup: &quorix_index::lucene_shape::ShapeLookup,
        cartesian: bool,
        sec: &SecurityContext,
    ) -> QuorixResult<Vec<quorix_index::lucene_shape::Part>> {
        let Some(doc) = self.get_doc_with_security(&lookup.index, &lookup.id, true, false, sec)?
        else {
            return Err(QuorixError::Typed {
                status: 400,
                error_type: "illegal_argument_exception".to_owned(),
                reason: format!("Shape with ID [{}] not found", lookup.id),
                caused_by: None,
            });
        };
        let path = lookup.path.as_deref().unwrap_or("shape");
        let missing = || QuorixError::Typed {
            status: 500,
            error_type: "illegal_state_exception".to_owned(),
            caused_by: None,
            reason: format!(
                "Shape with name [{}] found but missing {path} field",
                lookup.id
            ),
        };
        let source: Value = serde_json::from_slice(&doc.source).map_err(|_| missing())?;
        let mut node = &source;
        for step in path.split('.') {
            node = node.get(step).ok_or_else(missing)?;
        }
        let items: Vec<&Value> = match node {
            Value::Array(items) => items.iter().collect(),
            other => vec![other],
        };
        let mut parts = Vec::new();
        for item in items {
            let text = match item {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            parts.extend(
                quorix_index::lucene_shape::parse_query_shape(&text, cartesian).map_err(illegal)?,
            );
        }
        Ok(parts)
    }
}
