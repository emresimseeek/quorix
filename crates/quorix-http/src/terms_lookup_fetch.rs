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
        quorix_query::terms_lookup::resolve_terms_lookups(query, &mut |lookup| {
            self.fetch_lookup_values(lookup, sec)
        })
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
