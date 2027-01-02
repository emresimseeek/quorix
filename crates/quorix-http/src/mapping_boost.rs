//! Hands the `boost` mapping parameters of an index to the query kinds that expand their fields
//! when they run (`query_string`, `simple_query_string`, `multi_match`).

use quorix_common::{FieldMapping, IndexMapping};
use quorix_query::Query;

fn collect<'a>(
    fields: impl Iterator<Item = (&'a String, &'a FieldMapping)>,
    parent: &str,
    out: &mut Vec<(String, f32)>,
) {
    for (name, field) in fields {
        let path = if parent.is_empty() {
            name.clone()
        } else {
            format!("{parent}.{name}")
        };
        let boost = quorix_index::field_params(field).boost;
        if boost.to_bits() != 1.0_f32.to_bits() {
            out.push((path.clone(), boost));
        }
        collect(field.sub_fields.iter(), &path, out);
    }
}

/// The fields of `mapping` with a `boost` other than one.
pub(crate) fn field_boosts(mapping: &IndexMapping) -> Vec<(String, f32)> {
    let mut out = Vec::new();
    collect(mapping.fields.iter(), "", &mut out);
    out
}

/// The `boost` mapping parameters of the fields, and the `search_analyzer` parameters of
/// `multi_match` queries.
fn collect_search_analyzers<'a>(
    fields: impl Iterator<Item = (&'a String, &'a FieldMapping)>,
    parent: &str,
    out: &mut Vec<(String, String)>,
) {
    for (name, field) in fields {
        let path = if parent.is_empty() {
            name.clone()
        } else {
            format!("{parent}.{name}")
        };
        if let Some(sa) = quorix_index::field_search_analyzer(field) {
            out.push((path.clone(), sa.to_owned()));
        }
        collect_search_analyzers(field.sub_fields.iter(), &path, out);
    }
}

/// The fields of `mapping` that declare a `search_analyzer`.
pub(crate) fn field_search_analyzers(mapping: &IndexMapping) -> Vec<(String, String)> {
    let mut out = Vec::new();
    collect_search_analyzers(mapping.fields.iter(), "", &mut out);
    out
}

/// Sets the mapping boosts of a `query_string`, `simple_query_string` or `multi_match` query,
/// and the per-field `search_analyzer` overrides of a `multi_match` query.
pub(crate) fn attach(query: &Query, mapping: &IndexMapping) -> Option<Query> {
    match query {
        Query::QueryString(q) => {
            let mut out = q.clone();
            out.mapping_boosts = field_boosts(mapping);
            Some(Query::QueryString(out))
        }
        Query::SimpleQueryString(q) => {
            let mut out = q.clone();
            out.mapping_boosts = field_boosts(mapping);
            Some(Query::SimpleQueryString(out))
        }
        Query::MultiMatch(q) => {
            let mut out = q.clone();
            out.mapping_boosts = field_boosts(mapping);
            out.search_analyzers = field_search_analyzers(mapping);
            Some(Query::MultiMatch(out))
        }
        _ => None,
    }
}

/// The `boost` mapping parameter of one field, when it is not one.
pub(crate) fn field_boost(mapping: &IndexMapping, path: &str) -> Option<f32> {
    let boost = quorix_index::field_params(mapping.get_field_path(path)?).boost;
    (boost.to_bits() != 1.0_f32.to_bits()).then_some(boost)
}
