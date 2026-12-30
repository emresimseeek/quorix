//! `exists` queries over a field pattern, and over an object that holds a `constant_keyword`.

use quorix_common::{FieldMapping, FieldType, QuorixError, QuorixResult};
use quorix_query::{BoolQuery, ConstantScoreQuery, ExistsQuery, Query};

use crate::fetch_fields::simple_match;
use crate::field_rules::VisibleMapping;

/// Metadata fields every document has.
const ALWAYS: [&str; 4] = ["_id", "_index", "_version", "_seq_no"];

/// Metadata fields an `exists` query cannot run on, with the failure.
fn refused(name: &str) -> Option<QuorixError> {
    let reason = match name {
        "_feature" => "Cannot run exists query on [_feature]",
        "_nested_path" => "Cannot run exists() query against the nested field path",
        "_data_stream_timestamp" => {
            "Cannot run exists query on internal field [_data_stream_timestamp]"
        }
        "_field_names" => "Cannot run exists query on _field_names",
        _ => return None,
    };
    Some(QuorixError::query_creation_failed(
        QuorixError::IllegalArgument {
            reason: reason.to_owned(),
        },
    ))
}

/// Leaf fields (and aliases) of the mapping with their paths; nested objects are left out
/// because their documents are searched with a `nested` query.
fn leaves<'a>(
    prefix: &str,
    fields: &'a std::collections::BTreeMap<String, FieldMapping>,
    out: &mut Vec<(String, &'a FieldMapping)>,
) {
    for (name, field) in fields {
        let path = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}.{name}")
        };
        match field.field_type {
            FieldType::Nested => continue,
            FieldType::Object => {}
            _ => out.push((path.clone(), field)),
        }
        leaves(&path, &field.sub_fields, out);
    }
}

fn exists_clause(path: &str, field: &FieldMapping) -> Query {
    if field.field_type == FieldType::ConstantKeyword {
        return Query::match_all();
    }
    Query::Exists(ExistsQuery {
        field: field.alias_path.clone().unwrap_or_else(|| path.to_owned()),
        boost: 1.0,
        is_leaf: true,
    })
}

fn constant_score(mut clauses: Vec<Query>, boost: f32) -> Query {
    match clauses.len() {
        0 => Query::match_none(),
        1 => Query::ConstantScore(ConstantScoreQuery {
            filter: Box::new(clauses.remove(0)),
            boost,
        }),
        _ => Query::ConstantScore(ConstantScoreQuery {
            filter: Box::new(Query::Bool(BoolQuery {
                should: clauses,
                ..BoolQuery::default()
            })),
            boost,
        }),
    }
}

fn has_constant_keyword(fields: &std::collections::BTreeMap<String, FieldMapping>) -> bool {
    fields.values().any(|field| {
        field.field_type == FieldType::ConstantKeyword || has_constant_keyword(&field.sub_fields)
    })
}

/// The query that `q` stands for when its field is a pattern, or an object with a
/// `constant_keyword` below it; `None` when `q` runs as it is.
pub(crate) fn expand(q: &ExistsQuery, visible: &VisibleMapping<'_>) -> QuorixResult<Option<Query>> {
    let mapping = visible.as_mapping();
    let mut all = Vec::new();
    leaves("", &mapping.fields, &mut all);
    if !q.field.contains('*') {
        if let Some(error) = refused(&q.field) {
            return Err(error);
        }
        if q.field == "_source" {
            return Err(QuorixError::QueryShard {
                reason: "The _source field is not searchable".to_owned(),
                cause: None,
            });
        }
        let holds_constant = mapping.get_field_path(&q.field).is_some_and(|f| {
            matches!(f.field_type, FieldType::Object | FieldType::Nested)
                && has_constant_keyword(&f.sub_fields)
        });
        return Ok(holds_constant.then(|| constant_score(vec![Query::match_all()], q.boost)));
    }
    let underscore = q.field.starts_with('_');
    let mut order = [
        "_feature",
        "_nested_path",
        "_data_stream_timestamp",
        "_field_names",
    ];
    if underscore {
        order.swap(0, 1);
    }
    for name in order {
        if simple_match(&q.field, name)
            && let Some(error) = refused(name)
        {
            return Err(error);
        }
    }
    if simple_match(&q.field, "_source") {
        return Err(QuorixError::QueryShard {
            reason: "The _source field is not searchable".to_owned(),
            cause: None,
        });
    }
    let mut clauses: Vec<Query> = ALWAYS
        .iter()
        .filter(|name| simple_match(&q.field, name))
        .map(|_| Query::match_all())
        .collect();
    for (path, field) in &all {
        if simple_match(&q.field, path) {
            clauses.push(exists_clause(path, field));
        }
    }
    Ok(Some(constant_score(clauses, q.boost)))
}
