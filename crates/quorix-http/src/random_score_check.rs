//! Checks the `field` of `random_score` functions against the mapping of an index, the way
//! OpenSearch refuses them while it builds the query of a shard.

use quorix_common::{IndexMetadata, QuorixError, QuorixResult};
use quorix_query::{Query, ScoreFunctionKind};

/// Fails when a `random_score` function of `query` names a field that cannot feed it.
pub(crate) fn check_random_score_fields(meta: &IndexMetadata, query: &Query) -> QuorixResult<()> {
    match query {
        Query::Bool(b) => {
            for sub in b
                .must
                .iter()
                .chain(&b.filter)
                .chain(&b.should)
                .chain(&b.must_not)
            {
                check_random_score_fields(meta, sub)?;
            }
        }
        Query::ConstantScore(c) => check_random_score_fields(meta, &c.filter)?,
        Query::Nested(n) => check_random_score_fields(meta, &n.query)?,
        Query::Boosting(b) => {
            check_random_score_fields(meta, &b.positive)?;
            check_random_score_fields(meta, &b.negative)?;
        }
        Query::DisMax(d) => {
            for sub in &d.queries {
                check_random_score_fields(meta, sub)?;
            }
        }
        Query::FunctionScore(f) => {
            check_random_score_fields(meta, &f.query)?;
            for func in &f.functions {
                if let Some(filter) = &func.filter {
                    check_random_score_fields(meta, filter)?;
                }
                if let Some(ScoreFunctionKind::RandomScore(rs)) = &func.kind
                    && let Some(field) = rs.field.as_deref()
                {
                    check_field(meta, field)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn check_field(meta: &IndexMetadata, field: &str) -> QuorixResult<()> {
    let fail = |reason: String| {
        Err(QuorixError::query_creation_failed(
            QuorixError::IllegalArgument { reason },
        ))
    };
    match field {
        "_id" | "_seq_no" | "_index" => return Ok(()),
        "_version" => {
            return fail(
                "Fielddata is not supported on field [_version] of type [_version]".to_owned(),
            );
        }
        _ => {}
    }
    if let Some(mapping) = meta.mapping.get_field_path(field) {
        if mapping.field_type == quorix_common::FieldType::Text
            && !quorix_index::field_params(mapping).fielddata
        {
            return fail(format!(
                "Text fields are not optimised for operations that require per-document field data like aggregations and sorting, so these operations are disabled by default. Please use a keyword field instead. Alternatively, set fielddata=true on [{field}] in order to load field data by uninverting the inverted index. Note that this can use significant memory."
            ));
        }
        return Ok(());
    }
    if quorix_index::is_flat_object_ancestor(&meta.mapping, field).is_some() {
        return Ok(());
    }
    fail(format!(
        "Field [{field}] is not mapped on [[{}/{}]] and cannot be used as a source of random numbers.",
        meta.name, meta.uuid
    ))
}
