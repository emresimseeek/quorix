//! Checks of queries against the mapping of an index that OpenSearch makes while it builds the
//! query of a shard: the `field` of `random_score` functions and the values compared with
//! `_seq_no`.

use quorix_common::{IndexMetadata, QuorixError, QuorixResult};
use quorix_query::{Query, RangeBound, RangeValue, ScoreFunctionKind, TermValue};

/// Fails when a `random_score` function of `query` names a field that cannot feed it.
pub(crate) fn check_field_queries(meta: &IndexMetadata, query: &Query) -> QuorixResult<()> {
    match query {
        Query::Bool(b) => {
            for sub in b
                .must
                .iter()
                .chain(&b.filter)
                .chain(&b.should)
                .chain(&b.must_not)
            {
                check_field_queries(meta, sub)?;
            }
        }
        Query::ConstantScore(c) => check_field_queries(meta, &c.filter)?,
        Query::Nested(n) => check_field_queries(meta, &n.query)?,
        Query::Boosting(b) => {
            check_field_queries(meta, &b.positive)?;
            check_field_queries(meta, &b.negative)?;
        }
        Query::DisMax(d) => {
            for sub in &d.queries {
                check_field_queries(meta, sub)?;
            }
        }
        Query::FunctionScore(f) => {
            check_field_queries(meta, &f.query)?;
            for func in &f.functions {
                if let Some(filter) = &func.filter {
                    check_field_queries(meta, filter)?;
                }
                if let Some(ScoreFunctionKind::RandomScore(rs)) = &func.kind
                    && let Some(field) = rs.field.as_deref()
                {
                    check_field(meta, field)?;
                }
            }
        }
        Query::Term(q) if q.field == "_seq_no" => check_seq_no_term(&q.value)?,
        Query::Terms(q) if q.field == "_seq_no" => {
            for value in &q.values {
                check_seq_no_term(value)?;
            }
        }
        Query::Match(q) if q.field == "_seq_no" => check_seq_no_text(&q.query)?,
        Query::Range(q) if q.field == "_seq_no" => {
            for bound in [&q.lower, &q.upper] {
                if let RangeBound::Included(value) | RangeBound::Excluded(value) = bound {
                    match value {
                        RangeValue::Keyword(text) => check_seq_no_text(text)?,
                        RangeValue::Float(f) => check_seq_no_float(*f)?,
                        _ => {}
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn number_format_error(text: &str) -> QuorixError {
    QuorixError::query_creation_failed(QuorixError::IllegalArgument {
        reason: format!("For input string: \"{text}\""),
    })
}

/// A number is a sequence number when it has no decimal part.
fn check_seq_no_float(value: f64) -> QuorixResult<()> {
    if value.fract() == 0.0 {
        return Ok(());
    }
    Err(QuorixError::query_creation_failed(
        QuorixError::IllegalArgument {
            reason: format!("Value [{value}] has a decimal part"),
        },
    ))
}

/// Text is a sequence number when Java's `Long.parseLong` reads it.
fn check_seq_no_text(text: &str) -> QuorixResult<()> {
    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) && {
        let signed = text.strip_prefix('+').unwrap_or(text);
        signed.parse::<i64>().is_ok()
    } {
        return Ok(());
    }
    Err(number_format_error(text))
}

fn check_seq_no_term(value: &TermValue) -> QuorixResult<()> {
    match value {
        TermValue::Int(_) => Ok(()),
        TermValue::Float(f) => check_seq_no_float(*f),
        TermValue::String(text) => check_seq_no_text(text),
        TermValue::Uint(n) => Err(number_format_error(&n.to_string())),
        TermValue::Bool(b) => Err(number_format_error(&b.to_string())),
    }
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
