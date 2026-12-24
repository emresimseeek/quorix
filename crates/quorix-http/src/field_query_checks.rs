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
                // Without a seed the function hashes document ids and reads no field.
                if let Some(ScoreFunctionKind::RandomScore(rs)) = &func.kind
                    && rs.seed.is_some()
                    && let Some(field) = rs.field.as_deref()
                {
                    check_field(meta, field)?;
                }
            }
        }
        Query::Regexp(q) if q.field == "_index" => {
            return Err(QuorixError::QueryShard {
                reason: "Can only use regexp queries on keyword and text fields - not on [_index] which is of type [_index]".to_owned(),
                cause: None,
            });
        }
        Query::MatchPhrasePrefix(q) if q.field == "_index" => {
            return Err(QuorixError::query_creation_failed(
                QuorixError::IllegalArgument {
                    reason: "Can only use phrase prefix queries on text fields - not on [_index] which is of type [_index]".to_owned(),
                },
            ));
        }
        Query::Fuzzy(q) if q.field == "_index" => {
            return Err(QuorixError::query_creation_failed(
                QuorixError::IllegalArgument {
                    reason: "Can only use fuzzy queries on keyword and text fields - not on [_index] which is of type [_index]".to_owned(),
                },
            ));
        }
        Query::Range(q) if q.field == "_index" => {
            return Err(QuorixError::query_creation_failed(
                QuorixError::IllegalArgument {
                    reason: "Field [_index] of type [_index] does not support range queries"
                        .to_owned(),
                },
            ));
        }
        Query::Range(q) => {
            if let Some(ft) = no_range_field_type(meta, &q.field) {
                return Err(QuorixError::query_creation_failed(
                    QuorixError::IllegalArgument {
                        reason: format!(
                            "Field [{}] of type [{ft}] does not support range queries",
                            q.field
                        ),
                    },
                ));
            }
            if is_unsigned_long(meta, &q.field) {
                for bound in [&q.lower, &q.upper] {
                    if let RangeBound::Included(value) | RangeBound::Excluded(value) = bound {
                        match value {
                            RangeValue::Int(v) | RangeValue::DateMillis(v) => {
                                check_unsigned_double(*v as f64, &v.to_string())?;
                            }
                            RangeValue::Float(v) => check_unsigned_double(*v, &v.to_string())?,
                            _ => {}
                        }
                    }
                }
            } else if q.field == "_seq_no" {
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
        }
        Query::Fuzzy(q)
            if meta
                .mapping
                .get_field_path(&q.field)
                .is_some_and(|f| f.field_type == quorix_common::FieldType::ConstantKeyword) =>
        {
            return Err(QuorixError::query_creation_failed(
                QuorixError::IllegalArgument {
                    reason: format!(
                        "Can only use fuzzy queries on keyword and text fields - not on [{}] which is of type [constant_keyword]",
                        q.field
                    ),
                },
            ));
        }
        Query::MatchPhrasePrefix(q) => check_text_only(meta, &q.field, "phrase prefix")?,
        Query::Intervals(q) => check_intervals_text_only(meta, &q.field)?,
        Query::Term(q) if is_unsigned_long(meta, &q.field) => check_unsigned_term(&q.value)?,
        Query::Terms(q) if is_unsigned_long(meta, &q.field) => {
            // OpenSearch reads a negative whole number of a `terms` list as its two's complement
            // and does not refuse it.
            for value in q
                .values
                .iter()
                .filter(|v| !matches!(v, TermValue::Int(i) if *i < 0))
            {
                check_unsigned_term(value)?;
            }
        }
        Query::Term(q) if q.field == "_seq_no" => check_seq_no_term(&q.value)?,
        Query::Terms(q) if q.field == "_seq_no" => {
            for value in &q.values {
                check_seq_no_term(value)?;
            }
        }
        Query::Match(q) if q.field == "_seq_no" => check_seq_no_text(&q.query)?,
        _ => {}
    }
    Ok(())
}

fn no_range_field_type(meta: &IndexMetadata, field: &str) -> Option<&'static str> {
    let ft = meta.mapping.get_field_path(field)?.field_type;
    match ft {
        quorix_common::FieldType::GeoPoint => Some("geo_point"),
        quorix_common::FieldType::GeoShape => Some("geo_shape"),
        quorix_common::FieldType::Binary => Some("binary"),
        _ => None,
    }
}

fn check_intervals_text_only(meta: &IndexMetadata, field: &str) -> QuorixResult<()> {
    check_text_only(meta, field, "interval")?;
    if let Some(f) = meta.mapping.get_field_path(field)
        && f.field_type != quorix_common::FieldType::Text
    {
        return Err(QuorixError::query_creation_failed(
            QuorixError::IllegalArgument {
                reason: format!(
                    "Can only use interval queries on text fields - not on [{field}] which is of type [{}]",
                    f.field_type.as_str()
                ),
            },
        ));
    }
    Ok(())
}

/// A `flat_object` and the paths below it hold keywords, which these queries cannot read.
fn check_text_only(meta: &IndexMetadata, field: &str, kind: &str) -> QuorixResult<()> {
    let flat = meta
        .mapping
        .get_field_path(field)
        .is_some_and(|f| f.field_type == quorix_common::FieldType::FlatObject)
        || quorix_index::is_flat_object_ancestor(&meta.mapping, field).is_some();
    if !flat {
        return Ok(());
    }
    Err(QuorixError::query_creation_failed(
        QuorixError::IllegalArgument {
            reason: format!(
                "Can only use {kind} queries on text fields - not on [{field}] which is of type [flat_object]"
            ),
        },
    ))
}

fn is_unsigned_long(meta: &IndexMetadata, field: &str) -> bool {
    meta.mapping
        .get_field_path(field)
        .is_some_and(|f| f.field_type == quorix_common::FieldType::UnsignedLong)
}

/// OpenSearch reads a bound as a double first: below zero and above 2^64 it is out of range.
fn check_unsigned_double(value: f64, shown: &str) -> QuorixResult<()> {
    if value < 0.0 || value >= 18_446_744_073_709_551_616.0 {
        return Err(QuorixError::query_creation_failed(
            QuorixError::IllegalArgument {
                reason: format!("Value [{shown}] is out of range for an unsigned long"),
            },
        ));
    }
    Ok(())
}

fn check_unsigned_term(value: &TermValue) -> QuorixResult<()> {
    match value {
        TermValue::Int(v) => check_unsigned_double(*v as f64, &v.to_string()),
        TermValue::Float(v) => check_unsigned_double(*v, &v.to_string()),
        TermValue::String(text) => {
            let parsed = quorix_query::float_lit::parse_java_f64(text)?;
            let beyond = match quorix_common::decimal::truncated_decimal(text.trim()) {
                Some((whole, _)) => whole > i128::from(u64::MAX),
                None => parsed >= 18_446_744_073_709_551_616.0,
            };
            if parsed < 0.0 || beyond {
                return Err(QuorixError::query_creation_failed(
                    QuorixError::IllegalArgument {
                        reason: format!("Value [{text}] is out of range for an unsigned long"),
                    },
                ));
            }
            Ok(())
        }
        TermValue::Uint(_) | TermValue::Bool(_) => Ok(()),
    }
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
        "_version" | "_routing" | "_source" | "_field_names" | "_ignored" | "_doc_count"
        | "_nested_path" => {
            return fail(format!(
                "Fielddata is not supported on field [{field}] of type [{field}]"
            ));
        }
        _ => {}
    }
    // An index without any mapping is empty, and the function then scores by document.
    if meta.mapping.fields.is_empty() {
        return Ok(());
    }
    if let Some(mapping) = meta.mapping.get_field_path(field) {
        use quorix_common::FieldType;
        let unmapped = matches!(mapping.field_type, FieldType::Object | FieldType::Nested);
        if unmapped {
            return fail(format!(
                "Field [{field}] is not mapped on [[{}/{}]] and cannot be used as a source of random numbers.",
                meta.name, meta.uuid
            ));
        }
        if matches!(
            mapping.field_type,
            FieldType::Completion | FieldType::Binary
        ) {
            let name = mapping.field_type.as_str();
            return fail(if mapping.field_type == FieldType::Binary {
                format!(
                    "Can't load fielddata on [{field}] because fielddata is unsupported on fields of type [{name}]. Use doc values instead."
                )
            } else {
                format!("Fielddata is not supported on field [{field}] of type [{name}]")
            });
        }
        if mapping.field_type == FieldType::Text && !quorix_index::field_params(mapping).fielddata {
            return fail(no_text_fielddata(field));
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

/// Why a text field without `fielddata` cannot give its values to a sort or an aggregation.
pub(crate) fn no_text_fielddata(field: &str) -> String {
    format!(
        "Text fields are not optimised for operations that require per-document field data like aggregations and sorting, so these operations are disabled by default. Please use a keyword field instead. Alternatively, set fielddata=true on [{field}] in order to load field data by uninverting the inverted index. Note that this can use significant memory."
    )
}
