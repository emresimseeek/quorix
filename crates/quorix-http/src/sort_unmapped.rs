//! Checks of `unmapped_type` and `missing` in sort clauses.

use quorix_common::{QuorixError, QuorixResult};
use quorix_search::SortValue;

/// Rejects an `unmapped_type` that cannot be sorted on, as OpenSearch does when the field is
/// unmapped.
pub(crate) fn check_unmapped_type(type_name: &str) -> QuorixResult<()> {
    let reason = match type_name {
        "long" | "integer" | "short" | "byte" | "double" | "float" | "half_float"
        | "unsigned_long" | "keyword" | "date" | "date_nanos" | "boolean" | "ip" | "wildcard"
        | "version" => return Ok(()),
        "scaled_float" => "Field [scaling_factor] is required".to_owned(),
        "text" | "match_only_text" | "search_as_you_type" => {
            "Text fields are not optimised for operations that require per-document field data \
             like aggregations and sorting, so these operations are disabled by default. Please \
             use a keyword field instead. Alternatively, set fielddata=true on [__anonymous_text] \
             in order to load field data by uninverting the inverted index. Note that this can \
             use significant memory."
                .to_owned()
        }
        "geo_point" | "geo_shape" => format!(
            "can't sort on {type_name} field without using specific sorting feature, like \
             geo_distance"
        ),
        "binary" => "Can't load fielddata on [__anonymous_binary] because fielddata is \
                     unsupported on fields of type [binary]. Use doc values instead."
            .to_owned(),
        "completion" => {
            "Fielddata is not supported on field [__anonymous_completion] of type [completion]"
                .to_owned()
        }
        "flat_object" => "Field [__anonymous_flat_object] of type [flat_object] does not \
                          support doc_value in root field"
            .to_owned(),
        "object" | "nested" => {
            return Err(QuorixError::Internal {
                reason: format!(
                    "class org.opensearch.index.mapper.ObjectMapper cannot be cast to class \
                     org.opensearch.index.mapper.FieldMapper (unmapped_type [{type_name}])"
                ),
                caused_by: None,
            });
        }
        other => format!("No mapper found for type [{other}]"),
    };
    Err(QuorixError::IllegalArgument { reason })
}

#[derive(Clone, Copy, PartialEq)]
enum MissingKind {
    Integer,
    Float,
    Text,
    Other,
}

fn missing_kind(type_name: &str) -> MissingKind {
    match type_name {
        "long" | "integer" | "short" | "byte" | "boolean" | "date" | "date_nanos" => {
            MissingKind::Integer
        }
        "double" | "float" | "half_float" | "scaled_float" => MissingKind::Float,
        "keyword" | "text" | "match_only_text" | "search_as_you_type" | "wildcard" => {
            MissingKind::Text
        }
        _ => MissingKind::Other,
    }
}

/// Rejects a `missing` value that the sorted numeric or date type cannot read: whole-number types
/// read a string like `Long.parseLong`, floating types like `Double.parseDouble`.
pub(crate) fn check_numeric_missing(type_name: &str, missing: &SortValue) -> QuorixResult<()> {
    let kind = match type_name {
        "unsigned_long" => MissingKind::Integer,
        _ => missing_kind(type_name),
    };
    if kind != MissingKind::Integer && kind != MissingKind::Float {
        return Ok(());
    }
    let text = match missing {
        SortValue::Keyword(s) if s != "_first" && s != "_last" => s.clone(),
        SortValue::Bool(b) => b.to_string(),
        _ => return Ok(()),
    };
    let fits = if kind == MissingKind::Integer {
        text.parse::<i128>().is_ok()
    } else {
        text.trim().parse::<f64>().is_ok()
    };
    if fits {
        return Ok(());
    }
    let reason = format!("For input string: \"{text}\"");
    Err(QuorixError::Typed {
        status: 400,
        error_type: "number_format_exception".to_owned(),
        reason: reason.clone(),
        caused_by: Some(Box::new(quorix_common::CausedBy::new(
            "number_format_exception",
            reason,
        ))),
    })
}

/// A whole number cut to the width of the sorted type, as Java narrows it.
fn wrap_integer(type_name: &str, value: i128) -> SortValue {
    SortValue::I64(match type_name {
        "integer" => i64::from(value as i32),
        "short" => i64::from(value as i16),
        "byte" => i64::from(value as i8),
        _ => value as i64,
    })
}

/// Turns the custom `missing` value of every sort clause into the kind of value its field sorts
/// by: a string for a number field becomes a number, a number for a keyword field a string.
pub(crate) fn normalize_missing(
    engine: &crate::engine::SingleNodeEngine,
    indices: &[String],
    sort: &mut [quorix_search::SortSpec],
    sec: &quorix_common::SecurityContext,
) {
    for spec in sort {
        let quorix_search::SortField::Field(name) = &spec.field else {
            continue;
        };
        let quorix_search::SortMissing::Custom(missing) = &mut spec.missing else {
            continue;
        };
        let mapped = engine.field_type_for_targets_sec(indices, name, sec);
        let type_name = match (&mapped, &spec.unmapped_type) {
            (Some(kind), _) => kind.as_str().to_owned(),
            (None, Some(t)) => t.clone(),
            _ => continue,
        };
        let replaced = match (missing_kind(&type_name), &*missing) {
            (MissingKind::Integer, SortValue::Keyword(s)) => s
                .parse::<i64>()
                .ok()
                .map(|v| wrap_integer(&type_name, i128::from(v))),
            (MissingKind::Integer, SortValue::F64(v)) if v.is_finite() => {
                Some(wrap_integer(&type_name, *v as i128))
            }
            (MissingKind::Integer, SortValue::I64(v))
                if type_name != "date" && type_name != "long" =>
            {
                Some(wrap_integer(&type_name, i128::from(*v)))
            }
            (MissingKind::Float, SortValue::Keyword(s)) => {
                s.trim().parse::<f64>().ok().map(SortValue::F64)
            }
            (MissingKind::Text, SortValue::I64(v)) => Some(SortValue::Keyword(v.to_string())),
            (MissingKind::Text, SortValue::U64(v)) => Some(SortValue::Keyword(v.to_string())),
            (MissingKind::Text, SortValue::Bool(v)) => Some(SortValue::Keyword(v.to_string())),
            (MissingKind::Text, SortValue::F64(v)) => {
                Some(SortValue::Keyword(if v.fract() == 0.0 && v.abs() < 1e15 {
                    format!("{v:.1}")
                } else {
                    v.to_string()
                }))
            }
            _ => None,
        };
        if let Some(value) = replaced {
            *missing = value;
        }
    }
}

/// A sort over indices that map the field as `unsigned_long` in one and as another type in
/// another cannot be merged.
pub(crate) fn check_unsigned_long_mix(
    engine: &crate::engine::SingleNodeEngine,
    indices: &[String],
    sort: &[quorix_search::SortSpec],
    sec: &quorix_common::SecurityContext,
) -> QuorixResult<()> {
    if indices.len() < 2 {
        return Ok(());
    }
    for spec in sort {
        let quorix_search::SortField::Field(name) = &spec.field else {
            continue;
        };
        let types: Vec<Option<quorix_common::FieldType>> = indices
            .iter()
            .map(|index| engine.field_type_for_targets_sec(std::slice::from_ref(index), name, sec))
            .collect();
        let mapped: Vec<quorix_common::FieldType> = types.into_iter().flatten().collect();
        let unsigned = mapped.contains(&quorix_common::FieldType::UnsignedLong);
        if unsigned
            && mapped
                .iter()
                .any(|kind| *kind != quorix_common::FieldType::UnsignedLong)
        {
            return Err(QuorixError::shard_failed(
                "query",
                indices.first().map_or("", String::as_str),
                QuorixError::IllegalArgument {
                    reason: "Can't do sort across indices, as a field has [unsigned_long] type in one index, and different type in another index!".to_owned(),
                },
            ));
        }
    }
    Ok(())
}
