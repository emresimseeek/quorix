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

/// Rejects a `missing` value that the sorted numeric or date type cannot read.
pub(crate) fn check_numeric_missing(type_name: &str, missing: &SortValue) -> QuorixResult<()> {
    let numeric = matches!(
        type_name,
        "long"
            | "integer"
            | "short"
            | "byte"
            | "double"
            | "float"
            | "half_float"
            | "scaled_float"
            | "unsigned_long"
            | "boolean"
    );
    let date = matches!(type_name, "date" | "date_nanos");
    if !numeric && !date {
        return Ok(());
    }
    let text = match missing {
        SortValue::Keyword(s) if s != "_first" && s != "_last" => s.clone(),
        SortValue::Bool(b) => b.to_string(),
        _ => return Ok(()),
    };
    let fits = if date {
        text.starts_with(['+', '-'])
            || quorix_index::parse_date_format_bounds(
                &text,
                "strict_date_optional_time||epoch_millis",
            )
            .is_some()
    } else {
        text.trim().parse::<f64>().is_ok()
    };
    if fits {
        return Ok(());
    }
    Err(QuorixError::IllegalArgument {
        reason: format!("For input string: \"{text}\""),
    })
}
