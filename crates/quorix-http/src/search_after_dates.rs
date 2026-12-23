//! Reads the date strings of a `search_after` cursor with the format of the sorted field.

use quorix_common::{FieldType, IndexMapping};
use quorix_search::{SearchRequest, SortField, SortValue};

/// Replaces a text cursor value of a `date` or `date_nanos` sort field with the epoch value the
/// sort compares (milliseconds, or nanoseconds for `date_nanos`). Text that does not parse stays
/// as it is.
pub(crate) fn convert_date_search_after(request: &mut SearchRequest, mapping: &IndexMapping) {
    let Some(cursor) = request.search_after.as_mut() else {
        return;
    };
    for (spec, value) in request.sort.iter().zip(cursor.iter_mut()) {
        let (SortField::Field(name), SortValue::Keyword(text)) = (&spec.field, &*value) else {
            continue;
        };
        let Some(field) = mapping.get_field_path(name) else {
            continue;
        };
        let custom = quorix_index::field_date_format(field);
        let parsed = match field.field_type {
            FieldType::Date => {
                let format = custom.unwrap_or("strict_date_optional_time||epoch_millis");
                quorix_index::parse_date_format_bounds(text, format)
                    .and_then(|(ns, _)| i64::try_from(ns.div_euclid(1_000_000)).ok())
            }
            FieldType::DateNanos => {
                let format = custom.unwrap_or("strict_date_optional_time_nanos||epoch_millis");
                quorix_index::parse_date_format_bounds(text, format)
                    .and_then(|(ns, _)| i64::try_from(ns).ok())
            }
            _ => None,
        };
        if let Some(v) = parsed {
            *value = SortValue::I64(v);
        }
    }
}
