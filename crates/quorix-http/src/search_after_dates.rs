//! Reads the date strings of a `search_after` cursor with the format of the sorted field.

use quorix_common::{FieldType, IndexMapping};
use quorix_search::{SearchRequest, SortField, SortValue};

/// Replaces a text cursor value of a `date` or `date_nanos` sort field with the epoch value the
/// sort compares: milliseconds, or nanoseconds for `date_nanos`. `numeric_type` of the clause goes
/// before the type of the field. Text that does not parse stays as it is.
pub(crate) fn convert_date_search_after(request: &mut SearchRequest, mapping: &IndexMapping) {
    let Some(cursor) = request.search_after.as_mut() else {
        return;
    };
    for (spec, value) in request.sort.iter().zip(cursor.iter_mut()) {
        let (SortField::Field(name), SortValue::Keyword(text)) = (&spec.field, &*value) else {
            continue;
        };
        let Some(field) = mapping.get_field_path(name).and_then(|f| {
            if f.field_type == FieldType::Alias {
                f.alias_path
                    .as_deref()
                    .and_then(|target| mapping.get_field_path(target))
            } else {
                Some(f)
            }
        }) else {
            continue;
        };
        let custom = quorix_index::field_date_format(field);
        let default_format = match field.field_type {
            FieldType::Date => "strict_date_optional_time||epoch_millis",
            FieldType::DateNanos => "strict_date_optional_time_nanos||epoch_millis",
            _ => continue,
        };
        let in_nanos = match spec.numeric_type.as_deref() {
            Some("date_nanos") => true,
            Some("date" | "double") => false,
            _ => field.field_type == FieldType::DateNanos,
        };
        let parsed = quorix_index::parse_date_format_bounds(text, custom.unwrap_or(default_format))
            .and_then(|(ns, _)| {
                let value = if in_nanos {
                    ns
                } else {
                    ns.div_euclid(1_000_000)
                };
                i64::try_from(value).ok()
            });
        if let Some(v) = parsed {
            *value = SortValue::I64(v);
        }
    }
}
