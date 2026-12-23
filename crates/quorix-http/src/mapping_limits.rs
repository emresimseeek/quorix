//! The mapping limits of an index (`index.mapping.depth.limit`, `field_name_length.limit`,
//! `nested_fields.limit`, `total_fields.limit`) checked when a mapping is created or extended.

use std::collections::BTreeMap;

use quorix_common::{
    FieldMapping, FieldType, IndexMapping, IndexSettings, QuorixError, QuorixResult,
};

use crate::index_settings::limit;

const DEFAULT_NAME_LENGTH: usize = usize::MAX;
const DEFAULT_NESTED_FIELDS: usize = 50;

/// Metadata field names OpenSearch counts against the name length limit, longest last.
const METADATA_NAMES: [&str; 4] = [
    "_routing",
    "_ignored",
    "_doc_count",
    "_data_stream_timestamp",
];

struct Limits {
    depth: usize,
    name_length: usize,
    nested: usize,
}

impl Limits {
    fn of(extra: &BTreeMap<String, String>, depth: usize) -> Self {
        Self {
            depth: limit(extra, "mapping.depth.limit", depth),
            name_length: limit(
                extra,
                "mapping.field_name_length.limit",
                DEFAULT_NAME_LENGTH,
            ),
            nested: limit(extra, "mapping.nested_fields.limit", DEFAULT_NESTED_FIELDS),
        }
    }
}

fn illegal(reason: String) -> QuorixError {
    QuorixError::IllegalArgument { reason }
}

fn is_object(field: &FieldMapping) -> bool {
    matches!(field.field_type, FieldType::Object | FieldType::Nested)
}

/// Walks `fields` below the object `parent` (empty for the root), checking depth and name length
/// and counting nested fields and all mappers.
fn walk<'a>(
    fields: impl Iterator<Item = (&'a String, &'a FieldMapping)>,
    parent: &str,
    limits: &Limits,
    nested: &mut usize,
    total: &mut usize,
) -> QuorixResult<()> {
    for (name, field) in fields {
        let leaf = name.rsplit('.').next().unwrap_or(name);
        if leaf.chars().count() > limits.name_length {
            return Err(illegal(format!(
                "Field name [{leaf}] is longer than the limit of [{}] characters",
                limits.name_length
            )));
        }
        *total += 1;
        let path = if parent.is_empty() {
            name.clone()
        } else {
            format!("{parent}.{name}")
        };
        if is_object(field) {
            // The root counts as the first level.
            if path.split('.').count() + 1 > limits.depth {
                return Err(illegal(format!(
                    "Limit of mapping depth [{}] has been exceeded due to object field [{path}]",
                    limits.depth
                )));
            }
            if field.field_type == FieldType::Nested {
                *nested += 1;
            }
        }
        walk(field.sub_fields.iter(), &path, limits, nested, total)?;
    }
    Ok(())
}

/// Checks a mapping that an index is created with.
pub(crate) fn check_new_mapping(
    mapping: &IndexMapping,
    settings: &IndexSettings,
) -> QuorixResult<()> {
    let (extra, default_total) = (&settings.extra, settings.total_fields_limit);
    let limits = Limits::of(extra, settings.mapping_depth_limit);
    // An index created without a mapping merges none, so the metadata fields are not checked.
    if !mapping.fields.is_empty()
        && let Some(name) = METADATA_NAMES
            .iter()
            .find(|name| name.len() > limits.name_length)
    {
        return Err(illegal(format!(
            "Field name [{name}] is longer than the limit of [{}] characters",
            limits.name_length
        )));
    }
    let (mut nested, mut total) = (0, 0);
    walk(mapping.fields.iter(), "", &limits, &mut nested, &mut total)?;
    if nested > limits.nested {
        return Err(illegal(format!(
            "Limit of nested fields [{}] has been exceeded",
            limits.nested
        )));
    }
    let total_limit = limit(extra, "mapping.total_fields.limit", default_total);
    if total > total_limit {
        return Err(illegal(format!(
            "Limit of total fields [{total_limit}] has been exceeded"
        )));
    }
    Ok(())
}

/// Checks the depth and name length of the fields a mapping update adds; the totals are checked
/// against the stored mapping when the update is applied.
pub(crate) fn check_update(added: &[FieldMapping], settings: &IndexSettings) -> QuorixResult<()> {
    let limits = Limits::of(&settings.extra, settings.mapping_depth_limit);
    let (mut nested, mut total) = (0, 0);
    let fields: Vec<(&String, &FieldMapping)> = added.iter().map(|f| (&f.name, f)).collect();
    walk(fields.into_iter(), "", &limits, &mut nested, &mut total)
}

/// Checks the fields a document adds to the mapping: their depth and name length, and the
/// metadata field names that every mapping update merges.
pub(crate) fn check_dynamic(added: &[FieldMapping], settings: &IndexSettings) -> QuorixResult<()> {
    if added.is_empty() {
        return Ok(());
    }
    check_update(added, settings)?;
    let limits = Limits::of(&settings.extra, settings.mapping_depth_limit);
    match METADATA_NAMES
        .iter()
        .find(|name| name.len() > limits.name_length)
    {
        Some(name) => Err(illegal(format!(
            "Field name [{name}] is longer than the limit of [{}] characters",
            limits.name_length
        ))),
        None => Ok(()),
    }
}

fn count_nested<'a>(
    fields: impl Iterator<Item = (&'a String, &'a FieldMapping)>,
    parent: &str,
    stored: Option<&IndexMapping>,
    only_new: bool,
    out: &mut usize,
) {
    for (name, field) in fields {
        let path = if parent.is_empty() {
            name.clone()
        } else {
            format!("{parent}.{name}")
        };
        if field.field_type == FieldType::Nested {
            let known = only_new
                && stored
                    .and_then(|m| m.get_field_path(&path))
                    .is_some_and(|f| f.field_type == FieldType::Nested);
            if !known {
                *out += 1;
            }
        }
        count_nested(field.sub_fields.iter(), &path, stored, only_new, out);
    }
}

/// Checks that the nested fields of the stored mapping and the new ones of an update stay within
/// `index.mapping.nested_fields.limit`.
pub(crate) fn check_update_nested(
    stored: &IndexMapping,
    added: &[FieldMapping],
    settings: &IndexSettings,
) -> QuorixResult<()> {
    let limit = limit(
        &settings.extra,
        "mapping.nested_fields.limit",
        DEFAULT_NESTED_FIELDS,
    );
    let mut total = 0;
    count_nested(stored.fields.iter(), "", None, false, &mut total);
    let fields: Vec<(&String, &FieldMapping)> = added.iter().map(|f| (&f.name, f)).collect();
    count_nested(fields.into_iter(), "", Some(stored), true, &mut total);
    if total > limit {
        return Err(illegal(format!(
            "Limit of nested fields [{limit}] has been exceeded"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(settings: &[(&str, &str)], mapping: &[u8]) -> QuorixResult<()> {
        let mapping = quorix_index::parse_mapping_body("idx", mapping).expect("mapping");
        let mut s = IndexSettings::new(1, 0);
        for (k, v) in settings {
            s.extra.insert((*k).to_owned(), (*v).to_owned());
        }
        check_new_mapping(&mapping, &s)
    }

    fn reason(result: QuorixResult<()>) -> String {
        match result {
            Err(QuorixError::IllegalArgument { reason }) => reason,
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn counts_objects_fields_and_multi_fields() {
        let body = br#"{"properties":{"o":{"properties":{"x":{"type":"keyword"}}},
            "t":{"type":"text","fields":{"k":{"type":"keyword"}}}}}"#;
        let key = "index.mapping.total_fields.limit";
        assert!(check(&[(key, "4")], body).is_ok());
        assert_eq!(
            reason(check(&[(key, "3")], body)),
            "Limit of total fields [3] has been exceeded"
        );
    }

    #[test]
    fn depth_counts_the_root_and_names_the_object() {
        let body =
            br#"{"properties":{"o":{"properties":{"p":{"properties":{"x":{"type":"keyword"}}}}}}}"#;
        let key = "index.mapping.depth.limit";
        assert!(check(&[(key, "3")], body).is_ok());
        assert_eq!(
            reason(check(&[(key, "2")], body)),
            "Limit of mapping depth [2] has been exceeded due to object field [o.p]"
        );
    }

    #[test]
    fn name_length_and_nested_fields_are_limited() {
        let body = br#"{"properties":{"abcdefghijklmnopqrstuvw":{"type":"keyword"}}}"#;
        assert_eq!(
            reason(check(
                &[("index.mapping.field_name_length.limit", "22")],
                body
            )),
            "Field name [abcdefghijklmnopqrstuvw] is longer than the limit of [22] characters"
        );
        let nested = br#"{"properties":{"o":{"type":"nested"}}}"#;
        assert_eq!(
            reason(check(&[("index.mapping.nested_fields.limit", "0")], nested)),
            "Limit of nested fields [0] has been exceeded"
        );
    }
}
