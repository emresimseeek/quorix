//! Splits a document into its root and the nested documents below it.

use std::collections::BTreeMap;

use quorix_common::{FieldMapping, FieldType, IndexMapping};
use serde_json::{Map, Value};

/// A nested document taken out of its parent.
pub(crate) struct NestedPart {
    /// Dotted path of the nested field, for example `comments.replies`.
    pub path: String,
    /// Depth below the root: 1 for a top-level nested field.
    pub depth: u8,
    /// The object as the client sent it, nested documents included.
    pub source: Vec<u8>,
    /// The object without the values of its own nested fields; indexed as this document.
    pub own: Option<Vec<u8>>,
}

/// Default of `index.mapping.nested_objects.limit`.
const DEFAULT_NESTED_OBJECTS: usize = 10_000;

/// Depth limit of nested documents, as OpenSearch limits nested objects by `max_depth`.
const MAX_DEPTH: u8 = 16;

fn is_container(value: &Value) -> bool {
    matches!(value, Value::Array(_) | Value::Object(_) | Value::Null)
}

/// Whether the root document holds a field below the nested fields of `chain`, outermost first,
/// each with its `include_in_parent` and `include_in_root` flags.
///
/// A copy climbs one level for every `include_in_parent`, and `include_in_root` hands the nested
/// document's fields, copies included, straight to the root.
pub(crate) fn reaches_root(chain: &[(bool, bool)]) -> bool {
    (0..chain.len()).any(|level| {
        chain[level + 1..].iter().all(|(in_parent, _)| *in_parent)
            && (chain[level].1 || (level == 0 && chain[level].0))
    })
}

/// Values of a nested field that `include_in_root` copies into the root document, keyed by the
/// dotted path of the field.
type RootCopies = Vec<(String, Vec<Value>)>;

fn take_nested(
    fields: &BTreeMap<String, FieldMapping>,
    object: &mut Map<String, Value>,
    prefix: &str,
    depth: u8,
    out: &mut Vec<NestedPart>,
    root_copies: &mut RootCopies,
) -> bool {
    let mut modified = false;
    for (name, field) in fields {
        if depth >= MAX_DEPTH {
            continue;
        }
        if field.field_type == FieldType::Object && !field.sub_fields.is_empty() {
            let obj_path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            match object.get_mut(name) {
                Some(Value::Object(child)) => {
                    if take_nested(&field.sub_fields, child, &obj_path, depth, out, root_copies) {
                        modified = true;
                    }
                }
                Some(Value::Array(items)) => {
                    for item in items {
                        if let Value::Object(child) = item
                            && take_nested(
                                &field.sub_fields,
                                child,
                                &obj_path,
                                depth,
                                out,
                                root_copies,
                            )
                        {
                            modified = true;
                        }
                    }
                }
                _ => {}
            }
            continue;
        }
        if field.field_type != FieldType::Nested {
            continue;
        }
        // A scalar stays in place so that the mapping rejects the document.
        if !object.get(name).is_some_and(is_container) {
            continue;
        }
        let Some(value) = object.remove(name) else {
            continue;
        };
        modified = true;
        let path = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}.{name}")
        };
        let items = match value {
            Value::Array(items) => items,
            Value::Object(_) => vec![value],
            _ => Vec::new(),
        };
        let in_parent = field.include_in_parent == Some(true);
        let in_root = field.include_in_root == Some(true);
        let mut copies = Vec::new();
        for mut item in items {
            let Value::Object(inner) = &mut item else {
                continue;
            };
            let Ok(source) = serde_json::to_vec(inner) else {
                continue;
            };
            let nested = take_nested(&field.sub_fields, inner, &path, depth + 1, out, root_copies);
            let own = if nested {
                serde_json::to_vec(inner).ok()
            } else {
                None
            };
            if in_parent || in_root {
                copies.push(item);
            }
            // Deeper documents come first, the document itself after them.
            out.push(NestedPart {
                path: path.clone(),
                depth,
                source,
                own,
            });
        }
        if copies.is_empty() {
            continue;
        }
        // At the first level the parent is the root: one copy serves both flags.
        if in_parent || depth == 1 {
            object.insert(name.clone(), Value::Array(copies.clone()));
        }
        if in_root && depth > 1 {
            root_copies.push((path, copies));
        }
    }
    modified
}

/// Fails a document whose nested documents outnumber `index.mapping.nested_objects.limit`.
pub(crate) fn check_nested_limit(
    count: usize,
    settings: &quorix_common::IndexSettings,
) -> quorix_common::QuorixResult<()> {
    let limit = crate::index_settings::limit(
        &settings.extra,
        "mapping.nested_objects.limit",
        DEFAULT_NESTED_OBJECTS,
    );
    if count > limit {
        return Err(quorix_common::QuorixError::MapperParsing {
            reason: format!(
                "The number of nested documents has exceeded the allowed limit of [{limit}]. \
                 This limit can be set by changing the [index.mapping.nested_objects.limit] \
                 index level setting."
            ),
            index: None,
            caused_by: None,
        });
    }
    Ok(())
}

/// Returns the root without its nested fields (`None` when it has none) and the nested documents
/// in block order: every document follows the documents nested below it.
pub(crate) fn split_nested_document(
    canonical: &[u8],
    mapping: &IndexMapping,
) -> (Option<Vec<u8>>, Vec<NestedPart>) {
    let Ok(Value::Object(mut root)) = serde_json::from_slice(canonical) else {
        return (None, Vec::new());
    };
    let mut parts = Vec::new();
    let mut root_copies = Vec::new();
    let modified = take_nested(
        &mapping.fields,
        &mut root,
        "",
        1,
        &mut parts,
        &mut root_copies,
    );
    // A dotted key reads as the object path, so the copies need no object of their own.
    for (path, copies) in root_copies {
        match root.entry(path) {
            serde_json::map::Entry::Occupied(mut e) => {
                if let Value::Array(items) = e.get_mut() {
                    items.extend(copies);
                }
            }
            serde_json::map::Entry::Vacant(e) => {
                e.insert(Value::Array(copies));
            }
        }
    }
    let parent = if modified {
        serde_json::to_vec(&Value::Object(root)).ok()
    } else {
        None
    };
    (parent, parts)
}

/// Wraps the object of a nested document in the objects of its path, the shape the mapping
/// reads its fields from.
pub(crate) fn wrap_in_path(path: &str, object: &[u8]) -> Vec<u8> {
    let mut wrapped = Vec::with_capacity(path.len() * 2 + object.len() + 8);
    let mut count = 0;
    for part in path.split('.') {
        wrapped.push(b'{');
        quorix_query::source_hydrate::write_json_string(part, &mut wrapped);
        wrapped.push(b':');
        count += 1;
    }
    wrapped.extend_from_slice(object);
    wrapped.resize(wrapped.len() + count, b'}');
    wrapped
}

#[cfg(test)]
mod tests {
    use super::reaches_root;

    #[test]
    fn copies_climb_through_include_in_parent_and_jump_with_include_in_root() {
        // Plain nested fields keep their values to themselves.
        assert!(!reaches_root(&[(false, false)]));
        assert!(reaches_root(&[(true, false)]));
        assert!(reaches_root(&[(false, true)]));
        // The inner field needs every level above it to pass the copy on.
        assert!(!reaches_root(&[(false, false), (true, false)]));
        assert!(reaches_root(&[(true, false), (true, false)]));
        assert!(reaches_root(&[(false, false), (false, true)]));
        // `include_in_root` of the outer level takes the copies of the inner one along.
        assert!(reaches_root(&[(false, true), (true, false)]));
        assert!(!reaches_root(&[(false, true), (false, false)]));
    }

    #[test]
    fn wrap_in_path_escapes_special_characters() {
        let wrapped = super::wrap_in_path("a\"b\\c.d", br#"{"k":1}"#);
        let parsed: serde_json::Value = serde_json::from_slice(&wrapped).expect("valid json");
        assert_eq!(parsed["a\"b\\c"]["d"]["k"], 1);
    }
}
