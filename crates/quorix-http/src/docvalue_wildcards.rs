//! Expands the wildcard entries of `docvalue_fields` to the fields they match, so that the limit
//! of `index.max_docvalue_fields_search` counts what is fetched and the extraction finds them.

use std::collections::BTreeSet;

use quorix_common::{FieldMapping, FieldType, SecurityContext};
use quorix_query::wildcard_match;
use quorix_search::DocValueFieldSpec;

use crate::engine::SingleNodeEngine;
use crate::field_rules::{FieldRules, VisibleMapping};

/// Metadata fields that a wildcard also matches.
const METADATA_FIELDS: [&str; 12] = [
    "_data_stream_timestamp",
    "_doc_count",
    "_field_names",
    "_id",
    "_ignored",
    "_index",
    "_nested_path",
    "_primary_term",
    "_routing",
    "_seq_no",
    "_source",
    "_version",
];

fn collect(
    fields: &std::collections::BTreeMap<String, FieldMapping>,
    parent: &str,
    out: &mut BTreeSet<String>,
) {
    for (name, field) in fields {
        let path = if parent.is_empty() {
            name.clone()
        } else {
            format!("{parent}.{name}")
        };
        if !matches!(field.field_type, FieldType::Object | FieldType::Nested) {
            out.insert(path.clone());
        }
        collect(&field.sub_fields, &path, out);
    }
}

fn mapped_names(visible: &VisibleMapping<'_>, out: &mut BTreeSet<String>) {
    collect(&visible.as_mapping().fields, "", out);
}

/// The entries of `specs` with every wildcard replaced by the visible fields of `indices` it matches.
pub(crate) fn expand(
    engine: &SingleNodeEngine,
    indices: &[String],
    specs: &[DocValueFieldSpec],
    sec: &SecurityContext,
) -> Vec<DocValueFieldSpec> {
    if !specs.iter().any(|s| s.field.contains('*')) {
        return specs.to_vec();
    }
    let mut names = BTreeSet::new();
    for index in indices {
        if let Ok(meta) = engine.get_index_metadata(index) {
            let visible = FieldRules::for_index(engine, sec, index).visible_mapping(&meta.mapping);
            mapped_names(&visible, &mut names);
        }
    }
    names.extend(METADATA_FIELDS.iter().map(|n| (*n).to_owned()));
    let mut out = Vec::with_capacity(specs.len());
    for spec in specs {
        if spec.field.contains('*') {
            for name in names.iter().filter(|n| wildcard_match(&spec.field, n)) {
                out.push(DocValueFieldSpec {
                    field: name.clone(),
                    format: spec.format.clone(),
                });
            }
        } else {
            out.push(spec.clone());
        }
    }
    out
}
