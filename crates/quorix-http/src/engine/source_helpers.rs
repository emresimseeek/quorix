use super::*;

/// Collects all mapped 1-level `nested` field paths (including nested fields inside objects)
/// for fallback projection on legacy segments without `_quorix_nested_path`.
pub(crate) fn fallback_nested_paths(mapping: &IndexMapping) -> Arc<[Vec<String>]> {
    fn walk(
        prefix: &[String],
        fields: &BTreeMap<String, FieldMapping>,
        out: &mut Vec<Vec<String>>,
    ) {
        for (name, field) in fields {
            let mut path = prefix.to_vec();
            path.push(name.clone());
            match field.field_type {
                FieldType::Nested => out.push(path),
                FieldType::Object => walk(&path, &field.sub_fields, out),
                _ => {}
            }
        }
    }
    let mut out = Vec::new();
    walk(&[], &mapping.fields, &mut out);
    Arc::from(out)
}

/// Applies the source filter of a request to a document of the engine, which holds only what the
/// user may see.
pub(crate) fn project(
    filter: &quorix_search::SourceFilter,
    source: &Bytes,
) -> QuorixResult<Option<Bytes>> {
    match filter {
        quorix_search::SourceFilter::All => Ok(Some(source.clone())),
        quorix_search::SourceFilter::None => Ok(None),
        quorix_search::SourceFilter::Filtered { .. } => {
            quorix_search::SourceProjector::compile(filter, &SecurityContext::unrestricted())?
                .project(source)
        }
    }
}
