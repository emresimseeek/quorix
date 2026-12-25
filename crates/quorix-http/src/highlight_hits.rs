//! The `highlight` of the hits of a search: which fields are highlighted, which texts they hold
//! and with which analyzers they are read.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use quorix_common::{FieldMapping, FieldType, IndexMetadata, QuorixError, QuorixResult};
use quorix_common::{SecurityContext, wildcard_match};
use quorix_index::IndexOptionsLevel;
use serde_json::{Map, Value};

use crate::engine::SingleNodeEngine;

/// A field of the mapping as the highlighter sees it.
struct Located<'a> {
    mapping: &'a FieldMapping,
    /// Where the values stand in `_source`: multi-fields read the value of their parent.
    source_path: String,
    /// The `n` of a `_<n>gram` sub-field of a `search_as_you_type` field.
    shingle: Option<usize>,
}

fn locate<'a>(meta: &'a IndexMetadata, field: &str) -> Option<Located<'a>> {
    let segments: Vec<&str> = field.split('.').collect();
    let (first, rest) = segments.split_first()?;
    let mut current = meta.mapping.fields.get(*first)?;
    let mut path: Vec<&str> = vec![first];
    for (i, segment) in rest.iter().enumerate() {
        match current.sub_fields.get(*segment) {
            Some(next) => {
                if matches!(current.field_type, FieldType::Object | FieldType::Nested) {
                    path.push(segment);
                }
                current = next;
            }
            None => {
                let size = (current.field_type == FieldType::SearchAsYouType
                    && i + 1 == rest.len())
                .then(|| {
                    segment
                        .strip_prefix('_')?
                        .strip_suffix("gram")?
                        .parse::<usize>()
                        .ok()
                })
                .flatten()
                .filter(|n| (2..=quorix_index::field_max_shingle_size(current)).contains(n))?;
                return Some(Located {
                    mapping: current,
                    source_path: path.join("."),
                    shingle: Some(size),
                });
            }
        }
    }
    Some(Located {
        mapping: current,
        source_path: path.join("."),
        shingle: None,
    })
}

/// Names of the fields of the mapping a wildcard in `highlight.fields` may take: text and
/// keyword fields, multi-fields included.
fn highlightable_fields(meta: &IndexMetadata) -> Vec<String> {
    fn walk(prefix: &str, fields: &BTreeMap<String, FieldMapping>, out: &mut Vec<String>) {
        for (name, field) in fields {
            let path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            if matches!(
                field.field_type,
                FieldType::Text | FieldType::Keyword | FieldType::MatchOnlyText
            ) {
                out.push(path.clone());
            }
            walk(&path, &field.sub_fields, out);
        }
    }
    let mut out = Vec::new();
    walk("", &meta.mapping.fields, &mut out);
    out
}

fn collect_strings(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(text) => out.push(text.clone()),
        Value::Number(n) => out.push(n.to_string()),
        Value::Bool(b) => out.push(b.to_string()),
        Value::Array(items) => items.iter().for_each(|item| collect_strings(item, out)),
        _ => {}
    }
}

/// For each `copy_to` target, the set of source paths OpenSearch reads (target plus every source
/// field copying into it), mirroring `FieldTypeLookup.sourcePaths`.
fn copy_to_sources(meta: &IndexMetadata) -> HashMap<String, BTreeSet<String>> {
    fn walk(
        prefix: &str,
        fields: &BTreeMap<String, FieldMapping>,
        out: &mut HashMap<String, BTreeSet<String>>,
    ) {
        for (name, field) in fields {
            let path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            for target in &field.copy_to {
                out.entry(target.clone())
                    .or_insert_with(|| BTreeSet::from([target.clone()]))
                    .insert(path.clone());
            }
            walk(&path, &field.sub_fields, out);
        }
    }
    let mut out = HashMap::new();
    walk("", &meta.mapping.fields, &mut out);
    out
}

/// The values at `path` of a document, looking through arrays of objects.
fn values_at(value: &Value, path: &[&str], out: &mut Vec<String>) {
    let Some((first, rest)) = path.split_first() else {
        collect_strings(value, out);
        return;
    };
    match value {
        Value::Object(map) => {
            if let Some(next) = map.get(*first) {
                values_at(next, rest, out);
            }
        }
        Value::Array(items) => items.iter().for_each(|item| values_at(item, path, out)),
        _ => {}
    }
}

fn expand_fields(
    request: &quorix_query::HighlightRequest,
    mapped: &[String],
    derived: &BTreeSet<&str>,
) -> quorix_query::HighlightRequest {
    let mut expanded = request.clone();
    for (key, cfg) in &request.fields {
        if !key.contains(['*', '?']) {
            continue;
        }
        expanded.fields.remove(key);
        let names = mapped
            .iter()
            .map(String::as_str)
            .chain(derived.iter().copied())
            .filter(|name| wildcard_match(key, name));
        for name in names {
            expanded
                .fields
                .entry(name.to_owned())
                .or_insert_with(|| cfg.clone());
        }
    }
    expanded
}

/// Whether cutting `text` after `max` UTF-16 units falls between the halves of a pair.
fn splits_surrogate_pair(text: &str, max: usize) -> bool {
    let mut units = 0usize;
    for c in text.chars() {
        let next = units + c.len_utf16();
        if next > max {
            return units < max;
        }
        units = next;
    }
    false
}

pub(crate) fn compute_highlights(
    engine: &SingleNodeEngine,
    request: &quorix_query::HighlightRequest,
    query: &quorix_query::Query,
    hits: &[quorix_search::SearchHitDocument],
    extra_sources: &[Map<String, Value>],
    sec: &SecurityContext,
) -> QuorixResult<Vec<Option<Map<String, Value>>>> {
    let mut out = Vec::with_capacity(hits.len());
    let mut field_lists: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (hit_pos, hit) in hits.iter().enumerate() {
        let analyzers = engine.analyzers_for_index(&hit.index);
        let meta = engine.get_index_metadata(&hit.index).ok();
        let derived: BTreeSet<&str> = extra_sources
            .get(hit_pos)
            .map(|extra| extra.keys().map(String::as_str).collect())
            .unwrap_or_default();
        let is_derived = |field: &str| {
            derived.iter().any(|name| {
                field == *name
                    || field
                        .strip_prefix(name)
                        .is_some_and(|rest| rest.starts_with('.'))
            })
        };
        let mapped = |field: &str| meta.as_ref().and_then(|m| locate(m, field));
        let term_vector_offsets = |field: &str| {
            mapped(field)
                .and_then(|l| quorix_index::field_term_vector(l.mapping).map(str::to_owned))
                .is_some_and(|tv| tv.contains("offsets"))
        };
        let postings_offsets = |field: &str| {
            mapped(field).is_some_and(|l| {
                quorix_index::field_params(l.mapping).index_options_level(l.mapping.field_type)
                    == IndexOptionsLevel::Offsets
            })
        };
        let stored_offsets = |field: &str| term_vector_offsets(field) || postings_offsets(field);
        let analyzers_of = |field: &str| {
            let located = mapped(field)?;
            let mapping = located.mapping;
            let search = quorix_index::field_search_analyzer(mapping).map(str::to_owned);
            let index = mapping.analyzer.clone();
            if let Some(size) = located.shingle {
                let base = index.unwrap_or_else(|| "standard".to_owned());
                let search = search.unwrap_or_else(|| base.clone());
                return Some((
                    quorix_query::shingle_analyzer(size, &base),
                    Some(quorix_query::shingle_analyzer(size, &search)),
                ));
            }
            if mapping.field_type == FieldType::SearchAsYouType {
                let base = index.unwrap_or_else(|| "standard".to_owned());
                let search = search.unwrap_or_else(|| base.clone());
                return Some((
                    quorix_query::sayt_root_analyzer(&base),
                    Some(quorix_query::sayt_root_analyzer(&search)),
                ));
            }
            Some((index?, search))
        };
        let mut ctx = quorix_query::HighlightContext::without_segment(&analyzers, sec);
        ctx.offset_term_vectors = Some(&term_vector_offsets);
        ctx.stored_offsets = Some(&stored_offsets);
        ctx.field_analyzer = Some(&analyzers_of);
        ctx.phrases_as_terms = Some(&is_derived);
        let Some(source_bytes) = hit.full_source.as_ref().or(hit.source.as_ref()) else {
            out.push(None);
            continue;
        };
        let Ok(mut source) = serde_json::from_slice::<Value>(source_bytes) else {
            out.push(None);
            continue;
        };
        // Values of derived fields are read like stored fields.
        if let (Some(extra), Some(object)) = (extra_sources.get(hit_pos), source.as_object_mut()) {
            for (name, value) in extra {
                object.entry(name.clone()).or_insert_with(|| value.clone());
            }
        }
        let mapped_names = match (&meta, field_lists.get(&hit.index)) {
            (_, Some(names)) => names.as_slice(),
            (Some(meta), None) => field_lists
                .entry(hit.index.clone())
                .or_insert_with(|| highlightable_fields(meta))
                .as_slice(),
            (None, None) => &[],
        };
        let expanded = expand_fields(request, mapped_names, &derived);
        if expanded.fields.is_empty() {
            out.push(None);
            continue;
        }
        let limit = engine.index_limit(
            std::slice::from_ref(&hit.index),
            "highlight.max_analyzed_offset",
            crate::index_settings::DEFAULT_MAX_ANALYZED_OFFSET,
        );
        let source_enabled = meta.as_ref().is_none_or(|m| m.mapping.source_enabled);
        let copied = meta.as_deref().map(copy_to_sources).unwrap_or_default();
        let mut loaded: BTreeMap<&str, Vec<String>> = BTreeMap::new();
        for field in expanded.fields.keys() {
            if expanded.resolve_for_field(field).highlight_type
                == quorix_query::HighlightType::Semantic
            {
                continue;
            }
            let located = mapped(field);
            let in_source = is_derived(field);
            if !source_enabled && !in_source && !located.as_ref().is_some_and(|l| l.mapping.stored)
            {
                continue;
            }
            let path = match &located {
                Some(l) if !in_source => l.source_path.as_str(),
                _ => field.as_str(),
            };
            let mut values = Vec::new();
            if !in_source && let Some(sources) = copied.get(path) {
                // OpenSearch `SourceValueFetcher` returns empty if any copy_to path is absent.
                let mut complete = true;
                for src_path in sources {
                    let segments: Vec<&str> = src_path.split('.').collect();
                    let before = values.len();
                    values_at(&source, &segments, &mut values);
                    if values.len() == before {
                        complete = false;
                        break;
                    }
                }
                if !complete {
                    values.clear();
                }
            } else {
                let segments: Vec<&str> = path.split('.').collect();
                values_at(&source, &segments, &mut values);
            }
            // A keyword value beyond `ignore_above` was never indexed, so it is not shown.
            if let Some(l) = &located
                && l.mapping.field_type == FieldType::Keyword
                && let Some(max) = l.mapping.ignore_above
            {
                values.retain(|v| v.encode_utf16().count() <= max as usize);
            }
            if !values.is_empty() {
                loaded.insert(field.as_str(), values);
            }
        }
        let setting_hint = "This maximum can be set by changing the \
             [index.highlight.max_analyzed_offset] index level setting.";
        let mut cut: BTreeMap<String, Vec<&str>> = BTreeMap::new();
        for (field, values) in &loaded {
            let cfg = expanded.resolve_for_field(field);
            let kind = cfg.highlight_type;
            if kind == quorix_query::HighlightType::Semantic {
                continue;
            }
            let analyzes = matches!(
                kind,
                quorix_query::HighlightType::Plain | quorix_query::HighlightType::Unified
            );
            let mut texts = Vec::with_capacity(values.len());
            for text in values {
                // UTF-16 units never outnumber bytes, so short texts skip the count.
                let length = if text.len() > limit {
                    text.encode_utf16().count()
                } else {
                    0
                };
                if let Some(max) = cfg.max_analyzer_offset.filter(|_| analyzes) {
                    if max > limit {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "max_analyzer_offset has exceeded [{limit}] - maximum allowed to be \
                             analyzed for highlighting. {setting_hint} For large texts, indexing \
                             with offsets or term vectors is recommended!"
                            ),
                        });
                    }
                    // The plain highlighter reads the cut text; the unified one only stops
                    // analyzing at the limit.
                    if kind == quorix_query::HighlightType::Plain {
                        // A cut inside a surrogate pair leaves a broken text: nothing of
                        // that value is highlighted.
                        if splits_surrogate_pair(text, max) {
                            continue;
                        }
                        texts.push(quorix_query::truncate_utf16_safe(text, max));
                    } else {
                        texts.push(text.as_str());
                    }
                    continue;
                }
                let advice = match kind {
                    quorix_query::HighlightType::Plain => Some(
                        "For large texts, indexing with offsets or term vectors, and highlighting \
                     with unified or fvh highlighter is recommended!",
                    ),
                    quorix_query::HighlightType::Unified if !stored_offsets(field) => Some(
                        "For large texts, indexing with offsets or term vectors is recommended!",
                    ),
                    _ => None,
                };
                if let Some(advice) = advice
                    && length > limit
                {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "The length of [{field}] field of [{}] doc of [{}] index has exceeded \
                         [{limit}] - maximum allowed to be analyzed for highlighting. \
                         {setting_hint} {advice}",
                            hit.id, hit.index
                        ),
                    });
                }
                texts.push(text.as_str());
            }
            cut.insert((*field).to_owned(), texts);
        }
        let field_values = |field: &str| -> Option<Vec<&str>> { cut.get(field).cloned() };
        let result = quorix_query::highlight_document_values(field_values, query, &expanded, &ctx)?;
        if result.is_empty() {
            out.push(None);
        } else {
            let mut extra = Map::new();
            extra.insert(
                "highlight".to_owned(),
                serde_json::to_value(&result.fields).unwrap_or_else(|_| serde_json::json!({})),
            );
            out.push(Some(extra));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::splits_surrogate_pair;

    #[test]
    fn a_cut_inside_a_pair_is_detected() {
        assert!(splits_surrogate_pair("a😀b", 2));
        assert!(!splits_surrogate_pair("a😀b", 3));
        assert!(!splits_surrogate_pair("a😀b", 1));
        assert!(!splits_surrogate_pair("ab", 5));
    }
}
