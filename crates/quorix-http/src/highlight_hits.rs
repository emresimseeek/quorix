//! The `highlight` of the hits of a search: which fields are highlighted, which texts they hold
//! and with which analyzers they are read.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{
    FieldMapping, FieldType, IndexMetadata, QuorixError, QuorixResult, SecurityContext,
    wildcard_match,
};
use quorix_index::{IndexOptionsLevel, SegmentReader};
use quorix_query::{
    BoundaryScanner, HighlightType, PreparedHighlightField, highlight_field_prepared,
    highlight_field_prepared_joined, prepare_highlight_field,
};
use serde_json::{Map, Value};
use sonic_rs::{
    Read,
    parser::{Parser, Reference},
    reader::Reader as _,
};

use crate::engine::{SearchScope, SingleNodeEngine};
use crate::sax::MAX_JSON_DEPTH;
use crate::sax::parser::{consume_colon, next_ws, validate_whole_buffer_utf8};

const SETTING_HINT: &str = "This maximum can be set by changing the \
    [index.highlight.max_analyzed_offset] index level setting.";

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

fn collect_strings<'a>(value: &'a Value, out: &mut Vec<Cow<'a, str>>) {
    match value {
        Value::String(text) => out.push(Cow::Borrowed(text.as_str())),
        Value::Number(n) => out.push(Cow::Owned(n.to_string())),
        Value::Bool(b) => out.push(Cow::Borrowed(if *b { "true" } else { "false" })),
        Value::Array(items) => items.iter().for_each(|item| collect_strings(item, out)),
        _ => {}
    }
}

fn collect_strings_owned(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(text) => out.push(text.clone()),
        Value::Number(n) => out.push(n.to_string()),
        Value::Bool(b) => out.push(b.to_string()),
        Value::Array(items) => items
            .iter()
            .for_each(|item| collect_strings_owned(item, out)),
        _ => {}
    }
}

/// For each `copy_to` target, the set of source paths to read (target plus every source field
/// copying into it).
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
        collect_strings_owned(value, out);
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

/// Returns `None` on invalid JSON; otherwise extracts stringified values for each requested path
/// in `paths` without building a JSON DOM for unrequested fields. Unescaped strings are borrowed
/// directly from `input`.
fn extract_source_paths<'a>(
    input: &'a [u8],
    paths: &[Vec<String>],
) -> Option<Vec<Vec<Cow<'a, str>>>> {
    let mut out = vec![Vec::new(); paths.len()];
    if paths.is_empty() {
        return Some(out);
    }

    let mut parser = Parser::new(Read::from(input));
    validate_whole_buffer_utf8(&parser, input).ok()?;
    let first = next_ws::<true>(&mut parser)?;
    if first != b'{' {
        return extract_source_paths_dom(input, paths);
    }

    let mut key_buf = Vec::new();
    let mut val_buf = Vec::new();
    let root_targets: Vec<(usize, &[String])> = paths
        .iter()
        .enumerate()
        .map(|(i, p)| (i, p.as_slice()))
        .collect();
    let ok = scan_object(
        &mut parser,
        input,
        &mut key_buf,
        &mut val_buf,
        &root_targets,
        &mut out,
        1,
    );
    match ok {
        ScanOutcome::Ok => {
            if next_ws::<true>(&mut parser).is_some() {
                return None;
            }
            Some(out)
        }
        ScanOutcome::FallbackDom => extract_source_paths_dom(input, paths),
        ScanOutcome::Invalid => None,
    }
}

enum ScanOutcome {
    Ok,
    FallbackDom,
    Invalid,
}

fn extract_source_paths_dom<'a>(
    input: &'a [u8],
    paths: &[Vec<String>],
) -> Option<Vec<Vec<Cow<'a, str>>>> {
    let value: Value = serde_json::from_slice(input).ok()?;
    let mut out = Vec::with_capacity(paths.len());
    for path in paths {
        let segs: Vec<&str> = path.iter().map(String::as_str).collect();
        let mut vals = Vec::new();
        values_at(&value, &segs, &mut vals);
        out.push(vals.into_iter().map(Cow::Owned).collect());
    }
    Some(out)
}

fn scan_object<'a>(
    parser: &mut Parser<Read<'a>>,
    input: &'a [u8],
    key_buf: &mut Vec<u8>,
    val_buf: &mut Vec<u8>,
    targets: &[(usize, &[String])],
    out: &mut [Vec<Cow<'a, str>>],
    depth: usize,
) -> ScanOutcome {
    if depth > MAX_JSON_DEPTH {
        return ScanOutcome::Invalid;
    }
    let mut first = true;
    let mut leaf_slots: Vec<usize> = Vec::new();
    let mut child_targets: Vec<(usize, &[String])> = Vec::new();
    loop {
        let Some(ch) = next_ws::<true>(parser) else {
            return ScanOutcome::Invalid;
        };
        match ch {
            b'}' if first => return ScanOutcome::Ok,
            b'"' => {
                first = false;
                let parsed = match parser.parse_str(key_buf) {
                    Ok(Reference::Borrowed(s)) => s,
                    Ok(Reference::Copied(s)) => s,
                    Err(_) => return ScanOutcome::Invalid,
                };
                leaf_slots.clear();
                child_targets.clear();
                for &(slot, rest) in targets {
                    if let Some((head, tail)) = rest.split_first()
                        && head.as_str() == parsed
                    {
                        if tail.is_empty() {
                            leaf_slots.push(slot);
                        } else {
                            child_targets.push((slot, tail));
                        }
                    }
                }
                if consume_colon::<true>(parser, input).is_err() {
                    return ScanOutcome::Invalid;
                }
                if leaf_slots.is_empty() && child_targets.is_empty() {
                    if parser.skip_one(true).is_err() {
                        return ScanOutcome::Invalid;
                    }
                } else if !leaf_slots.is_empty() && child_targets.is_empty() {
                    let first_slot = leaf_slots[0];
                    out[first_slot].clear();
                    if !collect_value_strings(
                        parser,
                        input,
                        val_buf,
                        &mut out[first_slot],
                        depth + 1,
                    ) {
                        return ScanOutcome::Invalid;
                    }
                    for &slot in &leaf_slots[1..] {
                        out[slot].clear();
                        let cloned = out[first_slot].clone();
                        out[slot] = cloned;
                    }
                } else if leaf_slots.is_empty() {
                    let mut sub_out = vec![Vec::new(); out.len()];
                    match scan_nested_value(
                        parser,
                        input,
                        key_buf,
                        val_buf,
                        &child_targets,
                        &mut sub_out,
                        depth + 1,
                    ) {
                        ScanOutcome::Ok => {
                            for &(slot, _) in &child_targets {
                                out[slot] = std::mem::take(&mut sub_out[slot]);
                            }
                        }
                        other => return other,
                    }
                } else {
                    // Same key requested as both a leaf and a parent prefix; use DOM fallback.
                    return ScanOutcome::FallbackDom;
                }
            }
            _ => return ScanOutcome::Invalid,
        }
        match next_ws::<true>(parser) {
            Some(b',') => {}
            Some(b'}') => return ScanOutcome::Ok,
            _ => return ScanOutcome::Invalid,
        }
    }
}

fn scan_nested_value<'a>(
    parser: &mut Parser<Read<'a>>,
    input: &'a [u8],
    key_buf: &mut Vec<u8>,
    val_buf: &mut Vec<u8>,
    targets: &[(usize, &[String])],
    out: &mut [Vec<Cow<'a, str>>],
    depth: usize,
) -> ScanOutcome {
    if depth > MAX_JSON_DEPTH {
        return ScanOutcome::Invalid;
    }
    let Some(ch) = parser.skip_space_peek() else {
        return ScanOutcome::Invalid;
    };
    match ch {
        b'{' => {
            parser.read.eat(1);
            scan_object(parser, input, key_buf, val_buf, targets, out, depth)
        }
        b'[' => {
            parser.read.eat(1);
            if parser.skip_space_peek() == Some(b']') {
                parser.read.eat(1);
                return ScanOutcome::Ok;
            }
            loop {
                let mut elem_out = vec![Vec::new(); out.len()];
                match scan_nested_value(
                    parser,
                    input,
                    key_buf,
                    val_buf,
                    targets,
                    &mut elem_out,
                    depth + 1,
                ) {
                    ScanOutcome::Ok => {
                        for &(slot, _) in targets {
                            if !elem_out[slot].is_empty() {
                                out[slot].append(&mut elem_out[slot]);
                            }
                        }
                    }
                    other => return other,
                }
                match next_ws::<true>(parser) {
                    Some(b',') => {}
                    Some(b']') => return ScanOutcome::Ok,
                    _ => return ScanOutcome::Invalid,
                }
            }
        }
        _ => {
            if parser.skip_one(true).is_err() {
                ScanOutcome::Invalid
            } else {
                ScanOutcome::Ok
            }
        }
    }
}

fn collect_value_strings<'a>(
    parser: &mut Parser<Read<'a>>,
    input: &'a [u8],
    val_buf: &mut Vec<u8>,
    out: &mut Vec<Cow<'a, str>>,
    depth: usize,
) -> bool {
    if depth > MAX_JSON_DEPTH {
        return false;
    }
    let Some(ch) = parser.skip_space_peek() else {
        return false;
    };
    match ch {
        b'"' => {
            parser.read.eat(1);
            match parser.parse_str(val_buf) {
                Ok(Reference::Borrowed(s)) => out.push(Cow::Borrowed(s)),
                Ok(Reference::Copied(s)) => out.push(Cow::Owned(s.to_owned())),
                Err(_) => return false,
            }
            true
        }
        b'[' => {
            parser.read.eat(1);
            if parser.skip_space_peek() == Some(b']') {
                parser.read.eat(1);
                return true;
            }
            loop {
                if !collect_value_strings(parser, input, val_buf, out, depth + 1) {
                    return false;
                }
                match next_ws::<true>(parser) {
                    Some(b',') => {}
                    Some(b']') => return true,
                    _ => return false,
                }
            }
        }
        b't' => {
            if parser.skip_one(true).is_err() {
                return false;
            }
            out.push(Cow::Borrowed("true"));
            true
        }
        b'f' => {
            if parser.skip_one(true).is_err() {
                return false;
            }
            out.push(Cow::Borrowed("false"));
            true
        }
        b'n' | b'{' => parser.skip_one(true).is_ok(),
        b'-' | b'0'..=b'9' => {
            let Ok((slice, _)) = parser.skip_one(true) else {
                return false;
            };
            let Ok(num) = serde_json::from_slice::<serde_json::Number>(slice) else {
                return false;
            };
            out.push(Cow::Owned(num.to_string()));
            true
        }
        _ => {
            let _ = input;
            false
        }
    }
}

struct CachedField {
    name: String,
    accessible: bool,
    highlight_type: HighlightType,
    number_of_fragments: usize,
    max_analyzer_offset: Option<usize>,
    stored: bool,
    stored_offsets: bool,
    can_use_segment_offsets: bool,
    is_copy_to: bool,
    path_indices: Vec<usize>,
    keyword_ignore_above: Option<usize>,
    prepared: Option<PreparedHighlightField>,
}

struct IndexCache {
    index: String,
    analyzers: Arc<AnalyzerRegistry>,
    meta: Option<Arc<IndexMetadata>>,
    limit: usize,
    source_enabled: bool,
    mapped_names: Option<Vec<String>>,
    copied: HashMap<String, BTreeSet<String>>,
    expanded_override: Option<quorix_query::HighlightRequest>,
    has_fvh: bool,
    has_accessible_non_semantic: bool,
    source_paths: Vec<Vec<String>>,
    fields: Vec<CachedField>,
}

fn mapping_term_vector_offsets(meta: Option<&IndexMetadata>, field: &str) -> bool {
    meta.and_then(|m| locate(m, field))
        .and_then(|l| quorix_index::field_term_vector(l.mapping).map(str::to_owned))
        .is_some_and(|tv| tv.contains("offsets"))
}

fn mapping_stored_offsets(meta: Option<&IndexMetadata>, field: &str) -> bool {
    mapping_term_vector_offsets(meta, field)
        || meta.and_then(|m| locate(m, field)).is_some_and(|l| {
            quorix_index::field_params(l.mapping).index_options_level(l.mapping.field_type)
                == IndexOptionsLevel::Offsets
        })
}

fn mapping_field_analyzer(
    meta: Option<&IndexMetadata>,
    field: &str,
) -> Option<(String, Option<String>)> {
    let located = locate(meta?, field)?;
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
}

fn intern_source_path(
    source_paths: &mut Vec<Vec<String>>,
    path_index_map: &mut HashMap<String, usize>,
    path: &str,
) -> usize {
    if let Some(&idx) = path_index_map.get(path) {
        return idx;
    }
    let idx = source_paths.len();
    source_paths.push(path.split('.').map(str::to_owned).collect());
    path_index_map.insert(path.to_owned(), idx);
    idx
}

fn build_index_cache(
    engine: &SingleNodeEngine,
    request: &quorix_query::HighlightRequest,
    query: &quorix_query::Query,
    index: &str,
    has_wildcards: bool,
    scope: Option<&SearchScope>,
    sec: &SecurityContext,
) -> IndexCache {
    let rules =
        crate::field_rules::FieldRules::for_scope_index_or_engine(scope, engine, sec, index);
    let analyzers = engine.analyzers_for_index(index);
    let meta = engine.get_index_metadata(index).ok();
    let limit = engine.index_limit(
        std::slice::from_ref(&index.to_owned()),
        "highlight.max_analyzed_offset",
        crate::index_settings::DEFAULT_MAX_ANALYZED_OFFSET,
    );
    let source_enabled = meta.as_ref().is_none_or(|m| m.mapping.source_enabled);
    let copied = meta.as_deref().map(copy_to_sources).unwrap_or_default();
    let mapped_names = has_wildcards.then(|| {
        meta.as_deref()
            .map(highlightable_fields)
            .unwrap_or_default()
    });
    let empty_derived: BTreeSet<&str> = BTreeSet::new();
    let expanded_override = mapped_names
        .as_deref()
        .map(|names| expand_fields(request, names, &empty_derived));
    let expanded = expanded_override.as_ref().unwrap_or(request);

    let meta_ref = meta.as_deref();
    let analyzers_of = |field: &str| mapping_field_analyzer(meta_ref, field);

    let mut source_paths: Vec<Vec<String>> = Vec::new();
    let mut path_index_map: HashMap<String, usize> = HashMap::new();
    let mut fields: Vec<CachedField> = Vec::with_capacity(expanded.fields.len());
    let mut has_fvh = false;
    let mut has_accessible_non_semantic = false;

    for field in expanded.fields.keys() {
        let cfg = expanded.resolve_for_field(field);
        let located = meta_ref.and_then(|m| locate(m, field));
        let path = located
            .as_ref()
            .map_or(field.as_str(), |l| l.source_path.as_str());
        let accessible = rules.is_field_and_target_unmasked(field, path);
        let is_semantic = cfg.highlight_type == HighlightType::Semantic;
        if accessible && !is_semantic {
            has_accessible_non_semantic = true;
            if cfg.highlight_type == HighlightType::Fvh {
                has_fvh = true;
            }
        }
        let (is_copy_to, path_indices) = if accessible && !is_semantic {
            if let Some(sources) = copied.get(path) {
                let idxs = sources
                    .iter()
                    .map(|src| intern_source_path(&mut source_paths, &mut path_index_map, src))
                    .collect();
                (true, idxs)
            } else {
                (
                    false,
                    vec![intern_source_path(
                        &mut source_paths,
                        &mut path_index_map,
                        path,
                    )],
                )
            }
        } else {
            (false, Vec::new())
        };
        let is_text_no_shingle = located
            .as_ref()
            .is_some_and(|l| l.mapping.field_type == FieldType::Text && l.shingle.is_none());
        let stored_offsets = mapping_stored_offsets(meta_ref, field);
        let can_use_segment_offsets = cfg.highlight_type == HighlightType::Unified
            && cfg.analyzer.is_none()
            && is_text_no_shingle
            && !is_copy_to
            && matches!(
                cfg.boundary_scanner,
                BoundaryScanner::Sentence | BoundaryScanner::Word
            );
        let keyword_ignore_above = located.as_ref().and_then(|l| {
            (l.mapping.field_type == FieldType::Keyword)
                .then_some(l.mapping.ignore_above)
                .flatten()
                .map(|max| max as usize)
        });
        let prepared = (accessible
            && matches!(
                cfg.highlight_type,
                HighlightType::Unified | HighlightType::Plain
            ))
        .then(|| {
            prepare_highlight_field(
                field,
                query,
                &cfg,
                &analyzers,
                "standard",
                Some(&analyzers_of),
                None,
            )
        });

        fields.push(CachedField {
            name: field.clone(),
            accessible,
            highlight_type: cfg.highlight_type,
            number_of_fragments: cfg.number_of_fragments,
            max_analyzer_offset: cfg.max_analyzer_offset,
            stored: located.as_ref().is_some_and(|l| l.mapping.stored),
            stored_offsets,
            can_use_segment_offsets,
            is_copy_to,
            path_indices,
            keyword_ignore_above,
            prepared,
        });
    }

    IndexCache {
        index: index.to_owned(),
        analyzers,
        meta,
        limit,
        source_enabled,
        mapped_names,
        copied,
        expanded_override,
        has_fvh,
        has_accessible_non_semantic,
        source_paths,
        fields,
    }
}

fn check_and_cut_values<'a>(
    field: &str,
    values: &[&'a str],
    highlight_type: HighlightType,
    max_analyzer_offset: Option<usize>,
    stored_offsets: bool,
    limit: usize,
    hit: &quorix_search::SearchHitDocument,
) -> QuorixResult<Vec<&'a str>> {
    let analyzes = matches!(
        highlight_type,
        HighlightType::Plain | HighlightType::Unified
    );
    let mut texts = Vec::with_capacity(values.len());
    for &text in values {
        // UTF-16 units never outnumber bytes, so short texts skip the count.
        let length = if text.len() > limit {
            text.encode_utf16().count()
        } else {
            0
        };
        if let Some(max) = max_analyzer_offset.filter(|_| analyzes) {
            if max > limit {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "max_analyzer_offset has exceeded [{limit}] - maximum allowed to be \
                     analyzed for highlighting. {SETTING_HINT} For large texts, indexing \
                     with offsets or term vectors is recommended!"
                    ),
                });
            }
            // The plain highlighter reads the cut text; the unified one only stops
            // analyzing at the limit.
            if highlight_type == HighlightType::Plain {
                if splits_surrogate_pair(text, max) {
                    continue;
                }
                texts.push(quorix_query::truncate_utf16_safe(text, max));
            } else {
                texts.push(text);
            }
            continue;
        }
        let advice = match highlight_type {
            HighlightType::Plain => Some(
                "For large texts, indexing with offsets or term vectors, and highlighting \
             with unified or fvh highlighter is recommended!",
            ),
            HighlightType::Unified if !stored_offsets => {
                Some("For large texts, indexing with offsets or term vectors is recommended!")
            }
            _ => None,
        };
        if let Some(advice) = advice
            && length > limit
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "The length of [{field}] field of [{}] doc of [{}] index has exceeded \
                 [{limit}] - maximum allowed to be analyzed for highlighting. \
                 {SETTING_HINT} {advice}",
                    hit.id, hit.index
                ),
            });
        }
        texts.push(text);
    }
    Ok(texts)
}

pub(crate) fn compute_highlights_in_scope(
    engine: &SingleNodeEngine,
    request: &quorix_query::HighlightRequest,
    query: &quorix_query::Query,
    hits: &[quorix_search::SearchHitDocument],
    extra_sources: &[Map<String, Value>],
    scope: Option<&SearchScope>,
    sec: &SecurityContext,
) -> QuorixResult<Vec<Option<Map<String, Value>>>> {
    let mut out = Vec::with_capacity(hits.len());
    let has_wildcards = request.fields.keys().any(|k| k.contains(['*', '?']));
    let mut caches: Vec<IndexCache> = Vec::with_capacity(1);

    for (hit_pos, hit) in hits.iter().enumerate() {
        let cache_idx = match caches.iter().position(|c| c.index == hit.index) {
            Some(i) => i,
            None => {
                let c = build_index_cache(
                    engine,
                    request,
                    query,
                    &hit.index,
                    has_wildcards,
                    scope,
                    sec,
                );
                caches.push(c);
                caches.len() - 1
            }
        };
        let cache = &caches[cache_idx];
        let extra = extra_sources.get(hit_pos).filter(|m| !m.is_empty());

        if extra.is_none() && !cache.has_fvh {
            if !cache.has_accessible_non_semantic || cache.fields.is_empty() {
                out.push(None);
                continue;
            }
            let Some(source_bytes) = hit.full_source.as_ref().or(hit.source.as_ref()) else {
                out.push(None);
                continue;
            };
            let Some(extracted_paths) = extract_source_paths(source_bytes, &cache.source_paths)
            else {
                out.push(None);
                continue;
            };
            let expanded = cache.expanded_override.as_ref().unwrap_or(request);
            let meta_ref = cache.meta.as_deref();
            let term_vector_offsets = |f: &str| mapping_term_vector_offsets(meta_ref, f);
            let stored_offsets = |f: &str| mapping_stored_offsets(meta_ref, f);
            let analyzers_of = |f: &str| mapping_field_analyzer(meta_ref, f);
            let seg_for_hit: Option<&dyn SegmentReader> = scope.and_then(|sc| {
                let &owner = sc.snapshot.owners.get(hit.segment_index)?;
                if sc.resolved.indices.get(owner).map(String::as_str) != Some(hit.index.as_str()) {
                    return None;
                }
                sc.snapshot.segments.get(hit.segment_index).map(Arc::as_ref)
            });

            let mut result_fields: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for cf in &cache.fields {
                if !cf.accessible || cf.highlight_type == HighlightType::Semantic {
                    continue;
                }
                if !cache.source_enabled && !cf.stored {
                    continue;
                }
                let mut raw_values: Vec<&str> = Vec::new();
                if cf.is_copy_to {
                    let mut complete = true;
                    for &pi in &cf.path_indices {
                        let vals = &extracted_paths[pi];
                        if vals.is_empty() {
                            complete = false;
                            break;
                        }
                        raw_values.extend(vals.iter().map(Cow::as_ref));
                    }
                    if !complete {
                        raw_values.clear();
                    }
                } else {
                    let vals = &extracted_paths[cf.path_indices[0]];
                    raw_values.extend(vals.iter().map(Cow::as_ref));
                }
                if let Some(max) = cf.keyword_ignore_above {
                    raw_values.retain(|v| v.len() <= max || v.encode_utf16().count() <= max);
                }
                if raw_values.is_empty() {
                    continue;
                }
                let cut_texts = check_and_cut_values(
                    &cf.name,
                    &raw_values,
                    cf.highlight_type,
                    cf.max_analyzer_offset,
                    cf.stored_offsets,
                    cache.limit,
                    hit,
                )?;
                let Some(prepared) = cf.prepared.as_ref() else {
                    continue;
                };
                let cfg = expanded.resolve_for_field(&cf.name);
                let mut single_ctx =
                    quorix_query::HighlightContext::without_segment(&cache.analyzers, sec);
                single_ctx.offset_term_vectors = Some(&term_vector_offsets);
                single_ctx.stored_offsets = Some(&stored_offsets);
                single_ctx.field_analyzer = Some(&analyzers_of);

                let frags = if let [only] = cut_texts.as_slice() {
                    let mut hit_ctx =
                        quorix_query::HighlightContext::without_segment(&cache.analyzers, sec);
                    hit_ctx.offset_term_vectors = Some(&term_vector_offsets);
                    hit_ctx.stored_offsets = Some(&stored_offsets);
                    hit_ctx.field_analyzer = Some(&analyzers_of);
                    if cf.can_use_segment_offsets
                        && let Some(seg) = seg_for_hit
                    {
                        hit_ctx.segment = Some(seg);
                        hit_ctx.doc_id = Some(hit.doc_id);
                    }
                    highlight_field_prepared(&cf.name, only, &cfg, prepared, &hit_ctx)?
                } else if cf.highlight_type == HighlightType::Unified && cf.number_of_fragments > 0
                {
                    let joined = cut_texts.join("\u{2029}");
                    highlight_field_prepared_joined(&cf.name, &joined, &cfg, prepared, &single_ctx)?
                        .into_iter()
                        .map(|f| f.trim_matches('\u{2029}').to_owned())
                        .filter(|f| !f.is_empty())
                        .collect()
                } else {
                    let limit = cf.number_of_fragments;
                    let defer_no_match = matches!(
                        cf.highlight_type,
                        HighlightType::Plain | HighlightType::Unified
                    ) && cut_texts.len() > 1
                        && cfg.no_match_size > 0;
                    let mut all = Vec::new();
                    let mut value_cfg = cfg.clone();
                    if defer_no_match {
                        value_cfg.no_match_size = 0;
                    }
                    for text in &cut_texts {
                        all.extend(highlight_field_prepared(
                            &cf.name,
                            text,
                            &value_cfg,
                            prepared,
                            &single_ctx,
                        )?);
                        if limit > 0 && all.len() >= limit {
                            all.truncate(limit);
                            break;
                        }
                    }
                    if defer_no_match
                        && all.is_empty()
                        && let Some(first) = cut_texts.first()
                    {
                        all.extend(highlight_field_prepared(
                            &cf.name,
                            first,
                            &cfg,
                            prepared,
                            &single_ctx,
                        )?);
                    }
                    all
                };
                if !frags.is_empty() {
                    result_fields.insert(cf.name.clone(), frags);
                }
            }
            if result_fields.is_empty() {
                out.push(None);
            } else {
                let mut hit_extra = Map::new();
                hit_extra.insert(
                    "highlight".to_owned(),
                    serde_json::to_value(&result_fields).unwrap_or_else(|_| serde_json::json!({})),
                );
                out.push(Some(hit_extra));
            }
            continue;
        }

        // Fallback path for hits carrying derived fields or `fvh` fields (which validate
        // mapping `term_vector` offsets without exposing segment `POSITIONS_OFFSETS`).
        let derived: BTreeSet<&str> = extra
            .map(|m| m.keys().map(String::as_str).collect())
            .unwrap_or_default();
        let is_derived = |field: &str| {
            derived.iter().any(|name| {
                field == *name
                    || field
                        .strip_prefix(name)
                        .is_some_and(|rest| rest.starts_with('.'))
            })
        };
        let meta_ref = cache.meta.as_deref();
        let term_vector_offsets = |field: &str| mapping_term_vector_offsets(meta_ref, field);
        let stored_offsets = |field: &str| mapping_stored_offsets(meta_ref, field);
        let analyzers_of = |field: &str| mapping_field_analyzer(meta_ref, field);
        let mut ctx = quorix_query::HighlightContext::without_segment(&cache.analyzers, sec);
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
        if let (Some(extra_map), Some(object)) = (extra, source.as_object_mut()) {
            for (name, value) in extra_map {
                object.entry(name.clone()).or_insert_with(|| value.clone());
            }
        }
        let expanded_owned: Option<quorix_query::HighlightRequest> = if has_wildcards {
            let names = cache.mapped_names.as_deref().unwrap_or(&[]);
            Some(expand_fields(request, names, &derived))
        } else {
            None
        };
        let expanded = expanded_owned.as_ref().unwrap_or(request);
        if expanded.fields.is_empty() {
            out.push(None);
            continue;
        }
        let mut loaded: BTreeMap<&str, Vec<Cow<'_, str>>> = BTreeMap::new();
        for field in expanded.fields.keys() {
            if expanded.resolve_for_field(field).highlight_type == HighlightType::Semantic {
                continue;
            }
            let located = meta_ref.and_then(|m| locate(m, field));
            let in_source = is_derived(field);
            if !cache.source_enabled
                && !in_source
                && !located.as_ref().is_some_and(|l| l.mapping.stored)
            {
                continue;
            }
            let path = match &located {
                Some(l) if !in_source => l.source_path.as_str(),
                _ => field.as_str(),
            };
            let mut values = Vec::new();
            if !in_source && let Some(sources) = cache.copied.get(path) {
                let mut complete = true;
                for src_path in sources {
                    let segments: Vec<&str> = src_path.split('.').collect();
                    let before = values.len();
                    values_at_cow(&source, &segments, &mut values);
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
                values_at_cow(&source, &segments, &mut values);
            }
            if let Some(l) = &located
                && l.mapping.field_type == FieldType::Keyword
                && let Some(max) = l.mapping.ignore_above
            {
                let max = max as usize;
                values.retain(|v| v.len() <= max || v.encode_utf16().count() <= max);
            }
            if !values.is_empty() {
                loaded.insert(field.as_str(), values);
            }
        }
        let mut cut: BTreeMap<String, Vec<&str>> = BTreeMap::new();
        for (field, values) in &loaded {
            let cfg = expanded.resolve_for_field(field);
            if cfg.highlight_type == HighlightType::Semantic {
                continue;
            }
            let borrowed: Vec<&str> = values.iter().map(Cow::as_ref).collect();
            let texts = check_and_cut_values(
                field,
                &borrowed,
                cfg.highlight_type,
                cfg.max_analyzer_offset,
                stored_offsets(field),
                cache.limit,
                hit,
            )?;
            cut.insert((*field).to_owned(), texts);
        }
        let field_values = |field: &str| -> Option<Vec<&str>> { cut.get(field).cloned() };
        let result = quorix_query::highlight_document_values(field_values, query, expanded, &ctx)?;
        if result.is_empty() {
            out.push(None);
        } else {
            let mut hit_extra = Map::new();
            hit_extra.insert(
                "highlight".to_owned(),
                serde_json::to_value(&result.fields).unwrap_or_else(|_| serde_json::json!({})),
            );
            out.push(Some(hit_extra));
        }
    }
    Ok(out)
}

fn values_at_cow<'a>(value: &'a Value, path: &[&str], out: &mut Vec<Cow<'a, str>>) {
    let Some((first, rest)) = path.split_first() else {
        collect_strings(value, out);
        return;
    };
    match value {
        Value::Object(map) => {
            if let Some(next) = map.get(*first) {
                values_at_cow(next, rest, out);
            }
        }
        Value::Array(items) => items.iter().for_each(|item| values_at_cow(item, path, out)),
        _ => {}
    }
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
