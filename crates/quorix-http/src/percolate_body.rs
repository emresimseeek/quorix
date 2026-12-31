//! The `percolate` query: the documents are run against the queries stored in the percolator
//! field, and the clause is replaced by a query that selects the stored queries that matched.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{FieldType, QuorixError, QuorixResult, SecurityContext};
use quorix_query::{MatchAllQuery, Query};
use quorix_search::{
    PercolatedQuery, PercolatorDocument, PercolatorFieldType, PercolatorIndex, SearchRequest,
};
use serde_json::{Map, Value, json};

use crate::engine::SingleNodeEngine;

/// Deepest nesting the walk follows; the JSON parser stops deeper bodies before.
const MAX_DEPTH: usize = 128;
/// Stored queries one index may offer to a single percolation.
const MAX_STORED_QUERIES: usize = 10_000;
/// Documents one `percolate` clause may carry.
const MAX_DOCUMENTS: usize = 1_000;

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

fn percolator_kind(field_type: FieldType) -> Option<PercolatorFieldType> {
    Some(match field_type {
        FieldType::Text | FieldType::MatchOnlyText => PercolatorFieldType::Text,
        FieldType::Keyword | FieldType::ConstantKeyword | FieldType::Wildcard => {
            PercolatorFieldType::Keyword
        }
        FieldType::Byte | FieldType::Short | FieldType::Integer | FieldType::Long => {
            PercolatorFieldType::Long
        }
        FieldType::HalfFloat | FieldType::Float | FieldType::Double | FieldType::ScaledFloat => {
            PercolatorFieldType::Double
        }
        FieldType::Boolean => PercolatorFieldType::Bool,
        _ => return None,
    })
}

fn collect_types(
    prefix: &str,
    fields: &BTreeMap<String, quorix_common::FieldMapping>,
    out: &mut Vec<(String, PercolatorFieldType)>,
) {
    for (name, field) in fields {
        let path = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}.{name}")
        };
        if let Some(kind) = percolator_kind(field.field_type) {
            out.push((path.clone(), kind));
        }
        collect_types(&path, &field.sub_fields, out);
    }
}

/// Tells `stored` which analyzers read each text field and which fields are multi-fields.
fn register_analysis(
    prefix: &str,
    fields: &BTreeMap<String, quorix_common::FieldMapping>,
    parent_has_values: bool,
    analyzers: &AnalyzerRegistry,
    stored: &mut PercolatorIndex,
) {
    for (name, field) in fields {
        let path = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}.{name}")
        };
        if parent_has_values {
            stored.register_sub_field(prefix, path.clone());
        }
        let kind = percolator_kind(field.field_type);
        if kind == Some(PercolatorFieldType::Text) {
            let index = match &field.analyzer {
                Some(analyzer) => analyzer.as_str(),
                None if analyzers.contains_analyzer("default") => "default",
                None => "standard",
            };
            let search = quorix_index::field_search_analyzer(field)
                .unwrap_or_else(|| analyzers.search_name_for(index));
            stored.register_field_analyzers(path.clone(), index, search);
        }
        // Below an object are its properties, below a field with values its multi-fields.
        register_analysis(&path, &field.sub_fields, kind.is_some(), analyzers, stored);
    }
}

/// Value at a dotted `path` of a source, trying whole segments before splitting further.
fn at_path<'a>(source: &'a Value, path: &str) -> Option<&'a Value> {
    if let Some(found) = source.get(path) {
        return Some(found);
    }
    let mut start = 0;
    while let Some(dot) = path[start..].find('.') {
        let cut = start + dot;
        if let Some(inner) = source.get(&path[..cut])
            && let Some(found) = at_path(inner, &path[cut + 1..])
        {
            return Some(found);
        }
        start = cut + 1;
    }
    None
}

/// Matched stored queries and document slots of one `percolate` clause.
#[derive(Debug)]
pub(crate) struct PercolateClauseMatches {
    /// Hit `fields` key (`"_percolator_document_slot"` or `"_percolator_document_slot_{name}"`).
    pub slot_field: String,
    /// `true` when the clause carried a single document (highlight keys stay unprefixed).
    pub single_doc: bool,
    /// Raw JSON bytes of each percolated document when highlighting is requested.
    pub documents: Vec<Vec<u8>>,
    /// Source index when the document was read via `index` + `id`; `None` for inline documents.
    pub doc_index: Option<String>,
    /// Matched `(index, id)` -> `(sorted 0-based document slots, optional parsed query)`.
    pub hits: BTreeMap<(String, String), (Vec<usize>, Option<Query>)>,
}

/// Matched slots across every `percolate` clause in one search body.
#[derive(Debug, Default)]
pub(crate) struct PercolateMatches {
    /// One entry per `percolate` clause encountered during rewriting.
    pub clauses: Vec<PercolateClauseMatches>,
}

impl PercolateMatches {
    /// Appends `_percolator_document_slot` entries for `hit` into `hit.fields`.
    pub(crate) fn apply_fields(&self, hit: &mut quorix_search::SearchHitDocument) {
        for clause in &self.clauses {
            let key = (hit.index.clone(), hit.id.clone());
            if let Some((slots, _)) = clause.hits.get(&key) {
                let values = hit.fields.entry(clause.slot_field.clone()).or_default();
                for &slot in slots {
                    values.push(quorix_search::FieldValue::I64(slot as i64));
                }
            }
        }
    }

    /// Computes percolate document highlights for `hits` against their matched stored queries.
    pub(crate) fn compute_highlights(
        &self,
        engine: &SingleNodeEngine,
        request: &quorix_query::HighlightRequest,
        hits: &[quorix_search::SearchHitDocument],
        sec: &SecurityContext,
    ) -> QuorixResult<Vec<Option<Map<String, Value>>>> {
        let mut out = Vec::with_capacity(hits.len());
        for hit in hits {
            let analyzers = engine.analyzers_for_index(&hit.index);
            let mut merged = Map::new();
            let key = (hit.index.clone(), hit.id.clone());
            for clause in &self.clauses {
                let Some((slots, Some(query))) = clause.hits.get(&key) else {
                    continue;
                };
                // Inline documents belong to the caller; fetched documents follow their source
                // index's field and masking rules.
                let doc_rules = clause
                    .doc_index
                    .as_deref()
                    .map(|src_idx| crate::field_rules::FieldRules::for_index(engine, sec, src_idx));
                let unrestricted = SecurityContext::unrestricted();
                let hl_sec = doc_rules.as_ref().map_or(
                    &unrestricted,
                    crate::field_rules::FieldRules::as_security_context,
                );
                let ctx = quorix_query::HighlightContext::without_segment(&analyzers, hl_sec);
                for &slot in slots {
                    let Some(bytes) = clause.documents.get(slot) else {
                        continue;
                    };
                    let Ok(source) = serde_json::from_slice::<Value>(bytes) else {
                        continue;
                    };
                    let mut extracted: BTreeMap<String, Vec<String>> = BTreeMap::new();
                    for field in request.fields.keys() {
                        if doc_rules.as_ref().is_some_and(|r| !r.is_unmasked(field)) {
                            continue;
                        }
                        if let Some(value) = at_path(&source, field) {
                            let mut texts = Vec::new();
                            collect_highlight_strings(value, &mut texts);
                            if !texts.is_empty() {
                                extracted.insert(field.clone(), texts);
                            }
                        }
                    }
                    if extracted.is_empty() {
                        continue;
                    }
                    let field_values = |field: &str| -> Option<Vec<&str>> {
                        extracted
                            .get(field)
                            .map(|vals| vals.iter().map(String::as_str).collect())
                    };
                    let result = quorix_query::highlight_document_values(
                        field_values,
                        query,
                        request,
                        &ctx,
                    )?;
                    for (field, frags) in result.fields {
                        let out_key = if clause.single_doc {
                            field
                        } else {
                            format!("{slot}_{field}")
                        };
                        merged.insert(out_key, serde_json::json!(frags));
                    }
                }
            }
            if merged.is_empty() {
                out.push(None);
            } else {
                let mut extra = Map::new();
                extra.insert("highlight".to_owned(), Value::Object(merged));
                out.push(Some(extra));
            }
        }
        Ok(out)
    }
}

fn collect_highlight_strings(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(text) => out.push(text.clone()),
        Value::Number(n) => out.push(n.to_string()),
        Value::Bool(b) => out.push(b.to_string()),
        Value::Array(items) => {
            for item in items {
                collect_highlight_strings(item, out);
            }
        }
        _ => {}
    }
}

impl SingleNodeEngine {
    /// Replaces each `percolate` query of `body` and returns the matched slots. `None` when the
    /// body holds no `percolate` clause.
    pub(crate) fn resolve_percolate_in_body(
        &self,
        targets: &[String],
        body: &[u8],
        sec: &SecurityContext,
    ) -> QuorixResult<Option<(Vec<u8>, PercolateMatches)>> {
        if !body.windows(11).any(|w| w == b"\"percolate\"") {
            return Ok(None);
        }
        let Ok(mut doc) = serde_json::from_slice::<Value>(body) else {
            return Ok(None);
        };
        let want_highlight = doc.get("highlight").is_some_and(Value::is_object);
        let mut matches = PercolateMatches::default();
        if !self.walk_percolate(targets, &mut doc, sec, 0, want_highlight, &mut matches)? {
            return Ok(None);
        }
        if matches.clauses.len() == 1 {
            matches.clauses[0].slot_field = "_percolator_document_slot".to_owned();
        }
        let Some(bytes) = serde_json::to_vec(&doc).ok() else {
            return Ok(None);
        };
        Ok(Some((bytes, matches)))
    }

    fn walk_percolate(
        &self,
        targets: &[String],
        value: &mut Value,
        sec: &SecurityContext,
        depth: usize,
        want_highlight: bool,
        matches: &mut PercolateMatches,
    ) -> QuorixResult<bool> {
        if depth > MAX_DEPTH {
            return Ok(false);
        }
        let mut changed = false;
        match value {
            Value::Array(items) => {
                for item in items {
                    changed |= self.walk_percolate(
                        targets,
                        item,
                        sec,
                        depth + 1,
                        want_highlight,
                        matches,
                    )?;
                }
            }
            Value::Object(map) => {
                if let Some(Value::Object(spec)) = map.get("percolate")
                    && spec.get("field").is_some_and(Value::is_string)
                {
                    let (replacement, clause_matches) =
                        self.percolate_clause(targets, spec, sec, want_highlight)?;
                    matches.clauses.push(clause_matches);
                    map.remove("percolate");
                    map.extend(replacement);
                    return Ok(true);
                }
                for child in map.values_mut() {
                    changed |= self.walk_percolate(
                        targets,
                        child,
                        sec,
                        depth + 1,
                        want_highlight,
                        matches,
                    )?;
                }
            }
            _ => {}
        }
        Ok(changed)
    }

    fn percolate_documents(
        &self,
        spec: &Map<String, Value>,
        sec: &SecurityContext,
    ) -> QuorixResult<(Vec<Vec<u8>>, Option<String>)> {
        let mut documents: Vec<&Value> = Vec::new();
        if let Some(one) = spec.get("document") {
            documents.push(one);
        }
        if let Some(Value::Array(many)) = spec.get("documents") {
            documents.extend(many);
        }
        if documents.len() > MAX_DOCUMENTS {
            return Err(illegal(format!(
                "a percolate query may carry at most [{MAX_DOCUMENTS}] documents"
            )));
        }
        let mut out: Vec<Vec<u8>> = documents
            .iter()
            .map(|d| serde_json::to_vec(d).unwrap_or_default())
            .collect();
        if !out.is_empty() {
            return Ok((out, None));
        }
        let (Some(Value::String(index)), Some(Value::String(id))) =
            (spec.get("index"), spec.get("id"))
        else {
            return Err(QuorixError::Parsing {
                reason:
                    "[percolate] query requires a [document], [documents] or an [index] and [id]"
                        .to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        };
        let fetched = self.get_doc_for_read(index, id, true, false, sec)?;
        let Some(fetched) = fetched else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "document".to_owned(),
                resource_id: id.clone(),
                reason: format!("indexed document [{index}/{id}] couldn't be found"),
            });
        };
        out.push(fetched.source.to_vec());
        Ok((out, Some(index.clone())))
    }

    /// The query that stands in for one `percolate` clause and its matched document slots.
    fn percolate_clause(
        &self,
        targets: &[String],
        spec: &Map<String, Value>,
        sec: &SecurityContext,
        want_highlight: bool,
    ) -> QuorixResult<(Map<String, Value>, PercolateClauseMatches)> {
        let field = spec
            .get("field")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let suffix = spec.get("name").and_then(Value::as_str).unwrap_or(field);
        let (documents, doc_index) = self.percolate_documents(spec, sec)?;
        let single_doc = documents.len() == 1;
        let mut parsed = Vec::with_capacity(documents.len());
        for bytes in &documents {
            parsed.push(PercolatorDocument::from_json_bytes(bytes)?);
        }
        let eval_sec: SecurityContext = match doc_index.as_deref() {
            Some(src_idx) => {
                let mut r =
                    crate::field_rules::FieldRules::for_index(self, sec, src_idx).into_owned();
                r.dls = quorix_common::DlsFilter::Unrestricted;
                r
            }
            None => SecurityContext::unrestricted(),
        };
        let mut clauses: Vec<Value> = Vec::new();
        let mut clause_hits: BTreeMap<(String, String), (Vec<usize>, Option<Query>)> =
            BTreeMap::new();
        let mut found_field = false;
        for index in targets {
            let Ok(shard) = self.shard(index) else {
                continue;
            };
            let rules = crate::field_rules::FieldRules::for_index(self, sec, index);
            let mut types = Vec::new();
            let mut fields = BTreeMap::new();
            // Only of mapped fields the user sees: a hidden one is treated like an unknown field.
            let mut normalizers = BTreeMap::new();
            {
                let raw_mapping = shard.unscoped_mapping.load();
                let visible = rules.visible_mapping(&raw_mapping);
                let mapping = visible.as_mapping();
                match mapping.get_field_path(field) {
                    Some(f) if f.field_type == FieldType::Percolator => {}
                    Some(f) => {
                        return Err(QuorixError::QueryShard {
                            reason: format!(
                                "expected field [{field}] to be of type [percolator], but is of type [{}]",
                                f.field_type.as_str()
                            ),
                            cause: None,
                        });
                    }
                    None => continue,
                }
                found_field = true;
                collect_types("", &mapping.fields, &mut types);
                fields.clone_from(&mapping.fields);
                normalizers.clone_from(&*shard.readers.keyword_normalizers());
                normalizers.retain(|name, _| mapping.get_field_path(name).is_some());
            }
            let mut stored = PercolatorIndex::new();
            for (name, kind) in types {
                stored.register_field_type(name, kind);
            }
            if !normalizers.is_empty() {
                stored.register_keyword_normalizers(normalizers);
            }
            let analyzers = self.analyzers_for_targets(std::slice::from_ref(index));
            register_analysis("", &fields, false, &analyzers, &mut stored);
            let mut request =
                SearchRequest::new(index.clone(), Query::MatchAll(MatchAllQuery { boost: 1.0 }));
            request.size = MAX_STORED_QUERIES;
            request.track_total_hits =
                quorix_query::TrackTotalHits::Count(MAX_STORED_QUERIES as u64 + 1);
            let found = self.search_with_security(std::slice::from_ref(index), &request, sec)?;
            if found.response.total_hits.value > MAX_STORED_QUERIES as u64 {
                return Err(illegal(format!(
                    "index [{index}] holds more than [{MAX_STORED_QUERIES}] stored queries"
                )));
            }
            let mut stored_queries: BTreeMap<String, Query> = BTreeMap::new();
            for hit in &found.response.hits {
                let Some(source) = hit
                    .source
                    .as_deref()
                    .and_then(|b| serde_json::from_slice::<Value>(b).ok())
                else {
                    continue;
                };
                let Some(query) = at_path(&source, field) else {
                    continue;
                };
                // A stored query that cannot be read matches nothing.
                if let Ok(query) = quorix_query::parse_query_dsl(&query.to_string()) {
                    if want_highlight {
                        stored_queries.insert(hit.id.clone(), query.clone());
                    }
                    stored.register(PercolatedQuery::new(hit.id.clone(), query), &analyzers)?;
                }
            }
            let mut best: BTreeMap<String, f32> = BTreeMap::new();
            for (slot, document) in parsed.iter().enumerate() {
                for matched in stored.percolate(document, &analyzers, &eval_sec)? {
                    let score = best.entry(matched.id.clone()).or_insert(matched.score);
                    *score = score.max(matched.score);
                    let entry = clause_hits
                        .entry((index.clone(), matched.id.clone()))
                        .or_insert_with(|| {
                            (
                                Vec::new(),
                                want_highlight
                                    .then(|| stored_queries.get(&matched.id).cloned())
                                    .flatten(),
                            )
                        });
                    if entry.0.last().copied() != Some(slot) {
                        entry.0.push(slot);
                    }
                }
            }
            // Matches that share a score travel in one clause.
            let mut by_score: BTreeMap<u32, Vec<String>> = BTreeMap::new();
            for (id, score) in best {
                by_score.entry(score.to_bits()).or_default().push(id);
            }
            for (bits, ids) in by_score {
                clauses.push(json!({"constant_score": {
                    "filter": {"bool": {"filter": [
                        {"term": {"_index": index}},
                        {"ids": {"values": ids}},
                    ]}},
                    "boost": f32::from_bits(bits),
                }}));
            }
        }
        if !found_field && !targets.is_empty() {
            return Err(QuorixError::QueryShard {
                reason: format!("field [{field}] does not exist"),
                cause: None,
            });
        }
        let mut out = Map::new();
        if clauses.is_empty() {
            out.insert("match_none".to_owned(), json!({}));
        } else {
            out.insert(
                "bool".to_owned(),
                json!({"should": clauses, "minimum_should_match": 1}),
            );
        }
        Ok((
            out,
            PercolateClauseMatches {
                slot_field: format!("_percolator_document_slot_{suffix}"),
                single_doc,
                documents: if want_highlight {
                    documents
                } else {
                    Vec::new()
                },
                doc_index,
                hits: clause_hits,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_query_is_found_under_dotted_and_nested_names() {
        let nested = json!({"a": {"query": {"match_all": {}}}});
        assert!(at_path(&nested, "a.query").is_some());
        let dotted = json!({"a.query": {"match_all": {}}});
        assert!(at_path(&dotted, "a.query").is_some());
        assert!(at_path(&nested, "a.other").is_none());
    }
}
