//! `inner_hits` of `nested`, `has_child` and `has_parent` queries.
//!
//! Every hit of a search gets one group per definition. A group is read like a search over the
//! documents that belong to the hit: the candidates come from the joining query, the sort, `from`
//! and `size` of the `inner_hits` object rank them, and the page is fetched with the options of
//! the object (`_source`, `fields`, `docvalue_fields`, `highlight`, ...) under the security
//! context of the search.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use quorix_common::{FieldType, IndexMapping, QuorixError, QuorixResult, SecurityContext};
use quorix_index::SegmentReader;
use quorix_query::{
    Bm25Params, InnerHitDef, InnerHitKind, PreparedInnerHit, PreparedShardPlan, Query,
    QueryExecOptions, TotalHits, TotalHitsRelation, extract_inner_hit_defs, query_has_inner_hits,
};
use quorix_search::{
    InnerDoc, SearchHitDocument, SearchResponse, fetch_inner_hits, rank_inner_docs,
};
use serde_json::{Map, Value};

use crate::core_handler::hit_request;
use crate::engine::{
    EngineSearchResult, SearchScope, SingleNodeEngine, annotate_mapped_sorts, convert_sort_missing,
    lookup_mapping_field, resolve_alias_with_rules, rewrite_query_for_index_with_rules,
};
use crate::search_dsl::{ParsedSearch, parse_inner_hits_body, write_hits};

/// Parses the options of a definition and rejects the ones that its kind does not support.
fn parse_definition(def: &InnerHitDef, max_clause_count: usize) -> QuorixResult<ParsedSearch> {
    let parsed = parse_inner_hits_body(&def.spec.body, max_clause_count)?;
    if matches!(def.kind, InnerHitKind::Nested { .. }) && parsed.seq_no_primary_term {
        return Err(QuorixError::UnsupportedOperation {
            reason: "nested documents are not assigned sequence numbers".to_owned(),
        });
    }
    Ok(parsed)
}

fn for_each_def<'d>(
    defs: &'d [InnerHitDef],
    f: &mut impl FnMut(&'d InnerHitDef) -> QuorixResult<()>,
) -> QuorixResult<()> {
    for def in defs {
        f(def)?;
        for_each_def(&def.children, f)?;
    }
    Ok(())
}

/// Checks the `inner_hits` of `query` against the mappings of `indices` before the search runs.
pub(crate) fn validate_inner_hits(
    engine: &SingleNodeEngine,
    indices: &[String],
    query: &Query,
    sec: &SecurityContext,
) -> QuorixResult<()> {
    if !query_has_inner_hits(query) {
        return Ok(());
    }
    let max = engine.bool_max_clause_count();
    let defs = extract_inner_hit_defs(query)?;
    for_each_def(&defs, &mut |def| {
        let parsed = parse_definition(def, max)?;
        engine.validate_sort_specs(
            indices,
            &parsed.request.sort,
            &parsed.unmapped_sort_fields,
            sec,
        )?;
        engine.validate_docvalue_fields(indices, &parsed.request.docvalue_fields, sec)?;
        if parsed.request.derived.is_empty() {
            engine.validate_script_fields(indices, &parsed.request.script_fields, sec)?;
        }
        Ok(())
    })
}

fn has_join_field(mapping: &IndexMapping) -> bool {
    fn walk(fields: &std::collections::BTreeMap<String, quorix_common::FieldMapping>) -> bool {
        fields
            .values()
            .any(|f| f.field_type == FieldType::Join || walk(&f.sub_fields))
    }
    walk(&mapping.fields)
}

/// The nested levels that lead to `path`: the field name of each level relative to the level
/// above it.
fn nested_levels(mapping: &IndexMapping, path: &str) -> Vec<String> {
    let mut levels = Vec::new();
    let mut prefix = String::new();
    let mut start = 0;
    for part in path.split('.') {
        if !prefix.is_empty() {
            prefix.push('.');
        }
        prefix.push_str(part);
        if lookup_mapping_field(mapping, &prefix).is_some_and(|f| f.field_type == FieldType::Nested)
        {
            levels.push(prefix[start..].to_owned());
            start = prefix.len() + 1;
        }
    }
    if levels.is_empty() {
        levels.push(path.to_owned());
    }
    levels
}

/// The `_nested` member of a nested hit; `offsets` run from the outermost level inwards.
fn nested_identity(levels: &[String], offsets: &[u32]) -> Value {
    let mut identity: Option<Value> = None;
    for (i, field) in levels.iter().enumerate().rev() {
        let offset = offsets
            .get(offsets.len().saturating_sub(levels.len()) + i)
            .copied()
            .unwrap_or(0);
        let mut entry = serde_json::json!({ "field": field, "offset": offset });
        if let Some(child) = identity.take() {
            entry["_nested"] = child;
        }
        identity = Some(entry);
    }
    identity.unwrap_or(Value::Null)
}

/// The document an inner hits group belongs to.
struct Owner {
    id: String,
    segment: usize,
    doc: u32,
}

struct Run<'a> {
    engine: &'a SingleNodeEngine,
    scope: &'a SearchScope,
    sec: &'a SecurityContext,
    analyzers: &'a quorix_analysis::AnalyzerRegistry,
    index: &'a str,
    mapping: &'a IndexMapping,
    max_clause_count: usize,
    parsed: RefCell<HashMap<usize, Rc<ParsedSearch>>>,
    prepared: RefCell<HashMap<(usize, usize), Rc<PreparedInnerHit<'a>>>>,
    joined: RefCell<HashMap<(usize, usize), Rc<quorix_query::JoinInnerHits>>>,
    plans: RefCell<HashMap<(usize, usize), Rc<PreparedShardPlan>>>,
}

impl<'a> Run<'a> {
    fn applies(&self, def: &InnerHitDef) -> bool {
        match &def.kind {
            InnerHitKind::Nested { path } => lookup_mapping_field(self.mapping, path)
                .is_some_and(|f| f.field_type == FieldType::Nested),
            InnerHitKind::HasChild { .. } | InnerHitKind::HasParent { .. } => {
                has_join_field(self.mapping)
            }
        }
    }

    fn parsed(&self, def: &InnerHitDef) -> QuorixResult<Rc<ParsedSearch>> {
        if let Some(found) = self.parsed.borrow().get(&def.id) {
            return Ok(Rc::clone(found));
        }
        let parsed = Rc::new(parse_definition(def, self.max_clause_count)?);
        self.parsed.borrow_mut().insert(def.id, Rc::clone(&parsed));
        Ok(parsed)
    }

    fn prepared(
        &self,
        def: &InnerHitDef,
        segment: usize,
    ) -> QuorixResult<Rc<PreparedInnerHit<'a>>> {
        if let Some(found) = self.prepared.borrow().get(&(def.id, segment)) {
            return Ok(Rc::clone(found));
        }
        let reader: &'a dyn SegmentReader = self.scope.snapshot.segments[segment].as_ref();
        let prepared = Rc::new(PreparedInnerHit::new(
            def,
            reader,
            self.sec,
            self.analyzers,
            Bm25Params::default(),
        )?);
        self.prepared
            .borrow_mut()
            .insert((def.id, segment), Rc::clone(&prepared));
        Ok(prepared)
    }

    fn group_of(&self, segment: usize) -> usize {
        let count = self.scope.group_count();
        (0..count)
            .find(|&g| self.scope.group_segment_range(g).contains(&segment))
            .unwrap_or(0)
    }

    /// The inner documents of a `has_child` or `has_parent` definition over the owner's shard unit.
    fn joined(
        &self,
        def: &InnerHitDef,
        group: usize,
    ) -> QuorixResult<Rc<quorix_query::JoinInnerHits>> {
        if let Some(found) = self.joined.borrow().get(&(def.id, group)) {
            return Ok(Rc::clone(found));
        }
        let range = self.scope.group_segment_range(group);
        let readers: Vec<&dyn SegmentReader> = self.scope.snapshot.segments[range]
            .iter()
            .map(|s| s.as_ref())
            .collect();
        let joined = Rc::new(quorix_query::JoinInnerHits::new(
            def,
            &readers,
            self.sec,
            self.analyzers,
            Bm25Params::default(),
        )?);
        self.joined
            .borrow_mut()
            .insert((def.id, group), Rc::clone(&joined));
        Ok(joined)
    }

    fn plan(&self, def: &InnerHitDef, group: usize) -> QuorixResult<Rc<PreparedShardPlan>> {
        if let Some(found) = self.plans.borrow().get(&(def.id, group)) {
            return Ok(Rc::clone(found));
        }
        let range = self.scope.group_segment_range(group);
        let readers: Vec<&dyn SegmentReader> = self.scope.snapshot.segments[range]
            .iter()
            .map(|s| s.as_ref())
            .collect();
        let cancel = quorix_common::CancellationToken::new();
        let breakers = self.engine.breaker_registry();
        let rewritten_opt = quorix_query::rewrite_knn_if_needed(
            &def.query,
            &quorix_query::KnnRewriteContext {
                segments: &readers,
                sec: self.sec,
                analyzers: self.analyzers,
                cancel: &cancel,
                breakers: Some(&breakers),
                keep_explain_meta: true,
                index_ef_search: None,
            },
        )?;
        let effective = rewritten_opt.as_ref().unwrap_or(&def.query);
        let plan = Rc::new(PreparedShardPlan::prepare(
            effective,
            &readers,
            self.sec,
            self.analyzers,
            QueryExecOptions {
                knn_checked: true,
                ..QueryExecOptions::default()
            },
        )?);
        self.plans
            .borrow_mut()
            .insert((def.id, group), Rc::clone(&plan));
        Ok(plan)
    }

    /// The groups of `defs` for one owner, by name.
    fn groups(&self, defs: &[InnerHitDef], owner: &Owner) -> QuorixResult<Map<String, Value>> {
        let mut out = Map::new();
        for def in defs {
            if !self.applies(def) {
                continue;
            }
            out.insert(def.name.clone(), self.group(def, owner)?);
        }
        Ok(out)
    }

    fn group(&self, def: &InnerHitDef, owner: &Owner) -> QuorixResult<Value> {
        let parsed = self.parsed(def)?;
        let prepared = if matches!(def.kind, InnerHitKind::Nested { .. }) {
            Some(self.prepared(def, owner.segment)?)
        } else {
            None
        };
        let owner_group = self.group_of(owner.segment);
        let group_range = self.scope.group_segment_range(owner_group);
        let docs: Vec<InnerDoc> = match &prepared {
            Some(prepared) => prepared
                .candidates(owner.doc)
                .iter()
                .map(|&(doc_id, score)| InnerDoc {
                    segment_index: owner.segment,
                    doc_id,
                    score,
                })
                .collect(),
            None => self
                .joined(def, owner_group)?
                .candidates(owner.segment - group_range.start, owner.doc)
                .iter()
                .map(|&(segment_index, doc_id, score)| InnerDoc {
                    segment_index: segment_index + group_range.start,
                    doc_id,
                    score,
                })
                .collect(),
        };

        let rules = self.scope.rules_for_index(self.index, self.sec);
        let mut request = hit_request(&parsed);
        request.keep_full_source |=
            crate::stored_hit_fields::wants_values(request.stored_fields.as_deref());
        request.query = def.query.clone();
        request.index_name = self.index.to_owned();
        // Sorting by score alone is the default order; `collapse` changes nothing about what an
        // inner hit shows.
        if matches!(request.sort.as_slice(), [spec]
            if spec.field == quorix_search::SortField::Score
                && spec.order == quorix_search::SortOrder::Desc)
        {
            request.sort.clear();
        }
        let collapse = request.collapse.take();
        if let Some(field) = &collapse
            && !parsed
                .request
                .docvalue_fields
                .iter()
                .any(|d| &d.field == field)
        {
            // The collapse key is not shown as a field of an inner hit.
            request.docvalue_fields.retain(|d| &d.field != field);
        }
        for spec in &mut request.sort {
            if let quorix_search::SortField::Field(name) = &mut spec.field {
                let target = resolve_alias_with_rules(self.mapping, name, Some(rules))?;
                if target != name.as_str() {
                    *name = target.to_owned();
                }
            }
        }
        annotate_mapped_sorts(
            &mut request.sort,
            self.mapping,
            &crate::field_rules::FieldRules::from_resolved(rules),
        );
        convert_sort_missing(&mut request.sort, self.mapping);

        let segments = &self.scope.snapshot.segments;
        let mut ranked = rank_inner_docs(segments, &request, &docs, self.analyzers, self.sec)?;
        let total = ranked.len() as u64;
        if let Some(field) = &collapse {
            let target = resolve_alias_with_rules(self.mapping, field, Some(rules))?;
            ranked = quorix_search::keep_first_per_value(ranked, segments, target, self.sec)?;
        }
        let sorted = !request.sort.is_empty();
        let sorted_by_score = request
            .sort
            .iter()
            .any(|spec| spec.field == quorix_search::SortField::Score);
        let max_score = if parsed.request.size == 0 {
            None
        } else if !sorted {
            ranked.first().map(|c| c.score)
        } else if request.track_scores {
            // Only a sort on the score gives the collector scores to track.
            if sorted_by_score {
                ranked.iter().map(|c| c.score).reduce(f32::max)
            } else {
                Some(0.0)
            }
        } else {
            None
        };
        let winners: Vec<_> = ranked
            .into_iter()
            .skip(request.from)
            .take(request.size)
            .collect();

        let nested = match &def.kind {
            InnerHitKind::Nested { path } => Some(path),
            _ => None,
        };
        let path_parts: Option<Vec<String>> =
            nested.map(|path| path.split('.').map(str::to_owned).collect());
        let plan = if request.explain && !winners.is_empty() {
            Some(self.plan(def, owner_group)?)
        } else {
            None
        };
        let unit_segments = &segments[group_range.clone()];
        let unit_winners: Vec<_> = winners
            .into_iter()
            .map(|mut w| {
                w.segment_index -= group_range.start;
                w
            })
            .collect();
        let mut hits = fetch_inner_hits(
            unit_segments,
            &request,
            unit_winners,
            plan.as_deref(),
            path_parts.as_deref(),
            self.analyzers,
            self.sec,
        )?;
        for hit in &mut hits {
            hit.segment_index += group_range.start;
            hit.index = self.index.to_owned();
            if nested.is_some() {
                hit.id.clone_from(&owner.id);
                // A nested document has no sequence number of its own: it shows its root's.
                let wants = |name: &str| request.docvalue_fields.iter().any(|d| d.field == name);
                if wants("_seq_no") || wants("_primary_term") {
                    let entry = self.engine.hit_version(self.scope, hit, self.sec);
                    if let Some(entry) = entry {
                        if wants("_seq_no") {
                            hit.fields.insert(
                                "_seq_no".to_owned(),
                                vec![quorix_search::FieldValue::I64(entry.seq_no.as_i64())],
                            );
                        }
                        if wants("_primary_term") {
                            hit.fields.insert(
                                "_primary_term".to_owned(),
                                vec![quorix_search::FieldValue::I64(
                                    i64::try_from(entry.primary_term.as_u64()).unwrap_or(1),
                                )],
                            );
                        }
                    }
                }
            }
            if sorted {
                hit.score = None;
            }
        }

        let mut extras: Vec<Option<Map<String, Value>>> = vec![None; hits.len()];
        let levels = nested.map(|path| nested_levels(self.mapping, path));
        for (hit, slot) in hits.iter().zip(&mut extras) {
            let map = slot.get_or_insert_with(Map::new);
            if let Some(levels) = &levels {
                let offsets = prepared
                    .as_ref()
                    .map(|p| p.nested_offsets(hit.doc_id))
                    .unwrap_or_default();
                map.insert("_nested".to_owned(), nested_identity(levels, &offsets));
                if parsed.version {
                    let version = self
                        .engine
                        .hit_version(self.scope, hit, self.sec)
                        .map_or(1, |entry| entry.version);
                    map.insert("_version".to_owned(), serde_json::json!(version));
                }
            } else {
                let stored_none = request
                    .stored_fields
                    .as_deref()
                    .is_some_and(|sf| sf.len() == 1 && sf[0] == "_none_");
                if !stored_none {
                    let stored = self
                        .scope
                        .snapshot
                        .segments
                        .get(hit.segment_index)
                        .and_then(|seg| {
                            crate::join_field::routing_of(seg.as_ref(), hit.doc_id, self.sec)
                        });
                    if let Some(routing) = stored {
                        map.insert("_routing".to_owned(), Value::String(routing));
                    }
                }
                if parsed.version || parsed.seq_no_primary_term {
                    let entry = self.engine.hit_version(self.scope, hit, self.sec);
                    if parsed.version {
                        map.insert(
                            "_version".to_owned(),
                            serde_json::json!(entry.as_ref().map_or(1, |e| e.version)),
                        );
                    }
                    if parsed.seq_no_primary_term {
                        map.insert(
                            "_seq_no".to_owned(),
                            serde_json::json!(entry.as_ref().map_or(0, |e| e.seq_no.as_i64())),
                        );
                        map.insert(
                            "_primary_term".to_owned(),
                            serde_json::json!(
                                entry.as_ref().map_or(1, |e| e.primary_term.as_u64())
                            ),
                        );
                    }
                }
            }
        }
        if let Some(highlight) = &parsed.highlight {
            let highlights = crate::highlight_hits::compute_highlights_in_scope(
                self.engine,
                highlight,
                &def.query,
                &hits,
                &[],
                Some(self.scope),
                self.sec,
            )?;
            for (slot, extra) in extras.iter_mut().zip(highlights) {
                if let Some(extra) = extra {
                    slot.get_or_insert_with(Map::new).extend(extra);
                }
            }
        }

        let mut result = EngineSearchResult {
            response: SearchResponse {
                took_ms: 0,
                timed_out: false,
                total_hits: TotalHits {
                    value: total,
                    relation: TotalHitsRelation::Eq,
                },
                max_score,
                hits,
                rag_answer: None,
            },
            hit_indices: Vec::new(),
            shards_total: 1,
            aggregations_json: None,
            pipeline_telemetry: None,
            profile: None,
            hit_extras: extras,
            resolved_unit_queries: Vec::new(),
            terminated_early: None,
            // A nested hit always names its root document.
            omit_hit_id: nested.is_none()
                && request
                    .stored_fields
                    .as_deref()
                    .is_some_and(|sf| sf.len() == 1 && sf[0] == "_none_"),
            suggest_json: None,
            failures: Vec::new(),
            shards_skipped: 0,
            num_reduce_phases: 1,
            shards_unavailable: 0,
        };
        result.hit_indices = result
            .response
            .hits
            .iter()
            .map(|h: &SearchHitDocument| h.index.clone())
            .collect();
        if let Some(names) = request.stored_fields.as_deref()
            && crate::stored_hit_fields::wants_values(Some(names))
        {
            crate::stored_hit_fields::populate(self.scope, names, &mut result)?;
        }
        if !parsed.fetch_fields.is_empty() {
            let skip = request.derived.keys().map(String::as_str).collect();
            crate::fetch_fields::populate(
                self.scope,
                &parsed.fetch_fields,
                &skip,
                &mut result,
                self.sec,
            )?;
            crate::derived_overlay::populate_fields(
                self.scope,
                &parsed.fetch_fields,
                &request.derived,
                &mut result,
                self.sec,
            )?;
        }

        if !def.children.is_empty() {
            for (i, hit) in result.response.hits.iter().enumerate() {
                let child_owner = Owner {
                    id: hit.id.clone(),
                    segment: hit.segment_index,
                    doc: hit.doc_id,
                };
                let children = self.groups(&def.children, &child_owner)?;
                result.hit_extras[i]
                    .get_or_insert_with(Map::new)
                    .insert("inner_hits".to_owned(), Value::Object(children));
            }
        }

        let mut bytes = Vec::with_capacity(256);
        write_hits(&mut bytes, &result, false);
        Ok(serde_json::json!({ "hits": crate::search_dsl::raw_json(bytes)? }))
    }
}

impl SingleNodeEngine {
    /// Adds the `inner_hits` of the `nested`, `has_child` and `has_parent` queries of `query` to
    /// the hits of `result`.
    pub(crate) fn populate_inner_hits(
        &self,
        scope: &SearchScope,
        query: &Query,
        result: &mut EngineSearchResult,
        sec: &SecurityContext,
    ) -> QuorixResult<()> {
        if !query_has_inner_hits(query) || result.response.hits.is_empty() {
            return Ok(());
        }
        let analyzers = self.analyzers_for_targets(&scope.indices);
        let max_clause_count = self.bool_max_clause_count();
        let group_count = scope.group_count();
        let mut by_group: std::collections::BTreeMap<usize, Vec<(usize, usize, u32)>> =
            std::collections::BTreeMap::new();
        for (pos, hit) in result.response.hits.iter().enumerate() {
            let group = (0..group_count)
                .find(|&g| scope.group_segment_range(g).contains(&hit.segment_index))
                .unwrap_or(0);
            by_group
                .entry(group)
                .or_default()
                .push((pos, hit.segment_index, hit.doc_id));
        }
        for (group_idx, group) in by_group {
            let target = scope.group_target(group_idx);
            let (Some(index), Some(shard)) =
                (scope.indices.get(target), scope.snapshot.shards.get(target))
            else {
                continue;
            };
            let mapping = shard.unscoped_mapping.load();
            let resolved_query = result
                .resolved_unit_queries
                .get(group_idx)
                .and_then(Option::as_ref);
            let owned_rewritten;
            let source_query = if let Some(rq) = resolved_query {
                rq
            } else {
                let rules = scope.rules_for(target, sec);
                let mut rewritten =
                    rewrite_query_for_index_with_rules(query, &mapping, Some(rules))?;
                self.rewrite_index_field(scope, target, &mut rewritten, sec)?;
                let range = scope.group_segment_range(group_idx);
                let readers: Vec<&dyn SegmentReader> = scope.snapshot.segments[range]
                    .iter()
                    .map(AsRef::as_ref)
                    .collect();
                let cancel = quorix_common::CancellationToken::new();
                let breakers = self.breaker_registry();
                if let Some(knn_resolved) = quorix_query::rewrite_knn_if_needed(
                    &rewritten,
                    &quorix_query::KnnRewriteContext {
                        segments: &readers,
                        sec,
                        analyzers: &analyzers,
                        cancel: &cancel,
                        breakers: Some(&breakers),
                        keep_explain_meta: true,
                        index_ef_search: None,
                    },
                )? {
                    rewritten = knn_resolved;
                }
                owned_rewritten = rewritten;
                &owned_rewritten
            };
            let defs = extract_inner_hit_defs(source_query)?;
            let run = Run {
                engine: self,
                scope,
                sec,
                analyzers: &analyzers,
                index,
                mapping: &mapping,
                max_clause_count,
                parsed: RefCell::default(),
                prepared: RefCell::default(),
                joined: RefCell::default(),
                plans: RefCell::default(),
            };
            for (pos, segment, doc) in group {
                let owner = Owner {
                    id: result.response.hits[pos].id.clone(),
                    segment,
                    doc,
                };
                let groups = run.groups(&defs, &owner)?;
                if groups.is_empty() {
                    continue;
                }
                if result.hit_extras.len() <= pos {
                    result.hit_extras.resize_with(pos + 1, || None);
                }
                result.hit_extras[pos]
                    .get_or_insert_with(Map::new)
                    .insert("inner_hits".to_owned(), Value::Object(groups));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_identity_nests_the_levels() {
        let levels = vec!["comments".to_owned(), "replies".to_owned()];
        let identity = nested_identity(&levels, &[2, 5]);
        assert_eq!(
            identity,
            serde_json::json!({
                "field": "comments",
                "offset": 2,
                "_nested": {"field": "replies", "offset": 5}
            })
        );
        assert_eq!(
            nested_identity(&["comments".to_owned()], &[1]),
            serde_json::json!({"field": "comments", "offset": 1})
        );
    }

    #[test]
    fn inner_hits_body_rejects_unknown_fields_and_negative_size() {
        let err = parse_inner_hits_body(r#"{"bogus": 1}"#, 1024).unwrap_err();
        assert!(
            err.to_string()
                .contains("[inner_hits] unknown field [bogus]")
        );
        assert!(parse_inner_hits_body(r#"{"size": -1}"#, 1024).is_err());
        let parsed = parse_inner_hits_body(r#"{"sort": [{"n": {"mode": "SUM"}}]}"#, 1024).unwrap();
        assert_eq!(parsed.request.size, 3);
        assert_eq!(parsed.request.sort[0].mode, quorix_search::SortMode::Sum);
    }
}
