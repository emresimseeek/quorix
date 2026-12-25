//! Limits searches and reads to what the roles of the user show.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::metadata::{FieldMapping, FieldType, IndexMapping, IndexMetadata};
use quorix_common::{DlsFilter, FixedBitset, QuorixResult, SecurityContext};
use quorix_index::{QsegSegmentReader, ResolvedTarget, SegmentReader};
use quorix_query::{MatchAllQuery, Query};
use quorix_search::RestrictedSegment;

use crate::access::SEARCH;
use crate::engine::{
    DocSnapshot, SearchScope, SingleNodeEngine, TargetSnapshot, block_on_ready,
    rewrite_query_for_index,
};

impl SingleNodeEngine {
    /// Drops the indices that the user may not search when `do_not_fail_on_forbidden` allows it;
    /// otherwise a forbidden index fails the search.
    pub(crate) fn searchable_targets(
        &self,
        mut resolved: ResolvedTarget,
        sec: &SecurityContext,
    ) -> QuorixResult<ResolvedTarget> {
        if sec.access.is_none() {
            return Ok(resolved);
        }
        let allowed: Vec<bool> = resolved
            .indices
            .iter()
            .map(|index| self.may_search(sec, index))
            .collect();
        if allowed.iter().all(|&allowed| allowed) {
            return Ok(resolved);
        }
        if !allowed.contains(&true) || !self.skips_forbidden_indices() || resolved.has_any_filter()
        {
            return Err(sec.missing_permission(SEARCH));
        }
        let mut allowed = allowed.into_iter();
        resolved.indices.retain(|_| allowed.next() == Some(true));
        Ok(resolved)
    }

    /// Whether the user may search `index`.
    pub(crate) fn may_search(&self, sec: &SecurityContext, index: &str) -> bool {
        if sec.access.is_none() {
            return true;
        }
        let names = self.access_names(index);
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        sec.allows_index(SEARCH, &names)
    }

    /// `scope` as the user of `sec` may see it, and the context to search it with. Fails when the
    /// user may not search one of its indices.
    ///
    /// Contexts that stay open (scroll, point in time) keep the scope without the rules, so that
    /// every page is limited by the current roles.
    pub(crate) fn scope_for_user(
        &self,
        scope: Arc<SearchScope>,
        sec: &SecurityContext,
    ) -> QuorixResult<(Arc<SearchScope>, SecurityContext)> {
        if sec.access.is_some()
            && let Some(_forbidden) = scope.indices.iter().find(|i| !self.may_search(sec, i))
        {
            return Err(sec.missing_permission(SEARCH));
        }
        let (scope, sec) = self.limit_scope(scope, sec)?;
        Ok((self.with_derived_overlays(scope, &BTreeMap::new()), sec))
    }

    /// Binds the segments of `scope` to the rules that the roles of the user set for their index.
    pub(crate) fn limit_scope(
        &self,
        scope: Arc<SearchScope>,
        sec: &SecurityContext,
    ) -> QuorixResult<(Arc<SearchScope>, SecurityContext)> {
        if sec.access.is_none() {
            return Ok((scope, sec.clone()));
        }
        let rules: Vec<Arc<SecurityContext>> = scope
            .indices
            .iter()
            .map(|index| Arc::new(self.index_security(sec, index).into_owned()))
            .collect();
        if rules.iter().all(|rules| rules.hides_nothing()) {
            return Ok((scope, sec.without_rules()));
        }
        let allowed = self.allowed_docs(&scope, &rules)?;
        let raw = scope.snapshot.as_ref();
        let mut segments: Vec<Arc<dyn SegmentReader>> = Vec::with_capacity(raw.readers.len());
        for ((reader, &owner), allowed) in raw.readers.iter().zip(&raw.owners).zip(allowed) {
            segments.push(Arc::new(RestrictedSegment::new(
                reader,
                Arc::clone(&rules[owner]),
                allowed,
            )));
        }
        let snapshot = TargetSnapshot {
            segments,
            rules,
            ..raw.clone()
        };
        let limited = SearchScope {
            resolved: scope.resolved.clone(),
            snapshot: Arc::new(snapshot),
            request_derived: Arc::clone(&scope.request_derived),
            stats_groups: scope.stats_groups.clone(),
            counted: scope.counted.clone(),
            shard_bases: scope.shard_bases.clone(),
            slice_shards: scope.slice_shards.clone(),
        };
        Ok((Arc::new(limited), sec.enforced_by_segments()))
    }

    /// The documents of every segment that the document rules allow; `None` for a segment of an
    /// index without such a rule.
    fn allowed_docs(
        &self,
        scope: &SearchScope,
        rules: &[Arc<SecurityContext>],
    ) -> QuorixResult<Vec<Option<Arc<FixedBitset>>>> {
        let raw = scope.snapshot.as_ref();
        if rules.iter().all(|rules| rules.dls.is_unrestricted()) {
            return Ok(vec![None; raw.readers.len()]);
        }
        let mut queries = Vec::with_capacity(rules.len());
        for (rules, shard) in rules.iter().zip(&raw.shards) {
            queries.push(match &rules.dls {
                DlsFilter::Unrestricted => Query::MatchAll(MatchAllQuery { boost: 1.0 }),
                DlsFilter::Predicate { raw_query_json, .. } => rewrite_query_for_index(
                    &quorix_query::parse_query_dsl(raw_query_json)?,
                    &shard.mapping_snapshot.load(),
                )?,
            });
        }
        // The rule itself may use fields that the user cannot see.
        let internal = SecurityContext::unrestricted();
        let (matches, _) = self.evaluate_filter_docs_per_segment(
            &raw.segments,
            &raw.del_gens,
            &raw.owners,
            &queries,
            &self.analyzers_for_targets(&scope.indices),
            &internal,
            false,
        )?;
        Ok(matches
            .iter()
            .zip(raw.readers.iter().zip(&raw.owners))
            .map(|(matches, (reader, &owner))| {
                if rules[owner].dls.is_unrestricted() {
                    return None;
                }
                let max_doc = reader.effective_live_docs(&internal).max_doc();
                Some(with_nested_docs(reader, matches.to_bitset(max_doc)))
            })
            .collect())
    }

    /// The mapping of `index` without the fields that the user cannot see.
    pub(crate) fn visible_mapping<'a>(
        &self,
        sec: &SecurityContext,
        index: &'a IndexMetadata,
    ) -> Cow<'a, IndexMapping> {
        let sec = self.index_security(sec, &index.name);
        if sec.access.is_none() || !sec.has_fls() {
            return Cow::Borrowed(&index.mapping);
        }
        let mut mapping = IndexMapping::clone(&index.mapping);
        retain_visible("", &mut mapping.fields, &sec);
        Cow::Owned(mapping)
    }

    /// Reads a document of an index for which the user has document, field or masking rules.
    pub(crate) fn get_limited_doc(
        &self,
        index: &str,
        id: &str,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<DocSnapshot>> {
        self.get_limited_doc_with_routing(index, id, None, sec)
    }

    /// Like [`Self::get_limited_doc`], restricting split indices to the routed shard unit.
    pub(crate) fn get_limited_doc_with_routing(
        &self,
        index: &str,
        id: &str,
        routing: Option<&str>,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<DocSnapshot>> {
        let mut resolved = ResolvedTarget {
            indices: vec![index.to_owned()],
            ..ResolvedTarget::default()
        };
        let shard = self.shard_for_doc(index, id, routing)?;
        let meta = Self::lock(&shard).metadata.clone();
        if self.unit_count_for(&meta) > 1 {
            resolved.index_shards.insert(
                shard.name.clone(),
                std::collections::BTreeSet::from([shard.key.shard]),
            );
        }
        let scope = Arc::new(self.open_search_scope(resolved)?);
        let (scope, sec) = self.limit_scope(scope, sec)?;
        for segment in scope.snapshot.segments.iter().rev() {
            let Some(entry) = segment.id_primary_index(&sec).lookup(id) else {
                continue;
            };
            let ids = [entry.doc_id];
            let sources = block_on_ready(segment.fetch_stored_sources(&ids, &sec))?;
            if let Some(source) = sources.into_iter().next().flatten() {
                return Ok(Some(DocSnapshot {
                    index: index.to_owned(),
                    id: id.to_owned(),
                    version: entry.version,
                    seq_no: entry.seq_no.as_i64(),
                    primary_term: entry.primary_term.as_u64(),
                    source,
                    routing: crate::join_field::routing_of(segment.as_ref(), entry.doc_id, &sec),
                }));
            }
        }
        Ok(None)
    }
}

/// Adds the nested documents of every document in `docs`: a document rule selects whole documents.
fn with_nested_docs(segment: &QsegSegmentReader, docs: Arc<FixedBitset>) -> Arc<FixedBitset> {
    let internal = SecurityContext::unrestricted();
    let Some(blocks) = segment.block_join(&internal) else {
        return docs;
    };
    let mut all = docs.as_ref().clone();
    docs.for_each_set_bit(|doc| {
        for child in blocks.child_range(0, doc).into_iter().flatten() {
            all.set(child);
        }
    });
    Arc::new(all)
}

/// Removes hidden fields. An object stays when one of its fields is visible.
fn retain_visible(
    parent: &str,
    fields: &mut BTreeMap<String, FieldMapping>,
    sec: &SecurityContext,
) {
    fields.retain(|name, field| {
        let path = if parent.is_empty() {
            name.clone()
        } else {
            format!("{parent}.{name}")
        };
        let had_fields = !field.sub_fields.is_empty();
        retain_visible(&path, &mut field.sub_fields, sec);
        let is_object = matches!(field.field_type, FieldType::Object | FieldType::Nested);
        if is_object && had_fields {
            !field.sub_fields.is_empty()
        } else {
            sec.is_field_allowed(&path)
        }
    });
}
