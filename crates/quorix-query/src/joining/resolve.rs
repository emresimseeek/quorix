//! Joins across the segments of one index: the parents of a `has_child` query and the children of
//! a `has_parent` query often sit in other segments than the documents they match.

use std::collections::HashMap;
use std::sync::Arc;

use super::*;
use crate::dsl::ResolvedJoin;

/// The segments of each index among `segments`, as positions in `segments`; an index is told by
/// the number its readers carry.
fn index_groups(segments: &[&dyn SegmentReader]) -> Vec<Vec<usize>> {
    let mut groups: Vec<(u64, Vec<usize>)> = Vec::new();
    for (pos, segment) in segments.iter().enumerate() {
        let token = segment.index_token();
        match groups.iter_mut().find(|(t, _)| *t == token) {
            Some((_, members)) => members.push(pos),
            None => groups.push((token, vec![pos])),
        }
    }
    groups.into_iter().map(|(_, members)| members).collect()
}

/// The key of a segment in [`ResolvedJoin::per_segment`]. A copied index can hold segments with the
/// ids of the original.
fn segment_key(segment: &dyn SegmentReader) -> (u64, quorix_common::SegmentUlid) {
    (segment.index_token(), segment.segment_ulid())
}

/// `true` when a segment of `group` holds a join field.
fn has_join_data(segments: &[&dyn SegmentReader], group: &[usize], sec: &SecurityContext) -> bool {
    group
        .iter()
        .any(|&pos| resolve_join_field(segments[pos], sec).is_some())
}

/// The matches of `query` in each segment of `group` (by position in the group), scored with the
/// statistics of the whole group as the index does.
fn eval_group(
    query: &Query,
    segments: &[&dyn SegmentReader],
    group: &[usize],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
) -> QuorixResult<Vec<Vec<(u32, f32)>>> {
    let readers: Vec<&dyn SegmentReader> = group.iter().map(|&pos| segments[pos]).collect();
    let res = crate::exec::execute_query_on_shard(
        query,
        &readers,
        sec,
        analyzers,
        QueryExecOptions {
            bm25,
            enable_cbo: true,
            knn_checked: false,
        },
    )?;
    let mut out = vec![Vec::new(); group.len()];
    for hit in res.hits {
        if let Some(docs) = out.get_mut(hit.segment_index) {
            docs.push((hit.doc_id, hit.score));
        }
    }
    Ok(out)
}

/// A document of one segment of a group.
pub(crate) type DocRef = (usize, u32);

/// A parent that the children of a `has_child` query lead to.
pub(crate) struct ParentMatch {
    pub parent: DocRef,
    /// The matching children with their scores.
    pub children: Vec<(DocRef, f32)>,
}

/// The parents of `q` among the segments `group` of one index, each with its matching children.
/// `None` when no segment has a join field.
pub(crate) fn has_child_across(
    q: &HasChildQuery,
    segments: &[&dyn SegmentReader],
    group: &[usize],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
) -> QuorixResult<Option<Vec<ParentMatch>>> {
    let states: Vec<SegmentJoinState> = group
        .iter()
        .map(|&pos| load_join_state(segments[pos], sec, None))
        .collect::<QuorixResult<_>>()?;
    if states.iter().all(|s| s.join_field.is_none()) {
        return Ok(None);
    }
    // Parent id -> relation of the parent that the children name, and the children.
    type Children = (Option<String>, Vec<(DocRef, f32)>);
    let mut by_parent: HashMap<String, Children> = HashMap::new();
    let matched = eval_group(&q.query, segments, group, sec, analyzers, bm25)?;
    for (gi, &pos) in group.iter().enumerate() {
        let segment = segments[pos];
        let live = segment.effective_live_docs(sec);
        for &(child_doc, score) in &matched[gi] {
            if !live.is_live(child_doc) {
                continue;
            }
            let Some(raw) = states[gi].values.get(&child_doc) else {
                continue;
            };
            let Some(JoinFieldValue::Child {
                relation,
                parent_id,
            }) = parse_join_field_value(raw)
            else {
                continue;
            };
            if relation != q.type_name {
                continue;
            }
            let entry = by_parent.entry(parent_id.to_owned()).or_insert_with(|| {
                (
                    states[gi].parent_relation.get(&child_doc).cloned(),
                    Vec::new(),
                )
            });
            entry.1.push(((gi, child_doc), score));
        }
    }
    let mut out = Vec::new();
    for (parent_id, (parent_relation, mut children)) in by_parent {
        let found = group.iter().enumerate().find_map(|(gi, &pos)| {
            let segment = segments[pos];
            let doc = id_lookup(segment, sec, &parent_id)?;
            (segment.effective_live_docs(sec).is_live(doc)
                && is_relation_of(&states[gi], doc, parent_relation.as_ref()))
            .then_some((gi, doc))
        });
        let Some(parent) = found else {
            continue;
        };
        children.sort_by_key(|(doc, _)| *doc);
        let count = children.len();
        if count < q.min_children as usize || q.max_children.is_some_and(|max| count > max as usize)
        {
            continue;
        }
        out.push(ParentMatch { parent, children });
    }
    out.sort_by_key(|m| m.parent);
    Ok(Some(out))
}

/// A child of a `has_parent` query, the parent it leads to and the score of that parent.
pub(crate) struct ChildMatch {
    pub child: DocRef,
    pub parent: DocRef,
    pub parent_score: f32,
}

/// The children of `q` among the segments `group` of one index. `None` when no segment has a
/// join field or a matching parent cannot be named.
pub(crate) fn has_parent_across(
    q: &HasParentQuery,
    segments: &[&dyn SegmentReader],
    group: &[usize],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
) -> QuorixResult<Option<Vec<ChildMatch>>> {
    let states: Vec<SegmentJoinState> = group
        .iter()
        .map(|&pos| load_join_state(segments[pos], sec, None))
        .collect::<QuorixResult<_>>()?;
    if states.iter().all(|s| s.join_field.is_none()) {
        return Ok(None);
    }
    let mut matched: HashMap<String, (DocRef, f32)> = HashMap::new();
    let inner_matches = eval_group(&q.query, segments, group, sec, analyzers, bm25)?;
    for (gi, &pos) in group.iter().enumerate() {
        let segment = segments[pos];
        let live = segment.effective_live_docs(sec);
        for &(doc, score) in &inner_matches[gi] {
            if !live.is_live(doc) {
                continue;
            }
            let Some(raw) = states[gi].values.get(&doc) else {
                continue;
            };
            if relation_of(raw) != q.parent_type {
                continue;
            }
            let Some(id) = segment.primary_id_for_doc(doc, sec) else {
                return Ok(None);
            };
            matched.insert(id.to_owned(), ((gi, doc), score));
        }
    }
    let mut out = Vec::new();
    if matched.is_empty() {
        return Ok(Some(out));
    }
    for (gi, state) in states.iter().enumerate() {
        let live = segments[group[gi]].effective_live_docs(sec);
        for (&child_doc, raw) in &state.values {
            if !live.is_live(child_doc) {
                continue;
            }
            let Some(JoinFieldValue::Child { parent_id, .. }) = parse_join_field_value(raw) else {
                continue;
            };
            if state
                .parent_relation
                .get(&child_doc)
                .is_some_and(|r| *r != q.parent_type)
            {
                continue;
            }
            if let Some(&(parent, parent_score)) = matched.get(parent_id) {
                out.push(ChildMatch {
                    child: (gi, child_doc),
                    parent,
                    parent_score,
                });
            }
        }
    }
    out.sort_by_key(|m| m.child);
    Ok(Some(out))
}

/// Sets `resolved` of a `has_child` query to its matches over the segments of `segments`.
pub(crate) fn resolve_has_child(
    q: &mut HasChildQuery,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
) -> QuorixResult<()> {
    if q.resolved.is_some() {
        return Ok(());
    }
    let mut resolved = ResolvedJoin::default();
    // An index without join documents has no matches and must not keep the others from theirs.
    let mut found = false;
    for group in index_groups(segments) {
        let Some(matches) = has_child_across(q, segments, &group, sec, analyzers, bm25)? else {
            if has_join_data(segments, &group, sec) {
                return Ok(());
            }
            continue;
        };
        found = true;
        for m in matches {
            let scores: Vec<(u32, f32)> = m.children.iter().map(|((_, d), s)| (*d, *s)).collect();
            let score = if matches!(q.score_mode, NestedScoreMode::None) {
                1.0
            } else {
                aggregate_child_scores(q.score_mode, &scores)
            };
            resolved
                .per_segment
                .entry(segment_key(segments[group[m.parent.0]]))
                .or_default()
                .push((m.parent.1, score));
        }
    }
    if found {
        q.resolved = Some(Arc::new(resolved));
    }
    Ok(())
}

/// Sets `resolved` of a `has_parent` query to its matches over the segments of `segments`.
pub(crate) fn resolve_has_parent(
    q: &mut HasParentQuery,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
) -> QuorixResult<()> {
    if q.resolved.is_some() {
        return Ok(());
    }
    let mut resolved = ResolvedJoin::default();
    // An index without join documents has no matches and must not keep the others from theirs.
    let mut found = false;
    for group in index_groups(segments) {
        let Some(matches) = has_parent_across(q, segments, &group, sec, analyzers, bm25)? else {
            if has_join_data(segments, &group, sec) {
                return Ok(());
            }
            continue;
        };
        found = true;
        for m in matches {
            resolved
                .per_segment
                .entry(segment_key(segments[group[m.child.0]]))
                .or_default()
                .push((m.child.1, m.parent_score));
        }
    }
    if found {
        q.resolved = Some(Arc::new(resolved));
    }
    Ok(())
}

/// The documents of `resolved` that fall into the window `[base_doc, base_doc + 1024)`.
pub(crate) fn resolved_in_window<'a>(
    resolved: &'a ResolvedJoin,
    segment: &dyn SegmentReader,
    base_doc: u32,
) -> impl Iterator<Item = (u32, f32)> + 'a {
    let end = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);
    let docs = resolved
        .per_segment
        .get(&segment_key(segment))
        .map_or(&[][..], Vec::as_slice);
    docs.iter()
        .copied()
        .filter(move |(doc, _)| *doc >= base_doc && *doc < end)
}

type InnerCandidate = (usize, u32, f32);

/// The documents of one `has_child` or `has_parent` inner hits definition, by the hit they belong
/// to, over all segments of a search.
#[derive(Debug, Default)]
pub struct JoinInnerHits {
    by_hit: HashMap<(usize, u32), Vec<InnerCandidate>>,
}

impl JoinInnerHits {
    /// Evaluates `def` over `segments`; the positions it reports are positions in `segments`.
    ///
    /// # Errors
    /// Returns an error when a segment cannot be read.
    pub fn new(
        def: &InnerHitDef,
        segments: &[&dyn SegmentReader],
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        bm25: Bm25Params,
    ) -> QuorixResult<Self> {
        let mut out = Self::default();
        for group in index_groups(segments) {
            match &def.kind {
                InnerHitKind::HasChild { relation } => {
                    let q = HasChildQuery {
                        type_name: relation.clone(),
                        query: Box::new(def.query.clone()),
                        score_mode: NestedScoreMode::None,
                        min_children: 0,
                        max_children: None,
                        ignore_unmapped: true,
                        inner_hits: None,
                        boost: 1.0,
                        resolved: None,
                    };
                    let Some(matches) =
                        has_child_across(&q, segments, &group, sec, analyzers, bm25)?
                    else {
                        continue;
                    };
                    for m in matches {
                        let key = (group[m.parent.0], m.parent.1);
                        out.by_hit.insert(
                            key,
                            m.children
                                .into_iter()
                                .map(|((gi, doc), score)| (group[gi], doc, score))
                                .collect(),
                        );
                    }
                }
                InnerHitKind::HasParent { relation } => {
                    let q = HasParentQuery {
                        parent_type: relation.clone(),
                        query: Box::new(def.query.clone()),
                        score: false,
                        ignore_unmapped: true,
                        inner_hits: None,
                        boost: 1.0,
                        resolved: None,
                    };
                    let Some(matches) =
                        has_parent_across(&q, segments, &group, sec, analyzers, bm25)?
                    else {
                        continue;
                    };
                    for m in matches {
                        out.by_hit
                            .entry((group[m.child.0], m.child.1))
                            .or_default()
                            .push((group[m.parent.0], m.parent.1, m.parent_score));
                    }
                }
                InnerHitKind::Nested { .. } => {}
            }
        }
        Ok(out)
    }

    /// The inner documents of the hit `doc` of segment `segment`, as
    /// `(segment, doc, score)`.
    #[must_use]
    pub fn candidates(&self, segment: usize, doc: u32) -> &[(usize, u32, f32)] {
        self.by_hit.get(&(segment, doc)).map_or(&[], Vec::as_slice)
    }
}
