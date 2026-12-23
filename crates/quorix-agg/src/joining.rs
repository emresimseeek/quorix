//! Joining bucket aggregations: `nested`, `reverse_nested`, `children`, and `parent`.
//!
//! All operators enforce fail-closed `&SecurityContext` scoping via `effective_live_docs(sec)`
//! for both parent and child documents, reserve memory through [`AggMemoryTracker`], and support
//! recursive sub-aggregations.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use quorix_common::{BitsetView, EffectiveLiveDocs, QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, NO_MORE_DOCS, SegmentReader};
use quorix_query::{MICRO_BATCH_DOCS, SelectionMask};

use crate::ast::{
    AggTree, ChildrenAggSpec, NestedAggSpec, ParentAggSpec, ReverseNestedSpec, SingleBucketResult,
};
use crate::geo_buckets::run_doc_list_sub_aggs;
use crate::traits::{AggContext, AggMemoryTracker};

fn agg_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::AggregationExecution {
        reason: reason.into(),
    }
}

fn resolve_join_field(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> Option<(String, quorix_common::FieldId)> {
    let mut names = segment.scoped_field_names(sec);
    names.sort();
    for name in &names {
        if let Some(fid) = segment.field_id_by_name(name, sec)
            && let Some(info) = segment.field_info(fid, sec)
            && info.field_type == "join"
        {
            return Some((name.clone(), fid));
        }
    }
    for candidate in ["_join", "join_field", "my_join_field", "join"] {
        if let Some(fid) = segment.field_id_by_name(candidate, sec) {
            return Some((candidate.to_owned(), fid));
        }
    }
    None
}

/// Relation and link values of the documents of one segment.
struct JoinDocs {
    relation: HashMap<u32, String>,
    /// `(parent relation, id)` of the link fields of a document.
    links: HashMap<u32, Vec<(String, String)>>,
}

impl JoinDocs {
    /// The relation that `child` documents hang under.
    fn parent_relation_of(&self, child: &str) -> Option<&str> {
        self.relation
            .iter()
            .filter(|(_, r)| r.as_str() == child)
            .find_map(|(doc, _)| {
                self.links
                    .get(doc)?
                    .iter()
                    .find(|(owner, _)| owner != child)
                    .map(|(owner, _)| owner.as_str())
            })
    }

    fn link_id(&self, doc: u32, owner: &str) -> Option<&str> {
        self.links
            .get(&doc)?
            .iter()
            .find(|(o, _)| o == owner)
            .map(|(_, id)| id.as_str())
    }
}

/// First keyword of every live document that has one in the field `fid`.
fn read_keyword_column(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    fid: quorix_common::FieldId,
) -> QuorixResult<HashMap<u32, String>> {
    let live = segment.effective_live_docs(sec);
    let max_doc = live.max_doc();
    let mut values = HashMap::new();
    if let Some(dv) = segment.doc_values(fid, sec)
        && dv.column_kind() == ColumnKind::SortedKeyword
    {
        let mut doc = 0_u32;
        while doc < max_doc {
            if live.is_live(doc) {
                let terms = dv
                    .doc_terms(doc)
                    .map_err(|e| agg_err(format!("failed to read join field doc values: {e}")))?;
                if let Some(first) = terms.into_iter().next()
                    && let Ok(text) = String::from_utf8(first)
                    && !text.is_empty()
                {
                    values.insert(doc, text);
                }
            }
            let Some(next) = doc.checked_add(1) else {
                break;
            };
            doc = next;
        }
        return Ok(values);
    }
    if let (Some(dict), Some(postings)) = (segment.term_dict(fid, sec), segment.postings(fid, sec))
    {
        let mut iter = dict.iter_all();
        while let Some((term, meta)) = iter.next_ref()? {
            let Ok(text) = std::str::from_utf8(term) else {
                continue;
            };
            let text = text.to_owned();
            let mut cursor = postings
                .open_cursor_from_term_meta(&meta)
                .map_err(|e| agg_err(format!("failed to open join term cursor: {e}")))?;
            loop {
                let doc = cursor.next_doc();
                if doc == NO_MORE_DOCS {
                    break;
                }
                if live.is_live(doc) {
                    values.entry(doc).or_insert_with(|| text.clone());
                }
            }
        }
    }
    Ok(values)
}

/// The join documents of `segment`; `None` when it has no join field.
fn load_join_docs(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> QuorixResult<Option<JoinDocs>> {
    let Some((name, fid)) = resolve_join_field(segment, sec) else {
        return Ok(None);
    };
    let relation = read_keyword_column(segment, sec, fid)?;
    let prefix = format!("{name}#");
    let mut link_names: Vec<String> = segment
        .scoped_field_names(sec)
        .into_iter()
        .filter(|n| n.starts_with(&prefix))
        .collect();
    link_names.sort();
    let mut links: HashMap<u32, Vec<(String, String)>> = HashMap::new();
    for link in &link_names {
        let Some(link_fid) = segment.field_id_by_name(link, sec) else {
            continue;
        };
        let owner = &link[prefix.len()..];
        for (doc, id) in read_keyword_column(segment, sec, link_fid)? {
            links.entry(doc).or_default().push((owner.to_owned(), id));
        }
    }
    Ok(Some(JoinDocs { relation, links }))
}

fn collect_selected_docs<F>(
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    fill_mask: &mut F,
    tracker: &mut AggMemoryTracker<'_>,
) -> QuorixResult<Vec<Vec<u32>>>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let mut per_seg = Vec::with_capacity(segments.len());
    let mut mask = SelectionMask::new_empty();
    for (seg_idx, segment) in segments.iter().enumerate() {
        let live = segment.effective_live_docs(sec);
        let max_doc = live.max_doc();
        let mut docs = Vec::new();
        let mut base_doc = 0_u32;
        let mut reserved_docs = 0usize;
        while base_doc < max_doc {
            mask.clear_all();
            fill_mask(seg_idx, base_doc, &mut mask);
            let remaining = (max_doc - base_doc) as usize;
            if remaining < MICRO_BATCH_DOCS {
                mask.mask_tail(remaining);
            }
            let words = *mask.as_words();
            for (w_idx, mut word) in words.into_iter().enumerate() {
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    word &= word - 1;
                    let doc_id = base_doc + (w_idx * 64 + bit) as u32;
                    if live.is_live(doc_id) {
                        docs.push(doc_id);
                        if docs.len().saturating_sub(reserved_docs) >= 64 {
                            let delta = (docs.len() - reserved_docs) as u64;
                            tracker.reserve(delta.saturating_mul(16))?;
                            reserved_docs = docs.len();
                        }
                    }
                }
            }
            let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base_doc = next;
        }
        if reserved_docs < docs.len() {
            let delta = (docs.len() - reserved_docs) as u64;
            tracker.reserve(delta.saturating_mul(16))?;
        } else if docs.is_empty() {
            tracker.reserve(16)?;
        }
        per_seg.push(docs);
    }
    Ok(per_seg)
}

fn reserve_docs(tracker: &mut AggMemoryTracker<'_>, count: usize) -> QuorixResult<()> {
    tracker.reserve((count as u64).saturating_mul(16).saturating_add(16))
}

/// The live documents of nesting depth `level + 1` below `parent`, a document of depth `level`
/// or less. `on_path` keeps those of one nested path when the segment records it.
fn nested_children_for_parent(
    bj: &quorix_index::ScopedBlockJoin<'_>,
    live: EffectiveLiveDocs<'_>,
    level: usize,
    parent: u32,
    on_path: Option<&quorix_common::FixedBitset>,
) -> Vec<u32> {
    let levels = bj.level_count();
    let Some(own) =
        (0..levels).find(|&k| bj.parent_bitset(k).is_some_and(|pb| pb.is_parent(parent)))
    else {
        return Vec::new();
    };
    let Some(range) = bj.child_range(own, parent) else {
        return Vec::new();
    };
    let at_level = bj.parent_bitset(level);
    let below = bj.parent_bitset(level + 1);
    range
        .filter(|&d| {
            live.is_live(d)
                && at_level.as_ref().is_none_or(|pb| !pb.is_parent(d))
                && below.as_ref().is_none_or(|pb| pb.is_parent(d))
                && on_path.is_none_or(|p| p.contains(d))
        })
        .collect()
}

/// Executes a `nested` single-bucket aggregation.
pub fn execute_nested_agg<F>(
    spec: &NestedAggSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<SingleBucketResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let selected = collect_selected_docs(segments, sec, fill_mask, tracker)?;
    let level = spec.path.split('.').count().saturating_sub(1);
    let mut per_seg = vec![Vec::new(); segments.len()];
    let mut doc_count = 0_u64;

    for (seg_idx, segment) in segments.iter().enumerate() {
        let Some(bj) = segment.block_join(sec) else {
            continue;
        };
        if level >= bj.level_count() {
            continue;
        }
        let live = bj.effective_live_docs();
        let Some(parent_bits) = bj.parent_bitset(level) else {
            continue;
        };
        let on_path = quorix_query::nested_path_bitset(segment.as_ref(), sec, &spec.path)?;
        let mut docs = Vec::new();
        for &doc in &selected[seg_idx] {
            if !parent_bits.is_parent(doc) {
                continue;
            }
            docs.extend(nested_children_for_parent(
                &bj,
                live,
                level,
                doc,
                on_path.as_ref(),
            ));
        }
        docs.sort_unstable();
        docs.dedup();
        reserve_docs(tracker, docs.len())?;
        doc_count = doc_count.saturating_add(docs.len() as u64);
        per_seg[seg_idx] = docs;
    }

    let sub_res = if !sub_aggs.is_empty() && doc_count > 0 {
        run_doc_list_sub_aggs(
            sub_aggs,
            segments,
            sec,
            ctx.with_nested_path(Some(spec.path.as_str())),
            &per_seg,
        )?
    } else {
        BTreeMap::new()
    };
    Ok(SingleBucketResult {
        doc_count,
        sub_aggs: sub_res,
    })
}

/// Executes a `reverse_nested` single-bucket aggregation.
pub fn execute_reverse_nested_agg<F>(
    spec: &ReverseNestedSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<SingleBucketResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let selected = collect_selected_docs(segments, sec, fill_mask, tracker)?;
    let path_depth = spec.path.as_deref().map(|p| p.split('.').count());
    let mut per_seg = vec![Vec::new(); segments.len()];
    let mut doc_count = 0_u64;

    for (seg_idx, segment) in segments.iter().enumerate() {
        let Some(bj) = segment.block_join(sec) else {
            continue;
        };
        let level = match path_depth {
            None => 0,
            Some(depth) => depth.min(bj.level_count().saturating_sub(1)),
        };
        let live = bj.effective_live_docs();
        let Some(parent_bits) = bj.parent_bitset(level) else {
            continue;
        };
        let mut parents = Vec::new();
        for &doc in &selected[seg_idx] {
            if let Some(parent) = parent_bits.next_set_bit(doc)
                && live.is_live(parent)
            {
                parents.push(parent);
            }
        }
        parents.sort_unstable();
        parents.dedup();
        reserve_docs(tracker, parents.len())?;
        doc_count = doc_count.saturating_add(parents.len() as u64);
        per_seg[seg_idx] = parents;
    }

    let sub_res = if !sub_aggs.is_empty() && doc_count > 0 {
        run_doc_list_sub_aggs(
            sub_aggs,
            segments,
            sec,
            ctx.with_nested_path(None),
            &per_seg,
        )?
    } else {
        BTreeMap::new()
    };
    Ok(SingleBucketResult {
        doc_count,
        sub_aggs: sub_res,
    })
}

fn load_all(
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
) -> QuorixResult<Vec<Option<JoinDocs>>> {
    segments
        .iter()
        .map(|segment| load_join_docs(segment.as_ref(), sec))
        .collect()
}

fn sub_result(
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    per_seg: &[Vec<u32>],
    doc_count: u64,
) -> QuorixResult<SingleBucketResult> {
    let sub_res = if !sub_aggs.is_empty() && doc_count > 0 {
        run_doc_list_sub_aggs(sub_aggs, segments, sec, ctx, per_seg)?
    } else {
        BTreeMap::new()
    };
    Ok(SingleBucketResult {
        doc_count,
        sub_aggs: sub_res,
    })
}

/// Joins across all segments: the ids that the `from` documents (relation `from_relation`, link
/// field of `link_owner`) carry, and the documents of `to_relation` that carry one of them.
#[allow(clippy::too_many_arguments)]
fn join_documents(
    states: &[Option<JoinDocs>],
    selected: &[Vec<u32>],
    from_relation: &str,
    to_relation: &str,
    link_owner: &str,
    reserve: &mut dyn FnMut(usize) -> QuorixResult<()>,
) -> QuorixResult<(Vec<Vec<u32>>, u64)> {
    let mut ids: HashSet<&str> = HashSet::new();
    for (state, docs) in states.iter().zip(selected) {
        let Some(state) = state else { continue };
        for &doc in docs {
            if state.relation.get(&doc).is_some_and(|r| r == from_relation)
                && let Some(id) = state.link_id(doc, link_owner)
            {
                ids.insert(id);
            }
        }
    }
    let mut per_seg = vec![Vec::new(); states.len()];
    let mut total = 0_u64;
    for (seg_idx, state) in states.iter().enumerate() {
        let Some(state) = state else { continue };
        let mut out: Vec<u32> = state
            .relation
            .iter()
            .filter(|(doc, r)| {
                r.as_str() == to_relation
                    && state
                        .link_id(**doc, link_owner)
                        .is_some_and(|id| ids.contains(id))
            })
            .map(|(doc, _)| *doc)
            .collect();
        out.sort_unstable();
        reserve(out.len())?;
        total = total.saturating_add(out.len() as u64);
        per_seg[seg_idx] = out;
    }
    Ok((per_seg, total))
}

/// Executes a `children` single-bucket aggregation: the child documents of `type` that hang
/// under the selected parent documents.
pub fn execute_children_agg<F>(
    spec: &ChildrenAggSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<SingleBucketResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let selected = collect_selected_docs(segments, sec, fill_mask, tracker)?;
    let states = load_all(segments, sec)?;
    let Some(parent) = states
        .iter()
        .flatten()
        .find_map(|st| st.parent_relation_of(&spec.type_name))
        .map(str::to_owned)
    else {
        return sub_result(
            sub_aggs,
            segments,
            sec,
            ctx,
            &vec![Vec::new(); segments.len()],
            0,
        );
    };
    let (per_seg, doc_count) = join_documents(
        &states,
        &selected,
        &parent,
        &spec.type_name,
        &parent,
        &mut |n| reserve_docs(tracker, n),
    )?;
    sub_result(sub_aggs, segments, sec, ctx, &per_seg, doc_count)
}

/// Executes a `parent` single-bucket aggregation: the parent documents of the selected
/// documents of the child relation `type`.
pub fn execute_parent_agg<F>(
    spec: &ParentAggSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<SingleBucketResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let selected = collect_selected_docs(segments, sec, fill_mask, tracker)?;
    let states = load_all(segments, sec)?;
    let Some(parent) = states
        .iter()
        .flatten()
        .find_map(|st| st.parent_relation_of(&spec.type_name))
        .map(str::to_owned)
    else {
        return sub_result(
            sub_aggs,
            segments,
            sec,
            ctx,
            &vec![Vec::new(); segments.len()],
            0,
        );
    };
    let (per_seg, doc_count) = join_documents(
        &states,
        &selected,
        &spec.type_name,
        &parent,
        &parent,
        &mut |n| reserve_docs(tracker, n),
    )?;
    sub_result(sub_aggs, segments, sec, ctx, &per_seg, doc_count)
}
