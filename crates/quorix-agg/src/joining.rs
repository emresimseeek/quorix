//! Joining bucket aggregations: `nested`, `reverse_nested`, `children`, and `parent`.
//!
//! All operators enforce fail-closed `&SecurityContext` scoping via `effective_live_docs(sec)`
//! for both parent and child documents, reserve memory through [`AggMemoryTracker`], and support
//! recursive sub-aggregations.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use quorix_common::{
    CircuitBreakerRegistry, EffectiveLiveDocs, QuorixError, QuorixResult, SecurityContext,
};
use quorix_index::{ColumnKind, NO_MORE_DOCS, SegmentReader};
use quorix_query::{MICRO_BATCH_DOCS, SelectionMask};

use crate::ast::{
    AggTree, ChildrenAggSpec, NestedAggSpec, ParentAggSpec, ReverseNestedSpec, SingleBucketResult,
};
use crate::geo_buckets::run_doc_list_sub_aggs;
use crate::traits::AggMemoryTracker;

const JOIN_RELATION_SEPARATOR: char = '#';

fn agg_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::AggregationExecution {
        reason: reason.into(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JoinValue<'a> {
    Parent(&'a str),
    Child {
        relation: &'a str,
        parent_id: &'a str,
    },
}

fn parse_join_value(value: &str) -> Option<JoinValue<'_>> {
    if value.is_empty() {
        return None;
    }
    if let Some((relation, parent_id)) = value.split_once(JOIN_RELATION_SEPARATOR) {
        if relation.is_empty() || parent_id.is_empty() {
            return None;
        }
        Some(JoinValue::Child {
            relation,
            parent_id,
        })
    } else {
        Some(JoinValue::Parent(value))
    }
}

struct SegmentJoinValues {
    join_field: Option<String>,
    values: HashMap<u32, String>,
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

fn load_join_values(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> QuorixResult<SegmentJoinValues> {
    let Some((name, fid)) = resolve_join_field(segment, sec) else {
        return Ok(SegmentJoinValues {
            join_field: None,
            values: HashMap::new(),
        });
    };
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
        return Ok(SegmentJoinValues {
            join_field: Some(name),
            values,
        });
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
    Ok(SegmentJoinValues {
        join_field: Some(name),
        values,
    })
}

fn id_lookup(segment: &dyn SegmentReader, sec: &SecurityContext, id: &str) -> Option<u32> {
    segment.id_primary_index(sec).lookup(id).map(|e| e.doc_id)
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

fn nested_children_for_parent(
    bj: &quorix_index::ScopedBlockJoin<'_>,
    live: EffectiveLiveDocs<'_>,
    level: usize,
    parent: u32,
) -> Vec<u32> {
    let Some(range) = bj.child_range(level, parent) else {
        return Vec::new();
    };
    let mut children: Vec<u32> = range.filter(|&child| live.is_live(child)).collect();
    // Exclude proper descendants of deeper nested parent boundaries so direct nested docs
    // remain at the requested path level (e.g. `a` excludes `a.b` children beneath `a` docs).
    for deeper_level in (level + 1)..bj.level_count() {
        let Some(deeper_bits) = bj.parent_bitset(deeper_level) else {
            continue;
        };
        let mut excluded: HashSet<u32> = HashSet::new();
        for &child in &children {
            if child != parent
                && deeper_bits.is_parent(child)
                && let Some(inner_range) = bj.child_range(deeper_level, child)
            {
                for d in inner_range {
                    if live.is_live(d) {
                        excluded.insert(d);
                    }
                }
            }
        }
        if !excluded.is_empty() {
            children.retain(|d| !excluded.contains(d));
        }
    }
    children
}

/// Executes a `nested` single-bucket aggregation.
pub fn execute_nested_agg<F>(
    spec: &NestedAggSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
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
        let mut docs = Vec::new();
        for &doc in &selected[seg_idx] {
            if !parent_bits.is_parent(doc) {
                continue;
            }
            docs.extend(nested_children_for_parent(&bj, live, level, doc));
        }
        docs.sort_unstable();
        docs.dedup();
        reserve_docs(tracker, docs.len())?;
        doc_count = doc_count.saturating_add(docs.len() as u64);
        per_seg[seg_idx] = docs;
    }

    let sub_res = if !sub_aggs.is_empty() && doc_count > 0 {
        run_doc_list_sub_aggs(sub_aggs, segments, sec, breaker, &per_seg)?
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
    breaker: Option<&CircuitBreakerRegistry>,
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
        run_doc_list_sub_aggs(sub_aggs, segments, sec, breaker, &per_seg)?
    } else {
        BTreeMap::new()
    };
    Ok(SingleBucketResult {
        doc_count,
        sub_aggs: sub_res,
    })
}

/// Executes a `children` single-bucket aggregation.
pub fn execute_children_agg<F>(
    spec: &ChildrenAggSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<SingleBucketResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let selected = collect_selected_docs(segments, sec, fill_mask, tracker)?;
    let mut per_seg = vec![Vec::new(); segments.len()];
    let mut doc_count = 0_u64;

    for (seg_idx, segment) in segments.iter().enumerate() {
        let join_state = load_join_values(segment.as_ref(), sec)?;
        let live = segment.effective_live_docs(sec);
        let selected_set: HashSet<u32> = selected[seg_idx].iter().copied().collect();
        let mut children = Vec::new();

        if join_state.join_field.is_some() {
            let bj = segment.block_join(sec);
            for (&child_doc, raw) in &join_state.values {
                if !live.is_live(child_doc) {
                    continue;
                }
                let Some(JoinValue::Child {
                    relation,
                    parent_id,
                }) = parse_join_value(raw)
                else {
                    continue;
                };
                if relation != spec.type_name {
                    continue;
                }
                let parent_doc = if let Some(seg_bj) = &bj
                    && let Some(pb) = seg_bj.parent_bitset(0)
                    && let Some(p) = pb.next_set_bit(child_doc)
                    && p != child_doc
                {
                    p
                } else if let Some(p) = id_lookup(segment.as_ref(), sec, parent_id) {
                    p
                } else {
                    continue;
                };
                if parent_doc != child_doc
                    && live.is_live(parent_doc)
                    && selected_set.contains(&parent_doc)
                {
                    children.push(child_doc);
                }
            }
        } else if let Some(bj) = segment.block_join(sec)
            && let Some(pb) = bj.parent_bitset(0)
        {
            let max_doc = live.max_doc();
            let mut doc = 0_u32;
            while doc < max_doc {
                if live.is_live(doc)
                    && let Some(parent) = pb.next_set_bit(doc)
                    && parent != doc
                    && live.is_live(parent)
                    && selected_set.contains(&parent)
                {
                    children.push(doc);
                }
                let Some(next) = doc.checked_add(1) else {
                    break;
                };
                doc = next;
            }
        }

        children.sort_unstable();
        children.dedup();
        reserve_docs(tracker, children.len())?;
        doc_count = doc_count.saturating_add(children.len() as u64);
        per_seg[seg_idx] = children;
    }

    let sub_res = if !sub_aggs.is_empty() && doc_count > 0 {
        run_doc_list_sub_aggs(sub_aggs, segments, sec, breaker, &per_seg)?
    } else {
        BTreeMap::new()
    };
    Ok(SingleBucketResult {
        doc_count,
        sub_aggs: sub_res,
    })
}

/// Executes a `parent` single-bucket aggregation.
pub fn execute_parent_agg<F>(
    spec: &ParentAggSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut F,
) -> QuorixResult<SingleBucketResult>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let selected = collect_selected_docs(segments, sec, fill_mask, tracker)?;
    let mut per_seg = vec![Vec::new(); segments.len()];
    let mut doc_count = 0_u64;

    for (seg_idx, segment) in segments.iter().enumerate() {
        let join_state = load_join_values(segment.as_ref(), sec)?;
        let live = segment.effective_live_docs(sec);
        let mut parents = Vec::new();

        if join_state.join_field.is_some() {
            let bj = segment.block_join(sec);
            for &child_doc in &selected[seg_idx] {
                if !live.is_live(child_doc) {
                    continue;
                }
                let Some(raw) = join_state.values.get(&child_doc) else {
                    continue;
                };
                let Some(JoinValue::Child { parent_id, .. }) = parse_join_value(raw) else {
                    continue;
                };
                let parent_doc = if let Some(seg_bj) = &bj
                    && let Some(pb) = seg_bj.parent_bitset(0)
                    && let Some(p) = pb.next_set_bit(child_doc)
                    && p != child_doc
                {
                    p
                } else if let Some(p) = id_lookup(segment.as_ref(), sec, parent_id) {
                    p
                } else {
                    continue;
                };
                if parent_doc == child_doc || !live.is_live(parent_doc) {
                    continue;
                }
                let Some(parent_raw) = join_state.values.get(&parent_doc) else {
                    continue;
                };
                if let Some(JoinValue::Parent(relation)) = parse_join_value(parent_raw)
                    && relation == spec.type_name
                {
                    parents.push(parent_doc);
                }
            }
        } else if let Some(bj) = segment.block_join(sec)
            && let Some(pb) = bj.parent_bitset(0)
        {
            for &doc in &selected[seg_idx] {
                if !live.is_live(doc) {
                    continue;
                }
                if let Some(parent) = pb.next_set_bit(doc)
                    && parent != doc
                    && live.is_live(parent)
                {
                    parents.push(parent);
                }
            }
        }

        parents.sort_unstable();
        parents.dedup();
        reserve_docs(tracker, parents.len())?;
        doc_count = doc_count.saturating_add(parents.len() as u64);
        per_seg[seg_idx] = parents;
    }

    let sub_res = if !sub_aggs.is_empty() && doc_count > 0 {
        run_doc_list_sub_aggs(sub_aggs, segments, sec, breaker, &per_seg)?
    } else {
        BTreeMap::new()
    };
    Ok(SingleBucketResult {
        doc_count,
        sub_aggs: sub_res,
    })
}
