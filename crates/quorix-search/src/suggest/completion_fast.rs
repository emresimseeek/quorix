//! Fast per-segment completion lookup backed by the hidden `<field>._index_completion`
//! companion field and its max-weight summary tree.
//!
//! Feeds paths into the exact same collector state as [`super::completion_lookup`] in strictly
//! `(score DESC, order ASC, rank ASC, doc ASC)` order.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use hashbrown::{HashMap, HashSet};
use quorix_common::{QuorixError, QuorixResult};
use quorix_index::{
    COMPLETION_CONTEXT_SEP, COMPLETION_LEAF_CTX_BYTE, COMPLETION_LEAF_PLAIN_BYTE,
    COMPLETION_LEAF_TAG, COMPLETION_SUMMARY_MAX_LEVEL, FieldTermDictReader, NO_MORE_DOCS,
    ScopedPostings, common_prefix_bytes, completion_leaf_order_and_weight, decode_completion_leaf,
    decode_completion_summary, encode_summary_seek_key, escape_completion_bytes, next_byte_prefix,
    push_escaped_terminated, read_escaped_terminated,
};
use quorix_query::EditBand;

use super::completion::CompletionSuggestSpec;
use super::completion_lookup::{
    ContextQuery, Kept, MAX_CANDIDATES, Matcher, common_prefix, heap_array_order, key_units,
    path_score, split_units, unit_char,
};

/// Mutable collector state shared across all segments of one index lookup.
pub(super) struct CollectorState {
    pub(super) num: usize,
    pub(super) skip_duplicates: bool,
    pub(super) queue: Vec<Kept>,
    pub(super) pending: Vec<Kept>,
    pub(super) seen_docs: HashMap<(usize, u32), Vec<(usize, String)>>,
    pub(super) total_candidates: usize,
}

type PrefixIdKey = (Option<(usize, String)>, Vec<u8>);
type SuffixOrder = (Option<(u8, Vec<u8>)>, Vec<u8>);

#[derive(Clone)]
struct LeafPath {
    score: f32,
    doc: u32,
    surface: String,
    context: Option<(usize, String)>,
    accepted_prefix: Vec<u8>,
}

enum HeapPayload {
    Node {
        level: u8,
        start_suffix: Vec<u8>,
        end_suffix: Vec<u8>,
        root_prefix: Vec<u8>,
        root_end: Option<Vec<u8>>,
    },
    OrderGroup {
        order_bytes: Vec<u8>,
        context: Option<(usize, String)>,
        accepted_len: usize,
        inner_boost: f32,
    },
    Path(LeafPath),
}

struct HeapItem {
    upper_score: f32,
    order: Vec<u8>,
    /// `0 = Node`, `1 = OrderGroup`, `2 = Path`: expand coarser items before emitting at ties.
    kind: u8,
    rank: usize,
    doc: u32,
    payload: HeapPayload,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.upper_score
            .total_cmp(&other.upper_score)
            .then_with(|| other.order.cmp(&self.order))
            .then_with(|| other.kind.cmp(&self.kind))
            .then_with(|| other.rank.cmp(&self.rank))
            .then_with(|| other.doc.cmp(&self.doc))
    }
}

struct RootRange {
    prefix: Vec<u8>,
    end: Option<Vec<u8>>,
}

enum FuzzyPrefixState {
    Dead,
    Matched { inner_boost: f32 },
    Alive { max_inner_boost: f32 },
}

fn fuzzy_key_prefix_state(matcher: &Matcher, prefix: &[u8]) -> FuzzyPrefixState {
    match matcher {
        Matcher::Prefix { query } => {
            if prefix.len() >= query.len() {
                if prefix.starts_with(query) {
                    FuzzyPrefixState::Matched { inner_boost: 0.0 }
                } else {
                    FuzzyPrefixState::Dead
                }
            } else if query.starts_with(prefix) {
                FuzzyPrefixState::Alive {
                    max_inner_boost: 0.0,
                }
            } else {
                FuzzyPrefixState::Dead
            }
        }
        Matcher::Fuzzy {
            query,
            units,
            non_fuzzy,
            min_length,
            max_edits,
            transpositions,
            unicode_aware,
        } => {
            if units.len() <= *non_fuzzy || units.len() < *min_length {
                if prefix.len() >= query.len() {
                    if prefix.starts_with(query) {
                        FuzzyPrefixState::Matched {
                            inner_boost: common_prefix(units, query, *unicode_aware),
                        }
                    } else {
                        FuzzyPrefixState::Dead
                    }
                } else if query.starts_with(prefix) {
                    FuzzyPrefixState::Alive {
                        max_inner_boost: units.len() as f32,
                    }
                } else {
                    FuzzyPrefixState::Dead
                }
            } else {
                let (head_bytes, rest) = split_units(query, units, *non_fuzzy, *unicode_aware);
                if prefix.len() < head_bytes {
                    return if query[..head_bytes].starts_with(prefix) {
                        FuzzyPrefixState::Alive {
                            max_inner_boost: units.len() as f32,
                        }
                    } else {
                        FuzzyPrefixState::Dead
                    };
                }
                if !prefix.starts_with(&query[..head_bytes]) {
                    return FuzzyPrefixState::Dead;
                }
                let raw_tail = &prefix[head_bytes..];
                // Never feed an incomplete trailing UTF-8 sequence when matching code points.
                let tail = if *unicode_aware {
                    match std::str::from_utf8(raw_tail) {
                        Ok(s) => s.as_bytes(),
                        Err(e) => &raw_tail[..e.valid_up_to()],
                    }
                } else {
                    raw_tail
                };
                let rest_chars: Vec<char> = rest.iter().map(|u| unit_char(*u)).collect();
                let mut band = EditBand::new(rest_chars, *max_edits, *transpositions);
                if band.distance().is_some() {
                    return FuzzyPrefixState::Matched {
                        inner_boost: common_prefix(units, &prefix[..head_bytes], *unicode_aware),
                    };
                }
                for (end_off, unit) in key_units(tail, *unicode_aware) {
                    let alive = band.push(unit_char(unit));
                    if band.distance().is_some() {
                        return FuzzyPrefixState::Matched {
                            inner_boost: common_prefix(
                                units,
                                &prefix[..head_bytes + end_off],
                                *unicode_aware,
                            ),
                        };
                    }
                    if !alive {
                        return FuzzyPrefixState::Dead;
                    }
                }
                let max_inner_boost = if *unicode_aware {
                    let valid_prefix = &prefix[..head_bytes + tail.len()];
                    let prefix_units = key_units(valid_prefix, true);
                    let diverged = units
                        .iter()
                        .zip(prefix_units.iter().map(|(_, u)| u))
                        .any(|(u, p)| u != p);
                    if diverged || prefix_units.len() >= units.len() {
                        common_prefix(units, valid_prefix, true)
                    } else {
                        units.len() as f32
                    }
                } else if prefix.len() >= units.len()
                    || units.iter().zip(prefix).any(|(u, b)| *u != u32::from(*b))
                {
                    common_prefix(units, prefix, false)
                } else {
                    units.len() as f32
                };
                FuzzyPrefixState::Alive { max_inner_boost }
            }
        }
        Matcher::Regex(_) => FuzzyPrefixState::Alive {
            max_inner_boost: 0.0,
        },
    }
}

fn upper_score_bound(max_weight: u32, max_boost: f32) -> f32 {
    let w = max_weight as f32;
    if max_boost == 0.0 {
        w
    } else {
        path_score(w, max_boost).max(max_boost).max(w)
    }
}

fn summary_top_level(dict: &FieldTermDictReader<'_>) -> QuorixResult<u8> {
    let mut top = 0u8;
    for level in 1..=COMPLETION_SUMMARY_MAX_LEVEL {
        let Some((term, _)) = dict.seek_ceil(&[level])? else {
            break;
        };
        if term.first() == Some(&level) {
            top = level;
        } else {
            break;
        }
    }
    Ok(top)
}

fn split_suffix_order(suffix: &[u8], has_contexts: bool) -> Option<SuffixOrder> {
    let expected = if has_contexts {
        COMPLETION_LEAF_CTX_BYTE
    } else {
        COMPLETION_LEAF_PLAIN_BYTE
    };
    if suffix.first() != Some(&expected) {
        return None;
    }
    let body = &suffix[1..];
    if has_contexts {
        let ctx_idx = *body.first()?;
        let (ctx_val, rest) = read_escaped_terminated(&body[1..])?;
        let (key, _) = read_escaped_terminated(rest)?;
        Some((Some((ctx_idx, ctx_val)), key))
    } else {
        let (key, _) = read_escaped_terminated(body)?;
        Some((None, key))
    }
}

fn build_root_ranges(matcher: &Matcher, context_query: Option<&ContextQuery>) -> Vec<RootRange> {
    let key_head: &[u8] = match matcher {
        Matcher::Prefix { query } => query.as_slice(),
        Matcher::Fuzzy {
            query,
            units,
            non_fuzzy,
            min_length,
            unicode_aware,
            ..
        } => {
            if units.len() <= *non_fuzzy || units.len() < *min_length {
                query.as_slice()
            } else {
                let (head_bytes, _) = split_units(query, units, *non_fuzzy, *unicode_aware);
                &query[..head_bytes]
            }
        }
        Matcher::Regex(_) => b"",
    };
    let mut esc_head = Vec::with_capacity(key_head.len());
    escape_completion_bytes(key_head, &mut esc_head);

    match context_query {
        None => {
            let mut prefix = Vec::with_capacity(1 + esc_head.len());
            prefix.push(COMPLETION_LEAF_PLAIN_BYTE);
            prefix.extend_from_slice(&esc_head);
            let end = next_byte_prefix(&prefix);
            vec![RootRange { prefix, end }]
        }
        Some(cq) => {
            let mut ranges = Vec::with_capacity(cq.contexts.len());
            for qc in &cq.contexts {
                let ctx_idx = qc.typed[0];
                let ctx_val = &qc.typed[1..];
                let mut prefix = Vec::with_capacity(2 + ctx_val.len() + 2 + esc_head.len());
                prefix.push(COMPLETION_LEAF_CTX_BYTE);
                prefix.push(ctx_idx);
                if qc.exact {
                    push_escaped_terminated(ctx_val, &mut prefix);
                    prefix.extend_from_slice(&esc_head);
                } else {
                    escape_completion_bytes(ctx_val, &mut prefix);
                }
                let end = next_byte_prefix(&prefix);
                ranges.push(RootRange { prefix, end });
            }
            ranges
        }
    }
}

fn node_heap_item(
    level: u8,
    start_suffix: &[u8],
    end_suffix: &[u8],
    max_weight: u32,
    root: &RootRange,
    matcher: &Matcher,
    context_query: Option<&ContextQuery>,
) -> Option<HeapItem> {
    if end_suffix < root.prefix.as_slice() {
        return None;
    }
    if let Some(end) = root.end.as_deref()
        && start_suffix >= end
    {
        return None;
    }
    let has_contexts = context_query.is_some();
    let (start_ctx, start_key) = split_suffix_order(start_suffix, has_contexts)?;
    let (end_ctx, end_key) = split_suffix_order(end_suffix, has_contexts)?;

    let (start_order, max_ctx_boost, max_inner_boost) = match (context_query, &start_ctx, &end_ctx)
    {
        (None, _, _) => {
            let lcp = &start_key[..common_prefix_bytes(&start_key, &end_key)];
            let max_inner = match fuzzy_key_prefix_state(matcher, lcp) {
                FuzzyPrefixState::Dead => return None,
                FuzzyPrefixState::Matched { inner_boost } => inner_boost,
                FuzzyPrefixState::Alive { max_inner_boost } => max_inner_boost,
            };
            (start_key, 0.0, max_inner)
        }
        (Some(cq), Some((s_idx, s_val)), Some((e_idx, e_val))) => {
            if s_idx == e_idx && s_val == e_val {
                let mut typed = Vec::with_capacity(1 + s_val.len());
                typed.push(*s_idx);
                typed.extend_from_slice(s_val);
                if !cq.accepts(&typed) {
                    return None;
                }
                let ctx_boost = cq.max_boost_for_context(*s_idx, s_val);
                let lcp = &start_key[..common_prefix_bytes(&start_key, &end_key)];
                let max_inner = match fuzzy_key_prefix_state(matcher, lcp) {
                    FuzzyPrefixState::Dead => return None,
                    FuzzyPrefixState::Matched { inner_boost } => inner_boost,
                    FuzzyPrefixState::Alive { max_inner_boost } => max_inner_boost,
                };
                let mut order = typed;
                order.push(COMPLETION_CONTEXT_SEP);
                order.extend_from_slice(&start_key);
                (order, ctx_boost, max_inner)
            } else {
                let max_ctx_boost = cq.max_boost_in_range(*s_idx, s_val, *e_idx, e_val)?;
                let max_inner = match matcher {
                    Matcher::Fuzzy { units, .. } => units.len() as f32,
                    _ => 0.0,
                };
                let order = if s_idx == e_idx {
                    let lcp = common_prefix_bytes(s_val, e_val);
                    let mut o = Vec::with_capacity(1 + lcp);
                    o.push(*s_idx);
                    o.extend_from_slice(&s_val[..lcp]);
                    o
                } else {
                    vec![*s_idx]
                };
                (order, max_ctx_boost, max_inner)
            }
        }
        _ => return None,
    };

    Some(HeapItem {
        upper_score: upper_score_bound(max_weight, max_ctx_boost + max_inner_boost),
        order: start_order,
        kind: 0,
        rank: 0,
        doc: 0,
        payload: HeapPayload::Node {
            level,
            start_suffix: start_suffix.to_vec(),
            end_suffix: end_suffix.to_vec(),
            root_prefix: root.prefix.clone(),
            root_end: root.end.clone(),
        },
    })
}

fn leaf_order_group_item(
    term_bytes: &[u8],
    matcher: &Matcher,
    context_query: Option<&ContextQuery>,
) -> Option<HeapItem> {
    let has_contexts = context_query.is_some();
    let suffix = term_bytes.strip_prefix(&[COMPLETION_LEAF_TAG])?;
    let (order_bytes, weight) = completion_leaf_order_and_weight(suffix, has_contexts)?;
    let (ctx, key) = split_suffix_order(suffix, has_contexts)?;
    if key.is_empty() {
        return None;
    }
    let (accepted_len, inner_boost) = matcher.accept(&key)?;
    let inner = &key[..accepted_len];
    let (order, context, boost) = match (context_query, ctx) {
        (None, _) => (key, None, inner_boost),
        (Some(cq), Some((ctx_idx, ctx_val))) => {
            let mut typed = Vec::with_capacity(1 + ctx_val.len());
            typed.push(ctx_idx);
            typed.extend_from_slice(&ctx_val);
            if !cq.accepts(&typed) {
                return None;
            }
            let ctx_text = String::from_utf8(ctx_val).ok()?;
            let mut boost_path = Vec::with_capacity(typed.len() + 1 + inner.len());
            boost_path.extend_from_slice(&typed);
            boost_path.push(COMPLETION_CONTEXT_SEP);
            boost_path.extend_from_slice(inner);
            let boost = cq.boost(&boost_path) + inner_boost;
            let mut order = typed;
            order.push(COMPLETION_CONTEXT_SEP);
            order.extend_from_slice(&key);
            (order, Some((usize::from(ctx_idx), ctx_text)), boost)
        }
        (Some(_), None) => return None,
    };
    Some(HeapItem {
        upper_score: path_score(weight as f32, boost),
        order,
        kind: 1,
        rank: 0,
        doc: 0,
        payload: HeapPayload::OrderGroup {
            order_bytes: order_bytes.to_vec(),
            context,
            accepted_len,
            inner_boost,
        },
    })
}

#[allow(clippy::too_many_arguments)]
fn push_leaf_range(
    dict: &FieldTermDictReader<'_>,
    start_suffix: &[u8],
    end_suffix: Option<&[u8]>,
    matcher: &Matcher,
    context_query: Option<&ContextQuery>,
    expanded_orders: &HashSet<Vec<u8>>,
    pushed_orders: &mut HashMap<Vec<u8>, f32>,
    heap: &mut BinaryHeap<HeapItem>,
) -> QuorixResult<()> {
    let mut seek_key = Vec::with_capacity(1 + start_suffix.len());
    seek_key.push(COMPLETION_LEAF_TAG);
    seek_key.extend_from_slice(start_suffix);
    let mut iter = dict.seek_iter(&seek_key);
    while let Some((term_bytes, _meta)) = iter.next_ref()? {
        if term_bytes.first() != Some(&COMPLETION_LEAF_TAG) {
            break;
        }
        let suffix = &term_bytes[1..];
        if let Some(end) = end_suffix
            && suffix >= end
        {
            break;
        }
        let has_contexts = context_query.is_some();
        let Some((order_bytes, _)) = completion_leaf_order_and_weight(suffix, has_contexts) else {
            continue;
        };
        if expanded_orders.contains(order_bytes) {
            continue;
        }
        if let Some(item) = leaf_order_group_item(term_bytes, matcher, context_query) {
            let dominated = pushed_orders
                .get(order_bytes)
                .is_some_and(|&prev| item.upper_score <= prev);
            if !dominated {
                pushed_orders.insert(order_bytes.to_vec(), item.upper_score);
                heap.push(item);
            }
        }
    }
    Ok(())
}

fn has_another_live_prefix(
    dict: &FieldTermDictReader<'_>,
    postings: &ScopedPostings<'_>,
    roots: &[RootRange],
    matcher: &Matcher,
    context_query: Option<&ContextQuery>,
    seen_prefix_ids: &HashSet<PrefixIdKey>,
) -> QuorixResult<bool> {
    let has_contexts = context_query.is_some();
    for root in roots {
        let mut seek_key = Vec::with_capacity(1 + root.prefix.len());
        seek_key.push(COMPLETION_LEAF_TAG);
        seek_key.extend_from_slice(&root.prefix);
        let mut iter = dict.seek_iter(&seek_key);
        while let Some((term_bytes, meta)) = iter.next_ref()? {
            if term_bytes.first() != Some(&COMPLETION_LEAF_TAG) {
                break;
            }
            let suffix = &term_bytes[1..];
            if let Some(end) = root.end.as_deref()
                && suffix >= end
            {
                break;
            }
            let Some(leaf) = decode_completion_leaf(term_bytes, has_contexts) else {
                continue;
            };
            if leaf.key.is_empty() {
                continue;
            }
            let Some((accepted_len, _)) = matcher.accept(&leaf.key) else {
                continue;
            };
            if leaf
                .earlier_forms
                .iter()
                .any(|f| !f.is_empty() && matcher.accept(f).is_some())
            {
                continue;
            }
            let ctx_key = match (context_query, leaf.ctx) {
                (None, _) => None,
                (Some(cq), Some((ctx_idx, ctx_val))) => {
                    let mut typed = Vec::with_capacity(1 + ctx_val.len());
                    typed.push(ctx_idx);
                    typed.extend_from_slice(&ctx_val);
                    if !cq.accepts(&typed) {
                        continue;
                    }
                    let Ok(ctx_text) = String::from_utf8(ctx_val) else {
                        continue;
                    };
                    Some((usize::from(ctx_idx), ctx_text))
                }
                (Some(_), None) => continue,
            };
            let prefix_id = (ctx_key, leaf.key[..accepted_len].to_vec());
            if seen_prefix_ids.contains(&prefix_id) {
                continue;
            }
            let mut cursor =
                postings
                    .open_cursor_from_term_meta(&meta)
                    .map_err(|e| QuorixError::Internal {
                        reason: format!("failed to open completion postings: {e}"),
                        caused_by: None,
                    })?;
            if cursor.next_doc() != NO_MORE_DOCS {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
fn feed_path(
    path: LeafPath,
    segment: usize,
    collector: &mut CollectorState,
    seen_surfaces: &mut HashSet<String>,
    seen_prefix_ids: &mut HashSet<PrefixIdKey>,
    accepted: &mut usize,
    max_possible_prefix_ids: usize,
) -> bool {
    seen_prefix_ids.insert((path.context.clone(), path.accepted_prefix));
    if collector.skip_duplicates && !seen_surfaces.insert(path.surface.clone()) {
        return false;
    }
    *accepted += 1;
    let doc = (segment, path.doc);
    let is_new = !collector.seen_docs.contains_key(&doc);
    let contexts = collector.seen_docs.entry(doc).or_default();
    if let Some((index, value)) = path.context {
        contexts.push((index, value));
    }
    if !is_new {
        return *accepted >= collector.num.saturating_mul(max_possible_prefix_ids);
    }
    let kept = Kept {
        score: path.score,
        text: path.surface,
        segment: doc.0,
        doc: doc.1,
    };
    if collector.queue.len() < collector.num {
        collector.queue.push(kept);
    } else {
        let worst = collector
            .queue
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.rank(b.1))
            .map_or(0, |(i, _)| i);
        if kept.below(&collector.queue[worst]) {
            return true;
        }
        collector.queue[worst] = kept;
    }
    *accepted >= collector.num.saturating_mul(max_possible_prefix_ids)
}

fn finish_segment_queue(collector: &mut CollectorState) {
    if collector.skip_duplicates {
        collector.pending.append(&mut collector.queue);
    }
}

/// Runs the fast companion-backed lookup for one segment.
#[allow(clippy::too_many_arguments)]
pub(super) fn lookup_segment_companion(
    segment: usize,
    dict: &FieldTermDictReader<'_>,
    postings: &ScopedPostings<'_>,
    spec: &CompletionSuggestSpec,
    context_query: Option<&ContextQuery>,
    matcher: &Matcher,
    collector: &mut CollectorState,
) -> QuorixResult<()> {
    let has_contexts = context_query.is_some();
    if matches!(matcher, Matcher::Regex(_)) {
        return lookup_segment_companion_regex(
            segment,
            dict,
            postings,
            spec,
            context_query,
            matcher,
            collector,
        );
    }

    let top_level = summary_top_level(dict)?;
    let roots = build_root_ranges(matcher, context_query);
    let is_exact_prefix = matches!(matcher, Matcher::Prefix { .. })
        || matches!(
            matcher,
            Matcher::Fuzzy {
                units,
                non_fuzzy,
                min_length,
                ..
            } if units.len() <= *non_fuzzy || units.len() < *min_length
        );
    let max_possible_prefix_ids = match (is_exact_prefix, context_query) {
        (true, None) => 1,
        (true, Some(cq)) if !cq.has_prefix_clause() => cq.contexts.len().max(1),
        _ => usize::MAX,
    };

    let mut heap: BinaryHeap<HeapItem> = BinaryHeap::new();
    let mut pushed_orders: HashMap<Vec<u8>, f32> = HashMap::new();
    let mut expanded_orders: HashSet<Vec<u8>> = HashSet::new();
    let mut seen_surfaces: HashSet<String> = HashSet::new();
    let mut seen_prefix_ids: HashSet<PrefixIdKey> = HashSet::new();
    let mut accepted = 0usize;

    if top_level == 0 {
        for root in &roots {
            push_leaf_range(
                dict,
                &root.prefix,
                root.end.as_deref(),
                matcher,
                context_query,
                &expanded_orders,
                &mut pushed_orders,
                &mut heap,
            )?;
        }
    } else {
        for root in &roots {
            let seek_key = encode_summary_seek_key(top_level, &root.prefix);
            let mut iter = dict.seek_iter(&seek_key);
            while let Some((term_bytes, _)) = iter.next_ref()? {
                if term_bytes.first() != Some(&top_level) {
                    break;
                }
                let Some(summary) = decode_completion_summary(term_bytes) else {
                    continue;
                };
                if let Some(end) = root.end.as_deref()
                    && summary.start_suffix >= end
                {
                    break;
                }
                if let Some(item) = node_heap_item(
                    top_level,
                    summary.start_suffix,
                    &summary.end_suffix,
                    summary.max_weight,
                    root,
                    matcher,
                    context_query,
                ) {
                    heap.push(item);
                }
            }
        }
    }

    let mut checked_extra_prefix = false;
    while let Some(item) = heap.pop() {
        match item.payload {
            HeapPayload::Node {
                level,
                start_suffix,
                end_suffix,
                root_prefix,
                root_end,
            } => {
                let root = RootRange {
                    prefix: root_prefix,
                    end: root_end,
                };
                let scan_start = if start_suffix.as_slice() > root.prefix.as_slice() {
                    start_suffix.as_slice()
                } else {
                    root.prefix.as_slice()
                };
                if level == 1 {
                    let mut seek_key = Vec::with_capacity(1 + scan_start.len());
                    seek_key.push(COMPLETION_LEAF_TAG);
                    seek_key.extend_from_slice(scan_start);
                    let mut iter = dict.seek_iter(&seek_key);
                    while let Some((term_bytes, _)) = iter.next_ref()? {
                        if term_bytes.first() != Some(&COMPLETION_LEAF_TAG) {
                            break;
                        }
                        let suffix = &term_bytes[1..];
                        if suffix > end_suffix.as_slice() {
                            break;
                        }
                        if let Some(end) = root.end.as_deref()
                            && suffix >= end
                        {
                            break;
                        }
                        let Some((order_bytes, _)) =
                            completion_leaf_order_and_weight(suffix, has_contexts)
                        else {
                            continue;
                        };
                        if expanded_orders.contains(order_bytes) {
                            continue;
                        }
                        if let Some(group) =
                            leaf_order_group_item(term_bytes, matcher, context_query)
                        {
                            let dominated = pushed_orders
                                .get(order_bytes)
                                .is_some_and(|&prev| group.upper_score <= prev);
                            if !dominated {
                                pushed_orders.insert(order_bytes.to_vec(), group.upper_score);
                                heap.push(group);
                            }
                        }
                    }
                } else {
                    let child_level = level - 1;
                    let seek_key = encode_summary_seek_key(child_level, scan_start);
                    let mut iter = dict.seek_iter(&seek_key);
                    while let Some((term_bytes, _)) = iter.next_ref()? {
                        if term_bytes.first() != Some(&child_level) {
                            break;
                        }
                        let Some(summary) = decode_completion_summary(term_bytes) else {
                            continue;
                        };
                        if summary.start_suffix > end_suffix.as_slice() {
                            break;
                        }
                        if let Some(end) = root.end.as_deref()
                            && summary.start_suffix >= end
                        {
                            break;
                        }
                        if let Some(child_item) = node_heap_item(
                            child_level,
                            summary.start_suffix,
                            &summary.end_suffix,
                            summary.max_weight,
                            &root,
                            matcher,
                            context_query,
                        ) {
                            heap.push(child_item);
                        }
                    }
                }
            }
            HeapPayload::OrderGroup {
                order_bytes,
                context,
                accepted_len,
                inner_boost,
            } => {
                if !expanded_orders.insert(order_bytes.clone()) {
                    continue;
                }
                let mut leaf_prefix = Vec::with_capacity(1 + order_bytes.len());
                leaf_prefix.push(COMPLETION_LEAF_TAG);
                leaf_prefix.extend_from_slice(&order_bytes);

                let boost = match (&context_query, &context) {
                    (Some(cq), Some((ctx_idx, ctx_val))) => {
                        let (_, key) =
                            split_suffix_order(&order_bytes, true).unwrap_or((None, Vec::new()));
                        let mut boost_path =
                            Vec::with_capacity(1 + ctx_val.len() + 1 + accepted_len);
                        boost_path.push(*ctx_idx as u8);
                        boost_path.extend_from_slice(ctx_val.as_bytes());
                        boost_path.push(COMPLETION_CONTEXT_SEP);
                        boost_path.extend_from_slice(&key[..accepted_len.min(key.len())]);
                        cq.boost(&boost_path) + inner_boost
                    }
                    _ => inner_boost,
                };

                // Inspect leaves of this order. If only one live leaf matches, stream its cursor
                // directly so millions of docs sharing one input need zero buffering.
                let mut iter = dict.prefix_iter(&leaf_prefix);
                let mut matched_leaves: Vec<(u32, String, Vec<u8>, quorix_index::TermMeta)> =
                    Vec::new();
                while let Some((term_bytes, meta)) = iter.next_ref()? {
                    let Some(leaf) = decode_completion_leaf(term_bytes, has_contexts) else {
                        continue;
                    };
                    if leaf
                        .earlier_forms
                        .iter()
                        .any(|f| !f.is_empty() && matcher.accept(f).is_some())
                    {
                        continue;
                    }
                    let accepted_prefix = leaf.key[..accepted_len.min(leaf.key.len())].to_vec();
                    matched_leaves.push((leaf.weight, leaf.raw_input, accepted_prefix, meta));
                }

                // Only stream directly when the surviving leaf's true score matches the popped
                // group's upper bound; if `earlier_forms` filtered a higher-weight leaf, push back
                // onto the heap so higher-scoring items elsewhere are emitted first.
                if matched_leaves.len() == 1
                    && path_score(matched_leaves[0].0 as f32, boost).to_bits()
                        == item.upper_score.to_bits()
                {
                    let (weight, surface, accepted_prefix, meta) =
                        matched_leaves.pop().expect("len == 1");
                    let score = path_score(weight as f32, boost);
                    let mut cursor = postings.open_cursor_from_term_meta(&meta).map_err(|e| {
                        QuorixError::Internal {
                            reason: format!(
                                "failed to open completion postings for [{}]: {e}",
                                spec.field
                            ),
                            caused_by: None,
                        }
                    })?;
                    let mut stop = false;
                    loop {
                        let doc = cursor.next_doc();
                        if doc == NO_MORE_DOCS {
                            break;
                        }
                        if collector.total_candidates >= MAX_CANDIDATES {
                            return Err(QuorixError::IllegalArgument {
                                reason: format!(
                                    "completion on [{}] matches more than [{MAX_CANDIDATES}] inputs, use a longer prefix",
                                    spec.field
                                ),
                            });
                        }
                        collector.total_candidates += 1;
                        let path = LeafPath {
                            score,
                            doc,
                            surface: surface.clone(),
                            context: context.clone(),
                            accepted_prefix: accepted_prefix.clone(),
                        };
                        if feed_path(
                            path,
                            segment,
                            collector,
                            &mut seen_surfaces,
                            &mut seen_prefix_ids,
                            &mut accepted,
                            max_possible_prefix_ids,
                        ) {
                            stop = true;
                            break;
                        }
                    }
                    if stop {
                        finish_segment_queue(collector);
                        return Ok(());
                    }
                    continue;
                }

                // Multiple leaf terms share this order: materialize live entries to compute
                // Lucene's exact `heap_array_order` tie-break rank.
                let mut entries: Vec<(u32, u32, String, Vec<u8>)> = Vec::new();
                for (weight, surface, accepted_prefix, meta) in matched_leaves {
                    let mut cursor = postings.open_cursor_from_term_meta(&meta).map_err(|e| {
                        QuorixError::Internal {
                            reason: format!(
                                "failed to open completion postings for [{}]: {e}",
                                spec.field
                            ),
                            caused_by: None,
                        }
                    })?;
                    loop {
                        let doc = cursor.next_doc();
                        if doc == NO_MORE_DOCS {
                            break;
                        }
                        if collector.total_candidates >= MAX_CANDIDATES {
                            return Err(QuorixError::IllegalArgument {
                                reason: format!(
                                    "completion on [{}] matches more than [{MAX_CANDIDATES}] inputs, use a longer prefix",
                                    spec.field
                                ),
                            });
                        }
                        collector.total_candidates += 1;
                        entries.push((doc, weight, surface.clone(), accepted_prefix.clone()));
                    }
                }
                if entries.is_empty() {
                    continue;
                }
                entries.sort_by_key(|(doc, weight, _, _)| (*doc, std::cmp::Reverse(*weight)));
                let weights: Vec<u32> = entries.iter().map(|(_, w, _, _)| *w).collect();
                let ranks = heap_array_order(&weights);
                for ((doc, weight, surface, accepted_prefix), rank) in
                    entries.into_iter().zip(ranks)
                {
                    let score = path_score(weight as f32, boost);
                    heap.push(HeapItem {
                        upper_score: score,
                        order: item.order.clone(),
                        kind: 2,
                        rank,
                        doc,
                        payload: HeapPayload::Path(LeafPath {
                            score,
                            doc,
                            surface,
                            context: context.clone(),
                            accepted_prefix,
                        }),
                    });
                }
            }
            HeapPayload::Path(path) => {
                if feed_path(
                    path,
                    segment,
                    collector,
                    &mut seen_surfaces,
                    &mut seen_prefix_ids,
                    &mut accepted,
                    max_possible_prefix_ids,
                ) {
                    finish_segment_queue(collector);
                    return Ok(());
                }
                if max_possible_prefix_ids == usize::MAX
                    && accepted >= collector.num.saturating_mul(seen_prefix_ids.len())
                    && !checked_extra_prefix
                {
                    checked_extra_prefix = true;
                    if !has_another_live_prefix(
                        dict,
                        postings,
                        &roots,
                        matcher,
                        context_query,
                        &seen_prefix_ids,
                    )? {
                        finish_segment_queue(collector);
                        return Ok(());
                    }
                }
            }
        }
    }

    finish_segment_queue(collector);
    Ok(())
}

fn lookup_segment_companion_regex(
    segment: usize,
    dict: &FieldTermDictReader<'_>,
    postings: &ScopedPostings<'_>,
    spec: &CompletionSuggestSpec,
    context_query: Option<&ContextQuery>,
    matcher: &Matcher,
    collector: &mut CollectorState,
) -> QuorixResult<()> {
    struct RegexPath {
        order: Vec<u8>,
        score: f32,
        rank: usize,
        doc: u32,
        surface: String,
        context: Option<(usize, String)>,
        accepted_prefix: Vec<u8>,
        weight: u32,
    }

    let has_contexts = context_query.is_some();
    let roots = build_root_ranges(matcher, context_query);
    let mut seen_terms: HashSet<Vec<u8>> = HashSet::new();
    let mut paths: Vec<RegexPath> = Vec::new();
    let mut prefix_ids: HashSet<PrefixIdKey> = HashSet::new();

    for root in &roots {
        let mut seek_key = Vec::with_capacity(1 + root.prefix.len());
        seek_key.push(COMPLETION_LEAF_TAG);
        seek_key.extend_from_slice(&root.prefix);
        let mut iter = dict.seek_iter(&seek_key);
        while let Some((term_bytes, meta)) = iter.next_ref()? {
            if term_bytes.first() != Some(&COMPLETION_LEAF_TAG) {
                break;
            }
            let suffix = &term_bytes[1..];
            if let Some(end) = root.end.as_deref()
                && suffix >= end
            {
                break;
            }
            if !seen_terms.insert(term_bytes.to_vec()) {
                continue;
            }
            let Some(leaf) = decode_completion_leaf(term_bytes, has_contexts) else {
                continue;
            };
            if leaf.key.is_empty() {
                continue;
            }
            let Some((accepted_len, inner_boost)) = matcher.accept(&leaf.key) else {
                continue;
            };
            if leaf
                .earlier_forms
                .iter()
                .any(|f| !f.is_empty() && matcher.accept(f).is_some())
            {
                continue;
            }
            let inner = &leaf.key[..accepted_len];
            let (order, context, boost) = match (context_query, leaf.ctx) {
                (None, _) => (leaf.key.clone(), None, inner_boost),
                (Some(cq), Some((ctx_idx, ctx_val))) => {
                    let mut typed = Vec::with_capacity(1 + ctx_val.len());
                    typed.push(ctx_idx);
                    typed.extend_from_slice(&ctx_val);
                    if !cq.accepts(&typed) {
                        continue;
                    }
                    let Ok(ctx_text) = String::from_utf8(ctx_val) else {
                        continue;
                    };
                    let mut boost_path = Vec::with_capacity(typed.len() + 1 + inner.len());
                    boost_path.extend_from_slice(&typed);
                    boost_path.push(COMPLETION_CONTEXT_SEP);
                    boost_path.extend_from_slice(inner);
                    let boost = cq.boost(&boost_path) + inner_boost;
                    let mut order = typed;
                    order.push(COMPLETION_CONTEXT_SEP);
                    order.extend_from_slice(&leaf.key);
                    (order, Some((usize::from(ctx_idx), ctx_text)), boost)
                }
                (Some(_), None) => continue,
            };
            let score = path_score(leaf.weight as f32, boost);
            let mut cursor =
                postings
                    .open_cursor_from_term_meta(&meta)
                    .map_err(|e| QuorixError::Internal {
                        reason: format!(
                            "failed to open completion postings for [{}]: {e}",
                            spec.field
                        ),
                        caused_by: None,
                    })?;
            loop {
                let doc = cursor.next_doc();
                if doc == NO_MORE_DOCS {
                    break;
                }
                if collector.total_candidates >= MAX_CANDIDATES {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "completion on [{}] matches more than [{MAX_CANDIDATES}] inputs, use a longer prefix",
                            spec.field
                        ),
                    });
                }
                collector.total_candidates += 1;
                prefix_ids.insert((context.clone(), inner.to_vec()));
                paths.push(RegexPath {
                    order: order.clone(),
                    score,
                    rank: 0,
                    doc,
                    surface: leaf.raw_input.clone(),
                    context: context.clone(),
                    accepted_prefix: inner.to_vec(),
                    weight: leaf.weight,
                });
            }
        }
    }

    let mut groups: HashMap<Vec<u8>, Vec<usize>> = HashMap::new();
    for (i, path) in paths.iter().enumerate() {
        groups.entry(path.order.clone()).or_default().push(i);
    }
    for members in groups.values_mut() {
        if members.len() < 2 {
            continue;
        }
        members.sort_by_key(|&i| (paths[i].doc, std::cmp::Reverse(paths[i].weight)));
        let weights: Vec<u32> = members.iter().map(|&i| paths[i].weight).collect();
        for (&i, rank) in members.iter().zip(heap_array_order(&weights)) {
            paths[i].rank = rank;
        }
    }
    paths.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.order.cmp(&b.order))
            .then_with(|| a.rank.cmp(&b.rank))
            .then_with(|| a.doc.cmp(&b.doc))
    });

    let top_n = collector.num.saturating_mul(prefix_ids.len().max(1));
    let mut seen_surfaces: HashSet<String> = HashSet::new();
    let mut seen_prefix_ids: HashSet<PrefixIdKey> = HashSet::new();
    let mut accepted = 0usize;
    for p in paths {
        let lp = LeafPath {
            score: p.score,
            doc: p.doc,
            surface: p.surface,
            context: p.context,
            accepted_prefix: p.accepted_prefix,
        };
        if feed_path(
            lp,
            segment,
            collector,
            &mut seen_surfaces,
            &mut seen_prefix_ids,
            &mut accepted,
            prefix_ids.len().max(1),
        ) {
            break;
        }
        if accepted >= top_n {
            break;
        }
    }
    finish_segment_queue(collector);
    Ok(())
}
