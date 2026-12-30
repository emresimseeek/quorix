//! Shard-level k-NN query rewriting (`Query::Knn` -> `Query::KnnResolved`).
//!
//! Mirrors Lucene `AbstractKnnVectorQuery.rewrite` -> `DocAndScoreQuery`: every `knn` clause
//! executes once across all segments of its physical shard unit (in parallel, with cancellation
//! and request-breaker memory accounting) and is replaced by the shard's winning `(doc_id, score)`
//! pairs. Downstream phases consume the rewritten AST and run no vector search.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

static KNN_REWRITE_CALLS: AtomicU64 = AtomicU64::new(0);

/// Total number of `knn` leaf rewrites performed in this process.
#[must_use]
pub fn knn_rewrite_calls() -> u64 {
    KNN_REWRITE_CALLS.load(Ordering::Relaxed)
}

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{
    BitsetView, BreakerKind, CancellationToken, CircuitBreakerRegistry, MemoryReservation,
    QuorixError, QuorixResult, SecurityContext, SegmentUlid,
};
use quorix_index::SegmentReader;
use quorix_vector::{
    DEFAULT_MAX_RADIAL_RESULTS, FilteredSearchParams, HnswQuantization,
    RESCORE_MIN_FIRST_PASS_RESULTS, rescore_first_pass_k,
};
use roaring::RoaringBitmap;

use crate::dsl::{
    KnnExplainMeta, KnnQuery, KnnResolvedQuery, MatchNoneQuery, Query, SegmentKnnHits,
};
use crate::exec::{
    PreparedShardPlan, QueryExecOptions, compile_knn_radial, to_opensearch_knn_score,
};
use crate::join_scope::contains_knn;
use crate::parallel::parallel_map_indices;

/// Execution context shared across a single shard-unit k-NN rewrite.
pub struct KnnRewriteContext<'a> {
    /// All segments belonging to one physical shard unit.
    pub segments: &'a [&'a dyn SegmentReader],
    /// Request security context (DLS/FLS enforced via `effective_live_docs`).
    pub sec: &'a SecurityContext,
    /// Analyzer registry for any `knn.filter` sub-query.
    pub analyzers: &'a AnalyzerRegistry,
    /// Cancellation / timeout token checked before and during vector & filter execution.
    pub cancel: &'a CancellationToken,
    /// Request circuit breaker registry; reserves scratch and final winner bytes in every case.
    pub breakers: Option<&'a CircuitBreakerRegistry>,
    /// When `true`, retains `KnnExplainMeta` so non-matching docs can explain why they missed.
    pub keep_explain_meta: bool,
    /// Optional index-level `index.knn.algo_param.ef_search` setting.
    pub index_ef_search: Option<usize>,
}

#[derive(Clone, Copy)]
struct NestedRewriteCtx<'a> {
    path: &'a str,
    /// OpenSearch 3.10.1 `NestedQueryBuilder.java:313-320`: top-level `nested` (even on a deep
    /// path `a.b`) diversifies over root docs; nested-inside-nested uses the enclosing parent.
    climb_to_root: bool,
}

/// Unified bounded top-`k` candidate ordering: higher score wins, ties break by lower
/// `(seg_idx, tie_doc_id)`.
struct Ranked<T> {
    seg_idx: usize,
    tie_doc_id: u32,
    score: f32,
    payload: T,
}

impl<T> PartialEq for Ranked<T> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl<T> Eq for Ranked<T> {}

impl<T> PartialOrd for Ranked<T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for Ranked<T> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.seg_idx.cmp(&self.seg_idx))
            .then_with(|| other.tie_doc_id.cmp(&self.tie_doc_id))
    }
}

fn push_top_k<T>(heap: &mut BinaryHeap<Reverse<Ranked<T>>>, k: usize, cand: Ranked<T>) {
    if heap.len() < k {
        heap.push(Reverse(cand));
    } else if let Some(Reverse(worst)) = heap.peek()
        && cand > *worst
    {
        heap.pop();
        heap.push(Reverse(cand));
    }
}

type NestedParentHit = (u32, f32, Vec<(u32, f32)>);

enum SegmentKnnRaw {
    Flat(Vec<(u32, f32)>),
    /// Stage-1 quantized `(vec_idx, raw_internal_score)` candidates pending shard-level
    /// `reduceToTopK(first_pass_k)` and exact FP32 mmap rescoring.
    Stage1 {
        candidates: Vec<(u32, f32)>,
        metric: Option<quorix_vector::DistanceMetric>,
        score_transform: Option<quorix_vector::ScoreTransform>,
        first_pass_k: usize,
        params: FilteredSearchParams,
    },
    Nested(Vec<NestedParentHit>),
    /// Stage-1 parent-diversified nested candidates pending shard-level `reduceToTopK(first_pass_k)`
    /// and exact FP32 rescoring over all matching sibling children per parent before selecting the
    /// winning child (OpenSearch k-NN 3.10.1.0 `NativeEngineKnnVectorQuery.doRescore`).
    NestedStage1 {
        parents: Vec<(u32, f32)>,
        first_pass_k: usize,
        params: FilteredSearchParams,
    },
}

/// Rewrites `query` only when it contains a [`Query::Knn`] node, returning `Ok(None)` without
/// cloning when no k-NN clause is present.
pub fn rewrite_knn_if_needed(
    query: &Query,
    ctx: &KnnRewriteContext<'_>,
) -> QuorixResult<Option<Query>> {
    if !contains_knn(query) {
        return Ok(None);
    }
    ctx.cancel.check()?;
    Ok(Some(rewrite_node(query.clone(), ctx, None)?))
}

/// Rewrites every [`Query::Knn`] anywhere in `query` once across `ctx.segments` into
/// [`Query::KnnResolved`] (or [`Query::MatchNone`] when empty and `!ctx.keep_explain_meta`).
pub fn rewrite_knn_on_shard(query: Query, ctx: &KnnRewriteContext<'_>) -> QuorixResult<Query> {
    if !contains_knn(&query) {
        return Ok(query);
    }
    ctx.cancel.check()?;
    rewrite_node(query, ctx, None)
}

fn rewrite_node(
    query: Query,
    ctx: &KnnRewriteContext<'_>,
    nested: Option<NestedRewriteCtx<'_>>,
) -> QuorixResult<Query> {
    ctx.cancel.check()?;
    match query {
        Query::Knn(knn) => rewrite_knn_leaf(*knn, ctx, nested),
        Query::Nested(mut q) => {
            let child_ctx = NestedRewriteCtx {
                path: &q.path,
                climb_to_root: nested.is_none(),
            };
            *q.query = rewrite_node(*q.query, ctx, Some(child_ctx))?;
            Ok(Query::Nested(q))
        }
        Query::Bool(mut b) => {
            for list in [&mut b.must, &mut b.filter, &mut b.should, &mut b.must_not] {
                *list = std::mem::take(list)
                    .into_iter()
                    .map(|sub| rewrite_node(sub, ctx, nested))
                    .collect::<QuorixResult<_>>()?;
            }
            Ok(Query::Bool(b))
        }
        Query::ConstantScore(mut cs) => {
            *cs.filter = rewrite_node(*cs.filter, ctx, nested)?;
            Ok(Query::ConstantScore(cs))
        }
        Query::Boosting(mut b) => {
            *b.positive = rewrite_node(*b.positive, ctx, nested)?;
            *b.negative = rewrite_node(*b.negative, ctx, nested)?;
            Ok(Query::Boosting(b))
        }
        Query::DisMax(mut dm) => {
            dm.queries = dm
                .queries
                .into_iter()
                .map(|sub| rewrite_node(sub, ctx, nested))
                .collect::<QuorixResult<_>>()?;
            Ok(Query::DisMax(dm))
        }
        Query::FunctionScore(mut fs) => {
            *fs.query = rewrite_node(*fs.query, ctx, nested)?;
            for func in &mut fs.functions {
                if let Some(filter) = func.filter.take() {
                    func.filter = Some(rewrite_node(filter, ctx, nested)?);
                }
            }
            Ok(Query::FunctionScore(fs))
        }
        Query::Pinned(mut p) => {
            *p.organic = rewrite_node(*p.organic, ctx, nested)?;
            Ok(Query::Pinned(p))
        }
        Query::ScriptScore(mut ss) => {
            *ss.query = rewrite_node(*ss.query, ctx, nested)?;
            Ok(Query::ScriptScore(ss))
        }
        Query::HasChild(mut hc) => {
            *hc.query = rewrite_node(*hc.query, ctx, None)?;
            Ok(Query::HasChild(hc))
        }
        Query::HasParent(mut hp) => {
            *hp.query = rewrite_node(*hp.query, ctx, None)?;
            Ok(Query::HasParent(hp))
        }
        Query::Hybrid(mut h) => {
            if let Some(filter) = h.filter.take() {
                h.filter = Some(Box::new(rewrite_node(*filter, ctx, nested)?));
            }
            h.queries = h
                .queries
                .into_iter()
                .map(|sub| rewrite_node(sub, ctx, nested))
                .collect::<QuorixResult<_>>()?;
            Ok(Query::Hybrid(h))
        }
        other => Ok(other),
    }
}

fn reserve_request(
    breakers: Option<&CircuitBreakerRegistry>,
    bytes: u64,
) -> QuorixResult<Option<MemoryReservation>> {
    match breakers {
        Some(reg) => Ok(Some(reg.reserve(BreakerKind::Request, bytes)?)),
        None => Ok(None),
    }
}

fn grow_reservation(
    res: &mut Option<MemoryReservation>,
    breakers: Option<&CircuitBreakerRegistry>,
    extra_bytes: u64,
) -> QuorixResult<()> {
    if extra_bytes == 0 {
        return Ok(());
    }
    if let Some(existing) = res.as_mut() {
        existing.grow(extra_bytes)
    } else {
        *res = reserve_request(breakers, extra_bytes)?;
        Ok(())
    }
}

fn estimate_scratch_bytes(
    seg_count: usize,
    knn: &KnnQuery,
    nested: Option<NestedRewriteCtx<'_>>,
) -> u64 {
    let limit = knn.k.unwrap_or(DEFAULT_MAX_RADIAL_RESULTS) as u64;
    let per_seg = match nested {
        Some(_) => limit.saturating_mul(40),
        None => limit.saturating_mul(12),
    };
    (seg_count as u64)
        .saturating_mul(per_seg)
        .saturating_add((seg_count as u64).saturating_mul(16))
}

fn winner_bytes(seg_count: usize, total_winners: usize) -> u64 {
    let ulids = (seg_count as u64).saturating_mul(std::mem::size_of::<SegmentUlid>() as u64);
    let headers = (seg_count as u64).saturating_mul(std::mem::size_of::<SegmentKnnHits>() as u64);
    let entries = (total_winners as u64).saturating_mul(8);
    ulids.saturating_add(headers).saturating_add(entries)
}

fn finalize_resolved(
    knn: KnnQuery,
    per_seg_vecs: Vec<Vec<(u32, f32)>>,
    min_top_k_score: Option<f32>,
    ctx: &KnnRewriteContext<'_>,
    scratch_res: Option<MemoryReservation>,
    expand_res: Option<MemoryReservation>,
) -> QuorixResult<Query> {
    let total_winners: usize = per_seg_vecs.iter().map(Vec::len).sum();
    if total_winners == 0 && !ctx.keep_explain_meta {
        return Ok(Query::MatchNone(MatchNoneQuery));
    }
    let segment_ulids: Box<[SegmentUlid]> =
        ctx.segments.iter().map(|seg| seg.segment_ulid()).collect();
    let mem_reservation = reserve_request(
        ctx.breakers,
        winner_bytes(ctx.segments.len(), total_winners),
    )?
    .map(Arc::new);
    let per_segment: Box<[SegmentKnnHits]> = per_seg_vecs
        .into_iter()
        .map(|mut hits| {
            hits.sort_by_key(|&(doc_id, _)| doc_id);
            let (doc_ids, scores): (Vec<u32>, Vec<f32>) = hits.into_iter().unzip();
            SegmentKnnHits {
                doc_ids: doc_ids.into_boxed_slice(),
                scores: scores.into_boxed_slice(),
            }
        })
        .collect();
    drop(expand_res);
    drop(scratch_res);
    let explain_meta = ctx.keep_explain_meta.then(|| {
        Box::new(KnnExplainMeta {
            origin: knn.clone(),
            min_top_k_score,
        })
    });
    Ok(Query::KnnResolved(Arc::new(KnnResolvedQuery {
        field: knn.field,
        boost: knn.boost,
        k: knn.k,
        per_segment,
        segment_ulids,
        explain_meta,
        mem_reservation,
    })))
}

fn rewrite_knn_leaf(
    mut knn: KnnQuery,
    ctx: &KnnRewriteContext<'_>,
    nested: Option<NestedRewriteCtx<'_>>,
) -> QuorixResult<Query> {
    if let Some(filter) = knn.filter.take() {
        let rewritten = rewrite_node(*filter, ctx, nested)?;
        if matches!(rewritten, Query::MatchNone(_)) {
            knn.filter = Some(Box::new(rewritten));
            return finalize_resolved(
                knn,
                vec![Vec::new(); ctx.segments.len()],
                None,
                ctx,
                None,
                None,
            );
        }
        knn.filter = Some(Box::new(rewritten));
    }
    if ctx.segments.is_empty() {
        return finalize_resolved(knn, Vec::new(), None, ctx, None, None);
    }
    KNN_REWRITE_CALLS.fetch_add(1, Ordering::Relaxed);

    // Reserve full scratch budget (including radial max_radial_results) before any allocation.
    let scratch_res = reserve_request(
        ctx.breakers,
        estimate_scratch_bytes(ctx.segments.len(), &knn, nested),
    )?;

    let filter_plan = match knn.filter.as_deref() {
        Some(filter_q) => Some(PreparedShardPlan::prepare(
            filter_q,
            ctx.segments,
            ctx.sec,
            ctx.analyzers,
            QueryExecOptions {
                knn_checked: true,
                ..QueryExecOptions::default()
            },
        )?),
        None => None,
    };

    let eval_one = |seg_idx: usize| -> QuorixResult<SegmentKnnRaw> {
        ctx.cancel.check()?;
        eval_knn_on_segment(
            ctx.segments[seg_idx],
            filter_plan.as_ref(),
            &knn,
            ctx,
            nested,
        )
    };
    let raw_results = if ctx.segments.len() > 1 && !crate::parallel::sequential_forced() {
        parallel_map_indices(ctx.segments.len(), eval_one)
    } else {
        (0..ctx.segments.len()).map(eval_one).collect()
    };
    let mut collected = Vec::with_capacity(raw_results.len());
    for res in raw_results {
        collected.push(res?);
    }

    let mut per_seg_vecs: Vec<Vec<(u32, f32)>> = vec![Vec::new(); ctx.segments.len()];
    let mut winning_parents: Vec<(usize, u32)> = Vec::new();
    let mut min_top_k_score: Option<f32> = None;

    match (nested, knn.k) {
        (None, Some(k)) if k > 0 => {
            // OpenSearch k-NN 3.10.1.0 NativeEngineKnnVectorQuery: always enforce a single
            // shard-level firstPassK reduction whenever any segment needs Stage-2 rescoring,
            // even when mixed with older FP32 segments that carry no cold tail.
            let any_stage1 = collected
                .iter()
                .any(|r| matches!(r, SegmentKnnRaw::Stage1 { .. }));
            let mut heap = BinaryHeap::with_capacity(k);
            if any_stage1 {
                let first_pass_k = collected
                    .iter()
                    .filter_map(|r| match r {
                        SegmentKnnRaw::Stage1 { first_pass_k, .. } => Some(*first_pass_k),
                        _ => None,
                    })
                    .max()
                    .unwrap_or(k);
                let mut s1_heap: BinaryHeap<Reverse<Ranked<(bool, u32)>>> =
                    BinaryHeap::with_capacity(first_pass_k);
                let mut seg_params: Vec<Option<FilteredSearchParams>> =
                    vec![None; ctx.segments.len()];
                for (seg_idx, raw) in collected.into_iter().enumerate() {
                    match raw {
                        SegmentKnnRaw::Stage1 {
                            candidates,
                            metric,
                            score_transform,
                            params,
                            ..
                        } => {
                            for (vec_idx, raw_score) in candidates {
                                let os_score = match score_transform {
                                    Some(t) => t.score_from_internal(raw_score),
                                    None => to_opensearch_knn_score(metric, raw_score),
                                };
                                push_top_k(
                                    &mut s1_heap,
                                    first_pass_k,
                                    Ranked {
                                        seg_idx,
                                        tie_doc_id: vec_idx,
                                        score: os_score,
                                        payload: (true, vec_idx),
                                    },
                                );
                            }
                            seg_params[seg_idx] = Some(params);
                        }
                        SegmentKnnRaw::Flat(hits) => {
                            // Old FP32 / binary segments are already exact; pool them under the
                            // same shard-level firstPassK cap using their OpenSearch score.
                            for (doc_id, os_score) in hits {
                                push_top_k(
                                    &mut s1_heap,
                                    first_pass_k,
                                    Ranked {
                                        seg_idx,
                                        tie_doc_id: doc_id,
                                        score: os_score,
                                        payload: (false, doc_id),
                                    },
                                );
                            }
                        }
                        SegmentKnnRaw::Nested(_) | SegmentKnnRaw::NestedStage1 { .. } => {}
                    }
                }
                let mut by_seg: Vec<Vec<u32>> = vec![Vec::new(); ctx.segments.len()];
                for Reverse(c) in s1_heap {
                    if c.payload.0 {
                        by_seg[c.seg_idx].push(c.payload.1);
                    } else {
                        push_top_k(
                            &mut heap,
                            k,
                            Ranked {
                                seg_idx: c.seg_idx,
                                tie_doc_id: c.payload.1,
                                score: c.score,
                                payload: (),
                            },
                        );
                    }
                }
                for (seg_idx, vec_indices) in by_seg.into_iter().enumerate() {
                    if vec_indices.is_empty() {
                        continue;
                    }
                    let Some(params) = seg_params[seg_idx].as_ref() else {
                        continue;
                    };
                    let seg = ctx.segments[seg_idx];
                    let Some(field_id) = seg.field_id_by_name(&knn.field, ctx.sec) else {
                        continue;
                    };
                    let Some(scoped_vec) = seg.vector_index(field_id, ctx.sec) else {
                        continue;
                    };
                    let metric = scoped_vec.metric();
                    let has_score_transform = scoped_vec.score_transform().is_some();
                    let rescored =
                        scoped_vec.rescore_vec_indices_mmap(&knn.vector, &vec_indices, params)?;
                    for (doc_id, raw_score) in rescored {
                        let s = if has_score_transform {
                            raw_score
                        } else {
                            to_opensearch_knn_score(metric, raw_score)
                        };
                        push_top_k(
                            &mut heap,
                            k,
                            Ranked {
                                seg_idx,
                                tie_doc_id: doc_id,
                                score: s,
                                payload: (),
                            },
                        );
                    }
                }
            } else {
                for (seg_idx, raw) in collected.into_iter().enumerate() {
                    if let SegmentKnnRaw::Flat(hits) = raw {
                        for (doc_id, score) in hits {
                            push_top_k(
                                &mut heap,
                                k,
                                Ranked {
                                    seg_idx,
                                    tie_doc_id: doc_id,
                                    score,
                                    payload: (),
                                },
                            );
                        }
                    }
                }
            }
            min_top_k_score = heap.peek().map(|Reverse(c)| c.score);
            for Reverse(c) in heap {
                per_seg_vecs[c.seg_idx].push((c.tie_doc_id, c.score));
            }
        }
        (Some(nc), Some(k)) if k > 0 => {
            let any_stage1 = collected
                .iter()
                .any(|r| matches!(r, SegmentKnnRaw::NestedStage1 { .. }));
            let mut heap = BinaryHeap::with_capacity(k);
            if any_stage1 {
                // Shard-level firstPassK reduction on Stage-1 parents, then exact FP32 rescore
                // across all matching sibling children per surviving parent before selecting the
                // winning child (OpenSearch k-NN 3.10.1.0 NativeEngineKnnVectorQuery.doRescore).
                let first_pass_k = collected
                    .iter()
                    .filter_map(|r| match r {
                        SegmentKnnRaw::NestedStage1 { first_pass_k, .. } => Some(*first_pass_k),
                        _ => None,
                    })
                    .max()
                    .unwrap_or(k);
                type NestedStage1Payload = Option<Vec<(u32, f32)>>;
                let mut s1_heap: BinaryHeap<Reverse<Ranked<NestedStage1Payload>>> =
                    BinaryHeap::with_capacity(first_pass_k);
                let mut seg_params: Vec<Option<FilteredSearchParams>> =
                    vec![None; ctx.segments.len()];
                for (seg_idx, raw) in collected.into_iter().enumerate() {
                    match raw {
                        SegmentKnnRaw::NestedStage1 {
                            parents, params, ..
                        } => {
                            for (parent_doc_id, score) in parents {
                                push_top_k(
                                    &mut s1_heap,
                                    first_pass_k,
                                    Ranked {
                                        seg_idx,
                                        tie_doc_id: parent_doc_id,
                                        score,
                                        payload: None,
                                    },
                                );
                            }
                            seg_params[seg_idx] = Some(params);
                        }
                        SegmentKnnRaw::Nested(parents) => {
                            for (parent_doc_id, best_score, children) in parents {
                                push_top_k(
                                    &mut s1_heap,
                                    first_pass_k,
                                    Ranked {
                                        seg_idx,
                                        tie_doc_id: parent_doc_id,
                                        score: best_score,
                                        payload: Some(children),
                                    },
                                );
                            }
                        }
                        SegmentKnnRaw::Flat(_) | SegmentKnnRaw::Stage1 { .. } => {}
                    }
                }
                let mut by_seg: Vec<Vec<u32>> = vec![Vec::new(); ctx.segments.len()];
                for Reverse(c) in s1_heap {
                    if let Some(children) = c.payload {
                        push_top_k(
                            &mut heap,
                            k,
                            Ranked {
                                seg_idx: c.seg_idx,
                                tie_doc_id: c.tie_doc_id,
                                score: c.score,
                                payload: children,
                            },
                        );
                    } else {
                        by_seg[c.seg_idx].push(c.tie_doc_id);
                    }
                }
                for (seg_idx, parent_ids) in by_seg.into_iter().enumerate() {
                    if parent_ids.is_empty() {
                        continue;
                    }
                    let Some(params) = seg_params[seg_idx].as_ref() else {
                        continue;
                    };
                    let rescored_parents = rescore_nested_parents_mmap(
                        ctx.segments[seg_idx],
                        &parent_ids,
                        &knn,
                        filter_plan.as_ref(),
                        ctx,
                        nc,
                        params,
                    )?;
                    for (parent_doc_id, best_score, children) in rescored_parents {
                        push_top_k(
                            &mut heap,
                            k,
                            Ranked {
                                seg_idx,
                                tie_doc_id: parent_doc_id,
                                score: best_score,
                                payload: children,
                            },
                        );
                    }
                }
            } else {
                for (seg_idx, raw) in collected.into_iter().enumerate() {
                    if let SegmentKnnRaw::Nested(parents) = raw {
                        for (parent_doc_id, best_score, children) in parents {
                            push_top_k(
                                &mut heap,
                                k,
                                Ranked {
                                    seg_idx,
                                    tie_doc_id: parent_doc_id,
                                    score: best_score,
                                    payload: children,
                                },
                            );
                        }
                    }
                }
            }
            min_top_k_score = heap.peek().map(|Reverse(c)| c.score);
            for Reverse(c) in heap {
                if knn.expand_nested_docs {
                    winning_parents.push((c.seg_idx, c.tie_doc_id));
                } else {
                    per_seg_vecs[c.seg_idx].extend(c.payload);
                }
            }
        }
        (_, Some(_)) => {}
        (None, None) => {
            for (seg_idx, raw) in collected.into_iter().enumerate() {
                if let SegmentKnnRaw::Flat(hits) = raw {
                    per_seg_vecs[seg_idx] = hits;
                }
            }
        }
        (Some(_), None) => {
            for (seg_idx, raw) in collected.into_iter().enumerate() {
                if let SegmentKnnRaw::Nested(parents) = raw {
                    for (parent_doc_id, _, children) in parents {
                        if knn.expand_nested_docs {
                            winning_parents.push((seg_idx, parent_doc_id));
                        } else {
                            per_seg_vecs[seg_idx].extend(children);
                        }
                    }
                }
            }
        }
    }

    let mut expand_res: Option<MemoryReservation> = None;
    if let Some(nc) = nested
        && knn.expand_nested_docs
        && !winning_parents.is_empty()
    {
        expand_winning_parents(
            &mut per_seg_vecs,
            &winning_parents,
            &knn,
            filter_plan.as_ref(),
            ctx,
            nc,
            &mut expand_res,
        )?;
    }

    finalize_resolved(
        knn,
        per_seg_vecs,
        min_top_k_score,
        ctx,
        scratch_res,
        expand_res,
    )
}

fn rescore_nested_parents_mmap(
    segment: &dyn SegmentReader,
    parent_ids: &[u32],
    knn: &KnnQuery,
    filter_plan: Option<&PreparedShardPlan>,
    ctx: &KnnRewriteContext<'_>,
    nc: NestedRewriteCtx<'_>,
    params: &FilteredSearchParams,
) -> QuorixResult<Vec<NestedParentHit>> {
    ctx.cancel.check()?;
    let Some(field_id) = segment.field_id_by_name(&knn.field, ctx.sec) else {
        return Ok(Vec::new());
    };
    let Some(scoped_vec) = segment.vector_index(field_id, ctx.sec) else {
        return Ok(Vec::new());
    };
    let Some(bj) = segment.block_join(ctx.sec) else {
        return Ok(Vec::new());
    };
    let live = bj.effective_live_docs();
    let on_path = crate::joining::nested_path_bitset(segment, ctx.sec, nc.path)?;
    let Some(target_parent_bits) = resolve_target_parent_bits(&bj, on_path.as_ref(), nc) else {
        return Ok(Vec::new());
    };
    let mut filter_bitmap = match filter_plan {
        Some(plan) => Some(eval_filter_bitmap(plan, segment, ctx)?),
        None => None,
    };
    if let Some(path_bits) = on_path.as_ref() {
        let mut path_bm = RoaringBitmap::new();
        path_bits.for_each_set_bit(|doc_id| {
            path_bm.insert(doc_id);
        });
        filter_bitmap = Some(match filter_bitmap {
            Some(bm) => bm & path_bm,
            None => path_bm,
        });
    }
    let metric = scoped_vec.metric();
    let has_score_transform = scoped_vec.score_transform().is_some();
    let mut targets = RoaringBitmap::new();
    let mut parent_ranges = Vec::with_capacity(parent_ids.len());
    for &parent_doc_id in parent_ids {
        ctx.cancel.check()?;
        let start = parent_doc_id
            .checked_sub(1)
            .and_then(|d| target_parent_bits.prev_set_bit(d))
            .map_or(0, |prev| prev + 1);
        parent_ranges.push((parent_doc_id, start));
        for child_doc in start..parent_doc_id {
            if !live.is_live(child_doc)
                || filter_bitmap
                    .as_ref()
                    .is_some_and(|bm| !bm.contains(child_doc))
            {
                continue;
            }
            targets.insert(child_doc);
        }
    }
    let scored = scoped_vec.rescore_docs_mmap(&knn.vector, &targets, params)?;
    let mut score_map: std::collections::HashMap<u32, f32> =
        std::collections::HashMap::with_capacity(scored.len());
    for (child_doc, raw_score) in scored {
        let s = if has_score_transform {
            raw_score
        } else {
            to_opensearch_knn_score(metric, raw_score)
        };
        score_map.insert(child_doc, s);
    }
    let mut out = Vec::with_capacity(parent_ranges.len());
    for (parent_doc_id, start) in parent_ranges {
        let mut best: Option<(u32, f32)> = None;
        for child_doc in start..parent_doc_id {
            if let Some(&s) = score_map.get(&child_doc)
                && best.is_none_or(|(bd, bs)| s > bs || (s == bs && child_doc < bd))
            {
                best = Some((child_doc, s));
            }
        }
        if let Some((best_doc, best_score)) = best {
            out.push((parent_doc_id, best_score, vec![(best_doc, best_score)]));
        }
    }
    Ok(out)
}

fn expand_winning_parents(
    per_seg_vecs: &mut [Vec<(u32, f32)>],
    winning_parents: &[(usize, u32)],
    knn: &KnnQuery,
    filter_plan: Option<&PreparedShardPlan>,
    ctx: &KnnRewriteContext<'_>,
    nc: NestedRewriteCtx<'_>,
    expand_res: &mut Option<MemoryReservation>,
) -> QuorixResult<()> {
    let mut by_seg: std::collections::BTreeMap<usize, Vec<u32>> = std::collections::BTreeMap::new();
    for &(seg_idx, parent_doc_id) in winning_parents {
        by_seg.entry(seg_idx).or_default().push(parent_doc_id);
    }
    for (seg_idx, parent_ids) in by_seg {
        ctx.cancel.check()?;
        let segment = ctx.segments[seg_idx];
        let Some(field_id) = segment.field_id_by_name(&knn.field, ctx.sec) else {
            continue;
        };
        let Some(scoped_vec) = segment.vector_index(field_id, ctx.sec) else {
            continue;
        };
        let Some(bj) = segment.block_join(ctx.sec) else {
            continue;
        };
        let live = bj.effective_live_docs();
        let on_path = crate::joining::nested_path_bitset(segment, ctx.sec, nc.path)?;
        let Some(target_parent_bits) = resolve_target_parent_bits(&bj, on_path.as_ref(), nc) else {
            continue;
        };
        let mut filter_bitmap = match filter_plan {
            Some(plan) => Some(eval_filter_bitmap(plan, segment, ctx)?),
            None => None,
        };
        if let Some(path_bits) = on_path.as_ref() {
            let mut path_bm = RoaringBitmap::new();
            path_bits.for_each_set_bit(|doc_id| {
                path_bm.insert(doc_id);
            });
            filter_bitmap = Some(match filter_bitmap {
                Some(bm) => bm & path_bm,
                None => path_bm,
            });
        }
        let mut targets = RoaringBitmap::new();
        for parent_doc_id in parent_ids {
            ctx.cancel.check()?;
            let start = parent_doc_id
                .checked_sub(1)
                .and_then(|d| target_parent_bits.prev_set_bit(d))
                .map_or(0, |prev| prev + 1);
            for child_doc in start..parent_doc_id {
                ctx.cancel.check()?;
                if !live.is_live(child_doc)
                    || filter_bitmap
                        .as_ref()
                        .is_some_and(|bm| !bm.contains(child_doc))
                {
                    continue;
                }
                targets.insert(child_doc);
            }
        }
        if targets.is_empty() {
            continue;
        }
        // Hold one growing reservation until finalize_resolved reserves the final winner array.
        grow_reservation(expand_res, ctx.breakers, targets.len().saturating_mul(8))?;
        let metric = scoped_vec.metric();
        let has_score_transform = scoped_vec.score_transform().is_some();
        let scored = scoped_vec.score_doc_ids(&knn.vector, &targets, Some(ctx.cancel))?;
        per_seg_vecs[seg_idx].reserve(scored.len());
        for (doc_id, raw_score) in scored {
            let s = if has_score_transform {
                raw_score
            } else {
                to_opensearch_knn_score(metric, raw_score)
            };
            per_seg_vecs[seg_idx].push((doc_id, s));
        }
    }
    Ok(())
}

fn resolve_target_parent_bits<'a>(
    bj: &'a quorix_index::ScopedBlockJoin<'_>,
    on_path: Option<&quorix_common::FixedBitset>,
    nc: NestedRewriteCtx<'_>,
) -> Option<quorix_common::ParentBitset<'a>> {
    let live = bj.effective_live_docs();
    let depth = on_path
        .and_then(|bits| {
            let mut doc = bits.next_set_bit(0);
            while let Some(d) = doc {
                if live.is_live(d) {
                    let mut actual = 0_usize;
                    for level in 0..bj.level_count() {
                        if let Some(pb) = bj.parent_bitset(level)
                            && !pb.is_parent(d)
                        {
                            actual = level;
                        }
                    }
                    return Some(actual);
                }
                doc = d.checked_add(1).and_then(|n| bits.next_set_bit(n));
            }
            None
        })
        .unwrap_or_else(|| nc.path.split('.').count().saturating_sub(1));
    if depth >= bj.level_count() {
        return None;
    }
    if nc.climb_to_root && depth > 0 {
        bj.parent_bitset(0)
    } else {
        bj.parent_bitset(depth)
    }
}

fn eval_filter_bitmap(
    filter_plan: &PreparedShardPlan,
    segment: &dyn SegmentReader,
    ctx: &KnnRewriteContext<'_>,
) -> QuorixResult<RoaringBitmap> {
    let mut bm = RoaringBitmap::new();
    filter_plan.eval_segment_windows(
        segment,
        ctx.sec,
        ctx.analyzers,
        false,
        Some(ctx.cancel),
        |base_doc, mask, _scores| {
            mask.for_each_active(|rel| {
                bm.insert(base_doc + u32::from(rel));
            });
            Ok(())
        },
    )?;
    Ok(bm)
}

fn eval_knn_on_segment(
    segment: &dyn SegmentReader,
    filter_plan: Option<&PreparedShardPlan>,
    knn: &KnnQuery,
    ctx: &KnnRewriteContext<'_>,
    nested: Option<NestedRewriteCtx<'_>>,
) -> QuorixResult<SegmentKnnRaw> {
    let empty = || match nested {
        Some(_) => SegmentKnnRaw::Nested(Vec::new()),
        None => SegmentKnnRaw::Flat(Vec::new()),
    };
    let Some(field_id) = segment.field_id_by_name(&knn.field, ctx.sec) else {
        return Ok(empty());
    };
    if let Some(fi) = segment.field_info(field_id, ctx.sec)
        && fi.field_type != "knn_vector"
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!("Field '{}' is not knn_vector type.", knn.field),
        });
    }
    let Some(scoped_vec) = segment.vector_index(field_id, ctx.sec) else {
        return Ok(empty());
    };

    let mut filter_bitmap = match filter_plan {
        Some(plan) => {
            let bm = eval_filter_bitmap(plan, segment, ctx)?;
            if bm.is_empty() {
                return Ok(empty());
            }
            Some(bm)
        }
        None => None,
    };

    let metric = scoped_vec.metric();
    let has_score_transform = scoped_vec.score_transform().is_some();
    let radial = compile_knn_radial(metric, has_score_transform, knn.min_score, knn.max_distance)?;
    let mut params = match (knn.k, radial) {
        (Some(k), Some(r)) => FilteredSearchParams::new(k).with_radial(r),
        (Some(k), None) => FilteredSearchParams::new(k),
        (None, Some(r)) => FilteredSearchParams::radial_only(r),
        (None, None) => FilteredSearchParams::new(0),
    }
    .with_cancel(ctx.cancel.clone());
    // OpenSearch k-NN 3.10.1.0 IndexHyperParametersUtil: query > index setting > default
    // (`256` for binary/quantized 8x/16x/32x, `100` otherwise).
    let default_ef = match scoped_vec.quantization() {
        Some(HnswQuantization::RaBitQ1 | HnswQuantization::RaBitQ2 | HnswQuantization::RaBitQ4) => {
            256
        }
        _ => 100,
    };
    let eff_ef = knn.ef_search.or(ctx.index_ef_search).unwrap_or(default_ef);
    params = params.with_ef_search(eff_ef);
    // OpenSearch k-NN 3.10.1.0 RescoreContext.getFirstPassK(finalK, dimension):
    // - Compression levels 4x/8x/16x/32x enable rescoring by default (`1x`/`2x` do not).
    // - When `oversample_factor` is not user-provided, dimension thresholds apply:
    //   dim >= 1000 -> 1.0, 768 <= dim < 1000 -> 2.0, dim < 768 -> 3.0.
    // - Stage-1 candidates are clamped to [MIN_FIRST_PASS_RESULTS=100, MAX_FIRST_PASS_RESULTS=10_000].
    // - `searchK = max(firstPassK, effectiveK)` where `effectiveK = max(k, ef_search)`.
    let default_oversample = match scoped_vec.quantization() {
        Some(HnswQuantization::RaBitQ1 | HnswQuantization::RaBitQ2) => Some(3.0),
        Some(HnswQuantization::RaBitQ4) => Some(2.0),
        Some(HnswQuantization::Sq8) => Some(1.0),
        _ => None,
    };
    let use_rescore = knn.rescore != Some(false)
        && (knn.oversample_factor.is_some() || default_oversample.is_some());
    let user_provided = knn.oversample_factor.is_some();
    let dim = scoped_vec.hnsw_dim().unwrap_or(knn.vector.len());
    let first_pass_k = match (use_rescore, knn.k) {
        (true, Some(k)) if k > 0 => Some(rescore_first_pass_k(
            k,
            dim,
            knn.oversample_factor.or(default_oversample).unwrap_or(1.0),
            user_provided,
            true,
        )),
        _ => None,
    };
    let eff_factor = if let Some(fpk) = first_pass_k
        && let Some(k) = knn.k
        && k > 0
    {
        (fpk as f32) / (k as f32)
    } else if knn.rescore == Some(false) {
        1.0
    } else {
        knn.oversample_factor.or(default_oversample).unwrap_or(1.0)
    };
    params = params.with_oversample_factor(eff_factor);
    if use_rescore {
        params.base = params
            .base
            .with_min_first_pass_results(RESCORE_MIN_FIRST_PASS_RESULTS);
    }
    if let Some(fpk) = first_pass_k {
        params = params.with_ef_search(eff_ef.max(fpk));
    }

    if let Some(nc) = nested {
        let Some(bj) = segment.block_join(ctx.sec) else {
            return Ok(empty());
        };
        let on_path = crate::joining::nested_path_bitset(segment, ctx.sec, nc.path)?;
        let Some(target_parent_bits) = resolve_target_parent_bits(&bj, on_path.as_ref(), nc) else {
            return Ok(empty());
        };
        if let Some(path_bits) = on_path.as_ref() {
            let mut path_bm = RoaringBitmap::new();
            path_bits.for_each_set_bit(|doc_id| {
                path_bm.insert(doc_id);
            });
            filter_bitmap = Some(match filter_bitmap {
                Some(bm) => {
                    let inter = bm & path_bm;
                    if inter.is_empty() {
                        return Ok(empty());
                    }
                    inter
                }
                None => path_bm,
            });
        }
        // Always pick top-k parents via 1 winning child per parent (OpenSearch 3.10.1 default).
        if use_rescore
            && let Some(fpk) = first_pass_k
            && scoped_vec.has_cold_fp32_mmap()
        {
            let mut stage1_params = params.clone();
            stage1_params.score_transform = None;
            stage1_params.radial = None;
            let (hits, _stats) = scoped_vec.search_parent_diversified(
                &knn.vector,
                target_parent_bits,
                filter_bitmap.as_ref(),
                &stage1_params,
                1,
            )?;
            let mut parents = Vec::with_capacity(hits.len());
            for hit in hits {
                let s = if has_score_transform {
                    hit.best_score
                } else {
                    to_opensearch_knn_score(metric, hit.best_score)
                };
                parents.push((hit.parent_doc_id, s));
            }
            return Ok(SegmentKnnRaw::NestedStage1 {
                parents,
                first_pass_k: fpk,
                params,
            });
        }
        let (hits, _stats) = scoped_vec.search_parent_diversified(
            &knn.vector,
            target_parent_bits,
            filter_bitmap.as_ref(),
            &params,
            1,
        )?;
        let mut parents = Vec::with_capacity(hits.len());
        for hit in hits {
            let mut best_score = f32::NEG_INFINITY;
            let mut children = Vec::with_capacity(hit.matched_children.len());
            for (_, child_doc, raw_score) in hit.matched_children {
                let s = if has_score_transform {
                    raw_score
                } else {
                    to_opensearch_knn_score(metric, raw_score)
                };
                if s > best_score {
                    best_score = s;
                }
                children.push((child_doc, s));
            }
            if !children.is_empty() {
                parents.push((hit.parent_doc_id, best_score, children));
            }
        }
        return Ok(SegmentKnnRaw::Nested(parents));
    }

    // Restrict root searches to root documents before top-k so segments written before child
    // vectors were excluded from root knn_vector fields still return only root hits.
    if let Some(bj) = segment.block_join(ctx.sec)
        && let Some(root_bits) = bj.parent_bitset(0)
    {
        filter_bitmap = Some(match filter_bitmap {
            Some(mut bm) => {
                bm.retain(|doc_id| root_bits.is_parent(doc_id));
                if bm.is_empty() {
                    return Ok(empty());
                }
                bm
            }
            None => {
                let mut root_bm = RoaringBitmap::new();
                let mut next = root_bits.next_set_bit(0);
                while let Some(doc_id) = next {
                    root_bm.insert(doc_id);
                    next = doc_id
                        .checked_add(1)
                        .and_then(|n| root_bits.next_set_bit(n));
                }
                if root_bm.is_empty() {
                    return Ok(empty());
                }
                root_bm
            }
        });
    }

    if use_rescore
        && let Some(fpk) = first_pass_k
        && scoped_vec.has_cold_fp32_mmap()
    {
        let mut stage1_params = params.clone();
        stage1_params.score_transform = None;
        stage1_params.radial = None;
        let (candidates, _stats) =
            scoped_vec.stage1_vec_space(&knn.vector, filter_bitmap.as_ref(), &stage1_params)?;
        return Ok(SegmentKnnRaw::Stage1 {
            candidates,
            metric,
            score_transform: scoped_vec.score_transform(),
            first_pass_k: fpk,
            params,
        });
    }
    let (hits, _stats) = if use_rescore {
        scoped_vec.search_filtered_mmap_rescored(&knn.vector, filter_bitmap.as_ref(), &params)?
    } else {
        scoped_vec.search_filtered(&knn.vector, filter_bitmap.as_ref(), &params)?
    };
    let converted = hits
        .into_iter()
        .map(|(doc_id, raw_score)| {
            let s = if has_score_transform {
                raw_score
            } else {
                to_opensearch_knn_score(metric, raw_score)
            };
            (doc_id, s)
        })
        .collect();
    Ok(SegmentKnnRaw::Flat(converted))
}

/// Computes a single document's OpenSearch k-NN similarity score for `explain` diagnostics without
/// executing a graph search.
pub fn knn_doc_score(
    segment: &dyn SegmentReader,
    field: &str,
    vector: &[f32],
    doc_id: u32,
    sec: &SecurityContext,
) -> QuorixResult<Option<f32>> {
    let Some(fid) = segment.field_id_by_name(field, sec) else {
        return Ok(None);
    };
    let Some(scoped_vec) = segment.vector_index(fid, sec) else {
        return Ok(None);
    };
    let Some(raw) = scoped_vec.score_single_doc(vector, doc_id)? else {
        return Ok(None);
    };
    let score = if scoped_vec.score_transform().is_some() {
        raw
    } else {
        to_opensearch_knn_score(scoped_vec.metric(), raw)
    };
    Ok(Some(score))
}
