//! Two-phase sparse Block-Max WAND scorer for OpenSearch 3.10.1 `neural_sparse` queries
//! over `SPARSE_WEIGHT` (1B / 2B quantized positive float weight) posting lists
//!.
//!
//! Phase 1 uses L0/L1 skip-list `max_weight * query_weight` upper bounds (without decoding posting
//! blocks) to skip non-competitive blocks safely.
//! Phase 2 decodes only the surviving blocks, aligns clauses on the pivot document, computes the
//! exact dot-product score (respecting optional `max_token_score` and `boost`), and feeds the
//! [`TopKCollector`].

use quorix_common::{CancellationToken, QuorixError, QuorixResult, SecurityContext};
use quorix_index::{
    NO_MORE_DOCS, ScopedSparsePostingCursor, SegmentReader, validate_sparse_weight,
};

use crate::batch::{MICRO_BATCH_DOCS, ScoreBuffer, SelectionMask};
use crate::dsl::NeuralSparseQuery;
use crate::exec::QueryExecutionStats;
use crate::scorer::BlockMaxIterator;
use crate::top_k::{TopKCollector, competitive_upper_bound_for_terms};

/// Pluggable `quorix-ml` hook resolving `(model_id, query_text)` into sparse query tokens.
pub trait NeuralSparseEncoder: Send + Sync {
    /// Encodes `query_text` using `model_id` into strictly positive `(token, weight)` pairs.
    fn encode(&self, model_id: &str, query_text: &str) -> QuorixResult<Vec<(String, f32)>>;
}

/// Execution telemetry for the two-phase sparse Block-Max WAND scorer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NeuralSparseBmwStats {
    /// Total posting blocks across all active query tokens.
    pub total_blocks: usize,
    /// Posting blocks actually decoded during Phase 2.
    pub blocks_evaluated: usize,
    /// Posting blocks skipped via L0/L1 `max_weight` upper bounds (`total - evaluated`).
    pub blocks_skipped: usize,
    /// Number of shallow skip-list probes issued during Phase 1.
    pub shallow_probes: u64,
    /// Number of documents whose exact dot-product score was computed.
    pub docs_scored: u64,
    /// Number of doc-ID windows pruned by block-max upper bounds.
    pub windows_skipped: u64,
    /// Number of query tokens pruned by `method_parameters.top_n`.
    pub tokens_pruned: usize,
}

impl NeuralSparseBmwStats {
    /// Fraction of posting blocks skipped (`0.0..=1.0`).
    #[must_use]
    pub fn skip_rate(&self) -> f64 {
        if self.total_blocks == 0 {
            0.0
        } else {
            self.blocks_skipped as f64 / self.total_blocks as f64
        }
    }

    /// Accumulates counters from `other` into `self`.
    pub fn merge(&mut self, other: &Self) {
        self.total_blocks += other.total_blocks;
        self.blocks_evaluated += other.blocks_evaluated;
        self.blocks_skipped += other.blocks_skipped;
        self.shallow_probes += other.shallow_probes;
        self.docs_scored += other.docs_scored;
        self.windows_skipped += other.windows_skipped;
        self.tokens_pruned += other.tokens_pruned;
    }
}

/// Resolves and validates query `(token, weight)` pairs for a [`NeuralSparseQuery`].
///
/// When `query_tokens` is empty, invokes `encoder` with `(model_id, query_text)` if present;
/// otherwise returns a structured [`QuorixError::IllegalArgument`].
pub fn resolve_query_tokens(
    query: &NeuralSparseQuery,
    encoder: Option<&dyn NeuralSparseEncoder>,
) -> QuorixResult<(Vec<(String, f32)>, usize)> {
    let mut tokens = if !query.query_tokens.is_empty() {
        query.query_tokens.clone()
    } else if let (Some(model_id), Some(query_text)) = (&query.model_id, &query.query_text) {
        let Some(enc) = encoder else {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "[neural_sparse] model_id [{model_id}] requires an active sparse encoder hook (or explicit query_tokens)"
                ),
            });
        };
        enc.encode(model_id, query_text)?
    } else if let Some(model_id) = &query.model_id {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "[neural_sparse] model_id [{model_id}] requires [query_text] when [query_tokens] is omitted"
            ),
        });
    } else {
        return Err(QuorixError::IllegalArgument {
            reason: "[neural_sparse] query requires [query_tokens] or [model_id] + [query_text]"
                .to_owned(),
        });
    };

    for (tok, w) in &tokens {
        if tok.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "[neural_sparse] query token must not be empty".to_owned(),
            });
        }
        validate_sparse_weight(*w)?;
    }

    let mut pruned = 0_usize;
    if let Some(ref mp) = query.method_parameters
        && let Some(top_n) = mp.top_n
        && tokens.len() > top_n
    {
        tokens.sort_by(|a, b| b.1.total_cmp(&a.1));
        pruned = tokens.len() - top_n;
        tokens.truncate(top_n);
    }

    Ok((tokens, pruned))
}

#[inline]
fn cap_token_score(raw: f32, max_token_score: Option<f32>) -> f32 {
    match max_token_score {
        Some(cap) => raw.min(cap),
        None => raw,
    }
}

/// [`BlockMaxIterator`] over one sparse token's `SPARSE_WEIGHT` scoped posting cursor.
pub struct SparseTermBlockMaxIterator<'a> {
    cursor: ScopedSparsePostingCursor<'a>,
    query_weight: f32,
    max_token_score: Option<f32>,
    global_max: f32,
    shallow: Option<Option<(u32, u32)>>,
}

impl std::fmt::Debug for SparseTermBlockMaxIterator<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SparseTermBlockMaxIterator")
            .field("doc", &self.cursor.doc())
            .field("query_weight", &self.query_weight)
            .field("global_max", &self.global_max)
            .finish_non_exhaustive()
    }
}

impl<'a> SparseTermBlockMaxIterator<'a> {
    /// Wraps `cursor` and positions it on its first live document, computing the global upper
    /// bound from skip-list metadata without decoding full posting blocks.
    #[must_use]
    pub fn new(
        mut cursor: ScopedSparsePostingCursor<'a>,
        query_weight: f32,
        max_token_score: Option<f32>,
    ) -> Self {
        let global_max_weight = cursor.max_weight_in_range(0, NO_MORE_DOCS).unwrap_or(0.0);
        let global_max = cap_token_score(global_max_weight * query_weight, max_token_score);
        cursor.advance(0);
        Self {
            cursor,
            query_weight,
            max_token_score,
            global_max,
            shallow: None,
        }
    }

    /// Sound upper bound for this token over the entire posting list.
    #[must_use]
    #[inline]
    pub const fn global_max_score(&self) -> f32 {
        self.global_max
    }

    /// Posting blocks actually decoded so far.
    #[must_use]
    #[inline]
    pub const fn decoded_block_count(&self) -> usize {
        self.cursor.decoded_block_count()
    }

    /// Total posting blocks in this term's posting list.
    #[must_use]
    #[inline]
    pub const fn total_blocks(&self) -> usize {
        self.cursor.total_blocks()
    }

    /// First deferred decode error, if any.
    #[must_use]
    pub fn error(&self) -> Option<QuorixError> {
        self.cursor.error().map(|e| e.clone().into())
    }

    /// Sound block upper bound over `[from, up_to]`, or `None` when no posting block overlaps.
    #[must_use]
    pub fn block_max(&self, up_to: u32) -> Option<f32> {
        let max_w = match self.shallow {
            Some(None) => None,
            Some(Some((_, shallow_up_to))) if up_to <= shallow_up_to => {
                self.cursor.shallow_max_weight()
            }
            Some(Some((from, _))) => self.cursor.max_weight_in_range(from, up_to),
            None => {
                let from = self.cursor.doc();
                if from == NO_MORE_DOCS {
                    None
                } else {
                    self.cursor.max_weight_in_range(from, up_to)
                }
            }
        }?;
        Some(cap_token_score(
            max_w * self.query_weight,
            self.max_token_score,
        ))
    }
}

impl BlockMaxIterator for SparseTermBlockMaxIterator<'_> {
    #[inline]
    fn doc(&self) -> u32 {
        self.cursor.doc()
    }

    fn advance(&mut self, target: u32) -> u32 {
        self.shallow = None;
        self.cursor.advance(target)
    }

    fn advance_shallow(&mut self, target: u32) -> u32 {
        let up_to = self.cursor.advance_shallow(target);
        self.shallow = Some((up_to != NO_MORE_DOCS).then_some((target, up_to)));
        up_to
    }

    fn max_score(&self, up_to: u32) -> f32 {
        self.block_max(up_to).unwrap_or(0.0)
    }

    #[inline]
    fn score(&self) -> f32 {
        cap_token_score(
            self.cursor.weight() * self.query_weight,
            self.max_token_score,
        )
    }
}

/// Two-phase pivot-driven Block-Max WAND scorer for `neural_sparse` queries.
#[derive(Debug)]
pub struct NeuralSparseBmwScorer<'a> {
    terms: Vec<SparseTermBlockMaxIterator<'a>>,
    boost: f32,
    segment_index: usize,
    floor: u32,
    order: Vec<(u32, usize)>,
    lead: Vec<usize>,
    stats: NeuralSparseBmwStats,
}

impl<'a> NeuralSparseBmwScorer<'a> {
    /// Constructs a scorer over canonical-order sparse term iterators.
    #[must_use]
    pub fn new(
        terms: Vec<SparseTermBlockMaxIterator<'a>>,
        boost: f32,
        segment_index: usize,
    ) -> Self {
        let n = terms.len();
        Self {
            terms,
            boost,
            segment_index,
            floor: 0,
            order: Vec::with_capacity(n),
            lead: Vec::with_capacity(n),
            stats: NeuralSparseBmwStats::default(),
        }
    }

    /// Runs the two-phase sparse Block-Max WAND loop to completion, feeding competitive documents
    /// into `collector` and returning exact block-skip telemetry.
    pub fn run(&mut self, collector: &mut TopKCollector) -> QuorixResult<NeuralSparseBmwStats> {
        self.run_cancellable(collector, None)
    }

    /// Cancellable variant of [`Self::run`].
    pub fn run_cancellable(
        &mut self,
        collector: &mut TopKCollector,
        cancel: Option<&CancellationToken>,
    ) -> QuorixResult<NeuralSparseBmwStats> {
        self.drive(collector, cancel)?;
        for t in &self.terms {
            if let Some(err) = t.error() {
                return Err(err);
            }
        }
        self.stats.total_blocks = self
            .terms
            .iter()
            .map(SparseTermBlockMaxIterator::total_blocks)
            .sum();
        self.stats.blocks_evaluated = self
            .terms
            .iter()
            .map(SparseTermBlockMaxIterator::decoded_block_count)
            .sum();
        self.stats.blocks_skipped = self
            .stats
            .total_blocks
            .saturating_sub(self.stats.blocks_evaluated);
        Ok(self.stats)
    }

    fn drive(
        &mut self,
        collector: &mut TopKCollector,
        cancel: Option<&CancellationToken>,
    ) -> QuorixResult<()> {
        if self.terms.is_empty() {
            return Ok(());
        }
        let mut iter_count = 0_u32;
        loop {
            if let Some(tok) = cancel
                && (iter_count & 255) == 0
            {
                tok.check()?;
            }
            iter_count = iter_count.wrapping_add(1);

            self.order.clear();
            for (i, t) in self.terms.iter().enumerate() {
                let d = t.doc();
                if d != NO_MORE_DOCS {
                    self.order.push((d.max(self.floor), i));
                }
            }
            if self.order.is_empty() {
                return Ok(());
            }
            self.order.sort_unstable();

            let pruning = collector.threshold().pruning_active();
            let mut cum = 0.0_f64;
            let mut pivot = None;
            for (pos, &(_, i)) in self.order.iter().enumerate() {
                cum += f64::from(self.terms[i].global_max_score());
                if !pruning
                    || !collector
                        .threshold()
                        .cannot_beat(competitive_upper_bound_for_terms(cum, self.boost, pos + 1))
                {
                    pivot = Some(pos);
                    break;
                }
            }
            let Some(p) = pivot else {
                self.stats.windows_skipped += 1;
                collector.note_skipped_hits();
                return Ok(());
            };
            let pivot_doc = self.order[p].0;
            let mut q = p + 1;
            while q < self.order.len() && self.order[q].0 == pivot_doc {
                q += 1;
            }

            // Phase 1: shallow L0/L1 block-max pruning without decoding posting blocks.
            if pruning {
                let mut up_to = u32::MAX;
                for k in 0..q {
                    let i = self.order[k].1;
                    let s = self.terms[i].advance_shallow(pivot_doc);
                    self.stats.shallow_probes += 1;
                    if s != NO_MORE_DOCS {
                        up_to = up_to.min(s);
                    }
                }
                if q < self.order.len() {
                    up_to = up_to.min(self.order[q].0 - 1);
                }
                let mut sum = 0.0_f64;
                for k in 0..q {
                    let i = self.order[k].1;
                    if let Some(m) = self.terms[i].block_max(up_to) {
                        sum += f64::from(m);
                    }
                }
                if collector
                    .threshold()
                    .cannot_beat(competitive_upper_bound_for_terms(sum, self.boost, q))
                {
                    self.stats.windows_skipped += 1;
                    collector.note_skipped_hits();
                    if let Some(tok) = cancel {
                        tok.check()?;
                    }
                    if up_to == u32::MAX || up_to == NO_MORE_DOCS {
                        return Ok(());
                    }
                    self.floor = up_to + 1;
                    continue;
                }
            }

            // Phase 2: align lagging lead clauses on the pivot document and decode lazily.
            let mut moved = false;
            for k in 0..q {
                let i = self.order[k].1;
                if self.terms[i].doc() < pivot_doc {
                    self.terms[i].advance(pivot_doc);
                    moved = true;
                }
            }
            if moved {
                continue;
            }

            self.lead.clear();
            self.lead.extend(self.order[..q].iter().map(|&(_, i)| i));
            self.lead.sort_unstable();
            let mut score = 0.0_f32;
            for &i in &self.lead {
                score += self.terms[i].score();
            }
            if (self.boost - 1.0).abs() > f32::EPSILON {
                score *= self.boost;
            }
            self.stats.docs_scored += 1;
            collector.collect_hit(self.segment_index, pivot_doc, score);
            match pivot_doc.checked_add(1) {
                Some(next) if next != NO_MORE_DOCS => self.floor = next,
                _ => return Ok(()),
            }
        }
    }
}

/// Runs two-phase sparse Block-Max WAND over pre-opened [`SparseTermBlockMaxIterator`]s.
pub fn execute_neural_sparse_bmw(
    terms: Vec<SparseTermBlockMaxIterator<'_>>,
    boost: f32,
    segment_index: usize,
    collector: &mut TopKCollector,
) -> QuorixResult<NeuralSparseBmwStats> {
    NeuralSparseBmwScorer::new(terms, boost, segment_index).run(collector)
}

/// Executes a [`NeuralSparseQuery`] against a fail-closed [`SegmentReader`] using two-phase
/// sparse Block-Max WAND.
pub fn execute_neural_sparse_on_segment(
    q: &NeuralSparseQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    segment_index: usize,
    collector: &mut TopKCollector,
    encoder: Option<&dyn NeuralSparseEncoder>,
) -> QuorixResult<NeuralSparseBmwStats> {
    let (tokens, tokens_pruned) = resolve_query_tokens(q, encoder)?;
    let Some(fid) = segment.field_id_by_name(&q.field, sec) else {
        return Ok(NeuralSparseBmwStats {
            tokens_pruned,
            ..NeuralSparseBmwStats::default()
        });
    };
    let (Some(dict), Some(postings)) = (segment.term_dict(fid, sec), segment.postings(fid, sec))
    else {
        return Ok(NeuralSparseBmwStats {
            tokens_pruned,
            ..NeuralSparseBmwStats::default()
        });
    };

    let mut iters = Vec::with_capacity(tokens.len());
    for (tok, qw) in &tokens {
        let Some(term_meta) = dict.seek_exact(tok.as_bytes())? else {
            continue;
        };
        let posting_meta = term_meta.to_term_posting_meta();
        if !posting_meta.is_sparse_weight() {
            continue;
        }
        let cursor = postings.open_sparse_cursor(posting_meta)?;
        iters.push(SparseTermBlockMaxIterator::new(
            cursor,
            *qw,
            q.max_token_score,
        ));
    }

    let mut stats = execute_neural_sparse_bmw(iters, q.boost, segment_index, collector)?;
    stats.tokens_pruned = tokens_pruned;
    Ok(stats)
}

/// Evaluates a `neural_sparse` query over a single 1024-doc micro-batch window (used when nested
/// inside `bool` / compound queries alongside other scorers).
#[allow(clippy::too_many_arguments)]
pub fn eval_neural_sparse_window(
    q: &NeuralSparseQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    if active_mask.is_empty() {
        return Ok(());
    }
    let (tokens, _) = resolve_query_tokens(q, None)?;
    let Some(fid) = segment.field_id_by_name(&q.field, sec) else {
        return Ok(());
    };
    let (Some(dict), Some(postings)) = (segment.term_dict(fid, sec), segment.postings(fid, sec))
    else {
        return Ok(());
    };

    let win_end = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);
    for (tok, qw) in &tokens {
        let Some(term_meta) = dict.seek_exact(tok.as_bytes())? else {
            continue;
        };
        let posting_meta = term_meta.to_term_posting_meta();
        if !posting_meta.is_sparse_weight() {
            // Feature fields keep the stored feature code as the term frequency.
            let mut cursor = postings.open_cursor(posting_meta)?;
            let mut doc = cursor.advance(base_doc);
            while doc != NO_MORE_DOCS && doc < win_end {
                let rel = (doc - base_doc) as usize;
                if rel < MICRO_BATCH_DOCS && active_mask.is_set(rel) {
                    stats.visited_postings = stats.visited_postings.saturating_add(1);
                    out_mask.set(rel);
                    if needs_score {
                        let weight = quorix_index::decode_feature_code(cursor.freq());
                        let contrib = cap_token_score(weight * *qw, q.max_token_score);
                        out_scores.0[rel] += contrib * q.boost;
                    }
                }
                doc = cursor.next_doc();
            }
            if let Some(err) = cursor.error() {
                return Err(QuorixError::StorageCorruption {
                    reason: format!("neural_sparse postings decode error: {err}"),
                    caused_by: None,
                });
            }
            continue;
        }
        let mut cursor = postings.open_sparse_cursor(posting_meta)?;
        let mut doc = cursor.advance(base_doc);
        while doc != NO_MORE_DOCS && doc < win_end {
            let rel = (doc - base_doc) as usize;
            if rel < MICRO_BATCH_DOCS && active_mask.is_set(rel) {
                stats.visited_postings = stats.visited_postings.saturating_add(1);
                out_mask.set(rel);
                if needs_score {
                    let contrib = cap_token_score(cursor.weight() * *qw, q.max_token_score);
                    out_scores.0[rel] += contrib * q.boost;
                }
            }
            doc = cursor.next_doc();
        }
        if let Some(err) = cursor.error() {
            return Err(QuorixError::StorageCorruption {
                reason: format!("neural_sparse postings decode error: {err}"),
                caused_by: None,
            });
        }
    }
    Ok(())
}
