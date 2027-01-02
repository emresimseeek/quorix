//! vectorized 1024-doc leaf/compound query executor and multi-segment shard runner
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).
//! All segment accesses flow through [`SegmentReader`] with `&SecurityContext` so tombstones
//! (`.del`), DLS, and FLS are enforced fail-closed at the storage boundary.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use hashbrown::{Equivalent, HashMap as FastHashMap, HashSet as FastHashSet};
use quorix_analysis::{AnalysisScratch, AnalyzerRegistry, TokenStream as _};
use quorix_common::{
    BitsetView as _, BreakerKind, CancellationToken, CircuitBreakerRegistry, FixedBitset,
    InternalSystemPrivilege, MemoryReservation, QuorixError, QuorixResult, SecurityContext,
    SegmentUlid, words_for_bits,
};
use quorix_index::{
    BLOCK_LEN, BkdRangeQuery, CONTAINER_MODE_DENSE_BITSET, ColumnKind, NO_MORE_DOCS,
    ScopedDenseBitset, ScopedDocValues, ScopedPostings, ScopedTermDict, SegmentReader, TermMeta,
};
use quorix_vector::{DistanceMetric, FilteredSearchParams, RadialConstraint};
use serde::{Deserialize, Serialize};

use crate::automaton::{
    DEFAULT_MAX_CLAUSES, DICT_CANCEL_CHECK_INTERVAL, RequestBytesGuard, RewriteMode, TopTermsHeap,
    compile_regexp, compile_wildcard, expand_fuzzy_terms_with_cancel_and_breakers,
    too_many_clauses_error,
};
use crate::batch::{ActiveDocIds, MICRO_BATCH_DOCS, MICRO_BATCH_WORDS, ScoreBuffer, SelectionMask};
use crate::bm25::{Bm25Params, Bm25Scorer, OMITTED_NORM_BYTE, ShardFieldStats, TermBm25Stats};
use crate::bmw::{
    BMW_MAX_TERMS, BmwStats, TermBlockMaxIterator, execute_bmw_disjunction_cancellable,
};
use crate::cbo::{QueryCostStats, optimize_query};
use crate::dsl::{
    BoolQuery, BoostingQuery, ConstantScoreQuery, DisMaxQuery, ExistsQuery, FunctionScoreQuery,
    FuzzyQuery, IdsQuery, MatchOperator, MatchQuery, PrefixQuery, Query, RangeBound, RangeQuery,
    RegexpQuery, ScoreFunctionKind, TermQuery, TermValue, TermsQuery, TermsSetQuery, WildcardQuery,
    ZeroTermsQuery, required_text_clauses,
};
use crate::function_score::{
    ScoreModeAccum, combine_boost_mode_f64, eval_decay_window_f64, eval_fvf_window_f64,
    eval_random_score_window,
};
use crate::max_score::{
    ClauseBoundsKey, DisMaxField, MaxScoreClause, MaxScoreStats,
    execute_max_score_disjunction_shared, execute_max_score_dismax_shared,
};
use crate::multi_field::{
    collect_multi_field_stats, eval_combined_fields_window, eval_cross_fields_window,
    expand_fields, rewrite_common_terms, rewrite_multi_match,
};
use crate::parallel::{
    InFlightSearchGuard, PARALLEL_MIN_SEGMENT_DOCS, adaptive_worker_count, parallel_map_indices,
    parallel_run_workers,
};
use crate::phrase::{
    PhraseCursorCache, ResolvedPhraseEntry, collect_phrase_stats, eval_match_phrase_prefix_window,
    eval_match_phrase_window, resolve_match_phrase_entry, resolve_match_phrase_prefix_entry,
};
use crate::score_fold::TextClauses;
use crate::scorer::{valid_docs_in_window, valid_tail_mask};
use crate::top_k::{
    TopKCollector, TopKHit, TotalHits, TotalHitsRelation, TrackTotalHits, sum_bound_slack,
};

/// Telemetry captured during query execution (used to verify CBO pruning and benchmarks).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QueryExecutionStats {
    /// Total posting entries decoded/matched across inverted-index cursors and dense bitsets.
    pub visited_postings: u64,
    /// Number of 1024-doc micro-batch windows evaluated across all segments.
    pub windows_evaluated: u64,
    /// Total matching live, DLS-permitted documents returned.
    pub docs_matched: u64,
    /// Number of BKD tree cells visited during range/exact lookups.
    pub bkd_cells_visited: u64,
    /// Number of segments searched.
    pub segments_searched: u64,
    /// Number of documents whose Section 3 (`POSITIONS_OFFSETS`) occurrences were decoded during
    /// two-phase phrase verification.
    pub positions_decoded_docs: u64,
}

/// Single search hit produced by segment or shard execution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchHit {
    /// Segment ordinal inside the `segments` slice passed to the shard executor.
    pub segment_index: usize,
    /// Immutable segment identifier.
    pub segment_ulid: SegmentUlid,
    /// Segment-local document ID.
    pub doc_id: u32,
    /// Relevance score (BM25 for scoring queries, `boost` for constant-score queries).
    pub score: f32,
}

/// Execution output bundling hits and execution telemetry.
#[derive(Debug, Clone, Default)]
pub struct QueryExecutionResult {
    /// Matching documents sorted by `(score DESC, segment_index ASC, doc_id ASC)`.
    pub hits: Vec<SearchHit>,
    /// Execution counters collected during evaluation.
    pub stats: QueryExecutionStats,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SegTermMetaKey {
    seg_ulid: SegmentUlid,
    field: String,
    term: Vec<u8>,
}

#[derive(Hash)]
struct SegTermMetaKeyRef<'a> {
    seg_ulid: SegmentUlid,
    field: &'a str,
    term: &'a [u8],
}

impl Equivalent<SegTermMetaKey> for SegTermMetaKeyRef<'_> {
    #[inline]
    fn equivalent(&self, key: &SegTermMetaKey) -> bool {
        self.seg_ulid == key.seg_ulid
            && self.field == key.field.as_str()
            && self.term == key.term.as_slice()
    }
}

#[inline]
fn lookup_seg_term_meta(
    map: &FastHashMap<SegTermMetaKey, Option<TermMeta>>,
    seg_ulid: SegmentUlid,
    field: &str,
    term: &[u8],
) -> Option<Option<TermMeta>> {
    map.get(&SegTermMetaKeyRef {
        seg_ulid,
        field,
        term,
    })
    .copied()
}

/// Serialisable per-field collection statistics split by scoring mode so mixed mappings match
/// single-node [`ShardStatsView`] semantics for `dfs_query_then_fetch`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlobalFieldStats {
    /// Sum of `doc_count` across segments where the field is text-scored.
    #[serde(default)]
    pub text_doc_count: u64,
    /// Sum of `sum_total_term_freq` across text-scored segments.
    #[serde(default)]
    pub text_sum_total_term_freq: u64,
    /// Sum of `doc_count` across segments where the field is constant-scored.
    #[serde(default)]
    pub const_doc_count: u64,
    /// Sum of `sum_total_term_freq` across constant-scored segments.
    #[serde(default)]
    pub const_sum_total_term_freq: u64,
    /// Whether at least one segment maps this field as text-scored.
    #[serde(default)]
    pub has_text: bool,
    /// Whether at least one segment maps this field as constant-scored.
    #[serde(default)]
    pub has_constant: bool,
    /// Whether at least one text segment returned `field_bm25_stats`.
    #[serde(default)]
    pub has_text_bm25: bool,
    /// Whether at least one segment returned `field_bm25_stats`.
    #[serde(default)]
    pub has_bm25_stats: bool,
    /// Live document count across `boolean` segments (clamped per segment to `max_doc`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boolean_doc_count: Option<u64>,
    /// Summed document frequencies across hidden join link segments.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub join_link_doc_count: Option<u64>,
    /// First text segment's similarity string (when non-default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_similarity: Option<String>,
    /// First segment's similarity string regardless of scoring mode (when non-default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_similarity: Option<String>,
}

/// Serialisable per-(field, term) frequencies split by scoring mode.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlobalTermEntry {
    /// Document frequency across text-scored segments.
    #[serde(default)]
    pub text_doc_freq: u64,
    /// Total term frequency across text-scored segments.
    #[serde(default)]
    pub text_total_term_freq: u64,
    /// Document frequency across constant-scored segments.
    #[serde(default)]
    pub const_doc_freq: u64,
    /// Total term frequency across constant-scored segments.
    #[serde(default)]
    pub const_total_term_freq: u64,
}

impl GlobalTermEntry {
    fn is_zero(&self) -> bool {
        self.text_doc_freq == 0
            && self.text_total_term_freq == 0
            && self.const_doc_freq == 0
            && self.const_total_term_freq == 0
    }

    fn merge_from(&mut self, other: &Self) {
        self.text_doc_freq = self.text_doc_freq.saturating_add(other.text_doc_freq);
        self.text_total_term_freq = self
            .text_total_term_freq
            .saturating_add(other.text_total_term_freq);
        self.const_doc_freq = self.const_doc_freq.saturating_add(other.const_doc_freq);
        self.const_total_term_freq = self
            .const_total_term_freq
            .saturating_add(other.const_total_term_freq);
    }
}

/// One `(field, term)` statistics entry in [`GlobalDfsStats`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlobalTermKeyStats {
    /// Field name.
    pub field: String,
    /// Raw term bytes.
    pub term: Vec<u8>,
    /// Aggregated frequencies split by scoring mode.
    pub stats: GlobalTermEntry,
}

/// Serialisable cluster-wide DFS statistics sent in `QueryStep` for `dfs_query_then_fetch`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlobalDfsStats {
    /// Sum of `max_doc` across all participating segments.
    #[serde(default)]
    pub max_doc: u64,
    /// Sum of root document counts (excluding nested children) across all participating segments.
    #[serde(default)]
    pub root_doc_count: u64,
    /// Per-field collection stats keyed by field name.
    #[serde(default)]
    pub fields: BTreeMap<String, GlobalFieldStats>,
    /// Per-term stats in deterministic `(field, term)` order; zero entries are omitted.
    #[serde(default)]
    pub terms: Vec<GlobalTermKeyStats>,
}

impl GlobalDfsStats {
    /// Collects field and term statistics for `fields` and `terms` across `segments` scoped to
    /// `sec`. Pass `include_doc_counts = false` for follow-up fill rounds so `max_doc` and
    /// `root_doc_count` are not double-counted when merged.
    pub fn collect_from_segments(
        segments: &[&dyn SegmentReader],
        sec: &SecurityContext,
        fields: &[String],
        terms: &[(String, Vec<u8>)],
        include_doc_counts: bool,
    ) -> QuorixResult<Self> {
        let mut out = Self::default();
        if include_doc_counts {
            let priv_token =
                InternalSystemPrivilege::acquire_audited_internal("quorix-query::shard_stats");
            out.max_doc = segments
                .iter()
                .map(|seg| u64::from(seg.doc_count_internal(&priv_token)))
                .sum();
            out.root_doc_count = segments
                .iter()
                .map(|seg| {
                    if let Some(bj) = seg.block_join(sec)
                        && let Some(pb) = bj.parent_bitset(0)
                    {
                        u64::from(pb.as_view().count_ones())
                    } else {
                        u64::from(seg.doc_count_internal(&priv_token))
                    }
                })
                .sum();
        }
        let unique_fields: BTreeSet<&str> = fields
            .iter()
            .map(String::as_str)
            .chain(terms.iter().map(|(field, _)| field.as_str()))
            .collect();
        for field in unique_fields {
            let mut entry = GlobalFieldStats::default();
            let mut saw_field = false;
            let is_join_link = is_join_link_field(field);
            for seg in segments {
                let Some(fid) = seg.field_id_by_name(field, sec) else {
                    continue;
                };
                saw_field = true;
                let info = seg.field_info(fid, sec);
                let is_const = info
                    .as_ref()
                    .is_some_and(|i| is_constant_score_field_type(&i.field_type));
                let is_boolean = info.as_ref().is_some_and(|i| i.field_type == "boolean");
                let info_sim = info.as_ref().and_then(|i| i.similarity.as_deref());
                if is_const {
                    entry.has_constant = true;
                } else {
                    entry.has_text = true;
                }
                if let Some(stats) = seg.field_bm25_stats(fid, sec) {
                    if !entry.has_bm25_stats {
                        entry.has_bm25_stats = true;
                        entry.first_similarity = info_sim.map(str::to_owned);
                    }
                    if is_const {
                        entry.const_doc_count =
                            entry.const_doc_count.saturating_add(stats.doc_count);
                        entry.const_sum_total_term_freq = entry
                            .const_sum_total_term_freq
                            .saturating_add(stats.sum_total_term_freq);
                    } else {
                        if !entry.has_text_bm25 {
                            entry.has_text_bm25 = true;
                            entry.text_similarity = info_sim.map(str::to_owned);
                        }
                        entry.text_doc_count = entry.text_doc_count.saturating_add(stats.doc_count);
                        entry.text_sum_total_term_freq = entry
                            .text_sum_total_term_freq
                            .saturating_add(stats.sum_total_term_freq);
                    }
                }
                if is_boolean {
                    let mut seg_docs = 0_u64;
                    if let Some(dict) = seg.term_dict(fid, sec) {
                        for term in [b"true".as_slice(), b"false".as_slice()] {
                            if let Some(meta) = dict.seek_exact(term)? {
                                seg_docs = seg_docs.saturating_add(u64::from(meta.doc_freq));
                            }
                        }
                    }
                    let seg_max_doc = u64::from(seg.effective_live_docs(sec).max_doc());
                    let prev = entry.boolean_doc_count.unwrap_or(0);
                    entry.boolean_doc_count = Some(prev.saturating_add(seg_docs.min(seg_max_doc)));
                }
                if is_join_link && let Some(dict) = seg.term_dict(fid, sec) {
                    let mut total = entry.join_link_doc_count.unwrap_or(0);
                    let mut iter = dict.iter_all();
                    while let Some((_, meta)) = iter.next_ref()? {
                        total = total.saturating_add(u64::from(meta.doc_freq));
                    }
                    entry.join_link_doc_count = Some(total);
                }
            }
            if saw_field {
                out.fields.insert(field.to_owned(), entry);
            }
        }
        let mut term_map: BTreeMap<(String, Vec<u8>), GlobalTermEntry> = BTreeMap::new();
        for (field, term) in terms {
            let key = (field.clone(), term.clone());
            if term_map.contains_key(&key) {
                continue;
            }
            let mut stats = GlobalTermEntry::default();
            for seg in segments {
                let Some(fid) = seg.field_id_by_name(field, sec) else {
                    continue;
                };
                let is_const = seg
                    .field_info(fid, sec)
                    .is_some_and(|i| is_constant_score_field_type(&i.field_type));
                let Some(dict) = seg.term_dict(fid, sec) else {
                    continue;
                };
                if let Some(meta) = dict.seek_exact(term)? {
                    if is_const {
                        stats.const_doc_freq = stats
                            .const_doc_freq
                            .saturating_add(u64::from(meta.doc_freq));
                        stats.const_total_term_freq = stats
                            .const_total_term_freq
                            .saturating_add(meta.total_term_freq);
                    } else {
                        stats.text_doc_freq =
                            stats.text_doc_freq.saturating_add(u64::from(meta.doc_freq));
                        stats.text_total_term_freq = stats
                            .text_total_term_freq
                            .saturating_add(meta.total_term_freq);
                    }
                }
            }
            if !stats.is_zero() {
                term_map.insert(key, stats);
            }
        }
        out.terms = term_map
            .into_iter()
            .map(|((field, term), stats)| GlobalTermKeyStats { field, term, stats })
            .collect();
        Ok(out)
    }

    /// Merges another node's full DFS reply, including `max_doc` and `root_doc_count`.
    pub fn merge_node(&mut self, other: &Self) {
        self.max_doc = self.max_doc.saturating_add(other.max_doc);
        self.root_doc_count = self.root_doc_count.saturating_add(other.root_doc_count);
        self.merge_stats_only(other);
    }

    /// Merges only field and term statistics from `other` (used for follow-up fill replies).
    pub fn merge_stats_only(&mut self, other: &Self) {
        for (field, incoming) in &other.fields {
            let entry = self.fields.entry(field.clone()).or_default();
            if !entry.has_bm25_stats && incoming.has_bm25_stats {
                entry.has_bm25_stats = true;
                entry
                    .first_similarity
                    .clone_from(&incoming.first_similarity);
            }
            if !entry.has_text_bm25 && incoming.has_text_bm25 {
                entry.has_text_bm25 = true;
                entry.text_similarity.clone_from(&incoming.text_similarity);
            }
            entry.has_text |= incoming.has_text;
            entry.has_constant |= incoming.has_constant;
            entry.text_doc_count = entry.text_doc_count.saturating_add(incoming.text_doc_count);
            entry.text_sum_total_term_freq = entry
                .text_sum_total_term_freq
                .saturating_add(incoming.text_sum_total_term_freq);
            entry.const_doc_count = entry
                .const_doc_count
                .saturating_add(incoming.const_doc_count);
            entry.const_sum_total_term_freq = entry
                .const_sum_total_term_freq
                .saturating_add(incoming.const_sum_total_term_freq);
            if let Some(count) = incoming.boolean_doc_count {
                let prev = entry.boolean_doc_count.unwrap_or(0);
                entry.boolean_doc_count = Some(prev.saturating_add(count));
            }
            if let Some(count) = incoming.join_link_doc_count {
                let prev = entry.join_link_doc_count.unwrap_or(0);
                entry.join_link_doc_count = Some(prev.saturating_add(count));
            }
        }
        if other.terms.is_empty() {
            return;
        }
        let mut merged: BTreeMap<(String, Vec<u8>), GlobalTermEntry> =
            std::mem::take(&mut self.terms)
                .into_iter()
                .map(|item| ((item.field, item.term), item.stats))
                .collect();
        for item in &other.terms {
            merged
                .entry((item.field.clone(), item.term.clone()))
                .or_default()
                .merge_from(&item.stats);
        }
        self.terms = merged
            .into_iter()
            .filter(|(_, stats)| !stats.is_zero())
            .map(|((field, term), stats)| GlobalTermKeyStats { field, term, stats })
            .collect();
    }
}

#[derive(Default)]
struct DfsNeedsRecorder {
    fields: BTreeSet<String>,
    terms: BTreeSet<(String, Vec<u8>)>,
}

impl DfsNeedsRecorder {
    fn record_field(&mut self, field: &str) {
        if !self.fields.contains(field) {
            self.fields.insert(field.to_owned());
        }
    }

    fn record_term(&mut self, field: &str, term: &[u8]) {
        self.record_field(field);
        let key = (field.to_owned(), term.to_vec());
        self.terms.insert(key);
    }
}

/// The fields, and the `(field, term)` pairs, whose statistics a query needs.
pub type DfsNeeds = (Vec<String>, Vec<(String, Vec<u8>)>);

/// Records every field and `(field, term)` whose statistics `query` reads on `segments`.
pub fn collect_dfs_needs(
    query: &Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    options: QueryExecOptions,
    include_unfolded: bool,
) -> QuorixResult<DfsNeeds> {
    let recorder = RefCell::new(DfsNeedsRecorder::default());
    let mut shard_stats = ShardStatsView::from_segments(segments, sec).with_recorder(&recorder);
    shard_stats.bm25 = options.bm25;
    let optimized = if options.enable_cbo {
        optimize_query(query.clone(), &shard_stats)
    } else {
        query.clone()
    };
    let plan = fold_plan_boosts(
        lower_multi_field_queries(optimized, &mut shard_stats, segments, sec, analyzers)?,
        segments,
        sec,
        analyzers,
    );
    let mut field_stat_cache = HashMap::new();
    let mut term_stat_cache = HashMap::new();
    collect_plan_stats(
        &plan,
        &mut shard_stats,
        segments,
        sec,
        analyzers,
        &mut field_stat_cache,
        &mut term_stat_cache,
    )?;
    if include_unfolded {
        let unfolded =
            lower_multi_field_queries(query.clone(), &mut shard_stats, segments, sec, analyzers)?;
        collect_plan_stats(
            &unfolded,
            &mut shard_stats,
            segments,
            sec,
            analyzers,
            &mut field_stat_cache,
            &mut term_stat_cache,
        )?;
    }
    let recorded = recorder.into_inner();
    Ok((
        recorded.fields.into_iter().collect(),
        recorded.terms.into_iter().collect(),
    ))
}

/// Shard-level field and term statistics aggregated across all segments in a shard.
///
/// Mirrors Lucene `IndexReader` semantics via [`ShardFieldStats::from_segment_stats`] so BM25
/// scores across multi-segment shards match OpenSearch 3.10.1 (`< 1e-5`).
#[derive(Clone)]
pub struct ShardStatsView<'a> {
    segments: Vec<&'a dyn SegmentReader>,
    sec: &'a SecurityContext,
    max_doc: u64,
    root_doc_count: u64,
    field_stats: FastHashMap<String, ShardFieldStats>,
    seg_term_metas: FastHashMap<SegTermMetaKey, Option<TermMeta>>,
    /// Also counts segments that score a field by a constant, see [`Self::with_every_field_type`].
    every_field_type: bool,
    /// Segments whose mapping decides the similarity of a field, when the statistics come from
    /// more indices than the ones that are scored.
    similarity_segments: Vec<&'a dyn SegmentReader>,
    /// Pre-collected cluster-wide statistics when executing `dfs_query_then_fetch` across nodes.
    global: Option<&'a GlobalDfsStats>,
    global_terms: FastHashMap<(String, Vec<u8>), GlobalTermEntry>,
    recorder: Option<&'a RefCell<DfsNeedsRecorder>>,
    /// Occurrences of the term the last document frequency lookup was for.
    last_term_total_freq: u64,
    /// Scoring parameters of the query that is being lowered, for the joins it resolves.
    bm25: Bm25Params,
}

impl std::fmt::Debug for ShardStatsView<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShardStatsView")
            .field("segment_count", &self.segments.len())
            .field("global", &self.global.is_some())
            .field("max_doc", &self.max_doc)
            .field("root_doc_count", &self.root_doc_count)
            .field("cached_fields", &self.field_stats.len())
            .finish()
    }
}

impl<'a> ShardStatsView<'a> {
    /// Collects shard statistics from `segments` scoped to `sec`.
    #[must_use]
    pub fn from_segments(segments: &[&'a dyn SegmentReader], sec: &'a SecurityContext) -> Self {
        let priv_token =
            InternalSystemPrivilege::acquire_audited_internal("quorix-query::shard_stats");
        let max_doc = segments
            .iter()
            .map(|seg| u64::from(seg.doc_count_internal(&priv_token)))
            .sum();
        let root_doc_count = segments
            .iter()
            .map(|seg| {
                if let Some(bj) = seg.block_join(sec)
                    && let Some(pb) = bj.parent_bitset(0)
                {
                    u64::from(pb.as_view().count_ones())
                } else {
                    u64::from(seg.doc_count_internal(&priv_token))
                }
            })
            .sum();
        Self {
            segments: segments.to_vec(),
            sec,
            max_doc,
            root_doc_count,
            field_stats: FastHashMap::new(),
            seg_term_metas: FastHashMap::new(),
            every_field_type: false,
            similarity_segments: Vec::new(),
            global: None,
            global_terms: FastHashMap::new(),
            recorder: None,
            last_term_total_freq: 0,
            bm25: Bm25Params::default(),
        }
    }

    /// Creates a view backed by pre-collected cluster-wide [`GlobalDfsStats`], keeping local
    /// `segments` only for per-field similarity lookup.
    #[must_use]
    pub fn from_global_stats(
        segments: &[&'a dyn SegmentReader],
        sec: &'a SecurityContext,
        global: &'a GlobalDfsStats,
    ) -> Self {
        let mut global_terms = FastHashMap::with_capacity(global.terms.len());
        for item in &global.terms {
            global_terms.insert((item.field.clone(), item.term.clone()), item.stats.clone());
        }
        Self {
            segments: Vec::new(),
            sec,
            max_doc: global.max_doc,
            root_doc_count: global.root_doc_count,
            field_stats: FastHashMap::new(),
            seg_term_metas: FastHashMap::new(),
            every_field_type: false,
            similarity_segments: segments.to_vec(),
            global: Some(global),
            global_terms,
            recorder: None,
            last_term_total_freq: 0,
            bm25: Bm25Params::default(),
        }
    }

    fn with_recorder(mut self, recorder: &'a RefCell<DfsNeedsRecorder>) -> Self {
        self.recorder = Some(recorder);
        self
    }

    fn record_field(&self, field: &str) {
        if let Some(recorder) = self.recorder {
            recorder.borrow_mut().record_field(field);
        }
    }

    fn record_term(&self, field: &str, term: &[u8]) {
        if let Some(recorder) = self.recorder {
            recorder.borrow_mut().record_term(field, term);
        }
    }

    /// Takes the similarity of every field from `segments` instead of the statistics segments.
    #[must_use]
    fn with_similarity_from(
        mut self,
        segments: &[&'a dyn SegmentReader],
        stats_segments: &[&dyn SegmentReader],
    ) -> Self {
        if segments.len() != stats_segments.len() {
            self.similarity_segments = segments.to_vec();
        }
        self
    }

    /// Returns aggregated shard-level [`ShardFieldStats`] for `field`, caching the result.
    pub fn field_stats(&mut self, field: &str) -> ShardFieldStats {
        self.record_field(field);
        if !self.every_field_type
            && let Some(&cached) = self.field_stats.get(field)
        {
            return cached;
        }
        if let Some(global) = self.global {
            let entry = global.fields.get(field);
            let mixed = self.mixed_scoring(field);
            let (doc_count, sum_ttf) = match entry {
                Some(e) if mixed => (e.text_doc_count, e.text_sum_total_term_freq),
                Some(e) => (
                    e.text_doc_count.saturating_add(e.const_doc_count),
                    e.text_sum_total_term_freq
                        .saturating_add(e.const_sum_total_term_freq),
                ),
                None => (0, 0),
            };
            let mut similarity = crate::bm25::FieldSimilarity::default();
            let mut similarity_set = false;
            for seg in &self.similarity_segments {
                if let Some(fid) = seg.field_id_by_name(field, self.sec) {
                    similarity_set = true;
                    if let Some(text) = seg
                        .field_info(fid, self.sec)
                        .and_then(|info| info.similarity.as_deref())
                    {
                        similarity = crate::bm25::FieldSimilarity::from_segment_string(text);
                    }
                    break;
                }
            }
            if !similarity_set
                && let Some(e) = entry
                && let Some(text) = if mixed {
                    e.text_similarity.as_deref()
                } else {
                    e.first_similarity.as_deref()
                }
            {
                similarity = crate::bm25::FieldSimilarity::from_segment_string(text);
            }
            let agg = ShardFieldStats::new(doc_count, i64::try_from(sum_ttf).unwrap_or(i64::MAX))
                .with_similarity(similarity);
            if !self.every_field_type {
                self.field_stats.insert(field.to_owned(), agg);
            }
            return agg;
        }
        let mixed = self.mixed_scoring(field);
        let mut per_seg = Vec::with_capacity(self.segments.len());
        let mut similarity = crate::bm25::FieldSimilarity::default();
        let mut similarity_set = false;
        let own = if self.similarity_segments.is_empty() {
            &self.segments
        } else {
            &self.similarity_segments
        };
        for seg in own {
            if let Some(fid) = seg.field_id_by_name(field, self.sec) {
                similarity_set = true;
                if let Some(text) = seg
                    .field_info(fid, self.sec)
                    .and_then(|info| info.similarity.as_deref())
                {
                    similarity = crate::bm25::FieldSimilarity::from_segment_string(text);
                }
                break;
            }
        }
        for seg in &self.segments {
            if let Some(fid) = seg.field_id_by_name(field, self.sec)
                && !(mixed && self.constant_scored(*seg, fid))
                && let Some(stats) = seg.field_bm25_stats(fid, self.sec)
            {
                if !similarity_set
                    && per_seg.is_empty()
                    && let Some(text) = seg
                        .field_info(fid, self.sec)
                        .and_then(|info| info.similarity.as_deref())
                {
                    similarity = crate::bm25::FieldSimilarity::from_segment_string(text);
                }
                per_seg.push(stats);
            }
        }
        let agg = ShardFieldStats::from_segment_stats(per_seg).with_similarity(similarity);
        if !self.every_field_type {
            self.field_stats.insert(field.to_owned(), agg);
        }
        agg
    }

    /// `true` when `field` is scored by text statistics in some of the shared segments and by a
    /// constant (`keyword`, numbers, dates) in others. The constant ones take no part in the
    /// statistics of scored terms then: neither their documents nor their terms count.
    fn mixed_scoring(&self, field: &str) -> bool {
        if self.every_field_type {
            return false;
        }
        if let Some(global) = self.global {
            return global
                .fields
                .get(field)
                .is_some_and(|e| e.has_text && e.has_constant);
        }
        // Only segments of several indices can map a field differently.
        if self.similarity_segments.is_empty() {
            return false;
        }
        let (mut text, mut constant) = (false, false);
        for seg in &self.segments {
            if let Some(fid) = seg.field_id_by_name(field, self.sec) {
                if self.constant_scored(*seg, fid) {
                    constant = true;
                } else {
                    text = true;
                }
            }
        }
        text && constant
    }

    fn constant_scored(&self, seg: &dyn SegmentReader, fid: quorix_common::FieldId) -> bool {
        seg.field_info(fid, self.sec)
            .is_some_and(|info| is_constant_score_field_type(&info.field_type))
    }

    /// Runs `collect` with the statistics of all segments, also of those where the field is
    /// scored by a constant: spans and expanded patterns score their terms everywhere.
    pub(crate) fn with_every_field_type<T>(&mut self, collect: impl FnOnce(&mut Self) -> T) -> T {
        self.every_field_type = true;
        let out = collect(self);
        self.every_field_type = false;
        out
    }

    /// Aggregates shard-level `doc_freq` for `(field, term)` across all segments.
    pub fn term_doc_freq_exact(&self, field: &str, term: &[u8]) -> QuorixResult<u64> {
        Ok(self.term_freqs_exact(field, term)?.0)
    }

    /// Documents with the term and occurrences of the term in all segments.
    pub fn term_freqs_exact(&self, field: &str, term: &[u8]) -> QuorixResult<(u64, u64)> {
        self.record_term(field, term);
        if self.global.is_some() {
            let mixed = self.mixed_scoring(field);
            let Some(stats) = self.global_terms.get(&(field.to_owned(), term.to_vec())) else {
                return Ok((0, 0));
            };
            return Ok(if mixed {
                (stats.text_doc_freq, stats.text_total_term_freq)
            } else {
                (
                    stats.text_doc_freq.saturating_add(stats.const_doc_freq),
                    stats
                        .text_total_term_freq
                        .saturating_add(stats.const_total_term_freq),
                )
            });
        }
        let mixed = self.mixed_scoring(field);
        let mut total = 0_u64;
        let mut total_freq = 0_u64;
        for seg in &self.segments {
            let Some(fid) = seg.field_id_by_name(field, self.sec) else {
                continue;
            };
            if mixed && self.constant_scored(*seg, fid) {
                continue;
            }
            let Some(dict) = seg.term_dict(fid, self.sec) else {
                continue;
            };
            if let Some(meta) = dict.seek_exact(term)? {
                total = total.saturating_add(u64::from(meta.doc_freq));
                total_freq = total_freq.saturating_add(meta.total_term_freq);
            }
        }
        Ok((total, total_freq))
    }

    /// Returns the shared document frequency across all segments for multi-term rewrites, or
    /// `None` when the local segments already match the statistics scope.
    pub(crate) fn shared_doc_freq_for(
        &self,
        field: &str,
        term: &str,
        local_segments: &[&dyn SegmentReader],
    ) -> QuorixResult<Option<u64>> {
        self.record_term(field, term.as_bytes());
        if self.global.is_some() {
            let df = self
                .global_terms
                .get(&(field.to_owned(), term.as_bytes().to_vec()))
                .map_or(0, |s| s.text_doc_freq.saturating_add(s.const_doc_freq));
            return Ok(Some(df));
        }
        if self.segments.len() == local_segments.len() {
            return Ok(None);
        }
        crate::multi_term::shared_doc_freq(field, term, &self.segments, self.sec).map(Some)
    }

    fn term_doc_freq_exact_caching(&mut self, field: &str, term: &[u8]) -> QuorixResult<u64> {
        self.record_term(field, term);
        if self.global.is_some() {
            let (total, total_freq) = self.term_freqs_exact(field, term)?;
            self.last_term_total_freq = total_freq;
            return Ok(total);
        }
        let mixed = self.mixed_scoring(field);
        let mut total = 0_u64;
        let mut total_freq = 0_u64;
        self.last_term_total_freq = 0;
        for seg in &self.segments {
            if mixed
                && seg
                    .field_id_by_name(field, self.sec)
                    .is_some_and(|fid| self.constant_scored(*seg, fid))
            {
                continue;
            }
            let seg_ulid = seg.segment_ulid();
            if let Some(cached) = lookup_seg_term_meta(&self.seg_term_metas, seg_ulid, field, term)
            {
                if let Some(meta) = cached {
                    total = total.saturating_add(u64::from(meta.doc_freq));
                    total_freq = total_freq.saturating_add(meta.total_term_freq);
                }
                continue;
            }
            let Some(fid) = seg.field_id_by_name(field, self.sec) else {
                self.seg_term_metas.insert(
                    SegTermMetaKey {
                        seg_ulid,
                        field: field.to_owned(),
                        term: term.to_vec(),
                    },
                    None,
                );
                continue;
            };
            let Some(dict) = seg.term_dict(fid, self.sec) else {
                self.seg_term_metas.insert(
                    SegTermMetaKey {
                        seg_ulid,
                        field: field.to_owned(),
                        term: term.to_vec(),
                    },
                    None,
                );
                continue;
            };
            let meta = dict.seek_exact(term)?;
            if let Some(m) = meta {
                total = total.saturating_add(u64::from(m.doc_freq));
                total_freq = total_freq.saturating_add(m.total_term_freq);
            }
            self.seg_term_metas.insert(
                SegTermMetaKey {
                    seg_ulid,
                    field: field.to_owned(),
                    term: term.to_vec(),
                },
                meta,
            );
        }
        self.last_term_total_freq = total_freq;
        Ok(total)
    }

    /// Counts live documents that have a value indexed in a `boolean` field across all segments.
    ///
    /// Boolean fields omit BM25 length norms, so `field_bm25_stats` returns `doc_count == 0`.
    /// Returning the true per-field document count aligns `term` BM25 IDF with OpenSearch 3.10.1.
    pub fn boolean_field_doc_count(&self, field: &str) -> QuorixResult<Option<u64>> {
        self.record_field(field);
        if let Some(global) = self.global {
            return Ok(global.fields.get(field).and_then(|e| e.boolean_doc_count));
        }
        let mut is_boolean = false;
        let mut total = 0_u64;
        for seg in &self.segments {
            let Some(fid) = seg.field_id_by_name(field, self.sec) else {
                continue;
            };
            let Some(info) = seg.field_info(fid, self.sec) else {
                continue;
            };
            if info.field_type != "boolean" {
                continue;
            }
            is_boolean = true;
            if let Some(dict) = seg.term_dict(fid, self.sec) {
                let mut seg_docs = 0_u64;
                for term in [b"true".as_slice(), b"false".as_slice()] {
                    if let Some(meta) = dict.seek_exact(term)? {
                        seg_docs = seg_docs.saturating_add(u64::from(meta.doc_freq));
                    }
                }
                let seg_max_doc = u64::from(seg.effective_live_docs(self.sec).max_doc());
                total = total.saturating_add(seg_docs.min(seg_max_doc));
            }
        }
        Ok(is_boolean.then_some(total))
    }

    /// Documents that carry a hidden join link field: each holds exactly one term of it, so the
    /// document frequencies of all terms add up to the count. `None` for any other field.
    pub fn join_link_doc_count(&self, field: &str) -> QuorixResult<Option<u64>> {
        if !is_join_link_field(field) {
            return Ok(None);
        }
        self.record_field(field);
        if let Some(global) = self.global {
            return Ok(global.fields.get(field).and_then(|e| e.join_link_doc_count));
        }
        let mut total = 0_u64;
        for seg in &self.segments {
            let Some(fid) = seg.field_id_by_name(field, self.sec) else {
                continue;
            };
            let Some(dict) = seg.term_dict(fid, self.sec) else {
                continue;
            };
            let mut iter = dict.iter_all();
            while let Some((_, meta)) = iter.next_ref()? {
                total = total.saturating_add(u64::from(meta.doc_freq));
            }
        }
        Ok(Some(total))
    }

    /// Returns the total document count across all segments in this shard view.
    #[must_use]
    pub const fn max_doc(&self) -> u64 {
        self.max_doc
    }

    /// Returns the root-level document count across all segments, excluding nested child docs.
    #[must_use]
    pub const fn root_doc_count(&self) -> u64 {
        self.root_doc_count
    }
}

impl QueryCostStats for ShardStatsView<'_> {
    fn max_doc(&self) -> u64 {
        self.max_doc
    }

    fn term_doc_freq(&self, field: &str, value: &TermValue) -> Option<u64> {
        let term = value.as_term_string();
        if self.global.is_none() {
            let mut saw_any = false;
            let mut total = 0_u64;
            for seg in &self.segments {
                let Some(fid) = seg.field_id_by_name(field, self.sec) else {
                    continue;
                };
                if let Some(dict) = seg.term_dict(fid, self.sec) {
                    saw_any = true;
                    if let Ok(Some(meta)) = dict.seek_exact(term.as_bytes()) {
                        total = total.saturating_add(u64::from(meta.doc_freq));
                    }
                    continue;
                }
                let bkd = seg.bkd_tree(fid, self.sec)?;
                bkd.point_count_shortcut()?;
                let bkd_q = term_value_to_bkd_exact(value, bkd.key_kind())?;
                saw_any = true;
                total = total.saturating_add(bkd.count_range(&bkd_q).ok()?);
            }
            return saw_any.then_some(total).or(Some(0));
        }
        self.term_doc_freq_exact(field, term.as_bytes()).ok()
    }

    fn range_doc_freq(&self, field: &str, lower: &RangeBound, upper: &RangeBound) -> Option<u64> {
        if self.global.is_some() {
            return None;
        }
        let q = RangeQuery {
            field: field.to_owned(),
            lower: lower.clone(),
            upper: upper.clone(),
            boost: 1.0,
            relation: crate::dsl::RangeRelation::Intersects,
        };
        let mut saw_any = false;
        let mut total = 0_u64;
        for seg in &self.segments {
            let Some(fid) = seg.field_id_by_name(field, self.sec) else {
                continue;
            };
            let (norm, touches_zero) = normalize_range_for_segment(&q, fid, *seg, self.sec)?;
            if touches_zero {
                return None;
            }
            let bkd = seg.bkd_tree(fid, self.sec)?;
            bkd.point_count_shortcut()?;
            let bkd_q = norm.to_bkd_query(bkd.key_kind())?;
            saw_any = true;
            total = total.saturating_add(bkd.count_range(&bkd_q).ok()?);
        }
        saw_any.then_some(total)
    }

    fn exists_doc_freq(&self, field: &str) -> Option<u64> {
        self.record_field(field);
        if let Some(global) = self.global {
            return global
                .fields
                .get(field)
                .filter(|e| e.has_bm25_stats)
                .map(|e| e.text_doc_count.saturating_add(e.const_doc_count));
        }
        let mut total = 0_u64;
        let mut saw_any = false;
        for seg in &self.segments {
            if let Some(fid) = seg.field_id_by_name(field, self.sec)
                && let Some(stats) = seg.field_bm25_stats(fid, self.sec)
            {
                saw_any = true;
                total = total.saturating_add(stats.doc_count);
            }
        }
        saw_any.then_some(total)
    }
}

/// Configuration for [`execute_query_on_shard`] and [`execute_query_on_segment`].
#[derive(Debug, Clone, Copy)]
pub struct QueryExecOptions {
    /// Okapi BM25 parameters (defaults to Lucene 10 `k1 = 1.2, b = 0.75`).
    pub bm25: Bm25Params,
    /// Whether to run [`optimize_query`] before execution (default `true`).
    pub enable_cbo: bool,
    /// Set to `true` when the caller has already checked/rewritten `knn` for this shard, so
    /// non-k-NN queries pay neither a second tree walk nor a clone.
    pub knn_checked: bool,
}

impl Default for QueryExecOptions {
    fn default() -> Self {
        Self {
            bm25: Bm25Params::default(),
            enable_cbo: true,
            knn_checked: false,
        }
    }
}

/// Executes `query` across all segments in a shard using shard-level BM25 statistics.
pub fn execute_query_on_shard(
    query: &Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    options: QueryExecOptions,
) -> QuorixResult<QueryExecutionResult> {
    if let Query::Pinned(p) = query {
        return crate::specialized::execute_pinned_on_shard(p, segments, sec, analyzers, options);
    }
    if let Some((ids, boost)) = ids_query_constant_boost(query) {
        return Ok(execute_ids_on_shard(ids, boost, segments, sec));
    }
    let rewritten_opt = if options.knn_checked {
        None
    } else {
        let cancel = CancellationToken::new();
        crate::knn_rewrite::rewrite_knn_if_needed(
            query,
            &crate::knn_rewrite::KnnRewriteContext {
                segments,
                sec,
                analyzers,
                cancel: &cancel,
                breakers: None,
                keep_explain_meta: false,
                index_ef_search: None,
            },
        )?
    };
    let effective_query = rewritten_opt.as_ref().unwrap_or(query);
    let mut shard_stats = ShardStatsView::from_segments(segments, sec);
    let optimized = if options.enable_cbo {
        optimize_query(effective_query.clone(), &shard_stats)
    } else {
        effective_query.clone()
    };
    shard_stats.bm25 = options.bm25;
    let plan = fold_plan_boosts(
        lower_multi_field_queries(optimized, &mut shard_stats, segments, sec, analyzers)?,
        segments,
        sec,
        analyzers,
    );

    let mut result = QueryExecutionResult::default();
    let priv_token = InternalSystemPrivilege::acquire_audited_internal("quorix-query::exec_shard");

    // Pre-cache BM25 field & term statistics for all fields referenced in the plan.
    let mut field_stat_cache: HashMap<String, ShardFieldStats> = HashMap::new();
    let mut term_stat_cache: HashMap<(String, Vec<u8>), (ShardFieldStats, u64)> = HashMap::new();
    collect_plan_stats(
        &plan,
        &mut shard_stats,
        segments,
        sec,
        analyzers,
        &mut field_stat_cache,
        &mut term_stat_cache,
    )?;
    apply_shard_stats(&mut field_stat_cache, &mut term_stat_cache);

    for (seg_idx, &segment) in segments.iter().enumerate() {
        result.stats.segments_searched = result.stats.segments_searched.saturating_add(1);
        let max_doc = segment.doc_count_internal(&priv_token);
        if max_doc == 0 {
            continue;
        }
        let seg_ulid = segment.segment_ulid();
        let live_docs = segment.effective_live_docs(sec);

        let mut base_doc = 0_u32;
        let mut range_bitsets: FastHashMap<RangeCacheKey, Arc<FixedBitset>> = FastHashMap::new();
        let mut term_bitsets: FastHashMap<TermFilterCacheKey, Arc<FixedBitset>> =
            FastHashMap::new();
        let mut shape_bitsets: FastHashMap<ShapeCacheKey, Arc<FixedBitset>> = FastHashMap::new();
        let mut phrase_cache = PhraseCursorCache::new();
        let mut match_cache = MatchCursorCache::new();
        let resolved_plan = ResolvedSegmentPlan::resolve(
            &plan,
            segment,
            sec,
            analyzers,
            true,
            &term_stat_cache,
            &shard_stats.seg_term_metas,
            options.bm25,
            None,
            None,
        )?;
        match_cache
            .resolved_cursors
            .resize_with(resolved_plan.matches.len(), Vec::new);
        phrase_cache.resize_resolved(resolved_plan.phrases.len());
        let mut scratch = WindowScratch::new();
        let mut out_scores = ScoreBuffer::new();
        let clean_masked_scores = query_only_writes_masked_scores(&plan);
        let mut live_mask = SelectionMask::new_empty();
        let mut out_mask = SelectionMask::new_empty();
        while base_doc < max_doc {
            result.stats.windows_evaluated = result.stats.windows_evaluated.saturating_add(1);
            live_mask.clear_all();
            let valid = valid_docs_in_window(base_doc, max_doc);
            let active_live = live_mask.fill_from_effective_live_docs(&live_docs, base_doc);
            if active_live > 0 {
                let tail = valid_tail_mask(valid);
                live_mask.and_assign(&tail);
                if !live_mask.is_empty() {
                    out_mask.clear_all();
                    let mut ctx = ExecCtx {
                        segment,
                        sec,
                        analyzers,
                        bm25: options.bm25,
                        field_stat_cache: &field_stat_cache,
                        term_stat_cache: &term_stat_cache,
                        shared_range_bitsets: None,
                        shared_term_bitsets: None,
                        range_bitsets: &mut range_bitsets,
                        term_bitsets: &mut term_bitsets,
                        shape_bitsets: &mut shape_bitsets,
                        phrase_cache: &mut phrase_cache,
                        match_cache: &mut match_cache,
                        resolved_plan: Some(&resolved_plan),
                        scratch: &mut scratch,
                        competitive_pruning: None,
                        cancel: None,
                        max_doc,
                        stats: &mut result.stats,
                    };
                    eval_query_window(
                        &plan,
                        base_doc,
                        &live_mask,
                        true,
                        &mut out_mask,
                        &mut out_scores,
                        &mut ctx,
                    )?;
                    if !out_mask.is_empty() {
                        out_mask.for_each_active(|rel| {
                            let doc_id = base_doc + u32::from(rel);
                            result.hits.push(SearchHit {
                                segment_index: seg_idx,
                                segment_ulid: seg_ulid,
                                doc_id,
                                score: out_scores.0[rel as usize],
                            });
                            if clean_masked_scores {
                                out_scores.0[rel as usize] = 0.0;
                            }
                        });
                        if !clean_masked_scores {
                            out_scores.clear();
                        }
                    } else if !clean_masked_scores {
                        out_scores.clear();
                    }
                }
            }
            match base_doc.checked_add(MICRO_BATCH_DOCS as u32) {
                Some(next) => base_doc = next,
                None => break,
            }
        }
    }

    let hit_rank = |a: &SearchHit, b: &SearchHit| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.segment_index.cmp(&b.segment_index))
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    };
    // Result hits are emitted in `(segment_index ASC, doc_id ASC)` order; constant-score and
    // doc-ordered queries are already sorted, so skip the O(n log n) sort.
    if !result
        .hits
        .is_sorted_by(|a, b| hit_rank(a, b) != std::cmp::Ordering::Greater)
    {
        result.hits.sort_by(hit_rank);
    }
    result.stats.docs_matched = result.hits.len() as u64;
    Ok(result)
}

/// Convenience wrapper executing `query` on a single segment.
pub fn execute_query_on_segment(
    query: &Query,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    options: QueryExecOptions,
) -> QuorixResult<QueryExecutionResult> {
    execute_query_on_shard(query, &[segment], sec, analyzers, options)
}

/// Returns `true` when the documents matched by `query` can depend on relevance scores, so only
/// the scoring executor reproduces them exactly.
///
/// `pinned`, `script_score`, `knn` and `neural` build their match set from scores or per-hit
/// state and `function_score` filters on `min_score`.
fn query_needs_scored_execution(query: &Query) -> bool {
    match query {
        Query::Pinned(_) | Query::ScriptScore(_) | Query::Knn(_) | Query::Neural(_) => true,
        Query::FunctionScore(q) => {
            q.min_score.is_some()
                || query_needs_scored_execution(&q.query)
                || q.functions
                    .iter()
                    .any(|f| f.filter.as_ref().is_some_and(query_needs_scored_execution))
        }
        Query::Bool(b) => b
            .must
            .iter()
            .chain(&b.filter)
            .chain(&b.should)
            .chain(&b.must_not)
            .any(query_needs_scored_execution),
        Query::ConstantScore(q) => query_needs_scored_execution(&q.filter),
        Query::Boosting(q) => {
            query_needs_scored_execution(&q.positive) || query_needs_scored_execution(&q.negative)
        }
        Query::DisMax(q) => q.queries.iter().any(query_needs_scored_execution),
        Query::Nested(q) => query_needs_scored_execution(&q.query),
        Query::HasChild(q) => query_needs_scored_execution(&q.query),
        Query::HasParent(q) => query_needs_scored_execution(&q.query),
        Query::Hybrid(q) => {
            q.queries.iter().any(query_needs_scored_execution)
                || q.filter
                    .as_deref()
                    .is_some_and(query_needs_scored_execution)
        }
        _ => false,
    }
}

/// Returns `true` when `plan` only contains nodes that never read BM25 term or field statistics
/// while no scores are requested, so collecting them can be skipped.
fn plan_is_stat_free(plan: &Query) -> bool {
    match plan {
        Query::MatchAll(_)
        | Query::MatchNone(_)
        | Query::Range(_)
        | Query::Term(_)
        | Query::Ids(_)
        | Query::KnnResolved(_) => true,
        Query::ConstantScore(q) => plan_is_stat_free(&q.filter),
        Query::Bool(b) => b
            .must
            .iter()
            .chain(&b.filter)
            .chain(&b.should)
            .chain(&b.must_not)
            .all(plan_is_stat_free),
        _ => false,
    }
}

/// Executes `query` on one segment and returns the matching documents as a bitset together with
/// the execution statistics.
///
/// The matching set is identical to the hits of [`execute_query_on_segment`] (live, DLS-permitted
/// documents only), but no per-hit state is built: windows are evaluated without scores and their
/// masks are copied into the result words, and plans made of range / term / `match_all` filters
/// combine the cached whole-segment filter bitsets word by word. A lone range filter on a segment
/// without deletions or DLS returns the cached bitset itself.
///
/// Queries whose match set depends on scores or per-hit state (`pinned`, `script_score`, `knn`,
/// Whole-segment match result returned by [`execute_query_filter_match`], avoiding a dense
/// bitset allocation when every live document or no document matches.
#[derive(Debug, Clone)]
pub enum SegmentFilterMatch {
    /// Zero live documents match.
    Empty,
    /// Every live (and DLS-permitted) document of the segment matches.
    All,
    /// Only documents whose bit is set in the bitset match (already intersected with live docs).
    Bitset(Arc<FixedBitset>),
}

/// Executes a non-scored filter query over `segment`, returning [`SegmentFilterMatch::Empty`] or
/// [`SegmentFilterMatch::All`] without allocating a bitset whenever possible.
pub fn execute_query_filter_match(
    query: &Query,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    options: QueryExecOptions,
) -> QuorixResult<(SegmentFilterMatch, QueryExecutionStats)> {
    let priv_token = InternalSystemPrivilege::acquire_audited_internal("quorix-query::exec_bitset");
    let max_doc = segment.doc_count_internal(&priv_token);
    let live_docs = segment.effective_live_docs(sec);
    let len_bits = max_doc.max(live_docs.max_doc());

    if query_needs_scored_execution(query) {
        let res = execute_query_on_segment(query, segment, sec, analyzers, options)?;
        if res.hits.is_empty() {
            return Ok((SegmentFilterMatch::Empty, res.stats));
        }
        let len = res
            .hits
            .iter()
            .map(|h| h.doc_id.saturating_add(1))
            .max()
            .unwrap_or(0)
            .max(len_bits);
        let mut bits = FixedBitset::new_empty(len);
        for hit in &res.hits {
            bits.set(hit.doc_id);
        }
        return Ok((SegmentFilterMatch::Bitset(Arc::new(bits)), res.stats));
    }

    let mut shard_stats = ShardStatsView::from_segments(&[segment], sec);
    let optimized = if options.enable_cbo {
        optimize_query(query.clone(), &shard_stats)
    } else {
        query.clone()
    };
    shard_stats.bm25 = options.bm25;
    let plan = fold_plan_boosts(
        lower_multi_field_queries(optimized, &mut shard_stats, &[segment], sec, analyzers)?,
        &[segment],
        sec,
        analyzers,
    );
    // Only the lowered plan has bounds in the unit of the field; a number for a date field with
    // the format `epoch_second` is still in seconds before.
    if !query_can_match_segment(&plan, segment, sec) {
        return Ok((
            SegmentFilterMatch::Empty,
            QueryExecutionStats {
                segments_searched: 1,
                ..QueryExecutionStats::default()
            },
        ));
    }
    let prepared = if plan_is_stat_free(&plan) {
        PreparedShardPlan {
            plan,
            bm25: options.bm25,
            field_stat_cache: HashMap::new(),
            term_stat_cache: HashMap::new(),
            seg_term_metas: std::mem::take(&mut shard_stats.seg_term_metas),
            request: None,
            only_doc: None,
            breakers: None,
            max_clause_count: current_bool_max_clause_count(),
            nested_target_level: 0,
        }
    } else {
        PreparedShardPlan::from_lowered(
            plan,
            &mut shard_stats,
            &[segment],
            sec,
            analyzers,
            options.bm25,
        )?
    };

    let mut stats = QueryExecutionStats {
        segments_searched: 1,
        ..QueryExecutionStats::default()
    };
    if max_doc == 0 {
        return Ok((SegmentFilterMatch::Empty, stats));
    }

    let fast = match fast_filter_set(&prepared.plan, segment, sec, max_doc, &mut stats) {
        Ok(fast) => fast,
        // The window evaluator never evaluates a segment without visible documents, so it never
        // reports the validation errors the filter bitsets would raise there.
        Err(_) if live_docs.count_ones() == 0 => {
            return Ok((SegmentFilterMatch::Empty, stats));
        }
        Err(e) => return Err(e),
    };
    if let Some(set) = fast {
        return Ok(match set {
            FastSet::Empty => {
                stats.docs_matched = 0;
                (SegmentFilterMatch::Empty, stats)
            }
            FastSet::All => {
                stats.docs_matched = u64::from(live_docs.count_ones());
                if stats.docs_matched == 0 {
                    (SegmentFilterMatch::Empty, stats)
                } else {
                    (SegmentFilterMatch::All, stats)
                }
            }
            FastSet::Bits(_) => {
                let bits = materialize_fast_set(set, &live_docs, max_doc, len_bits)?;
                stats.docs_matched = u64::from(bits.count_ones());
                if stats.docs_matched == 0 {
                    (SegmentFilterMatch::Empty, stats)
                } else {
                    (SegmentFilterMatch::Bitset(bits), stats)
                }
            }
        });
    }

    let mut words = vec![0_u64; words_for_bits(len_bits)];
    let window_count = (max_doc as usize).div_ceil(MICRO_BATCH_DOCS);
    let window_stats = prepared.eval_segment_window_range(
        segment,
        sec,
        analyzers,
        false,
        None,
        0,
        window_count,
        None,
        None,
        None,
        None,
        |base_doc, mask, _| {
            let start = (base_doc >> 6) as usize;
            if let Some(dst) = words.get_mut(start..) {
                let take = dst.len().min(MICRO_BATCH_WORDS);
                dst[..take].copy_from_slice(&mask.0[..take]);
            }
            Ok(())
        },
    )?;
    stats.windows_evaluated = window_stats.windows_evaluated;
    stats.docs_matched = window_stats.docs_matched;
    stats.visited_postings = window_stats.visited_postings;
    stats.bkd_cells_visited = stats
        .bkd_cells_visited
        .saturating_add(window_stats.bkd_cells_visited);
    stats.positions_decoded_docs = window_stats.positions_decoded_docs;
    if stats.docs_matched == 0 {
        return Ok((SegmentFilterMatch::Empty, stats));
    }
    let bits = FixedBitset::from_words(words, len_bits)?;
    Ok((SegmentFilterMatch::Bitset(Arc::new(bits)), stats))
}

/// Evaluates `query` over `segment` and returns the bitset of matching live documents.
///
/// Queries that require scores (`match_all` is fine; `function_score` with `min_score`, ...)
/// run through the scoring executor and the hits are folded into the bitset.
pub fn execute_query_to_bitset(
    query: &Query,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    options: QueryExecOptions,
) -> QuorixResult<(Arc<FixedBitset>, QueryExecutionStats)> {
    let priv_token = InternalSystemPrivilege::acquire_audited_internal("quorix-query::exec_bitset");
    let max_doc = segment.doc_count_internal(&priv_token);
    let live_docs = segment.effective_live_docs(sec);
    let len_bits = max_doc.max(live_docs.max_doc());
    let (matched, stats) = execute_query_filter_match(query, segment, sec, analyzers, options)?;
    let bits = match matched {
        SegmentFilterMatch::Empty => Arc::new(FixedBitset::new_empty(len_bits)),
        SegmentFilterMatch::All => {
            materialize_fast_set(FastSet::All, &live_docs, max_doc, len_bits)?
        }
        SegmentFilterMatch::Bitset(bits) => bits,
    };
    Ok((bits, stats))
}

/// Whole-segment match set assembled from cached filter bitsets.
enum FastSet {
    /// Every document of the segment.
    All,
    /// No document.
    Empty,
    /// Documents whose bit is set.
    Bits(Arc<FixedBitset>),
}

#[inline]
fn bitset_word(bits: &FixedBitset, idx: usize) -> u64 {
    bits.as_words().get(idx).copied().unwrap_or(0)
}

/// Clears every bit `>= max_doc` of `words`.
fn clear_words_from(words: &mut [u64], max_doc: u32) {
    let full = (max_doc >> 6) as usize;
    let rem = max_doc & 63;
    let first_clear = if rem == 0 {
        full
    } else {
        if let Some(word) = words.get_mut(full) {
            *word &= (1_u64 << rem) - 1;
        }
        full + 1
    };
    if let Some(rest) = words.get_mut(first_clear..) {
        rest.fill(0);
    }
}

/// `acc AND other` (or `acc AND NOT other` when `negate`), over `len_bits` documents.
fn fast_set_combine(acc: FastSet, other: &FastSet, negate: bool, len_bits: u32) -> FastSet {
    match (acc, other, negate) {
        (FastSet::Empty, _, _) => FastSet::Empty,
        (acc, FastSet::All, false) => acc,
        (_, FastSet::All, true) | (_, FastSet::Empty, false) => FastSet::Empty,
        (acc, FastSet::Empty, true) => acc,
        (FastSet::All, FastSet::Bits(b), false) => FastSet::Bits(Arc::clone(b)),
        (FastSet::All, FastSet::Bits(b), true) => {
            let mut bits = FixedBitset::new_all_set(len_bits);
            bits.and_not_with(b.as_ref());
            FastSet::Bits(Arc::new(bits))
        }
        (FastSet::Bits(a), FastSet::Bits(b), negate) => {
            let mut bits = FixedBitset::new_empty(len_bits);
            for (i, dst) in bits.as_words_mut().iter_mut().enumerate() {
                let rhs = bitset_word(b, i);
                *dst = bitset_word(&a, i) & if negate { !rhs } else { rhs };
            }
            FastSet::Bits(Arc::new(bits))
        }
    }
}

/// Builds the whole-segment match set of a filter-only plan from the shared range / term filter
/// bitsets, or returns `None` when any node needs the window evaluator (other query types,
/// `should` clauses, anything that can raise a validation error, fields without postings).
///
/// The `filter` clauses of a `bool` are visited by cost class and source order. The window
/// evaluator only reorders them by document frequency when no clause can raise a validation
/// error, so both paths report the same errors. A `bool` whose wide range filter the window
/// evaluator verifies per document sends the whole plan to the window evaluator.
fn fast_filter_set(
    query: &Query,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    max_doc: u32,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<Option<FastSet>> {
    match query {
        Query::MatchAll(_) => Ok(Some(FastSet::All)),
        Query::MatchNone(_) => Ok(Some(FastSet::Empty)),
        Query::ConstantScore(q) => fast_filter_set(&q.filter, segment, sec, max_doc, stats),
        Query::Range(q) => fast_range_set(q, segment, sec, max_doc, stats),
        Query::Term(q) => fast_term_set(q, segment, sec, max_doc),
        Query::Ids(q) => Ok(Some(fast_ids_set(q, segment, sec, max_doc))),
        Query::Bool(b) => {
            if !b.should.is_empty() || fast_range_prefers_verify(b, segment, sec) {
                return Ok(None);
            }
            let mut acc = FastSet::All;
            for cost_class in 0..2_u8 {
                for clause in &b.filter {
                    if filter_cost_class(clause) != cost_class {
                        continue;
                    }
                    let Some(set) = fast_filter_set(clause, segment, sec, max_doc, stats)? else {
                        return Ok(None);
                    };
                    acc = fast_set_combine(acc, &set, false, max_doc);
                    if matches!(acc, FastSet::Empty) {
                        return Ok(Some(FastSet::Empty));
                    }
                }
            }
            for clause in &b.must {
                let Some(set) = fast_filter_set(clause, segment, sec, max_doc, stats)? else {
                    return Ok(None);
                };
                acc = fast_set_combine(acc, &set, false, max_doc);
                if matches!(acc, FastSet::Empty) {
                    return Ok(Some(FastSet::Empty));
                }
            }
            for clause in &b.must_not {
                let Some(set) = fast_filter_set(clause, segment, sec, max_doc, stats)? else {
                    return Ok(None);
                };
                acc = fast_set_combine(acc, &set, true, max_doc);
                if matches!(acc, FastSet::Empty) {
                    return Ok(Some(FastSet::Empty));
                }
            }
            Ok(Some(acc))
        }
        _ => Ok(None),
    }
}

/// Document frequency of the `term` filter `q` over postings or an exact numeric BKD tree
/// (when deletions and DLS are inactive), the bound the window evaluator compares a range filter
/// against. `None` for every term shape that has no such exact bound.
fn fast_term_doc_bound(
    q: &TermQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> Option<u64> {
    let fid = segment.field_id_by_name(&q.field, sec)?;
    let field_type = segment
        .field_info(fid, sec)
        .map(|fi| fi.field_type.as_str())
        .unwrap_or("");
    if matches!(field_type, "date" | "date_nanos")
        || crate::float_lit::FloatFamily::from_field_type(field_type).is_some()
    {
        return None;
    }
    let term_str = q.value.as_term_string();
    if field_type == "ip" && term_str.contains('/') {
        return None;
    }
    if let (Some(dict), Some(_)) = (segment.term_dict(fid, sec), segment.postings(fid, sec)) {
        let meta = dict.seek_exact(term_str.as_bytes()).ok()?;
        return Some(meta.map_or(0, |m| u64::from(m.doc_freq)));
    }
    let bkd = segment.bkd_tree(fid, sec)?;
    bkd.point_count_shortcut()?;
    let bkd_q = term_value_to_bkd_exact(&q.value, bkd.key_kind())?;
    bkd.count_range(&bkd_q).ok()
}

/// `true` when the window evaluator would check a `range` filter of `b` per surviving document
/// instead of materializing its whole-segment bitset.
fn fast_range_prefers_verify(
    b: &BoolQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> bool {
    if !b.filter.iter().any(|c| matches!(c, Query::Range(_))) {
        return false;
    }
    let Some(min_docs) = b
        .must
        .iter()
        .chain(&b.filter)
        .filter_map(|c| match c {
            Query::Term(t) => fast_term_doc_bound(t, segment, sec),
            _ => None,
        })
        .min()
    else {
        return false;
    };
    let seg_ulid = segment.segment_ulid();
    b.filter.iter().enumerate().any(|(idx, c)| match c {
        Query::Range(r) => {
            range_verify_candidate(r, idx, min_docs, segment, seg_ulid, sec).is_some()
        }
        _ => false,
    })
}

/// Whole-segment bitset of a range filter, through the same caches and builder as the window
/// evaluator. `None` when the window evaluator must run (keyword bounds, term dictionary scans).
fn fast_range_set(
    q: &RangeQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    max_doc: u32,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<Option<FastSet>> {
    let Some(fid) = segment.field_id_by_name(&q.field, sec) else {
        return Ok(Some(FastSet::Empty));
    };
    let keyword_bound = [&q.lower, &q.upper].into_iter().any(|bound| {
        matches!(
            bound,
            RangeBound::Included(crate::dsl::RangeValue::Keyword(_))
                | RangeBound::Excluded(crate::dsl::RangeValue::Keyword(_))
        )
    });
    if keyword_bound {
        return Ok(None);
    }
    if !float_clause_fails_validation(&Query::Range(q.clone()), segment, sec)
        && let Some(field_type) = segment
            .field_info(fid, sec)
            .map(|fi| fi.field_type.as_str())
        && field_type != "date_nanos"
    {
        if field_type == "unsigned_long" && crate::unsigned_lit::normalize_range(q).is_none() {
            return Ok(Some(FastSet::Empty));
        }
        if let Some((norm, touches_zero)) = normalize_range_for_segment(q, fid, segment, sec)
            && !touches_zero
            && let Some(bkd) = segment.bkd_tree(fid, sec)
            && let (Some(min_packed), Some(max_packed)) = (bkd.min_packed(), bkd.max_packed())
            && let Some(bkd_q) = norm.to_bkd_query(bkd.key_kind())
        {
            let Some((lo, hi)) = bkd_q.to_inclusive_u64() else {
                return Ok(Some(FastSet::Empty));
            };
            let seg_min = u64::from_be_bytes(min_packed);
            let seg_max = u64::from_be_bytes(max_packed);
            if hi < seg_min || lo > seg_max {
                return Ok(Some(FastSet::Empty));
            }
            if seg_min >= lo
                && seg_max <= hi
                && let Some((doc_count, point_count)) = bkd.raw_doc_and_point_count_if_no_dls()
                && point_count == u64::from(max_doc)
                && u64::from(doc_count) == point_count
            {
                return Ok(Some(FastSet::All));
            }
        }
    }
    let key = RangeCacheKey::from_query(q);
    if let Some(cached) = segment_filter_cache_get(segment, FilterCacheKey::Range(key.clone()), sec)
    {
        return Ok(Some(FastSet::Bits(cached)));
    }
    let (bitset, bkd_leaves) = range_filter_bitset(q, fid, segment, sec, max_doc)?;
    stats.bkd_cells_visited = stats.bkd_cells_visited.saturating_add(bkd_leaves);
    let Some(bitset) = bitset else {
        return Ok(None);
    };
    let bitset = Arc::new(bitset);
    segment_filter_cache_insert(
        segment,
        FilterCacheKey::Range(key),
        Arc::clone(&bitset),
        sec,
    );
    Ok(Some(FastSet::Bits(bitset)))
}

/// Whole-segment bitset of a `term` filter backed by postings, through the same caches and
/// builder as the window evaluator. `None` for every term shape the window evaluator resolves
/// differently (dates, float family, CIDR, fields without postings).
fn fast_term_set(
    q: &TermQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    max_doc: u32,
) -> QuorixResult<Option<FastSet>> {
    let Some(fid) = segment.field_id_by_name(&q.field, sec) else {
        return Ok(Some(FastSet::Empty));
    };
    let field_type = segment
        .field_info(fid, sec)
        .map(|fi| fi.field_type.as_str())
        .unwrap_or("");
    if matches!(field_type, "date" | "date_nanos")
        || crate::float_lit::FloatFamily::from_field_type(field_type).is_some()
    {
        return Ok(None);
    }
    let term_str = q.value.as_term_string();
    if field_type == "ip" && term_str.contains('/') {
        return Ok(None);
    }
    let key = TermFilterCacheKey {
        field: q.field.clone(),
        term: term_str.as_ref().to_owned(),
    };
    if let Some(cached) = segment_filter_cache_get(segment, FilterCacheKey::Term(key.clone()), sec)
    {
        return Ok(Some(FastSet::Bits(cached)));
    }
    let (Some(dict), Some(postings)) = (segment.term_dict(fid, sec), segment.postings(fid, sec))
    else {
        return Ok(None);
    };
    let Some(meta) = dict.seek_exact(term_str.as_bytes())? else {
        return Ok(Some(FastSet::Empty));
    };
    let bitset = Arc::new(term_postings_bitset(&postings, &meta, max_doc)?);
    segment_filter_cache_insert(segment, FilterCacheKey::Term(key), Arc::clone(&bitset), sec);
    Ok(Some(FastSet::Bits(bitset)))
}

/// Intersects `set` with the effective live documents and returns the result bitset of
/// `len_bits` bits. Documents `>= max_doc` are never part of the result.
fn materialize_fast_set(
    set: FastSet,
    live: &quorix_common::EffectiveLiveDocs<'_>,
    max_doc: u32,
    len_bits: u32,
) -> QuorixResult<Arc<FixedBitset>> {
    let all_live = matches!(live, quorix_common::EffectiveLiveDocs::AllLive { .. });
    let words_len = words_for_bits(len_bits);
    match set {
        FastSet::Empty => Ok(Arc::new(FixedBitset::new_empty(len_bits))),
        FastSet::Bits(bits)
            if all_live
                && live.max_doc() == max_doc
                && bits.len_bits() == len_bits
                && len_bits == max_doc =>
        {
            Ok(bits)
        }
        FastSet::Bits(bits) => {
            let mut words = vec![0_u64; words_len];
            live.fill_words(0, &mut words);
            for (i, word) in words.iter_mut().enumerate() {
                *word &= bitset_word(&bits, i);
            }
            clear_words_from(&mut words, max_doc);
            Ok(Arc::new(FixedBitset::from_words(words, len_bits)?))
        }
        FastSet::All => {
            let mut words = vec![0_u64; words_len];
            live.fill_words(0, &mut words);
            clear_words_from(&mut words, max_doc);
            Ok(Arc::new(FixedBitset::from_words(words, len_bits)?))
        }
    }
}

fn lower_multi_field_queries(
    query: Query,
    shard_stats: &mut ShardStatsView<'_>,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<Query> {
    match query {
        Query::MultiMatch(ref q) => {
            crate::multi_field::check_numeric_fields_accept_text(q, segments, sec)?;
            match rewrite_multi_match(q, segments, sec)? {
                Some(rewritten) => {
                    lower_multi_field_queries(rewritten, shard_stats, segments, sec, analyzers)
                }
                None => Ok(query),
            }
        }
        Query::CommonTerms(ref q) => rewrite_common_terms(q, shard_stats, segments, sec, analyzers),
        Query::QueryString(ref q) => {
            let lowered = crate::query_string::parse_query_string(q, segments, sec, analyzers)
                .map_err(|e| match e {
                    QuorixError::Parsing { .. } => QuorixError::IllegalArgument {
                        reason: format!("Failed to parse query [{}]", q.query),
                    },
                    other => other,
                })?;
            let sanitized = sanitize_query_string_lowered(lowered, segments, sec);
            lower_multi_field_queries(sanitized, shard_stats, segments, sec, analyzers)
        }
        Query::SimpleQueryString(ref q) => {
            let lowered =
                crate::query_string::parse_simple_query_string(q, segments, sec, analyzers)?;
            lower_multi_field_queries(lowered, shard_stats, segments, sec, analyzers)
        }
        Query::Bool(mut b) => {
            b.must = b
                .must
                .into_iter()
                .map(|c| lower_multi_field_queries(c, shard_stats, segments, sec, analyzers))
                .collect::<QuorixResult<_>>()?;
            b.filter = b
                .filter
                .into_iter()
                .map(|c| lower_multi_field_queries(c, shard_stats, segments, sec, analyzers))
                .collect::<QuorixResult<_>>()?;
            b.should = b
                .should
                .into_iter()
                .map(|c| lower_multi_field_queries(c, shard_stats, segments, sec, analyzers))
                .collect::<QuorixResult<_>>()?;
            b.must_not = b
                .must_not
                .into_iter()
                .map(|c| lower_multi_field_queries(c, shard_stats, segments, sec, analyzers))
                .collect::<QuorixResult<_>>()?;
            Ok(Query::Bool(b))
        }
        Query::ConstantScore(mut q) => {
            *q.filter =
                lower_multi_field_queries(*q.filter, shard_stats, segments, sec, analyzers)?;
            Ok(Query::ConstantScore(q))
        }
        Query::Boosting(mut q) => {
            *q.positive =
                lower_multi_field_queries(*q.positive, shard_stats, segments, sec, analyzers)?;
            *q.negative =
                lower_multi_field_queries(*q.negative, shard_stats, segments, sec, analyzers)?;
            Ok(Query::Boosting(q))
        }
        Query::DisMax(mut q) => {
            q.queries = q
                .queries
                .into_iter()
                .map(|c| lower_multi_field_queries(c, shard_stats, segments, sec, analyzers))
                .collect::<QuorixResult<_>>()?;
            Ok(Query::DisMax(q))
        }
        Query::FunctionScore(mut q) => {
            *q.query = lower_multi_field_queries(*q.query, shard_stats, segments, sec, analyzers)?;
            for func in &mut q.functions {
                if let Some(ScoreFunctionKind::FieldValueFactor(fvf)) = &func.kind
                    && let Some(kind) = crate::typed_lower::field_type_of(&fvf.field, segments, sec)
                    && crate::typed_lower::is_keyword_like(&kind)
                {
                    return Err(QuorixError::query_creation_failed(
                        QuorixError::IllegalArgument {
                            reason: format!(
                                "field [{}] of type [{kind}] is not a numeric field and cannot be used by field_value_factor",
                                fvf.field
                            ),
                        },
                    ));
                }
                if let Some(filter) = func.filter.take() {
                    func.filter = Some(lower_multi_field_queries(
                        filter,
                        shard_stats,
                        segments,
                        sec,
                        analyzers,
                    )?);
                }
            }
            Ok(Query::FunctionScore(q))
        }
        Query::Match(ref q)
            if q.lenient
                && !crate::typed_lower::text_fits_field(&q.field, &q.query, segments, sec) =>
        {
            Ok(Query::match_none())
        }
        Query::MatchBoolPrefix(ref q)
            if q.lenient
                && !crate::typed_lower::text_fits_field(&q.field, &q.query, segments, sec) =>
        {
            Ok(Query::match_none())
        }
        Query::Match(ref q) if q.fuzzy.is_some() => {
            let expanded = crate::multi_term::expand_fuzzy_match(q, segments, sec, analyzers)?;
            lower_multi_field_queries(expanded, shard_stats, segments, sec, analyzers)
        }
        Query::Term(_)
        | Query::Terms(_)
        | Query::Match(_)
        | Query::MatchPhrase(_)
        | Query::MatchPhrasePrefix(_)
        | Query::MatchBoolPrefix(_)
        | Query::Prefix(_)
        | Query::Wildcard(_)
        | Query::Regexp(_)
        | Query::Fuzzy(_)
        | Query::Exists(_)
        | Query::Range(_) => {
            let lowered = crate::typed_lower::lower_typed_leaf(query, segments, sec)?;
            if let Query::MatchBoolPrefix(q) = &lowered {
                let expanded =
                    crate::multi_term::expand_match_bool_prefix(q, segments, sec, analyzers)?;
                return lower_multi_field_queries(expanded, shard_stats, segments, sec, analyzers);
            }
            let (cancel, breakers) = current_rewrite_resources();
            crate::multi_term::rewrite_to_terms(
                lowered,
                segments,
                shard_stats,
                sec,
                cancel.as_ref(),
                breakers.as_ref(),
            )
        }
        Query::MoreLikeThis(ref q) => {
            let rewritten = crate::specialized::rewrite_more_like_this(
                q,
                shard_stats,
                segments,
                sec,
                analyzers,
            )?;
            lower_multi_field_queries(rewritten, shard_stats, segments, sec, analyzers)
        }
        Query::RankFeature(mut q) => {
            q.function = crate::specialized::resolve_rank_feature_function(
                q.function, &q.field, None, segments, sec,
            )?;
            Ok(Query::RankFeature(q))
        }
        Query::RankFeatures(mut q) => {
            q.function = crate::specialized::resolve_rank_feature_function(
                q.function,
                &q.field,
                q.feature.as_deref(),
                segments,
                sec,
            )?;
            Ok(Query::RankFeatures(q))
        }
        Query::Pinned(mut q) => {
            *q.organic =
                lower_multi_field_queries(*q.organic, shard_stats, segments, sec, analyzers)?;
            Ok(Query::Pinned(q))
        }
        Query::Nested(mut q) => {
            *q.query = lower_multi_field_queries(*q.query, shard_stats, segments, sec, analyzers)?;
            Ok(Query::Nested(q))
        }
        Query::HasChild(mut q) => {
            *q.query = lower_multi_field_queries(*q.query, shard_stats, segments, sec, analyzers)?;
            crate::joining::resolve_has_child(&mut q, segments, sec, analyzers, shard_stats.bm25)?;
            Ok(Query::HasChild(q))
        }
        Query::HasParent(mut q) => {
            *q.query = lower_multi_field_queries(*q.query, shard_stats, segments, sec, analyzers)?;
            crate::joining::resolve_has_parent(&mut q, segments, sec, analyzers, shard_stats.bm25)?;
            Ok(Query::HasParent(q))
        }
        other => Ok(other),
    }
}

fn collect_plan_stats(
    query: &Query,
    shard_stats: &mut ShardStatsView<'_>,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    field_stat_cache: &mut HashMap<String, ShardFieldStats>,
    cache: &mut HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
) -> QuorixResult<()> {
    match query {
        Query::Term(q) => {
            let term = q.value.as_term_string();
            if q.doc_freq.is_some() {
                shard_stats.with_every_field_type(|shard_stats| {
                    cache_term_stat(&q.field, term.as_bytes(), shard_stats, cache)
                })?;
            } else {
                cache_term_stat(&q.field, term.as_bytes(), shard_stats, cache)?;
            }
        }
        Query::Match(q) => {
            let analyzer_name = resolve_analyzer_name(q, segments, sec, analyzers);
            let tokens = analyze_query_text(analyzers, &analyzer_name, &q.query)?;
            for tok in tokens {
                cache_term_stat(&q.field, tok.as_bytes(), shard_stats, cache)?;
            }
        }
        Query::Bool(b) => {
            for c in &b.must {
                collect_plan_stats(
                    c,
                    shard_stats,
                    segments,
                    sec,
                    analyzers,
                    field_stat_cache,
                    cache,
                )?;
            }
            for c in &b.should {
                collect_plan_stats(
                    c,
                    shard_stats,
                    segments,
                    sec,
                    analyzers,
                    field_stat_cache,
                    cache,
                )?;
            }
            for c in &b.filter {
                collect_plan_stats(
                    c,
                    shard_stats,
                    segments,
                    sec,
                    analyzers,
                    field_stat_cache,
                    cache,
                )?;
            }
            for c in &b.must_not {
                collect_plan_stats(
                    c,
                    shard_stats,
                    segments,
                    sec,
                    analyzers,
                    field_stat_cache,
                    cache,
                )?;
            }
        }
        Query::ConstantScore(q) => {
            collect_plan_stats(
                &q.filter,
                shard_stats,
                segments,
                sec,
                analyzers,
                field_stat_cache,
                cache,
            )?;
        }
        Query::Boosting(q) => {
            collect_plan_stats(
                &q.positive,
                shard_stats,
                segments,
                sec,
                analyzers,
                field_stat_cache,
                cache,
            )?;
            collect_plan_stats(
                &q.negative,
                shard_stats,
                segments,
                sec,
                analyzers,
                field_stat_cache,
                cache,
            )?;
        }
        Query::DisMax(q) => {
            for c in &q.queries {
                collect_plan_stats(
                    c,
                    shard_stats,
                    segments,
                    sec,
                    analyzers,
                    field_stat_cache,
                    cache,
                )?;
            }
        }
        Query::FunctionScore(q) => {
            collect_plan_stats(
                &q.query,
                shard_stats,
                segments,
                sec,
                analyzers,
                field_stat_cache,
                cache,
            )?;
            for func in &q.functions {
                if let Some(filter) = &func.filter {
                    collect_plan_stats(
                        filter,
                        shard_stats,
                        segments,
                        sec,
                        analyzers,
                        field_stat_cache,
                        cache,
                    )?;
                }
            }
        }
        Query::Script(_) => {}
        Query::Sltr(q) => {
            for feature in q.model.features.iter().filter_map(|f| f.query.as_ref()) {
                collect_plan_stats(
                    feature,
                    shard_stats,
                    segments,
                    sec,
                    analyzers,
                    field_stat_cache,
                    cache,
                )?;
            }
        }
        Query::ScriptScore(q) => {
            collect_plan_stats(
                &q.query,
                shard_stats,
                segments,
                sec,
                analyzers,
                field_stat_cache,
                cache,
            )?;
        }
        Query::MatchPhrase(q) => {
            collect_phrase_stats(
                &q.field,
                &q.query,
                q.analyzer.as_deref(),
                false,
                0,
                shard_stats,
                segments,
                sec,
                analyzers,
                cache,
            )?;
        }
        Query::MatchPhrasePrefix(q) => {
            collect_phrase_stats(
                &q.field,
                &q.query,
                q.analyzer.as_deref(),
                true,
                q.max_expansions,
                shard_stats,
                segments,
                sec,
                analyzers,
                cache,
            )?;
        }
        Query::Intervals(_) => {
            // Intervals use Lucene 10 saturating frequency scoring (no BM25 IDF cache needed).
        }
        Query::Span(q) => {
            crate::span::collect_span_stats(q, shard_stats, segments, sec, cache)?;
        }
        Query::MatchBoolPrefix(q) => {
            let expanded =
                crate::multi_term::expand_match_bool_prefix(q, segments, sec, analyzers)?;
            collect_plan_stats(
                &expanded,
                shard_stats,
                segments,
                sec,
                analyzers,
                field_stat_cache,
                cache,
            )?;
        }
        Query::MultiMatch(q) => {
            let fields = expand_fields(&q.fields, segments, sec)?;
            collect_multi_field_stats(
                &fields,
                &q.query,
                q.analyzer.as_deref(),
                shard_stats,
                segments,
                sec,
                analyzers,
                field_stat_cache,
                cache,
            )?;
        }
        Query::CombinedFields(q) => {
            let fields = expand_fields(&q.fields, segments, sec)?;
            collect_multi_field_stats(
                &fields,
                &q.query,
                None,
                shard_stats,
                segments,
                sec,
                analyzers,
                field_stat_cache,
                cache,
            )?;
        }
        Query::CommonTerms(q) => {
            let lowered = rewrite_common_terms(q, shard_stats, segments, sec, analyzers)?;
            collect_plan_stats(
                &lowered,
                shard_stats,
                segments,
                sec,
                analyzers,
                field_stat_cache,
                cache,
            )?;
        }
        Query::TermsSet(q) => {
            if q.minimum_should_match_field.is_none() && q.minimum_should_match_script.is_none() {
                return Err(QuorixError::query_creation_failed(
                    QuorixError::IllegalArgument {
                        reason: "No minimum should match has been specified".to_owned(),
                    },
                ));
            }
            let fs = shard_stats.field_stats(&q.field);
            field_stat_cache.entry(q.field.clone()).or_insert(fs);
            for term in &q.terms {
                cache_term_stat(&q.field, term.as_bytes(), shard_stats, cache)?;
            }
        }
        Query::Wildcard(q) => {
            // Fail fast on pathological wildcard DFAs even when the shard is empty.
            let _ = compile_wildcard(&q.value, q.case_insensitive, q.max_determinized_states)?;
            let mut fs = shard_stats.field_stats(&q.field);
            if fs.doc_count == 0 && shard_stats.root_doc_count() > 0 {
                let n = shard_stats.root_doc_count();
                fs = ShardFieldStats::new(n, i64::try_from(n).unwrap_or(i64::MAX));
            }
            field_stat_cache.entry(q.field.clone()).or_insert(fs);
        }
        Query::Regexp(q) => {
            // Fail fast on pathological regexp DFAs even when the shard is empty.
            let _ = compile_regexp(
                &q.value,
                q.flags,
                q.case_insensitive,
                q.max_determinized_states,
            )?;
            let mut fs = shard_stats.field_stats(&q.field);
            if fs.doc_count == 0 && shard_stats.root_doc_count() > 0 {
                let n = shard_stats.root_doc_count();
                fs = ShardFieldStats::new(n, i64::try_from(n).unwrap_or(i64::MAX));
            }
            field_stat_cache.entry(q.field.clone()).or_insert(fs);
        }
        Query::Fuzzy(q) => {
            let mut fs = shard_stats.field_stats(&q.field);
            if fs.doc_count == 0 && shard_stats.root_doc_count() > 0 {
                let n = shard_stats.root_doc_count();
                fs = ShardFieldStats::new(n, i64::try_from(n).unwrap_or(i64::MAX));
            }
            field_stat_cache.entry(q.field.clone()).or_insert(fs);
        }
        Query::QueryString(q) => {
            let lowered = crate::query_string::parse_query_string(q, segments, sec, analyzers)?;
            let sanitized = sanitize_query_string_lowered(lowered, segments, sec);
            collect_plan_stats(
                &sanitized,
                shard_stats,
                segments,
                sec,
                analyzers,
                field_stat_cache,
                cache,
            )?;
        }
        Query::SimpleQueryString(q) => {
            let lowered =
                crate::query_string::parse_simple_query_string(q, segments, sec, analyzers)?;
            collect_plan_stats(
                &lowered,
                shard_stats,
                segments,
                sec,
                analyzers,
                field_stat_cache,
                cache,
            )?;
        }
        Query::MoreLikeThis(q) => {
            let lowered = crate::specialized::rewrite_more_like_this(
                q,
                shard_stats,
                segments,
                sec,
                analyzers,
            )?;
            collect_plan_stats(
                &lowered,
                shard_stats,
                segments,
                sec,
                analyzers,
                field_stat_cache,
                cache,
            )?;
        }
        Query::Pinned(q) => {
            collect_plan_stats(
                &q.organic,
                shard_stats,
                segments,
                sec,
                analyzers,
                field_stat_cache,
                cache,
            )?;
        }
        Query::Nested(q) => {
            collect_plan_stats(
                &q.query,
                shard_stats,
                segments,
                sec,
                analyzers,
                field_stat_cache,
                cache,
            )?;
        }
        Query::HasChild(q) => {
            collect_plan_stats(
                &q.query,
                shard_stats,
                segments,
                sec,
                analyzers,
                field_stat_cache,
                cache,
            )?;
        }
        Query::HasParent(q) => {
            collect_plan_stats(
                &q.query,
                shard_stats,
                segments,
                sec,
                analyzers,
                field_stat_cache,
                cache,
            )?;
        }
        Query::ParentId(_) => {}
        Query::Knn(q) => {
            if let Some(filter) = q.filter.as_deref() {
                collect_plan_stats(
                    filter,
                    shard_stats,
                    segments,
                    sec,
                    analyzers,
                    field_stat_cache,
                    cache,
                )?;
            }
        }
        Query::TermsLookup(_) => {}
        Query::Neural(q) => {
            if let Some(filter) = q.filter.as_deref() {
                collect_plan_stats(
                    filter,
                    shard_stats,
                    segments,
                    sec,
                    analyzers,
                    field_stat_cache,
                    cache,
                )?;
            }
        }
        Query::Hybrid(q) => {
            for sub in &q.queries {
                collect_plan_stats(
                    sub,
                    shard_stats,
                    segments,
                    sec,
                    analyzers,
                    field_stat_cache,
                    cache,
                )?;
            }
            if let Some(filter) = q.filter.as_deref() {
                collect_plan_stats(
                    filter,
                    shard_stats,
                    segments,
                    sec,
                    analyzers,
                    field_stat_cache,
                    cache,
                )?;
            }
        }
        Query::MatchAll(_)
        | Query::MatchNone(_)
        | Query::Terms(_)
        | Query::Ids(_)
        | Query::Slice(_)
        | Query::Exists(_)
        | Query::Prefix(_)
        | Query::Range(_)
        | Query::GeoBoundingBox(_)
        | Query::GeoDistance(_)
        | Query::GeoPolygon(_)
        | Query::GeoGrid(_)
        | Query::GeoShape(_)
        | Query::XyShape(_)
        | Query::DistanceFeature(_)
        | Query::RankFeature(_)
        | Query::RankFeatures(_)
        | Query::NeuralSparse(_)
        | Query::KnnResolved(_) => {}
    }
    Ok(())
}

pub(crate) fn cache_term_stat(
    field: &str,
    term: &[u8],
    shard_stats: &mut ShardStatsView<'_>,
    cache: &mut HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
) -> QuorixResult<()> {
    let key = (field.to_owned(), term.to_vec());
    if cache.contains_key(&key) {
        return Ok(());
    }
    let fs = shard_stats.field_stats(field);
    let df = shard_stats.term_doc_freq_exact_caching(field, term)?;
    let ttf = shard_stats.last_term_total_freq;
    // When a field omits BM25 stats (e.g. `boolean`), prefer the true per-field document count
    // for boolean fields and otherwise fall back to root-level doc count so `df` is not clamped
    // to 0 and BM25 IDF stays aligned with OpenSearch 3.10.1.
    let (eff_field, clamped_df) = if fs.doc_count == 0 {
        let fallback_n = shard_stats
            .boolean_field_doc_count(field)?
            .or(shard_stats.join_link_doc_count(field)?)
            .unwrap_or_else(|| shard_stats.root_doc_count())
            .max(df);
        if fallback_n > 0 {
            (
                ShardFieldStats::new(fallback_n, i64::try_from(fallback_n).unwrap_or(i64::MAX))
                    .with_similarity(fs.similarity),
                df.min(fallback_n),
            )
        } else {
            (fs, 0)
        }
    } else {
        (fs, df.min(fs.doc_count))
    };
    cache.insert(key, (eff_field.with_term_total_freq(ttf), clamped_df));
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum RangeValueKey {
    Int(i64),
    Uint(u64),
    Float(u64),
    DateMillis(i64),
    Keyword(Vec<u8>),
}

impl RangeValueKey {
    fn from_value(v: &crate::dsl::RangeValue) -> Self {
        match v {
            crate::dsl::RangeValue::Int(x) => Self::Int(*x),
            crate::dsl::RangeValue::Uint(x) => Self::Uint(*x),
            // The two zeros are distinct for floating point fields (`-0.0 < +0.0`).
            crate::dsl::RangeValue::Float(x) => Self::Float(x.to_bits()),
            crate::dsl::RangeValue::DateMillis(x) => Self::DateMillis(*x),
            crate::dsl::RangeValue::Keyword(s) => Self::Keyword(s.as_bytes().to_vec()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum RangeBoundKey {
    Unbounded,
    Included(RangeValueKey),
    Excluded(RangeValueKey),
}

impl RangeBoundKey {
    fn from_bound(b: &RangeBound) -> Self {
        match b {
            RangeBound::Unbounded => Self::Unbounded,
            RangeBound::Included(v) => Self::Included(RangeValueKey::from_value(v)),
            RangeBound::Excluded(v) => Self::Excluded(RangeValueKey::from_value(v)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct RangeCacheKey {
    field: String,
    lower: RangeBoundKey,
    upper: RangeBoundKey,
}

impl RangeCacheKey {
    fn from_query(q: &RangeQuery) -> Self {
        Self {
            field: q.field.clone(),
            lower: RangeBoundKey::from_bound(&q.lower),
            upper: RangeBoundKey::from_bound(&q.upper),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MatchCacheKey {
    field: String,
    query: String,
    operator: u8,
    minimum_should_match: Option<String>,
    analyzer: Option<String>,
    zero_terms_all: bool,
    boost_bits: u32,
}

/// Minimum document count inside a single segment before intra-segment parallel Top-K
/// window evaluation is enabled.
const INTRA_SEGMENT_PARALLEL_MIN_DOCS: u32 = 65_536;

/// Maximum worker threads used for intra-segment parallel window evaluation.
const INTRA_SEGMENT_PARALLEL_MAX_WORKERS: usize = 4;

/// Reusable posting cursor scoped to a single segment that stays open across ascending
/// 1024-doc micro-batch windows, buffering any block tail decoded past `win_end` so
/// consecutive windows never drop or double-count boundary documents.
pub(crate) struct PersistentPostingCursor<'seg> {
    cursor: quorix_index::ScopedPostingCursor<'seg>,
    meta: TermMeta,
    last_base_doc: Option<u32>,
    pending_docs: [u32; BLOCK_LEN],
    pending_tfs: [u32; BLOCK_LEN],
    pending_pos: usize,
    pending_len: usize,
}

impl<'seg> PersistentPostingCursor<'seg> {
    #[inline]
    pub(crate) fn open(postings: &ScopedPostings<'seg>, meta: TermMeta) -> QuorixResult<Self> {
        let cursor = postings.open_cursor(meta.to_term_posting_meta())?;
        Ok(Self {
            cursor,
            meta,
            last_base_doc: None,
            pending_docs: [0_u32; BLOCK_LEN],
            pending_tfs: [0_u32; BLOCK_LEN],
            pending_pos: 0,
            pending_len: 0,
        })
    }

    #[inline]
    fn ensure_monotonic(
        &mut self,
        postings: &ScopedPostings<'seg>,
        base_doc: u32,
    ) -> QuorixResult<()> {
        if self.last_base_doc.is_some_and(|last| base_doc <= last) {
            self.cursor = postings.open_cursor(self.meta.to_term_posting_meta())?;
            self.pending_pos = 0;
            self.pending_len = 0;
        }
        self.last_base_doc = Some(base_doc);
        Ok(())
    }

    /// Largest `scorer` bound over the postings that may lie in `[base_doc, last]`, read from the
    /// skip-list impacts without decoding a posting block; `None` when there is none.
    ///
    /// Returns `Some(f32::INFINITY)` while the cursor holds a decoding error, so a failing term
    /// is never skipped and the error surfaces when the window is evaluated.
    fn window_score_bound(&self, scorer: &Bm25Scorer, base_doc: u32, last: u32) -> Option<f32> {
        if self.cursor.error().is_some() {
            return Some(f32::INFINITY);
        }
        let mut best: Option<f32> = None;
        self.cursor.for_each_impact_in_range(base_doc, last, |imp| {
            let s = scorer.max_score_upper_bound(imp.freq, imp.norm);
            best = Some(best.map_or(s, |b| b.max(s)));
        });
        best
    }

    /// Visits every live posting `(doc_id, freq)` in `[base_doc, win_end)`.
    pub(crate) fn for_each_in_window(
        &mut self,
        postings: &ScopedPostings<'seg>,
        base_doc: u32,
        win_end: u32,
        dense_enough: bool,
        mut visit: impl FnMut(u32, u32),
    ) -> QuorixResult<()> {
        self.ensure_monotonic(postings, base_doc)?;

        if dense_enough {
            let mut continued_from_pending = false;
            if self.pending_pos < self.pending_len {
                let mut i = self.pending_pos;
                while i < self.pending_len {
                    let d = self.pending_docs[i];
                    if d < base_doc {
                        i += 1;
                        continue;
                    }
                    if d >= win_end {
                        self.pending_pos = i;
                        return Ok(());
                    }
                    continued_from_pending = true;
                    visit(d, self.pending_tfs[i]);
                    i += 1;
                }
                self.pending_pos = 0;
                self.pending_len = 0;
            }

            if !continued_from_pending {
                let landed = self.cursor.advance(base_doc);
                if let Some(err) = self.cursor.error() {
                    return Err(err.clone().into());
                }
                if landed == NO_MORE_DOCS || landed >= win_end {
                    return Ok(());
                }
            }

            let mut block_docs = [0_u32; BLOCK_LEN];
            let mut block_tfs = [0_u32; BLOCK_LEN];
            loop {
                let n = self
                    .cursor
                    .decode_live_block(&mut block_docs, &mut block_tfs);
                if n == 0 {
                    break;
                }
                for i in 0..n {
                    let d = block_docs[i];
                    if d < base_doc {
                        continue;
                    }
                    if d >= win_end {
                        self.pending_docs[..n].copy_from_slice(&block_docs[..n]);
                        self.pending_tfs[..n].copy_from_slice(&block_tfs[..n]);
                        self.pending_pos = i;
                        self.pending_len = n;
                        if let Some(err) = self.cursor.error() {
                            return Err(err.clone().into());
                        }
                        return Ok(());
                    }
                    visit(d, block_tfs[i]);
                }
            }
            if let Some(err) = self.cursor.error() {
                return Err(err.clone().into());
            }
            return Ok(());
        }

        self.pending_pos = 0;
        self.pending_len = 0;
        let mut d = self.cursor.advance(base_doc);
        if let Some(err) = self.cursor.error() {
            return Err(err.clone().into());
        }
        while d < win_end {
            visit(d, self.cursor.freq());
            d = self.cursor.next_doc();
        }
        if let Some(err) = self.cursor.error() {
            return Err(err.clone().into());
        }
        Ok(())
    }
}

struct MatchState<'seg> {
    fid: Option<quorix_common::FieldId>,
    no_match: bool,
    tokens_empty: bool,
    constant_score: bool,
    tokens: Vec<String>,
    /// Weight of every token (parallel to `tokens`); see [`plan_match_tokens`].
    mults: Vec<u32>,
    metas: Vec<Option<TermMeta>>,
    cursors: Vec<Option<PersistentPostingCursor<'seg>>>,
    scorers: Vec<Option<Bm25Scorer>>,
    /// Position-grouped indices into `tokens` when the query analyzer emits synonyms
    /// (`pos_inc == 0`). Empty on the standard non-synonym fast path.
    synonym_groups: Vec<Vec<usize>>,
    /// Cached blended BM25 scorer per synonym group (parallel to `synonym_groups`).
    synonym_scorers: Vec<Option<Bm25Scorer>>,
    required: usize,
    norms: Option<&'seg [u8]>,
}

struct MatchCursorCache<'seg> {
    states: FastHashMap<MatchCacheKey, MatchState<'seg>>,
    /// Per-worker cursors indexed by [`ResolvedSegmentPlan::match_slots`] ordinal.
    resolved_cursors: Vec<Vec<Option<PersistentPostingCursor<'seg>>>>,
    /// Analyzed `(token, pos_inc)` lists keyed by `(analyzer_name, query_text)` so `multi_match`
    /// analyzes shared query text once per unique analyzer across all fields.
    analyzed_cache: FastHashMap<(String, String), Vec<AnalyzedTerm>>,
    /// Per-worker numeric doc-values columns opened for [`RangeVerify`] and numeric `term`
    /// filters, so the column's block cache survives across windows.
    range_columns: FastHashMap<quorix_common::FieldId, ScopedDocValues<'seg>>,
    /// Numeric `term` filters on this segment known to be non-selective (evaluated per window via
    /// doc values rather than cached as a full-segment bitset).
    wide_numeric_terms: FastHashSet<TermFilterCacheKey>,
    /// Numeric `term` filters on this segment proven to match zero documents.
    empty_numeric_terms: FastHashSet<TermFilterCacheKey>,
}

impl<'seg> MatchCursorCache<'seg> {
    fn new() -> Self {
        Self {
            states: FastHashMap::new(),
            resolved_cursors: Vec::new(),
            analyzed_cache: FastHashMap::new(),
            range_columns: FastHashMap::new(),
            wide_numeric_terms: FastHashSet::default(),
            empty_numeric_terms: FastHashSet::default(),
        }
    }
}

/// Read-only per-(segment, term) resolution shared across all windows and worker threads.
#[derive(Clone)]
struct ResolvedTermEntry<'seg> {
    meta: TermMeta,
    dense: Option<ScopedDenseBitset<'seg>>,
}

/// Read-only per-segment resolution for a `Query::Match` AST node.
struct ResolvedMatchEntry<'seg> {
    fid: Option<quorix_common::FieldId>,
    postings: Option<ScopedPostings<'seg>>,
    no_match: bool,
    tokens_empty: bool,
    constant_score: bool,
    tokens: Vec<String>,
    /// Weight of every token (parallel to `tokens`); see [`plan_match_tokens`].
    mults: Vec<u32>,
    terms: Vec<Option<ResolvedTermEntry<'seg>>>,
    scorers: Vec<Option<Bm25Scorer>>,
    synonym_groups: Vec<Vec<usize>>,
    synonym_scorers: Vec<Option<Bm25Scorer>>,
    required: usize,
    norms: Option<&'seg [u8]>,
}

/// Read-only per-segment resolution for a `Query::Term` AST node.
struct ResolvedTermNodeEntry<'seg> {
    postings: Option<ScopedPostings<'seg>>,
    resolved: Option<ResolvedTermEntry<'seg>>,
    scorer: Option<Bm25Scorer>,
    norms: Option<&'seg [u8]>,
    is_const_score: bool,
}

/// Pre-resolved term dictionaries, `DENSE_BITSET` readers, BM25 scorers, and norms for a single
/// `(plan, segment)` pair, created once before the window loop and shared read-only across all
/// micro-batches and intra-segment worker threads.
pub(crate) struct ResolvedSegmentPlan<'seg> {
    match_slots: FastHashMap<usize, usize>,
    matches: Vec<ResolvedMatchEntry<'seg>>,
    term_nodes: FastHashMap<usize, ResolvedTermNodeEntry<'seg>>,
    phrase_slots: FastHashMap<usize, usize>,
    phrases: Vec<ResolvedPhraseEntry<'seg>>,
    /// Per-segment evaluation plan of every `bool` node that has `filter` clauses, keyed by the
    /// node address.
    bool_entries: FastHashMap<usize, ResolvedBoolEntry>,
    /// Addresses of the `range` nodes in [`Self::bool_entries`] that are verified against doc
    /// values and therefore need no segment-wide bitset.
    verified_ranges: FastHashSet<usize>,
    /// Pre-resolved sorted live doc IDs for each `Query::Ids` node in this segment, keyed by
    /// the node address, so window evaluation never repeats Bloom + `_id` index probes.
    ids_docs: FastHashMap<usize, Vec<u32>>,
    /// Documents that each `Query::Pinned` node pins in this segment (see
    /// [`pinned_docs_in_segment`]), keyed by the node address.
    pinned_docs: FastHashMap<usize, Vec<(u32, usize)>>,
    /// Pre-resolved segment slot inside each `Query::KnnResolved` node, keyed by the
    /// `KnnResolvedQuery` allocation address, so window evaluation is an O(1) slice index.
    knn_seg_slots: FastHashMap<usize, usize>,
    /// Segment-level breaker registry retained so lazily expanded term nodes bill
    /// [`BreakerKind::Request`] on the first window that actually needs them.
    breakers: Option<CircuitBreakerRegistry>,
    /// Target nesting level that top-level `nested` queries inside this plan climb to (`0` =
    /// root documents). Inner plans executed inside an outer `nested` query at `depth` set this
    /// to `depth + 1`.
    nested_target_level: usize,
    /// Lazily expanded `prefix`, `wildcard`, `regexp`, and `fuzzy` queries for this segment, keyed
    /// by node address, so the term dictionary is walked at most once per segment and skipped
    /// completely when another required clause empties every window.
    expanded_terms: FastHashMap<usize, LazyCell<ResolvedExpandedTerms<'seg>>>,
    /// Lazily expanded `intervals` rules for this segment, keyed by `IntervalsQuery` address.
    interval_terms: FastHashMap<
        usize,
        LazyCell<(
            crate::intervals::PreexpandedIntervalTerms,
            Option<MemoryReservation>,
        )>,
    >,
    /// Lazily expanded `span_multi` leaves for this segment, keyed by `SpanQuery` address.
    span_multi_terms: FastHashMap<
        usize,
        LazyCell<(crate::span::PreexpandedSpanMulti, Option<MemoryReservation>)>,
    >,
    /// Lazily prepared per-segment `nested` plans, keyed by `NestedQuery` address.
    nested_plans: FastHashMap<usize, LazyCell<crate::joining::ResolvedNestedPlan<'seg>>>,
    /// Lazily resolved per-segment `has_child`, `has_parent` (without `resolved`), and `parent_id`
    /// match sets, keyed by query node address.
    join_matches: FastHashMap<usize, LazyCell<crate::joining::ResolvedJoinMatch>>,
    /// Lazily evaluated `knn_score` script hits sorted by `doc_id`, keyed by `ScriptScoreQuery`
    /// address.
    knn_script_hits: FastHashMap<usize, LazyCell<ResolvedKnnScriptHits>>,
    /// Lazily resolved `cross_fields` multi_match plans, keyed by `MultiMatchQuery` address.
    cross_fields_plans: FastHashMap<usize, LazyCell<crate::multi_field::ResolvedCrossFieldsPlan>>,
    /// Lazily resolved `combined_fields` plans, keyed by `CombinedFieldsQuery` address.
    combined_fields_plans:
        FastHashMap<usize, LazyCell<crate::multi_field::ResolvedCombinedFieldsPlan>>,
}

#[cfg(test)]
static TEST_KNN_SCORE_RESOLVES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn reset_test_knn_score_resolves() {
    TEST_KNN_SCORE_RESOLVES.store(0, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn test_knn_score_resolves() -> usize {
    TEST_KNN_SCORE_RESOLVES.load(Ordering::Relaxed)
}

enum ResolvedKnnScriptHits {
    Empty,
    Scored {
        /// Sorted ascending by `doc_id`, with OpenSearch score transformation and `boost` applied
        /// and `min_score` already enforced.
        docs: Vec<(u32, f32)>,
        _reservation: Option<MemoryReservation>,
    },
}

/// Thread-safe lazy initialization cell shared read-only across intra-segment workers.
///
/// The fast path (already initialized) performs only an `Acquire` load on [`OnceLock::get`].
/// If `init` fails, the cell stays empty so the error propagates cleanly without caching failure.
struct LazyCell<T> {
    value: OnceLock<T>,
    init_lock: std::sync::Mutex<()>,
}

impl<T> LazyCell<T> {
    fn new() -> Self {
        Self {
            value: OnceLock::new(),
            init_lock: std::sync::Mutex::new(()),
        }
    }

    fn get_or_try_init(&self, init: impl FnOnce() -> QuorixResult<T>) -> QuorixResult<&T> {
        if let Some(v) = self.value.get() {
            return Ok(v);
        }
        let _guard = self.init_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = self.value.get() {
            return Ok(v);
        }
        let v = init()?;
        Ok(self.value.get_or_init(|| v))
    }
}

/// Above this many matched terms, constant-score expanded queries (`prefix`, `wildcard`,
/// `regexp`, `fuzzy`) fold postings into a per-segment [`FixedBitset`] instead of retaining
/// every term's metadata and re-opening posting cursors on each window.
const EXPANDED_TERM_BITSET_THRESHOLD: usize = 64;

enum ResolvedExpandedTerms<'seg> {
    Empty,
    /// Constant-score postings list when at most [`EXPANDED_TERM_BITSET_THRESHOLD`] terms match.
    Postings {
        postings: ScopedPostings<'seg>,
        metas: Vec<TermMeta>,
    },
    /// Constant-score segment bitset when more than [`EXPANDED_TERM_BITSET_THRESHOLD`] terms match.
    Bitset {
        bits: FixedBitset,
        _reservation: Option<MemoryReservation>,
    },
    /// Scoring rewrites (`scoring_boolean`, `top_terms_*`) keeping exact ranked candidates.
    Scored {
        field: String,
        rewrite: RewriteMode,
        boost: f32,
        postings: ScopedPostings<'seg>,
        candidates: Vec<ExpandedTermCandidate>,
        blended_df: u64,
        _reservation: Option<MemoryReservation>,
    },
}

fn reserve_request_bytes(
    breakers: Option<&CircuitBreakerRegistry>,
    bytes: usize,
) -> QuorixResult<Option<MemoryReservation>> {
    match breakers {
        Some(reg) if bytes > 0 => Ok(Some(reg.reserve(BreakerKind::Request, bytes as u64)?)),
        _ => Ok(None),
    }
}

/// Accumulates constant-score expanded term matches, switching from a small postings list to a
/// request-breaker-accounted document bitset once [`EXPANDED_TERM_BITSET_THRESHOLD`] is exceeded.
struct ConstantExpandedAccum<'a, 'seg> {
    postings: ScopedPostings<'seg>,
    max_doc: u32,
    breakers: Option<&'a CircuitBreakerRegistry>,
    metas: Vec<TermMeta>,
    words: Option<Vec<u64>>,
    reservation: Option<MemoryReservation>,
}

impl<'a, 'seg> ConstantExpandedAccum<'a, 'seg> {
    fn new(
        postings: ScopedPostings<'seg>,
        max_doc: u32,
        breakers: Option<&'a CircuitBreakerRegistry>,
    ) -> Self {
        Self {
            postings,
            max_doc,
            breakers,
            metas: Vec::new(),
            words: None,
            reservation: None,
        }
    }

    fn push(&mut self, meta: TermMeta) -> QuorixResult<()> {
        if let Some(words) = self.words.as_mut() {
            self.postings
                .or_term_into_words(meta.to_term_posting_meta(), self.max_doc, words)?;
            return Ok(());
        }
        if self.metas.len() < EXPANDED_TERM_BITSET_THRESHOLD {
            self.metas.push(meta);
            return Ok(());
        }
        let word_count = words_for_bits(self.max_doc);
        let reservation = reserve_request_bytes(self.breakers, word_count.saturating_mul(8))?;
        let mut words = vec![0_u64; word_count];
        for prev in self.metas.drain(..) {
            self.postings.or_term_into_words(
                prev.to_term_posting_meta(),
                self.max_doc,
                &mut words,
            )?;
        }
        self.postings
            .or_term_into_words(meta.to_term_posting_meta(), self.max_doc, &mut words)?;
        self.reservation = reservation;
        self.words = Some(words);
        Ok(())
    }

    fn finish(self) -> QuorixResult<ResolvedExpandedTerms<'seg>> {
        if let Some(words) = self.words {
            return Ok(ResolvedExpandedTerms::Bitset {
                bits: FixedBitset::from_words(words, self.max_doc)?,
                _reservation: self.reservation,
            });
        }
        if self.metas.is_empty() {
            return Ok(ResolvedExpandedTerms::Empty);
        }
        Ok(ResolvedExpandedTerms::Postings {
            postings: self.postings,
            metas: self.metas,
        })
    }
}

fn finalize_scored_expanded<'seg>(
    field: &str,
    rewrite: RewriteMode,
    boost: f32,
    postings: ScopedPostings<'seg>,
    candidates: Vec<ExpandedTermCandidate>,
    reservation: Option<MemoryReservation>,
) -> QuorixResult<ResolvedExpandedTerms<'seg>> {
    if candidates.is_empty() {
        return Ok(ResolvedExpandedTerms::Empty);
    }
    let blended_df = if matches!(rewrite, RewriteMode::TopTermsBlendedFreqs(_)) {
        candidates
            .iter()
            .map(|c| u64::from(c.live_df))
            .max()
            .unwrap_or(1)
            .max(1)
    } else {
        0
    };
    Ok(ResolvedExpandedTerms::Scored {
        field: field.to_owned(),
        rewrite,
        boost,
        postings,
        candidates,
        blended_df,
        _reservation: reservation,
    })
}

fn rewrite_top_limit(rewrite: RewriteMode) -> Option<usize> {
    match rewrite {
        RewriteMode::TopTerms(n)
        | RewriteMode::TopTermsBoost(n)
        | RewriteMode::TopTermsBlendedFreqs(n) => Some(n),
        RewriteMode::ConstantScore
        | RewriteMode::ConstantScoreBoolean
        | RewriteMode::ScoringBoolean => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_dfa_terms<'seg>(
    field: &str,
    field_type: &str,
    rewrite: RewriteMode,
    boost: f32,
    dfa: &crate::automaton::Dfa,
    dict: &quorix_index::ScopedTermDict<'_>,
    postings: ScopedPostings<'seg>,
    max_doc: u32,
    cancel: Option<&CancellationToken>,
    breakers: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<ResolvedExpandedTerms<'seg>> {
    // OpenSearch 3.10.1 does not apply `maxClauseCount` to `wildcard` field types.
    let max_clauses = current_bool_max_clause_count();
    let enforce_clause_limit = field_type != "wildcard"
        && matches!(
            rewrite,
            RewriteMode::ConstantScoreBoolean | RewriteMode::ScoringBoolean
        );
    match rewrite {
        RewriteMode::ConstantScore | RewriteMode::ConstantScoreBoolean => {
            let mut accum = ConstantExpandedAccum::new(postings, max_doc, breakers);
            let mut matched = 0_usize;
            dfa.intersect_term_dict_stream_with_cancel(dict, None, cancel, |_, meta| {
                matched += 1;
                if enforce_clause_limit && matched > max_clauses {
                    return Err(too_many_clauses_error(max_clauses));
                }
                accum.push(meta)?;
                Ok(true)
            })?;
            accum.finish()
        }
        _ => {
            if let Some(n) = rewrite_top_limit(rewrite) {
                let mut heap: TopTermsHeap<'_, ExpandedTermCandidate> =
                    TopTermsHeap::new(n, breakers);
                dfa.intersect_term_dict_stream_with_cancel(
                    dict,
                    None,
                    cancel,
                    |term_bytes, meta| {
                        heap.push(1.0, term_bytes, || {
                            let live_df = dict.live_doc_freq(&meta)?;
                            Ok(ExpandedTermCandidate {
                                meta,
                                live_df,
                                term_boost: 1.0,
                            })
                        })?;
                        Ok(true)
                    },
                )?;
                let (candidates, reservation) = heap.into_sorted_vec();
                finalize_scored_expanded(field, rewrite, boost, postings, candidates, reservation)
            } else {
                let mut candidates = Vec::new();
                let mut guard = RequestBytesGuard::new(breakers);
                dfa.intersect_term_dict_stream_with_cancel(dict, None, cancel, |_, meta| {
                    if enforce_clause_limit && candidates.len() >= max_clauses {
                        return Err(too_many_clauses_error(max_clauses));
                    }
                    guard.grow(std::mem::size_of::<ExpandedTermCandidate>() as u64)?;
                    let live_df = dict.live_doc_freq(&meta)?;
                    candidates.push(ExpandedTermCandidate {
                        meta,
                        live_df,
                        term_boost: 1.0,
                    });
                    Ok(true)
                })?;
                finalize_scored_expanded(
                    field,
                    rewrite,
                    boost,
                    postings,
                    candidates,
                    guard.into_reservation(),
                )
            }
        }
    }
}

fn resolve_prefix_terms<'seg>(
    q: &PrefixQuery,
    segment: &'seg dyn SegmentReader,
    sec: &SecurityContext,
    max_doc: u32,
    cancel: Option<&CancellationToken>,
    breakers: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<ResolvedExpandedTerms<'seg>> {
    let Some(fid) = segment.field_id_by_name(&q.field, sec) else {
        return Ok(ResolvedExpandedTerms::Empty);
    };
    if let Some(fi) = segment.field_info(fid, sec)
        && rejects_term_pattern_queries(&fi.field_type)
    {
        return Err(term_pattern_type_error("prefix", &q.field, &fi.field_type));
    }
    let (Some(dict), Some(postings)) = (segment.term_dict(fid, sec), segment.postings(fid, sec))
    else {
        return Ok(ResolvedExpandedTerms::Empty);
    };
    if let Some(tok) = cancel {
        tok.check()?;
    }
    #[cfg(test)]
    crate::automaton::note_test_dict_walk();
    let mut accum = ConstantExpandedAccum::new(postings, max_doc, breakers);
    let mut iter = dict.prefix_iter(q.value.as_bytes());
    let mut visited = 0_usize;
    while let Some((_, meta)) = iter.next_ref()? {
        visited += 1;
        #[cfg(test)]
        crate::automaton::note_test_dict_term(visited);
        if let Some(tok) = cancel
            && visited.is_multiple_of(DICT_CANCEL_CHECK_INTERVAL)
        {
            tok.check()?;
        }
        accum.push(meta)?;
    }
    accum.finish()
}

fn resolve_wildcard_terms<'seg>(
    q: &WildcardQuery,
    segment: &'seg dyn SegmentReader,
    sec: &SecurityContext,
    max_doc: u32,
    cancel: Option<&CancellationToken>,
    breakers: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<ResolvedExpandedTerms<'seg>> {
    let dfa = compile_wildcard(&q.value, q.case_insensitive, q.max_determinized_states)?;
    let Some(fid) = segment.field_id_by_name(&q.field, sec) else {
        return Ok(ResolvedExpandedTerms::Empty);
    };
    let field_type = segment
        .field_info(fid, sec)
        .map(|fi| fi.field_type.as_str())
        .unwrap_or("");
    if rejects_term_pattern_queries(field_type) {
        return Err(term_pattern_type_error("wildcard", &q.field, field_type));
    }
    let (Some(dict), Some(postings)) = (segment.term_dict(fid, sec), segment.postings(fid, sec))
    else {
        return Ok(ResolvedExpandedTerms::Empty);
    };
    resolve_dfa_terms(
        &q.field, field_type, q.rewrite, q.boost, &dfa, &dict, postings, max_doc, cancel, breakers,
    )
}

fn resolve_regexp_terms<'seg>(
    q: &RegexpQuery,
    segment: &'seg dyn SegmentReader,
    sec: &SecurityContext,
    max_doc: u32,
    cancel: Option<&CancellationToken>,
    breakers: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<ResolvedExpandedTerms<'seg>> {
    let Some(fid) = segment.field_id_by_name(&q.field, sec) else {
        return Ok(ResolvedExpandedTerms::Empty);
    };
    let field_type = segment
        .field_info(fid, sec)
        .map(|fi| fi.field_type.as_str())
        .unwrap_or("");
    if rejects_term_pattern_queries(field_type) {
        return Err(term_pattern_type_error("regexp", &q.field, field_type));
    }
    let normalized_val = match segment.keyword_normalizer(fid, sec) {
        Some(filters) => {
            quorix_index::apply_normalizer_filters(&filters, std::borrow::Cow::Borrowed(&q.value))
        }
        None => std::borrow::Cow::Borrowed(q.value.as_str()),
    };
    let dfa = compile_regexp(
        normalized_val.as_ref(),
        q.flags,
        q.case_insensitive,
        q.max_determinized_states,
    )?;
    let (Some(dict), Some(postings)) = (segment.term_dict(fid, sec), segment.postings(fid, sec))
    else {
        return Ok(ResolvedExpandedTerms::Empty);
    };
    resolve_dfa_terms(
        &q.field, field_type, q.rewrite, q.boost, &dfa, &dict, postings, max_doc, cancel, breakers,
    )
}

fn resolve_fuzzy_terms<'seg>(
    q: &FuzzyQuery,
    segment: &'seg dyn SegmentReader,
    sec: &SecurityContext,
    max_doc: u32,
    cancel: Option<&CancellationToken>,
    breakers: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<ResolvedExpandedTerms<'seg>> {
    let Some(fid) = segment.field_id_by_name(&q.field, sec) else {
        return Ok(ResolvedExpandedTerms::Empty);
    };
    let field_type = segment
        .field_info(fid, sec)
        .map(|fi| fi.field_type.as_str())
        .unwrap_or("");
    if rejects_term_pattern_queries(field_type) || field_type == "wildcard" {
        return Err(QuorixError::query_creation_failed(term_pattern_type_error(
            "fuzzy", &q.field, field_type,
        )));
    }
    let (Some(dict), Some(postings)) = (segment.term_dict(fid, sec), segment.postings(fid, sec))
    else {
        return Ok(ResolvedExpandedTerms::Empty);
    };
    let normalized_val = match segment.keyword_normalizer(fid, sec) {
        Some(filters) => {
            quorix_index::apply_normalizer_filters(&filters, std::borrow::Cow::Borrowed(&q.value))
        }
        None => std::borrow::Cow::Borrowed(q.value.as_str()),
    };
    let max_clauses = current_bool_max_clause_count();
    let cap = match q.rewrite {
        RewriteMode::ConstantScoreBoolean | RewriteMode::ScoringBoolean => max_clauses + 1,
        RewriteMode::TopTerms(n)
        | RewriteMode::TopTermsBoost(n)
        | RewriteMode::TopTermsBlendedFreqs(n) => n.min(q.max_expansions),
        RewriteMode::ConstantScore => usize::MAX,
    };
    let (expanded, fuzzy_res) = expand_fuzzy_terms_with_cancel_and_breakers(
        &dict,
        normalized_val.as_ref(),
        q.fuzziness,
        q.prefix_length,
        cap,
        q.transpositions,
        cancel,
        breakers,
    )?;
    if matches!(
        q.rewrite,
        RewriteMode::ConstantScoreBoolean | RewriteMode::ScoringBoolean
    ) && expanded.len() > max_clauses
    {
        return Err(too_many_clauses_error(max_clauses));
    }
    if matches!(
        q.rewrite,
        RewriteMode::ConstantScore | RewriteMode::ConstantScoreBoolean
    ) {
        let mut accum = ConstantExpandedAccum::new(postings, max_doc, breakers);
        for item in expanded {
            accum.push(item.meta)?;
        }
        drop(fuzzy_res);
        accum.finish()
    } else {
        let mut candidates = Vec::with_capacity(expanded.len());
        let mut guard = RequestBytesGuard::new(breakers);
        for item in expanded {
            guard.grow(std::mem::size_of::<ExpandedTermCandidate>() as u64)?;
            let live_df = dict.live_doc_freq(&item.meta)?;
            candidates.push(ExpandedTermCandidate {
                meta: item.meta,
                live_df,
                term_boost: item.term_boost,
            });
        }
        drop(fuzzy_res);
        finalize_scored_expanded(
            &q.field,
            q.rewrite,
            q.boost,
            postings,
            candidates,
            guard.into_reservation(),
        )
    }
}

/// Range filter that is checked against the numeric doc-values column of the documents that
/// survive the other clauses of a window, instead of being materialized as a segment-wide bitset.
struct RangeVerify {
    /// Index of the range clause in [`BoolQuery::filter`].
    filter_idx: usize,
    fid: quorix_common::FieldId,
    /// Bounds the column is compared against (float-family bounds normalized like the bitset path).
    query: RangeQuery,
}

/// Evaluation plan of one `bool` node for one segment, decided once before the first window.
struct ResolvedBoolEntry {
    /// Indices into [`BoolQuery::filter`] in evaluation order, without the verified range.
    filter_order: Vec<usize>,
    verify: Option<RangeVerify>,
}

impl<'seg> ResolvedSegmentPlan<'seg> {
    #[allow(clippy::too_many_arguments)]
    fn resolve(
        plan: &Query,
        segment: &'seg dyn SegmentReader,
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        needs_score: bool,
        term_stat_cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
        seg_term_metas: &FastHashMap<SegTermMetaKey, Option<TermMeta>>,
        bm25: Bm25Params,
        cancel: Option<&CancellationToken>,
        breakers: Option<&CircuitBreakerRegistry>,
    ) -> QuorixResult<Self> {
        let mut resolved = Self {
            match_slots: FastHashMap::new(),
            matches: Vec::new(),
            term_nodes: FastHashMap::new(),
            phrase_slots: FastHashMap::new(),
            phrases: Vec::new(),
            bool_entries: FastHashMap::new(),
            verified_ranges: FastHashSet::default(),
            ids_docs: FastHashMap::new(),
            pinned_docs: FastHashMap::new(),
            knn_seg_slots: FastHashMap::new(),
            breakers: breakers.cloned(),
            nested_target_level: 0,
            expanded_terms: FastHashMap::new(),
            interval_terms: FastHashMap::new(),
            span_multi_terms: FastHashMap::new(),
            nested_plans: FastHashMap::new(),
            join_matches: FastHashMap::new(),
            knn_script_hits: FastHashMap::new(),
            cross_fields_plans: FastHashMap::new(),
            combined_fields_plans: FastHashMap::new(),
        };
        let mut analyzed_cache: FastHashMap<(String, String), Vec<AnalyzedTerm>> =
            FastHashMap::new();
        let mut term_memo: FastHashMap<
            (quorix_common::FieldId, Vec<u8>),
            Option<ResolvedTermEntry<'seg>>,
        > = FastHashMap::new();
        let seg_ulid = segment.segment_ulid();
        let priv_token =
            InternalSystemPrivilege::acquire_audited_internal("quorix-query::resolve_plan");
        let _max_doc = segment.doc_count_internal(&priv_token);
        let has_live_docs = segment.effective_live_docs(sec).count_ones() > 0;
        let _ = (cancel, breakers);
        resolve_plan_node(
            plan,
            segment,
            seg_ulid,
            has_live_docs,
            sec,
            analyzers,
            needs_score,
            term_stat_cache,
            seg_term_metas,
            bm25,
            &mut analyzed_cache,
            &mut term_memo,
            &mut resolved,
        )?;
        Ok(resolved)
    }

    fn with_nested_target_level(mut self, target_level: usize) -> Self {
        self.nested_target_level = target_level;
        self
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_single_term<'seg>(
    seg_ulid: SegmentUlid,
    field: &str,
    fid: quorix_common::FieldId,
    dict: Option<&ScopedTermDict<'seg>>,
    postings: Option<&ScopedPostings<'seg>>,
    term_bytes: &[u8],
    seg_term_metas: &FastHashMap<SegTermMetaKey, Option<TermMeta>>,
    term_memo: &mut FastHashMap<(quorix_common::FieldId, Vec<u8>), Option<ResolvedTermEntry<'seg>>>,
) -> QuorixResult<Option<ResolvedTermEntry<'seg>>> {
    let memo_key = (fid, term_bytes.to_vec());
    if let Some(cached) = term_memo.get(&memo_key) {
        return Ok(cached.clone());
    }
    let meta = if let Some(cached_meta) =
        lookup_seg_term_meta(seg_term_metas, seg_ulid, field, term_bytes)
    {
        cached_meta
    } else if let Some(d) = dict {
        d.seek_exact(term_bytes)?
    } else {
        None
    };
    let entry = if let Some(m) = meta {
        let dense = if m.container_mode == CONTAINER_MODE_DENSE_BITSET {
            match postings {
                Some(p) => Some(p.open_dense_bitset(m.to_term_posting_meta())?),
                None => None,
            }
        } else {
            None
        };
        Some(ResolvedTermEntry { meta: m, dense })
    } else {
        None
    };
    term_memo.insert(memo_key, entry.clone());
    Ok(entry)
}

#[allow(clippy::too_many_arguments)]
fn resolve_match_entry<'seg>(
    q: &MatchQuery,
    segment: &'seg dyn SegmentReader,
    seg_ulid: SegmentUlid,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    needs_score: bool,
    term_stat_cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    seg_term_metas: &FastHashMap<SegTermMetaKey, Option<TermMeta>>,
    bm25: Bm25Params,
    analyzed_cache: &mut FastHashMap<(String, String), Vec<AnalyzedTerm>>,
    term_memo: &mut FastHashMap<(quorix_common::FieldId, Vec<u8>), Option<ResolvedTermEntry<'seg>>>,
) -> QuorixResult<ResolvedMatchEntry<'seg>> {
    let empty = |fid: Option<quorix_common::FieldId>, constant_score: bool| ResolvedMatchEntry {
        fid,
        postings: None,
        no_match: true,
        tokens_empty: false,
        constant_score,
        tokens: Vec::new(),
        mults: Vec::new(),
        terms: Vec::new(),
        scorers: Vec::new(),
        synonym_groups: Vec::new(),
        synonym_scorers: Vec::new(),
        required: 0,
        norms: None,
    };
    let Some(fid) = segment.field_id_by_name(&q.field, sec) else {
        return Ok(empty(None, false));
    };
    let field_info = segment.field_info(fid, sec);
    let constant_score = field_info.is_some_and(|fi| is_constant_score_field_type(&fi.field_type));
    let analyzer_name = q
        .analyzer
        .as_deref()
        .or_else(|| {
            field_info
                .and_then(|fi| fi.analyzer.as_deref())
                .map(|name| analyzers.search_name_for(name))
        })
        .unwrap_or(
            if constant_score && field_info.is_some_and(|fi| fi.field_type != "match_only_text") {
                "keyword"
            } else {
                analyzers.default_search_name()
            },
        );
    let tokens_with_pos =
        analyze_and_dedup_cached(analyzers, analyzer_name, &q.query, analyzed_cache)?;
    if tokens_with_pos.is_empty() {
        let mut entry = empty(Some(fid), constant_score);
        entry.no_match = false;
        entry.tokens_empty = true;
        return Ok(entry);
    }
    let PlannedMatchTokens {
        tokens: unique_tokens,
        mults,
        synonym_groups,
        clause_count,
        required,
    } = plan_match_tokens(tokens_with_pos, q);

    let (Some(dict), Some(postings_view)) =
        (segment.term_dict(fid, sec), segment.postings(fid, sec))
    else {
        let mut entry = empty(Some(fid), constant_score);
        if constant_score {
            entry.no_match = false;
        }
        return Ok(entry);
    };

    let mut terms = Vec::with_capacity(unique_tokens.len());
    for tok in &unique_tokens {
        terms.push(resolve_single_term(
            seg_ulid,
            &q.field,
            fid,
            Some(&dict),
            Some(&postings_view),
            tok.as_bytes(),
            seg_term_metas,
            term_memo,
        )?);
    }

    let mut no_match = q.operator == MatchOperator::And
        && if synonym_groups.is_empty() {
            terms.iter().any(Option::is_none)
        } else {
            synonym_groups
                .iter()
                .any(|group| group.iter().all(|&i| terms[i].is_none()))
        };
    if required > clause_count.max(1) {
        no_match = true;
    }

    let scorers = if needs_score && !constant_score && !no_match {
        let mut out = Vec::with_capacity(unique_tokens.len());
        for (idx, tok) in unique_tokens.iter().enumerate() {
            if terms[idx].is_some() {
                out.push(Some(bm25_scorer_from_cache(
                    &q.field,
                    tok.as_bytes(),
                    weighted_boost(q.boost, mults[idx]),
                    term_stat_cache,
                    bm25,
                )?));
            } else {
                out.push(None);
            }
        }
        out
    } else {
        vec![None; unique_tokens.len()]
    };

    let synonym_scorers =
        if needs_score && !constant_score && !no_match && !synonym_groups.is_empty() {
            let mut out = Vec::with_capacity(synonym_groups.len());
            for group in &synonym_groups {
                let mut blended_df = 0_u64;
                let mut blended_field = ShardFieldStats::new(0, 0);
                let mut any_present = false;
                for &tok_idx in group {
                    let Some(ref t_entry) = terms[tok_idx] else {
                        continue;
                    };
                    any_present = true;
                    let key = (q.field.clone(), unique_tokens[tok_idx].as_bytes().to_vec());
                    if let Some(&(fs, df)) = term_stat_cache.get(&key) {
                        blended_df = blended_df.max(df);
                        if fs.doc_count > blended_field.doc_count {
                            blended_field = fs;
                        }
                    } else {
                        blended_df = blended_df.max(u64::from(t_entry.meta.doc_freq));
                    }
                }
                if any_present {
                    let safe_field = if blended_field.doc_count == 0 {
                        ShardFieldStats::new(1, 1)
                    } else {
                        blended_field
                    };
                    let safe_df = blended_df.min(safe_field.doc_count);
                    let bm25_stats = TermBm25Stats::new(safe_field, safe_df, q.boost);
                    out.push(Some(Bm25Scorer::new(bm25, bm25_stats)?));
                } else {
                    out.push(None);
                }
            }
            out
        } else {
            vec![None; synonym_groups.len()]
        };

    let norms = if constant_score {
        None
    } else {
        segment.norms(fid, sec)
    };
    Ok(ResolvedMatchEntry {
        fid: Some(fid),
        postings: Some(postings_view.clone()),
        no_match,
        tokens_empty: false,
        constant_score,
        tokens: unique_tokens,
        mults,
        terms,
        scorers,
        synonym_groups,
        synonym_scorers,
        required,
        norms,
    })
}

/// Number of documents a resolved required clause can match in the segment at most, or `None`
/// when the clause is not a plain `term` / `match` over postings or an exact numeric BKD tree.
fn required_clause_doc_bound(
    clause: &Query,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    resolved: &ResolvedSegmentPlan<'_>,
) -> Option<u64> {
    match clause {
        Query::Term(t) => {
            if let Some(entry) = resolved.term_nodes.get(&std::ptr::from_ref(t).addr())
                && entry.postings.is_some()
            {
                return Some(
                    entry
                        .resolved
                        .as_ref()
                        .map_or(0, |r| u64::from(r.meta.doc_freq)),
                );
            }
            fast_term_doc_bound(t, segment, sec)
        }
        Query::Match(m) => {
            let slot = *resolved.match_slots.get(&std::ptr::from_ref(m).addr())?;
            let entry = &resolved.matches[slot];
            if entry.no_match {
                return Some(0);
            }
            if entry.tokens_empty || !entry.synonym_groups.is_empty() || entry.postings.is_none() {
                return None;
            }
            let dfs = entry
                .terms
                .iter()
                .map(|t| t.as_ref().map_or(0, |r| u64::from(r.meta.doc_freq)));
            match m.operator {
                MatchOperator::And => dfs.min(),
                MatchOperator::Or if entry.required <= 1 => Some(dfs.sum()),
                MatchOperator::Or => None,
            }
        }
        _ => None,
    }
}

/// `true` when a range bound is a raw string, which numeric and date fields reject (or coerce)
/// while the range is evaluated.
fn range_has_keyword_bound(q: &RangeQuery) -> bool {
    matches!(
        q.lower,
        RangeBound::Included(crate::dsl::RangeValue::Keyword(_))
            | RangeBound::Excluded(crate::dsl::RangeValue::Keyword(_))
    ) || matches!(
        q.upper,
        RangeBound::Included(crate::dsl::RangeValue::Keyword(_))
            | RangeBound::Excluded(crate::dsl::RangeValue::Keyword(_))
    )
}

/// Decides whether the range filter `q` is cheaper to check per surviving document than to
/// materialize: the numeric column must be single-valued, the BKD point count of the range must
/// be exact and at least `8 * min_required_docs`, and no bitset for the range may be cached yet.
/// Every other case keeps the bitset path, so its results and errors stay the reference.
fn range_verify_candidate(
    q: &RangeQuery,
    filter_idx: usize,
    min_required_docs: u64,
    segment: &dyn SegmentReader,
    _seg_ulid: SegmentUlid,
    sec: &SecurityContext,
) -> Option<RangeVerify> {
    use quorix_index::BkdKeyKind;

    if range_has_keyword_bound(q) {
        return None;
    }
    let fid = segment.field_id_by_name(&q.field, sec)?;
    let family =
        crate::float_lit::FloatFamily::from_field_type(&segment.field_info(fid, sec)?.field_type);
    let query = match family {
        Some(f) => crate::float_lit::normalize_range(f, q).ok()?,
        None => q.clone(),
    };
    if family.is_some() && crate::float_lit::range_touches_zero(&query) {
        // The bitset path scans these with the total order (`-0.0 < +0.0`).
        return None;
    }
    let dv = segment
        .doc_values(fid, sec)
        .filter(ScopedDocValues::is_numeric)?;
    if dv.is_multi_valued() {
        return None;
    }
    let bkd = segment.bkd_tree(fid, sec)?;
    // Only without deletions or DLS is the exact count an O(log n) tree walk.
    bkd.point_count_shortcut()?;
    let paired = matches!(
        (bkd.key_kind(), dv.raw_column_kind()),
        (BkdKeyKind::I64, ColumnKind::NumericI64)
            | (BkdKeyKind::U64, ColumnKind::NumericU64)
            | (BkdKeyKind::F64, ColumnKind::NumericF64)
            | (BkdKeyKind::DateMillis, ColumnKind::DateMillis)
    );
    if !paired {
        return None;
    }
    let bkd_q = query.to_bkd_query(bkd.key_kind())?;
    let matched = bkd.count_range(&bkd_q).ok()?;
    if min_required_docs.saturating_mul(8) > matched {
        return None;
    }
    let cached = segment_filter_cache_get(
        segment,
        FilterCacheKey::Range(RangeCacheKey::from_query(q)),
        sec,
    );
    if cached.is_some() {
        return None;
    }
    Some(RangeVerify {
        filter_idx,
        fid,
        query,
    })
}

/// `true` when `clause` is a `term` or `range` over a float-family field whose literal the
/// window evaluator rejects with a validation error (non-finite bound, non-numeric term).
fn float_clause_fails_validation(
    clause: &Query,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> bool {
    let field = match clause {
        Query::Term(t) => &t.field,
        Query::Range(r) => &r.field,
        _ => return false,
    };
    let Some(family) = segment
        .field_id_by_name(field, sec)
        .and_then(|fid| segment.field_info(fid, sec))
        .and_then(|fi| crate::float_lit::FloatFamily::from_field_type(&fi.field_type))
    else {
        return false;
    };
    match clause {
        Query::Term(t) => crate::float_lit::term_target(family, &t.value).is_err(),
        Query::Range(r) => crate::float_lit::normalize_range(family, r).is_err(),
        _ => false,
    }
}

/// Builds the per-segment evaluation plan of `b`: the order of its `filter` clauses and the range
/// filter (if any) to verify against doc values.
///
/// Bitset-backed clauses run first, `term` clauses by ascending document frequency so the
/// rarest one empties a window earliest. The order is only changed when every such clause is a
/// `term` over postings or a range without string bounds that cannot raise a validation error
/// (a float-family bound or term literal that `float_lit` rejects); any other clause could raise
/// one that an earlier empty window would hide.
fn resolve_bool_entry(
    b: &BoolQuery,
    segment: &dyn SegmentReader,
    seg_ulid: SegmentUlid,
    sec: &SecurityContext,
    resolved: &ResolvedSegmentPlan<'_>,
) -> Option<ResolvedBoolEntry> {
    if b.filter.is_empty() {
        return None;
    }
    let mut bitset_backed: Vec<(usize, u8, u64)> = Vec::new();
    let mut other: Vec<usize> = Vec::new();
    let mut reorder = true;
    for (idx, clause) in b.filter.iter().enumerate() {
        if filter_cost_class(clause) != 0 {
            other.push(idx);
            continue;
        }
        if float_clause_fails_validation(clause, segment, sec) {
            reorder = false;
        }
        match clause {
            Query::Term(t) => match resolved.term_nodes.get(&std::ptr::from_ref(t).addr()) {
                Some(entry) if entry.postings.is_some() => {
                    let est = entry
                        .resolved
                        .as_ref()
                        .map_or(0, |r| u64::from(r.meta.doc_freq));
                    bitset_backed.push((idx, 0, est));
                }
                _ => {
                    if let Some(est) = fast_term_doc_bound(t, segment, sec) {
                        // Selective numeric terms cache a bitset once and run before ranges;
                        // wide numeric terms scan doc values per window and run after ranges.
                        let total = segment
                            .field_id_by_name(&t.field, sec)
                            .and_then(|fid| segment.bkd_tree(fid, sec))
                            .and_then(|bkd| bkd.point_count_shortcut());
                        let group = if total.is_some_and(|tot| est.saturating_mul(16) <= tot) {
                            0
                        } else {
                            2
                        };
                        bitset_backed.push((idx, group, est));
                    } else {
                        reorder = false;
                        bitset_backed.push((idx, 1, 0));
                    }
                }
            },
            Query::Range(r) if !range_has_keyword_bound(r) => bitset_backed.push((idx, 1, 0)),
            _ => {
                reorder = false;
                bitset_backed.push((idx, 1, 0));
            }
        }
    }
    if reorder {
        bitset_backed.sort_by_key(|&(idx, group, est)| (group, est, idx));
    }

    let min_required_docs = b
        .must
        .iter()
        .chain(&b.filter)
        .filter_map(|c| required_clause_doc_bound(c, segment, sec, resolved))
        .min();
    let verify = min_required_docs.and_then(|min_docs| {
        b.filter
            .iter()
            .enumerate()
            .find_map(|(idx, clause)| match clause {
                Query::Range(r) => range_verify_candidate(r, idx, min_docs, segment, seg_ulid, sec),
                _ => None,
            })
    });
    let verified_idx = verify.as_ref().map(|v| v.filter_idx);
    let filter_order = bitset_backed
        .into_iter()
        .map(|(idx, _, _)| idx)
        .chain(other)
        .filter(|&idx| Some(idx) != verified_idx)
        .collect();
    Some(ResolvedBoolEntry {
        filter_order,
        verify,
    })
}

#[allow(clippy::too_many_arguments)]
fn resolve_plan_node<'seg>(
    query: &Query,
    segment: &'seg dyn SegmentReader,
    seg_ulid: SegmentUlid,
    has_live_docs: bool,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    needs_score: bool,
    term_stat_cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    seg_term_metas: &FastHashMap<SegTermMetaKey, Option<TermMeta>>,
    bm25: Bm25Params,
    analyzed_cache: &mut FastHashMap<(String, String), Vec<AnalyzedTerm>>,
    term_memo: &mut FastHashMap<(quorix_common::FieldId, Vec<u8>), Option<ResolvedTermEntry<'seg>>>,
    out: &mut ResolvedSegmentPlan<'seg>,
) -> QuorixResult<()> {
    match query {
        Query::Ids(q) => {
            let addr = std::ptr::from_ref(q).addr();
            out.ids_docs
                .entry(addr)
                .or_insert_with(|| lookup_ids_in_segment(&q.values, segment, sec));
        }
        Query::Match(q) => {
            let addr = std::ptr::from_ref(q).addr();
            if !out.match_slots.contains_key(&addr) {
                let entry = resolve_match_entry(
                    q,
                    segment,
                    seg_ulid,
                    sec,
                    analyzers,
                    needs_score,
                    term_stat_cache,
                    seg_term_metas,
                    bm25,
                    analyzed_cache,
                    term_memo,
                )?;
                let slot = out.matches.len();
                out.matches.push(entry);
                out.match_slots.insert(addr, slot);
            }
        }
        Query::Term(q) => {
            let addr = std::ptr::from_ref(q).addr();
            if !out.term_nodes.contains_key(&addr)
                && let Some(fid) = segment.field_id_by_name(&q.field, sec)
            {
                let field_type = segment
                    .field_info(fid, sec)
                    .map(|fi| fi.field_type.as_str())
                    .unwrap_or("");
                if !matches!(field_type, "date" | "date_nanos") {
                    let is_const_score = q.doc_freq.is_none()
                        && is_constant_score_field_type(field_type)
                        && !is_join_link_field(&q.field);
                    let term_str = q.value.as_term_string();
                    let is_cidr = field_type == "ip" && term_str.contains('/');
                    let skip_ip_no_dict =
                        field_type == "ip" && segment.term_dict(fid, sec).is_none();
                    if !is_cidr && !skip_ip_no_dict {
                        let dict = segment.term_dict(fid, sec);
                        let postings = segment.postings(fid, sec);
                        let resolved = if dict.is_some() && postings.is_some() {
                            resolve_single_term(
                                seg_ulid,
                                &q.field,
                                fid,
                                dict.as_ref(),
                                postings.as_ref(),
                                term_str.as_bytes(),
                                seg_term_metas,
                                term_memo,
                            )?
                        } else {
                            None
                        };
                        let scorer = if needs_score && !is_const_score && resolved.is_some() {
                            Some(term_scorer(q, term_stat_cache, bm25)?)
                        } else {
                            None
                        };
                        let norms = if needs_score && !is_const_score && resolved.is_some() {
                            segment.norms(fid, sec)
                        } else {
                            None
                        };
                        out.term_nodes.insert(
                            addr,
                            ResolvedTermNodeEntry {
                                postings: postings.clone(),
                                resolved,
                                scorer,
                                norms,
                                is_const_score,
                            },
                        );
                    }
                }
            }
        }
        Query::MatchPhrase(q) => {
            let trimmed = q.query.trim();
            let is_single_numeric = !trimmed.is_empty()
                && !trimmed.chars().any(char::is_whitespace)
                && segment
                    .field_id_by_name(&q.field, sec)
                    .and_then(|fid| segment.field_info(fid, sec))
                    .is_some_and(|fi| is_numeric_field_type(&fi.field_type));
            if !is_single_numeric {
                let addr = std::ptr::from_ref(q).addr();
                if !out.phrase_slots.contains_key(&addr) {
                    let entry = resolve_match_phrase_entry(
                        q,
                        segment,
                        sec,
                        analyzers,
                        bm25,
                        term_stat_cache,
                    )?;
                    let slot = out.phrases.len();
                    out.phrases.push(entry);
                    out.phrase_slots.insert(addr, slot);
                }
            }
        }
        Query::MatchPhrasePrefix(q) => {
            let addr = std::ptr::from_ref(q).addr();
            if !out.phrase_slots.contains_key(&addr) {
                let entry = resolve_match_phrase_prefix_entry(
                    q,
                    segment,
                    sec,
                    analyzers,
                    bm25,
                    term_stat_cache,
                )?;
                let slot = out.phrases.len();
                out.phrases.push(entry);
                out.phrase_slots.insert(addr, slot);
            }
        }
        Query::Bool(b) => {
            for c in &b.must {
                resolve_plan_node(
                    c,
                    segment,
                    seg_ulid,
                    has_live_docs,
                    sec,
                    analyzers,
                    needs_score,
                    term_stat_cache,
                    seg_term_metas,
                    bm25,
                    analyzed_cache,
                    term_memo,
                    out,
                )?;
            }
            for c in &b.should {
                resolve_plan_node(
                    c,
                    segment,
                    seg_ulid,
                    has_live_docs,
                    sec,
                    analyzers,
                    needs_score,
                    term_stat_cache,
                    seg_term_metas,
                    bm25,
                    analyzed_cache,
                    term_memo,
                    out,
                )?;
            }
            for c in &b.filter {
                resolve_plan_node(
                    c,
                    segment,
                    seg_ulid,
                    has_live_docs,
                    sec,
                    analyzers,
                    false,
                    term_stat_cache,
                    seg_term_metas,
                    bm25,
                    analyzed_cache,
                    term_memo,
                    out,
                )?;
            }
            for c in &b.must_not {
                resolve_plan_node(
                    c,
                    segment,
                    seg_ulid,
                    has_live_docs,
                    sec,
                    analyzers,
                    false,
                    term_stat_cache,
                    seg_term_metas,
                    bm25,
                    analyzed_cache,
                    term_memo,
                    out,
                )?;
            }
            let addr = std::ptr::from_ref(b).addr();
            if !out.bool_entries.contains_key(&addr)
                && let Some(entry) = resolve_bool_entry(b, segment, seg_ulid, sec, out)
            {
                if let Some(v) = &entry.verify
                    && let Some(Query::Range(r)) = b.filter.get(v.filter_idx)
                {
                    out.verified_ranges.insert(std::ptr::from_ref(r).addr());
                }
                out.bool_entries.insert(addr, entry);
            }
        }
        Query::ConstantScore(q) => {
            resolve_plan_node(
                &q.filter,
                segment,
                seg_ulid,
                has_live_docs,
                sec,
                analyzers,
                false,
                term_stat_cache,
                seg_term_metas,
                bm25,
                analyzed_cache,
                term_memo,
                out,
            )?;
        }
        Query::Boosting(q) => {
            resolve_plan_node(
                &q.positive,
                segment,
                seg_ulid,
                has_live_docs,
                sec,
                analyzers,
                needs_score,
                term_stat_cache,
                seg_term_metas,
                bm25,
                analyzed_cache,
                term_memo,
                out,
            )?;
            resolve_plan_node(
                &q.negative,
                segment,
                seg_ulid,
                has_live_docs,
                sec,
                analyzers,
                needs_score,
                term_stat_cache,
                seg_term_metas,
                bm25,
                analyzed_cache,
                term_memo,
                out,
            )?;
        }
        Query::DisMax(q) => {
            for c in &q.queries {
                resolve_plan_node(
                    c,
                    segment,
                    seg_ulid,
                    has_live_docs,
                    sec,
                    analyzers,
                    needs_score,
                    term_stat_cache,
                    seg_term_metas,
                    bm25,
                    analyzed_cache,
                    term_memo,
                    out,
                )?;
            }
        }
        Query::FunctionScore(q) => {
            let child_score = needs_score || q.min_score.is_some();
            resolve_plan_node(
                &q.query,
                segment,
                seg_ulid,
                has_live_docs,
                sec,
                analyzers,
                child_score,
                term_stat_cache,
                seg_term_metas,
                bm25,
                analyzed_cache,
                term_memo,
                out,
            )?;
            for f in &q.functions {
                if let Some(filter) = &f.filter {
                    resolve_plan_node(
                        filter,
                        segment,
                        seg_ulid,
                        has_live_docs,
                        sec,
                        analyzers,
                        false,
                        term_stat_cache,
                        seg_term_metas,
                        bm25,
                        analyzed_cache,
                        term_memo,
                        out,
                    )?;
                }
            }
        }
        Query::Sltr(q) => {
            for feature in q.model.features.iter().filter_map(|f| f.query.as_ref()) {
                resolve_plan_node(
                    feature,
                    segment,
                    seg_ulid,
                    has_live_docs,
                    sec,
                    analyzers,
                    true,
                    term_stat_cache,
                    seg_term_metas,
                    bm25,
                    analyzed_cache,
                    term_memo,
                    out,
                )?;
            }
        }
        Query::ScriptScore(q) => {
            if has_live_docs
                && q.script.lang.eq_ignore_ascii_case("knn")
                && q.script.source.trim() == "knn_score"
            {
                let addr = std::ptr::from_ref(q).addr();
                out.knn_script_hits
                    .entry(addr)
                    .or_insert_with(LazyCell::new);
            }
            resolve_plan_node(
                &q.query,
                segment,
                seg_ulid,
                has_live_docs,
                sec,
                analyzers,
                needs_score,
                term_stat_cache,
                seg_term_metas,
                bm25,
                analyzed_cache,
                term_memo,
                out,
            )?;
        }
        Query::KnnResolved(q) => {
            if let Some(slot) = q.segment_slot(seg_ulid) {
                out.knn_seg_slots
                    .insert(std::ptr::from_ref(q.as_ref()).addr(), slot);
            }
        }
        Query::Pinned(q) => {
            out.pinned_docs
                .entry(std::ptr::from_ref(q).addr())
                .or_insert_with(|| pinned_docs_in_segment(q, segment, sec));
            resolve_plan_node(
                &q.organic,
                segment,
                seg_ulid,
                has_live_docs,
                sec,
                analyzers,
                needs_score,
                term_stat_cache,
                seg_term_metas,
                bm25,
                analyzed_cache,
                term_memo,
                out,
            )?;
        }
        Query::Hybrid(q) => {
            if let Some(filter) = q.filter.as_deref() {
                resolve_plan_node(
                    filter,
                    segment,
                    seg_ulid,
                    has_live_docs,
                    sec,
                    analyzers,
                    false,
                    term_stat_cache,
                    seg_term_metas,
                    bm25,
                    analyzed_cache,
                    term_memo,
                    out,
                )?;
            }
            for sub in &q.queries {
                resolve_plan_node(
                    sub,
                    segment,
                    seg_ulid,
                    has_live_docs,
                    sec,
                    analyzers,
                    needs_score,
                    term_stat_cache,
                    seg_term_metas,
                    bm25,
                    analyzed_cache,
                    term_memo,
                    out,
                )?;
            }
        }
        Query::Prefix(q) if has_live_docs => {
            let addr = std::ptr::from_ref(q).addr();
            out.expanded_terms.entry(addr).or_insert_with(LazyCell::new);
        }
        Query::Wildcard(q) if has_live_docs => {
            let addr = std::ptr::from_ref(q).addr();
            out.expanded_terms.entry(addr).or_insert_with(LazyCell::new);
        }
        Query::Regexp(q) if has_live_docs => {
            let addr = std::ptr::from_ref(q).addr();
            out.expanded_terms.entry(addr).or_insert_with(LazyCell::new);
        }
        Query::Fuzzy(q) if has_live_docs => {
            let addr = std::ptr::from_ref(q).addr();
            out.expanded_terms.entry(addr).or_insert_with(LazyCell::new);
        }
        Query::Intervals(q) if has_live_docs => {
            let addr = std::ptr::from_ref(q).addr();
            out.interval_terms.entry(addr).or_insert_with(LazyCell::new);
        }
        Query::Span(q) if has_live_docs => {
            let addr = std::ptr::from_ref(q).addr();
            out.span_multi_terms
                .entry(addr)
                .or_insert_with(LazyCell::new);
        }
        Query::Nested(q) if has_live_docs => {
            let addr = std::ptr::from_ref(q).addr();
            out.nested_plans.entry(addr).or_insert_with(LazyCell::new);
        }
        Query::HasChild(q) if has_live_docs && q.resolved.is_none() => {
            let addr = std::ptr::from_ref(q).addr();
            out.join_matches.entry(addr).or_insert_with(LazyCell::new);
        }
        Query::HasParent(q) if has_live_docs && q.resolved.is_none() => {
            let addr = std::ptr::from_ref(q).addr();
            out.join_matches.entry(addr).or_insert_with(LazyCell::new);
        }
        Query::ParentId(q) if has_live_docs => {
            let addr = std::ptr::from_ref(q).addr();
            out.join_matches.entry(addr).or_insert_with(LazyCell::new);
        }
        Query::MultiMatch(q)
            if has_live_docs && matches!(q.query_type, crate::dsl::MultiMatchType::CrossFields) =>
        {
            let addr = std::ptr::from_ref(q).addr();
            out.cross_fields_plans
                .entry(addr)
                .or_insert_with(LazyCell::new);
        }
        Query::CombinedFields(q) if has_live_docs => {
            let addr = std::ptr::from_ref(q).addr();
            out.combined_fields_plans
                .entry(addr)
                .or_insert_with(LazyCell::new);
        }
        _ => {}
    }
    Ok(())
}

/// Per-slot `f64` sums of the clause scores of one window.
///
/// Lucene adds the `f32` scores of a conjunction or disjunction in a `double` and narrows once.
/// Two scores add the same way in `f32`; with three or more clauses each clause scores into
/// `part` (all zero between clauses), [`Self::fold`] adds it into `sums`, and [`Self::finish`]
/// narrows the sums of the matching documents.
struct WideSums {
    sums: [f64; MICRO_BATCH_DOCS],
    part: ScoreBuffer,
}

impl WideSums {
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            sums: [0.0; MICRO_BATCH_DOCS],
            part: ScoreBuffer::new(),
        })
    }

    /// Adds the scores a clause wrote for the slots of `mask` into the sums and clears them.
    #[inline]
    fn fold(&mut self, mask: &SelectionMask) {
        mask.for_each_active(|rel| {
            let slot = usize::from(rel);
            self.sums[slot] += f64::from(self.part.0[slot]);
            self.part.0[slot] = 0.0;
        });
    }

    /// Adds the narrowed sums of the `keep` slots to `out` and zeroes every sum of `dirty`.
    #[inline]
    fn finish(&mut self, dirty: &SelectionMask, keep: &SelectionMask, out: &mut ScoreBuffer) {
        dirty.for_each_active(|rel| {
            let slot = usize::from(rel);
            if keep.is_set(slot) {
                out.0[slot] += self.sums[slot] as f32;
            }
            self.sums[slot] = 0.0;
        });
    }

    /// Zeroes the sums of the `dirty` slots without using them.
    #[inline]
    fn discard(&mut self, dirty: &SelectionMask) {
        dirty.for_each_active(|rel| self.sums[usize::from(rel)] = 0.0);
    }
}

/// Reusable per-worker scratch buffers that eliminate per-window/per-term stack zeroing.
pub(crate) struct WindowScratch {
    tfs: [u32; MICRO_BATCH_DOCS],
    active_docs: ActiveDocIds,
    active_tfs: [u32; MICRO_BATCH_DOCS],
    norms_tail: [u8; MICRO_BATCH_DOCS],
    norms_tail_dirty: bool,
    score_pool: Vec<ScoreBuffer>,
    dummy_pool: Vec<ScoreBuffer>,
    /// Boxed score buffers whose content is irrelevant (filter / `must_not` / non-scoring runs).
    dummy_boxes: Vec<Box<ScoreBuffer>>,
    /// Boxed score buffers that are all zero while they sit in the pool.
    clean_boxes: Vec<Box<ScoreBuffer>>,
    /// All-zero [`WideSums`] for windows that sum three or more clause scores.
    wide_pool: Vec<Box<WideSums>>,
    /// Per-segment memo of resolved filter bitsets, looked up without hashing or allocating.
    filter_memo: FilterMemo,
    /// Compiled scripts of the segment, so that a script is not compiled once per window.
    scripts: Vec<SegmentScript>,
    /// Compiled `intervals` script filters reused across windows of the segment.
    interval_scripts: FastHashMap<usize, crate::script_exec::CompiledSearchScript>,
    /// Last evaluated child window per active `nested` query node so shared boundary child windows
    /// are evaluated at most once.
    nested_child_windows: Vec<crate::joining::NestedChildWindowCache>,
}

/// A script compiled for the segment that is searched.
struct SegmentScript {
    spec: crate::script_exec::ScriptSpec,
    context: quorix_painless::ScriptContext,
    compiled: crate::script_exec::CompiledSearchScript,
}

/// Compiled scripts that are kept; a query with more scripts compiles the others per window.
const SEGMENT_SCRIPTS_MAX: usize = 16;

/// Takes the compiled `spec` out of the scratch, or compiles it; [`keep_script`] puts it back.
fn take_script(
    spec: &crate::script_exec::ScriptSpec,
    context: quorix_painless::ScriptContext,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<SegmentScript> {
    let scripts = &mut ctx.scratch.scripts;
    if let Some(at) = scripts
        .iter()
        .position(|s| s.context == context && s.spec == *spec)
    {
        let mut cached = scripts.swap_remove(at);
        cached.compiled.set_cancel(ctx.cancel);
        return Ok(cached);
    }
    let live = u64::from(ctx.segment.effective_live_docs(ctx.sec).count_ones());
    let mut compiled =
        crate::script_exec::CompiledSearchScript::compile_for_segment(spec, context, live)?;
    compiled.set_cancel(ctx.cancel);
    Ok(SegmentScript {
        spec: spec.clone(),
        context,
        compiled,
    })
}

fn keep_script(mut script: SegmentScript, ctx: &mut ExecCtx<'_, '_>) {
    script.compiled.set_cancel(None);
    if ctx.scratch.scripts.len() < SEGMENT_SCRIPTS_MAX {
        ctx.scratch.scripts.push(script);
    }
}

/// Maximum entries per [`FilterMemo`] list; further filters use the regular caches.
const FILTER_MEMO_MAX: usize = 16;

/// Small linear memo in front of the hashed filter caches: the same range / term filter is
/// evaluated once per 1024-doc window, and building its cache key (string clones plus hashing)
/// per window cost more than slicing the cached bitset. Entries are compared structurally, so a
/// temporary rewritten query node that reuses an address can never alias another filter.
#[derive(Default)]
struct FilterMemo {
    ranges: Vec<(RangeCacheKey, Arc<FixedBitset>)>,
    terms: Vec<(String, TermValue, Arc<FixedBitset>)>,
    float_terms: Vec<(String, TermValue, quorix_common::FieldId, f64)>,
}

fn range_value_matches(k: &RangeValueKey, v: &crate::dsl::RangeValue) -> bool {
    match (k, v) {
        (RangeValueKey::Int(a), crate::dsl::RangeValue::Int(b)) => a == b,
        (RangeValueKey::Uint(a), crate::dsl::RangeValue::Uint(b)) => a == b,
        (RangeValueKey::Float(a), crate::dsl::RangeValue::Float(b)) => *a == b.to_bits(),
        (RangeValueKey::DateMillis(a), crate::dsl::RangeValue::DateMillis(b)) => a == b,
        (RangeValueKey::Keyword(a), crate::dsl::RangeValue::Keyword(b)) => {
            a.as_slice() == b.as_bytes()
        }
        _ => false,
    }
}

fn range_bound_matches(k: &RangeBoundKey, b: &RangeBound) -> bool {
    match (k, b) {
        (RangeBoundKey::Unbounded, RangeBound::Unbounded) => true,
        (RangeBoundKey::Included(a), RangeBound::Included(v))
        | (RangeBoundKey::Excluded(a), RangeBound::Excluded(v)) => range_value_matches(a, v),
        _ => false,
    }
}

/// Bit-exact structural equality (so `-0.0` and `+0.0` stay distinct).
fn term_value_same(a: &TermValue, b: &TermValue) -> bool {
    match (a, b) {
        (TermValue::String(x), TermValue::String(y)) => x == y,
        (TermValue::Int(x), TermValue::Int(y)) => x == y,
        (TermValue::Uint(x), TermValue::Uint(y)) => x == y,
        (TermValue::Float(x), TermValue::Float(y)) => x.to_bits() == y.to_bits(),
        (TermValue::Bool(x), TermValue::Bool(y)) => x == y,
        _ => false,
    }
}

impl FilterMemo {
    #[inline]
    fn range_lookup(&self, q: &RangeQuery) -> Option<&Arc<FixedBitset>> {
        self.ranges
            .iter()
            .find(|(k, _)| {
                k.field == q.field
                    && range_bound_matches(&k.lower, &q.lower)
                    && range_bound_matches(&k.upper, &q.upper)
            })
            .map(|(_, bs)| bs)
    }

    fn range_insert(&mut self, key: &RangeCacheKey, bitset: &Arc<FixedBitset>) {
        if self.ranges.len() < FILTER_MEMO_MAX && !self.ranges.iter().any(|(k, _)| k == key) {
            self.ranges.push((key.clone(), Arc::clone(bitset)));
        }
    }

    #[inline]
    fn term_lookup(&self, field: &str, value: &TermValue) -> Option<&Arc<FixedBitset>> {
        self.terms
            .iter()
            .find(|(f, v, _)| f == field && term_value_same(v, value))
            .map(|(_, _, bs)| bs)
    }

    fn term_insert(&mut self, field: &str, value: &TermValue, bitset: &Arc<FixedBitset>) {
        if self.terms.len() < FILTER_MEMO_MAX && self.term_lookup(field, value).is_none() {
            self.terms
                .push((field.to_owned(), value.clone(), Arc::clone(bitset)));
        }
    }

    #[inline]
    fn float_lookup(
        &self,
        field: &str,
        value: &TermValue,
    ) -> Option<(quorix_common::FieldId, f64)> {
        self.float_terms
            .iter()
            .find(|(f, v, _, _)| f == field && term_value_same(v, value))
            .map(|&(_, _, fid, target)| (fid, target))
    }

    fn float_insert(
        &mut self,
        field: &str,
        value: &TermValue,
        fid: quorix_common::FieldId,
        target: f64,
    ) {
        if self.float_terms.len() < FILTER_MEMO_MAX && self.float_lookup(field, value).is_none() {
            self.float_terms
                .push((field.to_owned(), value.clone(), fid, target));
        }
    }
}

impl WindowScratch {
    fn new() -> Self {
        Self {
            tfs: [0_u32; MICRO_BATCH_DOCS],
            active_docs: ActiveDocIds::new(),
            active_tfs: [0_u32; MICRO_BATCH_DOCS],
            norms_tail: [OMITTED_NORM_BYTE; MICRO_BATCH_DOCS],
            norms_tail_dirty: false,
            score_pool: Vec::new(),
            dummy_pool: Vec::new(),
            dummy_boxes: Vec::new(),
            clean_boxes: Vec::new(),
            wide_pool: Vec::new(),
            filter_memo: FilterMemo::default(),
            scripts: Vec::new(),
            interval_scripts: FastHashMap::new(),
            nested_child_windows: Vec::new(),
        }
    }

    /// Takes an all-zero [`WideSums`].
    #[inline]
    fn take_wide(&mut self) -> Box<WideSums> {
        self.wide_pool.pop().unwrap_or_else(WideSums::new_boxed)
    }

    /// Returns a [`WideSums`] that [`WideSums::finish`] or [`WideSums::discard`] has zeroed.
    #[inline]
    fn return_wide(&mut self, wide: Box<WideSums>) {
        self.wide_pool.push(wide);
    }

    /// Takes a score buffer whose content must not be read (no zeroing, no 4 KiB copy).
    #[inline]
    fn take_dummy_box(&mut self) -> Box<ScoreBuffer> {
        self.dummy_boxes
            .pop()
            .unwrap_or_else(|| Box::new(ScoreBuffer::new()))
    }

    #[inline]
    fn give_dummy_box(&mut self, buf: Box<ScoreBuffer>) {
        self.dummy_boxes.push(buf);
    }

    /// Takes an all-zero score buffer.
    #[inline]
    fn take_clean_box(&mut self) -> Box<ScoreBuffer> {
        self.clean_boxes
            .pop()
            .unwrap_or_else(|| Box::new(ScoreBuffer::new()))
    }

    /// Returns a buffer to the clean pool after zeroing only the slots that may have been
    /// written: the active slots of `written_within` when the writers are known to touch only
    /// masked slots, otherwise the whole buffer.
    #[inline]
    fn give_clean_box(
        &mut self,
        mut buf: Box<ScoreBuffer>,
        written_within: Option<&SelectionMask>,
    ) {
        match written_within {
            Some(mask) => mask.for_each_active(|rel| buf.0[rel as usize] = 0.0),
            None => buf.clear(),
        }
        self.clean_boxes.push(buf);
    }

    #[inline]
    fn take_score_buf(&mut self) -> ScoreBuffer {
        self.score_pool.pop().unwrap_or_default()
    }

    #[inline]
    fn return_score_buf(&mut self, buf: ScoreBuffer) {
        self.score_pool.push(buf);
    }

    #[inline]
    fn take_dummy_buf(&mut self) -> ScoreBuffer {
        self.dummy_pool.pop().unwrap_or_default()
    }

    #[inline]
    fn return_dummy_buf(&mut self, buf: ScoreBuffer) {
        self.dummy_pool.push(buf);
    }
}

#[inline]
fn query_only_writes_masked_scores(q: &Query) -> bool {
    match q {
        Query::MatchAll(_) | Query::MatchNone(_) | Query::Term(_) | Query::Match(_) => true,
        Query::DisMax(d) => d.queries.iter().all(query_only_writes_masked_scores),
        Query::Bool(b) => {
            b.must.iter().all(query_only_writes_masked_scores)
                && b.should.iter().all(query_only_writes_masked_scores)
        }
        _ => false,
    }
}

/// One analyzed query term: `mult` counts how often the term occurs in the query text (`1` for
/// the members of a synonym group, which are never merged).
#[derive(Debug, Clone, PartialEq, Eq)]
struct AnalyzedTerm {
    text: String,
    pos_inc: u32,
    mult: u32,
}

/// `boost * mult` for a term that occurs `mult` times in a `match` query. A repeated `SHOULD` /
/// `MUST` clause is merged by Lucene's `BooleanQuery` rewrite into one clause with the summed
/// boost, which is also the score of `mult` separate identical clauses.
#[inline]
fn weighted_boost(boost: f32, mult: u32) -> f32 {
    if mult <= 1 {
        boost
    } else {
        boost * mult as f32
    }
}

/// Query tokens of a `match` query after duplicate handling.
struct PlannedMatchTokens {
    tokens: Vec<String>,
    /// Weight of every token: the number of query-text occurrences merged into it.
    mults: Vec<u32>,
    /// Position-grouped indices into `tokens` when the analyzer emits synonyms.
    synonym_groups: Vec<Vec<usize>>,
    /// Number of Lucene clauses the query text produces (duplicates included).
    clause_count: usize,
    /// Resolved `minimum_should_match` (`1` for `operator: and`, `usize::MAX` if unsatisfiable).
    required: usize,
}

/// Applies Lucene's `BooleanQuery` duplicate-clause semantics to the analyzed tokens of `q`:
/// repeated terms keep counting (`clause_count` includes them), and
/// * `operator: and`, or `or` with `required <= 1`: duplicates merge into one clause whose boost is
///   multiplied by the number of occurrences (`mults`),
/// * `or` with `required > 1`: duplicates stay separate clauses so each one counts towards
///   `minimum_should_match` and adds its own score.
fn plan_match_tokens(analyzed: Vec<AnalyzedTerm>, q: &MatchQuery) -> PlannedMatchTokens {
    let has_synonym_groups = analyzed.iter().skip(1).any(|t| t.pos_inc == 0);
    let mut tokens: Vec<String> = Vec::with_capacity(analyzed.len());
    let mut mults: Vec<u32> = Vec::with_capacity(analyzed.len());
    let mut synonym_groups: Vec<Vec<usize>> = Vec::new();
    if has_synonym_groups {
        for t in analyzed {
            let idx = tokens.len();
            tokens.push(t.text);
            mults.push(1);
            if t.pos_inc == 0 && !synonym_groups.is_empty() {
                synonym_groups.last_mut().unwrap().push(idx);
            } else {
                synonym_groups.push(vec![idx]);
            }
        }
        let clause_count = synonym_groups.len();
        let required = if q.operator == MatchOperator::And {
            clause_count
        } else {
            resolve_match_required(q, clause_count)
        };
        return PlannedMatchTokens {
            tokens,
            mults,
            synonym_groups,
            clause_count,
            required,
        };
    }
    let clause_count: usize = analyzed.iter().map(|t| t.mult as usize).sum();
    let required = resolve_match_required(q, clause_count);
    let separate = q.operator == MatchOperator::Or && required > 1;
    for t in analyzed {
        if separate {
            for _ in 1..t.mult {
                tokens.push(t.text.clone());
                mults.push(1);
            }
            tokens.push(t.text);
            mults.push(1);
        } else {
            tokens.push(t.text);
            mults.push(t.mult);
        }
    }
    PlannedMatchTokens {
        tokens,
        mults,
        synonym_groups,
        clause_count,
        required,
    }
}

/// Required clause count of `q` (`1` for `operator: and`); `usize::MAX` when nothing can match.
fn resolve_match_required(q: &MatchQuery, clause_count: usize) -> usize {
    match required_text_clauses(q.minimum_should_match.as_ref(), q.operator, clause_count) {
        None => usize::MAX,
        Some(required) if q.operator == MatchOperator::Or => required,
        Some(_) => 1,
    }
}

/// Analyzes `query_text`. Without synonyms the tokens are merged per distinct text in first-seen
/// order and carry their occurrence count in `mult`; synonym groups keep their structure.
fn analyze_and_dedup_cached(
    analyzers: &AnalyzerRegistry,
    analyzer_name: &str,
    query_text: &str,
    analyzed_cache: &mut FastHashMap<(String, String), Vec<AnalyzedTerm>>,
) -> QuorixResult<Vec<AnalyzedTerm>> {
    if let Some(cached) = analyzed_cache.get(&(analyzer_name.to_owned(), query_text.to_owned())) {
        return Ok(cached.clone());
    }
    let tokens = analyze_query_tokens_with_pos(analyzers, analyzer_name, query_text)?;
    let has_synonyms = tokens.iter().skip(1).any(|(_, pos_inc)| *pos_inc == 0);
    let analyzed: Vec<AnalyzedTerm> = if has_synonyms {
        let mut out: Vec<AnalyzedTerm> = Vec::with_capacity(tokens.len());
        let mut group_seen: FastHashSet<String> = FastHashSet::new();
        for (tok, pos_inc) in tokens {
            if pos_inc != 0 || out.is_empty() {
                group_seen.clear();
                group_seen.insert(tok.clone());
                out.push(AnalyzedTerm {
                    text: tok,
                    pos_inc: 1,
                    mult: 1,
                });
            } else if group_seen.insert(tok.clone()) {
                out.push(AnalyzedTerm {
                    text: tok,
                    pos_inc: 0,
                    mult: 1,
                });
            }
        }
        out
    } else {
        let mut out: Vec<AnalyzedTerm> = Vec::with_capacity(tokens.len());
        let mut seen: FastHashMap<String, usize> = FastHashMap::default();
        for (tok, _) in tokens {
            if let Some(&idx) = seen.get(&tok) {
                out[idx].mult = out[idx].mult.saturating_add(1);
            } else {
                seen.insert(tok.clone(), out.len());
                out.push(AnalyzedTerm {
                    text: tok,
                    pos_inc: 1,
                    mult: 1,
                });
            }
        }
        out
    };
    analyzed_cache.insert(
        (analyzer_name.to_owned(), query_text.to_owned()),
        analyzed.clone(),
    );
    Ok(analyzed)
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TermFilterCacheKey {
    field: String,
    term: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum FilterCacheKey {
    Range(RangeCacheKey),
    Term(TermFilterCacheKey),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SegmentFilterCacheKey {
    cache_id: u64,
    segment_ulid: SegmentUlid,
    filter_key: FilterCacheKey,
}

const SEGMENT_FILTER_CACHE_MAX_ENTRIES: usize = 512;

/// Upper bound for the process-wide segment filter cache (`32 MiB`).
const SEGMENT_FILTER_CACHE_MAX_BYTES: usize = 32 * 1024 * 1024;
/// Lower bound for the process-wide segment filter cache (`4 MiB`).
const SEGMENT_FILTER_CACHE_MIN_BYTES: usize = 4 * 1024 * 1024;

/// A single bitset larger than `1/8` of the byte budget is never cached, so one huge segment
/// cannot evict the whole cache.
#[cfg(test)]
const SEGMENT_FILTER_CACHE_MAX_ENTRY_BYTES: usize = SEGMENT_FILTER_CACHE_MAX_BYTES / 8;

#[inline]
fn bitset_payload_bytes(bitset: &FixedBitset) -> usize {
    std::mem::size_of_val(bitset.as_words())
}

/// Bounded Lucene-style segment filter bitset cache keyed by `(SegmentUlid, FilterCacheKey)`.
///
/// Bounded both by entry count and by total bitset bytes (FIFO eviction), and it refuses
/// bitsets above a per-entry byte limit.
///
/// Immutable `.qseg` postings, BKD trees, and DocValues do not bake deletions in (tombstones are
/// masked via `effective_live_docs` prior to query evaluation). Read/write access is strictly
/// gated by `!sec.has_dls()` so DLS-scoped requests fail closed without touching shared state.
/// Snapshot of filter-cache counters formatted matching OpenSearch's `query_cache` stats section.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QueryCacheStatsSnapshot {
    /// Current heap bytes retained by cached filter bitsets.
    pub memory_size_in_bytes: u64,
    /// Number of cache lookups that returned a cached entry.
    pub hit_count: u64,
    /// Number of cache lookups that missed.
    pub miss_count: u64,
    /// Current number of cached entries.
    pub cache_size: u64,
    /// Cumulative number of entries inserted into the cache.
    pub cache_count: u64,
    /// Cumulative number of entries evicted from the cache.
    pub evictions: u64,
}

impl QueryCacheStatsSnapshot {
    /// Total lookups (`hit_count + miss_count`), matching OpenSearch `total_count`.
    #[must_use]
    pub const fn total_count(&self) -> u64 {
        self.hit_count.saturating_add(self.miss_count)
    }

    /// Adds another cache snapshot's counters into `self`.
    pub fn add(&mut self, other: &Self) {
        self.memory_size_in_bytes = self
            .memory_size_in_bytes
            .saturating_add(other.memory_size_in_bytes);
        self.hit_count = self.hit_count.saturating_add(other.hit_count);
        self.miss_count = self.miss_count.saturating_add(other.miss_count);
        self.cache_size = self.cache_size.saturating_add(other.cache_size);
        self.cache_count = self.cache_count.saturating_add(other.cache_count);
        self.evictions = self.evictions.saturating_add(other.evictions);
    }
}

struct SegmentFilterBitsetCache {
    order: VecDeque<SegmentFilterCacheKey>,
    entries: FastHashMap<
        SegmentFilterCacheKey,
        (Arc<FixedBitset>, Option<quorix_common::MemoryReservation>),
    >,
    by_segment: FastHashMap<u64, Vec<SegmentFilterCacheKey>>,
    bytes: usize,
    max_entries: usize,
    max_bytes: usize,
    max_entry_bytes: usize,
    breakers: Option<quorix_common::CircuitBreakerRegistry>,
    hits: AtomicU64,
    misses: AtomicU64,
    cache_count: u64,
    evictions: u64,
}

impl SegmentFilterBitsetCache {
    #[cfg(test)]
    fn new() -> Self {
        Self::with_limits(
            SEGMENT_FILTER_CACHE_MAX_ENTRIES,
            SEGMENT_FILTER_CACHE_MAX_BYTES,
            SEGMENT_FILTER_CACHE_MAX_ENTRY_BYTES,
        )
    }

    fn for_memory_limit(memory_limit_bytes: u64) -> Self {
        let max_bytes = (memory_limit_bytes / 64).clamp(
            SEGMENT_FILTER_CACHE_MIN_BYTES as u64,
            SEGMENT_FILTER_CACHE_MAX_BYTES as u64,
        ) as usize;
        Self::with_limits(SEGMENT_FILTER_CACHE_MAX_ENTRIES, max_bytes, max_bytes / 8)
    }

    fn with_limits(max_entries: usize, max_bytes: usize, max_entry_bytes: usize) -> Self {
        Self {
            order: VecDeque::new(),
            entries: FastHashMap::new(),
            by_segment: FastHashMap::new(),
            bytes: 0,
            max_entries,
            max_bytes,
            max_entry_bytes: max_entry_bytes.min(max_bytes),
            breakers: None,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            cache_count: 0,
            evictions: 0,
        }
    }

    fn bind_breakers(&mut self, breakers: quorix_common::CircuitBreakerRegistry) -> bool {
        if self.breakers.is_some() {
            return false;
        }
        self.breakers = Some(breakers);
        true
    }

    fn evict_one_fifo(&mut self) -> usize {
        while let Some(evicted) = self.order.pop_front() {
            if let Some((old, _res)) = self.entries.remove(&evicted) {
                let sz = bitset_payload_bytes(&old);
                self.bytes = self.bytes.saturating_sub(sz);
                self.evictions = self.evictions.saturating_add(1);
                if evicted.cache_id != 0
                    && let Some(keys) = self.by_segment.get_mut(&evicted.cache_id)
                {
                    keys.retain(|k| k != &evicted);
                    if keys.is_empty() {
                        self.by_segment.remove(&evicted.cache_id);
                    }
                }
                return sz;
            }
        }
        0
    }

    fn evict_segment(&mut self, cache_id: u64) {
        if cache_id == 0 {
            return;
        }
        let Some(keys) = self.by_segment.remove(&cache_id) else {
            return;
        };
        for key in keys {
            if let Some((old, _res)) = self.entries.remove(&key) {
                self.bytes = self.bytes.saturating_sub(bitset_payload_bytes(&old));
            }
        }
        self.order.retain(|k| k.cache_id != cache_id);
    }

    fn clear(&mut self) {
        self.order.clear();
        self.entries.clear();
        self.by_segment.clear();
        self.bytes = 0;
    }

    fn evict_bytes(&mut self, target: u64) -> u64 {
        let mut freed = 0u64;
        while freed < target && !self.order.is_empty() {
            let sz = self.evict_one_fifo();
            if sz == 0 {
                break;
            }
            freed = freed.saturating_add(sz as u64);
        }
        freed
    }

    fn stats(&self) -> QueryCacheStatsSnapshot {
        QueryCacheStatsSnapshot {
            memory_size_in_bytes: self.bytes as u64,
            hit_count: self.hits.load(Ordering::Relaxed),
            miss_count: self.misses.load(Ordering::Relaxed),
            cache_size: self.entries.len() as u64,
            cache_count: self.cache_count,
            evictions: self.evictions,
        }
    }

    fn get(&self, key: &SegmentFilterCacheKey) -> Option<Arc<FixedBitset>> {
        let hit = self.entries.get(key).map(|(b, _)| Arc::clone(b));
        if hit.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    fn insert(&mut self, key: SegmentFilterCacheKey, bitset: Arc<FixedBitset>) {
        let size = bitset_payload_bytes(&bitset);
        if size > self.max_entry_bytes || self.entries.contains_key(&key) {
            return;
        }
        while !self.order.is_empty()
            && (self.entries.len() >= self.max_entries || self.bytes + size > self.max_bytes)
        {
            if self.evict_one_fifo() == 0 {
                break;
            }
        }
        let reservation = match self.breakers.clone() {
            Some(reg) => {
                let mut res = None;
                let max_evictions = self.entries.len() + 1;
                for _ in 0..max_evictions {
                    match reg
                        .try_reserve_no_reclaim(quorix_common::BreakerKind::Fielddata, size as u64)
                    {
                        Ok(r) => {
                            res = Some(r);
                            break;
                        }
                        Err(_) if !self.order.is_empty() => {
                            if self.evict_one_fifo() == 0 {
                                return;
                            }
                        }
                        Err(_) => return,
                    }
                }
                match res {
                    Some(r) => Some(r),
                    None => return,
                }
            }
            None => None,
        };
        self.bytes += size;
        self.cache_count = self.cache_count.saturating_add(1);
        if key.cache_id != 0 {
            self.by_segment
                .entry(key.cache_id)
                .or_default()
                .push(key.clone());
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, (bitset, reservation));
    }
}

/// Per-engine handle to a bounded segment filter bitset cache.
#[derive(Clone)]
pub struct SegmentFilterCache(Arc<RwLock<SegmentFilterBitsetCache>>);

impl std::fmt::Debug for SegmentFilterCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SegmentFilterCache").finish()
    }
}

impl SegmentFilterCache {
    /// Creates a cache sized for `memory_limit_bytes`.
    #[must_use]
    pub fn for_memory_limit(memory_limit_bytes: u64) -> Self {
        Self(Arc::new(RwLock::new(
            SegmentFilterBitsetCache::for_memory_limit(memory_limit_bytes),
        )))
    }

    /// Accounts retained bitsets against `breakers` (`fielddata`) and registers an eviction
    /// callback using a weak handle so dropping the engine frees the cache.
    pub fn bind_breakers(&self, breakers: &quorix_common::CircuitBreakerRegistry) {
        let bound = self
            .0
            .write()
            .map(|mut c| c.bind_breakers(breakers.clone()))
            .unwrap_or(false);
        if bound {
            let weak = Arc::downgrade(&self.0);
            breakers.register_reclaimer(
                quorix_common::BreakerKind::Fielddata,
                Arc::new(move |needed| {
                    weak.upgrade()
                        .and_then(|c| c.write().ok().map(|mut g| g.evict_bytes(needed)))
                        .unwrap_or(0)
                }),
            );
        }
    }

    /// Returns current cache counters.
    #[must_use]
    pub fn stats(&self) -> QueryCacheStatsSnapshot {
        self.0
            .read()
            .map_or_else(|_| QueryCacheStatsSnapshot::default(), |c| c.stats())
    }

    /// Removes every entry owned by `cache_id`, releasing memory and breaker reservations.
    pub fn evict_segment(&self, cache_id: u64) {
        if cache_id == 0 {
            return;
        }
        if let Ok(mut guard) = self.0.write() {
            guard.evict_segment(cache_id);
        }
    }

    /// Clears all entries and releases memory and breaker reservations.
    pub fn clear(&self) {
        if let Ok(mut guard) = self.0.write() {
            guard.clear();
        }
    }
}

/// Returns current counters of the process-wide segment filter bitset cache.
#[must_use]
pub fn segment_filter_cache_stats() -> QueryCacheStatsSnapshot {
    segment_filter_cache()
        .read()
        .map_or_else(|_| QueryCacheStatsSnapshot::default(), |c| c.stats())
}

fn segment_filter_cache() -> &'static RwLock<SegmentFilterBitsetCache> {
    static CACHE: OnceLock<RwLock<SegmentFilterBitsetCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        RwLock::new(SegmentFilterBitsetCache::for_memory_limit(
            quorix_common::detect_memory_limit_bytes(),
        ))
    })
}

/// Accounts the process-wide segment filter bitset cache in `breakers` (`fielddata`) and
/// registers an eviction callback so pressure reclaims cached bitsets before refusing a request.
pub fn bind_segment_filter_cache_breakers(breakers: &quorix_common::CircuitBreakerRegistry) {
    let bound = segment_filter_cache()
        .write()
        .map(|mut c| c.bind_breakers(breakers.clone()))
        .unwrap_or(false);
    if bound {
        breakers.register_reclaimer(
            quorix_common::BreakerKind::Fielddata,
            Arc::new(|needed| {
                segment_filter_cache()
                    .write()
                    .map_or(0, |mut c| c.evict_bytes(needed))
            }),
        );
    }
}

#[inline]
fn segment_cache_key(
    segment: &dyn SegmentReader,
    filter_key: FilterCacheKey,
) -> SegmentFilterCacheKey {
    let cache_id = segment.cache_id();
    SegmentFilterCacheKey {
        cache_id,
        segment_ulid: if cache_id != 0 {
            SegmentUlid::from_bytes([0; 16])
        } else {
            segment.segment_ulid()
        },
        filter_key,
    }
}

#[inline]
fn segment_filter_cache_get(
    segment: &dyn SegmentReader,
    filter_key: FilterCacheKey,
    sec: &SecurityContext,
) -> Option<Arc<FixedBitset>> {
    if !segment.allows_shared_caches() || sec.has_dls() {
        return None;
    }
    let key = segment_cache_key(segment, filter_key);
    if let Some(cache) = segment
        .filter_cache_slot()
        .and_then(|s| s.downcast_ref::<SegmentFilterCache>())
    {
        return cache.0.read().ok()?.get(&key);
    }
    let guard = segment_filter_cache().read().ok()?;
    guard.get(&key)
}

#[inline]
fn segment_filter_cache_insert(
    segment: &dyn SegmentReader,
    filter_key: FilterCacheKey,
    bitset: Arc<FixedBitset>,
    sec: &SecurityContext,
) {
    if !segment.allows_shared_caches() || sec.has_dls() {
        return;
    }
    let key = segment_cache_key(segment, filter_key);
    let cache_id = key.cache_id;
    if let Some(cache) = segment
        .filter_cache_slot()
        .and_then(|s| s.downcast_ref::<SegmentFilterCache>())
    {
        if let Ok(mut guard) = cache.0.write() {
            guard.insert(key, bitset);
        }
        if cache_id != 0 {
            let weak = Arc::downgrade(&cache.0);
            let token = Arc::as_ptr(&cache.0) as usize;
            segment.register_drop_hook(
                token,
                Box::new(move || {
                    if let Some(c) = weak.upgrade()
                        && let Ok(mut g) = c.write()
                    {
                        g.evict_segment(cache_id);
                    }
                }),
            );
        }
        return;
    }
    if let Ok(mut guard) = segment_filter_cache().write() {
        guard.insert(key, bitset);
    }
    if cache_id != 0 {
        let token = segment_filter_cache() as *const RwLock<SegmentFilterBitsetCache> as usize;
        segment.register_drop_hook(
            token,
            Box::new(move || {
                if let Ok(mut g) = segment_filter_cache().write() {
                    g.evict_segment(cache_id);
                }
            }),
        );
    }
}

/// Atomics and key space shared by every [`CompetitivePruningState`] view of one query.
struct PruningShared {
    packed_threshold: AtomicU64,
    global_hits: AtomicU64,
    total_hits_cap: u64,
    /// Set when the caller proved that more than `total_hits_cap` documents match, so the
    /// published threshold is usable before `global_hits` exceeds the cap.
    total_proven: std::sync::atomic::AtomicBool,
    /// Per-segment first global doc key (sum of the `max_doc` of all earlier segments), or `None`
    /// when that sum does not fit in `u32` and ties must not prune (strict score comparison).
    doc_bases: Option<Box<[u32]>>,
}

/// Competitive-score state shared across all workers and segments of one query when
/// `TrackTotalHits::Count(cap)` is active and `k > 0`.
///
/// Packs `(score_bits: u32, u32::MAX - bottom_key: u32)` into an `AtomicU64` updated with
/// `fetch_max`. For finite non-negative `f32` scores, larger packed values strictly represent
/// tighter bounds: higher score, or equal score with a lower key.
///
/// The key of a hit is `doc_base(segment) + doc_id`, where `doc_base` is the sum of the `max_doc`
/// of all earlier segments, so key order equals the final collector tie order
/// `(segment_index ASC, doc_id ASC)`. A full local heap of `k` entries proves that a candidate
/// `(s, key)` with `s < bottom_s`, or `s == bottom_s && key > bottom_key`, cannot be in the global
/// top-k, independent of processing order. When the key space would overflow `u32` the published
/// key is `u32::MAX`, so only strictly lower scores are ever skipped.
///
/// A value is a cheap per-segment view (`Arc` clone plus the segment's key base); all views of a
/// query share the same threshold and hit counter.
#[derive(Clone)]
pub(crate) struct CompetitivePruningState {
    shared: Arc<PruningShared>,
    doc_base: u32,
}

/// Snapshot of the shared threshold translated to one segment's doc id space.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PruneBound {
    score: f32,
    key: u32,
    doc_base: u32,
}

impl PruneBound {
    /// Minimum score a window whose first candidate has segment-local doc id `first_doc` must
    /// exceed to matter (`ub <= result` proves the window cannot enter the global top-k).
    ///
    /// Candidates tying the bound lose only when their key sorts after the bound's key, which
    /// holds for every candidate of the window when `first_doc` does; otherwise the largest
    /// score below the bound is returned.
    #[inline]
    pub(crate) fn min_score_for(self, first_doc: u32) -> f32 {
        if first_doc.saturating_add(self.doc_base) > self.key {
            self.score
        } else {
            crate::top_k::prev_score(self.score)
        }
    }

    /// Returns `true` when a candidate with score at most `upper_bound` and first segment-local
    /// doc id `first_doc` cannot enter the global top-k.
    #[inline]
    pub(crate) fn can_skip(self, upper_bound: f32, first_doc: u32) -> bool {
        upper_bound < self.score
            || (upper_bound == self.score && first_doc.saturating_add(self.doc_base) > self.key)
    }
}

impl CompetitivePruningState {
    /// State for a single segment (key base `0`).
    #[cfg(test)]
    pub(crate) fn new(total_hits_cap: u64) -> Self {
        Self::for_segments(total_hits_cap, &[0])
    }

    /// State for a query over segments with the given `max_doc` values, in collector order.
    pub(crate) fn for_segments(total_hits_cap: u64, max_docs: &[u32]) -> Self {
        let mut acc = 0_u32;
        let mut bases = Vec::with_capacity(max_docs.len());
        let mut fits = true;
        for &m in max_docs {
            bases.push(acc);
            match acc.checked_add(m) {
                Some(next) => acc = next,
                None => {
                    fits = false;
                    break;
                }
            }
        }
        Self {
            shared: Arc::new(PruningShared {
                packed_threshold: AtomicU64::new(0),
                global_hits: AtomicU64::new(0),
                total_hits_cap,
                total_proven: std::sync::atomic::AtomicBool::new(false),
                doc_bases: fits.then(|| bases.into_boxed_slice()),
            }),
            doc_base: 0,
        }
    }

    /// View of the same shared state for segment `seg_idx`.
    pub(crate) fn segment_view(&self, seg_idx: usize) -> Self {
        let doc_base = self
            .shared
            .doc_bases
            .as_deref()
            .and_then(|b| b.get(seg_idx).copied())
            .unwrap_or(0);
        Self {
            shared: Arc::clone(&self.shared),
            doc_base,
        }
    }

    #[inline]
    fn pack(score: f32, bottom_key: u32) -> u64 {
        (u64::from(score.to_bits()) << 32) | u64::from(u32::MAX - bottom_key)
    }

    #[inline]
    fn unpack(packed: u64) -> (f32, u32) {
        let score = f32::from_bits((packed >> 32) as u32);
        let bottom_key = u32::MAX - (packed as u32);
        (score, bottom_key)
    }

    /// Declares that more than the hit cap of documents match, enabling the shared threshold
    /// from the first published bottom.
    pub(crate) fn mark_total_proven(&self) {
        self.shared.total_proven.store(true, Ordering::Relaxed);
    }

    /// Whether the hit cap is known to be exceeded, by proof or by the recorded hit count.
    #[inline]
    pub(crate) fn total_exceeds_cap(&self) -> bool {
        self.shared.total_proven.load(Ordering::Relaxed)
            || self.shared.global_hits.load(Ordering::Relaxed) > self.shared.total_hits_cap
    }

    #[inline]
    pub(crate) fn record_hits(&self, count: u64) {
        if count > 0 {
            self.shared.global_hits.fetch_add(count, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn global_hits(&self) -> u64 {
        self.shared.global_hits.load(Ordering::Relaxed)
    }

    /// Publishes the worst entry `(score, seg_idx, doc_id)` of a full local top-k heap.
    #[inline]
    pub(crate) fn publish_bottom(&self, score: f32, seg_idx: usize, doc_id: u32) {
        let key = match self.shared.doc_bases.as_deref() {
            Some(bases) => bases
                .get(seg_idx)
                .and_then(|b| b.checked_add(doc_id))
                .unwrap_or(u32::MAX),
            None => u32::MAX,
        };
        self.publish_min_competitive_score(score, key);
    }

    #[inline]
    pub(crate) fn publish_min_competitive_score(&self, score: f32, bottom_key: u32) {
        if !score.is_finite() || score <= 0.0 {
            return;
        }
        let packed = Self::pack(score, bottom_key);
        self.shared
            .packed_threshold
            .fetch_max(packed, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn min_competitive_bound(&self) -> Option<PruneBound> {
        if self.shared.global_hits.load(Ordering::Relaxed) <= self.shared.total_hits_cap
            && !self.shared.total_proven.load(Ordering::Relaxed)
        {
            return None;
        }
        let packed = self.shared.packed_threshold.load(Ordering::Relaxed);
        if packed == 0 {
            return None;
        }
        let (score, key) = Self::unpack(packed);
        (score > 0.0).then_some(PruneBound {
            score,
            key,
            doc_base: self.doc_base,
        })
    }

    #[cfg(test)]
    pub(crate) fn min_competitive_score(&self) -> Option<f32> {
        self.min_competitive_bound().map(|b| b.score)
    }

    #[cfg(test)]
    pub(crate) fn bound_tuple(&self) -> Option<(f32, u32)> {
        self.min_competitive_bound().map(|b| (b.score, b.key))
    }

    #[inline]
    pub(crate) fn bound_can_skip(bound: PruneBound, upper_bound: f32, first_doc: u32) -> bool {
        bound.can_skip(upper_bound, first_doc)
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn can_skip(&self, upper_bound: f32, first_doc: u32) -> bool {
        self.min_competitive_bound()
            .is_some_and(|bound| bound.can_skip(upper_bound, first_doc))
    }
}

/// Key for per-segment cached shape query bitsets (`field`, `relation`, `ShapeSpec::cache_id`).
type ShapeCacheKey = (String, u8, u64);

#[derive(Default)]
pub(crate) struct SharedFilterCaches {
    range_bitsets: FastHashMap<RangeCacheKey, Arc<FixedBitset>>,
    term_bitsets: FastHashMap<TermFilterCacheKey, Arc<FixedBitset>>,
    bkd_cells_visited: u64,
    /// Addresses of `range` nodes that are verified against doc values and need no bitset.
    skip_ranges: FastHashSet<usize>,
}

impl SharedFilterCaches {
    #[inline]
    fn is_empty(&self) -> bool {
        self.range_bitsets.is_empty() && self.term_bitsets.is_empty()
    }
}

/// Statistics of the whole shard, handed to the query that a joining query runs on one segment so
/// it scores with the shard's term and field counts, not those of the segment.
struct ShardStats {
    fields: HashMap<String, ShardFieldStats>,
    terms: HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
}

thread_local! {
    static SHARD_STATS: std::cell::RefCell<Option<std::rc::Rc<ShardStats>>> =
        const { std::cell::RefCell::new(None) };
}

thread_local! {
    static REWRITE_RESOURCES: RefCell<(Option<CancellationToken>, Option<CircuitBreakerRegistry>)> =
        const { RefCell::new((None, None)) };
    static BOOL_MAX_CLAUSE_COUNT: std::cell::Cell<usize> =
        const { std::cell::Cell::new(DEFAULT_MAX_CLAUSES) };
}

struct BoolMaxClauseGuard(usize);
impl BoolMaxClauseGuard {
    fn push(limit: usize) -> Self {
        let effective = limit.max(1);
        Self(BOOL_MAX_CLAUSE_COUNT.with(|slot| slot.replace(effective)))
    }
}
impl Drop for BoolMaxClauseGuard {
    fn drop(&mut self) {
        BOOL_MAX_CLAUSE_COUNT.with(|slot| slot.set(self.0));
    }
}

/// Runs `run` with the effective `indices.query.bool.max_clause_count` limit active on this
/// thread so multi-term rewrites enforce the configured cluster setting.
pub fn with_bool_max_clause_count<T>(limit: usize, run: impl FnOnce() -> T) -> T {
    let _restore = BoolMaxClauseGuard::push(limit);
    run()
}

pub(crate) fn current_bool_max_clause_count() -> usize {
    BOOL_MAX_CLAUSE_COUNT.with(std::cell::Cell::get)
}

/// Runs `run` with the given shard cancellation token and breaker registry available to
/// multi-term rewrites executed on this thread.
fn with_rewrite_resources<T>(
    cancel: Option<&CancellationToken>,
    breakers: Option<&CircuitBreakerRegistry>,
    run: impl FnOnce() -> T,
) -> T {
    type Resources = (Option<CancellationToken>, Option<CircuitBreakerRegistry>);
    struct Restore(Resources);
    impl Drop for Restore {
        fn drop(&mut self) {
            let prev = std::mem::take(&mut self.0);
            REWRITE_RESOURCES.with(|slot| *slot.borrow_mut() = prev);
        }
    }
    let next: Resources = (cancel.cloned(), breakers.cloned());
    let _restore =
        Restore(REWRITE_RESOURCES.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), next)));
    run()
}

fn current_rewrite_resources() -> (Option<CancellationToken>, Option<CircuitBreakerRegistry>) {
    REWRITE_RESOURCES.with(|slot| slot.borrow().clone())
}

/// Rewrites scoring multi-term leaves (`prefix`, `wildcard`, `regexp`, `fuzzy`) inside `query`
/// once over `segments` using bounded k-way dictionary merging, breaker accounting, and cancel.
pub fn rewrite_multi_terms_on_shard(
    query: &Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    cancel: Option<&CancellationToken>,
    breakers: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<Query> {
    fn walk(
        q: &Query,
        segments: &[&dyn SegmentReader],
        shard_stats: &mut ShardStatsView<'_>,
        sec: &SecurityContext,
        cancel: Option<&CancellationToken>,
        breakers: Option<&CircuitBreakerRegistry>,
    ) -> QuorixResult<Query> {
        if let Some(tok) = cancel {
            tok.check()?;
        }
        match q {
            Query::Prefix(_) | Query::Wildcard(_) | Query::Regexp(_) | Query::Fuzzy(_) => {
                // Run the exact same typed lowering path as the main query so normalizers,
                // field aliases, `constant_keyword`, and FLS-masked fields behave identically.
                let lowered = crate::typed_lower::lower_typed_leaf(q.clone(), segments, sec)?;
                crate::multi_term::rewrite_to_terms(
                    lowered,
                    segments,
                    shard_stats,
                    sec,
                    cancel,
                    breakers,
                )
            }
            Query::Bool(b) => {
                let mut b = b.clone();
                b.must = b
                    .must
                    .iter()
                    .map(|c| walk(c, segments, shard_stats, sec, cancel, breakers))
                    .collect::<QuorixResult<_>>()?;
                b.filter = b
                    .filter
                    .iter()
                    .map(|c| walk(c, segments, shard_stats, sec, cancel, breakers))
                    .collect::<QuorixResult<_>>()?;
                b.should = b
                    .should
                    .iter()
                    .map(|c| walk(c, segments, shard_stats, sec, cancel, breakers))
                    .collect::<QuorixResult<_>>()?;
                b.must_not = b
                    .must_not
                    .iter()
                    .map(|c| walk(c, segments, shard_stats, sec, cancel, breakers))
                    .collect::<QuorixResult<_>>()?;
                Ok(Query::Bool(b))
            }
            Query::ConstantScore(c) => {
                let mut c = c.clone();
                *c.filter = walk(&c.filter, segments, shard_stats, sec, cancel, breakers)?;
                Ok(Query::ConstantScore(c))
            }
            Query::Boosting(b) => {
                let mut b = b.clone();
                *b.positive = walk(&b.positive, segments, shard_stats, sec, cancel, breakers)?;
                *b.negative = walk(&b.negative, segments, shard_stats, sec, cancel, breakers)?;
                Ok(Query::Boosting(b))
            }
            Query::DisMax(d) => {
                let mut d = d.clone();
                d.queries = d
                    .queries
                    .iter()
                    .map(|c| walk(c, segments, shard_stats, sec, cancel, breakers))
                    .collect::<QuorixResult<_>>()?;
                Ok(Query::DisMax(d))
            }
            Query::FunctionScore(f) => {
                let mut f = f.clone();
                *f.query = walk(&f.query, segments, shard_stats, sec, cancel, breakers)?;
                for func in &mut f.functions {
                    if let Some(filter) = func.filter.as_ref() {
                        func.filter =
                            Some(walk(filter, segments, shard_stats, sec, cancel, breakers)?);
                    }
                }
                Ok(Query::FunctionScore(f))
            }
            Query::ScriptScore(s) => {
                let mut s = s.clone();
                *s.query = walk(&s.query, segments, shard_stats, sec, cancel, breakers)?;
                Ok(Query::ScriptScore(s))
            }
            Query::Nested(n) => {
                let mut n = n.clone();
                *n.query = walk(&n.query, segments, shard_stats, sec, cancel, breakers)?;
                Ok(Query::Nested(n))
            }
            Query::HasChild(h) => {
                let mut h = h.clone();
                *h.query = walk(&h.query, segments, shard_stats, sec, cancel, breakers)?;
                Ok(Query::HasChild(h))
            }
            Query::HasParent(h) => {
                let mut h = h.clone();
                *h.query = walk(&h.query, segments, shard_stats, sec, cancel, breakers)?;
                Ok(Query::HasParent(h))
            }
            Query::Pinned(p) => {
                let mut p = p.clone();
                *p.organic = walk(&p.organic, segments, shard_stats, sec, cancel, breakers)?;
                Ok(Query::Pinned(p))
            }
            Query::Hybrid(h) => {
                let mut h = h.clone();
                h.queries = h
                    .queries
                    .iter()
                    .map(|c| walk(c, segments, shard_stats, sec, cancel, breakers))
                    .collect::<QuorixResult<_>>()?;
                if let Some(filter) = h.filter.as_deref() {
                    h.filter = Some(Box::new(walk(
                        filter,
                        segments,
                        shard_stats,
                        sec,
                        cancel,
                        breakers,
                    )?));
                }
                Ok(Query::Hybrid(h))
            }
            other => Ok(other.clone()),
        }
    }
    let mut shard_stats = ShardStatsView::from_segments(segments, sec);
    walk(query, segments, &mut shard_stats, sec, cancel, breakers)
}

/// Runs `run` with the given shard statistics available to queries it executes on this thread.
fn with_shard_stats<T>(
    fields: &HashMap<String, ShardFieldStats>,
    terms: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    run: impl FnOnce() -> T,
) -> T {
    struct Restore(Option<std::rc::Rc<ShardStats>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let previous = self.0.take();
            SHARD_STATS.with(|slot| *slot.borrow_mut() = previous);
        }
    }
    let seed = std::rc::Rc::new(ShardStats {
        fields: fields.clone(),
        terms: terms.clone(),
    });
    let _restore = Restore(SHARD_STATS.with(|slot| slot.borrow_mut().replace(seed)));
    run()
}

/// Replaces the statistics of a query by the shard statistics handed down, where it has any.
fn apply_shard_stats(
    fields: &mut HashMap<String, ShardFieldStats>,
    terms: &mut HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
) {
    SHARD_STATS.with(|slot| {
        if let Some(shard) = slot.borrow().as_ref() {
            for (key, stats) in &shard.fields {
                if let Some(own) = fields.get_mut(key) {
                    *own = *stats;
                }
            }
            for (key, stats) in &shard.terms {
                if let Some(own) = terms.get_mut(key) {
                    *own = *stats;
                }
            }
        }
    });
}

struct ExecCtx<'a, 'seg> {
    segment: &'seg dyn SegmentReader,
    sec: &'a SecurityContext,
    analyzers: &'a AnalyzerRegistry,
    bm25: Bm25Params,
    field_stat_cache: &'a HashMap<String, ShardFieldStats>,
    term_stat_cache: &'a HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    shared_range_bitsets: Option<&'a FastHashMap<RangeCacheKey, Arc<FixedBitset>>>,
    shared_term_bitsets: Option<&'a FastHashMap<TermFilterCacheKey, Arc<FixedBitset>>>,
    range_bitsets: &'a mut FastHashMap<RangeCacheKey, Arc<FixedBitset>>,
    term_bitsets: &'a mut FastHashMap<TermFilterCacheKey, Arc<FixedBitset>>,
    shape_bitsets: &'a mut FastHashMap<ShapeCacheKey, Arc<FixedBitset>>,
    phrase_cache: &'a mut PhraseCursorCache<'seg>,
    match_cache: &'a mut MatchCursorCache<'seg>,
    resolved_plan: Option<&'a ResolvedSegmentPlan<'seg>>,
    scratch: &'a mut WindowScratch,
    competitive_pruning: Option<&'a CompetitivePruningState>,
    cancel: Option<&'a CancellationToken>,
    max_doc: u32,
    stats: &'a mut QueryExecutionStats,
}

fn eval_query_window(
    query: &Query,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    out_mask.clear_all();
    if active_mask.is_empty() {
        return Ok(());
    }

    match query {
        Query::MatchAll(q) => {
            *out_mask = *active_mask;
            if needs_score && q.boost != 0.0 {
                out_scores.add_assign_const_masked(out_mask, q.boost);
            }
            Ok(())
        }
        Query::MatchNone(_) => Ok(()),
        Query::Term(q) => eval_term_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::Terms(q) => eval_terms_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::Slice(q) => crate::slice::eval_slice_window(
            q,
            base_doc,
            active_mask,
            out_mask,
            ctx.segment,
            ctx.sec,
        ),
        Query::Ids(q) => eval_ids_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::Exists(q) => eval_exists_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::Prefix(q) => eval_prefix_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::Range(q) => eval_range_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::Match(q) => eval_match_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::Bool(q) => eval_bool_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::ConstantScore(q) => eval_constant_score_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::Boosting(q) => eval_boosting_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::DisMax(q) => eval_dis_max_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::FunctionScore(q) => eval_function_score_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::Script(q) => eval_script_query_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::Sltr(q) => eval_sltr_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::ScriptScore(q) => eval_script_score_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::MatchPhrase(q) => {
            let trimmed = q.query.trim();
            if !trimmed.is_empty()
                && !trimmed.chars().any(char::is_whitespace)
                && let Some(fid) = ctx.segment.field_id_by_name(&q.field, ctx.sec)
                && let Some(fi) = ctx.segment.field_info(fid, ctx.sec)
                && is_numeric_field_type(&fi.field_type)
            {
                let term_q = TermQuery {
                    doc_freq: None,
                    field: q.field.clone(),
                    value: TermValue::String(trimmed.to_owned()),
                    boost: q.boost,
                };
                return eval_term_window(
                    &term_q,
                    base_doc,
                    active_mask,
                    needs_score,
                    out_mask,
                    out_scores,
                    ctx,
                );
            }
            let resolved = ctx.resolved_plan.and_then(|rp| {
                rp.phrase_slots
                    .get(&std::ptr::from_ref(q).addr())
                    .map(|&slot| (slot, &rp.phrases[slot]))
            });
            eval_match_phrase_window(
                q,
                ctx.segment,
                ctx.sec,
                ctx.analyzers,
                ctx.bm25,
                ctx.term_stat_cache,
                base_doc,
                active_mask,
                needs_score,
                ctx.competitive_pruning,
                resolved,
                out_mask,
                out_scores,
                ctx.phrase_cache,
                ctx.stats,
            )
        }
        Query::MatchPhrasePrefix(q) => {
            let resolved = ctx.resolved_plan.and_then(|rp| {
                rp.phrase_slots
                    .get(&std::ptr::from_ref(q).addr())
                    .map(|&slot| (slot, &rp.phrases[slot]))
            });
            eval_match_phrase_prefix_window(
                q,
                ctx.segment,
                ctx.sec,
                ctx.analyzers,
                ctx.bm25,
                ctx.term_stat_cache,
                base_doc,
                active_mask,
                needs_score,
                ctx.competitive_pruning,
                resolved,
                out_mask,
                out_scores,
                ctx.phrase_cache,
                ctx.stats,
            )
        }
        Query::Intervals(q) => {
            let preexpanded = if let Some(rp) = ctx.resolved_plan
                && let Some(cell) = rp.interval_terms.get(&std::ptr::from_ref(q).addr())
            {
                let (terms, _) = cell.get_or_try_init(|| {
                    crate::intervals::preexpand_interval_rules(
                        q,
                        ctx.segment,
                        ctx.sec,
                        ctx.analyzers,
                        ctx.cancel,
                        rp.breakers.as_ref(),
                    )
                })?;
                Some(terms)
            } else {
                None
            };
            crate::intervals::eval_intervals_window(
                q,
                ctx.segment,
                ctx.sec,
                ctx.analyzers,
                preexpanded,
                Some(&mut ctx.scratch.interval_scripts),
                ctx.cancel,
                base_doc,
                active_mask,
                needs_score,
                out_mask,
                out_scores,
                ctx.stats,
            )
        }
        Query::Span(q) => {
            let preexpanded = if let Some(rp) = ctx.resolved_plan
                && let Some(cell) = rp.span_multi_terms.get(&std::ptr::from_ref(q).addr())
            {
                let (terms, _) = cell.get_or_try_init(|| {
                    crate::span::preexpand_span_multi(
                        q,
                        ctx.segment,
                        ctx.sec,
                        ctx.cancel,
                        rp.breakers.as_ref(),
                    )
                })?;
                Some(terms)
            } else {
                None
            };
            crate::span::eval_span_window(
                q,
                ctx.segment,
                ctx.sec,
                ctx.analyzers,
                ctx.bm25,
                ctx.term_stat_cache,
                preexpanded,
                ctx.cancel,
                base_doc,
                active_mask,
                needs_score,
                out_mask,
                out_scores,
                ctx.stats,
            )
        }
        Query::GeoBoundingBox(q) => {
            crate::geo::eval_geo_bounding_box_window(ctx.segment, q, base_doc, ctx.sec, out_mask)?;
            out_mask.and_assign(active_mask);
            if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
                out_scores.add_assign_const_masked(out_mask, q.boost);
            }
            Ok(())
        }
        Query::GeoDistance(q) => {
            crate::geo::eval_geo_distance_window(ctx.segment, q, base_doc, ctx.sec, out_mask)?;
            out_mask.and_assign(active_mask);
            if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
                out_scores.add_assign_const_masked(out_mask, q.boost);
            }
            Ok(())
        }
        Query::GeoPolygon(q) => {
            crate::geo::eval_geo_polygon_window(ctx.segment, q, base_doc, ctx.sec, out_mask)?;
            out_mask.and_assign(active_mask);
            if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
                out_scores.add_assign_const_masked(out_mask, q.boost);
            }
            Ok(())
        }
        Query::GeoGrid(q) => {
            crate::geo::eval_geo_grid_window(ctx.segment, q, base_doc, ctx.sec, out_mask)?;
            out_mask.and_assign(active_mask);
            if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
                out_scores.add_assign_const_masked(out_mask, q.boost);
            }
            Ok(())
        }
        Query::GeoShape(q) => {
            let key: ShapeCacheKey = (q.field.clone(), q.relation as u8, q.shape.cache_id());
            let bitset = if let Some(cached) = ctx.shape_bitsets.get(&key) {
                Arc::clone(cached)
            } else {
                #[cfg(test)]
                TEST_GEO_SHAPE_BITSET_EVALS.fetch_add(1, Ordering::Relaxed);
                let bs = Arc::new(crate::geo::eval_geo_shape_bitset(
                    ctx.segment,
                    q,
                    ctx.max_doc,
                    ctx.sec,
                )?);
                ctx.shape_bitsets.insert(key, Arc::clone(&bs));
                bs
            };
            let mut words = [0_u64; MICRO_BATCH_WORDS];
            let base_word = (base_doc as usize) >> 6;
            for (i, dst) in words.iter_mut().enumerate() {
                *dst = bitset_word(&bitset, base_word + i);
            }
            *out_mask = SelectionMask::from_words(words);
            out_mask.and_assign(active_mask);
            // The shape queries score 0.0 until a boost is given.
            if needs_score && q.boost != 0.0 && q.boost != 1.0 && !out_mask.is_empty() {
                out_scores.add_assign_const_masked(out_mask, q.boost);
            }
            Ok(())
        }
        Query::XyShape(q) => {
            let key: ShapeCacheKey = (q.field.clone(), q.relation as u8, q.shape.cache_id());
            let bitset = if let Some(cached) = ctx.shape_bitsets.get(&key) {
                Arc::clone(cached)
            } else {
                let bs = Arc::new(crate::geo::eval_xy_shape_bitset(
                    ctx.segment,
                    q,
                    ctx.max_doc,
                    ctx.sec,
                )?);
                ctx.shape_bitsets.insert(key, Arc::clone(&bs));
                bs
            };
            let mut words = [0_u64; MICRO_BATCH_WORDS];
            let base_word = (base_doc as usize) >> 6;
            for (i, dst) in words.iter_mut().enumerate() {
                *dst = bitset_word(&bitset, base_word + i);
            }
            *out_mask = SelectionMask::from_words(words);
            out_mask.and_assign(active_mask);
            if needs_score && q.boost != 0.0 && q.boost != 1.0 && !out_mask.is_empty() {
                out_scores.add_assign_const_masked(out_mask, q.boost);
            }
            Ok(())
        }
        Query::MoreLikeThis(q) => {
            let mut local_stats = ShardStatsView::from_segments(&[ctx.segment], ctx.sec);
            let rewritten = crate::specialized::rewrite_more_like_this(
                q,
                &mut local_stats,
                &[ctx.segment],
                ctx.sec,
                ctx.analyzers,
            )?;
            eval_query_window(
                &rewritten,
                base_doc,
                active_mask,
                needs_score,
                out_mask,
                out_scores,
                ctx,
            )
        }
        Query::Pinned(q) => {
            eval_query_window(
                &q.organic,
                base_doc,
                active_mask,
                needs_score,
                out_mask,
                out_scores,
                ctx,
            )?;
            let looked_up;
            let docs = match ctx
                .resolved_plan
                .and_then(|rp| rp.pinned_docs.get(&std::ptr::from_ref(q).addr()))
            {
                Some(docs) => docs,
                None => {
                    looked_up = pinned_docs_in_segment(q, ctx.segment, ctx.sec);
                    &looked_up
                }
            };
            let win_end = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);
            let start = docs.partition_point(|&(doc_id, _)| doc_id < base_doc);
            for &(doc_id, rank) in docs[start..].iter().take_while(|(d, _)| *d < win_end) {
                let rel = (doc_id - base_doc) as usize;
                if active_mask.is_set(rel) {
                    out_mask.set(rel);
                    if needs_score {
                        out_scores.0[rel] = crate::specialized::pinned_rank_score(rank);
                    }
                }
            }
            Ok(())
        }
        Query::DistanceFeature(q) => crate::specialized::eval_distance_feature_window(
            q,
            ctx.segment,
            ctx.sec,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx.stats,
        ),
        Query::RankFeature(q) => crate::specialized::eval_rank_feature_window(
            q,
            ctx.segment,
            ctx.sec,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx.stats,
        ),
        Query::RankFeatures(q) => crate::specialized::eval_rank_features_window(
            q,
            ctx.segment,
            ctx.sec,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx.stats,
        ),
        Query::NeuralSparse(q) => crate::neural_sparse::eval_neural_sparse_window(
            q,
            ctx.segment,
            ctx.sec,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx.stats,
        ),
        Query::MatchBoolPrefix(q) => {
            let expanded = crate::multi_term::expand_match_bool_prefix(
                q,
                &[ctx.segment],
                ctx.sec,
                ctx.analyzers,
            )?;
            eval_query_window(
                &expanded,
                base_doc,
                active_mask,
                needs_score,
                out_mask,
                out_scores,
                ctx,
            )
        }
        Query::MultiMatch(q) => {
            if let Some(rewritten) = rewrite_multi_match(q, &[ctx.segment], ctx.sec)? {
                eval_query_window(
                    &rewritten,
                    base_doc,
                    active_mask,
                    needs_score,
                    out_mask,
                    out_scores,
                    ctx,
                )
            } else if let Some(rp) = ctx.resolved_plan
                && let Some(cell) = rp.cross_fields_plans.get(&std::ptr::from_ref(q).addr())
            {
                let plan = cell.get_or_try_init(|| {
                    crate::multi_field::resolve_cross_fields_plan(
                        q,
                        ctx.segment,
                        ctx.sec,
                        ctx.analyzers,
                        ctx.bm25,
                        ctx.field_stat_cache,
                        ctx.term_stat_cache,
                    )
                })?;
                crate::multi_field::eval_cross_fields_window_resolved(
                    q,
                    plan,
                    ctx.segment,
                    ctx.sec,
                    base_doc,
                    active_mask,
                    needs_score,
                    out_mask,
                    out_scores,
                    ctx.stats,
                )
            } else {
                eval_cross_fields_window(
                    q,
                    ctx.segment,
                    ctx.sec,
                    ctx.analyzers,
                    ctx.bm25,
                    ctx.field_stat_cache,
                    ctx.term_stat_cache,
                    base_doc,
                    active_mask,
                    needs_score,
                    out_mask,
                    out_scores,
                    ctx.stats,
                )
            }
        }
        Query::CombinedFields(q) => {
            if let Some(rp) = ctx.resolved_plan
                && let Some(cell) = rp.combined_fields_plans.get(&std::ptr::from_ref(q).addr())
            {
                let plan = cell.get_or_try_init(|| {
                    crate::multi_field::resolve_combined_fields_plan(
                        q,
                        ctx.segment,
                        ctx.sec,
                        ctx.analyzers,
                        ctx.field_stat_cache,
                        ctx.term_stat_cache,
                    )
                })?;
                crate::multi_field::eval_combined_fields_window_resolved(
                    q,
                    plan,
                    ctx.segment,
                    ctx.sec,
                    ctx.bm25,
                    base_doc,
                    active_mask,
                    needs_score,
                    out_mask,
                    out_scores,
                    ctx.stats,
                )
            } else {
                eval_combined_fields_window(
                    q,
                    ctx.segment,
                    ctx.sec,
                    ctx.analyzers,
                    ctx.bm25,
                    ctx.field_stat_cache,
                    ctx.term_stat_cache,
                    base_doc,
                    active_mask,
                    needs_score,
                    out_mask,
                    out_scores,
                    ctx.stats,
                )
            }
        }
        Query::CommonTerms(q) => {
            let mut local_stats = ShardStatsView::from_segments(&[ctx.segment], ctx.sec);
            let lowered =
                rewrite_common_terms(q, &mut local_stats, &[ctx.segment], ctx.sec, ctx.analyzers)?;
            eval_query_window(
                &lowered,
                base_doc,
                active_mask,
                needs_score,
                out_mask,
                out_scores,
                ctx,
            )
        }
        Query::TermsSet(q) => eval_terms_set_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::Wildcard(q) => eval_wildcard_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::Regexp(q) => eval_regexp_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::Fuzzy(q) => eval_fuzzy_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::QueryString(q) => {
            let lowered =
                crate::query_string::parse_query_string(q, &[ctx.segment], ctx.sec, ctx.analyzers)?;
            let sanitized = sanitize_query_string_lowered(lowered, &[ctx.segment], ctx.sec);
            eval_query_window(
                &sanitized,
                base_doc,
                active_mask,
                needs_score,
                out_mask,
                out_scores,
                ctx,
            )
        }
        Query::SimpleQueryString(q) => {
            let lowered = crate::query_string::parse_simple_query_string(
                q,
                &[ctx.segment],
                ctx.sec,
                ctx.analyzers,
            )?;
            eval_query_window(
                &lowered,
                base_doc,
                active_mask,
                needs_score,
                out_mask,
                out_scores,
                ctx,
            )
        }
        Query::Nested(q) => {
            if let Some(rp) = ctx.resolved_plan
                && let Some(cell) = rp.nested_plans.get(&std::ptr::from_ref(q).addr())
            {
                let (fields, terms) = (ctx.field_stat_cache, ctx.term_stat_cache);
                let child_needs_score =
                    needs_score && !matches!(q.score_mode, crate::dsl::NestedScoreMode::None);
                let resolved = cell.get_or_try_init(|| {
                    with_shard_stats(fields, terms, || {
                        with_rewrite_resources(ctx.cancel, rp.breakers.as_ref(), || {
                            crate::joining::ResolvedNestedPlan::resolve(
                                q,
                                rp.nested_target_level,
                                ctx.segment,
                                ctx.sec,
                                ctx.analyzers,
                                ctx.bm25,
                                child_needs_score,
                                ctx.cancel,
                                rp.breakers.as_ref(),
                            )
                        })
                    })
                })?;
                return crate::joining::eval_nested_window_block_join(
                    q,
                    std::ptr::from_ref(q).addr(),
                    resolved,
                    rp.nested_target_level,
                    ctx.segment,
                    ctx.sec,
                    ctx.analyzers,
                    ctx.cancel,
                    ctx.max_doc,
                    base_doc,
                    active_mask,
                    needs_score,
                    &mut ctx.scratch.nested_child_windows,
                    out_mask,
                    out_scores,
                    ctx.stats,
                );
            }
            let (fields, terms) = (ctx.field_stat_cache, ctx.term_stat_cache);
            with_shard_stats(fields, terms, || {
                crate::joining::eval_nested_window(
                    q,
                    ctx.segment,
                    ctx.sec,
                    ctx.analyzers,
                    ctx.bm25,
                    base_doc,
                    active_mask,
                    needs_score,
                    out_mask,
                    out_scores,
                    ctx.stats,
                )
            })
        }
        Query::HasChild(q) => {
            if q.resolved.is_none()
                && let Some(rp) = ctx.resolved_plan
                && let Some(cell) = rp.join_matches.get(&std::ptr::from_ref(q).addr())
            {
                let (fields, terms) = (ctx.field_stat_cache, ctx.term_stat_cache);
                let resolved = cell.get_or_try_init(|| {
                    with_shard_stats(fields, terms, || {
                        crate::joining::resolve_has_child_match(
                            q,
                            ctx.segment,
                            ctx.sec,
                            ctx.analyzers,
                            ctx.bm25,
                            needs_score,
                            ctx.cancel,
                            rp.breakers.as_ref(),
                            ctx.stats,
                        )
                    })
                })?;
                let const_score = if matches!(q.score_mode, crate::dsl::NestedScoreMode::None) {
                    1.0
                } else {
                    0.0
                };
                resolved.eval_window(
                    base_doc,
                    active_mask,
                    needs_score,
                    const_score,
                    q.boost,
                    out_mask,
                    out_scores,
                );
                return Ok(());
            }
            let (fields, terms) = (ctx.field_stat_cache, ctx.term_stat_cache);
            with_shard_stats(fields, terms, || {
                crate::joining::eval_has_child_window(
                    q,
                    ctx.segment,
                    ctx.sec,
                    ctx.analyzers,
                    ctx.bm25,
                    base_doc,
                    active_mask,
                    needs_score,
                    out_mask,
                    out_scores,
                    ctx.stats,
                )
            })
        }
        Query::HasParent(q) => {
            if q.resolved.is_none()
                && let Some(rp) = ctx.resolved_plan
                && let Some(cell) = rp.join_matches.get(&std::ptr::from_ref(q).addr())
            {
                let (fields, terms) = (ctx.field_stat_cache, ctx.term_stat_cache);
                let resolved = cell.get_or_try_init(|| {
                    with_shard_stats(fields, terms, || {
                        crate::joining::resolve_has_parent_match(
                            q,
                            ctx.segment,
                            ctx.sec,
                            ctx.analyzers,
                            ctx.bm25,
                            needs_score,
                            ctx.cancel,
                            rp.breakers.as_ref(),
                            ctx.stats,
                        )
                    })
                })?;
                let const_score = if q.score { 0.0 } else { 1.0 };
                resolved.eval_window(
                    base_doc,
                    active_mask,
                    needs_score,
                    const_score,
                    q.boost,
                    out_mask,
                    out_scores,
                );
                return Ok(());
            }
            let (fields, terms) = (ctx.field_stat_cache, ctx.term_stat_cache);
            with_shard_stats(fields, terms, || {
                crate::joining::eval_has_parent_window(
                    q,
                    ctx.segment,
                    ctx.sec,
                    ctx.analyzers,
                    ctx.bm25,
                    base_doc,
                    active_mask,
                    needs_score,
                    out_mask,
                    out_scores,
                    ctx.stats,
                )
            })
        }
        Query::ParentId(q) => {
            if let Some(rp) = ctx.resolved_plan
                && let Some(cell) = rp.join_matches.get(&std::ptr::from_ref(q).addr())
            {
                let resolved = cell.get_or_try_init(|| {
                    crate::joining::resolve_parent_id_match(
                        q,
                        ctx.segment,
                        ctx.sec,
                        ctx.cancel,
                        rp.breakers.as_ref(),
                    )
                })?;
                resolved.eval_window(
                    base_doc,
                    active_mask,
                    needs_score,
                    q.boost,
                    1.0,
                    out_mask,
                    out_scores,
                );
                return Ok(());
            }
            crate::joining::eval_parent_id_window(
                q,
                ctx.segment,
                ctx.sec,
                base_doc,
                active_mask,
                needs_score,
                out_mask,
                out_scores,
            )
        }
        Query::Knn(_) => Err(QuorixError::Internal {
            reason: "[knn] query must be rewritten into KnnResolved before execution".to_owned(),
            caused_by: None,
        }),
        Query::KnnResolved(q) => eval_knn_resolved_window(
            q,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
        Query::TermsLookup(_) => Err(QuorixError::IllegalArgument {
            reason: "[terms] lookup must be resolved before execution".to_owned(),
        }),
        Query::Neural(_) => Err(QuorixError::IllegalArgument {
            reason:
                "[neural] query requires an EmbeddingProvider rewrite to [knn] before execution"
                    .to_owned(),
        }),
        Query::Hybrid(q) => {
            // In window-evaluation contexts (aggregations, count, post_filter), a hybrid query
            // matches the union of its sub-queries restricted by `q.filter` (if present).
            let effective_active = if let Some(filter) = q.filter.as_deref() {
                let mut f_mask = SelectionMask::new_empty();
                let mut f_scores = ScoreBuffer::new();
                eval_query_window(
                    filter,
                    base_doc,
                    active_mask,
                    false,
                    &mut f_mask,
                    &mut f_scores,
                    ctx,
                )?;
                if f_mask.is_empty() {
                    *out_mask = SelectionMask::new_empty();
                    return Ok(());
                }
                f_mask
            } else {
                *active_mask
            };

            let mut union_mask = SelectionMask::new_empty();
            let mut max_scores = ScoreBuffer::new();
            let mut sub_mask = SelectionMask::new_empty();
            let mut sub_scores = ScoreBuffer::new();
            for sub in &q.queries {
                sub_mask.clear_all();
                if needs_score {
                    sub_scores.clear();
                }
                eval_query_window(
                    sub,
                    base_doc,
                    &effective_active,
                    needs_score,
                    &mut sub_mask,
                    &mut sub_scores,
                    ctx,
                )?;
                if needs_score {
                    sub_mask.for_each_active(|rel| {
                        let idx = rel as usize;
                        let s = sub_scores.0[idx] * q.boost;
                        if !union_mask.is_set(idx) || s > max_scores.0[idx] {
                            max_scores.0[idx] = s;
                        }
                    });
                }
                union_mask.or_assign(&sub_mask);
            }
            *out_mask = union_mask;
            if needs_score {
                *out_scores = max_scores;
            }
            Ok(())
        }
    }
}

fn eval_knn_resolved_window(
    q: &crate::dsl::KnnResolvedQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    let seg_hits = match ctx
        .resolved_plan
        .and_then(|rp| rp.knn_seg_slots.get(&std::ptr::from_ref(q).addr()))
        .copied()
    {
        Some(slot) => q.hits_at_slot(slot),
        None => q.hits_for_segment(ctx.segment.segment_ulid())?,
    };
    if seg_hits.doc_ids.is_empty() {
        return Ok(());
    }
    let window_end = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);
    let start = seg_hits.doc_ids.partition_point(|&d| d < base_doc);
    for idx in start..seg_hits.doc_ids.len() {
        let doc_id = seg_hits.doc_ids[idx];
        if doc_id >= window_end {
            break;
        }
        let rel = (doc_id - base_doc) as usize;
        if active_mask.is_set(rel) {
            out_mask.set(rel);
            if needs_score {
                out_scores.as_mut_array()[rel] += seg_hits.scores[idx] * q.boost;
            }
        }
    }
    Ok(())
}

fn eval_constant_score_window(
    q: &ConstantScoreQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    let mut dummy_scores = ctx.scratch.take_dummy_box();
    let outer_pruning = ctx.competitive_pruning.take();
    let res = eval_query_window(
        &q.filter,
        base_doc,
        active_mask,
        false,
        out_mask,
        &mut dummy_scores,
        ctx,
    );
    ctx.scratch.give_dummy_box(dummy_scores);
    ctx.competitive_pruning = outer_pruning;
    res?;
    if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
        out_scores.add_assign_const_masked(out_mask, q.boost);
    }
    Ok(())
}

fn eval_boosting_window(
    q: &BoostingQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    let mut local_scores = ctx.scratch.take_clean_box();
    let outer_pruning = ctx.competitive_pruning.take();
    let res = eval_query_window(
        &q.positive,
        base_doc,
        active_mask,
        needs_score,
        out_mask,
        &mut local_scores,
        ctx,
    );
    ctx.competitive_pruning = outer_pruning;
    if let Err(err) = res {
        ctx.scratch.give_clean_box(local_scores, None);
        return Err(err);
    }
    if out_mask.is_empty() {
        ctx.scratch.give_clean_box(local_scores, None);
        return Ok(());
    }
    if needs_score {
        let mut neg_mask = SelectionMask::new_empty();
        let mut dummy_scores = ctx.scratch.take_dummy_box();
        let outer_pruning = ctx.competitive_pruning.take();
        let neg_res = eval_query_window(
            &q.negative,
            base_doc,
            out_mask,
            false,
            &mut neg_mask,
            &mut dummy_scores,
            ctx,
        );
        ctx.scratch.give_dummy_box(dummy_scores);
        ctx.competitive_pruning = outer_pruning;
        if let Err(err) = neg_res {
            ctx.scratch.give_clean_box(local_scores, None);
            return Err(err);
        }
        // Lucene multiplies both factors in double and narrows once.
        let (neg, boost) = (f64::from(q.negative_boost), f64::from(q.boost));
        out_mask.for_each_active(|rel| {
            let slot = &mut local_scores.0[rel as usize];
            let mut v = f64::from(*slot);
            if neg_mask.is_set(rel as usize) {
                v *= neg;
            }
            *slot = (v * boost) as f32;
        });
        out_scores.add_assign_masked(out_mask, &local_scores);
    }
    ctx.scratch.give_clean_box(local_scores, None);
    Ok(())
}

/// Public handle over [`CompetitivePruningState`] so outer search loops can publish full top-K
/// score bottoms and let window/posting evaluation skip non-competitive blocks.
#[derive(Clone)]
pub struct ScorePruning {
    state: CompetitivePruningState,
}

impl ScorePruning {
    /// Creates a shared pruning state across segments with the given `max_doc` counts.
    #[must_use]
    pub fn for_segments(total_hits_cap: u64, max_docs: &[u32]) -> Self {
        Self {
            state: CompetitivePruningState::for_segments(total_hits_cap, max_docs),
        }
    }

    /// Marks that total hits are already known to exceed the cap (or are not needed).
    #[inline]
    pub fn mark_total_proven(&self) {
        self.state.mark_total_proven();
    }

    /// Publishes the worst entry `(score, seg_idx, doc_id)` of a full top-K heap.
    #[inline]
    pub fn publish_bottom(&self, score: f32, seg_idx: usize, doc_id: u32) {
        self.state.publish_bottom(score, seg_idx, doc_id);
    }

    #[inline]
    fn segment_view(&self, seg_idx: usize) -> CompetitivePruningState {
        self.state.segment_view(seg_idx)
    }
}

/// Verdict of a per-window gate (see `eval_segment_window_range_gated`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowGate {
    /// Evaluate the window normally.
    Run,
    /// Skip this window without touching any posting or filter.
    Skip,
    /// Stop the whole window range.
    Stop,
}

/// Rounds an `f64` bound up to the next representable `f32`.
fn round_bound_up(bound: f64) -> f32 {
    let rounded = bound as f32;
    if f64::from(rounded) < bound && rounded.is_finite() {
        f32::from_bits(rounded.to_bits() + 1)
    } else {
        rounded
    }
}

/// Upper bound on the `f32` score of a document matching any subset of `scorers`: the sum of
/// their [`Bm25Scorer::score_cap`]s. A single scorer needs no slack; for several, the document's
/// `f32` accumulation order may differ from this one, so the `f64` sum is inflated by
/// [`sum_bound_slack`] and rounded up to `f32`.
fn sum_score_caps<'a>(scorers: impl Iterator<Item = &'a Bm25Scorer>) -> f32 {
    let mut count = 0_usize;
    let mut sum = 0.0_f64;
    for s in scorers {
        count += 1;
        sum += f64::from(s.score_cap().max(0.0));
    }
    match count {
        0 => 0.0,
        1 => sum as f32,
        _ => round_bound_up(sum * sum_bound_slack(count)),
    }
}

/// Returns an exact, conservative upper bound on the score `clause` can produce for any
/// single document, using only in-memory cached stats (never performs I/O or analysis).
fn clause_max_score(clause: &Query, ctx: &ExecCtx<'_, '_>) -> Option<f32> {
    match clause {
        Query::MatchAll(m) => Some(m.boost.max(0.0)),
        Query::MatchNone(_) => Some(0.0),
        Query::ConstantScore(cs) => Some(cs.boost.max(0.0)),
        Query::Term(t) => {
            if let Some(rp) = ctx.resolved_plan
                && let Some(entry) = rp.term_nodes.get(&std::ptr::from_ref(t).addr())
            {
                if entry.is_const_score {
                    return Some(t.boost.max(0.0));
                }
                if entry.resolved.is_none() {
                    return Some(0.0);
                }
                if let Some(s) = entry.scorer.as_ref() {
                    return Some(s.score_cap().max(0.0));
                }
            }
            let fid = ctx.segment.field_id_by_name(&t.field, ctx.sec)?;
            let field_type = ctx
                .segment
                .field_info(fid, ctx.sec)
                .map(|fi| fi.field_type.as_str())
                .unwrap_or("");
            if t.doc_freq.is_none()
                && is_constant_score_field_type(field_type)
                && !is_join_link_field(&t.field)
            {
                return Some(t.boost.max(0.0));
            }
            let scorer = term_scorer(t, ctx.term_stat_cache, ctx.bm25).ok()?;
            Some(scorer.score_cap().max(0.0))
        }
        Query::Match(m) => {
            if let Some(rp) = ctx.resolved_plan
                && let Some(&slot) = rp.match_slots.get(&std::ptr::from_ref(m).addr())
            {
                let entry = &rp.matches[slot];
                if entry.no_match {
                    return Some(0.0);
                }
                if entry.tokens_empty {
                    return Some(if matches!(m.zero_terms_query, ZeroTermsQuery::All) {
                        m.boost.max(0.0)
                    } else {
                        0.0
                    });
                }
                if entry.constant_score {
                    return Some(m.boost.max(0.0) * entry.terms.len().max(1) as f32);
                }
                let sum = if !entry.synonym_groups.is_empty() {
                    sum_score_caps(entry.synonym_scorers.iter().flatten())
                } else {
                    sum_score_caps(entry.scorers.iter().flatten())
                };
                return Some(sum);
            }
            let key = MatchCacheKey {
                field: m.field.clone(),
                query: m.query.clone(),
                operator: match m.operator {
                    MatchOperator::And => 1,
                    MatchOperator::Or => 0,
                },
                minimum_should_match: m.minimum_should_match.as_ref().map(|v| format!("{v:?}")),
                analyzer: m.analyzer.clone(),
                zero_terms_all: matches!(m.zero_terms_query, ZeroTermsQuery::All),
                boost_bits: m.boost.to_bits(),
            };
            let state = ctx.match_cache.states.get(&key)?;
            if state.no_match {
                return Some(0.0);
            }
            if state.tokens_empty {
                return Some(if matches!(m.zero_terms_query, ZeroTermsQuery::All) {
                    m.boost.max(0.0)
                } else {
                    0.0
                });
            }
            if state.constant_score {
                return Some(m.boost.max(0.0) * state.tokens.len().max(1) as f32);
            }
            let sum = if !state.synonym_groups.is_empty() {
                sum_score_caps(state.synonym_scorers.iter().flatten())
            } else {
                sum_score_caps(state.scorers.iter().flatten())
            };
            Some(sum)
        }
        Query::MatchPhrase(q) => {
            let rp = ctx.resolved_plan?;
            let slot = *rp.phrase_slots.get(&std::ptr::from_ref(q).addr())?;
            let entry = &rp.phrases[slot];
            if !q.boost.is_finite() || q.boost < 0.0 {
                return None;
            }
            entry.score_cap(q.boost, matches!(q.zero_terms_query, ZeroTermsQuery::All))
        }
        Query::Bool(b) => {
            if !b.boost.is_finite() || b.boost < 0.0 {
                return None;
            }
            let mut caps = Vec::with_capacity(b.must.len() + b.should.len());
            for clause in b.must.iter().chain(&b.should) {
                let cap = clause_max_score(clause, ctx)?;
                if !cap.is_finite() || cap < 0.0 {
                    return None;
                }
                caps.push(f64::from(cap));
            }
            // Filter-only (and must_not-only) bools never write a score: the cap is constant 0.
            let sum: f64 = caps.iter().sum();
            let slack = if caps.len() > 1 {
                sum_bound_slack(caps.len())
            } else {
                1.0
            };
            // Scaling by the boost is one more `f32` operation.
            let boost_slack = if (b.boost - 1.0).abs() > f32::EPSILON {
                sum_bound_slack(1)
            } else {
                1.0
            };
            Some(round_bound_up(
                sum * slack * f64::from(b.boost) * boost_slack,
            ))
        }
        Query::DisMax(d) => {
            if !d.boost.is_finite()
                || d.boost < 0.0
                || !d.tie_breaker.is_finite()
                || d.tie_breaker < 0.0
            {
                return None;
            }
            let mut max = 0.0_f64;
            let mut sum = 0.0_f64;
            for clause in &d.queries {
                let cap = clause_max_score(clause, ctx)?;
                if !cap.is_finite() || cap < 0.0 {
                    return None;
                }
                let cap = f64::from(cap);
                max = max.max(cap);
                sum += cap;
            }
            // `max + tie_breaker * (sum - max)`, with slack for the extra `f32` operations.
            let bound = (max + f64::from(d.tie_breaker) * (sum - max).max(0.0))
                * sum_bound_slack(d.queries.len() + 2)
                * f64::from(d.boost)
                * sum_bound_slack(1);
            Some(round_bound_up(bound))
        }
        _ => None,
    }
}

fn eval_dis_max_window(
    q: &DisMaxQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    if q.queries.is_empty() || active_mask.is_empty() {
        return Ok(());
    }
    let use_tie_breaker = needs_score && q.tie_breaker != 0.0;
    let outer_pruning = ctx.competitive_pruning;
    let prune_bound = if needs_score && q.tie_breaker == 0.0 {
        outer_pruning.and_then(CompetitivePruningState::min_competitive_bound)
    } else {
        None
    };
    let propagate_pruning = if q.tie_breaker == 0.0 && (q.boost - 1.0).abs() <= f32::EPSILON {
        outer_pruning
    } else {
        None
    };
    let mut max_scores = needs_score.then(|| ctx.scratch.take_score_buf());
    // The scores other than the maximum are summed in an `f64`, as Lucene does.
    let mut other_scores = use_tie_breaker.then(|| ctx.scratch.take_wide());
    let mut clause_scores = needs_score.then(|| ctx.scratch.take_score_buf());
    let mut dummy_scores = (!needs_score).then(|| ctx.scratch.take_dummy_buf());
    let mut matched_any = SelectionMask::new_empty();

    for clause in &q.queries {
        if let Some(bound) = prune_bound
            && let Some(max_s) = clause_max_score(clause, ctx)
            && CompetitivePruningState::bound_can_skip(bound, max_s * q.boost, base_doc)
        {
            continue;
        }
        let clause_active = if needs_score {
            *active_mask
        } else {
            let mut remaining = *active_mask;
            remaining.and_not_assign(&matched_any);
            if remaining.is_empty() {
                break;
            }
            remaining
        };
        let mut clause_mask = SelectionMask::new_empty();
        if needs_score {
            let masked_only = query_only_writes_masked_scores(clause);
            let scores_buf = clause_scores.as_mut().expect("allocated when needs_score");
            ctx.competitive_pruning = propagate_pruning;
            let eval_res = eval_query_window(
                clause,
                base_doc,
                &clause_active,
                true,
                &mut clause_mask,
                scores_buf,
                ctx,
            );
            ctx.competitive_pruning = outer_pruning;
            eval_res?;
            if clause_mask.is_empty() {
                if !masked_only {
                    scores_buf.clear();
                }
                continue;
            }
            let max_buf = max_scores.as_mut().expect("allocated when needs_score");
            if matched_any.is_empty() {
                clause_mask.for_each_active(|rel| {
                    let idx = rel as usize;
                    max_buf.0[idx] = scores_buf.0[idx];
                    if masked_only {
                        scores_buf.0[idx] = 0.0;
                    }
                });
            } else if let Some(other_buf) = other_scores.as_mut() {
                clause_mask.for_each_active(|rel| {
                    let idx = rel as usize;
                    let s = scores_buf.0[idx];
                    if !matched_any.is_set(idx) {
                        max_buf.0[idx] = s;
                    } else if s > max_buf.0[idx] {
                        other_buf.sums[idx] += f64::from(max_buf.0[idx]);
                        max_buf.0[idx] = s;
                    } else {
                        other_buf.sums[idx] += f64::from(s);
                    }
                    if masked_only {
                        scores_buf.0[idx] = 0.0;
                    }
                });
            } else {
                clause_mask.for_each_active(|rel| {
                    let idx = rel as usize;
                    let s = scores_buf.0[idx];
                    if !matched_any.is_set(idx) || s > max_buf.0[idx] {
                        max_buf.0[idx] = s;
                    }
                    if masked_only {
                        scores_buf.0[idx] = 0.0;
                    }
                });
            }
            if !masked_only {
                scores_buf.clear();
            }
        } else {
            let dummy = dummy_scores.as_mut().expect("allocated when !needs_score");
            eval_query_window(
                clause,
                base_doc,
                &clause_active,
                false,
                &mut clause_mask,
                dummy,
                ctx,
            )?;
            if clause_mask.is_empty() {
                continue;
            }
        }
        matched_any.or_assign(&clause_mask);
    }

    *out_mask = matched_any;
    if let Some(mut max_buf) = max_scores {
        if !out_mask.is_empty() {
            let boost = q.boost;
            if let Some(mut other_buf) = other_scores {
                let tb = q.tie_breaker;
                out_mask.for_each_active(|rel| {
                    let idx = rel as usize;
                    let combined =
                        (f64::from(max_buf.0[idx]) + f64::from(tb) * other_buf.sums[idx]) as f32;
                    out_scores.0[idx] += combined * boost;
                    max_buf.0[idx] = 0.0;
                    other_buf.sums[idx] = 0.0;
                });
                ctx.scratch.return_wide(other_buf);
            } else {
                out_mask.for_each_active(|rel| {
                    let idx = rel as usize;
                    out_scores.0[idx] += max_buf.0[idx] * boost;
                    max_buf.0[idx] = 0.0;
                });
            }
        } else if let Some(other_buf) = other_scores {
            ctx.scratch.return_wide(other_buf);
        }
        ctx.scratch.return_score_buf(max_buf);
    } else if let Some(other_buf) = other_scores {
        ctx.scratch.return_wide(other_buf);
    }
    if let Some(scores_buf) = clause_scores {
        ctx.scratch.return_score_buf(scores_buf);
    }
    if let Some(dummy) = dummy_scores {
        ctx.scratch.return_dummy_buf(dummy);
    }
    Ok(())
}

fn eval_function_score_window(
    q: &FunctionScoreQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    // When min_score is set, we must compute scores even if caller didn't request them.
    let compute_score = needs_score || q.min_score.is_some();
    let mut base_scores = ctx.scratch.take_clean_box();
    let mut surviving = SelectionMask::new_empty();
    let outer_pruning = ctx.competitive_pruning.take();
    let eval_res = eval_query_window(
        &q.query,
        base_doc,
        active_mask,
        compute_score,
        &mut surviving,
        &mut base_scores,
        ctx,
    );
    ctx.competitive_pruning = outer_pruning;
    if let Err(err) = eval_res {
        ctx.scratch.give_clean_box(base_scores, None);
        return Err(err);
    }
    if surviving.is_empty() {
        ctx.scratch.give_clean_box(base_scores, None);
        return Ok(());
    }
    if !compute_score {
        ctx.scratch.give_clean_box(base_scores, None);
        *out_mask = surviving;
        return Ok(());
    }

    let num_funcs = q.functions.len();
    if num_funcs == 0 {
        let mut final_mask = SelectionMask::new_empty();
        surviving.for_each_active(|rel| {
            let idx = rel as usize;
            let s = base_scores.0[idx] * q.boost;
            if q.min_score.is_none_or(|min_s| s >= min_s) {
                final_mask.set(idx);
                if needs_score {
                    out_scores.0[idx] += s;
                }
            }
        });
        ctx.scratch.give_clean_box(base_scores, None);
        *out_mask = final_mask;
        return Ok(());
    }

    let mut accums = [ScoreModeAccum::new(q.score_mode); MICRO_BATCH_DOCS];
    let mut func_scores = ctx.scratch.take_clean_box();
    let mut func_scores_f64 = [0.0_f64; MICRO_BATCH_DOCS];

    let loop_res: QuorixResult<()> = (|| {
        for func in &q.functions {
            let mut func_mask = surviving;
            if let Some(filter) = &func.filter {
                let mut fm = SelectionMask::new_empty();
                let mut dummy = ctx.scratch.take_dummy_box();
                let res = eval_query_window(
                    filter, base_doc, &surviving, false, &mut fm, &mut dummy, ctx,
                );
                ctx.scratch.give_dummy_box(dummy);
                res?;
                func_mask = fm;
            }
            if func_mask.is_empty() {
                continue;
            }

            let weight = f64::from(func.weight.unwrap_or(1.0));
            match &func.kind {
                None => {
                    func_mask.for_each_active(|rel| {
                        accums[rel as usize].push_weighted(weight, weight);
                    });
                }
                Some(ScoreFunctionKind::RandomScore(rs)) => {
                    eval_random_score_window(
                        rs,
                        ctx.segment,
                        ctx.sec,
                        base_doc,
                        &func_mask,
                        &mut func_scores,
                    )?;
                    func_mask.for_each_active(|rel| {
                        let idx = rel as usize;
                        accums[idx].push_weighted(f64::from(func_scores.0[idx]) * weight, weight);
                    });
                }
                Some(ScoreFunctionKind::FieldValueFactor(fvf)) => {
                    eval_fvf_window_f64(
                        fvf,
                        ctx.segment,
                        ctx.sec,
                        base_doc,
                        &func_mask,
                        &mut func_scores_f64,
                    )?;
                    func_mask.for_each_active(|rel| {
                        let idx = rel as usize;
                        accums[idx].push_weighted(func_scores_f64[idx] * weight, weight);
                    });
                }
                Some(ScoreFunctionKind::Decay(decay)) => {
                    eval_decay_window_f64(
                        decay,
                        ctx.segment,
                        ctx.sec,
                        base_doc,
                        &func_mask,
                        &mut func_scores_f64,
                    )?;
                    func_mask.for_each_active(|rel| {
                        let idx = rel as usize;
                        accums[idx].push_weighted(func_scores_f64[idx] * weight, weight);
                    });
                }
                Some(ScoreFunctionKind::ScriptScore(script)) => {
                    let mut cached =
                        take_script(script, quorix_painless::ScriptContext::Score, ctx)?;
                    let compiled = &mut cached.compiled;
                    let mut bridge = crate::script_exec::SegmentDocValuesBridge::new(
                        ctx.segment,
                        ctx.sec,
                        compiled.referenced_fields(),
                    );
                    let mut script_err: Option<QuorixError> = None;
                    func_mask.for_each_active(|rel| {
                        if script_err.is_some() {
                            return;
                        }
                        let idx = rel as usize;
                        let doc_id = base_doc + u32::from(rel);
                        if !bridge.load_doc(doc_id) {
                            return;
                        }
                        match compiled.eval_score_on_bridge(
                            &bridge,
                            ctx.sec,
                            base_scores.0[idx],
                            false,
                        ) {
                            Ok(s) => accums[idx].push_weighted(s * weight, weight),
                            Err(e) => script_err = Some(e),
                        }
                    });
                    if let Some(err) = script_err {
                        return Err(err);
                    }
                    keep_script(cached, ctx);
                }
            }
        }
        Ok(())
    })();
    ctx.scratch.give_clean_box(func_scores, None);
    if let Err(err) = loop_res {
        ctx.scratch.give_clean_box(base_scores, None);
        return Err(err);
    }

    let mut final_mask = SelectionMask::new_empty();
    surviving.for_each_active(|rel| {
        let idx = rel as usize;
        let query_score = f64::from(base_scores.0[idx]);
        let raw_fn_score = accums[idx].finish_f64();
        let capped = match q.max_boost {
            Some(max_b) => raw_fn_score.min(f64::from(max_b)),
            None => raw_fn_score,
        };
        let combined = combine_boost_mode_f64(query_score, capped, q.boost_mode);
        let final_score = combined * q.boost;
        if q.min_score.is_none_or(|min_s| final_score >= min_s) {
            final_mask.set(idx);
            if needs_score {
                out_scores.0[idx] += final_score;
            }
        }
    });
    ctx.scratch.give_clean_box(base_scores, None);
    *out_mask = final_mask;
    Ok(())
}

fn eval_script_query_window(
    q: &crate::dsl::ScriptQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    let mut cached = take_script(&q.script, quorix_painless::ScriptContext::Filter, ctx)?;
    let compiled = &mut cached.compiled;
    let mut bridge = crate::script_exec::SegmentDocValuesBridge::new(
        ctx.segment,
        ctx.sec,
        compiled.referenced_fields(),
    );

    let mut script_err: Option<QuorixError> = None;
    active_mask.for_each_active(|rel| {
        if script_err.is_some() {
            return;
        }
        let doc_id = base_doc + u32::from(rel);
        if !bridge.load_doc(doc_id) {
            return;
        }
        match compiled.eval_filter_on_bridge(&bridge, ctx.sec) {
            Ok(true) => {
                let idx = rel as usize;
                out_mask.set(idx);
                if needs_score {
                    out_scores.0[idx] += q.boost;
                }
            }
            Ok(false) => {}
            Err(e) => script_err = Some(e),
        }
    });
    if let Some(err) = script_err {
        return Err(err);
    }
    keep_script(cached, ctx);
    Ok(())
}

pub(crate) fn compile_knn_radial(
    metric: Option<DistanceMetric>,
    has_score_transform: bool,
    min_score: Option<f32>,
    max_distance: Option<f32>,
) -> QuorixResult<Option<RadialConstraint>> {
    if let Some(min_s) = min_score {
        if !min_s.is_finite() || min_s <= 0.0_f32 {
            return Err(QuorixError::IllegalArgument {
                reason: "[knn] min_score must be > 0".to_owned(),
            });
        }
        if has_score_transform {
            Ok(Some(RadialConstraint::MinScore(min_s)))
        } else {
            let internal_min = match metric {
                Some(DistanceMetric::L2) => -((1.0_f32 / min_s) - 1.0_f32),
                Some(DistanceMetric::Cosine) => 2.0_f32 * min_s - 1.0_f32,
                Some(DistanceMetric::InnerProduct) => {
                    if min_s > 1.0_f32 {
                        min_s - 1.0_f32
                    } else {
                        1.0_f32 - (1.0_f32 / min_s)
                    }
                }
                None => min_s,
            };
            Ok(Some(RadialConstraint::MinScore(internal_min)))
        }
    } else if let Some(max_d) = max_distance {
        if has_score_transform {
            Ok(Some(RadialConstraint::MaxDistance(max_d)))
        } else {
            match metric {
                Some(DistanceMetric::InnerProduct) => Ok(Some(RadialConstraint::MinScore(max_d))),
                _ => Ok(Some(RadialConstraint::MaxDistance(max_d))),
            }
        }
    } else {
        Ok(None)
    }
}

#[inline]
pub(crate) fn to_opensearch_knn_score(metric: Option<DistanceMetric>, score: f32) -> f32 {
    match metric {
        Some(DistanceMetric::L2) => {
            let d_sq = (-score).max(0.0_f32);
            1.0_f32 / (1.0_f32 + d_sq)
        }
        Some(DistanceMetric::Cosine) => ((1.0_f32 + score) / 2.0_f32).max(0.0_f32),
        Some(DistanceMetric::InnerProduct) => {
            if score >= 0.0_f32 {
                1.0_f32 + score
            } else {
                1.0_f32 / (1.0_f32 - score)
            }
        }
        None => score,
    }
}

fn resolve_knn_score_script_hits(
    q: &crate::dsl::ScriptScoreQuery,
    ctx: &ExecCtx<'_, '_>,
    breakers: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<ResolvedKnnScriptHits> {
    #[cfg(test)]
    TEST_KNN_SCORE_RESOLVES.fetch_add(1, Ordering::Relaxed);

    if let Some(tok) = ctx.cancel {
        tok.check()?;
    }
    let field_name = match q.script.params.get("field") {
        Some(crate::script_exec::ScriptParam::String(s)) if !s.is_empty() => s.as_str(),
        _ => {
            return Err(QuorixError::IllegalArgument {
                reason: "[knn_score] requires string parameter [field]".to_owned(),
            });
        }
    };
    let query_vec_f64 = q
        .script
        .params
        .get("query_value")
        .and_then(crate::script_exec::ScriptParam::to_f64_vec)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[knn_score] requires numeric array parameter [query_value]".to_owned(),
        })?;
    let query_vec: Vec<f32> = query_vec_f64.into_iter().map(|v| v as f32).collect();

    let requested_metric = match q.script.params.get("space_type") {
        Some(crate::script_exec::ScriptParam::String(s)) => match s.as_str() {
            "l2" => Some(DistanceMetric::L2),
            "cosinesimil" | "cosine" => Some(DistanceMetric::Cosine),
            "innerproduct" | "inner_product" => Some(DistanceMetric::InnerProduct),
            other => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("unsupported [knn_score] space_type [{other}]"),
                });
            }
        },
        _ => None,
    };

    let Some(field_id) = ctx.segment.field_id_by_name(field_name, ctx.sec) else {
        return Ok(ResolvedKnnScriptHits::Empty);
    };
    if let Some(fi) = ctx.segment.field_info(field_id, ctx.sec)
        && fi.field_type != "knn_vector"
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!("Field '{field_name}' is not knn_vector type."),
        });
    }
    let Some(scoped_vec) = ctx.segment.vector_index(field_id, ctx.sec) else {
        return Ok(ResolvedKnnScriptHits::Empty);
    };
    let k = (ctx.max_doc as usize).max(1);
    let params = FilteredSearchParams::new(k).with_ef_search(k);
    let (hits, _stats) = scoped_vec.search_filtered(&query_vec, None, &params)?;
    let metric = requested_metric.or_else(|| scoped_vec.metric());
    let mut guard = RequestBytesGuard::new(breakers);
    let mut docs = Vec::with_capacity(hits.len());
    for (idx, (doc_id, raw_score)) in hits.into_iter().enumerate() {
        if let Some(tok) = ctx.cancel
            && idx & (DICT_CANCEL_CHECK_INTERVAL - 1) == 0
        {
            tok.check()?;
        }
        let s = to_opensearch_knn_score(metric, raw_score) * q.boost;
        if q.min_score.is_none_or(|min_s| s >= min_s) {
            docs.push((doc_id, s));
        }
    }
    if docs.is_empty() {
        return Ok(ResolvedKnnScriptHits::Empty);
    }
    guard.grow((docs.len() * std::mem::size_of::<(u32, f32)>()) as u64)?;
    docs.sort_unstable_by_key(|&(doc_id, _)| doc_id);
    Ok(ResolvedKnnScriptHits::Scored {
        docs,
        _reservation: guard.into_reservation(),
    })
}

fn eval_knn_score_script_window(
    q: &crate::dsl::ScriptScoreQuery,
    base_doc: u32,
    surviving: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    let window_end = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);
    let mut final_mask = SelectionMask::new_empty();
    if let Some(rp) = ctx.resolved_plan
        && let Some(cell) = rp.knn_script_hits.get(&std::ptr::from_ref(q).addr())
    {
        let resolved =
            cell.get_or_try_init(|| resolve_knn_score_script_hits(q, ctx, rp.breakers.as_ref()))?;
        if let ResolvedKnnScriptHits::Scored { docs, .. } = resolved {
            let start = docs.partition_point(|&(d, _)| d < base_doc);
            for &(doc_id, s) in &docs[start..] {
                if doc_id >= window_end {
                    break;
                }
                let rel = (doc_id - base_doc) as usize;
                if surviving.is_set(rel) {
                    final_mask.set(rel);
                    if needs_score {
                        out_scores.0[rel] += s;
                    }
                }
            }
        }
        *out_mask = final_mask;
        return Ok(());
    }
    let resolved = resolve_knn_score_script_hits(q, ctx, None)?;
    if let ResolvedKnnScriptHits::Scored { docs, .. } = resolved {
        let start = docs.partition_point(|&(d, _)| d < base_doc);
        for &(doc_id, s) in &docs[start..] {
            if doc_id >= window_end {
                break;
            }
            let rel = (doc_id - base_doc) as usize;
            if surviving.is_set(rel) {
                final_mask.set(rel);
                if needs_score {
                    out_scores.0[rel] += s;
                }
            }
        }
    }
    *out_mask = final_mask;
    Ok(())
}

fn eval_sltr_window(
    q: &crate::sltr::SltrQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    // Every live document matches, whatever its features say.
    let mut surviving = SelectionMask::new_empty();
    eval_query_window(
        &Query::MatchAll(crate::dsl::MatchAllQuery::default()),
        base_doc,
        active_mask,
        false,
        &mut surviving,
        &mut ScoreBuffer::new(),
        ctx,
    )?;
    if needs_score && !surviving.is_empty() {
        let count = q.model.features.len();
        // Unmatched features stay NaN so tree models can follow their `missing` branch
        // while linear/RankLib models and `missing_as_zero` replace NaN with 0.0.
        let mut values = vec![f32::NAN; MICRO_BATCH_DOCS * count];
        for (at, feature) in q.model.features.iter().enumerate() {
            if let Some(query) = &feature.query {
                let mut matched = SelectionMask::new_empty();
                let mut scores = ScoreBuffer::new();
                eval_query_window(
                    query,
                    base_doc,
                    &surviving,
                    true,
                    &mut matched,
                    &mut scores,
                    ctx,
                )?;
                let factor = if feature.is_script { 1.0 } else { q.boost };
                matched.for_each_active(|rel| {
                    values[usize::from(rel) * count + at] = scores.0[usize::from(rel)] * factor;
                });
            } else if let Some(expr) = &feature.derived {
                surviving.for_each_active(|rel| {
                    let row = usize::from(rel) * count;
                    values[row + at] = expr.eval(&values[row..row + at]);
                });
            }
        }
        surviving.for_each_active(|rel| {
            let row = usize::from(rel) * count;
            out_scores.0[usize::from(rel)] += q.model.ranker.score(&values[row..row + count]);
        });
    }
    *out_mask = surviving;
    Ok(())
}

fn eval_script_score_window(
    q: &crate::dsl::ScriptScoreQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    let mut base_scores = ScoreBuffer::new();
    let mut surviving = SelectionMask::new_empty();
    eval_query_window(
        &q.query,
        base_doc,
        active_mask,
        true,
        &mut surviving,
        &mut base_scores,
        ctx,
    )?;
    if surviving.is_empty() {
        return Ok(());
    }

    if q.script.lang.eq_ignore_ascii_case("knn") && q.script.source.trim() == "knn_score" {
        return eval_knn_score_script_window(
            q,
            base_doc,
            &surviving,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        );
    }

    let mut cached = take_script(&q.script, quorix_painless::ScriptContext::Score, ctx)?;
    let compiled = &mut cached.compiled;
    let mut bridge = crate::script_exec::SegmentDocValuesBridge::new(
        ctx.segment,
        ctx.sec,
        compiled.referenced_fields(),
    );

    let mut final_mask = SelectionMask::new_empty();
    let mut script_err: Option<QuorixError> = None;
    surviving.for_each_active(|rel| {
        if script_err.is_some() {
            return;
        }
        let idx = rel as usize;
        let doc_id = base_doc + u32::from(rel);
        if !bridge.load_doc(doc_id) {
            return;
        }
        match compiled.eval_score_on_bridge(&bridge, ctx.sec, base_scores.0[idx], false) {
            Ok(raw_score) => {
                let s = (raw_score as f32) * q.boost;
                if q.min_score.is_none_or(|min_s| s >= min_s) {
                    final_mask.set(idx);
                    if needs_score {
                        out_scores.0[idx] += s;
                    }
                }
            }
            Err(e) => script_err = Some(e),
        }
    });
    if let Some(err) = script_err {
        return Err(err);
    }
    *out_mask = final_mask;
    keep_script(cached, ctx);
    Ok(())
}

#[inline]
fn is_numeric_field_type(field_type: &str) -> bool {
    matches!(
        field_type,
        "long"
            | "integer"
            | "short"
            | "byte"
            | "float"
            | "double"
            | "half_float"
            | "scaled_float"
            | "unsigned_long"
            | "token_count"
    )
}

/// The hidden `<join field>#<parent relation>` fields score by BM25 like text, not by constant.
fn is_join_link_field(field: &str) -> bool {
    field.contains('#')
}

#[inline]
pub(crate) fn is_constant_score_field_type(field_type: &str) -> bool {
    matches!(
        field_type,
        "keyword"
            | "constant_keyword"
            | "ip"
            | "long"
            | "integer"
            | "short"
            | "byte"
            | "unsigned_long"
            | "double"
            | "float"
            | "half_float"
            | "scaled_float"
            | "date"
            | "date_nanos"
            | "token_count"
            | "wildcard"
            | "flat_object"
            | "match_only_text"
    )
}

/// Field types that answer no prefix, wildcard, regexp or fuzzy query: only string fields do.
#[inline]
pub(crate) fn rejects_term_pattern_queries(field_type: &str) -> bool {
    is_numeric_field_type(field_type)
        || matches!(field_type, "date" | "date_nanos" | "ip" | "boolean")
}

fn qs_field_type<'a>(
    field: &str,
    segments: &[&'a dyn SegmentReader],
    sec: &SecurityContext,
) -> Option<(&'a str, Option<String>)> {
    for seg in segments {
        if let Some(fid) = seg.field_id_by_name(field, sec)
            && let Some(fi) = seg.field_info(fid, sec)
        {
            return Some((fi.field_type.as_str(), seg.date_format(fid, sec)));
        }
    }
    None
}

fn qs_range_bound_valid(bound: &RangeBound, field_type: &str, date_format: Option<&str>) -> bool {
    let raw = match bound {
        RangeBound::Unbounded => return true,
        RangeBound::Included(v) | RangeBound::Excluded(v) => v,
    };
    if matches!(field_type, "geo_point" | "geo_shape") {
        return false;
    }
    let s = match raw {
        crate::dsl::RangeValue::Keyword(s) => s.as_str(),
        _ => return field_type != "ip",
    };
    match field_type {
        "date" | "date_nanos" => match date_format {
            Some(fmt) => quorix_index::parse_date_with_format(s, fmt).is_some(),
            None => {
                quorix_index::parse_explicit_date_str(s).is_some()
                    || quorix_index::parse_explicit_date_epoch_millis(s).is_some()
            }
        },
        "ip" => s.parse::<std::net::IpAddr>().is_ok(),
        "boolean" => matches!(s, "true" | "false"),
        "integer" | "long" | "short" | "byte" | "float" | "double" | "half_float"
        | "scaled_float" => crate::float_lit::parse_java_f64(s).is_ok(),
        _ => true,
    }
}

/// Replaces `query_string`-lowered wildcards/prefixes on non-pattern fields and unparsable range
/// bounds on typed fields with `MatchNone`, matching OpenSearch's lenient `query_string` behavior.
fn sanitize_query_string_lowered(
    query: Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> Query {
    match query {
        Query::Wildcard(ref w) => {
            if w.field == "_id" {
                return Query::MatchNone(crate::dsl::MatchNoneQuery {});
            }
            if let Some((ft, _)) = qs_field_type(&w.field, segments, sec)
                && !matches!(
                    ft,
                    "text"
                        | "keyword"
                        | "match_only_text"
                        | "wildcard"
                        | "constant_keyword"
                        | "flat_object"
                        | "derived"
                )
            {
                return Query::MatchNone(crate::dsl::MatchNoneQuery {});
            }
            query
        }
        Query::Prefix(ref p) => {
            if p.field == "_id" {
                return Query::MatchNone(crate::dsl::MatchNoneQuery {});
            }
            if let Some((ft, _)) = qs_field_type(&p.field, segments, sec)
                && !matches!(
                    ft,
                    "text"
                        | "keyword"
                        | "match_only_text"
                        | "wildcard"
                        | "constant_keyword"
                        | "flat_object"
                        | "derived"
                )
            {
                return Query::MatchNone(crate::dsl::MatchNoneQuery {});
            }
            query
        }
        Query::Regexp(ref r) if matches!(r.field.as_str(), "_id" | "_index") => {
            Query::MatchNone(crate::dsl::MatchNoneQuery {})
        }
        Query::Fuzzy(ref f) if matches!(f.field.as_str(), "_id" | "_index") => {
            Query::MatchNone(crate::dsl::MatchNoneQuery {})
        }
        Query::Range(ref r) => {
            if let Some((ft, df)) = qs_field_type(&r.field, segments, sec)
                && (!qs_range_bound_valid(&r.lower, ft, df.as_deref())
                    || !qs_range_bound_valid(&r.upper, ft, df.as_deref()))
            {
                return Query::MatchNone(crate::dsl::MatchNoneQuery {});
            }
            query
        }
        Query::Bool(mut b) => {
            b.must = b
                .must
                .into_iter()
                .map(|c| sanitize_query_string_lowered(c, segments, sec))
                .collect();
            b.filter = b
                .filter
                .into_iter()
                .map(|c| sanitize_query_string_lowered(c, segments, sec))
                .collect();
            b.should = b
                .should
                .into_iter()
                .map(|c| sanitize_query_string_lowered(c, segments, sec))
                .collect();
            b.must_not = b
                .must_not
                .into_iter()
                .map(|c| sanitize_query_string_lowered(c, segments, sec))
                .collect();
            Query::Bool(b)
        }
        Query::DisMax(mut d) => {
            d.queries = d
                .queries
                .into_iter()
                .map(|c| sanitize_query_string_lowered(c, segments, sec))
                .collect();
            Query::DisMax(d)
        }
        Query::ConstantScore(mut c) => {
            *c.filter = sanitize_query_string_lowered(*c.filter, segments, sec);
            Query::ConstantScore(c)
        }
        Query::Boosting(mut b) => {
            *b.positive = sanitize_query_string_lowered(*b.positive, segments, sec);
            *b.negative = sanitize_query_string_lowered(*b.negative, segments, sec);
            Query::Boosting(b)
        }
        Query::Nested(mut n) => {
            *n.query = sanitize_query_string_lowered(*n.query, segments, sec);
            Query::Nested(n)
        }
        other => other,
    }
}

pub(crate) fn term_pattern_type_error(kind: &str, field: &str, field_type: &str) -> QuorixError {
    // `_seq_no` is read like a `long` and `_routing` is stored under an internal name.
    let (field, field_type) = match field {
        "_seq_no" => ("_seq_no", "_seq_no"),
        "_quorix_routing" => ("_routing", "_routing"),
        _ => (field, field_type),
    };
    QuorixError::QueryShard {
        reason: format!(
            "Can only use {kind} queries on keyword and text fields - not on [{field}] which is of type [{field_type}]"
        ),
        cause: None,
    }
}

/// Integral value of a `term` literal on an integer field: `6.0` and `"6.0"` name `6`, a literal
/// with a decimal part names no value.
fn integral_literal(value: &TermValue) -> Option<i128> {
    fn from_f64(v: f64) -> Option<i128> {
        (v.is_finite() && v.fract() == 0.0 && v.abs() < 1.0e38).then_some(v as i128)
    }
    match value {
        TermValue::Int(v) => Some(i128::from(*v)),
        TermValue::Uint(v) => Some(i128::from(*v)),
        TermValue::Float(v) => from_f64(*v),
        TermValue::String(s) => {
            let s = s.trim();
            s.parse::<i128>().ok().or_else(|| {
                // A fraction that a double can show names no value; beyond a double's reach the
                // decimal text is cut off exactly.
                let as_double = s.parse::<f64>().ok()?;
                if !as_double.is_finite() || as_double.fract() != 0.0 {
                    return None;
                }
                quorix_common::decimal::truncated_decimal(s)
                    .map(|(value, _)| value)
                    .or_else(|| from_f64(as_double))
            })
        }
        TermValue::Bool(_) => None,
    }
}

fn eval_term_window(
    q: &TermQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    if let Some(rp) = ctx.resolved_plan
        && let Some(entry) = rp.term_nodes.get(&std::ptr::from_ref(q).addr())
        && let Some(ref postings) = entry.postings
    {
        let Some(ref resolved_term) = entry.resolved else {
            return Ok(());
        };
        let is_const_score = entry.is_const_score;
        let cache_eligible = is_const_score || !needs_score;
        if cache_eligible {
            if let Some(bitset) = ctx.scratch.filter_memo.term_lookup(&q.field, &q.value) {
                *out_mask = slice_cached_bitset(bitset, base_doc, active_mask);
                if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
                    out_scores.add_assign_const_masked(out_mask, q.boost);
                }
                return Ok(());
            }
            let term_str = q.value.as_term_string();
            let key = TermFilterCacheKey {
                field: q.field.clone(),
                term: term_str.as_ref().to_owned(),
            };
            if let Some(bitset) = ctx
                .shared_term_bitsets
                .and_then(|m| m.get(&key))
                .or_else(|| ctx.term_bitsets.get(&key))
            {
                ctx.scratch
                    .filter_memo
                    .term_insert(&q.field, &q.value, bitset);
                *out_mask = slice_cached_bitset(bitset, base_doc, active_mask);
                if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
                    out_scores.add_assign_const_masked(out_mask, q.boost);
                }
                return Ok(());
            }
            if let Some(cached) =
                segment_filter_cache_get(ctx.segment, FilterCacheKey::Term(key.clone()), ctx.sec)
            {
                ctx.scratch
                    .filter_memo
                    .term_insert(&q.field, &q.value, &cached);
                ctx.term_bitsets.insert(key, Arc::clone(&cached));
                *out_mask = slice_cached_bitset(&cached, base_doc, active_mask);
                if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
                    out_scores.add_assign_const_masked(out_mask, q.boost);
                }
                return Ok(());
            }
            let bitset = Arc::new(term_postings_bitset(
                postings,
                &resolved_term.meta,
                ctx.max_doc,
            )?);
            segment_filter_cache_insert(
                ctx.segment,
                FilterCacheKey::Term(key.clone()),
                Arc::clone(&bitset),
                ctx.sec,
            );
            ctx.scratch
                .filter_memo
                .term_insert(&q.field, &q.value, &bitset);
            ctx.term_bitsets.insert(key, Arc::clone(&bitset));
            *out_mask = slice_cached_bitset(&bitset, base_doc, active_mask);
            if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
                out_scores.add_assign_const_masked(out_mask, q.boost);
            }
            return Ok(());
        }
        let fallback_scorer;
        let scorer = if !needs_score {
            None
        } else if let Some(s) = entry.scorer.as_ref() {
            Some(s)
        } else {
            fallback_scorer = term_scorer(q, ctx.term_stat_cache, ctx.bm25)?;
            Some(&fallback_scorer)
        };
        let norms = if needs_score { entry.norms } else { None };
        eval_resolved_posting_term_window(
            postings,
            resolved_term,
            ctx.max_doc,
            base_doc,
            active_mask,
            scorer,
            norms,
            None,
            out_mask,
            out_scores,
            ctx.stats,
            ctx.scratch,
        )?;
        return Ok(());
    }
    if let Some((fid, target)) = ctx.scratch.filter_memo.float_lookup(&q.field, &q.value) {
        return eval_float_family_term_window(
            fid,
            target,
            q.boost,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        );
    }
    let Some(fid) = ctx.segment.field_id_by_name(&q.field, ctx.sec) else {
        return Ok(());
    };
    let term_str = q.value.as_term_string();
    let field_type = ctx
        .segment
        .field_info(fid, ctx.sec)
        .map(|fi| fi.field_type.as_str())
        .unwrap_or("");
    if matches!(field_type, "date" | "date_nanos") {
        let mapped_format = ctx.segment.date_format(fid, ctx.sec);
        let valid_date = match (&q.value, mapped_format.as_deref()) {
            (TermValue::Int(_) | TermValue::Uint(_), _) => true,
            (TermValue::String(s), Some(format)) => {
                quorix_index::parse_date_with_format(s, format).is_some()
            }
            (TermValue::String(s), None) => {
                quorix_index::parse_explicit_date_str(s).is_some()
                    || quorix_index::parse_explicit_date_epoch_millis(s).is_some()
            }
            (TermValue::Float(_) | TermValue::Bool(_), _) => false,
        };
        if !valid_date {
            let format = mapped_format
                .as_deref()
                .unwrap_or("strict_date_optional_time||epoch_millis");
            return Err(QuorixError::query_creation_failed(
                QuorixError::date_parse_failed(
                    &term_str,
                    format,
                    &quorix_index::date_text_failure(&term_str, format),
                ),
            ));
        }
    }
    if let Some(family) = crate::float_lit::FloatFamily::from_field_type(field_type) {
        let target = crate::float_lit::term_target(family, &q.value)?;
        ctx.scratch
            .filter_memo
            .float_insert(&q.field, &q.value, fid, target);
        return eval_float_family_term_window(
            fid,
            target,
            q.boost,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        );
    }
    let is_const_score = q.doc_freq.is_none()
        && is_constant_score_field_type(field_type)
        && !is_join_link_field(&q.field);

    // CIDR subnet matching for `term` queries on `ip` fields (e.g. `10.0.0.0/8`).
    if field_type == "ip"
        && term_str.contains('/')
        && let Ok(ip_range) = quorix_index::IpRange::parse_cidr(&term_str)
    {
        if let Some(nd) = ctx.segment.bkd_nd(fid, ctx.sec)
            && nd.key_kind() == quorix_index::BkdNdKeyKind::Ip
        {
            eval_ip_bkd_bounds_window(
                &nd,
                u128::from_be_bytes(ip_range.min),
                u128::from_be_bytes(ip_range.max),
                base_doc,
                active_mask,
                out_mask,
                ctx.stats,
            )?;
            if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
                out_scores.add_assign_const_masked(out_mask, q.boost);
            }
            return Ok(());
        }
        if let (Some(dict), Some(postings)) = (
            ctx.segment.term_dict(fid, ctx.sec),
            ctx.segment.postings(fid, ctx.sec),
        ) {
            let mut remaining = *active_mask;
            let mut iter = dict.iter_all();
            while let Some((term_bytes, meta)) = iter.next_ref()? {
                if remaining.is_empty() {
                    break;
                }
                if let Ok(s) = std::str::from_utf8(term_bytes)
                    && let Ok(addr) = s.parse::<std::net::IpAddr>()
                    && ip_range.contains_addr(addr)
                {
                    let mut sub_mask = SelectionMask::new_empty();
                    let mut dummy = ScoreBuffer::new();
                    eval_posting_term_window(
                        &postings,
                        &meta,
                        ctx.max_doc,
                        base_doc,
                        &remaining,
                        None,
                        None,
                        &mut sub_mask,
                        &mut dummy,
                        ctx.stats,
                    )?;
                    out_mask.or_assign(&sub_mask);
                    remaining.and_not_assign(&sub_mask);
                }
            }
            if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
                out_scores.add_assign_const_masked(out_mask, q.boost);
            }
            return Ok(());
        }
        if let Some(dv) = ctx.segment.doc_values(fid, ctx.sec)
            && dv.raw_column_kind() == ColumnKind::SortedKeyword
        {
            dv.for_each_batch_1024_ordinals(base_doc, active_mask.as_words(), |doc_id, ord| {
                if let Ok(Some(bytes)) = dv.get_term_owned(ord)
                    && let Ok(s) = std::str::from_utf8(&bytes)
                    && let Ok(addr) = s.parse::<std::net::IpAddr>()
                    && ip_range.contains_addr(addr)
                {
                    out_mask.set((doc_id - base_doc) as usize);
                }
            })?;
            if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
                out_scores.add_assign_const_masked(out_mask, q.boost);
            }
            return Ok(());
        }
    }

    let cache_eligible = is_const_score || !needs_score;
    let cache_key = cache_eligible.then(|| TermFilterCacheKey {
        field: q.field.clone(),
        term: term_str.as_ref().to_owned(),
    });
    if let Some(key) = &cache_key {
        if let Some(bitset) = ctx.scratch.filter_memo.term_lookup(&q.field, &q.value) {
            *out_mask = slice_cached_bitset(bitset, base_doc, active_mask);
            if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
                out_scores.add_assign_const_masked(out_mask, q.boost);
            }
            return Ok(());
        }
        if let Some(bitset) = ctx
            .shared_term_bitsets
            .and_then(|m| m.get(key))
            .or_else(|| ctx.term_bitsets.get(key))
        {
            ctx.scratch
                .filter_memo
                .term_insert(&q.field, &q.value, bitset);
            *out_mask = slice_cached_bitset(bitset, base_doc, active_mask);
            if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
                out_scores.add_assign_const_masked(out_mask, q.boost);
            }
            return Ok(());
        }
        if let Some(cached) =
            segment_filter_cache_get(ctx.segment, FilterCacheKey::Term(key.clone()), ctx.sec)
        {
            ctx.scratch
                .filter_memo
                .term_insert(&q.field, &q.value, &cached);
            ctx.term_bitsets.insert(key.clone(), Arc::clone(&cached));
            *out_mask = slice_cached_bitset(&cached, base_doc, active_mask);
            if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
                out_scores.add_assign_const_masked(out_mask, q.boost);
            }
            return Ok(());
        }
    }

    // Primary path: inverted index (TERM_DICT_FST + POSTINGS / DENSE_BITSET).
    if let (Some(dict), Some(postings)) = (
        ctx.segment.term_dict(fid, ctx.sec),
        ctx.segment.postings(fid, ctx.sec),
    ) {
        if let Some(meta) = dict.seek_exact(term_str.as_bytes())? {
            if let Some(key) = cache_key {
                // Evaluate the full-segment term bitset once per segment and slice it per
                // 1024-doc window; filter terms are never re-seeked per window.
                let bitset = Arc::new(term_postings_bitset(&postings, &meta, ctx.max_doc)?);
                segment_filter_cache_insert(
                    ctx.segment,
                    FilterCacheKey::Term(key.clone()),
                    Arc::clone(&bitset),
                    ctx.sec,
                );
                ctx.scratch
                    .filter_memo
                    .term_insert(&q.field, &q.value, &bitset);
                ctx.term_bitsets.insert(key, Arc::clone(&bitset));
                *out_mask = slice_cached_bitset(&bitset, base_doc, active_mask);
                if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
                    out_scores.add_assign_const_masked(out_mask, q.boost);
                }
                return Ok(());
            }
            if is_const_score {
                // OpenSearch 3.10.1 / Lucene 10 executes `term` queries on non-text fields
                // (`keyword`, `boolean`, `ip`, numeric, `date`) as `ConstantScore(boost)`.
                eval_posting_term_window(
                    &postings,
                    &meta,
                    ctx.max_doc,
                    base_doc,
                    active_mask,
                    None,
                    None,
                    out_mask,
                    out_scores,
                    ctx.stats,
                )?;
                if needs_score && q.boost != 0.0 {
                    out_scores.add_assign_const_masked(out_mask, q.boost);
                }
                return Ok(());
            }
            let scorer = if needs_score {
                Some(make_bm25_scorer(
                    &q.field,
                    term_str.as_bytes(),
                    q.boost,
                    ctx,
                )?)
            } else {
                None
            };
            let norms = if needs_score {
                ctx.segment.norms(fid, ctx.sec)
            } else {
                None
            };
            eval_posting_term_window(
                &postings,
                &meta,
                ctx.max_doc,
                base_doc,
                active_mask,
                scorer.as_ref(),
                norms,
                out_mask,
                out_scores,
                ctx.stats,
            )?;
            return Ok(());
        }
        return Ok(());
    }

    // Fallback 1: 1D BKD exact lookup (cached bitset when selective) or Doc Values SIMD scan for
    // numeric/date values. Never re-decode non-selective BKD leaves once per 1024-doc window.
    if let Some(bkd) = ctx.segment.bkd_tree(fid, ctx.sec) {
        let maybe_bkd_q = term_value_to_bkd_exact(&q.value, bkd.key_kind());
        if let Some(bkd_q) = maybe_bkd_q {
            if let Some(key) = &cache_key
                && ctx.match_cache.empty_numeric_terms.contains(key)
            {
                return Ok(());
            }
            if !ctx.match_cache.range_columns.contains_key(&fid)
                && let Some(dv) = ctx.segment.doc_values(fid, ctx.sec)
            {
                ctx.match_cache.range_columns.insert(fid, dv);
            }
            let dv_matches_numeric = ctx.match_cache.range_columns.get(&fid).is_some_and(|dv| {
                matches!(
                    (dv.raw_column_kind(), bkd.key_kind()),
                    (ColumnKind::NumericI64, quorix_index::BkdKeyKind::I64)
                        | (ColumnKind::DateMillis, quorix_index::BkdKeyKind::DateMillis)
                        | (ColumnKind::NumericU64, quorix_index::BkdKeyKind::U64)
                )
            });
            let skip_cache = cache_key
                .as_ref()
                .is_some_and(|k| ctx.match_cache.wide_numeric_terms.contains(k));
            if cache_eligible
                && !skip_cache
                && let Some(key) = &cache_key
            {
                let cache_it = if !dv_matches_numeric {
                    true
                } else if let Some(total) = bkd.point_count_shortcut() {
                    let matched = bkd.count_range(&bkd_q)?;
                    if matched == 0 {
                        ctx.match_cache.empty_numeric_terms.insert(key.clone());
                        return Ok(());
                    }
                    matched.saturating_mul(16) <= total
                } else {
                    false
                };
                if cache_it {
                    let mut bitset = FixedBitset::new_empty(ctx.max_doc);
                    let bkd_stats = bkd.intersect_range_bitset(&bkd_q, &mut bitset)?;
                    ctx.stats.bkd_cells_visited = ctx
                        .stats
                        .bkd_cells_visited
                        .saturating_add(bkd_stats.leaves_visited);
                    let bitset = Arc::new(bitset);
                    segment_filter_cache_insert(
                        ctx.segment,
                        FilterCacheKey::Term(key.clone()),
                        Arc::clone(&bitset),
                        ctx.sec,
                    );
                    ctx.scratch
                        .filter_memo
                        .term_insert(&q.field, &q.value, &bitset);
                    ctx.term_bitsets.insert(key.clone(), Arc::clone(&bitset));
                    *out_mask = slice_cached_bitset(&bitset, base_doc, active_mask);
                    if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
                        out_scores.add_assign_const_masked(out_mask, q.boost);
                    }
                    return Ok(());
                }
                ctx.match_cache.wide_numeric_terms.insert(key.clone());
            }
            if dv_matches_numeric
                && let Some(dv) = ctx.match_cache.range_columns.get(&fid)
                && let Some((lo, hi)) = bkd_q.to_inclusive_u64()
                && lo == hi
            {
                let mut win = [0_u64; MICRO_BATCH_WORDS];
                match bkd.key_kind() {
                    quorix_index::BkdKeyKind::I64 | quorix_index::BkdKeyKind::DateMillis => {
                        let t = (lo ^ (1_u64 << 63)) as i64;
                        dv.eval_range_1024_i64(
                            base_doc,
                            active_mask.as_words(),
                            Some(t),
                            Some(t),
                            true,
                            true,
                            &mut win,
                        )?;
                    }
                    quorix_index::BkdKeyKind::U64 => {
                        dv.eval_range_1024_u64(
                            base_doc,
                            active_mask.as_words(),
                            Some(lo),
                            Some(lo),
                            true,
                            true,
                            &mut win,
                        )?;
                    }
                    quorix_index::BkdKeyKind::F64 => unreachable!(),
                }
                *out_mask = SelectionMask::from_words(win);
                if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
                    out_scores.add_assign_const_masked(out_mask, q.boost);
                }
                return Ok(());
            }
            let mut win = [0_u64; MICRO_BATCH_WORDS];
            let bkd_stats = bkd.intersect_range_window_1024(&bkd_q, base_doc, &mut win)?;
            ctx.stats.bkd_cells_visited = ctx
                .stats
                .bkd_cells_visited
                .saturating_add(bkd_stats.leaves_visited);
            let mut mask = SelectionMask::from_words(win);
            mask.and_assign(active_mask);
            *out_mask = mask;
            if needs_score && q.boost != 0.0 {
                out_scores.add_assign_const_masked(out_mask, q.boost);
            }
            return Ok(());
        }
    }

    // Fallback 1b: ND BKD exact lookup for `ip` fields without inverted terms.
    if field_type == "ip"
        && let Some(nd) = ctx.segment.bkd_nd(fid, ctx.sec)
        && nd.key_kind() == quorix_index::BkdNdKeyKind::Ip
    {
        if let Ok(addr) = term_str.parse::<std::net::IpAddr>() {
            let key = u128::from_be_bytes(quorix_index::encode_ip_key(addr));
            eval_ip_bkd_bounds_window(&nd, key, key, base_doc, active_mask, out_mask, ctx.stats)?;
            if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
                out_scores.add_assign_const_masked(out_mask, q.boost);
            }
        }
        return Ok(());
    }

    // Fallback 2: Doc Values exact lookup for numeric/date/bool/sorted_keyword.
    if let Some(dv) = ctx.segment.doc_values(fid, ctx.sec) {
        eval_doc_values_term_window(&dv, &q.value, base_doc, active_mask, out_mask)?;
        if needs_score && q.boost != 0.0 {
            out_scores.add_assign_const_masked(out_mask, q.boost);
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn collect_posting_term_tfs_window(
    postings: &ScopedPostings<'_>,
    meta: &TermMeta,
    max_doc: u32,
    base_doc: u32,
    active_mask: &SelectionMask,
    out_mask: &mut SelectionMask,
    out_tfs: &mut [u32; MICRO_BATCH_DOCS],
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    let posting_meta = meta.to_term_posting_meta();
    if meta.container_mode == CONTAINER_MODE_DENSE_BITSET {
        let mut out_words = [0_u64; MICRO_BATCH_WORDS];
        let matched = postings.extract_dense_window_tfs_1024(
            posting_meta,
            base_doc,
            active_mask.as_words(),
            &mut out_words,
            out_tfs,
        )?;
        stats.visited_postings = stats.visited_postings.saturating_add(u64::from(matched));
        *out_mask = SelectionMask::from_words(out_words);
        return Ok(());
    }

    let window_end = base_doc
        .saturating_add(MICRO_BATCH_DOCS as u32)
        .min(max_doc);
    let mut cursor = postings.open_cursor(posting_meta)?;
    let mut doc = cursor.advance(base_doc);
    let mut visited = 0_u64;
    while doc < window_end && doc != NO_MORE_DOCS {
        visited = visited.saturating_add(1);
        let rel = (doc - base_doc) as usize;
        if active_mask.is_set(rel) {
            out_mask.set(rel);
            out_tfs[rel] = cursor.freq().max(1);
        }
        doc = cursor.next_doc();
    }
    if let Some(err) = cursor.error() {
        return Err(err.clone().into());
    }
    stats.visited_postings = stats.visited_postings.saturating_add(visited);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_posting_term_window<'seg>(
    postings: &ScopedPostings<'seg>,
    meta: &TermMeta,
    max_doc: u32,
    base_doc: u32,
    active_mask: &SelectionMask,
    scorer: Option<&Bm25Scorer>,
    segment_norms: Option<&[u8]>,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    eval_posting_term_window_cached(
        postings,
        meta,
        max_doc,
        base_doc,
        active_mask,
        scorer,
        segment_norms,
        None,
        out_mask,
        out_scores,
        stats,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_posting_term_window_cached<'seg>(
    postings: &ScopedPostings<'seg>,
    meta: &TermMeta,
    max_doc: u32,
    base_doc: u32,
    active_mask: &SelectionMask,
    scorer: Option<&Bm25Scorer>,
    segment_norms: Option<&[u8]>,
    cursor_slot: Option<&mut Option<PersistentPostingCursor<'seg>>>,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    let posting_meta = meta.to_term_posting_meta();

    if meta.container_mode == CONTAINER_MODE_DENSE_BITSET {
        let mut out_words = [0_u64; MICRO_BATCH_WORDS];
        if let Some(bm25) = scorer {
            let mut tfs = [0_u32; MICRO_BATCH_DOCS];
            let matched = postings.extract_dense_window_tfs_1024(
                posting_meta,
                base_doc,
                active_mask.as_words(),
                &mut out_words,
                &mut tfs,
            )?;
            stats.visited_postings = stats.visited_postings.saturating_add(u64::from(matched));
            *out_mask = SelectionMask::from_words(out_words);
            if matched > 0 {
                score_dense_tfs_window(bm25, segment_norms, base_doc, out_mask, &tfs, out_scores);
            }
        } else {
            let mut mask = *active_mask;
            let matched = postings.intersect_dense_window_1024(
                posting_meta,
                base_doc,
                mask.as_words_mut(),
            )?;
            stats.visited_postings = stats.visited_postings.saturating_add(u64::from(matched));
            *out_mask = mask;
        }
        return Ok(());
    }

    let win_end = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);
    let mut active_docs = ActiveDocIds::new();
    let mut active_tfs = [0_u32; MICRO_BATCH_DOCS];
    let mut active_len = 0_usize;
    let dense_enough = u64::from(meta.doc_freq).saturating_mul(16) >= u64::from(max_doc.max(1));

    if let Some(slot) = cursor_slot {
        if slot.is_none() {
            *slot = Some(PersistentPostingCursor::open(postings, *meta)?);
        }
        let persistent = slot.as_mut().expect("initialized above");
        persistent.for_each_in_window(postings, base_doc, win_end, dense_enough, |d, tf| {
            let rel = (d - base_doc) as usize;
            if active_mask.is_set(rel) {
                stats.visited_postings = stats.visited_postings.saturating_add(1);
                out_mask.set(rel);
                if scorer.is_some() {
                    active_docs.0[active_len] = rel as u16;
                    active_tfs[active_len] = tf.max(1);
                    active_len += 1;
                }
            }
        })?;
    } else {
        // Standard SIMD_BP128 / VINT_TAIL posting cursor enumerated in decoded 128-doc blocks,
        // filtered to the current 1024-doc window (O(postings in window) with bulk block decode).
        let mut cursor = postings.open_cursor(posting_meta)?;
        let mut block_docs = [0_u32; BLOCK_LEN];
        let mut block_tfs = [0_u32; BLOCK_LEN];

        let landed = cursor.advance(base_doc);
        if let Some(err) = cursor.error() {
            return Err(err.clone().into());
        }
        if landed != NO_MORE_DOCS && dense_enough {
            loop {
                let n = cursor.decode_live_block(&mut block_docs, &mut block_tfs);
                if n == 0 {
                    break;
                }
                let mut past_window = false;
                for i in 0..n {
                    let d = block_docs[i];
                    if d < base_doc {
                        continue;
                    }
                    if d >= win_end {
                        past_window = true;
                        break;
                    }
                    let rel = (d - base_doc) as usize;
                    if active_mask.is_set(rel) {
                        stats.visited_postings = stats.visited_postings.saturating_add(1);
                        out_mask.set(rel);
                        if scorer.is_some() {
                            active_docs.0[active_len] = rel as u16;
                            active_tfs[active_len] = block_tfs[i].max(1);
                            active_len += 1;
                        }
                    }
                }
                if past_window || block_docs[n - 1] >= win_end {
                    break;
                }
            }
        } else if landed != NO_MORE_DOCS {
            let mut d = landed;
            while d < win_end {
                let rel = (d - base_doc) as usize;
                if active_mask.is_set(rel) {
                    stats.visited_postings = stats.visited_postings.saturating_add(1);
                    out_mask.set(rel);
                    if scorer.is_some() {
                        active_docs.0[active_len] = rel as u16;
                        active_tfs[active_len] = cursor.freq().max(1);
                        active_len += 1;
                    }
                }
                d = cursor.next_doc();
            }
        }
        if let Some(err) = cursor.error() {
            return Err(err.clone().into());
        }
    }

    if let Some(bm25) = scorer
        && active_len > 0
    {
        let window_norms = load_window_norms(segment_norms, base_doc);
        bm25.score_window_1024_masked_accum(
            &active_docs,
            active_len,
            &window_norms,
            &active_tfs[..active_len],
            out_scores,
        );
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_resolved_posting_term_window<'seg>(
    postings: &ScopedPostings<'seg>,
    resolved: &ResolvedTermEntry<'seg>,
    max_doc: u32,
    base_doc: u32,
    active_mask: &SelectionMask,
    scorer: Option<&Bm25Scorer>,
    segment_norms: Option<&[u8]>,
    cursor_slot: Option<&mut Option<PersistentPostingCursor<'seg>>>,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    stats: &mut QueryExecutionStats,
    scratch: &mut WindowScratch,
) -> QuorixResult<()> {
    let meta = &resolved.meta;
    if let Some(ref dense) = resolved.dense {
        let mut out_words = [0_u64; MICRO_BATCH_WORDS];
        if let Some(bm25) = scorer {
            let matched = dense.extract_window_tfs_1024(
                base_doc,
                active_mask.as_words(),
                &mut out_words,
                &mut scratch.tfs,
            )?;
            stats.visited_postings = stats.visited_postings.saturating_add(u64::from(matched));
            *out_mask = SelectionMask::from_words(out_words);
            if matched > 0 {
                score_dense_tfs_window_scratch(
                    bm25,
                    segment_norms,
                    base_doc,
                    out_mask,
                    scratch,
                    out_scores,
                );
            }
        } else {
            let mut mask = *active_mask;
            let matched = dense.intersect_window_1024(base_doc, mask.as_words_mut());
            stats.visited_postings = stats.visited_postings.saturating_add(u64::from(matched));
            *out_mask = mask;
        }
        return Ok(());
    }

    let win_end = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);
    let mut active_len = 0_usize;
    let dense_enough = u64::from(meta.doc_freq).saturating_mul(16) >= u64::from(max_doc.max(1));

    if let Some(slot) = cursor_slot {
        if slot.is_none() {
            *slot = Some(PersistentPostingCursor::open(postings, *meta)?);
        }
        let persistent = slot.as_mut().expect("initialized above");
        persistent.for_each_in_window(postings, base_doc, win_end, dense_enough, |d, tf| {
            let rel = (d - base_doc) as usize;
            if active_mask.is_set(rel) {
                stats.visited_postings = stats.visited_postings.saturating_add(1);
                out_mask.set(rel);
                if scorer.is_some() {
                    scratch.active_docs.0[active_len] = rel as u16;
                    scratch.active_tfs[active_len] = tf.max(1);
                    active_len += 1;
                }
            }
        })?;
    } else {
        let mut cursor = postings.open_cursor(meta.to_term_posting_meta())?;
        let mut block_docs = [0_u32; BLOCK_LEN];
        let mut block_tfs = [0_u32; BLOCK_LEN];

        let landed = cursor.advance(base_doc);
        if let Some(err) = cursor.error() {
            return Err(err.clone().into());
        }
        if landed != NO_MORE_DOCS && dense_enough {
            loop {
                let n = cursor.decode_live_block(&mut block_docs, &mut block_tfs);
                if n == 0 {
                    break;
                }
                let mut past_window = false;
                for i in 0..n {
                    let d = block_docs[i];
                    if d < base_doc {
                        continue;
                    }
                    if d >= win_end {
                        past_window = true;
                        break;
                    }
                    let rel = (d - base_doc) as usize;
                    if active_mask.is_set(rel) {
                        stats.visited_postings = stats.visited_postings.saturating_add(1);
                        out_mask.set(rel);
                        if scorer.is_some() {
                            scratch.active_docs.0[active_len] = rel as u16;
                            scratch.active_tfs[active_len] = block_tfs[i].max(1);
                            active_len += 1;
                        }
                    }
                }
                if past_window || block_docs[n - 1] >= win_end {
                    break;
                }
            }
        } else if landed != NO_MORE_DOCS {
            let mut d = landed;
            while d < win_end {
                let rel = (d - base_doc) as usize;
                if active_mask.is_set(rel) {
                    stats.visited_postings = stats.visited_postings.saturating_add(1);
                    out_mask.set(rel);
                    if scorer.is_some() {
                        scratch.active_docs.0[active_len] = rel as u16;
                        scratch.active_tfs[active_len] = cursor.freq().max(1);
                        active_len += 1;
                    }
                }
                d = cursor.next_doc();
            }
        }
        if let Some(err) = cursor.error() {
            return Err(err.clone().into());
        }
    }

    if let Some(bm25) = scorer
        && active_len > 0
    {
        let window_norms = load_window_norms_ref(
            segment_norms,
            base_doc,
            &mut scratch.norms_tail,
            &mut scratch.norms_tail_dirty,
        );
        bm25.score_window_1024_masked_accum(
            &scratch.active_docs,
            active_len,
            window_norms,
            &scratch.active_tfs[..active_len],
            out_scores,
        );
    }

    Ok(())
}

#[inline]
fn score_dense_tfs_window_scratch(
    bm25: &Bm25Scorer,
    segment_norms: Option<&[u8]>,
    base_doc: u32,
    mask: &SelectionMask,
    scratch: &mut WindowScratch,
    out_scores: &mut ScoreBuffer,
) {
    let active_len = mask.materialize_active(&mut scratch.active_docs);
    for i in 0..active_len {
        let rel = scratch.active_docs.0[i] as usize;
        scratch.active_tfs[i] = scratch.tfs[rel].max(1);
    }
    let window_norms = load_window_norms_ref(
        segment_norms,
        base_doc,
        &mut scratch.norms_tail,
        &mut scratch.norms_tail_dirty,
    );
    bm25.score_window_1024_masked_accum(
        &scratch.active_docs,
        active_len,
        window_norms,
        &scratch.active_tfs[..active_len],
        out_scores,
    );
}

#[inline]
fn load_window_norms_ref<'a>(
    segment_norms: Option<&'a [u8]>,
    base_doc: u32,
    tail_buf: &'a mut [u8; MICRO_BATCH_DOCS],
    tail_dirty: &mut bool,
) -> &'a [u8; MICRO_BATCH_DOCS] {
    if let Some(src) = segment_norms {
        let start = base_doc as usize;
        if let Some(full) = src
            .get(start..start.saturating_add(MICRO_BATCH_DOCS))
            .and_then(|slice| slice.try_into().ok())
        {
            return full;
        }
        if start < src.len() {
            let take = (src.len() - start).min(MICRO_BATCH_DOCS);
            tail_buf[..take].copy_from_slice(&src[start..start + take]);
            if take < MICRO_BATCH_DOCS {
                tail_buf[take..].fill(OMITTED_NORM_BYTE);
            }
            *tail_dirty = true;
            return tail_buf;
        }
    }
    if *tail_dirty {
        tail_buf.fill(OMITTED_NORM_BYTE);
        *tail_dirty = false;
    }
    tail_buf
}

fn load_window_norms(segment_norms: Option<&[u8]>, base_doc: u32) -> [u8; MICRO_BATCH_DOCS] {
    let mut norms = [OMITTED_NORM_BYTE; MICRO_BATCH_DOCS];
    if let Some(src) = segment_norms {
        let start = base_doc as usize;
        if start < src.len() {
            let take = (src.len() - start).min(MICRO_BATCH_DOCS);
            norms[..take].copy_from_slice(&src[start..start + take]);
        }
    }
    norms
}

fn score_dense_tfs_window(
    bm25: &Bm25Scorer,
    segment_norms: Option<&[u8]>,
    base_doc: u32,
    mask: &SelectionMask,
    tfs: &[u32; MICRO_BATCH_DOCS],
    out_scores: &mut ScoreBuffer,
) {
    let mut active_docs = ActiveDocIds::new();
    let active_len = mask.materialize_active(&mut active_docs);
    let mut active_tfs = [0_u32; MICRO_BATCH_DOCS];
    for i in 0..active_len {
        let rel = active_docs.0[i] as usize;
        active_tfs[i] = tfs[rel].max(1);
    }
    let mut tail_buf = [OMITTED_NORM_BYTE; MICRO_BATCH_DOCS];
    let mut tail_dirty = false;
    let window_norms =
        load_window_norms_ref(segment_norms, base_doc, &mut tail_buf, &mut tail_dirty);
    bm25.score_window_1024_masked_accum(
        &active_docs,
        active_len,
        window_norms,
        &active_tfs[..active_len],
        out_scores,
    );
}

fn eval_terms_window(
    q: &TermsQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    if q.values.is_empty() {
        return Ok(());
    }
    let mut remaining = *active_mask;
    for val in &q.values {
        if remaining.is_empty() {
            break;
        }
        let sub = TermQuery {
            doc_freq: None,
            field: q.field.clone(),
            value: val.clone(),
            boost: 1.0,
        };
        let mut sub_mask = SelectionMask::new_empty();
        let mut dummy_scores = ScoreBuffer::new();
        eval_term_window(
            &sub,
            base_doc,
            &remaining,
            false,
            &mut sub_mask,
            &mut dummy_scores,
            ctx,
        )?;
        out_mask.or_assign(&sub_mask);
        remaining.and_not_assign(&sub_mask);
    }
    if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
        out_scores.add_assign_const_masked(out_mask, q.boost);
    }
    Ok(())
}

fn eval_ids_window(
    q: &IdsQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    if q.values.is_empty() {
        return Ok(());
    }
    let win_end = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);
    if let Some(docs) = ctx
        .resolved_plan
        .and_then(|rp| rp.ids_docs.get(&std::ptr::from_ref(q).addr()))
    {
        let start = docs.partition_point(|&d| d < base_doc);
        for &doc_id in &docs[start..] {
            if doc_id >= win_end {
                break;
            }
            let rel = (doc_id - base_doc) as usize;
            if active_mask.is_set(rel) {
                out_mask.set(rel);
            }
        }
    } else {
        let id_index = ctx.segment.id_primary_index(ctx.sec);
        if !id_index.is_present() {
            return Ok(());
        }
        for id in &q.values {
            if let Some(entry) = id_index.lookup(id)
                && entry.doc_id >= base_doc
                && entry.doc_id < win_end
            {
                let rel = (entry.doc_id - base_doc) as usize;
                if active_mask.is_set(rel) {
                    out_mask.set(rel);
                }
            }
        }
    }
    if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
        out_scores.add_assign_const_masked(out_mask, q.boost);
    }
    Ok(())
}

fn eval_exists_single_field_window(
    fid: quorix_common::FieldId,
    base_doc: u32,
    active_mask: &SelectionMask,
    out_mask: &mut SelectionMask,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    // Primary path: DocValues presence bitmap / visitor.
    if let Some(dv) = ctx.segment.doc_values(fid, ctx.sec) {
        eval_doc_values_exists_window(&dv, base_doc, active_mask, out_mask)?;
    } else if let Some(bkd) = ctx.segment.bkd_tree(fid, ctx.sec) {
        // Fallback 1: BKD full-range scan.
        let mut win = [0_u64; MICRO_BATCH_WORDS];
        let bkd_stats =
            bkd.intersect_range_window_1024(&BkdRangeQuery::all(), base_doc, &mut win)?;
        ctx.stats.bkd_cells_visited = ctx
            .stats
            .bkd_cells_visited
            .saturating_add(bkd_stats.leaves_visited);
        let mut mask = SelectionMask::from_words(win);
        mask.and_assign(active_mask);
        *out_mask = mask;
    } else if let Some(nd) = ctx.segment.bkd_nd(fid, ctx.sec) {
        // Fallback: multi-dimensional BKD fields (`geo_shape`, `xy_shape`, `geo_point`, `ip`).
        let mut win = [0_u64; MICRO_BATCH_WORDS];
        nd.intersect_query_window_1024(
            base_doc,
            |_min_b, _max_b| quorix_index::PointRelation::CellInsideQuery,
            |_key| true,
            &mut win,
        )?;
        let mut mask = SelectionMask::from_words(win);
        mask.and_assign(active_mask);
        *out_mask = mask;
    } else if let (Some(dict), Some(postings)) = (
        ctx.segment.term_dict(fid, ctx.sec),
        ctx.segment.postings(fid, ctx.sec),
    ) {
        // Fallback 2: Inverted TermDict union.
        let mut remaining = *active_mask;
        let mut iter = dict.iter_all();
        while let Some((_, meta)) = iter.next_ref()? {
            if remaining.is_empty() {
                break;
            }
            let mut sub_mask = SelectionMask::new_empty();
            let mut dummy = ScoreBuffer::new();
            eval_posting_term_window(
                &postings,
                &meta,
                ctx.max_doc,
                base_doc,
                &remaining,
                None,
                None,
                &mut sub_mask,
                &mut dummy,
                ctx.stats,
            )?;
            out_mask.or_assign(&sub_mask);
            remaining.and_not_assign(&sub_mask);
        }
    } else {
        let mut win = [0_u64; MICRO_BATCH_WORDS];
        if ctx.segment.fill_field_presence_window(
            fid,
            base_doc,
            active_mask.as_words(),
            &mut win,
            ctx.sec,
        )? {
            let mut mask = SelectionMask::from_words(win);
            mask.and_assign(active_mask);
            *out_mask = mask;
        }
    }
    Ok(())
}

fn eval_exists_window(
    q: &ExistsQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    if quorix_index::is_hidden_text_subfield(&q.field) {
        return Ok(());
    }
    if matches!(q.field.as_str(), "_id" | "_index" | "_version") {
        // Every document has these metadata fields.
        *out_mask = *active_mask;
    } else if q.field == "_source" {
        return Err(QuorixError::query_creation_failed(
            QuorixError::IllegalArgument {
                reason: "Field [_source] of type [_source] does not support exists queries"
                    .to_owned(),
            },
        ));
    } else if let Some(fid) = ctx.segment.field_id_by_name(
        // The routing of a document is kept under an internal field name.
        if q.field == "_routing" {
            "_quorix_routing"
        } else {
            &q.field
        },
        ctx.sec,
    ) {
        eval_exists_single_field_window(fid, base_doc, active_mask, out_mask, ctx)?;
    } else if !q.is_leaf && !below_flat_object(ctx, &q.field) {
        // Object field fallback: match any document that has a value in any FLS-visible
        // subfield with prefix `"{field}."`.
        let prefix = format!("{}.", q.field);
        let mut remaining = *active_mask;
        let mut misses = 0_u32;
        for id in 0..4096_u32 {
            if remaining.is_empty() {
                break;
            }
            let fid = quorix_common::FieldId::new(id);
            if let Some(info) = ctx.segment.field_info(fid, ctx.sec) {
                misses = 0;
                if info.name.starts_with(&prefix) {
                    let mut sub_mask = SelectionMask::new_empty();
                    eval_exists_single_field_window(fid, base_doc, &remaining, &mut sub_mask, ctx)?;
                    out_mask.or_assign(&sub_mask);
                    remaining.and_not_assign(&sub_mask);
                }
            } else {
                misses += 1;
                if misses >= 128 {
                    break;
                }
            }
        }
    }

    if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
        out_scores.add_assign_const_masked(out_mask, q.boost);
    }
    Ok(())
}

/// Whether `field` is a path below a `flat_object` field of the segment: only its leaves exist.
fn below_flat_object(ctx: &ExecCtx<'_, '_>, field: &str) -> bool {
    let mut cur = field;
    while let Some((head, _)) = cur.rsplit_once('.') {
        if let Some(fid) = ctx.segment.field_id_by_name(head, ctx.sec)
            && ctx
                .segment
                .field_info(fid, ctx.sec)
                .is_some_and(|info| info.field_type == "flat_object")
        {
            return true;
        }
        cur = head;
    }
    false
}

fn eval_prefix_window(
    q: &PrefixQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    if let Some(rp) = ctx.resolved_plan
        && let Some(cell) = rp.expanded_terms.get(&std::ptr::from_ref(q).addr())
    {
        let resolved = cell.get_or_try_init(|| {
            resolve_prefix_terms(
                q,
                ctx.segment,
                ctx.sec,
                ctx.max_doc,
                ctx.cancel,
                rp.breakers.as_ref(),
            )
        })?;
        return eval_resolved_expanded_terms_window(
            resolved,
            q.boost,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        );
    }
    let Some(fid) = ctx.segment.field_id_by_name(&q.field, ctx.sec) else {
        return Ok(());
    };
    if let Some(fi) = ctx.segment.field_info(fid, ctx.sec)
        && rejects_term_pattern_queries(&fi.field_type)
    {
        return Err(term_pattern_type_error("prefix", &q.field, &fi.field_type));
    }
    let (Some(dict), Some(postings)) = (
        ctx.segment.term_dict(fid, ctx.sec),
        ctx.segment.postings(fid, ctx.sec),
    ) else {
        return Ok(());
    };

    if let Some(tok) = ctx.cancel {
        tok.check()?;
    }
    #[cfg(test)]
    crate::automaton::note_test_dict_walk();
    let mut remaining = *active_mask;
    let mut iter = dict.prefix_iter(q.value.as_bytes());
    let mut visited = 0_usize;
    while let Some((_, meta)) = iter.next_ref()? {
        visited += 1;
        if let Some(tok) = ctx.cancel
            && visited.is_multiple_of(DICT_CANCEL_CHECK_INTERVAL)
        {
            tok.check()?;
        }
        if remaining.is_empty() {
            break;
        }
        let mut sub_mask = SelectionMask::new_empty();
        let mut dummy = ScoreBuffer::new();
        eval_posting_term_window(
            &postings,
            &meta,
            ctx.max_doc,
            base_doc,
            &remaining,
            None,
            None,
            &mut sub_mask,
            &mut dummy,
            ctx.stats,
        )?;
        out_mask.or_assign(&sub_mask);
        remaining.and_not_assign(&sub_mask);
    }

    if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
        out_scores.add_assign_const_masked(out_mask, q.boost);
    }
    Ok(())
}

/// Evaluates `terms_set` requiring per-document matched term count `>= required`, reading
/// `required` from numeric Doc Values (`minimum_should_match_field`) or a script. A term that is
/// listed twice counts twice.
/// Fails closed if `minimum_should_match_field` is restricted by FLS.
fn eval_terms_set_window(
    q: &TermsSetQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    if q.terms.is_empty() {
        return Ok(());
    }
    let Some(fid) = ctx.segment.field_id_by_name(&q.field, ctx.sec) else {
        return Ok(());
    };

    // Load per-document required match counts from numeric Doc Values (if specified).
    let mut required_counts: Option<Vec<i64>> = None;
    let mut has_required_mask = SelectionMask::new_empty();
    if let Some(msm_field) = &q.minimum_should_match_field {
        // Fail closed when FLS blocks access to `minimum_should_match_field`.
        let Some(msm_fid) = ctx.segment.field_id_by_name(msm_field, ctx.sec) else {
            return Ok(());
        };
        let Some(dv) = ctx.segment.doc_values(msm_fid, ctx.sec) else {
            return Ok(());
        };
        let mut req = vec![0_i64; MICRO_BATCH_DOCS];
        match dv.raw_column_kind() {
            ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                dv.for_each_batch_1024_i64(base_doc, &active_mask.0, |doc_id, vals| {
                    if let Some(&v) = vals.first() {
                        let rel = (doc_id - base_doc) as usize;
                        req[rel] = v;
                        has_required_mask.set(rel);
                    }
                })?;
            }
            ColumnKind::NumericU64 => {
                dv.for_each_batch_1024_u64(base_doc, &active_mask.0, |doc_id, vals| {
                    if let Some(&v) = vals.first() {
                        let rel = (doc_id - base_doc) as usize;
                        req[rel] = i64::try_from(v).unwrap_or(i64::MAX);
                        has_required_mask.set(rel);
                    }
                })?;
            }
            ColumnKind::NumericF64 => {
                dv.for_each_batch_1024_f64(base_doc, &active_mask.0, |doc_id, vals| {
                    if let Some(&v) = vals.first() {
                        let rel = (doc_id - base_doc) as usize;
                        req[rel] = if v.is_finite() { v as i64 } else { i64::MAX };
                        has_required_mask.set(rel);
                    }
                })?;
            }
            _ => return Ok(()),
        }
        if has_required_mask.is_empty() {
            return Ok(());
        }
        required_counts = Some(req);
    } else if let Some(script) = &q.minimum_should_match_script {
        let mut cached = take_script(script, quorix_painless::ScriptContext::Score, ctx)?;
        let compiled = &mut cached.compiled;
        let mut bridge = crate::script_exec::SegmentDocValuesBridge::new(
            ctx.segment,
            ctx.sec,
            compiled.referenced_fields(),
        );
        let mut req = vec![0_i64; MICRO_BATCH_DOCS];
        let mut failure = None;
        active_mask.for_each_active(|rel| {
            if failure.is_some() || !bridge.load_doc(base_doc + u32::from(rel)) {
                return;
            }
            match compiled.eval_value_on_bridge(&bridge, ctx.sec, 0.0, None) {
                Ok(value) => {
                    if let Some(count) = value.as_f64() {
                        req[usize::from(rel)] = count as i64;
                        has_required_mask.set(usize::from(rel));
                    }
                }
                Err(err) => failure = Some(err),
            }
        });
        if let Some(err) = failure {
            return Err(err);
        }
        keep_script(cached, ctx);
        if has_required_mask.is_empty() {
            return Ok(());
        }
        required_counts = Some(req);
    }

    let eff_active = if required_counts.is_some() {
        has_required_mask
    } else {
        *active_mask
    };

    let mut match_counts = vec![0_u32; MICRO_BATCH_DOCS];
    let mut acc_scores = ScoreBuffer::new();

    for term in &q.terms {
        let sub = TermQuery {
            doc_freq: None,
            field: q.field.clone(),
            value: TermValue::String(term.clone()),
            boost: q.boost,
        };
        let mut sub_mask = SelectionMask::new_empty();
        let mut sub_scores = ScoreBuffer::new();
        eval_term_window(
            &sub,
            base_doc,
            &eff_active,
            needs_score,
            &mut sub_mask,
            &mut sub_scores,
            ctx,
        )?;
        sub_mask.for_each_active(|rel| {
            let idx = rel as usize;
            match_counts[idx] = match_counts[idx].saturating_add(1);
            if needs_score {
                acc_scores.0[idx] += sub_scores.0[idx];
            }
        });
    }

    let _ = fid;
    eff_active.for_each_active(|rel| {
        let idx = rel as usize;
        let matched = i64::from(match_counts[idx]);
        let required = required_counts.as_ref().map_or(1, |counts| counts[idx]);
        if matched >= required.max(1) {
            out_mask.set(idx);
            if needs_score {
                out_scores.0[idx] += acc_scores.0[idx];
            }
        }
    });
    Ok(())
}

/// Shared multi-term expansion candidate for `wildcard`, `regexp`, and `fuzzy` rewrite modes.
struct ExpandedTermCandidate {
    meta: TermMeta,
    live_df: u32,
    term_boost: f32,
}

#[allow(clippy::too_many_arguments)]
fn eval_resolved_expanded_terms_window(
    resolved: &ResolvedExpandedTerms<'_>,
    const_boost: f32,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    match resolved {
        ResolvedExpandedTerms::Empty => Ok(()),
        ResolvedExpandedTerms::Bitset { bits, .. } => {
            *out_mask = slice_cached_bitset(bits, base_doc, active_mask);
            if needs_score && const_boost != 0.0 && !out_mask.is_empty() {
                out_scores.add_assign_const_masked(out_mask, const_boost);
            }
            Ok(())
        }
        ResolvedExpandedTerms::Postings { postings, metas } => {
            let mut remaining = *active_mask;
            for meta in metas {
                if remaining.is_empty() {
                    break;
                }
                let mut sub_mask = SelectionMask::new_empty();
                let mut dummy = ScoreBuffer::new();
                eval_posting_term_window(
                    postings,
                    meta,
                    ctx.max_doc,
                    base_doc,
                    &remaining,
                    None,
                    None,
                    &mut sub_mask,
                    &mut dummy,
                    ctx.stats,
                )?;
                out_mask.or_assign(&sub_mask);
                remaining.and_not_assign(&sub_mask);
            }
            if needs_score && const_boost != 0.0 && !out_mask.is_empty() {
                out_scores.add_assign_const_masked(out_mask, const_boost);
            }
            Ok(())
        }
        ResolvedExpandedTerms::Scored {
            field,
            rewrite,
            boost,
            postings,
            candidates,
            blended_df,
            ..
        } => eval_scored_candidates_window(
            field,
            postings,
            candidates,
            *rewrite,
            *boost,
            *blended_df,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_scored_candidates_window(
    field: &str,
    postings: &ScopedPostings<'_>,
    candidates: &[ExpandedTermCandidate],
    rewrite: RewriteMode,
    boost: f32,
    blended_df: u64,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    match rewrite {
        RewriteMode::ConstantScore | RewriteMode::ConstantScoreBoolean => {
            let mut remaining = *active_mask;
            for cand in candidates {
                if remaining.is_empty() {
                    break;
                }
                let mut sub_mask = SelectionMask::new_empty();
                let mut dummy = ScoreBuffer::new();
                eval_posting_term_window(
                    postings,
                    &cand.meta,
                    ctx.max_doc,
                    base_doc,
                    &remaining,
                    None,
                    None,
                    &mut sub_mask,
                    &mut dummy,
                    ctx.stats,
                )?;
                out_mask.or_assign(&sub_mask);
                remaining.and_not_assign(&sub_mask);
            }
            if needs_score && boost != 0.0 && !out_mask.is_empty() {
                out_scores.add_assign_const_masked(out_mask, boost);
            }
        }
        RewriteMode::TopTermsBoost(_) => {
            for cand in candidates {
                let mut sub_mask = SelectionMask::new_empty();
                let mut dummy = ScoreBuffer::new();
                eval_posting_term_window(
                    postings,
                    &cand.meta,
                    ctx.max_doc,
                    base_doc,
                    active_mask,
                    None,
                    None,
                    &mut sub_mask,
                    &mut dummy,
                    ctx.stats,
                )?;
                out_mask.or_assign(&sub_mask);
                if needs_score && !sub_mask.is_empty() {
                    let s = boost * cand.term_boost;
                    if s != 0.0 {
                        out_scores.add_assign_const_masked(&sub_mask, s);
                    }
                }
            }
        }
        RewriteMode::ScoringBoolean
        | RewriteMode::TopTerms(_)
        | RewriteMode::TopTermsBlendedFreqs(_) => {
            let field_stats = ctx
                .field_stat_cache
                .get(field)
                .copied()
                .filter(|fs| fs.doc_count > 0)
                .unwrap_or_else(|| {
                    let n = ctx
                        .segment
                        .block_join(ctx.sec)
                        .and_then(|bj| {
                            bj.parent_bitset(0)
                                .map(|pb| u64::from(pb.as_view().count_ones()))
                        })
                        .unwrap_or_else(|| u64::from(ctx.max_doc.max(1)))
                        .max(1);
                    let similarity = ctx
                        .segment
                        .field_id_by_name(field, ctx.sec)
                        .and_then(|fid| ctx.segment.field_info(fid, ctx.sec))
                        .and_then(|info| info.similarity.as_deref().map(str::to_owned))
                        .map(|text| crate::bm25::FieldSimilarity::from_segment_string(&text))
                        .unwrap_or_default();
                    ShardFieldStats::new(n, i64::try_from(n).unwrap_or(i64::MAX))
                        .with_similarity(similarity)
                });
            let norms_buf = needs_score.then(|| {
                let raw = ctx
                    .segment
                    .field_id_by_name(field, ctx.sec)
                    .and_then(|fid| ctx.segment.norms(fid, ctx.sec));
                load_window_norms(raw, base_doc)
            });

            for cand in candidates {
                let scorer = if needs_score {
                    let df = if matches!(rewrite, RewriteMode::TopTermsBlendedFreqs(_)) {
                        blended_df
                    } else {
                        u64::from(cand.live_df.max(1))
                    };
                    let doc_count = field_stats.doc_count.max(df);
                    let eff_field =
                        ShardFieldStats::new(doc_count, field_stats.sum_total_term_freq)
                            .with_similarity(field_stats.similarity)
                            .with_term_total_freq(cand.meta.total_term_freq);
                    let term_stats = TermBm25Stats::new(eff_field, df, boost * cand.term_boost);
                    Some(Bm25Scorer::new(ctx.bm25, term_stats)?)
                } else {
                    None
                };
                let norms_ref = norms_buf.as_ref().map(|arr| arr.as_slice());
                let mut sub_mask = SelectionMask::new_empty();
                let mut sub_scores = ScoreBuffer::new();
                eval_posting_term_window(
                    postings,
                    &cand.meta,
                    ctx.max_doc,
                    base_doc,
                    active_mask,
                    scorer.as_ref(),
                    norms_ref,
                    &mut sub_mask,
                    &mut sub_scores,
                    ctx.stats,
                )?;
                out_mask.or_assign(&sub_mask);
                if needs_score && !sub_mask.is_empty() {
                    sub_mask.for_each_active(|rel| {
                        out_scores.0[rel as usize] += sub_scores.0[rel as usize];
                    });
                }
            }
        }
    }

    Ok(())
}

fn eval_wildcard_window(
    q: &WildcardQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    if let Some(rp) = ctx.resolved_plan
        && let Some(cell) = rp.expanded_terms.get(&std::ptr::from_ref(q).addr())
    {
        let resolved = cell.get_or_try_init(|| {
            resolve_wildcard_terms(
                q,
                ctx.segment,
                ctx.sec,
                ctx.max_doc,
                ctx.cancel,
                rp.breakers.as_ref(),
            )
        })?;
        return eval_resolved_expanded_terms_window(
            resolved,
            q.boost,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        );
    }
    let resolved = resolve_wildcard_terms(q, ctx.segment, ctx.sec, ctx.max_doc, ctx.cancel, None)?;
    eval_resolved_expanded_terms_window(
        &resolved,
        q.boost,
        base_doc,
        active_mask,
        needs_score,
        out_mask,
        out_scores,
        ctx,
    )
}

fn eval_regexp_window(
    q: &RegexpQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    if let Some(rp) = ctx.resolved_plan
        && let Some(cell) = rp.expanded_terms.get(&std::ptr::from_ref(q).addr())
    {
        let resolved = cell.get_or_try_init(|| {
            resolve_regexp_terms(
                q,
                ctx.segment,
                ctx.sec,
                ctx.max_doc,
                ctx.cancel,
                rp.breakers.as_ref(),
            )
        })?;
        return eval_resolved_expanded_terms_window(
            resolved,
            q.boost,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        );
    }
    let resolved = resolve_regexp_terms(q, ctx.segment, ctx.sec, ctx.max_doc, ctx.cancel, None)?;
    eval_resolved_expanded_terms_window(
        &resolved,
        q.boost,
        base_doc,
        active_mask,
        needs_score,
        out_mask,
        out_scores,
        ctx,
    )
}

fn eval_fuzzy_window(
    q: &FuzzyQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    if let Some(rp) = ctx.resolved_plan
        && let Some(cell) = rp.expanded_terms.get(&std::ptr::from_ref(q).addr())
    {
        let resolved = cell.get_or_try_init(|| {
            resolve_fuzzy_terms(
                q,
                ctx.segment,
                ctx.sec,
                ctx.max_doc,
                ctx.cancel,
                rp.breakers.as_ref(),
            )
        })?;
        return eval_resolved_expanded_terms_window(
            resolved,
            q.boost,
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        );
    }
    let resolved = resolve_fuzzy_terms(q, ctx.segment, ctx.sec, ctx.max_doc, ctx.cancel, None)?;
    eval_resolved_expanded_terms_window(
        &resolved,
        q.boost,
        base_doc,
        active_mask,
        needs_score,
        out_mask,
        out_scores,
        ctx,
    )
}

fn eval_range_window(
    q: &RangeQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    if let Some(bitset) = ctx.scratch.filter_memo.range_lookup(q) {
        *out_mask = slice_cached_bitset(bitset, base_doc, active_mask);
        if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
            out_scores.add_assign_const_masked(out_mask, q.boost);
        }
        return Ok(());
    }
    let Some(fid) = ctx.segment.field_id_by_name(&q.field, ctx.sec) else {
        return Ok(());
    };
    if let Some(fi) = ctx.segment.field_info(fid, ctx.sec) {
        // Float family bounds are parsed (and rejected) by `float_lit` with the same message.
        if is_numeric_field_type(&fi.field_type)
            && crate::float_lit::FloatFamily::from_field_type(&fi.field_type).is_none()
        {
            for bound in [&q.lower, &q.upper] {
                if let RangeBound::Included(crate::dsl::RangeValue::Keyword(s))
                | RangeBound::Excluded(crate::dsl::RangeValue::Keyword(s)) = bound
                {
                    return Err(QuorixError::query_creation_failed(
                        QuorixError::IllegalArgument {
                            reason: format!("For input string: \"{s}\""),
                        },
                    ));
                }
            }
        } else if matches!(fi.field_type.as_str(), "date" | "date_nanos") {
            for bound in [&q.lower, &q.upper] {
                if let RangeBound::Included(crate::dsl::RangeValue::Keyword(s))
                | RangeBound::Excluded(crate::dsl::RangeValue::Keyword(s)) = bound
                {
                    let format = ctx.segment.date_format(fid, ctx.sec);
                    let format = format
                        .as_deref()
                        .unwrap_or("strict_date_optional_time||epoch_millis");
                    return Err(QuorixError::query_creation_failed(
                        QuorixError::date_parse_failed(
                            s,
                            format,
                            &quorix_index::date_text_failure(s, format),
                        ),
                    ));
                }
            }
        }
    }

    let key = RangeCacheKey::from_query(q);
    if let Some(bitset) = ctx
        .shared_range_bitsets
        .and_then(|m| m.get(&key))
        .or_else(|| ctx.range_bitsets.get(&key))
    {
        ctx.scratch.filter_memo.range_insert(&key, bitset);
        *out_mask = slice_cached_bitset(bitset, base_doc, active_mask);
        if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
            out_scores.add_assign_const_masked(out_mask, q.boost);
        }
        return Ok(());
    }
    if let Some(cached) =
        segment_filter_cache_get(ctx.segment, FilterCacheKey::Range(key.clone()), ctx.sec)
    {
        ctx.scratch.filter_memo.range_insert(&key, &cached);
        ctx.range_bitsets.insert(key, Arc::clone(&cached));
        *out_mask = slice_cached_bitset(&cached, base_doc, active_mask);
        if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
            out_scores.add_assign_const_masked(out_mask, q.boost);
        }
        return Ok(());
    }

    // Shared with `precompute_range_filter_bitset`: float bounds are normalized and zero bounds
    // use the total order, so the sequential and the parallel path agree on every boundary.
    let (cached_bitset, bkd_leaves) =
        range_filter_bitset(q, fid, ctx.segment, ctx.sec, ctx.max_doc)?;
    ctx.stats.bkd_cells_visited = ctx.stats.bkd_cells_visited.saturating_add(bkd_leaves);

    if let Some(bitset) = cached_bitset {
        let bitset = Arc::new(bitset);
        segment_filter_cache_insert(
            ctx.segment,
            FilterCacheKey::Range(key.clone()),
            Arc::clone(&bitset),
            ctx.sec,
        );
        ctx.scratch.filter_memo.range_insert(&key, &bitset);
        ctx.range_bitsets.insert(key, Arc::clone(&bitset));
        *out_mask = slice_cached_bitset(&bitset, base_doc, active_mask);
    } else if ctx
        .segment
        .field_info(fid, ctx.sec)
        .is_some_and(|fi| fi.field_type == "ip")
    {
        let lo_key = parse_ip_range_bound(&q.lower)?;
        let hi_key = parse_ip_range_bound(&q.upper)?;
        if let Some(nd) = ctx.segment.bkd_nd(fid, ctx.sec)
            && nd.key_kind() == quorix_index::BkdNdKeyKind::Ip
        {
            let eff_lo = match lo_key {
                None => Some(0_u128),
                Some((lo, true)) => Some(u128::from_be_bytes(lo)),
                Some((lo, false)) => u128::from_be_bytes(lo).checked_add(1),
            };
            let eff_hi = match hi_key {
                None => Some(u128::MAX),
                Some((hi, true)) => Some(u128::from_be_bytes(hi)),
                Some((hi, false)) => u128::from_be_bytes(hi).checked_sub(1),
            };
            if let (Some(q_lo), Some(q_hi)) = (eff_lo, eff_hi)
                && q_lo <= q_hi
            {
                eval_ip_bkd_bounds_window(
                    &nd,
                    q_lo,
                    q_hi,
                    base_doc,
                    active_mask,
                    out_mask,
                    ctx.stats,
                )?;
            }
        } else if let (Some(dict), Some(postings)) = (
            ctx.segment.term_dict(fid, ctx.sec),
            ctx.segment.postings(fid, ctx.sec),
        ) {
            eval_ip_term_dict_range_window(
                &dict,
                postings,
                lo_key,
                hi_key,
                ctx.max_doc,
                base_doc,
                active_mask,
                out_mask,
                ctx.stats,
            )?;
        }
    } else if let (Some(dict), Some(postings)) = (
        ctx.segment.term_dict(fid, ctx.sec),
        ctx.segment.postings(fid, ctx.sec),
    ) {
        // Lexicographical keyword TermDict scan (evaluated directly into the active window).
        eval_keyword_term_dict_range_window(
            &dict,
            postings,
            &q.lower,
            &q.upper,
            ctx.max_doc,
            base_doc,
            active_mask,
            out_mask,
            ctx.stats,
        )?;
    }

    if needs_score && q.boost != 0.0 && !out_mask.is_empty() {
        out_scores.add_assign_const_masked(out_mask, q.boost);
    }
    Ok(())
}

#[inline]
fn slice_cached_bitset(
    bitset: &FixedBitset,
    base_doc: u32,
    active_mask: &SelectionMask,
) -> SelectionMask {
    let words = bitset.as_words();
    let start_word = (base_doc >> 6) as usize;
    let mut mask = SelectionMask::new_empty();
    if start_word < words.len() {
        let take = (words.len() - start_word).min(MICRO_BATCH_WORDS);
        mask.0[..take].copy_from_slice(&words[start_word..start_word + take]);
    }
    mask.and_assign(active_mask);
    mask
}

/// Returns `true` when `query` covers at most 50% of the segment's `[min, max]` key domain.
/// Estimate used only when the exact point count is unavailable (deletions or DLS active).
fn bkd_range_is_selective(bkd: &quorix_index::ScopedBkdReader<'_>, query: &BkdRangeQuery) -> bool {
    let (Some(min_packed), Some(max_packed)) = (bkd.min_packed(), bkd.max_packed()) else {
        // Under active DLS the segment-level min/max shortcut is intentionally hidden; prefer
        // the BKD tree since it still yields the tightest candidate set.
        return true;
    };
    let Some((lo, hi)) = query.to_inclusive_u64() else {
        return true;
    };
    let seg_min = u128::from(u64::from_be_bytes(min_packed));
    let seg_max = u128::from(u64::from_be_bytes(max_packed));
    if seg_max < seg_min {
        return true;
    }
    let q_lo = u128::from(lo).max(seg_min);
    let q_hi = u128::from(hi).min(seg_max);
    if q_lo > q_hi {
        return true;
    }
    let domain_width = seg_max - seg_min + 1;
    let overlap_width = q_hi - q_lo + 1;
    overlap_width.saturating_mul(2) <= domain_width
}

fn eval_doc_values_range_full_bitset(
    dv: &ScopedDocValues<'_>,
    q: &RangeQuery,
    max_doc: u32,
    sortable_bounds: Option<(u64, u64)>,
) -> QuorixResult<FixedBitset> {
    let word_count = (max_doc as usize).div_ceil(64);
    let mut words = vec![0_u64; word_count];
    let all_active = SelectionMask::new_all();
    let mut base_doc = 0_u32;
    while base_doc < max_doc {
        let mut win_mask = SelectionMask::new_empty();
        let copy_mask = if let Some((lo_s, hi_s)) = sortable_bounds {
            match dv.window_range_relation(base_doc, lo_s, hi_s) {
                quorix_index::WindowRangeRelation::Outside => false,
                quorix_index::WindowRangeRelation::Inside => {
                    if dv
                        .fill_present_words_1024(base_doc, &mut win_mask.0)?
                        .is_none()
                    {
                        eval_doc_values_range_window(dv, q, base_doc, &all_active, &mut win_mask)?;
                    }
                    true
                }
                quorix_index::WindowRangeRelation::Crosses
                | quorix_index::WindowRangeRelation::Unknown => {
                    eval_doc_values_range_window(dv, q, base_doc, &all_active, &mut win_mask)?;
                    true
                }
            }
        } else {
            eval_doc_values_range_window(dv, q, base_doc, &all_active, &mut win_mask)?;
            true
        };
        if copy_mask {
            let remaining = (max_doc - base_doc) as usize;
            if remaining < MICRO_BATCH_DOCS {
                win_mask.mask_tail(remaining);
            }
            let start_word = (base_doc >> 6) as usize;
            let take = (word_count - start_word).min(MICRO_BATCH_WORDS);
            for (dst, src) in words[start_word..start_word + take]
                .iter_mut()
                .zip(win_mask.as_words()[..take].iter())
            {
                *dst |= *src;
            }
        }
        let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
            break;
        };
        base_doc = next;
    }
    FixedBitset::from_words(words, max_doc)
}

#[allow(clippy::too_many_arguments)]
fn collect_posting_term_tfs_window_resolved(
    postings: &ScopedPostings<'_>,
    resolved: &ResolvedTermEntry<'_>,
    max_doc: u32,
    base_doc: u32,
    active_mask: &SelectionMask,
    out_mask: &mut SelectionMask,
    out_tfs: &mut [u32; MICRO_BATCH_DOCS],
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    if let Some(ref dense) = resolved.dense {
        let mut out_words = [0_u64; MICRO_BATCH_WORDS];
        let matched = dense.extract_window_tfs_1024(
            base_doc,
            active_mask.as_words(),
            &mut out_words,
            out_tfs,
        )?;
        stats.visited_postings = stats.visited_postings.saturating_add(u64::from(matched));
        *out_mask = SelectionMask::from_words(out_words);
        return Ok(());
    }
    collect_posting_term_tfs_window(
        postings,
        &resolved.meta,
        max_doc,
        base_doc,
        active_mask,
        out_mask,
        out_tfs,
        stats,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_resolved_match_window<'seg>(
    q: &MatchQuery,
    slot: usize,
    entry: &ResolvedMatchEntry<'seg>,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, 'seg>,
) -> QuorixResult<()> {
    if entry.no_match {
        return Ok(());
    }
    if entry.tokens_empty {
        if matches!(q.zero_terms_query, ZeroTermsQuery::All) {
            *out_mask = *active_mask;
            if needs_score && q.boost != 0.0 {
                out_scores.add_assign_const_masked(out_mask, q.boost);
            }
        }
        return Ok(());
    }
    if entry.fid.is_none() {
        return Ok(());
    }
    let Some(ref postings) = entry.postings else {
        if entry.constant_score {
            let sub = TermQuery {
                doc_freq: None,
                field: q.field.clone(),
                value: TermValue::String(q.query.clone()),
                boost: q.boost,
            };
            return eval_term_window(
                &sub,
                base_doc,
                active_mask,
                needs_score,
                out_mask,
                out_scores,
                ctx,
            );
        }
        return Ok(());
    };

    let bm25 = ctx.bm25;
    let term_stat_cache = ctx.term_stat_cache;
    let max_doc = ctx.max_doc;
    let stats = &mut *ctx.stats;
    let scratch = &mut *ctx.scratch;
    let cursors = &mut ctx.match_cache.resolved_cursors[slot];
    let use_const_score = entry.constant_score;

    let grouped_op = if entry.synonym_groups.is_empty() {
        q.operator
    } else {
        MatchOperator::Or
    };
    match grouped_op {
        MatchOperator::And => {
            let mut running_mask = *active_mask;
            let mut dirty_mask = SelectionMask::new_empty();
            let mut local_scores = scratch.take_score_buf();
            let mut wide = (needs_score && !use_const_score && entry.terms.len() >= 3)
                .then(|| scratch.take_wide());
            for idx in 0..entry.terms.len() {
                if running_mask.is_empty() {
                    if needs_score && !use_const_score {
                        dirty_mask.for_each_active(|rel| {
                            local_scores.0[rel as usize] = 0.0;
                        });
                    }
                    if let Some(mut w) = wide.take() {
                        w.discard(&dirty_mask);
                        scratch.return_wide(w);
                    }
                    scratch.return_score_buf(local_scores);
                    return Ok(());
                }
                let Some(ref resolved_term) = entry.terms[idx] else {
                    if needs_score && !use_const_score {
                        dirty_mask.for_each_active(|rel| {
                            local_scores.0[rel as usize] = 0.0;
                        });
                    }
                    if let Some(mut w) = wide.take() {
                        w.discard(&dirty_mask);
                        scratch.return_wide(w);
                    }
                    scratch.return_score_buf(local_scores);
                    return Ok(());
                };
                let fallback_scorer;
                let scorer = if use_const_score || !needs_score {
                    None
                } else if let Some(s) = entry.scorers[idx].as_ref() {
                    Some(s)
                } else {
                    fallback_scorer = bm25_scorer_from_cache(
                        &q.field,
                        entry.tokens[idx].as_bytes(),
                        weighted_boost(q.boost, entry.mults[idx]),
                        term_stat_cache,
                        bm25,
                    )?;
                    Some(&fallback_scorer)
                };
                let cursor_slot = if resolved_term.dense.is_some() {
                    None
                } else {
                    if cursors.is_empty() {
                        cursors.resize_with(entry.terms.len(), || None);
                    }
                    Some(&mut cursors[idx])
                };
                let mut term_mask = SelectionMask::new_empty();
                eval_resolved_posting_term_window(
                    postings,
                    resolved_term,
                    max_doc,
                    base_doc,
                    &running_mask,
                    scorer,
                    if use_const_score { None } else { entry.norms },
                    cursor_slot,
                    &mut term_mask,
                    wide.as_mut().map_or(&mut local_scores, |w| &mut w.part),
                    stats,
                    scratch,
                )?;
                if needs_score && !use_const_score {
                    dirty_mask.or_assign(&term_mask);
                    if let Some(w) = wide.as_mut() {
                        w.fold(&term_mask);
                    }
                }
                running_mask.and_assign(&term_mask);
            }
            *out_mask = running_mask;
            let summed_wide = if let Some(mut w) = wide.take() {
                w.finish(&dirty_mask, out_mask, out_scores);
                scratch.return_wide(w);
                true
            } else {
                false
            };
            if needs_score && !out_mask.is_empty() {
                if use_const_score {
                    out_scores
                        .add_assign_const_masked(out_mask, q.boost * entry.terms.len() as f32);
                } else if !summed_wide {
                    out_scores.add_assign_masked(out_mask, &local_scores);
                }
            }
            if needs_score && !use_const_score {
                dirty_mask.for_each_active(|rel| {
                    local_scores.0[rel as usize] = 0.0;
                });
            }
            scratch.return_score_buf(local_scores);
        }
        MatchOperator::Or => {
            if !entry.synonym_groups.is_empty() {
                let group_count = entry.synonym_groups.len();
                let required = entry.required;
                if required > group_count {
                    return Ok(());
                }
                let mut match_counts = [0_u16; MICRO_BATCH_DOCS];
                let mut dirty_mask = SelectionMask::new_empty();
                let mut local_scores = scratch.take_score_buf();
                for g_idx in 0..group_count {
                    let mut group_mask = SelectionMask::new_empty();
                    let mut group_tfs = [0_u32; MICRO_BATCH_DOCS];
                    let mut blended_df = 0_u64;
                    let mut blended_field = ShardFieldStats::new(0, 0);
                    let mut any_present = false;
                    for &tok_idx in &entry.synonym_groups[g_idx] {
                        let Some(ref resolved_term) = entry.terms[tok_idx] else {
                            continue;
                        };
                        any_present = true;
                        if needs_score && !use_const_score && entry.synonym_scorers[g_idx].is_none()
                        {
                            let key = (q.field.clone(), entry.tokens[tok_idx].as_bytes().to_vec());
                            if let Some(&(fs, df)) = term_stat_cache.get(&key) {
                                blended_df = blended_df.max(df);
                                if fs.doc_count > blended_field.doc_count {
                                    blended_field = fs;
                                }
                            } else {
                                blended_df = blended_df.max(u64::from(resolved_term.meta.doc_freq));
                            }
                        }
                        let mut term_mask = SelectionMask::new_empty();
                        collect_posting_term_tfs_window_resolved(
                            postings,
                            resolved_term,
                            max_doc,
                            base_doc,
                            active_mask,
                            &mut term_mask,
                            &mut scratch.tfs,
                            stats,
                        )?;
                        term_mask.for_each_active(|rel| {
                            let idx = rel as usize;
                            group_mask.set(idx);
                            group_tfs[idx] = group_tfs[idx].saturating_add(scratch.tfs[idx].max(1));
                        });
                    }
                    if !any_present {
                        continue;
                    }
                    group_mask.for_each_active(|rel| {
                        match_counts[rel as usize] = match_counts[rel as usize].saturating_add(1);
                    });
                    if needs_score && !use_const_score && !group_mask.is_empty() {
                        let fallback_scorer;
                        let scorer = if let Some(s) = entry.synonym_scorers[g_idx].as_ref() {
                            s
                        } else {
                            let safe_field = if blended_field.doc_count == 0 {
                                ShardFieldStats::new(1, 1)
                            } else {
                                blended_field
                            };
                            let safe_df = blended_df.min(safe_field.doc_count);
                            let bm25_stats = TermBm25Stats::new(safe_field, safe_df, q.boost);
                            fallback_scorer = Bm25Scorer::new(bm25, bm25_stats)?;
                            &fallback_scorer
                        };
                        score_dense_tfs_window(
                            scorer,
                            entry.norms,
                            base_doc,
                            &group_mask,
                            &group_tfs,
                            &mut local_scores,
                        );
                        dirty_mask.or_assign(&group_mask);
                    }
                }
                let req_u16 = required as u16;
                active_mask.for_each_active(|rel| {
                    if match_counts[rel as usize] >= req_u16 {
                        out_mask.set(rel as usize);
                    }
                });
                if needs_score && !out_mask.is_empty() {
                    if use_const_score {
                        out_mask.for_each_active(|rel| {
                            out_scores.0[rel as usize] +=
                                q.boost * f32::from(match_counts[rel as usize]);
                        });
                    } else {
                        out_scores.add_assign_masked(out_mask, &local_scores);
                    }
                }
                if needs_score && !use_const_score {
                    dirty_mask.for_each_active(|rel| {
                        local_scores.0[rel as usize] = 0.0;
                    });
                }
                scratch.return_score_buf(local_scores);
                return Ok(());
            }

            let required = entry.required;
            if required > entry.terms.len() {
                return Ok(());
            }
            if required == 1 {
                let mut const_counts = [0_u16; MICRO_BATCH_DOCS];
                let mut wide = (needs_score
                    && !use_const_score
                    && entry.terms.iter().filter(|t| t.is_some()).count() >= 3)
                    .then(|| scratch.take_wide());
                for idx in 0..entry.terms.len() {
                    let Some(ref resolved_term) = entry.terms[idx] else {
                        continue;
                    };
                    let fallback_scorer;
                    let scorer = if use_const_score || !needs_score {
                        None
                    } else if let Some(s) = entry.scorers[idx].as_ref() {
                        Some(s)
                    } else {
                        fallback_scorer = bm25_scorer_from_cache(
                            &q.field,
                            entry.tokens[idx].as_bytes(),
                            weighted_boost(q.boost, entry.mults[idx]),
                            term_stat_cache,
                            bm25,
                        )?;
                        Some(&fallback_scorer)
                    };
                    let cursor_slot = if resolved_term.dense.is_some() {
                        None
                    } else {
                        if cursors.is_empty() {
                            cursors.resize_with(entry.terms.len(), || None);
                        }
                        Some(&mut cursors[idx])
                    };
                    let mut term_mask = SelectionMask::new_empty();
                    eval_resolved_posting_term_window(
                        postings,
                        resolved_term,
                        max_doc,
                        base_doc,
                        active_mask,
                        scorer,
                        if use_const_score { None } else { entry.norms },
                        cursor_slot,
                        &mut term_mask,
                        wide.as_mut().map_or(&mut *out_scores, |w| &mut w.part),
                        stats,
                        scratch,
                    )?;
                    if let Some(w) = wide.as_mut() {
                        w.fold(&term_mask);
                    }
                    out_mask.or_assign(&term_mask);
                    if use_const_score {
                        term_mask.for_each_active(|rel| {
                            const_counts[rel as usize] += 1;
                        });
                    }
                }
                if let Some(mut w) = wide.take() {
                    w.finish(out_mask, out_mask, out_scores);
                    scratch.return_wide(w);
                }
                if needs_score && use_const_score && !out_mask.is_empty() {
                    out_mask.for_each_active(|rel| {
                        out_scores.0[rel as usize] +=
                            q.boost * f32::from(const_counts[rel as usize]);
                    });
                }
                return Ok(());
            }

            let mut match_counts = [0_u16; MICRO_BATCH_DOCS];
            let mut dirty_mask = SelectionMask::new_empty();
            let mut local_scores = scratch.take_score_buf();
            let mut wide = (needs_score
                && !use_const_score
                && entry.terms.iter().filter(|t| t.is_some()).count() >= 3)
                .then(|| scratch.take_wide());
            for idx in 0..entry.terms.len() {
                let Some(ref resolved_term) = entry.terms[idx] else {
                    continue;
                };
                let fallback_scorer;
                let scorer = if use_const_score || !needs_score {
                    None
                } else if let Some(s) = entry.scorers[idx].as_ref() {
                    Some(s)
                } else {
                    fallback_scorer = bm25_scorer_from_cache(
                        &q.field,
                        entry.tokens[idx].as_bytes(),
                        weighted_boost(q.boost, entry.mults[idx]),
                        term_stat_cache,
                        bm25,
                    )?;
                    Some(&fallback_scorer)
                };
                let cursor_slot = if resolved_term.dense.is_some() {
                    None
                } else {
                    if cursors.is_empty() {
                        cursors.resize_with(entry.terms.len(), || None);
                    }
                    Some(&mut cursors[idx])
                };
                let mut term_mask = SelectionMask::new_empty();
                eval_resolved_posting_term_window(
                    postings,
                    resolved_term,
                    max_doc,
                    base_doc,
                    active_mask,
                    scorer,
                    if use_const_score { None } else { entry.norms },
                    cursor_slot,
                    &mut term_mask,
                    wide.as_mut().map_or(&mut local_scores, |w| &mut w.part),
                    stats,
                    scratch,
                )?;
                if needs_score && !use_const_score {
                    dirty_mask.or_assign(&term_mask);
                    if let Some(w) = wide.as_mut() {
                        w.fold(&term_mask);
                    }
                }
                term_mask.for_each_active(|rel| {
                    match_counts[rel as usize] = match_counts[rel as usize].saturating_add(1);
                });
            }
            let req_u16 = required as u16;
            active_mask.for_each_active(|rel| {
                if match_counts[rel as usize] >= req_u16 {
                    out_mask.set(rel as usize);
                }
            });
            let summed_wide = if let Some(mut w) = wide.take() {
                w.finish(&dirty_mask, out_mask, out_scores);
                scratch.return_wide(w);
                true
            } else {
                false
            };
            if needs_score && !out_mask.is_empty() {
                if use_const_score {
                    out_mask.for_each_active(|rel| {
                        out_scores.0[rel as usize] +=
                            q.boost * f32::from(match_counts[rel as usize]);
                    });
                } else if !summed_wide {
                    out_scores.add_assign_masked(out_mask, &local_scores);
                }
            }
            if needs_score && !use_const_score {
                dirty_mask.for_each_active(|rel| {
                    local_scores.0[rel as usize] = 0.0;
                });
            }
            scratch.return_score_buf(local_scores);
        }
    }
    Ok(())
}

fn eval_match_window(
    q: &MatchQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    if let Some(rp) = ctx.resolved_plan
        && let Some(&slot) = rp.match_slots.get(&std::ptr::from_ref(q).addr())
    {
        return eval_resolved_match_window(
            q,
            slot,
            &rp.matches[slot],
            base_doc,
            active_mask,
            needs_score,
            out_mask,
            out_scores,
            ctx,
        );
    }
    let key = MatchCacheKey {
        field: q.field.clone(),
        query: q.query.clone(),
        operator: match q.operator {
            MatchOperator::Or => 0,
            MatchOperator::And => 1,
        },
        minimum_should_match: q.minimum_should_match.as_ref().map(|m| format!("{m:?}")),
        analyzer: q.analyzer.clone(),
        zero_terms_all: matches!(q.zero_terms_query, ZeroTermsQuery::All),
        boost_bits: q.boost.to_bits(),
    };
    if !ctx.match_cache.states.contains_key(&key) {
        let state = prepare_match_state(q, &key, ctx)?;
        ctx.match_cache.states.insert(key.clone(), state);
    }

    let segment = ctx.segment;
    let sec = ctx.sec;
    let term_stat_cache = ctx.term_stat_cache;
    let bm25 = ctx.bm25;
    let max_doc = ctx.max_doc;
    let stats = &mut *ctx.stats;
    let state = ctx
        .match_cache
        .states
        .get_mut(&key)
        .expect("inserted above");

    if state.no_match {
        return Ok(());
    }
    if state.tokens_empty {
        if matches!(q.zero_terms_query, ZeroTermsQuery::All) {
            *out_mask = *active_mask;
            if needs_score && q.boost != 0.0 {
                out_scores.add_assign_const_masked(out_mask, q.boost);
            }
        }
        return Ok(());
    }
    let Some(fid) = state.fid else {
        return Ok(());
    };
    let Some(postings) = segment.postings(fid, sec) else {
        // Non-text fields (numeric, date, boolean, ip, keyword) may lack postings and live in
        // BKD or Doc Values. Fall back to exact `term` lookup with constant score `q.boost`.
        if state.constant_score {
            let sub = TermQuery {
                doc_freq: None,
                field: q.field.clone(),
                value: TermValue::String(q.query.clone()),
                boost: q.boost,
            };
            return eval_term_window(
                &sub,
                base_doc,
                active_mask,
                needs_score,
                out_mask,
                out_scores,
                ctx,
            );
        }
        return Ok(());
    };

    let use_const_score = state.constant_score;
    let grouped_op = if state.synonym_groups.is_empty() {
        q.operator
    } else {
        MatchOperator::Or
    };
    match grouped_op {
        MatchOperator::And => {
            let mut running_mask = *active_mask;
            let mut local_scores = ScoreBuffer::new();
            for idx in 0..state.tokens.len() {
                if running_mask.is_empty() {
                    return Ok(());
                }
                let Some(meta) = state.metas[idx] else {
                    return Ok(());
                };
                if needs_score && !use_const_score && state.scorers[idx].is_none() {
                    let scorer = bm25_scorer_from_cache(
                        &q.field,
                        state.tokens[idx].as_bytes(),
                        weighted_boost(q.boost, state.mults[idx]),
                        term_stat_cache,
                        bm25,
                    )?;
                    state.scorers[idx] = Some(scorer);
                }
                let scorer = if use_const_score {
                    None
                } else {
                    state.scorers[idx].as_ref()
                };
                let mut term_mask = SelectionMask::new_empty();
                eval_posting_term_window_cached(
                    &postings,
                    &meta,
                    max_doc,
                    base_doc,
                    &running_mask,
                    scorer,
                    if use_const_score { None } else { state.norms },
                    Some(&mut state.cursors[idx]),
                    &mut term_mask,
                    &mut local_scores,
                    stats,
                )?;
                running_mask.and_assign(&term_mask);
            }
            *out_mask = running_mask;
            if needs_score && !out_mask.is_empty() {
                if use_const_score {
                    out_scores
                        .add_assign_const_masked(out_mask, q.boost * state.tokens.len() as f32);
                } else {
                    out_scores.add_assign_masked(out_mask, &local_scores);
                }
            }
        }
        MatchOperator::Or => {
            if !state.synonym_groups.is_empty() {
                let group_count = state.synonym_groups.len();
                let required = state.required;
                if required > group_count {
                    return Ok(());
                }
                let mut match_counts = [0_u16; MICRO_BATCH_DOCS];
                let mut local_scores = ScoreBuffer::new();
                let mut dirty_mask = SelectionMask::new_empty();
                let mut wide = (needs_score && !use_const_score && group_count >= 3)
                    .then(|| ctx.scratch.take_wide());
                for g_idx in 0..group_count {
                    let mut group_mask = SelectionMask::new_empty();
                    let mut group_tfs = [0_u32; MICRO_BATCH_DOCS];
                    let mut blended_df = 0_u64;
                    let mut blended_field = ShardFieldStats::new(0, 0);
                    let mut any_present = false;
                    for &tok_idx in &state.synonym_groups[g_idx] {
                        let Some(meta) = state.metas[tok_idx] else {
                            continue;
                        };
                        any_present = true;
                        let key = (q.field.clone(), state.tokens[tok_idx].as_bytes().to_vec());
                        if let Some(&(fs, df)) = term_stat_cache.get(&key) {
                            blended_df = blended_df.max(df);
                            if fs.doc_count > blended_field.doc_count {
                                blended_field = fs;
                            }
                        } else {
                            blended_df = blended_df.max(u64::from(meta.doc_freq));
                        }
                        let mut term_mask = SelectionMask::new_empty();
                        let mut term_tfs = [0_u32; MICRO_BATCH_DOCS];
                        collect_posting_term_tfs_window(
                            &postings,
                            &meta,
                            max_doc,
                            base_doc,
                            active_mask,
                            &mut term_mask,
                            &mut term_tfs,
                            stats,
                        )?;
                        term_mask.for_each_active(|rel| {
                            let idx = rel as usize;
                            group_mask.set(idx);
                            group_tfs[idx] = group_tfs[idx].saturating_add(term_tfs[idx].max(1));
                        });
                    }
                    if !any_present {
                        continue;
                    }
                    group_mask.for_each_active(|rel| {
                        match_counts[rel as usize] = match_counts[rel as usize].saturating_add(1);
                    });
                    if needs_score && !use_const_score && !group_mask.is_empty() {
                        if state.synonym_scorers[g_idx].is_none() {
                            let safe_field = if blended_field.doc_count == 0 {
                                ShardFieldStats::new(1, 1)
                            } else {
                                blended_field
                            };
                            let safe_df = blended_df.min(safe_field.doc_count);
                            let bm25_stats = TermBm25Stats::new(safe_field, safe_df, q.boost);
                            state.synonym_scorers[g_idx] = Some(Bm25Scorer::new(bm25, bm25_stats)?);
                        }
                        if let Some(scorer) = state.synonym_scorers[g_idx].as_ref() {
                            score_dense_tfs_window(
                                scorer,
                                state.norms,
                                base_doc,
                                &group_mask,
                                &group_tfs,
                                wide.as_mut().map_or(&mut local_scores, |w| &mut w.part),
                            );
                            dirty_mask.or_assign(&group_mask);
                            if let Some(w) = wide.as_mut() {
                                w.fold(&group_mask);
                            }
                        }
                    }
                }
                let req_u16 = required as u16;
                active_mask.for_each_active(|rel| {
                    if match_counts[rel as usize] >= req_u16 {
                        out_mask.set(rel as usize);
                    }
                });
                if let Some(mut w) = wide.take() {
                    w.finish(&dirty_mask, out_mask, out_scores);
                    ctx.scratch.return_wide(w);
                } else if needs_score && !out_mask.is_empty() {
                    if use_const_score {
                        out_mask.for_each_active(|rel| {
                            out_scores.0[rel as usize] +=
                                q.boost * f32::from(match_counts[rel as usize]);
                        });
                    } else {
                        out_scores.add_assign_masked(out_mask, &local_scores);
                    }
                }
                return Ok(());
            }
            let required = state.required;
            if required > state.tokens.len() {
                return Ok(());
            }
            let wide_terms = needs_score
                && !use_const_score
                && state.metas.iter().filter(|m| m.is_some()).count() >= 3;
            if required == 1 {
                let mut const_counts = [0_u16; MICRO_BATCH_DOCS];
                let mut wide = wide_terms.then(|| ctx.scratch.take_wide());
                for idx in 0..state.tokens.len() {
                    let Some(meta) = state.metas[idx] else {
                        continue;
                    };
                    if needs_score && !use_const_score && state.scorers[idx].is_none() {
                        let scorer = bm25_scorer_from_cache(
                            &q.field,
                            state.tokens[idx].as_bytes(),
                            weighted_boost(q.boost, state.mults[idx]),
                            term_stat_cache,
                            bm25,
                        )?;
                        state.scorers[idx] = Some(scorer);
                    }
                    let scorer = if use_const_score {
                        None
                    } else {
                        state.scorers[idx].as_ref()
                    };
                    let mut term_mask = SelectionMask::new_empty();
                    eval_posting_term_window_cached(
                        &postings,
                        &meta,
                        max_doc,
                        base_doc,
                        active_mask,
                        scorer,
                        if use_const_score { None } else { state.norms },
                        Some(&mut state.cursors[idx]),
                        &mut term_mask,
                        wide.as_mut().map_or(&mut *out_scores, |w| &mut w.part),
                        stats,
                    )?;
                    out_mask.or_assign(&term_mask);
                    if use_const_score {
                        term_mask.for_each_active(|rel| {
                            const_counts[rel as usize] += 1;
                        });
                    }
                    if let Some(w) = wide.as_mut() {
                        w.fold(&term_mask);
                    }
                }
                if let Some(mut w) = wide.take() {
                    w.finish(out_mask, out_mask, out_scores);
                    ctx.scratch.return_wide(w);
                }
                if needs_score && use_const_score && !out_mask.is_empty() {
                    out_mask.for_each_active(|rel| {
                        out_scores.0[rel as usize] +=
                            q.boost * f32::from(const_counts[rel as usize]);
                    });
                }
                return Ok(());
            }
            let mut match_counts = [0_u16; MICRO_BATCH_DOCS];
            let mut local_scores = ScoreBuffer::new();
            let mut dirty_mask = SelectionMask::new_empty();
            let mut wide = wide_terms.then(|| ctx.scratch.take_wide());
            for idx in 0..state.tokens.len() {
                let Some(meta) = state.metas[idx] else {
                    continue;
                };
                if needs_score && !use_const_score && state.scorers[idx].is_none() {
                    let scorer = bm25_scorer_from_cache(
                        &q.field,
                        state.tokens[idx].as_bytes(),
                        weighted_boost(q.boost, state.mults[idx]),
                        term_stat_cache,
                        bm25,
                    )?;
                    state.scorers[idx] = Some(scorer);
                }
                let scorer = if use_const_score {
                    None
                } else {
                    state.scorers[idx].as_ref()
                };
                let mut term_mask = SelectionMask::new_empty();
                eval_posting_term_window_cached(
                    &postings,
                    &meta,
                    max_doc,
                    base_doc,
                    active_mask,
                    scorer,
                    if use_const_score { None } else { state.norms },
                    Some(&mut state.cursors[idx]),
                    &mut term_mask,
                    wide.as_mut().map_or(&mut local_scores, |w| &mut w.part),
                    stats,
                )?;
                if let Some(w) = wide.as_mut() {
                    dirty_mask.or_assign(&term_mask);
                    w.fold(&term_mask);
                }
                term_mask.for_each_active(|rel| {
                    match_counts[rel as usize] = match_counts[rel as usize].saturating_add(1);
                });
            }
            let req_u16 = required as u16;
            active_mask.for_each_active(|rel| {
                if match_counts[rel as usize] >= req_u16 {
                    out_mask.set(rel as usize);
                }
            });
            if let Some(mut w) = wide.take() {
                w.finish(&dirty_mask, out_mask, out_scores);
                ctx.scratch.return_wide(w);
            } else if needs_score && !out_mask.is_empty() {
                if use_const_score {
                    out_mask.for_each_active(|rel| {
                        out_scores.0[rel as usize] +=
                            q.boost * f32::from(match_counts[rel as usize]);
                    });
                } else {
                    out_scores.add_assign_masked(out_mask, &local_scores);
                }
            }
        }
    }
    Ok(())
}

fn prepare_match_state<'seg>(
    q: &MatchQuery,
    key: &MatchCacheKey,
    ctx: &mut ExecCtx<'_, 'seg>,
) -> QuorixResult<MatchState<'seg>> {
    let empty_state = |fid: Option<quorix_common::FieldId>, constant_score: bool| MatchState {
        fid,
        no_match: true,
        tokens_empty: false,
        constant_score,
        tokens: Vec::new(),
        mults: Vec::new(),
        metas: Vec::new(),
        cursors: Vec::new(),
        scorers: Vec::new(),
        synonym_groups: Vec::new(),
        synonym_scorers: Vec::new(),
        required: 0,
        norms: None,
    };
    let Some(fid) = ctx.segment.field_id_by_name(&q.field, ctx.sec) else {
        return Ok(empty_state(None, false));
    };
    let field_info = ctx.segment.field_info(fid, ctx.sec);
    let constant_score = field_info.is_some_and(|fi| is_constant_score_field_type(&fi.field_type));
    let analyzer_name = q
        .analyzer
        .as_deref()
        .or_else(|| {
            field_info
                .and_then(|fi| fi.analyzer.as_deref())
                .map(|name| ctx.analyzers.search_name_for(name))
        })
        .unwrap_or(
            if constant_score && field_info.is_some_and(|fi| fi.field_type != "match_only_text") {
                "keyword"
            } else {
                ctx.analyzers.default_search_name()
            },
        );
    let tokens_with_pos = analyze_and_dedup_cached(
        ctx.analyzers,
        analyzer_name,
        &q.query,
        &mut ctx.match_cache.analyzed_cache,
    )?;
    if tokens_with_pos.is_empty() {
        let mut state = empty_state(Some(fid), constant_score);
        state.no_match = false;
        state.tokens_empty = true;
        return Ok(state);
    }
    let PlannedMatchTokens {
        tokens: unique_tokens,
        mults,
        synonym_groups,
        clause_count,
        required,
    } = plan_match_tokens(tokens_with_pos, q);

    let (Some(dict), Some(_)) = (
        ctx.segment.term_dict(fid, ctx.sec),
        ctx.segment.postings(fid, ctx.sec),
    ) else {
        let mut state = empty_state(Some(fid), constant_score);
        if constant_score {
            // Allow `eval_match_window` to fall back to BKD / DocValues exact match.
            state.no_match = false;
        }
        return Ok(state);
    };
    let mut metas = Vec::with_capacity(unique_tokens.len());
    for tok in &unique_tokens {
        metas.push(dict.seek_exact(tok.as_bytes())?);
    }
    let mut no_match = q.operator == MatchOperator::And
        && if synonym_groups.is_empty() {
            metas.iter().any(Option::is_none)
        } else {
            synonym_groups
                .iter()
                .any(|group| group.iter().all(|&i| metas[i].is_none()))
        };
    if required > clause_count.max(1) {
        no_match = true;
    }
    let _ = key;
    let synonym_scorers = (0..synonym_groups.len()).map(|_| None).collect();
    Ok(MatchState {
        fid: Some(fid),
        no_match,
        tokens_empty: false,
        constant_score,
        scorers: (0..unique_tokens.len()).map(|_| None).collect(),
        cursors: (0..unique_tokens.len()).map(|_| None).collect(),
        synonym_groups,
        synonym_scorers,
        tokens: unique_tokens,
        mults,
        metas,
        required,
        norms: if constant_score {
            None
        } else {
            ctx.segment.norms(fid, ctx.sec)
        },
    })
}

/// Relative cost class of a non-scoring `filter` clause: bitset-backed leaves slice a cached
/// per-segment bitset and narrow `surviving` almost for free, so they run before anything that
/// has to open cursors or recurse.
#[inline]
fn filter_cost_class(q: &Query) -> u8 {
    match q {
        Query::MatchAll(_)
        | Query::MatchNone(_)
        | Query::Range(_)
        | Query::Term(_)
        | Query::Terms(_)
        | Query::Exists(_)
        | Query::Ids(_) => 0,
        _ => 1,
    }
}

/// Upper bound on the scores one window can produce for a clause.
#[derive(Clone, Copy, Debug, PartialEq)]
enum WindowScoreBound {
    /// No bound is known (the clause is not a single resolved term or the data is missing).
    Unknown,
    /// The clause has no posting in the window, so it matches nothing there.
    NoPostings,
    /// Every document of the window scores at most this much.
    Max(f32),
}

/// Bound for the window at `base_doc` of the only scoring clause of `q`: a `must` `match` over one
/// resolved term, or a resolved text `term`. Only impact metadata is read, no posting is decoded.
fn single_must_window_bound<'seg>(
    q: &BoolQuery,
    base_doc: u32,
    ctx: &mut ExecCtx<'_, 'seg>,
) -> QuorixResult<WindowScoreBound> {
    if q.must.len() != 1 || !q.should.is_empty() || !q.boost.is_finite() || q.boost < 0.0 {
        return Ok(WindowScoreBound::Unknown);
    }
    let Some(rp) = ctx.resolved_plan else {
        return Ok(WindowScoreBound::Unknown);
    };
    let last = base_doc
        .saturating_add(MICRO_BATCH_DOCS as u32 - 1)
        .min(ctx.max_doc.saturating_sub(1));
    match &q.must[0] {
        Query::Match(m) => {
            let Some(&slot) = rp.match_slots.get(&std::ptr::from_ref(m).addr()) else {
                return Ok(WindowScoreBound::Unknown);
            };
            let entry = &rp.matches[slot];
            if entry.no_match
                || entry.tokens_empty
                || entry.constant_score
                || entry.fid.is_none()
                || entry.terms.len() != 1
                || entry.required > 1
                || !entry.synonym_groups.is_empty()
            {
                return Ok(WindowScoreBound::Unknown);
            }
            let Some(ref postings) = entry.postings else {
                return Ok(WindowScoreBound::Unknown);
            };
            let Some(ref resolved) = entry.terms[0] else {
                return Ok(WindowScoreBound::NoPostings);
            };
            let Some(scorer) = entry.scorers[0].as_ref() else {
                return Ok(WindowScoreBound::Unknown);
            };
            if let Some(ref dense) = resolved.dense {
                return Ok(match dense.window_impact_bound(base_doc) {
                    None => WindowScoreBound::NoPostings,
                    Some((tf, norm)) => {
                        WindowScoreBound::Max(scorer.max_score_upper_bound(tf, norm))
                    }
                });
            }
            let cursors = &mut ctx.match_cache.resolved_cursors[slot];
            if cursors.is_empty() {
                cursors.resize_with(entry.terms.len(), || None);
            }
            if cursors[0].is_none() {
                cursors[0] = Some(PersistentPostingCursor::open(postings, resolved.meta)?);
            }
            let cursor = cursors[0].as_ref().expect("opened above");
            Ok(match cursor.window_score_bound(scorer, base_doc, last) {
                None => WindowScoreBound::NoPostings,
                Some(ub) => WindowScoreBound::Max(ub),
            })
        }
        Query::Term(t) => {
            let Some(entry) = rp.term_nodes.get(&std::ptr::from_ref(t).addr()) else {
                return Ok(WindowScoreBound::Unknown);
            };
            if entry.postings.is_none() {
                return Ok(WindowScoreBound::Unknown);
            }
            let Some(ref resolved) = entry.resolved else {
                return Ok(WindowScoreBound::NoPostings);
            };
            let (Some(scorer), Some(dense)) = (entry.scorer.as_ref(), resolved.dense.as_ref())
            else {
                return Ok(WindowScoreBound::Unknown);
            };
            Ok(match dense.window_impact_bound(base_doc) {
                None => WindowScoreBound::NoPostings,
                Some((tf, norm)) => WindowScoreBound::Max(scorer.max_score_upper_bound(tf, norm)),
            })
        }
        _ => Ok(WindowScoreBound::Unknown),
    }
}

/// Scoring clauses for which every score slot written lies inside the mask the clause returns,
/// so a caller can reset exactly the returned mask afterwards.
#[inline]
fn query_writes_only_returned_mask(q: &Query) -> bool {
    matches!(
        q,
        Query::MatchAll(_) | Query::MatchNone(_) | Query::Term(_) | Query::Match(_)
    )
}

/// Intersects `mask` with the window of `bitset` starting at `base_doc` (words past the end of
/// the bitset count as empty).
#[inline]
fn and_bitset_window(mask: &mut SelectionMask, bitset: &FixedBitset, base_doc: u32) {
    let words = bitset.as_words();
    let window = words.get((base_doc >> 6) as usize..).unwrap_or(&[]);
    let avail = window.len().min(MICRO_BATCH_WORDS);
    let dst = mask.as_words_mut();
    for (d, w) in dst[..avail].iter_mut().zip(&window[..avail]) {
        *d &= *w;
    }
    for d in &mut dst[avail..] {
        *d = 0;
    }
}

/// Narrows `surviving` by one non-scoring clause. A `term` / `range` whose bitset is already in
/// the per-worker memo is ANDed word by word; everything else goes through the generic window
/// evaluation, which also fills the memo.
fn narrow_by_filter(
    clause: &Query,
    base_doc: u32,
    surviving: &mut SelectionMask,
    scratch_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    let memoized = match clause {
        Query::Term(t) => ctx.scratch.filter_memo.term_lookup(&t.field, &t.value),
        Query::Range(r) => ctx.scratch.filter_memo.range_lookup(r),
        _ => None,
    };
    if let Some(bitset) = memoized {
        and_bitset_window(surviving, bitset, base_doc);
        return Ok(());
    }
    let mut clause_mask = SelectionMask::new_empty();
    eval_query_window(
        clause,
        base_doc,
        surviving,
        false,
        &mut clause_mask,
        scratch_scores,
        ctx,
    )?;
    surviving.and_assign(&clause_mask);
    Ok(())
}

/// Checks the surviving documents of a window against the numeric column of a verified range
/// filter. Falls back to evaluating the range clause normally when the column cannot be opened.
fn verify_range_window<'seg>(
    verify: &RangeVerify,
    clause: &Query,
    base_doc: u32,
    surviving: &mut SelectionMask,
    scratch_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, 'seg>,
) -> QuorixResult<()> {
    let segment: &'seg dyn SegmentReader = ctx.segment;
    let sec = ctx.sec;
    let column = match ctx.match_cache.range_columns.entry(verify.fid) {
        hashbrown::hash_map::Entry::Occupied(e) => Some(e.into_mut()),
        hashbrown::hash_map::Entry::Vacant(e) => {
            segment.doc_values(verify.fid, sec).map(|dv| e.insert(dv))
        }
    };
    let Some(column) = column else {
        return narrow_by_filter(clause, base_doc, surviving, scratch_scores, ctx);
    };
    let mut matched = SelectionMask::new_empty();
    eval_doc_values_range_window(column, &verify.query, base_doc, surviving, &mut matched)?;
    surviving.and_assign(&matched);
    Ok(())
}

/// Score state of a `bool` window beyond the shared `local_scores` buffer.
///
/// Lucene scores `must` and `should` clauses as two groups: each group sums its clause scores in
/// a `double` and narrows once, and the two narrowed sums are then added as floats. A group of at
/// most two clauses sums the same way in `f32`, so only groups of three or more use [`WideSums`],
/// and `should` scores get their own buffer only when both groups exist.
struct BoolSums {
    /// Scores of the `should` clauses when the `must` clauses fill `local_scores`.
    should: Option<Box<ScoreBuffer>>,
    must_wide: Option<Box<WideSums>>,
    should_wide: Option<Box<WideSums>>,
    /// Slots written by the `must` / `should` clauses.
    must_written: SelectionMask,
    should_written: SelectionMask,
}

/// Whether the clause scores of a bool group need [`WideSums`]: three or more clauses, or a
/// `match` after another clause, which adds its terms one by one where Lucene adds its sum once.
fn needs_wide_sum(clauses: &[Query]) -> bool {
    clauses.len() >= 3 || (clauses.len() == 2 && matches!(clauses[1], Query::Match(_)))
}

fn eval_bool_window<'seg>(
    q: &BoolQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, 'seg>,
) -> QuorixResult<()> {
    // Once the hit cap is passed, a window whose single scoring clause cannot reach the shared
    // threshold produces no competitive document, so none of its filters has to run.
    if needs_score
        && let Some(bound) = ctx
            .competitive_pruning
            .and_then(CompetitivePruningState::min_competitive_bound)
    {
        match single_must_window_bound(q, base_doc, ctx)? {
            WindowScoreBound::NoPostings => return Ok(()),
            WindowScoreBound::Max(ub) if bound.can_skip(ub * q.boost, base_doc) => {
                return Ok(());
            }
            WindowScoreBound::Max(_) | WindowScoreBound::Unknown => {}
        }
    }

    // Scores are only accumulated for scoring clauses; filter-only and non-scoring runs use
    // pooled buffers instead of zeroing a fresh 4 KiB buffer per window and per clause.
    let scoring = needs_score && (!q.must.is_empty() || !q.should.is_empty());
    let mut dummy = ctx.scratch.take_dummy_box();
    let mut local = if scoring {
        ctx.scratch.take_clean_box()
    } else {
        ctx.scratch.take_dummy_box()
    };
    let mut written = SelectionMask::new_empty();
    let mut sums = BoolSums {
        should: (scoring && !q.must.is_empty() && !q.should.is_empty())
            .then(|| ctx.scratch.take_clean_box()),
        must_wide: (scoring && needs_wide_sum(&q.must)).then(|| ctx.scratch.take_wide()),
        should_wide: (scoring && needs_wide_sum(&q.should)).then(|| ctx.scratch.take_wide()),
        must_written: SelectionMask::new_empty(),
        should_written: SelectionMask::new_empty(),
    };
    let res = eval_bool_window_inner(
        q,
        base_doc,
        active_mask,
        needs_score,
        scoring,
        out_mask,
        out_scores,
        &mut dummy,
        &mut local,
        &mut written,
        &mut sums,
        ctx,
    );
    // Groups left over by an early return still hold sums that must be zero in the pool.
    if let Some(mut w) = sums.must_wide.take() {
        w.discard(&sums.must_written);
        if res.is_err() {
            w.part.clear();
        }
        ctx.scratch.return_wide(w);
    }
    if let Some(mut w) = sums.should_wide.take() {
        w.discard(&sums.should_written);
        if res.is_err() {
            w.part.clear();
        }
        ctx.scratch.return_wide(w);
    }
    if let Some(buf) = sums.should.take() {
        let exact = res.is_ok() && q.should.iter().all(query_writes_only_returned_mask);
        if exact {
            ctx.scratch.give_clean_box(buf, Some(&sums.should_written));
        } else {
            let masked_only = q.should.iter().all(query_only_writes_masked_scores);
            ctx.scratch
                .give_clean_box(buf, masked_only.then_some(active_mask));
        }
    }
    if scoring {
        let exact = res.is_ok()
            && q.must
                .iter()
                .chain(&q.should)
                .all(query_writes_only_returned_mask);
        if exact {
            ctx.scratch.give_clean_box(local, Some(&written));
        } else {
            let masked_only = q
                .must
                .iter()
                .chain(&q.should)
                .all(query_only_writes_masked_scores);
            ctx.scratch
                .give_clean_box(local, masked_only.then_some(active_mask));
        }
    } else {
        ctx.scratch.give_dummy_box(local);
    }
    ctx.scratch.give_dummy_box(dummy);
    res
}

/// Runs the clauses of `q` for one window and restores `ctx.competitive_pruning` afterwards.
///
/// `written` receives the union of the masks returned by the scoring clauses: the only slots of
/// `local_scores` that can hold a non-zero score.
#[allow(clippy::too_many_arguments)]
fn eval_bool_window_inner<'a, 'seg>(
    q: &BoolQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    scoring: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    dummy: &mut ScoreBuffer,
    local_scores: &mut ScoreBuffer,
    written: &mut SelectionMask,
    sums: &mut BoolSums,
    ctx: &mut ExecCtx<'a, 'seg>,
) -> QuorixResult<()> {
    let outer_pruning = ctx.competitive_pruning;
    let res = eval_bool_window_steps(
        q,
        base_doc,
        active_mask,
        needs_score,
        scoring,
        out_mask,
        out_scores,
        dummy,
        local_scores,
        written,
        sums,
        outer_pruning,
        ctx,
    );
    ctx.competitive_pruning = outer_pruning;
    res
}

#[allow(clippy::too_many_arguments)]
fn eval_bool_window_steps<'a, 'seg>(
    q: &BoolQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    scoring: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    dummy: &mut ScoreBuffer,
    local_scores: &mut ScoreBuffer,
    written: &mut SelectionMask,
    sums: &mut BoolSums,
    outer_pruning: Option<&'a CompetitivePruningState>,
    ctx: &mut ExecCtx<'a, 'seg>,
) -> QuorixResult<()> {
    let required_should = q.effective_minimum_should_match();
    if required_should > q.should.len() {
        return Ok(());
    }
    let mut surviving = *active_mask;
    let plan = ctx
        .resolved_plan
        .and_then(|rp| rp.bool_entries.get(&std::ptr::from_ref(q).addr()));

    // 1. Evaluate non-scoring `filter` clauses first to narrow `surviving` cheaply.
    ctx.competitive_pruning = None;
    if let Some(plan) = plan {
        for &idx in &plan.filter_order {
            if surviving.is_empty() {
                return Ok(());
            }
            narrow_by_filter(&q.filter[idx], base_doc, &mut surviving, dummy, ctx)?;
        }
    } else {
        for cost_class in 0..2_u8 {
            for clause in &q.filter {
                if filter_cost_class(clause) != cost_class {
                    continue;
                }
                if surviving.is_empty() {
                    return Ok(());
                }
                narrow_by_filter(clause, base_doc, &mut surviving, dummy, ctx)?;
            }
        }
    }

    // 2. Evaluate scoring `must` clauses in CBO leader-first order, narrowing `surviving` each step.
    let can_propagate_must = needs_score
        && q.must.len() == 1
        && q.should.is_empty()
        && (q.boost - 1.0).abs() <= f32::EPSILON;
    ctx.competitive_pruning = if can_propagate_must {
        outer_pruning
    } else {
        None
    };
    for clause in &q.must {
        if surviving.is_empty() {
            return Ok(());
        }
        let mut clause_mask = SelectionMask::new_empty();
        eval_query_window(
            clause,
            base_doc,
            &surviving,
            needs_score,
            &mut clause_mask,
            sums.must_wide
                .as_mut()
                .map_or(&mut *local_scores, |w| &mut w.part),
            ctx,
        )?;
        if scoring {
            written.or_assign(&clause_mask);
            sums.must_written.or_assign(&clause_mask);
            if let Some(w) = sums.must_wide.as_mut() {
                w.fold(&clause_mask);
            }
        }
        surviving.and_assign(&clause_mask);
    }

    // 3. Push down `must_not` exclusions onto the active bitset before running `should`.
    ctx.competitive_pruning = None;
    for clause in &q.must_not {
        if surviving.is_empty() {
            return Ok(());
        }
        let mut excl_mask = SelectionMask::new_empty();
        eval_query_window(
            clause,
            base_doc,
            &surviving,
            false,
            &mut excl_mask,
            dummy,
            ctx,
        )?;
        surviving.and_not_assign(&excl_mask);
    }

    // The range filter that is verified per document runs last, on the few documents left.
    if let Some(plan) = plan
        && let Some(verify) = &plan.verify
        && !surviving.is_empty()
    {
        verify_range_window(
            verify,
            &q.filter[verify.filter_idx],
            base_doc,
            &mut surviving,
            dummy,
            ctx,
        )?;
    }

    if surviving.is_empty() {
        return Ok(());
    }

    // 4. Evaluate `should` clauses and enforce `minimum_should_match`.
    if !q.should.is_empty() {
        let mut match_counts = if required_should > 0 {
            Some([0_u16; MICRO_BATCH_DOCS])
        } else {
            None
        };
        for clause in &q.should {
            let mut clause_mask = SelectionMask::new_empty();
            let target: &mut ScoreBuffer = if let Some(w) = sums.should_wide.as_mut() {
                &mut w.part
            } else if let Some(buf) = sums.should.as_mut() {
                buf
            } else {
                &mut *local_scores
            };
            eval_query_window(
                clause,
                base_doc,
                &surviving,
                needs_score,
                &mut clause_mask,
                target,
                ctx,
            )?;
            if scoring {
                written.or_assign(&clause_mask);
                sums.should_written.or_assign(&clause_mask);
                if let Some(w) = sums.should_wide.as_mut() {
                    w.fold(&clause_mask);
                }
            }
            if let Some(counts) = match_counts.as_mut() {
                clause_mask.for_each_active(|rel| {
                    counts[rel as usize] = counts[rel as usize].saturating_add(1);
                });
            }
        }
        if let Some(counts) = match_counts.as_ref() {
            let req_u16 = required_should as u16;
            let mut matched_should = SelectionMask::new_empty();
            surviving.for_each_active(|rel| {
                if counts[rel as usize] >= req_u16 {
                    matched_should.set(rel as usize);
                }
            });
            surviving = matched_should;
        }
    }

    *out_mask = surviving;
    if scoring {
        if let Some(mut w) = sums.must_wide.take() {
            w.finish(&sums.must_written, out_mask, local_scores);
            ctx.scratch.return_wide(w);
        }
        if let Some(mut w) = sums.should_wide.take() {
            let target: &mut ScoreBuffer = match sums.should.as_mut() {
                Some(buf) => buf,
                None => &mut *local_scores,
            };
            w.finish(&sums.should_written, out_mask, target);
            ctx.scratch.return_wide(w);
        }
        if let Some(buf) = sums.should.as_ref() {
            local_scores.add_assign_masked(out_mask, buf);
        }
    }
    if scoring && !out_mask.is_empty() {
        if (q.boost - 1.0).abs() > f32::EPSILON {
            local_scores.scale_masked(out_mask, q.boost);
        }
        out_scores.add_assign_masked(out_mask, local_scores);
    }

    Ok(())
}

fn make_bm25_scorer(
    field: &str,
    term: &[u8],
    boost: f32,
    ctx: &ExecCtx<'_, '_>,
) -> QuorixResult<Bm25Scorer> {
    bm25_scorer_from_cache(field, term, boost, ctx.term_stat_cache, ctx.bm25)
}

/// Scorer of a `term` query, with the document frequency the query carries, if any.
fn term_scorer(
    q: &TermQuery,
    term_stat_cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    bm25: Bm25Params,
) -> QuorixResult<Bm25Scorer> {
    let term = q.value.as_term_string();
    bm25_scorer(
        &q.field,
        term.as_bytes(),
        q.doc_freq,
        q.boost,
        term_stat_cache,
        bm25,
    )
}

fn bm25_scorer_from_cache(
    field: &str,
    term: &[u8],
    boost: f32,
    term_stat_cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    bm25: Bm25Params,
) -> QuorixResult<Bm25Scorer> {
    bm25_scorer(field, term, None, boost, term_stat_cache, bm25)
}

fn bm25_scorer(
    field: &str,
    term: &[u8],
    own_doc_freq: Option<u64>,
    boost: f32,
    term_stat_cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    bm25: Bm25Params,
) -> QuorixResult<Bm25Scorer> {
    let key = (field.to_owned(), term.to_vec());
    let (field_stats, doc_freq) = term_stat_cache
        .get(&key)
        .copied()
        .unwrap_or_else(|| (ShardFieldStats::new(1, 1), 1));
    let safe_field = if field_stats.doc_count == 0 {
        ShardFieldStats::new(1, 1)
    } else {
        field_stats
    };
    let safe_df = own_doc_freq.unwrap_or(doc_freq).min(safe_field.doc_count);
    let stats = TermBm25Stats::new(safe_field, safe_df, boost);
    Bm25Scorer::new(bm25, stats)
}

fn resolve_analyzer_name(
    q: &MatchQuery,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> String {
    if let Some(name) = &q.analyzer {
        return name.clone();
    }
    for seg in segments {
        if let Some(fid) = seg.field_id_by_name(&q.field, sec)
            && let Some(info) = seg.field_info(fid, sec)
            && let Some(name) = &info.analyzer
        {
            return analyzers.search_name_for(name).to_owned();
        }
    }
    analyzers.default_search_name().to_owned()
}

fn analyze_query_tokens_with_pos(
    analyzers: &AnalyzerRegistry,
    analyzer_name: &str,
    text: &str,
) -> QuorixResult<Vec<(String, u32)>> {
    let analyzer = analyzers
        .resolve(analyzer_name)
        .map_err(|_| QuorixError::Parsing {
            reason: format!("unknown analyzer [{analyzer_name}]"),
            line: None,
            col: None,
            caused_by: None,
        })?;
    let mut scratch = AnalysisScratch::with_capacity(
        text.len(),
        16,
        analyzer.char_filter_count(),
        analyzer.token_filter_count(),
    );
    let mut stream = analyzer.pipeline(text, &mut scratch);
    let mut tokens = Vec::new();
    while let Some(tok) = stream.next_token() {
        tokens.push((tok.text.to_owned(), tok.pos_inc));
    }
    Ok(tokens)
}

fn analyze_query_text(
    analyzers: &AnalyzerRegistry,
    analyzer_name: &str,
    text: &str,
) -> QuorixResult<Vec<String>> {
    let analyzer = analyzers
        .resolve(analyzer_name)
        .map_err(|_| QuorixError::Parsing {
            reason: format!("unknown analyzer [{analyzer_name}]"),
            line: None,
            col: None,
            caused_by: None,
        })?;
    let mut scratch = AnalysisScratch::with_capacity(
        text.len(),
        16,
        analyzer.char_filter_count(),
        analyzer.token_filter_count(),
    );
    let mut stream = analyzer.pipeline(text, &mut scratch);
    let mut tokens = Vec::new();
    while let Some(tok) = stream.next_token() {
        tokens.push(tok.text.to_owned());
    }
    Ok(tokens)
}

/// Compiles an exact numeric/date `term` literal into a 1D [`BkdRangeQuery`] matching the
/// evaluator's conversion rules.
#[must_use]
pub fn numeric_term_to_bkd_exact(
    value: &TermValue,
    kind: quorix_index::BkdKeyKind,
) -> Option<BkdRangeQuery> {
    term_value_to_bkd_exact(value, kind)
}

/// Normalizes a numeric/date [`RangeQuery`] against `fid`'s field type (`float`, `half_float`,
/// `double`, `unsigned_long`, etc.), returning `(normalized_query, touches_zero)`.
///
/// Returns `None` when the range has a raw keyword bound, fails validation, or is empty after
/// `unsigned_long` rounding.
#[must_use]
pub fn normalize_range_for_segment(
    q: &RangeQuery,
    fid: quorix_common::FieldId,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> Option<(RangeQuery, bool)> {
    if range_has_keyword_bound(q) {
        return None;
    }
    let field_type = segment
        .field_info(fid, sec)
        .map(|fi| fi.field_type.as_str())?;
    let float_family = crate::float_lit::FloatFamily::from_field_type(field_type);
    let normalized = match float_family {
        Some(family) => crate::float_lit::normalize_range(family, q).ok()?,
        None if field_type == "unsigned_long" => crate::unsigned_lit::normalize_range(q)?,
        None => q.clone(),
    };
    let touches_zero = float_family.is_some() && crate::float_lit::range_touches_zero(&normalized);
    Some((normalized, touches_zero))
}

/// Returns `false` only when `query` is guaranteed to match zero documents in `segment` from
/// segment-level BKD `[min_packed, max_packed]` metadata without hiding any validation error.
///
/// `query` has to be lowered: its bounds are compared in the unit of the stored field.
///
/// Fails closed (returns `true`) whenever DLS is active, metadata is absent, any clause could
/// raise a validation error, or the query shape is not a pure conjunction of clean `term`/`range`
/// filters.
#[must_use]
pub fn query_can_match_segment(
    query: &Query,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> bool {
    let mut disjoint = false;
    if !check_query_segment_bounds(query, segment, sec, &mut disjoint) {
        return true;
    }
    !disjoint
}

fn clause_safe_for_segment_skip(
    clause: &Query,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> bool {
    match clause {
        Query::MatchAll(_) | Query::MatchNone(_) => true,
        Query::ConstantScore(q) => clause_safe_for_segment_skip(&q.filter, segment, sec),
        Query::Term(t) => {
            if float_clause_fails_validation(clause, segment, sec) {
                return false;
            }
            if let Some(fid) = segment.field_id_by_name(&t.field, sec)
                && segment
                    .field_info(fid, sec)
                    .is_some_and(|fi| matches!(fi.field_type.as_str(), "date" | "date_nanos"))
            {
                return matches!(t.value, TermValue::Int(_) | TermValue::Uint(_));
            }
            true
        }
        Query::Range(r) => {
            !(range_has_keyword_bound(r) || float_clause_fails_validation(clause, segment, sec))
        }
        Query::Bool(b) => b
            .must
            .iter()
            .chain(&b.filter)
            .chain(&b.should)
            .chain(&b.must_not)
            .all(|c| clause_safe_for_segment_skip(c, segment, sec)),
        _ => false,
    }
}

fn check_query_segment_bounds(
    query: &Query,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    disjoint: &mut bool,
) -> bool {
    match query {
        Query::MatchAll(_) => true,
        Query::MatchNone(_) => {
            *disjoint = true;
            true
        }
        Query::ConstantScore(q) => check_query_segment_bounds(&q.filter, segment, sec, disjoint),
        Query::Term(_) => clause_safe_for_segment_skip(query, segment, sec),
        Query::Range(r) => {
            if range_has_keyword_bound(r) || float_clause_fails_validation(query, segment, sec) {
                return false;
            }
            let Some(fid) = segment.field_id_by_name(&r.field, sec) else {
                *disjoint = true;
                return true;
            };
            let Some(field_type) = segment
                .field_info(fid, sec)
                .map(|fi| fi.field_type.as_str())
            else {
                return true;
            };
            if field_type == "date_nanos" {
                return true;
            }
            if field_type == "unsigned_long" && crate::unsigned_lit::normalize_range(r).is_none() {
                *disjoint = true;
                return true;
            }
            let Some((norm, touches_zero)) = normalize_range_for_segment(r, fid, segment, sec)
            else {
                return false;
            };
            if touches_zero {
                return true;
            }
            let Some(bkd) = segment.bkd_tree(fid, sec) else {
                return true;
            };
            let (Some(min_packed), Some(max_packed)) = (bkd.min_packed(), bkd.max_packed()) else {
                return true;
            };
            let Some(bkd_q) = norm.to_bkd_query(bkd.key_kind()) else {
                return true;
            };
            let Some((lo, hi)) = bkd_q.to_inclusive_u64() else {
                *disjoint = true;
                return true;
            };
            let seg_min = u64::from_be_bytes(min_packed);
            let seg_max = u64::from_be_bytes(max_packed);
            if hi < seg_min || lo > seg_max {
                *disjoint = true;
            }
            true
        }
        Query::Bool(b) => {
            if !b.should.is_empty()
                || !b
                    .must_not
                    .iter()
                    .all(|c| clause_safe_for_segment_skip(c, segment, sec))
            {
                return false;
            }
            let mut ok = true;
            for c in b.must.iter().chain(&b.filter) {
                if !check_query_segment_bounds(c, segment, sec, disjoint) {
                    ok = false;
                }
            }
            ok
        }
        _ => false,
    }
}

fn term_value_to_bkd_exact(
    value: &TermValue,
    kind: quorix_index::BkdKeyKind,
) -> Option<BkdRangeQuery> {
    match kind {
        quorix_index::BkdKeyKind::I64 => integral_literal(value)
            .and_then(|v| i64::try_from(v).ok())
            .map(BkdRangeQuery::exact_i64),
        quorix_index::BkdKeyKind::U64 => integral_literal(value)
            .and_then(|v| u64::try_from(v).ok())
            .map(BkdRangeQuery::exact_u64),
        quorix_index::BkdKeyKind::F64 => match value {
            TermValue::Float(v) => Some(BkdRangeQuery::exact_f64(*v)),
            TermValue::Int(v) => Some(BkdRangeQuery::exact_f64(*v as f64)),
            TermValue::Uint(v) => Some(BkdRangeQuery::exact_f64(*v as f64)),
            TermValue::String(s) => s.parse::<f64>().ok().map(BkdRangeQuery::exact_f64),
            TermValue::Bool(_) => None,
        },
        quorix_index::BkdKeyKind::DateMillis => match value {
            TermValue::Int(v) => Some(BkdRangeQuery::exact_date_millis(*v)),
            TermValue::String(s) => quorix_index::parse_strict_date_optional_time(s)
                .or_else(|| quorix_index::parse_slash_date(s))
                .or_else(|| quorix_index::parse_explicit_date_epoch_millis(s))
                .map(BkdRangeQuery::exact_date_millis),
            TermValue::Uint(_) | TermValue::Float(_) | TermValue::Bool(_) => None,
        },
    }
}

/// Exact match on a `float` / `half_float` / `double` field for a literal already converted to
/// the stored value. Equality is bitwise so `-0.0` and `+0.0` stay distinct, like Lucene points;
/// the BKD keys canonicalize the two zeros, so a zero target is answered from doc values.
#[allow(clippy::too_many_arguments)]
fn eval_float_family_term_window(
    fid: quorix_common::FieldId,
    target: f64,
    boost: f32,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    ctx: &mut ExecCtx<'_, '_>,
) -> QuorixResult<()> {
    let dv = ctx
        .segment
        .doc_values(fid, ctx.sec)
        .filter(|dv| dv.raw_column_kind() == ColumnKind::NumericF64);
    let bkd = if target == 0.0 && dv.is_some() {
        None
    } else {
        ctx.segment.bkd_tree(fid, ctx.sec)
    };
    if let Some(bkd) = bkd {
        let bkd_q = BkdRangeQuery::exact_f64(target);
        let mut win = [0_u64; MICRO_BATCH_WORDS];
        let bkd_stats = bkd.intersect_range_window_1024(&bkd_q, base_doc, &mut win)?;
        ctx.stats.bkd_cells_visited = ctx
            .stats
            .bkd_cells_visited
            .saturating_add(bkd_stats.leaves_visited);
        let mut mask = SelectionMask::from_words(win);
        mask.and_assign(active_mask);
        *out_mask = mask;
    } else if let Some(dv) = dv {
        let bits = target.to_bits();
        dv.for_each_batch_1024_f64(base_doc, active_mask.as_words(), |doc_id, vals| {
            if vals.iter().any(|v| v.to_bits() == bits) {
                out_mask.set((doc_id - base_doc) as usize);
            }
        })?;
    }
    if needs_score && boost != 0.0 && !out_mask.is_empty() {
        out_scores.add_assign_const_masked(out_mask, boost);
    }
    Ok(())
}

/// Full-segment doc values scan with a scalar predicate (used where the SIMD range kernels and
/// the BKD keys cannot express the required comparison).
fn eval_doc_values_f64_predicate_bitset(
    dv: &ScopedDocValues<'_>,
    max_doc: u32,
    pred: impl Fn(f64) -> bool,
) -> QuorixResult<FixedBitset> {
    let mut bitset = FixedBitset::new_empty(max_doc);
    let all_active = SelectionMask::new_all();
    let mut base_doc = 0_u32;
    while base_doc < max_doc {
        dv.for_each_batch_1024_f64(base_doc, all_active.as_words(), |doc_id, vals| {
            if doc_id < max_doc && vals.iter().any(|&v| pred(v)) {
                bitset.set(doc_id);
            }
        })?;
        let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
            break;
        };
        base_doc = next;
    }
    Ok(bitset)
}

fn eval_doc_values_term_window(
    dv: &ScopedDocValues<'_>,
    value: &TermValue,
    base_doc: u32,
    active_mask: &SelectionMask,
    out_mask: &mut SelectionMask,
) -> QuorixResult<()> {
    match dv.raw_column_kind() {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            let target = integral_literal(value)
                .and_then(|v| i64::try_from(v).ok())
                .or_else(|| match value {
                    TermValue::String(s) => quorix_index::parse_strict_date_optional_time(s),
                    _ => None,
                });
            if let Some(t) = target {
                dv.for_each_batch_1024_i64(base_doc, active_mask.as_words(), |doc_id, vals| {
                    if vals.contains(&t) {
                        out_mask.set((doc_id - base_doc) as usize);
                    }
                })?;
            }
        }
        ColumnKind::NumericU64 => {
            let target = integral_literal(value).and_then(|v| u64::try_from(v).ok());
            if let Some(t) = target {
                dv.for_each_batch_1024_u64(base_doc, active_mask.as_words(), |doc_id, vals| {
                    if vals.contains(&t) {
                        out_mask.set((doc_id - base_doc) as usize);
                    }
                })?;
            }
        }
        ColumnKind::NumericF64 => {
            let target = match value {
                TermValue::Float(v) => Some(*v),
                TermValue::Int(v) => Some(*v as f64),
                TermValue::Uint(v) => Some(*v as f64),
                TermValue::String(s) => s.parse::<f64>().ok(),
                _ => None,
            };
            if let Some(t) = target {
                dv.for_each_batch_1024_f64(base_doc, active_mask.as_words(), |doc_id, vals| {
                    if vals.contains(&t) {
                        out_mask.set((doc_id - base_doc) as usize);
                    }
                })?;
            }
        }
        ColumnKind::Boolean => {
            let target = match value {
                TermValue::Bool(b) => Some(*b),
                TermValue::String(s) => match s.as_str() {
                    "true" => Some(true),
                    "false" => Some(false),
                    _ => None,
                },
                _ => None,
            };
            if let Some(t) = target {
                dv.for_each_batch_1024_bool(base_doc, active_mask.as_words(), |doc_id, vals| {
                    if vals.contains(&t) {
                        out_mask.set((doc_id - base_doc) as usize);
                    }
                })?;
            }
        }
        ColumnKind::SortedKeyword => {
            let term = value.as_term_string();
            if let Some(target_ord) = dv.lookup_term(term.as_bytes())? {
                dv.for_each_batch_1024_ordinals(
                    base_doc,
                    active_mask.as_words(),
                    |doc_id, ord| {
                        if ord == target_ord {
                            out_mask.set((doc_id - base_doc) as usize);
                        }
                    },
                )?;
            }
        }
    }
    Ok(())
}

fn eval_doc_values_exists_window(
    dv: &ScopedDocValues<'_>,
    base_doc: u32,
    active_mask: &SelectionMask,
    out_mask: &mut SelectionMask,
) -> QuorixResult<()> {
    match dv.raw_column_kind() {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            dv.for_each_batch_1024_i64(base_doc, active_mask.as_words(), |doc_id, vals| {
                if !vals.is_empty() {
                    out_mask.set((doc_id - base_doc) as usize);
                }
            })?;
        }
        ColumnKind::NumericU64 => {
            dv.for_each_batch_1024_u64(base_doc, active_mask.as_words(), |doc_id, vals| {
                if !vals.is_empty() {
                    out_mask.set((doc_id - base_doc) as usize);
                }
            })?;
        }
        ColumnKind::NumericF64 => {
            dv.for_each_batch_1024_f64(base_doc, active_mask.as_words(), |doc_id, vals| {
                if !vals.is_empty() {
                    out_mask.set((doc_id - base_doc) as usize);
                }
            })?;
        }
        ColumnKind::Boolean => {
            dv.for_each_batch_1024_bool(base_doc, active_mask.as_words(), |doc_id, vals| {
                if !vals.is_empty() {
                    out_mask.set((doc_id - base_doc) as usize);
                }
            })?;
        }
        ColumnKind::SortedKeyword => {
            dv.for_each_batch_1024_ordinals(base_doc, active_mask.as_words(), |doc_id, _ord| {
                out_mask.set((doc_id - base_doc) as usize);
            })?;
        }
    }
    Ok(())
}

fn eval_doc_values_range_window(
    dv: &ScopedDocValues<'_>,
    q: &RangeQuery,
    base_doc: u32,
    active_mask: &SelectionMask,
    out_mask: &mut SelectionMask,
) -> QuorixResult<()> {
    let mut win = [0_u64; MICRO_BATCH_WORDS];
    match dv.raw_column_kind() {
        ColumnKind::NumericI64 => {
            let (lo, lo_inc) = split_range_bound(&q.lower, crate::dsl::RangeValue::as_i64);
            let (hi, hi_inc) = split_range_bound(&q.upper, crate::dsl::RangeValue::as_i64);
            dv.eval_range_1024_i64(
                base_doc,
                active_mask.as_words(),
                lo,
                hi,
                lo_inc,
                hi_inc,
                &mut win,
            )?;
        }
        ColumnKind::DateMillis => {
            let (lo, lo_inc) = split_range_bound(&q.lower, crate::dsl::RangeValue::as_date_millis);
            let (hi, hi_inc) = split_range_bound(&q.upper, crate::dsl::RangeValue::as_date_millis);
            dv.eval_range_1024_i64(
                base_doc,
                active_mask.as_words(),
                lo,
                hi,
                lo_inc,
                hi_inc,
                &mut win,
            )?;
        }
        ColumnKind::NumericU64 => {
            let (lo, lo_inc) = split_range_bound(&q.lower, crate::dsl::RangeValue::as_u64);
            let (hi, hi_inc) = split_range_bound(&q.upper, crate::dsl::RangeValue::as_u64);
            dv.eval_range_1024_u64(
                base_doc,
                active_mask.as_words(),
                lo,
                hi,
                lo_inc,
                hi_inc,
                &mut win,
            )?;
        }
        ColumnKind::NumericF64 => {
            let (lo, lo_inc) = split_range_bound(&q.lower, crate::dsl::RangeValue::as_f64);
            let (hi, hi_inc) = split_range_bound(&q.upper, crate::dsl::RangeValue::as_f64);
            dv.eval_range_1024_f64(
                base_doc,
                active_mask.as_words(),
                lo,
                hi,
                lo_inc,
                hi_inc,
                &mut win,
            )?;
        }
        ColumnKind::Boolean | ColumnKind::SortedKeyword => {}
    }
    *out_mask = SelectionMask::from_words(win);
    Ok(())
}

fn split_range_bound<T>(
    bound: &RangeBound,
    convert: impl FnOnce(&crate::dsl::RangeValue) -> Option<T>,
) -> (Option<T>, bool) {
    match bound {
        RangeBound::Unbounded => (None, true),
        RangeBound::Included(v) => (convert(v), true),
        RangeBound::Excluded(v) => (convert(v), false),
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_keyword_term_dict_range_window(
    dict: &ScopedTermDict<'_>,
    postings: ScopedPostings<'_>,
    lower: &RangeBound,
    upper: &RangeBound,
    max_doc: u32,
    base_doc: u32,
    active_mask: &SelectionMask,
    out_mask: &mut SelectionMask,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    let lo_bytes = match lower {
        RangeBound::Unbounded => None,
        RangeBound::Included(v) => Some((v.as_keyword_string().into_owned().into_bytes(), true)),
        RangeBound::Excluded(v) => Some((v.as_keyword_string().into_owned().into_bytes(), false)),
    };
    let hi_bytes = match upper {
        RangeBound::Unbounded => None,
        RangeBound::Included(v) => Some((v.as_keyword_string().into_owned().into_bytes(), true)),
        RangeBound::Excluded(v) => Some((v.as_keyword_string().into_owned().into_bytes(), false)),
    };

    let mut remaining = *active_mask;
    let mut iter = dict.iter_all();
    while let Some((term, meta)) = iter.next_ref()? {
        if remaining.is_empty() {
            break;
        }
        if let Some((ref lo, inc)) = lo_bytes {
            match term.cmp(lo.as_slice()) {
                std::cmp::Ordering::Less => continue,
                std::cmp::Ordering::Equal if !inc => continue,
                _ => {}
            }
        }
        if let Some((ref hi, inc)) = hi_bytes {
            match term.cmp(hi.as_slice()) {
                std::cmp::Ordering::Greater => break,
                std::cmp::Ordering::Equal if !inc => break,
                _ => {}
            }
        }
        let mut sub_mask = SelectionMask::new_empty();
        let mut dummy = ScoreBuffer::new();
        eval_posting_term_window(
            &postings,
            &meta,
            max_doc,
            base_doc,
            &remaining,
            None,
            None,
            &mut sub_mask,
            &mut dummy,
            stats,
        )?;
        out_mask.or_assign(&sub_mask);
        remaining.and_not_assign(&sub_mask);
    }
    Ok(())
}

fn parse_ip_range_bound(bound: &RangeBound) -> QuorixResult<Option<([u8; 16], bool)>> {
    match bound {
        RangeBound::Unbounded => Ok(None),
        RangeBound::Included(v) => {
            let s = v.as_keyword_string();
            let addr: std::net::IpAddr = s.parse().map_err(|_| {
                QuorixError::query_creation_failed(QuorixError::IllegalArgument {
                    reason: format!("'{s}' is not an IP string literal."),
                })
            })?;
            Ok(Some((quorix_index::encode_ip_key(addr), true)))
        }
        RangeBound::Excluded(v) => {
            let s = v.as_keyword_string();
            let addr: std::net::IpAddr = s.parse().map_err(|_| {
                QuorixError::query_creation_failed(QuorixError::IllegalArgument {
                    reason: format!("'{s}' is not an IP string literal."),
                })
            })?;
            Ok(Some((quorix_index::encode_ip_key(addr), false)))
        }
    }
}

fn eval_ip_bkd_bounds_window(
    nd: &quorix_index::ScopedBkdNdReader<'_>,
    q_lo: u128,
    q_hi: u128,
    base_doc: u32,
    active_mask: &SelectionMask,
    out_mask: &mut SelectionMask,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    let mut win = [0_u64; MICRO_BATCH_WORDS];
    let bkd_stats = nd.intersect_query_window_1024(
        base_doc,
        |min_b, max_b| {
            let (Ok(lo), Ok(hi)) = (<[u8; 16]>::try_from(min_b), <[u8; 16]>::try_from(max_b))
            else {
                return quorix_index::PointRelation::CellOutsideQuery;
            };
            let cell_lo = u128::from_be_bytes(lo);
            let cell_hi = u128::from_be_bytes(hi);
            if cell_hi < q_lo || cell_lo > q_hi {
                quorix_index::PointRelation::CellOutsideQuery
            } else if cell_lo >= q_lo && cell_hi <= q_hi {
                quorix_index::PointRelation::CellInsideQuery
            } else {
                quorix_index::PointRelation::CellCrossesQuery
            }
        },
        |key| {
            let Ok(bytes) = <[u8; 16]>::try_from(key) else {
                return false;
            };
            let k = u128::from_be_bytes(bytes);
            k >= q_lo && k <= q_hi
        },
        &mut win,
    )?;
    stats.bkd_cells_visited = stats
        .bkd_cells_visited
        .saturating_add(bkd_stats.leaves_visited);
    let mut mask = SelectionMask::from_words(win);
    mask.and_assign(active_mask);
    *out_mask = mask;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_ip_term_dict_range_window(
    dict: &ScopedTermDict<'_>,
    postings: ScopedPostings<'_>,
    lo_key: Option<([u8; 16], bool)>,
    hi_key: Option<([u8; 16], bool)>,
    max_doc: u32,
    base_doc: u32,
    active_mask: &SelectionMask,
    out_mask: &mut SelectionMask,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    let mut remaining = *active_mask;
    let mut iter = dict.iter_all();
    while let Some((term, meta)) = iter.next_ref()? {
        if remaining.is_empty() {
            break;
        }
        let Ok(s) = std::str::from_utf8(term) else {
            continue;
        };
        let Ok(addr) = s.parse::<std::net::IpAddr>() else {
            continue;
        };
        let key = quorix_index::encode_ip_key(addr);
        if let Some((lo, inc)) = lo_key {
            match key.cmp(&lo) {
                std::cmp::Ordering::Less => continue,
                std::cmp::Ordering::Equal if !inc => continue,
                _ => {}
            }
        }
        if let Some((hi, inc)) = hi_key {
            match key.cmp(&hi) {
                std::cmp::Ordering::Greater => continue,
                std::cmp::Ordering::Equal if !inc => continue,
                _ => {}
            }
        }
        let mut sub_mask = SelectionMask::new_empty();
        let mut dummy = ScoreBuffer::new();
        eval_posting_term_window(
            &postings,
            &meta,
            max_doc,
            base_doc,
            &remaining,
            None,
            None,
            &mut sub_mask,
            &mut dummy,
            stats,
        )?;
        out_mask.or_assign(&sub_mask);
        remaining.and_not_assign(&sub_mask);
    }
    Ok(())
}

// ============================================================================
// Top-K routing (Block-Max WAND / MaxScore bulk / exhaustive)
// ============================================================================

/// Disjunction execution strategy chosen by [`execute_top_k_on_shard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisjunctionStrategy {
    /// Pivot-driven Block-Max WAND (`1..=BMW_MAX_TERMS` clauses).
    BlockMaxWand,
    /// 1024-doc windowed MaxScore (`> BMW_MAX_TERMS` clauses).
    MaxScoreBulk,
    /// Existing vectorized micro-batch engine (zero pruning).
    Exhaustive,
}

/// Pre-optimized shard query plan with cached shard-level BM25 term statistics.
///
/// Designed to be prepared once per shard search and shared across concurrent per-segment tasks
/// running on the `search` CPU pool (`quorix-search`).
#[derive(Debug, Clone)]
pub struct PreparedShardPlan {
    plan: Query,
    bm25: Bm25Params,
    field_stat_cache: HashMap<String, ShardFieldStats>,
    term_stat_cache: HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    seg_term_metas: FastHashMap<SegTermMetaKey, Option<TermMeta>>,
    /// The query before its lowering, kept for explanations.
    request: Option<Box<Query>>,
    /// The only document that is looked at, when there is one.
    only_doc: Option<u32>,
    /// Optional circuit breaker registry used to account for expanded-term document bitsets.
    breakers: Option<CircuitBreakerRegistry>,
    /// Effective `indices.query.bool.max_clause_count` captured when the plan was prepared so
    /// concurrent segment worker threads enforce the same limit.
    max_clause_count: usize,
    /// Target nesting level that top-level `nested` queries inside this plan climb to (`0` =
    /// root documents).
    nested_target_level: usize,
}

type FieldStatCache = HashMap<String, ShardFieldStats>;
type TermStatCache = HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>;

impl PreparedShardPlan {
    /// Optimizes `query` (when `options.enable_cbo` is `true`) and caches shard-level BM25
    /// statistics across `segments`.
    pub fn prepare(
        query: &Query,
        segments: &[&dyn SegmentReader],
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        options: QueryExecOptions,
    ) -> QuorixResult<Self> {
        Self::prepare_with_stats(query, segments, segments, sec, analyzers, options)
    }

    /// Like [`Self::prepare`], with the statistics taken from `stats_segments`, which holds the
    /// segments of all indices of a search when their statistics are shared.
    pub fn prepare_with_stats(
        query: &Query,
        segments: &[&dyn SegmentReader],
        stats_segments: &[&dyn SegmentReader],
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        options: QueryExecOptions,
    ) -> QuorixResult<Self> {
        let mut shard_stats = ShardStatsView::from_segments(stats_segments, sec)
            .with_similarity_from(segments, stats_segments);
        Self::prepare_with_view(query, segments, &mut shard_stats, sec, analyzers, options)
    }

    /// Like [`Self::prepare`], with pre-collected cluster-wide statistics for
    /// `dfs_query_then_fetch`.
    pub fn prepare_with_global_stats(
        query: &Query,
        segments: &[&dyn SegmentReader],
        global_stats: &GlobalDfsStats,
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        options: QueryExecOptions,
    ) -> QuorixResult<Self> {
        let mut shard_stats = ShardStatsView::from_global_stats(segments, sec, global_stats);
        Self::prepare_with_view(query, segments, &mut shard_stats, sec, analyzers, options)
    }

    fn prepare_with_view(
        query: &Query,
        segments: &[&dyn SegmentReader],
        shard_stats: &mut ShardStatsView<'_>,
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        options: QueryExecOptions,
    ) -> QuorixResult<Self> {
        let rewritten_opt = if options.knn_checked {
            None
        } else {
            let cancel = CancellationToken::new();
            crate::knn_rewrite::rewrite_knn_if_needed(
                query,
                &crate::knn_rewrite::KnnRewriteContext {
                    segments,
                    sec,
                    analyzers,
                    cancel: &cancel,
                    breakers: None,
                    keep_explain_meta: false,
                    index_ef_search: None,
                },
            )?
        };
        let effective_query = rewritten_opt.as_ref().unwrap_or(query);
        let optimized = if options.enable_cbo {
            optimize_query(effective_query.clone(), shard_stats)
        } else {
            effective_query.clone()
        };
        shard_stats.bm25 = options.bm25;
        let plan = fold_plan_boosts(
            lower_multi_field_queries(optimized, shard_stats, segments, sec, analyzers)?,
            segments,
            sec,
            analyzers,
        );
        Self::from_lowered(plan, shard_stats, segments, sec, analyzers, options.bm25)
    }

    pub(crate) fn from_lowered(
        plan: Query,
        shard_stats: &mut ShardStatsView<'_>,
        segments: &[&dyn SegmentReader],
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        bm25: Bm25Params,
    ) -> QuorixResult<Self> {
        let mut field_stat_cache: HashMap<String, ShardFieldStats> = HashMap::new();
        let mut term_stat_cache: HashMap<(String, Vec<u8>), (ShardFieldStats, u64)> =
            HashMap::new();
        collect_plan_stats(
            &plan,
            shard_stats,
            segments,
            sec,
            analyzers,
            &mut field_stat_cache,
            &mut term_stat_cache,
        )?;
        apply_shard_stats(&mut field_stat_cache, &mut term_stat_cache);
        let seg_term_metas = std::mem::take(&mut shard_stats.seg_term_metas);
        Ok(Self {
            plan,
            bm25,
            field_stat_cache,
            term_stat_cache,
            seg_term_metas,
            request: None,
            only_doc: None,
            breakers: None,
            max_clause_count: current_bool_max_clause_count(),
            nested_target_level: 0,
        })
    }

    /// Attaches a circuit breaker registry so expanded-term bitsets are billed to
    /// [`BreakerKind::Request`].
    #[must_use]
    pub fn with_breakers(mut self, breakers: Option<CircuitBreakerRegistry>) -> Self {
        self.breakers = breakers;
        self
    }

    /// Controls the target nesting level that top-level `nested` queries inside this plan climb
    /// to (`0` = root documents).
    #[must_use]
    pub(crate) fn with_nested_target_level(mut self, target_level: usize) -> Self {
        self.nested_target_level = target_level;
        self
    }

    pub(crate) fn resolve_segment<'seg>(
        &self,
        segment: &'seg dyn SegmentReader,
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        needs_score: bool,
        cancel: Option<&CancellationToken>,
    ) -> QuorixResult<ResolvedSegmentPlan<'seg>> {
        let resolved = ResolvedSegmentPlan::resolve(
            &self.plan,
            segment,
            sec,
            analyzers,
            needs_score,
            &self.term_stat_cache,
            &self.seg_term_metas,
            self.bm25,
            cancel,
            self.breakers.as_ref(),
        )?;
        Ok(resolved.with_nested_target_level(self.nested_target_level))
    }

    /// Returns the CBO-optimized query AST executed against each segment.
    #[must_use]
    pub const fn optimized_query(&self) -> &Query {
        &self.plan
    }

    /// Returns the BM25 parameters bound to this plan.
    #[must_use]
    pub const fn bm25(&self) -> Bm25Params {
        self.bm25
    }

    /// Like [`Self::prepare`], with the clauses and boosts left where the request has them. The
    /// explanation of a score is written from this form.
    pub fn prepare_unfolded(
        query: &Query,
        segments: &[&dyn SegmentReader],
        stats_segments: &[&dyn SegmentReader],
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        bm25: Bm25Params,
    ) -> QuorixResult<Self> {
        let mut shard_stats = ShardStatsView::from_segments(stats_segments, sec)
            .with_similarity_from(segments, stats_segments);
        Self::prepare_unfolded_with_view(query, segments, &mut shard_stats, sec, analyzers, bm25)
    }

    /// Like [`Self::prepare_unfolded`], with pre-collected cluster-wide statistics.
    pub fn prepare_unfolded_with_global_stats(
        query: &Query,
        segments: &[&dyn SegmentReader],
        global_stats: &GlobalDfsStats,
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        bm25: Bm25Params,
    ) -> QuorixResult<Self> {
        let mut shard_stats = ShardStatsView::from_global_stats(segments, sec, global_stats);
        Self::prepare_unfolded_with_view(query, segments, &mut shard_stats, sec, analyzers, bm25)
    }

    fn prepare_unfolded_with_view(
        query: &Query,
        segments: &[&dyn SegmentReader],
        shard_stats: &mut ShardStatsView<'_>,
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        bm25: Bm25Params,
    ) -> QuorixResult<Self> {
        shard_stats.bm25 = bm25;
        let rewritten_opt = if crate::join_scope::contains_knn(query) {
            let cancel = CancellationToken::new();
            Some(crate::knn_rewrite::rewrite_knn_on_shard(
                query.clone(),
                &crate::knn_rewrite::KnnRewriteContext {
                    segments,
                    sec,
                    analyzers,
                    cancel: &cancel,
                    breakers: None,
                    keep_explain_meta: true,
                    index_ef_search: None,
                },
            )?)
        } else {
            None
        };
        let effective_query = rewritten_opt.as_ref().unwrap_or(query);
        let plan = lower_multi_field_queries(
            effective_query.clone(),
            shard_stats,
            segments,
            sec,
            analyzers,
        )?;
        let mut plan = Self::from_lowered(plan, shard_stats, segments, sec, analyzers, bm25)?;
        plan.request = Some(Box::new(effective_query.clone()));
        Ok(plan)
    }

    /// The query that [`Self::prepare_unfolded`] was called with.
    #[must_use]
    pub fn requested_query(&self) -> &Query {
        self.request.as_deref().unwrap_or(&self.plan)
    }

    /// Score of one clause of this plan for one document of `segment`, with the statistics of the
    /// plan; `None` when the clause does not match.
    pub fn score_clause(
        &self,
        clause: Query,
        segment: &dyn SegmentReader,
        doc_id: u32,
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
    ) -> QuorixResult<Option<f32>> {
        let single = Self {
            plan: clause,
            bm25: self.bm25,
            field_stat_cache: self.field_stat_cache.clone(),
            term_stat_cache: self.term_stat_cache.clone(),
            seg_term_metas: self.seg_term_metas.clone(),
            request: None,
            only_doc: Some(doc_id),
            breakers: self.breakers.clone(),
            max_clause_count: self.max_clause_count,
            nested_target_level: self.nested_target_level,
        };
        let window = doc_id as usize / MICRO_BATCH_DOCS;
        let rel = doc_id as usize % MICRO_BATCH_DOCS;
        let mut found = None;
        single.eval_segment_window_range_public(
            segment,
            0,
            window,
            window + 1,
            sec,
            analyzers,
            &CancellationToken::new(),
            true,
            |_, mask, scores| {
                if mask.is_set(rel) {
                    found = Some(scores.0[rel]);
                }
                Ok(())
            },
        )?;
        Ok(found)
    }

    /// Statistics of the fields and terms of this plan.
    pub(crate) const fn statistics(&self) -> (&FieldStatCache, &TermStatCache) {
        (&self.field_stat_cache, &self.term_stat_cache)
    }

    /// Returns the cached shard-level `(field_stats, doc_freq)` for `(field, term)`, if present.
    #[must_use]
    pub fn cached_term_stats(&self, field: &str, term: &[u8]) -> Option<(ShardFieldStats, u64)> {
        self.term_stat_cache
            .get(&(field.to_owned(), term.to_vec()))
            .copied()
    }

    /// Returns the cached shard-level or DFS `(field_stats, idf_sum)` for a span query, if present.
    #[must_use]
    pub fn cached_span_stats(&self, q: &crate::dsl::SpanQuery) -> Option<(ShardFieldStats, f64)> {
        self.term_stat_cache
            .get(&(crate::span::span_sum_key(q), Vec::new()))
            .map(|&(fs, bits)| (fs, f64::from_bits(bits)))
    }

    /// Whole-segment match set of this plan as a bitset of live, DLS-permitted documents, built
    /// from the cached filter bitsets without evaluating any window.
    ///
    /// Returns `Ok(None)` when the plan is not a pure range / term / `match_all` filter
    /// combination, needs scores or per-hit state, or a clause must run through the window
    /// evaluator. The set equals the union of the windows [`Self::eval_segment_windows`] reports.
    /// Errors a clause raises are returned as is; callers that need the window evaluator's
    /// error behavior retry through it.
    pub fn segment_match_bitset(
        &self,
        segment: &dyn SegmentReader,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<Arc<FixedBitset>>> {
        if query_needs_scored_execution(&self.plan) {
            return Ok(None);
        }
        let priv_token =
            InternalSystemPrivilege::acquire_audited_internal("quorix-query::match_bitset");
        let max_doc = segment.doc_count_internal(&priv_token);
        let live_docs = segment.effective_live_docs(sec);
        let len_bits = max_doc.max(live_docs.max_doc());
        if max_doc == 0 {
            return Ok(Some(Arc::new(FixedBitset::new_empty(len_bits))));
        }
        let mut stats = QueryExecutionStats::default();
        let Some(set) = fast_filter_set(&self.plan, segment, sec, max_doc, &mut stats)? else {
            return Ok(None);
        };
        Ok(Some(materialize_fast_set(
            set, &live_docs, max_doc, len_bits,
        )?))
    }

    /// Returns the exact constant score produced by every matching document, or `None` when scores
    /// vary by document (or cannot be proven finite and non-negative).
    #[must_use]
    pub fn constant_score(&self) -> Option<f32> {
        query_constant_score(&self.plan)
    }

    /// Returns `Some(boost)` when the optimized plan is an unfiltered `match_all` query with a
    /// finite non-negative boost.
    #[must_use]
    pub fn unfiltered_match_all_boost(&self) -> Option<f32> {
        match &self.plan {
            Query::MatchAll(q) if q.boost.is_finite() && q.boost >= 0.0 => Some(q.boost),
            _ => None,
        }
    }

    /// Counts matching live documents for pure `match_all` / `match_none` / `range` filter plans
    /// using segment bounds or the BKD tree when exact, returning `Ok(None)` when window
    /// evaluation is required.
    pub fn fast_filter_count(
        &self,
        segment: &dyn SegmentReader,
        sec: &SecurityContext,
    ) -> QuorixResult<Option<u64>> {
        if query_needs_scored_execution(&self.plan) {
            return Ok(None);
        }
        let live = segment.effective_live_docs(sec);
        let max_doc = live.max_doc();
        if max_doc == 0 {
            return Ok(Some(0));
        }
        fast_query_count(&self.plan, segment, sec, &live)
    }

    /// Streams 1024-doc micro-batch matches for `segment`, polling `cancel` at every 1024-doc
    /// window boundary before evaluating the window.
    pub fn eval_segment_windows(
        &self,
        segment: &dyn SegmentReader,
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        needs_score: bool,
        cancel: Option<&CancellationToken>,
        on_window: impl FnMut(u32, &SelectionMask, &ScoreBuffer) -> QuorixResult<()>,
    ) -> QuorixResult<QueryExecutionStats> {
        let priv_token =
            InternalSystemPrivilege::acquire_audited_internal("quorix-query::prepared_windows");
        let max_doc = segment.doc_count_internal(&priv_token);
        let window_count = (max_doc as usize).div_ceil(MICRO_BATCH_DOCS);
        self.eval_segment_window_range(
            segment,
            sec,
            analyzers,
            needs_score,
            cancel,
            0,
            window_count,
            None,
            None,
            None,
            None,
            on_window,
        )
    }

    /// Public wrapper over [`Self::eval_segment_window_range`] for intra-segment parallel
    /// execution of a contiguous window range `[start_win..end_win)`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_segment_window_range_public<F>(
        &self,
        segment: &dyn SegmentReader,
        seg_idx: usize,
        start_win: usize,
        end_win: usize,
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        cancel: &CancellationToken,
        need_scores: bool,
        on_window: F,
    ) -> QuorixResult<QueryExecutionStats>
    where
        F: FnMut(u32, &SelectionMask, &ScoreBuffer) -> QuorixResult<()>,
    {
        let _ = seg_idx;
        self.eval_segment_window_range(
            segment,
            sec,
            analyzers,
            need_scores,
            Some(cancel),
            start_win,
            end_win,
            None,
            None,
            None,
            None,
            on_window,
        )
    }

    /// Evaluates each feature of `sltr` for the requested `(segment_index, doc_id)` pairs.
    /// Returns one `Vec<f32>` per doc in the order of `docs`, with `f32::NAN` for unmatched or
    /// inactive features.
    ///
    /// # Errors
    ///
    /// Returns an error if a feature query fails to prepare or execute.
    pub fn eval_sltr_features(
        sltr: &crate::sltr::SltrQuery,
        segments: &[&dyn SegmentReader],
        docs: &[(usize, u32)],
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        cancel: &CancellationToken,
    ) -> QuorixResult<Vec<Vec<f32>>> {
        let count = sltr.model.features.len();
        let mut out = vec![vec![f32::NAN; count]; docs.len()];
        if docs.is_empty() || count == 0 {
            return Ok(out);
        }
        let mut windows: std::collections::BTreeMap<(usize, usize), Vec<usize>> =
            std::collections::BTreeMap::new();
        for (pos, &(seg_idx, doc_id)) in docs.iter().enumerate() {
            windows
                .entry((seg_idx, doc_id as usize / MICRO_BATCH_DOCS))
                .or_default()
                .push(pos);
        }
        for (at, feature) in sltr.model.features.iter().enumerate() {
            if let Some(query) = &feature.query {
                let rewritten_opt = crate::knn_rewrite::rewrite_knn_if_needed(
                    query,
                    &crate::knn_rewrite::KnnRewriteContext {
                        segments,
                        sec,
                        analyzers,
                        cancel,
                        breakers: None,
                        keep_explain_meta: false,
                        index_ef_search: None,
                    },
                )?;
                let plan = PreparedShardPlan::prepare(
                    rewritten_opt.as_ref().unwrap_or(query),
                    segments,
                    sec,
                    analyzers,
                    QueryExecOptions {
                        knn_checked: true,
                        ..QueryExecOptions::default()
                    },
                )?;
                let factor = if feature.is_script { 1.0 } else { sltr.boost };
                for ((seg_idx, win), positions) in &windows {
                    let Some(segment) = segments.get(*seg_idx) else {
                        continue;
                    };
                    plan.eval_segment_window_range_public(
                        *segment,
                        *seg_idx,
                        *win,
                        *win + 1,
                        sec,
                        analyzers,
                        cancel,
                        true,
                        |base_doc, mask, scores| {
                            for &pos in positions {
                                let doc_id = docs[pos].1;
                                if let Some(rel) = doc_id.checked_sub(base_doc)
                                    && (rel as usize) < MICRO_BATCH_DOCS
                                    && mask.is_set(rel as usize)
                                {
                                    out[pos][at] = scores.0[rel as usize] * factor;
                                }
                            }
                            Ok(())
                        },
                    )?;
                }
            } else if let Some(expr) = &feature.derived {
                for row in &mut out {
                    row[at] = expr.eval(&row[..at]);
                }
            }
        }
        Ok(out)
    }

    /// Like [`Self::eval_segment_window_range_public`], but `window_gate` is consulted with the
    /// first doc id of every window before any posting, filter or score state of that window is
    /// touched, so callers can skip a single window or stop the whole range cheaply.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_segment_window_range_gated<F>(
        &self,
        segment: &dyn SegmentReader,
        seg_idx: usize,
        start_win: usize,
        end_win: usize,
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        cancel: &CancellationToken,
        need_scores: bool,
        window_gate: Option<&mut dyn FnMut(u32) -> WindowGate>,
        on_window: F,
    ) -> QuorixResult<QueryExecutionStats>
    where
        F: FnMut(u32, &SelectionMask, &ScoreBuffer) -> QuorixResult<()>,
    {
        let _ = seg_idx;
        self.eval_segment_window_range(
            segment,
            sec,
            analyzers,
            need_scores,
            Some(cancel),
            start_win,
            end_win,
            None,
            None,
            None,
            window_gate,
            on_window,
        )
    }

    /// Like [`Self::eval_segment_window_range_gated`], additionally forwarding a shared
    /// [`ScorePruning`] state so non-competitive scored windows can be skipped.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_segment_window_range_gated_pruned<F>(
        &self,
        segment: &dyn SegmentReader,
        seg_idx: usize,
        start_win: usize,
        end_win: usize,
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        cancel: &CancellationToken,
        need_scores: bool,
        score_pruning: Option<&ScorePruning>,
        window_gate: Option<&mut dyn FnMut(u32) -> WindowGate>,
        on_window: F,
    ) -> QuorixResult<QueryExecutionStats>
    where
        F: FnMut(u32, &SelectionMask, &ScoreBuffer) -> QuorixResult<()>,
    {
        let seg_pruning = score_pruning.map(|p| p.segment_view(seg_idx));
        self.eval_segment_window_range(
            segment,
            sec,
            analyzers,
            need_scores,
            Some(cancel),
            start_win,
            end_win,
            None,
            seg_pruning.as_ref(),
            None,
            window_gate,
            on_window,
        )
    }

    /// Evaluates a contiguous window range `[start_window..end_window)` of 1024-doc micro-batches
    /// for `segment` so intra-segment parallel workers keep posting/position cursors warm.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_segment_window_range<'a>(
        &self,
        segment: &'a dyn SegmentReader,
        sec: &SecurityContext,
        analyzers: &AnalyzerRegistry,
        needs_score: bool,
        cancel: Option<&CancellationToken>,
        start_window: usize,
        end_window: usize,
        shared_filters: Option<&SharedFilterCaches>,
        competitive_pruning: Option<&CompetitivePruningState>,
        resolved_plan: Option<&ResolvedSegmentPlan<'a>>,
        mut window_gate: Option<&mut dyn FnMut(u32) -> WindowGate>,
        mut on_window: impl FnMut(u32, &SelectionMask, &ScoreBuffer) -> QuorixResult<()>,
    ) -> QuorixResult<QueryExecutionStats> {
        let _max_clause_guard = BoolMaxClauseGuard::push(self.max_clause_count);
        let mut stats = QueryExecutionStats {
            segments_searched: 1,
            ..QueryExecutionStats::default()
        };
        let priv_token =
            InternalSystemPrivilege::acquire_audited_internal("quorix-query::prepared_windows");
        let max_doc = segment.doc_count_internal(&priv_token);
        if max_doc == 0 || start_window >= end_window {
            return Ok(stats);
        }
        let local_resolved = if resolved_plan.is_none() {
            if let Some(tok) = cancel {
                tok.check()?;
            }
            Some(self.resolve_segment(segment, sec, analyzers, needs_score, cancel)?)
        } else {
            None
        };
        let active_resolved = resolved_plan.or(local_resolved.as_ref());
        let live_docs = segment.effective_live_docs(sec);
        let mut range_bitsets: FastHashMap<RangeCacheKey, Arc<FixedBitset>> = FastHashMap::new();
        let mut term_bitsets: FastHashMap<TermFilterCacheKey, Arc<FixedBitset>> =
            FastHashMap::new();
        let mut shape_bitsets: FastHashMap<ShapeCacheKey, Arc<FixedBitset>> = FastHashMap::new();
        let mut phrase_cache = PhraseCursorCache::new();
        let mut match_cache = MatchCursorCache::new();
        if let Some(rp) = active_resolved {
            match_cache
                .resolved_cursors
                .resize_with(rp.matches.len(), Vec::new);
            phrase_cache.resize_resolved(rp.phrases.len());
        }
        let mut scratch = WindowScratch::new();
        let mut live_mask = SelectionMask::new_empty();
        let mut out_mask = SelectionMask::new_empty();
        let mut out_scores = ScoreBuffer::new();
        let clean_masked_scores = query_only_writes_masked_scores(&self.plan);
        let const_score_bound = needs_score
            .then(|| query_constant_score(&self.plan))
            .flatten();
        // The plan-wide cap is derived from the resolved plan before the first window so that
        // later segments and tasks that cannot compete stop before touching any posting.
        let mut plan_score_cap: Option<f32> = None;
        let mut plan_score_cap_known = false;
        if needs_score && competitive_pruning.is_some() && const_score_bound.is_none() {
            let ctx = ExecCtx {
                segment,
                sec,
                analyzers,
                bm25: self.bm25,
                field_stat_cache: &self.field_stat_cache,
                term_stat_cache: &self.term_stat_cache,
                shared_range_bitsets: shared_filters.map(|c| &c.range_bitsets),
                shared_term_bitsets: shared_filters.map(|c| &c.term_bitsets),
                range_bitsets: &mut range_bitsets,
                term_bitsets: &mut term_bitsets,
                shape_bitsets: &mut shape_bitsets,
                phrase_cache: &mut phrase_cache,
                match_cache: &mut match_cache,
                resolved_plan: active_resolved,
                scratch: &mut scratch,
                competitive_pruning,
                cancel,
                max_doc,
                stats: &mut stats,
            };
            plan_score_cap = clause_max_score(&self.plan, &ctx);
            plan_score_cap_known = plan_score_cap.is_some();
        }
        for win_idx in start_window..end_window {
            let Some(base_doc) = u32::try_from(win_idx.saturating_mul(MICRO_BATCH_DOCS)).ok()
            else {
                break;
            };
            if base_doc >= max_doc {
                break;
            }
            // Once the hit cap is passed and even the best score any remaining document can reach
            // cannot beat the shared bottom, every later window (higher doc ids) is skipped too.
            if let Some(score_cap) = const_score_bound.or(plan_score_cap)
                && let Some(p) = competitive_pruning
                && let Some(bound) = p.min_competitive_bound()
                && CompetitivePruningState::bound_can_skip(bound, score_cap, base_doc)
            {
                break;
            }
            if let Some(tok) = cancel {
                tok.check()?;
            }
            if let Some(gate) = window_gate.as_deref_mut() {
                match gate(base_doc) {
                    WindowGate::Run => {}
                    WindowGate::Skip => continue,
                    WindowGate::Stop => break,
                }
            }
            stats.windows_evaluated = stats.windows_evaluated.saturating_add(1);
            live_mask.clear_all();
            let valid = valid_docs_in_window(base_doc, max_doc);
            let active_live = live_mask.fill_from_effective_live_docs(&live_docs, base_doc);
            if active_live > 0 {
                live_mask.and_assign(&valid_tail_mask(valid));
                // A script must not fail on a document that nobody asked for.
                if let Some(doc) = self.only_doc {
                    let mut one = SelectionMask::new_empty();
                    if doc as usize / MICRO_BATCH_DOCS == win_idx {
                        one.set(doc as usize % MICRO_BATCH_DOCS);
                    }
                    live_mask.and_assign(&one);
                }
                if !live_mask.is_empty() {
                    out_mask.clear_all();
                    let mut ctx = ExecCtx {
                        segment,
                        sec,
                        analyzers,
                        bm25: self.bm25,
                        field_stat_cache: &self.field_stat_cache,
                        term_stat_cache: &self.term_stat_cache,
                        shared_range_bitsets: shared_filters.map(|c| &c.range_bitsets),
                        shared_term_bitsets: shared_filters.map(|c| &c.term_bitsets),
                        range_bitsets: &mut range_bitsets,
                        term_bitsets: &mut term_bitsets,
                        shape_bitsets: &mut shape_bitsets,
                        phrase_cache: &mut phrase_cache,
                        match_cache: &mut match_cache,
                        resolved_plan: active_resolved,
                        scratch: &mut scratch,
                        competitive_pruning,
                        cancel,
                        max_doc,
                        stats: &mut stats,
                    };
                    eval_query_window(
                        &self.plan,
                        base_doc,
                        &live_mask,
                        needs_score,
                        &mut out_mask,
                        &mut out_scores,
                        &mut ctx,
                    )?;
                    if needs_score && !plan_score_cap_known && competitive_pruning.is_some() {
                        // Cursor caches are filled by the first evaluated window, so the plan-wide
                        // cap is derived from them once per segment range.
                        plan_score_cap = clause_max_score(&self.plan, &ctx);
                        plan_score_cap_known = true;
                    }
                    if !out_mask.is_empty() {
                        stats.docs_matched = stats
                            .docs_matched
                            .saturating_add(u64::from(out_mask.count_ones()));
                        on_window(base_doc, &out_mask, &out_scores)?;
                        if needs_score {
                            if clean_masked_scores {
                                out_mask.for_each_active(|rel| {
                                    out_scores.0[rel as usize] = 0.0;
                                });
                            } else {
                                out_scores.clear();
                            }
                        }
                    } else if needs_score && !clean_masked_scores {
                        out_scores.clear();
                    }
                }
            }
        }
        Ok(stats)
    }
}

fn precompute_shared_filter_caches(
    query: &Query,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    max_doc: u32,
    skip_ranges: &FastHashSet<usize>,
) -> QuorixResult<SharedFilterCaches> {
    let mut caches = SharedFilterCaches {
        skip_ranges: skip_ranges.clone(),
        ..SharedFilterCaches::default()
    };
    collect_shared_filter_caches(query, false, segment, sec, max_doc, &mut caches)?;
    Ok(caches)
}

fn collect_shared_filter_caches(
    query: &Query,
    in_filter_context: bool,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    max_doc: u32,
    caches: &mut SharedFilterCaches,
) -> QuorixResult<()> {
    match query {
        Query::Bool(b) => {
            for q in &b.must {
                collect_shared_filter_caches(q, in_filter_context, segment, sec, max_doc, caches)?;
            }
            for q in &b.filter {
                collect_shared_filter_caches(q, true, segment, sec, max_doc, caches)?;
            }
            for q in &b.must_not {
                collect_shared_filter_caches(q, true, segment, sec, max_doc, caches)?;
            }
            for q in &b.should {
                collect_shared_filter_caches(q, in_filter_context, segment, sec, max_doc, caches)?;
            }
        }
        Query::ConstantScore(q) => {
            collect_shared_filter_caches(&q.filter, true, segment, sec, max_doc, caches)?;
        }
        Query::Boosting(q) => {
            collect_shared_filter_caches(
                &q.positive,
                in_filter_context,
                segment,
                sec,
                max_doc,
                caches,
            )?;
            collect_shared_filter_caches(
                &q.negative,
                in_filter_context,
                segment,
                sec,
                max_doc,
                caches,
            )?;
        }
        Query::DisMax(q) => {
            for sub in &q.queries {
                collect_shared_filter_caches(
                    sub,
                    in_filter_context,
                    segment,
                    sec,
                    max_doc,
                    caches,
                )?;
            }
        }
        Query::FunctionScore(q) => {
            collect_shared_filter_caches(
                &q.query,
                in_filter_context,
                segment,
                sec,
                max_doc,
                caches,
            )?;
            for f in &q.functions {
                if let Some(filter) = &f.filter {
                    collect_shared_filter_caches(filter, true, segment, sec, max_doc, caches)?;
                }
            }
        }
        Query::Pinned(q) => {
            collect_shared_filter_caches(
                &q.organic,
                in_filter_context,
                segment,
                sec,
                max_doc,
                caches,
            )?;
        }
        Query::Range(q) => {
            if !caches.skip_ranges.contains(&std::ptr::from_ref(q).addr()) {
                precompute_range_filter_bitset(q, segment, sec, max_doc, caches)?;
            }
        }
        // Scored with BM25, so a bitset does not help.
        Query::Term(q) if q.doc_freq.is_some() && !in_filter_context => {}
        Query::Term(q) => {
            precompute_term_filter_bitset(
                &q.field,
                &q.value,
                in_filter_context,
                segment,
                sec,
                max_doc,
                caches,
            )?;
        }
        Query::Terms(q) => {
            for val in &q.values {
                precompute_term_filter_bitset(&q.field, val, true, segment, sec, max_doc, caches)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Evaluates a numeric/date range filter over the whole segment into a bitset, or `None` when the
/// field has neither a numeric doc values column nor a usable BKD tree. Returns the BKD leaves
/// visited. This is the single implementation behind both the per-window path and the shared
/// (intra-segment parallel) precompute, so float-family bounds are normalized like OpenSearch and
/// zero bounds use the total order in both.
fn range_filter_bitset(
    q: &RangeQuery,
    fid: quorix_common::FieldId,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    max_doc: u32,
) -> QuorixResult<(Option<FixedBitset>, u64)> {
    let float_family = segment
        .field_info(fid, sec)
        .and_then(|fi| crate::float_lit::FloatFamily::from_field_type(&fi.field_type));
    let normalized_range;
    let q = match float_family {
        Some(family) => {
            normalized_range = crate::float_lit::normalize_range(family, q)?;
            &normalized_range
        }
        None if segment
            .field_info(fid, sec)
            .is_some_and(|fi| fi.field_type == "unsigned_long") =>
        {
            let Some(rounded) = crate::unsigned_lit::normalize_range(q) else {
                return Ok((Some(FixedBitset::new_empty(max_doc)), 0));
            };
            normalized_range = rounded;
            &normalized_range
        }
        None => q,
    };
    let zero_bound = float_family.is_some() && crate::float_lit::range_touches_zero(q);

    let dv_opt = segment
        .doc_values(fid, sec)
        .filter(ScopedDocValues::is_numeric);
    let has_numeric_dv = dv_opt.is_some();
    let dv_window_bounds = dv_opt.as_ref().and_then(|dv| {
        if zero_bound || dv.is_multi_valued() {
            return None;
        }
        let kind = match dv.raw_column_kind() {
            ColumnKind::NumericI64 => quorix_index::BkdKeyKind::I64,
            ColumnKind::DateMillis => quorix_index::BkdKeyKind::DateMillis,
            ColumnKind::NumericU64 => quorix_index::BkdKeyKind::U64,
            ColumnKind::NumericF64 => quorix_index::BkdKeyKind::F64,
            ColumnKind::Boolean | ColumnKind::SortedKeyword => return None,
        };
        let bounds = q.to_bkd_query(kind).and_then(|bq| bq.to_inclusive_u64())?;
        (dv.window_range_relation(0, 0, u64::MAX) != quorix_index::WindowRangeRelation::Unknown)
            .then_some(bounds)
    });
    let mut leaves_visited = 0_u64;
    let mut cached_bitset: Option<FixedBitset> = None;

    if zero_bound
        && let Some(dv) = dv_opt.as_ref()
        && dv.raw_column_kind() == ColumnKind::NumericF64
    {
        // The BKD keys and the SIMD range kernels treat `-0.0 == +0.0`; a bound at zero needs the
        // total order, so scan the doc values with a scalar predicate instead.
        let pred = crate::float_lit::total_order_range(q);
        cached_bitset = Some(eval_doc_values_f64_predicate_bitset(dv, max_doc, pred)?);
    } else if let Some(bkd) = segment.bkd_tree(fid, sec)
        && let Some(bkd_q) = q.to_bkd_query(bkd.key_kind())
    {
        // Without deletions or DLS the exact number of matching points is an O(log n) tree walk;
        // with them the segment-level `[min, max]` domain heuristic stands in for it.
        let counts = match bkd.point_count_shortcut() {
            Some(total) => Some((total, bkd.count_range(&bkd_q)?)),
            None => None,
        };
        if let Some((total, matched)) = counts {
            let outside = total.saturating_sub(matched);
            if matched == 0 {
                cached_bitset = Some(FixedBitset::new_empty(max_doc));
            } else if outside == 0
                && bkd
                    .doc_count_shortcut()
                    .is_some_and(|dc| u64::from(dc) == total && total == u64::from(max_doc))
            {
                cached_bitset = Some(FixedBitset::new_all_set(max_doc));
            } else if dv_window_bounds.is_some()
                && matched.saturating_mul(16) >= total
                && outside.saturating_mul(64) > total
            {
                // Dense range with precomputed window bounds: fill whole interior windows in O(1)
                // instead of unpacking BKD leaves and scattering individual doc bits.
                let dv = dv_opt.as_ref().expect("dv_window_bounds requires dv_opt");
                cached_bitset = Some(eval_doc_values_range_full_bitset(
                    dv,
                    q,
                    max_doc,
                    dv_window_bounds,
                )?);
            }
        }
        if cached_bitset.is_none() {
            let selective = match counts {
                Some((total, matched)) => matched.saturating_mul(2) <= total,
                None => bkd_range_is_selective(&bkd, &bkd_q),
            };
            // Use the persisted 1D BKD tree whenever it is available and the query matches <= 50%
            // of its points. Wide (majority) ranges fall through to a single full-column SIMD Doc
            // Values scan when one exists.
            let use_bkd = !has_numeric_dv || selective;
            if let Some((total, matched)) = counts
                && matched.saturating_mul(2) > total
            {
                // Majority range over a single-valued field: clear the minority outside the range
                // instead of setting the majority inside it. Against a Doc Values scan (which reads
                // every document) it is only taken when at most a quarter of the points lie outside.
                let max_outside = if has_numeric_dv { total / 4 } else { total / 2 };
                if let Some((bitset, bkd_stats)) =
                    bkd.intersect_range_bitset_by_complement(&bkd_q, max_doc, max_outside)?
                {
                    leaves_visited = bkd_stats.leaves_visited;
                    cached_bitset = Some(bitset);
                }
            }
            if cached_bitset.is_none() && use_bkd {
                let mut bitset = FixedBitset::new_empty(max_doc);
                let bkd_stats = bkd.intersect_range_bitset(&bkd_q, &mut bitset)?;
                leaves_visited = bkd_stats.leaves_visited;
                cached_bitset = Some(bitset);
            }
        }
    }

    if cached_bitset.is_none()
        && let Some(dv) = dv_opt
    {
        cached_bitset = Some(eval_doc_values_range_full_bitset(
            &dv,
            q,
            max_doc,
            dv_window_bounds,
        )?);
    } else if cached_bitset.is_none()
        && segment
            .field_info(fid, sec)
            .is_some_and(|fi| fi.field_type == "ip")
        && let Some(dv) = segment.doc_values(fid, sec)
        && dv.raw_column_kind() == ColumnKind::SortedKeyword
    {
        let lo = parse_ip_range_bound(&q.lower)?;
        let hi = parse_ip_range_bound(&q.upper)?;
        let mut bitset = FixedBitset::new_empty(max_doc);
        let mut base_doc = 0u32;
        while base_doc < max_doc {
            let valid = (max_doc - base_doc).min(MICRO_BATCH_DOCS as u32);
            let mut active = SelectionMask::new_all();
            active.mask_tail(valid as usize);
            dv.for_each_batch_1024_ordinals(base_doc, active.as_words(), |doc_id, ord| {
                if let Ok(Some(bytes)) = dv.get_term_owned(ord)
                    && let Ok(s) = std::str::from_utf8(&bytes)
                    && let Ok(addr) = s.parse::<std::net::IpAddr>()
                {
                    let key = quorix_index::encode_ip_key(addr);
                    let above = match lo {
                        None => true,
                        Some((bound, true)) => key >= bound,
                        Some((bound, false)) => key > bound,
                    };
                    let below = match hi {
                        None => true,
                        Some((bound, true)) => key <= bound,
                        Some((bound, false)) => key < bound,
                    };
                    if above && below {
                        bitset.set(doc_id);
                    }
                }
            })?;
            base_doc += valid;
        }
        cached_bitset = Some(bitset);
    }
    Ok((cached_bitset, leaves_visited))
}

fn fast_query_count(
    query: &Query,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    live: &quorix_common::EffectiveLiveDocs<'_>,
) -> QuorixResult<Option<u64>> {
    match query {
        Query::MatchAll(_) => Ok(Some(u64::from(live.count_ones()))),
        Query::MatchNone(_) => Ok(Some(0)),
        Query::ConstantScore(q) => fast_query_count(&q.filter, segment, sec, live),
        Query::Range(r) => {
            if range_has_keyword_bound(r) || float_clause_fails_validation(query, segment, sec) {
                return Ok(None);
            }
            let Some(fid) = segment.field_id_by_name(&r.field, sec) else {
                return Ok(Some(0));
            };
            let Some(field_type) = segment
                .field_info(fid, sec)
                .map(|fi| fi.field_type.as_str())
            else {
                return Ok(None);
            };
            if field_type == "date_nanos" {
                return Ok(None);
            }
            if field_type == "unsigned_long" && crate::unsigned_lit::normalize_range(r).is_none() {
                return Ok(Some(0));
            }
            let Some((norm, touches_zero)) = normalize_range_for_segment(r, fid, segment, sec)
            else {
                return Ok(None);
            };
            if touches_zero {
                return Ok(None);
            }
            let Some(bkd) = segment.bkd_tree(fid, sec) else {
                return Ok(None);
            };
            let Some(bkd_q) = norm.to_bkd_query(bkd.key_kind()) else {
                return Ok(None);
            };
            let Some((lo, hi)) = bkd_q.to_inclusive_u64() else {
                return Ok(Some(0));
            };
            if let (Some(min_packed), Some(max_packed)) = (bkd.min_packed(), bkd.max_packed()) {
                let seg_min = u64::from_be_bytes(min_packed);
                let seg_max = u64::from_be_bytes(max_packed);
                if hi < seg_min || lo > seg_max {
                    return Ok(Some(0));
                }
                if seg_min >= lo
                    && seg_max <= hi
                    && let Some((dc, pc)) = bkd.raw_doc_and_point_count_if_no_dls()
                    && pc == u64::from(live.max_doc())
                    && u64::from(dc) == pc
                {
                    return Ok(Some(u64::from(live.count_ones())));
                }
            }
            if let Some(_total) = bkd.point_count_shortcut()
                && bkd
                    .doc_count_shortcut()
                    .is_some_and(|dc| u64::from(dc) == _total)
            {
                return Ok(Some(bkd.count_range(&bkd_q)?));
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}

fn precompute_range_filter_bitset(
    q: &RangeQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    max_doc: u32,
    caches: &mut SharedFilterCaches,
) -> QuorixResult<()> {
    let Some(fid) = segment.field_id_by_name(&q.field, sec) else {
        return Ok(());
    };
    if let Some(fi) = segment.field_info(fid, sec)
        && (is_numeric_field_type(&fi.field_type)
            || matches!(fi.field_type.as_str(), "date" | "date_nanos"))
    {
        for bound in [&q.lower, &q.upper] {
            if matches!(
                bound,
                RangeBound::Included(crate::dsl::RangeValue::Keyword(_))
                    | RangeBound::Excluded(crate::dsl::RangeValue::Keyword(_))
            ) {
                // Defer validation error to normal window evaluation.
                return Ok(());
            }
        }
    }
    let key = RangeCacheKey::from_query(q);
    if caches.range_bitsets.contains_key(&key) {
        return Ok(());
    }
    if let Some(cached) = segment_filter_cache_get(segment, FilterCacheKey::Range(key.clone()), sec)
    {
        caches.range_bitsets.insert(key, cached);
        return Ok(());
    }
    let (cached_bitset, bkd_leaves) = range_filter_bitset(q, fid, segment, sec, max_doc)?;
    caches.bkd_cells_visited = caches.bkd_cells_visited.saturating_add(bkd_leaves);
    if let Some(bitset) = cached_bitset {
        let bitset = Arc::new(bitset);
        segment_filter_cache_insert(
            segment,
            FilterCacheKey::Range(key.clone()),
            Arc::clone(&bitset),
            sec,
        );
        caches.range_bitsets.insert(key, bitset);
    }
    Ok(())
}

/// Full-segment bitset of every document in the posting list of `meta`. The single builder behind
/// the per-window term filter cache and the shared (intra-segment parallel) precompute.
fn term_postings_bitset(
    postings: &quorix_index::ScopedPostings<'_>,
    meta: &TermMeta,
    max_doc: u32,
) -> QuorixResult<FixedBitset> {
    postings.term_bitset(meta.to_term_posting_meta(), max_doc)
}

fn precompute_term_filter_bitset(
    field: &str,
    value: &TermValue,
    in_filter_context: bool,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    max_doc: u32,
    caches: &mut SharedFilterCaches,
) -> QuorixResult<()> {
    let Some(fid) = segment.field_id_by_name(field, sec) else {
        return Ok(());
    };
    let term_str = value.as_term_string();
    let field_type = segment
        .field_info(fid, sec)
        .map(|fi| fi.field_type.as_str())
        .unwrap_or("");
    if matches!(field_type, "date" | "date_nanos") {
        let valid_date = match value {
            TermValue::Int(_) | TermValue::Uint(_) => true,
            TermValue::String(s) => {
                quorix_index::parse_explicit_date_str(s).is_some()
                    || quorix_index::parse_explicit_date_epoch_millis(s).is_some()
            }
            TermValue::Float(_) | TermValue::Bool(_) => false,
        };
        if !valid_date {
            // Defer validation error to normal window evaluation.
            return Ok(());
        }
    }
    if field_type == "ip" && term_str.contains('/') {
        return Ok(());
    }
    if crate::float_lit::FloatFamily::from_field_type(field_type).is_some() {
        // Float-family terms match by total-order target (`eval_float_family_term_window`), never
        // by the analyzed string, so no posting bitset may stand in for them.
        return Ok(());
    }
    let is_const_score = is_constant_score_field_type(field_type);
    if !is_const_score && !in_filter_context {
        return Ok(());
    }
    let key = TermFilterCacheKey {
        field: field.to_owned(),
        term: term_str.as_ref().to_owned(),
    };
    if caches.term_bitsets.contains_key(&key) {
        return Ok(());
    }
    if let Some(cached) = segment_filter_cache_get(segment, FilterCacheKey::Term(key.clone()), sec)
    {
        caches.term_bitsets.insert(key, cached);
        return Ok(());
    }
    if let (Some(dict), Some(postings)) = (segment.term_dict(fid, sec), segment.postings(fid, sec))
        && let Some(meta) = dict.seek_exact(term_str.as_bytes())?
    {
        let bitset = Arc::new(term_postings_bitset(&postings, &meta, max_doc)?);
        segment_filter_cache_insert(
            segment,
            FilterCacheKey::Term(key.clone()),
            Arc::clone(&bitset),
            sec,
        );
        caches.term_bitsets.insert(key, bitset);
    }
    Ok(())
}

/// Options for [`execute_top_k_on_shard`] / [`execute_top_k_on_segment`].
#[derive(Clone, Copy)]
pub struct TopKSearchOptions<'a> {
    /// Number of leading hits to skip.
    pub from: usize,
    /// Number of hits to return.
    pub size: usize,
    /// `track_total_hits` mode (default `Count(10_000)`).
    pub track_total_hits: TrackTotalHits,
    /// Okapi BM25 parameters.
    pub bm25: Bm25Params,
    /// Whether to run the cost-based optimizer first.
    pub enable_cbo: bool,
    /// Forces a strategy when the query shape is eligible (tests/benchmarks).
    pub force_strategy: Option<DisjunctionStrategy>,
    /// Optional cooperative cancellation token polled on micro-batch / BMW boundaries.
    pub cancel: Option<&'a CancellationToken>,
    /// Analyzer registry used for `match` queries.
    pub analyzers: &'a AnalyzerRegistry,
    /// Caller security context (DLS/FLS/tombstones enforced fail-closed).
    pub security: &'a SecurityContext,
    /// Segments whose statistics score the query, when they are not the searched ones.
    pub stats_segments: Option<&'a [&'a dyn SegmentReader]>,
    /// Pre-collected cluster-wide statistics for `dfs_query_then_fetch`.
    pub global_stats: Option<&'a GlobalDfsStats>,
    /// Optional request circuit-breaker registry for shard-level k-NN rewrites.
    pub breakers: Option<&'a quorix_common::CircuitBreakerRegistry>,
    /// Set to `true` when the caller has already checked/rewritten `knn` for this shard.
    pub knn_checked: bool,
}

impl std::fmt::Debug for TopKSearchOptions<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TopKSearchOptions")
            .field("from", &self.from)
            .field("size", &self.size)
            .field("track_total_hits", &self.track_total_hits)
            .field("bm25", &self.bm25)
            .field("enable_cbo", &self.enable_cbo)
            .field("force_strategy", &self.force_strategy)
            .field("stats_segments", &self.stats_segments.map(<[_]>::len))
            .field("global_stats", &self.global_stats.is_some())
            .finish_non_exhaustive()
    }
}

impl<'a> TopKSearchOptions<'a> {
    /// Defaults: `from = 0`, `size = 10`, `track_total_hits = 10_000`, CBO on.
    #[must_use]
    pub fn new(analyzers: &'a AnalyzerRegistry, security: &'a SecurityContext) -> Self {
        Self {
            from: 0,
            size: 10,
            track_total_hits: TrackTotalHits::DEFAULT,
            bm25: Bm25Params::default(),
            enable_cbo: true,
            force_strategy: None,
            cancel: None,
            analyzers,
            security,
            stats_segments: None,
            global_stats: None,
            breakers: None,
            knn_checked: false,
        }
    }
}

/// Top-K search output.
#[derive(Debug, Clone)]
pub struct TopKSearchResult {
    /// Page of hits (`from..from + size`) in `(score DESC, segment_index ASC, doc_id ASC)` order.
    pub hits: Vec<SearchHit>,
    /// `hits.total`.
    pub total_hits: TotalHits,
    /// Best score among retained hits (`None` when nothing was retained).
    pub max_score: Option<f32>,
    /// Strategy that executed the query.
    pub strategy: DisjunctionStrategy,
    /// Block-Max WAND telemetry (when used).
    pub bmw_stats: Option<BmwStats>,
    /// MaxScore telemetry (when used).
    pub max_score_stats: Option<MaxScoreStats>,
    /// Generic execution counters.
    pub exec_stats: QueryExecutionStats,
}

struct DisjClause {
    field: String,
    term: String,
    doc_freq: Option<u64>,
    boost: f32,
}

struct DisjPlan {
    clauses: Vec<DisjClause>,
    msm: usize,
    boost: f32,
}

struct DisMaxPlan {
    fields: Vec<DisjPlan>,
    tie_breaker: f32,
    boost: f32,
}

fn plan_dismax(
    query: &Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<Option<DisMaxPlan>> {
    let Query::DisMax(dm) = query else {
        return Ok(None);
    };
    if dm.queries.is_empty()
        || !dm.tie_breaker.is_finite()
        || dm.tie_breaker < 0.0
        || !dm.boost.is_finite()
        || dm.boost < 0.0
    {
        return Ok(None);
    }
    let mut fields = Vec::with_capacity(dm.queries.len());
    for c in &dm.queries {
        let Some(sub) = plan_disjunction(c, segments, sec, analyzers)? else {
            return Ok(None);
        };
        fields.push(sub);
    }
    Ok(Some(DisMaxPlan {
        fields,
        tie_breaker: dm.tie_breaker,
        boost: dm.boost,
    }))
}

/// The only distinct token of `q` and how often it occurs (a repeated term scores once per
/// occurrence), or `None` for several distinct tokens.
fn single_token(
    q: &MatchQuery,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<Option<(String, u32)>> {
    if q.minimum_should_match.is_some() {
        return Ok(None);
    }
    let name = resolve_analyzer_name(q, segments, sec, analyzers);
    let toks = analyze_query_text(analyzers, &name, &q.query)?;
    let Some(first) = toks.first() else {
        return Ok(None);
    };
    if toks.iter().any(|t| t != first) {
        return Ok(None);
    }
    Ok(Some((first.clone(), toks.len() as u32)))
}

/// Folds boosts and merges disjunctions of a lowered plan like Lucene's rewrite and weights do.
fn fold_plan_boosts(
    plan: Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> Query {
    crate::score_fold::fold_boosts(plan, &|q| match q {
        Query::Match(m) => flatten_match_tokens(m, segments, sec, analyzers),
        Query::MultiMatch(m) => {
            crate::multi_field::cross_fields_clauses(m, segments, sec, analyzers)
        }
        _ => None,
    })
}

/// The term clauses of a match on a scored text field, or `None` when the match is more than the
/// bool of its terms.
fn flatten_match_tokens(
    q: &MatchQuery,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> Option<TextClauses> {
    if q.fuzzy.is_some() {
        return None;
    }
    let name = resolve_analyzer_name(q, segments, sec, analyzers);
    let toks = analyze_query_tokens_with_pos(analyzers, &name, &q.query).ok()?;
    if toks.is_empty() || toks.iter().skip(1).any(|(_, pos_inc)| *pos_inc == 0) {
        return None;
    }
    let required = required_text_clauses(q.minimum_should_match.as_ref(), q.operator, toks.len())?;
    let mut uniq: Vec<(String, u32)> = Vec::with_capacity(toks.len());
    for (t, _) in toks {
        if let Some(entry) = uniq.iter_mut().find(|(u, _)| *u == t) {
            entry.1 = entry.1.saturating_add(1);
        } else {
            uniq.push((t, 1));
        }
    }
    let mut mapped = false;
    for seg in segments {
        let Some(fid) = seg.field_id_by_name(&q.field, sec) else {
            continue;
        };
        mapped = true;
        let info = seg.field_info(fid, sec)?;
        let seg_name = q
            .analyzer
            .as_deref()
            .or(info
                .analyzer
                .as_deref()
                .map(|n| analyzers.search_name_for(n)))
            .unwrap_or_else(|| analyzers.default_search_name());
        if seg_name != name
            || is_constant_score_field_type(&info.field_type)
            || seg.term_dict(fid, sec).is_none()
            || seg.postings(fid, sec).is_none()
        {
            return None;
        }
    }
    let parts = uniq
        .into_iter()
        .map(|(token, count)| {
            let term = TermQuery {
                field: q.field.clone(),
                value: TermValue::String(token),
                doc_freq: None,
                boost: 1.0,
            };
            (Query::Term(term), count)
        })
        .collect();
    mapped.then_some(TextClauses { parts, required })
}

fn plan_disjunction(
    query: &Query,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<Option<DisjPlan>> {
    let plan = match query {
        Query::Term(q) => DisjPlan {
            clauses: vec![DisjClause {
                field: q.field.clone(),
                term: q.value.as_term_string().into_owned(),
                doc_freq: q.doc_freq,
                boost: q.boost,
            }],
            msm: 1,
            boost: 1.0,
        },
        Query::Match(q) => {
            if q.operator != MatchOperator::Or {
                return Ok(None);
            }
            let name = resolve_analyzer_name(q, segments, sec, analyzers);
            let toks_with_pos = analyze_query_tokens_with_pos(analyzers, &name, &q.query)?;
            // Synonym expansions (`pos_inc == 0`) must route through `eval_match_window`
            // so they are scored as a blended Lucene `SynonymQuery` rather than summed as
            // independent disjunction terms.
            if toks_with_pos
                .iter()
                .skip(1)
                .any(|(_, pos_inc)| *pos_inc == 0)
            {
                return Ok(None);
            }
            let total_tokens = toks_with_pos.len();
            let mut uniq: Vec<(String, u32)> = Vec::with_capacity(total_tokens);
            for (t, _) in toks_with_pos {
                if let Some(entry) = uniq.iter_mut().find(|(u, _)| *u == t) {
                    entry.1 = entry.1.saturating_add(1);
                } else {
                    uniq.push((t, 1));
                }
            }
            if uniq.is_empty() {
                return Ok(None);
            }
            // Repeated terms are clauses too: `minimum_should_match` resolves against all of
            // them. At `msm <= 1` Lucene merges them into one clause with the summed boost; above
            // that they count separately, which the exhaustive engine handles.
            let Some(msm) =
                required_text_clauses(q.minimum_should_match.as_ref(), q.operator, total_tokens)
            else {
                return Ok(None);
            };
            if msm > 1 && uniq.len() < total_tokens {
                return Ok(None);
            }
            // Per-segment analyzer resolution must agree with the shard-level choice.
            for seg in segments {
                if let Some(fid) = seg.field_id_by_name(&q.field, sec) {
                    let seg_name = q
                        .analyzer
                        .as_deref()
                        .or_else(|| {
                            seg.field_info(fid, sec)
                                .and_then(|fi| fi.analyzer.as_deref())
                                .map(|n| analyzers.search_name_for(n))
                        })
                        .unwrap_or_else(|| analyzers.default_search_name());
                    if seg_name != name {
                        return Ok(None);
                    }
                }
            }
            DisjPlan {
                clauses: uniq
                    .into_iter()
                    .map(|(term, mult)| DisjClause {
                        field: q.field.clone(),
                        term,
                        doc_freq: None,
                        boost: weighted_boost(q.boost, mult),
                    })
                    .collect(),
                msm,
                boost: 1.0,
            }
        }
        Query::Bool(b) => {
            if !b.must.is_empty()
                || !b.filter.is_empty()
                || !b.must_not.is_empty()
                || b.should.is_empty()
            {
                return Ok(None);
            }
            let msm = b.effective_minimum_should_match();
            if msm == 0 || msm > b.should.len() {
                return Ok(None);
            }
            let mut clauses = Vec::with_capacity(b.should.len());
            for c in &b.should {
                match c {
                    Query::Term(t) => clauses.push(DisjClause {
                        field: t.field.clone(),
                        term: t.value.as_term_string().into_owned(),
                        doc_freq: t.doc_freq,
                        boost: t.boost,
                    }),
                    Query::Match(m) => {
                        let Some((tok, mult)) = single_token(m, segments, sec, analyzers)? else {
                            return Ok(None);
                        };
                        clauses.push(DisjClause {
                            field: m.field.clone(),
                            term: tok,
                            doc_freq: None,
                            boost: weighted_boost(m.boost, mult),
                        });
                    }
                    _ => return Ok(None),
                }
            }
            DisjPlan {
                clauses,
                msm,
                boost: b.boost,
            }
        }
        _ => return Ok(None),
    };
    if plan.clauses.is_empty() {
        return Ok(None);
    }
    // Every referenced field must be a BM25-scored text field served by the inverted index in
    // every segment; non-text fields (`keyword`, `boolean`, `ip`, numeric, `date`) use
    // ConstantScore(boost) parity and/or BKD/DocValues via the exhaustive engine.
    for seg in segments {
        for c in &plan.clauses {
            if let Some(fid) = seg.field_id_by_name(&c.field, sec) {
                if c.doc_freq.is_none()
                    && seg
                        .field_info(fid, sec)
                        .is_some_and(|fi| is_constant_score_field_type(&fi.field_type))
                {
                    return Ok(None);
                }
                if seg.term_dict(fid, sec).is_none() || seg.postings(fid, sec).is_none() {
                    return Ok(None);
                }
            }
        }
    }
    Ok(Some(plan))
}

/// Executes a Top-K search on a single segment (see [`execute_top_k_on_shard`]).
pub fn execute_top_k_on_segment(
    query: &Query,
    segment: &dyn SegmentReader,
    options: TopKSearchOptions<'_>,
) -> QuorixResult<TopKSearchResult> {
    execute_top_k_on_shard(query, &[segment], options)
}

struct DisjunctionSegmentOutcome {
    hits: Vec<TopKHit>,
    total_hits: TotalHits,
    bmw: Option<BmwStats>,
    max_score_stats: Option<MaxScoreStats>,
}

fn accumulate_exec_stats(dst: &mut QueryExecutionStats, src: &QueryExecutionStats) {
    dst.visited_postings = dst.visited_postings.saturating_add(src.visited_postings);
    dst.windows_evaluated = dst.windows_evaluated.saturating_add(src.windows_evaluated);
    dst.bkd_cells_visited = dst.bkd_cells_visited.saturating_add(src.bkd_cells_visited);
    dst.segments_searched = dst.segments_searched.saturating_add(src.segments_searched);
    dst.positions_decoded_docs = dst
        .positions_decoded_docs
        .saturating_add(src.positions_decoded_docs);
}

struct ExhaustiveSegmentOutcome {
    hits: Vec<TopKHit>,
    total_hits: TotalHits,
    stats: QueryExecutionStats,
}

/// Opened clause cursor with its scorer and segment norms.
type DisjPart<'seg> = (
    quorix_index::ScopedPostingCursor<'seg>,
    Bm25Scorer,
    Option<&'seg [u8]>,
    ClauseBoundsKey,
);

fn open_disj_parts<'seg>(
    plan: &DisjPlan,
    segment: &'seg dyn SegmentReader,
    sec: &SecurityContext,
    cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    seg_term_metas: &FastHashMap<SegTermMetaKey, Option<TermMeta>>,
    bm25: Bm25Params,
) -> QuorixResult<Vec<DisjPart<'seg>>> {
    let seg_ulid = segment.segment_ulid();
    let mut parts = Vec::with_capacity(plan.clauses.len());
    for c in &plan.clauses {
        let Some(fid) = segment.field_id_by_name(&c.field, sec) else {
            continue;
        };
        let (Some(dict), Some(postings)) =
            (segment.term_dict(fid, sec), segment.postings(fid, sec))
        else {
            continue;
        };
        let meta = if let Some(cached) =
            lookup_seg_term_meta(seg_term_metas, seg_ulid, &c.field, c.term.as_bytes())
        {
            match cached {
                Some(m) => m,
                None => continue,
            }
        } else {
            match dict.seek_exact(c.term.as_bytes())? {
                Some(m) => m,
                None => continue,
            }
        };
        let cursor = postings.open_cursor(meta.to_term_posting_meta())?;
        let scorer = bm25_scorer(
            &c.field,
            c.term.as_bytes(),
            c.doc_freq,
            c.boost,
            cache,
            bm25,
        )?;
        let key = ClauseBoundsKey::new(seg_ulid, &c.field, c.term.as_bytes(), &scorer);
        parts.push((cursor, scorer, segment.norms(fid, sec), key));
    }
    Ok(parts)
}

/// Opens the field sub-disjunctions of `plan` over `segment`, skipping fields with fewer
/// resolvable terms than their `minimum_should_match`.
fn open_dismax_fields<'seg>(
    plan: &DisMaxPlan,
    segment: &'seg dyn SegmentReader,
    sec: &SecurityContext,
    cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    seg_term_metas: &FastHashMap<SegTermMetaKey, Option<TermMeta>>,
    bm25: Bm25Params,
) -> QuorixResult<Vec<DisMaxField<'seg>>> {
    let mut fields = Vec::with_capacity(plan.fields.len());
    for fp in &plan.fields {
        let parts = open_disj_parts(fp, segment, sec, cache, seg_term_metas, bm25)?;
        if parts.len() < fp.msm {
            continue;
        }
        let clauses = parts
            .into_iter()
            .map(|(cur, sc, norms, key)| MaxScoreClause::new(cur, sc, norms).with_bounds_key(key))
            .collect();
        fields.push(DisMaxField::new(clauses, fp.msm, fp.boost));
    }
    Ok(fields)
}

/// Runs the windowed DisMax driver over one segment into `collector`.
#[allow(clippy::too_many_arguments)]
fn run_dismax_into(
    plan: &DisMaxPlan,
    seg_idx: usize,
    segment: &dyn SegmentReader,
    max_doc: u32,
    sec: &SecurityContext,
    cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    seg_term_metas: &FastHashMap<SegTermMetaKey, Option<TermMeta>>,
    bm25: Bm25Params,
    collector: &mut TopKCollector,
    cancel: Option<&CancellationToken>,
    shared: Option<&CompetitivePruningState>,
) -> QuorixResult<Option<MaxScoreStats>> {
    if max_doc == 0 {
        return Ok(None);
    }
    let fields = open_dismax_fields(plan, segment, sec, cache, seg_term_metas, bm25)?;
    if fields.is_empty() {
        return Ok(None);
    }
    let live = segment.effective_live_docs(sec);
    let mut reopen = || open_dismax_fields(plan, segment, sec, cache, seg_term_metas, bm25);
    let stats = execute_max_score_dismax_shared(
        fields,
        Some(&mut reopen),
        plan.tie_breaker,
        plan.boost,
        seg_idx,
        max_doc,
        &live,
        collector,
        cancel,
        shared,
    )?;
    Ok(Some(stats))
}

#[allow(clippy::too_many_arguments)]
fn run_dismax_segment(
    plan: &DisMaxPlan,
    seg_idx: usize,
    segment: &dyn SegmentReader,
    max_doc: u32,
    sec: &SecurityContext,
    cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    seg_term_metas: &FastHashMap<SegTermMetaKey, Option<TermMeta>>,
    bm25: Bm25Params,
    k: usize,
    track_total_hits: TrackTotalHits,
    total_proven: bool,
    cancel: Option<&CancellationToken>,
    shared: Option<&CompetitivePruningState>,
) -> QuorixResult<DisjunctionSegmentOutcome> {
    let mut collector = TopKCollector::new(k, track_total_hits);
    if total_proven {
        collector.assume_total_exceeds_cap();
    }
    let max_score_stats = run_dismax_into(
        plan,
        seg_idx,
        segment,
        max_doc,
        sec,
        cache,
        seg_term_metas,
        bm25,
        &mut collector,
        cancel,
        shared,
    )?;
    let result = collector.finish();
    Ok(DisjunctionSegmentOutcome {
        hits: result.hits,
        total_hits: result.total_hits,
        bmw: None,
        max_score_stats,
    })
}

/// Runs Block-Max WAND or windowed MaxScore over one segment into `collector`.
#[allow(clippy::too_many_arguments)]
fn run_disjunction_into<'seg>(
    strategy: DisjunctionStrategy,
    plan: &DisjPlan,
    seg_idx: usize,
    segment: &'seg dyn SegmentReader,
    max_doc: u32,
    sec: &SecurityContext,
    cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    seg_term_metas: &FastHashMap<SegTermMetaKey, Option<TermMeta>>,
    bm25: Bm25Params,
    collector: &mut TopKCollector,
    cancel: Option<&CancellationToken>,
    shared: Option<&CompetitivePruningState>,
) -> QuorixResult<(Option<BmwStats>, Option<MaxScoreStats>)> {
    if max_doc == 0 {
        return Ok((None, None));
    }
    let parts = open_disj_parts(plan, segment, sec, cache, seg_term_metas, bm25)?;
    if parts.len() < plan.msm {
        return Ok((None, None));
    }
    if strategy == DisjunctionStrategy::BlockMaxWand {
        let terms: Vec<_> = parts
            .into_iter()
            .map(|(cur, sc, norms, _)| TermBlockMaxIterator::new(cur, sc, norms))
            .collect();
        let st = execute_bmw_disjunction_cancellable(
            terms, plan.msm, plan.boost, seg_idx, collector, cancel,
        )?;
        return Ok((Some(st), None));
    }
    let clauses: Vec<_> = parts
        .into_iter()
        .map(|(cur, sc, norms, key)| MaxScoreClause::new(cur, sc, norms).with_bounds_key(key))
        .collect();
    let live = segment.effective_live_docs(sec);
    let mut reopen = || -> QuorixResult<Vec<MaxScoreClause<'seg>>> {
        Ok(
            open_disj_parts(plan, segment, sec, cache, seg_term_metas, bm25)?
                .into_iter()
                .map(|(cur, sc, norms, key)| {
                    MaxScoreClause::new(cur, sc, norms).with_bounds_key(key)
                })
                .collect(),
        )
    };
    let st = execute_max_score_disjunction_shared(
        clauses,
        Some(&mut reopen),
        plan.msm,
        plan.boost,
        seg_idx,
        max_doc,
        &live,
        collector,
        cancel,
        shared,
    )?;
    Ok((None, Some(st)))
}

#[allow(clippy::too_many_arguments)]
fn run_disjunction_segment(
    strategy: DisjunctionStrategy,
    plan: &DisjPlan,
    seg_idx: usize,
    segment: &dyn SegmentReader,
    max_doc: u32,
    sec: &SecurityContext,
    cache: &HashMap<(String, Vec<u8>), (ShardFieldStats, u64)>,
    seg_term_metas: &FastHashMap<SegTermMetaKey, Option<TermMeta>>,
    bm25: Bm25Params,
    k: usize,
    track_total_hits: TrackTotalHits,
    total_proven: bool,
    cancel: Option<&CancellationToken>,
    shared: Option<&CompetitivePruningState>,
) -> QuorixResult<DisjunctionSegmentOutcome> {
    let mut collector = TopKCollector::new(k, track_total_hits);
    if total_proven {
        collector.assume_total_exceeds_cap();
    }
    let (bmw, max_score_stats) = run_disjunction_into(
        strategy,
        plan,
        seg_idx,
        segment,
        max_doc,
        sec,
        cache,
        seg_term_metas,
        bm25,
        &mut collector,
        cancel,
        shared,
    )?;
    let result = collector.finish();
    Ok(DisjunctionSegmentOutcome {
        hits: result.hits,
        total_hits: result.total_hits,
        bmw,
        max_score_stats,
    })
}

/// Live-document count a term disjunction is guaranteed to match, as a lower bound, or `None`
/// when deletions are not a plain tombstone bitmap (DLS, or a mask combination).
fn plain_deleted_docs(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    max_doc: u32,
) -> Option<u32> {
    if !segment.allows_shared_caches() || sec.has_dls() {
        return None;
    }
    let live = segment.effective_live_docs(sec);
    match live {
        quorix_common::EffectiveLiveDocs::AllLive { .. } => Some(0),
        quorix_common::EffectiveLiveDocs::SingleMask { .. }
        | quorix_common::EffectiveLiveDocs::SingleOwned { .. } => {
            Some(max_doc.saturating_sub(live.count_ones()))
        }
        quorix_common::EffectiveLiveDocs::Intersected { .. }
        | quorix_common::EffectiveLiveDocs::IntersectedOwned { .. } => None,
    }
}

/// Returns `true` when more than `cap` live documents provably match a term disjunction.
///
/// Per segment, any single clause matches `doc_freq - deleted_docs` live documents at least,
/// and the disjunction matches every document of every clause, so the largest such value
/// summed over the segments bounds the match count from below. Every plan in `plans` must
/// match a document as soon as one of its terms does (`msm <= 1`); plans that do not are
/// ignored, which keeps the bound valid for a union of plans. Returns `false` whenever the
/// bound cannot be established, in particular under DLS.
fn disjunction_total_exceeds_cap(
    plans: &[&DisjPlan],
    segments: &[&dyn SegmentReader],
    max_docs: &[u32],
    sec: &SecurityContext,
    seg_term_metas: &FastHashMap<SegTermMetaKey, Option<TermMeta>>,
    cap: u64,
) -> QuorixResult<bool> {
    if sec.has_dls() {
        return Ok(false);
    }
    let mut best_df = Vec::with_capacity(segments.len());
    let mut upper = 0_u64;
    for &segment in segments {
        let mut best = 0_u32;
        let seg_ulid = segment.segment_ulid();
        for plan in plans.iter().filter(|p| p.msm <= 1) {
            for c in &plan.clauses {
                let Some(fid) = segment.field_id_by_name(&c.field, sec) else {
                    continue;
                };
                let Some(dict) = segment.term_dict(fid, sec) else {
                    continue;
                };
                let meta = match lookup_seg_term_meta(
                    seg_term_metas,
                    seg_ulid,
                    &c.field,
                    c.term.as_bytes(),
                ) {
                    Some(cached) => cached,
                    None => dict.seek_exact(c.term.as_bytes())?,
                };
                if let Some(meta) = meta {
                    best = best.max(meta.doc_freq);
                }
            }
        }
        upper = upper.saturating_add(u64::from(best));
        best_df.push(best);
    }
    if upper <= cap {
        return Ok(false);
    }
    // Deleted documents are counted by a popcount of the tombstone mask, so the segments with the
    // largest clause frequency go first and the proof stops as soon as the cap is cleared.
    let mut order: Vec<usize> = (0..segments.len()).filter(|&i| best_df[i] > 0).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(best_df[i]));
    let mut lower = 0_u64;
    for seg_idx in order {
        let Some(deleted) = plain_deleted_docs(segments[seg_idx], sec, max_docs[seg_idx]) else {
            return Ok(false);
        };
        lower = lower.saturating_add(u64::from(best_df[seg_idx].saturating_sub(deleted)));
        if lower > cap {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Shared competitive threshold for the parallel per-segment drivers (`Count` tracking only).
fn shared_pruning_state(
    track_total_hits: TrackTotalHits,
    max_docs: &[u32],
    total_proven: bool,
    drivers_share: bool,
) -> Option<CompetitivePruningState> {
    let TrackTotalHits::Count(cap) = track_total_hits else {
        return None;
    };
    if !drivers_share {
        return None;
    }
    let state = CompetitivePruningState::for_segments(cap, max_docs);
    if total_proven {
        state.mark_total_proven();
    }
    Some(state)
}

/// Total hits of the parallel per-segment drivers: `(cap, Gte)` when the cap is known to be
/// exceeded (by proof or by the recorded hits), else the merge of the per-segment totals.
fn merge_parallel_total_hits(
    values: impl IntoIterator<Item = TotalHits>,
    track_total_hits: TrackTotalHits,
    total_proven: bool,
    pruning: Option<&CompetitivePruningState>,
) -> TotalHits {
    if let TrackTotalHits::Count(cap) = track_total_hits
        && (total_proven || pruning.is_some_and(CompetitivePruningState::total_exceeds_cap))
    {
        return TotalHits {
            value: cap,
            relation: TotalHitsRelation::Gte,
        };
    }
    merge_outcome_total_hits(values, track_total_hits)
}

fn merge_outcome_hits<'a, I>(outcomes: I, k: usize) -> (Vec<TopKHit>, Option<f32>)
where
    I: IntoIterator<Item = &'a [TopKHit]>,
{
    let mut collector = TopKCollector::new(k, TrackTotalHits::Accurate);
    if k > 0 {
        for hits in outcomes {
            for hit in hits {
                collector.collect_hit(hit.segment_index, hit.doc_id, hit.score);
            }
        }
    }
    let result = collector.finish();
    (result.hits, result.max_score)
}

fn merge_outcome_total_hits(
    values: impl IntoIterator<Item = TotalHits>,
    track_total_hits: TrackTotalHits,
) -> TotalHits {
    let parts: Vec<TotalHits> = values.into_iter().collect();
    match track_total_hits {
        TrackTotalHits::Accurate => {
            let mut total = 0_u64;
            let mut relation = TotalHitsRelation::Eq;
            for part in parts {
                total = total.saturating_add(part.value);
                if part.relation == TotalHitsRelation::Gte {
                    relation = TotalHitsRelation::Gte;
                }
            }
            TotalHits {
                value: total,
                relation,
            }
        }
        TrackTotalHits::Count(cap) => {
            let mut total = 0_u64;
            let mut any_gte = false;
            for part in parts {
                if part.relation == TotalHitsRelation::Gte {
                    any_gte = true;
                } else {
                    total = total.saturating_add(part.value);
                }
            }
            if any_gte || total > cap {
                TotalHits {
                    value: cap,
                    relation: TotalHitsRelation::Gte,
                }
            } else {
                TotalHits {
                    value: total,
                    relation: TotalHitsRelation::Eq,
                }
            }
        }
    }
}

fn match_all_constant_boost(query: &Query) -> Option<f32> {
    match query {
        Query::MatchAll(q) if q.boost.is_finite() => Some(q.boost),
        Query::ConstantScore(q) if q.boost.is_finite() => match q.filter.as_ref() {
            Query::MatchAll(_) => Some(q.boost),
            _ => None,
        },
        _ => None,
    }
}

fn ids_query_constant_boost(query: &Query) -> Option<(&IdsQuery, f32)> {
    match query {
        Query::Ids(q) if q.boost.is_finite() => Some((q, q.boost)),
        Query::ConstantScore(q) if q.boost.is_finite() => {
            ids_query_constant_boost(&q.filter).map(|(ids, _)| (ids, q.boost))
        }
        Query::Bool(b)
            if b.must.is_empty()
                && b.should.is_empty()
                && b.must_not.is_empty()
                && b.minimum_should_match.is_none()
                && b.filter.len() == 1 =>
        {
            ids_query_constant_boost(&b.filter[0]).map(|(ids, _)| (ids, 0.0))
        }
        _ => None,
    }
}

fn unique_ids<'a>(values: &'a [String]) -> Vec<&'a str> {
    if values.len() <= 1 {
        return values.iter().map(String::as_str).collect();
    }
    let mut seen: FastHashSet<&'a str> = FastHashSet::with_capacity(values.len());
    let mut out = Vec::with_capacity(values.len());
    for v in values {
        let s = v.as_str();
        if seen.insert(s) {
            out.push(s);
        }
    }
    out
}

fn lookup_ids_in_segment(
    values: &[String],
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> Vec<u32> {
    if values.is_empty() {
        return Vec::new();
    }
    let id_index = segment.id_primary_index(sec);
    if !id_index.is_present() {
        return Vec::new();
    }
    if values.len() == 1 {
        return id_index
            .lookup(&values[0])
            .map_or_else(Vec::new, |entry| vec![entry.doc_id]);
    }
    let mut docs = Vec::with_capacity(values.len());
    let mut seen: FastHashSet<&str> = FastHashSet::with_capacity(values.len());
    for id in values {
        if !seen.insert(id.as_str()) {
            continue;
        }
        if let Some(entry) = id_index.lookup(id) {
            docs.push(entry.doc_id);
        }
    }
    docs.sort_unstable();
    docs.dedup();
    docs
}

/// Live documents of `segment` that `q` pins, with their rank in the request, in ascending order.
/// An id that is given twice keeps both ranks, the later one last.
fn pinned_docs_in_segment(
    q: &crate::dsl::PinnedQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> Vec<(u32, usize)> {
    let id_index = segment.id_primary_index(sec);
    if !id_index.is_present() {
        return Vec::new();
    }
    let mut docs: Vec<(u32, usize)> = q
        .pinned_ids()
        .into_iter()
        .enumerate()
        .filter_map(|(rank, id)| id_index.lookup(id).map(|entry| (entry.doc_id, rank)))
        .collect();
    docs.sort_unstable();
    docs
}

fn fast_ids_set(
    q: &IdsQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    max_doc: u32,
) -> FastSet {
    let docs = lookup_ids_in_segment(&q.values, segment, sec);
    if docs.is_empty() {
        return FastSet::Empty;
    }
    let mut bits = FixedBitset::new_empty(max_doc);
    for doc_id in docs {
        if doc_id < max_doc {
            bits.set(doc_id);
        }
    }
    FastSet::Bits(Arc::new(bits))
}

fn execute_ids_on_shard(
    ids: &IdsQuery,
    boost: f32,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> QueryExecutionResult {
    let mut result = QueryExecutionResult::default();
    let mut remaining = unique_ids(&ids.values);
    if remaining.is_empty() {
        return result;
    }
    for (seg_idx, &segment) in segments.iter().enumerate() {
        if remaining.is_empty() {
            break;
        }
        result.stats.segments_searched = result.stats.segments_searched.saturating_add(1);
        let id_index = segment.id_primary_index(sec);
        if !id_index.is_present() {
            continue;
        }
        let mut seg_docs = Vec::new();
        let mut i = 0_usize;
        while i < remaining.len() {
            if let Some(entry) = id_index.lookup(remaining[i]) {
                seg_docs.push(entry.doc_id);
                remaining.swap_remove(i);
            } else {
                i += 1;
            }
        }
        if seg_docs.is_empty() {
            continue;
        }
        seg_docs.sort_unstable();
        seg_docs.dedup();
        let seg_ulid = segment.segment_ulid();
        for doc_id in seg_docs {
            result.hits.push(SearchHit {
                segment_index: seg_idx,
                segment_ulid: seg_ulid,
                doc_id,
                score: boost,
            });
        }
    }
    result.stats.docs_matched = result.hits.len() as u64;
    result
}

fn execute_ids_top_k(
    ids: &IdsQuery,
    boost: f32,
    segments: &[&dyn SegmentReader],
    options: TopKSearchOptions<'_>,
) -> QuorixResult<TopKSearchResult> {
    if let Some(tok) = options.cancel {
        tok.check()?;
    }
    let sec = options.security;
    let k = options.from.saturating_add(options.size);
    let mut collector = TopKCollector::new(k, options.track_total_hits);
    let mut exec_stats = QueryExecutionStats::default();
    let mut remaining = unique_ids(&ids.values);
    for (seg_idx, &segment) in segments.iter().enumerate() {
        if remaining.is_empty() {
            break;
        }
        if let Some(tok) = options.cancel {
            tok.check()?;
        }
        exec_stats.segments_searched = exec_stats.segments_searched.saturating_add(1);
        let id_index = segment.id_primary_index(sec);
        if !id_index.is_present() {
            continue;
        }
        let mut seg_docs = Vec::new();
        let mut i = 0_usize;
        while i < remaining.len() {
            if let Some(entry) = id_index.lookup(remaining[i]) {
                seg_docs.push(entry.doc_id);
                remaining.swap_remove(i);
            } else {
                i += 1;
            }
        }
        if seg_docs.is_empty() {
            continue;
        }
        seg_docs.sort_unstable();
        seg_docs.dedup();
        for doc_id in seg_docs {
            collector.collect_hit(seg_idx, doc_id, boost);
        }
    }
    let res = collector.finish();
    exec_stats.docs_matched = res.total_hits.value;
    let hits = res
        .hits
        .iter()
        .skip(options.from)
        .take(options.size)
        .map(|h| SearchHit {
            segment_index: h.segment_index,
            segment_ulid: segments[h.segment_index].segment_ulid(),
            doc_id: h.doc_id,
            score: h.score,
        })
        .collect();
    Ok(TopKSearchResult {
        hits,
        total_hits: res.total_hits,
        max_score: res.max_score,
        strategy: DisjunctionStrategy::Exhaustive,
        bmw_stats: None,
        max_score_stats: None,
        exec_stats,
    })
}

fn query_constant_score(query: &Query) -> Option<f32> {
    match query {
        Query::MatchAll(q) if q.boost.is_finite() && q.boost >= 0.0 => Some(q.boost),
        Query::ConstantScore(q) if q.boost.is_finite() && q.boost >= 0.0 => Some(q.boost),
        Query::Bool(q)
            if q.boost.is_finite()
                && q.boost >= 0.0
                && q.should.is_empty()
                && q.effective_minimum_should_match() == 0
                && q.must.len() <= 2 =>
        {
            if q.must.is_empty() {
                return Some(0.0);
            }
            let mut sum = 0.0_f32;
            for clause in &q.must {
                sum += query_constant_score(clause)?;
            }
            let score = if (q.boost - 1.0).abs() > f32::EPSILON {
                sum * q.boost
            } else {
                sum
            };
            (score.is_finite() && score >= 0.0).then_some(score)
        }
        _ => None,
    }
}

fn execute_match_all_top_k(
    boost: f32,
    segments: &[&dyn SegmentReader],
    options: TopKSearchOptions<'_>,
) -> QuorixResult<TopKSearchResult> {
    if let Some(tok) = options.cancel {
        tok.check()?;
    }
    let sec = options.security;
    let dls_active = sec.has_dls();
    let k = options.from.saturating_add(options.size);
    let stop_after_cap = match options.track_total_hits {
        TrackTotalHits::Count(cap) => Some(cap),
        TrackTotalHits::Accurate => None,
    };
    let mut hits: Vec<TopKHit> = Vec::with_capacity(k.min(4096));
    let mut total_seen = 0_u64;
    let mut exec_stats = QueryExecutionStats::default();
    let mut relation_gte = false;

    for (seg_idx, &segment) in segments.iter().enumerate() {
        if let Some(tok) = options.cancel {
            tok.check()?;
        }
        exec_stats.segments_searched = exec_stats.segments_searched.saturating_add(1);
        let live_docs = segment.effective_live_docs(sec);

        // Constant score: top-k in `(score DESC, segment_index ASC, doc_id ASC)` order is the
        // first `k` live/permitted docs in ascending `(segment_index, doc_id)` order.
        let mut seg_hits = 0_u64;
        let mut next_after_hits = Some(0_u32);
        while hits.len() < k {
            if (seg_hits & 1023) == 0
                && let Some(tok) = options.cancel
            {
                tok.check()?;
            }
            let Some(from_doc) = next_after_hits else {
                break;
            };
            let Some(doc_id) = live_docs.next_live(from_doc) else {
                next_after_hits = None;
                break;
            };
            hits.push(TopKHit {
                segment_index: seg_idx,
                doc_id,
                score: boost,
            });
            seg_hits = seg_hits.saturating_add(1);
            next_after_hits = doc_id.checked_add(1);
        }

        if !dls_active {
            // Unrestricted DLS with no filter: take exact live doc count directly
            // (O(1) for `AllLive`, word-level POPCNT for tombstones only).
            let seg_live = u64::from(live_docs.count_ones());
            total_seen = total_seen.saturating_add(seg_live);
        } else {
            // Fail closed under DLS: count only visible docs from `effective_live_docs(sec)`.
            let mut seg_seen = seg_hits;
            if let Some(d) = next_after_hits {
                let word_count = live_docs.word_count();
                let start_word = (d >> 6) as usize;
                if stop_after_cap.is_none_or(|cap| total_seen.saturating_add(seg_seen) <= cap)
                    && start_word < word_count
                {
                    let first_mask = u64::MAX << (d & 63);
                    seg_seen = seg_seen.saturating_add(u64::from(
                        (live_docs.word(start_word) & first_mask).count_ones(),
                    ));
                    for w in (start_word + 1)..word_count {
                        if (w & 15) == 0
                            && let Some(tok) = options.cancel
                        {
                            tok.check()?;
                        }
                        if let Some(cap) = stop_after_cap
                            && total_seen.saturating_add(seg_seen) > cap
                        {
                            break;
                        }
                        seg_seen =
                            seg_seen.saturating_add(u64::from(live_docs.word(w).count_ones()));
                    }
                }
            }
            total_seen = total_seen.saturating_add(seg_seen);
        }

        if let Some(cap) = stop_after_cap
            && total_seen > cap
            && hits.len() >= k
        {
            relation_gte = true;
            break;
        }
    }

    let total_hits = match options.track_total_hits {
        TrackTotalHits::Accurate => TotalHits {
            value: total_seen,
            relation: TotalHitsRelation::Eq,
        },
        TrackTotalHits::Count(cap) => {
            if total_seen > cap || relation_gte {
                TotalHits {
                    value: cap,
                    relation: TotalHitsRelation::Gte,
                }
            } else {
                TotalHits {
                    value: total_seen,
                    relation: TotalHitsRelation::Eq,
                }
            }
        }
    };
    let max_score = hits.first().map(|h| h.score);
    exec_stats.docs_matched = total_hits.value;
    let out_hits = hits
        .iter()
        .skip(options.from)
        .take(options.size)
        .map(|h| SearchHit {
            segment_index: h.segment_index,
            segment_ulid: segments[h.segment_index].segment_ulid(),
            doc_id: h.doc_id,
            score: h.score,
        })
        .collect();
    Ok(TopKSearchResult {
        hits: out_hits,
        total_hits,
        max_score,
        strategy: DisjunctionStrategy::Exhaustive,
        bmw_stats: None,
        max_score_stats: None,
        exec_stats,
    })
}

/// Executes a Top-K search across a shard, routing eligible scored disjunctions to Block-Max
/// WAND (`<= 12` clauses) or windowed MaxScore (`> 12` clauses) and everything else (filters,
/// ranges, nested bools, `track_total_hits: true`, `size == 0 && from == 0`) to the exhaustive
/// vectorized micro-batch engine. Segments are searched in ascending order so the Top-K threshold
/// tightened on early segments accelerates later ones.
pub fn execute_top_k_on_shard(
    query: &Query,
    segments: &[&dyn SegmentReader],
    options: TopKSearchOptions<'_>,
) -> QuorixResult<TopKSearchResult> {
    let sec = options.security;
    let k = options.from.saturating_add(options.size);
    if let Query::Pinned(p) = query {
        let res = crate::specialized::execute_pinned_on_shard(
            p,
            segments,
            sec,
            options.analyzers,
            QueryExecOptions {
                bm25: options.bm25,
                enable_cbo: options.enable_cbo,
                knn_checked: options.knn_checked,
            },
        )?;
        let (_in_flight_guard, _) = InFlightSearchGuard::enter();
        let mut collector = TopKCollector::new(k, options.track_total_hits);
        for hit in &res.hits {
            collector.collect_hit(hit.segment_index, hit.doc_id, hit.score);
        }
        let result = collector.finish();
        let hits = result
            .hits
            .iter()
            .skip(options.from)
            .take(options.size)
            .map(|h| SearchHit {
                segment_index: h.segment_index,
                segment_ulid: segments[h.segment_index].segment_ulid(),
                doc_id: h.doc_id,
                score: h.score,
            })
            .collect();
        return Ok(TopKSearchResult {
            hits,
            total_hits: result.total_hits,
            max_score: result.max_score,
            strategy: DisjunctionStrategy::Exhaustive,
            bmw_stats: None,
            max_score_stats: None,
            exec_stats: res.stats,
        });
    }
    if let Some((ids, boost)) = ids_query_constant_boost(query) {
        return execute_ids_top_k(ids, boost, segments, options);
    }
    let (_in_flight_guard, in_flight) = InFlightSearchGuard::enter();
    let mut collector = TopKCollector::new(k, options.track_total_hits);
    let mut merged_result: Option<(Vec<TopKHit>, TotalHits, Option<f32>)> = None;
    let mut shard_stats = match options.global_stats {
        Some(global) => ShardStatsView::from_global_stats(segments, sec, global),
        None => ShardStatsView::from_segments(options.stats_segments.unwrap_or(segments), sec)
            .with_similarity_from(segments, options.stats_segments.unwrap_or(segments)),
    };
    let rewritten_opt = if options.knn_checked {
        None
    } else {
        let fallback_cancel = CancellationToken::new();
        let rewrite_cancel = options.cancel.unwrap_or(&fallback_cancel);
        crate::knn_rewrite::rewrite_knn_if_needed(
            query,
            &crate::knn_rewrite::KnnRewriteContext {
                segments,
                sec,
                analyzers: options.analyzers,
                cancel: rewrite_cancel,
                breakers: options.breakers,
                keep_explain_meta: false,
                index_ef_search: None,
            },
        )?
    };
    let effective_query = rewritten_opt.as_ref().unwrap_or(query);
    let optimized_query = if options.enable_cbo {
        optimize_query(effective_query.clone(), &shard_stats)
    } else {
        effective_query.clone()
    };
    let plan_query = fold_plan_boosts(
        lower_multi_field_queries(
            optimized_query,
            &mut shard_stats,
            segments,
            sec,
            options.analyzers,
        )?,
        segments,
        sec,
        options.analyzers,
    );
    if options.force_strategy != Some(DisjunctionStrategy::Exhaustive)
        && let Some(const_boost) = match_all_constant_boost(&plan_query)
    {
        return execute_match_all_top_k(const_boost, segments, options);
    }
    if let Some((ids, boost)) = ids_query_constant_boost(&plan_query) {
        return execute_ids_top_k(ids, boost, segments, options);
    }
    let disj = plan_disjunction(&plan_query, segments, sec, options.analyzers)?;
    let dismax = if disj.is_none() {
        plan_dismax(&plan_query, segments, sec, options.analyzers)?
    } else {
        None
    };

    let strategy = match (&disj, &dismax) {
        (Some(plan), _) => {
            let default = if k == 0 || options.track_total_hits == TrackTotalHits::Accurate {
                DisjunctionStrategy::Exhaustive
            } else if plan.clauses.len() <= 2 {
                // Windowed SIMD MaxScore bulk-scoring is faster for 1-2 clause disjunctions
                // while Block-Max WAND wins on selective 3..=12 clause pivots.
                DisjunctionStrategy::MaxScoreBulk
            } else if plan.clauses.len() <= BMW_MAX_TERMS {
                DisjunctionStrategy::BlockMaxWand
            } else {
                DisjunctionStrategy::MaxScoreBulk
            };
            options.force_strategy.unwrap_or(default)
        }
        (None, Some(_)) => {
            let default = if k == 0 || options.track_total_hits == TrackTotalHits::Accurate {
                DisjunctionStrategy::Exhaustive
            } else {
                DisjunctionStrategy::MaxScoreBulk
            };
            match options.force_strategy.unwrap_or(default) {
                DisjunctionStrategy::MaxScoreBulk => DisjunctionStrategy::MaxScoreBulk,
                _ => DisjunctionStrategy::Exhaustive,
            }
        }
        (None, None) => DisjunctionStrategy::Exhaustive,
    };

    let mut bmw_stats = None;
    let mut max_score_stats = None;
    let mut exec_stats = QueryExecutionStats::default();
    let priv_token = InternalSystemPrivilege::acquire_audited_internal("quorix-query::exec_top_k");
    let max_docs: Vec<u32> = segments
        .iter()
        .map(|segment| segment.doc_count_internal(&priv_token))
        .collect();
    let total_docs: u64 = max_docs.iter().map(|&d| u64::from(d)).sum();
    let should_parallel = segments.len() > 1
        && total_docs >= PARALLEL_MIN_SEGMENT_DOCS
        && !crate::parallel::sequential_forced();

    match (strategy, &disj, &dismax) {
        (DisjunctionStrategy::BlockMaxWand | DisjunctionStrategy::MaxScoreBulk, Some(plan), _) => {
            let mut field_stat_cache: HashMap<String, ShardFieldStats> = HashMap::new();
            let mut cache: HashMap<(String, Vec<u8>), (ShardFieldStats, u64)> = HashMap::new();
            collect_plan_stats(
                &plan_query,
                &mut shard_stats,
                segments,
                sec,
                options.analyzers,
                &mut field_stat_cache,
                &mut cache,
            )?;
            let total_proven = match options.track_total_hits {
                TrackTotalHits::Count(cap) if k > 0 && plan.msm <= 1 => {
                    disjunction_total_exceeds_cap(
                        &[plan],
                        segments,
                        &max_docs,
                        sec,
                        &shard_stats.seg_term_metas,
                        cap,
                    )?
                }
                _ => false,
            };
            if should_parallel {
                let bm25 = options.bm25;
                let track_total_hits = options.track_total_hits;
                let cancel = options.cancel;
                let seg_term_metas = &shard_stats.seg_term_metas;
                let pruning = shared_pruning_state(
                    track_total_hits,
                    &max_docs,
                    total_proven,
                    strategy == DisjunctionStrategy::MaxScoreBulk,
                );
                let pruning_ref = pruning.as_ref();
                let results = parallel_map_indices(segments.len(), |seg_idx| {
                    let view = pruning_ref.map(|p| p.segment_view(seg_idx));
                    run_disjunction_segment(
                        strategy,
                        plan,
                        seg_idx,
                        segments[seg_idx],
                        max_docs[seg_idx],
                        sec,
                        &cache,
                        seg_term_metas,
                        bm25,
                        k,
                        track_total_hits,
                        total_proven,
                        cancel,
                        view.as_ref(),
                    )
                });
                let mut outcomes = Vec::with_capacity(segments.len());
                for result in results {
                    outcomes.push(result?);
                }
                exec_stats.segments_searched = exec_stats
                    .segments_searched
                    .saturating_add(segments.len() as u64);
                let mut bmw_total = BmwStats::default();
                let mut ms_total = MaxScoreStats::default();
                for outcome in &outcomes {
                    if let Some(stats) = outcome.bmw {
                        bmw_total.merge(&stats);
                    }
                    if let Some(stats) = outcome.max_score_stats {
                        ms_total.merge(&stats);
                    }
                }
                let (hits, max_score) =
                    merge_outcome_hits(outcomes.iter().map(|o| o.hits.as_slice()), k);
                let total_hits = merge_parallel_total_hits(
                    outcomes.iter().map(|o| o.total_hits),
                    track_total_hits,
                    total_proven,
                    pruning_ref,
                );
                merged_result = Some((hits, total_hits, max_score));
                if strategy == DisjunctionStrategy::BlockMaxWand {
                    bmw_stats = Some(bmw_total);
                } else {
                    max_score_stats = Some(ms_total);
                }
            } else {
                if total_proven {
                    collector.assume_total_exceeds_cap();
                }
                let mut bmw_total = BmwStats::default();
                let mut ms_total = MaxScoreStats::default();
                for (seg_idx, &segment) in segments.iter().enumerate() {
                    exec_stats.segments_searched += 1;
                    let (bmw, ms) = run_disjunction_into(
                        strategy,
                        plan,
                        seg_idx,
                        segment,
                        max_docs[seg_idx],
                        sec,
                        &cache,
                        &shard_stats.seg_term_metas,
                        options.bm25,
                        &mut collector,
                        options.cancel,
                        None,
                    )?;
                    if let Some(st) = bmw {
                        bmw_total.merge(&st);
                    }
                    if let Some(st) = ms {
                        ms_total.merge(&st);
                    }
                }
                if strategy == DisjunctionStrategy::BlockMaxWand {
                    bmw_stats = Some(bmw_total);
                } else {
                    max_score_stats = Some(ms_total);
                }
            }
        }
        (DisjunctionStrategy::MaxScoreBulk, None, Some(dm_plan)) => {
            let mut field_stat_cache: HashMap<String, ShardFieldStats> = HashMap::new();
            let mut cache: HashMap<(String, Vec<u8>), (ShardFieldStats, u64)> = HashMap::new();
            collect_plan_stats(
                &plan_query,
                &mut shard_stats,
                segments,
                sec,
                options.analyzers,
                &mut field_stat_cache,
                &mut cache,
            )?;
            let dm_field_plans: Vec<&DisjPlan> = dm_plan.fields.iter().collect();
            let total_proven = match options.track_total_hits {
                TrackTotalHits::Count(cap) if k > 0 => disjunction_total_exceeds_cap(
                    &dm_field_plans,
                    segments,
                    &max_docs,
                    sec,
                    &shard_stats.seg_term_metas,
                    cap,
                )?,
                _ => false,
            };
            if should_parallel {
                let bm25 = options.bm25;
                let track_total_hits = options.track_total_hits;
                let cancel = options.cancel;
                let seg_term_metas = &shard_stats.seg_term_metas;
                let pruning = shared_pruning_state(track_total_hits, &max_docs, total_proven, true);
                let pruning_ref = pruning.as_ref();
                let results = parallel_map_indices(segments.len(), |seg_idx| {
                    let view = pruning_ref.map(|p| p.segment_view(seg_idx));
                    run_dismax_segment(
                        dm_plan,
                        seg_idx,
                        segments[seg_idx],
                        max_docs[seg_idx],
                        sec,
                        &cache,
                        seg_term_metas,
                        bm25,
                        k,
                        track_total_hits,
                        total_proven,
                        cancel,
                        view.as_ref(),
                    )
                });
                let mut outcomes = Vec::with_capacity(segments.len());
                for result in results {
                    outcomes.push(result?);
                }
                exec_stats.segments_searched = exec_stats
                    .segments_searched
                    .saturating_add(segments.len() as u64);
                let mut ms_total = MaxScoreStats::default();
                for outcome in &outcomes {
                    if let Some(stats) = outcome.max_score_stats {
                        ms_total.merge(&stats);
                    }
                }
                let (hits, max_score) =
                    merge_outcome_hits(outcomes.iter().map(|o| o.hits.as_slice()), k);
                let total_hits = merge_parallel_total_hits(
                    outcomes.iter().map(|o| o.total_hits),
                    track_total_hits,
                    total_proven,
                    pruning_ref,
                );
                merged_result = Some((hits, total_hits, max_score));
                max_score_stats = Some(ms_total);
            } else {
                if total_proven {
                    collector.assume_total_exceeds_cap();
                }
                let mut ms_total = MaxScoreStats::default();
                for (seg_idx, &segment) in segments.iter().enumerate() {
                    exec_stats.segments_searched += 1;
                    if let Some(st) = run_dismax_into(
                        dm_plan,
                        seg_idx,
                        segment,
                        max_docs[seg_idx],
                        sec,
                        &cache,
                        &shard_stats.seg_term_metas,
                        options.bm25,
                        &mut collector,
                        options.cancel,
                        None,
                    )? {
                        ms_total.merge(&st);
                    }
                }
                max_score_stats = Some(ms_total);
            }
        }
        _ => {
            let prepared = PreparedShardPlan::from_lowered(
                plan_query,
                &mut shard_stats,
                segments,
                sec,
                options.analyzers,
                options.bm25,
            )?
            .with_breakers(options.breakers.cloned());
            let track_total_hits = options.track_total_hits;
            let cancel = options.cancel;
            let analyzers = options.analyzers;
            let needs_score = k > 0;
            let sequential_only = crate::parallel::sequential_forced();

            // One driver for every shape: a list of window-range tasks over segments, executed by
            // `workers` workers that pull tasks from a shared counter. Competitive pruning and
            // per-segment term resolution apply to all of them, including one worker.
            let (workers, split_single_segment) = if sequential_only {
                (1, false)
            } else if segments.len() > 1 {
                let w = if should_parallel {
                    adaptive_worker_count(
                        segments.len(),
                        crate::parallel::PARALLEL_MAX_THREADS,
                        in_flight,
                    )
                } else {
                    1
                };
                (w, false)
            } else if segments.len() == 1 && max_docs[0] >= INTRA_SEGMENT_PARALLEL_MIN_DOCS {
                let window_count = (max_docs[0] as usize).div_ceil(MICRO_BATCH_DOCS);
                let w = adaptive_worker_count(
                    window_count,
                    INTRA_SEGMENT_PARALLEL_MAX_WORKERS,
                    in_flight,
                );
                (w, w > 1)
            } else {
                (1, false)
            };

            let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
            if split_single_segment {
                let window_count = (max_docs[0] as usize).div_ceil(MICRO_BATCH_DOCS);
                let chunk_size = window_count.div_ceil(workers);
                let mut start = 0;
                while start < window_count {
                    let end = (start + chunk_size).min(window_count);
                    tasks.push((0, start, end));
                    start = end;
                }
            } else {
                for (seg_idx, &max_doc) in max_docs.iter().enumerate() {
                    tasks.push((seg_idx, 0, (max_doc as usize).div_ceil(MICRO_BATCH_DOCS)));
                }
            }
            let active_workers = workers.min(tasks.len()).max(1);

            // Shared filter caches and one pre-resolved plan only pay off when several workers
            // walk windows of the same segment; otherwise the lazy per-segment caches are used.
            let (shared_filters, resolved_plan) = if split_single_segment {
                // Resolved first: range filters verified against doc values need no bitset.
                let resolved = ResolvedSegmentPlan::resolve(
                    &prepared.plan,
                    segments[0],
                    sec,
                    analyzers,
                    needs_score,
                    &prepared.term_stat_cache,
                    &prepared.seg_term_metas,
                    prepared.bm25,
                    cancel,
                    prepared.breakers.as_ref(),
                )?;
                let shared = precompute_shared_filter_caches(
                    &prepared.plan,
                    segments[0],
                    sec,
                    max_docs[0],
                    &resolved.verified_ranges,
                )?;
                exec_stats.bkd_cells_visited = exec_stats
                    .bkd_cells_visited
                    .saturating_add(shared.bkd_cells_visited);
                ((!shared.is_empty()).then_some(shared), Some(resolved))
            } else {
                (None, None)
            };
            let shared_ref = shared_filters.as_ref();
            let resolved_ref = resolved_plan.as_ref();
            let pruning = match (needs_score, track_total_hits) {
                (true, TrackTotalHits::Count(cap)) => {
                    Some(CompetitivePruningState::for_segments(cap, &max_docs))
                }
                _ => None,
            };
            let pruning_ref = pruning.as_ref();
            let next_task = std::sync::atomic::AtomicUsize::new(0);
            let prepared_ref = &prepared;
            let tasks_ref = &tasks;
            let outcomes: Vec<QuorixResult<ExhaustiveSegmentOutcome>> =
                parallel_run_workers(active_workers, |_worker| {
                    let mut local = TopKCollector::new(k, track_total_hits);
                    let mut stats = QueryExecutionStats::default();
                    loop {
                        let t = next_task.fetch_add(1, Ordering::Relaxed);
                        let Some(&(seg_idx, start_win, end_win)) = tasks_ref.get(t) else {
                            break;
                        };
                        let view = pruning_ref.map(|p| p.segment_view(seg_idx));
                        let view_ref = view.as_ref();
                        let st = prepared_ref.eval_segment_window_range(
                            segments[seg_idx],
                            sec,
                            analyzers,
                            needs_score,
                            cancel,
                            start_win,
                            end_win,
                            shared_ref,
                            view_ref,
                            resolved_ref,
                            None,
                            |base_doc, out_mask, out_scores| {
                                if let Some(p) = view_ref {
                                    p.record_hits(u64::from(out_mask.count_ones()));
                                }
                                out_mask.for_each_active(|rel| {
                                    local.collect_hit(
                                        seg_idx,
                                        base_doc + u32::from(rel),
                                        out_scores.0[rel as usize],
                                    );
                                });
                                if let Some(p) = view_ref
                                    && let Some((score, bottom_seg, bottom_doc)) =
                                        local.heap_bottom_hit()
                                {
                                    p.publish_bottom(score, bottom_seg, bottom_doc);
                                }
                                Ok(())
                            },
                        )?;
                        accumulate_exec_stats(&mut stats, &st);
                    }
                    let result = local.finish();
                    Ok(ExhaustiveSegmentOutcome {
                        hits: result.hits,
                        total_hits: result.total_hits,
                        stats,
                    })
                });
            let mut valid_outcomes = Vec::with_capacity(outcomes.len());
            for outcome in outcomes {
                valid_outcomes.push(outcome?);
            }
            let mut merged_stats = QueryExecutionStats::default();
            for outcome in &valid_outcomes {
                accumulate_exec_stats(&mut merged_stats, &outcome.stats);
            }
            if split_single_segment {
                merged_stats.segments_searched = 1;
            }
            accumulate_exec_stats(&mut exec_stats, &merged_stats);
            let (hits, max_score) =
                merge_outcome_hits(valid_outcomes.iter().map(|o| o.hits.as_slice()), k);
            let total_hits = match (track_total_hits, pruning_ref) {
                (TrackTotalHits::Count(cap), Some(p)) if p.global_hits() > cap => TotalHits {
                    value: cap,
                    relation: TotalHitsRelation::Gte,
                },
                _ => merge_outcome_total_hits(
                    valid_outcomes.iter().map(|o| o.total_hits),
                    track_total_hits,
                ),
            };
            merged_result = Some((hits, total_hits, max_score));
        }
    }

    let (result_hits, total_hits, max_score) = if let Some(merged) = merged_result {
        merged
    } else {
        let result = collector.finish();
        (result.hits, result.total_hits, result.max_score)
    };
    exec_stats.docs_matched = total_hits.value;
    let hits = result_hits
        .iter()
        .skip(options.from)
        .take(options.size)
        .map(|h| SearchHit {
            segment_index: h.segment_index,
            segment_ulid: segments[h.segment_index].segment_ulid(),
            doc_id: h.doc_id,
            score: h.score,
        })
        .collect();
    Ok(TopKSearchResult {
        hits,
        total_hits,
        max_score,
        strategy: if matches!(strategy, DisjunctionStrategy::Exhaustive)
            || (disj.is_none()
                && (dismax.is_none() || strategy != DisjunctionStrategy::MaxScoreBulk))
        {
            DisjunctionStrategy::Exhaustive
        } else {
            strategy
        },
        bmw_stats,
        max_score_stats,
        exec_stats,
    })
}

#[cfg(test)]
mod filter_cache_tests {
    use super::*;

    fn key(i: u32) -> SegmentFilterCacheKey {
        SegmentFilterCacheKey {
            cache_id: 0,
            segment_ulid: SegmentUlid::from_bytes([1; 16]),
            filter_key: FilterCacheKey::Term(TermFilterCacheKey {
                field: "f".to_owned(),
                term: i.to_string(),
            }),
        }
    }

    fn bitset(bits: u32) -> Arc<FixedBitset> {
        Arc::new(FixedBitset::new_empty(bits))
    }

    #[test]
    fn evicts_by_bytes_and_rejects_oversized_entries() {
        // 4096 bits = 512 bytes per bitset; budget 2048 bytes, per-entry limit 1024 bytes.
        let mut cache = SegmentFilterBitsetCache::with_limits(512, 2048, 1024);
        for i in 0..10 {
            cache.insert(key(i), bitset(4096));
            assert!(cache.bytes <= 2048);
        }
        assert_eq!(cache.entries.len(), 4);
        assert_eq!(cache.bytes, 4 * 512);
        assert!(cache.get(&key(9)).is_some());
        assert!(cache.get(&key(0)).is_none());

        cache.insert(key(100), bitset(16_384));
        assert!(
            cache.get(&key(100)).is_none(),
            "oversized bitset must not be cached"
        );
        assert_eq!(cache.entries.len(), 4);

        // A larger accepted entry evicts several older ones to stay within budget.
        cache.insert(key(101), bitset(8192));
        assert!(cache.bytes <= 2048);
        assert!(cache.get(&key(101)).is_some());
        assert_eq!(
            cache.bytes,
            cache
                .entries
                .values()
                .map(|(b, _)| bitset_payload_bytes(b))
                .sum::<usize>()
        );
    }

    #[test]
    fn counts_in_breaker_and_evicts_before_refusing_reservation() {
        use quorix_common::{BreakerKind, BreakerLimits, CircuitBreakerRegistry};

        let cap = 2048u64;
        let reg = CircuitBreakerRegistry::with_batch_size(
            BreakerLimits {
                parent: cap,
                request: cap,
                in_flight_requests: cap,
                fielddata: cap,
                knn: cap,
                script: cap,
            },
            0,
        );
        let cache = Arc::new(RwLock::new(SegmentFilterBitsetCache::with_limits(
            64, 2048, 1024,
        )));
        assert!(cache.write().unwrap().bind_breakers(reg.clone()));
        let weak = Arc::downgrade(&cache);
        reg.register_reclaimer(
            BreakerKind::Fielddata,
            Arc::new(move |needed| {
                weak.upgrade()
                    .and_then(|c| c.write().ok().map(|mut g| g.evict_bytes(needed)))
                    .unwrap_or(0)
            }),
        );

        for i in 0..4 {
            cache.write().unwrap().insert(key(i), bitset(4096));
        }
        assert_eq!(reg.estimated_bytes(BreakerKind::Fielddata), 2048);

        let _req = reg
            .reserve(BreakerKind::Request, 1200)
            .expect("parent pressure must evict cached filter bitsets");
        assert!(cache.read().unwrap().bytes <= 848);
        assert!(reg.estimated_bytes(BreakerKind::Parent) <= cap);
    }

    #[test]
    fn production_limits_cap_entry_size() {
        let mut cache = SegmentFilterBitsetCache::new();
        let huge_bits = (SEGMENT_FILTER_CACHE_MAX_ENTRY_BYTES * 8 + 64) as u32;
        cache.insert(key(1), bitset(huge_bits));
        assert!(cache.entries.is_empty());
        cache.insert(key(2), bitset(1 << 20));
        assert_eq!(cache.entries.len(), 1);
    }
}

#[cfg(test)]
mod cancel_tests {
    use super::*;
    use quorix_index::{QsegReader, QsegSegmentReader, QsegWriter};

    #[test]
    fn prepared_plan_and_top_k_abort_when_cancelled() {
        let ulid = SegmentUlid::from_bytes([7; 16]);
        let qseg = QsegWriter::new(ulid, 64).expect("qseg writer");
        let (bytes, _) = qseg.into_bytes().expect("into_bytes");
        let seg = QsegSegmentReader::from_qseg(
            std::sync::Arc::new(QsegReader::open_bytes(bytes).expect("open")),
            None,
            None,
        )
        .expect("segment reader");
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();
        let query = Query::match_all();
        let token = CancellationToken::new();
        token.cancel();

        let prepared = PreparedShardPlan::prepare(
            &query,
            &[&seg],
            &sec,
            &analyzers,
            QueryExecOptions::default(),
        )
        .expect("prepare");
        let res = prepared.eval_segment_windows(
            &seg,
            &sec,
            &analyzers,
            false,
            Some(&token),
            |_base, _mask, _scores| Ok(()),
        );
        assert!(matches!(res, Err(QuorixError::TaskCancelled { .. })));

        let mut opts = TopKSearchOptions::new(&analyzers, &sec);
        opts.cancel = Some(&token);
        let top_k = execute_top_k_on_segment(&query, &seg, opts);
        assert!(matches!(top_k, Err(QuorixError::TaskCancelled { .. })));
    }
}

#[cfg(test)]
mod parallel_parity_tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use quorix_index::{
        BkdFieldBuilder, BkdKeyKind, BkdSectionWriter, DocValuesSectionWriter, FieldBm25Stats,
        FieldInfoEntry, FieldInfosProto, NormsWriter, PostingInput, PostingsSectionWriter,
        QsegReader, QsegSegmentReader, QsegWriter, SectionKind, TermDictSectionWriter, TermMeta,
        int_to_byte4,
    };

    use super::*;
    use crate::parse_query_dsl;

    const SEGMENTS: usize = 8;
    const DOCS_PER_SEG: u32 = 2_600;

    fn field_entry(
        fid: u32,
        name: &str,
        field_type: &str,
        indexed: bool,
        doc_values: bool,
        norms: bool,
    ) -> FieldInfoEntry {
        FieldInfoEntry {
            field_id: fid,
            name: name.to_owned(),
            field_type: field_type.to_owned(),
            multi_valued: false,
            indexed,
            doc_values,
            stored: false,
            norms,
            has_positions: false,
            has_offsets: false,
            analyzer: if field_type == "text" {
                Some("standard".to_owned())
            } else {
                None
            },
            similarity: if field_type == "text" {
                Some("BM25".to_owned())
            } else {
                None
            },
        }
    }

    pub(super) fn build_multi_segment_fixture() -> Vec<QsegSegmentReader> {
        let mut segments = Vec::with_capacity(SEGMENTS);
        for seg_idx in 0..SEGMENTS {
            let base = (seg_idx as u32) * DOCS_PER_SEG;
            let ulid = SegmentUlid::from_bytes([(seg_idx + 1) as u8; 16]);
            let mut qseg = QsegWriter::new(ulid, DOCS_PER_SEG).expect("qseg writer");
            qseg.add_field_infos(&FieldInfosProto {
                schema_version: 1,
                fields: vec![
                    field_entry(1, "title", "text", true, false, true),
                    field_entry(2, "status", "keyword", true, false, false),
                    field_entry(3, "price", "long", true, true, false),
                ],
            })
            .expect("field infos");

            let mut title_map: BTreeMap<&'static str, Vec<PostingInput>> = BTreeMap::new();
            let mut status_map: BTreeMap<&'static str, Vec<PostingInput>> = BTreeMap::new();
            let mut norms = Vec::with_capacity(DOCS_PER_SEG as usize);
            let mut prices: Vec<Option<i64>> = Vec::with_capacity(DOCS_PER_SEG as usize);
            let mut title_dc = 0_u64;
            let mut title_ttf = 0_u64;
            for local in 0..DOCS_PER_SEG {
                let g = base + local;
                let mut terms: Vec<&'static str> = Vec::with_capacity(4);
                if g.is_multiple_of(2) {
                    terms.push("espresso");
                }
                if g.is_multiple_of(3) {
                    terms.push("machine");
                }
                terms.push(match g % 4 {
                    0 => "gear",
                    1 => "grinder",
                    2 => "barista",
                    _ => "roaster",
                });
                let len = terms.len() as u32;
                norms.push(int_to_byte4(len));
                title_dc += 1;
                title_ttf += u64::from(len);
                for term in &terms {
                    title_map.entry(*term).or_default().push(PostingInput::new(
                        local,
                        1,
                        norms[local as usize],
                    ));
                }
                let status = if g.is_multiple_of(2) {
                    "active"
                } else {
                    "archived"
                };
                status_map
                    .entry(status)
                    .or_default()
                    .push(PostingInput::new(local, 1, 0));
                prices.push(Some(i64::from((g * 37) % 1_000)));
            }

            let mut posts = PostingsSectionWriter::new();
            let mut dict = TermDictSectionWriter::new();
            let mut entries: Vec<(Vec<u8>, TermMeta)> = Vec::new();
            for (term, inputs) in &title_map {
                let meta = posts.write_term(inputs, true).expect("title postings");
                entries.push((term.as_bytes().to_vec(), TermMeta::from(&meta)));
            }
            dict.write_field(
                1,
                u64::from(DOCS_PER_SEG),
                entries.iter().map(|(k, m)| (k.as_slice(), *m)),
            )
            .expect("title dict");
            let mut status_entries: Vec<(Vec<u8>, TermMeta)> = Vec::new();
            for (term, inputs) in &status_map {
                let meta = posts.write_term(inputs, false).expect("status postings");
                status_entries.push((term.as_bytes().to_vec(), TermMeta::from(&meta)));
            }
            dict.write_field(
                2,
                u64::from(DOCS_PER_SEG),
                status_entries.iter().map(|(k, m)| (k.as_slice(), *m)),
            )
            .expect("status dict");
            let (dict_bytes, _) = dict.finish().expect("dict finish");

            let mut norms_writer = NormsWriter::new(DOCS_PER_SEG).expect("norms writer");
            norms_writer
                .add_field(quorix_common::FieldId::new(1), norms)
                .expect("norms add");
            let mut dv_writer = DocValuesSectionWriter::new(DOCS_PER_SEG).expect("dv writer");
            dv_writer
                .add_i64_column(quorix_common::FieldId::new(3), &prices)
                .expect("price dv");
            let (dv_bytes, _) = dv_writer.finish().expect("dv finish");

            let mut bkd_writer = BkdSectionWriter::new();
            let mut price_bkd = BkdFieldBuilder::with_max_points_in_leaf(
                quorix_common::FieldId::new(3),
                BkdKeyKind::I64,
                16,
            )
            .expect("price bkd");
            for (local, price) in prices.iter().enumerate() {
                if let Some(v) = price {
                    price_bkd.add_i64(local as u32, *v).expect("add price");
                }
            }
            bkd_writer
                .add_field_builder(price_bkd)
                .expect("add price bkd");
            let bkd_bytes = bkd_writer.finish().expect("bkd finish");

            qseg.set_field_stats(vec![FieldBm25Stats {
                field_id: 1,
                doc_count: title_dc,
                sum_total_term_freq: title_ttf,
                sum_doc_freq: title_map.values().map(|v| v.len() as u64).sum(),
            }]);
            qseg.add_section(SectionKind::TermDictFst, dict_bytes)
                .expect("term dict section");
            qseg.add_section(SectionKind::Postings, posts.finish())
                .expect("postings section");
            qseg.add_section(SectionKind::DocValues, dv_bytes)
                .expect("dv section");
            qseg.add_section(SectionKind::BkdPoints, bkd_bytes)
                .expect("bkd section");
            norms_writer
                .finish_into_qseg(&mut qseg)
                .expect("norms finish");
            let (raw, _) = qseg.into_bytes().expect("qseg bytes");
            let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
            segments
                .push(QsegSegmentReader::from_qseg(reader, None, None).expect("segment reader"));
        }
        segments
    }

    #[test]
    fn parallel_top_k_matches_sequential_for_match_multi_match_and_bool_filter() {
        let segments = build_multi_segment_fixture();
        let seg_refs: Vec<&dyn SegmentReader> =
            segments.iter().map(|s| s as &dyn SegmentReader).collect();
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();
        let queries = [
            ("match", r#"{"match":{"title":"espresso machine"}}"#),
            (
                "multi_match",
                r#"{"multi_match":{"query":"espresso machine","fields":["title^2"]}}"#,
            ),
            (
                "bool_filter_range",
                r#"{"bool":{"must":[{"match":{"title":"espresso"}}],"filter":[{"term":{"status":"active"}},{"range":{"price":{"gte":100,"lte":800}}}]}}"#,
            ),
            (
                "bool_should",
                r#"{"bool":{"should":[{"term":{"title":"espresso"}},{"term":{"title":"machine"}},{"term":{"title":"gear"}}]}}"#,
            ),
        ];

        for (name, json) in queries {
            let query = parse_query_dsl(json).expect("parse query");
            let run_with = |force_seq: bool| {
                crate::parallel::set_force_sequential(force_seq);
                let mut opts = TopKSearchOptions::new(&analyzers, &sec);
                opts.size = 10;
                let result = execute_top_k_on_shard(&query, &seg_refs, opts).expect("exec");
                crate::parallel::set_force_sequential(false);
                result
            };
            let parallel = run_with(false);
            let sequential = run_with(true);
            let p_hits: Vec<_> = parallel
                .hits
                .iter()
                .map(|h| (h.segment_index, h.doc_id, h.score.to_bits()))
                .collect();
            let s_hits: Vec<_> = sequential
                .hits
                .iter()
                .map(|h| (h.segment_index, h.doc_id, h.score.to_bits()))
                .collect();
            assert_eq!(p_hits, s_hits, "hits parity for {name}");
            assert_eq!(
                parallel.total_hits, sequential.total_hits,
                "total parity for {name}"
            );
            assert_eq!(
                parallel.max_score.map(f32::to_bits),
                sequential.max_score.map(f32::to_bits),
                "max_score parity for {name}"
            );
            if name == "match" || name == "bool_should" {
                assert_ne!(
                    parallel.strategy,
                    DisjunctionStrategy::Exhaustive,
                    "default TrackTotalHits::Count(10_000) must activate pruning for {name}"
                );
            }
        }
    }

    #[test]
    fn filter_memo_matches_structurally_and_keeps_float_zero_signs_apart() {
        use crate::dsl::RangeValue;
        let range = |lower: RangeBound, upper: RangeBound| RangeQuery {
            relation: crate::dsl::RangeRelation::Intersects,
            field: "price".to_owned(),
            lower,
            upper,
            boost: 1.0,
        };
        let q = range(
            RangeBound::Included(RangeValue::Int(5)),
            RangeBound::Excluded(RangeValue::Float(0.0)),
        );
        let key = RangeCacheKey::from_query(&q);
        let bitset = Arc::new(FixedBitset::new_empty(2048));
        let mut memo = FilterMemo::default();
        assert!(memo.range_lookup(&q).is_none());
        memo.range_insert(&key, &bitset);
        memo.range_insert(&key, &bitset);
        assert_eq!(memo.ranges.len(), 1);
        assert!(memo.range_lookup(&q).is_some());
        // Different bound kind, value, or float zero sign must not alias.
        let excl = range(
            RangeBound::Excluded(RangeValue::Int(5)),
            RangeBound::Excluded(RangeValue::Float(0.0)),
        );
        let neg_zero = range(
            RangeBound::Included(RangeValue::Int(5)),
            RangeBound::Excluded(RangeValue::Float(-0.0)),
        );
        assert!(memo.range_lookup(&excl).is_none());
        assert!(memo.range_lookup(&neg_zero).is_none());

        memo.term_insert("tag", &TermValue::Float(0.0), &bitset);
        assert!(memo.term_lookup("tag", &TermValue::Float(0.0)).is_some());
        assert!(memo.term_lookup("tag", &TermValue::Float(-0.0)).is_none());
        assert!(memo.term_lookup("other", &TermValue::Float(0.0)).is_none());
        assert!(memo.term_lookup("tag", &TermValue::Int(0)).is_none());

        let fid = quorix_common::FieldId::new(3);
        memo.float_insert("score", &TermValue::String("1.5".to_owned()), fid, 1.5);
        assert_eq!(
            memo.float_lookup("score", &TermValue::String("1.5".to_owned())),
            Some((fid, 1.5))
        );
        assert!(memo.float_lookup("score", &TermValue::Int(1)).is_none());
    }

    #[test]
    fn clean_score_boxes_stay_zero_after_masked_writes() {
        let mut scratch = WindowScratch::new();
        let mut mask = SelectionMask::new_empty();
        mask.set(3);
        mask.set(700);
        let mut buf = scratch.take_clean_box();
        buf.0[3] = 2.0;
        buf.0[700] = 5.0;
        scratch.give_clean_box(buf, Some(&mask));
        let again = scratch.take_clean_box();
        assert!(again.0.iter().all(|&v| v == 0.0));
        let mut again = again;
        again.0[9] = 1.0;
        scratch.give_clean_box(again, None);
        assert!(scratch.take_clean_box().0.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn filter_cost_class_runs_bitset_leaves_first() {
        use crate::dsl::MatchPhraseQuery;
        let range = Query::Range(RangeQuery {
            relation: crate::dsl::RangeRelation::Intersects,
            field: "price".to_owned(),
            lower: RangeBound::Unbounded,
            upper: RangeBound::Unbounded,
            boost: 1.0,
        });
        let phrase = Query::MatchPhrase(MatchPhraseQuery::new("title", "a b"));
        assert_eq!(filter_cost_class(&range), 0);
        assert_eq!(filter_cost_class(&phrase), 1);
    }

    #[test]
    fn competitive_pruning_orders_ties_by_segment_then_doc() {
        let state = CompetitivePruningState::for_segments(0, &[100, 50, 70]);
        state.record_hits(1);
        // Bottom of a full heap is (segment 1, doc 10) -> global key 110.
        state.publish_bottom(2.0, 1, 10);
        let seg0 = state.segment_view(0);
        let seg1 = state.segment_view(1);
        let seg2 = state.segment_view(2);
        // Earlier segment wins equal-score ties whatever its doc id is.
        assert!(!seg0.can_skip(2.0, 99));
        // Same segment: only higher doc ids lose.
        assert!(!seg1.can_skip(2.0, 10));
        assert!(seg1.can_skip(2.0, 11));
        // Later segment loses every equal-score tie, even with doc id 0.
        assert!(seg2.can_skip(2.0, 0));
        // Lower scores always lose, higher scores never.
        assert!(seg0.can_skip(1.9, 0));
        assert!(!seg2.can_skip(2.1, 69));
        // A bottom from an earlier segment tightens, a later one does not loosen.
        state.publish_bottom(2.0, 0, 5);
        assert!(seg1.can_skip(2.0, 0));
        state.publish_bottom(2.0, 2, 0);
        assert!(seg1.can_skip(2.0, 0));
        assert!(!seg0.can_skip(2.0, 5));
        assert!(seg0.can_skip(2.0, 6));
    }

    #[test]
    fn proven_total_enables_the_shared_bound_without_recorded_hits() {
        let state = CompetitivePruningState::for_segments(1_000, &[100, 50]);
        state.publish_bottom(2.0, 0, 10);
        let seg1 = state.segment_view(1);
        assert!(seg1.min_competitive_bound().is_none());
        assert!(!state.total_exceeds_cap());
        state.mark_total_proven();
        assert!(state.total_exceeds_cap());
        assert!(seg1.min_competitive_bound().is_some());
        // Segment 1 sorts after the bottom (segment 0, doc 10): ties lose for every doc.
        let bound = seg1.min_competitive_bound().unwrap();
        assert_eq!(bound.min_score_for(0), 2.0);
        // Segment 0 windows at or before the bottom doc may hold a winning tie.
        let seg0 = state.segment_view(0);
        let bound0 = seg0.min_competitive_bound().unwrap();
        assert_eq!(bound0.min_score_for(10), crate::top_k::prev_score(2.0));
        assert_eq!(bound0.min_score_for(0), crate::top_k::prev_score(2.0));
        assert_eq!(bound0.min_score_for(11), 2.0);
        // The recorded hit count alone also proves the cap is exceeded.
        let counted = CompetitivePruningState::for_segments(3, &[10]);
        counted.record_hits(3);
        assert!(!counted.total_exceeds_cap());
        counted.record_hits(1);
        assert!(counted.total_exceeds_cap());
    }

    #[test]
    fn shared_bound_min_score_is_strict_when_keys_overflow() {
        let state = CompetitivePruningState::for_segments(0, &[u32::MAX, 10]);
        state.mark_total_proven();
        state.publish_bottom(2.0, 0, 7);
        let bound = state.segment_view(1).min_competitive_bound().unwrap();
        assert_eq!(bound.min_score_for(0), crate::top_k::prev_score(2.0));
        assert_eq!(bound.min_score_for(u32::MAX), crate::top_k::prev_score(2.0));
    }

    #[test]
    fn competitive_pruning_key_overflow_falls_back_to_strict_scores() {
        let state = CompetitivePruningState::for_segments(0, &[u32::MAX, 10]);
        state.record_hits(1);
        state.publish_bottom(2.0, 0, 7);
        let seg1 = state.segment_view(1);
        assert!(seg1.can_skip(1.9, 0));
        // Ties are never pruned when segment keys cannot be ordered in u32.
        assert!(!seg1.can_skip(2.0, 0));
        assert!(!state.segment_view(0).can_skip(2.0, u32::MAX - 1));
    }

    #[test]
    fn competitive_pruning_can_skip_handles_ties_and_doc_order() {
        let state = CompetitivePruningState::new(10);

        // Inactive until hits exceed cap and a positive finite score is published.
        assert!(!state.can_skip(0.1, u32::MAX));
        state.publish_min_competitive_score(2.0, 500);
        assert_eq!(state.global_hits(), 0);
        assert!(!state.can_skip(1.0, 999));

        state.record_hits(10);
        assert!(!state.can_skip(1.0, 999));

        state.record_hits(1);
        assert_eq!(state.min_competitive_score(), Some(2.0));
        assert_eq!(state.bound_tuple(), Some((2.0, 500)));

        // Lower score always skips regardless of doc key.
        assert!(state.can_skip(1.9, 0));
        assert!(state.can_skip(1.9, 500));
        assert!(state.can_skip(1.9, 900));

        // Equal score skips only strictly higher doc keys.
        assert!(!state.can_skip(2.0, 499));
        assert!(!state.can_skip(2.0, 500));
        assert!(state.can_skip(2.0, 501));

        // Higher score never skips regardless of doc key.
        assert!(!state.can_skip(2.1, u32::MAX));

        // Equal score with lower doc key tightens the bound; higher doc key does not loosen it.
        state.publish_min_competitive_score(2.0, 100);
        assert_eq!(state.bound_tuple(), Some((2.0, 100)));
        assert!(state.can_skip(2.0, 101));
        assert!(!state.can_skip(2.0, 100));
        state.publish_min_competitive_score(2.0, 900);
        assert_eq!(state.bound_tuple(), Some((2.0, 100)));

        // Higher score supersedes even with a larger doc key.
        state.publish_min_competitive_score(3.0, 999);
        assert_eq!(state.bound_tuple(), Some((3.0, 999)));
        assert!(state.can_skip(2.0, 0));
        assert!(!state.can_skip(3.0, 999));
        assert!(state.can_skip(3.0, 1_000));

        // Edge case: bottom_doc == u32::MAX must still encode a non-zero packed value.
        let edge = CompetitivePruningState::new(0);
        edge.record_hits(1);
        edge.publish_min_competitive_score(1.5, u32::MAX);
        assert_eq!(edge.bound_tuple(), Some((1.5, u32::MAX)));
        assert!(!edge.can_skip(1.5, u32::MAX));
        assert!(edge.can_skip(1.4, u32::MAX));
    }
}

#[cfg(test)]
mod window_gate_tests {
    use quorix_index::QsegSegmentReader;

    use super::parallel_parity_tests::build_multi_segment_fixture;
    use super::*;
    use crate::parse_query_dsl;

    fn prepare(json: &str, seg: &QsegSegmentReader) -> (PreparedShardPlan, AnalyzerRegistry) {
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();
        let query = parse_query_dsl(json).expect("parse");
        let refs: Vec<&dyn SegmentReader> = vec![seg];
        let plan = PreparedShardPlan::prepare(
            &query,
            &refs,
            &sec,
            &analyzers,
            QueryExecOptions::default(),
        )
        .expect("prepare");
        (plan, analyzers)
    }

    #[test]
    fn window_gate_skips_and_stops_before_any_window_is_evaluated() {
        let segments = build_multi_segment_fixture();
        let seg = &segments[0];
        let (plan, analyzers) = prepare(r#"{"term":{"status":"active"}}"#, seg);
        let sec = SecurityContext::unrestricted();
        let cancel = CancellationToken::new();
        let window_count = 2_600_usize.div_ceil(MICRO_BATCH_DOCS);
        assert!(window_count >= 3);

        let mut seen_windows: Vec<u32> = Vec::new();
        let mut gate_calls: Vec<u32> = Vec::new();
        let mut gate = |base_doc: u32| {
            gate_calls.push(base_doc);
            match base_doc / MICRO_BATCH_DOCS as u32 {
                1 => WindowGate::Skip,
                2 => WindowGate::Stop,
                _ => WindowGate::Run,
            }
        };
        let stats = plan
            .eval_segment_window_range_gated(
                seg,
                0,
                0,
                window_count,
                &sec,
                &analyzers,
                &cancel,
                false,
                Some(&mut gate),
                |base_doc, mask, _| {
                    assert!(!mask.is_empty());
                    seen_windows.push(base_doc);
                    Ok(())
                },
            )
            .expect("gated eval");
        assert_eq!(gate_calls, vec![0, 1024, 2048]);
        assert_eq!(seen_windows, vec![0]);
        assert_eq!(stats.windows_evaluated, 1);
    }

    /// The plan-wide cap is known before the first window: a bound above every possible score
    /// stops the range without evaluating any window, a bound below the best score does not.
    #[test]
    fn plan_wide_cap_stops_before_first_window_for_bool_and_dis_max_roots() {
        let segments = build_multi_segment_fixture();
        let seg = &segments[0];
        let sec = SecurityContext::unrestricted();
        let queries = [
            r#"{"bool":{"should":[{"term":{"title":"espresso"}},{"term":{"title":"machine"}}],"boost":2.0}}"#,
            r#"{"bool":{"must":[{"term":{"title":"espresso"}}],"should":[{"term":{"title":"gear"}}]}}"#,
            r#"{"dis_max":{"queries":[{"term":{"title":"espresso"}},{"term":{"title":"machine"}}],"tie_breaker":0.3}}"#,
        ];
        for json in queries {
            let (plan, analyzers) = prepare(json, seg);
            let query = parse_query_dsl(json).expect("parse");
            let refs: Vec<&dyn SegmentReader> = vec![seg];
            let mut opts = TopKSearchOptions::new(&analyzers, &sec);
            opts.size = 1;
            let best = execute_top_k_on_shard(&query, &refs, opts)
                .expect("exec")
                .hits[0]
                .score;
            assert!(best > 0.0, "{json}");

            let run = |bound_score: f32| {
                let pruning = CompetitivePruningState::for_segments(0, &[2_600]);
                pruning.record_hits(10);
                pruning.publish_min_competitive_score(bound_score, 0);
                plan.eval_segment_window_range(
                    seg,
                    &sec,
                    &analyzers,
                    true,
                    None,
                    0,
                    2_600_usize.div_ceil(MICRO_BATCH_DOCS),
                    None,
                    Some(&pruning),
                    None,
                    None,
                    |_, _, _| Ok(()),
                )
                .expect("eval")
            };
            // Far above the cap of any possible document.
            assert_eq!(run(best * 100.0).windows_evaluated, 0, "{json}");
            // At or below the best real score the cap must not stop the range.
            assert!(run(best * 0.5).windows_evaluated > 0, "{json}");
        }
    }
}

#[cfg(test)]
mod range_filter_parity_tests {
    use std::cmp::Ordering as CmpOrdering;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use quorix_index::{
        BkdFieldBuilder, BkdKeyKind, BkdSectionWriter, DocValuesSectionWriter, FieldInfoEntry,
        FieldInfosProto, PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader,
        QsegWriter, SectionKind, TermDictSectionWriter, TermMeta, quantize_half_float,
    };

    use super::*;
    use crate::parse_query_dsl;

    /// Above `INTRA_SEGMENT_PARALLEL_MIN_DOCS`, so the shared filter caches are precomputed.
    const DOCS: u32 = 70_000;
    /// Every `RARE_STEP`-th document carries the `rare` status term.
    const RARE_STEP: u32 = 997;
    const VALUES: [f64; 8] = [543.78, 543.77, 543.79, 0.0, -0.0, 1.5, -2.25, 1000.1];
    const FIELDS: [(u32, &str); 3] = [(1, "price_f"), (2, "price_h"), (3, "price_d")];

    fn field_entry(fid: u32, name: &str, field_type: &str, doc_values: bool) -> FieldInfoEntry {
        FieldInfoEntry {
            field_id: fid,
            name: name.to_owned(),
            field_type: field_type.to_owned(),
            multi_valued: false,
            indexed: true,
            doc_values,
            stored: false,
            norms: false,
            has_positions: false,
            has_offsets: false,
            analyzer: None,
            similarity: None,
        }
    }

    /// Value stored for document `d` in the field of `family` (the precision the field keeps).
    fn stored(field: &str, d: u32) -> f64 {
        let v = VALUES[(d as usize) % VALUES.len()];
        match field {
            "price_f" => f64::from(v as f32),
            "price_h" => f64::from(quantize_half_float(v as f32)),
            _ => v,
        }
    }

    fn build_segment(seed: u8) -> QsegSegmentReader {
        let mut qseg =
            QsegWriter::new(SegmentUlid::from_bytes([seed; 16]), DOCS).expect("qseg writer");
        qseg.add_field_infos(&FieldInfosProto {
            schema_version: 1,
            fields: vec![
                field_entry(1, "price_f", "float", true),
                field_entry(2, "price_h", "half_float", true),
                field_entry(3, "price_d", "double", true),
                field_entry(4, "status", "keyword", false),
            ],
        })
        .expect("field infos");

        let mut status_map: BTreeMap<&'static str, Vec<PostingInput>> = BTreeMap::new();
        for d in 0..DOCS {
            let status = if d % 2 == 0 { "active" } else { "archived" };
            status_map
                .entry(status)
                .or_default()
                .push(PostingInput::new(d, 1, 0));
        }
        // A rare term next to the two dense ones: its few documents make a wide range filter
        // cheaper to verify per document than to materialize.
        for d in (0..DOCS).step_by(RARE_STEP as usize) {
            status_map
                .entry("rare")
                .or_default()
                .push(PostingInput::new(d, 1, 0));
        }
        let mut posts = PostingsSectionWriter::new();
        let mut dict = TermDictSectionWriter::new();
        let mut entries: Vec<(Vec<u8>, TermMeta)> = Vec::new();
        for (term, inputs) in &status_map {
            let meta = posts.write_term(inputs, false).expect("status postings");
            entries.push((term.as_bytes().to_vec(), TermMeta::from(&meta)));
        }
        dict.write_field(
            4,
            u64::from(DOCS),
            entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .expect("status dict");
        let (dict_bytes, _) = dict.finish().expect("dict finish");

        let mut dv_writer = DocValuesSectionWriter::new(DOCS).expect("dv writer");
        let mut bkd_writer = BkdSectionWriter::new();
        for (fid, name) in FIELDS {
            let values: Vec<Option<f64>> = (0..DOCS).map(|d| Some(stored(name, d))).collect();
            dv_writer
                .add_f64_column(quorix_common::FieldId::new(fid), &values)
                .expect("float dv");
            let mut bkd = BkdFieldBuilder::with_max_points_in_leaf(
                quorix_common::FieldId::new(fid),
                BkdKeyKind::F64,
                16,
            )
            .expect("float bkd");
            for (d, v) in values.iter().enumerate() {
                bkd.add_f64(d as u32, v.expect("present")).expect("add");
            }
            bkd_writer.add_field_builder(bkd).expect("add bkd");
        }
        let (dv_bytes, _) = dv_writer.finish().expect("dv finish");
        let bkd_bytes = bkd_writer.finish().expect("bkd finish");

        qseg.add_section(SectionKind::TermDictFst, dict_bytes)
            .expect("term dict section");
        qseg.add_section(SectionKind::Postings, posts.finish())
            .expect("postings section");
        qseg.add_section(SectionKind::DocValues, dv_bytes)
            .expect("dv section");
        qseg.add_section(SectionKind::BkdPoints, bkd_bytes)
            .expect("bkd section");
        let (raw, _) = qseg.into_bytes().expect("qseg bytes");
        let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
        QsegSegmentReader::from_qseg(reader, None, None).expect("segment reader")
    }

    /// Reference semantics: the bound is widened to `float` for `float` / `half_float` fields and
    /// compared against the stored value in the IEEE total order (`-0.0 < +0.0`).
    fn expected_total(field: &str, op: &str, literal: f64) -> u64 {
        let bound = if field == "price_d" {
            literal
        } else {
            f64::from(literal as f32)
        };
        (0..DOCS)
            .filter(|&d| {
                let ord = stored(field, d).total_cmp(&bound);
                match op {
                    "lte" => ord != CmpOrdering::Greater,
                    "lt" => ord == CmpOrdering::Less,
                    "gte" => ord != CmpOrdering::Less,
                    _ => ord == CmpOrdering::Greater,
                }
            })
            .count() as u64
    }

    #[test]
    fn float_range_filters_agree_between_parallel_and_sequential_paths_at_boundaries() {
        // Separate segment ids keep the process-wide segment filter cache from letting one path
        // reuse the bitset the other path computed.
        let seg_seq = build_segment(77);
        let seg_par = build_segment(78);
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();
        let run = |json: &str, force_seq: bool| {
            let seg = if force_seq { &seg_seq } else { &seg_par };
            let refs: Vec<&dyn SegmentReader> = vec![seg];
            let query = parse_query_dsl(json).expect("parse");
            crate::parallel::set_force_sequential(force_seq);
            let mut opts = TopKSearchOptions::new(&analyzers, &sec);
            opts.size = 1;
            opts.track_total_hits = TrackTotalHits::Accurate;
            let result = execute_top_k_on_shard(&query, &refs, opts);
            crate::parallel::set_force_sequential(false);
            result.expect("exec").total_hits.value
        };
        let boundaries = [543.78_f64, 543.77, 0.0, -0.0, 1.5, -2.25];
        for (_, field) in FIELDS {
            for op in ["lte", "lt", "gte", "gt"] {
                for lit in boundaries {
                    let json = format!(
                        r#"{{"bool":{{"filter":[{{"range":{{"{field}":{{"{op}":{lit:?}}}}}}}]}}}}"#
                    );
                    let sequential = run(&json, true);
                    let parallel = run(&json, false);
                    assert_eq!(parallel, sequential, "parallel vs sequential: {json}");
                    assert_eq!(
                        sequential,
                        expected_total(field, op, lit),
                        "reference total: {json}"
                    );
                }
            }
        }
        // The reported case: docs holding exactly 543.78 are part of `lte 543.78`.
        let json = r#"{"bool":{"filter":[{"range":{"price_f":{"lte":543.78}}}]}}"#;
        let exact_docs = (0..DOCS).filter(|d| (d % 8) == 0).count() as u64;
        assert!(run(json, false) >= exact_docs);
    }

    #[test]
    fn term_and_range_filters_share_one_bitset_builder_per_field_kind() {
        let seg = build_segment(79);
        let sec = SecurityContext::unrestricted();
        let q = parse_query_dsl(r#"{"range":{"price_f":{"lte":543.78}}}"#).expect("parse");
        let Query::Range(range) = q else {
            panic!("range query expected");
        };
        let fid = seg.field_id_by_name("price_f", &sec).expect("field");
        let (bitset, _) = range_filter_bitset(&range, fid, &seg, &sec, DOCS).expect("bitset");
        let bitset = bitset.expect("float range yields a bitset");
        let mut caches = SharedFilterCaches::default();
        precompute_range_filter_bitset(&range, &seg, &sec, DOCS, &mut caches).expect("precompute");
        let shared = caches
            .range_bitsets
            .get(&RangeCacheKey::from_query(&range))
            .expect("shared bitset");
        assert_eq!(shared.as_words(), bitset.as_words());
        // `term` on a float field never goes through a posting-list bitset.
        let mut term_caches = SharedFilterCaches::default();
        precompute_term_filter_bitset(
            "price_f",
            &TermValue::Float(543.78),
            true,
            &seg,
            &sec,
            DOCS,
            &mut term_caches,
        )
        .expect("term precompute");
        assert!(term_caches.term_bitsets.is_empty());
    }

    fn range_json(field: &str, op: &str, lit: f64) -> String {
        format!(r#"{{"range":{{"{field}":{{"{op}":{lit:?}}}}}}}"#)
    }

    /// Number of `rare` documents whose stored value satisfies the bound.
    fn expected_rare(field: &str, op: &str, literal: f64) -> u64 {
        let bound = if field == "price_d" {
            literal
        } else {
            f64::from(literal as f32)
        };
        (0..DOCS)
            .step_by(RARE_STEP as usize)
            .filter(|&d| {
                let ord = stored(field, d).total_cmp(&bound);
                match op {
                    "lte" => ord != CmpOrdering::Greater,
                    "lt" => ord == CmpOrdering::Less,
                    "gte" => ord != CmpOrdering::Less,
                    _ => ord == CmpOrdering::Greater,
                }
            })
            .count() as u64
    }

    /// Resolves `json` against `seg` and reports whether its first `bool` verifies a range
    /// against doc values.
    fn verifies_range(seg: &QsegSegmentReader, json: &str) -> bool {
        let query = parse_query_dsl(json).expect("parse");
        let resolved = ResolvedSegmentPlan::resolve(
            &query,
            seg,
            &SecurityContext::unrestricted(),
            &AnalyzerRegistry::with_builtins(),
            false,
            &HashMap::new(),
            &FastHashMap::new(),
            Bm25Params::default(),
            None,
            None,
        )
        .expect("resolve");
        let verified = resolved.bool_entries.values().any(|e| e.verify.is_some());
        assert_eq!(
            verified,
            !resolved.verified_ranges.is_empty(),
            "verified range nodes are tracked for the shared precompute"
        );
        verified
    }

    #[test]
    fn wide_range_behind_a_rare_term_is_verified_against_doc_values() {
        let seg = build_segment(80);
        let rare = r#"{"term":{"status":"rare"}}"#;
        let wide = range_json("price_f", "gte", 0.5);
        assert!(verifies_range(
            &seg,
            &format!(r#"{{"bool":{{"filter":[{rare},{wide}]}}}}"#)
        ));
        // A dense term is not selective enough compared with the range.
        assert!(!verifies_range(
            &seg,
            &format!(r#"{{"bool":{{"filter":[{{"term":{{"status":"active"}}}},{wide}]}}}}"#)
        ));
        // No required term clause to compare against.
        assert!(!verifies_range(
            &seg,
            &format!(r#"{{"bool":{{"filter":[{wide}]}}}}"#)
        ));
        // A range that matches (almost) nothing is cheaper as a bitset.
        let empty = range_json("price_f", "gte", 5000.0);
        assert!(!verifies_range(
            &seg,
            &format!(r#"{{"bool":{{"filter":[{rare},{empty}]}}}}"#)
        ));
        // Zero bounds need the total-order scan of the bitset path.
        let zero = range_json("price_d", "gte", 0.0);
        assert!(!verifies_range(
            &seg,
            &format!(r#"{{"bool":{{"filter":[{rare},{zero}]}}}}"#)
        ));
        // String bounds keep their validation error path.
        assert!(!verifies_range(
            &seg,
            &format!(r#"{{"bool":{{"filter":[{rare},{{"range":{{"price_d":{{"gte":"x"}}}}}}]}}}}"#)
        ));
        // A cached bitset is reused instead.
        let cached_range = range_json("price_d", "gte", 1.25);
        let json = format!(r#"{{"bool":{{"filter":[{rare},{cached_range}]}}}}"#);
        assert!(verifies_range(&seg, &json));
        let Query::Range(r) = parse_query_dsl(&cached_range).expect("parse") else {
            panic!("range expected");
        };
        let sec = SecurityContext::unrestricted();
        let fid = seg.field_id_by_name("price_d", &sec).expect("field");
        let (bitset, _) = range_filter_bitset(&r, fid, &seg, &sec, DOCS).expect("bitset");
        segment_filter_cache_insert(
            &seg,
            FilterCacheKey::Range(RangeCacheKey::from_query(&r)),
            Arc::new(bitset.expect("bitset")),
            &sec,
        );
        assert!(!verifies_range(&seg, &json));
    }

    /// Resolves `json` against `seg` and returns the filter order of its first `bool`.
    fn filter_order_of(seg: &QsegSegmentReader, json: &str) -> Vec<usize> {
        let query = parse_query_dsl(json).expect("parse");
        let resolved = ResolvedSegmentPlan::resolve(
            &query,
            seg,
            &SecurityContext::unrestricted(),
            &AnalyzerRegistry::with_builtins(),
            false,
            &HashMap::new(),
            &FastHashMap::new(),
            Bm25Params::default(),
            None,
            None,
        )
        .expect("resolve");
        resolved
            .bool_entries
            .values()
            .next()
            .expect("bool entry")
            .filter_order
            .clone()
    }

    #[test]
    fn filter_order_keeps_source_order_when_a_float_literal_is_rejected() {
        let seg = build_segment(90);
        let absent = r#"{"term":{"status":"zzz"}}"#;
        let bool_of = |range: &str| format!(r#"{{"bool":{{"filter":[{range},{absent}]}}}}"#);
        // The absent term has frequency 0 and would sort first; the range stays ahead of it
        // when its bound is rejected, so the validation error is still reported.
        let bad_bound = range_json("price_f", "gte", 1e39);
        assert_eq!(filter_order_of(&seg, &bool_of(&bad_bound)), vec![0, 1]);
        let bad_term = r#"{"term":{"price_f":true}}"#;
        assert_eq!(
            filter_order_of(
                &seg,
                &format!(r#"{{"bool":{{"filter":[{bad_term},{absent}]}}}}"#)
            ),
            vec![0, 1]
        );
        // A valid bound keeps the frequency order (the zero bound is never verified per document).
        let ok_range = range_json("price_d", "gte", 0.0);
        assert_eq!(filter_order_of(&seg, &bool_of(&ok_range)), vec![1, 0]);
    }

    #[test]
    fn rejected_float_literal_errors_on_the_window_and_bitset_paths() {
        let seg = build_segment(91);
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();
        let opts = QueryExecOptions {
            bm25: Bm25Params::default(),
            enable_cbo: false,
            knn_checked: false,
        };
        let bad_bound = range_json("price_f", "lt", 1e40);
        let json =
            format!(r#"{{"bool":{{"filter":[{bad_bound},{{"term":{{"status":"zzz"}}}}]}}}}"#);
        let query = parse_query_dsl(&json).expect("parse");
        assert!(execute_query_on_segment(&query, &seg, &sec, &analyzers, opts).is_err());
        assert!(execute_query_to_bitset(&query, &seg, &sec, &analyzers, opts).is_err());
    }

    #[test]
    fn bitset_path_defers_to_windows_for_a_range_it_would_verify() {
        let seg = build_segment(92);
        let sec = SecurityContext::unrestricted();
        let rare = r#"{"term":{"status":"rare"}}"#;
        let bool_of = |term: &str, range: &str| {
            let json = format!(r#"{{"bool":{{"filter":[{term},{range}]}}}}"#);
            let Query::Bool(b) = parse_query_dsl(&json).expect("parse") else {
                panic!("bool expected");
            };
            b
        };
        let wide = range_json("price_f", "gte", 0.5);
        assert!(fast_range_prefers_verify(&bool_of(rare, &wide), &seg, &sec));
        let dense = r#"{"term":{"status":"active"}}"#;
        assert!(!fast_range_prefers_verify(
            &bool_of(dense, &wide),
            &seg,
            &sec
        ));
        let empty = range_json("price_f", "gte", 5000.0);
        assert!(!fast_range_prefers_verify(
            &bool_of(rare, &empty),
            &seg,
            &sec
        ));
    }

    #[test]
    fn verified_range_filters_give_the_reference_totals_on_every_path() {
        let seg_seq = build_segment(82);
        let seg_par = build_segment(83);
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();
        let run = |json: &str, force_seq: bool| {
            let seg = if force_seq { &seg_seq } else { &seg_par };
            let refs: Vec<&dyn SegmentReader> = vec![seg];
            let query = parse_query_dsl(json).expect("parse");
            crate::parallel::set_force_sequential(force_seq);
            let mut opts = TopKSearchOptions::new(&analyzers, &sec);
            opts.size = 1;
            opts.track_total_hits = TrackTotalHits::Accurate;
            let result = execute_top_k_on_shard(&query, &refs, opts);
            crate::parallel::set_force_sequential(false);
            result.expect("exec").total_hits.value
        };
        let boundaries = [543.78_f64, 543.77, 1.5, -2.25, 1000.1, 0.0, -0.0, 5000.0];
        for (_, field) in FIELDS {
            for op in ["lte", "lt", "gte", "gt"] {
                for lit in boundaries {
                    let range = range_json(field, op, lit);
                    for json in [
                        format!(
                            r#"{{"bool":{{"filter":[{{"term":{{"status":"rare"}}}},{range}]}}}}"#
                        ),
                        format!(
                            r#"{{"bool":{{"filter":[{range},{{"term":{{"status":"rare"}}}}]}}}}"#
                        ),
                        format!(
                            r#"{{"bool":{{"must":[{{"term":{{"status":"rare"}}}}],"filter":[{range}]}}}}"#
                        ),
                    ] {
                        let expected = expected_rare(field, op, lit);
                        assert_eq!(run(&json, true), expected, "sequential: {json}");
                        assert_eq!(run(&json, false), expected, "parallel: {json}");
                    }
                }
            }
        }
    }

    #[test]
    fn and_bitset_window_equals_slice_then_and() {
        let mut words = vec![0_u64; 40];
        for (i, w) in words.iter_mut().enumerate() {
            *w = 0x9E37_79B9_7F4A_7C15_u64.rotate_left(i as u32 * 3) ^ (i as u64 * 0x1234_5678);
        }
        // 2300 bits: the last window (base 2048) is cut short, a base past the end is empty.
        let bitset = FixedBitset::from_words(words[..36].to_vec(), 2300).expect("bitset");
        for base in [0_u32, 1024, 2048, 4096] {
            let mut active = SelectionMask::new_all();
            active.0[3] = 0x0F0F_0F0F_0F0F_0F0F;
            active.0[9] = 0;
            let expected = slice_cached_bitset(&bitset, base, &active);
            let mut actual = active;
            and_bitset_window(&mut actual, &bitset, base);
            assert_eq!(actual.0, expected.0, "base {base}");
        }
    }

    #[test]
    fn only_term_like_clauses_write_inside_their_returned_mask() {
        let term = parse_query_dsl(r#"{"term":{"status":"rare"}}"#).expect("parse");
        let matched = parse_query_dsl(r#"{"match":{"status":"rare"}}"#).expect("parse");
        let all = parse_query_dsl(r#"{"match_all":{}}"#).expect("parse");
        let dis = parse_query_dsl(r#"{"dis_max":{"queries":[{"term":{"status":"rare"}}]}}"#)
            .expect("parse");
        let nested =
            parse_query_dsl(r#"{"bool":{"must":[{"term":{"status":"rare"}}]}}"#).expect("parse");
        assert!(query_writes_only_returned_mask(&term));
        assert!(query_writes_only_returned_mask(&matched));
        assert!(query_writes_only_returned_mask(&all));
        assert!(!query_writes_only_returned_mask(&dis));
        assert!(!query_writes_only_returned_mask(&nested));
    }
}

#[cfg(test)]
mod duplicate_term_tests {
    use std::collections::BTreeMap;

    use super::parallel_parity_tests::build_multi_segment_fixture;
    use super::*;
    use crate::parse_query_dsl;

    const DOCS_PER_SEG: usize = 2_600;

    /// `(segment, doc) -> score` of every hit of `json`, executed with `track_total_hits` and an
    /// optional forced strategy.
    fn hits_of(
        segments: &[quorix_index::QsegSegmentReader],
        json: &str,
        size: usize,
        track: TrackTotalHits,
        strategy: Option<DisjunctionStrategy>,
    ) -> BTreeMap<(usize, u32), f32> {
        let refs: Vec<&dyn SegmentReader> =
            segments.iter().map(|s| s as &dyn SegmentReader).collect();
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();
        let query = parse_query_dsl(json).expect("parse");
        let mut opts = TopKSearchOptions::new(&analyzers, &sec);
        opts.size = size;
        opts.track_total_hits = track;
        opts.force_strategy = strategy;
        execute_top_k_on_shard(&query, &refs, opts)
            .expect("exec")
            .hits
            .into_iter()
            .map(|h| ((h.segment_index, h.doc_id), h.score))
            .collect()
    }

    fn all_hits(
        segments: &[quorix_index::QsegSegmentReader],
        json: &str,
    ) -> BTreeMap<(usize, u32), f32> {
        hits_of(
            segments,
            json,
            segments.len() * DOCS_PER_SEG,
            TrackTotalHits::Accurate,
            Some(DisjunctionStrategy::Exhaustive),
        )
    }

    fn global_doc(key: (usize, u32)) -> usize {
        key.0 * DOCS_PER_SEG + key.1 as usize
    }

    fn assert_exact_ratio(
        single: &BTreeMap<(usize, u32), f32>,
        dup: &BTreeMap<(usize, u32), f32>,
        ratio: f32,
        what: &str,
    ) {
        assert!(!single.is_empty(), "{what}: no hits");
        assert_eq!(
            single.keys().collect::<Vec<_>>(),
            dup.keys().collect::<Vec<_>>(),
            "{what}: hit sets differ"
        );
        for (key, &s) in single {
            assert_eq!(
                dup[key].to_bits(),
                (s * ratio).to_bits(),
                "{what}: score of {key:?} is not exactly {ratio}x"
            );
        }
    }

    #[test]
    fn repeated_match_term_counts_twice_on_every_path() {
        let segments = build_multi_segment_fixture();
        let single = r#"{"match":{"title":"espresso"}}"#;
        let dup = r#"{"match":{"title":"Espresso espresso"}}"#;
        let base = all_hits(&segments, single);
        assert_exact_ratio(&base, &all_hits(&segments, dup), 2.0, "match or");
        // The same query through the pruned disjunction engine (small `track_total_hits` cap).
        let pruned = hits_of(&segments, dup, 10, TrackTotalHits::Count(5), None);
        let exhaustive = hits_of(&segments, dup, 10, TrackTotalHits::Accurate, None);
        assert_eq!(pruned.len(), 10);
        let mut top: Vec<_> = all_hits(&segments, dup).into_iter().collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        top.truncate(10);
        let expected: BTreeMap<_, _> = top.into_iter().collect();
        assert_eq!(
            pruned, expected,
            "pruned top-10 must equal the exhaustive top-10"
        );
        assert_eq!(exhaustive, expected);
        // Three occurrences triple the score exactly only when 3 is representable: compare to
        // the boosted term instead.
        let triple = all_hits(
            &segments,
            r#"{"match":{"title":"espresso espresso espresso"}}"#,
        );
        let boosted = all_hits(
            &segments,
            r#"{"match":{"title":{"query":"espresso","boost":3.0}}}"#,
        );
        assert_exact_ratio(&boosted, &triple, 1.0, "three occurrences vs boost 3");
    }

    #[test]
    fn repeated_match_term_with_operator_and_merges_into_one_boosted_clause() {
        let segments = build_multi_segment_fixture();
        let single = r#"{"match":{"title":{"query":"espresso machine","operator":"and"}}}"#;
        let dup = r#"{"match":{"title":{"query":"espresso machine espresso","operator":"and"}}}"#;
        let reference = r#"{"bool":{"must":[{"term":{"title":{"value":"espresso","boost":2.0}}},{"term":{"title":"machine"}}]}}"#;
        let a = all_hits(&segments, single);
        let b = all_hits(&segments, dup);
        let c = all_hits(&segments, reference);
        assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
        assert_eq!(b.keys().collect::<Vec<_>>(), c.keys().collect::<Vec<_>>());
        for (key, &s) in &b {
            assert!(s > a[key], "{key:?}: doubled clause must score higher");
            assert!((s - c[key]).abs() <= s * 1e-6, "{key:?}: {s} vs {}", c[key]);
        }
        // "Smart Smart" on a one-term and-match doubles exactly.
        let one = all_hits(
            &segments,
            r#"{"match":{"title":{"query":"espresso","operator":"and"}}}"#,
        );
        let two = all_hits(
            &segments,
            r#"{"match":{"title":{"query":"espresso espresso","operator":"and"}}}"#,
        );
        assert_exact_ratio(&one, &two, 2.0, "match and");
    }

    #[test]
    fn repeated_match_term_counts_towards_minimum_should_match_above_one() {
        let segments = build_multi_segment_fixture();
        let espresso: Vec<usize> = (0..segments.len() * DOCS_PER_SEG)
            .filter(|g| g % 2 == 0)
            .collect();
        // Two identical SHOULD clauses with msm 2: a document with the term satisfies both.
        let msm2 = all_hits(
            &segments,
            r#"{"match":{"title":{"query":"espresso espresso","minimum_should_match":2}}}"#,
        );
        let single = all_hits(&segments, r#"{"match":{"title":"espresso"}}"#);
        assert_exact_ratio(&single, &msm2, 2.0, "msm 2 on a repeated term");
        assert_eq!(
            msm2.keys().map(|&k| global_doc(k)).collect::<Vec<_>>(),
            espresso
        );
        // More clauses required than the text has: nothing can match.
        let msm3 = all_hits(
            &segments,
            r#"{"match":{"title":{"query":"espresso espresso","minimum_should_match":3}}}"#,
        );
        assert!(msm3.is_empty());
        // espresso (x2) + machine with msm 3 needs both terms; msm 2 needs espresso.
        let both = all_hits(
            &segments,
            r#"{"match":{"title":{"query":"espresso machine espresso","minimum_should_match":3}}}"#,
        );
        let expected_both: Vec<usize> = (0..segments.len() * DOCS_PER_SEG)
            .filter(|g| g % 2 == 0 && g % 3 == 0)
            .collect();
        assert_eq!(
            both.keys().map(|&k| global_doc(k)).collect::<Vec<_>>(),
            expected_both
        );
        let two = all_hits(
            &segments,
            r#"{"match":{"title":{"query":"espresso machine espresso","minimum_should_match":2}}}"#,
        );
        assert_eq!(
            two.keys().map(|&k| global_doc(k)).collect::<Vec<_>>(),
            espresso
        );
        // The pruned engine must not fall back to merged counting for msm > 1.
        let pruned = hits_of(
            &segments,
            r#"{"match":{"title":{"query":"espresso machine espresso","minimum_should_match":3}}}"#,
            10,
            TrackTotalHits::Count(5),
            None,
        );
        assert!(
            pruned
                .keys()
                .all(|&k| expected_both.contains(&global_doc(k)))
        );
    }

    /// Expected documents were recorded from OpenSearch 3.10.1 for the same clause shapes.
    #[test]
    fn minimum_should_match_edge_cases_match_opensearch() {
        let segments = build_multi_segment_fixture();
        let select = |keep: &dyn Fn(usize) -> bool| -> Vec<usize> {
            (0..segments.len() * DOCS_PER_SEG)
                .filter(|g| keep(*g))
                .collect()
        };
        let espresso = select(&|g| g % 2 == 0);
        let either = select(&|g| g % 2 == 0 || g % 3 == 0);
        let both = select(&|g| g % 6 == 0);
        let none = Vec::new();
        let e = r#"{"term":{"title":"espresso"}}"#;
        let m = r#"{"term":{"title":"machine"}}"#;
        let no = r#"{"match_none":{}}"#;
        let text = |kind: &str, rest: &str| format!(r#"{{"{kind}":{{{rest}}}}}"#);
        let cases: Vec<(String, &Vec<usize>)> = vec![
            // Requirements above the clause count match nothing; percentages may exceed 100 %.
            (
                format!(r#"{{"bool":{{"should":[{e},{m}],"minimum_should_match":3}}}}"#),
                &none,
            ),
            (
                format!(r#"{{"bool":{{"should":[{e},{m}],"minimum_should_match":"200%"}}}}"#),
                &none,
            ),
            // A disjunction always needs one match, whatever the requirement resolves to.
            (
                format!(r#"{{"bool":{{"should":[{e},{m}],"minimum_should_match":0}}}}"#),
                &either,
            ),
            (
                format!(r#"{{"bool":{{"should":[{e},{m}],"minimum_should_match":-5}}}}"#),
                &either,
            ),
            // Next to required clauses it applies to the (possibly empty) `should` list.
            (
                format!(r#"{{"bool":{{"must":[{e}],"should":[{m}],"minimum_should_match":0}}}}"#),
                &espresso,
            ),
            (
                format!(r#"{{"bool":{{"must":[{e}],"minimum_should_match":1}}}}"#),
                &none,
            ),
            (
                format!(r#"{{"bool":{{"must":[{e}],"minimum_should_match":"50%"}}}}"#),
                &espresso,
            ),
            // Clauses that never match still count.
            (
                format!(r#"{{"bool":{{"should":[{no},{m},{e}],"minimum_should_match":-1}}}}"#),
                &both,
            ),
            (format!(r#"{{"bool":{{"should":[{no},{no}]}}}}"#), &none),
            (
                format!(
                    r#"{{"bool":{{"filter":[{{"match_all":{{}}}}],"should":[{e},{no}],"must_not":[{m}]}}}}"#
                ),
                &none,
            ),
            // A single analyzed term ignores the requirement; `and` has no optional clause.
            (
                text(
                    "match",
                    r#""title":{"query":"espresso","minimum_should_match":4}"#,
                ),
                &espresso,
            ),
            (
                text(
                    "match",
                    r#""title":{"query":"espresso machine","operator":"and","minimum_should_match":1}"#,
                ),
                &none,
            ),
            (
                text(
                    "match_bool_prefix",
                    r#""title":{"query":"espresso mac","operator":"and","minimum_should_match":1}"#,
                ),
                &none,
            ),
            (
                text(
                    "match",
                    r#""title":{"query":"espresso machine","operator":"and","minimum_should_match":1,"fuzziness":1}"#,
                ),
                &none,
            ),
            (
                r#"{"bool":{"must":[{"match_bool_prefix":{"title":{"query":"espresso mac","operator":"and","minimum_should_match":1}}}]}}"#.to_owned(),
                &none,
            ),
            (
                r#"{"bool":{"must":[{"match":{"title":{"query":"espresso machine","operator":"and","minimum_should_match":1,"fuzziness":1}}}]}}"#.to_owned(),
                &none,
            ),
            (
                text(
                    "match",
                    r#""title":{"query":"espresso machine","operator":"and","minimum_should_match":"50%"}"#,
                ),
                &both,
            ),
            (
                text(
                    "query_string",
                    r#""query":"espresso machine","fields":["title"],"minimum_should_match":2"#,
                ),
                &both,
            ),
            (
                text(
                    "query_string",
                    r#""query":"espresso OR machine","fields":["title"],"minimum_should_match":3"#,
                ),
                &none,
            ),
            (
                text(
                    "simple_query_string",
                    r#""query":"espresso machine","fields":["title"],"minimum_should_match":3"#,
                ),
                &none,
            ),
        ];
        for (json, expected) in cases {
            let hits: Vec<usize> = all_hits(&segments, &json)
                .keys()
                .map(|&k| global_doc(k))
                .collect();
            if json.contains("match_all") {
                // The match-all filter keeps the disjunction optional: everything but `machine`.
                assert_eq!(hits, select(&|g| g % 3 != 0), "{json}");
            } else {
                assert_eq!(&hits, expected, "{json}");
            }
        }
    }

    #[test]
    fn repeated_term_counts_twice_in_multi_match_and_query_string() {
        let segments = build_multi_segment_fixture();
        for (what, single, dup) in [
            (
                "best_fields",
                r#"{"multi_match":{"query":"espresso","fields":["title"]}}"#,
                r#"{"multi_match":{"query":"espresso espresso","fields":["title"]}}"#,
            ),
            (
                "most_fields",
                r#"{"multi_match":{"query":"espresso","fields":["title"],"type":"most_fields"}}"#,
                r#"{"multi_match":{"query":"espresso espresso","fields":["title"],"type":"most_fields"}}"#,
            ),
            (
                "cross_fields",
                r#"{"multi_match":{"query":"espresso","fields":["title"],"type":"cross_fields"}}"#,
                r#"{"multi_match":{"query":"espresso espresso","fields":["title"],"type":"cross_fields"}}"#,
            ),
            (
                "query_string",
                r#"{"query_string":{"query":"espresso","default_field":"title"}}"#,
                r#"{"query_string":{"query":"espresso espresso","default_field":"title"}}"#,
            ),
        ] {
            assert_exact_ratio(
                &all_hits(&segments, single),
                &all_hits(&segments, dup),
                2.0,
                what,
            );
        }
        // cross_fields with msm 2 counts each occurrence.
        let cross_msm = all_hits(
            &segments,
            r#"{"multi_match":{"query":"espresso espresso","fields":["title"],"type":"cross_fields","minimum_should_match":2}}"#,
        );
        assert_eq!(cross_msm.len(), segments.len() * DOCS_PER_SEG / 2);
    }
}

#[cfg(test)]
mod bitset_execution_tests {
    use super::*;
    use crate::parse_query_dsl;

    fn bits(len: u32, set: &[u32]) -> Arc<FixedBitset> {
        let mut b = FixedBitset::new_empty(len);
        for &d in set {
            b.set(d);
        }
        Arc::new(b)
    }

    fn docs(set: &FastSet, len: u32) -> Vec<u32> {
        let mut out = Vec::new();
        match set {
            FastSet::All => out.extend(0..len),
            FastSet::Empty => {}
            FastSet::Bits(b) => b.for_each_set_bit(|d| out.push(d)),
        }
        out
    }

    #[test]
    fn clear_words_from_zeroes_everything_at_or_after_max_doc() {
        let mut words = [u64::MAX; 4];
        clear_words_from(&mut words, 70);
        assert_eq!(words, [u64::MAX, (1_u64 << 6) - 1, 0, 0]);
        let mut words = [u64::MAX; 3];
        clear_words_from(&mut words, 128);
        assert_eq!(words, [u64::MAX, u64::MAX, 0]);
        let mut words = [u64::MAX; 2];
        clear_words_from(&mut words, 500);
        assert_eq!(words, [u64::MAX; 2]);
    }

    #[test]
    fn fast_set_combine_covers_every_operand_pairing() {
        let len = 130;
        let a = || FastSet::Bits(bits(len, &[1, 64, 65, 129]));
        let b = FastSet::Bits(bits(len, &[1, 65, 100]));
        assert_eq!(docs(&fast_set_combine(a(), &b, false, len), len), [1, 65]);
        assert_eq!(docs(&fast_set_combine(a(), &b, true, len), len), [64, 129]);
        assert_eq!(
            docs(&fast_set_combine(FastSet::All, &b, false, len), len),
            [1, 65, 100]
        );
        let not_b = docs(&fast_set_combine(FastSet::All, &b, true, len), len);
        assert_eq!(not_b.len(), 127);
        assert!(!not_b.contains(&1) && !not_b.contains(&65) && !not_b.contains(&100));
        assert!(not_b.iter().all(|&d| d < len));
        assert!(matches!(
            fast_set_combine(a(), &FastSet::Empty, false, len),
            FastSet::Empty
        ));
        assert_eq!(
            docs(&fast_set_combine(a(), &FastSet::Empty, true, len), len),
            [1, 64, 65, 129]
        );
        assert!(matches!(
            fast_set_combine(a(), &FastSet::All, true, len),
            FastSet::Empty
        ));
        assert_eq!(
            docs(&fast_set_combine(a(), &FastSet::All, false, len), len),
            [1, 64, 65, 129]
        );
        assert!(matches!(
            fast_set_combine(FastSet::Empty, &b, true, len),
            FastSet::Empty
        ));
        // A shorter operand counts as zero beyond its length.
        let short = FastSet::Bits(bits(64, &[1, 2]));
        assert_eq!(docs(&fast_set_combine(a(), &short, false, len), len), [1]);
    }

    #[test]
    fn materialize_masks_with_live_docs_and_shares_only_untouched_bitsets() {
        let mut live_words = FixedBitset::new_all_set(100);
        live_words.clear(5);
        let live = quorix_common::EffectiveLiveDocs::SingleMask {
            max_doc: 100,
            mask: live_words.as_view(),
        };
        let set = FastSet::Bits(bits(100, &[4, 5, 6]));
        let out = materialize_fast_set(set, &live, 100, 100).unwrap();
        assert_eq!(docs(&FastSet::Bits(out), 100), [4, 6]);

        let all_live = quorix_common::EffectiveLiveDocs::AllLive { max_doc: 100 };
        let shared = bits(100, &[1, 99]);
        let out =
            materialize_fast_set(FastSet::Bits(Arc::clone(&shared)), &all_live, 100, 100).unwrap();
        assert!(Arc::ptr_eq(&out, &shared));

        // A live view narrower than the doc count hides the documents past it.
        let narrow = quorix_common::EffectiveLiveDocs::AllLive { max_doc: 64 };
        let out =
            materialize_fast_set(FastSet::Bits(Arc::clone(&shared)), &narrow, 100, 100).unwrap();
        assert!(!Arc::ptr_eq(&out, &shared));
        assert_eq!(docs(&FastSet::Bits(out), 100), [1]);

        let out = materialize_fast_set(FastSet::All, &all_live, 90, 100).unwrap();
        assert_eq!(out.len_bits(), 100);
        assert_eq!(out.count_ones(), 90);
        let out = materialize_fast_set(FastSet::Empty, &all_live, 100, 100).unwrap();
        assert_eq!(out.count_ones(), 0);
    }

    #[test]
    fn score_dependent_queries_take_the_scoring_path() {
        let needs = |json: &str| query_needs_scored_execution(&parse_query_dsl(json).unwrap());
        assert!(!needs(r#"{"match_all":{}}"#));
        assert!(!needs(r#"{"term":{"a":"b"}}"#));
        assert!(!needs(
            r#"{"bool":{"filter":[{"range":{"p":{"gte":1}}}],"must_not":[{"term":{"a":"b"}}]}}"#
        ));
        assert!(!needs(
            r#"{"function_score":{"query":{"match_all":{}},"boost":2.0}}"#
        ));
        assert!(needs(
            r#"{"function_score":{"query":{"match_all":{}},"min_score":1.0}}"#
        ));
        assert!(needs(
            r#"{"bool":{"must":[{"function_score":{"query":{"match_all":{}},"min_score":1.0}}]}}"#
        ));
        assert!(needs(
            r#"{"pinned":{"ids":["a"],"organic":{"match_all":{}}}}"#
        ));
        assert!(needs(
            r#"{"script_score":{"query":{"match_all":{}},"script":{"source":"_score"}}}"#
        ));
    }

    #[test]
    fn stat_free_plans_are_filter_shaped() {
        let free = |json: &str| plan_is_stat_free(&parse_query_dsl(json).unwrap());
        assert!(free(r#"{"match_all":{}}"#));
        assert!(free(
            r#"{"bool":{"filter":[{"term":{"a":"b"}},{"range":{"p":{"gte":1}}}]}}"#
        ));
        assert!(!free(r#"{"match":{"title":"x"}}"#));
        assert!(!free(
            r#"{"bool":{"filter":[{"term":{"a":"b"}}],"must":[{"match":{"t":"x"}}]}}"#
        ));
    }
}

/// Per-segment reusable evaluation state for a `nested` query's child windows.
///
/// Only `Send` caches live here (`WindowScratch` holds `!Send` JIT script pointers and is cached
/// per worker inside `NestedChildWindowCache` instead).
pub(crate) struct NestedChildEvalState<'seg> {
    range_bitsets: FastHashMap<RangeCacheKey, Arc<FixedBitset>>,
    term_bitsets: FastHashMap<TermFilterCacheKey, Arc<FixedBitset>>,
    shape_bitsets: FastHashMap<ShapeCacheKey, Arc<FixedBitset>>,
    phrase_cache: PhraseCursorCache<'seg>,
    match_cache: MatchCursorCache<'seg>,
}

impl<'seg> NestedChildEvalState<'seg> {
    pub(crate) fn new(inner_resolved: &ResolvedSegmentPlan<'seg>) -> Self {
        let mut phrase_cache = PhraseCursorCache::new();
        let mut match_cache = MatchCursorCache::new();
        match_cache
            .resolved_cursors
            .resize_with(inner_resolved.matches.len(), Vec::new);
        phrase_cache.resize_resolved(inner_resolved.phrases.len());
        Self {
            range_bitsets: FastHashMap::new(),
            term_bitsets: FastHashMap::new(),
            shape_bitsets: FastHashMap::new(),
            phrase_cache,
            match_cache,
        }
    }
}

#[cfg(test)]
static TEST_GEO_SHAPE_BITSET_EVALS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn reset_test_geo_shape_bitset_evals() {
    TEST_GEO_SHAPE_BITSET_EVALS.store(0, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn test_geo_shape_bitset_evals() -> usize {
    TEST_GEO_SHAPE_BITSET_EVALS.load(Ordering::Relaxed)
}

/// Creates a worker-local scratch buffer for `nested` child window evaluation.
pub(crate) fn new_window_scratch() -> Box<WindowScratch> {
    Box::new(WindowScratch::new())
}

/// Evaluates a single child window for a `nested` query using its lazily prepared plan,
/// resolved segment state, and persistent per-segment child caches, restricting evaluation
/// strictly to `child_active`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_nested_child_window<'seg>(
    inner_plan: &PreparedShardPlan,
    inner_resolved: &ResolvedSegmentPlan<'seg>,
    state: &mut NestedChildEvalState<'seg>,
    scratch: &mut WindowScratch,
    segment: &'seg dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    needs_score: bool,
    cancel: Option<&CancellationToken>,
    max_doc: u32,
    base_doc: u32,
    child_active: &SelectionMask,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    if let Some(tok) = cancel {
        tok.check()?;
    }
    let mut ctx = ExecCtx {
        segment,
        sec,
        analyzers,
        bm25: inner_plan.bm25,
        field_stat_cache: &inner_plan.field_stat_cache,
        term_stat_cache: &inner_plan.term_stat_cache,
        shared_range_bitsets: None,
        shared_term_bitsets: None,
        range_bitsets: &mut state.range_bitsets,
        term_bitsets: &mut state.term_bitsets,
        shape_bitsets: &mut state.shape_bitsets,
        phrase_cache: &mut state.phrase_cache,
        match_cache: &mut state.match_cache,
        resolved_plan: Some(inner_resolved),
        scratch,
        competitive_pruning: None,
        cancel,
        max_doc,
        stats,
    };
    eval_query_window(
        &inner_plan.plan,
        base_doc,
        child_active,
        needs_score,
        out_mask,
        out_scores,
        &mut ctx,
    )
}

#[cfg(test)]
mod term_pattern_resolution_tests {
    use super::*;
    use crate::parse_query_dsl;
    use quorix_common::{BreakerLimits, FieldId, MemoryBudget, MemoryProfile};
    use quorix_index::{
        FieldInfoEntry, FieldInfosProto, IndexOptions, LiveDocs, PositionOccurrence,
        PositionsSectionWriter, PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader,
        QsegWriter, SectionKind, TermDictSectionWriter,
    };

    fn mix(mut x: u64) -> u64 {
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        x ^ (x >> 33)
    }

    fn hex_token(seed: u64, doc: u32) -> String {
        let hi = mix(seed ^ u64::from(doc));
        let lo = mix(seed.wrapping_mul(31) ^ u64::from(doc).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        format!("{hi:016x}{lo:016x}")
    }

    fn build_hex_segment(
        ulid_byte: u8,
        seed: u64,
        docs: u32,
        deleted: &[u32],
        field_type: &str,
        with_positions: bool,
    ) -> (QsegSegmentReader, Vec<String>) {
        let mut qseg = QsegWriter::new(SegmentUlid::from_bytes([ulid_byte; 16]), docs)
            .expect("QsegWriter::new");
        qseg.add_field_infos(&FieldInfosProto {
            schema_version: 1,
            fields: vec![FieldInfoEntry {
                field_id: 1,
                name: "key".to_owned(),
                field_type: field_type.to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: false,
                has_positions: with_positions,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            }],
        })
        .expect("field infos");

        let mut pw = PostingsSectionWriter::new();
        let mut pos_w = PositionsSectionWriter::new();
        let mut tw = TermDictSectionWriter::new();
        let mut entries: BTreeMap<Vec<u8>, TermMeta> = BTreeMap::new();
        let mut terms_by_doc = Vec::with_capacity(docs as usize);
        for d in 0..docs {
            let mut t = hex_token(seed, d);
            // Guarantee predictable pattern hits for wildcard/regexp/fuzzy/prefix checks.
            if d % 17 == 0 {
                t.replace_range(8..12, "abcd");
            }
            if d % 53 == 0 {
                t.replace_range(0..2, "zz");
            }
            terms_by_doc.push(t.clone());
            let mut meta = TermMeta::from(
                &pw.write_term(&[PostingInput::new(d, 1, 0)], false)
                    .expect("write_term"),
            );
            if with_positions {
                let occs = [PositionOccurrence::position_only(0)];
                let pm = pos_w
                    .write_term(
                        IndexOptions::Positions,
                        std::iter::once((d, occs.as_slice())),
                    )
                    .expect("write positions");
                meta = meta.with_positions_meta(&pm).expect("with_positions_meta");
            }
            entries.insert(t.into_bytes(), meta);
        }
        tw.write_field(
            1,
            u64::from(docs),
            entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .expect("term dict");
        let (td, _) = tw.finish().expect("finish dict");
        qseg.add_section(SectionKind::TermDictFst, td)
            .expect("dict");
        qseg.add_section(SectionKind::Postings, pw.finish())
            .expect("postings");
        if with_positions {
            qseg.add_section(
                SectionKind::PositionsOffsets,
                pos_w.finish().expect("finish positions"),
            )
            .expect("positions");
        }
        let (bundle, _) = qseg.into_bytes().expect("bytes");
        let reader = Arc::new(QsegReader::open_bytes(bundle).expect("open"));
        let live_docs = if deleted.is_empty() {
            None
        } else {
            let mut ld = LiveDocs::new_all_live(SegmentUlid::from_bytes([ulid_byte; 16]), docs)
                .expect("live docs");
            for &d in deleted {
                ld.delete(d).expect("delete doc");
            }
            Some(Arc::new(ld))
        };
        let seg = QsegSegmentReader::from_qseg(reader, live_docs, None).expect("seg reader");
        (seg, terms_by_doc)
    }

    #[test]
    fn expanded_term_queries_walk_term_dict_once_per_segment() {
        let (seg1, _) = build_hex_segment(0x31, 1, 2_500, &[], "text", true);
        let (seg2, _) = build_hex_segment(0x32, 2, 2_500, &[], "text", true);
        let (seg3, _) = build_hex_segment(0x33, 3, 2_500, &[], "text", true);
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();

        let queries = [
            r#"{"wildcard":{"key":"*abcd*"}}"#,
            r#"{"regexp":{"key":".*abcd.*"}}"#,
            r#"{"fuzzy":{"key":{"value":"zz00","fuzziness":1,"prefix_length":2,"rewrite":"constant_score"}}}"#,
            r#"{"prefix":{"key":"zz"}}"#,
            r#"{"intervals":{"key":{"wildcard":{"pattern":"zz*"}}}}"#,
            r#"{"span_multi":{"match":{"wildcard":{"key":"*abcd*"}}}}"#,
        ];

        for dsl in queries {
            let q = parse_query_dsl(dsl).expect("parse");
            for (seg_count, segs) in [
                (1_u64, vec![&seg1 as &dyn SegmentReader]),
                (
                    3_u64,
                    vec![
                        &seg1 as &dyn SegmentReader,
                        &seg2 as &dyn SegmentReader,
                        &seg3 as &dyn SegmentReader,
                    ],
                ),
            ] {
                let plan = PreparedShardPlan::prepare(
                    &q,
                    &segs,
                    &sec,
                    &analyzers,
                    QueryExecOptions::default(),
                )
                .expect("prepare");
                crate::automaton::reset_test_dict_walks();
                for seg in &segs {
                    plan.eval_segment_windows(*seg, &sec, &analyzers, true, None, |_, _, _| Ok(()))
                        .expect("eval windows");
                }
                assert_eq!(
                    crate::automaton::test_dict_walks(),
                    seg_count,
                    "expected one term-dict walk per segment for {dsl}"
                );
            }
        }
    }

    #[test]
    fn expanded_term_queries_match_naive_with_deletes_field_types_and_scoring_modes() {
        let deleted = [0_u32, 17, 34, 53, 1_024, 2_048];
        let (kw_seg, kw_terms) = build_hex_segment(0x41, 10, 2_500, &deleted, "keyword", false);
        let (kw_seg2, kw_terms2) = build_hex_segment(0x42, 20, 1_500, &[17], "keyword", false);
        let (wc_seg, wc_terms) = build_hex_segment(0x43, 30, 2_200, &[53], "wildcard", false);
        let (fo_seg, fo_terms) = build_hex_segment(0x44, 40, 2_200, &[17], "flat_object", false);
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();

        let check = |label: &str,
                     dsl: &str,
                     segs: &[(&QsegSegmentReader, &[String], &[u32])],
                     pred: &dyn Fn(&str) -> bool| {
            let q = parse_query_dsl(dsl).expect("parse");
            let refs: Vec<&dyn SegmentReader> = segs
                .iter()
                .map(|(s, _, _)| *s as &dyn SegmentReader)
                .collect();
            let mut opts = TopKSearchOptions::new(&analyzers, &sec);
            opts.size = 10_000;
            let res = execute_top_k_on_shard(&q, &refs, opts).expect("exec");
            let mut actual: BTreeSet<(usize, u32)> = res
                .hits
                .iter()
                .map(|h| (h.segment_index, h.doc_id))
                .collect();
            let mut expected = BTreeSet::new();
            for (seg_idx, (_, terms, del)) in segs.iter().enumerate() {
                let del_set: BTreeSet<u32> = del.iter().copied().collect();
                for (doc_id, t) in terms.iter().enumerate() {
                    let d = doc_id as u32;
                    if !del_set.contains(&d) && pred(t) {
                        expected.insert((seg_idx, d));
                    }
                }
            }
            assert_eq!(actual, expected, "{label}");
            // Keep `actual` used for clarity in assertion errors.
            actual.clear();
        };

        let multi = [
            (&kw_seg, kw_terms.as_slice(), deleted.as_slice()),
            (&kw_seg2, kw_terms2.as_slice(), [17_u32].as_slice()),
        ];
        check(
            "wildcard *abcd* multi-segment keyword + deletes",
            r#"{"wildcard":{"key":"*abcd*"}}"#,
            &multi,
            &|t| t.contains("abcd"),
        );
        check(
            "wildcard case_insensitive *ABCD*",
            r#"{"wildcard":{"key":{"value":"*ABCD*","case_insensitive":true}}}"#,
            &multi,
            &|t| t.to_ascii_lowercase().contains("abcd"),
        );
        check(
            "regexp .*abcd.*",
            r#"{"regexp":{"key":".*abcd.*"}}"#,
            &multi,
            &|t| t.contains("abcd"),
        );
        check(
            "regexp case_insensitive .*ABCD.*",
            r#"{"regexp":{"key":{"value":".*ABCD.*","case_insensitive":true}}}"#,
            &multi,
            &|t| t.to_ascii_lowercase().contains("abcd"),
        );
        check("prefix zz", r#"{"prefix":{"key":"zz"}}"#, &multi, &|t| {
            t.starts_with("zz")
        });
        check(
            "wildcard field type",
            r#"{"wildcard":{"key":"*abcd*"}}"#,
            &[(&wc_seg, wc_terms.as_slice(), [53_u32].as_slice())],
            &|t| t.contains("abcd"),
        );
        check(
            "flat_object field type",
            r#"{"wildcard":{"key":"*abcd*"}}"#,
            &[(&fo_seg, fo_terms.as_slice(), [17_u32].as_slice())],
            &|t| t.contains("abcd"),
        );

        // Scoring rewrites keep exact hits and positive finite scores.
        for dsl in [
            r#"{"wildcard":{"key":{"value":"*abcd*","rewrite":"scoring_boolean"}}}"#,
            r#"{"wildcard":{"key":{"value":"*abcd*","rewrite":"top_terms_5"}}}"#,
            r#"{"wildcard":{"key":{"value":"*abcd*","rewrite":"top_terms_boost_5"}}}"#,
            r#"{"wildcard":{"key":{"value":"*abcd*","rewrite":"top_terms_blended_freqs_5"}}}"#,
        ] {
            let q = parse_query_dsl(dsl).expect("parse");
            let refs: Vec<&dyn SegmentReader> = vec![&wc_seg];
            let mut opts = TopKSearchOptions::new(&analyzers, &sec);
            opts.size = 100;
            let res = execute_top_k_on_shard(&q, &refs, opts).expect("exec scoring rewrite");
            assert!(!res.hits.is_empty(), "{dsl}");
            assert!(
                res.hits
                    .iter()
                    .all(|h| h.score.is_finite() && h.score > 0.0),
                "{dsl}"
            );
            if dsl.contains("top_terms_") {
                assert!(res.total_hits.value <= 5, "{dsl}");
            }
        }
    }

    #[test]
    fn constant_score_switches_to_request_breaker_bitset_above_threshold() {
        let (seg, _) = build_hex_segment(0x51, 99, 1_500, &[], "keyword", false);
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();

        // Exactly 29 terms -> postings list, no bitset allocation (initialized lazily on first window).
        let small_q = parse_query_dsl(r#"{"wildcard":{"key":"zz*"}}"#).expect("parse");
        let budget = MemoryBudget::from_total_bytes(64 * 1024 * 1024, MemoryProfile::Balanced);
        let breakers =
            CircuitBreakerRegistry::with_batch_size(BreakerLimits::from_budget(&budget), 0);
        let small_plan = PreparedShardPlan::prepare(
            &small_q,
            &[&seg],
            &sec,
            &analyzers,
            QueryExecOptions::default(),
        )
        .expect("prepare")
        .with_breakers(Some(breakers.clone()));
        let resolved_small = ResolvedSegmentPlan::resolve(
            small_plan.optimized_query(),
            &seg,
            &sec,
            &analyzers,
            false,
            &small_plan.term_stat_cache,
            &small_plan.seg_term_metas,
            Bm25Params::default(),
            None,
            Some(&breakers),
        )
        .expect("resolve small");
        small_plan
            .eval_segment_window_range(
                &seg,
                &sec,
                &analyzers,
                false,
                None,
                0,
                1,
                None,
                None,
                Some(&resolved_small),
                None,
                |_, _, _| Ok(()),
            )
            .expect("eval small");
        assert!(matches!(
            resolved_small
                .expanded_terms
                .values()
                .next()
                .and_then(|c| c.value.get()),
            Some(ResolvedExpandedTerms::Postings { .. })
        ));
        assert_eq!(breakers.estimated_bytes(BreakerKind::Request), 0);

        // > 64 matching terms -> bitset reserved in Request breaker and released on drop.
        let large_q = parse_query_dsl(r#"{"wildcard":{"key":"*abcd*"}}"#).expect("parse");
        let resolved_large = ResolvedSegmentPlan::resolve(
            &large_q,
            &seg,
            &sec,
            &analyzers,
            false,
            &HashMap::new(),
            &FastHashMap::new(),
            Bm25Params::default(),
            None,
            Some(&breakers),
        )
        .expect("resolve large");
        // Not initialized before first window.
        assert_eq!(breakers.estimated_bytes(BreakerKind::Request), 0);
        let large_plan = PreparedShardPlan::prepare(
            &large_q,
            &[&seg],
            &sec,
            &analyzers,
            QueryExecOptions::default(),
        )
        .expect("prepare")
        .with_breakers(Some(breakers.clone()));
        let resolved_large_plan = ResolvedSegmentPlan::resolve(
            large_plan.optimized_query(),
            &seg,
            &sec,
            &analyzers,
            false,
            &large_plan.term_stat_cache,
            &large_plan.seg_term_metas,
            Bm25Params::default(),
            None,
            Some(&breakers),
        )
        .expect("resolve large plan");
        large_plan
            .eval_segment_window_range(
                &seg,
                &sec,
                &analyzers,
                false,
                None,
                0,
                1,
                None,
                None,
                Some(&resolved_large_plan),
                None,
                |_, _, _| Ok(()),
            )
            .expect("eval large");
        assert!(matches!(
            resolved_large_plan
                .expanded_terms
                .values()
                .next()
                .and_then(|c| c.value.get()),
            Some(ResolvedExpandedTerms::Bitset { .. })
        ));
        let expected_bytes = (words_for_bits(1_500) * 8) as u64;
        assert_eq!(
            breakers.estimated_bytes(BreakerKind::Request),
            expected_bytes
        );
        drop(resolved_large);
        drop(resolved_large_plan);
        assert_eq!(breakers.estimated_bytes(BreakerKind::Request), 0);

        // Tight Request breaker fails cleanly instead of allocating an unaccounted bitset.
        let tiny_limits = BreakerLimits {
            request: 16,
            parent: 16,
            ..BreakerLimits::from_budget(&budget)
        };
        let tiny_breakers = CircuitBreakerRegistry::from_limits(tiny_limits);
        let tiny_plan = large_plan.with_breakers(Some(tiny_breakers.clone()));
        let err =
            tiny_plan.eval_segment_windows(&seg, &sec, &analyzers, false, None, |_, _, _| Ok(()));
        assert!(err.is_err(), "expected request breaker rejection");
        assert_eq!(tiny_breakers.estimated_bytes(BreakerKind::Request), 0);
    }

    #[test]
    fn top_terms_heap_and_scoring_boolean_charge_request_breaker_while_walking() {
        let (seg, _) = build_hex_segment(0x71, 13, 1_500, &[], "keyword", false);
        let sec = SecurityContext::unrestricted();
        let budget = MemoryBudget::from_total_bytes(64 * 1024 * 1024, MemoryProfile::Balanced);
        let breakers =
            CircuitBreakerRegistry::with_batch_size(BreakerLimits::from_budget(&budget), 0);

        // `wildcard *` with `top_terms_1` retains and bills only 1 candidate over 1,500 terms.
        let q = WildcardQuery {
            field: "key".to_owned(),
            value: "*".to_owned(),
            case_insensitive: false,
            max_determinized_states: crate::automaton::DEFAULT_MAX_DETERMINIZED_STATES,
            rewrite: RewriteMode::TopTerms(1),
            boost: 1.0,
        };
        let resolved =
            resolve_wildcard_terms(&q, &seg, &sec, 1_500, None, Some(&breakers)).expect("top_1");
        match &resolved {
            ResolvedExpandedTerms::Scored { candidates, .. } => assert_eq!(candidates.len(), 1),
            _ => panic!("expected Scored"),
        }
        let one_term_bytes = breakers.estimated_bytes(BreakerKind::Request);
        assert!(
            one_term_bytes > 0 && one_term_bytes < 512,
            "got {one_term_bytes}"
        );
        drop(resolved);
        assert_eq!(breakers.estimated_bytes(BreakerKind::Request), 0);

        // `scoring_boolean` reserves progressively while growing and trips a tight breaker mid-walk.
        let tight = CircuitBreakerRegistry::with_batch_size(
            BreakerLimits {
                request: 1_024,
                parent: 1_024,
                ..BreakerLimits::from_budget(&budget)
            },
            0,
        );
        let sb = WildcardQuery {
            field: "key".to_owned(),
            value: "*".to_owned(),
            case_insensitive: false,
            max_determinized_states: crate::automaton::DEFAULT_MAX_DETERMINIZED_STATES,
            rewrite: RewriteMode::ScoringBoolean,
            boost: 1.0,
        };
        crate::automaton::reset_test_dict_walks();
        let err = resolve_wildcard_terms(&sb, &seg, &sec, 1_500, None, Some(&tight));
        assert!(
            err.is_err(),
            "expected breaker trip during scoring_boolean walk"
        );
        assert!(
            crate::automaton::test_dict_terms_visited() < 100,
            "expected early stop, visited {}",
            crate::automaton::test_dict_terms_visited()
        );
        assert_eq!(tight.estimated_bytes(BreakerKind::Request), 0);
    }

    #[test]
    fn intervals_and_span_multi_charge_breaker_and_enforce_limits() {
        let (seg, _) = build_hex_segment(0x72, 17, 1_200, &[], "text", true);
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();
        let budget = MemoryBudget::from_total_bytes(64 * 1024 * 1024, MemoryProfile::Balanced);
        let breakers =
            CircuitBreakerRegistry::with_batch_size(BreakerLimits::from_budget(&budget), 0);

        // `intervals` with <= 128 matches reserves and releases cleanly.
        let Query::Intervals(iv_ok) =
            parse_query_dsl(r#"{"intervals":{"key":{"wildcard":{"pattern":"*abcd*"}}}}"#)
                .expect("parse")
        else {
            panic!("intervals expected");
        };
        let (iv_map, iv_res) = crate::intervals::preexpand_interval_rules(
            &iv_ok,
            &seg,
            &sec,
            &analyzers,
            None,
            Some(&breakers),
        )
        .expect("intervals ok");
        assert!(!iv_map.is_empty());
        assert!(breakers.estimated_bytes(BreakerKind::Request) > 0);
        drop(iv_res);
        assert_eq!(breakers.estimated_bytes(BreakerKind::Request), 0);

        // `intervals` with > 128 matches fails with OpenSearch message and releases reservation.
        let Query::Intervals(iv_many) =
            parse_query_dsl(r#"{"intervals":{"key":{"wildcard":{"pattern":"*"}}}}"#)
                .expect("parse")
        else {
            panic!("intervals expected");
        };
        let err = crate::intervals::preexpand_interval_rules(
            &iv_many,
            &seg,
            &sec,
            &analyzers,
            None,
            Some(&breakers),
        )
        .expect_err("expected > 128 limit error");
        assert!(
            err.to_string()
                .contains("expanded to too many terms (limit 128)"),
            "unexpected error: {err}"
        );
        assert_eq!(breakers.estimated_bytes(BreakerKind::Request), 0);

        // `span_multi` with <= 1024 matches reserves and releases cleanly.
        let Query::Span(sp_ok) =
            parse_query_dsl(r#"{"span_multi":{"match":{"wildcard":{"key":"*abcd*"}}}}"#)
                .expect("parse")
        else {
            panic!("span expected");
        };
        let (sp_map, sp_res) =
            crate::span::preexpand_span_multi(&sp_ok, &seg, &sec, None, Some(&breakers))
                .expect("span ok");
        assert!(!sp_map.is_empty());
        assert!(breakers.estimated_bytes(BreakerKind::Request) > 0);
        drop(sp_res);
        assert_eq!(breakers.estimated_bytes(BreakerKind::Request), 0);

        // `span_multi` with > 1024 matches fails with OpenSearch message and releases reservation.
        let Query::Span(sp_many) =
            parse_query_dsl(r#"{"span_multi":{"match":{"wildcard":{"key":"*"}}}}"#).expect("parse")
        else {
            panic!("span expected");
        };
        let err = crate::span::preexpand_span_multi(&sp_many, &seg, &sec, None, Some(&breakers))
            .expect_err("expected > 1024 limit error");
        assert!(
            err.to_string().contains("exceeds maxClauseCount"),
            "unexpected error: {err}"
        );
        assert_eq!(breakers.estimated_bytes(BreakerKind::Request), 0);
    }

    #[test]
    fn boolean_rewrites_stop_at_max_clause_count_while_constant_score_is_unbounded() {
        let (seg, _) = build_hex_segment(0x73, 21, 1_500, &[], "keyword", false);
        let sec = SecurityContext::unrestricted();

        for rewrite in [
            RewriteMode::ConstantScoreBoolean,
            RewriteMode::ScoringBoolean,
        ] {
            let q = WildcardQuery {
                field: "key".to_owned(),
                value: "*".to_owned(),
                case_insensitive: false,
                max_determinized_states: crate::automaton::DEFAULT_MAX_DETERMINIZED_STATES,
                rewrite,
                boost: 1.0,
            };
            crate::automaton::reset_test_dict_walks();
            let err = resolve_wildcard_terms(&q, &seg, &sec, 1_500, None, None);
            let err = match err {
                Ok(_) => panic!("expected too_many_clauses for {rewrite:?}"),
                Err(e) => e,
            };
            assert_eq!(err.error_type(), "too_many_clauses");
            assert_eq!(err.status_code(), 400);
            assert_eq!(
                err.formatted_reason(),
                format!("maxClauseCount is set to {DEFAULT_MAX_CLAUSES}"),
                "unexpected error: {err}"
            );
            assert_eq!(
                crate::automaton::test_dict_terms_visited(),
                DEFAULT_MAX_CLAUSES + 1,
                "expected walk to stop immediately at max_clause_count + 1 for {rewrite:?}"
            );
        }

        // `constant_score` has no clause limit.
        let cs = WildcardQuery {
            field: "key".to_owned(),
            value: "*".to_owned(),
            case_insensitive: false,
            max_determinized_states: crate::automaton::DEFAULT_MAX_DETERMINIZED_STATES,
            rewrite: RewriteMode::ConstantScore,
            boost: 1.0,
        };
        let resolved = resolve_wildcard_terms(&cs, &seg, &sec, 1_500, None, None)
            .expect("constant_score should succeed above 1024 terms");
        assert!(matches!(resolved, ResolvedExpandedTerms::Bitset { .. }));
    }

    #[test]
    fn lazy_expansion_skips_dict_walk_when_required_clause_matches_nothing() {
        let (seg, _) = build_hex_segment(0x74, 33, 2_500, &[], "keyword", false);
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();

        let q = parse_query_dsl(
            r#"{"bool":{"must":[{"term":{"key":"no_such_term"}},{"prefix":{"key":"zz"}}]}}"#,
        )
        .expect("parse");
        let plan =
            PreparedShardPlan::prepare(&q, &[&seg], &sec, &analyzers, QueryExecOptions::default())
                .expect("prepare");
        crate::automaton::reset_test_dict_walks();
        plan.eval_segment_windows(&seg, &sec, &analyzers, true, None, |_, _, _| Ok(()))
            .expect("eval");
        assert_eq!(
            crate::automaton::test_dict_walks(),
            0,
            "rare missing must clause must prevent prefix dict walk"
        );
    }

    #[test]
    fn shard_top_terms_picks_global_best_across_segments() {
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();
        let make_seg = |byte: u8, vals: &[&str]| {
            let mut qseg = QsegWriter::new(SegmentUlid::from_bytes([byte; 16]), vals.len() as u32)
                .expect("qseg");
            qseg.add_field_infos(&FieldInfosProto {
                schema_version: 1,
                fields: vec![FieldInfoEntry {
                    field_id: 1,
                    name: "k".to_owned(),
                    field_type: "keyword".to_owned(),
                    multi_valued: false,
                    indexed: true,
                    doc_values: false,
                    stored: false,
                    norms: false,
                    has_positions: false,
                    has_offsets: false,
                    analyzer: None,
                    similarity: None,
                }],
            })
            .expect("fi");
            let mut pw = PostingsSectionWriter::new();
            let mut tw = TermDictSectionWriter::new();
            let mut entries: BTreeMap<Vec<u8>, TermMeta> = BTreeMap::new();
            for (d, v) in vals.iter().enumerate() {
                let m = TermMeta::from(
                    &pw.write_term(&[PostingInput::new(d as u32, 1, 0)], false)
                        .expect("term"),
                );
                entries.insert(v.as_bytes().to_vec(), m);
            }
            tw.write_field(
                1,
                vals.len() as u64,
                entries.iter().map(|(k, m)| (k.as_slice(), *m)),
            )
            .expect("tw");
            let (td, _) = tw.finish().expect("td");
            qseg.add_section(SectionKind::TermDictFst, td)
                .expect("dict");
            qseg.add_section(SectionKind::Postings, pw.finish())
                .expect("post");
            let (bundle, _) = qseg.into_bytes().expect("bytes");
            QsegSegmentReader::from_qseg(
                Arc::new(QsegReader::open_bytes(bundle).expect("open")),
                None,
                None,
            )
            .expect("reader")
        };

        // Matches OpenSearch 3.10.1 probe #9: seg1 has z1,z2; seg2 has a1,a2.
        let s1 = make_seg(0x81, &["z1", "z2"]);
        let s2 = make_seg(0x82, &["a1", "a2"]);
        let refs: Vec<&dyn SegmentReader> = vec![&s1, &s2];

        for dsl in [
            r#"{"wildcard":{"k":{"value":"*1","rewrite":"top_terms_1"}}}"#,
            r#"{"wildcard":{"k":{"value":"*1","rewrite":"top_terms_boost_1"}}}"#,
        ] {
            let q = parse_query_dsl(dsl).expect("parse");
            let mut opts = TopKSearchOptions::new(&analyzers, &sec);
            opts.size = 10;
            let res = execute_top_k_on_shard(&q, &refs, opts).expect("exec");
            assert_eq!(res.hits.len(), 1, "{dsl}");
            assert_eq!(
                (res.hits[0].segment_index, res.hits[0].doc_id),
                (1, 0),
                "expected global best term `a1` in segment 1 for {dsl}"
            );
        }
    }

    #[test]
    fn dictionary_walk_aborts_on_cancel_at_interval() {
        let (seg, _) = build_hex_segment(0x61, 77, 5_000, &[], "keyword", false);
        let sec = SecurityContext::unrestricted();
        let dict = seg.term_dict(FieldId::new(1), &sec).expect("term dict");

        // Wildcard/regexp DFA walk.
        let dfa = compile_wildcard(
            "*abcd*",
            false,
            crate::automaton::DEFAULT_MAX_DETERMINIZED_STATES,
        )
        .expect("dfa");
        let cancel = CancellationToken::new();
        crate::automaton::reset_test_dict_walks();
        crate::automaton::set_test_dict_cancel_at(Some((1, cancel.clone())));
        let err = dfa
            .intersect_term_dict_stream_with_cancel(&dict, None, Some(&cancel), |_, _| Ok(true))
            .expect_err("expected cancel");
        crate::automaton::set_test_dict_cancel_at(None);
        assert!(matches!(err, QuorixError::TaskCancelled { .. }));
        assert_eq!(
            crate::automaton::test_dict_terms_visited(),
            DICT_CANCEL_CHECK_INTERVAL
        );

        // Prefix walk.
        let cancel = CancellationToken::new();
        crate::automaton::reset_test_dict_walks();
        crate::automaton::set_test_dict_cancel_at(Some((1, cancel.clone())));
        let pq = PrefixQuery {
            field: "key".to_owned(),
            value: String::new(),
            rewrite: RewriteMode::ConstantScore,
            boost: 1.0,
        };
        let err = resolve_prefix_terms(&pq, &seg, &sec, 5_000, Some(&cancel), None);
        crate::automaton::set_test_dict_cancel_at(None);
        assert!(matches!(err, Err(QuorixError::TaskCancelled { .. })));
        assert_eq!(
            crate::automaton::test_dict_terms_visited(),
            DICT_CANCEL_CHECK_INTERVAL
        );
    }
}
