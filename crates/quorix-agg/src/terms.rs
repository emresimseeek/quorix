//! Zero-NRT-spike Streaming K-Way Merge `terms` bucket aggregation & 2-pass `breadth_first`
//!.
//!
//! For sorted keyword Doc Values (`ScopedDocValues::is_sorted_keyword()`):
//! - **Unrestricted / non-DLS:** each segment counts active documents in its own local ordinal
//!   space into a flat `Vec<u64>` (zero hash lookups, zero NRT global-ordinal rebuild spikes!).
//! - **Streaming K-Way Merge:** merges all segments' lexicographically sorted dictionaries using
//!   a `BinaryHeap` of size `num_segments`, flowing qualifying terms directly into a bounded
//!   `shard_size` winner heap (`O(num_segments + shard_size)` RAM — ~10 KB for typical queries!).
//!   Produces 100% exact single-shard counts (`doc_count_error_upper_bound == 0`), exact
//!   `sum_other_doc_count`, and exact `min_doc_count: 0` dictionary entries when permitted.
//! - **Fail-closed DLS guard:** whenever `!sec.can_use_min_doc_count_zero()`, `min_doc_count: 0`
//!   is automatically clamped to `>= 1` and segment-local counting never reads `term_count()` or
//!   emits unreferenced dictionary entries so forbidden terms can never leak.
//! - **Numeric / boolean fallback:** uses `hashbrown::HashMap` with `AggMemoryTracker` circuit
//!   breaker reservations (`BreakerKind::Request`).
//! - **2-pass `breadth_first`:** when enabled (explicitly or via `Auto` on nested bucket
//!   sub-aggs), Pass 1 picks the exact top `shard_size` winning buckets with zero sub-agg RAM
//!   allocated for losers; Pass 2 evaluates nested `sub_aggs` only for documents matching winners.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use hashbrown::{HashMap, HashSet};
use quorix_common::{
    QuorixError, QuorixResult, SecurityContext, bit_mixer_mix64, double_to_sortable_long,
};
use quorix_index::{ColumnKind, ScopedDocValues, SegmentReader};
use quorix_query::{MICRO_BATCH_DOCS, MICRO_BATCH_WORDS, SelectionMask, parallel_map_indices};
use regex::Regex;

use crate::ast::{
    AggKind, AggResult, AggTree, BucketKey, MetricAggSpec, MetricResult, PercentilesResult,
    TermsAggSpec, TermsBucket, TermsCollectMode, TermsFilter, TermsMissing, TermsOrderCriterion,
    TermsOrderDir, TermsOrderKey, TermsResult, UNBOUNDED_ERROR, has_unbounded_error,
};
use crate::executor::execute_sub_aggs;
use crate::histogram::DocBucketDedup;
use crate::match_source::{MatchSource, SegmentMatches, matches_or_none};
use crate::parallel::{MonotonicDocCursor, should_parallelize};
use crate::traits::{AggContext, AggMemoryTracker};

/// Streaming iterator yielding lexicographically sorted `(term_bytes, doc_count)` pairs for one
/// segment.
pub trait SortedTermStream {
    /// Writes the next sorted term's bytes into `out_term` and returns its document count, or
    /// `Ok(None)` when the stream is exhausted.
    fn next_term(&mut self, out_term: &mut Vec<u8>) -> QuorixResult<Option<u64>>;
}

/// Telemetry reported by [`streaming_kway_merge_streams`] for testing and memory verification.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StreamingKWayMergeStats {
    /// Peak number of cursors simultaneously held in the K-way merge heap (`<= num_segments`).
    pub merge_heap_peak_entries: usize,
    /// Peak estimated bytes occupied by the K-way merge heap (struct + inline term buffers).
    pub merge_heap_estimated_bytes: u64,
    /// Peak number of entries simultaneously held in the winner top-`shard_size` heap.
    pub winner_heap_peak_entries: usize,
    /// Total distinct keys yielded across all merged streams.
    pub total_unique_terms_merged: u64,
    /// Total distinct keys satisfying `include`/`exclude` and `effective_min_doc_count`.
    pub qualifying_terms: u64,
}

/// Compiled `include` / `exclude` matcher for `terms` filtering.
pub(crate) enum CompiledTermsFilter {
    Pattern(Regex),
    Values(HashSet<String>),
    Partition { partition: u32, num_partitions: u32 },
}

/// Seed OpenSearch `IncludeExclude` uses to hash terms into partitions.
const HASH_PARTITIONING_SEED: u32 = 31;

impl CompiledTermsFilter {
    pub(crate) fn compile(filter: &TermsFilter) -> QuorixResult<Self> {
        match filter {
            TermsFilter::Pattern(pat) => {
                // OpenSearch `terms` include/exclude regex patterns match the full term string.
                let anchored = format!("^(?:{pat})$");
                let re = Regex::new(&anchored).map_err(|e| QuorixError::Parsing {
                    reason: format!("invalid regex pattern [{pat}]: {e}"),
                    line: None,
                    col: None,
                    caused_by: None,
                })?;
                Ok(Self::Pattern(re))
            }
            TermsFilter::Values(vals) => {
                let mut set = HashSet::with_capacity(vals.len());
                for v in vals {
                    set.insert(v.clone());
                }
                Ok(Self::Values(set))
            }
            TermsFilter::Partition {
                partition,
                num_partitions,
            } => {
                if *num_partitions == 0 || partition >= num_partitions {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "Partition must be >=0 and < numPartition which is {num_partitions}"
                        ),
                    });
                }
                Ok(Self::Partition {
                    partition: *partition,
                    num_partitions: *num_partitions,
                })
            }
        }
    }

    #[inline]
    pub(crate) fn matches(&self, key_str: &str) -> bool {
        match self {
            Self::Pattern(re) => re.is_match(key_str),
            Self::Values(set) => set.contains(key_str),
            Self::Partition {
                partition,
                num_partitions,
            } => bytes_in_partition(key_str.as_bytes(), *partition, *num_partitions),
        }
    }

    /// Matches a numeric key. Partition filters hash the long representation; set and regex
    /// filters keep using the rendered key string.
    #[inline]
    fn matches_long(&self, long_key: i64, key_str: &str) -> bool {
        match self {
            Self::Partition {
                partition,
                num_partitions,
            } => {
                i64::from(*partition)
                    == bit_mixer_mix64(long_key).rem_euclid(i64::from(*num_partitions))
            }
            _ => self.matches(key_str),
        }
    }
}

#[inline]
fn bytes_in_partition(term: &[u8], partition: u32, num_partitions: u32) -> bool {
    let h = i64::from(quorix_common::murmurhash3_x86_32(
        term,
        HASH_PARTITIONING_SEED,
    ));
    h.rem_euclid(i64::from(num_partitions)) == i64::from(partition)
}

pub(crate) struct CompiledFilterPair {
    include: Option<CompiledTermsFilter>,
    exclude: Option<CompiledTermsFilter>,
}

impl CompiledFilterPair {
    pub(crate) fn from_options(
        include: Option<&TermsFilter>,
        exclude: Option<&TermsFilter>,
    ) -> QuorixResult<Self> {
        let include = include.map(CompiledTermsFilter::compile).transpose()?;
        let exclude = exclude.map(CompiledTermsFilter::compile).transpose()?;
        Ok(Self { include, exclude })
    }

    pub(crate) fn compile(spec: &TermsAggSpec) -> QuorixResult<Self> {
        Self::from_options(spec.include.as_ref(), spec.exclude.as_ref())
    }

    #[inline]
    pub(crate) fn accepts(&self, key_str: &str) -> bool {
        if let Some(ref inc) = self.include
            && !inc.matches(key_str)
        {
            return false;
        }
        if let Some(ref exc) = self.exclude
            && exc.matches(key_str)
        {
            return false;
        }
        true
    }

    /// Like [`Self::accepts`] for numeric keys, which partition filters hash as longs.
    #[inline]
    pub(crate) fn accepts_long(&self, long_key: i64, key_str: &str) -> bool {
        if let Some(ref inc) = self.include
            && !inc.matches_long(long_key, key_str)
        {
            return false;
        }
        if let Some(ref exc) = self.exclude
            && exc.matches_long(long_key, key_str)
        {
            return false;
        }
        true
    }
}

/// Returns the effective minimum document count after enforcing fail-closed DLS guards.
#[inline]
fn effective_min_doc_count(spec: &TermsAggSpec, allow_min_doc_count_zero: bool) -> u64 {
    let raw = spec.effective_shard_min_doc_count().min(spec.min_doc_count);
    if !allow_min_doc_count_zero && raw == 0 {
        1
    } else {
        raw
    }
}

/// Returns the final minimum document count enforced on output buckets after DLS clamping.
#[inline]
pub(crate) fn effective_final_min_doc_count(
    spec: &TermsAggSpec,
    allow_min_doc_count_zero: bool,
) -> u64 {
    if !allow_min_doc_count_zero && spec.min_doc_count == 0 {
        1
    } else {
        spec.min_doc_count
    }
}

/// Returns `true` if `spec.order` references any nested sub-aggregation metric path.
#[inline]
pub(crate) fn has_sub_agg_order(spec: &TermsAggSpec) -> bool {
    spec.order
        .iter()
        .any(|c| matches!(c.key, TermsOrderKey::SubAgg(_)))
}

/// Decides whether `breadth_first` 2-pass execution should be used for a `terms` node.
#[must_use]
pub fn should_use_breadth_first(spec: &TermsAggSpec, sub_aggs: &AggTree) -> bool {
    if sub_aggs.is_empty() || has_sub_agg_order(spec) {
        return false;
    }
    match spec.collect_mode {
        TermsCollectMode::BreadthFirst => true,
        TermsCollectMode::DepthFirst => false,
        TermsCollectMode::Auto => sub_aggs.iter().any(|(_, child)| {
            matches!(
                child.kind,
                AggKind::Terms(_)
                    | AggKind::Metric(
                        MetricAggSpec::Cardinality(_)
                            | MetricAggSpec::Percentiles(_)
                            | MetricAggSpec::PercentileRanks(_)
                            | MetricAggSpec::TopHits(_)
                            | MetricAggSpec::TopMetrics(_)
                    )
            )
        }),
    }
}

/// Entry held in the K-way merge min-heap (`<= num_segments` entries).
#[derive(Debug)]
struct MergeHeapItem {
    term: Vec<u8>,
    count: u64,
    stream_idx: usize,
}

impl MergeHeapItem {
    fn estimated_bytes(&self) -> u64 {
        (core::mem::size_of::<Self>() + self.term.capacity()) as u64
    }
}

impl PartialEq for MergeHeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.term == other.term && self.stream_idx == other.stream_idx
    }
}

impl Eq for MergeHeapItem {}

impl PartialOrd for MergeHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MergeHeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.term
            .cmp(&other.term)
            .then_with(|| self.stream_idx.cmp(&other.stream_idx))
    }
}

/// Orders two `(key_bytes, doc_count)` candidates according to primary `_count`/`_key` criteria.
///
/// Returns `Ordering::Greater` when `a` is *better* (should appear earlier in final output)
/// than `b`.
fn compare_term_bytes(a: &[u8], b: &[u8]) -> Ordering {
    if let (Ok(sa), Ok(sb)) = (std::str::from_utf8(a), std::str::from_utf8(b))
        && let (Ok(ip_a), Ok(ip_b)) = (
            sa.parse::<std::net::IpAddr>(),
            sb.parse::<std::net::IpAddr>(),
        )
    {
        return match (ip_a, ip_b) {
            (std::net::IpAddr::V4(va), std::net::IpAddr::V4(vb)) => va.octets().cmp(&vb.octets()),
            (std::net::IpAddr::V6(va), std::net::IpAddr::V6(vb)) => va.octets().cmp(&vb.octets()),
            (std::net::IpAddr::V4(_), std::net::IpAddr::V6(_)) => Ordering::Less,
            (std::net::IpAddr::V6(_), std::net::IpAddr::V4(_)) => Ordering::Greater,
        };
    }
    a.cmp(b)
}

fn compare_count_key_best(
    a_key: &[u8],
    a_count: u64,
    b_key: &[u8],
    b_count: u64,
    criteria: &[TermsOrderCriterion],
) -> Ordering {
    if criteria.is_empty() {
        return a_count
            .cmp(&b_count)
            .then_with(|| compare_term_bytes(b_key, a_key));
    }
    for c in criteria {
        let ord = match (&c.key, c.dir) {
            (TermsOrderKey::Count, TermsOrderDir::Desc) => a_count.cmp(&b_count),
            (TermsOrderKey::Count, TermsOrderDir::Asc) => b_count.cmp(&a_count),
            (TermsOrderKey::Key, TermsOrderDir::Asc) => compare_term_bytes(b_key, a_key),
            (TermsOrderKey::Key, TermsOrderDir::Desc) => compare_term_bytes(a_key, b_key),
            (TermsOrderKey::SubAgg(_), _) => Ordering::Equal,
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    compare_term_bytes(b_key, a_key)
}

/// Winner heap wrapper where the *worst* bucket in the top-`limit` sits at the heap root so it
/// can be evicted in `O(log shard_size)`.
struct WinnerCandidate {
    term: Vec<u8>,
    count: u64,
    criteria: Arc<[TermsOrderCriterion]>,
}

impl PartialEq for WinnerCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.term == other.term && self.count == other.count
    }
}

impl Eq for WinnerCandidate {}

impl PartialOrd for WinnerCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for WinnerCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Invert "best" so BinaryHeap (max-heap) pops the *worst* candidate.
        compare_count_key_best(
            other.term.as_slice(),
            other.count,
            self.term.as_slice(),
            self.count,
            &self.criteria,
        )
    }
}

/// Performs an exact single-shard Streaming K-Way Merge across lexicographically sorted
/// [`SortedTermStream`]s using `O(num_segments + shard_size)` memory.
///
/// Always guarantees `doc_count_error_upper_bound == 0` and exact `sum_other_doc_count`.
/// When `allow_min_doc_count_zero` is `false` (e.g. DLS active), `min_doc_count: 0` is clamped to
/// `>= 1` so restricted dictionary terms never leak.
pub fn streaming_kway_merge_streams<S: SortedTermStream>(
    streams: &mut [S],
    spec: &TermsAggSpec,
    allow_min_doc_count_zero: bool,
) -> QuorixResult<(TermsResult, StreamingKWayMergeStats)> {
    let filters = CompiledFilterPair::compile(spec)?;
    let min_doc_count = effective_final_min_doc_count(spec, allow_min_doc_count_zero);
    let shard_min = effective_min_doc_count(spec, allow_min_doc_count_zero);
    let limit = spec.effective_shard_size();
    let criteria: Arc<[TermsOrderCriterion]> = spec.order.clone().into();
    // OpenSearch parity: when ordering primarily by `_key` with `min_doc_count > 1`,
    // truncate to the top `size` terms by key (summing remaining docs into
    // `sum_other_doc_count`) before dropping buckets below `min_doc_count`.
    let key_ordered_post_filter = min_doc_count > 1
        && criteria
            .first()
            .is_some_and(|c| matches!(c.key, TermsOrderKey::Key));
    let stream_min = if key_ordered_post_filter {
        1
    } else {
        shard_min.max(min_doc_count)
    };

    let mut merge_heap: BinaryHeap<Reverse<MergeHeapItem>> =
        BinaryHeap::with_capacity(streams.len());
    let mut heap_bytes: u64 = 0;
    let mut stats = StreamingKWayMergeStats::default();

    for (idx, stream) in streams.iter_mut().enumerate() {
        let mut term = Vec::new();
        if let Some(count) = stream.next_term(&mut term)? {
            let item = MergeHeapItem {
                term,
                count,
                stream_idx: idx,
            };
            heap_bytes = heap_bytes.saturating_add(item.estimated_bytes());
            merge_heap.push(Reverse(item));
        }
    }
    stats.merge_heap_peak_entries = merge_heap.len();
    stats.merge_heap_estimated_bytes = heap_bytes;

    let mut winners: BinaryHeap<WinnerCandidate> = BinaryHeap::with_capacity(limit.min(1024));
    let mut sum_other_doc_count = 0_u64;
    let mut cur_term = Vec::new();
    let mut scratch_term = Vec::new();
    let mut pending_indices = Vec::with_capacity(streams.len());

    while let Some(Reverse(first)) = merge_heap.pop() {
        heap_bytes = heap_bytes.saturating_sub(first.estimated_bytes());
        cur_term.clear();
        cur_term.extend_from_slice(&first.term);
        let mut merged_count = first.count;
        pending_indices.clear();
        pending_indices.push(first.stream_idx);

        while let Some(Reverse(peeked)) = merge_heap.peek() {
            if peeked.term == cur_term {
                let Reverse(same) = merge_heap.pop().expect("peeked item exists");
                heap_bytes = heap_bytes.saturating_sub(same.estimated_bytes());
                merged_count = merged_count.saturating_add(same.count);
                pending_indices.push(same.stream_idx);
            } else {
                break;
            }
        }

        for &idx in &pending_indices {
            scratch_term.clear();
            if let Some(next_count) = streams[idx].next_term(&mut scratch_term)? {
                let item = MergeHeapItem {
                    term: std::mem::take(&mut scratch_term),
                    count: next_count,
                    stream_idx: idx,
                };
                heap_bytes = heap_bytes.saturating_add(item.estimated_bytes());
                merge_heap.push(Reverse(item));
            }
        }
        if merge_heap.len() > stats.merge_heap_peak_entries {
            stats.merge_heap_peak_entries = merge_heap.len();
        }
        if heap_bytes > stats.merge_heap_estimated_bytes {
            stats.merge_heap_estimated_bytes = heap_bytes;
        }

        stats.total_unique_terms_merged = stats.total_unique_terms_merged.saturating_add(1);

        // Terms below `min_doc_count` are no part of `sum_other_doc_count`.
        if merged_count < stream_min {
            continue;
        }
        let Ok(key_str) = std::str::from_utf8(&cur_term) else {
            continue;
        };
        if !filters.accepts(key_str) {
            continue;
        }

        stats.qualifying_terms = stats.qualifying_terms.saturating_add(1);

        if limit == 0 {
            sum_other_doc_count = sum_other_doc_count.saturating_add(merged_count);
            continue;
        }

        if winners.len() < limit {
            winners.push(WinnerCandidate {
                term: cur_term.clone(),
                count: merged_count,
                criteria: Arc::clone(&criteria),
            });
            if winners.len() > stats.winner_heap_peak_entries {
                stats.winner_heap_peak_entries = winners.len();
            }
        } else if let Some(worst) = winners.peek() {
            if compare_count_key_best(&cur_term, merged_count, &worst.term, worst.count, &criteria)
                == Ordering::Greater
            {
                if let Some(evicted) = winners.pop() {
                    sum_other_doc_count = sum_other_doc_count.saturating_add(evicted.count);
                }
                winners.push(WinnerCandidate {
                    term: cur_term.clone(),
                    count: merged_count,
                    criteria: Arc::clone(&criteria),
                });
            } else {
                sum_other_doc_count = sum_other_doc_count.saturating_add(merged_count);
            }
        }
    }

    let mut ordered: Vec<WinnerCandidate> = winners.into_vec();
    ordered.sort_by(|a, b| compare_count_key_best(&b.term, b.count, &a.term, a.count, &criteria));

    let mut buckets = Vec::with_capacity(spec.size.min(ordered.len()));
    for (i, w) in ordered.into_iter().enumerate() {
        if i < spec.size {
            if key_ordered_post_filter && w.count < min_doc_count {
                continue;
            }
            let key_str = String::from_utf8_lossy(&w.term).into_owned();
            buckets.push(TermsBucket {
                key: BucketKey::String(key_str),
                key_as_string: None,
                doc_count: w.count,
                doc_count_error_upper_bound: spec.show_term_doc_count_error.then_some(0),
                sub_aggs: BTreeMap::new(),
            });
        } else {
            sum_other_doc_count = sum_other_doc_count.saturating_add(w.count);
        }
    }

    Ok((
        TermsResult {
            doc_count_error_upper_bound: 0,
            sum_other_doc_count,
            buckets,
        },
        stats,
    ))
}

/// Segment-local dense ordinal stream over a non-DLS sorted keyword [`ScopedDocValues`].
struct DenseKeywordStream<'a> {
    dv: ScopedDocValues<'a>,
    counts: Vec<u64>,
    next_ord: u32,
    term_count: u32,
    emit_zero_count: bool,
}

impl SortedTermStream for DenseKeywordStream<'_> {
    fn next_term(&mut self, out_term: &mut Vec<u8>) -> QuorixResult<Option<u64>> {
        while self.next_ord < self.term_count {
            let ord = self.next_ord;
            self.next_ord += 1;
            let count = self.counts[ord as usize];
            if count == 0 && !self.emit_zero_count {
                continue;
            }
            let decoded = if self.emit_zero_count {
                self.dv.decode_dict_ord_into(ord, out_term)?
            } else {
                self.dv.decode_ord_into(ord, out_term)?
            };
            if decoded {
                return Ok(Some(count));
            }
        }
        Ok(None)
    }
}

/// Pre-sorted sparse term stream (used when DLS is active so `term_count()` is never queried).
struct VecTermStream {
    entries: Vec<(Vec<u8>, u64)>,
    pos: usize,
}

impl SortedTermStream for VecTermStream {
    fn next_term(&mut self, out_term: &mut Vec<u8>) -> QuorixResult<Option<u64>> {
        if let Some((term, count)) = self.entries.get(self.pos) {
            self.pos += 1;
            out_term.clear();
            out_term.extend_from_slice(term);
            Ok(Some(*count))
        } else {
            Ok(None)
        }
    }
}

enum SegmentKeywordCounts {
    Dense { counts: Vec<u64>, term_count: u32 },
    Sparse { entries: Vec<(Vec<u8>, u64)> },
}

/// Numeric/boolean key supporting `Eq` + `Hash`; `-0.0` and `+0.0` are distinct keys.
#[derive(Debug, Clone, Copy)]
enum NumericBucketKey {
    I64(i64),
    DateMillis(i64),
    U64(u64),
    F64Bits(u64),
    Bool(bool),
}

impl NumericBucketKey {
    #[inline]
    fn from_f64(v: f64) -> Self {
        Self::F64Bits(v.to_bits())
    }

    fn to_bucket_key(self) -> BucketKey {
        match self {
            Self::I64(v) | Self::DateMillis(v) => BucketKey::Integer(v),
            Self::U64(v) => BucketKey::Unsigned(v),
            Self::F64Bits(bits) => BucketKey::Float(f64::from_bits(bits)),
            // OpenSearch emits boolean `terms` keys as integers `1` / `0` with `key_as_string`.
            Self::Bool(v) => BucketKey::Integer(i64::from(v)),
        }
    }

    fn key_as_string(self, date_format: Option<&str>) -> Option<String> {
        match self {
            Self::Bool(v) => Some(if v { "true" } else { "false" }.to_owned()),
            Self::DateMillis(v) => Some(
                date_format
                    .and_then(|fmt| quorix_index::format_epoch_millis_with_format(v, fmt))
                    .unwrap_or_else(|| {
                        crate::histogram::format_epoch_millis(v, &jiff::tz::TimeZone::UTC)
                    }),
            ),
            _ => None,
        }
    }

    /// Long representation OpenSearch hashes when partitioning numeric terms.
    fn partition_long(self) -> i64 {
        match self {
            Self::I64(v) | Self::DateMillis(v) => v,
            Self::U64(v) => v as i64,
            Self::F64Bits(bits) => double_to_sortable_long(f64::from_bits(bits)),
            Self::Bool(v) => i64::from(v),
        }
    }

    fn filter_string(self) -> String {
        match self {
            Self::I64(v) | Self::DateMillis(v) => v.to_string(),
            Self::U64(v) => v.to_string(),
            Self::F64Bits(bits) => f64::from_bits(bits).to_string(),
            Self::Bool(v) => if v { "true" } else { "false" }.to_owned(),
        }
    }
}

impl PartialEq for NumericBucketKey {
    fn eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::I64(a), Self::I64(b)) | (Self::DateMillis(a), Self::DateMillis(b)) => a == b,
            (Self::U64(a), Self::U64(b)) => a == b,
            (Self::F64Bits(a), Self::F64Bits(b)) => a == b,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for NumericBucketKey {}

impl Hash for NumericBucketKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        core::mem::discriminant(self).hash(state);
        match *self {
            Self::I64(v) | Self::DateMillis(v) => v.hash(state),
            Self::U64(v) => v.hash(state),
            Self::F64Bits(bits) => bits.hash(state),
            Self::Bool(v) => v.hash(state),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum AnyBucketKey {
    Numeric(NumericBucketKey),
    Missing,
}

#[inline]
pub(crate) fn effective_mask_1024(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    caller_mask: &SelectionMask,
) -> ([u64; MICRO_BATCH_WORDS], u32) {
    let live = segment.effective_live_docs(sec);
    let mut eff = [0_u64; MICRO_BATCH_WORDS];
    if live.fill_selection_mask_1024(base_doc, &mut eff) == 0 {
        return ([0_u64; MICRO_BATCH_WORDS], 0);
    }
    let mut active = 0_u32;
    for (dst, &src) in eff.iter_mut().zip(caller_mask.as_words().iter()) {
        *dst &= src;
        active += dst.count_ones();
    }
    (eff, active)
}

#[inline]
fn count_missing_docs(
    eff_mask: &[u64; MICRO_BATCH_WORDS],
    present_mask: &[u64; MICRO_BATCH_WORDS],
) -> u64 {
    let mut missing = 0_u64;
    for (&e, &p) in eff_mask.iter().zip(present_mask.iter()) {
        missing += u64::from((e & !p).count_ones());
    }
    missing
}

/// Counts local ordinals in a single segment for a sorted keyword [`ScopedDocValues`] column.
fn count_segment_keyword_ordinals(
    seg_idx: usize,
    segment: &dyn SegmentReader,
    dv: &ScopedDocValues<'_>,
    sec: &SecurityContext,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    track_missing: bool,
) -> QuorixResult<(SegmentKeywordCounts, u64)> {
    let max_doc = segment.effective_live_docs(sec).max_doc();
    let mut mask = SelectionMask::new_empty();
    let mut missing_count = 0_u64;

    if let Some(term_count) = dv.dictionary_len()? {
        let count_bytes = (term_count as u64).saturating_mul(core::mem::size_of::<u64>() as u64);
        tracker.reserve(count_bytes)?;
        let mut counts = vec![0_u64; term_count as usize];

        let mut base_doc = 0_u32;
        if !dv.is_multi_valued() {
            let mut presence = [0_u64; MICRO_BATCH_WORDS];
            let mut ords = [0_u32; MICRO_BATCH_DOCS];
            while base_doc < max_doc {
                mask.clear_all();
                fill_mask(seg_idx, base_doc, &mut mask);
                let remaining = (max_doc - base_doc) as usize;
                if remaining < MICRO_BATCH_DOCS {
                    mask.mask_tail(remaining);
                }
                if !mask.is_empty() {
                    // The scoped column intersects the live and DLS mask itself, so the
                    // segment-level intersection is only needed to count missing documents.
                    let (eff_mask, active) = if track_missing {
                        effective_mask_1024(segment, sec, base_doc, &mask)
                    } else {
                        (*mask.as_words(), 1)
                    };
                    if active > 0 {
                        let present = dv.extract_ordinals_batch_1024(
                            base_doc,
                            &eff_mask,
                            &mut presence,
                            &mut ords,
                        )?;
                        if track_missing {
                            missing_count += u64::from(active.saturating_sub(present));
                        }
                        let bound = counts.len();
                        for (word_idx, &w_bits) in presence.iter().enumerate() {
                            let base = word_idx << 6;
                            if w_bits == u64::MAX {
                                for &ord in &ords[base..base + 64] {
                                    if (ord as usize) < bound {
                                        counts[ord as usize] += 1;
                                    }
                                }
                                continue;
                            }
                            let mut w = w_bits;
                            while w != 0 {
                                let bit = w.trailing_zeros() as usize;
                                let ord = ords[base + bit] as usize;
                                if ord < bound {
                                    counts[ord] += 1;
                                }
                                w &= w - 1;
                            }
                        }
                    }
                }
                let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                    break;
                };
                base_doc = next;
            }
        } else {
            while base_doc < max_doc {
                mask.clear_all();
                fill_mask(seg_idx, base_doc, &mut mask);
                let remaining = (max_doc - base_doc) as usize;
                if remaining < MICRO_BATCH_DOCS {
                    mask.mask_tail(remaining);
                }
                if !mask.is_empty() {
                    let (eff_mask, active) = effective_mask_1024(segment, sec, base_doc, &mask);
                    if active > 0 {
                        let mut present_mask = [0_u64; MICRO_BATCH_WORDS];
                        dv.for_each_batch_1024_ordinals(base_doc, &eff_mask, |doc_id, ord| {
                            let idx = ord as usize;
                            if idx < counts.len() {
                                counts[idx] += 1;
                            }
                            if track_missing {
                                let rel = (doc_id - base_doc) as usize;
                                present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                            }
                        })?;
                        if track_missing {
                            missing_count += count_missing_docs(&eff_mask, &present_mask);
                        }
                    }
                }
                let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                    break;
                };
                base_doc = next;
            }
        }

        Ok((
            SegmentKeywordCounts::Dense { counts, term_count },
            missing_count,
        ))
    } else {
        // DLS is active: never call term_count() or emit zero-count terms.
        let mut ord_counts: HashMap<u32, u64> = HashMap::new();
        let mut reserved_entries = 0_usize;
        let entry_bytes = (core::mem::size_of::<u32>() + core::mem::size_of::<u64>() + 8) as u64;

        let mut base_doc = 0_u32;
        while base_doc < max_doc {
            mask.clear_all();
            fill_mask(seg_idx, base_doc, &mut mask);
            let remaining = (max_doc - base_doc) as usize;
            if remaining < MICRO_BATCH_DOCS {
                mask.mask_tail(remaining);
            }
            if !mask.is_empty() {
                let (eff_mask, active) = effective_mask_1024(segment, sec, base_doc, &mask);
                if active > 0 {
                    let mut present_mask = [0_u64; MICRO_BATCH_WORDS];
                    dv.for_each_batch_1024_ordinals(base_doc, &eff_mask, |doc_id, ord| {
                        *ord_counts.entry(ord).or_insert(0) += 1;
                        if track_missing {
                            let rel = (doc_id - base_doc) as usize;
                            present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                        }
                    })?;
                    if ord_counts.len() > reserved_entries {
                        let delta = (ord_counts.len() - reserved_entries) as u64;
                        tracker.reserve(delta.saturating_mul(entry_bytes))?;
                        reserved_entries = ord_counts.len();
                    }
                    if track_missing {
                        missing_count += count_missing_docs(&eff_mask, &present_mask);
                    }
                }
            }
            let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base_doc = next;
        }

        let mut entries: Vec<(Vec<u8>, u64)> = Vec::with_capacity(ord_counts.len());
        let mut term_buf = Vec::new();
        for (ord, count) in ord_counts {
            if count == 0 {
                continue;
            }
            if dv.decode_ord_into(ord, &mut term_buf)? {
                tracker.reserve(term_buf.len() as u64)?;
                entries.push((term_buf.clone(), count));
            }
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        // Masked values can repeat: one bucket per value.
        entries.dedup_by(|dup, kept| {
            let same = dup.0 == kept.0;
            if same {
                kept.1 = kept.1.saturating_add(dup.1);
            }
            same
        });

        Ok((SegmentKeywordCounts::Sparse { entries }, missing_count))
    }
}

/// Evaluates nested `sub_aggs` for a set of winning keyword buckets (Pass 2 of `breadth_first`
/// or full evaluation for `depth_first` / sub-agg ordering).
#[allow(clippy::too_many_arguments)]
fn evaluate_sub_aggs_for_keyword_buckets(
    field: &str,
    buckets: &mut [TermsBucket],
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    missing_idx: Option<usize>,
    missing_merged: bool,
) -> QuorixResult<()> {
    if buckets.is_empty() || sub_aggs.is_empty() {
        return Ok(());
    }

    let mut key_to_idx: HashMap<Vec<u8>, usize> = HashMap::with_capacity(buckets.len());
    for (idx, bucket) in buckets.iter().enumerate() {
        if Some(idx) == missing_idx && !missing_merged {
            continue;
        }
        if let BucketKey::String(ref s) = bucket.key {
            key_to_idx.insert(s.as_bytes().to_vec(), idx);
        }
    }

    // Collect per-(bucket, segment) matching doc IDs in a single pass over segments.
    // Only winning buckets receive storage here!
    let mut bucket_seg_docs: Vec<Vec<Vec<u32>>> = (0..buckets.len())
        .map(|_| vec![Vec::new(); segments.len()])
        .collect();
    let mut mask = SelectionMask::new_empty();

    for (seg_idx, segment) in segments.iter().enumerate() {
        let max_doc = segment.effective_live_docs(sec).max_doc();
        if max_doc == 0 {
            continue;
        }
        let dv_opt = segment
            .field_id_by_name(field, sec)
            .and_then(|fid| segment.agg_doc_values(fid, sec));
        let Some(dv) = dv_opt else {
            if let Some(m_idx) = missing_idx {
                let mut base_doc = 0_u32;
                while base_doc < max_doc {
                    mask.clear_all();
                    fill_mask(seg_idx, base_doc, &mut mask);
                    let remaining = (max_doc - base_doc) as usize;
                    if remaining < MICRO_BATCH_DOCS {
                        mask.mask_tail(remaining);
                    }
                    if !mask.is_empty() {
                        let (eff_mask, active) =
                            effective_mask_1024(segment.as_ref(), sec, base_doc, &mask);
                        if active > 0 {
                            for (w_idx, &w_bits) in eff_mask.iter().enumerate() {
                                let mut w = w_bits;
                                let base = base_doc + ((w_idx as u32) << 6);
                                while w != 0 {
                                    let bit = w.trailing_zeros();
                                    bucket_seg_docs[m_idx][seg_idx].push(base + bit);
                                    w &= w - 1;
                                }
                            }
                        }
                    }
                    let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                        break;
                    };
                    base_doc = next;
                }
            }
            continue;
        };

        // Map local ordinals -> winner index (u32::MAX means loser).
        let ord_map_dense: Option<Vec<u32>> = if let Some(tc) = dv.term_count()? {
            let mut map = vec![u32::MAX; tc as usize];
            tracker.reserve((tc as u64).saturating_mul(4))?;
            let mut term_buf = Vec::new();
            for ord in 0..tc {
                if dv.decode_ord_into(ord, &mut term_buf)?
                    && let Some(&b_idx) = key_to_idx.get(&term_buf)
                {
                    map[ord as usize] = b_idx as u32;
                }
            }
            Some(map)
        } else {
            None
        };
        let mut ord_map_sparse: HashMap<u32, u32> = HashMap::new();
        let mut term_buf = Vec::new();

        let mut base_doc = 0_u32;
        while base_doc < max_doc {
            mask.clear_all();
            fill_mask(seg_idx, base_doc, &mut mask);
            let remaining = (max_doc - base_doc) as usize;
            if remaining < MICRO_BATCH_DOCS {
                mask.mask_tail(remaining);
            }
            if !mask.is_empty() {
                let (eff_mask, active) =
                    effective_mask_1024(segment.as_ref(), sec, base_doc, &mask);
                if active > 0 {
                    let mut present_mask = [0_u64; MICRO_BATCH_WORDS];
                    dv.for_each_batch_1024_ordinals(base_doc, &eff_mask, |doc_id, ord| {
                        let b_idx = if let Some(ref dense) = ord_map_dense {
                            dense.get(ord as usize).copied().unwrap_or(u32::MAX)
                        } else if let Some(&cached) = ord_map_sparse.get(&ord) {
                            cached
                        } else {
                            let resolved = match dv.decode_ord_into(ord, &mut term_buf) {
                                Ok(true) => key_to_idx
                                    .get(&term_buf)
                                    .map_or(u32::MAX, |&idx| idx as u32),
                                _ => u32::MAX,
                            };
                            ord_map_sparse.insert(ord, resolved);
                            resolved
                        };
                        if b_idx != u32::MAX {
                            bucket_seg_docs[b_idx as usize][seg_idx].push(doc_id);
                        }
                        if missing_idx.is_some() {
                            let rel = (doc_id - base_doc) as usize;
                            present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                        }
                    })?;
                    if let Some(m_idx) = missing_idx {
                        for (w_idx, (&e, &p)) in
                            eff_mask.iter().zip(present_mask.iter()).enumerate()
                        {
                            let mut w = e & !p;
                            let base = base_doc + ((w_idx as u32) << 6);
                            while w != 0 {
                                let bit = w.trailing_zeros();
                                bucket_seg_docs[m_idx][seg_idx].push(base + bit);
                                w &= w - 1;
                            }
                        }
                    }
                }
            }
            let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base_doc = next;
        }
    }

    if missing_merged && let Some(m_idx) = missing_idx {
        for docs in &mut bucket_seg_docs[m_idx] {
            docs.sort_unstable();
        }
    }

    for (b_idx, bucket) in buckets.iter_mut().enumerate() {
        let seg_docs = &bucket_seg_docs[b_idx];
        let mut cursors: Vec<MonotonicDocCursor<'_>> = seg_docs
            .iter()
            .map(|docs| MonotonicDocCursor::new(docs))
            .collect();
        let sub_results = execute_sub_aggs(sub_aggs, segments, sec, ctx, |s_idx, base_doc, m| {
            if let Some(cursor) = cursors.get_mut(s_idx) {
                cursor.fill_window(base_doc, m);
            }
        })?;
        bucket.sub_aggs = sub_results;
    }

    Ok(())
}

/// Evaluates nested `sub_aggs` for numeric/boolean or missing buckets using per-bucket doc lists.
fn evaluate_sub_aggs_for_doc_lists(
    buckets: &mut [TermsBucket],
    bucket_seg_docs: &[Vec<Vec<u32>>],
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
) -> QuorixResult<()> {
    if buckets.is_empty() || sub_aggs.is_empty() {
        return Ok(());
    }
    for (b_idx, bucket) in buckets.iter_mut().enumerate() {
        let seg_docs = &bucket_seg_docs[b_idx];
        let mut cursors: Vec<MonotonicDocCursor<'_>> = seg_docs
            .iter()
            .map(|docs| MonotonicDocCursor::new(docs))
            .collect();
        let sub_results = execute_sub_aggs(sub_aggs, segments, sec, ctx, |s_idx, base_doc, m| {
            if let Some(cursor) = cursors.get_mut(s_idx) {
                cursor.fill_window(base_doc, m);
            }
        })?;
        bucket.sub_aggs = sub_results;
    }
    Ok(())
}

/// Resolves a sub-aggregation metric order path (e.g. `"avg_price"`, `"price_stats.avg"`,
/// `"cnt"`) from a bucket's `sub_aggs` map.
pub(crate) fn resolve_sub_agg_metric(
    sub_aggs: &BTreeMap<String, AggResult>,
    path: &str,
) -> Option<f64> {
    let (agg_name, field_path) = match path.split_once('.') {
        Some((name, rest)) => (name, Some(rest)),
        None => (path, None),
    };
    let result = sub_aggs.get(agg_name)?;
    match result {
        AggResult::Metric(metric) => match metric {
            MetricResult::Single { value, .. } => *value,
            MetricResult::ValueCount { value } => Some(*value as f64),
            MetricResult::Cardinality { value } => Some(*value as f64),
            MetricResult::Percentiles(p) => {
                let target = field_path?;
                match p {
                    PercentilesResult::Keyed { values, .. } => {
                        values.get(target).copied().flatten().or_else(|| {
                            if let Ok(parsed) = target.parse::<f64>() {
                                let formatted = crate::ast::format_percentile_key(parsed);
                                values.get(&formatted).copied().flatten()
                            } else {
                                None
                            }
                        })
                    }
                    PercentilesResult::Unkeyed { values } => {
                        let parsed = target.parse::<f64>().ok()?;
                        values
                            .iter()
                            .find(|b| (b.key - parsed).abs() < 1e-12)
                            .and_then(|b| b.value)
                    }
                }
            }
            MetricResult::Stats {
                count,
                min,
                max,
                avg,
                sum,
                ..
            } => match field_path {
                Some("count") => Some(*count as f64),
                Some("min") => *min,
                Some("max") => *max,
                Some("avg") | None => *avg,
                Some("sum") => Some(*sum),
                _ => None,
            },
            MetricResult::ExtendedStats(ext) => match field_path {
                Some("count") => Some(ext.count as f64),
                Some("min") => ext.min,
                Some("max") => ext.max,
                Some("avg") | None => ext.avg,
                Some("sum") => Some(ext.sum),
                Some("sum_of_squares") => ext.sum_of_squares,
                Some("variance") | Some("variance_population") => ext.variance_population,
                Some("variance_sampling") => ext.variance_sampling,
                Some("std_deviation") | Some("std_deviation_population") => {
                    ext.std_deviation_population
                }
                Some("std_deviation_sampling") => ext.std_deviation_sampling,
                _ => None,
            },
            MetricResult::TopHits(_)
            | MetricResult::TopMetrics(_)
            | MetricResult::GeoBounds(_)
            | MetricResult::GeoCentroid(_)
            | MetricResult::MatrixStats(_)
            | MetricResult::VariableWidthHistogram(_) => None,
        },
        AggResult::Terms(_)
        | AggResult::MultiTerms(_)
        | AggResult::RareTerms(_)
        | AggResult::SignificantTerms(_)
        | AggResult::SignificantText(_)
        | AggResult::AdjacencyMatrix(_)
        | AggResult::Histogram(_)
        | AggResult::DateHistogram(_)
        | AggResult::AutoDateHistogram(_)
        | AggResult::Range(_)
        | AggResult::DateRange(_)
        | AggResult::IpRange(_)
        | AggResult::Composite(_)
        | AggResult::Filter(_)
        | AggResult::Filters(_)
        | AggResult::Missing(_)
        | AggResult::Global(_)
        | AggResult::Sampler(_)
        | AggResult::DiversifiedSampler(_)
        | AggResult::GeoDistance(_)
        | AggResult::GeohashGrid(_)
        | AggResult::GeotileGrid(_)
        | AggResult::GeohexGrid(_)
        | AggResult::ScriptedMetric(_)
        | AggResult::Nested(_)
        | AggResult::ReverseNested(_)
        | AggResult::Children(_)
        | AggResult::Parent(_)
        | AggResult::Pipeline(_) => None,
    }
}

pub(crate) fn compare_bucket_keys(a: &BucketKey, b: &BucketKey) -> Ordering {
    match (a, b) {
        (BucketKey::String(x), BucketKey::String(y)) => {
            if let (Ok(ip_x), Ok(ip_y)) =
                (x.parse::<std::net::IpAddr>(), y.parse::<std::net::IpAddr>())
            {
                match (ip_x, ip_y) {
                    (std::net::IpAddr::V4(vx), std::net::IpAddr::V4(vy)) => {
                        vx.octets().cmp(&vy.octets())
                    }
                    (std::net::IpAddr::V6(vx), std::net::IpAddr::V6(vy)) => {
                        vx.octets().cmp(&vy.octets())
                    }
                    (std::net::IpAddr::V4(_), std::net::IpAddr::V6(_)) => Ordering::Less,
                    (std::net::IpAddr::V6(_), std::net::IpAddr::V4(_)) => Ordering::Greater,
                }
            } else {
                x.cmp(y)
            }
        }
        (BucketKey::Integer(x), BucketKey::Integer(y)) => x.cmp(y),
        (BucketKey::Unsigned(x), BucketKey::Unsigned(y)) => x.cmp(y),
        (BucketKey::Bool(x), BucketKey::Bool(y)) => x.cmp(y),
        (BucketKey::Float(x), BucketKey::Float(y)) => x.total_cmp(y),
        _ => a.as_filter_string().cmp(&b.as_filter_string()),
    }
}

pub(crate) fn compare_opt_f64(a: Option<f64>, b: Option<f64>, dir: TermsOrderDir) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) => match dir {
            TermsOrderDir::Asc => x.total_cmp(&y),
            TermsOrderDir::Desc => y.total_cmp(&x),
        },
        // Place missing/null metric values after present values.
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

pub(crate) fn compare_terms_buckets(
    a: &TermsBucket,
    b: &TermsBucket,
    criteria: &[TermsOrderCriterion],
) -> Ordering {
    if criteria.is_empty() {
        return b
            .doc_count
            .cmp(&a.doc_count)
            .then_with(|| compare_bucket_keys(&a.key, &b.key));
    }
    for c in criteria {
        let ord = match (&c.key, c.dir) {
            (TermsOrderKey::Count, TermsOrderDir::Desc) => b.doc_count.cmp(&a.doc_count),
            (TermsOrderKey::Count, TermsOrderDir::Asc) => a.doc_count.cmp(&b.doc_count),
            (TermsOrderKey::Key, TermsOrderDir::Asc) => compare_bucket_keys(&a.key, &b.key),
            (TermsOrderKey::Key, TermsOrderDir::Desc) => compare_bucket_keys(&b.key, &a.key),
            (TermsOrderKey::SubAgg(path), dir) => {
                let av = resolve_sub_agg_metric(&a.sub_aggs, path);
                let bv = resolve_sub_agg_metric(&b.sub_aggs, path);
                compare_opt_f64(av, bv, dir)
            }
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    compare_bucket_keys(&a.key, &b.key)
}

pub(crate) fn sort_terms_buckets(buckets: &mut [TermsBucket], criteria: &[TermsOrderCriterion]) {
    buckets.sort_by(|a, b| compare_terms_buckets(a, b, criteria));
}

/// Executes a `terms` aggregation across `segments` using Streaming K-Way Merge for sorted
/// keyword fields and `hashbrown` with `AggMemoryTracker` for numeric/boolean fields.
#[allow(clippy::too_many_arguments)]
pub fn execute_terms_agg(
    spec: &TermsAggSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
) -> QuorixResult<TermsResult> {
    execute_terms_agg_matched(spec, sub_aggs, segments, sec, ctx, tracker, fill_mask, None)
}

/// [`execute_terms_agg`] that additionally reads matches straight from `matches` (when given) in
/// its parallel paths instead of materialising per-window masks from `fill_mask`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_terms_agg_matched(
    spec: &TermsAggSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    matches: Option<&MatchSource>,
) -> QuorixResult<TermsResult> {
    if spec.field == "_index" && ctx.has_index_names() {
        return execute_index_terms(spec, sub_aggs, segments, sec, ctx, fill_mask);
    }
    if !spec.field.is_empty() {
        crate::range_values::reject_range_field(segments, &spec.field, sec, "terms")?;
    }
    let allow_zero = sec.can_use_min_doc_count_zero();
    let min_doc_count = effective_final_min_doc_count(spec, allow_zero);
    let filters = CompiledFilterPair::compile(spec)?;

    // Determine column kind from the first segment exposing the field.
    let mut detected_kind: Option<ColumnKind> = None;
    for segment in segments {
        if let Some(dv) = segment
            .field_id_by_name(&spec.field, sec)
            .and_then(|fid| segment.agg_doc_values(fid, sec))
        {
            detected_kind = Some(dv.column_kind());
            break;
        }
    }

    let Some(col_kind) = detected_kind else {
        // Field absent in all segments: the value of a `constant_keyword` field counts for every
        // document, other documents only fill the `missing` bucket when it is configured.
        let mut missing_count = 0_u64;
        let mut constants: BTreeMap<String, u64> = BTreeMap::new();
        let mut mask = SelectionMask::new_empty();
        for (seg_idx, segment) in segments.iter().enumerate() {
            let constant = segment
                .constant_keywords(sec)
                .into_iter()
                .find(|(field, _)| *field == spec.field)
                .map(|(_, value)| value);
            if constant.is_none() && spec.missing.is_none() {
                continue;
            }
            let max_doc = segment.effective_live_docs(sec).max_doc();
            let mut count = 0_u64;
            let mut base_doc = 0_u32;
            while base_doc < max_doc {
                mask.clear_all();
                fill_mask(seg_idx, base_doc, &mut mask);
                let remaining = (max_doc - base_doc) as usize;
                if remaining < MICRO_BATCH_DOCS {
                    mask.mask_tail(remaining);
                }
                if !mask.is_empty() {
                    let (_, active) = effective_mask_1024(segment.as_ref(), sec, base_doc, &mask);
                    count += u64::from(active);
                }
                let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                    break;
                };
                base_doc = next;
            }
            match constant {
                Some(value) => *constants.entry(value).or_insert(0) += count,
                None => missing_count += count,
            }
        }
        let mut found: Vec<(BucketKey, u64)> = constants
            .into_iter()
            .filter(|(_, count)| *count > 0)
            .map(|(value, count)| (BucketKey::String(value), count))
            .collect();
        found.sort_by_key(|a| Reverse(a.1));
        if let Some(ref missing_val) = spec.missing {
            found.push((missing_val.to_bucket_key(), missing_count));
        }
        let single = found.len() == 1;
        let mut buckets = Vec::new();
        let mut sum_other = 0_u64;
        for (key, count) in found {
            if count < min_doc_count || !filters.accepts(&key.as_filter_string()) {
                continue;
            }
            if buckets.len() >= spec.size {
                sum_other += count;
                continue;
            }
            let mut bucket = TermsBucket {
                key,
                key_as_string: None,
                doc_count: count,
                doc_count_error_upper_bound: spec.show_term_doc_count_error.then_some(0),
                sub_aggs: BTreeMap::new(),
            };
            if single && !sub_aggs.is_empty() {
                bucket.sub_aggs = execute_sub_aggs(sub_aggs, segments, sec, ctx, &mut *fill_mask)?;
            }
            buckets.push(bucket);
        }
        return Ok(TermsResult {
            doc_count_error_upper_bound: 0,
            sum_other_doc_count: sum_other,
            buckets,
        });
    };

    if col_kind == ColumnKind::SortedKeyword {
        execute_keyword_terms(
            spec,
            sub_aggs,
            segments,
            sec,
            ctx,
            tracker,
            fill_mask,
            matches,
            allow_zero,
            min_doc_count,
            &filters,
        )
    } else {
        execute_numeric_terms(
            spec,
            sub_aggs,
            col_kind,
            segments,
            sec,
            ctx,
            tracker,
            fill_mask,
            matches,
            min_doc_count,
            &filters,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_keyword_terms(
    spec: &TermsAggSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    matches: Option<&MatchSource>,
    allow_zero: bool,
    min_doc_count: u64,
    filters: &CompiledFilterPair,
) -> QuorixResult<TermsResult> {
    let track_missing = spec.missing.is_some();
    let emit_zero = allow_zero && spec.min_doc_count == 0;
    let use_sub_agg_order = has_sub_agg_order(spec) && !sub_aggs.is_empty();
    let _breadth_first = should_use_breadth_first(spec, sub_aggs);

    // Phase 1: Per-segment local ordinal counting (zero hash lookups when non-DLS).
    let mut seg_counts: Vec<Option<SegmentKeywordCounts>> = Vec::with_capacity(segments.len());
    let mut total_missing = 0_u64;

    if should_parallelize(segments, sec) {
        let owned_source;
        let source: &MatchSource = match matches {
            Some(m) => m,
            None => {
                owned_source = MatchSource::from_fill_mask(segments, sec, fill_mask);
                &owned_source
            }
        };
        let results = parallel_map_indices(segments.len(), |seg_idx| {
            let seg_matches = matches_or_none(source, seg_idx);
            if seg_matches.is_empty() {
                return Ok((None, 0_u64));
            }
            let mut cursor = seg_matches.cursor();
            let segment = segments[seg_idx].as_ref();
            let max_doc = segment.effective_live_docs(sec).max_doc();
            if max_doc == 0 {
                return Ok((None, 0_u64));
            }
            let dv_opt = segment
                .field_id_by_name(&spec.field, sec)
                .and_then(|fid| segment.agg_doc_values(fid, sec));
            let mut local_tracker = AggMemoryTracker::new(ctx.breaker());
            let Some(dv) = dv_opt else {
                let mut missing = 0_u64;
                if track_missing {
                    let mut window_mask = SelectionMask::new_empty();
                    for win_idx in 0..(max_doc as usize).div_ceil(MICRO_BATCH_DOCS) {
                        let base_doc = (win_idx as u32) * MICRO_BATCH_DOCS as u32;
                        if !cursor.fill(base_doc, max_doc, &mut window_mask) {
                            continue;
                        }
                        let (_, active) = effective_mask_1024(segment, sec, base_doc, &window_mask);
                        missing = missing.saturating_add(u64::from(active));
                    }
                }
                return Ok((None, missing));
            };
            let mut planned = |_seg: usize, base_doc: u32, mask: &mut SelectionMask| {
                cursor.fill(base_doc, max_doc, mask);
            };
            let (counts, seg_missing) = count_segment_keyword_ordinals(
                seg_idx,
                segment,
                &dv,
                sec,
                &mut local_tracker,
                &mut planned,
                track_missing,
            )?;
            Ok((Some(counts), seg_missing))
        });
        for result in results {
            let (counts, seg_missing) = result?;
            total_missing = total_missing.saturating_add(seg_missing);
            if let Some(SegmentKeywordCounts::Dense { counts, .. }) = &counts {
                tracker.reserve(
                    (counts.len() as u64).saturating_mul(core::mem::size_of::<u64>() as u64),
                )?;
            }
            seg_counts.push(counts);
        }
    } else {
        for (seg_idx, segment) in segments.iter().enumerate() {
            let max_doc = segment.effective_live_docs(sec).max_doc();
            if max_doc == 0 {
                seg_counts.push(None);
                continue;
            }
            let dv_opt = segment
                .field_id_by_name(&spec.field, sec)
                .and_then(|fid| segment.agg_doc_values(fid, sec));
            let Some(dv) = dv_opt else {
                if track_missing {
                    let mut mask = SelectionMask::new_empty();
                    let mut base_doc = 0_u32;
                    while base_doc < max_doc {
                        mask.clear_all();
                        fill_mask(seg_idx, base_doc, &mut mask);
                        let remaining = (max_doc - base_doc) as usize;
                        if remaining < MICRO_BATCH_DOCS {
                            mask.mask_tail(remaining);
                        }
                        if !mask.is_empty() {
                            let (_, active) =
                                effective_mask_1024(segment.as_ref(), sec, base_doc, &mask);
                            total_missing += u64::from(active);
                        }
                        let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                            break;
                        };
                        base_doc = next;
                    }
                }
                seg_counts.push(None);
                continue;
            };
            let (counts, seg_missing) = count_segment_keyword_ordinals(
                seg_idx,
                segment.as_ref(),
                &dv,
                sec,
                tracker,
                fill_mask,
                track_missing,
            )?;
            total_missing += seg_missing;
            seg_counts.push(Some(counts));
        }
    }

    // Build segment streams backed by borrowed ScopedDocValues.
    enum AnyStream<'a> {
        Dense(Box<DenseKeywordStream<'a>>),
        Sparse(VecTermStream),
    }

    impl SortedTermStream for AnyStream<'_> {
        fn next_term(&mut self, out_term: &mut Vec<u8>) -> QuorixResult<Option<u64>> {
            match self {
                Self::Dense(s) => s.next_term(out_term),
                Self::Sparse(s) => s.next_term(out_term),
            }
        }
    }

    let mut streams: Vec<AnyStream<'_>> = Vec::with_capacity(segments.len());
    let mut stream_owners: Vec<usize> = Vec::with_capacity(segments.len());
    for (seg_idx, (segment, counts_opt)) in segments.iter().zip(seg_counts).enumerate() {
        let Some(counts) = counts_opt else {
            continue;
        };
        match counts {
            SegmentKeywordCounts::Dense { counts, term_count } => {
                if let Some(dv) = segment
                    .field_id_by_name(&spec.field, sec)
                    .and_then(|fid| segment.agg_doc_values(fid, sec))
                {
                    streams.push(AnyStream::Dense(Box::new(DenseKeywordStream {
                        dv,
                        counts,
                        next_ord: 0,
                        term_count,
                        emit_zero_count: emit_zero,
                    })));
                    stream_owners.push(ctx.owner(seg_idx));
                }
            }
            SegmentKeywordCounts::Sparse { entries } => {
                streams.push(AnyStream::Sparse(VecTermStream { entries, pos: 0 }));
                stream_owners.push(ctx.owner(seg_idx));
            }
        }
    }

    // If ordering by a sub-agg metric, we must retain all qualifying buckets to evaluate their
    // sub-aggs before final sorting & truncation.
    let mut merge_spec = spec.clone();
    if use_sub_agg_order {
        merge_spec.size = usize::MAX;
        merge_spec.shard_size = Some(usize::MAX);
    }

    let shard_size = spec.effective_shard_size();
    // The most terms that one index has.
    let (mut result, mut sent) = if stream_owners.iter().any(|&owner| owner != stream_owners[0]) {
        merge_per_index(streams, &stream_owners, &merge_spec, allow_zero)?
    } else {
        let (result, stats) = streaming_kway_merge_streams(&mut streams, &merge_spec, allow_zero)?;
        (result, stats.qualifying_terms as usize)
    };

    // Merge optional `missing` bucket into results; a real term equal to the `missing` value
    // shares its bucket.
    let mut missing_idx: Option<usize> = None;
    let mut missing_merged = false;
    if let Some(ref missing_val) = spec.missing {
        let mkey = missing_val.to_bucket_key();
        let existing = result.buckets.iter().position(|b| b.key == mkey);
        if (existing.is_some() || total_missing >= min_doc_count)
            && filters.accepts(&mkey.as_filter_string())
        {
            if let Some(pos) = existing {
                result.buckets[pos].doc_count =
                    result.buckets[pos].doc_count.saturating_add(total_missing);
                missing_merged = true;
            } else {
                sent += 1;
                result.buckets.push(TermsBucket {
                    key: mkey.clone(),
                    key_as_string: None,
                    doc_count: total_missing,
                    doc_count_error_upper_bound: spec.show_term_doc_count_error.then_some(0),
                    sub_aggs: BTreeMap::new(),
                });
            }
            if !use_sub_agg_order {
                sort_terms_buckets(&mut result.buckets, &spec.order);
                if result.buckets.len() > spec.size {
                    let dropped = result.buckets.split_off(spec.size);
                    for d in dropped {
                        result.sum_other_doc_count =
                            result.sum_other_doc_count.saturating_add(d.doc_count);
                    }
                }
            }
            missing_idx = result.buckets.iter().position(|b| b.key == mkey);
        }
    }

    // Pass 2: Evaluate sub-aggs ONLY for winning buckets (or all qualifying when ordering by sub-agg).
    if !sub_aggs.is_empty() && !result.buckets.is_empty() {
        evaluate_sub_aggs_for_keyword_buckets(
            &spec.field,
            &mut result.buckets,
            sub_aggs,
            segments,
            sec,
            ctx,
            tracker,
            fill_mask,
            missing_idx,
            missing_merged,
        )?;
        if use_sub_agg_order {
            sort_terms_buckets(&mut result.buckets, &spec.order);
            if result.buckets.len() > spec.size {
                let dropped = result.buckets.split_off(spec.size);
                for d in dropped {
                    result.sum_other_doc_count =
                        result.sum_other_doc_count.saturating_add(d.doc_count);
                }
            }
        }
    }

    Ok(with_shard_error(result, spec, sent, shard_size))
}

/// The result of terms that are counted exactly, with the error bound that OpenSearch shows when
/// the index with the most terms has `sent` of them.
fn with_shard_error(
    mut result: TermsResult,
    spec: &TermsAggSpec,
    sent: usize,
    shard_size: usize,
) -> TermsResult {
    if has_unbounded_error(&spec.order, sent, shard_size) {
        result.doc_count_error_upper_bound = UNBOUNDED_ERROR;
        if spec.show_term_doc_count_error {
            for bucket in &mut result.buckets {
                bucket.doc_count_error_upper_bound = Some(UNBOUNDED_ERROR);
            }
        }
    }
    result
}

/// Merges the term streams of every index on its own, so that each index keeps `shard_size`
/// terms, and adds the counts of the indices. A term that an index dropped is missing from
/// that index's count, which the error bound of the result accounts for.
fn merge_per_index<S: SortedTermStream>(
    streams: Vec<S>,
    owners: &[usize],
    spec: &TermsAggSpec,
    allow_zero: bool,
) -> QuorixResult<(TermsResult, usize)> {
    let mut groups: BTreeMap<usize, Vec<S>> = BTreeMap::new();
    for (stream, &owner) in streams.into_iter().zip(owners) {
        groups.entry(owner).or_default().push(stream);
    }
    // Every index returns its best `shard_size` terms.
    let mut per_index_spec = spec.clone();
    per_index_spec.size = spec.effective_shard_size();
    // Only the shard minimum prunes an index; `min_doc_count` applies to the summed counts.
    let shard_min = spec
        .shard_min_doc_count
        .unwrap_or(0)
        .min(spec.min_doc_count);
    per_index_spec.min_doc_count = shard_min;
    per_index_spec.shard_min_doc_count = Some(shard_min);
    let final_min = effective_final_min_doc_count(spec, allow_zero);
    // No order means the most frequent terms first.
    let by_count_desc = spec.order.first().is_none_or(|criterion| {
        criterion.key == TermsOrderKey::Count && criterion.dir == TermsOrderDir::Desc
    });
    let mut counts: BTreeMap<String, (u64, Vec<usize>)> = BTreeMap::new();
    let mut sum_other_doc_count = 0_u64;
    let mut most_terms = 0_usize;
    // Per index: the count of its last term when its list is full, else `None`. A full list may
    // have dropped nothing, but a reduce that only sees the list cannot know that.
    let mut cut_at: Vec<Option<i64>> = Vec::with_capacity(groups.len());
    for (position, mut group) in groups.into_values().enumerate() {
        let (result, _) = streaming_kway_merge_streams(&mut group, &per_index_spec, allow_zero)?;
        most_terms = most_terms.max(result.buckets.len());
        sum_other_doc_count = sum_other_doc_count.saturating_add(result.sum_other_doc_count);
        cut_at.push((result.buckets.len() >= per_index_spec.size).then(|| {
            result
                .buckets
                .last()
                .map_or(0, |b| b.doc_count.cast_signed())
        }));
        for bucket in result.buckets {
            let BucketKey::String(key) = bucket.key else {
                continue;
            };
            let entry = counts.entry(key).or_default();
            entry.0 = entry.0.saturating_add(bucket.doc_count);
            entry.1.push(position);
        }
    }
    let mut buckets: Vec<TermsBucket> = counts
        .into_iter()
        .map(|(key, (doc_count, seen_in))| {
            let missing_in: i64 = cut_at
                .iter()
                .enumerate()
                .filter(|(position, _)| !seen_in.contains(position))
                .filter_map(|(_, cut)| *cut)
                .sum();
            TermsBucket {
                key: BucketKey::String(key),
                key_as_string: None,
                doc_count,
                doc_count_error_upper_bound: spec
                    .show_term_doc_count_error
                    .then_some(if by_count_desc { missing_in } else { 0 }),
                sub_aggs: BTreeMap::new(),
            }
        })
        .collect();
    buckets.retain(|bucket| bucket.doc_count >= final_min);
    sort_terms_buckets(&mut buckets, &spec.order);
    if buckets.len() > spec.size {
        for dropped in buckets.split_off(spec.size) {
            sum_other_doc_count = sum_other_doc_count.saturating_add(dropped.doc_count);
        }
    }
    let doc_count_error_upper_bound = if by_count_desc {
        cut_at.iter().flatten().sum()
    } else {
        0
    };
    let result = TermsResult {
        doc_count_error_upper_bound,
        sum_other_doc_count,
        buckets,
    };
    Ok((result, most_terms))
}

/// Converts a `missing` substitution into the key domain of `col_kind`, keeping it as a literal
/// bucket when it does not convert.
pub(crate) fn missing_bucket_key(missing: &TermsMissing, col_kind: ColumnKind) -> BucketKey {
    missing_numeric_key(missing, col_kind)
        .map_or_else(|| missing.to_bucket_key(), NumericBucketKey::to_bucket_key)
}

/// Visits every numeric/date/boolean value present in `segment` (for `min_doc_count: 0`).
pub(crate) fn for_each_uncounted_numeric_key(
    segment: &dyn SegmentReader,
    field: &str,
    sec: &SecurityContext,
    mut on_key: impl FnMut(BucketKey),
) -> QuorixResult<()> {
    let mut counts = HashMap::new();
    add_uncounted_numbers(segment, field, sec, false, &mut counts)?;
    for k in counts.into_keys() {
        if let AnyBucketKey::Numeric(nk) = k {
            on_key(nk.to_bucket_key());
        }
    }
    Ok(())
}

/// Converts a `missing` substitution into the key domain of a numeric, date or boolean column;
/// `None` keeps it as a separate literal bucket.
fn missing_numeric_key(missing: &TermsMissing, col_kind: ColumnKind) -> Option<NumericBucketKey> {
    match col_kind {
        ColumnKind::Boolean => match missing {
            TermsMissing::Bool(b) => Some(NumericBucketKey::Bool(*b)),
            TermsMissing::String(s) => match s.as_str() {
                "true" => Some(NumericBucketKey::Bool(true)),
                "false" => Some(NumericBucketKey::Bool(false)),
                _ => None,
            },
            TermsMissing::Integer(v) if *v == 0 || *v == 1 => Some(NumericBucketKey::Bool(*v == 1)),
            _ => None,
        },
        ColumnKind::DateMillis => date_missing_millis(missing).map(NumericBucketKey::DateMillis),
        ColumnKind::NumericI64 => match missing {
            TermsMissing::Integer(v) => Some(NumericBucketKey::I64(*v)),
            TermsMissing::String(s) => s.trim().parse::<i64>().ok().map(NumericBucketKey::I64),
            _ => None,
        },
        ColumnKind::NumericU64 => match missing {
            TermsMissing::Integer(v) => u64::try_from(*v).ok().map(NumericBucketKey::U64),
            TermsMissing::String(s) => s.trim().parse::<u64>().ok().map(NumericBucketKey::U64),
            _ => None,
        },
        ColumnKind::NumericF64 => match missing {
            TermsMissing::Integer(v) => Some(NumericBucketKey::from_f64(*v as f64)),
            TermsMissing::Float(v) => Some(NumericBucketKey::from_f64(*v)),
            TermsMissing::String(s) => s.trim().parse::<f64>().ok().map(NumericBucketKey::from_f64),
            TermsMissing::Bool(_) => None,
        },
        ColumnKind::SortedKeyword => None,
    }
}

/// The key that a term has in a column of `kind`, when `key` comes from an index whose column has
/// another kind, or from one without the field, where the `missing` value stays as it was written.
pub(crate) fn key_of_kind(
    key: &BucketKey,
    kind: ColumnKind,
    missing: Option<&TermsMissing>,
) -> Option<BucketKey> {
    match (kind, key) {
        (ColumnKind::NumericF64, BucketKey::Integer(v)) => Some(BucketKey::Float(*v as f64)),
        (ColumnKind::NumericF64, BucketKey::Unsigned(v)) => Some(BucketKey::Float(*v as f64)),
        (ColumnKind::NumericU64, BucketKey::Integer(v)) => {
            u64::try_from(*v).ok().map(BucketKey::Unsigned)
        }
        (ColumnKind::SortedKeyword, _) => None,
        (_, BucketKey::String(_) | BucketKey::Bool(_)) => missing
            .filter(|m| m.to_bucket_key() == *key)
            .and_then(|m| missing_numeric_key(m, kind))
            .map(NumericBucketKey::to_bucket_key),
        _ => None,
    }
}

/// `key_as_string` of a term of a column of `kind`.
pub(crate) fn key_text(
    key: &BucketKey,
    kind: ColumnKind,
    date_format: Option<&str>,
) -> Option<String> {
    let BucketKey::Integer(v) = key else {
        return None;
    };
    match kind {
        ColumnKind::Boolean => NumericBucketKey::Bool(*v != 0),
        ColumnKind::DateMillis => NumericBucketKey::DateMillis(*v),
        _ => return None,
    }
    .key_as_string(date_format)
}

fn date_missing_millis(missing: &TermsMissing) -> Option<i64> {
    match missing {
        TermsMissing::Integer(v) => Some(*v),
        TermsMissing::String(s) => quorix_index::parse_explicit_date_str(s),
        _ => None,
    }
}

/// Adds every value of a numeric column of `segment` to `counts`, without counting it.
fn add_uncounted_numbers(
    segment: &dyn SegmentReader,
    field: &str,
    sec: &SecurityContext,
    unify_f64: bool,
    counts: &mut HashMap<AnyBucketKey, u64>,
) -> QuorixResult<()> {
    let Some(dv) = segment
        .field_id_by_name(field, sec)
        .and_then(|fid| segment.agg_doc_values(fid, sec))
    else {
        return Ok(());
    };
    let mut add = |key: NumericBucketKey| {
        counts.entry(AnyBucketKey::Numeric(key)).or_insert(0);
    };
    let max_doc = segment.effective_live_docs(sec).max_doc();
    let mut mask = SelectionMask::new_empty();
    for base_doc in (0..max_doc).step_by(MICRO_BATCH_DOCS) {
        mask.set_all();
        let remaining = (max_doc - base_doc) as usize;
        if remaining < MICRO_BATCH_DOCS {
            mask.mask_tail(remaining);
        }
        let (eff_mask, _) = effective_mask_1024(segment, sec, base_doc, &mask);
        match dv.column_kind() {
            kind @ (ColumnKind::NumericI64 | ColumnKind::DateMillis) => {
                dv.for_each_batch_1024_i64(base_doc, &eff_mask, |_, vals| {
                    for &v in vals {
                        add(if unify_f64 {
                            NumericBucketKey::from_f64(v as f64)
                        } else if kind == ColumnKind::DateMillis {
                            NumericBucketKey::DateMillis(v)
                        } else {
                            NumericBucketKey::I64(v)
                        });
                    }
                })?;
            }
            ColumnKind::NumericU64 => {
                dv.for_each_batch_1024_u64(base_doc, &eff_mask, |_, vals| {
                    for &v in vals {
                        add(if unify_f64 {
                            NumericBucketKey::from_f64(v as f64)
                        } else {
                            NumericBucketKey::U64(v)
                        });
                    }
                })?;
            }
            ColumnKind::NumericF64 => {
                dv.for_each_batch_1024_f64(base_doc, &eff_mask, |_, vals| {
                    for &v in vals {
                        add(NumericBucketKey::from_f64(v));
                    }
                })?;
            }
            ColumnKind::Boolean => {
                dv.for_each_batch_1024_bool(base_doc, &eff_mask, |_, vals| {
                    for &v in vals {
                        add(NumericBucketKey::Bool(v));
                    }
                })?;
            }
            ColumnKind::SortedKeyword => {}
        }
    }
    Ok(())
}

const NUMERIC_DIRECT_SLOTS: usize = 256;

/// Stack-backed direct-mapped counter for single-valued numeric `terms` aggregations.
///
/// Low-cardinality fields (such as HTTP status codes) accumulate purely in a 4 KiB L1-resident
/// stack table with zero heap allocations and zero hashing per lookup after the first hit.
/// Collisions pin the incumbent slot and spill directly to a breaker-tracked `HashMap` so hot
/// keys never thrash.
struct DirectNumericCounts {
    keys: [u64; NUMERIC_DIRECT_SLOTS],
    counts: [u64; NUMERIC_DIRECT_SLOTS],
    occupied: [u64; NUMERIC_DIRECT_SLOTS / 64],
    overflow: HashMap<u64, u64>,
    reserved_keys: usize,
}

impl DirectNumericCounts {
    const ENTRY_BYTES: u64 = (core::mem::size_of::<u64>() * 2 + 8) as u64;

    fn new() -> Self {
        Self {
            keys: [0_u64; NUMERIC_DIRECT_SLOTS],
            counts: [0_u64; NUMERIC_DIRECT_SLOTS],
            occupied: [0_u64; NUMERIC_DIRECT_SLOTS / 64],
            overflow: HashMap::new(),
            reserved_keys: 0,
        }
    }

    #[inline(always)]
    fn inc(&mut self, key: u64, tracker: &mut AggMemoryTracker<'_>) -> QuorixResult<()> {
        self.add(key, 1, tracker)
    }

    #[inline(always)]
    fn add(
        &mut self,
        key: u64,
        delta: u64,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<()> {
        let idx = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize;
        let word = idx >> 6;
        let bit = 1_u64 << (idx & 63);
        let occ = self.occupied[word];
        if occ & bit != 0 {
            if self.keys[idx] == key {
                self.counts[idx] += delta;
                return Ok(());
            }
            return self.add_overflow(key, delta, tracker);
        }
        self.occupied[word] = occ | bit;
        self.keys[idx] = key;
        self.counts[idx] = delta;
        Ok(())
    }

    #[cold]
    fn add_overflow(
        &mut self,
        key: u64,
        delta: u64,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<()> {
        *self.overflow.entry(key).or_insert(0) += delta;
        if self.overflow.len() > self.reserved_keys {
            let growth = (self.overflow.len() - self.reserved_keys) as u64;
            tracker.reserve(growth.saturating_mul(Self::ENTRY_BYTES))?;
            self.reserved_keys = self.overflow.len();
        }
        Ok(())
    }

    fn finish(mut self) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = Vec::with_capacity(self.overflow.len() + 16);
        for (word_idx, mut word) in self.occupied.into_iter().enumerate() {
            let base = word_idx << 6;
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                let idx = base + bit;
                out.push((self.keys[idx], self.counts[idx]));
                word &= word - 1;
            }
        }
        out.extend(self.overflow.drain());
        out
    }
}

#[inline]
fn raw_key_to_bucket_key(raw: u64, kind: ColumnKind, unify_f64: bool) -> AnyBucketKey {
    if unify_f64 {
        return AnyBucketKey::Numeric(NumericBucketKey::F64Bits(raw));
    }
    let nk = match kind {
        ColumnKind::NumericI64 => NumericBucketKey::I64(raw as i64),
        ColumnKind::DateMillis => NumericBucketKey::DateMillis(raw as i64),
        ColumnKind::NumericU64 => NumericBucketKey::U64(raw),
        ColumnKind::NumericF64 => NumericBucketKey::F64Bits(raw),
        ColumnKind::Boolean => NumericBucketKey::Bool(raw != 0),
        ColumnKind::SortedKeyword => unreachable!("keyword columns use execute_keyword_terms"),
    };
    AnyBucketKey::Numeric(nk)
}

#[inline]
fn accumulate_batch_i64(
    table: &mut DirectNumericCounts,
    presence: &[u64; MICRO_BATCH_WORDS],
    vals: &[i64; MICRO_BATCH_DOCS],
    unify_f64: bool,
    tracker: &mut AggMemoryTracker<'_>,
) -> QuorixResult<()> {
    for (word_idx, &w_bits) in presence.iter().enumerate() {
        let base = word_idx << 6;
        if w_bits == u64::MAX {
            if unify_f64 {
                for &v in &vals[base..base + 64] {
                    table.inc((v as f64).to_bits(), tracker)?;
                }
            } else {
                for &v in &vals[base..base + 64] {
                    table.inc(v as u64, tracker)?;
                }
            }
            continue;
        }
        let mut w = w_bits;
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            let v = vals[base + bit];
            let k = if unify_f64 {
                (v as f64).to_bits()
            } else {
                v as u64
            };
            table.inc(k, tracker)?;
            w &= w - 1;
        }
    }
    Ok(())
}

#[inline]
fn accumulate_batch_u64(
    table: &mut DirectNumericCounts,
    presence: &[u64; MICRO_BATCH_WORDS],
    vals: &[u64; MICRO_BATCH_DOCS],
    unify_f64: bool,
    tracker: &mut AggMemoryTracker<'_>,
) -> QuorixResult<()> {
    for (word_idx, &w_bits) in presence.iter().enumerate() {
        let base = word_idx << 6;
        if w_bits == u64::MAX {
            if unify_f64 {
                for &v in &vals[base..base + 64] {
                    table.inc((v as f64).to_bits(), tracker)?;
                }
            } else {
                for &v in &vals[base..base + 64] {
                    table.inc(v, tracker)?;
                }
            }
            continue;
        }
        let mut w = w_bits;
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            let v = vals[base + bit];
            let k = if unify_f64 { (v as f64).to_bits() } else { v };
            table.inc(k, tracker)?;
            w &= w - 1;
        }
    }
    Ok(())
}

#[inline]
fn accumulate_batch_f64(
    table: &mut DirectNumericCounts,
    presence: &[u64; MICRO_BATCH_WORDS],
    vals: &[f64; MICRO_BATCH_DOCS],
    tracker: &mut AggMemoryTracker<'_>,
) -> QuorixResult<()> {
    for (word_idx, &w_bits) in presence.iter().enumerate() {
        let base = word_idx << 6;
        if w_bits == u64::MAX {
            for &v in &vals[base..base + 64] {
                table.inc(v.to_bits(), tracker)?;
            }
            continue;
        }
        let mut w = w_bits;
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            table.inc(vals[base + bit].to_bits(), tracker)?;
            w &= w - 1;
        }
    }
    Ok(())
}

#[inline]
fn accumulate_batch_bool(
    table: &mut DirectNumericCounts,
    presence: &[u64; MICRO_BATCH_WORDS],
    vals: &[bool; MICRO_BATCH_DOCS],
    tracker: &mut AggMemoryTracker<'_>,
) -> QuorixResult<()> {
    for (word_idx, &w_bits) in presence.iter().enumerate() {
        let base = word_idx << 6;
        if w_bits == u64::MAX {
            for &v in &vals[base..base + 64] {
                table.inc(u64::from(v), tracker)?;
            }
            continue;
        }
        let mut w = w_bits;
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            table.inc(u64::from(vals[base + bit]), tracker)?;
            w &= w - 1;
        }
    }
    Ok(())
}

struct SegmentNumericCounts {
    kind: ColumnKind,
    entries: Vec<(u64, u64)>,
    missing: u64,
}

#[allow(clippy::too_many_arguments)]
fn count_segment_numeric_single_valued(
    seg_idx: usize,
    segment: &dyn SegmentReader,
    dv: &ScopedDocValues<'_>,
    sec: &SecurityContext,
    unify_f64: bool,
    track_missing: bool,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    seg_matches: Option<&SegmentMatches>,
) -> QuorixResult<SegmentNumericCounts> {
    let max_doc = segment.effective_live_docs(sec).max_doc();
    let kind = dv.column_kind();
    let mut mask = SelectionMask::new_empty();
    let mut presence = [0_u64; MICRO_BATCH_WORDS];
    let mut table = DirectNumericCounts::new();
    let mut missing = 0_u64;
    let mut base_doc = 0_u32;

    if let Some(m) = seg_matches
        && m.is_empty()
    {
        return Ok(SegmentNumericCounts {
            kind,
            entries: table.finish(),
            missing: 0,
        });
    }

    match kind {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            if seg_matches.is_some_and(SegmentMatches::is_all) && dv.is_all_live() {
                let mut pending_err: Option<QuorixError> = None;
                if let Some(present) = dv.accumulate_segment_terms_i64(|v, count| {
                    if pending_err.is_some() {
                        return;
                    }
                    let k = if unify_f64 {
                        (v as f64).to_bits()
                    } else {
                        v as u64
                    };
                    if let Err(err) = table.add(k, count, tracker) {
                        pending_err = Some(err);
                    }
                })? {
                    if let Some(err) = pending_err {
                        return Err(err);
                    }
                    if track_missing {
                        missing = u64::from(max_doc).saturating_sub(present);
                    }
                    return Ok(SegmentNumericCounts {
                        kind,
                        entries: table.finish(),
                        missing,
                    });
                }
            }

            let mut vals = [0_i64; MICRO_BATCH_DOCS];
            let block_cursor = seg_matches.map(SegmentMatches::cursor);
            let all_live = dv.is_all_live();
            let all_ones_mask = [u64::MAX; MICRO_BATCH_WORDS];
            let block_count = (max_doc as usize).div_ceil(4096);
            if let Some(mut cursor) = block_cursor {
                for block_idx in 0..block_count {
                    let block_base = (block_idx as u32) * 4096;
                    let block_valid = (max_doc - block_base).min(4096);
                    if all_live && cursor.block_is_all(block_base, max_doc) {
                        let mut pending_err: Option<QuorixError> = None;
                        if let Some(present) =
                            dv.accumulate_block_terms_i64(block_idx, |v, count| {
                                if pending_err.is_some() {
                                    return;
                                }
                                let k = if unify_f64 {
                                    (v as f64).to_bits()
                                } else {
                                    v as u64
                                };
                                if let Err(err) = table.add(k, count, tracker) {
                                    pending_err = Some(err);
                                }
                            })?
                        {
                            if let Some(err) = pending_err {
                                return Err(err);
                            }
                            if track_missing {
                                missing = missing
                                    .saturating_add(u64::from(block_valid).saturating_sub(present));
                            }
                            continue;
                        }
                    }
                    for sub in 0..4_u32 {
                        let doc = block_base + sub * MICRO_BATCH_DOCS as u32;
                        if doc >= max_doc {
                            break;
                        }
                        let win_state = cursor.fill_or_all(doc, max_doc, &mut mask);
                        if matches!(win_state, crate::match_source::WindowMatch::Empty) {
                            continue;
                        }
                        let caller_words =
                            if matches!(win_state, crate::match_source::WindowMatch::All) {
                                &all_ones_mask
                            } else {
                                mask.as_words()
                            };
                        let (eff_mask, active) = if track_missing {
                            let win_mask = SelectionMask::from_words(*caller_words);
                            effective_mask_1024(segment, sec, doc, &win_mask)
                        } else {
                            (*caller_words, 1)
                        };
                        if active > 0 {
                            let mut pending_err: Option<QuorixError> = None;
                            if let Some(present) =
                                dv.accumulate_terms_batch_1024_i64(doc, &eff_mask, |v, count| {
                                    if pending_err.is_some() {
                                        return;
                                    }
                                    let k = if unify_f64 {
                                        (v as f64).to_bits()
                                    } else {
                                        v as u64
                                    };
                                    if let Err(err) = table.add(k, count, tracker) {
                                        pending_err = Some(err);
                                    }
                                })?
                            {
                                if let Some(err) = pending_err {
                                    return Err(err);
                                }
                                if track_missing {
                                    missing = missing
                                        .saturating_add(u64::from(active.saturating_sub(present)));
                                }
                            } else {
                                let present = dv.extract_batch_1024_i64(
                                    doc,
                                    &eff_mask,
                                    &mut presence,
                                    &mut vals,
                                )?;
                                if track_missing {
                                    missing = missing
                                        .saturating_add(u64::from(active.saturating_sub(present)));
                                }
                                if present > 0 {
                                    accumulate_batch_i64(
                                        &mut table, &presence, &vals, unify_f64, tracker,
                                    )?;
                                }
                            }
                        }
                    }
                }
            } else {
                while base_doc < max_doc {
                    mask.clear_all();
                    fill_mask(seg_idx, base_doc, &mut mask);
                    let remaining = (max_doc - base_doc) as usize;
                    if remaining < MICRO_BATCH_DOCS {
                        mask.mask_tail(remaining);
                    }
                    if !mask.is_empty() {
                        let (eff_mask, active) = if track_missing {
                            effective_mask_1024(segment, sec, base_doc, &mask)
                        } else {
                            (*mask.as_words(), 1)
                        };
                        if active > 0 {
                            let mut pending_err: Option<QuorixError> = None;
                            if let Some(present) = dv.accumulate_terms_batch_1024_i64(
                                base_doc,
                                &eff_mask,
                                |v, count| {
                                    if pending_err.is_some() {
                                        return;
                                    }
                                    let k = if unify_f64 {
                                        (v as f64).to_bits()
                                    } else {
                                        v as u64
                                    };
                                    if let Err(err) = table.add(k, count, tracker) {
                                        pending_err = Some(err);
                                    }
                                },
                            )? {
                                if let Some(err) = pending_err {
                                    return Err(err);
                                }
                                if track_missing {
                                    missing = missing
                                        .saturating_add(u64::from(active.saturating_sub(present)));
                                }
                            } else {
                                let present = dv.extract_batch_1024_i64(
                                    base_doc,
                                    &eff_mask,
                                    &mut presence,
                                    &mut vals,
                                )?;
                                if track_missing {
                                    missing = missing
                                        .saturating_add(u64::from(active.saturating_sub(present)));
                                }
                                if present > 0 {
                                    accumulate_batch_i64(
                                        &mut table, &presence, &vals, unify_f64, tracker,
                                    )?;
                                }
                            }
                        }
                    }
                    let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                        break;
                    };
                    base_doc = next;
                }
            }
        }
        ColumnKind::NumericU64 => {
            let mut vals = [0_u64; MICRO_BATCH_DOCS];
            while base_doc < max_doc {
                mask.clear_all();
                fill_mask(seg_idx, base_doc, &mut mask);
                let remaining = (max_doc - base_doc) as usize;
                if remaining < MICRO_BATCH_DOCS {
                    mask.mask_tail(remaining);
                }
                if !mask.is_empty() {
                    let (eff_mask, active) = if track_missing {
                        effective_mask_1024(segment, sec, base_doc, &mask)
                    } else {
                        (*mask.as_words(), 1)
                    };
                    if active > 0 {
                        let present = dv.extract_batch_1024_u64(
                            base_doc,
                            &eff_mask,
                            &mut presence,
                            &mut vals,
                        )?;
                        if track_missing {
                            missing =
                                missing.saturating_add(u64::from(active.saturating_sub(present)));
                        }
                        if present > 0 {
                            accumulate_batch_u64(&mut table, &presence, &vals, unify_f64, tracker)?;
                        }
                    }
                }
                let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                    break;
                };
                base_doc = next;
            }
        }
        ColumnKind::NumericF64 => {
            let mut vals = [0_f64; MICRO_BATCH_DOCS];
            while base_doc < max_doc {
                mask.clear_all();
                fill_mask(seg_idx, base_doc, &mut mask);
                let remaining = (max_doc - base_doc) as usize;
                if remaining < MICRO_BATCH_DOCS {
                    mask.mask_tail(remaining);
                }
                if !mask.is_empty() {
                    let (eff_mask, active) = if track_missing {
                        effective_mask_1024(segment, sec, base_doc, &mask)
                    } else {
                        (*mask.as_words(), 1)
                    };
                    if active > 0 {
                        let present = dv.extract_batch_1024_f64(
                            base_doc,
                            &eff_mask,
                            &mut presence,
                            &mut vals,
                        )?;
                        if track_missing {
                            missing =
                                missing.saturating_add(u64::from(active.saturating_sub(present)));
                        }
                        if present > 0 {
                            accumulate_batch_f64(&mut table, &presence, &vals, tracker)?;
                        }
                    }
                }
                let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                    break;
                };
                base_doc = next;
            }
        }
        ColumnKind::Boolean => {
            let mut vals = [false; MICRO_BATCH_DOCS];
            while base_doc < max_doc {
                mask.clear_all();
                fill_mask(seg_idx, base_doc, &mut mask);
                let remaining = (max_doc - base_doc) as usize;
                if remaining < MICRO_BATCH_DOCS {
                    mask.mask_tail(remaining);
                }
                if !mask.is_empty() {
                    let (eff_mask, active) = if track_missing {
                        effective_mask_1024(segment, sec, base_doc, &mask)
                    } else {
                        (*mask.as_words(), 1)
                    };
                    if active > 0 {
                        let present = dv.extract_batch_1024_bool(
                            base_doc,
                            &eff_mask,
                            &mut presence,
                            &mut vals,
                        )?;
                        if track_missing {
                            missing =
                                missing.saturating_add(u64::from(active.saturating_sub(present)));
                        }
                        if present > 0 {
                            accumulate_batch_bool(&mut table, &presence, &vals, tracker)?;
                        }
                    }
                }
                let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                    break;
                };
                base_doc = next;
            }
        }
        ColumnKind::SortedKeyword => {}
    }

    Ok(SegmentNumericCounts {
        kind,
        entries: table.finish(),
        missing,
    })
}

#[allow(clippy::too_many_arguments)]
fn execute_numeric_terms(
    spec: &TermsAggSpec,
    sub_aggs: &AggTree,
    col_kind: ColumnKind,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    matches: Option<&MatchSource>,
    min_doc_count: u64,
    filters: &CompiledFilterPair,
) -> QuorixResult<TermsResult> {
    let track_missing = spec.missing.is_some();
    let collect_docs = !sub_aggs.is_empty();
    // Indices that map the field as integers and as floats count their values as doubles.
    let unify_f64 = {
        let mut has_float = false;
        let mut has_integer = false;
        for segment in segments {
            let kind = segment
                .field_id_by_name(&spec.field, sec)
                .and_then(|fid| segment.agg_doc_values(fid, sec))
                .map(|dv| dv.column_kind());
            match kind {
                Some(ColumnKind::NumericF64) => has_float = true,
                Some(ColumnKind::NumericI64 | ColumnKind::NumericU64) => has_integer = true,
                _ => {}
            }
        }
        has_float && has_integer
    };
    let col_kind = if unify_f64 {
        ColumnKind::NumericF64
    } else {
        col_kind
    };
    let date_format = (col_kind == ColumnKind::DateMillis)
        .then(|| {
            segments.iter().find_map(|s| {
                let fid = s.field_id_by_name(&spec.field, sec)?;
                s.date_format(fid, sec)
            })
        })
        .flatten();
    let date_filters;
    let filters = if col_kind == ColumnKind::DateMillis
        && (matches!(spec.include, Some(TermsFilter::Values(_)))
            || matches!(spec.exclude, Some(TermsFilter::Values(_))))
    {
        date_filters = CompiledFilterPair::from_options(
            crate::term_filters::dates_to_millis(spec.include.as_ref(), date_format.as_deref())
                .as_ref(),
            crate::term_filters::dates_to_millis(spec.exclude.as_ref(), date_format.as_deref())
                .as_ref(),
        )?;
        &date_filters
    } else {
        filters
    };
    let mut counts: HashMap<AnyBucketKey, u64> = HashMap::new();
    let mut doc_lists: HashMap<AnyBucketKey, Vec<Vec<u32>>> = HashMap::new();
    let mut reserved_keys = 0_usize;
    let key_entry_bytes = (core::mem::size_of::<AnyBucketKey>() + 16) as u64;

    let all_single_valued = !collect_docs
        && segments.iter().all(|segment| {
            segment
                .field_id_by_name(&spec.field, sec)
                .and_then(|fid| segment.agg_doc_values(fid, sec))
                .is_none_or(|dv| {
                    !dv.is_multi_valued() && dv.column_kind() != ColumnKind::SortedKeyword
                })
        });

    if all_single_valued {
        let mut total_missing = 0_u64;
        if should_parallelize(segments, sec) {
            let owned_source;
            let source: &MatchSource = match matches {
                Some(m) => m,
                None => {
                    owned_source = MatchSource::from_fill_mask(segments, sec, fill_mask);
                    &owned_source
                }
            };
            let results = parallel_map_indices(segments.len(), |seg_idx| {
                let segment = segments[seg_idx].as_ref();
                let max_doc = segment.effective_live_docs(sec).max_doc();
                if max_doc == 0 {
                    return Ok((None, 0_u64));
                }
                let seg_matches = matches_or_none(source, seg_idx);
                if seg_matches.is_empty() {
                    return Ok((None, 0_u64));
                }
                let mut cursor = seg_matches.cursor();
                let dv_opt = segment
                    .field_id_by_name(&spec.field, sec)
                    .and_then(|fid| segment.agg_doc_values(fid, sec));
                let Some(dv) = dv_opt else {
                    let mut missing = 0_u64;
                    if track_missing {
                        let mut window_mask = SelectionMask::new_empty();
                        for win_idx in 0..(max_doc as usize).div_ceil(MICRO_BATCH_DOCS) {
                            let base_doc = (win_idx as u32) * MICRO_BATCH_DOCS as u32;
                            if !cursor.fill(base_doc, max_doc, &mut window_mask) {
                                continue;
                            }
                            let (_, active) =
                                effective_mask_1024(segment, sec, base_doc, &window_mask);
                            missing = missing.saturating_add(u64::from(active));
                        }
                    }
                    return Ok((None, missing));
                };
                let mut local_tracker = AggMemoryTracker::new(ctx.breaker());
                let mut planned = |_seg: usize, base_doc: u32, mask: &mut SelectionMask| {
                    cursor.fill(base_doc, max_doc, mask);
                };
                let seg_counts = count_segment_numeric_single_valued(
                    seg_idx,
                    segment,
                    &dv,
                    sec,
                    unify_f64,
                    track_missing,
                    &mut local_tracker,
                    &mut planned,
                    Some(&seg_matches),
                )?;
                Ok((
                    Some((seg_counts.kind, seg_counts.entries)),
                    seg_counts.missing,
                ))
            });
            for result in results {
                let (seg_res, seg_missing) = result?;
                total_missing = total_missing.saturating_add(seg_missing);
                if let Some((kind, entries)) = seg_res {
                    for (raw, c) in entries {
                        let k = raw_key_to_bucket_key(raw, kind, unify_f64);
                        *counts.entry(k).or_insert(0) += c;
                    }
                    if counts.len() > reserved_keys {
                        let delta = (counts.len() - reserved_keys) as u64;
                        tracker.reserve(delta.saturating_mul(key_entry_bytes))?;
                        reserved_keys = counts.len();
                    }
                }
            }
        } else {
            let mut mask = SelectionMask::new_empty();
            for (seg_idx, segment) in segments.iter().enumerate() {
                let max_doc = segment.effective_live_docs(sec).max_doc();
                if max_doc == 0 {
                    continue;
                }
                let dv_opt = segment
                    .field_id_by_name(&spec.field, sec)
                    .and_then(|fid| segment.agg_doc_values(fid, sec));
                let Some(dv) = dv_opt else {
                    if track_missing {
                        let mut base_doc = 0_u32;
                        while base_doc < max_doc {
                            mask.clear_all();
                            fill_mask(seg_idx, base_doc, &mut mask);
                            let remaining = (max_doc - base_doc) as usize;
                            if remaining < MICRO_BATCH_DOCS {
                                mask.mask_tail(remaining);
                            }
                            if !mask.is_empty() {
                                let (_, active) =
                                    effective_mask_1024(segment.as_ref(), sec, base_doc, &mask);
                                total_missing = total_missing.saturating_add(u64::from(active));
                            }
                            let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                                break;
                            };
                            base_doc = next;
                        }
                    }
                    continue;
                };
                let seg_counts = count_segment_numeric_single_valued(
                    seg_idx,
                    segment.as_ref(),
                    &dv,
                    sec,
                    unify_f64,
                    track_missing,
                    tracker,
                    fill_mask,
                    matches.and_then(|m| m.segment(seg_idx)),
                )?;
                total_missing = total_missing.saturating_add(seg_counts.missing);
                for (raw, c) in seg_counts.entries {
                    let k = raw_key_to_bucket_key(raw, seg_counts.kind, unify_f64);
                    *counts.entry(k).or_insert(0) += c;
                }
                if counts.len() > reserved_keys {
                    let delta = (counts.len() - reserved_keys) as u64;
                    tracker.reserve(delta.saturating_mul(key_entry_bytes))?;
                    reserved_keys = counts.len();
                }
            }
        }
        if total_missing > 0 {
            *counts.entry(AnyBucketKey::Missing).or_insert(0) += total_missing;
            if counts.len() > reserved_keys {
                let delta = (counts.len() - reserved_keys) as u64;
                tracker.reserve(delta.saturating_mul(key_entry_bytes))?;
                reserved_keys = counts.len();
            }
        }
    } else {
        let mut mask = SelectionMask::new_empty();
        let mut dedup = DocBucketDedup::default();

        for (seg_idx, segment) in segments.iter().enumerate() {
            let max_doc = segment.effective_live_docs(sec).max_doc();
            if max_doc == 0 {
                continue;
            }
            let dv_opt = segment
                .field_id_by_name(&spec.field, sec)
                .and_then(|fid| segment.agg_doc_values(fid, sec));
            let Some(dv) = dv_opt else {
                if track_missing {
                    let mut base_doc = 0_u32;
                    while base_doc < max_doc {
                        mask.clear_all();
                        fill_mask(seg_idx, base_doc, &mut mask);
                        let remaining = (max_doc - base_doc) as usize;
                        if remaining < MICRO_BATCH_DOCS {
                            mask.mask_tail(remaining);
                        }
                        if !mask.is_empty() {
                            let (eff_mask, active) =
                                effective_mask_1024(segment.as_ref(), sec, base_doc, &mask);
                            if active > 0 {
                                *counts.entry(AnyBucketKey::Missing).or_insert(0) +=
                                    u64::from(active);
                                if collect_docs {
                                    let seg_lists = doc_lists
                                        .entry(AnyBucketKey::Missing)
                                        .or_insert_with(|| vec![Vec::new(); segments.len()]);
                                    for (w_idx, &w_bits) in eff_mask.iter().enumerate() {
                                        let mut w = w_bits;
                                        let base = base_doc + ((w_idx as u32) << 6);
                                        while w != 0 {
                                            let bit = w.trailing_zeros();
                                            seg_lists[seg_idx].push(base + bit);
                                            w &= w - 1;
                                        }
                                    }
                                }
                            }
                        }
                        let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                            break;
                        };
                        base_doc = next;
                    }
                }
                continue;
            };

            dedup.start_segment(segment.as_ref(), &spec.field, sec);
            let mut base_doc = 0_u32;
            while base_doc < max_doc {
                mask.clear_all();
                fill_mask(seg_idx, base_doc, &mut mask);
                let remaining = (max_doc - base_doc) as usize;
                if remaining < MICRO_BATCH_DOCS {
                    mask.mask_tail(remaining);
                }
                if !mask.is_empty() {
                    let (eff_mask, active) =
                        effective_mask_1024(segment.as_ref(), sec, base_doc, &mask);
                    if active > 0 {
                        let mut present_mask = [0_u64; MICRO_BATCH_WORDS];
                        match dv.column_kind() {
                            ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                                let is_date = dv.column_kind() == ColumnKind::DateMillis;
                                dv.for_each_batch_1024_i64(base_doc, &eff_mask, |doc_id, vals| {
                                    if track_missing {
                                        let rel = (doc_id - base_doc) as usize;
                                        present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                                    }
                                    for &v in vals {
                                        if !dedup.first_time(doc_id, v) {
                                            continue;
                                        }
                                        let nk = if unify_f64 {
                                            NumericBucketKey::from_f64(v as f64)
                                        } else if is_date {
                                            NumericBucketKey::DateMillis(v)
                                        } else {
                                            NumericBucketKey::I64(v)
                                        };
                                        let k = AnyBucketKey::Numeric(nk);
                                        *counts.entry(k.clone()).or_insert(0) += 1;
                                        if collect_docs {
                                            doc_lists.entry(k).or_insert_with(|| {
                                                vec![Vec::new(); segments.len()]
                                            })[seg_idx]
                                                .push(doc_id);
                                        }
                                    }
                                })?;
                            }
                            ColumnKind::NumericU64 => {
                                dv.for_each_batch_1024_u64(base_doc, &eff_mask, |doc_id, vals| {
                                    if track_missing {
                                        let rel = (doc_id - base_doc) as usize;
                                        present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                                    }
                                    for &v in vals {
                                        if !dedup.first_time(doc_id, v as i64) {
                                            continue;
                                        }
                                        let k = AnyBucketKey::Numeric(if unify_f64 {
                                            NumericBucketKey::from_f64(v as f64)
                                        } else {
                                            NumericBucketKey::U64(v)
                                        });
                                        *counts.entry(k.clone()).or_insert(0) += 1;
                                        if collect_docs {
                                            doc_lists.entry(k).or_insert_with(|| {
                                                vec![Vec::new(); segments.len()]
                                            })[seg_idx]
                                                .push(doc_id);
                                        }
                                    }
                                })?;
                            }
                            ColumnKind::NumericF64 => {
                                dv.for_each_batch_1024_f64(base_doc, &eff_mask, |doc_id, vals| {
                                    if track_missing {
                                        let rel = (doc_id - base_doc) as usize;
                                        present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                                    }
                                    for &v in vals {
                                        if !dedup.first_time(doc_id, v.to_bits() as i64) {
                                            continue;
                                        }
                                        let k =
                                            AnyBucketKey::Numeric(NumericBucketKey::from_f64(v));
                                        *counts.entry(k.clone()).or_insert(0) += 1;
                                        if collect_docs {
                                            doc_lists.entry(k).or_insert_with(|| {
                                                vec![Vec::new(); segments.len()]
                                            })[seg_idx]
                                                .push(doc_id);
                                        }
                                    }
                                })?;
                            }
                            ColumnKind::Boolean => {
                                dv.for_each_batch_1024_bool(
                                    base_doc,
                                    &eff_mask,
                                    |doc_id, vals| {
                                        if track_missing {
                                            let rel = (doc_id - base_doc) as usize;
                                            present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                                        }
                                        for &v in vals {
                                            if !dedup.first_time(doc_id, i64::from(v)) {
                                                continue;
                                            }
                                            let k =
                                                AnyBucketKey::Numeric(NumericBucketKey::Bool(v));
                                            *counts.entry(k.clone()).or_insert(0) += 1;
                                            if collect_docs {
                                                doc_lists.entry(k).or_insert_with(|| {
                                                    vec![Vec::new(); segments.len()]
                                                })[seg_idx]
                                                    .push(doc_id);
                                            }
                                        }
                                    },
                                )?;
                            }
                            ColumnKind::SortedKeyword => {}
                        }

                        if track_missing {
                            let m = count_missing_docs(&eff_mask, &present_mask);
                            if m > 0 {
                                *counts.entry(AnyBucketKey::Missing).or_insert(0) += m;
                                if collect_docs {
                                    let seg_lists = doc_lists
                                        .entry(AnyBucketKey::Missing)
                                        .or_insert_with(|| vec![Vec::new(); segments.len()]);
                                    for (w_idx, (&e, &p)) in
                                        eff_mask.iter().zip(present_mask.iter()).enumerate()
                                    {
                                        let mut w = e & !p;
                                        let base = base_doc + ((w_idx as u32) << 6);
                                        while w != 0 {
                                            let bit = w.trailing_zeros();
                                            seg_lists[seg_idx].push(base + bit);
                                            w &= w - 1;
                                        }
                                    }
                                }
                            }
                        }

                        if counts.len() > reserved_keys {
                            let delta = (counts.len() - reserved_keys) as u64;
                            tracker.reserve(delta.saturating_mul(key_entry_bytes))?;
                            reserved_keys = counts.len();
                        }
                    }
                }
                let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                    break;
                };
                base_doc = next;
            }
        }
    }

    // With `min_doc_count: 0` every value of the field is a term, matched or not.
    finalize_numeric_terms(
        spec,
        sub_aggs,
        col_kind,
        unify_f64,
        date_format.as_deref(),
        segments,
        sec,
        ctx,
        tracker,
        min_doc_count,
        filters,
        counts,
        doc_lists,
        reserved_keys,
        key_entry_bytes,
    )
}

/// Prepared state for fusing a single-valued `i64`/`DateMillis` `terms` aggregation into a shared
/// sibling pass over `segments`.
pub(crate) struct FusedI64TermsPlan<'a> {
    pub(crate) name: String,
    pub(crate) spec: &'a TermsAggSpec,
    pub(crate) col_kind: ColumnKind,
    pub(crate) date_format: Option<String>,
    pub(crate) filters: CompiledFilterPair,
    pub(crate) min_doc_count: u64,
    pub(crate) value_type: Option<&'a str>,
    pub(crate) track_missing: bool,
}

impl<'a> FusedI64TermsPlan<'a> {
    pub(crate) fn try_new(
        name: &str,
        spec: &'a TermsAggSpec,
        value_type: Option<&'a str>,
        sub_aggs: &AggTree,
        segments: &[Arc<dyn SegmentReader>],
        sec: &SecurityContext,
    ) -> QuorixResult<Option<Self>> {
        if spec.script.is_some()
            || !sub_aggs.is_empty()
            || spec.field.is_empty()
            || spec.field == "_index"
        {
            return Ok(None);
        }
        let mut col_kind: Option<ColumnKind> = None;
        for segment in segments {
            let Some(dv) = segment
                .field_id_by_name(&spec.field, sec)
                .and_then(|fid| segment.agg_doc_values(fid, sec))
            else {
                continue;
            };
            if dv.is_multi_valued() {
                return Ok(None);
            }
            let kind = dv.column_kind();
            match kind {
                ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                    col_kind.get_or_insert(kind);
                }
                _ => return Ok(None),
            }
        }
        let Some(col_kind) = col_kind else {
            return Ok(None);
        };
        crate::term_filters::reject_pattern_on_non_string(
            name,
            &spec.field,
            spec.include.as_ref(),
            spec.exclude.as_ref(),
            segments,
            sec,
        )?;
        crate::range_values::reject_range_field(segments, &spec.field, sec, "terms")?;
        let allow_zero = sec.can_use_min_doc_count_zero();
        let min_doc_count = effective_final_min_doc_count(spec, allow_zero);
        let date_format = (col_kind == ColumnKind::DateMillis)
            .then(|| {
                segments.iter().find_map(|s| {
                    let fid = s.field_id_by_name(&spec.field, sec)?;
                    s.date_format(fid, sec)
                })
            })
            .flatten();
        let filters = if col_kind == ColumnKind::DateMillis
            && (matches!(spec.include, Some(TermsFilter::Values(_)))
                || matches!(spec.exclude, Some(TermsFilter::Values(_))))
        {
            CompiledFilterPair::from_options(
                crate::term_filters::dates_to_millis(spec.include.as_ref(), date_format.as_deref())
                    .as_ref(),
                crate::term_filters::dates_to_millis(spec.exclude.as_ref(), date_format.as_deref())
                    .as_ref(),
            )?
        } else {
            CompiledFilterPair::compile(spec)?
        };
        Ok(Some(Self {
            name: name.to_owned(),
            spec,
            col_kind,
            date_format,
            filters,
            min_doc_count,
            value_type,
            track_missing: spec.missing.is_some(),
        }))
    }

    pub(crate) fn finalize(
        &self,
        entries: Vec<(u64, u64)>,
        total_missing: u64,
        segments: &[Arc<dyn SegmentReader>],
        sec: &SecurityContext,
        ctx: AggContext<'_>,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<TermsResult> {
        let mut counts: HashMap<AnyBucketKey, u64> = HashMap::new();
        for (raw, c) in entries {
            let k = raw_key_to_bucket_key(raw, self.col_kind, false);
            *counts.entry(k).or_insert(0) += c;
        }
        if total_missing > 0 {
            *counts.entry(AnyBucketKey::Missing).or_insert(0) += total_missing;
        }
        let key_entry_bytes = (core::mem::size_of::<AnyBucketKey>() + 16) as u64;
        let reserved_keys = counts.len();
        tracker.reserve((reserved_keys as u64).saturating_mul(key_entry_bytes))?;
        let empty_sub = AggTree::default();
        let mut result = finalize_numeric_terms(
            self.spec,
            &empty_sub,
            self.col_kind,
            false,
            self.date_format.as_deref(),
            segments,
            sec,
            ctx,
            tracker,
            self.min_doc_count,
            &self.filters,
            counts,
            HashMap::new(),
            reserved_keys,
            key_entry_bytes,
        )?;
        crate::term_filters::apply_value_type(&mut result, self.value_type);
        Ok(result)
    }
}

/// Per-worker accumulator used by [`FusedI64TermsPlan`].
pub(crate) struct FusedI64TermsAcc {
    table: DirectNumericCounts,
    pub(crate) missing: u64,
}

impl FusedI64TermsAcc {
    pub(crate) fn new() -> Self {
        Self {
            table: DirectNumericCounts::new(),
            missing: 0,
        }
    }

    pub(crate) fn try_segment_all(
        &mut self,
        dv: &ScopedDocValues<'_>,
        max_doc: u32,
        track_missing: bool,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<bool> {
        let mut pending_err: Option<QuorixError> = None;
        let Some(present) = dv.accumulate_segment_terms_i64(|v, count| {
            if pending_err.is_none()
                && let Err(err) = self.table.add(v as u64, count, tracker)
            {
                pending_err = Some(err);
            }
        })?
        else {
            return Ok(false);
        };
        if let Some(err) = pending_err {
            return Err(err);
        }
        if track_missing {
            self.missing = self
                .missing
                .saturating_add(u64::from(max_doc).saturating_sub(present));
        }
        Ok(true)
    }

    pub(crate) fn try_block_all(
        &mut self,
        dv: &ScopedDocValues<'_>,
        block_idx: usize,
        block_valid: u32,
        track_missing: bool,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<bool> {
        let mut pending_err: Option<QuorixError> = None;
        let Some(present) = dv.accumulate_block_terms_i64(block_idx, |v, count| {
            if pending_err.is_none()
                && let Err(err) = self.table.add(v as u64, count, tracker)
            {
                pending_err = Some(err);
            }
        })?
        else {
            return Ok(false);
        };
        if let Some(err) = pending_err {
            return Err(err);
        }
        if track_missing {
            self.missing = self
                .missing
                .saturating_add(u64::from(block_valid).saturating_sub(present));
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn accumulate_window(
        &mut self,
        dv: &ScopedDocValues<'_>,
        base_doc: u32,
        eff_mask: &[u64; MICRO_BATCH_WORDS],
        active: u32,
        track_missing: bool,
        presence: &mut [u64; MICRO_BATCH_WORDS],
        vals: &mut [i64; MICRO_BATCH_DOCS],
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<()> {
        let mut pending_err: Option<QuorixError> = None;
        if let Some(present) =
            dv.accumulate_terms_batch_1024_i64(base_doc, eff_mask, |v, count| {
                if pending_err.is_none()
                    && let Err(err) = self.table.add(v as u64, count, tracker)
                {
                    pending_err = Some(err);
                }
            })?
        {
            if let Some(err) = pending_err {
                return Err(err);
            }
            if track_missing {
                self.missing = self
                    .missing
                    .saturating_add(u64::from(active.saturating_sub(present)));
            }
        } else {
            let present = dv.extract_batch_1024_i64(base_doc, eff_mask, presence, vals)?;
            if track_missing {
                self.missing = self
                    .missing
                    .saturating_add(u64::from(active.saturating_sub(present)));
            }
            if present > 0 {
                accumulate_batch_i64(&mut self.table, presence, vals, false, tracker)?;
            }
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> (Vec<(u64, u64)>, u64) {
        (self.table.finish(), self.missing)
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_numeric_terms(
    spec: &TermsAggSpec,
    sub_aggs: &AggTree,
    col_kind: ColumnKind,
    unify_f64: bool,
    date_format: Option<&str>,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    tracker: &mut AggMemoryTracker<'_>,
    min_doc_count: u64,
    filters: &CompiledFilterPair,
    mut counts: HashMap<AnyBucketKey, u64>,
    mut doc_lists: HashMap<AnyBucketKey, Vec<Vec<u32>>>,
    mut reserved_keys: usize,
    key_entry_bytes: u64,
) -> QuorixResult<TermsResult> {
    let collect_docs = !sub_aggs.is_empty();
    // With `min_doc_count: 0` every value of the field is a term, matched or not.
    if min_doc_count == 0 {
        for segment in segments {
            add_uncounted_numbers(segment.as_ref(), &spec.field, sec, unify_f64, &mut counts)?;
            if counts.len() > reserved_keys {
                let delta = (counts.len() - reserved_keys) as u64;
                tracker.reserve(delta.saturating_mul(key_entry_bytes))?;
                reserved_keys = counts.len();
            }
        }
    }

    // A `missing` value is a value of the field: it joins the bucket of an equal real value.
    if let Some(m) = &spec.missing
        && let Some(nk) = missing_numeric_key(m, col_kind)
        && let Some(missing_count) = counts.remove(&AnyBucketKey::Missing)
    {
        let target = AnyBucketKey::Numeric(nk);
        *counts.entry(target.clone()).or_insert(0) += missing_count;
        if let Some(lists) = doc_lists.remove(&AnyBucketKey::Missing) {
            let merged = doc_lists
                .entry(target)
                .or_insert_with(|| vec![Vec::new(); segments.len()]);
            for (dst, src) in merged.iter_mut().zip(lists) {
                dst.extend(src);
                dst.sort_unstable();
            }
        }
    }

    let mut pairs: Vec<(AnyBucketKey, TermsBucket)> = Vec::new();
    let shard_min = spec.shard_min_doc_count.unwrap_or(0).min(min_doc_count);
    // The terms that each index has, as far as that is known without counting again: several
    // indices are counted together and exactly.
    let owners: Vec<usize> = (0..segments.len()).map(|at| ctx.owner(at)).collect();
    let one_index = owners.iter().all(|owner| *owner == owners[0]);
    let mut sent: BTreeMap<usize, usize> = BTreeMap::new();
    let key_ordered = min_doc_count > 1
        && spec
            .order
            .first()
            .is_some_and(|c| matches!(c.key, TermsOrderKey::Key));
    for (k, count) in counts {
        let (bucket_key, key_as_string, filter_str) = match &k {
            AnyBucketKey::Numeric(nk) => (
                nk.to_bucket_key(),
                nk.key_as_string(date_format),
                nk.filter_string(),
            ),
            AnyBucketKey::Missing => {
                let Some(ref m) = spec.missing else {
                    continue;
                };
                let bk = m.to_bucket_key();
                let fs = bk.as_filter_string().into_owned();
                (bk, None, fs)
            }
        };
        let accepted = match &k {
            AnyBucketKey::Numeric(nk) => filters.accepts_long(nk.partition_long(), &filter_str),
            AnyBucketKey::Missing => filters.accepts(&filter_str),
        };
        if !accepted {
            continue;
        }
        if one_index {
            *sent.entry(0).or_default() += usize::from(count >= shard_min);
        } else if let Some(lists) = doc_lists.get(&k) {
            let mut last = None;
            for (list, &owner) in lists.iter().zip(&owners) {
                if !list.is_empty() && last != Some(owner) {
                    *sent.entry(owner).or_default() += 1;
                    last = Some(owner);
                }
            }
        }
        // Ordered by key, the top `size` terms are cut before `min_doc_count` is applied.
        if count < min_doc_count && !key_ordered {
            continue;
        }
        pairs.push((
            k,
            TermsBucket {
                key: bucket_key,
                key_as_string,
                doc_count: count,
                doc_count_error_upper_bound: spec.show_term_doc_count_error.then_some(0),
                sub_aggs: BTreeMap::new(),
            },
        ));
    }

    let most_terms = sent.into_values().max().unwrap_or(0);
    let use_sub_agg_order = has_sub_agg_order(spec) && !sub_aggs.is_empty();
    let mut sum_other_doc_count = 0_u64;

    if use_sub_agg_order {
        let mut buckets: Vec<TermsBucket> = Vec::with_capacity(pairs.len());
        let mut lists: Vec<Vec<Vec<u32>>> = Vec::with_capacity(pairs.len());
        for (k, b) in pairs {
            lists.push(doc_lists.remove(&k).unwrap_or_default());
            buckets.push(b);
        }
        evaluate_sub_aggs_for_doc_lists(&mut buckets, &lists, sub_aggs, segments, sec, ctx)?;
        sort_terms_buckets(&mut buckets, &spec.order);
        if buckets.len() > spec.size {
            let dropped = buckets.split_off(spec.size);
            for d in dropped {
                sum_other_doc_count = sum_other_doc_count.saturating_add(d.doc_count);
            }
        }
        let result = TermsResult {
            doc_count_error_upper_bound: 0,
            sum_other_doc_count,
            buckets,
        };
        return Ok(with_shard_error(
            result,
            spec,
            most_terms,
            spec.effective_shard_size(),
        ));
    }

    // Sort by _count/_key before evaluating sub-aggs so losers allocate zero sub-agg RAM.
    let mut buckets_with_keys = pairs;
    buckets_with_keys.sort_by(|(_, a), (_, b)| compare_terms_buckets(a, b, &spec.order));

    if buckets_with_keys.len() > spec.size {
        let dropped = buckets_with_keys.split_off(spec.size);
        for (_, d) in dropped {
            sum_other_doc_count = sum_other_doc_count.saturating_add(d.doc_count);
        }
    }
    if key_ordered {
        buckets_with_keys.retain(|(_, b)| b.doc_count >= min_doc_count);
    }

    let mut buckets: Vec<TermsBucket> = Vec::with_capacity(buckets_with_keys.len());
    let mut lists: Vec<Vec<Vec<u32>>> = Vec::with_capacity(buckets_with_keys.len());
    for (k, b) in buckets_with_keys {
        if collect_docs {
            lists.push(doc_lists.remove(&k).unwrap_or_default());
        }
        buckets.push(b);
    }

    if collect_docs {
        evaluate_sub_aggs_for_doc_lists(&mut buckets, &lists, sub_aggs, segments, sec, ctx)?;
    }

    let result = TermsResult {
        doc_count_error_upper_bound: 0,
        sum_other_doc_count,
        buckets,
    };
    Ok(with_shard_error(
        result,
        spec,
        most_terms,
        spec.effective_shard_size(),
    ))
}

/// `terms` on `_index`: one bucket per index that has matching documents.
fn execute_index_terms(
    spec: &TermsAggSpec,
    sub_aggs: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    ctx: AggContext<'_>,
    fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
) -> QuorixResult<TermsResult> {
    let min_doc_count = effective_final_min_doc_count(spec, sec.can_use_min_doc_count_zero());
    let filters = CompiledFilterPair::compile(spec)?;
    let mut counts: BTreeMap<usize, u64> = BTreeMap::new();
    let mut mask = SelectionMask::new_empty();
    for (seg_idx, segment) in segments.iter().enumerate() {
        let max_doc = segment.effective_live_docs(sec).max_doc();
        // An index without a matching document still has its (empty) bucket.
        counts.entry(ctx.owner(seg_idx)).or_default();
        let mut base_doc = 0_u32;
        while base_doc < max_doc {
            mask.clear_all();
            fill_mask(seg_idx, base_doc, &mut mask);
            let remaining = (max_doc - base_doc) as usize;
            if remaining < MICRO_BATCH_DOCS {
                mask.mask_tail(remaining);
            }
            if !mask.is_empty() {
                let (_, active) = effective_mask_1024(segment.as_ref(), sec, base_doc, &mask);
                *counts.entry(ctx.owner(seg_idx)).or_default() += u64::from(active);
            }
            let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base_doc = next;
        }
    }
    let mut buckets = Vec::new();
    for (position, doc_count) in counts {
        let Some(name) = ctx.index_name(position) else {
            continue;
        };
        if doc_count < min_doc_count || !filters.accepts(name) {
            continue;
        }
        let mut bucket = TermsBucket {
            key: BucketKey::String(name.to_owned()),
            key_as_string: None,
            doc_count,
            doc_count_error_upper_bound: spec.show_term_doc_count_error.then_some(0),
            sub_aggs: BTreeMap::new(),
        };
        if !sub_aggs.is_empty() {
            let mut inner = |seg_idx: usize, base: u32, out: &mut SelectionMask| {
                if ctx.owner(seg_idx) == position {
                    fill_mask(seg_idx, base, out);
                }
            };
            bucket.sub_aggs = execute_sub_aggs(sub_aggs, segments, sec, ctx, &mut inner)?;
        }
        buckets.push(bucket);
    }
    sort_terms_buckets(&mut buckets, &spec.order);
    let mut sum_other_doc_count = 0_u64;
    if buckets.len() > spec.size {
        for dropped in buckets.split_off(spec.size) {
            sum_other_doc_count += dropped.doc_count;
        }
    }
    Ok(TermsResult {
        doc_count_error_upper_bound: 0,
        sum_other_doc_count,
        buckets,
    })
}

#[cfg(test)]
mod partition_tests {
    use super::*;

    #[test]
    fn mixer_matches_hppc_reference_points() {
        assert_eq!(bit_mixer_mix64(0), 0);
        assert_ne!(bit_mixer_mix64(1), bit_mixer_mix64(2));
    }

    #[test]
    fn every_term_falls_in_exactly_one_partition() {
        for term in ["a", "bb", "élan", "10.0.0.1", ""] {
            let hits = (0..5)
                .filter(|p| bytes_in_partition(term.as_bytes(), *p, 5))
                .count();
            assert_eq!(hits, 1, "term {term:?}");
        }
        for v in [-7_i64, 0, 1, 42, i64::MAX] {
            let hits = (0..4)
                .filter(|p| i64::from(*p) == bit_mixer_mix64(v).rem_euclid(4))
                .count();
            assert_eq!(hits, 1, "value {v}");
        }
    }

    #[test]
    fn partition_filter_uses_long_hash_for_numeric_keys() {
        let f = TermsFilter::Partition {
            partition: 1,
            num_partitions: 3,
        };
        let pair = CompiledFilterPair::from_options(Some(&f), None).unwrap();
        for v in 0_i64..20 {
            let expected = bit_mixer_mix64(v).rem_euclid(3) == 1;
            assert_eq!(pair.accepts_long(v, &v.to_string()), expected);
        }
    }

    #[test]
    fn sortable_long_orders_like_doubles() {
        assert!(double_to_sortable_long(-1.5) < double_to_sortable_long(-0.5));
        assert!(double_to_sortable_long(-0.5) < double_to_sortable_long(2.0));
    }
}
