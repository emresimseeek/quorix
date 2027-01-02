//! Aggregation execution traits, shard-reduce contract, and RAII circuit breaker accounting
//!.

use quorix_common::{
    BreakerKind, CancellationToken, CircuitBreakerRegistry, MemoryReservation, QuorixError,
    QuorixResult, SecurityContext,
};
use quorix_index::ColumnKind;
use quorix_index::SegmentReader;
use quorix_query::{AnalyzerRegistry, SelectionMask};

use crate::ast::MetricResult;
use crate::partial::PartialRun;

/// Marker prefix in the reason of a [`QuorixError::CircuitBreaking`] that stands for
/// `too_many_buckets_exception`.
pub const TOO_MANY_BUCKETS_MARKER: &str = "too_many_buckets_exception:";

/// The error of an aggregation that wants more than `limit` buckets (`search.max_buckets`).
#[must_use]
pub fn too_many_buckets_error(limit: u64, actual: u64) -> QuorixError {
    QuorixError::CircuitBreaking {
        reason: format!(
            "{TOO_MANY_BUCKETS_MARKER}Trying to create too many buckets. Must be less than or equal to: [{limit}] but was [{actual}]. This limit can be set by changing the [search.max_buckets] cluster level setting."
        ),
        bytes_wanted: actual,
        bytes_limit: limit,
        durability: None,
    }
}

/// Score of a matching document, by segment and document number.
pub type ScoreSource<'a> = &'a (dyn Fn(usize, u32) -> f32 + Sync);

/// Column kind and date format of the mapped fields, for a search whose indices hold no
/// document and so no segment that could tell them.
pub type DeclaredFields = std::collections::BTreeMap<String, (ColumnKind, Option<String>)>;

/// What all levels of one aggregation run share: the circuit breaker, the scores of the
/// documents and the index every segment belongs to.
#[derive(Clone, Copy, Default)]
pub struct AggContext<'a> {
    breaker: Option<&'a CircuitBreakerRegistry>,
    cancel: Option<&'a CancellationToken>,
    scores: Option<ScoreSource<'a>>,
    owners: Option<&'a [usize]>,
    index_names: Option<&'a [String]>,
    nested_path: Option<&'a str>,
    declared: Option<&'a DeclaredFields>,
    partial: Option<&'a PartialRun>,
    analyzers: Option<&'a AnalyzerRegistry>,
    skip_one_pass: bool,
}

impl<'a> AggContext<'a> {
    /// A run in which every document has the score `1.0`.
    #[must_use]
    pub const fn new(breaker: Option<&'a CircuitBreakerRegistry>) -> Self {
        Self {
            breaker,
            cancel: None,
            scores: None,
            owners: None,
            index_names: None,
            nested_path: None,
            declared: None,
            partial: None,
            analyzers: None,
            skip_one_pass: false,
        }
    }

    /// Disables the single-pass batched aggregation executor (used by parity tests and fallback
    /// subtrees).
    #[doc(hidden)]
    #[must_use]
    pub const fn without_one_pass(self) -> Self {
        Self {
            skip_one_pass: true,
            ..self
        }
    }

    pub(crate) const fn skip_one_pass(&self) -> bool {
        self.skip_one_pass
    }

    /// Propagates the request cancellation token into nested query/k-NN evaluations.
    #[must_use]
    pub const fn with_cancel(self, cancel: &'a CancellationToken) -> Self {
        Self {
            cancel: Some(cancel),
            ..self
        }
    }

    /// Request cancellation token, when supplied by the caller.
    #[must_use]
    pub const fn cancel(&self) -> Option<&'a CancellationToken> {
        self.cancel
    }

    /// The documents of the run are the nested documents of `path` (`None`: root documents).
    #[must_use]
    pub const fn with_nested_path<'b>(self, path: Option<&'b str>) -> AggContext<'b>
    where
        'a: 'b,
    {
        AggContext {
            breaker: self.breaker,
            cancel: self.cancel,
            scores: self.scores,
            owners: self.owners,
            index_names: self.index_names,
            nested_path: path,
            declared: self.declared,
            partial: self.partial,
            analyzers: self.analyzers,
            skip_one_pass: self.skip_one_pass,
        }
    }

    /// Uses the index's configured analyzer registry for query-bearing aggregations.
    #[must_use]
    pub const fn with_analyzers(self, analyzers: &'a AnalyzerRegistry) -> Self {
        Self {
            analyzers: Some(analyzers),
            ..self
        }
    }

    /// Index analyzer registry supplied by the caller, if any.
    pub(crate) const fn analyzers(&self) -> Option<&'a AnalyzerRegistry> {
        self.analyzers
    }

    /// Takes the column kinds from `fields` where no segment maps a field.
    #[must_use]
    pub const fn with_declared(self, fields: &'a DeclaredFields) -> Self {
        Self {
            declared: Some(fields),
            ..self
        }
    }

    /// Keeps the states behind the results in `run`, for a result that is merged with others.
    pub(crate) const fn with_partial(self, run: &'a PartialRun) -> Self {
        Self {
            partial: Some(run),
            ..self
        }
    }

    /// Where the states of a partial run go; `None` in a run that gives the final result.
    pub(crate) const fn partial(&self) -> Option<&'a PartialRun> {
        self.partial
    }

    /// Column kind and date format of `field` in the mapping, if the run was told.
    #[must_use]
    pub fn declared(&self, field: &str) -> Option<(ColumnKind, Option<&'a str>)> {
        let (kind, format) = self.declared?.get(field)?;
        Some((*kind, format.as_deref()))
    }

    /// Nested path of the documents of the run, when they are nested documents.
    #[must_use]
    pub const fn nested_path(&self) -> Option<&'a str> {
        self.nested_path
    }

    /// Tells which index every segment belongs to: `owners[segment]` is the position of its
    /// index. Aggregations that keep a number of buckets or documents per shard keep them per
    /// index.
    #[must_use]
    pub const fn with_owners(self, owners: &'a [usize]) -> Self {
        Self {
            owners: Some(owners),
            ..self
        }
    }

    /// Names of the indices, by position.
    #[must_use]
    pub const fn with_index_names(self, names: &'a [String]) -> Self {
        Self {
            index_names: Some(names),
            ..self
        }
    }

    /// Whether the run knows the names of its indices.
    #[must_use]
    pub const fn has_index_names(&self) -> bool {
        self.index_names.is_some()
    }

    /// Name of the index at `position`.
    #[must_use]
    pub fn index_name(&self, position: usize) -> Option<&'a str> {
        self.index_names?.get(position).map(String::as_str)
    }

    /// Position of the index that owns `segment`; `0` when the run has a single index.
    #[must_use]
    pub fn owner(&self, segment: usize) -> usize {
        self.owners
            .and_then(|owners| owners.get(segment))
            .copied()
            .unwrap_or(0)
    }

    /// Reads the scores from `scores`.
    #[must_use]
    pub const fn with_scores(self, scores: ScoreSource<'a>) -> Self {
        Self {
            scores: Some(scores),
            ..self
        }
    }

    /// Number of buckets one aggregation may create (`search.max_buckets`).
    #[must_use]
    pub fn max_buckets(&self) -> u64 {
        self.breaker
            .map_or(65_535, CircuitBreakerRegistry::bucket_limit)
    }

    /// Circuit breaker that memory is reserved against.
    #[must_use]
    pub const fn breaker(&self) -> Option<&'a CircuitBreakerRegistry> {
        self.breaker
    }

    /// Score of a document.
    #[must_use]
    pub fn score(&self, segment: usize, doc_id: u32) -> f32 {
        self.scores.map_or(1.0, |scores| scores(segment, doc_id))
    }
}

/// Stateful metric accumulator supporting parallel multi-segment merging (`ShardReduce`).
pub trait MetricAccumulator: Send + Sync {
    /// Finalized output produced by [`Self::finalize`].
    type Output;

    /// Merges partial state from another segment or shard accumulator into `self`.
    fn merge(&mut self, other: &Self);

    /// Produces the finalized OpenSearch-compatible metric result without consuming `self`.
    fn finalize(&self) -> Self::Output;

    /// Returns the estimated heap/stack footprint of this accumulator in bytes for circuit breaker
    /// accounting against `BreakerKind::Request`.
    fn estimated_bytes(&self) -> u64;
}

/// Helper trait for reducing multiple segment accumulators into one shard-level result.
pub trait ShardReduce: MetricAccumulator + Sized {
    /// Reduces a slice of partial accumulators into `self`.
    fn reduce_all(&mut self, partials: &[Self]) {
        for partial in partials {
            self.merge(partial);
        }
    }
}

impl<T: MetricAccumulator> ShardReduce for T {}

/// Segment-level aggregator consuming 1024-doc [`SelectionMask`] micro-batches via scoped
/// [`SegmentReader`] Doc Values (`SecurityContext` FLS/DLS/Masking enforced fail-closed).
pub trait SegmentAggregator: Send {
    /// Accumulates values for all active, live, and permitted documents in
    /// `[base_doc, base_doc + 1024)`.
    fn accumulate_batch(
        &mut self,
        base_doc: u32,
        mask: &SelectionMask,
        segment: &dyn SegmentReader,
        sec: &SecurityContext,
    ) -> QuorixResult<()>;

    /// Merges another aggregator's accumulated state (must be the same aggregation kind).
    fn merge_from(&mut self, other: &dyn SegmentAggregator);

    /// Returns the estimated memory footprint in bytes accounted under `BreakerKind::Request`.
    fn estimated_bytes(&self) -> u64;

    /// Finalizes this aggregator into an OpenSearch 3.10.1 [`MetricResult`].
    fn finalize_metric(&self) -> MetricResult;
}

/// RAII wrapper holding `BreakerKind::Request` memory reservations for an aggregation execution.
///
/// Dropping this tracker automatically releases every reserved byte back to the
/// [`CircuitBreakerRegistry`], including on early error returns or unwinds.
#[derive(Debug)]
pub struct AggMemoryTracker<'a> {
    registry: Option<&'a CircuitBreakerRegistry>,
    reservations: Vec<MemoryReservation>,
    total_reserved: u64,
}

impl<'a> AggMemoryTracker<'a> {
    /// Creates a new tracker optionally backed by `registry`.
    #[must_use]
    pub const fn new(registry: Option<&'a CircuitBreakerRegistry>) -> Self {
        Self {
            registry,
            reservations: Vec::new(),
            total_reserved: 0,
        }
    }

    /// Reserves `bytes` against [`BreakerKind::Request`], failing with HTTP `429`
    /// `circuit_breaking_exception` if the limit would be exceeded.
    pub fn reserve(&mut self, bytes: u64) -> QuorixResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        if let Some(reg) = self.registry {
            let guard = reg.reserve(BreakerKind::Request, bytes)?;
            self.reservations.push(guard);
        }
        self.total_reserved = self.total_reserved.saturating_add(bytes);
        Ok(())
    }

    /// Returns the cumulative bytes reserved by this tracker.
    #[must_use]
    pub const fn total_reserved_bytes(&self) -> u64 {
        self.total_reserved
    }
}
