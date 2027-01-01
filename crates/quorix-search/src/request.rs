//! Single-shard search request models.

use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};

pub use quorix_common::sort_mode::SortMode;
use quorix_index::SegmentReader;
use quorix_query::{
    Bm25Params, GeoDistanceType, GeoDistanceUnit, GeoPoint, HybridFusionConfig, Query, ScriptSpec,
    TrackTotalHits,
};

use crate::response::SortValue;

/// Default OpenSearch `index.max_result_window`.
pub const DEFAULT_MAX_RESULT_WINDOW: usize = 10_000;

/// Default OpenSearch `size`.
pub const DEFAULT_SEARCH_SIZE: usize = 10;

/// Configuration for an OpenSearch `_geo_distance` sort clause.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoDistanceSortSpec {
    /// Target `geo_point` field name.
    pub field: String,
    /// One or more reference origin points.
    pub points: Vec<GeoPoint>,
    /// Output distance unit (`m`, `km`, `mi`, `yd`, `ft`, `nmi`).
    pub unit: GeoDistanceUnit,
    /// Distance formula (`arc` or `plane`).
    pub distance_type: GeoDistanceType,
    /// Whether to silently treat unmapped fields as missing values.
    pub ignore_unmapped: bool,
}

impl GeoDistanceSortSpec {
    /// Creates a new [`GeoDistanceSortSpec`] with OpenSearch defaults (`m`, `arc`, `ignore_unmapped = false`).
    #[must_use]
    pub fn new(field: impl Into<String>, point: GeoPoint) -> Self {
        Self {
            field: field.into(),
            points: vec![point],
            unit: GeoDistanceUnit::Meters,
            distance_type: GeoDistanceType::Arc,
            ignore_unmapped: false,
        }
    }

    /// Overrides the output distance unit.
    #[must_use]
    pub const fn with_unit(mut self, unit: GeoDistanceUnit) -> Self {
        self.unit = unit;
        self
    }

    /// Overrides the distance formula (`arc` or `plane`).
    #[must_use]
    pub const fn with_distance_type(mut self, distance_type: GeoDistanceType) -> Self {
        self.distance_type = distance_type;
        self
    }

    /// Overrides `ignore_unmapped`.
    #[must_use]
    pub const fn with_ignore_unmapped(mut self, ignore_unmapped: bool) -> Self {
        self.ignore_unmapped = ignore_unmapped;
        self
    }
}

/// Value type produced by a `_script` sort clause.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScriptSortType {
    /// Numeric sort key (`f64`).
    Number,
    /// Lexicographical string sort key.
    String,
}

/// Configuration for an OpenSearch `_script` sort clause.
#[derive(Debug, Clone, PartialEq)]
pub struct ScriptSortSpec {
    /// Painless script returning the per-document sort key.
    pub script: ScriptSpec,
    /// Sort value type (`number` or `string`).
    pub sort_type: ScriptSortType,
}

impl ScriptSortSpec {
    /// Creates a new [`ScriptSortSpec`] with the given script and value type.
    #[must_use]
    pub const fn new(script: ScriptSpec, sort_type: ScriptSortType) -> Self {
        Self { script, sort_type }
    }
}

/// Target field selector for a [`SortSpec`].
#[derive(Debug, Clone, PartialEq)]
pub enum SortField {
    /// Sort by relevance score (`_score`). Default order: [`SortOrder::Desc`].
    Score,
    /// Sort by shard-global document ordinal (`_doc`). Default order: [`SortOrder::Asc`].
    Doc,
    /// Deterministic PIT tie-breaker sort (`_shard_doc`). Default order: [`SortOrder::Asc`].
    ShardDoc,
    /// Sort by a Doc Values field. Default order: [`SortOrder::Asc`].
    Field(String),
    /// Sort by geographic distance from reference point(s) (`_geo_distance`). Default order: [`SortOrder::Asc`].
    GeoDistance(GeoDistanceSortSpec),
    /// Sort by a Painless `_script` key (`number` or `string`). Default order: [`SortOrder::Asc`].
    Script(ScriptSortSpec),
}

/// Sort direction for a [`SortSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortOrder {
    /// Ascending order.
    Asc,
    /// Descending order.
    Desc,
}

impl SortField {
    /// Returns the OpenSearch default [`SortOrder`] for this sort target.
    #[must_use]
    pub const fn default_order(&self) -> SortOrder {
        match self {
            Self::Score => SortOrder::Desc,
            Self::Doc
            | Self::ShardDoc
            | Self::Field(_)
            | Self::GeoDistance(_)
            | Self::Script(_) => SortOrder::Asc,
        }
    }
}

/// Placement policy for documents missing a Doc Values entry for a sorted field.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum SortMissing {
    /// Place missing values before all present values (`_first`).
    First,
    /// Place missing values after all present values (`_last`, OpenSearch default).
    #[default]
    Last,
    /// Substitute a caller-provided custom sort value.
    Custom(SortValue),
}

/// The [`SortMode`] a sort in `order` uses when the request names none.
const fn default_mode(order: SortOrder) -> SortMode {
    match order {
        SortOrder::Asc => SortMode::Min,
        SortOrder::Desc => SortMode::Max,
    }
}

/// Configuration for an OpenSearch `nested` sort clause (`path`, optional `filter`).
#[derive(Debug, Clone, PartialEq)]
pub struct NestedSortSpec {
    /// Nested object path (e.g. `"comments"`).
    pub path: String,
    /// Optional filter query evaluated against child documents within `path`.
    pub filter: Option<Query>,
    /// Optional maximum number of children considered per root document.
    pub max_children: Option<usize>,
}

impl NestedSortSpec {
    /// Creates a new [`NestedSortSpec`] for the given nested `path`.
    #[must_use]
    pub fn new(path: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            filter: None,
            max_children: None,
        }
    }

    /// Sets an optional child filter query.
    #[must_use]
    pub fn with_filter(mut self, filter: Query) -> Self {
        self.filter = Some(filter);
        self
    }

    /// Sets an optional `max_children` limit.
    #[must_use]
    pub const fn with_max_children(mut self, max_children: usize) -> Self {
        self.max_children = Some(max_children);
        self
    }
}

/// Single sort clause inside [`SearchRequest::sort`].
#[derive(Debug, Clone, PartialEq)]
pub struct SortSpec {
    /// Field or pseudo-field to sort by.
    pub field: SortField,
    /// Sort direction.
    pub order: SortOrder,
    /// Placement of documents lacking values for `field`.
    pub missing: SortMissing,
    /// Multi-value reduction mode.
    pub mode: SortMode,
    /// Optional nested sort specification (`path`, `filter`, `max_children`).
    pub nested: Option<NestedSortSpec>,
    /// `scaling_factor` of the sorted `scaled_float` field (set by the engine from the mapping).
    /// Sort values and `search_after` cursors of such a field are exchanged as decoded doubles,
    /// while the stored column holds the scaled long.
    pub scaled_float_factor: Option<f64>,
    /// Type of the field in the mapping (set by the engine). A field that no document has a value
    /// for is in no segment, and its missing values still show as its type does.
    pub mapped_type: Option<String>,
    /// `unmapped_type` of the clause: the type that an unmapped field sorts as.
    pub unmapped_type: Option<String>,
    /// `numeric_type` of the clause: the type that the values of a number field are read as.
    pub numeric_type: Option<String>,
}

impl SortSpec {
    /// Creates a [`SortSpec`] using OpenSearch defaults for `order`, `missing`, and `mode`.
    #[must_use]
    pub fn new(field: SortField) -> Self {
        let order = field.default_order();
        Self {
            field,
            order,
            missing: SortMissing::default(),
            mode: default_mode(order),
            nested: None,
            scaled_float_factor: None,
            mapped_type: None,
            unmapped_type: None,
            numeric_type: None,
        }
    }

    /// Creates a `_score DESC` sort specification.
    #[must_use]
    pub fn score_desc() -> Self {
        Self::new(SortField::Score)
    }

    /// Creates a `_doc ASC` sort specification.
    #[must_use]
    pub fn doc_asc() -> Self {
        Self::new(SortField::Doc)
    }

    /// Creates a `_shard_doc ASC` tie-breaker sort specification for PIT / Scroll pagination.
    #[must_use]
    pub fn shard_doc_asc() -> Self {
        Self::new(SortField::ShardDoc)
    }

    /// Creates a field sort specification with default `order` (`Asc`), `missing` (`Last`),
    /// and `mode` (`Min`).
    #[must_use]
    pub fn field(name: impl Into<String>) -> Self {
        Self::new(SortField::Field(name.into()))
    }

    /// Creates a `_geo_distance` sort specification with default `order` (`Asc`), `missing` (`Last`),
    /// and `mode` (`Min`).
    #[must_use]
    pub fn geo_distance(spec: GeoDistanceSortSpec) -> Self {
        Self::new(SortField::GeoDistance(spec))
    }

    /// Overrides the sort direction (updating `mode` to match OpenSearch's default for `order`).
    #[must_use]
    pub fn with_order(mut self, order: SortOrder) -> Self {
        self.order = order;
        self.mode = default_mode(order);
        self
    }

    /// Overrides missing-value placement.
    #[must_use]
    pub fn with_missing(mut self, missing: SortMissing) -> Self {
        self.missing = missing;
        self
    }

    /// Overrides multi-value selection mode.
    #[must_use]
    pub const fn with_mode(mut self, mode: SortMode) -> Self {
        self.mode = mode;
        self
    }

    /// Attaches a nested sort specification (`path`, optional `filter`).
    #[must_use]
    pub fn with_nested(mut self, nested: NestedSortSpec) -> Self {
        self.nested = Some(nested);
        self
    }
}

/// Request-level `_source` projection filter.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum SourceFilter {
    /// Return the full `_source` document (subject to active FLS and masking).
    #[default]
    All,
    /// Omit `_source` completely (`"_source": false`).
    None,
    /// Apply OpenSearch `includes` / `excludes` dot-path + `*` wildcard patterns
    /// (`includes` checked first, then `excludes` override).
    Filtered {
        /// Dot-path / wildcard patterns to include (empty means include everything).
        includes: Vec<String>,
        /// Dot-path / wildcard patterns to exclude (always overrides `includes`).
        excludes: Vec<String>,
    },
}

/// Specification for a requested `docvalue_fields` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocValueFieldSpec {
    /// Name of the Doc Values field to extract.
    pub field: String,
    /// Optional format hint (e.g., `"epoch_millis"`).
    pub format: Option<String>,
}

impl DocValueFieldSpec {
    /// Creates a [`DocValueFieldSpec`] without an explicit format hint.
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            format: None,
        }
    }

    /// Sets an optional format hint.
    #[must_use]
    pub fn with_format(mut self, format: impl Into<String>) -> Self {
        self.format = Some(format.into());
        self
    }
}

/// OpenSearch `pit` reference embedded inside a [`SearchRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PitReference {
    /// Opaque URL-safe PIT identifier returned by `POST /{index}/_search/point_in_time`.
    pub id: String,
    /// Optional `keep_alive` TTL refresh string (e.g., `"1m"`, `"30s"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_alive: Option<String>,
}

impl PitReference {
    /// Creates a [`PitReference`] without overriding its existing `keep_alive`.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            keep_alive: None,
        }
    }

    /// Overrides the `keep_alive` TTL refresh duration for this search request.
    #[must_use]
    pub fn with_keep_alive(mut self, keep_alive: impl Into<String>) -> Self {
        self.keep_alive = Some(keep_alive.into());
        self
    }
}

/// Segments whose statistics count in a search that does not read their documents.
#[derive(Clone, Default)]
pub struct CountedSegments(pub Vec<Arc<dyn SegmentReader>>);

impl std::fmt::Debug for CountedSegments {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CountedSegments({})", self.0.len())
    }
}

/// Single-shard search request executed by [`crate::LocalSearchCoordinator`].
#[derive(Debug, Clone)]
pub struct SearchRequest {
    /// Query DSL AST.
    pub query: Query,
    /// Starting offset (`from`, default `0`).
    pub from: usize,
    /// Maximum hits to return (`size`, default `10`).
    pub size: usize,
    /// Explicit sort specifications (empty means `_score DESC`).
    pub sort: Vec<SortSpec>,
    /// Optional `search_after` cursor matching `sort` length (or length `1` for default `_score DESC`).
    pub search_after: Option<Vec<SortValue>>,
    /// Optional Point in Time snapshot reference (`pit: { id, keep_alive }`).
    pub pit: Option<PitReference>,
    /// Optional minimum score threshold.
    pub min_score: Option<f32>,
    /// Hit counting and pruning mode (default `TrackTotalHits::Count(10_000)`).
    pub track_total_hits: TrackTotalHits,
    /// Whether to compute and return `_score` / `max_score` when sorting by fields without `_score`.
    pub track_scores: bool,
    /// Whether scores use the term statistics of all searched indices together
    /// (`search_type=dfs_query_then_fetch`) instead of those of every index alone.
    pub dfs_statistics: bool,
    /// Segments that only their statistics take part with when `dfs_statistics` is set: shards
    /// that failed after they had given them.
    pub counted_segments: CountedSegments,
    /// Pre-collected cluster-wide statistics for `dfs_query_then_fetch` across nodes.
    pub global_stats: Option<std::sync::Arc<quorix_query::GlobalDfsStats>>,
    /// `_source` filtering policy.
    pub source_filter: SourceFilter,
    /// Whether the request has a `_source` clause, as opposed to the default filter.
    pub source_requested: bool,
    /// Optional `stored_fields` selection (supports `["_none_"]`, `["_source"]`, field names).
    pub stored_fields: Option<Vec<String>>,
    /// Doc Values fields to return in `hit.fields`.
    pub docvalue_fields: Vec<DocValueFieldSpec>,
    /// Painless `script_fields` evaluated on final top-K hits and emitted in `hit.fields`.
    pub script_fields: std::collections::BTreeMap<String, ScriptSpec>,
    /// OpenSearch 3.10.1 `derived` fields defined on the search request.
    pub derived: std::collections::BTreeMap<String, quorix_index::DerivedFieldSpec>,
    /// Optional `fields` list requesting stored, docvalue, or `derived` fields in `hit.fields`.
    pub fields: Vec<String>,
    /// Whether to attach a recursive [`crate::ScoreExplanation`] to each returned hit.
    pub explain: bool,
    /// BM25 parameters (defaults to Lucene 10 `k1 = 1.2, b = 0.75`).
    pub bm25: Bm25Params,
    /// Whether to run CBO optimization before execution.
    pub enable_cbo: bool,
    /// Optional request timeout merged with the caller's `CancellationToken`.
    pub timeout: Option<Duration>,
    /// Maximum permitted `from + size` (default `10_000`).
    pub max_result_window: usize,
    /// Size the caller asked for before a request processor enlarged it.
    pub pipeline_original_size: Option<usize>,
    /// Optional fusion strategy (`MinMax`/`L2`/`ZScore` + combination, or `RRF`) for `hybrid`
    /// queries. When `None`, defaults to `MinMax` + equal-weight `ArithmeticMean`.
    pub hybrid_fusion: Option<HybridFusionConfig>,
    /// Target index name echoed in [`crate::SearchHitDocument::index`].
    pub index_name: String,
    /// Fetches the full security-projected `_source` into [`crate::SearchHitDocument::full_source`]
    /// even when `_source` is omitted or filtered in the response (set for highlight requests).
    pub keep_full_source: bool,
    /// `rescore` clauses applied in order to the best hits of every index.
    pub rescore: Vec<RescoreClause>,
    /// Field whose distinct values give one hit each (`collapse`).
    pub collapse: Option<String>,
    /// Score multipliers of single indices, by index name.
    pub index_boosts: Vec<(String, f32)>,
    /// Search source fields and state of the `script` request processor.
    pub pipeline_source: crate::pipeline_script::PipelineSource,
    /// Global shard ordinal packed into the upper 32 bits of `_shard_doc` sort values.
    pub shard_ordinal: u32,
}

/// How a `rescore` clause combines the first and the second score.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RescoreMode {
    /// Sum of both scores.
    #[default]
    Total,
    /// Product of both scores.
    Multiply,
    /// Average of both scores.
    Avg,
    /// Larger score.
    Max,
    /// Smaller score.
    Min,
}

/// One `rescore` clause.
#[derive(Debug, Clone)]
pub struct RescoreClause {
    /// Number of best hits per index that are scored again.
    pub window_size: usize,
    /// Query that gives the second score.
    pub query: Query,
    /// Weight of the first score.
    pub query_weight: f32,
    /// Weight of the second score.
    pub rescore_query_weight: f32,
    /// Combination of both scores.
    pub score_mode: RescoreMode,
}

impl RescoreClause {
    /// Final score of a hit; `second` is `None` when the rescore query does not match it.
    #[must_use]
    pub fn combine(&self, first: f32, second: Option<f32>) -> f32 {
        let first = first * self.query_weight;
        let Some(second) = second else {
            return first;
        };
        let second = second * self.rescore_query_weight;
        match self.score_mode {
            RescoreMode::Total => first + second,
            RescoreMode::Multiply => first * second,
            RescoreMode::Avg => (first + second) / 2.0,
            RescoreMode::Max => first.max(second),
            RescoreMode::Min => first.min(second),
        }
    }
}

impl SearchRequest {
    /// The `max_score` an answer shows for `best`: only when hits are ordered or tracked by score.
    #[must_use]
    pub fn shown_max_score(&self, best: Option<f32>) -> Option<f32> {
        let by_score = self.sort.is_empty()
            || self.track_scores
            || (self.sort[0].field == SortField::Score && self.sort[0].order == SortOrder::Desc);
        best.filter(|_| self.size > 0 && by_score)
    }

    /// Creates a [`SearchRequest`] with OpenSearch-compatible defaults.
    #[must_use]
    pub fn new(index_name: impl Into<String>, query: Query) -> Self {
        Self {
            query,
            from: 0,
            size: DEFAULT_SEARCH_SIZE,
            sort: Vec::new(),
            search_after: None,
            pit: None,
            min_score: None,
            track_total_hits: TrackTotalHits::DEFAULT,
            track_scores: false,
            dfs_statistics: false,
            counted_segments: CountedSegments::default(),
            global_stats: None,
            source_filter: SourceFilter::All,
            source_requested: false,
            stored_fields: None,
            docvalue_fields: Vec::new(),
            script_fields: std::collections::BTreeMap::new(),
            derived: std::collections::BTreeMap::new(),
            fields: Vec::new(),
            explain: false,
            bm25: Bm25Params::default(),
            enable_cbo: true,
            timeout: None,
            max_result_window: DEFAULT_MAX_RESULT_WINDOW,
            pipeline_original_size: None,
            hybrid_fusion: None,
            index_name: index_name.into(),
            keep_full_source: false,
            rescore: Vec::new(),
            collapse: None,
            index_boosts: Vec::new(),
            pipeline_source: crate::pipeline_script::PipelineSource::default(),
            shard_ordinal: 0,
        }
    }

    /// Attaches a Point in Time (`pit`) reference to this request.
    #[must_use]
    pub fn with_pit(mut self, pit: PitReference) -> Self {
        self.pit = Some(pit);
        self
    }

    /// Configures the normalization/combination or RRF strategy for `hybrid` queries.
    #[must_use]
    pub fn with_hybrid_fusion(mut self, config: HybridFusionConfig) -> Self {
        self.hybrid_fusion = Some(config);
        self
    }

    /// Returns `true` when `_source` should be omitted for this request.
    #[must_use]
    pub fn should_omit_source(&self) -> bool {
        if let Some(ref sf) = self.stored_fields {
            if sf.iter().any(|f| f == "_none_") {
                return true;
            }
            // A `_source` clause of its own shows the source beside the stored fields.
            if sf.iter().any(|f| f == "_source") {
                return false;
            }
            if !self.source_requested {
                return true;
            }
        }
        matches!(self.source_filter, SourceFilter::None)
    }

    /// The filter of the source that is shown: `_source` among the stored fields shows it even
    /// when the `_source` clause is `false`.
    #[must_use]
    pub const fn shown_source(&self) -> &SourceFilter {
        match &self.source_filter {
            SourceFilter::None => &SourceFilter::All,
            filter => filter,
        }
    }
}

/// Request model for scoreless `POST /_count`.
#[derive(Debug, Clone)]
pub struct CountRequest {
    /// Query DSL AST evaluated with `needs_score = false`.
    pub query: Query,
    /// Whether to run CBO optimization before execution.
    pub enable_cbo: bool,
    /// Optional request timeout merged with the caller's `CancellationToken`.
    pub timeout: Option<Duration>,
}

impl CountRequest {
    /// Creates a [`CountRequest`] with CBO enabled and no timeout.
    #[must_use]
    pub fn new(query: Query) -> Self {
        Self {
            query,
            enable_cbo: true,
            timeout: None,
        }
    }
}
