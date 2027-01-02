//! Aggregation AST and OpenSearch 3.10.1-compatible result types.

use std::collections::BTreeMap;

use indexmap::IndexMap;
use quorix_common::sort_mode::SortMode;
use serde::{Deserialize, Serialize};

/// Default `sigma` multiplier for `extended_stats` standard deviation bounds.
pub const DEFAULT_EXTENDED_STATS_SIGMA: f64 = 2.0;

/// Default maximum number of buckets returned by a `terms` aggregation.
pub const DEFAULT_TERMS_SIZE: usize = 10;

/// Default minimum document count required for a `terms` bucket to be emitted.
pub const DEFAULT_TERMS_MIN_DOC_COUNT: u64 = 1;

/// Default `precision_threshold` for `cardinality` (HyperLogLog++).
pub const DEFAULT_CARDINALITY_PRECISION_THRESHOLD: usize = 3_000;

/// Minimum allowed `precision_threshold` for `cardinality`.
pub const MIN_CARDINALITY_PRECISION_THRESHOLD: usize = 1;

/// Maximum allowed `precision_threshold` for `cardinality`.
pub const MAX_CARDINALITY_PRECISION_THRESHOLD: usize = 40_000;

/// Default percentiles emitted by the `percentiles` aggregation.
pub const DEFAULT_PERCENTILES: &[f64] = &[1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0];

/// Default compression parameter for T-Digest.
pub const DEFAULT_TDIGEST_COMPRESSION: f64 = 100.0;

/// Default `number_of_significant_value_digits` for HDR Histogram.
pub const DEFAULT_HDR_SIGNIFICANT_DIGITS: u8 = 3;

/// Minimum allowed `number_of_significant_value_digits` for HDR Histogram.
pub const MIN_HDR_SIGNIFICANT_DIGITS: u8 = 1;

/// Maximum allowed `number_of_significant_value_digits` for HDR Histogram.
pub const MAX_HDR_SIGNIFICANT_DIGITS: u8 = 5;

/// Default maximum dense bucket span for `histogram` and `date_histogram` before falling back
/// to a circuit-breaker-guarded sparse `hashbrown::HashMap`.
pub const DEFAULT_DENSE_BUCKET_LIMIT: usize = 65_536;

/// Default target bucket count for `auto_date_histogram`.
pub const DEFAULT_AUTO_DATE_HISTOGRAM_BUCKETS: usize = 10;

/// Default maximum number of hits returned by `top_hits`.
pub const DEFAULT_TOP_HITS_SIZE: usize = 3;

/// Default maximum number of rows returned by `top_metrics`.
pub const DEFAULT_TOP_METRICS_SIZE: usize = 1;

/// Default `max_doc_count` for `rare_terms`.
pub const DEFAULT_RARE_TERMS_MAX_DOC_COUNT: u64 = 1;

/// Maximum permitted `max_doc_count` for `rare_terms` (OpenSearch limit).
pub const MAX_RARE_TERMS_MAX_DOC_COUNT: u64 = 100;

/// Default `precision` for `rare_terms`.
pub const DEFAULT_RARE_TERMS_PRECISION: f64 = 0.01;

/// Default `min_doc_count` for `significant_terms` and `significant_text`.
pub const DEFAULT_SIGNIFICANT_TERMS_MIN_DOC_COUNT: u64 = 3;

/// Default bucket key separator for `adjacency_matrix`.
pub const DEFAULT_ADJACENCY_MATRIX_SEPARATOR: &str = "&";

/// Hard ceiling of named filters in `adjacency_matrix`; `index.max_adjacency_matrix_filters` sets
/// the limit below it.
pub const MAX_ADJACENCY_MATRIX_FILTERS: usize = 4096;

/// Ordered map of named aggregations supporting arbitrary nesting for sub-aggregations.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AggTree {
    /// Named aggregation definitions in deterministic key order.
    pub aggs: BTreeMap<String, AggSpec>,
}

impl AggTree {
    /// Creates an empty [`AggTree`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a named aggregation specification, returning any previous entry.
    pub fn insert(&mut self, name: impl Into<String>, spec: AggSpec) -> Option<AggSpec> {
        self.aggs.insert(name.into(), spec)
    }

    /// Returns `true` if the tree contains no aggregations.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.aggs.is_empty()
    }

    /// Returns `true` only when every aggregation in this tree is known not to depend on
    /// wall-clock time, randomness, scripts, or uncacheable sub-queries.
    #[must_use]
    pub fn is_request_cacheable(&self) -> bool {
        fn bound_cacheable(b: &DateBound) -> bool {
            match b {
                DateBound::Unbounded | DateBound::EpochMillis(_) => true,
                DateBound::Expression(s) => !quorix_query::dsl::ast::contains_now_token(s),
            }
        }
        fn bounds_cacheable(b: &Option<Bounds<DateBound>>) -> bool {
            b.as_ref()
                .is_none_or(|b| bound_cacheable(&b.min) && bound_cacheable(&b.max))
        }
        for spec in self.aggs.values() {
            if spec.value_sources.iter().any(|v| v.script.is_some()) {
                return false;
            }
            if !spec.sub_aggs.is_request_cacheable() {
                return false;
            }
            let ok = match &spec.kind {
                AggKind::Metric(m) => match m {
                    MetricAggSpec::Avg(f)
                    | MetricAggSpec::Sum(f)
                    | MetricAggSpec::Min(f)
                    | MetricAggSpec::Max(f)
                    | MetricAggSpec::ValueCount(f)
                    | MetricAggSpec::Stats(f) => f.script.is_none(),
                    MetricAggSpec::ExtendedStats(s) => s.field_spec.script.is_none(),
                    MetricAggSpec::WeightedAvg(_)
                    | MetricAggSpec::Percentiles(_)
                    | MetricAggSpec::PercentileRanks(_)
                    | MetricAggSpec::TopMetrics(_)
                    | MetricAggSpec::GeoBounds(_)
                    | MetricAggSpec::GeoCentroid(_)
                    | MetricAggSpec::MatrixStats(_)
                    | MetricAggSpec::MedianAbsoluteDeviation(_)
                    | MetricAggSpec::VariableWidthHistogram(_) => true,
                    MetricAggSpec::TopHits(s) => s.script_fields.is_none(),
                    MetricAggSpec::Cardinality(s) => s.script.is_none(),
                },
                AggKind::Terms(t) => t.script.is_none(),
                AggKind::MultiTerms(_)
                | AggKind::RareTerms(_)
                | AggKind::Range(_)
                | AggKind::IpRange(_)
                | AggKind::Composite(_)
                | AggKind::Missing(_)
                | AggKind::Global(_)
                | AggKind::GeoDistance(_)
                | AggKind::GeohashGrid(_)
                | AggKind::GeotileGrid(_)
                | AggKind::GeohexGrid(_)
                | AggKind::Nested(_)
                | AggKind::ReverseNested(_)
                | AggKind::Children(_)
                | AggKind::Parent(_) => true,
                AggKind::Histogram(h) => h.script.is_none(),
                AggKind::Pipeline(p) => match p {
                    PipelineAggSpec::AvgBucket(_)
                    | PipelineAggSpec::SumBucket(_)
                    | PipelineAggSpec::MinBucket(_)
                    | PipelineAggSpec::MaxBucket(_)
                    | PipelineAggSpec::StatsBucket(_)
                    | PipelineAggSpec::ExtendedStatsBucket(_)
                    | PipelineAggSpec::PercentilesBucket(_)
                    | PipelineAggSpec::BucketSort(_)
                    | PipelineAggSpec::CumulativeSum(_)
                    | PipelineAggSpec::Derivative(_)
                    | PipelineAggSpec::SerialDiff(_) => true,
                    PipelineAggSpec::MovingFn(m) => m.custom_script.is_none(),
                    PipelineAggSpec::BucketScript(_) | PipelineAggSpec::BucketSelector(_) => false,
                },
                AggKind::SignificantTerms(s) => s
                    .background_filter
                    .as_ref()
                    .is_none_or(quorix_query::Query::is_request_cacheable),
                AggKind::SignificantText(s) => s
                    .background_filter
                    .as_ref()
                    .is_none_or(quorix_query::Query::is_request_cacheable),
                AggKind::AdjacencyMatrix(s) => s
                    .filters
                    .values()
                    .all(quorix_query::Query::is_request_cacheable),
                AggKind::DateHistogram(dh) => {
                    bounds_cacheable(&dh.extended_bounds)
                        && bounds_cacheable(&dh.hard_bounds)
                        && dh.missing.as_ref().is_none_or(bound_cacheable)
                }
                AggKind::AutoDateHistogram(dh) => dh.missing.as_ref().is_none_or(bound_cacheable),
                AggKind::DateRange(dr) => {
                    dr.missing.as_ref().is_none_or(bound_cacheable)
                        && dr.ranges.iter().all(|r| {
                            r.from.as_ref().is_none_or(bound_cacheable)
                                && r.to.as_ref().is_none_or(bound_cacheable)
                        })
                }
                AggKind::Filter(f) => f.filter.is_request_cacheable(),
                AggKind::Filters(f) => match &f.filters {
                    FiltersInput::Keyed(m) => {
                        m.values().all(quorix_query::Query::is_request_cacheable)
                    }
                    FiltersInput::Anonymous(v) => {
                        v.iter().all(quorix_query::Query::is_request_cacheable)
                    }
                },
                AggKind::Sampler(_)
                | AggKind::DiversifiedSampler(_)
                | AggKind::ScriptedMetric(_) => false,
            };
            if !ok {
                return false;
            }
        }
        true
    }

    /// Returns the number of top-level aggregations in this tree.
    #[must_use]
    pub fn len(&self) -> usize {
        self.aggs.len()
    }

    /// Returns a reference to the aggregation named `name`, if present.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&AggSpec> {
        self.aggs.get(name)
    }

    /// Iterates over `(name, spec)` pairs in deterministic key order.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &AggSpec)> {
        self.aggs.iter()
    }
}

/// Single named aggregation node with optional nested sub-aggregations (`aggs`/`aggregations`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AggSpec {
    /// Aggregation operator specification.
    pub kind: AggKind,
    /// Optional nested sub-aggregations (reserved for bucket aggregations).
    #[serde(default, skip_serializing_if = "AggTree::is_empty")]
    pub sub_aggs: AggTree,
    /// Script, `missing` and `value_type` of the value sources of this aggregation, for the
    /// ones a plain `field` read cannot express.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub value_sources: Vec<ValueSourceExt>,
    /// `meta` of the request, echoed back in the response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<serde_json::Value>,
}

/// What a value source of an aggregation adds to its `field`: a `script` that produces or
/// transforms the values, a `missing` replacement that is not a plain number the aggregation
/// applies itself, and the `value_type` hint.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ValueSourceExt {
    /// Which value source of the aggregation: `0` for the only one, the position in
    /// `multi_terms.terms` or `composite.sources`, `0` for the value and `1` for the weight of
    /// `weighted_avg`.
    #[serde(default)]
    pub slot: u32,
    /// Script that produces the values (or, next to a `field`, transforms each of its values
    /// as `_value`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script: Option<quorix_query::ScriptSpec>,
    /// Replacement for documents without a value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<serde_json::Value>,
    /// `value_type` hint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_type: Option<String>,
    /// Output `format` of aggregations that keep it here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
}

impl AggSpec {
    /// Creates a leaf aggregation specification with no sub-aggregations.
    #[must_use]
    pub fn new(kind: AggKind) -> Self {
        Self {
            kind,
            sub_aggs: AggTree::new(),
            value_sources: Vec::new(),
            meta: None,
        }
    }

    /// Creates a metric aggregation specification with no sub-aggregations.
    #[must_use]
    pub fn metric(spec: MetricAggSpec) -> Self {
        Self::new(AggKind::Metric(spec))
    }

    /// Creates a `terms` bucket aggregation specification with no sub-aggregations.
    #[must_use]
    pub fn terms(spec: TermsAggSpec) -> Self {
        Self::new(AggKind::Terms(spec))
    }

    /// Creates a `histogram` bucket aggregation specification.
    #[must_use]
    pub fn histogram(spec: HistogramSpec) -> Self {
        Self::new(AggKind::Histogram(spec))
    }

    /// Creates a `date_histogram` bucket aggregation specification.
    #[must_use]
    pub fn date_histogram(spec: DateHistogramSpec) -> Self {
        Self::new(AggKind::DateHistogram(spec))
    }

    /// Creates an `auto_date_histogram` bucket aggregation specification.
    #[must_use]
    pub fn auto_date_histogram(spec: AutoDateHistogramSpec) -> Self {
        Self::new(AggKind::AutoDateHistogram(spec))
    }

    /// Creates a numeric `range` bucket aggregation specification.
    #[must_use]
    pub fn range(spec: RangeSpec) -> Self {
        Self::new(AggKind::Range(spec))
    }

    /// Creates a `date_range` bucket aggregation specification.
    #[must_use]
    pub fn date_range(spec: DateRangeSpec) -> Self {
        Self::new(AggKind::DateRange(spec))
    }

    /// Creates an `ip_range` bucket aggregation specification.
    #[must_use]
    pub fn ip_range(spec: IpRangeSpec) -> Self {
        Self::new(AggKind::IpRange(spec))
    }

    /// Creates a pipeline aggregation specification.
    #[must_use]
    pub fn pipeline(spec: PipelineAggSpec) -> Self {
        Self::new(AggKind::Pipeline(spec))
    }

    /// Attaches nested sub-aggregations to this specification.
    #[must_use]
    pub fn with_sub_aggs(mut self, sub_aggs: AggTree) -> Self {
        self.sub_aggs = sub_aggs;
        self
    }
}

/// Supported aggregation operator categories.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AggKind {
    /// Single- and multi-value numeric/date metric aggregations.
    Metric(MetricAggSpec),
    /// Multi-bucket `terms` aggregation.
    Terms(TermsAggSpec),
    /// Multi-field composite key `multi_terms` bucket aggregation.
    MultiTerms(MultiTermsSpec),
    /// Bounded low-count `rare_terms` bucket aggregation.
    RareTerms(RareTermsSpec),
    /// Foreground/background `significant_terms` bucket aggregation.
    SignificantTerms(SignificantTermsSpec),
    /// Foreground `_source` re-analyzed `significant_text` bucket aggregation.
    SignificantText(SignificantTextSpec),
    /// Named filter intersection `adjacency_matrix` bucket aggregation.
    AdjacencyMatrix(AdjacencyMatrixSpec),
    /// Numeric `histogram` bucket aggregation.
    Histogram(HistogramSpec),
    /// Calendar/fixed `date_histogram` bucket aggregation.
    DateHistogram(DateHistogramSpec),
    /// Adaptive `auto_date_histogram` bucket aggregation.
    AutoDateHistogram(AutoDateHistogramSpec),
    /// Numeric `range` bucket aggregation.
    Range(RangeSpec),
    /// Date `date_range` bucket aggregation.
    DateRange(DateRangeSpec),
    /// IPv4/IPv6 CIDR & range `ip_range` bucket aggregation.
    IpRange(IpRangeSpec),
    /// Multi-source paginated `composite` bucket aggregation.
    Composite(CompositeSpec),
    /// Single-query `filter` bucket aggregation.
    Filter(FilterSpec),
    /// Multi-query `filters` bucket aggregation.
    Filters(FiltersSpec),
    /// Documents lacking a field value `missing` bucket aggregation.
    Missing(MissingSpec),
    /// Unfiltered (still DLS/FLS-scoped) `global` bucket aggregation.
    Global(GlobalSpec),
    /// Top-scored per-shard `sampler` bucket aggregation.
    Sampler(SamplerSpec),
    /// Diversified top-scored per-shard `diversified_sampler` bucket aggregation.
    DiversifiedSampler(DiversifiedSamplerSpec),
    /// Concentric distance rings `geo_distance` bucket aggregation.
    GeoDistance(GeoDistanceSpec),
    /// Base-32 `geohash_grid` spatial bucket aggregation.
    GeohashGrid(GeohashGridSpec),
    /// Web Mercator XYZ `geotile_grid` spatial bucket aggregation.
    GeotileGrid(GeotileGridSpec),
    /// H3 `geohex_grid` spatial bucket aggregation.
    GeohexGrid(GeohexGridSpec),
    /// Non-script sibling & parent pipeline aggregations.
    Pipeline(PipelineAggSpec),
    /// Block-join `nested` single-bucket aggregation.
    Nested(NestedAggSpec),
    /// Block-join `reverse_nested` single-bucket aggregation.
    ReverseNested(ReverseNestedSpec),
    /// Parent-child `children` single-bucket aggregation.
    Children(ChildrenAggSpec),
    /// Parent-child `parent` single-bucket aggregation.
    Parent(ParentAggSpec),
    /// Painless `scripted_metric` aggregation.
    ScriptedMetric(crate::scripted::ScriptedMetricSpec),
}

/// Sort direction for `terms` bucket ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TermsOrderDir {
    /// Ascending order.
    Asc,
    /// Descending order.
    Desc,
}

/// Sort key for `terms` bucket ordering.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TermsOrderKey {
    /// Bucket document count (`_count`).
    Count,
    /// Bucket term key (`_key`).
    Key,
    /// Sub-aggregation metric path (e.g. `"avg_price"` or `"price_stats.avg"`).
    SubAgg(String),
}

/// Single ordering criterion for a `terms` aggregation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TermsOrderCriterion {
    /// Key to sort buckets by.
    pub key: TermsOrderKey,
    /// Sort direction.
    pub dir: TermsOrderDir,
}

impl TermsOrderCriterion {
    /// Creates a new [`TermsOrderCriterion`].
    #[must_use]
    pub const fn new(key: TermsOrderKey, dir: TermsOrderDir) -> Self {
        Self { key, dir }
    }

    /// Default `_count: desc` ordering.
    #[must_use]
    pub const fn count_desc() -> Self {
        Self::new(TermsOrderKey::Count, TermsOrderDir::Desc)
    }

    /// `_count: asc` ordering.
    #[must_use]
    pub const fn count_asc() -> Self {
        Self::new(TermsOrderKey::Count, TermsOrderDir::Asc)
    }

    /// `_key: asc` ordering.
    #[must_use]
    pub const fn key_asc() -> Self {
        Self::new(TermsOrderKey::Key, TermsOrderDir::Asc)
    }

    /// `_key: desc` ordering.
    #[must_use]
    pub const fn key_desc() -> Self {
        Self::new(TermsOrderKey::Key, TermsOrderDir::Desc)
    }
}

/// Term filter used by `include` and `exclude` in `terms` aggregations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TermsFilter {
    /// Regular expression pattern matched against the term string.
    Pattern(String),
    /// Exact list of included or excluded term values.
    Values(Vec<String>),
    /// Hash partition: only terms whose hash falls into `partition` of `num_partitions` match.
    ///
    /// Strings hash with Lucene `murmurhash3_x86_32` (seed 31) over their UTF-8 bytes; numeric
    /// keys hash with `BitMixer.mix64` over their long representation, like OpenSearch.
    Partition {
        /// Zero-based partition to keep.
        partition: u32,
        /// Total number of partitions.
        num_partitions: u32,
    },
}

/// Execution strategy for nested sub-aggregations under `terms`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TermsCollectMode {
    /// Automatically chooses `breadth_first` when heavy or nested sub-aggregations are present.
    #[default]
    Auto,
    /// Evaluates sub-aggregations inline during the main scan pass.
    DepthFirst,
    /// Two-pass execution: selects top `shard_size` buckets first, then runs sub-aggs only for winners.
    BreadthFirst,
}

/// Error bound of a `terms` list whose order says nothing about the terms a shard left out.
pub const UNBOUNDED_ERROR: i64 = -1;

/// Whether the error of a `terms` list is unbounded: a shard filled its list with `sent` terms in
/// an order by rising count or by a sub-aggregation.
pub(crate) fn has_unbounded_error(
    order: &[TermsOrderCriterion],
    sent: usize,
    shard_size: usize,
) -> bool {
    sent > 0
        && sent >= shard_size
        && order.first().is_some_and(|first| match first.key {
            TermsOrderKey::Key => false,
            TermsOrderKey::Count => first.dir == TermsOrderDir::Asc,
            TermsOrderKey::SubAgg(_) => true,
        })
}

/// Substitution key emitted when a document is missing the target `terms` field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TermsMissing {
    /// String missing key.
    String(String),
    /// Signed integer missing key.
    Integer(i64),
    /// Floating-point missing key.
    Float(f64),
    /// Boolean missing key.
    Bool(bool),
}

impl TermsMissing {
    /// Converts this missing substitution into a [`BucketKey`].
    #[must_use]
    pub fn to_bucket_key(&self) -> BucketKey {
        match self {
            Self::String(s) => BucketKey::String(s.clone()),
            Self::Integer(v) => BucketKey::Integer(*v),
            Self::Float(v) => BucketKey::Float(*v),
            Self::Bool(v) => BucketKey::Bool(*v),
        }
    }
}

/// Specification for the `terms` bucket aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TermsAggSpec {
    /// Target indexed Doc Values field name.
    pub field: String,
    /// Maximum number of buckets returned (default `10`).
    pub size: usize,
    /// Optional per-shard candidate bucket count (defaults to `size` on single-shard execution).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_size: Option<usize>,
    /// Minimum document count required to return a bucket (default `1`).
    pub min_doc_count: u64,
    /// Optional per-shard minimum document count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_min_doc_count: Option<u64>,
    /// Whether to include per-bucket `doc_count_error_upper_bound`.
    #[serde(default)]
    pub show_term_doc_count_error: bool,
    /// Bucket ordering criteria (empty defaults to `_count desc`, tie-break `_key asc`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub order: Vec<TermsOrderCriterion>,
    /// Optional include filter (regex pattern or exact value list).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include: Option<TermsFilter>,
    /// Optional exclude filter (regex pattern or exact value list).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclude: Option<TermsFilter>,
    /// Optional substitution key for documents missing `field`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<TermsMissing>,
    /// Sub-aggregation collect strategy (`auto`, `depth_first`, `breadth_first`).
    #[serde(default)]
    pub collect_mode: TermsCollectMode,
    /// Optional Painless `script` value source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script: Option<quorix_query::ScriptSpec>,
    /// Whether the request asks for `execution_hint: global_ordinals`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub global_ordinals: bool,
}

impl TermsAggSpec {
    /// Creates a [`TermsAggSpec`] for `field` with OpenSearch defaults.
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            size: DEFAULT_TERMS_SIZE,
            shard_size: None,
            min_doc_count: DEFAULT_TERMS_MIN_DOC_COUNT,
            shard_min_doc_count: None,
            show_term_doc_count_error: false,
            order: Vec::new(),
            include: None,
            exclude: None,
            missing: None,
            collect_mode: TermsCollectMode::Auto,
            script: None,
            global_ordinals: false,
        }
    }

    /// Returns the effective `shard_size` used for candidate pruning.
    #[must_use]
    pub fn effective_shard_size(&self) -> usize {
        // Without `shard_size` a shard keeps `size * 1.5 + 10` terms.
        self.shard_size
            .unwrap_or_else(|| self.size.saturating_mul(3) / 2 + 10)
            .max(self.size)
    }

    /// Returns the effective `shard_min_doc_count`.
    #[must_use]
    pub fn effective_shard_min_doc_count(&self) -> u64 {
        self.shard_min_doc_count.unwrap_or(self.min_doc_count)
    }
}

/// Single field entry in a `multi_terms` aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiTermField {
    /// Target indexed Doc Values field name.
    pub field: String,
    /// Optional missing value substitution for this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<TermsMissing>,
    /// Terms of this item that are left out of the composite keys.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclude: Option<TermsFilter>,
    /// Time zone a date item renders its key in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_zone: Option<String>,
}

impl MultiTermField {
    /// Creates a [`MultiTermField`] with no missing substitution.
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            missing: None,
            exclude: None,
            time_zone: None,
        }
    }
}

/// Specification for the `multi_terms` bucket aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiTermsSpec {
    /// Ordered list of fields forming the composite bucket key.
    pub terms: Vec<MultiTermField>,
    /// Maximum number of buckets returned (default `10`).
    pub size: usize,
    /// Optional per-shard candidate bucket count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_size: Option<usize>,
    /// Minimum document count required to return a bucket (default `1`).
    pub min_doc_count: u64,
    /// Optional per-shard minimum document count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_min_doc_count: Option<u64>,
    /// Whether to include per-bucket `doc_count_error_upper_bound`.
    #[serde(default)]
    pub show_term_doc_count_error: bool,
    /// Bucket ordering criteria (empty defaults to `_count desc`, tie-break `_key asc`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub order: Vec<TermsOrderCriterion>,
    /// Sub-aggregation collect strategy (`auto`, `depth_first`, `breadth_first`).
    #[serde(default)]
    pub collect_mode: TermsCollectMode,
}

impl MultiTermsSpec {
    /// Creates a [`MultiTermsSpec`] with OpenSearch defaults.
    #[must_use]
    pub fn new(terms: Vec<MultiTermField>) -> Self {
        Self {
            terms,
            size: DEFAULT_TERMS_SIZE,
            shard_size: None,
            min_doc_count: DEFAULT_TERMS_MIN_DOC_COUNT,
            shard_min_doc_count: None,
            show_term_doc_count_error: false,
            order: Vec::new(),
            collect_mode: TermsCollectMode::Auto,
        }
    }

    /// Returns the effective `shard_size`.
    #[must_use]
    pub fn effective_shard_size(&self) -> usize {
        self.shard_size.unwrap_or(self.size).max(self.size)
    }

    /// Returns the effective `shard_min_doc_count`.
    #[must_use]
    pub fn effective_shard_min_doc_count(&self) -> u64 {
        self.shard_min_doc_count.unwrap_or(self.min_doc_count)
    }
}

/// Specification for the `rare_terms` bucket aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RareTermsSpec {
    /// Target indexed Doc Values field name.
    pub field: String,
    /// Maximum document count (inclusive) for a term to be considered rare (`1..=100`, default `1`).
    pub max_doc_count: u64,
    /// Memory-bounding precision hint (default `0.01`).
    pub precision: f64,
    /// Optional include filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include: Option<TermsFilter>,
    /// Optional exclude filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclude: Option<TermsFilter>,
    /// Optional substitution key for documents missing `field`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<TermsMissing>,
}

impl RareTermsSpec {
    /// Creates a [`RareTermsSpec`] for `field` with OpenSearch defaults.
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            max_doc_count: DEFAULT_RARE_TERMS_MAX_DOC_COUNT,
            precision: DEFAULT_RARE_TERMS_PRECISION,
            include: None,
            exclude: None,
            missing: None,
        }
    }
}

/// Statistical scoring heuristic for `significant_terms` and `significant_text`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignificanceHeuristic {
    /// JLH score `(fg_pct - bg_pct) * (fg_pct / bg_pct)` (OpenSearch default).
    #[default]
    Jlh,
    /// Mutual information heuristic.
    MutualInformation {
        /// Keep terms that are less frequent in the foreground than in the rest.
        include_negatives: bool,
        /// Whether the background contains the foreground (the default).
        background_is_superset: bool,
    },
    /// Pearson chi-square statistic.
    ChiSquare {
        /// Keep terms that are less frequent in the foreground than in the rest.
        include_negatives: bool,
        /// Whether the background contains the foreground (the default).
        background_is_superset: bool,
    },
    /// Google Normalized Distance (`GND`).
    Gnd {
        /// Whether the background contains the foreground (the default).
        background_is_superset: bool,
    },
    /// Simple foreground / background ratio (`fg_count / bg_count`).
    Percentage,
    /// Painless script over `_subset_freq`, `_subset_size`, `_superset_freq` and `_superset_size`.
    Script(quorix_query::ScriptSpec),
}

impl SignificanceHeuristic {
    /// `mutual_information` with the defaults of OpenSearch.
    #[must_use]
    pub const fn mutual_information() -> Self {
        Self::MutualInformation {
            include_negatives: false,
            background_is_superset: true,
        }
    }

    /// `chi_square` with the defaults of OpenSearch.
    #[must_use]
    pub const fn chi_square() -> Self {
        Self::ChiSquare {
            include_negatives: false,
            background_is_superset: true,
        }
    }

    /// `gnd` with the defaults of OpenSearch.
    #[must_use]
    pub const fn gnd() -> Self {
        Self::Gnd {
            background_is_superset: true,
        }
    }
}

/// Specification for the `significant_terms` bucket aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignificantTermsSpec {
    /// Target indexed Doc Values field name.
    pub field: String,
    /// Maximum number of buckets returned (default `10`).
    pub size: usize,
    /// Optional per-shard candidate bucket count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_size: Option<usize>,
    /// Minimum foreground document count required to return a bucket (default `3`).
    pub min_doc_count: u64,
    /// Optional per-shard minimum document count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_min_doc_count: Option<u64>,
    /// Significance scoring heuristic (default `jlh`).
    #[serde(default)]
    pub heuristic: SignificanceHeuristic,
    /// Optional include filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include: Option<TermsFilter>,
    /// Optional exclude filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclude: Option<TermsFilter>,
    /// Optional custom background filter query (defaults to all live/permitted documents).
    #[serde(skip)]
    pub background_filter: Option<quorix_query::Query>,
    /// Indices whose mapping has the field (set by the engine). Their documents count in the
    /// totals even when none of them has a value, so that no segment has the field.
    #[serde(skip)]
    pub mapped_by: Vec<String>,
}

impl SignificantTermsSpec {
    /// Creates a [`SignificantTermsSpec`] for `field` with OpenSearch defaults.
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            size: DEFAULT_TERMS_SIZE,
            shard_size: None,
            min_doc_count: DEFAULT_SIGNIFICANT_TERMS_MIN_DOC_COUNT,
            shard_min_doc_count: None,
            heuristic: SignificanceHeuristic::Jlh,
            include: None,
            exclude: None,
            background_filter: None,
            mapped_by: Vec::new(),
        }
    }

    /// Returns the effective `shard_size`.
    #[must_use]
    pub fn effective_shard_size(&self) -> usize {
        self.shard_size.unwrap_or(self.size).max(self.size)
    }

    /// Returns the effective `shard_min_doc_count`.
    #[must_use]
    pub fn effective_shard_min_doc_count(&self) -> u64 {
        self.shard_min_doc_count.unwrap_or(self.min_doc_count)
    }
}

/// Specification for the `significant_text` bucket aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignificantTextSpec {
    /// Target text field name.
    pub field: String,
    /// Explicit `_source` fields to re-analyze (defaults to `[field]` when empty).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub source_fields: Vec<String>,
    /// Whether runs of tokens seen in earlier foreground texts are left out (default `false`).
    #[serde(default)]
    pub filter_duplicate_text: bool,
    /// Maximum number of buckets returned (default `10`).
    pub size: usize,
    /// Optional per-shard candidate bucket count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_size: Option<usize>,
    /// Minimum foreground document count required to return a bucket (default `3`).
    pub min_doc_count: u64,
    /// Optional per-shard minimum document count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_min_doc_count: Option<u64>,
    /// Significance scoring heuristic (default `jlh`).
    #[serde(default)]
    pub heuristic: SignificanceHeuristic,
    /// Optional include filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include: Option<TermsFilter>,
    /// Optional exclude filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclude: Option<TermsFilter>,
    /// Optional custom background filter query (defaults to all live/permitted documents).
    #[serde(skip)]
    pub background_filter: Option<quorix_query::Query>,
    /// Analyzer name resolved via `quorix_query::AnalyzerRegistry` (default `"standard"`).
    #[serde(default = "default_standard_analyzer")]
    pub analyzer: String,
}

fn default_standard_analyzer() -> String {
    "standard".to_owned()
}

impl SignificantTextSpec {
    /// Creates a [`SignificantTextSpec`] for `field` with OpenSearch defaults.
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            source_fields: Vec::new(),
            filter_duplicate_text: false,
            size: DEFAULT_TERMS_SIZE,
            shard_size: None,
            min_doc_count: DEFAULT_SIGNIFICANT_TERMS_MIN_DOC_COUNT,
            shard_min_doc_count: None,
            heuristic: SignificanceHeuristic::Jlh,
            include: None,
            exclude: None,
            background_filter: None,
            analyzer: default_standard_analyzer(),
        }
    }

    /// Returns the effective list of `_source` fields to re-analyze.
    #[must_use]
    pub fn effective_source_fields(&self) -> Vec<&str> {
        if self.source_fields.is_empty() {
            vec![self.field.as_str()]
        } else {
            self.source_fields.iter().map(String::as_str).collect()
        }
    }

    /// Returns the effective `shard_size`.
    #[must_use]
    pub fn effective_shard_size(&self) -> usize {
        self.shard_size.unwrap_or(self.size).max(self.size)
    }

    /// Returns the effective `shard_min_doc_count`.
    #[must_use]
    pub fn effective_shard_min_doc_count(&self) -> u64 {
        self.shard_min_doc_count.unwrap_or(self.min_doc_count)
    }
}

/// Specification for the `adjacency_matrix` bucket aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdjacencyMatrixSpec {
    /// Named filter queries evaluated against each segment (max `100`).
    #[serde(skip)]
    pub filters: BTreeMap<String, quorix_query::Query>,
    /// Key separator joining pairs of matching filter names (default `"&"`).
    #[serde(default = "default_adjacency_separator")]
    pub separator: String,
    /// Return only the buckets of intersecting filters, not those of single filters.
    #[serde(default)]
    pub show_only_intersecting: bool,
}

fn default_adjacency_separator() -> String {
    DEFAULT_ADJACENCY_MATRIX_SEPARATOR.to_owned()
}

impl AdjacencyMatrixSpec {
    /// Creates an [`AdjacencyMatrixSpec`] with the default `"&"` separator.
    #[must_use]
    pub fn new(filters: BTreeMap<String, quorix_query::Query>) -> Self {
        Self {
            filters,
            separator: default_adjacency_separator(),
            show_only_intersecting: false,
        }
    }
}

/// Common field-level options shared by unary numeric/date metric aggregations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldMetricSpec {
    /// Target indexed Doc Values field name.
    pub field: String,
    /// Optional value substituted for documents missing `field`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<f64>,
    /// Optional numeric or date output format pattern (enables `*_as_string` output).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Optional explicit value type hint (`"long"`, `"double"`, `"date"`, etc.).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_type: Option<String>,
    /// Optional Painless `script` value source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script: Option<quorix_query::ScriptSpec>,
}

impl FieldMetricSpec {
    /// Creates a minimal [`FieldMetricSpec`] for `field`.
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            missing: None,
            format: None,
            value_type: None,
            script: None,
        }
    }

    /// Sets the `missing` substitution value.
    #[must_use]
    pub const fn with_missing(mut self, missing: f64) -> Self {
        self.missing = Some(missing);
        self
    }

    /// Sets the optional output `format`.
    #[must_use]
    pub fn with_format(mut self, format: impl Into<String>) -> Self {
        self.format = Some(format.into());
        self
    }

    /// Sets the optional `value_type` hint.
    #[must_use]
    pub fn with_value_type(mut self, value_type: impl Into<String>) -> Self {
        self.value_type = Some(value_type.into());
        self
    }
}

/// Specification for the `extended_stats` metric aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtendedStatsSpec {
    /// Common field/missing/format/value_type options.
    pub field_spec: FieldMetricSpec,
    /// Standard deviation multiplier for `std_deviation_bounds` (default `2.0`).
    pub sigma: f64,
}

impl ExtendedStatsSpec {
    /// Creates an [`ExtendedStatsSpec`] with the default `sigma = 2.0`.
    #[must_use]
    pub fn new(field_spec: FieldMetricSpec) -> Self {
        Self {
            field_spec,
            sigma: DEFAULT_EXTENDED_STATS_SIGMA,
        }
    }

    /// Overrides the `sigma` multiplier.
    #[must_use]
    pub const fn with_sigma(mut self, sigma: f64) -> Self {
        self.sigma = sigma;
        self
    }
}

/// Field and optional missing-value specification for one side of `weighted_avg`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightedAvgTerm {
    /// Target indexed Doc Values field name.
    pub field: String,
    /// Optional value substituted for documents missing `field`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<f64>,
}

impl WeightedAvgTerm {
    /// Creates a [`WeightedAvgTerm`] for `field` with no missing substitution.
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            missing: None,
        }
    }

    /// Sets the `missing` substitution value.
    #[must_use]
    pub const fn with_missing(mut self, missing: f64) -> Self {
        self.missing = Some(missing);
        self
    }
}

/// Specification for the `weighted_avg` metric aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightedAvgSpec {
    /// Value field configuration.
    pub value: WeightedAvgTerm,
    /// Weight field configuration.
    pub weight: WeightedAvgTerm,
    /// Optional output format pattern.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Optional explicit value type hint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_type: Option<String>,
}

/// Specification for the `cardinality` (HyperLogLog++) metric aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CardinalitySpec {
    /// Target indexed Doc Values field name.
    pub field: String,
    /// Threshold below which exact distinct counting is used (`1..=40_000`, default `3_000`).
    pub precision_threshold: usize,
    /// Optional substitution value for documents missing `field`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<TermsMissing>,
    /// Optional Painless `script` value source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script: Option<quorix_query::ScriptSpec>,
}

impl CardinalitySpec {
    /// Creates a [`CardinalitySpec`] with default `precision_threshold = 3_000`.
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            precision_threshold: DEFAULT_CARDINALITY_PRECISION_THRESHOLD,
            missing: None,
            script: None,
        }
    }

    /// Sets `precision_threshold`, clamping into `1..=40_000`.
    #[must_use]
    pub fn with_precision_threshold(mut self, threshold: usize) -> Self {
        self.precision_threshold = threshold.clamp(
            MIN_CARDINALITY_PRECISION_THRESHOLD,
            MAX_CARDINALITY_PRECISION_THRESHOLD,
        );
        self
    }

    /// Sets the optional `missing` substitution value.
    #[must_use]
    pub fn with_missing(mut self, missing: TermsMissing) -> Self {
        self.missing = Some(missing);
        self
    }
}

/// Sketch algorithm used by `percentiles` and `percentile_ranks`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum PercentileMethod {
    /// Merging T-Digest with configurable `compression` (default `100.0`).
    TDigest {
        /// Compression parameter controlling accuracy vs. memory.
        compression: f64,
    },
    /// HDR Histogram with `number_of_significant_value_digits` in `1..=5` (default `3`).
    Hdr {
        /// Significant value digits (`1..=5`).
        number_of_significant_value_digits: u8,
    },
}

impl Default for PercentileMethod {
    fn default() -> Self {
        Self::TDigest {
            compression: DEFAULT_TDIGEST_COMPRESSION,
        }
    }
}

/// Specification for the `percentiles` metric aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PercentilesSpec {
    /// Target indexed numeric Doc Values field name.
    pub field: String,
    /// Percentiles to compute in `0.0..=100.0` (default `[1, 5, 25, 50, 75, 95, 99]`).
    pub percents: Vec<f64>,
    /// Whether to return `values` as a keyed object (`true`) or array of `{key, value}` (`false`).
    pub keyed: bool,
    /// Optional value substituted for documents missing `field`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<f64>,
    /// Sketch algorithm (`TDigest` or `Hdr`).
    pub method: PercentileMethod,
}

impl PercentilesSpec {
    /// Creates a [`PercentilesSpec`] with OpenSearch defaults.
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            percents: DEFAULT_PERCENTILES.to_vec(),
            keyed: true,
            missing: None,
            method: PercentileMethod::default(),
        }
    }
}

/// Specification for the `percentile_ranks` metric aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PercentileRanksSpec {
    /// Target indexed numeric Doc Values field name.
    pub field: String,
    /// Threshold values for which to compute cumulative percentile ranks.
    pub values: Vec<f64>,
    /// Whether to return `values` as a keyed object (`true`) or array of `{key, value}` (`false`).
    pub keyed: bool,
    /// Optional value substituted for documents missing `field`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<f64>,
    /// Sketch algorithm (`TDigest` or `Hdr`).
    pub method: PercentileMethod,
}

impl PercentileRanksSpec {
    /// Creates a [`PercentileRanksSpec`] with OpenSearch defaults.
    #[must_use]
    pub fn new(field: impl Into<String>, values: Vec<f64>) -> Self {
        Self {
            field: field.into(),
            values,
            keyed: true,
            missing: None,
            method: PercentileMethod::default(),
        }
    }
}

/// Single entry emitted when `keyed: false` for `percentiles` / `percentile_ranks`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PercentileBucket {
    /// Requested percentile (e.g. `50.0`) or value threshold (for `percentile_ranks`).
    pub key: f64,
    /// Computed metric value (`null` on empty sets).
    pub value: Option<f64>,
    /// Formatted `value` (emitted when the aggregation has a `format` or reads a date).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_as_string: Option<String>,
}

/// OpenSearch 3.10.1 JSON-serializable result for `percentiles` and `percentile_ranks`.
#[derive(Debug, Clone, PartialEq)]
pub enum PercentilesResult {
    /// Keyed object representation: `{ "values": { "50.0": 42.5 } }`.
    Keyed {
        /// Map from formatted key (e.g. `"50.0"`) to computed value (`null` when empty).
        values: BTreeMap<String, Option<f64>>,
        /// Formatted values by the same key; each one is written as `"<key>_as_string"`.
        as_strings: BTreeMap<String, String>,
    },
    /// Unkeyed array representation: `{ "values": [{ "key": 50.0, "value": 42.5 }] }`.
    Unkeyed {
        /// List of `{ "key", "value" }` entries preserving requested order.
        values: Vec<PercentileBucket>,
    },
}

impl PercentilesResult {
    /// Keyed result without formatted companions.
    #[must_use]
    pub const fn keyed(values: BTreeMap<String, Option<f64>>) -> Self {
        Self::Keyed {
            values,
            as_strings: BTreeMap::new(),
        }
    }
}

impl Serialize for PercentilesResult {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{SerializeMap, SerializeStruct};

        struct Merged<'a> {
            values: &'a BTreeMap<String, Option<f64>>,
            as_strings: &'a BTreeMap<String, String>,
        }
        impl Serialize for Merged<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let mut map =
                    serializer.serialize_map(Some(self.values.len() + self.as_strings.len()))?;
                // The map sorts its keys as text, which puts `25.0` before `5.0`.
                let mut entries: Vec<_> = self.values.iter().collect();
                let number = |key: &str| key.parse::<f64>().unwrap_or(f64::NAN);
                entries.sort_by(|a, b| number(a.0).total_cmp(&number(b.0)));
                for (key, value) in entries {
                    map.serialize_entry(key, value)?;
                    if let Some(text) = self.as_strings.get(key) {
                        map.serialize_entry(&format!("{key}_as_string"), text)?;
                    }
                }
                map.end()
            }
        }
        let mut out = serializer.serialize_struct("PercentilesResult", 1)?;
        match self {
            Self::Keyed { values, as_strings } => {
                out.serialize_field("values", &Merged { values, as_strings })?;
            }
            Self::Unkeyed { values } => out.serialize_field("values", values)?,
        }
        out.end()
    }
}

impl<'de> Deserialize<'de> for PercentilesResult {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error;

        #[derive(Deserialize)]
        struct Raw {
            values: serde_json::Value,
        }
        let raw = Raw::deserialize(deserializer)?;
        match raw.values {
            serde_json::Value::Array(_) => Ok(Self::Unkeyed {
                values: serde_json::from_value(raw.values).map_err(D::Error::custom)?,
            }),
            serde_json::Value::Object(map) => {
                let mut values = BTreeMap::new();
                let mut as_strings = BTreeMap::new();
                for (key, value) in map {
                    match (key.strip_suffix("_as_string"), &value) {
                        (Some(base), serde_json::Value::String(text)) => {
                            as_strings.insert(base.to_owned(), text.clone());
                        }
                        _ => {
                            values.insert(
                                key,
                                serde_json::from_value(value).map_err(D::Error::custom)?,
                            );
                        }
                    }
                }
                Ok(Self::Keyed { values, as_strings })
            }
            other => Err(D::Error::custom(format!(
                "invalid percentiles values [{other}]"
            ))),
        }
    }
}

/// Formats a percentile or rank key matching OpenSearch (`50.0` -> `"50.0"`, `99.9` -> `"99.9"`).
#[must_use]
pub fn format_percentile_key(k: f64) -> String {
    if k.is_finite() && k.fract() == 0.0 {
        format!("{k:.1}")
    } else {
        format!("{k}")
    }
}

/// All metric aggregation specifications.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MetricAggSpec {
    /// Arithmetic mean (`avg`).
    Avg(FieldMetricSpec),
    /// Sum (`sum`).
    Sum(FieldMetricSpec),
    /// Minimum (`min`).
    Min(FieldMetricSpec),
    /// Maximum (`max`).
    Max(FieldMetricSpec),
    /// Count of non-null field values (`value_count`).
    ValueCount(FieldMetricSpec),
    /// Combined `count`, `min`, `max`, `avg`, `sum` (`stats`).
    Stats(FieldMetricSpec),
    /// Extended stats including Chan/Welford variance & std deviation bounds (`extended_stats`).
    ExtendedStats(ExtendedStatsSpec),
    /// Weighted average `sum(v * w) / sum(w)` (`weighted_avg`).
    WeightedAvg(WeightedAvgSpec),
    /// Distinct count estimate via HyperLogLog++ (`cardinality`).
    Cardinality(CardinalitySpec),
    /// Percentile estimates via T-Digest or HDR Histogram (`percentiles`).
    Percentiles(PercentilesSpec),
    /// Cumulative percentile ranks via T-Digest or HDR Histogram (`percentile_ranks`).
    PercentileRanks(PercentileRanksSpec),
    /// Top matching documents with batched winning-hit `_source` fetch (`top_hits`).
    TopHits(TopHitsSpec),
    /// Lightweight Doc Values top-N metrics without `_source` fetch (`top_metrics`).
    TopMetrics(TopMetricsSpec),
    /// Geographic bounding box over `geo_point` Doc Values (`geo_bounds`).
    GeoBounds(GeoBoundsSpec),
    /// Geographic centroid over `geo_point` Doc Values (`geo_centroid`).
    GeoCentroid(GeoCentroidSpec),
    /// Multivariate statistics over numeric Doc Values (`matrix_stats`).
    MatrixStats(MatrixStatsSpec),
    /// Median absolute deviation (`median_absolute_deviation`).
    MedianAbsoluteDeviation(MedianAbsoluteDeviationSpec),
    /// Variable-width histogram over numeric Doc Values (`variable_width_histogram`).
    VariableWidthHistogram(VariableWidthHistogramSpec),
}

impl MetricAggSpec {
    /// Returns the canonical OpenSearch aggregation type name.
    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::Avg(_) => "avg",
            Self::Sum(_) => "sum",
            Self::Min(_) => "min",
            Self::Max(_) => "max",
            Self::ValueCount(_) => "value_count",
            Self::Stats(_) => "stats",
            Self::ExtendedStats(_) => "extended_stats",
            Self::WeightedAvg(_) => "weighted_avg",
            Self::Cardinality(_) => "cardinality",
            Self::Percentiles(_) => "percentiles",
            Self::PercentileRanks(_) => "percentile_ranks",
            Self::TopHits(_) => "top_hits",
            Self::TopMetrics(_) => "top_metrics",
            Self::GeoBounds(_) => "geo_bounds",
            Self::GeoCentroid(_) => "geo_centroid",
            Self::MatrixStats(_) => "matrix_stats",
            Self::MedianAbsoluteDeviation(_) => "median_absolute_deviation",
            Self::VariableWidthHistogram(_) => "variable_width_histogram",
        }
    }

    /// Returns the primary target field name (for `weighted_avg`, returns `value.field`).
    #[must_use]
    pub fn primary_field(&self) -> &str {
        match self {
            Self::Avg(s)
            | Self::Sum(s)
            | Self::Min(s)
            | Self::Max(s)
            | Self::ValueCount(s)
            | Self::Stats(s) => &s.field,
            Self::ExtendedStats(s) => &s.field_spec.field,
            Self::WeightedAvg(s) => &s.value.field,
            Self::Cardinality(s) => &s.field,
            Self::Percentiles(s) => &s.field,
            Self::PercentileRanks(s) => &s.field,
            Self::TopHits(s) => s.sort.first().map_or("_score", |k| k.field.as_str()),
            Self::TopMetrics(s) => s.metrics.first().map_or("", |m| m.field.as_str()),
            Self::GeoBounds(s) => &s.field,
            Self::GeoCentroid(s) => &s.field,
            Self::MatrixStats(s) => s.fields.first().map_or("", String::as_str),
            Self::MedianAbsoluteDeviation(s) => &s.field,
            Self::VariableWidthHistogram(s) => &s.field,
        }
    }
}

/// Companion value of a `*_as_string` stats field.
///
/// OpenSearch renders it as a string for dates and formatted values, but as a JSON boolean for
/// `boolean` columns and as a JSON number for `unsigned_long` columns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AsString {
    /// Formatted text.
    Text(String),
    /// Plain JSON number.
    Number(f64),
    /// JSON boolean.
    Bool(bool),
}

impl From<String> for AsString {
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}

/// Finalized result of executing a single named aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AggResult {
    /// Metric aggregation result payload.
    Metric(MetricResult),
    /// `terms` bucket aggregation result payload.
    Terms(TermsResult),
    /// `multi_terms` bucket aggregation result payload.
    MultiTerms(MultiTermsResult),
    /// `rare_terms` bucket aggregation result payload.
    RareTerms(RareTermsResult),
    /// `significant_terms` bucket aggregation result payload.
    SignificantTerms(SignificantTermsResult),
    /// `significant_text` bucket aggregation result payload.
    SignificantText(SignificantTermsResult),
    /// `adjacency_matrix` bucket aggregation result payload.
    AdjacencyMatrix(AdjacencyMatrixResult),
    /// `histogram` bucket aggregation result payload.
    Histogram(HistogramResult),
    /// `date_histogram` bucket aggregation result payload.
    DateHistogram(DateHistogramResult),
    /// `auto_date_histogram` bucket aggregation result payload.
    AutoDateHistogram(AutoDateHistogramResult),
    /// `range` bucket aggregation result payload.
    Range(RangeResult),
    /// `date_range` bucket aggregation result payload.
    DateRange(DateRangeResult),
    /// `ip_range` bucket aggregation result payload.
    IpRange(IpRangeResult),
    /// `composite` bucket aggregation result payload.
    Composite(CompositeResult),
    /// `filter` single-bucket aggregation result payload.
    Filter(Box<SingleBucketResult>),
    /// `filters` multi-bucket aggregation result payload.
    Filters(FiltersResult),
    /// `missing` single-bucket aggregation result payload.
    Missing(Box<SingleBucketResult>),
    /// `global` single-bucket aggregation result payload.
    Global(Box<SingleBucketResult>),
    /// `sampler` single-bucket aggregation result payload.
    Sampler(Box<SingleBucketResult>),
    /// `diversified_sampler` single-bucket aggregation result payload.
    DiversifiedSampler(Box<SingleBucketResult>),
    /// `geo_distance` bucket aggregation result payload.
    GeoDistance(GeoDistanceResult),
    /// `geohash_grid` bucket aggregation result payload.
    GeohashGrid(GeoGridResult),
    /// `geotile_grid` bucket aggregation result payload.
    GeotileGrid(GeoGridResult),
    /// `geohex_grid` bucket aggregation result payload.
    GeohexGrid(GeoGridResult),
    /// Pipeline aggregation result payload.
    Pipeline(PipelineResult),
    /// `nested` single-bucket result payload.
    Nested(Box<SingleBucketResult>),
    /// `reverse_nested` single-bucket result payload.
    ReverseNested(Box<SingleBucketResult>),
    /// `children` single-bucket result payload.
    Children(Box<SingleBucketResult>),
    /// `parent` single-bucket result payload.
    Parent(Box<SingleBucketResult>),
    /// `scripted_metric` aggregation result payload.
    ScriptedMetric(ScriptedMetricResult),
}

/// `scripted_metric` result: the value produced by the reduce script, rendered as `{"value": ..}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScriptedMetricResult {
    /// Value returned by `reduce_script`.
    pub value: quorix_query::ScriptValue,
}

/// Typed key emitted inside a [`TermsBucket`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum BucketKey {
    /// String keyword key.
    String(String),
    /// Signed integer key (`long`, `date`).
    Integer(i64),
    /// Unsigned integer key (`unsigned_long`).
    Unsigned(u64),
    /// Floating-point key (`double`).
    Float(f64),
    /// Boolean key (`boolean`).
    Bool(bool),
}

impl BucketKey {
    /// Returns the canonical string form of this bucket key (for regex/value filtering and
    /// lexicographical tie-breaking).
    #[must_use]
    pub fn as_filter_string(&self) -> std::borrow::Cow<'_, str> {
        match self {
            Self::String(s) => std::borrow::Cow::Borrowed(s.as_str()),
            Self::Integer(v) => std::borrow::Cow::Owned(v.to_string()),
            Self::Unsigned(v) => std::borrow::Cow::Owned(v.to_string()),
            Self::Float(v) => std::borrow::Cow::Owned(v.to_string()),
            Self::Bool(v) => std::borrow::Cow::Borrowed(if *v { "true" } else { "false" }),
        }
    }
}

/// Single bucket emitted by a `terms` aggregation (`OpenSearch 3.10.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TermsBucket {
    /// Bucket key.
    pub key: BucketKey,
    /// Optional string representation (emitted for boolean/date buckets where OpenSearch adds it).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key_as_string: Option<String>,
    /// Number of documents in this bucket.
    pub doc_count: u64,
    /// Per-bucket error upper bound (emitted when `show_term_doc_count_error: true`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub doc_count_error_upper_bound: Option<i64>,
    /// Flattened nested sub-aggregation results.
    #[serde(flatten, default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sub_aggs: BTreeMap<String, AggResult>,
}

/// OpenSearch 3.10.1 JSON-serializable `terms` aggregation result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TermsResult {
    /// Upper bound on document count error across shards (`0` for exact single-shard K-way merge),
    /// or [`UNBOUNDED_ERROR`].
    pub doc_count_error_upper_bound: i64,
    /// Exact total document count across all qualifying buckets omitted after `size`.
    pub sum_other_doc_count: u64,
    /// Selected buckets in requested order.
    pub buckets: Vec<TermsBucket>,
}

/// Single bucket emitted by a `multi_terms` aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiTermsBucket {
    /// Composite tuple key matching the order of `terms`.
    pub key: Vec<BucketKey>,
    /// Pipe-joined string representation of `key` (e.g. `"a|b"`).
    pub key_as_string: String,
    /// Number of documents in this bucket.
    pub doc_count: u64,
    /// Per-bucket error upper bound (emitted when `show_term_doc_count_error: true`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub doc_count_error_upper_bound: Option<i64>,
    /// Flattened nested sub-aggregation results.
    #[serde(flatten, default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sub_aggs: BTreeMap<String, AggResult>,
}

/// OpenSearch 3.10.1 JSON-serializable `multi_terms` aggregation result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiTermsResult {
    /// Upper bound on document count error across shards (`0` on single shard).
    pub doc_count_error_upper_bound: i64,
    /// Total document count across qualifying buckets omitted after `size`.
    pub sum_other_doc_count: u64,
    /// Selected composite-key buckets.
    pub buckets: Vec<MultiTermsBucket>,
}

/// OpenSearch 3.10.1 JSON-serializable `rare_terms` aggregation result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RareTermsResult {
    /// Rare term buckets sorted ascending by `(doc_count, key)`.
    pub buckets: Vec<TermsBucket>,
}

/// Single bucket emitted by `significant_terms` and `significant_text`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignificantTermsBucket {
    /// Bucket term key.
    pub key: BucketKey,
    /// Formatted key (emitted when the aggregation has a `format`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_as_string: Option<String>,
    /// Foreground document count for this term.
    pub doc_count: u64,
    /// Computed significance score.
    pub score: f64,
    /// Background document count for this term.
    pub bg_count: u64,
    /// Flattened nested sub-aggregation results.
    #[serde(flatten, default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sub_aggs: BTreeMap<String, AggResult>,
}

/// OpenSearch 3.10.1 JSON-serializable `significant_terms` / `significant_text` result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignificantTermsResult {
    /// Total foreground document count; absent when no segment maps the field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc_count: Option<u64>,
    /// Total background document count; absent when no segment maps the field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bg_count: Option<u64>,
    /// Ranked significant term buckets.
    pub buckets: Vec<SignificantTermsBucket>,
}

/// OpenSearch 3.10.1 JSON-serializable `adjacency_matrix` aggregation result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdjacencyMatrixResult {
    /// Single-filter and pairwise intersection buckets sorted lexicographically by key.
    pub buckets: Vec<TermsBucket>,
}

/// `std_deviation_bounds` sub-object emitted by `extended_stats` (`OpenSearch 3.10.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StdDeviationBounds {
    /// Upper bound (`avg + sigma * std_deviation_population`).
    #[serde(serialize_with = "serialize_stat_f64")]
    pub upper: Option<f64>,
    /// Lower bound (`avg - sigma * std_deviation_population`).
    #[serde(serialize_with = "serialize_stat_f64")]
    pub lower: Option<f64>,
    /// Population upper bound (`avg + sigma * std_deviation_population`).
    #[serde(serialize_with = "serialize_stat_f64")]
    pub upper_population: Option<f64>,
    /// Population lower bound (`avg - sigma * std_deviation_population`).
    #[serde(serialize_with = "serialize_stat_f64")]
    pub lower_population: Option<f64>,
    /// Sample upper bound (`avg + sigma * std_deviation_sampling`, `null` if `count < 2`).
    #[serde(serialize_with = "serialize_stat_f64")]
    pub upper_sampling: Option<f64>,
    /// Sample lower bound (`avg - sigma * std_deviation_sampling`, `null` if `count < 2`).
    #[serde(serialize_with = "serialize_stat_f64")]
    pub lower_sampling: Option<f64>,
}

impl StdDeviationBounds {
    /// Empty bounds (all `null`) for empty sets.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            upper: None,
            lower: None,
            upper_population: None,
            lower_population: None,
            upper_sampling: None,
            lower_sampling: None,
        }
    }
}

/// `std_deviation_bounds_as_string` sub-object emitted next to a formatted `extended_stats`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StdDeviationBoundsText {
    /// Formatted `upper`.
    pub upper: Option<String>,
    /// Formatted `lower`.
    pub lower: Option<String>,
    /// Formatted `upper_population`.
    pub upper_population: Option<String>,
    /// Formatted `lower_population`.
    pub lower_population: Option<String>,
    /// Formatted `upper_sampling`.
    pub upper_sampling: Option<String>,
    /// Formatted `lower_sampling`.
    pub lower_sampling: Option<String>,
}

impl StdDeviationBounds {
    /// Renders every bound with `render`; `None` when none of them renders.
    pub fn as_text(
        &self,
        render: impl Fn(Option<f64>) -> Option<String>,
    ) -> Option<StdDeviationBoundsText> {
        let text = StdDeviationBoundsText {
            upper: render(self.upper),
            lower: render(self.lower),
            upper_population: render(self.upper_population),
            lower_population: render(self.lower_population),
            upper_sampling: render(self.upper_sampling),
            lower_sampling: render(self.lower_sampling),
        };
        (text.upper.is_some() || text.lower.is_some()).then_some(text)
    }
}

/// Exact OpenSearch 3.10.1 JSON-serializable metric aggregation result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MetricResult {
    /// Single scalar value result (`avg`, `sum`, `min`, `max`, `weighted_avg`).
    Single {
        /// Computed metric value (`null` on empty sets for `avg`/`min`/`max`/`weighted_avg`;
        /// `0.0` for `sum`).
        value: Option<f64>,
        /// Optional formatted representation when `format` is configured.
        #[serde(skip_serializing_if = "Option::is_none")]
        value_as_string: Option<String>,
    },
    /// Exact integer count result (`value_count`).
    ValueCount {
        /// Count of values observed across live/permitted documents.
        value: u64,
    },
    /// Basic statistics result (`stats`).
    Stats {
        /// Number of values observed.
        count: u64,
        /// Minimum value (`null` when `count == 0`).
        min: Option<f64>,
        /// Maximum value (`null` when `count == 0`).
        max: Option<f64>,
        /// Arithmetic mean (`null` when `count == 0`).
        avg: Option<f64>,
        /// Sum (`0.0` when `count == 0`).
        sum: f64,
        /// Optional formatted `min`.
        #[serde(skip_serializing_if = "Option::is_none")]
        min_as_string: Option<AsString>,
        /// Optional formatted `max`.
        #[serde(skip_serializing_if = "Option::is_none")]
        max_as_string: Option<AsString>,
        /// Optional formatted `avg`.
        #[serde(skip_serializing_if = "Option::is_none")]
        avg_as_string: Option<AsString>,
        /// Optional formatted `sum`.
        #[serde(skip_serializing_if = "Option::is_none")]
        sum_as_string: Option<AsString>,
    },
    /// Extended statistics result (`extended_stats`).
    ExtendedStats(Box<ExtendedStatsResult>),
    /// Approximate distinct count result (`cardinality`).
    Cardinality {
        /// Estimated (or exact when `<= precision_threshold`) distinct value count.
        value: u64,
    },
    /// Percentiles or percentile_ranks result (`percentiles`, `percentile_ranks`).
    Percentiles(PercentilesResult),
    /// Top matching documents result (`top_hits`).
    TopHits(Box<TopHitsResult>),
    /// Top metrics Doc Values result (`top_metrics`).
    TopMetrics(TopMetricsResult),
    /// Geographic bounding box result (`geo_bounds`).
    GeoBounds(GeoBoundsResult),
    /// Geographic centroid result (`geo_centroid`).
    GeoCentroid(GeoCentroidResult),
    /// Multivariate matrix statistics result (`matrix_stats`).
    MatrixStats(Box<MatrixStatsResult>),
    /// Variable-width histogram result (`variable_width_histogram`).
    VariableWidthHistogram(VariableWidthHistogramResult),
}

/// Sort direction for `top_hits` and `top_metrics`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TopSortOrder {
    /// Ascending order.
    Asc,
    /// Descending order.
    #[default]
    Desc,
}

/// Missing-value placement for `top_hits` and `top_metrics` sorts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TopSortMissing {
    /// Place missing values before all present values (`_first`).
    #[serde(rename = "_first")]
    First,
    /// Place missing values after all present values (`_last`).
    #[serde(rename = "_last")]
    Last,
}

/// Sort specification entry for `top_hits` and `top_metrics`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopSortSpec {
    /// Field name (or `_score` / `_doc`).
    pub field: String,
    /// Sort direction.
    #[serde(default)]
    pub order: TopSortOrder,
    /// Optional missing-value placement (`_first` / `_last`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<TopSortMissing>,
    /// Which of several values of a document counts; the smallest of an ascending sort and the
    /// largest of a descending one when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<SortMode>,
    /// The mapping of a searched index has the field. The segments do not tell this for a field
    /// that no document holds.
    #[serde(skip)]
    pub mapped: bool,
}

impl TopSortSpec {
    /// Creates a sort entry for `field` and `order`.
    #[must_use]
    pub fn new(field: impl Into<String>, order: TopSortOrder) -> Self {
        Self {
            field: field.into(),
            order,
            missing: None,
            mode: None,
            mapped: false,
        }
    }

    /// The mode the sort reads a document with several values with.
    #[must_use]
    pub fn effective_mode(&self) -> SortMode {
        self.mode.unwrap_or(match self.order {
            TopSortOrder::Asc => SortMode::Min,
            TopSortOrder::Desc => SortMode::Max,
        })
    }
}

/// `_source` projection specification for `top_hits`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TopHitsSourceSpec {
    /// Emit full `_source` (`true` / default).
    #[default]
    All,
    /// Do not fetch or emit `_source` (`false`).
    None,
    /// Emit only fields matching `includes` and not matching `excludes`.
    Filter {
        /// Wildcard-enabled include field paths.
        #[serde(default)]
        includes: Vec<String>,
        /// Wildcard-enabled exclude field paths.
        #[serde(default)]
        excludes: Vec<String>,
    },
}

/// Specification for the `top_hits` metric aggregation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopHitsSpec {
    /// Number of leading hits to skip (default `0`).
    #[serde(default)]
    pub from: usize,
    /// Maximum number of hits to return after `from` (default `3`).
    #[serde(default = "default_top_hits_size")]
    pub size: usize,
    /// Sort criteria (defaults to `[{ field: "_score", order: desc }]` when empty).
    #[serde(default)]
    pub sort: Vec<TopSortSpec>,
    /// `_source` inclusion/exclusion policy.
    #[serde(default)]
    pub source: TopHitsSourceSpec,
    /// Optional explicit `stored_fields` list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stored_fields: Option<Vec<String>>,
    /// Optional `docvalue_fields` list fetched from Doc Values.
    #[serde(default)]
    pub docvalue_fields: Vec<String>,
    /// Emit `_version` on hits.
    #[serde(default)]
    pub version: bool,
    /// Emit `_seq_no` and `_primary_term` on hits.
    #[serde(default)]
    pub seq_no_primary_term: bool,
    /// Track scores even when sorting on fields.
    #[serde(default)]
    pub track_scores: bool,
    /// Explain the score of every hit.
    #[serde(default)]
    pub explain: bool,
    /// Raw `highlight` object, applied by the search layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub highlight: Option<String>,
    /// Raw `script_fields` object, applied by the search layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_fields: Option<String>,
    /// Raw `fields` array, applied by the search layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fields: Option<String>,
    /// Raw `docvalue_fields` array (entries may carry a `format`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub docvalue_fields_raw: Option<String>,
}

impl TopHitsSpec {
    /// The hits need data that only the search layer can compute.
    #[must_use]
    pub fn needs_search_layer(&self) -> bool {
        self.stored_names().is_some()
            || self.explain
            || self.highlight.is_some()
            || self.script_fields.is_some()
            || self.fields.is_some()
            || self.docvalue_fields_raw.is_some()
            || self.version
            || self.seq_no_primary_term
    }

    /// The `stored_fields` when they name fields and not only the source.
    #[must_use]
    pub fn stored_names(&self) -> Option<&[String]> {
        self.stored_fields.as_deref().filter(|names| {
            names.iter().any(|name| name != "_source") && !names.iter().any(|name| name == "_none_")
        })
    }
}

const fn default_top_hits_size() -> usize {
    DEFAULT_TOP_HITS_SIZE
}

impl Default for TopHitsSpec {
    fn default() -> Self {
        Self {
            from: 0,
            size: DEFAULT_TOP_HITS_SIZE,
            sort: Vec::new(),
            source: TopHitsSourceSpec::All,
            stored_fields: None,
            docvalue_fields: Vec::new(),
            version: false,
            seq_no_primary_term: false,
            track_scores: false,
            explain: false,
            highlight: None,
            script_fields: None,
            fields: None,
            docvalue_fields_raw: None,
        }
    }
}

/// Single metric field entry inside `top_metrics`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopMetricsField {
    /// Target Doc Values field name.
    pub field: String,
}

impl TopMetricsField {
    /// Creates a new `top_metrics` field request.
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
        }
    }
}

/// Specification for the `top_metrics` metric aggregation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopMetricsSpec {
    /// Maximum number of top rows to return (default `1`).
    #[serde(default = "default_top_metrics_size")]
    pub size: usize,
    /// Doc Values metric fields to emit for each winning document.
    pub metrics: Vec<TopMetricsField>,
    /// Sort criteria determining winning documents.
    #[serde(default)]
    pub sort: Vec<TopSortSpec>,
}

const fn default_top_metrics_size() -> usize {
    DEFAULT_TOP_METRICS_SIZE
}

impl Default for TopMetricsSpec {
    fn default() -> Self {
        Self {
            size: DEFAULT_TOP_METRICS_SIZE,
            metrics: Vec::new(),
            sort: Vec::new(),
        }
    }
}

/// Specification for the `geo_bounds` metric aggregation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeoBoundsSpec {
    /// Target `geo_point` Doc Values field name.
    pub field: String,
    /// Wrap longitude across `±180°` to minimize bounding box width (default `true`).
    #[serde(default = "default_wrap_longitude")]
    pub wrap_longitude: bool,
}

const fn default_wrap_longitude() -> bool {
    true
}

impl GeoBoundsSpec {
    /// Creates a `geo_bounds` spec with default `wrap_longitude: true`.
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            wrap_longitude: true,
        }
    }
}

/// Specification for the `geo_centroid` metric aggregation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeoCentroidSpec {
    /// Target `geo_point` Doc Values field name.
    pub field: String,
}

impl GeoCentroidSpec {
    /// Creates a `geo_centroid` spec for `field`.
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
        }
    }
}

/// Multi-value reduction mode for `matrix_stats` (`OpenSearch 3.10.1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatrixStatsMode {
    /// Arithmetic mean of values per document (default).
    #[default]
    Avg,
    /// Minimum value per document.
    Min,
    /// Maximum value per document.
    Max,
    /// Sum of values per document.
    Sum,
    /// Median value per document.
    Median,
}

/// Specification for the `matrix_stats` multivariate metric aggregation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MatrixStatsSpec {
    /// Numeric Doc Values fields to include in the matrix.
    pub fields: Vec<String>,
    /// Multi-value reduction mode per document.
    #[serde(default)]
    pub mode: MatrixStatsMode,
    /// Per-field missing-value substitutions.
    #[serde(default)]
    pub missing: BTreeMap<String, f64>,
}

/// Default compression factor for `median_absolute_deviation`.
pub const DEFAULT_MAD_COMPRESSION: f64 = 1000.0;

const fn default_mad_compression() -> f64 {
    DEFAULT_MAD_COMPRESSION
}

/// Specification for the `median_absolute_deviation` metric aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MedianAbsoluteDeviationSpec {
    /// Target numeric Doc Values field.
    pub field: String,
    /// Optional T-Digest compression parameter accepted by OpenSearch (defaults to `1000.0`).
    #[serde(default = "default_mad_compression")]
    pub compression: f64,
    /// Optional missing-value substitution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<f64>,
    /// Optional output format string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
}

/// Default target bucket count for `variable_width_histogram`.
pub const DEFAULT_VARIABLE_WIDTH_HISTOGRAM_BUCKETS: usize = 10;

const fn default_variable_width_histogram_buckets() -> usize {
    DEFAULT_VARIABLE_WIDTH_HISTOGRAM_BUCKETS
}

/// Specification for the `variable_width_histogram` aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VariableWidthHistogramSpec {
    /// Target numeric Doc Values field.
    pub field: String,
    /// Target number of buckets (defaults to `10`).
    #[serde(default = "default_variable_width_histogram_buckets")]
    pub buckets: usize,
    /// Optional initial buffer size accepted by OpenSearch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_buffer: Option<usize>,
    /// Optional shard size accepted by OpenSearch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_size: Option<usize>,
    /// Optional missing-value substitution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<f64>,
}

/// Single bucket emitted by `variable_width_histogram`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VariableWidthHistogramBucket {
    /// Minimum value in this bucket.
    pub min: f64,
    /// Weighted mean (centroid) of values in this bucket.
    pub key: f64,
    /// Maximum value in this bucket.
    pub max: f64,
    /// Number of values in this bucket.
    pub doc_count: u64,
    /// Flattened nested sub-aggregation results.
    #[serde(flatten, default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sub_aggs: BTreeMap<String, AggResult>,
}

/// JSON-serializable result payload for `variable_width_histogram`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VariableWidthHistogramResult {
    /// Variable-width histogram buckets ordered ascending by `key`.
    pub buckets: Vec<VariableWidthHistogramBucket>,
}

/// Raw pre-encoded JSON fragment (zero-DOM storage for `_source` payloads in `top_hits`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawJsonSource(pub String);

impl Serialize for RawJsonSource {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use sonic_rs::Read;
        use sonic_rs::parser::Parser;

        fn peek_ws(parser: &mut Parser<Read<'_>>) -> Option<u8> {
            use sonic_rs::reader::Reader as _;
            while let Some(b) = parser.read.peek() {
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                    parser.read.eat(1);
                } else {
                    return Some(b);
                }
            }
            None
        }

        fn ser_node<S: serde::Serializer>(
            parser: &mut Parser<Read<'_>>,
            raw: &[u8],
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            use serde::ser::{SerializeMap, SerializeSeq};
            use sonic_rs::reader::Reader as _;

            let Some(b) = peek_ws(parser) else {
                return Err(serde::ser::Error::custom("unexpected EOF in RawJsonSource"));
            };
            match b {
                b'n' => {
                    parser
                        .skip_one(true)
                        .map_err(|e| serde::ser::Error::custom(e.to_string()))?;
                    serializer.serialize_unit()
                }
                b't' => {
                    parser
                        .skip_one(true)
                        .map_err(|e| serde::ser::Error::custom(e.to_string()))?;
                    serializer.serialize_bool(true)
                }
                b'f' => {
                    parser
                        .skip_one(true)
                        .map_err(|e| serde::ser::Error::custom(e.to_string()))?;
                    serializer.serialize_bool(false)
                }
                b'"' => {
                    parser.read.eat(1);
                    let mut buf = Vec::with_capacity(32);
                    let s = parser
                        .parse_str(&mut buf)
                        .map_err(|e| serde::ser::Error::custom(e.to_string()))?;
                    serializer.serialize_str(&s)
                }
                b'[' => {
                    parser.read.eat(1);
                    let mut seq = serializer.serialize_seq(None)?;
                    let mut first = true;
                    loop {
                        match peek_ws(parser) {
                            Some(b']') => {
                                parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !first => {
                                parser.read.eat(1);
                                let _ = peek_ws(parser);
                            }
                            Some(_) if first => {}
                            _ => {
                                return Err(serde::ser::Error::custom(
                                    "malformed array in RawJsonSource",
                                ));
                            }
                        }
                        first = false;
                        let start = parser.offset();
                        parser
                            .skip_one(true)
                            .map_err(|e| serde::ser::Error::custom(e.to_string()))?;
                        let end = parser.offset().min(raw.len());
                        let elem = std::str::from_utf8(&raw[start..end])
                            .map_err(serde::ser::Error::custom)?;
                        seq.serialize_element(&RawJsonSource(elem.to_owned()))?;
                    }
                    seq.end()
                }
                b'{' => {
                    parser.read.eat(1);
                    let mut map = serializer.serialize_map(None)?;
                    let mut key_buf = Vec::with_capacity(32);
                    let mut first = true;
                    loop {
                        match peek_ws(parser) {
                            Some(b'}') => {
                                parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !first => {
                                parser.read.eat(1);
                            }
                            Some(b'"') if first => {}
                            _ => {
                                return Err(serde::ser::Error::custom(
                                    "malformed object in RawJsonSource",
                                ));
                            }
                        }
                        first = false;
                        if peek_ws(parser) != Some(b'"') {
                            return Err(serde::ser::Error::custom(
                                "expected string key in RawJsonSource",
                            ));
                        }
                        parser.read.eat(1);
                        key_buf.clear();
                        let key: String = parser
                            .parse_str(&mut key_buf)
                            .map_err(|e| serde::ser::Error::custom(e.to_string()))?
                            .to_owned();
                        if peek_ws(parser) != Some(b':') {
                            return Err(serde::ser::Error::custom("expected ':' in RawJsonSource"));
                        }
                        parser.read.eat(1);
                        let Some(_) = peek_ws(parser) else {
                            return Err(serde::ser::Error::custom(
                                "unexpected EOF after ':' in RawJsonSource",
                            ));
                        };
                        let start = parser.offset();
                        parser
                            .skip_one(true)
                            .map_err(|e| serde::ser::Error::custom(e.to_string()))?;
                        let end = parser.offset().min(raw.len());
                        let val_str = std::str::from_utf8(&raw[start..end])
                            .map_err(serde::ser::Error::custom)?;
                        map.serialize_entry(&key, &RawJsonSource(val_str.to_owned()))?;
                    }
                    map.end()
                }
                _ => {
                    let start = parser.offset();
                    parser
                        .skip_one(true)
                        .map_err(|e| serde::ser::Error::custom(e.to_string()))?;
                    let end = parser.offset().min(raw.len());
                    let num = std::str::from_utf8(&raw[start..end])
                        .map_err(serde::ser::Error::custom)?
                        .trim();
                    if let Ok(u) = num.parse::<u64>() {
                        serializer.serialize_u64(u)
                    } else if let Ok(i) = num.parse::<i64>() {
                        serializer.serialize_i64(i)
                    } else if let Ok(f) = num.parse::<f64>() {
                        serializer.serialize_f64(f)
                    } else {
                        Err(serde::ser::Error::custom(format!(
                            "invalid number in RawJsonSource: {num}"
                        )))
                    }
                }
            }
        }

        let raw = self.0.as_bytes();
        let mut parser = Parser::new(Read::from(raw));
        ser_node(&mut parser, raw, serializer)
    }
}

impl<'de> Deserialize<'de> for RawJsonSource {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct JsonCaptureVisitor;

        impl<'de> serde::de::Visitor<'de> for JsonCaptureVisitor {
            type Value = String;

            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str("any valid JSON value")
            }

            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
                Ok(if v { "true" } else { "false" }.to_owned())
            }
            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                Ok(v.to_string())
            }
            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                Ok(v.to_string())
            }
            fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E> {
                Ok(v.to_string())
            }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                serde_json::to_string(v).map_err(E::custom)
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok("null".to_owned())
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok("null".to_owned())
            }
            fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                deserializer.deserialize_any(self)
            }
            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut out = String::from("[");
                let mut first = true;
                while let Some(elem) = seq.next_element::<RawJsonSource>()? {
                    if !first {
                        out.push(',');
                    }
                    first = false;
                    out.push_str(&elem.0);
                }
                out.push(']');
                Ok(out)
            }
            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut out = String::from("{");
                let mut first = true;
                while let Some((k, v)) = map.next_entry::<String, RawJsonSource>()? {
                    if !first {
                        out.push(',');
                    }
                    first = false;
                    let qk = serde_json::to_string(&k).map_err(serde::de::Error::custom)?;
                    out.push_str(&qk);
                    out.push(':');
                    out.push_str(&v.0);
                }
                out.push('}');
                Ok(out)
            }
        }

        deserializer
            .deserialize_any(JsonCaptureVisitor)
            .map(RawJsonSource)
    }
}

/// Typed scalar value emitted in `sort` arrays and `top_metrics.top[].metrics` / `fields`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TopValue {
    /// Null / missing value.
    Null,
    /// Boolean value.
    Bool(bool),
    /// Signed 64-bit integer value.
    I64(i64),
    /// Unsigned 64-bit integer value.
    U64(u64),
    /// 64-bit floating-point value.
    F64(f64),
    /// UTF-8 string keyword value.
    String(String),
}

/// `hits.total` sub-object emitted by `top_hits`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopHitsTotal {
    /// Exact total number of matching documents in the bucket.
    pub value: u64,
    /// Relation (`"eq"`).
    pub relation: String,
}

/// Single document entry inside `top_hits.hits.hits`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopHitEntry {
    /// Index the document lives in (`_index`); absent in results of nodes that did not send it.
    #[serde(rename = "_index", default, skip_serializing_if = "Option::is_none")]
    pub index: Option<String>,
    /// Document identifier (`_id`).
    #[serde(rename = "_id")]
    pub id: String,
    /// Document relevance score (`null` when not scored).
    #[serde(rename = "_score")]
    pub score: Option<f64>,
    /// Optional document version when `version: true`.
    #[serde(rename = "_version", skip_serializing_if = "Option::is_none")]
    pub version: Option<u64>,
    /// Optional sequence number when `seq_no_primary_term: true`.
    #[serde(rename = "_seq_no", skip_serializing_if = "Option::is_none")]
    pub seq_no: Option<u64>,
    /// Optional primary term when `seq_no_primary_term: true`.
    #[serde(rename = "_primary_term", skip_serializing_if = "Option::is_none")]
    pub primary_term: Option<u64>,
    /// Routing the document was written with (`_routing`).
    #[serde(rename = "_routing", default, skip_serializing_if = "Option::is_none")]
    pub routing: Option<String>,
    /// Optional raw/projected `_source` JSON payload.
    #[serde(rename = "_source", skip_serializing_if = "Option::is_none")]
    pub source: Option<RawJsonSource>,
    /// Optional `docvalue_fields` / `stored_fields` map.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fields: BTreeMap<String, Vec<TopValue>>,
    /// Sort values for this hit (omitted when no sort criteria are emitted).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sort: Vec<TopValue>,
    /// Place of a nested document inside its root document (`_nested`).
    #[serde(rename = "_nested", default, skip_serializing_if = "Option::is_none")]
    pub nested: Option<serde_json::Value>,
}

/// Inner `hits` envelope inside `top_hits`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopHitsHitsBlock {
    /// Total matching documents in the bucket.
    pub total: TopHitsTotal,
    /// Maximum relevance score (`null` when unscored).
    pub max_score: Option<f64>,
    /// Selected top hits (`from..from+size`).
    pub hits: Vec<TopHitEntry>,
}

/// OpenSearch 3.10.1 JSON-serializable `top_hits` result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopHitsResult {
    /// `hits` wrapper object.
    pub hits: TopHitsHitsBlock,
}

/// Single winning row emitted inside `top_metrics.top`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopMetricEntry {
    /// Sort key values for the winning document.
    pub sort: Vec<TopValue>,
    /// Requested metric values read exclusively from Doc Values.
    pub metrics: BTreeMap<String, TopValue>,
}

/// OpenSearch 3.10.1 JSON-serializable `top_metrics` result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopMetricsResult {
    /// Winning rows in requested sort order.
    pub top: Vec<TopMetricEntry>,
}

/// Geographic coordinate pair `{ "lat": ..., "lon": ... }`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeoPointValue {
    /// Latitude in degrees `[-90, 90]`.
    pub lat: f64,
    /// Longitude in degrees `[-180, 180]`.
    pub lon: f64,
}

/// Geographic bounding box `{ "top_left": ..., "bottom_right": ... }`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeoBoundsBox {
    /// Northwest corner (`max_lat`, `min_lon` or wrapped `pos_lon_min`).
    pub top_left: GeoPointValue,
    /// Southeast corner (`min_lat`, `max_lon` or wrapped `neg_lon_max`).
    pub bottom_right: GeoPointValue,
}

/// OpenSearch 3.10.1 JSON-serializable `geo_bounds` result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoBoundsResult {
    /// Bounding box (omitted on empty buckets).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bounds: Option<GeoBoundsBox>,
}

/// OpenSearch 3.10.1 JSON-serializable `geo_centroid` result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoCentroidResult {
    /// Centroid coordinate (omitted when `count == 0`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub location: Option<GeoPointValue>,
    /// Number of valid `geo_point` values accumulated.
    pub count: u64,
}

/// A number that is not a number is written as the text `"NaN"`, like OpenSearch does.
fn nan_as_string_opt<S: serde::Serializer>(value: &Option<f64>, ser: S) -> Result<S::Ok, S::Error> {
    match value {
        Some(v) if v.is_nan() => ser.serialize_str("NaN"),
        Some(v) => ser.serialize_f64(*v),
        None => ser.serialize_none(),
    }
}

fn nan_as_string_map<S: serde::Serializer>(
    map: &BTreeMap<String, f64>,
    ser: S,
) -> Result<S::Ok, S::Error> {
    use serde::ser::SerializeMap;
    let mut out = ser.serialize_map(Some(map.len()))?;
    for (key, value) in map {
        if value.is_nan() {
            out.serialize_entry(key, "NaN")?;
        } else {
            out.serialize_entry(key, value)?;
        }
    }
    out.end()
}

/// Per-field statistics entry inside `matrix_stats.fields`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatrixStatsFieldResult {
    /// Field name.
    pub name: String,
    /// Number of observations for this field.
    pub count: u64,
    /// Arithmetic mean (`null` if `count == 0`).
    pub mean: Option<f64>,
    /// Sample variance (`null` if `count < 2`).
    pub variance: Option<f64>,
    /// Standardized 3rd central moment skewness (`"NaN"` for zero variance).
    #[serde(serialize_with = "nan_as_string_opt")]
    pub skewness: Option<f64>,
    /// Standardized 4th central moment kurtosis (`"NaN"` for zero variance).
    #[serde(serialize_with = "nan_as_string_opt")]
    pub kurtosis: Option<f64>,
    /// Pairwise sample covariance map.
    #[serde(serialize_with = "nan_as_string_map")]
    pub covariance: BTreeMap<String, f64>,
    /// Pairwise Pearson correlation map.
    #[serde(serialize_with = "nan_as_string_map")]
    pub correlation: BTreeMap<String, f64>,
}

/// OpenSearch 3.10.1 JSON-serializable `matrix_stats` result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatrixStatsResult {
    /// Number of documents contributing at least one value (or missing substitution).
    pub doc_count: u64,
    /// Per-field multivariate statistics entries.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fields: Vec<MatrixStatsFieldResult>,
}

/// Boxed payload for [`MetricResult::ExtendedStats`] to keep [`MetricResult`] compact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtendedStatsResult {
    /// Number of values observed.
    pub count: u64,
    /// Minimum value (`null` when `count == 0`).
    pub min: Option<f64>,
    /// Maximum value (`null` when `count == 0`).
    pub max: Option<f64>,
    /// Arithmetic mean (`null` when `count == 0`).
    pub avg: Option<f64>,
    /// Sum (`0.0` when `count == 0`).
    pub sum: f64,
    /// Sum of squared values (`null` when `count == 0`).
    #[serde(serialize_with = "serialize_stat_f64")]
    pub sum_of_squares: Option<f64>,
    /// Population variance (`null` when `count == 0`).
    #[serde(serialize_with = "serialize_stat_f64")]
    pub variance: Option<f64>,
    /// Population variance (`null` when `count == 0`).
    #[serde(serialize_with = "serialize_stat_f64")]
    pub variance_population: Option<f64>,
    /// Sample variance (`null` when `count < 2`).
    #[serde(serialize_with = "serialize_stat_f64")]
    pub variance_sampling: Option<f64>,
    /// Population standard deviation (`null` when `count == 0`).
    #[serde(serialize_with = "serialize_stat_f64")]
    pub std_deviation: Option<f64>,
    /// Population standard deviation (`null` when `count == 0`).
    #[serde(serialize_with = "serialize_stat_f64")]
    pub std_deviation_population: Option<f64>,
    /// Sample standard deviation (`null` when `count < 2`).
    #[serde(serialize_with = "serialize_stat_f64")]
    pub std_deviation_sampling: Option<f64>,
    /// Standard deviation bounds at `± sigma`.
    pub std_deviation_bounds: StdDeviationBounds,
    /// Optional formatted `min`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_as_string: Option<AsString>,
    /// Optional formatted `max`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_as_string: Option<AsString>,
    /// Optional formatted `avg`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub avg_as_string: Option<AsString>,
    /// Optional formatted `sum`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sum_as_string: Option<AsString>,
    /// Optional formatted `sum_of_squares`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sum_of_squares_as_string: Option<AsString>,
    /// Optional formatted `variance`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub variance_as_string: Option<AsString>,
    /// Optional formatted `variance_population`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub variance_population_as_string: Option<AsString>,
    /// Optional formatted `variance_sampling`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub variance_sampling_as_string: Option<AsString>,
    /// Optional formatted `std_deviation`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub std_deviation_as_string: Option<String>,
    /// Optional formatted `std_deviation_population`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub std_deviation_population_as_string: Option<String>,
    /// Optional formatted `std_deviation_sampling`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub std_deviation_sampling_as_string: Option<String>,
    /// Optional formatted `std_deviation_bounds`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub std_deviation_bounds_as_string: Option<StdDeviationBoundsText>,
}

/// Serializes a statistic like OpenSearch: non-finite values render as the strings `"NaN"`,
/// `"Infinity"` and `"-Infinity"`, an absent value as `null`.
fn serialize_stat_f64<S: serde::Serializer>(
    value: &Option<f64>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match value {
        None => serializer.serialize_none(),
        Some(v) if v.is_nan() => serializer.serialize_str("NaN"),
        Some(v) if v.is_infinite() => {
            serializer.serialize_str(if *v > 0.0 { "Infinity" } else { "-Infinity" })
        }
        Some(v) => serializer.serialize_f64(*v),
    }
}

/// Formats an optional `f64` with the configured decimal `format` pattern.
#[must_use]
pub fn format_optional_value(value: Option<f64>, format: Option<&str>) -> Option<String> {
    crate::decimal_format::format_decimal(value?, format?)
}

// ================================================================================================
// Histogram, Date Histogram, Auto Date Histogram, Range, Date Range & IP Range
// ================================================================================================

/// Inclusive min/max bounds for `extended_bounds` and `hard_bounds`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bounds<T> {
    /// Inclusive lower bound.
    pub min: T,
    /// Inclusive upper bound.
    pub max: T,
}

impl<T> Bounds<T> {
    /// Creates a new [`Bounds`] pair.
    #[must_use]
    pub const fn new(min: T, max: T) -> Self {
        Self { min, max }
    }
}

/// Fixed duration interval for `date_histogram` (`ms`, `s`, `m`, `h`, `d`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FixedInterval {
    /// Exact interval duration in milliseconds (always `>= 1`).
    pub millis: i64,
    /// Canonical string representation (e.g. `"5m"`, `"1h"`, `"500ms"`).
    pub unit: FixedIntervalUnit,
    /// Numeric multiplier of `unit`.
    pub value: u64,
}

/// Supported units for [`FixedInterval`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FixedIntervalUnit {
    /// Milliseconds (`ms`).
    Milliseconds,
    /// Seconds (`s`).
    Seconds,
    /// Minutes (`m`).
    Minutes,
    /// Hours (`h`).
    Hours,
    /// Days (`d`, fixed 24h = 86_400_000 ms).
    Days,
}

impl FixedInterval {
    /// Constructs a [`FixedInterval`] from `value` and `unit`, returning `None` if `value == 0`
    /// or the millisecond duration overflows `i64`.
    #[must_use]
    pub fn from_parts(value: u64, unit: FixedIntervalUnit) -> Option<Self> {
        if value == 0 {
            return None;
        }
        let mult: i64 = match unit {
            FixedIntervalUnit::Milliseconds => 1,
            FixedIntervalUnit::Seconds => 1_000,
            FixedIntervalUnit::Minutes => 60_000,
            FixedIntervalUnit::Hours => 3_600_000,
            FixedIntervalUnit::Days => 86_400_000,
        };
        let millis = i64::try_from(value).ok()?.checked_mul(mult)?;
        Some(Self {
            millis,
            unit,
            value,
        })
    }

    /// Parses an OpenSearch fixed interval string such as `"500ms"`, `"10s"`, `"5m"`, `"1h"`,
    /// `"2d"`.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim();
        if s.is_empty() {
            return None;
        }
        let (num_str, unit_str) = if let Some(prefix) = s.strip_suffix("ms") {
            (prefix, "ms")
        } else {
            let split = s.len().checked_sub(1)?;
            (&s[..split], &s[split..])
        };
        let value: u64 = num_str.parse().ok()?;
        let unit = match unit_str {
            "ms" => FixedIntervalUnit::Milliseconds,
            "s" => FixedIntervalUnit::Seconds,
            "m" => FixedIntervalUnit::Minutes,
            "h" => FixedIntervalUnit::Hours,
            "d" => FixedIntervalUnit::Days,
            _ => return None,
        };
        Self::from_parts(value, unit)
    }

    /// Returns the canonical OpenSearch string representation (e.g. `"5m"`, `"500ms"`).
    #[must_use]
    pub fn as_opensearch_string(&self) -> String {
        let suffix = match self.unit {
            FixedIntervalUnit::Milliseconds => "ms",
            FixedIntervalUnit::Seconds => "s",
            FixedIntervalUnit::Minutes => "m",
            FixedIntervalUnit::Hours => "h",
            FixedIntervalUnit::Days => "d",
        };
        format!("{}{suffix}", self.value)
    }
}

/// Calendar-aware interval for `date_histogram` and `auto_date_histogram`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CalendarInterval {
    /// Calendar second (`second`, `1s`).
    Second,
    /// Calendar minute (`minute`, `1m`).
    Minute,
    /// Calendar hour (`hour`, `1h`).
    Hour,
    /// Calendar day (`day`, `1d`).
    Day,
    /// ISO calendar week starting Monday (`week`, `1w`).
    Week,
    /// Calendar month (`month`, `1M`).
    Month,
    /// Calendar quarter (`quarter`, `1q`).
    Quarter,
    /// Calendar year (`year`, `1y`).
    Year,
}

impl CalendarInterval {
    /// Parses an OpenSearch calendar interval name or short alias.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "second" | "1s" => Some(Self::Second),
            "minute" | "1m" => Some(Self::Minute),
            "hour" | "1h" => Some(Self::Hour),
            "day" | "1d" => Some(Self::Day),
            "week" | "1w" => Some(Self::Week),
            "month" | "1M" => Some(Self::Month),
            "quarter" | "1q" => Some(Self::Quarter),
            "year" | "1y" => Some(Self::Year),
            _ => None,
        }
    }

    /// Returns the short OpenSearch alias string (`"1s"`, `"1m"`, `"1h"`, `"1d"`, `"1w"`, `"1M"`,
    /// `"1q"`, `"1y"`).
    #[must_use]
    pub const fn as_short_string(self) -> &'static str {
        match self {
            Self::Second => "1s",
            Self::Minute => "1m",
            Self::Hour => "1h",
            Self::Day => "1d",
            Self::Week => "1w",
            Self::Month => "1M",
            Self::Quarter => "1q",
            Self::Year => "1y",
        }
    }

    /// Returns the approximate duration of one interval unit in milliseconds (used for bucket
    /// span estimation before dense/sparse dispatch).
    #[must_use]
    pub const fn approx_millis(self) -> i64 {
        match self {
            Self::Second => 1_000,
            Self::Minute => 60_000,
            Self::Hour => 3_600_000,
            Self::Day => 86_400_000,
            Self::Week => 7 * 86_400_000,
            Self::Month => 30 * 86_400_000,
            Self::Quarter => 91 * 86_400_000,
            Self::Year => 365 * 86_400_000,
        }
    }
}

/// Date value accepted in `extended_bounds`, `hard_bounds`, `missing`, and `date_range`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DateBound {
    /// The side of a one-sided bounds object that is left out.
    Unbounded,
    /// Epoch milliseconds.
    EpochMillis(i64),
    /// ISO-8601 timestamp or OpenSearch date-math expression (e.g. `"now-7d/d"`,
    /// `"2025-01-01||+1M/d"`).
    Expression(String),
}

/// Specification for the numeric `histogram` bucket aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistogramSpec {
    /// Target indexed numeric Doc Values field name.
    pub field: String,
    /// Fixed numeric bucket width (must be `> 0.0` and finite).
    pub interval: f64,
    /// Bucket origin offset (default `0.0`).
    #[serde(default)]
    pub offset: f64,
    /// Minimum document count required to emit a bucket (default `0`).
    #[serde(default)]
    pub min_doc_count: u64,
    /// Optional extended min/max bounds for zero-filled empty buckets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extended_bounds: Option<Bounds<f64>>,
    /// Optional hard min/max bounds clamping emitted buckets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hard_bounds: Option<Bounds<f64>>,
    /// Optional Painless `script` value source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script: Option<quorix_query::ScriptSpec>,
    /// Whether to serialize `buckets` as a JSON object keyed by bucket key string.
    #[serde(default)]
    pub keyed: bool,
    /// Optional substitution value for documents missing `field`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<f64>,
    /// Optional bucket ordering criteria (defaults to `_key: asc`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub order: Vec<TermsOrderCriterion>,
}

impl HistogramSpec {
    /// Creates a [`HistogramSpec`] for `field` with `interval` and OpenSearch defaults.
    #[must_use]
    pub fn new(field: impl Into<String>, interval: f64) -> Self {
        Self {
            field: field.into(),
            interval,
            offset: 0.0,
            min_doc_count: 0,
            extended_bounds: None,
            hard_bounds: None,
            script: None,
            keyed: false,
            missing: None,
            order: Vec::new(),
        }
    }
}

/// Specification for the `date_histogram` bucket aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DateHistogramSpec {
    /// Target indexed date/numeric Doc Values field name (epoch millis).
    pub field: String,
    /// Fixed duration interval (`ms`, `s`, `m`, `h`, `d`). Mutually exclusive with
    /// `calendar_interval`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_interval: Option<FixedInterval>,
    /// Calendar-aware interval (`minute`, `hour`, `day`, `week`, `month`, `quarter`, `year`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calendar_interval: Option<CalendarInterval>,
    /// Optional IANA time zone name (e.g. `"America/New_York"`, `"Europe/Istanbul"`) or fixed
    /// offset (e.g. `"+03:00"`, `"-05:00"`). Defaults to UTC.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_zone: Option<String>,
    /// Optional signed bucket offset string (e.g. `"+6h"`, `"-30m"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<String>,
    /// Minimum document count required to emit a bucket (default `0`).
    #[serde(default)]
    pub min_doc_count: u64,
    /// Optional extended min/max bounds for zero-filled empty buckets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extended_bounds: Option<Bounds<DateBound>>,
    /// Optional hard min/max bounds clamping emitted buckets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hard_bounds: Option<Bounds<DateBound>>,
    /// Optional date output format for `key_as_string`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Whether to serialize `buckets` as a JSON object keyed by `key_as_string`.
    #[serde(default)]
    pub keyed: bool,
    /// Optional substitution value for documents missing `field`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<DateBound>,
    /// Optional bucket ordering criteria (defaults to `_key: asc`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub order: Vec<TermsOrderCriterion>,
}

impl DateHistogramSpec {
    /// Creates a [`DateHistogramSpec`] with a `calendar_interval` and OpenSearch defaults.
    #[must_use]
    pub fn calendar(field: impl Into<String>, interval: CalendarInterval) -> Self {
        Self {
            field: field.into(),
            fixed_interval: None,
            calendar_interval: Some(interval),
            time_zone: None,
            offset: None,
            min_doc_count: 0,
            extended_bounds: None,
            hard_bounds: None,
            format: None,
            keyed: false,
            missing: None,
            order: Vec::new(),
        }
    }

    /// Creates a [`DateHistogramSpec`] with a `fixed_interval` and OpenSearch defaults.
    #[must_use]
    pub fn fixed(field: impl Into<String>, interval: FixedInterval) -> Self {
        Self {
            field: field.into(),
            fixed_interval: Some(interval),
            calendar_interval: None,
            time_zone: None,
            offset: None,
            min_doc_count: 0,
            extended_bounds: None,
            hard_bounds: None,
            format: None,
            keyed: false,
            missing: None,
            order: Vec::new(),
        }
    }
}

/// Specification for the `auto_date_histogram` bucket aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoDateHistogramSpec {
    /// Target indexed date/numeric Doc Values field name (epoch millis).
    pub field: String,
    /// Target maximum number of buckets (default `10`).
    pub buckets: usize,
    /// Optional minimum interval granularity (`second`, `minute`, `hour`, `day`, `month`, `year`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum_interval: Option<CalendarInterval>,
    /// Optional IANA time zone name or fixed offset. Defaults to UTC.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_zone: Option<String>,
    /// Optional date output format for `key_as_string`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Optional substitution value for documents missing `field`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<DateBound>,
}

impl AutoDateHistogramSpec {
    /// Creates an [`AutoDateHistogramSpec`] for `field` with default `buckets = 10`.
    #[must_use]
    pub fn new(field: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            buckets: DEFAULT_AUTO_DATE_HISTOGRAM_BUCKETS,
            minimum_interval: None,
            time_zone: None,
            format: None,
            missing: None,
        }
    }
}

/// Single numeric range entry (`[from, to)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NumericRangeEntry {
    /// Optional explicit bucket key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// Optional inclusive lower bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<f64>,
    /// Optional exclusive upper bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<f64>,
}

/// Specification for the numeric `range` bucket aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RangeSpec {
    /// Target indexed numeric Doc Values field name.
    pub field: String,
    /// Ordered list of range buckets.
    pub ranges: Vec<NumericRangeEntry>,
    /// Whether to serialize `buckets` as a JSON object keyed by range key.
    #[serde(default)]
    pub keyed: bool,
    /// Optional substitution value for documents missing `field`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<f64>,
}

/// Single date range entry (`[from, to)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DateRangeEntry {
    /// Optional explicit bucket key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// Optional inclusive lower bound (epoch millis, ISO-8601, or date-math).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<DateBound>,
    /// Optional exclusive upper bound (epoch millis, ISO-8601, or date-math).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<DateBound>,
}

/// Specification for the `date_range` bucket aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DateRangeSpec {
    /// Target indexed date/numeric Doc Values field name (epoch millis).
    pub field: String,
    /// Ordered list of date range buckets.
    pub ranges: Vec<DateRangeEntry>,
    /// Optional IANA time zone name or fixed offset used for date-math & formatting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_zone: Option<String>,
    /// Optional date output format for `from_as_string` / `to_as_string`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Whether to serialize `buckets` as a JSON object keyed by range key.
    #[serde(default)]
    pub keyed: bool,
    /// Optional substitution value for documents missing `field`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<DateBound>,
}

/// Single IP range entry (either CIDR `mask` or `[from, to)` bounds).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IpRangeEntry {
    /// Optional explicit bucket key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// Optional CIDR prefix (e.g. `"10.0.0.0/8"`, `"2001:db8::/32"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<String>,
    /// Optional inclusive IPv4/IPv6 lower bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    /// Optional exclusive IPv4/IPv6 upper bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<String>,
}

/// Specification for the `ip_range` bucket aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IpRangeSpec {
    /// Target indexed IP Doc Values field name (sorted keyword string column).
    pub field: String,
    /// Ordered list of IP range buckets.
    pub ranges: Vec<IpRangeEntry>,
    /// Whether to serialize `buckets` as a JSON object keyed by range key.
    #[serde(default)]
    pub keyed: bool,
    /// Optional substitution IP address for documents missing `field`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<String>,
}

/// Single bucket emitted by `histogram` (`OpenSearch 3.10.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistogramBucket {
    /// Numeric bucket lower-bound key.
    pub key: f64,
    /// Formatted key (emitted when the aggregation has a `format`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_as_string: Option<String>,
    /// Number of documents in this bucket.
    pub doc_count: u64,
    /// Flattened nested sub-aggregation results.
    #[serde(flatten, default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sub_aggs: BTreeMap<String, AggResult>,
}

/// OpenSearch 3.10.1 JSON-serializable `histogram` result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum HistogramResult {
    /// Default unkeyed array of buckets.
    Unkeyed {
        /// Ordered buckets.
        buckets: Vec<HistogramBucket>,
    },
    /// Keyed object map of buckets (`keyed: true`).
    Keyed {
        /// Map from formatted bucket key string to bucket payload.
        buckets: IndexMap<String, HistogramBucket>,
    },
}

/// Single bucket emitted by `date_histogram` and `auto_date_histogram` (`OpenSearch 3.10.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DateHistogramBucket {
    /// Formatted timestamp string (UTC or requested `time_zone`).
    pub key_as_string: String,
    /// Epoch milliseconds bucket start key.
    pub key: i64,
    /// Number of documents in this bucket.
    pub doc_count: u64,
    /// Flattened nested sub-aggregation results.
    #[serde(flatten, default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sub_aggs: BTreeMap<String, AggResult>,
}

/// OpenSearch 3.10.1 JSON-serializable `date_histogram` result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DateHistogramResult {
    /// Default unkeyed array of buckets.
    Unkeyed {
        /// Ordered buckets.
        buckets: Vec<DateHistogramBucket>,
    },
    /// Keyed object map of buckets (`keyed: true`).
    Keyed {
        /// Map from `key_as_string` to bucket payload.
        buckets: IndexMap<String, DateHistogramBucket>,
    },
}

/// OpenSearch 3.10.1 JSON-serializable `auto_date_histogram` result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoDateHistogramResult {
    /// Ordered buckets.
    pub buckets: Vec<DateHistogramBucket>,
    /// Chosen interval string (e.g. `"1m"`, `"5m"`, `"1h"`, `"1d"`, `"1M"`, `"1y"`).
    pub interval: String,
}

/// Single bucket emitted by numeric `range` (`OpenSearch 3.10.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RangeBucket {
    /// Bucket key (omitted when `keyed: true`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// Optional inclusive lower bound.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from: Option<f64>,
    /// Formatted lower bound (emitted when the aggregation has a `format`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_as_string: Option<String>,
    /// Optional exclusive upper bound.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to: Option<f64>,
    /// Formatted upper bound (emitted when the aggregation has a `format`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_as_string: Option<String>,
    /// Number of documents in this bucket.
    pub doc_count: u64,
    /// Flattened nested sub-aggregation results.
    #[serde(flatten, default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sub_aggs: BTreeMap<String, AggResult>,
}

/// OpenSearch 3.10.1 JSON-serializable `range` result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RangeResult {
    /// Default unkeyed array of buckets.
    Unkeyed {
        /// Ordered range buckets.
        buckets: Vec<RangeBucket>,
    },
    /// Keyed object map of buckets (`keyed: true`).
    Keyed {
        /// Map from range key to bucket payload.
        buckets: BTreeMap<String, RangeBucket>,
    },
}

/// Single bucket emitted by `date_range` (`OpenSearch 3.10.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DateRangeBucket {
    /// Bucket key (omitted when `keyed: true`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// Optional inclusive lower bound (epoch millis).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from: Option<i64>,
    /// Optional formatted lower bound string.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from_as_string: Option<String>,
    /// Optional exclusive upper bound (epoch millis).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to: Option<i64>,
    /// Optional formatted upper bound string.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to_as_string: Option<String>,
    /// Number of documents in this bucket.
    pub doc_count: u64,
    /// Flattened nested sub-aggregation results.
    #[serde(flatten, default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sub_aggs: BTreeMap<String, AggResult>,
}

/// OpenSearch 3.10.1 JSON-serializable `date_range` result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DateRangeResult {
    /// Default unkeyed array of buckets.
    Unkeyed {
        /// Ordered date range buckets.
        buckets: Vec<DateRangeBucket>,
    },
    /// Keyed object map of buckets (`keyed: true`).
    Keyed {
        /// Map from range key to bucket payload.
        buckets: BTreeMap<String, DateRangeBucket>,
    },
}

/// Single bucket emitted by `ip_range` (`OpenSearch 3.10.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IpRangeBucket {
    /// Bucket key (omitted when `keyed: true`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// Optional inclusive lower IP address string.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    /// Optional upper IP address string.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to: Option<String>,
    /// Number of documents in this bucket.
    pub doc_count: u64,
    /// Flattened nested sub-aggregation results.
    #[serde(flatten, default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sub_aggs: BTreeMap<String, AggResult>,
}

/// OpenSearch 3.10.1 JSON-serializable `ip_range` result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum IpRangeResult {
    /// Default unkeyed array of buckets.
    Unkeyed {
        /// Ordered IP range buckets.
        buckets: Vec<IpRangeBucket>,
    },
    /// Keyed object map of buckets (`keyed: true`).
    Keyed {
        /// Map from range key to bucket payload.
        buckets: BTreeMap<String, IpRangeBucket>,
    },
}

// ================================================================================================
// Non-Script Pipeline Aggregations
// ================================================================================================

/// Default `sigma` multiplier for `extended_stats_bucket`.
pub const DEFAULT_EXTENDED_STATS_BUCKET_SIGMA: f64 = 2.0;

/// Default `lag` for `serial_diff`.
pub const DEFAULT_SERIAL_DIFF_LAG: usize = 1;

/// Default `alpha` smoothing parameter for `moving_fn` `ewma` and `holt`.
pub const DEFAULT_MOVING_FN_ALPHA: f64 = 0.3;

/// Default `beta` trend parameter for `moving_fn` `holt`.
pub const DEFAULT_MOVING_FN_BETA: f64 = 0.1;

/// Gap handling policy for pipeline aggregations (`skip`, `insert_zeros`, `keep_values`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GapPolicy {
    /// Skip missing/null bucket values (OpenSearch default).
    #[default]
    Skip,
    /// Replace missing/null bucket values with `0.0`.
    InsertZeros,
    /// Carry forward the last seen valid value across gaps.
    KeepValues,
}

/// Optional unit normalization for `derivative`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum DerivativeUnit {
    /// Fixed numeric interval width (for `histogram` parents).
    Numeric(f64),
    /// Fixed duration interval (e.g. `"1m"`, `"1h"`, `"1d"`).
    Fixed(FixedInterval),
    /// Calendar duration interval (e.g. `"second"`, `"minute"`, `"hour"`, `"day"`).
    Calendar(CalendarInterval),
}

impl DerivativeUnit {
    /// Returns the unit duration in milliseconds when this unit is a time interval.
    #[must_use]
    pub const fn as_millis(self) -> Option<f64> {
        match self {
            Self::Numeric(_) => None,
            Self::Fixed(f) => Some(f.millis as f64),
            Self::Calendar(c) => Some(c.approx_millis() as f64),
        }
    }

    /// Returns the numeric scale value for `histogram` interval normalization.
    #[must_use]
    pub const fn as_numeric(self) -> Option<f64> {
        match self {
            Self::Numeric(v) => Some(v),
            Self::Fixed(_) | Self::Calendar(_) => None,
        }
    }
}

/// Built-in window function supported by `moving_fn` (no Painless script execution).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MovingFnBuiltin {
    /// `avg` / `MovingFunctions.unweightedAvg`.
    UnweightedAvg,
    /// `sum` / `MovingFunctions.sum`.
    Sum,
    /// `min` / `MovingFunctions.min`.
    Min,
    /// `max` / `MovingFunctions.max`.
    Max,
    /// `stdDev` / `MovingFunctions.stdDev` (population standard deviation).
    StdDev,
    /// `ewma` / `MovingFunctions.ewma` with smoothing factor `alpha` (default `0.3`).
    Ewma {
        /// Smoothing factor in `(0.0, 1.0]`.
        alpha: f64,
    },
    /// `holt` / `MovingFunctions.holt` with level `alpha` and trend `beta`.
    Holt {
        /// Level smoothing factor in `(0.0, 1.0]`.
        alpha: f64,
        /// Trend smoothing factor in `[0.0, 1.0]`.
        beta: f64,
    },
    /// `linearWeightedAvg` / `MovingFunctions.linearWeightedAvg`.
    LinearWeightedAvg,
    /// `holt_winters` model of `moving_avg`.
    HoltWinters {
        /// Level smoothing factor.
        alpha: f64,
        /// Trend smoothing factor.
        beta: f64,
        /// Seasonality smoothing factor.
        gamma: f64,
        /// Length of one season.
        period: usize,
        /// Multiplicative instead of additive seasonality.
        multiplicative: bool,
        /// Add a tiny constant to the values (multiplicative seasonality only).
        pad: bool,
    },
}

impl MovingFnBuiltin {
    /// Recognises `MovingFunctions.<name>(values)` for the functions that take no further
    /// argument; every other script runs as Painless.
    #[must_use]
    pub fn parse_plain_call(raw: &str) -> Option<Self> {
        let call = raw.trim().strip_prefix("MovingFunctions.")?;
        let (name, rest) = call.split_once('(')?;
        if rest.trim() != "values)" {
            return None;
        }
        match name.trim() {
            "unweightedAvg" => Some(Self::UnweightedAvg),
            "sum" => Some(Self::Sum),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "linearWeightedAvg" => Some(Self::LinearWeightedAvg),
            _ => None,
        }
    }
}

/// Shared specification for sibling bucket metric pipeline aggregations
/// (`avg_bucket`, `sum_bucket`, `min_bucket`, `max_bucket`, `stats_bucket`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SiblingPipelineSpec {
    /// OpenSearch `buckets_path` expression (e.g. `"monthly>sales"`, `"monthly>stats.avg"`).
    pub buckets_path: String,
    /// Gap policy for missing bucket values (default `skip`).
    #[serde(default)]
    pub gap_policy: GapPolicy,
    /// Optional numeric output format pattern.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
}

impl SiblingPipelineSpec {
    /// Creates a [`SiblingPipelineSpec`] with default `gap_policy = Skip`.
    #[must_use]
    pub fn new(buckets_path: impl Into<String>) -> Self {
        Self {
            buckets_path: buckets_path.into(),
            gap_policy: GapPolicy::Skip,
            format: None,
        }
    }
}

/// Specification for `extended_stats_bucket`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtendedStatsBucketSpec {
    /// OpenSearch `buckets_path` expression.
    pub buckets_path: String,
    /// Gap policy for missing bucket values (default `skip`).
    #[serde(default)]
    pub gap_policy: GapPolicy,
    /// Optional numeric output format pattern.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Standard deviation multiplier for `std_deviation_bounds` (default `2.0`).
    pub sigma: f64,
}

/// Specification for `percentiles_bucket`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PercentilesBucketSpec {
    /// OpenSearch `buckets_path` expression.
    pub buckets_path: String,
    /// Gap policy for missing bucket values (default `skip`).
    #[serde(default)]
    pub gap_policy: GapPolicy,
    /// Optional numeric output format pattern.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Requested percentiles in `0.0..=100.0` (default `[1, 5, 25, 50, 75, 95, 99]`).
    pub percents: Vec<f64>,
    /// Whether to return `values` as a keyed object (`true`) or array of `{key, value}` (`false`).
    pub keyed: bool,
}

/// Specification for `bucket_sort`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BucketSortSpec {
    /// Multi-field sort criteria (`_key`, `_count`, or sub-agg metric path).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sort: Vec<TermsOrderCriterion>,
    /// Zero-based starting bucket offset (default `0`).
    #[serde(default)]
    pub from: usize,
    /// Optional maximum number of buckets to return.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<usize>,
    /// Gap policy when sorting on metric paths (`skip` or `insert_zeros`).
    #[serde(default)]
    pub gap_policy: GapPolicy,
}

/// Specification for `cumulative_sum`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CumulativeSumSpec {
    /// OpenSearch `buckets_path` expression relative to parent bucket.
    pub buckets_path: String,
    /// Optional numeric output format pattern.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
}

/// Specification for `derivative`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DerivativeSpec {
    /// OpenSearch `buckets_path` expression relative to parent bucket.
    pub buckets_path: String,
    /// Gap policy for missing bucket values (default `skip`).
    #[serde(default)]
    pub gap_policy: GapPolicy,
    /// Optional numeric output format pattern.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Optional unit normalization for `histogram` / `date_histogram` parents.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<DerivativeUnit>,
}

/// Specification for `serial_diff`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SerialDiffSpec {
    /// OpenSearch `buckets_path` expression relative to parent bucket.
    pub buckets_path: String,
    /// Gap policy for missing bucket values (default `skip`).
    #[serde(default)]
    pub gap_policy: GapPolicy,
    /// Optional numeric output format pattern.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Number of buckets to lag back (default `1`, must be `>= 1`).
    pub lag: usize,
}

/// Specification for `moving_fn` (built-in window functions only; Painless scripts rejected).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MovingFnSpec {
    /// OpenSearch `buckets_path` expression relative to parent bucket.
    pub buckets_path: String,
    /// Gap policy for missing bucket values (default `skip`).
    #[serde(default)]
    pub gap_policy: GapPolicy,
    /// Optional numeric output format pattern.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Window size (must be `>= 1`).
    pub window: usize,
    /// Window shift relative to the current bucket (`0` = strictly prior buckets, `1` = include
    /// current bucket). Default `0`.
    #[serde(default)]
    pub shift: i64,
    /// Built-in moving window function.
    pub builtin: MovingFnBuiltin,
    /// Optional number of buckets to predict ahead (reserved for forecast-capable models).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predict: Option<usize>,
    /// Optional custom Painless window script (overrides `builtin` when present).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_script: Option<quorix_query::ScriptSpec>,
    /// Set for the legacy `moving_avg` form: buckets with an empty window get no value.
    #[serde(default)]
    pub legacy_moving_avg: bool,
}

/// All 12 non-script pipeline aggregation specifications.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PipelineAggSpec {
    /// Sibling `avg_bucket`.
    AvgBucket(SiblingPipelineSpec),
    /// Sibling `sum_bucket`.
    SumBucket(SiblingPipelineSpec),
    /// Sibling `min_bucket`.
    MinBucket(SiblingPipelineSpec),
    /// Sibling `max_bucket`.
    MaxBucket(SiblingPipelineSpec),
    /// Sibling `stats_bucket`.
    StatsBucket(SiblingPipelineSpec),
    /// Sibling `extended_stats_bucket`.
    ExtendedStatsBucket(ExtendedStatsBucketSpec),
    /// Sibling `percentiles_bucket`.
    PercentilesBucket(PercentilesBucketSpec),
    /// Parent `bucket_sort`.
    BucketSort(BucketSortSpec),
    /// Parent `cumulative_sum`.
    CumulativeSum(CumulativeSumSpec),
    /// Parent `derivative`.
    Derivative(DerivativeSpec),
    /// Parent `serial_diff`.
    SerialDiff(SerialDiffSpec),
    /// Parent `moving_fn`.
    MovingFn(MovingFnSpec),
    /// Parent `bucket_script`.
    BucketScript(crate::scripted::BucketScriptSpec),
    /// Parent `bucket_selector`.
    BucketSelector(crate::scripted::BucketSelectorSpec),
}

impl PipelineAggSpec {
    /// Returns `true` if this is a sibling pipeline aggregation.
    #[must_use]
    pub const fn is_sibling(&self) -> bool {
        matches!(
            self,
            Self::AvgBucket(_)
                | Self::SumBucket(_)
                | Self::MinBucket(_)
                | Self::MaxBucket(_)
                | Self::StatsBucket(_)
                | Self::ExtendedStatsBucket(_)
                | Self::PercentilesBucket(_)
        )
    }

    /// Returns `true` if this is a parent pipeline aggregation.
    #[must_use]
    pub const fn is_parent(&self) -> bool {
        !self.is_sibling()
    }

    /// Returns the canonical OpenSearch pipeline aggregation type name.
    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::AvgBucket(_) => "avg_bucket",
            Self::SumBucket(_) => "sum_bucket",
            Self::MinBucket(_) => "min_bucket",
            Self::MaxBucket(_) => "max_bucket",
            Self::StatsBucket(_) => "stats_bucket",
            Self::ExtendedStatsBucket(_) => "extended_stats_bucket",
            Self::PercentilesBucket(_) => "percentiles_bucket",
            Self::BucketSort(_) => "bucket_sort",
            Self::CumulativeSum(_) => "cumulative_sum",
            Self::Derivative(_) => "derivative",
            Self::SerialDiff(_) => "serial_diff",
            Self::MovingFn(_) => "moving_fn",
            Self::BucketScript(_) => "bucket_script",
            Self::BucketSelector(_) => "bucket_selector",
        }
    }
}

/// OpenSearch 3.10.1 JSON-serializable result for pipeline aggregations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PipelineResult {
    /// Scalar pipeline result (`avg_bucket`, `sum_bucket`, `cumulative_sum`, `serial_diff`,
    /// `moving_fn`).
    Value {
        /// Computed value (`null` on empty input).
        value: Option<f64>,
        /// Optional formatted representation when `format` is configured.
        #[serde(skip_serializing_if = "Option::is_none")]
        value_as_string: Option<String>,
    },
    /// Extreme bucket result (`min_bucket`, `max_bucket`) including tied bucket `keys`.
    ValueWithKeys {
        /// Extreme metric value (`null` on empty input).
        value: Option<f64>,
        /// Optional formatted representation when `format` is configured.
        #[serde(skip_serializing_if = "Option::is_none")]
        value_as_string: Option<String>,
        /// Key(s) of the bucket(s) attaining the extreme value.
        keys: Vec<BucketKey>,
    },
    /// `derivative` result with optional unit-normalized `normalized_value`.
    Derivative {
        /// Raw first difference between adjacent buckets.
        value: Option<f64>,
        /// Optional formatted representation of `value`.
        #[serde(skip_serializing_if = "Option::is_none")]
        value_as_string: Option<String>,
        /// Unit-normalized derivative when `unit` is configured.
        #[serde(skip_serializing_if = "Option::is_none")]
        normalized_value: Option<f64>,
        /// Optional formatted representation of `normalized_value`.
        #[serde(skip_serializing_if = "Option::is_none")]
        normalized_value_as_string: Option<String>,
    },
    /// `derivative` result when `unit` is configured (`normalized_value` is always emitted,
    /// including as `null` on gaps).
    DerivativeNormalized {
        /// Raw first difference between adjacent buckets.
        value: Option<f64>,
        /// Optional formatted representation of `value`.
        #[serde(skip_serializing_if = "Option::is_none")]
        value_as_string: Option<String>,
        /// Unit-normalized derivative (`null` when the bucket is a gap).
        normalized_value: Option<f64>,
        /// Optional formatted representation of `normalized_value`.
        #[serde(skip_serializing_if = "Option::is_none")]
        normalized_value_as_string: Option<String>,
    },
    /// `stats_bucket` result.
    Stats {
        /// Number of buckets contributing to the statistic.
        count: u64,
        /// Minimum value (`null` when `count == 0`).
        min: Option<f64>,
        /// Maximum value (`null` when `count == 0`).
        max: Option<f64>,
        /// Arithmetic mean (`null` when `count == 0`).
        avg: Option<f64>,
        /// Sum (`0.0` when `count == 0`).
        sum: f64,
        /// Optional formatted `min`.
        #[serde(skip_serializing_if = "Option::is_none")]
        min_as_string: Option<AsString>,
        /// Optional formatted `max`.
        #[serde(skip_serializing_if = "Option::is_none")]
        max_as_string: Option<AsString>,
        /// Optional formatted `avg`.
        #[serde(skip_serializing_if = "Option::is_none")]
        avg_as_string: Option<AsString>,
        /// Optional formatted `sum`.
        #[serde(skip_serializing_if = "Option::is_none")]
        sum_as_string: Option<AsString>,
    },
    /// `extended_stats_bucket` result.
    ExtendedStats(Box<ExtendedStatsResult>),
    /// `percentiles_bucket` result.
    Percentiles(PercentilesResult),
}

// ================================================================================================
// Composite, Wrapper, Sampler & Spatial Bucket Aggregations
// ================================================================================================

/// Default page size for `composite` aggregations.
pub const DEFAULT_COMPOSITE_SIZE: usize = 10;
/// Default `other_bucket_key` for `filters` aggregations.
pub const DEFAULT_FILTERS_OTHER_BUCKET_KEY: &str = "_other_";
/// Default `shard_size` for `sampler` and `diversified_sampler` aggregations.
pub const DEFAULT_SAMPLER_SHARD_SIZE: usize = 100;
/// Default `max_docs_per_value` for `diversified_sampler` aggregations.
pub const DEFAULT_DIVERSIFIED_MAX_DOCS_PER_VALUE: usize = 1;
/// Default bucket limit for `geohash_grid`, `geotile_grid`, and `geohex_grid` aggregations.
pub const DEFAULT_GEO_GRID_SIZE: usize = 10_000;
/// Default precision for `geohash_grid`.
pub const DEFAULT_GEOHASH_GRID_PRECISION: u8 = 5;
/// Default precision for `geotile_grid`.
pub const DEFAULT_GEOTILE_GRID_PRECISION: u8 = 7;
/// Default precision (resolution) for `geohex_grid`.
pub const DEFAULT_GEOHEX_GRID_PRECISION: u8 = 5;

/// Ordering direction for a single `composite` aggregation source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CompositeSourceOrder {
    /// Ascending order (OpenSearch default).
    #[default]
    Asc,
    /// Descending order.
    Desc,
}

/// Where the `null` key of a `composite` source sorts (`missing_order`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CompositeMissingOrder {
    /// First in ascending order, last in descending order.
    #[default]
    Default,
    /// Before every other key.
    First,
    /// After every other key.
    Last,
}

/// `terms` source configuration inside a `composite` aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompositeTermsSourceSpec {
    /// Target field name.
    pub field: String,
    /// Sort direction for this source.
    #[serde(default)]
    pub order: CompositeSourceOrder,
    /// Whether documents missing this field produce a `null` bucket key.
    #[serde(default)]
    pub missing_bucket: bool,
}

/// Numeric `histogram` source configuration inside a `composite` aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompositeHistogramSourceSpec {
    /// Target numeric field name.
    pub field: String,
    /// Positive bucket interval width.
    pub interval: f64,
    /// Sort direction for this source.
    #[serde(default)]
    pub order: CompositeSourceOrder,
    /// Whether documents missing this field produce a `null` bucket key.
    #[serde(default)]
    pub missing_bucket: bool,
}

/// `date_histogram` source configuration inside a `composite` aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompositeDateHistogramSourceSpec {
    /// Target date field name.
    pub field: String,
    /// Optional calendar interval (mutually exclusive with `fixed_interval`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calendar_interval: Option<CalendarInterval>,
    /// Optional fixed interval (mutually exclusive with `calendar_interval`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_interval: Option<FixedInterval>,
    /// Optional time zone id or offset (defaults to UTC).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_zone: Option<String>,
    /// Optional offset in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<String>,
    /// Optional date format; bucket keys are then rendered as strings in this format.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Sort direction for this source.
    #[serde(default)]
    pub order: CompositeSourceOrder,
    /// Whether documents missing this field produce a `null` bucket key.
    #[serde(default)]
    pub missing_bucket: bool,
}

/// `geotile_grid` source configuration inside a `composite` aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompositeGeotileGridSourceSpec {
    /// Target `geo_point` field name.
    pub field: String,
    /// Web Mercator zoom level `0..=29` (default `7`).
    pub precision: u8,
    /// Optional bounding box filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<GeoGridBounds>,
    /// Sort direction for this source.
    #[serde(default)]
    pub order: CompositeSourceOrder,
    /// Whether documents missing this field produce a `null` bucket key.
    #[serde(default)]
    pub missing_bucket: bool,
}

/// Supported source definitions inside a `composite` aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CompositeSourceSpec {
    /// `terms` source.
    Terms(CompositeTermsSourceSpec),
    /// Numeric `histogram` source.
    Histogram(CompositeHistogramSourceSpec),
    /// Calendar/fixed `date_histogram` source.
    DateHistogram(CompositeDateHistogramSourceSpec),
    /// Web Mercator `geotile_grid` source.
    GeotileGrid(CompositeGeotileGridSourceSpec),
}

impl CompositeSourceSpec {
    /// Returns the sort direction configured for this source.
    #[must_use]
    pub const fn order(&self) -> CompositeSourceOrder {
        match self {
            Self::Terms(s) => s.order,
            Self::Histogram(s) => s.order,
            Self::DateHistogram(s) => s.order,
            Self::GeotileGrid(s) => s.order,
        }
    }

    /// Returns whether `missing_bucket` is enabled for this source.
    #[must_use]
    pub const fn missing_bucket(&self) -> bool {
        match self {
            Self::Terms(s) => s.missing_bucket,
            Self::Histogram(s) => s.missing_bucket,
            Self::DateHistogram(s) => s.missing_bucket,
            Self::GeotileGrid(s) => s.missing_bucket,
        }
    }
}

/// Named source entry inside a `composite` aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompositeSource {
    /// Caller-chosen source name emitted in bucket `key` and `after_key`.
    pub name: String,
    /// Source operator specification.
    pub spec: CompositeSourceSpec,
    /// Where the `null` key of this source sorts.
    #[serde(default)]
    pub missing_order: CompositeMissingOrder,
}

/// Typed key value emitted in `composite` bucket `key` maps and `after_key` cursors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CompositeKeyValue {
    /// String key (e.g. `terms` keyword or `geotile_grid` `"z/x/y"`).
    String(String),
    /// Boolean key (e.g. `terms` on `boolean` fields).
    Bool(bool),
    /// Integer key (e.g. `date_histogram` epoch millis or integer `terms`).
    Integer(i64),
    /// Unsigned key above `i64::MAX` (`unsigned_long` `terms`).
    Unsigned(u64),
    /// Floating-point key (e.g. numeric `histogram` bucket origin).
    Float(f64),
    /// Missing bucket marker (`null`).
    Null,
}

/// `composite` multi-source paginated bucket aggregation specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompositeSpec {
    /// Maximum number of composite buckets returned per page (default `10`).
    pub size: usize,
    /// Ordered list of composite value sources.
    pub sources: Vec<CompositeSource>,
    /// Optional pagination cursor returned by the previous page's `after_key`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_key: Option<BTreeMap<String, CompositeKeyValue>>,
}

/// Single bucket emitted by a `composite` aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompositeBucket {
    /// Composite key map keyed by source name.
    pub key: BTreeMap<String, CompositeKeyValue>,
    /// Number of documents in this composite bucket.
    pub doc_count: u64,
    /// Nested sub-aggregation results.
    #[serde(flatten)]
    pub sub_aggs: BTreeMap<String, AggResult>,
}

/// Finalized OpenSearch 3.10.1 result for a `composite` aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompositeResult {
    /// Cursor to pass in the next request's `after` field (`None` when page is empty).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub after_key: Option<BTreeMap<String, CompositeKeyValue>>,
    /// Ordered page of composite buckets.
    pub buckets: Vec<CompositeBucket>,
}

/// `nested` single-bucket aggregation specification.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct NestedAggSpec {
    /// Nested object path (e.g. `"comments"` or `"a.b"`).
    pub path: String,
}

/// `reverse_nested` single-bucket aggregation specification.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ReverseNestedSpec {
    /// Optional ancestor nested path to climb to (defaults to the root parent document).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

/// `children` single-bucket aggregation specification.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ChildrenAggSpec {
    /// Child join relation type name.
    #[serde(rename = "type")]
    pub type_name: String,
}

/// `parent` single-bucket aggregation specification.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ParentAggSpec {
    /// Parent join relation type name.
    #[serde(rename = "type")]
    pub type_name: String,
}

/// Single-bucket result shared by `filter`, `missing`, `global`, `sampler`, and
/// `diversified_sampler` aggregations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SingleBucketResult {
    /// Number of documents matching this bucket.
    pub doc_count: u64,
    /// Nested sub-aggregation results.
    #[serde(flatten)]
    pub sub_aggs: BTreeMap<String, AggResult>,
}

/// Single-query `filter` bucket aggregation specification.
#[derive(Debug, Clone, PartialEq)]
pub struct FilterSpec {
    /// Embedded Query DSL filter restricting this bucket's documents.
    pub filter: quorix_query::Query,
}

impl Serialize for FilterSpec {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_unit()
    }
}

impl<'de> Deserialize<'de> for FilterSpec {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let _ = serde::de::IgnoredAny::deserialize(deserializer)?;
        Ok(Self {
            filter: quorix_query::Query::MatchAll(quorix_query::MatchAllQuery::default()),
        })
    }
}

/// Input variants for `filters` bucket aggregation (`keyed` map or `anonymous` array).
#[derive(Debug, Clone, PartialEq)]
pub enum FiltersInput {
    /// Named filter map (`{ "name": { ... }, ... }`).
    Keyed(BTreeMap<String, quorix_query::Query>),
    /// Anonymous ordered filter array (`[ { ... }, ... ]`).
    Anonymous(Vec<quorix_query::Query>),
}

impl Default for FiltersInput {
    fn default() -> Self {
        Self::Keyed(BTreeMap::new())
    }
}

/// Multi-query `filters` bucket aggregation specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FiltersSpec {
    /// Named or anonymous filter queries.
    #[serde(skip)]
    pub filters: FiltersInput,
    /// When `true`, emit a bucket for documents matching none of the configured filters.
    #[serde(default)]
    pub other_bucket: bool,
    /// Optional custom key for the `other_bucket` (defaults to `"_other_"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub other_bucket_key: Option<String>,
}

/// Finalized OpenSearch 3.10.1 result for a `filters` aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FiltersResult {
    /// Keyed map response (`{ "buckets": { "name": { "doc_count": ... } } }`).
    Keyed {
        /// Map of filter name to bucket result.
        buckets: BTreeMap<String, SingleBucketResult>,
    },
    /// Anonymous array response (`{ "buckets": [ { "doc_count": ... } ] }`).
    Anonymous {
        /// Ordered list of bucket results (plus optional trailing `other_bucket`).
        buckets: Vec<SingleBucketResult>,
    },
}

/// `missing` bucket aggregation specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissingSpec {
    /// Field name whose missing documents are collected into this bucket.
    pub field: String,
}

/// `global` bucket aggregation specification.
///
/// Ignores the enclosing search query filter while still strictly enforcing
/// `EffectiveLiveDocs = live_docs & dls_bitset` and FLS via `&SecurityContext`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GlobalSpec {}

/// `sampler` bucket aggregation specification.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SamplerSpec {
    /// Maximum number of top-scored documents collected per shard (default `100`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_size: Option<usize>,
}

/// `diversified_sampler` bucket aggregation specification.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DiversifiedSamplerSpec {
    /// Field name used to diversify the top-scored sample per shard.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    /// Maximum number of top-scored documents collected per shard (default `100`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_size: Option<usize>,
    /// Maximum number of documents permitted per distinct `field` value per shard (default `3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_docs_per_value: Option<usize>,
    /// Optional execution hint (`"map"`, `"global_ordinals"`, `"bytes_hash"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_hint: Option<String>,
}

/// Single distance ring entry inside a `geo_distance` aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoDistanceRangeEntry {
    /// Optional custom bucket key override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// Inclusive lower distance bound in the configured `unit`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<f64>,
    /// Exclusive upper distance bound in the configured `unit`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<f64>,
}

/// `geo_distance` bucket aggregation specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoDistanceSpec {
    /// Target `geo_point` field name.
    pub field: String,
    /// Center origin point `(lat, lon)`.
    pub origin: GeoPointValue,
    /// Distance unit (default `"m"`).
    #[serde(default = "default_geo_distance_unit")]
    pub unit: String,
    /// Distance calculation type: `"arc"` (default) or `"plane"`.
    #[serde(default = "default_geo_distance_type")]
    pub distance_type: String,
    /// Whether buckets are returned as a keyed JSON object (`true`) or array (`false`).
    #[serde(default)]
    pub keyed: bool,
    /// Distance range intervals.
    pub ranges: Vec<GeoDistanceRangeEntry>,
}

fn default_geo_distance_unit() -> String {
    "m".to_owned()
}

fn default_geo_distance_type() -> String {
    "arc".to_owned()
}

/// Single distance ring bucket emitted by a `geo_distance` aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoDistanceBucket {
    /// Bucket key string (empty, and not written, in a keyed result).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub key: String,
    /// Inclusive lower distance bound (`from`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from: Option<f64>,
    /// Exclusive upper distance bound (`to`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to: Option<f64>,
    /// Number of documents whose distance falls inside this ring.
    pub doc_count: u64,
    /// Nested sub-aggregation results.
    #[serde(flatten)]
    pub sub_aggs: BTreeMap<String, AggResult>,
}

/// Finalized OpenSearch 3.10.1 result for a `geo_distance` aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum GeoDistanceResult {
    /// Array bucket response (`keyed: false`).
    Unkeyed {
        /// Ordered ring buckets.
        buckets: Vec<GeoDistanceBucket>,
    },
    /// Keyed object response (`keyed: true`).
    Keyed {
        /// Map of bucket key to ring bucket.
        buckets: BTreeMap<String, GeoDistanceBucket>,
    },
}

/// Bounding box filter shared by `geohash_grid`, `geotile_grid`, and `geohex_grid` aggregations.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeoGridBounds {
    /// North-west corner (`top_left`).
    pub top_left: GeoPointValue,
    /// South-east corner (`bottom_right`).
    pub bottom_right: GeoPointValue,
}

impl GeoGridBounds {
    /// Returns `true` if `(lat, lon)` lies inside this bounding box (handling antimeridian wrap).
    #[must_use]
    pub fn contains(&self, lat: f64, lon: f64) -> bool {
        if lat < self.bottom_right.lat || lat > self.top_left.lat {
            return false;
        }
        if self.top_left.lon <= self.bottom_right.lon {
            lon >= self.top_left.lon && lon <= self.bottom_right.lon
        } else {
            lon >= self.top_left.lon || lon <= self.bottom_right.lon
        }
    }
}

/// `geohash_grid` spatial bucket aggregation specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeohashGridSpec {
    /// Target `geo_point` field name.
    pub field: String,
    /// Geohash precision `1..=12` (default `5`).
    pub precision: u8,
    /// Maximum number of grid buckets returned (default `10_000`).
    pub size: usize,
    /// Optional per-shard candidate bucket limit (`-1` means unbounded).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_size: Option<i64>,
    /// Optional bounding box filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<GeoGridBounds>,
}

/// `geotile_grid` spatial bucket aggregation specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeotileGridSpec {
    /// Target `geo_point` field name.
    pub field: String,
    /// Web Mercator zoom level `0..=29` (default `7`).
    pub precision: u8,
    /// Maximum number of grid buckets returned (default `10_000`).
    pub size: usize,
    /// Optional per-shard candidate bucket limit (`-1` means unbounded).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_size: Option<i64>,
    /// Optional bounding box filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<GeoGridBounds>,
}

/// `geohex_grid` spatial bucket aggregation specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeohexGridSpec {
    /// Target `geo_point` field name.
    pub field: String,
    /// H3 resolution `0..=15` (default `5`).
    pub precision: u8,
    /// Maximum number of grid buckets returned (default `10_000`).
    pub size: usize,
    /// Optional per-shard candidate bucket limit (`-1` means unbounded).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_size: Option<i64>,
    /// Optional bounding box filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<GeoGridBounds>,
}

/// Single spatial grid cell bucket emitted by `geohash_grid`, `geotile_grid`, or `geohex_grid`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoGridBucket {
    /// Encoded cell identifier (`geohash`, `"z/x/y"`, or H3 hex string).
    pub key: String,
    /// Number of documents falling into this grid cell.
    pub doc_count: u64,
    /// Nested sub-aggregation results.
    #[serde(flatten)]
    pub sub_aggs: BTreeMap<String, AggResult>,
}

/// Finalized OpenSearch 3.10.1 result for spatial grid bucket aggregations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoGridResult {
    /// Ordered spatial grid cell buckets (`doc_count` descending, then the cell number descending).
    pub buckets: Vec<GeoGridBucket>,
}
