//! OpenSearch Query DSL AST.
//!
//! Covers all 10 query types:
//! `match_all`, `match_none`, `term`, `terms`, `ids`, `exists`, `prefix`, `range`, `match`,
//! and `bool`.

use std::ops::Bound;

use crate::automaton::{
    DEFAULT_FUZZY_MAX_EXPANSIONS, DEFAULT_MAX_DETERMINIZED_STATES, Fuzziness, RegexpFlags,
    RewriteMode,
};
use crate::geo::{
    GeoBoundingBoxQuery, GeoDistanceQuery, GeoGridQuery, GeoPoint, GeoPolygonQuery, GeoShapeQuery,
    XyShapeQuery,
};
use quorix_index::{
    BkdKeyKind, BkdRangeQuery, parse_explicit_date_epoch_millis, parse_slash_date,
    parse_strict_date_optional_time,
};

/// Returns `true` if `text` contains the word `now` (ASCII case-insensitive), used to reject
/// relative date-math expressions from request caching.
#[must_use]
pub fn contains_now_token(text: &str) -> bool {
    let bytes = text.as_bytes();
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut i = 0;
    while i + 3 <= bytes.len() {
        if bytes[i..i + 3].eq_ignore_ascii_case(b"now") {
            let before_ok = i == 0 || !is_word(bytes[i - 1]);
            let after_ok = i + 3 == bytes.len() || !is_word(bytes[i + 3]);
            if before_ok && after_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Top-level Query DSL AST node.
#[derive(Debug, Clone, PartialEq)]
pub enum Query {
    /// Matches every live, DLS-permitted document with a constant score (`boost`).
    MatchAll(MatchAllQuery),
    /// Matches zero documents.
    MatchNone(MatchNoneQuery),
    /// Exact term / scalar equality query.
    Term(TermQuery),
    /// Multi-value exact match disjunction (constant score = `boost`).
    Terms(TermsQuery),
    /// Document `_id` lookup query (constant score = `boost`).
    Ids(IdsQuery),
    /// One slice of a scroll or point in time search; only used as a filter.
    Slice(SliceQuery),
    /// Matches documents containing at least one non-null value for `field` (constant score = `boost`).
    Exists(ExistsQuery),
    /// Keyword / term prefix query (constant score = `boost`).
    Prefix(PrefixQuery),
    /// 1D range query backed by BKD points with DocValues / keyword TermDict fallbacks (constant score = `boost`).
    Range(RangeQuery),
    /// Analyzed full-text match query scored with shard-level Lucene 10 BM25.
    Match(MatchQuery),
    /// Compound boolean query combining `must`, `filter`, `should`, and `must_not` clauses.
    Bool(BoolQuery),
    /// Wraps a filter query and returns a constant score (`boost`) for every matching document.
    ConstantScore(ConstantScoreQuery),
    /// Returns documents matching `positive` while multiplying scores of documents that also
    /// match `negative` by `negative_boost`.
    Boosting(BoostingQuery),
    /// Returns documents matching any sub-query, scoring `max + tie_breaker * sum_of_others`.
    DisMax(DisMaxQuery),
    /// Modifies the score of documents matching `query` via weighted/random/factor/decay functions.
    FunctionScore(FunctionScoreQuery),
    /// Analyzed exact or sloppy phrase query backed by `POSITIONS_OFFSETS`.
    MatchPhrase(MatchPhraseQuery),
    /// Analyzed phrase query whose final token is expanded as a lexicographical prefix.
    MatchPhrasePrefix(MatchPhrasePrefixQuery),
    /// Analyzed query expanding non-final tokens to `term` clauses and the final token to a
    /// `prefix` disjunction inside a `bool` query.
    MatchBoolPrefix(MatchBoolPrefixQuery),
    /// Multi-field full-text query supporting `best_fields`, `most_fields`, `cross_fields`,
    /// `phrase`, `phrase_prefix`, and `bool_prefix`.
    MultiMatch(MultiMatchQuery),
    /// Multi-field full-text query using Lucene 10 BM25F (`CombinedFieldQuery`).
    CombinedFields(CombinedFieldsQuery),
    /// `common` terms query partitioning tokens into low-frequency and high-frequency sets.
    CommonTerms(CommonTermsQuery),
    /// `terms_set` query requiring at least `minimum_should_match_field` matching terms per doc.
    TermsSet(TermsSetQuery),
    /// `wildcard` pattern query (`*`, `?`, `\`) compiled to a bounded DFA.
    Wildcard(WildcardQuery),
    /// `regexp` query using Lucene `RegExp` syntax compiled to a bounded DFA.
    Regexp(RegexpQuery),
    /// `fuzzy` Levenshtein / Damerau-Levenshtein query with `AUTO` fuzziness and expansion cap.
    Fuzzy(FuzzyQuery),
    /// Lucene `query_string` query with boolean operators, grouping, ranges, wildcards, regexes,
    /// fuzziness, boosts, and fail-closed FLS field expansion.
    QueryString(QueryStringQuery),
    /// Error-tolerant Lucene `simple_query_string` query controlled by operator `flags`.
    SimpleQueryString(SimpleQueryStringQuery),
    /// Lucene 10 linear-time minimal-interval query (`match`, `prefix`, `wildcard`, `fuzzy`,
    /// `all_of`, `any_of`, and 8 relational `filter` rules).
    Intervals(IntervalsQuery),
    /// OpenSearch span query tree (`span_term`, `span_near`, `span_or`, `span_not`, `span_first`,
    /// `span_multi`, `span_containing`, `span_within`, `span_field_masking`).
    Span(super::span_ast::SpanQuery),
    /// 2D geographic bounding box query (`geo_bounding_box`).
    GeoBoundingBox(GeoBoundingBoxQuery),
    /// 2D geographic radius query (`geo_distance`).
    GeoDistance(GeoDistanceQuery),
    /// 2D geographic polygon query (`geo_polygon`).
    GeoPolygon(GeoPolygonQuery),
    /// 2D geographic grid cell query (`geo_grid`: geohash, geotile, geohex).
    GeoGrid(GeoGridQuery),
    /// 4D tessellated geographic shape relation query (`geo_shape`).
    GeoShape(GeoShapeQuery),
    /// 4D tessellated Cartesian shape relation query (`shape` / `xy_shape`).
    XyShape(XyShapeQuery),
    /// `more_like_this` query rewritten from `like`/`unlike` sources into a TF-IDF `bool`.
    MoreLikeThis(MoreLikeThisQuery),
    /// `pinned` query ranking pinned document IDs ahead of an organic query.
    Pinned(PinnedQuery),
    /// `distance_feature` reciprocal-decay scoring query over numeric/date/geo fields.
    DistanceFeature(DistanceFeatureQuery),
    /// `rank_feature` scoring query over a positive numeric feature field.
    RankFeature(RankFeatureQuery),
    /// `rank_features` scoring query over a sparse feature field.
    RankFeatures(RankFeaturesQuery),
    /// `neural_sparse` query over a `sparse_vector` / `rank_features` field.
    NeuralSparse(NeuralSparseQuery),
    /// Block-join nested query selecting parent documents with matching nested children.
    Nested(NestedQuery),
    /// Parent-child `has_child` query selecting parents with matching children.
    HasChild(HasChildQuery),
    /// Parent-child `has_parent` query selecting children with matching parents.
    HasParent(HasParentQuery),
    /// Parent-child `parent_id` query selecting children of a specific parent document.
    ParentId(ParentIdQuery),
    /// Vector k-NN similarity search query with optional pre-filter and radial bounds.
    Knn(Box<KnnQuery>),
    /// Internal shard-rewritten k-NN query holding per-segment winning `(doc_id, score)` pairs.
    ///
    /// Created only by [`crate::knn_rewrite::rewrite_knn_on_shard`]; never parsed from DSL, never
    /// serialized to another node, and never exposed to users.
    KnnResolved(std::sync::Arc<KnnResolvedQuery>),
    /// OpenSearch 3.10.1 `neural` query rewritten to `knn` via an `EmbeddingProvider`.
    Neural(Box<NeuralQuery>),
    /// `terms` query whose values are fetched from a document or a query before the search runs.
    TermsLookup(Box<TermsLookupQuery>),
    /// OpenSearch 3.10 native `hybrid` query combining 1..=5 sub-queries.
    Hybrid(HybridQuery),
    /// OpenSearch `script` boolean filter query executed via Painless.
    Script(ScriptQuery),
    /// OpenSearch `script_score` query wrapping an inner query with Painless scoring.
    ScriptScore(ScriptScoreQuery),
    /// Ranks by a stored learning to rank model.
    Sltr(crate::sltr::SltrQuery),
}

impl Query {
    /// Returns a `match_all` query with default boost `1.0`.
    #[must_use]
    pub const fn match_all() -> Self {
        Self::MatchAll(MatchAllQuery { boost: 1.0 })
    }

    /// Returns a `match_none` query.
    #[must_use]
    pub const fn match_none() -> Self {
        Self::MatchNone(MatchNoneQuery)
    }

    /// Returns `true` if this query is [`Query::MatchAll`].
    #[must_use]
    pub const fn is_match_all(&self) -> bool {
        matches!(self, Self::MatchAll(_))
    }

    /// Returns `true` if this query is [`Query::MatchNone`].
    #[must_use]
    pub const fn is_match_none(&self) -> bool {
        matches!(self, Self::MatchNone(_))
    }

    /// Returns `true` only when every part of this query is known not to depend on wall-clock
    /// time, randomness, scripts, or external mutable lookups.
    #[must_use]
    pub fn is_request_cacheable(&self) -> bool {
        match self {
            Self::MatchAll(_)
            | Self::MatchNone(_)
            | Self::Term(_)
            | Self::Terms(_)
            | Self::Ids(_)
            | Self::Slice(_)
            | Self::Exists(_)
            | Self::Prefix(_)
            | Self::Range(_)
            | Self::Match(_)
            | Self::MatchPhrase(_)
            | Self::MatchPhrasePrefix(_)
            | Self::MatchBoolPrefix(_)
            | Self::MultiMatch(_)
            | Self::CombinedFields(_)
            | Self::CommonTerms(_)
            | Self::TermsSet(_)
            | Self::Wildcard(_)
            | Self::Regexp(_)
            | Self::Fuzzy(_)
            | Self::Intervals(_)
            | Self::Span(_)
            | Self::GeoBoundingBox(_)
            | Self::GeoDistance(_)
            | Self::GeoPolygon(_)
            | Self::GeoGrid(_)
            | Self::GeoShape(_)
            | Self::XyShape(_)
            | Self::MoreLikeThis(_)
            | Self::Pinned(_)
            | Self::DistanceFeature(_)
            | Self::RankFeature(_)
            | Self::RankFeatures(_)
            | Self::NeuralSparse(_)
            | Self::ParentId(_) => true,
            Self::Bool(q) => {
                q.must.iter().all(Self::is_request_cacheable)
                    && q.filter.iter().all(Self::is_request_cacheable)
                    && q.should.iter().all(Self::is_request_cacheable)
                    && q.must_not.iter().all(Self::is_request_cacheable)
            }
            Self::ConstantScore(q) => q.filter.is_request_cacheable(),
            Self::Boosting(q) => {
                q.positive.is_request_cacheable() && q.negative.is_request_cacheable()
            }
            Self::DisMax(q) => q.queries.iter().all(Self::is_request_cacheable),
            Self::FunctionScore(q) => {
                q.query.is_request_cacheable()
                    && q.functions.iter().all(|f| {
                        f.filter.as_ref().is_none_or(Self::is_request_cacheable)
                            && match &f.kind {
                                None
                                | Some(ScoreFunctionKind::FieldValueFactor(_))
                                | Some(ScoreFunctionKind::Decay(_)) => true,
                                Some(ScoreFunctionKind::RandomScore(_))
                                | Some(ScoreFunctionKind::ScriptScore(_)) => false,
                            }
                    })
            }
            Self::QueryString(q) => !contains_now_token(&q.query),
            Self::SimpleQueryString(q) => !contains_now_token(&q.query),
            Self::Nested(q) => q.query.is_request_cacheable(),
            Self::HasChild(q) => q.query.is_request_cacheable(),
            Self::HasParent(q) => q.query.is_request_cacheable(),
            Self::Hybrid(q) => {
                q.queries.iter().all(Self::is_request_cacheable)
                    && q.filter.as_deref().is_none_or(Self::is_request_cacheable)
            }
            Self::Knn(_)
            | Self::KnnResolved(_)
            | Self::Neural(_)
            | Self::TermsLookup(_)
            | Self::Script(_)
            | Self::ScriptScore(_)
            | Self::Sltr(_) => false,
        }
    }

    /// Returns the explicit boost multiplier carried by this query node (`0.0` for `match_none`).
    #[must_use]
    pub fn boost(&self) -> f32 {
        match self {
            Self::MatchAll(q) => q.boost,
            Self::MatchNone(_) => 0.0,
            Self::Slice(_) => 1.0,
            Self::Term(q) => q.boost,
            Self::Terms(q) => q.boost,
            Self::Ids(q) => q.boost,
            Self::Exists(q) => q.boost,
            Self::Prefix(q) => q.boost,
            Self::Range(q) => q.boost,
            Self::Match(q) => q.boost,
            Self::Bool(q) => q.boost,
            Self::ConstantScore(q) => q.boost,
            Self::Boosting(q) => q.boost,
            Self::DisMax(q) => q.boost,
            Self::FunctionScore(q) => q.boost,
            Self::MatchPhrase(q) => q.boost,
            Self::MatchPhrasePrefix(q) => q.boost,
            Self::MatchBoolPrefix(q) => q.boost,
            Self::MultiMatch(q) => q.boost,
            Self::CombinedFields(q) => q.boost,
            Self::CommonTerms(q) => q.boost,
            Self::TermsSet(q) => q.boost,
            Self::Wildcard(q) => q.boost,
            Self::Regexp(q) => q.boost,
            Self::Fuzzy(q) => q.boost,
            Self::QueryString(q) => q.boost,
            Self::SimpleQueryString(q) => q.boost,
            Self::Intervals(q) => q.boost,
            Self::Span(q) => q.boost(),
            Self::GeoBoundingBox(q) => q.boost,
            Self::GeoDistance(q) => q.boost,
            Self::GeoPolygon(q) => q.boost,
            Self::GeoGrid(q) => q.boost,
            Self::GeoShape(q) => q.boost,
            Self::XyShape(q) => q.boost,
            Self::MoreLikeThis(q) => q.boost,
            Self::Pinned(q) => q.boost,
            Self::DistanceFeature(q) => q.boost,
            Self::RankFeature(q) => q.boost,
            Self::RankFeatures(q) => q.boost,
            Self::NeuralSparse(q) => q.boost,
            Self::Nested(q) => q.boost,
            Self::HasChild(q) => q.boost,
            Self::HasParent(q) => q.boost,
            Self::ParentId(q) => q.boost,
            Self::Knn(q) => q.boost,
            Self::KnnResolved(q) => q.boost,
            Self::Neural(q) => q.boost,
            Self::TermsLookup(q) => q.boost,
            Self::Hybrid(q) => q.boost,
            Self::Script(q) => q.boost,
            Self::Sltr(q) => q.boost,
            Self::ScriptScore(q) => q.boost,
        }
    }

    /// Returns a copy of this query with its effective boost multiplied by `factor`.
    #[must_use]
    pub fn with_boost_multiplied(mut self, factor: f32) -> Self {
        match &mut self {
            Self::MatchAll(q) => q.boost *= factor,
            Self::MatchNone(_) | Self::Slice(_) => {}
            Self::Term(q) => q.boost *= factor,
            Self::Terms(q) => q.boost *= factor,
            Self::Ids(q) => q.boost *= factor,
            Self::Exists(q) => q.boost *= factor,
            Self::Prefix(q) => q.boost *= factor,
            Self::Range(q) => q.boost *= factor,
            Self::Match(q) => q.boost *= factor,
            Self::Bool(q) => q.boost *= factor,
            Self::ConstantScore(q) => q.boost *= factor,
            Self::Boosting(q) => q.boost *= factor,
            Self::DisMax(q) => q.boost *= factor,
            Self::FunctionScore(q) => q.boost *= factor,
            Self::MatchPhrase(q) => q.boost *= factor,
            Self::MatchPhrasePrefix(q) => q.boost *= factor,
            Self::MatchBoolPrefix(q) => q.boost *= factor,
            Self::MultiMatch(q) => q.boost *= factor,
            Self::CombinedFields(q) => q.boost *= factor,
            Self::CommonTerms(q) => q.boost *= factor,
            Self::TermsSet(q) => q.boost *= factor,
            Self::Wildcard(q) => q.boost *= factor,
            Self::Regexp(q) => q.boost *= factor,
            Self::Fuzzy(q) => q.boost *= factor,
            Self::QueryString(q) => q.boost *= factor,
            Self::SimpleQueryString(q) => q.boost *= factor,
            Self::Intervals(q) => q.boost *= factor,
            Self::Span(q) => q.multiply_boost(factor),
            Self::GeoBoundingBox(q) => q.boost *= factor,
            Self::GeoDistance(q) => q.boost *= factor,
            Self::GeoPolygon(q) => q.boost *= factor,
            Self::GeoGrid(q) => q.boost *= factor,
            Self::GeoShape(q) => q.boost *= factor,
            Self::XyShape(q) => q.boost *= factor,
            Self::MoreLikeThis(q) => q.boost *= factor,
            Self::Pinned(q) => q.boost *= factor,
            Self::DistanceFeature(q) => q.boost *= factor,
            Self::RankFeature(q) => q.boost *= factor,
            Self::RankFeatures(q) => q.boost *= factor,
            Self::NeuralSparse(q) => q.boost *= factor,
            Self::Nested(q) => q.boost *= factor,
            Self::HasChild(q) => q.boost *= factor,
            Self::HasParent(q) => q.boost *= factor,
            Self::ParentId(q) => q.boost *= factor,
            Self::Knn(q) => q.boost *= factor,
            Self::KnnResolved(q) => std::sync::Arc::make_mut(q).boost *= factor,
            Self::Neural(q) => q.boost *= factor,
            Self::TermsLookup(q) => q.boost *= factor,
            Self::Hybrid(q) => q.boost *= factor,
            Self::Script(q) => q.boost *= factor,
            Self::Sltr(q) => q.boost *= factor,
            Self::ScriptScore(q) => q.boost *= factor,
        }
        self
    }

    /// Structural canonical equality used by CBO deduplication (`-0.0 == +0.0` for floats).
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::MatchAll(a), Self::MatchAll(b)) => a.boost.to_bits() == b.boost.to_bits(),
            (Self::MatchNone(_), Self::MatchNone(_)) => true,
            (Self::Term(a), Self::Term(b)) => {
                a.field == b.field
                    && a.value.canonical_eq(&b.value)
                    && a.doc_freq == b.doc_freq
                    && a.boost.to_bits() == b.boost.to_bits()
            }
            (Self::Terms(a), Self::Terms(b)) => {
                a.field == b.field
                    && a.boost.to_bits() == b.boost.to_bits()
                    && a.values.len() == b.values.len()
                    && a.values
                        .iter()
                        .zip(&b.values)
                        .all(|(x, y)| x.canonical_eq(y))
            }
            (Self::Ids(a), Self::Ids(b)) => {
                a.values == b.values && a.boost.to_bits() == b.boost.to_bits()
            }
            (Self::Exists(a), Self::Exists(b)) => {
                a.field == b.field && a.boost.to_bits() == b.boost.to_bits()
            }
            (Self::Prefix(a), Self::Prefix(b)) => {
                a.field == b.field
                    && a.value == b.value
                    && a.rewrite == b.rewrite
                    && a.boost.to_bits() == b.boost.to_bits()
            }
            (Self::Range(a), Self::Range(b)) => {
                a.field == b.field
                    && a.relation == b.relation
                    && a.lower.canonical_eq(&b.lower)
                    && a.upper.canonical_eq(&b.upper)
                    && a.boost.to_bits() == b.boost.to_bits()
            }
            (Self::Match(a), Self::Match(b)) => {
                a.field == b.field
                    && a.query == b.query
                    && a.operator == b.operator
                    && a.minimum_should_match == b.minimum_should_match
                    && a.analyzer == b.analyzer
                    && a.zero_terms_query == b.zero_terms_query
                    && a.fuzzy == b.fuzzy
                    && a.lenient == b.lenient
                    && a.boost.to_bits() == b.boost.to_bits()
            }
            (Self::Bool(a), Self::Bool(b)) => {
                a.minimum_should_match == b.minimum_should_match
                    && a.boost.to_bits() == b.boost.to_bits()
                    && slice_canonical_eq(&a.must, &b.must)
                    && slice_canonical_eq(&a.filter, &b.filter)
                    && slice_canonical_eq(&a.should, &b.should)
                    && slice_canonical_eq(&a.must_not, &b.must_not)
            }
            (Self::ConstantScore(a), Self::ConstantScore(b)) => {
                a.boost.to_bits() == b.boost.to_bits() && a.filter.canonical_eq(&b.filter)
            }
            (Self::Boosting(a), Self::Boosting(b)) => {
                a.boost.to_bits() == b.boost.to_bits()
                    && a.negative_boost.to_bits() == b.negative_boost.to_bits()
                    && a.positive.canonical_eq(&b.positive)
                    && a.negative.canonical_eq(&b.negative)
            }
            (Self::DisMax(a), Self::DisMax(b)) => {
                a.boost.to_bits() == b.boost.to_bits()
                    && a.tie_breaker.to_bits() == b.tie_breaker.to_bits()
                    && slice_canonical_eq(&a.queries, &b.queries)
            }
            (Self::FunctionScore(a), Self::FunctionScore(b)) => {
                a.boost.to_bits() == b.boost.to_bits()
                    && a.boost_mode == b.boost_mode
                    && a.score_mode == b.score_mode
                    && a.max_boost.map(f32::to_bits) == b.max_boost.map(f32::to_bits)
                    && a.min_score.map(f32::to_bits) == b.min_score.map(f32::to_bits)
                    && a.query.canonical_eq(&b.query)
                    && a.functions.len() == b.functions.len()
                    && a.functions
                        .iter()
                        .zip(&b.functions)
                        .all(|(x, y)| x.canonical_eq(y))
            }
            (Self::MatchPhrase(a), Self::MatchPhrase(b)) => {
                a.field == b.field
                    && a.query == b.query
                    && a.slop == b.slop
                    && a.analyzer == b.analyzer
                    && a.zero_terms_query == b.zero_terms_query
                    && a.boost.to_bits() == b.boost.to_bits()
            }
            (Self::MatchPhrasePrefix(a), Self::MatchPhrasePrefix(b)) => {
                a.field == b.field
                    && a.query == b.query
                    && a.slop == b.slop
                    && a.max_expansions == b.max_expansions
                    && a.analyzer == b.analyzer
                    && a.zero_terms_query == b.zero_terms_query
                    && a.boost.to_bits() == b.boost.to_bits()
            }
            (Self::MatchBoolPrefix(a), Self::MatchBoolPrefix(b)) => {
                a.field == b.field
                    && a.query == b.query
                    && a.operator == b.operator
                    && a.minimum_should_match == b.minimum_should_match
                    && a.lenient == b.lenient
                    && a.analyzer == b.analyzer
                    && a.fuzzy == b.fuzzy
                    && a.boost.to_bits() == b.boost.to_bits()
            }
            (Self::MultiMatch(a), Self::MultiMatch(b)) => {
                a.query == b.query
                    && a.fields == b.fields
                    && a.query_type == b.query_type
                    && a.tie_breaker.to_bits() == b.tie_breaker.to_bits()
                    && a.operator == b.operator
                    && a.minimum_should_match == b.minimum_should_match
                    && a.fuzzy == b.fuzzy
                    && a.lenient == b.lenient
                    && a.slop == b.slop
                    && a.max_expansions == b.max_expansions
                    && a.analyzer == b.analyzer
                    && a.search_analyzers == b.search_analyzers
                    && a.zero_terms_query == b.zero_terms_query
                    && a.boost.to_bits() == b.boost.to_bits()
            }
            (Self::CombinedFields(a), Self::CombinedFields(b)) => {
                a.query == b.query
                    && a.fields == b.fields
                    && a.operator == b.operator
                    && a.minimum_should_match == b.minimum_should_match
                    && a.auto_generate_synonyms_phrase_query
                        == b.auto_generate_synonyms_phrase_query
                    && a.zero_terms_query == b.zero_terms_query
                    && a.boost.to_bits() == b.boost.to_bits()
            }
            (Self::CommonTerms(a), Self::CommonTerms(b)) => {
                a.field == b.field
                    && a.query == b.query
                    && canonical_f64_bits(a.cutoff_frequency)
                        == canonical_f64_bits(b.cutoff_frequency)
                    && a.low_freq_operator == b.low_freq_operator
                    && a.high_freq_operator == b.high_freq_operator
                    && a.minimum_should_match == b.minimum_should_match
                    && a.analyzer == b.analyzer
                    && a.boost.to_bits() == b.boost.to_bits()
            }
            (Self::TermsSet(a), Self::TermsSet(b)) => {
                a.field == b.field
                    && a.terms == b.terms
                    && a.minimum_should_match_field == b.minimum_should_match_field
                    && a.minimum_should_match_script == b.minimum_should_match_script
                    && a.boost.to_bits() == b.boost.to_bits()
            }
            (Self::Wildcard(a), Self::Wildcard(b)) => {
                a.field == b.field
                    && a.value == b.value
                    && a.case_insensitive == b.case_insensitive
                    && a.rewrite == b.rewrite
                    && a.max_determinized_states == b.max_determinized_states
                    && a.boost.to_bits() == b.boost.to_bits()
            }
            (Self::Regexp(a), Self::Regexp(b)) => {
                a.field == b.field
                    && a.value == b.value
                    && a.flags == b.flags
                    && a.case_insensitive == b.case_insensitive
                    && a.max_determinized_states == b.max_determinized_states
                    && a.rewrite == b.rewrite
                    && a.boost.to_bits() == b.boost.to_bits()
            }
            (Self::Fuzzy(a), Self::Fuzzy(b)) => {
                a.field == b.field
                    && a.value == b.value
                    && a.fuzziness == b.fuzziness
                    && a.prefix_length == b.prefix_length
                    && a.max_expansions == b.max_expansions
                    && a.transpositions == b.transpositions
                    && a.rewrite == b.rewrite
                    && a.boost.to_bits() == b.boost.to_bits()
            }
            (Self::QueryString(a), Self::QueryString(b)) => a.canonical_eq(b),
            (Self::SimpleQueryString(a), Self::SimpleQueryString(b)) => a.canonical_eq(b),
            (Self::Intervals(a), Self::Intervals(b)) => a.canonical_eq(b),
            (Self::Span(a), Self::Span(b)) => a.canonical_eq(b),
            (Self::GeoBoundingBox(a), Self::GeoBoundingBox(b)) => a.canonical_eq(b),
            (Self::GeoDistance(a), Self::GeoDistance(b)) => a.canonical_eq(b),
            (Self::GeoPolygon(a), Self::GeoPolygon(b)) => a.canonical_eq(b),
            (Self::GeoGrid(a), Self::GeoGrid(b)) => a.canonical_eq(b),
            (Self::GeoShape(a), Self::GeoShape(b)) => a.canonical_eq(b),
            (Self::XyShape(a), Self::XyShape(b)) => a.canonical_eq(b),
            (Self::MoreLikeThis(a), Self::MoreLikeThis(b)) => a.canonical_eq(b),
            (Self::Pinned(a), Self::Pinned(b)) => a.canonical_eq(b),
            (Self::DistanceFeature(a), Self::DistanceFeature(b)) => a.canonical_eq(b),
            (Self::RankFeature(a), Self::RankFeature(b)) => a.canonical_eq(b),
            (Self::RankFeatures(a), Self::RankFeatures(b)) => a.canonical_eq(b),
            (Self::NeuralSparse(a), Self::NeuralSparse(b)) => a.canonical_eq(b),
            (Self::Nested(a), Self::Nested(b)) => a.canonical_eq(b),
            (Self::HasChild(a), Self::HasChild(b)) => a.canonical_eq(b),
            (Self::HasParent(a), Self::HasParent(b)) => a.canonical_eq(b),
            (Self::ParentId(a), Self::ParentId(b)) => a.canonical_eq(b),
            (Self::Knn(a), Self::Knn(b)) => a.canonical_eq(b),
            (Self::KnnResolved(a), Self::KnnResolved(b)) => a.canonical_eq(b),
            (Self::Neural(a), Self::Neural(b)) => a.canonical_eq(b),
            (Self::TermsLookup(a), Self::TermsLookup(b)) => a.canonical_eq(b),
            (Self::Hybrid(a), Self::Hybrid(b)) => a.canonical_eq(b),
            (Self::Sltr(a), Self::Sltr(b)) => a == b,
            (Self::Script(a), Self::Script(b)) => {
                a.script == b.script && a.boost.to_bits() == b.boost.to_bits()
            }
            (Self::ScriptScore(a), Self::ScriptScore(b)) => {
                a.query.canonical_eq(&b.query)
                    && a.script == b.script
                    && a.min_score.map(f32::to_bits) == b.min_score.map(f32::to_bits)
                    && a.boost.to_bits() == b.boost.to_bits()
            }
            _ => false,
        }
    }
}

fn slice_canonical_eq(a: &[Query], b: &[Query]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.canonical_eq(y))
}

/// `match_all` query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatchAllQuery {
    /// Constant score assigned to every matching document (default `1.0`).
    pub boost: f32,
}

impl Default for MatchAllQuery {
    fn default() -> Self {
        Self { boost: 1.0 }
    }
}

/// `match_none` query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MatchNoneQuery;

/// Scalar value accepted by `term` and `terms` queries.
#[derive(Debug, Clone, PartialEq)]
pub enum TermValue {
    /// UTF-8 keyword / term bytes.
    String(String),
    /// Signed 64-bit integer.
    Int(i64),
    /// Unsigned 64-bit integer (beyond `i64::MAX`).
    Uint(u64),
    /// IEEE-754 double-precision float.
    Float(f64),
    /// Boolean value (`true` / `false`).
    Bool(bool),
}

impl TermValue {
    /// Structural equality for query deduplication; floats compare bitwise because `-0.0` and
    /// `+0.0` are distinct point values.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::String(a), Self::String(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Uint(a), Self::Uint(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => a.to_bits() == b.to_bits(),
            (Self::Bool(a), Self::Bool(b)) => a == b,
            _ => false,
        }
    }

    /// Returns the string representation used for inverted-index term lookup.
    #[must_use]
    pub fn as_term_string(&self) -> std::borrow::Cow<'_, str> {
        match self {
            Self::String(s) => std::borrow::Cow::Borrowed(s.as_str()),
            Self::Int(v) => std::borrow::Cow::Owned(v.to_string()),
            Self::Uint(v) => std::borrow::Cow::Owned(v.to_string()),
            Self::Float(v) => std::borrow::Cow::Owned(v.to_string()),
            Self::Bool(b) => std::borrow::Cow::Borrowed(if *b { "true" } else { "false" }),
        }
    }
}

#[inline]
fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0_f64.to_bits()
    } else {
        v.to_bits()
    }
}

/// `term` query.
#[derive(Debug, Clone, PartialEq)]
pub struct TermQuery {
    /// Target field name.
    pub field: String,
    /// Exact value to match.
    pub value: TermValue,
    /// Document frequency to score with. It is set on the terms that a fuzzy, prefix, wildcard
    /// or regexp query was rewritten to; such terms are scored with BM25 on every field type.
    pub doc_freq: Option<u64>,
    /// Query boost multiplier (default `1.0`).
    pub boost: f32,
}

/// `terms` query.
#[derive(Debug, Clone, PartialEq)]
pub struct TermsQuery {
    /// Target field name.
    pub field: String,
    /// Set of exact candidate values (disjunction).
    pub values: Vec<TermValue>,
    /// Constant score assigned to matching documents (default `1.0`).
    pub boost: f32,
}

/// `terms` query that takes its values from another document or from the hits of a query.
#[derive(Debug, Clone, PartialEq)]
pub struct TermsLookupQuery {
    /// Target field name.
    pub field: String,
    /// Index to read the values from.
    pub index: String,
    /// Document to read; `query` is used when it is absent.
    pub id: Option<String>,
    /// Path of the field that holds the values.
    pub path: String,
    /// Routing of the document.
    pub routing: Option<String>,
    /// Reads the values as stored fields.
    pub store: bool,
    /// Query whose hits supply the values.
    pub query: Option<Box<Query>>,
    /// The fetched value is one serialized roaring bitmap (`value_type: bitmap`).
    pub bitmap: bool,
    /// Constant score assigned to matching documents (default `1.0`).
    pub boost: f32,
}

impl TermsLookupQuery {
    /// Structural equality with `-0.0` treated as `+0.0` in the boost.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.field == other.field
            && self.index == other.index
            && self.id == other.id
            && self.path == other.path
            && self.routing == other.routing
            && self.store == other.store
            && self.bitmap == other.bitmap
            && match (&self.query, &other.query) {
                (None, None) => true,
                (Some(a), Some(b)) => a.canonical_eq(b),
                _ => false,
            }
            && canonical_f32_bits(self.boost) == canonical_f32_bits(other.boost)
    }
}

/// `ids` query.
#[derive(Debug, Clone, PartialEq)]
pub struct IdsQuery {
    /// Document `_id` values to match.
    pub values: Vec<String>,
    /// Constant score assigned to matching documents (default `1.0`).
    pub boost: f32,
}

/// One of `max` disjoint parts of all documents, split by the hash of `field`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceQuery {
    /// `_id` or a numeric field.
    pub field: String,
    /// Number of this slice, below `max`.
    pub id: u32,
    /// Number of slices.
    pub max: u32,
    /// The shards of the index that the slice is limited to, when a request names routing.
    pub shards: Option<ShardSelection>,
    /// How the shards of the index share the slices, set for an index with several shards.
    pub layout: Option<SliceLayout>,
}

/// The shards that a sliced search looks at, in order: the slices are shared out over them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceLayout {
    /// Numbers of the shards that are searched, ascending.
    pub shards: Vec<u32>,
    /// How routing values map to shards.
    pub math: quorix_common::ShardMath,
}

/// The documents of the shards `selected`, as OpenSearch would place them in the shards of the
/// index: a document goes to the shard its routing (or its `_id`) hashes to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardSelection {
    /// Numbers of the shards that are searched.
    pub selected: Vec<u32>,
    /// How routing values map to shards.
    pub math: quorix_common::ShardMath,
}

/// `exists` query.
#[derive(Debug, Clone, PartialEq)]
pub struct ExistsQuery {
    /// Target field name.
    pub field: String,
    /// Constant score assigned to matching documents (default `1.0`).
    pub boost: f32,
    /// The mapping has a value field with this name: fields below it are its multi-fields and do not
    /// count, also where no document of a segment has a value.
    pub is_leaf: bool,
}

/// `prefix` query.
#[derive(Debug, Clone, PartialEq)]
pub struct PrefixQuery {
    /// Target field name.
    pub field: String,
    /// Byte prefix to match against terms.
    pub value: String,
    /// Multi-term rewrite mode (default [`RewriteMode::ConstantScore`]).
    pub rewrite: RewriteMode,
    /// Constant score assigned to matching documents (default `1.0`).
    pub boost: f32,
}

/// Scalar bound value inside a `range` query.
#[derive(Debug, Clone, PartialEq)]
pub enum RangeValue {
    /// Signed 64-bit integer.
    Int(i64),
    /// Unsigned 64-bit integer (beyond `i64::MAX`).
    Uint(u64),
    /// IEEE-754 double-precision float.
    Float(f64),
    /// Parsed date timestamp in Unix epoch milliseconds.
    DateMillis(i64),
    /// Raw string value for keyword range comparisons (or deferred date/numeric coercion).
    Keyword(String),
}

impl RangeValue {
    /// Structural equality for query deduplication; floats compare bitwise because `-0.0` and
    /// `+0.0` are distinct point values.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Uint(a), Self::Uint(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => a.to_bits() == b.to_bits(),
            (Self::DateMillis(a), Self::DateMillis(b)) => a == b,
            (Self::Keyword(a), Self::Keyword(b)) => a == b,
            _ => false,
        }
    }

    /// Converts this bound value into a signed `i64` if compatible.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) | Self::DateMillis(v) => Some(*v),
            Self::Uint(v) => i64::try_from(*v).ok(),
            Self::Float(v) => {
                if v.is_finite() && v.fract() == 0.0 {
                    Some(*v as i64)
                } else {
                    None
                }
            }
            Self::Keyword(s) => s
                .parse::<i64>()
                .ok()
                .or_else(|| parse_explicit_date_epoch_millis(s))
                .or_else(|| parse_strict_date_optional_time(s))
                .or_else(|| parse_slash_date(s)),
        }
    }

    /// Converts this bound value into an unsigned `u64` if compatible.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint(v) => Some(*v),
            Self::Int(v) | Self::DateMillis(v) => u64::try_from(*v).ok(),
            Self::Float(v) => {
                if v.is_finite() && *v >= 0.0 && v.fract() == 0.0 {
                    Some(*v as u64)
                } else {
                    None
                }
            }
            Self::Keyword(s) => s.parse::<u64>().ok(),
        }
    }

    /// Converts this bound value into an `f64` if compatible.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(v) => Some(*v),
            Self::Int(v) | Self::DateMillis(v) => Some(*v as f64),
            Self::Uint(v) => Some(*v as f64),
            Self::Keyword(s) => s.parse::<f64>().ok(),
        }
    }

    /// Converts this bound value into Unix epoch milliseconds if compatible.
    #[must_use]
    pub fn as_date_millis(&self) -> Option<i64> {
        match self {
            Self::DateMillis(v) | Self::Int(v) => Some(*v),
            Self::Uint(v) => i64::try_from(*v).ok(),
            Self::Float(_) => None,
            Self::Keyword(s) => parse_strict_date_optional_time(s)
                .or_else(|| parse_slash_date(s))
                .or_else(|| parse_explicit_date_epoch_millis(s)),
        }
    }

    /// Converts this bound value into a keyword byte slice representation.
    #[must_use]
    pub fn as_keyword_string(&self) -> std::borrow::Cow<'_, str> {
        match self {
            Self::Keyword(s) => std::borrow::Cow::Borrowed(s.as_str()),
            Self::Int(v) | Self::DateMillis(v) => std::borrow::Cow::Owned(v.to_string()),
            Self::Uint(v) => std::borrow::Cow::Owned(v.to_string()),
            Self::Float(v) => std::borrow::Cow::Owned(v.to_string()),
        }
    }
}

/// One side of a `range` query.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum RangeBound {
    /// No bound on this side.
    #[default]
    Unbounded,
    /// Inclusive bound (`gte` / `lte`).
    Included(RangeValue),
    /// Exclusive bound (`gt` / `lt`).
    Excluded(RangeValue),
}

impl RangeBound {
    /// Canonical equality normalizing `-0.0` to `+0.0`.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Unbounded, Self::Unbounded) => true,
            (Self::Included(a), Self::Included(b)) | (Self::Excluded(a), Self::Excluded(b)) => {
                a.canonical_eq(b)
            }
            _ => false,
        }
    }

    /// Converts this bound to `std::ops::Bound<T>` using `f`.
    #[must_use]
    pub fn map_ref<T>(&self, f: impl FnOnce(&RangeValue) -> Option<T>) -> Option<Bound<T>> {
        match self {
            Self::Unbounded => Some(Bound::Unbounded),
            Self::Included(v) => Some(Bound::Included(f(v)?)),
            Self::Excluded(v) => Some(Bound::Excluded(f(v)?)),
        }
    }
}

/// How the stored range of a range-typed field must relate to the queried range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RangeRelation {
    /// The stored range shares at least one value with the queried range (default).
    #[default]
    Intersects,
    /// The stored range contains the whole queried range.
    Contains,
    /// The stored range lies inside the queried range.
    Within,
}

/// `range` query over numeric, date, or keyword fields.
#[derive(Debug, Clone, PartialEq)]
pub struct RangeQuery {
    /// Relation to the stored range; only range-typed fields (`integer_range`, `date_range`, ...)
    /// use it.
    pub relation: RangeRelation,
    /// Target field name.
    pub field: String,
    /// Lower bound (`gt` / `gte`).
    pub lower: RangeBound,
    /// Upper bound (`lt` / `lte`).
    pub upper: RangeBound,
    /// Constant score assigned to matching documents (default `1.0`).
    pub boost: f32,
}

impl RangeQuery {
    /// Compiles this range query into a 1D [`BkdRangeQuery`] for `kind`, or returns `None` if
    /// bounds cannot be converted to `kind`.
    #[must_use]
    pub fn to_bkd_query(&self, kind: BkdKeyKind) -> Option<BkdRangeQuery> {
        match kind {
            BkdKeyKind::I64 => {
                let lo = self.lower.map_ref(RangeValue::as_i64)?;
                let hi = self.upper.map_ref(RangeValue::as_i64)?;
                Some(BkdRangeQuery::from_i64(lo, hi))
            }
            BkdKeyKind::U64 => {
                let lo = self.lower.map_ref(RangeValue::as_u64)?;
                let hi = self.upper.map_ref(RangeValue::as_u64)?;
                Some(BkdRangeQuery::from_u64(lo, hi))
            }
            BkdKeyKind::F64 => {
                let lo = self.lower.map_ref(RangeValue::as_f64)?;
                let hi = self.upper.map_ref(RangeValue::as_f64)?;
                Some(BkdRangeQuery::from_f64(lo, hi))
            }
            BkdKeyKind::DateMillis => {
                let lo = self.lower.map_ref(RangeValue::as_date_millis)?;
                let hi = self.upper.map_ref(RangeValue::as_date_millis)?;
                Some(BkdRangeQuery::from_date_millis(lo, hi))
            }
        }
    }
}

/// Boolean operator for analyzed `match` queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MatchOperator {
    /// Any analyzed term may match (default).
    #[default]
    Or,
    /// Every analyzed term must match.
    And,
}

/// Behavior when a `match` query produces zero tokens after analysis (e.g., all stop words).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZeroTermsQuery {
    /// Match zero documents (default).
    #[default]
    None,
    /// Match all documents.
    All,
}

/// Single threshold-conditional clause inside OpenSearch `minimum_should_match` (e.g., `3<90%`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MsmClause {
    /// Upper threshold: applies when `optional_clause_count > threshold`.
    pub threshold: usize,
    /// Rule applied when `optional_clause_count > threshold`.
    pub spec: MsmSimple,
}

/// Non-conditional `minimum_should_match` specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MsmSimple {
    /// Fixed integer (positive: at least `n`, negative: at least `total - |n|`).
    Integer(i32),
    /// Percentage of optional clauses (positive or negative, e.g., `75.0` or `-25.0`).
    Percentage(f32),
}

impl MsmSimple {
    /// Evaluates this rule for `total` optional clauses with OpenSearch
    /// `calculateMinShouldMatch` rounding. A negative result becomes `0`; there is no upper
    /// bound, so a requirement above `total` stays unsatisfiable.
    #[must_use]
    pub fn resolve(self, total: usize) -> usize {
        let total_i = total as i64;
        let raw = match self {
            Self::Integer(n) => {
                let n64 = i64::from(n);
                if n64 >= 0 { n64 } else { total_i + n64 }
            }
            Self::Percentage(pct) => {
                let delta = ((total as f32 * pct) * 0.01_f32).trunc() as i64;
                if pct >= 0.0 { delta } else { total_i + delta }
            }
        };
        raw.max(0) as usize
    }
}

/// OpenSearch `minimum_should_match` specification supporting integers, negative integers,
/// percentages, and conditional expressions (e.g. `3<90%`, `2<-25% 9<-3`).
#[derive(Debug, Clone, PartialEq)]
pub enum MinimumShouldMatch {
    /// Simple integer or percentage rule.
    Simple(MsmSimple),
    /// Threshold-conditional rules evaluated against the optional clause count.
    ///
    /// Matches OpenSearch/Lucene `calculateMinShouldMatch`: if `default` is present it applies
    /// when no conditional threshold is strictly less than `total`.
    Conditional {
        /// Optional fallback rule when `total <= min_threshold`.
        default: Option<MsmSimple>,
        /// Conditional clauses sorted ascending by `threshold`.
        clauses: Vec<MsmClause>,
    },
}

impl MinimumShouldMatch {
    /// Convenience constructor for an integer rule.
    #[must_use]
    pub const fn integer(n: i32) -> Self {
        Self::Simple(MsmSimple::Integer(n))
    }

    /// Convenience constructor for a percentage rule.
    #[must_use]
    pub const fn percentage(pct: f32) -> Self {
        Self::Simple(MsmSimple::Percentage(pct))
    }

    /// Resolves the required number of matching `should` clauses for `total` optional clauses.
    /// The result may exceed `total`, in which case no document can match.
    #[must_use]
    pub fn resolve(&self, total: usize) -> usize {
        match self {
            Self::Simple(rule) => rule.resolve(total),
            Self::Conditional { default, clauses } => {
                let mut selected = *default;
                for clause in clauses {
                    if total > clause.threshold {
                        selected = Some(clause.spec);
                    }
                }
                match selected {
                    Some(rule) => rule.resolve(total),
                    None => total,
                }
            }
        }
    }
}

/// Number of analyzed clauses a full-text query over `clause_count` terms has to match, or `None`
/// when `minimum_should_match` cannot be satisfied.
///
/// `minimum_should_match` only applies when analysis yields several clauses. With `operator: and`
/// every clause is required and none is optional, so any positive requirement is unsatisfiable.
pub(crate) fn required_text_clauses(
    msm: Option<&MinimumShouldMatch>,
    operator: MatchOperator,
    clause_count: usize,
) -> Option<usize> {
    let msm = msm.filter(|_| clause_count > 1);
    match operator {
        MatchOperator::And => msm
            .is_none_or(|m| m.resolve(0) == 0)
            .then_some(clause_count),
        MatchOperator::Or => {
            let required = msm.map_or(1, |m| m.resolve(clause_count).max(1));
            (msm.is_none() || required <= clause_count).then_some(required)
        }
    }
}

/// Analyzed full-text `match` query.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchQuery {
    /// Target field name.
    pub field: String,
    /// Raw query text to analyze.
    pub query: String,
    /// Boolean operator across analyzed terms (default `Or`).
    pub operator: MatchOperator,
    /// Optional `minimum_should_match` constraint when `operator == Or`.
    pub minimum_should_match: Option<MinimumShouldMatch>,
    /// Optional analyzer override (falls back to field mapping analyzer, then `"standard"`).
    pub analyzer: Option<String>,
    /// Behavior when analysis produces zero terms (default `None`).
    pub zero_terms_query: ZeroTermsQuery,
    /// Matches every term with the given fuzziness.
    pub fuzzy: Option<FuzzyOptions>,
    /// Matches nothing instead of failing when the text is no value of the field type.
    pub lenient: bool,
    /// Query boost multiplier (default `1.0`).
    pub boost: f32,
    /// Turns the multi-term paths of a synonym graph into phrases (default `true`).
    pub auto_generate_synonyms_phrase_query: bool,
}

/// Compound `bool` query.
#[derive(Debug, Clone, PartialEq)]
pub struct BoolQuery {
    /// Required scoring clauses.
    pub must: Vec<Query>,
    /// Required non-scoring filter clauses.
    pub filter: Vec<Query>,
    /// Optional scoring clauses.
    pub should: Vec<Query>,
    /// Excluded non-scoring clauses.
    pub must_not: Vec<Query>,
    /// Optional `minimum_should_match` constraint applied to `should`.
    pub minimum_should_match: Option<MinimumShouldMatch>,
    /// Query boost multiplier (default `1.0`).
    pub boost: f32,
}

impl Default for BoolQuery {
    fn default() -> Self {
        Self {
            must: Vec::new(),
            filter: Vec::new(),
            should: Vec::new(),
            must_not: Vec::new(),
            minimum_should_match: None,
            boost: 1.0,
        }
    }
}

impl BoolQuery {
    /// Returns the effective required `should` match count following OpenSearch semantics:
    /// - Without `must`, `filter` and `should` clauses: `0` (match all or pure negation).
    /// - If `minimum_should_match` resolves to a positive count: that count. It may exceed
    ///   `should.len()` (even when `should` is empty), and then no document matches.
    /// - Else if `must` or `filter` is non-empty: `0` (optional boost only).
    /// - Else: `1` (a pure disjunction always needs one match).
    #[must_use]
    pub fn effective_minimum_should_match(&self) -> usize {
        let has_required = !self.must.is_empty() || !self.filter.is_empty();
        if !has_required && self.should.is_empty() {
            return 0;
        }
        let resolved = self
            .minimum_should_match
            .as_ref()
            .map_or(0, |m| m.resolve(self.should.len()));
        if has_required {
            resolved
        } else {
            resolved.max(1)
        }
    }

    /// Returns `true` when all four clause lists are empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.must.is_empty()
            && self.filter.is_empty()
            && self.should.is_empty()
            && self.must_not.is_empty()
    }
}

// ============================================================================
// compound & function_score queries
// ============================================================================

/// `constant_score` query wrapping a non-scoring `filter` clause.
#[derive(Debug, Clone, PartialEq)]
pub struct ConstantScoreQuery {
    /// Non-scoring filter clause determining membership.
    pub filter: Box<Query>,
    /// Constant score assigned to every matching document (default `1.0`).
    pub boost: f32,
}

/// `boosting` query demoting documents that match `negative` by `negative_boost`.
#[derive(Debug, Clone, PartialEq)]
pub struct BoostingQuery {
    /// Required scoring clause determining matching documents and base scores.
    pub positive: Box<Query>,
    /// Non-scoring demotion clause; matching docs get `pos_score * negative_boost`.
    pub negative: Box<Query>,
    /// Multiplier applied when `negative` matches (finite, `>= 0.0`).
    pub negative_boost: f32,
    /// Outer query boost multiplier (default `1.0`).
    pub boost: f32,
}

/// `dis_max` query taking the max sub-query score plus `tie_breaker * sum_of_other_scores`.
#[derive(Debug, Clone, PartialEq)]
pub struct DisMaxQuery {
    /// Disjunction sub-queries.
    pub queries: Vec<Query>,
    /// Fraction applied to the sum of all non-max matching sub-query scores (default `0.0`).
    pub tie_breaker: f32,
    /// Outer query boost multiplier (default `1.0`).
    pub boost: f32,
}

impl Default for DisMaxQuery {
    fn default() -> Self {
        Self {
            queries: Vec::new(),
            tie_breaker: 0.0,
            boost: 1.0,
        }
    }
}

/// How the combined function score is merged with the base query score in `function_score`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BoostMode {
    /// `query_score * function_score` (default).
    #[default]
    Multiply,
    /// `function_score` (replaces query score).
    Replace,
    /// `query_score + function_score`.
    Sum,
    /// `(query_score + function_score) / 2.0`.
    Avg,
    /// `max(query_score, function_score)`.
    Max,
    /// `min(query_score, function_score)`.
    Min,
}

/// How multiple matching function scores are combined in `function_score`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScoreMode {
    /// Product of matching function scores (default).
    #[default]
    Multiply,
    /// Sum of matching function scores.
    Sum,
    /// Average of matching function scores.
    Avg,
    /// First matching function score in declaration order.
    First,
    /// Maximum matching function score.
    Max,
    /// Minimum matching function score.
    Min,
}

/// Mathematical modifier applied to `factor * field_value` in `field_value_factor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FieldValueFactorModifier {
    /// Identity: `v`.
    #[default]
    None,
    /// Base-10 logarithm: `log10(v)`.
    Log,
    /// `log10(v + 1)`.
    Log1p,
    /// `log10(v + 2)`.
    Log2p,
    /// Natural logarithm: `ln(v)`.
    Ln,
    /// `ln(v + 1)`.
    Ln1p,
    /// `ln(v + 2)`.
    Ln2p,
    /// `v * v`.
    Square,
    /// `sqrt(v)`.
    Sqrt,
    /// `1.0 / v`.
    Reciprocal,
}

/// Deterministic `random_score` function over `(seed, field_value_or_doc_id)`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RandomScoreFunction {
    /// Optional deterministic seed (hash seed).
    pub seed: Option<u64>,
    /// Optional field name whose value is combined with `seed` (defaults to doc ID).
    pub field: Option<String>,
}

/// `field_value_factor` function scoring documents from numeric Doc Values.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldValueFactorFunction {
    /// Target numeric Doc Values field name.
    pub field: String,
    /// Multiplier applied before `modifier` (default `1.0`).
    pub factor: f64,
    /// Modifier applied to `factor * value` (default [`FieldValueFactorModifier::None`]).
    pub modifier: FieldValueFactorModifier,
    /// Optional fallback value when a document is missing the field.
    pub missing: Option<f64>,
}

/// Decay curve shape for `gauss`, `exp`, and `linear` decay functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecayKind {
    /// Gaussian decay: `exp(-0.5 * d^2 / sigma^2)`.
    Gauss,
    /// Exponential decay: `exp(lambda * d)`.
    Exp,
    /// Linear decay: `max((s - d) / s, 0.0)`.
    Linear,
}

/// How multi-valued numeric/date fields are reduced to a single distance in decay functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MultiValueMode {
    /// Minimum distance to origin (highest decay score, default).
    #[default]
    Min,
    /// Maximum distance to origin (lowest decay score).
    Max,
    /// Average distance to origin.
    Avg,
    /// Sum of distances to origin.
    Sum,
}

/// `gauss`, `exp`, or `linear` decay function over numeric, date, or `geo_point` Doc Values.
#[derive(Debug, Clone, PartialEq)]
pub struct DecayFunction {
    /// Decay curve shape.
    pub kind: DecayKind,
    /// Target numeric, date, or `geo_point` Doc Values field name.
    pub field: String,
    /// Central point where decay score equals `1.0` (numeric value or epoch millis).
    /// Unused (`0.0`) when [`Self::geo_origin`] is `Some`.
    pub origin: f64,
    /// Optional geographic origin when decaying on a `geo_point` field (`scale`/`offset` in meters).
    pub geo_origin: Option<crate::geo::GeoPoint>,
    /// Distance from `origin + offset` where score equals `decay` (must be `> 0.0`).
    pub scale: f64,
    /// Flat distance around `origin` where score remains `1.0` (default `0.0`).
    pub offset: f64,
    /// Target score at distance `offset + scale` (default `0.5`, strictly in `(0.0, 1.0)`).
    pub decay: f64,
    /// Reduction mode for multi-valued Doc Values fields (default [`MultiValueMode::Min`]).
    pub multi_value_mode: MultiValueMode,
}

/// Concrete scoring function variant inside a [`ScoreFunction`].
#[derive(Debug, Clone, PartialEq)]
pub enum ScoreFunctionKind {
    /// Deterministic `random_score`.
    RandomScore(RandomScoreFunction),
    /// Numeric `field_value_factor`.
    FieldValueFactor(FieldValueFactorFunction),
    /// `gauss` / `exp` / `linear` decay function.
    Decay(DecayFunction),
    /// Painless `script_score` function.
    ScriptScore(crate::script_exec::ScriptSpec),
}

impl ScoreFunctionKind {
    /// Canonical equality normalizing `-0.0` to `+0.0`.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::RandomScore(a), Self::RandomScore(b)) => a == b,
            (Self::FieldValueFactor(a), Self::FieldValueFactor(b)) => {
                a.field == b.field
                    && canonical_f64_bits(a.factor) == canonical_f64_bits(b.factor)
                    && a.modifier == b.modifier
                    && a.missing.map(canonical_f64_bits) == b.missing.map(canonical_f64_bits)
            }
            (Self::Decay(a), Self::Decay(b)) => {
                a.kind == b.kind
                    && a.field == b.field
                    && canonical_f64_bits(a.origin) == canonical_f64_bits(b.origin)
                    && canonical_f64_bits(a.scale) == canonical_f64_bits(b.scale)
                    && canonical_f64_bits(a.offset) == canonical_f64_bits(b.offset)
                    && canonical_f64_bits(a.decay) == canonical_f64_bits(b.decay)
                    && a.multi_value_mode == b.multi_value_mode
            }
            (Self::ScriptScore(a), Self::ScriptScore(b)) => a == b,
            _ => false,
        }
    }
}

/// Single entry inside `function_score.functions` (or shorthand directly on `function_score`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ScoreFunction {
    /// Optional filter restricting which documents this function applies to.
    pub filter: Option<Query>,
    /// Optional `_name` of `filter`, emitted in `function_score` explanations.
    pub filter_name: Option<String>,
    /// Optional constant weight (multiplies `kind` score if present, otherwise stands alone).
    pub weight: Option<f32>,
    /// Optional concrete scoring function (`random_score`, `field_value_factor`, or decay).
    pub kind: Option<ScoreFunctionKind>,
}

impl ScoreFunction {
    /// Canonical equality normalizing `-0.0` to `+0.0`.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        let filter_eq = match (&self.filter, &other.filter) {
            (None, None) => true,
            (Some(a), Some(b)) => a.canonical_eq(b),
            _ => false,
        };
        let kind_eq = match (&self.kind, &other.kind) {
            (None, None) => true,
            (Some(a), Some(b)) => a.canonical_eq(b),
            _ => false,
        };
        filter_eq
            && self.filter_name == other.filter_name
            && self.weight.map(f32::to_bits) == other.weight.map(f32::to_bits)
            && kind_eq
    }
}

/// `function_score` compound query modifying base query scores via scoring functions.
#[derive(Debug, Clone, PartialEq)]
pub struct FunctionScoreQuery {
    /// Base query (defaults to `match_all`).
    pub query: Box<Query>,
    /// Outer query boost multiplier (default `1.0`).
    pub boost: f32,
    /// How combined function score is merged with base query score (default `Multiply`).
    pub boost_mode: BoostMode,
    /// How multiple matching function scores are combined (default `Multiply`).
    pub score_mode: ScoreMode,
    /// Optional upper bound on the combined function score before `boost_mode`.
    pub max_boost: Option<f32>,
    /// Optional minimum final score threshold (documents below are excluded).
    pub min_score: Option<f32>,
    /// Ordered list of scoring functions.
    pub functions: Vec<ScoreFunction>,
}

impl Default for FunctionScoreQuery {
    fn default() -> Self {
        Self {
            query: Box::new(Query::match_all()),
            boost: 1.0,
            boost_mode: BoostMode::Multiply,
            score_mode: ScoreMode::Multiply,
            max_boost: None,
            min_score: None,
            functions: Vec::new(),
        }
    }
}

// ============================================================================
// phrase queries
// ============================================================================

/// Default `max_expansions` for `match_phrase_prefix` and `match_bool_prefix`.
pub const DEFAULT_MAX_EXPANSIONS: usize = 50;

/// Analyzed `match_phrase` query backed by two-phase `POSITIONS_OFFSETS` verification.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchPhraseQuery {
    /// Target field name.
    pub field: String,
    /// Raw query text to analyze into positioned terms.
    pub query: String,
    /// Maximum allowed edit distance (transpositions/gaps) between phrase terms (default `0`).
    pub slop: u32,
    /// Optional analyzer override (falls back to field mapping analyzer, then `"standard"`).
    pub analyzer: Option<String>,
    /// Behavior when analysis produces zero terms (default `None`).
    pub zero_terms_query: ZeroTermsQuery,
    /// Query boost multiplier (default `1.0`).
    pub boost: f32,
}

impl MatchPhraseQuery {
    /// Convenience constructor with default options (`slop = 0`, `boost = 1.0`).
    #[must_use]
    pub fn new(field: impl Into<String>, query: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            query: query.into(),
            slop: 0,
            analyzer: None,
            zero_terms_query: ZeroTermsQuery::None,
            boost: 1.0,
        }
    }
}

/// Analyzed `match_phrase_prefix` query expanding the final token lexicographically up to
/// `max_expansions`.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchPhrasePrefixQuery {
    /// Target field name.
    pub field: String,
    /// Raw query text to analyze; the final token is treated as a prefix.
    pub query: String,
    /// Maximum allowed edit distance between phrase terms (default `0`).
    pub slop: u32,
    /// Maximum number of prefix term expansions for the final token (default `50`).
    pub max_expansions: usize,
    /// Optional analyzer override (falls back to field mapping analyzer, then `"standard"`).
    pub analyzer: Option<String>,
    /// Behavior when analysis produces zero terms (default `None`).
    pub zero_terms_query: ZeroTermsQuery,
    /// Query boost multiplier (default `1.0`).
    pub boost: f32,
}

impl MatchPhrasePrefixQuery {
    /// Convenience constructor with default options (`slop = 0`, `max_expansions = 50`, `boost = 1.0`).
    #[must_use]
    pub fn new(field: impl Into<String>, query: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            query: query.into(),
            slop: 0,
            max_expansions: DEFAULT_MAX_EXPANSIONS,
            analyzer: None,
            zero_terms_query: ZeroTermsQuery::None,
            boost: 1.0,
        }
    }
}

/// Analyzed `match_bool_prefix` query rewriting non-final tokens to `term` clauses and the final
/// token to a `prefix` disjunction inside a `bool` query.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchBoolPrefixQuery {
    /// Target field name.
    pub field: String,
    /// Raw query text to analyze; the final token is treated as a prefix.
    pub query: String,
    /// Boolean operator across tokens (default `Or`).
    pub operator: MatchOperator,
    /// Optional `minimum_should_match` constraint when `operator == Or`.
    pub minimum_should_match: Option<MinimumShouldMatch>,
    /// Optional analyzer override (falls back to field mapping analyzer, then `"standard"`).
    pub analyzer: Option<String>,
    /// Matches every term but the last with the given fuzziness.
    pub fuzzy: Option<FuzzyOptions>,
    /// Matches nothing instead of failing when the text is no value of the field type.
    pub lenient: bool,
    /// Query boost multiplier (default `1.0`).
    pub boost: f32,
    /// The `boost` of the field mapping, which the term clauses carry (default `1.0`).
    pub mapping_boost: f32,
}

impl MatchBoolPrefixQuery {
    /// Convenience constructor with default options (`operator = Or`, `max_expansions = 50`, `boost = 1.0`).
    #[must_use]
    pub fn new(field: impl Into<String>, query: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            query: query.into(),
            operator: MatchOperator::Or,
            minimum_should_match: None,
            analyzer: None,
            fuzzy: None,
            lenient: false,
            boost: 1.0,
            mapping_boost: 1.0,
        }
    }
}

// ============================================================================
// multi-field queries: multi_match, combined_fields, common
// ============================================================================

/// Execution mode for `multi_match` queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MultiMatchType {
    /// `dis_max` across per-field `match` queries with `tie_breaker` (default).
    #[default]
    BestFields,
    /// `bool.should` across per-field `match` queries.
    MostFields,
    /// Lucene `BlendedTermQuery` across analyzer-grouped fields with blended DF/doc_count.
    CrossFields,
    /// `dis_max` across per-field `match_phrase` queries with `tie_breaker`.
    Phrase,
    /// `dis_max` across per-field `match_phrase_prefix` queries with `tie_breaker`.
    PhrasePrefix,
    /// `dis_max` across per-field `match_bool_prefix` queries with `tie_breaker`.
    BoolPrefix,
}

/// Multi-field full-text `multi_match` query.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiMatchQuery {
    /// Raw query text to analyze.
    pub query: String,
    /// Field specs (may include `^boost` and `*` wildcards; empty expands to all searchable fields).
    pub fields: Vec<String>,
    /// Execution mode (default [`MultiMatchType::BestFields`]).
    pub query_type: MultiMatchType,
    /// Tie-breaker multiplier for `dis_max` / `cross_fields` modes (default `0.0`).
    pub tie_breaker: f32,
    /// Boolean operator across analyzed terms (default `Or`).
    pub operator: MatchOperator,
    /// Optional `minimum_should_match` constraint when `operator == Or`.
    pub minimum_should_match: Option<MinimumShouldMatch>,
    /// Maximum phrase slop for `phrase` and `phrase_prefix` modes (default `0`).
    pub slop: u32,
    /// Maximum prefix expansions for `phrase_prefix` and `bool_prefix` modes (default `50`).
    pub max_expansions: usize,
    /// Optional analyzer override (falls back to field mapping analyzer, then `"standard"`).
    pub analyzer: Option<String>,
    /// Per-field `search_analyzer` mapping parameters (overrides the field's index analyzer).
    pub search_analyzers: Vec<(String, String)>,
    /// Behavior when analysis produces zero terms (default `None`).
    pub zero_terms_query: ZeroTermsQuery,
    /// Matches every term with the given fuzziness.
    pub fuzzy: Option<FuzzyOptions>,
    /// Whether text that is no value of a field type is an error for that field; by default only
    /// when the fields are named.
    pub lenient: Option<bool>,
    /// `boost` mapping parameters of the fields, applied to the term clauses made for them.
    pub mapping_boosts: Vec<(String, f32)>,
    /// Outer query boost multiplier (default `1.0`).
    pub boost: f32,
}

impl MultiMatchQuery {
    /// Convenience constructor with OpenSearch defaults (`best_fields`, `tie_breaker = 0.0`).
    #[must_use]
    pub fn new(query: impl Into<String>, fields: Vec<String>) -> Self {
        Self {
            query: query.into(),
            fields,
            query_type: MultiMatchType::BestFields,
            tie_breaker: 0.0,
            operator: MatchOperator::Or,
            minimum_should_match: None,
            slop: 0,
            max_expansions: DEFAULT_MAX_EXPANSIONS,
            analyzer: None,
            search_analyzers: Vec::new(),
            zero_terms_query: ZeroTermsQuery::None,
            fuzzy: None,
            lenient: None,
            mapping_boosts: Vec::new(),
            boost: 1.0,
        }
    }
}

/// Multi-field `combined_fields` query scored with Lucene 10 BM25F (`CombinedFieldQuery`).
#[derive(Debug, Clone, PartialEq)]
pub struct CombinedFieldsQuery {
    /// Raw query text to analyze.
    pub query: String,
    /// Field specs (may include `^boost` and `*` wildcards; empty expands to all searchable fields).
    pub fields: Vec<String>,
    /// Boolean operator across analyzed terms (default `Or`).
    pub operator: MatchOperator,
    /// Optional `minimum_should_match` constraint when `operator == Or`.
    pub minimum_should_match: Option<MinimumShouldMatch>,
    /// Whether to auto-generate synonym phrase queries (default `true`).
    pub auto_generate_synonyms_phrase_query: bool,
    /// Behavior when analysis produces zero terms (default `None`).
    pub zero_terms_query: ZeroTermsQuery,
    /// Outer query boost multiplier (default `1.0`).
    pub boost: f32,
}

impl CombinedFieldsQuery {
    /// Convenience constructor with OpenSearch defaults (`operator = Or`, `boost = 1.0`).
    #[must_use]
    pub fn new(query: impl Into<String>, fields: Vec<String>) -> Self {
        Self {
            query: query.into(),
            fields,
            operator: MatchOperator::Or,
            minimum_should_match: None,
            auto_generate_synonyms_phrase_query: true,
            zero_terms_query: ZeroTermsQuery::None,
            boost: 1.0,
        }
    }
}

/// Split `minimum_should_match` specification for `common` terms queries.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CommonMinimumShouldMatch {
    /// Optional constraint applied to the low-frequency term group.
    pub low_freq: Option<MinimumShouldMatch>,
    /// Optional constraint applied to the high-frequency term group.
    pub high_freq: Option<MinimumShouldMatch>,
}

/// `common` terms query partitioning analyzed tokens into low- and high-frequency groups.
#[derive(Debug, Clone, PartialEq)]
pub struct CommonTermsQuery {
    /// Target field name.
    pub field: String,
    /// Raw query text to analyze.
    pub query: String,
    /// Frequency cutoff: `< 1.0` is relative DF ratio (`df / total_docs`), `>= 1.0` is absolute DF.
    pub cutoff_frequency: f64,
    /// Operator for low-frequency terms (default `Or`).
    pub low_freq_operator: MatchOperator,
    /// Operator for high-frequency terms (default `Or`).
    pub high_freq_operator: MatchOperator,
    /// Optional `minimum_should_match` (single applies to `low_freq`, or `{ low_freq, high_freq }`).
    pub minimum_should_match: Option<CommonMinimumShouldMatch>,
    /// Optional analyzer override (falls back to field mapping analyzer, then `"standard"`).
    pub analyzer: Option<String>,
    /// Outer query boost multiplier (default `1.0`).
    pub boost: f32,
    /// Set for a `match` query with `cutoff_frequency`: stacked tokens make it a plain match.
    pub group_stacked: bool,
}

impl CommonTermsQuery {
    /// Convenience constructor with OpenSearch defaults (`cutoff_frequency = 0.001`).
    #[must_use]
    pub fn new(field: impl Into<String>, query: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            query: query.into(),
            cutoff_frequency: 0.001,
            low_freq_operator: MatchOperator::Or,
            high_freq_operator: MatchOperator::Or,
            minimum_should_match: None,
            analyzer: None,
            boost: 1.0,
            group_stacked: false,
        }
    }
}

// ============================================================================
// automaton & term-set queries: terms_set, wildcard, regexp, fuzzy
// ============================================================================

/// `terms_set` query requiring per-document minimum matching term count from a numeric field.
#[derive(Debug, Clone, PartialEq)]
pub struct TermsSetQuery {
    /// Target field name.
    pub field: String,
    /// Candidate terms to match against `field`.
    pub terms: Vec<String>,
    /// Numeric Doc Values field supplying per-document required match count.
    pub minimum_should_match_field: Option<String>,
    /// Script that returns the required match count of a document (`params.num_terms` holds the
    /// number of terms).
    pub minimum_should_match_script: Option<crate::script_exec::ScriptSpec>,
    /// Query boost multiplier (default `1.0`).
    pub boost: f32,
}

impl TermsSetQuery {
    /// Convenience constructor with default boost `1.0`.
    #[must_use]
    pub fn new(
        field: impl Into<String>,
        terms: Vec<String>,
        minimum_should_match_field: Option<String>,
    ) -> Self {
        Self {
            field: field.into(),
            terms,
            minimum_should_match_field,
            minimum_should_match_script: None,
            boost: 1.0,
        }
    }
}

/// `wildcard` query supporting `*`, `?`, and `\` escapes compiled to a bounded DFA.
#[derive(Debug, Clone, PartialEq)]
pub struct WildcardQuery {
    /// Target field name.
    pub field: String,
    /// Wildcard pattern string.
    pub value: String,
    /// Whether to perform case-insensitive matching (default `false`).
    pub case_insensitive: bool,
    /// Multi-term rewrite mode (default [`RewriteMode::ConstantScore`]).
    pub rewrite: RewriteMode,
    /// Maximum determinized DFA states (default `10_000`).
    pub max_determinized_states: usize,
    /// Query boost multiplier (default `1.0`).
    pub boost: f32,
}

impl WildcardQuery {
    /// Convenience constructor with OpenSearch defaults.
    #[must_use]
    pub fn new(field: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            value: value.into(),
            case_insensitive: false,
            rewrite: RewriteMode::ConstantScore,
            max_determinized_states: DEFAULT_MAX_DETERMINIZED_STATES,
            boost: 1.0,
        }
    }
}

/// `regexp` query using Lucene `RegExp` syntax compiled to a bounded DFA.
#[derive(Debug, Clone, PartialEq)]
pub struct RegexpQuery {
    /// Target field name.
    pub field: String,
    /// Lucene regular expression pattern (anchored full-term match).
    pub value: String,
    /// Enabled Lucene `RegExp` syntax extensions (default [`RegexpFlags::ALL`]).
    pub flags: RegexpFlags,
    /// Whether to perform case-insensitive matching (default `false`).
    pub case_insensitive: bool,
    /// Maximum determinized DFA states (default `10_000`).
    pub max_determinized_states: usize,
    /// Multi-term rewrite mode (default [`RewriteMode::ConstantScore`]).
    pub rewrite: RewriteMode,
    /// Query boost multiplier (default `1.0`).
    pub boost: f32,
}

impl RegexpQuery {
    /// Convenience constructor with OpenSearch defaults.
    #[must_use]
    pub fn new(field: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            value: value.into(),
            flags: RegexpFlags::ALL,
            case_insensitive: false,
            max_determinized_states: DEFAULT_MAX_DETERMINIZED_STATES,
            rewrite: RewriteMode::ConstantScore,
            boost: 1.0,
        }
    }
}

/// Options of the fuzzy terms that a text query builds.
#[derive(Debug, Clone, PartialEq)]
pub struct FuzzyOptions {
    /// Maximum allowed edit distance.
    pub fuzziness: Fuzziness,
    /// Number of leading characters that must match exactly (default `0`).
    pub prefix_length: usize,
    /// Maximum number of expanded matching terms (default `50`).
    pub max_expansions: usize,
    /// Whether adjacent character transpositions count as 1 edit (default `true`).
    pub transpositions: bool,
    /// Rewrite mode; by default the best `max_expansions` terms with blended frequencies.
    pub rewrite: Option<RewriteMode>,
}

impl FuzzyOptions {
    /// Builds the fuzzy query of one analyzed term.
    #[must_use]
    pub fn term(&self, field: &str, term: &str) -> FuzzyQuery {
        FuzzyQuery {
            field: field.to_owned(),
            value: term.to_owned(),
            fuzziness: self.fuzziness,
            prefix_length: self.prefix_length,
            max_expansions: self.max_expansions,
            transpositions: self.transpositions,
            rewrite: self
                .rewrite
                .unwrap_or(RewriteMode::TopTermsBlendedFreqs(self.max_expansions)),
            boost: 1.0,
        }
    }
}

/// `fuzzy` query using bounded Levenshtein / Damerau-Levenshtein edit distance.
#[derive(Debug, Clone, PartialEq)]
pub struct FuzzyQuery {
    /// Target field name.
    pub field: String,
    /// Search term value.
    pub value: String,
    /// Maximum allowed edit distance (default `AUTO:3,6`).
    pub fuzziness: Fuzziness,
    /// Number of leading characters that must match exactly (default `0`).
    pub prefix_length: usize,
    /// Maximum number of expanded matching terms (default `50`).
    pub max_expansions: usize,
    /// Whether adjacent character transpositions count as 1 edit (default `true`).
    pub transpositions: bool,
    /// Multi-term rewrite mode (default [`RewriteMode::TopTermsBlendedFreqs`] matching OpenSearch 3.10.1).
    pub rewrite: RewriteMode,
    /// Query boost multiplier (default `1.0`).
    pub boost: f32,
}

impl FuzzyQuery {
    /// Convenience constructor with OpenSearch defaults.
    #[must_use]
    pub fn new(field: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            value: value.into(),
            fuzziness: Fuzziness::default(),
            prefix_length: 0,
            max_expansions: DEFAULT_FUZZY_MAX_EXPANSIONS,
            transpositions: true,
            rewrite: RewriteMode::TopTermsBlendedFreqs(DEFAULT_FUZZY_MAX_EXPANSIONS),
            boost: 1.0,
        }
    }
}

/// Bitmask of enabled operators in OpenSearch `simple_query_string.flags`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SimpleQueryStringFlags(u16);

impl SimpleQueryStringFlags {
    /// Disable all operators (every character is treated as literal text).
    pub const NONE: Self = Self(0);
    /// Enable `+` as AND operator.
    pub const AND: Self = Self(1 << 0);
    /// Enable `|` as OR operator.
    pub const OR: Self = Self(1 << 1);
    /// Enable `-` as NOT operator.
    pub const NOT: Self = Self(1 << 2);
    /// Enable trailing `*` as prefix operator.
    pub const PREFIX: Self = Self(1 << 3);
    /// Enable `"..."` as phrase operator.
    pub const PHRASE: Self = Self(1 << 4);
    /// Enable `(` `)` as grouping precedence operators.
    pub const PRECEDENCE: Self = Self(1 << 5);
    /// Enable `\` as escape operator.
    pub const ESCAPE: Self = Self(1 << 6);
    /// Enable whitespace as term delimiter.
    pub const WHITESPACE: Self = Self(1 << 7);
    /// Enable `~N` on single terms as fuzzy edit distance operator.
    pub const FUZZY: Self = Self(1 << 8);
    /// Enable `~N` on phrases as near/slop operator.
    pub const NEAR: Self = Self(1 << 9);
    /// Alias for [`Self::NEAR`] matching OpenSearch `SLOP` flag.
    pub const SLOP: Self = Self(1 << 10);
    /// Enable all operators.
    pub const ALL: Self = Self(
        Self::AND.0
            | Self::OR.0
            | Self::NOT.0
            | Self::PREFIX.0
            | Self::PHRASE.0
            | Self::PRECEDENCE.0
            | Self::ESCAPE.0
            | Self::WHITESPACE.0
            | Self::FUZZY.0
            | Self::NEAR.0
            | Self::SLOP.0,
    );

    /// Returns the raw bit representation.
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// Constructs flags from raw bits, truncating unknown bits.
    #[must_use]
    pub const fn from_bits_truncate(bits: u16) -> Self {
        Self(bits & Self::ALL.0)
    }

    /// Returns `true` if all bits in `other` are set in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns the union of `self` and `other`.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` if either [`Self::NEAR`] or [`Self::SLOP`] is enabled.
    #[must_use]
    pub const fn has_slop(self) -> bool {
        (self.0 & (Self::NEAR.0 | Self::SLOP.0)) != 0
    }
}

impl Default for SimpleQueryStringFlags {
    fn default() -> Self {
        Self::ALL
    }
}

/// OpenSearch 3.10.1 `query_string` DSL query node.
#[derive(Debug, Clone, PartialEq)]
pub struct QueryStringQuery {
    /// Raw Lucene query string expression.
    pub query: String,
    /// Optional default field when no field prefix is given.
    pub default_field: Option<String>,
    /// Candidate fields with optional `^boost` and `*`/`?` wildcards.
    pub fields: Vec<String>,
    /// Default boolean operator between clauses (default `OR`).
    pub default_operator: MatchOperator,
    /// Multi-field combination mode (default `BestFields`).
    pub query_type: MultiMatchType,
    /// Tie-breaker used for `dis_max` combinations (default `0.0`).
    pub tie_breaker: f32,
    /// Optional analyzer override.
    pub analyzer: Option<String>,
    /// Whether leading `*`/`?` wildcards are allowed (default `true`).
    pub allow_leading_wildcard: bool,
    /// Whether wildcard terms are analyzed/lowercased (default `false`).
    pub analyze_wildcard: bool,
    /// Whether synonym graph tokens auto-generate phrase queries (default `true`).
    pub auto_generate_synonyms_phrase_query: bool,
    /// Query boost multiplier (default `1.0`).
    pub boost: f32,
    /// Whether position increments are honored (default `true`).
    pub enable_position_increments: bool,
    /// Default fuzziness for `~` terms (default `AUTO`).
    pub fuzziness: Fuzziness,
    /// Maximum fuzzy term expansions (default `50`).
    pub fuzzy_max_expansions: usize,
    /// Prefix length for fuzzy terms (default `0`).
    pub fuzzy_prefix_length: usize,
    /// Whether fuzzy transpositions count as 1 edit (default `true`).
    pub fuzzy_transpositions: bool,
    /// Whether format/type conversion errors are ignored; by default only when all fields are
    /// searched.
    pub lenient: Option<bool>,
    /// Whether wildcard, prefix, regexp and fuzzy terms may run; `false` while
    /// `search.allow_expensive_queries` is `false`.
    pub allow_expensive: bool,
    /// Maximum determinized DFA states for wildcard/regexp terms (default `10_000`).
    pub max_determinized_states: usize,
    /// Optional `minimum_should_match` constraint.
    pub minimum_should_match: Option<MinimumShouldMatch>,
    /// Default phrase slop (default `0`).
    pub phrase_slop: u32,
    /// Optional analyzer override used only for quoted phrases.
    pub quote_analyzer: Option<String>,
    /// Optional field suffix appended for quoted phrases (e.g. `.exact`).
    pub quote_field_suffix: Option<String>,
    /// Multi-term rewrite mode (default `ConstantScore`).
    pub rewrite: RewriteMode,
    /// Rewrite mode of fuzzy terms; by default the best terms with blended frequencies.
    pub fuzzy_rewrite: Option<RewriteMode>,
    /// Optional ISO/IANA time zone hint for date ranges.
    pub time_zone: Option<String>,
    /// `boost` mapping parameters of the fields, applied to the term clauses made for them.
    pub mapping_boosts: Vec<(String, f32)>,
    /// Optional query name tag (`_name`).
    pub name: Option<String>,
}

/// Whether a field list stands for all fields: it is empty or has the match-all pattern.
pub(crate) fn names_all_fields(fields: &[String]) -> bool {
    fields.is_empty()
        || fields
            .iter()
            .any(|field| field.split('^').next() == Some("*"))
}

impl QueryStringQuery {
    /// Whether clauses whose text is no value of their field match nothing instead of failing.
    #[must_use]
    pub fn is_lenient(&self) -> bool {
        self.lenient.unwrap_or_else(|| match &self.default_field {
            Some(field) => field == "*",
            None => names_all_fields(&self.fields),
        })
    }

    /// Creates a new `query_string` query with OpenSearch 3.10.1 defaults.
    #[must_use]
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            default_field: None,
            fields: Vec::new(),
            default_operator: MatchOperator::Or,
            query_type: MultiMatchType::BestFields,
            tie_breaker: 0.0,
            analyzer: None,
            allow_leading_wildcard: true,
            analyze_wildcard: false,
            auto_generate_synonyms_phrase_query: true,
            boost: 1.0,
            enable_position_increments: true,
            fuzziness: Fuzziness::default(),
            fuzzy_max_expansions: DEFAULT_FUZZY_MAX_EXPANSIONS,
            fuzzy_prefix_length: 0,
            fuzzy_transpositions: true,
            lenient: None,
            allow_expensive: true,
            max_determinized_states: DEFAULT_MAX_DETERMINIZED_STATES,
            minimum_should_match: None,
            phrase_slop: 0,
            quote_analyzer: None,
            quote_field_suffix: None,
            rewrite: RewriteMode::ConstantScore,
            fuzzy_rewrite: None,
            time_zone: None,
            mapping_boosts: Vec::new(),
            name: None,
        }
    }

    /// Structural canonical equality normalizing `-0.0` to `+0.0`.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.query == other.query
            && self.default_field == other.default_field
            && self.fields == other.fields
            && self.default_operator == other.default_operator
            && self.query_type == other.query_type
            && canonical_f32_bits(self.tie_breaker) == canonical_f32_bits(other.tie_breaker)
            && self.analyzer == other.analyzer
            && self.allow_leading_wildcard == other.allow_leading_wildcard
            && self.analyze_wildcard == other.analyze_wildcard
            && self.auto_generate_synonyms_phrase_query == other.auto_generate_synonyms_phrase_query
            && canonical_f32_bits(self.boost) == canonical_f32_bits(other.boost)
            && self.enable_position_increments == other.enable_position_increments
            && self.fuzziness == other.fuzziness
            && self.fuzzy_max_expansions == other.fuzzy_max_expansions
            && self.fuzzy_prefix_length == other.fuzzy_prefix_length
            && self.fuzzy_transpositions == other.fuzzy_transpositions
            && self.lenient == other.lenient
            && self.allow_expensive == other.allow_expensive
            && self.max_determinized_states == other.max_determinized_states
            && self.minimum_should_match == other.minimum_should_match
            && self.phrase_slop == other.phrase_slop
            && self.quote_analyzer == other.quote_analyzer
            && self.quote_field_suffix == other.quote_field_suffix
            && self.fuzzy_rewrite == other.fuzzy_rewrite
            && self.rewrite == other.rewrite
            && self.time_zone == other.time_zone
            && self.name == other.name
    }
}

/// OpenSearch 3.10.1 error-tolerant `simple_query_string` DSL query node.
#[derive(Debug, Clone, PartialEq)]
pub struct SimpleQueryStringQuery {
    /// Raw query string (never causes syntax errors).
    pub query: String,
    /// Candidate fields with optional `^boost` and `*`/`?` wildcards.
    pub fields: Vec<String>,
    /// Default boolean operator between terms (default `OR`).
    pub default_operator: MatchOperator,
    /// Optional analyzer override.
    pub analyzer: Option<String>,
    /// Whether wildcard/prefix terms are analyzed/lowercased (default `false`).
    pub analyze_wildcard: bool,
    /// Whether synonym graph tokens auto-generate phrase queries (default `true`).
    pub auto_generate_synonyms_phrase_query: bool,
    /// Enabled operator flags (default `ALL`).
    pub flags: SimpleQueryStringFlags,
    /// Maximum fuzzy term expansions (default `50`).
    pub fuzzy_max_expansions: usize,
    /// Prefix length for fuzzy terms (default `0`).
    pub fuzzy_prefix_length: usize,
    /// Whether fuzzy transpositions count as 1 edit (default `true`).
    pub fuzzy_transpositions: bool,
    /// Whether format/type conversion errors are ignored; by default only when all fields are
    /// searched.
    pub lenient: Option<bool>,
    /// Optional `minimum_should_match` constraint.
    pub minimum_should_match: Option<MinimumShouldMatch>,
    /// Optional field suffix appended for quoted phrases (e.g. `.exact`).
    pub quote_field_suffix: Option<String>,
    /// Query boost multiplier (default `1.0`).
    pub boost: f32,
    /// `boost` mapping parameters of the fields, applied to the term clauses made for them.
    pub mapping_boosts: Vec<(String, f32)>,
    /// Optional query name tag (`_name`).
    pub name: Option<String>,
    /// `false` while `search.allow_expensive_queries` is `false`.
    pub allow_expensive: bool,
}

impl SimpleQueryStringQuery {
    /// Whether clauses whose text is no value of their field match nothing instead of failing.
    #[must_use]
    pub fn is_lenient(&self) -> bool {
        self.lenient
            .unwrap_or_else(|| names_all_fields(&self.fields))
    }

    /// Creates a new `simple_query_string` query with OpenSearch 3.10.1 defaults.
    #[must_use]
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            fields: Vec::new(),
            default_operator: MatchOperator::Or,
            analyzer: None,
            analyze_wildcard: false,
            auto_generate_synonyms_phrase_query: true,
            flags: SimpleQueryStringFlags::ALL,
            fuzzy_max_expansions: DEFAULT_FUZZY_MAX_EXPANSIONS,
            fuzzy_prefix_length: 0,
            fuzzy_transpositions: true,
            lenient: None,
            minimum_should_match: None,
            quote_field_suffix: None,
            boost: 1.0,
            mapping_boosts: Vec::new(),
            name: None,
            allow_expensive: true,
        }
    }

    /// Structural canonical equality normalizing `-0.0` to `+0.0`.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.query == other.query
            && self.fields == other.fields
            && self.default_operator == other.default_operator
            && self.analyzer == other.analyzer
            && self.analyze_wildcard == other.analyze_wildcard
            && self.auto_generate_synonyms_phrase_query == other.auto_generate_synonyms_phrase_query
            && self.flags == other.flags
            && self.fuzzy_max_expansions == other.fuzzy_max_expansions
            && self.fuzzy_prefix_length == other.fuzzy_prefix_length
            && self.fuzzy_transpositions == other.fuzzy_transpositions
            && self.lenient == other.lenient
            && self.minimum_should_match == other.minimum_should_match
            && self.quote_field_suffix == other.quote_field_suffix
            && canonical_f32_bits(self.boost) == canonical_f32_bits(other.boost)
            && self.name == other.name
            && self.allow_expensive == other.allow_expensive
    }
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

/// Top-level `intervals` query AST node (`{"intervals": {"<field>": { ... }}}`).
#[derive(Debug, Clone, PartialEq)]
pub struct IntervalsQuery {
    /// Target field name (may be overridden per leaf rule via `use_field`).
    pub field: String,
    /// Root interval rule tree.
    pub rule: IntervalRule,
    /// Query boost multiplier (default `1.0`).
    pub boost: f32,
}

impl IntervalsQuery {
    /// Structural canonical equality normalizing `-0.0` to `+0.0`.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.field == other.field
            && self.rule.canonical_eq(&other.rule)
            && canonical_f32_bits(self.boost) == canonical_f32_bits(other.boost)
    }
}

/// Recursive interval rule node inside an [`IntervalsQuery`].
#[derive(Debug, Clone, PartialEq)]
pub enum IntervalRule {
    /// Analyzed `match` interval source.
    Match(IntervalMatchRule),
    /// Lexicographical `prefix` interval source.
    Prefix(IntervalPrefixRule),
    /// Bounded-DFA `wildcard` interval source.
    Wildcard(IntervalWildcardRule),
    /// Bounded edit-distance `fuzzy` interval source.
    Fuzzy(IntervalFuzzyRule),
    /// Lucene regular expression `regexp` interval source.
    Regexp(IntervalRegexpRule),
    /// Conjunction (`all_of`) combinator over child interval rules.
    AllOf(IntervalAllOfRule),
    /// Disjunction (`any_of`) combinator over child interval rules.
    AnyOf(IntervalAnyOfRule),
}

impl IntervalRule {
    /// Structural canonical equality.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Match(a), Self::Match(b)) => a.canonical_eq(b),
            (Self::Prefix(a), Self::Prefix(b)) => a == b,
            (Self::Wildcard(a), Self::Wildcard(b)) => a == b,
            (Self::Fuzzy(a), Self::Fuzzy(b)) => a == b,
            (Self::Regexp(a), Self::Regexp(b)) => a == b,
            (Self::AllOf(a), Self::AllOf(b)) => a.canonical_eq(b),
            (Self::AnyOf(a), Self::AnyOf(b)) => a.canonical_eq(b),
            _ => false,
        }
    }
}

/// `match` leaf rule inside an `intervals` query.
#[derive(Debug, Clone, PartialEq)]
pub struct IntervalMatchRule {
    /// Text to analyze into term positions.
    pub query: String,
    /// Maximum allowed gaps between adjacent terms (`-1` = unbounded, default `-1`).
    pub max_gaps: i32,
    /// Whether terms must appear in query order (default `false`).
    pub ordered: bool,
    /// Unordered, but matched intervals may not overlap (`mode: unordered_no_overlap`).
    pub no_overlap: bool,
    /// Optional analyzer override.
    pub analyzer: Option<String>,
    /// Optional field override for this rule.
    pub use_field: Option<String>,
    /// Optional relational filter applied to matched intervals.
    pub filter: Option<Box<IntervalFilter>>,
}

impl IntervalMatchRule {
    /// Creates a new `match` interval rule with OpenSearch defaults.
    #[must_use]
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            max_gaps: -1,
            ordered: false,
            no_overlap: false,
            analyzer: None,
            use_field: None,
            filter: None,
        }
    }

    /// Structural canonical equality.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.query == other.query
            && self.max_gaps == other.max_gaps
            && self.ordered == other.ordered
            && self.no_overlap == other.no_overlap
            && self.analyzer == other.analyzer
            && self.use_field == other.use_field
            && opt_filter_canonical_eq(&self.filter, &other.filter)
    }
}

/// `prefix` leaf rule inside an `intervals` query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntervalPrefixRule {
    /// Prefix to expand against the field's term dictionary.
    pub prefix: String,
    /// Optional analyzer override.
    pub analyzer: Option<String>,
    /// Optional field override for this rule.
    pub use_field: Option<String>,
}

/// `wildcard` leaf rule inside an `intervals` query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntervalWildcardRule {
    /// Wildcard pattern (`*`, `?`, `\`) compiled with `automaton.rs`.
    pub pattern: String,
    /// Optional analyzer override.
    pub analyzer: Option<String>,
    /// Optional field override for this rule.
    pub use_field: Option<String>,
}

/// `regexp` leaf rule inside an `intervals` query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntervalRegexpRule {
    /// Lucene regular expression matched against whole terms.
    pub pattern: String,
    /// Enabled regexp syntax flags.
    pub flags: RegexpFlags,
    /// ASCII case-insensitive matching.
    pub case_insensitive: bool,
    /// Optional field override for this rule.
    pub use_field: Option<String>,
    /// Optional cap on the expanded terms.
    pub max_expansions: Option<usize>,
}

/// `fuzzy` leaf rule inside an `intervals` query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntervalFuzzyRule {
    /// Target term for fuzzy expansion.
    pub term: String,
    /// Fixed leading characters that must match exactly (default `0`).
    pub prefix_length: usize,
    /// Whether adjacent character transpositions count as 1 edit (default `true`).
    pub transpositions: bool,
    /// Fuzziness edit distance specification (default `AUTO:3,6`).
    pub fuzziness: Fuzziness,
    /// Optional analyzer override.
    pub analyzer: Option<String>,
    /// Optional field override for this rule.
    pub use_field: Option<String>,
}

impl IntervalFuzzyRule {
    /// Creates a new `fuzzy` interval rule with OpenSearch defaults.
    #[must_use]
    pub fn new(term: impl Into<String>) -> Self {
        Self {
            term: term.into(),
            prefix_length: 0,
            transpositions: true,
            fuzziness: Fuzziness::default(),
            analyzer: None,
            use_field: None,
        }
    }
}

/// `all_of` conjunction combinator inside an `intervals` query.
#[derive(Debug, Clone, PartialEq)]
pub struct IntervalAllOfRule {
    /// Child interval rules that must all match.
    pub intervals: Vec<IntervalRule>,
    /// Maximum allowed gaps (`-1` = unbounded, default `-1`).
    pub max_gaps: i32,
    /// Whether child intervals must occur strictly in listed order (default `false`).
    pub ordered: bool,
    /// Unordered, but child intervals may not overlap (`mode: unordered_no_overlap`).
    pub no_overlap: bool,
    /// Optional relational filter applied to matched intervals.
    pub filter: Option<Box<IntervalFilter>>,
}

impl IntervalAllOfRule {
    /// Structural canonical equality.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.max_gaps == other.max_gaps
            && self.ordered == other.ordered
            && self.no_overlap == other.no_overlap
            && self.intervals.len() == other.intervals.len()
            && self
                .intervals
                .iter()
                .zip(&other.intervals)
                .all(|(a, b)| a.canonical_eq(b))
            && opt_filter_canonical_eq(&self.filter, &other.filter)
    }
}

/// `any_of` disjunction combinator inside an `intervals` query.
#[derive(Debug, Clone, PartialEq)]
pub struct IntervalAnyOfRule {
    /// Child interval rules where any match qualifies.
    pub intervals: Vec<IntervalRule>,
    /// Optional relational filter applied to matched intervals.
    pub filter: Option<Box<IntervalFilter>>,
}

impl IntervalAnyOfRule {
    /// Structural canonical equality.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.intervals.len() == other.intervals.len()
            && self
                .intervals
                .iter()
                .zip(&other.intervals)
                .all(|(a, b)| a.canonical_eq(b))
            && opt_filter_canonical_eq(&self.filter, &other.filter)
    }
}

/// All 8 Lucene 10 relational interval filters.
#[derive(Debug, Clone, PartialEq)]
pub enum IntervalFilter {
    /// Keeps candidate intervals that start strictly after a filter interval ends.
    After(IntervalRule),
    /// Keeps candidate intervals that end strictly before a filter interval starts.
    Before(IntervalRule),
    /// Keeps candidate intervals completely contained inside a filter interval.
    ContainedBy(IntervalRule),
    /// Keeps candidate intervals that completely contain a filter interval.
    Containing(IntervalRule),
    /// Keeps candidate intervals NOT contained inside any filter interval.
    NotContainedBy(IntervalRule),
    /// Keeps candidate intervals that do NOT contain any filter interval.
    NotContaining(IntervalRule),
    /// Keeps candidate intervals that overlap at least one filter interval.
    Overlapping(IntervalRule),
    /// Keeps candidate intervals that do NOT overlap any filter interval.
    NotOverlapping(IntervalRule),
    /// Keeps candidate intervals for which the script returns `true`; the script reads
    /// `interval.start`, `interval.end` and `interval.gaps`.
    Script(crate::script_exec::ScriptSpec),
}

impl IntervalFilter {
    /// Structural canonical equality.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::After(a), Self::After(b))
            | (Self::Before(a), Self::Before(b))
            | (Self::ContainedBy(a), Self::ContainedBy(b))
            | (Self::Containing(a), Self::Containing(b))
            | (Self::NotContainedBy(a), Self::NotContainedBy(b))
            | (Self::NotContaining(a), Self::NotContaining(b))
            | (Self::Overlapping(a), Self::Overlapping(b))
            | (Self::NotOverlapping(a), Self::NotOverlapping(b)) => a.canonical_eq(b),
            (Self::Script(a), Self::Script(b)) => a == b,
            _ => false,
        }
    }

    /// Returns a reference to the inner filter rule (none for a script filter).
    #[must_use]
    pub const fn rule(&self) -> Option<&IntervalRule> {
        match self {
            Self::After(r)
            | Self::Before(r)
            | Self::ContainedBy(r)
            | Self::Containing(r)
            | Self::NotContainedBy(r)
            | Self::NotContaining(r)
            | Self::Overlapping(r)
            | Self::NotOverlapping(r) => Some(r),
            Self::Script(_) => None,
        }
    }

    /// Returns a mutable reference to the inner filter rule (none for a script filter).
    pub const fn rule_mut(&mut self) -> Option<&mut IntervalRule> {
        match self {
            Self::After(r)
            | Self::Before(r)
            | Self::ContainedBy(r)
            | Self::Containing(r)
            | Self::NotContainedBy(r)
            | Self::NotContaining(r)
            | Self::Overlapping(r)
            | Self::NotOverlapping(r) => Some(r),
            Self::Script(_) => None,
        }
    }
}

fn opt_filter_canonical_eq(
    a: &Option<Box<IntervalFilter>>,
    b: &Option<Box<IntervalFilter>>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => x.canonical_eq(y),
        _ => false,
    }
}

// ============================================================================
// specialized queries
// ============================================================================

/// One `like`/`unlike` source for a `more_like_this` query: raw text or a document reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MoreLikeThisLike {
    /// Inline example text analyzed against every target field.
    Text(String),
    /// Reference to an existing document whose stored `_source` supplies the example text.
    Doc(MltDocRef),
    /// Document given inline (`{"doc": {...}}`): its JSON supplies the example text.
    Artificial(String),
    /// A document reference that the node already looked up: `source` is its JSON, `None` when it
    /// does not exist (or its version differs). Its id still counts as an excluded document.
    Fetched {
        /// Document `_id`.
        id: String,
        /// Stored `_source` of the document.
        source: Option<String>,
    },
}

/// Reference to an existing document for `more_like_this` (`{"_index": "...", "_id": "..."}`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MltDocRef {
    /// Optional target index name (accepted for OpenSearch compatibility).
    pub index: Option<String>,
    /// Document `_id`.
    pub id: String,
    /// `routing` of the reference: the document is found only when it leads to the shard of
    /// the document.
    pub routing: Option<String>,
    /// Version the document must have for the item to count.
    pub version: Option<i64>,
}

/// `more_like_this` query configuration. Rewritten into an optimized [`BoolQuery`] over selected
/// TF-IDF terms at execution-planning time.
#[derive(Debug, Clone, PartialEq)]
pub struct MoreLikeThisQuery {
    /// Analyzed fields supplying candidate terms.
    pub fields: Vec<String>,
    /// Example texts or document references used to select terms.
    pub like: Vec<MoreLikeThisLike>,
    /// Example texts or document references excluded via `must_not`.
    pub unlike: Vec<MoreLikeThisLike>,
    /// Minimum term frequency inside the `like` sources (default `1`).
    pub min_term_freq: u32,
    /// Maximum number of selected query terms (default `25`).
    pub max_query_terms: u32,
    /// Minimum document frequency across the shard (default `5`).
    pub min_doc_freq: u32,
    /// Maximum document frequency across the shard (default `u32::MAX`).
    pub max_doc_freq: u32,
    /// Minimum word length in characters (`0` = unlimited).
    pub min_word_length: u32,
    /// Maximum word length in characters (`0` = unlimited).
    pub max_word_length: u32,
    /// Tokens excluded from term selection.
    pub stop_words: Vec<String>,
    /// Minimum number of selected terms a result document must match.
    pub minimum_should_match: Option<MinimumShouldMatch>,
    /// Multiplier applied to each selected term's TF-IDF boost (default `1.0`).
    pub boost_terms: f32,
    /// Whether input documents referenced by `like` may appear in results (default `false`).
    pub include: bool,
    /// Optional analyzer override (defaults to the target field analyzer).
    pub analyzer: Option<String>,
    /// Outer query boost multiplier (default `1.0`).
    pub boost: f32,
    /// How the index places documents in shards, set for an index with several shards.
    pub shards: Option<quorix_common::ShardMath>,
}

impl Default for MoreLikeThisQuery {
    fn default() -> Self {
        Self {
            fields: Vec::new(),
            like: Vec::new(),
            unlike: Vec::new(),
            min_term_freq: 1,
            max_query_terms: 25,
            min_doc_freq: 5,
            max_doc_freq: u32::MAX,
            min_word_length: 0,
            max_word_length: 0,
            stop_words: Vec::new(),
            minimum_should_match: None,
            boost_terms: 0.0,
            include: false,
            analyzer: None,
            boost: 1.0,
            shards: None,
        }
    }
}

impl MoreLikeThisQuery {
    /// Structural canonical equality.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.fields == other.fields
            && self.like == other.like
            && self.unlike == other.unlike
            && self.min_term_freq == other.min_term_freq
            && self.max_query_terms == other.max_query_terms
            && self.min_doc_freq == other.min_doc_freq
            && self.max_doc_freq == other.max_doc_freq
            && self.min_word_length == other.min_word_length
            && self.max_word_length == other.max_word_length
            && self.stop_words == other.stop_words
            && self.minimum_should_match == other.minimum_should_match
            && self.boost_terms.to_bits() == other.boost_terms.to_bits()
            && self.include == other.include
            && self.analyzer == other.analyzer
            && self.boost.to_bits() == other.boost.to_bits()
    }
}

/// Document reference inside a `pinned` query's `docs` array.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PinnedDocRef {
    /// Optional target index name (accepted for OpenSearch compatibility).
    pub index: Option<String>,
    /// Document `_id`.
    pub id: String,
}

/// `pinned` query combining pinned document IDs with an organic query.
#[derive(Debug, Clone, PartialEq)]
pub struct PinnedQuery {
    /// Document IDs from the `ids` parameter, in exact input order.
    pub ids: Vec<String>,
    /// Document references from the `docs` parameter, in exact input order.
    pub docs: Vec<PinnedDocRef>,
    /// Organic query supplying all remaining matches and their scores.
    pub organic: Box<Query>,
    /// Outer query boost multiplier (default `1.0`).
    pub boost: f32,
}

impl Default for PinnedQuery {
    fn default() -> Self {
        Self {
            ids: Vec::new(),
            docs: Vec::new(),
            organic: Box::new(Query::match_all()),
            boost: 1.0,
        }
    }
}

impl PinnedQuery {
    /// Returns pinned document IDs in exact input order (`ids` followed by `docs`).
    #[must_use]
    pub fn pinned_ids(&self) -> Vec<&str> {
        self.ids
            .iter()
            .map(String::as_str)
            .chain(self.docs.iter().map(|d| d.id.as_str()))
            .collect()
    }

    /// Structural canonical equality.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.ids == other.ids
            && self.docs == other.docs
            && self.boost.to_bits() == other.boost.to_bits()
            && self.organic.canonical_eq(&other.organic)
    }
}

/// Origin value for a `distance_feature` query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DistanceOrigin {
    /// Numeric origin in field units.
    Number(f64),
    /// Date origin as Unix epoch milliseconds.
    DateMillis(i64),
    /// Geographic origin point.
    GeoPoint(GeoPoint),
}

impl DistanceOrigin {
    /// Structural canonical equality.
    #[must_use]
    pub fn canonical_eq(self, other: Self) -> bool {
        match (self, other) {
            (Self::Number(a), Self::Number(b)) => canonical_f64_bits(a) == canonical_f64_bits(b),
            (Self::DateMillis(a), Self::DateMillis(b)) => a == b,
            (Self::GeoPoint(a), Self::GeoPoint(b)) => a.canonical_eq(b),
            _ => false,
        }
    }
}

/// `distance_feature` reciprocal-decay scoring query.
#[derive(Debug, Clone, PartialEq)]
pub struct DistanceFeatureQuery {
    /// Target numeric, date, or `geo_point` field.
    pub field: String,
    /// Pivot distance where the score equals `boost / 2` (must be `> 0`).
    pub pivot: f64,
    /// Origin point/value from which distance is measured.
    pub origin: DistanceOrigin,
    /// Score multiplier at distance zero (default `1.0`).
    pub boost: f32,
}

impl DistanceFeatureQuery {
    /// Structural canonical equality.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.field == other.field
            && canonical_f64_bits(self.pivot) == canonical_f64_bits(other.pivot)
            && self.origin.canonical_eq(other.origin)
            && self.boost.to_bits() == other.boost.to_bits()
    }
}

/// Scoring curve for `rank_feature` / `rank_features` queries.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum RankFeatureFunction {
    /// `S / (S + pivot)`.
    Saturation {
        /// Pivot value (`> 0`).
        pivot: f64,
    },
    /// Saturation whose pivot was not given: resolved from the indexed values of the feature
    /// (average stored value over the shard) before scoring.
    #[default]
    SaturationAuto,
    /// `ln(scaling_factor + S)`.
    Log {
        /// Scaling factor (`> 0`).
        scaling_factor: f64,
    },
    /// `S^e / (S^e + pivot^e)`.
    Sigmoid {
        /// Pivot value (`> 0`).
        pivot: f64,
        /// Exponent (`> 0`).
        exponent: f64,
    },
    /// `S`.
    Linear,
}

impl RankFeatureFunction {
    /// Structural canonical equality.
    #[must_use]
    pub fn canonical_eq(self, other: Self) -> bool {
        match (self, other) {
            (Self::Saturation { pivot: a }, Self::Saturation { pivot: b }) => {
                canonical_f64_bits(a) == canonical_f64_bits(b)
            }
            (Self::Log { scaling_factor: a }, Self::Log { scaling_factor: b }) => {
                canonical_f64_bits(a) == canonical_f64_bits(b)
            }
            (
                Self::Sigmoid {
                    pivot: ap,
                    exponent: ae,
                },
                Self::Sigmoid {
                    pivot: bp,
                    exponent: be,
                },
            ) => {
                canonical_f64_bits(ap) == canonical_f64_bits(bp)
                    && canonical_f64_bits(ae) == canonical_f64_bits(be)
            }
            (Self::SaturationAuto, Self::SaturationAuto) | (Self::Linear, Self::Linear) => true,
            _ => false,
        }
    }
}

/// `rank_feature` query over a dense positive numeric feature field.
#[derive(Debug, Clone, PartialEq)]
pub struct RankFeatureQuery {
    /// Target `rank_feature` field name.
    pub field: String,
    /// Scoring curve (default [`RankFeatureFunction::SaturationAuto`]).
    pub function: RankFeatureFunction,
    /// Query boost multiplier (default `1.0`).
    pub boost: f32,
}

impl RankFeatureQuery {
    /// Structural canonical equality.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.field == other.field
            && self.function.canonical_eq(other.function)
            && self.boost.to_bits() == other.boost.to_bits()
    }
}

/// `rank_features` query over a sparse feature field.
#[derive(Debug, Clone, PartialEq)]
pub struct RankFeaturesQuery {
    /// Base `rank_features` field or dotted `field.feature` path.
    pub field: String,
    /// Optional explicit sparse feature name when `field` names the base field.
    pub feature: Option<String>,
    /// Scoring curve (default [`RankFeatureFunction::SaturationAuto`]).
    pub function: RankFeatureFunction,
    /// Query boost multiplier (default `1.0`).
    pub boost: f32,
}

impl RankFeaturesQuery {
    /// Structural canonical equality.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.field == other.field
            && self.feature == other.feature
            && self.function.canonical_eq(other.function)
            && self.boost.to_bits() == other.boost.to_bits()
    }
}

/// Optional method tuning parameters for OpenSearch 3.10.1 `neural_sparse` queries.
#[derive(Debug, Clone, PartialEq)]
pub struct NeuralSparseMethodParams {
    /// Optional cap on the number of top-weighted query tokens retained (`top_n`).
    pub top_n: Option<usize>,
    /// Optional heap factor scaling pruning aggressiveness (default `1.0`).
    pub heap_factor: Option<f32>,
}

impl NeuralSparseMethodParams {
    /// Structural canonical equality.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.top_n == other.top_n
            && self.heap_factor.map(f32::to_bits) == other.heap_factor.map(f32::to_bits)
    }
}

/// OpenSearch 3.10.1 `neural_sparse` query over a `sparse_vector` / `rank_features` field.
#[derive(Debug, Clone, PartialEq)]
pub struct NeuralSparseQuery {
    /// Target `sparse_vector` or `rank_features` field name.
    pub field: String,
    /// Explicit query `(token, positive_weight)` vector (empty when using `model_id` / `analyzer` + `query_text`).
    pub query_tokens: Vec<(String, f32)>,
    /// `true` when `query_tokens` was explicitly supplied in the request (even if `{}`).
    pub query_tokens_present: bool,
    /// Optional `quorix-ml` model identifier for server-side sparse encoding.
    pub model_id: Option<String>,
    /// Optional analyzer name used to tokenize and weight `query_text` (defaults to `bert-uncased`
    /// when neither `model_id` nor `query_tokens` is specified).
    pub analyzer: Option<String>,
    /// Optional raw query text passed to the sparse encoder or analyzer.
    pub query_text: Option<String>,
    /// Optional per-token score cap / pruning threshold (`max_token_score`).
    pub max_token_score: Option<f32>,
    /// Optional OpenSearch `method_parameters` (`top_n`, `heap_factor`).
    pub method_parameters: Option<NeuralSparseMethodParams>,
    /// Query boost multiplier (default `1.0`).
    pub boost: f32,
    /// Optional query clause name (`_name`).
    pub name: Option<String>,
}

impl Default for NeuralSparseQuery {
    fn default() -> Self {
        Self {
            field: String::new(),
            query_tokens: Vec::new(),
            query_tokens_present: false,
            model_id: None,
            analyzer: None,
            query_text: None,
            max_token_score: None,
            method_parameters: None,
            boost: 1.0,
            name: None,
        }
    }
}

impl NeuralSparseQuery {
    /// Structural canonical equality.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        let tokens_eq = self.query_tokens.len() == other.query_tokens.len()
            && self
                .query_tokens
                .iter()
                .zip(other.query_tokens.iter())
                .all(|((ta, wa), (tb, wb))| ta == tb && wa.to_bits() == wb.to_bits());
        let mp_eq = match (&self.method_parameters, &other.method_parameters) {
            (Some(a), Some(b)) => a.canonical_eq(b),
            (None, None) => true,
            _ => false,
        };
        self.field == other.field
            && tokens_eq
            && self.query_tokens_present == other.query_tokens_present
            && self.model_id == other.model_id
            && self.analyzer == other.analyzer
            && self.query_text == other.query_text
            && self.max_token_score.map(f32::to_bits) == other.max_token_score.map(f32::to_bits)
            && mp_eq
            && self.boost.to_bits() == other.boost.to_bits()
            && self.name == other.name
    }

    /// Serializes this query to an OpenSearch 3.10.1 compatible JSON string without DOM allocation.
    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut out = String::with_capacity(128);
        out.push_str(r#"{"neural_sparse":{""#);
        push_json_escaped(&mut out, &self.field);
        out.push_str(r#"": {"#);
        let mut first = true;
        let mut sep = |s: &mut String| {
            if !first {
                s.push(',');
            }
            first = false;
        };
        if self.query_tokens_present || !self.query_tokens.is_empty() {
            sep(&mut out);
            out.push_str(r#""query_tokens":{"#);
            for (i, (tok, w)) in self.query_tokens.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push('"');
                push_json_escaped(&mut out, tok);
                out.push_str(r#"":"#);
                out.push_str(&format!("{w}"));
            }
            out.push('}');
        }
        if let Some(ref model_id) = self.model_id {
            sep(&mut out);
            out.push_str(r#""model_id":""#);
            push_json_escaped(&mut out, model_id);
            out.push('"');
        }
        if let Some(ref analyzer) = self.analyzer {
            sep(&mut out);
            out.push_str(r#""analyzer":""#);
            push_json_escaped(&mut out, analyzer);
            out.push('"');
        }
        if let Some(ref query_text) = self.query_text {
            sep(&mut out);
            out.push_str(r#""query_text":""#);
            push_json_escaped(&mut out, query_text);
            out.push('"');
        }
        if let Some(mts) = self.max_token_score {
            sep(&mut out);
            out.push_str(&format!(r#""max_token_score":{mts}"#));
        }
        if let Some(ref mp) = self.method_parameters {
            sep(&mut out);
            out.push_str(r#""method_parameters":{"#);
            let mut mp_first = true;
            if let Some(top_n) = mp.top_n {
                out.push_str(&format!(r#""top_n":{top_n}"#));
                mp_first = false;
            }
            if let Some(hf) = mp.heap_factor {
                if !mp_first {
                    out.push(',');
                }
                out.push_str(&format!(r#""heap_factor":{hf}"#));
            }
            out.push('}');
        }
        if (self.boost - 1.0).abs() > f32::EPSILON {
            sep(&mut out);
            out.push_str(&format!(r#""boost":{}"#, self.boost));
        }
        if let Some(ref name) = self.name {
            sep(&mut out);
            out.push_str(r#""_name":""#);
            push_json_escaped(&mut out, name);
            out.push('"');
        }
        out.push_str("}}}");
        out
    }
}

fn push_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str(r#"\""#),
            '\\' => out.push_str(r#"\\"#),
            '\n' => out.push_str(r#"\n"#),
            '\r' => out.push_str(r#"\r"#),
            '\t' => out.push_str(r#"\t"#),
            c if c.is_control() => out.push_str(&format!(r"\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
}

// ============================================================================
// joining queries
// ============================================================================

/// Score aggregation mode shared by `nested` and `has_child` queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NestedScoreMode {
    /// Average of matching child scores (default for `nested`).
    #[default]
    Avg,
    /// Sum of matching child scores.
    Sum,
    /// Minimum matching child score.
    Min,
    /// Maximum matching child score.
    Max,
    /// Ignore child scores (parent/child score `0.0`).
    None,
}

impl NestedScoreMode {
    /// Parses the OpenSearch `avg|sum|min|max|none` score mode string.
    #[must_use]
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s {
            "avg" => Some(Self::Avg),
            "sum" => Some(Self::Sum),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "none" => Some(Self::None),
            _ => None,
        }
    }

    /// Returns the canonical lowercase score mode name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Avg => "avg",
            Self::Sum => "sum",
            Self::Min => "min",
            Self::Max => "max",
            Self::None => "none",
        }
    }
}

/// OpenSearch `inner_hits` configuration for joining queries.
///
/// Name, window and `ignore_unmapped` are read here; the remaining options (sort, `_source`,
/// `fields`, `highlight`, ...) are kept as the verbatim object text and interpreted with the
/// search body parser of the layer that returns the hits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InnerHitsSpec {
    /// Optional inner-hits group name (defaults to nested path / relation type).
    pub name: Option<String>,
    /// Offset of the first inner hit (`from`, default `0`).
    pub from: usize,
    /// Maximum number of inner hits returned (default `3`).
    pub size: usize,
    /// `ignore_unmapped` of the `inner_hits` object itself.
    pub ignore_unmapped: bool,
    /// The `inner_hits` object as written in the request.
    pub body: String,
}

impl Default for InnerHitsSpec {
    fn default() -> Self {
        Self {
            name: None,
            from: 0,
            size: 3,
            ignore_unmapped: false,
            body: "{}".to_owned(),
        }
    }
}

/// `nested` query over a Block-Join nested object path.
#[derive(Debug, Clone, PartialEq)]
pub struct NestedQuery {
    /// Nested object path (e.g. `"comments"` or `"a.b"`).
    pub path: String,
    /// Inner query evaluated against nested child documents.
    pub query: Box<Query>,
    /// How matching child scores are aggregated into the parent score.
    pub score_mode: NestedScoreMode,
    /// Treat an unmapped nested path as matching zero documents instead of erroring.
    pub ignore_unmapped: bool,
    /// Optional `inner_hits` configuration returning matching child docs per parent hit.
    pub inner_hits: Option<InnerHitsSpec>,
    /// Outer query boost multiplier (default `1.0`).
    pub boost: f32,
}

impl NestedQuery {
    /// Creates a nested query with OpenSearch defaults.
    #[must_use]
    pub fn new(path: impl Into<String>, query: Query) -> Self {
        Self {
            path: path.into(),
            query: Box::new(query),
            score_mode: NestedScoreMode::Avg,
            ignore_unmapped: false,
            inner_hits: None,
            boost: 1.0,
        }
    }

    /// Structural canonical equality.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.path == other.path
            && self.score_mode == other.score_mode
            && self.ignore_unmapped == other.ignore_unmapped
            && self.inner_hits == other.inner_hits
            && self.boost.to_bits() == other.boost.to_bits()
            && self.query.canonical_eq(&other.query)
    }
}

/// `has_child` join query selecting parent documents with matching children.
#[derive(Debug, Clone, PartialEq)]
pub struct HasChildQuery {
    /// Child relation name.
    pub type_name: String,
    /// Inner query evaluated against child documents.
    pub query: Box<Query>,
    /// How matching child scores are aggregated into the parent score.
    pub score_mode: NestedScoreMode,
    /// Inclusive lower bound on matching children (default `0`).
    pub min_children: u32,
    /// Optional inclusive upper bound on matching children.
    pub max_children: Option<u32>,
    /// Treat an unmapped child type as matching zero documents instead of erroring.
    pub ignore_unmapped: bool,
    /// Optional `inner_hits` configuration returning matching child docs per parent hit.
    pub inner_hits: Option<InnerHitsSpec>,
    /// Outer query boost multiplier (default `1.0`).
    pub boost: f32,
    /// The matches of the query over all segments of the index, set when the plan is prepared.
    pub resolved: Option<std::sync::Arc<ResolvedJoin>>,
}

/// The documents a joining query matches, by segment, found over all segments of an index.
#[derive(Debug, Default, PartialEq)]
pub struct ResolvedJoin {
    /// Matching documents of each segment with their score, in document order: the parents for
    /// `has_child`, the children for `has_parent`.
    pub per_segment: std::collections::HashMap<(u64, quorix_common::SegmentUlid), Vec<(u32, f32)>>,
}

impl HasChildQuery {
    /// Creates a `has_child` query with OpenSearch defaults (`score_mode = none`).
    #[must_use]
    pub fn new(type_name: impl Into<String>, query: Query) -> Self {
        Self {
            type_name: type_name.into(),
            query: Box::new(query),
            score_mode: NestedScoreMode::None,
            min_children: 0,
            max_children: None,
            ignore_unmapped: false,
            inner_hits: None,
            boost: 1.0,
            resolved: None,
        }
    }

    /// Structural canonical equality.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.type_name == other.type_name
            && self.score_mode == other.score_mode
            && self.min_children == other.min_children
            && self.max_children == other.max_children
            && self.ignore_unmapped == other.ignore_unmapped
            && self.inner_hits == other.inner_hits
            && self.boost.to_bits() == other.boost.to_bits()
            && self.query.canonical_eq(&other.query)
    }
}

/// `has_parent` join query selecting child documents with matching parents.
#[derive(Debug, Clone, PartialEq)]
pub struct HasParentQuery {
    /// Parent relation name.
    pub parent_type: String,
    /// Inner query evaluated against parent documents.
    pub query: Box<Query>,
    /// Whether to aggregate the parent relevance score into the child score.
    pub score: bool,
    /// Treat an unmapped parent type as matching zero documents instead of erroring.
    pub ignore_unmapped: bool,
    /// Optional `inner_hits` configuration returning matching parent docs per child hit.
    pub inner_hits: Option<InnerHitsSpec>,
    /// Outer query boost multiplier (default `1.0`).
    pub boost: f32,
    /// The matches of the query over all segments of the index, set when the plan is prepared.
    pub resolved: Option<std::sync::Arc<ResolvedJoin>>,
}

impl HasParentQuery {
    /// Creates a `has_parent` query with OpenSearch defaults (`score = false`).
    #[must_use]
    pub fn new(parent_type: impl Into<String>, query: Query) -> Self {
        Self {
            parent_type: parent_type.into(),
            query: Box::new(query),
            score: false,
            ignore_unmapped: false,
            inner_hits: None,
            boost: 1.0,
            resolved: None,
        }
    }

    /// Structural canonical equality.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.parent_type == other.parent_type
            && self.score == other.score
            && self.ignore_unmapped == other.ignore_unmapped
            && self.inner_hits == other.inner_hits
            && self.boost.to_bits() == other.boost.to_bits()
            && self.query.canonical_eq(&other.query)
    }
}

/// `parent_id` join query selecting children joined to a specific parent document.
#[derive(Debug, Clone, PartialEq)]
pub struct ParentIdQuery {
    /// Child relation name.
    pub type_name: String,
    /// Parent document `_id`.
    pub id: String,
    /// Treat an unmapped type as matching zero documents instead of erroring.
    pub ignore_unmapped: bool,
    /// Outer query boost multiplier (default `1.0`).
    pub boost: f32,
}

impl ParentIdQuery {
    /// Creates a `parent_id` query with default boost `1.0`.
    #[must_use]
    pub fn new(type_name: impl Into<String>, id: impl Into<String>) -> Self {
        Self {
            type_name: type_name.into(),
            id: id.into(),
            ignore_unmapped: false,
            boost: 1.0,
        }
    }

    /// Structural canonical equality.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        self.type_name == other.type_name
            && self.id == other.id
            && self.ignore_unmapped == other.ignore_unmapped
            && self.boost.to_bits() == other.boost.to_bits()
    }
}

/// OpenSearch 3.10.1 `knn` vector similarity query.
#[derive(Debug, Clone, PartialEq)]
pub struct KnnQuery {
    /// Target `knn_vector` field name.
    pub field: String,
    /// Query embedding vector (non-empty, finite `f32` coordinates).
    pub vector: Vec<f32>,
    /// Requested top-`k` nearest neighbors (`None` for radial-only queries).
    pub k: Option<usize>,
    /// Minimum similarity score threshold (mutually exclusive with `max_distance`).
    pub min_score: Option<f32>,
    /// Maximum metric distance threshold (mutually exclusive with `min_score`).
    pub max_distance: Option<f32>,
    /// Optional pre-filter Query DSL sub-tree evaluated before k-NN candidate selection.
    pub filter: Option<Box<Query>>,
    /// Optional HNSW/ACORN-1 `method_parameters.ef_search` override.
    pub ef_search: Option<usize>,
    pub rescore: Option<bool>,
    /// Optional Stage-2 `rescore.oversample_factor` multiplier (`None` when omitted or disabled).
    pub oversample_factor: Option<f32>,
    /// When `true` inside a `nested` query, return all matching sibling child vectors of each
    /// winning parent with their scores instead of only the single best child per parent.
    pub expand_nested_docs: bool,
    /// Outer query boost multiplier (default `1.0`).
    pub boost: f32,
}

impl KnnQuery {
    /// Creates a top-`k` `knn` query with default boost `1.0`.
    #[must_use]
    pub fn new(field: impl Into<String>, vector: Vec<f32>, k: usize) -> Self {
        Self {
            field: field.into(),
            vector,
            k: Some(k),
            min_score: None,
            max_distance: None,
            filter: None,
            ef_search: None,
            rescore: None,
            oversample_factor: None,
            expand_nested_docs: false,
            boost: 1.0,
        }
    }

    /// Structural canonical equality (`-0.0` normalized to `+0.0` for floats).
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        fn norm_bits(v: f32) -> u32 {
            if v == 0.0 { 0 } else { v.to_bits() }
        }
        self.field == other.field
            && self.k == other.k
            && self.min_score.map(norm_bits) == other.min_score.map(norm_bits)
            && self.max_distance.map(norm_bits) == other.max_distance.map(norm_bits)
            && self.ef_search == other.ef_search
            && self.rescore == other.rescore
            && self.oversample_factor.map(norm_bits) == other.oversample_factor.map(norm_bits)
            && self.expand_nested_docs == other.expand_nested_docs
            && norm_bits(self.boost) == norm_bits(other.boost)
            && self.vector.len() == other.vector.len()
            && self
                .vector
                .iter()
                .zip(&other.vector)
                .all(|(&a, &b)| norm_bits(a) == norm_bits(b))
            && match (&self.filter, &other.filter) {
                (None, None) => true,
                (Some(a), Some(b)) => a.canonical_eq(b),
                _ => false,
            }
    }
}

/// Per-segment winning hits held by [`KnnResolvedQuery`], sorted ascending by `doc_id`.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentKnnHits {
    /// Segment-local winning document IDs in strictly ascending order.
    pub doc_ids: Box<[u32]>,
    /// Pre-boost similarity scores parallel to `doc_ids`.
    pub scores: Box<[f32]>,
}

/// Metadata retained only when `explain: true` so a non-matching document can explain why it
/// missed the shard's top-`k` winners.
#[derive(Debug, Clone, PartialEq)]
pub struct KnnExplainMeta {
    /// Original unrewritten `knn` query (with its filter already rewritten if it contained k-NN).
    pub origin: KnnQuery,
    /// Minimum score among the collected top-`k` winners (`None` when empty or radial-only).
    pub min_top_k_score: Option<f32>,
}

/// Internal shard-rewritten form of a [`KnnQuery`] holding the shard-wide winning documents and
/// pre-boost scores per segment (Lucene `DocAndScoreQuery` equivalent).
#[derive(Debug, Clone)]
pub struct KnnResolvedQuery {
    /// Target `knn_vector` field name.
    pub field: String,
    /// Outer boost multiplier (default `1.0`).
    pub boost: f32,
    /// Requested top-`k` (`None` for radial-only queries).
    pub k: Option<usize>,
    /// Per-segment hits parallel to `segment_ulids`.
    pub per_segment: Box<[SegmentKnnHits]>,
    /// Snapshot guard: expected `SegmentUlid` per shard-local segment position.
    pub segment_ulids: Box<[quorix_common::SegmentUlid]>,
    /// Optional explain metadata (populated only when `keep_explain_meta` is `true`).
    pub explain_meta: Option<Box<KnnExplainMeta>>,
    /// Request circuit-breaker reservation covering this query's retained hit slices; dropped
    /// automatically when the last `Arc<KnnResolvedQuery>` is released.
    pub mem_reservation: Option<std::sync::Arc<quorix_common::MemoryReservation>>,
}

impl PartialEq for KnnResolvedQuery {
    fn eq(&self, other: &Self) -> bool {
        self.field == other.field
            && self.boost == other.boost
            && self.k == other.k
            && self.segment_ulids == other.segment_ulids
            && self.per_segment == other.per_segment
            && self.explain_meta == other.explain_meta
    }
}

impl KnnResolvedQuery {
    /// Returns the total winning documents across all segments.
    #[must_use]
    pub fn total_winners(&self) -> usize {
        self.per_segment.iter().map(|s| s.doc_ids.len()).sum()
    }

    /// Resolves the segment slot for `segment_ulid` once (for caching in `ResolvedSegmentPlan`).
    #[must_use]
    pub fn segment_slot(&self, segment_ulid: quorix_common::SegmentUlid) -> Option<usize> {
        self.segment_ulids.iter().position(|&u| u == segment_ulid)
    }

    /// O(1) lookup by pre-resolved segment slot.
    #[inline]
    #[must_use]
    pub fn hits_at_slot(&self, slot: usize) -> &SegmentKnnHits {
        &self.per_segment[slot]
    }

    /// Looks up winning hits for `segment_ulid`, failing closed if the segment does not belong
    /// to the pinned shard snapshot that created this rewrite.
    pub fn hits_for_segment(
        &self,
        segment_ulid: quorix_common::SegmentUlid,
    ) -> quorix_common::QuorixResult<&SegmentKnnHits> {
        let idx = self.segment_slot(segment_ulid).ok_or_else(|| {
            quorix_common::QuorixError::Internal {
                reason: format!(
                    "resolved knn query evaluated against unexpected segment {segment_ulid}"
                ),
                caused_by: None,
            }
        })?;
        Ok(&self.per_segment[idx])
    }

    /// Structural equality normalizing `-0.0` to `+0.0`.
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        fn norm_bits(v: f32) -> u32 {
            if v == 0.0 { 0 } else { v.to_bits() }
        }
        self.field == other.field
            && norm_bits(self.boost) == norm_bits(other.boost)
            && self.k == other.k
            && self.segment_ulids == other.segment_ulids
            && self.per_segment.len() == other.per_segment.len()
            && self
                .per_segment
                .iter()
                .zip(&other.per_segment)
                .all(|(a, b)| {
                    a.doc_ids == b.doc_ids
                        && a.scores.len() == b.scores.len()
                        && a.scores
                            .iter()
                            .zip(&b.scores)
                            .all(|(&x, &y)| norm_bits(x) == norm_bits(y))
                })
    }
}

/// Optional method tuning parameters for OpenSearch 3.10.1 `knn` / `neural` queries.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KnnMethodParameters {
    /// Optional HNSW / ACORN-1 `ef_search` beam width override.
    pub ef_search: Option<usize>,
    /// Optional IVF `nprobes` cluster probe count override.
    pub nprobes: Option<usize>,
    /// Optional nested-document expansion toggle.
    pub expand_nested_docs: Option<bool>,
}

/// OpenSearch 3.10.1 `neural` query over a `knn_vector` field.
///
/// Rewritten recursively into [`Query::Knn`] using an `EmbeddingProvider` before shard
/// execution.
#[derive(Debug, Clone, PartialEq)]
pub struct NeuralQuery {
    /// Target `knn_vector` field name.
    pub field: String,
    /// Query text to embed via the provider (at least one of `query_text` or `query_image`).
    pub query_text: Option<String>,
    /// Base64 image payload or image token to embed via the provider.
    pub query_image: Option<String>,
    /// Optional model identifier passed to the `EmbeddingProvider`.
    pub model_id: Option<String>,
    /// Requested top-`k` nearest neighbors (mutually exclusive with `min_score` / `max_distance`).
    pub k: Option<usize>,
    /// Minimum similarity score threshold (mutually exclusive with `k` / `max_distance`).
    pub min_score: Option<f32>,
    /// Maximum metric distance threshold (mutually exclusive with `k` / `min_score`).
    pub max_distance: Option<f32>,
    /// Optional pre-filter Query DSL sub-tree evaluated before k-NN candidate selection.
    pub filter: Option<Box<Query>>,
    /// Optional typed method tuning parameters (`ef_search`, `nprobes`, `expand_nested_docs`).
    pub method_parameters: Option<KnnMethodParameters>,
    /// Outer query boost multiplier (default `1.0`).
    pub boost: f32,
    /// Optional named-query label (`_name`).
    pub name: Option<String>,
}

impl NeuralQuery {
    /// Creates a top-`k` text `neural` query with default boost `1.0`.
    #[must_use]
    pub fn from_text(field: impl Into<String>, query_text: impl Into<String>, k: usize) -> Self {
        Self {
            field: field.into(),
            query_text: Some(query_text.into()),
            query_image: None,
            model_id: None,
            k: Some(k),
            min_score: None,
            max_distance: None,
            filter: None,
            method_parameters: None,
            boost: 1.0,
            name: None,
        }
    }

    /// Structural canonical equality (`-0.0` normalized to `+0.0` for floats).
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        fn norm_bits(v: f32) -> u32 {
            if v == 0.0 { 0 } else { v.to_bits() }
        }
        self.field == other.field
            && self.query_text == other.query_text
            && self.query_image == other.query_image
            && self.model_id == other.model_id
            && self.k == other.k
            && self.min_score.map(norm_bits) == other.min_score.map(norm_bits)
            && self.max_distance.map(norm_bits) == other.max_distance.map(norm_bits)
            && self.method_parameters == other.method_parameters
            && norm_bits(self.boost) == norm_bits(other.boost)
            && self.name == other.name
            && match (&self.filter, &other.filter) {
                (None, None) => true,
                (Some(a), Some(b)) => a.canonical_eq(b),
                _ => false,
            }
    }
}

/// Minimum number of sub-queries allowed in a `hybrid` query (OpenSearch 3.10).
pub const HYBRID_MIN_QUERIES: usize = 1;

/// Maximum number of sub-queries allowed in a `hybrid` query (OpenSearch 3.10).
pub const HYBRID_MAX_QUERIES: usize = 5;

/// OpenSearch 3.10.1 native `hybrid` query.
///
/// Combines between 1 and 5 independent sub-queries whose results are normalized and fused by
/// `quorix-query::hybrid` (`RRF`, `Min-Max`, `L2`, `Z-Score`). Nested `hybrid` queries are
/// rejected.
#[derive(Debug, Clone, PartialEq)]
pub struct HybridQuery {
    /// Sub-queries to execute independently and fuse (`1..=5`, no nested `hybrid`).
    pub queries: Vec<Query>,
    /// Optional per-sub-query fetch depth before fusion (`>= 1` when specified).
    pub pagination_depth: Option<usize>,
    /// Optional shared filter pushed down to every sub-query (lexical and k-NN).
    pub filter: Option<Box<Query>>,
    /// Outer boost multiplier applied to final fused scores (default `1.0`).
    pub boost: f32,
    /// Optional named-query label (`_name`).
    pub name: Option<String>,
}

impl HybridQuery {
    /// Creates a `hybrid` query with default boost `1.0` and no filter/pagination override.
    #[must_use]
    pub fn new(queries: Vec<Query>) -> Self {
        Self {
            queries,
            pagination_depth: None,
            filter: None,
            boost: 1.0,
            name: None,
        }
    }

    /// Validates OpenSearch 3.10 `hybrid` query invariants.
    pub fn validate(&self) -> quorix_common::QuorixResult<()> {
        if self.queries.len() < HYBRID_MIN_QUERIES || self.queries.len() > HYBRID_MAX_QUERIES {
            return Err(quorix_common::QuorixError::IllegalArgument {
                reason: format!(
                    "[hybrid] query requires between {HYBRID_MIN_QUERIES} and {HYBRID_MAX_QUERIES} \
                     sub-queries, got [{}]",
                    self.queries.len()
                ),
            });
        }
        if let Some(depth) = self.pagination_depth
            && depth == 0
        {
            return Err(quorix_common::QuorixError::IllegalArgument {
                reason: "[hybrid] query [pagination_depth] must be >= 1".to_owned(),
            });
        }
        if !self.boost.is_finite() || self.boost < 0.0 {
            return Err(quorix_common::QuorixError::IllegalArgument {
                reason: format!(
                    "[hybrid] query [boost] must be finite and >= 0.0, got [{}]",
                    self.boost
                ),
            });
        }
        for q in &self.queries {
            if contains_hybrid(q) {
                return Err(quorix_common::QuorixError::IllegalArgument {
                    reason: "[hybrid] query cannot contain nested [hybrid] queries".to_owned(),
                });
            }
        }
        if let Some(filter) = self.filter.as_deref()
            && contains_hybrid(filter)
        {
            return Err(quorix_common::QuorixError::IllegalArgument {
                reason: "[hybrid] query [filter] cannot contain nested [hybrid] queries".to_owned(),
            });
        }
        Ok(())
    }

    /// Structural canonical equality (`-0.0` normalized to `+0.0` for floats).
    #[must_use]
    pub fn canonical_eq(&self, other: &Self) -> bool {
        fn norm_bits(v: f32) -> u32 {
            if v == 0.0 { 0 } else { v.to_bits() }
        }
        self.pagination_depth == other.pagination_depth
            && self.name == other.name
            && norm_bits(self.boost) == norm_bits(other.boost)
            && slice_canonical_eq(&self.queries, &other.queries)
            && match (&self.filter, &other.filter) {
                (None, None) => true,
                (Some(a), Some(b)) => a.canonical_eq(b),
                _ => false,
            }
    }
}

/// Returns `true` if `query` is or recursively contains a [`Query::Hybrid`] node.
#[must_use]
pub fn contains_hybrid(query: &Query) -> bool {
    match query {
        Query::Hybrid(_) => true,
        Query::Bool(b) => {
            b.must.iter().any(contains_hybrid)
                || b.filter.iter().any(contains_hybrid)
                || b.should.iter().any(contains_hybrid)
                || b.must_not.iter().any(contains_hybrid)
        }
        Query::ConstantScore(cs) => contains_hybrid(&cs.filter),
        Query::Boosting(b) => contains_hybrid(&b.positive) || contains_hybrid(&b.negative),
        Query::DisMax(dm) => dm.queries.iter().any(contains_hybrid),
        Query::FunctionScore(fs) => {
            contains_hybrid(&fs.query)
                || fs
                    .functions
                    .iter()
                    .any(|f| f.filter.as_ref().is_some_and(contains_hybrid))
        }
        Query::Pinned(p) => contains_hybrid(&p.organic),
        Query::Nested(n) => contains_hybrid(&n.query),
        Query::HasChild(hc) => contains_hybrid(&hc.query),
        Query::HasParent(hp) => contains_hybrid(&hp.query),
        Query::Knn(k) => k.filter.as_deref().is_some_and(contains_hybrid),
        Query::KnnResolved(_) => false,
        Query::Neural(n) => n.filter.as_deref().is_some_and(contains_hybrid),
        Query::ScriptScore(ss) => contains_hybrid(&ss.query),
        Query::Sltr(q) => q
            .model
            .features
            .iter()
            .filter_map(|f| f.query.as_ref())
            .any(contains_hybrid),
        _ => false,
    }
}

/// OpenSearch `script` boolean filter query.
#[derive(Debug, Clone, PartialEq)]
pub struct ScriptQuery {
    /// Painless script returning a boolean.
    pub script: crate::script_exec::ScriptSpec,
    /// Query boost multiplier (default `1.0`).
    pub boost: f32,
}

impl ScriptQuery {
    /// Constructs a `script` filter query with default boost `1.0`.
    #[must_use]
    pub fn new(script: crate::script_exec::ScriptSpec) -> Self {
        Self { script, boost: 1.0 }
    }
}

/// OpenSearch `script_score` query wrapping an inner query with a Painless scoring script.
#[derive(Debug, Clone, PartialEq)]
pub struct ScriptScoreQuery {
    /// Inner query producing candidate documents and base `_score`.
    pub query: Box<Query>,
    /// Painless script returning a non-negative numeric score.
    pub script: crate::script_exec::ScriptSpec,
    /// Optional minimum score threshold (documents below are excluded).
    pub min_score: Option<f32>,
    /// Query boost multiplier (default `1.0`).
    pub boost: f32,
}

impl ScriptScoreQuery {
    /// Constructs a `script_score` query with default boost `1.0` and no `min_score`.
    #[must_use]
    pub fn new(query: Query, script: crate::script_exec::ScriptSpec) -> Self {
        Self {
            query: Box::new(query),
            script,
            min_score: None,
            boost: 1.0,
        }
    }
}
