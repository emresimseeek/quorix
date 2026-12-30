//! OpenSearch Query DSL AST and zero-DOM streaming parser.

pub mod ast;
pub mod parser;
pub mod span_ast;

pub(crate) use ast::required_text_clauses;
pub use ast::{
    BoolQuery, BoostMode, BoostingQuery, CombinedFieldsQuery, CommonMinimumShouldMatch,
    CommonTermsQuery, ConstantScoreQuery, DEFAULT_MAX_EXPANSIONS, DecayFunction, DecayKind,
    DisMaxQuery, DistanceFeatureQuery, DistanceOrigin, ExistsQuery, FieldValueFactorFunction,
    FieldValueFactorModifier, FunctionScoreQuery, FuzzyOptions, FuzzyQuery, HYBRID_MAX_QUERIES,
    HYBRID_MIN_QUERIES, HasChildQuery, HasParentQuery, HybridQuery, IdsQuery, InnerHitsSpec,
    IntervalAllOfRule, IntervalAnyOfRule, IntervalFilter, IntervalFuzzyRule, IntervalMatchRule,
    IntervalPrefixRule, IntervalRegexpRule, IntervalRule, IntervalWildcardRule, IntervalsQuery,
    KnnExplainMeta, KnnMethodParameters, KnnQuery, KnnResolvedQuery, MatchAllQuery,
    MatchBoolPrefixQuery, MatchNoneQuery, MatchOperator, MatchPhrasePrefixQuery, MatchPhraseQuery,
    MatchQuery, MinimumShouldMatch, MltDocRef, MoreLikeThisLike, MoreLikeThisQuery, MsmClause,
    MsmSimple, MultiMatchQuery, MultiMatchType, MultiValueMode, NestedQuery, NestedScoreMode,
    NeuralQuery, NeuralSparseMethodParams, NeuralSparseQuery, ParentIdQuery, PinnedDocRef,
    PinnedQuery, PrefixQuery, Query, QueryStringQuery, RandomScoreFunction, RangeBound, RangeQuery,
    RangeRelation, RangeValue, RankFeatureFunction, RankFeatureQuery, RankFeaturesQuery,
    RegexpQuery, ResolvedJoin, ScoreFunction, ScoreFunctionKind, ScoreMode, ScriptQuery,
    ScriptScoreQuery, SegmentKnnHits, ShardSelection, SimpleQueryStringFlags,
    SimpleQueryStringQuery, SliceLayout, SliceQuery, TermQuery, TermValue, TermsLookupQuery,
    TermsQuery, TermsSetQuery, WildcardQuery, ZeroTermsQuery, contains_hybrid,
};
pub use parser::{
    MAX_QUERY_DEPTH, parse_minimum_should_match, parse_query_dsl, parse_query_dsl_bytes,
};
pub use span_ast::{
    SpanContainingQuery, SpanFieldMaskingQuery, SpanFirstQuery, SpanMultiQuery, SpanNearQuery,
    SpanNotQuery, SpanOrQuery, SpanQuery, SpanTermQuery, SpanWithinQuery,
};
