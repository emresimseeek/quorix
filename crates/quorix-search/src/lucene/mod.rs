//! The Lucene query that OpenSearch runs for a parsed query: its text (`Query.toString()`) and
//! its rewritten form.
//!
//! `_validate/query?explain=true` prints the text, and the explanation of a score follows the
//! rewritten tree.

mod build;
mod rewrite;
mod text;

use quorix_common::{IndexMapping, SecurityContext};
use quorix_index::SegmentReader;
use quorix_query::dsl::SpanQuery;
use quorix_query::sltr::SltrQuery;
use quorix_query::{
    AnalyzerRegistry, BoostingQuery, CombinedFieldsQuery, DistanceFeatureQuery, FunctionScoreQuery,
    HasChildQuery, HasParentQuery, IntervalsQuery, NestedQuery, Query, RankFeatureFunction,
    ScriptScoreQuery, TermsSetQuery,
};

pub use build::Fields;
pub(crate) use build::without_root_filter;
pub(crate) use text::{distance_numbers, double, feature_function_text, float, script_text};

/// The text that `_validate/query?explain=true` shows for `query`, as it is before a search
/// rewrites it.
#[must_use]
pub fn query_text(
    query: &Query,
    mapping: &IndexMapping,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> String {
    let (query, nested) = without_root_filter(query);
    let tree = Fields {
        mapping: Some(mapping),
        segment: None,
        segments,
        plan: None,
        sec,
        analyzers,
    }
    .build(query);
    let nested = nested && tree.might_match_nested();
    tree.without_nested(nested).text()
}

/// How a clause of a boolean query takes part in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Occur {
    /// `+`
    Must,
    /// `#`
    Filter,
    /// No sign
    Should,
    /// `-`
    MustNot,
}

/// A query whose documents all get the same score.
#[derive(Debug, Clone)]
pub struct ConstantLeaf {
    /// Runs the clause; its boost is 1.
    pub query: Query,
    /// Text of the query.
    pub text: String,
    /// Text after the rewrite, when it differs.
    pub rewritten: Option<String>,
    /// Text of the part that OpenSearch explains, when it is not the whole query.
    pub shown: Option<String>,
    /// Text of the approximation that a query without parents runs as.
    pub approximate: Option<String>,
    /// Whether nested documents can match too.
    pub nested: bool,
}

impl ConstantLeaf {
    /// A leaf whose text stays the same.
    pub(crate) const fn new(query: Query, text: String) -> Self {
        Self {
            query,
            text,
            rewritten: None,
            shown: None,
            approximate: None,
            nested: true,
        }
    }
}

/// A phrase: the terms of every position.
#[derive(Debug, Clone)]
pub struct Phrase {
    /// Searched field.
    pub field: String,
    /// Relative position and terms.
    pub positions: Vec<(u32, Vec<String>)>,
    /// Allowed distance.
    pub slop: u32,
    /// The last term is a prefix, which stands for at most that many terms.
    pub prefix: Option<usize>,
    /// Runs the phrase.
    pub query: Query,
}

/// One node of a Lucene query tree.
#[derive(Debug, Clone)]
pub enum Node {
    /// `BooleanQuery`
    Bool {
        /// Clauses in the order of the request.
        clauses: Vec<(Occur, Node)>,
        /// Optional clauses that have to match.
        required: usize,
    },
    /// `DisjunctionMaxQuery`
    DisMax {
        /// The disjuncts.
        queries: Vec<Node>,
        /// Share of the scores that are not the highest.
        tie_breaker: f32,
    },
    /// `ConstantScoreQuery`
    Constant(Box<Node>),
    /// `BoostQuery`
    Boost(Box<Node>, f32),
    /// `MatchAllDocsQuery`, and whether it brings an approximation along.
    All(bool),
    /// `MatchNoDocsQuery` with its reason
    Nothing(String),
    /// A query without matches that no rewrite takes away, with its reason
    Never(String),
    /// The filter for documents that are not nested ones.
    NotNested,
    /// `TermQuery` with BM25 score; the frequency replaces the one of the term.
    Term {
        /// Searched field.
        field: String,
        /// Term of the dictionary.
        term: String,
        /// Text of the term, when it is not the term itself.
        shown: Option<String>,
        /// Document frequency that the query brings.
        doc_freq: Option<u64>,
        /// Whether it can match nested documents.
        nested: bool,
    },
    /// `BlendedTermQuery`: one term in several fields.
    Blended {
        /// The term in each field.
        terms: Vec<(String, String, f32)>,
        /// What it is rewritten to.
        rewritten: Box<Node>,
    },
    /// `SynonymQuery`
    Synonym {
        /// Searched field.
        field: String,
        /// Sorted terms.
        terms: Vec<String>,
    },
    /// `PhraseQuery` and `MultiPhraseQuery`
    Phrase(Phrase),
    /// A leaf with a constant score.
    Leaf(ConstantLeaf),
    /// `SpanQuery`
    Span {
        /// The whole query.
        query: SpanQuery,
        /// The query with its patterns expanded.
        expanded: SpanQuery,
    },
    /// `IntervalQuery`
    Intervals {
        /// The whole query.
        query: IntervalsQuery,
        /// Text of its source.
        source: String,
    },
    /// One term of a `CombinedFieldQuery`
    Combined {
        /// The whole query.
        query: CombinedFieldsQuery,
        /// The term of this clause.
        term: String,
        /// Fields with their boosts.
        fields: Vec<(String, f32)>,
    },
    /// `FeatureQuery`
    Feature {
        /// Field of the features.
        field: String,
        /// Name of the feature.
        feature: String,
        /// Curve of the score.
        function: RankFeatureFunction,
    },
    /// `LongDistanceFeatureQuery` and its relatives
    Distance {
        /// The whole query.
        query: DistanceFeatureQuery,
        /// Whether the field counts nanoseconds.
        nanos: bool,
    },
    /// `CoveringQuery`
    Covering {
        /// The whole query.
        query: TermsSetQuery,
        /// One query for each term.
        terms: Vec<Node>,
    },
    /// OpenSearch's `FunctionScoreQuery`
    FunctionScore {
        /// The whole query.
        query: FunctionScoreQuery,
        /// The scored query.
        inner: Box<Node>,
        /// The filters of the functions.
        filters: Vec<Option<Node>>,
    },
    /// `ScriptScoreQuery`
    ScriptScore {
        /// The whole query.
        query: ScriptScoreQuery,
        /// The scored query.
        inner: Box<Node>,
    },
    /// Learning-to-rank `sltr` query.
    Sltr {
        /// The whole query with boost reset to `1.0`.
        query: SltrQuery,
        /// One entry per feature: `Some(node)` for active query features, `None` for derived or
        /// inactive features.
        features: Vec<Option<Node>>,
    },
    /// `boosting`
    Boosting {
        /// The whole query.
        query: BoostingQuery,
        /// Query that has to match.
        positive: Box<Node>,
        /// Query that lowers the score.
        negative: Box<Node>,
        /// Text of `negative` before any rewrite.
        negative_text: String,
    },
    /// `ToParentBlockJoinQuery`
    Nested {
        /// The whole query.
        query: NestedQuery,
        /// Query on the nested documents.
        inner: Box<Node>,
    },
    /// `has_child`
    HasChild {
        /// The whole query.
        query: HasChildQuery,
        /// Query on the children.
        inner: Box<Node>,
        /// Name of the join field with the parent relation, and the filter for the children.
        join: (String, String),
    },
    /// `has_parent`
    HasParent {
        /// The whole query.
        query: HasParentQuery,
        /// Query on the parents.
        inner: Box<Node>,
        /// Name of the join field with the parent relation, and the filter for the parents.
        join: (String, String),
    },
    /// A query without a Lucene form here: its own words, its score and the parts below it.
    Other {
        /// Runs the query.
        query: Query,
        /// What the explanation says.
        text: String,
        /// Fields it reads.
        inner: Vec<Node>,
    },
    /// A clause on a field that the user must not see.
    Hidden,
}
