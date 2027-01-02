//! Cost-Based Query Optimizer (CBO).
//!
//! Rewrite passes applied bottom-up to a [`Query`] AST:
//! 1. **Nested `bool` flattening** preserving scoring vs non-scoring filter semantics and
//!    effective boosts.
//! 2. **`match_all` / `match_none` constant folding** across `must`, `filter`, `should`, and
//!    `must_not`.
//! 3. **`filter` / `must_not` clause deduplication** via canonical structural equality.
//! 4. **`must_not` bitset pushdown** (flattening nested pure-disjunction negations and sorting
//!    exclusion clauses lowest-cost first).
//! 5. **Lowest-`doc_freq` leader ordering** for `must` and `filter` conjunctions so the most
//!    selective clause drives 1024-doc window and posting intersection first.

use std::collections::HashMap;

use crate::dsl::{
    BoolQuery, BoostingQuery, ConstantScoreQuery, DisMaxQuery, FunctionScoreQuery, MatchAllQuery,
    MinimumShouldMatch, PinnedQuery, Query, RangeBound, ScoreFunction, TermValue,
};

/// Statistics interface supplying cardinality (`doc_freq`) estimates to the CBO planner.
pub trait QueryCostStats {
    /// Total document count across the searched scope (shard or segment).
    fn max_doc(&self) -> u64;

    /// Estimated document frequency for an exact `term` lookup.
    fn term_doc_freq(&self, _field: &str, _value: &TermValue) -> Option<u64> {
        None
    }

    /// Estimated document frequency for a `prefix` lookup.
    fn prefix_doc_freq(&self, _field: &str, _prefix: &str) -> Option<u64> {
        None
    }

    /// Estimated document frequency for a `range` lookup.
    fn range_doc_freq(
        &self,
        _field: &str,
        _lower: &RangeBound,
        _upper: &RangeBound,
    ) -> Option<u64> {
        None
    }

    /// Estimated document frequency for an `exists` lookup.
    fn exists_doc_freq(&self, _field: &str) -> Option<u64> {
        None
    }

    /// Estimated document frequency for an `ids` lookup with `count` IDs.
    fn ids_doc_freq(&self, count: usize) -> Option<u64> {
        Some((count as u64).min(self.max_doc()))
    }
}

/// Empty [`QueryCostStats`] implementation used when no index statistics are available.
#[derive(Debug, Clone, Copy, Default)]
pub struct EmptyCostStats;

impl QueryCostStats for EmptyCostStats {
    fn max_doc(&self) -> u64 {
        u64::MAX / 4
    }
}

/// In-memory map-backed [`QueryCostStats`] useful for unit tests and pre-collected stats.
#[derive(Debug, Clone, Default)]
pub struct StaticQueryCostStats {
    max_doc: u64,
    term_dfs: HashMap<(String, String), u64>,
    field_dfs: HashMap<String, u64>,
}

impl StaticQueryCostStats {
    /// Creates an empty stats table with `max_doc`.
    #[must_use]
    pub fn new(max_doc: u64) -> Self {
        Self {
            max_doc,
            term_dfs: HashMap::new(),
            field_dfs: HashMap::new(),
        }
    }

    /// Records `doc_freq` for `(field, term)`.
    pub fn insert_term_df(&mut self, field: impl Into<String>, term: impl Into<String>, df: u64) {
        self.term_dfs.insert((field.into(), term.into()), df);
    }

    /// Records `doc_freq` for `field` (used by `exists`).
    pub fn insert_field_df(&mut self, field: impl Into<String>, df: u64) {
        self.field_dfs.insert(field.into(), df);
    }
}

impl QueryCostStats for StaticQueryCostStats {
    fn max_doc(&self) -> u64 {
        self.max_doc
    }

    fn term_doc_freq(&self, field: &str, value: &TermValue) -> Option<u64> {
        let term = value.as_term_string();
        self.term_dfs
            .get(&(field.to_owned(), term.into_owned()))
            .copied()
    }

    fn exists_doc_freq(&self, field: &str) -> Option<u64> {
        self.field_dfs.get(field).copied()
    }
}

/// Estimates the relative traversal cost (roughly expected matching documents) of `query`.
///
/// Lower values are chosen as conjunction leaders so selective clauses prune windows first.
#[must_use]
pub fn estimate_cost(query: &Query, stats: &dyn QueryCostStats) -> u64 {
    let max_doc = stats.max_doc().max(1);
    match query {
        Query::MatchNone(_) => 0,
        Query::MatchAll(_) => max_doc,
        Query::Slice(q) => match &q.shards {
            Some(shards) => {
                let total =
                    (shards.math.routing_num_shards / shards.math.routing_factor.max(1)).max(1);
                max_doc * shards.selected.len() as u64 / u64::from(total)
            }
            None => max_doc / u64::from(q.max.max(1)),
        },
        Query::Ids(q) => stats
            .ids_doc_freq(q.values.len())
            .unwrap_or(q.values.len() as u64),
        Query::Term(q) => stats
            .term_doc_freq(&q.field, &q.value)
            .unwrap_or(max_doc / 2),
        Query::Terms(q) => {
            if q.values.is_empty() {
                return 0;
            }
            let mut total = 0_u64;
            for v in &q.values {
                let df = stats.term_doc_freq(&q.field, v).unwrap_or(max_doc / 4);
                total = total.saturating_add(df);
            }
            total.min(max_doc)
        }
        Query::Prefix(q) => stats
            .prefix_doc_freq(&q.field, &q.value)
            .unwrap_or(max_doc / 2),
        Query::Range(q) => stats
            .range_doc_freq(&q.field, &q.lower, &q.upper)
            .unwrap_or(max_doc / 2),
        Query::Exists(q) => stats.exists_doc_freq(&q.field).unwrap_or(max_doc),
        Query::Match(q) => {
            let trimmed = q.query.trim();
            if trimmed.is_empty() {
                return 0;
            }
            // Use whitespace token estimates when stats are present; fall back conservatively.
            let mut min_df = u64::MAX;
            let mut sum_df = 0_u64;
            for tok in trimmed.split_ascii_whitespace() {
                let tv = TermValue::String(tok.to_ascii_lowercase());
                let df = stats.term_doc_freq(&q.field, &tv).unwrap_or(max_doc / 2);
                min_df = min_df.min(df);
                sum_df = sum_df.saturating_add(df);
            }
            match q.operator {
                crate::dsl::MatchOperator::And => min_df.min(max_doc),
                crate::dsl::MatchOperator::Or => sum_df.min(max_doc),
            }
        }
        Query::Bool(b) => {
            let mut min_required = max_doc;
            let mut has_required = false;
            for c in b.must.iter().chain(b.filter.iter()) {
                has_required = true;
                min_required = min_required.min(estimate_cost(c, stats));
            }
            if has_required {
                return min_required;
            }
            if !b.should.is_empty() {
                let sum = b
                    .should
                    .iter()
                    .fold(0_u64, |acc, c| acc.saturating_add(estimate_cost(c, stats)));
                return sum.min(max_doc);
            }
            max_doc
        }
        Query::ConstantScore(q) => estimate_cost(&q.filter, stats),
        Query::Boosting(q) => estimate_cost(&q.positive, stats),
        Query::DisMax(q) => q
            .queries
            .iter()
            .fold(0_u64, |acc, c| acc.saturating_add(estimate_cost(c, stats)))
            .min(max_doc),
        Query::FunctionScore(q) => estimate_cost(&q.query, stats),
        Query::Script(_) | Query::Sltr(_) => max_doc,
        Query::ScriptScore(q) => estimate_cost(&q.query, stats),
        // Phrase queries require Section 3 position decoding, so assign a higher cost than
        // cheap term/range filters to ensure CBO schedules cheap filters first for two-phase pruning.
        Query::MatchPhrase(q) => {
            let trimmed = q.query.trim();
            if trimmed.is_empty() {
                return 0;
            }
            let mut min_df = u64::MAX;
            for tok in trimmed.split_ascii_whitespace() {
                let tv = TermValue::String(tok.to_ascii_lowercase());
                let df = stats.term_doc_freq(&q.field, &tv).unwrap_or(max_doc / 2);
                min_df = min_df.min(df);
            }
            // Phrase verification overhead penalty: 4x min_df + 1 (always > exact term/range of same df).
            min_df.saturating_mul(4).saturating_add(1)
        }
        Query::MatchPhrasePrefix(q) => {
            let trimmed = q.query.trim();
            if trimmed.is_empty() {
                return 0;
            }
            let mut min_df = max_doc / 2;
            let tokens: Vec<&str> = trimmed.split_ascii_whitespace().collect();
            if tokens.len() > 1 {
                min_df = u64::MAX;
                for tok in &tokens[..tokens.len() - 1] {
                    let tv = TermValue::String(tok.to_ascii_lowercase());
                    let df = stats.term_doc_freq(&q.field, &tv).unwrap_or(max_doc / 2);
                    min_df = min_df.min(df);
                }
            }
            // Prefix expansion + position decoding penalty: 8x + 2.
            min_df.saturating_mul(8).saturating_add(2)
        }
        Query::MatchBoolPrefix(q) => {
            let trimmed = q.query.trim();
            if trimmed.is_empty() {
                return 0;
            }
            let mut sum_df = 0_u64;
            for tok in trimmed.split_ascii_whitespace() {
                let tv = TermValue::String(tok.to_ascii_lowercase());
                let df = stats.term_doc_freq(&q.field, &tv).unwrap_or(max_doc / 2);
                sum_df = sum_df.saturating_add(df);
            }
            sum_df.min(max_doc).saturating_add(1)
        }
        Query::MultiMatch(q) => {
            if q.query.trim().is_empty() {
                return 0;
            }
            let field_factor = q.fields.len().max(1) as u64;
            let base = match q.query_type {
                crate::dsl::MultiMatchType::Phrase | crate::dsl::MultiMatchType::PhrasePrefix => {
                    (max_doc / 2).saturating_mul(4).saturating_add(1)
                }
                _ => max_doc / 2,
            };
            base.saturating_mul(field_factor).min(max_doc)
        }
        Query::CombinedFields(q) => {
            if q.query.trim().is_empty() {
                return 0;
            }
            let field_factor = q.fields.len().max(1) as u64;
            (max_doc / 2).saturating_mul(field_factor).min(max_doc)
        }
        Query::CommonTerms(q) => {
            let trimmed = q.query.trim();
            if trimmed.is_empty() {
                return 0;
            }
            let mut min_df = u64::MAX;
            for tok in trimmed.split_ascii_whitespace() {
                let tv = TermValue::String(tok.to_ascii_lowercase());
                let df = stats.term_doc_freq(&q.field, &tv).unwrap_or(max_doc / 2);
                min_df = min_df.min(df);
            }
            min_df.min(max_doc)
        }
        Query::TermsSet(q) => {
            if q.terms.is_empty() {
                return 0;
            }
            let mut total = 0_u64;
            for term in &q.terms {
                let tv = TermValue::String(term.clone());
                let df = stats.term_doc_freq(&q.field, &tv).unwrap_or(max_doc / 4);
                total = total.saturating_add(df);
            }
            total.min(max_doc).saturating_add(1)
        }
        // Automaton & fuzzy queries scan/intersect the term dictionary, so give them a higher
        // cost than exact `term` / `range` filters to schedule cheap filters first.
        Query::Wildcard(_) | Query::Regexp(_) | Query::Fuzzy(_) => {
            (max_doc / 2).saturating_add(4).min(max_doc)
        }
        Query::QueryString(q) => {
            if q.query.trim().is_empty() {
                0
            } else {
                let field_factor = q.fields.len().max(1) as u64;
                (max_doc / 2).saturating_mul(field_factor).min(max_doc)
            }
        }
        Query::SimpleQueryString(q) => {
            if q.query.trim().is_empty() {
                0
            } else {
                let field_factor = q.fields.len().max(1) as u64;
                (max_doc / 2).saturating_mul(field_factor).min(max_doc)
            }
        }
        // Intervals require Section 3 position decoding, so assign a higher cost than cheap
        // term/range filters to schedule selective filters first for two-phase pruning.
        Query::Intervals(_) => (max_doc / 2).saturating_mul(4).saturating_add(4),
        // Spans decode Section 3 positions and run combinators, so cost scales with the number
        // of leaf clauses (`max_doc / 2` per leaf, +4 per-leaf setup) and is capped at `max_doc`.
        Query::Span(q) => {
            let mut leaves = 0_u64;
            q.for_each_leaf(&mut |_| leaves += 1);
            (max_doc / 2)
                .saturating_mul(leaves.max(1))
                .saturating_add(4 * leaves.max(1))
                .min(max_doc.max(4))
        }
        Query::GeoBoundingBox(_) | Query::GeoGrid(_) => (max_doc / 4).saturating_add(4),
        Query::GeoDistance(_) | Query::GeoPolygon(_) => (max_doc / 3).saturating_add(8),
        Query::GeoShape(_) | Query::XyShape(_) => (max_doc / 2).saturating_add(16),
        Query::MoreLikeThis(_) => (max_doc / 2).saturating_add(4),
        Query::Pinned(q) => estimate_cost(&q.organic, stats).max(1),
        Query::DistanceFeature(_)
        | Query::RankFeature(_)
        | Query::RankFeatures(_)
        | Query::NeuralSparse(_)
        | Query::TermsLookup(_) => (max_doc / 2).saturating_add(2),
        Query::Nested(q) => estimate_cost(&q.query, stats)
            .saturating_mul(2)
            .saturating_add(4),
        Query::HasChild(q) => estimate_cost(&q.query, stats)
            .saturating_mul(2)
            .saturating_add(4),
        Query::HasParent(q) => estimate_cost(&q.query, stats)
            .saturating_mul(2)
            .saturating_add(4),
        Query::ParentId(_) => (max_doc / 4).saturating_add(2),
        Query::Knn(q) => {
            let filter_cost = q
                .filter
                .as_deref()
                .map_or(max_doc, |f| estimate_cost(f, stats));
            q.k.map_or(filter_cost, |k| (k as u64).min(filter_cost))
                .saturating_add(8)
        }
        Query::KnnResolved(r) => (r.total_winners() as u64).saturating_add(4),
        Query::Neural(q) => {
            let filter_cost = q
                .filter
                .as_deref()
                .map_or(max_doc, |f| estimate_cost(f, stats));
            q.k.map_or(filter_cost, |k| (k as u64).min(filter_cost))
                .saturating_add(8)
        }
        Query::Hybrid(q) => {
            let sub_cost = q
                .queries
                .iter()
                .map(|sub| estimate_cost(sub, stats))
                .fold(0_u64, u64::saturating_add);
            if let Some(filter) = q.filter.as_deref() {
                sub_cost.min(estimate_cost(filter, stats))
            } else {
                sub_cost
            }
        }
    }
}

/// Applies all core and extended CBO rewrite passes to `query` using `stats`.
#[must_use]
pub fn optimize_query(query: Query, stats: &dyn QueryCostStats) -> Query {
    match query {
        Query::Terms(q) if q.values.is_empty() => Query::match_none(),
        Query::TermsSet(q) if q.terms.is_empty() => Query::match_none(),
        Query::Ids(q) if q.values.is_empty() => Query::match_none(),
        Query::Match(q) if q.field != "_id" && q.query.trim().is_empty() => {
            match q.zero_terms_query {
                crate::dsl::ZeroTermsQuery::All => {
                    Query::MatchAll(MatchAllQuery { boost: q.boost })
                }
                crate::dsl::ZeroTermsQuery::None => Query::match_none(),
            }
        }
        Query::MatchPhrase(q) if q.field != "_id" && q.query.trim().is_empty() => {
            match q.zero_terms_query {
                crate::dsl::ZeroTermsQuery::All => {
                    Query::MatchAll(MatchAllQuery { boost: q.boost })
                }
                crate::dsl::ZeroTermsQuery::None => Query::match_none(),
            }
        }
        Query::MatchPhrasePrefix(q)
            if !matches!(
                q.field.as_str(),
                "_id" | "_index" | "_routing" | "_quorix_routing"
            ) && q.query.trim().is_empty() =>
        {
            match q.zero_terms_query {
                crate::dsl::ZeroTermsQuery::All => {
                    Query::MatchAll(MatchAllQuery { boost: q.boost })
                }
                crate::dsl::ZeroTermsQuery::None => Query::match_none(),
            }
        }
        Query::MatchBoolPrefix(q) if q.query.trim().is_empty() => Query::match_none(),
        Query::MultiMatch(q)
            if q.query.trim().is_empty()
                && !q.fields.iter().any(|f| {
                    let name = f.split_once('^').map_or(f.as_str(), |(n, _)| n);
                    matches!(name, "_id" | "_index" | "_routing" | "_quorix_routing")
                }) =>
        {
            match q.zero_terms_query {
                crate::dsl::ZeroTermsQuery::All => {
                    Query::MatchAll(MatchAllQuery { boost: q.boost })
                }
                crate::dsl::ZeroTermsQuery::None => Query::match_none(),
            }
        }
        Query::CombinedFields(q) if q.query.trim().is_empty() => match q.zero_terms_query {
            crate::dsl::ZeroTermsQuery::All => Query::MatchAll(MatchAllQuery { boost: q.boost }),
            crate::dsl::ZeroTermsQuery::None => Query::match_none(),
        },
        Query::CommonTerms(q) if q.query.trim().is_empty() => Query::match_none(),
        Query::QueryString(q) if q.query.trim().is_empty() => Query::match_none(),
        Query::SimpleQueryString(q) if q.query.is_empty() => Query::match_none(),
        Query::Bool(b) => optimize_bool(b, stats),
        Query::ConstantScore(cs) => optimize_constant_score(cs, stats),
        Query::Boosting(b) => optimize_boosting(b, stats),
        Query::DisMax(dm) => optimize_dis_max(dm, stats),
        Query::FunctionScore(fs) => optimize_function_score(fs, stats),
        Query::ScriptScore(mut ss) => {
            *ss.query = optimize_query(*ss.query, stats);
            if ss.query.is_match_none() {
                Query::match_none()
            } else {
                Query::ScriptScore(ss)
            }
        }
        Query::Pinned(p) => {
            let organic = optimize_query(*p.organic, stats);
            if organic.is_match_none() && p.ids.is_empty() && p.docs.is_empty() {
                Query::match_none()
            } else {
                Query::Pinned(PinnedQuery {
                    organic: Box::new(organic),
                    ..p
                })
            }
        }
        Query::Nested(mut q) => {
            let inner = optimize_query(*q.query, stats);
            if inner.is_match_none() {
                Query::match_none()
            } else {
                q.query = Box::new(inner);
                Query::Nested(q)
            }
        }
        Query::HasChild(mut q) => {
            let inner = optimize_query(*q.query, stats);
            if inner.is_match_none() || q.max_children == Some(0) {
                Query::match_none()
            } else {
                q.query = Box::new(inner);
                Query::HasChild(q)
            }
        }
        Query::HasParent(mut q) => {
            let inner = optimize_query(*q.query, stats);
            if inner.is_match_none() {
                Query::match_none()
            } else {
                q.query = Box::new(inner);
                Query::HasParent(q)
            }
        }
        Query::ParentId(q) if q.id.is_empty() || q.type_name.is_empty() => Query::match_none(),
        Query::Knn(mut q) => {
            if let Some(filter) = q.filter.take() {
                let opt = optimize_query(*filter, stats);
                if opt.is_match_none() {
                    return Query::match_none();
                }
                q.filter = Some(Box::new(opt));
            }
            Query::Knn(q)
        }
        Query::Neural(mut q) => {
            if let Some(filter) = q.filter.take() {
                let opt = optimize_query(*filter, stats);
                if opt.is_match_none() {
                    return Query::match_none();
                }
                q.filter = Some(Box::new(opt));
            }
            Query::Neural(q)
        }
        Query::Hybrid(mut q) => {
            q.queries = q
                .queries
                .into_iter()
                .map(|sub| optimize_query(sub, stats))
                .collect();
            if let Some(filter) = q.filter.take() {
                let opt = optimize_query(*filter, stats);
                if opt.is_match_none() {
                    return Query::match_none();
                }
                q.filter = Some(Box::new(opt));
            }
            Query::Hybrid(q)
        }
        other => other,
    }
}

fn optimize_constant_score(raw: ConstantScoreQuery, stats: &dyn QueryCostStats) -> Query {
    let filter = optimize_query(*raw.filter, stats);
    match filter {
        Query::MatchNone(_) => Query::match_none(),
        Query::MatchAll(_) => Query::MatchAll(MatchAllQuery { boost: raw.boost }),
        other => Query::ConstantScore(ConstantScoreQuery {
            filter: Box::new(other),
            boost: raw.boost,
        }),
    }
}

fn optimize_boosting(raw: BoostingQuery, stats: &dyn QueryCostStats) -> Query {
    let positive = optimize_query(*raw.positive, stats);
    if positive.is_match_none() {
        return Query::match_none();
    }
    let negative = optimize_query(*raw.negative, stats);
    if negative.is_match_none() {
        return if (raw.boost - 1.0).abs() > f32::EPSILON {
            positive.with_boost_multiplied(raw.boost)
        } else {
            positive
        };
    }
    Query::Boosting(BoostingQuery {
        positive: Box::new(positive),
        negative: Box::new(negative),
        negative_boost: raw.negative_boost,
        boost: raw.boost,
    })
}

fn optimize_dis_max(raw: DisMaxQuery, stats: &dyn QueryCostStats) -> Query {
    let mut queries = Vec::with_capacity(raw.queries.len());
    for q in raw.queries {
        let opt = optimize_query(q, stats);
        if !opt.is_match_none() {
            queries.push(opt);
        }
    }
    match queries.len() {
        0 => Query::match_none(),
        1 if (raw.boost - 1.0).abs() <= f32::EPSILON => queries.pop().expect("len == 1"),
        _ => Query::DisMax(DisMaxQuery {
            queries,
            tie_breaker: raw.tie_breaker,
            boost: raw.boost,
        }),
    }
}

fn optimize_function_score(raw: FunctionScoreQuery, stats: &dyn QueryCostStats) -> Query {
    let query = optimize_query(*raw.query, stats);
    if query.is_match_none() {
        return Query::match_none();
    }
    let mut functions = Vec::with_capacity(raw.functions.len());
    for mut func in raw.functions {
        if let Some(filter) = func.filter.take() {
            let opt_filter = optimize_query(filter, stats);
            if opt_filter.is_match_none() {
                // Function filter never matches any document; skip it.
                continue;
            }
            if !opt_filter.is_match_all() {
                func.filter = Some(opt_filter);
            }
        }
        functions.push(ScoreFunction {
            filter: func.filter,
            filter_name: func.filter_name,
            weight: func.weight,
            kind: func.kind,
        });
    }
    Query::FunctionScore(FunctionScoreQuery {
        query: Box::new(query),
        boost: raw.boost,
        boost_mode: raw.boost_mode,
        score_mode: raw.score_mode,
        max_boost: raw.max_boost,
        min_score: raw.min_score,
        functions,
    })
}

fn optimize_bool(raw: BoolQuery, stats: &dyn QueryCostStats) -> Query {
    // Resolved against the clauses as written: clauses folded away below still count.
    let required_should = raw.effective_minimum_should_match();
    if required_should > raw.should.len() {
        return Query::match_none();
    }
    let should_total = raw.should.len();
    let had_clauses = !raw.is_empty();
    let mut must = Vec::with_capacity(raw.must.len());
    let mut filter = Vec::with_capacity(raw.filter.len());
    let mut should = Vec::with_capacity(raw.should.len());
    let mut must_not = Vec::with_capacity(raw.must_not.len());
    let mut minimum_should_match = raw.minimum_should_match;
    let boost = raw.boost;

    // 1. Optimize children bottom-up and flatten nested `bool` clauses.
    for clause in raw.must {
        let opt = optimize_query(clause, stats);
        match opt {
            Query::MatchNone(_) => return Query::match_none(),
            // Only an unboosted bool is inlined, as in Lucene; a boosted one keeps its own sum.
            Query::Bool(child)
                if can_flatten_must_child(&child)
                    && (child.must.is_empty() || (child.boost - 1.0).abs() <= f32::EPSILON) =>
            {
                must.extend(child.must);
                filter.extend(child.filter);
                must_not.extend(child.must_not);
            }
            other => must.push(other),
        }
    }

    for clause in raw.filter {
        let opt = optimize_query(clause, stats);
        match opt {
            Query::MatchNone(_) => return Query::match_none(),
            Query::MatchAll(_) => {} // Constant true in non-scoring filter.
            Query::Bool(child) if can_flatten_filter_child(&child) => {
                // Inside `filter`, all child `must` and `filter` clauses are non-scoring filters.
                for m in child.must {
                    if !m.is_match_all() {
                        filter.push(m);
                    }
                }
                for f in child.filter {
                    if !f.is_match_all() {
                        filter.push(f);
                    }
                }
                must_not.extend(child.must_not);
            }
            other => filter.push(other),
        }
    }

    for clause in raw.must_not {
        let opt = optimize_query(clause, stats);
        push_must_not(opt, &mut must_not);
    }
    // Check for MatchAll inside `must_not` (constant false for entire bool).
    if must_not.iter().any(Query::is_match_all) {
        return Query::match_none();
    }

    // Optimize `should` clauses; a clause that never matches cannot satisfy the requirement.
    for clause in raw.should {
        let opt = optimize_query(clause, stats);
        if !opt.is_match_none() {
            should.push(opt);
        }
    }
    if required_should > should.len() {
        return Query::match_none();
    }
    if should.is_empty() {
        minimum_should_match = None;
    } else if should.len() < should_total && minimum_should_match.is_some() {
        minimum_should_match = Some(MinimumShouldMatch::integer(
            i32::try_from(required_should).unwrap_or(i32::MAX),
        ));
    }

    // 2. If `must` contains `match_all`, drop it when another scoring/membership clause exists
    //    only if its boost is 0.0 (to preserve exact BM25 score parity when boost > 0.0).
    must.retain(|q| !matches!(q, Query::MatchAll(ma) if ma.boost == 0.0));

    // Keep the `should` clauses optional when every required clause was a constant true.
    if required_should == 0 && !should.is_empty() && must.is_empty() && filter.is_empty() {
        filter.push(Query::MatchAll(MatchAllQuery { boost: 1.0 }));
    }

    // 3. Deduplicate `filter` and `must_not` clauses (order-preserving first occurrence).
    dedup_clauses(&mut filter);
    dedup_clauses(&mut must_not);

    // 4. Constant-fold empty / degenerate bool queries.
    if must.is_empty() && filter.is_empty() && should.is_empty() && must_not.is_empty() {
        // Constant-true filters and negations select documents without scoring them.
        return Query::MatchAll(MatchAllQuery {
            boost: if had_clauses { 0.0 } else { boost },
        });
    }

    // Single scoring `must` with nothing else -> unwrap directly (combining boosts).
    // A boosted one stays a bool: the boosts of nested single-clause bools are merged from the
    // outside in when the boost is folded into the clauses.
    if must.len() == 1
        && filter.is_empty()
        && should.is_empty()
        && must_not.is_empty()
        && (boost - 1.0).abs() <= f32::EPSILON
    {
        return must.pop().expect("len == 1");
    }

    // 5. Lowest-`doc_freq` leader ordering for conjunctions (`must`, `filter`) and cheapest-first
    //    for `must_not` exclusion bitset pushdown.
    must.sort_by_key(|q| estimate_cost(q, stats));
    filter.sort_by_key(|q| estimate_cost(q, stats));
    must_not.sort_by_key(|q| estimate_cost(q, stats));

    Query::Bool(BoolQuery {
        must,
        filter,
        should,
        must_not,
        minimum_should_match,
        boost,
    })
}

/// Pushes a `must_not` clause, flattening pure disjunction sub-bools (`should` with default msm=1)
/// directly into the parent's `must_not` bitset list.
fn push_must_not(clause: Query, out: &mut Vec<Query>) {
    match clause {
        Query::MatchNone(_) => {} // Excluding nothing is a no-op.
        Query::Bool(child)
            if child.must.is_empty()
                && child.filter.is_empty()
                && child.must_not.is_empty()
                && !child.should.is_empty()
                && child.effective_minimum_should_match() == 1 =>
        {
            for s in child.should {
                push_must_not(s, out);
            }
        }
        other => out.push(other),
    }
}

#[inline]
fn can_flatten_must_child(child: &BoolQuery) -> bool {
    child.should.is_empty() && child.effective_minimum_should_match() == 0
}

#[inline]
fn can_flatten_filter_child(child: &BoolQuery) -> bool {
    child.effective_minimum_should_match() == 0 && child.should.is_empty()
}

fn dedup_clauses(clauses: &mut Vec<Query>) {
    let mut write = 0_usize;
    for read in 0..clauses.len() {
        let is_dup = clauses[..write]
            .iter()
            .any(|existing| existing.canonical_eq(&clauses[read]));
        if !is_dup {
            if write != read {
                clauses.swap(write, read);
            }
            write += 1;
        }
    }
    clauses.truncate(write);
}
