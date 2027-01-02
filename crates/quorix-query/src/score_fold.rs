//! Lucene-style boost folding and boolean rewrite of a lowered plan.
//!
//! Lucene hands the boost of every `BoostQuery` down to the weights of the clauses below it, so
//! the clause scores already carry it when they are summed. Moving the boost of a compound
//! node into its clauses here makes the engine round exactly like that, and nothing is added to
//! the per-document loops.

use crate::dsl::{BoolQuery, BoostMode, MinimumShouldMatch, Query};

/// A full-text clause as the bool of term clauses that Lucene makes of it.
pub(crate) struct TextClauses {
    /// Distinct clauses without boost and how often each occurs.
    pub(crate) parts: Vec<(Query, u32)>,
    /// Number of occurrences that have to match.
    pub(crate) required: usize,
}

impl TextClauses {
    fn all_required(&self) -> bool {
        let total: usize = self.parts.iter().map(|(_, count)| *count as usize).sum();
        self.required == total
    }

    fn into_clauses(self) -> impl Iterator<Item = Query> {
        self.parts
            .into_iter()
            .map(|(part, count)| part.with_boost_multiplied(count as f32))
    }
}

/// The term clauses of a `match` or `cross_fields` query, when it is nothing but a bool of them.
pub(crate) type Expand<'a> = &'a dyn Fn(&Query) -> Option<TextClauses>;

/// Rewrites the scoring tree below `q` like Lucene and folds its boosts into the leaves.
#[must_use]
pub(crate) fn fold_boosts(mut q: Query, expand: Expand<'_>) -> Query {
    rewrite(&mut q, expand);
    push_down(&mut q, 1.0);
    q
}

/// Lucene replaces a bool with one clause, and a `dis_max` with one disjunct, by that clause and
/// merges the boosts of the nested boost queries from the outside in, one level per rewrite.
fn collapse_single(q: &mut Query) {
    let (child, boost) = match q {
        Query::Bool(b)
            if b.must.len() + b.should.len() == 1
                && b.filter.is_empty()
                && b.must_not.is_empty()
                && ((b.should.is_empty() && required_should(b) == 0)
                    || (!b.should.is_empty() && required_should(b) <= 1)) =>
        {
            let c = b.must.pop().or_else(|| b.should.pop());
            (c, b.boost)
        }
        Query::DisMax(d) if d.queries.len() == 1 => (d.queries.pop(), d.boost),
        _ => return,
    };
    let Some(child) = child else { return };
    *q = if boost == 1.0 {
        child
    } else {
        child.with_boost_multiplied(boost)
    };
    collapse_single(q);
}

/// `BooleanQuery.rewrite` and `DisjunctionMaxQuery.rewrite` for the scoring clauses below `q`.
fn rewrite(q: &mut Query, expand: Expand<'_>) {
    collapse_single(q);
    match q {
        Query::Bool(b) => {
            rewrite_bool(b, expand);
            collapse_single(q);
        }
        Query::DisMax(d) => {
            for c in &mut d.queries {
                rewrite(c, expand);
            }
            // Lucene rewrites a `dis_max` with a tie breaker of one to the disjunction of its
            // clauses.
            if d.tie_breaker == 1.0 && d.queries.len() >= 2 {
                let mut b = BoolQuery {
                    should: std::mem::take(&mut d.queries),
                    boost: d.boost,
                    ..BoolQuery::default()
                };
                rewrite_bool(&mut b, expand);
                *q = Query::Bool(b);
                collapse_single(q);
            }
        }
        Query::Boosting(b) => rewrite(&mut b.positive, expand),
        Query::FunctionScore(f) => rewrite(&mut f.query, expand),
        _ => {}
    }
}

/// The rules of `BooleanQuery.rewrite` that decide which scores are summed together, in the
/// order of Lucene and repeated until none applies.
fn rewrite_bool(b: &mut BoolQuery, expand: Expand<'_>) {
    let mut msm = required_should(b);
    for c in b.must.iter_mut().chain(&mut b.should) {
        rewrite(c, expand);
        term_of_single_token(c, expand);
    }
    let mut filters = Vec::new();
    if !b.should.is_empty() || b.must.len() == 1 {
        for f in &b.filter {
            comparable_filters(f, expand, &mut filters);
        }
    }
    loop {
        // A match on the only required clause scores the terms that are filters too as required.
        if msm == 0
            && b.should.is_empty()
            && let [only] = b.must.as_slice()
            && let Some(inner) = disjunction_of(only, expand)
            && inner
                .iter()
                .any(|c| filters.iter().any(|f| f.canonical_eq(c)))
        {
            b.must.clear();
            b.should = inner;
            msm = 1;
        }
        filters.retain(|filter| !b.must.iter().any(|c| c.canonical_eq(filter)));
        if !b.should.is_empty() {
            filters.retain(|filter| {
                let before = b.must.len();
                let (same, rest) = std::mem::take(&mut b.should)
                    .into_iter()
                    .partition(|c| c.canonical_eq(filter));
                b.should = rest;
                b.must.extend::<Vec<Query>>(same);
                let moved = b.must.len() - before;
                msm = msm.saturating_sub(moved);
                moved == 0
            });
        }
        if msm <= 1 {
            merge_equal(&mut b.should, expand);
        }
        merge_equal(&mut b.must, expand);
        let mut changed = false;
        if msm <= 1 {
            changed |= inline_optional(&mut b.should, expand);
        }
        changed |= inline_required(b, &mut filters, expand);
        if !changed && msm > 0 && b.should.len() == msm {
            b.must.append(&mut b.should);
            msm = 0;
            changed = true;
        }
        if !changed {
            break;
        }
    }
    b.minimum_should_match =
        (msm > 0).then(|| MinimumShouldMatch::integer(i32::try_from(msm).unwrap_or(i32::MAX)));
}

/// Hands `acc`, the product of the boosts above, down to the leaves of `q`.
fn push_down(q: &mut Query, acc: f32) {
    match q {
        Query::Bool(b) => {
            let inner = b.boost * acc;
            b.boost = 1.0;
            for c in b.must.iter_mut().chain(&mut b.should) {
                push_down(c, inner);
            }
        }
        Query::DisMax(d) => {
            let inner = d.boost * acc;
            d.boost = 1.0;
            for c in &mut d.queries {
                push_down(c, inner);
            }
        }
        // Lucene applies the boost of a boosting query to the product of both scores, in double.
        Query::Boosting(b) => {
            b.boost *= acc;
            push_down(&mut b.positive, 1.0);
        }
        // The replace mode drops the score of the query and with it every boost handed down.
        Query::FunctionScore(f) if f.boost_mode == BoostMode::Replace => {
            f.boost = 1.0;
            push_down(&mut f.query, 1.0);
        }
        Query::FunctionScore(f) => {
            let inner = f.boost * acc;
            f.boost = 1.0;
            push_down(&mut f.query, inner);
        }
        leaf => {
            if acc != 1.0 {
                *leaf = std::mem::replace(leaf, Query::match_none()).with_boost_multiplied(acc);
            }
        }
    }
}

/// Number of `should` clauses that the request asks for, `0` without a rule.
fn required_should(b: &BoolQuery) -> usize {
    b.minimum_should_match
        .as_ref()
        .map_or(0, |rule| rule.resolve(b.should.len()))
}

/// A `match` on one token is the term query of this token.
fn term_of_single_token(c: &mut Query, expand: Expand<'_>) {
    if let Query::Match(m) = &*c
        && let Some(text) = expand(c)
        && let [(_, count)] = text.parts.as_slice()
    {
        let boost = m.boost * *count as f32;
        if let Some((part, _)) = text.parts.into_iter().next() {
            *c = part.with_boost_multiplied(boost);
        }
    }
}

/// The clauses of an unboosted query that is a disjunction and nothing else.
fn disjunction_of(q: &Query, expand: Expand<'_>) -> Option<Vec<Query>> {
    match q {
        Query::Bool(b)
            if b.boost == 1.0
                && b.must.is_empty()
                && b.filter.is_empty()
                && b.must_not.is_empty()
                && !b.should.is_empty()
                && required_should(b) <= 1 =>
        {
            Some(b.should.clone())
        }
        Query::Match(_) | Query::MultiMatch(_) if q.boost() == 1.0 => expand(q)
            .filter(|text| text.required <= 1 && text.parts.len() > 1)
            .map(|text| text.into_clauses().collect()),
        _ => None,
    }
}

/// Lucene lifts the clauses of an unboosted disjunction that is a `should` clause into the outer
/// bool, so all of them are scored and summed together. A boosted one stays a clause of its own.
fn inline_optional(clauses: &mut Vec<Query>, expand: Expand<'_>) -> bool {
    let mut changed = false;
    for c in std::mem::take(clauses) {
        match disjunction_of(&c, expand) {
            Some(inner) => {
                clauses.extend(inner);
                changed = true;
            }
            None => clauses.push(c),
        }
    }
    changed
}

/// Lucene inlines the clauses of an unboosted bool that is a `must` clause and has no `should`
/// clauses into the outer bool, so all required scores are summed together.
fn inline_required(b: &mut BoolQuery, filters: &mut Vec<Query>, expand: Expand<'_>) -> bool {
    let mut changed = false;
    for c in std::mem::take(&mut b.must) {
        match c {
            Query::Bool(inner)
                if inner.boost == 1.0
                    && inner.should.is_empty()
                    && !inner.must.is_empty()
                    && inner.effective_minimum_should_match() == 0 =>
            {
                b.must.extend(inner.must);
                for f in &inner.filter {
                    comparable_filters(f, expand, filters);
                }
                b.filter.extend(inner.filter);
                b.must_not.extend(inner.must_not);
                changed = true;
            }
            Query::Match(_) | Query::MultiMatch(_) if c.boost() == 1.0 => match expand(&c) {
                Some(text) if text.parts.len() > 1 && text.all_required() => {
                    b.must.extend(text.into_clauses());
                    changed = true;
                }
                _ => b.must.push(c),
            },
            _ => b.must.push(c),
        }
    }
    changed
}

/// The clauses of `filter` without their boosts, for the comparison with scoring clauses. Kinds
/// that can hold long lists are left out: a copy for each request would cost more than it gives.
fn comparable_filters(filter: &Query, expand: Expand<'_>, out: &mut Vec<Query>) {
    let mut plain = match filter {
        Query::ConstantScore(c) => return comparable_filters(&c.filter, expand, out),
        Query::Bool(b) if b.should.is_empty() => {
            for c in b.must.iter().chain(&b.filter) {
                comparable_filters(c, expand, out);
            }
            return;
        }
        Query::Term(_)
        | Query::Range(_)
        | Query::Exists(_)
        | Query::Prefix(_)
        | Query::Match(_)
        | Query::MatchPhrase(_) => filter.clone(),
        _ => return,
    };
    match &mut plain {
        Query::Term(q) => q.boost = 1.0,
        Query::Range(q) => q.boost = 1.0,
        Query::Exists(q) => q.boost = 1.0,
        Query::Prefix(q) => q.boost = 1.0,
        Query::Match(q) => q.boost = 1.0,
        Query::MatchPhrase(q) => q.boost = 1.0,
        _ => {}
    }
    match expand(&plain) {
        Some(text) if text.parts.len() == 1 || text.all_required() => {
            out.extend(text.parts.into_iter().map(|(part, _)| part));
        }
        _ => out.push(plain),
    }
}

/// Merges equal clauses into the first of them with the boosts added in double, as the
/// deduplication of `BooleanQuery.rewrite` does.
fn merge_equal(clauses: &mut Vec<Query>, expand: Expand<'_>) {
    if clauses.len() < 2 {
        return;
    }
    let merged = merge_equal_matches(std::mem::take(clauses), expand);
    *clauses = merge_equal_terms(merged);
    merge_match_all(clauses);
}

/// Field, number of clauses that have to match and sorted distinct tokens of a `match`.
type MatchKey = (String, usize, Vec<(String, u32)>);

/// Merges `match` clauses that are the same disjunction of terms into the first of them, before
/// any disjunction is inlined.
fn merge_equal_matches(clauses: Vec<Query>, expand: Expand<'_>) -> Vec<Query> {
    if clauses
        .iter()
        .filter(|c| matches!(c, Query::Match(_)))
        .count()
        < 2
    {
        return clauses;
    }
    let keys: Vec<Option<MatchKey>> = clauses
        .iter()
        .map(|c| {
            let Query::Match(m) = c else { return None };
            let text = expand(c).filter(|text| text.parts.len() > 1)?;
            let mut tokens: Vec<(String, u32)> = text
                .parts
                .iter()
                .filter_map(|(part, count)| match part {
                    Query::Term(t) => Some((t.value.as_term_string().into_owned(), *count)),
                    _ => None,
                })
                .collect();
            tokens.sort();
            Some((m.field.clone(), text.required, tokens))
        })
        .collect();
    let mut sums: Vec<f64> = clauses.iter().map(|c| f64::from(c.boost())).collect();
    let mut keep = vec![true; clauses.len()];
    let mut merged = false;
    for i in 0..clauses.len() {
        if keys[i].is_none() || !keep[i] {
            continue;
        }
        for j in i + 1..clauses.len() {
            if keep[j] && keys[j] == keys[i] {
                keep[j] = false;
                sums[i] += sums[j];
                merged = true;
            }
        }
    }
    if !merged {
        return clauses;
    }
    clauses
        .into_iter()
        .enumerate()
        .filter(|(i, _)| keep[*i])
        .map(|(i, c)| match c {
            Query::Match(mut m) if keys[i].is_some() => {
                m.boost = sums[i] as f32;
                Query::Match(m)
            }
            other => other,
        })
        .collect()
}

/// Merges the `match_all` clauses into the first of them with the boosts added
/// in double.
fn merge_match_all(clauses: &mut Vec<Query>) {
    let mut first: Option<usize> = None;
    let mut sum = 0.0_f64;
    let mut i = 0;
    while i < clauses.len() {
        if let Query::MatchAll(m) = &clauses[i] {
            sum += f64::from(m.boost);
            if first.is_some() {
                clauses.remove(i);
                continue;
            }
            first = Some(i);
        }
        i += 1;
    }
    if let Some(f) = first
        && let Query::MatchAll(m) = &mut clauses[f]
    {
        m.boost = sum as f32;
    }
}

/// Merges equal term clauses into the first of them, adding their boosts in double like the
/// deduplication of `BooleanQuery.rewrite`.
fn merge_equal_terms(clauses: Vec<Query>) -> Vec<Query> {
    let mut out: Vec<Query> = Vec::with_capacity(clauses.len());
    let mut sums: Vec<(usize, f64)> = Vec::new();
    for c in clauses {
        if let Query::Term(t) = &c
            && t.doc_freq.is_none()
        {
            let same = out.iter().position(|o| {
                matches!(o, Query::Term(u) if u.doc_freq.is_none()
                    && u.field == t.field && u.value.canonical_eq(&t.value))
            });
            if let Some(i) = same {
                match sums.iter_mut().find(|s| s.0 == i) {
                    Some(s) => s.1 += f64::from(t.boost),
                    None => {
                        let first = out[i].boost();
                        sums.push((i, f64::from(first) + f64::from(t.boost)));
                    }
                }
                continue;
            }
        }
        out.push(c);
    }
    for (i, sum) in sums {
        if let Query::Term(t) = &mut out[i] {
            t.boost = sum as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::{MatchOperator, MatchQuery, TermQuery, TermValue, ZeroTermsQuery};

    fn term(value: &str, boost: f32) -> Query {
        Query::Term(TermQuery {
            field: "t".to_owned(),
            value: TermValue::String(value.to_owned()),
            doc_freq: None,
            boost,
        })
    }

    fn no_expand(_: &Query) -> Option<TextClauses> {
        None
    }

    fn text(query: &str, operator: MatchOperator) -> Query {
        Query::Match(MatchQuery {
            field: "t".to_owned(),
            query: query.to_owned(),
            operator,
            minimum_should_match: None,
            analyzer: None,
            zero_terms_query: ZeroTermsQuery::None,
            fuzzy: None,
            lenient: false,
            boost: 1.0,
            auto_generate_synonyms_phrase_query: true,
        })
    }

    /// Words between spaces, like the analyzer of a text field would give them.
    fn words(q: &Query) -> Option<TextClauses> {
        let Query::Match(m) = q else { return None };
        let mut parts: Vec<(Query, u32)> = Vec::new();
        for word in m.query.split(' ') {
            let new = term(word, 1.0);
            match parts.iter_mut().find(|(known, _)| known.canonical_eq(&new)) {
                Some((_, count)) => *count += 1,
                None => parts.push((new, 1)),
            }
        }
        let required = match m.operator {
            MatchOperator::And => m.query.split(' ').count(),
            MatchOperator::Or => 1,
        };
        Some(TextClauses { parts, required })
    }

    fn names(clauses: &[Query]) -> Vec<String> {
        clauses
            .iter()
            .map(|c| match c {
                Query::Term(t) => t.value.as_term_string().into_owned(),
                other => format!("{other:?}"),
            })
            .collect()
    }

    fn folded(q: BoolQuery) -> BoolQuery {
        match fold_boosts(Query::Bool(q), &words) {
            Query::Bool(b) => b,
            other => panic!("bool expected, got {other:?}"),
        }
    }

    #[test]
    fn required_terms_of_a_match_join_the_required_clauses() {
        let b = folded(BoolQuery {
            must: vec![term("a", 1.0), text("b c", MatchOperator::And)],
            ..BoolQuery::default()
        });
        assert_eq!(names(&b.must), ["a", "b", "c"]);
    }

    #[test]
    fn optional_clauses_that_all_have_to_match_become_required() {
        let b = folded(BoolQuery {
            must: vec![term("a", 1.0)],
            should: vec![term("b", 1.0), term("c", 1.0)],
            minimum_should_match: Some(MinimumShouldMatch::integer(2)),
            ..BoolQuery::default()
        });
        assert_eq!(names(&b.must), ["a", "b", "c"]);
        assert!(b.should.is_empty() && b.minimum_should_match.is_none());
        // The match has two clauses, so one of the three is enough.
        let b = folded(BoolQuery {
            must: vec![term("a", 1.0)],
            should: vec![text("b c", MatchOperator::Or)],
            minimum_should_match: Some(MinimumShouldMatch::integer(1)),
            ..BoolQuery::default()
        });
        assert_eq!(names(&b.must), ["a"]);
        assert_eq!(names(&b.should), ["b", "c"]);
        assert_eq!(b.effective_minimum_should_match(), 1);
    }

    #[test]
    fn a_term_that_is_filter_and_optional_becomes_required() {
        let b = folded(BoolQuery {
            should: vec![text("a b c", MatchOperator::Or)],
            filter: vec![text("b", MatchOperator::And)],
            ..BoolQuery::default()
        });
        assert_eq!(names(&b.must), ["b"]);
        assert_eq!(names(&b.should), ["a", "c"]);
        assert_eq!(b.effective_minimum_should_match(), 0);
        // A filter that is a required clause already has no effect.
        let b = folded(BoolQuery {
            must: vec![term("b", 1.0)],
            should: vec![term("b", 1.0), term("c", 1.0)],
            filter: vec![term("b", 1.0)],
            ..BoolQuery::default()
        });
        assert_eq!(names(&b.must), ["b"]);
        assert_eq!(names(&b.should), ["b", "c"]);
        let b = folded(BoolQuery {
            must: vec![text("a b c", MatchOperator::Or)],
            filter: vec![term("b", 3.0)],
            ..BoolQuery::default()
        });
        assert_eq!(names(&b.must), ["b"]);
        assert_eq!(names(&b.should), ["a", "c"]);
    }

    #[test]
    fn bool_boost_moves_into_the_clauses_as_one_float_product() {
        let q = Query::Bool(BoolQuery {
            should: vec![term("a", 2.3), term("b", 1.0)],
            boost: 1.7,
            ..BoolQuery::default()
        });
        let Query::Bool(b) = fold_boosts(q, &no_expand) else {
            panic!("bool expected");
        };
        assert_eq!(b.boost, 1.0);
        assert_eq!(b.should[0].boost(), 2.3_f32 * 1.7_f32);
        assert_eq!(b.should[1].boost(), 1.7);
    }

    #[test]
    fn unboosted_nested_disjunction_joins_the_outer_one_and_a_match_becomes_its_terms() {
        let inner = Query::Bool(BoolQuery {
            should: vec![term("a", 1.0), term("b", 1.0)],
            ..BoolQuery::default()
        });
        let boosted_inner = Query::Bool(BoolQuery {
            should: vec![term("c", 1.0), term("f", 1.0)],
            boost: 2.0,
            ..BoolQuery::default()
        });
        let m = text("d d e", MatchOperator::Or);
        let q = Query::Bool(BoolQuery {
            should: vec![inner, boosted_inner, m],
            ..BoolQuery::default()
        });
        let Query::Bool(b) = fold_boosts(q, &words) else {
            panic!("bool expected");
        };
        let boosts: Vec<f32> = b.should.iter().map(Query::boost).collect();
        assert_eq!(b.should.len(), 5);
        // The boosted bool stays a clause of its own and passes its boost to its term.
        assert_eq!(boosts, vec![1.0, 1.0, 1.0, 2.0, 1.0]);
        let Query::Bool(kept) = &b.should[2] else {
            panic!("bool expected");
        };
        assert_eq!(kept.should[0].boost(), 2.0);
    }

    #[test]
    fn equal_terms_of_a_bool_are_merged_with_summed_boosts() {
        let q = Query::Bool(BoolQuery {
            should: vec![
                term("a", 1.0),
                term("b", 1.0),
                term("a", 1.5),
                term("a", 1.0),
            ],
            boost: 2.0,
            ..BoolQuery::default()
        });
        let Query::Bool(b) = fold_boosts(q, &no_expand) else {
            panic!("bool expected");
        };
        let boosts: Vec<f32> = b.should.iter().map(Query::boost).collect();
        assert_eq!(boosts, vec![3.5_f32 * 2.0, 2.0]);
    }

    #[test]
    fn a_boosting_query_keeps_its_boost_for_the_product_of_both_scores() {
        let q = Query::Boosting(crate::dsl::BoostingQuery {
            positive: Box::new(term("a", 1.0)),
            negative: Box::new(term("b", 1.0)),
            negative_boost: 0.5,
            boost: 1.5,
        });
        let outer = Query::Bool(BoolQuery {
            should: vec![q, term("c", 1.0)],
            boost: 2.0,
            ..BoolQuery::default()
        });
        let Query::Bool(b) = fold_boosts(outer, &no_expand) else {
            panic!("bool expected");
        };
        let Query::Boosting(inner) = &b.should[0] else {
            panic!("boosting expected");
        };
        assert_eq!(inner.boost, 3.0);
        assert_eq!(inner.positive.boost(), 1.0);
    }

    #[test]
    fn single_clause_bools_merge_their_boosts_from_the_outside_in() {
        let inner = Query::Bool(BoolQuery {
            must: vec![term("a", 1.7)],
            boost: 3.0,
            ..BoolQuery::default()
        });
        let outer = Query::Bool(BoolQuery {
            must: vec![inner],
            boost: 2.3,
            ..BoolQuery::default()
        });
        let folded = fold_boosts(outer, &no_expand);
        assert!(matches!(folded, Query::Term(_)));
        assert_eq!(folded.boost(), (2.3_f32 * 3.0_f32) * 1.7_f32);
    }

    #[test]
    fn a_dis_max_with_a_tie_breaker_of_one_becomes_a_disjunction() {
        let q = Query::DisMax(crate::dsl::DisMaxQuery {
            queries: vec![term("a", 1.0), term("a", 1.0), term("b", 1.0)],
            tie_breaker: 1.0,
            boost: 2.0,
        });
        let Query::Bool(b) = fold_boosts(q, &no_expand) else {
            panic!("bool expected");
        };
        let boosts: Vec<f32> = b.should.iter().map(Query::boost).collect();
        assert_eq!(boosts, vec![4.0, 2.0]);
    }
}
