//! Expands `match` and `match_phrase_prefix` queries whose analyzer emits a token graph
//! (`synonym_graph`, `word_delimiter_graph`) into the boolean and phrase queries that Lucene
//! builds from the finite strings of the graph.

use quorix_analysis::{AnalysisScratch, AnalyzerRegistry, TokenStream as _};

use crate::RewriteMode;
use crate::dsl::{
    BoolQuery, MatchOperator, MatchPhrasePrefixQuery, MatchPhraseQuery, MatchQuery, PrefixQuery,
    Query, SpanMultiQuery, SpanNearQuery, SpanOrQuery, SpanQuery, SpanTermQuery, TermQuery,
    TermValue, ZeroTermsQuery,
};

/// Most paths one graph segment may expand into before the query is left alone.
const MAX_PATHS: usize = 128;

struct GraphToken {
    text: String,
    start: u32,
    end: u32,
}

/// Rewrites graph producing `match` queries of `query`; `None` when nothing changes.
///
/// `field_analyzer` names the analyzer a field uses when the query does not name one.
pub fn expand_graph_queries(
    query: &Query,
    analyzers: &AnalyzerRegistry,
    field_analyzer: &dyn Fn(&str) -> Option<String>,
) -> Option<Query> {
    match query {
        Query::Match(q) => expand_match(q, analyzers, field_analyzer),
        Query::MatchPhrasePrefix(q) => expand_phrase_prefix(q, analyzers, field_analyzer),
        Query::Bool(b) => {
            let must = expand_list(&b.must, analyzers, field_analyzer);
            let filter = expand_list(&b.filter, analyzers, field_analyzer);
            let should = expand_list(&b.should, analyzers, field_analyzer);
            let must_not = expand_list(&b.must_not, analyzers, field_analyzer);
            if must.is_none() && filter.is_none() && should.is_none() && must_not.is_none() {
                return None;
            }
            let mut out = b.clone();
            out.must = must.unwrap_or_else(|| b.must.clone());
            out.filter = filter.unwrap_or_else(|| b.filter.clone());
            out.should = should.unwrap_or_else(|| b.should.clone());
            out.must_not = must_not.unwrap_or_else(|| b.must_not.clone());
            Some(Query::Bool(out))
        }
        Query::ConstantScore(q) => {
            let inner = expand_graph_queries(&q.filter, analyzers, field_analyzer)?;
            let mut out = q.clone();
            out.filter = Box::new(inner);
            Some(Query::ConstantScore(out))
        }
        Query::DisMax(q) => {
            let queries = expand_list(&q.queries, analyzers, field_analyzer)?;
            let mut out = q.clone();
            out.queries = queries;
            Some(Query::DisMax(out))
        }
        Query::FunctionScore(q) => {
            let inner = expand_graph_queries(&q.query, analyzers, field_analyzer)?;
            let mut out = q.clone();
            out.query = Box::new(inner);
            Some(Query::FunctionScore(out))
        }
        _ => None,
    }
}

fn expand_list(
    list: &[Query],
    analyzers: &AnalyzerRegistry,
    field_analyzer: &dyn Fn(&str) -> Option<String>,
) -> Option<Vec<Query>> {
    let mut changed = false;
    let out: Vec<Query> = list
        .iter()
        .map(
            |q| match expand_graph_queries(q, analyzers, field_analyzer) {
                Some(new) => {
                    changed = true;
                    new
                }
                None => q.clone(),
            },
        )
        .collect();
    changed.then_some(out)
}

/// Analyzes `text`; `None` unless the analyzer emits a token that spans several positions.
fn graph_tokens(
    analyzers: &AnalyzerRegistry,
    analyzer_name: &str,
    text: &str,
) -> Option<Vec<GraphToken>> {
    let analyzer = analyzers.get(analyzer_name)?;
    if !analyzer.may_emit_graph() {
        return None;
    }
    let mut scratch = AnalysisScratch::new();
    let mut stream = analyzer.pipeline(text, &mut scratch);
    let mut tokens = Vec::new();
    let mut position = -1_i64;
    let mut is_graph = false;
    while let Some(tok) = stream.next_token() {
        position += i64::from(tok.pos_inc);
        let start = u32::try_from(position.max(0)).ok()?;
        let end = start.checked_add(tok.pos_len.max(1))?;
        is_graph |= tok.pos_len > 1;
        if tok.text.contains(char::is_whitespace) {
            return None;
        }
        tokens.push(GraphToken {
            text: tok.text.to_owned(),
            start,
            end,
        });
        if tokens.len() > 4096 {
            return None;
        }
    }
    is_graph.then_some(tokens)
}

fn analyzer_for(
    analyzers: &AnalyzerRegistry,
    analyzer: Option<&String>,
    field: &str,
    field_analyzer: &dyn Fn(&str) -> Option<String>,
) -> String {
    analyzer
        .cloned()
        .or_else(|| field_analyzer(field))
        .map_or_else(
            || analyzers.default_search_name().to_owned(),
            |name| analyzers.search_name_for(&name).to_owned(),
        )
}

/// Cuts the graph at the nodes no token spans over.
fn segments(tokens: &[GraphToken]) -> Vec<(u32, u32)> {
    let first = tokens.iter().map(|t| t.start).min().unwrap_or(0);
    let last = tokens.iter().map(|t| t.end).max().unwrap_or(0);
    let mut cuts = vec![first];
    for node in first + 1..last {
        let spanned = tokens.iter().any(|t| t.start < node && node < t.end);
        let starts = tokens.iter().any(|t| t.start == node);
        if !spanned && starts {
            cuts.push(node);
        }
    }
    cuts.push(last);
    cuts.windows(2).map(|w| (w[0], w[1])).collect()
}

/// Every path of terms from node `from` to node `to`.
fn paths(tokens: &[GraphToken], from: u32, to: u32) -> Option<Vec<Vec<String>>> {
    fn walk(
        tokens: &[GraphToken],
        node: u32,
        to: u32,
        current: &mut Vec<String>,
        out: &mut Vec<Vec<String>>,
    ) -> bool {
        if node == to {
            out.push(current.clone());
            return out.len() <= MAX_PATHS;
        }
        let mut next = node;
        while next < to && !tokens.iter().any(|t| t.start == next) {
            next += 1;
        }
        for tok in tokens.iter().filter(|t| t.start == next && t.end <= to) {
            current.push(tok.text.clone());
            let ok = walk(tokens, tok.end, to, current, out);
            current.pop();
            if !ok {
                return false;
            }
        }
        true
    }
    let mut out = Vec::new();
    let mut current = Vec::new();
    walk(tokens, from, to, &mut current, &mut out).then_some(out)
}

fn term(field: &str, text: &str) -> Query {
    Query::Term(TermQuery {
        doc_freq: None,
        field: field.to_owned(),
        value: TermValue::String(text.to_owned()),
        boost: 1.0,
    })
}

fn bool_of(must: Vec<Query>, should: Vec<Query>) -> Query {
    Query::Bool(BoolQuery {
        must,
        should,
        ..BoolQuery::default()
    })
}

fn path_phrase(field: &str, path: &[String]) -> Query {
    Query::MatchPhrase(MatchPhraseQuery {
        field: field.to_owned(),
        query: path.join(" "),
        slop: 0,
        analyzer: Some("whitespace".to_owned()),
        zero_terms_query: ZeroTermsQuery::None,
        boost: 1.0,
    })
}

fn expand_match(
    q: &MatchQuery,
    analyzers: &AnalyzerRegistry,
    field_analyzer: &dyn Fn(&str) -> Option<String>,
) -> Option<Query> {
    if q.fuzzy.is_some() {
        return None;
    }
    let name = analyzer_for(analyzers, q.analyzer.as_ref(), &q.field, field_analyzer);
    let tokens = graph_tokens(analyzers, &name, &q.query)?;
    let mut clauses = Vec::new();
    for (from, to) in segments(&tokens) {
        let in_segment: Vec<&GraphToken> = tokens
            .iter()
            .filter(|t| t.start >= from && t.start < to)
            .collect();
        if in_segment.is_empty() {
            continue;
        }
        let plain = in_segment.iter().all(|t| t.start == from && t.end == to);
        if plain {
            let mut texts: Vec<&str> = Vec::new();
            for t in &in_segment {
                if !texts.contains(&t.text.as_str()) {
                    texts.push(&t.text);
                }
            }
            if texts.len() == 1 {
                clauses.push(term(&q.field, texts[0]));
            } else {
                clauses.push(bool_of(
                    Vec::new(),
                    texts.iter().map(|t| term(&q.field, t)).collect(),
                ));
            }
            continue;
        }
        let mut options = Vec::new();
        for path in paths(&tokens, from, to)? {
            options.push(match path.as_slice() {
                [] => continue,
                [one] => term(&q.field, one),
                many if q.auto_generate_synonyms_phrase_query => path_phrase(&q.field, many),
                many => bool_of(many.iter().map(|t| term(&q.field, t)).collect(), Vec::new()),
            });
        }
        clauses.push(bool_of(Vec::new(), options));
    }
    if clauses.is_empty() {
        return None;
    }
    let mut out = if q.operator == MatchOperator::And {
        BoolQuery {
            must: clauses,
            ..BoolQuery::default()
        }
    } else {
        BoolQuery {
            should: clauses,
            minimum_should_match: q.minimum_should_match.clone(),
            ..BoolQuery::default()
        }
    };
    out.boost = q.boost;
    Some(Query::Bool(out))
}

fn expand_phrase_prefix(
    q: &MatchPhrasePrefixQuery,
    analyzers: &AnalyzerRegistry,
    field_analyzer: &dyn Fn(&str) -> Option<String>,
) -> Option<Query> {
    let name = analyzer_for(analyzers, q.analyzer.as_ref(), &q.field, field_analyzer);
    let tokens = graph_tokens(analyzers, &name, &q.query)?;
    let first = tokens.iter().map(|t| t.start).min()?;
    let last = tokens.iter().map(|t| t.end).max()?;
    let mut options = Vec::new();
    for path in paths(&tokens, first, last)? {
        let Some((last_term, head)) = path.split_last() else {
            continue;
        };
        let prefix = SpanQuery::Multi(SpanMultiQuery {
            inner: Box::new(Query::Prefix(PrefixQuery {
                field: q.field.clone(),
                value: last_term.clone(),
                rewrite: RewriteMode::default(),
                boost: 1.0,
            })),
            boost: 1.0,
        });
        if head.is_empty() {
            options.push(prefix);
            continue;
        }
        let mut clauses: Vec<SpanQuery> = head
            .iter()
            .map(|term| {
                SpanQuery::Term(SpanTermQuery {
                    field: q.field.clone(),
                    value: term.clone(),
                    boost: 1.0,
                })
            })
            .collect();
        clauses.push(prefix);
        options.push(SpanQuery::Near(SpanNearQuery {
            clauses,
            slop: q.slop,
            in_order: true,
            boost: 1.0,
        }));
    }
    if options.is_empty() {
        return None;
    }
    Some(Query::Span(SpanQuery::Or(SpanOrQuery {
        clauses: options,
        boost: q.boost,
    })))
}
