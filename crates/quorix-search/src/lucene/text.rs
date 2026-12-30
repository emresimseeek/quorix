//! `Query.toString()` for the trees of this module.

use std::hash::{Hash, Hasher};

use quorix_painless::stdlib_math::{java_double_to_string, java_float_to_string};
use quorix_query::dsl::SpanQuery;
use quorix_query::dsl::{IntervalFilter, IntervalRule};
use quorix_query::script_exec::{ScriptParam, ScriptSpec};
use quorix_query::{
    AnalyzerRegistry, DistanceFeatureQuery, FunctionScoreQuery, Query, RankFeatureFunction,
    ScoreFunction, ScoreFunctionKind,
};

use super::{Node, Occur, Phrase};

const LUCENE_FUNCTION: &str = "org.opensearch.common.lucene.search.function";
const DECAY_FUNCTION: &str = "org.opensearch.index.query.functionscore.DecayFunctionBuilder";

/// `Float.toString`
pub(crate) fn float(value: f32) -> String {
    java_float_to_string(value)
}

/// `Double.toString`
pub(crate) fn double(value: f64) -> String {
    java_double_to_string(value)
}

/// `Object.toString` of a class whose identity depends on `parts`.
fn identity(class: &str, parts: &impl std::fmt::Debug) -> String {
    let mut hasher = std::hash::DefaultHasher::new();
    format!("{parts:?}").hash(&mut hasher);
    format!("{class}@{:x}", hasher.finish() as u32)
}

/// Text of an automaton query, which shows no pattern.
pub(super) fn automaton(field: &str, pattern: &str) -> String {
    let automaton = identity("org.apache.lucene.util.automaton.Automaton", &pattern);
    format!("{field}:AutomatonQuery {{\n{automaton}}}")
}

impl Node {
    /// The text of the query.
    #[must_use]
    pub fn text(&self) -> String {
        match self {
            Self::Bool { clauses, required } => {
                let text = clauses
                    .iter()
                    .map(|(occur, query)| {
                        let sign = match occur {
                            Occur::Must => "+",
                            Occur::Filter => "#",
                            Occur::Should => "",
                            Occur::MustNot => "-",
                        };
                        format!("{sign}{}", query.text_in_parentheses())
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                if *required > 0 {
                    format!("({text})~{required}")
                } else {
                    text
                }
            }
            Self::DisMax {
                queries,
                tie_breaker,
            } => {
                let text = queries
                    .iter()
                    .map(Self::text_in_parentheses)
                    .collect::<Vec<_>>()
                    .join(" | ");
                if *tie_breaker == 0.0 {
                    format!("({text})")
                } else {
                    format!("({text})~{}", float(*tie_breaker))
                }
            }
            Self::Constant(q) => format!("ConstantScore({})", q.text()),
            Self::Boost(q, boost) => format!("({})^{}", q.text(), float(*boost)),
            Self::All(true) => {
                "ApproximateScoreQuery(originalQuery=*:*, approximationQuery=Approximate(*:*))"
                    .to_owned()
            }
            Self::All(false) => "*:*".to_owned(),
            Self::Nothing(reason) => format!("MatchNoDocsQuery(\"{reason}\")"),
            Self::Never(reason) => format!("MatchNoDocsWithoutRewriteQuery({reason})"),
            Self::NotNested => "FieldExistsQuery [field=_primary_term]".to_owned(),
            Self::Term {
                field, term, shown, ..
            } => format!("{field}:{}", shown.as_deref().unwrap_or(term)),
            Self::Blended { terms, .. } => {
                let terms = terms
                    .iter()
                    .map(|(field, term, boost)| {
                        if *boost == 1.0 {
                            format!("{field}:{term}")
                        } else {
                            format!("{field}:{term}^{}", float(*boost))
                        }
                    })
                    .collect::<Vec<_>>();
                format!("blended(terms:[{}])", terms.join(", "))
            }
            Self::Synonym { field, terms } => {
                let terms: Vec<String> = terms.iter().map(|t| format!("{field}:{t}")).collect();
                format!("Synonym({})", terms.join(" "))
            }
            Self::Phrase(phrase) => phrase.text(),
            Self::Leaf(leaf) => leaf.text.clone(),
            Self::Span { expanded, .. } => span_text(expanded),
            Self::Intervals { query, source } => format!("{}:{source}", query.field),
            Self::Combined { term, fields, .. } => {
                let fields = fields
                    .iter()
                    .map(|(field, boost)| {
                        if *boost == 1.0 {
                            field.clone()
                        } else {
                            format!("{field}^{}", float(*boost))
                        }
                    })
                    .collect::<Vec<_>>();
                format!("CombinedFieldQuery(({})({term}))", fields.join(" "))
            }
            Self::Feature {
                field,
                feature,
                function,
            } => format!(
                "FeatureQuery(field={field}, feature={feature}, function={})",
                feature_function_text(function)
            ),
            Self::Distance { query, nanos } => distance_text(query, *nanos),
            Self::Covering { query, terms } => {
                let terms: Vec<String> = terms.iter().map(Self::text).collect();
                let minimum = match (
                    &query.minimum_should_match_field,
                    &query.minimum_should_match_script,
                ) {
                    (Some(field), _) => format!("long({field})"),
                    (None, Some(script)) => {
                        // The number of terms is not a parameter of the request.
                        let mut script = script.clone();
                        script.params.remove("num_terms");
                        format!("script({})", script_text(&script))
                    }
                    (None, None) => String::new(),
                };
                format!(
                    "CoveringQuery(queries=[{}], minimumNumberMatch={minimum})",
                    terms.join(", ")
                )
            }
            Self::FunctionScore { query, inner, .. } => format!(
                "function score ({}, functions: [{}])",
                inner.text(),
                functions_text(query)
            ),
            Self::ScriptScore { query, inner } => format!(
                "script_score ({}, script: {{{}}}",
                inner.text(),
                script_text(&query.script)
            ),
            Self::Sltr { query, .. } => format!(
                "sltr(model={:?}, featureset={:?})",
                query.request.model, query.request.featureset
            ),
            Self::Boosting {
                query,
                positive,
                negative_text,
                ..
            } => format!(
                "FunctionScoreQuery({}, scored by boost(queryboost(score({negative_text}))^{}))",
                positive.text(),
                float(query.negative_boost)
            ),
            Self::Nested { inner, .. } => {
                format!("ToParentBlockJoinQuery ({})", inner.text())
            }
            Self::HasChild { query, inner, join } => join_text(
                join,
                query.resolved.is_some(),
                (query.min_children.max(1), query.max_children),
                inner,
            ),
            Self::HasParent { query, inner, join } => {
                join_text(join, query.resolved.is_some(), (1, None), inner)
            }
            Self::Other { text, .. } => text.clone(),
            Self::Hidden => "MatchNoDocsQuery(\"User requested \"match_none\" query.\")".to_owned(),
        }
    }

    fn text_in_parentheses(&self) -> String {
        match self {
            Self::Bool { .. } => format!("({})", self.text()),
            _ => self.text(),
        }
    }
}

/// The join query, which finds its documents before the search runs.
fn join_text(
    (field, filter): &(String, String),
    resolved: bool,
    (min, max): (u32, Option<u32>),
    inner: &Node,
) -> String {
    if !resolved {
        return format!("LateParsingQuery {{joinField={field}}}");
    }
    let max = max.unwrap_or(i32::MAX as u32);
    format!(
        "GlobalOrdinalsQuery{{joinField={field},min={min},max={max},fromQuery=+{} #{filter}}}",
        inner.text_in_parentheses()
    )
}

impl Phrase {
    fn text(&self) -> String {
        let last = self.positions.len().saturating_sub(1);
        let mut out = Vec::new();
        let mut next = self.positions.first().map_or(0, |(at, _)| *at);
        for (index, (at, terms)) in self.positions.iter().enumerate() {
            while next < *at {
                out.push("?".to_owned());
                next += 1;
            }
            next = at + 1;
            let star = if self.prefix.is_some() && index == last {
                "*"
            } else {
                ""
            };
            out.push(match terms.as_slice() {
                [term] => format!("{term}{star}"),
                terms => {
                    let terms: Vec<String> = terms.iter().map(|t| format!("{t}{star}")).collect();
                    format!("({})", terms.join(" "))
                }
            });
        }
        let slop = if self.slop > 0 {
            format!("~{}", self.slop)
        } else {
            String::new()
        };
        format!("{}:\"{}\"{slop}", self.field, out.join(" "))
    }
}

/// `Script.toString`
pub(crate) fn script_text(script: &ScriptSpec) -> String {
    let params: Vec<String> = script
        .params
        .iter()
        .map(|(name, value)| format!("{name}={}", param_text(value)))
        .collect();
    format!(
        "Script{{type=inline, lang='{}', idOrCode='{}', options={{}}, params={{{}}}}}",
        script.lang,
        script.source,
        params.join(", ")
    )
}

fn param_text(value: &ScriptParam) -> String {
    match value {
        ScriptParam::Null => "null".to_owned(),
        ScriptParam::Bool(v) => v.to_string(),
        ScriptParam::Int(v) => v.to_string(),
        ScriptParam::Float(v) => double(*v),
        ScriptParam::String(v) => v.clone(),
        other => format!("{other:?}"),
    }
}

fn functions_text(query: &FunctionScoreQuery) -> String {
    query
        .functions
        .iter()
        .map(|f| format!("{{{}}}", function_text(f)))
        .collect()
}

fn function_text(function: &ScoreFunction) -> String {
    if function.filter.is_some() {
        return identity(
            &format!("{LUCENE_FUNCTION}.FunctionScoreQuery$FilterScoreFunction"),
            function,
        );
    }
    match &function.kind {
        Some(kind) if function.weight.is_none() => match kind {
            ScoreFunctionKind::RandomScore(f) => {
                identity(&format!("{LUCENE_FUNCTION}.RandomScoreFunction"), f)
            }
            ScoreFunctionKind::FieldValueFactor(f) => {
                identity(&format!("{LUCENE_FUNCTION}.FieldValueFactorFunction"), f)
            }
            ScoreFunctionKind::Decay(f) => {
                let kind = if f.geo_origin.is_some() {
                    "GeoFieldDataScoreFunction"
                } else {
                    "NumericFieldDataScoreFunction"
                };
                identity(&format!("{DECAY_FUNCTION}${kind}"), f)
            }
            ScoreFunctionKind::ScriptScore(script) => format!("script{}", script_text(script)),
        },
        _ => identity(&format!("{LUCENE_FUNCTION}.WeightFactorFunction"), function),
    }
}

/// Text of the curve of a `rank_feature` query.
pub(crate) fn feature_function_text(function: &RankFeatureFunction) -> String {
    match function {
        RankFeatureFunction::Saturation { pivot } => {
            format!("SaturationFunction(pivot={})", float(*pivot as f32))
        }
        RankFeatureFunction::SaturationAuto => "SaturationFunction(pivot=null)".to_owned(),
        RankFeatureFunction::Log { scaling_factor } => {
            format!(
                "LogFunction(scalingFactor={})",
                float(*scaling_factor as f32)
            )
        }
        RankFeatureFunction::Sigmoid { pivot, exponent } => format!(
            "SigmoidFunction(pivot={}, a={})",
            float(*pivot as f32),
            float(*exponent as f32)
        ),
        RankFeatureFunction::Linear => "LinearFunction".to_owned(),
    }
}

/// Origin and pivot of a query on a date, in the unit of the field.
pub(crate) fn distance_numbers(millis: i64, pivot: f64, nanos: bool) -> (i64, i64) {
    if nanos {
        (
            millis.saturating_mul(1_000_000).saturating_add(999_999),
            (pivot as i64).saturating_mul(1_000_000),
        )
    } else {
        (millis, pivot as i64)
    }
}

fn distance_text(q: &DistanceFeatureQuery, nanos: bool) -> String {
    use quorix_query::DistanceOrigin;
    match &q.origin {
        DistanceOrigin::DateMillis(millis) => {
            let (origin, pivot) = distance_numbers(*millis, q.pivot, nanos);
            format!("LongDistanceFeatureQuery(field=,origin={origin},pivotDistance={pivot})")
        }
        DistanceOrigin::Number(origin) => format!(
            "LongDistanceFeatureQuery(field=,origin={},pivotDistance={})",
            *origin as i64, q.pivot as i64
        ),
        DistanceOrigin::GeoPoint(p) => format!(
            "LatLonPointDistanceFeatureQuery(field=,originLat={},originLon={},pivotDistance={})",
            double(p.lat),
            double(p.lon),
            double(q.pivot)
        ),
    }
}

/// `SpanQuery.toString`; the boost of the whole query is not part of it.
pub(crate) fn span_text(q: &SpanQuery) -> String {
    let list = |clauses: &[SpanQuery]| clauses.iter().map(span_text).collect::<Vec<_>>().join(", ");
    match q {
        SpanQuery::Term(q) => format!("{}:{}", q.field, q.value),
        SpanQuery::Near(q) => {
            format!(
                "spanNear([{}], {}, {})",
                list(&q.clauses),
                q.slop,
                q.in_order
            )
        }
        SpanQuery::Or(q) => format!("spanOr([{}])", list(&q.clauses)),
        SpanQuery::Not(q) => format!(
            "spanNot({}, {}, {}, {})",
            span_text(&q.include),
            span_text(&q.exclude),
            q.pre,
            q.post
        ),
        SpanQuery::First(q) => format!("spanFirst({}, {})", span_text(&q.inner), q.end),
        SpanQuery::Multi(q) => {
            let inner = match &*q.inner {
                Query::Prefix(p) => format!("{}:{}*", p.field, p.value),
                Query::Wildcard(p) => format!("{}:{}", p.field, p.value),
                Query::Regexp(p) => format!("{}:/{}/", p.field, p.value),
                Query::Fuzzy(p) => fuzzy_text(&p.field, &p.value, p.fuzziness),
                _ => String::new(),
            };
            format!("SpanMultiTermQueryWrapper({inner})")
        }
        SpanQuery::Containing(q) => format!(
            "SpanContaining({}, {})",
            span_text(&q.big),
            span_text(&q.little)
        ),
        SpanQuery::Within(q) => format!(
            "SpanWithin({}, {})",
            span_text(&q.big),
            span_text(&q.little)
        ),
        SpanQuery::FieldMasking(q) => format!("mask({}) as {}", span_text(&q.inner), q.field),
    }
}

/// `FuzzyQuery.toString`
pub(super) fn fuzzy_text(field: &str, term: &str, fuzziness: quorix_query::Fuzziness) -> String {
    format!(
        "{field}:{term}~{}",
        fuzziness.resolve_max_edits(term.chars().count())
    )
}

/// `IntervalsSource.toString` of a rule.
pub(crate) fn interval_text(
    rule: &IntervalRule,
    analyzers: &AnalyzerRegistry,
    analyzer: &str,
) -> String {
    let combined = |parts: Vec<String>, ordered: bool, no_overlap: bool, max_gaps: i32| {
        if let [only] = parts.as_slice() {
            return only.clone();
        }
        let text = if ordered {
            if max_gaps == 0 {
                return format!("BLOCK({})", parts.join(","));
            }
            format!("ORDERED({})", parts.join(","))
        } else if no_overlap && parts.len() == 2 {
            format!("or(ORDERED({1},{0}),ORDERED({0},{1}))", parts[0], parts[1])
        } else {
            format!("UNORDERED({})", parts.join(","))
        };
        if max_gaps >= 0 {
            format!("MAXGAPS/{max_gaps}({text})")
        } else {
            text
        }
    };
    let filtered = |text: String, filter: Option<&IntervalFilter>| match filter {
        None => text,
        Some(filter) => interval_filter_text(&text, filter, analyzers, analyzer),
    };
    match rule {
        IntervalRule::Match(r) => {
            let name = r.analyzer.as_deref().unwrap_or(analyzer);
            let terms = quorix_query::analyze_phrase_tokens(analyzers, name, &r.query)
                .map(|tokens| tokens.into_iter().map(|t| t.term).collect::<Vec<_>>())
                .unwrap_or_default();
            if terms.is_empty() {
                return "NOMATCH(No terms present in analyzed query [text])".to_owned();
            }
            let text = combined(terms, r.ordered, r.no_overlap, r.max_gaps);
            filtered(text, r.filter.as_deref())
        }
        IntervalRule::AllOf(r) => {
            let parts = r
                .intervals
                .iter()
                .map(|rule| interval_text(rule, analyzers, analyzer))
                .collect();
            let text = combined(parts, r.ordered, r.no_overlap, r.max_gaps);
            filtered(text, r.filter.as_deref())
        }
        IntervalRule::AnyOf(r) => {
            let parts: Vec<String> = r
                .intervals
                .iter()
                .map(|rule| interval_text(rule, analyzers, analyzer))
                .collect();
            filtered(format!("or({})", parts.join(",")), r.filter.as_deref())
        }
        IntervalRule::Prefix(r) => format!("MultiTerm({}*)", r.prefix),
        IntervalRule::Wildcard(r) => format!("MultiTerm({})", r.pattern),
        IntervalRule::Fuzzy(r) => format!("MultiTerm({})", r.term),
        IntervalRule::Regexp(r) => format!("MultiTerm({})", lucene_regexp_text(&r.pattern)),
    }
}

const MAX_REGEXP_TEXT_DEPTH: usize = 500;
const MAX_REGEXP_TEXT_REPEATS: usize = 256;

/// Formats a pattern the way Lucene's `RegExp.toString()` does (for example `fo.*` -> `"fo"(.)*`).
fn lucene_regexp_text(pattern: &str) -> String {
    let chars: Vec<char> = pattern.chars().collect();
    let mut parser = RegexpTextParser {
        chars: &chars,
        pos: 0,
        depth: 0,
    };
    parser.parse_union().unwrap_or_else(|| pattern.to_owned())
}

struct RegexpTextParser<'a> {
    chars: &'a [char],
    pos: usize,
    depth: usize,
}

impl RegexpTextParser<'_> {
    fn with_depth(&mut self, f: impl FnOnce(&mut Self) -> Option<String>) -> Option<String> {
        if self.depth >= MAX_REGEXP_TEXT_DEPTH {
            return None;
        }
        self.depth += 1;
        let res = f(self);
        self.depth -= 1;
        res
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += 1;
        Some(ch)
    }

    fn parse_union(&mut self) -> Option<String> {
        let mut left = self.parse_intersection()?;
        while self.peek() == Some('|') {
            self.bump();
            let right = self.parse_intersection()?;
            left = format!("({left}|{right})");
        }
        Some(left)
    }

    fn parse_intersection(&mut self) -> Option<String> {
        let mut left = self.parse_concat()?;
        while self.peek() == Some('&') {
            self.bump();
            let right = self.parse_concat()?;
            left = format!("({left}&{right})");
        }
        Some(left)
    }

    fn parse_concat(&mut self) -> Option<String> {
        let mut out = String::new();
        let mut literal = String::new();
        let flush = |literal: &mut String, out: &mut String| {
            if !literal.is_empty() {
                if literal.chars().count() == 1 {
                    out.push('\\');
                    out.push_str(literal);
                } else {
                    out.push('"');
                    out.push_str(literal);
                    out.push('"');
                }
                literal.clear();
            }
        };
        while let Some(ch) = self.peek() {
            if matches!(ch, '|' | '&' | ')') {
                break;
            }
            if let Some(single) = self.try_single_char_atom() {
                let repeated = format!("\\{single}");
                if let Some(wrapped) = self.apply_repeat(&repeated) {
                    flush(&mut literal, &mut out);
                    out.push_str(&wrapped);
                } else {
                    literal.push(single);
                }
            } else {
                flush(&mut literal, &mut out);
                let part = self.parse_complex_atom()?;
                if let Some(wrapped) = self.apply_repeat(&part) {
                    out.push_str(&wrapped);
                } else {
                    out.push_str(&part);
                }
            }
        }
        flush(&mut literal, &mut out);
        Some(out)
    }

    fn try_single_char_atom(&mut self) -> Option<char> {
        match self.peek()? {
            '\\' => {
                self.bump();
                self.bump()
            }
            '.' | '@' | '#' | '(' | '[' | '~' | '"' | '*' | '+' | '?' | '{' => None,
            ch => {
                self.bump();
                Some(ch)
            }
        }
    }

    fn parse_complex_atom(&mut self) -> Option<String> {
        match self.bump()? {
            '.' => Some(".".to_owned()),
            '@' => Some("@".to_owned()),
            '#' => Some("#".to_owned()),
            '(' => {
                let inner = self.with_depth(Self::parse_union)?;
                if self.bump()? != ')' {
                    return None;
                }
                Some(inner)
            }
            '"' => {
                let mut s = String::new();
                while let Some(ch) = self.bump() {
                    if ch == '"' {
                        return Some(format!("\"{s}\""));
                    }
                    s.push(ch);
                }
                None
            }
            '~' => {
                let inner = self.with_depth(Self::parse_complex_or_single)?;
                Some(format!("~({inner})"))
            }
            '[' => {
                let mut out = String::from("[");
                if self.peek() == Some('^') {
                    return None;
                }
                while let Some(ch) = self.bump() {
                    if ch == ']' {
                        out.push(']');
                        return Some(out);
                    }
                    let start = if ch == '\\' { self.bump()? } else { ch };
                    out.push('\\');
                    out.push(start);
                    if self.peek() == Some('-') {
                        self.bump();
                        let end = match self.bump()? {
                            '\\' => self.bump()?,
                            other => other,
                        };
                        out.push('-');
                        out.push('\\');
                        out.push(end);
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn parse_complex_or_single(&mut self) -> Option<String> {
        if let Some(ch) = self.try_single_char_atom() {
            Some(format!("\\{ch}"))
        } else {
            self.parse_complex_atom()
        }
    }

    fn apply_repeat(&mut self, base: &str) -> Option<String> {
        let mut current: Option<String> = None;
        let mut count = 0usize;
        loop {
            count += 1;
            if count > MAX_REGEXP_TEXT_REPEATS {
                return None;
            }
            let next = match self.peek() {
                Some('?') => {
                    self.bump();
                    format!("({})?", current.as_deref().unwrap_or(base))
                }
                Some('*') => {
                    self.bump();
                    format!("({})*", current.as_deref().unwrap_or(base))
                }
                Some('+') => {
                    self.bump();
                    format!("({}){{1,}}", current.as_deref().unwrap_or(base))
                }
                Some('{') => {
                    self.bump();
                    let mut spec = String::new();
                    while let Some(ch) = self.bump() {
                        if ch == '}' {
                            break;
                        }
                        spec.push(ch);
                    }
                    let inner = current.as_deref().unwrap_or(base);
                    if let Some((min, max)) = spec.split_once(',') {
                        if max.is_empty() {
                            format!("({inner}){{{min},}}")
                        } else {
                            format!("({inner}){{{min},{max}}}")
                        }
                    } else {
                        format!("({inner}){{{spec},{spec}}}")
                    }
                }
                _ => return current,
            };
            current = Some(next);
        }
    }
}

fn interval_filter_text(
    source: &str,
    filter: &IntervalFilter,
    analyzers: &AnalyzerRegistry,
    analyzer: &str,
) -> String {
    let of = |rule: &IntervalRule| interval_text(rule, analyzers, analyzer);
    match filter {
        IntervalFilter::After(r) => format!(
            "CONTAINED_BY({source},EXTEND(FOLLOWING({}),0,2147483647))",
            of(r)
        ),
        IntervalFilter::Before(r) => format!(
            "CONTAINED_BY({source},EXTEND(PRECEDING({}),2147483647,0))",
            of(r)
        ),
        IntervalFilter::ContainedBy(r) => format!("CONTAINED_BY({source},{})", of(r)),
        IntervalFilter::Containing(r) => format!("CONTAINING({source},{})", of(r)),
        IntervalFilter::NotContainedBy(r) => format!("NOT_CONTAINED_BY({source},{})", of(r)),
        IntervalFilter::NotContaining(r) => format!("NOT_CONTAINING({source},{})", of(r)),
        IntervalFilter::Overlapping(r) => format!("OVERLAPPING({source},{})", of(r)),
        IntervalFilter::NotOverlapping(r) => format!("NON_OVERLAPPING({source},{})", of(r)),
        IntervalFilter::Script(script) => format!("FILTER({})({source})", script.source),
    }
}

#[cfg(test)]
mod depth_tests {
    use super::*;

    #[test]
    fn regexp_text_formatter_falls_back_on_deep_input() {
        let groups = format!("{}a{}", "(".repeat(20_000), ")".repeat(20_000));
        assert_eq!(lucene_regexp_text(&groups), groups);

        let repeats = format!("a{}", "?".repeat(20_000));
        assert_eq!(lucene_regexp_text(&repeats), repeats);
    }
}
