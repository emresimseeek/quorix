//! Renders a parsed query as the Lucene query string OpenSearch returns from
//! `_validate/query?explain=true` (`t:fox t:dog`, `+k:a #k:b`, `i:[2 TO 5]`).

use quorix_analysis::{AnalyzeRequest, AnalyzeText, AnalyzerRegistry};
use quorix_common::{FieldType, IndexMetadata};
use quorix_query::dsl::ast::{
    BoolQuery, MatchOperator, Query, RangeBound, RangeQuery, RangeValue, TermValue,
};

/// Per-index context for rendering: analyzers and field types decide how a clause prints.
pub(crate) struct LuceneRender<'a> {
    pub registry: &'a AnalyzerRegistry,
    pub meta: Option<&'a IndexMetadata>,
}

impl LuceneRender<'_> {
    /// Returns the Lucene string of `query`, or `None` when its kind has no rendering here.
    pub(crate) fn render(&self, query: &Query) -> Option<String> {
        Some(match query {
            Query::MatchAll(q) => with_boost("*:*".to_owned(), q.boost),
            Query::Term(q) => {
                let text = match &q.value {
                    TermValue::String(s) => s.clone(),
                    TermValue::Int(v) => v.to_string(),
                    TermValue::Uint(v) => v.to_string(),
                    TermValue::Float(v) => java_double(*v),
                    TermValue::Bool(b) => b.to_string(),
                };
                with_boost(self.term_clause(&q.field, &text), q.boost)
            }
            Query::Terms(q) => {
                let values: Vec<String> = q
                    .values
                    .iter()
                    .map(|v| match v {
                        TermValue::String(s) => s.clone(),
                        TermValue::Int(i) => i.to_string(),
                        TermValue::Uint(u) => u.to_string(),
                        TermValue::Float(f) => java_double(*f),
                        TermValue::Bool(b) => b.to_string(),
                    })
                    .collect();
                if self.is_numeric(&q.field) {
                    let clauses: Vec<String> = values
                        .iter()
                        .map(|v| self.term_clause(&q.field, v))
                        .collect();
                    with_boost(format!("({})", clauses.join(" ")), q.boost)
                } else {
                    with_boost(format!("{}:({})", q.field, values.join(" ")), q.boost)
                }
            }
            Query::Exists(q) => {
                with_boost(format!("FieldExistsQuery [field={}]", q.field), q.boost)
            }
            Query::Prefix(q) => with_boost(format!("{}:{}*", q.field, q.value), q.boost),
            Query::Wildcard(q) => with_boost(format!("{}:{}", q.field, q.value), q.boost),
            Query::Regexp(q) => with_boost(format!("{}:/{}/", q.field, q.value), q.boost),
            Query::Range(q) => with_boost(self.range(q), q.boost),
            Query::Match(q) => {
                let tokens = self.tokens(&q.field, &q.query, q.analyzer.as_deref());
                let and = matches!(q.operator, MatchOperator::And);
                let parts: Vec<String> = tokens
                    .iter()
                    .map(|t| {
                        let clause = self.term_clause(&q.field, t);
                        if and && tokens.len() > 1 {
                            format!("+{clause}")
                        } else {
                            clause
                        }
                    })
                    .collect();
                if parts.is_empty() {
                    return None;
                }
                with_boost(parts.join(" "), q.boost)
            }
            Query::MatchPhrase(q) => {
                let tokens = self.tokens(&q.field, &q.query, q.analyzer.as_deref());
                if tokens.is_empty() {
                    return None;
                }
                let base = if tokens.len() == 1 {
                    self.term_clause(&q.field, &tokens[0])
                } else {
                    let slop = if q.slop > 0 {
                        format!("~{}", q.slop)
                    } else {
                        String::new()
                    };
                    format!("{}:\"{}\"{slop}", q.field, tokens.join(" "))
                };
                with_boost(base, q.boost)
            }
            Query::MatchPhrasePrefix(q) => {
                let positioned = self.tokens_positioned(&q.field, &q.query, q.analyzer.as_deref());
                let mut slots: Vec<Vec<String>> = Vec::new();
                let mut last_pos = None;
                for (text, pos) in positioned {
                    if last_pos == Some(pos) {
                        if let Some(slot) = slots.last_mut() {
                            slot.push(text);
                        }
                    } else {
                        slots.push(vec![text]);
                        last_pos = Some(pos);
                    }
                }
                let count = slots.len();
                if count == 0 {
                    return None;
                }
                let parts: Vec<String> = slots
                    .iter()
                    .enumerate()
                    .map(|(i, terms)| {
                        let last = i + 1 == count;
                        let shown: Vec<String> = terms
                            .iter()
                            .map(|t| if last { format!("{t}*") } else { t.clone() })
                            .collect();
                        if shown.len() > 1 {
                            format!("({})", shown.join(" "))
                        } else {
                            shown.concat()
                        }
                    })
                    .collect();
                let slop = if q.slop > 0 {
                    format!("~{}", q.slop)
                } else {
                    String::new()
                };
                with_boost(
                    format!("{}:\"{}\"{slop}", q.field, parts.join(" ")),
                    q.boost,
                )
            }
            Query::ConstantScore(q) => {
                let inner = self.render(&q.filter)?;
                with_boost(format!("ConstantScore({inner})"), q.boost)
            }
            Query::Bool(q) => self.bool_query(q)?,
            _ => return None,
        })
    }

    fn bool_query(&self, q: &BoolQuery) -> Option<String> {
        let mut parts: Vec<String> = Vec::new();
        for (prefix, clauses) in [
            ("+", &q.must),
            ("#", &q.filter),
            ("", &q.should),
            ("-", &q.must_not),
        ] {
            for clause in clauses {
                let inner = self.render(clause)?;
                let nested = matches!(clause, Query::Bool(b) if bool_clause_count(b) > 0);
                parts.push(if nested {
                    format!("{prefix}({inner})")
                } else {
                    format!("{prefix}{inner}")
                });
            }
        }
        if parts.is_empty() {
            return Some(with_boost("*:*".to_owned(), q.boost));
        }
        Some(with_boost(parts.join(" "), q.boost))
    }

    fn range(&self, q: &RangeQuery) -> String {
        let numeric = self.is_numeric(&q.field);
        let (open, lo) = bound_text(&q.lower, numeric, true);
        let (close, hi) = bound_text(&q.upper, numeric, false);
        format!("{}:{open}{lo} TO {hi}{close}", q.field)
    }

    fn term_clause(&self, field: &str, text: &str) -> String {
        if self.is_numeric(field) {
            format!("{field}:[{text} TO {text}]")
        } else if matches!(self.field_type(field), Some(FieldType::Boolean)) {
            let flag = if text == "true" { "T" } else { "F" };
            format!("{field}:{flag}")
        } else {
            format!("{field}:{text}")
        }
    }

    fn field_type(&self, field: &str) -> Option<&FieldType> {
        self.meta?
            .mapping
            .get_field_path(field)
            .map(|f| &f.field_type)
    }

    fn is_numeric(&self, field: &str) -> bool {
        matches!(
            self.field_type(field),
            Some(
                FieldType::Byte
                    | FieldType::Short
                    | FieldType::Integer
                    | FieldType::Long
                    | FieldType::UnsignedLong
                    | FieldType::HalfFloat
                    | FieldType::Float
                    | FieldType::Double
                    | FieldType::ScaledFloat
                    | FieldType::Date
                    | FieldType::DateNanos
            )
        )
    }

    /// Like [`Self::tokens`], with the position of every token.
    fn tokens_positioned(
        &self,
        field: &str,
        text: &str,
        analyzer: Option<&str>,
    ) -> Vec<(String, u32)> {
        let mapping = self.meta.and_then(|m| m.mapping.get_field_path(field));
        let name = analyzer
            .map(str::to_owned)
            .or_else(|| mapping.and_then(|f| f.analyzer.clone()))
            .unwrap_or_else(|| "standard".to_owned());
        let request = AnalyzeRequest {
            text: Some(AnalyzeText::Single(text.to_owned())),
            analyzer: Some(name),
            tokenizer: None,
            filter: None,
            char_filter: None,
            field: None,
            normalizer: None,
            explain: Some(false),
            attributes: None,
        };
        match self.registry.analyze(&request) {
            Ok(resp) => resp
                .tokens
                .unwrap_or_default()
                .into_iter()
                .map(|t| (t.token, t.position))
                .collect(),
            Err(_) => vec![(text.to_owned(), 0)],
        }
    }

    /// Analyzes `text` with the field's analyzer; non-text fields keep the raw value.
    fn tokens(&self, field: &str, text: &str, analyzer: Option<&str>) -> Vec<String> {
        let mapping = self.meta.and_then(|m| m.mapping.get_field_path(field));
        let is_text = mapping.is_none_or(|f| {
            matches!(
                f.field_type,
                FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType
            )
        });
        if !is_text {
            return vec![text.to_owned()];
        }
        let name = analyzer
            .map(str::to_owned)
            .or_else(|| mapping.and_then(|f| f.analyzer.clone()))
            .unwrap_or_else(|| "standard".to_owned());
        let request = AnalyzeRequest {
            text: Some(AnalyzeText::Single(text.to_owned())),
            analyzer: Some(name),
            tokenizer: None,
            filter: None,
            char_filter: None,
            field: None,
            normalizer: None,
            explain: Some(false),
            attributes: None,
        };
        match self.registry.analyze(&request) {
            Ok(resp) => resp
                .tokens
                .unwrap_or_default()
                .into_iter()
                .map(|t| t.token)
                .collect(),
            Err(_) => vec![text.to_owned()],
        }
    }
}

fn bool_clause_count(q: &BoolQuery) -> usize {
    q.must.len() + q.filter.len() + q.should.len() + q.must_not.len()
}

fn bound_text(bound: &RangeBound, numeric: bool, lower: bool) -> (&'static str, String) {
    let bracket = |inclusive: bool| match (lower, inclusive) {
        (true, true) => "[",
        (true, false) => "{",
        (false, true) => "]",
        (false, false) => "}",
    };
    match bound {
        RangeBound::Unbounded => (bracket(true), "*".to_owned()),
        RangeBound::Included(v) => (bracket(true), range_value(v)),
        RangeBound::Excluded(v) => {
            // Numeric point ranges are rewritten to inclusive integer bounds by Lucene.
            if numeric && let RangeValue::Int(i) | RangeValue::DateMillis(i) = v {
                let shifted = if lower {
                    i.saturating_add(1)
                } else {
                    i.saturating_sub(1)
                };
                return (bracket(true), shifted.to_string());
            }
            (bracket(false), range_value(v))
        }
    }
}

fn range_value(v: &RangeValue) -> String {
    match v {
        RangeValue::Int(i) | RangeValue::DateMillis(i) => i.to_string(),
        RangeValue::Uint(u) => u.to_string(),
        RangeValue::Float(f) => java_double(*f),
        RangeValue::Keyword(s) => s.clone(),
    }
}

fn with_boost(text: String, boost: f32) -> String {
    if (boost - 1.0).abs() < f32::EPSILON {
        text
    } else {
        format!("({text})^{}", java_float(boost))
    }
}

fn java_float(v: f32) -> String {
    if v.fract() == 0.0 {
        format!("{v:.1}")
    } else {
        v.to_string()
    }
}

fn java_double(v: f64) -> String {
    if v.is_finite() && v.fract() == 0.0 && v.abs() < 1e7 {
        format!("{v:.1}")
    } else {
        v.to_string()
    }
}
