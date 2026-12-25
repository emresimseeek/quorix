//! `query_string` and `simple_query_string` normalize the terms of wildcard, prefix, fuzzy,
//! regexp and range clauses with the search analyzer of a text field or the normalizer of a
//! keyword field, so `BA*` finds the term `bar`.

use std::borrow::Cow;
use std::collections::HashMap;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::SecurityContext;
use quorix_index::SegmentReader;

use crate::dsl::{Query, RangeBound, RangeValue};
use crate::multi_field::analyze_unique_tokens;

enum FieldNormalization {
    None,
    /// Search analyzer lowercases terms.
    Lowercase,
    /// Keyword normalizer filter chain (e.g. `lowercase,asciifolding`).
    Filters(String),
}

impl FieldNormalization {
    fn apply<'a>(&self, text: &'a str) -> Cow<'a, str> {
        match self {
            Self::None => Cow::Borrowed(text),
            Self::Lowercase => Cow::Owned(text.to_lowercase()),
            Self::Filters(filters) => {
                quorix_index::apply_normalizer_filters(filters, Cow::Borrowed(text))
            }
        }
    }

    fn lowercases(&self) -> bool {
        match self {
            Self::None => false,
            Self::Lowercase => true,
            Self::Filters(filters) => {
                quorix_index::apply_normalizer_filters(filters, Cow::Borrowed("AbC")) == "abc"
            }
        }
    }
}

struct Normalizer<'a> {
    segments: &'a [&'a dyn SegmentReader],
    sec: &'a SecurityContext,
    analyzers: &'a AnalyzerRegistry,
    forced: Option<&'a str>,
    cache: HashMap<String, FieldNormalization>,
}

impl Normalizer<'_> {
    fn rule_for(&mut self, field: &str) -> &FieldNormalization {
        if !self.cache.contains_key(field) {
            let rule = self.compute_rule(field);
            self.cache.insert(field.to_owned(), rule);
        }
        &self.cache[field]
    }

    fn compute_rule(&self, field: &str) -> FieldNormalization {
        // Explicit `analyzer` parameter overrides field settings.
        if let Some(name) = self.forced {
            let lowercases = analyze_unique_tokens(self.analyzers, name, "AbC")
                .is_ok_and(|tokens| tokens == ["abc"]);
            return if lowercases {
                FieldNormalization::Lowercase
            } else {
                FieldNormalization::None
            };
        }
        // Check keyword normalizer first.
        if let Some(filters) = self.segments.iter().find_map(|seg| {
            let fid = seg.field_id_by_name(field, self.sec)?;
            seg.keyword_normalizer(fid, self.sec)
        }) {
            return FieldNormalization::Filters(filters);
        }
        // Fall back to text search analyzer.
        let name = self.segments.iter().find_map(|seg| {
            let fid = seg.field_id_by_name(field, self.sec)?;
            seg.field_info(fid, self.sec)?.analyzer.clone()
        });
        let lowercases = name.is_some_and(|name| {
            analyze_unique_tokens(self.analyzers, &name, "AbC")
                .is_ok_and(|tokens| tokens == ["abc"])
        });
        if lowercases {
            FieldNormalization::Lowercase
        } else {
            FieldNormalization::None
        }
    }

    fn bound(&mut self, field: &str, bound: &mut RangeBound) {
        if let RangeBound::Included(RangeValue::Keyword(text))
        | RangeBound::Excluded(RangeValue::Keyword(text)) = bound
        {
            let norm = self.rule_for(field).apply(text);
            if let Cow::Owned(owned) = norm {
                *text = owned;
            }
        }
    }

    fn walk(&mut self, query: &mut Query) {
        match query {
            Query::Wildcard(q) => match self.rule_for(&q.field) {
                FieldNormalization::Filters(filters) => {
                    if let Cow::Owned(owned) =
                        crate::typed_lower::normalize_wildcard_pattern(&q.value, filters)
                    {
                        q.value = owned;
                    }
                }
                rule if !q.case_insensitive => {
                    if let Cow::Owned(owned) = rule.apply(&q.value) {
                        q.value = owned;
                    }
                }
                _ => {}
            },
            // A pattern keeps its escapes, so a regular expression matches without case instead.
            Query::Regexp(q) if self.rule_for(&q.field).lowercases() => q.case_insensitive = true,
            Query::Prefix(q) => {
                if let Cow::Owned(owned) = self.rule_for(&q.field).apply(&q.value) {
                    q.value = owned;
                }
            }
            Query::Fuzzy(q) => {
                if let Cow::Owned(owned) = self.rule_for(&q.field).apply(&q.value) {
                    q.value = owned;
                }
            }
            Query::Range(q) => {
                let field = q.field.clone();
                self.bound(&field, &mut q.lower);
                self.bound(&field, &mut q.upper);
            }
            Query::Bool(q) => {
                for list in [&mut q.must, &mut q.filter, &mut q.should, &mut q.must_not] {
                    list.iter_mut().for_each(|c| self.walk(c));
                }
            }
            Query::DisMax(q) => q.queries.iter_mut().for_each(|c| self.walk(c)),
            Query::ConstantScore(q) => self.walk(&mut q.filter),
            _ => {}
        }
    }
}

/// Normalizes the multi-term clauses of a parsed `query_string` or `simple_query_string` over
/// fields whose search analyzer or keyword normalizer transforms terms. `forced` is the `analyzer`
/// of the request, which applies to every field.
pub(crate) fn normalize_multi_term_clauses(
    mut query: Query,
    forced: Option<&str>,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> Query {
    Normalizer {
        segments,
        sec,
        analyzers,
        forced,
        cache: HashMap::new(),
    }
    .walk(&mut query);
    query
}
