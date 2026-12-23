//! `query_string` and `simple_query_string` normalize the terms of wildcard, prefix, fuzzy and
//! range clauses with the search analyzer of the field, so `BA*` finds the term `bar` of a text
//! field. An analyzer that lowercases is the only normalization the built-in chains apply.

use std::collections::HashMap;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::SecurityContext;
use quorix_index::SegmentReader;

use crate::dsl::{Query, RangeBound, RangeValue};
use crate::multi_field::analyze_unique_tokens;

struct Normalizer<'a> {
    segments: &'a [&'a dyn SegmentReader],
    sec: &'a SecurityContext,
    analyzers: &'a AnalyzerRegistry,
    forced: Option<&'a str>,
    lowercases: HashMap<String, bool>,
}

impl Normalizer<'_> {
    /// Whether the terms of `field` are lowercased by its search analyzer. Only fields with an
    /// analyzer (text fields) are normalized; keyword fields keep their terms.
    fn lowercases(&mut self, field: &str) -> bool {
        if let Some(known) = self.lowercases.get(field) {
            return *known;
        }
        let name = self.forced.map(str::to_owned).or_else(|| {
            self.segments.iter().find_map(|seg| {
                let fid = seg.field_id_by_name(field, self.sec)?;
                seg.field_info(fid, self.sec)?.analyzer.clone()
            })
        });
        let lowercases = name.is_some_and(|name| {
            analyze_unique_tokens(self.analyzers, &name, "AbC")
                .is_ok_and(|tokens| tokens == ["abc"])
        });
        self.lowercases.insert(field.to_owned(), lowercases);
        lowercases
    }

    fn bound(&mut self, field: &str, bound: &mut RangeBound) {
        if let RangeBound::Included(RangeValue::Keyword(text))
        | RangeBound::Excluded(RangeValue::Keyword(text)) = bound
            && self.lowercases(field)
        {
            *text = text.to_lowercase();
        }
    }

    fn walk(&mut self, query: &mut Query) {
        match query {
            Query::Wildcard(q) if !q.case_insensitive && self.lowercases(&q.field) => {
                q.value = q.value.to_lowercase();
            }
            // A pattern keeps its escapes, so a regular expression matches without case instead.
            Query::Regexp(q) if self.lowercases(&q.field) => q.case_insensitive = true,
            Query::Prefix(q) if self.lowercases(&q.field) => q.value = q.value.to_lowercase(),
            Query::Fuzzy(q) if self.lowercases(&q.field) => q.value = q.value.to_lowercase(),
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

/// Lowercases the multi-term clauses of a parsed `query_string` over the fields whose search
/// analyzer lowercases. `forced` is the `analyzer` of the request, which applies to every field.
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
        lowercases: HashMap::new(),
    }
    .walk(&mut query);
    query
}
