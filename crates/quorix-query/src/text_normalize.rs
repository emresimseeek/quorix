//! `query_string` and `simple_query_string` normalize the terms of wildcard, prefix, fuzzy,
//! regexp and range clauses with the search analyzer of a text field or the normalizer of a
//! keyword field, so `BA*` finds the term `bar` and `İST*` finds `istanbul` under Turkish rules.

use std::borrow::Cow;
use std::collections::HashMap;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::SecurityContext;
use quorix_index::SegmentReader;

use crate::dsl::{Query, RangeBound, RangeValue};
use crate::multi_field::analyze_unique_tokens;

enum FieldNormalization {
    None,
    /// Search analyzer with multi-term-aware token filters (e.g. Turkish lowercase, asciifolding).
    Analyzer(String),
    /// Fallback for analyzers that lowercase in their tokenizer (e.g. `lowercase` analyzer).
    Lowercase,
    /// Keyword normalizer filter chain (e.g. `lowercase,asciifolding`).
    Filters(String),
}

impl FieldNormalization {
    fn apply<'a>(&self, text: &'a str, analyzers: &AnalyzerRegistry) -> Cow<'a, str> {
        match self {
            Self::None => Cow::Borrowed(text),
            Self::Analyzer(name) => {
                if let Some(analyzer) = analyzers.get(name) {
                    let norm = analyzer.normalize_term(text);
                    if norm == text {
                        Cow::Borrowed(text)
                    } else {
                        Cow::Owned(norm)
                    }
                } else {
                    Cow::Borrowed(text)
                }
            }
            Self::Lowercase => Cow::Owned(text.to_lowercase()),
            Self::Filters(filters) => {
                quorix_index::apply_normalizer_filters(filters, Cow::Borrowed(text))
            }
        }
    }

    fn apply_wildcard<'a>(&self, pattern: &'a str, analyzers: &AnalyzerRegistry) -> Cow<'a, str> {
        match self {
            Self::None => Cow::Borrowed(pattern),
            Self::Filters(filters) => {
                crate::typed_lower::normalize_wildcard_pattern(pattern, filters)
            }
            _ => normalize_pattern_with(pattern, false, |chunk| {
                self.apply(chunk, analyzers).into_owned()
            }),
        }
    }

    fn apply_regexp<'a>(&self, pattern: &'a str, analyzers: &AnalyzerRegistry) -> Cow<'a, str> {
        match self {
            Self::None => Cow::Borrowed(pattern),
            _ => normalize_pattern_with(pattern, true, |chunk| {
                self.apply(chunk, analyzers).into_owned()
            }),
        }
    }
}

/// Normalizes literal runs inside a wildcard or regexp pattern while leaving escapes and
/// metacharacters untouched so `İST*` becomes `ist*` and `IŞ.*` becomes `ış.*`.
pub(crate) fn normalize_pattern_with<'a>(
    pattern: &'a str,
    is_regex: bool,
    mut norm_chunk: impl FnMut(&str) -> String,
) -> Cow<'a, str> {
    let bytes = pattern.as_bytes();
    let mut out = String::with_capacity(pattern.len());
    let mut changed = false;
    let mut run_start = 0_usize;
    let mut i = 0_usize;

    let mut flush = |chunk: &str, out: &mut String, changed: &mut bool| {
        if !chunk.is_empty() {
            let norm = norm_chunk(chunk);
            if norm != chunk {
                *changed = true;
            }
            out.push_str(&norm);
        }
    };

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            flush(&pattern[run_start..i], &mut out, &mut changed);
            let mut end = if i + 1 < bytes.len() {
                let ch = pattern[i + 1..].chars().next().map_or(0, char::len_utf8);
                i + 1 + ch
            } else {
                bytes.len()
            };
            // Keep Unicode property escapes such as `\p{Lu}` intact in regex patterns.
            if is_regex
                && i + 1 < bytes.len()
                && matches!(bytes[i + 1], b'p' | b'P')
                && end < bytes.len()
                && bytes[end] == b'{'
                && let Some(rel) = pattern[end..].find('}')
            {
                end += rel + 1;
            }
            out.push_str(&pattern[i..end]);
            i = end;
            run_start = i;
            continue;
        }
        let is_meta = if is_regex {
            matches!(
                b,
                b'.' | b'*'
                    | b'+'
                    | b'?'
                    | b'^'
                    | b'$'
                    | b'('
                    | b')'
                    | b'['
                    | b']'
                    | b'{'
                    | b'}'
                    | b'|'
                    | b'-'
            )
        } else {
            matches!(b, b'*' | b'?')
        };
        if is_meta {
            flush(&pattern[run_start..i], &mut out, &mut changed);
            out.push(b as char);
            i += 1;
            run_start = i;
        } else {
            i += 1;
        }
    }
    flush(&pattern[run_start..], &mut out, &mut changed);
    if changed {
        Cow::Owned(out)
    } else {
        Cow::Borrowed(pattern)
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

    fn rule_for_analyzer(&self, name: &str) -> FieldNormalization {
        if let Some(analyzer) = self.analyzers.get(name)
            && analyzer.has_multi_term_aware_filter()
        {
            return FieldNormalization::Analyzer(name.to_owned());
        }
        let lowercases = analyze_unique_tokens(self.analyzers, name, "AbC")
            .is_ok_and(|tokens| tokens == ["abc"]);
        if lowercases {
            FieldNormalization::Lowercase
        } else {
            FieldNormalization::None
        }
    }

    fn compute_rule(&self, field: &str) -> FieldNormalization {
        // Explicit `analyzer` parameter overrides field settings.
        if let Some(name) = self.forced {
            return self.rule_for_analyzer(name);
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
        match name {
            Some(name) => self.rule_for_analyzer(&name),
            None => FieldNormalization::None,
        }
    }

    fn bound(&mut self, field: &str, bound: &mut RangeBound) {
        if let RangeBound::Included(RangeValue::Keyword(text))
        | RangeBound::Excluded(RangeValue::Keyword(text)) = bound
        {
            let analyzers = self.analyzers;
            let norm = self.rule_for(field).apply(text, analyzers);
            if let Cow::Owned(owned) = norm {
                *text = owned;
            }
        }
    }

    #[allow(clippy::collapsible_if)]
    fn walk(&mut self, query: &mut Query) {
        let analyzers = self.analyzers;
        match query {
            Query::Wildcard(q) => {
                let rule = self.rule_for(&q.field);
                if matches!(rule, FieldNormalization::Filters(_)) || !q.case_insensitive {
                    if let Cow::Owned(owned) = rule.apply_wildcard(&q.value, analyzers) {
                        q.value = owned;
                    }
                }
            }
            Query::Regexp(q) => {
                let rule = self.rule_for(&q.field);
                if !matches!(rule, FieldNormalization::None)
                    && let Cow::Owned(owned) = rule.apply_regexp(&q.value, analyzers)
                {
                    q.value = owned;
                }
            }
            Query::Prefix(q) => {
                if let Cow::Owned(owned) = self.rule_for(&q.field).apply(&q.value, analyzers) {
                    q.value = owned;
                }
            }
            Query::Fuzzy(q) => {
                if let Cow::Owned(owned) = self.rule_for(&q.field).apply(&q.value, analyzers) {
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use quorix_analysis::{Analyzer, AsciiFoldingFilter, IcuLowercaseFilter, StandardTokenizer};

    use super::*;
    use crate::automaton::{Fuzziness, RegexpFlags, RewriteMode};
    use crate::dsl::{FuzzyQuery, PrefixQuery, RegexpQuery, WildcardQuery};

    fn registry_with_tr() -> AnalyzerRegistry {
        let mut reg = AnalyzerRegistry::with_builtins();
        let tr = Analyzer::builder(StandardTokenizer::new())
            .token_filter(IcuLowercaseFilter::turkish())
            .build();
        reg.register_analyzer("tr_custom", Arc::new(tr));
        let tr_ascii = Analyzer::builder(StandardTokenizer::new())
            .token_filter(IcuLowercaseFilter::turkish())
            .token_filter(AsciiFoldingFilter::new())
            .build();
        reg.register_analyzer("tr_ascii", Arc::new(tr_ascii));
        reg
    }

    #[test]
    fn turkish_multi_term_normalization_preserves_dot_and_folds_ascii() {
        let reg = registry_with_tr();
        let sec = SecurityContext::unrestricted();

        // Prefix İST -> ist, IŞ -> ış, ŞİR -> sir (tr_ascii)
        let mut q = Query::Prefix(PrefixQuery {
            field: "f".to_owned(),
            value: "İST".to_owned(),
            rewrite: RewriteMode::ConstantScore,
            boost: 1.0,
        });
        q = normalize_multi_term_clauses(q, Some("tr_custom"), &[], &sec, &reg);
        match q {
            Query::Prefix(p) => assert_eq!(p.value, "ist"),
            other => panic!("unexpected query: {other:?}"),
        }

        let mut q2 = Query::Prefix(PrefixQuery {
            field: "f".to_owned(),
            value: "IŞ".to_owned(),
            rewrite: RewriteMode::ConstantScore,
            boost: 1.0,
        });
        q2 = normalize_multi_term_clauses(q2, Some("tr_custom"), &[], &sec, &reg);
        match q2 {
            Query::Prefix(p) => assert_eq!(p.value, "ış"),
            other => panic!("unexpected query: {other:?}"),
        }

        let mut q3 = Query::Prefix(PrefixQuery {
            field: "f".to_owned(),
            value: "ŞİR".to_owned(),
            rewrite: RewriteMode::ConstantScore,
            boost: 1.0,
        });
        q3 = normalize_multi_term_clauses(q3, Some("tr_ascii"), &[], &sec, &reg);
        match q3 {
            Query::Prefix(p) => assert_eq!(p.value, "sir"),
            other => panic!("unexpected query: {other:?}"),
        }

        // Wildcard İST* -> ist*
        let mut q4 = Query::Wildcard(WildcardQuery {
            field: "f".to_owned(),
            value: "İST*".to_owned(),
            case_insensitive: false,
            rewrite: RewriteMode::ConstantScore,
            max_determinized_states: 10_000,
            boost: 1.0,
        });
        q4 = normalize_multi_term_clauses(q4, Some("tr_custom"), &[], &sec, &reg);
        match q4 {
            Query::Wildcard(w) => assert_eq!(w.value, "ist*"),
            other => panic!("unexpected query: {other:?}"),
        }

        // Fuzzy İSTANBL -> istanbl
        let mut q5 = Query::Fuzzy(FuzzyQuery {
            field: "f".to_owned(),
            value: "İSTANBL".to_owned(),
            fuzziness: Fuzziness::EditDistance(1),
            prefix_length: 0,
            max_expansions: 50,
            transpositions: true,
            rewrite: RewriteMode::ConstantScore,
            boost: 1.0,
        });
        q5 = normalize_multi_term_clauses(q5, Some("tr_custom"), &[], &sec, &reg);
        match q5 {
            Query::Fuzzy(f) => assert_eq!(f.value, "istanbl"),
            other => panic!("unexpected query: {other:?}"),
        }

        // Regexp /IŞ.*/ -> /ış.*/ and stays case-sensitive
        let mut q6 = Query::Regexp(RegexpQuery {
            field: "f".to_owned(),
            value: "IŞ.*".to_owned(),
            flags: RegexpFlags::ALL,
            case_insensitive: false,
            max_determinized_states: 10_000,
            rewrite: RewriteMode::ConstantScore,
            boost: 1.0,
        });
        q6 = normalize_multi_term_clauses(q6, Some("tr_custom"), &[], &sec, &reg);
        match q6 {
            Query::Regexp(r) => {
                assert_eq!(r.value, "ış.*");
                assert!(!r.case_insensitive);
            }
            other => panic!("unexpected query: {other:?}"),
        }
    }
}
