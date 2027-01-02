//! Lucene `query_string` and error-tolerant `simple_query_string` lexers, parsers, and
//! fail-closed FLS field expansion.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks, zero JSON DOM
//! allocations). All segment field lookups flow through [`SegmentReader`] with
//! `&SecurityContext` so FLS-hidden fields are never exposed or queried.

use std::collections::{HashMap, HashSet};

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{FieldId, QuorixError, QuorixResult, SecurityContext};
use quorix_index::SegmentReader;

use crate::automaton::{
    DEFAULT_FUZZY_MAX_EXPANSIONS, DEFAULT_MAX_DETERMINIZED_STATES, Fuzziness, RegexpFlags,
    RewriteMode,
};
use crate::dsl::{
    BoolQuery, DisMaxQuery, ExistsQuery, FuzzyQuery, MatchAllQuery, MatchBoolPrefixQuery,
    MatchNoneQuery, MatchOperator, MatchPhrasePrefixQuery, MatchPhraseQuery, MatchQuery,
    MinimumShouldMatch, MultiMatchQuery, MultiMatchType, PrefixQuery, Query, QueryStringQuery,
    RangeBound, RangeQuery, RangeValue, RegexpQuery, SimpleQueryStringFlags,
    SimpleQueryStringQuery, WildcardQuery,
};
use crate::multi_field::{ResolvedField, parse_field_boost_spec};

/// Maximum recursion depth for parenthesized grouping in `query_string` and
/// `simple_query_string`.
pub const MAX_QUERY_STRING_DEPTH: usize = 64;

/// Maximum consecutive missing `FieldId` slots tolerated when probing `SegmentReader::field_info`.
const MAX_CONSECUTIVE_FIELD_MISSES: u32 = 128;

/// Hard upper bound on `FieldId` probing during wildcard/empty field expansion.
const MAX_FIELD_ID_SCAN: u32 = 4_096;

/// Parses a pipe-separated OpenSearch `simple_query_string.flags` string (e.g.
/// `"AND|OR|PREFIX"`, `"ALL"`, `"NONE"`).
pub fn parse_simple_query_string_flags(raw: &str) -> QuorixResult<SimpleQueryStringFlags> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(parsing_err("simple_query_string flags must not be empty"));
    }
    let mut bits = 0_u16;
    for part in trimmed.split('|') {
        let name = part.trim();
        let flag = match name.to_ascii_uppercase().as_str() {
            "ALL" => SimpleQueryStringFlags::ALL,
            "NONE" => SimpleQueryStringFlags::NONE,
            "AND" => SimpleQueryStringFlags::AND,
            "OR" => SimpleQueryStringFlags::OR,
            "NOT" => SimpleQueryStringFlags::NOT,
            "PREFIX" => SimpleQueryStringFlags::PREFIX,
            "PHRASE" => SimpleQueryStringFlags::PHRASE,
            "PRECEDENCE" => SimpleQueryStringFlags::PRECEDENCE,
            "ESCAPE" => SimpleQueryStringFlags::ESCAPE,
            "WHITESPACE" => SimpleQueryStringFlags::WHITESPACE,
            "FUZZY" => SimpleQueryStringFlags::FUZZY,
            "NEAR" => SimpleQueryStringFlags::NEAR,
            "SLOP" => SimpleQueryStringFlags::SLOP,
            other => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("unknown simple_query_string flag [{other}]"),
                });
            }
        };
        bits |= flag.bits();
    }
    Ok(SimpleQueryStringFlags::from_bits_truncate(bits))
}

/// UTF-8 safe glob matcher supporting `*` (zero or more chars) and `?` (exactly one char) for
/// field wildcard expansion. Runs in bounded O(n*m) worst-case without backtracking recursion.
#[must_use]
pub fn wildcard_match_field(pattern: &str, text: &str) -> bool {
    let pat: Vec<char> = pattern.chars().collect();
    let txt: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0_usize, 0_usize);
    let mut star_idx: Option<usize> = None;
    let mut match_idx = 0_usize;

    while ti < txt.len() {
        if pi < pat.len() && (pat[pi] == '?' || pat[pi] == txt[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == '*' {
            star_idx = Some(pi);
            match_idx = ti;
            pi += 1;
        } else if let Some(si) = star_idx {
            pi = si + 1;
            match_idx += 1;
            ti = match_idx;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == '*' {
        pi += 1;
    }
    pi == pat.len()
}

/// Enumerates all FLS-permitted fields present across `segments`.
fn list_permitted_fields(
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> Vec<(String, String, bool)> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<(String, String, bool)> = Vec::new();
    for seg in segments {
        for (name, _) in seg.constant_keywords(sec) {
            if seen.insert(name.clone()) {
                out.push((name, "constant_keyword".to_owned(), false));
            }
        }
        let mut misses = 0_u32;
        for id in 0..MAX_FIELD_ID_SCAN {
            if let Some(info) = seg.field_info(FieldId::new(id), sec) {
                misses = 0;
                // Internal fields are never reached by a name pattern or the default field list.
                if info.name.starts_with("_quorix_") {
                    continue;
                }
                if seen.insert(info.name.clone()) {
                    out.push((info.name.clone(), info.field_type.clone(), info.indexed));
                }
            } else {
                misses += 1;
                if misses >= MAX_CONSECUTIVE_FIELD_MISSES {
                    break;
                }
            }
        }
    }
    out
}

#[inline]
fn is_searchable_field_type(field_type: &str, indexed: bool) -> bool {
    indexed
        && matches!(
            field_type,
            "text" | "keyword" | "match_only_text" | "wildcard" | "boolean" | ""
        )
}

/// Expands `fields` / `default_field` specifications (supporting `field^boost` and `*`/`?`
/// wildcards) fail-closed against FLS-permitted fields in `segments`.
pub fn expand_query_string_fields(
    fields: &[String],
    default_field: Option<&str>,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> QuorixResult<Vec<ResolvedField>> {
    let owned_specs: Vec<String>;
    let specs: &[String] = if !fields.is_empty() {
        fields
    } else if let Some(df) = default_field {
        if df == "*" {
            &[]
        } else {
            owned_specs = vec![df.to_owned()];
            &owned_specs
        }
    } else {
        &[]
    };

    let mut order: Vec<String> = Vec::new();
    let mut boosts: HashMap<String, f32> = HashMap::new();
    let mut insert_field = |name: String, boost: f32| {
        if let Some(existing) = boosts.get_mut(&name) {
            if boost > *existing {
                *existing = boost;
            }
        } else {
            boosts.insert(name.clone(), boost);
            order.push(name);
        }
    };

    let has_prefix_field = |parent: &str| -> bool {
        let prefix_name = format!("{parent}{}", quorix_index::INDEX_PREFIX_SUFFIX);
        segments.iter().any(|seg| {
            seg.field_id_by_name(&prefix_name, sec)
                .and_then(|fid| seg.field_info(fid, sec))
                .is_some_and(|fi| fi.indexed)
        })
    };

    if specs.is_empty() {
        for (name, field_type, indexed) in list_permitted_fields(segments, sec) {
            if is_searchable_field_type(&field_type, indexed) {
                if field_type == "text" && has_prefix_field(&name) {
                    insert_field(format!("{name}{}", quorix_index::INDEX_PREFIX_SUFFIX), 1.0);
                }
                insert_field(name, 1.0);
            }
        }
        return Ok(order
            .into_iter()
            .map(|name| ResolvedField {
                boost: boosts[&name],
                name,
            })
            .collect());
    }

    let mut cached_fields: Option<Vec<String>> = None;
    for raw_spec in specs {
        let parsed = parse_field_boost_spec(raw_spec)?;
        if parsed.pattern.contains(['*', '?']) {
            let names = cached_fields.get_or_insert_with(|| {
                list_permitted_fields(segments, sec)
                    .into_iter()
                    .map(|(n, _, _)| n)
                    .collect()
            });
            for name in names.iter() {
                if wildcard_match_field(&parsed.pattern, name) {
                    if has_prefix_field(name) {
                        insert_field(
                            format!("{name}{}", quorix_index::INDEX_PREFIX_SUFFIX),
                            parsed.boost,
                        );
                    }
                    insert_field(name.clone(), parsed.boost);
                }
            }
        } else {
            // `_id` and `_index` exist on every document.
            let present = matches!(parsed.pattern.as_str(), "_id" | "_index")
                || segments.iter().any(|seg| {
                    seg.field_id_by_name(&parsed.pattern, sec).is_some()
                        || seg
                            .constant_keywords(sec)
                            .iter()
                            .any(|(name, _)| *name == parsed.pattern)
                });
            if present {
                insert_field(parsed.pattern, parsed.boost);
            }
        }
    }

    Ok(order
        .into_iter()
        .map(|name| ResolvedField {
            boost: boosts[&name],
            name,
        })
        .collect())
}

// ============================================================================
// Shared parsing options
// ============================================================================

/// Configuration options for standalone `query_string` expression parsing.
#[derive(Debug, Clone)]
pub struct QueryStringParseOptions {
    /// Default resolved fields (used when a clause has no explicit field prefix).
    pub default_fields: Vec<ResolvedField>,
    /// Whether `default_fields` came from an explicit field list rather than expanding all fields.
    pub explicit_default_fields: bool,
    /// All FLS-visible field names (used to expand `field*:...` / `f?eld:...` prefixes).
    pub visible_fields: Vec<String>,
    /// Analyzed text fields: their wildcard and prefix terms are normalized to lowercase.
    pub normalized_fields: Vec<String>,
    /// Field aliases the expression names that lead to a visible field.
    pub visible_aliases: Vec<String>,
    /// Default boolean operator (`OR` / `AND`).
    pub default_operator: MatchOperator,
    /// Multi-field combination mode.
    pub query_type: MultiMatchType,
    /// Tie breaker for `dis_max` combinations.
    pub tie_breaker: f32,
    /// Optional analyzer override.
    pub analyzer: Option<String>,
    /// Allow leading `*`/`?` wildcards.
    pub allow_leading_wildcard: bool,
    /// Lowercase/normalize wildcard terms when `true`.
    pub analyze_wildcard: bool,
    /// Outer query boost multiplier.
    pub boost: f32,
    /// Default fuzziness for bare `~`.
    pub fuzziness: Fuzziness,
    /// Fuzzy max expansions.
    pub fuzzy_max_expansions: usize,
    /// Fuzzy prefix length.
    pub fuzzy_prefix_length: usize,
    /// Fuzzy transpositions.
    pub fuzzy_transpositions: bool,
    /// Ignore format/type conversion errors when `true`.
    pub lenient: bool,
    /// Whether wildcard, prefix, regexp and fuzzy terms may run.
    pub allow_expensive: bool,
    /// Whether a term that may not run matches nothing instead of failing the query.
    pub expensive_lenient: bool,
    /// Maximum determinized DFA states.
    pub max_determinized_states: usize,
    /// Optional `minimum_should_match` constraint.
    pub minimum_should_match: Option<MinimumShouldMatch>,
    /// Default phrase slop.
    pub phrase_slop: u32,
    /// Optional analyzer override for quoted phrases.
    pub quote_analyzer: Option<String>,
    /// Optional suffix appended to fields for quoted phrases.
    pub quote_field_suffix: Option<String>,
    /// Multi-term rewrite mode.
    pub rewrite: RewriteMode,
    /// Rewrite mode of fuzzy terms.
    pub fuzzy_rewrite: Option<RewriteMode>,
    /// `boost` mapping parameters handed to blended `cross_fields` clauses.
    pub mapping_boosts: Vec<(String, f32)>,
}

impl QueryStringParseOptions {
    /// The wildcard or prefix term as the field's analyzer normalizes it.
    fn normalize_term(&self, field: &str, term: &str) -> String {
        if self.analyze_wildcard || self.normalized_fields.iter().any(|f| f == field) {
            term.to_lowercase()
        } else {
            term.to_owned()
        }
    }

    /// The field a quoted phrase searches: with the suffix when there is such a field.
    fn quoted_field(&self, field: &str) -> String {
        self.quote_field_suffix
            .as_deref()
            .map(|suffix| format!("{field}{suffix}"))
            .filter(|name| self.may_name(name))
            .unwrap_or_else(|| field.to_owned())
    }

    /// Whether a clause may address the field `name`. Without a list of fields every name is
    /// allowed; with one, a hidden or unknown field matches nothing.
    fn may_name(&self, name: &str) -> bool {
        self.visible_fields.is_empty()
            || self
                .visible_fields
                .iter()
                .chain(&self.visible_aliases)
                .any(|field| field == name)
    }
}

impl Default for QueryStringParseOptions {
    fn default() -> Self {
        Self {
            default_fields: Vec::new(),
            explicit_default_fields: true,
            visible_fields: Vec::new(),
            normalized_fields: Vec::new(),
            visible_aliases: Vec::new(),
            default_operator: MatchOperator::Or,
            query_type: MultiMatchType::BestFields,
            tie_breaker: 0.0,
            analyzer: None,
            allow_leading_wildcard: true,
            analyze_wildcard: false,
            boost: 1.0,
            fuzziness: Fuzziness::default(),
            fuzzy_max_expansions: DEFAULT_FUZZY_MAX_EXPANSIONS,
            fuzzy_prefix_length: 0,
            fuzzy_transpositions: true,
            lenient: false,
            allow_expensive: true,
            expensive_lenient: false,
            max_determinized_states: DEFAULT_MAX_DETERMINIZED_STATES,
            minimum_should_match: None,
            phrase_slop: 0,
            quote_analyzer: None,
            quote_field_suffix: None,
            rewrite: RewriteMode::ConstantScore,
            fuzzy_rewrite: None,
            mapping_boosts: Vec::new(),
        }
    }
}

/// Configuration options for standalone infallible `simple_query_string` parsing.
#[derive(Debug, Clone)]
pub struct SimpleQueryStringParseOptions {
    /// Default resolved fields.
    pub default_fields: Vec<ResolvedField>,
    /// Default boolean operator (`OR` / `AND`).
    pub default_operator: MatchOperator,
    /// Optional analyzer override.
    pub analyzer: Option<String>,
    /// Whether prefix/wildcard terms are lowercased/normalized.
    pub analyze_wildcard: bool,
    /// Enabled operator flags.
    pub flags: SimpleQueryStringFlags,
    /// Fuzzy max expansions.
    pub fuzzy_max_expansions: usize,
    /// Fuzzy prefix length.
    pub fuzzy_prefix_length: usize,
    /// Fuzzy transpositions.
    pub fuzzy_transpositions: bool,
    /// Optional `minimum_should_match`.
    pub minimum_should_match: Option<MinimumShouldMatch>,
    /// Optional suffix appended to field names for phrase clauses.
    pub quote_field_suffix: Option<String>,
    /// Names of the fields that exist; the suffix is only used for one of them.
    pub visible_fields: Vec<String>,
    /// Skips fields that cannot take the text instead of failing.
    pub lenient: bool,
    /// Outer boost multiplier.
    pub boost: f32,
}

impl SimpleQueryStringParseOptions {
    /// The field a quoted phrase searches: with the suffix when there is such a field.
    fn quoted_field(&self, field: &str) -> String {
        self.quote_field_suffix
            .as_deref()
            .map(|suffix| format!("{field}{suffix}"))
            .filter(|name| self.visible_fields.is_empty() || self.visible_fields.contains(name))
            .unwrap_or_else(|| field.to_owned())
    }
}

impl Default for SimpleQueryStringParseOptions {
    fn default() -> Self {
        Self {
            default_fields: Vec::new(),
            default_operator: MatchOperator::Or,
            analyzer: None,
            analyze_wildcard: false,
            flags: SimpleQueryStringFlags::ALL,
            fuzzy_max_expansions: DEFAULT_FUZZY_MAX_EXPANSIONS,
            fuzzy_prefix_length: 0,
            fuzzy_transpositions: true,
            minimum_should_match: None,
            quote_field_suffix: None,
            visible_fields: Vec::new(),
            lenient: false,
            boost: 1.0,
        }
    }
}

/// Parses and lowers a [`QueryStringQuery`] against `segments` with fail-closed FLS enforcement.
pub fn parse_query_string(
    q: &QueryStringQuery,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<Query> {
    let default_fields =
        expand_query_string_fields(&q.fields, q.default_field.as_deref(), segments, sec)?;
    let permitted = list_permitted_fields(segments, sec);
    // Leave multi-term normalization to `text_normalize::normalize_multi_term_clauses` below so
    // Turkish casing and `asciifolding` are not corrupted by a raw `str::to_lowercase()`.
    let normalized_fields: Vec<String> = Vec::new();
    let visible_fields: Vec<String> = permitted.into_iter().map(|(n, _, _)| n).collect();
    let visible_aliases = named_fields(&lex_query_string(&q.query)?)
        .filter(|name| {
            !visible_fields.iter().any(|field| field == name)
                && (matches!(*name, "_id" | "_index")
                    || segments
                        .iter()
                        .any(|segment| segment.field_id_by_name(name, sec).is_some()))
        })
        .map(str::to_owned)
        .collect();
    let explicit_default_fields =
        !q.fields.is_empty() || q.default_field.as_deref().is_some_and(|df| df != "*");
    let opts = QueryStringParseOptions {
        default_fields,
        explicit_default_fields,
        visible_fields,
        normalized_fields,
        visible_aliases,
        default_operator: q.default_operator,
        query_type: q.query_type,
        tie_breaker: q.tie_breaker,
        analyzer: q.analyzer.clone(),
        allow_leading_wildcard: q.allow_leading_wildcard,
        analyze_wildcard: q.analyze_wildcard,
        boost: q.boost,
        fuzziness: q.fuzziness,
        fuzzy_max_expansions: q.fuzzy_max_expansions,
        fuzzy_prefix_length: q.fuzzy_prefix_length,
        fuzzy_transpositions: q.fuzzy_transpositions,
        lenient: q.is_lenient(),
        allow_expensive: q.allow_expensive,
        expensive_lenient: q.is_lenient(),
        max_determinized_states: q.max_determinized_states,
        minimum_should_match: q.minimum_should_match.clone(),
        phrase_slop: q.phrase_slop,
        quote_analyzer: q.quote_analyzer.clone(),
        quote_field_suffix: q.quote_field_suffix.clone(),
        rewrite: q.rewrite,
        fuzzy_rewrite: q.fuzzy_rewrite,
        mapping_boosts: q.mapping_boosts.clone(),
    };
    let mut lowered = crate::mapping_boost::apply_mapping_boosts(
        crate::text_normalize::normalize_multi_term_clauses(
            parse_query_string_expr(&q.query, &opts)?,
            q.analyzer.as_deref(),
            segments,
            sec,
            analyzers,
        ),
        &q.mapping_boosts,
    );
    if !q.allow_expensive {
        lowered = refuse_expensive(lowered, q.is_lenient(), segments, sec)?;
    }
    if q.is_lenient() {
        lowered =
            crate::phrase_positions::drop_positionless_phrases(lowered, segments, sec, analyzers);
    }
    let fields = list_permitted_fields(segments, sec);
    let kind_of = |field: &str| {
        fields
            .iter()
            .find(|(name, _, _)| name == field)
            .map(|(_, kind, _)| kind.clone())
    };
    lowered = reject_numeric_date_math_ranges(lowered, q.is_lenient(), &kind_of)?;
    crate::scaled::encode_scaled_leaves(lowered, segments, sec, q.is_lenient())
}

fn is_date_math_text(text: &str) -> bool {
    text == "now"
        || text.starts_with("now+")
        || text.starts_with("now-")
        || text.starts_with("now/")
        || text.contains("||")
}

fn numeric_date_math_bound(r: &RangeQuery) -> Option<&str> {
    for bound in [&r.lower, &r.upper] {
        if let RangeBound::Included(RangeValue::Keyword(s))
        | RangeBound::Excluded(RangeValue::Keyword(s)) = bound
            && is_date_math_text(s)
        {
            return Some(s.as_str());
        }
    }
    None
}

fn reject_numeric_date_math_ranges(
    query: Query,
    lenient: bool,
    kind_of: &dyn Fn(&str) -> Option<String>,
) -> QuorixResult<Query> {
    match query {
        Query::Bool(b) => {
            let map = |list: Vec<Query>| -> QuorixResult<Vec<Query>> {
                list.into_iter()
                    .map(|q| reject_numeric_date_math_ranges(q, lenient, kind_of))
                    .collect()
            };
            Ok(Query::Bool(BoolQuery {
                must: map(b.must)?,
                filter: map(b.filter)?,
                should: map(b.should)?,
                must_not: map(b.must_not)?,
                minimum_should_match: b.minimum_should_match,
                boost: b.boost,
            }))
        }
        Query::DisMax(d) => {
            let queries = d
                .queries
                .into_iter()
                .map(|q| reject_numeric_date_math_ranges(q, lenient, kind_of))
                .collect::<QuorixResult<Vec<_>>>()?;
            Ok(Query::DisMax(DisMaxQuery {
                queries,
                tie_breaker: d.tie_breaker,
                boost: d.boost,
            }))
        }
        Query::Range(ref r)
            if matches!(
                kind_of(&r.field).as_deref(),
                Some(
                    "byte"
                        | "short"
                        | "integer"
                        | "long"
                        | "unsigned_long"
                        | "half_float"
                        | "float"
                        | "double"
                        | "scaled_float"
                )
            ) =>
        {
            if let Some(bound) = numeric_date_math_bound(r) {
                if lenient {
                    return Ok(Query::MatchNone(MatchNoneQuery));
                }
                return Err(QuorixError::query_creation_failed(
                    QuorixError::IllegalArgument {
                        reason: format!("For input string: \"{bound}\""),
                    },
                ));
            }
            Ok(query)
        }
        other => Ok(other),
    }
}

/// Takes the clauses out of a lowered query that run only while
/// `search.allow_expensive_queries` is `true`: a lenient query drops them, any other fails.
fn refuse_expensive(
    query: Query,
    lenient: bool,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
) -> QuorixResult<Query> {
    let fields = list_permitted_fields(segments, sec);
    let kind_of = |field: &str| {
        fields
            .iter()
            .find(|(name, _, _)| name == field)
            .map(|(_, kind, _)| kind.clone())
    };
    refuse_expensive_in(query, lenient, &kind_of)
}

fn refuse_expensive_in(
    query: Query,
    lenient: bool,
    kind_of: &dyn Fn(&str) -> Option<String>,
) -> QuorixResult<Query> {
    let reason = match &query {
        Query::Bool(b) => {
            let map = |list: Vec<Query>| -> QuorixResult<Vec<Query>> {
                list.into_iter()
                    .map(|q| refuse_expensive_in(q, lenient, kind_of))
                    .collect()
            };
            return Ok(Query::Bool(BoolQuery {
                must: map(b.must.clone())?,
                filter: map(b.filter.clone())?,
                should: map(b.should.clone())?,
                must_not: map(b.must_not.clone())?,
                minimum_should_match: b.minimum_should_match.clone(),
                boost: b.boost,
            }));
        }
        Query::DisMax(d) => {
            let queries = d
                .queries
                .iter()
                .map(|q| refuse_expensive_in(q.clone(), lenient, kind_of))
                .collect::<QuorixResult<Vec<_>>>()?;
            return Ok(Query::DisMax(DisMaxQuery {
                queries,
                tie_breaker: d.tie_breaker,
                boost: d.boost,
            }));
        }
        Query::Prefix(p) if kind_of(&p.field).as_deref() != Some("wildcard") => format!(
            "[prefix] queries cannot be executed when '{EXPENSIVE_QUERIES}' is set to false. \
             For optimised prefix queries on text fields please enable [index_prefixes]."
        ),
        Query::Wildcard(w) if kind_of(&w.field).as_deref() != Some("wildcard") => {
            expensive_reason("wildcard")
        }
        Query::Regexp(r) if kind_of(&r.field).as_deref() != Some("wildcard") => {
            expensive_reason("regexp")
        }
        Query::Fuzzy(_) => expensive_reason("fuzzy"),
        Query::Range(r)
            if matches!(
                kind_of(&r.field).as_deref(),
                Some("text" | "keyword" | "match_only_text" | "flat_object")
            ) =>
        {
            format!(
                "[range] queries on [text] or [keyword] fields cannot be executed when \
                 '{EXPENSIVE_QUERIES}' is set to false."
            )
        }
        _ => return Ok(query),
    };
    if lenient {
        return Ok(Query::MatchNone(MatchNoneQuery));
    }
    Err(QuorixError::query_creation_failed(QuorixError::Generic {
        reason,
    }))
}

/// Parses and lowers a [`SimpleQueryStringQuery`] against `segments` with fail-closed FLS
/// enforcement. The `q.query` expression itself can NEVER fail with a syntax error.
pub fn parse_simple_query_string(
    q: &SimpleQueryStringQuery,
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<Query> {
    let default_fields = expand_query_string_fields(&q.fields, None, segments, sec)?;
    let opts = SimpleQueryStringParseOptions {
        default_fields,
        default_operator: q.default_operator,
        analyzer: q.analyzer.clone(),
        analyze_wildcard: q.analyze_wildcard,
        flags: q.flags,
        fuzzy_max_expansions: q.fuzzy_max_expansions,
        fuzzy_prefix_length: q.fuzzy_prefix_length,
        fuzzy_transpositions: q.fuzzy_transpositions,
        minimum_should_match: q.minimum_should_match.clone(),
        quote_field_suffix: q.quote_field_suffix.clone(),
        visible_fields: q
            .quote_field_suffix
            .iter()
            .flat_map(|_| list_permitted_fields(segments, sec))
            .map(|(name, _, _)| name)
            .collect(),
        lenient: q.is_lenient(),
        boost: q.boost,
    };
    let mut parsed = parse_simple_query_string_infallible(&q.query, &opts);
    if !q.allow_expensive {
        parsed = refuse_expensive(parsed, q.is_lenient(), segments, sec)?;
    }
    let mut lowered = crate::mapping_boost::apply_mapping_boosts(
        crate::text_normalize::normalize_multi_term_clauses(
            parsed,
            q.analyzer.as_deref(),
            segments,
            sec,
            analyzers,
        ),
        &q.mapping_boosts,
    );
    if q.is_lenient() {
        lowered =
            crate::phrase_positions::drop_positionless_phrases(lowered, segments, sec, analyzers);
    }
    crate::scaled::encode_scaled_leaves(lowered, segments, sec, q.is_lenient())
}

// ============================================================================
// Lucene `query_string` lexer & recursive-descent parser
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
enum QsToken {
    And,
    Or,
    Not,
    Plus,
    Minus,
    LParen,
    RParen,
    /// `+`, `-` or `!` followed by whitespace: plain text that analysis drops, not an operator.
    BareOperator,
    Colon,
    Caret,
    Tilde,
    Gt,
    Gte,
    Lt,
    Lte,
    Phrase(String),
    Regex(String),
    Range {
        lower_inclusive: bool,
        lower: String,
        upper: String,
        upper_inclusive: bool,
    },
    /// Word/term; `has_unescaped_wildcard` indicates unescaped `*` or `?`.
    /// When a wildcard term also contains escapes (`\*`, `\?`, `\\`), `raw_wildcard` keeps them
    /// escaped for `compile_wildcard`.
    Term {
        value: String,
        raw_wildcard: Option<String>,
        has_unescaped_wildcard: bool,
    },
}

/// Names in front of a colon, and the values of `_exists_`.
fn named_fields(tokens: &[QsToken]) -> impl Iterator<Item = &str> {
    tokens.iter().enumerate().filter_map(|(at, token)| {
        let QsToken::Term { value, .. } = token else {
            return None;
        };
        let before_colon = matches!(tokens.get(at + 1), Some(QsToken::Colon));
        let after_colon = at > 0 && matches!(tokens[at - 1], QsToken::Colon);
        (before_colon || after_colon).then_some(value.as_str())
    })
}

fn lex_query_string(input: &str) -> QuorixResult<Vec<QsToken>> {
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0_usize;
    let mut tokens = Vec::new();

    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        match ch {
            '+' | '-' | '!' if chars.get(i + 1).is_some_and(|c| c.is_whitespace()) => {
                tokens.push(QsToken::BareOperator);
                i += 2;
            }
            '(' => {
                tokens.push(QsToken::LParen);
                i += 1;
            }
            ')' => {
                tokens.push(QsToken::RParen);
                i += 1;
            }
            ':' => {
                tokens.push(QsToken::Colon);
                i += 1;
            }
            '^' => {
                tokens.push(QsToken::Caret);
                i += 1;
            }
            '~' => {
                tokens.push(QsToken::Tilde);
                i += 1;
            }
            '+' => {
                tokens.push(QsToken::Plus);
                i += 1;
            }
            // A `-` right after a comparison operator is the sign of the bound (`d:>=-0.0`).
            '-' if !matches!(
                tokens.last(),
                Some(QsToken::Gt | QsToken::Gte | QsToken::Lt | QsToken::Lte)
            ) =>
            {
                tokens.push(QsToken::Minus);
                i += 1;
            }
            '!' => {
                tokens.push(QsToken::Not);
                i += 1;
            }
            '&' if i + 1 < chars.len() && chars[i + 1] == '&' => {
                tokens.push(QsToken::And);
                i += 2;
            }
            '|' if i + 1 < chars.len() && chars[i + 1] == '|' => {
                tokens.push(QsToken::Or);
                i += 2;
            }
            '>' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    tokens.push(QsToken::Gte);
                    i += 2;
                } else {
                    tokens.push(QsToken::Gt);
                    i += 1;
                }
            }
            '<' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    tokens.push(QsToken::Lte);
                    i += 2;
                } else {
                    tokens.push(QsToken::Lt);
                    i += 1;
                }
            }
            '"' => {
                i += 1;
                let mut phrase = String::new();
                let mut closed = false;
                while i < chars.len() {
                    let c = chars[i];
                    if c == '\\' {
                        if i + 1 >= chars.len() {
                            return Err(parsing_err("trailing backslash inside quoted phrase"));
                        }
                        phrase.push(chars[i + 1]);
                        i += 2;
                    } else if c == '"' {
                        closed = true;
                        i += 1;
                        break;
                    } else {
                        phrase.push(c);
                        i += 1;
                    }
                }
                if !closed {
                    return Err(parsing_err("unterminated quoted phrase in query_string"));
                }
                tokens.push(QsToken::Phrase(phrase));
            }
            '/' => {
                i += 1;
                let mut regex = String::new();
                let mut closed = false;
                while i < chars.len() {
                    let c = chars[i];
                    if c == '\\' {
                        if i + 1 >= chars.len() {
                            return Err(parsing_err("trailing backslash inside regex literal"));
                        }
                        if chars[i + 1] == '/' {
                            regex.push('/');
                        } else {
                            regex.push('\\');
                            regex.push(chars[i + 1]);
                        }
                        i += 2;
                    } else if c == '/' {
                        closed = true;
                        i += 1;
                        break;
                    } else {
                        regex.push(c);
                        i += 1;
                    }
                }
                if !closed {
                    return Err(parsing_err("unterminated regex literal in query_string"));
                }
                tokens.push(QsToken::Regex(regex));
            }
            '[' | '{' => {
                let lower_inclusive = ch == '[';
                i += 1;
                let (lower, upper, upper_inclusive) = lex_range(&chars, &mut i)?;
                tokens.push(QsToken::Range {
                    lower_inclusive,
                    lower,
                    upper,
                    upper_inclusive,
                });
            }
            ']' | '}' => {
                return Err(parsing_err(format!("unexpected closing bracket `{ch}`")));
            }
            _ => {
                let mut term = String::new();
                let mut raw_term = String::new();
                let mut has_unescaped_wildcard = false;
                let mut had_escape = false;
                while i < chars.len() {
                    let c = chars[i];
                    if c.is_whitespace() {
                        break;
                    }
                    if c == '\\' {
                        if i + 1 >= chars.len() {
                            return Err(parsing_err("trailing backslash in query_string"));
                        }
                        had_escape = true;
                        let next = chars[i + 1];
                        if matches!(next, '*' | '?' | '\\') {
                            raw_term.push('\\');
                        }
                        raw_term.push(next);
                        term.push(next);
                        i += 2;
                        continue;
                    }
                    if matches!(c, '(' | ')' | ':' | '^' | '~' | '"' | '[' | ']' | '{' | '}') {
                        break;
                    }
                    if c == '&' && i + 1 < chars.len() && chars[i + 1] == '&' {
                        break;
                    }
                    if c == '|' && i + 1 < chars.len() && chars[i + 1] == '|' {
                        break;
                    }
                    if c == '*' || c == '?' {
                        has_unescaped_wildcard = true;
                    }
                    raw_term.push(c);
                    term.push(c);
                    i += 1;
                }
                if !had_escape && !has_unescaped_wildcard {
                    match term.as_str() {
                        "AND" => {
                            tokens.push(QsToken::And);
                            continue;
                        }
                        "OR" => {
                            tokens.push(QsToken::Or);
                            continue;
                        }
                        "NOT" => {
                            tokens.push(QsToken::Not);
                            continue;
                        }
                        _ => {}
                    }
                }
                let raw_wildcard = (has_unescaped_wildcard && had_escape).then_some(raw_term);
                tokens.push(QsToken::Term {
                    value: term,
                    raw_wildcard,
                    has_unescaped_wildcard,
                });
            }
        }
    }
    Ok(tokens)
}

fn lex_range(chars: &[char], i: &mut usize) -> QuorixResult<(String, String, bool)> {
    let mut inner = String::new();
    let mut closed = None;
    while *i < chars.len() {
        let c = chars[*i];
        if c == '\\' {
            if *i + 1 >= chars.len() {
                return Err(parsing_err("trailing backslash inside range expression"));
            }
            inner.push(chars[*i + 1]);
            *i += 2;
        } else if c == ']' {
            closed = Some(true);
            *i += 1;
            break;
        } else if c == '}' {
            closed = Some(false);
            *i += 1;
            break;
        } else {
            inner.push(c);
            *i += 1;
        }
    }
    let upper_inclusive =
        closed.ok_or_else(|| parsing_err("unterminated range expression in query_string"))?;
    let trimmed = inner.trim();
    // Split on standalone `TO` (uppercase, matching Lucene QueryParser).
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    if parts.len() == 3 && parts[1] == "TO" {
        return Ok((parts[0].to_owned(), parts[2].to_owned(), upper_inclusive));
    }
    // Also support quoted bounds with spaces: `"2020 01" TO "2020 12"`.
    if let Some((lo, hi)) = split_range_to(trimmed) {
        return Ok((
            unquote_range_bound(lo.trim()),
            unquote_range_bound(hi.trim()),
            upper_inclusive,
        ));
    }
    Err(parsing_err(format!(
        "invalid range expression [{trimmed}]: expected `lower TO upper`"
    )))
}

fn split_range_to(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    let mut in_quote = false;
    let mut i = 0_usize;
    while i + 4 <= bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            in_quote = !in_quote;
            i += 1;
            continue;
        }
        if !in_quote
            && (bytes[i] as char).is_ascii_whitespace()
            && bytes[i + 1] == b'T'
            && bytes[i + 2] == b'O'
            && (bytes[i + 3] as char).is_ascii_whitespace()
        {
            return Some((&s[..i], &s[i + 4..]));
        }
        i += 1;
    }
    None
}

fn unquote_range_bound(s: &str) -> String {
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        s[1..s.len() - 1].to_owned()
    } else {
        s.to_owned()
    }
}

/// Parses a Lucene `query_string` expression into a [`Query`] AST using `opts`.
pub fn parse_query_string_expr(expr: &str, opts: &QueryStringParseOptions) -> QuorixResult<Query> {
    if expr.trim().is_empty() {
        return Ok(Query::match_none());
    }
    let tokens = lex_query_string(expr)?;
    if tokens.is_empty() {
        return Ok(Query::match_none());
    }
    let mut parser = QsParser {
        tokens: &tokens,
        pos: 0,
        opts,
        in_field_prefix: false,
    };
    let parsed = apply_top_level_msm(
        parser.parse_query(&opts.default_fields, 0)?,
        opts.minimum_should_match.as_ref(),
    );
    if parser.pos < parser.tokens.len() {
        return Err(parsing_err(format!(
            "unexpected token {:?} in query_string",
            parser.tokens[parser.pos]
        )));
    }
    if (opts.boost - 1.0).abs() > f32::EPSILON {
        Ok(parsed.with_boost_multiplied(opts.boost))
    } else {
        Ok(parsed)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Occur {
    Must,
    Should,
    MustNot,
}

/// Clauses of one `query_string` boolean node, combined like Lucene's classic query parser: there
/// is no operator precedence, `AND` and `OR` only set the occurrence of the clauses next to them.
#[derive(Default)]
struct QsClauses {
    clauses: Vec<(Occur, Query)>,
}

impl QsClauses {
    /// Adds a clause introduced by `conj` (`AND`, `OR` or nothing) and an optional `+` / `-`
    /// modifier. `query` is `None` for text without any searchable content.
    fn add(
        &mut self,
        default_op: MatchOperator,
        conj: Option<MatchOperator>,
        modifier: Option<Occur>,
        query: Option<Query>,
    ) {
        if let Some((previous, _)) = self.clauses.last_mut()
            && *previous != Occur::MustNot
        {
            match conj {
                Some(MatchOperator::And) => *previous = Occur::Must,
                Some(MatchOperator::Or) if default_op == MatchOperator::And => {
                    *previous = Occur::Should;
                }
                _ => {}
            }
        }
        let Some(query) = query else {
            return;
        };
        let occur = match (modifier, conj, default_op) {
            (Some(Occur::MustNot), _, _) => Occur::MustNot,
            (_, Some(MatchOperator::And), _) => Occur::Must,
            (_, Some(MatchOperator::Or), MatchOperator::And) => Occur::Should,
            (Some(occur), _, _) => occur,
            (None, _, MatchOperator::And) => Occur::Must,
            (None, _, MatchOperator::Or) => Occur::Should,
        };
        self.clauses.push((occur, query));
    }

    fn into_query(mut self, first_has_modifier: bool) -> Query {
        if self.clauses.is_empty() {
            return Query::match_none();
        }
        if self.clauses.len() == 1 && !first_has_modifier {
            return self.clauses.remove(0).1;
        }
        let mut node = BoolQuery::default();
        for (occur, query) in self.clauses {
            match occur {
                Occur::Must => node.must.push(query),
                Occur::Should => node.should.push(query),
                Occur::MustNot => node.must_not.push(query),
            }
        }
        Query::Bool(node)
    }
}

struct QsParser<'a> {
    tokens: &'a [QsToken],
    pos: usize,
    opts: &'a QueryStringParseOptions,
    in_field_prefix: bool,
}

impl<'a> QsParser<'a> {
    #[inline]
    fn peek(&self) -> Option<&'a QsToken> {
        self.tokens.get(self.pos)
    }

    #[inline]
    fn peek_at(&self, offset: usize) -> Option<&'a QsToken> {
        self.tokens.get(self.pos + offset)
    }

    #[inline]
    fn next(&mut self) -> Option<&'a QsToken> {
        let tok = self.tokens.get(self.pos);
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    /// Parses the clauses of one boolean node up to the end of input or a closing parenthesis.
    fn parse_query(&mut self, fields: &[ResolvedField], depth: usize) -> QuorixResult<Query> {
        if depth > MAX_QUERY_STRING_DEPTH {
            return Err(parsing_err(format!(
                "query_string nesting depth exceeded maximum ({MAX_QUERY_STRING_DEPTH})"
            )));
        }
        let default_op = self.opts.default_operator;
        let mut clauses = QsClauses::default();
        let mut first_has_modifier = false;
        let mut first = true;
        while !matches!(self.peek(), None | Some(QsToken::RParen)) {
            if let Some(text) = self.take_text_run() {
                let query = self.build_text_query(fields, &text, 1.0);
                clauses.add(default_op, None, None, Some(query));
                first = false;
                continue;
            }
            let conj = match self.peek() {
                Some(QsToken::And) if !first => Some(MatchOperator::And),
                Some(QsToken::Or) if !first => Some(MatchOperator::Or),
                _ => None,
            };
            self.pos += usize::from(conj.is_some());
            let modifier = match self.peek() {
                Some(QsToken::Plus) => Some(Occur::Must),
                Some(QsToken::Minus | QsToken::Not) => Some(Occur::MustNot),
                _ => None,
            };
            self.pos += usize::from(modifier.is_some());
            if matches!(self.peek(), None | Some(QsToken::RParen)) {
                return Err(parsing_err("dangling operator in query_string"));
            }
            let query = if matches!(self.peek(), Some(QsToken::BareOperator)) {
                self.pos += 1;
                None
            } else {
                Some(self.parse_clause(fields, depth)?)
            };
            clauses.add(default_op, conj, modifier, query);
            first_has_modifier |= first && modifier.is_some();
            first = false;
        }
        Ok(clauses.into_query(first_has_modifier))
    }

    /// Takes two or more adjacent plain terms. They are analyzed together as one clause; a term
    /// that is followed by `AND`, `OR`, `:`, `^` or `~` stays a clause of its own.
    fn take_text_run(&mut self) -> Option<String> {
        let plain = |tok: Option<&'a QsToken>| match tok {
            Some(QsToken::Term {
                value,
                has_unescaped_wildcard: false,
                ..
            }) => Some(value.as_str()),
            _ => None,
        };
        let mut text = plain(self.peek())?.to_owned();
        let mut taken = 1;
        while let Some(next) = plain(self.peek_at(taken))
            && !matches!(
                self.peek_at(taken + 1),
                Some(QsToken::And | QsToken::Or | QsToken::Colon | QsToken::Caret | QsToken::Tilde)
            )
        {
            text.push(' ');
            text.push_str(next);
            taken += 1;
        }
        if taken == 1 {
            return None;
        }
        self.pos += taken;
        Some(text)
    }

    /// Parses one clause: a group, a `field:` prefix or a single value.
    fn parse_clause(&mut self, fields: &[ResolvedField], depth: usize) -> QuorixResult<Query> {
        if matches!(self.peek(), Some(QsToken::LParen)) {
            return self.parse_group(fields, depth);
        }
        if let Some(QsToken::Term { value: field, .. }) = self.peek()
            && matches!(self.peek_at(1), Some(QsToken::Colon))
        {
            self.pos += 2;
            return self.parse_field_rhs(field, depth);
        }
        self.parse_value_for_fields(fields)
    }

    /// Parses `( ... )^boost`.
    fn parse_group(&mut self, fields: &[ResolvedField], depth: usize) -> QuorixResult<Query> {
        self.pos += 1;
        if matches!(self.peek(), Some(QsToken::RParen)) {
            return Err(parsing_err("empty parentheses `()` in query_string"));
        }
        let inner = self.parse_query(fields, depth + 1)?;
        if !matches!(self.next(), Some(QsToken::RParen)) {
            return Err(parsing_err(
                "unbalanced opening parenthesis `(` in query_string",
            ));
        }
        let boost = self.parse_optional_boost()?;
        Ok(apply_boost(inner, boost))
    }

    fn resolve_prefix_fields(&self, pattern: &str) -> Vec<ResolvedField> {
        if pattern.contains(['*', '?']) {
            self.opts
                .visible_fields
                .iter()
                .filter(|name| wildcard_match_field(pattern, name))
                .map(|name| ResolvedField {
                    name: name.clone(),
                    boost: 1.0,
                })
                .collect()
        } else {
            if !self.opts.may_name(pattern) {
                return Vec::new();
            }
            vec![ResolvedField {
                name: pattern.to_owned(),
                boost: 1.0,
            }]
        }
    }

    fn parse_field_rhs(&mut self, field_pattern: &str, depth: usize) -> QuorixResult<Query> {
        // `_exists_:field` special syntax
        if field_pattern == "_exists_" {
            let Some(QsToken::Term { value, .. }) = self.next() else {
                return Err(parsing_err("expected field name after `_exists_:`"));
            };
            let boost = self.parse_optional_boost()?;
            if !self.opts.may_name(value) {
                return Ok(Query::match_none());
            }
            return Ok(Query::Exists(ExistsQuery {
                field: value.clone(),
                boost,
                is_leaf: false,
            }));
        }

        // `*:*` matches every visible document.
        if field_pattern == "*"
            && matches!(
                self.peek(),
                Some(QsToken::Term {
                    value,
                    has_unescaped_wildcard: true,
                    ..
                }) if value == "*"
            )
        {
            self.pos += 1;
            let boost = self.parse_optional_boost()?;
            return Ok(Query::MatchAll(MatchAllQuery { boost }));
        }

        let target_fields = self.resolve_prefix_fields(field_pattern);
        let prev = self.in_field_prefix;
        self.in_field_prefix = true;
        // `field:(a OR b)`
        let res = if matches!(self.peek(), Some(QsToken::LParen)) {
            self.parse_group(&target_fields, depth)
        } else {
            self.parse_value_for_fields(&target_fields)
        };
        self.in_field_prefix = prev;
        res
    }

    fn parse_value_for_fields(&mut self, fields: &[ResolvedField]) -> QuorixResult<Query> {
        let Some(tok) = self.next() else {
            return Err(parsing_err("unexpected end of query_string"));
        };

        match tok {
            QsToken::Gt | QsToken::Gte | QsToken::Lt | QsToken::Lte => {
                let Some(QsToken::Term { value, .. }) = self.next() else {
                    return Err(parsing_err("expected value after comparison operator"));
                };
                let boost = self.parse_optional_boost()?;
                let rv = coerce_qs_range_value(value, self.opts.lenient)?;
                let (lower, upper) = match tok {
                    QsToken::Gt => (RangeBound::Excluded(rv), RangeBound::Unbounded),
                    QsToken::Gte => (RangeBound::Included(rv), RangeBound::Unbounded),
                    QsToken::Lt => (RangeBound::Unbounded, RangeBound::Excluded(rv)),
                    QsToken::Lte => (RangeBound::Unbounded, RangeBound::Included(rv)),
                    _ => unreachable!(),
                };
                Ok(combine_across_fields(
                    fields,
                    self.opts.query_type,
                    self.opts.tie_breaker,
                    boost,
                    |f, fb| {
                        Query::Range(RangeQuery {
                            relation: crate::dsl::RangeRelation::Intersects,
                            field: f.to_owned(),
                            lower: lower.clone(),
                            upper: upper.clone(),
                            boost: fb,
                        })
                    },
                ))
            }
            QsToken::Range {
                lower_inclusive,
                lower,
                upper,
                upper_inclusive,
            } => {
                let boost = self.parse_optional_boost()?;
                let lb = if lower == "*" {
                    RangeBound::Unbounded
                } else {
                    let v = coerce_qs_range_value(lower, self.opts.lenient)?;
                    if *lower_inclusive {
                        RangeBound::Included(v)
                    } else {
                        RangeBound::Excluded(v)
                    }
                };
                let ub = if upper == "*" {
                    RangeBound::Unbounded
                } else {
                    let v = coerce_qs_range_value(upper, self.opts.lenient)?;
                    if *upper_inclusive {
                        RangeBound::Included(v)
                    } else {
                        RangeBound::Excluded(v)
                    }
                };
                Ok(combine_across_fields(
                    fields,
                    self.opts.query_type,
                    self.opts.tie_breaker,
                    boost,
                    |f, fb| {
                        Query::Range(RangeQuery {
                            relation: crate::dsl::RangeRelation::Intersects,
                            field: f.to_owned(),
                            lower: lb.clone(),
                            upper: ub.clone(),
                            boost: fb,
                        })
                    },
                ))
            }
            QsToken::Phrase(phrase) => {
                let slop = self.parse_optional_slop()?.unwrap_or(self.opts.phrase_slop);
                let boost = self.parse_optional_boost()?;
                let analyzer = self
                    .opts
                    .quote_analyzer
                    .clone()
                    .or_else(|| self.opts.analyzer.clone());
                Ok(combine_across_fields(
                    fields,
                    self.opts.query_type,
                    self.opts.tie_breaker,
                    boost,
                    |f, fb| {
                        let target = self.opts.quoted_field(f);
                        match self.opts.query_type {
                            MultiMatchType::PhrasePrefix => {
                                Query::MatchPhrasePrefix(MatchPhrasePrefixQuery {
                                    field: target,
                                    query: phrase.clone(),
                                    slop,
                                    max_expansions: self.opts.fuzzy_max_expansions,
                                    analyzer: analyzer.clone(),
                                    zero_terms_query: crate::dsl::ZeroTermsQuery::None,
                                    boost: fb,
                                })
                            }
                            _ => Query::MatchPhrase(MatchPhraseQuery {
                                field: target,
                                query: phrase.clone(),
                                slop,
                                analyzer: analyzer.clone(),
                                zero_terms_query: crate::dsl::ZeroTermsQuery::None,
                                boost: fb,
                            }),
                        }
                    },
                ))
            }
            QsToken::Regex(pattern) => {
                let boost = self.parse_optional_boost()?;
                if !self.opts.allow_expensive {
                    return self.expensive_term(expensive_reason("regexp"));
                }
                Ok(combine_across_fields(
                    fields,
                    self.opts.query_type,
                    self.opts.tie_breaker,
                    boost,
                    |f, fb| {
                        Query::Regexp(RegexpQuery {
                            field: f.to_owned(),
                            value: pattern.clone(),
                            flags: RegexpFlags::ALL,
                            case_insensitive: false,
                            max_determinized_states: self.opts.max_determinized_states,
                            rewrite: self.opts.rewrite,
                            boost: fb,
                        })
                    },
                ))
            }
            QsToken::Term {
                value,
                raw_wildcard,
                has_unescaped_wildcard,
            } => {
                // Bare `*` or `*:*`
                if value == "*" && *has_unescaped_wildcard {
                    let boost = self.parse_optional_boost()?;
                    if self.in_field_prefix && fields.is_empty() {
                        return Ok(Query::match_none());
                    }
                    if !self.in_field_prefix
                        && (fields.is_empty() || !self.opts.explicit_default_fields)
                    {
                        return Ok(Query::MatchAll(MatchAllQuery { boost }));
                    }
                    return Ok(combine_across_fields(
                        fields,
                        self.opts.query_type,
                        self.opts.tie_breaker,
                        boost,
                        |f, fb| {
                            Query::Exists(ExistsQuery {
                                field: f.to_owned(),
                                boost: fb,
                                is_leaf: false,
                            })
                        },
                    ));
                }

                // Fuzzy suffix `~` or `~N`
                let fuzzy_opt = self.parse_optional_fuzziness()?;
                let boost = self.parse_optional_boost()?;

                if let Some(fuzziness) = fuzzy_opt {
                    if !self.opts.allow_expensive {
                        return self.expensive_term(expensive_reason("fuzzy"));
                    }
                    return Ok(combine_across_fields(
                        fields,
                        self.opts.query_type,
                        self.opts.tie_breaker,
                        boost,
                        |f, fb| {
                            Query::Fuzzy(FuzzyQuery {
                                field: f.to_owned(),
                                value: value.clone(),
                                fuzziness,
                                prefix_length: self.opts.fuzzy_prefix_length,
                                max_expansions: self.opts.fuzzy_max_expansions,
                                transpositions: self.opts.fuzzy_transpositions,
                                rewrite: self.opts.fuzzy_rewrite.unwrap_or(
                                    RewriteMode::TopTermsBlendedFreqs(
                                        self.opts.fuzzy_max_expansions,
                                    ),
                                ),
                                boost: fb,
                            })
                        },
                    ));
                }

                if *has_unescaped_wildcard {
                    let pattern = raw_wildcard.as_deref().unwrap_or(value.as_str());
                    if !self.opts.allow_leading_wildcard
                        && (pattern.starts_with('*') || pattern.starts_with('?'))
                    {
                        return Err(parsing_err(format!(
                            "leading wildcard is not allowed when allow_leading_wildcard=false: [{value}]"
                        )));
                    }
                    if !self.opts.allow_expensive {
                        let reason = if is_prefix_pattern(pattern) {
                            format!(
                                "[prefix] queries cannot be executed when \
                                 '{EXPENSIVE_QUERIES}' is set to false. For optimised prefix \
                                 queries on text fields please enable [index_prefixes]."
                            )
                        } else {
                            expensive_reason("wildcard")
                        };
                        return self.expensive_term(reason);
                    }
                    return Ok(combine_across_fields(
                        fields,
                        self.opts.query_type,
                        self.opts.tie_breaker,
                        boost,
                        |f, fb| {
                            Query::Wildcard(WildcardQuery {
                                field: f.to_owned(),
                                value: self.opts.normalize_term(f, pattern),
                                case_insensitive: self.opts.analyze_wildcard,
                                rewrite: self.opts.rewrite,
                                max_determinized_states: self.opts.max_determinized_states,
                                boost: fb,
                            })
                        },
                    ));
                }

                Ok(self.build_text_query(fields, value, boost))
            }
            other => Err(parsing_err(format!(
                "unexpected token {other:?} in query_string"
            ))),
        }
    }

    /// Query for analyzed text over `fields`.
    fn build_text_query(&self, fields: &[ResolvedField], text: &str, boost: f32) -> Query {
        if self.opts.query_type == MultiMatchType::CrossFields && fields.len() > 1 {
            return Query::MultiMatch(MultiMatchQuery {
                query_type: MultiMatchType::CrossFields,
                tie_breaker: self.opts.tie_breaker,
                operator: self.opts.default_operator,
                analyzer: self.opts.analyzer.clone(),
                lenient: Some(self.opts.lenient),
                boost,
                mapping_boosts: self.opts.mapping_boosts.clone(),
                ..MultiMatchQuery::new(
                    text,
                    fields
                        .iter()
                        .map(|f| format!("{}^{}", f.name, f.boost))
                        .collect(),
                )
            });
        }
        combine_across_fields(
            fields,
            self.opts.query_type,
            self.opts.tie_breaker,
            boost,
            |f, fb| match self.opts.query_type {
                MultiMatchType::BoolPrefix => Query::MatchBoolPrefix(MatchBoolPrefixQuery {
                    lenient: self.opts.lenient,
                    field: f.to_owned(),
                    query: text.to_owned(),
                    operator: self.opts.default_operator,
                    minimum_should_match: None,
                    analyzer: self.opts.analyzer.clone(),
                    fuzzy: None,
                    boost: fb,
                    mapping_boost: 1.0,
                }),
                MultiMatchType::Phrase => Query::MatchPhrase(MatchPhraseQuery {
                    field: f.to_owned(),
                    query: text.to_owned(),
                    slop: self.opts.phrase_slop,
                    analyzer: self.opts.analyzer.clone(),
                    zero_terms_query: crate::dsl::ZeroTermsQuery::None,
                    boost: fb,
                }),
                MultiMatchType::PhrasePrefix => Query::MatchPhrasePrefix(MatchPhrasePrefixQuery {
                    field: f.to_owned(),
                    query: text.to_owned(),
                    slop: self.opts.phrase_slop,
                    max_expansions: self.opts.fuzzy_max_expansions,
                    analyzer: self.opts.analyzer.clone(),
                    zero_terms_query: crate::dsl::ZeroTermsQuery::None,
                    boost: fb,
                }),
                _ => Query::Match(MatchQuery {
                    fuzzy: None,
                    lenient: self.opts.lenient,
                    field: f.to_owned(),
                    query: text.to_owned(),
                    operator: self.opts.default_operator,
                    minimum_should_match: None,
                    analyzer: self.opts.analyzer.clone(),
                    zero_terms_query: crate::dsl::ZeroTermsQuery::None,
                    boost: fb,
                    auto_generate_synonyms_phrase_query: true,
                }),
            },
        )
    }

    /// The query of a term that runs only while `search.allow_expensive_queries` is `true`:
    /// nothing when the query is lenient, a failure otherwise.
    fn expensive_term(&self, reason: String) -> QuorixResult<Query> {
        if self.opts.expensive_lenient {
            return Ok(Query::MatchNone(MatchNoneQuery));
        }
        Err(QuorixError::query_creation_failed(QuorixError::Generic {
            reason,
        }))
    }

    fn parse_optional_boost(&mut self) -> QuorixResult<f32> {
        if !matches!(self.peek(), Some(QsToken::Caret)) {
            return Ok(1.0);
        }
        self.pos += 1;
        let Some(QsToken::Term { value, .. }) = self.next() else {
            return Err(parsing_err("expected numeric boost after `^`"));
        };
        let boost = value
            .parse::<f32>()
            .map_err(|_| parsing_err(format!("invalid boost value [{value}]")))?;
        if !boost.is_finite() || boost < 0.0 {
            return Err(parsing_err(format!(
                "invalid boost [{boost}]: must be non-negative and finite"
            )));
        }
        Ok(boost)
    }

    fn parse_optional_slop(&mut self) -> QuorixResult<Option<u32>> {
        if !matches!(self.peek(), Some(QsToken::Tilde)) {
            return Ok(None);
        }
        self.pos += 1;
        if let Some(QsToken::Term { value, .. }) = self.peek()
            && value.chars().all(|c| c.is_ascii_digit())
        {
            let v = value
                .parse::<u32>()
                .map_err(|_| parsing_err(format!("invalid phrase slop [{value}]")))?;
            self.pos += 1;
            return Ok(Some(v));
        }
        Ok(Some(0))
    }

    fn parse_optional_fuzziness(&mut self) -> QuorixResult<Option<Fuzziness>> {
        if !matches!(self.peek(), Some(QsToken::Tilde)) {
            return Ok(None);
        }
        self.pos += 1;
        if let Some(QsToken::Term { value, .. }) = self.peek()
            && (value.chars().all(|c| c.is_ascii_digit()) || value.parse::<f32>().is_ok())
        {
            let raw = value.clone();
            self.pos += 1;
            if let Ok(n) = raw.parse::<usize>() {
                return Ok(Some(Fuzziness::EditDistance(n.min(2))));
            }
            if let Ok(f) = raw.parse::<f32>() {
                let d = if f >= 0.8 {
                    0
                } else if f >= 0.4 {
                    1
                } else {
                    2
                };
                return Ok(Some(Fuzziness::EditDistance(d)));
            }
            return Err(parsing_err(format!("invalid fuzziness value [{raw}]")));
        }
        Ok(Some(self.opts.fuzziness))
    }
}

fn coerce_qs_range_value(raw: &str, lenient: bool) -> QuorixResult<RangeValue> {
    if let Ok(i) = raw.parse::<i64>() {
        return Ok(RangeValue::Int(i));
    }
    if let Ok(f) = raw.parse::<f64>()
        && f.is_finite()
    {
        return Ok(RangeValue::Float(f));
    }
    let _ = lenient;
    Ok(RangeValue::Keyword(raw.to_owned()))
}

fn combine_across_fields(
    fields: &[ResolvedField],
    query_type: MultiMatchType,
    tie_breaker: f32,
    boost: f32,
    mut build: impl FnMut(&str, f32) -> Query,
) -> Query {
    if fields.is_empty() {
        return Query::match_none();
    }
    if fields.len() == 1 {
        let f = &fields[0];
        return build(&f.name, f.boost * boost);
    }
    let built: Vec<Query> = fields.iter().map(|f| build(&f.name, f.boost)).collect();
    match query_type {
        // The explicit requirement marks one clause spread over several fields: a request-level
        // `minimum_should_match` does not count fields.
        MultiMatchType::MostFields => Query::Bool(BoolQuery {
            should: built,
            minimum_should_match: Some(MinimumShouldMatch::integer(1)),
            boost,
            ..BoolQuery::default()
        }),
        MultiMatchType::BoolPrefix if (tie_breaker - 1.0).abs() <= f32::EPSILON => {
            Query::Bool(BoolQuery {
                should: built,
                minimum_should_match: Some(MinimumShouldMatch::integer(1)),
                boost,
                ..BoolQuery::default()
            })
        }
        _ => Query::DisMax(DisMaxQuery {
            queries: built,
            tie_breaker,
            boost,
        }),
    }
}

/// Applies the request's `minimum_should_match` to a parsed query string. It only counts the
/// clauses of a top-level boolean: nested groups and single clauses ignore it.
fn apply_top_level_msm(mut query: Query, msm: Option<&MinimumShouldMatch>) -> Query {
    let Some(msm) = msm else {
        return query;
    };
    match &mut query {
        Query::Bool(b) if b.minimum_should_match.is_none() => {
            // A purely negative query is completed with a required match-all clause.
            if b.must.is_empty() && b.filter.is_empty() && b.should.is_empty() {
                b.filter.push(Query::match_all());
            }
            b.minimum_should_match = Some(msm.clone());
        }
        Query::Match(m) => m.minimum_should_match = Some(msm.clone()),
        Query::MatchBoolPrefix(m) => m.minimum_should_match = Some(msm.clone()),
        Query::MultiMatch(m) => m.minimum_should_match = Some(msm.clone()),
        _ => {}
    }
    query
}

fn negate_sqs_clause(clause: Query) -> Query {
    Query::Bool(BoolQuery {
        should: vec![Query::match_all()],
        must_not: vec![clause],
        ..BoolQuery::default()
    })
}

fn apply_boost(q: Query, boost: f32) -> Query {
    if (boost - 1.0).abs() > f32::EPSILON {
        q.with_boost_multiplied(boost)
    } else {
        q
    }
}

// ============================================================================
// Error-tolerant `simple_query_string` parser (infallible for ANY UTF-8)
// ============================================================================

/// Parses an arbitrary UTF-8 string using OpenSearch/Lucene `simple_query_string` semantics.
///
/// **Invariant:** Never panics and never returns an error for ANY UTF-8 input string.
#[must_use]
pub fn parse_simple_query_string_infallible(
    input: &str,
    opts: &SimpleQueryStringParseOptions,
) -> Query {
    if input.is_empty() || opts.default_fields.is_empty() {
        return Query::match_none();
    }
    let flags = opts.flags;
    let chars: Vec<char> = input.chars().collect();
    // Lucene `SimpleQueryParser` semantics: each term expands across all target fields (summed for
    // terms, prefixes and fuzzy terms, best field for phrases) and the `+`, `|` and `-`
    // operators combine those clauses into a tree built by `SqsTree`.
    let mut p = SqsParser {
        chars: &chars,
        pos: 0,
        flags,
        opts,
    };
    let Some(q) = p.parse_or(0) else {
        return Query::match_none();
    };
    let q = apply_top_level_msm(q, opts.minimum_should_match.as_ref());
    apply_boost(q, opts.boost)
}

/// Occurrence of the clauses collected in one `simple_query_string` boolean node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SqsOccur {
    Must,
    Should,
}

/// Query tree under construction, mirroring Lucene `SimpleQueryParser`: the first clause is the
/// whole tree (`occur` is `None`); every further clause joins a node whose clauses share one
/// occurrence, and a change of occurrence nests the tree so far as a single clause of a new node.
struct SqsTop {
    occur: Option<SqsOccur>,
    clauses: Vec<Query>,
}

impl SqsTop {
    fn into_query(mut self) -> Query {
        let Some(occur) = self.occur else {
            return self.clauses.pop().unwrap_or_else(Query::match_none);
        };
        let mut bool_query = BoolQuery::default();
        match occur {
            SqsOccur::Must => bool_query.must = self.clauses,
            SqsOccur::Should => bool_query.should = self.clauses,
        }
        Query::Bool(bool_query)
    }
}

#[derive(Default)]
struct SqsTree {
    top: Option<SqsTop>,
    current: Option<SqsOccur>,
    previous: Option<SqsOccur>,
    depth: usize,
}

impl SqsTree {
    /// Adds one parsed term, phrase, or group. `not` is the number of `-` operators directly in
    /// front of it. The pending operator is consumed even when `branch` is `None`.
    fn add(&mut self, branch: Option<Query>, not: u32, default_occur: SqsOccur) {
        if let Some(mut branch) = branch {
            if not % 2 == 1 {
                branch = negate_sqs_clause(branch);
            }
            self.top = Some(match self.top.take() {
                None => SqsTop {
                    occur: None,
                    clauses: vec![branch],
                },
                Some(top) => {
                    let occur = self.current.unwrap_or(default_occur);
                    let mut clauses = if (self.previous == Some(occur) && top.occur == Some(occur))
                        || self.depth >= MAX_QUERY_STRING_DEPTH
                    {
                        top.clauses
                    } else {
                        self.depth += 1;
                        vec![top.into_query()]
                    };
                    clauses.push(branch);
                    self.previous = Some(occur);
                    SqsTop {
                        occur: Some(occur),
                        clauses,
                    }
                }
            });
        }
        self.current = None;
    }

    /// Sets the pending operator unless one is set already or there is nothing to combine with.
    fn set_operator(&mut self, occur: SqsOccur) {
        if self.current.is_none() && self.top.is_some() {
            self.current = Some(occur);
        }
    }
}

struct SqsParser<'a> {
    chars: &'a [char],
    pos: usize,
    flags: SimpleQueryStringFlags,
    opts: &'a SimpleQueryStringParseOptions,
}

impl<'a> SqsParser<'a> {
    /// Index of the `)` that closes the group whose `(` was just consumed.
    fn find_group_end(&self) -> Option<usize> {
        let escape = self.flags.contains(SimpleQueryStringFlags::ESCAPE);
        let mut precedence = 1_usize;
        let mut escaped = false;
        for (i, &c) in self.chars.iter().enumerate().skip(self.pos) {
            if escaped {
                escaped = false;
            } else if c == '\\' && escape {
                escaped = true;
            } else if c == '(' {
                precedence += 1;
            } else if c == ')' {
                precedence -= 1;
                if precedence == 0 {
                    return Some(i);
                }
            }
        }
        None
    }

    fn parse_or(&mut self, depth: usize) -> Option<Query> {
        let default_occur = match self.opts.default_operator {
            MatchOperator::And => SqsOccur::Must,
            MatchOperator::Or => SqsOccur::Should,
        };
        let mut tree = SqsTree::default();
        let mut not = 0_u32;

        while self.pos < self.chars.len() {
            let ch = self.chars[self.pos];
            let start = self.pos;

            if self.flags.contains(SimpleQueryStringFlags::PRECEDENCE) && ch == '(' {
                self.pos += 1;
                // An opening parenthesis without a closing one is ignored.
                if depth < MAX_QUERY_STRING_DEPTH
                    && let Some(end) = self.find_group_end()
                {
                    let mut sub = SqsParser {
                        chars: &self.chars[self.pos..end],
                        pos: 0,
                        flags: self.flags,
                        opts: self.opts,
                    };
                    let branch = sub.parse_or(depth + 1);
                    self.pos = end + 1;
                    tree.add(branch, not, default_occur);
                }
            } else if self.flags.contains(SimpleQueryStringFlags::PRECEDENCE) && ch == ')' {
                self.pos += 1;
            } else if self.flags.contains(SimpleQueryStringFlags::PHRASE) && ch == '"' {
                let branch = self.parse_phrase();
                tree.add(branch, not, default_occur);
            } else if self.flags.contains(SimpleQueryStringFlags::AND) && ch == '+' {
                self.pos += 1;
                tree.set_operator(SqsOccur::Must);
            } else if self.flags.contains(SimpleQueryStringFlags::OR) && ch == '|' {
                self.pos += 1;
                tree.set_operator(SqsOccur::Should);
            } else if self.flags.contains(SimpleQueryStringFlags::NOT) && ch == '-' {
                self.pos += 1;
                not += 1;
                // The negation must directly precede its term, so it is not reset here.
                continue;
            } else if self.flags.contains(SimpleQueryStringFlags::WHITESPACE)
                && matches!(ch, ' ' | '\t' | '\n' | '\r')
            {
                self.pos += 1;
            } else {
                let branch = self.parse_term();
                tree.add(branch, not, default_occur);
            }
            if self.pos == start {
                self.pos += 1;
            }
            not = 0;
        }

        tree.top.map(SqsTop::into_query)
    }

    fn parse_phrase(&mut self) -> Option<Query> {
        let start = self.pos;
        self.pos += 1; // consume opening `"`
        let mut text = String::new();
        let mut closed = false;
        while self.pos < self.chars.len() {
            let c = self.chars[self.pos];
            if self.flags.contains(SimpleQueryStringFlags::ESCAPE) && c == '\\' {
                if self.pos + 1 < self.chars.len() {
                    text.push(self.chars[self.pos + 1]);
                    self.pos += 2;
                } else {
                    self.pos += 1;
                }
                continue;
            }
            if c == '"' {
                self.pos += 1;
                closed = true;
                break;
            }
            text.push(c);
            self.pos += 1;
        }
        if !closed {
            // Per Lucene SimpleQueryParser, an unmatched quote degrades to a literal character
            // (skipped here) and resumes parsing right after it so following terms stay intact.
            self.pos = start + 1;
            return None;
        }
        let mut slop = 0_u32;
        if self.flags.has_slop() && self.pos < self.chars.len() && self.chars[self.pos] == '~' {
            self.pos += 1;
            let num_start = self.pos;
            while self.pos < self.chars.len() && self.chars[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos > num_start {
                let s: String = self.chars[num_start..self.pos].iter().collect();
                slop = s.parse::<u32>().unwrap_or(0);
            }
        }
        if text.is_empty() {
            return None;
        }
        Some(combine_across_fields(
            &self.opts.default_fields,
            MultiMatchType::BestFields,
            0.0,
            1.0,
            |f, fb| {
                let target = self.opts.quoted_field(f);
                Query::MatchPhrase(MatchPhraseQuery {
                    field: target,
                    query: text.clone(),
                    slop,
                    analyzer: self.opts.analyzer.clone(),
                    zero_terms_query: crate::dsl::ZeroTermsQuery::None,
                    boost: fb,
                })
            },
        ))
    }

    /// True when a term ends at `index`: end of input or an operator, whitespace or `~` that
    /// is enabled by the flags. Only a `*` that ends its term is the prefix operator; a `*`
    /// inside a term stays literal text.
    fn token_ends_at(&self, index: usize) -> bool {
        let Some(&c) = self.chars.get(index) else {
            return true;
        };
        (self.flags.contains(SimpleQueryStringFlags::WHITESPACE)
            && matches!(c, ' ' | '\t' | '\n' | '\r'))
            || (self.flags.contains(SimpleQueryStringFlags::AND) && c == '+')
            || (self.flags.contains(SimpleQueryStringFlags::OR) && c == '|')
            || (self.flags.contains(SimpleQueryStringFlags::PHRASE) && c == '"')
            || (self.flags.contains(SimpleQueryStringFlags::PRECEDENCE) && matches!(c, '(' | ')'))
    }

    fn parse_term(&mut self) -> Option<Query> {
        let mut text = String::new();
        let mut is_prefix = false;
        let mut fuzzy_dist: Option<u8> = None;

        while self.pos < self.chars.len() {
            let c = self.chars[self.pos];
            if self.flags.contains(SimpleQueryStringFlags::WHITESPACE)
                && matches!(c, ' ' | '\t' | '\n' | '\r')
            {
                break;
            }
            if self.flags.contains(SimpleQueryStringFlags::ESCAPE) && c == '\\' {
                if self.pos + 1 < self.chars.len() {
                    text.push(self.chars[self.pos + 1]);
                    self.pos += 2;
                } else {
                    self.pos += 1;
                }
                continue;
            }
            if (self.flags.contains(SimpleQueryStringFlags::AND) && c == '+')
                || (self.flags.contains(SimpleQueryStringFlags::OR) && c == '|')
                || (self.flags.contains(SimpleQueryStringFlags::PHRASE) && c == '"')
                || (self.flags.contains(SimpleQueryStringFlags::PRECEDENCE)
                    && matches!(c, '(' | ')'))
            {
                break;
            }
            if self.flags.contains(SimpleQueryStringFlags::PREFIX)
                && c == '*'
                && (text.is_empty() || self.token_ends_at(self.pos + 1))
            {
                self.pos += 1;
                if !text.is_empty() {
                    is_prefix = true;
                    break;
                }
                // Leading/dangling `*` ignored gracefully.
                continue;
            }
            if self.flags.contains(SimpleQueryStringFlags::FUZZY) && c == '~' {
                self.pos += 1;
                if !text.is_empty() {
                    let num_start = self.pos;
                    while self.pos < self.chars.len() && self.chars[self.pos].is_ascii_digit() {
                        self.pos += 1;
                    }
                    let dist = if self.pos > num_start {
                        let s: String = self.chars[num_start..self.pos].iter().collect();
                        s.parse::<u8>().unwrap_or(2).min(2)
                    } else {
                        2
                    };
                    fuzzy_dist = Some(dist);
                    break;
                }
                // Dangling `~` ignored gracefully.
                continue;
            }
            text.push(c);
            self.pos += 1;
        }

        if text.is_empty() {
            return None;
        }

        if is_prefix {
            let pat = if self.opts.analyze_wildcard {
                text.to_lowercase()
            } else {
                text
            };
            return Some(combine_across_fields(
                &self.opts.default_fields,
                MultiMatchType::MostFields,
                0.0,
                1.0,
                |f, fb| {
                    Query::Prefix(PrefixQuery {
                        rewrite: RewriteMode::ConstantScore,
                        field: f.to_owned(),
                        value: pat.clone(),
                        boost: fb,
                    })
                },
            ));
        }

        if let Some(dist) = fuzzy_dist {
            return Some(combine_across_fields(
                &self.opts.default_fields,
                MultiMatchType::MostFields,
                0.0,
                1.0,
                |f, fb| {
                    Query::Fuzzy(FuzzyQuery {
                        field: f.to_owned(),
                        value: text.clone(),
                        fuzziness: Fuzziness::EditDistance(usize::from(dist)),
                        prefix_length: self.opts.fuzzy_prefix_length,
                        max_expansions: self.opts.fuzzy_max_expansions,
                        transpositions: self.opts.fuzzy_transpositions,
                        rewrite: RewriteMode::TopTermsBlendedFreqs(self.opts.fuzzy_max_expansions),
                        boost: fb,
                    })
                },
            ));
        }

        Some(combine_across_fields(
            &self.opts.default_fields,
            MultiMatchType::MostFields,
            0.0,
            1.0,
            |f, fb| {
                Query::Match(MatchQuery {
                    fuzzy: None,
                    lenient: self.opts.lenient,
                    field: f.to_owned(),
                    query: text.clone(),
                    operator: self.opts.default_operator,
                    minimum_should_match: None,
                    analyzer: self.opts.analyzer.clone(),
                    zero_terms_query: crate::dsl::ZeroTermsQuery::None,
                    boost: fb,
                    auto_generate_synonyms_phrase_query: true,
                })
            },
        ))
    }
}

const EXPENSIVE_QUERIES: &str = "search.allow_expensive_queries";

fn expensive_reason(what: &str) -> String {
    format!("[{what}] queries cannot be executed when '{EXPENSIVE_QUERIES}' is set to false.")
}

/// A term with one trailing `*` and no other wildcard is a prefix query.
fn is_prefix_pattern(value: &str) -> bool {
    value
        .strip_suffix('*')
        .is_some_and(|head| !head.contains(['*', '?']))
}

#[cold]
#[inline(never)]
fn parsing_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

#[cfg(test)]
mod clause_tests {
    use super::*;

    fn parse(text: &str, fields: &[&str], operator: MatchOperator) -> Query {
        let opts = QueryStringParseOptions {
            default_fields: fields
                .iter()
                .map(|name| ResolvedField {
                    name: (*name).to_owned(),
                    boost: 1.0,
                })
                .collect(),
            default_operator: operator,
            ..QueryStringParseOptions::default()
        };
        parse_query_string_expr(text, &opts).unwrap()
    }

    fn text_of(query: &Query) -> &str {
        match query {
            Query::Match(m) => &m.query,
            other => panic!("expected a match clause, got {other:?}"),
        }
    }

    fn occurrences(query: &Query) -> (Vec<&str>, Vec<&str>, Vec<&str>) {
        let Query::Bool(b) = query else {
            panic!("expected bool, got {query:?}");
        };
        (
            b.must.iter().map(text_of).collect(),
            b.should.iter().map(text_of).collect(),
            b.must_not.iter().map(text_of).collect(),
        )
    }

    fn expensive(text: &str, lenient: bool) -> QuorixResult<Query> {
        let opts = QueryStringParseOptions {
            default_fields: vec![ResolvedField {
                name: "t".to_owned(),
                boost: 1.0,
            }],
            allow_expensive: false,
            expensive_lenient: lenient,
            ..QueryStringParseOptions::default()
        };
        parse_query_string_expr(text, &opts)
    }

    #[test]
    fn expensive_terms_are_refused_or_dropped_when_not_allowed() {
        for (text, what) in [
            ("re*", "prefix"),
            ("r?x", "wildcard"),
            ("a*b", "wildcard"),
            ("/re.*/", "regexp"),
            ("rex~1", "fuzzy"),
        ] {
            let err = expensive(text, false).unwrap_err().to_string();
            assert!(
                err.contains(&format!("[{what}] queries cannot be executed")),
                "{text}: {err}"
            );
            assert!(
                matches!(expensive(text, true), Ok(Query::MatchNone(_))),
                "{text}"
            );
        }
        assert!(matches!(expensive("plain", false), Ok(Query::Match(_))));
    }

    #[test]
    fn adjacent_terms_are_analyzed_as_one_clause() {
        let or = MatchOperator::Or;
        assert_eq!(text_of(&parse("a b c", &["t"], or)), "a b c");
        // Per field, so all terms of `a b` can be required in the same field.
        let Query::DisMax(d) = parse("a b", &["t", "u"], MatchOperator::And) else {
            panic!("expected dis_max");
        };
        assert!(d.queries.iter().all(|q| text_of(q) == "a b"));
        let q = parse("+a b c", &["t"], or);
        assert_eq!(occurrences(&q), (vec!["a"], vec!["b c"], vec![]));
        let q = parse("a b OR c", &["t"], or);
        assert_eq!(occurrences(&q), (vec![], vec!["a", "b", "c"], vec![]));
    }

    #[test]
    fn operators_set_the_occurrence_of_their_neighbours() {
        let q = parse("a OR b AND c", &["t"], MatchOperator::Or);
        assert_eq!(occurrences(&q), (vec!["b", "c"], vec!["a"], vec![]));
        let q = parse("a AND NOT b", &["t"], MatchOperator::Or);
        assert_eq!(occurrences(&q), (vec!["a"], vec![], vec!["b"]));
        let q = parse("a OR b c^2", &["t"], MatchOperator::And);
        assert_eq!(occurrences(&q), (vec!["c"], vec!["a", "b"], vec![]));
    }

    #[test]
    fn an_operator_followed_by_whitespace_is_text() {
        let q = parse("a - b", &["t"], MatchOperator::Or);
        assert_eq!(occurrences(&q), (vec![], vec!["a", "b"], vec![]));
        let q = parse("a -b", &["t"], MatchOperator::Or);
        assert_eq!(occurrences(&q), (vec![], vec!["a"], vec!["b"]));
    }

    #[test]
    fn escaped_wildcards_stay_literal_in_query_string() {
        let q1 = parse(r"a\?b*", &["t"], MatchOperator::Or);
        let Query::Wildcard(w1) = q1 else {
            panic!("expected wildcard query, got {q1:?}");
        };
        assert_eq!(w1.value, r"a\?b*");
        let dfa1 = crate::automaton::compile_wildcard(&w1.value, false, 10_000).unwrap();
        assert!(dfa1.matches(b"a?b123"));
        assert!(!dfa1.matches(b"axb123"));

        let q2 = parse(r"a\\*", &["t"], MatchOperator::Or);
        let Query::Wildcard(w2) = q2 else {
            panic!("expected wildcard query, got {q2:?}");
        };
        assert_eq!(w2.value, r"a\\*");
        let dfa2 = crate::automaton::compile_wildcard(&w2.value, false, 10_000).unwrap();
        assert!(dfa2.matches(br"a\b123"));
        assert!(!dfa2.matches(b"a*b123"));
    }

    #[test]
    fn bool_prefix_uses_dis_max_when_tie_breaker_differs_from_one() {
        let fields = vec![
            ResolvedField {
                name: "a".to_owned(),
                boost: 1.0,
            },
            ResolvedField {
                name: "b".to_owned(),
                boost: 1.0,
            },
        ];
        let dis = combine_across_fields(&fields, MultiMatchType::BoolPrefix, 0.3, 1.0, |f, fb| {
            Query::MatchBoolPrefix(MatchBoolPrefixQuery {
                boost: fb,
                ..MatchBoolPrefixQuery::new(f, "fat")
            })
        });
        let Query::DisMax(d) = dis else {
            panic!("expected dis_max for tie_breaker=0.3, got {dis:?}");
        };
        assert!((d.tie_breaker - 0.3).abs() < f32::EPSILON);

        let b = combine_across_fields(&fields, MultiMatchType::BoolPrefix, 1.0, 1.0, |f, fb| {
            Query::MatchBoolPrefix(MatchBoolPrefixQuery {
                boost: fb,
                ..MatchBoolPrefixQuery::new(f, "fat")
            })
        });
        assert!(matches!(b, Query::Bool(_)));
    }

    #[test]
    fn numeric_range_date_math_errors_unless_lenient() {
        let range = Query::Range(RangeQuery {
            relation: crate::dsl::RangeRelation::Intersects,
            field: "ts".to_owned(),
            lower: RangeBound::Included(RangeValue::Keyword("now-10m".to_owned())),
            upper: RangeBound::Included(RangeValue::Keyword("now".to_owned())),
            boost: 1.0,
        });
        let kind_of = |f: &str| (f == "ts").then(|| "long".to_owned());
        let err = reject_numeric_date_math_ranges(range.clone(), false, &kind_of)
            .expect_err("strict query_string must reject date math on long");
        assert!(err.to_string().contains("For input string: \"now-10m\""));

        let lenient_out =
            reject_numeric_date_math_ranges(range.clone(), true, &kind_of).expect("lenient ok");
        assert!(matches!(lenient_out, Query::MatchNone(_)));

        let date_kind = |f: &str| (f == "ts").then(|| "date".to_owned());
        let date_out =
            reject_numeric_date_math_ranges(range, false, &date_kind).expect("date field allowed");
        assert!(matches!(date_out, Query::Range(_)));
    }
}
