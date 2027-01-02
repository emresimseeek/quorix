//! Streaming zero-DOM `sonic_rs::parser::Parser` parser OpenSearch Query DSL
//!.
//!
//! Strictly avoids any JSON DOM allocation (`sonic_rs::Value`, `Object`, `Array`, `json!`,
//! `serde_json::Value`). Every syntax, type, or unknown-query error is returned as
//! [`QuorixError::Parsing`] with 1-based `line` and `col` coordinates.

use quorix_common::{QuorixError, QuorixResult};
use quorix_index::{
    parse_explicit_date_epoch_millis, parse_slash_date, parse_strict_date_optional_time,
};
use sonic_rs::{
    Read,
    parser::{Parser, Reference},
    reader::Reader as _,
};

use super::ast::{
    BoolQuery, BoostMode, BoostingQuery, CombinedFieldsQuery, CommonMinimumShouldMatch,
    CommonTermsQuery, ConstantScoreQuery, DEFAULT_MAX_EXPANSIONS, DecayFunction, DecayKind,
    DisMaxQuery, DistanceFeatureQuery, DistanceOrigin, ExistsQuery, FieldValueFactorFunction,
    FieldValueFactorModifier, FunctionScoreQuery, FuzzyOptions, FuzzyQuery, HasChildQuery,
    HasParentQuery, HybridQuery, IdsQuery, InnerHitsSpec, IntervalAllOfRule, IntervalAnyOfRule,
    IntervalFilter, IntervalFuzzyRule, IntervalMatchRule, IntervalPrefixRule, IntervalRegexpRule,
    IntervalRule, IntervalWildcardRule, IntervalsQuery, KnnMethodParameters, KnnQuery,
    MatchAllQuery, MatchBoolPrefixQuery, MatchNoneQuery, MatchOperator, MatchPhrasePrefixQuery,
    MatchPhraseQuery, MatchQuery, MinimumShouldMatch, MltDocRef, MoreLikeThisLike,
    MoreLikeThisQuery, MsmClause, MsmSimple, MultiMatchQuery, MultiMatchType, MultiValueMode,
    NestedQuery, NestedScoreMode, NeuralQuery, NeuralSparseMethodParams, NeuralSparseQuery,
    ParentIdQuery, PinnedDocRef, PinnedQuery, PrefixQuery, Query, QueryStringQuery,
    RandomScoreFunction, RangeBound, RangeQuery, RangeRelation, RangeValue, RankFeatureFunction,
    RankFeatureQuery, RankFeaturesQuery, RegexpQuery, ScoreFunction, ScoreFunctionKind, ScoreMode,
    ScriptQuery, ScriptScoreQuery, SimpleQueryStringQuery, TermQuery, TermValue, TermsLookupQuery,
    TermsQuery, TermsSetQuery, WildcardQuery, ZeroTermsQuery,
};
use super::span_ast::{
    SpanContainingQuery, SpanFieldMaskingQuery, SpanFirstQuery, SpanMultiQuery, SpanNearQuery,
    SpanNotQuery, SpanOrQuery, SpanQuery, SpanTermQuery, SpanWithinQuery,
};
use crate::automaton::{
    DEFAULT_FUZZY_MAX_EXPANSIONS, DEFAULT_MAX_DETERMINIZED_STATES, Fuzziness, RegexpFlags,
    RewriteMode,
};
use crate::multi_field::{DEFAULT_COMMON_CUTOFF_FREQUENCY, parse_field_boost_spec};
use crate::query_string::parse_simple_query_string_flags;
use crate::script_exec::{ScriptParam, ScriptSpec};

/// Maximum JSON container nesting depth accepted by the Query DSL parser.
pub const MAX_QUERY_DEPTH: usize = 64;

/// Parses a UTF-8 JSON Query DSL string into a [`Query`] AST using zero-DOM streaming SAX.
pub fn parse_query_dsl(input: &str) -> QuorixResult<Query> {
    parse_query_dsl_bytes(input.as_bytes())
}

/// Parses UTF-8 JSON Query DSL bytes into a [`Query`] AST using zero-DOM streaming SAX.
pub fn parse_query_dsl_bytes(input: &[u8]) -> QuorixResult<Query> {
    let mut reader = QueryParser::new(input)?;
    let query = reader.parse_query_object(1)?;
    if reader.skip_ws().is_some() {
        return Err(reader.error_at_prev("trailing characters after Query DSL JSON"));
    }
    Ok(query)
}

/// Parses an OpenSearch `minimum_should_match` expression string.
///
/// Supports integers (`"2"`), negative integers (`"-1"`), percentages (`"75%"`, `"-25%"`),
/// and conditional expressions (`"3<90%"`, `"2<-25% 9<-3"`).
pub fn parse_minimum_should_match(spec: &str) -> QuorixResult<MinimumShouldMatch> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(parsing_error_no_pos(
            "minimum_should_match must not be empty",
        ));
    }

    let mut default: Option<MsmSimple> = None;
    let mut clauses: Vec<MsmClause> = Vec::new();
    let mut seen_conditional = false;

    for token in trimmed.split_ascii_whitespace() {
        if let Some((thresh_str, rule_str)) = token.split_once('<') {
            seen_conditional = true;
            let threshold = thresh_str.parse::<usize>().map_err(|_| {
                parsing_error_no_pos(format!(
                    "invalid minimum_should_match threshold [{thresh_str}] in [{spec}]"
                ))
            })?;
            let spec_rule = parse_msm_simple(rule_str, spec)?;
            clauses.push(MsmClause {
                threshold,
                spec: spec_rule,
            });
        } else {
            if seen_conditional || default.is_some() {
                return Err(parsing_error_no_pos(format!(
                    "invalid minimum_should_match specification [{spec}]"
                )));
            }
            default = Some(parse_msm_simple(token, spec)?);
        }
    }

    if clauses.is_empty() {
        return Ok(MinimumShouldMatch::Simple(default.ok_or_else(|| {
            parsing_error_no_pos("minimum_should_match must not be empty")
        })?));
    }

    clauses.sort_by_key(|c| c.threshold);
    Ok(MinimumShouldMatch::Conditional { default, clauses })
}

fn parse_msm_simple(token: &str, full_spec: &str) -> QuorixResult<MsmSimple> {
    if let Some(pct_str) = token.strip_suffix('%') {
        let pct = pct_str.parse::<i32>().map_err(|_| {
            QuorixError::query_creation_failed(QuorixError::Typed {
                status: 400,
                error_type: "number_format_exception".to_owned(),
                reason: format!("For input string: \"{pct_str}\""),
                caused_by: None,
            })
        })?;
        Ok(MsmSimple::Percentage(pct as f32))
    } else {
        let n = token.parse::<i32>().map_err(|_| {
            parsing_error_no_pos(format!(
                "invalid minimum_should_match integer [{token}] in [{full_spec}]"
            ))
        })?;
        Ok(MsmSimple::Integer(n))
    }
}

/// One parsed `range` bound before `format` and `time_zone` are applied to string values.
enum RangeEnd {
    Unset,
    Null,
    Raw(String),
    Value(RangeValue),
}

struct QueryParser<'de> {
    parser: Parser<Read<'de>>,
    input: &'de [u8],
    str_buf: Vec<u8>,
}

impl<'de> QueryParser<'de> {
    fn new(input: &'de [u8]) -> QuorixResult<Self> {
        let parser = Parser::new(Read::from(input));
        if let Err(err) = parser.read.check_utf8_final() {
            let invalid_pos = parser.read.next_invalid_utf8().min(input.len());
            return Err(parsing_error(
                input,
                invalid_pos,
                format!("invalid UTF-8 in Query DSL: {err}"),
            ));
        }
        Ok(Self {
            parser,
            input,
            str_buf: Vec::with_capacity(64),
        })
    }

    #[inline]
    fn skip_ws(&mut self) -> Option<u8> {
        self.parser.skip_space()
    }

    #[inline]
    fn peek_ws(&mut self) -> Option<u8> {
        while let Some(b) = self.parser.read.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.parser.read.eat(1);
            } else {
                return Some(b);
            }
        }
        None
    }

    #[inline]
    fn error(&self, reason: impl Into<String>) -> QuorixError {
        parsing_error(self.input, self.parser.offset(), reason)
    }

    #[inline]
    fn error_at_prev(&self, reason: impl Into<String>) -> QuorixError {
        parsing_error(self.input, self.parser.offset().saturating_sub(1), reason)
    }

    #[inline]
    fn check_depth(&self, depth: usize) -> QuorixResult<()> {
        if depth > MAX_QUERY_DEPTH {
            Err(self.error_at_prev(format!(
                "Query DSL nesting depth exceeded maximum ({MAX_QUERY_DEPTH})"
            )))
        } else {
            Ok(())
        }
    }

    fn expect_byte(&mut self, expected: u8, what: &str) -> QuorixResult<()> {
        match self.skip_ws() {
            Some(b) if b == expected => Ok(()),
            Some(_) => Err(self.error_at_prev(format!("expected {what}"))),
            None => Err(self.error(format!("unexpected EOF while expecting {what}"))),
        }
    }

    fn expect_colon(&mut self) -> QuorixResult<()> {
        self.expect_byte(b':', "`:` after object key")
    }

    fn read_string(&mut self) -> QuorixResult<String> {
        self.expect_byte(b'"', "JSON string")?;
        self.read_string_after_quote()
    }

    fn read_string_after_quote(&mut self) -> QuorixResult<String> {
        self.str_buf.clear();
        let input = self.input;
        match self
            .parser
            .parse_str(&mut self.str_buf)
            .map_err(|e| sonic_err_at(input, &e))?
        {
            Reference::Borrowed(s) => Ok(s.to_owned()),
            Reference::Copied(s) => Ok(s.to_owned()),
        }
    }

    fn parse_literal_after_first(&mut self, literal: &[u8]) -> QuorixResult<()> {
        for &expected in &literal[1..] {
            match self.parser.read.next() {
                Some(b) if b == expected => {}
                _ => {
                    return Err(self.error_at_prev(format!(
                        "invalid JSON literal; expected `{}`",
                        std::str::from_utf8(literal).unwrap_or("?")
                    )));
                }
            }
        }
        Ok(())
    }

    /// Reads raw JSON number lexical bytes starting with `first` (already consumed).
    fn read_number_raw(&mut self, first: u8) -> QuorixResult<String> {
        let mut raw = String::with_capacity(16);
        raw.push(first as char);
        while let Some(b) = self.parser.read.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.parser.read.eat(1);
                raw.push(b as char);
            } else {
                break;
            }
        }
        // Validate via f64 parse so malformed numbers like "1.2.3" or "-" fail loudly.
        if raw.parse::<f64>().is_err() {
            return Err(self.error_at_prev(format!("invalid JSON number [{raw}]")));
        }
        Ok(raw)
    }

    fn skip_json_value(&mut self, depth: usize) -> QuorixResult<()> {
        self.check_depth(depth)?;
        match self.skip_ws() {
            Some(b'"') => {
                self.str_buf.clear();
                let input = self.input;
                self.parser
                    .parse_str(&mut self.str_buf)
                    .map_err(|e| sonic_err_at(input, &e))?;
                Ok(())
            }
            Some(b'{') => {
                let mut first = true;
                loop {
                    match self.peek_ws() {
                        Some(b'}') => {
                            self.parser.read.eat(1);
                            return Ok(());
                        }
                        Some(b',') if !first => {
                            self.parser.read.eat(1);
                        }
                        Some(b'"') if first => {}
                        _ => return Err(self.error("expected object key or `}`")),
                    }
                    first = false;
                    let _ = self.read_string()?;
                    self.expect_colon()?;
                    self.skip_json_value(depth + 1)?;
                }
            }
            Some(b'[') => {
                let mut first = true;
                loop {
                    match self.peek_ws() {
                        Some(b']') => {
                            self.parser.read.eat(1);
                            return Ok(());
                        }
                        Some(b',') if !first => {
                            self.parser.read.eat(1);
                        }
                        Some(_) if first => {}
                        _ => return Err(self.error("expected array element or `]`")),
                    }
                    first = false;
                    self.skip_json_value(depth + 1)?;
                }
            }
            Some(b't') => self.parse_literal_after_first(b"true"),
            Some(b'f') => self.parse_literal_after_first(b"false"),
            Some(b'n') => self.parse_literal_after_first(b"null"),
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                let _ = self.read_number_raw(b)?;
                Ok(())
            }
            Some(_) => Err(self.error_at_prev("unexpected character in JSON value")),
            None => Err(self.error("unexpected EOF while skipping JSON value")),
        }
    }

    fn parse_boost_value(&mut self) -> QuorixResult<f32> {
        let boost = match self.skip_ws() {
            Some(b'"') => {
                let s = self.read_string_after_quote()?;
                s.parse::<f32>()
                    .map_err(|_| self.error_at_prev(format!("invalid boost string [{s}]")))?
            }
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                let raw = self.read_number_raw(b)?;
                raw.parse::<f32>()
                    .map_err(|_| self.error_at_prev(format!("invalid boost number [{raw}]")))?
            }
            Some(_) => return Err(self.error_at_prev("expected numeric or string boost value")),
            None => return Err(self.error("unexpected EOF while parsing boost")),
        };
        if !boost.is_finite() || boost < 0.0 {
            return Err(self.error_at_prev(format!(
                "invalid boost [{boost}]: must be a non-negative finite number"
            )));
        }
        Ok(boost)
    }

    fn parse_msm_value(&mut self) -> QuorixResult<MinimumShouldMatch> {
        match self.skip_ws() {
            Some(b'"') => {
                let s = self.read_string_after_quote()?;
                parse_minimum_should_match(&s).map_err(|e| match e {
                    QuorixError::Parsing { reason, .. } => self.error_at_prev(reason),
                    other => other,
                })
            }
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                let raw = self.read_number_raw(b)?;
                let n = raw.parse::<i32>().map_err(|_| {
                    self.error_at_prev(format!("invalid integer minimum_should_match [{raw}]"))
                })?;
                Ok(MinimumShouldMatch::integer(n))
            }
            Some(_) => {
                Err(self.error_at_prev("expected string or integer for minimum_should_match"))
            }
            None => Err(self.error("unexpected EOF while parsing minimum_should_match")),
        }
    }

    fn parse_term_value(&mut self) -> QuorixResult<TermValue> {
        match self.skip_ws() {
            Some(b'"') => Ok(TermValue::String(self.read_string_after_quote()?)),
            Some(b't') => {
                self.parse_literal_after_first(b"true")?;
                Ok(TermValue::Bool(true))
            }
            Some(b'f') => {
                self.parse_literal_after_first(b"false")?;
                Ok(TermValue::Bool(false))
            }
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                let raw = self.read_number_raw(b)?;
                parse_number_to_term_value(&raw)
                    .ok_or_else(|| self.error_at_prev(format!("invalid numeric value [{raw}]")))
            }
            Some(_) => Err(self.error_at_prev("expected scalar value in term/terms query")),
            None => Err(self.error("unexpected EOF while parsing term value")),
        }
    }

    fn parse_range_value(&mut self) -> QuorixResult<Option<RangeValue>> {
        match self.skip_ws() {
            Some(b'n') => {
                self.parse_literal_after_first(b"null")?;
                Ok(None)
            }
            Some(b'"') => {
                let s = self.read_string_after_quote()?;
                Ok(Some(coerce_range_string(&s)))
            }
            Some(b't') => {
                self.parse_literal_after_first(b"true")?;
                Ok(Some(RangeValue::Keyword("true".to_owned())))
            }
            Some(b'f') => {
                self.parse_literal_after_first(b"false")?;
                Ok(Some(RangeValue::Keyword("false".to_owned())))
            }
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                let raw = self.read_number_raw(b)?;
                let val = parse_number_to_range_value(&raw)
                    .ok_or_else(|| self.error_at_prev(format!("invalid range bound [{raw}]")))?;
                Ok(Some(val))
            }
            Some(_) => Err(self.error_at_prev("expected numeric, string, or null range bound")),
            None => Err(self.error("unexpected EOF while parsing range bound")),
        }
    }

    fn parse_string_or_scalar_as_string(&mut self) -> QuorixResult<String> {
        match self.skip_ws() {
            Some(b'"') => self.read_string_after_quote(),
            Some(b't') => {
                self.parse_literal_after_first(b"true")?;
                Ok("true".to_owned())
            }
            Some(b'f') => {
                self.parse_literal_after_first(b"false")?;
                Ok("false".to_owned())
            }
            Some(b) if b == b'-' || b.is_ascii_digit() => self.read_number_raw(b),
            Some(_) => Err(self.error_at_prev("expected string or scalar value")),
            None => Err(self.error("unexpected EOF while parsing scalar string")),
        }
    }

    /// Parses a single query object `{ "<query_type>": { ... } }`.
    fn parse_query_object(&mut self, depth: usize) -> QuorixResult<Query> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "query object `{`")?;
        if self.peek_ws() == Some(b'}') {
            self.parser.read.eat(1);
            let (line, col) = line_col_at(self.input, self.parser.offset().saturating_sub(1));
            return Err(QuorixError::IllegalArgument {
                reason: format!("query malformed, empty clause found at [{line}:{col}]"),
            });
        }

        let query_name = self.read_string()?;
        self.expect_colon()?;
        if self.peek_ws() != Some(b'{') {
            return Err(self.error(format!(
                "[{query_name}] query malformed, no start_object after query name"
            )));
        }

        let query = match query_name.as_str() {
            "match_all" => self.parse_match_all(depth + 1)?,
            "match_none" => self.parse_match_none(depth + 1)?,
            "term" => self.parse_term(depth + 1)?,
            "terms" => self.parse_terms(depth + 1)?,
            "ids" => self.parse_ids(depth + 1)?,
            "_quorix_shards" => self.parse_shard_selection(depth + 1)?,
            "exists" => self.parse_exists(depth + 1)?,
            "prefix" => self.parse_prefix(depth + 1)?,
            "range" => self.parse_range(depth + 1)?,
            "terms_set" => self.parse_terms_set(depth + 1)?,
            "wildcard" => self.parse_wildcard(depth + 1)?,
            "regexp" => self.parse_regexp(depth + 1)?,
            "fuzzy" => self.parse_fuzzy(depth + 1)?,
            "match" => self.parse_match(depth + 1)?,
            "match_phrase" => self.parse_match_phrase(depth + 1)?,
            "match_phrase_prefix" => self.parse_match_phrase_prefix(depth + 1)?,
            "match_bool_prefix" => self.parse_match_bool_prefix(depth + 1)?,
            "multi_match" => self.parse_multi_match(depth + 1)?,
            "combined_fields" => self.parse_combined_fields(depth + 1)?,
            "common" => self.parse_common_terms(depth + 1)?,
            "query_string" => self.parse_query_string(depth + 1)?,
            "simple_query_string" => self.parse_simple_query_string(depth + 1)?,
            "intervals" => self.parse_intervals(depth + 1)?,
            "geo_bounding_box" => self.parse_geo_bounding_box(depth + 1)?,
            "geo_distance" => self.parse_geo_distance(depth + 1)?,
            "geo_polygon" => self.parse_geo_polygon(depth + 1)?,
            "geo_grid" => self.parse_geo_grid(depth + 1)?,
            "geo_shape" => self.parse_geo_shape(depth + 1, false)?,
            "shape" | "xy_shape" => self.parse_geo_shape(depth + 1, true)?,
            "span_term" => self.parse_span_root("span_term", depth + 1)?,
            "span_near" => self.parse_span_root("span_near", depth + 1)?,
            "span_or" => self.parse_span_root("span_or", depth + 1)?,
            "span_not" => self.parse_span_root("span_not", depth + 1)?,
            "span_first" => self.parse_span_root("span_first", depth + 1)?,
            "span_multi" => self.parse_span_root("span_multi", depth + 1)?,
            "span_containing" => self.parse_span_root("span_containing", depth + 1)?,
            "span_within" => self.parse_span_root("span_within", depth + 1)?,
            "span_field_masking" | "field_masking_span" => {
                self.parse_span_root("span_field_masking", depth + 1)?
            }
            "bool" => self.parse_bool(depth + 1)?,
            "constant_score" => self.parse_constant_score(depth + 1)?,
            "boosting" => self.parse_boosting(depth + 1)?,
            "dis_max" => self.parse_dis_max(depth + 1)?,
            "function_score" => self.parse_function_score(depth + 1)?,
            "more_like_this" => self.parse_more_like_this(depth + 1)?,
            "pinned" => self.parse_pinned(depth + 1)?,
            "distance_feature" => self.parse_distance_feature(depth + 1)?,
            "rank_feature" => self.parse_rank_feature(depth + 1)?,
            "rank_features" => self.parse_rank_features(depth + 1)?,
            "neural" => self.parse_neural(depth + 1)?,
            "neural_sparse" => self.parse_neural_sparse(depth + 1)?,
            "nested" => self.parse_nested(depth + 1)?,
            "has_child" => self.parse_has_child(depth + 1)?,
            "has_parent" => self.parse_has_parent(depth + 1)?,
            "parent_id" => self.parse_parent_id(depth + 1)?,
            "knn" => self.parse_knn(depth + 1)?,
            "hybrid" => self.parse_hybrid(depth + 1)?,
            "script" => self.parse_script_query()?,
            "script_score" => self.parse_script_score_query(depth + 1)?,
            "sltr" => self.parse_sltr_query(depth + 1)?,
            "wrapper" => self.parse_wrapper(depth + 1)?,
            other => {
                return Err(self.error(format!(
                    "unknown query [{other}]{}",
                    quorix_common::suggest::did_you_mean(other, QUERY_NAMES)
                )));
            }
        };

        match self.skip_ws() {
            Some(b'}') => Ok(query),
            Some(b',') => Err(self.error_at_prev(format!(
                "query object must contain exactly one top-level query clause after [{query_name}]"
            ))),
            Some(_) => Err(self.error_at_prev("expected `}` closing query object")),
            None => Err(self.error("unexpected EOF while closing query object")),
        }
    }

    fn for_each_object_field<F>(&mut self, mut on_field: F) -> QuorixResult<()>
    where
        F: FnMut(&mut Self, &str) -> QuorixResult<()>,
    {
        self.expect_byte(b'{', "`{`")?;
        let mut first = true;
        loop {
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                    return Ok(());
                }
                Some(b',') if !first => {
                    self.parser.read.eat(1);
                }
                Some(b'"') if first => {}
                Some(_) => return Err(self.error("expected object field name or `}`")),
                None => return Err(self.error("unexpected EOF inside JSON object")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            on_field(self, &key)?;
        }
    }

    fn expect_single_field_object<T, F>(&mut self, query_name: &str, mut f: F) -> QuorixResult<T>
    where
        F: FnMut(&mut Self, String) -> QuorixResult<T>,
    {
        self.expect_byte(b'{', "`{`")?;
        if self.peek_ws() == Some(b'}') {
            if query_name == "range" {
                return Err(QuorixError::IllegalArgument {
                    reason: "field name is null or empty".to_owned(),
                });
            }
            return Err(self.error(format!("[{query_name}] query requires a field")));
        }
        let field = self.read_string()?;
        self.expect_colon()?;
        let out = f(self, field)?;
        match self.skip_ws() {
            Some(b'}') => Ok(out),
            Some(b',') => Err(self.error_at_prev(format!(
                "[{query_name}] query does not support multiple fields"
            ))),
            Some(_) => Err(self.error_at_prev("expected `}`")),
            None => Err(self.error("unexpected EOF")),
        }
    }

    fn parse_match_all(&mut self, _depth: usize) -> QuorixResult<Query> {
        let mut boost = 1.0_f32;
        self.for_each_object_field(|this, key| match key {
            "boost" => {
                boost = this.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => Err(this.error(format!(
                "[match_all] query does not support field [{other}]"
            ))),
        })?;
        Ok(Query::MatchAll(MatchAllQuery { boost }))
    }

    fn parse_match_none(&mut self, _depth: usize) -> QuorixResult<Query> {
        self.for_each_object_field(|this, key| match key {
            "boost" => {
                let _ = this.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => Err(this.error(format!(
                "[match_none] query does not support field [{other}]"
            ))),
        })?;
        Ok(Query::MatchNone(MatchNoneQuery))
    }

    fn parse_term(&mut self, _depth: usize) -> QuorixResult<Query> {
        self.expect_single_field_object("term", |this, field| {
            if this.peek_ws() == Some(b'{') {
                let mut value: Option<TermValue> = None;
                let mut boost = 1.0_f32;
                let mut case_insensitive = false;
                this.for_each_object_field(|p, key| match key {
                    "value" => {
                        value = Some(p.parse_term_value()?);
                        Ok(())
                    }
                    "boost" => {
                        boost = p.parse_boost_value()?;
                        Ok(())
                    }
                    "case_insensitive" => {
                        case_insensitive = p.parse_bool_value()?;
                        Ok(())
                    }
                    "_name" => {
                        let _ = p.read_string()?;
                        Ok(())
                    }
                    other => {
                        Err(p.error(format!("[term] query does not support parameter [{other}]")))
                    }
                })?;
                let val = value
                    .ok_or_else(|| this.error_at_prev("[term] query requires [value] parameter"))?;
                if field == "_id" {
                    // OpenSearch matches `_id` verbatim even when `case_insensitive` is set.
                    return Ok(Query::Ids(IdsQuery {
                        values: vec![val.as_term_string().into_owned()],
                        boost,
                    }));
                }
                if case_insensitive {
                    let s = val.as_term_string();
                    return Ok(Query::Wildcard(WildcardQuery {
                        field,
                        value: escape_wildcard_literal(&s),
                        case_insensitive: true,
                        rewrite: RewriteMode::ConstantScore,
                        max_determinized_states: DEFAULT_MAX_DETERMINIZED_STATES,
                        boost,
                    }));
                }
                Ok(Query::Term(TermQuery {
                    doc_freq: None,
                    field,
                    value: val,
                    boost,
                }))
            } else {
                let val = this.parse_term_value()?;
                if field == "_id" {
                    return Ok(Query::Ids(IdsQuery {
                        values: vec![val.as_term_string().into_owned()],
                        boost: 1.0,
                    }));
                }
                Ok(Query::Term(TermQuery {
                    doc_freq: None,
                    field,
                    value: val,
                    boost: 1.0,
                }))
            }
        })
    }

    fn parse_terms(&mut self, depth: usize) -> QuorixResult<Query> {
        let mut field: Option<String> = None;
        let mut values: Vec<TermValue> = Vec::new();
        let mut lookup: Option<TermsLookupQuery> = None;
        let mut bitmap = false;
        let mut boost = 1.0_f32;

        self.for_each_object_field(|this, key| match key {
            "boost" => {
                boost = this.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            "value_type" => {
                let v = this.read_string()?;
                bitmap = match v.to_ascii_lowercase().as_str() {
                    "default" => false,
                    "bitmap" => true,
                    other => {
                        return Err(this.error_at_prev(format!(
                            "No enum constant ValueType.{}",
                            other.to_ascii_uppercase()
                        )));
                    }
                };
                Ok(())
            }
            other => {
                if field.is_some() {
                    return Err(this.error(format!(
                        "[terms] query does not support multiple fields ([{other}])"
                    )));
                }
                field = Some(other.to_owned());
                if this.peek_ws() == Some(b'{') {
                    lookup = Some(this.parse_terms_lookup(other, depth)?);
                    return Ok(());
                }
                this.expect_byte(b'[', "array of values in [terms] query")?;
                let mut first = true;
                loop {
                    match this.peek_ws() {
                        Some(b']') => {
                            this.parser.read.eat(1);
                            break;
                        }
                        Some(b',') if !first => {
                            this.parser.read.eat(1);
                        }
                        Some(_) if first => {}
                        _ => return Err(this.error("expected value or `]` in [terms] query")),
                    }
                    first = false;
                    values.push(this.parse_term_value()?);
                }
                Ok(())
            }
        })?;

        let field = field.ok_or_else(|| {
            self.error_at_prev(
                "[terms] query requires a field name, followed by array of terms or a document lookup specification",
            )
        })?;
        if let Some(mut lookup) = lookup {
            lookup.bitmap = bitmap;
            lookup.boost = boost;
            return Ok(Query::TermsLookup(Box::new(lookup)));
        }
        if bitmap {
            let [TermValue::String(encoded)] = values.as_slice() else {
                return Err(self.error_at_prev(
                    "Invalid value for bitmap type: Expected a single-element array with a base64 encoded serialized bitmap.",
                ));
            };
            values = crate::terms_lookup::decode_bitmap(encoded)
                .map_err(|e| self.error_at_prev(e.to_string()))?;
        }
        if field == "_id" {
            return Ok(Query::Ids(IdsQuery {
                values: values
                    .iter()
                    .map(|v| v.as_term_string().into_owned())
                    .collect(),
                boost,
            }));
        }
        Ok(Query::Terms(TermsQuery {
            field,
            values,
            boost,
        }))
    }

    /// `wrapper`: a query whose JSON is given as base64 text.
    fn parse_wrapper(&mut self, depth: usize) -> QuorixResult<Query> {
        let mut encoded: Option<String> = None;
        self.for_each_object_field(|this, key| match key {
            "query" => {
                encoded = Some(this.read_string()?);
                Ok(())
            }
            other => Err(this.error_at_prev(format!(
                "[wrapper] query malformed, expected `query` but was {other}"
            ))),
        })?;
        let encoded =
            encoded.ok_or_else(|| self.error_at_prev("[wrapper] query malformed, no `query`"))?;
        let source = crate::terms_lookup::base64_decode(encoded.trim())
            .ok_or_else(|| self.error_at_prev("[wrapper] query is not valid base64"))?;
        let mut inner = QueryParser::new(&source)?;
        let query = inner.parse_query_object(depth)?;
        if inner.skip_ws().is_some() {
            return Err(inner.error_at_prev("trailing characters after the wrapped query"));
        }
        Ok(query)
    }

    fn parse_terms_lookup(&mut self, field: &str, depth: usize) -> QuorixResult<TermsLookupQuery> {
        let mut index: Option<String> = None;
        let mut id: Option<String> = None;
        let mut path: Option<String> = None;
        let mut routing: Option<String> = None;
        let mut store = false;
        let mut query: Option<Box<Query>> = None;
        self.for_each_object_field(|p, key| match key {
            "index" => {
                index = Some(p.read_string()?);
                Ok(())
            }
            "id" => {
                id = Some(p.parse_string_or_scalar_as_string()?);
                Ok(())
            }
            "path" => {
                path = Some(p.read_string()?);
                Ok(())
            }
            "routing" => {
                routing = Some(p.parse_string_or_scalar_as_string()?);
                Ok(())
            }
            "store" => {
                store = p.parse_bool_value()?;
                Ok(())
            }
            "query" => {
                query = Some(Box::new(p.parse_query_object(depth + 1)?));
                Ok(())
            }
            other => Err(p.error(format!(
                "[terms] query does not support [{other}] in the lookup specification"
            ))),
        })?;
        let index =
            index.ok_or_else(|| self.error_at_prev("[terms] query lookup requires [index]"))?;
        let path =
            path.ok_or_else(|| self.error_at_prev("[terms] query lookup requires [path]"))?;
        if id.is_none() && query.is_none() {
            return Err(self.error_at_prev("[terms] query lookup requires either [id] or [query]"));
        }
        if id.is_some() && query.is_some() {
            return Err(
                self.error_at_prev("[terms] query lookup cannot specify both [id] and [query]")
            );
        }
        Ok(TermsLookupQuery {
            field: field.to_owned(),
            index,
            id,
            path,
            routing,
            store,
            query,
            bitmap: false,
            boost: 1.0,
        })
    }

    fn parse_ids(&mut self, _depth: usize) -> QuorixResult<Query> {
        let mut values: Vec<String> = Vec::new();
        let mut boost = 1.0_f32;

        self.for_each_object_field(|this, key| match key {
            "values" => {
                this.expect_byte(b'[', "array of IDs in [ids] query")?;
                let mut first = true;
                loop {
                    match this.peek_ws() {
                        Some(b']') => {
                            this.parser.read.eat(1);
                            break;
                        }
                        Some(b',') if !first => {
                            this.parser.read.eat(1);
                        }
                        Some(_) if first => {}
                        _ => return Err(this.error("expected ID string or `]` in [ids] query")),
                    }
                    first = false;
                    values.push(this.parse_string_or_scalar_as_string()?);
                }
                Ok(())
            }
            "boost" => {
                boost = this.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => Err(this.error(format!("[ids] query does not support field [{other}]"))),
        })?;

        Ok(Query::Ids(IdsQuery { values, boost }))
    }

    /// The hidden clause that limits a search to the documents of some shards of the index.
    fn parse_shard_selection(&mut self, _depth: usize) -> QuorixResult<Query> {
        let mut selected: Vec<u32> = Vec::new();
        let mut math = quorix_common::ShardMath {
            routing_num_shards: 1,
            routing_factor: 1,
            partition_size: 1,
        };
        self.for_each_object_field(|this, key| match key {
            "shards" => {
                this.expect_byte(b'[', "array of shards in [_quorix_shards]")?;
                loop {
                    match this.peek_ws() {
                        Some(b']') => {
                            this.parser.read.eat(1);
                            break;
                        }
                        Some(b',') => this.parser.read.eat(1),
                        Some(_) => selected.push(this.parse_u32_value("shard")?),
                        None => return Err(this.error("unterminated [_quorix_shards]")),
                    }
                }
                Ok(())
            }
            "routing_num_shards" => {
                math.routing_num_shards = this.parse_u32_value(key)?;
                Ok(())
            }
            "routing_factor" => {
                math.routing_factor = this.parse_u32_value(key)?;
                Ok(())
            }
            "partition_size" => {
                math.partition_size = this.parse_u32_value(key)?;
                Ok(())
            }
            other => Err(this.error(format!(
                "[_quorix_shards] query does not support field [{other}]"
            ))),
        })?;
        Ok(Query::Slice(crate::dsl::SliceQuery {
            field: "_id".to_owned(),
            id: 0,
            max: 1,
            shards: Some(crate::dsl::ShardSelection { selected, math }),
            layout: None,
        }))
    }

    fn parse_exists(&mut self, _depth: usize) -> QuorixResult<Query> {
        let mut field: Option<String> = None;
        let mut boost = 1.0_f32;

        self.for_each_object_field(|this, key| match key {
            "field" => {
                field = Some(this.parse_string_or_scalar_as_string()?);
                Ok(())
            }
            "boost" => {
                boost = this.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => Err(this.error(format!("[exists] query does not support field [{other}]"))),
        })?;

        let field =
            field.ok_or_else(|| self.error_at_prev("[exists] query requires [field] parameter"))?;
        Ok(Query::Exists(ExistsQuery {
            field,
            boost,
            is_leaf: false,
        }))
    }

    fn parse_prefix(&mut self, _depth: usize) -> QuorixResult<Query> {
        self.expect_single_field_object("prefix", |this, field| {
            if this.peek_ws() == Some(b'{') {
                let mut value: Option<String> = None;
                let mut boost = 1.0_f32;
                let mut rewrite = RewriteMode::ConstantScore;
                let mut case_insensitive = false;
                this.for_each_object_field(|p, key| match key {
                    "value" => {
                        value = Some(p.read_string()?);
                        Ok(())
                    }
                    "boost" => {
                        boost = p.parse_boost_value()?;
                        Ok(())
                    }
                    "case_insensitive" => {
                        case_insensitive = p.parse_bool_value()?;
                        Ok(())
                    }
                    "rewrite" => {
                        rewrite = p.parse_rewrite_mode_value()?;
                        Ok(())
                    }
                    "_name" => {
                        let _ = p.read_string()?;
                        Ok(())
                    }
                    other => Err(p.error(format!(
                        "[prefix] query does not support parameter [{other}]"
                    ))),
                })?;
                let val = value.ok_or_else(|| {
                    this.error_at_prev("[prefix] query requires [value] parameter")
                })?;
                if case_insensitive {
                    let mut pat = escape_wildcard_literal(&val);
                    pat.push('*');
                    return Ok(Query::Wildcard(WildcardQuery {
                        field,
                        value: pat,
                        case_insensitive: true,
                        rewrite,
                        max_determinized_states: DEFAULT_MAX_DETERMINIZED_STATES,
                        boost,
                    }));
                }
                Ok(Query::Prefix(PrefixQuery {
                    rewrite,
                    field,
                    value: val,
                    boost,
                }))
            } else {
                let val = this.read_string()?;
                Ok(Query::Prefix(PrefixQuery {
                    rewrite: RewriteMode::ConstantScore,
                    field,
                    value: val,
                    boost: 1.0,
                }))
            }
        })
    }

    fn parse_range(&mut self, _depth: usize) -> QuorixResult<Query> {
        self.expect_single_field_object("range", |this, field| {
            let mut lower = RangeEnd::Unset;
            let mut upper = RangeEnd::Unset;
            let mut lower_inclusive = true;
            let mut upper_inclusive = true;
            let mut format: Option<String> = None;
            let mut time_zone: Option<String> = None;
            let mut relation = RangeRelation::Intersects;
            let mut boost = 1.0_f32;
            // `gt`/`gte`/`lt`/`lte` already fix the inclusiveness, so combining them with
            // `include_lower`/`include_upper` is a parse error.
            let mut lower_op = false;
            let mut upper_op = false;
            let mut lower_flag = false;
            let mut upper_flag = false;

            this.for_each_object_field(|p, key| match key {
                "gte" | "gt" | "from" => {
                    if !matches!(lower, RangeEnd::Unset) {
                        return Err(p.error_at_prev("invalid lower bound for [range] query"));
                    }
                    match key {
                        "gte" | "gt" => {
                            if lower_flag {
                                return Err(
                                    p.error_at_prev("invalid lower bound for [range] query")
                                );
                            }
                            lower_op = true;
                            lower_inclusive = key == "gte";
                        }
                        _ => {}
                    }
                    lower = p.parse_range_end()?;
                    Ok(())
                }
                "lte" | "lt" | "to" => {
                    if !matches!(upper, RangeEnd::Unset) {
                        return Err(p.error_at_prev("invalid upper bound for [range] query"));
                    }
                    match key {
                        "lte" | "lt" => {
                            if upper_flag {
                                return Err(
                                    p.error_at_prev("invalid upper bound for [range] query")
                                );
                            }
                            upper_op = true;
                            upper_inclusive = key == "lte";
                        }
                        _ => {}
                    }
                    upper = p.parse_range_end()?;
                    Ok(())
                }
                "include_lower" => {
                    if lower_op {
                        return Err(p.error_at_prev("invalid lower bound for [range] query"));
                    }
                    lower_flag = true;
                    lower_inclusive = p.parse_lenient_bool_value()?;
                    Ok(())
                }
                "include_upper" => {
                    if upper_op {
                        return Err(p.error_at_prev("invalid upper bound for [range] query"));
                    }
                    upper_flag = true;
                    upper_inclusive = p.parse_lenient_bool_value()?;
                    Ok(())
                }
                "boost" => {
                    boost = p.parse_boost_value()?;
                    Ok(())
                }
                "format" => {
                    let text = p.read_string()?;
                    quorix_index::mapping::date_format_check::validate_date_format(&text)
                        .map_err(|reason| QuorixError::IllegalArgument { reason })?;
                    format = Some(text);
                    Ok(())
                }
                "time_zone" => {
                    let zone = p.read_string()?;
                    if quorix_index::LocalZone::parse(&zone).is_none() {
                        return Err(p.error_at_prev(format!(
                            "java.time.zone.ZoneRulesException: Unknown time-zone ID: {zone}"
                        )));
                    }
                    time_zone = Some(zone);
                    Ok(())
                }
                "relation" => {
                    relation = match p.read_string()?.to_ascii_lowercase().as_str() {
                        "intersects" => RangeRelation::Intersects,
                        "contains" => RangeRelation::Contains,
                        "within" => RangeRelation::Within,
                        other => {
                            return Err(p.error_at_prev(format!(
                                "[range] query does not support relation [{other}]"
                            )));
                        }
                    };
                    Ok(())
                }
                "_name" => {
                    let _ = p.read_string()?;
                    Ok(())
                }
                other => Err(p.error(format!(
                    "[range] query does not support parameter [{other}]"
                ))),
            })?;

            let tz_offset_ms = time_zone
                .as_deref()
                .and_then(quorix_index::LocalZone::parse);
            let tz_offset_ms = tz_offset_ms.as_ref();
            let finish = |end: RangeEnd, inclusive: bool, is_upper: bool| -> RangeBound {
                let value = match end {
                    RangeEnd::Unset | RangeEnd::Null => return RangeBound::Unbounded,
                    // A number is read with the requested format as well (`20210203`).
                    RangeEnd::Value(RangeValue::Int(n)) if format.is_some() => {
                        coerce_range_string_with_format(
                            &n.to_string(),
                            format.as_deref(),
                            tz_offset_ms,
                            is_upper == inclusive,
                        )
                    }
                    RangeEnd::Value(v) => v,
                    // A bound that must not be reached rounds a partial date to the far edge of
                    // the period it names: `gt` and `lte` round up, `gte` and `lt` round down.
                    RangeEnd::Raw(s) => coerce_range_string_with_format(
                        &s,
                        format.as_deref(),
                        tz_offset_ms,
                        is_upper == inclusive,
                    ),
                };
                if inclusive {
                    RangeBound::Included(value)
                } else {
                    RangeBound::Excluded(value)
                }
            };
            let lower = finish(lower, lower_inclusive, false);
            let upper = finish(upper, upper_inclusive, true);

            Ok(Query::Range(RangeQuery {
                relation,
                field,
                lower,
                upper,
                boost,
            }))
        })
    }

    /// Reads one range bound. String bounds stay raw until `format`/`time_zone` are known.
    fn parse_range_end(&mut self) -> QuorixResult<RangeEnd> {
        if self.peek_ws() == Some(b'"') {
            return Ok(RangeEnd::Raw(self.read_string()?));
        }
        Ok(match self.parse_range_value()? {
            Some(v) => RangeEnd::Value(v),
            None => RangeEnd::Null,
        })
    }

    /// Reads a JSON boolean or the strings `"true"` / `"false"`.
    fn parse_lenient_bool_value(&mut self) -> QuorixResult<bool> {
        if self.peek_ws() == Some(b'"') {
            let s = self.read_string()?;
            return match s.as_str() {
                "true" => Ok(true),
                "false" => Ok(false),
                other => Err(self.error_at_prev(format!(
                    "Failed to parse value [{other}] as only [true] or [false] are allowed."
                ))),
            };
        }
        self.parse_bool_value()
    }

    fn parse_match(&mut self, _depth: usize) -> QuorixResult<Query> {
        self.expect_single_field_object("match", |this, field| {
            if this.peek_ws() == Some(b'{') {
                let mut query_text: Option<String> = None;
                let mut operator = MatchOperator::Or;
                let mut minimum_should_match = None;
                let mut analyzer = None;
                let mut zero_terms_query = ZeroTermsQuery::None;
                let mut fuzzy = FuzzyParams::default();
                let mut lenient = false;
                let mut auto_phrase = true;
                let mut boost = 1.0_f32;
                let mut cutoff: Option<f64> = None;

                this.for_each_object_field(|p, key| match key {
                    "query" => {
                        query_text = Some(p.parse_string_or_scalar_as_string()?);
                        Ok(())
                    }
                    "cutoff_frequency" => {
                        let raw = p.parse_string_or_scalar_as_string()?;
                        cutoff = Some(raw.parse::<f64>().map_err(|_| {
                            p.error_at_prev(format!("[cutoff_frequency] is not a number [{raw}]"))
                        })?);
                        Ok(())
                    }
                    "lenient" => {
                        lenient = p.parse_bool_value()?;
                        Ok(())
                    }
                    "auto_generate_synonyms_phrase_query" => {
                        auto_phrase = p.parse_bool_value()?;
                        Ok(())
                    }
                    "operator" => {
                        let op = p.read_string()?;
                        operator = match op.as_str() {
                            "or" | "OR" => MatchOperator::Or,
                            "and" | "AND" => MatchOperator::And,
                            other => {
                                return Err(QuorixError::IllegalArgument {
                                    reason: format!("unsupported [match] operator [{other}]"),
                                });
                            }
                        };
                        Ok(())
                    }
                    "minimum_should_match" => {
                        minimum_should_match = Some(p.parse_msm_value()?);
                        Ok(())
                    }
                    "analyzer" => {
                        analyzer = Some(p.read_string()?);
                        Ok(())
                    }
                    "zero_terms_query" => {
                        let z = p.read_string()?;
                        zero_terms_query = match z.as_str() {
                            "none" | "NONE" => ZeroTermsQuery::None,
                            "all" | "ALL" => ZeroTermsQuery::All,
                            other => {
                                return Err(p.error_at_prev(format!(
                                    "unsupported [zero_terms_query] value [{other}]"
                                )));
                            }
                        };
                        Ok(())
                    }
                    "boost" => {
                        boost = p.parse_boost_value()?;
                        Ok(())
                    }
                    "_name" => {
                        let _ = p.read_string()?;
                        Ok(())
                    }
                    other => {
                        if p.parse_fuzzy_param("match", other, &mut fuzzy)? {
                            Ok(())
                        } else {
                            Err(p.error(format!("[match] query does not support [{other}]")))
                        }
                    }
                })?;

                let query = query_text.ok_or_else(|| {
                    this.error_at_prev("[match] query requires [query] parameter")
                })?;
                if let Some(cutoff_frequency) = cutoff {
                    let mut common = CommonTermsQuery::new(field, query);
                    common.cutoff_frequency = cutoff_frequency;
                    common.low_freq_operator = operator;
                    common.high_freq_operator = operator;
                    common.analyzer = analyzer;
                    common.boost = boost;
                    common.group_stacked = true;
                    if let Some(msm) = minimum_should_match {
                        common.minimum_should_match = Some(CommonMinimumShouldMatch {
                            low_freq: Some(msm),
                            high_freq: None,
                        });
                    }
                    return Ok(Query::CommonTerms(common));
                }
                Ok(Query::Match(MatchQuery {
                    fuzzy: fuzzy.options(),
                    lenient,
                    field,
                    query,
                    operator,
                    minimum_should_match,
                    analyzer,
                    zero_terms_query,
                    boost,
                    auto_generate_synonyms_phrase_query: auto_phrase,
                }))
            } else {
                let query = this.parse_string_or_scalar_as_string()?;
                Ok(Query::Match(MatchQuery {
                    fuzzy: None,
                    lenient: false,
                    field,
                    query,
                    operator: MatchOperator::Or,
                    minimum_should_match: None,
                    analyzer: None,
                    zero_terms_query: ZeroTermsQuery::None,
                    boost: 1.0,
                    auto_generate_synonyms_phrase_query: true,
                }))
            }
        })
    }

    fn parse_u32_value(&mut self, what: &str) -> QuorixResult<u32> {
        let v = match self.skip_ws() {
            Some(b'"') => {
                let s = self.read_string_after_quote()?;
                s.parse::<u32>().map_err(|_| {
                    self.error_at_prev(format!("__number_format: For input string: \"{s}\""))
                })?
            }
            Some(b) if b.is_ascii_digit() => {
                let raw = self.read_number_raw(b)?;
                raw.parse::<u32>()
                    .map_err(|_| self.error_at_prev(format!("invalid {what} integer [{raw}]")))?
            }
            Some(b'-') if what.ends_with("_children") => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("[has_child] requires non-negative '{what}' field"),
                });
            }
            Some(b'-') if what == "slop" => {
                return Err(QuorixError::IllegalArgument {
                    reason: "No negative slop allowed.".to_owned(),
                });
            }
            Some(_) => {
                return Err(self.error_at_prev(format!("expected non-negative integer {what}")));
            }
            None => return Err(self.error(format!("unexpected EOF while parsing {what}"))),
        };
        if what == "slop" && v > i32::MAX as u32 {
            return Err(self.error_at_prev(format!(
                "__input_coercion: Numeric value ({v}) out of range of `int` (-2147483648 - 2147483647)"
            )));
        }
        Ok(v)
    }

    fn parse_usize_value(&mut self, what: &str) -> QuorixResult<usize> {
        let v = match self.skip_ws() {
            Some(b'"') => {
                let s = self.read_string_after_quote()?;
                s.parse::<usize>()
                    .map_err(|_| self.error_at_prev(format!("invalid {what} string [{s}]")))?
            }
            Some(b) if b.is_ascii_digit() => {
                let raw = self.read_number_raw(b)?;
                raw.parse::<usize>()
                    .map_err(|_| self.error_at_prev(format!("invalid {what} integer [{raw}]")))?
            }
            Some(_) => {
                return Err(self.error_at_prev(format!("expected non-negative integer {what}")));
            }
            None => return Err(self.error(format!("unexpected EOF while parsing {what}"))),
        };
        Ok(v)
    }

    fn parse_zero_terms_query(&mut self) -> QuorixResult<ZeroTermsQuery> {
        let z = self.read_string()?;
        match z.as_str() {
            "none" | "NONE" => Ok(ZeroTermsQuery::None),
            "all" | "ALL" => Ok(ZeroTermsQuery::All),
            other => {
                Err(self.error_at_prev(format!("unsupported [zero_terms_query] value [{other}]")))
            }
        }
    }

    fn parse_match_operator(&mut self, _query_name: &str) -> QuorixResult<MatchOperator> {
        let op = self.read_string()?;
        match op.as_str() {
            "or" | "OR" => Ok(MatchOperator::Or),
            "and" | "AND" => Ok(MatchOperator::And),
            other => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "No enum constant org.opensearch.index.query.Operator.{}",
                    other.to_ascii_uppercase()
                ),
            }),
        }
    }

    fn parse_match_phrase(&mut self, _depth: usize) -> QuorixResult<Query> {
        self.expect_single_field_object("match_phrase", |this, field| {
            if this.peek_ws() == Some(b'{') {
                let mut query_text: Option<String> = None;
                let mut slop = 0_u32;
                let mut analyzer = None;
                let mut zero_terms_query = ZeroTermsQuery::None;
                let mut boost = 1.0_f32;

                this.for_each_object_field(|p, key| match key {
                    "query" => {
                        query_text = Some(p.parse_string_or_scalar_as_string()?);
                        Ok(())
                    }
                    "slop" => {
                        slop = p.parse_u32_value("slop")?;
                        Ok(())
                    }
                    "analyzer" => {
                        analyzer = Some(p.read_string()?);
                        Ok(())
                    }
                    "zero_terms_query" => {
                        zero_terms_query = p.parse_zero_terms_query()?;
                        Ok(())
                    }
                    "boost" => {
                        boost = p.parse_boost_value()?;
                        Ok(())
                    }
                    "_name" => {
                        let _ = p.read_string()?;
                        Ok(())
                    }
                    other => Err(p.error(format!(
                        "[match_phrase] query does not support parameter [{other}]"
                    ))),
                })?;

                let query = query_text.ok_or_else(|| {
                    this.error_at_prev("[match_phrase] query requires [query] parameter")
                })?;
                Ok(Query::MatchPhrase(MatchPhraseQuery {
                    field,
                    query,
                    slop,
                    analyzer,
                    zero_terms_query,
                    boost,
                }))
            } else {
                let query = this.parse_string_or_scalar_as_string()?;
                Ok(Query::MatchPhrase(MatchPhraseQuery {
                    field,
                    query,
                    slop: 0,
                    analyzer: None,
                    zero_terms_query: ZeroTermsQuery::None,
                    boost: 1.0,
                }))
            }
        })
    }

    fn parse_match_phrase_prefix(&mut self, _depth: usize) -> QuorixResult<Query> {
        self.expect_single_field_object("match_phrase_prefix", |this, field| {
            if this.peek_ws() == Some(b'{') {
                let mut query_text: Option<String> = None;
                let mut slop = 0_u32;
                let mut max_expansions = DEFAULT_MAX_EXPANSIONS;
                let mut analyzer = None;
                let mut zero_terms_query = ZeroTermsQuery::None;
                let mut boost = 1.0_f32;

                this.for_each_object_field(|p, key| match key {
                    "query" => {
                        query_text = Some(p.parse_string_or_scalar_as_string()?);
                        Ok(())
                    }
                    "slop" => {
                        slop = p.parse_u32_value("slop")?;
                        Ok(())
                    }
                    "max_expansions" => {
                        max_expansions = p.parse_usize_value("max_expansions")?;
                        Ok(())
                    }
                    "analyzer" => {
                        analyzer = Some(p.read_string()?);
                        Ok(())
                    }
                    "zero_terms_query" => {
                        zero_terms_query = p.parse_zero_terms_query()?;
                        Ok(())
                    }
                    "boost" => {
                        boost = p.parse_boost_value()?;
                        Ok(())
                    }
                    "_name" => {
                        let _ = p.read_string()?;
                        Ok(())
                    }
                    other => Err(p.error(format!(
                        "[match_phrase_prefix] query does not support parameter [{other}]"
                    ))),
                })?;

                let query = query_text.ok_or_else(|| {
                    this.error_at_prev("[match_phrase_prefix] query requires [query] parameter")
                })?;
                Ok(Query::MatchPhrasePrefix(MatchPhrasePrefixQuery {
                    field,
                    query,
                    slop,
                    max_expansions,
                    analyzer,
                    zero_terms_query,
                    boost,
                }))
            } else {
                let query = this.parse_string_or_scalar_as_string()?;
                Ok(Query::MatchPhrasePrefix(MatchPhrasePrefixQuery {
                    field,
                    query,
                    slop: 0,
                    max_expansions: DEFAULT_MAX_EXPANSIONS,
                    analyzer: None,
                    zero_terms_query: ZeroTermsQuery::None,
                    boost: 1.0,
                }))
            }
        })
    }

    fn parse_match_bool_prefix(&mut self, _depth: usize) -> QuorixResult<Query> {
        self.expect_single_field_object("match_bool_prefix", |this, field| {
            if this.peek_ws() == Some(b'{') {
                let mut query_text: Option<String> = None;
                let mut operator = MatchOperator::Or;
                let mut minimum_should_match = None;
                let mut analyzer = None;
                let mut fuzzy = FuzzyParams::default();
                let mut boost = 1.0_f32;

                this.for_each_object_field(|p, key| match key {
                    "query" => {
                        query_text = Some(p.parse_string_or_scalar_as_string()?);
                        Ok(())
                    }
                    "operator" => {
                        operator = p.parse_match_operator("match_bool_prefix")?;
                        Ok(())
                    }
                    "minimum_should_match" => {
                        minimum_should_match = Some(p.parse_msm_value()?);
                        Ok(())
                    }
                    "analyzer" => {
                        analyzer = Some(p.read_string()?);
                        Ok(())
                    }
                    "boost" => {
                        boost = p.parse_boost_value()?;
                        Ok(())
                    }
                    "_name" => {
                        let _ = p.read_string()?;
                        Ok(())
                    }
                    other => {
                        if p.parse_fuzzy_param("match_bool_prefix", other, &mut fuzzy)? {
                            Ok(())
                        } else {
                            Err(p.error(format!(
                                "[match_bool_prefix] query does not support [{other}]"
                            )))
                        }
                    }
                })?;

                let query = query_text.ok_or_else(|| {
                    this.error_at_prev("[match_bool_prefix] query requires [query] parameter")
                })?;
                Ok(Query::MatchBoolPrefix(MatchBoolPrefixQuery {
                    lenient: false,
                    field,
                    query,
                    operator,
                    minimum_should_match,
                    analyzer,
                    fuzzy: fuzzy.options(),
                    boost,
                    mapping_boost: 1.0,
                }))
            } else {
                let query = this.parse_string_or_scalar_as_string()?;
                Ok(Query::MatchBoolPrefix(MatchBoolPrefixQuery {
                    lenient: false,
                    field,
                    query,
                    operator: MatchOperator::Or,
                    minimum_should_match: None,
                    analyzer: None,
                    fuzzy: None,
                    boost: 1.0,
                    mapping_boost: 1.0,
                }))
            }
        })
    }

    fn parse_nested_score_mode(&mut self) -> QuorixResult<NestedScoreMode> {
        let raw = self.read_string()?;
        NestedScoreMode::from_str_name(&raw.to_ascii_lowercase()).ok_or_else(|| {
            self.error(format!(
                "invalid score_mode [{raw}]: expected one of avg, sum, min, max, none"
            ))
        })
    }

    /// Reads the integer of an `inner_hits` window option; negative values are rejected like
    /// `InnerHitBuilder` does.
    fn parse_inner_hits_window(&mut self, field: &str) -> QuorixResult<usize> {
        let failed = |reason: String| QuorixError::Parsing {
            reason: format!("[inner_hits] failed to parse field [{field}]"),
            line: None,
            col: None,
            caused_by: Some(Box::new(quorix_common::CausedBy::new(
                "illegal_argument_exception",
                reason,
            ))),
        };
        let raw = match self.skip_ws() {
            Some(b'"') => self.read_string_after_quote()?,
            Some(b) if b.is_ascii_digit() || b == b'-' => self.read_number_raw(b)?,
            Some(_) => {
                return Err(
                    self.error_at_prev(format!("[inner_hits] failed to parse field [{field}]"))
                );
            }
            None => return Err(self.error(format!("unexpected EOF while parsing [{field}]"))),
        };
        let value = raw
            .trim()
            .parse::<f64>()
            .map_err(|_| failed(format!("For input string: \"{raw}\"")))?;
        if value < 0.0 {
            return Err(failed(format!(
                "illegal {field} value, at least 0 or higher"
            )));
        }
        Ok(value as usize)
    }

    fn parse_inner_hits(&mut self, depth: usize) -> QuorixResult<InnerHitsSpec> {
        self.check_depth(depth)?;
        if self.peek_ws() != Some(b'{') {
            return Err(self.error("[inner_hits] must be an object"));
        }
        let start = self.parser.offset();
        let mut spec = InnerHitsSpec::default();
        self.for_each_object_field(|this, key| match key {
            "name" => {
                spec.name = Some(this.read_string()?);
                Ok(())
            }
            "from" => {
                spec.from = this.parse_inner_hits_window("from")?;
                Ok(())
            }
            "size" => {
                spec.size = this.parse_inner_hits_window("size")?;
                Ok(())
            }
            "ignore_unmapped" => {
                spec.ignore_unmapped = this.parse_bool_literal("ignore_unmapped")?;
                Ok(())
            }
            "explain"
            | "version"
            | "seq_no_primary_term"
            | "track_scores"
            | "stored_fields"
            | "docvalue_fields"
            | "fields"
            | "script_fields"
            | "sort"
            | "_source"
            | "highlight"
            | "collapse" => this.skip_json_value(depth + 1),
            other => Err(QuorixError::Parsing {
                reason: format!("[inner_hits] unknown field [{other}]"),
                line: None,
                col: None,
                caused_by: None,
            }),
        })?;
        spec.body = String::from_utf8_lossy(&self.input[start..self.parser.offset()]).into_owned();
        Ok(spec)
    }

    fn parse_nested(&mut self, depth: usize) -> QuorixResult<Query> {
        let mut path: Option<String> = None;
        let mut query: Option<Query> = None;
        let mut score_mode = NestedScoreMode::Avg;
        let mut ignore_unmapped = false;
        let mut inner_hits: Option<InnerHitsSpec> = None;
        let mut boost = 1.0_f32;
        self.for_each_object_field(|this, key| match key {
            "path" => {
                path = Some(this.read_string()?);
                Ok(())
            }
            "query" => {
                query = Some(this.parse_query_object(depth + 1)?);
                Ok(())
            }
            "score_mode" => {
                score_mode = this.parse_nested_score_mode()?;
                Ok(())
            }
            "ignore_unmapped" => {
                ignore_unmapped = this.parse_bool_literal("ignore_unmapped")?;
                Ok(())
            }
            "inner_hits" => {
                inner_hits = Some(this.parse_inner_hits(depth + 1)?);
                Ok(())
            }
            "boost" => {
                boost = this.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => Err(this.error(format!(
                "[nested] query does not support parameter [{other}]"
            ))),
        })?;
        let path = path.ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[nested] requires 'path' field".to_owned(),
        })?;
        let query = query.ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[nested] requires 'query' field".to_owned(),
        })?;
        if let Some(spec) = &mut inner_hits {
            spec.ignore_unmapped = ignore_unmapped;
        }
        Ok(Query::Nested(NestedQuery {
            path,
            query: Box::new(query),
            score_mode,
            ignore_unmapped,
            inner_hits,
            boost,
        }))
    }

    fn parse_has_child(&mut self, depth: usize) -> QuorixResult<Query> {
        let mut type_name: Option<String> = None;
        let mut query: Option<Query> = None;
        let mut score_mode = NestedScoreMode::None;
        let mut min_children = 0_u32;
        let mut min_given = false;
        let mut max_children: Option<u32> = None;
        let mut ignore_unmapped = false;
        let mut inner_hits: Option<InnerHitsSpec> = None;
        let mut boost = 1.0_f32;
        self.for_each_object_field(|this, key| match key {
            "type" => {
                type_name = Some(this.read_string()?);
                Ok(())
            }
            "query" => {
                query = Some(this.parse_query_object(depth + 1)?);
                Ok(())
            }
            "score_mode" => {
                score_mode = this.parse_nested_score_mode()?;
                Ok(())
            }
            "min_children" => {
                min_children = this.parse_u32_value("min_children")?;
                min_given = true;
                Ok(())
            }
            "max_children" => {
                max_children = Some(this.parse_u32_value("max_children")?);
                Ok(())
            }
            "ignore_unmapped" => {
                ignore_unmapped = this.parse_bool_literal("ignore_unmapped")?;
                Ok(())
            }
            "inner_hits" => {
                inner_hits = Some(this.parse_inner_hits(depth + 1)?);
                Ok(())
            }
            "boost" => {
                boost = this.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => Err(this.error(format!(
                "[has_child] query does not support parameter [{other}]"
            ))),
        })?;
        let type_name = type_name.ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[has_child] query requires [type]".to_owned(),
        })?;
        let query = query.ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[has_child] query requires [query]".to_owned(),
        })?;
        // The default minimum is one child.
        if let Some(max) = max_children
            && max < if min_given { min_children } else { 1 }
        {
            return Err(QuorixError::IllegalArgument {
                reason: "[has_child] 'max_children' is less than 'min_children'".to_owned(),
            });
        }
        if let Some(spec) = &mut inner_hits {
            spec.ignore_unmapped = ignore_unmapped;
        }
        Ok(Query::HasChild(HasChildQuery {
            type_name,
            query: Box::new(query),
            score_mode,
            min_children,
            max_children,
            ignore_unmapped,
            inner_hits,
            boost,
            resolved: None,
        }))
    }

    fn parse_has_parent(&mut self, depth: usize) -> QuorixResult<Query> {
        let mut parent_type: Option<String> = None;
        let mut query: Option<Query> = None;
        let mut score = false;
        let mut ignore_unmapped = false;
        let mut inner_hits: Option<InnerHitsSpec> = None;
        let mut boost = 1.0_f32;
        self.for_each_object_field(|this, key| match key {
            "parent_type" => {
                parent_type = Some(this.read_string()?);
                Ok(())
            }
            "query" => {
                query = Some(this.parse_query_object(depth + 1)?);
                Ok(())
            }
            "score" => {
                score = this.parse_bool_literal("score")?;
                Ok(())
            }
            "ignore_unmapped" => {
                ignore_unmapped = this.parse_bool_literal("ignore_unmapped")?;
                Ok(())
            }
            "inner_hits" => {
                inner_hits = Some(this.parse_inner_hits(depth + 1)?);
                Ok(())
            }
            "boost" => {
                boost = this.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => Err(this.error(format!(
                "[has_parent] query does not support parameter [{other}]"
            ))),
        })?;
        let parent_type = parent_type
            .ok_or_else(|| self.error_at_prev("[has_parent] query requires [parent_type]"))?;
        let query =
            query.ok_or_else(|| self.error_at_prev("[has_parent] query requires [query]"))?;
        if let Some(spec) = &mut inner_hits {
            spec.ignore_unmapped = ignore_unmapped;
        }
        Ok(Query::HasParent(HasParentQuery {
            parent_type,
            query: Box::new(query),
            score,
            ignore_unmapped,
            inner_hits,
            boost,
            resolved: None,
        }))
    }

    fn parse_parent_id(&mut self, _depth: usize) -> QuorixResult<Query> {
        let mut type_name: Option<String> = None;
        let mut id: Option<String> = None;
        let mut ignore_unmapped = false;
        let mut boost = 1.0_f32;
        self.for_each_object_field(|this, key| match key {
            "type" => {
                type_name = Some(this.read_string()?);
                Ok(())
            }
            "id" => {
                id = Some(this.parse_string_or_scalar_as_string()?);
                Ok(())
            }
            "ignore_unmapped" => {
                ignore_unmapped = this.parse_bool_literal("ignore_unmapped")?;
                Ok(())
            }
            "boost" => {
                boost = this.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => Err(this.error(format!(
                "[parent_id] query does not support parameter [{other}]"
            ))),
        })?;
        let type_name =
            type_name.ok_or_else(|| self.error_at_prev("[parent_id] query requires [type]"))?;
        let id = id.ok_or_else(|| self.error_at_prev("[parent_id] query requires [id]"))?;
        Ok(Query::ParentId(ParentIdQuery {
            type_name,
            id,
            ignore_unmapped,
            boost,
        }))
    }

    fn parse_knn(&mut self, depth: usize) -> QuorixResult<Query> {
        let mut parsed: Option<KnnQuery> = None;
        self.for_each_object_field(|this, field_name| {
            if parsed.is_some() {
                return Err(
                    this.error("[knn] query must contain exactly one vector field definition")
                );
            }
            let mut vector: Option<Vec<f32>> = None;
            let mut k: Option<usize> = None;
            let mut min_score: Option<f32> = None;
            let mut max_distance: Option<f32> = None;
            let mut filter: Option<Box<Query>> = None;
            let mut ef_search: Option<usize> = None;
            let mut rescore: Option<bool> = None;
            let mut oversample_factor: Option<f32> = None;
            let mut expand_nested_docs = false;
            let mut boost = 1.0_f32;

            this.for_each_object_field(|inner, key| match key {
                "vector" => {
                    inner.expect_byte(b'[', "`[` starting knn vector array")?;
                    let mut vals = Vec::new();
                    let mut first = true;
                    loop {
                        match inner.peek_ws() {
                            Some(b']') => {
                                inner.parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !first => {
                                inner.parser.read.eat(1);
                            }
                            Some(_) if first => {}
                            _ => {
                                return Err(
                                    inner.error("expected float coordinate or `]` in knn vector")
                                );
                            }
                        }
                        first = false;
                        vals.push(inner.parse_f32_finite("knn.vector element")?);
                    }
                    vector = Some(vals);
                    Ok(())
                }
                "k" => {
                    k = Some(inner.parse_usize_value("knn.k")?);
                    Ok(())
                }
                "min_score" => {
                    min_score = Some(inner.parse_f32_finite("knn.min_score")?);
                    Ok(())
                }
                "max_distance" => {
                    max_distance = Some(inner.parse_f32_finite("knn.max_distance")?);
                    Ok(())
                }
                "filter" => {
                    filter = Some(Box::new(inner.parse_query_object(depth + 1)?));
                    Ok(())
                }
                "expand_nested_docs" => {
                    expand_nested_docs = inner.parse_bool_literal("knn.expand_nested_docs")?;
                    Ok(())
                }
                "method_parameters" => inner.for_each_object_field(|mp, mkey| match mkey {
                    "ef_search" => {
                        ef_search = Some(mp.parse_usize_value("method_parameters.ef_search")?);
                        Ok(())
                    }
                    "expand_nested_docs" => {
                        expand_nested_docs =
                            mp.parse_bool_literal("method_parameters.expand_nested_docs")?;
                        Ok(())
                    }
                    other => Err(mp.error(format!(
                        "[knn] method_parameters does not support [{other}]"
                    ))),
                }),
                "rescore" => match inner.peek_ws() {
                    Some(b't') | Some(b'f') => {
                        let enabled = inner.parse_bool_literal("knn.rescore")?;
                        rescore = Some(enabled);
                        if !enabled {
                            oversample_factor = Some(1.0);
                        }
                        Ok(())
                    }
                    Some(b'{') => inner.for_each_object_field(|rs, rkey| match rkey {
                        "oversample_factor" => {
                            let f = rs.parse_f32_finite("rescore.oversample_factor")?;
                            if f < 1.0 {
                                return Err(
                                    rs.error_at_prev("rescore.oversample_factor must be >= 1.0")
                                );
                            }
                            rescore = Some(true);
                            oversample_factor = Some(f);
                            Ok(())
                        }
                        other => Err(rs.error(format!("[knn] rescore does not support [{other}]"))),
                    }),
                    _ => Err(inner.error("expected bool or object for knn.rescore")),
                },
                "boost" => {
                    boost = inner.parse_boost_value()?;
                    Ok(())
                }
                "_name" => {
                    let _ = inner.read_string()?;
                    Ok(())
                }
                other => {
                    Err(inner.error(format!("[knn] query does not support parameter [{other}]")))
                }
            })?;

            let vector = vector
                .ok_or_else(|| this.error_at_prev("[knn] query requires non-empty [vector]"))?;
            if vector.is_empty() {
                return Err(this.error_at_prev("[knn] query [vector] must not be empty"));
            }
            if min_score.is_some() && max_distance.is_some() {
                return Err(this.error_at_prev(
                    "[knn] query cannot specify both [min_score] and [max_distance]",
                ));
            }
            if let Some(k_val) = k
                && k_val == 0
            {
                return Err(this.error_at_prev("[knn] query [k] must be greater than zero"));
            }
            if k.is_none() && min_score.is_none() && max_distance.is_none() {
                return Err(QuorixError::IllegalArgument {
                    reason: "[knn] query requires one of [k], [min_score], or [max_distance]"
                        .to_owned(),
                });
            }
            parsed = Some(KnnQuery {
                field: field_name.to_owned(),
                vector,
                k,
                min_score,
                max_distance,
                filter,
                ef_search,
                rescore,
                oversample_factor,
                expand_nested_docs,
                boost,
            });
            Ok(())
        })?;
        let knn = parsed.ok_or_else(|| self.error_at_prev("[knn] query requires a field entry"))?;
        Ok(Query::Knn(Box::new(knn)))
    }

    fn parse_neural(&mut self, depth: usize) -> QuorixResult<Query> {
        let mut parsed: Option<NeuralQuery> = None;
        self.for_each_object_field(|this, field_name| {
            if parsed.is_some() {
                return Err(
                    this.error("[neural] query must contain exactly one target field definition")
                );
            }
            let mut query_text: Option<String> = None;
            let mut query_image: Option<String> = None;
            let mut model_id: Option<String> = None;
            let mut k: Option<usize> = None;
            let mut min_score: Option<f32> = None;
            let mut max_distance: Option<f32> = None;
            let mut filter: Option<Box<Query>> = None;
            let mut method_parameters: Option<KnnMethodParameters> = None;
            let mut boost = 1.0_f32;
            let mut name: Option<String> = None;

            this.for_each_object_field(|inner, key| match key {
                "query_text" => {
                    query_text = Some(inner.read_string()?);
                    Ok(())
                }
                "query_image" => {
                    query_image = Some(inner.read_string()?);
                    Ok(())
                }
                "model_id" => {
                    model_id = Some(inner.read_string()?);
                    Ok(())
                }
                "k" => {
                    k = Some(inner.parse_usize_value("neural.k")?);
                    Ok(())
                }
                "min_score" => {
                    min_score = Some(inner.parse_f32_finite("neural.min_score")?);
                    Ok(())
                }
                "max_distance" => {
                    max_distance = Some(inner.parse_f32_finite("neural.max_distance")?);
                    Ok(())
                }
                "filter" => {
                    filter = Some(Box::new(inner.parse_query_object(depth + 1)?));
                    Ok(())
                }
                "method_parameters" => {
                    let mut mp = KnnMethodParameters::default();
                    inner.for_each_object_field(|mp_p, mkey| match mkey {
                        "ef_search" => {
                            let val =
                                mp_p.parse_usize_value("neural.method_parameters.ef_search")?;
                            if val == 0 {
                                return Err(mp_p.error_at_prev(
                                    "[neural] method_parameters.ef_search must be > 0",
                                ));
                            }
                            mp.ef_search = Some(val);
                            Ok(())
                        }
                        "nprobes" => {
                            let val = mp_p.parse_usize_value("neural.method_parameters.nprobes")?;
                            if val == 0 {
                                return Err(mp_p.error_at_prev(
                                    "[neural] method_parameters.nprobes must be > 0",
                                ));
                            }
                            mp.nprobes = Some(val);
                            Ok(())
                        }
                        "expand_nested_docs" => {
                            mp.expand_nested_docs = Some(mp_p.parse_bool_literal(
                                "neural.method_parameters.expand_nested_docs",
                            )?);
                            Ok(())
                        }
                        other => Err(mp_p.error(format!(
                            "[neural] method_parameters does not support [{other}]"
                        ))),
                    })?;
                    method_parameters = Some(mp);
                    Ok(())
                }
                "boost" => {
                    boost = inner.parse_boost_value()?;
                    Ok(())
                }
                "_name" => {
                    name = Some(inner.read_string()?);
                    Ok(())
                }
                other => Err(inner.error(format!(
                    "[neural] query does not support parameter [{other}]"
                ))),
            })?;

            if query_text.is_none() && query_image.is_none() {
                return Err(this.error_at_prev(
                    "[neural] query requires at least one of [query_text] or [query_image]",
                ));
            }
            let mode_count = usize::from(k.is_some())
                + usize::from(min_score.is_some())
                + usize::from(max_distance.is_some());
            if mode_count > 1 {
                return Err(this.error_at_prev(
                    "[neural] query accepts at most one of [k], [min_score], or [max_distance]",
                ));
            }
            if let Some(k_val) = k
                && k_val == 0
            {
                return Err(this.error_at_prev("[neural] query [k] must be greater than zero"));
            }

            parsed = Some(NeuralQuery {
                field: field_name.to_owned(),
                query_text,
                query_image,
                model_id,
                k,
                min_score,
                max_distance,
                filter,
                method_parameters,
                boost,
                name,
            });
            Ok(())
        })?;
        let neural =
            parsed.ok_or_else(|| self.error_at_prev("[neural] query requires a field entry"))?;
        Ok(Query::Neural(Box::new(neural)))
    }

    fn parse_hybrid(&mut self, depth: usize) -> QuorixResult<Query> {
        self.check_depth(depth)?;
        let mut queries: Vec<Query> = Vec::new();
        let mut pagination_depth: Option<usize> = None;
        let mut filter: Option<Box<Query>> = None;
        let mut boost: f32 = 1.0;
        let mut name: Option<String> = None;

        self.for_each_object_field(|this, key| match key {
            "queries" => {
                if this.skip_ws() != Some(b'[') {
                    return Err(this.error_at_prev("[hybrid] query [queries] must be an array"));
                }
                let mut first = true;
                loop {
                    match this.peek_ws() {
                        Some(b']') => {
                            this.parser.read.eat(1);
                            break;
                        }
                        Some(b',') if !first => {
                            this.parser.read.eat(1);
                        }
                        Some(b'{') if first => {}
                        _ => {
                            return Err(this.error(
                                "[hybrid] query [queries] elements must be JSON query objects",
                            ));
                        }
                    }
                    first = false;
                    queries.push(this.parse_query_object(depth + 1)?);
                }
                Ok(())
            }
            "pagination_depth" => {
                let d = this.parse_usize_value("hybrid.pagination_depth")?;
                if d == 0 {
                    return Err(QuorixError::IllegalArgument {
                        reason: "[hybrid] query [pagination_depth] must be >= 1".to_owned(),
                    });
                }
                pagination_depth = Some(d);
                Ok(())
            }
            "filter" => {
                filter = Some(Box::new(this.parse_query_object(depth + 1)?));
                Ok(())
            }
            "boost" => {
                boost = this.parse_boost_value()?;
                if boost != 1.0 {
                    return Err(this.error("[hybrid] query does not support [boost]"));
                }
                Ok(())
            }
            "_name" => {
                name = Some(this.read_string()?);
                Ok(())
            }
            other => Err(this.error(format!(
                "[hybrid] query does not support parameter [{other}]"
            ))),
        })?;

        let hybrid = HybridQuery {
            queries,
            pagination_depth,
            filter,
            boost,
            name,
        };
        hybrid.validate()?;
        Ok(Query::Hybrid(hybrid))
    }

    fn parse_clause_or_array(&mut self, depth: usize, out: &mut Vec<Query>) -> QuorixResult<()> {
        if self.peek_ws() == Some(b'[') {
            self.parser.read.eat(1);
            let mut first = true;
            loop {
                match self.peek_ws() {
                    Some(b']') => {
                        self.parser.read.eat(1);
                        return Ok(());
                    }
                    Some(b',') if !first => {
                        self.parser.read.eat(1);
                    }
                    Some(b'{') if first => {}
                    _ => return Err(self.error("expected query object or `]` in bool clause list")),
                }
                first = false;
                out.push(self.parse_query_object(depth)?);
            }
        } else {
            out.push(self.parse_query_object(depth)?);
            Ok(())
        }
    }

    fn parse_string_array_or_single(
        &mut self,
        query_name: &str,
        what: &str,
    ) -> QuorixResult<Vec<String>> {
        match self.skip_ws() {
            Some(b'[') => {
                let mut out = Vec::new();
                let mut first = true;
                loop {
                    match self.peek_ws() {
                        Some(b']') => {
                            self.parser.read.eat(1);
                            return Ok(out);
                        }
                        Some(b',') if !first => {
                            self.parser.read.eat(1);
                        }
                        Some(b'"') if first => {}
                        _ => {
                            return Err(self.error(format!(
                                "expected string or `]` in [{query_name}].{what}"
                            )));
                        }
                    }
                    first = false;
                    out.push(self.read_string()?);
                }
            }
            Some(b'"') => Ok(vec![self.read_string()?]),
            Some(_) => Err(self.error_at_prev(format!(
                "expected string or array of strings for [{query_name}].{what}"
            ))),
            None => Err(self.error(format!(
                "unexpected EOF while parsing [{query_name}].{what}"
            ))),
        }
    }

    fn parse_mlt_sources(&mut self, depth: usize) -> QuorixResult<Vec<MoreLikeThisLike>> {
        match self.peek_ws() {
            Some(b'[') => {
                self.parser.read.eat(1);
                let mut out = Vec::new();
                let mut first = true;
                loop {
                    match self.peek_ws() {
                        Some(b']') => {
                            self.parser.read.eat(1);
                            return Ok(out);
                        }
                        Some(b',') if !first => {
                            self.parser.read.eat(1);
                        }
                        Some(b'"') | Some(b'{') if first => {}
                        _ => {
                            return Err(self.error(
                                "expected string/document object or `]` in [more_like_this] source array",
                            ));
                        }
                    }
                    first = false;
                    out.push(self.parse_mlt_source_item(depth)?);
                }
            }
            Some(b'"') | Some(b'{') => Ok(vec![self.parse_mlt_source_item(depth)?]),
            Some(_) => {
                Err(self
                    .error_at_prev("expected string, object, or array for [more_like_this] source"))
            }
            None => Err(self.error("unexpected EOF while parsing [more_like_this] source")),
        }
    }

    fn parse_mlt_version(&mut self) -> QuorixResult<i64> {
        let text = self.parse_string_or_scalar_as_string()?;
        text.trim().parse::<i64>().map_err(|_| {
            self.error_at_prev(format!(
                "failed to parse More Like This item. [version] must be a whole number but was [{text}]"
            ))
        })
    }

    fn parse_mlt_source_item(&mut self, depth: usize) -> QuorixResult<MoreLikeThisLike> {
        match self.peek_ws() {
            Some(b'"') => Ok(MoreLikeThisLike::Text(self.read_string()?)),
            Some(b'{') => {
                let mut index = None;
                let mut id = None;
                let mut version: Option<i64> = None;
                let mut artificial: Option<String> = None;
                let mut routing = None;
                self.for_each_object_field(|p, key| match key {
                    "doc" => {
                        artificial = Some(p.capture_raw_json_str(depth + 1)?.to_owned());
                        Ok(())
                    }
                    "_index" => {
                        index = Some(p.read_string()?);
                        Ok(())
                    }
                    "_id" => {
                        id = Some(p.parse_string_or_scalar_as_string()?);
                        Ok(())
                    }
                    "routing" => {
                        routing = Some(p.parse_string_or_scalar_as_string()?);
                        Ok(())
                    }
                    "version" => {
                        version = Some(p.parse_mlt_version()?);
                        Ok(())
                    }
                    // `fields` and `per_field_analyzer` only shape the term vectors of the item.
                    "version_type" | "per_field_analyzer" => {
                        p.skip_json_value(1)?;
                        Ok(())
                    }
                    "fields" => {
                        if p.peek_ws() != Some(b'[') {
                            return Err(p.error(
                                "failed to parse More Like This item. field [fields] must be an array",
                            ));
                        }
                        p.skip_json_value(1)?;
                        Ok(())
                    }
                    other => Err(p.error(format!(
                        "failed to parse More Like This item. unknown field [{other}]"
                    ))),
                })?;
                match (&id, &artificial) {
                    (Some(_), Some(_)) => {
                        return Err(self.error_at_prev(
                            "failed to parse More Like This item. either [id] or [doc] can be specified, but not both!",
                        ));
                    }
                    (None, None) => {
                        return Err(self.error_at_prev(
                            "failed to parse More Like This item. neither [id] nor [doc] is specified!",
                        ));
                    }
                    _ => {}
                }
                if let Some(source) = artificial {
                    return Ok(MoreLikeThisLike::Artificial(source));
                }
                let id = id.unwrap_or_default();
                Ok(MoreLikeThisLike::Doc(MltDocRef {
                    index,
                    id,
                    routing,
                    version,
                }))
            }
            Some(_) => Err(self.error_at_prev(
                "expected text string or document reference object in [more_like_this]",
            )),
            None => Err(self.error("unexpected EOF while parsing [more_like_this] source item")),
        }
    }

    fn parse_more_like_this(&mut self, _depth: usize) -> QuorixResult<Query> {
        let mut q = MoreLikeThisQuery::default();
        let mut fields_given = false;
        self.for_each_object_field(|this, key| match key {
            "fields" => {
                fields_given = true;
                q.fields = this.parse_string_array_or_single("more_like_this", "fields")?;
                Ok(())
            }
            "like" => {
                q.like = this.parse_mlt_sources(1)?;
                Ok(())
            }
            "unlike" => {
                q.unlike = this.parse_mlt_sources(1)?;
                Ok(())
            }
            "min_term_freq" => {
                q.min_term_freq = this.parse_u32_value("min_term_freq")?;
                Ok(())
            }
            "max_query_terms" => {
                q.max_query_terms = this.parse_u32_value("max_query_terms")?;
                Ok(())
            }
            "min_doc_freq" => {
                q.min_doc_freq = this.parse_u32_value("min_doc_freq")?;
                Ok(())
            }
            "max_doc_freq" => {
                q.max_doc_freq = this.parse_u32_value("max_doc_freq")?;
                Ok(())
            }
            "min_word_length" => {
                q.min_word_length = this.parse_u32_value("min_word_length")?;
                Ok(())
            }
            "max_word_length" => {
                q.max_word_length = this.parse_u32_value("max_word_length")?;
                Ok(())
            }
            "stop_words" => {
                let words = this.parse_string_array_or_single("more_like_this", "stop_words")?;
                q.stop_words = words
                    .into_iter()
                    .flat_map(|w| {
                        w.split(',')
                            .map(|s| s.trim().to_owned())
                            .filter(|s| !s.is_empty())
                            .collect::<Vec<_>>()
                    })
                    .collect();
                Ok(())
            }
            "minimum_should_match" => {
                q.minimum_should_match = Some(this.parse_msm_value()?);
                Ok(())
            }
            "boost_terms" => {
                q.boost_terms = this.parse_boost_value()?;
                Ok(())
            }
            "include" => {
                q.include = this.parse_bool_literal("include")?;
                Ok(())
            }
            "analyzer" => {
                q.analyzer = Some(this.read_string()?);
                Ok(())
            }
            "boost" => {
                q.boost = this.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => Err(this.error(format!(
                "[more_like_this] query does not support parameter [{other}]"
            ))),
        })?;
        if q.fields.is_empty() {
            if fields_given {
                return Err(self.error_at_prev("more_like_this requires 'fields' to be non-empty"));
            }
            // Without `fields` the query reads every field, as OpenSearch does.
            q.fields.push("*".to_owned());
        }
        if q.like.is_empty() {
            return Err(self.error_at_prev("[more_like_this] query requires [like]"));
        }
        Ok(Query::MoreLikeThis(q))
    }

    fn parse_pinned_doc_ref(&mut self, depth: usize) -> QuorixResult<PinnedDocRef> {
        let mut index = None;
        let mut id = None;
        self.for_each_object_field(|p, key| match key {
            "_index" | "index" => {
                index = Some(p.read_string()?);
                Ok(())
            }
            "_id" | "id" => {
                id = Some(p.parse_string_or_scalar_as_string()?);
                Ok(())
            }
            "_routing" => {
                p.skip_json_value(depth + 1)?;
                Ok(())
            }
            other => Err(p.error(format!(
                "[pinned] docs entry does not support field [{other}]"
            ))),
        })?;
        let id = id.ok_or_else(|| self.error_at_prev("[pinned] docs entry requires [_id]"))?;
        Ok(PinnedDocRef { index, id })
    }

    fn parse_pinned(&mut self, depth: usize) -> QuorixResult<Query> {
        let mut ids: Vec<String> = Vec::new();
        let mut docs: Vec<PinnedDocRef> = Vec::new();
        let mut organic: Option<Query> = None;
        let mut boost = 1.0_f32;
        self.for_each_object_field(|this, key| match key {
            "ids" => {
                this.expect_byte(b'[', "array of IDs in [pinned]")?;
                let mut first = true;
                loop {
                    match this.peek_ws() {
                        Some(b']') => {
                            this.parser.read.eat(1);
                            break;
                        }
                        Some(b',') if !first => {
                            this.parser.read.eat(1);
                        }
                        Some(_) if first => {}
                        _ => return Err(this.error("expected ID or `]` in [pinned] ids")),
                    }
                    first = false;
                    ids.push(this.parse_string_or_scalar_as_string()?);
                }
                Ok(())
            }
            "docs" => {
                this.expect_byte(b'[', "array of docs in [pinned]")?;
                let mut first = true;
                loop {
                    match this.peek_ws() {
                        Some(b']') => {
                            this.parser.read.eat(1);
                            break;
                        }
                        Some(b',') if !first => {
                            this.parser.read.eat(1);
                        }
                        Some(b'{') if first => {}
                        _ => {
                            return Err(
                                this.error("expected document object or `]` in [pinned] docs")
                            );
                        }
                    }
                    first = false;
                    docs.push(this.parse_pinned_doc_ref(depth + 1)?);
                }
                Ok(())
            }
            "organic" => {
                organic = Some(this.parse_query_object(depth)?);
                Ok(())
            }
            "boost" => {
                boost = this.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => Err(this.error(format!(
                "[pinned] query does not support parameter [{other}]"
            ))),
        })?;
        let organic = organic
            .ok_or_else(|| self.error_at_prev("[pinned] query requires [organic] parameter"))?;
        Ok(Query::Pinned(PinnedQuery {
            ids,
            docs,
            organic: Box::new(organic),
            boost,
        }))
    }

    fn parse_feature_pivot(&mut self, what: &str) -> QuorixResult<f64> {
        let raw = match self.skip_ws() {
            Some(b'"') => {
                let s = self.read_string_after_quote()?;
                parse_feature_pivot_string(&s)
                    .ok_or_else(|| self.error_at_prev(format!("invalid {what} [{s}]")))?
            }
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                let s = self.read_number_raw(b)?;
                s.parse::<f64>()
                    .map_err(|_| self.error_at_prev(format!("invalid {what} [{s}]")))?
            }
            Some(_) => return Err(self.error_at_prev(format!("expected numeric or string {what}"))),
            None => return Err(self.error(format!("unexpected EOF while parsing {what}"))),
        };
        if !raw.is_finite() || raw <= 0.0 {
            return Err(self.error_at_prev(format!("{what} must be a positive finite number")));
        }
        Ok(raw)
    }

    fn parse_distance_origin(
        &mut self,
        depth: usize,
        round_up: bool,
    ) -> QuorixResult<DistanceOrigin> {
        self.check_depth(depth)?;
        match self.skip_ws() {
            Some(b'{') | Some(b'[') => {
                // `parse_geo_point_at` expects the opening token unconsumed.
                self.parser.read.backward(1);
                let pt = self.parse_geo_point_at(
                    depth,
                    quorix_index::mapping::geo_point::EffectivePoint::BottomLeft,
                )?;
                if !pt.is_valid() {
                    return Err(self.error_at_prev("invalid geo_point origin"));
                }
                Ok(DistanceOrigin::GeoPoint(pt))
            }
            Some(b'"') => {
                let s = self.read_string_after_quote()?;
                if s == "now" {
                    return Ok(DistanceOrigin::DateMillis(crate::moment::now_millis()));
                }
                // `distance_feature` parses its origin like the upper end of a range: a date
                // without a time names the end of its period.
                if round_up
                    && s.as_bytes().get(4) == Some(&b'-')
                    && let Some((_, hi)) = quorix_index::parse_date_literal_bounds(&s)
                    && let Ok(ms) = i64::try_from(hi.div_euclid(1_000_000))
                {
                    return Ok(DistanceOrigin::DateMillis(ms));
                }
                if let Some(ms) = parse_strict_date_optional_time(&s)
                    .or_else(|| parse_slash_date(&s))
                    .or_else(|| parse_explicit_date_epoch_millis(&s))
                {
                    return Ok(DistanceOrigin::DateMillis(ms));
                }
                if let Ok(v) = s.parse::<f64>()
                    && v.is_finite()
                {
                    return Ok(DistanceOrigin::Number(v));
                }
                if let Ok((lat, lon)) =
                    quorix_index::mapping::geo_point::parse_point_text(&s, false)
                {
                    let pt = crate::geo::GeoPoint::new(lat, lon);
                    if pt.is_valid() {
                        return Ok(DistanceOrigin::GeoPoint(pt));
                    }
                }
                Err(self.error_at_prev(format!("invalid distance_feature origin [{s}]")))
            }
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                let raw = self.read_number_raw(b)?;
                let v = raw
                    .parse::<f64>()
                    .map_err(|_| self.error_at_prev(format!("invalid origin number [{raw}]")))?;
                Ok(DistanceOrigin::Number(v))
            }
            Some(_) => {
                Err(self.error_at_prev("expected numeric, date string, or geo_point origin"))
            }
            None => Err(self.error("unexpected EOF while parsing distance_feature origin")),
        }
    }

    fn parse_distance_feature(&mut self, _depth: usize) -> QuorixResult<Query> {
        let mut field: Option<String> = None;
        let mut pivot: Option<f64> = None;
        let mut origin: Option<DistanceOrigin> = None;
        let mut boost = 1.0_f32;
        self.for_each_object_field(|this, key| match key {
            "field" => {
                field = Some(this.read_string()?);
                Ok(())
            }
            "pivot" => {
                pivot = Some(this.parse_feature_pivot("pivot")?);
                Ok(())
            }
            "origin" => {
                origin = Some(this.parse_distance_origin(2, true)?);
                Ok(())
            }
            "boost" => {
                boost = this.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => Err(this.error(format!(
                "[distance_feature] query does not support parameter [{other}]"
            ))),
        })?;
        let field =
            field.ok_or_else(|| self.error_at_prev("[distance_feature] query requires [field]"))?;
        let pivot =
            pivot.ok_or_else(|| self.error_at_prev("[distance_feature] query requires [pivot]"))?;
        let origin = origin
            .ok_or_else(|| self.error_at_prev("[distance_feature] query requires [origin]"))?;
        Ok(Query::DistanceFeature(DistanceFeatureQuery {
            field,
            pivot,
            origin,
            boost,
        }))
    }

    fn parse_rank_feature_function(&mut self, name: &str) -> QuorixResult<RankFeatureFunction> {
        let mut pivot: Option<f64> = None;
        let mut scaling_factor: Option<f64> = None;
        let mut exponent: Option<f64> = None;
        self.for_each_object_field(|p, key| match key {
            "pivot" => {
                pivot = Some(p.parse_feature_pivot("pivot")?);
                Ok(())
            }
            "scaling_factor" => {
                scaling_factor = Some(p.parse_feature_pivot("scaling_factor")?);
                Ok(())
            }
            "exponent" => {
                exponent = Some(p.parse_feature_pivot("exponent")?);
                Ok(())
            }
            other => Err(p.error(format!(
                "[{name}] function does not support parameter [{other}]"
            ))),
        })?;
        let allowed: &[&str] = match name {
            "saturation" => &["pivot"],
            "log" => &["scaling_factor"],
            "sigmoid" => &["pivot", "exponent"],
            _ => &[],
        };
        for (key, given) in [
            ("pivot", pivot.is_some()),
            ("scaling_factor", scaling_factor.is_some()),
            ("exponent", exponent.is_some()),
        ] {
            if given && !allowed.contains(&key) {
                return Err(self.error_at_prev(format!(
                    "[{name}] function does not support parameter [{key}]"
                )));
            }
        }
        match name {
            "saturation" => Ok(match pivot {
                Some(pivot) => RankFeatureFunction::Saturation { pivot },
                None => RankFeatureFunction::SaturationAuto,
            }),
            "log" => {
                let scaling_factor = scaling_factor.ok_or_else(|| {
                    self.error_at_prev("[log] requires positive [scaling_factor]")
                })?;
                Ok(RankFeatureFunction::Log { scaling_factor })
            }
            "sigmoid" => {
                let pivot = pivot
                    .ok_or_else(|| self.error_at_prev("[sigmoid] requires positive [pivot]"))?;
                let exponent = exponent
                    .ok_or_else(|| self.error_at_prev("[sigmoid] requires positive [exponent]"))?;
                Ok(RankFeatureFunction::Sigmoid { pivot, exponent })
            }
            "linear" => Ok(RankFeatureFunction::Linear),
            other => Err(self.error_at_prev(format!("unknown rank_feature function [{other}]"))),
        }
    }

    fn parse_rank_feature(&mut self, _depth: usize) -> QuorixResult<Query> {
        let mut field: Option<String> = None;
        let mut function: Option<RankFeatureFunction> = None;
        let mut boost = 1.0_f32;
        self.for_each_object_field(|this, key| match key {
            "field" => {
                field = Some(this.read_string()?);
                Ok(())
            }
            "saturation" | "log" | "sigmoid" | "linear" => {
                if function.is_some() {
                    return Err(this.error(format!(
                        "[rank_feature] query supports only one scoring function, found duplicate [{key}]"
                    )));
                }
                function = Some(this.parse_rank_feature_function(key)?);
                Ok(())
            }
            "boost" => {
                boost = this.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => Err(this.error(format!(
                "[rank_feature] query does not support parameter [{other}]"
            ))),
        })?;
        let field =
            field.ok_or_else(|| self.error_at_prev("[rank_feature] query requires [field]"))?;
        Ok(Query::RankFeature(RankFeatureQuery {
            field,
            function: function.unwrap_or_default(),
            boost,
        }))
    }

    fn parse_rank_features(&mut self, _depth: usize) -> QuorixResult<Query> {
        let mut field: Option<String> = None;
        let mut feature: Option<String> = None;
        let mut function: Option<RankFeatureFunction> = None;
        let mut boost = 1.0_f32;
        self.for_each_object_field(|this, key| match key {
            "field" => {
                field = Some(this.read_string()?);
                Ok(())
            }
            "feature" => {
                feature = Some(this.read_string()?);
                Ok(())
            }
            "saturation" | "log" | "sigmoid" | "linear" => {
                if function.is_some() {
                    return Err(this.error(format!(
                        "[rank_features] query supports only one scoring function, found duplicate [{key}]"
                    )));
                }
                function = Some(this.parse_rank_feature_function(key)?);
                Ok(())
            }
            "boost" => {
                boost = this.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => Err(this.error(format!(
                "[rank_features] query does not support parameter [{other}]"
            ))),
        })?;
        let field =
            field.ok_or_else(|| self.error_at_prev("[rank_features] query requires [field]"))?;
        Ok(Query::RankFeatures(RankFeaturesQuery {
            field,
            feature,
            function: function.unwrap_or_default(),
            boost,
        }))
    }

    fn parse_positive_f32_value(&mut self, what: &str) -> QuorixResult<f32> {
        let v = match self.skip_ws() {
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                let raw = self.read_number_raw(b)?;
                raw.parse::<f32>()
                    .map_err(|_| self.error_at_prev(format!("invalid {what} number [{raw}]")))?
            }
            Some(_) => return Err(self.error_at_prev(format!("expected numeric value for {what}"))),
            None => return Err(self.error(format!("unexpected EOF while parsing {what}"))),
        };
        quorix_index::validate_sparse_weight(v).map_err(|_| {
            self.error_at_prev(format!(
                "{what} must be finite and strictly positive (> 0.0), got [{v}]"
            ))
        })?;
        Ok(v)
    }

    fn parse_neural_sparse(&mut self, _depth: usize) -> QuorixResult<Query> {
        let mut parsed: Option<NeuralSparseQuery> = None;
        self.for_each_object_field(|this, field_name| {
            if parsed.is_some() {
                return Err(this.error(
                    "[neural_sparse] query supports only one field entry per clause".to_owned(),
                ));
            }
            let mut q = NeuralSparseQuery {
                field: field_name.to_owned(),
                ..NeuralSparseQuery::default()
            };
            this.for_each_object_field(|inner, key| match key {
                "query_tokens" => {
                    q.query_tokens_present = true;
                    inner.for_each_object_field(|tok_p, tok_name| {
                        if tok_name.is_empty() {
                            return Err(tok_p.error(
                                "[neural_sparse] query_tokens does not allow empty token keys"
                                    .to_owned(),
                            ));
                        }
                        let w = tok_p.parse_positive_f32_value(&format!(
                            "[neural_sparse] query_tokens[{tok_name}]"
                        ))?;
                        q.query_tokens.push((tok_name.to_owned(), w));
                        Ok(())
                    })
                }
                "model_id" => {
                    q.model_id = Some(inner.read_string()?);
                    Ok(())
                }
                "analyzer" => {
                    q.analyzer = Some(inner.read_string()?);
                    Ok(())
                }
                "query_text" => {
                    q.query_text = Some(inner.read_string()?);
                    Ok(())
                }
                "max_token_score" => {
                    q.max_token_score =
                        Some(inner.parse_positive_f32_value("[neural_sparse] max_token_score")?);
                    Ok(())
                }
                "method_parameters" => {
                    let mut mp = NeuralSparseMethodParams {
                        top_n: None,
                        heap_factor: None,
                    };
                    inner.for_each_object_field(|mp_p, mp_key| match mp_key {
                        "top_n" => {
                            let n =
                                mp_p.parse_usize_value("[neural_sparse] method_parameters.top_n")?;
                            if n == 0 {
                                return Err(mp_p.error(
                                    "[neural_sparse] method_parameters.top_n must be > 0"
                                        .to_owned(),
                                ));
                            }
                            mp.top_n = Some(n);
                            Ok(())
                        }
                        "heap_factor" => {
                            mp.heap_factor = Some(mp_p.parse_positive_f32_value(
                                "[neural_sparse] method_parameters.heap_factor",
                            )?);
                            Ok(())
                        }
                        other => Err(mp_p.error(format!(
                            "[neural_sparse] method_parameters does not support parameter [{other}]"
                        ))),
                    })?;
                    q.method_parameters = Some(mp);
                    Ok(())
                }
                "boost" => {
                    q.boost = inner.parse_boost_value()?;
                    Ok(())
                }
                "_name" => {
                    q.name = Some(inner.read_string()?);
                    Ok(())
                }
                other => Err(inner.error(format!(
                    "[neural_sparse] query does not support parameter [{other}]"
                ))),
            })?;
            parsed = Some(q);
            Ok(())
        })?;
        let q = parsed.ok_or_else(|| {
            self.error_at_prev("[neural_sparse] query requires a target field object")
        })?;
        if !q.query_tokens_present && q.query_text.is_none() {
            return Err(QuorixError::IllegalArgument {
                reason: "either query_text field or query_tokens field must be provided for [neural_sparse] query".to_owned(),
            });
        }
        if q.query_text.as_deref() == Some("") {
            return Err(QuorixError::IllegalArgument {
                reason: "query_text field can not be empty".to_owned(),
            });
        }
        if q.model_id.as_deref() == Some("") {
            return Err(QuorixError::IllegalArgument {
                reason: "model_id field can not be empty".to_owned(),
            });
        }
        if q.analyzer.as_deref() == Some("") {
            return Err(QuorixError::IllegalArgument {
                reason: "analyzer field can not be empty".to_owned(),
            });
        }
        Ok(Query::NeuralSparse(q))
    }

    fn wrap_field_parse_error(object_name: &str, field: &str, err: QuorixError) -> QuorixError {
        match err {
            QuorixError::Parsing {
                reason,
                line,
                col,
                caused_by,
            } if !reason.contains("doesn't support values of type:")
                && !reason.starts_with("__")
                && !reason.contains("] failed to parse field [") =>
            {
                QuorixError::Parsing {
                    reason: format!("[{object_name}] failed to parse field [{field}]"),
                    line,
                    col,
                    caused_by: Some(Box::new(match caused_by {
                        Some(inner) => quorix_common::CausedBy::new("parsing_exception", reason)
                            .with_cause(*inner),
                        None => quorix_common::CausedBy::new("parsing_exception", reason),
                    })),
                }
            }
            other => other,
        }
    }

    fn parse_bool(&mut self, depth: usize) -> QuorixResult<Query> {
        let mut adjust_pure_negative = true;
        let mut bool_q = BoolQuery::default();
        self.for_each_object_field(|this, key| match key {
            "must" => this
                .parse_clause_or_array(depth, &mut bool_q.must)
                .map_err(|e| Self::wrap_field_parse_error("bool", "must", e)),
            "filter" => this
                .parse_clause_or_array(depth, &mut bool_q.filter)
                .map_err(|e| Self::wrap_field_parse_error("bool", "filter", e)),
            "should" => this
                .parse_clause_or_array(depth, &mut bool_q.should)
                .map_err(|e| Self::wrap_field_parse_error("bool", "should", e)),
            "must_not" => this
                .parse_clause_or_array(depth, &mut bool_q.must_not)
                .map_err(|e| Self::wrap_field_parse_error("bool", "must_not", e)),
            "minimum_should_match" => {
                bool_q.minimum_should_match = Some(this.parse_msm_value()?);
                Ok(())
            }
            "boost" => {
                bool_q.boost = this.parse_boost_value()?;
                Ok(())
            }
            "adjust_pure_negative" => {
                let token = match this.peek_ws() {
                    Some(b'n') => Some("VALUE_NULL"),
                    Some(b'-' | b'0'..=b'9') => Some("VALUE_NUMBER"),
                    Some(b'{') => Some("START_OBJECT"),
                    Some(b'[') => Some("START_ARRAY"),
                    _ => None,
                };
                if let Some(token) = token {
                    return Err(this.error_at_prev(format!(
                        "[bool] adjust_pure_negative doesn't support values of type: {token}"
                    )));
                }
                adjust_pure_negative = this.parse_bool_value().map_err(|err| match err {
                    QuorixError::Parsing {
                        reason, line, col, ..
                    } if reason.starts_with("Failed to parse value [") => QuorixError::Parsing {
                        reason: "[bool] failed to parse field [adjust_pure_negative]".to_owned(),
                        line,
                        col,
                        caused_by: Some(Box::new(quorix_common::CausedBy::new(
                            "illegal_argument_exception",
                            reason,
                        ))),
                    },
                    other => other,
                })?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => Err(this.error(format!("[bool] query does not support parameter [{other}]"))),
        })?;
        // Without the implicit `match_all`, clauses that only exclude match nothing.
        if !adjust_pure_negative
            && !bool_q.must_not.is_empty()
            && bool_q.must.is_empty()
            && bool_q.filter.is_empty()
            && bool_q.should.is_empty()
        {
            return Ok(Query::match_none());
        }
        Ok(Query::Bool(bool_q))
    }

    fn parse_f64_value(&mut self, what: &str) -> QuorixResult<f64> {
        let v = match self.skip_ws() {
            Some(b'"') => {
                let s = self.read_string_after_quote()?;
                s.parse::<f64>()
                    .map_err(|_| self.error_at_prev(format!("invalid {what} string [{s}]")))?
            }
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                let raw = self.read_number_raw(b)?;
                raw.parse::<f64>()
                    .map_err(|_| self.error_at_prev(format!("invalid {what} number [{raw}]")))?
            }
            Some(_) => return Err(self.error_at_prev(format!("expected numeric {what}"))),
            None => return Err(self.error(format!("unexpected EOF while parsing {what}"))),
        };
        if !v.is_finite() {
            return Err(self.error_at_prev(format!("{what} must be finite")));
        }
        Ok(v)
    }

    fn parse_f32_finite(&mut self, what: &str) -> QuorixResult<f32> {
        let v = self.parse_f64_value(what)? as f32;
        if !v.is_finite() {
            return Err(self.error_at_prev(format!("{what} must be finite")));
        }
        Ok(v)
    }

    fn parse_decay_span_raw(&mut self, what: &str) -> QuorixResult<(Option<String>, Option<f64>)> {
        match self.skip_ws() {
            Some(b'"') => Ok((Some(self.read_string_after_quote()?), None)),
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                let raw = self.read_number_raw(b)?;
                let v = raw
                    .parse::<f64>()
                    .map_err(|_| self.error_at_prev(format!("invalid decay {what} [{raw}]")))?;
                Ok((None, Some(v)))
            }
            Some(_) => Err(self.error_at_prev(format!("expected numeric or duration {what}"))),
            None => Err(self.error(format!("unexpected EOF while parsing decay {what}"))),
        }
    }

    /// Reads a `random_score` seed as OpenSearch does: a 32-bit integer is used as is, a larger one
    /// and a string by their Java `hashCode`.
    fn parse_seed_value(&mut self) -> QuorixResult<u64> {
        match self.skip_ws() {
            Some(b'"') => {
                let s = self.read_string_after_quote()?;
                let hash = s.encode_utf16().fold(0_i32, |h, unit| {
                    h.wrapping_mul(31).wrapping_add(i32::from(unit))
                });
                Ok(i64::from(hash) as u64)
            }
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                let raw = self.read_number_raw(b)?;
                let seed = raw.parse::<i64>().map_err(|_| {
                    self.error_at_prev(format!("random_score seed must be an integer, got [{raw}]"))
                })?;
                let hash = if i32::try_from(seed).is_ok() {
                    seed as i32
                } else {
                    (seed ^ ((seed as u64) >> 32) as i64) as i32
                };
                Ok(i64::from(hash) as u64)
            }
            Some(_) => Err(self.error_at_prev("expected integer or string random_score seed")),
            None => Err(self.error("unexpected EOF while parsing random_score seed")),
        }
    }

    fn parse_constant_score(&mut self, depth: usize) -> QuorixResult<Query> {
        let mut filter: Option<Query> = None;
        let mut boost = 1.0_f32;
        self.for_each_object_field(|this, key| match key {
            "filter" => {
                filter = Some(this.parse_query_object(depth)?);
                Ok(())
            }
            "boost" => {
                boost = this.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => Err(this.error(format!(
                "[constant_score] query does not support parameter [{other}]"
            ))),
        })?;
        let filter = filter.ok_or_else(|| {
            self.error_at_prev("[constant_score] query requires [filter] parameter")
        })?;
        Ok(Query::ConstantScore(ConstantScoreQuery {
            filter: Box::new(filter),
            boost,
        }))
    }

    fn parse_boosting(&mut self, depth: usize) -> QuorixResult<Query> {
        let mut positive: Option<Query> = None;
        let mut negative: Option<Query> = None;
        let mut negative_boost: Option<f32> = None;
        let mut boost = 1.0_f32;
        self.for_each_object_field(|this, key| match key {
            "positive" => {
                positive = Some(this.parse_query_object(depth)?);
                Ok(())
            }
            "negative" => {
                negative = Some(this.parse_query_object(depth)?);
                Ok(())
            }
            "negative_boost" => {
                negative_boost = Some(this.parse_boost_value()?);
                Ok(())
            }
            "boost" => {
                boost = this.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => Err(this.error(format!(
                "[boosting] query does not support parameter [{other}]"
            ))),
        })?;
        let positive = positive
            .ok_or_else(|| self.error_at_prev("[boosting] query requires [positive] parameter"))?;
        let negative = negative
            .ok_or_else(|| self.error_at_prev("[boosting] query requires [negative] parameter"))?;
        let negative_boost = negative_boost.ok_or_else(|| {
            self.error_at_prev("[boosting] query requires [negative_boost] parameter")
        })?;
        Ok(Query::Boosting(BoostingQuery {
            positive: Box::new(positive),
            negative: Box::new(negative),
            negative_boost,
            boost,
        }))
    }

    fn parse_dis_max(&mut self, depth: usize) -> QuorixResult<Query> {
        let mut queries: Vec<Query> = Vec::new();
        let mut tie_breaker = 0.0_f32;
        let mut boost = 1.0_f32;
        let mut has_queries = false;
        self.for_each_object_field(|this, key| match key {
            "queries" => {
                has_queries = true;
                this.expect_byte(b'[', "array of queries in [dis_max]")?;
                let mut first = true;
                loop {
                    match this.peek_ws() {
                        Some(b']') => {
                            this.parser.read.eat(1);
                            break;
                        }
                        Some(b',') if !first => {
                            this.parser.read.eat(1);
                        }
                        Some(b'{') if first => {}
                        _ => {
                            return Err(
                                this.error("expected query object or `]` in [dis_max] queries")
                            );
                        }
                    }
                    first = false;
                    queries.push(this.parse_query_object(depth)?);
                }
                Ok(())
            }
            "tie_breaker" => {
                tie_breaker = this.parse_f32_finite("tie_breaker")?;
                Ok(())
            }
            "boost" => {
                boost = this.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => Err(this.error(format!(
                "[dis_max] query does not support parameter [{other}]"
            ))),
        })?;
        if !has_queries || queries.is_empty() {
            return Err(self.error_at_prev("[dis_max] query requires [queries] parameter"));
        }
        Ok(Query::DisMax(DisMaxQuery {
            queries,
            tie_breaker,
            boost,
        }))
    }

    fn parse_function_score(&mut self, depth: usize) -> QuorixResult<Query> {
        let mut fs = FunctionScoreQuery::default();
        let mut shorthand = ScoreFunction::default();
        let mut has_shorthand = false;

        self.for_each_object_field(|this, key| match key {
            "query" => {
                *fs.query = this.parse_query_object(depth)?;
                Ok(())
            }
            "boost" => {
                fs.boost = this.parse_boost_value()?;
                Ok(())
            }
            "boost_mode" => {
                let mode = this.read_string()?;
                fs.boost_mode = match mode.as_str() {
                    "multiply" => BoostMode::Multiply,
                    "replace" => BoostMode::Replace,
                    "sum" => BoostMode::Sum,
                    "avg" => BoostMode::Avg,
                    "max" => BoostMode::Max,
                    "min" => BoostMode::Min,
                    other => {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "No enum constant org.opensearch.common.lucene.search.function.CombineFunction.{}",
                                other.to_ascii_uppercase()
                            ),
                        });
                    }
                };
                Ok(())
            }
            "score_mode" => {
                let mode = this.read_string()?;
                fs.score_mode = match mode.as_str() {
                    "multiply" => ScoreMode::Multiply,
                    "sum" => ScoreMode::Sum,
                    "avg" => ScoreMode::Avg,
                    "first" => ScoreMode::First,
                    "max" => ScoreMode::Max,
                    "min" => ScoreMode::Min,
                    other => {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "No enum constant org.opensearch.common.lucene.search.function.FunctionScoreQuery.ScoreMode.{}",
                                other.to_ascii_uppercase()
                            ),
                        });
                    }
                };
                Ok(())
            }
            "max_boost" => {
                fs.max_boost = Some(this.parse_f32_finite("max_boost")?);
                Ok(())
            }
            "min_score" => {
                fs.min_score = Some(this.parse_f32_finite("min_score")?);
                Ok(())
            }
            "functions" => {
                this.expect_byte(b'[', "array of functions in [function_score]")?;
                let mut first = true;
                loop {
                    match this.peek_ws() {
                        Some(b']') => {
                            this.parser.read.eat(1);
                            break;
                        }
                        Some(b',') if !first => {
                            this.parser.read.eat(1);
                        }
                        Some(b'{') if first => {}
                        _ => {
                            return Err(this.error(
                                "expected function object or `]` in [function_score] functions",
                            ));
                        }
                    }
                    first = false;
                    fs.functions.push(this.parse_score_function(depth + 1)?);
                }
                Ok(())
            }
            "weight" => {
                has_shorthand = true;
                let w = this.parse_f32_finite("weight")?;
                if w < 0.0 {
                    return Err(QuorixError::IllegalArgument {
                        reason: "[weight] cannot be negative for a filtering function".to_owned(),
                    });
                }
                shorthand.weight = Some(w);
                Ok(())
            }
            "random_score" => {
                has_shorthand = true;
                shorthand.kind = Some(ScoreFunctionKind::RandomScore(this.parse_random_score()?));
                Ok(())
            }
            "field_value_factor" => {
                has_shorthand = true;
                shorthand.kind = Some(ScoreFunctionKind::FieldValueFactor(
                    this.parse_field_value_factor()?,
                ));
                Ok(())
            }
            "gauss" => {
                has_shorthand = true;
                shorthand.kind = Some(ScoreFunctionKind::Decay(
                    this.parse_decay_function(DecayKind::Gauss)?,
                ));
                Ok(())
            }
            "exp" => {
                has_shorthand = true;
                shorthand.kind = Some(ScoreFunctionKind::Decay(
                    this.parse_decay_function(DecayKind::Exp)?,
                ));
                Ok(())
            }
            "linear" => {
                has_shorthand = true;
                shorthand.kind = Some(ScoreFunctionKind::Decay(
                    this.parse_decay_function(DecayKind::Linear)?,
                ));
                Ok(())
            }
            "script_score" => {
                has_shorthand = true;
                shorthand.kind = Some(ScoreFunctionKind::ScriptScore(
                    this.parse_script_function_wrapper()?,
                ));
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => Err(this.error(format!(
                "[function_score] query does not support parameter [{other}]"
            ))),
        })?;

        if has_shorthand {
            if !fs.functions.is_empty() {
                return Err(self.error_at_prev(
                    "[function_score] cannot specify both [functions] array and shorthand function",
                ));
            }
            fs.functions.push(shorthand);
        }
        Ok(Query::FunctionScore(fs))
    }

    fn parse_score_function(&mut self, depth: usize) -> QuorixResult<ScoreFunction> {
        let mut func = ScoreFunction::default();
        self.for_each_object_field(|this, key| match key {
            "filter" => {
                let _ = this.peek_ws();
                let start = this.parser.offset();
                func.filter = Some(this.parse_query_object(depth)?);
                let end = this.parser.offset();
                func.filter_name = extract_filter_query_name(&this.input[start..end]);
                Ok(())
            }
            "weight" => {
                let w = this.parse_f32_finite("weight")?;
                if w < 0.0 {
                    return Err(QuorixError::IllegalArgument {
                        reason: "[weight] cannot be negative for a filtering function".to_owned(),
                    });
                }
                func.weight = Some(w);
                Ok(())
            }
            "random_score" => {
                func.kind = Some(ScoreFunctionKind::RandomScore(this.parse_random_score()?));
                Ok(())
            }
            "field_value_factor" => {
                func.kind = Some(ScoreFunctionKind::FieldValueFactor(
                    this.parse_field_value_factor()?,
                ));
                Ok(())
            }
            "gauss" => {
                func.kind = Some(ScoreFunctionKind::Decay(
                    this.parse_decay_function(DecayKind::Gauss)?,
                ));
                Ok(())
            }
            "exp" => {
                func.kind = Some(ScoreFunctionKind::Decay(
                    this.parse_decay_function(DecayKind::Exp)?,
                ));
                Ok(())
            }
            "linear" => {
                func.kind = Some(ScoreFunctionKind::Decay(
                    this.parse_decay_function(DecayKind::Linear)?,
                ));
                Ok(())
            }
            "script_score" => {
                func.kind = Some(ScoreFunctionKind::ScriptScore(
                    this.parse_script_function_wrapper()?,
                ));
                Ok(())
            }
            other => Err(this.error(format!(
                "[function_score] function entry does not support parameter [{other}]"
            ))),
        })?;
        Ok(func)
    }

    fn parse_script_function_wrapper(&mut self) -> QuorixResult<ScriptSpec> {
        let mut script: Option<ScriptSpec> = None;
        self.for_each_object_field(|this, key| match key {
            "script" => {
                script = Some(this.parse_script_spec()?);
                Ok(())
            }
            other => Err(this.error(format!(
                "[function_score.script_score] does not support parameter [{other}]"
            ))),
        })?;
        let spec =
            script.ok_or_else(|| self.error("[function_score.script_score] requires [script]"))?;
        spec.validate()?;
        Ok(spec)
    }

    fn parse_script_query(&mut self) -> QuorixResult<Query> {
        let mut script: Option<ScriptSpec> = None;
        let mut boost = 1.0_f32;
        self.for_each_object_field(|this, key| match key {
            "script" => {
                script = Some(this.parse_script_spec()?);
                Ok(())
            }
            "boost" => {
                boost = this.parse_f32_finite("boost")?;
                Ok(())
            }
            other => Err(this.error(format!(
                "[script] query does not support parameter [{other}]"
            ))),
        })?;
        let spec = script.ok_or_else(|| self.error("[script] query requires [script]"))?;
        spec.validate()?;
        Ok(Query::Script(ScriptQuery {
            script: spec,
            boost,
        }))
    }

    fn parse_sltr_query(&mut self, depth: usize) -> QuorixResult<Query> {
        let mut request = crate::sltr::SltrRequest::default();
        let mut boost = 1.0_f32;
        let mut name = None;
        self.for_each_object_field(|this, key| {
            match key {
                "model" => request.model = Some(this.parse_string_or_scalar_as_string()?),
                "featureset" => {
                    request.featureset = Some(this.parse_string_or_scalar_as_string()?);
                }
                "store" => request.store = Some(this.parse_string_or_scalar_as_string()?),
                "params" => {
                    if this.peek_ws() != Some(b'{') {
                        return Err(this.error("[sltr] failed to parse field [params]"));
                    }
                    request.params = Some(this.capture_raw_json_str(depth)?.to_owned());
                }
                "active_features" => {
                    request.active_features =
                        this.parse_string_array_or_single("sltr", "active_features")?;
                }
                // The feature values are not cached here, so both settings answer alike.
                "cache" => {
                    let flag = this.parse_bool_value().map_err(|_| QuorixError::Parsing {
                        reason: "[sltr] failed to parse field [cache]".to_owned(),
                        line: None,
                        col: None,
                        caused_by: None,
                    })?;
                    request.cache = Some(flag);
                }
                "boost" => boost = this.parse_f32_finite("boost")?,
                "_name" => name = Some(this.parse_string_or_scalar_as_string()?),
                other => {
                    return Err(this.error(format!("[sltr] query does not support [{other}]")));
                }
            }
            Ok(())
        })?;
        if request.model.is_none() && request.featureset.is_none() {
            return Err(self.error("Either [model] or [featureset] must be set."));
        }
        if request.params.is_none() {
            return Err(self.error("Field [params] is mandatory."));
        }
        crate::sltr::resolve(request, boost, name).map(Query::Sltr)
    }

    fn parse_script_score_query(&mut self, depth: usize) -> QuorixResult<Query> {
        let mut query: Option<Query> = None;
        let mut script: Option<ScriptSpec> = None;
        let mut min_score: Option<f32> = None;
        let mut boost = 1.0_f32;
        self.for_each_object_field(|this, key| match key {
            "query" => {
                query = Some(this.parse_query_object(depth)?);
                Ok(())
            }
            "script" => {
                script = Some(this.parse_script_spec()?);
                Ok(())
            }
            "min_score" => {
                min_score = Some(this.parse_f32_finite("min_score")?);
                Ok(())
            }
            "boost" => {
                boost = this.parse_f32_finite("boost")?;
                Ok(())
            }
            other => Err(this.error(format!(
                "[script_score] query does not support parameter [{other}]"
            ))),
        })?;
        let inner = query.ok_or_else(|| self.error("[script_score] query requires [query]"))?;
        let spec = script.ok_or_else(|| self.error("[script_score] query requires [script]"))?;
        spec.validate()?;
        Ok(Query::ScriptScore(ScriptScoreQuery {
            query: Box::new(inner),
            script: spec,
            min_score,
            boost,
        }))
    }

    fn parse_script_spec(&mut self) -> QuorixResult<ScriptSpec> {
        match self.peek_ws() {
            Some(b'"') => {
                let src = self.read_string()?;
                let spec = ScriptSpec::painless(src);
                spec.validate()?;
                Ok(spec)
            }
            Some(b'{') => {
                let mut spec = ScriptSpec::default();
                self.for_each_object_field(|this, key| match key {
                    "source" | "inline" => {
                        spec.source = this.read_string()?;
                        Ok(())
                    }
                    "lang" => {
                        spec.lang = this.read_string()?;
                        Ok(())
                    }
                    "params" => this.for_each_object_field(|this, pk| {
                        let val = this.parse_script_param()?;
                        spec.params.insert(pk.to_owned(), val);
                        Ok(())
                    }),
                    _ => {
                        this.skip_json_value(0)?;
                        Ok(())
                    }
                })?;
                spec.validate()?;
                Ok(spec)
            }
            _ => Err(self.error("expected string or object for [script]")),
        }
    }

    fn parse_script_param(&mut self) -> QuorixResult<ScriptParam> {
        match self.peek_ws() {
            Some(b'n') => {
                self.skip_json_value(0)?;
                Ok(ScriptParam::Null)
            }
            Some(b't') | Some(b'f') => Ok(ScriptParam::Bool(self.parse_bool_value()?)),
            Some(b'"') => Ok(ScriptParam::String(self.read_string()?)),
            Some(b'[') => {
                self.parser.read.eat(1);
                let mut items = Vec::new();
                let mut first = true;
                loop {
                    match self.peek_ws() {
                        Some(b']') => {
                            self.parser.read.eat(1);
                            break;
                        }
                        Some(b',') if !first => {
                            self.parser.read.eat(1);
                        }
                        Some(_) if first => {}
                        _ => return Err(self.error("expected `,` or `]` in script param array")),
                    }
                    first = false;
                    items.push(self.parse_script_param()?);
                }
                let mut all_numeric = !items.is_empty();
                let mut floats = Vec::with_capacity(items.len());
                for item in &items {
                    if let Some(f) = item.as_f64() {
                        floats.push(f as f32);
                    } else {
                        all_numeric = false;
                        break;
                    }
                }
                if all_numeric {
                    Ok(ScriptParam::FloatArray(floats))
                } else {
                    Ok(ScriptParam::Array(items))
                }
            }
            Some(b'{') => {
                let mut map = std::collections::BTreeMap::new();
                self.for_each_object_field(|this, k| {
                    let v = this.parse_script_param()?;
                    map.insert(k.to_owned(), v);
                    Ok(())
                })?;
                Ok(ScriptParam::Object(map))
            }
            Some(first @ (b'-' | b'0'..=b'9')) => {
                self.parser.read.eat(1);
                let raw = self.read_number_raw(first)?;
                if raw.contains('.') || raw.contains('e') || raw.contains('E') {
                    let f = raw
                        .parse::<f64>()
                        .map_err(|_| self.error(format!("invalid float param [{raw}]")))?;
                    Ok(ScriptParam::Float(f))
                } else {
                    let i = raw
                        .parse::<i64>()
                        .map_err(|_| self.error(format!("invalid integer param [{raw}]")))?;
                    Ok(ScriptParam::Int(i))
                }
            }
            _ => Err(self.error("unexpected token in script param")),
        }
    }

    fn parse_random_score(&mut self) -> QuorixResult<RandomScoreFunction> {
        let mut rs = RandomScoreFunction::default();
        self.for_each_object_field(|this, key| match key {
            "seed" => {
                rs.seed = Some(this.parse_seed_value()?);
                Ok(())
            }
            "field" => {
                rs.field = Some(this.read_string()?);
                Ok(())
            }
            other => Err(this.error(format!(
                "[random_score] does not support parameter [{other}]"
            ))),
        })?;
        Ok(rs)
    }

    fn parse_field_value_factor(&mut self) -> QuorixResult<FieldValueFactorFunction> {
        let mut field: Option<String> = None;
        let mut factor = 1.0_f64;
        let mut modifier = FieldValueFactorModifier::None;
        let mut missing: Option<f64> = None;
        self.for_each_object_field(|this, key| match key {
            "field" => {
                field = Some(this.read_string()?);
                Ok(())
            }
            "factor" => {
                factor = this.parse_f64_value("factor")?;
                Ok(())
            }
            "modifier" => {
                let m = this.read_string()?;
                modifier = match m.as_str() {
                    "none" => FieldValueFactorModifier::None,
                    "log" => FieldValueFactorModifier::Log,
                    "log1p" => FieldValueFactorModifier::Log1p,
                    "log2p" => FieldValueFactorModifier::Log2p,
                    "ln" => FieldValueFactorModifier::Ln,
                    "ln1p" => FieldValueFactorModifier::Ln1p,
                    "ln2p" => FieldValueFactorModifier::Ln2p,
                    "square" => FieldValueFactorModifier::Square,
                    "sqrt" => FieldValueFactorModifier::Sqrt,
                    "reciprocal" => FieldValueFactorModifier::Reciprocal,
                    other => {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("unsupported [field_value_factor] modifier [{other}]"),
                        });
                    }
                };
                Ok(())
            }
            "missing" => {
                missing = Some(this.parse_f64_value("missing")?);
                Ok(())
            }
            other => Err(this.error(format!(
                "[field_value_factor] does not support parameter [{other}]"
            ))),
        })?;
        let field = field
            .ok_or_else(|| self.error_at_prev("[field_value_factor] requires [field] parameter"))?;
        Ok(FieldValueFactorFunction {
            field,
            factor,
            modifier,
            missing,
        })
    }

    fn parse_decay_function(&mut self, kind: DecayKind) -> QuorixResult<DecayFunction> {
        let mut field: Option<String> = None;
        let mut origin: Option<f64> = None;
        let mut geo_origin: Option<crate::geo::GeoPoint> = None;
        let mut scale_raw: Option<(Option<String>, Option<f64>)> = None;
        let mut offset_raw: Option<(Option<String>, Option<f64>)> = None;
        let mut decay = 0.5_f64;
        let mut multi_value_mode = MultiValueMode::Min;

        self.for_each_object_field(|this, key| match key {
            "multi_value_mode" => {
                let mode = this.read_string()?;
                multi_value_mode = match mode.as_str() {
                    "min" => MultiValueMode::Min,
                    "max" => MultiValueMode::Max,
                    "avg" => MultiValueMode::Avg,
                    "sum" => MultiValueMode::Sum,
                    other => {
                        return Err(this.error_at_prev(format!(
                            "unsupported decay [multi_value_mode] [{other}]"
                        )));
                    }
                };
                Ok(())
            }
            other => {
                if field.is_some() {
                    return Err(this.error(format!(
                        "decay function does not support multiple fields ([{other}])"
                    )));
                }
                field = Some(other.to_owned());
                this.for_each_object_field(|p, param| match param {
                    "origin" => {
                        match p.parse_distance_origin(0, false)? {
                            DistanceOrigin::Number(v) => {
                                origin = Some(v);
                                geo_origin = None;
                            }
                            DistanceOrigin::DateMillis(ms) => {
                                origin = Some(ms as f64);
                                geo_origin = None;
                            }
                            DistanceOrigin::GeoPoint(pt) => {
                                origin = Some(0.0);
                                geo_origin = Some(pt);
                            }
                        }
                        Ok(())
                    }
                    "scale" => {
                        scale_raw = Some(p.parse_decay_span_raw("scale")?);
                        Ok(())
                    }
                    "offset" => {
                        offset_raw = Some(p.parse_decay_span_raw("offset")?);
                        Ok(())
                    }
                    "decay" => {
                        let d = p.parse_f64_value("decay")?;
                        if !(d > 0.0 && d < 1.0) {
                            return Err(p.error_at_prev(format!(
                                "decay [decay] must be strictly between 0.0 and 1.0, got [{d}]"
                            )));
                        }
                        decay = d;
                        Ok(())
                    }
                    param_other => Err(p.error(format!(
                        "decay function does not support parameter [{param_other}]"
                    ))),
                })
            }
        })?;

        let field = field.ok_or_else(|| self.error_at_prev("decay function requires a field"))?;
        let origin =
            origin.ok_or_else(|| self.error_at_prev("decay function requires [origin]"))?;
        let is_geo = geo_origin.is_some();
        let resolve_span = |raw: (Option<String>, Option<f64>), what: &str| -> QuorixResult<f64> {
            match raw {
                (Some(s), _) => {
                    if is_geo {
                        crate::geo::parse_distance_str(&s)
                            .map_err(|_| self.error_at_prev(format!("invalid decay {what} [{s}]")))
                    } else {
                        parse_duration_or_f64(&s).ok_or_else(|| {
                            self.error_at_prev(format!("invalid decay {what} [{s}]"))
                        })
                    }
                }
                (None, Some(v)) => Ok(v),
                (None, None) => {
                    Err(self.error_at_prev(format!("decay function requires [{what}]")))
                }
            }
        };
        let scale = scale_raw
            .ok_or_else(|| self.error_at_prev("decay function requires [scale]"))
            .and_then(|r| resolve_span(r, "scale"))?;
        if !scale.is_finite() || scale <= 0.0 {
            return Err(self.error_at_prev(format!(
                "decay [scale] must be positive finite number, got [{scale}]"
            )));
        }
        let offset = if let Some(r) = offset_raw {
            let o = resolve_span(r, "offset")?;
            if !o.is_finite() || o < 0.0 {
                return Err(self.error_at_prev(format!(
                    "decay [offset] must be non-negative finite number, got [{o}]"
                )));
            }
            o
        } else {
            0.0_f64
        };

        Ok(DecayFunction {
            kind,
            field,
            origin,
            geo_origin,
            scale,
            offset,
            decay,
            multi_value_mode,
        })
    }

    fn parse_operator_value(&mut self) -> QuorixResult<MatchOperator> {
        let op = self.read_string()?;
        if op.eq_ignore_ascii_case("or") {
            Ok(MatchOperator::Or)
        } else if op.eq_ignore_ascii_case("and") {
            Ok(MatchOperator::And)
        } else {
            Err(self.error_at_prev(format!("invalid operator [{op}]: expected `or` or `and`")))
        }
    }

    fn parse_bool_literal(&mut self, what: &str) -> QuorixResult<bool> {
        // A boolean written as the text `"true"` or `"false"` is accepted, like OpenSearch does.
        if self.peek_ws() == Some(b'"') {
            return match self.read_string()?.as_str() {
                "true" => Ok(true),
                "false" => Ok(false),
                other => Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "Failed to parse value [{other}] as only [true] or [false] are allowed."
                    ),
                }),
            };
        }
        match self.skip_ws() {
            Some(b't') => {
                self.parse_literal_after_first(b"true")?;
                Ok(true)
            }
            Some(b'f') => {
                self.parse_literal_after_first(b"false")?;
                Ok(false)
            }
            Some(b'"') => self.parse_quoted_bool(&format!("expected boolean for [{what}]")),
            Some(_) => Err(self.error_at_prev(format!("expected boolean for [{what}]"))),
            None => Err(self.error(format!("unexpected EOF while parsing [{what}]"))),
        }
    }

    fn parse_fields_array(&mut self, query_name: &str) -> QuorixResult<Vec<String>> {
        self.expect_byte(b'[', &format!("array of field names in [{query_name}]"))?;
        let mut fields = Vec::new();
        let mut first = true;
        loop {
            match self.peek_ws() {
                Some(b']') => {
                    self.parser.read.eat(1);
                    return Ok(fields);
                }
                Some(b',') if !first => {
                    self.parser.read.eat(1);
                }
                Some(b'"') if first => {}
                Some(b'n') => {
                    return Err(self.error(format!(
                        "[{query_name}] field name in [fields] cannot be null"
                    )));
                }
                _ => {
                    return Err(self.error(format!(
                        "expected field string or `]` in [{query_name}].fields"
                    )));
                }
            }
            first = false;
            if self.peek_ws() == Some(b'n') {
                return Err(self.error(format!(
                    "[{query_name}] field name in [fields] cannot be null"
                )));
            }
            let spec = self.read_string()?;
            // Validate `field_pattern^boost` syntax eagerly at parse time.
            parse_field_boost_spec(&spec).map_err(|e| match e {
                QuorixError::Parsing { reason, .. } => self.error_at_prev(reason),
                other => other,
            })?;
            fields.push(spec);
        }
    }

    fn parse_multi_match(&mut self, _depth: usize) -> QuorixResult<Query> {
        let mut query: Option<String> = None;
        let mut fields: Vec<String> = Vec::new();
        let mut query_type = MultiMatchType::BestFields;
        let mut tie_breaker = 0.0_f32;
        let mut tie_breaker_set = false;
        let mut operator = MatchOperator::Or;
        let mut minimum_should_match: Option<MinimumShouldMatch> = None;
        let mut slop = 0_u32;
        let mut fuzzy = FuzzyParams::default();
        let mut lenient = None;
        let mut analyzer: Option<String> = None;
        let mut zero_terms_query = ZeroTermsQuery::None;
        let mut boost = 1.0_f32;
        let mut has_cutoff_frequency = false;

        self.for_each_object_field(|this, key| match key {
            "query" => {
                query = Some(this.parse_string_or_scalar_as_string()?);
                Ok(())
            }
            "fields" => {
                fields = this.parse_fields_array("multi_match")?;
                Ok(())
            }
            "type" => {
                let t = this.read_string()?;
                query_type = match t.as_str() {
                    "best_fields" => MultiMatchType::BestFields,
                    "most_fields" => MultiMatchType::MostFields,
                    "cross_fields" => MultiMatchType::CrossFields,
                    "phrase" => MultiMatchType::Phrase,
                    "phrase_prefix" => MultiMatchType::PhrasePrefix,
                    "bool_prefix" => MultiMatchType::BoolPrefix,
                    other => {
                        return Err(QuorixError::ParseException {
                            reason: format!(
                                "failed to parse [multi_match] query type [{other}]. unknown type."
                            ),
                            caused_by: None,
                        });
                    }
                };
                Ok(())
            }
            "cutoff_frequency" => {
                this.parse_f64_value("cutoff_frequency")?;
                has_cutoff_frequency = true;
                Ok(())
            }
            "tie_breaker" => {
                tie_breaker = this.parse_f32_finite("tie_breaker")?;
                tie_breaker_set = true;
                Ok(())
            }
            "operator" => {
                operator = this.parse_operator_value()?;
                Ok(())
            }
            "minimum_should_match" => {
                minimum_should_match = Some(this.parse_msm_value()?);
                Ok(())
            }
            "slop" => {
                slop = this.parse_u32_value("slop")?;
                Ok(())
            }
            "lenient" => {
                lenient = Some(this.parse_bool_value()?);
                Ok(())
            }
            "auto_generate_synonyms_phrase_query" => this.parse_bool_value().map(drop),
            "analyzer" => {
                analyzer = Some(this.read_string()?);
                Ok(())
            }
            "zero_terms_query" => {
                zero_terms_query = this.parse_zero_terms_query()?;
                Ok(())
            }
            "boost" => {
                boost = this.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => {
                if this.parse_fuzzy_param("multi_match", other, &mut fuzzy)? {
                    Ok(())
                } else {
                    Err(this.error(format!("[multi_match] query does not support [{other}]")))
                }
            }
        })?;

        let query = query
            .ok_or_else(|| self.error_at_prev("[multi_match] query requires [query] parameter"))?;

        let type_name = match query_type {
            MultiMatchType::CrossFields => Some("cross_fields"),
            MultiMatchType::Phrase => Some("phrase"),
            MultiMatchType::PhrasePrefix => Some("phrase_prefix"),
            _ => None,
        };
        if let Some(name) = type_name
            && fuzzy.fuzziness.is_some()
        {
            return Err(self.error_at_prev(format!("Fuzziness not allowed for type [{name}]")));
        }
        if has_cutoff_frequency && query_type == MultiMatchType::BoolPrefix {
            return Err(self.error_at_prev("[cutoff_frequency] not allowed for type [bool_prefix]"));
        }
        if slop != 0 && query_type == MultiMatchType::BoolPrefix {
            return Err(self.error_at_prev("[slop] not allowed for type [bool_prefix]"));
        }

        // These types add the scores of the fields unless a tie breaker says otherwise.
        if !tie_breaker_set
            && matches!(
                query_type,
                MultiMatchType::MostFields | MultiMatchType::BoolPrefix
            )
        {
            tie_breaker = 1.0;
        }

        Ok(Query::MultiMatch(MultiMatchQuery {
            max_expansions: fuzzy.max_expansions,
            fuzzy: fuzzy.options(),
            lenient,
            query,
            fields,
            query_type,
            tie_breaker,
            operator,
            minimum_should_match,
            slop,
            analyzer,
            search_analyzers: Vec::new(),
            zero_terms_query,
            mapping_boosts: Vec::new(),
            boost,
        }))
    }

    fn parse_combined_fields(&mut self, _depth: usize) -> QuorixResult<Query> {
        let mut query: Option<String> = None;
        let mut fields: Vec<String> = Vec::new();
        let mut operator = MatchOperator::Or;
        let mut minimum_should_match: Option<MinimumShouldMatch> = None;
        let mut auto_generate_synonyms_phrase_query = true;
        let mut zero_terms_query = ZeroTermsQuery::None;
        let mut boost = 1.0_f32;

        self.for_each_object_field(|this, key| match key {
            "query" => {
                query = Some(this.parse_string_or_scalar_as_string()?);
                Ok(())
            }
            "fields" => {
                fields = this.parse_fields_array("combined_fields")?;
                Ok(())
            }
            "operator" => {
                operator = this.parse_operator_value()?;
                Ok(())
            }
            "minimum_should_match" => {
                minimum_should_match = Some(this.parse_msm_value()?);
                Ok(())
            }
            "auto_generate_synonyms_phrase_query" => {
                auto_generate_synonyms_phrase_query =
                    this.parse_bool_literal("auto_generate_synonyms_phrase_query")?;
                Ok(())
            }
            "zero_terms_query" => {
                zero_terms_query = this.parse_zero_terms_query()?;
                Ok(())
            }
            "boost" => {
                boost = this.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = this.read_string()?;
                Ok(())
            }
            other => Err(this.error(format!(
                "[combined_fields] query does not support parameter [{other}]"
            ))),
        })?;

        let query = query.ok_or_else(|| {
            self.error_at_prev("[combined_fields] query requires [query] parameter")
        })?;

        Ok(Query::CombinedFields(CombinedFieldsQuery {
            query,
            fields,
            operator,
            minimum_should_match,
            auto_generate_synonyms_phrase_query,
            zero_terms_query,
            boost,
        }))
    }

    fn parse_common_terms(&mut self, _depth: usize) -> QuorixResult<Query> {
        self.expect_single_field_object("common", |this, field| {
            if this.peek_ws() == Some(b'{') {
                let mut query: Option<String> = None;
                let mut cutoff_frequency = DEFAULT_COMMON_CUTOFF_FREQUENCY;
                let mut low_freq_operator = MatchOperator::Or;
                let mut high_freq_operator = MatchOperator::Or;
                let mut minimum_should_match: Option<CommonMinimumShouldMatch> = None;
                let mut analyzer: Option<String> = None;
                let mut boost = 1.0_f32;

                this.for_each_object_field(|p, key| match key {
                    "query" => {
                        query = Some(p.parse_string_or_scalar_as_string()?);
                        Ok(())
                    }
                    "cutoff_frequency" => {
                        let cf = p.parse_f64_value("cutoff_frequency")?;
                        if !cf.is_finite() || cf < 0.0 {
                            return Err(p.error_at_prev(format!(
                                "[common] cutoff_frequency must be non-negative finite number, got [{cf}]"
                            )));
                        }
                        cutoff_frequency = cf;
                        Ok(())
                    }
                    "low_freq_operator" => {
                        low_freq_operator = p.parse_operator_value()?;
                        Ok(())
                    }
                    "high_freq_operator" => {
                        high_freq_operator = p.parse_operator_value()?;
                        Ok(())
                    }
                    "minimum_should_match" => {
                        if p.peek_ws() == Some(b'{') {
                            let mut msm = CommonMinimumShouldMatch::default();
                            p.for_each_object_field(|mp, mk| match mk {
                                "low_freq" => {
                                    msm.low_freq = Some(mp.parse_msm_value()?);
                                    Ok(())
                                }
                                "high_freq" => {
                                    msm.high_freq = Some(mp.parse_msm_value()?);
                                    Ok(())
                                }
                                other => Err(mp.error(format!(
                                    "[common] minimum_should_match does not support [{other}]"
                                ))),
                            })?;
                            minimum_should_match = Some(msm);
                        } else {
                            let single = p.parse_msm_value()?;
                            minimum_should_match = Some(CommonMinimumShouldMatch {
                                low_freq: Some(single),
                                high_freq: None,
                            });
                        }
                        Ok(())
                    }
                    "analyzer" => {
                        analyzer = Some(p.read_string()?);
                        Ok(())
                    }
                    "boost" => {
                        boost = p.parse_boost_value()?;
                        Ok(())
                    }
                    "_name" => {
                        let _ = p.read_string()?;
                        Ok(())
                    }
                    other => Err(p.error(format!(
                        "[common] query does not support parameter [{other}]"
                    ))),
                })?;

                let query = query.ok_or_else(|| {
                    this.error_at_prev("[common] query requires [query] parameter")
                })?;

                Ok(Query::CommonTerms(CommonTermsQuery {
                    field,
                    query,
                    cutoff_frequency,
                    low_freq_operator,
                    high_freq_operator,
                    minimum_should_match,
                    analyzer,
                    boost,
                    group_stacked: false,
                }))
            } else {
                let query = this.parse_string_or_scalar_as_string()?;
                Ok(Query::CommonTerms(CommonTermsQuery::new(field, query)))
            }
        })
    }

    /// A boolean written as the string `"true"` or `"false"`, which OpenSearch accepts too.
    fn parse_quoted_bool(&mut self, message: &str) -> QuorixResult<bool> {
        match self.read_string_after_quote()?.as_ref() {
            "true" => Ok(true),
            "false" => Ok(false),
            _ => Err(self.error_at_prev(message)),
        }
    }

    fn parse_bool_value(&mut self) -> QuorixResult<bool> {
        // A boolean written as the text `"true"` or `"false"` is accepted, like OpenSearch does.
        if self.peek_ws() == Some(b'"') {
            return match self.read_string()?.as_str() {
                "true" => Ok(true),
                "false" => Ok(false),
                other => Err(self.error_at_prev(format!(
                    "Failed to parse value [{other}] as only [true] or [false] are allowed."
                ))),
            };
        }
        match self.skip_ws() {
            Some(b't') => {
                self.parse_literal_after_first(b"true")?;
                Ok(true)
            }
            Some(b'f') => {
                self.parse_literal_after_first(b"false")?;
                Ok(false)
            }
            Some(b'"') => self.parse_quoted_bool("expected boolean value (`true` or `false`)"),
            Some(_) => Err(self.error_at_prev("expected boolean value (`true` or `false`)")),
            None => Err(self.error("unexpected EOF while parsing boolean value")),
        }
    }

    fn parse_rewrite_mode_value(&mut self) -> QuorixResult<RewriteMode> {
        // A number or boolean is read as its text, which then fails like any unknown name.
        let spec = self.parse_string_or_scalar_as_string()?;
        RewriteMode::parse(&spec).ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("Failed to parse rewrite_method [{spec}]"),
        })
    }

    /// Reads the value of `key` if it is one of the parameters in [`FuzzyParams`].
    fn parse_fuzzy_param(
        &mut self,
        query: &str,
        key: &str,
        params: &mut FuzzyParams,
    ) -> QuorixResult<bool> {
        match key {
            "fuzziness" => params.fuzziness = Some(self.parse_fuzziness_value()?),
            "prefix_length" => {
                if self.peek_ws() == Some(b'-') {
                    return Err(QuorixError::IllegalArgument {
                        reason: if query == "multi_match" {
                            "No negative prefix length allowed.".to_owned()
                        } else {
                            format!("[{query}] requires prefix length to be non-negative.")
                        },
                    });
                }
                params.prefix_length = self.parse_usize_value("prefix_length")?;
            }
            "max_expansions" => {
                params.max_expansions = self.parse_usize_value("max_expansions")?;
                if params.max_expansions == 0 {
                    let reason = if query == "multi_match" {
                        "Max expansions must be strictly great than zero.".to_owned()
                    } else {
                        format!("[{query}] requires maxExpansions to be positive.")
                    };
                    return Err(QuorixError::IllegalArgument { reason });
                }
            }
            "fuzzy_transpositions" => params.transpositions = self.parse_bool_value()?,
            "fuzzy_rewrite" => params.rewrite = Some(self.parse_rewrite_mode_value()?),
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn parse_fuzziness_value(&mut self) -> QuorixResult<Fuzziness> {
        let raw = match self.skip_ws() {
            Some(b'"') => self.read_string_after_quote()?,
            Some(b) if b.is_ascii_digit() || b == b'-' => self.read_number_raw(b)?,
            Some(_) => return Err(self.error_at_prev("expected string or integer for [fuzziness]")),
            None => return Err(self.error("unexpected EOF while parsing [fuzziness]")),
        };
        Fuzziness::parse(&raw).ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("Invalid fuzziness value: {raw}"),
        })
    }

    fn parse_terms_set(&mut self, _depth: usize) -> QuorixResult<Query> {
        self.expect_single_field_object("terms_set", |this, field| {
            let mut terms: Option<Vec<String>> = None;
            let mut minimum_should_match_field: Option<String> = None;
            let mut minimum_should_match_script = None;
            let mut boost = 1.0_f32;
            this.for_each_object_field(|p, key| match key {
                "terms" => {
                    p.expect_byte(b'[', "`[` for [terms_set] terms")?;
                    let mut out = Vec::new();
                    let mut first = true;
                    loop {
                        match p.peek_ws() {
                            Some(b']') => {
                                p.parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !first => {
                                p.parser.read.eat(1);
                            }
                            Some(_) if first => {}
                            Some(_) => {
                                return Err(p.error("expected term value or `]` in [terms_set]"));
                            }
                            None => {
                                return Err(p.error("unexpected EOF inside [terms_set] terms"));
                            }
                        }
                        first = false;
                        out.push(p.parse_string_or_scalar_as_string()?);
                    }
                    terms = Some(out);
                    Ok(())
                }
                "minimum_should_match_field" => {
                    minimum_should_match_field = Some(p.read_string()?);
                    Ok(())
                }
                "minimum_should_match_script" => {
                    minimum_should_match_script = Some(p.parse_script_spec()?);
                    Ok(())
                }
                "boost" => {
                    boost = p.parse_boost_value()?;
                    Ok(())
                }
                "_name" => {
                    let _ = p.read_string()?;
                    Ok(())
                }
                other => Err(p.error(format!(
                    "[terms_set] query does not support parameter [{other}]"
                ))),
            })?;
            let terms = terms.ok_or_else(|| {
                this.error_at_prev("[terms_set] query requires [terms] parameter")
            })?;
            if minimum_should_match_field.is_some() && minimum_should_match_script.is_some() {
                return Err(QuorixError::IllegalArgument {
                    reason:
                        "A field has already been specified. Cannot specify both a field and script"
                            .to_owned(),
                });
            }
            Ok(Query::TermsSet(TermsSetQuery {
                minimum_should_match_script: minimum_should_match_script.map(
                    |script: ScriptSpec| {
                        script.with_param("num_terms", ScriptParam::Int(terms.len() as i64))
                    },
                ),
                field,
                terms,
                minimum_should_match_field,
                boost,
            }))
        })
    }

    fn parse_wildcard(&mut self, _depth: usize) -> QuorixResult<Query> {
        self.expect_single_field_object("wildcard", |this, field| {
            if this.peek_ws() == Some(b'{') {
                let mut value: Option<String> = None;
                let mut case_insensitive = false;
                let mut rewrite = RewriteMode::ConstantScore;
                let mut max_determinized_states = DEFAULT_MAX_DETERMINIZED_STATES;
                let mut boost = 1.0_f32;
                this.for_each_object_field(|p, key| match key {
                    "value" | "wildcard" => {
                        value = Some(p.read_string()?);
                        Ok(())
                    }
                    "case_insensitive" => {
                        case_insensitive = p.parse_bool_value()?;
                        Ok(())
                    }
                    "rewrite" => {
                        rewrite = p.parse_rewrite_mode_value()?;
                        Ok(())
                    }
                    "max_determinized_states" => {
                        max_determinized_states = p.parse_usize_value("max_determinized_states")?;
                        Ok(())
                    }
                    "boost" => {
                        boost = p.parse_boost_value()?;
                        Ok(())
                    }
                    "_name" => {
                        let _ = p.read_string()?;
                        Ok(())
                    }
                    other => Err(p.error(format!(
                        "[wildcard] query does not support parameter [{other}]"
                    ))),
                })?;
                let value = value.ok_or_else(|| {
                    this.error_at_prev("[wildcard] query requires [value] parameter")
                })?;
                Ok(Query::Wildcard(WildcardQuery {
                    field,
                    value,
                    case_insensitive,
                    rewrite,
                    max_determinized_states,
                    boost,
                }))
            } else {
                let value = this.read_string()?;
                Ok(Query::Wildcard(WildcardQuery::new(field, value)))
            }
        })
    }

    fn parse_regexp(&mut self, _depth: usize) -> QuorixResult<Query> {
        self.expect_single_field_object("regexp", |this, field| {
            if this.peek_ws() == Some(b'{') {
                let mut value: Option<String> = None;
                let mut flags = RegexpFlags::ALL;
                let mut case_insensitive = false;
                let mut max_determinized_states = DEFAULT_MAX_DETERMINIZED_STATES;
                let mut rewrite = RewriteMode::ConstantScore;
                let mut boost = 1.0_f32;
                this.for_each_object_field(|p, key| match key {
                    "value" => {
                        value = Some(p.read_string()?);
                        Ok(())
                    }
                    "flags" => {
                        let s = p.read_string()?;
                        flags =
                            RegexpFlags::parse(&s).ok_or_else(|| QuorixError::IllegalArgument {
                                reason: format!("invalid [regexp] flags [{s}]"),
                            })?;
                        Ok(())
                    }
                    "case_insensitive" => {
                        case_insensitive = p.parse_bool_value()?;
                        Ok(())
                    }
                    "max_determinized_states" => {
                        max_determinized_states = p.parse_usize_value("max_determinized_states")?;
                        Ok(())
                    }
                    "rewrite" => {
                        rewrite = p.parse_rewrite_mode_value()?;
                        Ok(())
                    }
                    "boost" => {
                        boost = p.parse_boost_value()?;
                        Ok(())
                    }
                    "_name" => {
                        let _ = p.read_string()?;
                        Ok(())
                    }
                    other => Err(p.error(format!(
                        "[regexp] query does not support parameter [{other}]"
                    ))),
                })?;
                let value = value.ok_or_else(|| {
                    this.error_at_prev("[regexp] query requires [value] parameter")
                })?;
                Ok(Query::Regexp(RegexpQuery {
                    field,
                    value,
                    flags,
                    case_insensitive,
                    max_determinized_states,
                    rewrite,
                    boost,
                }))
            } else {
                let value = this.read_string()?;
                Ok(Query::Regexp(RegexpQuery::new(field, value)))
            }
        })
    }

    fn parse_fuzzy(&mut self, _depth: usize) -> QuorixResult<Query> {
        self.expect_single_field_object("fuzzy", |this, field| {
            if this.peek_ws() == Some(b'{') {
                let mut value: Option<String> = None;
                let mut fuzziness = Fuzziness::default();
                let mut prefix_length = 0_usize;
                let mut max_expansions = DEFAULT_FUZZY_MAX_EXPANSIONS;
                let mut transpositions = true;
                let mut rewrite: Option<RewriteMode> = None;
                let mut boost = 1.0_f32;
                this.for_each_object_field(|p, key| match key {
                    "value" => {
                        value = Some(p.parse_string_or_scalar_as_string()?);
                        Ok(())
                    }
                    "fuzziness" => {
                        fuzziness = p.parse_fuzziness_value()?;
                        Ok(())
                    }
                    "prefix_length" => {
                        if p.peek_ws() == Some(b'-') {
                            return Err(QuorixError::query_creation_failed(
                                QuorixError::IllegalArgument {
                                    reason: "prefixLength cannot be negative.".to_owned(),
                                },
                            ));
                        }
                        prefix_length = p.parse_usize_value("prefix_length")?;
                        Ok(())
                    }
                    "max_expansions" => {
                        max_expansions = p.parse_usize_value("max_expansions")?;
                        Ok(())
                    }
                    "transpositions" => {
                        transpositions = p.parse_bool_value()?;
                        Ok(())
                    }
                    "rewrite" => {
                        rewrite = Some(p.parse_rewrite_mode_value()?);
                        Ok(())
                    }
                    "boost" => {
                        boost = p.parse_boost_value()?;
                        Ok(())
                    }
                    "_name" => {
                        let _ = p.read_string()?;
                        Ok(())
                    }
                    other => Err(p.error(format!(
                        "[fuzzy] query does not support parameter [{other}]"
                    ))),
                })?;
                let value = value.ok_or_else(|| {
                    this.error_at_prev("[fuzzy] query requires [value] parameter")
                })?;
                Ok(Query::Fuzzy(FuzzyQuery {
                    field,
                    value,
                    fuzziness,
                    prefix_length,
                    max_expansions,
                    transpositions,
                    rewrite: rewrite.unwrap_or(RewriteMode::TopTermsBlendedFreqs(max_expansions)),
                    boost,
                }))
            } else {
                let value = this.parse_string_or_scalar_as_string()?;
                Ok(Query::Fuzzy(FuzzyQuery::new(field, value)))
            }
        })
    }

    fn parse_query_string(&mut self, _depth: usize) -> QuorixResult<Query> {
        self.expect_byte(b'{', "query_string object `{`")?;
        let mut q = QueryStringQuery::new("");
        let mut escape = false;
        let mut has_query = false;
        let mut first = true;
        loop {
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                    break;
                }
                Some(b',') if !first => {
                    self.parser.read.eat(1);
                }
                Some(b'"') if first => {}
                _ => return Err(self.error("expected key or `}` in query_string query")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "query" => {
                    q.query = self.read_string()?;
                    has_query = true;
                }
                "default_field" => {
                    q.default_field = Some(self.read_string()?);
                }
                "fields" => {
                    q.fields = self.parse_fields_array("query_string")?;
                }
                "default_operator" => {
                    q.default_operator = self.parse_match_operator("query_string")?;
                }
                "type" => {
                    let t = self.read_string()?;
                    q.query_type = match t.as_str() {
                        "best_fields" => MultiMatchType::BestFields,
                        "most_fields" => MultiMatchType::MostFields,
                        "cross_fields" => MultiMatchType::CrossFields,
                        "phrase" => MultiMatchType::Phrase,
                        "phrase_prefix" => MultiMatchType::PhrasePrefix,
                        "bool_prefix" => MultiMatchType::BoolPrefix,
                        other => {
                            return Err(
                                self.error_at_prev(format!("unknown query_string type [{other}]"))
                            );
                        }
                    };
                }
                "tie_breaker" => {
                    q.tie_breaker = self.parse_f32_finite("query_string tie_breaker")?;
                }
                "analyzer" => {
                    q.analyzer = Some(self.read_string()?);
                }
                "allow_leading_wildcard" => {
                    q.allow_leading_wildcard =
                        self.parse_bool_literal("query_string allow_leading_wildcard")?;
                }
                "analyze_wildcard" => {
                    q.analyze_wildcard =
                        self.parse_bool_literal("query_string analyze_wildcard")?;
                }
                "auto_generate_synonyms_phrase_query" => {
                    q.auto_generate_synonyms_phrase_query = self
                        .parse_bool_literal("query_string auto_generate_synonyms_phrase_query")?;
                }
                "boost" => {
                    q.boost = self.parse_boost_value()?;
                }
                "enable_position_increments" => {
                    q.enable_position_increments =
                        self.parse_bool_literal("query_string enable_position_increments")?;
                }
                "fuzziness" => {
                    q.fuzziness = self.parse_fuzziness_value()?;
                }
                "fuzzy_max_expansions" => {
                    q.fuzzy_max_expansions =
                        self.parse_usize_value("query_string fuzzy_max_expansions")?;
                }
                "fuzzy_prefix_length" => {
                    q.fuzzy_prefix_length =
                        self.parse_usize_value("query_string fuzzy_prefix_length")?;
                }
                "fuzzy_transpositions" => {
                    q.fuzzy_transpositions =
                        self.parse_bool_literal("query_string fuzzy_transpositions")?;
                }
                "lenient" => {
                    q.lenient = Some(self.parse_bool_literal("query_string lenient")?);
                }
                "max_determinized_states" => {
                    q.max_determinized_states =
                        self.parse_usize_value("query_string max_determinized_states")?;
                }
                "minimum_should_match" => {
                    q.minimum_should_match = Some(self.parse_msm_value()?);
                }
                "phrase_slop" => {
                    q.phrase_slop = self.parse_u32_value("query_string phrase_slop")?;
                }
                "quote_analyzer" => {
                    q.quote_analyzer = Some(self.read_string()?);
                }
                "quote_field_suffix" => {
                    q.quote_field_suffix = Some(self.read_string()?);
                }
                "rewrite" => {
                    q.rewrite = self.parse_rewrite_mode_value()?;
                }
                "fuzzy_rewrite" => {
                    q.fuzzy_rewrite = Some(self.parse_rewrite_mode_value()?);
                }
                "escape" => escape = self.parse_bool_value()?,
                "time_zone" => {
                    q.time_zone = Some(self.read_string()?);
                }
                "_name" => {
                    q.name = Some(self.read_string()?);
                }
                other => {
                    return Err(self.error_at_prev(format!(
                        "[query_string] query does not support [{other}]"
                    )));
                }
            }
        }
        if !has_query {
            return Err(self.error_at_prev("query_string requires a [query] field"));
        }
        if escape {
            q.query = escape_query_string(&q.query);
        }
        Ok(Query::QueryString(q))
    }

    fn parse_simple_query_string(&mut self, _depth: usize) -> QuorixResult<Query> {
        self.expect_byte(b'{', "simple_query_string object `{`")?;
        let mut q = SimpleQueryStringQuery::new("");
        let mut has_query = false;
        let mut first = true;
        loop {
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                    break;
                }
                Some(b',') if !first => {
                    self.parser.read.eat(1);
                }
                Some(b'"') if first => {}
                _ => {
                    return Err(self.error("expected key or `}` in simple_query_string query"));
                }
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "query" => {
                    q.query = self.read_string()?;
                    has_query = true;
                }
                "fields" => {
                    q.fields = self.parse_fields_array("simple_query_string")?;
                }
                "default_operator" => {
                    q.default_operator = self.parse_match_operator("simple_query_string")?;
                }
                "analyzer" => {
                    q.analyzer = Some(self.read_string()?);
                }
                "analyze_wildcard" => {
                    q.analyze_wildcard =
                        self.parse_bool_literal("simple_query_string analyze_wildcard")?;
                }
                "auto_generate_synonyms_phrase_query" => {
                    q.auto_generate_synonyms_phrase_query = self.parse_bool_literal(
                        "simple_query_string auto_generate_synonyms_phrase_query",
                    )?;
                }
                "flags" => {
                    let raw = self.read_string()?;
                    q.flags = parse_simple_query_string_flags(&raw).map_err(|e| match e {
                        QuorixError::Parsing { reason, .. } => self.error_at_prev(reason),
                        other => other,
                    })?;
                }
                "fuzzy_max_expansions" => {
                    q.fuzzy_max_expansions =
                        self.parse_usize_value("simple_query_string fuzzy_max_expansions")?;
                }
                "fuzzy_prefix_length" => {
                    q.fuzzy_prefix_length =
                        self.parse_usize_value("simple_query_string fuzzy_prefix_length")?;
                }
                "fuzzy_transpositions" => {
                    q.fuzzy_transpositions =
                        self.parse_bool_literal("simple_query_string fuzzy_transpositions")?;
                }
                "lenient" => {
                    q.lenient = Some(self.parse_bool_literal("simple_query_string lenient")?);
                }
                "minimum_should_match" => {
                    q.minimum_should_match = Some(self.parse_msm_value()?);
                }
                "quote_field_suffix" => {
                    q.quote_field_suffix = Some(self.read_string()?);
                }
                "boost" => {
                    q.boost = self.parse_boost_value()?;
                }
                "_name" => {
                    q.name = Some(self.read_string()?);
                }
                other => {
                    return Err(self
                        .error_at_prev(format!("[simple_query_string] unknown field [{other}]")));
                }
            }
        }
        if !has_query {
            return Err(self.error_at_prev("simple_query_string requires a [query] field"));
        }
        Ok(Query::SimpleQueryString(q))
    }
}

fn parse_duration_or_f64(s: &str) -> Option<f64> {
    let trimmed = s.trim();
    if let Ok(v) = trimmed.parse::<f64>() {
        return v.is_finite().then_some(v);
    }
    let (num_str, mult) = if let Some(n) = trimmed.strip_suffix("ms") {
        (n, 1.0)
    } else if let Some(n) = trimmed.strip_suffix('s') {
        (n, 1_000.0)
    } else if let Some(n) = trimmed.strip_suffix('m') {
        (n, 60_000.0)
    } else if let Some(n) = trimmed.strip_suffix('h') {
        (n, 3_600_000.0)
    } else if let Some(n) = trimmed.strip_suffix('d') {
        (n, 86_400_000.0)
    } else if let Some(n) = trimmed.strip_suffix('w') {
        (n, 604_800_000.0)
    } else {
        let n = trimmed.strip_suffix('y')?;
        (n, 365.0 * 86_400_000.0)
    };
    let val = num_str.trim().parse::<f64>().ok()?;
    let total = val * mult;
    total.is_finite().then_some(total)
}

fn parse_feature_pivot_string(s: &str) -> Option<f64> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(v) = trimmed.parse::<f64>() {
        return (v.is_finite() && v > 0.0).then_some(v);
    }
    let lower = trimmed.to_ascii_lowercase();
    const UNITS: &[(&str, f64)] = &[
        ("nanos", 1e-6),
        ("micros", 1e-3),
        ("nmi", 1_852.0),
        ("min", 60_000.0),
        ("km", 1_000.0),
        ("ms", 1.0),
        ("mi", 1_609.344),
        ("yd", 0.9144),
        ("ft", 0.3048),
        ("s", 1_000.0),
        ("m", 1.0),
        ("h", 3_600_000.0),
        ("d", 86_400_000.0),
        ("w", 604_800_000.0),
    ];
    for &(suffix, mult) in UNITS {
        if let Some(num) = lower.strip_suffix(suffix) {
            let val = num.trim().parse::<f64>().ok()? * mult;
            return (val.is_finite() && val > 0.0).then_some(val);
        }
    }
    None
}

fn parse_number_to_term_value(raw: &str) -> Option<TermValue> {
    if raw.contains(['.', 'e', 'E']) {
        raw.parse::<f64>().ok().map(TermValue::Float)
    } else if let Ok(i) = raw.parse::<i64>() {
        Some(TermValue::Int(i))
    } else if let Ok(u) = raw.parse::<u64>() {
        Some(TermValue::Uint(u))
    } else {
        raw.parse::<f64>().ok().map(TermValue::Float)
    }
}

/// A decimal literal whose double is a whole number beyond 2^53 reads as that whole number, so
/// that an `unsigned_long` or `long` bound keeps the digits a double would round away.
fn exact_integral_bound(raw: &str, value: f64) -> RangeValue {
    if value.is_finite()
        && value.fract() == 0.0
        && value.abs() >= 9_007_199_254_740_992.0
        && let Some((whole, _)) = quorix_common::decimal::truncated_decimal(raw.trim())
    {
        if let Ok(u) = u64::try_from(whole) {
            return RangeValue::Uint(u);
        }
        if let Ok(i) = i64::try_from(whole) {
            return RangeValue::Int(i);
        }
    }
    RangeValue::Float(value)
}

fn parse_number_to_range_value(raw: &str) -> Option<RangeValue> {
    if raw.contains(['.', 'e', 'E']) {
        raw.parse::<f64>()
            .ok()
            .map(|f| exact_integral_bound(raw, f))
    } else if let Ok(i) = raw.parse::<i64>() {
        Some(RangeValue::Int(i))
    } else if let Ok(u) = raw.parse::<u64>() {
        Some(RangeValue::Uint(u))
    } else {
        raw.parse::<f64>().ok().map(RangeValue::Float)
    }
}

/// Parameters of fuzzy terms that several text queries accept.
struct FuzzyParams {
    fuzziness: Option<Fuzziness>,
    prefix_length: usize,
    max_expansions: usize,
    transpositions: bool,
    rewrite: Option<RewriteMode>,
}

impl Default for FuzzyParams {
    fn default() -> Self {
        Self {
            fuzziness: None,
            prefix_length: 0,
            max_expansions: DEFAULT_MAX_EXPANSIONS,
            transpositions: true,
            rewrite: None,
        }
    }
}

impl FuzzyParams {
    /// The options of the fuzzy terms, or `None` when no fuzziness is requested.
    fn options(self) -> Option<FuzzyOptions> {
        Some(FuzzyOptions {
            fuzziness: self.fuzziness?,
            prefix_length: self.prefix_length,
            max_expansions: self.max_expansions,
            transpositions: self.transpositions,
            rewrite: self.rewrite,
        })
    }
}

/// Puts a backslash in front of every operator character of the query string syntax.
fn escape_query_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    for c in text.chars() {
        if r#"\+-!():^[]"{}~*?|&/"#.contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

fn escape_wildcard_literal(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if matches!(ch, '*' | '?' | '\\') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

fn coerce_range_string(s: &str) -> RangeValue {
    coerce_range_string_with_format(s, None, None, false)
}

fn coerce_range_string_with_format(
    s: &str,
    format: Option<&str>,
    tz_offset_ms: Option<&quorix_index::LocalZone>,
    round_up: bool,
) -> RangeValue {
    let apply_tz = |ms: i64| -> i64 {
        if let Some(zone) = tz_offset_ms
            && !has_explicit_tz_suffix(s)
        {
            zone.local_to_utc_millis(ms)
        } else {
            ms
        }
    };
    if let Some(ms) = eval_date_math_millis(s, format, round_up) {
        return RangeValue::DateMillis(apply_tz(ms));
    }
    if let Some(fmt) = format
        && let Some((lo, hi)) = quorix_index::parse_date_format_bounds(s, fmt)
        && let Ok(ms) = i64::try_from((if round_up { hi } else { lo }).div_euclid(1_000_000))
    {
        return RangeValue::DateMillis(apply_tz(ms));
    }
    if let Some(fmt) = format
        && let Some(ms) = parse_date_with_format(s, fmt)
    {
        return RangeValue::DateMillis(apply_tz(ms));
    }
    if s.as_bytes().get(4) == Some(&b'-')
        && let Some((lo, hi)) = quorix_index::parse_date_literal_bounds(s)
    {
        if has_sub_ms_fraction(s) {
            // `date_nanos` fields keep the digits below the millisecond; the field type decides.
            return RangeValue::Keyword(s.to_owned());
        }
        let ns = if round_up { hi } else { lo };
        let shifted = tz_offset_ms.is_some() && !has_explicit_tz_suffix(s);
        if !shifted && ns.rem_euclid(1_000_000) != 0 {
            // The rounded edge reaches below the millisecond; `date_nanos` fields keep it, so the
            // field type picks the edge.
            return RangeValue::Keyword(s.to_owned());
        }
        if let Ok(ms) = i64::try_from(ns.div_euclid(1_000_000)) {
            return RangeValue::DateMillis(apply_tz(ms));
        }
    }
    // Slash dates stay raw: only the mapped field knows which format reads them and how far a
    // partial date rounds.
    if let Some(ms) = parse_strict_date_optional_time(s)
        .or_else(|| tz_offset_ms.and_then(|_| parse_slash_date(s)))
    {
        return RangeValue::DateMillis(apply_tz(ms));
    }
    if let Some(ms) = parse_explicit_date_epoch_millis(s) {
        return RangeValue::Int(ms);
    }
    if let Ok(f) = s.parse::<f64>() {
        return exact_integral_bound(s, f);
    }
    RangeValue::Keyword(s.to_owned())
}

/// `true` when `s` spells more than three fractional-second digits.
fn has_sub_ms_fraction(s: &str) -> bool {
    s.find(['.', ','])
        .is_some_and(|i| s[i + 1..].bytes().take_while(u8::is_ascii_digit).count() > 3)
}

fn has_explicit_tz_suffix(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    if bytes[bytes.len() - 1] == b'Z' {
        return true;
    }
    if let Some(t_pos) = bytes.iter().position(|&b| b == b'T' || b == b' ') {
        let time_part = &bytes[t_pos + 1..];
        return time_part.iter().any(|&b| b == b'+' || b == b'-');
    }
    false
}

fn parse_date_with_format(s: &str, format: &str) -> Option<i64> {
    if let Some(ms) = quorix_index::parse_date_with_format(s, format) {
        return Some(ms);
    }
    let formats: Vec<String> = format
        .split("||")
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(str::to_owned)
        .collect();
    if formats.is_empty() {
        return None;
    }
    for fmt in &formats {
        match fmt.as_str() {
            "epoch_millis" => {
                if let Ok(ms) = s.parse::<i64>() {
                    return Some(ms);
                }
            }
            "epoch_second" => {
                if let Ok(sec) = s.parse::<i64>() {
                    return sec.checked_mul(1_000);
                }
            }
            _ => {}
        }
    }
    quorix_index::parse_explicit_date_str(s)
        .or_else(|| parse_strict_date_optional_time(s))
        .or_else(|| parse_slash_date(s))
}

pub(crate) fn eval_date_math_millis(
    expr: &str,
    format: Option<&str>,
    round_up: bool,
) -> Option<i64> {
    let (anchor, ops) = if let Some((a, m)) = expr.split_once("||") {
        (a.trim(), m.trim())
    } else if expr == "now" {
        ("now", "")
    } else {
        let rest = expr.strip_prefix("now")?;
        if rest.starts_with(['+', '-', '/']) {
            ("now", rest)
        } else {
            return None;
        }
    };

    let mut ms = if anchor == "now" {
        crate::moment::now_millis()
    } else {
        format
            .and_then(|fmt| parse_date_with_format(anchor, fmt))
            .or_else(|| parse_strict_date_optional_time(anchor))
            .or_else(|| parse_slash_date(anchor))
            .or_else(|| {
                quorix_index::parse_date_literal_bounds(anchor)
                    .and_then(|(lo, _)| i64::try_from(lo.div_euclid(1_000_000)).ok())
            })
            .or_else(|| parse_explicit_date_epoch_millis(anchor))?
    };

    let bytes = ops.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let op = bytes[i];
        i += 1;
        match op {
            b'+' | b'-' => {
                let sign = if op == b'+' { 1_i64 } else { -1_i64 };
                let num_start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let amount = if i > num_start {
                    ops[num_start..i].parse::<i64>().ok()?
                } else {
                    1
                };
                let unit = *bytes.get(i)?;
                i += 1;
                ms = apply_date_math_offset(ms, sign.checked_mul(amount)?, unit)?;
            }
            b'/' => {
                let unit = *bytes.get(i)?;
                i += 1;
                ms = apply_date_math_round(ms, unit, round_up)?;
            }
            _ => return None,
        }
    }
    Some(ms)
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (y + i64::from(m <= 2), m, d)
}

fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = u64::from(m);
    let d = u64::from(d);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i64 - 719_468
}

fn days_in_month(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            let leap = (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
            if leap { 29 } else { 28 }
        }
        _ => 30,
    }
}

fn apply_date_math_offset(ms: i64, delta: i64, unit: u8) -> Option<i64> {
    const MS_PER_SEC: i64 = 1_000;
    const MS_PER_MIN: i64 = 60 * MS_PER_SEC;
    const MS_PER_HOUR: i64 = 60 * MS_PER_MIN;
    const MS_PER_DAY: i64 = 24 * MS_PER_HOUR;
    match unit {
        b's' => ms.checked_add(delta.checked_mul(MS_PER_SEC)?),
        b'm' => ms.checked_add(delta.checked_mul(MS_PER_MIN)?),
        b'h' | b'H' => ms.checked_add(delta.checked_mul(MS_PER_HOUR)?),
        b'd' => ms.checked_add(delta.checked_mul(MS_PER_DAY)?),
        b'w' => ms.checked_add(delta.checked_mul(7 * MS_PER_DAY)?),
        b'M' => {
            let day = ms.div_euclid(MS_PER_DAY);
            let tod = ms.rem_euclid(MS_PER_DAY);
            let (y, m, d) = civil_from_days(day);
            let total_m = y
                .checked_mul(12)?
                .checked_add(i64::from(m) - 1)?
                .checked_add(delta)?;
            let ny = total_m.div_euclid(12);
            let nm = (total_m.rem_euclid(12) + 1) as u32;
            let nd = d.min(days_in_month(ny, nm));
            days_from_civil(ny, nm, nd)
                .checked_mul(MS_PER_DAY)?
                .checked_add(tod)
        }
        b'y' => {
            let day = ms.div_euclid(MS_PER_DAY);
            let tod = ms.rem_euclid(MS_PER_DAY);
            let (y, m, d) = civil_from_days(day);
            let ny = y.checked_add(delta)?;
            let nd = d.min(days_in_month(ny, m));
            days_from_civil(ny, m, nd)
                .checked_mul(MS_PER_DAY)?
                .checked_add(tod)
        }
        _ => None,
    }
}

fn apply_date_math_round(ms: i64, unit: u8, round_up: bool) -> Option<i64> {
    const MS_PER_SEC: i64 = 1_000;
    const MS_PER_MIN: i64 = 60 * MS_PER_SEC;
    const MS_PER_HOUR: i64 = 60 * MS_PER_MIN;
    const MS_PER_DAY: i64 = 24 * MS_PER_HOUR;
    let floor = match unit {
        b's' => ms.div_euclid(MS_PER_SEC) * MS_PER_SEC,
        b'm' => ms.div_euclid(MS_PER_MIN) * MS_PER_MIN,
        b'h' | b'H' => ms.div_euclid(MS_PER_HOUR) * MS_PER_HOUR,
        b'd' => ms.div_euclid(MS_PER_DAY) * MS_PER_DAY,
        b'w' => {
            let day = ms.div_euclid(MS_PER_DAY);
            // 1970-01-01 (day 0) was Thursday; ISO week starts Monday.
            let dow = (day + 3).rem_euclid(7);
            (day - dow) * MS_PER_DAY
        }
        b'M' => {
            let day = ms.div_euclid(MS_PER_DAY);
            let (y, m, _) = civil_from_days(day);
            days_from_civil(y, m, 1) * MS_PER_DAY
        }
        b'y' => {
            let day = ms.div_euclid(MS_PER_DAY);
            let (y, _, _) = civil_from_days(day);
            days_from_civil(y, 1, 1) * MS_PER_DAY
        }
        _ => return None,
    };
    if !round_up {
        return Some(floor);
    }
    let next = apply_date_math_offset(floor, 1, unit)?;
    next.checked_sub(1)
}

impl<'de> QueryParser<'de> {
    fn parse_i32_value(&mut self, what: &str) -> QuorixResult<i32> {
        let Some(b) = self.skip_ws() else {
            return Err(self.error(format!("expected integer for [{what}]")));
        };
        if !(b.is_ascii_digit() || b == b'-') {
            return Err(self.error_at_prev(format!("expected integer for [{what}]")));
        }
        let raw = self.read_number_raw(b)?;
        raw.parse::<i32>()
            .map_err(|_| self.error_at_prev(format!("invalid integer [{raw}] for [{what}]")))
    }

    fn parse_intervals(&mut self, depth: usize) -> QuorixResult<Query> {
        self.expect_single_field_object("intervals", |this, field| {
            let mut rule: Option<IntervalRule> = None;
            let mut boost = 1.0_f32;
            this.for_each_object_field(|p, key| match key {
                "match" | "prefix" | "wildcard" | "fuzzy" | "regexp" | "all_of" | "any_of" => {
                    if rule.is_some() {
                        return Err(p.error(format!(
                            "[intervals] field [{field}] must contain exactly one rule, found duplicate [{key}]"
                        )));
                    }
                    rule = Some(p.parse_interval_rule_body(key, depth + 1)?);
                    Ok(())
                }
                "boost" => {
                    boost = p.parse_boost_value()?;
                    Ok(())
                }
                "_name" => {
                    let _ = p.read_string()?;
                    Ok(())
                }
                other => Err(p.error(format!(
                    "[intervals] does not support rule or parameter [{other}]"
                ))),
            })?;
            let rule = rule.ok_or_else(|| {
                this.error_at_prev(format!(
                    "[intervals] field [{field}] requires one rule (match, prefix, wildcard, fuzzy, all_of, or any_of)"
                ))
            })?;
            Ok(Query::Intervals(IntervalsQuery { field, rule, boost }))
        })
    }

    fn parse_interval_rule_object(&mut self, depth: usize) -> QuorixResult<IntervalRule> {
        self.check_depth(depth)?;
        let mut rule: Option<IntervalRule> = None;
        self.for_each_object_field(|p, key| {
            if rule.is_some() {
                return Err(p.error(format!(
                    "[intervals] nested rule object must contain exactly one rule, found [{key}]"
                )));
            }
            rule = Some(p.parse_interval_rule_body(key, depth + 1)?);
            Ok(())
        })?;
        rule.ok_or_else(|| self.error_at_prev("[intervals] nested rule object must not be empty"))
    }

    fn parse_interval_rule_body(&mut self, kind: &str, depth: usize) -> QuorixResult<IntervalRule> {
        self.check_depth(depth)?;
        match kind {
            "match" => self.parse_interval_match(depth),
            "prefix" => self.parse_interval_prefix(),
            "wildcard" => self.parse_interval_wildcard(),
            "fuzzy" => self.parse_interval_fuzzy(),
            "regexp" => self.parse_interval_regexp(),
            "all_of" => self.parse_interval_all_of(depth),
            "any_of" => self.parse_interval_any_of(depth),
            other => Err(self.error(format!("[intervals] unsupported rule [{other}]"))),
        }
    }

    fn parse_interval_match(&mut self, depth: usize) -> QuorixResult<IntervalRule> {
        if self.peek_ws() == Some(b'{') {
            let mut query: Option<String> = None;
            let mut max_gaps = -1_i32;
            let mut ordered: Option<bool> = None;
            let mut mode: Option<String> = None;
            let mut analyzer: Option<String> = None;
            let mut use_field: Option<String> = None;
            let mut filter: Option<Box<IntervalFilter>> = None;

            self.for_each_object_field(|p, key| match key {
                "mode" => {
                    mode = Some(p.read_string()?);
                    Ok(())
                }
                "query" => {
                    query = Some(p.parse_string_or_scalar_as_string()?);
                    Ok(())
                }
                "max_gaps" => {
                    max_gaps = p.parse_i32_value("max_gaps")?;
                    Ok(())
                }
                "ordered" => {
                    ordered = Some(p.parse_bool_value()?);
                    Ok(())
                }
                "analyzer" => {
                    analyzer = Some(p.read_string()?);
                    Ok(())
                }
                "use_field" => {
                    use_field = Some(p.read_string()?);
                    Ok(())
                }
                "filter" => {
                    filter = Some(Box::new(p.parse_interval_filter(depth + 1)?));
                    Ok(())
                }
                other => Err(p.error(format!(
                    "[intervals.match] does not support parameter [{other}]"
                ))),
            })?;

            let query = query.ok_or_else(|| {
                self.error_at_prev("[intervals.match] requires [query] parameter")
            })?;
            let (ordered, no_overlap) = self.resolve_interval_mode(ordered, mode.as_deref())?;
            Ok(IntervalRule::Match(IntervalMatchRule {
                query,
                max_gaps,
                ordered,
                no_overlap,
                analyzer,
                use_field,
                filter,
            }))
        } else {
            let query = self.parse_string_or_scalar_as_string()?;
            Ok(IntervalRule::Match(IntervalMatchRule::new(query)))
        }
    }

    fn parse_interval_prefix(&mut self) -> QuorixResult<IntervalRule> {
        if self.peek_ws() == Some(b'{') {
            let mut prefix: Option<String> = None;
            let mut analyzer: Option<String> = None;
            let mut use_field: Option<String> = None;

            self.for_each_object_field(|p, key| match key {
                "prefix" => {
                    prefix = Some(p.parse_string_or_scalar_as_string()?);
                    Ok(())
                }
                "analyzer" => {
                    analyzer = Some(p.read_string()?);
                    Ok(())
                }
                "use_field" => {
                    use_field = Some(p.read_string()?);
                    Ok(())
                }
                other => Err(p.error(format!(
                    "[intervals.prefix] does not support parameter [{other}]"
                ))),
            })?;

            let prefix = prefix.ok_or_else(|| {
                self.error_at_prev("[intervals.prefix] requires [prefix] parameter")
            })?;
            Ok(IntervalRule::Prefix(IntervalPrefixRule {
                prefix,
                analyzer,
                use_field,
            }))
        } else {
            let prefix = self.parse_string_or_scalar_as_string()?;
            Ok(IntervalRule::Prefix(IntervalPrefixRule {
                prefix,
                analyzer: None,
                use_field: None,
            }))
        }
    }

    fn parse_interval_wildcard(&mut self) -> QuorixResult<IntervalRule> {
        if self.peek_ws() == Some(b'{') {
            let mut pattern: Option<String> = None;
            let mut analyzer: Option<String> = None;
            let mut use_field: Option<String> = None;

            self.for_each_object_field(|p, key| match key {
                "pattern" => {
                    pattern = Some(p.parse_string_or_scalar_as_string()?);
                    Ok(())
                }
                "analyzer" => {
                    analyzer = Some(p.read_string()?);
                    Ok(())
                }
                "use_field" => {
                    use_field = Some(p.read_string()?);
                    Ok(())
                }
                other => Err(p.error(format!(
                    "[intervals.wildcard] does not support parameter [{other}]"
                ))),
            })?;

            let pattern = pattern.ok_or_else(|| {
                self.error_at_prev("[intervals.wildcard] requires [pattern] parameter")
            })?;
            Ok(IntervalRule::Wildcard(IntervalWildcardRule {
                pattern,
                analyzer,
                use_field,
            }))
        } else {
            let pattern = self.parse_string_or_scalar_as_string()?;
            Ok(IntervalRule::Wildcard(IntervalWildcardRule {
                pattern,
                analyzer: None,
                use_field: None,
            }))
        }
    }

    fn parse_interval_fuzzy(&mut self) -> QuorixResult<IntervalRule> {
        if self.peek_ws() == Some(b'{') {
            let mut term: Option<String> = None;
            let mut prefix_length = 0_usize;
            let mut transpositions = true;
            let mut fuzziness = Fuzziness::default();
            let mut analyzer: Option<String> = None;
            let mut use_field: Option<String> = None;

            self.for_each_object_field(|p, key| match key {
                "term" => {
                    term = Some(p.parse_string_or_scalar_as_string()?);
                    Ok(())
                }
                "prefix_length" => {
                    prefix_length = p.parse_usize_value("prefix_length")?;
                    Ok(())
                }
                "transpositions" => {
                    transpositions = p.parse_bool_value()?;
                    Ok(())
                }
                "fuzziness" => {
                    fuzziness = p.parse_fuzziness_value()?;
                    Ok(())
                }
                "analyzer" => {
                    analyzer = Some(p.read_string()?);
                    Ok(())
                }
                "use_field" => {
                    use_field = Some(p.read_string()?);
                    Ok(())
                }
                other => Err(p.error(format!(
                    "[intervals.fuzzy] does not support parameter [{other}]"
                ))),
            })?;

            let term = term
                .ok_or_else(|| self.error_at_prev("[intervals.fuzzy] requires [term] parameter"))?;
            Ok(IntervalRule::Fuzzy(IntervalFuzzyRule {
                term,
                prefix_length,
                transpositions,
                fuzziness,
                analyzer,
                use_field,
            }))
        } else {
            let term = self.parse_string_or_scalar_as_string()?;
            Ok(IntervalRule::Fuzzy(IntervalFuzzyRule::new(term)))
        }
    }

    fn parse_interval_rule_array(&mut self, depth: usize) -> QuorixResult<Vec<IntervalRule>> {
        self.expect_byte(b'[', "`[`")?;
        let mut items = Vec::new();
        let mut first = true;
        loop {
            match self.peek_ws() {
                Some(b']') => {
                    self.parser.read.eat(1);
                    break;
                }
                Some(_) => {
                    if !first {
                        self.expect_byte(b',', "`,`")?;
                    }
                    first = false;
                    items.push(self.parse_interval_rule_object(depth + 1)?);
                }
                None => return Err(self.error("unexpected EOF in [intervals] array")),
            }
        }
        Ok(items)
    }

    fn parse_interval_all_of(&mut self, depth: usize) -> QuorixResult<IntervalRule> {
        let mut intervals: Option<Vec<IntervalRule>> = None;
        let mut max_gaps = -1_i32;
        let mut ordered: Option<bool> = None;
        let mut mode: Option<String> = None;
        let mut filter: Option<Box<IntervalFilter>> = None;

        self.for_each_object_field(|p, key| match key {
            "intervals" => {
                intervals = Some(p.parse_interval_rule_array(depth + 1)?);
                Ok(())
            }
            "max_gaps" => {
                max_gaps = p.parse_i32_value("max_gaps")?;
                Ok(())
            }
            "mode" => {
                mode = Some(p.read_string()?);
                Ok(())
            }
            "ordered" => {
                ordered = Some(p.parse_bool_value()?);
                Ok(())
            }
            "filter" => {
                filter = Some(Box::new(p.parse_interval_filter(depth + 1)?));
                Ok(())
            }
            other => Err(p.error(format!(
                "[intervals.all_of] does not support parameter [{other}]"
            ))),
        })?;

        let intervals = intervals
            .ok_or_else(|| self.error_at_prev("[intervals.all_of] requires [intervals] array"))?;
        let (ordered, no_overlap) = self.resolve_interval_mode(ordered, mode.as_deref())?;
        Ok(IntervalRule::AllOf(IntervalAllOfRule {
            intervals,
            max_gaps,
            ordered,
            no_overlap,
            filter,
        }))
    }

    /// `ordered` (deprecated) wins over `mode`; the default is `unordered`.
    fn resolve_interval_mode(
        &self,
        ordered: Option<bool>,
        mode: Option<&str>,
    ) -> QuorixResult<(bool, bool)> {
        if let Some(o) = ordered {
            return Ok((o, false));
        }
        match mode {
            None => Ok((false, false)),
            Some(m) if m.eq_ignore_ascii_case("ordered") => Ok((true, false)),
            Some(m) if m.eq_ignore_ascii_case("unordered") => Ok((false, false)),
            Some(m) if m.eq_ignore_ascii_case("unordered_no_overlap") => Ok((false, true)),
            Some(m) => Err(self.error_at_prev(format!("no mode can be parsed from ordinal {m}"))),
        }
    }

    fn parse_interval_regexp(&mut self) -> QuorixResult<IntervalRule> {
        let mut pattern: Option<String> = None;
        let mut flags = RegexpFlags::ALL;
        let mut case_insensitive = false;
        let mut use_field: Option<String> = None;
        let mut max_expansions: Option<usize> = None;
        self.for_each_object_field(|p, key| match key {
            "pattern" => {
                pattern = Some(p.parse_string_or_scalar_as_string()?);
                Ok(())
            }
            "flags" => {
                let s = p.read_string()?;
                flags = RegexpFlags::parse(&s).ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("invalid [regexp] flags [{s}]"),
                })?;
                Ok(())
            }
            "case_insensitive" => {
                case_insensitive = p.parse_bool_value()?;
                Ok(())
            }
            "use_field" => {
                use_field = Some(p.read_string()?);
                Ok(())
            }
            "max_expansions" => {
                let n = p.parse_i32_value("max_expansions")?;
                max_expansions = usize::try_from(n).ok().filter(|n| *n > 0);
                Ok(())
            }
            other => Err(p.error(format!(
                "[intervals.regexp] does not support parameter [{other}]"
            ))),
        })?;
        let pattern = pattern
            .ok_or_else(|| self.error_at_prev("[intervals.regexp] requires [pattern] parameter"))?;
        Ok(IntervalRule::Regexp(IntervalRegexpRule {
            pattern,
            flags,
            case_insensitive,
            use_field,
            max_expansions,
        }))
    }

    fn parse_interval_any_of(&mut self, depth: usize) -> QuorixResult<IntervalRule> {
        let mut intervals: Option<Vec<IntervalRule>> = None;
        let mut filter: Option<Box<IntervalFilter>> = None;

        self.for_each_object_field(|p, key| match key {
            "intervals" => {
                intervals = Some(p.parse_interval_rule_array(depth + 1)?);
                Ok(())
            }
            "filter" => {
                filter = Some(Box::new(p.parse_interval_filter(depth + 1)?));
                Ok(())
            }
            other => Err(p.error(format!(
                "[intervals.any_of] does not support parameter [{other}]"
            ))),
        })?;

        let intervals = intervals
            .ok_or_else(|| self.error_at_prev("[intervals.any_of] requires [intervals] array"))?;
        Ok(IntervalRule::AnyOf(IntervalAnyOfRule { intervals, filter }))
    }

    fn parse_interval_filter(&mut self, depth: usize) -> QuorixResult<IntervalFilter> {
        self.check_depth(depth)?;
        let mut filter: Option<IntervalFilter> = None;

        self.for_each_object_field(|p, key| {
            if filter.is_some() {
                return Err(p.error(format!(
                    "[intervals.filter] must contain exactly one relation, found [{key}]"
                )));
            }
            if key == "script" {
                filter = Some(IntervalFilter::Script(p.parse_script_spec()?));
                return Ok(());
            }
            let inner = p.parse_interval_rule_object(depth + 1)?;
            filter = Some(match key {
                "after" => IntervalFilter::After(inner),
                "before" => IntervalFilter::Before(inner),
                "contained_by" => IntervalFilter::ContainedBy(inner),
                "containing" => IntervalFilter::Containing(inner),
                "not_contained_by" => IntervalFilter::NotContainedBy(inner),
                "not_containing" => IntervalFilter::NotContaining(inner),
                "overlapping" => IntervalFilter::Overlapping(inner),
                "not_overlapping" => IntervalFilter::NotOverlapping(inner),
                other => {
                    return Err(p.error(format!(
                        "[intervals.filter] does not support relation [{other}]"
                    )));
                }
            });
            Ok(())
        })?;

        filter.ok_or_else(|| self.error_at_prev("[intervals.filter] must not be empty"))
    }
}

impl<'de> QueryParser<'de> {
    fn parse_span_u32(&mut self, what: &str) -> QuorixResult<u32> {
        let v = self.parse_usize_value(what)?;
        u32::try_from(v).map_err(|_| self.error_at_prev(format!("[{what}] [{v}] is too large")))
    }

    /// Parses the body of a top-level `span_*` query and validates field consistency.
    fn parse_span_root(&mut self, kind: &str, depth: usize) -> QuorixResult<Query> {
        let node = self.parse_span_body(kind, depth)?;
        node.validate()?;
        Ok(Query::Span(node))
    }

    /// Parses a nested span object `{ "<span_type>": { ... } }`.
    fn parse_span_object(&mut self, depth: usize, what: &str) -> QuorixResult<SpanQuery> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', &format!("span query object `{{` for [{what}]"))?;
        if self.peek_ws() == Some(b'}') {
            self.parser.read.eat(1);
            return Err(self.error_at_prev(format!("[{what}] span query must not be empty")));
        }
        let kind = self.read_string()?;
        self.expect_colon()?;
        let node = self.parse_span_body(&kind, depth + 1)?;
        match self.skip_ws() {
            Some(b'}') => Ok(node),
            Some(_) => Err(self.error_at_prev(format!(
                "[{what}] span query must contain exactly one span clause"
            ))),
            None => Err(self.error("unexpected EOF while closing span query object")),
        }
    }

    fn parse_span_clauses(&mut self, depth: usize, what: &str) -> QuorixResult<Vec<SpanQuery>> {
        self.expect_byte(b'[', &format!("array of span clauses in [{what}]"))?;
        let mut out = Vec::new();
        let mut first = true;
        loop {
            match self.peek_ws() {
                Some(b']') => {
                    self.parser.read.eat(1);
                    return Ok(out);
                }
                Some(b',') if !first => {
                    self.parser.read.eat(1);
                }
                Some(b'{') if first => {}
                _ => {
                    return Err(self.error(format!(
                        "expected span query object or `]` in [{what}] clauses"
                    )));
                }
            }
            first = false;
            let node = self.parse_span_object(depth, what)?;
            self.check_no_span_boost(what, "clauses", &node)?;
            out.push(node);
        }
    }

    /// Rejects non-default boost on nested span clauses, matching OpenSearch `SpanQueryBuilder`.
    fn check_no_span_boost(
        &self,
        query_name: &str,
        field_name: &str,
        clause: &SpanQuery,
    ) -> QuorixResult<()> {
        let boost = clause.boost();
        if boost != 1.0 {
            return Err(self.error_at_prev(format!(
                "{query_name} [{field_name}] as a nested span clause can't have non-default boost value [{boost:?}]"
            )));
        }
        Ok(())
    }

    fn parse_span_body(&mut self, kind: &str, depth: usize) -> QuorixResult<SpanQuery> {
        self.check_depth(depth)?;
        match kind {
            "span_term" => self.parse_span_term(),
            "span_near" => self.parse_span_near(depth),
            "span_or" => self.parse_span_or(depth),
            "span_not" => self.parse_span_not(depth),
            "span_first" => self.parse_span_first(depth),
            "span_multi" => self.parse_span_multi(depth),
            "span_containing" => self.parse_span_containing_within(depth, true),
            "span_within" => self.parse_span_containing_within(depth, false),
            "span_field_masking" | "field_masking_span" => self.parse_span_field_masking(depth),
            other => Err(self.error(format!("unknown span query [{other}]"))),
        }
    }

    fn parse_span_term(&mut self) -> QuorixResult<SpanQuery> {
        self.expect_single_field_object("span_term", |this, field| {
            if this.peek_ws() == Some(b'{') {
                let mut value: Option<String> = None;
                let mut boost = 1.0_f32;
                this.for_each_object_field(|p, key| match key {
                    "value" | "term" => {
                        value = Some(p.parse_string_or_scalar_as_string()?);
                        Ok(())
                    }
                    "boost" => {
                        boost = p.parse_boost_value()?;
                        Ok(())
                    }
                    "_name" => {
                        let _ = p.read_string()?;
                        Ok(())
                    }
                    other => Err(p.error(format!(
                        "[span_term] query does not support parameter [{other}]"
                    ))),
                })?;
                let value = value.ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "[span_term] query requires [value] parameter".to_owned(),
                })?;
                Ok(SpanQuery::Term(SpanTermQuery {
                    field,
                    value,
                    boost,
                }))
            } else {
                let value = this.parse_string_or_scalar_as_string()?;
                Ok(SpanQuery::Term(SpanTermQuery {
                    field,
                    value,
                    boost: 1.0,
                }))
            }
        })
    }

    fn parse_span_near(&mut self, depth: usize) -> QuorixResult<SpanQuery> {
        let mut clauses: Option<Vec<SpanQuery>> = None;
        let mut slop: Option<u32> = None;
        let mut in_order = true;
        let mut boost = 1.0_f32;
        self.for_each_object_field(|p, key| match key {
            "clauses" => {
                clauses = Some(p.parse_span_clauses(depth + 1, "span_near")?);
                Ok(())
            }
            "slop" => {
                slop = Some(p.parse_span_u32("slop")?);
                Ok(())
            }
            "in_order" => {
                in_order = p.parse_bool_value()?;
                Ok(())
            }
            "collect_payloads" => {
                let _ = p.parse_bool_value()?;
                Ok(())
            }
            "boost" => {
                boost = p.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = p.read_string()?;
                Ok(())
            }
            other => Err(p.error(format!(
                "[span_near] query does not support parameter [{other}]"
            ))),
        })?;
        let clauses = clauses
            .filter(|c| !c.is_empty())
            .ok_or_else(|| self.error_at_prev("span_near must include [clauses]"))?;
        let slop = slop.unwrap_or(0);
        Ok(SpanQuery::Near(SpanNearQuery {
            clauses,
            slop,
            in_order,
            boost,
        }))
    }

    fn parse_span_or(&mut self, depth: usize) -> QuorixResult<SpanQuery> {
        let mut clauses: Option<Vec<SpanQuery>> = None;
        let mut boost = 1.0_f32;
        self.for_each_object_field(|p, key| match key {
            "clauses" => {
                clauses = Some(p.parse_span_clauses(depth + 1, "span_or")?);
                Ok(())
            }
            "boost" => {
                boost = p.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = p.read_string()?;
                Ok(())
            }
            other => Err(p.error(format!(
                "[span_or] query does not support parameter [{other}]"
            ))),
        })?;
        let clauses = clauses
            .filter(|c| !c.is_empty())
            .ok_or_else(|| self.error_at_prev("span_or must include [clauses]"))?;
        Ok(SpanQuery::Or(SpanOrQuery { clauses, boost }))
    }

    fn parse_span_not(&mut self, depth: usize) -> QuorixResult<SpanQuery> {
        let mut include: Option<SpanQuery> = None;
        let mut exclude: Option<SpanQuery> = None;
        let mut dist: Option<u32> = None;
        let mut pre: Option<u32> = None;
        let mut post: Option<u32> = None;
        let mut boost = 1.0_f32;
        self.for_each_object_field(|p, key| match key {
            "include" => {
                let node = p.parse_span_object(depth + 1, "span_not.include")?;
                p.check_no_span_boost("span_not", "include", &node)?;
                include = Some(node);
                Ok(())
            }
            "exclude" => {
                let node = p.parse_span_object(depth + 1, "span_not.exclude")?;
                p.check_no_span_boost("span_not", "exclude", &node)?;
                exclude = Some(node);
                Ok(())
            }
            "dist" => {
                dist = Some(p.parse_span_u32("dist")?);
                Ok(())
            }
            "pre" => {
                pre = Some(p.parse_span_u32("pre")?);
                Ok(())
            }
            "post" => {
                post = Some(p.parse_span_u32("post")?);
                Ok(())
            }
            "boost" => {
                boost = p.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = p.read_string()?;
                Ok(())
            }
            other => Err(p.error(format!(
                "[span_not] query does not support parameter [{other}]"
            ))),
        })?;
        let include =
            include.ok_or_else(|| self.error_at_prev("span_not must have [include] span"))?;
        let exclude =
            exclude.ok_or_else(|| self.error_at_prev("span_not must have [exclude] span"))?;
        if dist.is_some() && (pre.is_some() || post.is_some()) {
            return Err(QuorixError::IllegalArgument {
                reason: "span_not can either use [dist] or [pre] & [post] (or none)".to_owned(),
            });
        }
        let (pre, post) = match dist {
            Some(d) => (d, d),
            None => (pre.unwrap_or(0), post.unwrap_or(0)),
        };
        Ok(SpanQuery::Not(SpanNotQuery {
            include: Box::new(include),
            exclude: Box::new(exclude),
            pre,
            post,
            boost,
        }))
    }

    fn parse_span_first(&mut self, depth: usize) -> QuorixResult<SpanQuery> {
        let mut inner: Option<SpanQuery> = None;
        let mut end: Option<u32> = None;
        let mut boost = 1.0_f32;
        self.for_each_object_field(|p, key| match key {
            "match" => {
                let node = p.parse_span_object(depth + 1, "span_first")?;
                p.check_no_span_boost("span_first", "match", &node)?;
                inner = Some(node);
                Ok(())
            }
            "end" => {
                end = Some(p.parse_span_u32("end")?);
                Ok(())
            }
            "boost" => {
                boost = p.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = p.read_string()?;
                Ok(())
            }
            other => Err(p.error(format!(
                "[span_first] query does not support parameter [{other}]"
            ))),
        })?;
        let inner = inner.ok_or_else(|| self.error_at_prev("span_first must have [match] span"))?;
        let end = end.ok_or_else(|| self.error_at_prev("span_first must have [end] set"))?;
        Ok(SpanQuery::First(SpanFirstQuery {
            inner: Box::new(inner),
            end,
            boost,
        }))
    }

    fn parse_span_multi(&mut self, depth: usize) -> QuorixResult<SpanQuery> {
        let mut inner: Option<Query> = None;
        let mut boost = 1.0_f32;
        self.for_each_object_field(|p, key| match key {
            "match" => {
                let q = p.parse_query_object(depth + 1)?;
                if !matches!(
                    q,
                    Query::Prefix(_) | Query::Wildcard(_) | Query::Regexp(_) | Query::Fuzzy(_)
                ) {
                    return Err(QuorixError::IllegalArgument {
                        reason: "[span_multi] [match] must be a [prefix], [wildcard], [regexp], or [fuzzy] query"
                            .to_owned(),
                    });
                }
                inner = Some(q);
                Ok(())
            }
            "boost" => {
                boost = p.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = p.read_string()?;
                Ok(())
            }
            other => Err(p.error(format!(
                "[span_multi] query does not support parameter [{other}]"
            ))),
        })?;
        let inner =
            inner.ok_or_else(|| self.error_at_prev("span_multi must have [match] query"))?;
        Ok(SpanQuery::Multi(SpanMultiQuery {
            inner: Box::new(inner),
            boost,
        }))
    }

    fn parse_span_containing_within(
        &mut self,
        depth: usize,
        containing: bool,
    ) -> QuorixResult<SpanQuery> {
        let name = if containing {
            "span_containing"
        } else {
            "span_within"
        };
        let mut little: Option<SpanQuery> = None;
        let mut big: Option<SpanQuery> = None;
        let mut boost = 1.0_f32;
        self.for_each_object_field(|p, key| match key {
            "little" => {
                let node = p.parse_span_object(depth + 1, name)?;
                p.check_no_span_boost(name, "little", &node)?;
                little = Some(node);
                Ok(())
            }
            "big" => {
                let node = p.parse_span_object(depth + 1, name)?;
                p.check_no_span_boost(name, "big", &node)?;
                big = Some(node);
                Ok(())
            }
            "boost" => {
                boost = p.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = p.read_string()?;
                Ok(())
            }
            other => Err(p.error(format!(
                "[{name}] query does not support parameter [{other}]"
            ))),
        })?;
        let little = Box::new(
            little.ok_or_else(|| self.error_at_prev(format!("{name} must include [little]")))?,
        );
        let big =
            Box::new(big.ok_or_else(|| self.error_at_prev(format!("{name} must include [big]")))?);
        Ok(if containing {
            SpanQuery::Containing(SpanContainingQuery { little, big, boost })
        } else {
            SpanQuery::Within(SpanWithinQuery { little, big, boost })
        })
    }

    fn parse_span_field_masking(&mut self, depth: usize) -> QuorixResult<SpanQuery> {
        let mut inner: Option<SpanQuery> = None;
        let mut field: Option<String> = None;
        let mut boost = 1.0_f32;
        self.for_each_object_field(|p, key| match key {
            "query" => {
                let node = p.parse_span_object(depth + 1, "span_field_masking")?;
                p.check_no_span_boost("span_field_masking", "query", &node)?;
                inner = Some(node);
                Ok(())
            }
            "field" => {
                field = Some(p.read_string()?);
                Ok(())
            }
            "boost" => {
                boost = p.parse_boost_value()?;
                Ok(())
            }
            "_name" => {
                let _ = p.read_string()?;
                Ok(())
            }
            other => Err(p.error(format!(
                "[span_field_masking] query does not support parameter [{other}]"
            ))),
        })?;
        let inner =
            inner.ok_or_else(|| self.error_at_prev("span_field_masking must have [query] span"))?;
        let field =
            field.ok_or_else(|| self.error_at_prev("span_field_masking must have [field] set"))?;
        Ok(SpanQuery::FieldMasking(SpanFieldMaskingQuery {
            inner: Box::new(inner),
            field,
            boost,
        }))
    }
}

#[inline]
fn sonic_err_at(input: &[u8], err: &sonic_rs::Error) -> QuorixError {
    let (line, col) = line_col_at(input, err.offset());
    QuorixError::Parsing {
        reason: err.to_string(),
        line: Some(line),
        col: Some(col),
        caused_by: None,
    }
}

/// Extracts the `_name` of a top-level query object slice without allocating a JSON DOM.
///
/// Only checks the query's own object (depth 2) and, for single-field wrappers like `term` or
/// `range`, the field options object (depth 3), so a nested sub-query's `_name` is ignored.
fn extract_filter_query_name(slice: &[u8]) -> Option<String> {
    fn skip_ws(bytes: &[u8], i: &mut usize) {
        while *i < bytes.len() && matches!(bytes[*i], b' ' | b'\t' | b'\r' | b'\n') {
            *i += 1;
        }
    }
    fn read_json_string(bytes: &[u8], i: &mut usize) -> Option<String> {
        skip_ws(bytes, i);
        if bytes.get(*i) != Some(&b'"') {
            return None;
        }
        let start = *i;
        *i += 1;
        while *i < bytes.len() {
            match bytes[*i] {
                b'\\' => *i += 2,
                b'"' => {
                    *i += 1;
                    return sonic_rs::from_slice(&bytes[start..*i]).ok();
                }
                _ => *i += 1,
            }
        }
        None
    }
    fn skip_value(bytes: &[u8], i: &mut usize) -> Option<()> {
        skip_ws(bytes, i);
        match *bytes.get(*i)? {
            b'"' => {
                *i += 1;
                while *i < bytes.len() {
                    match bytes[*i] {
                        b'\\' => *i += 2,
                        b'"' => {
                            *i += 1;
                            return Some(());
                        }
                        _ => *i += 1,
                    }
                }
                None
            }
            b'{' | b'[' => {
                let mut depth = 0usize;
                let mut in_str = false;
                while *i < bytes.len() {
                    let b = bytes[*i];
                    *i += 1;
                    if in_str {
                        if b == b'\\' {
                            *i += 1;
                        } else if b == b'"' {
                            in_str = false;
                        }
                        continue;
                    }
                    match b {
                        b'"' => in_str = true,
                        b'{' | b'[' => depth += 1,
                        b'}' | b']' => {
                            depth = depth.checked_sub(1)?;
                            if depth == 0 {
                                return Some(());
                            }
                        }
                        _ => {}
                    }
                }
                None
            }
            _ => {
                while *i < bytes.len()
                    && !matches!(bytes[*i], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n')
                {
                    *i += 1;
                }
                Some(())
            }
        }
    }
    fn scan_object_for_name(bytes: &[u8], i: &mut usize, check_child_obj: bool) -> Option<String> {
        skip_ws(bytes, i);
        if bytes.get(*i) != Some(&b'{') {
            return None;
        }
        *i += 1;
        let mut found = None;
        loop {
            skip_ws(bytes, i);
            match bytes.get(*i) {
                Some(b'}') => {
                    *i += 1;
                    return found;
                }
                Some(b',') => {
                    *i += 1;
                    continue;
                }
                Some(b'"') => {}
                _ => return found,
            }
            let key = read_json_string(bytes, i)?;
            skip_ws(bytes, i);
            if bytes.get(*i) != Some(&b':') {
                return found;
            }
            *i += 1;
            skip_ws(bytes, i);
            if key == "_name" && found.is_none() {
                found = read_json_string(bytes, i);
            } else if check_child_obj && bytes.get(*i) == Some(&b'{') && found.is_none() {
                found = scan_object_for_name(bytes, i, false);
            } else {
                skip_value(bytes, i)?;
            }
        }
    }
    let mut i = 0;
    skip_ws(slice, &mut i);
    if slice.get(i) != Some(&b'{') {
        return None;
    }
    i += 1;
    let query_name = read_json_string(slice, &mut i)?;
    skip_ws(slice, &mut i);
    if slice.get(i) != Some(&b':') {
        return None;
    }
    i += 1;
    let single_field = matches!(
        query_name.as_str(),
        "term"
            | "terms"
            | "range"
            | "match"
            | "match_phrase"
            | "match_phrase_prefix"
            | "match_bool_prefix"
            | "prefix"
            | "wildcard"
            | "regexp"
            | "fuzzy"
            | "geo_bounding_box"
            | "geo_distance"
            | "geo_polygon"
            | "geo_shape"
            | "shape"
            | "xy_shape"
            | "span_term"
            | "terms_set"
    );
    scan_object_for_name(slice, &mut i, single_field)
}

#[inline]
fn line_col_at(input: &[u8], offset: usize) -> (u32, u32) {
    let end = offset.min(input.len());
    let mut line = 1u32;
    let mut col = 1u32;
    for &b in &input[..end] {
        if b == b'\n' {
            line = line.saturating_add(1);
            col = 1;
        } else {
            col = col.saturating_add(1);
        }
    }
    (line, col)
}

#[cold]
#[inline(never)]
fn parsing_error(input: &[u8], offset: usize, reason: impl Into<String>) -> QuorixError {
    let (line, col) = line_col_at(input, offset);
    QuorixError::Parsing {
        reason: reason.into(),
        line: Some(line),
        col: Some(col),
        caused_by: None,
    }
}

#[cold]
#[inline(never)]
fn parsing_error_no_pos(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

enum OwnedPointValue {
    Null,
    Bool(bool),
    Number(f64),
    Text(String),
    Array(Vec<Self>),
    Object(Vec<(String, Self)>),
}

impl OwnedPointValue {
    fn as_point_value(&self) -> quorix_index::mapping::geo_point::PointValue<'_> {
        use quorix_index::mapping::geo_point::PointValue;
        match self {
            Self::Null => PointValue::Null,
            Self::Bool(b) => PointValue::Bool(*b),
            Self::Number(n) => PointValue::Number(*n),
            Self::Text(s) => PointValue::Text(s),
            Self::Array(items) => {
                PointValue::Array(items.iter().map(Self::as_point_value).collect())
            }
            Self::Object(entries) => PointValue::Object(
                entries
                    .iter()
                    .map(|(k, v)| (k.as_str(), v.as_point_value()))
                    .collect(),
            ),
        }
    }
}

impl<'de> QueryParser<'de> {
    fn capture_raw_json_str(&mut self, depth: usize) -> QuorixResult<&'de str> {
        let _ = self.peek_ws();
        let start = self.parser.offset();
        self.skip_json_value(depth)?;
        let end = self.parser.offset();
        std::str::from_utf8(&self.input[start..end])
            .map_err(|_| self.error("non-UTF-8 bytes in shape JSON"))
    }

    fn read_point_buf(&mut self, depth: usize) -> QuorixResult<OwnedPointValue> {
        self.check_depth(depth)?;
        match self.skip_ws() {
            Some(b'{') => {
                let mut entries = Vec::new();
                let mut first = true;
                loop {
                    match self.peek_ws() {
                        Some(b'}') => {
                            self.parser.read.eat(1);
                            break;
                        }
                        Some(b',') if !first => {
                            self.parser.read.eat(1);
                        }
                        Some(b'"') if first => {}
                        _ => return Err(self.error("expected object key or `}`")),
                    }
                    first = false;
                    let key = self.read_string()?;
                    self.expect_colon()?;
                    let value = self.read_point_buf(depth + 1)?;
                    entries.push((key, value));
                }
                Ok(OwnedPointValue::Object(entries))
            }
            Some(b'[') => {
                let mut items = Vec::new();
                let mut first = true;
                loop {
                    match self.peek_ws() {
                        Some(b']') => {
                            self.parser.read.eat(1);
                            break;
                        }
                        Some(b',') if !first => {
                            self.parser.read.eat(1);
                        }
                        Some(_) if first => {}
                        _ => return Err(self.error("expected array element or `]`")),
                    }
                    first = false;
                    items.push(self.read_point_buf(depth + 1)?);
                }
                Ok(OwnedPointValue::Array(items))
            }
            Some(b'"') => Ok(OwnedPointValue::Text(self.read_string_after_quote()?)),
            Some(b'n') => {
                self.parse_literal_after_first(b"null")?;
                Ok(OwnedPointValue::Null)
            }
            Some(b't') => {
                self.parse_literal_after_first(b"true")?;
                Ok(OwnedPointValue::Bool(true))
            }
            Some(b'f') => {
                self.parse_literal_after_first(b"false")?;
                Ok(OwnedPointValue::Bool(false))
            }
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                let raw = self.read_number_raw(b)?;
                let n = raw
                    .parse::<f64>()
                    .map_err(|_| self.error_at_prev(format!("invalid JSON number [{raw}]")))?;
                Ok(OwnedPointValue::Number(n))
            }
            Some(_) => Err(self.error_at_prev("geo_point expected")),
            None => Err(self.error("unexpected EOF while parsing geo_point")),
        }
    }

    fn parse_geo_point_at(
        &mut self,
        depth: usize,
        corner: quorix_index::mapping::geo_point::EffectivePoint,
    ) -> QuorixResult<crate::geo::GeoPoint> {
        let buf = self.read_point_buf(depth)?;
        quorix_index::mapping::geo_point::one_point_at(
            &buf.as_point_value(),
            quorix_index::mapping::geo_point::PointRules::default(),
            corner,
        )
        .map(|(lat, lon)| crate::geo::GeoPoint::new(lat, lon))
        .map_err(|cause| QuorixError::ParseException {
            reason: cause.reason,
            caused_by: cause.caused_by,
        })
    }

    fn parse_geo_bounding_box(&mut self, depth: usize) -> QuorixResult<Query> {
        use quorix_index::mapping::geo_point::{EffectivePoint, is_valid_lat, is_valid_lon};
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting geo_bounding_box body")?;
        let mut field: Option<String> = None;
        let mut top = f64::NAN;
        let mut bottom = f64::NAN;
        let mut left = f64::NAN;
        let mut right = f64::NAN;
        let mut has_wkt = false;
        let mut wkt_box: Option<quorix_index::mapping::geo_point::BboxCorners> = None;
        let mut validation_method = crate::geo::GeoValidationMethod::Strict;
        let mut boost = 1.0_f32;
        let mut ignore_unmapped = false;
        let mut first = true;

        loop {
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                    break;
                }
                Some(b',') if !first => {
                    self.parser.read.eat(1);
                }
                Some(b'"') if first => {}
                _ => return Err(self.error("expected geo_bounding_box key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "validation_method" => {
                    let s = self.read_string()?;
                    validation_method = crate::geo::GeoValidationMethod::parse(&s)?;
                }
                "boost" => boost = self.parse_boost_value()?,
                "ignore_unmapped" => {
                    ignore_unmapped = self.parse_bool_literal("ignore_unmapped")?;
                }
                "_name" => {
                    let _ = self.read_string()?;
                }
                "type" => {
                    let s = self.read_string()?;
                    if !matches!(s.to_ascii_lowercase().as_str(), "memory" | "indexed") {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("no type can be parsed from ordinal {s}"),
                        });
                    }
                }
                other => {
                    if self.peek_ws() != Some(b'{') {
                        return Err(self.error(format!(
                            "failed to parse [geo_bounding_box] query. unexpected field [{other}]"
                        )));
                    }
                    if field.is_some() {
                        return Err(self.error(format!(
                            "geo_bounding_box supports only a single field, got [{other}]"
                        )));
                    }
                    field = Some(other.to_owned());
                    self.parser.read.eat(1);
                    let mut inner_first = true;
                    loop {
                        match self.peek_ws() {
                            Some(b'}') => {
                                self.parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !inner_first => {
                                self.parser.read.eat(1);
                            }
                            Some(b'"') if inner_first => {}
                            _ => return Err(self.error("expected box bound key or `}`")),
                        }
                        inner_first = false;
                        let bk = self.read_string()?;
                        self.expect_colon()?;
                        match bk.as_str() {
                            "top_left" => {
                                let p = self
                                    .parse_geo_point_at(depth + 2, EffectivePoint::TopLeft)
                                    .map_err(|e| QuorixError::ParseException {
                                        reason: format!(
                                            "failed to parse [geo_bounding_box] query. [{}]",
                                            e.formatted_reason()
                                        ),
                                        caused_by: None,
                                    })?;
                                top = p.lat;
                                left = p.lon;
                            }
                            "bottom_right" => {
                                let p = self
                                    .parse_geo_point_at(depth + 2, EffectivePoint::BottomRight)
                                    .map_err(|e| QuorixError::ParseException {
                                        reason: format!(
                                            "failed to parse [geo_bounding_box] query. [{}]",
                                            e.formatted_reason()
                                        ),
                                        caused_by: None,
                                    })?;
                                bottom = p.lat;
                                right = p.lon;
                            }
                            "top_right" => {
                                let p = self
                                    .parse_geo_point_at(depth + 2, EffectivePoint::TopRight)
                                    .map_err(|e| QuorixError::ParseException {
                                        reason: format!(
                                            "failed to parse [geo_bounding_box] query. [{}]",
                                            e.formatted_reason()
                                        ),
                                        caused_by: None,
                                    })?;
                                top = p.lat;
                                right = p.lon;
                            }
                            "bottom_left" => {
                                let p = self
                                    .parse_geo_point_at(depth + 2, EffectivePoint::BottomLeft)
                                    .map_err(|e| QuorixError::ParseException {
                                        reason: format!(
                                            "failed to parse [geo_bounding_box] query. [{}]",
                                            e.formatted_reason()
                                        ),
                                        caused_by: None,
                                    })?;
                                bottom = p.lat;
                                left = p.lon;
                            }
                            "top" => top = self.parse_f64_value("top")?,
                            "bottom" => bottom = self.parse_f64_value("bottom")?,
                            "left" => left = self.parse_f64_value("left")?,
                            "right" => right = self.parse_f64_value("right")?,
                            "wkt" => {
                                let wkt = self.read_string()?;
                                let parsed = quorix_index::mapping::geo_point::parse_wkt_bbox(&wkt)
                                    .map_err(|cause| QuorixError::ParseException {
                                        reason: format!(
                                            "failed to parse [geo_bounding_box] query. [{}]",
                                            cause.reason
                                        ),
                                        caused_by: None,
                                    })?;
                                has_wkt = true;
                                wkt_box = Some(parsed);
                            }
                            unexpected => {
                                return Err(QuorixError::ParseException {
                                    reason: format!(
                                        "failed to parse [geo_bounding_box] query. [failed to parse bounding box. unexpected field [{unexpected}]]"
                                    ),
                                    caused_by: None,
                                });
                            }
                        }
                    }
                }
            }
        }

        let field = field.ok_or_else(|| QuorixError::ParseException {
            reason: "failed to parse [geo_bounding_box] query. bounding box not provided"
                .to_owned(),
            caused_by: None,
        })?;
        let (mut tl, mut br) = if let Some(((t, l), (b, r))) = wkt_box {
            if has_wkt && (!top.is_nan() || !bottom.is_nan() || !left.is_nan() || !right.is_nan()) {
                return Err(QuorixError::ParseException {
                    reason: "failed to parse [geo_bounding_box] query. [failed to parse bounding box. Conflicting definition found using well-known text and explicit corners.]".to_owned(),
                    caused_by: None,
                });
            }
            (
                crate::geo::GeoPoint::new(t, l),
                crate::geo::GeoPoint::new(b, r),
            )
        } else {
            (
                crate::geo::GeoPoint::new(top, left),
                crate::geo::GeoPoint::new(bottom, right),
            )
        };
        let shown = quorix_painless::stdlib_math::java_double_to_string;
        for (name, val) in [
            ("top latitude", tl.lat),
            ("bottom latitude", br.lat),
            ("left longitude", tl.lon),
            ("right longitude", br.lon),
        ] {
            if val.is_nan() {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("{name} is invalid: {}", shown(val)),
                });
            }
        }
        if tl.lat < br.lat {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "top is below bottom corner: {} vs. {}",
                    shown(tl.lat),
                    shown(br.lat)
                ),
            });
        }
        let same = if tl.lat == br.lat {
            Some(("top", "bottom", tl.lat, br.lat))
        } else if tl.lat > br.lat && tl.lon == br.lon {
            Some(("left", "right", tl.lon, br.lon))
        } else {
            None
        };
        if let Some((a, b, x, y)) = same {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "{a} cannot be the same as {b}: {} == {}",
                    shown(x),
                    shown(y)
                ),
            });
        }
        if validation_method == crate::geo::GeoValidationMethod::Strict {
            for (name, val, is_lat) in [
                ("top latitude", tl.lat, true),
                ("bottom latitude", br.lat, true),
                ("left longitude", tl.lon, false),
                ("right longitude", br.lon, false),
            ] {
                let valid = if is_lat {
                    is_valid_lat(val)
                } else {
                    is_valid_lon(val)
                };
                if !valid {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("{name} is invalid: {}", shown(val)),
                    });
                }
            }
        }
        if validation_method == crate::geo::GeoValidationMethod::Coerce {
            let complete_lon = ((br.lon - tl.lon) % 360.0 == 0.0) && br.lon > tl.lon;
            let (t, l) = quorix_index::mapping::geo_point::normalize_point(
                tl.lat,
                tl.lon,
                true,
                !complete_lon,
            );
            let (b, r) = quorix_index::mapping::geo_point::normalize_point(
                br.lat,
                br.lon,
                true,
                !complete_lon,
            );
            tl = crate::geo::GeoPoint::new(t, if complete_lon { -180.0 } else { l });
            br = crate::geo::GeoPoint::new(b, if complete_lon { 180.0 } else { r });
        }
        Ok(Query::GeoBoundingBox(crate::geo::GeoBoundingBoxQuery {
            field,
            top_left: tl,
            bottom_right: br,
            validation_method,
            boost,
            ignore_unmapped,
        }))
    }

    fn parse_geo_distance(&mut self, depth: usize) -> QuorixResult<Query> {
        use quorix_index::mapping::geo_point::{EffectivePoint, is_valid_lat, is_valid_lon};
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting geo_distance body")?;
        let mut field: Option<String> = None;
        let mut point: Option<crate::geo::GeoPoint> = None;
        let mut dot_lat: Option<f64> = None;
        let mut dot_lon: Option<f64> = None;
        let mut distance_str: Option<String> = None;
        let mut distance_num: Option<f64> = None;
        let mut unit = crate::geo::GeoDistanceUnit::Meters;
        let mut distance_type = crate::geo::GeoDistanceType::Arc;
        let mut validation_method = crate::geo::GeoValidationMethod::Strict;
        let mut boost = 1.0_f32;
        let mut ignore_unmapped = false;
        let mut first = true;

        loop {
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                    break;
                }
                Some(b',') if !first => {
                    self.parser.read.eat(1);
                }
                Some(b'"') if first => {}
                _ => return Err(self.error("expected geo_distance key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "distance" => match self.peek_ws() {
                    Some(b'"') => distance_str = Some(self.read_string()?),
                    Some(b) if b == b'-' || b.is_ascii_digit() => {
                        self.parser.read.eat(1);
                        let raw = self.read_number_raw(b)?;
                        let v = raw
                            .parse::<f64>()
                            .map_err(|_| self.error_at_prev(format!("invalid distance [{raw}]")))?;
                        distance_num = Some(v);
                    }
                    _ => return Err(self.error("distance must be a number or string")),
                },
                "unit" => {
                    let s = self.read_string()?;
                    unit = crate::geo::GeoDistanceUnit::parse(&s)?;
                }
                "distance_type" => {
                    let s = self.read_string()?;
                    distance_type = crate::geo::GeoDistanceType::parse(&s)?;
                }
                "validation_method" => {
                    let s = self.read_string()?;
                    validation_method = crate::geo::GeoValidationMethod::parse(&s)?;
                }
                "boost" => boost = self.parse_boost_value()?,
                "ignore_unmapped" => {
                    ignore_unmapped = self.parse_bool_literal("ignore_unmapped")?;
                }
                "_name" => {
                    let _ = self.read_string()?;
                }
                other => {
                    if let Some(base) = other.strip_suffix(".lat") {
                        field = Some(base.to_owned());
                        dot_lat = Some(self.parse_f64_value("lat")?);
                    } else if let Some(base) = other.strip_suffix(".lon") {
                        field = Some(base.to_owned());
                        dot_lon = Some(self.parse_f64_value("lon")?);
                    } else if field.is_some() {
                        return Err(self.error(format!(
                            "failed to parse [geo_distance] query. unexpected field [{other}]"
                        )));
                    } else {
                        field = Some(other.to_owned());
                        point = Some(match self.peek_ws() {
                            // `GeoDistanceQueryBuilder.fromXContent` accepts only `lat`, `lon`,
                            // and `geohash` inside an object; empty `{}` yields `(NaN, NaN)`.
                            Some(b'{') => {
                                self.parser.read.eat(1);
                                let mut lat = f64::NAN;
                                let mut lon = f64::NAN;
                                let mut inner_first = true;
                                loop {
                                    match self.peek_ws() {
                                        Some(b'}') => {
                                            self.parser.read.eat(1);
                                            break;
                                        }
                                        Some(b',') if !inner_first => {
                                            self.parser.read.eat(1);
                                        }
                                        Some(b'"') if inner_first => {}
                                        _ => {
                                            return Err(self
                                                .error("expected geo_distance point key or `}`"));
                                        }
                                    }
                                    inner_first = false;
                                    let pk = self.read_string()?;
                                    self.expect_colon()?;
                                    match pk.as_str() {
                                        "lat" => lat = self.parse_f64_value("lat")?,
                                        "lon" => lon = self.parse_f64_value("lon")?,
                                        "geohash" => {
                                            let hash = self.read_string()?;
                                            let (hlat, hlon) =
                                                quorix_index::mapping::geo_point::geohash_corner(
                                                    &hash,
                                                )
                                                .map_err(|cause| QuorixError::ParseException {
                                                    reason: cause.reason,
                                                    caused_by: cause.caused_by,
                                                })?;
                                            lat = hlat;
                                            lon = hlon;
                                        }
                                        _ => {
                                            return Err(self.error(format!(
                                                "[geo_distance] query does not support [{other}]"
                                            )));
                                        }
                                    }
                                }
                                crate::geo::GeoPoint::new(lat, lon)
                            }
                            // OpenSearch calls `parser.text()` for scalar values such as numbers,
                            // reading `"5"` as a geohash.
                            Some(b) if b == b'-' || b.is_ascii_digit() => {
                                self.parser.read.eat(1);
                                let raw = self.read_number_raw(b)?;
                                let (lat, lon) =
                                    quorix_index::mapping::geo_point::parse_point_text(&raw, false)
                                        .map_err(|cause| QuorixError::ParseException {
                                            reason: cause.reason,
                                            caused_by: cause.caused_by,
                                        })?;
                                crate::geo::GeoPoint::new(lat, lon)
                            }
                            Some(b'n') => {
                                self.parser.read.eat(1);
                                self.parse_literal_after_first(b"null")?;
                                return Err(QuorixError::IllegalArgument {
                                    reason: "fieldName must not be null or empty".to_owned(),
                                });
                            }
                            _ => self.parse_geo_point_at(depth + 1, EffectivePoint::BottomLeft)?,
                        });
                    }
                }
            }
        }

        let field = field.ok_or_else(|| QuorixError::IllegalArgument {
            reason: "fieldName must not be null or empty".to_owned(),
        })?;
        let mut point = match (point, dot_lat, dot_lon) {
            (Some(p), _, _) => p,
            (None, Some(lat), Some(lon)) => crate::geo::GeoPoint::new(lat, lon),
            _ => return Err(self.error("geo_distance requires a center point")),
        };
        let distance_meters = match (distance_str, distance_num) {
            (Some(s), _) => crate::geo::parse_distance_str_with_unit(&s, unit)?,
            (None, Some(v)) => {
                if !v.is_finite() || v <= 0.0 {
                    return Err(QuorixError::IllegalArgument {
                        reason: "distance must be greater than zero".to_owned(),
                    });
                }
                unit.to_meters(v)
            }
            (None, None) => {
                return Err(self.error("geo_distance requires 'distance' to be specified"));
            }
        };
        if distance_meters <= 0.0 {
            return Err(QuorixError::IllegalArgument {
                reason: "distance must be greater than zero".to_owned(),
            });
        }
        match validation_method {
            crate::geo::GeoValidationMethod::Strict => {
                let shown = quorix_painless::stdlib_math::java_double_to_string;
                let mut problems = Vec::new();
                if !is_valid_lat(point.lat) {
                    problems.push(format!(
                        "{}: [geo_distance] center point latitude is invalid: {};",
                        problems.len() + 1,
                        shown(point.lat)
                    ));
                }
                if !is_valid_lon(point.lon) {
                    problems.push(format!(
                        "{}: [geo_distance] center point longitude is invalid: {};",
                        problems.len() + 1,
                        shown(point.lon)
                    ));
                }
                if !problems.is_empty() {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("Validation Failed: {}", problems.join("")),
                    });
                }
            }
            crate::geo::GeoValidationMethod::Coerce => {
                let (lat, lon) = quorix_index::mapping::geo_point::normalize_point(
                    point.lat, point.lon, true, true,
                );
                point = crate::geo::GeoPoint::new(lat, lon);
            }
            crate::geo::GeoValidationMethod::IgnoreMalformed => {}
        }
        Ok(Query::GeoDistance(crate::geo::GeoDistanceQuery {
            field,
            point,
            distance_meters,
            distance_type,
            validation_method,
            boost,
            ignore_unmapped,
        }))
    }

    fn parse_geo_polygon(&mut self, depth: usize) -> QuorixResult<Query> {
        use quorix_index::mapping::geo_point::{EffectivePoint, is_valid_lat, is_valid_lon};
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting geo_polygon body")?;
        let mut field: Option<String> = None;
        let mut points: Vec<crate::geo::GeoPoint> = Vec::new();
        let mut validation_method = crate::geo::GeoValidationMethod::Strict;
        let mut boost = 1.0_f32;
        let mut ignore_unmapped = false;
        let mut first = true;

        loop {
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                    break;
                }
                Some(b',') if !first => {
                    self.parser.read.eat(1);
                }
                Some(b'"') if first => {}
                _ => return Err(self.error("expected geo_polygon key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "validation_method" => {
                    let s = self.read_string()?;
                    validation_method = crate::geo::GeoValidationMethod::parse(&s)?;
                }
                "boost" => boost = self.parse_boost_value()?,
                "ignore_unmapped" => {
                    ignore_unmapped = self.parse_bool_literal("ignore_unmapped")?;
                }
                "_name" => {
                    let _ = self.read_string()?;
                }
                other => {
                    if self.peek_ws() != Some(b'{') {
                        return Err(
                            self.error(format!("[geo_polygon] query does not support [{other}]"))
                        );
                    }
                    if field.is_some() {
                        return Err(self.error(format!(
                            "geo_polygon supports only a single field, got [{other}]"
                        )));
                    }
                    field = Some(other.to_owned());
                    self.parser.read.eat(1);
                    let mut inner_first = true;
                    loop {
                        match self.peek_ws() {
                            Some(b'}') => {
                                self.parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !inner_first => {
                                self.parser.read.eat(1);
                            }
                            Some(b'"') if inner_first => {}
                            _ => return Err(self.error("expected [points] or `}`")),
                        }
                        inner_first = false;
                        let pk = self.read_string()?;
                        self.expect_colon()?;
                        match pk.as_str() {
                            "points" => {
                                if self.peek_ws() != Some(b'[') {
                                    return Err(self.error(
                                        "[geo_polygon] query does not support non-array value under [points]",
                                    ));
                                }
                                self.parser.read.eat(1);
                                let mut arr_first = true;
                                loop {
                                    match self.peek_ws() {
                                        Some(b']') => {
                                            self.parser.read.eat(1);
                                            break;
                                        }
                                        Some(b',') if !arr_first => {
                                            self.parser.read.eat(1);
                                        }
                                        Some(_) if arr_first => {}
                                        _ => return Err(self.error("expected point or `]`")),
                                    }
                                    arr_first = false;
                                    points.push(self.parse_geo_point_at(
                                        depth + 3,
                                        EffectivePoint::BottomLeft,
                                    )?);
                                }
                            }
                            unexpected => {
                                return Err(self.error(format!(
                                    "[geo_polygon] query does not support [{unexpected}]"
                                )));
                            }
                        }
                    }
                }
            }
        }

        let field = field.ok_or_else(|| self.error("geo_polygon requires a field"))?;
        if points.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "polygon must not be null or empty".to_owned(),
            });
        }
        if points.len() < 3 {
            return Err(QuorixError::IllegalArgument {
                reason: "too few points defined for geo_polygon query".to_owned(),
            });
        }
        let shown = quorix_painless::stdlib_math::java_double_to_string;
        match validation_method {
            crate::geo::GeoValidationMethod::Strict => {
                for p in &points {
                    if !is_valid_lat(p.lat) {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "illegal latitude value [{}] for [geo_polygon]",
                                shown(p.lat)
                            ),
                        });
                    }
                    if !is_valid_lon(p.lon) {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "illegal longitude value [{}] for [geo_polygon]",
                                shown(p.lon)
                            ),
                        });
                    }
                }
            }
            crate::geo::GeoValidationMethod::Coerce => {
                for p in &mut points {
                    let (lat, lon) =
                        quorix_index::mapping::geo_point::normalize_point(p.lat, p.lon, true, true);
                    *p = crate::geo::GeoPoint::new(lat, lon);
                }
            }
            crate::geo::GeoValidationMethod::IgnoreMalformed => {}
        }
        Ok(Query::GeoPolygon(crate::geo::GeoPolygonQuery {
            field,
            points,
            validation_method,
            boost,
            ignore_unmapped,
        }))
    }

    fn parse_geo_grid(&mut self, depth: usize) -> QuorixResult<Query> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting geo_grid body")?;
        let mut field: Option<String> = None;
        let mut grid: Option<crate::geo::GeoGridKind> = None;
        let mut boost = 1.0_f32;
        let mut ignore_unmapped = false;
        let mut first = true;

        loop {
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                    break;
                }
                Some(b',') if !first => {
                    self.parser.read.eat(1);
                }
                Some(b'"') if first => {}
                _ => return Err(self.error("expected geo_grid key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "boost" => boost = self.parse_boost_value()?,
                "ignore_unmapped" => {
                    ignore_unmapped = self.parse_bool_literal("ignore_unmapped")?;
                }
                "_name" => {
                    self.skip_json_value(depth + 1)?;
                }
                other => {
                    if field.is_some() {
                        return Err(self.error(format!(
                            "geo_grid supports only a single field, got [{other}]"
                        )));
                    }
                    field = Some(other.to_owned());
                    self.expect_byte(b'{', "`{` starting geo_grid field object")?;
                    let mut inner_first = true;
                    loop {
                        match self.peek_ws() {
                            Some(b'}') => {
                                self.parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !inner_first => {
                                self.parser.read.eat(1);
                            }
                            Some(b'"') if inner_first => {}
                            _ => return Err(self.error("expected geohash/geotile/geohex or `}`")),
                        }
                        inner_first = false;
                        let gk = self.read_string()?;
                        self.expect_colon()?;
                        match gk.as_str() {
                            "geohash" => {
                                let s = self.read_string()?;
                                grid = Some(crate::geo::GeoGridKind::Geohash(s));
                            }
                            "geotile" => {
                                let s = self.read_string()?;
                                grid = Some(crate::geo::GeoGridKind::parse_geotile(&s)?);
                            }
                            "geohex" => {
                                let s = self.read_string()?;
                                grid = Some(crate::geo::GeoGridKind::Geohex(s));
                            }
                            _ => self.skip_json_value(depth + 2)?,
                        }
                    }
                }
            }
        }

        let field = field.ok_or_else(|| self.error("geo_grid requires a field"))?;
        let grid = grid.ok_or_else(|| {
            self.error("geo_grid requires one of [geohash], [geotile], or [geohex]")
        })?;
        Ok(Query::GeoGrid(crate::geo::GeoGridQuery {
            field,
            grid,
            boost,
            ignore_unmapped,
        }))
    }

    fn parse_geo_shape(&mut self, depth: usize, is_xy: bool) -> QuorixResult<Query> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting shape query body")?;
        let mut field: Option<String> = None;
        let mut shape: Option<quorix_index::lucene_shape::ShapeSpec> = None;
        let mut relation = crate::geo::SpatialRelation::Intersects;
        let mut boost = 1.0_f32;
        let mut ignore_unmapped = false;
        let mut first = true;

        loop {
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                    break;
                }
                Some(b',') if !first => {
                    self.parser.read.eat(1);
                }
                Some(b'"') if first => {}
                _ => return Err(self.error("expected shape query key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "boost" => boost = self.parse_boost_value()?,
                "ignore_unmapped" => {
                    ignore_unmapped = self.parse_bool_literal("ignore_unmapped")?;
                }
                "_name" => {
                    self.skip_json_value(depth + 1)?;
                }
                other => {
                    if field.is_some() {
                        return Err(self.error(format!(
                            "shape query supports only a single field, got [{other}]"
                        )));
                    }
                    field = Some(other.to_owned());
                    self.expect_byte(b'{', "`{` starting shape field spec")?;
                    let mut inner_first = true;
                    loop {
                        match self.peek_ws() {
                            Some(b'}') => {
                                self.parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !inner_first => {
                                self.parser.read.eat(1);
                            }
                            Some(b'"') if inner_first => {}
                            _ => return Err(self.error("expected [shape]/[relation] or `}`")),
                        }
                        inner_first = false;
                        let sk = self.read_string()?;
                        self.expect_colon()?;
                        match sk.as_str() {
                            "relation" => {
                                let s = self.read_string()?;
                                relation =
                                    crate::geo::SpatialRelation::parse(&s).map_err(|_| {
                                        QuorixError::Parsing {
                                            reason: format!("Unknown shape operation [{s} ]"),
                                            line: None,
                                            col: None,
                                            caused_by: None,
                                        }
                                    })?;
                            }
                            "shape" => {
                                let text = match self.peek_ws() {
                                    Some(b'"') => self.read_string()?,
                                    Some(b'{') => self.capture_raw_json_str(depth + 2)?.to_owned(),
                                    _ => {
                                        return Err(self.error(
                                            "expected GeoJSON object or WKT string for [shape]",
                                        ));
                                    }
                                };
                                let parts = match quorix_index::lucene_shape::parse_query_shape(
                                    &text, is_xy,
                                ) {
                                    Ok(parts) => parts,
                                    Err(e)
                                        if e.starts_with("invalid latitude")
                                            || e.starts_with("invalid longitude") =>
                                    {
                                        shape =
                                            Some(quorix_index::lucene_shape::ShapeSpec::invalid(e));
                                        continue;
                                    }
                                    Err(e) => return Err(shape_query_error(e)),
                                };
                                if parts.is_empty() {
                                    return Err(QuorixError::IllegalArgument {
                                        reason: "either shape or indexedShapeId is required"
                                            .to_owned(),
                                    });
                                }
                                shape = Some(quorix_index::lucene_shape::ShapeSpec::of(parts));
                            }
                            "indexed_shape" => {
                                let raw = self.capture_raw_json_str(depth + 2)?;
                                let lookup = quorix_index::lucene_shape::parse_lookup(raw)
                                    .map_err(|e| self.error_at_prev(e))?;
                                if shape.is_none() {
                                    shape =
                                        Some(quorix_index::lucene_shape::ShapeSpec::lookup(lookup));
                                }
                            }
                            other => {
                                return Err(QuorixError::Parsing {
                                    reason: format!("query does not support [{other}]"),
                                    line: None,
                                    col: None,
                                    caused_by: None,
                                });
                            }
                        }
                    }
                }
            }
        }

        let field = field.ok_or_else(|| self.error("shape query requires a field"))?;
        let shape = shape.ok_or_else(|| QuorixError::IllegalArgument {
            reason: "either shape or indexedShapeId is required".to_owned(),
        })?;
        if is_xy {
            Ok(Query::XyShape(crate::geo::XyShapeQuery {
                field,
                shape,
                relation,
                boost,
                ignore_unmapped,
            }))
        } else {
            Ok(Query::GeoShape(crate::geo::GeoShapeQuery {
                field,
                shape,
                relation,
                boost,
                ignore_unmapped,
            }))
        }
    }
}

/// Maps a failed query shape to the error OpenSearch gives for it.
fn shape_query_error(reason: String) -> QuorixError {
    if reason.starts_with("invalid latitude") || reason.starts_with("invalid longitude") {
        QuorixError::query_creation_failed(QuorixError::IllegalArgument { reason })
    } else if reason.starts_with("For input string") {
        QuorixError::Typed {
            status: 400,
            error_type: "number_format_exception".to_owned(),
            reason,
            caused_by: None,
        }
    } else if reason.starts_with("unknown geo_shape") || reason.contains("either shape") {
        QuorixError::IllegalArgument { reason }
    } else {
        QuorixError::Typed {
            status: 400,
            error_type: "parse_exception".to_owned(),
            reason,
            caused_by: None,
        }
    }
}

/// Names of the queries the parser reads, for the hint on an unknown one.
pub const QUERY_NAMES: &[&str] = &[
    "bool",
    "boosting",
    "combined_fields",
    "common",
    "constant_score",
    "dis_max",
    "distance_feature",
    "exists",
    "field_masking_span",
    "function_score",
    "fuzzy",
    "geo_bounding_box",
    "geo_distance",
    "geo_grid",
    "geo_polygon",
    "geo_shape",
    "has_child",
    "has_parent",
    "hybrid",
    "ids",
    "intervals",
    "knn",
    "match",
    "match_all",
    "match_bool_prefix",
    "match_none",
    "match_phrase",
    "match_phrase_prefix",
    "more_like_this",
    "multi_match",
    "nested",
    "neural",
    "neural_sparse",
    "parent_id",
    "pinned",
    "prefix",
    "query_string",
    "range",
    "rank_feature",
    "rank_features",
    "regexp",
    "script",
    "script_score",
    "shape",
    "simple_query_string",
    "sltr",
    "span_containing",
    "span_field_masking",
    "span_first",
    "span_multi",
    "span_near",
    "span_not",
    "span_or",
    "span_term",
    "span_within",
    "term",
    "terms",
    "terms_set",
    "wildcard",
    "wrapper",
    "xy_shape",
];

#[cfg(test)]
mod unknown_query_tests {
    use super::*;

    #[test]
    fn unknown_query_names_a_close_candidate() {
        let err = parse_query_dsl(r#"{"boool":{}}"#).unwrap_err().to_string();
        assert!(
            err.contains("unknown query [boool] did you mean [bool]?"),
            "{err}"
        );
        let far = parse_query_dsl(r#"{"zzzzzzzz":{}}"#)
            .unwrap_err()
            .to_string();
        assert!(
            far.contains("unknown query [zzzzzzzz]") && !far.contains("did you mean"),
            "{far}"
        );
    }

    #[test]
    fn wrapper_reads_the_query_it_carries() {
        // {"term":{"f":"v"}}
        let query = parse_query_dsl(r#"{"wrapper":{"query":"eyJ0ZXJtIjp7ImYiOiJ2In19"}}"#);
        assert!(matches!(query, Ok(Query::Term(t)) if t.field == "f"));
        assert!(parse_query_dsl(r#"{"wrapper":{"query":"!!"}}"#).is_err());
        assert!(parse_query_dsl(r#"{"wrapper":{}}"#).is_err());
    }

    #[test]
    fn boolean_options_accept_their_text_form() {
        let query = parse_query_dsl(r#"{"term":{"f":{"value":"A","case_insensitive":"true"}}}"#);
        assert!(query.is_ok());
        assert!(
            parse_query_dsl(r#"{"term":{"f":{"value":"A","case_insensitive":"yes"}}}"#).is_err()
        );
    }

    #[test]
    fn more_like_this_reads_inline_documents_and_defaults_its_fields() {
        let query = parse_query_dsl(
            r#"{"more_like_this":{"like":[{"doc":{"foo":"bar"}},{"_id":"2"}],"unlike":{"_id":"3"}}}"#,
        )
        .expect("parses");
        let Query::MoreLikeThis(mlt) = query else {
            panic!("more_like_this expected");
        };
        assert_eq!(mlt.fields, ["*"]);
        assert!(matches!(&mlt.like[0], MoreLikeThisLike::Artificial(src) if src.contains("bar")));
        assert!(matches!(&mlt.like[1], MoreLikeThisLike::Doc(d) if d.id == "2"));
    }

    #[test]
    fn more_like_this_item_keeps_its_index_and_version() {
        let query = parse_query_dsl(
            r#"{"more_like_this":{"fields":["f"],"like":[{"_index":"i","_id":"1","version":"7"}]}}"#,
        )
        .expect("parses");
        let Query::MoreLikeThis(mlt) = query else {
            panic!("more_like_this expected");
        };
        assert!(matches!(&mlt.like[0], MoreLikeThisLike::Doc(d)
            if d.index.as_deref() == Some("i") && d.version == Some(7)));
        assert!(
            parse_query_dsl(r#"{"more_like_this":{"like":[{"_id":"1","version":"x"}]}}"#).is_err()
        );
    }

    #[test]
    fn more_like_this_items_take_the_keys_of_opensearch() {
        let item = |body: &str| {
            parse_query_dsl(&format!(
                r#"{{"more_like_this":{{"fields":["f"],"like":[{body}]}}}}"#
            ))
        };
        assert!(item(r#"{"_index":"i","_id":"1","fields":["f"],"routing":"r"}"#).is_ok());
        for body in [
            r#"{"index":"i","_id":"1"}"#,
            r#"{"id":"1"}"#,
            r#"{"_id":"1","_routing":"r"}"#,
            r#"{"_id":"1","doc":{"f":"x"}}"#,
            r#"{"_index":"i"}"#,
            r#"{"_id":"1","fields":"f"}"#,
        ] {
            assert!(item(body).is_err(), "{body}");
        }
    }

    #[test]
    fn adjust_pure_negative_names_the_token_it_refuses() {
        for (value, token) in [("1", "VALUE_NUMBER"), ("null", "VALUE_NULL")] {
            let err = parse_query_dsl(&format!(r#"{{"bool":{{"adjust_pure_negative":{value}}}}}"#))
                .unwrap_err()
                .to_string();
            assert!(err.contains(token), "{err}");
        }
    }
}

#[cfg(test)]
mod partial_date_range_tests {
    use super::*;

    #[test]
    fn partial_date_upper_edge_is_left_to_the_field_type() {
        // `gt` / `lte` round up to `…59.999999999`; a bare millisecond value would lose the tail.
        assert!(matches!(
            coerce_range_string_with_format("2020-01-01", None, None, true),
            RangeValue::Keyword(_)
        ));
        assert!(matches!(
            coerce_range_string_with_format("2020-01-01", None, None, false),
            RangeValue::DateMillis(_)
        ));
    }

    /// The bound moves by the offset the zone has at that date; instants from OpenSearch 3.10.1.
    #[test]
    fn range_bounds_follow_the_daylight_saving_time_of_their_zone() {
        for (zone, bound, expected) in [
            (
                "America/New_York",
                "2021-03-14T02:30:00.000",
                1_615_707_000_000,
            ),
            (
                "America/New_York",
                "2021-11-07T01:30:00.000",
                1_636_263_000_000,
            ),
            (
                "Europe/Istanbul",
                "2021-07-03T10:11:00.000",
                1_625_296_260_000,
            ),
            ("GMT+3", "2021-02-03T10:11:00.000", 1_612_336_260_000),
        ] {
            let body =
                format!(r#"{{"range": {{"d": {{"gte": "{bound}", "time_zone": "{zone}"}}}}}}"#);
            let Ok(Query::Range(range)) = parse_query_dsl(&body) else {
                panic!("{zone}")
            };
            assert!(
                matches!(range.lower, RangeBound::Included(RangeValue::DateMillis(ms)) if ms == expected),
                "{zone}: {:?}",
                range.lower
            );
        }
        assert!(
            parse_query_dsl(r#"{"range": {"d": {"gte": "2021-01-01", "time_zone": "EST"}}}"#)
                .is_err()
        );
    }

    #[test]
    fn geo_bounding_box_errors_table() {
        for (name, query) in [
            (
                "top below bottom",
                r#"{"geo_bounding_box":{"loc":{"top":10.0,"bottom":20.0,"left":0.0,"right":10.0}}}"#,
            ),
            (
                "zero height",
                r#"{"geo_bounding_box":{"loc":{"top":10.0,"bottom":10.0,"left":0.0,"right":10.0}}}"#,
            ),
            (
                "zero width",
                r#"{"geo_bounding_box":{"loc":{"top":20.0,"bottom":10.0,"left":5.0,"right":5.0}}}"#,
            ),
        ] {
            assert!(parse_query_dsl(query).is_err(), "{name}: {query}");
        }
    }

    #[test]
    fn multi_match_unknown_type_returns_parse_exception() {
        let err = parse_query_dsl(r#"{"multi_match":{"query":"x","type":"bogus"}}"#)
            .expect_err("bogus type must fail");
        match err {
            QuorixError::ParseException { reason, .. } => {
                assert_eq!(
                    reason,
                    "failed to parse [multi_match] query type [bogus]. unknown type."
                );
            }
            other => panic!("expected ParseException, got {other:?}"),
        }
    }

    #[test]
    fn fractional_msm_percentage_returns_number_format_query_shard_error() {
        let err = parse_query_dsl(
            r#"{"bool":{"should":[{"term":{"a":"1"}},{"term":{"a":"2"}}],"minimum_should_match":"75.5%"}}"#,
        )
        .expect_err("fractional percentage must fail");
        match err {
            QuorixError::QueryShard { reason, cause } => {
                assert_eq!(reason, "failed to create query: For input string: \"75.5\"");
                match cause.as_deref() {
                    Some(QuorixError::Typed {
                        error_type, reason, ..
                    }) => {
                        assert_eq!(error_type, "number_format_exception");
                        assert_eq!(reason, "For input string: \"75.5\"");
                    }
                    other => panic!("expected number_format_exception cause, got {other:?}"),
                }
            }
            other => panic!("expected QueryShard, got {other:?}"),
        }
    }
}
