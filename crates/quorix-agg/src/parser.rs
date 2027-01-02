//! Streaming zero-DOM `sonic_rs::parser::Parser` parser metric aggregations
//!.
//!
//! Strictly avoids any JSON DOM allocation (`sonic_rs::Value`, `serde_json::Value`). Every syntax,
//! type, or unknown-aggregation error is returned as [`QuorixError::Parsing`] with 1-based `line`
//! and `col` coordinates.

use quorix_common::sort_mode::SortMode;
use quorix_common::{QuorixError, QuorixResult};
use sonic_rs::{
    Read,
    parser::{Parser, Reference},
    reader::Reader as _,
};

use crate::ast::{
    AdjacencyMatrixSpec, AggKind, AggSpec, AggTree, AutoDateHistogramSpec, Bounds, BucketSortSpec,
    CalendarInterval, CardinalitySpec, ChildrenAggSpec, CompositeDateHistogramSourceSpec,
    CompositeGeotileGridSourceSpec, CompositeHistogramSourceSpec, CompositeKeyValue,
    CompositeMissingOrder, CompositeSource, CompositeSourceOrder, CompositeSourceSpec,
    CompositeSpec, CompositeTermsSourceSpec, CumulativeSumSpec, DEFAULT_ADJACENCY_MATRIX_SEPARATOR,
    DEFAULT_AUTO_DATE_HISTOGRAM_BUCKETS, DEFAULT_CARDINALITY_PRECISION_THRESHOLD,
    DEFAULT_COMPOSITE_SIZE, DEFAULT_DIVERSIFIED_MAX_DOCS_PER_VALUE,
    DEFAULT_EXTENDED_STATS_BUCKET_SIGMA, DEFAULT_EXTENDED_STATS_SIGMA, DEFAULT_GEO_GRID_SIZE,
    DEFAULT_GEOHASH_GRID_PRECISION, DEFAULT_GEOHEX_GRID_PRECISION, DEFAULT_GEOTILE_GRID_PRECISION,
    DEFAULT_HDR_SIGNIFICANT_DIGITS, DEFAULT_MAD_COMPRESSION, DEFAULT_PERCENTILES,
    DEFAULT_RARE_TERMS_MAX_DOC_COUNT, DEFAULT_RARE_TERMS_PRECISION, DEFAULT_SAMPLER_SHARD_SIZE,
    DEFAULT_SERIAL_DIFF_LAG, DEFAULT_SIGNIFICANT_TERMS_MIN_DOC_COUNT, DEFAULT_TDIGEST_COMPRESSION,
    DEFAULT_TERMS_MIN_DOC_COUNT, DEFAULT_TERMS_SIZE, DEFAULT_VARIABLE_WIDTH_HISTOGRAM_BUCKETS,
    DateBound, DateHistogramSpec, DateRangeEntry, DateRangeSpec, DerivativeSpec, DerivativeUnit,
    DiversifiedSamplerSpec, ExtendedStatsBucketSpec, ExtendedStatsSpec, FieldMetricSpec,
    FilterSpec, FiltersInput, FiltersSpec, FixedInterval, GapPolicy, GeoBoundsSpec,
    GeoCentroidSpec, GeoDistanceRangeEntry, GeoDistanceSpec, GeoGridBounds, GeoPointValue,
    GeohashGridSpec, GeohexGridSpec, GeotileGridSpec, GlobalSpec, HistogramSpec, IpRangeEntry,
    IpRangeSpec, MAX_ADJACENCY_MATRIX_FILTERS, MAX_CARDINALITY_PRECISION_THRESHOLD,
    MAX_HDR_SIGNIFICANT_DIGITS, MAX_RARE_TERMS_MAX_DOC_COUNT, MIN_CARDINALITY_PRECISION_THRESHOLD,
    MatrixStatsMode, MatrixStatsSpec, MedianAbsoluteDeviationSpec, MetricAggSpec, MissingSpec,
    MovingFnBuiltin, MovingFnSpec, MultiTermField, MultiTermsSpec, NestedAggSpec,
    NumericRangeEntry, ParentAggSpec, PercentileMethod, PercentileRanksSpec, PercentilesBucketSpec,
    PercentilesSpec, PipelineAggSpec, RangeSpec, RareTermsSpec, ReverseNestedSpec, SamplerSpec,
    SerialDiffSpec, SiblingPipelineSpec, SignificanceHeuristic, SignificantTermsSpec,
    SignificantTextSpec, TermsAggSpec, TermsCollectMode, TermsFilter, TermsMissing,
    TermsOrderCriterion, TermsOrderDir, TermsOrderKey, TopHitsSourceSpec, TopHitsSpec,
    TopMetricsField, TopMetricsSpec, TopSortMissing, TopSortOrder, TopSortSpec, ValueSourceExt,
    VariableWidthHistogramSpec, WeightedAvgSpec, WeightedAvgTerm,
};
use crate::field_names::{self as names, FORMAT, SCRIPT, TIME_ZONE, VALUES_SOURCE};

/// Maximum JSON container nesting depth accepted by the aggregation DSL parser.
pub const MAX_AGG_DEPTH: usize = 64;

/// Parses a UTF-8 JSON `aggs` / `aggregations` object into an [`AggTree`] using zero-DOM SAX.
pub fn parse_aggs(input: &str) -> QuorixResult<AggTree> {
    parse_aggs_bytes(input.as_bytes())
}

/// Parses UTF-8 JSON bytes representing an `aggs` / `aggregations` object into an [`AggTree`].
pub fn parse_aggs_bytes(input: &[u8]) -> QuorixResult<AggTree> {
    let mut reader = AggParser::new(input)?;
    let tree = reader.parse_agg_map(1)?;
    if reader.skip_ws().is_some() {
        return Err(reader.error_at_prev("trailing characters after aggregations JSON"));
    }
    crate::pipeline_validation::validate_pipelines(&tree)?;
    validate_placement(&tree, None, true, false)?;
    Ok(tree)
}

/// Checks where aggregations may sit: `composite` only below `nested`, `filter` and
/// `reverse_nested` parents, parent pipelines never at the top level.
fn validate_placement(
    tree: &AggTree,
    unsafe_parent: Option<&'static str>,
    top: bool,
    in_nested: bool,
) -> QuorixResult<()> {
    for (name, spec) in &tree.aggs {
        if matches!(&spec.kind, AggKind::ReverseNested(_)) && !in_nested {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Aggregator [{name}] of type [reverse_nested] cannot be placed outside of a [nested] aggregator"
                ),
            });
        }
        if top
            && matches!(
                &spec.kind,
                AggKind::Pipeline(PipelineAggSpec::BucketSort(_))
            )
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "bucket_sort aggregation [{name}] must be declared inside of another aggregation"
                ),
            });
        }
        if let (AggKind::Composite(_), Some(parent)) = (&spec.kind, unsafe_parent) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "[composite] aggregation cannot be used with a parent aggregation of type: [{parent}]"
                ),
            });
        }
        let next_nested = in_nested || matches!(&spec.kind, AggKind::Nested(_));
        let next = match &spec.kind {
            AggKind::Nested(_) | AggKind::Filter(_) | AggKind::ReverseNested(_) => unsafe_parent,
            AggKind::Pipeline(_) => unsafe_parent,
            AggKind::Terms(_) => Some("TermsAggregatorFactory"),
            AggKind::Histogram(_) => Some("HistogramAggregatorFactory"),
            AggKind::DateHistogram(_) => Some("DateHistogramAggregatorFactory"),
            AggKind::Composite(_) => Some("CompositeAggregatorFactory"),
            _ => Some("AggregatorFactory"),
        };
        validate_placement(&spec.sub_aggs, next, false, next_nested)?;
    }
    Ok(())
}

fn line_col(input: &[u8], byte_offset: usize) -> (u32, u32) {
    let end = byte_offset.min(input.len());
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

fn parsing_error(input: &[u8], byte_offset: usize, reason: impl Into<String>) -> QuorixError {
    let (line, col) = line_col(input, byte_offset);
    QuorixError::Parsing {
        reason: reason.into(),
        line: Some(line),
        col: Some(col),
        caused_by: None,
    }
}

fn sonic_err_at(input: &[u8], err: &sonic_rs::Error) -> QuorixError {
    parsing_error(input, err.offset(), err.to_string())
}

struct AggParser<'a> {
    input: &'a [u8],
    parser: Parser<Read<'a>>,
    str_buf: Vec<u8>,
    /// Name the request gave to the aggregation whose body is being read.
    agg_name: String,
    /// Type of that aggregation (the key that holds its body).
    agg_type: String,
    /// Script, `missing` and `value_type` met in the body of the aggregation being parsed.
    value_sources: Vec<ValueSourceExt>,
    /// Value source of the aggregation the parser is in (`0` unless it has several).
    value_slot: u32,
    /// `missing_order` met in the composite source being parsed.
    composite_missing_order: Option<CompositeMissingOrder>,
}

impl<'a> AggParser<'a> {
    fn new(input: &'a [u8]) -> QuorixResult<Self> {
        let parser = Parser::new(Read::from(input));
        if let Err(err) = parser.read.check_utf8_final() {
            let invalid_pos = parser.read.next_invalid_utf8().min(input.len());
            return Err(parsing_error(
                input,
                invalid_pos,
                format!("invalid UTF-8 in aggs JSON: {err}"),
            ));
        }
        Ok(Self {
            input,
            parser,
            str_buf: Vec::with_capacity(64),
            agg_name: String::new(),
            agg_type: String::new(),
            value_sources: Vec::new(),
            value_slot: 0,
            composite_missing_order: None,
        })
    }

    /// Handles a parameter no arm of the parser took: the parameters of a value source are
    /// kept for the executor, the rest of the declared ones fail, undeclared ones are unknown.
    fn other_param(&mut self, parser: &str, key: &str, groups: &[&[&str]]) -> QuorixResult<()> {
        if !groups.iter().any(|group| group.contains(&key)) {
            return Err(names::unknown_field(parser, key, groups));
        }
        match key {
            "value_type" | "valueType" => {
                let hint = self.read_value_type(parser)?;
                self.value_source().value_type = Some(hint);
                Ok(())
            }
            "script" => {
                if !matches!(self.peek_ws(), Some(b'"' | b'{')) {
                    let token = self.next_token_name();
                    return Err(names::unknown_field_text(&format!(
                        "[{parser}] script doesn't support values of type: {token}"
                    )));
                }
                let script = self.parse_script_spec(parser, 8)?;
                self.value_source().script = Some(script);
                Ok(())
            }
            "missing" => {
                let value = self.read_missing_scalar(parser)?;
                self.value_source().missing = Some(value);
                Ok(())
            }
            "format" => {
                let format = self.read_string()?;
                self.value_source().format = Some(format);
                Ok(())
            }
            _ => Err(names::unsupported(parser, key)),
        }
    }

    /// The value source of the slot the parser is in, created on first use.
    fn value_source(&mut self) -> &mut ValueSourceExt {
        let slot = self.value_slot;
        if let Some(at) = self.value_sources.iter().position(|v| v.slot == slot) {
            return &mut self.value_sources[at];
        }
        self.value_sources.push(ValueSourceExt {
            slot,
            ..ValueSourceExt::default()
        });
        self.value_sources
            .last_mut()
            .expect("an entry was just pushed")
    }

    /// Whether the value source of `slot` has a script.
    fn has_value_script(&self, slot: u32) -> bool {
        self.value_sources
            .iter()
            .any(|v| v.slot == slot && v.script.is_some())
    }

    /// `field` of a value source that also takes a script: one of the two is required.
    fn field_or_script(&self, field: Option<String>, slot: u32) -> QuorixResult<String> {
        match field {
            Some(field) => Ok(field),
            None if self.has_value_script(slot) => Ok(String::new()),
            None => Err(QuorixError::IllegalArgument {
                reason: "Required one of fields [field, script], but none were specified. "
                    .to_owned(),
            }),
        }
    }

    /// A `value_type` hint, refused when OpenSearch knows no such type.
    fn read_value_type(&mut self, parser: &str) -> QuorixResult<String> {
        let value = self.read_string()?;
        if matches!(
            value.as_str(),
            "string"
                | "double"
                | "float"
                | "number"
                | "numeric"
                | "long"
                | "integer"
                | "short"
                | "byte"
                | "unsigned_long"
                | "date"
                | "ip"
                | "boolean"
        ) {
            Ok(value)
        } else {
            Err(names::failed_field(
                parser,
                "value_type",
                "illegal_argument_exception",
                format!("Unknown value type [{value}]"),
            ))
        }
    }

    /// A `missing` replacement: a string, a number or a boolean.
    fn read_missing_scalar(&mut self, parser: &str) -> QuorixResult<serde_json::Value> {
        if matches!(self.peek_ws(), Some(b'{' | b'[')) {
            let token = self.next_token_name();
            return Err(names::unknown_field_text(&format!(
                "[{parser}] missing doesn't support values of type: {token}"
            )));
        }
        let raw = self.capture_raw(8)?;
        serde_json::from_str(&raw)
            .map_err(|err| self.error_at_prev(format!("invalid [missing]: {err}")))
    }

    /// `missing` of an aggregation that substitutes a number itself: a number (or a numeric
    /// string) is returned; the value is always kept as the `missing` of the value source too.
    fn read_missing_number(&mut self) -> QuorixResult<Option<f64>> {
        let parser = self.agg_type.clone();
        let value = self.read_missing_scalar(&parser)?;
        let number = match &value {
            serde_json::Value::Number(n) => n.as_f64(),
            serde_json::Value::String(s) => s.trim().parse::<f64>().ok(),
            _ => None,
        };
        self.value_source().missing = Some(value);
        Ok(number.filter(|n| n.is_finite()))
    }

    /// Runs `read` on a `missing` value and keeps the JSON it consumed as the `missing` of the
    /// value source.
    fn noted_missing<T>(
        &mut self,
        read: impl FnOnce(&mut Self) -> QuorixResult<T>,
    ) -> QuorixResult<T> {
        let _ = self.peek_ws();
        let start = self.parser.offset();
        let out = read(self)?;
        let end = self.parser.offset();
        if let Ok(value) = serde_json::from_slice::<serde_json::Value>(&self.input[start..end])
            && !value.is_object()
            && !value.is_array()
        {
            self.value_source().missing = Some(value);
        }
        Ok(out)
    }

    /// A date `format` of a bucket aggregation. OpenSearch builds the formatter on the shards, so
    /// a format that it refuses is checked there, see [`check_date_format`].
    fn read_date_format(&mut self) -> QuorixResult<String> {
        self.read_string()
    }

    /// `Unexpected token` error of the bucket metrics pipelines for a parameter they do not know.
    fn unexpected_token(&mut self, key: &str) -> QuorixError {
        let token = self.next_token_name();
        names::parsing(format!(
            "Unexpected token {token} [{key}] in [{}]",
            self.agg_name
        ))
    }

    /// `Unknown key` error of the pipelines that read their own keys.
    fn unknown_key(&mut self, key: &str) -> QuorixError {
        let token = self.next_token_name();
        names::unknown_key(token, &self.agg_name, key)
    }

    /// A key of a composite source that no arm of its parser took.
    fn composite_other(&mut self, source: &str, key: &str, extra: &[&str]) -> QuorixResult<()> {
        const COMMON: &[&str] = &[
            "field",
            "missing_bucket",
            "missing_order",
            "value_type",
            "script",
            "order",
        ];
        match key {
            "value_type" | "script" => return self.other_param("composite", key, &[COMMON]),
            "missing_order" => {
                let value = self.read_string()?;
                self.composite_missing_order = Some(match value.to_ascii_lowercase().as_str() {
                    "default" => CompositeMissingOrder::Default,
                    "first" => CompositeMissingOrder::First,
                    "last" => CompositeMissingOrder::Last,
                    _ => {
                        return Err(names::failed_field(
                            source,
                            "missing_order",
                            "illegal_argument_exception",
                            format!(
                                "No enum constant org.opensearch.search.aggregations.bucket.missing.MissingOrder.{}",
                                value.to_uppercase()
                            ),
                        ));
                    }
                });
                return Ok(());
            }
            _ => {}
        }
        if COMMON.contains(&key) || extra.contains(&key) {
            return Err(names::unsupported("composite", &format!("{source}.{key}")));
        }
        Err(names::nested_unknown_field(
            "composite",
            "sources",
            source,
            key,
            &[COMMON, extra],
        ))
    }

    /// Token type name of the value that comes next, as OpenSearch writes it in errors.
    fn next_token_name(&mut self) -> &'static str {
        match self.peek_ws() {
            Some(b'"') => "VALUE_STRING",
            Some(b'{') => "START_OBJECT",
            Some(b'[') => "START_ARRAY",
            Some(b't' | b'f') => "VALUE_BOOLEAN",
            Some(b'n') => "VALUE_NULL",
            _ => "VALUE_NUMBER",
        }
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
        if depth > MAX_AGG_DEPTH {
            Err(self.error_at_prev(format!(
                "aggregation nesting depth exceeded maximum ({MAX_AGG_DEPTH})"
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
            Reference::Borrowed(s) | Reference::Copied(s) => Ok(s.to_owned()),
        }
    }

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
        if raw.parse::<f64>().is_err() {
            return Err(self.error_at_prev(format!("invalid JSON number [{raw}]")));
        }
        Ok(raw)
    }

    /// A number, or `null` for a bound that is not set.
    fn read_nullable_f64(&mut self, field_name: &str) -> QuorixResult<Option<f64>> {
        if self.peek_ws() == Some(b'n') {
            self.parser.read.eat(1);
            self.parse_literal_after_first(b"null")?;
            return Ok(None);
        }
        self.read_f64_value(field_name).map(Some)
    }

    /// A string, or `null` for a bound that is not set.
    fn read_nullable_string(&mut self) -> QuorixResult<Option<String>> {
        if self.peek_ws() == Some(b'n') {
            self.parser.read.eat(1);
            self.parse_literal_after_first(b"null")?;
            return Ok(None);
        }
        self.read_string().map(Some)
    }

    fn read_f64_value(&mut self, field_name: &str) -> QuorixResult<f64> {
        let val = match self.skip_ws() {
            Some(b'"') => {
                let s = self.read_string_after_quote()?;
                s.parse::<f64>().map_err(|_| {
                    self.error_at_prev(format!(
                        "[{}] failed to parse field [{field_name}]",
                        self.agg_type
                    ))
                })?
            }
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                let raw = self.read_number_raw(b)?;
                raw.parse::<f64>().map_err(|_| {
                    self.error_at_prev(format!("invalid numeric value [{raw}] for [{field_name}]"))
                })?
            }
            Some(_) => {
                return Err(
                    self.error_at_prev(format!("expected number or string for [{field_name}]"))
                );
            }
            None => {
                return Err(self.error(format!("unexpected EOF while reading [{field_name}]")));
            }
        };
        if !val.is_finite() {
            return Err(self.error_at_prev(format!("[{field_name}] must be finite")));
        }
        Ok(val)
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

    fn skip_json_value(&mut self, depth: usize) -> QuorixResult<()> {
        self.check_depth(depth)?;
        match self.skip_ws() {
            Some(b'"') => {
                let _ = self.read_string_after_quote()?;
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

    fn parse_agg_map(&mut self, depth: usize) -> QuorixResult<AggTree> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting aggregations object")?;
        let mut tree = AggTree::new();
        let mut first = true;
        loop {
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                    return Ok(tree);
                }
                Some(b',') if !first => {
                    self.parser.read.eat(1);
                }
                Some(b'"') if first => {}
                _ => return Err(self.error("expected aggregation name or `}`")),
            }
            first = false;
            let agg_name = self.read_string()?;
            if agg_name.is_empty() || agg_name.contains(['[', ']', '>']) {
                return Err(names::parsing(format!(
                    "Invalid aggregation name [{agg_name}]. Aggregation names can contain any character except '[', ']', and '>'"
                )));
            }
            self.expect_colon()?;
            if self.peek_ws() != Some(b'{') {
                let token = self.next_token_name();
                return Err(names::parsing(format!(
                    "Aggregation definition for [{agg_name} starts with a [{token}], expected a [START_OBJECT]."
                )));
            }
            let spec = self.parse_agg_spec(&agg_name, depth + 1)?;
            tree.insert(agg_name, spec);
        }
    }

    fn parse_agg_spec(&mut self, agg_name: &str, depth: usize) -> QuorixResult<AggSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting aggregation definition")?;
        let mut kind: Option<AggKind> = None;
        let mut type_key: Option<String> = None;
        let mut has_sub_aggs = false;
        let mut sub_aggs = AggTree::new();
        let mut value_sources: Vec<ValueSourceExt> = Vec::new();
        let mut meta: Option<serde_json::Value> = None;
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
                _ => return Err(self.error("expected aggregation type key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            if self.peek_ws() != Some(b'{') {
                let token = self.next_token_name();
                return Err(names::parsing(format!(
                    "Expected [START_OBJECT] under [{key}], but got a [{token}] in [{agg_name}]"
                )));
            }
            if matches!(key.as_str(), "aggs" | "aggregations") {
                if has_sub_aggs {
                    return Err(names::parsing(format!(
                        "Found two sub aggregation definitions under [{agg_name}]"
                    )));
                }
                has_sub_aggs = true;
            }
            if !matches!(key.as_str(), "aggs" | "aggregations" | "meta") {
                if let Some(first) = &type_key {
                    return Err(names::parsing(format!(
                        "Found two aggregation type definitions in [{agg_name}]: [{first}] and [{key}]"
                    )));
                }
                type_key = Some(key.clone());
                self.agg_name.clear();
                self.agg_name.push_str(agg_name);
                self.agg_type.clone_from(&key);
                self.value_sources.clear();
                self.value_slot = 0;
            }
            match key.as_str() {
                "aggs" | "aggregations" => {
                    sub_aggs = self.parse_agg_map(depth + 1)?;
                }
                "meta" => {
                    let raw = self.capture_raw(depth + 1)?;
                    meta = serde_json::from_str(&raw).ok();
                }
                "avg" => {
                    kind = Some(AggKind::Metric(MetricAggSpec::Avg(
                        self.parse_field_metric_body("avg", depth + 1)?,
                    )));
                }
                "sum" => {
                    kind = Some(AggKind::Metric(MetricAggSpec::Sum(
                        self.parse_field_metric_body("sum", depth + 1)?,
                    )));
                }
                "min" => {
                    kind = Some(AggKind::Metric(MetricAggSpec::Min(
                        self.parse_field_metric_body("min", depth + 1)?,
                    )));
                }
                "max" => {
                    kind = Some(AggKind::Metric(MetricAggSpec::Max(
                        self.parse_field_metric_body("max", depth + 1)?,
                    )));
                }
                "value_count" => {
                    kind = Some(AggKind::Metric(MetricAggSpec::ValueCount(
                        self.parse_field_metric_body("value_count", depth + 1)?,
                    )));
                }
                "stats" => {
                    kind = Some(AggKind::Metric(MetricAggSpec::Stats(
                        self.parse_field_metric_body("stats", depth + 1)?,
                    )));
                }
                "extended_stats" => {
                    kind = Some(AggKind::Metric(MetricAggSpec::ExtendedStats(
                        self.parse_extended_stats_body(depth + 1)?,
                    )));
                }
                "weighted_avg" => {
                    kind = Some(AggKind::Metric(MetricAggSpec::WeightedAvg(
                        self.parse_weighted_avg_body(depth + 1)?,
                    )));
                }
                "cardinality" => {
                    kind = Some(AggKind::Metric(MetricAggSpec::Cardinality(
                        self.parse_cardinality_body(depth + 1)?,
                    )));
                }
                "percentiles" => {
                    kind = Some(AggKind::Metric(MetricAggSpec::Percentiles(
                        self.parse_percentiles_body(depth + 1)?,
                    )));
                }
                "percentile_ranks" => {
                    kind = Some(AggKind::Metric(MetricAggSpec::PercentileRanks(
                        self.parse_percentile_ranks_body(depth + 1)?,
                    )));
                }
                "top_hits" => {
                    kind = Some(AggKind::Metric(MetricAggSpec::TopHits(
                        self.parse_top_hits_body(depth + 1)?,
                    )));
                }
                "top_metrics" => {
                    kind = Some(AggKind::Metric(MetricAggSpec::TopMetrics(
                        self.parse_top_metrics_body(depth + 1)?,
                    )));
                }
                "geo_bounds" => {
                    kind = Some(AggKind::Metric(MetricAggSpec::GeoBounds(
                        self.parse_geo_bounds_body(depth + 1)?,
                    )));
                }
                "geo_centroid" => {
                    kind = Some(AggKind::Metric(MetricAggSpec::GeoCentroid(
                        self.parse_geo_centroid_body(depth + 1)?,
                    )));
                }
                "matrix_stats" => {
                    kind = Some(AggKind::Metric(MetricAggSpec::MatrixStats(
                        self.parse_matrix_stats_body(depth + 1)?,
                    )));
                }
                "median_absolute_deviation" => {
                    kind = Some(AggKind::Metric(MetricAggSpec::MedianAbsoluteDeviation(
                        self.parse_median_absolute_deviation_body(depth + 1)?,
                    )));
                }
                "variable_width_histogram" => {
                    kind = Some(AggKind::Metric(MetricAggSpec::VariableWidthHistogram(
                        self.parse_variable_width_histogram_body(depth + 1)?,
                    )));
                }
                "terms" => {
                    kind = Some(AggKind::Terms(self.parse_terms_body(depth + 1)?));
                }
                "multi_terms" => {
                    kind = Some(AggKind::MultiTerms(self.parse_multi_terms_body(depth + 1)?));
                }
                "rare_terms" => {
                    kind = Some(AggKind::RareTerms(self.parse_rare_terms_body(depth + 1)?));
                }
                "significant_terms" => {
                    kind = Some(AggKind::SignificantTerms(
                        self.parse_significant_terms_body(depth + 1)?,
                    ));
                }
                "significant_text" => {
                    kind = Some(AggKind::SignificantText(
                        self.parse_significant_text_body(depth + 1)?,
                    ));
                }
                "adjacency_matrix" => {
                    kind = Some(AggKind::AdjacencyMatrix(
                        self.parse_adjacency_matrix_body(depth + 1)?,
                    ));
                }
                "histogram" => {
                    kind = Some(AggKind::Histogram(self.parse_histogram_body(depth + 1)?));
                }
                "date_histogram" => {
                    kind = Some(AggKind::DateHistogram(
                        self.parse_date_histogram_body(depth + 1)?,
                    ));
                }
                "auto_date_histogram" => {
                    kind = Some(AggKind::AutoDateHistogram(
                        self.parse_auto_date_histogram_body(depth + 1)?,
                    ));
                }
                "range" => {
                    kind = Some(AggKind::Range(self.parse_range_body(depth + 1)?));
                }
                "date_range" => {
                    kind = Some(AggKind::DateRange(self.parse_date_range_body(depth + 1)?));
                }
                "ip_range" => {
                    kind = Some(AggKind::IpRange(self.parse_ip_range_body(depth + 1)?));
                }
                "composite" => {
                    kind = Some(AggKind::Composite(self.parse_composite_body(depth + 1)?));
                }
                "filter" => {
                    let filter = self.capture_embedded_query(depth + 1)?;
                    kind = Some(AggKind::Filter(FilterSpec { filter }));
                }
                "filters" => {
                    kind = Some(AggKind::Filters(self.parse_filters_body(depth + 1)?));
                }
                "missing" => {
                    kind = Some(AggKind::Missing(self.parse_missing_body(depth + 1)?));
                }
                "global" => {
                    self.skip_empty_object_body("global", depth + 1)?;
                    kind = Some(AggKind::Global(GlobalSpec {}));
                }
                "sampler" => {
                    kind = Some(AggKind::Sampler(self.parse_sampler_body(depth + 1)?));
                }
                "diversified_sampler" => {
                    kind = Some(AggKind::DiversifiedSampler(
                        self.parse_diversified_sampler_body(depth + 1)?,
                    ));
                }
                "geo_distance" => {
                    kind = Some(AggKind::GeoDistance(
                        self.parse_geo_distance_body(depth + 1)?,
                    ));
                }
                "geohash_grid" => {
                    kind = Some(AggKind::GeohashGrid(
                        self.parse_geohash_grid_body(depth + 1)?,
                    ));
                }
                "geotile_grid" => {
                    kind = Some(AggKind::GeotileGrid(
                        self.parse_geotile_grid_body(depth + 1)?,
                    ));
                }
                "geohex_grid" => {
                    kind = Some(AggKind::GeohexGrid(self.parse_geohex_grid_body(depth + 1)?));
                }
                "nested" => {
                    kind = Some(AggKind::Nested(self.parse_nested_agg_body(depth + 1)?));
                }
                "reverse_nested" => {
                    kind = Some(AggKind::ReverseNested(
                        self.parse_reverse_nested_body(depth + 1)?,
                    ));
                }
                "children" => {
                    kind = Some(AggKind::Children(
                        self.parse_children_parent_body("children", depth + 1)?,
                    ));
                }
                "parent" => {
                    kind = Some(AggKind::Parent(
                        self.parse_parent_agg_body("parent", depth + 1)?,
                    ));
                }
                "avg_bucket" => {
                    kind = Some(AggKind::Pipeline(PipelineAggSpec::AvgBucket(
                        self.parse_sibling_pipeline_body("avg_bucket", depth + 1)?,
                    )));
                }
                "sum_bucket" => {
                    kind = Some(AggKind::Pipeline(PipelineAggSpec::SumBucket(
                        self.parse_sibling_pipeline_body("sum_bucket", depth + 1)?,
                    )));
                }
                "min_bucket" => {
                    kind = Some(AggKind::Pipeline(PipelineAggSpec::MinBucket(
                        self.parse_sibling_pipeline_body("min_bucket", depth + 1)?,
                    )));
                }
                "max_bucket" => {
                    kind = Some(AggKind::Pipeline(PipelineAggSpec::MaxBucket(
                        self.parse_sibling_pipeline_body("max_bucket", depth + 1)?,
                    )));
                }
                "stats_bucket" => {
                    kind = Some(AggKind::Pipeline(PipelineAggSpec::StatsBucket(
                        self.parse_sibling_pipeline_body("stats_bucket", depth + 1)?,
                    )));
                }
                "extended_stats_bucket" => {
                    kind = Some(AggKind::Pipeline(PipelineAggSpec::ExtendedStatsBucket(
                        self.parse_extended_stats_bucket_body(depth + 1)?,
                    )));
                }
                "percentiles_bucket" => {
                    kind = Some(AggKind::Pipeline(PipelineAggSpec::PercentilesBucket(
                        self.parse_percentiles_bucket_body(depth + 1)?,
                    )));
                }
                "bucket_sort" => {
                    kind = Some(AggKind::Pipeline(PipelineAggSpec::BucketSort(
                        self.parse_bucket_sort_body(depth + 1)?,
                    )));
                }
                "cumulative_sum" => {
                    kind = Some(AggKind::Pipeline(PipelineAggSpec::CumulativeSum(
                        self.parse_cumulative_sum_body(depth + 1)?,
                    )));
                }
                "derivative" => {
                    kind = Some(AggKind::Pipeline(PipelineAggSpec::Derivative(
                        self.parse_derivative_body(depth + 1)?,
                    )));
                }
                "serial_diff" => {
                    kind = Some(AggKind::Pipeline(PipelineAggSpec::SerialDiff(
                        self.parse_serial_diff_body(depth + 1)?,
                    )));
                }
                "moving_fn" => {
                    kind = Some(AggKind::Pipeline(PipelineAggSpec::MovingFn(
                        self.parse_moving_fn_body(depth + 1)?,
                    )));
                }
                "moving_avg" => {
                    kind = Some(AggKind::Pipeline(PipelineAggSpec::MovingFn(
                        self.parse_moving_avg_body(depth + 1)?,
                    )));
                }
                "bucket_script" => {
                    kind = Some(AggKind::Pipeline(PipelineAggSpec::BucketScript(
                        self.parse_bucket_script_body(depth + 1)?,
                    )));
                }
                "scripted_metric" => {
                    kind = Some(AggKind::ScriptedMetric(
                        self.parse_scripted_metric_body(depth + 1)?,
                    ));
                }
                "bucket_selector" => {
                    kind = Some(AggKind::Pipeline(PipelineAggSpec::BucketSelector(
                        self.parse_bucket_selector_body(depth + 1)?,
                    )));
                }
                other => {
                    return Err(QuorixError::Parsing {
                        reason: format!(
                            "Unknown aggregation type [{other}]{}",
                            names::suggest(other, names::AGGREGATION_TYPES)
                        ),
                        line: None,
                        col: None,
                        caused_by: Some(Box::new(quorix_common::CausedBy::new(
                            "named_object_not_found_exception",
                            format!("unknown field [{other}]"),
                        ))),
                    });
                }
            }
            if !matches!(key.as_str(), "aggs" | "aggregations" | "meta") {
                value_sources = std::mem::take(&mut self.value_sources);
            }
        }
        let kind = kind.ok_or_else(|| {
            names::parsing(format!("Missing definition for aggregation [{agg_name}]"))
        })?;
        Ok(AggSpec {
            kind,
            sub_aggs,
            value_sources,
            meta,
        })
    }

    fn parse_single_string_agg_body(
        &mut self,
        agg_type: &str,
        field_name: &str,
        depth: usize,
    ) -> QuorixResult<String> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', &format!("`{{` starting [{agg_type}] body"))?;
        let mut value: Option<String> = None;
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
                    return Err(self.error(format!(
                        "expected field key or `}}` in [{agg_type}] aggregation"
                    )));
                }
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "`:`")?;
            if self.peek_ws() != Some(b'"') {
                let token = self.next_token_name();
                return Err(names::parsing(format!(
                    "Unexpected token {token} in [{}].",
                    self.agg_name
                )));
            }
            if key == field_name {
                value = Some(self.read_string()?);
            } else {
                return Err(self.unknown_key(&key));
            }
        }
        value.ok_or_else(|| {
            let required = if matches!(agg_type, "children" | "parent") {
                "child_type".to_owned()
            } else {
                field_name.to_owned()
            };
            names::parsing(format!(
                "Missing [{required}] field for {agg_type} aggregation [{}]",
                self.agg_name
            ))
        })
    }

    fn parse_nested_agg_body(&mut self, depth: usize) -> QuorixResult<NestedAggSpec> {
        let path = self.parse_single_string_agg_body("nested", "path", depth)?;
        Ok(NestedAggSpec { path })
    }

    fn parse_reverse_nested_body(&mut self, depth: usize) -> QuorixResult<ReverseNestedSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting [reverse_nested] body")?;
        let mut path: Option<String> = None;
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
                    return Err(
                        self.error("expected field key or `}` in [reverse_nested] aggregation")
                    );
                }
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "`:`")?;
            if self.peek_ws() != Some(b'"') {
                let token = self.next_token_name();
                return Err(names::parsing(format!(
                    "Unexpected token {token} in [{}].",
                    self.agg_name
                )));
            }
            if key == "path" {
                path = Some(self.read_string()?);
            } else {
                return Err(self.unknown_key(&key));
            }
        }
        Ok(ReverseNestedSpec { path })
    }

    fn parse_children_parent_body(
        &mut self,
        agg_type: &str,
        depth: usize,
    ) -> QuorixResult<ChildrenAggSpec> {
        let type_name = self.parse_single_string_agg_body(agg_type, "type", depth)?;
        Ok(ChildrenAggSpec { type_name })
    }

    fn parse_parent_agg_body(
        &mut self,
        agg_type: &str,
        depth: usize,
    ) -> QuorixResult<ParentAggSpec> {
        let type_name = self.parse_single_string_agg_body(agg_type, "type", depth)?;
        Ok(ParentAggSpec { type_name })
    }

    fn parse_script_spec(
        &mut self,
        agg_type: &str,
        depth: usize,
    ) -> QuorixResult<quorix_query::ScriptSpec> {
        self.check_depth(depth)?;
        match self.peek_ws() {
            Some(b'"') => {
                let source = self.read_string()?;
                Ok(quorix_query::ScriptSpec {
                    source,
                    lang: "painless".to_owned(),
                    params: std::collections::BTreeMap::new(),
                })
            }
            Some(b'{') => {
                self.parser.read.eat(1);
                let mut source: Option<String> = None;
                let mut lang = "painless".to_owned();
                let mut params = std::collections::BTreeMap::new();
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
                        _ => return Err(self.error("expected field key or `}` in [script]")),
                    }
                    first = false;
                    let key = self.read_string()?;
                    self.expect_colon()?;
                    match key.as_str() {
                        "source" | "inline" => source = Some(self.read_string()?),
                        "lang" => lang = self.read_string()?,
                        "params" => {
                            self.expect_byte(b'{', "`{` starting [script.params]")?;
                            let mut p_first = true;
                            loop {
                                match self.peek_ws() {
                                    Some(b'}') => {
                                        self.parser.read.eat(1);
                                        break;
                                    }
                                    Some(b',') if !p_first => {
                                        self.parser.read.eat(1);
                                    }
                                    Some(b'"') if p_first => {}
                                    _ => {
                                        return Err(self.error(
                                            "expected param key or `}` in [script.params]",
                                        ));
                                    }
                                }
                                p_first = false;
                                let pkey = self.read_string()?;
                                self.expect_colon()?;
                                let pval = self.parse_script_param(depth + 1)?;
                                params.insert(pkey, pval);
                            }
                        }
                        "options" => self.skip_json_value(depth + 1)?,
                        other => {
                            return Err(names::nested_unknown_field(
                                agg_type,
                                "script",
                                "script",
                                other,
                                &[&[
                                    "source", "inline", "id", "stored", "lang", "options", "params",
                                ]],
                            ));
                        }
                    }
                }
                let source = source.ok_or_else(|| {
                    self.error_at_prev(format!("[{agg_type}.script] requires [source]"))
                })?;
                Ok(quorix_query::ScriptSpec {
                    source,
                    lang,
                    params,
                })
            }
            _ => Err(self.error(format!("expected string or object for [{agg_type}.script]"))),
        }
    }

    fn parse_script_param(&mut self, depth: usize) -> QuorixResult<quorix_query::ScriptParam> {
        self.check_depth(depth)?;
        match self.peek_ws() {
            Some(b'n') => {
                self.parser.read.eat(1);
                self.parse_literal_after_first(b"null")?;
                Ok(quorix_query::ScriptParam::Null)
            }
            Some(b't') => {
                self.parser.read.eat(1);
                self.parse_literal_after_first(b"true")?;
                Ok(quorix_query::ScriptParam::Bool(true))
            }
            Some(b'f') => {
                self.parser.read.eat(1);
                self.parse_literal_after_first(b"false")?;
                Ok(quorix_query::ScriptParam::Bool(false))
            }
            Some(b'"') => Ok(quorix_query::ScriptParam::String(self.read_string()?)),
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
                        _ => return Err(self.error("expected value or `]` in script param array")),
                    }
                    first = false;
                    items.push(self.parse_script_param(depth + 1)?);
                }
                Ok(quorix_query::ScriptParam::Array(items))
            }
            Some(b'{') => {
                self.parser.read.eat(1);
                let mut map = std::collections::BTreeMap::new();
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
                        _ => return Err(self.error("expected key or `}` in script param object")),
                    }
                    first = false;
                    let k = self.read_string()?;
                    self.expect_colon()?;
                    let v = self.parse_script_param(depth + 1)?;
                    map.insert(k, v);
                }
                Ok(quorix_query::ScriptParam::Object(map))
            }
            Some(b) if b.is_ascii_digit() || b == b'-' => {
                self.parser.read.eat(1);
                let raw = self.read_number_raw(b)?;
                if !raw.contains('.')
                    && !raw.contains('e')
                    && !raw.contains('E')
                    && let Ok(i) = raw.parse::<i64>()
                {
                    return Ok(quorix_query::ScriptParam::Int(i));
                }
                let f = raw.parse::<f64>().map_err(|_| {
                    self.error_at_prev(format!("invalid number [{raw}] in script param"))
                })?;
                Ok(quorix_query::ScriptParam::Float(f))
            }
            _ => Err(self.error("unexpected token in script param")),
        }
    }

    fn parse_field_metric_body(
        &mut self,
        agg_type: &str,
        depth: usize,
    ) -> QuorixResult<FieldMetricSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting metric aggregation body")?;
        let mut field: Option<String> = None;
        let mut missing: Option<f64> = None;
        let mut format: Option<String> = None;
        let mut value_type: Option<String> = None;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                "missing" => missing = self.read_missing_number()?,
                "format" => format = Some(self.read_string()?),
                "value_type" | "valueType" => value_type = Some(self.read_value_type(agg_type)?),
                other => {
                    self.other_param(agg_type, other, &[VALUES_SOURCE, FORMAT, SCRIPT])?;
                }
            }
        }
        let field = self.field_or_script(field, 0)?;
        Ok(FieldMetricSpec {
            field,
            missing,
            format,
            value_type,
            script: None,
        })
    }

    fn parse_median_absolute_deviation_body(
        &mut self,
        depth: usize,
    ) -> QuorixResult<MedianAbsoluteDeviationSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting median_absolute_deviation body")?;
        let mut field: Option<String> = None;
        let mut compression = DEFAULT_MAD_COMPRESSION;
        let mut missing: Option<f64> = None;
        let mut format: Option<String> = None;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                "compression" => {
                    let c = self.read_f64_value("compression")?;
                    if !c.is_finite() || c <= 0.0 {
                        return Err(self.error_at_prev(format!(
                            "[compression] must be greater than 0. Found [{c:?}] in [{}]",
                            self.agg_name
                        )));
                    }
                    compression = c;
                }
                "missing" => missing = self.read_missing_number()?,
                "format" => format = Some(self.read_string()?),
                other => {
                    self.other_param(
                        "median_absolute_deviation",
                        other,
                        &[VALUES_SOURCE, FORMAT, SCRIPT, &["compression"]],
                    )?;
                }
            }
        }
        let field = self.field_or_script(field, 0)?;
        Ok(MedianAbsoluteDeviationSpec {
            field,
            compression,
            missing,
            format,
        })
    }

    fn parse_variable_width_histogram_body(
        &mut self,
        depth: usize,
    ) -> QuorixResult<VariableWidthHistogramSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting variable_width_histogram body")?;
        let mut field: Option<String> = None;
        let mut buckets = DEFAULT_VARIABLE_WIDTH_HISTOGRAM_BUCKETS;
        let mut initial_buffer: Option<usize> = None;
        let mut shard_size: Option<usize> = None;
        let mut missing: Option<f64> = None;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                "buckets" => {
                    let b = self.read_u64_value("buckets")?;
                    if b == 0 {
                        return Err(self.error_at_prev(
                            "__x_content_parse: [variable_width_histogram] failed to parse field [buckets]"
                                .to_owned(),
                        ));
                    }
                    buckets = usize::try_from(b).unwrap_or(usize::MAX);
                }
                "initial_buffer" => {
                    let v = self.read_u64_value("initial_buffer")?;
                    if v == 0 {
                        return Err(self.error_at_prev(
                            "__x_content_parse: [variable_width_histogram] failed to parse field [initial_buffer]"
                                .to_owned(),
                        ));
                    }
                    initial_buffer = Some(usize::try_from(v).unwrap_or(usize::MAX));
                }
                "shard_size" => {
                    let v = self.read_u64_value("shard_size")?;
                    if v <= 1 {
                        return Err(self.error_at_prev(
                            "__x_content_parse: [variable_width_histogram] failed to parse field [shard_size]"
                                .to_owned(),
                        ));
                    }
                    shard_size = Some(usize::try_from(v).unwrap_or(usize::MAX));
                }
                "missing" => missing = self.read_missing_number()?,
                other => {
                    self.other_param(
                        "variable_width_histogram",
                        other,
                        &[
                            VALUES_SOURCE,
                            FORMAT,
                            SCRIPT,
                            TIME_ZONE,
                            &["buckets", "shard_size", "initial_buffer"],
                        ],
                    )?;
                }
            }
        }
        let field = self.field_or_script(field, 0)?;
        Ok(VariableWidthHistogramSpec {
            field,
            buckets,
            initial_buffer,
            shard_size,
            missing,
        })
    }

    fn parse_extended_stats_body(&mut self, depth: usize) -> QuorixResult<ExtendedStatsSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting extended_stats body")?;
        let mut field: Option<String> = None;
        let mut missing: Option<f64> = None;
        let mut format: Option<String> = None;
        let mut value_type: Option<String> = None;
        let mut sigma = DEFAULT_EXTENDED_STATS_SIGMA;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                "missing" => missing = self.read_missing_number()?,
                "format" => format = Some(self.read_string()?),
                "value_type" | "valueType" => {
                    value_type = Some(self.read_value_type("extended_stats")?);
                }
                "sigma" => {
                    let s = self.read_f64_value("sigma")?;
                    if s < 0.0 {
                        return Err(self.error_at_prev(format!(
                            "[sigma] must be greater than or equal to 0. Found [{s:?}] in [{}]",
                            self.agg_name
                        )));
                    }
                    sigma = s;
                }
                other => {
                    self.other_param(
                        "extended_stats",
                        other,
                        &[VALUES_SOURCE, FORMAT, SCRIPT, &["sigma"]],
                    )?;
                }
            }
        }
        let field = self.field_or_script(field, 0)?;
        Ok(ExtendedStatsSpec {
            field_spec: FieldMetricSpec {
                field,
                missing,
                format,
                value_type,
                script: None,
            },
            sigma,
        })
    }

    fn parse_weighted_avg_body(&mut self, depth: usize) -> QuorixResult<WeightedAvgSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting weighted_avg body")?;
        let mut value: Option<WeightedAvgTerm> = None;
        let mut weight: Option<WeightedAvgTerm> = None;
        let mut format: Option<String> = None;
        let mut value_type: Option<String> = None;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "value" => value = Some(self.parse_weighted_avg_term("value", depth + 1)?),
                "weight" => weight = Some(self.parse_weighted_avg_term("weight", depth + 1)?),
                "format" => format = Some(self.read_string()?),
                "value_type" | "valueType" => {
                    value_type = Some(self.read_value_type("weighted_avg")?);
                }
                other => {
                    self.other_param(
                        "weighted_avg",
                        other,
                        &[&["value", "weight", "format", "value_type", "valueType"]],
                    )?;
                }
            }
        }
        let value = value.ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[weighted_avg] aggregation requires [value]".to_owned(),
        })?;
        let weight = weight.ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[weighted_avg] aggregation requires [weight]".to_owned(),
        })?;
        Ok(WeightedAvgSpec {
            value,
            weight,
            format,
            value_type,
        })
    }

    fn parse_weighted_avg_term(
        &mut self,
        side: &str,
        depth: usize,
    ) -> QuorixResult<WeightedAvgTerm> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting weighted_avg term")?;
        self.value_slot = u32::from(side == "weight");
        let mut field: Option<String> = None;
        let mut missing: Option<f64> = None;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                "missing" => missing = self.read_missing_number()?,
                "script" => {
                    let script = self.parse_script_spec("weighted_avg", depth + 1)?;
                    self.value_source().script = Some(script);
                }
                other => {
                    return Err(names::nested_unknown_field(
                        "weighted_avg",
                        side,
                        "field_config",
                        other,
                        &[&["field", "missing", "script"]],
                    ));
                }
            }
        }
        let slot = self.value_slot;
        self.value_slot = 0;
        let field = match field {
            Some(field) => field,
            None if self.has_value_script(slot) => String::new(),
            None => {
                return Err(names::failed_field(
                    "weighted_avg",
                    side,
                    "illegal_argument_exception",
                    "[field] and [script] cannot both be null.  Please specify one or the other."
                        .to_owned(),
                ));
            }
        };
        Ok(WeightedAvgTerm { field, missing })
    }

    /// `from` or `size` of a `top_hits`; a negative value is an illegal argument.
    fn read_top_hits_count(&mut self, which: &str) -> QuorixResult<usize> {
        let v = self.read_i64_value(&format!("top_hits.{which}"))?;
        usize::try_from(v).map_err(|_| QuorixError::IllegalArgument {
            reason: format!(
                "[{which}] must be greater than or equal to 0. Found [{v}] in [{}]",
                self.agg_name
            ),
        })
    }

    fn read_u64_value(&mut self, field_name: &str) -> QuorixResult<u64> {
        match self.skip_ws() {
            Some(b) if b.is_ascii_digit() => {
                let raw = self.read_number_raw(b)?;
                raw.parse::<u64>().map_err(|_| {
                    self.error_at_prev(format!(
                        "expected non-negative integer for [{field_name}], got [{raw}]"
                    ))
                })
            }
            Some(_) => {
                Err(self.error_at_prev(format!("expected non-negative integer for [{field_name}]")))
            }
            None => Err(self.error(format!("unexpected EOF while reading [{field_name}]"))),
        }
    }

    /// Reads a positive integer bucket count (`size` or `shard_size`), rejecting `<= 0` with an
    /// `x_content_parse_exception` wrapping an `illegal_argument_exception`.
    fn read_positive_size(&mut self, agg: &str, field: &str) -> QuorixResult<usize> {
        let raw = self.read_i64_value(field)?;
        if raw <= 0 {
            return Err(names::failed_field(
                agg,
                field,
                "illegal_argument_exception",
                format!(
                    "[{field}] must be greater than 0. Found [{raw}] in [{}]",
                    self.agg_name
                ),
            ));
        }
        usize::try_from(raw)
            .map_err(|_| self.error_at_prev(format!("[{field}] exceeds platform usize maximum")))
    }

    /// The `offset` of a date histogram: a duration, or milliseconds as a number.
    fn read_offset(&mut self) -> QuorixResult<String> {
        match self.skip_ws() {
            Some(b'"') => self.read_string_after_quote(),
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                Ok(format!("{}ms", self.read_number_raw(b)?))
            }
            Some(_) => Err(self.error_at_prev(
                "expected duration string or integer ms for [date_histogram.offset]",
            )),
            None => Err(self.error("unexpected EOF while reading [date_histogram.offset]")),
        }
    }

    fn read_bool_value(&mut self, field_name: &str) -> QuorixResult<bool> {
        match self.skip_ws() {
            Some(b't') => {
                self.parse_literal_after_first(b"true")?;
                Ok(true)
            }
            Some(b'f') => {
                self.parse_literal_after_first(b"false")?;
                Ok(false)
            }
            Some(_) => Err(self.error_at_prev(format!("expected boolean for [{field_name}]"))),
            None => Err(self.error(format!("unexpected EOF while reading [{field_name}]"))),
        }
    }

    fn read_f64_array(&mut self, field_name: &str, depth: usize) -> QuorixResult<Vec<f64>> {
        self.check_depth(depth)?;
        self.expect_byte(b'[', "`[` starting numeric array")?;
        let mut out = Vec::new();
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
                _ => {
                    return Err(self.error(format!("expected number or `]` in [{field_name}]")));
                }
            }
            first = false;
            out.push(self.read_f64_value(field_name)?);
        }
        Ok(out)
    }

    fn parse_cardinality_body(&mut self, depth: usize) -> QuorixResult<CardinalitySpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting cardinality body")?;
        let mut field: Option<String> = None;
        let mut precision_threshold: usize = DEFAULT_CARDINALITY_PRECISION_THRESHOLD;
        let mut missing: Option<TermsMissing> = None;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                "precision_threshold" => {
                    let raw = self.read_i64_value("precision_threshold")?;
                    if raw < 0 {
                        return Err(self.error_at_prev(format!(
                            "[precisionThreshold] must be greater than or equal to 0. Found [{raw}] in [{}]",
                            self.agg_name
                        )));
                    }
                    let v = raw as u64;
                    let clamped = v.clamp(
                        MIN_CARDINALITY_PRECISION_THRESHOLD as u64,
                        MAX_CARDINALITY_PRECISION_THRESHOLD as u64,
                    );
                    precision_threshold = clamped as usize;
                }
                "missing" => missing = Some(self.noted_missing(|p| p.parse_terms_missing())?),
                "execution_hint" => {
                    self.read_string()?;
                }
                "rehash" => {
                    self.read_u64_value("rehash")?;
                }
                other => {
                    self.other_param(
                        "cardinality",
                        other,
                        &[
                            VALUES_SOURCE,
                            SCRIPT,
                            &["precision_threshold", "execution_hint", "rehash"],
                        ],
                    )?;
                }
            }
        }
        let field = self.field_or_script(field, 0)?;
        Ok(CardinalitySpec {
            field,
            precision_threshold,
            missing,
            script: None,
        })
    }

    fn parse_tdigest_body(&mut self, depth: usize) -> QuorixResult<PercentileMethod> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting tdigest options")?;
        let mut compression = DEFAULT_TDIGEST_COMPRESSION;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "compression" => {
                    let c = self.read_f64_value("tdigest.compression")?;
                    if c < 0.0 {
                        return Err(self.error_at_prev(format!(
                            "[compression] must be greater than or equal to 0. Found [{c:?}]"
                        )));
                    }
                    compression = c;
                }
                other => {
                    return Err(names::nested_unknown_field(
                        &self.agg_type,
                        "tdigest",
                        "tdigest",
                        other,
                        &[&["compression"]],
                    ));
                }
            }
        }
        Ok(PercentileMethod::TDigest { compression })
    }

    fn parse_hdr_body(&mut self, depth: usize) -> QuorixResult<PercentileMethod> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting hdr options")?;
        let mut digits = DEFAULT_HDR_SIGNIFICANT_DIGITS;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "number_of_significant_value_digits" => {
                    let v = self.read_i64_value("hdr.number_of_significant_value_digits")?;
                    if !(0..=i64::from(MAX_HDR_SIGNIFICANT_DIGITS)).contains(&v) {
                        return Err(self.error_at_prev(
                            "[numberOfSignificantValueDigits] must be between 0 and 5",
                        ));
                    }
                    digits = v as u8;
                }
                other => {
                    return Err(names::nested_unknown_field(
                        &self.agg_type,
                        "hdr",
                        "hdr",
                        other,
                        &[&["number_of_significant_value_digits"]],
                    ));
                }
            }
        }
        Ok(PercentileMethod::Hdr {
            number_of_significant_value_digits: digits,
        })
    }

    fn parse_percentiles_body(&mut self, depth: usize) -> QuorixResult<PercentilesSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting percentiles body")?;
        let mut field: Option<String> = None;
        let mut percents: Option<Vec<f64>> = None;
        let mut keyed = true;
        let mut missing: Option<f64> = None;
        let mut method: Option<PercentileMethod> = None;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                "percents" => {
                    let ps = self.read_f64_array("percents", depth + 1)?;
                    if ps.is_empty() {
                        return Err(self.error_at_prev("[percents] must not be empty".to_owned()));
                    }
                    for &p in &ps {
                        if !(0.0..=100.0).contains(&p) {
                            return Err(self.error_at_prev(format!(
                                "[percents] value [{p}] must be within 0..=100"
                            )));
                        }
                    }
                    percents = Some(ps);
                }
                "keyed" => keyed = self.read_bool_value("keyed")?,
                "missing" => missing = self.read_missing_number()?,
                "tdigest" => {
                    if method.is_some() {
                        return Err(QuorixError::IllegalArgument {
                            reason: "Only one percentiles method should be declared.".to_owned(),
                        });
                    }
                    method = Some(self.parse_tdigest_body(depth + 1)?);
                }
                "hdr" => {
                    if method.is_some() {
                        return Err(QuorixError::IllegalArgument {
                            reason: "Only one percentiles method should be declared.".to_owned(),
                        });
                    }
                    method = Some(self.parse_hdr_body(depth + 1)?);
                }
                "value_type" | "valueType" => {
                    self.read_value_type("percentiles")?;
                }
                other => {
                    self.other_param(
                        "percentiles",
                        other,
                        &[
                            VALUES_SOURCE,
                            FORMAT,
                            SCRIPT,
                            &["percents", "keyed", "tdigest", "hdr"],
                        ],
                    )?;
                }
            }
        }
        let field = self.field_or_script(field, 0)?;
        Ok(PercentilesSpec {
            field,
            percents: percents.unwrap_or_else(|| DEFAULT_PERCENTILES.to_vec()),
            keyed,
            missing,
            method: method.unwrap_or_default(),
        })
    }

    fn parse_percentile_ranks_body(&mut self, depth: usize) -> QuorixResult<PercentileRanksSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting percentile_ranks body")?;
        let mut field: Option<String> = None;
        let mut values: Option<Vec<f64>> = None;
        let mut keyed = true;
        let mut missing: Option<f64> = None;
        let mut method: Option<PercentileMethod> = None;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                "values" => values = Some(self.read_f64_array("values", depth + 1)?),
                "keyed" => keyed = self.read_bool_value("keyed")?,
                "missing" => missing = self.read_missing_number()?,
                "tdigest" => {
                    if method.is_some() {
                        return Err(QuorixError::IllegalArgument {
                            reason: "Only one percentiles method should be declared.".to_owned(),
                        });
                    }
                    method = Some(self.parse_tdigest_body(depth + 1)?);
                }
                "hdr" => {
                    if method.is_some() {
                        return Err(QuorixError::IllegalArgument {
                            reason: "Only one percentiles method should be declared.".to_owned(),
                        });
                    }
                    method = Some(self.parse_hdr_body(depth + 1)?);
                }
                "value_type" | "valueType" => {
                    self.read_value_type("percentile_ranks")?;
                }
                other => {
                    self.other_param(
                        "percentile_ranks",
                        other,
                        &[
                            VALUES_SOURCE,
                            FORMAT,
                            SCRIPT,
                            &["values", "keyed", "tdigest", "hdr"],
                        ],
                    )?;
                }
            }
        }
        let field = self.field_or_script(field, 0)?;
        let values = values.ok_or_else(|| {
            self.error_at_prev("[percentile_ranks] aggregation requires [values]")
        })?;
        Ok(PercentileRanksSpec {
            field,
            values,
            keyed,
            missing,
            method: method.unwrap_or_default(),
        })
    }

    fn parse_terms_body(&mut self, depth: usize) -> QuorixResult<TermsAggSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting terms aggregation body")?;
        let mut field: Option<String> = None;
        let mut size: usize = DEFAULT_TERMS_SIZE;
        let mut shard_size: Option<usize> = None;
        let mut min_doc_count: u64 = DEFAULT_TERMS_MIN_DOC_COUNT;
        let mut shard_min_doc_count: Option<u64> = None;
        let mut show_term_doc_count_error = false;
        let mut order: Vec<TermsOrderCriterion> = Vec::new();
        let mut include: Option<TermsFilter> = None;
        let mut exclude: Option<TermsFilter> = None;
        let mut missing: Option<TermsMissing> = None;
        let mut collect_mode = TermsCollectMode::Auto;
        let mut global_ordinals = false;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                "size" => {
                    size = self.read_positive_size("terms", "size")?;
                }
                "shard_size" => {
                    shard_size = Some(self.read_positive_size("terms", "shard_size")?);
                }
                "min_doc_count" => min_doc_count = self.read_u64_value("min_doc_count")?,
                "shard_min_doc_count" => {
                    shard_min_doc_count = Some(self.read_u64_value("shard_min_doc_count")?);
                }
                "show_term_doc_count_error" => {
                    show_term_doc_count_error =
                        self.read_bool_value("show_term_doc_count_error")?;
                }
                "order" => order = self.parse_terms_order("terms", depth + 1)?,
                "include" => include = Some(self.parse_terms_filter("include", depth + 1)?),
                "exclude" => exclude = Some(self.parse_terms_filter("exclude", depth + 1)?),
                "missing" => missing = Some(self.noted_missing(|p| p.parse_terms_missing())?),
                "execution_hint" => {
                    let hint = self.read_string()?;
                    if !matches!(hint.as_str(), "map" | "global_ordinals") {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "Unknown `execution_hint`: [{hint}], expected any of [map, global_ordinals]"
                            ),
                        });
                    }
                    global_ordinals = hint == "global_ordinals";
                }
                "collect_mode" => {
                    let s = self.read_string()?;
                    collect_mode = match s.as_str() {
                        "auto" => TermsCollectMode::Auto,
                        "depth_first" => TermsCollectMode::DepthFirst,
                        "breadth_first" => TermsCollectMode::BreadthFirst,
                        other => {
                            return Err(self.error_at_prev(format!(
                                "invalid [collect_mode] value [{other}]; expected `depth_first`, `breadth_first`, or `auto`"
                            )));
                        }
                    };
                }
                other => {
                    self.other_param(
                        "terms",
                        other,
                        &[
                            VALUES_SOURCE,
                            FORMAT,
                            SCRIPT,
                            &[
                                "show_term_doc_count_error",
                                "shard_size",
                                "min_doc_count",
                                "shard_min_doc_count",
                                "size",
                                "execution_hint",
                                "collect_mode",
                                "order",
                                "include",
                                "exclude",
                            ],
                        ],
                    )?;
                }
            }
        }

        if matches!(include, Some(TermsFilter::Partition { .. })) && exclude.is_some() {
            return Err(QuorixError::IllegalArgument {
                reason: "Cannot specify any excludes when using a partition-based include"
                    .to_owned(),
            });
        }
        // `include` and `exclude` must both be a regular expression or both be a value list.
        if let (Some(inc), Some(exc)) = (&include, &exclude)
            && matches!(inc, TermsFilter::Pattern(_)) != matches!(exc, TermsFilter::Pattern(_))
        {
            return Err(self.error_at_prev(
                "__x_content_parse: [terms] failed to parse field [exclude]".to_owned(),
            ));
        }

        let field = self.field_or_script(field, 0)?;
        Ok(TermsAggSpec {
            field,
            size,
            shard_size,
            min_doc_count,
            shard_min_doc_count,
            show_term_doc_count_error,
            order,
            include,
            exclude,
            missing,
            collect_mode,
            script: None,
            global_ordinals,
        })
    }

    fn parse_terms_order(
        &mut self,
        agg_name: &str,
        depth: usize,
    ) -> QuorixResult<Vec<TermsOrderCriterion>> {
        self.check_depth(depth)?;
        let mut criteria = Vec::new();
        match self.peek_ws() {
            Some(b'{') => {
                self.parse_terms_order_object(agg_name, &mut criteria, depth + 1)?;
            }
            Some(b'[') => {
                self.parser.read.eat(1);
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
                        Some(b'{') if first => {}
                        _ => return Err(self.error("expected order object or `]`")),
                    }
                    first = false;
                    self.parse_terms_order_object(agg_name, &mut criteria, depth + 1)?;
                }
            }
            Some(_) => {
                return Err(self.error("[order] must be an object or array of objects"));
            }
            None => return Err(self.error("unexpected EOF while reading [order]")),
        }
        Ok(criteria)
    }

    fn parse_terms_order_object(
        &mut self,
        agg_name: &str,
        out: &mut Vec<TermsOrderCriterion>,
        depth: usize,
    ) -> QuorixResult<()> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting order object")?;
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
                _ => return Err(self.error("expected order key or `}`")),
            }
            first = false;
            let key_str = self.read_string()?;
            self.expect_colon()?;
            let dir_str = self.read_string()?;
            let dir = match dir_str.as_str() {
                "asc" => TermsOrderDir::Asc,
                "desc" => TermsOrderDir::Desc,
                other => {
                    return Err(self.error_at_prev(format!(
                        "invalid sort direction [{other}] in [terms.order]; expected `asc` or `desc`"
                    )));
                }
            };
            let key = match key_str.as_str() {
                "_count" => TermsOrderKey::Count,
                "_key" | "_term" | "_time" => TermsOrderKey::Key,
                other => {
                    crate::bucket_order::check_path(other).map_err(|reason| {
                        names::failed_field(
                            agg_name,
                            "order",
                            "aggregation_execution_exception",
                            reason,
                        )
                    })?;
                    TermsOrderKey::SubAgg(other.to_owned())
                }
            };
            out.push(TermsOrderCriterion::new(key, dir));
        }
    }

    fn parse_terms_filter(&mut self, field_name: &str, depth: usize) -> QuorixResult<TermsFilter> {
        self.check_depth(depth)?;
        match self.skip_ws() {
            Some(b'"') => {
                let pattern = self.read_string_after_quote()?;
                regex::Regex::new(&pattern).map_err(|e| {
                    self.error_at_prev(format!("invalid regex in [terms.{field_name}]: {e}"))
                })?;
                Ok(TermsFilter::Pattern(pattern))
            }
            Some(b'{') if field_name == "include" => {
                let mut partition: Option<u64> = None;
                let mut num_partitions: Option<u64> = None;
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
                        _ => return Err(self.error("expected field key or `}` in [include]")),
                    }
                    first = false;
                    let key = self.read_string()?;
                    self.expect_colon()?;
                    match key.as_str() {
                        "partition" => partition = Some(self.read_u64_value("partition")?),
                        "num_partitions" => {
                            num_partitions = Some(self.read_u64_value("num_partitions")?);
                        }
                        other => {
                            return Err(self.error_at_prev(format!(
                                "Unknown parameter in Include/Exclude clause: {other}"
                            )));
                        }
                    }
                }
                let partition = partition.ok_or_else(|| QuorixError::IllegalArgument {
                    reason: "Missing [partition] parameter for partition-based include".to_owned(),
                })?;
                let num_partitions =
                    num_partitions.ok_or_else(|| QuorixError::IllegalArgument {
                        reason: "Missing [num_partitions] parameter for partition-based include"
                            .to_owned(),
                    })?;
                if num_partitions == 0 || partition >= num_partitions {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "Partition must be >=0 and < numPartition which is {num_partitions}"
                        ),
                    });
                }
                let (Ok(partition), Ok(num_partitions)) =
                    (u32::try_from(partition), u32::try_from(num_partitions))
                else {
                    return Err(QuorixError::IllegalArgument {
                        reason: "[num_partitions] is too large".to_owned(),
                    });
                };
                Ok(TermsFilter::Partition {
                    partition,
                    num_partitions,
                })
            }
            Some(b'[') => {
                let mut values = Vec::new();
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
                        _ => {
                            return Err(self
                                .error(format!("expected value or `]` in [terms.{field_name}]")));
                        }
                    }
                    first = false;
                    let val = match self.skip_ws() {
                        Some(b'"') => self.read_string_after_quote()?,
                        Some(b't') => {
                            self.parse_literal_after_first(b"true")?;
                            "true".to_owned()
                        }
                        Some(b'f') => {
                            self.parse_literal_after_first(b"false")?;
                            "false".to_owned()
                        }
                        Some(b) if b == b'-' || b.is_ascii_digit() => self.read_number_raw(b)?,
                        Some(_) => {
                            return Err(self.error_at_prev(format!(
                                "expected string, number, or boolean in [terms.{field_name}] array"
                            )));
                        }
                        None => {
                            return Err(
                                self.error(format!("unexpected EOF in [terms.{field_name}] array"))
                            );
                        }
                    };
                    values.push(val);
                }
                Ok(TermsFilter::Values(values))
            }
            Some(_) => Err(self.error_at_prev(format!(
                "[terms.{field_name}] must be a regex string or array of values"
            ))),
            None => Err(self.error(format!("unexpected EOF while reading [terms.{field_name}]"))),
        }
    }

    fn parse_terms_missing(&mut self) -> QuorixResult<TermsMissing> {
        match self.skip_ws() {
            Some(b'"') => Ok(TermsMissing::String(self.read_string_after_quote()?)),
            Some(b't') => {
                self.parse_literal_after_first(b"true")?;
                Ok(TermsMissing::Bool(true))
            }
            Some(b'f') => {
                self.parse_literal_after_first(b"false")?;
                Ok(TermsMissing::Bool(false))
            }
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                let raw = self.read_number_raw(b)?;
                if let Ok(i) = raw.parse::<i64>() {
                    Ok(TermsMissing::Integer(i))
                } else {
                    let f = raw.parse::<f64>().map_err(|_| {
                        self.error_at_prev(format!("invalid numeric value [{raw}] for [missing]"))
                    })?;
                    Ok(TermsMissing::Float(f))
                }
            }
            Some(_) => {
                Err(self.error_at_prev("[terms.missing] must be a string, number, or boolean"))
            }
            None => Err(self.error("unexpected EOF while reading [terms.missing]")),
        }
    }

    /// Like [`Self::read_date_bound`], but a JSON `null` means no bound.
    fn read_optional_date_bound(&mut self, field_name: &str) -> QuorixResult<Option<DateBound>> {
        if self.peek_ws() == Some(b'n') {
            self.parser.read.eat(1);
            self.parse_literal_after_first(b"null")?;
            return Ok(None);
        }
        self.read_date_bound(field_name).map(Some)
    }

    fn read_date_bound(&mut self, field_name: &str) -> QuorixResult<DateBound> {
        match self.skip_ws() {
            Some(b'"') => Ok(DateBound::Expression(self.read_string_after_quote()?)),
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                let raw = self.read_number_raw(b)?;
                if let Ok(ms) = raw.parse::<i64>() {
                    Ok(DateBound::EpochMillis(ms))
                } else {
                    let f = raw.parse::<f64>().map_err(|_| {
                        self.error_at_prev(format!("invalid date value [{raw}] for [{field_name}]"))
                    })?;
                    if !f.is_finite() {
                        return Err(self.error_at_prev(format!("[{field_name}] must be finite")));
                    }
                    Ok(DateBound::EpochMillis(f as i64))
                }
            }
            Some(_) => Err(self.error_at_prev(format!(
                "expected epoch millis or date string for [{field_name}]"
            ))),
            None => Err(self.error(format!("unexpected EOF while reading [{field_name}]"))),
        }
    }

    fn parse_f64_bounds(&mut self, field_name: &str, depth: usize) -> QuorixResult<Bounds<f64>> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting bounds object")?;
        let mut min: Option<f64> = None;
        let mut max: Option<f64> = None;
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
                    return Err(
                        self.error(format!("expected `min`/`max` or `}}` in [{field_name}]"))
                    );
                }
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "min" => min = Some(self.read_f64_value("min")?),
                "max" => max = Some(self.read_f64_value("max")?),
                other => {
                    return Err(names::nested_unknown_field(
                        &self.agg_type,
                        field_name,
                        "double_bounds",
                        other,
                        &[&["min", "max"]],
                    ));
                }
            }
        }
        Ok(Bounds::new(
            min.unwrap_or(f64::NEG_INFINITY),
            max.unwrap_or(f64::INFINITY),
        ))
    }

    fn parse_date_bounds(
        &mut self,
        field_name: &str,
        depth: usize,
    ) -> QuorixResult<Bounds<DateBound>> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting date bounds object")?;
        let mut min: Option<DateBound> = None;
        let mut max: Option<DateBound> = None;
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
                    return Err(
                        self.error(format!("expected `min`/`max` or `}}` in [{field_name}]"))
                    );
                }
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "min" => min = Some(self.read_date_bound("min")?),
                "max" => max = Some(self.read_date_bound("max")?),
                other => {
                    return Err(names::nested_unknown_field(
                        &self.agg_type,
                        field_name,
                        "bounds",
                        other,
                        &[&["min", "max"]],
                    ));
                }
            }
        }
        Ok(Bounds::new(
            min.unwrap_or(DateBound::Unbounded),
            max.unwrap_or(DateBound::Unbounded),
        ))
    }

    fn parse_histogram_body(&mut self, depth: usize) -> QuorixResult<HistogramSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting histogram body")?;
        let mut field: Option<String> = None;
        let mut interval: Option<f64> = None;
        let mut offset: f64 = 0.0;
        let mut min_doc_count: u64 = 0;
        let mut extended_bounds: Option<Bounds<f64>> = None;
        let mut hard_bounds: Option<Bounds<f64>> = None;
        let mut keyed = false;
        let mut missing: Option<f64> = None;
        let mut order: Vec<TermsOrderCriterion> = Vec::new();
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                "interval" => {
                    let v = self.read_f64_value("interval")?;
                    if v <= 0.0 {
                        return Err(self.error_at_prev("[histogram.interval] must be > 0"));
                    }
                    interval = Some(v);
                }
                "offset" => offset = self.read_f64_value("offset")?,
                "min_doc_count" => min_doc_count = self.read_u64_value("min_doc_count")?,
                "extended_bounds" => {
                    extended_bounds = Some(self.parse_f64_bounds("extended_bounds", depth + 1)?);
                }
                "hard_bounds" => {
                    hard_bounds = Some(self.parse_f64_bounds("hard_bounds", depth + 1)?);
                }
                "keyed" => keyed = self.read_bool_value("keyed")?,
                "missing" => missing = self.read_missing_number()?,
                "order" => order = self.parse_terms_order("histogram", depth + 1)?,
                other => {
                    self.other_param(
                        "histogram",
                        other,
                        &[
                            VALUES_SOURCE,
                            FORMAT,
                            SCRIPT,
                            &[
                                "interval",
                                "offset",
                                "keyed",
                                "min_doc_count",
                                "extended_bounds",
                                "hard_bounds",
                                "order",
                            ],
                        ],
                    )?;
                }
            }
        }

        let field = self.field_or_script(field, 0)?;
        let interval = interval.ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[histogram] aggregation requires [interval]".to_owned(),
        })?;
        Ok(HistogramSpec {
            field,
            interval,
            offset,
            min_doc_count,
            extended_bounds,
            hard_bounds,
            script: None,
            keyed,
            missing,
            order,
        })
    }

    fn parse_date_histogram_body(&mut self, depth: usize) -> QuorixResult<DateHistogramSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting date_histogram body")?;
        let mut field: Option<String> = None;
        let mut fixed_interval: Option<FixedInterval> = None;
        let mut calendar_interval: Option<CalendarInterval> = None;
        let mut time_zone: Option<String> = None;
        let mut offset: Option<String> = None;
        let mut min_doc_count: u64 = 0;
        let mut extended_bounds: Option<Bounds<DateBound>> = None;
        let mut hard_bounds: Option<Bounds<DateBound>> = None;
        let mut format: Option<String> = None;
        let mut keyed = false;
        let mut missing: Option<DateBound> = None;
        let mut order: Vec<TermsOrderCriterion> = Vec::new();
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                "fixed_interval" => {
                    let s = self.read_string()?;
                    fixed_interval = Some(FixedInterval::parse(&s).ok_or_else(|| {
                        self.error_at_prev(format!(
                            "invalid [fixed_interval] value [{s}] in [date_histogram]"
                        ))
                    })?);
                }
                "calendar_interval" => {
                    let s = self.read_string()?;
                    calendar_interval = Some(CalendarInterval::parse(&s).ok_or_else(|| {
                        self.error_at_prev(format!(
                            "invalid [calendar_interval] value [{s}] in [date_histogram]"
                        ))
                    })?);
                }
                "interval" => {
                    // Deprecated OpenSearch/ES alias for `calendar_interval` / `fixed_interval`.
                    let s = self.read_string()?;
                    if let Some(cal) = CalendarInterval::parse(&s) {
                        calendar_interval = Some(cal);
                    } else if let Some(fixed) = FixedInterval::parse(&s) {
                        fixed_interval = Some(fixed);
                    } else {
                        return Err(self.error_at_prev(format!(
                            "invalid [interval] value [{s}] in [date_histogram]"
                        )));
                    }
                }
                "time_zone" => time_zone = Some(self.read_string()?),
                "offset" => offset = Some(self.read_offset()?),
                "min_doc_count" => min_doc_count = self.read_u64_value("min_doc_count")?,
                "extended_bounds" => {
                    extended_bounds = Some(self.parse_date_bounds("extended_bounds", depth + 1)?);
                }
                "hard_bounds" => {
                    hard_bounds = Some(self.parse_date_bounds("hard_bounds", depth + 1)?);
                }
                "format" => format = Some(self.read_date_format()?),
                "keyed" => keyed = self.read_bool_value("keyed")?,
                "missing" => missing = Some(self.noted_missing(|p| p.read_date_bound("missing"))?),
                "order" => order = self.parse_terms_order("date_histogram", depth + 1)?,
                other => {
                    self.other_param(
                        "date_histogram",
                        other,
                        &[
                            VALUES_SOURCE,
                            FORMAT,
                            SCRIPT,
                            TIME_ZONE,
                            &[
                                "interval",
                                "calendar_interval",
                                "fixed_interval",
                                "offset",
                                "keyed",
                                "min_doc_count",
                                "extended_bounds",
                                "hard_bounds",
                                "order",
                            ],
                        ],
                    )?;
                }
            }
        }

        let field = self.field_or_script(field, 0)?;
        // A missing interval is refused on the shards, see `check_date_formats`.
        if fixed_interval.is_some() && calendar_interval.is_some() {
            return Err(self.error_at_prev(
                "[date_histogram] cannot specify both [fixed_interval] and [calendar_interval]",
            ));
        }

        Ok(DateHistogramSpec {
            field,
            fixed_interval,
            calendar_interval,
            time_zone,
            offset,
            min_doc_count,
            extended_bounds,
            hard_bounds,
            format,
            keyed,
            missing,
            order,
        })
    }

    fn parse_auto_date_histogram_body(
        &mut self,
        depth: usize,
    ) -> QuorixResult<AutoDateHistogramSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting auto_date_histogram body")?;
        let mut field: Option<String> = None;
        let mut buckets: usize = DEFAULT_AUTO_DATE_HISTOGRAM_BUCKETS;
        let mut minimum_interval: Option<CalendarInterval> = None;
        let mut time_zone: Option<String> = None;
        let mut format: Option<String> = None;
        let mut missing: Option<DateBound> = None;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                "buckets" => {
                    let v = self.read_u64_value("buckets")?;
                    if v == 0 {
                        return Err(
                            self.error_at_prev("[auto_date_histogram.buckets] must be >= 1")
                        );
                    }
                    buckets = usize::try_from(v).map_err(|_| {
                        self.error_at_prev("[buckets] exceeds platform usize maximum")
                    })?;
                }
                "minimum_interval" => {
                    let s = self.read_string()?;
                    let allowed = matches!(
                        s.as_str(),
                        "second" | "minute" | "hour" | "day" | "month" | "year"
                    );
                    minimum_interval = CalendarInterval::parse(&s).filter(|_| allowed);
                    if minimum_interval.is_none() {
                        return Err(self.error_at_prev(
                            "minimum_interval must be one of [[year, minute, hour, day, month, second]]",
                        ));
                    }
                }
                "time_zone" => time_zone = Some(self.read_string()?),
                "format" => format = Some(self.read_date_format()?),
                "missing" => missing = Some(self.noted_missing(|p| p.read_date_bound("missing"))?),
                other => {
                    self.other_param(
                        "auto_date_histogram",
                        other,
                        &[
                            VALUES_SOURCE,
                            FORMAT,
                            SCRIPT,
                            TIME_ZONE,
                            &["buckets", "minimum_interval"],
                        ],
                    )?;
                }
            }
        }

        let field = self.field_or_script(field, 0)?;
        Ok(AutoDateHistogramSpec {
            field,
            buckets,
            minimum_interval,
            time_zone,
            format,
            missing,
        })
    }

    fn parse_range_body(&mut self, depth: usize) -> QuorixResult<RangeSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting range body")?;
        let mut field: Option<String> = None;
        let mut ranges: Option<Vec<NumericRangeEntry>> = None;
        let mut keyed = false;
        let mut missing: Option<f64> = None;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                "ranges" => {
                    self.expect_byte(b'[', "`[` starting ranges array")?;
                    let mut list = Vec::new();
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
                            Some(b'{') if arr_first => {}
                            _ => return Err(self.error("expected range object or `]`")),
                        }
                        arr_first = false;
                        self.expect_byte(b'{', "`{` starting range entry")?;
                        let mut entry_key: Option<String> = None;
                        let mut from: Option<f64> = None;
                        let mut to: Option<f64> = None;
                        let mut e_first = true;
                        loop {
                            match self.peek_ws() {
                                Some(b'}') => {
                                    self.parser.read.eat(1);
                                    break;
                                }
                                Some(b',') if !e_first => {
                                    self.parser.read.eat(1);
                                }
                                Some(b'"') if e_first => {}
                                _ => return Err(self.error("expected range entry key or `}`")),
                            }
                            e_first = false;
                            let k = self.read_string()?;
                            self.expect_colon()?;
                            match k.as_str() {
                                "key" => entry_key = Some(self.read_string()?),
                                "from" => from = self.read_nullable_f64("from")?,
                                "to" => to = self.read_nullable_f64("to")?,
                                other => {
                                    return Err(names::nested_unknown_field(
                                        "range",
                                        "ranges",
                                        "range",
                                        other,
                                        &[&["key", "from", "to"]],
                                    ));
                                }
                            }
                        }
                        list.push(NumericRangeEntry {
                            key: entry_key,
                            from,
                            to,
                        });
                    }
                    ranges = Some(list);
                }
                "keyed" => keyed = self.read_bool_value("keyed")?,
                "missing" => missing = self.read_missing_number()?,
                other => {
                    self.other_param(
                        "range",
                        other,
                        &[VALUES_SOURCE, FORMAT, SCRIPT, &["keyed", "ranges"]],
                    )?;
                }
            }
        }

        let field = self.field_or_script(field, 0)?;
        // No ranges is refused when a shard builds the aggregation.
        let ranges = ranges.unwrap_or_default();
        // OpenSearch sorts the ranges by (`from`, `to`) before building buckets; a missing `from`
        // sorts first and a missing `to` last. The sort is stable and uses the IEEE total order.
        let mut ranges = ranges;
        ranges.sort_by(|a, b| {
            a.from
                .unwrap_or(f64::NEG_INFINITY)
                .total_cmp(&b.from.unwrap_or(f64::NEG_INFINITY))
                .then_with(|| {
                    a.to.unwrap_or(f64::INFINITY)
                        .total_cmp(&b.to.unwrap_or(f64::INFINITY))
                })
        });
        Ok(RangeSpec {
            field,
            ranges,
            keyed,
            missing,
        })
    }

    fn parse_date_range_body(&mut self, depth: usize) -> QuorixResult<DateRangeSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting date_range body")?;
        let mut field: Option<String> = None;
        let mut ranges: Option<Vec<DateRangeEntry>> = None;
        let mut time_zone: Option<String> = None;
        let mut format: Option<String> = None;
        let mut keyed = false;
        let mut missing: Option<DateBound> = None;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                "ranges" => {
                    self.expect_byte(b'[', "`[` starting date_range ranges array")?;
                    let mut list = Vec::new();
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
                            Some(b'{') if arr_first => {}
                            _ => return Err(self.error("expected date range object or `]`")),
                        }
                        arr_first = false;
                        self.expect_byte(b'{', "`{` starting date range entry")?;
                        let mut entry_key: Option<String> = None;
                        let mut from: Option<DateBound> = None;
                        let mut to: Option<DateBound> = None;
                        let mut e_first = true;
                        loop {
                            match self.peek_ws() {
                                Some(b'}') => {
                                    self.parser.read.eat(1);
                                    break;
                                }
                                Some(b',') if !e_first => {
                                    self.parser.read.eat(1);
                                }
                                Some(b'"') if e_first => {}
                                _ => return Err(self.error("expected date range entry key or `}`")),
                            }
                            e_first = false;
                            let k = self.read_string()?;
                            self.expect_colon()?;
                            match k.as_str() {
                                "key" => entry_key = Some(self.read_string()?),
                                "from" => from = self.read_optional_date_bound("from")?,
                                "to" => to = self.read_optional_date_bound("to")?,
                                other => {
                                    return Err(names::nested_unknown_field(
                                        "date_range",
                                        "ranges",
                                        "range",
                                        other,
                                        &[&["key", "from", "to"]],
                                    ));
                                }
                            }
                        }
                        list.push(DateRangeEntry {
                            key: entry_key,
                            from,
                            to,
                        });
                    }
                    ranges = Some(list);
                }
                "time_zone" => time_zone = Some(self.read_string()?),
                "format" => format = Some(self.read_date_format()?),
                "keyed" => keyed = self.read_bool_value("keyed")?,
                "missing" => missing = Some(self.noted_missing(|p| p.read_date_bound("missing"))?),
                other => {
                    self.other_param(
                        "date_range",
                        other,
                        &[
                            VALUES_SOURCE,
                            FORMAT,
                            SCRIPT,
                            TIME_ZONE,
                            &["keyed", "ranges"],
                        ],
                    )?;
                }
            }
        }

        let field = self.field_or_script(field, 0)?;
        // No ranges is refused when a shard builds the aggregation.
        let ranges = ranges.unwrap_or_default();
        Ok(DateRangeSpec {
            field,
            ranges,
            time_zone,
            format,
            keyed,
            missing,
        })
    }

    fn parse_ip_range_body(&mut self, depth: usize) -> QuorixResult<IpRangeSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting ip_range body")?;
        let mut field: Option<String> = None;
        let mut ranges: Option<Vec<IpRangeEntry>> = None;
        let mut keyed = false;
        let mut missing: Option<String> = None;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                "ranges" => {
                    // A single object stands for a list of one.
                    let single = self.peek_ws() == Some(b'{');
                    if !single {
                        self.expect_byte(b'[', "`[` starting ip_range ranges array")?;
                    }
                    let mut list = Vec::new();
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
                            Some(b'{') if arr_first => {}
                            _ => return Err(self.error("expected ip range object or `]`")),
                        }
                        arr_first = false;
                        self.expect_byte(b'{', "`{` starting ip range entry")?;
                        let mut entry_key: Option<String> = None;
                        let mut mask: Option<String> = None;
                        let mut from: Option<String> = None;
                        let mut to: Option<String> = None;
                        let mut e_first = true;
                        loop {
                            match self.peek_ws() {
                                Some(b'}') => {
                                    self.parser.read.eat(1);
                                    break;
                                }
                                Some(b',') if !e_first => {
                                    self.parser.read.eat(1);
                                }
                                Some(b'"') if e_first => {}
                                _ => return Err(self.error("expected ip range entry key or `}`")),
                            }
                            e_first = false;
                            let k = self.read_string()?;
                            self.expect_colon()?;
                            match k.as_str() {
                                "key" => entry_key = Some(self.read_string()?),
                                "mask" => mask = Some(self.read_string()?),
                                "from" => from = self.read_nullable_string()?,
                                "to" => to = self.read_nullable_string()?,
                                other => {
                                    return Err(names::parsing(format!(
                                        "Unexpected ip range parameter: [{other}]"
                                    )));
                                }
                            }
                        }
                        if mask.is_some() && (from.is_some() || to.is_some()) {
                            return Err(self.error_at_prev(
                                "[ip_range.ranges] entry cannot specify both [mask] and [from]/[to]",
                            ));
                        }
                        if mask.is_none() && from.is_none() && to.is_none() {
                            return Err(self.error_at_prev(
                                "[ip_range.ranges] entry requires [mask] or at least one of [from]/[to]",
                            ));
                        }
                        list.push(IpRangeEntry {
                            key: entry_key,
                            mask,
                            from,
                            to,
                        });
                        if single {
                            break;
                        }
                    }
                    ranges = Some(list);
                }
                "keyed" => keyed = self.read_bool_value("keyed")?,
                "missing" => missing = Some(self.read_string()?),
                other => {
                    self.other_param("ip_range", other, &[VALUES_SOURCE, &["keyed", "ranges"]])?;
                }
            }
        }

        let field = self.field_or_script(field, 0)?;
        // No ranges is refused when a shard builds the aggregation.
        let ranges = ranges.unwrap_or_default();
        Ok(IpRangeSpec {
            field,
            ranges,
            keyed,
            missing,
        })
    }

    // --------------------------------------------------------------------------------------------
    // Pipeline Aggregation Parsers
    // --------------------------------------------------------------------------------------------

    fn parse_gap_policy(&mut self, _agg_type: &str) -> QuorixResult<GapPolicy> {
        let s = self.read_string()?;
        match s.as_str() {
            "skip" => Ok(GapPolicy::Skip),
            "insert_zeros" => Ok(GapPolicy::InsertZeros),
            other => Err(self.error_at_prev(format!(
                "Invalid gap policy: [{other}], accepted values: [insert_zeros, skip]"
            ))),
        }
    }

    fn parse_sibling_pipeline_body(
        &mut self,
        agg_type: &str,
        depth: usize,
    ) -> QuorixResult<SiblingPipelineSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting pipeline aggregation body")?;
        let mut buckets_path: Option<String> = None;
        let mut gap_policy = GapPolicy::Skip;
        let mut format: Option<String> = None;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "buckets_path" => buckets_path = Some(self.read_string()?),
                "gap_policy" => gap_policy = self.parse_gap_policy(agg_type)?,
                "format" => format = Some(self.read_string()?),
                other => {
                    return Err(self.unexpected_token(other));
                }
            }
        }
        let buckets_path = buckets_path.ok_or_else(|| {
            names::parsing(format!(
                "Missing required field [buckets_path] for aggregation [{}]",
                self.agg_name
            ))
        })?;
        Ok(SiblingPipelineSpec {
            buckets_path,
            gap_policy,
            format,
        })
    }

    fn parse_extended_stats_bucket_body(
        &mut self,
        depth: usize,
    ) -> QuorixResult<ExtendedStatsBucketSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting extended_stats_bucket body")?;
        let mut buckets_path: Option<String> = None;
        let mut gap_policy = GapPolicy::Skip;
        let mut format: Option<String> = None;
        let mut sigma = DEFAULT_EXTENDED_STATS_BUCKET_SIGMA;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "buckets_path" => buckets_path = Some(self.read_string()?),
                "gap_policy" => gap_policy = self.parse_gap_policy("extended_stats_bucket")?,
                "format" => format = Some(self.read_string()?),
                "sigma" => {
                    let s = self.read_f64_value("sigma")?;
                    if s < 0.0 {
                        return Err(self.error_at_prev(format!(
                            "[sigma] must be greater than or equal to 0. Found [{s:?}] in [{}]",
                            self.agg_name
                        )));
                    }
                    sigma = s;
                }
                other => {
                    return Err(self.unexpected_token(other));
                }
            }
        }
        let buckets_path = buckets_path.ok_or_else(|| {
            names::parsing(format!(
                "Missing required field [buckets_path] for aggregation [{}]",
                self.agg_name
            ))
        })?;
        Ok(ExtendedStatsBucketSpec {
            buckets_path,
            gap_policy,
            format,
            sigma,
        })
    }

    fn parse_percentiles_bucket_body(
        &mut self,
        depth: usize,
    ) -> QuorixResult<PercentilesBucketSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting percentiles_bucket body")?;
        let mut buckets_path: Option<String> = None;
        let mut gap_policy = GapPolicy::Skip;
        let mut format: Option<String> = None;
        let mut percents = DEFAULT_PERCENTILES.to_vec();
        let mut keyed = true;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "buckets_path" => buckets_path = Some(self.read_string()?),
                "gap_policy" => gap_policy = self.parse_gap_policy("percentiles_bucket")?,
                "format" => format = Some(self.read_string()?),
                "percents" => {
                    let vals = self.read_f64_array("percents", depth + 1)?;
                    for &p in &vals {
                        if !(0.0..=100.0).contains(&p) {
                            return Err(self.error_at_prev(format!(
                                "percentile [{p}] must be between 0 and 100"
                            )));
                        }
                    }
                    percents = vals;
                }
                "keyed" => keyed = self.read_bool_value("keyed")?,
                other => {
                    return Err(self.unexpected_token(other));
                }
            }
        }
        let buckets_path = buckets_path.ok_or_else(|| {
            names::parsing(format!(
                "Missing required field [buckets_path] for aggregation [{}]",
                self.agg_name
            ))
        })?;
        Ok(PercentilesBucketSpec {
            buckets_path,
            gap_policy,
            format,
            percents,
            keyed,
        })
    }

    fn parse_bucket_sort_entry(&mut self, depth: usize) -> QuorixResult<TermsOrderCriterion> {
        self.check_depth(depth)?;
        if self.peek_ws() == Some(b'"') {
            let name = self.read_string()?;
            let key = match name.as_str() {
                "_count" => TermsOrderKey::Count,
                "_key" => TermsOrderKey::Key,
                _ => TermsOrderKey::SubAgg(name),
            };
            return Ok(TermsOrderCriterion::new(key, TermsOrderDir::Asc));
        }
        self.expect_byte(b'{', "`{` starting bucket_sort sort entry")?;
        let key_name = self.read_string()?;
        self.expect_colon()?;
        let dir = match self.peek_ws() {
            Some(b'"') => {
                let s = self.read_string()?;
                match s.as_str() {
                    "asc" => TermsOrderDir::Asc,
                    "desc" => TermsOrderDir::Desc,
                    other => {
                        return Err(self.error_at_prev(format!(
                            "invalid sort order [{other}]; expected asc or desc"
                        )));
                    }
                }
            }
            Some(b'{') => {
                self.parser.read.eat(1);
                let mut order = TermsOrderDir::Asc;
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
                        _ => return Err(self.error("expected `order` or `}` in sort object")),
                    }
                    inner_first = false;
                    let k = self.read_string()?;
                    self.expect_colon()?;
                    match k.as_str() {
                        "order" => {
                            let s = self.read_string()?;
                            order = match s.as_str() {
                                "asc" => TermsOrderDir::Asc,
                                "desc" => TermsOrderDir::Desc,
                                other => {
                                    return Err(self.error_at_prev(format!(
                                        "invalid sort order [{other}]; expected asc or desc"
                                    )));
                                }
                            };
                        }
                        other => {
                            if names::FIELD_SORT.contains(&other) {
                                return Err(names::unsupported("bucket_sort", other));
                            }
                            return Err(names::nested_unknown_field(
                                "bucket_sort",
                                "sort",
                                "field_sort",
                                other,
                                &[names::FIELD_SORT],
                            ));
                        }
                    }
                }
                order
            }
            _ => {
                return Err(
                    self.error("expected sort order string or object in [bucket_sort.sort]")
                );
            }
        };
        self.expect_byte(b'}', "`}` closing bucket_sort sort entry")?;
        let key = match key_name.as_str() {
            "_count" => TermsOrderKey::Count,
            "_key" => TermsOrderKey::Key,
            _ => TermsOrderKey::SubAgg(key_name),
        };
        Ok(TermsOrderCriterion::new(key, dir))
    }

    fn parse_bucket_sort_body(&mut self, depth: usize) -> QuorixResult<BucketSortSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting bucket_sort body")?;
        let mut sort = Vec::new();
        let mut from = 0_usize;
        let mut size: Option<usize> = None;
        let mut gap_policy = GapPolicy::Skip;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "sort" => match self.peek_ws() {
                    Some(b'[') => {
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
                                Some(b'{' | b'"') if arr_first => {}
                                _ => {
                                    return Err(self.error(
                                        "expected sort object or `]` in [bucket_sort.sort]",
                                    ));
                                }
                            }
                            arr_first = false;
                            sort.push(self.parse_bucket_sort_entry(depth + 1)?);
                        }
                    }
                    Some(b'{') => {
                        sort.push(self.parse_bucket_sort_entry(depth + 1)?);
                    }
                    Some(b'"') => {
                        let _ = self.read_string()?;
                        return Err(names::unknown_field_text(
                            "[bucket_sort] sort doesn't support values of type: VALUE_STRING",
                        ));
                    }
                    _ => {
                        return Err(self.error("expected array or object for [bucket_sort.sort]"));
                    }
                },
                "from" => from = self.read_u64_value("from")? as usize,
                "size" => {
                    let value = self.read_u64_value("size")?;
                    if value == 0 {
                        return Err(self.error_at_prev(
                            "[bucket_sort] failed to parse field [size]: [size] must be a positive integer: [0]",
                        ));
                    }
                    size = Some(value as usize);
                }
                "gap_policy" => gap_policy = self.parse_gap_policy("bucket_sort")?,
                other => {
                    return Err(names::unknown_field(
                        "bucket_sort",
                        other,
                        &[&["sort", "from", "size", "gap_policy"]],
                    ));
                }
            }
        }
        Ok(BucketSortSpec {
            sort,
            from,
            size,
            gap_policy,
        })
    }

    fn parse_cumulative_sum_body(&mut self, depth: usize) -> QuorixResult<CumulativeSumSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting cumulative_sum body")?;
        let mut buckets_path: Option<String> = None;
        let mut format: Option<String> = None;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "buckets_path" => buckets_path = Some(self.read_string()?),
                "format" => format = Some(self.read_string()?),
                other => {
                    return Err(names::unknown_field(
                        "cumulative_sum",
                        other,
                        &[&["buckets_path", "format"]],
                    ));
                }
            }
        }
        let buckets_path = buckets_path.ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[cumulative_sum] aggregation requires [buckets_path]".to_owned(),
        })?;
        Ok(CumulativeSumSpec {
            buckets_path,
            format,
        })
    }

    fn parse_derivative_unit(&mut self) -> QuorixResult<DerivativeUnit> {
        match self.peek_ws() {
            Some(b'"') => {
                let s = self.read_string()?;
                if let Some(fixed) = FixedInterval::parse(&s) {
                    Ok(DerivativeUnit::Fixed(fixed))
                } else if let Some(cal) = CalendarInterval::parse(&s) {
                    Ok(DerivativeUnit::Calendar(cal))
                } else {
                    Err(self.error_at_prev(format!("invalid derivative [unit] string [{s}]")))
                }
            }
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                let v = self.read_f64_value("unit")?;
                if v <= 0.0 {
                    return Err(self.error_at_prev("derivative [unit] must be > 0"));
                }
                Ok(DerivativeUnit::Numeric(v))
            }
            _ => Err(self.error("expected string or positive number for derivative [unit]")),
        }
    }

    fn parse_derivative_body(&mut self, depth: usize) -> QuorixResult<DerivativeSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting derivative body")?;
        let mut buckets_path: Option<String> = None;
        let mut gap_policy = GapPolicy::Skip;
        let mut format: Option<String> = None;
        let mut unit: Option<DerivativeUnit> = None;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "buckets_path" => buckets_path = Some(self.read_string()?),
                "gap_policy" => gap_policy = self.parse_gap_policy("derivative")?,
                "format" => format = Some(self.read_string()?),
                "unit" => unit = Some(self.parse_derivative_unit()?),
                other => {
                    return Err(self.unknown_key(other));
                }
            }
        }
        let buckets_path = buckets_path.ok_or_else(|| {
            names::parsing(format!(
                "Missing required field [buckets_path] for derivative aggregation [{}]",
                self.agg_name
            ))
        })?;
        Ok(DerivativeSpec {
            buckets_path,
            gap_policy,
            format,
            unit,
        })
    }

    fn parse_serial_diff_body(&mut self, depth: usize) -> QuorixResult<SerialDiffSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting serial_diff body")?;
        let mut buckets_path: Option<String> = None;
        let mut gap_policy = GapPolicy::Skip;
        let mut format: Option<String> = None;
        let mut lag = DEFAULT_SERIAL_DIFF_LAG;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "buckets_path" => buckets_path = Some(self.read_string()?),
                "gap_policy" => gap_policy = self.parse_gap_policy("serial_diff")?,
                "format" => format = Some(self.read_string()?),
                "lag" => {
                    let v = self.read_u64_value("lag")? as usize;
                    if v == 0 {
                        return Err(self.error_at_prev("[serial_diff.lag] must be >= 1"));
                    }
                    lag = v;
                }
                other => {
                    return Err(self.unknown_key(other));
                }
            }
        }
        let buckets_path = buckets_path.ok_or_else(|| {
            names::parsing(format!(
                "Missing required field [buckets_path] for derivative aggregation [{}]",
                self.agg_name
            ))
        })?;
        Ok(SerialDiffSpec {
            buckets_path,
            gap_policy,
            format,
            lag,
        })
    }

    fn parse_moving_fn_script(
        &mut self,
        depth: usize,
    ) -> QuorixResult<(MovingFnBuiltin, Option<quorix_query::ScriptSpec>)> {
        self.check_depth(depth)?;
        let mut source: Option<String> = None;
        let mut params = std::collections::BTreeMap::new();
        let mut lang: Option<String> = None;

        match self.peek_ws() {
            Some(b'"') => {
                source = Some(self.read_string()?);
            }
            Some(b'{') => {
                self.parser.read.eat(1);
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
                        _ => return Err(self.error("expected script field key or `}`")),
                    }
                    first = false;
                    let k = self.read_string()?;
                    self.expect_colon()?;
                    match k.as_str() {
                        "source" | "inline" => source = Some(self.read_string()?),
                        "lang" => lang = Some(self.read_string()?),
                        "params" => {
                            self.expect_byte(b'{', "`{` starting script params")?;
                            let mut p_first = true;
                            loop {
                                match self.peek_ws() {
                                    Some(b'}') => {
                                        self.parser.read.eat(1);
                                        break;
                                    }
                                    Some(b',') if !p_first => {
                                        self.parser.read.eat(1);
                                    }
                                    Some(b'"') if p_first => {}
                                    _ => return Err(self.error("expected param key or `}`")),
                                }
                                p_first = false;
                                let pk = self.read_string()?;
                                self.expect_colon()?;
                                let value = self.parse_script_param(depth + 2)?;
                                params.insert(pk, value);
                            }
                        }
                        other => {
                            return Err(names::nested_unknown_field(
                                "moving_fn",
                                "script",
                                "script",
                                other,
                                &[&[
                                    "source", "inline", "id", "stored", "lang", "options", "params",
                                ]],
                            ));
                        }
                    }
                }
            }
            _ => return Err(self.error("expected string or object for [moving_fn.script]")),
        }

        let src = source.ok_or_else(|| QuorixError::AggregationExecution {
            reason: "[moving_fn.script] requires [source]".to_owned(),
        })?;

        if params.is_empty()
            && lang.is_none()
            && let Some(builtin) = MovingFnBuiltin::parse_plain_call(&src)
        {
            return Ok((builtin, None));
        }
        let mut spec = quorix_query::ScriptSpec::painless(src);
        if let Some(lang) = lang {
            spec.lang = lang;
        }
        spec.params = params;
        spec.validate()?;
        Ok((MovingFnBuiltin::Sum, Some(spec)))
    }

    fn parse_moving_fn_body(&mut self, depth: usize) -> QuorixResult<MovingFnSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting moving_fn body")?;
        let mut buckets_path: Option<String> = None;
        let mut gap_policy = GapPolicy::Skip;
        let mut format: Option<String> = None;
        let mut window: Option<usize> = None;
        let mut shift = 0_i64;
        let mut builtin: Option<(MovingFnBuiltin, Option<quorix_query::ScriptSpec>)> = None;
        let mut predict: Option<usize> = None;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "buckets_path" => buckets_path = Some(self.read_string()?),
                "gap_policy" => gap_policy = self.parse_gap_policy("moving_fn")?,
                "format" => format = Some(self.read_string()?),
                "window" => {
                    let w = self.read_i64_value("window")?;
                    if w <= 0 {
                        return Err(
                            self.error_at_prev("[window] must be a positive, non-zero integer.")
                        );
                    }
                    window = Some(w as usize);
                }
                "shift" => shift = self.read_i64_value("shift")?,
                "script" => builtin = Some(self.parse_moving_fn_script(depth + 1)?),
                "predict" => predict = Some(self.read_u64_value("predict")? as usize),
                other => {
                    return Err(names::unknown_field(
                        "moving_fn",
                        other,
                        &[&[
                            "buckets_path",
                            "script",
                            "window",
                            "shift",
                            "format",
                            "gap_policy",
                        ]],
                    ));
                }
            }
        }
        let buckets_path = buckets_path.ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[moving_fn] aggregation requires [buckets_path]".to_owned(),
        })?;
        let window = window.ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[moving_fn] aggregation requires [window]".to_owned(),
        })?;
        let (builtin, custom_script) = builtin.ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[moving_fn] aggregation requires [script]".to_owned(),
        })?;
        Ok(MovingFnSpec {
            buckets_path,
            gap_policy,
            format,
            window,
            shift,
            builtin,
            predict,
            custom_script,
            legacy_moving_avg: false,
        })
    }

    /// Legacy `moving_avg`: a model name with settings instead of a script.
    fn parse_moving_avg_body(&mut self, depth: usize) -> QuorixResult<MovingFnSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting moving_avg body")?;
        let mut buckets_path: Option<String> = None;
        let mut gap_policy = GapPolicy::Skip;
        let mut format: Option<String> = None;
        let mut window = 5_usize;
        let mut predict: Option<usize> = None;
        let mut model = "simple".to_owned();
        let mut minimize = false;
        let mut alpha: Option<f64> = None;
        let mut beta: Option<f64> = None;
        let mut gamma: Option<f64> = None;
        let mut period: Option<u64> = None;
        let mut season_type: Option<String> = None;
        let mut pad: Option<bool> = None;
        let mut settings: Vec<String> = Vec::new();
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "buckets_path" => {
                    if self.peek_ws() == Some(b'[') {
                        self.parser.read.eat(1);
                        loop {
                            if self.peek_ws() == Some(b']') {
                                self.parser.read.eat(1);
                                break;
                            }
                            let p = self.read_string()?;
                            buckets_path.get_or_insert(p);
                            if self.peek_ws() == Some(b',') {
                                self.parser.read.eat(1);
                            }
                        }
                    } else {
                        buckets_path = Some(self.read_string()?);
                    }
                }
                "gap_policy" => gap_policy = self.parse_gap_policy("moving_avg")?,
                "format" => format = Some(self.read_string()?),
                "window" => {
                    let w = self.read_i64_value("window")?;
                    if w <= 0 {
                        return Err(self.error_at_prev(
                            "[window] value must be a positive, non-zero integer.",
                        ));
                    }
                    window = w as usize;
                }
                "predict" => {
                    let v = self.read_i64_value("predict")?;
                    if v <= 0 {
                        return Err(
                            self.error_at_prev("[predict] value must be a positive integer.")
                        );
                    }
                    predict = Some(v as usize);
                }
                "model" => model = self.read_string()?,
                "minimize" => {
                    minimize = self.read_bool_value("minimize")?;
                }
                "settings" => {
                    self.expect_byte(b'{', "`{` starting moving_avg settings")?;
                    let mut s_first = true;
                    loop {
                        match self.peek_ws() {
                            Some(b'}') => {
                                self.parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !s_first => {
                                self.parser.read.eat(1);
                            }
                            Some(b'"') if s_first => {}
                            _ => return Err(self.error("expected settings key or `}`")),
                        }
                        s_first = false;
                        let sk = self.read_string()?;
                        self.expect_colon()?;
                        match sk.as_str() {
                            "alpha" => alpha = Some(self.read_f64_value("alpha")?),
                            "beta" => beta = Some(self.read_f64_value("beta")?),
                            "gamma" => gamma = Some(self.read_f64_value("gamma")?),
                            "period" => period = Some(self.read_u64_value("period")?),
                            "type" => season_type = Some(self.read_string()?),
                            "pad" => pad = Some(self.read_bool_value("pad")?),
                            _ => {
                                settings.push(sk);
                                self.skip_json_value(depth + 2)?;
                            }
                        }
                    }
                }
                other => {
                    return Err(self.error(format!(
                        "Unknown key for a VALUE in [moving_avg]: [{other}]."
                    )));
                }
            }
        }
        let buckets_path = buckets_path.ok_or_else(|| {
            self.error_at_prev("Missing required field [buckets_path] for movingAvg aggregation")
        })?;
        if minimize && matches!(model.as_str(), "simple" | "linear") {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Model [{model}] does not support minimization in moving_avg aggregation [{}]",
                    self.agg_name
                ),
            });
        }
        let holt_winters_only =
            gamma.is_some() || period.is_some() || season_type.is_some() || pad.is_some();
        let builtin = match model.as_str() {
            "holt_winters" => {
                let period = usize::try_from(period.unwrap_or(1)).unwrap_or(usize::MAX);
                let multiplicative = match season_type.as_deref() {
                    None | Some("add" | "additive") => false,
                    Some("mult" | "multiplicative") => true,
                    Some(other) => {
                        return Err(self.error(format!(
                            "failed to parse seasonality type [{other}]. accepted values are [add, mult]"
                        )));
                    }
                };
                if window < period.saturating_mul(2) {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "Field [window] must be at least twice as large as the period when using Holt-Winters.  Value provided was [{window}], which is less than (2*period) == {}",
                            period.saturating_mul(2)
                        ),
                    });
                }
                MovingFnBuiltin::HoltWinters {
                    alpha: alpha.unwrap_or(0.3),
                    beta: beta.unwrap_or(0.1),
                    gamma: gamma.unwrap_or(0.3),
                    period,
                    multiplicative,
                    pad: pad.unwrap_or(multiplicative),
                }
            }
            _ if holt_winters_only => {
                return Err(self.error(format!("Could not parse settings for model [{model}].")));
            }
            "simple" if alpha.is_none() && beta.is_none() => MovingFnBuiltin::UnweightedAvg,
            "linear" if alpha.is_none() && beta.is_none() => MovingFnBuiltin::LinearWeightedAvg,
            "ewma" if beta.is_none() => MovingFnBuiltin::Ewma {
                alpha: alpha.unwrap_or(0.3),
            },
            "holt" => MovingFnBuiltin::Holt {
                alpha: alpha.unwrap_or(0.3),
                beta: beta.unwrap_or(0.1),
            },
            "simple" | "linear" | "ewma" => {
                return Err(self.error(format!("Could not parse settings for model [{model}].")));
            }
            other => {
                return Err(self.error(format!(
                    "Unknown model [{other}]; supported models are simple, linear, ewma, holt and holt_winters"
                )));
            }
        };
        if !settings.is_empty() {
            return Err(self.error(format!("Could not parse settings for model [{model}].")));
        }
        Ok(MovingFnSpec {
            buckets_path,
            gap_policy,
            format,
            window,
            shift: 0,
            builtin,
            predict,
            custom_script: None,
            legacy_moving_avg: true,
        })
    }

    fn parse_buckets_path_map(
        &mut self,
        agg_type: &str,
        depth: usize,
    ) -> QuorixResult<std::collections::BTreeMap<String, String>> {
        self.check_depth(depth)?;
        // A text is the variable `_value`, a list the variables `_value0`, `_value1`, ...
        match self.peek_ws() {
            Some(b'"') => {
                let path = self.read_string()?;
                return Ok(std::collections::BTreeMap::from([(
                    "_value".to_owned(),
                    path,
                )]));
            }
            Some(b'[') => {
                self.parser.read.eat(1);
                let mut map = std::collections::BTreeMap::new();
                loop {
                    match self.peek_ws() {
                        Some(b']') => {
                            self.parser.read.eat(1);
                            break;
                        }
                        Some(b',') if !map.is_empty() => {
                            self.parser.read.eat(1);
                        }
                        Some(b'"') => {}
                        _ => {
                            return Err(self.error(format!(
                                "expected path or `]` in [{agg_type}.buckets_path]"
                            )));
                        }
                    }
                    let path = self.read_string()?;
                    map.insert(format!("_value{}", map.len()), path);
                }
                return Ok(map);
            }
            _ => {}
        }
        self.expect_byte(b'{', &format!("`{{` starting {agg_type}.buckets_path"))?;
        let mut map = std::collections::BTreeMap::new();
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
                    return Err(self.error(format!(
                        "expected variable name or `}}` in [{agg_type}.buckets_path]"
                    )));
                }
            }
            first = false;
            let var = self.read_string()?;
            self.expect_colon()?;
            let path = self.read_string()?;
            map.insert(var, path);
        }
        Ok(map)
    }

    fn parse_scripted_metric_body(
        &mut self,
        depth: usize,
    ) -> QuorixResult<crate::scripted::ScriptedMetricSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting scripted_metric body")?;
        let mut init_script = None;
        let mut map_script = None;
        let mut combine_script = None;
        let mut reduce_script = None;
        let mut params = std::collections::BTreeMap::new();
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "init_script" => {
                    init_script = Some(self.parse_script_spec("scripted_metric", depth + 1)?);
                }
                "map_script" => {
                    map_script = Some(self.parse_script_spec("scripted_metric", depth + 1)?);
                }
                "combine_script" => {
                    combine_script = Some(self.parse_script_spec("scripted_metric", depth + 1)?);
                }
                "reduce_script" => {
                    reduce_script = Some(self.parse_script_spec("scripted_metric", depth + 1)?);
                }
                "params" => {
                    self.expect_byte(b'{', "`{` starting [scripted_metric.params]")?;
                    let mut p_first = true;
                    loop {
                        match self.peek_ws() {
                            Some(b'}') => {
                                self.parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !p_first => {
                                self.parser.read.eat(1);
                            }
                            Some(b'"') if p_first => {}
                            _ => {
                                return Err(self.error(
                                    "expected param key or `}` in [scripted_metric.params]",
                                ));
                            }
                        }
                        p_first = false;
                        let pkey = self.read_string()?;
                        self.expect_colon()?;
                        let pval = self.parse_script_param(depth + 1)?;
                        params.insert(pkey, pval);
                    }
                }
                other => {
                    return Err(names::unknown_field(
                        "scripted_metric",
                        other,
                        &[&[
                            "init_script",
                            "map_script",
                            "combine_script",
                            "reduce_script",
                            "params",
                        ]],
                    ));
                }
            }
        }
        let map_script = map_script.ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[map_script] must not be null: [map_script] is required".to_owned(),
        })?;
        let reduce_script = reduce_script.ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[reduce_script] must not be null: [reduce_script] is required".to_owned(),
        })?;
        let combine_script = combine_script.ok_or_else(|| {
            self.error_at_prev("[combineScript] must not be null: [combine_script] is required")
        })?;
        Ok(crate::scripted::ScriptedMetricSpec {
            init_script,
            map_script,
            combine_script,
            reduce_script,
            params,
        })
    }

    fn parse_bucket_script_body(
        &mut self,
        depth: usize,
    ) -> QuorixResult<crate::scripted::BucketScriptSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting bucket_script body")?;
        let mut buckets_path: Option<std::collections::BTreeMap<String, String>> = None;
        let mut script: Option<quorix_query::ScriptSpec> = None;
        let mut gap_policy = GapPolicy::Skip;
        let mut format: Option<String> = None;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "buckets_path" => {
                    buckets_path = Some(self.parse_buckets_path_map("bucket_script", depth + 1)?);
                }
                "script" => {
                    script = Some(self.parse_script_spec("bucket_script", depth + 1)?);
                }
                "gap_policy" => gap_policy = self.parse_gap_policy("bucket_script")?,
                "format" => format = Some(self.read_string()?),
                other => {
                    return Err(names::unknown_field(
                        "bucket_script",
                        other,
                        &[&["buckets_path", "script", "format", "gap_policy"]],
                    ));
                }
            }
        }
        let buckets_path = buckets_path.ok_or_else(|| {
            self.error_at_prev("[bucket_script] aggregation requires [buckets_path]")
        })?;
        let script = script
            .ok_or_else(|| self.error_at_prev("[bucket_script] aggregation requires [script]"))?;
        Ok(crate::scripted::BucketScriptSpec {
            buckets_path,
            script,
            gap_policy,
            format,
        })
    }

    fn parse_bucket_selector_body(
        &mut self,
        depth: usize,
    ) -> QuorixResult<crate::scripted::BucketSelectorSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "`{` starting bucket_selector body")?;
        let mut buckets_path: Option<std::collections::BTreeMap<String, String>> = None;
        let mut script: Option<quorix_query::ScriptSpec> = None;
        let mut gap_policy = GapPolicy::Skip;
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
                _ => return Err(self.error("expected field key or `}`")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match key.as_str() {
                "buckets_path" => {
                    buckets_path = Some(self.parse_buckets_path_map("bucket_selector", depth + 1)?);
                }
                "script" => {
                    script = Some(self.parse_script_spec("bucket_selector", depth + 1)?);
                }
                "gap_policy" => gap_policy = self.parse_gap_policy("bucket_selector")?,
                other => {
                    return Err(self.unknown_key(other));
                }
            }
        }
        let buckets_path = buckets_path.ok_or_else(|| {
            names::parsing(format!(
                "Missing required field [buckets_path] for bucket_selector aggregation [{}]",
                self.agg_name
            ))
        })?;
        let script = script
            .ok_or_else(|| self.error_at_prev("[bucket_selector] aggregation requires [script]"))?;
        Ok(crate::scripted::BucketSelectorSpec {
            buckets_path,
            script,
            gap_policy,
        })
    }

    fn parse_top_sort_order(&mut self) -> QuorixResult<TopSortOrder> {
        let s = self.read_string()?;
        match s.as_str() {
            "asc" => Ok(TopSortOrder::Asc),
            "desc" => Ok(TopSortOrder::Desc),
            other => Err(self.error_at_prev(format!(
                "invalid sort order [{other}]; expected 'asc' or 'desc'"
            ))),
        }
    }

    fn parse_top_sort_missing(&mut self) -> QuorixResult<TopSortMissing> {
        let s = self.read_string()?;
        match s.as_str() {
            "_first" => Ok(TopSortMissing::First),
            "_last" => Ok(TopSortMissing::Last),
            other => Err(self.error_at_prev(format!(
                "invalid sort missing value [{other}]; expected '_first' or '_last'"
            ))),
        }
    }

    fn parse_top_sort_mode(&mut self) -> QuorixResult<SortMode> {
        let s = self.read_string()?;
        Ok(match s.to_ascii_lowercase().as_str() {
            "min" => SortMode::Min,
            "max" => SortMode::Max,
            "sum" => SortMode::Sum,
            "avg" => SortMode::Avg,
            "median" => SortMode::Median,
            _ => {
                return Err(names::failed_field(
                    "field_sort",
                    "mode",
                    "illegal_argument_exception",
                    format!("Unknown SortMode [{s}]"),
                ));
            }
        })
    }

    /// A `sort` value of `top_hits`: one string or object, or an array of them.
    fn parse_top_sort_array(&mut self, depth: usize) -> QuorixResult<Vec<TopSortSpec>> {
        self.check_depth(depth)?;
        let mut out = Vec::new();
        if self.peek_ws() != Some(b'[') {
            self.parse_top_sort_item(&mut out)?;
            return Ok(out);
        }
        self.parser.read.eat(1);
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
                Some(b'"') if first => {}
                Some(b'{') if first => {}
                Some(b) => {
                    return Err(
                        self.error(format!("unexpected byte '{}' in sort array", b as char))
                    );
                }
                None => return Err(self.error_at_prev("unterminated sort array")),
            }
            first = false;
            self.parse_top_sort_item(&mut out)?;
        }
        Ok(out)
    }

    fn parse_top_sort_item(&mut self, out: &mut Vec<TopSortSpec>) -> QuorixResult<()> {
        match self.peek_ws() {
            Some(b'"') => {
                let field = self.read_string()?;
                let default_order = if field == "_score" {
                    TopSortOrder::Desc
                } else {
                    TopSortOrder::Asc
                };
                out.push(TopSortSpec::new(field, default_order));
            }
            Some(b'{') => {
                self.parser.read.eat(1);
                let mut first_entry = true;
                loop {
                    match self.peek_ws() {
                        Some(b'}') => {
                            self.parser.read.eat(1);
                            break;
                        }
                        Some(b',') if !first_entry => {
                            self.parser.read.eat(1);
                        }
                        Some(b'"') if first_entry => {}
                        _ => return Err(self.error_at_prev("invalid sort object entry")),
                    }
                    first_entry = false;
                    let field = self.read_string()?;
                    self.expect_byte(b':', "':' after sort field name")?;
                    match self.peek_ws() {
                        Some(b'"') => {
                            let order = self.parse_top_sort_order()?;
                            out.push(TopSortSpec::new(field, order));
                        }
                        Some(b'{') => {
                            self.parser.read.eat(1);
                            let mut order = if field == "_score" {
                                TopSortOrder::Desc
                            } else {
                                TopSortOrder::Asc
                            };
                            let mut missing = None;
                            let mut mode = None;
                            let mut first_opt = true;
                            loop {
                                match self.peek_ws() {
                                    Some(b'}') => {
                                        self.parser.read.eat(1);
                                        break;
                                    }
                                    Some(b',') if !first_opt => {
                                        self.parser.read.eat(1);
                                    }
                                    Some(b'"') if first_opt => {}
                                    _ => {
                                        return Err(
                                            self.error_at_prev("invalid sort option object")
                                        );
                                    }
                                }
                                first_opt = false;
                                let opt_key = self.read_string()?;
                                self.expect_byte(b':', "':' in sort options")?;
                                match opt_key.as_str() {
                                    "order" => order = self.parse_top_sort_order()?,
                                    "missing" => missing = Some(self.parse_top_sort_missing()?),
                                    "mode" if field != "_score" => {
                                        mode = Some(self.parse_top_sort_mode()?);
                                    }
                                    other if field == "_score" => {
                                        return Err(names::unknown_field(
                                            "_score",
                                            other,
                                            &[&["order"]],
                                        ));
                                    }
                                    other if names::FIELD_SORT.contains(&other) => {
                                        return Err(names::unsupported("top_hits.sort", other));
                                    }
                                    other => {
                                        return Err(names::unknown_field(
                                            "field_sort",
                                            other,
                                            &[names::FIELD_SORT],
                                        ));
                                    }
                                }
                            }
                            out.push(TopSortSpec {
                                field,
                                order,
                                missing,
                                mode,
                                mapped: false,
                            });
                        }
                        _ => {
                            return Err(self.error_at_prev(
                                "expected sort order string or object for sort field",
                            ));
                        }
                    }
                }
            }
            _ => return Err(self.error_at_prev("expected string or object in sort array")),
        }

        Ok(())
    }

    fn parse_top_hits_source(&mut self, depth: usize) -> QuorixResult<TopHitsSourceSpec> {
        self.check_depth(depth)?;
        match self.peek_ws() {
            Some(b't') | Some(b'f') => {
                let enabled = self.read_bool_value("top_hits._source")?;
                Ok(if enabled {
                    TopHitsSourceSpec::All
                } else {
                    TopHitsSourceSpec::None
                })
            }
            Some(b'"') => {
                let inc = self.read_string()?;
                Ok(TopHitsSourceSpec::Filter {
                    includes: vec![inc],
                    excludes: Vec::new(),
                })
            }
            Some(b'[') => {
                let includes = self.read_string_array()?;
                Ok(TopHitsSourceSpec::Filter {
                    includes,
                    excludes: Vec::new(),
                })
            }
            Some(b'{') => {
                self.parser.read.eat(1);
                let mut includes = Vec::new();
                let mut excludes = Vec::new();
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
                        _ => return Err(self.error_at_prev("invalid _source object")),
                    }
                    first = false;
                    let k = self.read_string()?;
                    self.expect_byte(b':', "':' in _source object")?;
                    match k.as_str() {
                        "includes" | "include" => {
                            includes = self.read_string_or_string_array()?;
                        }
                        "excludes" | "exclude" => {
                            excludes = self.read_string_or_string_array()?;
                        }
                        _ => {
                            let token = self.next_token_name();
                            return Err(names::parsing(format!(
                                "Unknown key for a {token} in [{k}]."
                            )));
                        }
                    }
                }
                Ok(TopHitsSourceSpec::Filter { includes, excludes })
            }
            _ => Err(self.error_at_prev("invalid _source value in [top_hits]")),
        }
    }

    fn read_string_or_string_array(&mut self) -> QuorixResult<Vec<String>> {
        match self.peek_ws() {
            Some(b'"') => Ok(vec![self.read_string()?]),
            Some(b'[') => self.read_string_array(),
            _ => Err(self.error_at_prev("expected string or array of strings")),
        }
    }

    fn read_string_array(&mut self) -> QuorixResult<Vec<String>> {
        self.expect_byte(b'[', "string array")?;
        let mut out = Vec::new();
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
                Some(b'"') if first => {}
                _ => return Err(self.error_at_prev("invalid string array")),
            }
            first = false;
            out.push(self.read_string()?);
        }
        Ok(out)
    }

    /// `top_hits` reads these keys only as an object or only as an array.
    fn expect_top_hits_token(&mut self, key: &str, open: u8) -> QuorixResult<()> {
        if self.peek_ws() == Some(open) {
            return Ok(());
        }
        let token = self.next_token_name();
        Err(names::parsing(format!(
            "Unknown key for a {token} in [{key}]."
        )))
    }

    fn parse_top_hits_body(&mut self, depth: usize) -> QuorixResult<TopHitsSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "top_hits body")?;
        let mut spec = TopHitsSpec::default();
        let mut first = true;
        let mut source_explicit = false;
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
                _ => return Err(self.error_at_prev("invalid [top_hits] object")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "':' in [top_hits]")?;
            match key.as_str() {
                "from" => spec.from = self.read_top_hits_count("from")?,
                "size" => spec.size = self.read_top_hits_count("size")?,
                "sort" => spec.sort = self.parse_top_sort_array(depth + 1)?,
                "_source" => {
                    source_explicit = true;
                    spec.source = self.parse_top_hits_source(depth + 1)?;
                }
                "stored_fields" => {
                    spec.stored_fields = Some(self.read_string_or_string_array()?);
                }
                "docvalue_fields" => {
                    self.expect_top_hits_token(&key, b'[')?;
                    let raw = self.capture_raw(depth + 1)?;
                    spec.docvalue_fields = docvalue_field_names(&raw);
                    spec.docvalue_fields_raw = Some(raw);
                }
                "version" => spec.version = self.read_bool_value("top_hits.version")?,
                "seq_no_primary_term" => {
                    spec.seq_no_primary_term =
                        self.read_bool_value("top_hits.seq_no_primary_term")?;
                }
                "track_scores" => {
                    spec.track_scores = self.read_bool_value("top_hits.track_scores")?;
                }
                "explain" => spec.explain = self.read_bool_value("top_hits.explain")?,
                "highlight" => {
                    self.expect_top_hits_token(&key, b'{')?;
                    spec.highlight = Some(self.capture_raw(depth + 1)?);
                }
                "script_fields" => {
                    self.expect_top_hits_token(&key, b'{')?;
                    spec.script_fields = Some(self.capture_raw(depth + 1)?);
                }
                "fields" => {
                    self.expect_top_hits_token(&key, b'[')?;
                    spec.fields = Some(self.capture_raw(depth + 1)?);
                }
                _ => {
                    let token = self.next_token_name();
                    return Err(names::parsing(format!(
                        "Unknown key for a {token} in [{key}]."
                    )));
                }
            }
        }
        // `_source` is off when script fields are asked for and no filter is given.
        if spec.script_fields.is_some() && !source_explicit {
            spec.source = TopHitsSourceSpec::None;
        }
        // Stored fields replace the source, unless the request asks for the source as well.
        if let Some(names) = &spec.stored_fields {
            if names.iter().any(|name| name == "_source") {
                if spec.source == TopHitsSourceSpec::None {
                    spec.source = TopHitsSourceSpec::All;
                }
            } else if !source_explicit {
                spec.source = TopHitsSourceSpec::None;
            }
        }
        Ok(spec)
    }

    fn parse_top_metrics_body(&mut self, depth: usize) -> QuorixResult<TopMetricsSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "top_metrics body")?;
        let mut spec = TopMetricsSpec::default();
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
                _ => return Err(self.error_at_prev("invalid [top_metrics] object")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "':' in [top_metrics]")?;
            match key.as_str() {
                "size" => spec.size = self.read_u64_value("top_metrics.size")? as usize,
                "sort" => spec.sort = self.parse_top_sort_array(depth + 1)?,
                "metrics" => match self.peek_ws() {
                    Some(b'{') => {
                        let f = self.parse_top_metrics_field_obj(depth + 1)?;
                        spec.metrics.push(f);
                    }
                    Some(b'[') => {
                        self.parser.read.eat(1);
                        let mut mf = true;
                        loop {
                            match self.peek_ws() {
                                Some(b']') => {
                                    self.parser.read.eat(1);
                                    break;
                                }
                                Some(b',') if !mf => {
                                    self.parser.read.eat(1);
                                }
                                Some(b'{') if mf => {}
                                _ => {
                                    return Err(
                                        self.error_at_prev("invalid [top_metrics.metrics] array")
                                    );
                                }
                            }
                            mf = false;
                            spec.metrics
                                .push(self.parse_top_metrics_field_obj(depth + 2)?);
                        }
                    }
                    _ => {
                        return Err(self.error_at_prev(
                            "[top_metrics.metrics] must be an object or array of objects",
                        ));
                    }
                },
                other => {
                    return Err(names::unknown_field(
                        "top_metrics",
                        other,
                        &[&["size", "sort", "metrics"]],
                    ));
                }
            }
        }
        if spec.metrics.is_empty() {
            return Err(self
                .error_at_prev("[top_metrics] aggregation requires at least one [metrics] entry"));
        }
        Ok(spec)
    }

    fn parse_top_metrics_field_obj(&mut self, depth: usize) -> QuorixResult<TopMetricsField> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "top_metrics metric entry")?;
        let mut field: Option<String> = None;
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
                _ => return Err(self.error_at_prev("invalid metric entry in [top_metrics]")),
            }
            first = false;
            let k = self.read_string()?;
            self.expect_byte(b':', "':' in top_metrics metric entry")?;
            if k == "field" {
                field = Some(self.read_string()?);
            } else {
                return Err(names::nested_unknown_field(
                    "top_metrics",
                    "metrics",
                    "metrics",
                    &k,
                    &[&["field"]],
                ));
            }
        }
        let field = field
            .ok_or_else(|| self.error_at_prev("[top_metrics.metrics] entry requires [field]"))?;
        Ok(TopMetricsField { field })
    }

    fn parse_geo_bounds_body(&mut self, depth: usize) -> QuorixResult<GeoBoundsSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "geo_bounds body")?;
        let mut field: Option<String> = None;
        let mut wrap_longitude = true;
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
                _ => return Err(self.error_at_prev("invalid [geo_bounds] object")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "':' in [geo_bounds]")?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                "wrap_longitude" => {
                    wrap_longitude = self.read_bool_value("geo_bounds.wrap_longitude")?;
                }
                other => {
                    self.other_param("geo_bounds", other, &[VALUES_SOURCE, &["wrap_longitude"]])?;
                }
            }
        }
        let field = self.field_or_script(field, 0)?;
        Ok(GeoBoundsSpec {
            field,
            wrap_longitude,
        })
    }

    fn parse_geo_centroid_body(&mut self, depth: usize) -> QuorixResult<GeoCentroidSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "geo_centroid body")?;
        let mut field: Option<String> = None;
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
                _ => return Err(self.error_at_prev("invalid [geo_centroid] object")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "':' in [geo_centroid]")?;
            if key == "field" {
                field = Some(self.read_string()?);
            } else {
                self.other_param("geo_centroid", &key, &[VALUES_SOURCE, SCRIPT])?;
            }
        }
        let field = self.field_or_script(field, 0)?;
        Ok(GeoCentroidSpec { field })
    }

    fn parse_matrix_stats_body(&mut self, depth: usize) -> QuorixResult<MatrixStatsSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "matrix_stats body")?;
        let mut spec = MatrixStatsSpec::default();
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
                _ => return Err(self.error_at_prev("invalid [matrix_stats] object")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "':' in [matrix_stats]")?;
            match key.as_str() {
                "fields" => spec.fields = self.read_string_or_string_array()?,
                "format" => {
                    self.read_string()?;
                }
                "value_type" | "script" => {
                    let token = self.next_token_name();
                    return Err(names::parsing(format!(
                        "Unexpected token {token} [{key}] in [{}]. Multi-field aggregations do not support scripts.",
                        self.agg_name
                    )));
                }
                "mode" => {
                    let m = self.read_string()?;
                    spec.mode = match m.to_ascii_lowercase().as_str() {
                        "avg" => MatrixStatsMode::Avg,
                        "min" => MatrixStatsMode::Min,
                        "max" => MatrixStatsMode::Max,
                        "sum" => MatrixStatsMode::Sum,
                        "median" => MatrixStatsMode::Median,
                        other => {
                            return Err(
                                self.error_at_prev(format!("invalid matrix_stats mode [{other}]"))
                            );
                        }
                    };
                }
                "missing" => {
                    self.expect_byte(b'{', "matrix_stats.missing object")?;
                    let mut mf = true;
                    loop {
                        match self.peek_ws() {
                            Some(b'}') => {
                                self.parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !mf => {
                                self.parser.read.eat(1);
                            }
                            Some(b'"') if mf => {}
                            _ => {
                                return Err(self.error_at_prev("invalid [matrix_stats.missing]"));
                            }
                        }
                        mf = false;
                        let fk = self.read_string()?;
                        self.expect_byte(b':', "':' in matrix_stats.missing")?;
                        let fv = self.read_f64_value("matrix_stats.missing")?;
                        spec.missing.insert(fk, fv);
                    }
                }
                other => {
                    let token = self.next_token_name();
                    return Err(names::parsing(format!(
                        "Unexpected token {token} [{other}] in [{}].",
                        self.agg_name
                    )));
                }
            }
        }
        // Results are reported in field-name order, whatever order the request lists them in.
        spec.fields.sort();
        spec.fields.dedup();
        Ok(spec)
    }

    /// Returns the JSON text of the next value and moves past it.
    fn capture_raw(&mut self, depth: usize) -> QuorixResult<String> {
        let _ = self.peek_ws();
        let start = self.parser.offset();
        self.skip_json_value(depth)?;
        let end = self.parser.offset();
        Ok(String::from_utf8_lossy(&self.input[start..end]).into_owned())
    }

    fn capture_embedded_query(&mut self, depth: usize) -> QuorixResult<quorix_query::Query> {
        let _ = self.peek_ws();
        let start = self.parser.offset();
        self.skip_json_value(depth)?;
        let end = self.parser.offset();
        quorix_query::parse_query_dsl_bytes(&self.input[start..end])
    }

    /// Reads the object of a significance heuristic, `name` being the key that holds it.
    fn parse_heuristic(&mut self, name: &str, depth: usize) -> QuorixResult<SignificanceHeuristic> {
        self.check_depth(depth)?;
        if self.peek_ws() != Some(b'{') {
            let token = self.next_token_name();
            return Err(names::unknown_field_text(&format!(
                "[{name}] Expected START_OBJECT but was: {token}"
            )));
        }
        self.parser.read.eat(1);
        let mut include_negatives = false;
        let mut background_is_superset = true;
        let mut script: Option<quorix_query::ScriptSpec> = None;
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
                _ => return Err(self.error_at_prev(format!("invalid [{name}] object"))),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_colon()?;
            match (name, key.as_str()) {
                ("mutual_information" | "chi_square", "include_negatives") => {
                    include_negatives = self.read_bool_value("include_negatives")?;
                }
                ("mutual_information" | "chi_square" | "gnd", "background_is_superset") => {
                    background_is_superset = self.read_bool_value("background_is_superset")?;
                }
                ("script_heuristic", "script") => {
                    script = Some(self.parse_script_spec("script_heuristic", depth + 1)?);
                }
                _ if name == "percentage" => {
                    return Err(names::parsing(
                        "failed to parse [percentage] significance heuristic. expected an empty object, but got [FIELD_NAME] instead"
                            .to_owned(),
                    ));
                }
                _ => {
                    let declared: &[&str] = match name {
                        "mutual_information" | "chi_square" => {
                            &["include_negatives", "background_is_superset"]
                        }
                        "gnd" => &["background_is_superset"],
                        "script_heuristic" => &["script"],
                        _ => &[],
                    };
                    return Err(names::unknown_field(name, &key, &[declared]));
                }
            }
        }
        Ok(match name {
            "mutual_information" => SignificanceHeuristic::MutualInformation {
                include_negatives,
                background_is_superset,
            },
            "chi_square" => SignificanceHeuristic::ChiSquare {
                include_negatives,
                background_is_superset,
            },
            "gnd" => SignificanceHeuristic::Gnd {
                background_is_superset,
            },
            "percentage" => SignificanceHeuristic::Percentage,
            "script_heuristic" => SignificanceHeuristic::Script(script.ok_or_else(|| {
                QuorixError::IllegalArgument {
                    reason: "Required [script]".to_owned(),
                }
            })?),
            _ => SignificanceHeuristic::Jlh,
        })
    }

    fn parse_multi_terms_body(&mut self, depth: usize) -> QuorixResult<MultiTermsSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "object start '{' for multi_terms")?;
        let mut spec = MultiTermsSpec::new(Vec::new());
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
                _ => return Err(self.error_at_prev("invalid [multi_terms] object")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "':' in multi_terms")?;
            match key.as_str() {
                "terms" => {
                    self.expect_byte(b'[', "'[' for multi_terms.terms")?;
                    let mut tf = true;
                    loop {
                        match self.peek_ws() {
                            Some(b']') => {
                                self.parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !tf => {
                                self.parser.read.eat(1);
                            }
                            Some(b'{') if tf => {}
                            _ => {
                                return Err(self.error_at_prev("invalid [multi_terms.terms] entry"));
                            }
                        }
                        tf = false;
                        self.expect_byte(b'{', "'{' for multi_terms.terms item")?;
                        let mut item = MultiTermField::new("");
                        self.value_slot = u32::try_from(spec.terms.len()).unwrap_or(u32::MAX);
                        let mut inf = true;
                        loop {
                            match self.peek_ws() {
                                Some(b'}') => {
                                    self.parser.read.eat(1);
                                    break;
                                }
                                Some(b',') if !inf => {
                                    self.parser.read.eat(1);
                                }
                                Some(b'"') if inf => {}
                                _ => {
                                    return Err(
                                        self.error_at_prev("invalid multi_terms.terms item")
                                    );
                                }
                            }
                            inf = false;
                            let ik = self.read_string()?;
                            self.expect_byte(b':', "':' in multi_terms.terms item")?;
                            match ik.as_str() {
                                "field" => item.field = self.read_string()?,
                                "missing" => {
                                    item.missing =
                                        Some(self.noted_missing(|p| p.parse_terms_missing())?)
                                }
                                "value_type" => {
                                    // OpenSearch ignores a hint it does not know here.
                                    let hint = self.read_string()?;
                                    self.value_source().value_type = Some(hint);
                                }
                                "script" => {
                                    let script =
                                        self.parse_script_spec("multi_terms", depth + 1)?;
                                    self.value_source().script = Some(script);
                                }
                                "format" => {
                                    let format = self.read_string()?;
                                    self.value_source().format = Some(format);
                                }
                                "exclude" => {
                                    item.exclude =
                                        Some(self.parse_terms_filter("exclude", depth + 1)?)
                                }
                                "time_zone" => item.time_zone = Some(self.read_string()?),
                                other => {
                                    const ITEM: &[&str] = &[
                                        "field",
                                        "missing",
                                        "script",
                                        "time_zone",
                                        "value_type",
                                        "format",
                                        "exclude",
                                    ];
                                    if ITEM.contains(&other) {
                                        return Err(names::unsupported("multi_terms", other));
                                    }
                                    return Err(names::nested_unknown_field(
                                        "multi_terms",
                                        "terms",
                                        "field_config",
                                        other,
                                        &[ITEM],
                                    ));
                                }
                            }
                        }
                        if item.field.is_empty() && !self.has_value_script(self.value_slot) {
                            return Err(names::failed_field(
                                "multi_terms",
                                "terms",
                                "illegal_argument_exception",
                                "[field] and [script] cannot both be null.  Please specify one or the other."
                                    .to_owned(),
                            ));
                        }
                        spec.terms.push(item);
                    }
                }
                "size" => spec.size = self.read_positive_size("multi_terms", "size")?,
                "shard_size" => {
                    spec.shard_size = Some(self.read_positive_size("multi_terms", "shard_size")?)
                }
                "min_doc_count" => {
                    spec.min_doc_count = self.read_u64_value("multi_terms.min_doc_count")?
                }
                "shard_min_doc_count" => {
                    spec.shard_min_doc_count =
                        Some(self.read_u64_value("multi_terms.shard_min_doc_count")?)
                }
                "show_term_doc_count_error" => {
                    spec.show_term_doc_count_error =
                        self.read_bool_value("multi_terms.show_term_doc_count_error")?
                }
                "order" => spec.order = self.parse_terms_order("multi_terms", depth + 1)?,
                "collect_mode" => {
                    let mode = self.read_string()?;
                    spec.collect_mode = match mode.as_str() {
                        "depth_first" => TermsCollectMode::DepthFirst,
                        "breadth_first" => TermsCollectMode::BreadthFirst,
                        "auto" => TermsCollectMode::Auto,
                        _ => {
                            return Err(self.error_at_prev(format!(
                                "invalid [multi_terms.collect_mode] value [{mode}]"
                            )));
                        }
                    };
                }
                other => {
                    return Err(names::unknown_field(
                        "multi_terms",
                        other,
                        &[&[
                            "terms",
                            "show_term_doc_count_error",
                            "shard_size",
                            "min_doc_count",
                            "shard_min_doc_count",
                            "size",
                            "order",
                            "collect_mode",
                        ]],
                    ));
                }
            }
        }
        self.value_slot = 0;
        if spec.terms.len() < 2 {
            let found = spec.terms.len();
            let hint = if found == 1 {
                " Use terms aggregation for single term aggregation"
            } else {
                ""
            };
            return Err(names::failed_field(
                "multi_terms",
                "terms",
                "illegal_argument_exception",
                format!(
                    "multi term aggregation must has at least 2 terms. Found [{found}] in [{}]{hint}",
                    self.agg_name
                ),
            ));
        }
        Ok(spec)
    }

    fn parse_rare_terms_body(&mut self, depth: usize) -> QuorixResult<RareTermsSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "object start '{' for rare_terms")?;
        let mut spec = RareTermsSpec::new("");
        spec.max_doc_count = DEFAULT_RARE_TERMS_MAX_DOC_COUNT;
        spec.precision = DEFAULT_RARE_TERMS_PRECISION;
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
                _ => return Err(self.error_at_prev("invalid [rare_terms] object")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "':' in rare_terms")?;
            match key.as_str() {
                "field" => spec.field = self.read_string()?,
                "max_doc_count" => {
                    let value = self.read_i64_value("rare_terms.max_doc_count")?;
                    let name = &self.agg_name;
                    let reason = if value <= 0 {
                        Some(format!(
                            "[max_doc_count] must be greater than 0. Found [{value}] in [{name}]"
                        ))
                    } else if value as u64 > MAX_RARE_TERMS_MAX_DOC_COUNT {
                        Some(format!(
                            "[max_doc_count] must be smallerthan {MAX_RARE_TERMS_MAX_DOC_COUNT}in [{name}]"
                        ))
                    } else {
                        None
                    };
                    if let Some(reason) = reason {
                        return Err(names::failed_field(
                            "rare_terms",
                            "max_doc_count",
                            "illegal_argument_exception",
                            reason,
                        ));
                    }
                    spec.max_doc_count = value as u64;
                }
                "precision" => {
                    spec.precision = self.read_f64_value("rare_terms.precision")?;
                    if spec.precision < 0.00001 {
                        return Err(names::failed_field(
                            "rare_terms",
                            "precision",
                            "illegal_argument_exception",
                            "[precision] must be greater than 0.00001".to_owned(),
                        ));
                    }
                }
                "include" => spec.include = Some(self.parse_terms_filter(&key, depth + 1)?),
                "exclude" => spec.exclude = Some(self.parse_terms_filter(&key, depth + 1)?),
                "missing" => spec.missing = Some(self.noted_missing(|p| p.parse_terms_missing())?),
                other => self.other_param(
                    "rare_terms",
                    other,
                    &[
                        VALUES_SOURCE,
                        FORMAT,
                        SCRIPT,
                        &["max_doc_count", "include", "exclude", "precision"],
                    ],
                )?,
            }
        }
        if spec.field.is_empty() && !self.has_value_script(0) {
            return Err(QuorixError::IllegalArgument {
                reason: "Required one of fields [field, script], but none were specified. "
                    .to_owned(),
            });
        }
        if spec.max_doc_count == 0 || spec.max_doc_count > MAX_RARE_TERMS_MAX_DOC_COUNT {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "rare_terms [max_doc_count] must be between 1 and {MAX_RARE_TERMS_MAX_DOC_COUNT}, got {}",
                    spec.max_doc_count
                ),
            });
        }
        if !spec.precision.is_finite() || spec.precision <= 0.0 || spec.precision > 1.0 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "rare_terms [precision] must be in (0.0, 1.0], got {}",
                    spec.precision
                ),
            });
        }
        Ok(spec)
    }

    fn parse_significant_terms_body(&mut self, depth: usize) -> QuorixResult<SignificantTermsSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "object start '{' for significant_terms")?;
        let mut spec = SignificantTermsSpec::new("");
        spec.min_doc_count = DEFAULT_SIGNIFICANT_TERMS_MIN_DOC_COUNT;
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
                _ => return Err(self.error_at_prev("invalid [significant_terms] object")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "':' in significant_terms")?;
            match key.as_str() {
                "field" => spec.field = self.read_string()?,
                "size" => spec.size = self.read_positive_size("significant_terms", "size")?,
                "shard_size" => {
                    spec.shard_size =
                        Some(self.read_positive_size("significant_terms", "shard_size")?)
                }
                "min_doc_count" => {
                    spec.min_doc_count = self.read_u64_value("significant_terms.min_doc_count")?
                }
                "shard_min_doc_count" => {
                    spec.shard_min_doc_count =
                        Some(self.read_u64_value("significant_terms.shard_min_doc_count")?)
                }
                "jlh" | "mutual_information" | "chi_square" | "gnd" | "percentage"
                | "script_heuristic" => {
                    spec.heuristic = self.parse_heuristic(&key, depth + 1)?;
                }
                "include" => spec.include = Some(self.parse_terms_filter(&key, depth + 1)?),
                "exclude" => spec.exclude = Some(self.parse_terms_filter(&key, depth + 1)?),
                "background_filter" => {
                    spec.background_filter = Some(self.capture_embedded_query(depth + 1)?)
                }
                "execution_hint" => {
                    self.read_string()?;
                }
                other => self.other_param(
                    "significant_terms",
                    other,
                    &[
                        VALUES_SOURCE,
                        FORMAT,
                        SCRIPT,
                        names::HEURISTICS,
                        &[
                            "shard_size",
                            "min_doc_count",
                            "shard_min_doc_count",
                            "size",
                            "execution_hint",
                            "background_filter",
                            "include",
                            "exclude",
                        ],
                    ],
                )?,
            }
        }
        if spec.field.is_empty() && !self.has_value_script(0) {
            return Err(QuorixError::IllegalArgument {
                reason: "Required one of fields [field, script], but none were specified. "
                    .to_owned(),
            });
        }
        Ok(spec)
    }

    fn parse_significant_text_body(&mut self, depth: usize) -> QuorixResult<SignificantTextSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "object start '{' for significant_text")?;
        let mut spec = SignificantTextSpec::new("");
        spec.min_doc_count = DEFAULT_SIGNIFICANT_TERMS_MIN_DOC_COUNT;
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
                _ => return Err(self.error_at_prev("invalid [significant_text] object")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "':' in significant_text")?;
            match key.as_str() {
                "field" => spec.field = self.read_string()?,
                "source_fields" => {
                    self.expect_byte(b'[', "'[' for significant_text.source_fields")?;
                    let mut af = true;
                    loop {
                        match self.peek_ws() {
                            Some(b']') => {
                                self.parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !af => {
                                self.parser.read.eat(1);
                            }
                            Some(b'"') if af => {}
                            _ => {
                                return Err(
                                    self.error_at_prev("invalid [significant_text.source_fields]")
                                );
                            }
                        }
                        af = false;
                        spec.source_fields.push(self.read_string()?);
                    }
                }
                "filter_duplicate_text" => {
                    spec.filter_duplicate_text =
                        self.read_bool_value("significant_text.filter_duplicate_text")?
                }
                "size" => spec.size = self.read_positive_size("significant_text", "size")?,
                "shard_size" => {
                    spec.shard_size =
                        Some(self.read_positive_size("significant_text", "shard_size")?)
                }
                "min_doc_count" => {
                    spec.min_doc_count = self.read_u64_value("significant_text.min_doc_count")?
                }
                "shard_min_doc_count" => {
                    spec.shard_min_doc_count =
                        Some(self.read_u64_value("significant_text.shard_min_doc_count")?)
                }
                "jlh" | "mutual_information" | "chi_square" | "gnd" | "percentage"
                | "script_heuristic" => {
                    spec.heuristic = self.parse_heuristic(&key, depth + 1)?;
                }
                "include" => spec.include = Some(self.parse_terms_filter(&key, depth + 1)?),
                "exclude" => spec.exclude = Some(self.parse_terms_filter(&key, depth + 1)?),
                "background_filter" => {
                    spec.background_filter = Some(self.capture_embedded_query(depth + 1)?)
                }
                other => {
                    return Err(names::unknown_field(
                        "significant_text",
                        other,
                        &[
                            names::HEURISTICS,
                            &[
                                "shard_size",
                                "min_doc_count",
                                "shard_min_doc_count",
                                "size",
                                "field",
                                "source_fields",
                                "filter_duplicate_text",
                                "background_filter",
                                "include",
                                "exclude",
                            ],
                        ],
                    ));
                }
            }
        }
        if spec.field.is_empty() {
            return Err(self.error_at_prev("[significant_text] aggregation requires [field]"));
        }
        Ok(spec)
    }

    fn parse_adjacency_matrix_body(&mut self, depth: usize) -> QuorixResult<AdjacencyMatrixSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "object start '{' for adjacency_matrix")?;
        let mut filters = std::collections::BTreeMap::new();
        let mut separator = DEFAULT_ADJACENCY_MATRIX_SEPARATOR.to_owned();
        let mut show_only_intersecting = false;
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
                _ => return Err(self.error_at_prev("invalid [adjacency_matrix] object")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "':' in adjacency_matrix")?;
            match key.as_str() {
                "filters" => {
                    self.expect_byte(b'{', "'{' for adjacency_matrix.filters")?;
                    let mut ff = true;
                    loop {
                        match self.peek_ws() {
                            Some(b'}') => {
                                self.parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !ff => {
                                self.parser.read.eat(1);
                            }
                            Some(b'"') if ff => {}
                            _ => {
                                return Err(
                                    self.error_at_prev("invalid [adjacency_matrix.filters]")
                                );
                            }
                        }
                        ff = false;
                        let fname = self.read_string()?;
                        self.expect_byte(b':', "':' in adjacency_matrix.filters")?;
                        let q = self.capture_embedded_query(depth + 1)?;
                        filters.insert(fname, q);
                    }
                }
                "separator" => separator = self.read_string()?,
                "show_only_intersecting" => {
                    show_only_intersecting = self.read_bool_value("show_only_intersecting")?;
                }
                other => {
                    return Err(names::unknown_field(
                        "adjacency_matrix",
                        other,
                        &[&["separator", "filters", "show_only_intersecting"]],
                    ));
                }
            }
        }
        if filters.is_empty() {
            return Err(QuorixError::IllegalState {
                reason: format!("[{}] is missing : filters parameter", self.agg_name),
            });
        }
        if filters.len() > MAX_ADJACENCY_MATRIX_FILTERS {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Number of filters is too large, must be less than or equal to: [{MAX_ADJACENCY_MATRIX_FILTERS}] but was [{}]",
                    filters.len()
                ),
            });
        }
        Ok(AdjacencyMatrixSpec {
            filters,
            separator,
            show_only_intersecting,
        })
    }

    fn skip_empty_object_body(&mut self, agg_type: &str, depth: usize) -> QuorixResult<()> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', agg_type)?;
        match self.peek_ws() {
            Some(b'}') => {
                self.parser.read.eat(1);
                Ok(())
            }
            Some(b'"') => {
                let k = self.read_string()?;
                Err(names::parsing(format!(
                    "Unknown key for a START_OBJECT in [{agg_type}]: [{k}]."
                )))
            }
            Some(b) => Err(self.error_at_prev(format!(
                "expected '}}' in [{agg_type}], got '{}'",
                b as char
            ))),
            None => Err(self.error_at_prev(format!("unexpected EOF in [{agg_type}]"))),
        }
    }

    fn read_i64_value(&mut self, field_name: &str) -> QuorixResult<i64> {
        let first = self
            .skip_ws()
            .ok_or_else(|| self.error_at_prev(format!("expected integer for [{field_name}]")))?;
        let raw = self.read_number_raw(first)?;
        raw.parse::<i64>()
            .map_err(|_| self.error_at_prev(format!("invalid integer [{raw}] for [{field_name}]")))
    }

    fn read_point_buf(&mut self, field_name: &str, depth: usize) -> QuorixResult<OwnedPointValue> {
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
                        Some(_) if first => {}
                        _ => {
                            return Err(self.error_at_prev(format!(
                                "unexpected token in [{field_name}] geo_point object"
                            )));
                        }
                    }
                    first = false;
                    let key = self.read_string()?;
                    self.expect_byte(b':', field_name)?;
                    let value = self.read_point_buf(field_name, depth + 1)?;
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
                        _ => {
                            return Err(self.error_at_prev(format!(
                                "unexpected token in [{field_name}] geo_point array"
                            )));
                        }
                    }
                    first = false;
                    items.push(self.read_point_buf(field_name, depth + 1)?);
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
                let n = raw.parse::<f64>().map_err(|_| {
                    self.error_at_prev(format!("invalid numeric value [{raw}] for [{field_name}]"))
                })?;
                Ok(OwnedPointValue::Number(n))
            }
            Some(_) => Err(self.error_at_prev("geo_point expected")),
            None => Err(self.error(format!("unexpected EOF while reading [{field_name}]"))),
        }
    }

    /// Matches OpenSearch `GeoDistanceAggregationBuilder.parseGeoPoint`:
    /// strings go through `parse_point_text`; arrays accept up to two numeric/string coordinates
    /// (empty `[]` produces `(NaN, NaN)`); objects accept only numeric `lat` and `lon` and ignore
    /// other fields.
    fn parse_geo_distance_origin(
        &mut self,
        field_name: &str,
        depth: usize,
    ) -> QuorixResult<GeoPointValue> {
        self.check_depth(depth)?;
        match self.skip_ws() {
            Some(b'"') => {
                let s = self.read_string_after_quote()?;
                quorix_index::mapping::geo_point::parse_point_text(&s, false)
                    .map(|(lat, lon)| GeoPointValue { lat, lon })
                    .map_err(|cause| QuorixError::ParseException {
                        reason: cause.reason,
                        caused_by: cause.caused_by,
                    })
            }
            Some(b'[') => {
                let mut lon = f64::NAN;
                let mut lat = f64::NAN;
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
                        _ => {
                            return Err(self.error_at_prev(format!(
                                "malformed [{field_name}]: a geo point array must be of the form [lon, lat]"
                            )));
                        }
                    }
                    first = false;
                    let v = self.read_f64_value(field_name)?;
                    if lon.is_nan() {
                        lon = v;
                    } else if lat.is_nan() {
                        lat = v;
                    } else {
                        return Err(self.error_at_prev(
                            "malformed [origin]: a geo point array must be of the form [lon, lat]",
                        ));
                    }
                }
                Ok(GeoPointValue { lat, lon })
            }
            Some(b'{') => {
                let mut lat = f64::NAN;
                let mut lon = f64::NAN;
                let mut last_field: Option<String> = None;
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
                        Some(_) if first => {}
                        _ => {
                            return Err(self.error_at_prev(format!(
                                "unexpected token in [{field_name}] geo_point object"
                            )));
                        }
                    }
                    first = false;
                    let key = self.read_string()?;
                    self.expect_byte(b':', field_name)?;
                    last_field = Some(key.clone());
                    match (key.as_str(), self.peek_ws()) {
                        ("lat", Some(b)) if b == b'-' || b.is_ascii_digit() => {
                            self.parser.read.eat(1);
                            let raw = self.read_number_raw(b)?;
                            lat = raw.parse::<f64>().map_err(|_| {
                                self.error_at_prev(format!("invalid numeric value [{raw}]"))
                            })?;
                        }
                        ("lon", Some(b)) if b == b'-' || b.is_ascii_digit() => {
                            self.parser.read.eat(1);
                            let raw = self.read_number_raw(b)?;
                            lon = raw.parse::<f64>().map_err(|_| {
                                self.error_at_prev(format!("invalid numeric value [{raw}]"))
                            })?;
                        }
                        _ => self.skip_json_value(depth + 1)?,
                    }
                }
                if lat.is_nan() || lon.is_nan() {
                    let shown = last_field.as_deref().unwrap_or("null");
                    return Err(self.error_at_prev(format!(
                        "malformed [{shown}] geo point object. either [lat] or [lon] (or both) are missing"
                    )));
                }
                Ok(GeoPointValue { lat, lon })
            }
            Some(b'n') => {
                self.parse_literal_after_first(b"null")?;
                Err(QuorixError::IllegalArgument {
                    reason: "[geo_distance] origin doesn't support values of type: VALUE_NULL"
                        .to_owned(),
                })
            }
            Some(b @ (b't' | b'f')) => {
                let literal: &[u8] = if b == b't' { b"true" } else { b"false" };
                self.parse_literal_after_first(literal)?;
                Err(QuorixError::IllegalArgument {
                    reason: "[geo_distance] origin doesn't support values of type: VALUE_BOOLEAN"
                        .to_owned(),
                })
            }
            Some(b) if b == b'-' || b.is_ascii_digit() => {
                let _ = self.read_number_raw(b)?;
                Err(QuorixError::IllegalArgument {
                    reason: "[geo_distance] origin doesn't support values of type: VALUE_NUMBER"
                        .to_owned(),
                })
            }
            _ => Err(self.error_at_prev(format!(
                "Unexpected token while parsing geo point for [{field_name}]"
            ))),
        }
    }

    fn parse_geo_point_at(
        &mut self,
        field_name: &str,
        depth: usize,
        corner: quorix_index::mapping::geo_point::EffectivePoint,
    ) -> QuorixResult<GeoPointValue> {
        let buf = self.read_point_buf(field_name, depth)?;
        quorix_index::mapping::geo_point::one_point_at(
            &buf.as_point_value(),
            quorix_index::mapping::geo_point::PointRules::default(),
            corner,
        )
        .map(|(lat, lon)| GeoPointValue { lat, lon })
        .map_err(|cause| QuorixError::ParseException {
            reason: cause.reason,
            caused_by: cause.caused_by,
        })
    }

    fn parse_geo_grid_bounds(&mut self, depth: usize) -> QuorixResult<GeoGridBounds> {
        use quorix_index::mapping::geo_point::EffectivePoint;
        self.check_depth(depth)?;
        self.expect_byte(b'{', "bounds")?;
        let mut top = f64::NAN;
        let mut bottom = f64::NAN;
        let mut left = f64::NAN;
        let mut right = f64::NAN;
        let mut wkt_box: Option<quorix_index::mapping::geo_point::BboxCorners> = None;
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
                Some(_) if first => {}
                _ => return Err(self.error_at_prev("unexpected token in [bounds]")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "bounds")?;
            match key.as_str() {
                "top_left" => {
                    let p = self.parse_geo_point_at(
                        "bounds.top_left",
                        depth + 1,
                        EffectivePoint::TopLeft,
                    )?;
                    top = p.lat;
                    left = p.lon;
                }
                "bottom_right" => {
                    let p = self.parse_geo_point_at(
                        "bounds.bottom_right",
                        depth + 1,
                        EffectivePoint::BottomRight,
                    )?;
                    bottom = p.lat;
                    right = p.lon;
                }
                "top_right" => {
                    let p = self.parse_geo_point_at(
                        "bounds.top_right",
                        depth + 1,
                        EffectivePoint::TopRight,
                    )?;
                    top = p.lat;
                    right = p.lon;
                }
                "bottom_left" => {
                    let p = self.parse_geo_point_at(
                        "bounds.bottom_left",
                        depth + 1,
                        EffectivePoint::BottomLeft,
                    )?;
                    bottom = p.lat;
                    left = p.lon;
                }
                "top" => top = self.read_f64_value("top")?,
                "bottom" => bottom = self.read_f64_value("bottom")?,
                "left" => left = self.read_f64_value("left")?,
                "right" => right = self.read_f64_value("right")?,
                "wkt" => {
                    let wkt = self.read_string()?;
                    wkt_box = Some(
                        quorix_index::mapping::geo_point::parse_wkt_bbox(&wkt).map_err(
                            |cause| QuorixError::ParseException {
                                reason: cause.reason,
                                caused_by: cause.caused_by,
                            },
                        )?,
                    );
                }
                other => {
                    return Err(QuorixError::ParseException {
                        reason: format!("failed to parse bounding box. unexpected field [{other}]"),
                        caused_by: None,
                    });
                }
            }
        }
        let (top_left, bottom_right) = if let Some(((t, l), (b, r))) = wkt_box {
            if !top.is_nan() || !bottom.is_nan() || !left.is_nan() || !right.is_nan() {
                return Err(QuorixError::ParseException {
                    reason: "failed to parse bounding box. Conflicting definition found using well-known text and explicit corners.".to_owned(),
                    caused_by: None,
                });
            }
            (
                GeoPointValue { lat: t, lon: l },
                GeoPointValue { lat: b, lon: r },
            )
        } else if top.is_nan() || bottom.is_nan() || left.is_nan() || right.is_nan() {
            return Err(self.error_at_prev("missing bounding box corner in [bounds]"));
        } else {
            (
                GeoPointValue {
                    lat: top,
                    lon: left,
                },
                GeoPointValue {
                    lat: bottom,
                    lon: right,
                },
            )
        };
        Ok(GeoGridBounds {
            top_left,
            bottom_right,
        })
    }

    fn parse_composite_order(&mut self, ctx: &str) -> QuorixResult<CompositeSourceOrder> {
        let s = self.read_string()?;
        match s.as_str() {
            "asc" => Ok(CompositeSourceOrder::Asc),
            "desc" => Ok(CompositeSourceOrder::Desc),
            _ => Err(self.error_at_prev(format!(
                "invalid [order] value [{s}] in [{ctx}]; expected 'asc' or 'desc'"
            ))),
        }
    }

    fn parse_composite_key_value(&mut self, field_name: &str) -> QuorixResult<CompositeKeyValue> {
        match self.peek_ws() {
            Some(b'"') => Ok(CompositeKeyValue::String(self.read_string()?)),
            Some(b'n') => {
                self.parser.read.eat(1);
                self.parse_literal_after_first(b"null")?;
                Ok(CompositeKeyValue::Null)
            }
            Some(b't') => {
                self.parser.read.eat(1);
                self.parse_literal_after_first(b"true")?;
                Ok(CompositeKeyValue::Bool(true))
            }
            Some(b'f') => {
                self.parser.read.eat(1);
                self.parse_literal_after_first(b"false")?;
                Ok(CompositeKeyValue::Bool(false))
            }
            Some(b) if b.is_ascii_digit() || b == b'-' => {
                self.parser.read.eat(1);
                let raw = self.read_number_raw(b)?;
                if raw.contains(['.', 'e', 'E']) {
                    let f = raw.parse::<f64>().map_err(|_| {
                        self.error_at_prev(format!("invalid float [{raw}] for [{field_name}]"))
                    })?;
                    Ok(CompositeKeyValue::Float(f))
                } else {
                    if let Ok(i) = raw.parse::<i64>() {
                        return Ok(CompositeKeyValue::Integer(i));
                    }
                    let u = raw.parse::<u64>().map_err(|_| {
                        self.error_at_prev(format!("invalid integer [{raw}] for [{field_name}]"))
                    })?;
                    Ok(CompositeKeyValue::Unsigned(u))
                }
            }
            _ => Err(self.error_at_prev(format!(
                "expected string, number, or null in composite [after.{field_name}]"
            ))),
        }
    }

    fn parse_composite_source_body(
        &mut self,
        source_name: &str,
        depth: usize,
    ) -> QuorixResult<CompositeSourceSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "composite.sources")?;
        let mut spec: Option<CompositeSourceSpec> = None;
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
                Some(_) if first => {}
                _ => {
                    return Err(self.error_at_prev(format!(
                        "unexpected token in composite source [{source_name}]"
                    )));
                }
            }
            first = false;
            let kind_key = self.read_string()?;
            self.expect_byte(b':', "composite.sources")?;
            if spec.is_some() {
                return Err(self.error_at_prev(format!(
                    "composite source [{source_name}] must contain exactly one source type"
                )));
            }
            match kind_key.as_str() {
                "terms" => {
                    self.expect_byte(b'{', "composite.terms")?;
                    let mut field: Option<String> = None;
                    let mut order = CompositeSourceOrder::Asc;
                    let mut missing_bucket = false;
                    let mut f1 = true;
                    loop {
                        match self.peek_ws() {
                            Some(b'}') => {
                                self.parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !f1 => self.parser.read.eat(1),
                            Some(_) if f1 => {}
                            _ => {
                                return Err(self.error_at_prev(
                                    "unexpected token in composite [terms] source",
                                ));
                            }
                        }
                        f1 = false;
                        let k = self.read_string()?;
                        self.expect_byte(b':', "composite.terms")?;
                        match k.as_str() {
                            "field" => field = Some(self.read_string()?),
                            "order" => order = self.parse_composite_order("composite.terms")?,
                            "missing_bucket" => {
                                missing_bucket = self.read_bool_value("missing_bucket")?;
                            }
                            other => self.composite_other("terms", other, &[])?,
                        }
                    }
                    let field = self.field_or_script(field, self.value_slot)?;
                    spec = Some(CompositeSourceSpec::Terms(CompositeTermsSourceSpec {
                        field,
                        order,
                        missing_bucket,
                    }));
                }
                "histogram" => {
                    self.expect_byte(b'{', "composite.histogram")?;
                    let mut field: Option<String> = None;
                    let mut interval: Option<f64> = None;
                    let mut order = CompositeSourceOrder::Asc;
                    let mut missing_bucket = false;
                    let mut f1 = true;
                    loop {
                        match self.peek_ws() {
                            Some(b'}') => {
                                self.parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !f1 => self.parser.read.eat(1),
                            Some(_) if f1 => {}
                            _ => {
                                return Err(self.error_at_prev(
                                    "unexpected token in composite [histogram] source",
                                ));
                            }
                        }
                        f1 = false;
                        let k = self.read_string()?;
                        self.expect_byte(b':', "composite.histogram")?;
                        match k.as_str() {
                            "field" => field = Some(self.read_string()?),
                            "interval" => interval = Some(self.read_f64_value("interval")?),
                            "order" => order = self.parse_composite_order("composite.histogram")?,
                            "missing_bucket" => {
                                missing_bucket = self.read_bool_value("missing_bucket")?;
                            }
                            other => self.composite_other("histogram", other, &["interval"])?,
                        }
                    }
                    let field = self.field_or_script(field, self.value_slot)?;
                    let interval = interval.ok_or_else(|| {
                        self.error_at_prev(format!(
                            "missing [interval] in composite histogram source [{source_name}]"
                        ))
                    })?;
                    if !interval.is_finite() || interval <= 0.0 {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "composite histogram [interval] must be positive and finite, got {interval}"
                            ),
                        });
                    }
                    spec = Some(CompositeSourceSpec::Histogram(
                        CompositeHistogramSourceSpec {
                            field,
                            interval,
                            order,
                            missing_bucket,
                        },
                    ));
                }
                "date_histogram" => {
                    self.expect_byte(b'{', "composite.date_histogram")?;
                    let mut field: Option<String> = None;
                    let mut calendar_interval: Option<CalendarInterval> = None;
                    let mut fixed_interval: Option<FixedInterval> = None;
                    let mut time_zone: Option<String> = None;
                    let mut offset: Option<String> = None;
                    let mut dh_format: Option<String> = None;
                    let mut order = CompositeSourceOrder::Asc;
                    let mut missing_bucket = false;
                    let mut f1 = true;
                    loop {
                        match self.peek_ws() {
                            Some(b'}') => {
                                self.parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !f1 => self.parser.read.eat(1),
                            Some(_) if f1 => {}
                            _ => {
                                return Err(self.error_at_prev(
                                    "unexpected token in composite [date_histogram] source",
                                ));
                            }
                        }
                        f1 = false;
                        let k = self.read_string()?;
                        self.expect_byte(b':', "composite.date_histogram")?;
                        match k.as_str() {
                            "field" => field = Some(self.read_string()?),
                            "calendar_interval" => {
                                let s = self.read_string()?;
                                calendar_interval =
                                    Some(CalendarInterval::parse(&s).ok_or_else(|| {
                                        self.error_at_prev(format!(
                                            "invalid [calendar_interval] value [{s}] in composite.date_histogram"
                                        ))
                                    })?);
                            }
                            "fixed_interval" => {
                                let s = self.read_string()?;
                                fixed_interval = Some(FixedInterval::parse(&s).ok_or_else(|| {
                                    self.error_at_prev(format!(
                                        "invalid [fixed_interval] value [{s}] in composite.date_histogram"
                                    ))
                                })?);
                            }
                            "interval" => {
                                // Deprecated alias for `calendar_interval` / `fixed_interval`.
                                let s = self.read_string()?;
                                if let Some(cal) = CalendarInterval::parse(&s) {
                                    calendar_interval = Some(cal);
                                } else if let Some(fixed) = FixedInterval::parse(&s) {
                                    fixed_interval = Some(fixed);
                                } else {
                                    return Err(self.error_at_prev(format!(
                                        "invalid [interval] value [{s}] in composite.date_histogram"
                                    )));
                                }
                            }
                            "time_zone" => time_zone = Some(self.read_string()?),
                            "offset" => offset = Some(self.read_offset()?),
                            "format" => dh_format = Some(self.read_date_format()?),
                            "order" => {
                                order = self.parse_composite_order("composite.date_histogram")?;
                            }
                            "missing_bucket" => {
                                missing_bucket = self.read_bool_value("missing_bucket")?;
                            }
                            other => self.composite_other(
                                "date_histogram",
                                other,
                                &[
                                    "format",
                                    "interval",
                                    "calendar_interval",
                                    "fixed_interval",
                                    "offset",
                                    "time_zone",
                                ],
                            )?,
                        }
                    }
                    let field = self.field_or_script(field, self.value_slot)?;
                    if calendar_interval.is_some() && fixed_interval.is_some() {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "composite date_histogram source [{source_name}] cannot specify both [calendar_interval] and [fixed_interval]"
                            ),
                        });
                    }
                    if calendar_interval.is_none() && fixed_interval.is_none() {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "composite date_histogram source [{source_name}] requires [calendar_interval] or [fixed_interval]"
                            ),
                        });
                    }
                    spec = Some(CompositeSourceSpec::DateHistogram(
                        CompositeDateHistogramSourceSpec {
                            field,
                            calendar_interval,
                            fixed_interval,
                            time_zone,
                            offset,
                            format: dh_format,
                            order,
                            missing_bucket,
                        },
                    ));
                }
                "geotile_grid" => {
                    self.expect_byte(b'{', "composite.geotile_grid")?;
                    let mut field: Option<String> = None;
                    let mut precision = DEFAULT_GEOTILE_GRID_PRECISION;
                    let mut bounds: Option<GeoGridBounds> = None;
                    let mut order = CompositeSourceOrder::Asc;
                    let mut missing_bucket = false;
                    let mut f1 = true;
                    loop {
                        match self.peek_ws() {
                            Some(b'}') => {
                                self.parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !f1 => self.parser.read.eat(1),
                            Some(_) if f1 => {}
                            _ => {
                                return Err(self.error_at_prev(
                                    "unexpected token in composite [geotile_grid] source",
                                ));
                            }
                        }
                        f1 = false;
                        let k = self.read_string()?;
                        self.expect_byte(b':', "composite.geotile_grid")?;
                        match k.as_str() {
                            "field" => field = Some(self.read_string()?),
                            "precision" => {
                                let p = self.read_u64_value("precision")?;
                                if p > 29 {
                                    return Err(names::unknown_field_text(&format!(
                                        "geotile_grid [precision] must be in 0..=29, got {p}"
                                    )));
                                }
                                precision = p as u8;
                            }
                            "bounds" => bounds = Some(self.parse_geo_grid_bounds(depth + 1)?),
                            "order" => {
                                order = self.parse_composite_order("composite.geotile_grid")?;
                            }
                            "missing_bucket" => {
                                missing_bucket = self.read_bool_value("missing_bucket")?;
                            }
                            other => self.composite_other(
                                "geotile_grid",
                                other,
                                &["precision", "bounds"],
                            )?,
                        }
                    }
                    let field = field.ok_or_else(|| {
                        self.error_at_prev(format!(
                            "missing [field] in composite geotile_grid source [{source_name}]"
                        ))
                    })?;
                    spec = Some(CompositeSourceSpec::GeotileGrid(
                        CompositeGeotileGridSourceSpec {
                            field,
                            precision,
                            bounds,
                            order,
                            missing_bucket,
                        },
                    ));
                }
                other => {
                    return Err(self.error_at_prev(format!(
                        "unsupported composite source type [{other}] in [{source_name}]; expected terms, histogram, date_histogram, or geotile_grid"
                    )));
                }
            }
        }
        spec.ok_or_else(|| {
            self.error_at_prev(format!(
                "empty composite source definition for [{source_name}]"
            ))
        })
    }

    fn parse_composite_body(&mut self, depth: usize) -> QuorixResult<CompositeSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "composite")?;
        let mut size = DEFAULT_COMPOSITE_SIZE;
        let mut sources: Vec<CompositeSource> = Vec::new();
        let mut sources_given = false;
        let mut after_key: Option<std::collections::BTreeMap<String, CompositeKeyValue>> = None;
        let mut first = true;
        loop {
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                    break;
                }
                Some(b',') if !first => self.parser.read.eat(1),
                Some(_) if first => {}
                _ => return Err(self.error_at_prev("unexpected token in [composite]")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "composite")?;
            match key.as_str() {
                "size" => {
                    let s = self.read_u64_value("size")?;
                    if s == 0 {
                        return Err(QuorixError::IllegalArgument {
                            reason: "composite [size] must be > 0".to_owned(),
                        });
                    }
                    size = s as usize;
                }
                "sources" => {
                    sources_given = true;
                    self.expect_byte(b'[', "composite.sources")?;
                    let mut sf = true;
                    loop {
                        match self.peek_ws() {
                            Some(b']') => {
                                self.parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !sf => self.parser.read.eat(1),
                            Some(_) if sf => {}
                            _ => {
                                return Err(
                                    self.error_at_prev("unexpected token in [composite.sources]")
                                );
                            }
                        }
                        sf = false;
                        self.expect_byte(b'{', "composite.sources[]")?;
                        let src_name = self.read_string()?;
                        self.expect_byte(b':', "composite.sources[]")?;
                        self.value_slot = u32::try_from(sources.len()).unwrap_or(u32::MAX);
                        self.composite_missing_order = None;
                        let src_spec = self.parse_composite_source_body(&src_name, depth + 1)?;
                        self.value_slot = 0;
                        self.expect_byte(b'}', "composite.sources[]")?;
                        let missing_order = self.composite_missing_order.take().unwrap_or_default();
                        if missing_order != CompositeMissingOrder::Default
                            && !src_spec.missing_bucket()
                        {
                            return Err(QuorixError::IllegalArgument {
                                reason: "missing_order require missing_bucket is true".to_owned(),
                            });
                        }
                        sources.push(CompositeSource {
                            name: src_name,
                            spec: src_spec,
                            missing_order,
                        });
                    }
                }
                "after" => {
                    self.expect_byte(b'{', "composite.after")?;
                    let mut map = std::collections::BTreeMap::new();
                    let mut af = true;
                    loop {
                        match self.peek_ws() {
                            Some(b'}') => {
                                self.parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !af => self.parser.read.eat(1),
                            Some(_) if af => {}
                            _ => {
                                return Err(
                                    self.error_at_prev("unexpected token in [composite.after]")
                                );
                            }
                        }
                        af = false;
                        let k = self.read_string()?;
                        self.expect_byte(b':', "composite.after")?;
                        let v = self.parse_composite_key_value(&k)?;
                        map.insert(k, v);
                    }
                    after_key = Some(map);
                }
                other => {
                    return Err(names::unknown_field(
                        "composite",
                        other,
                        &[&["sources", "size", "after"]],
                    ));
                }
            }
        }
        if !sources_given {
            return Err(QuorixError::IllegalArgument {
                reason: "Required [sources]".to_owned(),
            });
        }
        if sources.is_empty() {
            return Err(names::unknown_field_text(
                "Composite [sources] cannot be null or empty",
            ));
        }
        let mut seen = std::collections::HashSet::new();
        let mut duplicates: Vec<&str> = Vec::new();
        for src in &sources {
            if !seen.insert(src.name.as_str()) && !duplicates.contains(&src.name.as_str()) {
                duplicates.push(&src.name);
            }
        }
        if !duplicates.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Composite source names must be unique, found duplicates: [{}]",
                    duplicates.join(", ")
                ),
            });
        }
        if let Some(after) = &after_key {
            for (k, v) in after {
                let Some(src) = sources.iter().find(|s| s.name == *k) else {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "after_key contains field [{k}] which does not match any source"
                        ),
                    });
                };
                if matches!(v, CompositeKeyValue::Null) && !src.spec.missing_bucket() {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "Invalid value for [after.{k}], expected comparable, got [null]"
                        ),
                    });
                }
            }
        }
        Ok(CompositeSpec {
            size,
            sources,
            after_key,
        })
    }

    fn parse_filters_body(&mut self, depth: usize) -> QuorixResult<FiltersSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "filters")?;
        let mut filters: Option<FiltersInput> = None;
        let mut other_bucket: Option<bool> = None;
        let mut other_bucket_key: Option<String> = None;
        let mut first = true;
        loop {
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                    break;
                }
                Some(b',') if !first => self.parser.read.eat(1),
                Some(_) if first => {}
                _ => return Err(self.error_at_prev("unexpected token in [filters]")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "filters")?;
            match key.as_str() {
                "other_bucket" => other_bucket = Some(self.read_bool_value("other_bucket")?),
                "other_bucket_key" => other_bucket_key = Some(self.read_string()?),
                "filters" => match self.peek_ws() {
                    Some(b'{') => {
                        self.parser.read.eat(1);
                        let mut map = std::collections::BTreeMap::new();
                        let mut ff = true;
                        loop {
                            match self.peek_ws() {
                                Some(b'}') => {
                                    self.parser.read.eat(1);
                                    break;
                                }
                                Some(b',') if !ff => self.parser.read.eat(1),
                                Some(_) if ff => {}
                                _ => {
                                    return Err(
                                        self.error_at_prev("unexpected token in [filters.filters]")
                                    );
                                }
                            }
                            ff = false;
                            let fname = self.read_string()?;
                            self.expect_byte(b':', "filters.filters")?;
                            let q = self.capture_embedded_query(depth + 1)?;
                            map.insert(fname, q);
                        }
                        filters = Some(FiltersInput::Keyed(map));
                    }
                    Some(b'[') => {
                        self.parser.read.eat(1);
                        let mut list = Vec::new();
                        let mut ff = true;
                        loop {
                            match self.peek_ws() {
                                Some(b']') => {
                                    self.parser.read.eat(1);
                                    break;
                                }
                                Some(b',') if !ff => self.parser.read.eat(1),
                                Some(_) if ff => {}
                                _ => {
                                    return Err(
                                        self.error_at_prev("unexpected token in [filters.filters]")
                                    );
                                }
                            }
                            ff = false;
                            let q = self.capture_embedded_query(depth + 1)?;
                            list.push(q);
                        }
                        filters = Some(FiltersInput::Anonymous(list));
                    }
                    _ => {
                        return Err(self.error_at_prev(
                            "[filters.filters] must be a JSON object (keyed) or array (anonymous)",
                        ));
                    }
                },
                other => return Err(self.unknown_key(other)),
            }
        }
        let empty = match &filters {
            None => true,
            Some(FiltersInput::Keyed(map)) => map.is_empty(),
            Some(FiltersInput::Anonymous(list)) => list.is_empty(),
        };
        let Some(filters) = filters.filter(|_| !empty) else {
            return Err(QuorixError::IllegalArgument {
                reason: "[filters] cannot be empty.".to_owned(),
            });
        };
        // A custom `other_bucket_key` enables the other bucket unless it is set explicitly.
        let other_bucket = other_bucket.unwrap_or(other_bucket_key.is_some());
        Ok(FiltersSpec {
            filters,
            other_bucket,
            other_bucket_key,
        })
    }

    fn parse_missing_body(&mut self, depth: usize) -> QuorixResult<MissingSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "missing")?;
        let mut field: Option<String> = None;
        let mut first = true;
        loop {
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                    break;
                }
                Some(b',') if !first => self.parser.read.eat(1),
                Some(_) if first => {}
                _ => return Err(self.error_at_prev("unexpected token in [missing]")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "missing")?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                other => self.other_param("missing", other, &[VALUES_SOURCE, FORMAT, SCRIPT])?,
            }
        }
        let field = self.field_or_script(field, 0)?;
        Ok(MissingSpec { field })
    }

    fn parse_sampler_body(&mut self, depth: usize) -> QuorixResult<SamplerSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "sampler")?;
        let mut shard_size: Option<usize> = None;
        let mut first = true;
        loop {
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                    break;
                }
                Some(b',') if !first => self.parser.read.eat(1),
                Some(_) if first => {}
                _ => return Err(self.error_at_prev("unexpected token in [sampler]")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "sampler")?;
            match key.as_str() {
                "shard_size" => {
                    let v = self.read_i64_value("shard_size")?;
                    shard_size = Some(usize::try_from(v).unwrap_or(0));
                }
                other => {
                    return Err(names::parsing(format!(
                        "Unsupported property \"{other}\" for aggregation \"{}",
                        self.agg_name
                    )));
                }
            }
        }
        if shard_size == Some(0) {
            return Err(QuorixError::IllegalArgument {
                reason: "numHits must be > 0; please use TotalHitCountCollectorManager if you \
                         just need the total hit count"
                    .to_owned(),
            });
        }
        Ok(SamplerSpec {
            shard_size: shard_size.or(Some(DEFAULT_SAMPLER_SHARD_SIZE)),
        })
    }

    fn parse_diversified_sampler_body(
        &mut self,
        depth: usize,
    ) -> QuorixResult<DiversifiedSamplerSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "diversified_sampler")?;
        let mut field: Option<String> = None;
        let mut shard_size: Option<usize> = None;
        let mut max_docs_per_value: Option<usize> = None;
        let mut execution_hint: Option<String> = None;
        let mut first = true;
        loop {
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                    break;
                }
                Some(b',') if !first => self.parser.read.eat(1),
                Some(_) if first => {}
                _ => return Err(self.error_at_prev("unexpected token in [diversified_sampler]")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "diversified_sampler")?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                "shard_size" | "max_docs_per_value" => {
                    let v = self.read_i64_value(&key)?;
                    if v < 0 {
                        let (what, field) = if key == "shard_size" {
                            ("shardSize", "shard_size")
                        } else {
                            ("maxDocsPerValue", "max_docs_per_value")
                        };
                        return Err(names::failed_field(
                            "diversified_sampler",
                            field,
                            "illegal_argument_exception",
                            format!(
                                "[{what}] must be greater than or equal to 0. Found [{v}] in [{}]",
                                self.agg_name
                            ),
                        ));
                    }
                    if key == "shard_size" {
                        shard_size = Some(v as usize);
                    } else {
                        max_docs_per_value = Some(v as usize);
                    }
                }
                "execution_hint" => execution_hint = Some(self.read_string()?),
                other => self.other_param(
                    "diversified_sampler",
                    other,
                    &[
                        VALUES_SOURCE,
                        SCRIPT,
                        &["shard_size", "max_docs_per_value", "execution_hint"],
                    ],
                )?,
            }
        }
        if shard_size == Some(0) {
            return Err(QuorixError::IllegalArgument {
                reason: "diversified_sampler [shard_size] must be > 0".to_owned(),
            });
        }
        if field.is_none() {
            return Err(QuorixError::IllegalArgument {
                reason: "Required one of fields [field, script], but none were specified. "
                    .to_owned(),
            });
        }
        Ok(DiversifiedSamplerSpec {
            field,
            shard_size: shard_size.or(Some(DEFAULT_SAMPLER_SHARD_SIZE)),
            max_docs_per_value: max_docs_per_value.or(Some(DEFAULT_DIVERSIFIED_MAX_DOCS_PER_VALUE)),
            execution_hint,
        })
    }

    fn parse_geo_distance_body(&mut self, depth: usize) -> QuorixResult<GeoDistanceSpec> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', "geo_distance")?;
        let mut field: Option<String> = None;
        let mut origin: Option<GeoPointValue> = None;
        let mut unit = "m".to_owned();
        let mut distance_type = "arc".to_owned();
        let mut keyed = false;
        let mut ranges: Vec<GeoDistanceRangeEntry> = Vec::new();
        let mut first = true;
        loop {
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                    break;
                }
                Some(b',') if !first => self.parser.read.eat(1),
                Some(_) if first => {}
                _ => return Err(self.error_at_prev("unexpected token in [geo_distance]")),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', "geo_distance")?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                "origin" | "center" | "point" | "por" => {
                    origin = Some(
                        self.parse_geo_distance_origin("geo_distance.origin", depth + 1)
                            .map_err(|err| {
                                let reason = err.formatted_reason().into_owned();
                                // OpenSearch rejects VALUE_NUMBER/VALUE_NULL directly with the
                                // parser token message rather than wrapping `failed to parse field`.
                                if reason.starts_with("[geo_distance] origin doesn't support") {
                                    return QuorixError::Parsing {
                                        reason: format!("__x_content_parse: {reason}"),
                                        line: None,
                                        col: None,
                                        caused_by: None,
                                    };
                                }
                                let (inner_line, inner_col, inner_cause) = match &err {
                                    QuorixError::Parsing {
                                        line,
                                        col,
                                        caused_by,
                                        ..
                                    } => (*line, *col, caused_by.clone()),
                                    QuorixError::ParseException { caused_by, .. } => {
                                        (None, None, caused_by.clone())
                                    }
                                    _ => (None, None, None),
                                };
                                let mut wrapped = quorix_common::CausedBy::new(
                                    err.error_type(),
                                    reason,
                                );
                                wrapped.line = inner_line;
                                wrapped.col = inner_col;
                                wrapped.caused_by = inner_cause;
                                QuorixError::Parsing {
                                    reason: format!(
                                        "__x_content_parse: [geo_distance] failed to parse field [{key}]"
                                    ),
                                    line: None,
                                    col: None,
                                    caused_by: Some(Box::new(wrapped)),
                                }
                            })?,
                    );
                }
                "unit" => {
                    let u = self.read_string()?;
                    let _ = quorix_query::GeoDistanceUnit::parse(&u)?;
                    unit = u;
                }
                "distance_type" => {
                    let dt = self.read_string()?;
                    let _ = quorix_query::GeoDistanceType::parse(&dt)?;
                    distance_type = dt;
                }
                "keyed" => keyed = self.read_bool_value("keyed")?,
                "ranges" => {
                    self.expect_byte(b'[', "geo_distance.ranges")?;
                    let mut rf = true;
                    loop {
                        match self.peek_ws() {
                            Some(b']') => {
                                self.parser.read.eat(1);
                                break;
                            }
                            Some(b',') if !rf => self.parser.read.eat(1),
                            Some(_) if rf => {}
                            _ => {
                                return Err(
                                    self.error_at_prev("unexpected token in [geo_distance.ranges]")
                                );
                            }
                        }
                        rf = false;
                        self.expect_byte(b'{', "geo_distance.ranges[]")?;
                        let mut rkey: Option<String> = None;
                        let mut from: Option<f64> = None;
                        let mut to: Option<f64> = None;
                        let mut ef = true;
                        loop {
                            match self.peek_ws() {
                                Some(b'}') => {
                                    self.parser.read.eat(1);
                                    break;
                                }
                                Some(b',') if !ef => self.parser.read.eat(1),
                                Some(_) if ef => {}
                                _ => {
                                    return Err(self.error_at_prev(
                                        "unexpected token in [geo_distance.ranges[]]",
                                    ));
                                }
                            }
                            ef = false;
                            let rk = self.read_string()?;
                            self.expect_byte(b':', "geo_distance.ranges[]")?;
                            match rk.as_str() {
                                "key" => rkey = Some(self.read_string()?),
                                "from" => from = self.read_nullable_f64("from")?,
                                "to" => to = self.read_nullable_f64("to")?,
                                other => {
                                    return Err(names::parsing(format!(
                                        "Failed to parse object: unknown field [{other}] found"
                                    )));
                                }
                            }
                        }
                        ranges.push(GeoDistanceRangeEntry {
                            key: rkey,
                            from,
                            to,
                        });
                    }
                }
                other => self.other_param(
                    "geo_distance",
                    other,
                    &[
                        VALUES_SOURCE,
                        SCRIPT,
                        &[
                            "keyed",
                            "ranges",
                            "origin",
                            "center",
                            "point",
                            "por",
                            "unit",
                            "distance_type",
                        ],
                    ],
                )?,
            }
        }
        let field = self.field_or_script(field, 0)?;
        let origin = origin.ok_or_else(|| QuorixError::IllegalArgument {
            reason: "missing [origin] in [geo_distance] agg".to_owned(),
        })?;
        if ranges.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "geo_distance requires at least one entry in [ranges]".to_owned(),
            });
        }
        Ok(GeoDistanceSpec {
            field,
            origin,
            unit,
            distance_type,
            keyed,
            ranges,
        })
    }

    fn parse_geohash_grid_body(&mut self, depth: usize) -> QuorixResult<GeohashGridSpec> {
        let (field, precision, size, shard_size, bounds) = self.parse_geo_grid_common(
            "geohash_grid",
            DEFAULT_GEOHASH_GRID_PRECISION,
            1,
            12,
            depth,
        )?;
        Ok(GeohashGridSpec {
            field,
            precision,
            size,
            shard_size,
            bounds,
        })
    }

    fn parse_geotile_grid_body(&mut self, depth: usize) -> QuorixResult<GeotileGridSpec> {
        let (field, precision, size, shard_size, bounds) = self.parse_geo_grid_common(
            "geotile_grid",
            DEFAULT_GEOTILE_GRID_PRECISION,
            0,
            29,
            depth,
        )?;
        Ok(GeotileGridSpec {
            field,
            precision,
            size,
            shard_size,
            bounds,
        })
    }

    fn parse_geohex_grid_body(&mut self, depth: usize) -> QuorixResult<GeohexGridSpec> {
        let (field, precision, size, shard_size, bounds) =
            self.parse_geo_grid_common("geohex_grid", DEFAULT_GEOHEX_GRID_PRECISION, 0, 15, depth)?;
        Ok(GeohexGridSpec {
            field,
            precision,
            size,
            shard_size,
            bounds,
        })
    }

    fn parse_geo_grid_common(
        &mut self,
        agg_type: &str,
        default_precision: u8,
        min_precision: u8,
        max_precision: u8,
        depth: usize,
    ) -> QuorixResult<ParsedGeoGridParams> {
        self.check_depth(depth)?;
        self.expect_byte(b'{', agg_type)?;
        let mut field: Option<String> = None;
        let mut precision = default_precision;
        let mut size = DEFAULT_GEO_GRID_SIZE;
        let mut shard_size: Option<i64> = None;
        let mut bounds: Option<GeoGridBounds> = None;
        let mut first = true;
        loop {
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                    break;
                }
                Some(b',') if !first => self.parser.read.eat(1),
                Some(_) if first => {}
                _ => return Err(self.error_at_prev(format!("unexpected token in [{agg_type}]"))),
            }
            first = false;
            let key = self.read_string()?;
            self.expect_byte(b':', agg_type)?;
            match key.as_str() {
                "field" => field = Some(self.read_string()?),
                "precision" => {
                    if agg_type == "geohash_grid" && self.peek_ws() == Some(b'"') {
                        let s = self.read_string()?;
                        let parsed = if let Ok(level) = s.trim().parse::<i64>() {
                            if !(1..=12).contains(&level) {
                                return Err(names::unknown_field_text(&format!(
                                    "Invalid geohash aggregation precision of {level}. Must be between 1 and 12."
                                )));
                            }
                            level as u8
                        } else if let Ok(meters) = quorix_query::parse_distance_str(&s) {
                            let level =
                                quorix_index::mapping::geo_point::geohash_levels_for_precision(
                                    meters,
                                );
                            if !(1..=12).contains(&level) {
                                return Err(names::unknown_field_text(&format!(
                                    "precision too high [{s}]"
                                )));
                            }
                            level as u8
                        } else {
                            return Err(names::unknown_field_text(&format!(
                                "For input string: \"{s}\""
                            )));
                        };
                        precision = parsed;
                    } else {
                        let p = self.read_u64_value("precision")?;
                        if p < u64::from(min_precision) || p > u64::from(max_precision) {
                            return Err(names::unknown_field_text(&format!(
                                "{agg_type} [precision] must be in {min_precision}..={max_precision}, got {p}"
                            )));
                        }
                        precision = p as u8;
                    }
                }
                "size" => {
                    let s = self.read_u64_value("size")?;
                    if s == 0 {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("{agg_type} [size] must be > 0"),
                        });
                    }
                    size = s as usize;
                }
                "shard_size" => {
                    let ss = self.read_i64_value("shard_size")?;
                    if ss == 0 || ss < -1 {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("{agg_type} [shard_size] must be > 0 or -1, got {ss}"),
                        });
                    }
                    shard_size = Some(ss);
                }
                "bounds" => bounds = Some(self.parse_geo_grid_bounds(depth + 1)?),
                other => self.other_param(
                    agg_type,
                    other,
                    &[
                        VALUES_SOURCE,
                        &["precision", "size", "shard_size", "bounds"],
                    ],
                )?,
            }
        }
        let field = self.field_or_script(field, 0)?;
        Ok((field, precision, size, shard_size, bounds))
    }
}

type ParsedGeoGridParams = (String, u8, usize, Option<i64>, Option<GeoGridBounds>);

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

/// Field names of a `docvalue_fields` value: strings or `{field, format}` objects.
fn docvalue_field_names(raw: &str) -> Vec<String> {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(raw) else {
        return Vec::new();
    };
    let entries = match value {
        serde_json::Value::Array(items) => items,
        other => vec![other],
    };
    entries
        .iter()
        .filter_map(|entry| match entry {
            serde_json::Value::String(name) => Some(name.clone()),
            serde_json::Value::Object(obj) => obj
                .get("field")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod validation_tests {
    use super::*;

    #[test]
    fn bucket_counts_and_moving_avg_minimize_table() {
        let cases = [
            (r#"{"t":{"terms":{"field":"k","size":0}}}"#, false),
            (r#"{"t":{"terms":{"field":"k","shard_size":0}}}"#, false),
            (r#"{"t":{"terms":{"field":"k","size":-1}}}"#, false),
            (
                r#"{"t":{"multi_terms":{"terms":[{"field":"k"}],"size":0}}}"#,
                false,
            ),
            (
                r#"{"t":{"significant_terms":{"field":"k","size":0}}}"#,
                false,
            ),
            (
                r#"{"t":{"significant_text":{"field":"t","size":0}}}"#,
                false,
            ),
            (
                r#"{"d":{"date_histogram":{"field":"ts","fixed_interval":"1d"},"aggs":{"m":{"avg":{"field":"n"}},"mv":{"moving_avg":{"buckets_path":"m","minimize":true,"model":"holt"}}}}}"#,
                true,
            ),
            (
                r#"{"d":{"date_histogram":{"field":"ts","fixed_interval":"1d"},"aggs":{"m":{"avg":{"field":"n"}},"mv":{"moving_avg":{"buckets_path":"m","minimize":true,"model":"simple"}}}}}"#,
                false,
            ),
            (
                r#"{"d":{"date_histogram":{"field":"ts","fixed_interval":"1d"},"aggs":{"m":{"avg":{"field":"n"}},"mv":{"moving_avg":{"buckets_path":"m","model":"linear","minimize":true}}}}}"#,
                false,
            ),
        ];
        for (json, should_ok) in cases {
            let res = parse_aggs_bytes(json.as_bytes());
            assert_eq!(res.is_ok(), should_ok, "case: {json} -> {res:?}");
        }
    }

    #[test]
    fn placement_and_empty_body_refusals_table() {
        let cases = [
            (r#"{"r":{"reverse_nested":{}}}"#, false),
            (
                r#"{"n":{"nested":{"path":"c"},"aggs":{"r":{"reverse_nested":{}}}}}"#,
                true,
            ),
            (
                r#"{"c":{"composite":{"sources":[{"a":{"terms":{"field":"k"}}}],"after":{"b":1}}}}"#,
                false,
            ),
            (
                r#"{"c":{"composite":{"sources":[{"a":{"terms":{"field":"k"}}}],"after":{"a":"x"}}}}"#,
                true,
            ),
            (
                r#"{"c":{"composite":{"sources":[{"a":{"terms":{"field":"k"}}}],"after":{"a":null}}}}"#,
                false,
            ),
            (
                r#"{"c":{"composite":{"sources":[{"a":{"terms":{"field":"k","missing_bucket":true}}}],"after":{"a":null}}}}"#,
                true,
            ),
            (
                r#"{"n":{"nested":{"path":"c"},"aggs":{"r":{"reverse_nested":{},"aggs":{"s":{"reverse_nested":{}}}}}}}"#,
                true,
            ),
            (r#"{"g":{"global":{"a":1}}}"#, false),
            (r#"{"g":{"global":{}}}"#, true),
        ];
        for (json, should_ok) in cases {
            let res = parse_aggs_bytes(json.as_bytes());
            assert_eq!(res.is_ok(), should_ok, "case: {json} -> {res:?}");
        }
    }

    #[test]
    fn invalid_geo_distance_origin_is_x_content_parse_exception() {
        for origin in [
            r#""52,13,4""#,
            r#""U33""#,
            r#"{}"#,
            r#"{"lat":52}"#,
            r#"{"geohash":"u33"}"#,
            r#"{"type":"Point","coordinates":[13,52]}"#,
        ] {
            let raw = format!(
                r#"{{"a":{{"geo_distance":{{"field":"g","origin":{origin},"ranges":[{{"to":10}}]}}}}}}"#
            );
            let err = parse_aggs_bytes(raw.as_bytes()).unwrap_err();
            let QuorixError::Parsing {
                reason,
                line,
                caused_by,
                ..
            } = err
            else {
                panic!("expected Parsing for origin={origin}, got {err:?}");
            };
            assert!(
                reason.starts_with(
                    "__x_content_parse: [geo_distance] failed to parse field [origin]"
                ),
                "origin={origin}: {reason}"
            );
            assert_eq!(line, None, "origin={origin}");
            assert!(caused_by.is_some(), "origin={origin}: missing caused_by");
            if matches!(
                origin,
                r#"{}"#
                    | r#"{"lat":52}"#
                    | r#"{"geohash":"u33"}"#
                    | r#"{"type":"Point","coordinates":[13,52]}"#
            ) {
                let cb = caused_by.as_deref().expect("caused_by");
                assert_eq!(cb.line, Some(1), "origin={origin}");
                assert!(cb.col.is_some(), "origin={origin}");
            }
            if origin == r#""52,13,4""# {
                assert_eq!(
                    caused_by.as_deref().map(|c| c.error_type.as_str()),
                    Some("parse_exception"),
                    "origin={origin}: {caused_by:?}"
                );
            }
            if origin == r#""U33""# {
                let inner = caused_by
                    .as_deref()
                    .and_then(|c| c.caused_by.as_deref())
                    .expect("inner geohash cause");
                assert_eq!(inner.error_type, "illegal_argument_exception");
            }
        }
        for (origin, token) in [
            ("5", "VALUE_NUMBER"),
            ("null", "VALUE_NULL"),
            ("true", "VALUE_BOOLEAN"),
            ("false", "VALUE_BOOLEAN"),
        ] {
            let raw = format!(
                r#"{{"a":{{"geo_distance":{{"field":"g","origin":{origin},"ranges":[{{"to":10}}]}}}}}}"#
            );
            let err = parse_aggs_bytes(raw.as_bytes()).unwrap_err();
            let QuorixError::Parsing { reason, .. } = err else {
                panic!("expected Parsing for origin={origin}, got {err:?}");
            };
            assert_eq!(
                reason,
                format!(
                    "__x_content_parse: [geo_distance] origin doesn't support values of type: {token}"
                )
            );
        }
    }
}
