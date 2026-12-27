//! OpenSearch 3.10.1 highlight configuration, result types, and zero-DOM streaming parser
//!.
//!
//! Strictly avoids JSON DOM allocations (`sonic_rs::Value` / `serde_json::Value`).

use std::collections::BTreeMap;

use quorix_common::{QuorixError, QuorixResult};
use serde::{Deserialize, Serialize};
use sonic_rs::{
    Read,
    parser::{Parser, Reference},
    reader::Reader as _,
};

use crate::dsl::{Query, parse_query_dsl_bytes};

/// Default opening highlight tag matching OpenSearch 3.10.1.
pub const DEFAULT_PRE_TAG: &str = "<em>";
/// Default closing highlight tag matching OpenSearch 3.10.1.
pub const DEFAULT_POST_TAG: &str = "</em>";
/// Default fragment size in characters/code units.
pub const DEFAULT_FRAGMENT_SIZE: usize = 100;
/// Default maximum number of highlighted fragments per field.
pub const DEFAULT_NUMBER_OF_FRAGMENTS: usize = 5;
/// Default `no_match_size` (`0` returns no snippet when no term matches).
pub const DEFAULT_NO_MATCH_SIZE: usize = 0;

/// Styled highlight tag palette for `tags_schema: "styled"`.
pub const STYLED_PRE_TAGS: &[&str] = &[
    "<em class=\"hlt1\">",
    "<em class=\"hlt2\">",
    "<em class=\"hlt3\">",
    "<em class=\"hlt4\">",
    "<em class=\"hlt5\">",
    "<em class=\"hlt6\">",
    "<em class=\"hlt7\">",
    "<em class=\"hlt8\">",
    "<em class=\"hlt9\">",
    "<em class=\"hlt10\">",
];

/// Styled closing highlight tag palette for `tags_schema: "styled"`.
pub const STYLED_POST_TAGS: &[&str] = &["</em>"];

/// OpenSearch 3.10.1 highlighter engine selection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HighlightType {
    /// Unified highlighter (`POSITIONS_OFFSETS` fast path + re-analysis fallback + BM25 passages).
    #[default]
    Unified,
    /// Fast Vector Highlighter (cycling multi-term tags + term-vector/offset centric fragments).
    Fvh,
    /// Plain highlighter (on-the-fly re-analysis + linear/sentence fragmenter).
    Plain,
    /// Semantic highlighter (remote sentence-highlighting model returning span offsets).
    Semantic,
}

impl HighlightType {
    /// Parses an OpenSearch highlighter type string (`"unified"`, `"fvh"`, `"plain"`, `"semantic"`).
    pub fn parse(s: &str) -> QuorixResult<Self> {
        match s {
            "unified" => Ok(Self::Unified),
            "fvh" => Ok(Self::Fvh),
            "plain" => Ok(Self::Plain),
            "semantic" => Ok(Self::Semantic),
            other => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "unsupported highlighter type [{other}]; expected one of [unified, fvh, plain, semantic]"
                ),
            }),
        }
    }
}

/// Value of `options.model_id` for the `semantic` highlighter, preserving invalid types for
/// OpenSearch 3.10.1 error parity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SemanticModelId {
    /// String `model_id` (an empty string is treated as missing).
    Text(String),
    /// Non-string value carrying its OpenSearch Java simple type name (e.g. `"Integer"`).
    NonString(String),
}

/// Options block (`highlight.options` / `highlight.fields.<f>.options`) used by the `semantic`
/// highlighter.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SemanticHighlightOptions {
    /// Model ID (`options.model_id`).
    pub model_id: Option<SemanticModelId>,
    /// Explicit batch inference opt-in (`options.batch_inference`, bool or `"true"`/`"false"`).
    pub batch_inference: Option<bool>,
    /// Maximum rows sent per model inference call (`options.max_inference_batch_size`).
    pub max_inference_batch_size: Option<i64>,
    /// Optional encoder override (`options.encoder`, e.g. `"html"`).
    pub encoder: Option<String>,
    /// Optional snippet length when no sentences match (`options.no_match_size`).
    pub no_match_size: Option<i64>,
}

impl SemanticHighlightOptions {
    /// Overlays field-level options onto global options (field values win).
    #[must_use]
    pub fn overlaid(&self, field: Option<&Self>) -> Self {
        let Some(field) = field else {
            return self.clone();
        };
        Self {
            model_id: field.model_id.clone().or_else(|| self.model_id.clone()),
            batch_inference: field.batch_inference.or(self.batch_inference),
            max_inference_batch_size: field
                .max_inference_batch_size
                .or(self.max_inference_batch_size),
            encoder: field.encoder.clone().or_else(|| self.encoder.clone()),
            no_match_size: field.no_match_size.or(self.no_match_size),
        }
    }
}

/// Passage boundary scanner strategy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BoundaryScanner {
    /// Sentence boundaries via ICU4J 2.4 `SentenceBreakRules` (OpenSearch default).
    #[default]
    Sentence,
    /// Word boundaries via ICU4J 2.4 `WordBreakRules`.
    Word,
    /// Character / code-point boundaries (never splits UTF-8 or UTF-16 surrogate pairs).
    Chars,
}

impl BoundaryScanner {
    /// Parses a `boundary_scanner` string (`"sentence"`, `"word"`, `"chars"`).
    pub fn parse(s: &str) -> QuorixResult<Self> {
        match s {
            "sentence" => Ok(Self::Sentence),
            "word" => Ok(Self::Word),
            "chars" => Ok(Self::Chars),
            other => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "unsupported boundary_scanner [{other}]; expected one of [sentence, word, chars]"
                ),
            }),
        }
    }
}

/// Fragment breaking strategy of the `plain` highlighter.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Fragmenter {
    /// Breaks about every `fragment_size` characters, but never inside a matched phrase span.
    #[default]
    Span,
    /// Breaks about every `fragment_size` characters.
    Simple,
}

impl Fragmenter {
    /// Parses a `fragmenter` string (`"span"`, `"simple"`).
    pub fn parse(s: &str) -> QuorixResult<Self> {
        match s {
            "span" => Ok(Self::Span),
            "simple" => Ok(Self::Simple),
            other => Err(QuorixError::IllegalArgument {
                reason: format!("unknown fragmenter [{other}]; must be [simple] or [span]"),
            }),
        }
    }
}

/// Returned fragment ordering mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HighlightOrder {
    /// Document appearance order (OpenSearch default).
    #[default]
    None,
    /// Descending BM25 passage score order.
    Score,
}

impl HighlightOrder {
    /// Parses an `order` string (`"none"`, `"score"`).
    pub fn parse(s: &str) -> QuorixResult<Self> {
        match s {
            "none" => Ok(Self::None),
            "score" => Ok(Self::Score),
            other => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "unsupported highlight order [{other}]; expected one of [none, score]"
                ),
            }),
        }
    }
}

/// Options that only the `fvh` highlighter reads.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FvhOptions {
    /// `boundary_scanner` as the request gives it; without one `fvh` uses `chars`.
    pub boundary_scanner: Option<BoundaryScanner>,
    /// Characters the `chars` scanner stops at.
    pub boundary_chars: Option<String>,
    /// How far the `chars` scanner looks.
    pub boundary_max_scan: Option<i64>,
    /// Smallest margin before the first match of a fragment.
    pub fragment_offset: Option<i64>,
    /// Number of matches that are read per field.
    pub phrase_limit: Option<i64>,
}

/// Per-field highlight override configuration.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HighlightFieldConfig {
    /// Override highlighter type (`unified`, `fvh`, `plain`).
    pub highlight_type: Option<HighlightType>,
    /// Override opening tags.
    pub pre_tags: Option<Vec<String>>,
    /// Override closing tags.
    pub post_tags: Option<Vec<String>>,
    /// Override fragment size (in UTF-16/char units).
    pub fragment_size: Option<usize>,
    /// Override number of fragments (`0` returns the entire field highlighted).
    pub number_of_fragments: Option<usize>,
    /// Override `no_match_size` (`0` returns no fragment when unmatched).
    pub no_match_size: Option<usize>,
    /// Override `require_field_match`.
    pub require_field_match: Option<bool>,
    /// Optional query override used solely for highlighting.
    pub highlight_query: Option<Box<Query>>,
    /// Override boundary scanner.
    pub boundary_scanner: Option<BoundaryScanner>,
    /// Override fragment ordering (`none` / `score`).
    pub order: Option<HighlightOrder>,
    /// Override the `plain` highlighter fragmenter.
    pub fragmenter: Option<Fragmenter>,
    /// Optional analyzer name override for fallback re-analysis.
    pub analyzer: Option<String>,
    /// Optional `matched_fields` for FVH multi-field highlighting.
    pub matched_fields: Option<Vec<String>>,
    /// Limit of characters analyzed for this field; longer text is cut.
    pub max_analyzer_offset: Option<usize>,
    /// A `max_analyzer_offset` that is not positive, which a shard refuses.
    pub invalid_max_analyzer_offset: Option<i64>,
    /// Options of the `fvh` highlighter.
    pub fvh: FvhOptions,
    /// Options of the `semantic` highlighter (`fields.<f>.options`).
    pub options: SemanticHighlightOptions,
}

/// Top-level OpenSearch 3.10.1 `highlight` request configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct HighlightRequest {
    /// Default highlighter type (`unified`).
    pub highlight_type: HighlightType,
    /// Default opening tags (`["<em>"]`).
    pub pre_tags: Vec<String>,
    /// Default closing tags (`["</em>"]`).
    pub post_tags: Vec<String>,
    /// Default fragment size (`100`).
    pub fragment_size: usize,
    /// Default number of fragments (`5`; `0` returns the entire field).
    pub number_of_fragments: usize,
    /// Default `no_match_size` (`0`).
    pub no_match_size: usize,
    /// Default `require_field_match` (`true`).
    pub require_field_match: bool,
    /// Optional global `highlight_query`.
    pub highlight_query: Option<Box<Query>>,
    /// Default boundary scanner (`sentence`).
    pub boundary_scanner: BoundaryScanner,
    /// Default fragment ordering (`none` = document order).
    pub order: HighlightOrder,
    /// Default `plain` highlighter fragmenter (`span`).
    pub fragmenter: Fragmenter,
    /// Optional global `tags_schema` (`"styled"`).
    pub tags_schema: Option<String>,
    /// Limit of characters analyzed per field; longer text is cut.
    pub max_analyzer_offset: Option<usize>,
    /// A `max_analyzer_offset` that is not positive, which a shard refuses.
    pub invalid_max_analyzer_offset: Option<i64>,
    /// Options of the `fvh` highlighter.
    pub fvh: FvhOptions,
    /// Whether the text is escaped for HTML (`encoder: html`).
    pub html: bool,
    /// Global options of the `semantic` highlighter (`highlight.options`).
    pub options: SemanticHighlightOptions,
    /// Per-field highlight overrides keyed by field name.
    pub fields: BTreeMap<String, HighlightFieldConfig>,
}

impl Default for HighlightRequest {
    fn default() -> Self {
        Self {
            highlight_type: HighlightType::Unified,
            pre_tags: vec![DEFAULT_PRE_TAG.to_owned()],
            post_tags: vec![DEFAULT_POST_TAG.to_owned()],
            fragment_size: DEFAULT_FRAGMENT_SIZE,
            number_of_fragments: DEFAULT_NUMBER_OF_FRAGMENTS,
            no_match_size: DEFAULT_NO_MATCH_SIZE,
            require_field_match: true,
            highlight_query: None,
            boundary_scanner: BoundaryScanner::Sentence,
            order: HighlightOrder::None,
            fragmenter: Fragmenter::Span,
            tags_schema: None,
            max_analyzer_offset: None,
            invalid_max_analyzer_offset: None,
            fvh: FvhOptions::default(),
            html: false,
            options: SemanticHighlightOptions::default(),
            fields: BTreeMap::new(),
        }
    }
}

/// Effective, fully resolved highlight settings for a single field.
#[derive(Debug, Clone)]
pub struct ResolvedHighlightConfig<'a> {
    /// Highlighter engine to run.
    pub highlight_type: HighlightType,
    /// Non-empty slice of opening tags.
    pub pre_tags: &'a [String],
    /// Non-empty slice of closing tags.
    pub post_tags: &'a [String],
    /// Target fragment size in UTF-16 code units / characters.
    pub fragment_size: usize,
    /// Max fragments (`0` = return entire field with highlights).
    pub number_of_fragments: usize,
    /// Snippet length to return when nothing matches (`0` = return empty).
    pub no_match_size: usize,
    /// Whether only query clauses targeting this field are highlighted.
    pub require_field_match: bool,
    /// Optional highlight query override.
    pub highlight_query: Option<&'a Query>,
    /// Boundary scanner mode.
    pub boundary_scanner: BoundaryScanner,
    /// Fragment ordering mode.
    pub order: HighlightOrder,
    /// Fragmenter of the `plain` highlighter.
    pub fragmenter: Fragmenter,
    /// Optional analyzer override for fallback re-analysis.
    pub analyzer: Option<&'a str>,
    /// Optional `matched_fields` list.
    pub matched_fields: Option<&'a [String]>,
    /// Limit of characters analyzed (`max_analyzer_offset`).
    pub max_analyzer_offset: Option<usize>,
    /// Options of the `fvh` highlighter.
    pub fvh: FvhOptions,
    /// Whether the text is escaped for HTML.
    pub html: bool,
    /// Merged `semantic` highlighter options.
    pub options: SemanticHighlightOptions,
}

impl FvhOptions {
    /// These options with those of a field on top.
    fn overlaid(&self, field: Option<&Self>) -> Self {
        let Some(field) = field else {
            return self.clone();
        };
        Self {
            boundary_scanner: field.boundary_scanner.or(self.boundary_scanner),
            boundary_chars: field
                .boundary_chars
                .clone()
                .or_else(|| self.boundary_chars.clone()),
            boundary_max_scan: field.boundary_max_scan.or(self.boundary_max_scan),
            fragment_offset: field.fragment_offset.or(self.fragment_offset),
            phrase_limit: field.phrase_limit.or(self.phrase_limit),
        }
    }
}

impl HighlightRequest {
    /// Returns `true` when at least one configured field resolves to [`HighlightType::Semantic`].
    #[must_use]
    pub fn has_semantic(&self) -> bool {
        self.fields
            .values()
            .any(|f| f.highlight_type.unwrap_or(self.highlight_type) == HighlightType::Semantic)
    }

    /// Resolves effective highlight settings for `field`, overlaying any per-field overrides.
    #[must_use]
    pub fn resolve_for_field<'a>(&'a self, field: &str) -> ResolvedHighlightConfig<'a> {
        let ov = self.fields.get(field);
        let pre_tags = ov
            .and_then(|o| o.pre_tags.as_deref())
            .filter(|t| !t.is_empty())
            .unwrap_or(&self.pre_tags);
        let post_tags = ov
            .and_then(|o| o.post_tags.as_deref())
            .filter(|t| !t.is_empty())
            .unwrap_or(&self.post_tags);

        ResolvedHighlightConfig {
            highlight_type: ov
                .and_then(|o| o.highlight_type)
                .unwrap_or(self.highlight_type),
            pre_tags,
            post_tags,
            fragment_size: ov
                .and_then(|o| o.fragment_size)
                .unwrap_or(self.fragment_size),
            number_of_fragments: ov
                .and_then(|o| o.number_of_fragments)
                .unwrap_or(self.number_of_fragments),
            no_match_size: ov
                .and_then(|o| o.no_match_size)
                .unwrap_or(self.no_match_size),
            require_field_match: ov
                .and_then(|o| o.require_field_match)
                .unwrap_or(self.require_field_match),
            highlight_query: ov
                .and_then(|o| o.highlight_query.as_deref())
                .or(self.highlight_query.as_deref()),
            boundary_scanner: ov
                .and_then(|o| o.boundary_scanner)
                .unwrap_or(self.boundary_scanner),
            order: ov.and_then(|o| o.order).unwrap_or(self.order),
            fragmenter: ov.and_then(|o| o.fragmenter).unwrap_or(self.fragmenter),
            analyzer: ov.and_then(|o| o.analyzer.as_deref()),
            matched_fields: ov.and_then(|o| o.matched_fields.as_deref()),
            max_analyzer_offset: ov
                .and_then(|o| o.max_analyzer_offset)
                .or(self.max_analyzer_offset),
            fvh: self.fvh.overlaid(ov.map(|o| &o.fvh)),
            html: self.html,
            options: self.options.overlaid(ov.map(|o| &o.options)),
        }
    }
}

/// Typed, zero-DOM highlight output mapping field names to highlighted snippet arrays.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct HighlightResult {
    /// Highlighted fragments per field.
    pub fields: BTreeMap<String, Vec<String>>,
}

impl HighlightResult {
    /// Creates an empty [`HighlightResult`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if no fields produced any highlight snippets.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Returns the highlighted snippets for `field`, if present.
    #[must_use]
    pub fn get(&self, field: &str) -> Option<&[String]> {
        self.fields.get(field).map(Vec::as_slice)
    }

    /// Inserts non-empty `fragments` for `field`.
    pub fn insert(&mut self, field: impl Into<String>, fragments: Vec<String>) {
        if !fragments.is_empty() {
            self.fields.insert(field.into(), fragments);
        }
    }
}

/// Parses an OpenSearch 3.10.1 `highlight` JSON object string using zero-DOM streaming SAX.
pub fn parse_highlight_request(input: &str) -> QuorixResult<HighlightRequest> {
    parse_highlight_request_bytes(input.as_bytes())
}

/// Parses OpenSearch 3.10.1 `highlight` JSON object bytes using zero-DOM streaming SAX.
pub fn parse_highlight_request_bytes(input: &[u8]) -> QuorixResult<HighlightRequest> {
    let mut parser = HighlightParser::new(input)?;
    let mut req = parser.parse_root().map_err(|err| match err {
        QuorixError::Parsing {
            reason,
            line,
            col,
            caused_by,
        } if !reason.starts_with("__") => QuorixError::Parsing {
            reason: format!("__x_content_parse: {reason}"),
            line,
            col,
            caused_by,
        },
        other => other,
    })?;
    if parser.skip_ws().is_some() {
        return Err(parser.err("trailing characters after highlight JSON"));
    }
    if req.tags_schema.as_deref() == Some("styled")
        && req.pre_tags == [DEFAULT_PRE_TAG]
        && req.post_tags == [DEFAULT_POST_TAG]
    {
        req.pre_tags = STYLED_PRE_TAGS.iter().map(|s| (*s).to_owned()).collect();
        req.post_tags = STYLED_POST_TAGS.iter().map(|s| (*s).to_owned()).collect();
    }
    if req.pre_tags.is_empty() {
        req.pre_tags.push(DEFAULT_PRE_TAG.to_owned());
    }
    if req.post_tags.is_empty() {
        req.post_tags.push(DEFAULT_POST_TAG.to_owned());
    }
    Ok(req)
}

struct HighlightParser<'a> {
    input: &'a [u8],
    pos: usize,
    scratch: Vec<u8>,
}

impl<'a> HighlightParser<'a> {
    fn new(input: &'a [u8]) -> QuorixResult<Self> {
        if input.is_empty() {
            return Err(QuorixError::Parsing {
                line: Some(1),
                col: Some(1),
                reason: "empty highlight JSON".to_owned(),
                caused_by: None,
            });
        }
        Ok(Self {
            input,
            pos: 0,
            scratch: Vec::new(),
        })
    }

    fn err(&self, reason: impl Into<String>) -> QuorixError {
        let mut line = 1_u32;
        let mut col = 1_u32;
        for &b in &self.input[..self.pos.min(self.input.len())] {
            if b == b'\n' {
                line += 1;
                col = 1;
            } else {
                col += 1;
            }
        }
        QuorixError::Parsing {
            line: Some(line),
            col: Some(col),
            reason: reason.into(),
            caused_by: None,
        }
    }

    fn skip_ws(&mut self) -> Option<u8> {
        while self.pos < self.input.len() {
            let b = self.input[self.pos];
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                return Some(b);
            }
        }
        None
    }

    fn expect_byte(&mut self, expected: u8) -> QuorixResult<()> {
        match self.skip_ws() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(b) => Err(self.err(format!(
                "expected '{}' but found '{}'",
                expected as char, b as char
            ))),
            None => Err(self.err(format!(
                "unexpected end of input; expected '{}'",
                expected as char
            ))),
        }
    }

    fn parse_string(&mut self) -> QuorixResult<String> {
        if self.skip_ws() != Some(b'"') {
            return Err(self.err("expected JSON string"));
        }
        // Advance past the opening quote; `sonic_rs::Parser::parse_str` expects to read content
        // starting right after `"`.
        self.pos += 1;
        let reader = Read::from(&self.input[self.pos..]);
        let mut p = Parser::new(reader);
        self.scratch.clear();
        let parsed = match p.parse_str(&mut self.scratch) {
            Ok(Reference::Borrowed(s)) => Ok(s.to_owned()),
            Ok(Reference::Copied(s)) => Ok(s.to_owned()),
            Err(e) => Err(format!("invalid JSON string: {e}")),
        };
        match parsed {
            Ok(s) => {
                self.pos += p.read.index();
                Ok(s)
            }
            Err(msg) => Err(self.err(msg)),
        }
    }

    fn parse_bool(&mut self) -> QuorixResult<bool> {
        let rest = match self.skip_ws() {
            Some(_) => &self.input[self.pos..],
            None => return Err(self.err("unexpected EOF expecting boolean")),
        };
        if rest.starts_with(b"true") {
            self.pos += 4;
            Ok(true)
        } else if rest.starts_with(b"false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(self.err("expected boolean literal"))
        }
    }

    /// A `max_analyzer_offset`: the limit when it is positive, else the value that a shard refuses.
    fn parse_analyzer_offset(&mut self) -> QuorixResult<(Option<usize>, Option<i64>)> {
        let negative = self.skip_ws() == Some(b'-');
        if negative {
            self.pos += 1;
        }
        let value = self.parse_usize()?;
        if negative || value == 0 {
            let shown = i64::try_from(value).unwrap_or(i64::MAX);
            return Ok((None, Some(if negative { -shown } else { shown })));
        }
        Ok((Some(value), None))
    }

    fn parse_i64(&mut self) -> QuorixResult<i64> {
        let negative = self.skip_ws() == Some(b'-');
        if negative {
            self.pos += 1;
        }
        let value = i64::try_from(self.parse_usize()?).unwrap_or(i64::MAX);
        Ok(if negative { -value } else { value })
    }

    fn parse_usize(&mut self) -> QuorixResult<usize> {
        let start = match self.skip_ws() {
            Some(_) => self.pos,
            None => return Err(self.err("unexpected EOF expecting integer")),
        };
        while self.pos < self.input.len() && self.input[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(self.err("expected non-negative integer"));
        }
        let s = std::str::from_utf8(&self.input[start..self.pos])
            .map_err(|_| self.err("invalid UTF-8 in integer"))?;
        s.parse::<usize>()
            .map_err(|e| self.err(format!("invalid integer [{s}]: {e}")))
    }

    fn parse_string_array(&mut self) -> QuorixResult<Vec<String>> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();
        if self.skip_ws() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_string()?);
            match self.skip_ws() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => return Err(self.err("expected ',' or ']' in string array")),
            }
        }
    }

    fn capture_json_value_slice(&mut self) -> QuorixResult<&'a [u8]> {
        let start = match self.skip_ws() {
            Some(_) => self.pos,
            None => return Err(self.err("unexpected EOF expecting JSON value")),
        };
        self.skip_json_value()?;
        Ok(&self.input[start..self.pos])
    }

    fn skip_json_value(&mut self) -> QuorixResult<()> {
        match self.skip_ws() {
            Some(b'{') => self.skip_balanced(b'{', b'}'),
            Some(b'[') => self.skip_balanced(b'[', b']'),
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(_) => {
                while self.pos < self.input.len()
                    && !matches!(
                        self.input[self.pos],
                        b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n'
                    )
                {
                    self.pos += 1;
                }
                Ok(())
            }
            None => Err(self.err("unexpected EOF expecting JSON value")),
        }
    }

    fn skip_balanced(&mut self, open: u8, close: u8) -> QuorixResult<()> {
        let mut depth = 0_usize;
        let mut in_str = false;
        let mut escape = false;
        while self.pos < self.input.len() {
            let b = self.input[self.pos];
            self.pos += 1;
            if in_str {
                if escape {
                    escape = false;
                } else if b == b'\\' {
                    escape = true;
                } else if b == b'"' {
                    in_str = false;
                }
                continue;
            }
            if b == b'"' {
                in_str = true;
            } else if b == open {
                depth += 1;
            } else if b == close {
                depth -= 1;
                if depth == 0 {
                    return Ok(());
                }
            }
        }
        Err(self.err("unterminated JSON container"))
    }

    fn parse_semantic_options(&mut self) -> QuorixResult<SemanticHighlightOptions> {
        let mut opts = SemanticHighlightOptions::default();
        match self.skip_ws() {
            Some(b'n') => {
                if self.input[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    return Ok(opts);
                }
                return Err(self.err("expected object or null for [options]"));
            }
            Some(b'{') => self.pos += 1,
            _ => return Err(self.err("expected object or null for [options]")),
        }
        if self.skip_ws() == Some(b'}') {
            self.pos += 1;
            return Ok(opts);
        }
        loop {
            let key = self.parse_string()?;
            self.expect_byte(b':')?;
            match key.as_str() {
                "model_id" => opts.model_id = self.parse_model_id_option()?,
                "batch_inference" => {
                    opts.batch_inference = match self.skip_ws() {
                        Some(b't' | b'f') => Some(self.parse_bool()?),
                        Some(b'"') => Some(self.parse_string()?.eq_ignore_ascii_case("true")),
                        Some(_) => {
                            self.skip_json_value()?;
                            None
                        }
                        None => return Err(self.err("unexpected EOF in options.batch_inference")),
                    };
                }
                "max_inference_batch_size" => {
                    opts.max_inference_batch_size = self.parse_optional_i64_option()?;
                }
                "no_match_size" => {
                    opts.no_match_size = self.parse_optional_i64_option()?;
                }
                "encoder" => {
                    opts.encoder = match self.skip_ws() {
                        Some(b'"') => Some(self.parse_string()?),
                        Some(_) => {
                            self.skip_json_value()?;
                            None
                        }
                        None => return Err(self.err("unexpected EOF in options.encoder")),
                    };
                }
                _ => self.skip_json_value()?,
            }
            match self.skip_ws() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(opts);
                }
                _ => return Err(self.err("expected ',' or '}' in highlight options")),
            }
        }
    }

    fn parse_model_id_option(&mut self) -> QuorixResult<Option<SemanticModelId>> {
        match self.skip_ws() {
            Some(b'"') => Ok(Some(SemanticModelId::Text(self.parse_string()?))),
            Some(b'n') => {
                if self.input[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(None)
                } else {
                    self.skip_json_value()?;
                    Ok(Some(SemanticModelId::NonString("Object".to_owned())))
                }
            }
            Some(b't' | b'f') => {
                let _ = self.parse_bool()?;
                Ok(Some(SemanticModelId::NonString("Boolean".to_owned())))
            }
            Some(b'[') => {
                self.skip_balanced(b'[', b']')?;
                Ok(Some(SemanticModelId::NonString("ArrayList".to_owned())))
            }
            Some(b'{') => {
                self.skip_balanced(b'{', b'}')?;
                Ok(Some(SemanticModelId::NonString("LinkedHashMap".to_owned())))
            }
            Some(_) => {
                let slice = self.capture_json_value_slice()?;
                let s = std::str::from_utf8(slice).unwrap_or("");
                let java_type = if s.contains('.') || s.contains('e') || s.contains('E') {
                    "Double"
                } else if s.parse::<i32>().is_ok() {
                    "Integer"
                } else {
                    "Long"
                };
                Ok(Some(SemanticModelId::NonString(java_type.to_owned())))
            }
            None => Err(self.err("unexpected EOF in options.model_id")),
        }
    }

    fn parse_optional_i64_option(&mut self) -> QuorixResult<Option<i64>> {
        match self.skip_ws() {
            Some(b'"') => Ok(self.parse_string()?.parse::<i64>().ok()),
            Some(b'-' | b'0'..=b'9') => {
                let slice = self.capture_json_value_slice()?;
                let s = std::str::from_utf8(slice).unwrap_or("");
                Ok(s.parse::<i64>().ok().or_else(|| {
                    s.parse::<f64>()
                        .ok()
                        .filter(|v| v.is_finite())
                        .map(|v| v as i64)
                }))
            }
            Some(_) => {
                self.skip_json_value()?;
                Ok(None)
            }
            None => Err(self.err("unexpected EOF in highlight options integer")),
        }
    }

    fn parse_root(&mut self) -> QuorixResult<HighlightRequest> {
        let mut req = HighlightRequest::default();
        self.expect_byte(b'{')?;
        if self.skip_ws() == Some(b'}') {
            self.pos += 1;
            return Ok(req);
        }
        loop {
            let key = self.parse_string()?;
            self.expect_byte(b':')?;
            match key.as_str() {
                "type" => req.highlight_type = HighlightType::parse(&self.parse_string()?)?,
                "pre_tags" => req.pre_tags = self.parse_string_array()?,
                "post_tags" => req.post_tags = self.parse_string_array()?,
                "tags_schema" => req.tags_schema = Some(self.parse_string()?),
                "fragment_size" => req.fragment_size = self.parse_usize()?,
                "number_of_fragments" => req.number_of_fragments = self.parse_usize()?,
                "no_match_size" => req.no_match_size = self.parse_usize()?,
                "require_field_match" => req.require_field_match = self.parse_bool()?,
                "highlight_query" => {
                    let slice = self.capture_json_value_slice()?;
                    req.highlight_query = Some(Box::new(parse_query_dsl_bytes(slice)?));
                }
                "boundary_scanner" => {
                    req.boundary_scanner = BoundaryScanner::parse(&self.parse_string()?)?;
                    req.fvh.boundary_scanner = Some(req.boundary_scanner);
                }
                "order" => req.order = HighlightOrder::parse(&self.parse_string()?)?,
                "fragmenter" => req.fragmenter = Fragmenter::parse(&self.parse_string()?)?,
                "max_analyzer_offset" => {
                    let (offset, invalid) = self.parse_analyzer_offset()?;
                    req.max_analyzer_offset = offset;
                    req.invalid_max_analyzer_offset = invalid;
                }
                "fields" => self.parse_fields_map(&mut req.fields)?,
                "encoder" => req.html = self.parse_string()? == "html",
                "boundary_chars" => req.fvh.boundary_chars = Some(self.parse_string()?),
                "boundary_max_scan" => req.fvh.boundary_max_scan = Some(self.parse_i64()?),
                "phrase_limit" => req.fvh.phrase_limit = Some(self.parse_i64()?),
                "options" => req.options = self.parse_semantic_options()?,
                other if IGNORED_OPTIONS.contains(&other) => self.skip_json_value()?,
                other => {
                    let hint = quorix_common::suggest::did_you_mean(other, HIGHLIGHT_ROOT_FIELDS);
                    return Err(self.err(format!("[highlight] unknown field [{other}]{hint}")));
                }
            }
            match self.skip_ws() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(req);
                }
                _ => return Err(self.err("expected ',' or '}' in highlight object")),
            }
        }
    }

    fn parse_fields_map(
        &mut self,
        fields: &mut BTreeMap<String, HighlightFieldConfig>,
    ) -> QuorixResult<()> {
        if self.skip_ws() == Some(b'[') {
            // the ordered form: a list of single field objects
            self.pos += 1;
            if self.skip_ws() == Some(b']') {
                self.pos += 1;
                return Ok(());
            }
            loop {
                self.parse_fields_map(fields)?;
                match self.skip_ws() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(());
                    }
                    _ => return Err(self.err("expected ',' or ']' in highlight.fields")),
                }
            }
        }
        self.expect_byte(b'{')?;
        if self.skip_ws() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            let field_name = self.parse_string()?;
            self.expect_byte(b':')?;
            let cfg = self.parse_field_config()?;
            fields.insert(field_name, cfg);
            match self.skip_ws() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => return Err(self.err("expected ',' or '}' in highlight.fields")),
            }
        }
    }

    fn parse_field_config(&mut self) -> QuorixResult<HighlightFieldConfig> {
        let mut cfg = HighlightFieldConfig::default();
        self.expect_byte(b'{')?;
        if self.skip_ws() == Some(b'}') {
            self.pos += 1;
            return Ok(cfg);
        }
        loop {
            let key = self.parse_string()?;
            self.expect_byte(b':')?;
            match key.as_str() {
                "type" => cfg.highlight_type = Some(HighlightType::parse(&self.parse_string()?)?),
                "pre_tags" => cfg.pre_tags = Some(self.parse_string_array()?),
                "post_tags" => cfg.post_tags = Some(self.parse_string_array()?),
                "fragment_size" => cfg.fragment_size = Some(self.parse_usize()?),
                "number_of_fragments" => cfg.number_of_fragments = Some(self.parse_usize()?),
                "no_match_size" => cfg.no_match_size = Some(self.parse_usize()?),
                "require_field_match" => cfg.require_field_match = Some(self.parse_bool()?),
                "highlight_query" => {
                    let slice = self.capture_json_value_slice()?;
                    cfg.highlight_query = Some(Box::new(parse_query_dsl_bytes(slice)?));
                }
                "boundary_scanner" => {
                    cfg.boundary_scanner = Some(BoundaryScanner::parse(&self.parse_string()?)?);
                    cfg.fvh.boundary_scanner = cfg.boundary_scanner;
                }
                "order" => cfg.order = Some(HighlightOrder::parse(&self.parse_string()?)?),
                "fragmenter" => cfg.fragmenter = Some(Fragmenter::parse(&self.parse_string()?)?),
                "matched_fields" => cfg.matched_fields = Some(self.parse_string_array()?),
                "max_analyzer_offset" => {
                    let (offset, invalid) = self.parse_analyzer_offset()?;
                    cfg.max_analyzer_offset = offset;
                    cfg.invalid_max_analyzer_offset = invalid;
                }
                "fragment_offset" => cfg.fvh.fragment_offset = Some(self.parse_i64()?),
                "boundary_chars" => cfg.fvh.boundary_chars = Some(self.parse_string()?),
                "boundary_max_scan" => cfg.fvh.boundary_max_scan = Some(self.parse_i64()?),
                "phrase_limit" => cfg.fvh.phrase_limit = Some(self.parse_i64()?),
                "options" => cfg.options = self.parse_semantic_options()?,
                other if IGNORED_OPTIONS.contains(&other) => self.skip_json_value()?,
                other => {
                    let hint = quorix_common::suggest::did_you_mean(other, HIGHLIGHT_FIELD_FIELDS);
                    return Err(
                        self.err(format!("[highlight_field] unknown field [{other}]{hint}"))
                    );
                }
            }
            match self.skip_ws() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(cfg);
                }
                _ => return Err(self.err("expected ',' or '}' in highlight field config")),
            }
        }
    }
}

/// Accepted top-level `highlight` fields used for unknown-field suggestions.
const HIGHLIGHT_ROOT_FIELDS: &[&str] = &[
    "type",
    "pre_tags",
    "post_tags",
    "tags_schema",
    "fragment_size",
    "number_of_fragments",
    "no_match_size",
    "require_field_match",
    "highlight_query",
    "boundary_scanner",
    "order",
    "fragmenter",
    "max_analyzer_offset",
    "fields",
    "encoder",
    "boundary_chars",
    "boundary_max_scan",
    "phrase_limit",
    "options",
    "highlight_filter",
    "boundary_scanner_locale",
    "force_source",
];

/// Accepted `highlight_field` fields used for unknown-field suggestions.
const HIGHLIGHT_FIELD_FIELDS: &[&str] = &[
    "type",
    "pre_tags",
    "post_tags",
    "fragment_size",
    "number_of_fragments",
    "no_match_size",
    "require_field_match",
    "highlight_query",
    "boundary_scanner",
    "order",
    "fragmenter",
    "matched_fields",
    "max_analyzer_offset",
    "fragment_offset",
    "boundary_chars",
    "boundary_max_scan",
    "phrase_limit",
    "options",
    "highlight_filter",
    "boundary_scanner_locale",
    "force_source",
];

/// Options OpenSearch accepts that have no effect here.
const IGNORED_OPTIONS: &[&str] = &[
    "highlight_filter",
    "boundary_scanner_locale",
    "force_source",
];

#[cfg(test)]
mod offset_tests {
    use super::parse_highlight_request_bytes;

    #[test]
    fn offsets_that_are_not_positive_are_kept_for_the_shard_to_refuse() {
        let request = parse_highlight_request_bytes(
            br#"{"max_analyzer_offset":-5,"fields":{"t":{"max_analyzer_offset":0}}}"#,
        )
        .expect("the request reads");
        assert_eq!(request.max_analyzer_offset, None);
        assert_eq!(request.invalid_max_analyzer_offset, Some(-5));
        assert_eq!(request.fields["t"].invalid_max_analyzer_offset, Some(0));
        let valid =
            parse_highlight_request_bytes(br#"{"max_analyzer_offset":7}"#).expect("it reads");
        assert_eq!(valid.max_analyzer_offset, Some(7));
        assert_eq!(valid.invalid_max_analyzer_offset, None);
    }
}
