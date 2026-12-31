//! Reverse-search Percolator backed by an inverted candidate index and ephemeral 1-doc in-memory
//! `.qseg` segment evaluation.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks) and zero DOM JSON
//! parsing (`sonic_rs::parser::Parser` streaming SAX only).

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use hashbrown::{HashMap, HashSet};
use quorix_common::{FieldId, QuorixError, QuorixResult, SecurityContext, SegmentUlid};
use quorix_index::{
    BkdSectionWriter, DocValuesSectionWriter, FieldBm25Stats, FieldInfoEntry, FieldInfosProto,
    IndexOptions, NormsWriter, PositionOccurrence, PositionsSectionWriter, PostingInput,
    PostingsSectionWriter, QsegReader, QsegSegmentReader, QsegWriter, SectionKind, SegmentReader,
    TermDictSectionWriter, TermMeta, int_to_byte4,
};
use quorix_query::{
    AnalyzerRegistry, MatchOperator, Query, QueryExecOptions, TermValue, ZeroTermsQuery,
    analyze_phrase_tokens, execute_query_on_segment,
};

/// Maximum JSON nesting depth accepted while streaming a percolator document.
const MAX_JSON_DEPTH: usize = 64;

/// Field indexing hint registered on [`PercolatorIndex`] (optional; unknown fields infer from value).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PercolatorFieldType {
    /// Analyzed full-text field (supports `match`, `match_phrase`, `term` on tokens, `prefix`).
    Text,
    /// Exact unanalyzed keyword field (supports `term`, `terms`, `prefix`, `range`).
    Keyword,
    /// 64-bit signed integer field (`BKD` + `DocValues`).
    Long,
    /// 64-bit floating point field (`BKD` + `DocValues`).
    Double,
    /// Boolean field (`DocValues` + `TermDict` `"true"`/`"false"`).
    Bool,
}

/// Scalar/multi-value field entry in a [`PercolatorDocument`].
#[derive(Debug, Clone, PartialEq)]
pub enum PercolatorFieldValue {
    /// UTF-8 string value (analyzed for `Text`, verbatim for `Keyword`).
    Text(String),
    /// Signed 64-bit integer value.
    Long(i64),
    /// Double-precision floating point value.
    Double(f64),
    /// Boolean value.
    Bool(bool),
}

/// Ephemeral single document evaluated against a [`PercolatorIndex`].
#[derive(Debug, Clone, Default)]
pub struct PercolatorDocument {
    fields: BTreeMap<String, Vec<PercolatorFieldValue>>,
}

impl PercolatorDocument {
    /// Creates an empty [`PercolatorDocument`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a string value to `field`.
    pub fn add_text(&mut self, field: impl Into<String>, value: impl Into<String>) -> &mut Self {
        self.fields
            .entry(field.into())
            .or_default()
            .push(PercolatorFieldValue::Text(value.into()));
        self
    }

    /// Appends a signed integer value to `field`.
    pub fn add_long(&mut self, field: impl Into<String>, value: i64) -> &mut Self {
        self.fields
            .entry(field.into())
            .or_default()
            .push(PercolatorFieldValue::Long(value));
        self
    }

    /// Appends a floating point value to `field`.
    pub fn add_double(&mut self, field: impl Into<String>, value: f64) -> &mut Self {
        self.fields
            .entry(field.into())
            .or_default()
            .push(PercolatorFieldValue::Double(value));
        self
    }

    /// Appends a boolean value to `field`.
    pub fn add_bool(&mut self, field: impl Into<String>, value: bool) -> &mut Self {
        self.fields
            .entry(field.into())
            .or_default()
            .push(PercolatorFieldValue::Bool(value));
        self
    }

    /// Parses a UTF-8 JSON object into a [`PercolatorDocument`] using zero-DOM streaming
    /// decoding (no `sonic_rs::Value` or `serde_json::Value`).
    pub fn from_json_bytes(bytes: &[u8]) -> QuorixResult<Self> {
        let mut pos = skip_ws(bytes, 0);
        if bytes.get(pos) != Some(&b'{') {
            return Err(parse_err("percolator document must start with '{'"));
        }
        pos += 1;
        let doc = stream_json_object(bytes, pos, "", 0)?;
        Ok(doc)
    }
}

fn parse_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: reason.into(),
        line: None,
        col: None,
        caused_by: None,
    }
}

fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while let Some(&b) = bytes.get(i) {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
        } else {
            break;
        }
    }
    i
}

/// Zero-DOM recursive-descent JSON document streamer backed by `sonic_rs::from_slice::<&str>` /
/// direct slice scanning with bounded depth. Never allocates `sonic_rs::Value`.
fn stream_json_object(
    bytes: &[u8],
    mut pos: usize,
    prefix: &str,
    depth: usize,
) -> QuorixResult<PercolatorDocument> {
    let mut doc = PercolatorDocument::new();
    stream_json_object_into(bytes, &mut pos, prefix, depth, &mut doc)?;
    Ok(doc)
}

fn stream_json_object_into(
    bytes: &[u8],
    pos: &mut usize,
    prefix: &str,
    depth: usize,
    doc: &mut PercolatorDocument,
) -> QuorixResult<()> {
    if depth > MAX_JSON_DEPTH {
        return Err(parse_err("percolator document exceeds max JSON depth"));
    }
    *pos = skip_ws(bytes, *pos);
    if bytes.get(*pos) == Some(&b'}') {
        *pos += 1;
        return Ok(());
    }
    loop {
        *pos = skip_ws(bytes, *pos);
        let key = parse_json_string(bytes, pos)?;
        *pos = skip_ws(bytes, *pos);
        if bytes.get(*pos) != Some(&b':') {
            return Err(parse_err("expected ':' after object key"));
        }
        *pos += 1;
        let field = if prefix.is_empty() {
            key
        } else {
            format!("{prefix}.{key}")
        };
        stream_json_value_into(bytes, pos, &field, depth + 1, doc)?;
        *pos = skip_ws(bytes, *pos);
        match bytes.get(*pos) {
            Some(&b',') => *pos += 1,
            Some(&b'}') => {
                *pos += 1;
                return Ok(());
            }
            _ => return Err(parse_err("expected ',' or '}' in JSON object")),
        }
    }
}

fn stream_json_value_into(
    bytes: &[u8],
    pos: &mut usize,
    field: &str,
    depth: usize,
    doc: &mut PercolatorDocument,
) -> QuorixResult<()> {
    if depth > MAX_JSON_DEPTH {
        return Err(parse_err("percolator document exceeds max JSON depth"));
    }
    *pos = skip_ws(bytes, *pos);
    match bytes.get(*pos) {
        Some(&b'"') => {
            let s = parse_json_string(bytes, pos)?;
            doc.add_text(field.to_owned(), s);
            Ok(())
        }
        Some(&b'{') => {
            *pos += 1;
            stream_json_object_into(bytes, pos, field, depth + 1, doc)
        }
        Some(&b'[') => {
            *pos += 1;
            *pos = skip_ws(bytes, *pos);
            if bytes.get(*pos) == Some(&b']') {
                *pos += 1;
                return Ok(());
            }
            loop {
                stream_json_value_into(bytes, pos, field, depth + 1, doc)?;
                *pos = skip_ws(bytes, *pos);
                match bytes.get(*pos) {
                    Some(&b',') => *pos += 1,
                    Some(&b']') => {
                        *pos += 1;
                        return Ok(());
                    }
                    _ => return Err(parse_err("expected ',' or ']' in JSON array")),
                }
            }
        }
        Some(&b't') if bytes.get(*pos..*pos + 4) == Some(b"true") => {
            *pos += 4;
            doc.add_bool(field.to_owned(), true);
            Ok(())
        }
        Some(&b'f') if bytes.get(*pos..*pos + 5) == Some(b"false") => {
            *pos += 5;
            doc.add_bool(field.to_owned(), false);
            Ok(())
        }
        Some(&b'n') if bytes.get(*pos..*pos + 4) == Some(b"null") => {
            *pos += 4;
            Ok(())
        }
        Some(&b) if b == b'-' || b.is_ascii_digit() => {
            let start = *pos;
            let mut is_float = false;
            if bytes[*pos] == b'-' {
                *pos += 1;
            }
            while let Some(&c) = bytes.get(*pos) {
                if c.is_ascii_digit() {
                    *pos += 1;
                } else if matches!(c, b'.' | b'e' | b'E' | b'+' | b'-') {
                    is_float = true;
                    *pos += 1;
                } else {
                    break;
                }
            }
            let slice = std::str::from_utf8(&bytes[start..*pos])
                .map_err(|_| parse_err("invalid UTF-8 in JSON number"))?;
            if is_float {
                let v = slice
                    .parse::<f64>()
                    .map_err(|e| parse_err(format!("invalid float [{slice}]: {e}")))?;
                doc.add_double(field.to_owned(), v);
            } else if let Ok(v) = slice.parse::<i64>() {
                doc.add_long(field.to_owned(), v);
            } else {
                let v = slice
                    .parse::<f64>()
                    .map_err(|e| parse_err(format!("invalid number [{slice}]: {e}")))?;
                doc.add_double(field.to_owned(), v);
            }
            Ok(())
        }
        _ => Err(parse_err("unexpected token in percolator JSON document")),
    }
}

fn parse_json_string(bytes: &[u8], pos: &mut usize) -> QuorixResult<String> {
    if bytes.get(*pos) != Some(&b'"') {
        return Err(parse_err("expected opening '\"'"));
    }
    let start = *pos;
    let mut i = *pos + 1;
    let mut has_escape = false;
    while let Some(&b) = bytes.get(i) {
        if b == b'\\' {
            has_escape = true;
            i += 2;
        } else if b == b'"' {
            let end = i + 1;
            *pos = end;
            return if !has_escape {
                std::str::from_utf8(&bytes[start + 1..i])
                    .map(str::to_owned)
                    .map_err(|_| parse_err("invalid UTF-8 string"))
            } else {
                // Delegate escape unescaping to `sonic_rs` typed string decoder (zero DOM).
                sonic_rs::from_slice::<String>(&bytes[start..end])
                    .map_err(|e| parse_err(format!("invalid escaped JSON string: {e}")))
            };
        } else {
            i += 1;
        }
    }
    Err(parse_err("unterminated JSON string"))
}

/// Stored percolator query entry `(id, query, metadata)`.
#[derive(Debug, Clone)]
pub struct PercolatedQuery {
    /// Caller-supplied document/query identifier.
    pub id: String,
    /// Stored Query DSL AST.
    pub query: Query,
    /// Optional metadata string (e.g., rule category or owner tag).
    pub metadata: Option<String>,
}

impl PercolatedQuery {
    /// Creates a new [`PercolatedQuery`].
    #[must_use]
    pub fn new(id: impl Into<String>, query: Query) -> Self {
        Self {
            id: id.into(),
            query,
            metadata: None,
        }
    }

    /// Attaches optional metadata.
    #[must_use]
    pub fn with_metadata(mut self, metadata: impl Into<String>) -> Self {
        self.metadata = Some(metadata.into());
        self
    }
}

/// Single matched percolator query returned by [`PercolatorIndex::percolate`].
#[derive(Debug, Clone, PartialEq)]
pub struct PercolateMatch {
    /// Matched stored query ID.
    pub id: String,
    /// Lucene 10 BM25 / constant score produced by `quorix_query::execute_query_on_segment`.
    pub score: f32,
    /// Optional metadata attached to the stored query.
    pub metadata: Option<String>,
}

/// Outcome of candidate extraction for a single stored query.
enum ExtractedClause {
    /// Query cannot match any document (`match_none` / empty `zero_terms_query: none`).
    Never,
    /// Cannot safely extract selective terms; evaluate on every percolated document.
    Fallback,
    /// Sound superset of `(field, term)` keys: a document MUST contain at least one of these
    /// indexed terms in order to possibly satisfy the query.
    AnyOf(Vec<(String, String)>),
}

/// Reverse-search Percolator index with inverted candidate pre-filtering.
#[derive(Debug)]
pub struct PercolatorIndex {
    queries: Vec<PercolatedQuery>,
    /// Inverted candidate index: `(field, term) -> Vec<query_idx>`.
    inverted: HashMap<(String, String), Vec<usize>>,
    /// Queries that cannot be pre-filtered by inverted term lookup (e.g., `match_all`, `range`).
    fallback: Vec<usize>,
    /// Optional explicit field types.
    field_types: HashMap<String, PercolatorFieldType>,
    /// Optional keyword field normalizer filter lists (`field_path -> comma-separated filters`).
    keyword_normalizers: Arc<BTreeMap<String, String>>,
    analysis: FieldAnalyzers,
    /// Multi-fields as `(parent, sub-field)`: they read the values of their parent.
    sub_fields: Vec<(String, String)>,
}

/// The analyzers of the text fields of a percolated document.
#[derive(Debug, Clone)]
struct FieldAnalyzers {
    /// For a field that has none of its own (defaults to `"standard"`).
    default: String,
    /// `field -> (index analyzer, search analyzer)`.
    fields: HashMap<String, (String, String)>,
}

impl FieldAnalyzers {
    /// The analyzer that reads the document.
    fn index_of(&self, field: &str) -> &str {
        self.fields
            .get(field)
            .map_or(&self.default, |names| &names.0)
    }

    /// The analyzer that reads the text of a query which names none.
    fn search_of(&self, field: &str) -> &str {
        self.fields
            .get(field)
            .map_or(&self.default, |names| &names.1)
    }
}

impl Default for PercolatorIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl PercolatorIndex {
    /// Creates an empty [`PercolatorIndex`] using `"standard"` as the default analyzer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            queries: Vec::new(),
            inverted: HashMap::new(),
            fallback: Vec::new(),
            field_types: HashMap::new(),
            keyword_normalizers: Arc::new(BTreeMap::new()),
            analysis: FieldAnalyzers {
                default: "standard".to_owned(),
                fields: HashMap::new(),
            },
            sub_fields: Vec::new(),
        }
    }

    /// Declares keyword field normalizer filter lists (`field_path -> comma-separated filters`)
    /// so ephemeral percolator segments lower both indexed document values and query terms.
    pub fn register_keyword_normalizers(
        &mut self,
        normalizers: BTreeMap<String, String>,
    ) -> &mut Self {
        self.keyword_normalizers = Arc::new(normalizers);
        self
    }

    /// Declares the [`PercolatorFieldType`] for `field`.
    pub fn register_field_type(
        &mut self,
        field: impl Into<String>,
        field_type: PercolatorFieldType,
    ) -> &mut Self {
        self.field_types.insert(field.into(), field_type);
        self
    }

    /// Sets the default analyzer name used for `Text` fields.
    pub fn with_default_analyzer(mut self, analyzer: impl Into<String>) -> Self {
        self.analysis.default = analyzer.into();
        self
    }

    /// Declares the analyzers of the text field `field`: the one that reads documents and the one
    /// that reads the text of queries.
    pub fn register_field_analyzers(
        &mut self,
        field: impl Into<String>,
        index: impl Into<String>,
        search: impl Into<String>,
    ) -> &mut Self {
        self.analysis
            .fields
            .insert(field.into(), (index.into(), search.into()));
        self
    }

    /// Declares the multi-field `sub_field` of `parent`.
    pub fn register_sub_field(
        &mut self,
        parent: impl Into<String>,
        sub_field: impl Into<String>,
    ) -> &mut Self {
        self.sub_fields.push((parent.into(), sub_field.into()));
        self
    }

    /// `doc` with the values of its multi-fields.
    fn with_sub_fields<'a>(&self, doc: &'a PercolatorDocument) -> Cow<'a, PercolatorDocument> {
        let mut out = Cow::Borrowed(doc);
        for (parent, sub_field) in &self.sub_fields {
            if let Some(values) = doc.fields.get(parent)
                && !doc.fields.contains_key(sub_field)
            {
                out.to_mut()
                    .fields
                    .insert(sub_field.clone(), values.clone());
            }
        }
        out
    }

    /// Returns the number of registered stored queries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.queries.len()
    }

    /// Returns `true` if no queries are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.queries.is_empty()
    }

    /// Returns the number of fallback queries evaluated on every document.
    #[must_use]
    pub fn fallback_len(&self) -> usize {
        self.fallback.len()
    }

    /// Registers a stored query into the inverted candidate index.
    pub fn register(
        &mut self,
        entry: PercolatedQuery,
        analyzers: &AnalyzerRegistry,
    ) -> QuorixResult<()> {
        let query_idx = self.queries.len();
        let extracted = extract_candidate_clause(
            &entry.query,
            analyzers,
            &self.analysis,
            &self.field_types,
            &self.keyword_normalizers,
        );
        match extracted {
            ExtractedClause::Never => {}
            ExtractedClause::Fallback => self.fallback.push(query_idx),
            ExtractedClause::AnyOf(terms) => {
                let mut seen: HashSet<(String, String)> = HashSet::with_capacity(terms.len());
                for pair in terms {
                    if seen.insert(pair.clone()) {
                        self.inverted.entry(pair).or_default().push(query_idx);
                    }
                }
            }
        }
        self.queries.push(entry);
        Ok(())
    }

    /// Evaluates an incoming JSON document against candidate stored queries.
    pub fn percolate_json(
        &self,
        json_bytes: &[u8],
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
    ) -> QuorixResult<Vec<PercolateMatch>> {
        let doc = PercolatorDocument::from_json_bytes(json_bytes)?;
        self.percolate(&doc, analyzers, sec)
    }

    /// Evaluates `doc` by building an ephemeral 1-doc in-memory `QsegSegmentReader`, pre-filtering
    /// candidates via the inverted index, and executing ONLY candidate queries via
    /// [`execute_query_on_segment`].
    pub fn percolate(
        &self,
        doc: &PercolatorDocument,
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
    ) -> QuorixResult<Vec<PercolateMatch>> {
        if self.queries.is_empty() {
            return Ok(Vec::new());
        }

        let doc = self.with_sub_fields(doc);
        let (segment, doc_terms) = build_single_doc_segment(
            &doc,
            &self.field_types,
            &self.keyword_normalizers,
            &self.analysis,
            analyzers,
        )?;

        // Gather deduplicated candidate query indices from inverted index + fallback list.
        let mut seen: HashSet<usize> = HashSet::new();
        let mut candidates: Vec<usize> = Vec::with_capacity(self.fallback.len() + 32);
        for &idx in &self.fallback {
            if seen.insert(idx) {
                candidates.push(idx);
            }
        }
        for key in &doc_terms {
            if let Some(postings) = self.inverted.get(key) {
                for &idx in postings {
                    if seen.insert(idx) {
                        candidates.push(idx);
                    }
                }
            }
        }
        candidates.sort_unstable();

        eval_candidates(&self.queries, &candidates, segment.as_ref(), analyzers, sec)
    }

    /// Evaluates EVERY registered query against `doc` without candidate pre-filtering (used for
    /// parity verification and benchmarking).
    pub fn percolate_brute_force(
        &self,
        doc: &PercolatorDocument,
        analyzers: &AnalyzerRegistry,
        sec: &SecurityContext,
    ) -> QuorixResult<Vec<PercolateMatch>> {
        if self.queries.is_empty() {
            return Ok(Vec::new());
        }
        let doc = self.with_sub_fields(doc);
        let (segment, _) = build_single_doc_segment(
            &doc,
            &self.field_types,
            &self.keyword_normalizers,
            &self.analysis,
            analyzers,
        )?;
        let all: Vec<usize> = (0..self.queries.len()).collect();
        eval_candidates(&self.queries, &all, segment.as_ref(), analyzers, sec)
    }
}

fn eval_candidates(
    queries: &[PercolatedQuery],
    candidate_indices: &[usize],
    segment: &dyn SegmentReader,
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
) -> QuorixResult<Vec<PercolateMatch>> {
    let opts = QueryExecOptions::default();
    let mut matches = Vec::new();
    for &idx in candidate_indices {
        let entry = &queries[idx];
        let res = execute_query_on_segment(&entry.query, segment, sec, analyzers, opts)?;
        if let Some(hit) = res.hits.first() {
            matches.push(PercolateMatch {
                id: entry.id.clone(),
                score: hit.score,
                metadata: entry.metadata.clone(),
            });
        }
    }
    matches.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.id.cmp(&b.id))
    });
    Ok(matches)
}

/// Extracts a sound candidate superset from `query`.
///
/// Soundness invariant: if a document matches `query`, then either the query is classified as
/// `Fallback`, or the document MUST contain at least one `(field, term)` emitted in `AnyOf`.
fn normalize_keyword_if_configured(
    keyword_normalizers: &BTreeMap<String, String>,
    field: &str,
    value: &str,
) -> String {
    if let Some(filters) = keyword_normalizers.get(field) {
        quorix_index::apply_normalizer_filters(filters, std::borrow::Cow::Borrowed(value))
            .into_owned()
    } else {
        value.to_owned()
    }
}

fn extract_candidate_clause(
    query: &Query,
    analyzers: &AnalyzerRegistry,
    analysis: &FieldAnalyzers,
    field_types: &HashMap<String, PercolatorFieldType>,
    keyword_normalizers: &BTreeMap<String, String>,
) -> ExtractedClause {
    match query {
        Query::MatchNone(_) => ExtractedClause::Never,
        Query::Term(q) => match &q.value {
            TermValue::String(s) => {
                // If field is explicitly `Text` or inferred as text, term matches indexed token.
                // Exact `Keyword` fields apply their configured normalizer (if any).
                let norm = normalize_keyword_if_configured(keyword_normalizers, &q.field, s);
                ExtractedClause::AnyOf(vec![(q.field.clone(), norm)])
            }
            TermValue::Bool(b) => ExtractedClause::AnyOf(vec![(
                q.field.clone(),
                if *b { "true" } else { "false" }.to_owned(),
            )]),
            _ => ExtractedClause::Fallback,
        },
        Query::Terms(q) => {
            let mut pairs = Vec::with_capacity(q.values.len());
            for v in &q.values {
                match v {
                    TermValue::String(s) => {
                        let norm =
                            normalize_keyword_if_configured(keyword_normalizers, &q.field, s);
                        pairs.push((q.field.clone(), norm));
                    }
                    TermValue::Bool(b) => pairs.push((
                        q.field.clone(),
                        if *b { "true" } else { "false" }.to_owned(),
                    )),
                    _ => return ExtractedClause::Fallback,
                }
            }
            if pairs.is_empty() {
                ExtractedClause::Never
            } else {
                ExtractedClause::AnyOf(pairs)
            }
        }
        Query::Match(q) => {
            let analyzer = q
                .analyzer
                .as_deref()
                .unwrap_or_else(|| analysis.search_of(&q.field));
            let is_keyword = field_types.get(&q.field) == Some(&PercolatorFieldType::Keyword);
            let tokens: Vec<String> = if is_keyword {
                vec![q.query.clone()]
            } else {
                match analyze_phrase_tokens(analyzers, analyzer, &q.query) {
                    Ok(t) => t.into_iter().map(|tok| tok.term).collect(),
                    Err(_) => return ExtractedClause::Fallback,
                }
            };
            if tokens.is_empty() {
                return match q.zero_terms_query {
                    ZeroTermsQuery::All => ExtractedClause::Fallback,
                    ZeroTermsQuery::None => ExtractedClause::Never,
                };
            }
            if q.operator == MatchOperator::And {
                // All tokens are required -> pick the single longest (most selective) token!
                let best = tokens
                    .into_iter()
                    .max_by_key(String::len)
                    .expect("non-empty tokens");
                ExtractedClause::AnyOf(vec![(q.field.clone(), best)])
            } else {
                ExtractedClause::AnyOf(tokens.into_iter().map(|t| (q.field.clone(), t)).collect())
            }
        }
        Query::MatchPhrase(q) => {
            let analyzer = q
                .analyzer
                .as_deref()
                .unwrap_or_else(|| analysis.search_of(&q.field));
            let Ok(tokens) = analyze_phrase_tokens(analyzers, analyzer, &q.query) else {
                return ExtractedClause::Fallback;
            };
            if tokens.is_empty() {
                return match q.zero_terms_query {
                    ZeroTermsQuery::All => ExtractedClause::Fallback,
                    ZeroTermsQuery::None => ExtractedClause::Never,
                };
            }
            // All phrase tokens must appear regardless of slop -> pick the longest token.
            let best = tokens
                .into_iter()
                .map(|t| t.term)
                .max_by_key(String::len)
                .expect("non-empty phrase tokens");
            ExtractedClause::AnyOf(vec![(q.field.clone(), best)])
        }
        Query::MatchPhrasePrefix(q) => {
            let analyzer = q
                .analyzer
                .as_deref()
                .unwrap_or_else(|| analysis.search_of(&q.field));
            let Ok(tokens) = analyze_phrase_tokens(analyzers, analyzer, &q.query) else {
                return ExtractedClause::Fallback;
            };
            if tokens.len() < 2 {
                return ExtractedClause::Fallback;
            }
            // Any non-final token must appear verbatim.
            let best = tokens[..tokens.len() - 1]
                .iter()
                .map(|t| t.term.clone())
                .max_by_key(String::len)
                .expect("at least 1 non-final token");
            ExtractedClause::AnyOf(vec![(q.field.clone(), best)])
        }
        Query::Bool(q) => {
            // Try to extract from the most selective `must` or `filter` clause first.
            let mut best_conj: Option<Vec<(String, String)>> = None;
            for clause in q.must.iter().chain(q.filter.iter()) {
                match extract_candidate_clause(
                    clause,
                    analyzers,
                    analysis,
                    field_types,
                    keyword_normalizers,
                ) {
                    ExtractedClause::Never => return ExtractedClause::Never,
                    ExtractedClause::Fallback => {}
                    ExtractedClause::AnyOf(pairs) => {
                        if best_conj.as_ref().is_none_or(|cur| pairs.len() < cur.len()) {
                            best_conj = Some(pairs);
                        }
                    }
                }
            }
            if let Some(pairs) = best_conj {
                return ExtractedClause::AnyOf(pairs);
            }
            if q.must.is_empty() && q.filter.is_empty() && !q.should.is_empty() {
                let mut union = Vec::new();
                for clause in &q.should {
                    match extract_candidate_clause(
                        clause,
                        analyzers,
                        analysis,
                        field_types,
                        keyword_normalizers,
                    ) {
                        ExtractedClause::Never => {}
                        ExtractedClause::Fallback => return ExtractedClause::Fallback,
                        ExtractedClause::AnyOf(pairs) => union.extend(pairs),
                    }
                }
                return if union.is_empty() {
                    ExtractedClause::Fallback
                } else {
                    ExtractedClause::AnyOf(union)
                };
            }
            ExtractedClause::Fallback
        }
        Query::ConstantScore(q) => extract_candidate_clause(
            &q.filter,
            analyzers,
            analysis,
            field_types,
            keyword_normalizers,
        ),
        Query::Boosting(q) => extract_candidate_clause(
            &q.positive,
            analyzers,
            analysis,
            field_types,
            keyword_normalizers,
        ),
        Query::FunctionScore(q) => extract_candidate_clause(
            &q.query,
            analyzers,
            analysis,
            field_types,
            keyword_normalizers,
        ),
        Query::DisMax(q) => {
            let mut union = Vec::new();
            for sub in &q.queries {
                match extract_candidate_clause(
                    sub,
                    analyzers,
                    analysis,
                    field_types,
                    keyword_normalizers,
                ) {
                    ExtractedClause::Never => {}
                    ExtractedClause::Fallback => return ExtractedClause::Fallback,
                    ExtractedClause::AnyOf(pairs) => union.extend(pairs),
                }
            }
            if union.is_empty() {
                ExtractedClause::Never
            } else {
                ExtractedClause::AnyOf(union)
            }
        }
        _ => ExtractedClause::Fallback,
    }
}

type SingleDocSegment = (Arc<dyn SegmentReader>, HashSet<(String, String)>);

/// Builds an ephemeral 1-document in-memory [`QsegSegmentReader`] and returns the set of
/// `(field, term)` keys present in the document for inverted candidate pre-filtering.
fn build_single_doc_segment(
    doc: &PercolatorDocument,
    field_types: &HashMap<String, PercolatorFieldType>,
    keyword_normalizers: &Arc<BTreeMap<String, String>>,
    analysis: &FieldAnalyzers,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<SingleDocSegment> {
    // Assign a unique ULID to each ephemeral segment so segment-keyed filter caches never reuse
    // a prior percolated document's match result.
    static NEXT_SEGMENT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = NEXT_SEGMENT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut ulid_bytes = [0x50, 0x45, 0x52, 0x43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    ulid_bytes[8..16].copy_from_slice(&seq.to_be_bytes());
    let ulid = SegmentUlid::from_bytes(ulid_bytes);
    let mut qseg = QsegWriter::new(ulid, 1).map_err(|e| QuorixError::Internal {
        reason: format!("percolator QsegWriter::new failed: {e}"),
        caused_by: None,
    })?;

    let mut field_entries: Vec<FieldInfoEntry> = Vec::with_capacity(doc.fields.len());
    let mut field_stats: Vec<FieldBm25Stats> = Vec::new();
    let mut postings_writer = PostingsSectionWriter::new();
    let mut positions_writer = PositionsSectionWriter::new();
    let mut term_dict_writer = TermDictSectionWriter::new();
    let mut norms_writer = NormsWriter::new(1).map_err(|e| QuorixError::Internal {
        reason: format!("percolator NormsWriter::new failed: {e}"),
        caused_by: None,
    })?;
    let mut dv_writer = DocValuesSectionWriter::new(1).map_err(|e| QuorixError::Internal {
        reason: format!("percolator DocValuesSectionWriter::new failed: {e}"),
        caused_by: None,
    })?;
    let mut bkd_writer = BkdSectionWriter::new();

    let mut has_postings = false;
    let mut has_positions = false;
    let mut has_norms = false;
    let mut has_dv = false;
    let mut has_bkd = false;
    let mut doc_terms: HashSet<(String, String)> = HashSet::new();

    for (idx, (field_name, values)) in doc.fields.iter().enumerate() {
        let field_id = (idx + 1) as u32;
        let declared = field_types.get(field_name).copied();
        let inferred = declared.unwrap_or_else(|| match values.first() {
            Some(PercolatorFieldValue::Long(_)) => PercolatorFieldType::Long,
            Some(PercolatorFieldValue::Double(_)) => PercolatorFieldType::Double,
            Some(PercolatorFieldValue::Bool(_)) => PercolatorFieldType::Bool,
            _ => PercolatorFieldType::Text,
        });

        match inferred {
            PercolatorFieldType::Text => {
                let mut term_positions: BTreeMap<String, Vec<PositionOccurrence>> = BTreeMap::new();
                let mut pos_cursor = 0_u32;
                let mut total_tokens = 0_u32;

                for v in values {
                    if let PercolatorFieldValue::Text(s) = v {
                        let tokens =
                            analyze_phrase_tokens(analyzers, analysis.index_of(field_name), s)?;
                        for tok in tokens {
                            let abs_pos = pos_cursor.saturating_add(tok.rel_pos);
                            doc_terms.insert((field_name.clone(), tok.term.clone()));
                            term_positions
                                .entry(tok.term)
                                .or_default()
                                .push(PositionOccurrence::position_only(abs_pos));
                            total_tokens = total_tokens.saturating_add(1);
                        }
                        pos_cursor = pos_cursor.saturating_add(total_tokens.max(1) + 1);
                    }
                }

                if !term_positions.is_empty() {
                    let norm_byte = int_to_byte4(total_tokens.max(1));
                    let mut td_field = term_dict_writer.begin_field(field_id, 1).map_err(|e| {
                        QuorixError::Internal {
                            reason: format!("percolator term_dict begin_field failed: {e}"),
                            caused_by: None,
                        }
                    })?;
                    for (term, occs) in &term_positions {
                        let tf = occs.len() as u32;
                        let pmeta = postings_writer
                            .write_term(&[PostingInput::new(0, tf, norm_byte)], true)
                            .map_err(|e| QuorixError::Internal {
                                reason: format!("percolator postings write_term failed: {e}"),
                                caused_by: None,
                            })?;
                        let pos_meta = positions_writer
                            .write_term(IndexOptions::Positions, [(0_u32, occs.as_slice())])
                            .map_err(|e| QuorixError::Internal {
                                reason: format!("percolator positions write_term failed: {e}"),
                                caused_by: None,
                            })?;
                        let meta = TermMeta::from(&pmeta)
                            .with_positions_meta(&pos_meta)
                            .map_err(|e| QuorixError::Internal {
                                reason: format!(
                                    "percolator TermMeta::with_positions_meta failed: {e}"
                                ),
                                caused_by: None,
                            })?;
                        td_field.add_term(term.as_bytes(), meta).map_err(|e| {
                            QuorixError::Internal {
                                reason: format!("percolator term_dict add_term failed: {e}"),
                                caused_by: None,
                            }
                        })?;
                    }
                    td_field.finish().map_err(|e| QuorixError::Internal {
                        reason: format!("percolator term_dict finish failed: {e}"),
                        caused_by: None,
                    })?;
                    norms_writer
                        .add_field(FieldId::new(field_id), vec![norm_byte])
                        .map_err(|e| QuorixError::Internal {
                            reason: format!("percolator norms add_field failed: {e}"),
                            caused_by: None,
                        })?;
                    field_stats.push(FieldBm25Stats {
                        field_id,
                        doc_count: 1,
                        sum_total_term_freq: u64::from(total_tokens),
                        sum_doc_freq: term_positions.len() as u64,
                    });
                    has_postings = true;
                    has_positions = true;
                    has_norms = true;
                }

                field_entries.push(FieldInfoEntry {
                    field_id,
                    name: field_name.clone(),
                    field_type: "text".to_owned(),
                    multi_valued: values.len() > 1,
                    indexed: true,
                    doc_values: false,
                    stored: false,
                    norms: true,
                    has_positions: true,
                    has_offsets: false,
                    analyzer: Some(analysis.search_of(field_name).to_owned()),
                    similarity: None,
                });
            }
            PercolatorFieldType::Keyword => {
                let mut kw_counts: BTreeMap<String, u32> = BTreeMap::new();
                for v in values {
                    if let PercolatorFieldValue::Text(s) = v {
                        let norm =
                            normalize_keyword_if_configured(keyword_normalizers, field_name, s);
                        doc_terms.insert((field_name.clone(), norm.clone()));
                        *kw_counts.entry(norm).or_insert(0) += 1;
                    }
                }
                if !kw_counts.is_empty() {
                    let mut td_field = term_dict_writer.begin_field(field_id, 1).map_err(|e| {
                        QuorixError::Internal {
                            reason: format!("percolator kw begin_field failed: {e}"),
                            caused_by: None,
                        }
                    })?;
                    let mut kw_vals: Vec<Vec<u8>> = Vec::with_capacity(kw_counts.len());
                    for (term, tf) in &kw_counts {
                        let pmeta = postings_writer
                            .write_term(&[PostingInput::new(0, *tf, 0)], true)
                            .map_err(|e| QuorixError::Internal {
                                reason: format!("percolator kw postings failed: {e}"),
                                caused_by: None,
                            })?;
                        td_field
                            .add_term(term.as_bytes(), TermMeta::from(&pmeta))
                            .map_err(|e| QuorixError::Internal {
                                reason: format!("percolator kw term add_term failed: {e}"),
                                caused_by: None,
                            })?;
                        kw_vals.push(term.as_bytes().to_vec());
                    }
                    td_field.finish().map_err(|e| QuorixError::Internal {
                        reason: format!("percolator kw finish failed: {e}"),
                        caused_by: None,
                    })?;
                    let first_kw = kw_vals.first().cloned().unwrap_or_default();
                    let _ = dv_writer.add_sorted_keyword_column(
                        FieldId::new(field_id),
                        &[Some(first_kw.as_slice())],
                    );
                    has_postings = true;
                    has_dv = true;
                }
                field_entries.push(FieldInfoEntry {
                    field_id,
                    name: field_name.clone(),
                    field_type: "keyword".to_owned(),
                    multi_valued: values.len() > 1,
                    indexed: true,
                    doc_values: true,
                    stored: false,
                    norms: false,
                    has_positions: false,
                    has_offsets: false,
                    analyzer: None,
                    similarity: None,
                });
            }
            PercolatorFieldType::Long => {
                let mut pts = Vec::new();
                for v in values {
                    if let PercolatorFieldValue::Long(n) = v {
                        pts.push((0_u32, *n));
                    }
                }
                if let Some(&(_, first)) = pts.first() {
                    bkd_writer
                        .add_i64_field(FieldId::new(field_id), &pts)
                        .map_err(|e| QuorixError::Internal {
                            reason: format!("percolator bkd i64 failed: {e}"),
                            caused_by: None,
                        })?;
                    let _ = dv_writer.add_i64_column(FieldId::new(field_id), &[Some(first)]);
                    has_bkd = true;
                    has_dv = true;
                }
                field_entries.push(FieldInfoEntry {
                    field_id,
                    name: field_name.clone(),
                    field_type: "long".to_owned(),
                    multi_valued: values.len() > 1,
                    indexed: true,
                    doc_values: true,
                    stored: false,
                    norms: false,
                    has_positions: false,
                    has_offsets: false,
                    analyzer: None,
                    similarity: None,
                });
            }
            PercolatorFieldType::Double => {
                let mut pts = Vec::new();
                for v in values {
                    if let PercolatorFieldValue::Double(n) = v {
                        pts.push((0_u32, *n));
                    } else if let PercolatorFieldValue::Long(n) = v {
                        pts.push((0_u32, *n as f64));
                    }
                }
                if let Some(&(_, first)) = pts.first() {
                    bkd_writer
                        .add_f64_field(FieldId::new(field_id), &pts)
                        .map_err(|e| QuorixError::Internal {
                            reason: format!("percolator bkd f64 failed: {e}"),
                            caused_by: None,
                        })?;
                    let _ = dv_writer.add_f64_column(FieldId::new(field_id), &[Some(first)]);
                    has_bkd = true;
                    has_dv = true;
                }
                field_entries.push(FieldInfoEntry {
                    field_id,
                    name: field_name.clone(),
                    field_type: "double".to_owned(),
                    multi_valued: values.len() > 1,
                    indexed: true,
                    doc_values: true,
                    stored: false,
                    norms: false,
                    has_positions: false,
                    has_offsets: false,
                    analyzer: None,
                    similarity: None,
                });
            }
            PercolatorFieldType::Bool => {
                if let Some(PercolatorFieldValue::Bool(b)) = values.first() {
                    let s = if *b { "true" } else { "false" };
                    doc_terms.insert((field_name.clone(), s.to_owned()));
                    let mut td_field = term_dict_writer.begin_field(field_id, 1).map_err(|e| {
                        QuorixError::Internal {
                            reason: format!("percolator bool begin_field failed: {e}"),
                            caused_by: None,
                        }
                    })?;
                    let pmeta = postings_writer
                        .write_term(&[PostingInput::new(0, 1, 0)], true)
                        .map_err(|e| QuorixError::Internal {
                            reason: format!("percolator bool postings failed: {e}"),
                            caused_by: None,
                        })?;
                    td_field
                        .add_term(s.as_bytes(), TermMeta::from(&pmeta))
                        .map_err(|e| QuorixError::Internal {
                            reason: format!("percolator bool term add_term failed: {e}"),
                            caused_by: None,
                        })?;
                    td_field.finish().map_err(|e| QuorixError::Internal {
                        reason: format!("percolator bool finish failed: {e}"),
                        caused_by: None,
                    })?;
                    let _ = dv_writer.add_bool_column(FieldId::new(field_id), &[Some(*b)]);
                    has_postings = true;
                    has_dv = true;
                }
                field_entries.push(FieldInfoEntry {
                    field_id,
                    name: field_name.clone(),
                    field_type: "boolean".to_owned(),
                    multi_valued: false,
                    indexed: true,
                    doc_values: true,
                    stored: false,
                    norms: false,
                    has_positions: false,
                    has_offsets: false,
                    analyzer: None,
                    similarity: None,
                });
            }
        }
    }

    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: field_entries,
    })
    .map_err(|e| QuorixError::Internal {
        reason: format!("percolator add_field_infos failed: {e}"),
        caused_by: None,
    })?;
    qseg.set_field_stats(field_stats);

    if has_postings {
        let (td_bytes, _) = term_dict_writer
            .finish()
            .map_err(|e| QuorixError::Internal {
                reason: format!("percolator term_dict finish failed: {e}"),
                caused_by: None,
            })?;
        let post_bytes = postings_writer.finish();
        qseg.add_section(SectionKind::TermDictFst, td_bytes)
            .map_err(|e| QuorixError::Internal {
                reason: format!("percolator add TermDictFst failed: {e}"),
                caused_by: None,
            })?;
        qseg.add_section(SectionKind::Postings, post_bytes)
            .map_err(|e| QuorixError::Internal {
                reason: format!("percolator add Postings failed: {e}"),
                caused_by: None,
            })?;
    }
    if has_positions {
        let pos_bytes = positions_writer
            .finish()
            .map_err(|e| QuorixError::Internal {
                reason: format!("percolator positions finish failed: {e}"),
                caused_by: None,
            })?;
        qseg.add_section(SectionKind::PositionsOffsets, pos_bytes)
            .map_err(|e| QuorixError::Internal {
                reason: format!("percolator add PositionsOffsets failed: {e}"),
                caused_by: None,
            })?;
    }
    if has_norms {
        norms_writer
            .finish_into_qseg(&mut qseg)
            .map_err(|e| QuorixError::Internal {
                reason: format!("percolator add Norms failed: {e}"),
                caused_by: None,
            })?;
    }
    if has_dv {
        dv_writer
            .write_to_qseg(&mut qseg)
            .map_err(|e| QuorixError::Internal {
                reason: format!("percolator add DocValues failed: {e}"),
                caused_by: None,
            })?;
    }
    if has_bkd {
        let bkd_bytes = bkd_writer.finish().map_err(|e| QuorixError::Internal {
            reason: format!("percolator bkd finish failed: {e}"),
            caused_by: None,
        })?;
        qseg.add_section(SectionKind::BkdPoints, bkd_bytes)
            .map_err(|e| QuorixError::Internal {
                reason: format!("percolator add BkdPoints failed: {e}"),
                caused_by: None,
            })?;
    }

    let (seg_bytes, _) = qseg.into_bytes().map_err(|e| QuorixError::Internal {
        reason: format!("percolator qseg into_bytes failed: {e}"),
        caused_by: None,
    })?;
    let reader =
        Arc::new(
            QsegReader::open_bytes(seg_bytes).map_err(|e| QuorixError::Internal {
                reason: format!("percolator QsegReader::open_bytes failed: {e}"),
                caused_by: None,
            })?,
        );
    let seg_reader =
        QsegSegmentReader::from_qseg(reader, None, None).map_err(|e| QuorixError::Internal {
            reason: format!("percolator QsegSegmentReader::from_qseg failed: {e}"),
            caused_by: None,
        })?;
    if !keyword_normalizers.is_empty() {
        seg_reader.set_keyword_normalizers_shared(keyword_normalizers);
    }
    Ok((Arc::new(seg_reader), doc_terms))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequential_percolate_calls_do_not_reuse_filter_cache() {
        let mut index = PercolatorIndex::new();
        index.register_field_type("n", PercolatorFieldType::Long);
        let analyzers = AnalyzerRegistry::with_builtins();
        let sec = SecurityContext::unrestricted();
        let q1 = quorix_query::parse_query_dsl(r#"{"range":{"n":{"gte":10}}}"#).expect("q1");
        let q3 = quorix_query::parse_query_dsl(r#"{"range":{"n":{"gte":30}}}"#).expect("q3");
        index
            .register(PercolatedQuery::new("pq1", q1), &analyzers)
            .expect("reg1");
        index
            .register(PercolatedQuery::new("pq3", q3), &analyzers)
            .expect("reg3");

        let d25 = PercolatorDocument::from_json_bytes(br#"{"n":25}"#).expect("d25");
        let d45 = PercolatorDocument::from_json_bytes(br#"{"n":45}"#).expect("d45");

        let ids = |doc: &PercolatorDocument| -> Vec<String> {
            let mut found: Vec<String> = index
                .percolate(doc, &analyzers, &sec)
                .expect("percolate")
                .into_iter()
                .map(|m| m.id)
                .collect();
            found.sort();
            found
        };

        assert_eq!(ids(&d25), vec!["pq1"]);
        assert_eq!(ids(&d45), vec!["pq1", "pq3"]);
        assert_eq!(ids(&d25), vec!["pq1"]);
    }
}
