//! `_termvectors` and `_mtermvectors`: the terms of single documents with their positions,
//! offsets and statistics.
//!
//! The index keeps no term vectors. A field with a `term_vector` setting is analyzed again from
//! the values that indexing gave it, every other field that a request names from `_source`. The
//! statistics come from the term dictionaries of the segments. They would tell a user with
//! document, field or masking rules about hidden documents, so for such a user the visible
//! documents are counted instead.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::time::Instant;

use hyper::StatusCode;
use hyper::body::Bytes;
use quorix_analysis::{AnalysisScratch, Analyzer, AnalyzerRegistry, TokenStream as _};
use quorix_common::{
    CausedBy, FieldMapping, FieldType, IndexMapping, IndexMetadata, QuorixError, QuorixResult,
    SecurityContext, wildcard_match,
};
use quorix_index::{MappedValue, MappingEngine, SegmentReader};
use quorix_query::term_statistics;
use serde_json::Value;

use crate::engine::{SingleNodeEngine, block_on_ready};
use crate::indices_ops_handler::{Resp, blocking, ok_json, required_param};
use crate::json_out::{write_arena_value, write_bool, write_f32, write_json_str, write_key};
use crate::json_out::{write_i64, write_u64};
use crate::sax::{ArenaValue, DedupObject, DocArenaPool, parse_document_dedup};
use crate::server::HttpRequestContext;

/// Reason of the error that wraps a failure of one document.
const FAILED: &str = "failed to execute term vector request";
/// Positions between two values when neither the mapping nor the analyzer names a gap.
const DEFAULT_GAP: i64 = 100;
/// Longest edge n-gram of the `_index_prefix` field of a `search_as_you_type` field.
const SAYT_PREFIX_CHARS: usize = 20;
/// Documents read at once while the visible documents are counted.
const COUNT_BATCH: usize = 512;

/// Which terms of a field a request wants (`filter`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermFilter {
    pub max_num_terms: i32,
    pub min_term_freq: i32,
    pub max_term_freq: i32,
    pub min_doc_freq: i32,
    pub max_doc_freq: i32,
    pub min_word_length: i32,
    pub max_word_length: i32,
}

impl Default for TermFilter {
    fn default() -> Self {
        Self {
            max_num_terms: 25,
            min_term_freq: 0,
            max_term_freq: i32::MAX,
            min_doc_freq: 0,
            max_doc_freq: i32::MAX,
            min_word_length: 0,
            max_word_length: 0,
        }
    }
}

/// A request for the term vectors of one document.
#[derive(Debug, Clone)]
pub struct TermVectorsRequest {
    pub index: Option<String>,
    pub id: Option<String>,
    /// A document that is not in the index.
    pub inline_doc: Option<Vec<u8>>,
    pub routing: Option<String>,
    /// Names or patterns; `None` asks for the fields with a `term_vector` setting.
    pub fields: Option<Vec<String>>,
    pub positions: bool,
    pub offsets: bool,
    pub payloads: bool,
    pub field_statistics: bool,
    pub term_statistics: bool,
    /// Reads the document also when it was not refreshed yet.
    pub realtime: bool,
    pub per_field_analyzer: BTreeMap<String, String>,
    pub filter: Option<TermFilter>,
    /// The version the document has to have.
    pub version: Option<i64>,
}

impl Default for TermVectorsRequest {
    fn default() -> Self {
        Self {
            index: None,
            id: None,
            inline_doc: None,
            routing: None,
            fields: None,
            positions: true,
            offsets: true,
            payloads: true,
            field_statistics: true,
            term_statistics: false,
            realtime: true,
            per_field_analyzer: BTreeMap::new(),
            filter: None,
            version: None,
        }
    }
}

/// One occurrence of a term.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermVectorToken {
    pub position: Option<u32>,
    /// Start and end in UTF-16 units.
    pub offsets: Option<(u32, u32)>,
    /// Payload in base64.
    pub payload: Option<String>,
}

/// One term of a field.
#[derive(Debug, Clone, PartialEq)]
pub struct TermVectorTerm {
    pub term: String,
    pub term_freq: u64,
    /// Document and total frequency in the index.
    pub statistics: Option<(u64, u64)>,
    /// `None` when neither positions, offsets nor payloads are known.
    pub tokens: Option<Vec<TermVectorToken>>,
    pub score: Option<f32>,
}

/// Totals of a field in the index.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FieldStatistics {
    pub sum_doc_freq: u64,
    pub doc_count: u64,
    pub sum_total_term_freq: u64,
}

/// The terms of one field, in byte order.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldTermVector {
    pub field: String,
    pub statistics: Option<FieldStatistics>,
    pub terms: Vec<TermVectorTerm>,
}

/// The term vectors of one document.
#[derive(Debug, Clone, PartialEq)]
pub struct TermVectorsResult {
    pub index: String,
    pub id: Option<String>,
    pub version: u64,
    pub found: bool,
    pub took_ms: u64,
    pub term_vectors: Vec<FieldTermVector>,
}

// ---------------------------------------------------------------------------------------------
// Fields and their values
// ---------------------------------------------------------------------------------------------

/// What becomes of the tokens of a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Grams {
    Words,
    /// Shingles of `size` words; `filler` stands for a missing word between two others.
    Shingles {
        size: usize,
        filler: &'static str,
    },
    /// Edge n-grams of each word.
    Edges {
        min: usize,
        max: usize,
    },
    /// Edge n-grams of the shingles of `size` words. At the end of the text the missing words
    /// are empty.
    ShingleEdges {
        size: usize,
    },
}

/// A field that can have term vectors.
struct TvField<'a> {
    name: String,
    /// Mapping of the field; of the parent for a generated sub-field.
    mapping: &'a FieldMapping,
    /// Field whose values it has: its own name, or the parent of a generated sub-field.
    values_of: String,
    /// Where these values stand in the document: multi-fields read the value of their parent.
    source_path: String,
    grams: Grams,
    /// The value is one term.
    whole: bool,
    /// The `term_vector` setting.
    vector: Option<&'a str>,
}

/// The indexed text-like fields of `mapping`.
fn tv_fields(mapping: &IndexMapping) -> Vec<TvField<'_>> {
    fn walk<'a>(
        prefix: &str,
        parent_source: Option<&str>,
        fields: &'a BTreeMap<String, FieldMapping>,
        out: &mut Vec<TvField<'a>>,
    ) {
        for (name, field) in fields {
            let path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            if matches!(field.field_type, FieldType::Object | FieldType::Nested) {
                walk(&path, None, &field.sub_fields, out);
                continue;
            }
            let source = parent_source.unwrap_or(&path).to_owned();
            if field.indexed {
                push_field(&path, &source, field, out);
            }
            walk(&path, Some(&source), &field.sub_fields, out);
        }
    }

    fn push_field<'a>(
        path: &str,
        source: &str,
        field: &'a FieldMapping,
        out: &mut Vec<TvField<'a>>,
    ) {
        let vector = quorix_index::field_term_vector(field).filter(|mode| *mode != "no");
        let mut push = |suffix: &str, grams: Grams, whole: bool, vector: Option<&'a str>| {
            out.push(TvField {
                name: format!("{path}{suffix}"),
                mapping: field,
                values_of: path.to_owned(),
                source_path: source.to_owned(),
                grams,
                whole,
                vector,
            });
        };
        match field.field_type {
            FieldType::Text | FieldType::MatchOnlyText => {
                push("", Grams::Words, false, vector);
                let params = quorix_index::field_params(field);
                if params.index_phrases {
                    let pairs = Grams::Shingles {
                        size: 2,
                        filler: "_",
                    };
                    push(quorix_index::FAST_PHRASE_SUFFIX, pairs, false, None);
                }
                if let Some(cfg) = params.index_prefixes {
                    let edges = Grams::Edges {
                        min: usize::try_from(cfg.min_chars).unwrap_or(1).max(1),
                        max: usize::try_from(cfg.max_chars).unwrap_or(1).max(1),
                    };
                    push(quorix_index::INDEX_PREFIX_SUFFIX, edges, false, None);
                }
            }
            FieldType::SearchAsYouType => {
                push("", Grams::Words, false, vector);
                let max = quorix_index::field_max_shingle_size(field);
                for size in 2..=max {
                    let grams = Grams::Shingles { size, filler: "" };
                    push(&format!("._{size}gram"), grams, false, vector);
                }
                let grams = Grams::ShingleEdges { size: max };
                push("._index_prefix", grams, false, None);
            }
            FieldType::Keyword | FieldType::Wildcard => push("", Grams::Words, true, None),
            _ => {}
        }
    }

    let mut out = Vec::new();
    walk("", None, &mapping.fields, &mut out);
    out
}

/// The field below a `flat_object` field that `name` stands for.
fn flat_object_field<'a>(mapping: &'a IndexMapping, name: &str) -> Option<TvField<'a>> {
    let (dot, _) = name.match_indices('.').find(|(dot, _)| {
        mapping
            .get_field_path(&name[..*dot])
            .is_some_and(|field| field.field_type == FieldType::FlatObject)
    })?;
    let field = mapping.get_field_path(&name[..dot])?;
    if !field.indexed || matches!(&name[dot + 1..], "_value" | "_valueAndPath") {
        return None;
    }
    Some(TvField {
        name: name.to_owned(),
        mapping: field,
        values_of: name.to_owned(),
        source_path: name.to_owned(),
        grams: Grams::Words,
        whole: false,
        vector: None,
    })
}

/// Collects the values at `path` of a document the way a field reads them from `_source`: names
/// may hold dots, and a value that stands above the end of the path counts as well, which is how
/// a multi-field finds the value of its parent.
fn source_values(value: &Value, path: &[&str], out: &mut Vec<String>) {
    match value {
        Value::Object(object) => {
            let mut key = String::new();
            for (i, part) in path.iter().enumerate() {
                if i > 0 {
                    key.push('.');
                }
                key.push_str(part);
                if let Some(next) = object.get(&key).filter(|next| !next.is_null()) {
                    source_values(next, &path[i + 1..], out);
                    return;
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                source_values(item, path, out);
            }
        }
        Value::String(text) => out.push(text.clone()),
        Value::Number(number) => out.push(number.to_string()),
        Value::Bool(flag) => out.push(flag.to_string()),
        Value::Null => {}
    }
}

/// Removes every value of a document that the user may not read as it is, so that it cannot
/// show up in a multi-field or in the target of a `copy_to`.
fn drop_hidden(path: &str, value: &mut Value, rules: &crate::field_rules::FieldRules<'_>) {
    match value {
        Value::Object(object) => object.retain(|name, child| {
            let path = if path.is_empty() {
                name.clone()
            } else {
                format!("{path}.{name}")
            };
            keep_visible(&path, child, rules)
        }),
        Value::Array(items) => items.retain_mut(|item| keep_visible(path, item, rules)),
        _ => {}
    }
}

fn keep_visible(path: &str, value: &mut Value, rules: &crate::field_rules::FieldRules<'_>) -> bool {
    if matches!(value, Value::Object(_) | Value::Array(_)) {
        drop_hidden(path, value, rules);
        true
    } else {
        rules.is_unmasked(path)
    }
}

/// A document with the values that indexing gives its fields, worked out on first use.
struct TvDoc<'a> {
    source: Value,
    meta: &'a IndexMetadata,
    mapping: &'a IndexMapping,
    indexed: Option<BTreeMap<String, Vec<String>>>,
}

impl TvDoc<'_> {
    fn indexed(&mut self) -> QuorixResult<&BTreeMap<String, Vec<String>>> {
        if self.indexed.is_none() {
            let source = self.source.to_string().into_bytes();
            let (root, _) = crate::nested_split::split_nested_document(&source, self.mapping);
            let root = root.unwrap_or(source);
            let prepared = MappingEngine::new()
                .with_strict_validation(false)
                .prepare_document_with_settings(
                    &self.meta.name,
                    self.mapping,
                    &self.meta.settings,
                    0,
                    &root,
                )?;
            let mut values: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for field in prepared.fields {
                if let MappedValue::Text(text) | MappedValue::Keyword(text) = field.value {
                    let of_field = values.entry(field.field_name).or_default();
                    of_field.push(text.into_owned());
                }
            }
            self.indexed = Some(values);
        }
        Ok(self.indexed.get_or_insert_default())
    }
}

// ---------------------------------------------------------------------------------------------
// Tokens
// ---------------------------------------------------------------------------------------------

/// A token of one value.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Tok {
    text: String,
    /// Position increments added up from the start of the value; the first word has 1.
    at: i64,
    start: u32,
    end: u32,
    payload: Option<String>,
}

/// How a field of the answer is analyzed.
struct Plan<'a> {
    field: &'a TvField<'a>,
    /// `None` makes the value one term.
    analyzer: Option<Arc<Analyzer>>,
    gap: i64,
    /// Values and positions as in the index, else read from `_source`.
    indexed: bool,
    /// Whether empty values move the position, as they do in the index.
    empty_values: bool,
    grams: Grams,
    payloads: bool,
}

fn default_analyzer(analyzers: &AnalyzerRegistry) -> &'static str {
    if analyzers.contains_analyzer("default") {
        "default"
    } else {
        "standard"
    }
}

impl<'a> Plan<'a> {
    fn new(
        field: &'a TvField<'a>,
        other_analyzer: Option<&str>,
        indexed: bool,
        analyzers: &AnalyzerRegistry,
    ) -> QuorixResult<Self> {
        if field.whole && other_analyzer.is_none() {
            return Ok(Self {
                field,
                analyzer: None,
                gap: 0,
                indexed,
                empty_values: indexed,
                grams: Grams::Words,
                payloads: false,
            });
        }
        let name = other_analyzer
            .or(field.mapping.analyzer.as_deref())
            .filter(|name| analyzers.contains_analyzer(name))
            .unwrap_or_else(|| default_analyzer(analyzers));
        let of_mapping = quorix_index::field_params(field.mapping).position_increment_gap;
        let gap = if other_analyzer.is_none() && of_mapping >= 0 {
            i64::from(of_mapping)
        } else {
            // The registry names no gap for the built-in standard analyzer, but the index keeps one.
            analyzers
                .position_increment_gap(name)
                .filter(|gap| *gap > 0 || !matches!(name, "standard" | "default"))
                .map_or(DEFAULT_GAP, i64::from)
        };
        Ok(Self {
            field,
            analyzer: Some(analyzers.resolve(name)?),
            gap,
            indexed,
            empty_values: indexed,
            // The analyzer of the request replaces the one that makes the grams.
            grams: if other_analyzer.is_some() {
                Grams::Words
            } else {
                field.grams
            },
            payloads: indexed
                && field.vector.is_some_and(|mode| mode.contains("payloads"))
                && analyzers.stores_type_payload(name),
        })
    }

    fn values(&self, doc: &mut TvDoc<'_>) -> QuorixResult<Vec<String>> {
        if self.indexed {
            let values = doc.indexed()?.get(&self.field.values_of);
            return Ok(values.cloned().unwrap_or_default());
        }
        let path: Vec<&str> = self.field.name.split('.').collect();
        let mut values = Vec::new();
        source_values(&doc.source, &path, &mut values);
        if self.analyzer.is_none() {
            for value in &mut values {
                let normal = quorix_index::normalize_keyword_query_value(self.field.mapping, value);
                *value = normal.into_owned();
            }
        }
        Ok(values)
    }

    /// The tokens of all values, with positions and offsets that run through the document.
    fn tokens(&self, values: &[String]) -> Vec<Tok> {
        let mut out: Vec<Tok> = Vec::new();
        let (mut position, mut offset) = (-1_i64, 0_u32);
        for value in values {
            let length = u32::try_from(value.encode_utf16().count()).unwrap_or(u32::MAX);
            let (tokens, trailing) = self.analyze(value, length);
            let last = tokens.iter().map(|tok| tok.at).max().unwrap_or(0);
            for mut tok in tokens {
                tok.at += position;
                tok.start = tok.start.saturating_add(offset);
                tok.end = tok.end.saturating_add(offset);
                out.push(tok);
            }
            // The index counts the gap after every value, a document that is analyzed for the
            // answer only after the first value with a token.
            if self.empty_values || !out.is_empty() {
                position += last + self.gap;
                offset = offset.saturating_add(length).saturating_add(1);
                if self.empty_values {
                    position += trailing;
                }
            }
        }
        out
    }

    /// Tokens of one value and the position increment left over at its end.
    fn analyze(&self, value: &str, length: u32) -> (Vec<Tok>, i64) {
        let Some(analyzer) = &self.analyzer else {
            let whole = Tok {
                text: value.to_owned(),
                at: 1,
                start: 0,
                end: length,
                payload: None,
            };
            return (vec![whole], 0);
        };
        let mut scratch = AnalysisScratch::with_capacity(
            value.len(),
            16,
            analyzer.char_filter_count(),
            analyzer.token_filter_count(),
        );
        let mut stream = analyzer.pipeline(value, &mut scratch);
        let mut words = Vec::new();
        let mut at = 0;
        while let Some(tok) = stream.next_token() {
            at += i64::from(tok.pos_inc);
            words.push(Tok {
                text: tok.text.to_owned(),
                at,
                start: tok.start_utf16,
                end: tok.end_utf16,
                payload: self
                    .payloads
                    .then(|| crate::xcontent::base64::encode_base64(tok.kind.as_str().as_bytes())),
            });
        }
        let trailing = i64::from(stream.trailing_pos_inc());
        let tokens = match self.grams {
            Grams::Words => words,
            Grams::Shingles { size, filler } => shingles(&words, size, filler, false),
            Grams::Edges { min, max } => edges(&words, min, max),
            Grams::ShingleEdges { size } => {
                edges(&shingles(&words, size, "", true), 1, SAYT_PREFIX_CHARS)
            }
        };
        (tokens, trailing)
    }
}

/// Shingles of `size` words that start at a word. With `pad` the words missing at the end of the
/// text are empty, else a shingle has to be complete.
fn shingles(words: &[Tok], size: usize, filler: &str, pad: bool) -> Vec<Tok> {
    let mut places: BTreeMap<i64, Vec<&Tok>> = BTreeMap::new();
    for word in words {
        places.entry(word.at).or_default().push(word);
    }
    let Some(last) = places.keys().next_back().copied() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (&at, firsts) in &places {
        let size = i64::try_from(size).unwrap_or(i64::MAX);
        if at + size - 1 > last && !pad {
            break;
        }
        let mut built: Vec<Tok> = firsts.iter().map(|word| (*word).clone()).collect();
        for place in at + 1..at + size {
            let mut longer = Vec::new();
            for start in &built {
                match places.get(&place) {
                    Some(next) => longer.extend(next.iter().map(|word| Tok {
                        text: format!("{} {}", start.text, word.text),
                        end: word.end,
                        ..start.clone()
                    })),
                    None => longer.push(Tok {
                        text: format!("{} {filler}", start.text),
                        ..start.clone()
                    }),
                }
            }
            built = longer;
        }
        out.extend(built);
    }
    out
}

/// The first `min` to `max` characters of every word.
fn edges(words: &[Tok], min: usize, max: usize) -> Vec<Tok> {
    let mut out = Vec::new();
    for word in words {
        let ends = word.text.char_indices().map(|(i, c)| i + c.len_utf8());
        for end in ends.take(max).skip(min - 1) {
            out.push(Tok {
                text: word.text[..end].to_owned(),
                ..word.clone()
            });
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------------------------

/// Statistics of one field for the answer.
#[derive(Debug, Default)]
struct Counted {
    totals: FieldStatistics,
    /// Whether the index knows the field.
    known: bool,
    /// Document and total frequency of the terms of the answer.
    terms: HashMap<String, (u64, u64)>,
}

/// Reads the statistics of `field` from the dictionaries of the segments.
fn dictionary_statistics<'t>(
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    field: &str,
    terms: impl Iterator<Item = &'t String> + Clone,
) -> QuorixResult<Counted> {
    let mut counted = Counted::default();
    for segment in segments {
        let segment = segment.as_ref();
        let Some(id) = segment.field_id_by_name(field, sec) else {
            continue;
        };
        let totals = term_statistics::field_totals(segment, id, sec)?;
        counted.known |= totals.sum_doc_freq > 0;
        counted.totals.sum_doc_freq += totals.sum_doc_freq;
        counted.totals.sum_total_term_freq += totals.sum_total_term_freq;
        counted.totals.doc_count += term_statistics::field_doc_count(segment, id, sec)?;
        for term in terms.clone() {
            if let Some(meta) = term_statistics::term_meta(segment, id, term.as_bytes(), sec)? {
                let entry = counted.terms.entry(term.clone()).or_default();
                entry.0 += u64::from(meta.doc_freq);
                entry.1 += term_statistics::total_term_freq(segment, id, &meta, sec);
            }
        }
    }
    Ok(counted)
}

// ---------------------------------------------------------------------------------------------
// `filter`
// ---------------------------------------------------------------------------------------------

impl TermFilter {
    /// The best terms with their scores. `terms` are in byte order, each with its frequency in
    /// the document and its document frequency.
    fn best<'t>(
        &self,
        terms: &[(&'t str, u64, u64)],
        doc_count: u64,
    ) -> QuorixResult<HashMap<&'t str, f32>> {
        let limit = usize::try_from(self.max_num_terms).map_err(|_| {
            illegal(format!(
                "maxSize must be >= 0 and < 2147483631; got: {}",
                self.max_num_terms
            ))
        })?;
        let mut queue = ScoreQueue::default();
        for &(term, freq, doc_freq) in terms {
            if limit == 0
                || self.is_noise(term, freq)
                || doc_freq == 0
                || above(doc_freq, self.max_doc_freq)
                || below(doc_freq, self.min_doc_freq)
            {
                continue;
            }
            let idf = ((doc_count + 1) as f64 / (doc_freq + 1) as f64).ln() + 1.0;
            queue.offer(term, freq as f32 * idf as f32, limit);
        }
        Ok(queue.heap.into_iter().collect())
    }

    fn is_noise(&self, term: &str, freq: u64) -> bool {
        let length = term.encode_utf16().count() as u64;
        below(length, self.min_word_length)
            || (self.max_word_length > 0 && above(length, self.max_word_length))
            || below(freq, self.min_term_freq)
            || above(freq, self.max_term_freq)
    }
}

fn below(n: u64, min: i32) -> bool {
    u64::try_from(min).is_ok_and(|min| n < min)
}

fn above(n: u64, max: i32) -> bool {
    u64::try_from(max).map_or(true, |max| n > max)
}

/// A heap with the smallest score on top. Which of several equal scores leaves first follows
/// from the way the heap moves its entries, so it moves them like Lucene does.
#[derive(Default)]
struct ScoreQueue<'t> {
    heap: Vec<(&'t str, f32)>,
}

impl<'t> ScoreQueue<'t> {
    fn offer(&mut self, term: &'t str, score: f32, limit: usize) {
        if self.heap.len() < limit {
            self.heap.push((term, score));
            let mut i = self.heap.len() - 1;
            while i > 0 && score < self.heap[(i - 1) / 2].1 {
                self.heap.swap(i, (i - 1) / 2);
                i = (i - 1) / 2;
            }
        } else if self.heap[0].1 < score {
            self.heap[0] = (term, score);
            let mut i = 0;
            loop {
                let mut child = 2 * i + 1;
                if child + 1 < self.heap.len() && self.heap[child + 1].1 < self.heap[child].1 {
                    child += 1;
                }
                if child >= self.heap.len() || self.heap[child].1 >= score {
                    break;
                }
                self.heap.swap(i, child);
                i = child;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------------------------

/// A failure while the terms of a document are worked out.
fn failed(cause: &QuorixError) -> QuorixError {
    let inner = cause.to_envelope().error;
    let mut caused_by = CausedBy::new(inner.error_type, inner.reason);
    caused_by.index = inner.index;
    caused_by.index_uuid = inner.index_uuid;
    caused_by.caused_by = inner.caused_by;
    QuorixError::Typed {
        status: 500,
        error_type: "exception".to_owned(),
        reason: FAILED.to_owned(),
        caused_by: Some(Box::new(caused_by)),
    }
}

/// The cause that an answer names as the root of `error` when it is a wrapped failure of a
/// document.
pub(crate) fn root_of_failure(error: &QuorixError) -> Option<&CausedBy> {
    match error {
        QuorixError::Typed {
            reason, caused_by, ..
        } if reason == FAILED => caused_by.as_deref(),
        _ => None,
    }
}

/// The term vectors of a stored document (`id`) or of `inline_doc`, as the user of `sec` may
/// see them.
pub fn term_vectors(
    engine: &SingleNodeEngine,
    req: &TermVectorsRequest,
    sec: &SecurityContext,
) -> QuorixResult<TermVectorsResult> {
    let started = Instant::now();
    let index = req.index.as_deref().unwrap_or_default();
    engine.check_primaries_of(index, |name| {
        let id = req.id.as_deref().unwrap_or("null");
        format!("termvectors [{name}][{id}]: routing [null]")
    })?;
    let routing = engine.read_routing(index, req.routing.as_deref())?;
    let shard = if req.inline_doc.is_some() {
        engine.shard(index)?
    } else {
        engine.shard_for_doc(
            index,
            req.id.as_deref().unwrap_or_default(),
            routing.as_deref(),
        )?
    };
    let rules = crate::field_rules::FieldRules::for_index(engine, sec, &shard.name);
    let limited = !rules.hides_nothing();
    // Field rules alone, without the rights of a user, only choose the fields of the answer.
    let by_segments = limited && (sec.access.is_some() || rules.has_dls());
    let sec = rules.as_security_context();
    let meta = {
        let state = SingleNodeEngine::lock(&shard);
        crate::indices_ops::check_read_allowed(&state.metadata)?;
        Arc::clone(&state.metadata)
    };
    let split = engine.unit_count_for(&meta) > 1;
    let mut result = TermVectorsResult {
        index: shard.name.clone(),
        id: req.id.clone(),
        version: 0,
        found: false,
        took_ms: 0,
        term_vectors: Vec::new(),
    };
    let source = if let Some(doc) = &req.inline_doc {
        Bytes::copy_from_slice(doc)
    } else {
        let id = req.id.as_deref().unwrap_or_default();
        crate::routing_ops::check_read(&meta, id, routing.as_deref())?;
        // Rules are applied to segments: a user with rules sees refreshed documents only.
        let doc = if by_segments {
            engine.get_limited_doc_with_routing(&shard.name, id, routing.as_deref(), sec)?
        } else {
            let mut state = SingleNodeEngine::lock(&shard);
            // The hidden fields are dropped below; the whole source is never handed out.
            let internal = SecurityContext::unrestricted();
            SingleNodeEngine::read_locked(&shard, &mut state, id, req.realtime, &internal)?
        };
        let Some(doc) = doc.filter(|doc| {
            split
                || !crate::routing_ops::misrouted(
                    &meta,
                    id,
                    doc.routing.as_deref(),
                    routing.as_deref(),
                )
        }) else {
            return Ok(result);
        };
        if let Some(expected) = req.version
            && u64::try_from(expected) != Ok(doc.version)
        {
            return Err(failed(&QuorixError::VersionConflict {
                index: shard.name.clone(),
                index_uuid: Some(meta.uuid.to_string()),
                shard: Some(quorix_common::ShardId::new(shard.key.shard)),
                reason: format!(
                    "[{id}]: version conflict, current version [{}] is different than the one provided [{expected}]",
                    doc.version
                ),
            }));
        }
        result.version = doc.version;
        doc.source
    };
    result.found = true;

    let mapping = shard.unscoped_mapping.load_full();
    let mut source: Value =
        serde_json::from_slice(&source).map_err(|e| QuorixError::MapperParsing {
            reason: format!("failed to parse: {e}"),
            index: None,
            caused_by: None,
        })?;
    if limited {
        drop_hidden("", &mut source, &rules);
    }
    let mut doc = TvDoc {
        source,
        meta: &meta,
        mapping: &mapping,
        indexed: None,
    };
    let analyzers = engine.analyzers_for_index(&shard.name);
    let fields = answer_fields(req, &mapping, &rules);
    let mut vectors: Vec<(Plan<'_>, BTreeMap<String, Vec<Tok>>)> = Vec::new();
    for field in &fields {
        let plans = plans_of(req, field, &analyzers)?;
        for plan in plans {
            let values = plan.values(&mut doc).map_err(|e| failed(&e))?;
            let mut terms: BTreeMap<String, Vec<Tok>> = BTreeMap::new();
            for tok in plan.tokens(&values) {
                terms.entry(tok.text.clone()).or_default().push(tok);
            }
            if !terms.is_empty() {
                vectors.push((plan, terms));
                break;
            }
        }
    }

    let counts_needed = req.field_statistics || req.term_statistics || req.filter.is_some();
    let counted = if !counts_needed || vectors.is_empty() {
        Vec::new()
    } else {
        let scope = Arc::new(engine.open_targets(std::slice::from_ref(&shard.name))?);
        let (scope, seg_sec) = engine.limit_scope(scope, sec)?;
        let segments = &scope.snapshot.segments;
        if by_segments {
            visible_statistics(segments, &seg_sec, &rules, &meta, &mapping, &vectors)?
        } else {
            vectors
                .iter()
                .map(|(plan, terms)| {
                    // The path of a flat object is no field of its own.
                    if plan.field.mapping.field_type == FieldType::FlatObject {
                        return Ok(Counted::default());
                    }
                    dictionary_statistics(segments, &seg_sec, &plan.field.name, terms.keys())
                })
                .collect::<QuorixResult<_>>()?
        }
    };
    let mut counted = counted.into_iter();
    for (plan, terms) in vectors {
        let counted = counted.next().unwrap_or_default();
        let vector = field_vector(req, &plan, terms, &counted).map_err(|e| failed(&e))?;
        result.term_vectors.push(vector);
    }
    hash_order(&mut result.term_vectors);
    result.took_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok(result)
}

/// The fields of the mapping that the answer may show, by name.
fn answer_fields<'a>(
    req: &TermVectorsRequest,
    mapping: &'a IndexMapping,
    rules: &crate::field_rules::FieldRules<'_>,
) -> Vec<TvField<'a>> {
    let mut fields = tv_fields(mapping);
    if let Some(wanted) = &req.fields {
        fields.retain(|field| {
            wanted
                .iter()
                .any(|name| *name == field.name || wildcard_match(name, &field.name))
        });
        if req.inline_doc.is_none() {
            let names: BTreeSet<&String> = wanted.iter().collect();
            fields.extend(
                names
                    .iter()
                    .filter_map(|name| flat_object_field(mapping, name)),
            );
        }
    } else if req.inline_doc.is_none() {
        fields.retain(|field| field.vector.is_some());
    }
    // Hidden and masked fields have no term vectors, neither under the name of a sub-field.
    fields.retain(|field| {
        rules.is_unmasked(&field.name)
            && rules.is_unmasked(&field.values_of)
            && rules.is_unmasked(&field.source_path)
    });
    fields.sort_by(|a, b| a.name.cmp(&b.name));
    fields
}

/// Puts sorted `fields` into the order in which a hash map of Java lists them, so that the members
/// of the answer come as they do from OpenSearch.
fn hash_order(fields: &mut [FieldTermVector]) {
    let mut slots = fields.len().next_power_of_two();
    if fields.len() * 4 > slots * 3 {
        slots *= 2;
    }
    fields.sort_by_cached_key(|field| {
        let hash = field.field.encode_utf16().fold(0_u32, |hash, unit| {
            hash.wrapping_mul(31).wrapping_add(unit.into())
        });
        (hash ^ (hash >> 16)) as usize & (slots - 1)
    });
}

/// How `field` is analyzed; the second way counts when the first finds no term.
fn plans_of<'a>(
    req: &TermVectorsRequest,
    field: &'a TvField<'a>,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<Vec<Plan<'a>>> {
    let other = req.per_field_analyzer.get(&field.name).map(String::as_str);
    let mut plans = Vec::new();
    if req.inline_doc.is_some() {
        // The values are those of the index, but nothing is stored with them.
        let mut plan = Plan::new(field, other, true, analyzers)?;
        plan.payloads = false;
        plan.empty_values = false;
        plans.push(plan);
        return Ok(plans);
    }
    if field.vector.is_none() || other.is_some() {
        let stored = field.mapping.store == Some(true) || field.mapping.stored;
        plans.push(Plan::new(
            field,
            other,
            stored && other.is_none(),
            analyzers,
        )?);
    }
    if field.vector.is_some() {
        plans.push(Plan::new(field, None, true, analyzers)?);
    }
    Ok(plans)
}

/// Counts the terms of the answer over the documents the user can see.
fn visible_statistics(
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    rules: &crate::field_rules::FieldRules<'_>,
    meta: &IndexMetadata,
    mapping: &IndexMapping,
    vectors: &[(Plan<'_>, BTreeMap<String, Vec<Tok>>)],
) -> QuorixResult<Vec<Counted>> {
    let mut counted: Vec<Counted> = vectors.iter().map(|_| Counted::default()).collect();
    for segment in segments {
        let bj = segment.block_join(sec);
        let root_parents = bj.as_ref().and_then(|bj| bj.parent_bitset(0));
        let ids: Vec<u32> = (0..segment.effective_live_docs(sec).max_doc())
            .filter(|&doc_id| root_parents.as_ref().is_none_or(|pb| pb.is_parent(doc_id)))
            .collect();
        for ids in ids.chunks(COUNT_BATCH) {
            let sources = block_on_ready(segment.fetch_stored_sources(ids, sec))?;
            for source in sources.into_iter().flatten() {
                let Ok(mut source) = serde_json::from_slice::<Value>(&source) else {
                    continue;
                };
                drop_hidden("", &mut source, rules);
                let mut doc = TvDoc {
                    source,
                    meta,
                    mapping,
                    indexed: None,
                };
                for ((plan, wanted), counted) in vectors.iter().zip(&mut counted) {
                    let Ok(values) = plan.values(&mut doc) else {
                        continue;
                    };
                    let mut of_doc: HashMap<String, u64> = HashMap::new();
                    for tok in plan.tokens(&values) {
                        *of_doc.entry(tok.text).or_default() += 1;
                    }
                    if of_doc.is_empty() {
                        continue;
                    }
                    counted.known = true;
                    counted.totals.doc_count += 1;
                    for (term, freq) in of_doc {
                        counted.totals.sum_doc_freq += 1;
                        counted.totals.sum_total_term_freq += freq;
                        if wanted.contains_key(&term) {
                            let entry = counted.terms.entry(term).or_default();
                            entry.0 += 1;
                            entry.1 += freq;
                        }
                    }
                }
            }
        }
    }
    Ok(counted)
}

fn field_vector(
    req: &TermVectorsRequest,
    plan: &Plan<'_>,
    terms: BTreeMap<String, Vec<Tok>>,
    counted: &Counted,
) -> QuorixResult<FieldTermVector> {
    let stored = plan.indexed && req.inline_doc.is_none();
    let mode = plan.field.vector.filter(|_| stored);
    let keeps = |what: &str| mode.is_none_or(|mode| mode.contains(what));
    let positions = req.positions && keeps("positions");
    let offsets = req.offsets && keeps("offsets");
    let payloads =
        req.payloads && plan.payloads && terms.values().flatten().any(|tok| tok.payload.is_some());
    let scores = match &req.filter {
        Some(filter) => {
            let freqs: Vec<(&str, u64, u64)> = terms
                .iter()
                .map(|(term, tokens)| {
                    // A field that is not in the index is measured by the document itself.
                    let doc_freq = if counted.known {
                        counted.terms.get(term).map_or(0, |found| found.0)
                    } else {
                        1
                    };
                    (term.as_str(), tokens.len() as u64, doc_freq)
                })
                .collect();
            let doc_count = if counted.known {
                counted.totals.doc_count
            } else {
                1
            };
            let best = filter.best(&freqs, doc_count)?;
            let best: HashMap<String, f32> = best
                .into_iter()
                .map(|(term, score)| (term.to_owned(), score))
                .collect();
            Some(best)
        }
        None => None,
    };
    let mut out = Vec::with_capacity(terms.len());
    for (term, tokens) in terms {
        let score = scores.as_ref().map(|scores| scores.get(&term).copied());
        if score == Some(None) {
            continue;
        }
        let term_freq = tokens.len() as u64;
        let tokens = (positions || offsets || payloads).then(|| {
            tokens
                .into_iter()
                .map(|tok| TermVectorToken {
                    position: positions.then(|| u32::try_from(tok.at).unwrap_or(0)),
                    offsets: offsets.then_some((tok.start, tok.end)),
                    payload: tok.payload.filter(|_| payloads),
                })
                .collect()
        });
        out.push(TermVectorTerm {
            statistics: req
                .term_statistics
                .then(|| counted.terms.get(&term).copied().unwrap_or_default()),
            term,
            term_freq,
            tokens,
            score: score.flatten().map(|score| score.max(0.0)),
        });
    }
    Ok(FieldTermVector {
        field: plan.field.name.clone(),
        statistics: req.field_statistics.then_some(counted.totals),
        terms: out,
    })
}

// ---------------------------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------------------------

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

fn parse_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::Typed {
        status: 400,
        error_type: "parse_exception".to_owned(),
        reason: reason.into(),
        caused_by: None,
    }
}

fn request_error(what: impl std::fmt::Display) -> QuorixError {
    parse_error(format!("failed to parse term vectors request. {what}"))
}

fn coercion_error(value: &ArenaValue<'_>, wanted: &str) -> QuorixError {
    QuorixError::Parsing {
        reason: format!("Current token ({}) {wanted}", token_name(value)),
        line: None,
        col: None,
        caused_by: None,
    }
}

fn token_name(value: &ArenaValue<'_>) -> &'static str {
    match value {
        ArenaValue::Null => "VALUE_NULL",
        ArenaValue::Bool(true) => "VALUE_TRUE",
        ArenaValue::Bool(false) => "VALUE_FALSE",
        ArenaValue::Number(n) if n.as_raw_str().contains(['.', 'e', 'E']) => "VALUE_NUMBER_FLOAT",
        ArenaValue::Number(_) => "VALUE_NUMBER_INT",
        ArenaValue::Str(_) => "VALUE_STRING",
        ArenaValue::Array(_) => "START_ARRAY",
        ArenaValue::Object(_) => "START_OBJECT",
    }
}

fn text_of(value: &ArenaValue<'_>) -> QuorixResult<String> {
    match value {
        ArenaValue::Str(text) => Ok((*text).to_owned()),
        ArenaValue::Number(n) => Ok(n.as_raw_str().to_owned()),
        ArenaValue::Bool(flag) => Ok(flag.to_string()),
        other => Err(QuorixError::IllegalState {
            reason: format!("Can't get text on a {}", token_name(other)),
        }),
    }
}

fn flag_of_text(text: &str) -> QuorixResult<bool> {
    match text {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(illegal(format!(
            "Failed to parse value [{other}] as only [true] or [false] are allowed."
        ))),
    }
}

fn flag_of(value: &ArenaValue<'_>) -> QuorixResult<bool> {
    match value {
        ArenaValue::Bool(flag) => Ok(*flag),
        ArenaValue::Str(text) => flag_of_text(text),
        other => Err(coercion_error(other, "not of boolean type")),
    }
}

fn number_of(value: &ArenaValue<'_>) -> QuorixResult<i64> {
    let text = match value {
        ArenaValue::Str(text) => text,
        ArenaValue::Number(n) => n.as_raw_str(),
        other => {
            return Err(coercion_error(
                other,
                "not numeric, can not use numeric value accessors",
            ));
        }
    };
    text.parse::<i64>()
        .ok()
        .or_else(|| {
            let number = text.parse::<f64>().ok().filter(|n| n.is_finite())?;
            Some(number as i64)
        })
        .ok_or_else(|| QuorixError::Parsing {
            reason: format!("For input string: \"{text}\""),
            line: None,
            col: None,
            caused_by: None,
        })
}

fn filter_of(object: &DedupObject<'_>) -> QuorixResult<TermFilter> {
    let mut filter = TermFilter::default();
    for field in object.iter() {
        let target = match field.key {
            "max_num_terms" => &mut filter.max_num_terms,
            "min_term_freq" => &mut filter.min_term_freq,
            "max_term_freq" => &mut filter.max_term_freq,
            "min_doc_freq" => &mut filter.min_doc_freq,
            "max_doc_freq" => &mut filter.max_doc_freq,
            "min_word_length" => &mut filter.min_word_length,
            "max_word_length" => &mut filter.max_word_length,
            other => {
                return Err(request_error(format_args!(
                    "the field [{other}] is not valid for filter parameter for term vector request"
                )));
            }
        };
        let number = number_of(&field.value)?;
        *target = i32::try_from(number)
            .map_err(|_| illegal(format!("Numeric value ({number}) out of range of int")))?;
    }
    Ok(filter)
}

fn analyzers_of(object: &DedupObject<'_>) -> QuorixResult<BTreeMap<String, String>> {
    let mut out = BTreeMap::new();
    for field in object.iter() {
        let class = match &field.value {
            ArenaValue::Str(name) => {
                out.insert(field.key.to_owned(), (*name).to_owned());
                continue;
            }
            ArenaValue::Null => "null",
            ArenaValue::Bool(_) => "class java.lang.Boolean",
            ArenaValue::Number(n) if n.as_raw_str().contains(['.', 'e', 'E']) => {
                "class java.lang.Double"
            }
            ArenaValue::Number(n) if n.as_raw_str().parse::<i32>().is_ok() => {
                "class java.lang.Integer"
            }
            ArenaValue::Number(_) => "class java.lang.Long",
            ArenaValue::Array(_) => "class java.util.ArrayList",
            ArenaValue::Object(_) => "class java.util.HashMap",
        };
        return Err(parse_error(format!(
            "expecting the analyzer at [{}] to be a String, but found [{class}] instead",
            field.key
        )));
    }
    Ok(out)
}

impl TermVectorsRequest {
    /// Applies a request body, an item of `docs` or the `parameters` of a request for several
    /// documents.
    fn read_body(&mut self, body: &DedupObject<'_>) -> QuorixResult<()> {
        let both = || request_error("either [id] or [doc] can be specified, but not both!");
        let mut fields = Vec::new();
        for field in body.iter() {
            let value = &field.value;
            match field.key {
                "fields" => {
                    let ArenaValue::Array(names) = value else {
                        return Err(request_error("field [fields] must be an array"));
                    };
                    for name in names.iter() {
                        fields.push(text_of(name)?);
                    }
                }
                "offsets" => self.offsets = flag_of(value)?,
                "positions" => self.positions = flag_of(value)?,
                "payloads" => self.payloads = flag_of(value)?,
                "term_statistics" | "termStatistics" => self.term_statistics = flag_of(value)?,
                "field_statistics" | "fieldStatistics" => self.field_statistics = flag_of(value)?,
                "dfs" => {
                    return Err(illegal(
                        "distributed frequencies is not supported anymore for term vectors",
                    ));
                }
                "per_field_analyzer" | "perFieldAnalyzer" => {
                    if let ArenaValue::Object(object) = value {
                        self.per_field_analyzer = analyzers_of(object)?;
                    }
                }
                "filter" => {
                    let ArenaValue::Object(object) = value else {
                        return Err(request_error("field [filter] must be an object"));
                    };
                    self.filter = Some(filter_of(object)?);
                }
                "_index" => {
                    self.index = Some(crate::index_date_math::resolve_text(&text_of(value)?)?);
                }
                "_id" => {
                    if self.inline_doc.is_some() {
                        return Err(both());
                    }
                    self.id = Some(text_of(value)?);
                }
                "doc" => {
                    if self.id.is_some() {
                        return Err(both());
                    }
                    let mut json = Vec::new();
                    write_arena_value(&mut json, value);
                    self.inline_doc = Some(json);
                }
                "routing" => self.routing = Some(text_of(value)?),
                "version" => {
                    let version = number_of(value).map_err(|error| match error {
                        QuorixError::Parsing { reason, .. } if reason.starts_with("For input") => {
                            illegal(reason)
                        }
                        other => other,
                    })?;
                    self.version = known_version(version);
                }
                "version_type" => {
                    crate::doc_reads::check_version_type(Some(&text_of(value)?))?;
                }
                other => return Err(request_error(format_args!("unknown field [{other}]"))),
            }
        }
        if !fields.is_empty() {
            self.fields = Some(fields);
        }
        Ok(())
    }

    /// Applies the URL parameters, which win over the body.
    fn read_url(&mut self, params: &BTreeMap<String, String>) -> QuorixResult<()> {
        if let Some(names) = params.get("fields").filter(|names| !names.is_empty()) {
            let fields = self.fields.get_or_insert_default();
            for name in names.split(',') {
                let name: String = name.chars().filter(|c| !c.is_whitespace()).collect();
                if !fields.contains(&name) {
                    fields.push(name);
                }
            }
        }
        let flags = [
            ("offsets", &mut self.offsets),
            ("positions", &mut self.positions),
            ("payloads", &mut self.payloads),
            ("realtime", &mut self.realtime),
        ];
        let set = |name: &str, flag: &mut bool| -> QuorixResult<()> {
            match params.get(name).map(String::as_str) {
                None => {}
                Some("") => *flag = true,
                Some(text) => *flag = flag_of_text(text)?,
            }
            Ok(())
        };
        for (name, flag) in flags {
            set(name, flag)?;
        }
        for name in ["termStatistics", "term_statistics"] {
            set(name, &mut self.term_statistics)?;
        }
        for name in ["fieldStatistics", "field_statistics"] {
            set(name, &mut self.field_statistics)?;
        }
        self.routing = params.get("routing").cloned();
        if let Some(text) = params.get("version") {
            let version = text.parse().map_err(|_| {
                illegal(format!(
                    "Failed to parse long parameter [version] with value [{text}]"
                ))
            })?;
            self.version = known_version(version);
        }
        crate::doc_reads::check_version_type(params.get("version_type").map(String::as_str))
    }

    /// What is missing in the request.
    fn missing(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.index.is_none() {
            out.push("index is missing".to_owned());
        }
        if self.id.is_none() && self.inline_doc.is_none() {
            out.push("id or doc is missing".to_owned());
        }
        out
    }
}

/// The version a document has to have; -3 stands for any version.
fn known_version(version: i64) -> Option<i64> {
    (version != -3).then_some(version)
}

fn has_body(body: &[u8]) -> bool {
    !body.iter().all(u8::is_ascii_whitespace)
}

/// The documents of a `_mtermvectors` request.
fn read_multi(
    index: Option<&str>,
    params: &BTreeMap<String, String>,
    body: &[u8],
) -> QuorixResult<Vec<TermVectorsRequest>> {
    let mut template = TermVectorsRequest {
        index: index.map(str::to_owned),
        ..TermVectorsRequest::default()
    };
    template.read_url(params)?;
    let mut ids: Vec<String> = Vec::new();
    let mut add_id = |id: String| {
        if !ids.contains(&id) {
            ids.push(id);
        }
    };
    if let Some(list) = params.get("ids").filter(|list| !list.is_empty()) {
        list.split(',').for_each(|id| add_id(id.to_owned()));
    }
    let mut requests = Vec::new();
    if has_body(body) {
        let mut arena = DocArenaPool::new();
        let parsed = parse_document_dedup(body, &mut arena)?;
        for field in parsed.root.iter() {
            match (field.key, &field.value) {
                ("docs", ArenaValue::Array(items)) => {
                    for item in items.iter() {
                        let ArenaValue::Object(item) = item else {
                            return Err(illegal("docs array element should include an object"));
                        };
                        let mut request = template.clone();
                        request.read_body(item)?;
                        requests.push(request);
                    }
                }
                ("ids", ArenaValue::Array(items)) => {
                    for item in items.iter() {
                        let id = text_of(item)
                            .map_err(|_| illegal("ids array element should only contain ids"))?;
                        add_id(id);
                    }
                }
                ("parameters", ArenaValue::Object(object)) => template.read_body(object)?,
                (name, ArenaValue::Array(_)) => {
                    return Err(parse_error(format!(
                        "no parameter named [{name}] and type ARRAY"
                    )));
                }
                (name, ArenaValue::Object(_)) => {
                    return Err(parse_error(format!(
                        "no parameter named [{name}] and type OBJECT"
                    )));
                }
                (name, _) => {
                    return Err(parse_error(format!(
                        "_mtermvectors: Parameter [{name}] not supported"
                    )));
                }
            }
        }
    }
    requests.extend(ids.into_iter().map(|id| TermVectorsRequest {
        id: Some(id),
        ..template.clone()
    }));
    if requests.is_empty() {
        return Err(validation(&[
            "multi term vectors: no documents requested".to_owned()
        ]));
    }
    // Only the last incomplete document is named.
    let incomplete = requests.iter().enumerate().rev().find_map(|(i, request)| {
        let mut missing = request.missing();
        (!missing.is_empty()).then(|| {
            missing.push(format!("at multi term vectors for doc {i}"));
            missing
        })
    });
    match incomplete {
        Some(missing) => Err(validation(&missing)),
        None => Ok(requests),
    }
}

fn validation(errors: &[String]) -> QuorixError {
    let mut reason = String::from("Validation Failed: ");
    for (i, error) in errors.iter().enumerate() {
        reason.push_str(&format!("{}: {error};", i + 1));
    }
    QuorixError::ActionRequestValidation { reason }
}

pub(crate) async fn op_termvectors(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let index = required_param(ctx, "index")?;
    let mut request = TermVectorsRequest {
        index: Some(index.clone()),
        id: ctx.matched.param("id").map(str::to_owned),
        ..TermVectorsRequest::default()
    };
    if has_body(&ctx.effective_body) {
        let mut arena = DocArenaPool::new();
        request.read_body(&parse_document_dedup(&ctx.effective_body, &mut arena)?.root)?;
    }
    request.read_url(&ctx.query.extra)?;
    let missing = request.missing();
    if !missing.is_empty() {
        return Err(validation(&missing));
    }
    let eng = Arc::clone(engine);
    let sec = ctx.security_context.clone();
    let result = blocking(move || {
        // The gate has checked the index of the URL; the body may name another one.
        if let Some(named) = request.index.as_deref().filter(|named| **named != *index) {
            crate::access::check_expression(&eng, &sec, named, &["indices:data/read/tv"])?;
        }
        term_vectors(&eng, &request, &sec)
    })
    .await?;
    let mut out = Vec::with_capacity(256);
    write_result(&mut out, &result);
    Ok(ok_json(StatusCode::OK, out))
}

pub(crate) async fn op_mtermvectors(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let requests = read_multi(
        ctx.matched.param("index"),
        &ctx.query.extra,
        &ctx.effective_body,
    )?;
    let eng = Arc::clone(engine);
    let sec = ctx.security_context.clone();
    let results = blocking(move || {
        let mut list = Vec::with_capacity(requests.len());
        for (i, request) in requests.iter().enumerate() {
            let index = request.index.as_deref().unwrap_or_default();
            crate::access::check_expression(&eng, &sec, index, &["indices:data/read/mtv[shard]"])?;
            // A failure belongs to its document only.
            list.push(term_vectors(&eng, request, &sec).map_err(|error| {
                let id = request.id.clone().unwrap_or_else(|| i.to_string());
                (index.to_owned(), id, error)
            }));
        }
        Ok(list)
    })
    .await?;
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(b"{\"docs\":[");
    for (i, result) in results.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        match result {
            Ok(result) => write_result(&mut out, result),
            Err((index, id, error)) => {
                out.extend_from_slice(b"{\"_index\":");
                write_json_str(&mut out, index);
                out.extend_from_slice(b",\"_id\":");
                write_json_str(&mut out, id);
                out.extend_from_slice(b",\"error\":");
                out.extend_from_slice(&crate::doc_reads::item_error_json(
                    error,
                    index,
                    ctx.query.error_trace,
                    false,
                    true,
                ));
                out.push(b'}');
            }
        }
    }
    out.extend_from_slice(b"]}");
    Ok(ok_json(StatusCode::OK, out))
}

// ---------------------------------------------------------------------------------------------
// Answers
// ---------------------------------------------------------------------------------------------

fn write_number(out: &mut Vec<u8>, name: &str, value: u64) {
    if !out.ends_with(b"{") {
        out.push(b',');
    }
    write_key(out, name);
    write_u64(out, value);
}

fn write_result(out: &mut Vec<u8>, result: &TermVectorsResult) {
    out.extend_from_slice(b"{\"_index\":");
    write_json_str(out, &result.index);
    if let Some(id) = &result.id {
        out.extend_from_slice(b",\"_id\":");
        write_json_str(out, id);
    }
    out.extend_from_slice(b",\"_version\":");
    write_i64(out, i64::try_from(result.version).unwrap_or(i64::MAX));
    out.extend_from_slice(b",\"found\":");
    write_bool(out, result.found);
    write_number(out, "took", result.took_ms);
    if result.found {
        out.extend_from_slice(b",\"term_vectors\":{");
        for (i, vector) in result.term_vectors.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            write_vector(out, vector);
        }
        out.push(b'}');
    }
    out.push(b'}');
}

fn write_vector(out: &mut Vec<u8>, vector: &FieldTermVector) {
    write_key(out, &vector.field);
    out.push(b'{');
    if let Some(totals) = &vector.statistics {
        out.extend_from_slice(b"\"field_statistics\":{");
        write_number(out, "sum_doc_freq", totals.sum_doc_freq);
        write_number(out, "doc_count", totals.doc_count);
        write_number(out, "sum_ttf", totals.sum_total_term_freq);
        out.extend_from_slice(b"},");
    }
    out.extend_from_slice(b"\"terms\":{");
    for (i, term) in vector.terms.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(out, &term.term);
        out.push(b'{');
        if let Some((doc_freq, total)) = term.statistics {
            write_number(out, "doc_freq", doc_freq);
            write_number(out, "ttf", total);
        }
        write_number(out, "term_freq", term.term_freq);
        if let Some(tokens) = &term.tokens {
            out.extend_from_slice(b",\"tokens\":[");
            for (i, token) in tokens.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_token(out, token);
            }
            out.push(b']');
        }
        if let Some(score) = term.score {
            out.extend_from_slice(b",\"score\":");
            write_f32(out, score);
        }
        out.push(b'}');
    }
    out.extend_from_slice(b"}}");
}

fn write_token(out: &mut Vec<u8>, token: &TermVectorToken) {
    out.push(b'{');
    if let Some(position) = token.position {
        write_number(out, "position", position.into());
    }
    if let Some((start, end)) = token.offsets {
        write_number(out, "start_offset", start.into());
        write_number(out, "end_offset", end.into());
    }
    if let Some(payload) = &token.payload {
        if !out.ends_with(b"{") {
            out.push(b',');
        }
        out.extend_from_slice(b"\"payload\":");
        write_json_str(out, payload);
    }
    out.push(b'}');
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, at: i64) -> Tok {
        Tok {
            text: text.to_owned(),
            at,
            ..Tok::default()
        }
    }

    fn texts(tokens: &[Tok]) -> Vec<&str> {
        tokens.iter().map(|token| token.text.as_str()).collect()
    }

    #[test]
    fn shingles_fill_gaps_and_are_padded_only_when_asked() {
        let words = [word("a", 0), word("b", 1), word("d", 3)];
        assert_eq!(texts(&shingles(&words, 2, "_", false)), ["a b", "b _"]);
        assert_eq!(texts(&shingles(&words, 2, "", true)), ["a b", "b ", "d "]);
        assert_eq!(texts(&edges(&[word("éab", 0)], 1, 2)), ["é", "éa"]);
    }

    #[test]
    fn fields_come_in_the_order_of_opensearch() {
        let ordered = |names: &[&str]| -> String {
            let mut fields: Vec<_> = names
                .iter()
                .map(|name| FieldTermVector {
                    field: (*name).to_owned(),
                    statistics: None,
                    terms: Vec::new(),
                })
                .collect();
            hash_order(&mut fields);
            let names: Vec<_> = fields.into_iter().map(|field| field.field).collect();
            names.join(" ")
        };
        assert_eq!(ordered(&["k", "t"]), "t k");
        assert_eq!(ordered(&["st", "tv", "ty"]), "st ty tv");
        assert_eq!(ordered(&["k", "st", "t", "tv", "ty"]), "st tv k t ty");
        assert_eq!(
            ordered(&["k", "o.t", "t", "t.en", "t.raw", "tv", "zz", "zz.keyword"]),
            "zz tv o.t t t.en t.raw k zz.keyword"
        );
    }

    #[test]
    fn the_filter_keeps_the_best_terms() {
        let terms = [
            ("common", 1, 9),
            ("rare", 1, 1),
            ("twice", 2, 1),
            ("new", 5, 0),
        ];
        let best = |filter: TermFilter| {
            let mut kept: Vec<&str> = filter
                .best(&terms, 10)
                .expect("filter")
                .into_keys()
                .collect();
            kept.sort_unstable();
            kept
        };
        // A term that no document of the index has is never kept.
        assert_eq!(best(TermFilter::default()), ["common", "rare", "twice"]);
        assert_eq!(
            best(TermFilter {
                max_num_terms: 2,
                ..TermFilter::default()
            }),
            ["rare", "twice"]
        );
        assert_eq!(
            best(TermFilter {
                min_doc_freq: 2,
                ..TermFilter::default()
            }),
            ["common"]
        );
        assert_eq!(
            best(TermFilter {
                max_word_length: 5,
                max_term_freq: 1,
                ..TermFilter::default()
            }),
            ["rare"]
        );
    }

    #[test]
    fn several_documents_share_parameters_and_name_what_is_missing() {
        let none = BTreeMap::new();
        let read = |body: &str| read_multi(Some("i"), &none, body.as_bytes());
        let requests = read(
            r#"{"parameters": {"fields": ["t"], "offsets": false}, "ids": ["1", "2", "1"],
                "docs": [{"_id": "3", "fields": ["k"]}]}"#,
        )
        .expect("valid");
        let ids: Vec<_> = requests.iter().filter_map(|r| r.id.as_deref()).collect();
        assert_eq!(ids, ["3", "1", "2"]);
        assert_eq!(requests[0].fields, Some(vec!["k".to_owned()]));
        assert_eq!(requests[1].fields, Some(vec!["t".to_owned()]));
        assert!(requests.iter().all(|request| !request.offsets));

        for (body, reason) in [
            ("{}", "no documents requested"),
            (r#"{"docs": [{}]}"#, "id or doc is missing"),
            (r#"{"zz": []}"#, "no parameter named [zz] and type ARRAY"),
        ] {
            let error = read(body).expect_err(reason).to_string();
            assert!(error.contains(reason), "{body}: {error}");
        }
    }

    #[test]
    fn realtime_term_vectors_reads_unflushed_doc() {
        let engine = crate::new_engine().expect("engine");
        engine
            .create_index("a", br#"{"settings":{"refresh_interval":"-1"}}"#)
            .expect("create");
        engine
            .index_doc(
                "a",
                Some("n5"),
                br#"{"n":5}"#,
                &crate::engine::WriteOptions::default(),
            )
            .expect("index");
        let tv = term_vectors(
            &engine,
            &TermVectorsRequest {
                index: Some("a".to_owned()),
                id: Some("n5".to_owned()),
                realtime: true,
                ..TermVectorsRequest::default()
            },
            &SecurityContext::unrestricted(),
        )
        .expect("termvectors");
        assert!(tv.found);
    }
}
