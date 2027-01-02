//! Completion lookup with the semantics of the OpenSearch `completion` suggester.
//!
//! Every indexed input is a set of *paths*: one per context value on a field with contexts, one
//! on a plain field. A path is ordered by its score (`weight * boost`, see [`path_score`]) and
//! then by its analyzed input. The collector keeps one option per document, accumulates the
//! contexts of every path it saw for that document and stops at the first new document that
//! cannot enter a full queue, exactly like the shard-level collector of the original.

use std::cmp::Ordering;
use std::sync::Arc;

use hashbrown::{HashMap, HashSet};
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{
    CompletionContextDef, CompletionContextKind, NO_MORE_DOCS, SegmentReader,
    decode_completion_term, geohash_center,
};
use quorix_query::{AnalyzerRegistry, analyze_suggest_tokens, bounded_edit_distance};

use super::completion::{
    CompletionFuzzy, CompletionSuggestSpec, ContextQueryItem, ContextQueryValue, FUZZINESS_AUTO,
    resolve_context_item,
};

/// Separator between a context and the analyzed input inside a path.
const CONTEXT_SEPARATOR: u8 = 0x1D;
/// Label that stands for a separator between the tokens of an analyzed input.
const SEP_LABEL: u8 = 0x1F;
/// Upper bound of the inputs one lookup keeps in memory.
pub(super) const MAX_CANDIDATES: usize = 1_000_000;

/// Mapping facts of a completion field the lookup needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletionFieldInfo {
    /// Context mappings of the field, in mapping order.
    pub contexts: Vec<CompletionContextDef>,
    /// Analyzer applied to the indexed inputs.
    pub analyzer: String,
    /// Analyzer applied to the lookup text.
    pub search_analyzer: String,
    /// Whether the analyzed form keeps a separator between tokens.
    pub preserve_separators: bool,
    /// Whether position gaps (removed stop words) keep a separator.
    pub preserve_position_increments: bool,
}

/// What a field is, as seen by one index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompletionFieldLookup {
    /// The index has no mapping for the field.
    Unmapped,
    /// The field exists but is not a `completion` field.
    NotCompletion,
    /// A `completion` field.
    Completion(CompletionFieldInfo),
}

/// JSON value of the `contexts` object of a request, kept raw until the mapping is known.
#[derive(Debug, Clone, PartialEq)]
pub enum RawContext {
    /// `null`.
    Null,
    /// `true` / `false`.
    Bool(bool),
    /// An integer.
    Int(i64),
    /// A number that is not an integer.
    Float(f64),
    /// A string.
    Text(String),
    /// An array.
    Array(Vec<RawContext>),
    /// An object, keys in request order.
    Object(Vec<(String, RawContext)>),
}

/// One option of a lookup, before its `_id` and `_index` are resolved.
#[derive(Debug, Clone)]
pub struct LookupHit {
    /// Surface form of the input.
    pub text: String,
    /// Score of the option.
    pub score: f32,
    /// Segment of the document.
    pub segment: usize,
    /// Document ordinal inside the segment.
    pub doc: u32,
    /// `(context name, values)` in the order OpenSearch prints them.
    pub contexts: Vec<(String, Vec<String>)>,
}

/// How a lookup text is matched against the analyzed inputs.
pub(super) enum Matcher {
    Prefix {
        query: Vec<u8>,
    },
    Fuzzy {
        query: Vec<u8>,
        units: Vec<u32>,
        non_fuzzy: usize,
        min_length: usize,
        max_edits: usize,
        transpositions: bool,
        unicode_aware: bool,
    },
    Regex(regex::Regex),
}

impl Matcher {
    /// Length in bytes of the shortest prefix of `key` the query accepts, and the boost of it.
    pub(super) fn accept(&self, key: &[u8]) -> Option<(usize, f32)> {
        match self {
            Self::Prefix { query } => key.starts_with(query).then_some((query.len(), 0.0)),
            Self::Fuzzy {
                query,
                units,
                non_fuzzy,
                min_length,
                max_edits,
                transpositions,
                unicode_aware,
            } => {
                if units.len() <= *non_fuzzy || units.len() < *min_length {
                    return key
                        .starts_with(query)
                        .then(|| (query.len(), common_prefix(units, query, *unicode_aware)));
                }
                let (head_bytes, rest) = split_units(query, units, *non_fuzzy, *unicode_aware);
                if !key.starts_with(&query[..head_bytes]) {
                    return None;
                }
                let tail = &key[head_bytes..];
                let rest_chars: Vec<char> = rest.iter().map(|u| unit_char(*u)).collect();
                let tail_units = key_units(tail, *unicode_aware);
                let lo = rest.len().saturating_sub(*max_edits);
                let hi = (rest.len() + max_edits).min(tail_units.len());
                for len in lo..=hi {
                    let candidate: Vec<char> = tail_units[..len]
                        .iter()
                        .map(|(_, u)| unit_char(*u))
                        .collect();
                    if bounded_edit_distance(&rest_chars, &candidate, *max_edits, *transpositions)
                        .is_some()
                    {
                        let end = head_bytes + if len == 0 { 0 } else { tail_units[len - 1].0 };
                        return Some((end, common_prefix(units, &key[..end], *unicode_aware)));
                    }
                }
                None
            }
            Self::Regex(regex) => {
                let text = std::str::from_utf8(key).ok()?;
                let mut ends: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
                ends.push(text.len());
                // The stored key carries one extra trailing byte.
                let with_trailer = format!("{text}\u{0}");
                ends.into_iter()
                    .find(|&end| {
                        if end == text.len() {
                            regex.is_match(text) || regex.is_match(&with_trailer)
                        } else {
                            regex.is_match(&text[..end])
                        }
                    })
                    .map(|end| (end, 0.0))
            }
        }
    }
}

pub(super) fn unit_char(unit: u32) -> char {
    char::from_u32(unit).unwrap_or('\u{fffd}')
}

/// Number of leading units of `reference` equal to the first units of `path`
/// (Unicode scalar values when `unicode_aware` is `true`, raw bytes otherwise).
pub(super) fn common_prefix(reference: &[u32], path: &[u8], unicode_aware: bool) -> f32 {
    if unicode_aware && let Ok(text) = std::str::from_utf8(path) {
        return reference
            .iter()
            .zip(text.chars().map(u32::from))
            .take_while(|(r, p)| **r == *p)
            .count() as f32;
    }
    reference
        .iter()
        .zip(path)
        .take_while(|(r, p)| **r == u32::from(**p))
        .count() as f32
}

/// Units of a query (bytes, or code points when unicode aware).
fn query_units(query: &[u8], unicode_aware: bool) -> Vec<u32> {
    if unicode_aware {
        String::from_utf8_lossy(query)
            .chars()
            .map(u32::from)
            .collect()
    } else {
        query.iter().map(|b| u32::from(*b)).collect()
    }
}

/// Splits the query at `non_fuzzy` units into the byte length of the exact head and the rest.
pub(super) fn split_units(
    query: &[u8],
    units: &[u32],
    non_fuzzy: usize,
    unicode_aware: bool,
) -> (usize, Vec<u32>) {
    let head_bytes = if unicode_aware {
        units[..non_fuzzy]
            .iter()
            .map(|u| unit_char(*u).len_utf8())
            .sum()
    } else {
        non_fuzzy
    };
    debug_assert!(head_bytes <= query.len());
    (head_bytes, units[non_fuzzy..].to_vec())
}

/// Units of `bytes` with the byte offset at which each one ends.
pub(super) fn key_units(bytes: &[u8], unicode_aware: bool) -> Vec<(usize, u32)> {
    if unicode_aware {
        match std::str::from_utf8(bytes) {
            Ok(text) => text
                .char_indices()
                .map(|(i, c)| (i + c.len_utf8(), u32::from(c)))
                .collect(),
            Err(_) => bytes
                .iter()
                .enumerate()
                .map(|(i, b)| (i + 1, u32::from(*b)))
                .collect(),
        }
    } else {
        bytes
            .iter()
            .enumerate()
            .map(|(i, b)| (i + 1, u32::from(*b)))
            .collect()
    }
}

/// One context of the request: a typed value that matches exactly or as a prefix.
pub(super) struct QueryContext {
    pub(super) typed: Vec<u8>,
    pub(super) boost: f32,
    pub(super) exact: bool,
}

/// Request contexts, resolved against the mapping.
pub(super) struct ContextQuery {
    pub(super) contexts: Vec<QueryContext>,
    lengths: Vec<usize>,
}

impl ContextQuery {
    fn new(contexts: Vec<QueryContext>) -> Self {
        let mut lengths: Vec<usize> = contexts.iter().map(|c| c.typed.len()).collect();
        lengths.sort_unstable_by(|a, b| b.cmp(a));
        lengths.dedup();
        Self { contexts, lengths }
    }

    pub(super) fn has_prefix_clause(&self) -> bool {
        self.contexts.iter().any(|c| !c.exact)
    }

    pub(super) fn accepts(&self, typed: &[u8]) -> bool {
        self.contexts.iter().any(|c| {
            if c.exact {
                typed == c.typed.as_slice()
            } else {
                typed.starts_with(&c.typed)
            }
        })
    }

    /// Maximum boost any matching clause could assign to `(ctx_idx, ctx_val)` regardless of the
    /// analyzed key suffix.
    pub(super) fn max_boost_for_context(&self, ctx_idx: u8, ctx_val: &[u8]) -> f32 {
        let mut typed = Vec::with_capacity(1 + ctx_val.len());
        typed.push(ctx_idx);
        typed.extend_from_slice(ctx_val);
        let mut best = 0.0_f32;
        for c in &self.contexts {
            let matches = if c.exact {
                typed == c.typed
            } else {
                typed.starts_with(&c.typed) || c.typed.starts_with(&typed)
            };
            if matches && c.boost > best {
                best = c.boost;
            }
        }
        best
    }

    /// Maximum boost of any query context whose `(ctx_idx, value)` range overlaps
    /// `[(s_idx, s_val), (e_idx, e_val)]`, or `None` when no clause overlaps.
    pub(super) fn max_boost_in_range(
        &self,
        s_idx: u8,
        s_val: &[u8],
        e_idx: u8,
        e_val: &[u8],
    ) -> Option<f32> {
        let mut best: Option<f32> = None;
        for c in &self.contexts {
            let c_idx = c.typed[0];
            let c_val = &c.typed[1..];
            if c_idx < s_idx || c_idx > e_idx {
                continue;
            }
            let overlaps = if c.exact {
                (c_idx > s_idx || c_val >= s_val) && (c_idx < e_idx || c_val <= e_val)
            } else {
                let lo_ok = c_idx > s_idx || s_val <= c_val || s_val.starts_with(c_val);
                let hi_ok = c_idx < e_idx || e_val >= c_val;
                lo_ok && hi_ok
            };
            if overlaps {
                best = Some(best.map_or(c.boost, |b| b.max(c.boost)));
            }
        }
        best
    }

    /// Boost of the longest request context that is a byte prefix of `path`.
    pub(super) fn boost(&self, path: &[u8]) -> f32 {
        for &length in &self.lengths {
            if length > path.len() {
                continue;
            }
            if let Some(found) = self
                .contexts
                .iter()
                .rev()
                .find(|c| c.typed.len() == length && c.typed == path[..length])
            {
                return found.boost;
            }
        }
        0.0
    }
}

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

fn x_content(reason: &str) -> QuorixError {
    QuorixError::Parsing {
        reason: format!("{}{reason}", XCONTENT_PARSE_PREFIX),
        line: None,
        col: None,
        caused_by: None,
    }
}

/// Reason prefix that makes the HTTP layer report an `x_content_parse_exception`.
pub const XCONTENT_PARSE_PREFIX: &str = "__x_content_parse: ";

fn raw_as_text(value: &RawContext) -> Option<String> {
    match value {
        RawContext::Text(t) => Some(t.clone()),
        RawContext::Bool(b) => Some(b.to_string()),
        RawContext::Int(i) => Some(i.to_string()),
        RawContext::Float(f) => Some(f.to_string()),
        _ => None,
    }
}

fn raw_as_int(value: &RawContext) -> Option<i64> {
    match value {
        RawContext::Int(i) => Some(*i),
        RawContext::Text(t) => t.trim().parse().ok(),
        _ => None,
    }
}

fn raw_as_bool(value: &RawContext) -> Option<bool> {
    match value {
        RawContext::Bool(b) => Some(*b),
        RawContext::Text(t) if t == "true" => Some(true),
        RawContext::Text(t) if t == "false" => Some(false),
        _ => None,
    }
}

fn raw_as_f64(value: &RawContext) -> Option<f64> {
    match value {
        RawContext::Int(i) => Some(*i as f64),
        RawContext::Float(f) => Some(*f),
        RawContext::Text(t) => t.trim().parse().ok(),
        _ => None,
    }
}

fn category_item(value: &RawContext) -> QuorixResult<ContextQueryItem> {
    let item = |context: String, boost: i64, prefix: bool| ContextQueryItem {
        context: ContextQueryValue::Text(context),
        boost,
        prefix,
        precision: None,
        neighbours: Vec::new(),
    };
    match value {
        RawContext::Object(members) => {
            let failed = || x_content("category context must be a string, number or boolean");
            let mut context = None;
            let mut boost = 1;
            let mut prefix = false;
            for (key, member) in members {
                match key.as_str() {
                    "context" => context = Some(raw_as_text(member).ok_or_else(failed)?),
                    "boost" => {
                        boost = raw_as_int(member).filter(|b| *b > 0).ok_or_else(failed)?;
                    }
                    "prefix" => prefix = raw_as_bool(member).ok_or_else(failed)?,
                    _ => return Err(failed()),
                }
            }
            Ok(item(context.ok_or_else(failed)?, boost, prefix))
        }
        other => match raw_as_text(other) {
            Some(text) => Ok(item(text, 1, false)),
            None => Err(x_content(
                "category context must be an object, string, number or boolean",
            )),
        },
    }
}

fn geo_point_of(value: &RawContext) -> Option<(f64, f64)> {
    match value {
        RawContext::Text(text) => {
            quorix_index::parse_lat_lon(text).or_else(|| geohash_center(text))
        }
        RawContext::Object(members) => {
            let get = |name: &str| {
                members
                    .iter()
                    .find(|(k, _)| k == name)
                    .and_then(|(_, v)| raw_as_f64(v))
            };
            Some((get("lat")?, get("lon")?))
        }
        RawContext::Array(items) if items.len() == 2 => {
            Some((raw_as_f64(&items[1])?, raw_as_f64(&items[0])?))
        }
        _ => None,
    }
}

fn geo_item(value: &RawContext) -> QuorixResult<ContextQueryItem> {
    let not_valid = |text: &str| illegal(text.to_owned());
    match value {
        RawContext::Text(hash) => {
            if let Some(bad) = hash
                .chars()
                .find(|c| !"0123456789bcdefghjkmnpqrstuvwxyz".contains(*c))
            {
                return Err(not_valid(&format!(
                    "unsupported symbol [{bad}] in geohash [{hash}]"
                )));
            }
            Ok(ContextQueryItem {
                context: ContextQueryValue::Text(hash.clone()),
                boost: 1,
                prefix: false,
                precision: None,
                neighbours: Vec::new(),
            })
        }
        RawContext::Object(members) => {
            let failed = |field: &str| x_content(&format!("[geo] failed to parse field [{field}]"));
            let mut point = None;
            let mut boost = 1;
            let mut precision = None;
            let mut neighbours = Vec::new();
            let (mut lat, mut lon) = (None, None);
            for (key, member) in members {
                match key.as_str() {
                    "context" => {
                        point = Some(geo_point_of(member).ok_or_else(|| failed("context"))?)
                    }
                    "boost" => {
                        boost = raw_as_int(member)
                            .filter(|b| *b > 0)
                            .ok_or_else(|| failed("boost"))?;
                    }
                    "precision" => {
                        precision = Some(precision_of(member).ok_or_else(|| failed("precision"))?);
                    }
                    "neighbours" => {
                        let list: Vec<&RawContext> = match member {
                            RawContext::Array(items) => items.iter().collect(),
                            single => vec![single],
                        };
                        for entry in list {
                            neighbours
                                .push(precision_of(entry).ok_or_else(|| failed("neighbours"))?);
                        }
                    }
                    "lat" => lat = Some(raw_as_f64(member).ok_or_else(|| failed("lat"))?),
                    "lon" => lon = Some(raw_as_f64(member).ok_or_else(|| failed("lon"))?),
                    other => return Err(x_content(&format!("[geo] unknown field [{other}]"))),
                }
            }
            let point = point
                .or_else(|| lat.zip(lon))
                .ok_or_else(|| illegal("geoPoint must not be null"))?;
            Ok(ContextQueryItem {
                context: ContextQueryValue::Point {
                    lat: point.0,
                    lon: point.1,
                },
                boost,
                prefix: false,
                precision,
                neighbours,
            })
        }
        _ => Err(QuorixError::Parsing {
            reason: "geo context must be an object or string".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        }),
    }
}

fn precision_of(value: &RawContext) -> Option<u8> {
    let level = match value {
        RawContext::Text(text) => {
            if let Ok(level) = text.trim().parse::<i64>() {
                level
            } else {
                let meters = quorix_index::parse_distance_meters(text)?;
                i64::from(quorix_index::geohash_levels_for_meters(meters))
            }
        }
        other => raw_as_int(other)?,
    };
    u8::try_from(level).ok().filter(|l| (1..=12).contains(l))
}

/// Resolves the request contexts against the mapping.
fn resolve_query_contexts(
    spec: &CompletionSuggestSpec,
    defs: &[CompletionContextDef],
) -> QuorixResult<ContextQuery> {
    let mut resolved: Vec<QueryContext> = Vec::new();
    let mut add = |index: usize, def: &CompletionContextDef, item: &ContextQueryItem| {
        let mut values = Vec::new();
        resolve_context_item(def, item, &mut values)?;
        for (value, boost, prefix) in values {
            let mut typed = vec![index as u8];
            typed.extend_from_slice(value.as_bytes());
            let context = QueryContext {
                typed,
                boost,
                exact: !prefix,
            };
            match resolved.iter_mut().find(|c| c.typed == context.typed) {
                Some(existing) => *existing = context,
                None => resolved.push(context),
            }
        }
        Ok::<(), QuorixError>(())
    };
    let unknown = |name: &str| {
        let mut names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        names.sort_unstable();
        illegal(format!(
            "Unknown context name [{name}], must be one of [{}]",
            names.join(", ")
        ))
    };
    if let Some(RawContext::Object(members)) = &spec.raw_contexts {
        for (name, value) in members {
            let (index, def) = defs
                .iter()
                .enumerate()
                .find(|(_, d)| &d.name == name)
                .ok_or_else(|| unknown(name))?;
            let entries: Vec<&RawContext> = match value {
                RawContext::Array(items) => items.iter().collect(),
                single => vec![single],
            };
            for entry in entries {
                let item = match def.kind {
                    CompletionContextKind::Category => category_item(entry)?,
                    CompletionContextKind::Geo => geo_item(entry)?,
                };
                add(index, def, &item)?;
            }
        }
    } else {
        for (name, value) in &spec.contexts {
            let (index, def) = defs
                .iter()
                .enumerate()
                .find(|(_, d)| &d.name == name)
                .ok_or_else(|| unknown(name))?;
            if let super::completion::ContextFilterValue::Queries(items) = value {
                for item in items {
                    add(index, def, item)?;
                }
            }
        }
    }
    if resolved.is_empty() {
        return Err(illegal("Missing mandatory contexts in context query"));
    }
    Ok(ContextQuery::new(resolved))
}

/// Analyzed form of `text`: tokens joined by the separator label when separators are kept.
fn analyzed_key(
    analyzers: &AnalyzerRegistry,
    analyzer: &str,
    text: &str,
    preserve_separators: bool,
    preserve_position_increments: bool,
) -> QuorixResult<Vec<u8>> {
    let tokens = analyze_suggest_tokens(analyzers, analyzer, text)?;
    let mut out = Vec::with_capacity(text.len() + 4);
    for (i, token) in tokens.iter().enumerate() {
        if i > 0 && preserve_separators {
            out.push(SEP_LABEL);
        }
        if preserve_position_increments && preserve_separators && i > 0 && token.pos_inc > 1 {
            out.extend(std::iter::repeat_n(SEP_LABEL, (token.pos_inc - 1) as usize));
        }
        out.extend_from_slice(token.term.as_bytes());
    }
    Ok(out)
}

/// Every analyzed form of `text`: synonyms stacked on one position are alternatives.
fn analyzed_keys(
    analyzers: &AnalyzerRegistry,
    analyzer: &str,
    text: &str,
    preserve_separators: bool,
    preserve_position_increments: bool,
) -> QuorixResult<Vec<Vec<u8>>> {
    const MAX_FORMS: usize = 64;
    let tokens = analyze_suggest_tokens(analyzers, analyzer, text)?;
    let mut forms: Vec<Vec<u8>> = vec![Vec::new()];
    let mut first_slot = true;
    let mut slots: Vec<(u32, Vec<&str>)> = Vec::new();
    for token in &tokens {
        if token.pos_inc == 0 && !slots.is_empty() {
            if let Some(slot) = slots.last_mut() {
                slot.1.push(&token.term);
            }
        } else {
            slots.push((token.pos_inc, vec![&token.term]));
        }
    }
    for (pos_inc, terms) in &slots {
        let mut next = Vec::with_capacity(forms.len() * terms.len());
        for form in &forms {
            for term in terms {
                let mut key = form.clone();
                if !first_slot && preserve_separators {
                    key.push(SEP_LABEL);
                    if preserve_position_increments && *pos_inc > 1 {
                        key.extend(std::iter::repeat_n(SEP_LABEL, (*pos_inc - 1) as usize));
                    }
                }
                key.extend_from_slice(term.as_bytes());
                next.push(key);
            }
        }
        next.truncate(MAX_FORMS);
        forms = next;
        first_slot = false;
    }
    Ok(forms)
}

/// One indexed input that the query accepts.
struct Candidate {
    surface: String,
    key: Vec<u8>,
    weight: u32,
    contexts: Vec<(usize, String)>,
    segment: usize,
    doc: u32,
    accepted: usize,
    inner_boost: f32,
    /// Deleted documents stay in the index structure and shape the order of equal paths.
    live: bool,
}

/// A context (type, value) together with the accepted prefix of the input.
type PrefixId<'a> = (Option<(usize, &'a str)>, &'a [u8]);

/// A candidate seen through one of its contexts.
struct Path<'a> {
    candidate: &'a Candidate,
    context: Option<(usize, &'a str)>,
    order: Vec<u8>,
    score: f32,
    /// Position of the entry among those of its term, in the order Lucene stores them.
    rank: usize,
}

/// The order in which Lucene's suggest builder stores the entries of one term: it walks a
/// `java.util.PriorityQueue` (a binary min-heap on the inverted weight) in array order.
pub(super) fn heap_array_order(weights: &[u32]) -> Vec<usize> {
    let mut heap: Vec<usize> = Vec::with_capacity(weights.len());
    for entry in 0..weights.len() {
        let mut k = heap.len();
        heap.push(entry);
        while k > 0 {
            let parent = (k - 1) >> 1;
            // Entries with the larger weight sort first.
            if weights[entry] <= weights[heap[parent]] {
                break;
            }
            heap[k] = heap[parent];
            k = parent;
        }
        heap[k] = entry;
    }
    let mut rank = vec![0; weights.len()];
    for (position, &entry) in heap.iter().enumerate() {
        rank[entry] = position;
    }
    rank
}

/// `weight * boost`, where a zero on either side defers to the other one.
pub(super) fn path_score(weight: f32, boost: f32) -> f32 {
    if boost == 0.0 {
        weight
    } else if weight == 0.0 {
        boost
    } else {
        weight * boost
    }
}

fn utf16_cmp(a: &str, b: &str) -> Ordering {
    a.encode_utf16().cmp(b.encode_utf16())
}

/// Entry of the queue of the collector.
pub(super) struct Kept {
    pub(super) score: f32,
    pub(super) text: String,
    pub(super) segment: usize,
    pub(super) doc: u32,
}

impl Kept {
    /// Whether `self` ranks below `other`.
    pub(super) fn below(&self, other: &Self) -> bool {
        match self.score.partial_cmp(&other.score) {
            Some(Ordering::Equal) | None => match utf16_cmp(&self.text, &other.text) {
                Ordering::Equal => (self.segment, self.doc) > (other.segment, other.doc),
                ord => ord == Ordering::Greater,
            },
            Some(ord) => ord == Ordering::Less,
        }
    }

    pub(super) fn rank(&self, other: &Self) -> Ordering {
        if self.below(other) {
            Ordering::Greater
        } else if other.below(self) {
            Ordering::Less
        } else {
            Ordering::Equal
        }
    }
}

/// Iteration order of a Java `HashSet` / `HashMap` of strings that were inserted in `items`
/// order into a table of initial capacity `capacity`.
fn java_hash_order<'a>(items: &[&'a str], capacity: usize) -> Vec<&'a str> {
    fn spread(text: &str) -> usize {
        let mut hash: i32 = 0;
        for unit in text.encode_utf16() {
            hash = hash.wrapping_mul(31).wrapping_add(i32::from(unit));
        }
        let hash = hash as u32;
        (hash ^ (hash >> 16)) as usize
    }
    let mut cap = capacity.max(1).next_power_of_two();
    let mut buckets: Vec<Vec<&str>> = vec![Vec::new(); cap];
    let mut size = 0;
    for item in items {
        buckets[spread(item) & (cap - 1)].push(item);
        size += 1;
        if size > cap * 3 / 4 {
            let mut grown: Vec<Vec<&str>> = vec![Vec::new(); cap * 2];
            for bucket in &buckets {
                for entry in bucket {
                    grown[spread(entry) & (cap * 2 - 1)].push(entry);
                }
            }
            buckets = grown;
            cap *= 2;
        }
    }
    buckets.into_iter().flatten().collect()
}

/// Contexts of a document the way OpenSearch groups them: names in `HashMap` order, the values
/// of a name in `HashSet` order.
fn grouped_contexts(
    defs: &[CompletionContextDef],
    seen: &[(usize, String)],
) -> Vec<(String, Vec<String>)> {
    let names: Vec<&str> = {
        let mut order: Vec<&str> = Vec::new();
        for (index, _) in seen {
            let name = defs[*index].name.as_str();
            if !order.contains(&name) {
                order.push(name);
            }
        }
        java_hash_order(&order, seen.len())
    };
    names
        .into_iter()
        .map(|name| {
            let mut values: Vec<&str> = Vec::new();
            for (index, value) in seen {
                if defs[*index].name == name && !values.contains(&value.as_str()) {
                    values.push(value);
                }
            }
            let ordered = java_hash_order(&values, 16);
            (
                name.to_owned(),
                ordered.into_iter().map(str::to_owned).collect(),
            )
        })
        .collect()
}

/// Everything one lookup needs besides the segments.
pub struct CompletionLookupParams<'a> {
    /// Text of the `prefix` option.
    pub prefix: Option<&'a str>,
    /// Text of the `regex` option.
    pub regex: Option<&'a str>,
    /// Text of the `text` option (or the global text).
    pub text: Option<&'a str>,
}

fn build_matcher(
    params: &CompletionLookupParams<'_>,
    spec: &CompletionSuggestSpec,
    info: &CompletionFieldInfo,
    analyzers: &AnalyzerRegistry,
) -> QuorixResult<Option<Matcher>> {
    let key_of = |text: &str| {
        analyzed_key(
            analyzers,
            &info.search_analyzer,
            text,
            info.preserve_separators,
            info.preserve_position_increments,
        )
    };
    if let Some(text) = params.prefix.or_else(|| {
        if params.regex.is_none() {
            params.text
        } else {
            None
        }
    }) {
        if text.is_empty() {
            return Ok(None);
        }
        let query = key_of(text)?;
        if query.is_empty() {
            return Ok(None);
        }
        return Ok(Some(match &spec.fuzzy {
            Some(fuzzy) => fuzzy_matcher(query, fuzzy),
            None => Matcher::Prefix { query },
        }));
    }
    if let Some(pattern) = params.regex {
        if spec.fuzzy.is_some() {
            return Err(illegal("can not use 'fuzzy' options with 'regex"));
        }
        let compiled = regex::Regex::new(&format!("^(?:{pattern})$"))
            .map_err(|_| illegal("unexpected end-of-string"))?;
        return Ok(Some(Matcher::Regex(compiled)));
    }
    Err(illegal("'prefix/text' or 'regex' must be defined"))
}

fn fuzzy_matcher(query: Vec<u8>, fuzzy: &CompletionFuzzy) -> Matcher {
    let max_edits = if fuzzy.fuzziness == FUZZINESS_AUTO {
        1
    } else {
        fuzzy.fuzziness.min(2)
    };
    Matcher::Fuzzy {
        units: query_units(&query, fuzzy.unicode_aware),
        query,
        non_fuzzy: fuzzy.prefix_length,
        min_length: fuzzy.min_length,
        max_edits,
        transpositions: fuzzy.transpositions,
        unicode_aware: fuzzy.unicode_aware,
    }
}

/// Runs the lookup of one index and returns its options, best first.
///
/// Uses the hidden `<field>._index_completion` companion summary tree for segments that have it,
/// and falls back per segment to the exhaustive scan for older segments without a companion.
#[allow(clippy::too_many_arguments)]
pub fn lookup_index(
    spec: &CompletionSuggestSpec,
    info: &CompletionFieldInfo,
    params: &CompletionLookupParams<'_>,
    segments: &[Arc<dyn SegmentReader>],
    members: &[usize],
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
) -> QuorixResult<Vec<LookupHit>> {
    lookup_index_inner(spec, info, params, segments, members, analyzers, sec, true)
}

/// Runs the exhaustive term-dictionary lookup (analyzing every stored input per request).
///
/// Kept as the fallback for segments without a companion field and as the reference oracle for
/// parity tests.
#[allow(clippy::too_many_arguments)]
pub fn lookup_index_exhaustive(
    spec: &CompletionSuggestSpec,
    info: &CompletionFieldInfo,
    params: &CompletionLookupParams<'_>,
    segments: &[Arc<dyn SegmentReader>],
    members: &[usize],
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
) -> QuorixResult<Vec<LookupHit>> {
    lookup_index_inner(spec, info, params, segments, members, analyzers, sec, false)
}

#[allow(clippy::too_many_arguments)]
fn lookup_index_inner(
    spec: &CompletionSuggestSpec,
    info: &CompletionFieldInfo,
    params: &CompletionLookupParams<'_>,
    segments: &[Arc<dyn SegmentReader>],
    members: &[usize],
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
    use_companion: bool,
) -> QuorixResult<Vec<LookupHit>> {
    if !sec.can_access_field_unmasked(&spec.field) {
        return Err(QuorixError::Forbidden {
            reason: format!(
                "FLS/masking denied access to completion field [{}]",
                spec.field
            ),
        });
    }
    let has_contexts = !info.contexts.is_empty();
    if !has_contexts && (spec.raw_contexts.is_some() || !spec.contexts.is_empty()) {
        return Err(illegal(format!(
            "suggester [{}] doesn't expect any context",
            spec.field
        )));
    }
    let context_query = if has_contexts {
        Some(resolve_query_contexts(spec, &info.contexts)?)
    } else {
        None
    };
    let Some(matcher) = build_matcher(params, spec, info, analyzers)? else {
        return Ok(Vec::new());
    };

    // Without an explicit `shard_size` a shard collects at least five.
    let num = spec.shard_size.unwrap_or(spec.size.max(5)).max(1);
    let mut collector = super::completion_fast::CollectorState {
        num,
        skip_duplicates: spec.skip_duplicates,
        queue: Vec::with_capacity(num + 1),
        pending: Vec::new(),
        seen_docs: HashMap::new(),
        total_candidates: 0,
    };

    // Every segment is a leaf of the collector: a leaf stops at the first document that cannot
    // enter the full queue, the next leaf starts again.
    for &segment in members {
        let seg = &segments[segment];
        if use_companion
            && let Some((comp_dict, comp_postings)) = seg.completion_companion(&spec.field, sec)
        {
            super::completion_fast::lookup_segment_companion(
                segment,
                &comp_dict,
                &comp_postings,
                spec,
                context_query.as_ref(),
                &matcher,
                &mut collector,
            )?;
            continue;
        }
        let leaf = collect_exhaustive_segment(
            segment,
            seg.as_ref(),
            spec,
            info,
            &matcher,
            analyzers,
            sec,
            &mut collector.total_candidates,
        )?;
        collect_leaf_candidates(&leaf, context_query.as_ref(), &mut collector);
    }

    let ranked: Vec<Kept> = if spec.skip_duplicates {
        collector.pending.sort_by(Kept::rank);
        let mut seen: HashSet<String> = HashSet::new();
        collector
            .pending
            .into_iter()
            .filter(|kept| seen.insert(kept.text.clone()))
            .take(num)
            .collect()
    } else {
        collector.queue.sort_by(Kept::rank);
        collector.queue
    };
    Ok(ranked
        .into_iter()
        .take(spec.size)
        .map(|kept| {
            let seen = collector
                .seen_docs
                .get(&(kept.segment, kept.doc))
                .map_or(&[][..], Vec::as_slice);
            LookupHit {
                contexts: grouped_contexts(&info.contexts, seen),
                text: kept.text,
                score: kept.score,
                segment: kept.segment,
                doc: kept.doc,
            }
        })
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn collect_exhaustive_segment(
    segment: usize,
    seg: &dyn SegmentReader,
    spec: &CompletionSuggestSpec,
    info: &CompletionFieldInfo,
    matcher: &Matcher,
    analyzers: &AnalyzerRegistry,
    sec: &SecurityContext,
    total_candidates: &mut usize,
) -> QuorixResult<Vec<Candidate>> {
    let mut candidates = Vec::new();
    let Some(field_id) = seg.field_id_by_name(&spec.field, sec) else {
        return Ok(candidates);
    };
    let (Some(dict), Some(postings)) = (seg.term_dict(field_id, sec), seg.postings(field_id, sec))
    else {
        return Ok(candidates);
    };
    let lives = seg.effective_live_docs(sec);
    let mut iter = dict.iter_all();
    while let Some((term_bytes, meta)) = iter.next_ref()? {
        let Ok(term) = std::str::from_utf8(term_bytes) else {
            continue;
        };
        let decoded = decode_completion_term(term);
        let mut chosen = None;
        for key in analyzed_keys(
            analyzers,
            &info.analyzer,
            decoded.input,
            info.preserve_separators,
            info.preserve_position_increments,
        )? {
            if key.is_empty() {
                continue;
            }
            if let Some(found) = matcher.accept(&key) {
                chosen = Some((key, found));
                break;
            }
        }
        let Some((key, (accepted, inner_boost))) = chosen else {
            continue;
        };
        let contexts: Vec<(usize, String)> = decoded
            .contexts
            .iter()
            .filter_map(|(name, value)| {
                info.contexts
                    .iter()
                    .position(|d| d.name == *name)
                    .map(|i| (i, (*value).to_owned()))
            })
            .collect();
        let mut cursor =
            postings
                .open_cursor_from_term_meta(&meta)
                .map_err(|e| QuorixError::Internal {
                    reason: format!(
                        "failed to open completion postings for [{}]: {e}",
                        spec.field
                    ),
                    caused_by: None,
                })?;
        loop {
            let doc = cursor.next_doc();
            if doc == NO_MORE_DOCS {
                break;
            }
            let live = lives.is_live(doc);
            if *total_candidates >= MAX_CANDIDATES {
                return Err(illegal(format!(
                    "completion on [{}] matches more than [{MAX_CANDIDATES}] inputs, use a longer prefix",
                    spec.field
                )));
            }
            *total_candidates += 1;
            candidates.push(Candidate {
                surface: decoded.input.to_owned(),
                key: key.clone(),
                weight: decoded.weight,
                contexts: contexts.clone(),
                segment,
                doc,
                accepted,
                inner_boost,
                live,
            });
        }
    }
    Ok(candidates)
}

fn collect_leaf_candidates(
    leaf: &[Candidate],
    context_query: Option<&ContextQuery>,
    collector: &mut super::completion_fast::CollectorState,
) {
    let mut paths = leaf_paths(leaf, context_query);
    paths.0.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.order.cmp(&b.order))
            .then_with(|| a.rank.cmp(&b.rank))
            .then_with(|| a.candidate.doc.cmp(&b.candidate.doc))
    });
    let top_n = collector.num.saturating_mul(paths.1.max(1));
    let mut seen_surfaces: HashSet<&str> = HashSet::new();
    let mut accepted = 0;
    for path in &paths.0 {
        if accepted >= top_n {
            break;
        }
        let surface = path.candidate.surface.as_str();
        if collector.skip_duplicates && !seen_surfaces.insert(surface) {
            continue;
        }
        accepted += 1;
        let doc = (path.candidate.segment, path.candidate.doc);
        let is_new = !collector.seen_docs.contains_key(&doc);
        let contexts = collector.seen_docs.entry(doc).or_default();
        if let Some((index, value)) = path.context {
            contexts.push((index, value.to_owned()));
        }
        if !is_new {
            continue;
        }
        let kept = Kept {
            score: path.score,
            text: surface.to_owned(),
            segment: doc.0,
            doc: doc.1,
        };
        if collector.queue.len() < collector.num {
            collector.queue.push(kept);
            continue;
        }
        let worst = collector
            .queue
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.rank(b.1))
            .map_or(0, |(i, _)| i);
        if kept.below(&collector.queue[worst]) {
            break;
        }
        collector.queue[worst] = kept;
    }
    if collector.skip_duplicates {
        collector.pending.append(&mut collector.queue);
    }
}

/// The paths of the candidates of one segment, and the number of distinct accepted prefixes.
fn leaf_paths<'a>(
    leaf: &'a [Candidate],
    context_query: Option<&ContextQuery>,
) -> (Vec<Path<'a>>, usize) {
    let mut paths: Vec<Path<'a>> = Vec::new();
    let mut prefix_ids: HashSet<PrefixId<'a>> = HashSet::new();
    for candidate in leaf {
        let inner = &candidate.key[..candidate.accepted];
        let weight = candidate.weight as f32;
        match context_query {
            None => {
                prefix_ids.insert((None, inner));
                paths.push(Path {
                    candidate,
                    context: None,
                    order: candidate.key.clone(),
                    score: path_score(weight, candidate.inner_boost),
                    rank: 0,
                });
            }
            Some(query) => {
                for (index, value) in &candidate.contexts {
                    let mut typed = Vec::with_capacity(value.len() + 1);
                    typed.push(*index as u8);
                    typed.extend_from_slice(value.as_bytes());
                    if !query.accepts(&typed) {
                        continue;
                    }
                    let mut order = typed;
                    order.push(CONTEXT_SEPARATOR);
                    let boost_path: Vec<u8> =
                        order.iter().copied().chain(inner.iter().copied()).collect();
                    let boost = query.boost(&boost_path) + candidate.inner_boost;
                    order.extend_from_slice(&candidate.key);
                    prefix_ids.insert((Some((*index, value.as_str())), inner));
                    paths.push(Path {
                        candidate,
                        context: Some((*index, value.as_str())),
                        order,
                        score: path_score(weight, boost),
                        rank: 0,
                    });
                }
            }
        }
    }
    let ranks = {
        let mut terms: HashMap<&[u8], Vec<usize>> = HashMap::new();
        for (index, path) in paths.iter().enumerate() {
            terms.entry(path.order.as_slice()).or_default().push(index);
        }
        let mut ranks = vec![0; paths.len()];
        for members in terms.values_mut() {
            if members.len() < 2 {
                continue;
            }
            members.sort_by_key(|&i| {
                (
                    paths[i].candidate.doc,
                    std::cmp::Reverse(paths[i].candidate.weight),
                )
            });
            let weights: Vec<u32> = members.iter().map(|&i| paths[i].candidate.weight).collect();
            for (&i, rank) in members.iter().zip(heap_array_order(&weights)) {
                ranks[i] = rank;
            }
        }
        ranks
    };
    for (path, rank) in paths.iter_mut().zip(ranks) {
        path.rank = rank;
    }
    paths.retain(|path| path.candidate.live);
    (paths, prefix_ids.len())
}

/// Merges the sorted options of several indices like the coordinating node does.
pub fn merge_lookups(
    lists: Vec<Vec<LookupHit>>,
    size: usize,
    skip_duplicates: bool,
) -> Vec<(usize, LookupHit)> {
    let mut heads: Vec<std::vec::IntoIter<LookupHit>> =
        lists.into_iter().map(Vec::into_iter).collect();
    let mut current: Vec<Option<LookupHit>> = heads.iter_mut().map(Iterator::next).collect();
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    loop {
        let mut best: Option<usize> = None;
        for (i, hit) in current.iter().enumerate() {
            let Some(hit) = hit else { continue };
            let better = best.is_none_or(|b| {
                let other = current[b].as_ref().expect("best head exists");
                compare_heads(hit, other) == Ordering::Less
            });
            if better {
                best = Some(i);
            }
        }
        let Some(index) = best else { break };
        let hit = current[index].take().expect("best head exists");
        current[index] = heads[index].next();
        if skip_duplicates && !seen.insert(hit.text.clone()) {
            continue;
        }
        out.push((index, hit));
        if out.len() >= size {
            break;
        }
    }
    out
}

/// Order of two heads: higher score, then the smaller text in bytes (ties keep the earlier list).
fn compare_heads(a: &LookupHit, b: &LookupHit) -> Ordering {
    b.score
        .partial_cmp(&a.score)
        .unwrap_or(Ordering::Equal)
        .then_with(|| a.text.as_bytes().cmp(b.text.as_bytes()))
}

/// `_id` of the documents behind `hits`, looked up once per segment.
pub fn resolve_ids(
    hits: &[(usize, LookupHit)],
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
) -> HashMap<(usize, u32), String> {
    let mut wanted: HashMap<usize, HashSet<u32>> = HashMap::new();
    for (_, hit) in hits {
        wanted.entry(hit.segment).or_default().insert(hit.doc);
    }
    let mut found: HashMap<(usize, u32), String> = HashMap::new();
    for (segment, docs) in &wanted {
        let Some(seg) = segments.get(*segment) else {
            continue;
        };
        let mut left = docs.len();
        for (id, entry) in seg.id_primary_index(sec).iter().filter_map(Result::ok) {
            if docs.contains(&entry.doc_id) {
                found.insert((*segment, entry.doc_id), id.to_owned());
                left -= 1;
                if left == 0 {
                    break;
                }
            }
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_uses_weight_alone_without_a_boost() {
        assert_eq!(path_score(5.0, 0.0), 5.0);
        assert_eq!(path_score(0.0, 3.0), 3.0);
        assert_eq!(path_score(5.0, 3.0), 15.0);
    }

    #[test]
    fn hash_order_follows_java_buckets() {
        assert_eq!(java_hash_order(&["c", "a", "b"], 16), vec!["a", "b", "c"]);
    }

    /// Orders that OpenSearch 3.10.1 returned with `size` 5 for one input in separate documents:
    /// the heap decides which of the equal weights enter the queue, the document id orders them.
    #[test]
    fn equal_weights_follow_the_heap_array_of_lucene() {
        let order = |weights: &[u32]| {
            let rank = heap_array_order(weights);
            let mut docs: Vec<usize> = (0..weights.len()).collect();
            docs.sort_by_key(|&d| (std::cmp::Reverse(weights[d]), rank[d]));
            docs.truncate(5);
            docs.sort_by_key(|&d| (std::cmp::Reverse(weights[d]), d));
            docs
        };
        assert_eq!(order(&[5, 1, 1, 0, 5]), vec![0, 4, 1, 2, 3]);
        assert_eq!(order(&[3, 3, 5, 5, 5]), vec![2, 3, 4, 0, 1]);
        assert_eq!(order(&[3, 3, 1, 1, 2, 2, 0, 0]), vec![0, 1, 4, 5, 3]);
        assert_eq!(
            order(&[2, 2, 1, 0, 2, 1, 0, 2, 2, 1, 1, 2]),
            vec![0, 1, 4, 7, 11]
        );
    }

    #[test]
    fn utf16_order_differs_from_byte_order_for_astral_text() {
        assert_eq!(utf16_cmp("\u{1F600}", "\u{FF5E}"), Ordering::Less);
    }
}
