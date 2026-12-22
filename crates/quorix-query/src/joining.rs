//! joining queries & relations:
//! `nested`, `has_child`, `has_parent`, `parent_id`, join-relation routing validation, and
//! `inner_hits` extraction with streaming `_source` projection.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).
//! All segment accesses flow through [`SegmentReader`] with `&SecurityContext` so tombstones,
//! DLS, and FLS are enforced fail-closed at the storage boundary for both parent and child docs.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{BoxFuture, QuorixError, QuorixResult, SecurityContext, SegmentUlid};
use quorix_index::{
    ColumnKind, NO_MORE_DOCS, ScopedDocValues, ScopedIdIndex, SegmentReader, TermMeta,
};
use quorix_vector::{FilteredSearchParams, RadialConstraint};
use roaring::RoaringBitmap;
use sonic_rs::{
    Read,
    parser::{Parser, Reference},
    reader::Reader as _,
};

use crate::batch::{MICRO_BATCH_DOCS, ScoreBuffer, SelectionMask};
use crate::bm25::Bm25Params;
use crate::dsl::{
    HasChildQuery, HasParentQuery, InnerHitSort, InnerHitSortOrder, InnerHitSourceFilter,
    InnerHitsSpec, NestedQuery, NestedScoreMode, ParentIdQuery, Query,
};
use crate::exec::{QueryExecOptions, QueryExecutionStats, SearchHit};

/// Separator between child relation name and parent document id in OpenSearch join field values.
pub const JOIN_RELATION_SEPARATOR: char = '#';

/// Maximum nesting depth accepted when projecting inner-hit `_source` JSON.
const MAX_SOURCE_DEPTH: usize = 128;

// ============================================================================
// Join relation mapping / routing validation helper
// ============================================================================

/// Parsed value of an OpenSearch `join` mapping field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinFieldValue<'a> {
    /// Parent document joining on `relation` (`"question"`).`
    Parent {
        /// Parent relation name.
        relation: &'a str,
    },
    /// Child document joining on `relation` to `parent_id` (`"answer#1"`).
    Child {
        /// Child relation name.
        relation: &'a str,
        /// Parent document `_id` (also the mandatory `_routing` value).
        parent_id: &'a str,
    },
}

impl<'a> JoinFieldValue<'a> {
    /// Returns the relation name (`parent` or `child`).
    #[must_use]
    pub const fn relation(&self) -> &'a str {
        match self {
            Self::Parent { relation } | Self::Child { relation, .. } => relation,
        }
    }

    /// Returns the parent document id for child values.
    #[must_use]
    pub const fn parent_id(&self) -> Option<&'a str> {
        match self {
            Self::Child { parent_id, .. } => Some(parent_id),
            Self::Parent { .. } => None,
        }
    }

    /// Returns `true` for child documents.
    #[must_use]
    pub const fn is_child(&self) -> bool {
        matches!(self, Self::Child { .. })
    }
}

/// Parses an OpenSearch join field value (`"parent"` or `"child#parent_id"`).
///
/// Returns `None` if the value is empty or the child parent id is empty.
#[must_use]
pub fn parse_join_field_value(value: &str) -> Option<JoinFieldValue<'_>> {
    if value.is_empty() {
        return None;
    }
    if let Some((relation, parent_id)) = value.split_once(JOIN_RELATION_SEPARATOR) {
        if relation.is_empty() || parent_id.is_empty() {
            return None;
        }
        Some(JoinFieldValue::Child {
            relation,
            parent_id,
        })
    } else {
        Some(JoinFieldValue::Parent { relation: value })
    }
}

/// Validated `join` field relation tree (`parent -> [children]`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct JoinRelationMap {
    relations: BTreeMap<String, Vec<String>>,
}

impl JoinRelationMap {
    /// Creates and validates a relation map from `parent -> children` entries.
    pub fn new(relations: BTreeMap<String, Vec<String>>) -> QuorixResult<Self> {
        let map = Self { relations };
        map.validate()?;
        Ok(map)
    }

    /// Parses the OpenSearch `relations` JSON object (e.g.
    /// `{"question": ["answer", "comment"], "comment": "reply"}`) using zero-DOM streaming SAX.
    ///
    /// Accepts either a bare `relations` object or an outer object containing a `"relations"` key.
    pub fn from_json(input: &str) -> QuorixResult<Self> {
        let relations = parse_relations_json(input.as_bytes())?;
        Self::new(relations)
    }

    /// Returns the raw `parent -> children` relation map.
    #[must_use]
    pub const fn relations(&self) -> &BTreeMap<String, Vec<String>> {
        &self.relations
    }

    /// Returns `true` if `name` is configured as a parent relation.
    #[must_use]
    pub fn is_parent(&self, name: &str) -> bool {
        self.relations.contains_key(name)
    }

    /// Returns `true` if `name` is configured as a child relation of any parent.
    #[must_use]
    pub fn is_child(&self, name: &str) -> bool {
        self.relations
            .values()
            .any(|children| children.iter().any(|c| c == name))
    }

    /// Returns the parent relation owning `child`, if any.
    #[must_use]
    pub fn parent_of(&self, child: &str) -> Option<&str> {
        self.relations.iter().find_map(|(parent, children)| {
            children
                .iter()
                .any(|c| c == child)
                .then_some(parent.as_str())
        })
    }

    /// Returns the configured child relations for `parent` (empty slice if unknown).
    #[must_use]
    pub fn children_of(&self, parent: &str) -> &[String] {
        self.relations.get(parent).map_or(&[], Vec::as_slice)
    }

    /// Validates relation tree invariants:
    /// - relation names are non-empty and unique,
    /// - a relation cannot be both a parent and a child (or appear under multiple parents),
    /// - no duplicate child names.
    pub fn validate(&self) -> QuorixResult<()> {
        let mut seen_children: HashMap<&str, &str> = HashMap::new();
        for (parent, children) in &self.relations {
            if parent.is_empty() {
                return Err(QuorixError::IllegalArgument {
                    reason: "join relation parent name must not be empty".to_owned(),
                });
            }
            if children.iter().any(|c| c == parent) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("join relation [{parent}] cannot be its own child"),
                });
            }
            for child in children {
                if child.is_empty() {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "join relation child name under parent [{parent}] must not be empty"
                        ),
                    });
                }
                if self.relations.contains_key(child) {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "join relation [{child}] cannot be both a parent and a child"
                        ),
                    });
                }
                if let Some(prev_parent) = seen_children.insert(child.as_str(), parent.as_str())
                    && prev_parent != parent
                {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "join relation child [{child}] cannot belong to multiple parents [{prev_parent}] and [{parent}]"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Validates a document's join field value and mandatory `_routing` co-location.
    ///
    /// - The relation name must exist in this map (when the map is non-empty).
    /// - Child documents (`child#parent_id`) **must** supply `_routing == Some(parent_id)`.
    /// - Parent documents accept omitted routing (defaults to document id); explicit routing
    ///   must equal the parent document id.
    pub fn validate_document<'a>(
        &self,
        doc_id: &str,
        join_value: &'a str,
        routing: Option<&str>,
    ) -> QuorixResult<JoinFieldValue<'a>> {
        let parsed =
            parse_join_field_value(join_value).ok_or_else(|| QuorixError::IllegalArgument {
                reason: format!("invalid join field value [{join_value}]"),
            })?;
        if !self.relations.is_empty() {
            match parsed {
                JoinFieldValue::Parent { relation } => {
                    if !self.is_parent(relation) {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("join relation [{relation}] is not a parent relation"),
                        });
                    }
                }
                JoinFieldValue::Child { relation, .. } => {
                    if !self.is_child(relation) {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!("join relation [{relation}] is not a child relation"),
                        });
                    }
                }
            }
        }
        validate_routing_co_location(doc_id, parsed, routing)?;
        Ok(parsed)
    }
}

/// Validates mandatory `_routing` co-location invariants for a parsed join value.
///
/// Child documents require `_routing == parent_id`; parent document routing (when supplied)
/// must match the parent document id.
pub fn validate_routing_co_location(
    doc_id: &str,
    parsed: JoinFieldValue<'_>,
    routing: Option<&str>,
) -> QuorixResult<()> {
    match parsed {
        JoinFieldValue::Child {
            relation,
            parent_id,
        } => {
            let Some(routing_value) = routing else {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "routing is required for join child relation [{relation}] and must match parent id [{parent_id}]"
                    ),
                });
            };
            if routing_value != parent_id {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "routing [{routing_value}] for join child relation [{relation}] must match parent id [{parent_id}]"
                    ),
                });
            }
            Ok(())
        }
        JoinFieldValue::Parent { relation } => {
            if let Some(routing_value) = routing
                && routing_value != doc_id
            {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "routing [{routing_value}] for join parent relation [{relation}] must match parent document id [{doc_id}]"
                    ),
                });
            }
            Ok(())
        }
    }
}

/// Convenience free function validating `join_value` + `routing` against `relations`.
pub fn validate_join_document<'a>(
    relations: &JoinRelationMap,
    doc_id: &str,
    join_value: &'a str,
    routing: Option<&str>,
) -> QuorixResult<JoinFieldValue<'a>> {
    relations.validate_document(doc_id, join_value, routing)
}

struct RelationsJsonParser<'a> {
    input: &'a [u8],
    parser: Parser<Read<'a>>,
    buf: Vec<u8>,
}

impl<'a> RelationsJsonParser<'a> {
    fn err(&self, reason: impl Into<String>) -> QuorixError {
        QuorixError::Parsing {
            reason: reason.into(),
            line: None,
            col: None,
            caused_by: None,
        }
    }

    fn skip_ws(&mut self) -> Option<u8> {
        self.parser.skip_space()
    }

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

    fn expect(&mut self, expected: u8, what: &str) -> QuorixResult<()> {
        match self.skip_ws() {
            Some(b) if b == expected => Ok(()),
            Some(_) => Err(self.err(format!("expected {what}"))),
            None => Err(self.err(format!("unexpected EOF expecting {what}"))),
        }
    }

    fn read_string(&mut self) -> QuorixResult<String> {
        self.expect(b'"', "JSON string")?;
        self.buf.clear();
        let input = self.input;
        match self.parser.parse_str(&mut self.buf) {
            Ok(Reference::Borrowed(s)) => Ok(s.to_owned()),
            Ok(Reference::Copied(s)) => Ok(s.to_owned()),
            Err(e) => Err(self.err(format!(
                "invalid JSON string: {e} (input {} bytes)",
                input.len()
            ))),
        }
    }

    fn parse_string_array(&mut self) -> QuorixResult<Vec<String>> {
        self.expect(b'[', "`[`")?;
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
                _ => return Err(self.err("expected string or `]` in relations array")),
            }
            first = false;
            out.push(self.read_string()?);
        }
    }

    fn parse_string_or_array(&mut self) -> QuorixResult<Vec<String>> {
        match self.peek_ws() {
            Some(b'"') => Ok(vec![self.read_string()?]),
            Some(b'[') => self.parse_string_array(),
            _ => Err(self.err("expected string or array of strings for join relation")),
        }
    }

    fn parse_relations_object(&mut self) -> QuorixResult<BTreeMap<String, Vec<String>>> {
        self.expect(b'{', "`{`")?;
        let mut out = BTreeMap::new();
        let mut first = true;
        loop {
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                    return Ok(out);
                }
                Some(b',') if !first => {
                    self.parser.read.eat(1);
                }
                Some(b'"') if first => {}
                _ => return Err(self.err("expected parent relation name or `}`")),
            }
            first = false;
            let parent = self.read_string()?;
            self.expect(b':', "`:`")?;
            let children = self.parse_string_or_array()?;
            out.insert(parent, children);
        }
    }

    fn parse_root(&mut self) -> QuorixResult<BTreeMap<String, Vec<String>>> {
        self.expect(b'{', "`{`")?;
        if self.peek_ws() == Some(b'}') {
            self.parser.read.eat(1);
            return Ok(BTreeMap::new());
        }
        // Accept either `{"relations": {...}}` or a bare relations map.
        // Peek key without consuming by reading it and then checking value kind.
        let key = self.read_string()?;
        self.expect(b':', "`:`")?;
        if key == "relations" && self.peek_ws() == Some(b'{') {
            let map = self.parse_relations_object()?;
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                }
                _ => return Err(self.err("expected `}` after relations object")),
            }
            return Ok(map);
        }
        let first_key = key;
        let first_children = self.parse_string_or_array()?;
        let mut out = BTreeMap::new();
        out.insert(first_key, first_children);
        loop {
            match self.peek_ws() {
                Some(b'}') => {
                    self.parser.read.eat(1);
                    break;
                }
                Some(b',') => {
                    self.parser.read.eat(1);
                }
                _ => return Err(self.err("expected `,` or `}` in relations object")),
            }
            let parent = self.read_string()?;
            self.expect(b':', "`:`")?;
            let children = self.parse_string_or_array()?;
            out.insert(parent, children);
        }
        Ok(out)
    }
}

fn parse_relations_json(input: &[u8]) -> QuorixResult<BTreeMap<String, Vec<String>>> {
    let mut parser = RelationsJsonParser {
        input,
        parser: Parser::new(Read::from(input)),
        buf: Vec::with_capacity(64),
    };
    if let Err(err) = parser.parser.read.check_utf8_final() {
        return Err(QuorixError::Parsing {
            reason: format!("invalid UTF-8 in join relations JSON: {err}"),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    let map = parser.parse_root()?;
    if parser.skip_ws().is_some() {
        return Err(parser.err("trailing characters after join relations JSON"));
    }
    Ok(map)
}

// ============================================================================
// Segment join / block-join state helpers
// ============================================================================

/// Per-segment join field values for live, DLS-permitted documents.
struct SegmentJoinState {
    join_field: Option<String>,
    values: HashMap<u32, String>,
}

fn resolve_join_field(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> Option<(String, quorix_common::FieldId)> {
    let mut names = segment.scoped_field_names(sec);
    names.sort();
    for name in &names {
        if let Some(fid) = segment.field_id_by_name(name, sec)
            && let Some(info) = segment.field_info(fid, sec)
            && info.field_type == "join"
        {
            return Some((name.clone(), fid));
        }
    }
    for candidate in ["_join", "join_field", "my_join_field", "join"] {
        if let Some(fid) = segment.field_id_by_name(candidate, sec) {
            return Some((candidate.to_owned(), fid));
        }
    }
    None
}

fn load_join_state(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> QuorixResult<SegmentJoinState> {
    let Some((name, fid)) = resolve_join_field(segment, sec) else {
        return Ok(SegmentJoinState {
            join_field: None,
            values: HashMap::new(),
        });
    };
    let live = segment.effective_live_docs(sec);
    let max_doc = live.max_doc();
    let mut values = HashMap::new();

    if let Some(dv) = segment.doc_values(fid, sec)
        && dv.raw_column_kind() == ColumnKind::SortedKeyword
    {
        let mut doc = 0_u32;
        while doc < max_doc {
            if live.is_live(doc) {
                let terms = dv
                    .doc_terms(doc)
                    .map_err(|e| QuorixError::IllegalArgument {
                        reason: format!("failed to read join field doc values: {e}"),
                    })?;
                if let Some(first) = terms.into_iter().next()
                    && let Ok(text) = String::from_utf8(first)
                    && !text.is_empty()
                {
                    values.insert(doc, text);
                }
            }
            let Some(next) = doc.checked_add(1) else {
                break;
            };
            doc = next;
        }
        return Ok(SegmentJoinState {
            join_field: Some(name),
            values,
        });
    }

    // Fallback: decode keyword terms from the inverted index postings.
    if let (Some(dict), Some(postings)) = (segment.term_dict(fid, sec), segment.postings(fid, sec))
    {
        let mut iter = dict.iter_all();
        while let Some((term, meta)) = iter.next_ref()? {
            let Ok(text) = std::str::from_utf8(term) else {
                continue;
            };
            let text = text.to_owned();
            let mut cursor = postings.open_cursor_from_term_meta(&meta).map_err(|e| {
                QuorixError::IllegalArgument {
                    reason: format!("failed to open join term cursor: {e}"),
                }
            })?;
            loop {
                let doc = cursor.next_doc();
                if doc == NO_MORE_DOCS {
                    break;
                }
                if live.is_live(doc) {
                    values.entry(doc).or_insert_with(|| text.clone());
                }
            }
        }
    }

    Ok(SegmentJoinState {
        join_field: Some(name),
        values,
    })
}

fn id_lookup(segment: &dyn SegmentReader, sec: &SecurityContext, id: &str) -> Option<u32> {
    let idx: ScopedIdIndex<'_> = segment.id_primary_index(sec);
    idx.lookup(id).map(|entry| entry.doc_id)
}

fn owning_parent_doc(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    join_state: &SegmentJoinState,
    doc_id: u32,
) -> Option<u32> {
    let live = segment.effective_live_docs(sec);
    if let Some(bj) = segment.block_join(sec)
        && let Some(pb) = bj.parent_bitset(0)
        && let Some(parent) = pb.next_set_bit(doc_id)
        && parent != doc_id
    {
        return live.is_live(parent).then_some(parent);
    }
    let value = join_state.values.get(&doc_id)?;
    let JoinFieldValue::Child { parent_id, .. } = parse_join_field_value(value)? else {
        return None;
    };
    let parent = id_lookup(segment, sec, parent_id)?;
    (parent != doc_id && live.is_live(parent)).then_some(parent)
}

fn aggregate_child_scores(mode: NestedScoreMode, children: &[(u32, f32)]) -> f32 {
    if children.is_empty() {
        return 0.0;
    }
    match mode {
        NestedScoreMode::None => 0.0,
        NestedScoreMode::Sum => children.iter().map(|(_, s)| *s).sum(),
        NestedScoreMode::Avg => {
            let sum: f32 = children.iter().map(|(_, s)| *s).sum();
            sum / children.len() as f32
        }
        NestedScoreMode::Min => children
            .iter()
            .map(|(_, s)| *s)
            .fold(f32::INFINITY, f32::min),
        NestedScoreMode::Max => children
            .iter()
            .map(|(_, s)| *s)
            .fold(f32::NEG_INFINITY, f32::max),
    }
}

fn eval_inner_query(
    segment: &dyn SegmentReader,
    query: &Query,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    stats: Option<&mut QueryExecutionStats>,
) -> QuorixResult<Vec<(u32, f32)>> {
    let res = crate::exec::execute_query_on_segment(
        query,
        segment,
        sec,
        analyzers,
        QueryExecOptions {
            bm25,
            enable_cbo: true,
        },
    )?;
    if let Some(stats) = stats {
        stats.visited_postings = stats
            .visited_postings
            .saturating_add(res.stats.visited_postings);
        stats.windows_evaluated = stats
            .windows_evaluated
            .saturating_add(res.stats.windows_evaluated);
        stats.bkd_cells_visited = stats
            .bkd_cells_visited
            .saturating_add(res.stats.bkd_cells_visited);
        stats.positions_decoded_docs = stats
            .positions_decoded_docs
            .saturating_add(res.stats.positions_decoded_docs);
    }
    Ok(res.hits.into_iter().map(|h| (h.doc_id, h.score)).collect())
}

type ParentChildGroups = Vec<(u32, Vec<(u32, f32)>)>;

fn nested_level_for_path(path: &str) -> usize {
    path.split('.').count().saturating_sub(1)
}

fn eval_nested_query_scores(
    q: &NestedQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    climb_to_root: bool,
    stats: Option<&mut QueryExecutionStats>,
) -> QuorixResult<Vec<(u32, f32)>> {
    let groups = nested_match_groups_mode(q, segment, sec, analyzers, bm25, climb_to_root, stats)?;
    let mut out: Vec<(u32, f32)> = groups
        .into_iter()
        .map(|(parent, children)| {
            let score = aggregate_child_scores(q.score_mode, &children) * q.boost;
            (parent, score)
        })
        .collect();
    out.sort_by_key(|(doc, _)| *doc);
    Ok(out)
}

fn eval_inner_query_contextual(
    query: &Query,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    stats: Option<&mut QueryExecutionStats>,
) -> QuorixResult<Vec<(u32, f32)>> {
    match query {
        Query::Nested(q) => {
            eval_nested_query_scores(q, segment, sec, analyzers, bm25, false, stats)
        }
        Query::ConstantScore(cs) => {
            let inner =
                eval_inner_query_contextual(&cs.filter, segment, sec, analyzers, bm25, stats)?;
            Ok(inner.into_iter().map(|(doc, _)| (doc, cs.boost)).collect())
        }
        Query::Bool(b) => {
            let required_should = b.effective_minimum_should_match();
            if required_should > b.should.len() {
                return Ok(Vec::new());
            }
            let mut stats = stats;
            let eval_clause = |clause: &Query, stats: &mut Option<&mut QueryExecutionStats>| {
                let s = stats.as_deref_mut();
                eval_inner_query_contextual(clause, segment, sec, analyzers, bm25, s)
            };
            let mut scores: HashMap<u32, f32> = HashMap::new();
            let mut alive: HashSet<u32> = HashSet::new();
            let mut initialized = false;
            // filter clauses
            for clause in &b.filter {
                let res = eval_clause(clause, &mut stats)?;
                let set: HashSet<u32> = res.into_iter().map(|(d, _)| d).collect();
                if !initialized {
                    alive = set;
                    initialized = true;
                } else {
                    alive.retain(|d| set.contains(d));
                }
            }
            // must clauses
            for clause in &b.must {
                let res = eval_clause(clause, &mut stats)?;
                let map: HashMap<u32, f32> = res.into_iter().collect();
                if !initialized {
                    alive = map.keys().copied().collect();
                    initialized = true;
                } else {
                    alive.retain(|d| map.contains_key(d));
                }
                for (doc, score) in map {
                    if alive.contains(&doc) {
                        *scores.entry(doc).or_insert(0.0) += score;
                    }
                }
            }
            if !initialized {
                let live = segment.effective_live_docs(sec);
                let mut doc = 0u32;
                while doc < live.max_doc() {
                    if live.is_live(doc) {
                        alive.insert(doc);
                    }
                    let Some(next) = doc.checked_add(1) else {
                        break;
                    };
                    doc = next;
                }
            }
            // must_not clauses
            for clause in &b.must_not {
                let res = eval_clause(clause, &mut stats)?;
                for (doc, _) in res {
                    alive.remove(&doc);
                }
            }
            // should clauses
            if !b.should.is_empty() {
                let mut counts: HashMap<u32, usize> = HashMap::new();
                for clause in &b.should {
                    let res = eval_clause(clause, &mut stats)?;
                    for (doc, score) in res {
                        *counts.entry(doc).or_insert(0) += 1;
                        *scores.entry(doc).or_insert(0.0) += score;
                    }
                }
                alive.retain(|d| counts.get(d).copied().unwrap_or(0) >= required_should);
            }
            let mut out: Vec<(u32, f32)> = alive
                .into_iter()
                .map(|doc| {
                    let score = scores.get(&doc).copied().unwrap_or(0.0) * b.boost;
                    (doc, score)
                })
                .collect();
            out.sort_by_key(|(doc, _)| *doc);
            Ok(out)
        }
        _ => eval_inner_query(segment, query, sec, analyzers, bm25, stats),
    }
}

fn nested_match_groups_mode(
    q: &NestedQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    climb_to_root: bool,
    stats: Option<&mut QueryExecutionStats>,
) -> QuorixResult<ParentChildGroups> {
    let Some(bj) = segment.block_join(sec) else {
        if q.ignore_unmapped {
            return Ok(Vec::new());
        }
        return Err(QuorixError::IllegalArgument {
            reason: format!("failed to find nested object under path [{}]", q.path),
        });
    };
    let depth = nested_level_for_path(&q.path);
    if depth >= bj.level_count() {
        if q.ignore_unmapped {
            return Ok(Vec::new());
        }
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "failed to find nested object under path [{}] (available levels={})",
                q.path,
                bj.level_count()
            ),
        });
    }
    let Some(parent_bits) = bj.parent_bitset(depth) else {
        return Ok(Vec::new());
    };
    let live = bj.effective_live_docs();
    if let Query::Knn(knn) = &*q.query {
        let Some(field_id) = segment.field_id_by_name(&knn.field, sec) else {
            return Ok(Vec::new());
        };
        let Some(scoped_vec) = segment.vector_index(field_id, sec) else {
            return Ok(Vec::new());
        };
        let target_parent_bits = if climb_to_root && depth > 0 {
            let Some(root_bits) = bj.parent_bitset(0) else {
                return Ok(Vec::new());
            };
            root_bits
        } else {
            parent_bits
        };
        let filter_bitmap = if let Some(filter_q) = knn.filter.as_deref() {
            let matched =
                eval_inner_query_contextual(filter_q, segment, sec, analyzers, bm25, stats)?;
            let mut bm = RoaringBitmap::new();
            for (doc_id, _) in matched {
                bm.insert(doc_id);
            }
            Some(bm)
        } else {
            None
        };
        let inner_hits_per_parent = if let Some(spec) = &q.inner_hits {
            spec.from.saturating_add(spec.size).max(1)
        } else if matches!(
            q.score_mode,
            NestedScoreMode::Avg | NestedScoreMode::Sum | NestedScoreMode::Min
        ) {
            64
        } else {
            1
        };
        let radial = knn
            .min_score
            .map(RadialConstraint::MinScore)
            .or_else(|| knn.max_distance.map(RadialConstraint::MaxDistance));
        let mut params = match (knn.k, radial) {
            (Some(k), Some(r)) => FilteredSearchParams::new(k).with_radial(r),
            (Some(k), None) => FilteredSearchParams::new(k),
            (None, Some(r)) => FilteredSearchParams::radial_only(r),
            (None, None) => FilteredSearchParams::new(0),
        };
        if let Some(ef) = knn.ef_search {
            params = params.with_ef_search(ef);
        }
        params = params.with_oversample_factor(knn.oversample_factor.unwrap_or(1.0));
        let (hits, _vstats) = scoped_vec.search_parent_diversified(
            &knn.vector,
            target_parent_bits,
            filter_bitmap.as_ref(),
            &params,
            inner_hits_per_parent,
        )?;
        let groups: ParentChildGroups = hits
            .into_iter()
            .map(|hit| {
                let children = hit
                    .matched_children
                    .into_iter()
                    .map(|(_, child_doc, score)| (child_doc, score * knn.boost))
                    .collect();
                (hit.parent_doc_id, children)
            })
            .collect();
        return Ok(groups);
    }
    let inner = eval_inner_query_contextual(&q.query, segment, sec, analyzers, bm25, stats)?;
    let root_bits = if climb_to_root {
        bj.parent_bitset(0)
    } else {
        None
    };
    let mut groups: BTreeMap<u32, Vec<(u32, f32)>> = BTreeMap::new();
    for (child_doc, score) in inner {
        if !live.is_live(child_doc) {
            continue;
        }
        let Some(mut parent_doc) = parent_bits.next_set_bit(child_doc) else {
            continue;
        };
        if parent_doc == child_doc || !live.is_live(parent_doc) {
            continue;
        }
        if climb_to_root && depth > 0 {
            let Some(root_bits) = &root_bits else {
                continue;
            };
            let Some(root) = root_bits.next_set_bit(parent_doc) else {
                continue;
            };
            if !live.is_live(root) {
                continue;
            }
            parent_doc = root;
        }
        groups
            .entry(parent_doc)
            .or_default()
            .push((child_doc, score));
    }
    for children in groups.values_mut() {
        children.sort_by_key(|(doc, _)| *doc);
    }
    Ok(groups.into_iter().collect())
}

fn nested_match_groups(
    q: &NestedQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    stats: Option<&mut QueryExecutionStats>,
) -> QuorixResult<ParentChildGroups> {
    nested_match_groups_mode(q, segment, sec, analyzers, bm25, true, stats)
}

/// Returns `parent -> [(child_doc, child_score)]` for a `has_child` query after applying
/// relation filtering and `min_children` / `max_children`.
fn has_child_match_groups(
    q: &HasChildQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    stats: Option<&mut QueryExecutionStats>,
) -> QuorixResult<ParentChildGroups> {
    let join_state = load_join_state(segment, sec)?;
    let bj = segment.block_join(sec);
    let has_join_field = join_state.join_field.is_some();
    if !has_join_field && bj.is_none() {
        if q.ignore_unmapped {
            return Ok(Vec::new());
        }
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "failed to find join child type [{}]: no join field or block-join metadata",
                q.type_name
            ),
        });
    }
    let live = segment.effective_live_docs(sec);
    let inner = eval_inner_query(segment, &q.query, sec, analyzers, bm25, stats)?;
    let mut groups: BTreeMap<u32, Vec<(u32, f32)>> = BTreeMap::new();

    if has_join_field {
        for (child_doc, score) in inner {
            if !live.is_live(child_doc) {
                continue;
            }
            let Some(raw) = join_state.values.get(&child_doc) else {
                continue;
            };
            let Some(JoinFieldValue::Child {
                relation,
                parent_id,
            }) = parse_join_field_value(raw)
            else {
                continue;
            };
            if relation != q.type_name {
                continue;
            }
            let parent_doc = if let Some(seg_bj) = &bj
                && let Some(pb) = seg_bj.parent_bitset(0)
                && let Some(p) = pb.next_set_bit(child_doc)
                && p != child_doc
            {
                p
            } else if let Some(p) = id_lookup(segment, sec, parent_id) {
                p
            } else {
                continue;
            };
            if parent_doc == child_doc || !live.is_live(parent_doc) {
                continue;
            }
            groups
                .entry(parent_doc)
                .or_default()
                .push((child_doc, score));
        }
    } else if let Some(seg_bj) = &bj
        && let Some(pb) = seg_bj.parent_bitset(0)
    {
        for (child_doc, score) in inner {
            if !live.is_live(child_doc) {
                continue;
            }
            let Some(parent_doc) = pb.next_set_bit(child_doc) else {
                continue;
            };
            if parent_doc == child_doc || !live.is_live(parent_doc) {
                continue;
            }
            groups
                .entry(parent_doc)
                .or_default()
                .push((child_doc, score));
        }
    }

    let min_children = q.min_children as usize;
    let max_children = q.max_children.map(|v| v as usize);
    let mut out = Vec::with_capacity(groups.len());
    for (parent, mut children) in groups {
        children.sort_by_key(|(doc, _)| *doc);
        if children.len() < min_children {
            continue;
        }
        if let Some(max) = max_children
            && children.len() > max
        {
            continue;
        }
        out.push((parent, children));
    }
    Ok(out)
}

/// Returns `(child_doc, parent_doc, parent_score)` for a `has_parent` query.
fn has_parent_matches(
    q: &HasParentQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    stats: Option<&mut QueryExecutionStats>,
) -> QuorixResult<Vec<(u32, u32, f32)>> {
    let join_state = load_join_state(segment, sec)?;
    let bj = segment.block_join(sec);
    let has_join_field = join_state.join_field.is_some();
    if !has_join_field && bj.is_none() {
        if q.ignore_unmapped {
            return Ok(Vec::new());
        }
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "failed to find join parent type [{}]: no join field or block-join metadata",
                q.parent_type
            ),
        });
    }
    let live = segment.effective_live_docs(sec);
    let inner = eval_inner_query(segment, &q.query, sec, analyzers, bm25, stats)?;

    // 1. Identify matching parents.
    let mut matched_parents: HashMap<u32, f32> = HashMap::new();
    if has_join_field {
        for (doc, score) in inner {
            if !live.is_live(doc) {
                continue;
            }
            let Some(raw) = join_state.values.get(&doc) else {
                continue;
            };
            if let Some(JoinFieldValue::Parent { relation }) = parse_join_field_value(raw)
                && relation == q.parent_type
            {
                matched_parents.insert(doc, score);
            }
        }
    } else if let Some(seg_bj) = &bj
        && let Some(pb) = seg_bj.parent_bitset(0)
    {
        for (doc, score) in inner {
            if pb.is_parent(doc) && live.is_live(doc) {
                matched_parents.insert(doc, score);
            }
        }
    }
    if matched_parents.is_empty() {
        return Ok(Vec::new());
    }

    // 2. Map matching parents to their visible children.
    let mut out = Vec::new();
    if has_join_field {
        for (&child_doc, raw) in &join_state.values {
            if !live.is_live(child_doc) {
                continue;
            }
            let Some(JoinFieldValue::Child { parent_id, .. }) = parse_join_field_value(raw) else {
                continue;
            };
            let parent_doc = if let Some(seg_bj) = &bj
                && let Some(pb) = seg_bj.parent_bitset(0)
                && let Some(p) = pb.next_set_bit(child_doc)
                && p != child_doc
            {
                p
            } else if let Some(p) = id_lookup(segment, sec, parent_id) {
                p
            } else {
                continue;
            };
            if let Some(&parent_score) = matched_parents.get(&parent_doc) {
                out.push((child_doc, parent_doc, parent_score));
            }
        }
    } else if let Some(seg_bj) = &bj
        && let Some(pb) = seg_bj.parent_bitset(0)
    {
        let mut doc = 0_u32;
        while doc < live.max_doc() {
            if live.is_live(doc)
                && let Some(parent_doc) = pb.next_set_bit(doc)
                && parent_doc != doc
                && let Some(&parent_score) = matched_parents.get(&parent_doc)
            {
                out.push((doc, parent_doc, parent_score));
            }
            let Some(next) = doc.checked_add(1) else {
                break;
            };
            doc = next;
        }
    }
    out.sort_by_key(|(child, _, _)| *child);
    Ok(out)
}

/// Returns matching `(child_doc, score)` pairs for a `parent_id` query.
fn parent_id_matches(
    q: &ParentIdQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> QuorixResult<Vec<(u32, f32)>> {
    let join_state = load_join_state(segment, sec)?;
    let bj = segment.block_join(sec);
    let live = segment.effective_live_docs(sec);
    let has_join_field = join_state.join_field.is_some();
    if !has_join_field && bj.is_none() {
        if q.ignore_unmapped {
            return Ok(Vec::new());
        }
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "failed to find join type [{}]: no join field or block-join metadata",
                q.type_name
            ),
        });
    }
    let mut out = Vec::new();
    if has_join_field {
        for (&doc, raw) in &join_state.values {
            if !live.is_live(doc) {
                continue;
            }
            let Some(parsed) = parse_join_field_value(raw) else {
                continue;
            };
            if let JoinFieldValue::Child {
                relation,
                parent_id,
            } = parsed
                && parent_id == q.id
                && (q.type_name.is_empty() || relation == q.type_name)
            {
                out.push((doc, q.boost));
            }
        }
        // If no child relation matched `type`, fall back to treating `type` as a parent relation:
        // locate parent by `_id` and select its children.
        if out.is_empty()
            && let Some(parent_doc) = id_lookup(segment, sec, &q.id)
            && live.is_live(parent_doc)
        {
            let mut doc = 0_u32;
            while doc < live.max_doc() {
                if live.is_live(doc)
                    && doc != parent_doc
                    && owning_parent_doc(segment, sec, &join_state, doc) == Some(parent_doc)
                {
                    out.push((doc, q.boost));
                }
                let Some(next) = doc.checked_add(1) else {
                    break;
                };
                doc = next;
            }
        }
    } else if let Some(seg_bj) = &bj {
        let Some(parent_doc) = id_lookup(segment, sec, &q.id) else {
            return Ok(Vec::new());
        };
        if !live.is_live(parent_doc) {
            return Ok(Vec::new());
        }
        let Some(pb) = seg_bj.parent_bitset(0) else {
            return Ok(Vec::new());
        };
        if let Some(range) = pb.children_range(parent_doc) {
            for doc in range {
                if live.is_live(doc) {
                    out.push((doc, q.boost));
                }
            }
        }
    }
    out.sort_by_key(|(doc, _)| *doc);
    out.dedup_by_key(|(doc, _)| *doc);
    Ok(out)
}

// ============================================================================
// Window evaluators called from `exec.rs`
// ============================================================================

/// Evaluates a `nested` query in the `[base_doc, base_doc + 1024)` window.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_nested_window(
    q: &NestedQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    let groups = nested_match_groups(q, segment, sec, analyzers, bm25, Some(stats))?;
    let win_end = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);
    for (parent_doc, children) in groups {
        if parent_doc < base_doc || parent_doc >= win_end {
            continue;
        }
        let rel = (parent_doc - base_doc) as usize;
        if !active_mask.is_set(rel) {
            continue;
        }
        out_mask.set(rel);
        if needs_score {
            let agg = aggregate_child_scores(q.score_mode, &children);
            out_scores.0[rel] += agg * q.boost;
        }
    }
    Ok(())
}

/// Evaluates a `has_child` query in the `[base_doc, base_doc + 1024)` window.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_has_child_window(
    q: &HasChildQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    let groups = has_child_match_groups(q, segment, sec, analyzers, bm25, Some(stats))?;
    let win_end = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);
    for (parent_doc, children) in groups {
        if parent_doc < base_doc || parent_doc >= win_end {
            continue;
        }
        let rel = (parent_doc - base_doc) as usize;
        if !active_mask.is_set(rel) {
            continue;
        }
        out_mask.set(rel);
        if needs_score {
            let agg = aggregate_child_scores(q.score_mode, &children);
            out_scores.0[rel] += agg * q.boost;
        }
    }
    Ok(())
}

/// Evaluates a `has_parent` query in the `[base_doc, base_doc + 1024)` window.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_has_parent_window(
    q: &HasParentQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
    stats: &mut QueryExecutionStats,
) -> QuorixResult<()> {
    let matches = has_parent_matches(q, segment, sec, analyzers, bm25, Some(stats))?;
    let win_end = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);
    for (child_doc, _parent_doc, parent_score) in matches {
        if child_doc < base_doc || child_doc >= win_end {
            continue;
        }
        let rel = (child_doc - base_doc) as usize;
        if !active_mask.is_set(rel) {
            continue;
        }
        out_mask.set(rel);
        if needs_score {
            let score = if q.score { parent_score } else { 1.0 };
            out_scores.0[rel] += score * q.boost;
        }
    }
    Ok(())
}

/// Evaluates a `parent_id` query in the `[base_doc, base_doc + 1024)` window.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_parent_id_window(
    q: &ParentIdQuery,
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    active_mask: &SelectionMask,
    needs_score: bool,
    out_mask: &mut SelectionMask,
    out_scores: &mut ScoreBuffer,
) -> QuorixResult<()> {
    let matches = parent_id_matches(q, segment, sec)?;
    let win_end = base_doc.saturating_add(MICRO_BATCH_DOCS as u32);
    for (child_doc, score) in matches {
        if child_doc < base_doc || child_doc >= win_end {
            continue;
        }
        let rel = (child_doc - base_doc) as usize;
        if !active_mask.is_set(rel) {
            continue;
        }
        out_mask.set(rel);
        if needs_score {
            out_scores.0[rel] += score;
        }
    }
    Ok(())
}

// ============================================================================
// `inner_hits` results & streaming `_source` projection
// ============================================================================

/// Single inner hit returned inside a joining query parent hit.
#[derive(Debug, Clone, PartialEq)]
pub struct InnerHit {
    /// Segment ordinal within the shard's segment slice.
    pub segment_index: usize,
    /// Segment identifier.
    pub segment_ulid: SegmentUlid,
    /// Segment-local child/parent document ID.
    pub doc_id: u32,
    /// Relevance score of the inner document.
    pub score: f32,
    /// Projected `_source` JSON bytes (already filtered by `inner_hits._source`).
    pub source: Option<Vec<u8>>,
    /// Position of a nested inner document among the nested documents of its parent.
    pub nested_offset: Option<u32>,
}

/// Result of an `inner_hits` group attached to a parent search hit.
#[derive(Debug, Clone, PartialEq)]
pub struct InnerHitsResult {
    /// Inner-hits group name.
    pub name: String,
    /// Total number of matching inner documents before `from`/`size` slicing.
    pub total: u64,
    /// Sliced, sorted inner hits.
    pub hits: Vec<InnerHit>,
}

/// Returns `true` if any joining query node in `query` contains `inner_hits`.
#[must_use]
pub fn query_has_inner_hits(query: &Query) -> bool {
    match query {
        Query::Nested(q) => q.inner_hits.is_some() || query_has_inner_hits(&q.query),
        Query::HasChild(q) => q.inner_hits.is_some() || query_has_inner_hits(&q.query),
        Query::HasParent(q) => q.inner_hits.is_some() || query_has_inner_hits(&q.query),
        Query::Bool(b) => b
            .must
            .iter()
            .chain(&b.filter)
            .chain(&b.should)
            .chain(&b.must_not)
            .any(query_has_inner_hits),
        Query::ConstantScore(c) => query_has_inner_hits(&c.filter),
        Query::Boosting(b) => {
            query_has_inner_hits(&b.positive) || query_has_inner_hits(&b.negative)
        }
        Query::DisMax(d) => d.queries.iter().any(query_has_inner_hits),
        Query::FunctionScore(f) => query_has_inner_hits(&f.query),
        Query::ScriptScore(ss) => query_has_inner_hits(&ss.query),
        Query::Pinned(p) => query_has_inner_hits(&p.organic),
        _ => false,
    }
}

/// Computes `inner_hits` maps parallel to `hits` for `query`.
///
/// Each entry is a `name -> InnerHitsResult` map; empty when the hit has no matching inner hits.
pub fn execute_inner_hits_for_hits(
    query: &Query,
    hits: &[SearchHit],
    segments: &[&dyn SegmentReader],
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    options: QueryExecOptions,
) -> QuorixResult<Vec<BTreeMap<String, InnerHitsResult>>> {
    let mut out = Vec::with_capacity(hits.len());
    for hit in hits {
        let mut map = BTreeMap::new();
        if let Some(segment) = segments.get(hit.segment_index) {
            collect_inner_hits_for_doc(
                query,
                hit.segment_index,
                *segment,
                hit.doc_id,
                sec,
                analyzers,
                options.bm25,
                &mut map,
            )?;
        }
        out.push(map);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn collect_inner_hits_for_doc(
    query: &Query,
    segment_index: usize,
    segment: &dyn SegmentReader,
    doc_id: u32,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
    bm25: Bm25Params,
    out: &mut BTreeMap<String, InnerHitsResult>,
) -> QuorixResult<()> {
    match query {
        Query::Nested(q) => {
            if let Some(spec) = &q.inner_hits {
                let groups = nested_match_groups(q, segment, sec, analyzers, bm25, None)?;
                if let Some((_, children)) = groups.into_iter().find(|(p, _)| *p == doc_id) {
                    let name = spec.name.clone().unwrap_or_else(|| q.path.clone());
                    let res = build_inner_hits_result(
                        &name,
                        spec,
                        segment_index,
                        segment,
                        children,
                        Some(doc_id),
                        sec,
                    )?;
                    out.insert(name, res);
                }
            }
            collect_inner_hits_for_doc(
                &q.query,
                segment_index,
                segment,
                doc_id,
                sec,
                analyzers,
                bm25,
                out,
            )?;
        }
        Query::HasChild(q) => {
            if let Some(spec) = &q.inner_hits {
                let groups = has_child_match_groups(q, segment, sec, analyzers, bm25, None)?;
                if let Some((_, children)) = groups.into_iter().find(|(p, _)| *p == doc_id) {
                    let name = spec.name.clone().unwrap_or_else(|| q.type_name.clone());
                    let res = build_inner_hits_result(
                        &name,
                        spec,
                        segment_index,
                        segment,
                        children,
                        None,
                        sec,
                    )?;
                    out.insert(name, res);
                }
            }
            collect_inner_hits_for_doc(
                &q.query,
                segment_index,
                segment,
                doc_id,
                sec,
                analyzers,
                bm25,
                out,
            )?;
        }
        Query::HasParent(q) => {
            if let Some(spec) = &q.inner_hits {
                let matches = has_parent_matches(q, segment, sec, analyzers, bm25, None)?;
                let parents: Vec<(u32, f32)> = matches
                    .into_iter()
                    .filter(|(child, _, _)| *child == doc_id)
                    .map(|(_, parent, score)| (parent, score))
                    .collect();
                if !parents.is_empty() {
                    let name = spec.name.clone().unwrap_or_else(|| q.parent_type.clone());
                    let res = build_inner_hits_result(
                        &name,
                        spec,
                        segment_index,
                        segment,
                        parents,
                        None,
                        sec,
                    )?;
                    out.insert(name, res);
                }
            }
            collect_inner_hits_for_doc(
                &q.query,
                segment_index,
                segment,
                doc_id,
                sec,
                analyzers,
                bm25,
                out,
            )?;
        }
        Query::Bool(b) => {
            for child in b.must.iter().chain(&b.filter).chain(&b.should) {
                collect_inner_hits_for_doc(
                    child,
                    segment_index,
                    segment,
                    doc_id,
                    sec,
                    analyzers,
                    bm25,
                    out,
                )?;
            }
        }
        Query::ConstantScore(c) => collect_inner_hits_for_doc(
            &c.filter,
            segment_index,
            segment,
            doc_id,
            sec,
            analyzers,
            bm25,
            out,
        )?,
        Query::Boosting(b) => collect_inner_hits_for_doc(
            &b.positive,
            segment_index,
            segment,
            doc_id,
            sec,
            analyzers,
            bm25,
            out,
        )?,
        Query::DisMax(d) => {
            for child in &d.queries {
                collect_inner_hits_for_doc(
                    child,
                    segment_index,
                    segment,
                    doc_id,
                    sec,
                    analyzers,
                    bm25,
                    out,
                )?;
            }
        }
        Query::FunctionScore(f) => collect_inner_hits_for_doc(
            &f.query,
            segment_index,
            segment,
            doc_id,
            sec,
            analyzers,
            bm25,
            out,
        )?,
        Query::ScriptScore(ss) => collect_inner_hits_for_doc(
            &ss.query,
            segment_index,
            segment,
            doc_id,
            sec,
            analyzers,
            bm25,
            out,
        )?,
        Query::Pinned(p) => collect_inner_hits_for_doc(
            &p.organic,
            segment_index,
            segment,
            doc_id,
            sec,
            analyzers,
            bm25,
            out,
        )?,
        _ => {}
    }
    Ok(())
}

/// First document of the nested block that ends at the root document `parent`.
fn nested_block_start(segment: &dyn SegmentReader, sec: &SecurityContext, parent: u32) -> u32 {
    let Some(bj) = segment.block_join(sec) else {
        return 0;
    };
    bj.parent_bitset(0)
        .and_then(|pb| parent.checked_sub(1).and_then(|d| pb.prev_set_bit(d)))
        .map_or(0, |prev_root| prev_root + 1)
}

fn build_inner_hits_result(
    name: &str,
    spec: &InnerHitsSpec,
    segment_index: usize,
    segment: &dyn SegmentReader,
    mut docs: Vec<(u32, f32)>,
    nested_parent: Option<u32>,
    sec: &SecurityContext,
) -> QuorixResult<InnerHitsResult> {
    let block_start = nested_parent.map(|parent| nested_block_start(segment, sec, parent));
    let total = docs.len() as u64;
    if spec.sort.is_empty() {
        docs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    } else {
        let sort = spec.sort.clone();
        // Precompute sort keys once per doc to avoid repeated Doc Values decoding.
        let mut keyed: Vec<(Vec<SortKey>, u32, f32)> = Vec::with_capacity(docs.len());
        for (doc_id, score) in docs {
            let mut keys = Vec::with_capacity(sort.len());
            for s in &sort {
                keys.push(extract_sort_key(segment, sec, doc_id, score, s)?);
            }
            keyed.push((keys, doc_id, score));
        }
        keyed.sort_by(|a, b| {
            for ((ka, kb), s) in a.0.iter().zip(&b.0).zip(&sort) {
                let ord = ka.cmp(kb);
                let ord = match s.order {
                    InnerHitSortOrder::Asc => ord,
                    InnerHitSortOrder::Desc => ord.reverse(),
                };
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            a.1.cmp(&b.1)
        });
        docs = keyed.into_iter().map(|(_, d, s)| (d, s)).collect();
    }

    let start = spec.from.min(docs.len());
    let end = start.saturating_add(spec.size).min(docs.len());
    let page = &docs[start..end];

    let sources: Vec<Option<Vec<u8>>> = if spec.source.enabled {
        let ids: Vec<u32> = page.iter().map(|(d, _)| *d).collect();
        if ids.is_empty() {
            Vec::new()
        } else {
            let raw = poll_ready(segment.fetch_stored_sources(&ids, sec))?;
            let mut projected = Vec::with_capacity(raw.len());
            for item in raw {
                match item {
                    Some(bytes) => {
                        let projected_bytes = project_source_bytes(&bytes, &spec.source)?;
                        projected.push(Some(projected_bytes));
                    }
                    None => projected.push(None),
                }
            }
            projected
        }
    } else {
        vec![None; page.len()]
    };

    let mut hits = Vec::with_capacity(page.len());
    let ulid = segment.segment_ulid();
    for ((doc_id, score), source) in page.iter().zip(sources) {
        hits.push(InnerHit {
            segment_index,
            segment_ulid: ulid,
            doc_id: *doc_id,
            score: *score,
            source,
            nested_offset: block_start.map(|start| doc_id.saturating_sub(start)),
        });
    }
    Ok(InnerHitsResult {
        name: name.to_owned(),
        total,
        hits,
    })
}

#[derive(Debug, Clone, PartialEq)]
enum SortKey {
    Missing,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    Str(String),
}

impl SortKey {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Missing, Self::Missing) => Ordering::Equal,
            (Self::Missing, _) => Ordering::Greater,
            (_, Self::Missing) => Ordering::Less,
            (Self::Bool(a), Self::Bool(b)) => a.cmp(b),
            (Self::Int(a), Self::Int(b)) => a.cmp(b),
            (Self::Int(a), Self::Uint(b)) => (*a).cmp(&(*b as i64)),
            (Self::Uint(a), Self::Int(b)) => (*a as i64).cmp(b),
            (Self::Uint(a), Self::Uint(b)) => a.cmp(b),
            (Self::Int(a), Self::Float(b)) => (*a as f64).total_cmp(b),
            (Self::Float(a), Self::Int(b)) => a.total_cmp(&(*b as f64)),
            (Self::Uint(a), Self::Float(b)) => (*a as f64).total_cmp(b),
            (Self::Float(a), Self::Uint(b)) => a.total_cmp(&(*b as f64)),
            (Self::Float(a), Self::Float(b)) => a.total_cmp(b),
            (Self::Str(a), Self::Str(b)) => a.cmp(b),
            (Self::Str(_), _) => Ordering::Greater,
            (_, Self::Str(_)) => Ordering::Less,
            _ => Ordering::Equal,
        }
    }
}

fn extract_sort_key(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    doc_id: u32,
    score: f32,
    spec: &InnerHitSort,
) -> QuorixResult<SortKey> {
    match spec.field.as_str() {
        "_score" => Ok(SortKey::Float(f64::from(score))),
        "_doc" | "_id" => Ok(SortKey::Uint(u64::from(doc_id))),
        field => {
            let Some(fid) = segment.field_id_by_name(field, sec) else {
                return Ok(SortKey::Missing);
            };
            let Some(dv) = segment.doc_values(fid, sec) else {
                return Ok(SortKey::Missing);
            };
            match dv.raw_column_kind() {
                ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                    let vals = dv.iter_doc_values_i64(doc_id).map_err(dv_err)?;
                    let list: Vec<i64> = vals.collect();
                    Ok(list
                        .into_iter()
                        .min()
                        .map_or(SortKey::Missing, SortKey::Int))
                }
                ColumnKind::NumericU64 => {
                    let vals = dv.iter_doc_values_u64(doc_id).map_err(dv_err)?;
                    let list: Vec<u64> = vals.collect();
                    Ok(list
                        .into_iter()
                        .min()
                        .map_or(SortKey::Missing, SortKey::Uint))
                }
                ColumnKind::NumericF64 => {
                    let vals = dv.iter_doc_values_f64(doc_id).map_err(dv_err)?;
                    let list: Vec<f64> = vals.collect();
                    Ok(list
                        .into_iter()
                        .min_by(|a, b| a.total_cmp(b))
                        .map_or(SortKey::Missing, SortKey::Float))
                }
                ColumnKind::Boolean => {
                    let vals = dv.iter_doc_values_bool(doc_id).map_err(dv_err)?;
                    Ok(vals
                        .collect::<Vec<_>>()
                        .into_iter()
                        .min()
                        .map_or(SortKey::Missing, SortKey::Bool))
                }
                ColumnKind::SortedKeyword => {
                    let terms = dv.doc_terms(doc_id).map_err(dv_err)?;
                    Ok(terms
                        .into_iter()
                        .filter_map(|t| String::from_utf8(t).ok())
                        .min()
                        .map_or(SortKey::Missing, SortKey::Str))
                }
            }
        }
    }
}

fn dv_err(err: quorix_index::DocValuesError) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!("failed to read doc values for inner_hits sort: {err}"),
    }
}

fn poll_ready<'a, T>(mut fut: BoxFuture<'a, QuorixResult<T>>) -> QuorixResult<T> {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    match Pin::new(&mut fut).as_mut().poll(&mut cx) {
        Poll::Ready(res) => res,
        Poll::Pending => Err(QuorixError::Internal {
            reason: "inner_hits stored-source fetch did not complete synchronously".to_owned(),
            caused_by: None,
        }),
    }
}

// ============================================================================
// Zero-DOM streaming `_source` projector for `inner_hits._source`
// ============================================================================

fn project_source_bytes(raw: &[u8], filter: &InnerHitSourceFilter) -> QuorixResult<Vec<u8>> {
    let no_includes =
        filter.includes.is_empty() || filter.includes.iter().any(|p| p == "*" || p == "**");
    if no_includes && filter.excludes.is_empty() {
        return Ok(raw.to_vec());
    }
    if raw.is_empty() {
        return Ok(b"{}".to_vec());
    }
    let mut p = Parser::new(Read::from(raw));
    let Some(first) = p.skip_space_peek() else {
        return Ok(b"{}".to_vec());
    };
    if first != b'{' {
        if no_includes && filter.excludes.is_empty() {
            return Ok(raw.to_vec());
        }
        return Ok(b"{}".to_vec());
    }
    let mut out = Vec::with_capacity(raw.len());
    let mut key_buf = Vec::with_capacity(64);
    let mut path = String::with_capacity(64);
    let kept = project_object(&mut p, raw, &mut key_buf, &mut path, filter, 0, &mut out)?;
    if !kept && out.is_empty() {
        out.extend_from_slice(b"{}");
    }
    Ok(out)
}

fn project_object(
    parser: &mut Parser<Read<'_>>,
    raw: &[u8],
    key_buf: &mut Vec<u8>,
    path: &mut String,
    filter: &InnerHitSourceFilter,
    depth: usize,
    out: &mut Vec<u8>,
) -> QuorixResult<bool> {
    if depth > MAX_SOURCE_DEPTH {
        return Err(QuorixError::IllegalArgument {
            reason: format!("_source JSON nesting exceeds maximum depth {MAX_SOURCE_DEPTH}"),
        });
    }
    parser
        .skip_space()
        .filter(|b| *b == b'{')
        .ok_or_else(|| QuorixError::Parsing {
            reason: "expected `{` in stored _source".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        })?;
    let start_len = out.len();
    out.push(b'{');
    let mut wrote_any = false;
    let mut first = true;
    loop {
        let Some(next) = parser.skip_space_peek() else {
            return Err(QuorixError::Parsing {
                reason: "unexpected EOF in stored _source".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        };
        if next == b'}' {
            let _ = parser.skip_space();
            break;
        }
        if !first {
            if next != b',' {
                return Err(QuorixError::Parsing {
                    reason: format!("expected `,` in stored _source at byte {}", parser.offset()),
                    line: None,
                    col: None,
                    caused_by: None,
                });
            }
            let _ = parser.skip_space();
        }
        first = false;
        let Some(quote) = parser.skip_space() else {
            return Err(QuorixError::Parsing {
                reason: "unexpected EOF in stored _source key".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        };
        if quote != b'"' {
            return Err(QuorixError::Parsing {
                reason: format!(
                    "expected key string in stored _source at byte {}",
                    parser.offset()
                ),
                line: None,
                col: None,
                caused_by: None,
            });
        }
        key_buf.clear();
        let key_ref = parser
            .parse_str(key_buf)
            .map_err(|e| QuorixError::Parsing {
                reason: format!("invalid stored _source key: {e}"),
                line: None,
                col: None,
                caused_by: None,
            })?;
        let key = match key_ref {
            Reference::Borrowed(s) => s.to_owned(),
            Reference::Copied(s) => s.to_owned(),
        };
        let Some(colon) = parser.skip_space() else {
            return Err(QuorixError::Parsing {
                reason: "unexpected EOF in stored _source".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        };
        if colon != b':' {
            return Err(QuorixError::Parsing {
                reason: format!("expected `:` in stored _source at byte {}", parser.offset()),
                line: None,
                col: None,
                caused_by: None,
            });
        }
        let prev_len = path.len();
        if !path.is_empty() {
            path.push('.');
        }
        path.push_str(&key);

        let excluded = filter.excludes.iter().any(|pat| path_excluded(pat, path));
        let includes_empty = filter.includes.is_empty();
        let exact_include =
            includes_empty || filter.includes.iter().any(|pat| wildcard_match(pat, path));
        let may_descend = includes_empty
            || filter
                .includes
                .iter()
                .any(|pat| wildcard_match(pat, path) || pattern_can_match_descendant(pat, path));
        let Some(val_byte) = parser.skip_space_peek() else {
            return Err(QuorixError::Parsing {
                reason: "unexpected EOF in stored _source".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        };
        if excluded || (!exact_include && !may_descend) {
            parser.skip_one(true).map_err(|e| QuorixError::Parsing {
                reason: format!("invalid stored _source value: {e}"),
                line: None,
                col: None,
                caused_by: None,
            })?;
            path.truncate(prev_len);
            continue;
        }

        let mut val_buf = Vec::new();
        let mut emitted = false;
        match val_byte {
            b'{' => {
                if exact_include && !has_active_descendant_rule(filter, path) {
                    let (slice, _) = parser.skip_one(true).map_err(|e| QuorixError::Parsing {
                        reason: format!("invalid stored _source object: {e}"),
                        line: None,
                        col: None,
                        caused_by: None,
                    })?;
                    val_buf.extend_from_slice(slice);
                    emitted = true;
                } else {
                    emitted = project_object(
                        parser,
                        raw,
                        key_buf,
                        path,
                        filter,
                        depth + 1,
                        &mut val_buf,
                    )?;
                }
            }
            b'[' => {
                emitted = project_array(
                    parser,
                    raw,
                    key_buf,
                    path,
                    filter,
                    depth + 1,
                    exact_include,
                    &mut val_buf,
                )?;
            }
            _ => {
                if exact_include {
                    let (slice, _) = parser.skip_one(true).map_err(|e| QuorixError::Parsing {
                        reason: format!("invalid stored _source scalar: {e}"),
                        line: None,
                        col: None,
                        caused_by: None,
                    })?;
                    val_buf.extend_from_slice(slice);
                    emitted = true;
                } else {
                    parser.skip_one(true).map_err(|e| QuorixError::Parsing {
                        reason: format!("invalid stored _source scalar: {e}"),
                        line: None,
                        col: None,
                        caused_by: None,
                    })?;
                }
            }
        }
        if emitted {
            if wrote_any {
                out.push(b',');
            }
            write_json_string(&key, out);
            out.push(b':');
            out.extend_from_slice(&val_buf);
            wrote_any = true;
        }
        path.truncate(prev_len);
    }
    if wrote_any || depth == 0 {
        out.push(b'}');
        Ok(wrote_any || depth == 0)
    } else {
        out.truncate(start_len);
        Ok(false)
    }
}

#[allow(clippy::too_many_arguments)]
fn project_array(
    parser: &mut Parser<Read<'_>>,
    raw: &[u8],
    key_buf: &mut Vec<u8>,
    path: &mut String,
    filter: &InnerHitSourceFilter,
    depth: usize,
    allow_scalars: bool,
    out: &mut Vec<u8>,
) -> QuorixResult<bool> {
    if depth > MAX_SOURCE_DEPTH {
        return Err(QuorixError::IllegalArgument {
            reason: format!("_source JSON nesting exceeds maximum depth {MAX_SOURCE_DEPTH}"),
        });
    }
    parser
        .skip_space()
        .filter(|b| *b == b'[')
        .ok_or_else(|| QuorixError::Parsing {
            reason: "expected `[` in stored _source".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        })?;
    let start_len = out.len();
    out.push(b'[');
    let mut wrote_any = false;
    let mut first = true;
    loop {
        let Some(next) = parser.skip_space_peek() else {
            return Err(QuorixError::Parsing {
                reason: "unexpected EOF in stored _source array".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        };
        if next == b']' {
            let _ = parser.skip_space();
            break;
        }
        if !first {
            if next != b',' {
                return Err(QuorixError::Parsing {
                    reason: format!(
                        "expected `,` in stored _source array at byte {}",
                        parser.offset()
                    ),
                    line: None,
                    col: None,
                    caused_by: None,
                });
            }
            let _ = parser.skip_space();
        }
        first = false;
        let Some(elem_byte) = parser.skip_space_peek() else {
            return Err(QuorixError::Parsing {
                reason: "unexpected EOF in stored _source array".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        };
        let mut elem_buf = Vec::new();
        let keep = match elem_byte {
            b'{' => project_object(parser, raw, key_buf, path, filter, depth + 1, &mut elem_buf)?,
            b'[' => project_array(
                parser,
                raw,
                key_buf,
                path,
                filter,
                depth + 1,
                allow_scalars,
                &mut elem_buf,
            )?,
            _ => {
                if allow_scalars {
                    let (slice, _) = parser.skip_one(true).map_err(|e| QuorixError::Parsing {
                        reason: format!("invalid stored _source array element: {e}"),
                        line: None,
                        col: None,
                        caused_by: None,
                    })?;
                    elem_buf.extend_from_slice(slice);
                    true
                } else {
                    parser.skip_one(true).map_err(|e| QuorixError::Parsing {
                        reason: format!("invalid stored _source array element: {e}"),
                        line: None,
                        col: None,
                        caused_by: None,
                    })?;
                    false
                }
            }
        };
        if keep {
            if wrote_any {
                out.push(b',');
            }
            out.extend_from_slice(&elem_buf);
            wrote_any = true;
        }
    }
    if wrote_any || allow_scalars {
        out.push(b']');
        Ok(true)
    } else {
        out.truncate(start_len);
        Ok(false)
    }
}

fn has_active_descendant_rule(filter: &InnerHitSourceFilter, path: &str) -> bool {
    let prefix = format!("{path}.");
    filter
        .includes
        .iter()
        .any(|p| p.starts_with(&prefix) || p.contains('*'))
        || filter
            .excludes
            .iter()
            .any(|p| p.starts_with(&prefix) || p.contains('*'))
}

fn path_excluded(pattern: &str, path: &str) -> bool {
    if wildcard_match(pattern, path) {
        return true;
    }
    if let Some(rest) = path.strip_prefix(pattern)
        && rest.starts_with('.')
    {
        return true;
    }
    false
}

fn pattern_can_match_descendant(pattern: &str, path: &str) -> bool {
    if pattern.starts_with(path) {
        return true;
    }
    if let Some(star) = pattern.find('*') {
        let prefix = &pattern[..star];
        return path.starts_with(prefix) || prefix.starts_with(path);
    }
    false
}

fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star: Option<usize> = None;
    let mut mark = 0usize;
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            mark = ti;
            pi += 1;
        } else if let Some(s) = star {
            pi = s + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn write_json_string(s: &str, out: &mut Vec<u8>) {
    out.push(b'"');
    for c in s.chars() {
        match c {
            '"' => out.extend_from_slice(b"\\\""),
            '\\' => out.extend_from_slice(b"\\\\"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\t' => out.extend_from_slice(b"\\t"),
            c if (c as u32) < 0x20 => {
                out.extend_from_slice(format!("\\u{:04x}", c as u32).as_bytes());
            }
            c => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    out.push(b'"');
}

// Keep imports used in doc comments / future extensions warning-free.
#[allow(dead_code)]
fn _keep_types(_q: &HasChildQuery, _m: Bm25Params, _t: &TermMeta, _s: &ScopedDocValues<'_>) {}
