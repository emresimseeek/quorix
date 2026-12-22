//! joining queries & relations:
//! `nested`, `has_child`, `has_parent`, `parent_id`, join-relation routing validation, and
//! `inner_hits` definitions and their candidate documents.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).
//! All segment accesses flow through [`SegmentReader`] with `&SecurityContext` so tombstones,
//! DLS, and FLS are enforced fail-closed at the storage boundary for both parent and child docs.

use std::collections::{BTreeMap, HashMap, HashSet};

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{BitsetView, QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, NO_MORE_DOCS, ScopedIdIndex, SegmentReader};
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
    HasChildQuery, HasParentQuery, InnerHitsSpec, NestedQuery, NestedScoreMode, ParentIdQuery,
    Query,
};
use crate::exec::{QueryExecOptions, QueryExecutionStats};

/// Separator between child relation name and parent document id in OpenSearch join field values.
pub const JOIN_RELATION_SEPARATOR: char = '#';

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
    /// `relation` of a document without a parent and `relation#parent id` of a document with one.
    values: HashMap<u32, String>,
    /// Relation of the parent that the `#` part of a value belongs to.
    parent_relation: HashMap<u32, String>,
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

/// First keyword of every live document that has one in the field `fid`.
fn read_keyword_column(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    fid: quorix_common::FieldId,
) -> QuorixResult<HashMap<u32, String>> {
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
        return Ok(values);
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
    Ok(values)
}

fn load_join_state(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
) -> QuorixResult<SegmentJoinState> {
    let Some((name, fid)) = resolve_join_field(segment, sec) else {
        return Ok(SegmentJoinState {
            join_field: None,
            values: HashMap::new(),
            parent_relation: HashMap::new(),
        });
    };
    let relations = read_keyword_column(segment, sec, fid)?;
    let mut values = HashMap::with_capacity(relations.len());
    let mut parent_relation = HashMap::new();

    // Link fields `<join field>#<parent relation>`: the parent id of a child, the own id of a parent.
    let prefix = format!("{name}#");
    let mut link_names: Vec<String> = segment
        .scoped_field_names(sec)
        .into_iter()
        .filter(|n| n.starts_with(&prefix))
        .collect();
    link_names.sort();
    let mut parent_link: HashMap<u32, (String, String)> = HashMap::new();
    for link in &link_names {
        let Some(link_fid) = segment.field_id_by_name(link, sec) else {
            continue;
        };
        let owner = &link[prefix.len()..];
        for (doc, id) in read_keyword_column(segment, sec, link_fid)? {
            if relations.get(&doc).is_some_and(|r| r != owner) {
                parent_link.insert(doc, (owner.to_owned(), id));
            }
        }
    }
    for (doc, relation) in relations {
        // A value that already carries its parent (`answer#1`) is kept as it is.
        if relation.contains(JOIN_RELATION_SEPARATOR) {
            values.insert(doc, relation);
        } else if let Some((owner, id)) = parent_link.remove(&doc) {
            values.insert(doc, format!("{relation}{JOIN_RELATION_SEPARATOR}{id}"));
            parent_relation.insert(doc, owner);
        } else {
            values.insert(doc, relation);
        }
    }

    Ok(SegmentJoinState {
        join_field: Some(name),
        values,
        parent_relation,
    })
}

/// Relation name of a join value (`answer` and `answer#1` are both `answer`).
fn relation_of(raw: &str) -> &str {
    raw.split_once(JOIN_RELATION_SEPARATOR)
        .map_or(raw, |(r, _)| r)
}

/// `true` when `doc` has the relation `wanted` (or when nothing is wanted).
fn is_relation_of(state: &SegmentJoinState, doc: u32, wanted: Option<&String>) -> bool {
    match (wanted, state.values.get(&doc)) {
        (Some(wanted), Some(raw)) => relation_of(raw) == wanted,
        (Some(_), None) => false,
        (None, _) => true,
    }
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

/// Hidden keyword field that names the nested path of every nested document.
pub const NESTED_PATH_FIELD: &str = "_quorix_nested_path";

/// The documents of the nested path `path` in `segment`; `None` for a segment written before the
/// documents carried their path, which tells the nesting depth only.
///
/// # Errors
/// Returns an error when the posting list cannot be read.
pub fn nested_path_bitset(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    path: &str,
) -> QuorixResult<Option<quorix_common::FixedBitset>> {
    let Some(fid) = segment.field_id_by_name(NESTED_PATH_FIELD, sec) else {
        return Ok(None);
    };
    let max_doc = segment.effective_live_docs(sec).max_doc();
    let (Some(dict), Some(postings)) = (segment.term_dict(fid, sec), segment.postings(fid, sec))
    else {
        return Ok(None);
    };
    Ok(Some(match dict.seek_exact(path.as_bytes())? {
        Some(meta) => postings.term_bitset(meta.to_term_posting_meta(), max_doc)?,
        None => quorix_common::FixedBitset::new_empty(max_doc),
    }))
}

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
    // The mapping has been checked before the search runs: a segment without nested documents,
    // or with fewer levels than the mapping, has no document under the path.
    let Some(bj) = segment.block_join(sec) else {
        return Ok(Vec::new());
    };
    let depth = nested_level_for_path(&q.path);
    if depth >= bj.level_count() {
        return Ok(Vec::new());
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
    // Documents one level deeper than `path` sit in the same block and are not its children.
    let deeper = bj.parent_bitset(depth + 1);
    let on_path = nested_path_bitset(segment, sec, &q.path)?;
    let root_bits = if climb_to_root {
        bj.parent_bitset(0)
    } else {
        None
    };
    let mut groups: BTreeMap<u32, Vec<(u32, f32)>> = BTreeMap::new();
    for (child_doc, score) in inner {
        if !live.is_live(child_doc)
            || deeper.as_ref().is_some_and(|d| !d.is_parent(child_doc))
            || on_path.as_ref().is_some_and(|p| !p.contains(child_doc))
        {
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
            if !is_relation_of(
                &join_state,
                parent_doc,
                join_state.parent_relation.get(&child_doc),
            ) {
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
            if relation_of(raw) == q.parent_type {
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
            if join_state
                .parent_relation
                .get(&child_doc)
                .is_some_and(|r| *r != q.parent_type)
            {
                continue;
            }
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
            let agg = if matches!(q.score_mode, NestedScoreMode::None) {
                1.0
            } else {
                aggregate_child_scores(q.score_mode, &children)
            };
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
// `inner_hits` definitions and candidate documents
// ============================================================================

/// What an `inner_hits` definition returns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InnerHitKind {
    /// Nested documents under `path`.
    Nested {
        /// Nested object path.
        path: String,
    },
    /// Child documents of one relation (`has_child`).
    HasChild {
        /// Child relation name.
        relation: String,
    },
    /// The parent document of one relation (`has_parent`).
    HasParent {
        /// Parent relation name.
        relation: String,
    },
}

/// One `inner_hits` definition found in a query tree.
#[derive(Debug, Clone)]
pub struct InnerHitDef {
    /// Position of the definition in the traversal order; unique inside one query.
    pub id: usize,
    /// Name of the group in the response.
    pub name: String,
    /// What the definition returns.
    pub kind: InnerHitKind,
    /// The `inner_hits` object.
    pub spec: InnerHitsSpec,
    /// `ignore_unmapped` of the owning query.
    pub ignore_unmapped: bool,
    /// Query that the inner documents must match.
    pub query: Query,
    /// Definitions inside `query`; they run for every hit of this definition.
    pub children: Vec<InnerHitDef>,
}

/// Joining queries with `inner_hits` that are reachable from `query` the way OpenSearch looks for
/// them: through `bool` (not `must_not`), `constant_score`, `dis_max`, `boosting`,
/// `function_score` and `script_score`. A joining query without `inner_hits` hides what is
/// inside it.
fn inner_hit_owners<'q>(query: &'q Query, out: &mut Vec<(&'q Query, &'q InnerHitsSpec)>) {
    match query {
        Query::Nested(q) => out.extend(q.inner_hits.as_ref().map(|spec| (query, spec))),
        Query::HasChild(q) => out.extend(q.inner_hits.as_ref().map(|spec| (query, spec))),
        Query::HasParent(q) => out.extend(q.inner_hits.as_ref().map(|spec| (query, spec))),
        Query::Bool(b) => {
            for q in b.filter.iter().chain(&b.must).chain(&b.should) {
                inner_hit_owners(q, out);
            }
        }
        Query::ConstantScore(c) => inner_hit_owners(&c.filter, out),
        Query::Boosting(b) => {
            inner_hit_owners(&b.positive, out);
            inner_hit_owners(&b.negative, out);
        }
        Query::DisMax(d) => {
            for q in &d.queries {
                inner_hit_owners(q, out);
            }
        }
        Query::FunctionScore(f) => inner_hit_owners(&f.query, out),
        Query::ScriptScore(ss) => inner_hit_owners(&ss.query, out),
        _ => {}
    }
}

/// Returns `true` if `query` has `inner_hits` that OpenSearch would return.
#[must_use]
pub fn query_has_inner_hits(query: &Query) -> bool {
    let mut owners = Vec::new();
    inner_hit_owners(query, &mut owners);
    !owners.is_empty()
}

/// Collects the `inner_hits` definitions of `query`: those at the top level of the query tree
/// and, below each of them, the ones inside its inner query. Two definitions of one level must
/// not share a name.
pub fn extract_inner_hit_defs(query: &Query) -> QuorixResult<Vec<InnerHitDef>> {
    fn collect(query: &Query, counter: &mut usize) -> QuorixResult<Vec<InnerHitDef>> {
        let mut owners = Vec::new();
        inner_hit_owners(query, &mut owners);
        let mut defs: Vec<InnerHitDef> = Vec::with_capacity(owners.len());
        for (owner, spec) in owners {
            let (kind, inner, ignore_unmapped, default_name) = match owner {
                Query::Nested(q) => (
                    InnerHitKind::Nested {
                        path: q.path.clone(),
                    },
                    q.query.as_ref(),
                    q.ignore_unmapped,
                    q.path.as_str(),
                ),
                Query::HasChild(q) => (
                    InnerHitKind::HasChild {
                        relation: q.type_name.clone(),
                    },
                    q.query.as_ref(),
                    q.ignore_unmapped,
                    q.type_name.as_str(),
                ),
                Query::HasParent(q) => (
                    InnerHitKind::HasParent {
                        relation: q.parent_type.clone(),
                    },
                    q.query.as_ref(),
                    q.ignore_unmapped,
                    q.parent_type.as_str(),
                ),
                _ => continue,
            };
            let name = spec.name.clone().unwrap_or_else(|| default_name.to_owned());
            if defs.iter().any(|d| d.name == name) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("[inner_hits] already contains an entry for key [{name}]"),
                });
            }
            let id = *counter;
            *counter += 1;
            defs.push(InnerHitDef {
                id,
                name,
                kind,
                spec: spec.clone(),
                ignore_unmapped,
                query: inner.clone(),
                children: collect(inner, counter)?,
            });
        }
        Ok(defs)
    }
    collect(query, &mut 0)
}

/// Documents that can be returned by one `inner_hits` definition in one segment, by the hit they
/// belong to.
pub struct PreparedInnerHit<'a> {
    segment: &'a dyn SegmentReader,
    sec: &'a SecurityContext,
    by_hit: HashMap<u32, Vec<(u32, f32)>>,
    /// Parent id of every child document (`has_child` only).
    routing: HashMap<u32, String>,
    depth: usize,
    /// The documents of every nested path on the way to the inner hits path.
    path_sets: Vec<quorix_common::FixedBitset>,
}

impl<'a> PreparedInnerHit<'a> {
    /// Evaluates the inner query of `def` on `segment`.
    pub fn new(
        def: &InnerHitDef,
        segment: &'a dyn SegmentReader,
        sec: &'a SecurityContext,
        analyzers: &AnalyzerRegistry,
        bm25: Bm25Params,
    ) -> QuorixResult<Self> {
        let mut prepared = Self {
            segment,
            sec,
            by_hit: HashMap::new(),
            routing: HashMap::new(),
            depth: 0,
            path_sets: Vec::new(),
        };
        match &def.kind {
            InnerHitKind::Nested { path } => {
                let nested = NestedQuery {
                    path: path.clone(),
                    query: Box::new(def.query.clone()),
                    score_mode: NestedScoreMode::None,
                    ignore_unmapped: true,
                    inner_hits: Some(def.spec.clone()),
                    boost: 1.0,
                };
                prepared.depth = nested_level_for_path(path);
                let mut prefix = String::new();
                for part in path.split('.') {
                    if !prefix.is_empty() {
                        prefix.push('.');
                    }
                    prefix.push_str(part);
                    if let Some(set) = nested_path_bitset(segment, sec, &prefix)? {
                        prepared.path_sets.push(set);
                    }
                }
                let bj = segment.block_join(sec);
                for (parent, children) in
                    nested_match_groups_mode(&nested, segment, sec, analyzers, bm25, false, None)?
                {
                    if children.is_empty() {
                        continue;
                    }
                    // A hit that sits above `parent` owns the documents below it as well.
                    if let Some(bj) = bj.as_ref() {
                        for level in 0..prepared.depth {
                            if let Some(owner) = bj
                                .parent_bitset(level)
                                .and_then(|pb| pb.next_set_bit(parent))
                                .filter(|&owner| owner != parent)
                            {
                                prepared
                                    .by_hit
                                    .entry(owner)
                                    .or_default()
                                    .extend(children.iter().copied());
                            }
                        }
                    }
                    prepared.by_hit.insert(parent, children);
                }
                for children in prepared.by_hit.values_mut() {
                    children.sort_by_key(|(doc, _)| *doc);
                }
            }
            InnerHitKind::HasChild { relation } => {
                let has_child = HasChildQuery {
                    type_name: relation.clone(),
                    query: Box::new(def.query.clone()),
                    score_mode: NestedScoreMode::None,
                    min_children: 0,
                    max_children: None,
                    ignore_unmapped: true,
                    inner_hits: None,
                    boost: 1.0,
                };
                prepared.by_hit =
                    has_child_match_groups(&has_child, segment, sec, analyzers, bm25, None)?
                        .into_iter()
                        .collect();
                let join_state = load_join_state(segment, sec)?;
                for (doc, raw) in join_state.values {
                    if let Some(JoinFieldValue::Child { parent_id, .. }) =
                        parse_join_field_value(&raw)
                    {
                        prepared.routing.insert(doc, parent_id.to_owned());
                    }
                }
            }
            InnerHitKind::HasParent { relation } => {
                let has_parent = HasParentQuery {
                    parent_type: relation.clone(),
                    query: Box::new(def.query.clone()),
                    score: false,
                    ignore_unmapped: true,
                    inner_hits: None,
                    boost: 1.0,
                };
                for (child, parent, score) in
                    has_parent_matches(&has_parent, segment, sec, analyzers, bm25, None)?
                {
                    prepared
                        .by_hit
                        .entry(child)
                        .or_default()
                        .push((parent, score));
                }
            }
        }
        Ok(prepared)
    }

    /// Inner documents that belong to the hit document `doc`, with their scores.
    #[must_use]
    pub fn candidates(&self, doc: u32) -> &[(u32, f32)] {
        self.by_hit.get(&doc).map_or(&[], Vec::as_slice)
    }

    /// `_routing` of a child document: the id of its parent.
    #[must_use]
    pub fn routing(&self, doc: u32) -> Option<&str> {
        self.routing.get(&doc).map(String::as_str)
    }

    /// Position of the nested document `doc` at every nesting level, outermost first.
    #[must_use]
    pub fn nested_offsets(&self, doc: u32) -> Vec<u32> {
        nested_offsets_in(self.segment, self.sec, doc, self.depth, &self.path_sets)
    }
}

/// Position of the nested document `doc` among the nested documents next to it, for each of the
/// `depth + 1` nesting levels that lead to it (outermost first).
#[must_use]
pub fn nested_offsets(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    doc: u32,
    depth: usize,
) -> Vec<u32> {
    nested_offsets_in(segment, sec, doc, depth, &[])
}

/// As [`nested_offsets`], counting only the siblings of the same nested path; `path_sets` holds
/// the documents of each path on the way to `doc`.
fn nested_offsets_in(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    doc: u32,
    depth: usize,
    path_sets: &[quorix_common::FixedBitset],
) -> Vec<u32> {
    let mut offsets = vec![0_u32; depth + 1];
    let Some(bj) = segment.block_join(sec) else {
        return offsets;
    };
    let levels = bj.level_count();
    // Nesting level of a document below the root: a parent of level `k` sits below level `k - 1`,
    // any other document below the closest parent that follows it.
    let depth_of = |d: u32| -> usize {
        if let Some(own) =
            (1..levels).find(|&k| bj.parent_bitset(k).is_some_and(|pb| pb.is_parent(d)))
        {
            return own - 1;
        }
        (0..levels)
            .filter_map(|k| {
                bj.parent_bitset(k)
                    .and_then(|pb| pb.next_set_bit(d.saturating_add(1)))
                    .map(|p| (p, k))
            })
            .min()
            .map_or(0, |(_, k)| k)
    };
    let root_start = bj
        .parent_bitset(0)
        .and_then(|pb| doc.checked_sub(1).and_then(|d| pb.prev_set_bit(d)))
        .map_or(0, |root| root + 1);
    let mut current = doc;
    for level in (0..=depth).rev() {
        let Some(pb) = bj.parent_bitset(level) else {
            break;
        };
        let start = current
            .checked_sub(1)
            .and_then(|d| pb.prev_set_bit(d))
            .map_or(root_start, |prev| (prev + 1).max(root_start));
        let same_path = path_sets.iter().find(|set| set.contains(current));
        offsets[level] = (start..current)
            .filter(|&d| depth_of(d) == level && same_path.is_none_or(|set| set.contains(d)))
            .count() as u32;
        let Some(parent) = pb.next_set_bit(current) else {
            break;
        };
        current = parent;
    }
    offsets
}
