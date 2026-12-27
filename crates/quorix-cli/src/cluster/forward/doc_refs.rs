//! Pre-fetches documents referenced by `percolate`, `terms` lookups, `more_like_this`, and
//! `indexed_shape` queries on the coordinating node before sending step requests across nodes.
//!
//! Only JSON positions where a query can stand (positive list matching `search_dsl.rs`,
//! `quorix-agg/src/parser.rs`, and `quorix-query/src/dsl/parser.rs`) are walked so document
//! content, scripts, params, and aggregation bodies can never trigger fetches.
//!
//! Every fetch runs against a node that holds the referenced index with the caller's original
//! credentials so authentication, DLS, FLS, and field masking are enforced where the data lives.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use quorix_common::NodeId;
use quorix_http::cluster_service::NodeHttpRequest;
use quorix_http::remote_search::{FILTERS_HEADER, PEER_HEADER, STEP_HEADER, UNITS_HEADER};
use serde_json::{Value, json};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use tokio::time::Instant;

use super::http_parts::percent_encode;
use super::placement::{
    ReadChoice, SearchPreference, UnitTarget, any_split, assign_unit_parts, copies_for_all_units,
    copies_of, parse_preference_checked, pick_read_node, read_node, selector_predicate,
    unit_copies_of,
};
use super::steps::{Failed, Search, error_body};
use super::{ForwardingHandler, call_node_http, error_of, is_present};
use crate::cluster::core::ClusterCore;

/// Deepest JSON nesting walked when looking for document references.
const MAX_DEPTH: usize = 128;

fn check_depth(depth: usize) -> Result<(), Failed> {
    if depth > MAX_DEPTH {
        return Err(error_body(
            400,
            "parsing_exception",
            &format!("JSON nesting depth exceeded maximum ({MAX_DEPTH})"),
        ));
    }
    Ok(())
}
/// Matches `terms_lookup_fetch::MAX_LOOKUP_HITS`.
const MAX_LOOKUP_HITS: usize = 1_024;
/// Maximum document references fetched for one search request (including nested lookups).
pub(super) const MAX_DOC_REFS_PER_REQUEST: usize = 64;
/// Maximum concurrent remote fetches issued while resolving one request.
const MAX_CONCURRENT_REF_FETCHES: usize = 16;

/// Cheap pre-check so normal searches avoid parsing the body as a JSON DOM.
pub(super) fn may_have_doc_refs(body: &[u8]) -> bool {
    body.windows(11).any(|w| w == b"\"percolate\"")
        || body.windows(6).any(|w| w == b"\"path\"")
        || body.windows(8).any(|w| w == b"\"_index\"")
        || body.windows(15).any(|w| w == b"\"indexed_shape\"")
}

fn is_lookup_spec(value: &Value) -> bool {
    value.as_object().is_some_and(|spec| {
        spec.get("index").is_some_and(Value::is_string)
            && spec.get("path").is_some_and(Value::is_string)
            && (spec.contains_key("id") || spec.contains_key("query"))
    })
}

fn clean_headers(base: &NodeHttpRequest, content_type: Option<&str>) -> Vec<(String, String)> {
    let mut headers: Vec<(String, String)> = base
        .headers
        .iter()
        .filter(|(name, _)| {
            ![
                "content-type",
                "content-length",
                "content-encoding",
                "accept",
                "accept-encoding",
                STEP_HEADER,
                PEER_HEADER,
                UNITS_HEADER,
                FILTERS_HEADER,
            ]
            .iter()
            .any(|dropped| name.eq_ignore_ascii_case(dropped))
        })
        .cloned()
        .collect();
    if let Some(ct) = content_type {
        headers.push(("content-type".to_owned(), ct.to_owned()));
    }
    headers
}

fn parse_error_body(status: u16, body: &[u8]) -> Failed {
    serde_json::from_slice::<Value>(body)
        .map(|value| (status, value))
        .unwrap_or_else(|_| {
            let (kind, reason) = error_of(&String::from_utf8_lossy(body));
            error_body(status, &kind, &reason)
        })
}

fn scalar_as_string(value: &Value) -> Option<String> {
    match value {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn parse_i64_field(value: &Value) -> Option<i64> {
    match value {
        Value::Number(n) => n.as_i64(),
        Value::String(s) => s.parse().ok(),
        _ => None,
    }
}

fn at_dotted_path<'a>(mut node: &'a Value, path: &str) -> Option<&'a Value> {
    for step in path.split('.') {
        node = node.get(step)?;
    }
    Some(node)
}

/// Path inside a `serde_json::Value` tree leading directly to one reference slot.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Step {
    Key(String),
    Index(usize),
}

#[derive(Debug, Clone)]
enum RefRequest {
    Percolate {
        index: String,
        id: String,
        routing: Option<String>,
        preference: Option<String>,
    },
    TermsId {
        field: String,
        index: String,
        id: String,
        path: String,
        routing: Option<String>,
        bitmap: bool,
    },
    TermsQuery {
        field: String,
        index: String,
        query: Value,
        path: String,
        bitmap: bool,
    },
    IndexedShape {
        index: String,
        id: String,
        path: String,
        routing: Option<String>,
    },
    Mlt {
        target: String,
        id: String,
        routing: Option<String>,
        expected_version: Option<i64>,
        record_exclude: bool,
        /// Path to the enclosing `{ "more_like_this": ... }` query object for `must_not` wrapping.
        clause_path: Vec<Step>,
    },
}

#[derive(Debug, Clone)]
struct CollectedRef {
    path: Vec<Step>,
    req: RefRequest,
}

#[derive(Default)]
struct Collector {
    refs: Vec<CollectedRef>,
    /// Pre-filled replacements for MLT references whose target index did not resolve uniquely.
    skip_mlt: Vec<Vec<Step>>,
}

impl Collector {
    fn push(
        &mut self,
        path: &[Step],
        req: RefRequest,
        remaining: &AtomicUsize,
    ) -> Result<(), Failed> {
        loop {
            let cur = remaining.load(Ordering::Relaxed);
            if cur == 0 {
                return Err(error_body(
                    400,
                    "illegal_argument_exception",
                    &format!(
                        "too many document references in search request (limit is [{MAX_DOC_REFS_PER_REQUEST}])"
                    ),
                ));
            }
            if remaining
                .compare_exchange_weak(cur, cur - 1, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                self.refs.push(CollectedRef {
                    path: path.to_vec(),
                    req,
                });
                return Ok(());
            }
        }
    }

    fn walk_search_body(
        &mut self,
        body: &Value,
        path: &mut Vec<Step>,
        names: &[String],
        resolve_index: &impl Fn(&str) -> Option<String>,
        remaining: &AtomicUsize,
        depth: usize,
    ) -> Result<(), Failed> {
        check_depth(depth)?;
        let Some(map) = body.as_object() else {
            return Ok(());
        };
        for key in ["query", "post_filter"] {
            if let Some(child) = map.get(key) {
                path.push(Step::Key(key.to_owned()));
                self.walk_query(child, path, names, resolve_index, remaining, depth + 1)?;
                path.pop();
            }
        }
        if let Some(rescore) = map.get("rescore") {
            path.push(Step::Key("rescore".to_owned()));
            match rescore {
                Value::Array(items) => {
                    for (i, item) in items.iter().enumerate() {
                        path.push(Step::Index(i));
                        self.walk_rescore_item(
                            item,
                            path,
                            names,
                            resolve_index,
                            remaining,
                            depth + 1,
                        )?;
                        path.pop();
                    }
                }
                Value::Object(_) => {
                    self.walk_rescore_item(
                        rescore,
                        path,
                        names,
                        resolve_index,
                        remaining,
                        depth + 1,
                    )?;
                }
                _ => {}
            }
            path.pop();
        }
        if let Some(sort) = map.get("sort") {
            path.push(Step::Key("sort".to_owned()));
            self.walk_sort(sort, path, names, resolve_index, remaining, depth + 1)?;
            path.pop();
        }
        if let Some(highlight) = map.get("highlight") {
            path.push(Step::Key("highlight".to_owned()));
            self.walk_highlight(highlight, path, names, resolve_index, remaining, depth + 1)?;
            path.pop();
        }
        if let Some(collapse) = map.get("collapse").and_then(Value::as_object)
            && let Some(inner_hits) = collapse.get("inner_hits")
        {
            path.push(Step::Key("collapse".to_owned()));
            path.push(Step::Key("inner_hits".to_owned()));
            match inner_hits {
                Value::Array(items) => {
                    for (i, item) in items.iter().enumerate() {
                        path.push(Step::Index(i));
                        self.walk_inner_hits(
                            item,
                            path,
                            names,
                            resolve_index,
                            remaining,
                            depth + 1,
                        )?;
                        path.pop();
                    }
                }
                Value::Object(_) => {
                    self.walk_inner_hits(
                        inner_hits,
                        path,
                        names,
                        resolve_index,
                        remaining,
                        depth + 1,
                    )?;
                }
                _ => {}
            }
            path.pop();
            path.pop();
        }
        for agg_key in ["aggs", "aggregations"] {
            if let Some(aggs) = map.get(agg_key) {
                path.push(Step::Key(agg_key.to_owned()));
                self.walk_aggs(aggs, path, names, resolve_index, remaining, depth + 1)?;
                path.pop();
            }
        }
        Ok(())
    }

    fn walk_rescore_item(
        &mut self,
        item: &Value,
        path: &mut Vec<Step>,
        names: &[String],
        resolve_index: &impl Fn(&str) -> Option<String>,
        remaining: &AtomicUsize,
        depth: usize,
    ) -> Result<(), Failed> {
        if let Some(qobj) = item.get("query").and_then(Value::as_object)
            && let Some(rq) = qobj.get("rescore_query")
        {
            path.push(Step::Key("query".to_owned()));
            path.push(Step::Key("rescore_query".to_owned()));
            self.walk_query(rq, path, names, resolve_index, remaining, depth + 1)?;
            path.pop();
            path.pop();
        }
        Ok(())
    }

    fn walk_sort(
        &mut self,
        sort: &Value,
        path: &mut Vec<Step>,
        names: &[String],
        resolve_index: &impl Fn(&str) -> Option<String>,
        remaining: &AtomicUsize,
        depth: usize,
    ) -> Result<(), Failed> {
        let Some(items) = sort.as_array() else {
            return Ok(());
        };
        for (i, item) in items.iter().enumerate() {
            let Some(obj) = item.as_object() else {
                continue;
            };
            path.push(Step::Index(i));
            for (field, spec) in obj {
                if let Some(nested) = spec.get("nested").and_then(Value::as_object)
                    && let Some(filter) = nested.get("filter")
                {
                    path.push(Step::Key(field.clone()));
                    path.push(Step::Key("nested".to_owned()));
                    path.push(Step::Key("filter".to_owned()));
                    self.walk_query(filter, path, names, resolve_index, remaining, depth + 1)?;
                    path.pop();
                    path.pop();
                    path.pop();
                }
            }
            path.pop();
        }
        Ok(())
    }

    fn walk_highlight(
        &mut self,
        highlight: &Value,
        path: &mut Vec<Step>,
        names: &[String],
        resolve_index: &impl Fn(&str) -> Option<String>,
        remaining: &AtomicUsize,
        depth: usize,
    ) -> Result<(), Failed> {
        let Some(map) = highlight.as_object() else {
            return Ok(());
        };
        if let Some(hq) = map.get("highlight_query") {
            path.push(Step::Key("highlight_query".to_owned()));
            self.walk_query(hq, path, names, resolve_index, remaining, depth + 1)?;
            path.pop();
        }
        if let Some(fields) = map.get("fields").and_then(Value::as_object) {
            path.push(Step::Key("fields".to_owned()));
            for (field, spec) in fields {
                if let Some(hq) = spec.get("highlight_query") {
                    path.push(Step::Key(field.clone()));
                    path.push(Step::Key("highlight_query".to_owned()));
                    self.walk_query(hq, path, names, resolve_index, remaining, depth + 1)?;
                    path.pop();
                    path.pop();
                }
            }
            path.pop();
        }
        Ok(())
    }

    fn walk_inner_hits(
        &mut self,
        inner: &Value,
        path: &mut Vec<Step>,
        names: &[String],
        resolve_index: &impl Fn(&str) -> Option<String>,
        remaining: &AtomicUsize,
        depth: usize,
    ) -> Result<(), Failed> {
        let Some(map) = inner.as_object() else {
            return Ok(());
        };
        if let Some(sort) = map.get("sort") {
            path.push(Step::Key("sort".to_owned()));
            self.walk_sort(sort, path, names, resolve_index, remaining, depth + 1)?;
            path.pop();
        }
        if let Some(highlight) = map.get("highlight") {
            path.push(Step::Key("highlight".to_owned()));
            self.walk_highlight(highlight, path, names, resolve_index, remaining, depth + 1)?;
            path.pop();
        }
        Ok(())
    }

    fn walk_aggs(
        &mut self,
        aggs: &Value,
        path: &mut Vec<Step>,
        names: &[String],
        resolve_index: &impl Fn(&str) -> Option<String>,
        remaining: &AtomicUsize,
        depth: usize,
    ) -> Result<(), Failed> {
        check_depth(depth)?;
        let Some(map) = aggs.as_object() else {
            return Ok(());
        };
        for (agg_name, body) in map {
            let Some(def) = body.as_object() else {
                continue;
            };
            path.push(Step::Key(agg_name.clone()));
            if let Some(filter_q) = def.get("filter") {
                path.push(Step::Key("filter".to_owned()));
                self.walk_query(filter_q, path, names, resolve_index, remaining, depth + 1)?;
                path.pop();
            }
            if let Some(filters_body) = def.get("filters").and_then(Value::as_object)
                && let Some(inner) = filters_body.get("filters")
            {
                path.push(Step::Key("filters".to_owned()));
                path.push(Step::Key("filters".to_owned()));
                self.walk_query_collection(
                    inner,
                    path,
                    names,
                    resolve_index,
                    remaining,
                    depth + 1,
                )?;
                path.pop();
                path.pop();
            }
            if let Some(adj) = def.get("adjacency_matrix").and_then(Value::as_object)
                && let Some(inner) = adj.get("filters")
            {
                path.push(Step::Key("adjacency_matrix".to_owned()));
                path.push(Step::Key("filters".to_owned()));
                self.walk_query_collection(
                    inner,
                    path,
                    names,
                    resolve_index,
                    remaining,
                    depth + 1,
                )?;
                path.pop();
                path.pop();
            }
            for sig_key in ["significant_terms", "significant_text"] {
                if let Some(sig) = def.get(sig_key).and_then(Value::as_object)
                    && let Some(bg) = sig.get("background_filter")
                {
                    path.push(Step::Key(sig_key.to_owned()));
                    path.push(Step::Key("background_filter".to_owned()));
                    self.walk_query(bg, path, names, resolve_index, remaining, depth + 1)?;
                    path.pop();
                    path.pop();
                }
            }
            for sub_key in ["aggs", "aggregations"] {
                if let Some(sub) = def.get(sub_key) {
                    path.push(Step::Key(sub_key.to_owned()));
                    self.walk_aggs(sub, path, names, resolve_index, remaining, depth + 1)?;
                    path.pop();
                }
            }
            path.pop();
        }
        Ok(())
    }

    fn walk_query_collection(
        &mut self,
        value: &Value,
        path: &mut Vec<Step>,
        names: &[String],
        resolve_index: &impl Fn(&str) -> Option<String>,
        remaining: &AtomicUsize,
        depth: usize,
    ) -> Result<(), Failed> {
        match value {
            Value::Array(items) => {
                for (i, item) in items.iter().enumerate() {
                    path.push(Step::Index(i));
                    self.walk_query(item, path, names, resolve_index, remaining, depth + 1)?;
                    path.pop();
                }
            }
            Value::Object(map) => {
                for (k, item) in map {
                    path.push(Step::Key(k.clone()));
                    self.walk_query(item, path, names, resolve_index, remaining, depth + 1)?;
                    path.pop();
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn walk_query_or_array(
        &mut self,
        value: &Value,
        path: &mut Vec<Step>,
        names: &[String],
        resolve_index: &impl Fn(&str) -> Option<String>,
        remaining: &AtomicUsize,
        depth: usize,
    ) -> Result<(), Failed> {
        match value {
            Value::Array(items) => {
                for (i, item) in items.iter().enumerate() {
                    path.push(Step::Index(i));
                    self.walk_query(item, path, names, resolve_index, remaining, depth + 1)?;
                    path.pop();
                }
            }
            Value::Object(_) => {
                self.walk_query(value, path, names, resolve_index, remaining, depth + 1)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn walk_span(
        &mut self,
        span: &Value,
        path: &mut Vec<Step>,
        names: &[String],
        resolve_index: &impl Fn(&str) -> Option<String>,
        remaining: &AtomicUsize,
        depth: usize,
    ) -> Result<(), Failed> {
        check_depth(depth)?;
        let Some(map) = span.as_object() else {
            return Ok(());
        };
        let Some((name, body)) = map.iter().next() else {
            return Ok(());
        };
        path.push(Step::Key(name.clone()));
        match name.as_str() {
            "span_multi" => {
                if let Some(m) = body.get("match") {
                    path.push(Step::Key("match".to_owned()));
                    self.walk_query(m, path, names, resolve_index, remaining, depth + 1)?;
                    path.pop();
                }
            }
            "span_near" | "span_or" => {
                if let Some(clauses) = body.get("clauses").and_then(Value::as_array) {
                    path.push(Step::Key("clauses".to_owned()));
                    for (i, c) in clauses.iter().enumerate() {
                        path.push(Step::Index(i));
                        self.walk_span(c, path, names, resolve_index, remaining, depth + 1)?;
                        path.pop();
                    }
                    path.pop();
                }
            }
            "span_not" => {
                for key in ["include", "exclude"] {
                    if let Some(child) = body.get(key) {
                        path.push(Step::Key(key.to_owned()));
                        self.walk_span(child, path, names, resolve_index, remaining, depth + 1)?;
                        path.pop();
                    }
                }
            }
            "span_first" | "span_field_masking" | "field_masking_span" => {
                let key = if name == "span_first" {
                    "match"
                } else {
                    "query"
                };
                if let Some(child) = body.get(key) {
                    path.push(Step::Key(key.to_owned()));
                    self.walk_span(child, path, names, resolve_index, remaining, depth + 1)?;
                    path.pop();
                }
            }
            "span_containing" | "span_within" => {
                for key in ["little", "big"] {
                    if let Some(child) = body.get(key) {
                        path.push(Step::Key(key.to_owned()));
                        self.walk_span(child, path, names, resolve_index, remaining, depth + 1)?;
                        path.pop();
                    }
                }
            }
            _ => {}
        }
        path.pop();
        Ok(())
    }

    fn walk_query(
        &mut self,
        query: &Value,
        path: &mut Vec<Step>,
        names: &[String],
        resolve_index: &impl Fn(&str) -> Option<String>,
        remaining: &AtomicUsize,
        depth: usize,
    ) -> Result<(), Failed> {
        check_depth(depth)?;
        let Some(map) = query.as_object() else {
            return Ok(());
        };
        let Some((name, body)) = map.iter().next() else {
            return Ok(());
        };
        let clause_path = path.clone();
        path.push(Step::Key(name.clone()));
        match name.as_str() {
            // Leaf document references. Never recurse into document bodies (`document`,
            // `documents`, inline `doc`, inline `shape`).
            "percolate" => {
                if let Some(spec) = body.as_object()
                    && spec.get("field").is_some_and(Value::is_string)
                    && !spec.contains_key("document")
                    && !spec.contains_key("documents")
                    && let (Some(index), Some(id)) = (
                        spec.get("index").and_then(Value::as_str),
                        spec.get("id").and_then(Value::as_str),
                    )
                {
                    self.push(
                        path,
                        RefRequest::Percolate {
                            index: index.to_owned(),
                            id: id.to_owned(),
                            routing: spec
                                .get("routing")
                                .and_then(Value::as_str)
                                .map(str::to_owned),
                            preference: spec
                                .get("preference")
                                .and_then(Value::as_str)
                                .map(str::to_owned),
                        },
                        remaining,
                    )?;
                }
            }
            "terms" => {
                if let Some(terms) = body.as_object()
                    && let Some((field, spec_val)) = terms.iter().find(|(_, v)| is_lookup_spec(v))
                    && let Some(spec) = spec_val.as_object()
                    && let (Some(index), Some(lookup_path)) = (
                        spec.get("index").and_then(Value::as_str),
                        spec.get("path").and_then(Value::as_str),
                    )
                {
                    let bitmap = terms
                        .get("value_type")
                        .and_then(Value::as_str)
                        .is_some_and(|v| v == "bitmap");
                    if let Some(id) = spec.get("id").and_then(Value::as_str) {
                        self.push(
                            path,
                            RefRequest::TermsId {
                                field: field.clone(),
                                index: index.to_owned(),
                                id: id.to_owned(),
                                path: lookup_path.to_owned(),
                                routing: spec
                                    .get("routing")
                                    .and_then(Value::as_str)
                                    .map(str::to_owned),
                                bitmap,
                            },
                            remaining,
                        )?;
                    } else if let Some(inner_query) = spec.get("query") {
                        self.push(
                            path,
                            RefRequest::TermsQuery {
                                field: field.clone(),
                                index: index.to_owned(),
                                query: inner_query.clone(),
                                path: lookup_path.to_owned(),
                                bitmap,
                            },
                            remaining,
                        )?;
                    }
                }
            }
            "geo_shape" | "shape" | "xy_shape" => {
                if let Some(fields) = body.as_object() {
                    for (field, field_val) in fields {
                        if let Some(obj) = field_val.as_object()
                            && let Some(spec) = obj.get("indexed_shape").and_then(Value::as_object)
                            && let (Some(index), Some(id)) = (
                                spec.get("index").and_then(Value::as_str),
                                spec.get("id").and_then(Value::as_str),
                            )
                        {
                            path.push(Step::Key(field.clone()));
                            self.push(
                                path,
                                RefRequest::IndexedShape {
                                    index: index.to_owned(),
                                    id: id.to_owned(),
                                    path: spec
                                        .get("path")
                                        .and_then(Value::as_str)
                                        .unwrap_or("shape")
                                        .to_owned(),
                                    routing: spec
                                        .get("routing")
                                        .and_then(Value::as_str)
                                        .map(str::to_owned),
                                },
                                remaining,
                            )?;
                            path.pop();
                        }
                    }
                }
            }
            "more_like_this" => {
                if let Some(mlt) = body.as_object() {
                    for key in ["like", "unlike"] {
                        let record_exclude = key == "like";
                        let Some(val) = mlt.get(key) else {
                            continue;
                        };
                        path.push(Step::Key(key.to_owned()));
                        match val {
                            Value::Array(items) => {
                                for (i, item) in items.iter().enumerate() {
                                    path.push(Step::Index(i));
                                    self.collect_mlt_item(
                                        item,
                                        path,
                                        &clause_path,
                                        record_exclude,
                                        resolve_index,
                                        remaining,
                                    )?;
                                    path.pop();
                                }
                            }
                            Value::Object(_) => {
                                self.collect_mlt_item(
                                    val,
                                    path,
                                    &clause_path,
                                    record_exclude,
                                    resolve_index,
                                    remaining,
                                )?;
                            }
                            _ => {}
                        }
                        path.pop();
                    }
                }
            }
            // Compound queries (positive list from `quorix-query/src/dsl/parser.rs`).
            "bool" => {
                if let Some(obj) = body.as_object() {
                    for key in ["must", "filter", "should", "must_not"] {
                        if let Some(child) = obj.get(key) {
                            path.push(Step::Key(key.to_owned()));
                            self.walk_query_or_array(
                                child,
                                path,
                                names,
                                resolve_index,
                                remaining,
                                depth + 1,
                            )?;
                            path.pop();
                        }
                    }
                }
            }
            "constant_score" => {
                if let Some(filter) = body.get("filter") {
                    path.push(Step::Key("filter".to_owned()));
                    self.walk_query(filter, path, names, resolve_index, remaining, depth + 1)?;
                    path.pop();
                }
            }
            "boosting" => {
                for key in ["positive", "negative"] {
                    if let Some(child) = body.get(key) {
                        path.push(Step::Key(key.to_owned()));
                        self.walk_query(child, path, names, resolve_index, remaining, depth + 1)?;
                        path.pop();
                    }
                }
            }
            "dis_max" => {
                if let Some(queries) = body.get("queries").and_then(Value::as_array) {
                    path.push(Step::Key("queries".to_owned()));
                    for (i, q) in queries.iter().enumerate() {
                        path.push(Step::Index(i));
                        self.walk_query(q, path, names, resolve_index, remaining, depth + 1)?;
                        path.pop();
                    }
                    path.pop();
                }
            }
            "function_score" => {
                if let Some(q) = body.get("query") {
                    path.push(Step::Key("query".to_owned()));
                    self.walk_query(q, path, names, resolve_index, remaining, depth + 1)?;
                    path.pop();
                }
                if let Some(funcs) = body.get("functions").and_then(Value::as_array) {
                    path.push(Step::Key("functions".to_owned()));
                    for (i, f) in funcs.iter().enumerate() {
                        if let Some(filter) = f.get("filter") {
                            path.push(Step::Index(i));
                            path.push(Step::Key("filter".to_owned()));
                            self.walk_query(
                                filter,
                                path,
                                names,
                                resolve_index,
                                remaining,
                                depth + 1,
                            )?;
                            path.pop();
                            path.pop();
                        }
                    }
                    path.pop();
                }
            }
            "script_score" => {
                if let Some(q) = body.get("query") {
                    path.push(Step::Key("query".to_owned()));
                    self.walk_query(q, path, names, resolve_index, remaining, depth + 1)?;
                    path.pop();
                }
            }
            "pinned" => {
                if let Some(organic) = body.get("organic") {
                    path.push(Step::Key("organic".to_owned()));
                    self.walk_query(organic, path, names, resolve_index, remaining, depth + 1)?;
                    path.pop();
                }
            }
            "nested" | "has_child" | "has_parent" => {
                if let Some(q) = body.get("query") {
                    path.push(Step::Key("query".to_owned()));
                    self.walk_query(q, path, names, resolve_index, remaining, depth + 1)?;
                    path.pop();
                }
                if let Some(inner) = body.get("inner_hits") {
                    path.push(Step::Key("inner_hits".to_owned()));
                    self.walk_inner_hits(inner, path, names, resolve_index, remaining, depth + 1)?;
                    path.pop();
                }
            }
            "hybrid" => {
                if let Some(queries) = body.get("queries").and_then(Value::as_array) {
                    path.push(Step::Key("queries".to_owned()));
                    for (i, q) in queries.iter().enumerate() {
                        path.push(Step::Index(i));
                        self.walk_query(q, path, names, resolve_index, remaining, depth + 1)?;
                        path.pop();
                    }
                    path.pop();
                }
                if let Some(filter) = body.get("filter") {
                    path.push(Step::Key("filter".to_owned()));
                    self.walk_query(filter, path, names, resolve_index, remaining, depth + 1)?;
                    path.pop();
                }
            }
            "knn" | "neural" => {
                if let Some(fields) = body.as_object() {
                    for (field, field_val) in fields {
                        if let Some(filter) = field_val.get("filter") {
                            path.push(Step::Key(field.clone()));
                            path.push(Step::Key("filter".to_owned()));
                            self.walk_query(
                                filter,
                                path,
                                names,
                                resolve_index,
                                remaining,
                                depth + 1,
                            )?;
                            path.pop();
                            path.pop();
                        }
                    }
                }
            }
            "span_multi" | "span_near" | "span_or" | "span_not" | "span_first"
            | "span_containing" | "span_within" | "span_field_masking" | "field_masking_span" => {
                path.pop();
                return self.walk_span(query, path, names, resolve_index, remaining, depth);
            }
            _ => {}
        }
        path.pop();
        Ok(())
    }

    fn collect_mlt_item(
        &mut self,
        item: &Value,
        path: &[Step],
        clause_path: &[Step],
        record_exclude: bool,
        resolve_index: &impl Fn(&str) -> Option<String>,
        remaining: &AtomicUsize,
    ) -> Result<(), Failed> {
        let Some(obj) = item.as_object() else {
            return Ok(());
        };
        if obj.contains_key("doc") {
            return Ok(());
        }
        let (Some(raw_index), Some(id_val)) =
            (obj.get("_index").and_then(Value::as_str), obj.get("_id"))
        else {
            return Ok(());
        };
        if raw_index.contains('<') {
            return Ok(());
        }
        let Some(id) = scalar_as_string(id_val) else {
            return Ok(());
        };
        let Some(target) = resolve_index(raw_index) else {
            self.skip_mlt.push(path.to_vec());
            return Ok(());
        };
        self.push(
            path,
            RefRequest::Mlt {
                target,
                id,
                routing: obj.get("routing").and_then(scalar_as_string),
                expected_version: obj.get("version").and_then(parse_i64_field),
                record_exclude,
                clause_path: clause_path.to_vec(),
            },
            remaining,
        )
    }
}

fn value_at_mut<'a>(mut node: &'a mut Value, path: &[Step]) -> Option<&'a mut Value> {
    for step in path {
        node = match step {
            Step::Key(k) => node.get_mut(k)?,
            Step::Index(i) => node.get_mut(*i)?,
        };
    }
    Some(node)
}

enum DocFetch {
    Found { source: Value, version: Option<i64> },
    NotFound,
    Error(Failed),
}

enum ResolvedRef {
    Percolate(Value),
    Terms {
        field: String,
        values: Vec<Value>,
    },
    IndexedShape(Value),
    Mlt {
        doc: Value,
        exclude: Option<(Vec<Step>, Value)>,
    },
}

#[allow(clippy::too_many_arguments)]
async fn fetch_doc_from_core(
    core: &Arc<ClusterCore>,
    me: &NodeId,
    base: &NodeHttpRequest,
    index: &str,
    id: &str,
    routing: Option<&str>,
    preference: Option<&str>,
    deadline: Instant,
) -> DocFetch {
    let mut params = Vec::new();
    if let Some(r) = routing {
        params.push(format!("routing={}", percent_encode(r)));
    }
    if let Some(p) = preference {
        params.push(format!("preference={}", percent_encode(p)));
    }
    let mut path = format!("/{}/_doc/{}", percent_encode(index), percent_encode(id));
    if !params.is_empty() {
        path.push('?');
        path.push_str(&params.join("&"));
    }
    let (selected_shards, preference) = match parse_preference_checked(preference) {
        Ok(parsed) => parsed,
        Err(err) => {
            return DocFetch::Error(error_body(
                err.status_code(),
                err.error_type(),
                &err.formatted_reason(),
            ));
        }
    };
    let local_fresh =
        crate::cluster::write_gate::local_fresh_for(core, &preference, deadline).await;
    let manager = core.leader_id();
    let (candidates, failed) = {
        let state = core.state();
        let mut nodes = Vec::new();
        let mut failed = None;
        let meta = state.index_by_name(index);
        if let Some(shards) = &selected_shards
            && let Some(meta) = meta
            && !shards.contains(&meta.shard_math().doc_shard(id, routing))
        {
            return DocFetch::Error(error_body(
                503,
                "no_shard_available_action_exception",
                "no node holds an in-sync copy",
            ));
        }
        let targets: Vec<UnitTarget> = if let Some(meta) = meta.filter(|m| m.is_split()) {
            let unit = meta.unit_of(id, routing);
            let unit_copies = unit_copies_of(meta, unit);
            vec![UnitTarget {
                index: unit_copies.name,
                shard: unit,
                split: true,
                primary: unit_copies.primary,
                in_sync: unit_copies.in_sync,
                unplaced: unit_copies.recovering.is_empty(),
            }]
        } else {
            copies_of(&state, Some(index))
                .into_iter()
                .map(|copy| UnitTarget {
                    unplaced: copy.is_unplaced(),
                    index: copy.name,
                    shard: 0,
                    split: false,
                    primary: copy.primary,
                    in_sync: copy.in_sync,
                })
                .collect()
        };
        let mut targets = targets;
        if let Some(meta) = meta.filter(|m| m.is_split()) {
            let unit = meta.unit_of(id, routing);
            if let Some(alloc) = meta.unit_allocation(unit) {
                targets[0].unplaced = alloc.primary.is_none()
                    && alloc.in_sync.is_empty()
                    && alloc.recovering.is_empty();
            }
        }
        if preference == SearchPreference::Default {
            match pick_read_node(
                &state,
                me,
                manager.as_ref(),
                &targets,
                0,
                &preference,
                local_fresh,
                |n| is_present(&state, n),
                &[],
            ) {
                ReadChoice::One(chosen) => nodes.push(chosen),
                ReadChoice::Spread => {}
                ReadChoice::Failed(status, kind, reason) => {
                    failed = Some(error_body(status, kind, &reason));
                }
            }
            for target in &targets {
                for node in &target.in_sync {
                    if is_present(&state, node) && !nodes.contains(node) {
                        nodes.push(node.clone());
                    }
                }
            }
            if nodes.is_empty() && failed.is_none() {
                nodes.push(me.clone());
            }
        } else {
            match pick_read_node(
                &state,
                me,
                manager.as_ref(),
                &targets,
                0,
                &preference,
                local_fresh,
                |n| is_present(&state, n),
                &[],
            ) {
                ReadChoice::One(chosen) => {
                    nodes.push(chosen);
                    if !matches!(
                        preference,
                        SearchPreference::OnlyLocal | SearchPreference::SearchReplica
                    ) {
                        let empty = BTreeMap::new();
                        let (more, _) = assign_unit_parts(
                            &targets,
                            &empty,
                            me,
                            &state.data_order,
                            0,
                            &preference,
                            |n| is_present(&state, n) && !nodes.contains(n),
                            selector_predicate(&state, me, manager.as_ref()),
                        );
                        for part in more {
                            if !nodes.contains(&part.node) {
                                nodes.push(part.node);
                            }
                        }
                    }
                }
                ReadChoice::Spread => {
                    failed = Some(error_body(
                        503,
                        "no_shard_available_action_exception",
                        "no node holds an in-sync copy",
                    ));
                }
                ReadChoice::Failed(status, kind, reason) => {
                    failed = Some(error_body(status, kind, &reason));
                }
            }
        }
        (nodes, failed)
    };
    if let Some(err) = failed {
        return DocFetch::Error(err);
    }
    let mut last_err = None;
    for node in candidates {
        let req = NodeHttpRequest {
            method: "GET".to_owned(),
            path: path.clone(),
            headers: clean_headers(base, None),
            node_identity: base.node_identity,
            body: Default::default(),
            timeout: ForwardingHandler::call_timeout(deadline).max(Duration::from_secs(1)),
        };
        match call_node_http(core, &node, req).await {
            Ok(answer) if (200..300).contains(&answer.status) => {
                let Ok(body) = serde_json::from_slice::<Value>(&answer.body) else {
                    return DocFetch::Error(error_body(
                        500,
                        "illegal_state_exception",
                        "the fetched document could not be read",
                    ));
                };
                if body.get("found") != Some(&Value::Bool(true)) {
                    return DocFetch::NotFound;
                }
                let version = body.get("_version").and_then(Value::as_i64);
                let Some(source) = body.get("_source").cloned() else {
                    return DocFetch::NotFound;
                };
                return DocFetch::Found { source, version };
            }
            Ok(answer) if answer.status == 404 => return DocFetch::NotFound,
            Ok(answer) if answer.status == 503 || answer.status == 429 => {
                last_err = Some(parse_error_body(answer.status, &answer.body));
            }
            Ok(answer) => return DocFetch::Error(parse_error_body(answer.status, &answer.body)),
            Err(err) => {
                last_err = Some(error_body(503, &err.error_type, &err.reason));
            }
        }
    }
    DocFetch::Error(last_err.unwrap_or_else(|| {
        error_body(
            503,
            "no_shard_available_action_exception",
            "no node holds an in-sync copy",
        )
    }))
}

impl ForwardingHandler {
    /// Resolves cross-node document references in `body` before the query step runs.
    /// Returns `Ok(None)` when the body did not change.
    pub(super) async fn resolve_doc_refs(
        &self,
        base: &NodeHttpRequest,
        names: &[String],
        body: &[u8],
        deadline: Instant,
        sec: Option<&quorix_common::SecurityContext>,
    ) -> Result<Option<Vec<u8>>, Failed> {
        let remaining = Arc::new(AtomicUsize::new(MAX_DOC_REFS_PER_REQUEST));
        let permits = Arc::new(Semaphore::new(MAX_CONCURRENT_REF_FETCHES));
        self.resolve_doc_refs_inner(base, names, body, deadline, remaining, permits, sec)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn resolve_doc_refs_inner(
        &self,
        base: &NodeHttpRequest,
        names: &[String],
        body: &[u8],
        deadline: Instant,
        remaining: Arc<AtomicUsize>,
        permits: Arc<Semaphore>,
        sec: Option<&quorix_common::SecurityContext>,
    ) -> Result<Option<Vec<u8>>, Failed> {
        if !may_have_doc_refs(body) {
            return Ok(None);
        }
        let Ok(mut doc) = serde_json::from_slice::<Value>(body) else {
            return Ok(None);
        };
        let resolve_index = |raw: &str| {
            self.engine
                .resolve_search_targets(Some(raw), true, true)
                .ok()
                .and_then(|resolved| match resolved.indices.as_slice() {
                    [only] => Some(only.clone()),
                    _ => None,
                })
        };
        let mut collector = Collector::default();
        let mut path = Vec::new();
        collector.walk_search_body(&doc, &mut path, names, &resolve_index, &remaining, 0)?;
        if collector.refs.is_empty() && collector.skip_mlt.is_empty() {
            return Ok(None);
        }
        for skip_path in &collector.skip_mlt {
            if let Some(slot) = value_at_mut(&mut doc, skip_path) {
                *slot = json!({"doc": {}});
            }
        }
        let mut set = JoinSet::new();
        let mut query_refs = Vec::new();
        for (slot, item) in collector.refs.into_iter().enumerate() {
            match item.req {
                RefRequest::TermsQuery { .. } => query_refs.push((slot, item)),
                req => {
                    let core = Arc::clone(&self.core);
                    let me = self.me().clone();
                    let engine = Arc::clone(&self.engine);
                    let base = base.clone();
                    let permits = Arc::clone(&permits);
                    let names = names.to_vec();
                    let ref_path = item.path;
                    set.spawn(async move {
                        let _permit = permits.acquire_owned().await.map_err(|_| {
                            error_body(500, "task_cancelled_exception", "fetch semaphore closed")
                        })?;
                        let resolved =
                            resolve_doc_ref_one(&core, &me, &engine, &base, &names, req, deadline)
                                .await?;
                        Ok::<_, Failed>((slot, ref_path, resolved))
                    });
                }
            }
        }
        let mut fetched: Vec<(usize, Vec<Step>, ResolvedRef)> = Vec::new();
        while let Some(joined) = set.join_next().await {
            let outcome = joined.map_err(|_| {
                error_body(
                    500,
                    "task_cancelled_exception",
                    "document reference fetch aborted",
                )
            })??;
            fetched.push(outcome);
        }
        for (slot, item) in query_refs {
            let RefRequest::TermsQuery {
                field,
                index,
                query,
                path: lookup_path,
                bitmap,
            } = item.req
            else {
                continue;
            };
            let resolved = self
                .resolve_terms_query(
                    base,
                    &field,
                    &index,
                    query,
                    &lookup_path,
                    bitmap,
                    deadline,
                    Arc::clone(&remaining),
                    Arc::clone(&permits),
                    sec,
                )
                .await?;
            fetched.push((slot, item.path, resolved));
        }
        fetched.sort_by_key(|(slot, _, _)| *slot);

        let mut excludes_by_clause: BTreeMap<usize, (Vec<Step>, Vec<Value>)> = BTreeMap::new();
        for (slot, ref_path, resolved) in fetched {
            match resolved {
                ResolvedRef::Percolate(source) => {
                    if let Some(Value::Object(spec)) = value_at_mut(&mut doc, &ref_path) {
                        for key in ["index", "id", "routing", "preference", "version"] {
                            spec.remove(key);
                        }
                        spec.insert("document".to_owned(), source);
                    }
                }
                ResolvedRef::Terms { field, values } => {
                    if let Some(Value::Object(terms)) = value_at_mut(&mut doc, &ref_path) {
                        terms.remove("value_type");
                        terms.insert(field, Value::Array(values));
                    }
                }
                ResolvedRef::IndexedShape(shape) => {
                    if let Some(Value::Object(obj)) = value_at_mut(&mut doc, &ref_path) {
                        obj.remove("indexed_shape");
                        obj.insert("shape".to_owned(), shape);
                    }
                }
                ResolvedRef::Mlt {
                    doc: mlt_doc,
                    exclude,
                } => {
                    if let Some(item_slot) = value_at_mut(&mut doc, &ref_path) {
                        *item_slot = json!({"doc": mlt_doc});
                    }
                    if let Some((clause_path, clause)) = exclude {
                        excludes_by_clause
                            .entry(slot)
                            .or_insert_with(|| (clause_path, Vec::new()))
                            .1
                            .push(clause);
                    }
                }
            }
        }
        // Apply `must_not` wrappers deepest-path-first so parent paths stay valid.
        let mut grouped: Vec<(Vec<Step>, Vec<Value>)> = Vec::new();
        for (_, (clause_path, clauses)) in excludes_by_clause {
            if let Some((_, existing)) = grouped.iter_mut().find(|(p, _)| *p == clause_path) {
                existing.extend(clauses);
            } else {
                grouped.push((clause_path, clauses));
            }
        }
        grouped.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        for (clause_path, excludes) in grouped {
            if let Some(Value::Object(map)) = value_at_mut(&mut doc, &clause_path) {
                let inner = Value::Object(std::mem::take(map));
                map.insert(
                    "bool".to_owned(),
                    json!({"must": [inner], "must_not": excludes}),
                );
            }
        }
        Ok(serde_json::to_vec(&doc).ok())
    }

    #[allow(clippy::too_many_arguments)]
    async fn resolve_terms_query(
        &self,
        base: &NodeHttpRequest,
        field: &str,
        index: &str,
        inner_query: Value,
        path: &str,
        bitmap: bool,
        deadline: Instant,
        remaining: Arc<AtomicUsize>,
        permits: Arc<Semaphore>,
        sec: Option<&quorix_common::SecurityContext>,
    ) -> Result<ResolvedRef, Failed> {
        let wrapped = serde_json::to_vec(&json!({"query": inner_query})).unwrap_or_default();
        let resolved_inner = Box::pin(self.resolve_doc_refs_inner(
            base,
            std::slice::from_ref(&index.to_owned()),
            &wrapped,
            deadline,
            remaining,
            Arc::clone(&permits),
            sec,
        ))
        .await?;
        let inner_query = match resolved_inner {
            Some(bytes) => serde_json::from_slice::<Value>(&bytes)
                .ok()
                .and_then(|v| v.get("query").cloned())
                .unwrap_or(inner_query),
            None => inner_query,
        };
        let max_terms = self.engine.max_terms_count(&[index.to_owned()]);
        let fetch_size = max_terms.min(MAX_LOOKUP_HITS);
        let search_body = serde_json::to_vec(&json!({
            "query": inner_query,
            "size": fetch_size,
            "track_total_hits": fetch_size + 1,
            "_source": true,
        }))
        .unwrap_or_default();
        let (single, copies) = {
            let state = self.core.state();
            let copies = copies_of(&state, Some(index));
            let check = if any_split(&state, &copies) {
                copies_for_all_units(&state, &copies)
            } else {
                copies.clone()
            };
            let node = read_node(
                self.me(),
                &check,
                &state.data_order,
                0,
                |n| is_present(&state, n),
                &[],
            );
            (node, copies)
        };
        let reply_bytes = match single {
            Some(node) => {
                let _permit = permits.acquire_owned().await.map_err(|_| {
                    error_body(500, "task_cancelled_exception", "fetch semaphore closed")
                })?;
                let req = NodeHttpRequest {
                    method: "POST".to_owned(),
                    path: format!("/{}/_search", percent_encode(index)),
                    headers: clean_headers(base, Some("application/json")),
                    node_identity: base.node_identity,
                    body: search_body.into(),
                    timeout: Self::call_timeout(deadline).max(Duration::from_secs(1)),
                };
                match call_node_http(&self.core, &node, req).await {
                    Ok(answer) if (200..300).contains(&answer.status) => answer.body.to_vec(),
                    Ok(answer) => return Err(parse_error_body(answer.status, &answer.body)),
                    Err(err) => return Err(error_body(503, &err.error_type, &err.reason)),
                }
            }
            None => {
                let sub = Search {
                    expr: Some(index.to_owned()),
                    params: BTreeMap::new(),
                    body: search_body,
                };
                match Box::pin(self.search_in_steps(base, &sub, &copies, sec)).await {
                    Some(Ok(rendered)) => rendered.response(),
                    Some(Err(err)) => return Err(err),
                    None => {
                        return Err(error_body(
                            400,
                            "illegal_argument_exception",
                            "terms lookup query cannot span these nodes",
                        ));
                    }
                }
            }
        };
        let body: Value = serde_json::from_slice(&reply_bytes).map_err(|_| {
            error_body(
                500,
                "illegal_state_exception",
                "terms lookup search response could not be read",
            )
        })?;
        let total = body
            .get("hits")
            .and_then(|h| h.get("total"))
            .and_then(|t| t.get("value"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if total > fetch_size as u64 {
            return Err(error_body(
                400,
                "illegal_argument_exception",
                &format!(
                    "Terms lookup subquery total hits [{total}] exceed fetch limit [{fetch_size}]; filter may be incomplete."
                ),
            ));
        }
        let mut values = Vec::new();
        if let Some(hits) = body
            .get("hits")
            .and_then(|h| h.get("hits"))
            .and_then(Value::as_array)
        {
            for hit in hits {
                if let Some(src) = hit.get("_source")
                    && let Ok(bytes) = serde_json::to_vec(src)
                {
                    values.extend(quorix_http::extract_terms_json(&bytes, path));
                }
            }
        }
        let values = finalize_terms_values(values, bitmap, max_terms)?;
        Ok(ResolvedRef::Terms {
            field: field.to_owned(),
            values,
        })
    }
}

fn finalize_terms_values(
    mut values: Vec<Value>,
    bitmap: bool,
    max_terms: usize,
) -> Result<Vec<Value>, Failed> {
    if bitmap {
        let [Value::String(encoded)] = values.as_slice() else {
            return Err(error_body(
                400,
                "illegal_argument_exception",
                "Invalid value for bitmap type: Expected a single base64 encoded serialized bitmap.",
            ));
        };
        values = quorix_http::decode_terms_bitmap(encoded)
            .map_err(|err| error_body(err.status_code(), err.error_type(), &err.to_string()))?;
    }
    if values.len() > max_terms {
        return Err(error_body(
            400,
            "illegal_argument_exception",
            &format!(
                "The number of terms [{}] used in the Terms Query request has exceeded the allowed maximum of [{max_terms}]. This maximum can be set by changing the [index.max_terms_count] index level setting.",
                values.len()
            ),
        ));
    }
    Ok(values)
}

async fn resolve_doc_ref_one(
    core: &Arc<ClusterCore>,
    me: &NodeId,
    engine: &Arc<quorix_http::SingleNodeEngine>,
    base: &NodeHttpRequest,
    names: &[String],
    req: RefRequest,
    deadline: Instant,
) -> Result<ResolvedRef, Failed> {
    match req {
        RefRequest::Percolate {
            index,
            id,
            routing,
            preference,
        } => match fetch_doc_from_core(
            core,
            me,
            base,
            &index,
            &id,
            routing.as_deref(),
            preference.as_deref(),
            deadline,
        )
        .await
        {
            DocFetch::Found { source, .. } => Ok(ResolvedRef::Percolate(source)),
            DocFetch::NotFound => Err(error_body(
                404,
                "resource_not_found_exception",
                &format!("indexed document [{index}/{id}] couldn't be found"),
            )),
            DocFetch::Error(err) => Err(err),
        },
        RefRequest::TermsId {
            field,
            index,
            id,
            path,
            routing,
            bitmap,
        } => {
            let mut values = Vec::new();
            match fetch_doc_from_core(
                core,
                me,
                base,
                &index,
                &id,
                routing.as_deref(),
                None,
                deadline,
            )
            .await
            {
                DocFetch::Found { source, .. } => {
                    if let Ok(bytes) = serde_json::to_vec(&source) {
                        values = quorix_http::extract_terms_json(&bytes, &path);
                    }
                }
                DocFetch::NotFound => {}
                DocFetch::Error(err) => return Err(err),
            }
            let max_terms = engine.max_terms_count(&[index]);
            let values = finalize_terms_values(values, bitmap, max_terms)?;
            Ok(ResolvedRef::Terms { field, values })
        }
        RefRequest::IndexedShape {
            index,
            id,
            path,
            routing,
        } => match fetch_doc_from_core(
            core,
            me,
            base,
            &index,
            &id,
            routing.as_deref(),
            None,
            deadline,
        )
        .await
        {
            DocFetch::Found { source, .. } => {
                let Some(shape) = at_dotted_path(&source, &path).cloned() else {
                    return Err(error_body(
                        500,
                        "illegal_state_exception",
                        &format!("Shape with name [{id}] found but missing {path} field"),
                    ));
                };
                Ok(ResolvedRef::IndexedShape(shape))
            }
            DocFetch::NotFound => Err(error_body(
                400,
                "illegal_argument_exception",
                &format!("Shape with ID [{id}] not found"),
            )),
            DocFetch::Error(err) => Err(err),
        },
        RefRequest::Mlt {
            target,
            id,
            routing,
            expected_version,
            record_exclude,
            clause_path,
        } => {
            let doc = match fetch_doc_from_core(
                core,
                me,
                base,
                &target,
                &id,
                routing.as_deref(),
                None,
                deadline,
            )
            .await
            {
                DocFetch::Found { source, version }
                    if expected_version.is_none_or(|want| version == Some(want)) =>
                {
                    source
                }
                DocFetch::Found { .. } | DocFetch::NotFound => json!({}),
                DocFetch::Error((401 | 403, _)) => json!({}),
                DocFetch::Error(err) => return Err(err),
            };
            let exclude = (record_exclude && names.contains(&target)).then(|| {
                (
                    clause_path,
                    json!({"bool": {"filter": [
                        {"term": {"_index": target}},
                        {"ids": {"values": [id]}},
                    ]}}),
                )
            });
            Ok(ResolvedRef::Mlt { doc, exclude })
        }
        RefRequest::TermsQuery { .. } => unreachable!("handled separately"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect(body: Value, names: &[&str]) -> Result<Collector, Failed> {
        let names: Vec<String> = names.iter().map(|s| (*s).to_owned()).collect();
        let remaining = AtomicUsize::new(MAX_DOC_REFS_PER_REQUEST);
        let mut collector = Collector::default();
        let mut path = Vec::new();
        collector.walk_search_body(
            &body,
            &mut path,
            &names,
            &|raw| Some(raw.to_owned()),
            &remaining,
            0,
        )?;
        Ok(collector)
    }

    #[test]
    fn marker_check_skips_plain_queries() {
        assert!(!may_have_doc_refs(br#"{"query":{"match":{"title":"hi"}}}"#));
        assert!(may_have_doc_refs(
            br#"{"query":{"percolate":{"field":"q","index":"d","id":"1"}}}"#
        ));
        assert!(may_have_doc_refs(
            br#"{"query":{"terms":{"k":{"index":"i","id":"1","path":"tags"}}}}"#
        ));
        assert!(may_have_doc_refs(
            br#"{"query":{"more_like_this":{"like":[{"_index":"i","_id":"1"}]}}}"#
        ));
        assert!(may_have_doc_refs(
            br#"{"query":{"geo_shape":{"g":{"indexed_shape":{"index":"s","id":"1"}}}}}"#
        ));
    }

    #[test]
    fn collector_ignores_document_content_params_scripts_and_plain_aggs() {
        let poison = json!({
            "terms": {"x": {"index": "secret", "path": "p", "id": "1"}}
        });
        let poison_mlt = json!({
            "more_like_this": {"like": [{"_index": "secret", "_id": "2"}]}
        });
        let body = json!({
            "query": {
                "bool": {
                    "must": [
                        {"percolate": {"field": "q", "document": poison}},
                        {"percolate": {"field": "q", "documents": [poison_mlt]}},
                        {"more_like_this": {"like": [{"doc": poison}]}},
                        {"script_score": {
                            "query": {"match_all": {}},
                            "script": {"source": "1", "params": {"nested": poison}}
                        }}
                    ]
                }
            },
            "script_fields": {"f": {"script": {"source": "1", "params": {"p": poison}}}},
            "params": {"p": poison_mlt},
            "aggs": {"t": {"terms": {"field": "f", "meta": poison}}}
        });
        let found = collect(body, &["a"]).unwrap();
        assert!(found.refs.is_empty(), "unexpected refs: {:?}", found.refs);
        assert!(found.skip_mlt.is_empty());
    }

    #[test]
    fn collector_finds_all_positive_query_positions() {
        let lookup = |id: &str| json!({"terms": {"k": {"index": "ref", "id": id, "path": "t"}}});
        let body = json!({
            "query": {
                "bool": {
                    "must": [lookup("1")],
                    "filter": [
                        {"knn": {"vec": {"vector": [1.0], "k": 2, "filter": lookup("2")}}},
                        {"neural": {"vec": {"query_text": "hi", "filter": lookup("3")}}},
                        {"nested": {"path": "n", "query": lookup("4")}},
                        {"has_child": {"type": "c", "query": lookup("5")}},
                        {"has_parent": {"parent_type": "p", "query": lookup("6")}},
                        {"pinned": {"ids": ["1"], "organic": lookup("7")}},
                        {"function_score": {"query": lookup("8"), "functions": [{"filter": lookup("9")}]}},
                        {"script_score": {"query": lookup("10"), "script": {"source": "1"}}},
                        {"span_multi": {"match": lookup("11")}},
                        {"hybrid": {"queries": [lookup("12")], "filter": lookup("13")}},
                        {"geo_shape": {"g": {"indexed_shape": {"index": "s", "id": "14"}}}}
                    ]
                }
            },
            "post_filter": lookup("15"),
            "rescore": {"query": {"rescore_query": lookup("16")}},
            "sort": [{"n.k": {"nested": {"path": "n", "filter": lookup("17")}}}],
            "highlight": {"highlight_query": lookup("18")},
            "aggs": {
                "f": {"filter": lookup("19")},
                "fs": {"filters": {"filters": {"a": lookup("20")}}},
                "sig": {"significant_terms": {"field": "x", "background_filter": lookup("21")}},
                "adj": {"adjacency_matrix": {"filters": {"a": lookup("22")}}}
            }
        });
        let found = collect(body, &["a"]).unwrap();
        assert_eq!(found.refs.len(), 22);
    }

    #[test]
    fn collector_enforces_max_doc_refs_per_request() {
        let clauses: Vec<Value> = (0..=MAX_DOC_REFS_PER_REQUEST)
            .map(|i| json!({"terms": {"k": {"index": "ref", "id": i.to_string(), "path": "t"}}}))
            .collect();
        let body = json!({"query": {"bool": {"filter": clauses}}});
        let err = collect(body, &["a"])
            .err()
            .expect("should reject over limit");
        assert_eq!(err.0, 400);
    }

    #[test]
    fn collector_rejects_queries_deeper_than_max_depth() {
        let mut q = json!({"match_all": {}});
        for _ in 0..=MAX_DEPTH {
            q = json!({"bool": {"must": q}});
        }
        let body = json!({"query": q});
        let (status, err) = collect(body, &["a"]).err().expect("must reject deep query");
        assert_eq!(status, 400);
        assert_eq!(err["error"]["type"], "parsing_exception");
        assert_eq!(
            err["error"]["reason"],
            format!("JSON nesting depth exceeded maximum ({MAX_DEPTH})")
        );
    }

    #[test]
    fn dotted_path_reads_nested_object() {
        let doc = json!({"a": {"b": {"type": "point", "coordinates": [1, 2]}}});
        let found = at_dotted_path(&doc, "a.b").unwrap();
        assert_eq!(found["type"], "point");
        assert!(at_dotted_path(&doc, "a.missing").is_none());
    }

    #[test]
    fn clean_headers_keeps_auth_and_drops_step_headers() {
        let base = NodeHttpRequest {
            method: "POST".to_owned(),
            path: "/_search".to_owned(),
            headers: vec![
                ("authorization".to_owned(), "Bearer tok".to_owned()),
                (STEP_HEADER.to_owned(), "query".to_owned()),
                (PEER_HEADER.to_owned(), "node-1".to_owned()),
                ("content-length".to_owned(), "12".to_owned()),
            ],
            body: Default::default(),
            timeout: Duration::from_secs(5),
            node_identity: false,
        };
        let cleaned = clean_headers(&base, Some("application/json"));
        assert!(
            cleaned
                .iter()
                .any(|(k, v)| k == "authorization" && v == "Bearer tok")
        );
        assert!(
            !cleaned
                .iter()
                .any(|(k, _)| k == STEP_HEADER || k == PEER_HEADER)
        );
        assert!(!cleaned.iter().any(|(k, _)| k == "content-length"));
        assert!(
            cleaned
                .iter()
                .any(|(k, v)| k == "content-type" && v == "application/json")
        );
    }
}
