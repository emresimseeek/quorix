//! A search over indices that live on several nodes, in two steps. Every node runs the query
//! step over its own indices and keeps the segments it read; the node that received the request
//! merges what they found and fetches only the hits that won.
//!
//! This module has the messages of the two steps, the contexts that a data node holds between
//! them and the merge. The calls between the nodes are made by the cluster side.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use quorix_common::{OsRng, QuorixError, QuorixResult, QuorixRng, Tenant};
use quorix_query::{TotalHits, TotalHitsRelation, TrackTotalHits};
use quorix_search::{SortSpec, SortValue, compare_sort_value, effective_sort_specs};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use crate::aggs_over_nodes::AggsReply;

/// Header that makes a `_search` of another node one step of its search: `query`, `scroll` or
/// `fetch`.
pub const STEP_HEADER: &str = "x-quorix-search-step";
/// Header with the id of the node that asks. The receiving node sets it from the connection.
pub const PEER_HEADER: &str = "x-quorix-peer-node";

/// Contexts that a node holds at the same time. Each one keeps segments alive.
pub const MAX_CONTEXTS: usize = 1024;

/// The query step: the request as the client wrote it, over some of its indices.
#[derive(Debug, Serialize, Deserialize)]
pub struct QueryStep {
    /// The request body.
    pub body: String,
    /// The indices this node answers for, out of those the expression of the path names.
    pub indices: Vec<String>,
    /// Whether the whole search has more than one index, which changes how values are shown.
    pub several: bool,
    /// `include_named_queries_score`.
    #[serde(default)]
    pub named_scores: bool,
    /// The moment that `now` stands for on every node, in milliseconds since the epoch.
    pub now: i64,
}

/// The query step of a later page of a scroll, on the context that the first query step opened.
#[derive(Debug, Serialize, Deserialize)]
pub struct ScrollStep {
    /// Id given by the first query step.
    pub id: String,
    /// The new time to keep the context, when the request names one.
    #[serde(default)]
    pub keep_alive: Option<String>,
}

/// The fetch step: the hits of one context that won, by their place in the query answer. An
/// empty list only frees the context.
#[derive(Debug, Serialize, Deserialize)]
pub struct FetchStep {
    /// Id given by the query step.
    pub context: String,
    /// Places in [`QueryReply::hits`].
    pub hits: Vec<u32>,
}

/// A sort value with every bit kept.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum WireValue {
    /// Score, as bits.
    S(u32),
    /// Document number.
    D(u32),
    /// Signed integer.
    I(i64),
    /// Unsigned integer.
    U(u64),
    /// Float, as bits.
    F(u64),
    /// Boolean.
    B(bool),
    /// Keyword.
    K(String),
    /// No value.
    M,
}

impl From<&SortValue> for WireValue {
    fn from(value: &SortValue) -> Self {
        match value {
            SortValue::Score(v) => Self::S(v.to_bits()),
            SortValue::Doc(v) => Self::D(*v),
            SortValue::I64(v) => Self::I(*v),
            SortValue::U64(v) => Self::U(*v),
            SortValue::F64(v) => Self::F(v.to_bits()),
            SortValue::Bool(v) => Self::B(*v),
            SortValue::Keyword(v) => Self::K(v.clone()),
            SortValue::Missing => Self::M,
        }
    }
}

impl From<WireValue> for SortValue {
    fn from(value: WireValue) -> Self {
        match value {
            WireValue::S(v) => Self::Score(f32::from_bits(v)),
            WireValue::D(v) => Self::Doc(v),
            WireValue::I(v) => Self::I64(v),
            WireValue::U(v) => Self::U64(v),
            WireValue::F(v) => Self::F64(f64::from_bits(v)),
            WireValue::B(v) => Self::Bool(v),
            WireValue::K(v) => Self::Keyword(v),
            WireValue::M => Self::Missing,
        }
    }
}

/// One hit of the query step.
#[derive(Debug, Serialize, Deserialize)]
pub struct WireHit {
    /// Index of the hit.
    pub index: String,
    /// Score, as bits.
    pub score: u32,
    /// Sort values.
    pub sort: Vec<WireValue>,
    /// Group of a collapsed search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<Vec<u8>>,
}

/// Suggestions produced by one node during a query step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuggestStepReply {
    /// Suggestions keyed by suggester name.
    pub suggest: std::collections::BTreeMap<String, Vec<quorix_search::SuggestResultEntry>>,
    /// Phrase suggester cutoffs keyed by suggester name.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub cutoffs: std::collections::BTreeMap<String, f64>,
    /// Pre-projected `_source` JSON objects for completion hits, keyed by `index\0id`.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub sources: std::collections::BTreeMap<String, String>,
}

/// What the query step of one node found.
#[derive(Debug, Serialize, Deserialize)]
pub struct QueryReply {
    /// Id of the context that holds the hits; none when there is nothing to fetch.
    pub context: Option<String>,
    /// Id of the scroll context that this node keeps for the following pages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scroll: Option<String>,
    /// The best `from + size` hits, best first.
    pub hits: Vec<WireHit>,
    /// Number of matches.
    pub total: u64,
    /// Whether `total` is a lower bound.
    pub total_is_lower: bool,
    /// Best score, as bits.
    pub max_score: Option<u32>,
    /// The deadline of the request was reached.
    pub timed_out: bool,
    /// The `_shards` object of these indices.
    pub shards: Box<RawValue>,
    /// The `profile.shards` entries of these indices.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<Vec<serde_json::Value>>,
    /// The aggregations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aggs: Option<AggsReply>,
    /// The suggestions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggest: Option<SuggestStepReply>,
}

impl QueryReply {
    /// Writes the answer: its JSON, and after it the bytes of the partial aggregations.
    ///
    /// # Errors
    ///
    /// The JSON could not be written.
    pub fn write(&self, out: &mut Vec<u8>) -> serde_json::Result<()> {
        serde_json::to_writer(&mut *out, self)?;
        if let Some(aggs) = &self.aggs {
            out.extend_from_slice(&aggs.partial);
        }
        Ok(())
    }

    /// Reads what [`Self::write`] wrote.
    ///
    /// # Errors
    ///
    /// The bytes are not such an answer.
    pub fn read(bytes: &[u8]) -> serde_json::Result<Self> {
        let mut stream = serde_json::Deserializer::from_slice(bytes).into_iter::<Self>();
        let mut reply = match stream.next() {
            Some(reply) => reply?,
            None => return Err(serde::de::Error::custom("the answer is empty")),
        };
        let rest = &bytes[stream.byte_offset()..];
        match &mut reply.aggs {
            Some(aggs) => aggs.partial = rest.to_vec(),
            None if rest.is_empty() => {}
            None => return Err(serde::de::Error::custom("bytes are left over")),
        }
        Ok(reply)
    }
}

/// The hits of a fetch step, each one as it appears in the answer.
#[derive(Debug, Serialize, Deserialize)]
pub struct FetchReply {
    /// Hits in the order they were asked for.
    pub hits: Vec<Box<RawValue>>,
    /// The value of the collapse field of every hit, `null` for none.
    #[serde(default)]
    pub groups: Vec<serde_json::Value>,
}

/// Reads a message of another node.
///
/// # Errors
///
/// The bytes are not such a message.
pub fn decode<'a, T: Deserialize<'a>>(bytes: &'a [u8]) -> QuorixResult<T> {
    serde_json::from_slice(bytes).map_err(|err| QuorixError::IllegalArgument {
        reason: format!("a search message of another node could not be read: {err}"),
    })
}

/// Contexts of query steps that wait for their fetch step.
///
/// A context belongs to the user and the node that opened it. It is gone after the fetch, or
/// after its time, so that a node that dies leaves no segments held.
#[derive(Debug)]
pub struct Contexts<T> {
    held: Mutex<hashbrown::HashMap<u128, Held<T>>>,
}

#[derive(Debug)]
struct Held<T> {
    user: String,
    tenant: Tenant,
    security_epoch: u64,
    node: String,
    expires: Instant,
    value: T,
}

impl<T> Default for Contexts<T> {
    fn default() -> Self {
        Self {
            held: Mutex::new(hashbrown::HashMap::new()),
        }
    }
}

/// Identity and cluster scope that owns a held search context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextOwner<'a> {
    /// Authenticated username.
    pub user: &'a str,
    /// Multi-tenancy scope.
    pub tenant: &'a Tenant,
    /// Security epoch at query time.
    pub security_epoch: u64,
    /// Peer node id that opened the context.
    pub node: &'a str,
}

impl<T> Contexts<T> {
    fn lock(&self) -> MutexGuard<'_, hashbrown::HashMap<u128, Held<T>>> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Holds `value` until it is taken or `keep` has passed. Returns its id.
    ///
    /// # Errors
    ///
    /// The node holds as many contexts as it may.
    pub fn open(
        &self,
        owner: ContextOwner<'_>,
        keep: Duration,
        now: Instant,
        value: T,
    ) -> QuorixResult<String> {
        let mut bytes = [0u8; 16];
        OsRng::new().fill_bytes(&mut bytes);
        let id = u128::from_le_bytes(bytes);
        let expired;
        {
            let mut held = self.lock();
            expired = take_expired(&mut held, now);
            if held.len() >= MAX_CONTEXTS {
                return Err(QuorixError::RejectedExecution {
                    reason: format!(
                        "too many open search contexts on this node, the limit is [{MAX_CONTEXTS}]"
                    ),
                });
            }
            held.insert(
                id,
                Held {
                    user: owner.user.to_owned(),
                    tenant: owner.tenant.clone(),
                    security_epoch: owner.security_epoch,
                    node: owner.node.to_owned(),
                    expires: now + keep,
                    value,
                },
            );
        }
        // Segments are let go outside the lock.
        drop(expired);
        Ok(format!("{id:032x}"))
    }

    /// Takes the context `id` of `owner` out.
    ///
    /// # Errors
    ///
    /// There is no such context; the answer is the same when it belongs to somebody else or the
    /// security epoch or tenant changed.
    pub fn take(&self, id: &str, owner: ContextOwner<'_>, now: Instant) -> QuorixResult<T> {
        let missing = || QuorixError::ResourceNotFound {
            resource_type: "search_context".to_owned(),
            reason: format!("No search context found for id [{id}]"),
            resource_id: id.to_owned(),
        };
        let number = u128::from_str_radix(id, 16).map_err(|_| missing())?;
        let mut held = self.lock();
        let owned = held.get(&number).is_some_and(|h| {
            h.user == owner.user
                && h.tenant == *owner.tenant
                && h.security_epoch == owner.security_epoch
                && h.node == owner.node
                && h.expires > now
        });
        if !owned {
            return Err(missing());
        }
        held.remove(&number).map(|h| h.value).ok_or_else(missing)
    }

    /// Frees the contexts whose time has passed.
    pub fn sweep(&self, now: Instant) {
        let expired = take_expired(&mut self.lock(), now);
        drop(expired);
    }

    /// Contexts held now.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lock().len()
    }

    /// Whether none is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn take_expired<T>(held: &mut hashbrown::HashMap<u128, Held<T>>, now: Instant) -> Vec<Held<T>> {
    held.extract_if(|_, h| h.expires <= now)
        .map(|(_, h)| h)
        .collect()
}

/// How the answers of the query steps are put together.
#[derive(Debug, Clone)]
pub struct MergeSpec {
    /// Hits to skip.
    pub from: usize,
    /// Hits to return.
    pub size: usize,
    /// Sort of the request; empty sorts by score.
    pub sort: Vec<SortSpec>,
    /// Whether scores order the hits although the request has a sort.
    pub rescored: bool,
    /// Where counting stops.
    pub track_total_hits: TrackTotalHits,
    /// Most hits to count and return.
    pub terminate_after: Option<u64>,
}

/// One hit that won: the node by its place in the answers, and the place in its answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Winner {
    /// Which answer.
    pub part: usize,
    /// Which hit of it.
    pub hit: u32,
}

/// The merged query steps.
#[derive(Debug, PartialEq)]
pub struct Merged {
    /// The page, in order.
    pub page: Vec<Winner>,
    /// Matches of all nodes.
    pub total: TotalHits,
    /// Best score.
    pub max_score: Option<f32>,
    /// Some node reached the deadline.
    pub timed_out: bool,
    /// `terminate_after` cut the result.
    pub terminated_early: bool,
}

fn compare_scores_desc(a: f32, b: f32) -> Ordering {
    // Treat all NaN payloads as equal and sort them after real scores so reply order and
    // payload bits never change the merged page.
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.total_cmp(&a),
    }
}

/// Puts the answers together. `order` lists every index of the search in the order of the
/// request; hits with equal values keep that order, then the order of their node, so the result
/// does not depend on which node answered first.
#[must_use]
pub fn merge(spec: &MergeSpec, order: &[String], replies: &[&QueryReply]) -> Merged {
    let position: hashbrown::HashMap<&str, usize> = order
        .iter()
        .enumerate()
        .map(|(at, name)| (name.as_str(), at))
        .collect();
    let specs = effective_sort_specs(&spec.sort);
    let by_score = spec.sort.is_empty() || spec.rescored;
    struct Entry<'a> {
        winner: Winner,
        index: usize,
        score: f32,
        sort: Vec<SortValue>,
        group: Option<&'a [u8]>,
    }
    let mut entries: Vec<Entry<'_>> = Vec::new();
    for (part, reply) in replies.iter().enumerate() {
        for (at, hit) in reply.hits.iter().enumerate() {
            entries.push(Entry {
                winner: Winner {
                    part,
                    hit: u32::try_from(at).unwrap_or(u32::MAX),
                },
                index: position
                    .get(hit.index.as_str())
                    .copied()
                    .unwrap_or(usize::MAX),
                score: f32::from_bits(hit.score),
                sort: hit.sort.iter().cloned().map(SortValue::from).collect(),
                group: hit.group.as_deref(),
            });
        }
    }
    // Stable: inside one index the order of its node stays.
    entries.sort_by_key(|e| e.index);
    entries.sort_by(|a, b| {
        if by_score {
            return compare_scores_desc(a.score, b.score);
        }
        a.sort
            .iter()
            .zip(&b.sort)
            .zip(&specs)
            .map(|((x, y), spec)| compare_sort_value(x, y, spec))
            .find(|ord| *ord != Ordering::Equal)
            .unwrap_or(Ordering::Equal)
    });
    let mut seen: HashSet<&[u8]> = HashSet::new();
    entries.retain(|e| e.group.is_none_or(|group| seen.insert(group)));

    let mut total = TotalHits {
        value: 0,
        relation: TotalHitsRelation::Eq,
    };
    for reply in replies {
        total.value = total.value.saturating_add(reply.total);
        if reply.total_is_lower {
            total.relation = TotalHitsRelation::Gte;
        }
    }
    if let TrackTotalHits::Count(limit) = spec.track_total_hits
        && total.value > limit
    {
        total.value = limit;
        total.relation = TotalHitsRelation::Gte;
    }
    let mut terminated_early = false;
    let mut size = spec.size;
    if let Some(limit) = spec.terminate_after.filter(|&limit| limit > 0)
        && (total.value > limit || entries.len().saturating_sub(spec.from) as u64 > limit)
    {
        total.value = total.value.min(limit);
        size = size.min(usize::try_from(limit).unwrap_or(usize::MAX));
        terminated_early = true;
    }
    let max_score = replies
        .iter()
        .filter_map(|r| r.max_score.map(f32::from_bits))
        .reduce(f32::max);
    Merged {
        page: entries
            .into_iter()
            .skip(spec.from)
            .take(size)
            .map(|e| e.winner)
            .collect(),
        total,
        max_score,
        timed_out: replies.iter().any(|r| r.timed_out),
        terminated_early,
    }
}
