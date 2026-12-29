//! A search over indices that live on several nodes, in two steps. Every node runs the query
//! step over its own indices and keeps the segments it read; the node that received the request
//! merges what they found and fetches only the hits that won.
//!
//! This module has the messages of the two steps, the contexts that a data node holds between
//! them and the merge. The calls between the nodes are made by the cluster side.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use quorix_common::{OsRng, QuorixError, QuorixResult, QuorixRng, Tenant};
use quorix_query::{TotalHits, TotalHitsRelation, TrackTotalHits};
use quorix_search::{SortSpec, SortValue, compare_sort_value, effective_sort_specs};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use crate::aggs_over_nodes::AggsReply;

/// Header that makes a `_search` of another node one step of its search: `dfs`, `query`,
/// `scroll` or `fetch`.
pub const STEP_HEADER: &str = "x-quorix-search-step";
/// Header with the id of the node that asks. The receiving node sets it from the connection.
pub const PEER_HEADER: &str = "x-quorix-peer-node";
/// Header carrying selected physical shard units per split index for non-step node calls
/// (stripped from all external requests).
pub const UNITS_HEADER: &str = "x-quorix-search-units";
/// Header carrying coordinator-resolved per-index alias/routing filters for non-step node calls
/// (stripped from all external requests).
pub const FILTERS_HEADER: &str = "x-quorix-index-filters";

/// Encodes coordinator-resolved per-index filter DSL lists for [`FILTERS_HEADER`].
///
/// # Errors
///
/// Returns an internal error if the map cannot be serialized.
pub fn encode_index_filters(filters: &BTreeMap<String, Vec<String>>) -> QuorixResult<String> {
    serde_json::to_string(filters).map_err(|err| QuorixError::Internal {
        reason: format!("failed to encode index filters header: {err}"),
        caused_by: None,
    })
}

/// Decodes coordinator-resolved per-index filter DSL lists from [`FILTERS_HEADER`].
///
/// # Errors
///
/// Returns `400 illegal_argument_exception` if the header value is malformed.
pub fn decode_index_filters(raw: &str) -> QuorixResult<BTreeMap<String, Vec<String>>> {
    serde_json::from_str(raw).map_err(|err| QuorixError::IllegalArgument {
        reason: format!("invalid index filters header: {err}"),
    })
}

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
    /// Pre-collected cluster-wide statistics for `dfs_query_then_fetch`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_stats: Option<quorix_query::GlobalDfsStats>,
    /// Per-sub-query fetch depth for a `hybrid` query (computed on the coordinating node after
    /// running any search pipeline).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_fetch_depth: Option<usize>,
    /// Specific physical shard units to search per split index (omitted for whole indices).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub units: BTreeMap<String, Vec<u32>>,
    /// Base `_shard_doc` ordinal per index (omitted when all bases are 0).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub shard_bases: BTreeMap<String, u32>,
    /// Full searched shard list per split index when a query contains `slice` (omitted otherwise).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub slice_shards: BTreeMap<String, Vec<u32>>,
    /// Total shard count of the whole search request across all nodes (omitted when it equals
    /// the receiving node's own shard count).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_shards: Option<u32>,
    /// Coordinator-resolved per-index alias/routing filters. `Some(map)` is authoritative (even
    /// when empty, e.g. when a direct index name overrides a filtered alias); `None` falls back to
    /// resolving the path expression on the receiving node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index_filters: Option<BTreeMap<String, Vec<String>>>,
}

/// Fields and terms whose statistics must be aggregated across nodes for `dfs_query_then_fetch`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DfsNeeds {
    /// Field names whose collection statistics are needed.
    #[serde(default)]
    pub fields: Vec<String>,
    /// `(field, raw_term_bytes)` pairs whose document/term frequencies are needed.
    #[serde(default)]
    pub terms: Vec<(String, Vec<u8>)>,
}

/// The DFS statistics step run before [`QueryStep`] when `search_type=dfs_query_then_fetch`.
#[derive(Debug, Serialize, Deserialize)]
pub struct DfsStep {
    /// The request body.
    pub body: String,
    /// The indices this node answers for.
    pub indices: Vec<String>,
    /// The moment that `now` stands for on every node, in milliseconds since the epoch.
    pub now: i64,
    /// Present only on a follow-up fill round to collect fields/terms discovered on other nodes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fill: Option<DfsNeeds>,
    /// Specific physical shard units to collect DFS stats from per split index (omitted for whole
    /// indices).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub units: BTreeMap<String, Vec<u32>>,
    /// Coordinator-resolved per-index alias/routing filters (see [`QueryStep::index_filters`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index_filters: Option<BTreeMap<String, Vec<String>>>,
}

/// What the DFS step of one node collected.
#[derive(Debug, Serialize, Deserialize)]
pub struct DfsReply {
    /// Local contribution to cluster-wide DFS statistics.
    pub stats: quorix_query::GlobalDfsStats,
    /// Fields and terms lowered by this node (empty on a fill reply).
    #[serde(default)]
    pub needs: DfsNeeds,
    /// The `_shards` object of these indices.
    pub shards: Box<RawValue>,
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
    /// Optional fused scores (`f32` bits) aligned with [`Self::hits`] for `hybrid` searches.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scores: Vec<u32>,
}

/// A sort value with every bit kept.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum WireValue {
    /// Score, as bits.
    S(u32),
    /// Document number.
    D(u32),
    /// Cross-shard document ordinal (`_shard_doc`).
    SD(i64),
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
            SortValue::ShardDoc(v) => Self::SD(*v),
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
            WireValue::SD(v) => Self::ShardDoc(v),
            WireValue::I(v) => Self::I64(v),
            WireValue::U(v) => Self::U64(v),
            WireValue::F(v) => Self::F64(f64::from_bits(v)),
            WireValue::B(v) => Self::Bool(v),
            WireValue::K(v) => Self::Keyword(v),
            WireValue::M => Self::Missing,
        }
    }
}

fn is_zero_u32(value: &u32) -> bool {
    *value == 0
}

/// One hit of the query step.
#[derive(Debug, Serialize, Deserialize)]
pub struct WireHit {
    /// Index of the hit.
    pub index: String,
    /// Physical shard unit of the hit (omitted when `0` for whole indices).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub shard: u32,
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

/// Raw hit from one sub-query of a `hybrid` search, returned before global normalization and
/// fusion on the coordinating node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridSubHit {
    /// Index name of the hit.
    pub index: String,
    /// Physical shard unit of the hit (omitted when `0` for whole indices).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub shard: u32,
    /// Raw sub-query score, as `f64` bits.
    pub score: u64,
    /// Slot in the data node's held candidates list (deduplication key within the node).
    pub candidate: u32,
    /// Sort values aligned with the request sort (populated once per candidate when sorting).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sort: Vec<WireValue>,
    /// Collapse group key bytes (populated once per candidate when collapsing).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<Vec<u8>>,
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
    /// `terminate_after` cut collection on this node before exhausting matches.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub terminated_early: bool,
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
    /// Raw per-sub-query hit lists for a `hybrid` query, fused on the coordinating node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_subqueries: Option<Vec<Vec<HybridSubHit>>>,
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

    /// Returns a clone of context `id` owned by `owner` and extends its expiry by `keep`.
    pub fn get_checked(
        &self,
        id: &str,
        owner: ContextOwner<'_>,
        keep: Duration,
        now: Instant,
    ) -> QuorixResult<T>
    where
        T: Clone,
    {
        let missing = || QuorixError::ResourceNotFound {
            resource_type: "search_context".to_owned(),
            reason: format!("No search context found for id [{id}]"),
            resource_id: id.to_owned(),
        };
        let number = u128::from_str_radix(id, 16).map_err(|_| missing())?;
        let mut held = self.lock();
        let entry = held.get_mut(&number).ok_or_else(missing)?;
        if entry.user != owner.user
            || entry.tenant != *owner.tenant
            || entry.security_epoch != owner.security_epoch
            || entry.node != owner.node
            || entry.expires <= now
        {
            return Err(missing());
        }
        entry.expires = now + keep;
        Ok(entry.value.clone())
    }

    /// Holds `value` until it is taken or `keep` has passed, enforcing `max_open` against
    /// `already_open + self.len()`. Returns its unguessable 128-bit hex key.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::RejectedExecution`] if the combined count reaches `max_open`.
    #[allow(clippy::too_many_arguments)]
    pub fn open_with_limit(
        &self,
        owner: ContextOwner<'_>,
        keep: Duration,
        now: Instant,
        already_open: usize,
        max_open: usize,
        limit_msg: impl FnOnce(usize) -> String,
        value: T,
    ) -> QuorixResult<String> {
        let mut bytes = [0u8; 16];
        OsRng::new().fill_bytes(&mut bytes);
        let id = u128::from_le_bytes(bytes);
        let expired;
        {
            let mut held = self.lock();
            expired = take_expired(&mut held, now);
            if already_open.saturating_add(held.len()) >= max_open {
                drop(held);
                drop(expired);
                return Err(QuorixError::RejectedExecution {
                    reason: limit_msg(max_open),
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
        drop(expired);
        Ok(format!("{id:032x}"))
    }

    /// Returns a clone of context `id` after verifying `owner`, optionally extending its expiry.
    /// Missing or expired IDs return `404 ResourceNotFound`; owner mismatches return `403 Forbidden`
    /// without removing or extending the context.
    pub fn get_checked_auth(
        &self,
        id: &str,
        owner: ContextOwner<'_>,
        keep: Option<Duration>,
        now: Instant,
        resource: &str,
    ) -> QuorixResult<T>
    where
        T: Clone,
    {
        let missing = || QuorixError::ResourceNotFound {
            resource_type: "search_context".to_owned(),
            resource_id: id.to_owned(),
            reason: format!("No search context found for id [{id}]"),
        };
        let number = u128::from_str_radix(id, 16).map_err(|_| missing())?;
        let mut held = self.lock();
        let expired = match held.get(&number) {
            None => return Err(missing()),
            Some(entry) if entry.expires <= now => held.remove(&number),
            Some(_) => None,
        };
        if expired.is_some() {
            drop(held);
            drop(expired);
            return Err(missing());
        }
        let entry = held.get_mut(&number).ok_or_else(missing)?;
        if entry.user != owner.user
            || entry.tenant != *owner.tenant
            || entry.security_epoch != owner.security_epoch
            || entry.node != owner.node
        {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "principal [{}] in tenant [{:?}] is not authorized to access {resource} [{id}]",
                    owner.user, owner.tenant
                ),
            });
        }
        if let Some(dur) = keep {
            entry.expires = now + dur;
        }
        Ok(entry.value.clone())
    }

    /// Extends the expiry of context `id` (and updates `value` via `update`) after verifying
    /// `owner`. Missing/expired IDs return `404`; owner mismatches return `403`.
    pub fn update_checked_auth<F>(
        &self,
        id: &str,
        owner: ContextOwner<'_>,
        now: Instant,
        resource: &str,
        update: F,
    ) -> QuorixResult<()>
    where
        F: FnOnce(&mut T) -> Option<Duration>,
    {
        let missing = || QuorixError::ResourceNotFound {
            resource_type: "search_context".to_owned(),
            resource_id: id.to_owned(),
            reason: format!("No search context found for id [{id}]"),
        };
        let number = u128::from_str_radix(id, 16).map_err(|_| missing())?;
        let mut held = self.lock();
        let expired = match held.get(&number) {
            None => return Err(missing()),
            Some(entry) if entry.expires <= now => held.remove(&number),
            Some(_) => None,
        };
        if expired.is_some() {
            drop(held);
            drop(expired);
            return Err(missing());
        }
        let entry = held.get_mut(&number).ok_or_else(missing)?;
        if entry.user != owner.user
            || entry.tenant != *owner.tenant
            || entry.security_epoch != owner.security_epoch
            || entry.node != owner.node
        {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "principal [{}] in tenant [{:?}] is not authorized to access {resource} [{id}]",
                    owner.user, owner.tenant
                ),
            });
        }
        if let Some(dur) = update(&mut entry.value) {
            entry.expires = now + dur;
        }
        Ok(())
    }

    /// Removes and returns context `id` after verifying `owner`. Missing/expired IDs return
    /// `404 ResourceNotFound`; owner mismatches return `403 Forbidden` without removing it.
    pub fn take_checked_auth(
        &self,
        id: &str,
        owner: ContextOwner<'_>,
        now: Instant,
        resource: &str,
    ) -> QuorixResult<T> {
        let missing = || QuorixError::ResourceNotFound {
            resource_type: "search_context".to_owned(),
            resource_id: id.to_owned(),
            reason: format!("No search context found for id [{id}]"),
        };
        let number = u128::from_str_radix(id, 16).map_err(|_| missing())?;
        let mut held = self.lock();
        let expired = match held.get(&number) {
            None => return Err(missing()),
            Some(entry) if entry.expires <= now => held.remove(&number),
            Some(_) => None,
        };
        if expired.is_some() {
            drop(held);
            drop(expired);
            return Err(missing());
        }
        let Some(entry) = held.get(&number) else {
            return Err(missing());
        };
        if entry.user != owner.user
            || entry.tenant != *owner.tenant
            || entry.security_epoch != owner.security_epoch
            || entry.node != owner.node
        {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "principal [{}] in tenant [{:?}] is not authorized to delete {resource} [{id}]",
                    owner.user, owner.tenant
                ),
            });
        }
        held.remove(&number).map(|h| h.value).ok_or_else(missing)
    }

    /// Sweeps expired contexts and drains all remaining ones if `allow_all` is `true` or every
    /// active entry matches `owner`. Otherwise returns `403 Forbidden` without removing anything.
    pub fn take_all_authorized(
        &self,
        owner: ContextOwner<'_>,
        allow_all: bool,
        now: Instant,
        resource: &str,
    ) -> QuorixResult<Vec<T>> {
        self.take_all_matching_authorized(owner, allow_all, now, resource, |_| true)
    }

    /// Sweeps expired contexts and drains entries matching `pred` if `allow_all` is `true` or
    /// every matching entry belongs to `owner`. Returns `403 Forbidden` without removing anything
    /// if a matching entry belongs to another owner.
    pub fn take_all_matching_authorized<F>(
        &self,
        owner: ContextOwner<'_>,
        allow_all: bool,
        now: Instant,
        resource: &str,
        mut pred: F,
    ) -> QuorixResult<Vec<T>>
    where
        F: FnMut(&T) -> bool,
    {
        let mut held = self.lock();
        let expired = take_expired(&mut held, now);
        if !allow_all
            && let Some((&id, _)) = held.iter().find(|(_, entry)| {
                pred(&entry.value)
                    && (entry.user != owner.user
                        || entry.tenant != *owner.tenant
                        || entry.security_epoch != owner.security_epoch
                        || entry.node != owner.node)
            })
        {
            drop(held);
            drop(expired);
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "principal [{}] in tenant [{:?}] is not authorized to delete {resource} [{id:032x}]",
                    owner.user, owner.tenant
                ),
            });
        }
        let out = held
            .extract_if(|_, entry| pred(&entry.value))
            .map(|(_, h)| h.value)
            .collect();
        drop(held);
        drop(expired);
        Ok(out)
    }

    /// Frees the contexts whose time has passed.
    pub fn sweep(&self, now: Instant) {
        let expired = take_expired(&mut self.lock(), now);
        drop(expired);
    }

    /// Removes and returns all currently held contexts.
    pub fn take_all(&self) -> Vec<T> {
        let mut held = self.lock();
        held.drain().map(|(_, h)| h.value).collect()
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
        shard: u32,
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
                shard: hit.shard,
                score: f32::from_bits(hit.score),
                sort: hit.sort.iter().cloned().map(SortValue::from).collect(),
                group: hit.group.as_deref(),
            });
        }
    }
    // Stable: inside one `(index, shard)` the document order of its node stays.
    entries.sort_by_key(|e| (e.index, e.shard));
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
    let mut terminated_early = replies.iter().any(|r| r.terminated_early);
    let mut size = spec.size;
    if let Some(limit) = spec.terminate_after.filter(|&limit| limit > 0)
        && (total.value > limit || entries.len().saturating_sub(spec.from) as u64 > limit)
    {
        // When data nodes already capped each shard unit to `limit`, keep the summed total and
        // requested page size (matching OpenSearch's per-shard `terminate_after` behavior).
        if !terminated_early {
            total.value = total.value.min(limit);
            size = size.min(usize::try_from(limit).unwrap_or(usize::MAX));
        }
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

/// How raw sub-query hit lists of a `hybrid` search are normalized and fused on the coordinator.
#[derive(Debug, Clone)]
pub struct HybridMergeSpec {
    /// Hits to skip.
    pub from: usize,
    /// Hits to return.
    pub size: usize,
    /// Number of sub-queries in the `hybrid` query.
    pub num_queries: usize,
    /// Per-sub-query hit limit before fusion.
    pub fetch_depth: usize,
    /// Normalization/combination or RRF configuration.
    pub fusion: quorix_query::HybridFusionConfig,
    /// Outer `hybrid` boost.
    pub boost: f32,
    /// Optional `min_score` applied to fused scores.
    pub min_score: Option<f32>,
    /// Sort specification applied after fusion.
    pub sort: Vec<SortSpec>,
    /// Whether scores are computed and returned when sorting by a non-score field.
    pub track_scores: bool,
    /// Total hits tracking mode.
    pub track_total_hits: TrackTotalHits,
    /// Optional `terminate_after` limit.
    pub terminate_after: Option<u64>,
}

/// Fused result of a `hybrid` search across nodes.
#[derive(Debug, PartialEq)]
pub struct MergedHybrid {
    /// The merged result without fused scores.
    pub merged: Merged,
    /// Fused scores (`f32` bits) aligned with `merged.page`.
    pub scores: Vec<u32>,
}

/// Normalizes and fuses raw per-sub-query hit lists from all nodes. Keying documents by
/// `(index_pos, candidate)` keeps the tie-break order independent of which node replied first.
///
/// # Errors
///
/// Returns an error if the fusion configuration or boost is invalid.
pub fn merge_hybrid(
    spec: &HybridMergeSpec,
    order: &[String],
    replies: &[&QueryReply],
) -> QuorixResult<MergedHybrid> {
    let position: hashbrown::HashMap<&str, usize> = order
        .iter()
        .enumerate()
        .map(|(at, name)| (name.as_str(), at))
        .collect();
    // Assign one unique slot per `(index_pos, shard)` ordered deterministically so two split
    // units with the same local candidate ordinal never collide during fusion.
    let mut unit_keys: std::collections::BTreeSet<(usize, u32)> = std::collections::BTreeSet::new();
    for reply in replies {
        if let Some(all) = reply.hybrid_subqueries.as_deref() {
            for list in all {
                for sub in list {
                    let idx_pos = position
                        .get(sub.index.as_str())
                        .copied()
                        .unwrap_or(usize::MAX);
                    unit_keys.insert((idx_pos, sub.shard));
                }
            }
        }
    }
    let unit_slot: hashbrown::HashMap<(usize, u32), usize> = unit_keys
        .into_iter()
        .enumerate()
        .map(|(slot, key)| (key, slot))
        .collect();
    let mut part_of_slot: hashbrown::HashMap<usize, usize> = hashbrown::HashMap::new();
    let mut sort_of_doc: hashbrown::HashMap<(usize, u32), Vec<SortValue>> =
        hashbrown::HashMap::new();
    let mut group_of_doc: hashbrown::HashMap<(usize, u32), &[u8]> = hashbrown::HashMap::new();
    let mut subquery_hits: Vec<Vec<quorix_query::HybridDocHit>> =
        Vec::with_capacity(spec.num_queries);
    let depth = spec.fetch_depth.max(1);
    let _ = depth;

    for q_idx in 0..spec.num_queries {
        let mut hits: Vec<quorix_query::HybridDocHit> = Vec::new();
        for (part, reply) in replies.iter().enumerate() {
            let Some(list) = reply
                .hybrid_subqueries
                .as_deref()
                .and_then(|all| all.get(q_idx))
            else {
                continue;
            };
            for sub in list {
                let idx_pos = position
                    .get(sub.index.as_str())
                    .copied()
                    .unwrap_or(usize::MAX);
                let slot = unit_slot
                    .get(&(idx_pos, sub.shard))
                    .copied()
                    .unwrap_or(usize::MAX);
                part_of_slot.entry(slot).or_insert(part);
                if !sub.sort.is_empty() {
                    sort_of_doc
                        .entry((slot, sub.candidate))
                        .or_insert_with(|| sub.sort.iter().cloned().map(SortValue::from).collect());
                }
                if let Some(ref g) = sub.group {
                    group_of_doc
                        .entry((slot, sub.candidate))
                        .or_insert(g.as_slice());
                }
                hits.push(quorix_query::HybridDocHit {
                    segment_index: slot,
                    doc_id: sub.candidate,
                    score: f64::from_bits(sub.score),
                });
            }
        }
        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.segment_index.cmp(&b.segment_index))
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        subquery_hits.push(hits);
    }

    let mut fused = quorix_query::fuse_subquery_hits(&subquery_hits, &spec.fusion, spec.boost)?;
    let original_len = fused.len();
    if spec.from > original_len {
        return Err(QuorixError::IllegalArgument {
            reason:
                "Reached end of search result, increase pagination_depth value to see more results"
                    .to_owned(),
        });
    }
    let is_score_primary =
        spec.sort.is_empty() || matches!(spec.sort[0].field, quorix_search::SortField::Score);
    let use_field_sort = !spec.sort.is_empty() && !is_score_primary;
    let use_min_score = spec.min_score.is_some() && is_score_primary;
    if let Some(min_score) = spec.min_score
        && is_score_primary
    {
        fused.retain(|h| (h.score as f32) >= min_score);
    }

    let reported_total: u64 = replies.iter().map(|r| r.total).sum();
    let reported_lower = replies.iter().any(|r| r.total_is_lower);
    let matched = if reported_total > 0 {
        reported_total
    } else {
        original_len as u64
    };
    let max_score = if (use_field_sort && !spec.track_scores) || spec.size == 0 {
        None
    } else if fused.is_empty() {
        Some(0.0_f32)
    } else {
        fused.iter().map(|h| h.score as f32).reduce(f32::max)
    };
    let mut total = if use_min_score {
        if fused.len() < original_len {
            TotalHits {
                value: fused.len() as u64,
                relation: TotalHitsRelation::Eq,
            }
        } else {
            TotalHits {
                value: fused.len() as u64,
                relation: if reported_lower {
                    TotalHitsRelation::Gte
                } else {
                    TotalHitsRelation::Eq
                },
            }
        }
    } else {
        match spec.track_total_hits {
            TrackTotalHits::Accurate => TotalHits {
                value: matched,
                relation: if reported_lower {
                    TotalHitsRelation::Gte
                } else {
                    TotalHitsRelation::Eq
                },
            },
            TrackTotalHits::Count(cap) => {
                if matched > cap {
                    TotalHits {
                        value: cap,
                        relation: TotalHitsRelation::Gte,
                    }
                } else {
                    TotalHits {
                        value: matched,
                        relation: if reported_lower {
                            TotalHitsRelation::Gte
                        } else {
                            TotalHitsRelation::Eq
                        },
                    }
                }
            }
        }
    };
    if !spec.sort.is_empty() {
        let specs = effective_sort_specs(&spec.sort);
        let mut keyed: Vec<(quorix_query::HybridDocHit, Vec<SortValue>)> = fused
            .into_iter()
            .map(|h| {
                let mut keys = sort_of_doc
                    .remove(&(h.segment_index, h.doc_id))
                    .unwrap_or_default();
                if keys.len() < specs.len() {
                    keys.resize(specs.len(), SortValue::Missing);
                }
                for (s, key) in specs.iter().zip(&mut keys) {
                    if matches!(s.field, quorix_search::SortField::Score) {
                        *key = SortValue::Score(h.score as f32);
                    }
                }
                (h, keys)
            })
            .collect();
        keyed.sort_by(|(ah, ak), (bh, bk)| {
            ak.iter()
                .zip(bk.iter())
                .zip(&specs)
                .map(|((x, y), s)| compare_sort_value(x, y, s))
                .find(|ord| *ord != Ordering::Equal)
                .unwrap_or_else(|| {
                    ah.segment_index
                        .cmp(&bh.segment_index)
                        .then_with(|| ah.doc_id.cmp(&bh.doc_id))
                })
        });
        fused = keyed.into_iter().map(|(h, _)| h).collect();
    }
    if !group_of_doc.is_empty() {
        let mut seen_groups: HashSet<&[u8]> = HashSet::new();
        fused.retain(|h| {
            group_of_doc
                .get(&(h.segment_index, h.doc_id))
                .is_none_or(|g| seen_groups.insert(g))
        });
    }
    let mut terminated_early = replies.iter().any(|r| r.terminated_early);
    let mut size = spec.size;
    if let Some(limit) = spec.terminate_after.filter(|&limit| limit > 0)
        && (total.value > limit || fused.len().saturating_sub(spec.from) as u64 > limit)
    {
        total.value = total.value.min(limit);
        size = size.min(usize::try_from(limit).unwrap_or(usize::MAX));
        terminated_early = true;
    }

    let hide_scores = use_field_sort && !spec.track_scores;
    let mut page = Vec::new();
    let mut scores = Vec::new();
    for hit in fused.into_iter().skip(spec.from).take(size) {
        if let Some(&part) = part_of_slot.get(&hit.segment_index) {
            page.push(Winner {
                part,
                hit: hit.doc_id,
            });
            scores.push(if hide_scores {
                f32::NAN.to_bits()
            } else {
                (hit.score as f32).to_bits()
            });
        }
    }
    Ok(MergedHybrid {
        merged: Merged {
            page,
            total,
            max_score,
            timed_out: replies.iter().any(|r| r.timed_out),
            terminated_early,
        },
        scores,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reply(
        total: u64,
        terminated_early: bool,
        hybrid: Option<Vec<Vec<HybridSubHit>>>,
    ) -> QueryReply {
        QueryReply {
            context: None,
            scroll: None,
            hits: Vec::new(),
            total,
            total_is_lower: false,
            max_score: None,
            timed_out: false,
            terminated_early,
            shards: serde_json::value::RawValue::from_string("{}".to_owned()).expect("raw"),
            profile: None,
            aggs: None,
            suggest: None,
            hybrid_subqueries: hybrid,
        }
    }

    #[test]
    fn merge_keeps_summed_total_and_size_when_nodes_terminated_early() {
        let spec = MergeSpec {
            from: 0,
            size: 5,
            sort: Vec::new(),
            rescored: false,
            track_total_hits: TrackTotalHits::Accurate,
            terminate_after: Some(2),
        };
        let r1 = reply(6, true, None);
        let r2 = reply(6, true, None);
        let merged = merge(&spec, &["a".to_owned(), "b".to_owned()], &[&r1, &r2]);
        assert!(merged.terminated_early);
        assert_eq!(merged.total.value, 12);
    }

    #[test]
    fn merge_hybrid_keeps_all_per_shard_candidates_before_fusion() {
        let spec = HybridMergeSpec {
            from: 0,
            size: 2,
            num_queries: 1,
            fetch_depth: 2,
            fusion: quorix_query::HybridFusionConfig::default(),
            boost: 1.0,
            min_score: None,
            sort: Vec::new(),
            track_scores: false,
            track_total_hits: TrackTotalHits::Accurate,
            terminate_after: None,
        };
        let sub = |index: &str, candidate: u32, score: f64| HybridSubHit {
            index: index.to_owned(),
            shard: 0,
            score: score.to_bits(),
            candidate,
            sort: Vec::new(),
            group: None,
        };
        let r1 = reply(
            0,
            false,
            Some(vec![vec![sub("a", 0, 1.0), sub("a", 1, 0.9)]]),
        );
        let r2 = reply(
            0,
            false,
            Some(vec![vec![sub("b", 0, 0.8), sub("b", 1, 0.7)]]),
        );
        let out = merge_hybrid(&spec, &["a".to_owned(), "b".to_owned()], &[&r1, &r2])
            .expect("merge_hybrid");
        assert_eq!(out.merged.total.value, 4);
    }

    #[test]
    fn context_auth_checks_owner_expiry_all_and_limit() {
        let contexts: Contexts<String> = Contexts::default();
        let now = Instant::now();
        let tenant = Tenant::Global;
        let alice = ContextOwner {
            user: "alice",
            tenant: &tenant,
            security_epoch: 1,
            node: "",
        };
        let bob = ContextOwner {
            user: "bob",
            tenant: &tenant,
            security_epoch: 1,
            node: "",
        };
        let stale_epoch = ContextOwner {
            user: "alice",
            tenant: &tenant,
            security_epoch: 2,
            node: "",
        };

        let k1 = contexts
            .open_with_limit(
                alice,
                Duration::from_secs(60),
                now,
                0,
                1,
                |limit| format!("limit {limit}"),
                "remote-1".to_owned(),
            )
            .expect("open k1");
        assert!(matches!(
            contexts.open_with_limit(
                bob,
                Duration::from_secs(60),
                now,
                0,
                1,
                |limit| format!("limit {limit}"),
                "remote-2".to_owned(),
            ),
            Err(QuorixError::RejectedExecution { .. })
        ));
        assert!(matches!(
            contexts.get_checked_auth(&k1, bob, Some(Duration::from_secs(120)), now, "scroll"),
            Err(QuorixError::Forbidden { .. })
        ));
        assert!(matches!(
            contexts.get_checked_auth(&k1, stale_epoch, None, now, "scroll"),
            Err(QuorixError::Forbidden { .. })
        ));
        assert!(matches!(
            contexts.take_checked_auth(&k1, bob, now, "scroll"),
            Err(QuorixError::Forbidden { .. })
        ));
        assert!(matches!(
            contexts.take_all_authorized(bob, false, now, "scroll"),
            Err(QuorixError::Forbidden { .. })
        ));
        // Context survived every rejected attempt and still answers Alice.
        assert_eq!(
            contexts
                .get_checked_auth(&k1, alice, Some(Duration::from_secs(120)), now, "scroll")
                .expect("alice reads"),
            "remote-1"
        );
        contexts
            .update_checked_auth(&k1, alice, now + Duration::from_secs(90), "scroll", |_| {
                Some(Duration::from_secs(60))
            })
            .expect("extended expiry still valid");
        // Missing / invalid keys return 404; expired keys are evicted and return 404.
        assert!(matches!(
            contexts.get_checked_auth("not-hex", alice, None, now, "scroll"),
            Err(QuorixError::ResourceNotFound { .. })
        ));
        assert!(matches!(
            contexts.get_checked_auth(&k1, alice, None, now + Duration::from_secs(200), "scroll"),
            Err(QuorixError::ResourceNotFound { .. })
        ));
        assert!(contexts.is_empty());
    }
}
