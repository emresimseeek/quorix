//! Multi-node and cross-cluster cursor identifiers (`m.<base64url>`).
//!
//! One format is shared by intra-cluster cursors (`cross_cursor` in `quorix-cli`) and
//! cross-cluster cursors (`remote_clusters` in `quorix-http`). Existing intra-cluster IDs carry
//! only `p` and decode unchanged.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// Most shards that one count inside an ID may hold, keeping sums free of overflow.
pub const MAX_SHARDS: u64 = u32::MAX as u64;

/// Contexts that an ID may name in a small cluster: nodes leave the state when they are gone,
/// and IDs created before must still decode.
pub const MIN_NODE_LIMIT: usize = 64;

/// Minimum cap on remote cluster contexts encoded in one ID.
pub const MIN_REMOTE_LIMIT: usize = 64;

/// Begins an ID that names contexts across several nodes or clusters.
pub const PREFIX: &str = "m.";

const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

/// The context of one local-cluster node.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NodeContext {
    /// The node ID.
    pub n: String,
    /// The cursor ID created by that node.
    pub c: String,
    /// The indices it answers for.
    pub i: Vec<String>,
    /// Their shard count.
    pub s: u64,
    /// Specific physical units held for split indices (empty for whole indices).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub u: BTreeMap<String, Vec<u32>>,
}

/// The context of one remote cluster accessed over HTTP(S).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RemoteContext {
    /// Registered remote cluster alias.
    pub a: String,
    /// Cursor ID returned by the remote cluster (`_scroll_id` or `pit_id`).
    pub c: String,
    /// Remote index patterns authorized when the cursor was opened.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub i: Vec<String>,
    /// Shard count reported by the remote cluster when opened.
    #[serde(default)]
    pub s: u64,
}

/// Encoded state of a scroll or point-in-time cursor spanning several nodes or clusters.
#[derive(Debug, Default, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CrossId {
    /// Local-cluster node contexts.
    pub p: Vec<NodeContext>,
    /// Remote cluster contexts (empty for intra-cluster IDs).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub r: Vec<RemoteContext>,
    /// Local single-node or cross-node cursor ID paired with remote contexts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lc: Option<String>,
    /// Local index expressions paired with `lc` when `lc` is set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub le: Option<String>,
    /// Local shard count paired with `lc` when `lc` is set.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub ls: u64,
    /// Local-cluster node ID holding the remote scroll lookahead buffer (`cb`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cn: Option<String>,
    /// Buffer context ID inside `remote_scroll_contexts` on `cn`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cb: Option<String>,
    /// Total clusters targeted when a cursor was opened (for `_clusters` reporting).
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub tc: u64,
    /// Clusters skipped when a cursor was opened.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub sc: u64,
    /// Every index of the search, in the order that breaks ties.
    pub o: Vec<String>,
    /// Indices that had failed when the search started.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub l: Vec<String>,
    /// Split units `(index, shard)` that had failed when the search started.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lu: Vec<(String, u32)>,
    /// Shards of indices none of whose primaries was allocated.
    #[serde(default)]
    pub u: u64,
    /// Base `_shard_doc` ordinal per index so pages share identical `_shard_doc` values.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sb: BTreeMap<String, u32>,
    /// Full searched shard list per split index when `slice` is active.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sl: BTreeMap<String, Vec<u32>>,
    /// What the merge of a scroll page needs of the body.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub b: String,
    /// What it needs of the parameters.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub q: BTreeMap<String, String>,
}

impl CrossId {
    /// Returns `true` when this ID references any remote cluster context or scroll buffer.
    #[must_use]
    pub fn has_remote(&self) -> bool {
        !self.r.is_empty() || self.cb.is_some()
    }

    /// Encodes this cursor ID as `m.<unpadded-base64url>`.
    #[must_use]
    pub fn encode(&self) -> String {
        let bytes = serde_json::to_vec(self).unwrap_or_default();
        let mut out = PREFIX.to_owned();
        for chunk in bytes.chunks(3) {
            let mut word = [0u8; 4];
            word[1..=chunk.len()].copy_from_slice(chunk);
            let word = u32::from_be_bytes(word);
            for at in 0..=chunk.len() {
                let six = (word >> (18 - 6 * at)) & 63;
                out.push(char::from(TABLE[six as usize]));
            }
        }
        out
    }

    /// Decodes a `m.` ID, enforcing uniqueness and size limits on both local node entries and
    /// remote cluster entries so a crafted ID cannot amplify outbound calls.
    #[must_use]
    pub fn decode(id: &str, max_nodes: usize) -> Option<Self> {
        Self::decode_with_remotes(id, max_nodes, MIN_REMOTE_LIMIT)
    }

    /// Same as [`Self::decode`] with an explicit remote-cluster cap.
    #[must_use]
    pub fn decode_with_remotes(id: &str, max_nodes: usize, max_remotes: usize) -> Option<Self> {
        let text = id.strip_prefix(PREFIX)?.as_bytes();
        let mut bytes = Vec::with_capacity(text.len() / 4 * 3 + 2);
        for chunk in text.chunks(4) {
            if chunk.len() == 1 {
                return None;
            }
            let mut word = 0u32;
            for (at, &c) in chunk.iter().enumerate() {
                let six = TABLE.iter().position(|&t| t == c)?;
                word |= u32::try_from(six).ok()? << (18 - 6 * at);
            }
            bytes.extend_from_slice(&word.to_be_bytes()[1..chunk.len()]);
        }
        let cursor: Self = serde_json::from_slice(&bytes).ok()?;
        let mut named_nodes = BTreeSet::new();
        let mut named_remotes = BTreeSet::new();
        let sound = cursor.p.len() <= max_nodes
            && cursor.r.len() <= max_remotes
            && cursor.u <= MAX_SHARDS
            && cursor.ls <= MAX_SHARDS
            && cursor
                .p
                .iter()
                .all(|p| p.s <= MAX_SHARDS && named_nodes.insert(p.n.as_str()))
            && cursor.r.iter().all(|r| {
                !r.a.is_empty()
                    && !r.c.is_empty()
                    && r.s <= MAX_SHARDS
                    && named_remotes.insert(r.a.as_str())
            });
        sound.then_some(cursor)
    }
}

/// Returns `true` when `id` has a `<node>~<rest>` prefix as produced by cluster cursor routing.
#[must_use]
pub fn has_node_prefix(id: &str) -> bool {
    id.split_once('~')
        .is_some_and(|(node, rest)| !node.is_empty() && !rest.is_empty())
}

/// Whether `id` claims to name contexts across several nodes or clusters.
/// A node may be named `m.x`, so an ID with a node prefix (`node~rest`) is not one.
#[must_use]
pub fn is_cross(id: &str) -> bool {
    id.starts_with(PREFIX) && !has_node_prefix(id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_id_roundtrips_with_remote_and_local_contexts() {
        let id = CrossId {
            p: vec![NodeContext {
                n: "node-1".to_owned(),
                c: "local-pit".to_owned(),
                i: vec!["logs".to_owned()],
                s: 2,
                u: BTreeMap::new(),
            }],
            r: vec![RemoteContext {
                a: "east".to_owned(),
                c: "remote-pit".to_owned(),
                i: vec!["logs-*".to_owned()],
                s: 3,
            }],
            lc: Some("local-1".to_owned()),
            le: Some("logs".to_owned()),
            ls: 2,
            cn: Some("node-1".to_owned()),
            cb: Some("0123456789abcdef0123456789abcdef".to_owned()),
            tc: 2,
            sc: 0,
            o: vec!["logs".to_owned(), "east:logs-*".to_owned()],
            ..CrossId::default()
        };
        let encoded = id.encode();
        assert!(is_cross(&encoded));
        assert!(CrossId::decode(&encoded, 1).expect("decode").has_remote());
        assert_eq!(CrossId::decode(&encoded, 1), Some(id));
    }

    #[test]
    fn cross_id_rejects_duplicate_or_excess_remote_contexts() {
        let rem = |a: &str| RemoteContext {
            a: a.to_owned(),
            c: "c".to_owned(),
            i: vec!["*".to_owned()],
            s: 1,
        };
        let dup = CrossId {
            r: vec![rem("a"), rem("a")],
            ..CrossId::default()
        }
        .encode();
        assert_eq!(CrossId::decode_with_remotes(&dup, 4, 4), None);

        let too_many = CrossId {
            r: vec![rem("a"), rem("b")],
            ..CrossId::default()
        }
        .encode();
        assert_eq!(CrossId::decode_with_remotes(&too_many, 4, 1), None);

        let empty_alias = CrossId {
            r: vec![rem("")],
            ..CrossId::default()
        }
        .encode();
        assert_eq!(CrossId::decode_with_remotes(&empty_alias, 4, 4), None);
    }
}
