//! The other nodes as the transport knows them: ids, resolved addresses, Raft ids.

use std::collections::{BTreeSet, HashMap};
use std::net::SocketAddr;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use quorix_common::{ClusterNode, NodeId};
use quorix_transport::AdaptiveTransport;

use super::settings::resolve_host;

/// Addresses are resolved again after this time, so a node that moved to a new IP is found.
const RESOLVE_AGAIN_AFTER: Duration = Duration::from_secs(10);

#[derive(Debug, Clone)]
struct Registered {
    control_text: String,
    data_text: String,
    control: SocketAddr,
    data: SocketAddr,
    resolved_at: Instant,
}

/// Peers registered at the transport, and the map from Raft ids to node ids that Raft needs
/// to reach a member.
pub struct PeerBook {
    transport: Arc<AdaptiveTransport>,
    me: NodeId,
    inner: RwLock<Inner>,
}

#[derive(Default)]
struct Inner {
    by_raft: HashMap<u64, NodeId>,
    registered: HashMap<NodeId, Registered>,
    /// Nodes that a state listed. Only these are forgotten when a later state lacks them: a peer
    /// that discovery or a join registered is not in the state yet.
    from_state: HashMap<NodeId, u64>,
}

impl PeerBook {
    /// Creates an empty book for the node `me`.
    #[must_use]
    pub fn new(transport: Arc<AdaptiveTransport>, me: NodeId) -> Arc<Self> {
        Arc::new(Self {
            transport,
            me,
            inner: RwLock::new(Inner::default()),
        })
    }

    /// Node id behind a Raft id.
    #[must_use]
    pub fn node_for_raft(&self, raft_id: u64) -> Option<NodeId> {
        self.inner
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .by_raft
            .get(&raft_id)
            .cloned()
    }

    /// Registers a node of which only the control address is known, as a probe finds it. A node
    /// that is registered with this control address keeps its registration. The data address
    /// follows with [`Self::register`].
    pub fn register_probed(&self, id: &NodeId, control: SocketAddr) {
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        if inner
            .registered
            .get(id)
            .is_some_and(|known| known.control == control)
        {
            return;
        }
        // The transport gets a wrong data address, so the next registration must replace it.
        inner.registered.remove(id);
        drop(inner);
        self.transport.register_peer(id.clone(), control, control);
    }

    /// `true` when another node already owns the Raft id of `node`.
    fn raft_id_taken(&self, node: &ClusterNode) -> bool {
        ClusterNode::raft_id_for(&self.me) == node.raft_id
            || self
                .inner
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .by_raft
                .get(&node.raft_id)
                .is_some_and(|owner| *owner != node.id)
    }

    /// Registers a node, or updates its addresses. Does nothing for this node itself, and
    /// nothing for a node whose Raft id belongs to another node: it would take over the
    /// messages of that node.
    pub async fn register(&self, node: &ClusterNode) {
        if node.id == self.me || self.raft_id_taken(node) {
            return;
        }
        let known = self
            .inner
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .registered
            .get(&node.id)
            .cloned();
        if let Some(known) = &known
            && known.control_text == node.control_addr
            && known.data_text == node.data_addr
            && known.resolved_at.elapsed() < RESOLVE_AGAIN_AFTER
        {
            self.remember_raft_id(node);
            return;
        }
        let control = resolve_text(&node.control_addr).await;
        let data = resolve_text(&node.data_addr).await;
        let (Some(control), Some(data)) = (control, data) else {
            // Keep what works; the next call resolves again.
            self.remember_raft_id(node);
            return;
        };
        let changed = known
            .as_ref()
            .is_none_or(|k| k.control != control || k.data != data);
        if changed {
            self.transport.register_peer(node.id.clone(), control, data);
        }
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        inner.by_raft.insert(node.raft_id, node.id.clone());
        inner.registered.insert(
            node.id.clone(),
            Registered {
                control_text: node.control_addr.clone(),
                data_text: node.data_addr.clone(),
                control,
                data,
                resolved_at: Instant::now(),
            },
        );
    }

    fn remember_raft_id(&self, node: &ClusterNode) {
        self.inner
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .by_raft
            .insert(node.raft_id, node.id.clone());
    }

    /// Registers every node of a state and forgets the peers that an earlier state listed and
    /// this one does not, unless they still belong to the Raft group (`members`).
    pub async fn sync<'a>(
        &self,
        nodes: impl IntoIterator<Item = &'a ClusterNode>,
        members: &BTreeSet<u64>,
    ) {
        let nodes: Vec<&ClusterNode> = nodes.into_iter().collect();
        for node in &nodes {
            self.register(node).await;
        }
        let listed: std::collections::HashSet<&NodeId> = nodes.iter().map(|n| &n.id).collect();
        let gone: Vec<NodeId> = {
            let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
            let gone: Vec<NodeId> = inner
                .from_state
                .iter()
                .filter(|(id, raft_id)| !listed.contains(id) && !members.contains(raft_id))
                .map(|(id, _)| id.clone())
                .collect();
            inner.from_state.retain(|id, _| !gone.contains(id));
            for node in &nodes {
                if node.id != self.me {
                    inner.from_state.insert(node.id.clone(), node.raft_id);
                }
            }
            gone
        };
        for id in gone {
            self.forget(&id);
        }
    }

    /// Forgets a node and closes its connections.
    pub fn forget(&self, id: &NodeId) {
        let mut inner = self.inner.write().unwrap_or_else(|p| p.into_inner());
        inner.registered.remove(id);
        inner.by_raft.retain(|_, node| node != id);
        drop(inner);
        self.transport.remove_peer(id);
    }
}

async fn resolve_text(text: &str) -> Option<SocketAddr> {
    let (host, port) = text.rsplit_once(':')?;
    let host = host.trim_start_matches('[').trim_end_matches(']');
    let port = port.parse::<u16>().ok()?;
    resolve_host(host, port).await.into_iter().next()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn text_addresses_resolve_with_and_without_brackets() {
        assert_eq!(
            resolve_text("127.0.0.1:9301").await,
            Some("127.0.0.1:9301".parse().expect("addr"))
        );
        assert_eq!(
            resolve_text("[::1]:9301").await,
            Some("[::1]:9301".parse().expect("addr"))
        );
        assert_eq!(resolve_text("no-port").await, None);
        assert_eq!(resolve_text("host:notaport").await, None);
    }
}
