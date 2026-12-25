//! The planner of 1.0.0, unchanged. It is used while the state has no placement version: a
//! node of 1.0.0 in the same cluster must compute the same result from the same entry, so this
//! file must not change what it decides.

use std::collections::BTreeMap;
use std::sync::Arc;

use hashbrown::HashMap as CoarseMap;

use super::cluster::{ClusterNode, IndexAllocation};
use super::state::IndexMetadata;
use crate::{IndexUuid, NodeId};

/// Primary counts and node facts used while placing copies.
pub(crate) struct LegacyPlacement<'a> {
    nodes: &'a BTreeMap<NodeId, Arc<ClusterNode>>,
    order: &'a [NodeId],
    load: BTreeMap<NodeId, usize>,
}

impl<'a> LegacyPlacement<'a> {
    pub(crate) fn new(
        nodes: &'a BTreeMap<NodeId, Arc<ClusterNode>>,
        order: &'a [NodeId],
        indices: &CoarseMap<IndexUuid, Arc<IndexMetadata>>,
    ) -> Self {
        // With fewer than two candidates the load never decides anything.
        let mut load: BTreeMap<NodeId, usize> = BTreeMap::new();
        if order.len() > 1 {
            for meta in indices.values() {
                if let Some(primary) = &meta.allocation.primary {
                    *load.entry(primary.clone()).or_insert(0) += 1;
                }
            }
        }
        Self { nodes, order, load }
    }

    fn present(&self, node: &NodeId) -> bool {
        self.nodes.get(node).is_some_and(|n| n.present)
    }

    fn rank(&self, node: &NodeId) -> usize {
        self.order
            .iter()
            .position(|n| n == node)
            .unwrap_or(usize::MAX)
    }

    /// Present candidate with the fewest primaries; ties by order, then id.
    fn pick<'n>(&self, candidates: impl Iterator<Item = &'n NodeId>) -> Option<NodeId> {
        candidates
            .filter(|n| self.present(n))
            .min_by_key(|n| {
                (
                    self.load.get(*n).copied().unwrap_or(0),
                    self.rank(n),
                    (*n).clone(),
                )
            })
            .cloned()
    }

    fn move_primary(&mut self, from: Option<&NodeId>, to: Option<&NodeId>) {
        if from == to {
            return;
        }
        if let Some(from) = from
            && let Some(count) = self.load.get_mut(from)
        {
            *count = count.saturating_sub(1);
        }
        if let Some(to) = to {
            *self.load.entry(to.clone()).or_insert(0) += 1;
        }
    }

    /// Computes the allocation an index should have after any change.
    pub(crate) fn reconcile(&mut self, cur: &IndexAllocation, replicas: u32) -> IndexAllocation {
        let want_n = (replicas as usize).saturating_add(1);
        let fresh = cur.in_sync.is_empty();
        let wanted: Vec<NodeId> = if fresh {
            self.order
                .iter()
                .filter(|n| self.present(n))
                .take(want_n)
                .cloned()
                .collect()
        } else {
            self.order.iter().take(want_n).cloned().collect()
        };

        let mut term = cur.primary_term;
        let mut primary = cur.primary.clone();
        let mut in_sync = cur.in_sync.clone();

        if primary.is_none() {
            let pick = if fresh {
                self.pick(wanted.iter())
            } else {
                self.pick(in_sync.iter())
            };
            if let Some(pick) = pick {
                term = term.saturating_add(1);
                if fresh {
                    in_sync = vec![pick.clone()];
                }
                self.move_primary(None, Some(&pick));
                primary = Some(pick);
            }
        }

        // Once every wanted node is in sync, copies that are no longer wanted go away and a
        // primary outside the wanted set hands over to a wanted node.
        if !wanted.is_empty() && wanted.iter().all(|n| in_sync.contains(n)) {
            if let Some(current) = primary.clone()
                && !wanted.contains(&current)
                && let Some(next) = self.pick(wanted.iter())
            {
                term = term.saturating_add(1);
                self.move_primary(Some(&current), Some(&next));
                primary = Some(next);
            }
            in_sync.retain(|n| wanted.contains(n));
        }

        let recovering = wanted
            .iter()
            .filter(|n| self.present(n) && !in_sync.contains(n))
            .cloned()
            .collect();
        IndexAllocation {
            primary_term: term,
            primary,
            in_sync,
            recovering,
            ..IndexAllocation::default()
        }
    }

    /// Applies the departure of `node` (already marked absent) to one allocation.
    pub(crate) fn node_left(&mut self, cur: &IndexAllocation, node: &NodeId) -> IndexAllocation {
        let mut next = cur.clone();
        next.recovering.retain(|n| n != node);
        if !next.in_sync.contains(node) {
            return next;
        }
        let survivors: Vec<NodeId> = next
            .in_sync
            .iter()
            .filter(|n| *n != node && self.present(n))
            .cloned()
            .collect();
        if survivors.is_empty() {
            if next.primary.as_ref() == Some(node) {
                self.move_primary(Some(node), None);
                next.primary = None;
            }
            return next;
        }
        next.in_sync.retain(|n| n != node);
        if next.primary.as_ref() == Some(node)
            && let Some(pick) = self.pick(survivors.iter())
        {
            self.move_primary(Some(node), Some(&pick));
            next.primary = Some(pick);
            next.primary_term = next.primary_term.saturating_add(1);
        }
        next
    }
}
