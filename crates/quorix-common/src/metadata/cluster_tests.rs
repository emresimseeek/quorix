//! Membership, placement and copy-state tests of [`ClusterState::apply_delta_pure`].

use std::collections::BTreeSet;

use super::{
    ClusterNode, ClusterState, ClusterStateDelta, DataStreamMetadata, HISTORY_PLACEMENT_VERSION,
    INDEX_BALANCE_PLACEMENT_VERSION, IndexAllocation, IndexMapping, IndexMetadata, IndexSettings,
    IndexSettingsUpdate, LATEST_PLACEMENT_VERSION, ML_ENCRYPTED_CREDENTIALS_ATTR,
    PLACEMENT_VERSION, PRIMARY_TERM_PLACEMENT_VERSION, RESIZE_OWNER_PLACEMENT_VERSION,
    SHARD_PLACEMENT_VERSION, SPLIT_INDICES_ENABLED, STEP_ASIDE_PLACEMENT_VERSION, ShardState,
    cluster::derive_shards_units, reported_placement_version, should_split_new_index,
    should_split_new_index_with,
};
use crate::error::QuorixError;
use crate::ids::{IndexUuid, NodeId};

fn nid(name: &str) -> NodeId {
    NodeId::new(name).expect("node id")
}

fn node(name: &str, data: bool) -> ClusterNode {
    ClusterNode {
        id: nid(name),
        raft_id: xxhash_rust::xxh3::xxh3_64(name.as_bytes()) | 1,
        name: name.to_owned(),
        control_addr: format!("{name}:9300"),
        data_addr: format!("{name}:9301"),
        http_addr: format!("{name}:9200"),
        roles: if data {
            vec!["data".to_owned(), "cluster_manager".to_owned()]
        } else {
            vec!["cluster_manager".to_owned()]
        },
        version: "3.10.1".to_owned(),
        attributes: Default::default(),
        present: true,
        placement_version: PLACEMENT_VERSION,
        process_id: format!("{name}-1"),
    }
}

fn empty() -> ClusterState {
    ClusterState::empty(IndexUuid::from_bytes([7; 16]), "placement")
}

#[test]
fn a_cluster_gets_its_uuid_once() {
    let uuid = IndexUuid::from_bytes([9; 16]);
    let named = step(
        &ClusterState::empty(IndexUuid::NIL, "placement"),
        ClusterStateDelta::SetClusterUuid { cluster_uuid: uuid },
    );
    assert_eq!(named.cluster_uuid, uuid);
    let again = named
        .apply_delta_pure(ClusterStateDelta::SetClusterUuid { cluster_uuid: uuid })
        .expect("the same uuid");
    assert!(!again.mutated);
    for refused in [IndexUuid::from_bytes([8; 16]), IndexUuid::NIL] {
        assert!(
            named
                .apply_delta_pure(ClusterStateDelta::SetClusterUuid {
                    cluster_uuid: refused
                })
                .is_err()
        );
    }
}

fn step(state: &ClusterState, delta: ClusterStateDelta) -> ClusterState {
    let transition = state.apply_delta_pure(delta).expect("delta applies");
    assert!(transition.mutated, "delta was expected to change the state");
    assert_eq!(transition.next_state.state_version, state.state_version + 1);
    transition.next_state
}

fn join(state: &ClusterState, name: &str) -> ClusterState {
    step(
        state,
        ClusterStateDelta::NodeJoined {
            node: node(name, true),
        },
    )
}

fn leave(state: &ClusterState, name: &str) -> ClusterState {
    step(state, ClusterStateDelta::NodeLeft { node_id: nid(name) })
}

fn create(state: &ClusterState, byte: u8, replicas: u32) -> ClusterState {
    step(
        state,
        ClusterStateDelta::CreateIndex {
            uuid: IndexUuid::from_bytes([byte; 16]),
            name: format!("index-{byte}"),
            settings: IndexSettings::new(1, replicas),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    )
}

fn started(state: &ClusterState, byte: u8, name: &str) -> ClusterState {
    let uuid = IndexUuid::from_bytes([byte; 16]);
    let term = state.indices[&uuid].allocation.primary_term;
    step(
        state,
        ClusterStateDelta::CopyStarted {
            index_uuid: uuid,
            shard: 0,
            node_id: nid(name),
            primary_term: term,
            recovery_id: listing(state, byte, name),
        },
    )
}

fn listing(state: &ClusterState, byte: u8, name: &str) -> Option<u64> {
    let a = &state.indices[&IndexUuid::from_bytes([byte; 16])].allocation;
    a.recovery_ids.get(&nid(name)).copied()
}

fn alloc(state: &ClusterState, byte: u8) -> (u64, Option<String>, Vec<String>, Vec<String>) {
    let a = &state.indices[&IndexUuid::from_bytes([byte; 16])].allocation;
    let names = |v: &[NodeId]| v.iter().map(|n| n.to_string()).collect::<Vec<_>>();
    (
        a.primary_term,
        a.primary.as_ref().map(ToString::to_string),
        names(&a.in_sync),
        names(&a.recovering),
    )
}

fn strs(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

#[test]
fn joins_place_copies_in_data_order() {
    let state = join(&empty(), "a");
    let state = create(&state, 1, 1);
    assert_eq!(
        alloc(&state, 1),
        (1, Some("a".into()), strs(&["a"]), vec![])
    );

    let state = join(&state, "b");
    assert_eq!(
        alloc(&state, 1),
        (1, Some("a".into()), strs(&["a"]), strs(&["b"]))
    );
    let state = started(&state, 1, "b");
    assert_eq!(
        alloc(&state, 1),
        (1, Some("a".into()), strs(&["a", "b"]), vec![])
    );

    // A third node is not wanted for r = 1, an r = 2 index uses all three.
    let state = join(&state, "c");
    assert_eq!(alloc(&state, 1).3, Vec::<String>::new());
    let state = create(&state, 2, 2);
    let (_, primary, in_sync, recovering) = alloc(&state, 2);
    assert_eq!(in_sync.len(), 1);
    assert_eq!(primary.as_deref(), Some(in_sync[0].as_str()));
    assert_eq!(recovering.len(), 2);

    // Routing is derived from the allocation.
    let shards = &state.indices[&IndexUuid::from_bytes([1; 16])].shards;
    assert_eq!(shards.len(), 2);
    assert!(shards.iter().all(|s| s.state == ShardState::Started));
}

#[test]
fn index_without_allocation_gets_one_when_the_first_data_node_joins() {
    let state = create(&empty(), 1, 0);
    assert_eq!(alloc(&state, 1), (0, None, vec![], vec![]));
    // A node without the data role changes nothing about copies.
    let state = step(
        &state,
        ClusterStateDelta::NodeJoined {
            node: node("m", false),
        },
    );
    assert_eq!(alloc(&state, 1).1, None);
    assert!(state.data_order.is_empty());

    let state = join(&state, "a");
    assert_eq!(
        alloc(&state, 1),
        (1, Some("a".into()), strs(&["a"]), vec![])
    );
    let shards = &state.indices[&IndexUuid::from_bytes([1; 16])].shards;
    assert_eq!(shards[0].state, ShardState::Started);
}

#[test]
fn losses_promote_and_red_indices_wait_for_their_node() {
    let mut state = join(&empty(), "a");
    state = create(&state, 1, 1);
    state = join(&state, "b");
    state = started(&state, 1, "b");

    // Primary leaves: b is promoted with a higher term, a is no longer in sync.
    state = leave(&state, "a");
    assert_eq!(
        alloc(&state, 1),
        (2, Some("b".into()), strs(&["b"]), vec![])
    );

    // The last in-sync node leaves: red, nothing changes the list.
    state = leave(&state, "b");
    assert_eq!(alloc(&state, 1), (2, None, strs(&["b"]), vec![]));
    let shards = &state.indices[&IndexUuid::from_bytes([1; 16])].shards;
    assert!(
        shards
            .iter()
            .all(|s| s.state == ShardState::Unassigned || s.node_id.is_none())
    );

    // a returns first: it is stale and may not become primary.
    state = join(&state, "a");
    assert_eq!(alloc(&state, 1), (2, None, strs(&["b"]), strs(&["a"])));

    // b returns: primary again with a new term, a recovers from it.
    state = join(&state, "b");
    assert_eq!(
        alloc(&state, 1),
        (3, Some("b".into()), strs(&["b"]), strs(&["a"]))
    );
}

#[test]
fn release_moves_wanted_copies_and_refuses_the_only_copy() {
    let mut state = join(&empty(), "a");
    state = join(&state, "b");
    state = join(&state, "c");
    state = create(&state, 1, 1); // a (primary) + b recovering
    state = started(&state, 1, "b");
    state = leave(&state, "b");
    assert_eq!(
        alloc(&state, 1),
        (1, Some("a".into()), strs(&["a"]), vec![])
    );

    // Present nodes cannot be released.
    let err = state
        .apply_delta_pure(ClusterStateDelta::NodeReleased { node_id: nid("a") })
        .expect_err("present node");
    assert!(matches!(err, QuorixError::IllegalArgument { .. }));

    state = step(
        &state,
        ClusterStateDelta::NodeReleased { node_id: nid("b") },
    );
    assert_eq!(
        state
            .data_order
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        strs(&["a", "c"])
    );
    assert_eq!(
        alloc(&state, 1),
        (1, Some("a".into()), strs(&["a"]), strs(&["c"]))
    );

    // A released node is forgotten and may join again later at the end of the order.
    assert!(state.node(&nid("b")).is_none());
    let back = join(&state, "b");
    assert_eq!(
        back.data_order
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        strs(&["a", "c", "b"])
    );

    // Releasing twice changes nothing.
    let again = state
        .apply_delta_pure(ClusterStateDelta::NodeReleased { node_id: nid("b") })
        .expect("idempotent");
    assert!(!again.mutated);

    // a holds the only copy of an r = 0 index and is absent: it must not be released.
    state = create(&state, 2, 0);
    assert_eq!(alloc(&state, 2).1.as_deref(), Some("a"));
    state = leave(&state, "a");
    let err = state
        .apply_delta_pure(ClusterStateDelta::NodeReleased { node_id: nid("a") })
        .expect_err("only copy");
    assert!(matches!(err, QuorixError::IllegalArgument { .. }));
}

#[test]
fn replica_changes_add_and_drop_copies() {
    let mut state = join(&empty(), "a");
    state = join(&state, "b");
    state = join(&state, "c");
    state = create(&state, 1, 0);
    assert_eq!(
        alloc(&state, 1),
        (1, Some("a".into()), strs(&["a"]), vec![])
    );

    let set = |state: &ClusterState, replicas: u32| {
        step(
            state,
            ClusterStateDelta::UpdateSettings {
                index_uuid: IndexUuid::from_bytes([1; 16]),
                update: IndexSettingsUpdate {
                    number_of_replicas: Some(replicas),
                    ..IndexSettingsUpdate::default()
                },
            },
        )
    };
    state = set(&state, 2);
    assert_eq!(alloc(&state, 1).3, strs(&["b", "c"]));
    state = started(&state, 1, "b");
    state = started(&state, 1, "c");
    assert_eq!(alloc(&state, 1).2, strs(&["a", "b", "c"]));
    assert_eq!(
        state.indices[&IndexUuid::from_bytes([1; 16])].shards.len(),
        3
    );

    state = set(&state, 0);
    assert_eq!(
        alloc(&state, 1),
        (1, Some("a".into()), strs(&["a"]), vec![])
    );
}

#[test]
fn copy_events_check_the_term_and_are_safe_to_repeat() {
    let mut state = join(&empty(), "a");
    state = join(&state, "b");
    state = create(&state, 1, 1);
    let uuid = IndexUuid::from_bytes([1; 16]);

    let stale = state.apply_delta_pure(ClusterStateDelta::CopyStarted {
        index_uuid: uuid,
        shard: 0,
        node_id: nid("b"),
        primary_term: 0,
        recovery_id: None,
    });
    assert!(matches!(stale, Err(QuorixError::VersionConflict { .. })));
    let stale = state.apply_delta_pure(ClusterStateDelta::CopyFailed {
        index_uuid: uuid,
        shard: 0,
        node_id: nid("b"),
        primary_term: 9,
    });
    assert!(matches!(stale, Err(QuorixError::VersionConflict { .. })));

    state = started(&state, 1, "b");
    let again = state
        .apply_delta_pure(ClusterStateDelta::CopyStarted {
            index_uuid: uuid,
            shard: 0,
            node_id: nid("b"),
            primary_term: 1,
            recovery_id: None,
        })
        .expect("started twice");
    assert!(!again.mutated);

    let fail = |node: &str| ClusterStateDelta::CopyFailed {
        index_uuid: uuid,
        shard: 0,
        node_id: nid(node),
        primary_term: 1,
    };
    // `CopyFailed` must stay refused for the primary so log replay matches 1.2.1.
    assert!(matches!(
        state.apply_delta_pure(fail("a")),
        Err(QuorixError::IllegalArgument { .. })
    ));
    state = step(&state, fail("b"));
    assert_eq!(
        alloc(&state, 1),
        (1, Some("a".into()), strs(&["a"]), strs(&["b"]))
    );
    assert!(
        !state
            .apply_delta_pure(fail("b"))
            .expect("failed twice")
            .mutated
    );
}

#[test]
fn membership_deltas_are_safe_to_repeat() {
    let state = join(&empty(), "a");
    let again = state
        .apply_delta_pure(ClusterStateDelta::NodeJoined {
            node: node("a", true),
        })
        .expect("join twice");
    assert!(!again.mutated);

    let state = leave(&state, "a");
    assert!(
        !state
            .apply_delta_pure(ClusterStateDelta::NodeLeft { node_id: nid("a") })
            .expect("leave twice")
            .mutated
    );
    let unknown = state.apply_delta_pure(ClusterStateDelta::NodeLeft { node_id: nid("zz") });
    assert!(matches!(unknown, Err(QuorixError::ResourceNotFound { .. })));
}

#[test]
fn repeat_safe_flags_match_what_a_second_application_does() {
    let state = create(&join(&empty(), "a"), 1, 0);
    let uuid = IndexUuid::from_bytes([1; 16]);

    let create_again = ClusterStateDelta::CreateIndex {
        uuid,
        name: "index-1".to_owned(),
        settings: IndexSettings::new(1, 0),
        mapping: IndexMapping::default(),
        shards: Vec::new(),
        primary_terms: Vec::new(),
    };
    assert!(create_again.is_repeat_safe());
    let again = state.apply_delta_pure(create_again).expect("create twice");
    assert!(!again.mutated);
    assert_eq!(again.next_state, state);

    // Another index under the same name is still refused.
    let other = ClusterStateDelta::CreateIndex {
        uuid: IndexUuid::from_bytes([2; 16]),
        name: "index-1".to_owned(),
        settings: IndexSettings::new(1, 0),
        mapping: IndexMapping::default(),
        shards: Vec::new(),
        primary_terms: Vec::new(),
    };
    assert!(matches!(
        state.apply_delta_pure(other),
        Err(QuorixError::ResourceAlreadyExists { .. })
    ));

    let delete = ClusterStateDelta::DeleteIndex { index_uuid: uuid };
    assert!(!delete.is_repeat_safe());
    let gone = step(&state, delete.clone());
    assert!(gone.apply_delta_pure(delete).is_err());
}

#[test]
fn raft_ids_cannot_collide_or_change() {
    let state = join(&empty(), "a");
    let mut clash = node("b", true);
    clash.raft_id = node("a", true).raft_id;
    assert!(
        state
            .apply_delta_pure(ClusterStateDelta::NodeJoined { node: clash })
            .is_err()
    );
    let mut changed = node("a", true);
    changed.raft_id ^= 2;
    assert!(
        state
            .apply_delta_pure(ClusterStateDelta::NodeJoined { node: changed })
            .is_err()
    );
}

#[test]
fn old_index_metadata_without_allocation_still_decodes() {
    let state = create(&join(&empty(), "a"), 1, 0);
    let meta = &state.indices[&IndexUuid::from_bytes([1; 16])];
    let mut value = serde_json::to_value(&**meta).expect("encode");
    value
        .as_object_mut()
        .expect("object")
        .remove("allocation")
        .expect("allocation present");
    let decoded: super::IndexMetadata = serde_json::from_value(value).expect("decode old form");
    assert_eq!(decoded.allocation, super::IndexAllocation::default());
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const POOL: [&str; 5] = ["n0", "n1", "n2", "n3", "m0"];

fn random_delta(rng: &mut Rng, state: &ClusterState, next_index: &mut u8) -> ClusterStateDelta {
    let mut uuids: Vec<IndexUuid> = state.indices.keys().copied().collect();
    uuids.sort();
    let pick_node = |rng: &mut Rng| nid(POOL[rng.below(POOL.len())]);
    match rng.below(13) {
        10 => {
            const SETTINGS: [&str; 8] = [
                "{}",
                "{\"cluster.routing.allocation.exclude._name\":\"n1\"}",
                "{\"cluster.routing.allocation.exclude._name\":\"n0,n2\"}",
                "{\"cluster.routing.rebalance.enable\":\"none\"}",
                "{\"cluster.routing.allocation.cluster_concurrent_rebalance\":\"1\"}",
                "{\"cluster.routing.allocation.allow_rebalance\":\"always\"}",
                "{\"cluster.routing.allocation.enable\":\"primaries\"}",
                "{\"cluster.routing.allocation.total_shards_per_node\":\"3\"}",
            ];
            ClusterStateDelta::PutCustom {
                kind: "cluster_settings".to_owned(),
                id: "persistent".to_owned(),
                value: SETTINGS[rng.below(SETTINGS.len())].to_owned(),
            }
        }
        11 if !uuids.is_empty() => ClusterStateDelta::UpdateSettings {
            index_uuid: uuids[rng.below(uuids.len())],
            update: IndexSettingsUpdate {
                extra: std::collections::BTreeMap::from([(
                    "index.routing.allocation.exclude._name".to_owned(),
                    [None, Some("n3".to_owned()), Some("n1".to_owned())][rng.below(3)].clone(),
                )]),
                ..IndexSettingsUpdate::default()
            },
        },
        12 if !uuids.is_empty() => {
            let uuid = uuids[rng.below(uuids.len())];
            let a = &state.indices[&uuid].allocation;
            if rng.below(2) == 0 {
                ClusterStateDelta::MoveCopy {
                    index_uuid: uuid,
                    shard: 0,
                    from_node: a.wanted.first().cloned().unwrap_or_else(|| pick_node(rng)),
                    to_node: pick_node(rng),
                }
            } else {
                ClusterStateDelta::CancelMove {
                    index_uuid: uuid,
                    shard: 0,
                    node_id: pick_node(rng),
                }
            }
        }
        0..=2 => {
            let name = POOL[rng.below(POOL.len())];
            ClusterStateDelta::NodeJoined {
                node: node(name, name.starts_with('n')),
            }
        }
        3 | 4 => ClusterStateDelta::NodeLeft {
            node_id: pick_node(rng),
        },
        5 => ClusterStateDelta::NodeReleased {
            node_id: pick_node(rng),
        },
        6 if *next_index < 40 => {
            *next_index += 1;
            ClusterStateDelta::CreateIndex {
                uuid: IndexUuid::from_bytes([*next_index; 16]),
                name: format!("index-{next_index}"),
                settings: IndexSettings::new(1, rng.below(3) as u32),
                mapping: IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            }
        }
        7 if !uuids.is_empty() => ClusterStateDelta::UpdateSettings {
            index_uuid: uuids[rng.below(uuids.len())],
            update: IndexSettingsUpdate {
                number_of_replicas: Some(rng.below(3) as u32),
                ..IndexSettingsUpdate::default()
            },
        },
        8 | 9 if !uuids.is_empty() => {
            let uuid = uuids[rng.below(uuids.len())];
            let a = &state.indices[&uuid].allocation;
            let term = if rng.below(8) == 0 {
                a.primary_term.wrapping_sub(1)
            } else {
                a.primary_term
            };
            let started = rng.below(3) != 0;
            let pool: Vec<&NodeId> = if started {
                a.recovering.iter().collect()
            } else {
                a.in_sync.iter().collect()
            };
            let node_id = if pool.is_empty() {
                pick_node(rng)
            } else {
                pool[rng.below(pool.len())].clone()
            };
            if let Some(step) = a.moves.first()
                && rng.below(3) == 0
            {
                ClusterStateDelta::MoveFinished {
                    index_uuid: uuid,
                    shard: 0,
                    primary_term: term,
                    source: step.from.clone(),
                    target: step.to.clone(),
                }
            } else if started {
                let recovery_id = a.recovery_ids.get(&node_id).copied();
                ClusterStateDelta::CopyStarted {
                    index_uuid: uuid,
                    shard: 0,
                    node_id,
                    primary_term: term,
                    recovery_id,
                }
            } else {
                ClusterStateDelta::CopyFailed {
                    index_uuid: uuid,
                    shard: 0,
                    node_id,
                    primary_term: term,
                }
            }
        }
        _ => ClusterStateDelta::NodeJoined {
            node: node("n0", true),
        },
    }
}

fn check_step(
    before: &ClusterState,
    delta: &ClusterStateDelta,
    after: &ClusterState,
    had_primary: &mut BTreeSet<IndexUuid>,
) {
    let present = |n: &NodeId| after.nodes.get(n).is_some_and(|c| c.present);
    let healthy = after.data_order.iter().all(present);
    for (uuid, meta) in after.indices.iter() {
        let a = &meta.allocation;
        let r = meta.settings.number_of_replicas as usize;

        let distinct: BTreeSet<&NodeId> = a.copies().collect();
        assert_eq!(
            distinct.len(),
            a.in_sync.len() + a.recovering.len(),
            "duplicate copy"
        );
        assert!(a.recovering.iter().all(&present), "absent node recovers");
        if let Some(primary) = &a.primary {
            assert!(a.in_sync.contains(primary), "primary not in sync");
            assert!(present(primary), "absent primary");
            had_primary.insert(*uuid);
        }
        if had_primary.contains(uuid) {
            assert!(!a.in_sync.is_empty(), "in_sync emptied");
        }

        if let Some(old) = before.indices.get(uuid) {
            let old_meta = old;
            let old = &old.allocation;
            let loses_copies = matches!(
                delta,
                ClusterStateDelta::NodeLeft { .. }
                    | ClusterStateDelta::NodeReleased { .. }
                    | ClusterStateDelta::CopyFailed { .. }
            );
            if let ClusterStateDelta::MoveFinished {
                index_uuid,
                source,
                target,
                ..
            } = delta
                && index_uuid == uuid
            {
                // Only the source goes, and only for a target that is in sync.
                assert!(a.in_sync.contains(target), "finished without the target");
                assert!(
                    old.in_sync
                        .iter()
                        .all(|n| n == source || a.in_sync.contains(n)),
                    "a copy besides the source went with {delta:?}"
                );
            } else if !loses_copies {
                assert!(
                    a.in_sync.len() >= old.in_sync.len().min(r + 1),
                    "fewer in-sync copies after {delta:?}: {:?} -> {:?}",
                    old.in_sync,
                    a.in_sync
                );
            }
            let _ = old_meta;
            let moved = a.primary.is_some() && a.primary != old.primary;
            if moved {
                assert_eq!(
                    a.primary_term,
                    old.primary_term + 1,
                    "term must rise on a new primary"
                );
                let new = a.primary.as_ref().expect("primary");
                // The copy that this very step reports as complete may take over at once.
                let completed = matches!(
                    delta,
                    ClusterStateDelta::CopyStarted { index_uuid, node_id, .. }
                        if index_uuid == uuid && node_id == new
                );
                assert!(
                    old.in_sync.is_empty() || old.in_sync.contains(new) || completed,
                    "new primary was not in sync"
                );
            } else {
                assert_eq!(
                    a.primary_term, old.primary_term,
                    "term rose without a new primary"
                );
            }
        }

        let wanted: BTreeSet<&NodeId> = a.wanted.iter().collect();
        assert_eq!(wanted.len(), a.wanted.len(), "duplicate wanted node");
        assert!(a.wanted.len() <= r + 1, "more places than copies");
        assert!(
            a.wanted.iter().all(|n| after.data_order.contains(n)),
            "a place on a node that is not a data node"
        );
        assert!(
            a.recovering.iter().all(|n| wanted.contains(n)),
            "recovering node is not wanted"
        );
        if !a.wanted.is_empty() && a.wanted.iter().all(|n| a.in_sync.contains(n)) {
            // The source of a move stays until the primary has committed its end.
            assert!(
                a.in_sync
                    .iter()
                    .all(|n| wanted.contains(n) || a.moves.iter().any(|m| m.from == *n)),
                "old copy outlived its successor"
            );
        }
        let _ = healthy;
        let replicas_shown = meta.shards.iter().filter(|s| !s.primary).count();
        assert_eq!(replicas_shown, r * meta.settings.number_of_shards as usize);
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "thousands of steps of safe code, minutes under the interpreter"
)]
fn random_sequences_keep_the_placement_invariants() {
    for seed in 1..=24u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let start = step(&empty(), set_placement(&empty()));
        let mut state = start.clone();
        let mut replay = Vec::new();
        let mut had_primary = BTreeSet::new();
        let mut next_index = 0u8;
        for _ in 0..400 {
            let delta = random_delta(&mut rng, &state, &mut next_index);
            match state.apply_delta_pure(delta.clone()) {
                Ok(transition) => {
                    if transition.mutated {
                        assert_eq!(transition.next_state.state_version, state.state_version + 1);
                        check_step(
                            &state,
                            &transition.canonical_delta,
                            &transition.next_state,
                            &mut had_primary,
                        );
                        replay.push(transition.canonical_delta);
                        state = transition.next_state;
                    } else {
                        assert_eq!(transition.next_state, state);
                    }
                }
                Err(err) => {
                    // A stale term is always a version conflict.
                    if let ClusterStateDelta::CopyStarted {
                        index_uuid,
                        primary_term,
                        ..
                    }
                    | ClusterStateDelta::CopyFailed {
                        index_uuid,
                        primary_term,
                        ..
                    } = &delta
                        && state.indices[index_uuid].allocation.primary_term != *primary_term
                    {
                        assert!(matches!(err, QuorixError::VersionConflict { .. }));
                    }
                }
            }
        }

        // The planner comes to rest, and then the copies are even.
        let rested = rest(&state);
        assert_even(&rested, seed);

        // The logged deltas rebuild the same state (replay on a restart).
        let mut rebuilt = start;
        for delta in replay {
            rebuilt = rebuilt.apply_delta_pure(delta).expect("replay").next_state;
        }
        assert_eq!(rebuilt, state, "replay diverged for seed {seed}");
    }
}

fn apply(state: &ClusterState, delta: ClusterStateDelta) -> ClusterState {
    state
        .apply_delta_pure(delta)
        .expect("delta applies")
        .next_state
}

/// Takes the rules away, brings every data node back and finishes every recovery.
fn rest(state: &ClusterState) -> ClusterState {
    let mut state = state.clone();
    if state
        .custom_value("cluster_settings", "persistent")
        .is_some()
    {
        state = apply(
            &state,
            ClusterStateDelta::DeleteCustom {
                kind: "cluster_settings".to_owned(),
                id: "persistent".to_owned(),
            },
        );
    }
    let mut uuids: Vec<IndexUuid> = state.indices.keys().copied().collect();
    uuids.sort();
    for uuid in uuids {
        if state.indices[&uuid]
            .settings
            .extra
            .contains_key("index.routing.allocation.exclude._name")
        {
            state = apply(
                &state,
                ClusterStateDelta::UpdateSettings {
                    index_uuid: uuid,
                    update: IndexSettingsUpdate {
                        extra: std::collections::BTreeMap::from([(
                            "index.routing.allocation.exclude._name".to_owned(),
                            None,
                        )]),
                        ..IndexSettingsUpdate::default()
                    },
                },
            );
        }
    }
    for name in ["n0", "n1", "n2", "n3"] {
        state = apply(
            &state,
            ClusterStateDelta::NodeJoined {
                node: node(name, true),
            },
        );
    }
    finish_recoveries(state)
}

/// Reports every recovery as complete and ends every move, one after the other, until none is
/// left.
fn finish_recoveries(mut state: ClusterState) -> ClusterState {
    for _ in 0..10_000 {
        let Some(next) = next_report(&state) else {
            return state;
        };
        state = apply(&state, next);
    }
    panic!("the planner does not come to rest");
}

/// What the nodes would commit next: a finished recovery, or the end of a move.
fn next_report(state: &ClusterState) -> Option<ClusterStateDelta> {
    let mut uuids: Vec<IndexUuid> = state.indices.keys().copied().collect();
    uuids.sort();
    uuids.iter().find_map(|uuid| {
        let a = &state.indices[uuid].allocation;
        a.primary.as_ref()?;
        let (index_uuid, primary_term) = (*uuid, a.primary_term);
        if let Some(node) = a.recovering.first() {
            return Some(ClusterStateDelta::CopyStarted {
                index_uuid,
                shard: 0,
                node_id: node.clone(),
                primary_term,
                recovery_id: a.recovery_ids.get(node).copied(),
            });
        }
        let step = a.moves.iter().find(|m| a.in_sync.contains(&m.to))?;
        Some(ClusterStateDelta::MoveFinished {
            index_uuid,
            shard: 0,
            primary_term,
            source: step.from.clone(),
            target: step.to.clone(),
        })
    })
}

/// Copies per data node, counted over the places of the indices.
fn loads(state: &ClusterState) -> Vec<usize> {
    state
        .data_order
        .iter()
        .map(|node| {
            state
                .indices
                .values()
                .filter(|meta| meta.allocation.in_sync.contains(node))
                .count()
        })
        .collect()
}

fn assert_even(state: &ClusterState, seed: u64) {
    let complete = state.indices.values().all(|meta| {
        let a = &meta.allocation;
        let r = meta.settings.number_of_replicas as usize;
        a.primary.is_some()
            && a.wanted.len() == r + 1
            && a.in_sync.len() == r + 1
            && a.recovering.is_empty()
    });
    if !complete {
        return;
    }
    let counts = loads(state);
    let (low, high) = (
        counts.iter().min().copied().unwrap_or(0),
        counts.iter().max().copied().unwrap_or(0),
    );
    assert!(
        high - low < 2,
        "seed {seed}: copies per node {counts:?} are uneven at rest"
    );
}

// ----- spreading copies over the nodes ---------------------------------------------------------

/// A cluster of `names` that places copies the new way.
fn nodes_up(names: &[&str]) -> ClusterState {
    let state = names.iter().fold(empty(), |state, name| join(&state, name));
    step(&state, set_placement(&state))
}

fn set_placement(state: &ClusterState) -> ClusterStateDelta {
    ClusterStateDelta::SetPlacementVersion {
        version: PLACEMENT_VERSION,
        nodes: state.nodes.keys().cloned().collect(),
    }
}

fn put_settings(state: &ClusterState, json: &str) -> ClusterState {
    step(
        state,
        ClusterStateDelta::PutCustom {
            kind: "cluster_settings".to_owned(),
            id: "persistent".to_owned(),
            value: json.to_owned(),
        },
    )
}

fn wanted_of(state: &ClusterState, byte: u8) -> Vec<String> {
    state.indices[&IndexUuid::from_bytes([byte; 16])]
        .allocation
        .wanted
        .iter()
        .map(ToString::to_string)
        .collect()
}

fn moving(state: &ClusterState) -> usize {
    state
        .indices
        .values()
        .filter(|meta| meta.allocation.is_moving())
        .count()
}

/// Never fewer in-sync copies than an index has wanted places, or than it had before.
fn assert_no_copy_lost(before: &ClusterState, after: &ClusterState) {
    for (uuid, old) in before.indices.iter() {
        let new = &after.indices[uuid].allocation;
        assert!(
            new.in_sync.len() >= old.allocation.in_sync.len().min(new.wanted.len()),
            "in-sync copies fell: {:?} -> {:?}",
            old.allocation.in_sync,
            new.in_sync
        );
    }
}

fn create_with(
    state: &ClusterState,
    byte: u8,
    replicas: u32,
    extra: &[(&str, &str)],
) -> ClusterState {
    let mut settings = IndexSettings::new(1, replicas);
    for (key, value) in extra {
        settings
            .extra
            .insert((*key).to_owned(), (*value).to_owned());
    }
    step(
        state,
        ClusterStateDelta::CreateIndex {
            uuid: IndexUuid::from_bytes([byte; 16]),
            name: format!("index-{byte}"),
            settings,
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    )
}

#[test]
fn new_indices_go_to_the_nodes_with_the_fewest_copies() {
    let mut state = nodes_up(&["a", "b", "c"]);
    state = create(&state, 1, 1);
    assert_eq!(wanted_of(&state, 1), strs(&["a", "b"]));
    assert_eq!(alloc(&state, 1).1.as_deref(), Some("a"));

    // a and b hold a copy each, c none: c comes first and gets the primary (no primary yet).
    state = create(&state, 2, 1);
    assert_eq!(wanted_of(&state, 2), strs(&["c", "a"]));
    assert_eq!(alloc(&state, 2).1.as_deref(), Some("c"));

    // Now a holds two copies, b and c one: b takes the single copy.
    state = create(&state, 3, 0);
    assert_eq!(wanted_of(&state, 3), strs(&["b"]));
    assert_eq!(alloc(&state, 3).1.as_deref(), Some("b"));
}

#[test]
fn state_written_before_the_wanted_nodes_were_kept_does_not_move() {
    let old: super::IndexAllocation = serde_json::from_str(
        r#"{"primary_term":1,"primary":"a","in_sync":["a","b"],"recovering":[]}"#,
    )
    .expect("decode the old form");
    assert!(old.wanted.is_empty());

    let mut state = nodes_up(&["a", "b"]);
    state = create(&state, 1, 1);
    state = started(&state, 1, "b");
    // Forget the wanted nodes, as a state written by the previous version has.
    let uuid = IndexUuid::from_bytes([1; 16]);
    let meta = &state.indices[&uuid];
    let mut legacy = (**meta).clone();
    legacy.allocation.wanted.clear();
    let mut indices = (*state.indices).clone();
    indices.insert(uuid, std::sync::Arc::new(legacy));
    state.indices = std::sync::Arc::new(indices);

    // A third node arrives: the index stays where it is; only its wanted nodes are written.
    let after = join(&state, "c");
    assert_eq!(
        alloc(&after, 1),
        (1, Some("a".into()), strs(&["a", "b"]), vec![])
    );
    assert_eq!(wanted_of(&after, 1), strs(&["a", "b"]));
}

#[test]
fn a_joining_node_takes_copies_a_few_at_a_time() {
    let mut state = nodes_up(&["a", "b"]);
    for byte in 1..=6 {
        state = create(&state, byte, 1);
    }
    state = finish_recoveries(state);
    assert_eq!(loads(&state), vec![6, 6]);

    let before = state.clone();
    state = join(&state, "c");
    assert_no_copy_lost(&before, &state);
    // The default allows two copies to move at the same time.
    assert_eq!(moving(&state), 2);

    let mut finished = 0;
    while let Some(report) = next_report(&state) {
        finished += usize::from(matches!(report, ClusterStateDelta::MoveFinished { .. }));
        let before = state.clone();
        state = step(&state, report);
        assert_no_copy_lost(&before, &state);
        assert!(moving(&state) <= 2);
    }
    assert_eq!(loads(&state), vec![4, 4, 4]);
    // Four copies move, none more than once.
    assert_eq!(finished, 4);
}

#[test]
fn rebalancing_follows_its_settings() {
    let mut state = nodes_up(&["a", "b"]);
    for byte in 1..=4 {
        state = create(&state, byte, 1);
    }
    state = finish_recoveries(state);
    state = put_settings(&state, r#"{"cluster.routing.rebalance.enable":"none"}"#);
    state = join(&state, "c");
    assert_eq!(moving(&state), 0);

    state = put_settings(
        &state,
        r#"{"cluster.routing.allocation.cluster_concurrent_rebalance":"1"}"#,
    );
    assert_eq!(moving(&state), 1);

    // Only primaries may move: copies that hold a replica stay, a move needs a primary copy.
    let mut state = nodes_up(&["a", "b"]);
    for byte in 1..=4 {
        state = create(&state, byte, 1);
    }
    state = finish_recoveries(state);
    state = put_settings(&state, r#"{"cluster.routing.rebalance.enable":"replicas"}"#);
    state = join(&state, "c");
    let moves: Vec<_> = state
        .indices
        .values()
        .filter(|m| m.allocation.is_moving())
        .collect();
    assert_eq!(moves.len(), 2);
    assert!(moves.iter().all(|m| {
        let a = &m.allocation;
        a.moves.iter().all(|m| a.primary.as_ref() != Some(&m.from))
    }));
}

#[test]
fn rebalancing_waits_for_unassigned_copies_unless_told_not_to() {
    let mut state = nodes_up(&["a", "b"]);
    for byte in 1..=4 {
        state = create(&state, byte, 1);
    }
    state = finish_recoveries(state);
    // An index that wants more copies than there are nodes keeps a copy unassigned.
    state = create(&state, 9, 5);
    state = join(&state, "c");
    assert_eq!(moving(&state), 0);
    state = put_settings(
        &state,
        r#"{"cluster.routing.allocation.allow_rebalance":"always"}"#,
    );
    assert!(moving(&state) > 0);
}

#[test]
fn excluding_a_node_moves_its_copies_away() {
    for (key, value) in [
        ("_name", "a"),
        ("_ip", "a"),
        ("_host", "a"),
        ("_id", "a"),
        ("rack", "r1"),
    ] {
        let mut state = nodes_up(&["a", "b", "c"]);
        state = step(
            &state,
            ClusterStateDelta::NodeJoined {
                node: ClusterNode {
                    attributes: [("rack".to_owned(), "r1".to_owned())].into(),
                    ..node("a", true)
                },
            },
        );
        for byte in 1..=3 {
            state = create(&state, byte, 1);
            let recovering = alloc(&state, byte).3[0].clone();
            state = started(&state, byte, &recovering);
        }
        assert!(
            state
                .indices
                .values()
                .any(|m| m.allocation.in_sync.contains(&nid("a")))
        );

        let before = state.clone();
        state = put_settings(
            &state,
            &format!(r#"{{"cluster.routing.allocation.exclude.{key}":"{value}"}}"#),
        );
        assert_no_copy_lost(&before, &state);
        state = finish_recoveries(state);
        for meta in state.indices.values() {
            let a = &meta.allocation;
            assert!(
                !a.in_sync.contains(&nid("a")),
                "{key}: a still holds a copy"
            );
            assert_eq!(a.in_sync.len(), 2, "{key}: copies lost");
            assert!(!a.wanted.contains(&nid("a")));
        }
    }
}

#[test]
fn index_filters_limits_and_enable_switches_decide_where_copies_go() {
    let state = nodes_up(&["a", "b", "c"]);
    // `require` pins an index to a node.
    let pinned = create_with(
        &state,
        1,
        0,
        &[("index.routing.allocation.require._name", "c")],
    );
    assert_eq!(wanted_of(&pinned, 1), strs(&["c"]));
    // `exclude` keeps a node out; the other two hold both copies.
    let kept_out = create_with(
        &state,
        2,
        1,
        &[("index.routing.allocation.exclude._name", "a")],
    );
    assert_eq!(wanted_of(&kept_out, 2), strs(&["b", "c"]));

    // At most one shard of the cluster per node: the fourth index has no place until it is lifted.
    let mut limited = put_settings(
        &state,
        r#"{"cluster.routing.allocation.total_shards_per_node":"1"}"#,
    );
    for byte in 1..=4 {
        limited = create(&limited, byte, 0);
    }
    assert_eq!(alloc(&limited, 4).1, None);
    limited = put_settings(
        &limited,
        r#"{"cluster.routing.allocation.total_shards_per_node":"2"}"#,
    );
    assert!(alloc(&limited, 4).1.is_some());

    // An index that cannot hold its shards on one node at the index limit is never placed.
    let mut wide = state.clone();
    wide = step(
        &wide,
        ClusterStateDelta::CreateIndex {
            uuid: IndexUuid::from_bytes([5; 16]),
            name: "wide".to_owned(),
            settings: {
                let mut s = IndexSettings::new(2, 0);
                s.extra.insert(
                    "index.routing.allocation.total_shards_per_node".to_owned(),
                    "1".to_owned(),
                );
                s
            },
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    assert_eq!(alloc(&wide, 5).1, None);

    // `enable: none` leaves a new index without a primary until copies may be allocated again.
    let mut off = put_settings(&state, r#"{"cluster.routing.allocation.enable":"none"}"#);
    off = create(&off, 1, 1);
    assert_eq!(alloc(&off, 1).1, None);
    off = put_settings(&off, r#"{"cluster.routing.allocation.enable":"all"}"#);
    assert!(alloc(&off, 1).1.is_some());

    // `primaries` places the primary and leaves the replica alone.
    let mut only = put_settings(
        &state,
        r#"{"cluster.routing.allocation.enable":"primaries"}"#,
    );
    only = create(&only, 1, 1);
    assert!(alloc(&only, 1).1.is_some());
    assert!(alloc(&only, 1).3.is_empty());
    only = put_settings(&only, r#"{"cluster.routing.allocation.enable":"all"}"#);
    assert_eq!(alloc(&only, 1).3.len(), 1);
}

#[test]
fn auto_expand_replicas_follows_the_data_nodes() {
    let mut state = nodes_up(&["a", "b"]);
    state = create_with(&state, 1, 0, &[("index.auto_expand_replicas", "0-all")]);
    let replicas = |state: &ClusterState| {
        state.indices[&IndexUuid::from_bytes([1; 16])]
            .settings
            .number_of_replicas
    };
    assert_eq!(replicas(&state), 1);
    assert_eq!(wanted_of(&state, 1).len(), 2);
    state = join(&state, "c");
    assert_eq!(replicas(&state), 2);
    assert_eq!(wanted_of(&state, 1).len(), 3);
    // The routing table has the copies of the new count.
    let meta = &state.indices[&IndexUuid::from_bytes([1; 16])];
    assert_eq!(meta.shards.len(), 3);

    // An absent node keeps its place; a released one gives it up.
    state = leave(&state, "c");
    assert_eq!(replicas(&state), 2);
    state = step(
        &state,
        ClusterStateDelta::NodeReleased { node_id: nid("c") },
    );
    assert_eq!(replicas(&state), 1);
    assert_eq!(wanted_of(&state, 1).len(), 2);
}

#[test]
fn a_node_that_is_away_keeps_its_place_and_returns_without_moves() {
    let mut state = nodes_up(&["a", "b", "c"]);
    for byte in 1..=6 {
        state = create(&state, byte, 1);
    }
    state = finish_recoveries(state);
    let wanted: Vec<Vec<String>> = (1..=6).map(|b| wanted_of(&state, b)).collect();
    let counts = loads(&state);
    assert!(counts.iter().max().unwrap() - counts.iter().min().unwrap() < 2);

    state = leave(&state, "b");
    assert_eq!(
        (1..=6).map(|b| wanted_of(&state, b)).collect::<Vec<_>>(),
        wanted
    );
    state = join(&state, "b");
    state = finish_recoveries(state);
    assert_eq!(
        (1..=6).map(|b| wanted_of(&state, b)).collect::<Vec<_>>(),
        wanted
    );
    assert_eq!(moving(&state), 0);
    assert_eq!(loads(&state), counts);
}

#[test]
fn a_move_can_be_asked_for_and_cancelled() {
    let mut state = nodes_up(&["a", "b", "c"]);
    state = create(&state, 1, 0);
    let uuid = IndexUuid::from_bytes([1; 16]);
    assert_eq!(wanted_of(&state, 1), strs(&["a"]));

    let ask = |from: &str, to: &str| ClusterStateDelta::MoveCopy {
        index_uuid: uuid,
        shard: 0,
        from_node: nid(from),
        to_node: nid(to),
    };
    // Not a copy that exists, a node that already holds one.
    assert!(state.apply_delta_pure(ask("b", "c")).is_err());
    assert!(state.apply_delta_pure(ask("a", "a")).is_err());

    state = step(&state, ask("a", "b"));
    assert_eq!(wanted_of(&state, 1), strs(&["b"]));
    let a = &state.indices[&uuid].allocation;
    assert!(a.is_moving());
    assert_eq!(a.moves(), vec![(&nid("a"), &nid("b"))]);
    let shards = &state.indices[&uuid].shards;
    assert_eq!(shards.len(), 1);
    assert_eq!(shards[0].state, ShardState::Relocating);
    assert!(state.apply_delta_pure(ask("a", "c")).is_err());

    state = step(
        &state,
        ClusterStateDelta::CancelMove {
            index_uuid: uuid,
            shard: 0,
            node_id: nid("b"),
        },
    );
    assert_eq!(
        alloc(&state, 1),
        (1, Some("a".into()), strs(&["a"]), vec![])
    );
    assert_eq!(wanted_of(&state, 1), strs(&["a"]));

    state = step(&state, ask("a", "c"));
    state = started(&state, 1, "c");
    // In sync is not handed over: the primary commits that.
    assert_eq!(
        alloc(&state, 1),
        (1, Some("a".into()), strs(&["a", "c"]), vec![])
    );
    state = finish_recoveries(state);
    assert_eq!(
        alloc(&state, 1),
        (2, Some("c".into()), strs(&["c"]), vec![])
    );
    assert_eq!(state.indices[&uuid].shards[0].state, ShardState::Started);
}

#[test]
fn a_target_that_leaves_cancels_its_move() {
    let mut state = nodes_up(&["a", "b", "c"]);
    state = create(&state, 1, 0);
    let uuid = IndexUuid::from_bytes([1; 16]);
    state = step(
        &state,
        ClusterStateDelta::MoveCopy {
            index_uuid: uuid,
            from_node: nid("a"),
            to_node: nid("b"),
            shard: 0,
        },
    );
    state = leave(&state, "b");
    assert_eq!(wanted_of(&state, 1), strs(&["a"]));
    assert_eq!(
        alloc(&state, 1),
        (1, Some("a".into()), strs(&["a"]), vec![])
    );
}

#[test]
#[cfg_attr(miri, ignore = "too slow under Miri")]
fn planning_a_thousand_indices_on_fifty_nodes_stays_cheap() {
    let names: Vec<String> = (0..50).map(|i| format!("w{i:02}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut state = nodes_up(&names);
    for i in 0..1000u32 {
        let [hi, lo] = [(i / 250) as u8 + 1, (i % 250) as u8 + 1];
        state = step(
            &state,
            ClusterStateDelta::CreateIndex {
                uuid: IndexUuid::from_bytes([hi, lo, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]),
                name: format!("bulk-{i}"),
                settings: IndexSettings::new(1, 1),
                mapping: IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            },
        );
    }
    state = finish_recoveries(state);
    let counts = loads(&state);
    assert_eq!(counts.iter().sum::<usize>(), 2000);
    assert!(counts.iter().max().unwrap() - counts.iter().min().unwrap() < 2);
    // A joining node takes its share, a few copies at a time.
    state = join(&state, "w50");
    state = finish_recoveries(state);
    let counts = loads(&state);
    assert!(counts.iter().max().unwrap() - counts.iter().min().unwrap() < 2);
    assert!(counts[50] >= 2000 / 51 - 1);
}

// ----- moves in two steps, listings of recoveries and the placement version ----------------------

fn index(byte: u8) -> IndexUuid {
    IndexUuid::from_bytes([byte; 16])
}

fn move_copy(state: &ClusterState, from: &str, to: &str) -> ClusterState {
    step(
        state,
        ClusterStateDelta::MoveCopy {
            index_uuid: index(1),
            shard: 0,
            from_node: nid(from),
            to_node: nid(to),
        },
    )
}

fn finished(term: u64, from: &str, to: &str) -> ClusterStateDelta {
    ClusterStateDelta::MoveFinished {
        index_uuid: index(1),
        shard: 0,
        primary_term: term,
        source: nid(from),
        target: nid(to),
    }
}

/// Index 1 with its primary on `a` and a replica on `b`, both in sync, and a node `c`.
fn two_copies_and_a_spare() -> ClusterState {
    let mut state = nodes_up(&["a", "b"]);
    state = create(&state, 1, 1);
    state = started(&state, 1, "b");
    let state = put_settings(&state, r#"{"cluster.routing.rebalance.enable":"none"}"#);
    join(&state, "c")
}

#[test]
fn a_copy_that_reports_in_sync_drops_nothing_and_takes_nothing_over() {
    let state = move_copy(&two_copies_and_a_spare(), "a", "c");
    let state = started(&state, 1, "c");
    let (term, primary, in_sync, _) = alloc(&state, 1);
    assert_eq!((term, primary.as_deref()), (1, Some("a")));
    assert_eq!(in_sync, strs(&["a", "b", "c"]));
    // The source dies before the move ended: the copies that are in sync carry on.
    let lost = leave(&state, "a");
    let (term, primary, in_sync, _) = alloc(&lost, 1);
    assert_eq!((term, primary.is_some()), (2, true));
    assert_eq!(in_sync, strs(&["b", "c"]));
    assert_eq!(moving(&lost), 0);
    // And a move that the primary ends hands over with a new term.
    let done = step(&state, finished(1, "a", "c"));
    let (term, primary, in_sync, _) = alloc(&done, 1);
    assert_eq!((term, primary.as_deref()), (2, Some("c")));
    assert_eq!(in_sync, strs(&["b", "c"]));
}

#[test]
fn a_moved_copy_remembers_where_it_was_fetched_from() {
    let state = move_copy(&two_copies_and_a_spare(), "a", "c");
    let done = step(&started(&state, 1, "c"), finished(1, "a", "c"));
    let allocation = &done.index_by_uuid(&index(1)).expect("index").allocation;
    assert_eq!(allocation.copied_from.get(&nid("c")), Some(&nid("a")));
    assert_eq!(allocation.copied_from.get(&nid("a")), None);
}

#[test]
fn a_move_ends_only_in_the_term_of_the_primary_that_checked_it() {
    let state = move_copy(&two_copies_and_a_spare(), "b", "c");
    // Not before the new copy is in sync.
    assert!(state.apply_delta_pure(finished(1, "b", "c")).is_err());
    let state = started(&state, 1, "c");
    let failed_over = leave(&state, "a");
    assert_eq!(alloc(&failed_over, 1).0, 2);
    assert!(failed_over.apply_delta_pure(finished(1, "b", "c")).is_err());
    step(&failed_over, finished(2, "b", "c"));
}

#[test]
fn a_target_that_goes_gives_its_place_back() {
    let state = move_copy(&two_copies_and_a_spare(), "b", "c");
    let state = leave(&started(&state, 1, "c"), "c");
    assert_eq!(wanted_of(&state, 1), strs(&["a", "b"]));
    assert_eq!(moving(&state), 0);
    assert_eq!(alloc(&state, 1).2, strs(&["a", "b"]));
}

#[test]
fn a_report_of_a_recovery_that_was_listed_anew_is_refused() {
    let state = move_copy(&two_copies_and_a_spare(), "b", "c");
    let old = ClusterStateDelta::CopyStarted {
        index_uuid: index(1),
        shard: 0,
        node_id: nid("c"),
        primary_term: 1,
        recovery_id: listing(&state, 1, "c"),
    };
    // The primary restarted in the same term and lists the copy anew before it writes.
    let renewed = step(
        &state,
        ClusterStateDelta::RenewRecoveries {
            index_uuid: index(1),
            shard: 0,
            primary_term: 1,
        },
    );
    assert_ne!(listing(&renewed, 1, "c"), listing(&state, 1, "c"));
    assert!(renewed.apply_delta_pure(old).is_err());
    started(&renewed, 1, "c");
}

#[test]
fn the_placement_version_waits_for_every_node_and_keeps_old_ones_out() {
    let state = join(&join(&empty(), "a"), "b");
    // A node that the leader did not see refuses the switch.
    let partial = ClusterStateDelta::SetPlacementVersion {
        version: PLACEMENT_VERSION,
        nodes: vec![nid("a")],
    };
    assert!(state.apply_delta_pure(partial).is_err());
    // Before the switch nothing that 1.0.0 does not know changes anything.
    assert!(state.apply_delta_pure(finished(1, "a", "b")).is_err());
    let marked = step(&state, set_placement(&state));
    let mut old = node("c", true);
    old.placement_version = 0;
    assert!(
        marked
            .apply_delta_pure(ClusterStateDelta::NodeJoined { node: old })
            .is_err()
    );
}

#[test]
fn learning_the_version_of_a_node_does_not_count_as_a_change() {
    let mut old = node("a", true);
    old.placement_version = 0;
    let state = step(&empty(), ClusterStateDelta::NodeJoined { node: old });
    let told = state
        .apply_delta_pure(ClusterStateDelta::NodeJoined {
            node: node("a", true),
        })
        .expect("joins again");
    // A node of 1.0.0 sees no change here, so the version of the state must not move.
    assert_eq!(told.next_state.state_version, state.state_version);
    assert_eq!(
        told.next_state.nodes[&nid("a")].placement_version,
        PLACEMENT_VERSION
    );
}

#[test]
fn replicas_that_knew_different_versions_of_a_node_agree_after_the_switch() {
    let knowing = join(&join(&empty(), "a"), "b");
    // The other replica read a snapshot of a 1.0.0 leader.
    let mut nodes = (*knowing.nodes).clone();
    for entry in nodes.values_mut() {
        std::sync::Arc::make_mut(entry).placement_version = 0;
    }
    let forgot = ClusterState {
        nodes: std::sync::Arc::new(nodes),
        ..knowing.clone()
    };
    let again = |state: &ClusterState| {
        let marked = step(state, set_placement(state));
        marked
            .apply_delta_pure(ClusterStateDelta::NodeJoined {
                node: node("a", true),
            })
            .expect("joins again")
            .next_state
    };
    let (one, other) = (again(&knowing), again(&forgot));
    assert_eq!(one.state_version, other.state_version);
    assert_eq!(one.nodes, other.nodes);
    assert_eq!(one.indices, other.indices);
    assert_eq!(one.data_order, other.data_order);
    assert_eq!(one.placement_version, other.placement_version);
}

#[test]
fn replicas_with_different_node_versions_before_v1_agree_after_v1() {
    let mut replica_high = empty();
    for (name, ver) in [("a", SHARD_PLACEMENT_VERSION), ("b", PLACEMENT_VERSION)] {
        replica_high = step(
            &replica_high,
            ClusterStateDelta::NodeJoined {
                node: node_v(name, true, ver),
            },
        );
    }
    let mut replica_low = empty();
    for name in ["a", "b"] {
        let mut old = node_v(name, true, 0);
        old.process_id.clear();
        replica_low = step(&replica_low, ClusterStateDelta::NodeJoined { node: old });
    }
    let switch = set_placement(&replica_high);
    let high_v1 = step(&replica_high, switch.clone());
    let low_v1 = step(&replica_low, switch);
    assert_eq!(high_v1.placement_version, PLACEMENT_VERSION);
    assert_eq!(high_v1, low_v1);
    assert_eq!(
        high_v1.nodes[&nid("a")].placement_version,
        PLACEMENT_VERSION
    );
    assert!(high_v1.nodes[&nid("a")].process_id.is_empty());
    // Both replicas now refuse a jump to version 2 until nodes announce again.
    let v2 = ClusterStateDelta::SetPlacementVersion {
        version: SHARD_PLACEMENT_VERSION,
        nodes: vec![nid("a"), nid("b")],
    };
    assert!(high_v1.apply_delta_pure(v2.clone()).is_err());
    assert!(low_v1.apply_delta_pure(v2).is_err());
}

#[test]
fn a_restarted_node_gets_new_terms_for_its_primaries_only() {
    let state = create(&create(&nodes_up(&["a", "b", "c"]), 1, 1), 2, 1);
    // The switch dropped the process ids; every node announces its id once.
    let announce = |state: &ClusterState, node: ClusterNode| {
        state
            .apply_delta_pure(ClusterStateDelta::NodeJoined { node })
            .expect("joins again")
    };
    let state = ["a", "b", "c"].into_iter().fold(state, |state, name| {
        announce(&state, node(name, true)).next_state
    });
    let again = announce(&state, node("a", true));
    assert!(!again.mutated, "the same process raises nothing");

    let mut relived = node("a", true);
    relived.process_id = "a-2".to_owned();
    let after = announce(&state, relived).next_state;
    let mut raised = 0;
    for (uuid, meta) in state.indices.iter() {
        let (before, now) = (&meta.allocation, &after.indices[uuid].allocation);
        assert_eq!(now.primary, before.primary);
        let mine = before.primary == Some(nid("a"));
        assert_eq!(now.primary_term, before.primary_term + u64::from(mine));
        raised += usize::from(mine);
    }
    assert!(raised > 0, "the node holds a primary");
}

#[test]
fn without_the_placement_version_a_restart_changes_no_term_and_no_version() {
    let state = create(&join(&join(&empty(), "a"), "b"), 1, 1);
    let mut relived = node("a", true);
    relived.process_id = "a-2".to_owned();
    let after = state
        .apply_delta_pure(ClusterStateDelta::NodeJoined { node: relived })
        .expect("joins again")
        .next_state;
    assert_eq!(after.state_version, state.state_version);
    assert_eq!(after.indices, state.indices);
    assert_eq!(after.nodes[&nid("a")].process_id, "a-2");
}

// ----- per-shard allocation units (placement version 2) ----------------------------------------

fn node_v(name: &str, data: bool, placement_version: u32) -> ClusterNode {
    let mut described = node(name, data);
    described.placement_version = placement_version;
    described
}

fn nodes_up_version(names: &[&str], version: u32) -> ClusterState {
    let mut state = names.iter().fold(empty(), |state, name| {
        step(
            &state,
            ClusterStateDelta::NodeJoined {
                node: node_v(name, true, version),
            },
        )
    });
    state = step(&state, set_placement(&state));
    for name in names {
        state = step(
            &state,
            ClusterStateDelta::NodeJoined {
                node: node_v(name, true, version),
            },
        );
    }
    step(
        &state,
        ClusterStateDelta::SetPlacementVersion {
            version,
            nodes: state.nodes.keys().cloned().collect(),
        },
    )
}

fn nodes_up_v2(names: &[&str]) -> ClusterState {
    nodes_up_version(names, SHARD_PLACEMENT_VERSION)
}

fn nodes_up_v6(names: &[&str]) -> ClusterState {
    nodes_up_version(names, INDEX_BALANCE_PLACEMENT_VERSION)
}

fn with_split_index(
    state: &ClusterState,
    uuid: IndexUuid,
    name: &str,
    settings: IndexSettings,
    unit_allocs: Vec<IndexAllocation>,
) -> ClusterState {
    let mut iter = unit_allocs.into_iter();
    let allocation = iter.next().unwrap_or_default();
    let shard_allocations: Vec<IndexAllocation> = iter.collect();
    let shards = derive_shards_units(uuid, &settings, &allocation, &shard_allocations);
    let meta = std::sync::Arc::new(IndexMetadata {
        uuid,
        name: name.to_owned(),
        settings,
        mapping: IndexMapping::default(),
        shards: std::sync::Arc::from(shards.as_slice()),
        allocation,
        shard_allocations,
    });
    let mut indices = (*state.indices).clone();
    let mut by_name = (*state.indices_by_name).clone();
    indices.insert(uuid, meta);
    by_name.insert(name.to_owned(), uuid);
    let mut next = ClusterState {
        state_version: state.state_version + 1,
        indices: std::sync::Arc::new(indices),
        indices_by_name: std::sync::Arc::new(by_name),
        ..state.clone()
    };
    next = next.replanned();
    next.stamp_recoveries();
    next
}

fn unit_loads(state: &ClusterState) -> Vec<usize> {
    state
        .data_order
        .iter()
        .map(|node| {
            state
                .indices
                .values()
                .flat_map(|meta| meta.unit_allocations())
                .filter(|(_, a)| a.in_sync.contains(node))
                .count()
        })
        .collect()
}

fn check_split_invariants(
    before: &ClusterState,
    delta: &ClusterStateDelta,
    after: &ClusterState,
    had_primary: &mut BTreeSet<(IndexUuid, u32)>,
) {
    let present = |n: &NodeId| after.nodes.get(n).is_some_and(|c| c.present);
    for (uuid, meta) in after.indices.iter() {
        let r = meta.settings.number_of_replicas as usize;
        assert_eq!(meta.unit_count(), meta.settings.number_of_shards);
        for (unit, a) in meta.unit_allocations() {
            let distinct: BTreeSet<&NodeId> = a.copies().collect();
            assert_eq!(
                distinct.len(),
                a.in_sync.len() + a.recovering.len(),
                "duplicate copy in ({uuid}, {unit})"
            );
            assert!(a.recovering.iter().all(&present), "absent node recovers");
            if let Some(primary) = &a.primary {
                assert!(a.in_sync.contains(primary), "primary not in sync");
                assert!(present(primary), "absent primary");
                had_primary.insert((*uuid, unit));
            }
            if had_primary.contains(&(*uuid, unit)) {
                assert!(!a.in_sync.is_empty(), "in_sync emptied");
            }
            let wanted: BTreeSet<&NodeId> = a.wanted.iter().collect();
            assert_eq!(wanted.len(), a.wanted.len(), "duplicate wanted node");
            assert!(a.wanted.len() <= r + 1, "more places than copies");
            assert!(
                a.recovering.iter().all(|n| wanted.contains(n)),
                "recovering node is not wanted"
            );
            if let Some(old_meta) = before.indices.get(uuid)
                && let Some(old) = old_meta.unit_allocation(unit)
            {
                let moved = a.primary.is_some() && a.primary != old.primary;
                if moved {
                    assert_eq!(a.primary_term, old.primary_term + 1);
                } else {
                    assert_eq!(a.primary_term, old.primary_term);
                }
            }
            let shard_entries: Vec<_> = meta
                .shards
                .iter()
                .filter(|s| s.shard_id.as_u32() == unit)
                .collect();
            assert_eq!(shard_entries.len(), r + 1);
            let primary_entry = shard_entries
                .iter()
                .find(|s| s.primary)
                .expect("primary entry");
            assert_eq!(primary_entry.node_id, a.primary);
            if !a.wanted.is_empty() && a.wanted.iter().all(|n| a.in_sync.contains(n)) {
                assert!(
                    a.in_sync
                        .iter()
                        .all(|n| wanted.contains(n) || a.moves.iter().any(|m| m.from == *n)),
                    "old copy outlived its successor after {delta:?}"
                );
            }
        }
    }
}

fn finish_unit_recoveries(mut state: ClusterState) -> ClusterState {
    for _ in 0..500 {
        let mut uuids: Vec<IndexUuid> = state.indices.keys().copied().collect();
        uuids.sort();
        let next = uuids.iter().find_map(|uuid| {
            let meta = &state.indices[uuid];
            meta.unit_allocations().find_map(|(unit, a)| {
                a.primary.as_ref()?;
                if let Some(node) = a.recovering.first() {
                    return Some(ClusterStateDelta::CopyStarted {
                        index_uuid: *uuid,
                        shard: unit,
                        node_id: node.clone(),
                        primary_term: a.primary_term,
                        recovery_id: a.recovery_ids.get(node).copied(),
                    });
                }
                let mv = a.moves.iter().find(|m| a.in_sync.contains(&m.to))?;
                Some(ClusterStateDelta::MoveFinished {
                    index_uuid: *uuid,
                    shard: unit,
                    primary_term: a.primary_term,
                    source: mv.from.clone(),
                    target: mv.to.clone(),
                })
            })
        });
        let Some(delta) = next else {
            return state;
        };
        state = apply(&state, delta);
    }
    panic!("split units did not come to rest");
}

#[test]
fn unsplit_index_and_zero_shard_deltas_serialize_without_shard_fields() {
    let state = create(&join(&empty(), "a"), 1, 0);
    let uuid = IndexUuid::from_bytes([1; 16]);
    let meta = &state.indices[&uuid];
    assert!(!meta.is_split());
    assert_eq!(meta.unit_count(), 1);
    let encoded = serde_json::to_string(&**meta).expect("encode index");
    assert!(
        !encoded.contains("\"shard_allocations\""),
        "unsplit index must omit shard_allocations: {encoded}"
    );
    let decoded: IndexMetadata = serde_json::from_str(&encoded).expect("decode index");
    assert!(decoded.shard_allocations.is_empty());
    assert_eq!(decoded.unit_count(), 1);

    let zeros = [
        ClusterStateDelta::CopyStarted {
            index_uuid: uuid,
            shard: 0,
            node_id: nid("a"),
            primary_term: 1,
            recovery_id: None,
        },
        ClusterStateDelta::CopyFailed {
            index_uuid: uuid,
            shard: 0,
            node_id: nid("b"),
            primary_term: 1,
        },
        ClusterStateDelta::MoveFinished {
            index_uuid: uuid,
            shard: 0,
            primary_term: 1,
            source: nid("a"),
            target: nid("b"),
        },
        ClusterStateDelta::MoveCopy {
            index_uuid: uuid,
            shard: 0,
            from_node: nid("a"),
            to_node: nid("b"),
        },
        ClusterStateDelta::CancelMove {
            index_uuid: uuid,
            shard: 0,
            node_id: nid("b"),
        },
        ClusterStateDelta::RenewRecoveries {
            index_uuid: uuid,
            shard: 0,
            primary_term: 1,
        },
    ];
    for delta in zeros {
        let json = serde_json::to_string(&delta).expect("encode delta");
        assert!(
            !json.contains("\"shard\""),
            "shard 0 must be omitted: {json}"
        );
        let back: ClusterStateDelta = serde_json::from_str(&json).expect("decode delta");
        assert_eq!(back, delta);
    }

    let legacy_deltas = [
        format!(r#"{{"CopyStarted":{{"index_uuid":"{uuid}","node_id":"a","primary_term":1}}}}"#),
        format!(r#"{{"CopyFailed":{{"index_uuid":"{uuid}","node_id":"b","primary_term":1}}}}"#),
        format!(
            r#"{{"MoveFinished":{{"index_uuid":"{uuid}","primary_term":1,"source":"a","target":"b"}}}}"#
        ),
        format!(r#"{{"MoveCopy":{{"index_uuid":"{uuid}","from_node":"a","to_node":"b"}}}}"#),
        format!(r#"{{"CancelMove":{{"index_uuid":"{uuid}","node_id":"b"}}}}"#),
        format!(r#"{{"RenewRecoveries":{{"index_uuid":"{uuid}","primary_term":1}}}}"#),
    ];
    for raw in legacy_deltas {
        let parsed: ClusterStateDelta = serde_json::from_str(&raw).expect("decode legacy");
        match parsed {
            ClusterStateDelta::CopyStarted { shard, .. }
            | ClusterStateDelta::CopyFailed { shard, .. }
            | ClusterStateDelta::MoveCopy { shard, .. }
            | ClusterStateDelta::CancelMove { shard, .. }
            | ClusterStateDelta::MoveFinished { shard, .. }
            | ClusterStateDelta::RenewRecoveries { shard, .. } => assert_eq!(shard, 0),
            other => panic!("unexpected delta: {other:?}"),
        }
    }

    let split_started = ClusterStateDelta::CopyStarted {
        index_uuid: uuid,
        shard: 1,
        node_id: nid("a"),
        primary_term: 1,
        recovery_id: Some(7),
    };
    let json = serde_json::to_string(&split_started).expect("encode split delta");
    assert!(json.contains("\"shard\":1"), "{json}");
    let back: ClusterStateDelta = serde_json::from_str(&json).expect("decode split delta");
    assert_eq!(back, split_started);
}

#[test]
fn placement_version_two_waits_for_all_nodes_and_enables_switch() {
    const { assert!(SPLIT_INDICES_ENABLED) };
    assert_eq!(
        reported_placement_version(SPLIT_INDICES_ENABLED),
        LATEST_PLACEMENT_VERSION
    );
    assert_eq!(reported_placement_version(false), PLACEMENT_VERSION);
    assert_eq!(reported_placement_version(true), LATEST_PLACEMENT_VERSION);

    // Placement version 7 is rejected so clusters only use versions known to this binary.
    let mut v6_node = node_v("a", true, LATEST_PLACEMENT_VERSION);
    v6_node
        .attributes
        .insert(ML_ENCRYPTED_CREDENTIALS_ATTR.to_owned(), "true".to_owned());
    let mut v6_state = step(&empty(), ClusterStateDelta::NodeJoined { node: v6_node });
    assert!(
        v6_state
            .apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
                version: 1,
                nodes: vec![NodeId::new("a").expect("id")],
            })
            .is_ok()
    );
    v6_state.placement_version = LATEST_PLACEMENT_VERSION;
    assert!(
        v6_state
            .apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
                version: LATEST_PLACEMENT_VERSION + 1,
                nodes: vec![NodeId::new("a").expect("id")],
            })
            .is_err()
    );

    let state = step(
        &empty(),
        ClusterStateDelta::NodeJoined {
            node: node_v("a", true, SHARD_PLACEMENT_VERSION),
        },
    );
    let state = step(
        &state,
        ClusterStateDelta::NodeJoined {
            node: node_v("b", true, PLACEMENT_VERSION),
        },
    );
    // Cannot jump directly from 0 to 2.
    let jump = ClusterStateDelta::SetPlacementVersion {
        version: SHARD_PLACEMENT_VERSION,
        nodes: vec![nid("a"), nid("b")],
    };
    assert!(state.apply_delta_pure(jump).is_err());

    let v1 = step(&state, set_placement(&state));
    let v1 = step(
        &v1,
        ClusterStateDelta::NodeJoined {
            node: node_v("a", true, SHARD_PLACEMENT_VERSION),
        },
    );
    // Node b still reports 1, so version 2 is refused.
    let premature = ClusterStateDelta::SetPlacementVersion {
        version: SHARD_PLACEMENT_VERSION,
        nodes: vec![nid("a"), nid("b")],
    };
    assert!(v1.apply_delta_pure(premature).is_err());

    // Shard-level copy deltas above 0 are refused before version 2.
    let v1_idx = create(&v1, 1, 0);
    let term = v1_idx.indices[&index(1)].allocation.primary_term;
    assert!(
        v1_idx
            .apply_delta_pure(ClusterStateDelta::RenewRecoveries {
                index_uuid: index(1),
                shard: 1,
                primary_term: term,
            })
            .is_err()
    );

    let ready = step(
        &v1,
        ClusterStateDelta::NodeJoined {
            node: node_v("b", true, SHARD_PLACEMENT_VERSION),
        },
    );
    let v2 = step(
        &ready,
        ClusterStateDelta::SetPlacementVersion {
            version: SHARD_PLACEMENT_VERSION,
            nodes: vec![nid("a"), nid("b")],
        },
    );
    assert_eq!(v2.placement_version, SHARD_PLACEMENT_VERSION);
    assert_eq!(v2.nodes[&nid("a")].process_id, "a-1");
    assert_eq!(v2.nodes[&nid("b")].process_id, "b-1");

    // Once at version 2, a node reporting version 1 is refused.
    assert!(
        v2.apply_delta_pure(ClusterStateDelta::NodeJoined {
            node: node_v("c", true, PLACEMENT_VERSION),
        })
        .is_err()
    );
}

#[test]
fn joining_node_only_receives_moves_for_split_units() {
    let uuid = index(1);
    let base = nodes_up_v2(&["a", "b", "c"]);
    let start = with_split_index(
        &base,
        uuid,
        "split-2",
        IndexSettings::new(2, 1),
        vec![IndexAllocation::default(), IndexAllocation::default()],
    );
    let settled = finish_unit_recoveries(start);
    let before = settled.indices[&uuid].clone();
    let after = step(
        &settled,
        ClusterStateDelta::NodeJoined {
            node: node_v("d", true, SHARD_PLACEMENT_VERSION),
        },
    );
    let mut moved = 0usize;
    for (unit, alloc) in after.indices[&uuid].unit_allocations() {
        let old = before.unit_allocation(unit).expect("unit");
        for mv in &alloc.moves {
            assert_eq!(mv.to, nid("d"), "move must target joining node");
            assert!(old.in_sync.contains(&mv.from));
            moved += 1;
        }
    }
    assert!(moved > 0, "joining node should receive at least one unit");
}

#[test]
fn allocation_rules_apply_per_unit_on_split_index() {
    let uuid = index(1);
    let mut settings = IndexSettings::new(2, 0);
    settings.extra.insert(
        "index.routing.allocation.total_shards_per_node".to_owned(),
        "1".to_owned(),
    );
    settings.extra.insert(
        "index.routing.allocation.total_primary_shards_per_node".to_owned(),
        "1".to_owned(),
    );
    settings.extra.insert(
        "index.routing.allocation.exclude._name".to_owned(),
        "a".to_owned(),
    );
    let base = nodes_up_v2(&["a", "b", "c"]);
    let state = with_split_index(
        &base,
        uuid,
        "rules-2",
        settings,
        vec![IndexAllocation::default(), IndexAllocation::default()],
    );
    let meta = &state.indices[&uuid];
    let (u0, u1) = (&meta.allocation, &meta.shard_allocations[0]);
    for alloc in [u0, u1] {
        assert!(!alloc.wanted.contains(&nid("a")));
    }
    assert!(u0.primary.is_some());
    assert!(u1.primary.is_some());
    assert_ne!(u0.primary, u1.primary);
    for node in [nid("b"), nid("c")] {
        let total = usize::from(u0.wanted.contains(&node)) + usize::from(u1.wanted.contains(&node));
        assert!(
            total <= 1,
            "index total_shards_per_node=1 exceeded on {node}"
        );
    }

    // Cluster concurrent rebalance counts units.
    let mut capped = nodes_up_v2(&["a", "b", "c"]);
    capped = put_settings(
        &capped,
        r#"{"cluster.routing.allocation.cluster_concurrent_rebalance":"1"}"#,
    );
    let capped = with_split_index(
        &capped,
        uuid,
        "capped-2",
        IndexSettings::new(2, 1),
        vec![IndexAllocation::default(), IndexAllocation::default()],
    );
    let capped = finish_unit_recoveries(capped);
    let joined = step(
        &capped,
        ClusterStateDelta::NodeJoined {
            node: node_v("d", true, SHARD_PLACEMENT_VERSION),
        },
    );
    let moving_units = joined.indices[&uuid]
        .unit_allocations()
        .filter(|(_, a)| a.is_moving())
        .count();
    assert_eq!(moving_units, 1);
}

fn permutations<T: Copy>(items: &[T], out: &mut Vec<Vec<T>>) {
    let mut used = vec![false; items.len()];
    let mut cur = Vec::with_capacity(items.len());
    fn visit<T: Copy>(items: &[T], used: &mut [bool], cur: &mut Vec<T>, out: &mut Vec<Vec<T>>) {
        if cur.len() == items.len() {
            out.push(cur.clone());
            return;
        }
        for (i, &item) in items.iter().enumerate() {
            if !used[i] {
                used[i] = true;
                cur.push(item);
                visit(items, used, cur, out);
                cur.pop();
                used[i] = false;
            }
        }
    }
    visit(items, &mut used, &mut cur, out);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "thousands of steps of safe code, minutes under the interpreter"
)]
fn all_orders_of_join_leave_started_failed_move_for_two_units_on_three_nodes() {
    #[derive(Clone, Copy, Debug)]
    enum Op {
        Join,
        Leave,
        Started,
        Failed,
        Move,
    }

    let uuid = index(1);
    let base = nodes_up_v2(&["a", "b", "c"]);
    let start = with_split_index(
        &base,
        uuid,
        "perm-2",
        IndexSettings::new(2, 1),
        vec![IndexAllocation::default(), IndexAllocation::default()],
    );
    // Start with unit 0 in sync on two nodes and unit 1 recovering its replica so all five ops
    // can fire cleanly depending on order.
    let start = {
        let meta = &start.indices[&uuid];
        let u0 = &meta.allocation;
        let rec = u0.recovering[0].clone();
        step(
            &start,
            ClusterStateDelta::CopyStarted {
                index_uuid: uuid,
                shard: 0,
                node_id: rec.clone(),
                primary_term: u0.primary_term,
                recovery_id: u0.recovery_ids.get(&rec).copied(),
            },
        )
    };

    let mut orders = Vec::new();
    permutations(
        &[Op::Join, Op::Leave, Op::Started, Op::Failed, Op::Move],
        &mut orders,
    );
    assert_eq!(orders.len(), 120);

    for order in orders {
        let mut state = start.clone();
        let mut replay = Vec::new();
        let mut had_primary = BTreeSet::new();
        for &op in &order {
            let meta = &state.indices[&uuid];
            let delta = match op {
                Op::Join => ClusterStateDelta::NodeJoined {
                    node: node_v("d", true, SHARD_PLACEMENT_VERSION),
                },
                Op::Leave => {
                    let target = if state.nodes.get(&nid("c")).is_some_and(|n| n.present) {
                        "c"
                    } else {
                        "b"
                    };
                    ClusterStateDelta::NodeLeft {
                        node_id: nid(target),
                    }
                }
                Op::Started => {
                    let Some((unit, a)) = meta
                        .unit_allocations()
                        .find(|(_, a)| !a.recovering.is_empty() && a.primary.is_some())
                    else {
                        continue;
                    };
                    let rec = a.recovering[0].clone();
                    ClusterStateDelta::CopyStarted {
                        index_uuid: uuid,
                        shard: unit,
                        node_id: rec.clone(),
                        primary_term: a.primary_term,
                        recovery_id: a.recovery_ids.get(&rec).copied(),
                    }
                }
                Op::Failed => {
                    let Some((unit, a)) = meta.unit_allocations().find(|(_, a)| {
                        a.in_sync.len() > 1
                            && a.in_sync.iter().any(|n| a.primary.as_ref() != Some(n))
                    }) else {
                        continue;
                    };
                    let victim = a
                        .in_sync
                        .iter()
                        .find(|n| a.primary.as_ref() != Some(*n))
                        .expect("non-primary")
                        .clone();
                    ClusterStateDelta::CopyFailed {
                        index_uuid: uuid,
                        shard: unit,
                        node_id: victim,
                        primary_term: a.primary_term,
                    }
                }
                Op::Move => {
                    if let Some((unit, a, mv)) = meta.unit_allocations().find_map(|(u, a)| {
                        a.moves
                            .iter()
                            .find(|m| a.in_sync.contains(&m.to))
                            .map(|m| (u, a, m))
                    }) {
                        ClusterStateDelta::MoveFinished {
                            index_uuid: uuid,
                            shard: unit,
                            primary_term: a.primary_term,
                            source: mv.from.clone(),
                            target: mv.to.clone(),
                        }
                    } else {
                        let u0 = &meta.allocation;
                        let Some(from) = u0.in_sync.first().cloned() else {
                            continue;
                        };
                        let Some(to) = state
                            .data_order
                            .iter()
                            .find(|n| {
                                state.nodes.get(*n).is_some_and(|c| c.present)
                                    && !u0.wanted.contains(*n)
                            })
                            .cloned()
                        else {
                            continue;
                        };
                        ClusterStateDelta::MoveCopy {
                            index_uuid: uuid,
                            shard: 0,
                            from_node: from,
                            to_node: to,
                        }
                    }
                }
            };
            if let Ok(transition) = state.apply_delta_pure(delta)
                && transition.mutated
            {
                check_split_invariants(
                    &state,
                    &transition.canonical_delta,
                    &transition.next_state,
                    &mut had_primary,
                );
                replay.push(transition.canonical_delta);
                state = transition.next_state;
            }
        }

        // Pure replay produces the exact same state.
        let mut rebuilt = start.clone();
        for delta in replay {
            rebuilt = rebuilt.apply_delta_pure(delta).expect("replay").next_state;
        }
        assert_eq!(rebuilt, state, "replay diverged for order {order:?}");

        // Bringing all nodes back and finishing recoveries balances unit load.
        for name in ["a", "b", "c", "d"] {
            if !state.nodes.get(&nid(name)).is_some_and(|n| n.present) {
                state = apply(
                    &state,
                    ClusterStateDelta::NodeJoined {
                        node: node_v(name, true, SHARD_PLACEMENT_VERSION),
                    },
                );
            }
        }
        let rested = finish_unit_recoveries(state);
        let counts = unit_loads(&rested);
        let low = counts.iter().min().copied().unwrap_or(0);
        let high = counts.iter().max().copied().unwrap_or(0);
        assert!(
            high - low < 2,
            "order {order:?}: uneven unit loads {counts:?}"
        );
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "thousands of steps of safe code, minutes under the interpreter"
)]
fn replanned_cost_in_steps_for_5000_units() {
    let nodes = ["a", "b", "c", "d", "e"];
    let mut state = nodes_up_v2(&nodes);
    let mut indices = (*state.indices).clone();
    let mut by_name = (*state.indices_by_name).clone();
    for idx in 0..1000u32 {
        let mut bytes = [0u8; 16];
        bytes[..4].copy_from_slice(&idx.to_le_bytes());
        bytes[15] = 2;
        let uuid = IndexUuid::from_bytes(bytes);
        let name = format!("units-{idx}");
        let settings = IndexSettings::new(5, 1);
        let mut allocs = Vec::with_capacity(5);
        for s in 0..5u32 {
            let u = idx * 5 + s;
            let p = nid(nodes[(u % 5) as usize]);
            let r = nid(nodes[((u + 1) % 5) as usize]);
            allocs.push(IndexAllocation {
                primary_term: 1,
                primary: Some(p.clone()),
                in_sync: vec![p.clone(), r.clone()],
                recovering: Vec::new(),
                wanted: vec![p, r],
                moves: Vec::new(),
                recovery_ids: Default::default(),
                copied_from: Default::default(),
                converting: Vec::new(),
                history_id: 0,
                empty_primary: false,
                history_floor: None,
                history_floor_holder: None,
            });
        }
        let mut iter = allocs.into_iter();
        let allocation = iter.next().expect("unit 0");
        let shard_allocations: Vec<IndexAllocation> = iter.collect();
        let shards = derive_shards_units(uuid, &settings, &allocation, &shard_allocations);
        indices.insert(
            uuid,
            std::sync::Arc::new(IndexMetadata {
                uuid,
                name: name.clone(),
                settings,
                mapping: IndexMapping::default(),
                shards: std::sync::Arc::from(shards.as_slice()),
                allocation,
                shard_allocations,
            }),
        );
        by_name.insert(name, uuid);
    }
    state.indices = std::sync::Arc::new(indices);
    state.indices_by_name = std::sync::Arc::new(by_name);
    state.state_version += 1;

    let (settled, steady_steps) = state.clone().replanned_counted();
    assert_eq!(steady_steps.units_accounted, 5000);
    assert_eq!(steady_steps.units_visited, 5000);
    assert_eq!(steady_steps.units_reconciled, 0);
    assert_eq!(steady_steps.rebalance_checks, 0);
    assert_eq!(settled.indices, state.indices);

    // Join a 6th node directly so we measure only replanned().
    let mut with_f = settled.clone();
    let f = node_v("f", true, SHARD_PLACEMENT_VERSION);
    std::sync::Arc::make_mut(&mut with_f.nodes).insert(f.id.clone(), std::sync::Arc::new(f));
    std::sync::Arc::make_mut(&mut with_f.data_order).push(nid("f"));
    let (joined, join_steps) = with_f.replanned_counted();
    assert_eq!(join_steps.units_accounted, 5000);
    assert_eq!(join_steps.units_visited, 5000);
    assert_eq!(join_steps.units_reconciled, 0);
    assert!(join_steps.rebalance_checks > 0);
    assert!(join_steps.rebalance_checks <= 2 * 5000);
    let moves: Vec<_> = joined
        .indices
        .values()
        .flat_map(|m| m.unit_allocations())
        .flat_map(|(_, a)| a.moves.iter())
        .collect();
    assert_eq!(moves.len(), 2);
    assert!(moves.iter().all(|m| m.to == nid("f")));

    // Break one unit's replica and ensure only that unit is reconciled.
    let mut broken = settled;
    let first_uuid = {
        let mut bytes = [0u8; 16];
        bytes[15] = 2;
        IndexUuid::from_bytes(bytes)
    };
    let meta = std::sync::Arc::make_mut(
        std::sync::Arc::make_mut(&mut broken.indices)
            .get_mut(&first_uuid)
            .expect("first index"),
    );
    meta.allocation.in_sync.truncate(1);
    let (_, one_steps) = broken.replanned_counted();
    assert_eq!(one_steps.units_accounted, 5000);
    assert_eq!(one_steps.units_visited, 5000);
    assert_eq!(one_steps.units_reconciled, 1);
}

#[test]
fn deleting_a_data_stream_with_a_recovering_backing_index_triggers_rebalance() {
    let mut state = ["a", "b"].into_iter().fold(empty(), |s, n| join(&s, n));
    state = step(&state, set_placement(&state));
    // Place two indices on node `a` by pinning them there first.
    let idx1 = IndexUuid::from_bytes([1; 16]);
    let idx2 = IndexUuid::from_bytes([2; 16]);
    let mut settings_a = IndexSettings::new(1, 0);
    settings_a.extra.insert(
        "index.routing.allocation.require._name".to_owned(),
        "a".to_owned(),
    );
    for (uuid, name) in [(idx1, "index-1"), (idx2, "index-2")] {
        state = step(
            &state,
            ClusterStateDelta::CreateIndex {
                uuid,
                name: name.to_owned(),
                settings: settings_a.clone(),
                mapping: IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            },
        );
    }
    // Add a data stream whose backing index has a recovering replica on `b`, which blocks
    // rebalancing when the pins on `index-1` and `index-2` are cleared.
    let ds_uuid = IndexUuid::from_bytes([0xD5; 16]);
    let ds = super::DataStreamMetadata {
        name: "logs".to_owned(),
        timestamp_field: "@timestamp".to_owned(),
        generation: 1,
        backing_indices: vec![".ds-logs-000001".to_owned()],
        template: "logs".to_owned(),
        hidden: false,
        allow_custom_routing: false,
        created_at_ms: 0,
    };
    state = step(
        &state,
        ClusterStateDelta::CreateDataStream {
            data_stream: ds,
            backing_uuid: ds_uuid,
            settings: IndexSettings::new(1, 1),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    let mut clear = IndexSettingsUpdate::default();
    clear
        .extra
        .insert("index.routing.allocation.require._name".to_owned(), None);
    for uuid in [idx1, idx2] {
        state = step(
            &state,
            ClusterStateDelta::UpdateSettings {
                index_uuid: uuid,
                update: clear.clone(),
            },
        );
    }
    let count_on = |s: &ClusterState, name: &str| {
        s.indices
            .values()
            .filter(|m| m.allocation.wanted.contains(&nid(name)))
            .count()
    };
    assert!(
        state
            .indices
            .get(&ds_uuid)
            .is_some_and(|m| !m.allocation.recovering.is_empty()),
        "backing index must be recovering before delete"
    );
    assert_eq!(count_on(&state, "a"), 3);
    assert_eq!(count_on(&state, "b"), 1);
    state = step(
        &state,
        ClusterStateDelta::DeleteDataStream {
            name: "logs".to_owned(),
        },
    );
    assert_eq!(count_on(&state, "a"), 1);
    assert_eq!(count_on(&state, "b"), 1);
    assert!(
        state
            .indices
            .values()
            .any(|m| !m.allocation.moves.is_empty()),
        "deleting the data stream must trigger rebalance"
    );
}

#[test]
fn move_finished_repeat_succeeds_only_when_the_state_already_shows_that_move() {
    assert!(!finished(1, "a", "c").is_repeat_safe());

    // Primary move: term rises 1 -> 2, `a` leaves, `c` holds primary.
    let moving_primary = started(&move_copy(&two_copies_and_a_spare(), "a", "c"), 1, "c");
    let done_primary = step(&moving_primary, finished(1, "a", "c"));
    let repeated_primary = done_primary
        .apply_delta_pure(finished(1, "a", "c"))
        .expect("repeat matches completed primary move");
    assert!(!repeated_primary.mutated);

    // A further term bump makes the state ambiguous -> conflict.
    let later = join(&done_primary, "a");
    let mut bumped = later.clone();
    {
        let indices = std::sync::Arc::make_mut(&mut bumped.indices);
        let meta = std::sync::Arc::make_mut(indices.get_mut(&index(1)).expect("index"));
        meta.allocation.primary_term += 1;
    }
    assert!(matches!(
        bumped.apply_delta_pure(finished(1, "a", "c")),
        Err(QuorixError::VersionConflict { .. })
    ));

    // Replica move: term stays 1, `b` leaves, `c` is in sync.
    let moving_replica = started(&move_copy(&two_copies_and_a_spare(), "b", "c"), 1, "c");
    let done_replica = step(&moving_replica, finished(1, "b", "c"));
    let repeated_replica = done_replica
        .apply_delta_pure(finished(1, "b", "c"))
        .expect("repeat matches completed replica move");
    assert!(!repeated_replica.mutated);
    // If `b` is still in `wanted`, it cannot be distinguished from a cancelled move -> conflict.
    let mut still_wanted = done_replica.clone();
    {
        let indices = std::sync::Arc::make_mut(&mut still_wanted.indices);
        let meta = std::sync::Arc::make_mut(indices.get_mut(&index(1)).expect("index"));
        meta.allocation.wanted.push(nid("b"));
    }
    assert!(matches!(
        still_wanted.apply_delta_pure(finished(1, "b", "c")),
        Err(QuorixError::VersionConflict { .. })
    ));
}

#[test]
fn redirect_never_duplicates_a_node_or_creates_a_self_move() {
    let mut alloc = IndexAllocation {
        wanted: vec![nid("a"), nid("c")],
        in_sync: vec![nid("a")],
        moves: vec![super::CopyMove {
            from: nid("a"),
            to: nid("c"),
        }],
        ..IndexAllocation::default()
    };
    alloc.redirect(&nid("a"), &nid("a"));
    assert_eq!(alloc.wanted, vec![nid("a"), nid("c")]);
    assert_eq!(alloc.moves.len(), 1);

    alloc.redirect(&nid("c"), &nid("a"));
    assert_eq!(alloc.wanted, vec![nid("a")]);
    assert!(alloc.moves.is_empty());
}

#[test]
fn should_split_gate_and_create_split_deltas_keep_apply_pure() {
    // Switch is on; new multi-shard indices split standalone and at placement version 2,
    // never at placement version 1 or for single-shard indices.
    const { assert!(SPLIT_INDICES_ENABLED) };
    assert!(should_split_new_index(5, false, 0));
    assert!(!should_split_new_index(1, false, 0));
    assert!(!should_split_new_index(5, true, PLACEMENT_VERSION));
    assert!(should_split_new_index(5, true, SHARD_PLACEMENT_VERSION));
    assert!(!should_split_new_index(1, true, SHARD_PLACEMENT_VERSION));
    assert!(!should_split_new_index_with(false, 5, false, 0));
    assert!(should_split_new_index_with(true, 5, false, 0));
    assert!(!should_split_new_index_with(true, 1, false, 0));
    assert!(!should_split_new_index_with(
        true,
        5,
        true,
        PLACEMENT_VERSION
    ));
    assert!(should_split_new_index_with(
        true,
        5,
        true,
        SHARD_PLACEMENT_VERSION
    ));

    let five = IndexSettings::new(5, 0);
    let three = IndexSettings::new(3, 0);

    // Replaying a 1.0.x CreateIndex (5 shards) always produces a whole index even when the
    // proposer switch is on.
    assert!(should_split_new_index_with(true, 5, false, 0));
    let legacy_uuid = IndexUuid::from_bytes([0x40; 16]);
    let after_legacy = step(
        &empty(),
        ClusterStateDelta::CreateIndex {
            uuid: legacy_uuid,
            name: "legacy-five".to_owned(),
            settings: five.clone(),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    let legacy_meta = after_legacy
        .index_by_uuid(&legacy_uuid)
        .expect("legacy index");
    assert!(!legacy_meta.is_split());
    assert_eq!(legacy_meta.unit_count(), 1);

    // Explicit CreateSplitIndex standalone yields 5 physical units.
    let split_uuid = IndexUuid::from_bytes([0x41; 16]);
    let after_split_standalone = step(
        &after_legacy,
        ClusterStateDelta::CreateSplitIndex {
            uuid: split_uuid,
            name: "split-five".to_owned(),
            settings: five.clone(),
            mapping: IndexMapping::default(),
            primary_terms: Vec::new(),
        },
    );
    let split_meta = after_split_standalone
        .index_by_uuid(&split_uuid)
        .expect("split standalone");
    assert!(split_meta.is_split());
    assert_eq!(split_meta.unit_count(), 5);

    // Plain CreateDataStream / RolloverDataStream also stay whole regardless of the switch.
    let ds_whole_uuid = IndexUuid::from_bytes([0x43; 16]);
    let ds_whole = crate::DataStreamMetadata {
        name: "logs-whole".to_owned(),
        timestamp_field: "@timestamp".to_owned(),
        generation: 1,
        backing_indices: vec![".ds-logs-whole-000001".to_owned()],
        template: "logs".to_owned(),
        hidden: false,
        allow_custom_routing: false,
        created_at_ms: 1,
    };
    let after_ds_whole = step(
        &empty(),
        ClusterStateDelta::CreateDataStream {
            data_stream: ds_whole,
            backing_uuid: ds_whole_uuid,
            settings: five.clone(),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    assert!(
        !after_ds_whole
            .index_by_uuid(&ds_whole_uuid)
            .expect("whole ds backing")
            .is_split()
    );
    let ds_roll_whole_uuid = IndexUuid::from_bytes([0x44; 16]);
    let after_ds_roll_whole = step(
        &after_ds_whole,
        ClusterStateDelta::RolloverDataStream {
            name: "logs-whole".to_owned(),
            expected_generation: 1,
            new_backing_index: ".ds-logs-whole-000002".to_owned(),
            new_backing_uuid: ds_roll_whole_uuid,
            settings: five,
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    assert!(
        !after_ds_roll_whole
            .index_by_uuid(&ds_roll_whole_uuid)
            .expect("whole rollover backing")
            .is_split()
    );

    // Cluster running placement version 1 refuses all split deltas.
    let v1 = step(
        &empty(),
        ClusterStateDelta::NodeJoined {
            node: node_v("a", true, PLACEMENT_VERSION),
        },
    );
    let v1 = step(&v1, set_placement(&v1));
    let create_split = ClusterStateDelta::CreateSplitIndex {
        uuid: IndexUuid::from_bytes([0x45; 16]),
        name: "split-restored".to_owned(),
        settings: three.clone(),
        mapping: IndexMapping::default(),
        primary_terms: Vec::new(),
    };
    assert!(v1.apply_delta_pure(create_split.clone()).is_err());
    let ds_split = crate::DataStreamMetadata {
        name: "logs-split".to_owned(),
        timestamp_field: "@timestamp".to_owned(),
        generation: 1,
        backing_indices: vec![".ds-logs-split-000001".to_owned()],
        template: "logs".to_owned(),
        hidden: false,
        allow_custom_routing: false,
        created_at_ms: 1,
    };
    assert!(
        v1.apply_delta_pure(ClusterStateDelta::CreateSplitDataStream {
            data_stream: ds_split.clone(),
            backing_uuid: IndexUuid::from_bytes([0x46; 16]),
            settings: three.clone(),
            mapping: IndexMapping::default(),
            primary_terms: Vec::new(),
        })
        .is_err()
    );

    // Cluster running placement version 2 accepts split index and split data stream deltas.
    let mut v2 = empty();
    for name in ["a", "b", "c"] {
        v2 = step(
            &v2,
            ClusterStateDelta::NodeJoined {
                node: node_v(name, true, SHARD_PLACEMENT_VERSION),
            },
        );
    }
    v2 = step(&v2, set_placement(&v2));
    // The switch to version 1 forgets what the nodes reported, so they announce themselves again.
    for name in ["a", "b", "c"] {
        v2 = step(
            &v2,
            ClusterStateDelta::NodeJoined {
                node: node_v(name, true, SHARD_PLACEMENT_VERSION),
            },
        );
    }
    v2 = step(
        &v2,
        ClusterStateDelta::SetPlacementVersion {
            version: SHARD_PLACEMENT_VERSION,
            nodes: vec![nid("a"), nid("b"), nid("c")],
        },
    );
    assert_eq!(v2.placement_version, SHARD_PLACEMENT_VERSION);
    v2 = step(&v2, create_split);
    let meta = v2
        .index_by_uuid(&IndexUuid::from_bytes([0x45; 16]))
        .expect("split index present");
    assert!(meta.is_split());
    assert_eq!(meta.unit_count(), 3);
    let primaries: BTreeSet<_> = meta
        .unit_allocations()
        .filter_map(|(_, alloc)| alloc.primary.clone())
        .collect();
    assert_eq!(primaries.len(), 3);

    // Split data stream create and rollover produce split backing indices.
    let ds_split_uuid = IndexUuid::from_bytes([0x46; 16]);
    v2 = step(
        &v2,
        ClusterStateDelta::CreateSplitDataStream {
            data_stream: ds_split,
            backing_uuid: ds_split_uuid,
            settings: three.clone(),
            mapping: IndexMapping::default(),
            primary_terms: Vec::new(),
        },
    );
    assert_eq!(
        v2.index_by_uuid(&ds_split_uuid)
            .expect("split ds backing")
            .unit_count(),
        3
    );
    let ds_roll_split_uuid = IndexUuid::from_bytes([0x47; 16]);
    v2 = step(
        &v2,
        ClusterStateDelta::RolloverSplitDataStream {
            name: "logs-split".to_owned(),
            expected_generation: 1,
            new_backing_index: ".ds-logs-split-000002".to_owned(),
            new_backing_uuid: ds_roll_split_uuid,
            settings: three.clone(),
            mapping: IndexMapping::default(),
            primary_terms: Vec::new(),
        },
    );
    assert_eq!(
        v2.index_by_uuid(&ds_roll_split_uuid)
            .expect("split rollover backing")
            .unit_count(),
        3
    );

    // Repeat create with the same uuid and name is a no-op; 1-shard split is refused.
    let repeat = v2
        .apply_delta_pure(ClusterStateDelta::CreateSplitIndex {
            uuid: IndexUuid::from_bytes([0x45; 16]),
            name: "split-restored".to_owned(),
            settings: three.clone(),
            mapping: IndexMapping::default(),
            primary_terms: Vec::new(),
        })
        .expect("repeat safe");
    assert!(!repeat.mutated);
    assert!(
        v2.apply_delta_pure(ClusterStateDelta::CreateSplitIndex {
            uuid: IndexUuid::from_bytes([0x42; 16]),
            name: "too-small".to_owned(),
            settings: IndexSettings {
                number_of_shards: 1,
                ..three
            },
            mapping: IndexMapping::default(),
            primary_terms: Vec::new(),
        })
        .is_err()
    );
}

#[test]
fn convert_layout_refuses_invalid_states_and_repeat_and_omits_empty_converting() {
    // Refused before placement version 2.
    let v1 = {
        let mut s = empty();
        for name in ["a", "b", "c"] {
            s = step(
                &s,
                ClusterStateDelta::NodeJoined {
                    node: node_v(name, true, PLACEMENT_VERSION),
                },
            );
        }
        step(&s, set_placement(&s))
    };
    let v1_idx = step(
        &v1,
        ClusterStateDelta::CreateIndex {
            uuid: index(1),
            name: "multi".to_owned(),
            settings: IndexSettings::new(3, 1),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    let term_v1 = v1_idx.indices[&index(1)].allocation.primary_term;
    assert!(
        v1_idx
            .apply_delta_pure(ClusterStateDelta::ConvertLayout {
                index_uuid: index(1),
                primary_term: term_v1,
            })
            .is_err()
    );

    let v2 = nodes_up_v2(&["a", "b", "c"]);
    // Single-shard index is refused.
    let one_shard = create(&v2, 2, 1);
    let term_one = one_shard.indices[&index(2)].allocation.primary_term;
    assert!(
        one_shard
            .apply_delta_pure(ClusterStateDelta::ConvertLayout {
                index_uuid: index(2),
                primary_term: term_one,
            })
            .is_err()
    );

    // Whole 3-shard index with a recovering copy is refused until recovery finishes.
    let created = step(
        &v2,
        ClusterStateDelta::CreateIndex {
            uuid: index(3),
            name: "logs".to_owned(),
            settings: IndexSettings::new(3, 2),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    let term = created.indices[&index(3)].allocation.primary_term;
    assert!(
        created
            .apply_delta_pure(ClusterStateDelta::ConvertLayout {
                index_uuid: index(3),
                primary_term: term,
            })
            .is_err()
    );

    let settled = finish_unit_recoveries(created);
    let json_before = serde_json::to_string(&*settled.indices[&index(3)]).expect("serialize");
    assert!(!json_before.contains("\"converting\""));

    // Closed index is refused.
    let closed = step(
        &settled,
        ClusterStateDelta::UpdateSettings {
            index_uuid: index(3),
            update: crate::IndexSettingsUpdate::default().set_extra("index.state", "close"),
        },
    );
    assert!(matches!(
        closed.apply_delta_pure(ClusterStateDelta::ConvertLayout {
            index_uuid: index(3),
            primary_term: term,
        }),
        Err(QuorixError::IndexClosed { .. })
    ));

    // Wrong primary term is refused.
    assert!(matches!(
        settled.apply_delta_pure(ClusterStateDelta::ConvertLayout {
            index_uuid: index(3),
            primary_term: term + 1,
        }),
        Err(QuorixError::VersionConflict { .. })
    ));

    // Moving copy blocks conversion (order: MoveCopy before ConvertLayout).
    let (from, to) = {
        let a = &settled.indices[&index(3)].allocation;
        let from = a.in_sync[0].clone();
        let to = nid("d");
        (from, to)
    };
    let with_d = step(
        &settled,
        ClusterStateDelta::NodeJoined {
            node: node_v("d", true, SHARD_PLACEMENT_VERSION),
        },
    );
    let moving = step(
        &with_d,
        ClusterStateDelta::MoveCopy {
            index_uuid: index(3),
            shard: 0,
            from_node: from,
            to_node: to,
        },
    );
    assert!(
        moving
            .apply_delta_pure(ClusterStateDelta::ConvertLayout {
                index_uuid: index(3),
                primary_term: moving.indices[&index(3)].allocation.primary_term,
            })
            .is_err()
    );

    // Valid conversion preserves nodes, primary, and term on all 3 units, marks all copies
    // converting (Initializing in routing), refuses repeat ConvertLayout, and refuses moves
    // until ConversionReady clears every converting copy.
    let converted = step(
        &settled,
        ClusterStateDelta::ConvertLayout {
            index_uuid: index(3),
            primary_term: term,
        },
    );
    let orig = &settled.indices[&index(3)].allocation;
    let conv_meta = &converted.indices[&index(3)];
    assert!(conv_meta.is_split());
    assert_eq!(conv_meta.unit_count(), 3);
    for (unit, alloc) in conv_meta.unit_allocations() {
        assert_eq!(alloc.primary, orig.primary, "unit {unit}");
        assert_eq!(alloc.primary_term, orig.primary_term, "unit {unit}");
        assert_eq!(alloc.in_sync, orig.in_sync, "unit {unit}");
        assert_eq!(alloc.wanted, orig.wanted, "unit {unit}");
        assert_eq!(alloc.converting, orig.in_sync, "unit {unit}");
    }
    assert!(
        conv_meta
            .shards
            .iter()
            .all(|s| s.state == ShardState::Initializing)
    );
    let json_conv = serde_json::to_string(&**conv_meta).expect("serialize converting");
    assert!(json_conv.contains("\"converting\""));

    // Repeat ConvertLayout is refused as already split.
    assert!(
        converted
            .apply_delta_pure(ClusterStateDelta::ConvertLayout {
                index_uuid: index(3),
                primary_term: term,
            })
            .is_err()
    );

    // MoveCopy during conversion is refused (order: ConvertLayout before MoveCopy).
    assert!(
        converted
            .apply_delta_pure(ClusterStateDelta::MoveCopy {
                index_uuid: index(3),
                shard: 1,
                from_node: orig.in_sync[0].clone(),
                to_node: nid("d"),
            })
            .is_err()
    );

    // Mark nodes ready one by one; ConversionReady is repeat-safe.
    let ready_one = step(
        &converted,
        ClusterStateDelta::ConversionReady {
            index_uuid: index(3),
            node_id: nid("a"),
        },
    );
    let repeat_ready = ready_one
        .apply_delta_pure(ClusterStateDelta::ConversionReady {
            index_uuid: index(3),
            node_id: nid("a"),
        })
        .expect("repeat ready");
    assert!(!repeat_ready.mutated);

    // Node leaving while converting is removed from in_sync and converting on every unit.
    let left = step(
        &ready_one,
        ClusterStateDelta::NodeLeft { node_id: nid("b") },
    );
    for (_, alloc) in left.indices[&index(3)].unit_allocations() {
        assert!(!alloc.in_sync.contains(&nid("b")));
        assert!(!alloc.converting.contains(&nid("b")));
        assert_eq!(alloc.converting, vec![nid("c")]);
    }
    let done = step(
        &left,
        ClusterStateDelta::ConversionReady {
            index_uuid: index(3),
            node_id: nid("c"),
        },
    );
    let done_meta = &done.indices[&index(3)];
    assert!(
        done_meta
            .unit_allocations()
            .all(|(_, a)| !a.is_converting())
    );
    let json_done = serde_json::to_string(&**done_meta).expect("serialize done");
    assert!(!json_done.contains("\"converting\""));
}

#[test]
fn copy_failed_cannot_remove_last_ready_copy_during_conversion_and_late_ready_ignored() {
    let v2 = nodes_up_v2(&["a", "b", "c"]);
    let created = step(
        &v2,
        ClusterStateDelta::CreateIndex {
            uuid: index(9),
            name: "conv-guard".to_owned(),
            settings: IndexSettings::new(2, 2),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    let settled = finish_unit_recoveries(created);
    let term = settled.indices[&index(9)].allocation.primary_term;
    let converting = step(
        &settled,
        ClusterStateDelta::ConvertLayout {
            index_uuid: index(9),
            primary_term: term,
        },
    );
    // While no copy is ready yet, failing another copy is refused.
    assert!(matches!(
        converting.apply_delta_pure(ClusterStateDelta::CopyFailed {
            index_uuid: index(9),
            shard: 0,
            node_id: nid("c"),
            primary_term: term,
        }),
        Err(QuorixError::VersionConflict { .. })
    ));

    // Once `a` is ready, `b` can be failed, leaving `a` as the sole ready copy.
    let a_ready = step(
        &converting,
        ClusterStateDelta::ConversionReady {
            index_uuid: index(9),
            node_id: nid("a"),
        },
    );
    let b_failed = step(
        &a_ready,
        ClusterStateDelta::CopyFailed {
            index_uuid: index(9),
            shard: 0,
            node_id: nid("b"),
            primary_term: term,
        },
    );
    // While `b` is removed from shard 0 only, a late ConversionReady must not clear shard 1.
    assert!(matches!(
        b_failed.apply_delta_pure(ClusterStateDelta::ConversionReady {
            index_uuid: index(9),
            node_id: nid("b"),
        }),
        Err(QuorixError::VersionConflict { .. })
    ));
    let b_failed = step(
        &b_failed,
        ClusterStateDelta::CopyFailed {
            index_uuid: index(9),
            shard: 1,
            node_id: nid("b"),
            primary_term: term,
        },
    );
    // A late ConversionReady from failed copy `b` is ignored and cannot restore it.
    let late = b_failed
        .apply_delta_pure(ClusterStateDelta::ConversionReady {
            index_uuid: index(9),
            node_id: nid("b"),
        })
        .expect("late ready ignored");
    assert!(!late.mutated);
    for (_, alloc) in b_failed.indices[&index(9)].unit_allocations() {
        assert!(!alloc.in_sync.contains(&nid("b")));
    }

    // Even if `a` were non-primary on a unit, failing the last ready copy is refused.
    let mut non_primary_a = a_ready.clone();
    {
        let indices = std::sync::Arc::make_mut(&mut non_primary_a.indices);
        let meta = std::sync::Arc::make_mut(indices.get_mut(&index(9)).expect("meta"));
        meta.allocation.primary = Some(nid("b"));
    }
    assert!(matches!(
        non_primary_a.apply_delta_pure(ClusterStateDelta::CopyFailed {
            index_uuid: index(9),
            shard: 0,
            node_id: nid("a"),
            primary_term: term,
        }),
        Err(QuorixError::VersionConflict { .. })
    ));
}

#[test]
fn primary_terms_seed_restored_indices_and_gate_on_v3() {
    // 1.0.4/1.0.5 JSON without `primary_terms` decodes cleanly, and empty `primary_terms` is omitted.
    let old_json = serde_json::json!({
        "CreateIndex": {
            "uuid": index(1),
            "name": "books",
            "settings": IndexSettings::new(1, 1),
        }
    });
    let decoded: ClusterStateDelta =
        serde_json::from_value(old_json).expect("decode 1.0.5 CreateIndex");
    assert_eq!(decoded.required_placement_version(), None);
    let encoded = serde_json::to_string(&decoded).expect("encode");
    assert!(
        !encoded.contains("primary_terms"),
        "empty primary_terms must be omitted: {encoded}"
    );

    let v2 = nodes_up_v2(&["a", "b"]);
    let term_create = ClusterStateDelta::CreateIndex {
        uuid: index(2),
        name: "restored-books".to_owned(),
        settings: IndexSettings::new(1, 1),
        mapping: IndexMapping::default(),
        shards: Vec::new(),
        primary_terms: vec![2],
    };
    assert_eq!(
        term_create.required_placement_version(),
        Some(PRIMARY_TERM_PLACEMENT_VERSION)
    );
    assert!(
        v2.apply_delta_pure(term_create.clone()).is_err(),
        "non-empty primary_terms must require placement version 3 in a cluster"
    );

    // Split index without primary_terms still works at version 2 (1.0.6).
    let plain_split = step(
        &v2,
        ClusterStateDelta::CreateSplitIndex {
            uuid: index(7),
            name: "split-v2".to_owned(),
            settings: IndexSettings::new(2, 0),
            mapping: IndexMapping::default(),
            primary_terms: Vec::new(),
        },
    );
    assert_eq!(plain_split.indices[&index(7)].allocation.primary_term, 1);

    let v3 = step(
        &step(
            &step(
                &v2,
                ClusterStateDelta::NodeJoined {
                    node: node_v("a", true, PRIMARY_TERM_PLACEMENT_VERSION),
                },
            ),
            ClusterStateDelta::NodeJoined {
                node: node_v("b", true, PRIMARY_TERM_PLACEMENT_VERSION),
            },
        ),
        ClusterStateDelta::SetPlacementVersion {
            version: PRIMARY_TERM_PLACEMENT_VERSION,
            nodes: vec![nid("a"), nid("b")],
        },
    );
    let bad_len = ClusterStateDelta::CreateIndex {
        uuid: index(3),
        name: "bad".to_owned(),
        settings: IndexSettings::new(2, 0),
        mapping: IndexMapping::default(),
        shards: Vec::new(),
        primary_terms: vec![2, 3],
    };
    assert!(
        v3.apply_delta_pure(bad_len).is_err(),
        "whole index accepts 1 term"
    );

    // Whole index: seeded with 2, primary allocation bumps 2 -> 3.
    let restored = step(&v3, term_create);
    assert_eq!(restored.indices[&index(2)].allocation.primary_term, 3);
    assert!(
        restored.indices[&index(2)]
            .shards
            .iter()
            .filter(|s| s.primary)
            .all(|s| s.primary_term.as_u64() == 3)
    );

    // Split index: each unit keeps its own snapshot term and bumps by 1 on allocation.
    let split = step(
        &restored,
        ClusterStateDelta::CreateSplitIndex {
            uuid: index(4),
            name: "split-books".to_owned(),
            settings: IndexSettings::new(2, 0),
            mapping: IndexMapping::default(),
            primary_terms: vec![2, 5],
        },
    );
    assert_eq!(split.indices[&index(4)].allocation.primary_term, 3);
    assert_eq!(
        split.indices[&index(4)].shard_allocations[0].primary_term,
        6
    );

    // Data stream create + rollover preserve backing index primary terms (whole and split).
    let ds = step(
        &split,
        ClusterStateDelta::CreateDataStream {
            data_stream: DataStreamMetadata {
                name: "logs".to_owned(),
                timestamp_field: "@timestamp".to_owned(),
                generation: 1,
                backing_indices: vec![".ds-logs-000001".to_owned()],
                template: "logs-tpl".to_owned(),
                hidden: false,
                allow_custom_routing: false,
                created_at_ms: 0,
            },
            backing_uuid: index(5),
            settings: IndexSettings::new(1, 0),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: vec![3],
        },
    );
    assert_eq!(ds.indices[&index(5)].allocation.primary_term, 4);
    let rolled = step(
        &ds,
        ClusterStateDelta::RolloverDataStream {
            name: "logs".to_owned(),
            expected_generation: 1,
            new_backing_index: ".ds-logs-000002".to_owned(),
            new_backing_uuid: index(6),
            settings: IndexSettings::new(1, 0),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: vec![4],
        },
    );
    assert_eq!(rolled.indices[&index(6)].allocation.primary_term, 5);
    let split_ds = step(
        &rolled,
        ClusterStateDelta::CreateSplitDataStream {
            data_stream: DataStreamMetadata {
                name: "slogs".to_owned(),
                timestamp_field: "@timestamp".to_owned(),
                generation: 1,
                backing_indices: vec![".ds-slogs-000001".to_owned()],
                template: "slogs-tpl".to_owned(),
                hidden: false,
                allow_custom_routing: false,
                created_at_ms: 0,
            },
            backing_uuid: index(8),
            settings: IndexSettings::new(2, 0),
            mapping: IndexMapping::default(),
            primary_terms: vec![2, 4],
        },
    );
    assert_eq!(split_ds.indices[&index(8)].allocation.primary_term, 3);
    assert_eq!(
        split_ds.indices[&index(8)].shard_allocations[0].primary_term,
        5
    );
    let split_rolled = step(
        &split_ds,
        ClusterStateDelta::RolloverSplitDataStream {
            name: "slogs".to_owned(),
            expected_generation: 1,
            new_backing_index: ".ds-slogs-000002".to_owned(),
            new_backing_uuid: index(9),
            settings: IndexSettings::new(2, 0),
            mapping: IndexMapping::default(),
            primary_terms: vec![3, 6],
        },
    );
    assert_eq!(split_rolled.indices[&index(9)].allocation.primary_term, 4);
    assert_eq!(
        split_rolled.indices[&index(9)].shard_allocations[0].primary_term,
        7
    );
}

#[test]
fn placement_version_three_waits_for_107_and_allows_jump_from_one() {
    let raw = step(
        &step(
            &empty(),
            ClusterStateDelta::NodeJoined {
                node: node_v("a", true, PRIMARY_TERM_PLACEMENT_VERSION),
            },
        ),
        ClusterStateDelta::NodeJoined {
            node: node_v("b", true, SHARD_PLACEMENT_VERSION),
        },
    );
    // Cannot jump directly from 0 to 3.
    assert!(
        raw.apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
            version: PRIMARY_TERM_PLACEMENT_VERSION,
            nodes: vec![nid("a"), nid("b")],
        })
        .is_err()
    );
    let v1 = step(&raw, set_placement(&raw));
    let v1 = step(
        &step(
            &v1,
            ClusterStateDelta::NodeJoined {
                node: node_v("a", true, PRIMARY_TERM_PLACEMENT_VERSION),
            },
        ),
        ClusterStateDelta::NodeJoined {
            node: node_v("b", true, SHARD_PLACEMENT_VERSION),
        },
    );
    // Node b is 1.0.6 (version 2), so version 3 is refused.
    assert!(
        v1.apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
            version: PRIMARY_TERM_PLACEMENT_VERSION,
            nodes: vec![nid("a"), nid("b")],
        })
        .is_err()
    );
    // Jumping from 1 directly to 3 (1.0.5 -> 1.0.7) works once every node reports 3.
    let all_107 = step(
        &v1,
        ClusterStateDelta::NodeJoined {
            node: node_v("b", true, PRIMARY_TERM_PLACEMENT_VERSION),
        },
    );
    let v3 = step(
        &all_107,
        ClusterStateDelta::SetPlacementVersion {
            version: PRIMARY_TERM_PLACEMENT_VERSION,
            nodes: vec![nid("a"), nid("b")],
        },
    );
    assert_eq!(v3.placement_version, PRIMARY_TERM_PLACEMENT_VERSION);
    // Once at version 3, a 1.0.6 node (version 2) cannot join.
    assert!(
        v3.apply_delta_pure(ClusterStateDelta::NodeJoined {
            node: node_v("c", true, SHARD_PLACEMENT_VERSION),
        })
        .is_err()
    );
}

#[test]
fn raise_primary_term_is_monotonic_primary_only_and_requires_v3() {
    let v2 = nodes_up_v2(&["a", "b"]);
    let v2 = step(
        &v2,
        ClusterStateDelta::CreateIndex {
            uuid: index(1),
            name: "stuck".to_owned(),
            settings: IndexSettings::new(1, 1),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    let primary = v2.indices[&index(1)].allocation.primary.clone().expect("p");
    let other = if primary == nid("a") {
        nid("b")
    } else {
        nid("a")
    };
    assert!(
        v2.apply_delta_pure(ClusterStateDelta::RaisePrimaryTerm {
            index_uuid: index(1),
            shard: 0,
            node_id: primary.clone(),
            primary_term: 4,
        })
        .is_err(),
        "RaisePrimaryTerm must require placement version 3"
    );

    let v3 = step(
        &step(
            &step(
                &v2,
                ClusterStateDelta::NodeJoined {
                    node: node_v("a", true, PRIMARY_TERM_PLACEMENT_VERSION),
                },
            ),
            ClusterStateDelta::NodeJoined {
                node: node_v("b", true, PRIMARY_TERM_PLACEMENT_VERSION),
            },
        ),
        ClusterStateDelta::SetPlacementVersion {
            version: PRIMARY_TERM_PLACEMENT_VERSION,
            nodes: vec![nid("a"), nid("b")],
        },
    );
    assert!(matches!(
        v3.apply_delta_pure(ClusterStateDelta::RaisePrimaryTerm {
            index_uuid: index(1),
            shard: 0,
            node_id: other,
            primary_term: 4,
        }),
        Err(QuorixError::VersionConflict { .. })
    ));

    let raised = v3
        .apply_delta_pure(ClusterStateDelta::RaisePrimaryTerm {
            index_uuid: index(1),
            shard: 0,
            node_id: primary.clone(),
            primary_term: 4,
        })
        .expect("raise");
    assert!(raised.mutated);
    assert_eq!(
        raised.next_state.indices[&index(1)].allocation.primary_term,
        4
    );

    // Repeating the same or a lower term is a no-op.
    for term in [4, 2] {
        let again = raised
            .next_state
            .apply_delta_pure(ClusterStateDelta::RaisePrimaryTerm {
                index_uuid: index(1),
                shard: 0,
                node_id: primary.clone(),
                primary_term: term,
            })
            .expect("repeat-safe");
        assert!(!again.mutated);
        assert_eq!(
            again.next_state.indices[&index(1)].allocation.primary_term,
            4
        );
    }
}

#[test]
fn rollback_convert_layout_reverts_when_no_copy_ready_and_refuses_after_ready() {
    let base = nodes_up_v2(&["a", "b"]);
    let created = step(
        &base,
        ClusterStateDelta::CreateIndex {
            uuid: index(9),
            name: "logs".to_owned(),
            settings: IndexSettings::new(2, 1),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    let settled = finish_unit_recoveries(created);
    let term = settled.indices[&index(9)].allocation.primary_term;
    let converting = step(
        &settled,
        ClusterStateDelta::ConvertLayout {
            index_uuid: index(9),
            primary_term: term,
        },
    );
    let rolled_back = step(
        &converting,
        ClusterStateDelta::RollbackConvertLayout {
            index_uuid: index(9),
            primary_term: term,
        },
    );
    let meta = &rolled_back.indices[&index(9)];
    assert!(!meta.is_split());
    assert!(!meta.allocation.is_converting());
    assert_eq!(meta.allocation.primary_term, term);
    assert_eq!(meta.allocation.in_sync, vec![nid("a"), nid("b")]);

    let repeat = rolled_back
        .apply_delta_pure(ClusterStateDelta::RollbackConvertLayout {
            index_uuid: index(9),
            primary_term: term,
        })
        .expect("repeat-safe rollback");
    assert!(!repeat.mutated);

    let a_ready = step(
        &converting,
        ClusterStateDelta::ConversionReady {
            index_uuid: index(9),
            node_id: nid("a"),
        },
    );
    assert!(matches!(
        a_ready.apply_delta_pure(ClusterStateDelta::RollbackConvertLayout {
            index_uuid: index(9),
            primary_term: term,
        }),
        Err(QuorixError::VersionConflict { .. })
    ));
}

#[test]
fn rollover_replay_of_earlier_generation_is_gated_on_v3() {
    let make_ds = |name: &str, backing: &str, generation: u64| DataStreamMetadata {
        name: name.to_owned(),
        timestamp_field: "@timestamp".to_owned(),
        generation,
        backing_indices: vec![backing.to_owned()],
        template: format!("{name}-tpl"),
        hidden: false,
        allow_custom_routing: false,
        created_at_ms: 42,
    };

    // Whole data stream at placement version 2: latest rollover repeats, earlier one stays stale.
    let v2 = nodes_up_v2(&["a", "b"]);
    let v2 = step(
        &v2,
        ClusterStateDelta::CreateDataStream {
            data_stream: make_ds("logs", ".ds-logs-000002", 2),
            backing_uuid: index(2),
            settings: IndexSettings::new(1, 0),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    assert_eq!(v2.data_streams["logs"].generation, 2);
    let r2 = ClusterStateDelta::RolloverDataStream {
        name: "logs".to_owned(),
        expected_generation: 2,
        new_backing_index: ".ds-logs-000003".to_owned(),
        new_backing_uuid: index(3),
        settings: IndexSettings::new(1, 0),
        mapping: IndexMapping::default(),
        shards: Vec::new(),
        primary_terms: Vec::new(),
    };
    let r3 = ClusterStateDelta::RolloverDataStream {
        name: "logs".to_owned(),
        expected_generation: 3,
        new_backing_index: ".ds-logs-000004".to_owned(),
        new_backing_uuid: index(4),
        settings: IndexSettings::new(1, 0),
        mapping: IndexMapping::default(),
        shards: Vec::new(),
        primary_terms: Vec::new(),
    };
    let v2 = step(&step(&v2, r2.clone()), r3.clone());
    assert_eq!(v2.data_streams["logs"].generation, 4);
    assert_eq!(
        v2.data_streams["logs"].backing_indices,
        vec![".ds-logs-000002", ".ds-logs-000003", ".ds-logs-000004"]
    );
    assert!(
        !v2.apply_delta_pure(r3.clone())
            .expect("latest replay")
            .mutated
    );
    assert!(matches!(
        v2.apply_delta_pure(r2.clone()),
        Err(QuorixError::StaleWriteIndex { .. })
    ));

    // At placement version 3, earlier rollover replay is still rejected as stale.
    let v3_only = step(
        &step(
            &step(
                &v2,
                ClusterStateDelta::NodeJoined {
                    node: node_v("a", true, PRIMARY_TERM_PLACEMENT_VERSION),
                },
            ),
            ClusterStateDelta::NodeJoined {
                node: node_v("b", true, PRIMARY_TERM_PLACEMENT_VERSION),
            },
        ),
        ClusterStateDelta::SetPlacementVersion {
            version: PRIMARY_TERM_PLACEMENT_VERSION,
            nodes: vec![nid("a"), nid("b")],
        },
    );
    assert!(matches!(
        v3_only.apply_delta_pure(r2.clone()),
        Err(QuorixError::StaleWriteIndex { .. })
    ));

    // At placement version 4, replaying an earlier whole or split rollover with matching UUID
    // and position is a no-op, while a wrong UUID or wrong generation is still rejected.
    let v3 = step(
        &step(
            &step(
                &v3_only,
                ClusterStateDelta::NodeJoined {
                    node: node_v("a", true, HISTORY_PLACEMENT_VERSION),
                },
            ),
            ClusterStateDelta::NodeJoined {
                node: node_v("b", true, HISTORY_PLACEMENT_VERSION),
            },
        ),
        ClusterStateDelta::SetPlacementVersion {
            version: HISTORY_PLACEMENT_VERSION,
            nodes: vec![nid("a"), nid("b")],
        },
    );
    assert!(
        !v3.apply_delta_pure(r2)
            .expect("v3 earlier whole replay")
            .mutated
    );
    assert!(matches!(
        v3.apply_delta_pure(ClusterStateDelta::RolloverDataStream {
            name: "logs".to_owned(),
            expected_generation: 2,
            new_backing_index: ".ds-logs-000003".to_owned(),
            new_backing_uuid: index(99),
            settings: IndexSettings::new(1, 0),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        }),
        Err(QuorixError::StaleWriteIndex { .. })
    ));
    assert!(matches!(
        v3.apply_delta_pure(ClusterStateDelta::RolloverDataStream {
            name: "logs".to_owned(),
            expected_generation: 1,
            new_backing_index: ".ds-logs-000003".to_owned(),
            new_backing_uuid: index(3),
            settings: IndexSettings::new(1, 0),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        }),
        Err(QuorixError::StaleWriteIndex { .. })
    ));

    let sr1 = ClusterStateDelta::RolloverSplitDataStream {
        name: "slogs".to_owned(),
        expected_generation: 1,
        new_backing_index: ".ds-slogs-000002".to_owned(),
        new_backing_uuid: index(12),
        settings: IndexSettings::new(2, 0),
        mapping: IndexMapping::default(),
        primary_terms: Vec::new(),
    };
    let sr2 = ClusterStateDelta::RolloverSplitDataStream {
        name: "slogs".to_owned(),
        expected_generation: 2,
        new_backing_index: ".ds-slogs-000003".to_owned(),
        new_backing_uuid: index(13),
        settings: IndexSettings::new(2, 0),
        mapping: IndexMapping::default(),
        primary_terms: Vec::new(),
    };
    let v3 = step(
        &v3,
        ClusterStateDelta::CreateSplitDataStream {
            data_stream: make_ds("slogs", ".ds-slogs-000001", 1),
            backing_uuid: index(11),
            settings: IndexSettings::new(2, 0),
            mapping: IndexMapping::default(),
            primary_terms: Vec::new(),
        },
    );
    let v3 = step(&step(&v3, sr1.clone()), sr2);
    assert!(
        !v3.apply_delta_pure(sr1)
            .expect("v3 earlier split replay")
            .mutated
    );

    // Standalone state also accepts earlier rollover replay without mutating state.
    let solo = step(
        &empty(),
        ClusterStateDelta::CreateDataStream {
            data_stream: make_ds("solo", ".ds-solo-000001", 1),
            backing_uuid: index(21),
            settings: IndexSettings::new(1, 0),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    let solo_r1 = ClusterStateDelta::RolloverDataStream {
        name: "solo".to_owned(),
        expected_generation: 1,
        new_backing_index: ".ds-solo-000002".to_owned(),
        new_backing_uuid: index(22),
        settings: IndexSettings::new(1, 0),
        mapping: IndexMapping::default(),
        shards: Vec::new(),
        primary_terms: Vec::new(),
    };
    let solo_r2 = ClusterStateDelta::RolloverDataStream {
        name: "solo".to_owned(),
        expected_generation: 2,
        new_backing_index: ".ds-solo-000003".to_owned(),
        new_backing_uuid: index(23),
        settings: IndexSettings::new(1, 0),
        mapping: IndexMapping::default(),
        shards: Vec::new(),
        primary_terms: Vec::new(),
    };
    let solo = step(&step(&solo, solo_r1.clone()), solo_r2);
    assert!(!solo.apply_delta_pure(solo_r1).expect("solo replay").mutated);
}

fn node_v3(name: &str, data: bool) -> ClusterNode {
    node_v(name, data, HISTORY_PLACEMENT_VERSION)
}

fn cluster_v3(names: &[(&str, bool)]) -> ClusterState {
    let mut state = empty();
    for (name, data) in names {
        state = step(
            &state,
            ClusterStateDelta::NodeJoined {
                node: node_v3(name, *data),
            },
        );
    }
    state = step(
        &state,
        ClusterStateDelta::SetPlacementVersion {
            version: PLACEMENT_VERSION,
            nodes: names.iter().map(|(n, _)| nid(n)).collect(),
        },
    );
    for (name, data) in names {
        state = step(
            &state,
            ClusterStateDelta::NodeJoined {
                node: node_v3(name, *data),
            },
        );
    }
    step(
        &state,
        ClusterStateDelta::SetPlacementVersion {
            version: HISTORY_PLACEMENT_VERSION,
            nodes: names.iter().map(|(n, _)| nid(n)).collect(),
        },
    )
}

#[test]
fn reroute_allocate_commands_enforce_version_data_loss_and_history() {
    // Older JSON without history_id or empty_primary still deserializes cleanly.
    let legacy: IndexAllocation =
        serde_json::from_str(r#"{"primary_term":2,"primary":"a","in_sync":["a"],"recovering":[]}"#)
            .expect("legacy alloc");
    assert_eq!(legacy.history_id, 0);
    assert!(!legacy.empty_primary);

    // Build a v2 cluster and confirm AllocatePrimary/AllocateReplica refuse mutation.
    let mut v2 = empty();
    for name in ["a", "b", "c"] {
        v2 = step(
            &v2,
            ClusterStateDelta::NodeJoined {
                node: node_v(name, true, SHARD_PLACEMENT_VERSION),
            },
        );
    }
    v2 = step(
        &v2,
        ClusterStateDelta::SetPlacementVersion {
            version: PLACEMENT_VERSION,
            nodes: vec![nid("a"), nid("b"), nid("c")],
        },
    );
    for name in ["a", "b", "c"] {
        v2 = step(
            &v2,
            ClusterStateDelta::NodeJoined {
                node: node_v(name, true, SHARD_PLACEMENT_VERSION),
            },
        );
    }
    v2 = step(
        &v2,
        ClusterStateDelta::SetPlacementVersion {
            version: SHARD_PLACEMENT_VERSION,
            nodes: vec![nid("a"), nid("b"), nid("c")],
        },
    );
    let idx_uuid = index(90);
    v2 = step(
        &v2,
        ClusterStateDelta::CreateIndex {
            uuid: idx_uuid,
            name: "v2idx".to_owned(),
            settings: IndexSettings::new(1, 0),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    let v2_primary = v2
        .index_by_uuid(&idx_uuid)
        .expect("v2idx")
        .allocation
        .primary
        .clone()
        .expect("primary");
    let v2_other = ["a", "b", "c"]
        .into_iter()
        .find(|n| nid(n) != v2_primary)
        .expect("other");
    let v2_primary_node = v2_primary.clone();
    v2 = step(
        &v2,
        ClusterStateDelta::NodeLeft {
            node_id: v2_primary,
        },
    );
    let err = v2
        .apply_delta_pure(ClusterStateDelta::AllocatePrimary {
            index_uuid: idx_uuid,
            shard: 0,
            node_id: nid(v2_other),
            empty: true,
            accept_data_loss: true,
            defer_replicas: false,
        })
        .expect_err("v2 must refuse allocate_empty_primary");
    assert!(err.to_string().contains("placement version [4]"), "{err}");

    // A placement-version-3 cluster (1.0.6) must also refuse AllocatePrimary / AllocateReplica.
    let mut v3_state = v2.clone();
    for name in ["a", "b", "c"] {
        v3_state = step(
            &v3_state,
            ClusterStateDelta::NodeJoined {
                node: node_v(name, true, PRIMARY_TERM_PLACEMENT_VERSION),
            },
        );
    }
    v3_state = step(
        &v3_state,
        ClusterStateDelta::SetPlacementVersion {
            version: PRIMARY_TERM_PLACEMENT_VERSION,
            nodes: vec![nid("a"), nid("b"), nid("c")],
        },
    );
    v3_state = step(
        &v3_state,
        ClusterStateDelta::NodeLeft {
            node_id: v2_primary_node,
        },
    );
    let err_v3 = v3_state
        .apply_delta_pure(ClusterStateDelta::AllocatePrimary {
            index_uuid: idx_uuid,
            shard: 0,
            node_id: nid(v2_other),
            empty: true,
            accept_data_loss: true,
            defer_replicas: false,
        })
        .expect_err("v3 must refuse allocate_empty_primary");
    assert!(
        err_v3.to_string().contains("placement version [4]"),
        "{err_v3}"
    );

    // Full v3 cluster with a non-data manager node `m` and data nodes `a`, `b`, `c`.
    let mut state = cluster_v3(&[("a", true), ("b", true), ("c", true), ("m", false)]);
    let split_uuid = index(91);
    state = step(
        &state,
        ClusterStateDelta::CreateSplitIndex {
            uuid: split_uuid,
            name: "split".to_owned(),
            settings: IndexSettings::new(2, 0),
            mapping: IndexMapping::default(),
            primary_terms: Vec::new(),
        },
    );
    let meta = state.index_by_uuid(&split_uuid).expect("split");
    let u0_primary = meta
        .unit_allocation(0)
        .expect("u0")
        .primary
        .clone()
        .expect("p0");
    let u1_primary = meta
        .unit_allocation(1)
        .expect("u1")
        .primary
        .clone()
        .expect("p1");
    let u1_term_before = meta.unit_allocation(1).expect("u1").primary_term;

    // Active primary refuses both stale and empty primary allocation.
    for empty in [false, true] {
        let err = state
            .apply_delta_pure(ClusterStateDelta::AllocatePrimary {
                index_uuid: split_uuid,
                shard: 1,
                node_id: u1_primary.clone(),
                empty,
                accept_data_loss: true,
                defer_replicas: false,
            })
            .expect_err("active primary must refuse");
        assert!(
            err.to_string()
                .contains("primary [split][1] is already assigned"),
            "{err}"
        );
    }

    // Take down u1_primary while keeping u0_primary intact (or on another node).
    let target = ["a", "b", "c"]
        .into_iter()
        .map(nid)
        .find(|n| *n != u1_primary)
        .expect("target");
    let third = ["a", "b", "c"]
        .into_iter()
        .map(nid)
        .find(|n| *n != u1_primary && *n != target)
        .expect("third");
    let lost_state = step(
        &state,
        ClusterStateDelta::NodeLeft {
            node_id: u1_primary.clone(),
        },
    );
    // Missing accept_data_loss refuses with exact OpenSearch text and leaves state unchanged.
    for (empty, name, label) in [
        (false, "allocate_stale_primary", "a stale primary"),
        (true, "allocate_empty_primary", "an empty primary"),
    ] {
        let err = lost_state
            .apply_delta_pure(ClusterStateDelta::AllocatePrimary {
                index_uuid: split_uuid,
                shard: 1,
                node_id: target.clone(),
                empty,
                accept_data_loss: false,
                defer_replicas: false,
            })
            .expect_err("must require accept_data_loss");
        assert_eq!(
            err.to_string(),
            format!(
                "illegal_argument_exception (400): [{name}] allocating {label} for [split][1] can result in data loss. Please confirm by setting the accept_data_loss parameter to true"
            )
        );
    }
    // Non-data node and absent node refused.
    assert!(
        lost_state
            .apply_delta_pure(ClusterStateDelta::AllocatePrimary {
                index_uuid: split_uuid,
                shard: 1,
                node_id: nid("m"),
                empty: true,
                accept_data_loss: true,
                defer_replicas: false,
            })
            .expect_err("non-data refused")
            .to_string()
            .contains("allocation can only be done on data nodes, not [m]")
    );
    assert!(
        lost_state
            .apply_delta_pure(ClusterStateDelta::AllocatePrimary {
                index_uuid: split_uuid,
                shard: 1,
                node_id: u1_primary.clone(),
                empty: true,
                accept_data_loss: true,
                defer_replicas: false,
            })
            .expect_err("absent refused")
            .to_string()
            .contains("among the routing nodes")
    );

    // First allocate_empty_primary on `target` raises term, sets history_id and empty_primary.
    let after_empty_1 = step(
        &lost_state,
        ClusterStateDelta::AllocatePrimary {
            index_uuid: split_uuid,
            shard: 1,
            node_id: target.clone(),
            empty: true,
            accept_data_loss: true,
            defer_replicas: false,
        },
    );
    let m1 = after_empty_1.index_by_uuid(&split_uuid).expect("split");
    let a1 = m1.unit_allocation(1).expect("u1");
    assert_eq!(a1.primary.as_ref(), Some(&target));
    assert_eq!(a1.in_sync, vec![target.clone()]);
    assert!(a1.primary_term > u1_term_before);
    assert!(a1.history_id > 0);
    assert!(a1.empty_primary);
    // Sibling unit 0 is untouched if it lived on a surviving node.
    if u0_primary != u1_primary {
        assert_eq!(m1.unit_allocation(0).expect("u0").history_id, 0);
        assert_eq!(
            m1.unit_allocation(0).expect("u0").primary.as_ref(),
            Some(&u0_primary)
        );
    }

    // Old primary returning while `target` is still starting does NOT take over primary.
    let returned_early = step(
        &after_empty_1,
        ClusterStateDelta::NodeJoined {
            node: node_v3(u1_primary.as_str(), true),
        },
    );
    let ar = returned_early
        .index_by_uuid(&split_uuid)
        .expect("split")
        .unit_allocation(1)
        .expect("u1");
    assert_eq!(ar.primary.as_ref(), Some(&target));
    assert_eq!(ar.in_sync, vec![target.clone()]);
    assert_eq!(ar.history_id, a1.history_id);

    // Target leaves before promotion finishes: empty_primary stays true and old node stays out.
    let target_gone = step(
        &returned_early,
        ClusterStateDelta::NodeLeft {
            node_id: target.clone(),
        },
    );
    let ag = target_gone
        .index_by_uuid(&split_uuid)
        .expect("split")
        .unit_allocation(1)
        .expect("u1");
    assert!(ag.primary.is_none());
    assert_eq!(ag.in_sync, vec![target.clone()]);
    assert!(ag.empty_primary);

    // Second forced allocation back-to-back (`allocate_stale_primary` on `third`) bumps term and
    // history_id again and clears empty_primary.
    let after_second = step(
        &target_gone,
        ClusterStateDelta::AllocatePrimary {
            index_uuid: split_uuid,
            shard: 1,
            node_id: third.clone(),
            empty: false,
            accept_data_loss: true,
            defer_replicas: false,
        },
    );
    let a2 = after_second
        .index_by_uuid(&split_uuid)
        .expect("split")
        .unit_allocation(1)
        .expect("u1");
    assert_eq!(a2.primary.as_ref(), Some(&third));
    assert_eq!(a2.in_sync, vec![third.clone()]);
    assert!(a2.primary_term > ag.primary_term);
    assert!(a2.history_id > ag.history_id);
    assert!(!a2.empty_primary);

    // RenewRecoveries clears empty_primary once the primary promotes.
    let promoted = step(
        &after_empty_1,
        ClusterStateDelta::RenewRecoveries {
            index_uuid: split_uuid,
            shard: 1,
            primary_term: a1.primary_term,
        },
    );
    let ap = promoted
        .index_by_uuid(&split_uuid)
        .expect("split")
        .unit_allocation(1)
        .expect("u1");
    assert!(!ap.empty_primary);
    assert_eq!(ap.history_id, a1.history_id);

    // allocate_replica: chained after allocate_empty_primary with defer_replicas, plus refusal on
    // unassigned primary, same_shard, and already-assigned replica.
    let rep_uuid = index(92);
    let mut rep_state = cluster_v3(&[("a", true), ("b", true), ("c", true)]);
    rep_state = step(
        &rep_state,
        ClusterStateDelta::CreateIndex {
            uuid: rep_uuid,
            name: "rep".to_owned(),
            settings: IndexSettings::new(1, 1),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    let rm = rep_state.index_by_uuid(&rep_uuid).expect("rep");
    let rp = rm.allocation.primary.clone().expect("p");
    let rr = rm
        .allocation
        .wanted
        .iter()
        .find(|n| **n != rp)
        .cloned()
        .expect("r");
    let rc = ["a", "b", "c"]
        .into_iter()
        .map(nid)
        .find(|n| *n != rp && *n != rr)
        .expect("c");

    // All copies already assigned -> refused.
    assert!(
        rep_state
            .apply_delta_pure(ClusterStateDelta::AllocateReplica {
                index_uuid: rep_uuid,
                shard: 0,
                node_id: rc.clone(),
            })
            .expect_err("all assigned")
            .to_string()
            .contains("all copies of [rep][0] are already assigned")
    );

    // Replica node leaves -> allocate_replica puts missing replica on `rc`.
    let rep_lost = step(
        &rep_state,
        ClusterStateDelta::NodeLeft {
            node_id: rr.clone(),
        },
    );
    // Same-shard refused.
    assert!(
        rep_lost
            .apply_delta_pure(ClusterStateDelta::AllocateReplica {
                index_uuid: rep_uuid,
                shard: 0,
                node_id: rp.clone(),
            })
            .expect_err("same shard")
            .to_string()
            .contains("already exists")
    );
    let rep_fixed = step(
        &rep_lost,
        ClusterStateDelta::AllocateReplica {
            index_uuid: rep_uuid,
            shard: 0,
            node_id: rc.clone(),
        },
    );
    let rfa = &rep_fixed.index_by_uuid(&rep_uuid).expect("rep").allocation;
    assert_eq!(rfa.recovering, vec![rc.clone()]);
    assert!(rfa.wanted.contains(&rc));

    // Primary also leaves -> allocate_replica refused while primary is unassigned, then
    // allocate_empty_primary (defer_replicas=true) + allocate_replica succeeds in order.
    let all_gone = step(
        &rep_lost,
        ClusterStateDelta::NodeLeft {
            node_id: rp.clone(),
        },
    );
    assert!(
        all_gone
            .apply_delta_pure(ClusterStateDelta::AllocateReplica {
                index_uuid: rep_uuid,
                shard: 0,
                node_id: rc.clone(),
            })
            .expect_err("primary unassigned")
            .to_string()
            .contains("primary shard is still unassigned")
    );
    // Simulate a second node `b2` present so primary and replica can both be allocated.
    let mut two_live = step(
        &all_gone,
        ClusterStateDelta::NodeJoined {
            node: node_v3("d", true),
        },
    );
    two_live = step(
        &two_live,
        ClusterStateDelta::AllocatePrimary {
            index_uuid: rep_uuid,
            shard: 0,
            node_id: rc.clone(),
            empty: true,
            accept_data_loss: true,
            defer_replicas: true,
        },
    );
    assert!(
        two_live
            .index_by_uuid(&rep_uuid)
            .expect("rep")
            .allocation
            .recovering
            .is_empty()
    );
    let chained = step(
        &two_live,
        ClusterStateDelta::AllocateReplica {
            index_uuid: rep_uuid,
            shard: 0,
            node_id: nid("d"),
        },
    );
    assert_eq!(
        chained
            .index_by_uuid(&rep_uuid)
            .expect("rep")
            .allocation
            .recovering,
        vec![nid("d")]
    );
}

#[test]
fn allocate_stale_primary_refuses_never_active_shard() {
    let mut state = cluster_v3(&[("a", true), ("b", true)]);
    let uuid = index(93);
    // Block primary allocation so the shard stays unassigned with empty in_sync.
    state = step(
        &state,
        ClusterStateDelta::PutCustom {
            kind: "cluster_settings".to_owned(),
            id: "persistent".to_owned(),
            value: r#"{"cluster.routing.allocation.enable":"none"}"#.to_owned(),
        },
    );
    state = step(
        &state,
        ClusterStateDelta::CreateIndex {
            uuid,
            name: "never".to_owned(),
            settings: IndexSettings::new(1, 0),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    let err = state
        .apply_delta_pure(ClusterStateDelta::AllocatePrimary {
            index_uuid: uuid,
            shard: 0,
            node_id: nid("a"),
            empty: false,
            accept_data_loss: true,
            defer_replicas: false,
        })
        .expect_err("never active must refuse stale primary");
    assert!(
        err.to_string()
            .contains("while no such shard has ever been active"),
        "{err}"
    );
}

#[test]
fn reroute_batch_is_atomic_single_version_and_gated_on_v4() {
    let mut state = cluster_v3(&[
        ("m", false),
        ("a", true),
        ("b", true),
        ("c", true),
        ("d", true),
    ]);
    let uuid = IndexUuid::from_bytes([0x91; 16]);
    state = state
        .apply_delta_pure(ClusterStateDelta::CreateSplitIndex {
            uuid,
            name: "batch".to_owned(),
            settings: IndexSettings::new(2, 1),
            mapping: Default::default(),
            primary_terms: Vec::new(),
        })
        .expect("create")
        .next_state;
    let u0 = state.indices[&uuid].unit_allocation(0).expect("u0");
    let u0_primary = u0.primary.clone().expect("primary");
    let u0_replica = u0.recovering.first().cloned().expect("recovering replica");
    let u0_term = u0.primary_term;
    let u0_rec_id = u0.recovery_ids.get(&u0_replica).copied();
    state = state
        .apply_delta_pure(ClusterStateDelta::CopyStarted {
            index_uuid: uuid,
            shard: 0,
            node_id: u0_replica.clone(),
            primary_term: u0_term,
            recovery_id: u0_rec_id,
        })
        .expect("replica recovered")
        .next_state;
    let mut spares = ["a", "b", "c", "d"]
        .into_iter()
        .map(nid)
        .filter(|n| *n != u0_primary && *n != u0_replica);
    let spare = spares.next().expect("spare");
    let spare_replica = spares.next().expect("spare replica");

    state = state
        .apply_delta_pure(ClusterStateDelta::NodeLeft {
            node_id: u0_primary,
        })
        .expect("primary left")
        .next_state;
    state = state
        .apply_delta_pure(ClusterStateDelta::NodeLeft {
            node_id: u0_replica,
        })
        .expect("replica left")
        .next_state;
    let v_before = state.state_version;

    // Second command fails (same node as primary): whole batch fails with no state change.
    let bad = ClusterStateDelta::RerouteBatch {
        commands: vec![
            ClusterStateDelta::AllocatePrimary {
                index_uuid: uuid,
                shard: 0,
                node_id: spare.clone(),
                empty: true,
                accept_data_loss: true,
                defer_replicas: true,
            },
            ClusterStateDelta::AllocateReplica {
                index_uuid: uuid,
                shard: 0,
                node_id: spare.clone(),
            },
        ],
    };
    assert!(state.apply_delta_pure(bad).is_err());
    assert_eq!(state.state_version, v_before);
    assert!(
        state.indices[&uuid]
            .unit_allocation(0)
            .expect("u0")
            .primary
            .is_none()
    );

    // Non-reroute delta inside batch is rejected.
    let non_reroute = ClusterStateDelta::RerouteBatch {
        commands: vec![ClusterStateDelta::DeleteIndex { index_uuid: uuid }],
    };
    assert!(state.apply_delta_pure(non_reroute).is_err());

    // Valid batch bumps state_version by exactly 1.
    let good = ClusterStateDelta::RerouteBatch {
        commands: vec![
            ClusterStateDelta::AllocatePrimary {
                index_uuid: uuid,
                shard: 0,
                node_id: spare.clone(),
                empty: true,
                accept_data_loss: true,
                defer_replicas: true,
            },
            ClusterStateDelta::AllocateReplica {
                index_uuid: uuid,
                shard: 0,
                node_id: spare_replica.clone(),
            },
        ],
    };
    let applied = state.apply_delta_pure(good).expect("batch ok");
    assert_eq!(applied.next_state.state_version, v_before + 1);
    let after_u0 = applied.next_state.indices[&uuid]
        .unit_allocation(0)
        .expect("u0");
    assert_eq!(after_u0.primary.as_ref(), Some(&spare));
    assert_eq!(after_u0.recovering, vec![spare_replica]);
}

#[test]
fn resize_owner_tracks_lifecycle_and_guards_removal_at_apply() {
    use crate::metadata::cluster::{
        RESIZE_OWNER_CUSTOM_KIND, RESIZE_OWNER_PLACEMENT_VERSION, ResizeOwner,
    };

    let mut state = empty();
    let na = node_v("a", true, RESIZE_OWNER_PLACEMENT_VERSION);
    let nb = node_v("b", true, RESIZE_OWNER_PLACEMENT_VERSION);
    state = state
        .apply_delta_pure(ClusterStateDelta::NodeJoined { node: na })
        .expect("join a")
        .next_state;
    state = state
        .apply_delta_pure(ClusterStateDelta::NodeJoined { node: nb })
        .expect("join b")
        .next_state;
    state = state
        .apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
            version: PLACEMENT_VERSION,
            nodes: vec![nid("a"), nid("b")],
        })
        .expect("raise v1")
        .next_state;
    state = state
        .apply_delta_pure(ClusterStateDelta::NodeJoined {
            node: node_v("a", true, RESIZE_OWNER_PLACEMENT_VERSION),
        })
        .expect("rejoin a v5")
        .next_state;
    let mut nb_rejoin = node_v("b", true, RESIZE_OWNER_PLACEMENT_VERSION);
    nb_rejoin.process_id = "b-1".to_owned();
    state = state
        .apply_delta_pure(ClusterStateDelta::NodeJoined { node: nb_rejoin })
        .expect("rejoin b v5")
        .next_state;
    state = state
        .apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
            version: HISTORY_PLACEMENT_VERSION,
            nodes: vec![nid("a"), nid("b")],
        })
        .expect("raise v4")
        .next_state;

    // Create source and resize target settings.
    let src_uuid = IndexUuid::from_bytes([10; 16]);
    let tgt_uuid = IndexUuid::from_bytes([11; 16]);
    state = state
        .apply_delta_pure(ClusterStateDelta::CreateIndex {
            uuid: src_uuid,
            name: "src".to_owned(),
            settings: IndexSettings::new(1, 0),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        })
        .expect("create src")
        .next_state;
    let mut tgt_settings = IndexSettings::new(1, 0);
    tgt_settings
        .extra
        .insert("__quorix_resize_in_progress".to_owned(), "true".to_owned());
    tgt_settings
        .extra
        .insert("index.blocks.write".to_owned(), "true".to_owned());
    tgt_settings
        .extra
        .insert("index.blocks.read".to_owned(), "true".to_owned());
    let owner = ResizeOwner {
        target_uuid: tgt_uuid,
        source_uuid: src_uuid,
        owner_node_id: nid("b"),
        owner_process_id: "b-1".to_owned(),
        started_at_ms: 1234,
    };

    // Before placement version 5 is raised, CreateResizeTarget is refused.
    assert!(
        state
            .apply_delta_pure(ClusterStateDelta::CreateResizeTarget {
                uuid: tgt_uuid,
                name: "tgt".to_owned(),
                settings: tgt_settings.clone(),
                mapping: IndexMapping::default(),
                split: false,
                owner: owner.clone(),
            })
            .is_err()
    );

    // Raise to placement version 5; from then on a 1.1.1 (v4) node cannot join.
    state = state
        .apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
            version: RESIZE_OWNER_PLACEMENT_VERSION,
            nodes: vec![nid("a"), nid("b")],
        })
        .expect("raise v5")
        .next_state;
    let old_join_err = state
        .apply_delta_pure(ClusterStateDelta::NodeJoined {
            node: node_v("old111join", true, HISTORY_PLACEMENT_VERSION),
        })
        .expect_err("1.1.1 node must be refused once placement version is 5");
    assert!(
        old_join_err.to_string().contains("placement version"),
        "expected placement version message: {old_join_err}"
    );
    state = state
        .apply_delta_pure(ClusterStateDelta::CreateResizeTarget {
            uuid: tgt_uuid,
            name: "tgt".to_owned(),
            settings: tgt_settings.clone(),
            mapping: IndexMapping::default(),
            split: false,
            owner: owner.clone(),
        })
        .expect("create target")
        .next_state;
    assert!(
        state
            .custom_value(RESIZE_OWNER_CUSTOM_KIND, &tgt_uuid.to_hyphenated_string())
            .is_some()
    );

    // Direct PutCustom / DeleteCustom for resize_owner must be rejected.
    assert!(
        state
            .apply_delta_pure(ClusterStateDelta::PutCustom {
                kind: RESIZE_OWNER_CUSTOM_KIND.to_owned(),
                id: tgt_uuid.to_hyphenated_string(),
                value: "{}".to_owned(),
            })
            .is_err()
    );
    assert!(
        state
            .apply_delta_pure(ClusterStateDelta::DeleteCustom {
                kind: RESIZE_OWNER_CUSTOM_KIND.to_owned(),
                id: tgt_uuid.to_hyphenated_string(),
            })
            .is_err()
    );

    // While owner node `b` with process `b-1` is alive, orphan sweep (require_owner_absent=true)
    // is refused, while owner self-cleanup (require_owner_absent=false) succeeds conditionally.
    let remove_orphan = ClusterStateDelta::RemoveResizeTarget {
        target_uuid: tgt_uuid,
        owner_node_id: nid("b"),
        owner_process_id: "b-1".to_owned(),
        require_owner_absent: true,
    };
    let remove_self = ClusterStateDelta::RemoveResizeTarget {
        target_uuid: tgt_uuid,
        owner_node_id: nid("b"),
        owner_process_id: "b-1".to_owned(),
        require_owner_absent: false,
    };
    assert!(state.apply_delta_pure(remove_orphan.clone()).is_err());
    let self_removed = state
        .apply_delta_pure(remove_self.clone())
        .expect("owner self-cleanup removes unfinished target")
        .next_state;
    assert!(!self_removed.indices.contains_key(&tgt_uuid));
    assert!(
        self_removed
            .custom_value(RESIZE_OWNER_CUSTOM_KIND, &tgt_uuid.to_hyphenated_string())
            .is_none()
    );

    // Race: operation finishes first -> both orphan and self-cleanup removals are refused.
    let finish_update = IndexSettingsUpdate::default()
        .remove_extra("__quorix_resize_in_progress")
        .remove_extra("index.blocks.write");
    let finished = state
        .apply_delta_pure(ClusterStateDelta::FinishResize {
            target_uuid: tgt_uuid,
            update: finish_update,
        })
        .expect("finish")
        .next_state;
    assert!(
        finished
            .custom_value(RESIZE_OWNER_CUSTOM_KIND, &tgt_uuid.to_hyphenated_string())
            .is_none()
    );
    assert!(finished.apply_delta_pure(remove_orphan.clone()).is_err());
    assert!(finished.apply_delta_pure(remove_self).is_err());
    assert!(finished.indices.contains_key(&tgt_uuid));

    // Owner returns with the same process id -> removal is refused.
    let mut b_same = node_v("b", true, RESIZE_OWNER_PLACEMENT_VERSION);
    b_same.process_id = "b-1".to_owned();
    let returned_same = state
        .apply_delta_pure(ClusterStateDelta::NodeLeft { node_id: nid("b") })
        .expect("leave b")
        .next_state
        .apply_delta_pure(ClusterStateDelta::NodeJoined { node: b_same })
        .expect("rejoin b-1")
        .next_state;
    assert!(
        returned_same
            .apply_delta_pure(remove_orphan.clone())
            .is_err(),
        "owner returning with same process_id must keep target"
    );

    // Owner restarted with a new process id -> removal deletes the orphan and clears owner.
    let mut b_restarted = node_v("b", true, RESIZE_OWNER_PLACEMENT_VERSION);
    b_restarted.process_id = "b-2".to_owned();
    let after_restart = state
        .apply_delta_pure(ClusterStateDelta::NodeJoined { node: b_restarted })
        .expect("rejoin b-2")
        .next_state;
    let removed = after_restart
        .apply_delta_pure(remove_orphan.clone())
        .expect("remove orphan after restart")
        .next_state;
    assert!(!removed.indices.contains_key(&tgt_uuid));
    assert!(
        removed
            .custom_value(RESIZE_OWNER_CUSTOM_KIND, &tgt_uuid.to_hyphenated_string())
            .is_none()
    );
    // Repeating removal is refused.
    assert!(removed.apply_delta_pure(remove_orphan.clone()).is_err());

    // Legacy target with only marker and no owner entry is never removed.
    let legacy_uuid = IndexUuid::from_bytes([12; 16]);
    let legacy_state = state
        .apply_delta_pure(ClusterStateDelta::CreateIndex {
            uuid: legacy_uuid,
            name: "legacy".to_owned(),
            settings: tgt_settings,
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        })
        .expect("create legacy")
        .next_state;
    assert!(
        legacy_state
            .apply_delta_pure(ClusterStateDelta::RemoveResizeTarget {
                target_uuid: legacy_uuid,
                owner_node_id: nid("b"),
                owner_process_id: "b-1".to_owned(),
                require_owner_absent: true,
            })
            .is_err()
    );

    // Owner left -> removal succeeds.
    let after_left = state
        .apply_delta_pure(ClusterStateDelta::NodeLeft { node_id: nid("b") })
        .expect("leave b")
        .next_state;
    let removed_left = after_left
        .apply_delta_pure(remove_orphan)
        .expect("remove after leave")
        .next_state;
    assert!(!removed_left.indices.contains_key(&tgt_uuid));

    // Absent 1.1.1 (v4) Raft member blocks raising placement version to 5.
    let pre_v5 = empty()
        .apply_delta_pure(ClusterStateDelta::NodeJoined {
            node: node_v("a", true, RESIZE_OWNER_PLACEMENT_VERSION),
        })
        .expect("join a")
        .next_state
        .apply_delta_pure(ClusterStateDelta::NodeJoined {
            node: node_v("old111", true, HISTORY_PLACEMENT_VERSION),
        })
        .expect("join old")
        .next_state
        .apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
            version: PLACEMENT_VERSION,
            nodes: vec![nid("a"), nid("old111")],
        })
        .expect("raise v1")
        .next_state
        .apply_delta_pure(ClusterStateDelta::NodeJoined {
            node: node_v("a", true, RESIZE_OWNER_PLACEMENT_VERSION),
        })
        .expect("rejoin a v5")
        .next_state
        .apply_delta_pure(ClusterStateDelta::NodeJoined {
            node: node_v("old111", true, HISTORY_PLACEMENT_VERSION),
        })
        .expect("rejoin old v4")
        .next_state
        .apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
            version: HISTORY_PLACEMENT_VERSION,
            nodes: vec![nid("a"), nid("old111")],
        })
        .expect("raise v4")
        .next_state
        .apply_delta_pure(ClusterStateDelta::NodeLeft {
            node_id: nid("old111"),
        })
        .expect("old111 absent")
        .next_state;
    assert!(
        pre_v5
            .apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
                version: RESIZE_OWNER_PLACEMENT_VERSION,
                nodes: vec![nid("a"), nid("old111")],
            })
            .is_err(),
        "raise to v5 must be refused while an absent Raft member still reports v4"
    );
}

#[test]
fn resize_owner_blocks_settings_edits_and_cleans_up_on_alias_remove_and_guards_removal() {
    use crate::metadata::cluster::{
        RESIZE_OWNER_CUSTOM_KIND, RESIZE_OWNER_PLACEMENT_VERSION, ResizeOwner,
    };
    use crate::metadata::templates::AliasAction;

    let mut state = empty();
    let na = node_v("a", true, RESIZE_OWNER_PLACEMENT_VERSION);
    let nb = node_v("b", true, RESIZE_OWNER_PLACEMENT_VERSION);
    state = state
        .apply_delta_pure(ClusterStateDelta::NodeJoined { node: na })
        .expect("join a")
        .next_state;
    state = state
        .apply_delta_pure(ClusterStateDelta::NodeJoined { node: nb })
        .expect("join b")
        .next_state;
    let src_uuid = IndexUuid::from_bytes([20; 16]);
    let tgt_uuid = IndexUuid::from_bytes([21; 16]);
    state = state
        .apply_delta_pure(ClusterStateDelta::CreateIndex {
            uuid: src_uuid,
            name: "src2".to_owned(),
            settings: IndexSettings::new(1, 0),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        })
        .expect("create src2")
        .next_state;
    let mut tgt_settings = IndexSettings::new(1, 0);
    tgt_settings
        .extra
        .insert("__quorix_resize_in_progress".to_owned(), "true".to_owned());
    tgt_settings
        .extra
        .insert("index.blocks.write".to_owned(), "true".to_owned());
    tgt_settings
        .extra
        .insert("index.blocks.read".to_owned(), "true".to_owned());
    let owner = ResizeOwner {
        target_uuid: tgt_uuid,
        source_uuid: src_uuid,
        owner_node_id: nid("b"),
        owner_process_id: "b-1".to_owned(),
        started_at_ms: 1,
    };
    state = state
        .apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
            version: PLACEMENT_VERSION,
            nodes: vec![nid("a"), nid("b")],
        })
        .expect("raise v1")
        .next_state;
    state = state
        .apply_delta_pure(ClusterStateDelta::NodeJoined {
            node: node_v("a", true, RESIZE_OWNER_PLACEMENT_VERSION),
        })
        .expect("rejoin a v5")
        .next_state;
    let mut nb_rejoin = node_v("b", true, RESIZE_OWNER_PLACEMENT_VERSION);
    nb_rejoin.process_id = "b-1".to_owned();
    state = state
        .apply_delta_pure(ClusterStateDelta::NodeJoined { node: nb_rejoin })
        .expect("rejoin b v5")
        .next_state;
    state = state
        .apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
            version: RESIZE_OWNER_PLACEMENT_VERSION,
            nodes: vec![nid("a"), nid("b")],
        })
        .expect("raise v5")
        .next_state;
    state = state
        .apply_delta_pure(ClusterStateDelta::CreateResizeTarget {
            uuid: tgt_uuid,
            name: "tgt2".to_owned(),
            settings: tgt_settings,
            mapping: IndexMapping::default(),
            split: false,
            owner,
        })
        .expect("create tgt2")
        .next_state;

    // Blocker 3: UpdateSettings must refuse clearing resize blocks/marker while owned.
    for key in [
        "index.blocks.write",
        "index.blocks.read",
        "__quorix_resize_in_progress",
    ] {
        assert!(
            state
                .apply_delta_pure(ClusterStateDelta::UpdateSettings {
                    index_uuid: tgt_uuid,
                    update: IndexSettingsUpdate::default().remove_extra(key),
                })
                .is_err(),
            "UpdateSettings must refuse removing {key} while owned"
        );
    }

    // Should 7: AliasAction::RemoveIndex removes the target AND clears its owner entry.
    let after_alias_rm = state
        .apply_delta_pure(ClusterStateDelta::UpdateAliases {
            actions: vec![AliasAction::RemoveIndex {
                index: "tgt2".to_owned(),
            }],
        })
        .expect("alias remove index")
        .next_state;
    assert!(!after_alias_rm.indices.contains_key(&tgt_uuid));
    assert!(
        after_alias_rm
            .custom_value(RESIZE_OWNER_CUSTOM_KIND, &tgt_uuid.to_hyphenated_string())
            .is_none(),
        "AliasAction::RemoveIndex must clear resize_owner"
    );

    // Should 5: FinishResize refuses if source index disappeared.
    let no_src = state
        .apply_delta_pure(ClusterStateDelta::DeleteIndex {
            index_uuid: src_uuid,
        })
        .expect("delete src2")
        .next_state;
    assert!(
        no_src
            .apply_delta_pure(ClusterStateDelta::FinishResize {
                target_uuid: tgt_uuid,
                update: IndexSettingsUpdate::default()
                    .remove_extra("__quorix_resize_in_progress")
                    .remove_extra("index.blocks.write")
                    .remove_extra("index.blocks.read"),
            })
            .is_err(),
        "FinishResize must refuse when source_uuid is gone"
    );

    // Blocker 1: RemoveResizeTarget refuses if marker or blocks are missing.
    let left_state = state
        .apply_delta_pure(ClusterStateDelta::NodeLeft { node_id: nid("b") })
        .expect("leave b")
        .next_state;
    let mut stripped = left_state.clone();
    let mut indices = (*stripped.indices).clone();
    let mut meta = (**indices.get(&tgt_uuid).expect("tgt")).clone();
    meta.settings.extra.remove("index.blocks.read");
    indices.insert(tgt_uuid, std::sync::Arc::new(meta));
    stripped.indices = std::sync::Arc::new(indices);
    assert!(
        stripped
            .apply_delta_pure(ClusterStateDelta::RemoveResizeTarget {
                target_uuid: tgt_uuid,
                owner_node_id: nid("b"),
                owner_process_id: "b-1".to_owned(),
                require_owner_absent: true,
            })
            .is_err(),
        "RemoveResizeTarget must refuse when index.blocks.read is missing"
    );
}

#[test]
fn finish_resize_without_owner_entry_refuses_and_changes_nothing() {
    let mut state = empty();
    let uuid = IndexUuid::from_bytes([30; 16]);
    let mut settings = IndexSettings::new(1, 0);
    settings
        .extra
        .insert("index.blocks.write".to_owned(), "true".to_owned());
    state = state
        .apply_delta_pure(ClusterStateDelta::CreateIndex {
            uuid,
            name: "done_idx".to_owned(),
            settings,
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        })
        .expect("create index")
        .next_state;

    let finish = ClusterStateDelta::FinishResize {
        target_uuid: uuid,
        update: IndexSettingsUpdate::default().remove_extra("index.blocks.write"),
    };
    assert!(
        !finish.is_repeat_safe(),
        "FinishResize must not be repeat-safe"
    );
    let err = state
        .apply_delta_pure(finish)
        .expect_err("FinishResize without owner entry must refuse");
    assert!(
        err.to_string().contains("already ended"),
        "expected 'already ended', got: {err}"
    );
    assert_eq!(
        state.indices[&uuid]
            .settings
            .extra
            .get("index.blocks.write")
            .map(String::as_str),
        Some("true"),
        "user write block must stay untouched"
    );
}

#[test]
fn create_resize_target_refuses_when_owner_presence_is_not_applied() {
    use crate::metadata::cluster::{RESIZE_OWNER_PLACEMENT_VERSION, ResizeOwner};

    let mut state = empty();
    state = state
        .apply_delta_pure(ClusterStateDelta::NodeJoined {
            node: node_v("a", true, RESIZE_OWNER_PLACEMENT_VERSION),
        })
        .expect("join a")
        .next_state
        .apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
            version: PLACEMENT_VERSION,
            nodes: vec![nid("a")],
        })
        .expect("raise v1")
        .next_state;
    let mut a_v5 = node_v("a", true, RESIZE_OWNER_PLACEMENT_VERSION);
    a_v5.process_id = "a-1".to_owned();
    state = state
        .apply_delta_pure(ClusterStateDelta::NodeJoined { node: a_v5 })
        .expect("rejoin a-1")
        .next_state
        .apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
            version: RESIZE_OWNER_PLACEMENT_VERSION,
            nodes: vec![nid("a")],
        })
        .expect("raise v5")
        .next_state;

    let src_uuid = IndexUuid::from_bytes([40; 16]);
    let tgt_uuid = IndexUuid::from_bytes([41; 16]);
    state = state
        .apply_delta_pure(ClusterStateDelta::CreateIndex {
            uuid: src_uuid,
            name: "src_p".to_owned(),
            settings: IndexSettings::new(1, 0),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        })
        .expect("create src")
        .next_state;
    let mut tgt_settings = IndexSettings::new(1, 0);
    tgt_settings
        .extra
        .insert("__quorix_resize_in_progress".to_owned(), "true".to_owned());
    tgt_settings
        .extra
        .insert("index.blocks.write".to_owned(), "true".to_owned());
    tgt_settings
        .extra
        .insert("index.blocks.read".to_owned(), "true".to_owned());

    // Wrong process id must be refused with ServiceUnavailable (retryable).
    let wrong_pid = ClusterStateDelta::CreateResizeTarget {
        uuid: tgt_uuid,
        name: "tgt_p1".to_owned(),
        settings: tgt_settings.clone(),
        mapping: IndexMapping::default(),
        split: false,
        owner: ResizeOwner {
            target_uuid: tgt_uuid,
            source_uuid: src_uuid,
            owner_node_id: nid("a"),
            owner_process_id: "a-2".to_owned(),
            started_at_ms: 1,
        },
    };
    let err = state
        .apply_delta_pure(wrong_pid)
        .expect_err("wrong owner process_id must be refused");
    assert_eq!(err.status_code(), 503, "expected retryable 503, got: {err}");

    // Absent owner node must be refused with ServiceUnavailable.
    let absent_state = state
        .apply_delta_pure(ClusterStateDelta::NodeLeft { node_id: nid("a") })
        .expect("leave a")
        .next_state;
    let absent_owner = ClusterStateDelta::CreateResizeTarget {
        uuid: tgt_uuid,
        name: "tgt_p2".to_owned(),
        settings: tgt_settings,
        mapping: IndexMapping::default(),
        split: false,
        owner: ResizeOwner {
            target_uuid: tgt_uuid,
            source_uuid: src_uuid,
            owner_node_id: nid("a"),
            owner_process_id: "a-1".to_owned(),
            started_at_ms: 1,
        },
    };
    let err = absent_state
        .apply_delta_pure(absent_owner)
        .expect_err("absent owner node must be refused");
    assert_eq!(err.status_code(), 503, "expected retryable 503, got: {err}");
}

#[test]
fn step_aside_primary_switches_to_explicit_successor_in_one_transition() {
    let mut state = join(&empty(), "a");
    state = join(&state, "b");
    state = join(&state, "c");
    state = create(&state, 91, 2);
    state = started(&state, 91, "b");
    state = started(&state, 91, "c");
    let uuid = IndexUuid::from_bytes([91; 16]);
    let step_delta = |successor: &str, term: u64| ClusterStateDelta::StepAsidePrimary {
        index_uuid: uuid,
        shard: 0,
        node_id: nid("a"),
        successor: nid(successor),
        primary_term: term,
    };

    // Refused below STEP_ASIDE_PLACEMENT_VERSION (6).
    let mut v5 = state.clone();
    v5.placement_version = RESIZE_OWNER_PLACEMENT_VERSION;
    assert!(matches!(
        v5.apply_delta_pure(step_delta("c", 1)),
        Err(QuorixError::IllegalArgument { .. })
    ));

    // At v6, switches directly to the explicit successor `c` in one transition with term + 1
    // and moves `a` into `recovering` while leaving `b` in sync.
    state.placement_version = STEP_ASIDE_PLACEMENT_VERSION;
    assert!(matches!(
        state.apply_delta_pure(step_delta("a", 1)),
        Err(QuorixError::IllegalArgument { .. })
    ));
    assert!(matches!(
        state.apply_delta_pure(step_delta("c", 99)),
        Err(QuorixError::VersionConflict { .. })
    ));

    let next = step(&state, step_delta("c", 1));
    assert_eq!(
        alloc(&next, 91),
        (2, Some("c".into()), strs(&["b", "c"]), strs(&["a"]))
    );
}

/// Deterministic xorshift64 PRNG for property tests (fixed seed, no external crate).
fn next_rng(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Builds a settled split index with explicit per-unit `(primary, replicas)` node placements.
fn insert_settled_split_index(
    state: &mut ClusterState,
    id: u8,
    name: &str,
    units: &[(&str, &[&str])],
) -> IndexUuid {
    let uuid = IndexUuid::from_bytes([id; 16]);
    let shards = u32::try_from(units.len()).expect("units len");
    let replicas = u32::try_from(units[0].1.len()).expect("replicas len");
    let settings = IndexSettings::new(shards, replicas);
    let mut allocs = Vec::with_capacity(units.len());
    for (primary, reps) in units {
        let mut nodes = Vec::with_capacity(1 + reps.len());
        nodes.push(nid(primary));
        for r in *reps {
            nodes.push(nid(r));
        }
        allocs.push(IndexAllocation {
            primary_term: 1,
            primary: Some(nid(primary)),
            in_sync: nodes.clone(),
            recovering: Vec::new(),
            wanted: nodes,
            moves: Vec::new(),
            recovery_ids: Default::default(),
            copied_from: Default::default(),
            converting: Vec::new(),
            history_id: 0,
            empty_primary: false,
            history_floor: None,
            history_floor_holder: None,
        });
    }
    let mut iter = allocs.into_iter();
    let allocation = iter.next().expect("unit 0");
    let shard_allocations: Vec<IndexAllocation> = iter.collect();
    let routing = derive_shards_units(uuid, &settings, &allocation, &shard_allocations);
    std::sync::Arc::make_mut(&mut state.indices).insert(
        uuid,
        std::sync::Arc::new(IndexMetadata {
            uuid,
            name: name.to_owned(),
            settings,
            mapping: IndexMapping::default(),
            shards: std::sync::Arc::from(routing.as_slice()),
            allocation,
            shard_allocations,
        }),
    );
    std::sync::Arc::make_mut(&mut state.indices_by_name).insert(name.to_owned(), uuid);
    state.state_version += 1;
    uuid
}

fn per_node_counts_for_index(state: &ClusterState, uuid: IndexUuid, nodes: &[&str]) -> Vec<i64> {
    let meta = &state.indices[&uuid];
    nodes
        .iter()
        .map(|name| {
            let n = nid(name);
            meta.unit_allocations()
                .filter(|(_, a)| a.wanted.contains(&n))
                .count() as i64
        })
        .collect()
}

fn total_node_counts(state: &ClusterState, nodes: &[&str]) -> Vec<i64> {
    nodes
        .iter()
        .map(|name| {
            let n = nid(name);
            state
                .indices
                .values()
                .flat_map(|m| m.unit_allocations())
                .filter(|(_, a)| a.wanted.contains(&n))
                .count() as i64
        })
        .collect()
}

fn finish_all_moves_and_recoveries(mut state: ClusterState) -> ClusterState {
    for _ in 0..64 {
        let mut progressed = false;
        let mut pending_started = Vec::new();
        let mut pending_finished = Vec::new();
        for meta in state.indices.values() {
            for (unit, alloc) in meta.unit_allocations() {
                for node in &alloc.recovering {
                    pending_started.push((
                        meta.uuid,
                        unit,
                        node.clone(),
                        alloc.primary_term,
                        alloc.recovery_ids.get(node).copied(),
                    ));
                }
                for m in &alloc.moves {
                    if alloc.in_sync.contains(&m.to) {
                        pending_finished.push((
                            meta.uuid,
                            unit,
                            alloc.primary_term,
                            m.from.clone(),
                            m.to.clone(),
                        ));
                    }
                }
            }
        }
        for (uuid, shard, node_id, primary_term, recovery_id) in pending_started {
            if let Ok(tr) = state.apply_delta_pure(ClusterStateDelta::CopyStarted {
                index_uuid: uuid,
                shard,
                node_id,
                primary_term,
                recovery_id,
            }) && tr.mutated
            {
                state = tr.next_state;
                progressed = true;
            }
        }
        for (uuid, shard, primary_term, source, target) in pending_finished {
            if let Ok(tr) = state.apply_delta_pure(ClusterStateDelta::MoveFinished {
                index_uuid: uuid,
                shard,
                primary_term,
                source,
                target,
            }) && tr.mutated
            {
                state = tr.next_state;
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    state
}

fn issue_200_cluster_at(version: u32) -> (ClusterState, IndexUuid) {
    let mut state = nodes_up_version(&["a", "b", "c"], version);
    // Hot index `hot` (3 shards, 1 replica = 6 copies) placed 3/2/1 on a/b/c.
    let hot = insert_settled_split_index(
        &mut state,
        1,
        "hot",
        &[("a", &["b"]), ("a", &["b"]), ("a", &["c"])],
    );
    // Fill totals to 9/9/8 on a/b/c (6/7/7 across balanced filler indices).
    let filler_specs: &[&[(&str, &[&str])]] = &[
        &[("a", &[]), ("b", &[]), ("c", &[])], // 1/1/1
        &[("a", &[]), ("b", &[]), ("c", &[])], // 2/2/2
        &[("a", &[]), ("b", &[]), ("c", &[])], // 3/3/3
        &[("a", &[]), ("b", &[]), ("c", &[])], // 4/4/4
        &[("a", &[]), ("b", &[]), ("c", &[])], // 5/5/5
        &[("a", &[]), ("b", &[]), ("c", &[])], // 6/6/6
        &[("b", &[]), ("c", &[])],             // 6/7/7
    ];
    for (i, units) in filler_specs.iter().enumerate() {
        insert_settled_split_index(&mut state, (10 + i) as u8, &format!("fill-{i}"), units);
    }
    assert_eq!(total_node_counts(&state, &["a", "b", "c"]), vec![9, 9, 8]);
    assert_eq!(
        per_node_counts_for_index(&state, hot, &["a", "b", "c"]),
        vec![3, 2, 1]
    );
    (state, hot)
}

fn issue_200_cluster() -> (ClusterState, IndexUuid) {
    issue_200_cluster_at(INDEX_BALANCE_PLACEMENT_VERSION)
}

#[test]
fn issue_200_rebalances_hot_index_from_3_2_1_to_2_2_2_and_stays_stable() {
    let (state, hot) = issue_200_cluster();
    let (after, steps) = state.replanned_counted();
    assert!(steps.rebalance_checks > 0);
    assert_eq!(
        per_node_counts_for_index(&after, hot, &["a", "b", "c"]),
        vec![2, 2, 2]
    );
    assert_eq!(total_node_counts(&after, &["a", "b", "c"]), vec![8, 9, 9]);

    let moves: Vec<_> = after
        .indices
        .values()
        .flat_map(|m| m.unit_allocations())
        .flat_map(|(_, a)| a.moves.iter())
        .collect();
    assert_eq!(moves.len(), 1);
    assert_eq!(moves[0].from, nid("a"));
    assert_eq!(moves[0].to, nid("c"));

    let settled = finish_all_moves_and_recoveries(after);
    let (again, again_steps) = settled.clone().replanned_counted();
    assert_eq!(again_steps.rebalance_checks, 0);
    assert_eq!(again.indices, settled.indices);
}

#[test]
fn balance_settings_take_effect_dynamically_and_prevent_oscillation() {
    let (base, hot) = issue_200_cluster();

    // balance.index = 0.0: diff = 1.0 * (9 - 8) + 0.0 * (3 - 1) = 1.0 <= 1.0 -> no move.
    let shard_only = put_settings(
        &base,
        r#"{"cluster.routing.allocation.balance.shard":"1.0","cluster.routing.allocation.balance.index":"0.0"}"#,
    );
    assert_eq!(
        per_node_counts_for_index(&shard_only, hot, &["a", "b", "c"]),
        vec![3, 2, 1]
    );

    // balance.threshold = 2.0: diff = 0.45 * 1 + 0.55 * 2 = 1.55 <= 2.0 -> no move.
    let high_threshold = put_settings(
        &shard_only,
        r#"{"cluster.routing.allocation.balance.shard":"0.45","cluster.routing.allocation.balance.index":"0.55","cluster.routing.allocation.balance.threshold":"2.0"}"#,
    );
    assert_eq!(
        per_node_counts_for_index(&high_threshold, hot, &["a", "b", "c"]),
        vec![3, 2, 1]
    );

    // Lowering balance.threshold dynamically to 1.0 immediately rebalances hot index to 2/2/2.
    let default_threshold = put_settings(
        &high_threshold,
        r#"{"cluster.routing.allocation.balance.threshold":"1.0"}"#,
    );
    assert_eq!(
        per_node_counts_for_index(&default_threshold, hot, &["a", "b", "c"]),
        vec![2, 2, 2]
    );

    // balance.shard = 0.0, balance.index = 1.0: diff = 1.0 * (3 - 1) = 2.0 > 1.0 -> moves.
    let index_only = put_settings(
        &base,
        r#"{"cluster.routing.allocation.balance.shard":"0.0","cluster.routing.allocation.balance.index":"1.0"}"#,
    );
    assert_eq!(
        per_node_counts_for_index(&index_only, hot, &["a", "b", "c"]),
        vec![2, 2, 2]
    );

    // threshold < 1.0 must not oscillate on an index with 2/1 copies on equal totals.
    let mut two_node = nodes_up_v6(&["a", "b"]);
    let odd = insert_settled_split_index(
        &mut two_node,
        20,
        "odd",
        &[("a", &[]), ("a", &[]), ("b", &[])],
    );
    let low_t = put_settings(
        &two_node,
        r#"{"cluster.routing.allocation.balance.threshold":"0.2"}"#,
    );
    assert_eq!(
        per_node_counts_for_index(&low_t, odd, &["a", "b"]),
        vec![2, 1]
    );
    let (again, steps) = low_t.clone().replanned_counted();
    assert_eq!(steps.rebalance_checks, 0);
    assert_eq!(again.indices, low_t.indices);

    // Upgrade from a 1.2.1-skewed cluster respects cluster_concurrent_rebalance.
    let mut multi_skew = nodes_up_v6(&["a", "b", "c"]);
    for i in 0..4u8 {
        insert_settled_split_index(
            &mut multi_skew,
            30 + i,
            &format!("skew-{i}"),
            &[("a", &["b"]), ("a", &["b"]), ("a", &["c"])],
        );
    }
    let capped = put_settings(
        &multi_skew,
        r#"{"cluster.routing.allocation.cluster_concurrent_rebalance":"1"}"#,
    );
    let active_moves = capped
        .indices
        .values()
        .flat_map(|m| m.unit_allocations())
        .map(|(_, a)| a.moves.len())
        .sum::<usize>();
    assert_eq!(active_moves, 1);
}

#[test]
fn prefer_primary_balances_primaries_without_oscillation() {
    let mut state = nodes_up_v6(&["a", "b", "c"]);
    // Create a split index (3 shards, 1 replica) -> primaries should spread 1/1/1 across a/b/c.
    state = apply(
        &state,
        ClusterStateDelta::CreateSplitIndex {
            uuid: IndexUuid::from_bytes([40; 16]),
            name: "p-idx".to_owned(),
            settings: IndexSettings::new(3, 1),
            mapping: IndexMapping::default(),
            primary_terms: Vec::new(),
        },
    );
    let meta = &state.indices[&IndexUuid::from_bytes([40; 16])];
    let p_counts: Vec<usize> = ["a", "b", "c"]
        .iter()
        .map(|name| {
            meta.unit_allocations()
                .filter(|(_, a)| a.primary.as_ref() == Some(&nid(name)))
                .count()
        })
        .collect();
    assert_eq!(p_counts, vec![1, 1, 1]);

    // Skew primaries onto `a` (`hot-p2`: [a, b], [a, b] on 3 nodes a/b/c).
    let mut p_state = nodes_up_v6(&["a", "b", "c"]);
    let p_uuid =
        insert_settled_split_index(&mut p_state, 44, "hot-p2", &[("a", &["b"]), ("a", &["b"])]);
    let primary_counts = |s: &ClusterState| -> Vec<usize> {
        ["a", "b", "c"]
            .iter()
            .map(|name| {
                s.indices[&p_uuid]
                    .unit_allocations()
                    .filter(|(_, a)| a.primary.as_ref() == Some(&nid(name)))
                    .count()
            })
            .collect()
    };
    // With prefer_primary=false, only the replica moves (b -> c), leaving both primaries on `a`.
    let default_settled = finish_all_moves_and_recoveries(p_state.clone().replanned());
    assert_eq!(
        per_node_counts_for_index(&default_settled, p_uuid, &["a", "b", "c"]),
        vec![2, 1, 1]
    );
    assert_eq!(primary_counts(&default_settled), vec![2, 0, 0]);

    // With prefer_primary=true, a primary also moves (a -> c), balancing primaries to 1/0/1.
    let enabled = put_settings(
        &p_state,
        r#"{"cluster.routing.allocation.balance.prefer_primary":"true"}"#,
    );
    let settled = finish_all_moves_and_recoveries(enabled);
    assert_eq!(
        per_node_counts_for_index(&settled, p_uuid, &["a", "b", "c"]),
        vec![1, 1, 2]
    );
    assert_eq!(primary_counts(&settled), vec![1, 0, 1]);
    let (again, _) = settled.clone().replanned_counted();
    assert_eq!(again.indices, settled.indices);
}

#[test]
#[cfg_attr(miri, ignore = "too slow under Miri")]
fn random_clusters_preserve_balance_filters_and_stability() {
    let all_names = ["n0", "n1", "n2", "n3", "n4", "n5", "n6", "n7", "n8", "n9"];
    let mut rng = 0x5EED_C0DE_1234_5678u64;

    for case in 0..80u32 {
        let num_nodes = (1 + (next_rng(&mut rng) % 10)) as usize;
        let nodes = &all_names[..num_nodes];
        let mut state = nodes_up_v6(nodes);
        state = put_settings(
            &state,
            r#"{"cluster.routing.allocation.cluster_concurrent_rebalance":"100"}"#,
        );

        let use_filters = case % 4 == 0 && num_nodes >= 3;
        if use_filters {
            let mut next_nodes = (*state.nodes).clone();
            for (i, name) in nodes.iter().enumerate() {
                let n = std::sync::Arc::make_mut(next_nodes.get_mut(&nid(name)).expect("node"));
                n.attributes.insert(
                    "tier".to_owned(),
                    if i % 2 == 0 { "hot" } else { "warm" }.to_owned(),
                );
            }
            state.nodes = std::sync::Arc::new(next_nodes);
        }

        let num_indices = 1 + (next_rng(&mut rng) % 8) as usize;
        for idx in 0..num_indices {
            let shards = 1 + (next_rng(&mut rng) % 6) as u32;
            let max_r = (num_nodes - 1).min(3) as u32;
            let replicas = (next_rng(&mut rng) % u64::from(max_r + 1)) as u32;
            let mut settings = IndexSettings::new(shards, replicas);
            if use_filters && idx % 3 == 0 {
                settings.extra.insert(
                    "index.routing.allocation.require.tier".to_owned(),
                    "hot".to_owned(),
                );
                let allowed_nodes = num_nodes.div_ceil(2);
                settings.number_of_replicas = replicas.min((allowed_nodes - 1) as u32);
            }
            let mut uuid_bytes = [0u8; 16];
            uuid_bytes[0] = case as u8;
            uuid_bytes[1] = idx as u8;
            uuid_bytes[15] = 0xAA;
            let uuid = IndexUuid::from_bytes(uuid_bytes);
            let delta = if shards > 1 {
                ClusterStateDelta::CreateSplitIndex {
                    uuid,
                    name: format!("c{case}-i{idx}"),
                    settings,
                    mapping: IndexMapping::default(),
                    primary_terms: Vec::new(),
                }
            } else {
                ClusterStateDelta::CreateIndex {
                    uuid,
                    name: format!("c{case}-i{idx}"),
                    settings,
                    mapping: IndexMapping::default(),
                    shards: Vec::new(),
                    primary_terms: Vec::new(),
                }
            };
            state = apply(&state, delta);
            state = finish_all_moves_and_recoveries(state);
        }

        // Exercise replica updates and re-settle.
        let uuids: Vec<IndexUuid> = state.indices.keys().copied().collect();
        for uuid in &uuids {
            if next_rng(&mut rng).is_multiple_of(3) {
                let cur = state.indices[uuid].settings.number_of_replicas;
                let max_r = (num_nodes - 1).min(3) as u32;
                let target_r = if use_filters
                    && state.indices[uuid]
                        .settings
                        .extra
                        .contains_key("index.routing.allocation.require.tier")
                {
                    ((next_rng(&mut rng) % u64::from(max_r + 1)) as u32)
                        .min((num_nodes.div_ceil(2) - 1) as u32)
                } else {
                    (next_rng(&mut rng) % u64::from(max_r + 1)) as u32
                };
                if target_r != cur {
                    state = apply(
                        &state,
                        ClusterStateDelta::UpdateSettings {
                            index_uuid: *uuid,
                            update: IndexSettingsUpdate {
                                number_of_replicas: Some(target_r),
                                ..IndexSettingsUpdate::default()
                            },
                        },
                    );
                    state = finish_all_moves_and_recoveries(state);
                }
            }
        }

        // Run replanned() to full quiescence (bounded).
        for _ in 0..8 {
            let next = state.clone().replanned();
            let settled = finish_all_moves_and_recoveries(next);
            if settled.indices == state.indices {
                state = settled;
                break;
            }
            state = settled;
        }

        // 1. Stability: a second run moves nothing.
        let (again, steps) = state.clone().replanned_counted();
        assert_eq!(
            again.indices, state.indices,
            "case {case}: second replanned() was not stable"
        );
        if !use_filters {
            assert_eq!(
                steps.rebalance_checks, 0,
                "case {case}: settled equal-node cluster ran rebalance checks"
            );
        }

        // 2. Anti-affinity & filters for every unit of every index.
        for meta in state.indices.values() {
            let require_hot = meta
                .settings
                .extra
                .get("index.routing.allocation.require.tier")
                .is_some_and(|v| v == "hot");
            for (unit, alloc) in meta.unit_allocations() {
                let mut seen = BTreeSet::new();
                for n in &alloc.wanted {
                    assert!(
                        seen.insert(n.clone()),
                        "case {case} idx {} unit {unit}: duplicate copy on {n}",
                        meta.name
                    );
                    if require_hot {
                        assert_eq!(
                            state.nodes[n].attributes.get("tier").map(String::as_str),
                            Some("hot"),
                            "case {case} idx {} unit {unit}: filter violated on {n}",
                            meta.name
                        );
                    }
                }
            }

            // 3. When all nodes are equal and total counts allow it, per-index max - min <= 1.
            if !use_filters && meta.is_split() {
                let counts = per_node_counts_for_index(&state, meta.uuid, nodes);
                let min_c = counts.iter().min().copied().unwrap_or(0);
                let max_c = counts.iter().max().copied().unwrap_or(0);
                let totals = total_node_counts(&state, nodes);
                let total_spread = totals.iter().max().copied().unwrap_or(0)
                    - totals.iter().min().copied().unwrap_or(0);
                assert!(
                    max_c - min_c <= 1 || total_spread > 1,
                    "case {case} idx {}: uneven index counts {counts:?} with totals {totals:?}",
                    meta.name
                );
            }
        }
    }
}

#[test]
fn rolling_upgrade_matches_pre_v6_and_rebalances_after_v6_switch() {
    // At v5 (1.2.1), skewed `hot` (3/2/1 on totals 9/9/8) must not move and balance.* settings
    // must have no effect so v5 and v6 binaries agree byte-for-byte on the same log.
    let (v5_base, hot) = issue_200_cluster_at(RESIZE_OWNER_PLACEMENT_VERSION);
    let (v5_again, v5_steps) = v5_base.clone().replanned_counted();
    assert_eq!(v5_steps.rebalance_checks, 0);
    assert_eq!(
        per_node_counts_for_index(&v5_again, hot, &["a", "b", "c"]),
        vec![3, 2, 1]
    );
    let v5_with_balance = put_settings(
        &v5_base,
        r#"{"cluster.routing.allocation.balance.shard":"0.0","cluster.routing.allocation.balance.index":"1.0","cluster.routing.allocation.balance.threshold":"1.0"}"#,
    );
    let canonical_indices = |s: &ClusterState| -> Vec<u8> {
        let sorted: std::collections::BTreeMap<_, _> =
            s.indices.iter().map(|(k, v)| (*k, v.as_ref())).collect();
        serde_json::to_vec(&sorted).expect("encode indices")
    };
    assert_eq!(
        canonical_indices(&v5_again),
        canonical_indices(&v5_with_balance),
        "v5 placement must ignore balance.* settings"
    );

    // Same placement log applied while node `c` is still on v5 refuses v6 even when `c` is absent.
    let mut mixed = v5_base.clone();
    for name in ["a", "b"] {
        mixed = step(
            &mixed,
            ClusterStateDelta::NodeJoined {
                node: node_v(name, true, INDEX_BALANCE_PLACEMENT_VERSION),
            },
        );
    }
    assert!(
        mixed
            .apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
                version: INDEX_BALANCE_PLACEMENT_VERSION,
                nodes: mixed.nodes.keys().cloned().collect(),
            })
            .is_err(),
        "v6 must be refused while node c still reports v5"
    );
    let mixed_c_left = step(&mixed, ClusterStateDelta::NodeLeft { node_id: nid("c") });
    assert!(
        mixed_c_left
            .apply_delta_pure(ClusterStateDelta::SetPlacementVersion {
                version: INDEX_BALANCE_PLACEMENT_VERSION,
                nodes: mixed_c_left.nodes.keys().cloned().collect(),
            })
            .is_err(),
        "v6 must be refused while absent node c still reports v5"
    );

    // Rejoining `c` on v6 and committing SetPlacementVersion(6) switches placement on that entry.
    let ready = step(
        &mixed,
        ClusterStateDelta::NodeJoined {
            node: node_v("c", true, INDEX_BALANCE_PLACEMENT_VERSION),
        },
    );
    let switched = step(
        &ready,
        ClusterStateDelta::SetPlacementVersion {
            version: INDEX_BALANCE_PLACEMENT_VERSION,
            nodes: ready.nodes.keys().cloned().collect(),
        },
    );
    assert_eq!(switched.placement_version, INDEX_BALANCE_PLACEMENT_VERSION);
    assert_eq!(
        per_node_counts_for_index(&switched, hot, &["a", "b", "c"]),
        vec![2, 2, 2]
    );

    // With multiple skewed indices (each 3/2/1) and equal total counts (12/12/12), v5 starts
    // zero moves; on the v6 switch entry cluster_concurrent_rebalance=1 caps moves at 1.
    let mut pre_switch = nodes_up_version(&["a", "b", "c"], RESIZE_OWNER_PLACEMENT_VERSION);
    for i in 0..4u8 {
        insert_settled_split_index(
            &mut pre_switch,
            60 + i,
            &format!("old-skew-{i}"),
            &[("a", &["b"]), ("a", &["b"]), ("a", &["c"])],
        );
    }
    for i in 0..4u8 {
        insert_settled_split_index(
            &mut pre_switch,
            70 + i,
            &format!("bal-b-{i}"),
            &[("b", &[])],
        );
        insert_settled_split_index(
            &mut pre_switch,
            80 + i,
            &format!("bal-c1-{i}"),
            &[("c", &[])],
        );
        insert_settled_split_index(
            &mut pre_switch,
            90 + i,
            &format!("bal-c2-{i}"),
            &[("c", &[])],
        );
    }
    assert_eq!(
        total_node_counts(&pre_switch, &["a", "b", "c"]),
        vec![12, 12, 12]
    );
    pre_switch = put_settings(
        &pre_switch,
        r#"{"cluster.routing.allocation.cluster_concurrent_rebalance":"1"}"#,
    );
    let pre_moves: usize = pre_switch
        .indices
        .values()
        .flat_map(|m| m.unit_allocations())
        .map(|(_, a)| a.moves.len())
        .sum();
    assert_eq!(
        pre_moves, 0,
        "v5 must not move skewed indices before switch"
    );
    for name in ["a", "b", "c"] {
        pre_switch = step(
            &pre_switch,
            ClusterStateDelta::NodeJoined {
                node: node_v(name, true, INDEX_BALANCE_PLACEMENT_VERSION),
            },
        );
    }
    let post_switch = step(
        &pre_switch,
        ClusterStateDelta::SetPlacementVersion {
            version: INDEX_BALANCE_PLACEMENT_VERSION,
            nodes: pre_switch.nodes.keys().cloned().collect(),
        },
    );
    let post_moves: usize = post_switch
        .indices
        .values()
        .flat_map(|m| m.unit_allocations())
        .map(|(_, a)| a.moves.len())
        .sum();
    assert_eq!(
        post_moves, 1,
        "switch entry must honor cluster_concurrent_rebalance=1"
    );
}

#[test]
fn raise_history_floor_is_monotonic_and_cleared_only_by_allocate_primary() {
    let mut state = join(&empty(), "a");
    state = join(&state, "b");
    state = create(&state, 92, 1);
    state = started(&state, 92, "b");
    state.placement_version = LATEST_PLACEMENT_VERSION;
    let uuid = IndexUuid::from_bytes([92; 16]);
    let term = state
        .index_by_uuid(&uuid)
        .unwrap()
        .unit_allocation(0)
        .unwrap()
        .primary_term;

    let raised = step(
        &state,
        ClusterStateDelta::RaiseHistoryFloor {
            index_uuid: uuid,
            shard: 0,
            primary_term: term,
            floor: 100,
            holder: nid("b"),
        },
    );
    let a0 = raised
        .index_by_uuid(&uuid)
        .unwrap()
        .unit_allocation(0)
        .unwrap();
    assert_eq!(a0.history_floor, Some(100));
    assert_eq!(a0.history_floor_holder, Some(nid("b")));

    // Lower floor is an idempotent no-op (never lowers).
    let lower = raised
        .apply_delta_pure(ClusterStateDelta::RaiseHistoryFloor {
            index_uuid: uuid,
            shard: 0,
            primary_term: term,
            floor: 90,
            holder: nid("a"),
        })
        .expect("lower floor ignored");
    assert!(!lower.mutated);
    assert_eq!(
        lower
            .next_state
            .index_by_uuid(&uuid)
            .unwrap()
            .unit_allocation(0)
            .unwrap()
            .history_floor,
        Some(100)
    );

    // Cleared only by `allocate_stale_primary` with `accept_data_loss: true` (new history_id).
    let unassigned = step(&raised, ClusterStateDelta::NodeLeft { node_id: nid("b") });
    let forced = step(
        &unassigned,
        ClusterStateDelta::AllocatePrimary {
            index_uuid: uuid,
            shard: 0,
            node_id: nid("a"),
            empty: false,
            accept_data_loss: true,
            defer_replicas: false,
        },
    );
    let f0 = forced
        .index_by_uuid(&uuid)
        .unwrap()
        .unit_allocation(0)
        .unwrap();
    assert_eq!(f0.history_floor, None);
    assert_eq!(f0.history_floor_holder, None);
    assert!(f0.history_id > a0.history_id);
}

#[test]
fn primary_move_target_is_reserved_for_limits_and_primaries_enable_recovers() {
    // 1. With `allocation.enable=primaries`, moving a primary puts its target in `recovering`
    //    at v6 so the move completes instead of holding its slot forever.
    let mut v6 = nodes_up_v6(&["a", "b", "c"]);
    let p_idx = insert_settled_split_index(&mut v6, 100, "p-move", &[("a", &["b"])]);
    v6 = put_settings(&v6, r#"{"cluster.routing.allocation.enable":"primaries"}"#);
    let moved_v6 = step(
        &v6,
        ClusterStateDelta::MoveCopy {
            index_uuid: p_idx,
            shard: 0,
            from_node: nid("a"),
            to_node: nid("c"),
        },
    );
    let alloc_v6 = &moved_v6.indices[&p_idx].allocation;
    assert_eq!(alloc_v6.moves.len(), 1);
    assert!(
        alloc_v6.recovering.contains(&nid("c")),
        "v6 primary move target must enter recovering under allocation.enable=primaries"
    );
    let done_v6 = finish_all_moves_and_recoveries(moved_v6);
    assert!(done_v6.indices[&p_idx].allocation.moves.is_empty());
    assert!(done_v6.indices[&p_idx].allocation.recovering.is_empty());
    assert_eq!(done_v6.indices[&p_idx].allocation.primary, Some(nid("c")));

    // 2. Concurrent primary moves reserve their target against `total_primary_shards_per_node`.
    let mut limited = nodes_up_v6(&["a", "b", "c"]);
    let u1 = insert_settled_split_index(&mut limited, 101, "lim-1", &[("a", &[])]);
    let u2 = insert_settled_split_index(&mut limited, 102, "lim-2", &[("b", &[])]);
    limited = put_settings(
        &limited,
        r#"{"cluster.routing.allocation.total_primary_shards_per_node":"1","cluster.routing.allocation.total_shards_per_node":"1","cluster.routing.allocation.cluster_concurrent_rebalance":"4"}"#,
    );
    // Start moving u1's primary from `a` to `c`; `c` must now be reserved for both limits.
    let after_first = step(
        &limited,
        ClusterStateDelta::MoveCopy {
            index_uuid: u1,
            shard: 0,
            from_node: nid("a"),
            to_node: nid("c"),
        },
    );
    assert!(
        after_first
            .apply_delta_pure(ClusterStateDelta::MoveCopy {
                index_uuid: u2,
                shard: 0,
                from_node: nid("b"),
                to_node: nid("c"),
            })
            .is_err(),
        "second concurrent primary move onto reserved target `c` must be refused"
    );

    // Same limit check without `total_shards_per_node` (only `total_primary_shards_per_node=1`).
    let mut p_only = nodes_up_v6(&["a", "b", "c"]);
    let p1 = insert_settled_split_index(&mut p_only, 103, "ponly-1", &[("a", &[])]);
    let p2 = insert_settled_split_index(&mut p_only, 104, "ponly-2", &[("b", &[])]);
    p_only = put_settings(
        &p_only,
        r#"{"cluster.routing.allocation.total_primary_shards_per_node":"1","cluster.routing.allocation.cluster_concurrent_rebalance":"4"}"#,
    );
    let p_after_first = step(
        &p_only,
        ClusterStateDelta::MoveCopy {
            index_uuid: p1,
            shard: 0,
            from_node: nid("a"),
            to_node: nid("c"),
        },
    );
    assert!(
        p_after_first
            .apply_delta_pure(ClusterStateDelta::MoveCopy {
                index_uuid: p2,
                shard: 0,
                from_node: nid("b"),
                to_node: nid("c"),
            })
            .is_err(),
        "second concurrent primary move onto `c` must violate total_primary_shards_per_node=1"
    );
    // Moving a primary onto `c` via rebalance while `p1` is in flight must also respect it.
    let replanned = p_after_first.replanned();
    let c_reserved_primaries: u32 = replanned
        .indices
        .values()
        .flat_map(|m| m.unit_allocations().map(|(u, a)| (m.unit_shards(u), a)))
        .filter(|(_, a)| {
            a.primary.as_ref() == Some(&nid("c"))
                || a.primary
                    .as_ref()
                    .is_some_and(|p| a.moves.iter().any(|mv| mv.from == *p && mv.to == nid("c")))
        })
        .map(|(s, _)| s)
        .sum();
    assert_eq!(c_reserved_primaries, 1);

    // Pre-v6 keeps old behavior under `allocation.enable=primaries` (no recovering added).
    let mut v5 = nodes_up_version(&["a", "b", "c"], RESIZE_OWNER_PLACEMENT_VERSION);
    let v5_idx = insert_settled_split_index(&mut v5, 105, "v5-move", &[("a", &["b"])]);
    v5 = put_settings(&v5, r#"{"cluster.routing.allocation.enable":"primaries"}"#);
    let moved_v5 = step(
        &v5,
        ClusterStateDelta::MoveCopy {
            index_uuid: v5_idx,
            shard: 0,
            from_node: nid("a"),
            to_node: nid("c"),
        },
    );
    assert!(
        moved_v5.indices[&v5_idx].allocation.recovering.is_empty(),
        "v5 must preserve pre-v6 behavior"
    );
}

fn check_step_limits_and_filters(
    state: &ClusterState,
    case: u32,
    total_limit: Option<u32>,
    primary_limit: Option<u32>,
) {
    let mut wanted_shards: std::collections::BTreeMap<NodeId, u32> = Default::default();
    let mut reserved_primaries: std::collections::BTreeMap<NodeId, u32> = Default::default();
    for meta in state.indices.values() {
        let require_hot = meta
            .settings
            .extra
            .get("index.routing.allocation.require.tier")
            .is_some_and(|v| v == "hot");
        for (unit, alloc) in meta.unit_allocations() {
            let s = meta.unit_shards(unit);
            let mut seen = BTreeSet::new();
            for n in &alloc.wanted {
                assert!(
                    seen.insert(n.clone()),
                    "case {case} idx {} unit {unit}: duplicate copy on {n}",
                    meta.name
                );
                if require_hot {
                    assert_eq!(
                        state.nodes[n].attributes.get("tier").map(String::as_str),
                        Some("hot"),
                        "case {case} idx {} unit {unit}: filter violated on {n}",
                        meta.name
                    );
                }
                *wanted_shards.entry(n.clone()).or_default() += s;
            }
            if let Some(p) = &alloc.primary {
                *reserved_primaries.entry(p.clone()).or_default() += s;
                if let Some(m) = alloc.moves.iter().find(|mv| mv.from == *p) {
                    *reserved_primaries.entry(m.to.clone()).or_default() += s;
                }
            }
        }
    }
    if let Some(limit) = total_limit {
        for (n, count) in &wanted_shards {
            assert!(
                *count <= limit,
                "case {case}: node {n} wanted shards {count} exceeded limit {limit}"
            );
        }
    }
    if let Some(limit) = primary_limit {
        for (n, count) in &reserved_primaries {
            assert!(
                *count <= limit,
                "case {case}: node {n} reserved primaries {count} exceeded limit {limit}"
            );
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "too slow under Miri")]
fn random_clusters_with_limits_enable_and_inflight_moves_stay_valid() {
    let all_names = ["n0", "n1", "n2", "n3", "n4", "n5", "n6", "n7", "n8", "n9"];
    let mut rng = 0xBADC_0FFE_CAFE_1234u64;

    for case in 0..40u32 {
        let num_nodes = (3 + (next_rng(&mut rng) % 5)) as usize;
        let nodes = &all_names[..num_nodes];
        let mut state = nodes_up_v6(nodes);
        state = put_settings(
            &state,
            r#"{"cluster.routing.allocation.cluster_concurrent_rebalance":"4"}"#,
        );
        let enable_primaries = case.is_multiple_of(2);
        let mut idx_uuids = Vec::new();
        let num_indices = 3 + (next_rng(&mut rng) % 5) as usize;
        let mut total_logical_shards = 0u32;
        for idx in 0..num_indices {
            let shards = 1 + (next_rng(&mut rng) % 3) as u32;
            let replicas = (next_rng(&mut rng) % 2) as u32;
            total_logical_shards += shards * (replicas + 1);
            let mut uuid_bytes = [0u8; 16];
            uuid_bytes[0] = case as u8;
            uuid_bytes[1] = idx as u8;
            uuid_bytes[15] = 0xCC;
            let uuid = IndexUuid::from_bytes(uuid_bytes);
            idx_uuids.push(uuid);
            let delta = if shards > 1 {
                ClusterStateDelta::CreateSplitIndex {
                    uuid,
                    name: format!("m{case}-i{idx}"),
                    settings: IndexSettings::new(shards, replicas),
                    mapping: IndexMapping::default(),
                    primary_terms: Vec::new(),
                }
            } else {
                ClusterStateDelta::CreateIndex {
                    uuid,
                    name: format!("m{case}-i{idx}"),
                    settings: IndexSettings::new(shards, replicas),
                    mapping: IndexMapping::default(),
                    shards: Vec::new(),
                    primary_terms: Vec::new(),
                }
            };
            state = apply(&state, delta);
            state = finish_all_moves_and_recoveries(state);
        }

        // Compute tight-but-feasible per-node limits from current max counts (+0 or +1 slack).
        let max_shards_now = nodes
            .iter()
            .map(|name| {
                state
                    .indices
                    .values()
                    .flat_map(|m| m.unit_allocations().map(|(u, a)| (m.unit_shards(u), a)))
                    .filter(|(_, a)| a.wanted.contains(&nid(name)))
                    .map(|(s, _)| s)
                    .sum::<u32>()
            })
            .max()
            .unwrap_or(1)
            .max(total_logical_shards.div_ceil(num_nodes as u32));
        let max_primaries_now = nodes
            .iter()
            .map(|name| {
                state
                    .indices
                    .values()
                    .flat_map(|m| m.unit_allocations().map(|(u, a)| (m.unit_shards(u), a)))
                    .filter(|(_, a)| a.primary.as_ref() == Some(&nid(name)))
                    .map(|(s, _)| s)
                    .sum::<u32>()
            })
            .max()
            .unwrap_or(1);
        let total_limit = max_shards_now + (next_rng(&mut rng) % 2) as u32;
        let primary_limit = max_primaries_now + (next_rng(&mut rng) % 2) as u32;
        let enable_str = if enable_primaries { "primaries" } else { "all" };
        state = put_settings(
            &state,
            &format!(
                r#"{{"cluster.routing.allocation.total_shards_per_node":"{total_limit}","cluster.routing.allocation.total_primary_shards_per_node":"{primary_limit}","cluster.routing.allocation.enable":"{enable_str}"}}"#
            ),
        );
        check_step_limits_and_filters(&state, case, Some(total_limit), Some(primary_limit));

        // Issue random valid moves and interleave replanned() while moves are in progress.
        for _ in 0..8 {
            let uuid = idx_uuids[(next_rng(&mut rng) as usize) % idx_uuids.len()];
            let unit_count = state.indices[&uuid].unit_count();
            let unit = (next_rng(&mut rng) % u64::from(unit_count)) as u32;
            let from = state.indices[&uuid]
                .unit_allocation(unit)
                .and_then(|a| a.primary.clone());
            let to = nid(nodes[(next_rng(&mut rng) as usize) % num_nodes]);
            if let Some(from_node) = from
                && from_node != to
                && let Ok(tr) = state.apply_delta_pure(ClusterStateDelta::MoveCopy {
                    index_uuid: uuid,
                    shard: unit,
                    from_node,
                    to_node: to,
                })
                && tr.mutated
            {
                state = tr.next_state;
                check_step_limits_and_filters(&state, case, Some(total_limit), Some(primary_limit));
            }
            state = state.replanned();
            check_step_limits_and_filters(&state, case, Some(total_limit), Some(primary_limit));
        }

        // Complete all in-flight recoveries and moves: nothing may stay stuck.
        state = finish_all_moves_and_recoveries(state);
        check_step_limits_and_filters(&state, case, Some(total_limit), Some(primary_limit));
        for meta in state.indices.values() {
            for (unit, alloc) in meta.unit_allocations() {
                assert!(
                    alloc.moves.is_empty(),
                    "case {case} idx {} unit {unit}: move stuck {:?}",
                    meta.name,
                    alloc.moves
                );
                assert!(
                    alloc.recovering.is_empty(),
                    "case {case} idx {} unit {unit}: recovery stuck {:?}",
                    meta.name,
                    alloc.recovering
                );
            }
        }
        let again = state.clone().replanned();
        assert_eq!(again.indices, state.indices, "case {case}: not stable");
    }
}

#[test]
#[cfg_attr(miri, ignore = "too slow under Miri")]
fn random_clusters_with_step_aside_missing_data_and_reroute_stay_valid() {
    let all_names = ["n0", "n1", "n2", "n3", "n4"];
    let mut rng = 0x5EED_1970_C0DE_2026u64;

    let check = |state: &ClusterState, case: u32, step_idx: usize| {
        let all_data_present = state
            .nodes
            .values()
            .filter(|n| n.is_data())
            .all(|n| n.present);
        for meta in state.indices.values() {
            for (unit, alloc) in meta.unit_allocations() {
                // No primary without an in-sync copy.
                if let Some(p) = &alloc.primary {
                    assert!(
                        alloc.in_sync.contains(p),
                        "case {case} step {step_idx} {}[{unit}]: primary {p} not in in_sync {:?}",
                        meta.name,
                        alloc.in_sync
                    );
                }
                // A red shard with all data copies present must not stay red.
                if all_data_present && alloc.history_floor.is_none() {
                    assert!(
                        alloc.primary.is_some(),
                        "case {case} step {step_idx} {}[{unit}]: stayed red with all data nodes present: {alloc:?}",
                        meta.name
                    );
                }
                // No duplicate wanted / in_sync entries (keeps `account` in/out symmetric).
                let wanted_set: BTreeSet<&NodeId> = alloc.wanted.iter().collect();
                assert_eq!(
                    wanted_set.len(),
                    alloc.wanted.len(),
                    "case {case} step {step_idx} {}[{unit}]: duplicate wanted {:?}",
                    meta.name,
                    alloc.wanted
                );
                let in_sync_set: BTreeSet<&NodeId> = alloc.in_sync.iter().collect();
                assert_eq!(
                    in_sync_set.len(),
                    alloc.in_sync.len(),
                    "case {case} step {step_idx} {}[{unit}]: duplicate in_sync {:?}",
                    meta.name,
                    alloc.in_sync
                );
            }
        }
    };

    for case in 0..30u32 {
        let num_nodes = (3 + (next_rng(&mut rng) % 3)) as usize;
        let nodes = &all_names[..num_nodes];
        let mut state = nodes_up_v6(nodes);
        let mut uuids = Vec::new();
        for idx in 0..3u8 {
            let uuid = IndexUuid::from_bytes([
                case as u8, idx, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xDD,
            ]);
            uuids.push(uuid);
            state = apply(
                &state,
                ClusterStateDelta::CreateIndex {
                    uuid,
                    name: format!("r{case}-i{idx}"),
                    settings: IndexSettings::new(1, 1 + (next_rng(&mut rng) % 2) as u32),
                    mapping: IndexMapping::default(),
                    shards: Vec::new(),
                    primary_terms: Vec::new(),
                },
            );
            state = finish_all_moves_and_recoveries(state);
        }

        for step_idx in 0..24 {
            let uuid = uuids[(next_rng(&mut rng) as usize) % uuids.len()];
            let Some(alloc) = state
                .indices
                .get(&uuid)
                .and_then(|m| m.unit_allocation(0))
                .cloned()
            else {
                continue;
            };
            let delta = match next_rng(&mut rng) % 5 {
                0 => {
                    // StepAsidePrimary to a random in-sync non-converting successor.
                    let Some(p) = alloc.primary.clone() else {
                        continue;
                    };
                    let Some(succ) = alloc
                        .in_sync
                        .iter()
                        .find(|n| **n != p && !alloc.converting.contains(n))
                        .cloned()
                    else {
                        continue;
                    };
                    ClusterStateDelta::StepAsidePrimary {
                        index_uuid: uuid,
                        shard: 0,
                        node_id: p,
                        successor: succ,
                        primary_term: alloc.primary_term,
                    }
                }
                1 => {
                    // RaiseHistoryFloor citing a peer node.
                    let Some(peer) = state
                        .nodes
                        .iter()
                        .find(|(_, n)| n.is_data())
                        .map(|(id, _)| id.clone())
                    else {
                        continue;
                    };
                    let floor =
                        alloc.history_floor.unwrap_or(-1) + 1 + (next_rng(&mut rng) % 5) as i64;
                    ClusterStateDelta::RaiseHistoryFloor {
                        index_uuid: uuid,
                        shard: 0,
                        primary_term: alloc.primary_term,
                        floor,
                        holder: peer,
                    }
                }
                2 => {
                    // NodeLeft for a random present node (keep at least 2 present nodes).
                    let present: Vec<NodeId> = state
                        .nodes
                        .iter()
                        .filter(|(_, n)| n.present)
                        .map(|(id, _)| id.clone())
                        .collect();
                    if present.len() <= 2 {
                        continue;
                    }
                    let victim = present[(next_rng(&mut rng) as usize) % present.len()].clone();
                    ClusterStateDelta::NodeLeft { node_id: victim }
                }
                3 => {
                    // NodeJoined bringing an absent node back.
                    let Some(absent) = state
                        .nodes
                        .iter()
                        .find(|(_, n)| !n.present)
                        .map(|(id, _)| id.clone())
                    else {
                        continue;
                    };
                    ClusterStateDelta::NodeJoined {
                        node: node_v(absent.as_str(), true, LATEST_PLACEMENT_VERSION),
                    }
                }
                _ => {
                    // `allocate_stale_primary` with `accept_data_loss: true` when unassigned.
                    if alloc.primary.is_some() || alloc.in_sync.is_empty() {
                        continue;
                    }
                    let Some(target) = state
                        .nodes
                        .iter()
                        .find(|(_, n)| n.present && n.is_data())
                        .map(|(id, _)| id.clone())
                    else {
                        continue;
                    };
                    ClusterStateDelta::AllocatePrimary {
                        index_uuid: uuid,
                        shard: 0,
                        node_id: target,
                        empty: false,
                        accept_data_loss: true,
                        defer_replicas: false,
                    }
                }
            };
            if let Ok(tr) = state.apply_delta_pure(delta) {
                state = tr.next_state;
            }
            state = state.replanned();
            check(&state, case, step_idx);
        }
    }
}

fn set_disk_usage(state: &ClusterState, node: &str, total: u64, avail: u64) -> ClusterState {
    let watermarks = crate::DiskWatermarks::from_settings(
        &super::allocation_rules::AllocationSettings::from_state(state),
    );
    let level = watermarks.classify(total, avail);
    let usage = crate::NodeDiskUsage {
        total_bytes: total,
        available_bytes: avail,
        level,
    };
    step(
        state,
        ClusterStateDelta::PutCustom {
            kind: crate::DISK_USAGE_CUSTOM_KIND.to_owned(),
            id: node.to_owned(),
            value: serde_json::to_string(&usage).expect("encode usage"),
        },
    )
}

#[test]
fn disk_watermarks_low_allows_empty_primary_high_moves_and_unknown_has_space() {
    // Low on `a` and `b` (86% used), Normal on `c` (unknown usage = has space).
    let mut state = nodes_up_v6(&["a", "b", "c"]);
    state = set_disk_usage(&state, "a", 100, 14);
    state = set_disk_usage(&state, "b", 100, 14);
    let uuid = IndexUuid::from_bytes([110; 16]);
    state = step(
        &state,
        ClusterStateDelta::CreateIndex {
            uuid,
            name: "dw-low".to_owned(),
            settings: IndexSettings::new(1, 1),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    // Primary lands on unknown (Normal) node `c`; replica is refused on Low nodes `a` and `b`.
    let alloc = &state.indices[&uuid].allocation;
    assert_eq!(alloc.primary, Some(nid("c")));
    assert_eq!(alloc.wanted, vec![nid("c")]);

    // When ALL nodes are Low, a freshly created empty primary IS still allowed (skipLowThresholdChecks),
    // while its replica is refused.
    let mut all_low = nodes_up_v6(&["a", "b"]);
    all_low = set_disk_usage(&all_low, "a", 100, 14);
    all_low = set_disk_usage(&all_low, "b", 100, 14);
    let empty_p = IndexUuid::from_bytes([111; 16]);
    all_low = step(
        &all_low,
        ClusterStateDelta::CreateIndex {
            uuid: empty_p,
            name: "dw-empty-p".to_owned(),
            settings: IndexSettings::new(1, 1),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    assert!(all_low.indices[&empty_p].allocation.primary.is_some());
    assert_eq!(all_low.indices[&empty_p].allocation.wanted.len(), 1);

    // High on `a` (91% used): Placement itself does NOT emit a size-blind evacuation move (the
    // leader plans high-watermark moves using ephemeral shard sizes and commits `MoveCopy`).
    let mut high_state = nodes_up_v6(&["a", "b", "c"]);
    let h_idx = insert_settled_split_index(&mut high_state, 112, "dw-high", &[("a", &["b"])]);
    high_state = set_disk_usage(&high_state, "a", 100, 9);
    high_state = set_disk_usage(&high_state, "b", 100, 50);
    high_state = set_disk_usage(&high_state, "c", 100, 50);
    assert!(
        high_state.indices[&h_idx].allocation.moves.is_empty(),
        "Placement must not move copies without shard sizes"
    );
    assert!(crate::can_move_unit_copy(
        &high_state,
        h_idx,
        0,
        &nid("a"),
        &nid("c")
    ));
    assert!(!crate::can_move_unit_copy(
        &high_state,
        h_idx,
        0,
        &nid("b"),
        &nid("a")
    ));

    // Mixed version (one member still on 5): cluster stays on 5; disk_usage, create_index block,
    // SetTransientClusterSetting, and UpdateClusterSettings must have no effect / be refused.
    let mut v5 = empty();
    v5.placement_version = RESIZE_OWNER_PLACEMENT_VERSION;
    for name in ["a", "b"] {
        let mut n = node(name, true);
        n.placement_version = if name == "a" {
            INDEX_BALANCE_PLACEMENT_VERSION
        } else {
            RESIZE_OWNER_PLACEMENT_VERSION
        };
        v5 = step(&v5, ClusterStateDelta::NodeJoined { node: n });
    }
    assert_eq!(v5.placement_version, RESIZE_OWNER_PLACEMENT_VERSION);
    assert!(
        v5.apply_delta_pure(ClusterStateDelta::SetTransientClusterSetting {
            key: crate::CLUSTER_CREATE_INDEX_BLOCK.to_owned(),
            value: Some("\"true\"".to_owned()),
        })
        .is_err(),
        "SetTransientClusterSetting must be refused below placement version 6"
    );
    assert!(
        v5.apply_delta_pure(ClusterStateDelta::UpdateClusterSettings {
            persistent: vec![(
                "cluster.routing.allocation.disk.watermark.low".to_owned(),
                Some("\"80%\"".to_owned()),
            )],
            transient: Vec::new(),
        })
        .is_err(),
        "UpdateClusterSettings must be refused below placement version 6"
    );
    v5 = set_disk_usage(&v5, "a", 100, 1);
    v5 = set_disk_usage(&v5, "b", 100, 1);
    let v5_idx = IndexUuid::from_bytes([114; 16]);
    v5 = step(
        &v5,
        ClusterStateDelta::CreateIndex {
            uuid: v5_idx,
            name: "v5-ignores-disk".to_owned(),
            settings: IndexSettings::new(1, 1),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    assert_eq!(v5.indices[&v5_idx].allocation.wanted.len(), 2);

    // Point 3: UpdateClusterSettings preserves concurrent transient keys set by monitor and
    // validates merged persistent + transient watermarks inside apply.
    let v6 = nodes_up_v6(&["a", "b"]);
    let with_block = v6
        .apply_delta_pure(ClusterStateDelta::SetTransientClusterSetting {
            key: crate::CLUSTER_CREATE_INDEX_BLOCK.to_owned(),
            value: Some("\"true\"".to_owned()),
        })
        .expect("set block")
        .next_state;
    let updated = with_block
        .apply_delta_pure(ClusterStateDelta::UpdateClusterSettings {
            persistent: vec![(
                "cluster.routing.allocation.disk.watermark.low".to_owned(),
                Some("\"80%\"".to_owned()),
            )],
            transient: vec![(
                "cluster.routing.allocation.balance.shard".to_owned(),
                Some("\"0.40\"".to_owned()),
            )],
        })
        .expect("update settings")
        .next_state;
    assert!(
        crate::transient_create_index_block(&updated),
        "concurrent transient create_index block must be preserved"
    );
    assert!(
        updated
            .apply_delta_pure(ClusterStateDelta::UpdateClusterSettings {
                persistent: Vec::new(),
                transient: vec![(
                    "cluster.routing.allocation.disk.watermark.high".to_owned(),
                    Some("\"70%\"".to_owned()),
                )],
            })
            .is_err(),
        "cross-scope invalid watermark must be rejected inside apply"
    );

    // All nodes at High: fresh empty primary is refused (UNASSIGNED).
    let mut all_high = nodes_up_v6(&["a", "b"]);
    all_high = set_disk_usage(&all_high, "a", 100, 9);
    all_high = set_disk_usage(&all_high, "b", 100, 9);
    let blocked_p = IndexUuid::from_bytes([113; 16]);
    all_high = step(
        &all_high,
        ClusterStateDelta::CreateIndex {
            uuid: blocked_p,
            name: "dw-high-p".to_owned(),
            settings: IndexSettings::new(1, 0),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    assert_eq!(all_high.indices[&blocked_p].allocation.primary, None);

    // `disk.threshold_enabled: false` disables watermark decisions.
    let disabled = put_settings(
        &all_high,
        r#"{"cluster.routing.allocation.disk.threshold_enabled":"false"}"#,
    );
    assert!(disabled.indices[&blocked_p].allocation.primary.is_some());

    // Single data node ignores disk watermarks when enable_for_single_data_node=false, enforces when true.
    let mut single = nodes_up_v6(&["a"]);
    single = set_disk_usage(&single, "a", 100, 9);
    let s1 = IndexUuid::from_bytes([114; 16]);
    single = step(
        &single,
        ClusterStateDelta::CreateIndex {
            uuid: s1,
            name: "dw-single-off".to_owned(),
            settings: IndexSettings::new(1, 0),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    assert_eq!(single.indices[&s1].allocation.primary, Some(nid("a")));
    let single_on = put_settings(
        &single,
        r#"{"cluster.routing.allocation.disk.watermark.enable_for_single_data_node":"true"}"#,
    );
    let s2 = IndexUuid::from_bytes([115; 16]);
    let single_on = step(
        &single_on,
        ClusterStateDelta::CreateIndex {
            uuid: s2,
            name: "dw-single-on".to_owned(),
            settings: IndexSettings::new(1, 0),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    assert_eq!(single_on.indices[&s2].allocation.primary, None);

    // `cluster.blocks.create_index: true` blocks index creation with ClusterBlock.
    let blocked_create = put_settings(&state, r#"{"cluster.blocks.create_index":"true"}"#);
    let err = blocked_create
        .apply_delta_pure(ClusterStateDelta::CreateIndex {
            uuid: IndexUuid::from_bytes([116; 16]),
            name: "dw-blocked-create".to_owned(),
            settings: IndexSettings::new(1, 0),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        })
        .expect_err("cluster.blocks.create_index must refuse new index");
    assert_eq!(err.status_code(), 403);
    assert!(err.to_string().contains("cluster create-index blocked"));

    // Pre-v6 ignores disk_usage records completely.
    let mut v5 = nodes_up_version(&["a", "b"], RESIZE_OWNER_PLACEMENT_VERSION);
    v5 = set_disk_usage(&v5, "a", 100, 9);
    v5 = set_disk_usage(&v5, "b", 100, 9);
    let v5_idx = IndexUuid::from_bytes([117; 16]);
    v5 = step(
        &v5,
        ClusterStateDelta::CreateIndex {
            uuid: v5_idx,
            name: "dw-v5".to_owned(),
            settings: IndexSettings::new(1, 0),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        },
    );
    assert!(v5.indices[&v5_idx].allocation.primary.is_some());
}
