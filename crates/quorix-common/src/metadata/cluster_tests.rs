//! Membership, placement and copy-state tests of [`ClusterState::apply_delta_pure`].

use std::collections::BTreeSet;

use super::{
    ClusterNode, ClusterState, ClusterStateDelta, IndexMapping, IndexSettings, IndexSettingsUpdate,
    ShardState,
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
            node_id: nid(name),
            primary_term: term,
        },
    )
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
        node_id: nid("b"),
        primary_term: 0,
    });
    assert!(matches!(stale, Err(QuorixError::VersionConflict { .. })));
    let stale = state.apply_delta_pure(ClusterStateDelta::CopyFailed {
        index_uuid: uuid,
        node_id: nid("b"),
        primary_term: 9,
    });
    assert!(matches!(stale, Err(QuorixError::VersionConflict { .. })));

    state = started(&state, 1, "b");
    let again = state
        .apply_delta_pure(ClusterStateDelta::CopyStarted {
            index_uuid: uuid,
            node_id: nid("b"),
            primary_term: 1,
        })
        .expect("started twice");
    assert!(!again.mutated);

    let fail = |node: &str| ClusterStateDelta::CopyFailed {
        index_uuid: uuid,
        node_id: nid(node),
        primary_term: 1,
    };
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
    match rng.below(10) {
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
            if started {
                ClusterStateDelta::CopyStarted {
                    index_uuid: uuid,
                    node_id,
                    primary_term: term,
                }
            } else {
                ClusterStateDelta::CopyFailed {
                    index_uuid: uuid,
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
            let old = &old.allocation;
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

        if healthy && a.recovering.is_empty() && !after.data_order.is_empty() {
            let wanted: BTreeSet<&NodeId> = after.data_order.iter().take(r + 1).collect();
            let have: BTreeSet<&NodeId> = a.in_sync.iter().collect();
            assert_eq!(wanted, have, "copies are not a prefix of data_order");
        }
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
    for seed in 1..=12u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let mut state = empty();
        let mut replay = Vec::new();
        let mut had_primary = BTreeSet::new();
        let mut next_index = 0u8;
        for _ in 0..300 {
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

        // The logged deltas rebuild the same state (replay on a restart).
        let mut rebuilt = empty();
        for delta in replay {
            rebuilt = rebuilt.apply_delta_pure(delta).expect("replay").next_state;
        }
        assert_eq!(rebuilt, state, "replay diverged for seed {seed}");
    }
}
