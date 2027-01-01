#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread;
use std::time::Duration;

use crate::clock_rng::SimClock;
use crate::error::QuorixError;
use crate::ids::{IndexUuid, NodeId, PrimaryTerm, ShardId};

use super::*;

struct ThreadWaker {
    thread: thread::Thread,
}

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.thread.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.thread.unpark();
    }
}

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWaker {
        thread: thread::current(),
    }));
    let mut cx = Context::from_waker(&waker);
    let mut pinned = Box::pin(future);
    loop {
        match pinned.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => thread::park(),
        }
    }
}

fn uuid(byte: u8) -> IndexUuid {
    IndexUuid::from_bytes([byte; 16])
}

fn create_index_delta(byte: u8, name: &str, settings: IndexSettings) -> ClusterStateDelta {
    ClusterStateDelta::CreateIndex {
        uuid: uuid(byte),
        name: name.to_owned(),
        settings,
        mapping: IndexMapping::default(),
        shards: Vec::new(),
        primary_terms: Vec::new(),
    }
}

#[test]
fn canonical_put_mapping_delta_is_byte_deterministic() {
    let idx = uuid(0x10);

    let sub_a = FieldMapping::new("raw", FieldType::Keyword);
    let sub_b = FieldMapping::new("sort", FieldType::Keyword).with_doc_values(true);

    let field_z = FieldMapping::new("zeta", FieldType::Text)
        .with_sub_field(sub_b.clone())
        .with_sub_field(sub_a.clone());
    let field_a = FieldMapping::new("alpha", FieldType::Long);
    let field_m = FieldMapping::new("middle", FieldType::Date);

    // Build equivalent deltas via constructors and raw struct literals with scrambled ordering.
    let delta_1 = PutMappingDelta::new(
        idx,
        vec![
            DocMappingGroup::new(2, vec![field_z.clone(), field_a.clone()]),
            DocMappingGroup::new(1, vec![field_m.clone(), field_a.clone()]),
        ],
    );

    let mut scrambled_sub_fields = BTreeMap::new();
    scrambled_sub_fields.insert("sort".to_owned(), sub_b);
    scrambled_sub_fields.insert("raw".to_owned(), sub_a);
    let field_z_rebuilt = FieldMapping {
        name: "zeta".to_owned(),
        field_type: FieldType::Text,
        indexed: true,
        doc_values: false,
        stored: false,
        multi_valued: false,
        ignore_above: None,
        analyzer: None,
        dynamic: None,
        enabled: None,
        coerce: None,
        ignore_malformed: None,
        scaling_factor: None,
        constant_value: None,
        alias_path: None,
        store: None,
        meta: None,
        null_value: None,
        copy_to: Vec::new(),
        knn: None,
        join: None,
        include_in_parent: None,
        include_in_root: None,
        disable_objects: None,
        sub_fields: scrambled_sub_fields,
    };

    let delta_raw_scrambled = PutMappingDelta {
        index_uuid: idx,
        groups: vec![
            DocMappingGroup {
                doc_group_id: 1,
                fields: vec![field_a.clone(), field_m],
            },
            DocMappingGroup {
                doc_group_id: 2,
                fields: vec![field_a, field_z_rebuilt],
            },
        ],
        root: None,
    };

    let bytes_1 = delta_1.to_canonical_bytes().expect("canonical bytes 1");
    let bytes_raw = delta_raw_scrambled
        .to_canonical_bytes()
        .expect("canonical bytes raw");
    let serde_raw = serde_json::to_vec(&delta_raw_scrambled).expect("serde canonical bytes");
    assert_eq!(bytes_1, bytes_raw);
    assert_eq!(bytes_1, serde_raw);

    let round_trip = PutMappingDelta::from_canonical_bytes(&bytes_1).expect("round-trip");
    assert_eq!(round_trip, delta_1);
    assert_eq!(
        round_trip.to_canonical_bytes().expect("re-serialize"),
        bytes_1
    );

    // Applying both deltas yields identical ClusterState and ApplyOutcome.
    let s1 = LocalWalMetadataStore::in_memory(uuid(1), "c1");
    let s2 = LocalWalMetadataStore::in_memory(uuid(1), "c1");
    s1.apply_delta_sync(create_index_delta(0x10, "orders", IndexSettings::default()))
        .expect("create s1");
    s2.apply_delta_sync(create_index_delta(0x10, "orders", IndexSettings::default()))
        .expect("create s2");

    let o1 = s1
        .apply_delta_sync(ClusterStateDelta::PutMappingDelta(delta_1))
        .expect("apply s1");
    let o2 = s2
        .apply_delta_sync(ClusterStateDelta::PutMappingDelta(delta_raw_scrambled))
        .expect("apply s2");
    assert_eq!(o1, o2);
    assert_eq!(s1.current_state(), s2.current_state());
}

#[test]
fn put_mapping_partial_apply_is_atomic_per_group_with_zero_ghost_fields() {
    let store: Arc<dyn MetadataStore> =
        Arc::new(LocalWalMetadataStore::in_memory(uuid(1), "partial-test"));

    let mut settings = IndexSettings::new(1, 0);
    settings.total_fields_limit = 5;
    let idx = uuid(0x20);
    block_on(store.apply_delta(create_index_delta(0x20, "events", settings)))
        .expect("create events");

    // Seed existing field `count: long` (1/5 fields used).
    let seed = PutMappingDelta::new(
        idx,
        vec![DocMappingGroup::new(
            0,
            vec![FieldMapping::new("count", FieldType::Long)],
        )],
    );
    let seed_out = block_on(store.apply_delta(ClusterStateDelta::PutMappingDelta(seed)))
        .expect("seed mapping");
    assert_eq!(seed_out.state_version, 2);
    assert_eq!(seed_out.mapping_version, Some(2));
    assert!(seed_out.rejected_groups.is_empty());

    // Group 10: valid (`service: keyword`) -> commits (2/5).
    // Group 20: contains new `ghost_a: text` + conflicting `count: text` -> whole group rejected!
    // Group 30: valid (`message: text` + `.keyword` sub-field = 2 fields) -> fits 4/5 and commits!
    // Group 40: `ghost_b: long` fits (5/5) + `ghost_c: double` tips to 6/5 -> whole group rejected!
    let mixed = PutMappingDelta::new(
        idx,
        vec![
            DocMappingGroup::new(10, vec![FieldMapping::new("service", FieldType::Keyword)]),
            DocMappingGroup::new(
                20,
                vec![
                    FieldMapping::new("ghost_a", FieldType::Text),
                    FieldMapping::new("count", FieldType::Text),
                ],
            ),
            DocMappingGroup::new(
                30,
                vec![
                    FieldMapping::new("message", FieldType::Text)
                        .with_sub_field(FieldMapping::new("keyword", FieldType::Keyword)),
                ],
            ),
            DocMappingGroup::new(
                40,
                vec![
                    FieldMapping::new("ghost_b", FieldType::Long),
                    FieldMapping::new("ghost_c", FieldType::Double),
                ],
            ),
        ],
    );
    let out = block_on(store.apply_delta(ClusterStateDelta::PutMappingDelta(mixed)))
        .expect("apply mixed");
    assert_eq!(out.state_version, 3);
    assert_eq!(out.mapping_version, Some(3));
    assert_eq!(out.rejected_groups.len(), 2);
    assert_eq!(out.rejected_groups[0].doc_group_id, 20);
    assert_eq!(
        out.rejected_groups[0].reason,
        MappingRejectionReason::FieldTypeConflict {
            field: "count".to_owned(),
            existing: FieldType::Long,
            incoming: FieldType::Text,
        }
    );
    assert_eq!(out.rejected_groups[1].doc_group_id, 40);
    assert_eq!(
        out.rejected_groups[1].reason,
        MappingRejectionReason::TotalFieldsLimitExceeded {
            limit: 5,
            current: 4,
            attempted: 6,
        }
    );

    let snap = store.current_state();
    let meta = snap.index_by_uuid(&idx).expect("events index");
    assert_eq!(meta.mapping.total_field_count(), 4);
    assert!(meta.mapping.get_field("count").is_some());
    assert!(meta.mapping.get_field("service").is_some());
    assert!(meta.mapping.get_field("message").is_some());
    assert!(meta.mapping.get_field("ghost_a").is_none());
    assert!(meta.mapping.get_field("ghost_b").is_none());
    assert!(meta.mapping.get_field("ghost_c").is_none());

    // All-rejected delta (intra-group conflict, immutable parameter mismatch, sub-field conflict)
    // must leave state_version and mapping_version untouched.
    let bad_only = PutMappingDelta::new(
        idx,
        vec![
            DocMappingGroup::new(
                50,
                vec![
                    FieldMapping::new("ghost_d", FieldType::Boolean),
                    FieldMapping::new("ghost_d", FieldType::Double),
                ],
            ),
            DocMappingGroup::new(
                60,
                vec![FieldMapping::new("service", FieldType::Keyword).with_doc_values(false)],
            ),
            DocMappingGroup::new(
                70,
                vec![
                    FieldMapping::new("message", FieldType::Text)
                        .with_sub_field(FieldMapping::new("keyword", FieldType::Long)),
                ],
            ),
        ],
    );
    let bad_out = block_on(store.apply_delta(ClusterStateDelta::PutMappingDelta(bad_only)))
        .expect("all-rejected delta returns Ok with rejections");
    assert_eq!(bad_out.state_version, 3);
    assert_eq!(bad_out.mapping_version, Some(3));
    assert_eq!(bad_out.rejected_groups.len(), 3);
    assert!(matches!(
        bad_out.rejected_groups[0].reason,
        MappingRejectionReason::FieldTypeConflict { .. }
    ));
    assert!(matches!(
        bad_out.rejected_groups[1].reason,
        MappingRejectionReason::IncompatibleParameters { .. }
    ));
    assert!(matches!(
        bad_out.rejected_groups[2].reason,
        MappingRejectionReason::FieldTypeConflict { .. }
    ));
    assert!(
        store
            .current_state()
            .index_by_uuid(&idx)
            .expect("events")
            .mapping
            .get_field("ghost_d")
            .is_none()
    );

    // Idempotent re-apply does not bump version, while monotonic multi_valued upgrade does.
    let idem = PutMappingDelta::new(
        idx,
        vec![DocMappingGroup::new(
            80,
            vec![FieldMapping::new("service", FieldType::Keyword)],
        )],
    );
    let idem_out =
        block_on(store.apply_delta(ClusterStateDelta::PutMappingDelta(idem))).expect("idempotent");
    assert_eq!(idem_out.state_version, 3);
    assert_eq!(idem_out.mapping_version, Some(3));
    assert!(idem_out.rejected_groups.is_empty());

    let mv = PutMappingDelta::new(
        idx,
        vec![DocMappingGroup::new(
            81,
            vec![FieldMapping::new("service", FieldType::Keyword).with_multi_valued(true)],
        )],
    );
    let mv_out = block_on(store.apply_delta(ClusterStateDelta::PutMappingDelta(mv)))
        .expect("multi_valued upgrade");
    assert_eq!(mv_out.state_version, 4);
    assert_eq!(mv_out.mapping_version, Some(4));
    assert!(
        store
            .current_state()
            .index_by_uuid(&idx)
            .expect("events")
            .mapping
            .get_field("service")
            .expect("service")
            .multi_valued
    );

    // Downgrading multi_valued back to false is a monotonic no-op.
    let mv_noop = PutMappingDelta::new(
        idx,
        vec![DocMappingGroup::new(
            82,
            vec![FieldMapping::new("service", FieldType::Keyword).with_multi_valued(false)],
        )],
    );
    let mv_noop_out = block_on(store.apply_delta(ClusterStateDelta::PutMappingDelta(mv_noop)))
        .expect("multi_valued noop");
    assert_eq!(mv_noop_out.state_version, 4);
    assert_eq!(mv_noop_out.mapping_version, Some(4));
    assert!(
        store
            .current_state()
            .index_by_uuid(&idx)
            .expect("events")
            .mapping
            .get_field("service")
            .expect("service")
            .multi_valued
    );
}

#[test]
fn miri_two_thread_reader_writer_and_security_epoch_wakeup() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let store: Arc<dyn MetadataStore> = Arc::new(LocalWalMetadataStore::in_memory_with_options(
        uuid(1),
        "miri-cluster",
        clock,
    ));

    // Immediate resolution and zero-timeout error work without OS clocks.
    assert!(block_on(store.wait_for_security_epoch(0, Duration::ZERO)).is_ok());
    let zero_err = block_on(store.wait_for_security_epoch(1, Duration::ZERO))
        .expect_err("zero timeout should fail");
    assert_eq!(zero_err.status_code(), 503);

    // Dropping a pending wait future cleans up waiter registration cleanly.
    {
        let mut fut = store.wait_for_security_epoch(5, Duration::from_secs(10));
        let waker = Waker::from(Arc::new(ThreadWaker {
            thread: thread::current(),
        }));
        let mut cx = Context::from_waker(&waker);
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
    }

    let reader_store = Arc::clone(&store);
    let reader = thread::spawn(move || {
        let mut seen_version = 0u64;
        for _ in 0..8 {
            let snap = reader_store.current_state();
            assert!(snap.state_version >= seen_version);
            seen_version = snap.state_version;
        }
        block_on(reader_store.wait_for_security_epoch(2, Duration::from_secs(60)))
            .expect("woken when epoch reaches 2");
        assert!(reader_store.current_state().security_epoch >= 2);
    });

    let writer_store = Arc::clone(&store);
    let writer = thread::spawn(move || {
        block_on(writer_store.apply_delta(create_index_delta(
            0x30,
            "logs",
            IndexSettings::new(2, 1),
        )))
        .expect("create logs");
        block_on(
            writer_store.apply_delta(ClusterStateDelta::AdvanceSecurityEpoch { new_epoch: None }),
        )
        .expect("epoch 1");
        block_on(
            writer_store
                .apply_delta(ClusterStateDelta::AdvanceSecurityEpoch { new_epoch: Some(2) }),
        )
        .expect("epoch 2");
    });

    writer.join().expect("writer join");
    reader.join().expect("reader join");

    let final_state = store.current_state();
    assert_eq!(final_state.state_version, 3);
    assert_eq!(final_state.security_epoch, 2);
    assert_eq!(final_state.index_count(), 1);
    let meta = final_state.index_by_name("logs").expect("logs by name");
    assert_eq!(
        final_state
            .shard_routings(&meta.uuid)
            .expect("shards")
            .len(),
        4
    );
}

#[test]
fn validation_lookup_helpers_and_settings_invariants() {
    let node_id = NodeId::new("node-a").expect("node-a");
    let store = LocalWalMetadataStore::in_memory_with_options(
        uuid(9),
        "val-cluster",
        Arc::new(SimClock::new(42_000)),
    );
    assert_eq!(store.last_leader_contact_ms(), 42_000);

    for bad_name in [
        "",
        ".",
        "..",
        "-bad",
        "_bad",
        "+bad",
        "Upper",
        "has space",
        "bad/slash",
        "bad:colon",
        "bad*glob",
    ] {
        let err = store
            .apply_delta_sync(create_index_delta(0x40, bad_name, IndexSettings::default()))
            .expect_err("bad index name must fail");
        assert!(
            matches!(err, QuorixError::InvalidIndexName { .. }),
            "expected InvalidIndexName for {bad_name:?}, got {err:?}"
        );
    }

    let too_long = "a".repeat(256);
    assert!(matches!(
        store
            .apply_delta_sync(create_index_delta(
                0x40,
                &too_long,
                IndexSettings::default()
            ))
            .expect_err("256-byte name must fail"),
        QuorixError::InvalidIndexName { .. }
    ));

    let bad_settings = IndexSettings {
        number_of_shards: 2,
        number_of_replicas: 0,
        routing_num_shards: 3,
        routing_factor: 1,
        total_fields_limit: 100,
        mapping_depth_limit: DEFAULT_MAPPING_DEPTH_LIMIT,
        ignore_malformed: DEFAULT_IGNORE_MALFORMED,
        coerce: DEFAULT_COERCE,
        refresh_interval_ms: 1000,
        extra: BTreeMap::new(),
    };
    assert!(matches!(
        store
            .apply_delta_sync(create_index_delta(0x41, "valid-name", bad_settings))
            .expect_err("mismatched routing settings must fail"),
        QuorixError::IllegalArgument { .. }
    ));

    // Explicit shards in a create delta are validated but placement ignores them.
    let explicit_shards = vec![
        ShardRouting {
            index_uuid: uuid(0x42),
            shard_id: ShardId::new(1),
            primary: false,
            node_id: None,
            state: ShardState::Unassigned,
            primary_term: PrimaryTerm::UNASSIGNED,
        },
        ShardRouting {
            index_uuid: uuid(0x42),
            shard_id: ShardId::new(0),
            primary: true,
            node_id: Some(node_id.clone()),
            state: ShardState::Started,
            primary_term: PrimaryTerm::INITIAL,
        },
        ShardRouting {
            index_uuid: uuid(0x42),
            shard_id: ShardId::new(1),
            primary: true,
            node_id: Some(node_id),
            state: ShardState::Started,
            primary_term: PrimaryTerm::INITIAL,
        },
    ];
    store
        .apply_delta_sync(ClusterStateDelta::CreateIndex {
            uuid: uuid(0x42),
            name: "metrics".to_owned(),
            settings: IndexSettings::new(2, 1),
            mapping: IndexMapping::default(),
            shards: explicit_shards,
            primary_terms: Vec::new(),
        })
        .expect("create metrics");

    let snap = store.current_state();
    let metrics = snap.index_by_name("metrics").expect("metrics by name");
    assert_eq!(snap.index_by_uuid(&uuid(0x42)), Some(metrics));
    let routings = snap.shard_routings(&uuid(0x42)).expect("routings");
    // Routing is derived from the allocation, not taken from the delta: no node yet.
    let layout: Vec<(u32, bool, bool)> = routings
        .iter()
        .map(|r| (r.shard_id.as_u32(), r.primary, r.node_id.is_some()))
        .collect();
    assert_eq!(
        layout,
        vec![
            (0, true, false),
            (0, false, false),
            (1, true, false),
            (1, false, false)
        ]
    );

    // Duplicate name and duplicate UUID fail with ResourceAlreadyExists.
    assert!(matches!(
        store
            .apply_delta_sync(create_index_delta(
                0x43,
                "metrics",
                IndexSettings::default()
            ))
            .expect_err("dup name"),
        QuorixError::ResourceAlreadyExists { .. }
    ));
    assert!(matches!(
        store
            .apply_delta_sync(create_index_delta(0x42, "other", IndexSettings::default()))
            .expect_err("dup uuid"),
        QuorixError::ResourceAlreadyExists { .. }
    ));

    // Missing index returns IndexNotFound.
    assert!(matches!(
        store
            .apply_delta_sync(ClusterStateDelta::DeleteIndex {
                index_uuid: uuid(0x99),
            })
            .expect_err("delete missing"),
        QuorixError::IndexNotFound { .. }
    ));
    assert!(matches!(
        store
            .apply_delta_sync(ClusterStateDelta::PutMappingDelta(PutMappingDelta::new(
                uuid(0x99),
                Vec::new(),
            )))
            .expect_err("put mapping missing"),
        QuorixError::IndexNotFound { .. }
    ));
    assert!(matches!(
        store
            .apply_delta_sync(ClusterStateDelta::UpdateSettings {
                index_uuid: uuid(0x99),
                update: IndexSettingsUpdate::default(),
            })
            .expect_err("update settings missing"),
        QuorixError::IndexNotFound { .. }
    ));

    // Non-monotonic security epoch rejected.
    store
        .apply_delta_sync(ClusterStateDelta::AdvanceSecurityEpoch { new_epoch: Some(3) })
        .expect("advance to 3");
    assert!(matches!(
        store
            .apply_delta_sync(ClusterStateDelta::AdvanceSecurityEpoch { new_epoch: Some(3) })
            .expect_err("equal epoch rejected"),
        QuorixError::IllegalArgument { .. }
    ));
    assert!(matches!(
        store
            .apply_delta_sync(ClusterStateDelta::AdvanceSecurityEpoch { new_epoch: Some(2) })
            .expect_err("lower epoch rejected"),
        QuorixError::IllegalArgument { .. }
    ));

    // Display & serde smoke checks.
    assert_eq!(ShardState::Started.to_string(), "STARTED");
    assert_eq!(FieldType::KnnVector.to_string(), "knn_vector");
    assert_eq!(FieldType::FlatObject.to_string(), "flat_object");
    assert_eq!(FieldType::Derived.to_string(), "derived");
}

#[cfg(not(miri))]
#[test]
fn sixteen_thread_lock_free_readers_with_concurrent_writer() {
    use std::sync::Barrier;

    let store: Arc<dyn MetadataStore> =
        Arc::new(LocalWalMetadataStore::in_memory(uuid(7), "stress-cluster"));
    let start = Arc::new(Barrier::new(17));
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));

    let mut readers = Vec::with_capacity(16);
    for _ in 0..16 {
        let s = Arc::clone(&store);
        let b = Arc::clone(&start);
        let d = Arc::clone(&done);
        readers.push(thread::spawn(move || {
            b.wait();
            let mut last_ver = 0u64;
            let mut last_epoch = 0u64;
            let mut reads = 0u64;
            while !d.load(std::sync::atomic::Ordering::Acquire) || reads < 64 {
                let snap = s.current_state();
                assert!(snap.state_version >= last_ver);
                assert!(snap.security_epoch >= last_epoch);
                last_ver = snap.state_version;
                last_epoch = snap.security_epoch;
                if let Some(meta) = snap.index_by_name("shared") {
                    assert_eq!(
                        meta.shards.len(),
                        (meta.settings.number_of_shards * (1 + meta.settings.number_of_replicas))
                            as usize
                    );
                }
                reads += 1;
            }
            (last_ver, last_epoch, reads)
        }));
    }

    start.wait();
    let idx = uuid(0x55);
    block_on(store.apply_delta(create_index_delta(0x55, "shared", IndexSettings::new(2, 1))))
        .expect("create shared");

    for i in 0..64u32 {
        let field = FieldMapping::new(format!("f_{i:03}"), FieldType::Keyword);
        let put = PutMappingDelta::new(idx, vec![DocMappingGroup::new(i, vec![field])]);
        block_on(store.apply_delta(ClusterStateDelta::PutMappingDelta(put))).expect("put field");
        if i % 8 == 0 {
            block_on(
                store.apply_delta(ClusterStateDelta::AdvanceSecurityEpoch { new_epoch: None }),
            )
            .expect("advance epoch");
        }
    }
    done.store(true, std::sync::atomic::Ordering::Release);

    let mut max_seen = 0u64;
    for handle in readers {
        let (ver, _epoch, reads) = handle.join().expect("reader join");
        assert!(reads >= 64);
        max_seen = max_seen.max(ver);
    }
    let final_snap = store.current_state();
    assert_eq!(final_snap.state_version, 1 + 64 + 8);
    assert_eq!(final_snap.security_epoch, 8);
    assert_eq!(max_seen, final_snap.state_version);
    assert_eq!(
        final_snap
            .index_by_name("shared")
            .expect("shared")
            .mapping
            .total_field_count(),
        64
    );
}

#[cfg(not(miri))]
#[test]
fn wait_for_security_epoch_timeout_and_selective_wakeups() {
    let store: Arc<dyn MetadataStore> =
        Arc::new(LocalWalMetadataStore::in_memory(uuid(2), "epoch-cluster"));

    // Real timeout expiry returns ServiceUnavailable (503).
    let err = block_on(store.wait_for_security_epoch(1, Duration::from_millis(40)))
        .expect_err("expected timeout");
    assert_eq!(err.status_code(), 503);
    assert!(err.to_string().contains("security_epoch 1"));

    // Selective multi-waiter wakeup: waiter for epoch 2 wakes before waiter for epoch 4.
    let s2 = Arc::clone(&store);
    let w2_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let w2_flag = Arc::clone(&w2_done);
    let t2 = thread::spawn(move || {
        block_on(s2.wait_for_security_epoch(2, Duration::from_secs(60))).expect("epoch 2");
        w2_flag.store(true, std::sync::atomic::Ordering::Release);
    });

    let s4 = Arc::clone(&store);
    let w4_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let w4_flag = Arc::clone(&w4_done);
    let t4 = thread::spawn(move || {
        block_on(s4.wait_for_security_epoch(4, Duration::from_secs(60))).expect("epoch 4");
        w4_flag.store(true, std::sync::atomic::Ordering::Release);
    });

    block_on(store.apply_delta(ClusterStateDelta::AdvanceSecurityEpoch { new_epoch: Some(2) }))
        .expect("advance to 2");
    t2.join().expect("waiter 2 done");
    assert!(w2_done.load(std::sync::atomic::Ordering::Acquire));
    assert!(!w4_done.load(std::sync::atomic::Ordering::Acquire));

    block_on(store.apply_delta(ClusterStateDelta::AdvanceSecurityEpoch { new_epoch: Some(4) }))
        .expect("advance to 4");
    t4.join().expect("waiter 4 done");
    assert!(w4_done.load(std::sync::atomic::Ordering::Acquire));
}

#[cfg(not(miri))]
mod wal_fs_tests {
    use std::fs::{self, OpenOptions};
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "quorix-meta-test-{prefix}-{}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn a_record_torn_across_sectors_is_cut_and_damage_before_a_record_is_not() {
        let dir = TempDir::new("torn-sectors");
        let wal_path = dir.path.join("metadata.qwal");
        let open = || {
            LocalWalMetadataStore::open_with_options(
                &wal_path,
                uuid(0xAB),
                "wal-cluster",
                Arc::new(SimClock::new(1000)),
            )
        };
        let store = open().expect("open");
        store
            .apply_delta_sync(create_index_delta(0x01, "alpha", IndexSettings::new(1, 0)))
            .expect("create alpha");
        let first = fs::metadata(&wal_path).expect("length").len() as usize;
        store
            .apply_delta_sync(create_index_delta(0x02, "beta", IndexSettings::new(1, 0)))
            .expect("create beta");
        drop(store);
        let whole = fs::read(&wal_path).expect("read");

        // A loss of power during an append: the file has its new length, the sector with most
        // of the header reads as zeros, and a later sector of the record is there.
        let mut torn = whole.clone();
        torn.extend_from_slice(b"QMWL\x01");
        torn.resize(whole.len() + 512, 0);
        torn.extend_from_slice(&[b'x'; 512]);
        fs::write(&wal_path, &torn).expect("write");
        let store = open().expect("the torn record is cut off");
        assert_eq!(store.current_state().index_count(), 2);
        assert_eq!(store.recovery_stats().truncated_tail_bytes, 1024);
        drop(store);

        // The same harm to a record that has a confirmed one behind it: nothing is cut.
        for damaged in [0, 12] {
            let mut bytes = whole.clone();
            bytes[damaged..damaged + 4].fill(0);
            assert!(damaged < first);
            fs::write(&wal_path, &bytes).expect("write");
            let err = open().expect_err("a record stands behind the damage");
            assert!(err.to_string().contains("metadata WAL"), "{err}");
            assert_eq!(fs::read(&wal_path).expect("read"), bytes, "left as it is");
        }
    }

    /// Settings with a value of `length` bytes, which sets the size of the record.
    fn noted(length: usize) -> IndexSettings {
        let mut settings = IndexSettings::new(1, 0);
        settings
            .extra
            .insert("index.note".to_owned(), "n".repeat(length));
        settings
    }

    /// Numbers that repeat from their seed.
    struct Numbers(u64);

    impl Numbers {
        fn below(&mut self, limit: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % limit.max(1) as u64) as usize
        }
    }

    /// A log against its model: the records that were confirmed. The last append is harmed as a
    /// loss of power harms it (any of its sectors lost, any shorter length), which leaves exactly
    /// the confirmed ones; a byte of an earlier record is damaged, which is refused or harmless.
    #[test]
    fn a_harmed_log_never_opens_with_fewer_records_than_were_confirmed() {
        const SECTOR: usize = 512;
        let dir = TempDir::new("harmed");
        let wal_path = dir.path.join("metadata.qwal");
        let open = || {
            LocalWalMetadataStore::open_with_options(
                &wal_path,
                uuid(0xAC),
                "wal-cluster",
                Arc::new(SimClock::new(1000)),
            )
        };
        let mut failures: Vec<String> = Vec::new();
        for seed in 1..=12_u64 {
            let mut numbers = Numbers(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let _ = fs::remove_file(&wal_path);
            let store = open().expect("open");
            let confirmed = 2 + numbers.below(3);
            let mut ends = vec![0];
            // What a record takes besides its note, learnt from the first one.
            let mut overhead = 0;
            for record in 0..=confirmed {
                let mut note = 1 + numbers.below(1800);
                // Every other log ends its confirmed records a few bytes before a sector, so
                // that the header of the next one lies over the boundary.
                if seed % 2 == 0 && record + 1 == confirmed {
                    let end = ends[record];
                    let gap = 1 + numbers.below(19);
                    note = (2 * SECTOR - gap - (end + overhead) % SECTOR) % SECTOR + SECTOR;
                }
                let settings = noted(note);
                store
                    .apply_delta_sync(create_index_delta(
                        record as u8 + 1,
                        &format!("index-{record}"),
                        settings,
                    ))
                    .expect("create");
                ends.push(fs::metadata(&wal_path).expect("length").len() as usize);
                if record == 0 {
                    overhead = ends[1] - note;
                }
            }
            drop(store);
            let whole = fs::read(&wal_path).expect("read");
            let synced = ends[confirmed];
            let records = |bytes: &[u8]| {
                fs::write(&wal_path, bytes).expect("write");
                open().map(|store| store.current_state().index_count())
            };

            let sectors: Vec<usize> = (synced / SECTOR..=(whole.len() - 1) / SECTOR).collect();
            for case in 0..120 {
                let length = synced + 1 + numbers.below(whole.len() - synced);
                let mut torn = whole.clone();
                for sector in &sectors {
                    if numbers.below(2) == 0 {
                        // What was there before: nothing, so zeros.
                        let from = (sector * SECTOR).max(synced);
                        let to = ((sector + 1) * SECTOR).min(torn.len());
                        torn[from..to].fill(0);
                    }
                }
                torn.truncate(if case % 2 == 0 { whole.len() } else { length });
                let expected = confirmed + usize::from(torn == whole);
                match records(&torn) {
                    Ok(found) if found == expected => {}
                    other => failures.push(format!("seed {seed} torn {case}: {other:?}")),
                }
            }
            // The last confirmed record is the end of the log without the next append.
            for case in 0..120 {
                let mut harmed = whole[..synced].to_vec();
                let at = numbers.below(ends[confirmed - 1]);
                harmed[at] ^= 1 << numbers.below(8);
                match records(&harmed) {
                    Ok(found) if found >= confirmed => {}
                    Err(_) => assert_eq!(fs::read(&wal_path).expect("read"), harmed),
                    Ok(found) => failures.push(format!(
                        "seed {seed} byte {at} case {case}: {found} of {confirmed}"
                    )),
                }
            }
        }
        let torn = failures.iter().filter(|f| f.contains(" torn ")).count();
        assert!(
            failures.is_empty(),
            "{} cases, {torn} of them torn last records; the first: {:?}",
            failures.len(),
            &failures[..failures.len().min(3)]
        );
    }

    /// What a failed append of a long record leaves behind a shorter one at the same place.
    #[test]
    fn the_rest_of_a_longer_record_behind_a_shorter_one_is_cut() {
        let dir = TempDir::new("leftover");
        let wal_path = dir.path.join("metadata.qwal");
        let write = |note: usize| {
            let _ = fs::remove_file(&wal_path);
            let store = LocalWalMetadataStore::open_with_options(
                &wal_path,
                uuid(0xAD),
                "wal-cluster",
                Arc::new(SimClock::new(1000)),
            )
            .expect("open");
            let settings = noted(note);
            store
                .apply_delta_sync(create_index_delta(0x01, "alpha", settings))
                .expect("create");
            drop(store);
            fs::read(&wal_path).expect("read")
        };
        let long = write(3000);
        let short = write(10);
        let mut left = short.clone();
        left.extend_from_slice(&long[short.len()..]);
        fs::write(&wal_path, &left).expect("write");
        let store = LocalWalMetadataStore::open_with_options(
            &wal_path,
            uuid(0xAD),
            "wal-cluster",
            Arc::new(SimClock::new(1000)),
        )
        .expect("the rest is no record");
        assert_eq!(store.current_state().index_count(), 1);
        assert_eq!(
            store.recovery_stats().truncated_tail_bytes as usize,
            long.len() - short.len()
        );
    }

    #[test]
    fn wal_restart_recovery_truncates_torn_tails_and_rejects_mid_file_corruption() {
        let dir = TempDir::new("recovery");
        let wal_path = dir.path.join("metadata.qwal");
        let cluster_uuid = uuid(0xAA);

        let expected_state = {
            let store = LocalWalMetadataStore::open_with_options(
                &wal_path,
                cluster_uuid,
                "wal-cluster",
                Arc::new(SimClock::new(1000)),
            )
            .expect("open fresh WAL");
            assert_eq!(store.recovery_stats(), WalRecoveryStats::default());
            assert_eq!(store.wal_path(), Some(wal_path.as_path()));

            store
                .apply_delta_sync(create_index_delta(0x01, "alpha", IndexSettings::new(2, 1)))
                .expect("create alpha");
            store
                .apply_delta_sync(create_index_delta(0x02, "beta", IndexSettings::new(1, 0)))
                .expect("create beta");

            let put = PutMappingDelta::new(
                uuid(0x01),
                vec![
                    DocMappingGroup::new(1, vec![FieldMapping::new("title", FieldType::Text)]),
                    DocMappingGroup::new(
                        2,
                        vec![
                            FieldMapping::new("ghost", FieldType::Double),
                            FieldMapping::new("title", FieldType::Long),
                        ],
                    ),
                ],
            );
            let put_out = store
                .apply_delta_sync(ClusterStateDelta::PutMappingDelta(put))
                .expect("put mapping");
            assert_eq!(put_out.rejected_groups.len(), 1);

            store
                .apply_delta_sync(ClusterStateDelta::UpdateSettings {
                    index_uuid: uuid(0x01),
                    update: IndexSettingsUpdate::default()
                        .with_number_of_replicas(2)
                        .with_total_fields_limit(500)
                        .with_refresh_interval_ms(250)
                        .set_extra("index.codec", "best_compression")
                        .set_extra("index.temp", "drop-me"),
                })
                .expect("update settings 1");
            store
                .apply_delta_sync(ClusterStateDelta::UpdateSettings {
                    index_uuid: uuid(0x01),
                    update: IndexSettingsUpdate::default()
                        .with_number_of_replicas(0)
                        .remove_extra("index.temp"),
                })
                .expect("update settings 2");
            store
                .apply_delta_sync(ClusterStateDelta::AdvanceSecurityEpoch { new_epoch: Some(7) })
                .expect("epoch 7");
            store
                .apply_delta_sync(ClusterStateDelta::DeleteIndex {
                    index_uuid: uuid(0x02),
                })
                .expect("delete beta");

            let snap = store.current_state();
            assert_eq!(snap.state_version, 7);
            assert_eq!(snap.security_epoch, 7);
            assert_eq!(snap.index_count(), 1);
            let alpha = snap.index_by_name("alpha").expect("alpha");
            assert_eq!(alpha.settings.number_of_replicas, 0);
            assert_eq!(alpha.settings.total_fields_limit, 500);
            assert_eq!(alpha.settings.refresh_interval_ms, 250);
            assert_eq!(
                alpha.settings.extra.get("index.codec").map(String::as_str),
                Some("best_compression")
            );
            assert!(!alpha.settings.extra.contains_key("index.temp"));
            assert_eq!(alpha.shards.len(), 2);
            assert!(alpha.shards.iter().all(|s| s.primary));
            assert!(alpha.mapping.get_field("title").is_some());
            assert!(alpha.mapping.get_field("ghost").is_none());
            snap
        };

        let clean_len = fs::metadata(&wal_path).expect("wal metadata").len();

        // Case 1: torn trailing non-magic garbage (7 bytes).
        {
            let mut f = OpenOptions::new()
                .append(true)
                .open(&wal_path)
                .expect("open");
            f.write_all(b"partial").expect("write garbage");
            f.sync_all().expect("sync");
        }
        {
            let reopened = LocalWalMetadataStore::open_with_options(
                &wal_path,
                cluster_uuid,
                "wal-cluster",
                Arc::new(SimClock::new(2000)),
            )
            .expect("reopen after garbage tail");
            assert_eq!(
                reopened.recovery_stats(),
                WalRecoveryStats {
                    replayed_records: 7,
                    truncated_tail_bytes: 7,
                }
            );
            assert_eq!(reopened.current_state(), expected_state);
            assert_eq!(fs::metadata(&wal_path).expect("len").len(), clean_len);
        }

        // Case 2: torn trailing valid header claiming 128 bytes payload, only 5 bytes present.
        {
            let mut f = OpenOptions::new()
                .append(true)
                .open(&wal_path)
                .expect("open");
            let mut header = [0u8; 20];
            header[0..4].copy_from_slice(b"QMWL");
            header[4..6].copy_from_slice(&1u16.to_le_bytes());
            header[8..12].copy_from_slice(&128u32.to_le_bytes());
            f.write_all(&header).expect("write header");
            f.write_all(b"12345").expect("write partial payload");
            f.sync_all().expect("sync");
        }
        {
            let reopened = LocalWalMetadataStore::open_with_options(
                &wal_path,
                cluster_uuid,
                "wal-cluster",
                Arc::new(SimClock::new(3000)),
            )
            .expect("reopen after torn payload");
            assert_eq!(
                reopened.recovery_stats(),
                WalRecoveryStats {
                    replayed_records: 7,
                    truncated_tail_bytes: 25,
                }
            );
            assert_eq!(reopened.current_state(), expected_state);
            assert_eq!(fs::metadata(&wal_path).expect("len").len(), clean_len);
        }

        // Case 3: corrupted final record checksum at EOF is truncated cleanly.
        {
            let mut f = OpenOptions::new()
                .append(true)
                .open(&wal_path)
                .expect("open");
            let mut header = [0u8; 20];
            header[0..4].copy_from_slice(b"QMWL");
            header[4..6].copy_from_slice(&1u16.to_le_bytes());
            header[8..12].copy_from_slice(&4u32.to_le_bytes());
            header[12..20].copy_from_slice(&0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes());
            f.write_all(&header).expect("write header");
            f.write_all(b"boom").expect("write bad payload");
            f.sync_all().expect("sync");
        }
        let state_after_append = {
            let reopened = LocalWalMetadataStore::open_with_options(
                &wal_path,
                cluster_uuid,
                "wal-cluster",
                Arc::new(SimClock::new(4000)),
            )
            .expect("reopen after torn checksum tail");
            assert_eq!(
                reopened.recovery_stats(),
                WalRecoveryStats {
                    replayed_records: 7,
                    truncated_tail_bytes: 24,
                }
            );
            assert_eq!(reopened.current_state(), expected_state);
            assert_eq!(fs::metadata(&wal_path).expect("len").len(), clean_len);

            // Verify continued writes persist cleanly after truncation.
            reopened
                .apply_delta_sync(ClusterStateDelta::AdvanceSecurityEpoch { new_epoch: None })
                .expect("epoch 8");
            reopened.current_state()
        };
        assert_eq!(state_after_append.security_epoch, 8);
        assert_eq!(state_after_append.state_version, 8);

        let reopened_final = LocalWalMetadataStore::open_with_options(
            &wal_path,
            cluster_uuid,
            "wal-cluster",
            Arc::new(SimClock::new(5000)),
        )
        .expect("final reopen");
        assert_eq!(
            reopened_final.recovery_stats(),
            WalRecoveryStats {
                replayed_records: 8,
                truncated_tail_bytes: 0,
            }
        );
        assert_eq!(reopened_final.current_state(), state_after_append);
        drop(reopened_final);

        // Case 4: mid-file corruption inside the first committed record fails hard.
        {
            let mut f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&wal_path)
                .expect("open for flip");
            f.seek(SeekFrom::Start(21)).expect("seek into payload 1");
            let mut byte = [0u8; 1];
            f.read_exact(&mut byte).expect("read byte");
            byte[0] ^= 0xFF;
            f.seek(SeekFrom::Start(21)).expect("seek back");
            f.write_all(&byte).expect("write flipped byte");
            f.sync_all().expect("sync");
        }
        let err = LocalWalMetadataStore::open_with_options(
            &wal_path,
            cluster_uuid,
            "wal-cluster",
            Arc::new(SimClock::new(6000)),
        )
        .expect_err("mid-file corruption must fail");
        assert!(
            matches!(err, QuorixError::StorageCorruption { .. }),
            "expected StorageCorruption, got {err:?}"
        );
    }
}

#[test]
fn dynamic_mapping_mode_serde_and_legacy_metadata_defaults() {
    let cases = [
        ("true", DynamicMappingMode::True),
        ("false", DynamicMappingMode::False),
        (r#""true""#, DynamicMappingMode::True),
        (r#""false""#, DynamicMappingMode::False),
        (r#""strict""#, DynamicMappingMode::Strict),
    ];
    for (input, expected) in cases {
        let parsed: DynamicMappingMode = serde_json::from_str(input).expect("valid dynamic mode");
        assert_eq!(parsed, expected, "input={input}");
    }
    assert_eq!(
        serde_json::to_string(&DynamicMappingMode::True).expect("ser true"),
        r#""true""#
    );
    assert_eq!(
        serde_json::to_string(&DynamicMappingMode::False).expect("ser false"),
        r#""false""#
    );
    assert_eq!(
        serde_json::to_string(&DynamicMappingMode::Strict).expect("ser strict"),
        r#""strict""#
    );

    for invalid in [
        r#""TRUE""#,
        r#""False""#,
        r#""Strict""#,
        r#""runtime""#,
        "123",
        "null",
        "[]",
        "{}",
    ] {
        assert!(
            serde_json::from_str::<DynamicMappingMode>(invalid).is_err(),
            "expected error for {invalid}"
        );
    }

    let legacy_field_json = r#"{"name":"title","field_type":"text","indexed":true,"doc_values":false,"stored":false,"multi_valued":false,"sub_fields":{}}"#;
    let legacy_field: FieldMapping =
        serde_json::from_str(legacy_field_json).expect("legacy FieldMapping");
    assert_eq!(legacy_field.ignore_above, None);
    assert_eq!(legacy_field.analyzer, None);
    assert_eq!(legacy_field.dynamic, None);
    assert_eq!(legacy_field.enabled, None);
    assert_eq!(legacy_field.coerce, None);
    assert_eq!(legacy_field.ignore_malformed, None);

    let legacy_index_json = r#"{"version":3,"fields":{"title":{"name":"title","field_type":"text","indexed":true,"doc_values":false,"stored":false,"multi_valued":false}}}"#;
    let legacy_index: IndexMapping =
        serde_json::from_str(legacy_index_json).expect("legacy IndexMapping");
    assert_eq!(legacy_index.version, 3);
    assert_eq!(legacy_index.dynamic, DynamicMappingMode::True);
    assert!(legacy_index.date_detection);
    assert!(!legacy_index.numeric_detection);
    assert!(legacy_index.get_field_path("title").is_some());
    assert!(legacy_index.get_field_path("").is_none());
    assert!(legacy_index.get_field_path("title.").is_none());
}

#[test]
fn metadata_merge_enforces_immutable_analyzer_and_enabled_and_preserves_index_flags() {
    let store = LocalWalMetadataStore::in_memory(uuid(1), "merge-meta");
    let idx = uuid(0x77);
    let initial_mapping = IndexMapping::new()
        .with_dynamic(DynamicMappingMode::Strict)
        .with_date_detection(false)
        .with_numeric_detection(true);
    store
        .apply_delta_sync(ClusterStateDelta::CreateIndex {
            uuid: idx,
            name: "articles".to_owned(),
            settings: IndexSettings::new(1, 0),
            mapping: initial_mapping,
            shards: Vec::new(),
            primary_terms: Vec::new(),
        })
        .expect("create articles");

    let seed = PutMappingDelta::new(
        idx,
        vec![DocMappingGroup::new(
            1,
            vec![
                FieldMapping::new("body", FieldType::Text),
                FieldMapping::new("title", FieldType::Text).with_analyzer("english"),
                FieldMapping::new("meta", FieldType::Object).with_enabled(true),
                FieldMapping::new("tag", FieldType::Keyword).with_ignore_above(128),
                FieldMapping::new("count", FieldType::Long).with_coerce(true),
            ],
        )],
    );
    let seed_out = store
        .apply_delta_sync(ClusterStateDelta::PutMappingDelta(seed))
        .expect("seed mapping");
    assert!(seed_out.rejected_groups.is_empty());

    let meta = store
        .current_state()
        .index_by_uuid(&idx)
        .cloned()
        .expect("articles");
    assert_eq!(meta.mapping.dynamic, DynamicMappingMode::Strict);
    assert!(!meta.mapping.date_detection);
    assert!(meta.mapping.numeric_detection);

    // Changing implicit "standard" analyzer to "whitespace" fails.
    let bad_std = PutMappingDelta::new(
        idx,
        vec![DocMappingGroup::new(
            2,
            vec![FieldMapping::new("body", FieldType::Text).with_analyzer("whitespace")],
        )],
    );
    let out = store
        .apply_delta_sync(ClusterStateDelta::PutMappingDelta(bad_std))
        .expect("bad std");
    assert_eq!(out.rejected_groups.len(), 1);
    assert!(matches!(
        &out.rejected_groups[0].reason,
        MappingRejectionReason::IncompatibleParameters { field, detail }
            if field == "body" && detail.contains("analyzer")
    ));

    // Changing "english" analyzer to "standard" fails.
    let bad_eng = PutMappingDelta::new(
        idx,
        vec![DocMappingGroup::new(
            3,
            vec![FieldMapping::new("title", FieldType::Text).with_analyzer("standard")],
        )],
    );
    let out = store
        .apply_delta_sync(ClusterStateDelta::PutMappingDelta(bad_eng))
        .expect("bad eng");
    assert_eq!(out.rejected_groups.len(), 1);
    assert!(matches!(
        &out.rejected_groups[0].reason,
        MappingRejectionReason::IncompatibleParameters { field, detail }
            if field == "title" && detail.contains("analyzer")
    ));

    // Changing object enabled from true to false fails.
    let bad_enabled = PutMappingDelta::new(
        idx,
        vec![DocMappingGroup::new(
            4,
            vec![FieldMapping::new("meta", FieldType::Object).with_enabled(false)],
        )],
    );
    let out = store
        .apply_delta_sync(ClusterStateDelta::PutMappingDelta(bad_enabled))
        .expect("bad enabled");
    assert_eq!(out.rejected_groups.len(), 1);
    assert!(matches!(
        &out.rejected_groups[0].reason,
        MappingRejectionReason::IncompatibleParameters { field, detail }
            if field == "meta" && detail.contains("enabled")
    ));

    // Omitting analyzer preserves "english" while adding a sub-field; updatable params update.
    let updates = PutMappingDelta::new(
        idx,
        vec![DocMappingGroup::new(
            5,
            vec![
                FieldMapping::new("title", FieldType::Text).with_sub_field(
                    FieldMapping::new("keyword", FieldType::Keyword).with_ignore_above(256),
                ),
                FieldMapping::new("tag", FieldType::Keyword).with_ignore_above(512),
                FieldMapping::new("meta", FieldType::Object)
                    .with_dynamic(DynamicMappingMode::False),
                FieldMapping::new("count", FieldType::Long)
                    .with_coerce(false)
                    .with_ignore_malformed(true),
            ],
        )],
    );
    let out = store
        .apply_delta_sync(ClusterStateDelta::PutMappingDelta(updates))
        .expect("apply updates");
    assert!(out.rejected_groups.is_empty());

    let updated = store
        .current_state()
        .index_by_uuid(&idx)
        .cloned()
        .expect("articles");
    assert_eq!(updated.mapping.dynamic, DynamicMappingMode::Strict);
    assert!(!updated.mapping.date_detection);
    assert!(updated.mapping.numeric_detection);
    let title = updated.mapping.get_field("title").expect("title");
    assert_eq!(title.analyzer.as_deref(), Some("english"));
    assert_eq!(
        updated
            .mapping
            .get_field_path("title.keyword")
            .and_then(|f| f.ignore_above),
        Some(256)
    );
    assert_eq!(
        updated
            .mapping
            .get_field("tag")
            .and_then(|f| f.ignore_above),
        Some(512)
    );
    assert_eq!(
        updated.mapping.get_field("meta").and_then(|f| f.dynamic),
        Some(DynamicMappingMode::False)
    );
    let count = updated.mapping.get_field("count").expect("count");
    assert_eq!(count.coerce, Some(false));
    assert_eq!(count.ignore_malformed, Some(true));
}

#[cfg(not(miri))]
#[test]
fn ingest_pipeline_wal_roundtrip_and_wildcard_delete() {
    let dir = std::env::temp_dir().join(format!("quorix_ingest_meta_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let wal_path = dir.join("metadata.wal");
    let cluster_uuid = uuid(0x42);

    {
        let store = LocalWalMetadataStore::open_with_options(
            &wal_path,
            cluster_uuid,
            "ingest-cluster",
            Arc::new(SimClock::new(1000)),
        )
        .expect("open wal");

        block_on(store.apply_delta(ClusterStateDelta::PutIngestPipeline(
            IngestPipelineMetadata {
                id: "logs-a".to_owned(),
                description: Some("first".to_owned()),
                version: Some(1),
                definition_json:
                    r#"{"description":"first","version":1,"processors":[]}"#.to_owned(),
            },
        )))
        .expect("put logs-a");
        block_on(store.apply_delta(ClusterStateDelta::PutIngestPipeline(
            IngestPipelineMetadata {
                id: "logs-b".to_owned(),
                description: None,
                version: None,
                definition_json: r#"{"processors":[]}"#.to_owned(),
            },
        )))
        .expect("put logs-b");
        block_on(store.apply_delta(ClusterStateDelta::PutIngestPipeline(
            IngestPipelineMetadata {
                id: "metrics".to_owned(),
                description: None,
                version: None,
                definition_json: r#"{"processors":[]}"#.to_owned(),
            },
        )))
        .expect("put metrics");
    }

    {
        let reopened = LocalWalMetadataStore::open_with_options(
            &wal_path,
            cluster_uuid,
            "ingest-cluster",
            Arc::new(SimClock::new(2000)),
        )
        .expect("reopen wal");
        let st = reopened.current_state();
        assert_eq!(st.ingest_pipelines.len(), 3);
        assert_eq!(
            st.ingest_pipeline("logs-a")
                .and_then(|p| p.description.as_deref()),
            Some("first")
        );
        assert!(
            block_on(
                reopened.apply_delta(ClusterStateDelta::DeleteIngestPipeline {
                    id: "logs-*".to_owned(),
                })
            )
            .is_ok()
        );
        let st2 = reopened.current_state();
        assert_eq!(st2.ingest_pipelines.len(), 1);
        assert!(st2.ingest_pipeline("metrics").is_some());
        assert!(
            block_on(
                reopened.apply_delta(ClusterStateDelta::DeleteIngestPipeline {
                    id: "missing".to_owned(),
                })
            )
            .is_err()
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ingest_pipeline_in_memory_put_and_wildcard_delete() {
    let store = LocalWalMetadataStore::in_memory_with_options(
        uuid(0x43),
        "ingest-miri",
        Arc::new(SimClock::new(1000)),
    );

    block_on(store.apply_delta(ClusterStateDelta::PutIngestPipeline(
        IngestPipelineMetadata {
            id: "logs-a".to_owned(),
            description: Some("first".to_owned()),
            version: Some(1),
            definition_json: r#"{"description":"first","version":1,"processors":[]}"#.to_owned(),
        },
    )))
    .expect("put logs-a");
    block_on(store.apply_delta(ClusterStateDelta::PutIngestPipeline(
        IngestPipelineMetadata {
            id: "logs-b".to_owned(),
            description: None,
            version: None,
            definition_json: r#"{"processors":[]}"#.to_owned(),
        },
    )))
    .expect("put logs-b");
    block_on(store.apply_delta(ClusterStateDelta::PutIngestPipeline(
        IngestPipelineMetadata {
            id: "metrics".to_owned(),
            description: None,
            version: None,
            definition_json: r#"{"processors":[]}"#.to_owned(),
        },
    )))
    .expect("put metrics");

    let st = store.current_state();
    assert_eq!(st.ingest_pipelines.len(), 3);
    assert_eq!(
        st.ingest_pipeline("logs-a")
            .and_then(|p| p.description.as_deref()),
        Some("first")
    );
    assert!(
        block_on(store.apply_delta(ClusterStateDelta::DeleteIngestPipeline {
            id: "logs-*".to_owned(),
        }))
        .is_ok()
    );
    let st2 = store.current_state();
    assert_eq!(st2.ingest_pipelines.len(), 1);
    assert!(st2.ingest_pipeline("metrics").is_some());
    assert!(
        block_on(store.apply_delta(ClusterStateDelta::DeleteIngestPipeline {
            id: "missing".to_owned(),
        }))
        .is_err()
    );
}
