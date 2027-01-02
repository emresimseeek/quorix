//! Two engines in one process: the hook of the primary hands every batch to the copy directly.
//! Both must end with the same ids, versions, sequence numbers, terms and sources.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use quorix_common::{IndexUuid, QuorixError, QuorixResult, ReplicationFault};
use quorix_http::SingleNodeEngine;
use quorix_http::engine::{UpdateRequest, WriteOptions};
use quorix_http::replication::{
    CopyFailure, OpBatch, ReplicatedOp, ReplicationHook, ShardAck, WritePermit,
};
use quorix_query::parse_query_dsl;
use quorix_search::SearchRequest;

const MAPPING: &[u8] =
    br#"{"mappings":{"properties":{"n":{"type":"long"},"t":{"type":"keyword"}}}}"#;

#[derive(Clone, Copy)]
enum Delivery {
    /// One call per batch.
    Plain,
    /// Every batch twice.
    Twice,
    /// One call per operation, last operation first.
    ReversedSingles,
}

struct DirectHook {
    copy: Arc<SingleNodeEngine>,
    copy_uuid: IndexUuid,
    delivery: Delivery,
    calls: AtomicU64,
}

impl ReplicationHook for DirectHook {
    fn begin_write(
        &self,
        _uuid: &IndexUuid,
        _index: &str,
        _wait: Option<&str>,
    ) -> QuorixResult<WritePermit> {
        Ok(WritePermit {
            term: 1,
            guard: Box::new(()),
        })
    }

    fn replicate(&self, batch: OpBatch) -> QuorixResult<ShardAck> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let apply = |ops: Vec<ReplicatedOp>| {
            self.copy
                .apply_replicated_ops(&self.copy_uuid, batch.primary_term, ops, batch.refresh)
        };
        let result = match self.delivery {
            Delivery::Plain => apply(batch.ops).map(|_| ()),
            Delivery::Twice => apply(batch.ops.clone())
                .and_then(|_| apply(batch.ops))
                .map(|_| ()),
            Delivery::ReversedSingles => batch
                .ops
                .into_iter()
                .rev()
                .try_for_each(|op| apply(vec![op]).map(|_| ())),
        };
        Ok(match result {
            Ok(()) => ShardAck {
                total: 2,
                successful: 2,
                failed: Vec::new(),
            },
            Err(error) => ShardAck {
                total: 2,
                successful: 1,
                failed: vec![CopyFailure {
                    node: "copy".to_owned(),
                    error,
                    primary: false,
                }],
            },
        })
    }
}

struct Pair {
    primary: Arc<SingleNodeEngine>,
    copy: Arc<SingleNodeEngine>,
    primary_uuid: IndexUuid,
    copy_uuid: IndexUuid,
}

fn pair(delivery: Delivery) -> Pair {
    pair_with(MAPPING, delivery)
}

fn pair_with(mapping: &[u8], delivery: Delivery) -> Pair {
    let primary = quorix_http::new_engine().expect("primary engine");
    let copy = quorix_http::new_engine().expect("copy engine");
    let primary_uuid = primary
        .create_index("idx", mapping)
        .expect("primary index")
        .uuid;
    let copy_uuid = copy.create_index("idx", mapping).expect("copy index").uuid;
    primary
        .set_replication_hook(Arc::new(DirectHook {
            copy: Arc::clone(&copy),
            copy_uuid,
            delivery,
            calls: AtomicU64::new(0),
        }))
        .expect("hook");
    Pair {
        primary,
        copy,
        primary_uuid,
        copy_uuid,
    }
}

fn source(n: u64) -> Vec<u8> {
    format!(r#"{{"n":{n},"t":"v{}"}}"#, n % 7).into_bytes()
}

/// Small deterministic generator so the runs repeat exactly.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, bound: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % bound
    }
}

fn run_ops(engine: &SingleNodeEngine, seed: u64, count: u64, ids: u64) {
    let mut rng = Lcg(seed);
    for step in 0..count {
        let id = format!("d{}", rng.next(ids));
        let plain = WriteOptions::default();
        // Failed writes (create on an existing id) must not leave a hole on the copy.
        let _ = match rng.next(5) {
            0 | 1 => engine
                .index_doc("idx", Some(&id), &source(step), &plain)
                .map(|_| ()),
            2 => engine
                .index_doc(
                    "idx",
                    Some(&id),
                    &source(step),
                    &WriteOptions {
                        create_only: true,
                        ..WriteOptions::default()
                    },
                )
                .map(|_| ()),
            3 => engine
                .index_doc(
                    "idx",
                    Some(&id),
                    &source(step),
                    &WriteOptions {
                        version: Some(1_000 + step),
                        version_type: Some("external".to_owned()),
                        ..WriteOptions::default()
                    },
                )
                .map(|_| ()),
            _ => engine.delete_doc("idx", &id, &plain).map(|_| ()),
        };
    }
}

fn assert_same(pair: &Pair, ids: u64) {
    for i in 0..ids {
        let id = format!("d{i}");
        let a = pair
            .primary
            .get_doc("idx", &id, true, false)
            .expect("primary get");
        let b = pair
            .copy
            .get_doc("idx", &id, true, false)
            .expect("copy get");
        match (a, b) {
            (None, None) => {}
            (Some(a), Some(b)) => {
                assert_eq!(
                    (a.version, a.seq_no, a.primary_term, &a.source),
                    (b.version, b.seq_no, b.primary_term, &b.source),
                    "document {id}"
                );
            }
            (a, b) => panic!(
                "document {id} differs: {:?} vs {:?}",
                a.is_some(),
                b.is_some()
            ),
        }
    }
    let p = pair
        .primary
        .checkpoints(&pair.primary_uuid)
        .expect("primary checkpoints");
    let c = pair
        .copy
        .checkpoints(&pair.copy_uuid)
        .expect("copy checkpoints");
    assert_eq!(p.max_seq_no, c.max_seq_no);
    assert_eq!(c.local, c.max_seq_no, "copy checkpoint is contiguous");
    assert_eq!(p.local, p.max_seq_no);
}

#[test]
fn copy_equals_primary_for_every_delivery() {
    for (seed, delivery) in [Delivery::Plain, Delivery::Twice, Delivery::ReversedSingles]
        .into_iter()
        .enumerate()
    {
        let pair = pair(delivery);
        run_ops(&pair.primary, 7 + seed as u64, 300, 20);
        assert_same(&pair, 20);
    }
}

#[test]
fn parallel_writers_end_equal() {
    let pair = pair(Delivery::Plain);
    std::thread::scope(|scope| {
        for t in 0..4_u64 {
            let primary = Arc::clone(&pair.primary);
            scope.spawn(move || run_ops(&primary, 100 + t, 150, 12));
        }
    });
    assert_same(&pair, 12);
}

#[test]
fn copy_survives_updates_and_refresh_flag() {
    let pair = pair(Delivery::Plain);
    let refresh = WriteOptions {
        refresh: quorix_http::engine::RefreshPolicy::Immediate,
        ..WriteOptions::default()
    };
    pair.primary
        .index_doc("idx", Some("d0"), &source(1), &refresh)
        .expect("index");
    pair.primary
        .index_doc("idx", Some("d0"), &source(2), &WriteOptions::default())
        .expect("reindex");
    pair.primary
        .delete_doc("idx", "d0", &WriteOptions::default())
        .expect("delete");
    assert_same(&pair, 1);
}

/// The copy keeps the routing and the parent of a join document, also after an update without
/// routing, before and after the refresh.
#[test]
fn copy_keeps_routing_and_parents_of_join_documents() {
    let pair = pair_with(
        br#"{"mappings":{"properties":{"n":{"type":"long"},"rel":{"type":"join","relations":{"q":"a"}}}}}"#,
        Delivery::Plain,
    );
    let routed = WriteOptions {
        routing: Some("p".to_owned()),
        ..WriteOptions::default()
    };
    pair.primary
        .index_doc(
            "idx",
            Some("p"),
            br#"{"rel":"q"}"#,
            &WriteOptions::default(),
        )
        .expect("parent");
    for id in ["d0", "d1"] {
        let child = br#"{"rel":{"name":"a","parent":"p"},"n":1}"#;
        pair.primary
            .index_doc("idx", Some(id), child, &routed)
            .expect("child");
    }
    let patch = UpdateRequest {
        doc: Some(br#"{"n":2}"#.to_vec().into()),
        ..UpdateRequest::default()
    };
    pair.primary
        .update_doc("idx", "d1", &patch, &WriteOptions::default())
        .expect("update");
    let children = SearchRequest::new(
        "idx",
        parse_query_dsl(r#"{"parent_id":{"type":"a","id":"p"}}"#).expect("query"),
    );
    for refreshed in [false, true] {
        for engine in [&pair.primary, &pair.copy] {
            if refreshed {
                engine.refresh_index("idx").expect("refresh");
            }
            for id in ["d0", "d1"] {
                let doc = engine
                    .get_doc("idx", id, true, false)
                    .expect("get")
                    .expect("document");
                assert_eq!(doc.routing.as_deref(), Some("p"), "{id}, {refreshed}");
            }
            if refreshed {
                let found = engine
                    .search(&["idx".to_owned()], &children)
                    .expect("search");
                assert_eq!(found.response.hits.len(), 2);
            }
        }
    }
    assert_same(&pair, 2);
}

#[test]
fn promotion_fills_holes_and_rejects_old_term() {
    let pair = pair(Delivery::Plain);
    run_ops(&pair.primary, 5, 60, 8);
    let max = pair
        .primary
        .checkpoints(&pair.primary_uuid)
        .expect("cp")
        .max_seq_no;
    // A copy that missed the middle of the history: only the last operation arrives.
    let fresh = quorix_http::new_engine().expect("engine");
    let uuid = fresh.create_index("idx", MAPPING).expect("index").uuid;
    let last: Vec<ReplicatedOp> = pair
        .primary
        .ops_above(&pair.primary_uuid, max - 1)
        .expect("ops");
    assert_eq!(last.len(), 1);
    let got = fresh
        .apply_replicated_ops(&uuid, 1, last, false)
        .expect("apply");
    assert_eq!(got.max_seq_no, max);
    assert!(got.local_checkpoint < max, "holes keep the checkpoint back");

    fresh.set_primary_term(&uuid, 2).expect("term");
    let filled = fresh.fill_gaps(&uuid, 2).expect("fill");
    let seen: BTreeSet<u64> = filled.iter().map(|op| op.seq_no).collect();
    assert_eq!(seen.len(), filled.len());
    let cp = fresh.checkpoints(&uuid).expect("cp");
    assert_eq!(cp.local, cp.max_seq_no);
    assert_eq!(cp.primary_term, 2);

    let err = fresh
        .apply_replicated_ops(&uuid, 1, Vec::new(), false)
        .expect_err("old primary");
    assert!(matches!(
        err,
        QuorixError::Replication {
            fault: ReplicationFault::StalePrimaryTerm { .. },
            ..
        }
    ));
}

#[test]
fn global_checkpoint_only_rises_and_stays_below_local() {
    let pair = pair(Delivery::Plain);
    run_ops(&pair.primary, 9, 30, 5);
    let local = pair.copy.checkpoints(&pair.copy_uuid).expect("cp").local;
    pair.copy
        .set_global_checkpoint(&pair.copy_uuid, local + 50)
        .expect("set");
    assert!(pair.copy.checkpoints(&pair.copy_uuid).expect("cp").global <= local);
    let before = pair.copy.checkpoints(&pair.copy_uuid).expect("cp").global;
    pair.copy
        .set_global_checkpoint(&pair.copy_uuid, 0)
        .expect("set");
    assert_eq!(
        pair.copy.checkpoints(&pair.copy_uuid).expect("cp").global,
        before
    );
}

/// Accepts every write and sends nothing: only makes an engine keep its operations.
struct KeepOnly;

impl ReplicationHook for KeepOnly {
    fn begin_write(
        &self,
        _uuid: &IndexUuid,
        _index: &str,
        _wait: Option<&str>,
    ) -> QuorixResult<WritePermit> {
        Ok(WritePermit {
            term: 1,
            guard: Box::new(()),
        })
    }

    fn replicate(&self, _batch: OpBatch) -> QuorixResult<ShardAck> {
        Ok(ShardAck::single())
    }
}

#[test]
fn copy_keeps_the_same_operations_as_the_primary_for_every_delivery() {
    for (seed, delivery) in [Delivery::Plain, Delivery::Twice, Delivery::ReversedSingles]
        .into_iter()
        .enumerate()
    {
        let pair = pair(delivery);
        pair.copy
            .set_replication_hook(Arc::new(KeepOnly))
            .expect("hook");
        run_ops(&pair.primary, 21 + seed as u64, 200, 10);
        let primary_ops = pair.primary.ops_above(&pair.primary_uuid, -1).expect("ops");
        let copy_ops = pair.copy.ops_above(&pair.copy_uuid, -1).expect("ops");
        assert!(!primary_ops.is_empty());
        assert_eq!(primary_ops, copy_ops);
    }
}

/// Persistence double that reports an in-memory async WAL floor without changing real disk IO.
struct AsyncFloorPersistence {
    floor: std::sync::atomic::AtomicI64,
}

impl AsyncFloorPersistence {
    fn new(floor: i64) -> Self {
        Self {
            floor: std::sync::atomic::AtomicI64::new(floor),
        }
    }
}

impl quorix_http::engine::NodePersistence for AsyncFloorPersistence {
    fn on_index_created(&self, _index: &str, _key: quorix_common::ShardKey) -> QuorixResult<()> {
        Ok(())
    }

    fn on_index_deleted(&self, _index: &str, _key: quorix_common::ShardKey) -> QuorixResult<()> {
        Ok(())
    }

    fn on_wal_record(
        &self,
        _index: &str,
        _key: quorix_common::ShardKey,
        _expected_epoch: u64,
        _op: &quorix_http::engine::WalOp<'_>,
    ) -> QuorixResult<()> {
        Ok(())
    }

    fn async_wal_floor(&self, _key: quorix_common::ShardKey) -> Option<i64> {
        let floor = self.floor.load(Ordering::Acquire);
        (floor >= 0).then_some(floor)
    }

    fn on_segment_flushed(
        &self,
        _index: &str,
        _key: quorix_common::ShardKey,
        _expected_epoch: u64,
        _ulid: quorix_common::SegmentUlid,
        _doc_count: u32,
        _qseg_bytes: &[u8],
        _file_xxh3_128: u128,
        _active_segments: &[(quorix_common::SegmentUlid, u32, u64, u128)],
        _max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        Ok(())
    }

    fn on_segments_replaced(
        &self,
        _index: &str,
        _key: quorix_common::ShardKey,
        _expected_epoch: u64,
        _active_segments: &[(quorix_common::SegmentUlid, u32, u64, u128)],
        _max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        Ok(())
    }
}

struct TermHook(AtomicU64);

impl ReplicationHook for TermHook {
    fn begin_write(
        &self,
        _uuid: &IndexUuid,
        _index: &str,
        _wait: Option<&str>,
    ) -> QuorixResult<WritePermit> {
        Ok(WritePermit {
            term: self.0.load(Ordering::Acquire),
            guard: Box::new(()),
        })
    }

    fn replicate(&self, _batch: OpBatch) -> QuorixResult<ShardAck> {
        Ok(ShardAck::single())
    }
}

fn index_op(seq_no: u64, term: u64, version: u64, id: &str, n: u64) -> ReplicatedOp {
    ReplicatedOp {
        seq_no,
        primary_term: term,
        version,
        id: id.to_owned(),
        kind: quorix_http::OpKind::Index {
            source: quorix_http::Bytes::from(format!(r#"{{"n":{n}}}"#)),
            routing: None,
        },
    }
}

/// Deterministic `a-d` scenario: A lost seq 0..=1 while B kept them and even saw global=1.
/// Pulling from A's own local checkpoint and raising `next_seq_no` above B's `max_seq_no`
/// prevents term 2 from reusing seq 0..=1 and diverging permanently.
#[test]
fn promotion_pulls_from_own_local_and_raises_next_seq_no_above_peer() {
    let a = quorix_http::new_engine().expect("engine a");
    let b = quorix_http::new_engine().expect("engine b");
    let a_uuid = a.create_index("idx", MAPPING).expect("idx a").uuid;
    let b_uuid = b.create_index("idx", MAPPING).expect("idx b").uuid;
    let hook_a = Arc::new(TermHook(AtomicU64::new(1)));
    a.set_replication_hook(Arc::clone(&hook_a) as Arc<dyn ReplicationHook>)
        .expect("hook a");
    b.set_replication_hook(Arc::new(KeepOnly)).expect("hook b");
    let a_key = quorix_common::ShardKey::whole(a_uuid);
    let b_key = quorix_common::ShardKey::whole(b_uuid);

    // Both copies share seq 0 (global=0). B additionally holds term-1 ops 1 (500058) and
    // 2 (4751) that A lost from its WAL before crash (still retained on B).
    let shared = index_op(0, 1, 1, "seed", 1);
    a.apply_replicated_ops(&a_uuid, 1, vec![shared.clone()], true)
        .expect("seed a");
    b.apply_replicated_ops(
        &b_uuid,
        1,
        vec![
            shared,
            index_op(1, 1, 1, "500058", 10),
            index_op(2, 1, 1, "4751", 20),
        ],
        true,
    )
    .expect("apply on b");
    a.set_global_checkpoint(&a_uuid, 0).expect("global a");
    b.set_global_checkpoint(&b_uuid, 0).expect("global b");

    // Promote A to term 2: raise term on both, pull from A's OWN local (0), raise next_seq_no.
    a.set_primary_term(&a_uuid, 2).expect("term a");
    b.set_primary_term(&b_uuid, 2).expect("term b");
    hook_a.0.store(2, Ordering::Release);
    let a_cp = a.checkpoints_of(a_key).expect("cp a");
    let b_cp = b.checkpoints_of(b_key).expect("cp b");
    assert_eq!(a_cp.local, 0);
    assert_eq!(b_cp.max_seq_no, 2);

    let pulled = b.ops_above_of(b_key, a_cp.local).expect("pull from b");
    assert_eq!(pulled.len(), 2);
    a.apply_replicated_ops_with_mode(a_key, 2, pulled, false, true)
        .expect("apply pulled");
    a.raise_next_seq_no_of(
        a_key,
        u64::try_from(b_cp.max_seq_no)
            .unwrap_or(0)
            .saturating_add(1),
    )
    .expect("raise next seq");

    // Write new docs on A (must get seq 3 and 4, never reusing 1 and 2).
    let w1 = a
        .index_doc(
            "idx",
            Some("500059"),
            br#"{"n":30}"#,
            &WriteOptions::default(),
        )
        .expect("write 500059");
    let w2 = a
        .index_doc(
            "idx",
            Some("2633"),
            br#"{"n":40}"#,
            &WriteOptions::default(),
        )
        .expect("write 2633");
    assert_eq!(w1.seq_no, 3);
    assert_eq!(w2.seq_no, 4);
    assert_eq!(w1.primary_term, 2);
    assert_eq!(w2.primary_term, 2);

    let resend = a.ops_above_of(a_key, b_cp.local).expect("resend");
    b.apply_replicated_ops_with_mode(b_key, 2, resend, true, true)
        .expect("apply resend");
    a.refresh_index("idx").expect("refresh a");

    for id in ["seed", "500058", "4751", "500059", "2633"] {
        let da = a
            .get_doc("idx", id, true, false)
            .expect("get a")
            .expect("doc a");
        let db = b
            .get_doc("idx", id, true, false)
            .expect("get b")
            .expect("doc b");
        assert_eq!(da.seq_no, db.seq_no, "seq mismatch on {id}");
        assert_eq!(da.primary_term, db.primary_term, "term mismatch on {id}");
        assert_eq!(da.version, db.version, "version mismatch on {id}");
        assert_eq!(da.source, db.source, "source mismatch on {id}");
    }

    // Also verify `fill_gaps_through_of` closes an open range through `target_max` with WAL
    // no-ops so `local_checkpoint` advances instead of sticking behind `next_seq_no`.
    a.fill_gaps_through_of(a_key, 2, 7)
        .expect("fill gaps through 7");
    let after_fill = a.checkpoints_of(a_key).expect("cp after fill");
    assert_eq!(after_fill.local, 7);
    assert_eq!(after_fill.max_seq_no, 7);
    let w3 = a
        .index_doc(
            "idx",
            Some("after-fill"),
            br#"{"n":50}"#,
            &WriteOptions::default(),
        )
        .expect("write after fill");
    assert_eq!(w3.seq_no, 8);
}

#[test]
fn async_durability_caps_local_and_global_checkpoint_at_persisted_floor() {
    let persistence = Arc::new(AsyncFloorPersistence::new(-1));
    let store = Arc::new(quorix_common::LocalWalMetadataStore::in_memory(
        IndexUuid::from_bytes([0x55; 16]),
        "async-floor",
    ));
    let pools =
        Arc::new(quorix_common::ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = quorix_http::engine_with_store_and_persistence(
        store,
        pools,
        2 * 1024 * 1024,
        Some(Arc::clone(&persistence) as Arc<dyn quorix_http::engine::NodePersistence>),
    )
    .expect("engine");
    let uuid = engine.create_index("idx", MAPPING).expect("idx").uuid;
    let key = quorix_common::ShardKey::whole(uuid);

    // Ops 0..=1 persisted (floor = 2 means seq 2.. are still unpersisted in memory).
    persistence.floor.store(2, Ordering::Release);
    let reply = engine
        .apply_replicated_ops(
            &uuid,
            1,
            vec![
                index_op(0, 1, 1, "d0", 1),
                index_op(1, 1, 1, "d1", 2),
                index_op(2, 1, 1, "d2", 3),
                index_op(3, 1, 1, "d3", 4),
            ],
            false,
        )
        .expect("apply ops");
    assert_eq!(reply.max_seq_no, 3, "max_seq_no stays uncapped");
    assert_eq!(reply.local_checkpoint, 1, "local capped at floor - 1");

    let cp = engine.checkpoints_of(key).expect("cp");
    assert_eq!(cp.local, 1);
    assert_eq!(cp.max_seq_no, 3);

    engine.set_global_checkpoint_of(key, 3).expect("set global");
    assert_eq!(
        engine.checkpoints_of(key).expect("cp").global,
        1,
        "global checkpoint cannot exceed persisted local"
    );

    // Once floor advances past seq 3, persisted local and global reach 3.
    persistence.floor.store(-1, Ordering::Release);
    assert_eq!(engine.checkpoints_of(key).expect("cp").local, 3);
    engine
        .set_global_checkpoint_of(key, 3)
        .expect("set global after flush");
    assert_eq!(engine.checkpoints_of(key).expect("cp").global, 3);
}

#[test]
fn replica_guard_rejects_reused_seq_no_across_terms_and_exempts_resync_and_noop() {
    let engine = quorix_http::new_engine().expect("engine");
    let uuid = engine.create_index("idx", MAPPING).expect("idx").uuid;
    let key = quorix_common::ShardKey::whole(uuid);

    engine
        .apply_replicated_ops(
            &uuid,
            1,
            vec![index_op(0, 1, 1, "a", 1), index_op(1, 1, 1, "b", 2)],
            false,
        )
        .expect("term 1 apply");
    engine.set_primary_term(&uuid, 2).expect("raise term 2");

    // Normal write of term 2 reusing seq 1 (<= prev_term_max_seq=1) must fail.
    let err = engine
        .apply_replicated_ops_with_mode(key, 2, vec![index_op(1, 2, 1, "other", 99)], false, false)
        .expect_err("reused seq_no must be rejected");
    assert!(matches!(err, QuorixError::IllegalState { .. }), "{err:?}");

    // Promotion resync with the same op is exempt.
    engine
        .apply_replicated_ops_with_mode(key, 2, vec![index_op(1, 2, 1, "other", 99)], false, true)
        .expect("resync is exempt");

    // Gap-filling NoOp is exempt even without resync flag.
    engine
        .apply_replicated_ops_with_mode(key, 2, vec![ReplicatedOp::no_op(1, 2)], false, false)
        .expect("noop is exempt");

    // Normal write with a new seq_no above prev_term_max_seq succeeds, and a duplicate in the
    // same term is idempotently skipped.
    engine
        .apply_replicated_ops_with_mode(key, 2, vec![index_op(2, 2, 1, "c", 3)], false, false)
        .expect("new seq in term 2");
    engine
        .apply_replicated_ops_with_mode(key, 2, vec![index_op(2, 2, 1, "c", 3)], false, false)
        .expect("same-term retry is skipped");
}
