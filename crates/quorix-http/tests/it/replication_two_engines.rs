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
    let primary = SingleNodeEngine::new().expect("primary engine");
    let copy = SingleNodeEngine::new().expect("copy engine");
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
        parse_query_dsl(br#"{"parent_id":{"type":"a","id":"p"}}"#).expect("query"),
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
    let fresh = SingleNodeEngine::new().expect("engine");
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
