//! The check of the primary term and the apply of a batch are one step: a raise of the term
//! waits for the applies that run, and a batch of the old term is refused after it.

use std::sync::Arc;

use super::replica::Applied;
use super::*;
use quorix_common::ReplicationFault;

fn op(seq_no: u64, term: u64) -> ReplicatedOp {
    ReplicatedOp {
        seq_no,
        primary_term: term,
        version: 1,
        id: format!("d{seq_no}"),
        kind: OpKind::Index {
            source: Bytes::from_static(br#"{"n":1}"#),
            routing: None,
        },
    }
}

fn is_stale(err: &QuorixError) -> bool {
    matches!(
        err,
        QuorixError::Replication {
            fault: ReplicationFault::StalePrimaryTerm { .. },
            ..
        }
    )
}

#[test]
fn a_batch_of_the_old_term_is_refused_after_the_raise() {
    let engine = SingleNodeEngine::new().expect("engine");
    let uuid = engine
        .create_index(
            "idx",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("index")
        .uuid;
    engine
        .apply_replicated_ops(&uuid, 1, vec![op(0, 1)], false)
        .expect("old primary");
    engine.set_primary_term(&uuid, 2).expect("raise");
    let err = engine
        .apply_replicated_ops(&uuid, 1, vec![op(1, 1)], false)
        .expect_err("refused");
    assert!(is_stale(&err));
    assert_eq!(engine.checkpoints(&uuid).expect("cp").max_seq_no, 0);
}

#[test]
fn the_raise_waits_for_a_batch_that_passed_the_check() {
    let engine = SingleNodeEngine::new().expect("engine");
    let uuid = engine
        .create_index(
            "idx",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("index")
        .uuid;
    let shard = engine.shard_by_key(ShardKey::whole(uuid)).expect("shard");
    // A batch of the old term is between its check and its end.
    let applying = shard.repl.permits.acquire_shared();
    let raiser = {
        let engine = Arc::clone(&engine);
        std::thread::spawn(move || engine.set_primary_term(&uuid, 2))
    };
    // The raise is registered and blocked; the term has not changed.
    let guard = std::time::Instant::now();
    while !shard.repl.permits.exclusive_is_waiting() {
        assert!(
            guard.elapsed() < std::time::Duration::from_secs(60),
            "no raise"
        );
        std::thread::yield_now();
    }
    assert_eq!(shard.repl.term(), 1);
    // A new batch queues behind the raise and then sees the new term.
    drop(applying);
    assert_eq!(raiser.join().expect("thread").expect("raise"), 2);
    let err = engine
        .apply_replicated_ops(&uuid, 1, vec![op(0, 1)], false)
        .expect_err("refused");
    assert!(is_stale(&err));
}

#[test]
fn a_late_duplicate_does_not_bring_back_a_deleted_document_after_its_tombstone_is_gone() {
    let engine = SingleNodeEngine::new().expect("engine");
    let uuid = engine
        .create_index(
            "idx",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("index")
        .uuid;
    let index_op = ReplicatedOp {
        id: "x".to_owned(),
        ..op(0, 1)
    };
    let delete_op = ReplicatedOp {
        seq_no: 1,
        id: "x".to_owned(),
        kind: OpKind::Delete,
        ..op(1, 1)
    };
    engine
        .apply_replicated_ops(&uuid, 1, vec![index_op.clone()], true)
        .expect("index");
    engine
        .apply_replicated_ops(&uuid, 1, vec![delete_op], true)
        .expect("delete");
    let shard = engine.shard_by_key(ShardKey::whole(uuid)).expect("shard");
    let vmap = shard.pool.live_version_map();
    // The tombstone is forgotten, as `index.gc_deletes` does after its time.
    assert_eq!(vmap.prune_deleted_at(u64::MAX / 2, 0), 1);
    assert!(vmap.get("x").is_none());
    engine
        .apply_replicated_ops(&uuid, 1, vec![index_op], true)
        .expect("late duplicate");
    assert!(
        engine
            .get_doc("idx", "x", true, false)
            .expect("get")
            .is_none()
    );
}

#[test]
fn a_delete_that_settles_late_keeps_the_source_of_a_newer_write() {
    let engine = SingleNodeEngine::new().expect("engine");
    let uuid = engine
        .create_index(
            "idx",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("index")
        .uuid;
    let shard = engine.shard_by_key(ShardKey::whole(uuid)).expect("shard");
    // The batch with the delete has changed the version map and waits for the shard lock.
    shard
        .pool
        .apply_replicated_delete(
            "d1",
            PrimaryTerm::new(1),
            ReplicatedStamp {
                seq_no: SeqNo::from_raw(0).expect("seq"),
                version: Some(1),
            },
            0,
            None,
        )
        .expect("delete")
        .expect("applied");
    // Another batch writes the document again and ends first.
    engine
        .apply_replicated_ops(&uuid, 1, vec![op(1, 1)], false)
        .expect("newer write");
    engine.settle_applied(
        &shard,
        &[Applied {
            seq_no: 0,
            id: "d1".to_owned(),
            is_delete: true,
            stale: false,
            auto_flushed_bytes: 0,
            source: None,
            routing: None,
        }],
    );
    let doc = engine
        .get_doc("idx", "d1", true, false)
        .expect("get")
        .expect("the newer document");
    assert_eq!(doc.seq_no, 1);
}
