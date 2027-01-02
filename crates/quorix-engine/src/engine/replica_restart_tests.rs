//! What a restarted copy may hand out: a commit can hold operations that the log lacks, because
//! the node died before it wrote their records.

use super::*;
use quorix_common::ReplicationFault;

fn op(seq_no: u64) -> ReplicatedOp {
    ReplicatedOp {
        seq_no,
        primary_term: 1,
        version: 1,
        id: format!("d{seq_no}"),
        kind: OpKind::Index {
            source: Bytes::from_static(br#"{"n":1}"#),
            routing: None,
        },
    }
}

/// A copy that was restarted with a commit up to 5, the global checkpoint 2 and `logged`.
fn restarted(logged: &[u64]) -> (Arc<SingleNodeEngine>, IndexUuid) {
    let engine = SingleNodeEngine::new().expect("engine");
    let uuid = engine
        .create_index(
            "idx",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("index")
        .uuid;
    let ops = logged.iter().map(|seq| op(*seq)).collect();
    engine
        .finish_recovery("idx", 5, 1, Some(2), ops, false)
        .expect("recovery");
    (engine, uuid)
}

#[test]
fn committed_operations_with_records_are_handed_out() {
    let (engine, uuid) = restarted(&[3, 4, 5, 6]);
    let seqs: Vec<u64> = engine
        .ops_above(&uuid, 2)
        .expect("kept")
        .iter()
        .map(|op| op.seq_no)
        .collect();
    assert_eq!(seqs, [3, 4, 5, 6]);
}

#[test]
fn a_copy_that_lacks_a_committed_operation_without_a_record_is_sent_to_the_files() {
    let (engine, uuid) = restarted(&[3, 5, 6]);
    // Number 4 is in the commit only. A copy that ends at 2 must not get 3, 5 and 6 as if
    // they were everything.
    for above in [2, 3] {
        let err = engine.ops_above(&uuid, above).expect_err("4 is not kept");
        assert!(matches!(
            err,
            QuorixError::Replication {
                fault: ReplicationFault::OpsNotRetained,
                ..
            }
        ));
    }
    let seqs: Vec<u64> = engine
        .ops_above(&uuid, 4)
        .expect("kept")
        .iter()
        .map(|op| op.seq_no)
        .collect();
    assert_eq!(seqs, [5, 6]);
}

#[test]
fn a_hole_above_the_commit_is_no_missing_record() {
    let (engine, uuid) = restarted(&[3, 4, 5, 7]);
    assert_eq!(engine.ops_above(&uuid, 2).expect("kept").len(), 4);
    assert_eq!(engine.checkpoints(&uuid).expect("checkpoints").local, 5);
}
