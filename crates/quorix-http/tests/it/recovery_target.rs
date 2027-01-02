//! A copy that is recovered is not searched, keeps the operations that reach it, and applies
//! them after its files are in place. The persistence is a double that keeps nothing on disk.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::sync::Arc;

use hyper::body::Bytes;
use quorix_common::{
    IndexUuid, LocalWalMetadataStore, QuorixError, QuorixResult, SegmentUlid, ShardKey,
    ThreadPoolRegistry,
};
use quorix_http::replication::{OpKind, ReplicatedOp};
use quorix_http::{
    DEFAULT_INDEXING_BUFFER_BYTES, NodePersistence, RecoveredIndexData, RecoveryFile,
    RecoveryStore, SingleNodeEngine, WalOp,
};

const MAPPING: &[u8] = br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#;

struct EmptyStore;

impl RecoveryStore for EmptyStore {
    fn existing_files(&self) -> QuorixResult<Vec<RecoveryFile>> {
        Ok(Vec::new())
    }

    fn write(&mut self, _name: &str, _offset: u64, _data: &[u8]) -> QuorixResult<()> {
        Ok(())
    }

    fn seal(&mut self, _commit: &[u8], _files: &[RecoveryFile]) -> QuorixResult<()> {
        Ok(())
    }
}

/// Keeps nothing; a recovery installs an index without files.
struct Double;

impl NodePersistence for Double {
    fn on_index_created(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
        Ok(())
    }

    fn on_index_deleted(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
        Ok(())
    }

    fn on_wal_record(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _op: &WalOp<'_>,
    ) -> QuorixResult<()> {
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn on_segment_flushed(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _ulid: SegmentUlid,
        _doc_count: u32,
        _qseg_bytes: &[u8],
        _file_xxh3_128: u128,
        _active_segments: &[(SegmentUlid, u32, u64, u128)],
        _max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        Ok(())
    }

    fn begin_recovery(&self, _index: &str, _key: ShardKey) -> QuorixResult<Box<dyn RecoveryStore>> {
        Ok(Box::new(EmptyStore))
    }

    fn install_recovered(&self, index: &str, key: ShardKey) -> QuorixResult<RecoveredIndexData> {
        Ok(RecoveredIndexData {
            name: index.to_owned(),
            uuid: key.uuid,
            shard: key.shard,
            shard_dir: std::path::PathBuf::new(),
            segment_paths: Vec::new(),
            live_docs: std::collections::BTreeMap::new(),
            committed_max_seq_no: -1,
            primary_term: 1,
            global_checkpoint: None,
            wal_records: Vec::new(),
        })
    }
}

fn engine() -> Arc<SingleNodeEngine> {
    let store = Arc::new(LocalWalMetadataStore::in_memory(
        IndexUuid::from_bytes([1u8; 16]),
        "recovery-target",
    ));
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    quorix_http::engine_with_store_and_persistence(
        store,
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        Some(Arc::new(Double)),
    )
    .expect("engine")
}

fn op(seq_no: u64, id: &str, n: u64) -> ReplicatedOp {
    ReplicatedOp {
        seq_no,
        primary_term: 1,
        version: 1,
        id: id.to_owned(),
        kind: OpKind::Index {
            source: Bytes::from(format!(r#"{{"n":{n}}}"#)),
            routing: None,
        },
    }
}

fn is_no_local_copy(err: &QuorixError) -> bool {
    matches!(err, QuorixError::NoLocalCopy { .. })
}

#[test]
fn a_copy_in_recovery_is_hidden_buffers_operations_and_applies_them_at_the_end() {
    let engine = engine();
    let meta = engine.create_index("idx", MAPPING).expect("index");
    let uuid = meta.uuid;
    engine
        .apply_replicated_ops(&uuid, 1, vec![op(0, "old", 1)], false)
        .expect("old copy takes an operation");
    assert!(
        engine
            .get_doc("idx", "old", true, false)
            .expect("get")
            .is_some()
    );

    let mut target = engine.recovery_target(&meta).expect("target");
    // The copy that is replaced is neither read nor written, and the answer says why.
    let err = engine
        .get_doc("idx", "old", true, false)
        .expect_err("hidden");
    assert!(is_no_local_copy(&err), "{err:?}");
    // A second recovery of the same index is refused.
    assert!(engine.recovery_target(&meta).is_err());

    // Operations that arrive meanwhile are kept, also twice.
    let ack = engine
        .apply_replicated_ops(&uuid, 1, vec![op(0, "a", 1), op(1, "b", 2)], false)
        .expect("buffered");
    assert_eq!(ack.local_checkpoint, -1);
    target
        .buffer_ops(vec![op(1, "b", 2), op(2, "c", 3)])
        .expect("buffered");

    target.finish(&[], &[]).expect("finish");

    // The files held nothing, so exactly the buffered operations are in the new copy.
    for (id, seq) in [("a", 0), ("b", 1), ("c", 2)] {
        let doc = engine
            .get_doc("idx", id, true, false)
            .expect("get")
            .expect("document");
        assert_eq!(doc.seq_no, seq);
    }
    assert!(
        engine
            .get_doc("idx", "old", true, false)
            .expect("get")
            .is_none()
    );
    assert_eq!(engine.checkpoints(&uuid).expect("checkpoints").local, 2);
    // Searches may reach the copy from now on, so its documents are visible without a refresh
    // from outside, also those of writes that did not ask for one.
    let visible = |id: &str| {
        engine
            .get_doc("idx", id, false, false)
            .expect("get")
            .is_some()
    };
    assert!(visible("a") && visible("b") && visible("c"));
    // After the end, operations go to the copy directly.
    let ack = engine
        .apply_replicated_ops(&uuid, 1, vec![op(3, "d", 4)], false)
        .expect("direct");
    assert_eq!(ack.local_checkpoint, 3);
    // Outside of a recovery a write is not visible before the next refresh.
    assert!(!visible("d"));
}

#[test]
fn an_abandoned_recovery_brings_the_old_copy_back() {
    let engine = engine();
    let meta = engine.create_index("idx", MAPPING).expect("index");
    engine
        .apply_replicated_ops(&meta.uuid, 1, vec![op(0, "old", 1)], false)
        .expect("old copy takes an operation");
    let target = engine.recovery_target(&meta).expect("target");
    assert!(engine.get_doc("idx", "old", true, false).is_err());
    drop(target);
    let doc = engine.get_doc("idx", "old", true, false).expect("get");
    assert!(doc.is_some());
    // The next recovery can start.
    engine.recovery_target(&meta).expect("target again");
}
