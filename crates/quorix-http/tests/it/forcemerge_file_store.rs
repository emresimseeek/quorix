//! Merge and flush output streamed straight to its durable file through a
//! [`SegmentFileStore`], and `_forcemerge` running without the shard lock.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use quorix_common::{
    IndexUuid, LocalWalMetadataStore, QuorixError, QuorixResult, SegmentUlid, ShardKey,
    ThreadPoolRegistry,
};
use quorix_http::{
    NodePersistence, SegmentFileStore, SingleNodeEngine, WalBatchEntry, WalOp, WriteOptions,
};
use quorix_index::{QsegReader, QsegWriteSummary, QsegWriter};
use quorix_query::parse_query_dsl;
use quorix_search::SearchRequest;

/// Persistence whose segment files go through a file store; the byte-based callbacks must
/// never be used.
struct FileStorePersistence {
    root: PathBuf,
    commits: AtomicU64,
    byte_flushes: AtomicU64,
    last_active: Mutex<Vec<SegmentUlid>>,
}

struct TempRenameStore {
    dir: PathBuf,
}

impl SegmentFileStore for TempRenameStore {
    fn write_segment(
        &self,
        writer: QsegWriter,
    ) -> QuorixResult<(QsegWriteSummary, Arc<QsegReader>)> {
        let ulid = writer.segment_ulid();
        let path = self.dir.join(format!("seg_{ulid}.qseg"));
        let tmp = self.dir.join(format!("seg_{ulid}.qseg.tmp"));
        let file = std::fs::File::create(&tmp)?;
        let mut out = std::io::BufWriter::new(file);
        let mut summary = writer.write_to_writer(&mut out)?;
        let file = out
            .into_inner()
            .map_err(std::io::IntoInnerError::into_error)?;
        file.sync_data()?;
        drop(file);
        std::fs::rename(&tmp, &path)?;
        let reader = QsegReader::open_path_mmap(&path)?;
        summary.path = path;
        Ok((summary, Arc::new(reader)))
    }

    fn discard_segment(&self, ulid: SegmentUlid) {
        let _ = std::fs::remove_file(self.dir.join(format!("seg_{ulid}.qseg")));
    }
}

impl FileStorePersistence {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "quorix-file-store-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&root).expect("create root");
        Self {
            root,
            commits: AtomicU64::new(0),
            byte_flushes: AtomicU64::new(0),
            last_active: Mutex::new(Vec::new()),
        }
    }

    fn shard_dir(&self, index: &str, key: ShardKey) -> PathBuf {
        self.root.join(format!(
            "{index}_{}_{}",
            key.uuid.to_hyphenated_string(),
            key.shard
        ))
    }

    fn files_with_suffix(&self, suffix: &str) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for dir in std::fs::read_dir(&self.root).expect("read root").flatten() {
            if !dir.path().is_dir() {
                continue;
            }
            for file in std::fs::read_dir(dir.path())
                .expect("read shard dir")
                .flatten()
            {
                if file.file_name().to_string_lossy().ends_with(suffix) {
                    out.push(file.path());
                }
            }
        }
        out
    }
}

impl Drop for FileStorePersistence {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

impl NodePersistence for FileStorePersistence {
    fn on_index_created(&self, index: &str, key: ShardKey) -> QuorixResult<()> {
        std::fs::create_dir_all(self.shard_dir(index, key))?;
        Ok(())
    }

    fn on_index_deleted(&self, index: &str, key: ShardKey) -> QuorixResult<()> {
        let _ = std::fs::remove_dir_all(self.shard_dir(index, key));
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
        self.byte_flushes.fetch_add(1, Ordering::SeqCst);
        Err(QuorixError::Internal {
            reason: "segment bytes must not be handed over when a file store exists".to_owned(),
            caused_by: None,
        })
    }

    fn segment_file_store(
        &self,
        index: &str,
        key: ShardKey,
        _expected_epoch: u64,
    ) -> QuorixResult<Option<Arc<dyn SegmentFileStore>>> {
        let dir = self.shard_dir(index, key);
        std::fs::create_dir_all(&dir)?;
        Ok(Some(Arc::new(TempRenameStore { dir })))
    }

    fn on_segments_replaced(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        active_segments: &[(SegmentUlid, u32, u64, u128)],
        _max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        self.commits.fetch_add(1, Ordering::SeqCst);
        let mut guard = self.last_active.lock().unwrap_or_else(|p| p.into_inner());
        guard.clear();
        guard.extend(active_segments.iter().map(|(u, ..)| *u));
        Ok(())
    }

    fn on_segments_retired(
        &self,
        index: &str,
        key: ShardKey,
        _expected_epoch: u64,
        ulids: &[SegmentUlid],
    ) -> QuorixResult<()> {
        let dir = self.shard_dir(index, key);
        for ulid in ulids {
            match std::fs::remove_file(dir.join(format!("seg_{ulid}.qseg"))) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(err.into()),
            }
        }
        Ok(())
    }

    fn on_wal_records_batch(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _primary_term: u64,
        _records: Vec<WalBatchEntry>,
    ) -> QuorixResult<()> {
        Ok(())
    }
}

fn start(tag: &str) -> (Arc<SingleNodeEngine>, Arc<FileStorePersistence>) {
    let persistence = Arc::new(FileStorePersistence::new(tag));
    let store = Arc::new(LocalWalMetadataStore::in_memory(
        IndexUuid::from_bytes([0xCD; 16]),
        "file-store-test",
    ));
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(4).expect("thread pools"));
    let engine = quorix_http::engine_with_store_and_persistence(
        store,
        pools,
        64 * 1024 * 1024,
        Some(Arc::clone(&persistence) as Arc<dyn NodePersistence>),
    )
    .expect("engine");
    (engine, persistence)
}

fn total_hits(engine: &SingleNodeEngine, index: &str, query: &str) -> u64 {
    let targets = vec![index.to_owned()];
    engine
        .search(
            &targets,
            &SearchRequest::new(index, parse_query_dsl(query).expect("query")),
        )
        .expect("search")
        .response
        .total_hits
        .value
}

fn index_batches(engine: &SingleNodeEngine, index: &str, batches: u32, per_batch: u32) {
    engine
        .create_index(
            index,
            br#"{"mappings":{"properties":{"msg":{"type":"text"},"n":{"type":"long"}}}}"#,
        )
        .expect("create");
    for b in 0..batches {
        for i in 0..per_batch {
            let n = b * per_batch + i;
            let source = format!(r#"{{"msg":"alpha doc{n}","n":{n}}}"#);
            engine
                .index_doc(
                    index,
                    Some(&format!("d{n}")),
                    source.as_bytes(),
                    &WriteOptions::default(),
                )
                .expect("index");
        }
        engine.refresh_index(index).expect("refresh");
    }
}

#[test]
fn flush_and_forcemerge_stream_to_files_without_byte_handover() {
    let (engine, persistence) = start("stream");
    index_batches(&engine, "fm", 5, 40);

    // Every flushed segment is already a file, committed through the manifest-only callback.
    assert_eq!(persistence.byte_flushes.load(Ordering::SeqCst), 0);
    assert!(persistence.commits.load(Ordering::SeqCst) >= 1);
    let before = engine.index_stats("fm").expect("stats").segments_count;
    assert!(
        before >= 2,
        "expected several flushed segments, got {before}"
    );
    assert_eq!(persistence.files_with_suffix(".qseg").len() as u64, before);
    assert!(persistence.files_with_suffix(".tmp").is_empty());

    let outcome = engine
        .forcemerge_indices(&["fm".to_owned()], Some(1), false, true)
        .expect("forcemerge");
    assert_eq!(outcome.shards_successful, 1);

    let stats = engine.index_stats("fm").expect("stats");
    assert_eq!(stats.segments_count, 1);
    assert_eq!(stats.docs_count, 200);
    let files = persistence.files_with_suffix(".qseg");
    assert_eq!(files.len(), 1, "retired segment files must be removed");
    assert!(persistence.files_with_suffix(".tmp").is_empty());
    assert_eq!(persistence.byte_flushes.load(Ordering::SeqCst), 0);
    let active = persistence
        .last_active
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    assert_eq!(
        active.len(),
        1,
        "last committed manifest lists the merged segment"
    );
    assert_eq!(total_hits(&engine, "fm", r#"{"match_all":{}}"#), 200);
    assert_eq!(
        total_hits(&engine, "fm", r#"{"match":{"msg":"alpha"}}"#),
        200
    );
}

#[test]
fn forcemerge_applies_deletes_and_updates_that_race_with_it() {
    let (engine, persistence) = start("race");
    index_batches(&engine, "race", 6, 100);

    let writer_engine = Arc::clone(&engine);
    let writer = std::thread::spawn(move || {
        for n in 0..600u32 {
            if n % 3 == 0 {
                writer_engine
                    .delete_doc("race", &format!("d{n}"), &WriteOptions::default())
                    .expect("delete");
            } else if n % 5 == 1 {
                let source = format!(r#"{{"msg":"updated doc{n}","n":{n}}}"#);
                writer_engine
                    .index_doc(
                        "race",
                        Some(&format!("d{n}")),
                        source.as_bytes(),
                        &WriteOptions::default(),
                    )
                    .expect("update");
            }
            if n % 50 == 49 {
                writer_engine.refresh_index("race").expect("refresh");
            }
        }
    });
    let merger_engine = Arc::clone(&engine);
    let merger = std::thread::spawn(move || {
        merger_engine
            .forcemerge_indices(&["race".to_owned()], Some(1), false, true)
            .expect("forcemerge")
    });
    writer.join().expect("writer thread");
    merger.join().expect("merger thread");
    engine.refresh_index("race").expect("final refresh");

    let deleted = (0..600u32).filter(|n| n % 3 == 0).count() as u64;
    let updated = (0..600u32).filter(|n| n % 3 != 0 && n % 5 == 1).count() as u64;
    assert_eq!(
        total_hits(&engine, "race", r#"{"match_all":{}}"#),
        600 - deleted,
        "every acknowledged delete must survive the merge"
    );
    assert_eq!(
        total_hits(&engine, "race", r#"{"match":{"msg":"updated"}}"#),
        updated
    );
    assert_eq!(
        total_hits(&engine, "race", r#"{"match":{"msg":"alpha"}}"#),
        600 - deleted - updated,
        "superseded versions must not resurface"
    );
    // A refresh may have started a background merge that is still writing its file. A second force
    // merge takes the merge slot after it and leaves one segment, so nothing can start afterwards.
    engine
        .forcemerge_indices(&["race".to_owned()], Some(1), false, true)
        .expect("closing forcemerge");
    assert_eq!(persistence.files_with_suffix(".qseg").len(), 1);
    assert_eq!(
        total_hits(&engine, "race", r#"{"match_all":{}}"#),
        600 - deleted
    );
    assert!(persistence.files_with_suffix(".tmp").is_empty());
    assert_eq!(persistence.byte_flushes.load(Ordering::SeqCst), 0);
}

#[test]
fn concurrent_forcemerges_of_one_shard_are_serialised() {
    let (engine, persistence) = start("twice");
    index_batches(&engine, "twice", 8, 25);

    let handles: Vec<_> = (0..2)
        .map(|_| {
            let engine = Arc::clone(&engine);
            std::thread::spawn(move || {
                engine
                    .forcemerge_indices(&["twice".to_owned()], Some(1), false, true)
                    .expect("forcemerge")
            })
        })
        .collect();
    for handle in handles {
        assert_eq!(handle.join().expect("merge thread").shards_successful, 1);
    }

    let stats = engine.index_stats("twice").expect("stats");
    assert_eq!(stats.segments_count, 1);
    assert_eq!(stats.docs_count, 200);
    assert_eq!(persistence.files_with_suffix(".qseg").len(), 1);
    assert_eq!(total_hits(&engine, "twice", r#"{"match_all":{}}"#), 200);
}

#[test]
fn forcemerge_expunging_deletes_rewrites_only_segments_with_deletes() {
    let (engine, persistence) = start("expunge");
    index_batches(&engine, "ex", 3, 30);
    for n in 0..10u32 {
        engine
            .delete_doc("ex", &format!("d{n}"), &WriteOptions::default())
            .expect("delete");
    }
    engine.refresh_index("ex").expect("refresh");
    assert_eq!(engine.index_stats("ex").expect("stats").docs_deleted, 10);

    engine
        .forcemerge_indices(&["ex".to_owned()], None, true, false)
        .expect("expunge");
    let stats = engine.index_stats("ex").expect("stats");
    assert_eq!(stats.docs_count, 80);
    assert_eq!(stats.docs_deleted, 0);
    assert!(stats.segments_count >= 1);
    assert_eq!(
        persistence.files_with_suffix(".qseg").len() as u64,
        stats.segments_count
    );
    assert_eq!(total_hits(&engine, "ex", r#"{"match_all":{}}"#), 80);
}

#[test]
fn compat_110_gate_writes_v3_in_mixed_cluster_and_v4_once_upgraded() {
    use quorix_common::{
        COMPAT_110_ATTR, ClusterNode, ClusterStateDelta, HISTORY_PLACEMENT_VERSION, NodeId,
    };
    use quorix_index::id_index::IdPrimaryIndexReader;
    use quorix_index::id_index::section::{
        ID_PRIMARY_INDEX_V2_DOC_TABLE_FORMAT_VERSION, ID_PRIMARY_INDEX_V2_SIZED_FORMAT_VERSION,
    };

    let (engine, persistence) = start("compat110");
    let id_version = |path: &std::path::Path| -> u16 {
        let qseg = QsegReader::open_path_mmap(path).expect("mmap qseg");
        IdPrimaryIndexReader::from_qseg(&qseg)
            .expect("id reader")
            .header()
            .format_version
    };
    let latest_segment = |seen: &std::collections::HashSet<PathBuf>| -> PathBuf {
        let all: Vec<PathBuf> = persistence
            .files_with_suffix(".qseg")
            .into_iter()
            .filter(|p| !seen.contains(p))
            .collect();
        assert_eq!(all.len(), 1, "expected 1 new segment, found {all:?}");
        all.into_iter().next().expect("seg")
    };
    let mk_node = |id: &str, attrs: std::collections::BTreeMap<String, String>| ClusterNode {
        id: NodeId::new(id).expect("id"),
        raft_id: 2,
        name: id.to_owned(),
        control_addr: "127.0.0.1:9301".to_owned(),
        data_addr: "127.0.0.1:9300".to_owned(),
        http_addr: "127.0.0.1:9200".to_owned(),
        roles: vec!["cluster_manager".to_owned(), "data".to_owned()],
        version: "3.10.1".to_owned(),
        attributes: attrs,
        present: true,
        placement_version: HISTORY_PLACEMENT_VERSION,
        process_id: String::new(),
    };

    engine
        .create_index(
            "g",
            br#"{"mappings":{"properties":{"msg":{"type":"text"},"n":{"type":"long"}}}}"#,
        )
        .expect("create");
    let write_batch = |tag: &str| {
        for i in 0..10u32 {
            let source = format!(r#"{{"msg":"hello {tag} {i}","n":{i}}}"#);
            engine
                .index_doc(
                    "g",
                    Some(&format!("{tag}-{i}")),
                    source.as_bytes(),
                    &WriteOptions::default(),
                )
                .expect("index");
        }
        engine.refresh_index("g").expect("refresh");
    };

    // 1. Single node (no older nodes known): flush writes v4 immediately.
    let mut seen = std::collections::HashSet::new();
    write_batch("single");
    let s1 = latest_segment(&seen);
    assert_eq!(
        id_version(&s1),
        ID_PRIMARY_INDEX_V2_DOC_TABLE_FORMAT_VERSION
    );
    seen.insert(s1);

    // 2. Join a 1.0.9 node lacking `compat_110`: flush and force-merge write v3.
    engine
        .metadata_store()
        .apply_delta_sync(ClusterStateDelta::NodeJoined {
            node: mk_node("node-109", std::collections::BTreeMap::new()),
        })
        .expect("join 1.0.9");
    write_batch("mixed");
    let s2 = latest_segment(&seen);
    assert_eq!(id_version(&s2), ID_PRIMARY_INDEX_V2_SIZED_FORMAT_VERSION);
    seen.insert(s2);

    engine
        .forcemerge_indices(&["g".to_owned()], Some(1), false, true)
        .expect("forcemerge mixed");
    let mixed_segs = persistence.files_with_suffix(".qseg");
    assert_eq!(mixed_segs.len(), 1);
    assert_eq!(
        id_version(&mixed_segs[0]),
        ID_PRIMARY_INDEX_V2_SIZED_FORMAT_VERSION
    );
    seen = mixed_segs.into_iter().collect();

    // 3. Upgrade `node-109` in place so it advertises `compat_110=true`: flush and merge write v4.
    let mut attrs = std::collections::BTreeMap::new();
    attrs.insert(COMPAT_110_ATTR.to_owned(), "true".to_owned());
    engine
        .metadata_store()
        .apply_delta_sync(ClusterStateDelta::NodeJoined {
            node: mk_node("node-109", attrs),
        })
        .expect("upgrade node-109 to 1.1.0");
    write_batch("upgraded");
    let s3 = latest_segment(&seen);
    assert_eq!(
        id_version(&s3),
        ID_PRIMARY_INDEX_V2_DOC_TABLE_FORMAT_VERSION
    );

    engine
        .forcemerge_indices(&["g".to_owned()], Some(1), false, true)
        .expect("forcemerge upgraded");
    let final_segs = persistence.files_with_suffix(".qseg");
    assert_eq!(final_segs.len(), 1);
    assert_eq!(
        id_version(&final_segs[0]),
        ID_PRIMARY_INDEX_V2_DOC_TABLE_FORMAT_VERSION
    );
    assert!(persistence.files_with_suffix(".idtab").is_empty());
    assert_eq!(total_hits(&engine, "g", r#"{"match_all":{}}"#), 30);
}
