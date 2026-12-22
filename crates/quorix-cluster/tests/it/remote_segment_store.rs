//! Integration tests: Remote-Backed Storage segment upload/download, term GC, and
//! cold restore from `SimObjectStore` over deterministic `SimStorageIo` disks.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use quorix_cluster::remote_segments::{AlignedBufPool, PutCasMode, QuorixObjectStore};
use quorix_cluster::{
    BulkWalOpInput, FencedPrimaryHandle, RemoteManifestManager, RemoteRootManifest,
    RemoteSegmentDownloader, RemoteSegmentUploader, RemoteStoreStats, RemoteTranslogConfig,
    RemoteTranslogOpKind, RemoteTranslogUploader, TranslogDurabilityMode, replay_remote_translogs,
};
use quorix_common::{QuorixClock, QuorixResult, SegmentUlid, SimClock};
use quorix_index::{del_filename, qvec_filename};
use quorix_storage::{
    OpenFlags, PAGE_SIZE, RandomReadWrite, SimObjectStore, SimStorageIo, StorageIo, SyncMode,
    decode_commit_meta, parse_commit_meta_filename,
};
use xxhash_rust::xxh3::xxh3_128;

async fn write_bytes(io: &SimStorageIo, pool: &Arc<AlignedBufPool>, path: &Path, data: &[u8]) {
    let file = io
        .open_buffered(path, OpenFlags::create_truncate())
        .await
        .expect("open temp segment file");
    let mut buf = pool.acquire(PAGE_SIZE.max(64 * 1024).min(data.len().max(PAGE_SIZE)));
    let mut offset = 0usize;
    while offset < data.len() {
        let take = (data.len() - offset).min(buf.cap());
        buf.copy_from_slice(&data[offset..offset + take]);
        let (res, returned) = file.write_at(offset as u64, buf, SyncMode::None).await;
        buf = returned;
        let written = res.expect("write segment chunk");
        assert!(written > 0, "expected non-zero write");
        offset += written;
    }
    file.fsync().await.expect("fsync segment file");
    drop(file);
    let parent = path.parent().expect("parent dir");
    io.fsync_dir(parent).await.expect("fsync segment dir");
}

async fn read_bytes(
    io: &SimStorageIo,
    pool: &Arc<AlignedBufPool>,
    path: &Path,
) -> QuorixResult<Vec<u8>> {
    let file = io.open_buffered(path, OpenFlags::read_only()).await?;
    let len = file.len().await? as usize;
    let mut out = vec![0u8; len];
    let mut buf = pool.acquire(PAGE_SIZE.max(64 * 1024).min(len.max(PAGE_SIZE)));
    let mut offset = 0usize;
    while offset < len {
        let want = (len - offset).min(buf.cap());
        buf.clear();
        let (res, returned) = file.read_at(offset as u64, want, buf).await;
        buf = returned;
        let got = res?;
        if got == 0 {
            break;
        }
        out[offset..offset + got].copy_from_slice(&buf.as_slice()[..got]);
        offset += got;
    }
    out.truncate(offset);
    Ok(out)
}

fn deterministic_bytes(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|index| seed.wrapping_add(((index * 31) ^ (index >> 3)) as u8))
        .collect()
}

fn base_manifest(
    shard_uuid: &str,
    writer_node_id: &str,
    primary_term: u64,
    now_ms: u64,
) -> RemoteRootManifest {
    RemoteRootManifest {
        shard_uuid: shard_uuid.to_owned(),
        primary_term,
        segment_gen: 0,
        max_seq_no: -1,
        mapping_version: 0,
        writer_node_id: writer_node_id.to_owned(),
        segments: Vec::new(),
        translogs: Vec::new(),
        updated_at_ms: now_ms,
    }
}

async fn bootstrap_shard(
    store: &Arc<dyn QuorixObjectStore>,
    shard_uuid: &str,
    writer_node_id: &str,
    primary_term: u64,
    now_ms: u64,
) -> (Arc<RemoteManifestManager>, FencedPrimaryHandle) {
    let manager = Arc::new(RemoteManifestManager::new(Arc::clone(store)));
    let manifest = base_manifest(shard_uuid, writer_node_id, primary_term, now_ms);
    let lease = manager
        .bootstrap_manifest(&manifest)
        .await
        .expect("bootstrap root manifest");
    let handle = FencedPrimaryHandle::new(Arc::clone(&manager), lease);
    (manager, handle)
}

fn segment_file_names(shard_uuid: &str, seed: u8) -> (SegmentUlid, String, String, String) {
    let _ = shard_uuid;
    let ulid = SegmentUlid::from_bytes([seed; 16]);
    let qseg = format!("seg_{ulid}.qseg");
    let qvec = qvec_filename(ulid);
    let del = del_filename(ulid, 1);
    (ulid, qseg, qvec, del)
}

#[allow(clippy::too_many_arguments)]
async fn upload_three_files(
    io: &Arc<SimStorageIo>,
    pool: &Arc<AlignedBufPool>,
    shard_uuid: &str,
    shard_dir: &Path,
    handle: FencedPrimaryHandle,
    files: &[(String, Vec<u8>)],
    stats: Arc<Mutex<RemoteStoreStats>>,
    max_seq_no: i64,
) -> quorix_cluster::RemoteSegmentUploadResult {
    for (name, bytes) in files {
        write_bytes(io, pool, &shard_dir.join(name), bytes).await;
    }
    let uploader = RemoteSegmentUploader::new(
        Arc::clone(io),
        Arc::clone(pool),
        shard_uuid.to_owned(),
        shard_dir.to_path_buf(),
        handle,
    )
    .with_stats(stats);
    uploader
        .upload_pending(max_seq_no)
        .await
        .expect("upload remote segments")
}

#[tokio::test]
async fn total_disk_loss_cold_restore_recovers_three_shards_segments_vectors_and_translogs() {
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let sim = Arc::new(SimObjectStore::with_seed(Arc::clone(&clock), 151));
    let store: Arc<dyn QuorixObjectStore> = Arc::clone(&sim) as Arc<dyn QuorixObjectStore>;
    let shared_stats = Arc::new(Mutex::new(RemoteStoreStats::default()));
    let shard_uuids = [
        "5f3a1c2e-0000-4000-8000-000000000151",
        "5f3a1c2e-0000-4000-8000-000000000152",
        "5f3a1c2e-0000-4000-8000-000000000153",
    ];
    type ExpectedShard = (String, Vec<(String, Vec<u8>)>, BTreeMap<String, Vec<u8>>);
    let mut expected: Vec<ExpectedShard> = Vec::new();

    for (shard_index, shard_uuid) in shard_uuids.iter().enumerate() {
        let seed = 0x11 + shard_index as u8 * 0x10;
        let (ulid, qseg_name, qvec_name, del_name) = segment_file_names(shard_uuid, seed);
        let _ = ulid;
        let files = vec![
            (qseg_name, deterministic_bytes(seed, 8192)),
            (qvec_name, deterministic_bytes(seed + 1, 512)),
            (del_name, deterministic_bytes(seed + 2, 128)),
        ];
        let io = Arc::new(SimStorageIo::new());
        let pool = Arc::new(AlignedBufPool::with_capacity(8));
        let shard_dir = PathBuf::from(format!("/nodes/node-{shard_index}/shards/{shard_uuid}"));
        io.create_dir_all(&shard_dir).expect("create shard dir");
        let (manager, handle) = bootstrap_shard(
            &store,
            shard_uuid,
            &format!("node-{shard_index}"),
            1,
            clock.now_unix_ms(),
        )
        .await;

        let upload = upload_three_files(
            &io,
            &pool,
            shard_uuid,
            &shard_dir,
            handle,
            &files,
            Arc::clone(&shared_stats),
            -1,
        )
        .await;
        assert_eq!(upload.uploaded_files.len(), 3);
        assert!(upload.skipped_dedup_files.is_empty());
        assert_eq!(upload.segment_gen, 1);
        assert_eq!(upload.manifest.segments.len(), 3);

        // Repeat upload: unchanged `(file_name, XXH3-128)` must be deduplicated with zero file PUTs.
        let (_, e_tag) = manager
            .load_manifest(shard_uuid)
            .await
            .expect("reload manifest");
        let handle2 = FencedPrimaryHandle::new(
            Arc::clone(&manager),
            quorix_cluster::ManifestLease {
                manifest: upload.manifest.clone(),
                e_tag,
            },
        );
        let puts_before_repeat = sim.stats().puts;
        let repeat = RemoteSegmentUploader::new(
            Arc::clone(&io),
            Arc::clone(&pool),
            shard_uuid.to_owned(),
            shard_dir.clone(),
            handle2,
        )
        .with_stats(Arc::clone(&shared_stats))
        .upload_pending(-1)
        .await
        .expect("repeat upload");
        assert!(repeat.uploaded_files.is_empty());
        assert_eq!(repeat.skipped_dedup_files.len(), 3);
        assert_eq!(
            sim.stats().puts - puts_before_repeat,
            1,
            "repeat upload must only commit root_manifest.pb, never re-upload segment blobs"
        );
        assert_eq!(repeat.segment_gen, 2);

        // Upload remote translogs for two documents on this shard.
        let (manifest_after, e_tag) = manager
            .load_manifest(shard_uuid)
            .await
            .expect("load manifest for translog");
        assert_eq!(manifest_after.segments.len(), 3);
        let translog_handle = FencedPrimaryHandle::new(
            Arc::clone(&manager),
            quorix_cluster::ManifestLease {
                manifest: manifest_after,
                e_tag,
            },
        );
        let translog = RemoteTranslogUploader::new(
            Arc::clone(&store),
            translog_handle,
            RemoteTranslogConfig::new(TranslogDurabilityMode::Request, 0)
                .with_sync_group_commit_window_ms(5),
        )
        .expect("create translog uploader");
        let mut docs = BTreeMap::new();
        let mut ops = Vec::new();
        for doc_idx in 0..2u32 {
            let doc_id = format!("doc-{shard_index}-{doc_idx}");
            let source =
                format!("{{\"shard\":{shard_index},\"doc\":{doc_idx},\"kind\":\"vector-live\"}}")
                    .into_bytes();
            docs.insert(doc_id.clone(), source.clone());
            ops.push(BulkWalOpInput::index(doc_id, source));
        }
        translog
            .append_ops(ops, 3)
            .await
            .expect("append remote translog ops");
        drop(translog);

        expected.push((shard_uuid.to_string(), files, docs));
    }

    let upload_stats = *shared_stats.lock().expect("stats mutex");
    assert_eq!(upload_stats.segments_uploaded, 9);
    assert_eq!(upload_stats.segments_dedup_skipped, 9);
    assert!(upload_stats.segment_upload_bytes > 0);

    // Wipe ALL local shard disks completely by creating brand-new SimStorageIo disks.
    let mut restored_downloaded_bytes = 0u64;
    for (shard_uuid, files, docs) in &expected {
        let restored_io = Arc::new(SimStorageIo::new());
        let pool = Arc::new(AlignedBufPool::with_capacity(8));
        let restored_dir = PathBuf::from(format!("/restored/{shard_uuid}"));
        restored_io
            .create_dir_all(&restored_dir)
            .expect("create restored dir");
        let downloader = RemoteSegmentDownloader::new(
            Arc::clone(&store),
            Arc::clone(&restored_io),
            Arc::clone(&pool),
        )
        .with_stats(Arc::clone(&shared_stats));
        let result = downloader
            .restore_shard(shard_uuid, &restored_dir, -1)
            .await
            .expect("cold restore shard");
        assert_eq!(result.downloaded_files.len(), 3);
        assert!(result.skipped_local_files.is_empty());
        assert_eq!(result.primary_network_bytes, 0);
        assert_eq!(result.translog_replay.replayed_ops.len(), 2);
        for record in &result.translog_replay.replayed_ops {
            assert_eq!(record.op_kind, RemoteTranslogOpKind::Index);
            assert_eq!(
                record.payload,
                *docs.get(&record.doc_id).expect("doc present")
            );
        }
        restored_downloaded_bytes += result.downloaded_bytes;

        // Every `.qseg`, `.qvec`, `.del` must match original bytes and exact `XXH3-128`.
        for (name, original) in files {
            let restored = read_bytes(&restored_io, &pool, &restored_dir.join(name))
                .await
                .expect("read restored file");
            assert_eq!(&restored, original, "restored bytes mismatch for {name}");
            assert_eq!(xxh3_128(&restored), xxh3_128(original));
        }

        // A local commit_<gen:016x>.qmeta must exist and decode cleanly.
        let entries = restored_io
            .read_dir(&restored_dir)
            .await
            .expect("read restored dir");
        let commit_path = entries
            .iter()
            .find(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .and_then(parse_commit_meta_filename)
                    .is_some()
            })
            .expect("restored commit qmeta present")
            .clone();
        let commit_bytes = read_bytes(&restored_io, &pool, &commit_path)
            .await
            .expect("read commit qmeta");
        let meta = decode_commit_meta(&commit_bytes).expect("decode restored commit qmeta");
        assert_eq!(meta.segments.len(), 1);
        assert!(meta.segments[0].qvec_filename.is_some());
        assert!(meta.segments[0].del_filename.is_some());

        // Independent replay from SimObjectStore must recover identical translog docs.
        let replay = replay_remote_translogs(store.as_ref(), shard_uuid, -1)
            .await
            .expect("independent remote translog replay");
        assert_eq!(replay.replayed_ops.len(), 2);
        assert_eq!(replay.max_seq_no, 1);
    }

    let stats = *shared_stats.lock().expect("stats mutex");
    assert_eq!(stats.segments_downloaded, 9);
    assert_eq!(stats.restores_completed, 3);
    assert_eq!(stats.segment_download_bytes, restored_downloaded_bytes);
    assert_eq!(stats.checksum_failures, 0);
}

#[tokio::test]
async fn corrupted_s3_segment_checksum_is_rejected_without_writing_corrupt_or_tmp_files() {
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let sim = Arc::new(SimObjectStore::with_seed(Arc::clone(&clock), 152));
    let store: Arc<dyn QuorixObjectStore> = Arc::clone(&sim) as Arc<dyn QuorixObjectStore>;
    let shard_uuid = "5f3a1c2e-0000-4000-8000-000000000154";
    let (_ulid, qseg_name, qvec_name, del_name) = segment_file_names(shard_uuid, 0x31);
    let files = vec![
        (qseg_name.clone(), deterministic_bytes(0x31, 8192)),
        (qvec_name, deterministic_bytes(0x32, 512)),
        (del_name, deterministic_bytes(0x33, 128)),
    ];
    let io = Arc::new(SimStorageIo::new());
    let pool = Arc::new(AlignedBufPool::with_capacity(8));
    let shard_dir = PathBuf::from("/primary/corrupt");
    io.create_dir_all(&shard_dir).expect("create shard dir");
    let (manager, handle) =
        bootstrap_shard(&store, shard_uuid, "node-p", 1, clock.now_unix_ms()).await;
    let upload = upload_three_files(
        &io,
        &pool,
        shard_uuid,
        &shard_dir,
        handle,
        &files,
        Arc::new(Mutex::new(RemoteStoreStats::default())),
        1,
    )
    .await;
    let qseg_entry = upload
        .manifest
        .segments
        .iter()
        .find(|entry| entry.file_name == qseg_name)
        .expect("qseg manifest entry");
    let (mut corrupted, _meta) = store
        .get_bytes(&qseg_entry.object_key)
        .await
        .expect("fetch qseg object");
    let mid = corrupted.len() / 2;
    corrupted[mid] ^= 0xFF;
    store
        .put_bytes(&qseg_entry.object_key, corrupted, PutCasMode::Overwrite)
        .await
        .expect("overwrite with corrupted qseg");
    let _ = manager;

    let restored_io = Arc::new(SimStorageIo::new());
    let restored_pool = Arc::new(AlignedBufPool::with_capacity(8));
    let restored_dir = PathBuf::from("/restored/corrupt");
    restored_io
        .create_dir_all(&restored_dir)
        .expect("create restored dir");
    let downloader = RemoteSegmentDownloader::new(
        Arc::clone(&store),
        Arc::clone(&restored_io),
        Arc::clone(&restored_pool),
    );
    let error = downloader
        .restore_shard(shard_uuid, &restored_dir, -1)
        .await
        .expect_err("corrupted S3 segment must fail loudly");
    assert!(
        error.is_checksum_failure(),
        "expected checksum failure, got {error:?}"
    );
    assert!(error.to_string().contains("XXH3-128") || error.to_string().contains("corrupt"));
    let stats = downloader.stats();
    assert_eq!(stats.checksum_failures, 1);
    assert_eq!(stats.restores_completed, 0);

    let entries = restored_io
        .read_dir(&restored_dir)
        .await
        .expect("read restored dir");
    for path in entries {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        assert!(
            !name.ends_with(".tmp"),
            "no corrupt .tmp files may remain: {name}"
        );
        assert!(
            !name.ends_with(".qseg"),
            "no corrupt .qseg files may be written: {name}"
        );
        assert!(
            parse_commit_meta_filename(name).is_none(),
            "no commit metadata may be persisted after failed restore: {name}"
        );
    }
}

#[tokio::test]
async fn replica_downloads_directly_from_s3_with_zero_primary_network_bytes_and_term_gc_reclaims_old_term()
 {
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let sim = Arc::new(SimObjectStore::with_seed(Arc::clone(&clock), 153));
    let store: Arc<dyn QuorixObjectStore> = Arc::clone(&sim) as Arc<dyn QuorixObjectStore>;
    let shard_uuid = "5f3a1c2e-0000-4000-8000-000000000155";
    let primary_io = Arc::new(SimStorageIo::new());
    let pool = Arc::new(AlignedBufPool::with_capacity(8));
    let primary_dir = PathBuf::from("/primary/s3-offload");
    primary_io
        .create_dir_all(&primary_dir)
        .expect("create primary shard dir");
    let stats = Arc::new(Mutex::new(RemoteStoreStats::default()));
    let (manager, handle) =
        bootstrap_shard(&store, shard_uuid, "node-p1", 1, clock.now_unix_ms()).await;

    let (_ulid1, qseg1, qvec1, del1) = segment_file_names(shard_uuid, 0x41);
    let old_files = vec![
        (qseg1.clone(), deterministic_bytes(0x41, 8192)),
        (qvec1.clone(), deterministic_bytes(0x42, 256)),
        (del1.clone(), deterministic_bytes(0x43, 64)),
    ];
    let upload_term1 = upload_three_files(
        &primary_io,
        &pool,
        shard_uuid,
        &primary_dir,
        handle,
        &old_files,
        Arc::clone(&stats),
        1,
    )
    .await;
    let old_keys: Vec<String> = upload_term1
        .manifest
        .segments
        .iter()
        .map(|entry| entry.object_key.clone())
        .collect();
    assert_eq!(old_keys.len(), 3);
    assert!(
        old_keys
            .iter()
            .all(|key| key.contains("/terms/0000000000000001/"))
    );

    // Failover bumps the authoritative primary term to 2.
    let lease2 = manager
        .failover_takeover(shard_uuid, "node-p2", clock.now_unix_ms() + 1_000)
        .await
        .expect("failover takeover");
    assert_eq!(lease2.manifest.primary_term, 2);
    for (name, _) in &old_files {
        primary_io
            .remove_file(&primary_dir.join(name))
            .await
            .expect("remove superseded local segment");
    }

    // New term-2 primary uploads the merged replacement segment and auto-runs term GC.
    let (_ulid2, qseg2, qvec2, del2) = segment_file_names(shard_uuid, 0x51);
    let new_files = vec![
        (qseg2.clone(), deterministic_bytes(0x51, 16384)),
        (qvec2.clone(), deterministic_bytes(0x52, 384)),
        (del2.clone(), deterministic_bytes(0x53, 96)),
    ];
    let handle2 = FencedPrimaryHandle::new(Arc::clone(&manager), lease2);
    for (name, bytes) in &new_files {
        write_bytes(&primary_io, &pool, &primary_dir.join(name), bytes).await;
    }
    let uploader2 = RemoteSegmentUploader::new(
        Arc::clone(&primary_io),
        Arc::clone(&pool),
        shard_uuid.to_owned(),
        primary_dir.clone(),
        handle2,
    )
    .with_stats(Arc::clone(&stats))
    .with_term_gc(true);
    let upload_term2 = uploader2
        .upload_pending(2)
        .await
        .expect("term 2 upload with term GC");
    assert_eq!(upload_term2.uploaded_files.len(), 3);
    let gc_report = upload_term2
        .term_gc
        .as_ref()
        .expect("term GC report present");
    assert!(
        gc_report.deleted_objects >= 3,
        "expected all superseded term-1 blobs deleted, got {gc_report:?}"
    );
    assert_eq!(upload_term2.manifest.segments.len(), 3);
    assert!(
        upload_term2
            .manifest
            .segments
            .iter()
            .all(|entry| entry.primary_term == 2)
    );

    for old_key in &old_keys {
        assert!(
            store.head(old_key).await.is_err(),
            "superseded term-1 orphan blob must be deleted by term GC: {old_key}"
        );
    }
    let upload_stats = *stats.lock().expect("stats mutex");
    assert_eq!(
        upload_stats.term_gc_deleted_objects,
        gc_report.deleted_objects as u64
    );

    // Replica restores directly from SimObjectStore with zero primary network bytes.
    let replica_io = Arc::new(SimStorageIo::new());
    let replica_pool = Arc::new(AlignedBufPool::with_capacity(8));
    let replica_dir = PathBuf::from("/replica/s3-offload");
    replica_io
        .create_dir_all(&replica_dir)
        .expect("create replica shard dir");
    let gets_before = sim.stats().gets;
    let downloader = RemoteSegmentDownloader::new(
        Arc::clone(&store),
        Arc::clone(&replica_io),
        Arc::clone(&replica_pool),
    )
    .with_stats(Arc::clone(&stats));
    let restore = downloader
        .restore_shard(shard_uuid, &replica_dir, -1)
        .await
        .expect("replica restore from S3");
    assert_eq!(restore.primary_network_bytes, 0);
    assert_eq!(restore.downloaded_files.len(), 3);
    assert!(
        sim.stats().gets > gets_before,
        "replica must read blobs directly from SimObjectStore"
    );
    for (name, original) in &new_files {
        let bytes = read_bytes(&replica_io, &replica_pool, &replica_dir.join(name))
            .await
            .expect("read replica restored file");
        assert_eq!(&bytes, original);
    }
}
