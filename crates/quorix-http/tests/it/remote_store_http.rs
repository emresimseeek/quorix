//! End-to-end HTTP tests: `POST /_remotestore/_restore` and `GET /_stats`
//! remote-store upload/download counters over a real `QuorixHttpServer` + `SimObjectStore`.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{HeaderMap, Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_cluster::remote_segments::{
    AlignedBufPool, OpenFlags, PAGE_SIZE, QuorixObjectStore, RandomReadWrite, SimObjectStore,
    SimStorageIo, StorageIo, SyncMode,
};
use quorix_cluster::{
    BulkWalOpInput, FencedPrimaryHandle, RegisteredRemoteStoreRestoreCoordinator,
    RemoteManifestManager, RemoteRootManifest, RemoteSegmentUploader, RemoteStoreStats,
    RemoteTranslogConfig, RemoteTranslogUploader, TranslogDurabilityMode, compute_xxh3_128_halves,
};
use quorix_common::{
    BreakerLimits, CircuitBreakerRegistry, QuorixClock, QuorixResult, SegmentUlid, SimClock,
};
use quorix_http::{
    FullBytesBody, HttpServerConfig, QuorixHttpServer, ServerHandle, SingleNodeEngine,
    UnifiedHttpHandler,
};
use serde_json::{Value, json};
use tokio::net::TcpStream;

async fn read_response_bytes(body: Incoming) -> Bytes {
    let mut out = Vec::new();
    let mut body = pin!(body);
    while let Some(frame_res) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
        let frame = frame_res.expect("response body frame");
        if let Ok(chunk) = frame.into_data() {
            out.extend_from_slice(&chunk);
        }
    }
    Bytes::from(out)
}

struct Node {
    addr: SocketAddr,
    handle: Option<ServerHandle>,
}

struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    body: Bytes,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "response is not JSON ({e}): {}",
                String::from_utf8_lossy(&self.body)
            )
        })
    }
}

fn breakers() -> CircuitBreakerRegistry {
    let limit = 256 * 1024 * 1024;
    CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent: limit,
            request: limit,
            in_flight_requests: limit,
            fielddata: limit,
            knn: limit,
            script: limit,
        },
        0,
    )
}

async fn start_node(engine: Arc<SingleNodeEngine>) -> Node {
    let config = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_header_read_timeout(Duration::from_secs(5));
    let info = config.handshake.clone();
    let server = QuorixHttpServer::bind(config, breakers())
        .await
        .expect("bind");
    let addr = server.local_addr();
    let handler = Arc::new(UnifiedHttpHandler::new(engine, info));
    let handle = server.start(handler);
    Node {
        addr,
        handle: Some(handle),
    }
}

impl Node {
    async fn send(&self, method: Method, uri: &str, body: Option<&str>) -> Reply {
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let io = TokioIo::new(stream);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
            .await
            .expect("http1 handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });

        let mut builder = Request::builder()
            .method(method)
            .uri(uri)
            .header("host", format!("127.0.0.1:{}", self.addr.port()));
        let bytes = match body {
            Some(s) => {
                builder =
                    builder.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
                Bytes::copy_from_slice(s.as_bytes())
            }
            None => Bytes::new(),
        };
        let req = builder.body(FullBytesBody::new(bytes)).expect("build req");
        let resp = sender.send_request(req).await.expect("send req");
        let status = resp.status();
        let headers = resp.headers().clone();
        let body = read_response_bytes(resp.into_body()).await;
        Reply {
            status,
            headers,
            body,
        }
    }

    async fn post(&self, uri: &str, body: &str) -> Reply {
        self.send(Method::POST, uri, Some(body)).await
    }

    async fn get(&self, uri: &str) -> Reply {
        self.send(Method::GET, uri, None).await
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            handle.shutdown_handle().shutdown();
        }
    }
}

async fn write_bytes(io: &SimStorageIo, pool: &Arc<AlignedBufPool>, path: &Path, data: &[u8]) {
    let file = io
        .open_buffered(path, OpenFlags::create_truncate())
        .await
        .expect("open segment file");
    let mut buf = pool.acquire(PAGE_SIZE.max(data.len().max(PAGE_SIZE)));
    let mut offset = 0usize;
    while offset < data.len() {
        let take = (data.len() - offset).min(buf.cap());
        buf.copy_from_slice(&data[offset..offset + take]);
        let (res, returned) = file.write_at(offset as u64, buf, SyncMode::None).await;
        buf = returned;
        let written = res.expect("write chunk");
        assert!(written > 0);
        offset += written;
    }
    file.fsync().await.expect("fsync");
    drop(file);
    io.fsync_dir(path.parent().expect("parent"))
        .await
        .expect("fsync dir");
}

async fn read_bytes(
    io: &SimStorageIo,
    pool: &Arc<AlignedBufPool>,
    path: &Path,
) -> QuorixResult<Vec<u8>> {
    let file = io.open_buffered(path, OpenFlags::read_only()).await?;
    let len = file.len().await? as usize;
    let mut out = vec![0u8; len];
    let mut buf = pool.acquire(PAGE_SIZE.max(len.max(PAGE_SIZE)));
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
        .map(|index| seed.wrapping_add(((index * 37) ^ (index >> 4)) as u8))
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn post_remotestore_restore_recovers_shards_and_stats_expose_remote_store_counters() {
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let sim = Arc::new(SimObjectStore::with_seed(Arc::clone(&clock), 151));
    let store: Arc<dyn QuorixObjectStore> = Arc::clone(&sim) as Arc<dyn QuorixObjectStore>;
    let manager = Arc::new(RemoteManifestManager::new(Arc::clone(&store)));
    let shard_uuid = "5f3a1c2e-0000-4000-8000-000000000161";
    let manifest = RemoteRootManifest {
        shard_uuid: shard_uuid.to_owned(),
        primary_term: 1,
        segment_gen: 0,
        max_seq_no: -1,
        mapping_version: 0,
        writer_node_id: "node-a".to_owned(),
        segments: Vec::new(),
        translogs: Vec::new(),
        updated_at_ms: clock.now_unix_ms(),
    };
    let lease = manager
        .bootstrap_manifest(&manifest)
        .await
        .expect("bootstrap manifest");
    let handle = FencedPrimaryHandle::new(Arc::clone(&manager), lease);
    let shared_stats = Arc::new(Mutex::new(RemoteStoreStats::default()));

    let primary_io = Arc::new(SimStorageIo::new());
    let primary_pool = Arc::new(AlignedBufPool::with_capacity(8));
    let primary_dir = PathBuf::from("/primary/idx1");
    primary_io
        .create_dir_all(&primary_dir)
        .expect("create primary dir");
    let ulid = SegmentUlid::from_bytes([0x61; 16]);
    let qseg_name = format!("seg_{ulid}.qseg");
    let qvec_name = quorix_index::qvec_filename(ulid);
    let del_name = quorix_index::del_filename(ulid, 1);
    let files = vec![
        (qseg_name.clone(), deterministic_bytes(0x61, 8192)),
        (qvec_name.clone(), deterministic_bytes(0x62, 512)),
        (del_name.clone(), deterministic_bytes(0x63, 128)),
    ];
    for (name, bytes) in &files {
        write_bytes(&primary_io, &primary_pool, &primary_dir.join(name), bytes).await;
    }
    let uploader = RemoteSegmentUploader::new(
        Arc::clone(&primary_io),
        Arc::clone(&primary_pool),
        shard_uuid.to_owned(),
        primary_dir.clone(),
        handle,
    )
    .with_stats(Arc::clone(&shared_stats));
    let upload = uploader
        .upload_pending(-1)
        .await
        .expect("upload segments to SimObjectStore");
    assert_eq!(upload.uploaded_files.len(), 3);

    let (manifest_after_upload, e_tag) = manager
        .load_manifest(shard_uuid)
        .await
        .expect("load manifest");
    let translog_handle = FencedPrimaryHandle::new(
        Arc::clone(&manager),
        quorix_cluster::ManifestLease {
            manifest: manifest_after_upload,
            e_tag,
        },
    );
    let translog = RemoteTranslogUploader::new(
        Arc::clone(&store),
        translog_handle,
        RemoteTranslogConfig::new(TranslogDurabilityMode::Request, 0)
            .with_sync_group_commit_window_ms(5),
    )
    .expect("translog uploader");
    translog
        .append_ops(
            vec![
                BulkWalOpInput::index("doc-1", br#"{"title":"remote one"}"#.to_vec()),
                BulkWalOpInput::index("doc-2", br#"{"title":"remote two"}"#.to_vec()),
            ],
            2,
        )
        .await
        .expect("upload translog");
    drop(translog);

    let replica_io = Arc::new(SimStorageIo::new());
    let replica_pool = Arc::new(AlignedBufPool::with_capacity(8));
    let replica_dir = PathBuf::from("/replica/idx1");
    replica_io
        .create_dir_all(&replica_dir)
        .expect("create replica dir");
    let coordinator = Arc::new(
        RegisteredRemoteStoreRestoreCoordinator::new(
            Arc::clone(&store),
            Arc::clone(&replica_io),
            Arc::clone(&replica_pool),
        )
        .with_stats(Arc::clone(&shared_stats)),
    );
    coordinator.register_shard("idx1", 0, shard_uuid, replica_dir.clone(), -1);

    let engine = quorix_http::new_engine().expect("engine");
    engine
        .create_index(
            "idx1",
            br#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
        )
        .expect("create index");
    engine.register_remote_store_restore_coordinator(Arc::clone(&coordinator));
    let node = start_node(engine).await;

    let restore = node
        .post(
            "/_remotestore/_restore?wait_for_completion=true&restore_all_shards=true",
            r#"{"indices":["idx1"],"restore_all_shards":true}"#,
        )
        .await;
    assert_eq!(restore.status, StatusCode::OK);
    assert_eq!(
        restore
            .headers
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok()),
        Some("application/json; charset=UTF-8")
    );
    let restore_json = restore.json();
    assert_eq!(restore_json["remote_store"]["shards"]["total"], json!(1));
    assert_eq!(
        restore_json["remote_store"]["shards"]["successful"],
        json!(1)
    );
    assert_eq!(restore_json["remote_store"]["shards"]["failed"], json!(0));
    assert_eq!(restore_json["remote_store"]["indices"], json!(["idx1"]));

    let stats_reply = node.get("/_stats").await;
    assert_eq!(stats_reply.status, StatusCode::OK);
    let stats_json = stats_reply.json();
    let remote = &stats_json["remote_store"];
    assert_eq!(remote["segments_uploaded"], json!(3));
    assert_eq!(remote["segments_downloaded"], json!(3));
    assert_eq!(remote["restores_completed"], json!(1));
    assert_eq!(remote["checksum_failures"], json!(0));
    assert_eq!(remote["segments_dedup_skipped"], json!(0));
    assert!(remote["segment_upload_bytes"].as_u64().unwrap_or(0) > 0);
    assert!(remote["segment_download_bytes"].as_u64().unwrap_or(0) > 0);

    // Replica shard directory must contain byte-identical restored files and local commit metadata.
    for (name, original) in &files {
        let restored = read_bytes(&replica_io, &replica_pool, &replica_dir.join(name))
            .await
            .expect("read restored file");
        assert_eq!(&restored, original);
        assert_eq!(
            compute_xxh3_128_halves(&restored),
            compute_xxh3_128_halves(original)
        );
    }
    let entries = replica_io
        .read_dir(&replica_dir)
        .await
        .expect("read replica dir");
    assert!(
        entries.iter().any(|path| path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|name| name.starts_with("commit_") && name.ends_with(".qmeta"))),
        "expected restored commit_<gen>.qmeta in replica shard dir"
    );
}
