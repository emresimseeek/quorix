//! Integration tests for `_reindex`, `_update_by_query`, `_delete_by_query`, auto-slicing,
//! live `_rethrottle`, `TaskRegistry` async execution/cancellation, remote HTTP/1.1 scroll
//! pagination (both `Content-Length` and chunked transfer encoding), `reindex.remote.whitelist`
//! enforcement, and fail-closed `SecurityContext` checks.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use quorix_common::{BoxFuture, Principal, QuorixError, QuorixResult, SecurityContext, Tenant};
use quorix_search::{
    ByQueryExecutionResult, ByQueryIndexBackend, ByQueryResponse, ByQueryScanBatch, ByQueryService,
    ByQuerySourceDoc, ByQueryWriteOp, ByQueryWriteOutcome, ConflictsPolicy, DeleteByQueryRequest,
    OpType, ReindexDest, ReindexRequest, ReindexSource, RemoteSourceConfig, RemoteWhitelist,
    SliceRef, SlicesSpec, TaskRegistry, UpdateByQueryRequest, doc_in_slice,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::runtime::Builder;

fn run_async<F: std::future::Future<Output = ()>>(fut: F) {
    let rt = Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime");
    rt.block_on(fut);
}

fn sec(username: &str, tenant: Tenant, roles: &[&str]) -> SecurityContext {
    SecurityContext::new(
        Principal::new(username).with_roles(roles.iter().map(|r| (*r).to_owned()).collect()),
        tenant,
        1,
    )
}

#[derive(Default)]
struct InMemoryState {
    shards: BTreeMap<String, usize>,
    docs: BTreeMap<String, BTreeMap<String, ByQuerySourceDoc>>,
    conflicts: HashSet<(String, String)>,
    denied_reads: HashSet<String>,
    denied_writes: HashSet<String>,
    refreshed: Vec<String>,
}

struct InMemoryByQueryBackend {
    state: Mutex<InMemoryState>,
    write_delay: Option<Duration>,
}

impl InMemoryByQueryBackend {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(InMemoryState::default()),
            write_delay: None,
        })
    }

    fn with_write_delay(delay: Duration) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(InMemoryState::default()),
            write_delay: Some(delay),
        })
    }

    fn set_shards(&self, index: &str, shards: usize) {
        self.state
            .lock()
            .unwrap()
            .shards
            .insert(index.to_owned(), shards);
    }

    fn insert_doc(&self, index: &str, id: &str, source_json: &str) {
        let mut guard = self.state.lock().unwrap();
        guard.docs.entry(index.to_owned()).or_default().insert(
            id.to_owned(),
            ByQuerySourceDoc {
                index: index.to_owned(),
                id: id.to_owned(),
                routing: None,
                seq_no: Some(1),
                primary_term: Some(1),
                version: Some(1),
                source_json: source_json.to_owned(),
            },
        );
    }

    fn mark_conflict(&self, index: &str, id: &str) {
        self.state
            .lock()
            .unwrap()
            .conflicts
            .insert((index.to_owned(), id.to_owned()));
    }

    fn deny_read_for(&self, username: &str) {
        self.state
            .lock()
            .unwrap()
            .denied_reads
            .insert(username.to_owned());
    }

    fn deny_write_for(&self, username: &str) {
        self.state
            .lock()
            .unwrap()
            .denied_writes
            .insert(username.to_owned());
    }

    fn doc_count(&self, index: &str) -> usize {
        self.state
            .lock()
            .unwrap()
            .docs
            .get(index)
            .map_or(0, BTreeMap::len)
    }

    fn get_doc(&self, index: &str, id: &str) -> Option<ByQuerySourceDoc> {
        self.state
            .lock()
            .unwrap()
            .docs
            .get(index)
            .and_then(|m| m.get(id).cloned())
    }

    fn refreshed(&self) -> Vec<String> {
        self.state.lock().unwrap().refreshed.clone()
    }
}

impl ByQueryIndexBackend for InMemoryByQueryBackend {
    fn source_shard_count<'a>(
        &'a self,
        indices: &'a [String],
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<usize>> {
        Box::pin(async move {
            let guard = self.state.lock().unwrap();
            if guard.denied_reads.contains(&sec.principal.username) {
                return Err(QuorixError::Forbidden {
                    reason: format!("read denied for [{}]", sec.principal.username),
                });
            }
            let total = indices
                .iter()
                .map(|idx| guard.shards.get(idx).copied().unwrap_or(1))
                .sum();
            Ok(total)
        })
    }

    fn scan_batch<'a>(
        &'a self,
        indices: &'a [String],
        query_json: Option<&'a str>,
        _routing: Option<&'a str>,
        slice: Option<SliceRef>,
        cursor: Option<&'a str>,
        batch_size: usize,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<ByQueryScanBatch>> {
        Box::pin(async move {
            let guard = self.state.lock().unwrap();
            if guard.denied_reads.contains(&sec.principal.username) {
                return Err(QuorixError::Forbidden {
                    reason: format!("read denied for [{}]", sec.principal.username),
                });
            }

            let mut matched = Vec::new();
            for idx in indices {
                if let Some(map) = guard.docs.get(idx) {
                    for doc in map.values() {
                        if let Some(sl) = slice
                            && !doc_in_slice(&doc.id, sl)
                        {
                            continue;
                        }
                        if let Some(q) = query_json
                            && !q.is_empty()
                            && !doc.source_json.contains(q)
                        {
                            continue;
                        }
                        matched.push(doc.clone());
                    }
                }
            }

            let total = matched.len() as u64;
            let offset: usize = cursor.and_then(|c| c.parse().ok()).unwrap_or(0);
            let end = offset.saturating_add(batch_size).min(matched.len());
            let docs = if offset < matched.len() {
                matched[offset..end].to_vec()
            } else {
                Vec::new()
            };
            let next_cursor = (end < matched.len()).then(|| end.to_string());
            Ok(ByQueryScanBatch {
                docs,
                total,
                next_cursor,
            })
        })
    }

    fn apply_write<'a>(
        &'a self,
        op: ByQueryWriteOp,
        doc: ByQuerySourceDoc,
        _routing: Option<&'a str>,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<ByQueryWriteOutcome>> {
        Box::pin(async move {
            if let Some(delay) = self.write_delay {
                tokio::time::sleep(delay).await;
            }
            let mut guard = self.state.lock().unwrap();
            if guard.denied_writes.contains(&sec.principal.username) {
                return Err(QuorixError::Forbidden {
                    reason: format!("write denied for [{}]", sec.principal.username),
                });
            }

            if guard
                .conflicts
                .contains(&(doc.index.clone(), doc.id.clone()))
            {
                return Ok(ByQueryWriteOutcome::VersionConflict {
                    reason: format!("version conflict on [{}/{}]", doc.index, doc.id),
                });
            }

            let index_map = guard.docs.entry(doc.index.clone()).or_default();
            match op {
                ByQueryWriteOp::Index => {
                    let existed = index_map.insert(doc.id.clone(), doc).is_some();
                    Ok(if existed {
                        ByQueryWriteOutcome::Updated
                    } else {
                        ByQueryWriteOutcome::Created
                    })
                }
                ByQueryWriteOp::Create => {
                    if index_map.contains_key(&doc.id) {
                        Ok(ByQueryWriteOutcome::VersionConflict {
                            reason: format!(
                                "document already exists on create [{}/{}]",
                                doc.index, doc.id
                            ),
                        })
                    } else {
                        index_map.insert(doc.id.clone(), doc);
                        Ok(ByQueryWriteOutcome::Created)
                    }
                }
                ByQueryWriteOp::Update => {
                    index_map.insert(doc.id.clone(), doc);
                    Ok(ByQueryWriteOutcome::Updated)
                }
                ByQueryWriteOp::Delete => {
                    let removed = index_map.remove(&doc.id).is_some();
                    Ok(if removed {
                        ByQueryWriteOutcome::Deleted
                    } else {
                        ByQueryWriteOutcome::Noop
                    })
                }
            }
        })
    }

    fn refresh_index<'a>(
        &'a self,
        index: &'a str,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, QuorixResult<()>> {
        Box::pin(async move {
            let mut guard = self.state.lock().unwrap();
            if guard.denied_writes.contains(&sec.principal.username) {
                return Err(QuorixError::Forbidden {
                    reason: format!("refresh denied for [{}]", sec.principal.username),
                });
            }
            guard.refreshed.push(index.to_owned());
            Ok(())
        })
    }
}

fn make_service(
    backend: Arc<InMemoryByQueryBackend>,
    whitelist: RemoteWhitelist,
) -> (ByQueryService, Arc<TaskRegistry>) {
    let tasks = Arc::new(TaskRegistry::new(
        "node-1",
        "quorix-node-1",
        vec!["data".to_owned()],
    ));
    let svc = ByQueryService::new(backend, Arc::clone(&tasks), whitelist);
    (svc, tasks)
}

#[test]
fn local_reindex_normal_max_docs_and_op_type_create() {
    run_async(async {
        let backend = InMemoryByQueryBackend::new();
        for i in 0..10 {
            backend.insert_doc("src", &format!("doc-{i}"), &format!("{{\"n\":{i}}}"));
        }
        backend.insert_doc("dst_create", "doc-0", "{\"existing\":true}");

        let (svc, tasks) = make_service(Arc::clone(&backend), RemoteWhitelist::empty());
        let user = sec("alice", Tenant::Global, &[]);

        // Normal reindex with refresh
        let res = svc
            .reindex(
                ReindexRequest {
                    source: ReindexSource {
                        index: vec!["src".to_owned()],
                        size: Some(4),
                        ..ReindexSource::default()
                    },
                    dest: ReindexDest::new("dst"),
                    conflicts: ConflictsPolicy::Abort,
                    max_docs: None,
                    size: None,
                    slices: None,
                    requests_per_second: None,
                    wait_for_completion: true,
                    script_source: None,
                    script_lang: None,
                    routing: None,
                    refresh: true,
                    scroll: None,
                },
                &user,
            )
            .await
            .unwrap();
        let ByQueryExecutionResult::Completed(resp) = res else {
            panic!("expected completed response");
        };
        assert_eq!(resp.total, 10);
        assert_eq!(resp.created, 10);
        assert_eq!(resp.updated, 0);
        assert_eq!(resp.batches, 3);
        assert_eq!(resp.requests_per_second, -1.0);
        assert!(resp.failures.is_empty());
        assert_eq!(backend.doc_count("dst"), 10);
        assert_eq!(backend.refreshed(), vec!["dst"]);
        assert_eq!(tasks.active_count(), 0);

        // Verify exact OpenSearch 3.10.1 JSON envelope round-trip
        let json = sonic_rs::to_string(&resp).unwrap();
        let decoded: ByQueryResponse = sonic_rs::from_str(&json).unwrap();
        assert_eq!(decoded.total, 10);
        assert_eq!(decoded.retries.bulk, 0);
        assert_eq!(decoded.retries.search, 0);

        // max_docs cap
        let res = svc
            .reindex(
                ReindexRequest {
                    source: ReindexSource {
                        index: vec!["src".to_owned()],
                        ..ReindexSource::default()
                    },
                    dest: ReindexDest::new("dst_cap"),
                    conflicts: ConflictsPolicy::Abort,
                    max_docs: Some(3),
                    size: None,
                    slices: None,
                    requests_per_second: None,
                    wait_for_completion: true,
                    script_source: None,
                    script_lang: None,
                    routing: None,
                    refresh: false,
                    scroll: None,
                },
                &user,
            )
            .await
            .unwrap();
        let ByQueryExecutionResult::Completed(resp) = res else {
            panic!("expected completed response");
        };
        assert_eq!(resp.total, 3);
        assert_eq!(backend.doc_count("dst_cap"), 3);

        // op_type: create with conflicts: proceed skips existing doc-0
        let res = svc
            .reindex(
                ReindexRequest {
                    source: ReindexSource {
                        index: vec!["src".to_owned()],
                        ..ReindexSource::default()
                    },
                    dest: ReindexDest {
                        index: "dst_create".to_owned(),
                        op_type: OpType::Create,
                        ..ReindexDest::new("dst_create")
                    },
                    conflicts: ConflictsPolicy::Proceed,
                    max_docs: None,
                    size: None,
                    slices: None,
                    requests_per_second: None,
                    wait_for_completion: true,
                    script_source: None,
                    script_lang: None,
                    routing: None,
                    refresh: false,
                    scroll: None,
                },
                &user,
            )
            .await
            .unwrap();
        let ByQueryExecutionResult::Completed(resp) = res else {
            panic!("expected completed response");
        };
        assert_eq!(resp.created, 9);
        assert_eq!(resp.version_conflicts, 1);
        assert!(resp.failures.is_empty());

        // op_type: create with conflicts: abort stops on conflict and emits failure entry
        let res = svc
            .reindex(
                ReindexRequest {
                    source: ReindexSource {
                        index: vec!["src".to_owned()],
                        ..ReindexSource::default()
                    },
                    dest: ReindexDest {
                        index: "dst_create".to_owned(),
                        op_type: OpType::Create,
                        ..ReindexDest::new("dst_create")
                    },
                    conflicts: ConflictsPolicy::Abort,
                    max_docs: None,
                    size: None,
                    slices: None,
                    requests_per_second: None,
                    wait_for_completion: true,
                    script_source: None,
                    script_lang: None,
                    routing: None,
                    refresh: false,
                    scroll: None,
                },
                &user,
            )
            .await
            .unwrap();
        let ByQueryExecutionResult::Completed(resp) = res else {
            panic!("expected completed response");
        };
        assert_eq!(resp.version_conflicts, 1);
        assert_eq!(resp.failures.len(), 1);
        assert_eq!(resp.failures[0].status, 409);
        assert_eq!(
            resp.failures[0].cause.cause_type,
            "version_conflict_engine_exception"
        );
    });
}

#[test]
fn local_reindex_slices_auto_and_explicit() {
    run_async(async {
        let backend = InMemoryByQueryBackend::new();
        backend.set_shards("src_sharded", 3);
        for i in 0..40 {
            backend.insert_doc("src_sharded", &format!("id-{i}"), &format!("{{\"i\":{i}}}"));
        }

        let (svc, _tasks) = make_service(Arc::clone(&backend), RemoteWhitelist::empty());
        let user = sec("alice", Tenant::Global, &[]);

        // slices: "auto" -> 3 slices matching source shard count
        let res = svc
            .reindex(
                ReindexRequest {
                    source: ReindexSource {
                        index: vec!["src_sharded".to_owned()],
                        ..ReindexSource::default()
                    },
                    dest: ReindexDest::new("dst_auto"),
                    conflicts: ConflictsPolicy::Abort,
                    max_docs: None,
                    size: Some(5),
                    slices: Some(SlicesSpec::Auto),
                    requests_per_second: None,
                    wait_for_completion: true,
                    script_source: None,
                    script_lang: None,
                    routing: None,
                    refresh: false,
                    scroll: None,
                },
                &user,
            )
            .await
            .unwrap();
        let ByQueryExecutionResult::Completed(resp) = res else {
            panic!("expected completed");
        };
        assert_eq!(resp.total, 40);
        assert_eq!(resp.created, 40);
        assert_eq!(resp.slices.len(), 3);
        assert_eq!(backend.doc_count("dst_auto"), 40);

        // explicit slices: 4
        let res = svc
            .reindex(
                ReindexRequest {
                    source: ReindexSource {
                        index: vec!["src_sharded".to_owned()],
                        ..ReindexSource::default()
                    },
                    dest: ReindexDest::new("dst_4"),
                    conflicts: ConflictsPolicy::Abort,
                    max_docs: None,
                    size: Some(4),
                    slices: Some(SlicesSpec::Count(4)),
                    requests_per_second: None,
                    wait_for_completion: true,
                    script_source: None,
                    script_lang: None,
                    routing: None,
                    refresh: false,
                    scroll: None,
                },
                &user,
            )
            .await
            .unwrap();
        let ByQueryExecutionResult::Completed(resp) = res else {
            panic!("expected completed");
        };
        assert_eq!(resp.total, 40);
        assert_eq!(resp.slices.len(), 4);
        assert_eq!(backend.doc_count("dst_4"), 40);
    });
}

#[test]
fn update_and_delete_by_query_with_conflicts_and_task_cancel() {
    run_async(async {
        let backend = InMemoryByQueryBackend::new();
        backend.insert_doc("logs", "1", "{\"level\":\"error\",\"msg\":\"a\"}");
        backend.insert_doc("logs", "2", "{\"level\":\"info\",\"msg\":\"b\"}");
        backend.insert_doc("logs", "3", "{\"level\":\"error\",\"msg\":\"c\"}");
        backend.mark_conflict("logs", "3");

        let (svc_base, _) = make_service(Arc::clone(&backend), RemoteWhitelist::empty());
        let svc = svc_base.with_doc_transform(Arc::new(|doc| {
            doc.source_json = doc.source_json.replace("\"error\"", "\"warn\"");
            Ok(true)
        }));
        let user = sec("ops", Tenant::Global, &[]);

        // update_by_query matching subset "error" with conflicts: proceed
        let res = svc
            .update_by_query(
                UpdateByQueryRequest {
                    indices: vec!["logs".to_owned()],
                    query_json: Some("\"level\":\"error\"".to_owned()),
                    script_source: None,
                    script_lang: None,
                    conflicts: ConflictsPolicy::Proceed,
                    max_docs: None,
                    size: None,
                    slices: None,
                    requests_per_second: None,
                    wait_for_completion: true,
                    routing: None,
                    refresh: false,
                },
                &user,
            )
            .await
            .unwrap();
        let ByQueryExecutionResult::Completed(resp) = res else {
            panic!("expected completed");
        };
        assert_eq!(resp.updated, 1);
        assert_eq!(resp.version_conflicts, 1);
        assert!(
            backend
                .get_doc("logs", "1")
                .unwrap()
                .source_json
                .contains("\"warn\"")
        );

        // delete_by_query matching "info"
        let res = svc
            .delete_by_query(
                DeleteByQueryRequest {
                    indices: vec!["logs".to_owned()],
                    query_json: Some("\"level\":\"info\"".to_owned()),
                    conflicts: ConflictsPolicy::Abort,
                    max_docs: None,
                    size: None,
                    slices: None,
                    requests_per_second: None,
                    wait_for_completion: true,
                    routing: None,
                    refresh: false,
                },
                &user,
            )
            .await
            .unwrap();
        let ByQueryExecutionResult::Completed(resp) = res else {
            panic!("expected completed");
        };
        assert_eq!(resp.deleted, 1);
        assert!(backend.get_doc("logs", "2").is_none());

        // Async wait_for_completion=false + TaskRegistry tracking + cancellation
        let slow_backend = InMemoryByQueryBackend::with_write_delay(Duration::from_millis(15));
        for i in 0..30 {
            slow_backend.insert_doc("slow", &format!("d-{i}"), "{\"k\":\"v\"}");
        }
        let (slow_svc, slow_tasks) = make_service(slow_backend, RemoteWhitelist::empty());

        let submitted = slow_svc
            .delete_by_query(
                DeleteByQueryRequest {
                    indices: vec!["slow".to_owned()],
                    query_json: None,
                    conflicts: ConflictsPolicy::Abort,
                    max_docs: None,
                    size: Some(2),
                    slices: None,
                    requests_per_second: None,
                    wait_for_completion: false,
                    routing: None,
                    refresh: false,
                },
                &user,
            )
            .await
            .unwrap();
        let ByQueryExecutionResult::Task(task_resp) = submitted else {
            panic!("expected task handle");
        };
        assert!(task_resp.task.starts_with("node-1:"));

        // Task is visible to owner in TaskRegistry
        let info = slow_tasks.get_task(&task_resp.task, true, &user).unwrap();
        assert!(!info.completed);

        // Cancel via TaskRegistry
        let cancel_resp = slow_tasks.cancel_task(&task_resp.task, &user).unwrap();
        assert_eq!(cancel_resp.cancelled_count(), 1);

        // Wait for background task to exit and deregister
        let deadline = Instant::now() + Duration::from_secs(2);
        while slow_tasks.active_count() > 0 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(slow_tasks.active_count(), 0);
    });
}

#[test]
fn throttle_and_live_rethrottle_speedup() {
    run_async(async {
        let backend = InMemoryByQueryBackend::new();
        for i in 0..6 {
            backend.insert_doc("t_src", &format!("d-{i}"), "{\"v\":1}");
        }

        let (svc, tasks) = make_service(Arc::clone(&backend), RemoteWhitelist::empty());
        let alice = sec("alice", Tenant::Global, &[]);
        let bob = sec("bob", Tenant::Custom("other".to_owned()), &[]);

        // Start heavily throttled (2 req/sec -> 6 docs would take ~2.5s without rethrottle)
        let started = Instant::now();
        let submitted = svc
            .reindex(
                ReindexRequest {
                    source: ReindexSource {
                        index: vec!["t_src".to_owned()],
                        ..ReindexSource::default()
                    },
                    dest: ReindexDest::new("t_dst"),
                    conflicts: ConflictsPolicy::Abort,
                    max_docs: None,
                    size: Some(6),
                    slices: None,
                    requests_per_second: Some(2.0),
                    wait_for_completion: false,
                    script_source: None,
                    script_lang: None,
                    routing: None,
                    refresh: false,
                    scroll: None,
                },
                &alice,
            )
            .await
            .unwrap();
        let ByQueryExecutionResult::Task(task_resp) = submitted else {
            panic!("expected task handle");
        };

        // Let the first doc acquire and the second doc enter throttle wait
        tokio::time::sleep(Duration::from_millis(40)).await;

        // Cross-tenant caller cannot rethrottle alice's task
        let err = svc.rethrottle(&task_resp.task, -1.0, &bob).unwrap_err();
        assert!(matches!(err, QuorixError::Forbidden { .. }));

        // Live rethrottle to unlimited (-1.0) must wake waiter immediately
        let r_resp = svc.rethrottle(&task_resp.task, -1.0, &alice).unwrap();
        assert_eq!(r_resp.requests_per_second, -1.0);

        let deadline = Instant::now() + Duration::from_secs(1);
        while tasks.active_count() > 0 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(tasks.active_count(), 0);
        assert_eq!(backend.doc_count("t_dst"), 6);
        // Should finish far faster than the un-rethrottled 2.5s schedule
        assert!(started.elapsed() < Duration::from_millis(800));
    });
}

#[test]
fn remote_reindex_real_http_scroll_chunked_and_whitelist() {
    run_async(async {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let cleared = Arc::new(AtomicBool::new(false));
        let cleared_bg = Arc::clone(&cleared);
        let hits_served = Arc::new(AtomicUsize::new(0));
        let hits_bg = Arc::clone(&hits_served);

        // Mock OpenSearch 3.10.1 server:
        //  - Page 1 (`POST /remote_src/_search?scroll=...`): Content-Length response
        //  - Page 2 (`POST /_search/scroll`): Transfer-Encoding: chunked response
        //  - Page 3 (`POST /_search/scroll`): empty hits terminating scroll
        //  - Clear (`DELETE /_search/scroll`): sets `cleared = true`
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 4096];
                let n = match sock.read(&mut buf).await {
                    Ok(n) if n > 0 => n,
                    _ => break,
                };
                let req = String::from_utf8_lossy(&buf[..n]);
                let first_line = req.lines().next().unwrap_or("");

                let mut should_break = false;
                if first_line.starts_with("POST /remote_src/_search?scroll=") {
                    let body = r#"{"_scroll_id":"sc-1","hits":{"total":{"value":3,"relation":"eq"},"hits":[{"_index":"remote_src","_id":"r1","_source":{"msg":"one"}},{"_index":"remote_src","_id":"r2","_source":{"msg":"two"}}]}}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    hits_bg.fetch_add(2, Ordering::SeqCst);
                } else if first_line.starts_with("POST /_search/scroll") {
                    let step = hits_bg.load(Ordering::SeqCst);
                    let body = if step < 3 {
                        hits_bg.fetch_add(1, Ordering::SeqCst);
                        r#"{"_scroll_id":"sc-2","hits":{"total":{"value":3,"relation":"eq"},"hits":[{"_index":"remote_src","_id":"r3","_source":{"msg":"three"}}]}}"#
                    } else {
                        r#"{"_scroll_id":"sc-2","hits":{"total":{"value":3,"relation":"eq"},"hits":[]}}"#
                    };
                    // Encode as two HTTP/1.1 chunks
                    let mid = body.len() / 2;
                    let c1 = &body[..mid];
                    let c2 = &body[mid..];
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{c1}\r\n{:x}\r\n{c2}\r\n0\r\n\r\n",
                        c1.len(),
                        c2.len()
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                } else if first_line.starts_with("DELETE /_search/scroll") {
                    cleared_bg.store(true, Ordering::SeqCst);
                    let body = r#"{"succeeded":true,"num_freed":1}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    should_break = true;
                }
                let _ = sock.shutdown().await;
                let mut drain = [0u8; 256];
                while let Ok(r) = sock.read(&mut drain).await {
                    if r == 0 {
                        break;
                    }
                }
                if should_break {
                    break;
                }
            }
        });

        let backend = InMemoryByQueryBackend::new();
        let wl = RemoteWhitelist::from_entries([addr.to_string()]).unwrap();
        let (svc, _) = make_service(Arc::clone(&backend), wl);
        let user = sec("migrator", Tenant::Global, &[]);

        // Disallowed host rejected immediately with Forbidden (403)
        let denied = svc
            .reindex(
                ReindexRequest {
                    source: ReindexSource {
                        index: vec!["remote_src".to_owned()],
                        remote: Some(RemoteSourceConfig::new("http://127.0.0.1:1")),
                        ..ReindexSource::default()
                    },
                    dest: ReindexDest::new("local_dst"),
                    conflicts: ConflictsPolicy::Abort,
                    max_docs: None,
                    size: Some(2),
                    slices: None,
                    requests_per_second: None,
                    wait_for_completion: true,
                    script_source: None,
                    script_lang: None,
                    routing: None,
                    refresh: false,
                    scroll: None,
                },
                &user,
            )
            .await
            .unwrap_err();
        assert!(matches!(denied, QuorixError::Forbidden { .. }));

        // Whitelisted remote host succeeds across Content-Length + chunked pages + scroll clear
        let res = svc
            .reindex(
                ReindexRequest {
                    source: ReindexSource {
                        index: vec!["remote_src".to_owned()],
                        remote: Some(RemoteSourceConfig::new(format!("http://{addr}"))),
                        ..ReindexSource::default()
                    },
                    dest: ReindexDest::new("local_dst"),
                    conflicts: ConflictsPolicy::Abort,
                    max_docs: None,
                    size: Some(2),
                    slices: None,
                    requests_per_second: None,
                    wait_for_completion: true,
                    script_source: None,
                    script_lang: None,
                    routing: None,
                    refresh: false,
                    scroll: Some("1m".to_owned()),
                },
                &user,
            )
            .await
            .unwrap();
        let ByQueryExecutionResult::Completed(resp) = res else {
            panic!("expected completed response");
        };
        assert_eq!(resp.total, 3);
        assert_eq!(resp.created, 3);
        assert_eq!(backend.doc_count("local_dst"), 3);
        assert_eq!(
            backend.get_doc("local_dst", "r3").unwrap().source_json,
            r#"{"msg":"three"}"#
        );
        assert!(cleared.load(Ordering::SeqCst));

        let _ = server.await;
    });
}

#[test]
fn security_context_fail_closed_on_reads_and_writes() {
    run_async(async {
        let backend = InMemoryByQueryBackend::new();
        backend.insert_doc("sec_src", "1", "{\"a\":1}");
        backend.deny_read_for("no_read");
        backend.deny_write_for("no_write");

        let (svc, tasks) = make_service(backend, RemoteWhitelist::empty());

        let err_read = svc
            .reindex(
                ReindexRequest {
                    source: ReindexSource {
                        index: vec!["sec_src".to_owned()],
                        ..ReindexSource::default()
                    },
                    dest: ReindexDest::new("sec_dst"),
                    conflicts: ConflictsPolicy::Abort,
                    max_docs: None,
                    size: None,
                    slices: None,
                    requests_per_second: None,
                    wait_for_completion: true,
                    script_source: None,
                    script_lang: None,
                    routing: None,
                    refresh: false,
                    scroll: None,
                },
                &sec("no_read", Tenant::Global, &[]),
            )
            .await
            .unwrap_err();
        assert!(matches!(err_read, QuorixError::Forbidden { .. }));

        let err_write = svc
            .reindex(
                ReindexRequest {
                    source: ReindexSource {
                        index: vec!["sec_src".to_owned()],
                        ..ReindexSource::default()
                    },
                    dest: ReindexDest::new("sec_dst"),
                    conflicts: ConflictsPolicy::Abort,
                    max_docs: None,
                    size: None,
                    slices: None,
                    requests_per_second: None,
                    wait_for_completion: true,
                    script_source: None,
                    script_lang: None,
                    routing: None,
                    refresh: false,
                    scroll: None,
                },
                &sec("no_write", Tenant::Global, &[]),
            )
            .await
            .unwrap_err();
        assert!(matches!(err_write, QuorixError::Forbidden { .. }));
        assert_eq!(tasks.active_count(), 0);
    });
}
