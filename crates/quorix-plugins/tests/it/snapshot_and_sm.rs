//! Integration tests for XXH3-128 incremental Snapshot/Restore, Repository Registry,
//! 3.10 Post-Restore Hooks, and Snapshot Management (SM) lifecycle.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use quorix_common::BoxFuture;
use quorix_common::{NodeId, QuorixClock, SecurityContext, SimClock};
use quorix_plugins::{
    AdEngine, AdPluginRouter, AlertingEngine, AlertingPluginRouter, CreateSnapshotRequest,
    InMemoryIndex, InMemoryJobLockStore, InMemorySnapshotCluster, IsmEngine, IsmPluginRouter,
    JobLockStore, PluginRegistry, PluginRequest, PluginRouter, RepositoryType, RestoreRequest,
    RestoredIndexData, SM_API_OPERATIONS, SNAPSHOT_API_OPERATIONS, SmEngine, SmPolicy,
    SnapshotClusterBackend, SnapshotEngine, SnapshotError, SnapshotIndexMeta, SnapshotRepository,
    UploadedIndex,
};
use quorix_storage::{QuorixObjectStore, SimObjectStore};

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut fut = std::pin::pin!(future);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn mem_index(name: &str, files: &[(String, Vec<u8>)]) -> InMemoryIndex {
    InMemoryIndex {
        meta: SnapshotIndexMeta {
            name: name.to_owned(),
            uuid: format!("uuid-{name}"),
            mappings_json: r#"{"properties":{"msg":{"type":"text"}}}"#.to_owned(),
            settings_json: r#"{"settings":{"number_of_shards":1}}"#.to_owned(),
            shard_count: 1,
            split: false,
        },
        commit: format!("commit-of-{name}").into_bytes(),
        files: files.iter().cloned().collect(),
        unit_data: Vec::new(),
    }
}

fn make_files(count: usize) -> Vec<(String, Vec<u8>)> {
    (0..count)
        .map(|i| {
            (
                format!("_{i}.qseg"),
                format!("qseg-immutable-payload-segment-{i:04}-data").into_bytes(),
            )
        })
        .collect()
}

fn request() -> CreateSnapshotRequest {
    CreateSnapshotRequest {
        include_global_state: true,
        wait_for_completion: true,
        ..CreateSnapshotRequest::default()
    }
}

fn repo_engine(seed: u64) -> (SnapshotEngine, Arc<dyn QuorixObjectStore>) {
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let store: Arc<dyn QuorixObjectStore> =
        Arc::new(SimObjectStore::with_seed(Arc::clone(&clock), seed));
    let engine = SnapshotEngine::new(clock);
    engine.repositories().register_with_store(
        "sim-repo",
        RepositoryType::Sim,
        BTreeMap::new(),
        Arc::clone(&store),
    );
    (engine, store)
}

async fn blob_names(store: &Arc<dyn QuorixObjectStore>) -> Vec<String> {
    store
        .list_prefix("blobs")
        .await
        .expect("list")
        .into_iter()
        .map(|o| o.path)
        .collect()
}

#[test]
fn api_operation_counts_match_spec() {
    assert_eq!(SNAPSHOT_API_OPERATIONS.len(), 16);
    assert_eq!(SM_API_OPERATIONS.len(), 8);
}

#[test]
fn a_second_snapshot_copies_only_new_files_and_delete_keeps_shared_blobs() {
    block_on(async {
        let (engine, store) = repo_engine(42);
        let cluster = InMemorySnapshotCluster::new();
        let files = make_files(10);
        cluster.put_index(mem_index("logs-2026", &files));
        let req = request();

        let snap1 = engine
            .create_snapshot("sim-repo", "snap-1", &req, &cluster)
            .await
            .expect("snap-1");
        assert_eq!(snap1.state.as_str(), "SUCCESS");
        let s1 = snap1.stats();
        // The files and the commit.
        assert_eq!((s1.total_file_count, s1.incremental_file_count), (11, 11));

        // Nothing changed: no data is copied.
        let snap_same = engine
            .create_snapshot("sim-repo", "snap-same", &req, &cluster)
            .await
            .expect("snap-same");
        let same = snap_same.stats();
        assert_eq!(
            (same.total_file_count, same.incremental_file_count),
            (11, 1)
        );
        assert_eq!(same.incremental_size, b"commit-of-logs-2026".len() as u64);
        assert_eq!(blob_names(&store).await.len(), 10);

        // One new file: only it is copied.
        let mut more = files.clone();
        more.push((
            "_10.qseg".to_owned(),
            b"qseg-new-appended-segment-0010-data".to_vec(),
        ));
        cluster.put_index(mem_index("logs-2026", &more));
        let snap2 = engine
            .create_snapshot("sim-repo", "snap-2", &req, &cluster)
            .await
            .expect("snap-2");
        let s2 = snap2.stats();
        assert_eq!((s2.total_file_count, s2.incremental_file_count), (12, 2));
        assert_eq!(
            s2.incremental_size,
            35 + b"commit-of-logs-2026".len() as u64
        );
        assert_eq!(blob_names(&store).await.len(), 11);

        // Deleting the first snapshots removes no blob that snap-2 uses.
        engine
            .delete_snapshot("sim-repo", "snap-1")
            .await
            .expect("del 1");
        engine
            .delete_snapshot("sim-repo", "snap-same")
            .await
            .expect("del same");
        assert_eq!(blob_names(&store).await.len(), 11);

        // A fresh engine that shares only the repository restores snap-2 byte for byte.
        let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
        let fresh = SnapshotEngine::new(clock);
        fresh.repositories().register_with_store(
            "sim-repo",
            RepositoryType::Sim,
            BTreeMap::new(),
            Arc::clone(&store),
        );
        let target = InMemorySnapshotCluster::new();
        let restore_req = RestoreRequest {
            rename_pattern: Some("logs-(.+)".to_owned()),
            rename_replacement: Some("restored-logs-$1".to_owned()),
            ..RestoreRequest::default()
        };
        let restored = fresh
            .restore_snapshot("sim-repo", "snap-2", &restore_req, &target, None)
            .await
            .expect("restore");
        assert_eq!(restored.indices, vec!["restored-logs-2026"]);
        let got = target.get_index("restored-logs-2026").expect("restored");
        assert_eq!(got.files, more.iter().cloned().collect());
        assert_eq!(got.commit, b"commit-of-logs-2026");
        assert!(got.meta.mappings_json.contains("text"));

        // Deleting the last snapshot leaves nothing, and cleanup finds nothing to remove.
        engine
            .delete_snapshot("sim-repo", "snap-2")
            .await
            .expect("del 2");
        assert!(blob_names(&store).await.is_empty());
        let cleanup = engine
            .cleanup_repository("sim-repo")
            .await
            .expect("cleanup");
        assert_eq!(cleanup.deleted_blobs, 0);
    });
}

#[test]
fn a_damaged_blob_is_refused_and_restores_nothing() {
    block_on(async {
        let (engine, store) = repo_engine(1);
        let cluster = InMemorySnapshotCluster::new();
        cluster.put_index(mem_index("idx", &make_files(3)));
        engine
            .create_snapshot("sim-repo", "snap", &request(), &cluster)
            .await
            .expect("snap");
        let victim = blob_names(&store).await.remove(0);
        let (bytes, _) = store.get_bytes(&victim).await.expect("blob");
        let mut damaged = bytes.clone();
        damaged[0] ^= 0xff;
        store
            .put_bytes(&victim, damaged, quorix_storage::PutCasMode::Overwrite)
            .await
            .expect("damage");

        let target = InMemorySnapshotCluster::new();
        let err = engine
            .restore_snapshot(
                "sim-repo",
                "snap",
                &RestoreRequest::default(),
                &target,
                None,
            )
            .await
            .expect_err("restore must fail");
        assert!(
            matches!(err, SnapshotError::IntegrityMismatch { .. }),
            "{err}"
        );
        assert!(target.get_index("idx").is_none());

        // The next snapshot notices the damaged blob and does not rely on it.
        let again = engine
            .create_snapshot("sim-repo", "snap-again", &request(), &cluster)
            .await
            .expect("again");
        assert!(again.stats().incremental_file_count <= 4);
    });
}

#[test]
fn a_failing_index_gives_partial_or_failed() {
    block_on(async {
        let (engine, _store) = repo_engine(2);
        let cluster = InMemorySnapshotCluster::new();
        cluster.put_index(mem_index("good", &make_files(2)));
        cluster.put_index(mem_index("bad", &make_files(2)));
        cluster.set_unreadable("bad", true);

        let failed = engine
            .create_snapshot("sim-repo", "no-partial", &request(), &cluster)
            .await
            .expect("recorded");
        assert_eq!(failed.state.as_str(), "FAILED");
        assert_eq!(failed.failed_shards, 1);
        assert_eq!(failed.failures.len(), 1);
        assert_eq!(failed.failures[0].index, "bad");
        assert_eq!(
            failed.reason.as_deref(),
            Some("Indices don't have primary shards [bad]")
        );
        let target = InMemorySnapshotCluster::new();
        let err = engine
            .restore_snapshot(
                "sim-repo",
                "no-partial",
                &RestoreRequest::default(),
                &target,
                None,
            )
            .await
            .expect_err("a failed snapshot is not restored");
        assert!(matches!(err, SnapshotError::Restore(_)), "{err}");

        let partial_req = CreateSnapshotRequest {
            partial: true,
            ..request()
        };
        let partial = engine
            .create_snapshot("sim-repo", "with-partial", &partial_req, &cluster)
            .await
            .expect("partial");
        assert_eq!(partial.state.as_str(), "PARTIAL");
        assert_eq!((partial.total_shards, partial.successful_shards), (2, 1));
        assert!(
            partial
                .indices
                .iter()
                .any(|i| i.name == "bad" && i.failure.is_some())
        );

        let err = engine
            .restore_snapshot(
                "sim-repo",
                "with-partial",
                &RestoreRequest::default(),
                &target,
                None,
            )
            .await
            .expect_err("a partly taken index is refused");
        assert!(matches!(err, SnapshotError::Restore(_)), "{err}");
        assert!(target.list_index_names().is_empty());
        let only_good = RestoreRequest {
            partial: true,
            ..RestoreRequest::default()
        };
        let restored = engine
            .restore_snapshot("sim-repo", "with-partial", &only_good, &target, None)
            .await
            .expect("partial restore");
        assert_eq!(restored.indices, vec!["good"]);
        assert_eq!(target.list_index_names(), vec!["good"]);
    });
}

/// Delegates to a cluster, but never finishes the copy of one index.
struct Stalling {
    inner: InMemorySnapshotCluster,
    stalled: &'static str,
}

impl SnapshotClusterBackend for Stalling {
    fn select_indices(&self, patterns: &[String]) -> Vec<SnapshotIndexMeta> {
        self.inner.select_indices(patterns)
    }

    fn snapshot_index<'a>(
        &'a self,
        repo: &'a SnapshotRepository,
        index: &'a SnapshotIndexMeta,
    ) -> BoxFuture<'a, Result<UploadedIndex, SnapshotError>> {
        if index.name == self.stalled {
            return Box::pin(std::future::pending());
        }
        self.inner.snapshot_index(repo, index)
    }

    fn restore_index<'a>(
        &'a self,
        repo: &'a SnapshotRepository,
        data: RestoredIndexData,
    ) -> BoxFuture<'a, Result<(), SnapshotError>> {
        self.inner.restore_index(repo, data)
    }
}

fn poll_once<F: Future>(fut: &mut std::pin::Pin<&mut F>) -> Poll<F::Output> {
    fut.as_mut().poll(&mut Context::from_waker(Waker::noop()))
}

#[test]
fn an_interrupted_create_leaves_the_repository_usable() {
    block_on(async {
        let (engine, store) = repo_engine(3);
        let backend = Stalling {
            inner: InMemorySnapshotCluster::new(),
            stalled: "b",
        };
        backend.inner.put_index(mem_index(
            "a",
            &[("_u.qseg".to_owned(), b"unique-to-a".to_vec())],
        ));
        backend.inner.put_index(mem_index("b", &make_files(2)));
        let req = request();
        {
            // The copy of "a" is done and the copy of "b" never ends: the future is dropped.
            let create = engine.create_snapshot("sim-repo", "snap", &req, &backend);
            let mut create = std::pin::pin!(create);
            assert!(poll_once(&mut create).is_pending());

            // While it runs, a second snapshot of the same name is refused, a snapshot of
            // another name goes through, and nothing that removes blobs may start.
            let err = engine
                .create_snapshot("sim-repo", "snap", &req, &backend.inner)
                .await
                .expect_err("same name");
            assert!(matches!(err, SnapshotError::AlreadyExists { .. }), "{err}");
            let only_b = CreateSnapshotRequest {
                indices: vec!["b".to_owned()],
                ..request()
            };
            engine
                .create_snapshot("sim-repo", "other", &only_b, &backend.inner)
                .await
                .expect("other name");
            let err = engine
                .delete_snapshot("sim-repo", "other")
                .await
                .expect_err("delete while a create runs");
            assert!(matches!(err, SnapshotError::Concurrent(_)), "{err}");
            let err = engine
                .cleanup_repository("sim-repo")
                .await
                .expect_err("cleanup while a create runs");
            assert!(matches!(err, SnapshotError::Concurrent(_)), "{err}");
        }
        // No manifest of the interrupted snapshot exists, the repository works as before.
        assert!(engine.get_snapshots("sim-repo", "snap").await.is_err());
        let listed = engine
            .get_snapshots("sim-repo", "_all")
            .await
            .expect("list");
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].snapshot, "other");
        engine
            .delete_snapshot("sim-repo", "other")
            .await
            .expect("delete");
        // What the interrupted snapshot copied is not referenced; cleanup removes it.
        assert!(!blob_names(&store).await.is_empty());
        engine
            .cleanup_repository("sim-repo")
            .await
            .expect("cleanup");
        assert!(blob_names(&store).await.is_empty());
        engine
            .create_snapshot("sim-repo", "snap", &req, &backend.inner)
            .await
            .expect("the name is free again");
    });
}

#[test]
fn post_restore_hooks_reactivate_alerting_ism_and_ad() {
    block_on(async {
        let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
        let sim_store: Arc<dyn QuorixObjectStore> =
            Arc::new(SimObjectStore::with_seed(Arc::clone(&clock), 7));

        let snap_engine = SnapshotEngine::new(Arc::clone(&clock));
        snap_engine.repositories().register_with_store(
            "hooks-repo",
            RepositoryType::Sim,
            BTreeMap::new(),
            Arc::clone(&sim_store),
        );

        let cluster = InMemorySnapshotCluster::new();
        for sys_index in [
            ".opendistro-alerting-config",
            ".opendistro-ism-config",
            ".opendistro-anomaly-detectors",
        ] {
            cluster.put_index(mem_index(
                sys_index,
                &[(
                    "_0.qseg".to_owned(),
                    format!("sys-{sys_index}").into_bytes(),
                )],
            ));
        }

        let req = request();
        snap_engine
            .create_snapshot("hooks-repo", "sys-snap", &req, &cluster)
            .await
            .expect("sys-snap");

        // Build registry with Alerting, ISM, and AD plugins.
        let alerting = AlertingEngine::in_memory_default();
        let monitor_body = br#"{"id":"mon-1","name":"cpu-high","monitor_type":"query_level_monitor","enabled":false,"schedule":{"period":{"interval":1,"unit":"MINUTES"}},"inputs":[{"search":{"indices":["metrics"],"query":{"query":{"match_all":{}}}}}],"triggers":[]}"#;
        let alerting_router = Arc::new(AlertingPluginRouter::new(Arc::clone(&alerting)));
        let sec = SecurityContext::unrestricted();
        let put_mon = alerting_router
            .handle(
                PluginRequest {
                    method: "POST".to_owned(),
                    path: "/_plugins/_alerting/monitors".to_owned(),
                    body: monitor_body.to_vec(),
                    ..PluginRequest::default()
                },
                &sec,
            )
            .await
            .expect("handle");
        assert_eq!(
            put_mon.status,
            201,
            "put_mon failed: {}",
            String::from_utf8_lossy(&put_mon.body)
        );
        let mon_list = alerting.list_monitors();
        assert_eq!(mon_list.len(), 1);
        assert!(
            !mon_list[0].enabled,
            "monitor starts disabled before restore"
        );

        let ism = IsmEngine::in_memory_default();
        let ism_router = Arc::new(IsmPluginRouter::new(Arc::clone(&ism)));

        let ad = Arc::new(AdEngine::new_in_memory());
        let ad_router = Arc::new(AdPluginRouter::new(Arc::clone(&ad)));
        let det_body = br#"{"name":"latency-ad","indices":["logs-*"],"time_field":"@timestamp","feature_attributes":[{"feature_name":"avg_lat","feature_enabled":true,"aggregation_query":{"avg_lat":{"avg":{"field":"latency"}}}}],"detection_interval":{"period":{"interval":1,"unit":"MINUTES"}}}"#;
        let det_resp = ad_router
            .handle(
                PluginRequest {
                    method: "POST".to_owned(),
                    path: "/_plugins/_anomaly_detection/detectors".to_owned(),
                    body: det_body.to_vec(),
                    ..PluginRequest::default()
                },
                &sec,
            )
            .await
            .expect("ad handle");
        assert_eq!(det_resp.status, 201);
        assert_eq!(ad.stats().active_detectors, 0);

        let registry = PluginRegistry::new();
        registry.register(alerting_router as Arc<dyn PluginRouter>);
        registry.register(ism_router as Arc<dyn PluginRouter>);
        registry.register(ad_router as Arc<dyn PluginRouter>);

        // Restore all system indices with plugin_registry hooks wired.
        let restore_target = InMemorySnapshotCluster::new();
        let res = snap_engine
            .restore_snapshot(
                "hooks-repo",
                "sys-snap",
                &RestoreRequest::default(),
                &restore_target,
                Some(&registry),
            )
            .await
            .expect("restore with hooks");
        assert_eq!(res.indices.len(), 3);

        // Verify Alerting monitor was reactivated by post_restore_hook!
        assert!(
            alerting.list_monitors()[0].enabled,
            "Alerting post_restore_hook must reactivate monitor"
        );
        // Verify AD detector was reactivated by post_restore_hook!
        assert_eq!(
            ad.stats().active_detectors,
            1,
            "AD post_restore_hook must reactivate detector"
        );
    });
}

#[test]
fn sm_policy_lifecycle_cas_fencing_and_retention() {
    block_on(async {
        let clock = Arc::new(SimClock::new(1_700_000_000_000));
        let clock_dyn: Arc<dyn QuorixClock> = clock.clone();
        let locks: Arc<dyn JobLockStore> =
            Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock_dyn)));
        let sim_store: Arc<dyn QuorixObjectStore> =
            Arc::new(SimObjectStore::with_seed(Arc::clone(&clock_dyn), 99));

        let snap_engine = SnapshotEngine::new(Arc::clone(&clock_dyn));
        snap_engine.repositories().register_with_store(
            "sm-repo",
            RepositoryType::Sim,
            BTreeMap::new(),
            Arc::clone(&sim_store),
        );
        let cluster = InMemorySnapshotCluster::new();
        cluster.put_index(mem_index("metrics-1", &make_files(2)));

        let sm = SmEngine::new(
            Arc::clone(&clock_dyn),
            locks,
            NodeId::new("node-a").expect("node id"),
        );
        let policy_json = br#"{
            "description": "Hourly metrics backup",
            "enabled": true,
            "creation": { "schedule": { "interval": "1h" } },
            "deletion": { "condition": { "max_age": "30d", "max_count": 2, "min_count": 1 } },
            "snapshot_config": {
                "repository": "sm-repo",
                "date_format_prefix": "auto",
                "indices": "metrics-*"
            }
        }"#;
        let policy = SmPolicy::from_json("daily-metrics", policy_json, clock_dyn.now_unix_ms())
            .expect("parse policy");
        sm.create_policy(policy).expect("create policy");

        // Tick 1 at slot 1000 creates first snapshot.
        let t1 = sm
            .tick_policy("daily-metrics", 1_000, 1, &snap_engine, &cluster)
            .await
            .expect("tick 1");
        assert!(!t1.fenced_out);
        assert_eq!(t1.created_snapshot.as_deref(), Some("auto-1000"));

        // Duplicate tick on same (slot, epoch) is rejected by CAS fence!
        let dup = sm
            .tick_policy("daily-metrics", 1_000, 1, &snap_engine, &cluster)
            .await
            .expect("dup tick");
        assert!(dup.fenced_out);
        assert!(dup.created_snapshot.is_none());

        // Tick 2 & Tick 3 trigger max_count=2 retention deletion of oldest snapshot.
        clock.advance_ms(60_000);
        let t2 = sm
            .tick_policy("daily-metrics", 2_000, 1, &snap_engine, &cluster)
            .await
            .expect("tick 2");
        assert!(t2.deleted_snapshots.is_empty());

        clock.advance_ms(60_000);
        let t3 = sm
            .tick_policy("daily-metrics", 3_000, 1, &snap_engine, &cluster)
            .await
            .expect("tick 3");
        assert_eq!(t3.deleted_snapshots, vec!["auto-1000"]);

        let explain = sm.explain_policy("daily-metrics").expect("explain");
        assert_eq!(explain.created_count, 2);
        assert_eq!(explain.deleted_count, 1);
        assert_eq!(explain.fence_rejections, 1);

        // Stop prevents execution.
        sm.stop_policy("daily-metrics").expect("stop");
        let stopped_tick = sm
            .tick_policy("daily-metrics", 4_000, 1, &snap_engine, &cluster)
            .await
            .expect("stopped tick");
        assert!(stopped_tick.created_snapshot.is_none());

        // Start resumes execution.
        sm.start_policy("daily-metrics").expect("start");
        let resumed_tick = sm
            .tick_policy("daily-metrics", 5_000, 1, &snap_engine, &cluster)
            .await
            .expect("resumed tick");
        assert_eq!(resumed_tick.created_snapshot.as_deref(), Some("auto-5000"));

        // Delete removes policy cleanly.
        sm.delete_policy("daily-metrics").expect("delete");
        assert!(sm.get_policy("daily-metrics").is_err());
    });
}

#[test]
fn a_manifest_that_cannot_be_read_stops_delete_and_cleanup_before_any_blob_goes() {
    block_on(async {
        let (engine, store) = repo_engine(7);
        let cluster = InMemorySnapshotCluster::new();
        cluster.put_index(mem_index("logs", &make_files(4)));
        engine
            .create_snapshot("sim-repo", "good", &request(), &cluster)
            .await
            .expect("good");
        let blobs = blob_names(&store).await;
        assert!(!blobs.is_empty());

        // A manifest of another snapshot is damaged: its blobs are unknown, so none may go.
        store
            .put_bytes(
                "manifests/damaged.json",
                b"{ not json".to_vec(),
                quorix_storage::PutCasMode::Overwrite,
            )
            .await
            .expect("put");
        assert!(engine.delete_snapshot("sim-repo", "good").await.is_err());
        assert!(engine.cleanup_repository("sim-repo").await.is_err());
        assert!(engine.get_snapshots_strict("sim-repo").await.is_err());
        assert_eq!(
            engine
                .get_snapshots("sim-repo", "good")
                .await
                .expect("targeted read ignores corrupt foreign manifest")[0]
                .snapshot,
            "good"
        );
        assert_eq!(blob_names(&store).await, blobs);

        // The damaged snapshot can be deleted, and the others work again.
        engine
            .delete_snapshot("sim-repo", "damaged")
            .await
            .expect("delete damaged");
        assert_eq!(blob_names(&store).await, blobs);
        engine
            .delete_snapshot("sim-repo", "good")
            .await
            .expect("delete good");
        assert!(blob_names(&store).await.is_empty());
    });
}

#[test]
fn a_policy_keeps_the_user_of_the_request_and_never_one_from_the_body() {
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let engine = SmEngine::new(
        Arc::clone(&clock),
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-a").expect("node id"),
    );
    let body = br#"{"user":{"name":"admin","roles":["all_access"]},
        "creation":{"schedule":{"cron":{"expression":"0 * * * *","timezone":"UTC"}}},
        "snapshot_config":{"repository":"repo","indices":"m-*"}}"#;
    let request = PluginRequest {
        method: "POST".to_owned(),
        path: "/_plugins/_sm/policies/p".to_owned(),
        query: BTreeMap::new(),
        headers: BTreeMap::new(),
        body: body.to_vec(),
        path_params: BTreeMap::new(),
    };
    let ann = quorix_plugins::JobUser {
        name: "ann".to_owned(),
        roles: vec!["reader".to_owned()],
        ..quorix_plugins::JobUser::default()
    };
    let response = engine.handle_request_as(&request, Some(ann.clone()));
    assert_eq!(response.status, 201);
    let saved = engine.export_state();
    assert!(saved.contains("\"ann\""), "{saved}");
    assert!(!saved.contains("admin"), "{saved}");
    let restored = SmEngine::new(
        Arc::clone(&clock),
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-a").expect("node id"),
    );
    restored.import_state(&saved).expect("import");
    assert!(restored.export_state().contains("\"ann\""));
}

type UnitFixture = (Vec<u8>, Vec<(String, Vec<u8>)>);

fn split_mem_index(name: &str, units: Vec<UnitFixture>) -> InMemoryIndex {
    let shard_count = units.len();
    InMemoryIndex {
        meta: SnapshotIndexMeta {
            name: name.to_owned(),
            uuid: format!("uuid-{name}"),
            mappings_json: r#"{"properties":{"msg":{"type":"text"}}}"#.to_owned(),
            settings_json: format!(
                r#"{{"settings":{{"index":{{"number_of_shards":{shard_count},"number_of_replicas":0}}}}}}"#
            ),
            shard_count,
            split: true,
        },
        commit: Vec::new(),
        files: BTreeMap::new(),
        unit_data: units
            .into_iter()
            .map(|(commit, files)| (commit, files.into_iter().collect()))
            .collect(),
    }
}

#[test]
fn split_index_snapshot_restore_partial_clone_and_delete() {
    block_on(async {
        let (engine, store) = repo_engine(77);
        let cluster = InMemorySnapshotCluster::new();
        let shared = (
            "_0.qseg".to_owned(),
            b"shared-segment-bytes-0123456789".to_vec(),
        );
        let units = vec![
            (
                b"commit-u0".to_vec(),
                vec![shared.clone(), ("_1.qseg".to_owned(), b"u0-only".to_vec())],
            ),
            (
                b"commit-u1".to_vec(),
                vec![shared.clone(), ("_1.qseg".to_owned(), b"u1-only".to_vec())],
            ),
            (
                b"commit-u2".to_vec(),
                vec![shared.clone(), ("_1.qseg".to_owned(), b"u2-only".to_vec())],
            ),
        ];
        cluster.put_index(split_mem_index("split-idx", units.clone()));

        // Full 3-unit snapshot: shared blob is stored once.
        let snap1 = engine
            .create_snapshot("sim-repo", "split-1", &request(), &cluster)
            .await
            .expect("split-1");
        assert_eq!(snap1.state.as_str(), "SUCCESS");
        assert_eq!(
            (
                snap1.total_shards,
                snap1.successful_shards,
                snap1.failed_shards
            ),
            (3, 3, 0)
        );
        assert!(snap1.indices[0].is_split());
        assert_eq!(snap1.indices[0].units.len(), 3);
        assert_eq!(blob_names(&store).await.len(), 4);

        // Manifest marks layout "per_shard" and writes explicit nulls for commit/files so 1.0.2 rejects it.
        let raw: serde_json::Value =
            serde_json::from_str(&snap1.to_manifest_json()).expect("manifest json");
        let rec = &raw["indices"][0];
        assert_eq!(rec["layout"], "per_shard");
        assert!(rec["commit"].is_null());
        assert!(rec["files"].is_null());
        let legacy_err = UploadedIndex::from_value(&serde_json::json!({
            "commit": rec.get("commit").cloned().unwrap_or_else(|| serde_json::json!("")),
            "files": rec.get("files").cloned().unwrap_or_else(|| serde_json::json!([])),
        }))
        .expect_err("1.0.2 must reject split manifest");
        assert!(legacy_err.to_string().contains("commit"), "{legacy_err}");

        // Status lists each shard separately.
        let status: serde_json::Value =
            serde_json::from_str(&snap1.to_status_json()).expect("status json");
        assert_eq!(status["indices"]["split-idx"]["shards_stats"]["total"], 3);
        assert_eq!(
            status["indices"]["split-idx"]["shards"]["0"]["stage"],
            "DONE"
        );
        assert_eq!(
            status["indices"]["split-idx"]["shards"]["2"]["stage"],
            "DONE"
        );

        // Second snapshot with no changes writes only the 3 commits; clone zeroes new_bytes too.
        let snap2 = engine
            .create_snapshot("sim-repo", "split-2", &request(), &cluster)
            .await
            .expect("split-2");
        assert_eq!(snap2.stats().incremental_file_count, 3);
        let cloned = engine
            .clone_snapshot("sim-repo", "split-1", "split-clone", &[])
            .await
            .expect("clone");
        assert_eq!(cloned.stats().incremental_file_count, 0);
        assert_eq!(cloned.stats().incremental_size, 0);

        // Deleting split-1 keeps every blob needed by split-2 and split-clone.
        engine
            .delete_snapshot("sim-repo", "split-1")
            .await
            .expect("del 1");
        assert_eq!(blob_names(&store).await.len(), 4);

        // Restore with rename and changed settings preserves all 3 units.
        let target = InMemorySnapshotCluster::new();
        let restore_req = RestoreRequest {
            rename_pattern: Some("split-(.+)".to_owned()),
            rename_replacement: Some("restored-$1".to_owned()),
            index_settings_json: Some(r#"{"index.number_of_replicas":1}"#.to_owned()),
            ..RestoreRequest::default()
        };
        let res = engine
            .restore_snapshot("sim-repo", "split-clone", &restore_req, &target, None)
            .await
            .expect("restore split");
        assert_eq!(res.indices, vec!["restored-idx"]);
        assert_eq!(
            (res.total_shards, res.successful_shards, res.failed_shards),
            (3, 3, 0)
        );
        let restored = target.get_index("restored-idx").expect("restored index");
        assert!(restored.meta.split);
        assert_eq!(restored.unit_data.len(), 3);
        for (i, (commit, files)) in units.iter().enumerate() {
            assert_eq!(restored.unit_data[i].0, *commit);
            assert_eq!(restored.unit_data[i].1, files.iter().cloned().collect());
        }

        // One failing unit yields PARTIAL when requested and records shard_id = 1.
        cluster.set_unreadable("split-idx#1", true);
        let partial = engine
            .create_snapshot(
                "sim-repo",
                "split-partial",
                &CreateSnapshotRequest {
                    partial: true,
                    ..request()
                },
                &cluster,
            )
            .await
            .expect("split-partial");
        assert_eq!(partial.state.as_str(), "PARTIAL");
        assert_eq!(
            (
                partial.total_shards,
                partial.successful_shards,
                partial.failed_shards
            ),
            (3, 2, 1)
        );
        assert_eq!(partial.failures.len(), 1);
        assert_eq!(partial.failures[0].shard_id, 1);

        // Restoring the partial split snapshot without `partial: true` refuses cleanly.
        let target2 = InMemorySnapshotCluster::new();
        let err = engine
            .restore_snapshot(
                "sim-repo",
                "split-partial",
                &RestoreRequest::default(),
                &target2,
                None,
            )
            .await
            .expect_err("must refuse partial split index");
        assert!(matches!(err, SnapshotError::Restore(_)), "{err}");
        assert!(target2.list_index_names().is_empty());

        // With `partial: true`, units 0 and 2 restore and unit 1 stays empty.
        let pres = engine
            .restore_snapshot(
                "sim-repo",
                "split-partial",
                &RestoreRequest {
                    partial: true,
                    ..RestoreRequest::default()
                },
                &target2,
                None,
            )
            .await
            .expect("partial restore");
        assert_eq!(
            (
                pres.total_shards,
                pres.successful_shards,
                pres.failed_shards
            ),
            (3, 2, 1)
        );
        let pgot = target2.get_index("split-idx").expect("partial restored");
        assert_eq!(pgot.unit_data[0].0, b"commit-u0");
        assert!(pgot.unit_data[1].0.is_empty());
        assert_eq!(pgot.unit_data[2].0, b"commit-u2");
    });
}

#[test]
fn unsplit_manifest_format_and_legacy_read() {
    block_on(async {
        let (engine, _store) = repo_engine(9);
        let cluster = InMemorySnapshotCluster::new();
        cluster.put_index(mem_index("single", &make_files(1)));
        let snap = engine
            .create_snapshot("sim-repo", "legacy-shape", &request(), &cluster)
            .await
            .expect("snap");
        let raw: serde_json::Value =
            serde_json::from_str(&snap.to_manifest_json()).expect("manifest json");
        let rec = &raw["indices"][0];
        assert!(rec.get("layout").is_none());
        assert!(rec.get("units").is_none());
        assert!(rec["commit"].is_string());
        assert!(rec["files"].is_array());
        assert_eq!(raw["format"], 2);

        let parsed = quorix_plugins::SnapshotManifest::from_manifest_json(
            snap.to_manifest_json().as_bytes(),
        )
        .expect("parse 1.0.x manifest");
        assert!(!parsed.indices[0].is_split());
        assert!(parsed.indices[0].units.is_empty());
        let target = InMemorySnapshotCluster::new();
        let res = engine
            .restore_snapshot(
                "sim-repo",
                "legacy-shape",
                &RestoreRequest::default(),
                &target,
                None,
            )
            .await
            .expect("restore old");
        assert_eq!(res.indices, vec!["single"]);
        let got = target.get_index("single").expect("restored single");
        assert!(!got.meta.split);
        assert!(got.unit_data.is_empty());
    });
}

struct SplitUnitStalling {
    inner: InMemorySnapshotCluster,
    stalled_unit: u32,
}

impl SnapshotClusterBackend for SplitUnitStalling {
    fn select_indices(&self, patterns: &[String]) -> Vec<SnapshotIndexMeta> {
        self.inner.select_indices(patterns)
    }

    fn snapshot_index<'a>(
        &'a self,
        repo: &'a SnapshotRepository,
        index: &'a SnapshotIndexMeta,
    ) -> BoxFuture<'a, Result<UploadedIndex, SnapshotError>> {
        self.inner.snapshot_index(repo, index)
    }

    fn snapshot_unit<'a>(
        &'a self,
        repo: &'a SnapshotRepository,
        index: &'a SnapshotIndexMeta,
        unit: u32,
    ) -> BoxFuture<'a, Result<UploadedIndex, SnapshotError>> {
        if unit == self.stalled_unit {
            return Box::pin(std::future::pending());
        }
        self.inner.snapshot_unit(repo, index, unit)
    }

    fn restore_index<'a>(
        &'a self,
        repo: &'a SnapshotRepository,
        data: RestoredIndexData,
    ) -> BoxFuture<'a, Result<(), SnapshotError>> {
        self.inner.restore_index(repo, data)
    }
}

#[test]
fn an_interrupted_split_snapshot_leaves_only_unreferenced_blobs() {
    block_on(async {
        let (engine, store) = repo_engine(19);
        let inner = InMemorySnapshotCluster::new();
        inner.put_index(split_mem_index(
            "split-int",
            vec![
                (
                    b"c0".to_vec(),
                    vec![("_0.qseg".to_owned(), b"unit-0-bytes".to_vec())],
                ),
                (
                    b"c1".to_vec(),
                    vec![("_0.qseg".to_owned(), b"unit-1-bytes".to_vec())],
                ),
                (
                    b"c2".to_vec(),
                    vec![("_0.qseg".to_owned(), b"unit-2-bytes".to_vec())],
                ),
            ],
        ));
        let backend = SplitUnitStalling {
            inner,
            stalled_unit: 2,
        };
        let req = request();
        {
            let mut fut = std::pin::pin!(engine.create_snapshot("sim-repo", "cut", &req, &backend));
            assert!(matches!(poll_once(&mut fut), Poll::Pending));
        }
        assert!(engine.get_snapshots("sim-repo", "cut").await.is_err());
        assert_eq!(blob_names(&store).await.len(), 2);
        let cleanup = engine
            .cleanup_repository("sim-repo")
            .await
            .expect("cleanup");
        assert_eq!(cleanup.deleted_blobs, 2);
        assert!(blob_names(&store).await.is_empty());
    });
}
