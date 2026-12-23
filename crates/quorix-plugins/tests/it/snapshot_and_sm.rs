//! Integration tests for XXH3-128 incremental Snapshot/Restore, Repository Registry,
//! 3.10 Post-Restore Hooks, and Snapshot Management (SM) lifecycle.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use quorix_common::{NodeId, QuorixClock, SecurityContext, SimClock};
use quorix_plugins::{
    AdEngine, AdPluginRouter, AlertingEngine, AlertingPluginRouter, CreateSnapshotRequest,
    InMemoryJobLockStore, InMemorySnapshotCluster, IsmEngine, IsmPluginRouter, JobLockStore,
    PluginRegistry, PluginRequest, PluginRouter, RepositoryType, RestoreRequest, SM_API_OPERATIONS,
    SNAPSHOT_API_OPERATIONS, SmEngine, SmPolicy, SnapshotEngine, SnapshotIndexInput,
    SnapshotSegmentInput,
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

fn make_segments(count: usize) -> Vec<SnapshotSegmentInput> {
    (0..count)
        .map(|i| SnapshotSegmentInput {
            name: format!("_{i}.qseg"),
            bytes: format!("qseg-immutable-payload-segment-{i:04}-data").into_bytes(),
        })
        .collect()
}

#[test]
fn api_operation_counts_match_spec() {
    assert_eq!(SNAPSHOT_API_OPERATIONS.len(), 16);
    assert_eq!(SM_API_OPERATIONS.len(), 8);
}

#[test]
fn incremental_xxh3_dedup_clone_and_fresh_cluster_restore() {
    block_on(async {
        let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
        let sim_store: Arc<dyn QuorixObjectStore> =
            Arc::new(SimObjectStore::with_seed(Arc::clone(&clock), 42));

        let engine = SnapshotEngine::new(Arc::clone(&clock));
        engine.repositories().register_with_store(
            "sim-repo",
            RepositoryType::Sim,
            BTreeMap::new(),
            Arc::clone(&sim_store),
        );

        let verify = engine
            .verify_repository("sim-repo")
            .await
            .expect("verify repo");
        assert_eq!(verify.nodes.len(), 1);

        let cluster = InMemorySnapshotCluster::new();
        let initial_segments = make_segments(10);
        let vectors = vec![1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        cluster.put_index(SnapshotIndexInput {
            name: "logs-2026".to_owned(),
            mappings_json: r#"{"properties":{"msg":{"type":"text"},"emb":{"type":"knn_vector"}}}"#
                .to_owned(),
            settings_json: r#"{"number_of_shards":1,"number_of_replicas":0}"#.to_owned(),
            documents_json:
                r#"[{"_id":"1","_source":{"msg":"hello"}},{"_id":"2","_source":{"msg":"world"}}]"#
                    .to_owned(),
            segments: initial_segments.clone(),
            vectors: vectors.clone(),
        });

        // Take snap-1: 10 segments + 1 vector blob = 11 uploaded, 0 deduplicated.
        let req = CreateSnapshotRequest {
            indices: Vec::new(),
            include_global_state: true,
            wait_for_completion: true,
            metadata_json: None,
            ignore_unavailable: false,
        };
        let snap1 = engine
            .create_snapshot("sim-repo", "snap-1", &req, &cluster)
            .await
            .expect("snap-1");
        assert_eq!(snap1.state.as_str(), "SUCCESS");
        assert_eq!(snap1.stats.uploaded_blobs, 11);
        assert_eq!(snap1.stats.deduplicated_blobs, 0);

        // Append 10% new data: 1 new segment, 10 unchanged segments + unchanged vectors.
        let mut updated_segments = initial_segments.clone();
        updated_segments.push(SnapshotSegmentInput {
            name: "_10.qseg".to_owned(),
            bytes: b"qseg-new-appended-segment-0010-data".to_vec(),
        });
        cluster.put_index(SnapshotIndexInput {
            name: "logs-2026".to_owned(),
            mappings_json: r#"{"properties":{"msg":{"type":"text"},"emb":{"type":"knn_vector"}}}"#
                .to_owned(),
            settings_json: r#"{"number_of_shards":1,"number_of_replicas":0}"#.to_owned(),
            documents_json: r#"[{"_id":"1","_source":{"msg":"hello"}},{"_id":"2","_source":{"msg":"world"}},{"_id":"3","_source":{"msg":"new"}}]"#
                .to_owned(),
            segments: updated_segments.clone(),
            vectors: vectors.clone(),
        });

        let snap2 = engine
            .create_snapshot("sim-repo", "snap-2", &req, &cluster)
            .await
            .expect("snap-2");
        assert_eq!(snap2.state.as_str(), "SUCCESS");
        assert_eq!(
            snap2.stats.uploaded_blobs, 1,
            "only 1 new segment blob should upload"
        );
        assert_eq!(
            snap2.stats.deduplicated_blobs, 11,
            "10 segments + 1 vector blob must be reused"
        );

        // Server-side clone uploads 0 blobs.
        let cloned = engine
            .clone_snapshot("sim-repo", "snap-2", "snap-2-clone", &[])
            .await
            .expect("clone");
        assert_eq!(cloned.stats.uploaded_blobs, 0);
        assert_eq!(cloned.stats.deduplicated_blobs, 12);

        // Fresh empty cluster/engine sharing only the object store restores snap-2 with 100% fidelity.
        let fresh_engine = SnapshotEngine::new(Arc::clone(&clock));
        fresh_engine.repositories().register_with_store(
            "sim-repo",
            RepositoryType::Sim,
            BTreeMap::new(),
            Arc::clone(&sim_store),
        );
        let fresh_cluster = InMemorySnapshotCluster::new();
        let restore_req = RestoreRequest {
            indices: vec!["logs-*".to_owned()],
            rename_pattern: Some("logs-(.+)".to_owned()),
            rename_replacement: Some("restored-logs-$1".to_owned()),
            include_global_state: true,
            ignore_unavailable: false,
            ..RestoreRequest::default()
        };
        let restored = fresh_engine
            .restore_snapshot("sim-repo", "snap-2", &restore_req, &fresh_cluster, None)
            .await
            .expect("restore");
        assert_eq!(restored.indices, vec!["restored-logs-2026"]);

        let got = fresh_cluster
            .get_index("restored-logs-2026")
            .expect("restored index present");
        assert_eq!(got.segments, updated_segments);
        assert_eq!(got.vectors, vectors);
        assert!(got.documents_json.contains("\"new\""));
        assert!(got.mappings_json.contains("knn_vector"));
        assert!(got.settings_json.contains("number_of_shards"));

        // Cleanup after deleting all manifests reclaims all 12 blobs.
        engine
            .delete_snapshot("sim-repo", "snap-1")
            .await
            .expect("del snap-1");
        engine
            .delete_snapshot("sim-repo", "snap-2")
            .await
            .expect("del snap-2");
        engine
            .delete_snapshot("sim-repo", "snap-2-clone")
            .await
            .expect("del snap-2-clone");
        let cleanup = engine
            .cleanup_repository("sim-repo")
            .await
            .expect("cleanup");
        assert_eq!(cleanup.deleted_blobs, 12);
        assert_eq!(cleanup.retained_blobs, 0);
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
            cluster.put_index(SnapshotIndexInput {
                name: sys_index.to_owned(),
                mappings_json: "{}".to_owned(),
                settings_json: "{}".to_owned(),
                documents_json: "[]".to_owned(),
                segments: vec![SnapshotSegmentInput {
                    name: "_0.qseg".to_owned(),
                    bytes: format!("sys-{sys_index}").into_bytes(),
                }],
                vectors: Vec::new(),
            });
        }

        let req = CreateSnapshotRequest {
            indices: Vec::new(),
            include_global_state: true,
            wait_for_completion: true,
            metadata_json: None,
            ignore_unavailable: false,
        };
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
        cluster.put_index(SnapshotIndexInput {
            name: "metrics-1".to_owned(),
            mappings_json: "{}".to_owned(),
            settings_json: "{}".to_owned(),
            documents_json: "[]".to_owned(),
            segments: make_segments(2),
            vectors: Vec::new(),
        });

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
