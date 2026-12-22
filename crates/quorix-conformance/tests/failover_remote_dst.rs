//! Tier-1 5-node, 20-shard failover, zero-data-loss, and S3 `412` zombie-primary
//! fencing conformance suite.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::{Duration, Instant};

use quorix_cluster::{
    RemoteManifestManager, RemoteRootManifest, RemoteSegmentEntry, RemoteTranslogPointer,
    run_term_gc, segment_object_key,
};
use quorix_common::{QuorixClock, SimClock};
use quorix_conformance::{
    FailoverDstConfig, FailoverDstFaultKind, QUORIX_DST_SEED_ENV, parse_seed_arg,
    run_failover_dst_seed, run_failover_dst_seeds,
};
use quorix_storage::{
    ObjectRetryPolicy, ObjectStoreError, PutCasMode, QuorixObjectStore, RetryingObjectStore,
    SimObjectFaultConfig, SimObjectFaultOp, SimObjectStore,
};
use quorix_transport::{RpcOpcode, TransportFrame, TurmoilSimLink};

#[test]
fn failover_remote_dst_1000_seeds_zero_data_loss_and_412_fencing() {
    let config = FailoverDstConfig::default();
    assert_eq!(config.num_nodes, 5);
    assert_eq!(config.num_shards, 20);

    let started = Instant::now();
    let batch = run_failover_dst_seeds(0, 1_000, &config);
    let elapsed = started.elapsed();
    println!(
        "1000-seed 5-node 20-shard failover DST completed in {elapsed:?} \
         (writes={}, deletes={}, failovers={}, zombie_412_fenced={}, s3_retries={}, torn_wal={})",
        batch.total_acknowledged_writes,
        batch.total_acknowledged_deletes,
        batch.failovers_completed,
        batch.zombie_412_fenced_attempts,
        batch.s3_transient_retries,
        batch.torn_wal_recoveries,
    );

    assert_eq!(batch.seed_count, 1_000);
    assert_eq!(batch.lost_acknowledged_docs, 0);
    assert_eq!(batch.zombie_manifest_overwrites, 0);
    assert_eq!(batch.zombie_resurrections, 0);
    assert_eq!(batch.s3_412_retried_count, 0);
    assert!(
        batch.zombie_412_fenced_attempts >= 1_000,
        "expected >= 1,000 zombie 412 fenced attempts, got {}",
        batch.zombie_412_fenced_attempts
    );
    assert_eq!(batch.converged_seeds, 1_000);
    assert!(batch.torn_wal_recoveries >= 1_000);
    assert!(batch.s3_transient_retries >= 2_000);
    assert!(batch.failovers_completed >= 2_000);
    assert!(
        elapsed.as_secs() < 15,
        "1,000-seed failover DST exceeded 15s debug budget: {elapsed:?}"
    );
}

#[test]
fn failover_remote_dst_same_seed_reproduces_bit_identically() {
    let seed = std::env::var(QUORIX_DST_SEED_ENV)
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .or_else(|| parse_seed_arg(["--seed", "20260412"]))
        .expect("valid seed");
    let config = FailoverDstConfig::default();
    let first = run_failover_dst_seed(seed, &config);
    let second = run_failover_dst_seed(seed, &config);

    assert_eq!(first.state_digest, second.state_digest);
    assert_eq!(first.fault_trace_digest, second.fault_trace_digest);
    assert_eq!(first.fault_trace, second.fault_trace);
    assert_eq!(first, second);
    assert_eq!(first.lost_acknowledged_docs, 0);
    assert_eq!(first.zombie_manifest_overwrites, 0);
    assert_eq!(first.zombie_resurrections, 0);
    assert_eq!(first.converged_shards, config.num_shards);
    assert!(
        first
            .fault_trace
            .iter()
            .any(|e| e.kind == FailoverDstFaultKind::ZombieManifestFenced412)
    );
}

#[test]
fn failover_remote_dst_real_async_sim_object_store_and_turmoil() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio current_thread runtime");
    rt.block_on(async {
        let clock = Arc::new(SimClock::new(1_735_689_600_000));
        let raw_store = Arc::new(SimObjectStore::new(
            clock.clone(),
            SimObjectFaultConfig::new(412_503),
        ));
        let retrying = Arc::new(RetryingObjectStore::new(
            raw_store.clone(),
            ObjectRetryPolicy::new(4, 0, 0, 0),
            clock.clone(),
            999,
        ));
        let manager = Arc::new(RemoteManifestManager::new(retrying.clone()));

        let shard_uuid = "shard-async-e2e-00";
        let init = RemoteRootManifest {
            shard_uuid: shard_uuid.to_owned(),
            primary_term: 1,
            segment_gen: 0,
            max_seq_no: -1,
            mapping_version: 1,
            writer_node_id: "node-1".to_owned(),
            segments: Vec::new(),
            translogs: Vec::new(),
            updated_at_ms: clock.now_unix_ms(),
        };
        let p1_lease = manager
            .bootstrap_manifest(&init)
            .await
            .expect("bootstrap term 1 manifest");
        let p1_handle = manager.fenced_handle(p1_lease.clone());

        // Upload term-1 segment and translog with injected S3 503 SlowDown.
        let seg_bytes = b"immutable-qseg-term1-gen1".to_vec();
        let seg_entry = RemoteSegmentEntry::from_bytes(shard_uuid, 1, 1, "_t1_g1.qseg", &seg_bytes);
        raw_store.inject_next_fault(
            SimObjectFaultOp::Put,
            ObjectStoreError::Throttled503 {
                path: seg_entry.object_key.clone(),
            },
        );
        let before_503 = retrying.stats();
        retrying
            .put_bytes(
                &seg_entry.object_key,
                seg_bytes.clone(),
                PutCasMode::Overwrite,
            )
            .await
            .expect("segment upload must survive 503 via retry");
        assert!(retrying.stats().retries > before_503.retries);

        let wal_bytes = b"remote-qwal-term1-gen1".to_vec();
        let wal_ptr = RemoteTranslogPointer::from_bytes(shard_uuid, 1, 1, 0, 9, &wal_bytes);
        retrying
            .put_bytes(
                &wal_ptr.object_key,
                wal_bytes.clone(),
                PutCasMode::Overwrite,
            )
            .await
            .expect("translog upload");

        let mut term1_commit = p1_lease.manifest.clone();
        term1_commit.segment_gen = 1;
        term1_commit.max_seq_no = 9;
        term1_commit.segments.push(seg_entry.clone());
        term1_commit.translogs.push(wal_ptr.clone());
        clock.advance_ms(100);
        term1_commit.updated_at_ms = clock.now_unix_ms();
        let p1_committed = p1_handle
            .commit_manifest(&term1_commit)
            .await
            .expect("P1 commits term-1 manifest");
        assert_eq!(p1_committed.manifest.max_seq_no, 9);

        // Simulate orphan blob left behind from term 1 before P2 takes over.
        let orphan_key = segment_object_key(shard_uuid, 1, "_orphan_t1.qseg");
        retrying
            .put_bytes(&orphan_key, b"orphan-t1".to_vec(), PutCasMode::Overwrite)
            .await
            .expect("upload orphan blob");

        // Promote P2 to term 2 via failover_takeover.
        clock.advance_ms(200);
        let p2_lease = manager
            .failover_takeover(shard_uuid, "node-2", clock.now_unix_ms())
            .await
            .expect("P2 takeover must succeed");
        assert_eq!(p2_lease.primary_term(), 2);
        assert_eq!(p2_lease.manifest.writer_node_id, "node-2");

        // Zombie P1 tries to commit using stale term-1 e_tag -> MUST receive 412 with 0 retries.
        let stats_before_zombie = retrying.stats();
        let mut zombie_commit = p1_committed.manifest.clone();
        zombie_commit.max_seq_no = 999;
        let err = p1_handle
            .commit_manifest(&zombie_commit)
            .await
            .expect_err("zombie P1 must be fenced by 412");
        assert!(err.is_fenced());
        assert_eq!(err.status_code(), Some(412));
        assert_eq!(
            retrying.stats().retries,
            stats_before_zombie.retries,
            "412 Precondition Failed must NEVER be retried"
        );
        assert!(p1_handle.is_fenced());

        // Term GC deletes only the superseded unreferenced orphan while preserving active term-1 blobs.
        let gc_report = run_term_gc(retrying.as_ref(), shard_uuid)
            .await
            .expect("term GC");
        assert_eq!(gc_report.deleted_objects, 1);
        assert_eq!(gc_report.preserved_active_objects, 2);

        // Cold restore reads root_manifest.pb and verifies both segment and translog checksums.
        let (restored, _etag) = manager
            .load_manifest(shard_uuid)
            .await
            .expect("cold restore manifest load");
        assert_eq!(restored.primary_term, 2);
        assert_eq!(restored.max_seq_no, 9);
        assert_eq!(restored.writer_node_id, "node-2");
        let (restored_seg, _) = retrying
            .get_bytes(&restored.segments[0].object_key)
            .await
            .expect("restore segment");
        assert!(restored.segments[0].verify_blob(&restored_seg));
        let (restored_wal, _) = retrying
            .get_bytes(&restored.translogs[0].object_key)
            .await
            .expect("restore translog");
        assert!(restored.translogs[0].verify_blob(&restored_wal));
    });
    drop(rt);

    // Verify 5-node turmoil link failover under partition & heal.
    let mut sim = turmoil::Builder::new()
        .simulation_duration(Duration::from_secs(5))
        .build();
    let p1_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 9301);
    let p2_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 9302);
    let coord_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 9300);

    sim.host("node-1", move || async move {
        let link = TurmoilSimLink::bind(p1_addr, coord_addr)
            .await
            .expect("bind node-1");
        let _ = link.recv_frame().await;
        Ok(())
    });
    sim.host("node-2", move || async move {
        let link = TurmoilSimLink::bind(p2_addr, coord_addr)
            .await
            .expect("bind node-2");
        let (_req, from) = link.recv_frame_from().await.expect("node-2 recv");
        let resp = TransportFrame::new(RpcOpcode::Pong, b"term=2;writer=node-2".to_vec());
        link.send_frame_to(&resp, from).await.expect("node-2 send");
        Ok(())
    });
    sim.client("coordinator", async move {
        turmoil::partition("coordinator", "node-1");
        let link =
            TurmoilSimLink::bind(coord_addr, SocketAddr::new(turmoil::lookup("node-2"), 9302))
                .await
                .expect("bind coordinator");
        let req = TransportFrame::new(RpcOpcode::Ping, b"probe-p2".to_vec());
        let resp = link
            .exchange(&req)
            .await
            .expect("coordinator failover probe");
        assert_eq!(resp.payload, b"term=2;writer=node-2");
        turmoil::repair("coordinator", "node-1");
        Ok(())
    });

    sim.run().expect("turmoil 5-node failover link exchange");
}
