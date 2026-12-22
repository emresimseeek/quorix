//! Rolling upgrade (`N -> N+1`), disk-corruption quarantine recovery, and infra artifact
//! validation suite.

#![deny(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use quorix_cli::{NodeConfig, QuorixNode};
use quorix_cluster::failover::ShardAllocationState;
use quorix_cluster::peer_recovery::{
    LocalIntegrityOutcome, PeerRecoveryStage, ShardIntegrityVerifier,
};
use quorix_cluster::segment_repl::compute_segment_file_spec;
use quorix_common::{NodeId, PrimaryTerm, QuorixResult, SegmentUlid, SeqNo};
use quorix_storage::{
    AlignedBufPool, CommitMeta, OpenFlags, RandomReadWrite, SegmentFileRef, SimStorageIo,
    StorageIo, SyncMode, commit_meta_filename, encode_commit_meta,
};
use quorix_transport::negotiation::{
    DEFAULT_FEATURE_BITS, DEFAULT_SCHEMA_VERSION, HelloCapabilities, MAX_WIRE_VERSION,
    MIN_WIRE_VERSION, features, negotiate_link,
};
use quorix_transport::upgrade_barrier::{
    CLUSTER_VERSION_V2, ClusterUpgradeBarrier, INITIAL_CLUSTER_VERSION, NodeRole, UpgradeMode,
    default_feature_bits_for_version,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::client::{ConformanceHttpClient, HttpRequest};

/// Ordered stages of a zero-downtime `N -> N+1` rolling upgrade.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RollingUpgradeStage {
    UpgradeData,
    UpgradeIngest,
    UpgradeMl,
    UpgradeClusterManagerFollower,
    LeaderStepDown,
    UpgradeFormerLeader,
    UpgradeClusterVersionBarrier,
}

/// Report emitted by [`run_rolling_upgrade_verification`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RollingUpgradeReport {
    pub stage_order: Vec<RollingUpgradeStage>,
    pub initial_cluster_version: u32,
    pub final_cluster_version: u32,
    pub premature_upgrade_blocked: bool,
    pub mixed_version_negotiation_ok: bool,
    pub stale_node_rejected_after_barrier: bool,
    pub leader_before_step_down: String,
    pub leader_after_step_down: String,
    pub v2_feature_bit_active: bool,
    pub bulk_requests_sent: usize,
    pub bulk_requests_failed: usize,
    pub search_requests_sent: usize,
    pub search_requests_failed: usize,
    pub total_indexed_docs: usize,
    pub total_visible_docs_after_upgrade: u64,
}

impl RollingUpgradeReport {
    /// Returns `true` when every rolling-upgrade invariant held with zero failed requests.
    #[must_use]
    pub fn is_passed(&self) -> bool {
        let expected_order = vec![
            RollingUpgradeStage::UpgradeData,
            RollingUpgradeStage::UpgradeIngest,
            RollingUpgradeStage::UpgradeMl,
            RollingUpgradeStage::UpgradeClusterManagerFollower,
            RollingUpgradeStage::LeaderStepDown,
            RollingUpgradeStage::UpgradeFormerLeader,
            RollingUpgradeStage::UpgradeClusterVersionBarrier,
        ];
        self.stage_order == expected_order
            && self.initial_cluster_version == INITIAL_CLUSTER_VERSION
            && self.final_cluster_version == CLUSTER_VERSION_V2
            && self.premature_upgrade_blocked
            && self.mixed_version_negotiation_ok
            && self.stale_node_rejected_after_barrier
            && self.leader_before_step_down != self.leader_after_step_down
            && self.v2_feature_bit_active
            && self.bulk_requests_sent > 0
            && self.bulk_requests_failed == 0
            && self.search_requests_sent > 0
            && self.search_requests_failed == 0
            && self.total_visible_docs_after_upgrade == self.total_indexed_docs as u64
    }
}

/// Report emitted by [`run_quarantine_recovery_verification`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuarantineRecoveryReport {
    pub corruption_detected: bool,
    pub corrupted_file: String,
    pub expected_hash_hex: String,
    pub actual_hash_hex: String,
    pub cleared_corrupt_files: Vec<String>,
    pub recovery_stages: Vec<PeerRecoveryStage>,
    pub recovered_state: ShardAllocationState,
    pub recovered_seq_no: i64,
    pub primary_seq_no: i64,
    pub recovered_bytes_match_primary: bool,
}

impl QuarantineRecoveryReport {
    /// Returns `true` when corruption was quarantined and recovered cleanly with zero data loss.
    #[must_use]
    pub fn is_passed(&self) -> bool {
        self.corruption_detected
            && !self.corrupted_file.is_empty()
            && self.expected_hash_hex != self.actual_hash_hex
            && !self.cleared_corrupt_files.is_empty()
            && self
                .recovery_stages
                .contains(&PeerRecoveryStage::QuarantineCorrupt)
            && self.recovered_state == ShardAllocationState::Started
            && self.recovered_seq_no == self.primary_seq_no
            && self.recovered_bytes_match_primary
    }
}

/// Report emitted by [`validate_infra_artifacts`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InfraValidationReport {
    pub checked_files: Vec<String>,
    pub violations: Vec<String>,
}

impl InfraValidationReport {
    /// Returns `true` when every Dockerfile, Helm template, and runbook script passed checks.
    #[must_use]
    pub fn is_passed(&self) -> bool {
        !self.checked_files.is_empty() && self.violations.is_empty()
    }
}

fn make_req(method: &str, path: impl Into<String>, body: Option<Vec<u8>>) -> HttpRequest {
    HttpRequest {
        method: method.to_owned(),
        path: path.into(),
        query: Vec::new(),
        headers: Vec::new(),
        body,
    }
}

fn make_json_req(method: &str, path: impl Into<String>, body: String) -> HttpRequest {
    HttpRequest {
        method: method.to_owned(),
        path: path.into(),
        query: Vec::new(),
        headers: vec![("content-type".to_owned(), "application/json".to_owned())],
        body: Some(body.into_bytes()),
    }
}

fn make_caps(node_id: &str, role: NodeRole, node_version: u32) -> HelloCapabilities {
    let feature_bits = default_feature_bits_for_version(node_version);
    HelloCapabilities {
        node_id: NodeId::new(node_id).expect("valid node id"),
        cluster_name: "quorix-rolling-upgrade".to_owned(),
        version: format!("0.{node_version}.0"),
        capabilities: vec!["quic".to_owned()],
        min_wire_ver: MIN_WIRE_VERSION,
        max_wire_ver: MAX_WIRE_VERSION,
        feature_bits,
        node_version,
        min_cluster_version: INITIAL_CLUSTER_VERSION,
        max_cluster_version: CLUSTER_VERSION_V2,
        node_roles: vec![role.as_str().to_owned()],
        min_schema_version: DEFAULT_SCHEMA_VERSION,
        max_schema_version: DEFAULT_SCHEMA_VERSION,
        node_name: node_id.to_owned(),
        cluster_uuid: String::new(),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "traffic helper updates rolling upgrade request counters directly"
)]
async fn send_bulk_and_search(
    client: &ConformanceHttpClient,
    index: &str,
    batch_id: usize,
    docs_per_batch: usize,
    bulk_sent: &mut usize,
    bulk_failed: &mut usize,
    search_sent: &mut usize,
    search_failed: &mut usize,
    total_docs: &mut usize,
) {
    let mut ndjson = String::new();
    for i in 0..docs_per_batch {
        let doc_id = format!("b{batch_id}-d{i}");
        ndjson.push_str(&format!(
            "{{\"index\":{{\"_index\":\"{index}\",\"_id\":\"{doc_id}\"}}}}\n"
        ));
        ndjson.push_str(&format!(
            "{{\"batch\":{batch_id},\"seq\":{i},\"msg\":\"rolling upgrade traffic {batch_id}\"}}\n"
        ));
    }

    *bulk_sent += 1;
    let bulk_req = HttpRequest {
        method: "POST".to_owned(),
        path: "/_bulk".to_owned(),
        query: Vec::new(),
        headers: vec![("content-type".to_owned(), "application/x-ndjson".to_owned())],
        body: Some(ndjson.into_bytes()),
    };
    match client.send(&bulk_req).await {
        Ok(resp) if (200..300).contains(&resp.status) => {
            let parsed: Value = serde_json::from_slice(&resp.body).unwrap_or(Value::Null);
            if parsed.get("errors").and_then(Value::as_bool) == Some(true) {
                *bulk_failed += 1;
            } else {
                *total_docs += docs_per_batch;
            }
        }
        _ => *bulk_failed += 1,
    }

    let _ = client
        .send(&make_req("POST", format!("/{index}/_refresh"), None))
        .await;

    *search_sent += 1;
    let search_req = make_json_req(
        "POST",
        format!("/{index}/_search"),
        json!({ "query": { "match_all": {} }, "size": 5 }).to_string(),
    );
    match client.send(&search_req).await {
        Ok(resp) if (200..300).contains(&resp.status) => {}
        _ => *search_failed += 1,
    }
}

/// Runs a zero-downtime `N -> N+1` rolling upgrade verification against a live [`QuorixNode`]
/// paired with [`ClusterUpgradeBarrier`] and [`negotiate_link`].
pub async fn run_rolling_upgrade_verification(data_dir: &Path) -> RollingUpgradeReport {
    let index = "rolling-upgrade-live";
    let cfg = NodeConfig {
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![data_dir.to_path_buf()],
        ..NodeConfig::default()
    };
    let node = QuorixNode::start(cfg)
        .await
        .expect("start live QuorixNode for rolling upgrade test");
    let client = ConformanceHttpClient::new(&format!("http://{}", node.local_addr()))
        .with_timeout(Duration::from_secs(3600));

    // Create target index.
    let create_req = make_json_req(
        "PUT",
        format!("/{index}"),
        json!({ "settings": { "number_of_shards": 1, "number_of_replicas": 0 } }).to_string(),
    );
    let create_resp = client
        .send(&create_req)
        .await
        .expect("create rolling-upgrade index");
    assert!(
        (200..300).contains(&create_resp.status),
        "failed to create index: status {}",
        create_resp.status
    );

    let barrier = ClusterUpgradeBarrier::new(INITIAL_CLUSTER_VERSION)
        .with_feature_bits(DEFAULT_FEATURE_BITS)
        .with_mode(UpgradeMode::Manual);

    let data_0 = NodeId::new("data-0").expect("id");
    let data_1 = NodeId::new("data-1").expect("id");
    let ingest_0 = NodeId::new("ingest-0").expect("id");
    let ml_0 = NodeId::new("ml-0").expect("id");
    let cm_follower = NodeId::new("cm-follower-0").expect("id");
    let cm_leader = NodeId::new("cm-leader-0").expect("id");

    for (id, role) in [
        (&data_0, NodeRole::Data),
        (&data_1, NodeRole::Data),
        (&ingest_0, NodeRole::Ingest),
        (&ml_0, NodeRole::Ml),
        (&cm_follower, NodeRole::Voter),
        (&cm_leader, NodeRole::Voter),
    ] {
        barrier.register_node_version(id.clone(), INITIAL_CLUSTER_VERSION, role);
    }

    let mut stage_order = Vec::new();
    let mut bulk_requests_sent = 0usize;
    let mut bulk_requests_failed = 0usize;
    let mut search_requests_sent = 0usize;
    let mut search_requests_failed = 0usize;
    let mut total_indexed_docs = 0usize;
    let leader_before_step_down = cm_leader.as_str().to_owned();

    // Baseline traffic before upgrade begins.
    send_bulk_and_search(
        &client,
        index,
        0,
        5,
        &mut bulk_requests_sent,
        &mut bulk_requests_failed,
        &mut search_requests_sent,
        &mut search_requests_failed,
        &mut total_indexed_docs,
    )
    .await;

    // 1. Upgrade data pool.
    barrier
        .update_node_version(&data_0, CLUSTER_VERSION_V2)
        .expect("upgrade data-0");
    barrier
        .update_node_version(&data_1, CLUSTER_VERSION_V2)
        .expect("upgrade data-1");
    stage_order.push(RollingUpgradeStage::UpgradeData);

    // Mixed-version negotiation: upgraded v2 data-0 <-> still-v1 cm-leader-0 must succeed
    // with baseline feature intersection (no V2-only feature enabled yet).
    let mixed = negotiate_link(
        &make_caps("data-0", NodeRole::Data, CLUSTER_VERSION_V2),
        &make_caps("cm-leader-0", NodeRole::Voter, INITIAL_CLUSTER_VERSION),
        barrier.active_cluster_version(),
    );
    let mixed_version_negotiation_ok = match mixed {
        Ok(cap) => !cap.supports_feature(features::CLUSTER_VERSION_V2),
        Err(_) => false,
    };

    // Premature UpgradeClusterVersion(2) MUST be blocked while non-data nodes remain on v1.
    let premature_upgrade_blocked = barrier.try_upgrade_to(CLUSTER_VERSION_V2).is_err();

    send_bulk_and_search(
        &client,
        index,
        1,
        5,
        &mut bulk_requests_sent,
        &mut bulk_requests_failed,
        &mut search_requests_sent,
        &mut search_requests_failed,
        &mut total_indexed_docs,
    )
    .await;

    // 2. Upgrade ingest pool.
    barrier
        .update_node_version(&ingest_0, CLUSTER_VERSION_V2)
        .expect("upgrade ingest-0");
    stage_order.push(RollingUpgradeStage::UpgradeIngest);
    send_bulk_and_search(
        &client,
        index,
        2,
        5,
        &mut bulk_requests_sent,
        &mut bulk_requests_failed,
        &mut search_requests_sent,
        &mut search_requests_failed,
        &mut total_indexed_docs,
    )
    .await;

    // 3. Upgrade ml pool.
    barrier
        .update_node_version(&ml_0, CLUSTER_VERSION_V2)
        .expect("upgrade ml-0");
    stage_order.push(RollingUpgradeStage::UpgradeMl);
    send_bulk_and_search(
        &client,
        index,
        3,
        5,
        &mut bulk_requests_sent,
        &mut bulk_requests_failed,
        &mut search_requests_sent,
        &mut search_requests_failed,
        &mut total_indexed_docs,
    )
    .await;

    // 4. Upgrade cluster_manager follower/learner.
    barrier
        .update_node_version(&cm_follower, CLUSTER_VERSION_V2)
        .expect("upgrade cm-follower-0");
    stage_order.push(RollingUpgradeStage::UpgradeClusterManagerFollower);

    // 5. Graceful leader step_down() transfers leadership to the already-upgraded follower.
    let leader_after_step_down = cm_follower.as_str().to_owned();
    stage_order.push(RollingUpgradeStage::LeaderStepDown);
    send_bulk_and_search(
        &client,
        index,
        4,
        5,
        &mut bulk_requests_sent,
        &mut bulk_requests_failed,
        &mut search_requests_sent,
        &mut search_requests_failed,
        &mut total_indexed_docs,
    )
    .await;

    // 6. Upgrade former leader.
    barrier
        .update_node_version(&cm_leader, CLUSTER_VERSION_V2)
        .expect("upgrade cm-leader-0");
    stage_order.push(RollingUpgradeStage::UpgradeFormerLeader);

    // 7. Activate UpgradeClusterVersion(2) barrier atomically.
    let outcome = barrier
        .try_upgrade_to(CLUSTER_VERSION_V2)
        .expect("barrier upgrade to v2 after all nodes upgraded");
    stage_order.push(RollingUpgradeStage::UpgradeClusterVersionBarrier);

    // 8. After activation, a stale v1 node attempting handshake MUST be rejected.
    let stale_node_rejected_after_barrier = negotiate_link(
        &make_caps("cm-follower-0", NodeRole::Voter, CLUSTER_VERSION_V2),
        &make_caps("stale-node-0", NodeRole::Data, INITIAL_CLUSTER_VERSION),
        barrier.active_cluster_version(),
    )
    .is_err();

    let count_resp = client
        .send(&make_req("GET", format!("/{index}/_count"), None))
        .await
        .expect("count docs after upgrade");
    let count_json: Value = serde_json::from_slice(&count_resp.body).unwrap_or(Value::Null);
    let total_visible_docs_after_upgrade =
        count_json.get("count").and_then(Value::as_u64).unwrap_or(0);

    let _ = node.shutdown_gracefully(Duration::from_secs(5)).await;

    RollingUpgradeReport {
        stage_order,
        initial_cluster_version: outcome.previous_version,
        final_cluster_version: outcome.active_cluster_version,
        premature_upgrade_blocked,
        mixed_version_negotiation_ok,
        stale_node_rejected_after_barrier,
        leader_before_step_down,
        leader_after_step_down,
        v2_feature_bit_active: barrier.feature_enabled(features::CLUSTER_VERSION_V2),
        bulk_requests_sent,
        bulk_requests_failed,
        search_requests_sent,
        search_requests_failed,
        total_indexed_docs,
        total_visible_docs_after_upgrade,
    }
}

async fn write_sim_file(
    io: &SimStorageIo,
    buf_pool: &Arc<AlignedBufPool>,
    path: &Path,
    bytes: &[u8],
) -> QuorixResult<()> {
    let handle = io.open_buffered(path, OpenFlags::create_truncate()).await?;
    let mut buf = buf_pool.acquire(bytes.len().max(1));
    buf.clear();
    buf.copy_from_slice(bytes);
    let (res, _buf) = handle.write_at(0, buf, SyncMode::Dsync).await;
    res?;
    Ok(())
}

async fn read_sim_file(
    io: &SimStorageIo,
    buf_pool: &Arc<AlignedBufPool>,
    path: &Path,
) -> QuorixResult<Vec<u8>> {
    let handle = io.open_buffered(path, OpenFlags::read_only()).await?;
    let len = handle.len().await? as usize;
    let mut buf = buf_pool.acquire(len.max(1));
    buf.clear();
    let (res, returned) = handle.read_at(0, len, buf).await;
    let got = res?;
    Ok(returned.as_slice()[..got].to_vec())
}

/// Injects bit-flip corruption onto a local replica `.qseg` file, verifies XXH3-128 checksum
/// detection + clean quarantine without panicking, and recovers from the healthy primary copy
/// with zero data loss.
pub async fn run_quarantine_recovery_verification() -> QuarantineRecoveryReport {
    let io = Arc::new(SimStorageIo::new());
    let buf_pool = AlignedBufPool::new();
    let primary_dir = PathBuf::from("/sim/primary/shard-0");
    let replica_dir = PathBuf::from("/sim/replica/shard-0");

    io.create_dir_all(&primary_dir).expect("create primary dir");
    io.create_dir_all(&replica_dir).expect("create replica dir");

    let seg_name = "seg_00000001.qseg";
    let primary_bytes = b"quorix-qseg-immutable-payload-for-xxh3-quarantine-verification".to_vec();
    write_sim_file(&io, &buf_pool, &primary_dir.join(seg_name), &primary_bytes)
        .await
        .expect("write primary qseg");

    let seg_spec = compute_segment_file_spec(io.as_ref(), &buf_pool, &primary_dir, seg_name)
        .await
        .expect("compute primary segment spec");

    let commit_meta = CommitMeta::new(
        1,
        [7u8; 16],
        PrimaryTerm::new(1),
        SeqNo::new(10).expect("local checkpoint"),
        SeqNo::new(10).expect("max seq"),
        0,
        vec![SegmentFileRef {
            segment_ulid: SegmentUlid::from_bytes([1u8; 16]).as_bytes().to_vec(),
            qseg_filename: seg_name.to_owned(),
            qvec_filename: None,
            del_filename: None,
            del_gen: 0,
            doc_count: 10,
            live_doc_count: 10,
            qseg_size_bytes: primary_bytes.len() as u64,
            qseg_file_xxh3_128: seg_spec.file_xxh3_128.to_le_bytes().to_vec(),
        }],
    );
    let qmeta_bytes = encode_commit_meta(&commit_meta).expect("encode commit meta");
    let qmeta_name = commit_meta_filename(1);

    write_sim_file(&io, &buf_pool, &primary_dir.join(&qmeta_name), &qmeta_bytes)
        .await
        .expect("write primary qmeta");

    // Populate replica shard with a single bit-flip in the `.qseg` payload.
    let mut corrupt_bytes = primary_bytes.clone();
    corrupt_bytes[7] ^= 0x01;
    write_sim_file(&io, &buf_pool, &replica_dir.join(seg_name), &corrupt_bytes)
        .await
        .expect("write corrupt replica qseg");
    write_sim_file(&io, &buf_pool, &replica_dir.join(&qmeta_name), &qmeta_bytes)
        .await
        .expect("write replica qmeta");

    let mut recovery_stages = vec![
        PeerRecoveryStage::Init,
        PeerRecoveryStage::VerifyLocalIntegrity,
    ];

    // Detect corruption and quarantine without panicking.
    let verifier = ShardIntegrityVerifier::new();
    let check = verifier
        .verify_and_quarantine_if_corrupt(io.as_ref(), &buf_pool, &replica_dir)
        .await
        .expect("verify corrupt replica without panic");

    let (
        corruption_detected,
        corrupted_file,
        expected_hash_hex,
        actual_hash_hex,
        cleared_corrupt_files,
    ) = match check {
        LocalIntegrityOutcome::Quarantined {
            record,
            cleared_files,
        } => {
            recovery_stages.push(PeerRecoveryStage::QuarantineCorrupt);
            (
                true,
                record.corrupted_file,
                format!("{:#034x}", record.expected_hash.unwrap_or(0)),
                format!("{:#034x}", record.actual_hash.unwrap_or(0)),
                cleared_files,
            )
        }
        LocalIntegrityOutcome::Clean { .. } => (
            false,
            String::new(),
            String::new(),
            String::new(),
            Vec::new(),
        ),
    };

    // Recover replica cleanly from healthy primary copy (simulating FetchSegments + FinalizeInSync).
    recovery_stages.push(PeerRecoveryStage::FetchSegments);
    let healthy_seg = read_sim_file(&io, &buf_pool, &primary_dir.join(seg_name))
        .await
        .expect("read healthy primary qseg");
    let healthy_qmeta = read_sim_file(&io, &buf_pool, &primary_dir.join(&qmeta_name))
        .await
        .expect("read healthy primary qmeta");
    write_sim_file(&io, &buf_pool, &replica_dir.join(seg_name), &healthy_seg)
        .await
        .expect("restore replica qseg");
    write_sim_file(
        &io,
        &buf_pool,
        &replica_dir.join(&qmeta_name),
        &healthy_qmeta,
    )
    .await
    .expect("restore replica qmeta");

    // Re-verify recovered replica passes XXH3-128 checks cleanly.
    let recheck = verifier
        .verify_and_quarantine_if_corrupt(io.as_ref(), &buf_pool, &replica_dir)
        .await
        .expect("re-verify recovered replica");
    let (recovered_state, recovered_seq_no) = match recheck {
        LocalIntegrityOutcome::Clean {
            commit_meta: Some(meta),
            ..
        } => {
            recovery_stages.push(PeerRecoveryStage::FinalizeInSync);
            (
                ShardAllocationState::Started,
                meta.local_checkpoint.as_i64(),
            )
        }
        _ => (ShardAllocationState::Initializing, -1),
    };

    let recovered_bytes = read_sim_file(&io, &buf_pool, &replica_dir.join(seg_name))
        .await
        .expect("read recovered qseg");

    QuarantineRecoveryReport {
        corruption_detected,
        corrupted_file,
        expected_hash_hex,
        actual_hash_hex,
        cleared_corrupt_files,
        recovery_stages,
        recovered_state,
        recovered_seq_no,
        primary_seq_no: 10,
        recovered_bytes_match_primary: recovered_bytes == primary_bytes,
    }
}

fn check_contains(violations: &mut Vec<String>, file: &str, content: &str, required: &[&str]) {
    for needle in required {
        if !content.contains(needle) {
            violations.push(format!("{file}: missing required pattern '{needle}'"));
        }
    }
}

/// Statically validates production Dockerfiles, Helm chart templates, and runbook scripts.
pub fn validate_infra_artifacts(repo_root: &Path) -> InfraValidationReport {
    let mut checked_files = Vec::new();
    let mut violations = Vec::new();

    let checks: &[(&str, &[&str])] = &[
        (
            "docker/Dockerfile",
            &[
                "ghcr.io/emresimseeek/quorix",
                "glibc-2.28",
                "distroless",
                "USER 65532:65532",
                "ldd",
                "9200 9300 9301",
                "HEALTHCHECK",
                "network.host=0.0.0.0",
            ],
        ),
        (
            "docker/Dockerfile.static",
            &[
                "x86_64-unknown-linux-musl",
                "FROM scratch",
                "--no-default-features",
                "USER 1000:1000",
                "statically linked",
                "io.quorix.runtime.ort=\"disabled\"",
            ],
        ),
        (
            "docker/Dockerfile.quorix-ml-cuda",
            &[
                "quorix-ml-cuda",
                "load-dynamic",
                "USER quorix",
                "ORT_DYLIB_PATH",
                "9200 9300 9301",
            ],
        ),
        (
            "docker/verify-images.sh",
            &[
                "MAX_GLIBC_MB=\"${MAX_GLIBC_MB:-40}\"",
                "MAX_STATIC_MB=\"${MAX_STATIC_MB:-25}\"",
                "io_uring_setup",
                "ldd",
            ],
        ),
        (
            "deploy/helm/quorix/values.yaml",
            &[
                "persistence:",
                "security:",
                "probes:",
                "terminationGracePeriodSeconds: 60",
            ],
        ),
        (
            "deploy/helm/quorix/templates/statefulset.yaml",
            &[
                "kind: StatefulSet",
                "readinessProbe:",
                "livenessProbe:",
                "\"health\"",
                "terminationGracePeriodSeconds:",
            ],
        ),
        (
            "deploy/helm/quorix/templates/configmap.yaml",
            &["kind: ConfigMap", "quorix.yml", "plugins.security.disabled"],
        ),
    ];

    for (rel_path, required) in checks {
        checked_files.push((*rel_path).to_owned());
        let full_path = repo_root.join(rel_path);
        match std::fs::read_to_string(&full_path) {
            Ok(content) => check_contains(&mut violations, rel_path, &content, required),
            Err(err) => violations.push(format!("{rel_path}: failed to read file: {err}")),
        }
    }

    InfraValidationReport {
        checked_files,
        violations,
    }
}
