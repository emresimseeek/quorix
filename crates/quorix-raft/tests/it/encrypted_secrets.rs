//! Integration tests: AEAD envelope-encrypted cluster secrets store with
//! zero-plaintext Raft persistence, zero-downtime KEK rotation, and strict role-scoped delivery.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use openraft::Config;
use openraft::type_config::async_runtime::WatchReceiver;
use quorix_common::{IndexUuid, QuorixError};
use quorix_raft::{
    AeadAlgorithm, EncryptedSecretEnvelope, KeyEncryptionProvider, LocalClusterRouter,
    LocalNodeKeystore, MockKmsProvider, NodeRoleSet, OpenRaftMetadataStore, QuorixRaftNode,
    SecretRoleScope,
};
use quorix_storage::SimStorageIo;

fn test_raft_config(cluster_name: &str) -> Arc<Config> {
    Arc::new(
        Config {
            cluster_name: cluster_name.to_owned(),
            heartbeat_interval: 50,
            // No test here waits for an election, so a busy machine must not start one: the node that
            // initializes the cluster is elected at once and stays the leader.
            election_timeout_min: 30_000,
            election_timeout_max: 60_000,
            ..Default::default()
        }
        .validate()
        .expect("valid raft config"),
    )
}

fn uuid_from_u64(v: u64) -> IndexUuid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&v.to_le_bytes());
    IndexUuid::from_bytes(bytes)
}

type ClusterNode = (
    Arc<OpenRaftMetadataStore<SimStorageIo>>,
    Arc<SimStorageIo>,
    PathBuf,
);

async fn boot_three_node_cluster(
    cluster_uuid: IndexUuid,
    cluster_name: &str,
) -> (LocalClusterRouter<SimStorageIo>, Vec<ClusterNode>, usize) {
    let router = LocalClusterRouter::new();
    let config = test_raft_config(cluster_name);
    let mut nodes = Vec::new();
    let mut membership = BTreeMap::new();

    for id in 1u64..=3 {
        let storage = Arc::new(SimStorageIo::new());
        let dir = PathBuf::from(format!("/raft-secrets-node-{id}"));
        storage.create_dir_all(&dir).expect("create_dir_all");

        let store = Arc::new(
            OpenRaftMetadataStore::open(
                Arc::clone(&storage),
                dir.clone(),
                id,
                cluster_uuid,
                cluster_name,
                Arc::clone(&config),
                router.factory(),
            )
            .await
            .expect("open OpenRaftMetadataStore"),
        );
        router
            .register(id, store.raft().clone(), store.leader_contact_handle())
            .await;
        membership.insert(
            id,
            QuorixRaftNode::new(
                id,
                format!("127.0.0.1:{}", 9300 + id),
                format!("127.0.0.1:{}", 9400 + id),
            ),
        );
        nodes.push((store, storage, dir));
    }

    nodes[0]
        .0
        .raft()
        .initialize(membership)
        .await
        .expect("initialize 3-node cluster");

    let leader_idx = wait_for_leader(&nodes).await;
    (router, nodes, leader_idx)
}

async fn wait_for_leader(nodes: &[ClusterNode]) -> usize {
    for _ in 0..1200 {
        for (idx, (store, _, _)) in nodes.iter().enumerate() {
            // A new leader accepts writes only after a quorum has acknowledged it, which the
            // first applied entry proves.
            let metrics = store.raft().metrics().borrow_watched().clone();
            if metrics.current_leader == Some(store.node_id()) && metrics.last_applied.is_some() {
                return idx;
            }
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("3-node cluster failed to elect a leader");
}

async fn wait_for_secret_count(nodes: &[ClusterNode], expected_len: usize, roles: NodeRoleSet) {
    for _ in 0..1200 {
        let all_match = nodes
            .iter()
            .all(|(store, _, _)| store.list_secrets_for_role(roles).len() == expected_len);
        if all_match {
            return;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("timed out waiting for all nodes to replicate {expected_len} secrets");
}

async fn wait_for_new_snapshot(
    store: &OpenRaftMetadataStore<SimStorageIo>,
    storage: &SimStorageIo,
    dir: &std::path::Path,
    prev_stats: Option<quorix_raft::SnapshotStreamStats>,
) {
    let snap_path = dir.join(quorix_raft::SNAPSHOT_FILENAME);
    let prev_bytes = storage.snapshot_files().get(&snap_path).cloned();
    for _ in 0..1200 {
        let cur_stats = store.last_snapshot_stats().await;
        let cur_bytes = storage.snapshot_files().get(&snap_path).cloned();
        if cur_bytes.is_some() && (cur_bytes != prev_bytes || cur_stats != prev_stats) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("timed out waiting for snapshot at {}", snap_path.display());
}

fn contains_subsequence(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn both_aead_algorithms_roundtrip_and_detect_tampering() {
    for alg in [AeadAlgorithm::Aes256Gcm, AeadAlgorithm::ChaCha20Poly1305] {
        let kms = MockKmsProvider::new("kek-v1", alg).expect("mock kms");
        let plaintext = b"sk-super-secret-llm-key-9999";
        let scope = SecretRoleScope::ML.union(SecretRoleScope::INGEST);

        let env =
            EncryptedSecretEnvelope::encrypt("ml.llm.api_key", plaintext, scope, alg, 1, &kms)
                .expect("encrypt envelope");

        // Debug output must never leak plaintext.
        let dbg_env = format!("{env:?}");
        assert!(!dbg_env.contains("sk-super-secret-llm-key-9999"));

        let decrypted = env
            .decrypt(NodeRoleSet::ml_only(), &kms)
            .expect("decrypt as ML");
        assert_eq!(decrypted.as_bytes(), plaintext);
        assert!(!format!("{decrypted:?}").contains("sk-super-secret-llm-key-9999"));

        // 1. Bit-flip in ciphertext must fail AEAD authentication.
        let mut tampered_ct = env.clone();
        tampered_ct.ciphertext_with_tag[0] ^= 0x01;
        assert!(matches!(
            tampered_ct.decrypt(NodeRoleSet::ml_only(), &kms),
            Err(QuorixError::Forbidden { .. })
        ));

        // 2. Bit-flip in nonce must fail AEAD authentication.
        let mut tampered_nonce = env.clone();
        tampered_nonce.nonce[0] ^= 0x80;
        assert!(matches!(
            tampered_nonce.decrypt(NodeRoleSet::ml_only(), &kms),
            Err(QuorixError::Forbidden { .. })
        ));

        // 3. Bit-flip in wrapped DEK must fail AEAD authentication.
        let mut tampered_dek = env.clone();
        tampered_dek.wrapped_dek.ciphertext_with_tag[0] ^= 0x40;
        assert!(matches!(
            tampered_dek.decrypt(NodeRoleSet::ml_only(), &kms),
            Err(QuorixError::Forbidden { .. })
        ));

        // 4. Tampering allowed_roles (AAD escalation attempt) must fail AEAD authentication.
        let mut tampered_roles = env.clone();
        tampered_roles.allowed_roles = SecretRoleScope::DATA.union(SecretRoleScope::ML);
        assert!(matches!(
            tampered_roles.decrypt(NodeRoleSet::data_only(), &kms),
            Err(QuorixError::Forbidden { .. })
        ));

        // 5. Tampering kek_id must fail validation/authentication.
        let mut tampered_kek = env.clone();
        tampered_kek.kek_id = "kek-forged".to_owned();
        assert!(matches!(
            tampered_kek.decrypt(NodeRoleSet::ml_only(), &kms),
            Err(QuorixError::Forbidden { .. })
        ));
    }
}

#[test]
fn unauthorized_role_rejected_before_kms_unwrap() {
    let kms = MockKmsProvider::new("kek-v1", AeadAlgorithm::Aes256Gcm).expect("mock kms");
    let env = EncryptedSecretEnvelope::encrypt(
        "ml.provider.openai.key",
        b"sk-super-secret-llm-key-9999",
        SecretRoleScope::ML.union(SecretRoleScope::INGEST),
        AeadAlgorithm::Aes256Gcm,
        1,
        &kms,
    )
    .expect("encrypt");

    let unwraps_before = kms.unwrap_count();
    let err = env
        .decrypt(NodeRoleSet::data_only(), &kms)
        .expect_err("data node must be denied");
    assert!(matches!(err, QuorixError::Forbidden { .. }));
    assert_eq!(
        kms.unwrap_count(),
        unwraps_before,
        "KMS unwrap_dek must not be called for unauthorized roles"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn three_node_raft_zero_plaintext_on_disk_rotation_and_role_scoping() {
    let (_router, nodes, leader_idx) =
        boot_three_node_cluster(uuid_from_u64(0x8601), "quorix-secrets-test").await;
    let leader = &nodes[leader_idx].0;

    let kms = MockKmsProvider::new("kek-v1", AeadAlgorithm::Aes256Gcm).expect("mock kms");

    let oidc_secret = "oidc-client-secret-abc123XYZ";
    let s3_secret = "s3-aws-secret-access-key-7890";
    let llm_secret = "sk-super-secret-llm-key-9999";

    let oidc_env = EncryptedSecretEnvelope::encrypt(
        "authc.oidc.client_secret",
        oidc_secret.as_bytes(),
        SecretRoleScope::CLUSTER_MANAGER,
        AeadAlgorithm::Aes256Gcm,
        1,
        &kms,
    )
    .expect("encrypt oidc");

    let s3_env = EncryptedSecretEnvelope::encrypt(
        "s3.client.default.secret_key",
        s3_secret.as_bytes(),
        SecretRoleScope::CLUSTER_MANAGER.union(SecretRoleScope::DATA),
        AeadAlgorithm::ChaCha20Poly1305,
        1,
        &kms,
    )
    .expect("encrypt s3");

    let llm_env = EncryptedSecretEnvelope::encrypt(
        "ml.llm.api_key",
        llm_secret.as_bytes(),
        SecretRoleScope::ML.union(SecretRoleScope::INGEST),
        AeadAlgorithm::Aes256Gcm,
        1,
        &kms,
    )
    .expect("encrypt llm");

    let original_llm_ct = llm_env.ciphertext_with_tag.clone();
    let original_llm_nonce = llm_env.nonce;

    leader
        .put_secret_envelope(oidc_env)
        .await
        .expect("put oidc");
    leader.put_secret_envelope(s3_env).await.expect("put s3");
    leader.put_secret_envelope(llm_env).await.expect("put llm");

    // Wait for replication of all 3 secrets across every node.
    wait_for_secret_count(
        &nodes,
        3,
        NodeRoleSet {
            is_cluster_manager_voter: true,
            is_data: true,
            is_ingest: true,
            is_ml: true,
        },
    )
    .await;

    // Trigger snapshot on every node and wait until each snapshot is persisted to SimStorageIo.
    for (store, storage, dir) in &nodes {
        let prev_stats = store.last_snapshot_stats().await;
        store.trigger_snapshot().await.expect("trigger snapshot");
        wait_for_new_snapshot(store, storage, dir, prev_stats).await;
    }

    // ZERO PLAINTEXT ON DISK INVARIANT: scan EVERY raw byte of EVERY file on EVERY node.
    let secrets = [oidc_secret, s3_secret, llm_secret];
    let mut total_files_scanned = 0usize;
    for (idx, (_, storage, _)) in nodes.iter().enumerate() {
        let files = storage.snapshot_files();
        assert!(
            !files.is_empty(),
            "node {} should have durable files",
            idx + 1
        );
        for (path, bytes) in &files {
            total_files_scanned += 1;
            for secret in &secrets {
                assert!(
                    !contains_subsequence(bytes, secret.as_bytes()),
                    "PLAINTEXT LEAK detected on node {} in {}: found secret substring!",
                    idx + 1,
                    path.display()
                );
            }
        }
    }
    assert!(total_files_scanned >= 3);

    // STRICT ROLE-SCOPED DELIVERY & DECRYPTION on every node (leader + followers).
    for (store, _, _) in &nodes {
        let data_list = store.list_secrets_for_role(NodeRoleSet::data_only());
        assert_eq!(data_list.len(), 1);
        assert_eq!(data_list[0].secret_name, "s3.client.default.secret_key");

        let unwraps_before = kms.unwrap_count();
        let data_err = store
            .decrypt_secret_for_role("ml.llm.api_key", NodeRoleSet::data_only(), &kms)
            .expect_err("pure Data node must NOT decrypt ML/Ingest secret");
        assert!(matches!(data_err, QuorixError::Forbidden { .. }));
        assert_eq!(kms.unwrap_count(), unwraps_before);

        let ml_list = store.list_secrets_for_role(NodeRoleSet::ml_only());
        assert_eq!(ml_list.len(), 1);
        assert_eq!(ml_list[0].secret_name, "ml.llm.api_key");
        let ml_plain = store
            .decrypt_secret_for_role("ml.llm.api_key", NodeRoleSet::ml_only(), &kms)
            .expect("ML node must decrypt ML/Ingest secret");
        assert_eq!(ml_plain.as_str().expect("utf8"), llm_secret);

        let ingest_list = store.list_secrets_for_role(NodeRoleSet::ingest_only());
        assert_eq!(ingest_list.len(), 1);
        assert_eq!(ingest_list[0].secret_name, "ml.llm.api_key");
        let ingest_plain = store
            .decrypt_secret_for_role("ml.llm.api_key", NodeRoleSet::ingest_only(), &kms)
            .expect("Ingest node must decrypt ML/Ingest secret");
        assert_eq!(ingest_plain.as_str().expect("utf8"), llm_secret);
    }

    // KEY ROTATION WITHOUT PAYLOAD RE-ENCRYPTION: kek-v1 -> kek-v2.
    kms.rotate_kek("kek-v2").expect("rotate KMS kek");
    let rotated = leader
        .rotate_secret_dek("ml.llm.api_key", &kms)
        .await
        .expect("rotate_secret_dek");
    assert_eq!(rotated.kek_id, "kek-v2");
    assert_eq!(rotated.wrapped_dek.kek_id, "kek-v2");
    assert_eq!(
        rotated.ciphertext_with_tag, original_llm_ct,
        "KEK rotation must NOT re-encrypt payload ciphertext"
    );
    assert_eq!(
        rotated.nonce, original_llm_nonce,
        "KEK rotation must preserve payload nonce"
    );

    // Wait for followers to observe kek-v2 and decrypt cleanly.
    for _ in 0..1200 {
        let all_v2 = nodes.iter().all(|(store, _, _)| {
            store
                .get_secret_envelope_for_role("ml.llm.api_key", NodeRoleSet::ml_only())
                .map(|e| e.kek_id == "kek-v2")
                .unwrap_or(false)
        });
        if all_v2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    for (store, _, _) in &nodes {
        let env = store
            .get_secret_envelope_for_role("ml.llm.api_key", NodeRoleSet::ml_only())
            .expect("get rotated env");
        assert_eq!(env.kek_id, "kek-v2");
        assert_eq!(env.ciphertext_with_tag, original_llm_ct);
        let plain = store
            .decrypt_secret_for_role("ml.llm.api_key", NodeRoleSet::ml_only(), &kms)
            .expect("decrypt after rotation");
        assert_eq!(plain.as_str().expect("utf8"), llm_secret);
    }

    // Snapshot restart recovery preserves encrypted secrets cleanly.
    let prev_stats = leader.last_snapshot_stats().await;
    leader
        .trigger_snapshot()
        .await
        .expect("snapshot after rotate");
    wait_for_new_snapshot(
        leader,
        &nodes[leader_idx].1,
        &nodes[leader_idx].2,
        prev_stats,
    )
    .await;
    let storage = Arc::clone(&nodes[leader_idx].1);
    let dir = nodes[leader_idx].2.clone();
    let recovered = quorix_raft::QuorixRaftStateMachine::open(storage, dir)
        .await
        .expect("recover state machine from snapshot");
    let recovered_secrets = recovered.secrets_handle().load_full();
    let rec_llm = recovered_secrets
        .get("ml.llm.api_key")
        .expect("recovered llm secret");
    assert_eq!(rec_llm.kek_id, "kek-v2");
    assert_eq!(rec_llm.ciphertext_with_tag, original_llm_ct);

    // DeleteSecret removes across cluster.
    let removed = leader
        .delete_secret("authc.oidc.client_secret")
        .await
        .expect("delete oidc");
    assert!(removed);
    wait_for_secret_count(
        &nodes,
        2,
        NodeRoleSet {
            is_cluster_manager_voter: true,
            is_data: true,
            is_ingest: true,
            is_ml: true,
        },
    )
    .await;
}

#[tokio::test]
async fn local_node_keystore_storage_io_persistence_and_rotation() {
    let storage = SimStorageIo::new();
    let dir = PathBuf::from("/keystore-test");
    storage.create_dir_all(&dir).expect("create dir");

    let ks = LocalNodeKeystore::in_memory("kek-v1", AeadAlgorithm::Aes256Gcm).expect("keystore");
    let env = ks
        .put_secret(
            "s3.secret",
            b"super-secret-s3-token",
            SecretRoleScope::DATA.union(SecretRoleScope::CLUSTER_MANAGER),
        )
        .expect("put secret");
    let orig_ct = env.ciphertext_with_tag.clone();

    ks.save_with_storage(&storage, &dir, "quorix.keystore")
        .await
        .expect("save keystore");

    let reloaded = LocalNodeKeystore::load_with_storage(&storage, &dir, "quorix.keystore")
        .await
        .expect("load keystore");
    assert_eq!(reloaded.active_kek_id(), "kek-v1");
    assert_eq!(reloaded.rotate_all_secrets("kek-v2").expect("rotate"), 1);

    let rotated = reloaded.get_envelope("s3.secret").expect("rotated env");
    assert_eq!(rotated.kek_id, "kek-v2");
    assert_eq!(rotated.ciphertext_with_tag, orig_ct);
    let plain = rotated
        .decrypt(NodeRoleSet::data_only(), &reloaded)
        .expect("decrypt");
    assert_eq!(plain.as_bytes(), b"super-secret-s3-token");
}
