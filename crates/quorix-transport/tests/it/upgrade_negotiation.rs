use std::net::{IpAddr, Ipv4Addr};
use std::sync::Arc;
use std::time::Duration;

use quorix_common::{NodeId, QuorixError};
use quorix_transport::config::test_support::{
    LoopbackCertificates, generate_loopback_certificates,
};
use quorix_transport::{
    ClusterUpgradeBarrier, ClusterVersionedFeatureGate, EchoServerHandler, NodeRole, QuicConfig,
    QuicTlsConfig, QuicTransport, QuorixNetwork, RegisteredNodeVersion, TcpTransport, UpgradeMode,
    features,
};

fn node_id(name: &str) -> NodeId {
    NodeId::new(name).expect("valid node id")
}

fn tls_for(certs: &LoopbackCertificates) -> QuicTlsConfig {
    QuicTlsConfig::from_pem(
        certs.server_cert_pem.as_bytes(),
        certs.server_key_pem.as_bytes(),
        certs.ca_pem.as_bytes(),
        "localhost",
    )
    .expect("build loopback TLS config")
}

fn base_config(
    name: &str,
    node_version: u32,
    wire_range: (u16, u16),
    feature_bits: u64,
    role: NodeRole,
    barrier: &Arc<ClusterUpgradeBarrier>,
) -> QuicConfig {
    QuicConfig::new(node_id(name))
        .with_bind_ip(IpAddr::V4(Ipv4Addr::LOCALHOST))
        .with_control_port(0)
        .with_data_port(0)
        .with_node_version(node_version)
        .with_cluster_version_range(1, node_version)
        .with_wire_version_range(wire_range.0, wire_range.1)
        .with_feature_bits(feature_bits)
        .with_node_roles(vec![role.as_str().to_owned()])
        .with_upgrade_barrier(Arc::clone(barrier))
}

struct QuicNode {
    node_id: NodeId,
    transport: Arc<QuicTransport>,
}

struct TcpNode {
    node_id: NodeId,
    transport: Arc<TcpTransport>,
}

async fn bind_quic_node(
    name: &str,
    certs: &LoopbackCertificates,
    node_version: u32,
    wire_range: (u16, u16),
    feature_bits: u64,
    role: NodeRole,
    barrier: &Arc<ClusterUpgradeBarrier>,
) -> QuicNode {
    let config = base_config(name, node_version, wire_range, feature_bits, role, barrier);
    let transport = QuicTransport::bind(config, tls_for(certs), Arc::new(EchoServerHandler))
        .await
        .expect("bind QUIC transport");
    QuicNode {
        node_id: node_id(name),
        transport,
    }
}

async fn bind_tcp_node(
    name: &str,
    certs: &LoopbackCertificates,
    node_version: u32,
    wire_range: (u16, u16),
    feature_bits: u64,
    role: NodeRole,
    barrier: &Arc<ClusterUpgradeBarrier>,
) -> TcpNode {
    let config = base_config(name, node_version, wire_range, feature_bits, role, barrier);
    let transport = TcpTransport::bind(config, tls_for(certs), Arc::new(EchoServerHandler))
        .await
        .expect("bind TCP transport");
    TcpNode {
        node_id: node_id(name),
        transport,
    }
}

fn register_quic_mesh(nodes: &[QuicNode]) {
    for node in nodes {
        for peer in nodes {
            if node.node_id != peer.node_id {
                node.transport.register_peer(
                    peer.node_id.clone(),
                    peer.transport.control_addr(),
                    peer.transport.data_addr(),
                );
            }
        }
    }
}

fn register_tcp_mesh(nodes: &[&TcpNode]) {
    for node in nodes {
        for peer in nodes {
            if node.node_id != peer.node_id {
                node.transport.register_peer(
                    peer.node_id.clone(),
                    peer.transport.control_addr(),
                    peer.transport.data_addr(),
                );
            }
        }
    }
}

async fn peer_capabilities<T: QuorixNetwork>(
    transport: &Arc<T>,
    peer: &NodeId,
) -> quorix_common::QuorixResult<quorix_transport::PeerCapabilities> {
    tokio::time::timeout(
        Duration::from_secs(30),
        transport.as_ref().peer_capabilities(peer.clone()),
    )
    .await
    .expect("peer_capabilities timed out")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mixed_version_five_node_cluster_negotiation_and_upgrade_barrier() {
    let certs = generate_loopback_certificates().expect("ephemeral certs");
    let barrier = Arc::new(ClusterUpgradeBarrier::new(1));

    let roles = [
        NodeRole::Voter,
        NodeRole::Learner,
        NodeRole::Data,
        NodeRole::Ingest,
        NodeRole::Ml,
    ];
    let names = [
        "node-voter",
        "node-learner",
        "node-data",
        "node-ingest",
        "node-ml",
    ];
    let versions = [1u32, 1, 1, 2, 2];
    let wire_ranges = [(1u16, 1u16), (1, 1), (1, 1), (1, 2), (1, 2)];
    let feature_bits = [
        features::BASELINE,
        features::BASELINE,
        features::BASELINE,
        features::V2,
        features::V2,
    ];

    for index in 0..names.len() {
        barrier.register_node(
            node_id(names[index]),
            RegisteredNodeVersion::new(versions[index], roles[index])
                .with_wire_range(wire_ranges[index].0, wire_ranges[index].1)
                .with_feature_bits(feature_bits[index]),
        );
    }

    let mut nodes = Vec::new();
    for index in 0..names.len() {
        nodes.push(
            bind_quic_node(
                names[index],
                &certs,
                versions[index],
                wire_ranges[index],
                feature_bits[index],
                roles[index],
                &barrier,
            )
            .await,
        );
    }
    register_quic_mesh(&nodes);

    // v1 <-> v1 negotiates wire v1 with baseline feature intersection.
    let caps_v1_v1 = peer_capabilities(&nodes[0].transport, &nodes[1].node_id)
        .await
        .expect("v1->v1 handshake succeeds");
    assert_eq!(caps_v1_v1.node_version, 1);
    assert_eq!(caps_v1_v1.negotiated_wire_version, 1);
    assert_eq!(
        (caps_v1_v1.min_wire_version, caps_v1_v1.max_wire_version),
        (1, 1)
    );
    assert_eq!(caps_v1_v1.feature_bits, features::BASELINE);
    assert_eq!(caps_v1_v1.negotiated_features, features::BASELINE);
    assert_eq!(caps_v1_v1.node_roles, vec!["learner".to_owned()]);
    assert!(caps_v1_v1.supports("quic-v1"));

    // v2 <-> v2 negotiates wire v2 and the full v2 feature set.
    let caps_v2_v2 = peer_capabilities(&nodes[3].transport, &nodes[4].node_id)
        .await
        .expect("v2->v2 handshake succeeds");
    assert_eq!(caps_v2_v2.node_version, 2);
    assert_eq!(caps_v2_v2.negotiated_wire_version, 2);
    assert!(caps_v2_v2.negotiated_wire_v2());
    assert_eq!(caps_v2_v2.feature_bits, features::V2);
    assert_eq!(caps_v2_v2.negotiated_features, features::V2);
    assert_eq!(caps_v2_v2.node_roles, vec!["ml".to_owned()]);
    assert!(caps_v2_v2.supports_feature(features::CLUSTER_VERSION_V2));

    // Mixed v1 <-> v2 downgrades the wire to v1 and intersects feature bits.
    let caps_v2_to_v1 = peer_capabilities(&nodes[3].transport, &nodes[0].node_id)
        .await
        .expect("v2->v1 handshake succeeds over downgraded wire v1");
    assert_eq!(caps_v2_to_v1.node_version, 1);
    assert_eq!(caps_v2_to_v1.negotiated_wire_version, 1);
    assert_eq!(caps_v2_to_v1.feature_bits, features::BASELINE);
    assert_eq!(caps_v2_to_v1.negotiated_features, features::BASELINE);
    assert!(!caps_v2_to_v1.supports_feature(features::CLUSTER_VERSION_V2));

    let caps_v1_to_v2 = peer_capabilities(&nodes[0].transport, &nodes[3].node_id)
        .await
        .expect("v1->v2 handshake succeeds over downgraded wire v1");
    assert_eq!(caps_v1_to_v2.node_version, 2);
    assert_eq!(caps_v1_to_v2.negotiated_wire_version, 1);
    assert_eq!(caps_v1_to_v2.feature_bits, features::V2);
    assert_eq!(caps_v1_to_v2.negotiated_features, features::BASELINE);
    assert_eq!(caps_v1_to_v2.node_roles, vec!["ingest".to_owned()]);

    // Capabilities are cached per peer.
    let cached = peer_capabilities(&nodes[3].transport, &nodes[4].node_id)
        .await
        .expect("cached peer capabilities");
    assert_eq!(cached, caps_v2_v2);

    // Premature upgrade is refused with structured blocking diagnostics.
    let evaluation = barrier.evaluate_upgrade(2);
    assert!(!evaluation.allowed);
    assert_eq!(evaluation.blocking_nodes.len(), 3);
    let mut blocking_ids: Vec<String> = evaluation
        .blocking_nodes
        .iter()
        .map(|blocking| blocking.node_id.as_str().to_owned())
        .collect();
    blocking_ids.sort();
    assert_eq!(
        blocking_ids,
        vec!["node-data", "node-learner", "node-voter"]
    );
    assert!(
        evaluation
            .blocking_nodes
            .iter()
            .all(|blocking| blocking.node_version == 1)
    );
    assert!(evaluation.diagnostic.contains("node-voter"));
    assert!(evaluation.diagnostic.contains("node_version=1"));
    assert!(evaluation.diagnostic.contains("node-learner"));
    assert!(evaluation.diagnostic.contains("node-data"));

    let refusal = barrier
        .try_upgrade_to(2)
        .expect_err("premature upgrade must be refused");
    let refusal_text = refusal.to_string();
    assert!(
        matches!(refusal, QuorixError::IllegalArgument { .. }),
        "unexpected error variant: {refusal:?}"
    );
    for expected in [
        "node-voter",
        "node-learner",
        "node-data",
        "node_version=1",
        "cluster version 2",
    ] {
        assert!(
            refusal_text.contains(expected),
            "diagnostic missing {expected}: {refusal_text}"
        );
    }
    assert_eq!(barrier.active_cluster_version(), 1);
    assert!(!barrier.feature_enabled(features::CLUSTER_VERSION_V2));

    // Upgrade the remaining v1 nodes one by one; barrier only advances on the last one.
    let upgrade_order = [
        ("node-voter", NodeRole::Voter),
        ("node-learner", NodeRole::Learner),
        ("node-data", NodeRole::Data),
    ];
    for (index, (name, _role)) in upgrade_order.iter().enumerate() {
        barrier
            .update_node_version(&node_id(name), 2)
            .expect("update node version");
        let remaining = 2usize.saturating_sub(index);
        let evaluation = barrier.evaluate_upgrade(2);
        if remaining == 0 {
            assert!(evaluation.allowed);
            assert!(evaluation.blocking_nodes.is_empty());
        } else {
            assert!(!evaluation.allowed);
            assert_eq!(evaluation.blocking_nodes.len(), remaining);
            assert!(barrier.try_upgrade_to(2).is_err());
            assert_eq!(barrier.active_cluster_version(), 1);
            assert!(!barrier.feature_enabled(features::CLUSTER_VERSION_V2));
        }
    }

    let outcome = barrier
        .try_upgrade_to(2)
        .expect("upgrade succeeds once all five nodes are at version 2");
    assert_eq!(outcome.previous_version, 1);
    assert_eq!(outcome.active_cluster_version, 2);
    assert_eq!(outcome.upgraded_node_count, 5);
    assert_eq!(barrier.active_cluster_version(), 2);
    assert_eq!(barrier.active_feature_bits(), features::V2);
    assert!(barrier.feature_enabled(features::CLUSTER_VERSION_V2));
    assert!(barrier.feature_enabled(features::UPGRADE_BARRIER));

    // Stale node join validation rejects version 1 once active_cluster_version == 2.
    let stale_err = barrier
        .validate_node_join(1)
        .expect_err("stale node join must be rejected");
    let stale_text = stale_err.to_string();
    assert!(stale_text.contains("version mismatch"));
    assert!(stale_text.contains("node_version 1"));
    assert!(stale_text.contains("active_cluster_version 2"));
    assert!(barrier.validate_node_join(2).is_ok());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stale_version_1_node_is_rejected_by_hello_after_upgrade_to_version_2() {
    let certs = generate_loopback_certificates().expect("ephemeral certs");
    let barrier = Arc::new(ClusterUpgradeBarrier::new(1));
    barrier.register_node_version(node_id("active-node"), 1, NodeRole::Voter);
    barrier.register_node_version(node_id("stale-node"), 1, NodeRole::Data);

    let active = bind_quic_node(
        "active-node",
        &certs,
        2,
        (1, 2),
        features::V2,
        NodeRole::Voter,
        &barrier,
    )
    .await;

    barrier
        .update_node_version(&node_id("active-node"), 2)
        .expect("active node upgraded");
    barrier
        .update_node_version(&node_id("stale-node"), 2)
        .expect("placeholder upgrade");
    let _ = barrier.try_upgrade_to(2).expect("activate cluster v2");
    assert_eq!(barrier.active_cluster_version(), 2);

    // The stale node attempts to rejoin with node_version = 1.
    let stale = bind_quic_node(
        "stale-node",
        &certs,
        1,
        (1, 1),
        features::BASELINE,
        NodeRole::Data,
        &barrier,
    )
    .await;
    active.transport.register_peer(
        stale.node_id.clone(),
        stale.transport.control_addr(),
        stale.transport.data_addr(),
    );
    stale.transport.register_peer(
        active.node_id.clone(),
        active.transport.control_addr(),
        active.transport.data_addr(),
    );

    // Stale -> active: server rejects the Hello immediately.
    let server_side = peer_capabilities(&stale.transport, &active.node_id)
        .await
        .expect_err("stale node Hello must be rejected by active server");
    let server_text = server_side.to_string();
    assert!(server_text.contains("version mismatch"), "{server_text}");
    assert!(server_text.contains("node_version 1"), "{server_text}");
    assert!(
        server_text.contains("active_cluster_version 2"),
        "{server_text}"
    );

    // Active -> stale: client rejects the stale Hello response as well.
    let client_side = peer_capabilities(&active.transport, &stale.node_id)
        .await
        .expect_err("active client must reject stale Hello response");
    let client_text = client_side.to_string();
    assert!(client_text.contains("version mismatch"), "{client_text}");
    assert!(client_text.contains("node_version 1"), "{client_text}");
    assert!(
        client_text.contains("active_cluster_version 2"),
        "{client_text}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn incompatible_wire_version_ranges_fail_handshake_cleanly() {
    let certs = generate_loopback_certificates().expect("ephemeral certs");
    let barrier = Arc::new(ClusterUpgradeBarrier::new(1));

    let newer = bind_quic_node(
        "wire-34",
        &certs,
        3,
        (3, 4),
        features::V2,
        NodeRole::Voter,
        &barrier,
    )
    .await;
    let older = bind_quic_node(
        "wire-12",
        &certs,
        2,
        (1, 2),
        features::V2,
        NodeRole::Voter,
        &barrier,
    )
    .await;
    newer.transport.register_peer(
        older.node_id.clone(),
        older.transport.control_addr(),
        older.transport.data_addr(),
    );
    older.transport.register_peer(
        newer.node_id.clone(),
        newer.transport.control_addr(),
        newer.transport.data_addr(),
    );

    let err = peer_capabilities(&older.transport, &newer.node_id)
        .await
        .expect_err("incompatible wire ranges must fail handshake");
    let text = err.to_string();
    assert!(text.contains("version mismatch"), "{text}");
    assert!(text.contains("wire protocol"), "{text}");
    assert!(text.contains("[1, 2]"), "{text}");
    assert!(text.contains("[3, 4]"), "{text}");
    assert!(matches!(err, QuorixError::IllegalArgument { .. }));

    let reverse_err = peer_capabilities(&newer.transport, &older.node_id)
        .await
        .expect_err("reverse incompatible handshake must also fail");
    let reverse_text = reverse_err.to_string();
    assert!(reverse_text.contains("version mismatch"), "{reverse_text}");
    assert!(reverse_text.contains("[3, 4]"), "{reverse_text}");
    assert!(reverse_text.contains("[1, 2]"), "{reverse_text}");
}

#[test]
fn deterministic_branching_uses_recorded_cluster_version_not_binary_version() {
    let gate = ClusterVersionedFeatureGate::new(2);
    assert_eq!(gate.binary_version(), 2);
    assert!(gate.is_enabled(2, 2));
    assert!(!gate.is_v2(1));
    assert!(gate.is_v2(2));

    let log_entries = [(10u64, 1u32), (11, 2), (12, 1), (13, 2)];
    let replayed: Vec<&str> = log_entries
        .iter()
        .map(|(_, recorded_cluster_version)| {
            gate.branch(
                *recorded_cluster_version,
                || "cluster-v1-transition",
                || "cluster-v2-transition",
            )
        })
        .collect();
    assert_eq!(
        replayed,
        vec![
            "cluster-v1-transition",
            "cluster-v2-transition",
            "cluster-v1-transition",
            "cluster-v2-transition"
        ]
    );

    // A v1 binary cannot execute the v2 branch even if it sees a v2-tagged entry.
    let old_binary = ClusterVersionedFeatureGate::new(1);
    assert!(!old_binary.is_v2(2));
    assert_eq!(
        old_binary.branch(2, || "legacy", || "unreachable"),
        "legacy"
    );
}

#[test]
fn automatic_mode_upgrade_barrier_advances_when_all_nodes_upgrade() {
    let barrier = ClusterUpgradeBarrier::new(1).with_mode(UpgradeMode::Automatic);
    assert_eq!(barrier.mode(), UpgradeMode::Automatic);
    barrier.register_node_version(node_id("auto-a"), 1, NodeRole::Voter);
    barrier.register_node_version(node_id("auto-b"), 2, NodeRole::Data);
    barrier.register_node_version(node_id("auto-c"), 2, NodeRole::Ingest);
    assert_eq!(barrier.active_cluster_version(), 1);
    assert!(!barrier.feature_enabled(features::UPGRADE_BARRIER));

    barrier
        .update_node_version(&node_id("auto-a"), 2)
        .expect("update auto-a");
    assert_eq!(barrier.active_cluster_version(), 2);
    assert!(barrier.feature_enabled(features::UPGRADE_BARRIER));
    assert!(barrier.feature_enabled(features::CLUSTER_VERSION_V2));

    // Manual mode never auto-advances on registration updates.
    let manual = ClusterUpgradeBarrier::new(1);
    manual.register_node_version(node_id("man-a"), 2, NodeRole::Voter);
    manual.register_node_version(node_id("man-b"), 2, NodeRole::Learner);
    assert_eq!(manual.active_cluster_version(), 1);
    assert!(manual.try_upgrade_to(2).is_ok());
    assert_eq!(manual.active_cluster_version(), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tcp_transport_negotiates_capabilities_and_rejects_stale_join() {
    let certs = generate_loopback_certificates().expect("ephemeral certs");
    let barrier = Arc::new(ClusterUpgradeBarrier::new(1));
    barrier.register_node_version(node_id("tcp-v1"), 1, NodeRole::Voter);
    barrier.register_node_version(node_id("tcp-v2"), 1, NodeRole::Ingest);

    let node_v1 = bind_tcp_node(
        "tcp-v1",
        &certs,
        1,
        (1, 1),
        features::BASELINE,
        NodeRole::Voter,
        &barrier,
    )
    .await;
    let node_v2 = bind_tcp_node(
        "tcp-v2",
        &certs,
        2,
        (1, 2),
        features::V2,
        NodeRole::Ingest,
        &barrier,
    )
    .await;
    register_tcp_mesh(&[&node_v1, &node_v2]);

    let caps = peer_capabilities(&node_v2.transport, &node_id("tcp-v1"))
        .await
        .expect("TCP+TLS peer capabilities");
    assert_eq!(caps.negotiated_wire_version, 1);
    assert_eq!(caps.feature_bits, features::BASELINE);
    assert_eq!(caps.negotiated_features, features::BASELINE);
    assert_eq!(caps.node_version, 1);
    assert_eq!(caps.node_roles, vec!["voter".to_owned()]);

    let caps_v2 = peer_capabilities(&node_v1.transport, &node_id("tcp-v2"))
        .await
        .expect("TCP+TLS reverse peer capabilities");
    assert_eq!(caps_v2.node_version, 2);
    assert_eq!(caps_v2.negotiated_wire_version, 1);
    assert_eq!(caps_v2.negotiated_features, features::BASELINE);

    barrier
        .update_node_version(&node_id("tcp-v1"), 2)
        .expect("upgrade tcp-v1");
    barrier
        .update_node_version(&node_id("tcp-v2"), 2)
        .expect("upgrade tcp-v2");
    let _ = barrier.try_upgrade_to(2).expect("activate cluster v2");

    let stale = bind_tcp_node(
        "tcp-stale",
        &certs,
        1,
        (1, 1),
        features::BASELINE,
        NodeRole::Data,
        &barrier,
    )
    .await;
    stale.transport.register_peer(
        node_id("tcp-v1"),
        node_v1.transport.control_addr(),
        node_v1.transport.data_addr(),
    );
    let err = peer_capabilities(&stale.transport, &node_id("tcp-v1"))
        .await
        .expect_err("TCP+TLS stale join must be rejected");
    let text = err.to_string();
    assert!(text.contains("version mismatch"), "{text}");
    assert!(text.contains("node_version 1"), "{text}");
    assert!(text.contains("active_cluster_version 2"), "{text}");
}
