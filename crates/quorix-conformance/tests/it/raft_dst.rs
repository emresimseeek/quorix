//! Tier-1 Raft DST conformance suite.

use std::io;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quorix_conformance::{RaftDstConfig, parse_seed_arg, run_raft_dst_seed, run_raft_dst_seeds};
use quorix_transport::{RpcOpcode, TransportFrame, TurmoilSimLink};

#[test]
fn raft_dst_1000_seeds_linearizability_and_election_safety() {
    let config = RaftDstConfig::default();
    let batch = run_raft_dst_seeds(0, 1_000, &config);
    println!(
        "1000-seed Raft DST completed ({} acknowledged proposals across {} seeds)",
        batch.total_acknowledged_proposals, batch.seed_count
    );
    assert_eq!(batch.seed_count, 1_000);
    assert_eq!(batch.election_safety_violations, 0);
    assert_eq!(batch.lost_acknowledged_writes, 0);
    assert_eq!(batch.converged_seeds, 1_000);
    assert!(batch.total_acknowledged_proposals >= 1_000);
    assert!(batch.total_torn_tail_recoveries >= 1_000);
}

#[test]
fn raft_dst_same_seed_reproduces_bit_identically() {
    assert_eq!(parse_seed_arg(["--seed", "424242"]), Some(424_242));
    assert_eq!(parse_seed_arg(["--seed=77"]), Some(77));

    let config = RaftDstConfig::default();
    let seed = parse_seed_arg(["--seed", "424242"]).expect("seed parsed");
    let first = run_raft_dst_seed(seed, &config);
    let second = run_raft_dst_seed(seed, &config);

    assert_eq!(first.state_digest, second.state_digest);
    assert_eq!(first.fault_trace, second.fault_trace);
    assert_eq!(first.fault_trace_digest, second.fault_trace_digest);
    assert_eq!(first.term_leaders, second.term_leaders);
    assert_eq!(first, second);
    assert_eq!(first.acknowledged_proposals, second.acknowledged_proposals);
    assert_eq!(first.converged_nodes, 5);
}

const TURMOIL_PORT: u16 = 9300;

#[derive(Debug, Clone, PartialEq, Eq)]
struct TurmoilDstReport {
    seed: u64,
    digest: u64,
    sent: u64,
    received: u64,
    responses: u64,
    steps: u64,
}

struct WireCollector {
    digest: u64,
    sent: u64,
    received: u64,
    responses: u64,
}

impl WireCollector {
    fn new() -> Self {
        Self {
            digest: 0xcbf2_9ce4_8422_2325,
            sent: 0,
            received: 0,
            responses: 0,
        }
    }

    fn mix_bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.digest ^= u64::from(byte);
            self.digest = self.digest.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn mix_u64(&mut self, value: u64) {
        self.mix_bytes(&value.to_le_bytes());
    }

    fn record(
        &mut self,
        event_kind: u64,
        from: u64,
        to: u64,
        seq: u64,
        opcode: RpcOpcode,
        payload: &[u8],
    ) {
        self.mix_u64(event_kind);
        self.mix_u64(from);
        self.mix_u64(to);
        self.mix_u64(seq);
        self.mix_u64(u64::from(opcode.as_u16()));
        self.mix_u64(payload.len() as u64);
        self.mix_bytes(payload);
        match event_kind {
            0 => self.sent = self.sent.saturating_add(1),
            1 => self.received = self.received.saturating_add(1),
            _ => self.responses = self.responses.saturating_add(1),
        }
    }
}

fn quorix_to_io(err: impl std::fmt::Display) -> io::Error {
    io::Error::other(err.to_string())
}

async fn run_turmoil_wire_node(
    id: u64,
    collector: Arc<Mutex<WireCollector>>,
) -> turmoil::Result<()> {
    let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), TURMOIL_PORT);
    let placeholder = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), TURMOIL_PORT);
    let link = TurmoilSimLink::bind(bind_addr, placeholder)
        .await
        .map_err(quorix_to_io)?;
    let mut peers = Vec::new();
    for peer_id in 1u64..=5 {
        if peer_id == id {
            continue;
        }
        let host = format!("node-{peer_id}");
        let addr = SocketAddr::new(turmoil::lookup(host.as_str()), TURMOIL_PORT);
        peers.push((peer_id, addr));
    }

    let mut seq = 0u64;
    let mut send_interval = Box::pin(tokio::time::sleep(Duration::from_millis(35)));
    loop {
        tokio::select! {
            received = link.recv_frame_from() => {
                let (frame, from) = received.map_err(quorix_to_io)?;
                let payload = frame.payload;
                if payload.len() >= 25 {
                    let source_id = u64::from_le_bytes(payload[1..9].try_into().expect("node id"));
                    let seq = u64::from_le_bytes(payload[9..17].try_into().expect("seq"));
                    let term = u64::from_le_bytes(payload[17..25].try_into().expect("term"));
                    let request_kind = payload[0];
                    {
                        let mut log = collector.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                        log.record(1, source_id, id, seq, frame.header.opcode, &payload);
                    }
                    if request_kind == 0 {
                        let mut response_payload = Vec::with_capacity(25);
                        response_payload.push(1);
                        response_payload.extend_from_slice(&id.to_le_bytes());
                        response_payload.extend_from_slice(&seq.to_le_bytes());
                        response_payload.extend_from_slice(&term.to_le_bytes());
                        let response = TransportFrame::new(frame.header.opcode, response_payload.clone());
                        let _ = link.send_frame_to(&response, from).await;
                        let mut log = collector.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                        log.record(2, id, source_id, seq, frame.header.opcode, &response_payload);
                    }
                }
            }
            () = &mut send_interval => {
                seq = seq.saturating_add(1);
                let term = 1 + (seq % 5);
                for (peer_id, peer_addr) in &peers {
                    let opcode = match seq % 3 {
                        0 => RpcOpcode::Raft,
                        1 => RpcOpcode::Control,
                        _ => RpcOpcode::Raft,
                    };
                    let mut payload = Vec::with_capacity(25);
                    payload.push(0);
                    payload.extend_from_slice(&id.to_le_bytes());
                    payload.extend_from_slice(&seq.to_le_bytes());
                    payload.extend_from_slice(&term.to_le_bytes());
                    let frame = TransportFrame::new(opcode, payload.clone());
                    let _ = link.send_frame_to(&frame, *peer_addr).await;
                    let mut log = collector.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                    log.record(0, id, *peer_id, seq, opcode, &payload);
                }
                send_interval.as_mut().reset(
                    tokio::time::Instant::now() + Duration::from_millis(35),
                );
            }
        }
    }
}

fn run_turmoil_wire_dst(seed: u64) -> TurmoilDstReport {
    let mut builder = turmoil::Builder::new();
    builder
        .rng_seed(seed)
        .tick_duration(Duration::from_millis(10))
        .min_message_latency(Duration::from_millis(1))
        .max_message_latency(Duration::from_millis(4));
    let mut sim = builder.build();
    let collector = Arc::new(Mutex::new(WireCollector::new()));
    for id in 1u64..=5 {
        let collector = Arc::clone(&collector);
        sim.host(format!("node-{id}"), move || {
            let collector = Arc::clone(&collector);
            async move { run_turmoil_wire_node(id, collector).await }
        });
    }

    let steps = 150u64;
    for step in 0..steps {
        if step == 25 {
            for a in [1u64, 2] {
                for b in [3u64, 4, 5] {
                    sim.partition(format!("node-{a}"), format!("node-{b}"));
                }
            }
        } else if step == 65 {
            for a in [1u64, 2] {
                for b in [3u64, 4, 5] {
                    sim.repair(format!("node-{a}"), format!("node-{b}"));
                }
            }
        } else if step == 90 {
            for b in [1u64, 2, 3, 4] {
                sim.partition_oneway("node-5", format!("node-{b}"));
            }
        } else if step == 120 {
            for b in [1u64, 2, 3, 4] {
                sim.repair_oneway("node-5", format!("node-{b}"));
            }
        }
        let _finished = sim.step().expect("turmoil step succeeds");
    }

    let log = collector
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    TurmoilDstReport {
        seed,
        digest: log.digest,
        sent: log.sent,
        received: log.received,
        responses: log.responses,
        steps,
    }
}

#[test]
fn raft_dst_turmoil_5node_consensus_wire_determinism() {
    let seed = 0x8700_5151;
    let first = run_turmoil_wire_dst(seed);
    let second = run_turmoil_wire_dst(seed);
    assert_eq!(first, second);
    assert_eq!(first.digest, second.digest);
    assert!(
        first.sent >= 100,
        "expected sustained wire traffic: {first:?}"
    );
    assert!(
        first.received > 0,
        "expected delivered wire frames: {first:?}"
    );
    assert!(first.responses > 0, "expected response frames: {first:?}");
}
