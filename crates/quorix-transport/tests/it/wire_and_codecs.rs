use std::sync::Arc;

use prost::Message as _;
use quorix_common::{BoxFuture, NodeId, QuorixError, QuorixResult};
use quorix_transport::{
    BulkWalBatch, BulkWalOp, BulkWalOpKind, ClusterStateDeltaProto, ControlRpcRequest,
    ControlRpcResponse, FLAG_CODEC_RKYV, FLAG_IS_RESPONSE, HelloRequest, HelloResponse,
    MAX_FRAME_PAYLOAD_LEN, PeerCapabilities, QuorixNetwork, RKYV_SCHEMA_VERSION, RpcOpcode,
    SearchHitBlock, SearchStreamReceiver, SegmentChunkBlock, SegmentChunkResponse,
    SegmentChunkStream, SegmentFetchRequest, TransportFrame, TransportHit, TransportSearchRequest,
    TransportSearchResponse, W3C_TRACE_TLV_LEN, W3cTraceContext, W3cTraceProto, WIRE_HEADER_LEN,
    WIRE_MAGIC_V1, WireHeader, decode_frame, decode_frame_header, decode_message,
    decode_rkyv_block, encode_frame, encode_message, encode_rkyv_block,
};

fn sample_trace() -> W3cTraceContext {
    W3cTraceContext::new([0x11; 16], [0x22; 8], 0x01)
}

fn sample_wal_batch() -> BulkWalBatch {
    BulkWalBatch {
        index: "logs-2026".to_owned(),
        shard_id: 3,
        primary_term: 7,
        seq_no_start: 100,
        operations: vec![
            BulkWalOp {
                kind: BulkWalOpKind::Index,
                doc_id: "doc-1".to_owned(),
                routing: None,
                source: br#"{"msg":"hello"}"#.to_vec(),
                seq_no: 100,
                primary_term: 7,
            },
            BulkWalOp {
                kind: BulkWalOpKind::Delete,
                doc_id: "doc-2".to_owned(),
                routing: None,
                source: Vec::new(),
                seq_no: 101,
                primary_term: 7,
            },
        ],
    }
}

fn sample_hit_block() -> SearchHitBlock {
    SearchHitBlock {
        shard_id: 3,
        total_hits: 42,
        max_score: 12.5,
        hits: vec![
            TransportHit {
                index: "logs-2026".to_owned(),
                doc_id: "doc-1".to_owned(),
                score: 12.5,
                source: br#"{"msg":"hello"}"#.to_vec(),
            },
            TransportHit {
                index: "logs-2026".to_owned(),
                doc_id: "doc-3".to_owned(),
                score: 4.25,
                source: br#"{"msg":"world"}"#.to_vec(),
            },
        ],
    }
}

fn sample_chunk_block() -> SegmentChunkBlock {
    SegmentChunkBlock {
        segment_id: "seg-0001".to_owned(),
        chunk_index: 2,
        offset: 8192,
        checksum_xxh3: 0xDEAD_BEEF_CAFE_BABE,
        payload: (0u8..=255).collect(),
    }
}

// ---------------------------------------------------------------------------
// Wire header + W3C Trace TLV
// ---------------------------------------------------------------------------

#[test]
fn wire_header_is_exactly_24_bytes_little_endian() {
    let frame = TransportFrame::new(RpcOpcode::BulkWal, vec![0xAA, 0xBB, 0xCC])
        .with_schema_version(3)
        .with_timeout_ms(0x0102_0304)
        .with_security_epoch(0x0102_0304_0506_0708);
    let encoded = encode_frame(&frame).expect("encode");
    assert_eq!(WIRE_HEADER_LEN, 24);
    assert_eq!(encoded.len(), 24 + 3);

    assert_eq!(&encoded[0..2], &WIRE_MAGIC_V1.to_le_bytes());
    assert_eq!(&encoded[2..4], &3u16.to_le_bytes());
    assert_eq!(&encoded[4..6], &RpcOpcode::BulkWal.as_u16().to_le_bytes());
    assert_eq!(&encoded[6..8], &0u16.to_le_bytes());
    assert_eq!(&encoded[8..12], &3u32.to_le_bytes());
    assert_eq!(&encoded[12..16], &0x0102_0304u32.to_le_bytes());
    assert_eq!(&encoded[16..24], &0x0102_0304_0506_0708u64.to_le_bytes());
    assert_eq!(&encoded[24..], &[0xAA, 0xBB, 0xCC]);

    let decoded = decode_frame(&encoded).expect("decode");
    assert_eq!(decoded, frame);
}

#[test]
fn wire_unsampled_frame_round_trips_with_zero_trace_bytes() {
    let payload = br#"{"query":"match_all"}"#.to_vec();
    let frame = TransportFrame::new(RpcOpcode::SearchStream, payload)
        .with_timeout_ms(500)
        .with_security_epoch(99);
    let encoded = encode_frame(&frame).expect("encode");
    assert_eq!(
        encoded.len(),
        WIRE_HEADER_LEN + frame.payload.len(),
        "unsampled frame must carry zero trace bytes"
    );
    let header = decode_frame_header(&encoded).expect("header");
    assert!(!header.has_trace_tlv());
    let decoded = decode_frame(&encoded).expect("decode");
    assert!(decoded.trace.is_none());
    assert_eq!(decoded, frame);
}

#[test]
fn wire_sampled_frame_round_trips_with_25_byte_trace_tlv() {
    let trace = sample_trace();
    let frame = TransportFrame::new(RpcOpcode::Control, vec![1, 2, 3, 4])
        .with_trace(trace)
        .with_timeout_ms(1234)
        .with_security_epoch(0xABCD);
    let encoded = encode_frame(&frame).expect("encode");
    assert_eq!(encoded.len(), 24 + W3C_TRACE_TLV_LEN + frame.payload.len());
    let flags = u16::from_le_bytes([encoded[6], encoded[7]]);
    assert_ne!(flags & quorix_transport::FLAG_HAS_TRACE_TLV, 0);
    assert_eq!(&encoded[24..40], &[0x11; 16]);
    assert_eq!(&encoded[40..48], &[0x22; 8]);
    assert_eq!(encoded[48], 0x01);
    assert_eq!(&encoded[49..], &[1, 2, 3, 4]);

    let decoded = decode_frame(&encoded).expect("decode");
    assert_eq!(decoded.trace, Some(trace));
    assert!(decoded.trace.expect("trace").is_sampled());
    assert_eq!(decoded, frame);
}

#[test]
fn wire_rejects_bad_magic_and_unsupported_version() {
    let frame = TransportFrame::new(RpcOpcode::Ping, Vec::new());
    let encoded = encode_frame(&frame).expect("encode");

    let mut bad_magic = encoded.clone();
    bad_magic[0..2].copy_from_slice(&0x1234u16.to_le_bytes());
    assert!(decode_frame_header(&bad_magic).is_err());
    assert!(decode_frame(&bad_magic).is_err());

    let mut bad_version = encoded.clone();
    bad_version[0..2].copy_from_slice(&0x5159u16.to_le_bytes());
    assert!(decode_frame_header(&bad_version).is_err());
    assert!(decode_frame(&bad_version).is_err());

    let mut unknown_opcode = encoded;
    unknown_opcode[4..6].copy_from_slice(&0xFFFFu16.to_le_bytes());
    assert!(decode_frame_header(&unknown_opcode).is_err());
}

#[test]
fn wire_rejects_oversized_and_truncated_frames() {
    let frame = TransportFrame::new(RpcOpcode::BulkWal, vec![0x5A; 16]);
    let encoded = encode_frame(&frame).expect("encode");

    // payload_len > 64 MiB
    let mut too_large = encoded.clone();
    let oversized = u32::try_from(MAX_FRAME_PAYLOAD_LEN + 1).expect("fits u32");
    too_large[8..12].copy_from_slice(&oversized.to_le_bytes());
    assert!(decode_frame_header(&too_large).is_err());
    assert!(decode_frame(&too_large).is_err());
    assert_eq!(MAX_FRAME_PAYLOAD_LEN, 64 * 1024 * 1024);

    // Oversized header rejected on encode too.
    let mut oversized_frame = TransportFrame::new(RpcOpcode::BulkWal, Vec::new());
    oversized_frame.header.payload_len = oversized;
    assert!(encode_frame(&oversized_frame).is_err());

    // Truncated header
    for cut in 0..WIRE_HEADER_LEN {
        assert!(
            decode_frame(&encoded[..cut]).is_err(),
            "header prefix of {cut} bytes must fail"
        );
    }

    // Truncated payload
    for cut in WIRE_HEADER_LEN..encoded.len() {
        assert!(
            decode_frame(&encoded[..cut]).is_err(),
            "payload prefix of {cut} bytes must fail"
        );
    }

    // Trailing bytes rejected
    let mut trailing = encoded;
    trailing.push(0xFF);
    assert!(decode_frame(&trailing).is_err());
}

#[test]
fn wire_rejects_truncated_or_malformed_trace_tlv() {
    let frame = TransportFrame::new(RpcOpcode::Control, vec![7, 8]).with_trace(sample_trace());
    let encoded = encode_frame(&frame).expect("encode");

    // Truncated TLV (only 24 of 25 TLV bytes present).
    let truncated = &encoded[..WIRE_HEADER_LEN + W3C_TRACE_TLV_LEN - 1];
    assert!(decode_frame(truncated).is_err());

    // Malformed all-zero trace/span identifiers.
    let mut zero_trace = encoded.clone();
    zero_trace[24..49].fill(0);
    assert!(decode_frame(&zero_trace).is_err());

    // Flag disagrees with trace presence on encode.
    let mut mismatched = TransportFrame::new(RpcOpcode::Control, Vec::new());
    mismatched
        .header
        .set_flag(quorix_transport::FLAG_HAS_TRACE_TLV);
    assert!(encode_frame(&mismatched).is_err());
    let mut mismatched_other = TransportFrame::new(RpcOpcode::Control, Vec::new());
    mismatched_other.trace = Some(sample_trace());
    assert!(encode_frame(&mismatched_other).is_err());

    // Header payload_len must agree with payload length.
    let mut bad_len = TransportFrame::new(RpcOpcode::Control, vec![1]);
    bad_len.header.payload_len = 2;
    assert!(encode_frame(&bad_len).is_err());
}

#[test]
fn wire_decode_never_panics_on_truncated_bitflipped_or_random_bytes() {
    let sampled = encode_frame(
        &TransportFrame::new(RpcOpcode::SearchStream, vec![9; 32]).with_trace(sample_trace()),
    )
    .expect("encode sampled");
    let unsampled =
        encode_frame(&TransportFrame::new(RpcOpcode::SegmentChunk, vec![3; 17])).expect("encode");

    for encoded in [&sampled, &unsampled] {
        for cut in 0..encoded.len() {
            assert!(decode_frame(&encoded[..cut]).is_err());
        }
        for byte_idx in 0..encoded.len() {
            for bit in 0..8u8 {
                let mut mutated = encoded.clone();
                mutated[byte_idx] ^= 1 << bit;
                let _ = decode_frame_header(&mutated);
                let _ = decode_frame(&mutated);
            }
        }
    }

    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_byte = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state & 0xFF) as u8
    };
    for len in 0..=96usize {
        for _ in 0..8 {
            let mut buf = vec![0u8; len];
            for b in &mut buf {
                *b = next_byte();
            }
            let _ = decode_frame_header(&buf);
            let _ = decode_frame(&buf);
        }
    }
}

// ---------------------------------------------------------------------------
// Protobuf control/streaming codecs
// ---------------------------------------------------------------------------

#[test]
fn proto_round_trips_hello_messages() {
    let request = HelloRequest {
        node_id: "node-a".to_owned(),
        cluster_name: "quorix-prod".to_owned(),
        version: "0.1.0".to_owned(),
        capabilities: vec!["rkyv".to_owned(), "lz4".to_owned()],
        min_wire_version: 1,
        max_wire_version: 1,
        min_schema_version: 1,
        max_schema_version: 1,
        feature_bits: 0x0F,
        node_version: 1,
        min_cluster_version: 1,
        max_cluster_version: 1,
        node_roles: vec!["voter".to_owned()],
        node_name: "node-a".to_owned(),
        cluster_uuid: "uuid-1".to_owned(),
    };
    let bytes = encode_message(&request).expect("encode hello request");
    assert_eq!(
        HelloRequest::decode(bytes.as_slice()).expect("raw decode"),
        request
    );
    let decoded: HelloRequest = decode_message(&bytes).expect("decode hello request");
    assert_eq!(decoded, request);

    let response = HelloResponse {
        node_id: "node-b".to_owned(),
        cluster_name: "quorix-prod".to_owned(),
        version: "0.1.0".to_owned(),
        capabilities: vec!["rkyv".to_owned()],
        min_wire_version: 1,
        max_wire_version: 1,
        min_schema_version: 1,
        max_schema_version: 1,
        feature_bits: 0x03,
        node_version: 1,
        min_cluster_version: 1,
        max_cluster_version: 1,
        node_roles: vec!["data".to_owned()],
        node_name: "node-b".to_owned(),
        cluster_uuid: String::new(),
    };
    let bytes = encode_message(&response).expect("encode hello response");
    let decoded: HelloResponse = decode_message(&bytes).expect("decode hello response");
    assert_eq!(decoded, response);
}

#[test]
fn proto_round_trips_control_and_cluster_delta_messages() {
    let trace = W3cTraceProto::from(sample_trace());
    assert_eq!(
        W3cTraceContext::try_from(trace.clone()).expect("trace conversion"),
        sample_trace()
    );

    let request = ControlRpcRequest {
        request_id: 77,
        rpc_method: "raft.append_entries".to_owned(),
        payload: vec![0xDE, 0xAD, 0xBE, 0xEF],
        security_epoch: 11,
        remaining_timeout_ms: 2500,
        trace: Some(trace),
    };
    let bytes = encode_message(&request).expect("encode control request");
    let decoded: ControlRpcRequest = decode_message(&bytes).expect("decode control request");
    assert_eq!(decoded, request);

    let response = ControlRpcResponse {
        request_id: 77,
        ok: false,
        payload: Vec::new(),
        error: Some("term mismatch".to_owned()),
        security_epoch: 11,
    };
    let bytes = encode_message(&response).expect("encode control response");
    let decoded: ControlRpcResponse = decode_message(&bytes).expect("decode control response");
    assert_eq!(decoded, response);

    let delta = ClusterStateDeltaProto {
        term: 9,
        version: 1234,
        metadata_delta_bytes: b"delta-bytes".to_vec(),
    };
    let bytes = encode_message(&delta).expect("encode cluster delta");
    let decoded: ClusterStateDeltaProto = decode_message(&bytes).expect("decode cluster delta");
    assert_eq!(decoded, delta);
}

#[test]
fn proto_round_trips_search_and_segment_messages() {
    let request = TransportSearchRequest {
        index: "logs-2026".to_owned(),
        shard_id: 2,
        query_bytes: b"match_all".to_vec(),
        from: 10,
        size: 50,
        security_epoch: 42,
        remaining_timeout_ms: 900,
        trace: Some(W3cTraceProto::from(sample_trace())),
    };
    let bytes = encode_message(&request).expect("encode search request");
    let decoded: TransportSearchRequest = decode_message(&bytes).expect("decode search request");
    assert_eq!(decoded, request);

    let response = TransportSearchResponse {
        index: "logs-2026".to_owned(),
        shard_id: 2,
        total_hits: 123,
        max_score: 9.75,
        hits_block: encode_rkyv_block(&sample_hit_block()).expect("encode hits"),
        took_ms: 4,
        timed_out: false,
        error: None,
    };
    let bytes = encode_message(&response).expect("encode search response");
    let decoded: TransportSearchResponse = decode_message(&bytes).expect("decode search response");
    assert_eq!(decoded, response);

    let fetch = SegmentFetchRequest {
        index: "logs-2026".to_owned(),
        shard_id: 2,
        segment_id: "seg-0001".to_owned(),
        file_name: "seg-0001.qseg".to_owned(),
        offset: 4096,
        length: 65536,
    };
    let bytes = encode_message(&fetch).expect("encode segment fetch");
    let decoded: SegmentFetchRequest = decode_message(&bytes).expect("decode segment fetch");
    assert_eq!(decoded, fetch);

    let chunk = SegmentChunkResponse {
        index: "logs-2026".to_owned(),
        shard_id: 2,
        segment_id: "seg-0001".to_owned(),
        file_name: "seg-0001.qseg".to_owned(),
        offset: 4096,
        length: 4,
        data: vec![1, 2, 3, 4],
        eof: true,
        xxh3: 0x0123_4567_89AB_CDEF,
    };
    let bytes = encode_message(&chunk).expect("encode segment chunk");
    let decoded: SegmentChunkResponse = decode_message(&bytes).expect("decode segment chunk");
    assert_eq!(decoded, chunk);
}

#[test]
fn proto_rejects_oversized_and_corrupted_payloads() {
    let oversized = vec![0u8; MAX_FRAME_PAYLOAD_LEN + 1];
    assert!(decode_message::<HelloRequest>(&oversized).is_err());

    // Length-delimited field claims 5 bytes but only 1 remains.
    let truncated_field = [0x0Au8, 0x05, b'a'];
    assert!(decode_message::<HelloRequest>(&truncated_field).is_err());

    // Invalid varint continuation run.
    let bad_varint = [0xFFu8; 11];
    assert!(decode_message::<HelloRequest>(&bad_varint).is_err());

    // Malformed W3C trace conversion rejected cleanly.
    let bad_trace = W3cTraceProto {
        trace_id: vec![1, 2, 3],
        span_id: vec![0; 8],
        trace_flags: 1,
    };
    assert!(W3cTraceContext::try_from(bad_trace).is_err());
}

// ---------------------------------------------------------------------------
// rkyv little_endian + bytecheck codecs
// ---------------------------------------------------------------------------

#[test]
fn rkyv_round_trips_all_hot_blocks() {
    let batch = sample_wal_batch();
    let encoded = encode_rkyv_block(&batch).expect("encode batch");
    assert_eq!(&encoded[0..2], &RKYV_SCHEMA_VERSION.to_le_bytes());
    assert_eq!(&encoded[2..4], &0u16.to_le_bytes());
    let decoded: BulkWalBatch = decode_rkyv_block(&encoded).expect("decode batch");
    assert_eq!(decoded, batch);

    let hits = sample_hit_block();
    let encoded = encode_rkyv_block(&hits).expect("encode hits");
    let decoded: SearchHitBlock = decode_rkyv_block(&encoded).expect("decode hits");
    assert_eq!(decoded, hits);

    let chunk = sample_chunk_block();
    let encoded = encode_rkyv_block(&chunk).expect("encode chunk");
    let decoded: SegmentChunkBlock = decode_rkyv_block(&encoded).expect("decode chunk");
    assert_eq!(decoded, chunk);
}

#[test]
fn rkyv_rejects_schema_mismatch_reserved_truncation_and_trailing_bytes() {
    let batch = sample_wal_batch();
    let encoded = encode_rkyv_block(&batch).expect("encode");

    // Schema version mismatch.
    let mut wrong_schema = encoded.clone();
    wrong_schema[0..2].copy_from_slice(&(RKYV_SCHEMA_VERSION + 1).to_le_bytes());
    assert!(decode_rkyv_block::<BulkWalBatch>(&wrong_schema).is_err());

    // Non-zero reserved header bits.
    let mut bad_reserved = encoded.clone();
    bad_reserved[2] = 1;
    assert!(decode_rkyv_block::<BulkWalBatch>(&bad_reserved).is_err());

    // Truncated header.
    for cut in 0..16 {
        assert!(decode_rkyv_block::<BulkWalBatch>(&encoded[..cut]).is_err());
    }

    // Truncated payload.
    assert!(decode_rkyv_block::<BulkWalBatch>(&encoded[..encoded.len() - 1]).is_err());

    // Trailing bytes.
    let mut trailing = encoded.clone();
    trailing.push(0);
    assert!(decode_rkyv_block::<BulkWalBatch>(&trailing).is_err());

    // Payload length header larger than actual bytes.
    let mut bad_len = encoded.clone();
    let claimed = u32::try_from(encoded.len() - 16 + 4).expect("fits u32");
    bad_len[4..8].copy_from_slice(&claimed.to_le_bytes());
    assert!(decode_rkyv_block::<BulkWalBatch>(&bad_len).is_err());

    // Schema header itself is version-pinned.
    assert_eq!(encoded[0], RKYV_SCHEMA_VERSION as u8);
}

#[test]
fn rkyv_rejects_corrupted_and_misaligned_buffers_without_panics() {
    let encoded = encode_rkyv_block(&sample_hit_block()).expect("encode");

    // Corrupt archived bytes to all ones (invalid relative pointers/lengths).
    let mut corrupted = encoded.clone();
    for b in &mut corrupted[16..] {
        *b = 0xFF;
    }
    assert!(decode_rkyv_block::<SearchHitBlock>(&corrupted).is_err());

    // Misaligned slice: valid header bytes at an odd address, payload at odd address.
    let mut shifted = vec![0u8; encoded.len() + 1];
    shifted[1..].copy_from_slice(&encoded);
    let misaligned = &shifted[1..];
    assert!(decode_rkyv_block::<SearchHitBlock>(misaligned).is_err());

    // Exhaustive single-bit flips must never panic.
    for byte_idx in 0..encoded.len() {
        for bit in 0..8u8 {
            let mut mutated = encoded.clone();
            mutated[byte_idx] ^= 1 << bit;
            let _ = decode_rkyv_block::<SearchHitBlock>(&mutated);
        }
    }

    // Deterministic pseudo-random buffers must never panic.
    let mut state = 0xD1B5_4A32_D192_ED03u64;
    let mut next_byte = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state & 0xFF) as u8
    };
    for len in 0..=64usize {
        for _ in 0..8 {
            let mut buf = vec![0u8; len];
            for b in &mut buf {
                *b = next_byte();
            }
            // Also stamp a valid header to push fuzz bytes into the rkyv validator.
            if len >= 16 {
                buf[0..2].copy_from_slice(&RKYV_SCHEMA_VERSION.to_le_bytes());
                buf[2..4].copy_from_slice(&0u16.to_le_bytes());
                let payload_len = u32::try_from(len - 16).unwrap_or(0);
                buf[4..8].copy_from_slice(&payload_len.to_le_bytes());
                buf[8..16].fill(0);
            }
            let _ = decode_rkyv_block::<BulkWalBatch>(&buf);
            let _ = decode_rkyv_block::<SearchHitBlock>(&buf);
            let _ = decode_rkyv_block::<SegmentChunkBlock>(&buf);
        }
    }
}

// ---------------------------------------------------------------------------
// dyn-compatible QuorixNetwork mock
// ---------------------------------------------------------------------------

struct MockNetwork;

impl QuorixNetwork for MockNetwork {
    fn peer_capabilities(&self, peer: NodeId) -> BoxFuture<'_, QuorixResult<PeerCapabilities>> {
        Box::pin(async move {
            Ok(PeerCapabilities {
                node_id: peer,
                cluster_name: "quorix-test".to_owned(),
                version: "0.1.0".to_owned(),
                capabilities: vec!["rkyv".to_owned(), "lz4".to_owned()],
                min_wire_version: 1,
                max_wire_version: 1,
                min_schema_version: 1,
                max_schema_version: 1,
                negotiated_wire_version: 1,
                feature_bits: 0,
                negotiated_features: 0,
                node_version: 1,
                min_cluster_version: 1,
                max_cluster_version: 1,
                node_roles: vec!["voter".to_owned()],
            })
        })
    }

    fn send_control(
        &self,
        _peer: NodeId,
        frame: TransportFrame,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            let response = TransportFrame::new(RpcOpcode::Control, frame.payload)
                .with_flags(FLAG_IS_RESPONSE)
                .with_security_epoch(frame.header.security_epoch);
            Ok(response)
        })
    }

    fn send_bulk_wal(
        &self,
        _peer: NodeId,
        batch: BulkWalBatch,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            let payload = encode_rkyv_block(&batch)?;
            Ok(TransportFrame::new(RpcOpcode::BulkWal, payload)
                .with_flags(FLAG_CODEC_RKYV | FLAG_IS_RESPONSE))
        })
    }

    fn open_search_stream(
        &self,
        _peer: NodeId,
        _req: TransportSearchRequest,
    ) -> BoxFuture<'_, QuorixResult<SearchStreamReceiver>> {
        Box::pin(async move {
            let (tx, rx) = tokio::sync::mpsc::channel(2);
            tx.send(Ok(sample_hit_block()))
                .await
                .map_err(|_| QuorixError::Internal {
                    reason: "mock search stream closed".to_owned(),
                    caused_by: None,
                })?;
            Ok(rx)
        })
    }

    fn fetch_segment_chunks(
        &self,
        _peer: NodeId,
        _req: SegmentFetchRequest,
    ) -> BoxFuture<'_, QuorixResult<SegmentChunkStream>> {
        Box::pin(async move {
            let (tx, rx) = tokio::sync::mpsc::channel(2);
            tx.send(Ok(sample_chunk_block()))
                .await
                .map_err(|_| QuorixError::Internal {
                    reason: "mock segment stream closed".to_owned(),
                    caused_by: None,
                })?;
            Ok(rx)
        })
    }
}

#[tokio::test]
async fn dyn_quorix_network_exercises_all_five_methods() {
    let network: Arc<dyn QuorixNetwork> = Arc::new(MockNetwork);
    let peer = NodeId::new("node-a").expect("node id");

    let caps = network
        .peer_capabilities(peer.clone())
        .await
        .expect("capabilities");
    assert_eq!(caps.node_id, peer);
    assert!(caps.supports("rkyv"));
    assert!(!caps.supports("unknown"));

    let request_frame =
        TransportFrame::new(RpcOpcode::Control, b"ping".to_vec()).with_security_epoch(55);
    let response_frame = network
        .send_control(peer.clone(), request_frame.clone())
        .await
        .expect("control response");
    assert_eq!(response_frame.header.opcode, RpcOpcode::Control);
    assert!(response_frame.header.has_flag(FLAG_IS_RESPONSE));
    assert_eq!(response_frame.header.security_epoch, 55);
    assert_eq!(response_frame.payload, b"ping");

    let batch = sample_wal_batch();
    let wal_frame = network
        .send_bulk_wal(peer.clone(), batch.clone())
        .await
        .expect("wal response");
    assert_eq!(wal_frame.header.opcode, RpcOpcode::BulkWal);
    assert!(wal_frame.header.has_flag(FLAG_CODEC_RKYV));
    let decoded_batch: BulkWalBatch =
        decode_rkyv_block(&wal_frame.payload).expect("decode wal payload");
    assert_eq!(decoded_batch, batch);

    let search_req = TransportSearchRequest {
        index: "logs-2026".to_owned(),
        shard_id: 3,
        query_bytes: b"*".to_vec(),
        from: 0,
        size: 10,
        security_epoch: 55,
        remaining_timeout_ms: 1000,
        trace: None,
    };
    let mut search_rx = network
        .open_search_stream(peer.clone(), search_req)
        .await
        .expect("search stream");
    let block = search_rx
        .recv()
        .await
        .expect("search chunk present")
        .expect("search chunk ok");
    assert_eq!(block, sample_hit_block());

    let fetch_req = SegmentFetchRequest {
        index: "logs-2026".to_owned(),
        shard_id: 3,
        segment_id: "seg-0001".to_owned(),
        file_name: "seg-0001.qseg".to_owned(),
        offset: 0,
        length: 256,
    };
    let mut chunk_rx = network
        .fetch_segment_chunks(peer, fetch_req)
        .await
        .expect("segment chunks");
    let chunk = chunk_rx
        .recv()
        .await
        .expect("segment chunk present")
        .expect("segment chunk ok");
    assert_eq!(chunk, sample_chunk_block());
}

#[test]
fn wire_header_struct_exposes_expected_helpers() {
    let mut header = WireHeader::new(RpcOpcode::Hello, 42);
    assert_eq!(header.magic_ver, WIRE_MAGIC_V1);
    assert_eq!(header.schema_ver, quorix_transport::WIRE_SCHEMA_VERSION);
    assert!(!header.has_trace_tlv());
    header.set_flag(quorix_transport::FLAG_HAS_TRACE_TLV);
    assert!(header.has_trace_tlv());
    assert_eq!(header.to_bytes().len(), WIRE_HEADER_LEN);
}
