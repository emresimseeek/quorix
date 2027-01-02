//! Streaming index-chunk OpenRaft snapshot encoding, decoding, and incremental XXH3
//! verification.
//!
//! Snapshots are encoded as a sequence of self-framing Protobuf chunks:
//!
//! ```text
//! [magic: 4B = b"QSC1"][frame_len: 4B LE][SnapshotChunkFrame protobuf: frame_len B]
//! ```
//!
//! The stream layout is strictly:
//! 1. One [`SnapshotHeaderChunk`] (snapshot metadata, `effective_membership`, non-index cluster
//!    state maps, `total_indices`, and `total_chunks`).
//! 2. Zero or more [`SnapshotIndexChunk`] frames (at most [`DEFAULT_INDICES_PER_CHUNK`] indices
//!    and bounded to `max_chunk_bytes` each, each carrying its own `chunk_xxh3_64` checksum).
//! 3. One [`SnapshotTrailerChunk`] carrying the total chunk count, total index count, and the
//!    final incremental `stream_xxh3_64` digest computed across the header and every index chunk.

use std::collections::BTreeMap;
use std::io;

use openraft::type_config::alias::{LogIdOf, StoredMembershipOf};
use prost::Message;
use quorix_common::{
    AliasDefinition, ComponentTemplate, DataStreamMetadata, IndexMetadata, IndexTemplate,
    IndexUuid, IngestPipelineMetadata, LegacyIndexTemplate,
};
use xxhash_rust::xxh3::Xxh3;

use crate::state_codec::SerializableClusterState;
use crate::types::QuorixRaftTypeConfig;

type QLogId = LogIdOf<QuorixRaftTypeConfig>;
type QMembership = StoredMembershipOf<QuorixRaftTypeConfig>;

/// Frame magic bytes identifying a streaming index-chunk snapshot (`QSC1`).
pub const CHUNK_STREAM_MAGIC: [u8; 4] = *b"QSC1";

/// Magic of the frames once the state has a placement version. The content is the same; 1.0.0
/// cannot open it, so a node put back to 1.0.0 stops instead of computing other states.
pub const PLACED_STREAM_MAGIC: [u8; 4] = *b"QSC2";

fn is_stream_magic(bytes: &[u8]) -> bool {
    bytes.starts_with(&CHUNK_STREAM_MAGIC) || bytes.starts_with(&PLACED_STREAM_MAGIC)
}
/// Length of the per-frame binary prefix (`magic: 4B` + `frame_len: 4B LE`).
pub const CHUNK_FRAME_HEADER_LEN: usize = 8;
/// Default maximum number of index metadata records packed into a single [`SnapshotIndexChunk`].
pub const DEFAULT_INDICES_PER_CHUNK: usize = 256;
/// Default upper bound (in bytes) for batching multiple indices into one snapshot chunk
/// (2 MiB, keeping small states byte-for-byte identical to 1.3.0).
pub const DEFAULT_MAX_CHUNK_BYTES: usize = 2 * 1024 * 1024;
/// Hard ceiling for a single snapshot chunk payload (32 MiB). Half of Raft `MAX_RPC_BYTES`
/// (64 MiB) and transport `MAX_FRAME_PAYLOAD_LEN` (64 MiB), giving 16x room above the 2 MiB
/// multi-index batch target while leaving headroom for framing overhead. Raft ships snapshots in
/// 1 MiB wire pieces up to `MAX_SNAPSHOT_BYTES` (1 GiB).
pub const HARD_MAX_CHUNK_BYTES: usize = 32 * 1024 * 1024;
/// Headroom allowed above the chunk payload limit for protobuf tags, field headers, and the
/// 8-byte `QSC*` frame prefix.
pub const CHUNK_FRAME_OVERHEAD_BYTES: usize = 128 * 1024;
/// Maximum encoded byte length of any single snapshot frame (`Header`, single `Index`, or
/// `Trailer`), enforced identically on the writing and reading sides.
pub const MAX_SINGLE_FRAME_BYTES: usize = HARD_MAX_CHUNK_BYTES + CHUNK_FRAME_OVERHEAD_BYTES;

fn header_frame_len(header: &SnapshotHeaderChunk) -> usize {
    let inner_len = header.encoded_len();
    // Field 1 (`kind` = 1..=3) encodes as 2 bytes; field 2 (`payload`) is tag + varint len + body.
    CHUNK_FRAME_HEADER_LEN + 2 + 1 + prost::length_delimiter_len(inner_len) + inner_len
}

fn index_frame_len(chunk: &SnapshotIndexChunk) -> usize {
    let inner_len = chunk.encoded_len();
    CHUNK_FRAME_HEADER_LEN + 2 + 1 + prost::length_delimiter_len(inner_len) + inner_len
}

fn chunk_frame_len(chunk: &SnapshotChunk) -> usize {
    match chunk {
        SnapshotChunk::Header(h) => header_frame_len(h),
        SnapshotChunk::Index(i) => index_frame_len(i),
        SnapshotChunk::Trailer(t) => {
            let inner_len = t.encoded_len();
            CHUNK_FRAME_HEADER_LEN + 2 + 1 + prost::length_delimiter_len(inner_len) + inner_len
        }
    }
}

/// Configuration governing streaming chunk sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotStreamConfig {
    /// Maximum number of index metadata records per [`SnapshotIndexChunk`].
    pub indices_per_chunk: usize,
    /// Maximum encoded byte size per chunk frame (must be `<= HARD_MAX_CHUNK_BYTES`).
    pub max_chunk_bytes: usize,
}

impl Default for SnapshotStreamConfig {
    fn default() -> Self {
        Self {
            indices_per_chunk: DEFAULT_INDICES_PER_CHUNK,
            max_chunk_bytes: DEFAULT_MAX_CHUNK_BYTES,
        }
    }
}

impl SnapshotStreamConfig {
    /// Validates chunk limits and returns an error if misconfigured.
    pub fn validate(&self) -> io::Result<()> {
        if self.indices_per_chunk == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "snapshot indices_per_chunk must be >= 1",
            ));
        }
        if self.max_chunk_bytes == 0 || self.max_chunk_bytes > HARD_MAX_CHUNK_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "snapshot max_chunk_bytes ({}) must be in 1..={HARD_MAX_CHUNK_BYTES}",
                    self.max_chunk_bytes
                ),
            ));
        }
        Ok(())
    }
}

/// Wire envelope wrapping one of the three streaming snapshot chunk types.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct SnapshotChunkFrameProto {
    /// Chunk discriminator (`1 = Header`, `2 = Index`, `3 = Trailer`).
    #[prost(uint32, tag = "1")]
    pub kind: u32,
    /// Encoded Protobuf payload for the inner chunk message.
    #[prost(bytes = "vec", tag = "2")]
    pub payload: Vec<u8>,
}

/// Initial metadata chunk emitted at the beginning of a streaming snapshot.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct SnapshotHeaderChunk {
    /// Logical snapshot identifier.
    #[prost(string, tag = "1")]
    pub snapshot_id: String,
    /// JSON-encoded `Option<LogIdOf<QuorixRaftTypeConfig>>`.
    #[prost(bytes = "vec", tag = "2")]
    pub last_log_id: Vec<u8>,
    /// JSON-encoded `StoredMembershipOf<QuorixRaftTypeConfig>`.
    #[prost(bytes = "vec", tag = "3")]
    pub effective_membership: Vec<u8>,
    /// Total number of indices expected across all [`SnapshotIndexChunk`] frames.
    #[prost(uint64, tag = "4")]
    pub total_indices: u64,
    /// Total number of [`SnapshotIndexChunk`] frames expected before the trailer.
    #[prost(uint64, tag = "5")]
    pub total_chunks: u64,
    /// State-machine command version counter.
    #[prost(uint64, tag = "6")]
    pub sm_version: u64,
    /// JSON-encoded state-machine `BTreeMap<String, Vec<u8>>` KV entries.
    #[prost(bytes = "vec", tag = "7")]
    pub kv_data: Vec<u8>,
    /// Whether cluster metadata fields (`cluster_*`, templates, aliases, etc.) are populated.
    #[prost(bool, tag = "8")]
    pub has_cluster_state: bool,
    /// Cluster UUID (16 raw bytes).
    #[prost(bytes = "vec", tag = "9")]
    pub cluster_uuid: Vec<u8>,
    /// Human-readable cluster name.
    #[prost(string, tag = "10")]
    pub cluster_name: String,
    /// Monotonic cluster state version.
    #[prost(uint64, tag = "11")]
    pub state_version: u64,
    /// Rolling-upgrade cluster protocol version.
    #[prost(uint32, tag = "12")]
    pub cluster_version: u32,
    /// Monotonic security epoch.
    #[prost(uint64, tag = "13")]
    pub security_epoch: u64,
    /// JSON-encoded component templates map.
    #[prost(bytes = "vec", tag = "14")]
    pub component_templates: Vec<u8>,
    /// JSON-encoded composable index templates map.
    #[prost(bytes = "vec", tag = "15")]
    pub index_templates: Vec<u8>,
    /// JSON-encoded legacy index templates map.
    #[prost(bytes = "vec", tag = "16")]
    pub legacy_templates: Vec<u8>,
    /// JSON-encoded aliases map.
    #[prost(bytes = "vec", tag = "17")]
    pub aliases: Vec<u8>,
    /// JSON-encoded data streams map.
    #[prost(bytes = "vec", tag = "18")]
    pub data_streams: Vec<u8>,
    /// JSON-encoded ingest pipelines map.
    #[prost(bytes = "vec", tag = "19")]
    pub ingest_pipelines: Vec<u8>,
    /// JSON-encoded opaque durable configuration documents map (absent in older snapshots).
    #[prost(bytes = "vec", tag = "20")]
    pub custom: Vec<u8>,
    /// JSON-encoded cluster nodes (absent in older snapshots).
    #[prost(bytes = "vec", tag = "21")]
    pub nodes: Vec<u8>,
    /// JSON-encoded data node order (absent in older snapshots).
    #[prost(bytes = "vec", tag = "22")]
    pub data_order: Vec<u8>,
    /// How copies are placed (absent in snapshots of 1.0.0).
    #[prost(uint32, tag = "23")]
    pub placement_version: u32,
}

/// Bounded batch of serialized [`IndexMetadata`] records in a streaming snapshot.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct SnapshotIndexChunk {
    /// Zero-based sequential chunk index.
    #[prost(uint64, tag = "1")]
    pub chunk_index: u64,
    /// Serialized [`IndexMetadata`] JSON payloads (bounded by `indices_per_chunk`).
    #[prost(bytes = "vec", repeated, tag = "2")]
    pub indices: Vec<Vec<u8>>,
    /// Per-chunk 64-bit XXH3 checksum over `chunk_index` and length-prefixed `indices`.
    #[prost(fixed64, tag = "3")]
    pub chunk_xxh3_64: u64,
}

/// Final trailer chunk closing a streaming snapshot and authenticating the entire stream.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct SnapshotTrailerChunk {
    /// Total number of [`SnapshotIndexChunk`] frames transmitted.
    #[prost(uint64, tag = "1")]
    pub total_chunks: u64,
    /// Total number of index metadata records transmitted.
    #[prost(uint64, tag = "2")]
    pub total_indices: u64,
    /// Final incremental 64-bit XXH3 checksum over the header and all index chunks.
    #[prost(fixed64, tag = "3")]
    pub stream_xxh3_64: u64,
}

/// Typed representation of a decoded snapshot chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotChunk {
    /// Initial header chunk.
    Header(Box<SnapshotHeaderChunk>),
    /// Middle index-batch chunk.
    Index(SnapshotIndexChunk),
    /// Final authenticating trailer chunk.
    Trailer(SnapshotTrailerChunk),
}

impl SnapshotChunk {
    /// Encodes this chunk as a Protobuf [`SnapshotChunkFrameProto`] byte vector.
    #[must_use]
    pub fn encode_proto(&self) -> Vec<u8> {
        let frame = match self {
            Self::Header(h) => SnapshotChunkFrameProto {
                kind: 1,
                payload: h.encode_to_vec(),
            },
            Self::Index(i) => SnapshotChunkFrameProto {
                kind: 2,
                payload: i.encode_to_vec(),
            },
            Self::Trailer(t) => SnapshotChunkFrameProto {
                kind: 3,
                payload: t.encode_to_vec(),
            },
        };
        frame.encode_to_vec()
    }

    /// Encodes this chunk inside a length-prefixed `QSC1` wire frame.
    pub fn encode_frame(&self) -> io::Result<Vec<u8>> {
        self.encode_frame_as(CHUNK_STREAM_MAGIC)
    }

    fn encode_frame_as(&self, magic: [u8; 4]) -> io::Result<Vec<u8>> {
        let payload = self.encode_proto();
        let frame_len = CHUNK_FRAME_HEADER_LEN
            .checked_add(payload.len())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "snapshot chunk frame length overflow",
                )
            })?;
        if frame_len > MAX_SINGLE_FRAME_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "snapshot chunk frame ({frame_len}B) exceeds limit ({MAX_SINGLE_FRAME_BYTES}B)"
                ),
            ));
        }
        let len = u32::try_from(payload.len()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("snapshot chunk frame too large: {} bytes", payload.len()),
            )
        })?;
        let mut frame = Vec::with_capacity(frame_len);
        frame.extend_from_slice(&magic);
        frame.extend_from_slice(&len.to_le_bytes());
        frame.extend_from_slice(&payload);
        Ok(frame)
    }

    /// Decodes a [`SnapshotChunk`] from raw [`SnapshotChunkFrameProto`] bytes.
    pub fn decode_proto(bytes: &[u8]) -> io::Result<Self> {
        let frame = SnapshotChunkFrameProto::decode(bytes).map_err(|err| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid SnapshotChunkFrame protobuf: {err}"),
            )
        })?;
        match frame.kind {
            1 => Ok(Self::Header(Box::new(
                SnapshotHeaderChunk::decode(frame.payload.as_slice()).map_err(|err| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid SnapshotHeaderChunk protobuf: {err}"),
                    )
                })?,
            ))),
            2 => Ok(Self::Index(
                SnapshotIndexChunk::decode(frame.payload.as_slice()).map_err(|err| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid SnapshotIndexChunk protobuf: {err}"),
                    )
                })?,
            )),
            3 => Ok(Self::Trailer(
                SnapshotTrailerChunk::decode(frame.payload.as_slice()).map_err(|err| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid SnapshotTrailerChunk protobuf: {err}"),
                    )
                })?,
            )),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown snapshot chunk kind: {other}"),
            )),
        }
    }
}

/// Statistics captured while sending or receiving a streaming snapshot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SnapshotStreamStats {
    /// Total number of indices carried in the stream.
    pub total_indices: u64,
    /// Total number of [`SnapshotIndexChunk`] frames carried in the stream.
    pub total_chunks: u64,
    /// Total wire bytes across all framed chunks (header + index chunks + trailer).
    pub total_wire_bytes: u64,
    /// Largest single framed chunk size in bytes.
    pub max_chunk_bytes_seen: usize,
    /// Peak transient chunk buffer size in bytes held during streaming.
    pub peak_buffer_bytes: usize,
    /// Final incremental 64-bit XXH3 digest authenticating the stream.
    pub stream_xxh3_64: u64,
}

/// Snapshot payload reconstructed from a verified streaming chunk sequence.
#[derive(Debug, Clone)]
pub struct DecodedSnapshot {
    /// Logical snapshot identifier.
    pub snapshot_id: String,
    /// Last applied Raft log ID captured by this snapshot.
    pub last_applied_log: Option<QLogId>,
    /// Effective Raft membership captured by this snapshot.
    pub last_membership: QMembership,
    /// Applied KV state-machine entries.
    pub data: BTreeMap<String, Vec<u8>>,
    /// State-machine version counter.
    pub version: u64,
    /// Reconstructed [`SerializableClusterState`], if present.
    pub cluster_state: Option<SerializableClusterState>,
}

fn compute_index_chunk_xxh3(chunk_index: u64, indices: &[Vec<u8>]) -> u64 {
    let mut hasher = Xxh3::new();
    hasher.update(&chunk_index.to_le_bytes());
    let count = indices.len() as u64;
    hasher.update(&count.to_le_bytes());
    for entry in indices {
        let len = entry.len() as u64;
        hasher.update(&len.to_le_bytes());
        hasher.update(entry);
    }
    hasher.digest()
}

fn hash_header_into(hasher: &mut Xxh3, header: &SnapshotHeaderChunk) {
    hasher.update(b"HDR\0");
    let encoded = header.encode_to_vec();
    hasher.update(&(encoded.len() as u64).to_le_bytes());
    hasher.update(&encoded);
}

fn hash_index_chunk_into(hasher: &mut Xxh3, chunk: &SnapshotIndexChunk) {
    hasher.update(b"IDX\0");
    hasher.update(&chunk.chunk_index.to_le_bytes());
    hasher.update(&(chunk.indices.len() as u64).to_le_bytes());
    for entry in &chunk.indices {
        hasher.update(&(entry.len() as u64).to_le_bytes());
        hasher.update(entry);
    }
    hasher.update(&chunk.chunk_xxh3_64.to_le_bytes());
}

fn encode_json<T: serde::Serialize + ?Sized>(label: &str, value: &T) -> io::Result<Vec<u8>> {
    serde_json::to_vec(value).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("failed to encode {label}: {err}"),
        )
    })
}

fn decode_json<T: serde::de::DeserializeOwned>(label: &str, bytes: &[u8]) -> io::Result<T> {
    serde_json::from_slice(bytes).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid {label} JSON in snapshot chunk: {err}"),
        )
    })
}

/// Returns `true` when `bytes` begins with the `QSC1` streaming chunk frame magic.
#[must_use]
pub fn is_chunked_snapshot(bytes: &[u8]) -> bool {
    is_stream_magic(bytes)
}

/// Streaming sender that partitions snapshot indices into bounded [`SnapshotIndexChunk`] frames
/// while computing an incremental XXH3 stream checksum.
pub struct SnapshotChunkSender {
    config: SnapshotStreamConfig,
    header: Option<SnapshotHeaderChunk>,
    pending_indices: Vec<IndexMetadata>,
    cursor: usize,
    next_chunk_index: u64,
    total_indices: u64,
    magic: [u8; 4],
    hasher: Xxh3,
    trailer_emitted: bool,
    stats: SnapshotStreamStats,
}

impl SnapshotChunkSender {
    /// Constructs a new streaming sender from snapshot parts.
    pub fn from_parts(
        snapshot_id: String,
        last_applied_log: Option<QLogId>,
        last_membership: &QMembership,
        data: &BTreeMap<String, Vec<u8>>,
        version: u64,
        cluster_state: Option<&SerializableClusterState>,
        config: SnapshotStreamConfig,
    ) -> io::Result<Self> {
        config.validate()?;

        let (
            has_cluster_state,
            cluster_uuid,
            cluster_name,
            state_version,
            cluster_version,
            security_epoch,
            component_templates,
            index_templates,
            legacy_templates,
            aliases,
            data_streams,
            ingest_pipelines,
            custom,
            pending_indices,
        ) = if let Some(cs) = cluster_state {
            (
                true,
                cs.cluster_uuid.as_bytes().to_vec(),
                cs.cluster_name.clone(),
                cs.state_version,
                cs.cluster_version,
                cs.security_epoch,
                encode_json("component_templates", &cs.component_templates)?,
                encode_json("index_templates", &cs.index_templates)?,
                encode_json("legacy_templates", &cs.legacy_templates)?,
                encode_json("aliases", &cs.aliases)?,
                encode_json("data_streams", &cs.data_streams)?,
                encode_json("ingest_pipelines", &cs.ingest_pipelines)?,
                encode_json("custom", &cs.custom)?,
                cs.indices.clone(),
            )
        } else {
            (
                false,
                Vec::new(),
                String::new(),
                0,
                0,
                0,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };

        let (nodes, data_order) = if let Some(cs) = cluster_state {
            (
                encode_json("nodes", &cs.nodes)?,
                encode_json("data_order", &cs.data_order)?,
            )
        } else {
            (Vec::new(), Vec::new())
        };

        let total_indices = pending_indices.len() as u64;
        let header = SnapshotHeaderChunk {
            snapshot_id,
            last_log_id: encode_json("last_log_id", &last_applied_log)?,
            effective_membership: encode_json("effective_membership", last_membership)?,
            total_indices,
            // Actual chunk count is finalized in the trailer (chunks may split early by byte cap).
            total_chunks: total_indices.div_ceil(config.indices_per_chunk as u64),
            sm_version: version,
            kv_data: encode_json("kv_data", data)?,
            has_cluster_state,
            cluster_uuid,
            cluster_name,
            state_version,
            cluster_version,
            security_epoch,
            component_templates,
            index_templates,
            legacy_templates,
            aliases,
            data_streams,
            ingest_pipelines,
            custom,
            nodes,
            data_order,
            placement_version: cluster_state.map_or(0, |cs| cs.placement_version),
        };

        Ok(Self {
            config,
            header: Some(header),
            pending_indices,
            cursor: 0,
            next_chunk_index: 0,
            total_indices,
            hasher: Xxh3::new(),
            magic: if cluster_state.is_some_and(|cs| cs.placement_version > 0) {
                PLACED_STREAM_MAGIC
            } else {
                CHUNK_STREAM_MAGIC
            },
            trailer_emitted: false,
            stats: SnapshotStreamStats {
                total_indices,
                ..SnapshotStreamStats::default()
            },
        })
    }

    /// Produces the next [`SnapshotChunk`] in order (`Header`, `Index`*, `Trailer`).
    pub fn next_chunk(&mut self) -> io::Result<Option<SnapshotChunk>> {
        if let Some(header) = self.header.take() {
            let chunk = SnapshotChunk::Header(Box::new(header));
            let frame_len = chunk_frame_len(&chunk);
            if frame_len > MAX_SINGLE_FRAME_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "snapshot header frame ({frame_len}B) exceeds limit ({MAX_SINGLE_FRAME_BYTES}B)"
                    ),
                ));
            }
            if let SnapshotChunk::Header(ref h) = chunk {
                hash_header_into(&mut self.hasher, h);
            }
            return Ok(Some(chunk));
        }

        if self.cursor < self.pending_indices.len() {
            let chunk_index = self.next_chunk_index;
            let mut entries = Vec::with_capacity(
                self.config
                    .indices_per_chunk
                    .min(self.pending_indices.len()),
            );
            // Reserve headroom for frame header, protobuf tags, and checksum.
            let mut approx_bytes = 64usize;

            while self.cursor < self.pending_indices.len()
                && entries.len() < self.config.indices_per_chunk
            {
                let encoded_index =
                    encode_json("index_metadata", &self.pending_indices[self.cursor])?;
                let added = encoded_index.len() + 8;
                if !entries.is_empty() && approx_bytes + added > self.config.max_chunk_bytes {
                    break;
                }
                if entries.is_empty() {
                    let probe = SnapshotChunk::Index(SnapshotIndexChunk {
                        chunk_index,
                        indices: vec![encoded_index],
                        chunk_xxh3_64: 0,
                    });
                    let single_frame_len = chunk_frame_len(&probe);
                    if single_frame_len > MAX_SINGLE_FRAME_BYTES {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "single index metadata frame ({single_frame_len}B) exceeds limit ({MAX_SINGLE_FRAME_BYTES}B)"
                            ),
                        ));
                    }
                    let SnapshotChunk::Index(mut single) = probe else {
                        unreachable!()
                    };
                    entries.push(single.indices.pop().expect("single index entry"));
                    approx_bytes += added;
                    self.cursor += 1;
                    continue;
                }
                approx_bytes += added;
                entries.push(encoded_index);
                self.cursor += 1;
            }

            let chunk_xxh3_64 = compute_index_chunk_xxh3(chunk_index, &entries);
            let chunk = SnapshotIndexChunk {
                chunk_index,
                indices: entries,
                chunk_xxh3_64,
            };
            hash_index_chunk_into(&mut self.hasher, &chunk);
            self.next_chunk_index += 1;
            self.stats.total_chunks = self.next_chunk_index;
            return Ok(Some(SnapshotChunk::Index(chunk)));
        }

        if !self.trailer_emitted {
            self.trailer_emitted = true;
            let stream_xxh3_64 = self.hasher.digest();
            self.stats.stream_xxh3_64 = stream_xxh3_64;
            let trailer = SnapshotTrailerChunk {
                total_chunks: self.next_chunk_index,
                total_indices: self.total_indices,
                stream_xxh3_64,
            };
            return Ok(Some(SnapshotChunk::Trailer(trailer)));
        }

        Ok(None)
    }

    /// Encodes the entire snapshot into a framed `QSC1` byte stream and returns stream statistics.
    pub fn encode_all_framed(&mut self) -> io::Result<(Vec<u8>, SnapshotStreamStats)> {
        let mut out = Vec::new();
        while let Some(chunk) = self.next_chunk()? {
            let frame = chunk.encode_frame_as(self.magic)?;
            let frame_len = frame.len();
            self.stats.max_chunk_bytes_seen = self.stats.max_chunk_bytes_seen.max(frame_len);
            self.stats.peak_buffer_bytes = self.stats.peak_buffer_bytes.max(frame_len);
            self.stats.total_wire_bytes += frame_len as u64;
            out.extend_from_slice(&frame);
        }
        Ok((out, self.stats))
    }

    /// Returns the statistics accumulated so far.
    #[must_use]
    pub const fn stats(&self) -> SnapshotStreamStats {
        self.stats
    }
}

/// Streaming receiver that validates chunk order, bounded chunk sizes, per-chunk XXH3 checksums,
/// and the final incremental stream XXH3 digest before returning a [`DecodedSnapshot`].
pub struct SnapshotChunkReceiver {
    config: SnapshotStreamConfig,
    header: Option<SnapshotHeaderChunk>,
    indices: Vec<IndexMetadata>,
    expected_chunk_index: u64,
    received_indices: u64,
    hasher: Xxh3,
    finished: bool,
    stats: SnapshotStreamStats,
}

impl SnapshotChunkReceiver {
    /// Creates a new [`SnapshotChunkReceiver`] enforcing `config`.
    pub fn new(config: SnapshotStreamConfig) -> io::Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            header: None,
            indices: Vec::new(),
            expected_chunk_index: 0,
            received_indices: 0,
            hasher: Xxh3::new(),
            finished: false,
            stats: SnapshotStreamStats::default(),
        })
    }

    /// Feeds one length-prefixed `QSC1` frame (excluding nothing) into the receiver.
    pub fn push_frame(&mut self, frame_bytes: &[u8]) -> io::Result<()> {
        if frame_bytes.len() < CHUNK_FRAME_HEADER_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "truncated snapshot chunk frame: {} bytes",
                    frame_bytes.len()
                ),
            ));
        }
        if !is_stream_magic(frame_bytes) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "snapshot chunk frame magic mismatch (expected QSC1)",
            ));
        }
        if frame_bytes.len() > MAX_SINGLE_FRAME_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "snapshot chunk frame ({}B) exceeds limit ({MAX_SINGLE_FRAME_BYTES}B)",
                    frame_bytes.len()
                ),
            ));
        }
        let payload_len = u32::from_le_bytes([
            frame_bytes[4],
            frame_bytes[5],
            frame_bytes[6],
            frame_bytes[7],
        ]) as usize;
        let expected_len = CHUNK_FRAME_HEADER_LEN + payload_len;
        if frame_bytes.len() != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "snapshot chunk frame length mismatch: expected {expected_len}, got {}",
                    frame_bytes.len()
                ),
            ));
        }
        self.stats.max_chunk_bytes_seen = self.stats.max_chunk_bytes_seen.max(frame_bytes.len());
        self.stats.peak_buffer_bytes = self.stats.peak_buffer_bytes.max(frame_bytes.len());
        self.stats.total_wire_bytes += frame_bytes.len() as u64;

        let chunk = SnapshotChunk::decode_proto(&frame_bytes[CHUNK_FRAME_HEADER_LEN..])?;
        self.push_chunk(chunk)
    }

    /// Validates and ingests a decoded [`SnapshotChunk`].
    pub fn push_chunk(&mut self, chunk: SnapshotChunk) -> io::Result<()> {
        if self.finished {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected snapshot chunk received after trailer",
            ));
        }

        match chunk {
            SnapshotChunk::Header(header) => {
                if self.header.is_some() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "duplicate SnapshotHeaderChunk in snapshot stream",
                    ));
                }
                let frame_len = header_frame_len(&header);
                if frame_len > MAX_SINGLE_FRAME_BYTES {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "snapshot header frame ({frame_len}B) exceeds limit ({MAX_SINGLE_FRAME_BYTES}B)"
                        ),
                    ));
                }
                // Never preallocate from header.total_indices before verifying the trailer.
                hash_header_into(&mut self.hasher, &header);
                self.header = Some(*header);
                Ok(())
            }
            SnapshotChunk::Index(idx_chunk) => {
                if self.header.is_none() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "SnapshotIndexChunk received before SnapshotHeaderChunk",
                    ));
                }
                if idx_chunk.chunk_index != self.expected_chunk_index {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "out-of-order snapshot index chunk: expected {}, got {}",
                            self.expected_chunk_index, idx_chunk.chunk_index
                        ),
                    ));
                }
                if idx_chunk.indices.len() > self.config.indices_per_chunk {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "snapshot index chunk exceeds max indices per chunk ({} > {})",
                            idx_chunk.indices.len(),
                            self.config.indices_per_chunk
                        ),
                    ));
                }
                let frame_len = index_frame_len(&idx_chunk);
                let max_index_frame_len = if idx_chunk.indices.len() > 1 {
                    self.config
                        .max_chunk_bytes
                        .saturating_add(CHUNK_FRAME_OVERHEAD_BYTES)
                } else {
                    MAX_SINGLE_FRAME_BYTES
                };
                if frame_len > max_index_frame_len {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "snapshot index chunk frame ({frame_len}B) exceeds limit ({max_index_frame_len}B)"
                        ),
                    ));
                }
                let actual_checksum =
                    compute_index_chunk_xxh3(idx_chunk.chunk_index, &idx_chunk.indices);
                if actual_checksum != idx_chunk.chunk_xxh3_64 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "corrupted snapshot index chunk {}: XXH3 mismatch (expected {:#018x}, got {:#018x})",
                            idx_chunk.chunk_index, idx_chunk.chunk_xxh3_64, actual_checksum
                        ),
                    ));
                }

                hash_index_chunk_into(&mut self.hasher, &idx_chunk);
                for raw in &idx_chunk.indices {
                    let meta: IndexMetadata = decode_json("index_metadata", raw)?;
                    self.indices.push(meta);
                }
                self.received_indices += idx_chunk.indices.len() as u64;
                self.expected_chunk_index += 1;
                self.stats.total_chunks = self.expected_chunk_index;
                self.stats.total_indices = self.received_indices;
                Ok(())
            }
            SnapshotChunk::Trailer(trailer) => {
                if self.header.is_none() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "SnapshotTrailerChunk received before SnapshotHeaderChunk",
                    ));
                }
                if trailer.total_chunks != self.expected_chunk_index {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "snapshot trailer chunk count mismatch: expected {}, got {}",
                            self.expected_chunk_index, trailer.total_chunks
                        ),
                    ));
                }
                if trailer.total_indices != self.received_indices {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "snapshot trailer index count mismatch: expected {}, got {}",
                            self.received_indices, trailer.total_indices
                        ),
                    ));
                }
                let actual_stream_xxh3 = self.hasher.digest();
                if actual_stream_xxh3 != trailer.stream_xxh3_64 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "corrupted snapshot stream trailer: XXH3 mismatch (expected {:#018x}, got {:#018x})",
                            trailer.stream_xxh3_64, actual_stream_xxh3
                        ),
                    ));
                }
                self.stats.stream_xxh3_64 = actual_stream_xxh3;
                self.finished = true;
                Ok(())
            }
        }
    }

    /// Finalizes the stream and reconstructs the [`DecodedSnapshot`] and [`SnapshotStreamStats`].
    pub fn finish(self) -> io::Result<(DecodedSnapshot, SnapshotStreamStats)> {
        if !self.finished {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "snapshot stream ended without SnapshotTrailerChunk",
            ));
        }
        let header = self.header.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "snapshot stream missing SnapshotHeaderChunk",
            )
        })?;
        if header.total_indices != self.received_indices {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "snapshot header total_indices mismatch: expected {}, received {}",
                    header.total_indices, self.received_indices
                ),
            ));
        }

        let last_applied_log: Option<QLogId> = decode_json("last_log_id", &header.last_log_id)?;
        let last_membership: QMembership =
            decode_json("effective_membership", &header.effective_membership)?;
        let data: BTreeMap<String, Vec<u8>> = decode_json("kv_data", &header.kv_data)?;

        let cluster_state = if header.has_cluster_state {
            let uuid_bytes: [u8; 16] = header.cluster_uuid.try_into().map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid cluster_uuid length in snapshot header (expected 16 bytes)",
                )
            })?;
            let component_templates: BTreeMap<String, ComponentTemplate> =
                decode_json("component_templates", &header.component_templates)?;
            let index_templates: BTreeMap<String, IndexTemplate> =
                decode_json("index_templates", &header.index_templates)?;
            let legacy_templates: BTreeMap<String, LegacyIndexTemplate> =
                decode_json("legacy_templates", &header.legacy_templates)?;
            let aliases: BTreeMap<String, BTreeMap<String, AliasDefinition>> =
                decode_json("aliases", &header.aliases)?;
            let data_streams: BTreeMap<String, DataStreamMetadata> =
                decode_json("data_streams", &header.data_streams)?;
            let ingest_pipelines: BTreeMap<String, IngestPipelineMetadata> =
                decode_json("ingest_pipelines", &header.ingest_pipelines)?;
            let custom: BTreeMap<String, String> = if header.custom.is_empty() {
                BTreeMap::new()
            } else {
                decode_json("custom", &header.custom)?
            };

            let nodes = if header.nodes.is_empty() {
                Vec::new()
            } else {
                decode_json("nodes", &header.nodes)?
            };
            let data_order = if header.data_order.is_empty() {
                Vec::new()
            } else {
                decode_json("data_order", &header.data_order)?
            };

            Some(SerializableClusterState {
                cluster_uuid: IndexUuid::from_bytes(uuid_bytes),
                cluster_name: header.cluster_name,
                state_version: header.state_version,
                cluster_version: header.cluster_version,
                security_epoch: header.security_epoch,
                indices: self.indices,
                component_templates,
                index_templates,
                legacy_templates,
                aliases,
                data_streams,
                ingest_pipelines,
                custom,
                nodes,
                data_order,
                placement_version: header.placement_version,
            })
        } else {
            None
        };

        Ok((
            DecodedSnapshot {
                snapshot_id: header.snapshot_id,
                last_applied_log,
                last_membership,
                data,
                version: header.sm_version,
                cluster_state,
            },
            self.stats,
        ))
    }

    /// Decodes a complete framed `QSC1` byte slice incrementally, verifying every chunk and the
    /// final stream XXH3 digest.
    pub fn decode_framed_stream(
        bytes: &[u8],
        config: SnapshotStreamConfig,
    ) -> io::Result<(DecodedSnapshot, SnapshotStreamStats)> {
        let mut receiver = Self::new(config)?;
        let mut offset = 0usize;
        let max_frame_len = MAX_SINGLE_FRAME_BYTES;

        while offset < bytes.len() {
            if bytes.len() - offset < CHUNK_FRAME_HEADER_LEN {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated snapshot chunk frame header in stream",
                ));
            }
            if !is_stream_magic(&bytes[offset..]) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "snapshot chunk frame magic mismatch in stream",
                ));
            }
            let payload_len = u32::from_le_bytes([
                bytes[offset + 4],
                bytes[offset + 5],
                bytes[offset + 6],
                bytes[offset + 7],
            ]) as usize;
            let frame_len = CHUNK_FRAME_HEADER_LEN
                .checked_add(payload_len)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "snapshot chunk frame length overflow",
                    )
                })?;
            if frame_len > max_frame_len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("snapshot chunk frame ({frame_len}B) exceeds limit ({max_frame_len}B)"),
                ));
            }
            let end = offset.checked_add(frame_len).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "snapshot frame offset overflow")
            })?;
            if end > bytes.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated snapshot chunk frame body in stream",
                ));
            }
            receiver.push_frame(&bytes[offset..end])?;
            offset = end;
        }

        receiver.finish()
    }
}
