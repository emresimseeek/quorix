//! Version-pinned `little_endian` rkyv hot data-plane block codecs with `bytecheck`
//! validation.
//!
//! Encoded blocks use a fixed 16-byte little-endian envelope header followed by a
//! `rkyv` archive:
//!
//! | Offset | Size | Field                              |
//! |--------|------|------------------------------------|
//! | 0..2   | 2    | `RKYV_SCHEMA_VERSION` (`u16`)      |
//! | 2..4   | 2    | reserved (`0`)                     |
//! | 4..8   | 4    | archived payload length (`u32`)    |
//! | 8..16  | 8    | reserved (`0`)                     |
//! | 16..   | ..   | `rkyv` archive bytes               |
//!
//! Decoding always validates the schema version, envelope length fields, and archived
//! contents through `rkyv::access` (`bytecheck`) before deserializing. `access_unchecked`
//! is never used.

use quorix_common::{QuorixError, QuorixResult};
use rkyv::bytecheck::CheckBytes;
use rkyv::rancor::{Error as RkyvError, Strategy};
use rkyv::ser::allocator::ArenaHandle;
use rkyv::util::AlignedVec;
use rkyv::{
    Archive, Deserialize, Serialize, api::high::HighDeserializer, api::high::HighSerializer,
    api::high::HighValidator, de::Pool,
};

use crate::wire::MAX_FRAME_PAYLOAD_LEN;

/// Version pin for all rkyv-serialized transport data-plane blocks.
pub const RKYV_SCHEMA_VERSION: u16 = 2;

/// Fixed envelope header size preceding the rkyv archive; 16 bytes preserves alignment
/// of the archived root on 16-byte-aligned allocations.
pub const RKYV_BLOCK_HEADER_LEN: usize = 16;

/// Bulk WAL operation kind.
#[derive(Archive, Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[rkyv(compare(PartialEq))]
pub enum BulkWalOpKind {
    /// Index a new or existing document.
    Index,
    /// Create a document only if absent.
    Create,
    /// Partially update an existing document.
    Update,
    /// Delete an existing document.
    Delete,
}

/// Single operation inside a replicated [`BulkWalBatch`].
#[derive(Archive, Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[rkyv(compare(PartialEq))]
pub struct BulkWalOp {
    /// Operation kind.
    pub kind: BulkWalOpKind,
    /// Document identifier.
    pub doc_id: String,
    /// Custom routing value the document was written with.
    pub routing: Option<String>,
    /// Encoded document source bytes.
    pub source: Vec<u8>,
    /// Assigned sequence number.
    pub seq_no: u64,
    /// Assigned primary term.
    pub primary_term: u64,
}

/// Replicated bulk WAL batch replicated from primary to replicas.
#[derive(Archive, Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[rkyv(compare(PartialEq))]
pub struct BulkWalBatch {
    /// Target index name.
    pub index: String,
    /// Target shard identifier.
    pub shard_id: u32,
    /// Primary term under which operations were assigned.
    pub primary_term: u64,
    /// First assigned sequence number in this batch.
    pub seq_no_start: u64,
    /// Ordered WAL operations.
    pub operations: Vec<BulkWalOp>,
}

/// Single search hit transported inside a [`SearchHitBlock`].
#[derive(Archive, Serialize, Deserialize, Debug, Clone, PartialEq)]
#[rkyv(compare(PartialEq))]
pub struct TransportHit {
    /// Source index name.
    pub index: String,
    /// Document identifier.
    pub doc_id: String,
    /// BM25 / hybrid relevance score.
    pub score: f32,
    /// Encoded `_source` bytes.
    pub source: Vec<u8>,
}

/// Streamed block of search hits for a shard.
#[derive(Archive, Serialize, Deserialize, Debug, Clone, PartialEq)]
#[rkyv(compare(PartialEq))]
pub struct SearchHitBlock {
    /// Source shard identifier.
    pub shard_id: u32,
    /// Total matching documents on the shard.
    pub total_hits: u64,
    /// Maximum score across the shard matches.
    pub max_score: f32,
    /// Ordered search hits.
    pub hits: Vec<TransportHit>,
}

/// Chunk of a segment file transferred between peers.
#[derive(Archive, Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[rkyv(compare(PartialEq))]
pub struct SegmentChunkBlock {
    /// Segment identifier.
    pub segment_id: String,
    /// Monotonic chunk index within the transfer.
    pub chunk_index: u32,
    /// Byte offset of this chunk within the file.
    pub offset: u64,
    /// XXH3 checksum of `payload`.
    pub checksum_xxh3: u64,
    /// Chunk bytes.
    pub payload: Vec<u8>,
}

fn rkyv_error(reason: impl Into<String>) -> QuorixError {
    QuorixError::StorageCorruption {
        reason: reason.into(),
        caused_by: None,
    }
}

/// Encodes a value into a schema-versioned rkyv block.
pub fn encode_rkyv_block<T>(value: &T) -> QuorixResult<Vec<u8>>
where
    T: for<'a> Serialize<HighSerializer<AlignedVec, ArenaHandle<'a>, RkyvError>>,
{
    let archive = rkyv::to_bytes::<RkyvError>(value).map_err(|err| QuorixError::Internal {
        reason: format!("rkyv serialize failed: {err}"),
        caused_by: None,
    })?;
    if archive.len() > MAX_FRAME_PAYLOAD_LEN {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "rkyv block ({} bytes) exceeds maximum ({MAX_FRAME_PAYLOAD_LEN} bytes)",
                archive.len()
            ),
        });
    }
    let payload_len = u32::try_from(archive.len()).map_err(|_| QuorixError::IllegalArgument {
        reason: format!("rkyv block ({} bytes) exceeds u32::MAX", archive.len()),
    })?;

    let mut out = Vec::with_capacity(RKYV_BLOCK_HEADER_LEN + archive.len());
    out.extend_from_slice(&RKYV_SCHEMA_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&[0u8; 8]);
    out.extend_from_slice(&archive);
    Ok(out)
}

/// Validates the schema envelope and `bytecheck`-validates then deserializes an rkyv block.
pub fn decode_rkyv_block<T>(bytes: &[u8]) -> QuorixResult<T>
where
    T: Archive,
    T::Archived: for<'a> CheckBytes<HighValidator<'a, RkyvError>>
        + Deserialize<T, Strategy<Pool, RkyvError>>
        + Deserialize<T, HighDeserializer<RkyvError>>,
{
    if bytes.len() < RKYV_BLOCK_HEADER_LEN {
        return Err(rkyv_error(format!(
            "truncated rkyv block header: expected {RKYV_BLOCK_HEADER_LEN} bytes, got {}",
            bytes.len()
        )));
    }
    let schema_version = u16::from_le_bytes([bytes[0], bytes[1]]);
    if schema_version != RKYV_SCHEMA_VERSION {
        return Err(rkyv_error(format!(
            "unsupported rkyv schema version: found {schema_version}, expected {RKYV_SCHEMA_VERSION}"
        )));
    }
    let reserved_a = u16::from_le_bytes([bytes[2], bytes[3]]);
    if reserved_a != 0 {
        return Err(rkyv_error(format!(
            "malformed rkyv block: non-zero reserved header bits 0x{reserved_a:04x}"
        )));
    }
    let payload_len = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if bytes[8..16].iter().any(|&b| b != 0) {
        return Err(rkyv_error(
            "malformed rkyv block: non-zero reserved header bytes",
        ));
    }
    let payload_len =
        usize::try_from(payload_len).map_err(|_| rkyv_error("rkyv payload_len overflow"))?;
    if payload_len > MAX_FRAME_PAYLOAD_LEN {
        return Err(rkyv_error(format!(
            "rkyv block payload_len ({payload_len} bytes) exceeds maximum ({MAX_FRAME_PAYLOAD_LEN} bytes)"
        )));
    }
    let expected_len = RKYV_BLOCK_HEADER_LEN
        .checked_add(payload_len)
        .ok_or_else(|| rkyv_error("rkyv block length overflow"))?;
    if bytes.len() < expected_len {
        return Err(rkyv_error(format!(
            "truncated rkyv block payload: expected {payload_len} bytes, got {}",
            bytes.len() - RKYV_BLOCK_HEADER_LEN
        )));
    }
    if bytes.len() > expected_len {
        return Err(rkyv_error(format!(
            "unexpected trailing rkyv bytes: {} extra bytes after payload",
            bytes.len() - expected_len
        )));
    }

    let payload = &bytes[RKYV_BLOCK_HEADER_LEN..expected_len];
    let archived = rkyv::access::<T::Archived, RkyvError>(payload)
        .map_err(|err| rkyv_error(format!("rkyv archive validation failed: {err}")))?;
    rkyv::deserialize::<T, RkyvError>(archived)
        .map_err(|err| rkyv_error(format!("rkyv deserialize failed: {err}")))
}
