//! Protobuf schema, canonical filenames, validation, and `XXH3-128` wire envelope for
//! `commit_<gen:016x>.qmeta`.

use std::collections::BTreeSet;
use std::error::Error;
use std::fmt;
use std::path::Path;

use prost::Message;
use quorix_common::{PrimaryTerm, QuorixError, QuorixResult, SegmentUlid, SeqNo};
use xxhash_rust::xxh3::xxh3_128;

/// Canonical prefix for commit metadata filenames (`commit_<gen:016x>.qmeta`).
pub const COMMIT_META_PREFIX: &str = "commit_";

/// Canonical suffix for committed metadata filenames (`.qmeta`).
pub const COMMIT_META_SUFFIX: &str = ".qmeta";

/// Canonical suffix for staged temporary commit metadata filenames (`.qmeta.tmp`).
pub const COMMIT_META_TEMP_SUFFIX: &str = ".qmeta.tmp";

/// Suffix identifying orphan temporary files cleaned on startup recovery (`*.tmp`).
pub const ORPHAN_TEMP_SUFFIX: &str = ".tmp";

/// Magic bytes prefixing every `commit_<gen>.qmeta` wire envelope.
pub const COMMIT_META_MAGIC: [u8; 6] = *b"QCMT\x00\x01";

/// Fixed wire header length (`6B magic + 2B reserved + 4B payload_len`).
pub const COMMIT_META_HEADER_LEN: usize = 12;

/// Fixed wire trailer length (`16B xxh3_128` LE).
pub const COMMIT_META_TRAILER_LEN: usize = 16;

/// Minimum byte length of a valid `commit_<gen>.qmeta` envelope (`header + trailer`).
pub const COMMIT_META_MIN_LEN: usize = COMMIT_META_HEADER_LEN + COMMIT_META_TRAILER_LEN;

/// Active `commit_<gen>.qmeta` schema format version.
pub const COMMIT_META_FORMAT_VERSION: u32 = 1;

/// Upper bound on encoded Protobuf payload bytes inside a single `commit_<gen>.qmeta` file.
pub const MAX_COMMIT_META_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;

/// Upper bound on the full on-disk `commit_<gen>.qmeta` envelope size in bytes.
pub const MAX_COMMIT_META_FILE_BYTES: usize = COMMIT_META_MIN_LEN + MAX_COMMIT_META_PAYLOAD_BYTES;

const HEX_U64_LEN: usize = 16;
const MAX_SEGMENT_DOC_COUNT: u32 = i32::MAX as u32;

/// Formats the canonical commit metadata filename `commit_<gen:016x>.qmeta`.
#[must_use]
pub fn commit_meta_filename(commit_gen: u64) -> String {
    format!("{COMMIT_META_PREFIX}{commit_gen:016x}{COMMIT_META_SUFFIX}")
}

/// Formats the canonical staged commit metadata filename `commit_<gen:016x>.qmeta.tmp`.
#[must_use]
pub fn commit_meta_temp_filename(commit_gen: u64) -> String {
    format!("{COMMIT_META_PREFIX}{commit_gen:016x}{COMMIT_META_TEMP_SUFFIX}")
}

/// Parses a canonical `commit_<gen:016x>.qmeta` filename into its generation number.
///
/// Requires strictly 16 lowercase ASCII hexadecimal digits.
#[must_use]
pub fn parse_commit_meta_filename(name: &str) -> Option<u64> {
    let hex = name
        .strip_prefix(COMMIT_META_PREFIX)?
        .strip_suffix(COMMIT_META_SUFFIX)?;
    if hex.len() != HEX_U64_LEN
        || !hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return None;
    }
    u64::from_str_radix(hex, 16).ok()
}

/// Returns `true` if `name` matches an orphan temporary file (`*.tmp`) with a non-empty stem.
#[must_use]
pub fn is_orphan_temp_filename(name: &str) -> bool {
    name.strip_suffix(ORPHAN_TEMP_SUFFIX)
        .is_some_and(|stem| !stem.is_empty())
}

/// Derived local cache sidecar suffixes stored beside an immutable `.qseg` file
/// (`seg_<ulid>.qseg.<ext>`). They are never part of `CommitMeta` or remote replication and are
/// deleted whenever their owning `.qseg` is retired.
pub const SEGMENT_SIDECAR_SUFFIXES: [&str; 5] = [".qpos", ".qdv1", ".qnrm", ".idtab", ".seqno"];

/// Returns `true` if `name` is a shard segment artifact (`.qseg`, `.qvec`, or `.del`).
#[must_use]
pub fn is_segment_artifact_filename(name: &str) -> bool {
    for suffix in [".qseg", ".qvec", ".del"] {
        if let Some(stem) = name.strip_suffix(suffix)
            && !stem.is_empty()
        {
            return true;
        }
    }
    false
}

/// If `name` is a derived local sidecar file (`<stem>.qseg.<ext>`), returns its owning `.qseg`
/// filename (`<stem>.qseg`).
#[must_use]
pub fn segment_sidecar_owner(name: &str) -> Option<&str> {
    for suffix in SEGMENT_SIDECAR_SUFFIXES {
        if let Some(owner) = name.strip_suffix(suffix)
            && let Some(stem) = owner.strip_suffix(".qseg")
            && !stem.is_empty()
        {
            return Some(owner);
        }
    }
    None
}

fn is_safe_single_filename(name: &str) -> bool {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
    {
        return false;
    }
    Path::new(name).file_name().and_then(|n| n.to_str()) == Some(name)
}

/// Protobuf reference to a single active immutable segment and its optional auxiliary files.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct SegmentFileRef {
    /// 16-byte big-endian [`SegmentUlid`].
    #[prost(bytes = "vec", tag = "1")]
    pub segment_ulid: Vec<u8>,
    /// Canonical `.qseg` bundle filename relative to `shard_dir`.
    #[prost(string, tag = "2")]
    pub qseg_filename: String,
    /// Optional pure `on_disk` DiskANN `.qvec` filename relative to `shard_dir`.
    #[prost(string, optional, tag = "3")]
    pub qvec_filename: Option<String>,
    /// Optional live-docs tombstone `.del` filename relative to `shard_dir`.
    #[prost(string, optional, tag = "4")]
    pub del_filename: Option<String>,
    /// Generation of the active `.del` file (`0` when no deletions exist).
    #[prost(uint64, tag = "5")]
    pub del_gen: u64,
    /// Total document count in `.qseg` (including deleted docs; must be `<= i32::MAX`).
    #[prost(uint32, tag = "6")]
    pub doc_count: u32,
    /// Live (non-deleted) document count (`<= doc_count`).
    #[prost(uint32, tag = "7")]
    pub live_doc_count: u32,
    /// Expected byte length of the `.qseg` file (`0` skips exact-size check during recovery).
    #[prost(uint64, tag = "8")]
    pub qseg_size_bytes: u64,
    /// Optional 16-byte `XXH3-128` digest of the `.qseg` file (empty if omitted).
    #[prost(bytes = "vec", tag = "9")]
    pub qseg_file_xxh3_128: Vec<u8>,
}

impl SegmentFileRef {
    /// Creates a new [`SegmentFileRef`] with no optional `.qvec`, `.del`, or file digest set.
    #[must_use]
    pub fn new(
        ulid: SegmentUlid,
        qseg_filename: impl Into<String>,
        doc_count: u32,
        live_doc_count: u32,
        qseg_size_bytes: u64,
    ) -> Self {
        Self {
            segment_ulid: ulid.to_bytes().to_vec(),
            qseg_filename: qseg_filename.into(),
            qvec_filename: None,
            del_filename: None,
            del_gen: 0,
            doc_count,
            live_doc_count,
            qseg_size_bytes,
            qseg_file_xxh3_128: Vec::new(),
        }
    }

    /// Attaches an optional `.qvec` filename.
    #[must_use]
    pub fn with_qvec_filename(mut self, filename: impl Into<String>) -> Self {
        self.qvec_filename = Some(filename.into());
        self
    }

    /// Attaches an optional `.del` filename and delete generation.
    #[must_use]
    pub fn with_del_filename(mut self, filename: impl Into<String>, del_gen: u64) -> Self {
        self.del_filename = Some(filename.into());
        self.del_gen = del_gen;
        self
    }

    /// Attaches an optional 16-byte `.qseg` `XXH3-128` digest.
    #[must_use]
    pub fn with_qseg_file_xxh3_128(mut self, digest: [u8; 16]) -> Self {
        self.qseg_file_xxh3_128 = digest.to_vec();
        self
    }

    /// Parses [`Self::segment_ulid`] as a strongly typed [`SegmentUlid`].
    pub fn ulid(&self) -> Result<SegmentUlid, CommitDecodeError> {
        let bytes: [u8; 16] = self.segment_ulid.as_slice().try_into().map_err(|_| {
            CommitDecodeError::InvalidSegmentRef {
                index: 0,
                reason: format!(
                    "segment_ulid must be 16 bytes, got {}",
                    self.segment_ulid.len()
                ),
            }
        })?;
        Ok(SegmentUlid::from_bytes(bytes))
    }

    /// Parses [`Self::qseg_file_xxh3_128`] as an optional 16-byte digest.
    pub fn file_xxh3_128(&self) -> Result<Option<[u8; 16]>, CommitDecodeError> {
        if self.qseg_file_xxh3_128.is_empty() {
            return Ok(None);
        }
        let bytes: [u8; 16] = self.qseg_file_xxh3_128.as_slice().try_into().map_err(|_| {
            CommitDecodeError::InvalidSegmentRef {
                index: 0,
                reason: format!(
                    "qseg_file_xxh3_128 must be 0 or 16 bytes, got {}",
                    self.qseg_file_xxh3_128.len()
                ),
            }
        })?;
        Ok(Some(bytes))
    }

    /// Returns all relative filenames referenced by this segment entry (`.qseg`, optional `.qvec`, optional `.del`).
    #[must_use]
    pub fn referenced_filenames(&self) -> Vec<&str> {
        let mut out = Vec::with_capacity(3);
        out.push(self.qseg_filename.as_str());
        if let Some(qvec) = &self.qvec_filename {
            out.push(qvec.as_str());
        }
        if let Some(del) = &self.del_filename {
            out.push(del.as_str());
        }
        out
    }

    /// Validates all structural and filename invariants on this segment reference.
    pub fn validate(&self) -> Result<(), CommitDecodeError> {
        self.validate_at(0)
    }

    fn validate_at(&self, index: usize) -> Result<(), CommitDecodeError> {
        if self.segment_ulid.len() != 16 {
            return Err(CommitDecodeError::InvalidSegmentRef {
                index,
                reason: format!(
                    "segment_ulid must be 16 bytes, got {}",
                    self.segment_ulid.len()
                ),
            });
        }
        if !is_safe_single_filename(&self.qseg_filename) {
            return Err(CommitDecodeError::InvalidSegmentRef {
                index,
                reason: format!("invalid qseg_filename '{}'", self.qseg_filename),
            });
        }
        if let Some(qvec) = &self.qvec_filename
            && !is_safe_single_filename(qvec)
        {
            return Err(CommitDecodeError::InvalidSegmentRef {
                index,
                reason: format!("invalid qvec_filename '{qvec}'"),
            });
        }
        if let Some(del) = &self.del_filename
            && !is_safe_single_filename(del)
        {
            return Err(CommitDecodeError::InvalidSegmentRef {
                index,
                reason: format!("invalid del_filename '{del}'"),
            });
        }
        if self.doc_count > MAX_SEGMENT_DOC_COUNT {
            return Err(CommitDecodeError::InvalidSegmentRef {
                index,
                reason: format!(
                    "doc_count ({}) exceeds i32::MAX ({MAX_SEGMENT_DOC_COUNT})",
                    self.doc_count
                ),
            });
        }
        if self.live_doc_count > self.doc_count {
            return Err(CommitDecodeError::InvalidSegmentRef {
                index,
                reason: format!(
                    "live_doc_count ({}) exceeds doc_count ({})",
                    self.live_doc_count, self.doc_count
                ),
            });
        }
        if !self.qseg_file_xxh3_128.is_empty() && self.qseg_file_xxh3_128.len() != 16 {
            return Err(CommitDecodeError::InvalidSegmentRef {
                index,
                reason: format!(
                    "qseg_file_xxh3_128 must be 0 or 16 bytes, got {}",
                    self.qseg_file_xxh3_128.len()
                ),
            });
        }
        Ok(())
    }
}

/// Protobuf wire representation of a shard atomic commit point (`commit_<gen:016x>.qmeta`).
#[derive(Clone, PartialEq, Eq, Message)]
pub struct CommitMetaProto {
    /// Monotonically increasing commit generation matching the filename suffix.
    #[prost(uint64, tag = "1")]
    pub commit_gen: u64,
    /// 16-byte shard UUID binding this commit and its WAL segments together.
    #[prost(bytes = "vec", tag = "2")]
    pub shard_uuid: Vec<u8>,
    /// Shard primary term at the time of commit.
    #[prost(uint64, tag = "3")]
    pub primary_term: u64,
    /// Highest contiguous sequence number durably persisted in segments (`-1` if no ops).
    #[prost(sint64, tag = "4")]
    pub local_checkpoint: i64,
    /// Highest sequence number observed by this shard (`-1` if no ops, `>= local_checkpoint`).
    #[prost(sint64, tag = "5")]
    pub max_seq_no: i64,
    /// Minimum active WAL generation required for replay after loading this commit.
    #[prost(uint64, tag = "6")]
    pub min_wal_gen: u64,
    /// Active immutable segments belonging to this commit snapshot.
    #[prost(message, repeated, tag = "7")]
    pub segments: Vec<SegmentFileRef>,
    /// Schema format version (currently [`COMMIT_META_FORMAT_VERSION`]).
    #[prost(uint32, tag = "8")]
    pub format_version: u32,
    /// Global checkpoint of a replicated index when the commit was written; absent for an index
    /// that is not replicated.
    #[prost(sint64, optional, tag = "9")]
    pub global_checkpoint: Option<i64>,
}

/// Validated domain representation of an atomic shard commit snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitMeta {
    /// Monotonically increasing commit generation matching `commit_<gen:016x>.qmeta`.
    pub commit_gen: u64,
    /// 16-byte shard UUID matching WAL frame checksum context.
    pub shard_uuid: [u8; 16],
    /// Shard primary term at commit time.
    pub primary_term: PrimaryTerm,
    /// Highest contiguous sequence number durable in this commit (`>= -1`).
    pub local_checkpoint: SeqNo,
    /// Highest sequence number recorded for this shard (`>= local_checkpoint`).
    pub max_seq_no: SeqNo,
    /// Minimum WAL segment generation required on crash recovery.
    pub min_wal_gen: u64,
    /// Active immutable segments and optional `.qvec`/`.del` files.
    pub segments: Vec<SegmentFileRef>,
    /// On-disk schema version (must equal [`COMMIT_META_FORMAT_VERSION`]).
    pub format_version: u32,
    /// Global checkpoint of a replicated index at commit time; `None` when not replicated.
    /// WAL files that hold operations above it stay.
    pub global_checkpoint: Option<SeqNo>,
}

impl CommitMeta {
    /// Constructs a new [`CommitMeta`] stamped with [`COMMIT_META_FORMAT_VERSION`].
    #[must_use]
    pub fn new(
        commit_gen: u64,
        shard_uuid: [u8; 16],
        primary_term: PrimaryTerm,
        local_checkpoint: SeqNo,
        max_seq_no: SeqNo,
        min_wal_gen: u64,
        segments: Vec<SegmentFileRef>,
    ) -> Self {
        Self {
            commit_gen,
            shard_uuid,
            primary_term,
            local_checkpoint,
            max_seq_no,
            min_wal_gen,
            segments,
            format_version: COMMIT_META_FORMAT_VERSION,
            global_checkpoint: None,
        }
    }

    /// Records the global checkpoint of a replicated index in this commit.
    #[must_use]
    pub fn with_global_checkpoint(mut self, global_checkpoint: SeqNo) -> Self {
        self.global_checkpoint = Some(global_checkpoint);
        self
    }

    /// Validates all domain and segment-reference invariants.
    pub fn validate(&self) -> Result<(), CommitDecodeError> {
        if self.format_version != COMMIT_META_FORMAT_VERSION {
            return Err(CommitDecodeError::UnsupportedFormatVersion {
                found: self.format_version,
            });
        }
        validate_seq_nos(self.local_checkpoint.as_i64(), self.max_seq_no.as_i64())?;
        validate_segments(&self.segments)
    }

    /// Converts this validated commit metadata into its Protobuf wire form.
    #[must_use]
    pub fn to_proto(&self) -> CommitMetaProto {
        CommitMetaProto {
            commit_gen: self.commit_gen,
            shard_uuid: self.shard_uuid.to_vec(),
            primary_term: self.primary_term.as_u64(),
            local_checkpoint: self.local_checkpoint.as_i64(),
            max_seq_no: self.max_seq_no.as_i64(),
            min_wal_gen: self.min_wal_gen,
            segments: self.segments.clone(),
            format_version: self.format_version,
            global_checkpoint: self.global_checkpoint.map(SeqNo::as_i64),
        }
    }

    /// Converts and validates a decoded [`CommitMetaProto`] into a [`CommitMeta`].
    pub fn from_proto(proto: CommitMetaProto) -> Result<Self, CommitDecodeError> {
        if proto.format_version != COMMIT_META_FORMAT_VERSION {
            return Err(CommitDecodeError::UnsupportedFormatVersion {
                found: proto.format_version,
            });
        }
        let shard_uuid: [u8; 16] = proto.shard_uuid.as_slice().try_into().map_err(|_| {
            CommitDecodeError::InvalidShardUuidLength {
                len: proto.shard_uuid.len(),
            }
        })?;
        validate_seq_nos(proto.local_checkpoint, proto.max_seq_no)?;
        let local_checkpoint = SeqNo::from_raw(proto.local_checkpoint).map_err(|err| {
            CommitDecodeError::InvalidSequenceNumbers {
                local_checkpoint: proto.local_checkpoint,
                max_seq_no: proto.max_seq_no,
                reason: err.to_string(),
            }
        })?;
        let max_seq_no = SeqNo::from_raw(proto.max_seq_no).map_err(|err| {
            CommitDecodeError::InvalidSequenceNumbers {
                local_checkpoint: proto.local_checkpoint,
                max_seq_no: proto.max_seq_no,
                reason: err.to_string(),
            }
        })?;
        validate_segments(&proto.segments)?;
        let global_checkpoint = match proto.global_checkpoint {
            Some(raw) => Some(SeqNo::from_raw(raw).map_err(|err| {
                CommitDecodeError::InvalidSequenceNumbers {
                    local_checkpoint: proto.local_checkpoint,
                    max_seq_no: proto.max_seq_no,
                    reason: err.to_string(),
                }
            })?),
            None => None,
        };
        Ok(Self {
            commit_gen: proto.commit_gen,
            shard_uuid,
            primary_term: PrimaryTerm::new(proto.primary_term),
            local_checkpoint,
            max_seq_no,
            min_wal_gen: proto.min_wal_gen,
            segments: proto.segments,
            format_version: proto.format_version,
            global_checkpoint,
        })
    }

    /// Collects all unique filenames (`.qseg`, `.qvec`, `.del`) referenced by this commit.
    #[must_use]
    pub fn referenced_filenames(&self) -> BTreeSet<String> {
        let mut set = BTreeSet::new();
        for seg in &self.segments {
            for name in seg.referenced_filenames() {
                set.insert(name.to_owned());
            }
        }
        set
    }
}

fn validate_seq_nos(local_checkpoint: i64, max_seq_no: i64) -> Result<(), CommitDecodeError> {
    let min_allowed = SeqNo::NO_OPS_PERFORMED.as_i64();
    if local_checkpoint < min_allowed {
        return Err(CommitDecodeError::InvalidSequenceNumbers {
            local_checkpoint,
            max_seq_no,
            reason: format!("local_checkpoint ({local_checkpoint}) must be >= {min_allowed}"),
        });
    }
    if max_seq_no < min_allowed {
        return Err(CommitDecodeError::InvalidSequenceNumbers {
            local_checkpoint,
            max_seq_no,
            reason: format!("max_seq_no ({max_seq_no}) must be >= {min_allowed}"),
        });
    }
    if local_checkpoint > max_seq_no {
        return Err(CommitDecodeError::InvalidSequenceNumbers {
            local_checkpoint,
            max_seq_no,
            reason: format!(
                "local_checkpoint ({local_checkpoint}) exceeds max_seq_no ({max_seq_no})"
            ),
        });
    }
    Ok(())
}

fn validate_segments(segments: &[SegmentFileRef]) -> Result<(), CommitDecodeError> {
    let mut seen_ulids = BTreeSet::new();
    let mut seen_qsegs = BTreeSet::new();
    for (index, seg) in segments.iter().enumerate() {
        seg.validate_at(index)?;
        let ulid: [u8; 16] = seg
            .segment_ulid
            .as_slice()
            .try_into()
            .expect("validated 16-byte segment_ulid");
        if !seen_ulids.insert(ulid) {
            return Err(CommitDecodeError::InvalidSegmentRef {
                index,
                reason: "duplicate segment_ulid in commit metadata".to_owned(),
            });
        }
        if !seen_qsegs.insert(seg.qseg_filename.as_str()) {
            return Err(CommitDecodeError::InvalidSegmentRef {
                index,
                reason: format!(
                    "duplicate qseg_filename '{}' in commit metadata",
                    seg.qseg_filename
                ),
            });
        }
    }
    Ok(())
}

/// Errors produced when decoding or validating a `commit_<gen:016x>.qmeta` envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CommitDecodeError {
    /// Input buffer ended before the header, payload, or trailing `XXH3-128` digest completed.
    Truncated {
        /// Bytes required.
        expected: usize,
        /// Bytes available.
        available: usize,
    },
    /// Envelope magic prefix did not equal [`COMMIT_META_MAGIC`].
    BadMagic {
        /// Invalid magic bytes observed.
        found: [u8; 6],
    },
    /// Header reserved `u16` field was non-zero.
    NonZeroReserved {
        /// Invalid reserved value observed.
        reserved: u16,
    },
    /// Declared Protobuf payload length exceeded [`MAX_COMMIT_META_PAYLOAD_BYTES`].
    PayloadTooLarge {
        /// Declared payload length in bytes.
        payload_len: usize,
        /// Maximum permitted payload length in bytes.
        max_bytes: usize,
    },
    /// Envelope contained unexpected trailing bytes past the `XXH3-128` trailer.
    TrailingBytes {
        /// Expected total envelope length.
        expected: usize,
        /// Actual byte length provided.
        available: usize,
    },
    /// Trailing `XXH3-128` digest did not match bytes `0..(12 + payload_len)`.
    ChecksumMismatch {
        /// Digest stored in the envelope trailer.
        expected: u128,
        /// Digest recomputed over header and payload.
        actual: u128,
    },
    /// `prost` failed to decode the Protobuf payload bytes.
    ProtobufDecode {
        /// Decoder diagnostic message.
        reason: String,
    },
    /// Commit metadata `format_version` is unsupported by this build.
    UnsupportedFormatVersion {
        /// Version number stored in the payload.
        found: u32,
    },
    /// `shard_uuid` byte length was not exactly 16.
    InvalidShardUuidLength {
        /// Byte length observed.
        len: usize,
    },
    /// `local_checkpoint` or `max_seq_no` violated shard sequence-number invariants.
    InvalidSequenceNumbers {
        /// Decoded `local_checkpoint`.
        local_checkpoint: i64,
        /// Decoded `max_seq_no`.
        max_seq_no: i64,
        /// Diagnostic message describing the invariant violation.
        reason: String,
    },
    /// An entry inside `segments` failed structural or uniqueness validation.
    InvalidSegmentRef {
        /// Zero-based index within `segments`.
        index: usize,
        /// Diagnostic message describing the invalid field.
        reason: String,
    },
}

impl fmt::Display for CommitDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated {
                expected,
                available,
            } => write!(
                f,
                "truncated commit metadata envelope: expected {expected} bytes, got {available}"
            ),
            Self::BadMagic { found } => write!(f, "invalid commit metadata magic {found:02x?}"),
            Self::NonZeroReserved { reserved } => write!(
                f,
                "non-zero commit metadata reserved header field: {reserved:#06x}"
            ),
            Self::PayloadTooLarge {
                payload_len,
                max_bytes,
            } => write!(
                f,
                "commit metadata payload length {payload_len} exceeds maximum {max_bytes} bytes"
            ),
            Self::TrailingBytes {
                expected,
                available,
            } => write!(
                f,
                "unexpected trailing bytes in commit metadata envelope: expected {expected}, got {available}"
            ),
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                "commit metadata XXH3-128 mismatch: stored {expected:#034x}, computed {actual:#034x}"
            ),
            Self::ProtobufDecode { reason } => {
                write!(f, "commit metadata protobuf decode failed: {reason}")
            }
            Self::UnsupportedFormatVersion { found } => {
                write!(f, "unsupported commit metadata format_version {found}")
            }
            Self::InvalidShardUuidLength { len } => {
                write!(
                    f,
                    "invalid commit metadata shard_uuid length {len}: expected 16 bytes"
                )
            }
            Self::InvalidSequenceNumbers { reason, .. } => {
                write!(f, "invalid commit metadata sequence numbers: {reason}")
            }
            Self::InvalidSegmentRef { index, reason } => {
                write!(f, "invalid commit metadata segment[{index}]: {reason}")
            }
        }
    }
}

impl Error for CommitDecodeError {}

impl From<CommitDecodeError> for QuorixError {
    fn from(err: CommitDecodeError) -> Self {
        Self::StorageCorruption {
            reason: err.to_string(),
            caused_by: None,
        }
    }
}

/// Validates and encodes `meta` into the `QCMT` Protobuf + `XXH3-128` wire envelope.
///
/// Layout (Little-Endian):
/// `[magic: 6B][reserved: u16 = 0][payload_len: u32][protobuf payload][xxh3_128: u128]`
pub fn encode_commit_meta(meta: &CommitMeta) -> QuorixResult<Vec<u8>> {
    meta.validate()
        .map_err(|err| QuorixError::IllegalArgument {
            reason: err.to_string(),
        })?;
    let proto = meta.to_proto();
    let payload_len = proto.encoded_len();
    if payload_len > MAX_COMMIT_META_PAYLOAD_BYTES {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "commit metadata payload ({payload_len} bytes) exceeds maximum ({MAX_COMMIT_META_PAYLOAD_BYTES} bytes)"
            ),
        });
    }
    let payload_len_u32 = u32::try_from(payload_len).map_err(|_| QuorixError::IllegalArgument {
        reason: format!("commit metadata payload ({payload_len} bytes) exceeds u32::MAX"),
    })?;

    let mut out =
        Vec::with_capacity(COMMIT_META_HEADER_LEN + payload_len + COMMIT_META_TRAILER_LEN);
    out.extend_from_slice(&COMMIT_META_MAGIC);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&payload_len_u32.to_le_bytes());
    proto
        .encode(&mut out)
        .map_err(|err| QuorixError::Internal {
            reason: format!("commit metadata protobuf encode failed: {err}"),
            caused_by: None,
        })?;
    debug_assert_eq!(out.len(), COMMIT_META_HEADER_LEN + payload_len);

    let checksum = xxh3_128(&out);
    out.extend_from_slice(&checksum.to_le_bytes());
    Ok(out)
}

/// Decodes and validates a `QCMT` Protobuf + `XXH3-128` wire envelope into [`CommitMeta`].
pub fn decode_commit_meta(bytes: &[u8]) -> Result<CommitMeta, CommitDecodeError> {
    if bytes.len() < COMMIT_META_MIN_LEN {
        return Err(CommitDecodeError::Truncated {
            expected: COMMIT_META_MIN_LEN,
            available: bytes.len(),
        });
    }

    let magic: [u8; 6] = bytes[0..6]
        .try_into()
        .expect("length >= COMMIT_META_MIN_LEN");
    if magic != COMMIT_META_MAGIC {
        return Err(CommitDecodeError::BadMagic { found: magic });
    }

    let reserved = u16::from_le_bytes(
        bytes[6..8]
            .try_into()
            .expect("length >= COMMIT_META_MIN_LEN"),
    );
    if reserved != 0 {
        return Err(CommitDecodeError::NonZeroReserved { reserved });
    }

    let payload_len = u32::from_le_bytes(
        bytes[8..12]
            .try_into()
            .expect("length >= COMMIT_META_MIN_LEN"),
    ) as usize;
    if payload_len > MAX_COMMIT_META_PAYLOAD_BYTES {
        return Err(CommitDecodeError::PayloadTooLarge {
            payload_len,
            max_bytes: MAX_COMMIT_META_PAYLOAD_BYTES,
        });
    }

    let body_end = COMMIT_META_HEADER_LEN.checked_add(payload_len).ok_or(
        CommitDecodeError::PayloadTooLarge {
            payload_len,
            max_bytes: MAX_COMMIT_META_PAYLOAD_BYTES,
        },
    )?;
    let expected_total = body_end.checked_add(COMMIT_META_TRAILER_LEN).ok_or(
        CommitDecodeError::PayloadTooLarge {
            payload_len,
            max_bytes: MAX_COMMIT_META_PAYLOAD_BYTES,
        },
    )?;

    if bytes.len() < expected_total {
        return Err(CommitDecodeError::Truncated {
            expected: expected_total,
            available: bytes.len(),
        });
    }
    if bytes.len() > expected_total {
        return Err(CommitDecodeError::TrailingBytes {
            expected: expected_total,
            available: bytes.len(),
        });
    }

    let stored_checksum = u128::from_le_bytes(
        bytes[body_end..expected_total]
            .try_into()
            .expect("exact trailer length"),
    );
    let actual_checksum = xxh3_128(&bytes[..body_end]);
    if stored_checksum != actual_checksum {
        return Err(CommitDecodeError::ChecksumMismatch {
            expected: stored_checksum,
            actual: actual_checksum,
        });
    }

    let proto =
        CommitMetaProto::decode(&bytes[COMMIT_META_HEADER_LEN..body_end]).map_err(|err| {
            CommitDecodeError::ProtobufDecode {
                reason: err.to_string(),
            }
        })?;
    CommitMeta::from_proto(proto)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_meta() -> CommitMeta {
        let seg1 = SegmentFileRef::new(
            SegmentUlid::from_bytes([1u8; 16]),
            "seg_01.qseg",
            100,
            95,
            8192,
        )
        .with_qvec_filename("seg_01.qvec")
        .with_del_filename("seg_01_1.del", 1)
        .with_qseg_file_xxh3_128([0xAB; 16]);
        let seg2 = SegmentFileRef::new(
            SegmentUlid::from_bytes([2u8; 16]),
            "seg_02.qseg",
            50,
            50,
            4160,
        );
        CommitMeta::new(
            7,
            [0x11; 16],
            PrimaryTerm::new(3),
            SeqNo::new(149).expect("seq_no"),
            SeqNo::new(152).expect("max_seq_no"),
            4,
            vec![seg1, seg2],
        )
    }

    fn seal_raw_proto(proto: &CommitMetaProto) -> Vec<u8> {
        let payload = proto.encode_to_vec();
        let mut out =
            Vec::with_capacity(COMMIT_META_HEADER_LEN + payload.len() + COMMIT_META_TRAILER_LEN);
        out.extend_from_slice(&COMMIT_META_MAGIC);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
        let checksum = xxh3_128(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    #[test]
    fn filename_formatting_parsing_and_classification() {
        assert_eq!(commit_meta_filename(0), "commit_0000000000000000.qmeta");
        assert_eq!(
            commit_meta_filename(0x01ab_cdef),
            "commit_0000000001abcdef.qmeta"
        );
        assert_eq!(
            commit_meta_filename(u64::MAX),
            "commit_ffffffffffffffff.qmeta"
        );
        assert_eq!(
            commit_meta_temp_filename(0x2a),
            "commit_000000000000002a.qmeta.tmp"
        );

        assert_eq!(
            parse_commit_meta_filename("commit_0000000000000000.qmeta"),
            Some(0)
        );
        assert_eq!(
            parse_commit_meta_filename("commit_0000000001abcdef.qmeta"),
            Some(0x01ab_cdef)
        );
        assert_eq!(
            parse_commit_meta_filename("commit_ffffffffffffffff.qmeta"),
            Some(u64::MAX)
        );

        for bad in [
            "commit_0000000001ABCDEF.qmeta",
            "commit_000000000000001.qmeta",
            "commit_00000000000000001.qmeta",
            "commit_+000000000000001.qmeta",
            "commit_0000000000000001.qmeta.tmp",
            "commit_000000000000000g.qmeta",
            "wal_0000000000000001.qwal",
            "seg_01.qseg",
        ] {
            assert_eq!(parse_commit_meta_filename(bad), None, "should reject {bad}");
        }

        assert!(is_orphan_temp_filename("commit_0000000000000001.qmeta.tmp"));
        assert!(is_orphan_temp_filename("wal_alloc_1.tmp"));
        assert!(!is_orphan_temp_filename(".tmp"));
        assert!(!is_orphan_temp_filename("commit_0000000000000001.qmeta"));

        assert!(is_segment_artifact_filename("seg_01.qseg"));
        assert!(is_segment_artifact_filename("seg_01.qvec"));
        assert!(is_segment_artifact_filename("seg_01_1.del"));
        assert!(!is_segment_artifact_filename(".qseg"));
        assert!(!is_segment_artifact_filename(
            "commit_0000000000000001.qmeta"
        ));
    }

    #[test]
    fn commit_meta_encode_decode_roundtrip_and_no_ops_boundary() {
        let meta = sample_meta();
        let encoded = encode_commit_meta(&meta).expect("encode");
        let decoded = decode_commit_meta(&encoded).expect("decode");
        assert_eq!(decoded, meta);
        assert_eq!(
            decoded.segments[0].ulid().expect("ulid"),
            SegmentUlid::from_bytes([1u8; 16])
        );
        assert_eq!(
            decoded.segments[0].file_xxh3_128().expect("digest"),
            Some([0xAB; 16])
        );
        assert_eq!(decoded.segments[1].file_xxh3_128().expect("empty"), None);
        assert_eq!(decoded.referenced_filenames().len(), 4);

        let empty = CommitMeta::new(
            0,
            [0x22; 16],
            PrimaryTerm::UNASSIGNED,
            SeqNo::NO_OPS_PERFORMED,
            SeqNo::NO_OPS_PERFORMED,
            0,
            Vec::new(),
        );
        let empty_bytes = encode_commit_meta(&empty).expect("encode empty");
        assert_eq!(decode_commit_meta(&empty_bytes).expect("decode"), empty);
    }

    #[test]
    fn envelope_rejects_truncation_magic_reserved_length_trailing_and_checksum() {
        let encoded = encode_commit_meta(&sample_meta()).expect("encode");

        assert!(matches!(
            decode_commit_meta(&encoded[..COMMIT_META_MIN_LEN - 1]),
            Err(CommitDecodeError::Truncated { .. })
        ));
        assert!(matches!(
            decode_commit_meta(&encoded[..encoded.len() - 1]),
            Err(CommitDecodeError::Truncated { .. })
        ));

        let mut bad_magic = encoded.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            decode_commit_meta(&bad_magic),
            Err(CommitDecodeError::BadMagic { .. })
        ));

        let mut bad_reserved = encoded.clone();
        bad_reserved[6] = 1;
        assert!(matches!(
            decode_commit_meta(&bad_reserved),
            Err(CommitDecodeError::NonZeroReserved { reserved: 1 })
        ));

        let mut huge_len = encoded.clone();
        huge_len[8..12]
            .copy_from_slice(&((MAX_COMMIT_META_PAYLOAD_BYTES + 1) as u32).to_le_bytes());
        assert!(matches!(
            decode_commit_meta(&huge_len),
            Err(CommitDecodeError::PayloadTooLarge { .. })
        ));

        let mut wrong_len = encoded.clone();
        let declared = u32::from_le_bytes(wrong_len[8..12].try_into().expect("len")) + 1;
        wrong_len[8..12].copy_from_slice(&declared.to_le_bytes());
        assert!(matches!(
            decode_commit_meta(&wrong_len),
            Err(CommitDecodeError::Truncated { .. })
        ));

        let mut trailing = encoded.clone();
        trailing.push(0x00);
        assert!(matches!(
            decode_commit_meta(&trailing),
            Err(CommitDecodeError::TrailingBytes { .. })
        ));

        let mut bad_checksum = encoded;
        let last = bad_checksum.len() - 1;
        bad_checksum[last] ^= 0x01;
        assert!(matches!(
            decode_commit_meta(&bad_checksum),
            Err(CommitDecodeError::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn domain_and_protobuf_validation_rejects_corrupt_fields() {
        // Invalid protobuf payload under a valid XXH3-128 envelope.
        let garbage_payload = [0xFFu8, 0xFF, 0xFF, 0xFF];
        let mut raw = Vec::new();
        raw.extend_from_slice(&COMMIT_META_MAGIC);
        raw.extend_from_slice(&0u16.to_le_bytes());
        raw.extend_from_slice(&(garbage_payload.len() as u32).to_le_bytes());
        raw.extend_from_slice(&garbage_payload);
        raw.extend_from_slice(&xxh3_128(&raw).to_le_bytes());
        assert!(matches!(
            decode_commit_meta(&raw),
            Err(CommitDecodeError::ProtobufDecode { .. })
        ));

        let base = sample_meta().to_proto();

        let mut bad_ver = base.clone();
        bad_ver.format_version = 99;
        assert!(matches!(
            decode_commit_meta(&seal_raw_proto(&bad_ver)),
            Err(CommitDecodeError::UnsupportedFormatVersion { found: 99 })
        ));

        let mut bad_uuid = base.clone();
        bad_uuid.shard_uuid = vec![1, 2, 3];
        assert!(matches!(
            decode_commit_meta(&seal_raw_proto(&bad_uuid)),
            Err(CommitDecodeError::InvalidShardUuidLength { len: 3 })
        ));

        let mut unassigned_cp = base.clone();
        unassigned_cp.local_checkpoint = -2;
        assert!(matches!(
            decode_commit_meta(&seal_raw_proto(&unassigned_cp)),
            Err(CommitDecodeError::InvalidSequenceNumbers { .. })
        ));

        let mut inverted_seq = base.clone();
        inverted_seq.local_checkpoint = 10;
        inverted_seq.max_seq_no = 9;
        assert!(matches!(
            decode_commit_meta(&seal_raw_proto(&inverted_seq)),
            Err(CommitDecodeError::InvalidSequenceNumbers { .. })
        ));

        let mut bad_ulid = base.clone();
        bad_ulid.segments[0].segment_ulid = vec![0u8; 8];
        assert!(matches!(
            decode_commit_meta(&seal_raw_proto(&bad_ulid)),
            Err(CommitDecodeError::InvalidSegmentRef { index: 0, .. })
        ));

        let mut bad_digest = base.clone();
        bad_digest.segments[0].qseg_file_xxh3_128 = vec![0xAA; 15];
        assert!(matches!(
            decode_commit_meta(&seal_raw_proto(&bad_digest)),
            Err(CommitDecodeError::InvalidSegmentRef { index: 0, .. })
        ));

        let mut traversal = base.clone();
        traversal.segments[0].qseg_filename = "../evil.qseg".to_owned();
        assert!(matches!(
            decode_commit_meta(&seal_raw_proto(&traversal)),
            Err(CommitDecodeError::InvalidSegmentRef { index: 0, .. })
        ));

        let mut bad_live = base.clone();
        bad_live.segments[0].live_doc_count = bad_live.segments[0].doc_count + 1;
        assert!(matches!(
            decode_commit_meta(&seal_raw_proto(&bad_live)),
            Err(CommitDecodeError::InvalidSegmentRef { index: 0, .. })
        ));

        let mut dup_ulid = base.clone();
        dup_ulid.segments[1].segment_ulid = dup_ulid.segments[0].segment_ulid.clone();
        assert!(matches!(
            decode_commit_meta(&seal_raw_proto(&dup_ulid)),
            Err(CommitDecodeError::InvalidSegmentRef { index: 1, .. })
        ));

        let mut dup_name = base;
        dup_name.segments[1].qseg_filename = dup_name.segments[0].qseg_filename.clone();
        assert!(matches!(
            decode_commit_meta(&seal_raw_proto(&dup_name)),
            Err(CommitDecodeError::InvalidSegmentRef { index: 1, .. })
        ));

        let err: QuorixError = CommitDecodeError::UnsupportedFormatVersion { found: 2 }.into();
        assert!(matches!(err, QuorixError::StorageCorruption { .. }));
    }
}
