//! Crash-safe WAL replay reader with strict `CONTINUATION` atomicity.
//!
//! Scans segments strictly in ascending `wal_gen` order, verifies magic, header CRC32C,
//! reserved/pad zeroes, frame bounds, zero padding, monotonic LSN, non-regressing primary term,
//! and contextual `frame_xxh3_64`. Incomplete `CONTINUATION` chains (`CONT_START`/`CONT_MID`
//! lacking a valid `CONT_END`) are buffered and atomically discarded so recovery never exposes
//! partial records and per-segment `valid_tail_offset` rolls back to the last committed boundary.

use std::error::Error;
use std::fmt;
use std::io::{self, Read};
use std::sync::Arc;

use quorix_common::QuorixError;

use crate::aligned_buf::AlignedBufPool;
use crate::traits::RandomReadWrite;
use crate::wal::codec::{
    ContinuationKind, DEFAULT_WAL_SEGMENT_SIZE, MAX_CONTINUATION_PAYLOAD_BYTES, WAL_BLOCK_SIZE,
    WalCodecError, WalFrameContext, WalFrameHeader, WalFrameLayout, WalRecord, decode_frame,
    decode_records,
};

const FILE_READ_CHUNK_BYTES: usize = 1024 * 1024;

/// Configuration options for [`WalReplayReader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalReplayOptions {
    /// When `true`, rejects frames with non-zero bytes in `[40 + payload_len..frame_bytes - 8]`.
    pub verify_zero_padding: bool,
    /// Upper bound on any single frame's 4KB-aligned byte size (prevents OOM on corrupt headers).
    pub max_frame_bytes: usize,
    /// Upper bound on reassembled `CONTINUATION` payload bytes across all fragments.
    pub max_continuation_bytes: usize,
    /// When `Some(expected_gen)`, skips a valid leading orphan `CONT_MID`/`CONT_END` chain
    /// starting at offset 0 ONLY when the first retained segment's `wal_gen` equals
    /// `expected_gen` (for legacy 1.0–1.2.1 directories where `expected_gen == commit.min_wal_gen > 1`).
    ///
    /// Callers MUST also verify that there is no sequence-number hole between the commit's
    /// checkpoint and the first replayed record (via [`find_seq_hole`]), because `CONT_MID`/
    /// `CONT_END` frames do not carry their `seq_no`.
    pub allow_leading_orphan_for_gen: Option<u64>,
}

impl Default for WalReplayOptions {
    fn default() -> Self {
        Self {
            verify_zero_padding: true,
            max_frame_bytes: DEFAULT_WAL_SEGMENT_SIZE as usize,
            max_continuation_bytes: MAX_CONTINUATION_PAYLOAD_BYTES,
            allow_leading_orphan_for_gen: None,
        }
    }
}

impl WalReplayOptions {
    /// Enables or disables strict zero-padding verification.
    #[must_use]
    pub const fn with_verify_zero_padding(mut self, verify_zero_padding: bool) -> Self {
        self.verify_zero_padding = verify_zero_padding;
        self
    }

    /// Overrides the maximum allowed single-frame size in bytes.
    #[must_use]
    pub const fn with_max_frame_bytes(mut self, max_frame_bytes: usize) -> Self {
        self.max_frame_bytes = max_frame_bytes;
        self
    }

    /// Overrides the maximum allowed reassembled `CONTINUATION` payload size in bytes.
    #[must_use]
    pub const fn with_max_continuation_bytes(mut self, max_continuation_bytes: usize) -> Self {
        self.max_continuation_bytes = max_continuation_bytes;
        self
    }

    /// Allows skipping a valid leading orphan `CONT_MID`/`CONT_END` chain at offset 0 ONLY when
    /// the first retained segment's generation equals `expected_gen` (`commit.min_wal_gen > 1`).
    #[must_use]
    pub const fn with_allow_leading_orphan_for_gen(mut self, expected_gen: Option<u64>) -> Self {
        self.allow_leading_orphan_for_gen = expected_gen;
        self
    }
}

/// Builds the standard [`WalReplayOptions`] for a shard whose durable commit carries `min_wal_gen`.
#[must_use]
pub const fn replay_options_for_commit(min_wal_gen: u64) -> WalReplayOptions {
    let allow = if min_wal_gen > 1 {
        Some(min_wal_gen)
    } else {
        None
    };
    WalReplayOptions {
        verify_zero_padding: true,
        max_frame_bytes: DEFAULT_WAL_SEGMENT_SIZE as usize,
        max_continuation_bytes: MAX_CONTINUATION_PAYLOAD_BYTES,
        allow_leading_orphan_for_gen: allow,
    }
}

/// Checks that `sorted_seqs` contains no missing sequence number strictly after
/// `after_checkpoint`. Returns `Some((missing_start, missing_end_inclusive))` on the first hole.
///
/// Duplicate sequence numbers are ignored (WAL replay deduplicates them).
pub fn find_seq_hole(
    after_checkpoint: i64,
    sorted_seqs: impl IntoIterator<Item = i64>,
) -> Option<(i64, i64)> {
    let mut expected = after_checkpoint.checked_add(1)?;
    for seq in sorted_seqs {
        if seq < expected {
            continue;
        }
        if seq > expected {
            return Some((expected, seq - 1));
        }
        expected = seq.checked_add(1)?;
    }
    None
}

/// Fatal caller or underlying I/O error returned during WAL replay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WalReplayError {
    /// Caller presented WAL segments out of strictly ascending `wal_gen` order.
    NonAscendingWalGen {
        /// Previous segment generation processed.
        previous: u64,
        /// Out-of-order or duplicate segment generation supplied.
        found: u64,
    },
    /// Underlying `Read` or [`RandomReadWrite`] I/O failure.
    Io {
        /// Segment generation being read.
        wal_gen: u64,
        /// Byte offset where the I/O failure occurred.
        offset: u64,
        /// Diagnostic error message.
        reason: String,
    },
}

impl fmt::Display for WalReplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonAscendingWalGen { previous, found } => write!(
                f,
                "WAL segments must be replayed in strictly ascending wal_gen order (previous {previous}, found {found})"
            ),
            Self::Io {
                wal_gen,
                offset,
                reason,
            } => write!(
                f,
                "I/O error while replaying WAL gen {wal_gen} at offset {offset}: {reason}"
            ),
        }
    }
}

impl Error for WalReplayError {}

impl From<WalReplayError> for QuorixError {
    fn from(err: WalReplayError) -> Self {
        match err {
            WalReplayError::NonAscendingWalGen { .. } => Self::IllegalArgument {
                reason: err.to_string(),
            },
            WalReplayError::Io { .. } => Self::Io {
                reason: err.to_string(),
                caused_by: None,
            },
        }
    }
}

/// Reason why WAL replay stopped or discarded an uncommitted tail/chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TruncationReason {
    /// Frame ended before its 40-byte header or full 4KB-aligned `frame_bytes`.
    TruncatedFrame {
        /// Bytes required.
        expected: usize,
        /// Bytes available.
        available: usize,
    },
    /// Frame magic bytes did not match `*b"QWAL"`.
    BadMagic {
        /// Invalid magic bytes observed.
        found: [u8; 4],
    },
    /// Header CRC32C mismatch over bytes `0..32`.
    HeaderCrcMismatch {
        /// Stored checksum.
        expected: u32,
        /// Recomputed checksum.
        actual: u32,
    },
    /// Header `reserved` or `pad` fields were non-zero.
    NonZeroHeaderReserved {
        /// Value of `reserved`.
        reserved: u16,
        /// Value of `pad`.
        pad: u32,
    },
    /// Header flags contained undefined bits.
    UnknownFlags {
        /// Raw flags field.
        flags: u16,
    },
    /// Header flags set multiple mutually exclusive continuation bits.
    ConflictingContinuationFlags {
        /// Raw flags field.
        flags: u16,
    },
    /// Header set `FLAG_COMP`, which is not supported by the replay/decoder.
    UnsupportedCompression,
    /// Decoded `frame_bytes` exceeded [`WalReplayOptions::max_frame_bytes`].
    FrameTooLarge {
        /// Frame size declared by the header.
        frame_bytes: usize,
        /// Configured maximum frame size.
        max_frame_bytes: usize,
    },
    /// Non-zero byte detected in the frame zero-padding region.
    NonZeroPadding {
        /// Relative offset within the frame.
        offset: usize,
    },
    /// Contextual `frame_xxh3_64` trailer mismatch (corruption, torn sector, or recycled segment).
    TrailerChecksumMismatch {
        /// Stored trailing checksum.
        expected: u64,
        /// Recomputed contextual checksum.
        actual: u64,
    },
    /// Frame LSN failed strict monotonicity (`<= previous` or gap inside continuation chain).
    NonMonotonicLsn {
        /// Previous valid LSN.
        previous: u64,
        /// LSN observed in the rejected frame.
        found: u64,
    },
    /// Primary term regressed or changed mid-`CONTINUATION`.
    NonMonotonicTerm {
        /// Previous valid term.
        previous: u64,
        /// Term observed in the rejected frame.
        found: u64,
    },
    /// Invalid continuation state transition (e.g., orphan `CONT_MID` or `CONT_START -> Standalone`).
    InvalidContinuationTransition {
        /// Expected continuation kind description.
        expected: &'static str,
        /// Observed continuation kind.
        found: ContinuationKind,
    },
    /// A `CONT_MID` or `CONT_END` frame carried a non-zero `record_count`.
    ContinuationRecordCountNonZero {
        /// Fragment continuation kind.
        kind: ContinuationKind,
        /// Invalid non-zero record count.
        record_count: u32,
    },
    /// Reassembled `CONTINUATION` payload exceeded [`WalReplayOptions::max_continuation_bytes`].
    ContinuationPayloadLimitExceeded {
        /// Accumulated payload byte length that tripped the limit.
        accumulated: usize,
        /// Configured maximum continuation byte length.
        max_bytes: usize,
    },
    /// Record payload failed structural decoding after frame integrity checks passed.
    CorruptRecordPayload {
        /// Decoder error message.
        reason: String,
    },
    /// Replay ended while a `CONTINUATION` chain was still missing `CONT_END`.
    IncompleteContinuationChain {
        /// Segment generation containing `CONT_START`.
        start_wal_gen: u64,
        /// Byte offset of `CONT_START`.
        start_offset: u64,
        /// Number of buffered continuation fragments atomically discarded.
        discarded_frames: usize,
    },
}

impl TruncationReason {
    fn from_codec_error(err: WalCodecError) -> Self {
        match err {
            WalCodecError::TruncatedFrame {
                expected,
                available,
            } => Self::TruncatedFrame {
                expected,
                available,
            },
            WalCodecError::BadMagic { found } => Self::BadMagic { found },
            WalCodecError::HeaderCrcMismatch { expected, actual } => {
                Self::HeaderCrcMismatch { expected, actual }
            }
            WalCodecError::NonZeroHeaderReserved { reserved, pad } => {
                Self::NonZeroHeaderReserved { reserved, pad }
            }
            WalCodecError::UnknownFlags { flags } => Self::UnknownFlags { flags },
            WalCodecError::ConflictingContinuationFlags { flags } => {
                Self::ConflictingContinuationFlags { flags }
            }
            WalCodecError::UnsupportedCompression => Self::UnsupportedCompression,
            WalCodecError::NonZeroPadding { offset } => Self::NonZeroPadding { offset },
            WalCodecError::TrailerChecksumMismatch { expected, actual } => {
                Self::TrailerChecksumMismatch { expected, actual }
            }
            other => Self::CorruptRecordPayload {
                reason: other.to_string(),
            },
        }
    }
}

impl fmt::Display for TruncationReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedFrame {
                expected,
                available,
            } => write!(
                f,
                "truncated WAL frame: expected {expected} bytes, got {available}"
            ),
            Self::BadMagic { found } => write!(f, "invalid WAL frame magic {found:02x?}"),
            Self::HeaderCrcMismatch { expected, actual } => write!(
                f,
                "WAL header CRC32C mismatch: stored {expected:#010x}, computed {actual:#010x}"
            ),
            Self::NonZeroHeaderReserved { reserved, pad } => write!(
                f,
                "non-zero WAL header reserved/pad fields: reserved={reserved:#x}, pad={pad:#x}"
            ),
            Self::UnknownFlags { flags } => write!(f, "unknown WAL frame flags {flags:#06x}"),
            Self::ConflictingContinuationFlags { flags } => {
                write!(f, "conflicting WAL continuation flags {flags:#06x}")
            }
            Self::UnsupportedCompression => {
                f.write_str("WAL frame compression (FLAG_COMP) is not supported yet")
            }
            Self::FrameTooLarge {
                frame_bytes,
                max_frame_bytes,
            } => write!(
                f,
                "WAL frame size {frame_bytes} exceeds max_frame_bytes {max_frame_bytes}"
            ),
            Self::NonZeroPadding { offset } => {
                write!(f, "non-zero WAL frame padding at byte offset {offset}")
            }
            Self::TrailerChecksumMismatch { expected, actual } => write!(
                f,
                "WAL trailer XXH3-64 mismatch: stored {expected:#018x}, computed {actual:#018x}"
            ),
            Self::NonMonotonicLsn { previous, found } => write!(
                f,
                "non-monotonic WAL LSN: previous {previous}, found {found}"
            ),
            Self::NonMonotonicTerm { previous, found } => write!(
                f,
                "invalid WAL term transition: previous {previous}, found {found}"
            ),
            Self::InvalidContinuationTransition { expected, found } => write!(
                f,
                "invalid WAL continuation transition: expected {expected}, found {found:?}"
            ),
            Self::ContinuationRecordCountNonZero { kind, record_count } => write!(
                f,
                "continuation frame {kind:?} must have record_count=0, found {record_count}"
            ),
            Self::ContinuationPayloadLimitExceeded {
                accumulated,
                max_bytes,
            } => write!(
                f,
                "continuation payload size {accumulated} exceeds limit {max_bytes} bytes"
            ),
            Self::CorruptRecordPayload { reason } => {
                write!(f, "corrupt WAL record payload: {reason}")
            }
            Self::IncompleteContinuationChain {
                start_wal_gen,
                start_offset,
                discarded_frames,
            } => write!(
                f,
                "incomplete continuation chain starting at gen {start_wal_gen} offset {start_offset}: discarded {discarded_frames} frames"
            ),
        }
    }
}

/// Location and cause of a WAL replay truncation event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalTruncation {
    /// Segment generation where truncation or incomplete chain started.
    pub wal_gen: u64,
    /// Byte offset inside `wal_gen` where valid replay stopped.
    pub offset: u64,
    /// Specific failure reason.
    pub reason: TruncationReason,
    /// `true` when this truncation represents interior corruption or a structural protocol error
    /// (including any cut followed by a valid frame of the same generation at a higher LSN).
    /// `false` only for a torn tail at the end of a segment with no valid same-generation frame
    /// following it.
    pub is_interior_corruption: bool,
    /// Last valid committed LSN before this truncation, if any.
    pub last_valid_lsn: Option<u64>,
    /// LSN of the next valid same-generation frame found after `offset`, when probed.
    pub next_valid_lsn: Option<u64>,
    /// Non-zero bytes dropped from `offset` to the end of the written segment region.
    pub dropped_bytes: u64,
}

impl WalTruncation {
    /// Returns `true` when this stop is only a torn tail at the end of the segment.
    #[must_use]
    pub const fn is_torn_tail(&self) -> bool {
        !self.is_interior_corruption
    }
}

impl TruncationReason {
    /// Returns `true` when this reason is always structural/interior corruption rather than a
    /// possible torn write at the end of a segment.
    #[must_use]
    pub const fn is_always_interior(&self) -> bool {
        matches!(
            self,
            Self::UnsupportedCompression
                | Self::NonMonotonicLsn { .. }
                | Self::NonMonotonicTerm { .. }
                | Self::InvalidContinuationTransition { .. }
                | Self::ContinuationRecordCountNonZero { .. }
                | Self::ContinuationPayloadLimitExceeded { .. }
                | Self::CorruptRecordPayload { .. }
                | Self::IncompleteContinuationChain { .. }
        )
    }
}

/// Per-segment replay summary returned inside [`WalReplayResult`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentReplayReport {
    /// Segment generation number.
    pub wal_gen: u64,
    /// Exact byte offset up to which committed entries in this segment remain valid.
    pub valid_tail_offset: u64,
    /// Number of committed frames belonging to this segment.
    pub valid_frames: usize,
    /// `true` when scanning stopped cleanly at a zeroed magic tail.
    pub reached_zero_tail: bool,
    /// Truncation or recycled-tail stop recorded for this segment, if any.
    pub truncation: Option<WalTruncation>,
}

/// Committed logical entry recovered from either a standalone frame or a complete `CONTINUATION` chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayedEntry {
    /// Segment generation containing the first frame of this entry.
    pub start_wal_gen: u64,
    /// Frame offset of the first frame inside `start_wal_gen`.
    pub start_frame_offset: u64,
    /// Segment generation containing the final frame of this entry.
    pub end_wal_gen: u64,
    /// Frame offset of the final frame inside `end_wal_gen`.
    pub end_frame_offset: u64,
    /// LSN of the first frame of this entry.
    pub start_lsn: u64,
    /// LSN of the final frame of this entry.
    pub end_lsn: u64,
    /// Primary term recorded on this entry.
    pub term: u64,
    /// Number of physical frames comprising this entry (`1` for standalone, `>= 2` for continuations).
    pub frame_count: usize,
    /// Decoded records belonging to this entry.
    pub records: Vec<WalRecord>,
}

/// Torn or unconfirmed tail range that recovery must durably zero and `fsync` before accepting
/// new writes, so the same tail is never re-judged across restarts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalTornTail {
    /// Segment generation containing the torn tail.
    pub wal_gen: u64,
    /// Block-aligned starting offset to zero through the end of the segment.
    pub offset: u64,
    /// Non-zero bytes observed at or after `offset`.
    pub dropped_bytes: u64,
    /// Original truncation reason.
    pub reason: TruncationReason,
}

/// Aggregated result returned by [`WalReplayReader::finish`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalReplayResult {
    /// All committed entries recovered in strict LSN order.
    pub entries: Vec<ReplayedEntry>,
    /// Per-segment reports in ascending `wal_gen` order.
    pub segments: Vec<SegmentReplayReport>,
    /// Highest committed LSN recovered, if any.
    pub last_lsn: Option<u64>,
    /// Primary term of the last committed entry, if any.
    pub last_term: Option<u64>,
    /// Top-level truncation event, if replay stopped on corruption or an incomplete chain.
    pub truncation: Option<WalTruncation>,
    /// Torn/unconfirmed tail ranges accepted as non-corrupt that must be durably zeroed before
    /// the next write is accepted (includes tails bridged cleanly into a newer generation).
    pub torn_tails: Vec<WalTornTail>,
    /// `true` when replay hit EOF cleanly after stopping at a recycled prior-generation frame
    /// (same-segment `TrailerChecksumMismatch` with `lsn <= committed_lsn`) on the final segment.
    pub recycled_stale_tail_at_eof: bool,
    /// Total continuation fragments atomically discarded due to truncation or missing `CONT_END`.
    pub discarded_continuation_frames: usize,
    /// Number of valid leading orphan `CONT_MID`/`CONT_END` frames skipped at offset 0 of the
    /// first retained segment (legacy 1.0–1.2.1 directories).
    pub skipped_leading_orphan_frames: usize,
    /// Inclusive `(first_lsn, last_lsn)` range of skipped leading orphan frames, if any.
    pub skipped_leading_orphan_lsn_range: Option<(u64, u64)>,
}

impl WalReplayResult {
    /// Iterates over all recovered [`WalRecord`] values in commit order.
    pub fn records(&self) -> impl Iterator<Item = &WalRecord> {
        self.entries.iter().flat_map(|entry| entry.records.iter())
    }

    /// Consumes this result and flattens all recovered [`WalRecord`] values into a `Vec`.
    #[must_use]
    pub fn into_records(self) -> Vec<WalRecord> {
        self.entries
            .into_iter()
            .flat_map(|entry| entry.records)
            .collect()
    }

    /// Looks up the committed `valid_tail_offset` for `wal_gen`.
    #[must_use]
    pub fn valid_tail_offset(&self, wal_gen: u64) -> Option<u64> {
        self.segments
            .iter()
            .find(|seg| seg.wal_gen == wal_gen)
            .map(|seg| seg.valid_tail_offset)
    }

    /// Returns `true` when replay finished with no truncation and zero discarded frames.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.truncation.is_none() && self.discarded_continuation_frames == 0
    }

    /// Returns `true` when replay is clean or stopped only at a stale recycled-segment trailer
    /// mismatch on the final segment with zero discarded continuation frames.
    #[must_use]
    pub fn is_clean_or_recycled_eof(&self) -> bool {
        self.is_clean()
            || (self.discarded_continuation_frames == 0 && self.recycled_stale_tail_at_eof)
    }
}

struct PendingContinuation {
    start_wal_gen: u64,
    start_frame_offset: u64,
    start_seg_idx: usize,
    start_lsn: u64,
    last_lsn: u64,
    term: u64,
    expected_record_count: u32,
    frame_count: usize,
    payload: Vec<u8>,
    /// Tentative `(segment_index, new_valid_tail_offset, added_valid_frames)` deltas applied
    /// atomically only once `CONT_END` validates and decodes cleanly.
    segment_deltas: Vec<(usize, u64, usize)>,
    /// First fragment offset inside every `wal_gen` touched by this chain so cleanup clears
    /// intermediate generations of an unfinished multi-file chain (not only start and end).
    gen_first_offset: Vec<(u64, u64)>,
}

impl PendingContinuation {
    fn record_frame_delta(
        &mut self,
        wal_gen: u64,
        frame_offset: u64,
        seg_idx: usize,
        new_tail_offset: u64,
    ) {
        if self
            .gen_first_offset
            .last()
            .is_none_or(|(g, _)| *g != wal_gen)
        {
            self.gen_first_offset.push((wal_gen, frame_offset));
        }
        if let Some((last_idx, tail, frames)) = self.segment_deltas.last_mut()
            && *last_idx == seg_idx
        {
            *tail = new_tail_offset;
            *frames += 1;
            return;
        }
        self.segment_deltas.push((seg_idx, new_tail_offset, 1));
    }
}

struct PendingCut {
    wal_gen: u64,
    seg_idx: usize,
    offset: u64,
    trunc: WalTruncation,
    /// `true` when the cut came from an unclosed continuation chain or trailing orphan
    /// `CONT_MID`/`CONT_END` fragment, so later orphan continuation fragments with no
    /// `Standalone`/`CONT_START` behind them are discarded rather than treated as corruption.
    allow_trailing_orphan_cont: bool,
    /// `true` when the cut originated from a `TrailerChecksumMismatch` with `lsn <= committed_lsn`.
    is_recycled_trailer_mismatch: bool,
    /// Additional tails in later segments (e.g. an unclosed chain crossing a file boundary or a
    /// trailing orphan continuation segment) to zero durably if bridged or finished as torn.
    extra_tails: Vec<WalTornTail>,
}

#[derive(Debug, Default)]
struct ProbeOutcome {
    dropped_bytes: u64,
    /// First intact same-generation frame found at `probe >= offset + WAL_BLOCK_SIZE`.
    first_intact: Option<(u64, ContinuationKind)>,
    /// First intact `Standalone` or `CONT_START` frame found anywhere after `offset`.
    first_complete_start_lsn: Option<u64>,
    /// `true` when any byte at or after `offset` was non-zero.
    saw_nonzero: bool,
}

enum FrameStep {
    Continue,
    Stop {
        reason: TruncationReason,
        is_recycled_trailer: bool,
        allow_trailing_orphan_cont: bool,
    },
    /// A `pending_cut` from an earlier segment was promoted to interior corruption and replay halted.
    PromotedHardStop,
}

fn slice_has_nonzero(bytes: &[u8]) -> bool {
    let (chunks, remainder) = bytes.as_chunks::<8>();
    chunks.iter().any(|&arr| u64::from_ne_bytes(arr) != 0) || remainder.iter().any(|&b| b != 0)
}

/// Incremental crash-safe WAL replay reader across ascending `wal_gen` segments.
pub struct WalReplayReader {
    shard_uuid: [u8; 16],
    options: WalReplayOptions,
    last_wal_gen: Option<u64>,
    committed_lsn: Option<u64>,
    committed_term: Option<u64>,
    entries: Vec<ReplayedEntry>,
    segments: Vec<SegmentReplayReport>,
    truncation: Option<WalTruncation>,
    torn_tails: Vec<WalTornTail>,
    pending_cut: Option<PendingCut>,
    discarded_continuation_frames: usize,
    skipping_leading_orphan_chain: Option<(u64, u64)>,
    skipped_leading_orphan_frames: usize,
    skipped_leading_orphan_lsn_range: Option<(u64, u64)>,
    halted: bool,
    pending: Option<PendingContinuation>,
}

impl WalReplayReader {
    /// Creates a new replay reader with default [`WalReplayOptions`].
    #[must_use]
    pub fn new(shard_uuid: [u8; 16]) -> Self {
        Self::with_options(shard_uuid, WalReplayOptions::default())
    }

    /// Creates a new replay reader with custom [`WalReplayOptions`].
    #[must_use]
    pub fn with_options(shard_uuid: [u8; 16], options: WalReplayOptions) -> Self {
        Self {
            shard_uuid,
            options,
            last_wal_gen: None,
            committed_lsn: None,
            committed_term: None,
            entries: Vec::new(),
            segments: Vec::new(),
            truncation: None,
            torn_tails: Vec::new(),
            pending_cut: None,
            discarded_continuation_frames: 0,
            skipping_leading_orphan_chain: None,
            skipped_leading_orphan_frames: 0,
            skipped_leading_orphan_lsn_range: None,
            halted: false,
            pending: None,
        }
    }

    /// Expected next LSN when bridging across a cut into a subsequent generation.
    fn expected_next_lsn(&self) -> Option<u64> {
        match self.committed_lsn {
            Some(lsn) => lsn.checked_add(1),
            None if self.options.allow_leading_orphan_for_gen.is_none() => Some(1),
            None => None,
        }
    }

    /// Replays a single WAL segment from an in-memory byte slice.
    pub fn replay_segment_slice(
        &mut self,
        wal_gen: u64,
        data: &[u8],
    ) -> Result<(), WalReplayError> {
        let seg_idx = self.begin_segment(wal_gen)?;
        if self.halted {
            return Ok(());
        }

        let mut offset = 0u64;
        let mut stop_at: Option<(u64, TruncationReason, bool, bool)> = None;
        while (offset as usize) < data.len() {
            let sub = &data[offset as usize..];
            let header = match WalFrameHeader::from_bytes(sub) {
                Ok(hdr) => hdr,
                Err(WalCodecError::ZeroTail) => {
                    let probe = self.probe_segment_slice(wal_gen, offset, data, true);
                    self.handle_zero_tail(seg_idx, wal_gen, offset, probe);
                    break;
                }
                Err(err) => {
                    stop_at = Some((
                        offset,
                        TruncationReason::from_codec_error(err),
                        false,
                        false,
                    ));
                    break;
                }
            };

            let layout = match self.validate_frame_layout(header) {
                Ok(layout) => layout,
                Err(reason) => {
                    stop_at = Some((offset, reason, false, false));
                    break;
                }
            };

            match self.process_frame_slice(seg_idx, wal_gen, offset, header, layout, sub) {
                FrameStep::Continue => offset += layout.frame_bytes as u64,
                FrameStep::Stop {
                    reason,
                    is_recycled_trailer,
                    allow_trailing_orphan_cont,
                } => {
                    stop_at = Some((
                        offset,
                        reason,
                        is_recycled_trailer,
                        allow_trailing_orphan_cont,
                    ));
                    break;
                }
                FrameStep::PromotedHardStop => return Ok(()),
            }
        }

        if let Some((cut_off, reason, is_recycled_trailer, allow_orphan)) = stop_at {
            let probe = self.probe_segment_slice(wal_gen, cut_off, data, false);
            self.finalize_segment_cut(
                seg_idx,
                wal_gen,
                cut_off,
                reason,
                is_recycled_trailer,
                allow_orphan,
                probe,
            );
        }

        Ok(())
    }

    /// Replays a single WAL segment from any synchronous [`Read`] stream.
    pub fn replay_segment_reader<R: Read>(
        &mut self,
        wal_gen: u64,
        reader: &mut R,
    ) -> Result<(), WalReplayError> {
        let seg_idx = self.begin_segment(wal_gen)?;
        if self.halted {
            return Ok(());
        }

        let mut offset = 0u64;
        let mut header_block = vec![0u8; WAL_BLOCK_SIZE];
        let mut stop_at: Option<(u64, usize, TruncationReason, bool, bool)> = None;
        loop {
            let got =
                read_full_or_eof(reader, &mut header_block).map_err(|err| WalReplayError::Io {
                    wal_gen,
                    offset,
                    reason: err.to_string(),
                })?;
            if got == 0 {
                break;
            }

            let header = match WalFrameHeader::from_bytes(&header_block[..got]) {
                Ok(hdr) => hdr,
                Err(WalCodecError::ZeroTail) => {
                    let probe = self.probe_segment_reader(
                        wal_gen,
                        offset,
                        got,
                        &header_block[..got],
                        reader,
                        true,
                    )?;
                    self.handle_zero_tail(seg_idx, wal_gen, offset, probe);
                    break;
                }
                Err(err) => {
                    stop_at = Some((
                        offset,
                        got,
                        TruncationReason::from_codec_error(err),
                        false,
                        false,
                    ));
                    break;
                }
            };

            let layout = match self.validate_frame_layout(header) {
                Ok(layout) => layout,
                Err(reason) => {
                    stop_at = Some((offset, got, reason, false, false));
                    break;
                }
            };

            if got < WAL_BLOCK_SIZE {
                stop_at = Some((
                    offset,
                    got,
                    TruncationReason::TruncatedFrame {
                        expected: layout.frame_bytes,
                        available: got,
                    },
                    false,
                    false,
                ));
                break;
            }

            let (step, consumed) =
                if layout.frame_bytes == WAL_BLOCK_SIZE {
                    (
                        self.process_frame_slice(
                            seg_idx,
                            wal_gen,
                            offset,
                            header,
                            layout,
                            &header_block,
                        ),
                        WAL_BLOCK_SIZE,
                    )
                } else {
                    let mut frame_buf = vec![0u8; layout.frame_bytes];
                    frame_buf[..WAL_BLOCK_SIZE].copy_from_slice(&header_block);
                    let rem_got = read_full_or_eof(reader, &mut frame_buf[WAL_BLOCK_SIZE..])
                        .map_err(|err| WalReplayError::Io {
                            wal_gen,
                            offset: offset + WAL_BLOCK_SIZE as u64,
                            reason: err.to_string(),
                        })?;
                    let available = WAL_BLOCK_SIZE + rem_got;
                    if available < layout.frame_bytes {
                        (
                            FrameStep::Stop {
                                reason: TruncationReason::TruncatedFrame {
                                    expected: layout.frame_bytes,
                                    available,
                                },
                                is_recycled_trailer: false,
                                allow_trailing_orphan_cont: false,
                            },
                            available,
                        )
                    } else {
                        (
                            self.process_frame_slice(
                                seg_idx, wal_gen, offset, header, layout, &frame_buf,
                            ),
                            layout.frame_bytes,
                        )
                    }
                };

            match step {
                FrameStep::Continue => offset += layout.frame_bytes as u64,
                FrameStep::Stop {
                    reason,
                    is_recycled_trailer,
                    allow_trailing_orphan_cont,
                } => {
                    stop_at = Some((
                        offset,
                        consumed,
                        reason,
                        is_recycled_trailer,
                        allow_trailing_orphan_cont,
                    ));
                    break;
                }
                FrameStep::PromotedHardStop => return Ok(()),
            }
        }

        if let Some((cut_off, consumed, reason, is_recycled_trailer, allow_orphan)) = stop_at {
            let probe =
                self.probe_segment_reader(wal_gen, cut_off, consumed, &[], reader, false)?;
            self.finalize_segment_cut(
                seg_idx,
                wal_gen,
                cut_off,
                reason,
                is_recycled_trailer,
                allow_orphan,
                probe,
            );
        }

        Ok(())
    }

    /// Replays a single WAL segment from an async [`RandomReadWrite`] file via [`AlignedBufPool`].
    pub async fn replay_segment_file<F: RandomReadWrite>(
        &mut self,
        wal_gen: u64,
        file: &F,
        pool: &Arc<AlignedBufPool>,
    ) -> Result<(), WalReplayError> {
        let seg_idx = self.begin_segment(wal_gen)?;
        if self.halted {
            return Ok(());
        }

        let file_len = file.len().await.map_err(|err| WalReplayError::Io {
            wal_gen,
            offset: 0,
            reason: err.to_string(),
        })?;

        let mut offset = 0u64;
        let mut stop_at: Option<(u64, TruncationReason, bool, bool)> = None;
        while offset < file_len {
            let remaining = file_len - offset;
            let header_target = remaining.min(WAL_BLOCK_SIZE as u64) as usize;
            let header_buf =
                read_file_into_aligned_buf(file, pool, wal_gen, offset, header_target).await?;
            let got = header_buf.len();
            if got == 0 {
                break;
            }

            let header = match WalFrameHeader::from_bytes(&header_buf[..got]) {
                Ok(hdr) => hdr,
                Err(WalCodecError::ZeroTail) => {
                    let probe = self
                        .probe_segment_file(wal_gen, offset, file, file_len, pool, true)
                        .await?;
                    self.handle_zero_tail(seg_idx, wal_gen, offset, probe);
                    break;
                }
                Err(err) => {
                    stop_at = Some((
                        offset,
                        TruncationReason::from_codec_error(err),
                        false,
                        false,
                    ));
                    break;
                }
            };

            let layout = match self.validate_frame_layout(header) {
                Ok(layout) => layout,
                Err(reason) => {
                    stop_at = Some((offset, reason, false, false));
                    break;
                }
            };

            if got < WAL_BLOCK_SIZE {
                stop_at = Some((
                    offset,
                    TruncationReason::TruncatedFrame {
                        expected: layout.frame_bytes,
                        available: got,
                    },
                    false,
                    false,
                ));
                break;
            }

            let step = if layout.frame_bytes == WAL_BLOCK_SIZE {
                self.process_frame_slice(seg_idx, wal_gen, offset, header, layout, &header_buf)
            } else {
                let mut frame_buf = vec![0u8; layout.frame_bytes];
                frame_buf[..WAL_BLOCK_SIZE].copy_from_slice(&header_buf);
                drop(header_buf);

                let rem_needed = layout.frame_bytes - WAL_BLOCK_SIZE;
                let rem_got = read_file_into_slice(
                    file,
                    pool,
                    wal_gen,
                    offset + WAL_BLOCK_SIZE as u64,
                    &mut frame_buf[WAL_BLOCK_SIZE..],
                    rem_needed,
                )
                .await?;
                let available = WAL_BLOCK_SIZE + rem_got;
                if available < layout.frame_bytes {
                    FrameStep::Stop {
                        reason: TruncationReason::TruncatedFrame {
                            expected: layout.frame_bytes,
                            available,
                        },
                        is_recycled_trailer: false,
                        allow_trailing_orphan_cont: false,
                    }
                } else {
                    self.process_frame_slice(seg_idx, wal_gen, offset, header, layout, &frame_buf)
                }
            };

            match step {
                FrameStep::Continue => offset += layout.frame_bytes as u64,
                FrameStep::Stop {
                    reason,
                    is_recycled_trailer,
                    allow_trailing_orphan_cont,
                } => {
                    stop_at = Some((
                        offset,
                        reason,
                        is_recycled_trailer,
                        allow_trailing_orphan_cont,
                    ));
                    break;
                }
                FrameStep::PromotedHardStop => return Ok(()),
            }
        }

        if let Some((cut_off, reason, is_recycled_trailer, allow_orphan)) = stop_at {
            let probe = self
                .probe_segment_file(wal_gen, cut_off, file, file_len, pool, false)
                .await?;
            self.finalize_segment_cut(
                seg_idx,
                wal_gen,
                cut_off,
                reason,
                is_recycled_trailer,
                allow_orphan,
                probe,
            );
        }

        Ok(())
    }

    /// Finalizes replay, atomically discarding any incomplete `CONTINUATION` chain lacking `CONT_END`.
    #[must_use]
    pub fn finish(mut self) -> WalReplayResult {
        if let Some((last_lsn, _term)) = self.skipping_leading_orphan_chain.take() {
            let start_wal_gen = self.segments.first().map_or(0, |s| s.wal_gen);
            let incomplete = WalTruncation {
                wal_gen: start_wal_gen,
                offset: 0,
                reason: TruncationReason::IncompleteContinuationChain {
                    start_wal_gen,
                    start_offset: 0,
                    discarded_frames: self.skipped_leading_orphan_frames,
                },
                is_interior_corruption: true,
                last_valid_lsn: Some(last_lsn),
                next_valid_lsn: None,
                dropped_bytes: 0,
            };
            if let Some(seg) = self.segments.first_mut() {
                seg.truncation.get_or_insert_with(|| incomplete.clone());
            }
            self.truncation.get_or_insert(incomplete);
        }

        if let Some(chain) = self.pending.take() {
            self.discarded_continuation_frames += chain.frame_count;
            let is_interior = self
                .truncation
                .as_ref()
                .is_some_and(|t| t.is_interior_corruption);
            let incomplete = WalTruncation {
                wal_gen: chain.start_wal_gen,
                offset: chain.start_frame_offset,
                reason: TruncationReason::IncompleteContinuationChain {
                    start_wal_gen: chain.start_wal_gen,
                    start_offset: chain.start_frame_offset,
                    discarded_frames: chain.frame_count,
                },
                is_interior_corruption: is_interior,
                last_valid_lsn: self.committed_lsn,
                next_valid_lsn: None,
                dropped_bytes: 0,
            };
            if !is_interior {
                for (g, off) in chain.gen_first_offset {
                    self.push_torn_tail(WalTornTail {
                        wal_gen: g,
                        offset: off,
                        dropped_bytes: 0,
                        reason: incomplete.reason.clone(),
                    });
                }
            }
            self.segments[chain.start_seg_idx]
                .truncation
                .get_or_insert_with(|| incomplete.clone());
            self.truncation.get_or_insert(incomplete);
        }

        let mut recycled_stale_tail_at_eof = false;
        if let Some(cut) = self.pending_cut.take() {
            if !cut.trunc.is_interior_corruption {
                recycled_stale_tail_at_eof = cut.is_recycled_trailer_mismatch;
                self.push_torn_tail(WalTornTail {
                    wal_gen: cut.wal_gen,
                    offset: cut.offset,
                    dropped_bytes: cut.trunc.dropped_bytes,
                    reason: cut.trunc.reason.clone(),
                });
                for extra in cut.extra_tails {
                    self.push_torn_tail(extra);
                }
            }
            self.truncation.get_or_insert(cut.trunc);
        }

        if self.truncation.is_none()
            && let Some(last_seg) = self.segments.last()
            && let Some(seg_trunc) = &last_seg.truncation
        {
            self.truncation = Some(seg_trunc.clone());
        }

        WalReplayResult {
            entries: self.entries,
            segments: self.segments,
            last_lsn: self.committed_lsn,
            last_term: self.committed_term,
            truncation: self.truncation,
            torn_tails: self.torn_tails,
            recycled_stale_tail_at_eof,
            discarded_continuation_frames: self.discarded_continuation_frames,
            skipped_leading_orphan_frames: self.skipped_leading_orphan_frames,
            skipped_leading_orphan_lsn_range: self.skipped_leading_orphan_lsn_range,
        }
    }

    fn push_torn_tail(&mut self, tail: WalTornTail) {
        if let Some(existing) = self
            .torn_tails
            .iter_mut()
            .find(|t| t.wal_gen == tail.wal_gen)
        {
            if tail.offset < existing.offset {
                *existing = tail;
            }
        } else {
            self.torn_tails.push(tail);
        }
    }

    fn begin_segment(&mut self, wal_gen: u64) -> Result<usize, WalReplayError> {
        if let Some(previous) = self.last_wal_gen
            && wal_gen <= previous
        {
            return Err(WalReplayError::NonAscendingWalGen {
                previous,
                found: wal_gen,
            });
        }
        self.last_wal_gen = Some(wal_gen);
        let seg_idx = self.segments.len();
        self.segments.push(SegmentReplayReport {
            wal_gen,
            valid_tail_offset: 0,
            valid_frames: 0,
            reached_zero_tail: false,
            truncation: None,
        });
        Ok(seg_idx)
    }

    fn validate_frame_layout(
        &self,
        header: WalFrameHeader,
    ) -> Result<WalFrameLayout, TruncationReason> {
        let layout = header
            .layout()
            .map_err(TruncationReason::from_codec_error)?;
        if layout.frame_bytes > self.options.max_frame_bytes {
            return Err(TruncationReason::FrameTooLarge {
                frame_bytes: layout.frame_bytes,
                max_frame_bytes: self.options.max_frame_bytes,
            });
        }
        Ok(layout)
    }

    fn promote_pending_cut(&mut self, next_valid_lsn: Option<u64>) {
        if let Some(mut cut) = self.pending_cut.take() {
            cut.trunc.is_interior_corruption = true;
            if next_valid_lsn.is_some() {
                cut.trunc.next_valid_lsn = next_valid_lsn;
            }
            if let Some(seg_trunc) = self.segments[cut.seg_idx].truncation.as_mut()
                && seg_trunc.wal_gen == cut.wal_gen
                && seg_trunc.offset == cut.offset
            {
                seg_trunc.is_interior_corruption = true;
                if next_valid_lsn.is_some() {
                    seg_trunc.next_valid_lsn = next_valid_lsn;
                }
            }
            self.truncation.get_or_insert(cut.trunc);
        }
        self.halted = true;
    }

    fn handle_zero_tail(&mut self, seg_idx: usize, wal_gen: u64, offset: u64, probe: ProbeOutcome) {
        if probe.first_complete_start_lsn.is_some() {
            // A zeroed header followed by an intact Standalone/CONT_START frame in the same
            // segment means data at or before `offset` was lost or corrupted (Finding 3).
            self.finalize_segment_cut(
                seg_idx,
                wal_gen,
                offset,
                TruncationReason::BadMagic { found: [0; 4] },
                false,
                false,
                probe,
            );
            return;
        }
        if let Some((lsn, ContinuationKind::Mid | ContinuationKind::End)) = probe.first_intact
            && lsn > self.committed_lsn.unwrap_or(0)
        {
            // Power loss zeroed an earlier fragment of the last unconfirmed continuation chain.
            self.finalize_segment_cut(
                seg_idx,
                wal_gen,
                offset,
                TruncationReason::BadMagic { found: [0; 4] },
                false,
                true,
                probe,
            );
            return;
        }
        if self.pending.is_some() {
            // Unclosed continuation chain hitting a clean zero tail.
            if let Some(chain) = self.pending.take() {
                self.discarded_continuation_frames += chain.frame_count;
                let reason = TruncationReason::IncompleteContinuationChain {
                    start_wal_gen: chain.start_wal_gen,
                    start_offset: chain.start_frame_offset,
                    discarded_frames: chain.frame_count,
                };
                let trunc = WalTruncation {
                    wal_gen: chain.start_wal_gen,
                    offset: chain.start_frame_offset,
                    reason,
                    is_interior_corruption: false,
                    last_valid_lsn: self.committed_lsn,
                    next_valid_lsn: None,
                    dropped_bytes: 0,
                };
                self.segments[chain.start_seg_idx]
                    .truncation
                    .get_or_insert_with(|| trunc.clone());
                let mut extra_tails = Vec::new();
                for (g, off) in chain.gen_first_offset {
                    if g != chain.start_wal_gen || off != chain.start_frame_offset {
                        extra_tails.push(WalTornTail {
                            wal_gen: g,
                            offset: off,
                            dropped_bytes: 0,
                            reason: trunc.reason.clone(),
                        });
                    }
                }
                if wal_gen != chain.start_wal_gen && probe.saw_nonzero {
                    extra_tails.push(WalTornTail {
                        wal_gen,
                        offset,
                        dropped_bytes: probe.dropped_bytes,
                        reason: trunc.reason.clone(),
                    });
                }
                self.pending_cut = Some(PendingCut {
                    wal_gen: chain.start_wal_gen,
                    seg_idx: chain.start_seg_idx,
                    offset: chain.start_frame_offset,
                    trunc,
                    allow_trailing_orphan_cont: true,
                    is_recycled_trailer_mismatch: false,
                    extra_tails,
                });
            }
            return;
        }
        self.segments[seg_idx].reached_zero_tail = true;
        if let Some(cut) = self.pending_cut.as_mut()
            && probe.saw_nonzero
        {
            cut.extra_tails.push(WalTornTail {
                wal_gen,
                offset,
                dropped_bytes: probe.dropped_bytes,
                reason: cut.trunc.reason.clone(),
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_segment_cut(
        &mut self,
        seg_idx: usize,
        wal_gen: u64,
        offset: u64,
        reason: TruncationReason,
        is_recycled_trailer: bool,
        allow_trailing_orphan_cont: bool,
        probe: ProbeOutcome,
    ) {
        let mut had_unclosed_chain = false;
        let mut chain_tail = None;
        let mut chain_gen_offsets: Vec<(u64, u64)> = Vec::new();
        if let Some(chain) = self.pending.take() {
            self.discarded_continuation_frames += chain.frame_count;
            had_unclosed_chain = true;
            chain_tail = Some(WalTornTail {
                wal_gen: chain.start_wal_gen,
                offset: chain.start_frame_offset,
                dropped_bytes: 0,
                reason: reason.clone(),
            });
            chain_gen_offsets = chain.gen_first_offset;
        }

        let mut is_interior = !allow_trailing_orphan_cont && reason.is_always_interior();
        let mut next_valid_lsn = None;

        if let Some(start_lsn) = probe.first_complete_start_lsn {
            // An intact Standalone/CONT_START follows inside the same segment: guaranteed damage.
            is_interior = true;
            next_valid_lsn = Some(start_lsn);
        } else if let Some((lsn, kind)) = probe.first_intact {
            if matches!(kind, ContinuationKind::Mid | ContinuationKind::End)
                && lsn > self.committed_lsn.unwrap_or(0)
                && !is_interior
            {
                // Trailing orphan continuation fragment of the last unconfirmed append (Finding 6).
                // Stays non-interior unless a later segment carries a Standalone/CONT_START frame
                // that does not match `expected_next_lsn`.
                let _ = next_valid_lsn;
            } else {
                is_interior = true;
                next_valid_lsn = Some(lsn);
            }
        }

        if self.pending_cut.is_some() {
            // A second cut in a later segment after an earlier unresolved cut:
            // - Damage requires an intact frame behind the cut (or an always-interior reason).
            // - If nothing intact follows (`probe.first_intact.is_none()`), or only trailing
            //   orphan continuation fragments follow an unclosed-chain cut, every cut before it
            //   remains an unconfirmed end and is queued for durable zeroing.
            let orphan_only = probe.first_complete_start_lsn.is_none()
                && (allow_trailing_orphan_cont
                    || probe.first_intact.is_some_and(|(lsn, kind)| {
                        matches!(kind, ContinuationKind::Mid | ContinuationKind::End)
                            && lsn > self.committed_lsn.unwrap_or(0)
                    }));
            let no_intact_behind = probe.first_intact.is_none();
            if let Some(prev) = self.pending_cut.as_mut()
                && !is_interior
                && (no_intact_behind || (prev.allow_trailing_orphan_cont && orphan_only))
            {
                for (g, off) in chain_gen_offsets {
                    prev.extra_tails.push(WalTornTail {
                        wal_gen: g,
                        offset: off,
                        dropped_bytes: 0,
                        reason: reason.clone(),
                    });
                }
                prev.extra_tails.push(WalTornTail {
                    wal_gen,
                    offset,
                    dropped_bytes: probe.dropped_bytes,
                    reason,
                });
                return;
            }
            self.promote_pending_cut(next_valid_lsn);
            return;
        }

        let effective_wal_gen = chain_tail.as_ref().map_or(wal_gen, |t| t.wal_gen);
        let effective_offset = chain_tail.as_ref().map_or(offset, |t| t.offset);
        let effective_seg_idx = if had_unclosed_chain {
            self.segments
                .iter()
                .position(|s| s.wal_gen == effective_wal_gen)
                .unwrap_or(seg_idx)
        } else {
            seg_idx
        };

        let trunc = WalTruncation {
            wal_gen,
            offset,
            reason: reason.clone(),
            is_interior_corruption: is_interior,
            last_valid_lsn: self.committed_lsn,
            next_valid_lsn,
            dropped_bytes: probe.dropped_bytes,
        };
        self.segments[seg_idx]
            .truncation
            .get_or_insert_with(|| trunc.clone());

        if is_interior {
            self.truncation.get_or_insert(trunc);
            self.halted = true;
            return;
        }

        let mut extra_tails = Vec::new();
        for (g, off) in chain_gen_offsets {
            if g != effective_wal_gen || off != effective_offset {
                extra_tails.push(WalTornTail {
                    wal_gen: g,
                    offset: off,
                    dropped_bytes: 0,
                    reason: reason.clone(),
                });
            }
        }
        if effective_wal_gen != wal_gen || effective_offset != offset {
            extra_tails.push(WalTornTail {
                wal_gen,
                offset,
                dropped_bytes: probe.dropped_bytes,
                reason,
            });
        }
        let allow_orphan = allow_trailing_orphan_cont
            || had_unclosed_chain
            || probe.first_intact.is_some_and(|(lsn, kind)| {
                matches!(kind, ContinuationKind::Mid | ContinuationKind::End)
                    && lsn > self.committed_lsn.unwrap_or(0)
            });

        self.pending_cut = Some(PendingCut {
            wal_gen: effective_wal_gen,
            seg_idx: effective_seg_idx,
            offset: effective_offset,
            trunc,
            allow_trailing_orphan_cont: allow_orphan,
            is_recycled_trailer_mismatch: is_recycled_trailer,
            extra_tails,
        });
    }

    /// Validates and applies one frame starting at `frame_slice[0]`.
    fn process_frame_slice(
        &mut self,
        seg_idx: usize,
        wal_gen: u64,
        offset: u64,
        header: WalFrameHeader,
        layout: WalFrameLayout,
        frame_slice: &[u8],
    ) -> FrameStep {
        let ctx = WalFrameContext {
            shard_uuid: self.shard_uuid,
            wal_gen,
            frame_offset: offset,
        };
        let decoded = match decode_frame(frame_slice, ctx, self.options.verify_zero_padding) {
            Ok(frame) => frame,
            Err(WalCodecError::TrailerChecksumMismatch { expected, actual }) => {
                let is_recycled = self.committed_lsn.is_some_and(|prev| header.lsn <= prev);
                return FrameStep::Stop {
                    reason: TruncationReason::TrailerChecksumMismatch { expected, actual },
                    is_recycled_trailer: is_recycled,
                    allow_trailing_orphan_cont: false,
                };
            }
            Err(err) => {
                return FrameStep::Stop {
                    reason: TruncationReason::from_codec_error(err),
                    is_recycled_trailer: false,
                    allow_trailing_orphan_cont: false,
                };
            }
        };

        if decoded.header.is_compressed() {
            return FrameStep::Stop {
                reason: TruncationReason::UnsupportedCompression,
                is_recycled_trailer: false,
                allow_trailing_orphan_cont: false,
            };
        }

        let kind = match decoded.header.continuation_kind() {
            Ok(kind) => kind,
            Err(err) => {
                return FrameStep::Stop {
                    reason: TruncationReason::from_codec_error(err),
                    is_recycled_trailer: false,
                    allow_trailing_orphan_cont: false,
                };
            }
        };

        if let Some(cut) = self.pending_cut.as_ref() {
            // Single unified bridge rule across segments:
            // If this segment begins with a trailing orphan CONT_MID/CONT_END of an unclosed
            // continuation chain, defer to `finalize_segment_cut`'s same-segment probe (Finding 6).
            if cut.allow_trailing_orphan_cont
                && matches!(kind, ContinuationKind::Mid | ContinuationKind::End)
                && decoded.header.lsn > self.committed_lsn.unwrap_or(0)
            {
                return FrameStep::Stop {
                    reason: cut.trunc.reason.clone(),
                    is_recycled_trailer: false,
                    allow_trailing_orphan_cont: true,
                };
            }
            // Otherwise, the cut in the previous generation was an unconfirmed torn tail ONLY when
            // this segment starts cleanly with Standalone/CONT_START at the exact expected next
            // LSN and a non-regressing primary term.
            let expected = self.expected_next_lsn();
            let term_ok = self
                .committed_term
                .is_none_or(|prev| decoded.header.term >= prev);
            if matches!(kind, ContinuationKind::Standalone | ContinuationKind::Start)
                && expected == Some(decoded.header.lsn)
                && term_ok
            {
                let bridged = self.pending_cut.take().expect("checked Some");
                self.push_torn_tail(WalTornTail {
                    wal_gen: bridged.wal_gen,
                    offset: bridged.offset,
                    dropped_bytes: bridged.trunc.dropped_bytes,
                    reason: bridged.trunc.reason,
                });
                for extra in bridged.extra_tails {
                    self.push_torn_tail(extra);
                }
            } else {
                self.promote_pending_cut(Some(decoded.header.lsn));
                return FrameStep::PromotedHardStop;
            }
        }

        let next_offset = offset + layout.frame_bytes as u64;
        if let Some((prev_lsn, chain_term)) = self.skipping_leading_orphan_chain {
            match kind {
                ContinuationKind::Mid | ContinuationKind::End => {
                    if decoded.header.record_count != 0 {
                        return FrameStep::Stop {
                            reason: TruncationReason::ContinuationRecordCountNonZero {
                                kind,
                                record_count: decoded.header.record_count,
                            },
                            is_recycled_trailer: false,
                            allow_trailing_orphan_cont: false,
                        };
                    }
                    if prev_lsn.checked_add(1) != Some(decoded.header.lsn) {
                        return FrameStep::Stop {
                            reason: TruncationReason::NonMonotonicLsn {
                                previous: prev_lsn,
                                found: decoded.header.lsn,
                            },
                            is_recycled_trailer: false,
                            allow_trailing_orphan_cont: false,
                        };
                    }
                    if decoded.header.term != chain_term {
                        return FrameStep::Stop {
                            reason: TruncationReason::NonMonotonicTerm {
                                previous: chain_term,
                                found: decoded.header.term,
                            },
                            is_recycled_trailer: false,
                            allow_trailing_orphan_cont: false,
                        };
                    }
                    self.skipped_leading_orphan_frames += 1;
                    self.skipped_leading_orphan_lsn_range = self
                        .skipped_leading_orphan_lsn_range
                        .map_or(Some((decoded.header.lsn, decoded.header.lsn)), |(lo, _)| {
                            Some((lo, decoded.header.lsn))
                        });
                    self.segments[seg_idx].valid_tail_offset = next_offset;
                    self.segments[seg_idx].valid_frames += 1;
                    if kind == ContinuationKind::End {
                        self.skipping_leading_orphan_chain = None;
                        self.committed_lsn = Some(decoded.header.lsn);
                        self.committed_term = Some(decoded.header.term);
                    } else {
                        self.skipping_leading_orphan_chain = Some((decoded.header.lsn, chain_term));
                    }
                    return FrameStep::Continue;
                }
                ContinuationKind::Standalone | ContinuationKind::Start => {
                    return FrameStep::Stop {
                        reason: TruncationReason::InvalidContinuationTransition {
                            expected: "CONT_MID or CONT_END",
                            found: kind,
                        },
                        is_recycled_trailer: false,
                        allow_trailing_orphan_cont: false,
                    };
                }
            }
        }

        if self.pending.is_none() {
            match kind {
                ContinuationKind::Standalone => {
                    if let Err(reason) = self.check_fresh_lsn_term(decoded.header) {
                        return FrameStep::Stop {
                            reason,
                            is_recycled_trailer: false,
                            allow_trailing_orphan_cont: false,
                        };
                    }
                    let records = match decode_records(decoded.payload, decoded.header.record_count)
                    {
                        Ok(records) => records,
                        Err(err) => {
                            return FrameStep::Stop {
                                reason: TruncationReason::CorruptRecordPayload {
                                    reason: err.to_string(),
                                },
                                is_recycled_trailer: false,
                                allow_trailing_orphan_cont: false,
                            };
                        }
                    };
                    self.segments[seg_idx].valid_tail_offset = next_offset;
                    self.segments[seg_idx].valid_frames += 1;
                    self.committed_lsn = Some(decoded.header.lsn);
                    self.committed_term = Some(decoded.header.term);
                    self.entries.push(ReplayedEntry {
                        start_wal_gen: wal_gen,
                        start_frame_offset: offset,
                        end_wal_gen: wal_gen,
                        end_frame_offset: offset,
                        start_lsn: decoded.header.lsn,
                        end_lsn: decoded.header.lsn,
                        term: decoded.header.term,
                        frame_count: 1,
                        records,
                    });
                    FrameStep::Continue
                }
                ContinuationKind::Start => {
                    if let Err(reason) = self.check_fresh_lsn_term(decoded.header) {
                        return FrameStep::Stop {
                            reason,
                            is_recycled_trailer: false,
                            allow_trailing_orphan_cont: false,
                        };
                    }
                    if decoded.payload.len() > self.options.max_continuation_bytes {
                        return FrameStep::Stop {
                            reason: TruncationReason::ContinuationPayloadLimitExceeded {
                                accumulated: decoded.payload.len(),
                                max_bytes: self.options.max_continuation_bytes,
                            },
                            is_recycled_trailer: false,
                            allow_trailing_orphan_cont: false,
                        };
                    }
                    self.pending = Some(PendingContinuation {
                        start_wal_gen: wal_gen,
                        start_frame_offset: offset,
                        start_seg_idx: seg_idx,
                        start_lsn: decoded.header.lsn,
                        last_lsn: decoded.header.lsn,
                        term: decoded.header.term,
                        expected_record_count: decoded.header.record_count,
                        frame_count: 1,
                        payload: decoded.payload.to_vec(),
                        segment_deltas: vec![(seg_idx, next_offset, 1)],
                        gen_first_offset: vec![(wal_gen, offset)],
                    });
                    FrameStep::Continue
                }
                ContinuationKind::Mid | ContinuationKind::End => {
                    let at_leading_start = self.options.allow_leading_orphan_for_gen
                        == Some(wal_gen)
                        && self.segments.len() == 1
                        && self.entries.is_empty()
                        && self.committed_lsn.is_none()
                        && offset == 0;
                    if at_leading_start && decoded.header.record_count == 0 {
                        self.skipped_leading_orphan_frames += 1;
                        self.skipped_leading_orphan_lsn_range =
                            Some((decoded.header.lsn, decoded.header.lsn));
                        self.segments[seg_idx].valid_tail_offset = next_offset;
                        self.segments[seg_idx].valid_frames += 1;
                        if kind == ContinuationKind::End {
                            self.committed_lsn = Some(decoded.header.lsn);
                            self.committed_term = Some(decoded.header.term);
                        } else {
                            self.skipping_leading_orphan_chain =
                                Some((decoded.header.lsn, decoded.header.term));
                        }
                        return FrameStep::Continue;
                    }
                    FrameStep::Stop {
                        reason: TruncationReason::InvalidContinuationTransition {
                            expected: "Standalone or CONT_START",
                            found: kind,
                        },
                        is_recycled_trailer: false,
                        allow_trailing_orphan_cont: false,
                    }
                }
            }
        } else {
            let validation_err = {
                let chain = self.pending.as_ref().expect("pending checked Some");
                match kind {
                    ContinuationKind::Standalone | ContinuationKind::Start => {
                        Some(TruncationReason::InvalidContinuationTransition {
                            expected: "CONT_MID or CONT_END",
                            found: kind,
                        })
                    }
                    ContinuationKind::Mid | ContinuationKind::End => {
                        if decoded.header.record_count != 0 {
                            Some(TruncationReason::ContinuationRecordCountNonZero {
                                kind,
                                record_count: decoded.header.record_count,
                            })
                        } else if chain.last_lsn.checked_add(1) != Some(decoded.header.lsn) {
                            Some(TruncationReason::NonMonotonicLsn {
                                previous: chain.last_lsn,
                                found: decoded.header.lsn,
                            })
                        } else if decoded.header.term != chain.term {
                            Some(TruncationReason::NonMonotonicTerm {
                                previous: chain.term,
                                found: decoded.header.term,
                            })
                        } else {
                            let new_len = chain.payload.len().saturating_add(decoded.payload.len());
                            if new_len > self.options.max_continuation_bytes {
                                Some(TruncationReason::ContinuationPayloadLimitExceeded {
                                    accumulated: new_len,
                                    max_bytes: self.options.max_continuation_bytes,
                                })
                            } else {
                                None
                            }
                        }
                    }
                }
            };

            if let Some(reason) = validation_err {
                return FrameStep::Stop {
                    reason,
                    is_recycled_trailer: false,
                    allow_trailing_orphan_cont: false,
                };
            }

            {
                let chain = self.pending.as_mut().expect("pending checked Some");
                chain.payload.extend_from_slice(decoded.payload);
                chain.last_lsn = decoded.header.lsn;
                chain.frame_count += 1;
                chain.record_frame_delta(wal_gen, offset, seg_idx, next_offset);
            }

            if kind == ContinuationKind::End {
                let chain = self.pending.take().expect("pending checked Some");
                let records = match decode_records(&chain.payload, chain.expected_record_count) {
                    Ok(records) => records,
                    Err(err) => {
                        self.discarded_continuation_frames += chain.frame_count;
                        return FrameStep::Stop {
                            reason: TruncationReason::CorruptRecordPayload {
                                reason: err.to_string(),
                            },
                            is_recycled_trailer: false,
                            allow_trailing_orphan_cont: false,
                        };
                    }
                };
                for (delta_seg_idx, tail_offset, added_frames) in chain.segment_deltas {
                    self.segments[delta_seg_idx].valid_tail_offset = tail_offset;
                    self.segments[delta_seg_idx].valid_frames += added_frames;
                }
                self.committed_lsn = Some(chain.last_lsn);
                self.committed_term = Some(chain.term);
                self.entries.push(ReplayedEntry {
                    start_wal_gen: chain.start_wal_gen,
                    start_frame_offset: chain.start_frame_offset,
                    end_wal_gen: wal_gen,
                    end_frame_offset: offset,
                    start_lsn: chain.start_lsn,
                    end_lsn: chain.last_lsn,
                    term: chain.term,
                    frame_count: chain.frame_count,
                    records,
                });
            }
            FrameStep::Continue
        }
    }

    fn check_fresh_lsn_term(&self, header: WalFrameHeader) -> Result<(), TruncationReason> {
        if let Some(previous) = self.committed_lsn
            && previous.checked_add(1) != Some(header.lsn)
        {
            return Err(TruncationReason::NonMonotonicLsn {
                previous,
                found: header.lsn,
            });
        }
        if let Some(previous) = self.committed_term
            && header.term < previous
        {
            return Err(TruncationReason::NonMonotonicTerm {
                previous,
                found: header.term,
            });
        }
        Ok(())
    }

    fn probe_segment_slice(
        &self,
        wal_gen: u64,
        offset: u64,
        data: &[u8],
        from_zero_tail: bool,
    ) -> ProbeOutcome {
        self.probe_segment_slice_with_base(wal_gen, 0, offset as usize, data, from_zero_tail)
    }

    fn probe_segment_slice_with_base(
        &self,
        wal_gen: u64,
        base_offset: u64,
        cut_local: usize,
        data: &[u8],
        _from_zero_tail: bool,
    ) -> ProbeOutcome {
        let mut out = ProbeOutcome::default();
        let start = cut_local.saturating_add(WAL_BLOCK_SIZE);
        // To the end of the file: damage can be of any width, and whole frames behind it show
        // that the log did not end here.
        let probe_limit = data.len();
        let mut last_nonzero_end = cut_local.min(probe_limit);
        let mut probe = cut_local;
        while probe < probe_limit {
            let end = probe.saturating_add(WAL_BLOCK_SIZE).min(probe_limit);
            if slice_has_nonzero(&data[probe..end]) {
                last_nonzero_end = end;
                out.saw_nonzero = true;
                if probe >= start
                    && let Ok(hdr) = WalFrameHeader::from_bytes(&data[probe..])
                    && let Ok(layout) = hdr.layout()
                    && layout.frame_bytes <= self.options.max_frame_bytes
                    && probe.saturating_add(layout.frame_bytes) <= data.len()
                    && let Ok(kind) = hdr.continuation_kind()
                {
                    let ctx = WalFrameContext {
                        shard_uuid: self.shard_uuid,
                        wal_gen,
                        frame_offset: base_offset + probe as u64,
                    };
                    if decode_frame(
                        &data[probe..probe + layout.frame_bytes],
                        ctx,
                        self.options.verify_zero_padding,
                    )
                    .is_ok()
                    {
                        if out.first_intact.is_none() {
                            out.first_intact = Some((hdr.lsn, kind));
                        }
                        if matches!(kind, ContinuationKind::Standalone | ContinuationKind::Start) {
                            out.first_complete_start_lsn = Some(hdr.lsn);
                            break;
                        }
                    }
                }
            }
            probe = probe.saturating_add(WAL_BLOCK_SIZE);
        }
        out.dropped_bytes = (last_nonzero_end as u64).saturating_sub(cut_local as u64);
        out
    }

    fn probe_segment_reader<R: Read>(
        &self,
        wal_gen: u64,
        offset: u64,
        consumed_bytes: usize,
        initial_block: &[u8],
        reader: &mut R,
        from_zero_tail: bool,
    ) -> Result<ProbeOutcome, WalReplayError> {
        let mut tail = Vec::new();
        reader
            .read_to_end(&mut tail)
            .map_err(|err| WalReplayError::Io {
                wal_gen,
                offset: offset + consumed_bytes as u64,
                reason: err.to_string(),
            })?;
        let mut buf = vec![0u8; consumed_bytes];
        if !initial_block.is_empty() {
            let copy = initial_block.len().min(consumed_bytes);
            buf[..copy].copy_from_slice(&initial_block[..copy]);
        }
        buf.extend_from_slice(&tail);
        Ok(self.probe_segment_slice_with_base(wal_gen, offset, 0, &buf, from_zero_tail))
    }

    async fn probe_segment_file<F: RandomReadWrite>(
        &self,
        wal_gen: u64,
        offset: u64,
        file: &F,
        file_len: u64,
        pool: &Arc<AlignedBufPool>,
        from_zero_tail: bool,
    ) -> Result<ProbeOutcome, WalReplayError> {
        let _ = from_zero_tail;
        let mut out = ProbeOutcome::default();
        let start = offset.saturating_add(WAL_BLOCK_SIZE as u64);
        // To the end of the file, also through the zeros a segment is made with: damage can be
        // of any width, and whole frames behind it show that the log did not end here.
        let probe_limit = file_len;
        let mut last_nonzero_end = offset;
        let mut pos = offset;
        while pos < probe_limit {
            let chunk_len = (probe_limit - pos).min(FILE_READ_CHUNK_BYTES as u64) as usize;
            let chunk = read_file_into_aligned_buf(file, pool, wal_gen, pos, chunk_len).await?;
            if chunk.is_empty() {
                break;
            }
            if !slice_has_nonzero(&chunk) {
                pos = pos.saturating_add(chunk.len() as u64);
                continue;
            }
            let mut local = 0usize;
            while local < chunk.len() {
                let end = local.saturating_add(WAL_BLOCK_SIZE).min(chunk.len());
                let abs = pos + local as u64;
                if slice_has_nonzero(&chunk[local..end]) {
                    last_nonzero_end = pos + end as u64;
                    out.saw_nonzero = true;
                    if abs >= start
                        && let Ok(hdr) = WalFrameHeader::from_bytes(&chunk[local..])
                        && let Ok(layout) = hdr.layout()
                        && layout.frame_bytes <= self.options.max_frame_bytes
                        && abs.saturating_add(layout.frame_bytes as u64) <= file_len
                        && let Ok(kind) = hdr.continuation_kind()
                    {
                        let valid = if local + layout.frame_bytes <= chunk.len() {
                            let ctx = WalFrameContext {
                                shard_uuid: self.shard_uuid,
                                wal_gen,
                                frame_offset: abs,
                            };
                            decode_frame(
                                &chunk[local..local + layout.frame_bytes],
                                ctx,
                                self.options.verify_zero_padding,
                            )
                            .is_ok()
                        } else {
                            let mut frame_buf = vec![0u8; layout.frame_bytes];
                            let have = chunk.len() - local;
                            frame_buf[..have].copy_from_slice(&chunk[local..]);
                            let rem = layout.frame_bytes - have;
                            let got = read_file_into_slice(
                                file,
                                pool,
                                wal_gen,
                                abs + have as u64,
                                &mut frame_buf[have..],
                                rem,
                            )
                            .await?;
                            if got == rem {
                                let ctx = WalFrameContext {
                                    shard_uuid: self.shard_uuid,
                                    wal_gen,
                                    frame_offset: abs,
                                };
                                decode_frame(&frame_buf, ctx, self.options.verify_zero_padding)
                                    .is_ok()
                            } else {
                                false
                            }
                        };
                        if valid {
                            if out.first_intact.is_none() {
                                out.first_intact = Some((hdr.lsn, kind));
                            }
                            if matches!(
                                kind,
                                ContinuationKind::Standalone | ContinuationKind::Start
                            ) {
                                out.first_complete_start_lsn = Some(hdr.lsn);
                                out.dropped_bytes = last_nonzero_end.saturating_sub(offset);
                                return Ok(out);
                            }
                        }
                    }
                }
                local = local.saturating_add(WAL_BLOCK_SIZE);
            }
            pos = pos.saturating_add(chunk.len() as u64);
        }
        out.dropped_bytes = last_nonzero_end.saturating_sub(offset);
        Ok(out)
    }
}

/// Convenience helper that replays an ordered sequence of `(wal_gen, slice)` segments.
pub fn replay_slices<'a, I>(
    shard_uuid: [u8; 16],
    segments: I,
) -> Result<WalReplayResult, WalReplayError>
where
    I: IntoIterator<Item = (u64, &'a [u8])>,
{
    let mut reader = WalReplayReader::new(shard_uuid);
    for (wal_gen, slice) in segments {
        reader.replay_segment_slice(wal_gen, slice)?;
    }
    Ok(reader.finish())
}

fn read_full_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(filled)
}

/// Reads whole blocks from the block-aligned `offset`, at least `len` bytes unless the file ends before. The file is open
/// for direct I/O: Linux refuses an offset or a length that is not a multiple of the block size with `EINVAL`, also for
/// the last bytes of a file whose length is not one.
async fn read_blocks<F: RandomReadWrite>(
    file: &F,
    pool: &Arc<AlignedBufPool>,
    wal_gen: u64,
    offset: u64,
    len: usize,
) -> Result<(crate::aligned_buf::AlignedBuf, usize), WalReplayError> {
    let req = len.next_multiple_of(WAL_BLOCK_SIZE);
    let buf = pool.acquire(req);
    let (res, buf) = file.read_at(offset, req, buf).await;
    let n = res.map_err(|err| WalReplayError::Io {
        wal_gen,
        offset,
        reason: err.to_string(),
    })?;
    Ok((buf, n))
}

/// Up to `len` bytes from the block-aligned `offset`; fewer only at the end of the file.
async fn read_file_into_aligned_buf<F: RandomReadWrite>(
    file: &F,
    pool: &Arc<AlignedBufPool>,
    wal_gen: u64,
    offset: u64,
    len: usize,
) -> Result<crate::aligned_buf::AlignedBuf, WalReplayError> {
    let (mut acc, n) = read_blocks(file, pool, wal_gen, offset, len).await?;
    let mut filled = n.min(len);
    acc.set_len(filled);
    // A part of a block is the end of the file; whole blocks can also be a short read in the middle of it.
    while filled > 0 && filled < len && filled.is_multiple_of(WAL_BLOCK_SIZE) {
        let (more, n) =
            read_blocks(file, pool, wal_gen, offset + filled as u64, len - filled).await?;
        let n = n.min(len - filled);
        if n == 0 {
            break;
        }
        acc.extend_from_slice(&more[..n]);
        filled += n;
    }
    Ok(acc)
}

async fn read_file_into_slice<F: RandomReadWrite>(
    file: &F,
    pool: &Arc<AlignedBufPool>,
    wal_gen: u64,
    offset: u64,
    dst: &mut [u8],
    len: usize,
) -> Result<usize, WalReplayError> {
    if !offset.is_multiple_of(WAL_BLOCK_SIZE as u64) {
        return Ok(0); // the read before this one ended inside a block: nothing follows
    }
    let mut filled = 0usize;
    while filled < len && filled.is_multiple_of(WAL_BLOCK_SIZE) {
        let want = (len - filled).min(FILE_READ_CHUNK_BYTES);
        let (buf, n) = read_blocks(file, pool, wal_gen, offset + filled as u64, want).await?;
        let n = n.min(want);
        if n == 0 {
            break;
        }
        dst[filled..filled + n].copy_from_slice(&buf[..n]);
        filled += n;
    }
    Ok(filled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wal::codec::{
        FLAG_CONT_END, FLAG_CONT_MID, FLAG_NONE, WalFrameMeta, WalWriteCursor, encode_frame_to_vec,
    };
    use quorix_common::{PrimaryTerm, SeqNo};

    #[test]
    fn non_ascending_wal_gen_errors() {
        let shard = [0x01; 16];
        let mut reader = WalReplayReader::new(shard);
        reader.replay_segment_slice(2, &[]).expect("gen 2 ok");
        assert_eq!(
            reader.replay_segment_slice(2, &[]),
            Err(WalReplayError::NonAscendingWalGen {
                previous: 2,
                found: 2,
            })
        );
        assert_eq!(
            reader.replay_segment_slice(1, &[]),
            Err(WalReplayError::NonAscendingWalGen {
                previous: 2,
                found: 1,
            })
        );
    }

    #[test]
    fn a_frame_behind_a_wide_run_of_zeros_is_seen() {
        let shard = [0x5A; 16];
        let frame = |offset: u64, lsn: u64| {
            let record = WalRecord::index(
                SeqNo::new(lsn).expect("seq"),
                PrimaryTerm::new(1),
                1,
                None,
                "d",
                b"{}".to_vec(),
            );
            let mut payload = Vec::new();
            record.encode_into(&mut payload).expect("payload");
            let context = WalFrameContext {
                shard_uuid: shard,
                wal_gen: 1,
                frame_offset: offset,
            };
            let meta = WalFrameMeta {
                flags: FLAG_NONE,
                record_count: 1,
                lsn,
                term: 1,
            };
            encode_frame_to_vec(context, meta, &payload).expect("frame")
        };
        let mut segment = frame(0, 1);
        segment.resize(3 * 1024 * 1024, 0);
        let behind = segment.len() as u64;
        segment.extend(frame(behind, 2));

        let result = replay_slices(shard, [(1, segment.as_slice())]).expect("replay");
        let cut = result
            .truncation
            .expect("the log does not end at the zeros");
        assert!(cut.is_interior_corruption, "{cut:?}");
    }

    #[test]
    fn replay_result_helpers_work() {
        let shard = [0xAA; 16];
        let mut cursor = WalWriteCursor::new(shard, 1, 1, 16 * 1024).expect("cursor");
        let rec = WalRecord::index(
            SeqNo::new(0).expect("seq"),
            PrimaryTerm::INITIAL,
            1,
            None,
            "d1",
            br#"{"ok":true}"#.to_vec(),
        );
        let frames = cursor
            .encode_records(1, std::slice::from_ref(&rec))
            .expect("encode");
        let seg1 = frames[0].bytes.clone();

        let result = replay_slices(shard, [(1, seg1.as_slice())]).expect("replay");
        assert!(result.is_clean());
        assert_eq!(result.last_lsn, Some(1));
        assert_eq!(result.last_term, Some(1));
        assert_eq!(result.valid_tail_offset(1), Some(WAL_BLOCK_SIZE as u64));
        assert_eq!(result.valid_tail_offset(2), None);
        assert_eq!(result.records().collect::<Vec<_>>(), vec![&rec]);
        assert_eq!(result.into_records(), vec![rec]);
    }

    #[test]
    fn two_crash_torn_tail_bridges_to_gen_n_plus_1_and_records_tail_to_clean() {
        let shard = [0x99; 16];
        let r1 = WalRecord::index(
            SeqNo::new(1).expect("s1"),
            PrimaryTerm::new(1),
            1,
            None,
            "a",
            b"one".to_vec(),
        );
        let mut p1 = Vec::new();
        r1.encode_into(&mut p1).expect("p1");
        let mut seg1 = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 1,
                frame_offset: 0,
            },
            WalFrameMeta {
                flags: FLAG_NONE,
                record_count: 1,
                lsn: 1,
                term: 1,
            },
            &p1,
        )
        .expect("f1");
        // Torn tail at lsn=2 in gen 1: valid header CRC, corrupt trailer checksum (partial write).
        let r_torn = WalRecord::index(
            SeqNo::new(2).expect("s2"),
            PrimaryTerm::new(1),
            1,
            None,
            "torn",
            b"partial".to_vec(),
        );
        let mut pt = Vec::new();
        r_torn.encode_into(&mut pt).expect("pt");
        let mut f_torn = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 1,
                frame_offset: seg1.len() as u64,
            },
            WalFrameMeta {
                flags: FLAG_NONE,
                record_count: 1,
                lsn: 2,
                term: 1,
            },
            &pt,
        )
        .expect("ft");
        let last = f_torn.len() - 1;
        f_torn[last] ^= 0xFF;
        seg1.extend_from_slice(&f_torn);

        // Recovery #1 opened gen 2 at lsn = last_valid_lsn + 1 = 2 without cleaning gen 1's tail.
        let r2 = WalRecord::index(
            SeqNo::new(2).expect("s2"),
            PrimaryTerm::new(2),
            1,
            None,
            "b",
            b"confirmed-in-gen-2".to_vec(),
        );
        let mut p2 = Vec::new();
        r2.encode_into(&mut p2).expect("p2");
        let seg2 = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 2,
                frame_offset: 0,
            },
            WalFrameMeta {
                flags: FLAG_NONE,
                record_count: 1,
                lsn: 2,
                term: 2,
            },
            &p2,
        )
        .expect("f2");

        let mut reader = WalReplayReader::new(shard);
        reader.replay_segment_slice(1, &seg1).expect("s1");
        reader.replay_segment_slice(2, &seg2).expect("s2");
        let res = reader.finish();
        assert!(res.is_clean(), "expected clean bridge to gen 2: {res:?}");
        assert_eq!(res.torn_tails.len(), 1);
        assert_eq!(res.torn_tails[0].wal_gen, 1);
        assert_eq!(res.torn_tails[0].offset, WAL_BLOCK_SIZE as u64);
        assert_eq!(
            res.records().map(|r| r.id.as_str()).collect::<Vec<_>>(),
            vec!["a", "b"]
        );

        // Non-contiguous next gen (lsn=3 instead of 2) MUST be refused as interior corruption.
        let seg2_gap = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 2,
                frame_offset: 0,
            },
            WalFrameMeta {
                flags: FLAG_NONE,
                record_count: 1,
                lsn: 3,
                term: 2,
            },
            &p2,
        )
        .expect("f2 gap");
        let mut bad = WalReplayReader::new(shard);
        bad.replay_segment_slice(1, &seg1).expect("s1");
        bad.replay_segment_slice(2, &seg2_gap).expect("s2 gap");
        let bad_res = bad.finish();
        let trunc = bad_res.truncation.expect("gap must be refused");
        assert!(trunc.is_interior_corruption);
        assert_eq!(trunc.next_valid_lsn, Some(3));
    }

    #[test]
    fn damaged_or_zeroed_frame_followed_by_intact_standalone_is_never_recycled_tail() {
        let shard = [0x88; 16];
        let enc_rec = |wal_gen: u64, off: u64, lsn: u64, seq: u64, id: &str| {
            let r = WalRecord::index(
                SeqNo::new(seq).expect("seq"),
                PrimaryTerm::new(1),
                1,
                None,
                id,
                b"payload".to_vec(),
            );
            let mut p = Vec::new();
            r.encode_into(&mut p).expect("enc");
            encode_frame_to_vec(
                WalFrameContext {
                    shard_uuid: shard,
                    wal_gen,
                    frame_offset: off,
                },
                WalFrameMeta {
                    flags: FLAG_NONE,
                    record_count: 1,
                    lsn,
                    term: 1,
                },
                &p,
            )
            .expect("frame")
        };

        let f1 = enc_rec(1, 0, 1, 1, "one");
        let f2 = enc_rec(1, WAL_BLOCK_SIZE as u64, 2, 2, "two");
        let f3 = enc_rec(1, 2 * WAL_BLOCK_SIZE as u64, 3, 3, "three");

        // Finding 2: corrupted trailer with lsn <= committed_lsn followed by intact f3.
        let mut damaged_seg = Vec::new();
        damaged_seg.extend_from_slice(&f1);
        let mut bad_f2 = f2.clone();
        bad_f2[WAL_BLOCK_SIZE - 1] ^= 0xFF;
        damaged_seg.extend_from_slice(&bad_f2);
        damaged_seg.extend_from_slice(&f3);
        let res_dmg = replay_slices(shard, [(1, damaged_seg.as_slice())]).expect("replay");
        assert!(!res_dmg.recycled_stale_tail_at_eof);
        let t_dmg = res_dmg.truncation.expect("must refuse damaged interior");
        assert!(t_dmg.is_interior_corruption, "{t_dmg:?}");
        assert_eq!(t_dmg.next_valid_lsn, Some(3));

        // Finding 3: zeroed header followed by intact f3 in the same segment.
        let mut zeroed_seg = Vec::new();
        zeroed_seg.extend_from_slice(&f1);
        zeroed_seg.extend_from_slice(&[0u8; WAL_BLOCK_SIZE]);
        zeroed_seg.extend_from_slice(&f3);
        let res_zero = replay_slices(shard, [(1, zeroed_seg.as_slice())]).expect("replay");
        let t_zero = res_zero.truncation.expect("must refuse zeroed interior");
        assert!(t_zero.is_interior_corruption, "{t_zero:?}");
        assert_eq!(t_zero.next_valid_lsn, Some(3));

        // Finding 3b: I/O error during forward probe must be propagated, never swallowed.
        struct FailAfterFirstBlock {
            data: Vec<u8>,
            pos: usize,
        }
        impl Read for FailAfterFirstBlock {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.pos >= WAL_BLOCK_SIZE {
                    return Err(io::Error::other("simulated read error"));
                }
                let take = buf.len().min(WAL_BLOCK_SIZE - self.pos);
                buf[..take].copy_from_slice(&self.data[self.pos..self.pos + take]);
                self.pos += take;
                Ok(take)
            }
        }
        let mut flaky = FailAfterFirstBlock {
            data: vec![0u8; WAL_BLOCK_SIZE * 2],
            pos: 0,
        };
        let mut r = WalReplayReader::new(shard);
        let err = r
            .replay_segment_reader(1, &mut flaky)
            .expect_err("probe I/O error must propagate");
        assert!(matches!(err, WalReplayError::Io { .. }), "{err:?}");
    }

    #[test]
    fn trailing_orphan_continuation_fragment_after_torn_start_is_torn_tail_only_at_end() {
        let shard = [0x77; 16];
        let r1 = WalRecord::index(
            SeqNo::new(1).expect("s1"),
            PrimaryTerm::new(1),
            1,
            None,
            "one",
            b"ok".to_vec(),
        );
        let mut p1 = Vec::new();
        r1.encode_into(&mut p1).expect("p1");
        let f1 = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 1,
                frame_offset: 0,
            },
            WalFrameMeta {
                flags: FLAG_NONE,
                record_count: 1,
                lsn: 1,
                term: 1,
            },
            &p1,
        )
        .expect("f1");
        let torn_start = [0u8; WAL_BLOCK_SIZE];
        let orphan_end = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 1,
                frame_offset: 2 * WAL_BLOCK_SIZE as u64,
            },
            WalFrameMeta {
                flags: FLAG_CONT_END,
                record_count: 0,
                lsn: 3,
                term: 1,
            },
            &[0xCC; 32],
        )
        .expect("end");

        // Case A (Finding 6): torn CONT_START + intact CONT_END with nothing behind it -> torn tail.
        let mut seg_tail = Vec::new();
        seg_tail.extend_from_slice(&f1);
        seg_tail.extend_from_slice(&torn_start);
        seg_tail.extend_from_slice(&orphan_end);
        let res_tail = replay_slices(shard, [(1, seg_tail.as_slice())]).expect("replay");
        let t_tail = res_tail.truncation.expect("torn tail recorded");
        assert!(!t_tail.is_interior_corruption, "{t_tail:?}");
        assert_eq!(res_tail.torn_tails.len(), 1);
        assert_eq!(res_tail.torn_tails[0].offset, WAL_BLOCK_SIZE as u64);

        // Case B: if a Standalone frame follows the orphan CONT_END, it was confirmed -> refuse.
        let f4 = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 1,
                frame_offset: 3 * WAL_BLOCK_SIZE as u64,
            },
            WalFrameMeta {
                flags: FLAG_NONE,
                record_count: 1,
                lsn: 4,
                term: 1,
            },
            &p1,
        )
        .expect("f4");
        let mut seg_confirmed = seg_tail;
        seg_confirmed.extend_from_slice(&f4);
        let res_conf = replay_slices(shard, [(1, seg_confirmed.as_slice())]).expect("replay");
        let t_conf = res_conf.truncation.expect("must refuse confirmed damage");
        assert!(t_conf.is_interior_corruption, "{t_conf:?}");
        assert_eq!(t_conf.next_valid_lsn, Some(4));
    }

    #[test]
    fn leading_orphan_requires_exact_min_wal_gen_and_find_seq_hole_detects_gaps() {
        assert_eq!(find_seq_hole(100, [101, 102, 103]), None);
        assert_eq!(find_seq_hole(100, [101, 101, 102]), None);
        assert_eq!(find_seq_hole(100, [102, 103]), Some((101, 101)));
        assert_eq!(find_seq_hole(100, [101, 104]), Some((102, 103)));

        let shard = [0x44; 16];
        let mid = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 51,
                frame_offset: 0,
            },
            WalFrameMeta {
                flags: FLAG_CONT_MID,
                record_count: 0,
                lsn: 10,
                term: 2,
            },
            &[0xAA; 32],
        )
        .expect("mid");
        let mut reader = WalReplayReader::with_options(shard, replay_options_for_commit(50));
        reader.replay_segment_slice(51, &mid).expect("s51");
        let res = reader.finish();
        let trunc = res
            .truncation
            .expect("missing gen 50 must refuse orphan at gen 51");
        assert!(trunc.is_interior_corruption, "{trunc:?}");
    }

    #[test]
    fn review2_findings_3_4_5_unfinished_3file_gap_and_two_recycled_tails() {
        let shard = [0x52; 16];
        let enc_rec = |wal_gen: u64, off: u64, lsn: u64, seq: u64, id: &str| {
            let r = WalRecord::index(
                SeqNo::new(seq).expect("seq"),
                PrimaryTerm::new(1),
                1,
                None,
                id,
                b"v".to_vec(),
            );
            let mut p = Vec::new();
            r.encode_into(&mut p).expect("enc");
            encode_frame_to_vec(
                WalFrameContext {
                    shard_uuid: shard,
                    wal_gen,
                    frame_offset: off,
                },
                WalFrameMeta {
                    flags: FLAG_NONE,
                    record_count: 1,
                    lsn,
                    term: 1,
                },
                &p,
            )
            .expect("frame")
        };

        // Finding 3: unfinished 3-file chain (START in G, MID in G+1, torn END in G+2) must
        // record ALL THREE generations in `torn_tails` so G+1 is cleaned too.
        let mut g1 = enc_rec(1, 0, 1, 0, "ok0");
        let start = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 1,
                frame_offset: WAL_BLOCK_SIZE as u64,
            },
            WalFrameMeta {
                flags: crate::wal::codec::FLAG_CONT_START,
                record_count: 1,
                lsn: 2,
                term: 1,
            },
            &[0x11; 64],
        )
        .expect("start");
        g1.extend_from_slice(&start);
        let g2 = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 2,
                frame_offset: 0,
            },
            WalFrameMeta {
                flags: FLAG_CONT_MID,
                record_count: 0,
                lsn: 3,
                term: 1,
            },
            &[0x22; 64],
        )
        .expect("mid");
        let mut g3 = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 3,
                frame_offset: 0,
            },
            WalFrameMeta {
                flags: FLAG_CONT_END,
                record_count: 0,
                lsn: 4,
                term: 1,
            },
            &[0x33; 64],
        )
        .expect("end");
        let last = g3.len() - 1;
        g3[last] ^= 0xFF;
        let res3 = replay_slices(
            shard,
            [(1, g1.as_slice()), (2, g2.as_slice()), (3, g3.as_slice())],
        )
        .expect("replay 3");
        let gens3: Vec<u64> = res3.torn_tails.iter().map(|t| t.wal_gen).collect();
        assert!(
            gens3.contains(&1) && gens3.contains(&2) && gens3.contains(&3),
            "Finding 3: expected torn_tails for gens 1, 2, 3, got {gens3:?}"
        );

        // Finding 4: LSN 10 intact in G, 11 zeroed/missing, 12 intact in G+1 MUST be refused,
        // and direct adjacency 10 -> 12 in the same segment MUST also be refused.
        let s10 = enc_rec(10, 0, 10, 10, "r10");
        let s12 = enc_rec(11, 0, 12, 12, "r12");
        let res4 =
            replay_slices(shard, [(10, s10.as_slice()), (11, s12.as_slice())]).expect("replay 4");
        let t4 = res4
            .truncation
            .expect("Finding 4: LSN gap 10 -> 12 must be refused");
        assert!(t4.is_interior_corruption, "Finding 4: {t4:?}");

        let mut same_seg_gap = enc_rec(12, 0, 10, 10, "s10");
        same_seg_gap.extend_from_slice(&enc_rec(12, WAL_BLOCK_SIZE as u64, 12, 12, "s12"));
        let res4b = replay_slices(shard, [(12, same_seg_gap.as_slice())]).expect("replay 4b");
        let t4b = res4b
            .truncation
            .expect("Finding 4: adjacent LSN jump 10 -> 12 must be refused");
        assert!(t4b.is_interior_corruption, "Finding 4b: {t4b:?}");
        assert!(matches!(
            t4b.reason,
            TruncationReason::NonMonotonicLsn {
                previous: 10,
                found: 12
            }
        ));

        // Finding 5: two recycled stale tails (gen 5 ends with recycled frame from gen 1, gen 6
        // starts with recycled frame from gen 2 before first write) must NOT be called damage,
        // and both tails must be queued for durable zeroing.
        let mut r5 = enc_rec(5, 0, 1, 0, "ok");
        let stale5 = enc_rec(1, WAL_BLOCK_SIZE as u64, 1, 0, "stale-old");
        r5.extend_from_slice(&stale5);
        let stale6 = enc_rec(2, 0, 1, 0, "stale-old-6");
        let res5 =
            replay_slices(shard, [(5, r5.as_slice()), (6, stale6.as_slice())]).expect("replay 5");
        let t5 = res5.truncation.as_ref().expect("recycled tail recorded");
        assert!(
            !t5.is_interior_corruption,
            "Finding 5: two recycled tails must not be called interior corruption: {t5:?}"
        );
        let gens5: Vec<u64> = res5.torn_tails.iter().map(|t| t.wal_gen).collect();
        assert!(
            gens5.contains(&5) && gens5.contains(&6),
            "Finding 5: expected both recycled tails 5 and 6 to be zeroed, got {gens5:?}"
        );
        assert_eq!(
            res5.records().map(|r| r.id.as_str()).collect::<Vec<_>>(),
            vec!["ok"]
        );
    }

    #[test]
    fn leading_orphan_continuation_chain_skips_only_when_allowed_and_valid() {
        let shard = [0x42; 16];
        // Build a 1.2.1-like fixture where gen 50 begins at offset 0 with CONT_MID (lsn=263),
        // CONT_END (lsn=264), followed by standalone records (lsn=265, 266).
        let mid_ctx = WalFrameContext {
            shard_uuid: shard,
            wal_gen: 50,
            frame_offset: 0,
        };
        let mid = encode_frame_to_vec(
            mid_ctx,
            WalFrameMeta {
                flags: FLAG_CONT_MID,
                record_count: 0,
                lsn: 263,
                term: 12,
            },
            &[0xAA; 128],
        )
        .expect("mid");

        let end_off = mid.len() as u64;
        let end_ctx = WalFrameContext {
            shard_uuid: shard,
            wal_gen: 50,
            frame_offset: end_off,
        };
        let end = encode_frame_to_vec(
            end_ctx,
            WalFrameMeta {
                flags: FLAG_CONT_END,
                record_count: 0,
                lsn: 264,
                term: 12,
            },
            &[0xBB; 64],
        )
        .expect("end");

        let r1 = WalRecord::index(
            SeqNo::new(19264).expect("seq"),
            PrimaryTerm::new(12),
            1,
            None,
            "656",
            br#"{"ok":1}"#.to_vec(),
        );
        let r2 = WalRecord::index(
            SeqNo::new(19265).expect("seq"),
            PrimaryTerm::new(12),
            1,
            None,
            "861",
            br#"{"ok":2}"#.to_vec(),
        );
        let mut seg50 = Vec::new();
        seg50.extend_from_slice(&mid);
        seg50.extend_from_slice(&end);
        let mut payload1 = Vec::new();
        r1.encode_into(&mut payload1).expect("enc1");
        let b1 = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 50,
                frame_offset: seg50.len() as u64,
            },
            WalFrameMeta {
                flags: FLAG_NONE,
                record_count: 1,
                lsn: 265,
                term: 12,
            },
            &payload1,
        )
        .expect("b1");
        seg50.extend_from_slice(&b1);
        let mut payload2 = Vec::new();
        r2.encode_into(&mut payload2).expect("enc2");
        let b2 = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 50,
                frame_offset: seg50.len() as u64,
            },
            WalFrameMeta {
                flags: FLAG_NONE,
                record_count: 1,
                lsn: 266,
                term: 12,
            },
            &payload2,
        )
        .expect("b2");
        seg50.extend_from_slice(&b2);

        // Fresh/disallowed mode refuses the orphan CONT_MID as interior corruption.
        let mut strict = WalReplayReader::new(shard);
        strict.replay_segment_slice(50, &seg50).expect("strict");
        let strict_res = strict.finish();
        let strict_trunc = strict_res.truncation.expect("must refuse");
        assert!(strict_trunc.is_interior_corruption);
        assert!(matches!(
            strict_trunc.reason,
            TruncationReason::InvalidContinuationTransition { .. }
        ));

        // Legacy retired-prefix mode skips 263..=264 and replays 265..=266 completely.
        let mut legacy = WalReplayReader::with_options(
            shard,
            WalReplayOptions::default().with_allow_leading_orphan_for_gen(Some(50)),
        );
        legacy.replay_segment_slice(50, &seg50).expect("legacy");
        let res = legacy.finish();
        assert!(res.is_clean(), "expected clean replay: {res:?}");
        assert_eq!(res.skipped_leading_orphan_frames, 2);
        assert_eq!(res.skipped_leading_orphan_lsn_range, Some((263, 264)));
        assert_eq!(res.last_lsn, Some(266));
        assert_eq!(res.into_records(), vec![r1, r2]);
    }

    #[test]
    fn corrupt_middle_frame_followed_by_valid_same_gen_frame_is_interior_corruption() {
        let shard = [0x55; 16];
        let r1 = WalRecord::index(
            SeqNo::new(1).expect("seq"),
            PrimaryTerm::INITIAL,
            1,
            None,
            "a",
            br#"{"v":1}"#.to_vec(),
        );
        let r2 = WalRecord::index(
            SeqNo::new(2).expect("seq"),
            PrimaryTerm::INITIAL,
            1,
            None,
            "b",
            br#"{"v":2}"#.to_vec(),
        );
        let r3 = WalRecord::index(
            SeqNo::new(3).expect("seq"),
            PrimaryTerm::INITIAL,
            1,
            None,
            "c",
            br#"{"v":3}"#.to_vec(),
        );
        let mut seg = Vec::new();
        for (lsn, rec) in [(1u64, &r1), (2, &r2), (3, &r3)] {
            let mut p = Vec::new();
            rec.encode_into(&mut p).expect("enc");
            let bytes = encode_frame_to_vec(
                WalFrameContext {
                    shard_uuid: shard,
                    wal_gen: 1,
                    frame_offset: seg.len() as u64,
                },
                WalFrameMeta {
                    flags: FLAG_NONE,
                    record_count: 1,
                    lsn,
                    term: 1,
                },
                &p,
            )
            .expect("frame");
            seg.extend_from_slice(&bytes);
        }
        // Corrupt the middle frame (lsn 2) while leaving lsn 3 intact.
        let corrupt_pos = WAL_BLOCK_SIZE + 50;
        seg[corrupt_pos] ^= 0xFF;

        let res = replay_slices(shard, [(1, seg.as_slice())]).expect("replay");
        let trunc = res.truncation.expect("truncation");
        assert!(trunc.is_interior_corruption);
        assert_eq!(trunc.offset, WAL_BLOCK_SIZE as u64);
        assert_eq!(trunc.last_valid_lsn, Some(1));
        assert_eq!(trunc.next_valid_lsn, Some(3));

        // By contrast, a corrupted final frame followed only by zeros is a torn tail.
        let mut tail_seg = seg[..2 * WAL_BLOCK_SIZE].to_vec();
        tail_seg.resize(4 * WAL_BLOCK_SIZE, 0);
        let tail_res = replay_slices(shard, [(1, tail_seg.as_slice())]).expect("tail replay");
        let tail_trunc = tail_res.truncation.expect("tail truncation");
        assert!(tail_trunc.is_torn_tail());
        assert_eq!(tail_trunc.next_valid_lsn, None);
        assert_eq!(tail_trunc.dropped_bytes, WAL_BLOCK_SIZE as u64);
    }

    #[test]
    fn leading_orphan_chain_spanning_two_files_and_refusing_corrupt_end() {
        let shard = [0x66; 16];
        let seg1 = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 5,
                frame_offset: 0,
            },
            WalFrameMeta {
                flags: FLAG_CONT_MID,
                record_count: 0,
                lsn: 10,
                term: 3,
            },
            &[0x11; 128],
        )
        .expect("seg1");
        let mut seg2 = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 6,
                frame_offset: 0,
            },
            WalFrameMeta {
                flags: FLAG_CONT_END,
                record_count: 0,
                lsn: 11,
                term: 3,
            },
            &[0x22; 64],
        )
        .expect("seg2");
        let r_after = WalRecord::index(
            SeqNo::new(99).expect("seq"),
            PrimaryTerm::new(3),
            1,
            None,
            "after",
            br#"{"ok":true}"#.to_vec(),
        );
        let mut p = Vec::new();
        r_after.encode_into(&mut p).expect("enc");
        let f_after = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 6,
                frame_offset: seg2.len() as u64,
            },
            WalFrameMeta {
                flags: FLAG_NONE,
                record_count: 1,
                lsn: 12,
                term: 3,
            },
            &p,
        )
        .expect("after");
        seg2.extend_from_slice(&f_after);

        let mut reader = WalReplayReader::with_options(
            shard,
            WalReplayOptions::default().with_allow_leading_orphan_for_gen(Some(5)),
        );
        reader.replay_segment_slice(5, &seg1).expect("s5");
        reader.replay_segment_slice(6, &seg2).expect("s6");
        let res = reader.finish();
        assert!(res.is_clean(), "{res:?}");
        assert_eq!(res.skipped_leading_orphan_frames, 2);
        assert_eq!(res.skipped_leading_orphan_lsn_range, Some((10, 11)));
        assert_eq!(res.into_records(), vec![r_after]);

        // Flip a byte inside seg2's CONT_END: must be refused, not skipped.
        let mut bad_seg2 = seg2;
        bad_seg2[50] ^= 0xFF;
        let mut bad_reader = WalReplayReader::with_options(
            shard,
            WalReplayOptions::default().with_allow_leading_orphan_for_gen(Some(5)),
        );
        bad_reader.replay_segment_slice(5, &seg1).expect("s5");
        bad_reader
            .replay_segment_slice(6, &bad_seg2)
            .expect("bad s6");
        let bad_res = bad_reader.finish();
        let trunc = bad_res.truncation.expect("must refuse corrupt CONT_END");
        assert!(trunc.is_interior_corruption);
    }

    #[test]
    fn read_full_or_eof_handles_interrupted_and_short_reads() {
        struct FlakyReader {
            data: Vec<u8>,
            pos: usize,
            interrupt_next: bool,
        }

        impl Read for FlakyReader {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.interrupt_next {
                    self.interrupt_next = false;
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "EINTR"));
                }
                if self.pos >= self.data.len() {
                    return Ok(0);
                }
                let take = buf.len().min(7).min(self.data.len() - self.pos);
                buf[..take].copy_from_slice(&self.data[self.pos..self.pos + take]);
                self.pos += take;
                self.interrupt_next = true;
                Ok(take)
            }
        }

        let shard = [0x55; 16];
        let frame = encode_frame_to_vec(
            WalFrameContext {
                shard_uuid: shard,
                wal_gen: 1,
                frame_offset: 0,
            },
            crate::wal::codec::WalFrameMeta {
                flags: 0,
                record_count: 0,
                lsn: 1,
                term: 1,
            },
            &[],
        )
        .expect("encode");

        let mut flaky = FlakyReader {
            data: frame,
            pos: 0,
            interrupt_next: true,
        };
        let mut reader = WalReplayReader::new(shard);
        reader.replay_segment_reader(1, &mut flaky).expect("replay");
        let res = reader.finish();
        assert!(res.is_clean());
        assert_eq!(res.valid_tail_offset(1), Some(WAL_BLOCK_SIZE as u64));
    }

    #[test]
    fn early_rotated_recycled_segment_with_non_magic_tail_recovers_next_gen_only_if_contiguous() {
        let shard = [0x6A; 16];
        let rec1 = WalRecord::index(
            SeqNo::new(1).expect("seq 1"),
            PrimaryTerm::INITIAL,
            1,
            None,
            "g3-a",
            b"ok-1".to_vec(),
        );
        let rec2 = WalRecord::index(
            SeqNo::new(2).expect("seq 2"),
            PrimaryTerm::INITIAL,
            1,
            None,
            "g3-b",
            b"ok-2".to_vec(),
        );
        let rec3 = WalRecord::index(
            SeqNo::new(3).expect("seq 3"),
            PrimaryTerm::INITIAL,
            1,
            None,
            "g3-c",
            b"ok-3".to_vec(),
        );
        let rec4 = WalRecord::index(
            SeqNo::new(4).expect("seq 4"),
            PrimaryTerm::INITIAL,
            1,
            None,
            "g4-a",
            b"ok-4".to_vec(),
        );

        let mut seg3 = Vec::with_capacity(WAL_BLOCK_SIZE * 4);
        for (idx, rec) in [&rec1, &rec2, &rec3].into_iter().enumerate() {
            let mut cursor =
                WalWriteCursor::new(shard, 3, (idx as u64) + 10, (WAL_BLOCK_SIZE * 4) as u64)
                    .expect("cursor")
                    .with_frame_offset((idx * WAL_BLOCK_SIZE) as u64)
                    .expect("off");
            let encoded = cursor
                .encode_records(1, std::slice::from_ref(rec))
                .expect("encode");
            seg3.extend_from_slice(&encoded[0].bytes);
        }
        // Stale second 4KB block of a prior 8KB frame at offset 12288 (non-magic payload bytes).
        seg3.extend_from_slice(&[0xDE; WAL_BLOCK_SIZE]);

        // Contiguous next generation (lsn == 13 == 12 + 1) recovers cleanly.
        let mut c4 = WalWriteCursor::new(shard, 4, 13, (WAL_BLOCK_SIZE * 4) as u64).expect("c4");
        let seg4 = c4
            .encode_records(1, std::slice::from_ref(&rec4))
            .expect("encode 4")[0]
            .bytes
            .clone();

        let res_ok =
            replay_slices(shard, [(3, seg3.as_slice()), (4, seg4.as_slice())]).expect("replay ok");
        assert!(
            res_ok.is_clean(),
            "unexpected truncation: {:?}",
            res_ok.truncation
        );
        assert_eq!(
            res_ok.valid_tail_offset(3),
            Some((WAL_BLOCK_SIZE * 3) as u64)
        );
        assert_eq!(res_ok.valid_tail_offset(4), Some(WAL_BLOCK_SIZE as u64));
        assert!(matches!(
            res_ok.segments[0].truncation.as_ref().map(|t| &t.reason),
            Some(TruncationReason::BadMagic { .. })
        ));
        assert_eq!(
            res_ok.into_records(),
            vec![rec1.clone(), rec2.clone(), rec3.clone(), rec4.clone()]
        );

        // Non-contiguous next generation (lsn gap 14 != 12 + 1) must halt and surface BadMagic.
        let mut c4_gap =
            WalWriteCursor::new(shard, 4, 14, (WAL_BLOCK_SIZE * 4) as u64).expect("c4 gap");
        let seg4_gap = c4_gap
            .encode_records(1, std::slice::from_ref(&rec4))
            .expect("encode gap")[0]
            .bytes
            .clone();

        let res_gap = replay_slices(shard, [(3, seg3.as_slice()), (4, seg4_gap.as_slice())])
            .expect("replay gap");
        assert!(!res_gap.is_clean());
        assert_eq!(res_gap.truncation.as_ref().map(|t| t.wal_gen), Some(3));
        assert_eq!(
            res_gap.truncation.as_ref().map(|t| t.offset),
            Some((WAL_BLOCK_SIZE * 3) as u64)
        );
        assert!(matches!(
            res_gap.truncation.as_ref().map(|t| &t.reason),
            Some(TruncationReason::BadMagic { .. })
        ));
        assert_eq!(res_gap.into_records(), vec![rec1, rec2, rec3]);
    }

    #[test]
    fn review3_recycled_tail_in_g_then_torn_first_write_in_g_plus_1_is_unconfirmed_end() {
        let shard = [0x71; 16];
        let enc_rec = |wal_gen: u64, off: u64, lsn: u64, seq: u64, id: &str| {
            let r = WalRecord::index(
                SeqNo::new(seq).expect("seq"),
                PrimaryTerm::new(1),
                1,
                None,
                id,
                b"v".to_vec(),
            );
            let mut p = Vec::new();
            r.encode_into(&mut p).expect("enc");
            encode_frame_to_vec(
                WalFrameContext {
                    shard_uuid: shard,
                    wal_gen,
                    frame_offset: off,
                },
                WalFrameMeta {
                    flags: FLAG_NONE,
                    record_count: 1,
                    lsn,
                    term: 1,
                },
                &p,
            )
            .expect("frame")
        };

        // Gen 5: confirmed frame (lsn 1) followed by recycled stale frame from gen 1.
        let mut g5 = enc_rec(5, 0, 1, 0, "ok-0");
        g5.extend_from_slice(&enc_rec(1, WAL_BLOCK_SIZE as u64, 1, 0, "stale-old"));
        // Gen 6: first write (lsn 2) has intact header, corrupted/missing trailer (power loss).
        let mut g6 = enc_rec(6, 0, 2, 1, "torn-1");
        let last = g6.len() - 1;
        g6[last] ^= 0xFF;

        let res = replay_slices(shard, [(5, g5.as_slice()), (6, g6.as_slice())]).expect("replay");
        let trunc = res.truncation.as_ref().expect("torn tail recorded");
        assert!(
            !trunc.is_interior_corruption,
            "recycled tail in G + torn first write in G+1 with nothing intact behind must be unconfirmed end: {trunc:?}"
        );
        let tail_gens: Vec<u64> = res.torn_tails.iter().map(|t| t.wal_gen).collect();
        assert!(
            tail_gens.contains(&5) && tail_gens.contains(&6),
            "both G and G+1 must be queued for durable zeroing: {tail_gens:?}"
        );
        assert_eq!(
            res.records().map(|r| r.id.as_str()).collect::<Vec<_>>(),
            vec!["ok-0"]
        );
    }
}
