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
}

impl Default for WalReplayOptions {
    fn default() -> Self {
        Self {
            verify_zero_padding: true,
            max_frame_bytes: DEFAULT_WAL_SEGMENT_SIZE as usize,
            max_continuation_bytes: MAX_CONTINUATION_PAYLOAD_BYTES,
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
    /// `true` when replay hit EOF cleanly after stopping at a recycled prior-generation frame
    /// (same-segment `TrailerChecksumMismatch` with `lsn <= committed_lsn`) on the final segment.
    pub recycled_stale_tail_at_eof: bool,
    /// Total continuation fragments atomically discarded due to truncation or missing `CONT_END`.
    pub discarded_continuation_frames: usize,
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
}

impl PendingContinuation {
    fn record_frame_delta(&mut self, seg_idx: usize, new_tail_offset: u64) {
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
    pending_recycled_tail: Option<WalTruncation>,
    pending_recycled_is_trailer_mismatch: bool,
    discarded_continuation_frames: usize,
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
            pending_recycled_tail: None,
            pending_recycled_is_trailer_mismatch: false,
            discarded_continuation_frames: 0,
            halted: false,
            pending: None,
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
        while (offset as usize) < data.len() {
            let sub = &data[offset as usize..];
            let header = match WalFrameHeader::from_bytes(sub) {
                Ok(hdr) => hdr,
                Err(WalCodecError::ZeroTail) => {
                    if self.pending_recycled_tail.is_some() {
                        self.promote_pending_recycled_tail();
                    } else {
                        self.segments[seg_idx].reached_zero_tail = true;
                    }
                    break;
                }
                Err(err) => {
                    self.record_error_or_recycled_tail(
                        seg_idx,
                        wal_gen,
                        offset,
                        TruncationReason::from_codec_error(err),
                    );
                    break;
                }
            };

            let layout = match self.validate_frame_layout(seg_idx, wal_gen, offset, header) {
                Some(layout) => layout,
                None => break,
            };

            if !self.process_frame_slice(seg_idx, wal_gen, offset, header, layout, sub) {
                break;
            }
            offset += layout.frame_bytes as u64;
        }
        if offset == 0 && self.pending_recycled_tail.is_some() {
            self.promote_pending_recycled_tail();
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
        loop {
            let got =
                read_full_or_eof(reader, &mut header_block).map_err(|err| WalReplayError::Io {
                    wal_gen,
                    offset,
                    reason: err.to_string(),
                })?;
            if got == 0 {
                if offset == 0 && self.pending_recycled_tail.is_some() {
                    self.promote_pending_recycled_tail();
                }
                break;
            }

            let header = match WalFrameHeader::from_bytes(&header_block[..got]) {
                Ok(hdr) => hdr,
                Err(WalCodecError::ZeroTail) => {
                    if self.pending_recycled_tail.is_some() {
                        self.promote_pending_recycled_tail();
                    } else {
                        self.segments[seg_idx].reached_zero_tail = true;
                    }
                    break;
                }
                Err(err) => {
                    self.record_error_or_recycled_tail(
                        seg_idx,
                        wal_gen,
                        offset,
                        TruncationReason::from_codec_error(err),
                    );
                    break;
                }
            };

            let layout = match self.validate_frame_layout(seg_idx, wal_gen, offset, header) {
                Some(layout) => layout,
                None => break,
            };

            if got < WAL_BLOCK_SIZE {
                self.record_error_or_recycled_tail(
                    seg_idx,
                    wal_gen,
                    offset,
                    TruncationReason::TruncatedFrame {
                        expected: layout.frame_bytes,
                        available: got,
                    },
                );
                break;
            }

            let continue_scan = if layout.frame_bytes == WAL_BLOCK_SIZE {
                self.process_frame_slice(seg_idx, wal_gen, offset, header, layout, &header_block)
            } else {
                let mut frame_buf = vec![0u8; layout.frame_bytes];
                frame_buf[..WAL_BLOCK_SIZE].copy_from_slice(&header_block);
                let rem_got =
                    read_full_or_eof(reader, &mut frame_buf[WAL_BLOCK_SIZE..]).map_err(|err| {
                        WalReplayError::Io {
                            wal_gen,
                            offset: offset + WAL_BLOCK_SIZE as u64,
                            reason: err.to_string(),
                        }
                    })?;
                let available = WAL_BLOCK_SIZE + rem_got;
                if available < layout.frame_bytes {
                    self.record_error_or_recycled_tail(
                        seg_idx,
                        wal_gen,
                        offset,
                        TruncationReason::TruncatedFrame {
                            expected: layout.frame_bytes,
                            available,
                        },
                    );
                    false
                } else {
                    self.process_frame_slice(seg_idx, wal_gen, offset, header, layout, &frame_buf)
                }
            };

            if !continue_scan {
                break;
            }
            offset += layout.frame_bytes as u64;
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
                    if self.pending_recycled_tail.is_some() {
                        self.promote_pending_recycled_tail();
                    } else {
                        self.segments[seg_idx].reached_zero_tail = true;
                    }
                    break;
                }
                Err(err) => {
                    self.record_error_or_recycled_tail(
                        seg_idx,
                        wal_gen,
                        offset,
                        TruncationReason::from_codec_error(err),
                    );
                    break;
                }
            };

            let layout = match self.validate_frame_layout(seg_idx, wal_gen, offset, header) {
                Some(layout) => layout,
                None => break,
            };

            if got < WAL_BLOCK_SIZE {
                self.record_error_or_recycled_tail(
                    seg_idx,
                    wal_gen,
                    offset,
                    TruncationReason::TruncatedFrame {
                        expected: layout.frame_bytes,
                        available: got,
                    },
                );
                break;
            }

            let continue_scan = if layout.frame_bytes == WAL_BLOCK_SIZE {
                self.process_frame_slice(
                    seg_idx,
                    wal_gen,
                    offset,
                    header,
                    layout,
                    &header_buf[..WAL_BLOCK_SIZE],
                )
            } else {
                let mut frame_buf = vec![0u8; layout.frame_bytes];
                frame_buf[..WAL_BLOCK_SIZE].copy_from_slice(&header_buf[..WAL_BLOCK_SIZE]);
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
                    self.record_error_or_recycled_tail(
                        seg_idx,
                        wal_gen,
                        offset,
                        TruncationReason::TruncatedFrame {
                            expected: layout.frame_bytes,
                            available,
                        },
                    );
                    false
                } else {
                    self.process_frame_slice(seg_idx, wal_gen, offset, header, layout, &frame_buf)
                }
            };

            if !continue_scan {
                break;
            }
            offset += layout.frame_bytes as u64;
        }
        if offset == 0 && self.pending_recycled_tail.is_some() {
            self.promote_pending_recycled_tail();
        }

        Ok(())
    }

    /// Finalizes replay, atomically discarding any incomplete `CONTINUATION` chain lacking `CONT_END`.
    #[must_use]
    pub fn finish(mut self) -> WalReplayResult {
        if let Some(chain) = self.pending.take() {
            self.discarded_continuation_frames += chain.frame_count;
            let incomplete = WalTruncation {
                wal_gen: chain.start_wal_gen,
                offset: chain.start_frame_offset,
                reason: TruncationReason::IncompleteContinuationChain {
                    start_wal_gen: chain.start_wal_gen,
                    start_offset: chain.start_frame_offset,
                    discarded_frames: chain.frame_count,
                },
            };
            self.segments[chain.start_seg_idx]
                .truncation
                .get_or_insert_with(|| incomplete.clone());
            self.truncation.get_or_insert(incomplete);
        }

        let mut recycled_stale_tail_at_eof = false;
        if let Some(prev_trunc) = self.pending_recycled_tail.take() {
            recycled_stale_tail_at_eof =
                self.pending_recycled_is_trailer_mismatch && self.pending.is_none();
            self.pending_recycled_is_trailer_mismatch = false;
            self.truncation.get_or_insert(prev_trunc);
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
            recycled_stale_tail_at_eof,
            discarded_continuation_frames: self.discarded_continuation_frames,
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
        &mut self,
        seg_idx: usize,
        wal_gen: u64,
        offset: u64,
        header: WalFrameHeader,
    ) -> Option<WalFrameLayout> {
        let layout = match header.layout() {
            Ok(layout) => layout,
            Err(err) => {
                self.record_error_or_recycled_tail(
                    seg_idx,
                    wal_gen,
                    offset,
                    TruncationReason::from_codec_error(err),
                );
                return None;
            }
        };
        if layout.frame_bytes > self.options.max_frame_bytes {
            self.record_error_or_recycled_tail(
                seg_idx,
                wal_gen,
                offset,
                TruncationReason::FrameTooLarge {
                    frame_bytes: layout.frame_bytes,
                    max_frame_bytes: self.options.max_frame_bytes,
                },
            );
            return None;
        }
        Some(layout)
    }

    /// Validates and applies one frame starting at `frame_slice[0]`.
    ///
    /// Returns `true` if scanning should continue to the next frame in this segment.
    fn process_frame_slice(
        &mut self,
        seg_idx: usize,
        wal_gen: u64,
        offset: u64,
        header: WalFrameHeader,
        layout: WalFrameLayout,
        frame_slice: &[u8],
    ) -> bool {
        let ctx = WalFrameContext {
            shard_uuid: self.shard_uuid,
            wal_gen,
            frame_offset: offset,
        };
        let decoded = match decode_frame(frame_slice, ctx, self.options.verify_zero_padding) {
            Ok(frame) => frame,
            Err(WalCodecError::TrailerChecksumMismatch { expected, actual }) => {
                // Recycled prior-generation segments can leave stale frames whose LSN is <= the
                // latest committed LSN. Stop scanning this segment without halting later segments
                // unless the next segment fails the exact contiguous-LSN check.
                if self.pending_recycled_tail.is_none()
                    && self.can_defer_recycled_tail()
                    && self.committed_lsn.is_some_and(|prev| header.lsn <= prev)
                {
                    self.record_recycled_tail_stop(
                        seg_idx,
                        wal_gen,
                        offset,
                        TruncationReason::TrailerChecksumMismatch { expected, actual },
                        true,
                    );
                    return false;
                }
                self.record_hard_truncation(
                    seg_idx,
                    wal_gen,
                    offset,
                    TruncationReason::TrailerChecksumMismatch { expected, actual },
                );
                return false;
            }
            Err(err) => {
                self.record_error_or_recycled_tail(
                    seg_idx,
                    wal_gen,
                    offset,
                    TruncationReason::from_codec_error(err),
                );
                return false;
            }
        };

        if decoded.header.is_compressed() {
            self.record_error_or_recycled_tail(
                seg_idx,
                wal_gen,
                offset,
                TruncationReason::UnsupportedCompression,
            );
            return false;
        }

        let kind = match decoded.header.continuation_kind() {
            Ok(kind) => kind,
            Err(err) => {
                self.record_error_or_recycled_tail(
                    seg_idx,
                    wal_gen,
                    offset,
                    TruncationReason::from_codec_error(err),
                );
                return false;
            }
        };

        if self.pending_recycled_tail.is_some() {
            // Only accept resuming after a deferred recycled tail when the next segment begins
            // cleanly with a Standalone/CONT_START frame at the exact next LSN and non-regressing term.
            let contiguous_ok = self.pending.is_none()
                && matches!(kind, ContinuationKind::Standalone | ContinuationKind::Start)
                && self.committed_lsn.and_then(|prev| prev.checked_add(1))
                    == Some(decoded.header.lsn)
                && self
                    .committed_term
                    .is_none_or(|prev| decoded.header.term >= prev);
            if !contiguous_ok {
                self.promote_pending_recycled_tail();
                return false;
            }
            self.pending_recycled_tail = None;
            self.pending_recycled_is_trailer_mismatch = false;
        }

        let next_offset = offset + layout.frame_bytes as u64;
        if self.pending.is_none() {
            match kind {
                ContinuationKind::Standalone => {
                    if !self.check_fresh_lsn_term(seg_idx, wal_gen, offset, decoded.header) {
                        return false;
                    }
                    let records = match decode_records(decoded.payload, decoded.header.record_count)
                    {
                        Ok(records) => records,
                        Err(err) => {
                            self.record_hard_truncation(
                                seg_idx,
                                wal_gen,
                                offset,
                                TruncationReason::CorruptRecordPayload {
                                    reason: err.to_string(),
                                },
                            );
                            return false;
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
                    true
                }
                ContinuationKind::Start => {
                    if !self.check_fresh_lsn_term(seg_idx, wal_gen, offset, decoded.header) {
                        return false;
                    }
                    if decoded.payload.len() > self.options.max_continuation_bytes {
                        self.record_hard_truncation(
                            seg_idx,
                            wal_gen,
                            offset,
                            TruncationReason::ContinuationPayloadLimitExceeded {
                                accumulated: decoded.payload.len(),
                                max_bytes: self.options.max_continuation_bytes,
                            },
                        );
                        return false;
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
                    });
                    true
                }
                ContinuationKind::Mid | ContinuationKind::End => {
                    self.record_hard_truncation(
                        seg_idx,
                        wal_gen,
                        offset,
                        TruncationReason::InvalidContinuationTransition {
                            expected: "Standalone or CONT_START",
                            found: kind,
                        },
                    );
                    false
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
                self.record_hard_truncation(seg_idx, wal_gen, offset, reason);
                return false;
            }

            {
                let chain = self.pending.as_mut().expect("pending checked Some");
                chain.payload.extend_from_slice(decoded.payload);
                chain.last_lsn = decoded.header.lsn;
                chain.frame_count += 1;
                chain.record_frame_delta(seg_idx, next_offset);
            }

            if kind == ContinuationKind::End {
                let chain = self.pending.take().expect("pending checked Some");
                let records = match decode_records(&chain.payload, chain.expected_record_count) {
                    Ok(records) => records,
                    Err(err) => {
                        self.discarded_continuation_frames += chain.frame_count;
                        self.record_hard_truncation(
                            seg_idx,
                            wal_gen,
                            offset,
                            TruncationReason::CorruptRecordPayload {
                                reason: err.to_string(),
                            },
                        );
                        return false;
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
            true
        }
    }

    fn check_fresh_lsn_term(
        &mut self,
        seg_idx: usize,
        wal_gen: u64,
        offset: u64,
        header: WalFrameHeader,
    ) -> bool {
        if let Some(previous) = self.committed_lsn
            && header.lsn <= previous
        {
            self.record_hard_truncation(
                seg_idx,
                wal_gen,
                offset,
                TruncationReason::NonMonotonicLsn {
                    previous,
                    found: header.lsn,
                },
            );
            return false;
        }
        if let Some(previous) = self.committed_term
            && header.term < previous
        {
            self.record_hard_truncation(
                seg_idx,
                wal_gen,
                offset,
                TruncationReason::NonMonotonicTerm {
                    previous,
                    found: header.term,
                },
            );
            return false;
        }
        true
    }

    fn can_defer_recycled_tail(&self) -> bool {
        self.pending.is_none() && self.committed_lsn.is_some()
    }

    fn record_recycled_tail_stop(
        &mut self,
        seg_idx: usize,
        wal_gen: u64,
        offset: u64,
        reason: TruncationReason,
        is_trailer_mismatch: bool,
    ) {
        let trunc = WalTruncation {
            wal_gen,
            offset,
            reason,
        };
        self.segments[seg_idx]
            .truncation
            .get_or_insert_with(|| trunc.clone());
        self.pending_recycled_tail = Some(trunc);
        self.pending_recycled_is_trailer_mismatch = is_trailer_mismatch;
    }

    fn record_error_or_recycled_tail(
        &mut self,
        seg_idx: usize,
        wal_gen: u64,
        offset: u64,
        reason: TruncationReason,
    ) {
        if self.pending_recycled_tail.is_none() && self.can_defer_recycled_tail() {
            self.record_recycled_tail_stop(seg_idx, wal_gen, offset, reason, false);
        } else {
            self.record_hard_truncation(seg_idx, wal_gen, offset, reason);
        }
    }

    fn promote_pending_recycled_tail(&mut self) {
        self.pending_recycled_is_trailer_mismatch = false;
        if let Some(prev_trunc) = self.pending_recycled_tail.take() {
            self.truncation.get_or_insert(prev_trunc);
            self.halted = true;
        }
    }

    fn record_hard_truncation(
        &mut self,
        seg_idx: usize,
        wal_gen: u64,
        offset: u64,
        reason: TruncationReason,
    ) {
        self.promote_pending_recycled_tail();
        if let Some(chain) = self.pending.take() {
            self.discarded_continuation_frames += chain.frame_count;
        }
        let trunc = WalTruncation {
            wal_gen,
            offset,
            reason,
        };
        self.segments[seg_idx]
            .truncation
            .get_or_insert_with(|| trunc.clone());
        self.truncation.get_or_insert(trunc);
        self.halted = true;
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

async fn read_file_into_aligned_buf<F: RandomReadWrite>(
    file: &F,
    pool: &Arc<AlignedBufPool>,
    wal_gen: u64,
    offset: u64,
    len: usize,
) -> Result<crate::aligned_buf::AlignedBuf, WalReplayError> {
    let first = pool.acquire(len);
    let (res, first) = file.read_at(offset, len, first).await;
    let first_n = res.map_err(|err| WalReplayError::Io {
        wal_gen,
        offset,
        reason: err.to_string(),
    })?;
    if first_n == 0 || first_n >= len {
        return Ok(first);
    }

    let mut acc = first;
    let mut filled = first_n;
    while filled < len {
        let req = len - filled;
        let tmp = pool.acquire(req);
        let (res, tmp) = file.read_at(offset + filled as u64, req, tmp).await;
        let n = res.map_err(|err| WalReplayError::Io {
            wal_gen,
            offset: offset + filled as u64,
            reason: err.to_string(),
        })?;
        if n == 0 {
            break;
        }
        acc.extend_from_slice(&tmp[..n]);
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
    let mut filled = 0usize;
    while filled < len {
        let req = (len - filled).min(FILE_READ_CHUNK_BYTES);
        let buf = pool.acquire(req);
        let (res, buf) = file.read_at(offset + filled as u64, req, buf).await;
        let n = res.map_err(|err| WalReplayError::Io {
            wal_gen,
            offset: offset + filled as u64,
            reason: err.to_string(),
        })?;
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
    use crate::wal::codec::{WalWriteCursor, encode_frame_to_vec};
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
}
