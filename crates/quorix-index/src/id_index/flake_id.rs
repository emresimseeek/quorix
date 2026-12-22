//! URL-safe Base64 20-char `FlakeID` generator and Auto-ID fast-path (`SYSTEM-LIFECYCLES.md §1`).
//!
//! Layout (`120` bits / `15` raw bytes, big-endian, exact 20-char unpadded URL-safe Base64):
//! - `bytes[0..6]`: 48-bit Unix millisecond timestamp
//! - `bytes[6..8]`: 16-bit monotonic sequence within the millisecond
//! - `bytes[8..14]`: 48-bit node entropy drawn once from [`QuorixRng`]
//! - `bytes[14]`: 8-bit tie-breaker (rotated only on 48-bit timestamp saturation)

use std::fmt;
use std::str::FromStr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use quorix_common::{OsRng, QuorixClock, QuorixRng, SystemClock};

use crate::id_index::IdIndexError;
use crate::id_index::doc_lock::{DocIdLockGuard, DocIdLockTable};
use crate::id_index::section::{IdEntry, IdPrimaryIndexReader};

/// Raw byte length of a [`FlakeId`] (`120` bits = `15` bytes).
pub const FLAKE_ID_BYTES: usize = 15;

/// Canonical unpadded URL-safe Base64 string length of a [`FlakeId`] (`20` chars).
pub const FLAKE_ID_ENCODED_LEN: usize = 20;

const BASE64_URL_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

const SEQ_BITS: u32 = 16;
const SEQ_MASK: u64 = (1u64 << SEQ_BITS) - 1;

/// 120-bit big-endian unique identifier encoded canonically as 20 URL-safe Base64 characters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FlakeId([u8; FLAKE_ID_BYTES]);

impl FlakeId {
    /// Maximum 48-bit millisecond timestamp representable in a [`FlakeId`].
    pub const MAX_TIMESTAMP_MS: u64 = (1u64 << 48) - 1;

    /// Wraps a raw 15-byte big-endian [`FlakeId`].
    #[inline]
    #[must_use]
    pub const fn from_bytes(bytes: [u8; FLAKE_ID_BYTES]) -> Self {
        Self(bytes)
    }

    /// Borrows the raw 15-byte big-endian storage.
    #[inline]
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; FLAKE_ID_BYTES] {
        &self.0
    }

    /// Returns the raw 15-byte big-endian storage by value.
    #[inline]
    #[must_use]
    pub const fn to_bytes(self) -> [u8; FLAKE_ID_BYTES] {
        self.0
    }

    /// Constructs a validated [`FlakeId`] from its four fields, rejecting timestamps > 48 bits.
    pub fn from_parts(
        timestamp_ms: u64,
        sequence: u16,
        node_entropy: [u8; 6],
        tie_breaker: u8,
    ) -> Result<Self, IdIndexError> {
        if timestamp_ms > Self::MAX_TIMESTAMP_MS {
            return Err(IdIndexError::InvalidFlakeId {
                reason: format!(
                    "timestamp_ms ({timestamp_ms}) exceeds 48-bit max ({})",
                    Self::MAX_TIMESTAMP_MS
                ),
            });
        }
        Ok(Self::from_parts_unchecked(
            timestamp_ms,
            sequence,
            node_entropy,
            tie_breaker,
        ))
    }

    #[inline]
    const fn from_parts_unchecked(
        timestamp_ms: u64,
        sequence: u16,
        node_entropy: [u8; 6],
        tie_breaker: u8,
    ) -> Self {
        let ts = timestamp_ms.to_be_bytes();
        let seq = sequence.to_be_bytes();
        Self([
            ts[2],
            ts[3],
            ts[4],
            ts[5],
            ts[6],
            ts[7],
            seq[0],
            seq[1],
            node_entropy[0],
            node_entropy[1],
            node_entropy[2],
            node_entropy[3],
            node_entropy[4],
            node_entropy[5],
            tie_breaker,
        ])
    }

    /// Extracts the 48-bit Unix millisecond timestamp.
    #[inline]
    #[must_use]
    pub const fn timestamp_ms(self) -> u64 {
        u64::from_be_bytes([
            0, 0, self.0[0], self.0[1], self.0[2], self.0[3], self.0[4], self.0[5],
        ])
    }

    /// Extracts the 16-bit monotonic per-millisecond sequence counter.
    #[inline]
    #[must_use]
    pub const fn sequence(self) -> u16 {
        u16::from_be_bytes([self.0[6], self.0[7]])
    }

    /// Extracts the 48-bit node entropy field.
    #[inline]
    #[must_use]
    pub const fn node_entropy(self) -> [u8; 6] {
        [
            self.0[8], self.0[9], self.0[10], self.0[11], self.0[12], self.0[13],
        ]
    }

    /// Extracts the 8-bit tie-breaker byte.
    #[inline]
    #[must_use]
    pub const fn tie_breaker(self) -> u8 {
        self.0[14]
    }

    /// Encodes this ID into an exact 20-byte ASCII unpadded URL-safe Base64 buffer.
    #[must_use]
    pub const fn encode_base64_url(&self) -> [u8; FLAKE_ID_ENCODED_LEN] {
        let mut out = [0u8; FLAKE_ID_ENCODED_LEN];
        let mut i = 0usize;
        while i < 5 {
            let b0 = self.0[i * 3];
            let b1 = self.0[i * 3 + 1];
            let b2 = self.0[i * 3 + 2];

            out[i * 4] = BASE64_URL_ALPHABET[(b0 >> 2) as usize];
            out[i * 4 + 1] = BASE64_URL_ALPHABET[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize];
            out[i * 4 + 2] = BASE64_URL_ALPHABET[(((b1 & 0x0F) << 2) | (b2 >> 6)) as usize];
            out[i * 4 + 3] = BASE64_URL_ALPHABET[(b2 & 0x3F) as usize];
            i += 1;
        }
        out
    }

    /// Formats this ID as an owned 20-character unpadded URL-safe Base64 `String`.
    #[must_use]
    pub fn to_base64_url_string(&self) -> String {
        let buf = self.encode_base64_url();
        let s = std::str::from_utf8(&buf).expect("base64url ASCII is always valid UTF-8");
        s.to_owned()
    }

    /// Decodes a canonical 20-character unpadded URL-safe Base64 string (`A-Za-z0-9-_`).
    pub fn decode_base64_url(s: &str) -> Result<Self, IdIndexError> {
        let bytes = s.as_bytes();
        if bytes.len() != FLAKE_ID_ENCODED_LEN {
            return Err(IdIndexError::InvalidFlakeId {
                reason: format!(
                    "expected {FLAKE_ID_ENCODED_LEN} URL-safe base64 characters, got {}",
                    bytes.len()
                ),
            });
        }

        let mut vals = [0u8; FLAKE_ID_ENCODED_LEN];
        for (idx, &ch) in bytes.iter().enumerate() {
            vals[idx] = decode_base64_url_byte(ch).ok_or_else(|| IdIndexError::InvalidFlakeId {
                reason: format!("invalid URL-safe base64 byte {ch:#04x} at index {idx}"),
            })?;
        }

        let mut out = [0u8; FLAKE_ID_BYTES];
        for i in 0..5 {
            let v0 = vals[i * 4];
            let v1 = vals[i * 4 + 1];
            let v2 = vals[i * 4 + 2];
            let v3 = vals[i * 4 + 3];

            out[i * 3] = (v0 << 2) | (v1 >> 4);
            out[i * 3 + 1] = (v1 << 4) | (v2 >> 2);
            out[i * 3 + 2] = (v2 << 6) | v3;
        }
        Ok(Self(out))
    }
}

impl fmt::Display for FlakeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let buf = self.encode_base64_url();
        let s = std::str::from_utf8(&buf).expect("base64url ASCII is always valid UTF-8");
        f.write_str(s)
    }
}

impl FromStr for FlakeId {
    type Err = IdIndexError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::decode_base64_url(s)
    }
}

#[inline]
const fn decode_base64_url_byte(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'-' => Some(62),
        b'_' => Some(63),
        _ => None,
    }
}

/// Thread-safe, lock-free-fast-path [`FlakeId`] generator parameterized by [`QuorixClock`] and
/// [`QuorixRng`] for deterministic simulation testing (DST).
///
/// Packs the next `(timestamp_ms: 48, sequence: 16)` pair into a single `AtomicU64` so
/// same-millisecond bursts and minor backward wall-clock jumps remain strictly monotonic and
/// duplicate-free.
#[derive(Debug)]
pub struct FlakeIdGenerator<C: QuorixClock, R: QuorixRng> {
    clock: C,
    rng: Mutex<R>,
    node_entropy: [u8; 6],
    state: AtomicU64,
    tie_breaker: AtomicU8,
}

impl FlakeIdGenerator<SystemClock, OsRng> {
    /// Creates a production generator backed by [`SystemClock`] and [`OsRng`].
    #[must_use]
    pub fn system() -> Self {
        Self::new(SystemClock::new(), OsRng::new())
    }
}

impl<C: QuorixClock, R: QuorixRng> FlakeIdGenerator<C, R> {
    /// Creates a generator drawing its 48-bit `node_entropy` and initial 8-bit `tie_breaker`
    /// from `rng`.
    #[must_use]
    pub fn new(clock: C, mut rng: R) -> Self {
        let mut seed_bytes = [0u8; 7];
        rng.fill_bytes(&mut seed_bytes);
        let node_entropy = [
            seed_bytes[0],
            seed_bytes[1],
            seed_bytes[2],
            seed_bytes[3],
            seed_bytes[4],
            seed_bytes[5],
        ];
        Self {
            clock,
            rng: Mutex::new(rng),
            node_entropy,
            state: AtomicU64::new(0),
            tie_breaker: AtomicU8::new(seed_bytes[6]),
        }
    }

    /// Borrows the underlying clock.
    #[inline]
    #[must_use]
    pub const fn clock(&self) -> &C {
        &self.clock
    }

    /// Returns the 48-bit node entropy embedded in every generated ID.
    #[inline]
    #[must_use]
    pub const fn node_entropy(&self) -> [u8; 6] {
        self.node_entropy
    }

    /// Returns the current 8-bit tie-breaker byte.
    #[inline]
    #[must_use]
    pub fn tie_breaker(&self) -> u8 {
        self.tie_breaker.load(Ordering::Relaxed)
    }

    /// Generates the next monotonically ordered unique [`FlakeId`].
    pub fn next_id(&self) -> FlakeId {
        let now_ms = self.clock.now_unix_ms().min(FlakeId::MAX_TIMESTAMP_MS);
        let mut current = self.state.load(Ordering::Relaxed);

        loop {
            let next_ts = current >> SEQ_BITS;
            let next_seq = (current & SEQ_MASK) as u16;

            let (alloc_ts, alloc_seq, store_state, bump_tie_breaker) = if now_ms > next_ts {
                (now_ms, 0u16, (now_ms << SEQ_BITS) | 1, false)
            } else if next_seq < u16::MAX {
                let updated = (next_ts << SEQ_BITS) | u64::from(next_seq + 1);
                (next_ts, next_seq, updated, false)
            } else if next_ts < FlakeId::MAX_TIMESTAMP_MS {
                let updated = (next_ts + 1) << SEQ_BITS;
                (next_ts, next_seq, updated, false)
            } else {
                // 48-bit timestamp saturation: wrap sequence and advance tie_breaker.
                (next_ts, next_seq, next_ts << SEQ_BITS, true)
            };

            match self.state.compare_exchange_weak(
                current,
                store_state,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    let tb = if bump_tie_breaker {
                        self.rotate_tie_breaker()
                    } else {
                        self.tie_breaker.load(Ordering::Relaxed)
                    };
                    return FlakeId::from_parts_unchecked(
                        alloc_ts,
                        alloc_seq,
                        self.node_entropy,
                        tb,
                    );
                }
                Err(observed) => current = observed,
            }
        }
    }

    fn rotate_tie_breaker(&self) -> u8 {
        let prev = self.tie_breaker.fetch_add(1, Ordering::AcqRel);
        if prev == u8::MAX {
            let mut rng = match self.rng.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let mut b = [0u8; 1];
            rng.fill_bytes(&mut b);
            self.tie_breaker.store(b[0], Ordering::Release);
            b[0]
        } else {
            prev.wrapping_add(1)
        }
    }
}

/// Distinguishes caller-supplied `_id` values from server-generated append-only [`FlakeId`]s.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum DocumentId {
    /// Client-supplied document `_id` requiring `docIdLock` + Bloom/index checks.
    UserProvided(String),
    /// Server-generated globally unique [`FlakeId`] eligible for [`IdWritePath::AutoIdFastPath`].
    AutoGenerated(FlakeId),
}

impl DocumentId {
    /// Constructs a validated user-provided `_id`, rejecting empty strings.
    pub fn user_provided(id: impl Into<String>) -> Result<Self, IdIndexError> {
        let id = id.into();
        if id.is_empty() {
            return Err(IdIndexError::EmptyDocumentId);
        }
        Ok(Self::UserProvided(id))
    }

    /// Wraps an already-generated [`FlakeId`] as an auto-generated document ID.
    #[inline]
    #[must_use]
    pub const fn auto_generated(id: FlakeId) -> Self {
        Self::AutoGenerated(id)
    }

    /// Generates a fresh [`DocumentId::AutoGenerated`] via `generator`.
    #[inline]
    pub fn generate<C: QuorixClock, R: QuorixRng>(generator: &FlakeIdGenerator<C, R>) -> Self {
        Self::AutoGenerated(generator.next_id())
    }

    /// Returns `true` for server-generated [`FlakeId`] IDs.
    #[inline]
    #[must_use]
    pub const fn is_auto_generated(&self) -> bool {
        matches!(self, Self::AutoGenerated(_))
    }

    /// Returns `true` for client-supplied `_id` strings.
    #[inline]
    #[must_use]
    pub const fn is_user_provided(&self) -> bool {
        matches!(self, Self::UserProvided(_))
    }

    /// Borrows the canonical string form without heap-allocating for [`FlakeId`].
    pub fn with_str<T>(&self, f: impl FnOnce(&str) -> T) -> T {
        match self {
            Self::UserProvided(id) => f(id.as_str()),
            Self::AutoGenerated(flake) => {
                let buf = flake.encode_base64_url();
                let s = std::str::from_utf8(&buf).expect("base64url ASCII is always valid UTF-8");
                f(s)
            }
        }
    }

    /// Returns the canonical owned string representation.
    #[must_use]
    pub fn to_id_string(&self) -> String {
        match self {
            Self::UserProvided(id) => id.clone(),
            Self::AutoGenerated(flake) => flake.to_base64_url_string(),
        }
    }

    /// Selects the write-path strategy for this document ID.
    #[inline]
    #[must_use]
    pub const fn write_path(&self) -> IdWritePath {
        IdWritePath::for_document_id(self)
    }
}

impl fmt::Display for DocumentId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UserProvided(id) => f.write_str(id),
            Self::AutoGenerated(flake) => fmt::Display::fmt(flake, f),
        }
    }
}

/// Write-path classification controlling `docIdLock` and Bloom/index probing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdWritePath {
    /// Append-only server-generated [`FlakeId`]: skips `docIdLock`, Bloom filter, and disk checks.
    AutoIdFastPath,
    /// Client-supplied or conditional write: acquires `docIdLock` and checks Bloom/index tables.
    UserIdCheckedPath,
}

/// Outcome of executing an [`IdWritePath`] resolution against `docIdLock` and segment readers.
#[derive(Debug)]
pub struct IdWriteResolution<'a> {
    /// Write path actually executed.
    pub path: IdWritePath,
    /// Acquired stripe lock guard (`None` on [`IdWritePath::AutoIdFastPath`]).
    pub lock_guard: Option<DocIdLockGuard<'a>>,
    /// Existing entry found in the newest matching segment, if any.
    pub existing_entry: Option<IdEntry>,
    /// Number of segment Bloom filters probed (`0` on [`IdWritePath::AutoIdFastPath`]).
    pub bloom_probes: usize,
    /// Number of Bloom rejections that avoided binary search / disk lookup.
    pub bloom_rejections: usize,
    /// Number of segment binary-search probes performed (`0` on [`IdWritePath::AutoIdFastPath`]).
    pub index_lookups: usize,
}

impl IdWritePath {
    /// Returns [`Self::AutoIdFastPath`] for server-generated [`FlakeId`]s and
    /// [`Self::UserIdCheckedPath`] for user-provided `_id`s.
    #[inline]
    #[must_use]
    pub const fn for_document_id(doc_id: &DocumentId) -> Self {
        match doc_id {
            DocumentId::AutoGenerated(_) => Self::AutoIdFastPath,
            DocumentId::UserProvided(_) => Self::UserIdCheckedPath,
        }
    }

    /// Forces [`Self::UserIdCheckedPath`] whenever explicit version/seq_no preconditions exist.
    #[inline]
    #[must_use]
    pub const fn for_document_id_with_preconditions(
        doc_id: &DocumentId,
        has_version_precondition: bool,
    ) -> Self {
        if has_version_precondition {
            Self::UserIdCheckedPath
        } else {
            Self::for_document_id(doc_id)
        }
    }

    /// Resolves `doc_id` against `locks` and `segments` (expected newest-to-oldest).
    ///
    /// For [`DocumentId::AutoGenerated`], returns immediately without touching `locks` or
    /// probing any segment Bloom filter or `_id` table.
    pub fn resolve<'a>(
        doc_id: &DocumentId,
        locks: &'a DocIdLockTable,
        segments: &[IdPrimaryIndexReader<'_>],
    ) -> IdWriteResolution<'a> {
        let path = Self::for_document_id(doc_id);
        doc_id.with_str(|id_str| Self::resolve_with_path(path, id_str, locks, segments))
    }

    /// Executes resolution for an explicit `path` and canonical `_id` string slice.
    pub fn resolve_with_path<'a>(
        path: Self,
        id: &str,
        locks: &'a DocIdLockTable,
        segments: &[IdPrimaryIndexReader<'_>],
    ) -> IdWriteResolution<'a> {
        match path {
            Self::AutoIdFastPath => IdWriteResolution {
                path,
                lock_guard: None,
                existing_entry: None,
                bloom_probes: 0,
                bloom_rejections: 0,
                index_lookups: 0,
            },
            Self::UserIdCheckedPath => {
                let lock_guard = locks.lock(id);
                let mut bloom_probes = 0usize;
                let mut bloom_rejections = 0usize;
                let mut index_lookups = 0usize;
                let mut existing_entry = None;

                for seg in segments {
                    bloom_probes += 1;
                    let res = seg.lookup_with_stats(id);
                    if res.bloom_rejected {
                        bloom_rejections += 1;
                        continue;
                    }
                    index_lookups += 1;
                    if let Some(found) = res.entry {
                        existing_entry = Some(found);
                        break;
                    }
                }

                IdWriteResolution {
                    path,
                    lock_guard: Some(lock_guard),
                    existing_entry,
                    bloom_probes,
                    bloom_rejections,
                    index_lookups,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::{PrimaryTerm, SeqNo, SimClock, SimRng};

    use crate::id_index::section::IdPrimaryIndexWriter;

    fn assert_send_sync<T: Send + Sync + 'static>() {}

    #[test]
    fn flake_id_parts_and_base64_round_trip() {
        assert_send_sync::<FlakeIdGenerator<SystemClock, OsRng>>();
        assert_send_sync::<FlakeIdGenerator<SimClock, SimRng>>();

        let entropy = [0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC];
        let id =
            FlakeId::from_parts(1_700_000_000_123, 0xBEEF, entropy, 0x5A).expect("valid flake");
        assert_eq!(id.timestamp_ms(), 1_700_000_000_123);
        assert_eq!(id.sequence(), 0xBEEF);
        assert_eq!(id.node_entropy(), entropy);
        assert_eq!(id.tie_breaker(), 0x5A);

        let encoded = id.to_base64_url_string();
        assert_eq!(encoded.len(), FLAKE_ID_ENCODED_LEN);
        assert!(
            encoded
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        );
        assert_eq!(FlakeId::from_str(&encoded).expect("decode"), id);
        assert_eq!(id.to_string(), encoded);

        // Extremes: all 0x00 and all 0xFF.
        let zeros = FlakeId::from_bytes([0u8; FLAKE_ID_BYTES]);
        assert_eq!(zeros.to_string(), "AAAAAAAAAAAAAAAAAAAA");
        assert_eq!(
            FlakeId::from_str("AAAAAAAAAAAAAAAAAAAA").expect("zeros"),
            zeros
        );

        let ones = FlakeId::from_bytes([0xFFu8; FLAKE_ID_BYTES]);
        assert_eq!(ones.to_string(), "____________________");
        assert_eq!(
            FlakeId::from_str("____________________").expect("ones"),
            ones
        );

        // Reject overflow timestamp and malformed strings.
        assert!(matches!(
            FlakeId::from_parts(FlakeId::MAX_TIMESTAMP_MS + 1, 0, [0; 6], 0),
            Err(IdIndexError::InvalidFlakeId { .. })
        ));
        assert!(FlakeId::decode_base64_url("short").is_err());
        assert!(FlakeId::decode_base64_url("AAAAAAAAAAAAAAAAAAA+").is_err());
        assert!(FlakeId::decode_base64_url("AAAAAAAAAAAAAAAAAAA/").is_err());
        assert!(FlakeId::decode_base64_url("AAAAAAAAAAAAAAAAAAA=").is_err());
    }

    #[test]
    fn generator_monotonicity_clock_regression_and_determinism() {
        let clock_a = SimClock::new(1_700_000_000_000);
        let clock_b = SimClock::new(1_700_000_000_000);
        let gen_a = FlakeIdGenerator::new(clock_a, SimRng::from_seed(7));
        let gen_b = FlakeIdGenerator::new(clock_b, SimRng::from_seed(7));

        let a0 = gen_a.next_id();
        let b0 = gen_b.next_id();
        assert_eq!(a0, b0);
        assert_eq!(a0.node_entropy(), gen_a.node_entropy());
        assert_eq!(a0.tie_breaker(), gen_a.tie_breaker());

        // Same-ms burst increments sequence.
        let a1 = gen_a.next_id();
        assert_eq!(a1.timestamp_ms(), a0.timestamp_ms());
        assert_eq!(a1.sequence(), a0.sequence() + 1);
        assert!(a1 > a0);

        // Backward NTP jump stays strictly monotonic at the previous logical timestamp.
        gen_a.clock().set_unix_ms(1_600_000_000_000);
        let a2 = gen_a.next_id();
        assert_eq!(a2.timestamp_ms(), a1.timestamp_ms());
        assert_eq!(a2.sequence(), a1.sequence() + 1);
        assert!(a2 > a1);

        // Forward jump resets sequence to 0.
        gen_a.clock().set_unix_ms(1_700_000_000_500);
        let a3 = gen_a.next_id();
        assert_eq!(a3.timestamp_ms(), 1_700_000_000_500);
        assert_eq!(a3.sequence(), 0);
        assert!(a3 > a2);

        // Timestamp saturation rollover rotates tie_breaker without panicking or duplicating.
        gen_a.clock().set_unix_ms(FlakeId::MAX_TIMESTAMP_MS);
        gen_a.state.store(
            (FlakeId::MAX_TIMESTAMP_MS << SEQ_BITS) | u64::from(u16::MAX),
            Ordering::Relaxed,
        );
        let sat1 = gen_a.next_id();
        let sat2 = gen_a.next_id();
        assert_ne!(sat1, sat2);
        assert_eq!(sat1.sequence(), u16::MAX);
        assert_eq!(sat2.sequence(), 0);
    }

    #[test]
    fn sequence_rollover_carries_into_next_logical_ms() {
        let generator = FlakeIdGenerator::new(SimClock::new(1_000), SimRng::from_seed(99));
        generator.state.store(
            (1_000u64 << SEQ_BITS) | u64::from(u16::MAX - 1),
            Ordering::Relaxed,
        );
        let x0 = generator.next_id();
        let x1 = generator.next_id();
        let x2 = generator.next_id();
        assert_eq!((x0.timestamp_ms(), x0.sequence()), (1_000, u16::MAX - 1));
        assert_eq!((x1.timestamp_ms(), x1.sequence()), (1_000, u16::MAX));
        assert_eq!((x2.timestamp_ms(), x2.sequence()), (1_001, 0));
        assert!(x0 < x1 && x1 < x2);
    }

    #[test]
    fn auto_id_fast_path_bypasses_lock_and_bloom_even_when_stripe_is_held() {
        let generator = FlakeIdGenerator::new(SimClock::new(50_000), SimRng::from_seed(11));
        let locks = DocIdLockTable::with_stripes(16).expect("locks");

        let mut writer = IdPrimaryIndexWriter::new();
        writer
            .add(
                "user-1",
                IdEntry::new(0, 2, SeqNo::new(9).expect("seq"), PrimaryTerm::new(1))
                    .expect("entry"),
            )
            .expect("add");
        let section = writer.finish().expect("encode");
        let reader = IdPrimaryIndexReader::open(&section).expect("open");

        let auto_doc = DocumentId::generate(&generator);
        assert!(auto_doc.is_auto_generated());
        assert!(!auto_doc.is_user_provided());
        assert_eq!(auto_doc.write_path(), IdWritePath::AutoIdFastPath);
        assert_eq!(
            IdWritePath::for_document_id_with_preconditions(&auto_doc, true),
            IdWritePath::UserIdCheckedPath
        );

        // Hold the exact stripe lock belonging to `auto_doc` to prove zero lock acquisition.
        let held = auto_doc.with_str(|s| locks.lock(s));
        let fast = IdWritePath::resolve(&auto_doc, &locks, &[reader]);
        assert_eq!(fast.path, IdWritePath::AutoIdFastPath);
        assert!(fast.lock_guard.is_none());
        assert_eq!(fast.existing_entry, None);
        assert_eq!(fast.bloom_probes, 0);
        assert_eq!(fast.bloom_rejections, 0);
        assert_eq!(fast.index_lookups, 0);
        assert_eq!(auto_doc.to_id_string(), auto_doc.to_string());
        drop(held);

        assert_eq!(
            DocumentId::user_provided("").expect_err("empty"),
            IdIndexError::EmptyDocumentId
        );
        let user_doc = DocumentId::user_provided("user-1").expect("user id");
        assert!(user_doc.is_user_provided());
        let checked = IdWritePath::resolve(&user_doc, &locks, &[reader]);
        assert_eq!(checked.path, IdWritePath::UserIdCheckedPath);
        assert!(checked.lock_guard.is_some());
        assert_eq!(checked.bloom_probes, 1);
        assert_eq!(checked.bloom_rejections, 0);
        assert_eq!(checked.index_lookups, 1);
        assert_eq!(checked.existing_entry.expect("found").doc_id, 0);
    }
}
