//! Strongly typed domain identifiers shared across Quorix crates.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

use crate::clock_rng::{QuorixClock, QuorixRng};
use crate::error::{QuorixError, QuorixResult};

const BASE64_URL_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

const CROCKFORD_ALPHABET: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";

/// OpenSearch-compatible 128-bit index UUID.
///
/// Formats as OpenSearch's canonical 22-character unpadded URL-safe Base64 string via [`fmt::Display`]
/// and accepts both 22-character URL-safe Base64 and standard 36-character hyphenated UUIDs in
/// [`FromStr`] / human-readable [`Deserialize`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct IndexUuid([u8; 16]);

/// One shard of an index: the unit that has its own engine, log and place in the cluster.
///
/// An index that is kept in one piece uses shard 0 for all of its documents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ShardKey {
    /// The index.
    pub uuid: IndexUuid,
    /// Number of the shard, from 0.
    pub shard: u32,
}

impl ShardKey {
    /// The key of shard `shard` of the index `uuid`.
    #[must_use]
    pub const fn new(uuid: IndexUuid, shard: u32) -> Self {
        Self { uuid, shard }
    }

    /// The key of an index that is kept in one piece.
    #[must_use]
    pub const fn whole(uuid: IndexUuid) -> Self {
        Self { uuid, shard: 0 }
    }
}

impl IndexUuid {
    /// The value that stands for "no identifier yet".
    pub const NIL: Self = Self::from_bytes([0; 16]);

    /// `true` for [`Self::NIL`].
    #[must_use]
    pub fn is_nil(&self) -> bool {
        *self == Self::NIL
    }

    /// Creates an [`IndexUuid`] from raw 16-byte big-endian storage.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    /// Borrows the underlying 16-byte representation.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    /// Returns the underlying 16 bytes by value.
    #[must_use]
    pub const fn to_bytes(self) -> [u8; 16] {
        self.0
    }

    /// Generates an RFC 4122 version-4 [`IndexUuid`] using the supplied [`QuorixRng`].
    pub fn generate(rng: &mut impl QuorixRng) -> Self {
        let mut bytes = [0u8; 16];
        rng.fill_bytes(&mut bytes);
        bytes[6] = (bytes[6] & 0x0F) | 0x40;
        bytes[8] = (bytes[8] & 0x3F) | 0x80;
        Self(bytes)
    }

    /// Formats this UUID as a lowercase 36-character hyphenated string (`8-4-4-4-12`).
    #[must_use]
    pub fn to_hyphenated_string(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = [0u8; 36];
        let mut pos = 0usize;
        for (i, &byte) in self.0.iter().enumerate() {
            if matches!(i, 4 | 6 | 8 | 10) {
                out[pos] = b'-';
                pos += 1;
            }
            out[pos] = HEX[usize::from(byte >> 4)];
            out[pos + 1] = HEX[usize::from(byte & 0x0F)];
            pos += 2;
        }
        String::from_utf8(out.to_vec()).expect("hex ASCII is always valid UTF-8")
    }

    fn encode_base64_url(&self) -> [u8; 22] {
        let mut out = [0u8; 22];
        for i in 0..5 {
            let b0 = self.0[i * 3];
            let b1 = self.0[i * 3 + 1];
            let b2 = self.0[i * 3 + 2];

            out[i * 4] = BASE64_URL_ALPHABET[usize::from(b0 >> 2)];
            out[i * 4 + 1] = BASE64_URL_ALPHABET[usize::from(((b0 & 0x03) << 4) | (b1 >> 4))];
            out[i * 4 + 2] = BASE64_URL_ALPHABET[usize::from(((b1 & 0x0F) << 2) | (b2 >> 6))];
            out[i * 4 + 3] = BASE64_URL_ALPHABET[usize::from(b2 & 0x3F)];
        }
        let b15 = self.0[15];
        out[20] = BASE64_URL_ALPHABET[usize::from(b15 >> 2)];
        out[21] = BASE64_URL_ALPHABET[usize::from((b15 & 0x03) << 4)];
        out
    }

    fn decode_base64_url(s: &str) -> QuorixResult<Self> {
        let bytes = s.as_bytes();
        if bytes.len() != 22 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "invalid IndexUuid base64 length {}: expected 22 characters",
                    bytes.len()
                ),
            });
        }

        let mut vals = [0u8; 22];
        for (idx, &ch) in bytes.iter().enumerate() {
            vals[idx] = decode_base64_url_byte(ch).ok_or_else(|| QuorixError::IllegalArgument {
                reason: format!("invalid URL-safe base64 character in IndexUuid at index {idx}"),
            })?;
        }

        if (vals[21] & 0x0F) != 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "non-canonical trailing bits in 22-char base64 IndexUuid".to_owned(),
            });
        }

        let mut out = [0u8; 16];
        for i in 0..5 {
            let v0 = vals[i * 4];
            let v1 = vals[i * 4 + 1];
            let v2 = vals[i * 4 + 2];
            let v3 = vals[i * 4 + 3];

            out[i * 3] = (v0 << 2) | (v1 >> 4);
            out[i * 3 + 1] = (v1 << 4) | (v2 >> 2);
            out[i * 3 + 2] = (v2 << 6) | v3;
        }
        out[15] = (vals[20] << 2) | (vals[21] >> 4);

        Ok(Self(out))
    }

    fn decode_hyphenated(s: &str) -> QuorixResult<Self> {
        let bytes = s.as_bytes();
        if bytes.len() != 36 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "invalid hyphenated IndexUuid length {}: expected 36 characters",
                    bytes.len()
                ),
            });
        }

        for &dash_idx in &[8usize, 13, 18, 23] {
            if bytes[dash_idx] != b'-' {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("expected '-' at index {dash_idx} in hyphenated IndexUuid"),
                });
            }
        }

        let mut out = [0u8; 16];
        let mut out_idx = 0usize;
        let mut i = 0usize;
        while i < 36 {
            if bytes[i] == b'-' {
                i += 1;
                continue;
            }
            let hi = decode_hex_nibble(bytes[i]).ok_or_else(|| QuorixError::IllegalArgument {
                reason: format!("invalid hex character in IndexUuid at index {i}"),
            })?;
            let lo =
                decode_hex_nibble(bytes[i + 1]).ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("invalid hex character in IndexUuid at index {}", i + 1),
                })?;
            out[out_idx] = (hi << 4) | lo;
            out_idx += 1;
            i += 2;
        }

        Ok(Self(out))
    }
}

impl fmt::Display for IndexUuid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let buf = self.encode_base64_url();
        let s = std::str::from_utf8(&buf).expect("base64 ASCII is always valid UTF-8");
        f.write_str(s)
    }
}

impl FromStr for IndexUuid {
    type Err = QuorixError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.len() {
            22 => Self::decode_base64_url(s),
            36 => Self::decode_hyphenated(s),
            other => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "invalid IndexUuid length {other}: expected 22-char URL-safe base64 or 36-char hyphenated UUID"
                ),
            }),
        }
    }
}

impl Serialize for IndexUuid {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        if serializer.is_human_readable() {
            let buf = self.encode_base64_url();
            let s = std::str::from_utf8(&buf).expect("base64 ASCII is always valid UTF-8");
            serializer.serialize_str(s)
        } else {
            self.0.serialize(serializer)
        }
    }
}

impl<'de> Deserialize<'de> for IndexUuid {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        if deserializer.is_human_readable() {
            deserializer.deserialize_str(IndexUuidVisitor)
        } else {
            let bytes = <[u8; 16]>::deserialize(deserializer)?;
            Ok(Self(bytes))
        }
    }
}

/// Reads the text form from borrowed and from owned strings alike.
struct IndexUuidVisitor;

impl de::Visitor<'_> for IndexUuidVisitor {
    type Value = IndexUuid;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an index UUID")
    }

    fn visit_str<E: de::Error>(self, s: &str) -> Result<Self::Value, E> {
        IndexUuid::from_str(s).map_err(E::custom)
    }
}

/// Zero-based shard identifier within an index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ShardId(u32);

impl ShardId {
    /// Creates a [`ShardId`] from its numeric `u32` identifier.
    #[must_use]
    pub const fn new(id: u32) -> Self {
        Self(id)
    }

    /// Returns the underlying `u32` shard index.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

impl From<u32> for ShardId {
    fn from(id: u32) -> Self {
        Self(id)
    }
}

impl From<ShardId> for u32 {
    fn from(id: ShardId) -> Self {
        id.0
    }
}

impl fmt::Display for ShardId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl FromStr for ShardId {
    type Err = QuorixError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        s.parse::<u32>()
            .map(Self)
            .map_err(|err| QuorixError::IllegalArgument {
                reason: format!("invalid ShardId '{s}': {err}"),
            })
    }
}

/// Compact per-index numeric field identifier used in `.qseg` sections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct FieldId(u32);

impl FieldId {
    /// Creates a [`FieldId`] from its numeric `u32` identifier.
    #[must_use]
    pub const fn new(id: u32) -> Self {
        Self(id)
    }

    /// Returns the underlying `u32` field identifier.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

impl From<u32> for FieldId {
    fn from(id: u32) -> Self {
        Self(id)
    }
}

impl From<FieldId> for u32 {
    fn from(id: FieldId) -> Self {
        id.0
    }
}

impl fmt::Display for FieldId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl FromStr for FieldId {
    type Err = QuorixError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        s.parse::<u32>()
            .map(Self)
            .map_err(|err| QuorixError::IllegalArgument {
                reason: format!("invalid FieldId '{s}': {err}"),
            })
    }
}

/// Monotonically increasing shard primary term (`0` = unassigned, `1+` = active term).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PrimaryTerm(u64);

impl PrimaryTerm {
    /// Sentinel value indicating no primary term has been assigned yet (`0`).
    pub const UNASSIGNED: Self = Self(0);

    /// First valid primary term assigned upon shard initialization (`1`).
    pub const INITIAL: Self = Self(1);

    /// Creates a [`PrimaryTerm`] from a raw `u64` term counter.
    #[must_use]
    pub const fn new(term: u64) -> Self {
        Self(term)
    }

    /// Returns the underlying `u64` term value.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    /// Returns `true` when this term represents an assigned primary (`term > 0`).
    #[must_use]
    pub const fn is_assigned(self) -> bool {
        self.0 > 0
    }
}

impl From<u64> for PrimaryTerm {
    fn from(term: u64) -> Self {
        Self(term)
    }
}

impl From<PrimaryTerm> for u64 {
    fn from(term: PrimaryTerm) -> Self {
        term.0
    }
}

impl fmt::Display for PrimaryTerm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl FromStr for PrimaryTerm {
    type Err = QuorixError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        s.parse::<u64>()
            .map(Self)
            .map_err(|err| QuorixError::IllegalArgument {
                reason: format!("invalid PrimaryTerm '{s}': {err}"),
            })
    }
}

/// Non-empty cluster node identifier.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct NodeId(String);

impl NodeId {
    /// Validates and constructs a [`NodeId`], rejecting empty or whitespace-only strings.
    pub fn new(id: impl Into<String>) -> QuorixResult<Self> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "NodeId cannot be empty or whitespace-only".to_owned(),
            });
        }
        Ok(Self(id))
    }

    /// Borrows the underlying node identifier string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Consumes the [`NodeId`] and returns its inner `String`.
    #[must_use]
    pub fn into_inner(self) -> String {
        self.0
    }
}

impl AsRef<str> for NodeId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for NodeId {
    type Error = QuorixError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl TryFrom<&str> for NodeId {
    type Error = QuorixError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for NodeId {
    type Err = QuorixError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::new(s)
    }
}

impl<'de> Deserialize<'de> for NodeId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::new(raw).map_err(de::Error::custom)
    }
}

/// 128-bit big-endian ULID identifying immutable `.qseg` / `.qvec` segments (`seg_<ulid>.qseg`).
///
/// Layout: `bytes[0..6]` = 48-bit millisecond timestamp, `bytes[6..16]` = 80-bit randomness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SegmentUlid([u8; 16]);

impl SegmentUlid {
    /// Maximum 48-bit millisecond timestamp representable in a canonical ULID.
    pub const MAX_TIMESTAMP_MS: u64 = (1u64 << 48) - 1;

    /// Creates a [`SegmentUlid`] from raw 16-byte big-endian storage.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    /// Returns the underlying 16-byte big-endian representation by value.
    #[must_use]
    pub const fn to_bytes(self) -> [u8; 16] {
        self.0
    }

    /// Borrows the underlying 16-byte representation.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    /// Extracts the 48-bit millisecond timestamp prefix.
    #[must_use]
    pub const fn timestamp_ms(self) -> u64 {
        u64::from_be_bytes([
            0, 0, self.0[0], self.0[1], self.0[2], self.0[3], self.0[4], self.0[5],
        ])
    }

    /// Deterministically constructs a [`SegmentUlid`] from a 48-bit millisecond timestamp and
    /// random bytes drawn from `rng`.
    pub fn from_parts(timestamp_ms: u64, rng: &mut impl QuorixRng) -> Self {
        let mut bytes = [0u8; 16];
        let ts_bytes = timestamp_ms.to_be_bytes();
        bytes[0..6].copy_from_slice(&ts_bytes[2..8]);
        rng.fill_bytes(&mut bytes[6..16]);
        Self(bytes)
    }

    /// Validated variant of [`Self::from_parts`] that rejects timestamps exceeding 48 bits.
    pub fn try_from_parts(timestamp_ms: u64, rng: &mut impl QuorixRng) -> QuorixResult<Self> {
        if timestamp_ms > Self::MAX_TIMESTAMP_MS {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "SegmentUlid timestamp_ms {timestamp_ms} exceeds 48-bit maximum {}",
                    Self::MAX_TIMESTAMP_MS
                ),
            });
        }
        Ok(Self::from_parts(timestamp_ms, rng))
    }

    /// Generates a [`SegmentUlid`] using `clock.now_unix_ms()` and random entropy from `rng`.
    pub fn generate(clock: &impl QuorixClock, rng: &mut impl QuorixRng) -> Self {
        Self::from_parts(clock.now_unix_ms(), rng)
    }

    fn encode_crockford(&self) -> [u8; 26] {
        let val = u128::from_be_bytes(self.0);
        let mut out = [0u8; 26];
        for (i, slot) in out.iter_mut().enumerate() {
            let shift = (25 - i) * 5;
            let idx = ((val >> shift) & 0x1F) as usize;
            *slot = CROCKFORD_ALPHABET[idx];
        }
        out
    }
}

impl fmt::Display for SegmentUlid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let buf = self.encode_crockford();
        let s = std::str::from_utf8(&buf).expect("Crockford Base32 ASCII is always valid UTF-8");
        f.write_str(s)
    }
}

impl FromStr for SegmentUlid {
    type Err = QuorixError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let bytes = s.as_bytes();
        if bytes.len() != 26 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "invalid SegmentUlid length {}: expected 26 Crockford Base32 characters",
                    bytes.len()
                ),
            });
        }

        let mut acc: u128 = 0;
        for (idx, &ch) in bytes.iter().enumerate() {
            let digit = decode_crockford_byte(ch).ok_or_else(|| QuorixError::IllegalArgument {
                reason: format!("invalid Crockford Base32 character in SegmentUlid at index {idx}"),
            })?;
            if idx == 0 && digit > 7 {
                return Err(QuorixError::IllegalArgument {
                    reason: "SegmentUlid overflows 128 bits (leading Crockford digit > 7)"
                        .to_owned(),
                });
            }
            acc = (acc << 5) | u128::from(digit);
        }

        Ok(Self(acc.to_be_bytes()))
    }
}

impl Serialize for SegmentUlid {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        if serializer.is_human_readable() {
            let buf = self.encode_crockford();
            let s =
                std::str::from_utf8(&buf).expect("Crockford Base32 ASCII is always valid UTF-8");
            serializer.serialize_str(s)
        } else {
            self.0.serialize(serializer)
        }
    }
}

impl<'de> Deserialize<'de> for SegmentUlid {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        if deserializer.is_human_readable() {
            let s = <&str>::deserialize(deserializer)?;
            Self::from_str(s).map_err(de::Error::custom)
        } else {
            let bytes = <[u8; 16]>::deserialize(deserializer)?;
            Ok(Self(bytes))
        }
    }
}

/// OpenSearch-compatible per-shard operation sequence number (`-2` unassigned, `-1` no ops, `>= 0` assigned).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct SeqNo(i64);

impl SeqNo {
    /// Sentinel value indicating no sequence number has been assigned (`-2`).
    pub const UNASSIGNED: Self = Self(-2);

    /// Sentinel value indicating no operations have been performed yet (`-1`).
    pub const NO_OPS_PERFORMED: Self = Self(-1);

    /// Constructs an assigned [`SeqNo`] from a `u64`, rejecting values `> i64::MAX as u64`.
    pub fn new(seq_no: u64) -> QuorixResult<Self> {
        i64::try_from(seq_no)
            .map(Self)
            .map_err(|_| QuorixError::IllegalArgument {
                reason: format!("SeqNo {seq_no} exceeds i64::MAX ({})", i64::MAX),
            })
    }

    /// Constructs a [`SeqNo`] from a raw signed integer, rejecting values `< -2`.
    pub fn from_raw(raw: i64) -> QuorixResult<Self> {
        if raw < Self::UNASSIGNED.0 {
            return Err(QuorixError::IllegalArgument {
                reason: format!("invalid SeqNo {raw}: must be >= -2"),
            });
        }
        Ok(Self(raw))
    }

    /// Returns the underlying `i64` representation.
    #[must_use]
    pub const fn as_i64(self) -> i64 {
        self.0
    }

    /// Returns `true` when this [`SeqNo`] represents an assigned operation (`>= 0`).
    #[must_use]
    pub const fn is_assigned(self) -> bool {
        self.0 >= 0
    }
}

impl fmt::Display for SeqNo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl FromStr for SeqNo {
    type Err = QuorixError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let raw = s
            .parse::<i64>()
            .map_err(|err| QuorixError::IllegalArgument {
                reason: format!("invalid SeqNo '{s}': {err}"),
            })?;
        Self::from_raw(raw)
    }
}

impl<'de> Deserialize<'de> for SeqNo {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = i64::deserialize(deserializer)?;
        Self::from_raw(raw).map_err(de::Error::custom)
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

#[inline]
const fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[inline]
const fn decode_crockford_byte(b: u8) -> Option<u8> {
    match b {
        b'0' | b'O' | b'o' => Some(0),
        b'1' | b'I' | b'i' | b'L' | b'l' => Some(1),
        b'2' => Some(2),
        b'3' => Some(3),
        b'4' => Some(4),
        b'5' => Some(5),
        b'6' => Some(6),
        b'7' => Some(7),
        b'8' => Some(8),
        b'9' => Some(9),
        b'A' | b'a' => Some(10),
        b'B' | b'b' => Some(11),
        b'C' | b'c' => Some(12),
        b'D' | b'd' => Some(13),
        b'E' | b'e' => Some(14),
        b'F' | b'f' => Some(15),
        b'G' | b'g' => Some(16),
        b'H' | b'h' => Some(17),
        b'J' | b'j' => Some(18),
        b'K' | b'k' => Some(19),
        b'M' | b'm' => Some(20),
        b'N' | b'n' => Some(21),
        b'P' | b'p' => Some(22),
        b'Q' | b'q' => Some(23),
        b'R' | b'r' => Some(24),
        b'S' | b's' => Some(25),
        b'T' | b't' => Some(26),
        b'V' | b'v' => Some(27),
        b'W' | b'w' => Some(28),
        b'X' | b'x' => Some(29),
        b'Y' | b'y' => Some(30),
        b'Z' | b'z' => Some(31),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::clock_rng::{SimClock, SimRng};

    #[test]
    fn index_uuid_base64_and_hyphenated_round_trips() {
        let mut r1 = SimRng::from_seed(12345);
        let mut r2 = SimRng::from_seed(12345);
        let u1 = IndexUuid::generate(&mut r1);
        let u2 = IndexUuid::generate(&mut r2);
        assert_eq!(u1, u2);
        assert_eq!((u1.as_bytes()[6] & 0xF0), 0x40);
        assert_eq!((u1.as_bytes()[8] & 0xC0), 0x80);

        let b64 = u1.to_string();
        assert_eq!(b64.len(), 22);
        assert_eq!(IndexUuid::from_str(&b64).expect("parse b64"), u1);

        let hyphenated = u1.to_hyphenated_string();
        assert_eq!(hyphenated.len(), 36);
        assert_eq!(
            IndexUuid::from_str(&hyphenated).expect("parse hyphenated"),
            u1
        );
        assert_eq!(
            IndexUuid::from_str(&hyphenated.to_ascii_uppercase()).expect("parse upper hyphenated"),
            u1
        );

        let json = serde_json::to_string(&u1).expect("serialize IndexUuid");
        assert_eq!(json, format!("\"{b64}\""));
        assert_eq!(
            serde_json::from_str::<IndexUuid>(&json).expect("deserialize b64"),
            u1
        );
        assert_eq!(
            serde_json::from_str::<IndexUuid>(&format!("\"{hyphenated}\""))
                .expect("deserialize hyphenated"),
            u1
        );

        // Known RFC 4648 base64url bytes check (all 0xFF and all 0x00)
        let zeros = IndexUuid::from_bytes([0u8; 16]);
        assert_eq!(zeros.to_string(), "AAAAAAAAAAAAAAAAAAAAAA");
        assert_eq!(
            zeros.to_hyphenated_string(),
            "00000000-0000-0000-0000-000000000000"
        );
        assert_eq!(
            IndexUuid::from_str("AAAAAAAAAAAAAAAAAAAAAA").expect("zeros"),
            zeros
        );

        let ones = IndexUuid::from_bytes([0xFFu8; 16]);
        assert_eq!(ones.to_string(), "_____________________w");
        assert_eq!(
            ones.to_hyphenated_string(),
            "ffffffff-ffff-ffff-ffff-ffffffffffff"
        );
        assert_eq!(
            IndexUuid::from_str("_____________________w").expect("ones"),
            ones
        );

        // Reject invalid lengths, non-canonical trailing bits, invalid chars, bad dashes
        assert!(IndexUuid::from_str("AAAAAAAAAAAAAAAAAAAAAB").is_err()); // trailing bits non-zero
        assert!(IndexUuid::from_str("too-short").is_err());
        assert!(IndexUuid::from_str("AAAAAAAAAAAAAAAAAAAAA=").is_err());
        assert!(IndexUuid::from_str("0000000000000-0000-0000-0000000000000").is_err());
        assert!(IndexUuid::from_str("zzzzzzzz-0000-0000-0000-000000000000").is_err());
    }

    #[test]
    fn scalar_ids_and_node_id_validation() {
        let s = ShardId::new(7);
        assert_eq!(s.as_u32(), 7);
        assert_eq!(u32::from(s), 7);
        assert_eq!(ShardId::from(7), s);
        assert_eq!(s.to_string(), "7");
        assert_eq!(ShardId::from_str("7").expect("parse ShardId"), s);
        assert!(ShardId::from_str("-1").is_err());
        assert_eq!(serde_json::to_string(&s).expect("json"), "7");
        assert_eq!(serde_json::from_str::<ShardId>("7").expect("de"), s);

        let f = FieldId::new(42);
        assert_eq!(f.as_u32(), 42);
        assert_eq!(u32::from(f), 42);
        assert_eq!(FieldId::from(42), f);
        assert_eq!(f.to_string(), "42");
        assert_eq!(FieldId::from_str("42").expect("parse FieldId"), f);
        assert!(FieldId::from_str("abc").is_err());

        assert!(!PrimaryTerm::UNASSIGNED.is_assigned());
        assert!(PrimaryTerm::INITIAL.is_assigned());
        assert_eq!(PrimaryTerm::INITIAL.as_u64(), 1);
        assert_eq!(u64::from(PrimaryTerm::INITIAL), 1);
        assert_eq!(
            PrimaryTerm::from_str("9").expect("parse PrimaryTerm"),
            PrimaryTerm::from(9)
        );
        assert!(PrimaryTerm::from_str("nope").is_err());

        let node = NodeId::new("node-az1-01").expect("valid NodeId");
        assert_eq!(node.as_str(), "node-az1-01");
        assert_eq!(node.as_ref(), "node-az1-01");
        assert_eq!(node.to_string(), "node-az1-01");
        assert_eq!(NodeId::from_str("node-az1-01").expect("from_str"), node);
        assert_eq!(NodeId::try_from("node-az1-01").expect("try_from"), node);
        assert_eq!(
            NodeId::try_from("node-az1-01".to_owned()).expect("try_from String"),
            node
        );
        assert_eq!(node.clone().into_inner(), "node-az1-01");
        assert_eq!(
            serde_json::to_string(&node).expect("ser"),
            "\"node-az1-01\""
        );
        assert_eq!(
            serde_json::from_str::<NodeId>("\"node-az1-01\"").expect("de"),
            node
        );

        assert!(NodeId::new("").is_err());
        assert!(NodeId::new("   \t\n ").is_err());
        assert!(NodeId::from_str("").is_err());
        assert!(serde_json::from_str::<NodeId>("\"\"").is_err());
        assert!(serde_json::from_str::<NodeId>("\"   \"").is_err());
    }

    #[test]
    fn segment_ulid_crockford_and_ordering() {
        let zero = SegmentUlid::from_bytes([0u8; 16]);
        assert_eq!(zero.to_string(), "00000000000000000000000000");
        assert_eq!(zero.timestamp_ms(), 0);
        assert_eq!(
            SegmentUlid::from_str("00000000000000000000000000").expect("zero ulid"),
            zero
        );

        let max = SegmentUlid::from_bytes([0xFFu8; 16]);
        assert_eq!(max.to_string(), "7ZZZZZZZZZZZZZZZZZZZZZZZZZ");
        assert_eq!(max.timestamp_ms(), SegmentUlid::MAX_TIMESTAMP_MS);
        assert_eq!(
            SegmentUlid::from_str("7ZZZZZZZZZZZZZZZZZZZZZZZZZ").expect("max ulid"),
            max
        );
        // Case-insensitive + Crockford aliases I/L -> 1, O -> 0
        assert_eq!(
            SegmentUlid::from_str("0000000000000000oOiIlL0000")
                .expect("crockford aliases")
                .to_string(),
            "00000000000000000011110000"
        );

        // Overflow (> 128 bits) and invalid chars (U, -) must fail
        assert!(SegmentUlid::from_str("80000000000000000000000000").is_err());
        assert!(SegmentUlid::from_str("0000000000000000000000000U").is_err());
        assert!(SegmentUlid::from_str("short").is_err());

        // Deterministic from_parts + clock/rng generate
        let clock = SimClock::new(1_734_567_890_123);
        let mut r1 = SimRng::from_seed(99);
        let mut r2 = SimRng::from_seed(99);
        let u1 = SegmentUlid::generate(&clock, &mut r1);
        let u2 = SegmentUlid::from_parts(1_734_567_890_123, &mut r2);
        assert_eq!(u1, u2);
        assert_eq!(u1.timestamp_ms(), 1_734_567_890_123);
        assert_eq!(u1.to_bytes(), *u1.as_bytes());

        // Monotonic timestamp ordering matches both Ord and Crockford string ordering
        clock.advance_ms(5);
        let u3 = SegmentUlid::generate(&clock, &mut r1);
        assert!(u1 < u3);
        assert!(u1.to_string() < u3.to_string());

        assert!(SegmentUlid::try_from_parts(SegmentUlid::MAX_TIMESTAMP_MS + 1, &mut r1).is_err());
        assert!(SegmentUlid::try_from_parts(SegmentUlid::MAX_TIMESTAMP_MS, &mut r1).is_ok());

        let json = serde_json::to_string(&u1).expect("ser ulid");
        assert_eq!(json.len(), 28); // 26 chars + quotes
        assert_eq!(
            serde_json::from_str::<SegmentUlid>(&json).expect("de ulid"),
            u1
        );

        let mut set = BTreeSet::new();
        set.insert(u3);
        set.insert(u1);
        assert_eq!(set.into_iter().collect::<Vec<_>>(), vec![u1, u3]);
    }

    #[test]
    fn seq_no_sentinels_and_validation() {
        assert_eq!(SeqNo::UNASSIGNED.as_i64(), -2);
        assert_eq!(SeqNo::NO_OPS_PERFORMED.as_i64(), -1);
        assert!(!SeqNo::UNASSIGNED.is_assigned());
        assert!(!SeqNo::NO_OPS_PERFORMED.is_assigned());

        let s0 = SeqNo::new(0).expect("seq 0");
        assert!(s0.is_assigned());
        assert_eq!(s0.as_i64(), 0);
        assert_eq!(s0.to_string(), "0");

        let smax = SeqNo::new(i64::MAX as u64).expect("seq max");
        assert!(smax.is_assigned());
        assert_eq!(smax.as_i64(), i64::MAX);

        assert!(SeqNo::new((i64::MAX as u64) + 1).is_err());
        assert!(SeqNo::from_raw(-3).is_err());
        assert_eq!(SeqNo::from_raw(-2).expect("-2"), SeqNo::UNASSIGNED);
        assert_eq!(SeqNo::from_raw(-1).expect("-1"), SeqNo::NO_OPS_PERFORMED);

        assert_eq!(SeqNo::from_str("-2").expect("parse -2"), SeqNo::UNASSIGNED);
        assert!(SeqNo::from_str("-3").is_err());
        assert!(serde_json::from_str::<SeqNo>("-3").is_err());
        assert_eq!(serde_json::to_string(&s0).expect("ser"), "0");
        assert_eq!(
            serde_json::from_str::<SeqNo>("-1").expect("de"),
            SeqNo::NO_OPS_PERFORMED
        );
    }
}
