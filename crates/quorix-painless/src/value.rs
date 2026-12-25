//! 16-byte 2-register `DefValue` representation for dynamic Painless `def` values.
//!
//! The value is two `u64` words (`tag`, `payload`): full 64-bit signed integers
//! (`date_nanos`, Snowflake IDs), IEEE-754 `f64` bit patterns, and arena chunk
//! references packed as `(chunk_idx: u8 << 16) | offset: u16` all round-trip
//! without NaN-boxing or raw pointers.

#![deny(unsafe_code)]

use crate::arena::ScriptArena;

/// Maximum structural equality nesting depth to prevent cyclic object recursion.
pub const MAX_STRUCTURAL_EQ_DEPTH: u32 = 64;

/// Tag discriminant stored in the first 8-byte word of [`DefValue`].
#[repr(u64)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum ValueTag {
    /// Unit/null value (`payload == 0`).
    Null = 0,
    /// Boolean (`payload` is `0` or `1`).
    Bool = 1,
    /// 32-bit signed integer.
    I32 = 2,
    /// Full 64-bit signed integer.
    I64 = 3,
    /// IEEE-754 64-bit float bit pattern.
    F64 = 4,
    /// Arena chunk reference to a string object.
    Str = 5,
    /// Arena chunk reference to a list object.
    List = 6,
    /// Arena chunk reference to a map object.
    Map = 7,
    /// Arena chunk reference or epoch payload representing a date value.
    Date = 8,
    /// Arena chunk reference to a regex pattern object.
    Pattern = 9,
    /// Arena chunk reference to a closure / method-reference function record.
    Function = 10,
    /// Index of a library object of the interpreter, see `ScriptArena::natives`.
    Object = 11,
}

impl ValueTag {
    /// Decodes a raw tag word into a known [`ValueTag`].
    #[must_use]
    pub const fn from_u64(raw: u64) -> Option<Self> {
        Some(match raw {
            0 => Self::Null,
            1 => Self::Bool,
            2 => Self::I32,
            3 => Self::I64,
            4 => Self::F64,
            5 => Self::Str,
            6 => Self::List,
            7 => Self::Map,
            8 => Self::Date,
            9 => Self::Pattern,
            10 => Self::Function,
            11 => Self::Object,
            _ => return None,
        })
    }

    /// Returns `true` when this tag stores a chunk handle in the payload word.
    #[must_use]
    pub const fn is_chunk_ref(self) -> bool {
        matches!(
            self,
            Self::Str | Self::List | Self::Map | Self::Date | Self::Pattern | Self::Function
        )
    }

    /// Returns the raw 64-bit tag word.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self as u64
    }
}

/// Packed reference into one of the arena's fixed 64 KiB chunks.
///
/// Encoded in [`DefValue::payload`] as `((chunk_idx as u64) << 16) | offset as u64`.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct ChunkHandle {
    /// Index of the 64 KiB chunk (`0..=255`).
    pub chunk_idx: u8,
    /// Byte offset inside the chunk (`0..=65535`).
    pub offset: u16,
}

impl ChunkHandle {
    /// Creates a chunk handle from its chunk index and byte offset.
    #[must_use]
    pub const fn new(chunk_idx: u8, offset: u16) -> Self {
        Self { chunk_idx, offset }
    }

    /// Packs this handle into its 64-bit `DefValue` payload representation.
    #[must_use]
    pub const fn encode(self) -> u64 {
        ((self.chunk_idx as u64) << 16) | (self.offset as u64)
    }

    /// Unpacks a `DefValue` payload back into a chunk handle, rejecting high bits.
    #[must_use]
    pub const fn decode(payload: u64) -> Option<Self> {
        if (payload & !0x00FF_FFFF) != 0 {
            return None;
        }
        let chunk_idx = ((payload >> 16) & 0xFF) as u8;
        let offset = (payload & 0xFFFF) as u16;
        Some(Self { chunk_idx, offset })
    }
}

/// Fixed 16-byte dynamic Painless value (`#[repr(C)]`, 8-byte aligned, 2 words).
///
/// No NaN-boxing and no embedded raw pointers are used: `payload` holds either a
/// full 64-bit scalar bit pattern or a packed [`ChunkHandle`].
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct DefValue {
    /// Raw tag discriminant matching [`ValueTag`].
    pub tag: u64,
    /// Full 64-bit scalar payload or packed chunk handle.
    pub payload: u64,
}

const _: () = assert!(std::mem::size_of::<DefValue>() == 16);
const _: () = assert!(std::mem::align_of::<DefValue>() == 8);

impl DefValue {
    /// Returns the canonical null value.
    #[must_use]
    pub const fn null() -> Self {
        Self {
            tag: ValueTag::Null as u64,
            payload: 0,
        }
    }

    /// Creates a value from raw tag and payload words (used by ABI trampolines).
    #[must_use]
    pub const fn from_parts(tag: u64, payload: u64) -> Self {
        Self { tag, payload }
    }

    /// Splits this value into its raw `(tag, payload)` words.
    #[must_use]
    pub const fn parts(self) -> (u64, u64) {
        (self.tag, self.payload)
    }

    /// Creates a function/closure value pointing to an arena record.
    #[must_use]
    pub const fn from_function(handle: ChunkHandle) -> Self {
        Self {
            tag: ValueTag::Function as u64,
            payload: handle.encode(),
        }
    }

    /// Creates a boolean value.
    #[must_use]
    pub const fn from_bool(value: bool) -> Self {
        Self {
            tag: ValueTag::Bool as u64,
            payload: value as u64,
        }
    }

    /// Creates a 32-bit signed integer value (sign-extended into `payload`).
    #[must_use]
    pub const fn from_i32(value: i32) -> Self {
        Self {
            tag: ValueTag::I32 as u64,
            payload: (value as i64) as u64,
        }
    }

    /// Creates a full 64-bit signed integer value.
    #[must_use]
    pub const fn from_i64(value: i64) -> Self {
        Self {
            tag: ValueTag::I64 as u64,
            payload: value as u64,
        }
    }

    /// Creates a reference to the object with this index.
    #[must_use]
    pub(crate) const fn from_object(index: u32) -> Self {
        Self {
            tag: ValueTag::Object as u64,
            payload: index as u64,
        }
    }

    /// Index of the object, if this value is tagged [`ValueTag::Object`].
    #[must_use]
    pub(crate) const fn as_object(&self) -> Option<u32> {
        if self.tag == ValueTag::Object as u64 {
            Some(self.payload as u32)
        } else {
            None
        }
    }

    /// Creates an IEEE-754 `f64` value preserving exact bit patterns.
    #[must_use]
    pub const fn from_f64(value: f64) -> Self {
        Self {
            tag: ValueTag::F64 as u64,
            payload: value.to_bits(),
        }
    }

    /// Creates a chunk-reference value; `tag` must be a chunk-reference tag.
    #[must_use]
    pub fn from_chunk_ref(tag: ValueTag, handle: ChunkHandle) -> Self {
        assert!(
            tag.is_chunk_ref(),
            "from_chunk_ref requires a chunk-ref tag"
        );
        Self {
            tag: tag as u64,
            payload: handle.encode(),
        }
    }

    /// Encodes this value into 16 little-endian bytes for chunk storage.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&self.tag.to_le_bytes());
        out[8..].copy_from_slice(&self.payload.to_le_bytes());
        out
    }

    /// Decodes a value from 16 little-endian bytes.
    #[must_use]
    pub fn from_le_bytes(bytes: [u8; 16]) -> Self {
        let mut tag = [0u8; 8];
        tag.copy_from_slice(&bytes[..8]);
        let mut payload = [0u8; 8];
        payload.copy_from_slice(&bytes[8..]);
        Self {
            tag: u64::from_le_bytes(tag),
            payload: u64::from_le_bytes(payload),
        }
    }

    /// Returns the decoded tag, mapping unknown raw discriminants to [`ValueTag::Null`].
    #[must_use]
    pub const fn tag(&self) -> ValueTag {
        match ValueTag::from_u64(self.tag) {
            Some(tag) => tag,
            None => ValueTag::Null,
        }
    }

    /// Returns the raw tag word.
    #[must_use]
    pub const fn raw_tag(&self) -> u64 {
        self.tag
    }

    /// Returns `true` when this value is null.
    #[must_use]
    pub const fn is_null(&self) -> bool {
        self.tag == ValueTag::Null as u64
    }

    /// Returns `true` when this value carries a chunk-reference payload.
    #[must_use]
    pub fn is_chunk_ref(&self) -> bool {
        self.tag().is_chunk_ref()
    }

    /// Extracts a boolean, if this value is tagged [`ValueTag::Bool`].
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        if self.tag == ValueTag::Bool as u64 {
            Some(self.payload != 0)
        } else {
            None
        }
    }

    /// What an element of a new array of this type is.
    #[must_use]
    pub fn array_default(element: &crate::ir::PainlessType) -> Self {
        use crate::ir::PainlessType;
        match element {
            PainlessType::Boolean => Self::from_bool(false),
            PainlessType::Byte | PainlessType::Short | PainlessType::Char | PainlessType::Int => {
                Self::from_i32(0)
            }
            PainlessType::Long => Self::from_i64(0),
            PainlessType::Float | PainlessType::Double => Self::from_f64(0.0),
            _ => Self::null(),
        }
    }

    /// Extracts a 32-bit integer, if tagged [`ValueTag::I32`].
    #[must_use]
    pub const fn as_i32(&self) -> Option<i32> {
        if self.tag == ValueTag::I32 as u64 {
            Some(self.payload as i32)
        } else {
            None
        }
    }

    /// Extracts a 64-bit integer (widening `I32` by sign extension).
    #[must_use]
    pub const fn as_i64(&self) -> Option<i64> {
        if self.tag == ValueTag::I64 as u64 || self.tag == ValueTag::I32 as u64 {
            Some(self.payload as i64)
        } else {
            None
        }
    }

    /// Extracts an `f64` preserving its exact IEEE-754 bit pattern.
    #[must_use]
    pub const fn as_f64(&self) -> Option<f64> {
        if self.tag == ValueTag::F64 as u64 {
            Some(f64::from_bits(self.payload))
        } else {
            None
        }
    }

    /// Extracts a packed chunk handle when this value is a chunk reference.
    #[must_use]
    pub const fn as_chunk_ref(&self) -> Option<ChunkHandle> {
        if self.tag().is_chunk_ref() {
            ChunkHandle::decode(self.payload)
        } else {
            None
        }
    }

    /// Reference (`===`) equality: identical tag and payload (IEEE `==` for floats).
    #[must_use]
    pub fn reference_eq(&self, other: &Self) -> bool {
        if self.tag() == ValueTag::F64 && other.tag() == ValueTag::F64 {
            return self.as_f64() == other.as_f64();
        }
        self.tag == other.tag && self.payload == other.payload
    }

    /// Structural (`==`) equality, recursing into arena-backed strings/lists/maps.
    #[must_use]
    pub fn structural_eq(&self, other: &Self, arena: &ScriptArena) -> bool {
        // Values that contain themselves or unfold without end are never equal to another one.
        let container = matches!(self.tag(), ValueTag::List | ValueTag::Map);
        if container && self.tag == other.tag && self.payload != other.payload {
            let walkable = |value: &Self| arena.check_walkable(*value).is_ok();
            if !walkable(self) || !walkable(other) {
                return false;
            }
        }
        self.structural_eq_depth(other, arena, 0)
    }

    fn structural_eq_depth(&self, other: &Self, arena: &ScriptArena, depth: u32) -> bool {
        if depth > MAX_STRUCTURAL_EQ_DEPTH {
            return false;
        }
        if self.tag() == ValueTag::F64 && other.tag() == ValueTag::F64 {
            return self.as_f64() == other.as_f64();
        }
        if self.tag == other.tag && self.payload == other.payload {
            return true;
        }
        match (self.tag(), other.tag()) {
            (ValueTag::Null, ValueTag::Null) => true,
            (ValueTag::Bool, ValueTag::Bool) => self.payload == other.payload,
            (ValueTag::I32 | ValueTag::I64, ValueTag::I32 | ValueTag::I64) => {
                self.as_i64() == other.as_i64()
            }
            (ValueTag::Str, ValueTag::Str) => {
                let (Some(left), Some(right)) = (self.as_chunk_ref(), other.as_chunk_ref()) else {
                    return false;
                };
                match (arena.get_str(left), arena.get_str(right)) {
                    (Some(left), Some(right)) => left == right,
                    _ => false,
                }
            }
            (ValueTag::List, ValueTag::List) => {
                let (Some(left), Some(right)) = (self.as_chunk_ref(), other.as_chunk_ref()) else {
                    return false;
                };
                let (Some(left_len), Some(right_len)) =
                    (arena.list_len(left), arena.list_len(right))
                else {
                    return false;
                };
                if left_len != right_len {
                    return false;
                }
                for index in 0..left_len {
                    let (Some(left_item), Some(right_item)) =
                        (arena.list_get(left, index), arena.list_get(right, index))
                    else {
                        return false;
                    };
                    if !left_item.structural_eq_depth(&right_item, arena, depth + 1) {
                        return false;
                    }
                }
                true
            }
            (ValueTag::Map, ValueTag::Map) => {
                let (Some(left), Some(right)) = (self.as_chunk_ref(), other.as_chunk_ref()) else {
                    return false;
                };
                let (Some(left_len), Some(right_len)) = (arena.map_len(left), arena.map_len(right))
                else {
                    return false;
                };
                if left_len != right_len {
                    return false;
                }
                let Some(entries) = arena.map_entries(left) else {
                    return false;
                };
                for (key, value) in entries {
                    let Some(other_value) = arena.map_get(right, &key) else {
                        return false;
                    };
                    if !value.structural_eq_depth(&other_value, arena, depth + 1) {
                        return false;
                    }
                }
                true
            }
            (ValueTag::Date, ValueTag::Date) => self.payload == other.payload,
            (ValueTag::Object, ValueTag::Object) => {
                match (arena.native(*self), arena.native(*other)) {
                    (Some(left), Some(right)) => left.same(right, arena),
                    _ => false,
                }
            }
            (ValueTag::Pattern, ValueTag::Pattern) => {
                let (Some(left), Some(right)) = (self.as_chunk_ref(), other.as_chunk_ref()) else {
                    return false;
                };
                match (arena.get_str(left), arena.get_str(right)) {
                    (Some(left), Some(right)) => left == right,
                    _ => false,
                }
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_is_sixteen_bytes_and_eight_aligned() {
        assert_eq!(std::mem::size_of::<DefValue>(), 16);
        assert_eq!(std::mem::align_of::<DefValue>(), 8);
    }

    #[test]
    fn full_i64_and_bit_exact_f64_round_trip() {
        for value in [i64::MIN, -1, 0, 1, i64::MAX, 0x0123_4567_89AB_CDEF] {
            let def = DefValue::from_i64(value);
            assert_eq!(def.tag(), ValueTag::I64);
            assert_eq!(def.as_i64(), Some(value));
        }
        let nan = f64::from_bits(0x7ff8_0000_0000_0001);
        let negative_zero = -0.0_f64;
        for value in [nan, negative_zero, f64::INFINITY, f64::NEG_INFINITY, 3.25] {
            let def = DefValue::from_f64(value);
            assert_eq!(def.tag(), ValueTag::F64);
            assert_eq!(def.as_f64().map(f64::to_bits), Some(value.to_bits()));
        }
    }

    #[test]
    fn chunk_handle_packs_into_payload() {
        let handle = ChunkHandle::new(255, 65535);
        let def = DefValue::from_chunk_ref(ValueTag::Str, handle);
        assert_eq!(def.payload, (255_u64 << 16) | 65535);
        assert_eq!(def.tag(), ValueTag::Str);
        assert_eq!(def.as_chunk_ref(), Some(handle));
        assert_eq!(ChunkHandle::decode(1 << 24), None);
    }
}
