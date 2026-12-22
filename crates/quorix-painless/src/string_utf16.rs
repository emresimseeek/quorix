//! UTF-16 `java.lang.String` semantics with an ASCII O(1) fast-path and a lazy
//! UTF-16 offset table for non-ASCII strings.
//!
//! Java indexes `String`, `charAt`, `substring`, `indexOf` and `Matcher`
//! offsets by UTF-16 code units. Supplementary-plane characters such as `😀`
//! and `🚀` occupy two UTF-16 surrogate code units, while Turkish (`ğ`, `ş`,
//! `İ`, `ı`) and CJK characters occupy one. Every operation in this module
//! reproduces those exact code-unit indices without `unsafe` and without
//! panicking.

#![deny(unsafe_code)]

use std::borrow::Cow;
use std::cell::OnceCell;
use std::fmt;
use std::ops::Deref;

use crate::arena::ScriptArena;
use crate::regex_engine::CompiledPattern;
use crate::runtime_error::ScriptError;
use crate::value::{ChunkHandle, DefValue, ValueTag};

/// Computes the UTF-16 code-unit length of a valid UTF-8 Rust string.
#[must_use]
pub fn utf16_len(text: &str) -> usize {
    if text.is_ascii() {
        text.len()
    } else {
        text.chars().map(char::len_utf16).sum()
    }
}

/// A Painless string view with exact Java UTF-16 string semantics.
///
/// The text is borrowed from either a Rust `&str` or an arena slice; the
/// UTF-16 offset table is built lazily on the first non-ASCII operation.
#[derive(Debug)]
pub struct PainlessString<'a> {
    text: Cow<'a, str>,
    is_ascii: bool,
    /// For each UTF-16 code unit, the UTF-8 byte offset of its scalar value,
    /// followed by a sentinel equal to the UTF-8 byte length.
    utf16_to_utf8: OnceCell<Vec<usize>>,
}

impl<'a> Clone for PainlessString<'a> {
    fn clone(&self) -> Self {
        Self {
            text: self.text.clone(),
            is_ascii: self.is_ascii,
            utf16_to_utf8: OnceCell::new(),
        }
    }
}

impl PartialEq for PainlessString<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Eq for PainlessString<'_> {}

impl PartialEq<str> for PainlessString<'_> {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<&str> for PainlessString<'_> {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<String> for PainlessString<'_> {
    fn eq(&self, other: &String) -> bool {
        self.as_str() == other.as_str()
    }
}

impl<'a> PainlessString<'a> {
    /// Creates a borrowed Painless string view over `text`.
    #[must_use]
    pub fn new(text: &'a str) -> Self {
        Self {
            text: Cow::Borrowed(text),
            is_ascii: text.is_ascii(),
            utf16_to_utf8: OnceCell::new(),
        }
    }

    /// Alias for [`PainlessString::new`].
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(text: &'a str) -> Self {
        Self::new(text)
    }

    /// Creates an owning Painless string view.
    #[must_use]
    pub fn from_owned(text: String) -> Self {
        let is_ascii = text.is_ascii();
        Self {
            text: Cow::Owned(text),
            is_ascii,
            utf16_to_utf8: OnceCell::new(),
        }
    }

    /// Borrows the underlying UTF-8 text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.text
    }

    /// Returns `true` when the string is pure ASCII, enabling O(1) byte-index
    /// to UTF-16 code-unit index equivalence.
    #[must_use]
    pub const fn is_ascii(&self) -> bool {
        self.is_ascii
    }

    fn table(&self) -> &[usize] {
        self.utf16_to_utf8.get_or_init(|| {
            let mut table = Vec::with_capacity(self.text.len() + 1);
            for (byte_idx, ch) in self.text.char_indices() {
                for _ in 0..ch.len_utf16() {
                    table.push(byte_idx);
                }
            }
            table.push(self.text.len());
            table
        })
    }

    /// Exact Java `String.length()`: number of UTF-16 code units.
    #[must_use]
    pub fn utf16_len(&self) -> usize {
        if self.is_ascii {
            self.text.len()
        } else {
            self.table().len().saturating_sub(1)
        }
    }

    /// Alias for [`PainlessString::utf16_len`].
    #[must_use]
    pub fn length(&self) -> usize {
        self.utf16_len()
    }

    /// Resolves an exact UTF-16 code-unit offset to a UTF-8 byte boundary.
    ///
    /// Returns [`ScriptError::IndexOutOfBounds`] past the end of the string and
    /// [`ScriptError::IllegalArgument`] when the offset lands on the low
    /// surrogate half of a supplementary-plane character (which cannot be
    /// represented as a valid UTF-8 slice boundary).
    pub fn utf16_offset_to_utf8_byte(&self, utf16_idx: usize) -> Result<usize, ScriptError> {
        let len = self.utf16_len();
        if utf16_idx > len {
            return Err(ScriptError::IndexOutOfBounds);
        }
        if self.is_ascii {
            return Ok(utf16_idx);
        }
        if utf16_idx == len {
            return Ok(self.text.len());
        }
        let table = self.table();
        let byte = table[utf16_idx];
        if utf16_idx > 0 && table[utf16_idx - 1] == byte {
            return Err(ScriptError::IllegalArgument);
        }
        Ok(byte)
    }

    /// Like [`PainlessString::utf16_offset_to_utf8_byte`], but rounds an
    /// offset that falls on a low surrogate up to the next valid boundary.
    pub(crate) fn utf16_offset_to_utf8_byte_ceil(
        &self,
        utf16_idx: usize,
    ) -> Result<usize, ScriptError> {
        let len = self.utf16_len();
        if utf16_idx > len {
            return Err(ScriptError::IndexOutOfBounds);
        }
        if self.is_ascii {
            return Ok(utf16_idx);
        }
        if utf16_idx == len {
            return Ok(self.text.len());
        }
        let table = self.table();
        let byte = table[utf16_idx];
        if utf16_idx > 0 && table[utf16_idx - 1] == byte {
            let next = table
                .get(utf16_idx + 1)
                .copied()
                .ok_or(ScriptError::IllegalState)?;
            return Ok(next);
        }
        Ok(byte)
    }

    /// Converts a UTF-8 byte offset to its UTF-16 code-unit offset.
    ///
    /// For ASCII strings this is the identity (clamped to the length). For
    /// non-ASCII strings valid character-boundary inputs map exactly; interior
    /// byte offsets floor to the scalar value's UTF-16 start.
    #[must_use]
    pub fn utf8_byte_to_utf16_offset(&self, byte_idx: usize) -> usize {
        if self.is_ascii {
            return byte_idx.min(self.text.len());
        }
        if byte_idx >= self.text.len() {
            return self.utf16_len();
        }
        let table = self.table();
        let idx = table.partition_point(|&byte| byte < byte_idx);
        if idx >= table.len() - 1 {
            return self.utf16_len();
        }
        if table[idx] == byte_idx {
            return idx;
        }
        if idx == 0 {
            return 0;
        }
        let byte = table[idx - 1];
        let mut first = idx - 1;
        while first > 0 && table[first - 1] == byte {
            first -= 1;
        }
        first
    }

    /// Java `String.charAt(int)`: returns the exact UTF-16 code unit,
    /// including high/low surrogate halves of supplementary-plane characters.
    pub fn char_at(&self, index_utf16: usize) -> Result<u16, ScriptError> {
        let len = self.utf16_len();
        if index_utf16 >= len {
            return Err(ScriptError::IndexOutOfBounds);
        }
        if self.is_ascii {
            return self
                .text
                .as_bytes()
                .get(index_utf16)
                .copied()
                .map(u16::from)
                .ok_or(ScriptError::IndexOutOfBounds);
        }
        let table = self.table();
        let byte = table[index_utf16];
        let ch = self
            .text
            .get(byte..)
            .and_then(|rest| rest.chars().next())
            .ok_or(ScriptError::IllegalState)?;
        if ch.len_utf16() == 1 {
            return Ok(ch as u16);
        }
        let is_low = index_utf16 > 0 && table[index_utf16 - 1] == byte;
        let value = (ch as u32) - 0x1_0000;
        if is_low {
            Ok((0xDC00 + (value & 0x3FF)) as u16)
        } else {
            Ok((0xD800 + (value >> 10)) as u16)
        }
    }

    /// Java `String.codePointAt(int)`: returns the full Unicode scalar value,
    /// combining a high/low surrogate pair when present.
    pub fn code_point_at(&self, index_utf16: usize) -> Result<u32, ScriptError> {
        let len = self.utf16_len();
        if index_utf16 >= len {
            return Err(ScriptError::IndexOutOfBounds);
        }
        let first = u32::from(self.char_at(index_utf16)?);
        if (0xD800..=0xDBFF).contains(&first) && index_utf16 + 1 < len {
            let second = u32::from(self.char_at(index_utf16 + 1)?);
            if (0xDC00..=0xDFFF).contains(&second) {
                return Ok(0x1_0000 + ((first - 0xD800) << 10) + (second - 0xDC00));
            }
        }
        Ok(first)
    }

    /// Java `String.substring(int)`.
    pub fn substring(&self, start_utf16: usize) -> Result<String, ScriptError> {
        let len = self.utf16_len();
        if start_utf16 > len {
            return Err(ScriptError::IndexOutOfBounds);
        }
        self.substring_range(start_utf16, len)
    }

    /// Java `String.substring(int, int)`.
    ///
    /// Returns [`ScriptError::IndexOutOfBounds`] for inverted or
    /// out-of-range bounds and [`ScriptError::IllegalArgument`] when a bound
    /// splits a supplementary-plane surrogate pair (unrepresentable in UTF-8).
    pub fn substring_range(
        &self,
        start_utf16: usize,
        end_utf16: usize,
    ) -> Result<String, ScriptError> {
        let len = self.utf16_len();
        if start_utf16 > end_utf16 || end_utf16 > len {
            return Err(ScriptError::IndexOutOfBounds);
        }
        if start_utf16 == end_utf16 {
            return Ok(String::new());
        }
        if self.is_ascii {
            return Ok(self.text[start_utf16..end_utf16].to_owned());
        }
        let start_byte = self.utf16_offset_to_utf8_byte(start_utf16)?;
        let end_byte = self.utf16_offset_to_utf8_byte(end_utf16)?;
        Ok(self.text[start_byte..end_byte].to_owned())
    }

    /// Java `String.indexOf(String, int)` returning a UTF-16 code-unit index
    /// or `-1`.
    #[must_use]
    pub fn index_of(&self, needle: &str, from_utf16: i64) -> i64 {
        let len = self.utf16_len();
        let from = if from_utf16 < 0 {
            0usize
        } else {
            usize::try_from(from_utf16).unwrap_or(usize::MAX)
        };
        if needle.is_empty() {
            // Java returns the string length for an empty needle when
            // `fromIndex >= length` (including beyond the end).
            return i64::try_from(from.min(len)).unwrap_or(i64::MAX);
        }
        if from >= len {
            return -1;
        }
        let byte_start = if self.is_ascii {
            from
        } else {
            let table = self.table();
            let byte = table[from];
            if from > 0 && table[from - 1] == byte {
                table.get(from + 1).copied().unwrap_or(self.text.len())
            } else {
                byte
            }
        };
        let Some(rest) = self.text.get(byte_start..) else {
            return -1;
        };
        let Some(rel) = rest.find(needle) else {
            return -1;
        };
        let utf16_idx = self.utf8_byte_to_utf16_offset(byte_start + rel);
        i64::try_from(utf16_idx).unwrap_or(i64::MAX)
    }

    /// Java `String.lastIndexOf(String, int)` returning a UTF-16 code-unit
    /// index or `-1`.
    #[must_use]
    pub fn last_index_of(&self, needle: &str, from_utf16: i64) -> i64 {
        if from_utf16 < 0 {
            return -1;
        }
        let len = self.utf16_len();
        let from = usize::try_from(from_utf16).unwrap_or(usize::MAX).min(len);
        if needle.is_empty() {
            return i64::try_from(from).unwrap_or(i64::MAX);
        }
        let needle_len = utf16_len(needle);
        if needle_len > len {
            return -1;
        }
        let max_start = from.min(len - needle_len);
        let finder: &str = self.as_str();
        let mut best: i64 = -1;
        let mut search_byte = 0usize;
        while search_byte <= finder.len() {
            let Some(rest) = finder.get(search_byte..) else {
                break;
            };
            let Some(rel) = rest.find(needle) else {
                break;
            };
            let found_byte = search_byte + rel;
            let found_utf16 = self.utf8_byte_to_utf16_offset(found_byte);
            if found_utf16 > max_start {
                break;
            }
            best = i64::try_from(found_utf16).unwrap_or(i64::MAX);
            let Some(ch) = finder.get(found_byte..).and_then(|s| s.chars().next()) else {
                break;
            };
            let next = found_byte + ch.len_utf8();
            if next <= search_byte {
                break;
            }
            search_byte = next;
        }
        best
    }

    /// Java `String.contains(CharSequence)`.
    #[must_use]
    pub fn contains(&self, needle: &str) -> bool {
        self.as_str().contains(needle)
    }

    /// Java `String.startsWith(String, int)`.
    #[must_use]
    pub fn starts_with(&self, prefix: &str, toffset_utf16: usize) -> bool {
        if toffset_utf16 > self.utf16_len() {
            return false;
        }
        if prefix.is_empty() {
            return true;
        }
        if self.is_ascii {
            return self
                .as_str()
                .get(toffset_utf16..)
                .is_some_and(|rest| rest.starts_with(prefix));
        }
        match self.utf16_offset_to_utf8_byte(toffset_utf16) {
            Ok(byte) => self
                .as_str()
                .get(byte..)
                .is_some_and(|rest| rest.starts_with(prefix)),
            Err(ScriptError::IllegalArgument) => false,
            Err(_) => false,
        }
    }

    /// Java `String.endsWith(String)`.
    #[must_use]
    pub fn ends_with(&self, suffix: &str) -> bool {
        self.as_str().ends_with(suffix)
    }

    /// Java `String.replace(CharSequence, CharSequence)` literal replacement
    /// (all non-overlapping occurrences, left to right).
    #[must_use]
    pub fn replace_literal(&self, target: &str, replacement: &str) -> String {
        if target.is_empty() {
            let mut out = String::with_capacity(
                self.as_str().len() + replacement.len() * (self.as_str().len() + 1),
            );
            out.push_str(replacement);
            for ch in self.as_str().chars() {
                out.push(ch);
                out.push_str(replacement);
            }
            return out;
        }
        let mut out = String::with_capacity(self.as_str().len());
        let mut rest = self.as_str();
        while let Some(pos) = rest.find(target) {
            out.push_str(&rest[..pos]);
            out.push_str(replacement);
            rest = &rest[pos + target.len()..];
        }
        out.push_str(rest);
        out
    }

    /// Java `Matcher.replaceAll` using the compiled Java-compatible pattern
    /// and `$0`/`$1`/`${name}` replacement expansion.
    pub fn replace_all(
        &self,
        pattern: &CompiledPattern,
        replacement: &str,
    ) -> Result<String, ScriptError> {
        pattern.matcher(self.as_str()).replace_all(replacement)
    }

    /// Java `Matcher.replaceFirst` using the compiled Java-compatible pattern.
    pub fn replace_first(
        &self,
        pattern: &CompiledPattern,
        replacement: &str,
    ) -> Result<String, ScriptError> {
        pattern.matcher(self.as_str()).replace_first(replacement)
    }

    /// Java `String.split(String regex, int limit)`.
    ///
    /// `limit == 0` discards trailing empty strings, `limit < 0` keeps all
    /// trailing empty strings, and `limit > 0` caps the result to at most
    /// `limit` slices with the last slice containing the unsplit remainder.
    pub fn split(&self, pattern: &CompiledPattern, limit: i32) -> Result<Vec<String>, ScriptError> {
        let text = self.as_str();
        let mut matcher = pattern.matcher(text);
        let match_limited = limit > 0;
        let limit_usize = if match_limited { limit as usize } else { 0 };
        let mut index = 0usize;
        let mut match_list: Vec<String> = Vec::new();
        while matcher.find()? {
            let Some((match_start, match_end)) = matcher.match_span_bytes() else {
                continue;
            };
            if !match_limited || match_list.len() < limit_usize - 1 {
                if index == 0 && match_start == 0 && match_start == match_end {
                    // Java skips a zero-width match at the beginning.
                    continue;
                }
                match_list.push(text[index..match_start].to_owned());
                index = match_end;
            } else if match_list.len() == limit_usize - 1 {
                match_list.push(text[index..].to_owned());
                index = match_end;
                break;
            }
        }
        if index == 0 {
            return Ok(vec![text.to_owned()]);
        }
        if !match_limited || match_list.len() < limit_usize {
            match_list.push(text[index..].to_owned());
        }
        if limit == 0 {
            while match_list.last().is_some_and(String::is_empty) {
                match_list.pop();
            }
        }
        Ok(match_list)
    }
}

impl Deref for PainlessString<'_> {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        self.as_str()
    }
}

impl AsRef<str> for PainlessString<'_> {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for PainlessString<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl<'a> From<&'a str> for PainlessString<'a> {
    fn from(text: &'a str) -> Self {
        Self::new(text)
    }
}

impl<'a> From<&'a String> for PainlessString<'a> {
    fn from(text: &'a String) -> Self {
        Self::new(text.as_str())
    }
}

impl<'a> From<String> for PainlessString<'a> {
    fn from(text: String) -> Self {
        Self::from_owned(text)
    }
}

/// Converts an arena-backed string handle into a borrowed [`PainlessString`].
pub trait PainlessStrHandle {
    /// Resolves this handle into an arena chunk handle.
    fn resolve_chunk_handle(self) -> Result<ChunkHandle, ScriptError>;
}

impl PainlessStrHandle for DefValue {
    fn resolve_chunk_handle(self) -> Result<ChunkHandle, ScriptError> {
        if self.tag() != ValueTag::Str {
            return Err(ScriptError::TypeError);
        }
        self.as_chunk_ref().ok_or(ScriptError::IllegalState)
    }
}

impl PainlessStrHandle for &DefValue {
    fn resolve_chunk_handle(self) -> Result<ChunkHandle, ScriptError> {
        (*self).resolve_chunk_handle()
    }
}

impl PainlessStrHandle for ChunkHandle {
    fn resolve_chunk_handle(self) -> Result<ChunkHandle, ScriptError> {
        Ok(self)
    }
}

impl PainlessStrHandle for &ChunkHandle {
    fn resolve_chunk_handle(self) -> Result<ChunkHandle, ScriptError> {
        Ok(*self)
    }
}

impl<'a> PainlessString<'a> {
    /// Borrows an arena-allocated string handle directly as a [`PainlessString`].
    pub fn from_arena<H: PainlessStrHandle>(
        arena: &'a ScriptArena,
        handle: H,
    ) -> Result<Self, ScriptError> {
        let chunk = handle.resolve_chunk_handle()?;
        let text = arena.get_str(chunk).ok_or(ScriptError::IllegalState)?;
        Ok(Self::new(text))
    }
}

impl ScriptArena {
    /// Allocates a Painless string inside the arena, returning a `Str`
    /// [`DefValue`].
    pub fn alloc_painless_str(&mut self, value: &str) -> Result<DefValue, ScriptError> {
        self.alloc_str(value)
    }

    /// Resolves an arena string handle into a borrowed [`PainlessString`].
    pub fn painless_str_from_handle<H: PainlessStrHandle>(
        &self,
        handle: H,
    ) -> Result<PainlessString<'_>, ScriptError> {
        let chunk = handle.resolve_chunk_handle()?;
        let text = self.get_str(chunk).ok_or(ScriptError::IllegalState)?;
        Ok(PainlessString::new(text))
    }
}

/// Free-function form of [`ScriptArena::alloc_painless_str`].
pub fn alloc_painless_str(arena: &mut ScriptArena, value: &str) -> Result<DefValue, ScriptError> {
    arena.alloc_painless_str(value)
}

/// Free-function form of [`ScriptArena::painless_str_from_handle`].
pub fn painless_str_from_handle<H: PainlessStrHandle>(
    arena: &ScriptArena,
    handle: H,
) -> Result<PainlessString<'_>, ScriptError> {
    arena.painless_str_from_handle(handle)
}
