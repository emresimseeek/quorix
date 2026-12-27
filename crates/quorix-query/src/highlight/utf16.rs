//! Strict UTF-16 code-unit to UTF-8 byte boundary conversion helpers for highlighters.
//!
//! Guarantees that converted offsets NEVER split a multi-byte UTF-8 sequence or a UTF-16
//! surrogate pair (emoji, astral CJK, Turkish `İ/ı`).

/// Snaps `byte_pos` down (toward `0`) to the nearest valid UTF-8 character boundary.
#[must_use]
pub fn snap_byte_floor(text: &str, byte_pos: usize) -> usize {
    let mut pos = byte_pos.min(text.len());
    while pos > 0 && !text.is_char_boundary(pos) {
        pos -= 1;
    }
    pos
}

/// Snaps `byte_pos` up (toward `text.len()`) to the nearest valid UTF-8 character boundary.
#[must_use]
pub fn snap_byte_ceil(text: &str, byte_pos: usize) -> usize {
    let mut pos = byte_pos.min(text.len());
    while pos < text.len() && !text.is_char_boundary(pos) {
        pos += 1;
    }
    pos
}

/// Computes the UTF-16 code-unit length of `text`.
#[must_use]
pub fn utf16_len(text: &str) -> u32 {
    if text.is_ascii() {
        return u32::try_from(text.len()).unwrap_or(u32::MAX);
    }
    let mut units = 0_usize;
    for &b in text.as_bytes() {
        units += usize::from((b & 0xC0) != 0x80) + usize::from(b >= 0xF0);
    }
    u32::try_from(units).unwrap_or(u32::MAX)
}

/// Converts a UTF-8 byte offset (snapped down to a char boundary) into a UTF-16 code-unit offset.
#[must_use]
pub fn byte_to_utf16_offset(text: &str, byte_offset: usize) -> u32 {
    let safe = snap_byte_floor(text, byte_offset);
    utf16_len(&text[..safe])
}

/// Converts a UTF-16 code-unit offset to a valid UTF-8 byte offset, snapping **down**
/// if the offset lands in the middle of a surrogate pair.
#[must_use]
pub fn utf16_offset_to_byte_floor(text: &str, utf16_offset: u32) -> usize {
    if text.is_ascii() {
        return (utf16_offset as usize).min(text.len());
    }
    let target = utf16_offset as usize;
    let mut cur_utf16 = 0_usize;
    for (byte_idx, ch) in text.char_indices() {
        if cur_utf16 >= target {
            return byte_idx;
        }
        let ch_units = ch.len_utf16();
        if cur_utf16 + ch_units > target {
            // Lands inside a surrogate pair: snap down to char start.
            return byte_idx;
        }
        cur_utf16 += ch_units;
    }
    text.len()
}

/// Converts a UTF-16 code-unit offset to a valid UTF-8 byte offset, snapping **up**
/// if the offset lands in the middle of a surrogate pair.
#[must_use]
pub fn utf16_offset_to_byte_ceil(text: &str, utf16_offset: u32) -> usize {
    if text.is_ascii() {
        return (utf16_offset as usize).min(text.len());
    }
    let target = utf16_offset as usize;
    let mut cur_utf16 = 0_usize;
    for (byte_idx, ch) in text.char_indices() {
        if cur_utf16 >= target {
            return byte_idx;
        }
        cur_utf16 += ch.len_utf16();
        if cur_utf16 > target {
            // Lands inside a surrogate pair: snap up to char end.
            return byte_idx + ch.len_utf8();
        }
    }
    text.len()
}

/// Converts a UTF-16 half-open range `[start_utf16, end_utf16)` into a safe, non-empty
/// UTF-8 byte range `(start_byte, end_byte)` snapped so surrogate pairs are never split.
///
/// Returns `None` if the resulting range is empty or invalid.
#[must_use]
pub fn utf16_span_to_byte_range(
    text: &str,
    start_utf16: u32,
    end_utf16: u32,
) -> Option<(usize, usize)> {
    if end_utf16 <= start_utf16 {
        return None;
    }
    let start_byte = utf16_offset_to_byte_floor(text, start_utf16);
    let end_byte = utf16_offset_to_byte_ceil(text, end_utf16);
    if start_byte < end_byte
        && end_byte <= text.len()
        && text.is_char_boundary(start_byte)
        && text.is_char_boundary(end_byte)
    {
        Some((start_byte, end_byte))
    } else {
        None
    }
}

/// Truncates `text` to at most `max_utf16_units` UTF-16 code units without splitting
/// any UTF-8 character or UTF-16 surrogate pair.
#[must_use]
pub fn truncate_utf16_safe(text: &str, max_utf16_units: usize) -> &str {
    if max_utf16_units == 0 {
        return "";
    }
    let end_utf16 = u32::try_from(max_utf16_units).unwrap_or(u32::MAX);
    let end_byte = utf16_offset_to_byte_floor(text, end_utf16);
    &text[..end_byte]
}

/// Forward cursor mapping sorted UTF-16 code-unit offsets and UTF-8 byte offsets in one pass.
pub(crate) struct Utf16Cursor<'a> {
    text: &'a str,
    byte_pos: usize,
    u16_pos: u32,
}

impl<'a> Utf16Cursor<'a> {
    #[inline]
    pub(crate) const fn new(text: &'a str) -> Self {
        Self {
            text,
            byte_pos: 0,
            u16_pos: 0,
        }
    }

    /// Returns the valid UTF-8 byte offset for `target_u16`, snapping down inside a surrogate pair.
    #[inline]
    pub(crate) fn byte_floor(&mut self, target_u16: u32) -> usize {
        if target_u16 < self.u16_pos {
            self.byte_pos = 0;
            self.u16_pos = 0;
        }
        if target_u16 == self.u16_pos {
            return self.byte_pos;
        }
        let bytes = self.text.as_bytes();
        let len = bytes.len();
        while self.byte_pos < len && self.u16_pos < target_u16 {
            let b = bytes[self.byte_pos];
            if b < 0x80 {
                // Fast run across contiguous ASCII bytes where 1 byte == 1 UTF-16 code unit.
                let rem = (target_u16 - self.u16_pos) as usize;
                let max_end = len.min(self.byte_pos + rem);
                let mut i = self.byte_pos + 1;
                while i < max_end && bytes[i] < 0x80 {
                    i += 1;
                }
                let step = i - self.byte_pos;
                self.byte_pos = i;
                self.u16_pos += step as u32;
            } else {
                let Some(ch) = self.text[self.byte_pos..].chars().next() else {
                    break;
                };
                let ch_units = ch.len_utf16() as u32;
                if self.u16_pos + ch_units > target_u16 {
                    return self.byte_pos;
                }
                self.byte_pos += ch.len_utf8();
                self.u16_pos += ch_units;
            }
        }
        self.byte_pos
    }

    /// Returns the valid UTF-8 byte offset for `target_u16`, snapping up inside a surrogate pair.
    #[inline]
    pub(crate) fn byte_ceil(&mut self, target_u16: u32) -> usize {
        let pos = self.byte_floor(target_u16);
        if self.u16_pos < target_u16
            && pos < self.text.len()
            && let Some(ch) = self.text[pos..].chars().next()
        {
            self.byte_pos += ch.len_utf8();
            self.u16_pos += ch.len_utf16() as u32;
            return self.byte_pos;
        }
        pos
    }

    /// Converts `[start_u16, end_u16)` to a non-empty valid UTF-8 byte range, preserving the
    /// cursor at `start_u16` so repeated or overlapping start offsets stay O(1).
    #[inline]
    pub(crate) fn span_to_byte_range(
        &mut self,
        start_u16: u32,
        end_u16: u32,
    ) -> Option<(usize, usize)> {
        if end_u16 <= start_u16 {
            return None;
        }
        let start_byte = self.byte_floor(start_u16);
        let saved_u16 = self.u16_pos;
        let end_byte = self.byte_ceil(end_u16);
        self.byte_pos = start_byte;
        self.u16_pos = saved_u16;
        if start_byte < end_byte
            && end_byte <= self.text.len()
            && self.text.is_char_boundary(start_byte)
            && self.text.is_char_boundary(end_byte)
        {
            Some((start_byte, end_byte))
        } else {
            None
        }
    }

    /// Returns the UTF-16 offset at `target_byte`, snapping down to a char boundary.
    #[inline]
    pub(crate) fn u16_of_byte(&mut self, target_byte: usize) -> u32 {
        let safe = target_byte.min(self.text.len());
        if safe < self.byte_pos {
            self.byte_pos = 0;
            self.u16_pos = 0;
        }
        if safe == self.byte_pos {
            return self.u16_pos;
        }
        let bytes = self.text.as_bytes();
        while self.byte_pos < safe {
            let b = bytes[self.byte_pos];
            if b < 0x80 {
                let mut i = self.byte_pos + 1;
                while i < safe && bytes[i] < 0x80 {
                    i += 1;
                }
                self.u16_pos += (i - self.byte_pos) as u32;
                self.byte_pos = i;
            } else {
                let Some(ch) = self.text[self.byte_pos..].chars().next() else {
                    break;
                };
                let next_byte = self.byte_pos + ch.len_utf8();
                if next_byte > safe {
                    break;
                }
                self.byte_pos = next_byte;
                self.u16_pos += ch.len_utf16() as u32;
            }
        }
        self.u16_pos
    }
}
