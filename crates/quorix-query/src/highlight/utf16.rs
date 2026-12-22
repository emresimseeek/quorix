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
