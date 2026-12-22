//! Streaming UTF-8 byte-to-UTF-16 code-unit offset conversion and `CharFilter` offset mapping.

use std::cmp::Ordering;

/// Computes the exact number of UTF-16 code units required to encode `s`.
///
/// Uses an O(1) fast path when `s` is pure ASCII and a branchless UTF-8 leading-byte scan
/// otherwise (counting 1 unit per BMP scalar value and 2 units per astral scalar value `>= U+10000`).
#[must_use]
pub fn utf8_to_utf16_len(s: &str) -> u32 {
    if s.is_ascii() {
        return u32::try_from(s.len()).unwrap_or(u32::MAX);
    }

    let mut units = 0usize;
    for &b in s.as_bytes() {
        // Every non-continuation byte (`b & 0xC0 != 0x80`) starts a scalar value (1 unit);
        // 4-byte UTF-8 leaders (`b >= 0xF0`) represent astral code points requiring a surrogate pair (+1).
        units += usize::from((b & 0xC0) != 0x80) + usize::from(b >= 0xF0);
    }
    u32::try_from(units).unwrap_or(u32::MAX)
}

/// Advances (or rewinds) a UTF-8 byte / UTF-16 code-unit cursor to `target_byte`.
///
/// # Panics
///
/// Panics if `target_byte` exceeds `input.len()` or does not lie on a UTF-8 character boundary.
pub(crate) fn advance_utf16_cursor(
    input: &str,
    is_ascii: bool,
    cur_byte: &mut usize,
    cur_utf16: &mut u32,
    target_byte: usize,
) -> u32 {
    assert!(
        target_byte <= input.len() && input.is_char_boundary(target_byte),
        "target byte {target_byte} is not a valid UTF-8 char boundary for input len {}",
        input.len()
    );

    if is_ascii {
        *cur_byte = target_byte;
        *cur_utf16 = u32::try_from(target_byte).unwrap_or(u32::MAX);
        return *cur_utf16;
    }

    match target_byte.cmp(cur_byte) {
        Ordering::Equal => *cur_utf16,
        Ordering::Greater => {
            let delta = utf8_to_utf16_len(&input[*cur_byte..target_byte]);
            *cur_byte = target_byte;
            *cur_utf16 = cur_utf16.saturating_add(delta);
            *cur_utf16
        }
        Ordering::Less => {
            let back_dist = *cur_byte - target_byte;
            if back_dist < target_byte {
                let delta = utf8_to_utf16_len(&input[target_byte..*cur_byte]);
                *cur_utf16 = cur_utf16.saturating_sub(delta);
            } else {
                *cur_utf16 = utf8_to_utf16_len(&input[..target_byte]);
            }
            *cur_byte = target_byte;
            *cur_utf16
        }
    }
}

/// Streaming forward converter from UTF-8 byte indices to Lucene-exact UTF-16 code-unit offsets.
#[derive(Debug, Clone)]
pub struct Utf16OffsetTracker<'a> {
    input: &'a str,
    is_ascii: bool,
    byte_pos: usize,
    utf16_pos: u32,
}

impl<'a> Utf16OffsetTracker<'a> {
    /// Creates a new tracker positioned at byte `0` / UTF-16 unit `0`.
    #[must_use]
    pub fn new(input: &'a str) -> Self {
        Self {
            input,
            is_ascii: input.is_ascii(),
            byte_pos: 0,
            utf16_pos: 0,
        }
    }

    /// Returns `true` when the tracked input is pure ASCII (enabling O(1) offset math).
    #[must_use]
    pub const fn is_ascii(&self) -> bool {
        self.is_ascii
    }

    /// Returns the current UTF-8 byte cursor position.
    #[must_use]
    pub const fn byte_pos(&self) -> usize {
        self.byte_pos
    }

    /// Returns the current UTF-16 code-unit offset.
    #[must_use]
    pub const fn utf16_pos(&self) -> u32 {
        self.utf16_pos
    }

    /// Returns the underlying input string slice.
    #[must_use]
    pub const fn input(&self) -> &'a str {
        self.input
    }

    /// Moves the cursor to `byte_pos` and returns the corresponding UTF-16 code-unit offset.
    ///
    /// # Panics
    ///
    /// Panics if `byte_pos` is out of bounds or not on a UTF-8 character boundary.
    pub fn advance_to(&mut self, byte_pos: usize) -> u32 {
        advance_utf16_cursor(
            self.input,
            self.is_ascii,
            &mut self.byte_pos,
            &mut self.utf16_pos,
            byte_pos,
        )
    }

    /// Converts a `[start_byte, end_byte)` UTF-8 span into `(start_utf16, end_utf16)`.
    ///
    /// # Panics
    ///
    /// Panics if `start_byte > end_byte` or either index is not a valid UTF-8 character boundary.
    pub fn span(&mut self, start_byte: usize, end_byte: usize) -> (u32, u32) {
        assert!(
            start_byte <= end_byte,
            "start_byte {start_byte} must not exceed end_byte {end_byte}"
        );
        let start = self.advance_to(start_byte);
        let end = self.advance_to(end_byte);
        (start, end)
    }
}

/// Single piecewise-constant offset correction entry produced by a `CharFilter`.
///
/// Mirrors Lucene's `CharFilter.addOffCorrectMap`: for any transformed UTF-16 offset `>= output_utf16`
/// (until the next entry), `original_utf16 = current_utf16 + cumulative_diff`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CharFilterOffsetEntry {
    /// First transformed UTF-16 offset at which `cumulative_diff` takes effect.
    pub output_utf16: u32,
    /// Cumulative `original_utf16 - transformed_utf16` shift.
    pub cumulative_diff: i64,
}

/// Reusable piecewise-constant offset correction table for `CharFilter` transformations.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct OffsetCorrector {
    entries: Vec<CharFilterOffsetEntry>,
}

impl OffsetCorrector {
    /// Creates an empty corrector without allocating.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Creates an empty corrector with pre-allocated entry capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
        }
    }

    /// Clears all recorded entries while preserving heap capacity for reuse.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Returns `true` if no offset shifts have been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the number of recorded offset correction entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns the ordered correction entries.
    #[must_use]
    pub fn entries(&self) -> &[CharFilterOffsetEntry] {
        &self.entries
    }

    /// Returns the most recently recorded cumulative shift, or `0` if empty.
    #[must_use]
    pub fn last_cumulative_diff(&self) -> i64 {
        self.entries.last().map_or(0, |entry| entry.cumulative_diff)
    }

    /// Records a cumulative offset shift effective starting at `output_utf16`.
    ///
    /// Consecutive entries sharing the same `output_utf16` coalesce in place so the table remains
    /// strictly ascending for binary search.
    ///
    /// # Panics
    ///
    /// Panics if `output_utf16` is smaller than the previous entry's `output_utf16`.
    pub fn add_correction(&mut self, output_utf16: u32, cumulative_diff: i64) {
        if let Some(last) = self.entries.last_mut() {
            assert!(
                output_utf16 >= last.output_utf16,
                "offset correction positions must be monotonic: {output_utf16} < {}",
                last.output_utf16
            );
            if output_utf16 == last.output_utf16 {
                last.cumulative_diff = cumulative_diff;
                return;
            }
        }
        self.entries.push(CharFilterOffsetEntry {
            output_utf16,
            cumulative_diff,
        });
    }

    /// Records a replacement at `output_start_utf16` transforming `orig_len_utf16` UTF-16 units
    /// into `repl_len_utf16` UTF-16 units.
    pub fn record_replacement(
        &mut self,
        output_start_utf16: u32,
        orig_len_utf16: u32,
        repl_len_utf16: u32,
    ) {
        let diff = i64::from(orig_len_utf16) - i64::from(repl_len_utf16);
        if diff == 0 {
            return;
        }
        let prev = self.last_cumulative_diff();
        if diff > 0 {
            self.add_correction(
                output_start_utf16.saturating_add(repl_len_utf16),
                prev + diff,
            );
        } else {
            let base = output_start_utf16.saturating_add(orig_len_utf16.max(1));
            let extra_count = u32::try_from(-diff).unwrap_or(u32::MAX);
            for extra in 0..extra_count {
                self.add_correction(base.saturating_add(extra), prev - i64::from(extra) - 1);
            }
        }
    }

    /// Maps a transformed UTF-16 offset back to the pre-filter UTF-16 coordinate space.
    #[must_use]
    pub fn correct_offset(&self, current_utf16: u32) -> u32 {
        if self.entries.is_empty() {
            return current_utf16;
        }
        let idx = self
            .entries
            .partition_point(|entry| entry.output_utf16 <= current_utf16);
        let diff = if idx == 0 {
            0
        } else {
            self.entries[idx - 1].cumulative_diff
        };
        let adjusted = (i64::from(current_utf16) + diff).clamp(0, i64::from(u32::MAX));
        u32::try_from(adjusted).unwrap_or(u32::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_to_utf16_len_matches_std_encode_utf16() {
        let samples = [
            "",
            "hello world",
            "İstanbul ılgaz şğöüç",
            "東京 日本語",
            "🚀",
            "👨‍👩‍👧‍👦",
            "a İstanbul 東京 🚀👨‍👩‍👧‍👦 z",
        ];
        for s in samples {
            let expected = u32::try_from(s.encode_utf16().count()).unwrap();
            assert_eq!(utf8_to_utf16_len(s), expected, "mismatch for {s:?}");
        }
        assert_eq!(utf8_to_utf16_len("🚀"), 2);
        assert_eq!(utf8_to_utf16_len("👨‍👩‍👧‍👦"), 11);
    }

    #[test]
    fn tracker_ascii_fast_path_and_multibyte_offsets() {
        let ascii = "quorix search";
        let mut tracker = Utf16OffsetTracker::new(ascii);
        assert!(tracker.is_ascii());
        assert_eq!(tracker.span(0, 6), (0, 6));
        assert_eq!(tracker.span(7, 13), (7, 13));
        assert_eq!(tracker.advance_to(2), 2);
        assert_eq!(tracker.byte_pos(), 2);
        assert_eq!(tracker.utf16_pos(), 2);
        assert_eq!(tracker.input(), ascii);

        let mixed = "İstanbul 東京 🚀 👨‍👩‍👧‍👦 ok";
        let mut mixed_tracker = Utf16OffsetTracker::new(mixed);
        assert!(!mixed_tracker.is_ascii());

        let mut expected_utf16 = 0u32;
        for (byte_idx, ch) in mixed.char_indices() {
            let end_byte = byte_idx + ch.len_utf8();
            let ch_utf16 = u32::try_from(ch.len_utf16()).unwrap();
            assert_eq!(
                mixed_tracker.span(byte_idx, end_byte),
                (expected_utf16, expected_utf16 + ch_utf16)
            );
            expected_utf16 += ch_utf16;
        }
        assert_eq!(mixed_tracker.utf16_pos(), expected_utf16);
    }

    #[test]
    fn tracker_backward_seek_short_and_long() {
        let text = "🚀İstanbul東京";
        let mut tracker = Utf16OffsetTracker::new(text);
        let total_utf16 = utf8_to_utf16_len(text);
        assert_eq!(tracker.advance_to(text.len()), total_utf16);

        // Short backward seek (closer to end than start).
        let before_last = text.len() - '京'.len_utf8();
        assert_eq!(
            tracker.advance_to(before_last),
            utf8_to_utf16_len(&text[..before_last])
        );

        // Long backward seek (closer to start than current position).
        let after_rocket = '🚀'.len_utf8();
        assert_eq!(tracker.advance_to(after_rocket), 2);
        assert_eq!(tracker.advance_to(after_rocket), 2);
        assert_eq!(tracker.advance_to(0), 0);
    }

    #[test]
    #[should_panic(expected = "valid UTF-8 char boundary")]
    fn tracker_panics_on_non_char_boundary() {
        let mut tracker = Utf16OffsetTracker::new("İstanbul");
        let _ = tracker.advance_to(1);
    }

    #[test]
    fn offset_corrector_shrink_expand_coalesce_and_clamp() {
        // Identity fast path.
        let mut corr = OffsetCorrector::new();
        assert!(corr.is_empty());
        assert_eq!(corr.correct_offset(42), 42);

        // Shrink: "<b>" (3) -> "" (0) at 0.
        corr.record_replacement(0, 3, 0);
        assert_eq!(corr.len(), 1);
        assert_eq!(corr.correct_offset(0), 3);
        assert_eq!(corr.correct_offset(5), 8);

        // Same-length replacement is a no-op.
        corr.record_replacement(2, 2, 2);
        assert_eq!(corr.len(), 1);

        // Consecutive shrink at the same output offset coalesces in place.
        corr.record_replacement(0, 4, 0);
        assert_eq!(corr.len(), 1);
        assert_eq!(corr.last_cumulative_diff(), 7);
        assert_eq!(corr.correct_offset(0), 7);

        // Expand: "&" (1) -> "and" (3) at output 1.
        corr.clear();
        assert!(corr.is_empty());
        corr.record_replacement(1, 1, 3);
        assert_eq!(corr.correct_offset(0), 0);
        assert_eq!(corr.correct_offset(1), 1);
        assert_eq!(corr.correct_offset(2), 1);
        assert_eq!(corr.correct_offset(3), 1);
        assert_eq!(corr.correct_offset(4), 2);

        // Insertion: "" (0) -> "XX" (2) at output 0.
        corr.clear();
        corr.record_replacement(0, 0, 2);
        assert_eq!(corr.correct_offset(0), 0);
        assert_eq!(corr.correct_offset(1), 0);
        assert_eq!(corr.correct_offset(2), 0);
        assert_eq!(corr.correct_offset(3), 1);

        // Negative shift clamps cleanly to 0 rather than underflowing.
        corr.clear();
        corr.add_correction(0, -10);
        assert_eq!(corr.correct_offset(3), 0);
        assert_eq!(corr.correct_offset(15), 5);
    }

    #[test]
    #[should_panic(expected = "monotonic")]
    fn offset_corrector_panics_on_non_monotonic_position() {
        let mut corr = OffsetCorrector::with_capacity(2);
        corr.add_correction(5, 2);
        corr.add_correction(4, 3);
    }
}
