//! Lucene 10.6.0 / OpenSearch 3.10.1 tokenizers (`whitespace`, `keyword`, `letter`,
//! `lowercase`).
//!
//! Pure safe Rust (`#![deny(unsafe_code)]`) with zero per-token heap allocations, exact Java/Lucene
//! `Character.isWhitespace` and `Character.isLetter` predicates, exact UTF-16 `start_utf16` /
//! `end_utf16` offsets, and Lucene `CharTokenizer` UTF-16 chunking (never splitting surrogate
//! pairs and never dropping oversized tokens).

use quorix_common::{QuorixError, QuorixResult};

use crate::pipeline::{ResettableTokenStream, Tokenizer, TokenizerCursor, TokenizerStream};
use crate::standard_tokenizer::{DEFAULT_MAX_TOKEN_LENGTH, MAX_TOKEN_LENGTH_LIMIT};
use crate::token::{TokenKind, TokenRef, TokenStream};
use crate::utf16::utf8_to_utf16_len;

/// Default buffer size for [`KeywordTokenizer`], matching Lucene / OpenSearch 3.10.1.
pub const DEFAULT_KEYWORD_BUFFER_SIZE: usize = 256;

/// Validates `max_token_length` for `CharTokenizer`-based tokenizers (`1..=MAX_TOKEN_LENGTH_LIMIT`).
pub(crate) fn validate_max_token_length(max_token_length: usize) -> QuorixResult<usize> {
    if max_token_length == 0 {
        return Err(QuorixError::IllegalArgument {
            reason: "max_token_length must be greater than 0".to_owned(),
        });
    }
    if max_token_length > MAX_TOKEN_LENGTH_LIMIT {
        return Err(QuorixError::IllegalArgument {
            reason: format!("max_token_length must not exceed {MAX_TOKEN_LENGTH_LIMIT}"),
        });
    }
    Ok(max_token_length)
}

/// Validates `buffer_size` for [`KeywordTokenizer`] (`>= 1`).
pub(crate) fn validate_buffer_size(buffer_size: usize) -> QuorixResult<usize> {
    if buffer_size == 0 {
        return Err(QuorixError::IllegalArgument {
            reason: "buffer_size must be greater than 0".to_owned(),
        });
    }
    Ok(buffer_size)
}

/// Matches Java `Character.isWhitespace(int)` for ASCII bytes (`0x00..=0x7F`).
///
/// Includes `\t`, `\n`, `\x0B`, `\x0C`, `\r`, `' '`, and file/group/record/unit separators
/// `\x1C..=\x1F`.
#[inline]
#[must_use]
pub const fn is_lucene_ascii_whitespace(byte: u8) -> bool {
    matches!(
        byte,
        b'\t' | b'\n' | b'\x0B' | b'\x0C' | b'\r' | b' ' | b'\x1C'..=b'\x1F'
    )
}

/// Matches Java/Lucene `Character.isWhitespace(int)` for any Unicode scalar value.
///
/// Matches ASCII whitespace (`\t`, `\n`, `\x0B`, `\x0C`, `\r`, `' '`, `\x1C..=\x1F`) plus Unicode
/// `Zs`/`Zl`/`Zp` excluding non-breaking spaces `\u{00A0}`, `\u{2007}`, and `\u{202F}` (and
/// excluding `\u{0085}` NEXT LINE, which Java does not treat as whitespace).
#[inline]
#[must_use]
pub const fn is_lucene_whitespace(ch: char) -> bool {
    if ch.is_ascii() {
        return is_lucene_ascii_whitespace(ch as u8);
    }
    matches!(
        ch,
        '\u{1680}'
            | '\u{2000}'..='\u{2006}'
            | '\u{2008}'..='\u{200A}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{205F}'
            | '\u{3000}'
    )
}

/// Matches Java/Lucene `Character.isLetter(int)` (Unicode general categories `Lu | Ll | Lt | Lm | Lo`).
///
/// Uses an ASCII fast path, rejects all numeric code points (`Nd | Nl | No`, including Roman
/// numerals and `U+3007`), and excludes non-`L*` `Other_Alphabetic` marks and symbols (`Mn | Mc |
/// Me | So | Sm | Sk | Sc`).
#[inline]
#[must_use]
pub fn is_lucene_letter(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_alphabetic();
    }
    if !ch.is_alphabetic() || ch.is_numeric() {
        return false;
    }
    let cp = ch as u32;
    NON_LETTER_MARK_SYMBOL_RANGES
        .binary_search_by(|&(lo, hi)| {
            if hi < cp {
                std::cmp::Ordering::Less
            } else if lo > cp {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_err()
}

/// Sorted, disjoint inclusive ranges of non-ASCII Unicode code points in general categories
/// `Mn | Mc | Me | So | Sm | Sk | Sc` (Unicode 13.0.0 UCD), used to exclude non-`L*`
/// `Other_Alphabetic` code points from `char::is_alphabetic()` without excluding `Cn` slots.
const NON_LETTER_MARK_SYMBOL_RANGES: &[(u32, u32)] = &[
    (0x00A2, 0x00A6),
    (0x00A8, 0x00A9),
    (0x00AC, 0x00AC),
    (0x00AE, 0x00B1),
    (0x00B4, 0x00B4),
    (0x00B8, 0x00B8),
    (0x00D7, 0x00D7),
    (0x00F7, 0x00F7),
    (0x02C2, 0x02C5),
    (0x02D2, 0x02DF),
    (0x02E5, 0x02EB),
    (0x02ED, 0x02ED),
    (0x02EF, 0x036F),
    (0x0375, 0x0375),
    (0x0384, 0x0385),
    (0x03F6, 0x03F6),
    (0x0482, 0x0489),
    (0x058D, 0x058F),
    (0x0591, 0x05BD),
    (0x05BF, 0x05BF),
    (0x05C1, 0x05C2),
    (0x05C4, 0x05C5),
    (0x05C7, 0x05C7),
    (0x0606, 0x0608),
    (0x060B, 0x060B),
    (0x060E, 0x061A),
    (0x064B, 0x065F),
    (0x0670, 0x0670),
    (0x06D6, 0x06DC),
    (0x06DE, 0x06E4),
    (0x06E7, 0x06ED),
    (0x06FD, 0x06FE),
    (0x0711, 0x0711),
    (0x0730, 0x074A),
    (0x07A6, 0x07B0),
    (0x07EB, 0x07F3),
    (0x07F6, 0x07F6),
    (0x07FD, 0x07FF),
    (0x0816, 0x0819),
    (0x081B, 0x0823),
    (0x0825, 0x0827),
    (0x0829, 0x082D),
    (0x0859, 0x085B),
    (0x08D3, 0x08E1),
    (0x08E3, 0x0903),
    (0x093A, 0x093C),
    (0x093E, 0x094F),
    (0x0951, 0x0957),
    (0x0962, 0x0963),
    (0x0981, 0x0983),
    (0x09BC, 0x09BC),
    (0x09BE, 0x09C4),
    (0x09C7, 0x09C8),
    (0x09CB, 0x09CD),
    (0x09D7, 0x09D7),
    (0x09E2, 0x09E3),
    (0x09F2, 0x09F3),
    (0x09FA, 0x09FB),
    (0x09FE, 0x09FE),
    (0x0A01, 0x0A03),
    (0x0A3C, 0x0A3C),
    (0x0A3E, 0x0A42),
    (0x0A47, 0x0A48),
    (0x0A4B, 0x0A4D),
    (0x0A51, 0x0A51),
    (0x0A70, 0x0A71),
    (0x0A75, 0x0A75),
    (0x0A81, 0x0A83),
    (0x0ABC, 0x0ABC),
    (0x0ABE, 0x0AC5),
    (0x0AC7, 0x0AC9),
    (0x0ACB, 0x0ACD),
    (0x0AE2, 0x0AE3),
    (0x0AF1, 0x0AF1),
    (0x0AFA, 0x0AFF),
    (0x0B01, 0x0B03),
    (0x0B3C, 0x0B3C),
    (0x0B3E, 0x0B44),
    (0x0B47, 0x0B48),
    (0x0B4B, 0x0B4D),
    (0x0B55, 0x0B57),
    (0x0B62, 0x0B63),
    (0x0B70, 0x0B70),
    (0x0B82, 0x0B82),
    (0x0BBE, 0x0BC2),
    (0x0BC6, 0x0BC8),
    (0x0BCA, 0x0BCD),
    (0x0BD7, 0x0BD7),
    (0x0BF3, 0x0BFA),
    (0x0C00, 0x0C04),
    (0x0C3E, 0x0C44),
    (0x0C46, 0x0C48),
    (0x0C4A, 0x0C4D),
    (0x0C55, 0x0C56),
    (0x0C62, 0x0C63),
    (0x0C7F, 0x0C7F),
    (0x0C81, 0x0C83),
    (0x0CBC, 0x0CBC),
    (0x0CBE, 0x0CC4),
    (0x0CC6, 0x0CC8),
    (0x0CCA, 0x0CCD),
    (0x0CD5, 0x0CD6),
    (0x0CE2, 0x0CE3),
    (0x0D00, 0x0D03),
    (0x0D3B, 0x0D3C),
    (0x0D3E, 0x0D44),
    (0x0D46, 0x0D48),
    (0x0D4A, 0x0D4D),
    (0x0D4F, 0x0D4F),
    (0x0D57, 0x0D57),
    (0x0D62, 0x0D63),
    (0x0D79, 0x0D79),
    (0x0D81, 0x0D83),
    (0x0DCA, 0x0DCA),
    (0x0DCF, 0x0DD4),
    (0x0DD6, 0x0DD6),
    (0x0DD8, 0x0DDF),
    (0x0DF2, 0x0DF3),
    (0x0E31, 0x0E31),
    (0x0E34, 0x0E3A),
    (0x0E3F, 0x0E3F),
    (0x0E47, 0x0E4E),
    (0x0EB1, 0x0EB1),
    (0x0EB4, 0x0EBC),
    (0x0EC8, 0x0ECD),
    (0x0F01, 0x0F03),
    (0x0F13, 0x0F13),
    (0x0F15, 0x0F1F),
    (0x0F34, 0x0F39),
    (0x0F3E, 0x0F3F),
    (0x0F71, 0x0F84),
    (0x0F86, 0x0F87),
    (0x0F8D, 0x0F97),
    (0x0F99, 0x0FBC),
    (0x0FBE, 0x0FCC),
    (0x0FCE, 0x0FCF),
    (0x0FD5, 0x0FD8),
    (0x102B, 0x103E),
    (0x1056, 0x1059),
    (0x105E, 0x1060),
    (0x1062, 0x1064),
    (0x1067, 0x106D),
    (0x1071, 0x1074),
    (0x1082, 0x108D),
    (0x108F, 0x108F),
    (0x109A, 0x109F),
    (0x135D, 0x135F),
    (0x1390, 0x1399),
    (0x166D, 0x166D),
    (0x1712, 0x1714),
    (0x1732, 0x1734),
    (0x1752, 0x1753),
    (0x1772, 0x1773),
    (0x17B4, 0x17D3),
    (0x17DB, 0x17DB),
    (0x17DD, 0x17DD),
    (0x180B, 0x180D),
    (0x1885, 0x1886),
    (0x18A9, 0x18A9),
    (0x1920, 0x192B),
    (0x1930, 0x193B),
    (0x1940, 0x1940),
    (0x19DE, 0x19FF),
    (0x1A17, 0x1A1B),
    (0x1A55, 0x1A5E),
    (0x1A60, 0x1A7C),
    (0x1A7F, 0x1A7F),
    (0x1AB0, 0x1AC0),
    (0x1B00, 0x1B04),
    (0x1B34, 0x1B44),
    (0x1B61, 0x1B7C),
    (0x1B80, 0x1B82),
    (0x1BA1, 0x1BAD),
    (0x1BE6, 0x1BF3),
    (0x1C24, 0x1C37),
    (0x1CD0, 0x1CD2),
    (0x1CD4, 0x1CE8),
    (0x1CED, 0x1CED),
    (0x1CF4, 0x1CF4),
    (0x1CF7, 0x1CF9),
    (0x1DC0, 0x1DF9),
    (0x1DFB, 0x1DFF),
    (0x1FBD, 0x1FBD),
    (0x1FBF, 0x1FC1),
    (0x1FCD, 0x1FCF),
    (0x1FDD, 0x1FDF),
    (0x1FED, 0x1FEF),
    (0x1FFD, 0x1FFE),
    (0x2044, 0x2044),
    (0x2052, 0x2052),
    (0x207A, 0x207C),
    (0x208A, 0x208C),
    (0x20A0, 0x20BF),
    (0x20D0, 0x20F0),
    (0x2100, 0x2101),
    (0x2103, 0x2106),
    (0x2108, 0x2109),
    (0x2114, 0x2114),
    (0x2116, 0x2118),
    (0x211E, 0x2123),
    (0x2125, 0x2125),
    (0x2127, 0x2127),
    (0x2129, 0x2129),
    (0x212E, 0x212E),
    (0x213A, 0x213B),
    (0x2140, 0x2144),
    (0x214A, 0x214D),
    (0x214F, 0x214F),
    (0x218A, 0x218B),
    (0x2190, 0x2307),
    (0x230C, 0x2328),
    (0x232B, 0x2426),
    (0x2440, 0x244A),
    (0x249C, 0x24E9),
    (0x2500, 0x2767),
    (0x2794, 0x27C4),
    (0x27C7, 0x27E5),
    (0x27F0, 0x2982),
    (0x2999, 0x29D7),
    (0x29DC, 0x29FB),
    (0x29FE, 0x2B73),
    (0x2B76, 0x2B95),
    (0x2B97, 0x2BFF),
    (0x2CE5, 0x2CEA),
    (0x2CEF, 0x2CF1),
    (0x2D7F, 0x2D7F),
    (0x2DE0, 0x2DFF),
    (0x2E50, 0x2E51),
    (0x2E80, 0x2E99),
    (0x2E9B, 0x2EF3),
    (0x2F00, 0x2FD5),
    (0x2FF0, 0x2FFB),
    (0x3004, 0x3004),
    (0x3012, 0x3013),
    (0x3020, 0x3020),
    (0x302A, 0x302F),
    (0x3036, 0x3037),
    (0x303E, 0x303F),
    (0x3099, 0x309C),
    (0x3190, 0x3191),
    (0x3196, 0x319F),
    (0x31C0, 0x31E3),
    (0x3200, 0x321E),
    (0x322A, 0x3247),
    (0x3250, 0x3250),
    (0x3260, 0x327F),
    (0x328A, 0x32B0),
    (0x32C0, 0x33FF),
    (0x4DC0, 0x4DFF),
    (0xA490, 0xA4C6),
    (0xA66F, 0xA672),
    (0xA674, 0xA67D),
    (0xA69E, 0xA69F),
    (0xA6F0, 0xA6F1),
    (0xA700, 0xA716),
    (0xA720, 0xA721),
    (0xA789, 0xA78A),
    (0xA802, 0xA802),
    (0xA806, 0xA806),
    (0xA80B, 0xA80B),
    (0xA823, 0xA82C),
    (0xA836, 0xA839),
    (0xA880, 0xA881),
    (0xA8B4, 0xA8C5),
    (0xA8E0, 0xA8F1),
    (0xA8FF, 0xA8FF),
    (0xA926, 0xA92D),
    (0xA947, 0xA953),
    (0xA980, 0xA983),
    (0xA9B3, 0xA9C0),
    (0xA9E5, 0xA9E5),
    (0xAA29, 0xAA36),
    (0xAA43, 0xAA43),
    (0xAA4C, 0xAA4D),
    (0xAA77, 0xAA79),
    (0xAA7B, 0xAA7D),
    (0xAAB0, 0xAAB0),
    (0xAAB2, 0xAAB4),
    (0xAAB7, 0xAAB8),
    (0xAABE, 0xAABF),
    (0xAAC1, 0xAAC1),
    (0xAAEB, 0xAAEF),
    (0xAAF5, 0xAAF6),
    (0xAB5B, 0xAB5B),
    (0xAB6A, 0xAB6B),
    (0xABE3, 0xABEA),
    (0xABEC, 0xABED),
    (0xFB1E, 0xFB1E),
    (0xFB29, 0xFB29),
    (0xFBB2, 0xFBC1),
    (0xFDFC, 0xFDFD),
    (0xFE00, 0xFE0F),
    (0xFE20, 0xFE2F),
    (0xFE62, 0xFE62),
    (0xFE64, 0xFE66),
    (0xFE69, 0xFE69),
    (0xFF04, 0xFF04),
    (0xFF0B, 0xFF0B),
    (0xFF1C, 0xFF1E),
    (0xFF3E, 0xFF3E),
    (0xFF40, 0xFF40),
    (0xFF5C, 0xFF5C),
    (0xFF5E, 0xFF5E),
    (0xFFE0, 0xFFE6),
    (0xFFE8, 0xFFEE),
    (0xFFFC, 0xFFFD),
    (0x10137, 0x1013F),
    (0x10179, 0x10189),
    (0x1018C, 0x1018E),
    (0x10190, 0x1019C),
    (0x101A0, 0x101A0),
    (0x101D0, 0x101FD),
    (0x102E0, 0x102E0),
    (0x10376, 0x1037A),
    (0x10877, 0x10878),
    (0x10A01, 0x10A03),
    (0x10A05, 0x10A06),
    (0x10A0C, 0x10A0F),
    (0x10A38, 0x10A3A),
    (0x10A3F, 0x10A3F),
    (0x10AC8, 0x10AC8),
    (0x10AE5, 0x10AE6),
    (0x10D24, 0x10D27),
    (0x10EAB, 0x10EAC),
    (0x10F46, 0x10F50),
    (0x11000, 0x11002),
    (0x11038, 0x11046),
    (0x1107F, 0x11082),
    (0x110B0, 0x110BA),
    (0x11100, 0x11102),
    (0x11127, 0x11134),
    (0x11145, 0x11146),
    (0x11173, 0x11173),
    (0x11180, 0x11182),
    (0x111B3, 0x111C0),
    (0x111C9, 0x111CC),
    (0x111CE, 0x111CF),
    (0x1122C, 0x11237),
    (0x1123E, 0x1123E),
    (0x112DF, 0x112EA),
    (0x11300, 0x11303),
    (0x1133B, 0x1133C),
    (0x1133E, 0x11344),
    (0x11347, 0x11348),
    (0x1134B, 0x1134D),
    (0x11357, 0x11357),
    (0x11362, 0x11363),
    (0x11366, 0x1136C),
    (0x11370, 0x11374),
    (0x11435, 0x11446),
    (0x1145E, 0x1145E),
    (0x114B0, 0x114C3),
    (0x115AF, 0x115B5),
    (0x115B8, 0x115C0),
    (0x115DC, 0x115DD),
    (0x11630, 0x11640),
    (0x116AB, 0x116B7),
    (0x1171D, 0x1172B),
    (0x1173F, 0x1173F),
    (0x1182C, 0x1183A),
    (0x11930, 0x11935),
    (0x11937, 0x11938),
    (0x1193B, 0x1193E),
    (0x11940, 0x11940),
    (0x11942, 0x11943),
    (0x119D1, 0x119D7),
    (0x119DA, 0x119E0),
    (0x119E4, 0x119E4),
    (0x11A01, 0x11A0A),
    (0x11A33, 0x11A39),
    (0x11A3B, 0x11A3E),
    (0x11A47, 0x11A47),
    (0x11A51, 0x11A5B),
    (0x11A8A, 0x11A99),
    (0x11C2F, 0x11C36),
    (0x11C38, 0x11C3F),
    (0x11C92, 0x11CA7),
    (0x11CA9, 0x11CB6),
    (0x11D31, 0x11D36),
    (0x11D3A, 0x11D3A),
    (0x11D3C, 0x11D3D),
    (0x11D3F, 0x11D45),
    (0x11D47, 0x11D47),
    (0x11D8A, 0x11D8E),
    (0x11D90, 0x11D91),
    (0x11D93, 0x11D97),
    (0x11EF3, 0x11EF6),
    (0x11FD5, 0x11FF1),
    (0x16AF0, 0x16AF4),
    (0x16B30, 0x16B36),
    (0x16B3C, 0x16B3F),
    (0x16B45, 0x16B45),
    (0x16F4F, 0x16F4F),
    (0x16F51, 0x16F87),
    (0x16F8F, 0x16F92),
    (0x16FE4, 0x16FE4),
    (0x16FF0, 0x16FF1),
    (0x1BC9C, 0x1BC9E),
    (0x1D000, 0x1D0F5),
    (0x1D100, 0x1D126),
    (0x1D129, 0x1D172),
    (0x1D17B, 0x1D1E8),
    (0x1D200, 0x1D245),
    (0x1D300, 0x1D356),
    (0x1D6C1, 0x1D6C1),
    (0x1D6DB, 0x1D6DB),
    (0x1D6FB, 0x1D6FB),
    (0x1D715, 0x1D715),
    (0x1D735, 0x1D735),
    (0x1D74F, 0x1D74F),
    (0x1D76F, 0x1D76F),
    (0x1D789, 0x1D789),
    (0x1D7A9, 0x1D7A9),
    (0x1D7C3, 0x1D7C3),
    (0x1D800, 0x1DA86),
    (0x1DA9B, 0x1DA9F),
    (0x1DAA1, 0x1DAAF),
    (0x1E000, 0x1E006),
    (0x1E008, 0x1E018),
    (0x1E01B, 0x1E021),
    (0x1E023, 0x1E024),
    (0x1E026, 0x1E02A),
    (0x1E130, 0x1E136),
    (0x1E14F, 0x1E14F),
    (0x1E2EC, 0x1E2EF),
    (0x1E2FF, 0x1E2FF),
    (0x1E8D0, 0x1E8D6),
    (0x1E944, 0x1E94A),
    (0x1ECAC, 0x1ECAC),
    (0x1ECB0, 0x1ECB0),
    (0x1ED2E, 0x1ED2E),
    (0x1EEF0, 0x1EEF1),
    (0x1F000, 0x1F02B),
    (0x1F030, 0x1F093),
    (0x1F0A0, 0x1F0AE),
    (0x1F0B1, 0x1F0BF),
    (0x1F0C1, 0x1F0CF),
    (0x1F0D1, 0x1F0F5),
    (0x1F10D, 0x1F1AD),
    (0x1F1E6, 0x1F202),
    (0x1F210, 0x1F23B),
    (0x1F240, 0x1F248),
    (0x1F250, 0x1F251),
    (0x1F260, 0x1F265),
    (0x1F300, 0x1F6D7),
    (0x1F6E0, 0x1F6EC),
    (0x1F6F0, 0x1F6FC),
    (0x1F700, 0x1F773),
    (0x1F780, 0x1F7D8),
    (0x1F7E0, 0x1F7EB),
    (0x1F800, 0x1F80B),
    (0x1F810, 0x1F847),
    (0x1F850, 0x1F859),
    (0x1F860, 0x1F887),
    (0x1F890, 0x1F8AD),
    (0x1F8B0, 0x1F8B1),
    (0x1F900, 0x1F978),
    (0x1F97A, 0x1F9CB),
    (0x1F9CD, 0x1FA53),
    (0x1FA60, 0x1FA6D),
    (0x1FA70, 0x1FA74),
    (0x1FA78, 0x1FA7A),
    (0x1FA80, 0x1FA86),
    (0x1FA90, 0x1FAA8),
    (0x1FAB0, 0x1FAB6),
    (0x1FAC0, 0x1FAC2),
    (0x1FAD0, 0x1FAD6),
    (0x1FB00, 0x1FB92),
    (0x1FB94, 0x1FBCA),
    (0xE0100, 0xE01EF),
];

/// Zero-allocation Lucene `CharTokenizer` scanner emitting contiguous token-char chunks of up to
/// `max_token_length` UTF-16 code units without splitting UTF-16 surrogate pairs.
#[inline]
fn scan_char_token<'a, FA, FU>(
    input: &'a str,
    cursor: &mut TokenizerCursor,
    max_token_length: usize,
    is_ascii_token: FA,
    is_unicode_token: FU,
) -> Option<TokenRef<'a>>
where
    FA: Fn(u8) -> bool,
    FU: Fn(char) -> bool,
{
    if cursor.is_ascii {
        let bytes = input.as_bytes();
        let len = bytes.len();
        let mut pos = cursor.byte_pos;
        while pos < len && !is_ascii_token(bytes[pos]) {
            pos += 1;
        }
        if pos >= len {
            cursor.byte_pos = len;
            cursor.utf16_byte_pos = len;
            cursor.utf16_pos = u32::try_from(len).unwrap_or(u32::MAX);
            return None;
        }
        let start = pos;
        let limit = len.min(start.saturating_add(max_token_length));
        while pos < limit && is_ascii_token(bytes[pos]) {
            pos += 1;
        }
        let start_utf16 = u32::try_from(start).unwrap_or(u32::MAX);
        let end_utf16 = u32::try_from(pos).unwrap_or(u32::MAX);
        cursor.byte_pos = pos;
        cursor.utf16_byte_pos = pos;
        cursor.utf16_pos = end_utf16;
        return Some(TokenRef {
            text: &input[start..pos],
            start_utf16,
            end_utf16,
            pos_inc: 1,
            pos_len: 1,
            kind: TokenKind::Word,
        });
    }

    let len = input.len();
    let mut pos = cursor.byte_pos;
    let mut cur_utf16 = if cursor.utf16_byte_pos == pos {
        cursor.utf16_pos
    } else {
        cursor.advance_utf16(input, pos)
    };

    // Skip non-token characters.
    let mut chars = input[pos..].chars();
    let mut start_byte = None;
    let mut start_utf16 = cur_utf16;
    let mut chunk_utf16 = 0usize;

    for ch in &mut chars {
        if is_unicode_token(ch) {
            let ch_utf16 = ch.len_utf16();
            start_byte = Some(pos);
            start_utf16 = cur_utf16;
            pos += ch.len_utf8();
            cur_utf16 = cur_utf16.saturating_add(u32::try_from(ch_utf16).unwrap_or(1));
            chunk_utf16 = ch_utf16;
            break;
        }
        pos += ch.len_utf8();
        cur_utf16 = cur_utf16.saturating_add(u32::try_from(ch.len_utf16()).unwrap_or(1));
    }

    let Some(start) = start_byte else {
        cursor.byte_pos = len;
        cursor.utf16_byte_pos = len;
        cursor.utf16_pos = cur_utf16;
        return None;
    };

    // Consume up to `max_token_length` UTF-16 code units without splitting surrogate pairs.
    if chunk_utf16 < max_token_length {
        for ch in chars {
            if !is_unicode_token(ch) {
                break;
            }
            let ch_utf16 = ch.len_utf16();
            if chunk_utf16 + ch_utf16 > max_token_length {
                break;
            }
            pos += ch.len_utf8();
            cur_utf16 = cur_utf16.saturating_add(u32::try_from(ch_utf16).unwrap_or(1));
            chunk_utf16 += ch_utf16;
            if chunk_utf16 >= max_token_length {
                break;
            }
        }
    }

    cursor.byte_pos = pos;
    cursor.utf16_byte_pos = pos;
    cursor.utf16_pos = cur_utf16;
    Some(TokenRef {
        text: &input[start..pos],
        start_utf16,
        end_utf16: cur_utf16,
        pos_inc: 1,
        pos_len: 1,
        kind: TokenKind::Word,
    })
}

/// Lucene 10.6.0 / OpenSearch 3.10.1 `WhitespaceTokenizer`.
///
/// Splits text on Java `Character.isWhitespace(cp)` boundaries (excluding `\u{00A0}`, `\u{2007}`,
/// `\u{202F}`, and `\u{0085}`) and chunks tokens exceeding `max_token_length` UTF-16 code units
/// without splitting surrogate pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WhitespaceTokenizer {
    max_token_length: usize,
}

impl Default for WhitespaceTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl WhitespaceTokenizer {
    /// Creates a `WhitespaceTokenizer` with [`DEFAULT_MAX_TOKEN_LENGTH`] (`255` UTF-16 units).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_token_length: DEFAULT_MAX_TOKEN_LENGTH,
        }
    }

    /// Creates a `WhitespaceTokenizer` with a validated `max_token_length`.
    ///
    /// Returns [`QuorixError::IllegalArgument`] when `max_token_length` is `0` or exceeds
    /// [`MAX_TOKEN_LENGTH_LIMIT`].
    pub fn try_with_max_token_length(max_token_length: usize) -> QuorixResult<Self> {
        Ok(Self {
            max_token_length: validate_max_token_length(max_token_length)?,
        })
    }

    /// Creates a `WhitespaceTokenizer` with a custom `max_token_length`.
    ///
    /// # Panics
    ///
    /// Panics if `max_token_length` is `0` or exceeds [`MAX_TOKEN_LENGTH_LIMIT`].
    #[must_use]
    pub const fn with_max_token_length(max_token_length: usize) -> Self {
        assert!(
            max_token_length >= 1,
            "max_token_length must be greater than zero"
        );
        assert!(
            max_token_length <= MAX_TOKEN_LENGTH_LIMIT,
            "max_token_length must not exceed MAX_TOKEN_LENGTH_LIMIT"
        );
        Self { max_token_length }
    }

    /// Returns the configured maximum token length in UTF-16 code units.
    #[must_use]
    pub const fn max_token_length(&self) -> usize {
        self.max_token_length
    }

    /// Updates `max_token_length` after validating `1..=MAX_TOKEN_LENGTH_LIMIT`.
    pub fn set_max_token_length(&mut self, max_token_length: usize) -> QuorixResult<()> {
        self.max_token_length = validate_max_token_length(max_token_length)?;
        Ok(())
    }

    /// Creates a standalone reusable [`TokenizerStream`] over `input`.
    #[must_use]
    pub fn stream<'t, 'i>(&'t self, input: &'i str) -> TokenizerStream<'t, 'i, Self> {
        TokenizerStream::new(self, input)
    }
}

impl Tokenizer for WhitespaceTokenizer {
    #[inline]
    fn next_token<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>> {
        scan_char_token(
            input,
            cursor,
            self.max_token_length,
            |b| !is_lucene_ascii_whitespace(b),
            |ch| !is_lucene_whitespace(ch),
        )
    }
}

/// Lucene 10.6.0 / OpenSearch 3.10.1 `KeywordTokenizer`.
///
/// Emits the entire non-empty input as a single [`TokenKind::Word`] (`"word"`) token spanning
/// `[0, utf8_to_utf16_len(input))`. Empty input emits zero tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeywordTokenizer {
    buffer_size: usize,
}

impl Default for KeywordTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl KeywordTokenizer {
    /// Creates a `KeywordTokenizer` with [`DEFAULT_KEYWORD_BUFFER_SIZE`] (`256`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buffer_size: DEFAULT_KEYWORD_BUFFER_SIZE,
        }
    }

    /// Creates a `KeywordTokenizer` with a validated `buffer_size` (`>= 1`).
    pub fn try_with_buffer_size(buffer_size: usize) -> QuorixResult<Self> {
        Ok(Self {
            buffer_size: validate_buffer_size(buffer_size)?,
        })
    }

    /// Creates a `KeywordTokenizer` with a custom `buffer_size`.
    ///
    /// # Panics
    ///
    /// Panics if `buffer_size` is `0`.
    #[must_use]
    pub const fn with_buffer_size(buffer_size: usize) -> Self {
        assert!(buffer_size >= 1, "buffer_size must be greater than zero");
        Self { buffer_size }
    }

    /// Returns the configured buffer size hint.
    #[must_use]
    pub const fn buffer_size(&self) -> usize {
        self.buffer_size
    }

    /// Updates `buffer_size` after validating `buffer_size >= 1`.
    pub fn set_buffer_size(&mut self, buffer_size: usize) -> QuorixResult<()> {
        self.buffer_size = validate_buffer_size(buffer_size)?;
        Ok(())
    }

    /// Creates a standalone reusable [`TokenizerStream`] over `input`.
    #[must_use]
    pub fn stream<'t, 'i>(&'t self, input: &'i str) -> TokenizerStream<'t, 'i, Self> {
        TokenizerStream::new(self, input)
    }
}

impl Tokenizer for KeywordTokenizer {
    #[inline]
    fn next_token<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>> {
        if cursor.state != 0 {
            return None;
        }
        let end_utf16 = if cursor.is_ascii {
            u32::try_from(input.len()).unwrap_or(u32::MAX)
        } else {
            utf8_to_utf16_len(input)
        };
        cursor.byte_pos = input.len();
        cursor.utf16_byte_pos = input.len();
        cursor.utf16_pos = end_utf16;
        cursor.state = 1;
        Some(TokenRef {
            text: input,
            start_utf16: 0,
            end_utf16,
            pos_inc: 1,
            pos_len: 1,
            kind: TokenKind::Word,
        })
    }
}

/// Lucene 10.6.0 / OpenSearch 3.10.1 `LetterTokenizer`.
///
/// Splits text at non-letter code points (matching Java `Character.isLetter`) and chunks tokens
/// exceeding `max_token_length` UTF-16 code units without splitting surrogate pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LetterTokenizer {
    max_token_length: usize,
}

impl Default for LetterTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl LetterTokenizer {
    /// Creates a `LetterTokenizer` with [`DEFAULT_MAX_TOKEN_LENGTH`] (`255` UTF-16 units).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_token_length: DEFAULT_MAX_TOKEN_LENGTH,
        }
    }

    /// Creates a `LetterTokenizer` with a validated `max_token_length`.
    pub fn try_with_max_token_length(max_token_length: usize) -> QuorixResult<Self> {
        Ok(Self {
            max_token_length: validate_max_token_length(max_token_length)?,
        })
    }

    /// Creates a `LetterTokenizer` with a custom `max_token_length`.
    ///
    /// # Panics
    ///
    /// Panics if `max_token_length` is `0` or exceeds [`MAX_TOKEN_LENGTH_LIMIT`].
    #[must_use]
    pub const fn with_max_token_length(max_token_length: usize) -> Self {
        assert!(
            max_token_length >= 1,
            "max_token_length must be greater than zero"
        );
        assert!(
            max_token_length <= MAX_TOKEN_LENGTH_LIMIT,
            "max_token_length must not exceed MAX_TOKEN_LENGTH_LIMIT"
        );
        Self { max_token_length }
    }

    /// Returns the configured maximum token length in UTF-16 code units.
    #[must_use]
    pub const fn max_token_length(&self) -> usize {
        self.max_token_length
    }

    /// Updates `max_token_length` after validating `1..=MAX_TOKEN_LENGTH_LIMIT`.
    pub fn set_max_token_length(&mut self, max_token_length: usize) -> QuorixResult<()> {
        self.max_token_length = validate_max_token_length(max_token_length)?;
        Ok(())
    }

    /// Creates a standalone reusable [`TokenizerStream`] over `input`.
    #[must_use]
    pub fn stream<'t, 'i>(&'t self, input: &'i str) -> TokenizerStream<'t, 'i, Self> {
        TokenizerStream::new(self, input)
    }
}

impl Tokenizer for LetterTokenizer {
    #[inline]
    fn next_token<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>> {
        scan_char_token(
            input,
            cursor,
            self.max_token_length,
            |b| b.is_ascii_alphabetic(),
            is_lucene_letter,
        )
    }
}

/// Lucene 10.6.0 / OpenSearch 3.10.1 `LowerCaseTokenizer` helper combining [`LetterTokenizer`]
/// with lowercasing into a reusable scratch buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LowerCaseTokenizer {
    letter: LetterTokenizer,
}

impl Default for LowerCaseTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl LowerCaseTokenizer {
    /// Creates a `LowerCaseTokenizer` with [`DEFAULT_MAX_TOKEN_LENGTH`] (`255` UTF-16 units).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            letter: LetterTokenizer::new(),
        }
    }

    /// Creates a `LowerCaseTokenizer` with a validated `max_token_length`.
    pub fn try_with_max_token_length(max_token_length: usize) -> QuorixResult<Self> {
        Ok(Self {
            letter: LetterTokenizer::try_with_max_token_length(max_token_length)?,
        })
    }

    /// Creates a `LowerCaseTokenizer` with a custom `max_token_length`.
    ///
    /// # Panics
    ///
    /// Panics if `max_token_length` is `0` or exceeds [`MAX_TOKEN_LENGTH_LIMIT`].
    #[must_use]
    pub const fn with_max_token_length(max_token_length: usize) -> Self {
        Self {
            letter: LetterTokenizer::with_max_token_length(max_token_length),
        }
    }

    /// Returns the configured maximum token length in UTF-16 code units.
    #[must_use]
    pub const fn max_token_length(&self) -> usize {
        self.letter.max_token_length()
    }

    /// Updates `max_token_length` after validating `1..=MAX_TOKEN_LENGTH_LIMIT`.
    pub fn set_max_token_length(&mut self, max_token_length: usize) -> QuorixResult<()> {
        self.letter.set_max_token_length(max_token_length)
    }

    /// Returns the underlying [`LetterTokenizer`].
    #[must_use]
    pub const fn as_letter_tokenizer(&self) -> LetterTokenizer {
        self.letter
    }

    /// Creates a reusable [`LowerCaseTokenStream`] over `input`.
    #[must_use]
    pub fn stream<'t, 'i>(&'t self, input: &'i str) -> LowerCaseTokenStream<'t, 'i> {
        LowerCaseTokenStream::new(self, input)
    }
}

/// Reusable streaming adapter for [`LowerCaseTokenizer`] that lowercases tokens into an internal
/// scratch buffer (borrowing already-lowercase ASCII tokens directly from `input`).
#[derive(Debug, Clone)]
pub struct LowerCaseTokenStream<'t, 'i> {
    tokenizer: &'t LowerCaseTokenizer,
    input: &'i str,
    cursor: TokenizerCursor,
    scratch: String,
}

impl<'t, 'i> LowerCaseTokenStream<'t, 'i> {
    /// Creates a new stream positioned at the start of `input`.
    #[must_use]
    pub fn new(tokenizer: &'t LowerCaseTokenizer, input: &'i str) -> Self {
        let mut cursor = TokenizerCursor::new();
        tokenizer.letter.reset_cursor(input, &mut cursor);
        Self {
            tokenizer,
            input,
            cursor,
            scratch: String::new(),
        }
    }
}

impl TokenStream for LowerCaseTokenStream<'_, '_> {
    fn next_token<'a>(&'a mut self) -> Option<TokenRef<'a>> {
        let tok = self
            .tokenizer
            .letter
            .next_token(self.input, &mut self.cursor)?;
        if tok.text.is_ascii() {
            if !tok.text.bytes().any(|b| b.is_ascii_uppercase()) {
                return Some(tok);
            }
            self.scratch.clear();
            for b in tok.text.bytes() {
                self.scratch.push(char::from(b.to_ascii_lowercase()));
            }
        } else {
            self.scratch.clear();
            for ch in tok.text.chars() {
                for lower in ch.to_lowercase() {
                    self.scratch.push(lower);
                }
            }
        }
        Some(TokenRef {
            text: self.scratch.as_str(),
            start_utf16: tok.start_utf16,
            end_utf16: tok.end_utf16,
            pos_inc: tok.pos_inc,
            pos_len: tok.pos_len,
            kind: tok.kind,
        })
    }
}

impl<'i> ResettableTokenStream<'i> for LowerCaseTokenStream<'_, 'i> {
    fn reset(&mut self, input: &'i str) {
        self.input = input;
        self.tokenizer.letter.reset_cursor(input, &mut self.cursor);
        self.scratch.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lucene_whitespace_matches_java_semantics() {
        for b in *b"\t\n\x0B\x0C\r \x1C\x1D\x1E\x1F" {
            assert!(
                is_lucene_ascii_whitespace(b),
                "expected ASCII 0x{b:02X} to be whitespace"
            );
            assert!(is_lucene_whitespace(char::from(b)));
        }

        for ch in [
            '\u{1680}', '\u{2000}', '\u{2001}', '\u{2002}', '\u{2003}', '\u{2004}', '\u{2005}',
            '\u{2006}', '\u{2008}', '\u{2009}', '\u{200A}', '\u{2028}', '\u{2029}', '\u{205F}',
            '\u{3000}',
        ] {
            assert!(
                is_lucene_whitespace(ch),
                "expected U+{:04X} to be whitespace",
                ch as u32
            );
        }

        // Java Character.isWhitespace explicitly excludes NBSP, figure space, narrow NBSP, and NEL.
        for ch in [
            '\u{0085}', '\u{00A0}', '\u{2007}', '\u{202F}', 'a', '0', '_',
        ] {
            assert!(
                !is_lucene_whitespace(ch),
                "expected U+{:04X} NOT to be whitespace",
                ch as u32
            );
        }
    }

    #[test]
    fn lucene_letter_excludes_numbers_marks_and_symbols() {
        for ch in ['a', 'Z', 'é', 'İ', 'ı', 'ş', '東', 'あ', 'ア', '한', 'Ω'] {
            assert!(is_lucene_letter(ch), "expected {ch:?} to be a letter");
        }
        for ch in [
            '0',
            '9',
            ' ',
            '-',
            '_',
            '.',
            '!',
            '🚀',
            '\u{2160}',  // Ⅰ (Nl Roman numeral)
            '\u{3007}',  // 〇 (Nl ideographic zero)
            '\u{0301}',  // combining acute accent (Mn)
            '\u{0345}',  // combining Greek ypogegrammeni (Mn, Other_Alphabetic)
            '\u{0903}',  // Devanagari sign visarga (Mc, Other_Alphabetic)
            '\u{24B6}',  // circled Latin capital A (So, Other_Alphabetic)
            '\u{1F130}', // squared Latin capital A (So, Other_Alphabetic)
            '\u{00A0}',
        ] {
            assert!(!is_lucene_letter(ch), "expected {ch:?} NOT to be a letter");
        }
    }

    #[test]
    fn whitespace_tokenizer_nbsp_separators_and_chunking() {
        let tok = WhitespaceTokenizer::new();
        assert_eq!(tok.max_token_length(), DEFAULT_MAX_TOKEN_LENGTH);

        let input = "a\u{00A0}b\u{2007}c\u{202F}d\u{0085}e\x1Cf\x1Dg\x1Eh\x1Fi\u{2003}j";
        let tokens = tok.stream(input).collect_owned();
        assert_eq!(tokens.len(), 6);
        assert_eq!(tokens[0].text, "a\u{00A0}b\u{2007}c\u{202F}d\u{0085}e");
        assert_eq!((tokens[0].start_utf16, tokens[0].end_utf16), (0, 9));
        assert_eq!(tokens[1].text, "f");
        assert_eq!((tokens[1].start_utf16, tokens[1].end_utf16), (10, 11));
        assert_eq!(tokens[5].text, "j");
        assert_eq!((tokens[5].start_utf16, tokens[5].end_utf16), (18, 19));
        assert!(
            tokens
                .iter()
                .all(|t| t.kind == TokenKind::Word && t.pos_inc == 1 && t.pos_len == 1)
        );

        // Chunking at max_token_length without dropping oversized tokens (ASCII).
        let chunker = WhitespaceTokenizer::with_max_token_length(4);
        let chunks = chunker.stream("abcdefghij kl").collect_owned();
        let pairs: Vec<(&str, u32, u32)> = chunks
            .iter()
            .map(|t| (t.text.as_str(), t.start_utf16, t.end_utf16))
            .collect();
        assert_eq!(
            pairs,
            vec![
                ("abcd", 0, 4),
                ("efgh", 4, 8),
                ("ij", 8, 10),
                ("kl", 11, 13),
            ]
        );

        // Surrogate pairs are never split across chunk boundaries.
        let emoji_chunker = WhitespaceTokenizer::with_max_token_length(3);
        let emoji_tokens = emoji_chunker.stream("a🚀b🚀").collect_owned();
        let emoji_pairs: Vec<(&str, u32, u32)> = emoji_tokens
            .iter()
            .map(|t| (t.text.as_str(), t.start_utf16, t.end_utf16))
            .collect();
        assert_eq!(emoji_pairs, vec![("a🚀", 0, 3), ("b🚀", 3, 6)]);

        // max_token_length = 2 with back-to-back astral chars emits 1 char per chunk.
        let two_chunker = WhitespaceTokenizer::with_max_token_length(2);
        let pair_tokens = two_chunker.stream("🚀🚀").collect_owned();
        assert_eq!(pair_tokens.len(), 2);
        assert_eq!(pair_tokens[0].text, "🚀");
        assert_eq!(
            (pair_tokens[0].start_utf16, pair_tokens[0].end_utf16),
            (0, 2)
        );
        assert_eq!(pair_tokens[1].text, "🚀");
        assert_eq!(
            (pair_tokens[1].start_utf16, pair_tokens[1].end_utf16),
            (2, 4)
        );

        // max_token_length = 1 with astral char (2 UTF-16 units) emits the whole char safely.
        let one_chunker = WhitespaceTokenizer::with_max_token_length(1);
        let one_tokens = one_chunker.stream("🚀a").collect_owned();
        assert_eq!(one_tokens.len(), 2);
        assert_eq!(one_tokens[0].text, "🚀");
        assert_eq!((one_tokens[0].start_utf16, one_tokens[0].end_utf16), (0, 2));
        assert_eq!(one_tokens[1].text, "a");
        assert_eq!((one_tokens[1].start_utf16, one_tokens[1].end_utf16), (2, 3));

        // Rewound cursor path works cleanly.
        let mut cursor = TokenizerCursor::new();
        tok.reset_cursor("🚀 ok", &mut cursor);
        cursor.byte_pos = "🚀 ".len();
        cursor.utf16_byte_pos = 0;
        cursor.utf16_pos = 0;
        let resumed = tok.next_token("🚀 ok", &mut cursor).unwrap();
        assert_eq!(resumed.text, "ok");
        assert_eq!((resumed.start_utf16, resumed.end_utf16), (3, 5));
    }

    #[test]
    fn keyword_tokenizer_empty_whitespace_oversized_and_emoji() {
        let tok = KeywordTokenizer::new();
        assert_eq!(tok.buffer_size(), DEFAULT_KEYWORD_BUFFER_SIZE);
        let empty = tok.stream("").collect_owned();
        assert_eq!(empty.len(), 1);
        assert_eq!(empty[0].text, "");
        assert_eq!((empty[0].start_utf16, empty[0].end_utf16), (0, 0));
        assert_eq!(empty[0].kind, TokenKind::Word);

        let ws = tok.stream("   ").collect_owned();
        assert_eq!(ws.len(), 1);
        assert_eq!(ws[0].text, "   ");
        assert_eq!((ws[0].start_utf16, ws[0].end_utf16), (0, 3));
        assert_eq!(ws[0].kind, TokenKind::Word);

        let long_input = "x".repeat(600);
        let long_tokens = tok.stream(&long_input).collect_owned();
        assert_eq!(long_tokens.len(), 1);
        assert_eq!(long_tokens[0].text.len(), 600);
        assert_eq!(
            (long_tokens[0].start_utf16, long_tokens[0].end_utf16),
            (0, 600)
        );

        let emoji_input = "hi 🚀!";
        let mut stream = tok.stream(emoji_input);
        let first = stream.next_token().unwrap().to_owned_token();
        assert_eq!(first.text, emoji_input);
        assert_eq!((first.start_utf16, first.end_utf16), (0, 6));
        assert_eq!((first.pos_inc, first.pos_len), (1, 1));
        assert_eq!(first.kind, TokenKind::Word);
        assert!(stream.next_token().is_none());

        stream.reset("");
        let reset_empty = stream.next_token().unwrap().to_owned_token();
        assert_eq!(reset_empty.text, "");
        assert_eq!((reset_empty.start_utf16, reset_empty.end_utf16), (0, 0));
        assert!(stream.next_token().is_none());
        stream.reset("abc");
        let after_reset = stream.next_token().unwrap().to_owned_token();
        assert_eq!(after_reset.text, "abc");
        assert_eq!((after_reset.start_utf16, after_reset.end_utf16), (0, 3));
    }

    #[test]
    fn letter_and_lowercase_tokenizers_unicode_and_reset() {
        let letter = LetterTokenizer::with_max_token_length(5);
        let tokens = letter
            .stream("The 2 QUICK Brown-Foxes Ⅰ café 🚀!")
            .collect_owned();
        let pairs: Vec<(&str, u32, u32)> = tokens
            .iter()
            .map(|t| (t.text.as_str(), t.start_utf16, t.end_utf16))
            .collect();
        assert_eq!(
            pairs,
            vec![
                ("The", 0, 3),
                ("QUICK", 6, 11),
                ("Brown", 12, 17),
                ("Foxes", 18, 23),
                ("café", 26, 30),
            ]
        );

        let lc = LowerCaseTokenizer::new();
        assert_eq!(lc.max_token_length(), DEFAULT_MAX_TOKEN_LENGTH);
        assert_eq!(
            lc.as_letter_tokenizer().max_token_length(),
            DEFAULT_MAX_TOKEN_LENGTH
        );
        let mut stream = lc.stream("HeLLo 123 Café");
        let first = stream.collect_owned();
        let lc_texts: Vec<&str> = first.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(lc_texts, vec!["hello", "café"]);
        assert_eq!((first[1].start_utf16, first[1].end_utf16), (10, 14));

        stream.reset("already lower");
        let second: Vec<String> = stream.collect_owned().into_iter().map(|t| t.text).collect();
        assert_eq!(second, vec!["already", "lower"]);
    }

    #[test]
    fn tokenizer_validation_returns_illegal_argument() {
        let err = WhitespaceTokenizer::try_with_max_token_length(0).unwrap_err();
        assert_eq!(err.error_type(), "illegal_argument_exception");
        assert_eq!(err.status_code(), 400);

        let err =
            WhitespaceTokenizer::try_with_max_token_length(MAX_TOKEN_LENGTH_LIMIT + 1).unwrap_err();
        assert_eq!(err.error_type(), "illegal_argument_exception");

        let mut ws = WhitespaceTokenizer::new();
        assert!(ws.set_max_token_length(16).is_ok());
        assert_eq!(ws.max_token_length(), 16);
        assert!(ws.set_max_token_length(0).is_err());

        let err = KeywordTokenizer::try_with_buffer_size(0).unwrap_err();
        assert_eq!(err.error_type(), "illegal_argument_exception");
        let mut kw = KeywordTokenizer::new();
        assert!(kw.set_buffer_size(512).is_ok());
        assert_eq!(kw.buffer_size(), 512);
        assert!(kw.set_buffer_size(0).is_err());

        assert!(LetterTokenizer::try_with_max_token_length(0).is_err());
        assert!(LowerCaseTokenizer::try_with_max_token_length(0).is_err());
        let mut lc = LowerCaseTokenizer::new();
        assert!(lc.set_max_token_length(32).is_ok());
        assert_eq!(lc.max_token_length(), 32);
        assert!(lc.set_max_token_length(MAX_TOKEN_LENGTH_LIMIT + 1).is_err());
    }
}
