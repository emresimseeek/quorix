//! Static fields and methods of `java.lang.Character` allowed by Painless.

/// Static fields of `java.lang.Character` that represent integer/char values.
#[must_use]
pub fn static_int_field(name: &str) -> Option<i32> {
    match name {
        "BYTES" => Some(2),
        "SIZE" => Some(16),
        "MIN_VALUE" | "MIN_CODE_POINT" => Some(0),
        "MAX_VALUE" => Some(i32::from(u16::MAX)),
        "MIN_RADIX" => Some(2),
        "MAX_RADIX" => Some(36),
        "MIN_HIGH_SURROGATE" | "MIN_SURROGATE" => Some(0xD800),
        "MAX_HIGH_SURROGATE" => Some(0xDBFF),
        "MIN_LOW_SURROGATE" => Some(0xDC00),
        "MAX_LOW_SURROGATE" | "MAX_SURROGATE" => Some(0xDFFF),
        "MIN_SUPPLEMENTARY_CODE_POINT" => Some(0x10000),
        "MAX_CODE_POINT" => Some(0x10_FFFF),
        // Unicode general category byte constants.
        "UNASSIGNED" => Some(0),
        "UPPERCASE_LETTER" => Some(1),
        "LOWERCASE_LETTER" => Some(2),
        "TITLECASE_LETTER" => Some(3),
        "MODIFIER_LETTER" => Some(4),
        "OTHER_LETTER" => Some(5),
        "NON_SPACING_MARK" => Some(6),
        "ENCLOSING_MARK" => Some(7),
        "COMBINING_SPACING_MARK" => Some(8),
        "DECIMAL_DIGIT_NUMBER" => Some(9),
        "LETTER_NUMBER" => Some(10),
        "OTHER_NUMBER" => Some(11),
        "SPACE_SEPARATOR" => Some(12),
        "LINE_SEPARATOR" => Some(13),
        "PARAGRAPH_SEPARATOR" => Some(14),
        "CONTROL" => Some(15),
        "FORMAT" => Some(16),
        "PRIVATE_USE" => Some(18),
        "SURROGATE" => Some(19),
        "DASH_PUNCTUATION" => Some(20),
        "START_PUNCTUATION" => Some(21),
        "END_PUNCTUATION" => Some(22),
        "CONNECTOR_PUNCTUATION" => Some(23),
        "OTHER_PUNCTUATION" => Some(24),
        "MATH_SYMBOL" => Some(25),
        "CURRENCY_SYMBOL" => Some(26),
        "MODIFIER_SYMBOL" => Some(27),
        "OTHER_SYMBOL" => Some(28),
        "INITIAL_QUOTE_PUNCTUATION" => Some(29),
        "FINAL_QUOTE_PUNCTUATION" => Some(30),
        _ => None,
    }
}

/// Evaluates a boolean static method of `java.lang.Character`.
#[must_use]
pub fn bool_method(name: &str, a: i32) -> Option<bool> {
    let ch = char::from_u32(u32::try_from(a).ok()?);
    Some(match name {
        "isBmpCodePoint" => (0..=0xFFFF).contains(&a),
        "isSupplementaryCodePoint" => (0x10000..=0x10_FFFF).contains(&a),
        "isValidCodePoint" => (0..=0x10_FFFF).contains(&a),
        "isDefined" => ch.is_some() && !is_private_or_surrogate(a),
        "isDigit" => ch.is_some_and(|c| c.is_ascii_digit() || (c.is_numeric() && is_decimal_digit(c))),
        "isLetter" | "isAlphabetic" => ch.is_some_and(char::is_alphabetic),
        "isLetterOrDigit" => ch.is_some_and(char::is_alphanumeric),
        "isLowerCase" => ch.is_some_and(char::is_lowercase),
        "isUpperCase" => ch.is_some_and(char::is_uppercase),
        "isTitleCase" => ch.is_some_and(|c| {
            matches!(
                c,
                '\u{01C5}' | '\u{01C8}' | '\u{01CB}' | '\u{01F2}' | '\u{1F88}'..='\u{1F8F}'
                    | '\u{1F98}'..='\u{1F9F}' | '\u{1FA8}'..='\u{1FAF}' | '\u{1FBC}' | '\u{1FCC}' | '\u{1FFC}'
            )
        }),
        "isWhitespace" => ch.is_some_and(|c| {
            matches!(c, '\t' | '\n' | '\x0B' | '\x0C' | '\r' | '\x1C'..='\x1F' | ' ')
                || (c.is_whitespace() && !matches!(c, '\u{00A0}' | '\u{2007}' | '\u{202F}'))
        }),
        "isSpaceChar" => ch.is_some_and(|c| matches!(c, ' ' | '\u{00A0}' | '\u{1680}' | '\u{2000}'..='\u{200A}' | '\u{2028}' | '\u{2029}' | '\u{202F}' | '\u{205F}' | '\u{3000}')),
        "isISOControl" => (0..=0x1F).contains(&a) || (0x7F..=0x9F).contains(&a),
        "isHighSurrogate" => (0xD800..=0xDBFF).contains(&(a & 0xFFFF)),
        "isLowSurrogate" => (0xDC00..=0xDFFF).contains(&(a & 0xFFFF)),
        "isSurrogate" => (0xD800..=0xDFFF).contains(&(a & 0xFFFF)),
        "isJavaIdentifierStart" | "isUnicodeIdentifierStart" => {
            ch.is_some_and(|c| c.is_alphabetic() || (name == "isJavaIdentifierStart" && matches!(c, '_' | '$')))
        }
        "isJavaIdentifierPart" | "isUnicodeIdentifierPart" => {
            ch.is_some_and(|c| c.is_alphanumeric() || c == '_' || (name == "isJavaIdentifierPart" && c == '$'))
        }
        "isIdentifierIgnorable" => matches!(a, 0x00..=0x08 | 0x0E..=0x1B | 0x7F..=0x9F),
        "isIdeographic" => matches!(a, 0x3006 | 0x3007 | 0x3021..=0x3029 | 0x3038..=0x303A | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2A6DF | 0x2A700..=0x2CEAF | 0x2CEB0..=0x2EBEF | 0x30000..=0x3134F),
        _ => return None,
    })
}

/// Evaluates an `int`/`char`-returning single-argument static method of `java.lang.Character`.
#[must_use]
pub fn int_method_1(name: &str, a: i32) -> Option<i32> {
    Some(match name {
        "charCount" => {
            if a >= 0x10000 {
                2
            } else {
                1
            }
        }
        "hashCode" => a & 0xFFFF,
        "reverseBytes" => i32::from((a as u16).swap_bytes()),
        "highSurrogate" => (((a as u32) >> 10) + (0xD800 - (0x10000 >> 10))) as i32 & 0xFFFF,
        "lowSurrogate" => (((a as u32) & 0x3FF) + 0xDC00) as i32 & 0xFFFF,
        "toLowerCase" => {
            let Some(c) = u32::try_from(a).ok().and_then(char::from_u32) else {
                return Some(a);
            };
            let mut lower = c.to_lowercase();
            let first = lower.next().unwrap_or(c);
            if lower.next().is_none() {
                first as i32
            } else {
                a
            }
        }
        "toUpperCase" => {
            let Some(c) = u32::try_from(a).ok().and_then(char::from_u32) else {
                return Some(a);
            };
            let mut upper = c.to_uppercase();
            let first = upper.next().unwrap_or(c);
            if upper.next().is_none() {
                first as i32
            } else {
                a
            }
        }
        "toTitleCase" => {
            // Simple titlecase mapping matches uppercase for most BMP characters.
            let Some(c) = u32::try_from(a).ok().and_then(char::from_u32) else {
                return Some(a);
            };
            match c {
                '\u{01C4}' | '\u{01C5}' | '\u{01C6}' => 0x01C5,
                '\u{01C7}' | '\u{01C8}' | '\u{01C9}' => 0x01C8,
                '\u{01CA}' | '\u{01CB}' | '\u{01CC}' => 0x01CB,
                '\u{01F1}' | '\u{01F2}' | '\u{01F3}' => 0x01F2,
                _ => int_method_1("toUpperCase", a).unwrap_or(a),
            }
        }
        "getNumericValue" => {
            if let Some(c) = u32::try_from(a).ok().and_then(char::from_u32) {
                if let Some(d) = c.to_digit(36) {
                    return Some(d as i32);
                }
                if c.is_numeric() {
                    return Some(-2);
                }
            }
            -1
        }
        _ => return None,
    })
}

/// Evaluates a two-argument static method of `java.lang.Character` returning `int`/`char`.
#[must_use]
pub fn int_method_2(name: &str, a: i32, b: i32) -> Option<i32> {
    Some(match name {
        "compare" => (a & 0xFFFF) - (b & 0xFFFF),
        "digit" => {
            if !(2..=36).contains(&b) {
                return Some(-1);
            }
            let Some(c) = u32::try_from(a).ok().and_then(char::from_u32) else {
                return Some(-1);
            };
            c.to_digit(b as u32).map_or(-1, |d| d as i32)
        }
        "forDigit" => {
            if !(2..=36).contains(&b) || a < 0 || a >= b {
                return Some(0);
            }
            char::from_digit(a as u32, b as u32).map_or(0, |c| c as i32)
        }
        "toCodePoint" => {
            let high = (a & 0xFFFF) as u32;
            let low = (b & 0xFFFF) as u32;
            (((high - 0xD800) << 10) + (low - 0xDC00) + 0x10000) as i32
        }
        _ => return None,
    })
}

/// Converts a UTF-16 `char` code unit to a `String` of length 1.
#[must_use]
pub fn char_to_string(code_unit: i32) -> String {
    let unit = (code_unit & 0xFFFF) as u16;
    String::from_utf16_lossy(&[unit])
}

/// Evaluates `Character.isSurrogatePair(high, low)`.
#[must_use]
pub const fn is_surrogate_pair(high: i32, low: i32) -> bool {
    let h = high & 0xFFFF;
    let l = low & 0xFFFF;
    h >= 0xD800 && h <= 0xDBFF && l >= 0xDC00 && l <= 0xDFFF
}

const fn is_private_or_surrogate(a: i32) -> bool {
    (a >= 0xD800 && a <= 0xDFFF)
        || (a >= 0xE000 && a <= 0xF8FF)
        || (a >= 0xF0000 && a <= 0xFFFFD)
        || (a >= 0x10_0000 && a <= 0x10_FFFD)
}

fn is_decimal_digit(c: char) -> bool {
    matches!(
        c,
        '0'..='9'
            | '\u{0660}'..='\u{0669}'
            | '\u{06F0}'..='\u{06F9}'
            | '\u{0966}'..='\u{096F}'
            | '\u{09E6}'..='\u{09EF}'
            | '\u{0A66}'..='\u{0A6F}'
            | '\u{0AE6}'..='\u{0AEF}'
            | '\u{0B66}'..='\u{0B6F}'
            | '\u{0BE6}'..='\u{0BEF}'
            | '\u{0C66}'..='\u{0C6F}'
            | '\u{0CE6}'..='\u{0CEF}'
            | '\u{0D66}'..='\u{0D6F}'
            | '\u{0E50}'..='\u{0E59}'
            | '\u{0ED0}'..='\u{0ED9}'
            | '\u{0F20}'..='\u{0F29}'
            | '\u{FF10}'..='\u{FF19}'
    )
}
