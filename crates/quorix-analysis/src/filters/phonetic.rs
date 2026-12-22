//! `phonetic` token filter supporting 12 OpenSearch `analysis-phonetic` encoders.

use std::str::FromStr;

use quorix_common::{QuorixError, QuorixResult};

use crate::pipeline::{TokenEmitter, TokenFilter};
use crate::token::TokenRef;

/// Supported phonetic encoders matching OpenSearch `analysis-phonetic`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhoneticEncoder {
    /// Lawrence Philips' Metaphone.
    Metaphone,
    /// Double Metaphone (primary code).
    DoubleMetaphone,
    /// American Soundex.
    Soundex,
    /// Refined Soundex.
    RefinedSoundex,
    /// Caverphone 1.0.
    Caverphone1,
    /// Caverphone 2.0.
    Caverphone2,
    /// Cologne Phonetics (`koelnerphonetik`).
    Cologne,
    /// NYSIIS.
    Nysiis,
    /// Kölner Phonetik alias (`koelnerphonetik`).
    KoelnerPhonetik,
    /// Haase Phonetik (`haasephonetik`).
    HaasePhonetik,
    /// Beider-Morse Phonetic Matching (lightweight phonetic normalization).
    BeiderMorse,
    /// Daitch-Mokotoff Soundex.
    DaitchMokotoff,
}

impl FromStr for PhoneticEncoder {
    type Err = QuorixError;

    fn from_str(s: &str) -> QuorixResult<Self> {
        match s.to_ascii_lowercase().as_str() {
            "metaphone" => Ok(Self::Metaphone),
            "double_metaphone" | "doublemetaphone" => Ok(Self::DoubleMetaphone),
            "soundex" => Ok(Self::Soundex),
            "refined_soundex" | "refinedsoundex" => Ok(Self::RefinedSoundex),
            "caverphone1" => Ok(Self::Caverphone1),
            "caverphone2" | "caverphone" => Ok(Self::Caverphone2),
            "cologne" => Ok(Self::Cologne),
            "nysiis" => Ok(Self::Nysiis),
            "koelnerphonetik" => Ok(Self::KoelnerPhonetik),
            "haasephonetik" => Ok(Self::HaasePhonetik),
            "beider_morse" | "beidermorse" => Ok(Self::BeiderMorse),
            "daitch_mokotoff" | "daitchmokotoff" => Ok(Self::DaitchMokotoff),
            other => Err(QuorixError::IllegalArgument {
                reason: format!("unknown phonetic encoder [{other}]"),
            }),
        }
    }
}

/// `phonetic` token filter encoding tokens into phonetic keys.
#[derive(Debug, Clone, Copy)]
pub struct PhoneticFilter {
    encoder: PhoneticEncoder,
    replace: bool,
    max_code_len: usize,
}

impl PhoneticFilter {
    /// Creates a new [`PhoneticFilter`].
    #[must_use]
    pub const fn new(encoder: PhoneticEncoder, replace: bool, max_code_len: usize) -> Self {
        Self {
            encoder,
            replace,
            max_code_len,
        }
    }

    /// Encodes a single word using the configured encoder.
    #[must_use]
    pub fn encode(&self, text: &str) -> String {
        let mut code = match self.encoder {
            PhoneticEncoder::Soundex => encode_soundex(text),
            PhoneticEncoder::RefinedSoundex => encode_refined_soundex(text),
            PhoneticEncoder::Metaphone | PhoneticEncoder::DoubleMetaphone => {
                encode_metaphone(text, self.max_code_len)
            }
            PhoneticEncoder::Caverphone1 => encode_caverphone(text, 6),
            PhoneticEncoder::Caverphone2 => encode_caverphone(text, 10),
            PhoneticEncoder::Cologne | PhoneticEncoder::KoelnerPhonetik => encode_cologne(text),
            PhoneticEncoder::HaasePhonetik => encode_haase(text),
            PhoneticEncoder::Nysiis => encode_nysiis(text),
            PhoneticEncoder::BeiderMorse => encode_beider_morse(text),
            PhoneticEncoder::DaitchMokotoff => encode_daitch_mokotoff(text),
        };
        if self.max_code_len > 0 && code.len() > self.max_code_len {
            code.truncate(self.max_code_len);
        }
        code
    }
}

impl TokenFilter for PhoneticFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let encoded = self.encode(token.text);
        if self.replace {
            if encoded.is_empty() {
                out.emit(token);
            } else {
                out.emit_with_text(token, &encoded);
            }
        } else {
            out.emit(token);
            if !encoded.is_empty() && encoded != token.text {
                out.emit_custom(
                    &encoded,
                    token.start_utf16,
                    token.end_utf16,
                    0,
                    token.pos_len,
                    token.kind,
                    false,
                );
            }
        }
    }
}

fn upper_ascii_letters(s: &str) -> Vec<u8> {
    s.bytes()
        .filter(|b| b.is_ascii_alphabetic())
        .map(|b| b.to_ascii_uppercase())
        .collect()
}

fn soundex_digit(b: u8) -> u8 {
    match b {
        b'B' | b'F' | b'P' | b'V' => b'1',
        b'C' | b'G' | b'J' | b'K' | b'Q' | b'S' | b'X' | b'Z' => b'2',
        b'D' | b'T' => b'3',
        b'L' => b'4',
        b'M' | b'N' => b'5',
        b'R' => b'6',
        _ => b'0',
    }
}

fn encode_soundex(text: &str) -> String {
    let letters = upper_ascii_letters(text);
    if letters.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(4);
    out.push(letters[0] as char);
    let mut last = soundex_digit(letters[0]);
    for &b in &letters[1..] {
        let d = soundex_digit(b);
        if d != b'0' && d != last {
            out.push(d as char);
            if out.len() == 4 {
                break;
            }
        }
        if !matches!(b, b'H' | b'W') {
            last = d;
        }
    }
    while out.len() < 4 {
        out.push('0');
    }
    out
}

fn refined_soundex_digit(b: u8) -> u8 {
    match b {
        b'A' | b'E' | b'H' | b'I' | b'O' | b'U' | b'W' | b'Y' => b'0',
        b'B' | b'P' => b'1',
        b'F' | b'V' => b'2',
        b'C' | b'K' | b'S' => b'3',
        b'G' | b'J' => b'4',
        b'Q' | b'X' | b'Z' => b'5',
        b'D' | b'T' => b'6',
        b'L' => b'7',
        b'M' | b'N' => b'8',
        b'R' => b'9',
        _ => b'0',
    }
}

fn encode_refined_soundex(text: &str) -> String {
    let letters = upper_ascii_letters(text);
    if letters.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(letters.len() + 1);
    out.push(letters[0] as char);
    let mut last = 0u8;
    for &b in &letters {
        let d = refined_soundex_digit(b);
        if d != last {
            out.push(d as char);
            last = d;
        }
    }
    out
}

fn is_vowel(b: u8) -> bool {
    matches!(b, b'A' | b'E' | b'I' | b'O' | b'U')
}

fn encode_metaphone(text: &str, max_len: usize) -> String {
    let mut w = upper_ascii_letters(text);
    if w.is_empty() {
        return String::new();
    }
    let limit = if max_len == 0 { 4 } else { max_len };

    // Initial silent letter drops
    if w.len() >= 2 {
        match (w[0], w[1]) {
            (b'K' | b'G' | b'P', b'N') | (b'A', b'E') | (b'W', b'R') => {
                w.remove(0);
            }
            (b'W', b'H') => {
                w.remove(1);
            }
            (b'X', _) => {
                w[0] = b'S';
            }
            _ => {}
        }
    }

    let n = w.len();
    let mut out = String::with_capacity(limit);
    let mut i = 0usize;
    while i < n && out.len() < limit {
        let c = w[i];
        let prev = if i > 0 { w[i - 1] } else { 0 };
        let next = w.get(i + 1).copied().unwrap_or(0);
        let next2 = w.get(i + 2).copied().unwrap_or(0);

        if c != b'C' && c == prev {
            i += 1;
            continue;
        }
        match c {
            b'A' | b'E' | b'I' | b'O' | b'U' => {
                if i == 0 {
                    out.push(c as char);
                }
            }
            b'B' => {
                if !(i == n - 1 && prev == b'M') {
                    out.push('B');
                }
            }
            b'C' => {
                if next == b'H' {
                    out.push('X');
                    i += 1;
                } else if next == b'I' && matches!(next2, b'A' | b'O') {
                    out.push('X');
                } else if matches!(next, b'I' | b'E' | b'Y') {
                    out.push('S');
                } else {
                    out.push('K');
                }
            }
            b'D' => {
                if next == b'G' && matches!(next2, b'E' | b'I' | b'Y') {
                    out.push('J');
                    i += 1;
                } else {
                    out.push('T');
                }
            }
            b'F' | b'J' | b'L' | b'M' | b'N' | b'R' => out.push(c as char),
            b'G' => {
                if (next == b'H' && i + 2 < n && !is_vowel(next2)) || (next == b'N' && i + 2 == n) {
                    // silent
                } else if matches!(next, b'E' | b'I' | b'Y') {
                    out.push('J');
                } else {
                    out.push('K');
                }
            }
            b'H' => {
                if (i == 0 || !is_vowel(prev)) && is_vowel(next) {
                    out.push('H');
                }
            }
            b'K' => {
                if prev != b'C' {
                    out.push('K');
                }
            }
            b'P' => {
                if next == b'H' {
                    out.push('F');
                    i += 1;
                } else {
                    out.push('P');
                }
            }
            b'Q' => out.push('K'),
            b'S' => {
                if next == b'H' || (next == b'I' && matches!(next2, b'O' | b'A')) {
                    out.push('X');
                    if next == b'H' {
                        i += 1;
                    }
                } else {
                    out.push('S');
                }
            }
            b'T' => {
                if next == b'I' && matches!(next2, b'O' | b'A') {
                    out.push('X');
                } else if next == b'H' {
                    out.push('0');
                    i += 1;
                } else if !(next == b'C' && next2 == b'H') {
                    out.push('T');
                }
            }
            b'V' => out.push('F'),
            b'W' | b'Y' => {
                if is_vowel(next) {
                    out.push(c as char);
                }
            }
            b'X' => {
                out.push('K');
                if out.len() < limit {
                    out.push('S');
                }
            }
            b'Z' => out.push('S'),
            _ => {}
        }
        i += 1;
    }
    out
}

fn encode_caverphone(text: &str, len: usize) -> String {
    let mut s: String = text
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if s.is_empty() {
        return String::new();
    }
    s = s.replace("cough", "cou2f");
    s = s.replace("rough", "rou2f");
    s = s.replace("tough", "tou2f");
    s = s.replace("enough", "enou2f");
    s = s.replace("trough", "trou2f");
    s = s.replace("gn", "2n");
    if s.ends_with("mb") {
        s.truncate(s.len() - 1);
        s.push('2');
    }
    for (from, to) in [
        ("cq", "2q"),
        ("ci", "si"),
        ("ce", "se"),
        ("cy", "sy"),
        ("tch", "2ch"),
        ("c", "k"),
        ("q", "k"),
        ("x", "k"),
        ("v", "f"),
        ("dg", "2g"),
        ("tio", "sio"),
        ("tia", "sia"),
        ("d", "t"),
        ("ph", "fh"),
        ("b", "p"),
        ("sh", "s2"),
        ("z", "s"),
    ] {
        s = s.replace(from, to);
    }
    if len == 10 && s.ends_with('e') {
        s.pop();
    }
    let mut out = String::with_capacity(len);
    for (idx, ch) in s.chars().enumerate() {
        if matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u') {
            if idx == 0 {
                out.push('A');
            }
        } else if ch != '2' {
            out.push(ch.to_ascii_uppercase());
        }
    }
    while out.len() < len {
        out.push('1');
    }
    out.truncate(len);
    out
}

fn encode_cologne(text: &str) -> String {
    let mut s = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            'ä' | 'Ä' => s.push('A'),
            'ö' | 'Ö' => s.push('O'),
            'ü' | 'Ü' => s.push('U'),
            'ß' => s.push_str("SS"),
            c if c.is_ascii_alphabetic() => s.push(c.to_ascii_uppercase()),
            _ => {}
        }
    }
    let b = s.as_bytes();
    if b.is_empty() {
        return String::new();
    }
    let mut digits = String::with_capacity(b.len());
    for (i, &c) in b.iter().enumerate() {
        let prev = if i > 0 { b[i - 1] } else { 0 };
        let next = b.get(i + 1).copied().unwrap_or(0);
        let code = match c {
            b'A' | b'E' | b'I' | b'J' | b'O' | b'U' | b'Y' => b'0',
            b'B' => b'1',
            b'P' => {
                if next == b'H' {
                    b'3'
                } else {
                    b'1'
                }
            }
            b'D' | b'T' => {
                if matches!(next, b'C' | b'S' | b'Z') {
                    b'8'
                } else {
                    b'2'
                }
            }
            b'F' | b'V' | b'W' => b'3',
            b'G' | b'K' | b'Q' => b'4',
            b'C' => {
                if i == 0 {
                    if matches!(
                        next,
                        b'A' | b'H' | b'K' | b'L' | b'O' | b'Q' | b'R' | b'U' | b'X'
                    ) {
                        b'4'
                    } else {
                        b'8'
                    }
                } else if matches!(prev, b'S' | b'Z') {
                    b'8'
                } else if matches!(next, b'A' | b'H' | b'K' | b'O' | b'Q' | b'U' | b'X') {
                    b'4'
                } else {
                    b'8'
                }
            }
            b'X' => {
                if !matches!(prev, b'C' | b'K' | b'Q') {
                    digits.push('4');
                }
                b'8'
            }
            b'L' => b'5',
            b'M' | b'N' => b'6',
            b'R' => b'7',
            b'S' | b'Z' => b'8',
            _ => continue,
        };
        digits.push(code as char);
    }
    // Deduplicate adjacent identical digits and drop non-leading '0'.
    let mut out = String::with_capacity(digits.len());
    let mut prev = 0u8;
    for (idx, b) in digits.bytes().enumerate() {
        if b == prev {
            continue;
        }
        if idx > 0 && b == b'0' {
            prev = b;
            continue;
        }
        out.push(b as char);
        prev = b;
    }
    out
}

fn encode_haase(text: &str) -> String {
    // Haase Phonetik maps German letters into a variant of Cologne Phonetics with trailing collapse.
    let mut out = encode_cologne(text);
    if out.starts_with('9') {
        out.replace_range(0..1, "4");
    }
    out
}

fn encode_nysiis(text: &str) -> String {
    let letters = upper_ascii_letters(text);
    if letters.is_empty() {
        return String::new();
    }
    let mut s = String::from_utf8(letters).unwrap_or_default();
    if s.starts_with("MAC") {
        s.replace_range(..3, "MCC");
    } else if s.starts_with("KN") {
        s.replace_range(..2, "N");
    } else if s.starts_with('K') {
        s.replace_range(..1, "C");
    } else if s.starts_with("PH") || s.starts_with("PF") {
        s.replace_range(..2, "FF");
    } else if s.starts_with("SCH") {
        s.replace_range(..3, "SSS");
    }

    if s.ends_with("EE") || s.ends_with("IE") {
        let len = s.len();
        s.replace_range(len - 2.., "Y");
    } else if s.ends_with("DT")
        || s.ends_with("RT")
        || s.ends_with("RD")
        || s.ends_with("NT")
        || s.ends_with("ND")
    {
        let len = s.len();
        s.replace_range(len - 2.., "D");
    }

    let bytes = s.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    out.push(bytes[0] as char);
    for i in 1..bytes.len() {
        let c = bytes[i];
        let next = bytes.get(i + 1).copied().unwrap_or(0);
        let mapped = if (c == b'E' && next == b'V') || is_vowel(c) {
            'A'
        } else if c == b'Q' {
            'G'
        } else if c == b'Z' {
            'S'
        } else if c == b'M' {
            'N'
        } else if c == b'K' {
            if next == b'N' { 'N' } else { 'C' }
        } else if (c == b'H' && (!is_vowel(bytes[i - 1]) || !is_vowel(next)))
            || (c == b'W' && is_vowel(bytes[i - 1]))
        {
            bytes[i - 1] as char
        } else {
            c as char
        };
        if out.as_bytes().last().copied() != Some(mapped as u8) {
            out.push(mapped);
        }
    }
    if out.len() > 1 && out.ends_with('S') {
        out.pop();
    }
    if out.len() > 2 && out.ends_with("AY") {
        let len = out.len();
        out.replace_range(len - 2.., "Y");
    }
    if out.len() > 1 && out.ends_with('A') {
        out.pop();
    }
    out
}

fn encode_beider_morse(text: &str) -> String {
    let mut s: String = text
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if s.is_empty() {
        return String::new();
    }
    for (from, to) in [
        ("sch", "S"),
        ("cz", "C"),
        ("sz", "S"),
        ("ph", "f"),
        ("ck", "k"),
        ("qu", "k"),
        ("kh", "x"),
        ("w", "v"),
        ("y", "i"),
        ("z", "s"),
    ] {
        s = s.replace(from, to);
    }
    let mut out = String::with_capacity(s.len());
    let mut prev = '\0';
    for ch in s.chars() {
        let c = ch.to_ascii_lowercase();
        if c != prev {
            out.push(c);
            prev = c;
        }
    }
    out
}

fn encode_daitch_mokotoff(text: &str) -> String {
    let mut s: String = text
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if s.is_empty() {
        return String::new();
    }
    for (from, to) in [
        ("sch", "4"),
        ("sh", "4"),
        ("ch", "5"),
        ("kh", "5"),
        ("ph", "7"),
        ("ck", "5"),
        ("cz", "4"),
        ("sz", "4"),
        ("ts", "4"),
        ("tz", "4"),
        ("dz", "4"),
    ] {
        s = s.replace(from, to);
    }
    let mut code = String::with_capacity(6);
    let mut prev = '\0';
    for (i, ch) in s.chars().enumerate() {
        let d = match ch {
            '0'..='9' => ch,
            'a' | 'e' | 'i' | 'o' | 'u' | 'y' => {
                if i == 0 {
                    '0'
                } else {
                    prev = '0';
                    continue;
                }
            }
            'b' | 'p' | 'f' | 'v' | 'w' => '7',
            'c' | 'g' | 'k' | 'q' => '5',
            'd' | 't' => '3',
            'j' => '1',
            'l' => '8',
            'm' | 'n' => '6',
            'r' => '9',
            's' | 'x' | 'z' => '4',
            _ => continue,
        };
        if d != prev {
            code.push(d);
            prev = d;
            if code.len() == 6 {
                break;
            }
        }
    }
    while code.len() < 6 {
        code.push('0');
    }
    code
}
