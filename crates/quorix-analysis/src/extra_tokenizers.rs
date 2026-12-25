//! OpenSearch 3.10.1 / Lucene 10.6.0 built-in tokenizers:
//! `uax_url_email`, `classic`, `thai`, `ngram`, `edge_ngram`, `pattern`, `simple_pattern`,
//! `simple_pattern_split`, `path_hierarchy`, `char_group`, and `icu_tokenizer`.
//!
//! Pure safe Rust (`#![deny(unsafe_code)]`) with exact UTF-16 `start_utf16` / `end_utf16` offsets.

use icu_segmenter::WordSegmenter;
use icu_segmenter::WordSegmenterBorrowed;
use icu_segmenter::options::WordBreakInvariantOptions;
use quorix_common::{QuorixError, QuorixResult};
use regex::{Regex, RegexBuilder};

use crate::pipeline::{TokenEmitter, TokenFilter, Tokenizer, TokenizerCursor};
use crate::standard_tokenizer::{DEFAULT_MAX_TOKEN_LENGTH, StandardTokenizer};
use crate::token::{TokenKind, TokenRef};
use crate::tokenizers::{is_lucene_letter, is_lucene_whitespace, validate_max_token_length};

/// Default buffer size for [`PathHierarchyTokenizer`].
pub const DEFAULT_PATH_BUFFER_SIZE: usize = 1024;

/// Default minimum gram length for [`NGramTokenizer`] and [`EdgeNGramTokenizer`].
pub const DEFAULT_MIN_GRAM: usize = 1;

/// Default maximum gram length for [`NGramTokenizer`] and [`EdgeNGramTokenizer`].
pub const DEFAULT_MAX_GRAM: usize = 2;

/// Rewrites Java default ASCII shorthand classes (`\w`, `\W`, `\d`, `\D`, `\s`, `\S`) outside
/// bracket classes into explicit ASCII Unicode-safe character classes so `regex::Regex` matches
/// Java's default ASCII behavior without rejecting `\W` as invalid UTF-8.
pub(crate) fn rewrite_java_ascii_shorthands(pattern: &str) -> String {
    let mut out = String::with_capacity(pattern.len());
    let mut chars = pattern.chars().peekable();
    let mut in_class = false;
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(&next) = chars.peek() {
                if in_class {
                    let repl = match next {
                        'w' => Some("A-Za-z0-9_"),
                        'd' => Some("0-9"),
                        's' => Some(" \t\n\x0B\x0C\r"),
                        _ => None,
                    };
                    if let Some(r) = repl {
                        chars.next();
                        out.push_str(r);
                        continue;
                    }
                }
                if !in_class {
                    let repl = match next {
                        'w' => Some("[A-Za-z0-9_]"),
                        'W' => Some("[^A-Za-z0-9_]"),
                        'd' => Some("[0-9]"),
                        'D' => Some("[^0-9]"),
                        's' => Some("[ \t\n\x0B\x0C\r]"),
                        'S' => Some("[^ \t\n\x0B\x0C\r]"),
                        _ => None,
                    };
                    if let Some(r) = repl {
                        chars.next();
                        out.push_str(r);
                        continue;
                    }
                }
                out.push(c);
                out.push(chars.next().unwrap());
                continue;
            }
            out.push(c);
            continue;
        }
        if c == '[' {
            in_class = true;
        } else if c == ']' {
            in_class = false;
        }
        out.push(c);
    }
    out
}

/// Compiles a regex pattern with optional Java-style flags (`CASE_INSENSITIVE`, `MULTILINE`,
/// `DOTALL`, `UNICODE_CASE`, `COMMENTS`).
pub(crate) fn compile_regex_with_flags(
    pattern: &str,
    flags: Option<&str>,
    context: &str,
) -> QuorixResult<Regex> {
    let mut unicode_case = false;
    let mut case_insensitive = false;
    let mut multi_line = false;
    let mut dot_all = false;
    let mut ignore_ws = false;
    if let Some(raw_flags) = flags {
        for flag in raw_flags
            .split('|')
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            match flag {
                "CASE_INSENSITIVE" => case_insensitive = true,
                "MULTILINE" => multi_line = true,
                "DOTALL" => dot_all = true,
                "UNICODE_CASE" | "UNICODE_CHARACTER_CLASS" => unicode_case = true,
                "COMMENTS" => ignore_ws = true,
                other => {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("{context}: unsupported regex flag [{other}]"),
                    });
                }
            }
        }
    }
    let effective = if unicode_case {
        std::borrow::Cow::Borrowed(pattern)
    } else {
        std::borrow::Cow::Owned(rewrite_java_ascii_shorthands(pattern))
    };
    let mut builder = RegexBuilder::new(&effective);
    builder
        .unicode(true)
        .case_insensitive(case_insensitive)
        .multi_line(multi_line)
        .dot_matches_new_line(dot_all)
        .ignore_whitespace(ignore_ws);
    builder.build().map_err(|err| QuorixError::Typed {
        status: 400,
        error_type: "pattern_syntax_exception".to_owned(),
        reason: format!("{context}: invalid regex [{pattern}]: {err}"),
        caused_by: None,
    })
}

/// Checks if a character is an ASCII/Unicode letter or digit suitable for URL/email/host scans.
#[inline]
fn is_url_body_char(ch: char) -> bool {
    !is_lucene_whitespace(ch) && !matches!(ch, '<' | '>' | '"' | '{' | '}' | '|' | '\\' | '^' | '`')
}

#[inline]
fn is_trailing_url_punct(ch: char) -> bool {
    matches!(
        ch,
        '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '\'' | '"'
    )
}

/// Tries to match a URL (`http://`, `https://`, `ftp://`, `file://`) starting at `tail[0]`.
/// Returns byte length of the URL if matched.
fn match_url_prefix(tail: &str) -> Option<usize> {
    let head = tail.as_bytes();
    let lower_prefix_len = if head.len() >= 8 && head[..8].eq_ignore_ascii_case(b"https://") {
        8
    } else if head.len() >= 7
        && (head[..7].eq_ignore_ascii_case(b"http://")
            || head[..7].eq_ignore_ascii_case(b"file://"))
    {
        7
    } else if head.len() >= 6 && head[..6].eq_ignore_ascii_case(b"ftp://") {
        6
    } else {
        return None;
    };

    let mut end = lower_prefix_len;
    for ch in tail[lower_prefix_len..].chars() {
        if !is_url_body_char(ch) {
            break;
        }
        end += ch.len_utf8();
    }

    // Trim trailing sentence punctuation (e.g. "https://example.com.").
    while end > lower_prefix_len {
        if let Some(last) = tail[..end].chars().next_back()
            && is_trailing_url_punct(last)
        {
            end -= last.len_utf8();
            continue;
        }
        break;
    }

    if end > lower_prefix_len {
        Some(end)
    } else {
        None
    }
}

#[inline]
fn is_email_local_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'%' | b'+' | b'-')
}

#[inline]
fn is_domain_label_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'-'
}

/// Tries to match an email address `local@domain.tld` starting at `tail[0]`.
fn match_email_prefix(tail: &str) -> Option<usize> {
    let bytes = tail.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_alphanumeric() {
        return None;
    }

    let mut i = 0usize;
    let mut last_dot = false;
    while i < bytes.len() && is_email_local_byte(bytes[i]) {
        if bytes[i] == b'.' && last_dot {
            return None;
        }
        last_dot = bytes[i] == b'.';
        i += 1;
    }
    if i == 0 || last_dot || i >= bytes.len() || bytes[i] != b'@' {
        return None;
    }
    i += 1; // skip '@'

    let domain_len = match_domain_prefix(bytes, i)?;
    if domain_len == 0 {
        return None;
    }
    Some(i + domain_len)
}

/// Matches a domain/hostname `label(.label)+` starting at `bytes[start..]`.
/// Returns byte length of the domain if valid (at least one dot, non-empty labels, valid TLD).
fn match_domain_prefix(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    let mut labels = 0usize;
    let mut last_label_start = start;
    let mut last_label_end = start;

    loop {
        let label_start = i;
        while i < bytes.len() && is_domain_label_byte(bytes[i]) {
            i += 1;
        }
        let label_end = i;
        if label_end == label_start {
            // Empty label.
            break;
        }
        // Label cannot start or end with '-'.
        if bytes[label_start] == b'-' || bytes[label_end - 1] == b'-' {
            return None;
        }
        labels += 1;
        last_label_start = label_start;
        last_label_end = label_end;

        if i < bytes.len() && bytes[i] == b'.' {
            // Look ahead to ensure another label follows (avoid swallowing trailing period).
            if i + 1 < bytes.len() && bytes[i + 1].is_ascii_alphanumeric() {
                i += 1;
                continue;
            }
        }
        break;
    }

    if labels < 2 {
        return None;
    }
    let tld = &bytes[last_label_start..last_label_end];
    if tld.is_empty() || !tld.iter().all(|b| b.is_ascii_alphanumeric()) {
        return None;
    }
    Some(last_label_end - start)
}

/// Matches an IPv4 address (`a.b.c.d`) starting at `bytes[start..]`.
fn match_ipv4_prefix(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    let mut octets = 0usize;
    loop {
        let num_start = i;
        let mut val = 0u32;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            val = val
                .saturating_mul(10)
                .saturating_add(u32::from(bytes[i] - b'0'));
            i += 1;
            if i - num_start > 3 {
                return None;
            }
        }
        if i == num_start || val > 255 {
            return None;
        }
        octets += 1;
        if octets == 4 {
            // Ensure not followed by another dot+digit or alphanumeric.
            if i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                return None;
            }
            return Some(i - start);
        }
        if i >= bytes.len() || bytes[i] != b'.' {
            return None;
        }
        i += 1;
    }
}

/// Matches a Lucene Classic acronym like `U.S.A.` or `I.B.M.` starting at `bytes[start..]`.
fn match_acronym_prefix(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    let mut count = 0usize;
    while i + 1 < bytes.len() && bytes[i].is_ascii_alphabetic() && bytes[i + 1] == b'.' {
        i += 2;
        count += 1;
    }
    if count >= 2 {
        // Make sure it isn't immediately glued to another letter/digit without a dot.
        if i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
            return None;
        }
        Some(i - start)
    } else {
        None
    }
}

// ============================================================================
// 1. UaxUrlEmailTokenizer
// ============================================================================

/// Lucene 10.6.0 / OpenSearch 3.10.1 `uax_url_email` tokenizer.
///
/// Recognizes URLs (`<URL>`) and email addresses (`<EMAIL>`) as single tokens and delegates all
/// other text to [`StandardTokenizer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UaxUrlEmailTokenizer {
    max_token_length: usize,
    standard: StandardTokenizer,
}

impl Default for UaxUrlEmailTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl UaxUrlEmailTokenizer {
    /// Creates a `UaxUrlEmailTokenizer` with [`DEFAULT_MAX_TOKEN_LENGTH`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_token_length: DEFAULT_MAX_TOKEN_LENGTH,
            standard: StandardTokenizer::new(),
        }
    }

    /// Creates a `UaxUrlEmailTokenizer` with a validated `max_token_length`.
    pub fn try_with_max_token_length(max_token_length: usize) -> QuorixResult<Self> {
        let len = validate_max_token_length(max_token_length)?;
        Ok(Self {
            max_token_length: len,
            standard: StandardTokenizer::with_max_token_length(len),
        })
    }

    /// Returns the configured maximum token length in UTF-16 code units.
    #[must_use]
    pub const fn max_token_length(&self) -> usize {
        self.max_token_length
    }
}

impl Tokenizer for UaxUrlEmailTokenizer {
    fn next_token<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>> {
        let len = input.len();
        loop {
            // Skip non-token leading separators quickly before checking URL/email.
            let mut pos = cursor.byte_pos;
            while pos < len {
                let ch = input[pos..].chars().next()?;
                if ch.is_alphanumeric() || is_cjk_or_emoji(ch) {
                    break;
                }
                pos += ch.len_utf8();
            }
            if pos >= len {
                cursor.byte_pos = len;
                return None;
            }
            cursor.byte_pos = pos;
            cursor.state = 0;

            let tail = &input[pos..];
            if let Some(url_len) = match_url_prefix(tail) {
                let end = pos + url_len;
                let text = &input[pos..end];
                let start_utf16 = cursor.advance_utf16(input, pos);
                let end_utf16 = cursor.advance_utf16(input, end);
                cursor.byte_pos = end;
                if usize::try_from(end_utf16.saturating_sub(start_utf16)).unwrap_or(usize::MAX)
                    <= self.max_token_length
                {
                    return Some(TokenRef {
                        text,
                        start_utf16,
                        end_utf16,
                        pos_inc: 1,
                        pos_len: 1,
                        kind: TokenKind::Url,
                    });
                }
                continue;
            }

            if let Some(email_len) = match_email_prefix(tail) {
                let end = pos + email_len;
                let text = &input[pos..end];
                let start_utf16 = cursor.advance_utf16(input, pos);
                let end_utf16 = cursor.advance_utf16(input, end);
                cursor.byte_pos = end;
                if usize::try_from(end_utf16.saturating_sub(start_utf16)).unwrap_or(usize::MAX)
                    <= self.max_token_length
                {
                    return Some(TokenRef {
                        text,
                        start_utf16,
                        end_utf16,
                        pos_inc: 1,
                        pos_len: 1,
                        kind: TokenKind::Email,
                    });
                }
                continue;
            }

            // Fallback: emit a single token from StandardTokenizer.
            return self.standard.next_token(input, cursor);
        }
    }
}

// ============================================================================
// 2. ClassicTokenizer
// ============================================================================

/// Lucene 10.6.0 / OpenSearch 3.10.1 `classic` grammar-based tokenizer.
///
/// Recognizes emails (`<EMAIL>`), acronyms like `U.S.A.` (`<ACRONYM>`), and hostnames/IPv4
/// addresses (`<HOST>`), delegating general text to [`StandardTokenizer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassicTokenizer {
    max_token_length: usize,
    standard: StandardTokenizer,
}

impl Default for ClassicTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl ClassicTokenizer {
    /// Creates a `ClassicTokenizer` with [`DEFAULT_MAX_TOKEN_LENGTH`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_token_length: DEFAULT_MAX_TOKEN_LENGTH,
            standard: StandardTokenizer::new(),
        }
    }

    /// Creates a `ClassicTokenizer` with a validated `max_token_length`.
    pub fn try_with_max_token_length(max_token_length: usize) -> QuorixResult<Self> {
        let len = validate_max_token_length(max_token_length)?;
        Ok(Self {
            max_token_length: len,
            standard: StandardTokenizer::with_max_token_length(len),
        })
    }

    /// Returns the configured maximum token length in UTF-16 code units.
    #[must_use]
    pub const fn max_token_length(&self) -> usize {
        self.max_token_length
    }
}

#[inline]
fn is_classic_cjk(ch: char) -> bool {
    is_ideographic(ch) || is_hiragana(ch) || is_katakana(ch) || is_hangul(ch)
}

impl Tokenizer for ClassicTokenizer {
    fn next_token<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>> {
        let len = input.len();
        let bytes = input.as_bytes();
        loop {
            let mut pos = cursor.byte_pos;
            while pos < len {
                let ch = input[pos..].chars().next()?;
                if ch.is_alphanumeric() || is_cjk_or_emoji(ch) {
                    break;
                }
                pos += ch.len_utf8();
            }
            if pos >= len {
                cursor.byte_pos = len;
                return None;
            }
            cursor.byte_pos = pos;
            cursor.state = 0;

            let tail = &input[pos..];
            if let Some(email_len) = match_email_prefix(tail) {
                if let Some(tok) = emit_checked_token(
                    input,
                    cursor,
                    pos,
                    pos + email_len,
                    TokenKind::Email,
                    self.max_token_length,
                ) {
                    return Some(tok);
                }
                continue;
            }

            if let Some(acr_len) = match_acronym_prefix(bytes, pos) {
                if let Some(tok) = emit_checked_token(
                    input,
                    cursor,
                    pos,
                    pos + acr_len,
                    TokenKind::Acronym,
                    self.max_token_length,
                ) {
                    return Some(tok);
                }
                continue;
            }

            if let Some(ipv4_len) = match_ipv4_prefix(bytes, pos) {
                if let Some(tok) = emit_checked_token(
                    input,
                    cursor,
                    pos,
                    pos + ipv4_len,
                    TokenKind::Host,
                    self.max_token_length,
                ) {
                    return Some(tok);
                }
                continue;
            }

            if bytes[pos].is_ascii_alphanumeric()
                && let Some(host_len) = match_domain_prefix(bytes, pos)
            {
                let end = pos + host_len;
                // Avoid matching e.g. "foo.bar" when glued to '/' or '@' (already handled).
                if let Some(tok) = emit_checked_token(
                    input,
                    cursor,
                    pos,
                    end,
                    TokenKind::Host,
                    self.max_token_length,
                ) {
                    return Some(tok);
                }
                continue;
            }

            let ch = input[pos..].chars().next()?;
            if is_emoji_like(ch) && !is_classic_cjk(ch) {
                cursor.byte_pos = pos + ch.len_utf8();
                cursor.state = 0;
                continue;
            }
            if is_classic_cjk(ch) {
                let end = pos + ch.len_utf8();
                if let Some(tok) = emit_checked_token(
                    input,
                    cursor,
                    pos,
                    end,
                    TokenKind::Cj,
                    self.max_token_length,
                ) {
                    return Some(tok);
                }
                cursor.byte_pos = end;
                continue;
            }
            if ch.is_alphanumeric() {
                let mut scan_end = pos;
                for (rel, c) in input[pos..].char_indices() {
                    if !c.is_alphanumeric() || is_classic_cjk(c) || is_emoji_like(c) {
                        break;
                    }
                    scan_end = pos + rel + c.len_utf8();
                }
                let mut kind = TokenKind::Alphanum;
                // letters, then one or more `'letters` groups form one apostrophe token
                if input[pos..scan_end].chars().all(char::is_alphabetic) {
                    loop {
                        let rest = &input[scan_end..];
                        let Some(after) = rest.strip_prefix('\'') else {
                            break;
                        };
                        let letters: usize = after
                            .chars()
                            .take_while(|c| {
                                c.is_alphabetic() && !is_classic_cjk(*c) && !is_emoji_like(*c)
                            })
                            .map(char::len_utf8)
                            .sum();
                        if letters == 0 {
                            break;
                        }
                        scan_end += 1 + letters;
                        kind = TokenKind::Apostrophe;
                    }
                }
                let token_end = scan_end;
                let consumed_end = scan_end;
                let start_utf16 = cursor.advance_utf16(input, pos);
                let end_utf16 = cursor.advance_utf16(input, consumed_end);
                cursor.byte_pos = consumed_end;
                if usize::try_from(end_utf16.saturating_sub(start_utf16)).unwrap_or(usize::MAX)
                    <= self.max_token_length
                {
                    return Some(TokenRef {
                        text: &input[pos..token_end],
                        start_utf16,
                        end_utf16,
                        pos_inc: 1,
                        pos_len: 1,
                        kind,
                    });
                }
                continue;
            }

            return self.standard.next_token(input, cursor);
        }
    }
}

fn emit_checked_token<'a>(
    input: &'a str,
    cursor: &mut TokenizerCursor,
    start: usize,
    end: usize,
    kind: TokenKind,
    max_token_length: usize,
) -> Option<TokenRef<'a>> {
    let start_utf16 = cursor.advance_utf16(input, start);
    let end_utf16 = cursor.advance_utf16(input, end);
    cursor.byte_pos = end;
    let utf16_len = usize::try_from(end_utf16.saturating_sub(start_utf16)).unwrap_or(usize::MAX);
    if utf16_len > max_token_length {
        return None;
    }
    Some(TokenRef {
        text: &input[start..end],
        start_utf16,
        end_utf16,
        pos_inc: 1,
        pos_len: 1,
        kind,
    })
}

// ============================================================================
// 3. ThaiTokenizer & IcuTokenizer (ICU4X WordSegmenter)
// ============================================================================

#[inline]
fn is_ideographic(ch: char) -> bool {
    matches!(
        ch,
        '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{20000}'..='\u{2A6DF}'
            | '\u{2A700}'..='\u{2B73F}'
            | '\u{2B740}'..='\u{2B81F}'
            | '\u{2B820}'..='\u{2CEAF}'
            | '\u{30000}'..='\u{3134F}'
    )
}

#[inline]
fn is_hiragana(ch: char) -> bool {
    ('\u{3040}'..='\u{309F}').contains(&ch)
}

#[inline]
fn is_katakana(ch: char) -> bool {
    ('\u{30A0}'..='\u{30FF}').contains(&ch) || ('\u{FF66}'..='\u{FF9F}').contains(&ch)
}

#[inline]
fn is_hangul(ch: char) -> bool {
    ('\u{AC00}'..='\u{D7AF}').contains(&ch)
        || ('\u{1100}'..='\u{11FF}').contains(&ch)
        || ('\u{3130}'..='\u{318F}').contains(&ch)
}

#[inline]
fn is_southeast_asian(ch: char) -> bool {
    ('\u{0E00}'..='\u{0EFF}').contains(&ch) // Thai & Lao
        || ('\u{1000}'..='\u{109F}').contains(&ch) // Myanmar
        || ('\u{1780}'..='\u{17FF}').contains(&ch) // Khmer
}

#[inline]
fn is_emoji_like(ch: char) -> bool {
    let cp = ch as u32;
    (0x1F300..=0x1FAFF).contains(&cp) || (0x2600..=0x27BF).contains(&cp)
}

#[inline]
fn is_cjk_or_emoji(ch: char) -> bool {
    is_ideographic(ch)
        || is_hiragana(ch)
        || is_katakana(ch)
        || is_hangul(ch)
        || is_southeast_asian(ch)
        || is_emoji_like(ch)
}

fn classify_segment(segment: &str) -> Option<TokenKind> {
    let mut has_alnum = false;
    let mut has_digit = false;
    let mut has_letter = false;
    let mut has_ideographic = false;
    let mut has_hiragana = false;
    let mut has_katakana = false;
    let mut has_hangul = false;
    let mut has_sea = false;
    let mut has_emoji = false;

    for ch in segment.chars() {
        if is_ideographic(ch) {
            has_ideographic = true;
            has_alnum = true;
        } else if is_hiragana(ch) {
            has_hiragana = true;
            has_alnum = true;
        } else if is_katakana(ch) {
            has_katakana = true;
            has_alnum = true;
        } else if is_hangul(ch) {
            has_hangul = true;
            has_alnum = true;
        } else if is_southeast_asian(ch) {
            has_sea = true;
            has_alnum = true;
        } else if is_emoji_like(ch) {
            has_emoji = true;
            has_alnum = true;
        } else if ch.is_numeric() {
            has_digit = true;
            has_alnum = true;
        } else if ch.is_alphabetic() {
            has_letter = true;
            has_alnum = true;
        }
    }

    if !has_alnum {
        return None;
    }
    if has_sea {
        Some(TokenKind::SoutheastAsian)
    } else if has_ideographic {
        Some(TokenKind::Ideographic)
    } else if has_hiragana {
        Some(TokenKind::Hiragana)
    } else if has_katakana {
        Some(TokenKind::Katakana)
    } else if has_hangul {
        Some(TokenKind::Hangul)
    } else if has_emoji && !has_letter && !has_digit {
        Some(TokenKind::Emoji)
    } else if has_digit && !has_letter {
        Some(TokenKind::Num)
    } else {
        Some(TokenKind::Alphanum)
    }
}

/// Shared ICU4X word segmenter helper for `thai` and `icu_tokenizer`.
fn next_icu_segment_token<'a>(
    segmenter: WordSegmenterBorrowed<'static>,
    input: &'a str,
    cursor: &mut TokenizerCursor,
    thai_mode: bool,
) -> Option<TokenRef<'a>> {
    if cursor.byte_pos >= input.len() {
        return None;
    }

    // The previous token ended on a boundary, so segmentation can resume right there.
    let base = cursor.byte_pos;
    let mut prev = 0usize;
    for boundary in segmenter.segment_str(&input[base..]) {
        if boundary <= prev {
            continue;
        }
        let seg_start = base + prev;
        let seg_end = base + boundary;
        prev = boundary;

        let seg = &input[seg_start..seg_end];
        let Some(kind) = classify_segment(seg) else {
            continue;
        };
        let final_kind = if thai_mode { TokenKind::Word } else { kind };
        let start_utf16 = cursor.advance_utf16(input, seg_start);
        let end_utf16 = cursor.advance_utf16(input, seg_end);
        cursor.byte_pos = seg_end;
        return Some(TokenRef {
            text: seg,
            start_utf16,
            end_utf16,
            pos_inc: 1,
            pos_len: 1,
            kind: final_kind,
        });
    }

    cursor.byte_pos = input.len();
    None
}

fn is_thai_dict(ch: char) -> bool {
    matches!(
        ch,
        '\u{0E01}'..='\u{0E2E}'
            | '\u{0E30}'..='\u{0E3A}'
            | '\u{0E40}'..='\u{0E44}'
            | '\u{0E47}'..='\u{0E4E}'
    )
}

fn is_thai_ignore(ch: char) -> bool {
    use icu_properties::props::GeneralCategory as G;
    !is_thai_dict(ch)
        && matches!(
            general_category(ch),
            G::NonspacingMark | G::EnclosingMark | G::Format
        )
}

fn is_thai_kanji(ch: char) -> bool {
    ch == '\u{3005}'
        || ('\u{4E00}'..='\u{9FA5}').contains(&ch)
        || ('\u{F900}'..='\u{FA2D}').contains(&ch)
}

fn is_thai_kata(ch: char) -> bool {
    ('\u{30A1}'..='\u{30FA}').contains(&ch)
}

fn is_thai_hira(ch: char) -> bool {
    ('\u{3041}'..='\u{3094}').contains(&ch)
}

fn is_thai_cjk_diacrit(ch: char) -> bool {
    ('\u{3099}'..='\u{309C}').contains(&ch)
}

fn is_thai_letter(ch: char) -> bool {
    use icu_properties::props::GeneralCategory as G;
    if is_thai_dict(ch)
        || is_thai_kanji(ch)
        || is_thai_kata(ch)
        || is_thai_hira(ch)
        || is_thai_cjk_diacrit(ch)
    {
        return false;
    }
    matches!(
        general_category(ch),
        G::UppercaseLetter
            | G::LowercaseLetter
            | G::TitlecaseLetter
            | G::ModifierLetter
            | G::OtherLetter
            | G::SpacingMark
    )
}

fn is_thai_digit(ch: char) -> bool {
    use icu_properties::props::GeneralCategory as G;
    matches!(
        general_category(ch),
        G::DecimalNumber | G::LetterNumber | G::OtherNumber
    )
}

fn is_thai_mid_word(ch: char) -> bool {
    use icu_properties::props::GeneralCategory as G;
    matches!(ch, '\u{00AD}' | '\u{2027}' | '"' | '\'' | '.')
        || general_category(ch) == G::DashPunctuation
}

fn is_thai_mid_num(ch: char) -> bool {
    matches!(ch, '"' | '\'' | ',' | '\u{066B}' | '.')
}

fn is_java_letter_or_digit(ch: char) -> bool {
    use icu_properties::props::GeneralCategory as G;
    matches!(
        general_category(ch),
        G::UppercaseLetter
            | G::LowercaseLetter
            | G::TitlecaseLetter
            | G::ModifierLetter
            | G::OtherLetter
            | G::DecimalNumber
    )
}

fn skip_thai_ignore(s: &str, mut pos: usize) -> usize {
    while let Some(ch) = s[pos..].chars().next() {
        if is_thai_ignore(ch) {
            pos += ch.len_utf8();
        } else {
            break;
        }
    }
    pos
}

/// Consumes a `<word>` run from OpenJDK's `BreakIteratorRules_th` starting at `pos`:
/// `(<let>+(<mid-word><let>+)*){<danda>}`. Returns `None` if `s[pos..]` does not start with `<let>`.
fn take_thai_word(s: &str, mut pos: usize) -> Option<usize> {
    let first = s[pos..].chars().next()?;
    if !is_thai_letter(first) {
        return None;
    }
    pos += first.len_utf8();
    loop {
        let next_pos = skip_thai_ignore(s, pos);
        if let Some(ch) = s[next_pos..].chars().next() {
            if is_thai_letter(ch) {
                pos = next_pos + ch.len_utf8();
                continue;
            }
            if is_thai_mid_word(ch) {
                let after_mid = skip_thai_ignore(s, next_pos + ch.len_utf8());
                if let Some(after_ch) = s[after_mid..].chars().next()
                    && is_thai_letter(after_ch)
                {
                    pos = after_mid + after_ch.len_utf8();
                    continue;
                }
            }
            if matches!(ch, '\u{0964}' | '\u{0965}') {
                pos = next_pos + ch.len_utf8();
            }
        }
        return Some(pos);
    }
}

/// Consumes a `<number>` run from OpenJDK's `BreakIteratorRules_th` starting at `pos`:
/// `(<dgt>+(<mid-num><dgt>+)*)`. Returns `None` if `s[pos..]` does not start with `<dgt>`.
fn take_thai_number(s: &str, mut pos: usize) -> Option<usize> {
    let first = s[pos..].chars().next()?;
    if !is_thai_digit(first) {
        return None;
    }
    pos += first.len_utf8();
    loop {
        let next_pos = skip_thai_ignore(s, pos);
        if let Some(ch) = s[next_pos..].chars().next() {
            if is_thai_digit(ch) {
                pos = next_pos + ch.len_utf8();
                continue;
            }
            if is_thai_mid_num(ch) {
                let after_mid = skip_thai_ignore(s, next_pos + ch.len_utf8());
                if let Some(after_ch) = s[after_mid..].chars().next()
                    && is_thai_digit(after_ch)
                {
                    pos = after_mid + after_ch.len_utf8();
                    continue;
                }
            }
        }
        return Some(pos);
    }
}

/// Matches Lucene `ThaiTokenizer` (OpenJDK `BreakIteratorRules_th` + `isLetterOrDigit` check on
/// the first code point of each segment), using ICU4X dictionary segmentation for Thai runs.
fn next_thai_token<'a>(
    segmenter: WordSegmenterBorrowed<'static>,
    input: &'a str,
    cursor: &mut TokenizerCursor,
) -> Option<TokenRef<'a>> {
    while cursor.byte_pos < input.len() {
        let start = cursor.byte_pos;
        let ch = input[start..].chars().next()?;

        if is_thai_dict(ch) {
            let mut run_end = start + ch.len_utf8();
            while let Some(next_ch) = input[run_end..].chars().next() {
                if is_thai_dict(next_ch) {
                    run_end += next_ch.len_utf8();
                } else {
                    break;
                }
            }
            // Include optional paiyannoi/maiyamok suffixes that belong to the Thai run.
            if let Some('\u{0E2F}') = input[run_end..].chars().next() {
                run_end += '\u{0E2F}'.len_utf8();
            }
            if let Some('\u{0E46}') = input[run_end..].chars().next() {
                run_end += '\u{0E46}'.len_utf8();
            }
            let slice = &input[start..run_end];
            let mut prev = 0usize;
            for boundary in segmenter.segment_str(slice) {
                if boundary <= prev {
                    continue;
                }
                let seg_start = start + prev;
                let seg_end = start + boundary;
                prev = boundary;
                let seg = &input[seg_start..seg_end];
                if seg.chars().next().is_some_and(is_java_letter_or_digit) {
                    let start_utf16 = cursor.advance_utf16(input, seg_start);
                    let end_utf16 = cursor.advance_utf16(input, seg_end);
                    cursor.byte_pos = seg_end;
                    return Some(TokenRef {
                        text: seg,
                        start_utf16,
                        end_utf16,
                        pos_inc: 1,
                        pos_len: 1,
                        kind: TokenKind::Word,
                    });
                }
            }
            let _ = cursor.advance_utf16(input, run_end);
            cursor.byte_pos = run_end;
            continue;
        }

        // OpenJDK `BreakIteratorRules_th`: `{<word>}(<number><word>)*{<number>}`
        let end = if let Some(mut p) = take_thai_word(input, start) {
            while let Some(num_end) = take_thai_number(input, p) {
                p = take_thai_word(input, num_end).unwrap_or(num_end);
            }
            p
        } else if let Some(mut p) = take_thai_number(input, start) {
            while let Some(word_end) = take_thai_word(input, p) {
                p = take_thai_number(input, word_end).unwrap_or(word_end);
            }
            p
        } else if is_thai_kata(ch) || is_thai_cjk_diacrit(ch) {
            let mut p = start + ch.len_utf8();
            while let Some(c) = input[p..].chars().next() {
                if is_thai_kata(c) || is_thai_cjk_diacrit(c) {
                    p += c.len_utf8();
                } else {
                    break;
                }
            }
            p
        } else if is_thai_hira(ch) {
            let mut p = start + ch.len_utf8();
            while let Some(c) = input[p..].chars().next() {
                if is_thai_hira(c) || is_thai_cjk_diacrit(c) {
                    p += c.len_utf8();
                } else {
                    break;
                }
            }
            p
        } else if is_thai_kanji(ch) {
            let mut p = start + ch.len_utf8();
            while let Some(c) = input[p..].chars().next() {
                if is_thai_kanji(c) {
                    p += c.len_utf8();
                } else {
                    break;
                }
            }
            p
        } else {
            start + ch.len_utf8()
        };

        if is_java_letter_or_digit(ch) {
            let start_utf16 = cursor.advance_utf16(input, start);
            let end_utf16 = cursor.advance_utf16(input, end);
            cursor.byte_pos = end;
            return Some(TokenRef {
                text: &input[start..end],
                start_utf16,
                end_utf16,
                pos_inc: 1,
                pos_len: 1,
                kind: TokenKind::Word,
            });
        }
        let _ = cursor.advance_utf16(input, end);
        cursor.byte_pos = end;
    }
    None
}

/// OpenSearch 3.10.1 `thai` tokenizer matching Lucene `ThaiTokenizer`: dictionary segmentation for
/// Thai text and OpenJDK `BreakIteratorRules_th` word/number rules for non-Thai tokens.
#[derive(Clone, Copy)]
pub struct ThaiTokenizer {
    segmenter: WordSegmenterBorrowed<'static>,
}

impl std::fmt::Debug for ThaiTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThaiTokenizer").finish_non_exhaustive()
    }
}

impl Default for ThaiTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl ThaiTokenizer {
    /// Creates a `ThaiTokenizer` using ICU4X dictionary word segmentation.
    #[must_use]
    pub fn new() -> Self {
        Self {
            segmenter: WordSegmenter::new_dictionary(WordBreakInvariantOptions::default()),
        }
    }
}

impl Tokenizer for ThaiTokenizer {
    fn next_token<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>> {
        next_thai_token(self.segmenter, input, cursor)
    }
}

/// OpenSearch 3.10.1 `icu_tokenizer` backed by `icu_segmenter::WordSegmenter` (`new_auto`) for
/// CJK, Thai, Latin, Arabic, Cyrillic, and Emoji with exact UTF-8 & UTF-16 offsets.
#[derive(Clone, Copy)]
pub struct IcuTokenizer {
    segmenter: WordSegmenterBorrowed<'static>,
}

impl std::fmt::Debug for IcuTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IcuTokenizer").finish_non_exhaustive()
    }
}

impl Default for IcuTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl IcuTokenizer {
    /// Creates an `IcuTokenizer` using ICU4X auto word segmentation (LSTM + dictionary).
    #[must_use]
    pub fn new() -> Self {
        Self {
            segmenter: WordSegmenter::new_auto(WordBreakInvariantOptions::default()),
        }
    }
}

impl Tokenizer for IcuTokenizer {
    fn next_token<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>> {
        next_icu_segment_token(self.segmenter, input, cursor, false)
    }
}

// ============================================================================
// 4. NGramTokenizer & EdgeNGramTokenizer
// ============================================================================

/// Character class selectors accepted by `token_chars` in `ngram` and `edge_ngram` tokenizers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TokenCharClass {
    /// Unicode letters (`is_lucene_letter`).
    Letter,
    /// Unicode digits (`char::is_numeric`).
    Digit,
    /// Lucene whitespace (`is_lucene_whitespace`).
    Whitespace,
    /// ASCII & common Unicode punctuation.
    Punctuation,
    /// Common symbols (currency, math, misc symbols).
    Symbol,
    /// Custom characters listed in `custom_token_chars`.
    Custom,
    /// One Unicode general category (`uppercase_letter`, `math_symbol`, ...).
    Category(icu_properties::props::GeneralCategory),
}

impl TokenCharClass {
    /// Parses an OpenSearch `token_chars` class name.
    pub fn parse_name(name: &str) -> QuorixResult<Self> {
        match name.to_ascii_lowercase().as_str() {
            "letter" => Ok(Self::Letter),
            "digit" => Ok(Self::Digit),
            "whitespace" => Ok(Self::Whitespace),
            "punctuation" => Ok(Self::Punctuation),
            "symbol" => Ok(Self::Symbol),
            "custom" => Ok(Self::Custom),
            other => general_category_by_name(other).map(Self::Category).ok_or_else(|| QuorixError::IllegalArgument {
                reason: format!(
                    "Unknown token type: '{other}', must be one of [symbol, private_use, paragraph_separator, start_punctuation, unassigned, enclosing_mark, connector_punctuation, letter_number, other_number, math_symbol, lowercase_letter, space_separator, surrogate, initial_quote_punctuation, decimal_digit_number, digit, other_punctuation, dash_punctuation, currency_symbol, non_spacing_mark, custom, format, modifier_letter, control, uppercase_letter, other_symbol, end_punctuation, modifier_symbol, other_letter, line_separator, titlecase_letter, letter, punctuation, combining_spacing_mark, final_quote_punctuation, whitespace]"
                ),
            }),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TokenCharMatcher {
    classes: Vec<TokenCharClass>,
    custom_chars: Vec<char>,
}

impl TokenCharMatcher {
    fn all() -> Self {
        Self {
            classes: Vec::new(),
            custom_chars: Vec::new(),
        }
    }

    #[inline]
    fn matches(&self, ch: char) -> bool {
        if self.classes.is_empty() && self.custom_chars.is_empty() {
            return true;
        }
        for &class in &self.classes {
            let hit = match class {
                TokenCharClass::Letter => is_lucene_letter(ch),
                TokenCharClass::Digit => is_java_digit(ch),
                TokenCharClass::Whitespace => is_lucene_whitespace(ch),
                TokenCharClass::Punctuation => is_punctuation_char(ch),
                TokenCharClass::Symbol => is_symbol_char(ch),
                TokenCharClass::Custom => self.custom_chars.contains(&ch),
                TokenCharClass::Category(category) => general_category(ch) == category,
            };
            if hit {
                return true;
            }
        }
        false
    }
}

/// Maps the general category names of `token_chars` to their category.
fn general_category_by_name(name: &str) -> Option<icu_properties::props::GeneralCategory> {
    use icu_properties::props::GeneralCategory as G;
    Some(match name {
        "unassigned" => G::Unassigned,
        "uppercase_letter" => G::UppercaseLetter,
        "lowercase_letter" => G::LowercaseLetter,
        "titlecase_letter" => G::TitlecaseLetter,
        "modifier_letter" => G::ModifierLetter,
        "other_letter" => G::OtherLetter,
        "non_spacing_mark" => G::NonspacingMark,
        "enclosing_mark" => G::EnclosingMark,
        "combining_spacing_mark" => G::SpacingMark,
        "decimal_digit_number" => G::DecimalNumber,
        "letter_number" => G::LetterNumber,
        "other_number" => G::OtherNumber,
        "space_separator" => G::SpaceSeparator,
        "line_separator" => G::LineSeparator,
        "paragraph_separator" => G::ParagraphSeparator,
        "control" => G::Control,
        "format" => G::Format,
        "private_use" => G::PrivateUse,
        "surrogate" => G::Surrogate,
        "dash_punctuation" => G::DashPunctuation,
        "start_punctuation" => G::OpenPunctuation,
        "end_punctuation" => G::ClosePunctuation,
        "connector_punctuation" => G::ConnectorPunctuation,
        "other_punctuation" => G::OtherPunctuation,
        "math_symbol" => G::MathSymbol,
        "currency_symbol" => G::CurrencySymbol,
        "modifier_symbol" => G::ModifierSymbol,
        "other_symbol" => G::OtherSymbol,
        "initial_quote_punctuation" => G::InitialPunctuation,
        "final_quote_punctuation" => G::FinalPunctuation,
        _ => return None,
    })
}

#[inline]
fn general_category(ch: char) -> icu_properties::props::GeneralCategory {
    icu_properties::CodePointMapData::<icu_properties::props::GeneralCategory>::new().get(ch)
}

/// Java `CharMatcher.Basic.PUNCTUATION`: the `P*` general categories.
#[inline]
fn is_punctuation_char(ch: char) -> bool {
    use icu_properties::props::GeneralCategory as G;
    if ch.is_ascii() {
        return matches!(
            ch,
            '!'..='#' | '%'..='*' | ',' | '-' | '.' | '/' | ':' | ';' | '?' | '@' | '['..=']' | '_' | '{' | '}'
        );
    }
    matches!(
        general_category(ch),
        G::ConnectorPunctuation
            | G::DashPunctuation
            | G::ClosePunctuation
            | G::FinalPunctuation
            | G::InitialPunctuation
            | G::OtherPunctuation
            | G::OpenPunctuation
    )
}

/// Java `CharMatcher.Basic.SYMBOL`: the `S*` general categories.
#[inline]
fn is_symbol_char(ch: char) -> bool {
    use icu_properties::props::GeneralCategory as G;
    if ch.is_ascii() {
        return matches!(ch, '$' | '+' | '<' | '=' | '>' | '^' | '`' | '|' | '~');
    }
    matches!(
        general_category(ch),
        G::CurrencySymbol | G::MathSymbol | G::ModifierSymbol | G::OtherSymbol
    )
}

/// Java `Character.isDigit`: general category `Nd`.
#[inline]
fn is_java_digit(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_digit();
    }
    general_category(ch) == icu_properties::props::GeneralCategory::DecimalNumber
}

/// Validates `min_gram` and `max_gram`.
fn validate_gram_bounds(min_gram: usize, max_gram: usize, _context: &str) -> QuorixResult<()> {
    if min_gram == 0 {
        return Err(QuorixError::IllegalArgument {
            reason: "minGram must be greater than zero".to_owned(),
        });
    }
    if max_gram < min_gram {
        return Err(QuorixError::IllegalArgument {
            reason: "minGram must not be greater than maxGram".to_owned(),
        });
    }
    Ok(())
}

/// Shared stateless n-gram / edge-n-gram stepper.
///
/// `cursor.byte_pos` tracks the start byte of the current n-gram.
/// `cursor.state` tracks the current gram length (`0` means "start of new token run").
fn next_gram_token<'a>(
    input: &'a str,
    cursor: &mut TokenizerCursor,
    min_gram: usize,
    max_gram: usize,
    matcher: &TokenCharMatcher,
    edge_only: bool,
) -> Option<TokenRef<'a>> {
    let len = input.len();
    loop {
        if cursor.byte_pos >= len {
            return None;
        }

        // If state == 0, advance to the start of the next matching token-char run.
        if cursor.state == 0 {
            let mut pos = cursor.byte_pos;
            while pos < len {
                let ch = input[pos..].chars().next()?;
                if matcher.matches(ch) {
                    break;
                }
                pos += ch.len_utf8();
            }
            if pos >= len {
                cursor.byte_pos = len;
                return None;
            }
            cursor.byte_pos = pos;
            cursor.state = u32::try_from(min_gram).unwrap_or(u32::MAX);
        }

        let start = cursor.byte_pos;
        let gram_len = cursor.state as usize;

        // Collect the byte end of `gram_len` consecutive matching chars starting at `start`.
        let mut end = start;
        let mut matched = 0usize;
        for ch in input[start..].chars() {
            if !matcher.matches(ch) {
                break;
            }
            end += ch.len_utf8();
            matched += 1;
            if matched == gram_len {
                break;
            }
        }

        if matched == gram_len {
            let start_utf16 = cursor.advance_utf16(input, start);
            let end_utf16 = cursor.advance_utf16(input, end);
            let token = TokenRef {
                text: &input[start..end],
                start_utf16,
                end_utf16,
                pos_inc: 1,
                pos_len: 1,
                kind: TokenKind::Word,
            };

            // Advance state for the next gram.
            if gram_len < max_gram {
                // Check if another matching char immediately follows `end`.
                let has_more = input[end..]
                    .chars()
                    .next()
                    .is_some_and(|ch| matcher.matches(ch));
                if has_more {
                    cursor.state = u32::try_from(gram_len + 1).unwrap_or(u32::MAX);
                    return Some(token);
                }
            }

            if edge_only {
                // Skip past the entire rest of the current token run.
                let mut skip = end;
                while skip < len {
                    let ch = input[skip..].chars().next().unwrap_or('\0');
                    if !matcher.matches(ch) {
                        break;
                    }
                    skip += ch.len_utf8();
                }
                cursor.byte_pos = skip;
                cursor.state = 0;
            } else {
                // Move start forward by one Unicode scalar value.
                if let Some(first_ch) = input[start..].chars().next() {
                    cursor.byte_pos = start + first_ch.len_utf8();
                } else {
                    cursor.byte_pos = len;
                }
                // Check if the remaining run still has at least `min_gram` chars.
                cursor.state = u32::try_from(min_gram).unwrap_or(u32::MAX);
            }
            return Some(token);
        }

        // Not enough matching chars at `start` to form `gram_len`.
        // Skip past this run and continue searching.
        let mut skip = end;
        while skip < len {
            let ch = input[skip..].chars().next().unwrap_or('\0');
            if !matcher.matches(ch) {
                break;
            }
            skip += ch.len_utf8();
        }
        cursor.byte_pos = skip;
        cursor.state = 0;
    }
}

/// OpenSearch 3.10.1 `ngram` tokenizer (`min_gram` default `1`, `max_gram` default `2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NGramTokenizer {
    min_gram: usize,
    max_gram: usize,
    matcher: TokenCharMatcher,
}

impl Default for NGramTokenizer {
    fn default() -> Self {
        Self {
            min_gram: DEFAULT_MIN_GRAM,
            max_gram: DEFAULT_MAX_GRAM,
            matcher: TokenCharMatcher::all(),
        }
    }
}

impl NGramTokenizer {
    /// Creates an `NGramTokenizer` with validated bounds and optional `token_chars` classes.
    pub fn new(
        min_gram: usize,
        max_gram: usize,
        token_chars: Vec<TokenCharClass>,
        custom_token_chars: &str,
    ) -> QuorixResult<Self> {
        validate_gram_bounds(min_gram, max_gram, "ngram tokenizer")?;
        Ok(Self {
            min_gram,
            max_gram,
            matcher: TokenCharMatcher {
                classes: token_chars,
                custom_chars: custom_token_chars.chars().collect(),
            },
        })
    }
}

impl Tokenizer for NGramTokenizer {
    fn next_token<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>> {
        next_gram_token(
            input,
            cursor,
            self.min_gram,
            self.max_gram,
            &self.matcher,
            false,
        )
    }
}

/// OpenSearch 3.10.1 `edge_ngram` tokenizer (`min_gram` default `1`, `max_gram` default `2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EdgeNGramTokenizer {
    min_gram: usize,
    max_gram: usize,
    matcher: TokenCharMatcher,
}

impl Default for EdgeNGramTokenizer {
    fn default() -> Self {
        Self {
            min_gram: DEFAULT_MIN_GRAM,
            max_gram: DEFAULT_MAX_GRAM,
            matcher: TokenCharMatcher::all(),
        }
    }
}

impl EdgeNGramTokenizer {
    /// Creates an `EdgeNGramTokenizer` with validated bounds and optional `token_chars` classes.
    pub fn new(
        min_gram: usize,
        max_gram: usize,
        token_chars: Vec<TokenCharClass>,
        custom_token_chars: &str,
    ) -> QuorixResult<Self> {
        validate_gram_bounds(min_gram, max_gram, "edge_ngram tokenizer")?;
        Ok(Self {
            min_gram,
            max_gram,
            matcher: TokenCharMatcher {
                classes: token_chars,
                custom_chars: custom_token_chars.chars().collect(),
            },
        })
    }
}

impl Tokenizer for EdgeNGramTokenizer {
    fn next_token<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>> {
        next_gram_token(
            input,
            cursor,
            self.min_gram,
            self.max_gram,
            &self.matcher,
            true,
        )
    }
}

// ============================================================================
// 5. PatternTokenizer, SimplePatternTokenizer & SimplePatternSplitTokenizer
// ============================================================================

/// OpenSearch 3.10.1 `pattern` tokenizer.
///
/// When `group < 0` (default `-1`), splits text on regex matches (skipping empty segments).
/// When `group >= 0`, emits the captured substring of group `group` for each match.
#[derive(Debug, Clone)]
pub struct PatternTokenizer {
    regex: Regex,
    group: isize,
}

impl PatternTokenizer {
    /// Default OpenSearch delimiter regex (`\W+`).
    pub const DEFAULT_PATTERN: &'static str = r"\W+";

    /// Creates a `PatternTokenizer` with optional flags and capture group (`-1` splits).
    pub fn new(pattern: &str, flags: Option<&str>, group: isize) -> QuorixResult<Self> {
        let regex = compile_regex_with_flags(pattern, flags, "pattern tokenizer")?;
        if group >= 0 {
            let group_idx = usize::try_from(group).unwrap_or(usize::MAX);
            if group_idx >= regex.captures_len() {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "pattern tokenizer: group [{group}] exceeds regex capture count [{}]",
                        regex.captures_len().saturating_sub(1)
                    ),
                });
            }
        }
        Ok(Self { regex, group })
    }
}

impl Default for PatternTokenizer {
    fn default() -> Self {
        Self {
            regex: Regex::new(Self::DEFAULT_PATTERN).expect("valid default pattern"),
            group: -1,
        }
    }
}

impl Tokenizer for PatternTokenizer {
    fn next_token<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>> {
        if self.group < 0 {
            return next_regex_split_token(&self.regex, input, cursor);
        }

        let group_idx = usize::try_from(self.group).ok()?;
        let len = input.len();
        while cursor.byte_pos <= len {
            let caps = self.regex.captures_at(input, cursor.byte_pos)?;
            let whole = caps.get(0)?;
            let next_pos = if whole.end() == whole.start() {
                // Advance at least one char on zero-length match.
                if whole.end() >= len {
                    len + 1
                } else {
                    whole.end()
                        + input[whole.end()..]
                            .chars()
                            .next()
                            .map_or(1, char::len_utf8)
                }
            } else {
                whole.end()
            };
            cursor.byte_pos = next_pos;

            if let Some(m) = caps.get(group_idx)
                && !m.is_empty()
            {
                let start_utf16 = cursor.advance_utf16(input, m.start());
                let end_utf16 = cursor.advance_utf16(input, m.end());
                return Some(TokenRef {
                    text: m.as_str(),
                    start_utf16,
                    end_utf16,
                    pos_inc: 1,
                    pos_len: 1,
                    kind: TokenKind::Word,
                });
            }
        }
        None
    }
}

/// Shared regex split helper for `pattern` (`group < 0`) and `simple_pattern_split`.
fn next_regex_split_token<'a>(
    regex: &Regex,
    input: &'a str,
    cursor: &mut TokenizerCursor,
) -> Option<TokenRef<'a>> {
    let len = input.len();
    if cursor.byte_pos >= len {
        return None;
    }

    loop {
        let pos = cursor.byte_pos;
        if pos >= len {
            return None;
        }
        if let Some(m) = regex.find(&input[pos..]) {
            let m_start = pos + m.start();
            let m_end = pos + m.end();
            if m_start == m_end {
                // Zero-length match: advance by one char to avoid infinite loop.
                if let Some(ch) = input[pos..].chars().next() {
                    let end = pos + ch.len_utf8();
                    let start_utf16 = cursor.advance_utf16(input, pos);
                    let end_utf16 = cursor.advance_utf16(input, end);
                    cursor.byte_pos = end;
                    return Some(TokenRef {
                        text: &input[pos..end],
                        start_utf16,
                        end_utf16,
                        pos_inc: 1,
                        pos_len: 1,
                        kind: TokenKind::Word,
                    });
                }
                cursor.byte_pos = len;
                return None;
            }
            cursor.byte_pos = m_end;
            if m_start > pos {
                let start_utf16 = cursor.advance_utf16(input, pos);
                let end_utf16 = cursor.advance_utf16(input, m_start);
                return Some(TokenRef {
                    text: &input[pos..m_start],
                    start_utf16,
                    end_utf16,
                    pos_inc: 1,
                    pos_len: 1,
                    kind: TokenKind::Word,
                });
            }
            continue;
        }

        // No more delimiter matches; emit trailing slice.
        let start_utf16 = cursor.advance_utf16(input, pos);
        let end_utf16 = cursor.advance_utf16(input, len);
        cursor.byte_pos = len;
        return Some(TokenRef {
            text: &input[pos..len],
            start_utf16,
            end_utf16,
            pos_inc: 1,
            pos_len: 1,
            kind: TokenKind::Word,
        });
    }
}

/// OpenSearch 3.10.1 `simple_pattern` tokenizer emitting every non-overlapping match of `pattern`.
#[derive(Debug, Clone, Default)]
pub struct SimplePatternTokenizer {
    regex: Option<Regex>,
}

impl SimplePatternTokenizer {
    /// Creates a `SimplePatternTokenizer` matching `pattern` (empty pattern emits zero tokens).
    pub fn new(pattern: &str) -> QuorixResult<Self> {
        if pattern.is_empty() {
            return Ok(Self { regex: None });
        }
        let regex = compile_regex_with_flags(pattern, None, "simple_pattern tokenizer")?;
        Ok(Self { regex: Some(regex) })
    }
}

impl Tokenizer for SimplePatternTokenizer {
    fn next_token<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>> {
        let regex = self.regex.as_ref()?;
        let len = input.len();
        while cursor.byte_pos < len {
            let m = regex.find(&input[cursor.byte_pos..])?;
            let start = cursor.byte_pos + m.start();
            let end = cursor.byte_pos + m.end();
            if end == start {
                let step = input[end..].chars().next().map_or(1, char::len_utf8);
                cursor.byte_pos = end + step;
                continue;
            }
            let start_utf16 = cursor.advance_utf16(input, start);
            let end_utf16 = cursor.advance_utf16(input, end);
            cursor.byte_pos = end;
            return Some(TokenRef {
                text: &input[start..end],
                start_utf16,
                end_utf16,
                pos_inc: 1,
                pos_len: 1,
                kind: TokenKind::Word,
            });
        }
        None
    }
}

/// OpenSearch 3.10.1 `simple_pattern_split` tokenizer splitting on matches of `pattern`.
#[derive(Debug, Clone, Default)]
pub struct SimplePatternSplitTokenizer {
    regex: Option<Regex>,
}

impl SimplePatternSplitTokenizer {
    /// Creates a `SimplePatternSplitTokenizer` (empty pattern emits the full input).
    pub fn new(pattern: &str) -> QuorixResult<Self> {
        if pattern.is_empty() {
            return Ok(Self { regex: None });
        }
        let regex = compile_regex_with_flags(pattern, None, "simple_pattern_split tokenizer")?;
        Ok(Self { regex: Some(regex) })
    }
}

impl Tokenizer for SimplePatternSplitTokenizer {
    fn next_token<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>> {
        let Some(regex) = &self.regex else {
            if input.is_empty() || cursor.state != 0 {
                return None;
            }
            cursor.state = 1;
            let end_utf16 = cursor.advance_utf16(input, input.len());
            cursor.byte_pos = input.len();
            return Some(TokenRef {
                text: input,
                start_utf16: 0,
                end_utf16,
                pos_inc: 1,
                pos_len: 1,
                kind: TokenKind::Word,
            });
        };
        next_regex_split_token(regex, input, cursor)
    }
}

// ============================================================================
// 6. PathHierarchyTokenizer (+ replacement helper TokenFilter)
// ============================================================================

/// OpenSearch 3.10.1 `path_hierarchy` tokenizer supporting `delimiter`, `replacement`, `skip`,
/// `reverse`, and `buffer_size`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PathHierarchyTokenizer {
    delimiter: char,
    replacement: char,
    buffer_size: usize,
    skip: usize,
    reverse: bool,
}

impl Default for PathHierarchyTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl PathHierarchyTokenizer {
    /// Creates a default `PathHierarchyTokenizer` (`delimiter = '/'`, `skip = 0`, `reverse = false`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            delimiter: '/',
            replacement: '/',
            buffer_size: DEFAULT_PATH_BUFFER_SIZE,
            skip: 0,
            reverse: false,
        }
    }

    /// Creates a configured `PathHierarchyTokenizer`.
    pub fn with_options(
        delimiter: char,
        replacement: char,
        buffer_size: usize,
        skip: usize,
        reverse: bool,
    ) -> QuorixResult<Self> {
        Ok(Self {
            delimiter,
            replacement,
            buffer_size,
            skip,
            reverse,
        })
    }

    /// Returns the configured delimiter character.
    #[must_use]
    pub const fn delimiter(&self) -> char {
        self.delimiter
    }

    /// Returns the configured replacement character.
    #[must_use]
    pub const fn replacement(&self) -> char {
        self.replacement
    }

    /// Returns the configured buffer size.
    #[must_use]
    pub const fn buffer_size(&self) -> usize {
        self.buffer_size
    }

    /// Returns the configured skip count.
    #[must_use]
    pub const fn skip(&self) -> usize {
        self.skip
    }

    /// Returns `true` when operating in reverse hierarchy mode.
    #[must_use]
    pub const fn reverse(&self) -> bool {
        self.reverse
    }
}

impl Tokenizer for PathHierarchyTokenizer {
    fn next_token<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>> {
        if input.is_empty() {
            return None;
        }
        let len = input.len();
        let delim = self.delimiter;

        if !self.reverse {
            // Forward hierarchy:
            // Collect delimiter byte offsets once conceptually by scanning from cursor.byte_pos.
            if cursor.state == u32::MAX {
                return None;
            }
            let emit_idx = cursor.state as usize;
            if emit_idx == 0 && self.skip > 0 {
                // Advance `cursor.byte_pos` past `skip` segments (skip delimiters).
                // A delimiter at the very start belongs to the first segment.
                let found_start = input
                    .match_indices(delim)
                    .map(|(at, _)| at)
                    .filter(|&at| at > 0)
                    .nth(self.skip - 1);
                let Some(new_start) = found_start else {
                    cursor.state = u32::MAX;
                    return None;
                };
                cursor.byte_pos = new_start;
            }

            let start = cursor.byte_pos;
            // Find the (emit_idx + 1)-th delimiter strictly after `start` (skipping leading delim at `start`).
            let search_from = if input[start..].starts_with(delim) {
                start + delim.len_utf8()
            } else {
                start
            };
            if search_from >= len && emit_idx > 0 {
                cursor.state = u32::MAX;
                return None;
            }

            let mut seen = 0usize;
            let mut end = len;
            for (rel_idx, ch) in input[search_from..].char_indices() {
                if ch == delim {
                    if seen == emit_idx {
                        end = search_from + rel_idx;
                        break;
                    }
                    seen += 1;
                }
            }

            let start_utf16 = cursor.advance_utf16(input, start);
            let end_utf16 = cursor.advance_utf16(input, end);
            let pos_inc = 1;
            if end == len {
                cursor.state = u32::MAX;
            } else {
                cursor.state = u32::try_from(emit_idx + 1).unwrap_or(u32::MAX);
            }
            Some(TokenRef {
                text: &input[start..end],
                start_utf16,
                end_utf16,
                pos_inc,
                pos_len: 1,
                kind: TokenKind::Word,
            })
        } else {
            // Reverse hierarchy:
            // Trim `skip` trailing segments from `end`.
            if cursor.state == u32::MAX {
                return None;
            }
            let emit_idx = cursor.state as usize;
            let effective_end = if self.skip == 0 {
                len
            } else {
                let mut skipped = 0usize;
                let mut cut = None;
                for (byte_idx, ch) in input.char_indices().rev() {
                    if ch == delim {
                        skipped += 1;
                        if skipped == self.skip {
                            cut = Some(byte_idx + ch.len_utf8());
                            break;
                        }
                    }
                }
                let Some(end_pos) = cut else {
                    cursor.state = u32::MAX;
                    return None;
                };
                end_pos
            };

            let start = cursor.byte_pos;
            if start >= effective_end {
                cursor.state = u32::MAX;
                return None;
            }

            let start_utf16 = cursor.advance_utf16(input, start);
            let end_utf16 = cursor.advance_utf16(input, effective_end);
            let pos_inc = 1;

            // Advance `cursor.byte_pos` to right after the next delimiter inside `[start, effective_end)`.
            let scan_from = if input[start..effective_end].starts_with(delim) {
                start + delim.len_utf8()
            } else {
                start
            };
            if let Some(rel) = input[scan_from..effective_end].find(delim) {
                let next_start = scan_from + rel + delim.len_utf8();
                if next_start < effective_end {
                    cursor.byte_pos = next_start;
                    cursor.state = u32::try_from(emit_idx + 1).unwrap_or(u32::MAX);
                } else {
                    cursor.state = u32::MAX;
                }
            } else {
                cursor.state = u32::MAX;
            }

            Some(TokenRef {
                text: &input[start..effective_end],
                start_utf16,
                end_utf16,
                pos_inc,
                pos_len: 1,
                kind: TokenKind::Word,
            })
        }
    }
}

/// Implicit post-tokenizer filter used by `AnalyzerRegistry` when `path_hierarchy` specifies
/// `replacement != delimiter`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PathReplaceTokenFilter {
    from: char,
    to: char,
}

impl PathReplaceTokenFilter {
    pub(crate) const fn new(from: char, to: char) -> Self {
        Self { from, to }
    }
}

impl TokenFilter for PathReplaceTokenFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if !token.text.contains(self.from) {
            out.emit(token);
            return;
        }
        out.emit_mapped_text(token, |buf| {
            for ch in token.text.chars() {
                buf.push(if ch == self.from { self.to } else { ch });
            }
        });
    }
}

// ============================================================================
// 7. CharGroupTokenizer
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum CharGroupRule {
    Whitespace,
    Letter,
    Digit,
    Punctuation,
    Symbol,
    Literal(char),
}

impl CharGroupRule {
    fn parse(spec: &str) -> QuorixResult<Self> {
        let invalid = || QuorixError::IllegalArgument {
            reason: format!("Invalid escaped char in [{spec}]"),
        };
        if spec.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "[tokenize_on_chars] cannot contain empty characters".to_owned(),
            });
        }
        let mut chars = spec.chars();
        if let (Some(ch), None) = (chars.next(), chars.next())
            && ch.len_utf16() == 1
        {
            return Ok(Self::Literal(ch));
        }
        if let Some(rest) = spec.strip_prefix('\\') {
            let mut it = rest.chars();
            let lit = match it.next() {
                Some('\\') => '\\',
                Some('n') => '\n',
                Some('t') => '\t',
                Some('r') => '\r',
                Some('b') => '\u{8}',
                Some('f') => '\u{c}',
                Some('u') if spec.len() <= 6 => u32::from_str_radix(&rest[1..], 16)
                    .ok()
                    .and_then(char::from_u32)
                    .ok_or_else(invalid)?,
                _ => return Err(invalid()),
            };
            return Ok(Self::Literal(lit));
        }
        match spec {
            "whitespace" => Ok(Self::Whitespace),
            "letter" => Ok(Self::Letter),
            "digit" => Ok(Self::Digit),
            "punctuation" => Ok(Self::Punctuation),
            "symbol" => Ok(Self::Symbol),
            _ => Err(invalid()),
        }
    }

    #[inline]
    fn matches(&self, ch: char) -> bool {
        match self {
            Self::Whitespace => is_lucene_whitespace(ch),
            Self::Letter => is_lucene_letter(ch),
            Self::Digit => is_java_digit(ch),
            Self::Punctuation => is_punctuation_char(ch),
            Self::Symbol => is_symbol_char(ch),
            Self::Literal(c) => *c == ch,
        }
    }
}

/// OpenSearch 3.10.1 `char_group` tokenizer splitting on configured character classes and literal
/// characters while respecting `max_token_length` in UTF-16 code units.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharGroupTokenizer {
    rules: Vec<CharGroupRule>,
    max_token_length: usize,
}

impl Default for CharGroupTokenizer {
    fn default() -> Self {
        Self {
            rules: Vec::new(),
            max_token_length: DEFAULT_MAX_TOKEN_LENGTH,
        }
    }
}

impl CharGroupTokenizer {
    /// Creates a `CharGroupTokenizer` from `tokenize_on_chars` specs and `max_token_length`.
    pub fn new<I, S>(tokenize_on_chars: I, max_token_length: usize) -> QuorixResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let max_len = validate_max_token_length(max_token_length)?;
        let mut rules = Vec::new();
        for item in tokenize_on_chars {
            rules.push(CharGroupRule::parse(item.as_ref())?);
        }
        Ok(Self {
            rules,
            max_token_length: max_len,
        })
    }

    #[inline]
    fn is_delimiter(&self, ch: char) -> bool {
        self.rules.iter().any(|rule| rule.matches(ch))
    }
}

impl Tokenizer for CharGroupTokenizer {
    fn next_token<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>> {
        let len = input.len();
        let mut pos = cursor.byte_pos;
        while pos < len {
            let ch = input[pos..].chars().next()?;
            if !self.is_delimiter(ch) {
                break;
            }
            pos += ch.len_utf8();
        }
        if pos >= len {
            cursor.byte_pos = len;
            return None;
        }

        let start = pos;
        let mut chunk_utf16 = 0usize;
        for ch in input[pos..].chars() {
            if self.is_delimiter(ch) {
                break;
            }
            let ch_utf16 = ch.len_utf16();
            if chunk_utf16 > 0 && chunk_utf16 + ch_utf16 > self.max_token_length {
                break;
            }
            pos += ch.len_utf8();
            chunk_utf16 += ch_utf16;
            if chunk_utf16 >= self.max_token_length {
                break;
            }
        }

        let start_utf16 = cursor.advance_utf16(input, start);
        let end_utf16 = cursor.advance_utf16(input, pos);
        cursor.byte_pos = pos;
        Some(TokenRef {
            text: &input[start..pos],
            start_utf16,
            end_utf16,
            pos_inc: 1,
            pos_len: 1,
            kind: TokenKind::Word,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thai_tokenizer_keeps_hyphenated_and_dotted_words() {
        let tok = ThaiTokenizer::new();
        let input =
            "The Quick-Brown foxes' 2 didn't e-mail: john.doe@example.com a_b Wi-Fi XML2PDF 3.14";
        let mut cursor = TokenizerCursor::default();
        let mut out = Vec::new();
        while let Some(t) = tok.next_token(input, &mut cursor) {
            out.push(t.text);
        }
        assert_eq!(
            out,
            vec![
                "The",
                "Quick-Brown",
                "foxes",
                "2",
                "didn't",
                "e-mail",
                "john.doe",
                "example.com",
                "a",
                "b",
                "Wi-Fi",
                "XML2PDF",
                "3.14",
            ]
        );
    }

    #[test]
    fn pattern_tokenizer_invalid_regex_returns_pattern_syntax_exception() {
        let err = PatternTokenizer::new("(", None, -1).unwrap_err();
        assert_eq!(
            err.to_envelope().error.error_type,
            "pattern_syntax_exception"
        );
    }
}
