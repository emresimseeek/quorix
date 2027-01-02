//! OpenSearch 3.10.1 / Lucene 10.6.0 built-in tokenizers:
//! `uax_url_email`, `classic`, `thai`, `ngram`, `edge_ngram`, `pattern`, `simple_pattern`,
//! `simple_pattern_split`, `path_hierarchy`, `char_group`, and `icu_tokenizer`.
//!
//! Pure safe Rust (`#![deny(unsafe_code)]`) with exact UTF-16 `start_utf16` / `end_utf16` offsets.

use icu_properties::props::{
    Emoji, ExtendedPictographic, GeneralCategory, GraphemeClusterBreak, Ideographic, LineBreak,
    Script, WordBreak,
};
use icu_properties::script::ScriptWithExtensionsBorrowed;
use icu_properties::{
    CodePointMapData, CodePointMapDataBorrowed, CodePointSetData, CodePointSetDataBorrowed,
};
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
fn is_url_body_char(ch: char, modern: bool) -> bool {
    if modern {
        ch.is_ascii()
            && (ch.is_ascii_alphanumeric()
                || matches!(
                    ch,
                    '-' | '.'
                        | '_'
                        | '~'
                        | ':'
                        | '/'
                        | '?'
                        | '#'
                        | '['
                        | ']'
                        | '@'
                        | '!'
                        | '$'
                        | '&'
                        | '\''
                        | '('
                        | ')'
                        | '*'
                        | '+'
                        | ','
                        | ';'
                        | '='
                        | '%'
                ))
    } else {
        !is_lucene_whitespace(ch)
            && !matches!(ch, '<' | '>' | '"' | '{' | '}' | '|' | '\\' | '^' | '`')
    }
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
fn match_url_prefix(tail: &str, modern: bool) -> Option<usize> {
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
        if !is_url_body_char(ch, modern) {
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
    modern: bool,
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
            modern: true,
        }
    }

    /// Creates a `UaxUrlEmailTokenizer` with a validated `max_token_length`.
    pub fn try_with_max_token_length(max_token_length: usize) -> QuorixResult<Self> {
        Self::try_with_max_token_length_version(max_token_length, crate::CURRENT_ANALYSIS_VERSION)
    }

    /// Creates a `UaxUrlEmailTokenizer` for the given index analysis version.
    pub fn try_with_max_token_length_version(
        max_token_length: usize,
        version: u32,
    ) -> QuorixResult<Self> {
        let len = validate_max_token_length(max_token_length)?;
        Ok(Self {
            max_token_length: len,
            standard: StandardTokenizer::with_max_token_length(len),
            modern: version >= crate::CURRENT_ANALYSIS_VERSION,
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
                if ch.is_alphanumeric()
                    || is_cjk_or_emoji(ch)
                    || (self.modern && is_regional_indicator(ch))
                {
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
            if let Some(url_len) = match_url_prefix(tail, self.modern) {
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

            if self.modern
                && let Some(dom_len) = match_bare_url_domain(tail)
            {
                let end = pos + dom_len;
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
fn is_regional_indicator(ch: char) -> bool {
    (0x1F1E6..=0x1F1FF).contains(&(ch as u32))
}

/// Recognizes bare domain names such as `mail.com.tr` as `<URL>` when the final label is an
/// ASCII alphabetic TLD of at least two characters (so version strings like `v2.4` stay `<ALPHANUM>`).
fn match_bare_url_domain(tail: &str) -> Option<usize> {
    let bytes = tail.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_alphanumeric() {
        return None;
    }
    let dom_len = match_domain_prefix(bytes, 0)?;
    let domain = &bytes[..dom_len];
    let last_dot = domain.iter().rposition(|&b| b == b'.')?;
    let tld = &domain[last_dot + 1..];
    if tld.len() < 2 || !tld.iter().all(u8::is_ascii_alphabetic) {
        return None;
    }
    // Reject immediately glued trailing email/path/word characters so `a.b@c.com` stays email.
    if dom_len < bytes.len()
        && (bytes[dom_len].is_ascii_alphanumeric() || matches!(bytes[dom_len], b'@' | b'_' | b'-'))
    {
        return None;
    }
    Some(dom_len)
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

/// Cached `icu_properties` tables used by `icu_tokenizer` to match Lucene's `ScriptIterator`,
/// `BreakIteratorWrapper`, and `DefaultICUTokenizerConfig` (`cjkAsWords = true`,
/// `myanmarAsWords = true`, as configured by OpenSearch 3.10.1).
#[derive(Clone, Copy)]
struct IcuProps {
    script_ext: ScriptWithExtensionsBorrowed<'static>,
    gc: CodePointMapDataBorrowed<'static, GeneralCategory>,
    wb: CodePointMapDataBorrowed<'static, WordBreak>,
    lb: CodePointMapDataBorrowed<'static, LineBreak>,
    gcb: CodePointMapDataBorrowed<'static, GraphemeClusterBreak>,
    emoji: CodePointSetDataBorrowed<'static>,
    ext_pict: CodePointSetDataBorrowed<'static>,
    ideographic: CodePointSetDataBorrowed<'static>,
}

impl IcuProps {
    fn new() -> Self {
        Self {
            script_ext: icu_properties::script::ScriptWithExtensions::new(),
            gc: CodePointMapData::<GeneralCategory>::new(),
            wb: CodePointMapData::<WordBreak>::new(),
            lb: CodePointMapData::<LineBreak>::new(),
            gcb: CodePointMapData::<GraphemeClusterBreak>::new(),
            emoji: CodePointSetData::new::<Emoji>(),
            ext_pict: CodePointSetData::new::<ExtendedPictographic>(),
            ideographic: CodePointSetData::new::<Ideographic>(),
        }
    }

    #[inline]
    fn is_han(self, ch: char) -> bool {
        self.script_ext.get_script_val(ch) == Script::Han
    }

    #[inline]
    fn is_hiragana(self, ch: char) -> bool {
        self.script_ext.get_script_val(ch) == Script::Hiragana
    }

    #[inline]
    fn is_katakana_wb(self, ch: char) -> bool {
        self.wb.get(ch) == WordBreak::Katakana
    }

    #[inline]
    fn is_extend(self, ch: char) -> bool {
        self.wb.get(ch) == WordBreak::Extend && !self.is_han(ch)
    }

    #[inline]
    fn is_ex_fm(self, ch: char) -> bool {
        self.is_extend(ch) || matches!(self.wb.get(ch), WordBreak::Format | WordBreak::ZWJ)
    }

    #[inline]
    fn is_complex_context(self, ch: char) -> bool {
        self.lb.get(ch) == LineBreak::ComplexContext
    }

    #[inline]
    fn is_sa_letter(self, ch: char) -> bool {
        self.is_complex_context(ch)
            && !self.is_extend(ch)
            && self.gcb.get(ch) != GraphemeClusterBreak::Control
    }

    #[inline]
    fn is_dictionary_cjk(self, ch: char) -> bool {
        is_hangul_syllable(ch)
            || matches!(
                self.script_ext.get_script_val(ch),
                Script::Han | Script::Hiragana
            )
            || self.is_katakana_wb(ch)
    }

    #[inline]
    fn is_aletter_plus(self, ch: char) -> bool {
        (self.wb.get(ch) == WordBreak::ALetter && !self.is_dictionary_cjk(ch))
            || self.is_sa_letter(ch)
    }

    #[inline]
    fn is_hebrew_letter(self, ch: char) -> bool {
        self.wb.get(ch) == WordBreak::HebrewLetter
    }

    #[inline]
    fn is_extend_num_let(self, ch: char) -> bool {
        self.wb.get(ch) == WordBreak::ExtendNumLet
    }

    #[inline]
    fn is_mid_a(self, ch: char) -> bool {
        matches!(
            self.wb.get(ch),
            WordBreak::MidLetter | WordBreak::MidNumLet | WordBreak::SingleQuote
        )
    }

    #[inline]
    fn is_combining_mark(self, ch: char) -> bool {
        matches!(
            self.gc.get(ch),
            GeneralCategory::SpacingMark
                | GeneralCategory::NonspacingMark
                | GeneralCategory::EnclosingMark
        )
    }

    #[inline]
    fn is_emoji_or_ext_pict(self, ch: char) -> bool {
        self.emoji.contains(ch) || self.ext_pict.contains(ch)
    }

    #[inline]
    fn is_emoji_segment(self, seg: &str) -> bool {
        let mut chars = seg.chars();
        let Some(first) = chars.next() else {
            return false;
        };
        if !self.is_emoji_or_ext_pict(first) {
            return false;
        }
        if matches!(first, '*' | '#' | '0'..='9' | '©' | '®' | '™' | '〰' | '〽') {
            matches!(chars.next(), Some('\u{FE0F}' | '\u{20E3}'))
        } else {
            true
        }
    }

    #[inline]
    fn wb_class(self, ch: char) -> WbClass {
        let wb = self.wb.get(ch);
        if wb == WordBreak::Numeric {
            WbClass::Numeric
        } else if wb == WordBreak::ExtendNumLet {
            WbClass::ExtendNumLet
        } else if wb == WordBreak::HebrewLetter
            || (wb == WordBreak::ALetter && !self.is_dictionary_cjk(ch))
            || self.is_sa_letter(ch)
        {
            WbClass::ALetterPlus
        } else {
            WbClass::Other
        }
    }
}

#[inline]
fn is_hangul_syllable(ch: char) -> bool {
    ('\u{AC00}'..='\u{D7A3}').contains(&ch)
}

#[inline]
fn is_common_or_inherited(script: Script) -> bool {
    script == Script::Common || script == Script::Inherited
}

/// Maps a code point's script for script-run grouping, matching Lucene `ScriptIterator(true)`.
#[inline]
fn map_script_for_run(ch: char, script_ext: ScriptWithExtensionsBorrowed<'_>) -> Script {
    let cp = ch as u32;
    if cp < 128 {
        return if ch.is_ascii_alphabetic() {
            Script::Latin
        } else {
            Script::Common
        };
    }
    if (0xFF10..=0xFF19).contains(&cp) {
        // Fullwidth digits must not enter the CJK dictionary breaker, or they get treated as
        // punctuation.
        return Script::Latin;
    }
    let sc = script_ext.get_script_val(ch);
    if matches!(sc, Script::Han | Script::Hiragana | Script::Katakana) {
        Script::Japanese
    } else {
        sc
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum RunScript {
    Other = 0,
    Japanese = 1,
    Hangul = 2,
}

impl RunScript {
    #[inline]
    fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Japanese,
            2 => Self::Hangul,
            _ => Self::Other,
        }
    }

    #[inline]
    fn from_script(sc: Script) -> Self {
        if sc == Script::Japanese {
            Self::Japanese
        } else if sc == Script::Hangul {
            Self::Hangul
        } else {
            Self::Other
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WbClass {
    Other,
    ALetterPlus,
    Numeric,
    ExtendNumLet,
}

/// Returns `(run_end_byte, run_script)` for the script run starting at `start`.
fn next_script_run(input: &str, start: usize, props: IcuProps) -> (usize, RunScript) {
    let mut script = Script::Common;
    let mut pos = start;
    for ch in input[start..].chars() {
        let sc = map_script_for_run(ch, props.script_ext);
        let compatible = script == sc
            || is_common_or_inherited(script)
            || is_common_or_inherited(sc)
            || props.script_ext.has_script(ch, script);
        if compatible || props.is_combining_mark(ch) {
            pos += ch.len_utf8();
            if is_common_or_inherited(script) && !is_common_or_inherited(sc) {
                script = sc;
            }
        } else {
            break;
        }
    }
    (pos, RunScript::from_script(script))
}

#[inline]
fn is_all_ex_fm(s: &str, props: IcuProps) -> bool {
    !s.is_empty() && s.chars().all(|c| props.is_ex_fm(c))
}

#[inline]
fn is_cr_lf_nl(ch: char, props: IcuProps) -> bool {
    matches!(
        props.wb.get(ch),
        WordBreak::CR | WordBreak::LF | WordBreak::Newline
    )
}

#[inline]
fn last_base_char(s: &str, props: IcuProps) -> Option<char> {
    s.chars().rev().find(|&c| !props.is_ex_fm(c))
}

#[inline]
fn is_mid_ex_fm_segment(s: &str, props: IcuProps) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    props.is_mid_a(first) && chars.all(|c| props.is_ex_fm(c))
}

/// Pushes one segment end offset for a non-Japanese run, merging boundaries that `icu_segmenter`
/// introduces around `LineBreak=SA` characters but Lucene's `Default.rbbi` keeps joined (WB4,
/// WB6/WB7, WB9/WB10, WB13a/WB13b, and WB3c `ZWJ × Extended_Pictographic`).
fn push_other_segment_end(
    input: &str,
    run_start: usize,
    ends: &mut Vec<usize>,
    cur_end: usize,
    props: IcuProps,
) {
    let cur_start = ends.last().copied().unwrap_or(run_start);
    let cur = &input[cur_start..cur_end];
    let Some(cur_first) = cur.chars().next() else {
        return;
    };

    if let Some(&prev_end) = ends.last() {
        let len = ends.len();
        let prev_start = if len >= 2 { ends[len - 2] } else { run_start };
        let prev = &input[prev_start..prev_end];

        // WB4: attach trailing Extend/Format/ZWJ to the preceding non-newline segment.
        if is_all_ex_fm(cur, props)
            && !is_all_ex_fm(prev, props)
            && prev.chars().next().is_some_and(|c| !is_cr_lf_nl(c, props))
        {
            ends[len - 1] = cur_end;
            return;
        }

        // WB3c: keep ZWJ + Extended_Pictographic together so status resets as in Default.rbbi.
        if prev.ends_with('\u{200D}') && props.ext_pict.contains(cur_first) {
            ends[len - 1] = cur_end;
            return;
        }

        let prev_last = prev.chars().next_back();
        let prev_base = last_base_char(prev, props);
        let prev_ends_non_sa_ex_fm =
            prev_last.is_some_and(|c| props.is_ex_fm(c) && !props.is_complex_context(c));
        let cur_is_sa = props.is_sa_letter(cur_first);
        let prev_base_is_sa = prev_base.is_some_and(|c| props.is_sa_letter(c));

        // WB4 across a non-SA Extend/Format/ZWJ before SA (e.g. U+00AD or U+2060 inside Thai).
        if prev_ends_non_sa_ex_fm && prev_base_is_sa && cur_is_sa {
            ends[len - 1] = cur_end;
            return;
        }

        // WB6/WB7 when at least one letter side is SA (e.g. "พ.ศ", "ก'ข").
        if len >= 2
            && is_mid_ex_fm_segment(prev, props)
            && (props.is_aletter_plus(cur_first) || props.is_hebrew_letter(cur_first))
        {
            let prev2_start = if len >= 3 { ends[len - 3] } else { run_start };
            let prev2 = &input[prev2_start..prev_start];
            if let Some(p2_base) = last_base_char(prev2, props)
                && (props.is_aletter_plus(p2_base) || props.is_hebrew_letter(p2_base))
                && (props.is_sa_letter(p2_base) || cur_is_sa)
            {
                ends.pop();
                let new_len = ends.len();
                ends[new_len - 1] = cur_end;
                return;
            }
        }

        // WB9/WB10/WB13a/WB13b when touching SA (do not join two SA words directly; those are
        // dictionary boundaries).
        if let Some(p_base) = prev_base
            && (prev_base_is_sa
                || cur_is_sa
                || (prev_ends_non_sa_ex_fm && props.wb_class(p_base) != WbClass::Other))
        {
            let p_cls = props.wb_class(p_base);
            let c_cls = props.wb_class(cur_first);
            let join = matches!(
                (p_cls, c_cls),
                (WbClass::ALetterPlus, WbClass::Numeric)
                    | (WbClass::Numeric, WbClass::ALetterPlus)
                    | (WbClass::ALetterPlus, WbClass::ExtendNumLet)
                    | (WbClass::Numeric, WbClass::ExtendNumLet)
                    | (WbClass::ExtendNumLet, WbClass::ExtendNumLet)
                    | (WbClass::ExtendNumLet, WbClass::ALetterPlus)
                    | (WbClass::ExtendNumLet, WbClass::Numeric)
            );
            if join && !(prev_base_is_sa && cur_is_sa) {
                ends[len - 1] = cur_end;
                return;
            }
        }
    }

    ends.push(cur_end);
}

/// Pushes segment ends for a `Japanese` (Han/Hiragana/Katakana) script run.
fn push_japanese_segment_end(
    input: &str,
    run_start: usize,
    ends: &mut Vec<usize>,
    cur_end: usize,
    props: IcuProps,
) {
    let cur_start = ends.last().copied().unwrap_or(run_start);
    let cur = &input[cur_start..cur_end];
    if let Some(&prev_end) = ends.last() {
        let len = ends.len();
        let prev_start = if len >= 2 { ends[len - 2] } else { run_start };
        let prev = &input[prev_start..prev_end];
        if is_all_ex_fm(cur, props)
            && !is_all_ex_fm(prev, props)
            && prev.chars().next().is_some_and(|c| !is_cr_lf_nl(c, props))
        {
            ends[len - 1] = cur_end;
            return;
        }
    }
    ends.push(cur_end);
}

/// Fills `ends` (in reverse order, nearest end last) for one script run `[run_start, run_end)`.
fn segment_icu_run(
    segmenter: WordSegmenterBorrowed<'static>,
    input: &str,
    run_start: usize,
    run_end: usize,
    run_script: RunScript,
    props: IcuProps,
    ends: &mut Vec<usize>,
) {
    let run = &input[run_start..run_end];
    match run_script {
        RunScript::Japanese => {
            let mut prev = run_start;
            for boundary in segmenter.segment_str(run) {
                let end = run_start + boundary;
                if end <= prev {
                    continue;
                }
                prev = end;
                push_japanese_segment_end(input, run_start, ends, end, props);
            }
        }
        RunScript::Hangul => {
            // In Lucene Default.rbbi, Hangul syllables chain only with other Hangul syllables and
            // do not attach Extend/Format/Numeric/ExtendNumLet/Jamo.
            let mut pos = run_start;
            while pos < run_end {
                let ch = input[pos..run_end].chars().next().expect("non-empty slice");
                if is_hangul_syllable(ch) {
                    pos += ch.len_utf8();
                    while pos < run_end {
                        let next_ch = input[pos..run_end].chars().next().expect("non-empty slice");
                        if is_hangul_syllable(next_ch) {
                            pos += next_ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    // Consume trailing Extend/Format/ZWJ (and WB3c ZWJ+Extended_Pictographic) so
                    // Default.rbbi rule 4/3c drops status just like Lucene.
                    let mut saw_ex_fm = false;
                    while pos < run_end {
                        let next_ch = input[pos..run_end].chars().next().expect("non-empty slice");
                        if props.is_ex_fm(next_ch) {
                            saw_ex_fm = true;
                            pos += next_ch.len_utf8();
                        } else if saw_ex_fm
                            && input[..pos].ends_with('\u{200D}')
                            && props.ext_pict.contains(next_ch)
                        {
                            pos += next_ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    ends.push(pos);
                } else {
                    let sub_start = pos;
                    while pos < run_end {
                        let next_ch = input[pos..run_end].chars().next().expect("non-empty slice");
                        if is_hangul_syllable(next_ch) {
                            break;
                        }
                        pos += next_ch.len_utf8();
                    }
                    let mut prev = sub_start;
                    for boundary in segmenter.segment_str(&input[sub_start..pos]) {
                        let end = sub_start + boundary;
                        if end <= prev {
                            continue;
                        }
                        prev = end;
                        push_other_segment_end(input, sub_start, ends, end, props);
                    }
                }
            }
        }
        RunScript::Other => {
            let mut prev = run_start;
            for boundary in segmenter.segment_str(run) {
                let end = run_start + boundary;
                if end <= prev {
                    continue;
                }
                prev = end;
                push_other_segment_end(input, run_start, ends, end, props);
            }
        }
    }
    ends.reverse();
}

/// Classifies one segmented span according to Lucene `Default.rbbi`, `BreakIteratorWrapper`, and
/// `DefaultICUTokenizerConfig` (`cjkAsWords = true`).
fn classify_icu_segment(seg: &str, run_script: RunScript, props: IcuProps) -> Option<TokenKind> {
    if seg.is_empty() {
        return None;
    }
    if props.is_emoji_segment(seg) {
        return Some(TokenKind::Emoji);
    }

    // In Lucene Default.rbbi, HangulSyllable has no trailing ExFm* allowed.
    if run_script == RunScript::Hangul && seg.chars().next().is_some_and(is_hangul_syllable) {
        return if seg.chars().all(is_hangul_syllable) {
            Some(TokenKind::Hangul)
        } else {
            None
        };
    }

    // Walk backward from the end skipping Extend/Format/ZWJ, because Default.rbbi assigns rule
    // status based on the token's ending base character.
    let mut rev = seg.chars().rev().filter(|&c| !props.is_ex_fm(c));
    let last = rev.next()?;

    // The middle dot separates words and is never a token.
    if last == '・' {
        return None;
    }

    if props.is_extend_num_let(last) {
        // A standalone '_' is status 0; "__" or "<word>_" inherits the preceding word status.
        if let Some(prev) = rev.find(|&c| !props.is_extend_num_let(c)) {
            return classify_icu_base(prev, run_script, props);
        }
        let ex_count = seg.chars().filter(|&c| props.is_extend_num_let(c)).count();
        return if ex_count >= 2 {
            Some(match run_script {
                RunScript::Hangul => TokenKind::Hangul,
                _ => TokenKind::Alphanum,
            })
        } else {
            None
        };
    }

    if props.wb.get(last) == WordBreak::SingleQuote {
        // Default.rbbi rule 7a: Hebrew_Letter ExFm* Single_Quote {200}.
        return if let Some(prev) = rev.next()
            && props.is_hebrew_letter(prev)
        {
            Some(TokenKind::Alphanum)
        } else {
            None
        };
    }

    classify_icu_base(last, run_script, props)
}

/// Checks whether a standalone CJK iteration mark (`々` or `〻`) sits next to another CJK
/// character in `input` so it matches ICU4C's CJK dictionary rule (isolated `々` is skipped,
/// while `漢々` / `々漢` / `々々` emit `<IDEOGRAPHIC>`).
#[inline]
fn is_cjk_iter_in_run(input: &str, start: usize, end: usize, props: IcuProps) -> bool {
    let is_cjk_neighbor = |c: char| {
        props.is_han(c)
            || props.is_hiragana(c)
            || props.is_katakana_wb(c)
            || matches!(c, '\u{3005}' | '\u{303B}')
    };
    input[..start]
        .chars()
        .next_back()
        .is_some_and(is_cjk_neighbor)
        || input[end..].chars().next().is_some_and(is_cjk_neighbor)
}

#[inline]
fn classify_icu_base(ch: char, run_script: RunScript, props: IcuProps) -> Option<TokenKind> {
    // CJK iteration marks (々, 〻) have Script=Han in Unicode but only emit when adjacent to
    // another CJK character (handled in `next_icu_token`).
    if matches!(ch, '\u{3005}' | '\u{303B}') {
        return None;
    }
    if props.wb.get(ch) == WordBreak::Numeric {
        return Some(TokenKind::Num);
    }
    if run_script == RunScript::Japanese
        && (props.ideographic.contains(ch)
            || props.is_han(ch)
            || props.is_hiragana(ch)
            || props.is_katakana_wb(ch))
    {
        return Some(TokenKind::Ideographic);
    }
    if props.is_katakana_wb(ch) || props.is_hiragana(ch) {
        return Some(TokenKind::Katakana);
    }
    if props.ideographic.contains(ch) && props.is_han(ch) {
        return Some(TokenKind::Ideographic);
    }
    if is_hangul_syllable(ch) {
        return Some(TokenKind::Hangul);
    }
    if props.is_hebrew_letter(ch) || props.is_aletter_plus(ch) {
        return Some(if run_script == RunScript::Hangul {
            TokenKind::Hangul
        } else {
            TokenKind::Alphanum
        });
    }
    None
}

/// Script-run + dictionary word segmentation for `icu_tokenizer`.
fn next_icu_token<'a>(
    segmenter: WordSegmenterBorrowed<'static>,
    props: IcuProps,
    input: &'a str,
    cursor: &mut TokenizerCursor,
) -> Option<TokenRef<'a>> {
    while cursor.byte_pos < input.len() {
        let start = cursor.byte_pos;
        let Some(end) = cursor.segment_ends.pop() else {
            let (run_end, run_script) = next_script_run(input, start, props);
            if run_end <= start {
                break;
            }
            cursor.state = run_script as u32;
            segment_icu_run(
                segmenter,
                input,
                start,
                run_end,
                run_script,
                props,
                &mut cursor.segment_ends,
            );
            if cursor.segment_ends.is_empty() {
                cursor.byte_pos = run_end;
            }
            continue;
        };
        cursor.byte_pos = end;
        let text = &input[start..end];
        let run_script = RunScript::from_u32(cursor.state);
        let kind = if run_script == RunScript::Japanese
            && text
                .chars()
                .rev()
                .find(|&c| !props.is_ex_fm(c))
                .is_some_and(|c| matches!(c, '\u{3005}' | '\u{303B}'))
            && (text.chars().filter(|&c| !props.is_ex_fm(c)).count() >= 2
                || is_cjk_iter_in_run(input, start, end, props))
        {
            TokenKind::Ideographic
        } else if let Some(k) = classify_icu_segment(text, run_script, props) {
            k
        } else {
            continue;
        };
        return Some(TokenRef {
            text,
            start_utf16: cursor.advance_utf16(input, start),
            end_utf16: cursor.advance_utf16(input, end),
            pos_inc: 1,
            pos_len: 1,
            kind,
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
    // Observed in OpenSearch 3.10.1: soft hyphen (U+00AD) acts as mid-word, not ignore, while
    // other format/nonspacing/enclosing marks attach to adjacent words and numbers.
    !is_thai_dict(ch)
        && ch != '\u{00AD}'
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

/// Pre-number characters observed in OpenSearch 3.10.1 `thai` (`#`, `.`, and currency symbols
/// other than `¢`).
#[inline]
fn is_thai_pre_num(ch: char) -> bool {
    use icu_properties::props::GeneralCategory as G;
    matches!(ch, '#' | '.') || (ch != '¢' && general_category(ch) == G::CurrencySymbol)
}

/// Post-number characters observed in OpenSearch 3.10.1 `thai`.
#[inline]
fn is_thai_post_num(ch: char) -> bool {
    matches!(ch, '%' | '&' | '¢' | '\u{066A}' | '\u{2030}' | '\u{2031}')
}

/// Consumes a non-Thai word run starting at `pos`, keeping trailing ignore characters attached.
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
                return Some(skip_thai_ignore(s, next_pos + ch.len_utf8()));
            }
        }
        return Some(next_pos);
    }
}

/// Consumes a non-Thai number run starting at `pos`, keeping trailing ignore characters and one
/// optional post-number symbol (`%`, `&`, `¢`, `٪`, `‰`, `‱`) attached.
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
            if is_thai_post_num(ch) {
                return Some(skip_thai_ignore(s, next_pos + ch.len_utf8()));
            }
        }
        return Some(next_pos);
    }
}

/// Matches observed OpenSearch 3.10.1 `thai` tokenizer behavior using ICU4X dictionary
/// segmentation for Thai runs and black-box-verified word/number rules for non-Thai text.
fn next_thai_token<'a>(
    segmenter: WordSegmenterBorrowed<'static>,
    input: &'a str,
    cursor: &mut TokenizerCursor,
) -> Option<TokenRef<'a>> {
    while cursor.byte_pos < input.len() {
        let start = cursor.byte_pos;
        let ch = input[start..].chars().next()?;

        if let Some(end) = cursor.segment_ends.pop() {
            cursor.byte_pos = end;
            if is_java_letter_or_digit(ch) {
                return Some(TokenRef {
                    text: &input[start..end],
                    start_utf16: cursor.advance_utf16(input, start),
                    end_utf16: cursor.advance_utf16(input, end),
                    pos_inc: 1,
                    pos_len: 1,
                    kind: TokenKind::Word,
                });
            }
            continue;
        }

        if is_thai_dict(ch) {
            let mut run_end = start + ch.len_utf8();
            while let Some(next_ch) = input[run_end..].chars().next() {
                if is_thai_dict(next_ch) || is_thai_ignore(next_ch) {
                    run_end += next_ch.len_utf8();
                } else {
                    break;
                }
            }
            // OpenSearch attaches at most one trailing paiyannoi (ฯ) or maiyamok (ๆ).
            if let Some(suffix @ ('\u{0E2F}' | '\u{0E46}')) = input[run_end..].chars().next() {
                run_end = skip_thai_ignore(input, run_end + suffix.len_utf8());
            }
            cursor.segment_ends.push(run_end);
            let run = &input[start..run_end];
            if run.chars().any(is_thai_ignore) {
                // Ignore characters (such as ZWSP) do not split Thai words in OpenSearch `thai`;
                // strip them before dictionary segmentation and map boundaries back to include
                // trailing ignore characters on the preceding segment.
                let mut stripped = String::with_capacity(run.len());
                let mut ends_map = Vec::with_capacity(run.len());
                let mut rel = 0usize;
                while rel < run.len() {
                    let c = run[rel..].chars().next().expect("non-empty slice");
                    let next_rel = rel + c.len_utf8();
                    if is_thai_ignore(c) {
                        if let Some(last) = ends_map.last_mut() {
                            *last = start + next_rel;
                        }
                    } else {
                        stripped.push(c);
                        for _ in 0..c.len_utf8() {
                            ends_map.push(start + next_rel);
                        }
                    }
                    rel = next_rel;
                }
                for boundary in segmenter.segment_str(&stripped) {
                    if boundary > 0 && boundary < stripped.len() {
                        let abs = ends_map[boundary - 1];
                        if abs > start && abs < run_end {
                            cursor.segment_ends.push(abs);
                        }
                    }
                }
            } else {
                for boundary in segmenter.segment_str(run) {
                    if boundary > 0 && start + boundary < run_end {
                        cursor.segment_ends.push(start + boundary);
                    }
                }
            }
            cursor.segment_ends[1..].reverse();
            continue;
        }

        let end = if is_thai_pre_num(ch)
            && let Some(mut p) =
                take_thai_number(input, skip_thai_ignore(input, start + ch.len_utf8()))
        {
            // Currency/`#`/`.` followed by a number consumes the number and any chained
            // `(word num)* word?` without emitting a token, matching OpenSearch 3.10.1.
            while let Some(word_end) = take_thai_word(input, p) {
                p = take_thai_number(input, word_end).unwrap_or(word_end);
            }
            p
        } else if let Some(mut p) = take_thai_word(input, start) {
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
            let mut p = skip_thai_ignore(input, start + ch.len_utf8());
            while let Some(c) = input[p..].chars().next() {
                if is_thai_kata(c) || is_thai_cjk_diacrit(c) {
                    p = skip_thai_ignore(input, p + c.len_utf8());
                } else {
                    break;
                }
            }
            p
        } else if is_thai_hira(ch) {
            let mut p = skip_thai_ignore(input, start + ch.len_utf8());
            while let Some(c) = input[p..].chars().next() {
                if is_thai_hira(c) || is_thai_cjk_diacrit(c) {
                    p = skip_thai_ignore(input, p + c.len_utf8());
                } else {
                    break;
                }
            }
            p
        } else if is_thai_kanji(ch) {
            let mut p = skip_thai_ignore(input, start + ch.len_utf8());
            while let Some(c) = input[p..].chars().next() {
                if is_thai_kanji(c) {
                    p = skip_thai_ignore(input, p + c.len_utf8());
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

/// OpenSearch 3.10.1 `thai` tokenizer: dictionary segmentation for Thai runs and matching
/// word/number boundary rules for non-Thai text.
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

/// OpenSearch 3.10.1 `icu_tokenizer` backed by `icu_segmenter::WordSegmenter` with Lucene script
/// runs and UAX #29 token classification (`cjk_as_words` and `myanmar_as_words` enabled, matching
/// OpenSearch 3.10.1).
///
/// Like OpenSearch it splits with the dictionaries. The LSTM models of ICU4X split Thai text at
/// about five times as many places differently.
#[derive(Clone, Copy)]
pub struct IcuTokenizer {
    segmenter: WordSegmenterBorrowed<'static>,
    props: IcuProps,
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
    /// Creates an `IcuTokenizer` using ICU4X dictionary word segmentation.
    #[must_use]
    pub fn new() -> Self {
        Self {
            segmenter: WordSegmenter::new_dictionary(WordBreakInvariantOptions::default()),
            props: IcuProps::new(),
        }
    }
}

impl Tokenizer for IcuTokenizer {
    fn next_token<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>> {
        next_icu_token(self.segmenter, self.props, input, cursor)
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
    fn icu_tokenizer_splits_thai_with_the_dictionary() {
        // Answer of `_analyze` of OpenSearch 3.10.1 with `analysis-icu`.
        let input = "กรุงเทพมหานครเป็นเมืองหลวง 東京・大阪";
        let tok = IcuTokenizer::new();
        let mut cursor = TokenizerCursor::new();
        tok.reset_cursor(input, &mut cursor);
        let mut got = Vec::new();
        while let Some(token) = tok.next_token(input, &mut cursor) {
            got.push(token.text);
        }
        assert_eq!(got, ["กรุงเทพมหานคร", "เป็น", "เมือง", "หลวง", "東京", "大阪"]);
    }

    fn collect_icu(input: &str) -> Vec<(&str, u32, u32, u32, &'static str)> {
        let tok = IcuTokenizer::new();
        let mut cursor = TokenizerCursor::new();
        tok.reset_cursor(input, &mut cursor);
        let mut got = Vec::new();
        let mut pos = 0u32;
        while let Some(t) = tok.next_token(input, &mut cursor) {
            got.push((t.text, t.start_utf16, t.end_utf16, pos, t.kind.as_str()));
            pos += t.pos_inc;
        }
        got
    }

    fn collect_thai(input: &str) -> Vec<(&str, u32, u32, u32)> {
        let tok = ThaiTokenizer::new();
        let mut cursor = TokenizerCursor::new();
        tok.reset_cursor(input, &mut cursor);
        let mut got = Vec::new();
        let mut pos = 0u32;
        while let Some(t) = tok.next_token(input, &mut cursor) {
            got.push((t.text, t.start_utf16, t.end_utf16, pos));
            pos += t.pos_inc;
        }
        got
    }

    #[test]
    fn icu_tokenizer_matches_opensearch_types_offsets_and_scripts() {
        // Exact answers from OpenSearch 3.10.1 `_analyze` with `analysis-icu`; only "はな" stays
        // joined due to the ICU4X vs ICU4J Japanese dictionary difference.
        assert_eq!(
            collect_icu("はな カナ 漢字 a1 ½ 🇹🇷 ประเทศ"),
            [
                ("はな", 0, 2, 0, "<IDEOGRAPHIC>"),
                ("カナ", 3, 5, 1, "<IDEOGRAPHIC>"),
                ("漢字", 6, 8, 2, "<IDEOGRAPHIC>"),
                ("a1", 9, 11, 3, "<NUM>"),
                ("🇹🇷", 14, 18, 4, "<EMOJI>"),
                ("ประเทศ", 19, 25, 5, "<ALPHANUM>"),
            ]
        );
        assert_eq!(
            collect_icu("1a 1a2 a_1 a1_ _a1 a1.2 1.2a Ⅳ"),
            [
                ("1a", 0, 2, 0, "<ALPHANUM>"),
                ("1a2", 3, 6, 1, "<NUM>"),
                ("a_1", 7, 10, 2, "<NUM>"),
                ("a1_", 11, 14, 3, "<NUM>"),
                ("_a1", 15, 18, 4, "<NUM>"),
                ("a1.2", 19, 23, 5, "<NUM>"),
                ("1.2a", 24, 28, 6, "<ALPHANUM>"),
                ("Ⅳ", 29, 30, 7, "<ALPHANUM>"),
            ]
        );
        assert_eq!(
            collect_icu("🇺🇸🇯🇵 🇹🇷🇦 #️⃣ 1️⃣ © ©️ 👨\u{200D}👩\u{200D}👧\u{200D}👦"),
            [
                ("🇺🇸", 0, 4, 0, "<EMOJI>"),
                ("🇯🇵", 4, 8, 1, "<EMOJI>"),
                ("🇹🇷", 9, 13, 2, "<EMOJI>"),
                ("🇦", 13, 15, 3, "<EMOJI>"),
                ("#️⃣", 16, 19, 4, "<EMOJI>"),
                ("1️⃣", 20, 23, 5, "<EMOJI>"),
                ("©️", 26, 28, 6, "<EMOJI>"),
                ("👨\u{200D}👩\u{200D}👧\u{200D}👦", 29, 40, 7, "<EMOJI>"),
            ]
        );
        assert_eq!(
            collect_icu(
                "พ.ศ.2567 ก123 123ก ก\u{00AD}ข ก\u{200B}ข ０１東 한글123 한_글 ㄱ123 漢々漢 々 ー ・"
            ),
            [
                ("พ.ศ", 0, 3, 0, "<ALPHANUM>"),
                ("2567", 4, 8, 1, "<NUM>"),
                ("ก123", 9, 13, 2, "<NUM>"),
                ("123ก", 14, 18, 3, "<ALPHANUM>"),
                ("ก\u{00AD}ข", 19, 22, 4, "<ALPHANUM>"),
                ("ก", 23, 24, 5, "<ALPHANUM>"),
                ("ข", 25, 26, 6, "<ALPHANUM>"),
                ("０１", 27, 29, 7, "<NUM>"),
                ("東", 29, 30, 8, "<IDEOGRAPHIC>"),
                ("한글", 31, 33, 9, "<HANGUL>"),
                ("123", 33, 36, 10, "<NUM>"),
                ("한", 37, 38, 11, "<HANGUL>"),
                ("글", 39, 40, 12, "<HANGUL>"),
                ("ㄱ123", 41, 45, 13, "<NUM>"),
                ("漢", 46, 47, 14, "<IDEOGRAPHIC>"),
                // ICU4X keeps "々漢" joined (dictionary difference vs ICU4J).
                ("々漢", 47, 49, 15, "<IDEOGRAPHIC>"),
                ("ー", 52, 53, 16, "<IDEOGRAPHIC>"),
            ]
        );
        assert_eq!(collect_icu("ー"), [("ー", 0, 1, 0, "<KATAKANA>")]);
    }

    #[test]
    fn thai_tokenizer_matches_opensearch_marks_and_numbers() {
        // Exact answers from OpenSearch 3.10.1 `_analyze` with `thai`.
        assert_eq!(
            collect_thai(
                "नमस्ते សួស្តី ສະບາຍດີ ရန်ကုန်မြို့ 1️⃣ ก\u{200B}ข ก\u{00AD}ข ₪500 ฿100\u{200B}שלום 75% 8.033% 500%% กฯๆ กๆฯ"
            ),
            [
                ("नमस्ते", 0, 6, 0),
                ("សួស្តី", 7, 13, 1),
                ("ສະບາຍດີ", 14, 21, 2),
                ("ရန်ကုန်မြို့", 22, 34, 3),
                ("1️⃣", 35, 38, 4),
                ("ก\u{200B}ข", 39, 42, 5),
                ("ก", 43, 44, 6),
                ("ข", 45, 46, 7),
                ("75%", 62, 65, 8),
                ("8.033%", 66, 72, 9),
                ("500%", 73, 77, 10),
                ("กฯ", 79, 81, 11),
                ("ๆ", 81, 82, 12),
                ("กๆ", 83, 85, 13),
                ("ฯ", 85, 86, 14),
            ]
        );
    }

    #[test]
    fn icu_tokenizer_finds_the_words_of_the_whole_text() {
        // Long runs of scripts that require dictionary segmentation, plus mixed ASCII/CJK/Thai.
        let input = "ประเทศไทยเป็นประเทศที่ตั้งอยู่ในเอเชีย log 42; 東京都は日本の首都です。 ".repeat(200);
        let tok = IcuTokenizer::new();
        let mut cursor = TokenizerCursor::new();
        tok.reset_cursor(&input, &mut cursor);
        let mut got = Vec::new();
        while let Some(token) = tok.next_token(&input, &mut cursor) {
            got.push(token.text);
        }
        assert_eq!(got.len(), 200 * 17);
        assert_eq!(
            &got[..17],
            &[
                "ประเทศไทย",
                "เป็น",
                "ประเทศ",
                "ที่",
                "ตั้ง",
                "อยู่",
                "ใน",
                "เอเชีย",
                "log",
                "42",
                "東京",
                "都",
                "は",
                "日本",
                "の",
                "首都",
                "です",
            ]
        );
    }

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
