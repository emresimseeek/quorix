//! Java `Pattern` -> Rust regex translator and bounded backtracking engine.
//!
//! Linear patterns compile to `regex::Regex` (guaranteed linear time, immune
//! to ReDoS). Patterns using possessive quantifiers, lookaround, backreferences
//! or atomic groups compile to `fancy_regex::Regex` with a per-input
//! `backtrack_limit` derived from OpenSearch's
//! `script.painless.regex.limit-factor` (default 6).

#![deny(unsafe_code)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use fancy_regex::{
    Error as FancyError, Regex as FancyRegex, RegexBuilder as FancyRegexBuilder, RuntimeError,
};
use regex::Regex as LinearRegex;

use crate::runtime_error::ScriptError;
use crate::string_utf16::PainlessString;

/// Default OpenSearch `script.painless.regex.limit-factor`.
pub const DEFAULT_REGEX_LIMIT_FACTOR: usize = 6;
/// Floor applied to the computed fancy-regex backtracking budget.
pub const DEFAULT_MIN_BACKTRACK_LIMIT: usize = 1024;

/// Java `Pattern.UNIX_LINES`.
pub const UNIX_LINES: u32 = 0x01;
/// Java `Pattern.CASE_INSENSITIVE`.
pub const CASE_INSENSITIVE: u32 = 0x02;
/// Java `Pattern.COMMENTS`.
pub const COMMENTS: u32 = 0x04;
/// Java `Pattern.MULTILINE`.
pub const MULTILINE: u32 = 0x08;
/// Java `Pattern.LITERAL`.
pub const LITERAL: u32 = 0x10;
/// Java `Pattern.DOTALL`.
pub const DOTALL: u32 = 0x20;
/// Java `Pattern.UNICODE_CASE`.
pub const UNICODE_CASE: u32 = 0x40;
/// Java `Pattern.UNICODE_CHARACTER_CLASS`.
pub const UNICODE_CHARACTER_CLASS: u32 = 0x100;

const ASCII_DIGIT_CLASS: &str = "0-9";
const ASCII_WORD_CLASS: &str = "A-Za-z0-9_";
const ASCII_SPACE_CLASS: &str = r"\x20\t\n\x0B\f\r";

/// Bounded regex configuration matching OpenSearch painless settings.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct RegexConfig {
    /// `script.painless.regex.limit-factor`.
    pub limit_factor: usize,
    /// Minimum backtracking budget for non-linear regex execution.
    pub min_backtrack_limit: usize,
}

impl Default for RegexConfig {
    fn default() -> Self {
        Self {
            limit_factor: DEFAULT_REGEX_LIMIT_FACTOR,
            min_backtrack_limit: DEFAULT_MIN_BACKTRACK_LIMIT,
        }
    }
}

impl RegexConfig {
    /// Computes the fancy-regex backtracking budget for an input of
    /// `input_utf16_len` UTF-16 code units:
    /// `(max(input_utf16_len, 1) * limit_factor).max(min_backtrack_limit)`.
    #[must_use]
    pub fn backtrack_limit_for(&self, input_utf16_len: usize) -> usize {
        input_utf16_len
            .max(1)
            .saturating_mul(self.limit_factor)
            .max(self.min_backtrack_limit)
    }
}

/// Engine selected for a translated pattern.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum RegexEngineKind {
    /// Linear-time Rust `regex` engine (no ReDoS).
    Linear,
    /// Backtracking `fancy-regex` engine with bounded backtracking.
    Fancy,
}

/// Result of translating a Java regex into Rust regex syntax.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranslatedRegex {
    /// Translated pattern accepted by the selected Rust engine.
    pub pattern: String,
    /// Engine selected based on required regex features.
    pub engine: RegexEngineKind,
}

fn global_flag_prefix(flags: u32) -> String {
    let mut enabled = String::new();
    if flags & CASE_INSENSITIVE != 0 {
        enabled.push('i');
    }
    if flags & MULTILINE != 0 {
        enabled.push('m');
    }
    if flags & DOTALL != 0 {
        enabled.push('s');
    }
    if flags & COMMENTS != 0 {
        enabled.push('x');
    }
    if enabled.is_empty() {
        String::new()
    } else {
        format!("(?{enabled})")
    }
}

fn detect_fancy(pattern: &str) -> bool {
    let chars: Vec<char> = pattern.chars().collect();
    let mut class_depth = 0usize;
    let mut class_first = false;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c == '\\' {
            let Some(&next) = chars.get(i + 1) else {
                break;
            };
            if class_depth == 0 {
                if next.is_ascii_digit() && next != '0' {
                    return true;
                }
                if next == 'k' && chars.get(i + 2) == Some(&'<') {
                    return true;
                }
            }
            i += 2;
            if class_depth > 0 {
                class_first = false;
            }
            continue;
        }
        if class_depth > 0 {
            if class_first {
                if c == '^' {
                    i += 1;
                    continue;
                }
                if c == ']' {
                    i += 1;
                    class_first = false;
                    continue;
                }
                class_first = false;
            }
            if c == '[' {
                class_depth += 1;
                class_first = true;
            } else if c == ']' {
                class_depth -= 1;
            }
            i += 1;
            continue;
        }
        match c {
            '[' => {
                class_depth = 1;
                class_first = true;
            }
            '(' => {
                if chars.get(i + 1) == Some(&'?') {
                    match chars.get(i + 2) {
                        Some('=') | Some('!') | Some('>') => return true,
                        Some('<') => {
                            if matches!(chars.get(i + 3), Some('=') | Some('!')) {
                                return true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            '*' | '+' | '?' => {
                if chars.get(i + 1) == Some(&'+') {
                    return true;
                }
            }
            '{' => {
                let mut j = i + 1;
                let mut seen_digit = false;
                let mut valid = true;
                while j < chars.len() && chars[j] != '}' {
                    let cj = chars[j];
                    if cj.is_ascii_digit() {
                        seen_digit = true;
                    } else if cj != ',' {
                        valid = false;
                        break;
                    }
                    j += 1;
                }
                if valid && seen_digit && j < chars.len() && chars.get(j + 1) == Some(&'+') {
                    return true;
                }
            }
            _ => {}
        }
        i += 1;
    }
    false
}

fn push_shorthand(
    out: &mut String,
    shorthand: char,
    unicode_class: bool,
    engine: RegexEngineKind,
    in_class: bool,
) {
    if unicode_class {
        out.push('\\');
        out.push(shorthand);
        return;
    }
    let (class_body, negated) = match shorthand {
        'd' | 'D' => (ASCII_DIGIT_CLASS, shorthand == 'D'),
        'w' | 'W' => (ASCII_WORD_CLASS, shorthand == 'W'),
        's' | 'S' => (ASCII_SPACE_CLASS, shorthand == 'S'),
        _ => {
            out.push('\\');
            out.push(shorthand);
            return;
        }
    };
    if in_class {
        if negated {
            out.push_str("[^");
            out.push_str(class_body);
            out.push(']');
        } else {
            out.push_str(class_body);
        }
        return;
    }
    match engine {
        RegexEngineKind::Linear => {
            if !negated {
                out.push_str("(?-u:\\");
                out.push(shorthand);
                out.push(')');
                return;
            }
        }
        RegexEngineKind::Fancy => {}
    }
    if negated {
        out.push_str("[^");
        out.push_str(class_body);
        out.push(']');
    } else {
        out.push('[');
        out.push_str(class_body);
        out.push(']');
    }
}

fn translate_body(
    pattern: &str,
    flags: u32,
    engine: RegexEngineKind,
) -> Result<String, ScriptError> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut out = String::with_capacity(pattern.len() + 16);
    let mut unicode_class = flags & UNICODE_CHARACTER_CLASS != 0;
    let mut class_depth = 0usize;
    let mut class_first = false;
    let mut group_states: Vec<bool> = Vec::new();
    let mut i = 0usize;

    while i < chars.len() {
        let c = chars[i];
        if class_depth > 0 {
            if c == '\\' {
                let Some(&next) = chars.get(i + 1) else {
                    return Err(ScriptError::IllegalArgument);
                };
                if matches!(next, 'd' | 'w' | 's' | 'D' | 'W' | 'S') {
                    push_shorthand(&mut out, next, unicode_class, engine, true);
                } else if next == 'Q' {
                    i += 2;
                    let mut literal = String::new();
                    while i < chars.len() {
                        if chars[i] == '\\' && chars.get(i + 1) == Some(&'E') {
                            i += 2;
                            break;
                        }
                        literal.push(chars[i]);
                        i += 1;
                    }
                    for ch in literal.chars() {
                        if matches!(ch, '\\' | ']' | '[' | '-' | '^') {
                            out.push('\\');
                        }
                        out.push(ch);
                    }
                    class_first = false;
                    continue;
                } else {
                    out.push('\\');
                    out.push(next);
                }
                i += 2;
                class_first = false;
                continue;
            }
            if class_first {
                if c == '^' {
                    out.push('^');
                    i += 1;
                    continue;
                }
                if c == ']' {
                    out.push('\\');
                    out.push(']');
                    i += 1;
                    class_first = false;
                    continue;
                }
                class_first = false;
            }
            if c == '[' {
                class_depth += 1;
                class_first = true;
                out.push('[');
                i += 1;
                continue;
            }
            if c == ']' {
                class_depth -= 1;
                out.push(']');
                i += 1;
                continue;
            }
            out.push(c);
            i += 1;
            continue;
        }

        if c == '\\' {
            let Some(&next) = chars.get(i + 1) else {
                return Err(ScriptError::IllegalArgument);
            };
            if matches!(next, 'd' | 'w' | 's' | 'D' | 'W' | 'S') {
                push_shorthand(&mut out, next, unicode_class, engine, false);
                i += 2;
                continue;
            }
            if next == 'Q' {
                i += 2;
                let mut literal = String::new();
                while i < chars.len() {
                    if chars[i] == '\\' && chars.get(i + 1) == Some(&'E') {
                        i += 2;
                        break;
                    }
                    literal.push(chars[i]);
                    i += 1;
                }
                out.push_str(&regex::escape(&literal));
                continue;
            }
            out.push('\\');
            out.push(next);
            i += 2;
            continue;
        }

        if c == '[' {
            class_depth = 1;
            class_first = true;
            out.push('[');
            i += 1;
            continue;
        }

        if c == ')' {
            if let Some(previous) = group_states.pop() {
                unicode_class = previous;
            }
            out.push(')');
            i += 1;
            continue;
        }

        if c == '(' {
            if chars.get(i + 1) != Some(&'?') {
                group_states.push(unicode_class);
                out.push('(');
                i += 1;
                continue;
            }
            let Some(&kind) = chars.get(i + 2) else {
                group_states.push(unicode_class);
                out.push_str("(?");
                i += 2;
                continue;
            };
            match kind {
                ':' | '=' | '!' | '>' => {
                    group_states.push(unicode_class);
                    out.push_str("(?");
                    out.push(kind);
                    i += 3;
                    continue;
                }
                '<' => {
                    if matches!(chars.get(i + 3), Some('=') | Some('!')) {
                        group_states.push(unicode_class);
                        out.push_str("(?<");
                        out.push(chars[i + 3]);
                        i += 4;
                        continue;
                    }
                    group_states.push(unicode_class);
                    out.push_str("(?<");
                    i += 3;
                    continue;
                }
                '#' => {
                    let mut j = i + 3;
                    while j < chars.len() && chars[j] != ')' {
                        j += 1;
                    }
                    i = if j < chars.len() { j + 1 } else { chars.len() };
                    continue;
                }
                _ => {
                    let old_unicode = unicode_class;
                    let mut j = i + 2;
                    let mut enabling = true;
                    let mut saw_minus = false;
                    let mut saw_flag = false;
                    let mut enable_out = String::new();
                    let mut disable_out = String::new();
                    let mut new_unicode = unicode_class;
                    let mut parsed = false;
                    while j < chars.len() {
                        let fc = chars[j];
                        if fc == '-' && !saw_minus {
                            saw_minus = true;
                            enabling = false;
                            j += 1;
                            continue;
                        }
                        if matches!(fc, 'i' | 'd' | 'm' | 's' | 'u' | 'x' | 'U') {
                            saw_flag = true;
                            match fc {
                                'i' | 'm' | 's' | 'x' => {
                                    if enabling {
                                        enable_out.push(fc);
                                    } else {
                                        disable_out.push(fc);
                                    }
                                }
                                'd' | 'u' => {}
                                'U' => {
                                    new_unicode = enabling;
                                }
                                _ => {}
                            }
                            j += 1;
                            continue;
                        }
                        if (fc == ')' || fc == ':') && saw_flag {
                            parsed = true;
                            let delimiter = fc;
                            if delimiter == ')' {
                                unicode_class = new_unicode;
                                if !enable_out.is_empty() || !disable_out.is_empty() {
                                    out.push_str("(?");
                                    out.push_str(&enable_out);
                                    if !disable_out.is_empty() {
                                        out.push('-');
                                        out.push_str(&disable_out);
                                    }
                                    out.push(')');
                                }
                                i = j + 1;
                            } else {
                                group_states.push(old_unicode);
                                unicode_class = new_unicode;
                                out.push_str("(?");
                                out.push_str(&enable_out);
                                if !disable_out.is_empty() {
                                    out.push('-');
                                    out.push_str(&disable_out);
                                }
                                out.push(':');
                                i = j + 1;
                            }
                            break;
                        }
                        break;
                    }
                    if parsed {
                        continue;
                    }
                    group_states.push(old_unicode);
                    out.push('(');
                    i += 1;
                    continue;
                }
            }
        }

        out.push(c);
        i += 1;
    }
    Ok(out)
}

/// Translates a Java `Pattern` regex into Rust regex syntax.
///
/// - Injects ASCII `\d`/`\w`/`\s` (and complements) as `(?-u:\d)` on the
///   linear engine (or explicit ASCII classes where inline unicode disabling is
///   unsupported, matching Java's default `Pattern` behavior) unless
///   `UNICODE_CHARACTER_CLASS` / `(?U)` is active.
/// - Preserves `CASE_INSENSITIVE`, `MULTILINE`, `DOTALL`, `COMMENTS`,
///   `UNIX_LINES`, `LITERAL`, and Java `(?i/d/m/s/u/x/U)` inline flag groups.
/// - Keeps Java character-class intersections (`[a-z&&[^bc]]`, nested classes)
///   in the set-operation syntax supported by both Rust engines.
/// - Routes lookaround, backreferences, possessive quantifiers and atomic
///   groups to the bounded `fancy-regex` engine.
pub fn translate_java_regex(pattern: &str, flags: u32) -> Result<TranslatedRegex, ScriptError> {
    if flags & LITERAL != 0 {
        let mut out = String::new();
        if flags & CASE_INSENSITIVE != 0 {
            out.push_str("(?i)");
        }
        out.push_str(&regex::escape(pattern));
        return Ok(TranslatedRegex {
            pattern: out,
            engine: RegexEngineKind::Linear,
        });
    }
    let engine = if detect_fancy(pattern) {
        RegexEngineKind::Fancy
    } else {
        RegexEngineKind::Linear
    };
    let prefix = global_flag_prefix(flags);
    let body = translate_body(pattern, flags, engine)?;
    Ok(TranslatedRegex {
        pattern: format!("{prefix}{body}"),
        engine,
    })
}

type CaptureSpans = Vec<Option<(usize, usize)>>;

struct LinearRegexes {
    normal: LinearRegex,
    full: LinearRegex,
    looking_at: LinearRegex,
}

/// A compiled Java-compatible regex pattern.
pub struct CompiledPattern {
    source: String,
    flags: u32,
    config: RegexConfig,
    translated: TranslatedRegex,
    full_pattern: String,
    looking_at_pattern: String,
    linear: Option<LinearRegexes>,
    captures_len: usize,
    group_names: HashMap<String, usize>,
}

/// Patterns that a thread keeps, and the longest source that is kept.
const KEPT_PATTERNS: usize = 16;
const KEPT_SOURCE_MAX: usize = 1024;

thread_local! {
    static PATTERNS: RefCell<Vec<Arc<CompiledPattern>>> = const { RefCell::new(Vec::new()) };
}

/// Compiles `source` with the default limits, or takes it from the last patterns of this thread:
/// a script runs once per document and mostly with the same pattern.
pub(crate) fn cached_pattern(
    source: &str,
    flags: u32,
) -> Result<Arc<CompiledPattern>, ScriptError> {
    let kept = PATTERNS.with_borrow_mut(|patterns| {
        let at = patterns
            .iter()
            .position(|p| p.flags == flags && p.source == source)?;
        // The newest stands at the end.
        let pattern = patterns.remove(at);
        patterns.push(Arc::clone(&pattern));
        Some(pattern)
    });
    if let Some(pattern) = kept {
        return Ok(pattern);
    }
    let pattern = Arc::new(CompiledPattern::compile(
        source,
        flags,
        RegexConfig::default(),
    )?);
    if source.len() <= KEPT_SOURCE_MAX {
        PATTERNS.with_borrow_mut(|patterns| {
            if patterns.len() == KEPT_PATTERNS {
                patterns.remove(0);
            }
            patterns.push(Arc::clone(&pattern));
        });
    }
    Ok(pattern)
}

impl CompiledPattern {
    /// Compiles a Java regex pattern with the given Java `Pattern` flags and
    /// bounded backtracking configuration.
    pub fn compile(pattern: &str, flags: u32, config: RegexConfig) -> Result<Self, ScriptError> {
        let translated = translate_java_regex(pattern, flags)?;
        let full_pattern = format!(r"\A(?:{})\z", translated.pattern);
        let looking_at_pattern = format!(r"\A(?:{})", translated.pattern);
        let (linear, captures_len, group_names) = match translated.engine {
            RegexEngineKind::Linear => {
                let normal = LinearRegex::new(&translated.pattern).map_err(map_linear_compile)?;
                let full = LinearRegex::new(&full_pattern).map_err(map_linear_compile)?;
                let looking_at =
                    LinearRegex::new(&looking_at_pattern).map_err(map_linear_compile)?;
                let captures_len = normal.captures_len();
                let mut group_names = HashMap::new();
                for (index, name) in normal.capture_names().enumerate() {
                    if let Some(name) = name {
                        group_names.insert(name.to_owned(), index);
                    }
                }
                (
                    Some(LinearRegexes {
                        normal,
                        full,
                        looking_at,
                    }),
                    captures_len,
                    group_names,
                )
            }
            RegexEngineKind::Fancy => {
                let mut builder = FancyRegexBuilder::new(&translated.pattern);
                builder.backtrack_limit(config.min_backtrack_limit.max(1));
                let compiled = builder.build().map_err(map_fancy_compile)?;
                let captures_len = compiled.captures_len();
                let mut group_names = HashMap::new();
                for (index, name) in compiled.capture_names().enumerate() {
                    if let Some(name) = name {
                        group_names.insert(name.to_owned(), index);
                    }
                }
                (None, captures_len, group_names)
            }
        };
        Ok(Self {
            source: pattern.to_owned(),
            flags,
            config,
            translated,
            full_pattern,
            looking_at_pattern,
            linear,
            captures_len,
            group_names,
        })
    }

    /// Original Java pattern source.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Java `Pattern` flags used to compile this pattern.
    #[must_use]
    pub const fn flags(&self) -> u32 {
        self.flags
    }

    /// Bounded regex configuration.
    #[must_use]
    pub const fn config(&self) -> RegexConfig {
        self.config
    }

    /// Translation result and selected engine.
    #[must_use]
    pub fn translated(&self) -> &TranslatedRegex {
        &self.translated
    }

    /// Selected engine kind.
    #[must_use]
    pub const fn engine(&self) -> RegexEngineKind {
        self.translated.engine
    }

    /// Translated pattern accepted by the selected engine.
    #[must_use]
    pub fn translated_pattern(&self) -> &str {
        &self.translated.pattern
    }

    /// Number of capture groups including the implicit whole-match group 0.
    #[must_use]
    pub const fn captures_len(&self) -> usize {
        self.captures_len
    }

    /// Java `Matcher.groupCount()`: capturing groups excluding group 0.
    #[must_use]
    pub const fn group_count(&self) -> usize {
        self.captures_len.saturating_sub(1)
    }

    /// Named capture group map.
    #[must_use]
    pub fn group_names(&self) -> &HashMap<String, usize> {
        &self.group_names
    }

    /// Creates a stateful matcher over `input`.
    #[must_use]
    pub fn matcher<'a>(&'a self, input: &'a str) -> PainlessMatcher<'a> {
        PainlessMatcher {
            pattern: self,
            input,
            utf16: PainlessString::new(input),
            next_search_utf16: 0,
            matched: false,
            spans: Vec::new(),
            fancy_normal: None,
            fancy_full: None,
            fancy_looking_at: None,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum MatchMode {
    Normal,
    Full,
    LookingAt,
}

/// Stateful Java `Matcher`-compatible matcher with UTF-16 offsets.
pub struct PainlessMatcher<'a> {
    pattern: &'a CompiledPattern,
    input: &'a str,
    utf16: PainlessString<'a>,
    next_search_utf16: usize,
    matched: bool,
    spans: CaptureSpans,
    fancy_normal: Option<FancyRegex>,
    fancy_full: Option<FancyRegex>,
    fancy_looking_at: Option<FancyRegex>,
}

impl<'a> PainlessMatcher<'a> {
    fn clear_match(&mut self) {
        self.matched = false;
        self.spans.clear();
    }

    fn next_char_boundary_utf16(&self, index_utf16: usize) -> usize {
        let len = self.utf16.utf16_len();
        if index_utf16 >= len {
            return len.saturating_add(1);
        }
        let Ok(byte) = self.utf16.utf16_offset_to_utf8_byte(index_utf16) else {
            return index_utf16.saturating_add(1);
        };
        let char_len = self
            .input
            .get(byte..)
            .and_then(|rest| rest.chars().next())
            .map_or(1, char::len_utf16);
        index_utf16.saturating_add(char_len)
    }

    fn search_at(
        &mut self,
        byte_start: usize,
        mode: MatchMode,
    ) -> Result<Option<CaptureSpans>, ScriptError> {
        if let Some(linear) = self.pattern.linear.as_ref() {
            let regex = match mode {
                MatchMode::Normal => &linear.normal,
                MatchMode::Full => &linear.full,
                MatchMode::LookingAt => &linear.looking_at,
            };
            let captures = match mode {
                MatchMode::Normal => regex.captures_at(self.input, byte_start),
                MatchMode::Full | MatchMode::LookingAt => regex.captures(self.input),
            };
            return Ok(captures.map(|captures| {
                captures
                    .iter()
                    .map(|matched| matched.map(|m| (m.start(), m.end())))
                    .collect()
            }));
        }

        let input_utf16_len = self.utf16.utf16_len();
        let limit = self.pattern.config.backtrack_limit_for(input_utf16_len);
        let pattern_text: &str = match mode {
            MatchMode::Normal => &self.pattern.translated.pattern,
            MatchMode::Full => &self.pattern.full_pattern,
            MatchMode::LookingAt => &self.pattern.looking_at_pattern,
        };
        let slot = match mode {
            MatchMode::Normal => &mut self.fancy_normal,
            MatchMode::Full => &mut self.fancy_full,
            MatchMode::LookingAt => &mut self.fancy_looking_at,
        };
        if slot.is_none() {
            let mut builder = FancyRegexBuilder::new(pattern_text);
            builder.backtrack_limit(limit);
            let compiled = builder.build().map_err(map_fancy_compile)?;
            *slot = Some(compiled);
        }
        let regex = slot.as_ref().ok_or(ScriptError::IllegalState)?;
        let captures_result = match mode {
            MatchMode::Normal => regex.captures_from_pos(self.input, byte_start),
            MatchMode::Full | MatchMode::LookingAt => regex.captures(self.input),
        };
        let captures = captures_result.map_err(map_fancy_error)?;
        Ok(captures.map(|captures| {
            (0..captures.len())
                .map(|index| captures.get(index).map(|m| (m.start(), m.end())))
                .collect()
        }))
    }

    fn execute_search(&mut self, start_utf16: usize, mode: MatchMode) -> Result<bool, ScriptError> {
        let len = self.utf16.utf16_len();
        if start_utf16 > len {
            self.clear_match();
            self.next_search_utf16 = len.saturating_add(1);
            return Ok(false);
        }
        let byte_start = self.utf16.utf16_offset_to_utf8_byte_ceil(start_utf16)?;
        let found = self.search_at(byte_start, mode)?;
        let Some(spans) = found else {
            self.clear_match();
            self.next_search_utf16 = len.saturating_add(1);
            return Ok(false);
        };
        let (start_byte, end_byte) = spans
            .first()
            .copied()
            .flatten()
            .ok_or(ScriptError::IllegalState)?;
        let end_match_utf16 = self.utf16.utf8_byte_to_utf16_offset(end_byte);
        self.spans = spans;
        self.matched = true;
        self.next_search_utf16 = if start_byte == end_byte {
            self.next_char_boundary_utf16(end_match_utf16)
        } else {
            end_match_utf16
        };
        Ok(true)
    }

    /// Java `Matcher.find()`: advances to the next match.
    pub fn find(&mut self) -> Result<bool, ScriptError> {
        let start = self.next_search_utf16;
        self.execute_search(start, MatchMode::Normal)
    }

    /// Java `Matcher.find(int start)`: finds the first match at or after
    /// `start_utf16`.
    pub fn find_from(&mut self, start_utf16: usize) -> Result<bool, ScriptError> {
        self.execute_search(start_utf16, MatchMode::Normal)
    }

    /// Java `Matcher.matches()` / Painless `==~`: full-input match.
    pub fn matches(&mut self) -> Result<bool, ScriptError> {
        self.execute_search(0, MatchMode::Full)
    }

    /// Java `Matcher.lookingAt()`: anchored `\A` match at offset 0.
    pub fn looking_at(&mut self) -> Result<bool, ScriptError> {
        self.execute_search(0, MatchMode::LookingAt)
    }

    /// Resets matcher state so the next `find()` scans from offset 0.
    pub fn reset(&mut self) {
        self.next_search_utf16 = 0;
        self.clear_match();
    }

    /// Java `Matcher.groupCount()`.
    #[must_use]
    pub const fn group_count(&self) -> usize {
        self.pattern.group_count()
    }

    /// Returns capturing group `index` for the current match.
    pub fn group(&self, index: usize) -> Result<Option<&'a str>, ScriptError> {
        if index >= self.pattern.captures_len {
            return Err(ScriptError::IndexOutOfBounds);
        }
        if !self.matched {
            return Ok(None);
        }
        let Some(span) = self.spans.get(index).copied().flatten() else {
            return Ok(None);
        };
        let input: &'a str = self.input;
        Ok(input.get(span.0..span.1))
    }

    /// Java `Matcher.group()` (whole match, group 0).
    pub fn group_zero(&self) -> Result<Option<&'a str>, ScriptError> {
        self.group(0)
    }

    /// OpenSearch 3.10.1 `Matcher.namedGroup(String)`.
    pub fn named_group(&self, name: &str) -> Result<Option<&'a str>, ScriptError> {
        let index = self
            .pattern
            .group_names
            .get(name)
            .copied()
            .ok_or(ScriptError::IllegalArgument)?;
        self.group(index)
    }

    /// UTF-16 start offset of the current whole match (0 when unmatched).
    #[must_use]
    pub fn start(&self) -> usize {
        if !self.matched {
            return 0;
        }
        self.spans
            .first()
            .copied()
            .flatten()
            .map_or(0, |(start, _)| self.utf16.utf8_byte_to_utf16_offset(start))
    }

    /// UTF-16 end offset of the current whole match (0 when unmatched).
    #[must_use]
    pub fn end(&self) -> usize {
        if !self.matched {
            return 0;
        }
        self.spans
            .first()
            .copied()
            .flatten()
            .map_or(0, |(_, end)| self.utf16.utf8_byte_to_utf16_offset(end))
    }

    /// UTF-16 start offset of capturing group `index`.
    pub fn start_group(&self, index: usize) -> Result<Option<usize>, ScriptError> {
        if index >= self.pattern.captures_len {
            return Err(ScriptError::IndexOutOfBounds);
        }
        if !self.matched {
            return Ok(None);
        }
        Ok(self
            .spans
            .get(index)
            .copied()
            .flatten()
            .map(|(start, _)| self.utf16.utf8_byte_to_utf16_offset(start)))
    }

    /// UTF-16 end offset of capturing group `index`.
    pub fn end_group(&self, index: usize) -> Result<Option<usize>, ScriptError> {
        if index >= self.pattern.captures_len {
            return Err(ScriptError::IndexOutOfBounds);
        }
        if !self.matched {
            return Ok(None);
        }
        Ok(self
            .spans
            .get(index)
            .copied()
            .flatten()
            .map(|(_, end)| self.utf16.utf8_byte_to_utf16_offset(end)))
    }

    /// Java `Matcher.start()`/`end()` pair as UTF-16 offsets.
    #[must_use]
    pub fn span(&self) -> (usize, usize) {
        (self.start(), self.end())
    }

    /// UTF-8 byte span of the current whole match (used by `String.split`).
    pub(crate) fn match_span_bytes(&self) -> Option<(usize, usize)> {
        if !self.matched {
            return None;
        }
        self.spans.first().copied().flatten()
    }

    /// Java `Matcher.replaceAll(String)`: replaces every match; resets the
    /// matcher first.
    pub fn replace_all(&mut self, replacement: &str) -> Result<String, ScriptError> {
        self.reset();
        let mut out = String::with_capacity(self.input.len());
        let mut last_end = 0usize;
        while self.find()? {
            let Some(Some((start, end))) = self.spans.first().copied() else {
                continue;
            };
            out.push_str(&self.input[last_end..start]);
            let expanded = expand_replacement(
                self.input,
                &self.spans,
                &self.pattern.group_names,
                replacement,
            )?;
            out.push_str(&expanded);
            last_end = end;
        }
        out.push_str(&self.input[last_end..]);
        Ok(out)
    }

    /// Java `Matcher.replaceFirst(String)`: replaces only the first match.
    pub fn replace_first(&mut self, replacement: &str) -> Result<String, ScriptError> {
        self.reset();
        if !self.find()? {
            return Ok(self.input.to_owned());
        }
        let Some(Some((start, end))) = self.spans.first().copied() else {
            return Ok(self.input.to_owned());
        };
        let expanded = expand_replacement(
            self.input,
            &self.spans,
            &self.pattern.group_names,
            replacement,
        )?;
        let mut out = String::with_capacity(self.input.len() + expanded.len());
        out.push_str(&self.input[..start]);
        out.push_str(&expanded);
        out.push_str(&self.input[end..]);
        Ok(out)
    }
}

fn expand_replacement(
    input: &str,
    spans: &[Option<(usize, usize)>],
    names: &HashMap<String, usize>,
    replacement: &str,
) -> Result<String, ScriptError> {
    let group_count = spans.len().saturating_sub(1);
    let chars: Vec<char> = replacement.chars().collect();
    let mut out = String::with_capacity(replacement.len() + 16);
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        match c {
            '\\' => {
                let Some(&next) = chars.get(i + 1) else {
                    return Err(ScriptError::IllegalArgument);
                };
                out.push(next);
                i += 2;
            }
            '$' => {
                let Some(&next) = chars.get(i + 1) else {
                    return Err(ScriptError::IllegalArgument);
                };
                if next.is_ascii_digit() {
                    let mut value = usize::from(next as u8 - b'0');
                    i += 2;
                    if value > group_count {
                        return Err(ScriptError::IllegalArgument);
                    }
                    while let Some(&digit) = chars.get(i) {
                        if !digit.is_ascii_digit() {
                            break;
                        }
                        let candidate = value * 10 + usize::from(digit as u8 - b'0');
                        if candidate > group_count {
                            break;
                        }
                        value = candidate;
                        i += 1;
                    }
                    if let Some(Some((start, end))) = spans.get(value).copied() {
                        out.push_str(&input[start..end]);
                    }
                } else if next == '{' {
                    let mut j = i + 2;
                    let mut name = String::new();
                    let mut closed = false;
                    while j < chars.len() {
                        if chars[j] == '}' {
                            closed = true;
                            break;
                        }
                        name.push(chars[j]);
                        j += 1;
                    }
                    if !closed {
                        return Err(ScriptError::IllegalArgument);
                    }
                    let index = names
                        .get(&name)
                        .copied()
                        .ok_or(ScriptError::IllegalArgument)?;
                    if let Some(Some((start, end))) = spans.get(index).copied() {
                        out.push_str(&input[start..end]);
                    }
                    i = j + 1;
                } else {
                    return Err(ScriptError::IllegalArgument);
                }
            }
            _ => {
                out.push(c);
                i += 1;
            }
        }
    }
    Ok(out)
}

fn map_linear_compile(_error: regex::Error) -> ScriptError {
    ScriptError::IllegalArgument
}

fn map_fancy_compile(_error: FancyError) -> ScriptError {
    ScriptError::IllegalArgument
}

fn map_fancy_error(error: FancyError) -> ScriptError {
    match error {
        FancyError::RuntimeError(RuntimeError::BacktrackLimitExceeded)
        | FancyError::RuntimeError(RuntimeError::StackOverflow) => ScriptError::RegexLimitExceeded,
        FancyError::RuntimeError(_) => ScriptError::RegexLimitExceeded,
        _ => ScriptError::IllegalArgument,
    }
}
