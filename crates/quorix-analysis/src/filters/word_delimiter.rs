//! `word_delimiter`, `word_delimiter_graph`, and `flatten_graph` token filters.

use std::collections::{BTreeMap, HashSet};

use icu_properties::CodePointMapData;
use icu_properties::props::GeneralCategory;

use crate::pipeline::{TokenBuffer, TokenEmitter, TokenFilter};
use crate::token::{TokenKind, TokenRef};

/// Character category flags matching Lucene's `WordDelimiterIterator`.
pub const LOWER: u8 = 0x01;
/// Uppercase letter category.
pub const UPPER: u8 = 0x02;
/// Numeric digit category.
pub const DIGIT: u8 = 0x04;
/// Subword delimiter category (punctuation, symbols, whitespace).
pub const SUBWORD_DELIM: u8 = 0x08;
/// Alpha mask (`LOWER | UPPER`).
pub const ALPHA: u8 = LOWER | UPPER;
/// Alphanumeric mask (`ALPHA | DIGIT`).
pub const ALPHANUM: u8 = ALPHA | DIGIT;

/// Configuration flags for [`WordDelimiterFilter`] and [`WordDelimiterGraphFilter`].
#[derive(Debug, Clone)]
pub struct WordDelimiterConfig {
    /// Emit individual word parts (`PowerShot` -> `Power`, `Shot`).
    pub generate_word_parts: bool,
    /// Emit individual number parts (`500-42` -> `500`, `42`).
    pub generate_number_parts: bool,
    /// Concatenate adjacent word parts (`wi-fi` -> `wifi`).
    pub catenate_words: bool,
    /// Concatenate adjacent number parts (`500-42` -> `50042`).
    pub catenate_numbers: bool,
    /// Concatenate all adjacent alphanumeric parts (`wi-fi-4000` -> `wifi4000`).
    pub catenate_all: bool,
    /// Split on lowercase-to-uppercase transitions (`PowerShot` -> `Power`, `Shot`).
    pub split_on_case_change: bool,
    /// Split on letter-to-number transitions (`j2se` -> `j`, `2`, `se`).
    pub split_on_numerics: bool,
    /// Emit the original unsplit token alongside generated parts.
    pub preserve_original: bool,
    /// Strip trailing English possessive `'s` / `'S`.
    pub stem_english_possessive: bool,
    /// Exact words exempted from splitting/stemming.
    pub protected_words: HashSet<String>,
    /// Optional per-character category override table.
    pub type_table: BTreeMap<char, u8>,
    /// Give parts their own offsets (graph filter only); otherwise they span the whole token.
    pub adjust_offsets: bool,
    /// Pass tokens marked as keywords through unchanged.
    pub ignore_keywords: bool,
}

impl Default for WordDelimiterConfig {
    fn default() -> Self {
        Self {
            generate_word_parts: true,
            generate_number_parts: true,
            catenate_words: false,
            catenate_numbers: false,
            catenate_all: false,
            split_on_case_change: true,
            split_on_numerics: true,
            preserve_original: false,
            stem_english_possessive: true,
            protected_words: HashSet::new(),
            type_table: BTreeMap::new(),
            adjust_offsets: true,
            ignore_keywords: false,
        }
    }
}

const DONE: isize = -1;

/// Lucene's `WordDelimiterIterator.getType` for one UTF-16 code unit.
fn java_char_type(unit: u16) -> u8 {
    if (0xD800..=0xDFFF).contains(&unit) {
        // surrogates are never split
        return ALPHANUM;
    }
    let Some(ch) = char::from_u32(u32::from(unit)) else {
        return SUBWORD_DELIM;
    };
    match CodePointMapData::<GeneralCategory>::new().get(ch) {
        GeneralCategory::UppercaseLetter => UPPER,
        GeneralCategory::LowercaseLetter => LOWER,
        GeneralCategory::TitlecaseLetter
        | GeneralCategory::ModifierLetter
        | GeneralCategory::OtherLetter
        | GeneralCategory::NonspacingMark
        | GeneralCategory::EnclosingMark
        | GeneralCategory::SpacingMark => ALPHA,
        GeneralCategory::DecimalNumber
        | GeneralCategory::LetterNumber
        | GeneralCategory::OtherNumber => DIGIT,
        _ => SUBWORD_DELIM,
    }
}

/// The 256 entry table Lucene uses when no `type_table` is configured, or the table built from a
/// configured `type_table`.
fn build_type_table(overrides: &BTreeMap<char, u8>) -> Vec<u8> {
    if overrides.is_empty() {
        return (0u32..256)
            .map(|i| {
                let ch = char::from_u32(i).unwrap_or('\0');
                if ch.is_lowercase() {
                    LOWER
                } else if ch.is_uppercase() {
                    UPPER
                } else if ch.is_ascii_digit() {
                    DIGIT
                } else {
                    SUBWORD_DELIM
                }
            })
            .collect();
    }
    let last = overrides
        .keys()
        .map(|&c| u32::from(c).min(0xFFFF))
        .max()
        .unwrap_or(0) as usize;
    let mut table: Vec<u8> = (0..(last + 1).max(256))
        .map(|i| java_char_type(i as u16))
        .collect();
    for (&ch, &ty) in overrides {
        if let Some(slot) = table.get_mut(u32::from(ch) as usize) {
            *slot = ty;
        }
    }
    table
}

const fn is_delim(ty: u8) -> bool {
    ty & SUBWORD_DELIM != 0
}
const fn is_alpha(ty: u8) -> bool {
    ty & ALPHA != 0
}
const fn is_digit(ty: u8) -> bool {
    ty & DIGIT != 0
}
const fn is_upper(ty: u8) -> bool {
    ty & UPPER != 0
}

/// Port of Lucene's `WordDelimiterIterator`.
struct WdIterator<'a> {
    text: &'a [u16],
    table: &'a [u8],
    split_on_case_change: bool,
    split_on_numerics: bool,
    stem_english_possessive: bool,
    start_bounds: isize,
    end_bounds: isize,
    current: isize,
    end: isize,
    has_final_possessive: bool,
    skip_possessive: bool,
}

impl<'a> WdIterator<'a> {
    fn new(text: &'a [u16], table: &'a [u8], cfg: &WordDelimiterConfig) -> Self {
        let mut it = Self {
            text,
            table,
            split_on_case_change: cfg.split_on_case_change,
            split_on_numerics: cfg.split_on_numerics,
            stem_english_possessive: cfg.stem_english_possessive,
            start_bounds: 0,
            end_bounds: text.len() as isize,
            current: 0,
            end: 0,
            has_final_possessive: false,
            skip_possessive: false,
        };
        it.set_bounds();
        it
    }

    fn char_type(&self, pos: isize) -> u8 {
        let unit = self.text[pos as usize];
        self.table
            .get(usize::from(unit))
            .copied()
            .unwrap_or_else(|| java_char_type(unit))
    }

    fn set_bounds(&mut self) {
        let length = self.text.len() as isize;
        while self.start_bounds < length && is_delim(self.char_type(self.start_bounds)) {
            self.start_bounds += 1;
        }
        while self.end_bounds > self.start_bounds && is_delim(self.char_type(self.end_bounds - 1)) {
            self.end_bounds -= 1;
        }
        if self.ends_with_possessive(self.end_bounds) {
            self.has_final_possessive = true;
        }
        self.current = self.start_bounds;
    }

    fn ends_with_possessive(&self, pos: isize) -> bool {
        self.stem_english_possessive
            && pos > 2
            && self.text[(pos - 2) as usize] == u16::from(b'\'')
            && matches!(self.text[(pos - 1) as usize], 0x73 | 0x53)
            && is_alpha(self.char_type(pos - 3))
            && (pos == self.end_bounds || is_delim(self.char_type(pos)))
    }

    fn is_break(&self, last_type: u8, ty: u8) -> bool {
        if ty & last_type != 0 {
            return false;
        }
        if !self.split_on_case_change && is_alpha(last_type) && is_alpha(ty) {
            return false;
        }
        if is_upper(last_type) && is_alpha(ty) {
            return false;
        }
        if !self.split_on_numerics
            && ((is_alpha(last_type) && is_digit(ty)) || (is_digit(last_type) && is_alpha(ty)))
        {
            return false;
        }
        true
    }

    fn next(&mut self) -> isize {
        self.current = self.end;
        if self.current == DONE {
            return DONE;
        }
        if self.skip_possessive {
            self.current += 2;
            self.skip_possessive = false;
        }
        let mut last_type = 0u8;
        while self.current < self.end_bounds {
            last_type = self.char_type(self.current);
            if !is_delim(last_type) {
                break;
            }
            self.current += 1;
        }
        if self.current >= self.end_bounds {
            self.end = DONE;
            return DONE;
        }
        self.end = self.current + 1;
        while self.end < self.end_bounds {
            let ty = self.char_type(self.end);
            if self.is_break(last_type, ty) {
                break;
            }
            last_type = ty;
            self.end += 1;
        }
        if self.end < self.end_bounds - 1 && self.ends_with_possessive(self.end + 2) {
            self.skip_possessive = true;
        }
        self.end
    }

    fn word_type(&self) -> u8 {
        if self.end == DONE {
            return 0;
        }
        match self.char_type(self.current) {
            LOWER | UPPER => ALPHA,
            other => other,
        }
    }

    fn is_single_word(&self) -> bool {
        if self.has_final_possessive {
            self.current == self.start_bounds && self.end == self.end_bounds - 2
        } else {
            self.current == self.start_bounds && self.end == self.end_bounds
        }
    }
}

fn has_protected(cfg: &WordDelimiterConfig, text: &str) -> bool {
    !cfg.protected_words.is_empty() && cfg.protected_words.contains(text)
}

/// A catenation run of the graph filter.
#[derive(Default)]
struct GraphConcat {
    buf: Vec<u16>,
    start_part: isize,
    end_part: isize,
    start_pos: isize,
    ty: u8,
    count: i64,
}

impl GraphConcat {
    fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }
    fn clear(&mut self) {
        self.buf.clear();
        self.start_part = 0;
        self.end_part = 0;
        self.ty = 0;
        self.count = 0;
    }
}

struct GraphPart {
    term: Option<Vec<u16>>,
    start_pos: isize,
    end_pos: isize,
    start_part: isize,
    end_part: isize,
}

struct GraphBuffer<'a> {
    cfg: &'a WordDelimiterConfig,
    units: &'a [u16],
    parts: Vec<GraphPart>,
    word_pos: isize,
    last_concat_count: i64,
}

impl GraphBuffer<'_> {
    fn should_concatenate(&self, ty: u8) -> bool {
        (self.cfg.catenate_words && is_alpha(ty)) || (self.cfg.catenate_numbers && is_digit(ty))
    }

    fn should_generate(&self, ty: u8) -> bool {
        (self.cfg.generate_word_parts && is_alpha(ty))
            || (self.cfg.generate_number_parts && is_digit(ty))
    }

    fn write(&mut self, concat: &GraphConcat) {
        self.parts.push(GraphPart {
            term: Some(concat.buf.clone()),
            start_pos: concat.start_pos,
            end_pos: self.word_pos,
            start_part: concat.start_part,
            end_part: concat.end_part,
        });
    }

    fn flush(&mut self, concat: &mut GraphConcat) {
        if self.word_pos == concat.start_pos {
            self.word_pos += 1;
        }
        self.last_concat_count = concat.count;
        if concat.count != 1 || !self.should_generate(concat.ty) {
            self.write(concat);
        }
        concat.clear();
    }

    fn concatenate(&self, concat: &mut GraphConcat, it: &WdIterator<'_>) {
        if concat.is_empty() {
            concat.ty = it.word_type();
            concat.start_part = it.current;
            concat.start_pos = self.word_pos;
        }
        concat
            .buf
            .extend_from_slice(&self.units[it.current as usize..it.end as usize]);
        concat.count += 1;
        concat.end_part = it.end;
    }

    fn buffer_word_parts(&mut self, it: &mut WdIterator<'_>) {
        let term_len = self.units.len() as isize;
        self.parts.clear();
        self.last_concat_count = 0;
        self.word_pos = 0;
        let mut concat = GraphConcat::default();
        let mut concat_all = GraphConcat::default();
        if self.cfg.preserve_original {
            self.parts.push(GraphPart {
                term: None,
                start_pos: 0,
                end_pos: 1,
                start_part: 0,
                end_part: term_len,
            });
        }
        if it.is_single_word() {
            self.parts.push(GraphPart {
                term: None,
                start_pos: self.word_pos,
                end_pos: self.word_pos + 1,
                start_part: it.current,
                end_part: it.end,
            });
            self.word_pos += 1;
            it.next();
        } else {
            while it.end != DONE {
                let word_type = it.word_type();
                if !concat.is_empty() && concat.ty & word_type == 0 {
                    self.flush(&mut concat);
                }
                if self.should_concatenate(word_type) {
                    self.concatenate(&mut concat, it);
                }
                if self.cfg.catenate_all {
                    self.concatenate(&mut concat_all, it);
                }
                if self.should_generate(word_type) {
                    self.parts.push(GraphPart {
                        term: None,
                        start_pos: self.word_pos,
                        end_pos: self.word_pos + 1,
                        start_part: it.current,
                        end_part: it.end,
                    });
                    self.word_pos += 1;
                }
                it.next();
            }
            if !concat.is_empty() {
                self.flush(&mut concat);
            }
            if !concat_all.is_empty() {
                if concat_all.count > self.last_concat_count {
                    if self.word_pos == concat_all.start_pos {
                        self.word_pos += 1;
                    }
                    self.write(&concat_all);
                }
                concat_all.clear();
            }
        }
        if self.cfg.preserve_original {
            if self.word_pos == 0 {
                self.word_pos += 1;
            }
            self.parts[0].end_pos = self.word_pos;
        }
        let from = usize::from(self.cfg.preserve_original);
        self.parts[from..].sort_by(|a, b| {
            a.start_part
                .cmp(&b.start_part)
                .then(b.end_part.cmp(&a.end_part))
        });
        self.word_pos = 0;
    }
}

/// Non-graph `word_delimiter` token filter (Lucene `WordDelimiterFilter`).
#[derive(Debug, Clone)]
pub struct WordDelimiterFilter {
    config: WordDelimiterConfig,
    table: Vec<u8>,
}

impl Default for WordDelimiterFilter {
    fn default() -> Self {
        Self::new(WordDelimiterConfig::default())
    }
}

impl WordDelimiterFilter {
    /// Creates a new [`WordDelimiterFilter`] with `config`.
    #[must_use]
    pub fn new(config: WordDelimiterConfig) -> Self {
        let table = build_type_table(&config.type_table);
        Self { config, table }
    }
}

/// A run of the non-graph filter that is flushed as one token.
#[derive(Default)]
struct FlatConcat {
    buf: Vec<u16>,
    start_offset: i64,
    end_offset: i64,
    ty: u8,
    count: i64,
}

impl FlatConcat {
    fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }
    fn clear(&mut self) {
        self.buf.clear();
        self.start_offset = 0;
        self.end_offset = 0;
        self.ty = 0;
        self.count = 0;
    }
}

struct WdOut {
    text: String,
    start: u32,
    end: u32,
    pos_inc: i64,
}

impl TokenFilter for WordDelimiterFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
    }

    fn is_stream_filter(&self) -> bool {
        true
    }

    #[allow(clippy::too_many_lines)]
    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        dst.clear();
        let cfg = &self.config;
        let mut accum_pos_inc: i64 = 0;
        let mut first = true;
        for (tok, is_keyword) in src.iter_tokens_with_keyword() {
            if cfg.ignore_keywords && is_keyword {
                dst.push_token_with_keyword(
                    tok.text,
                    tok.start_utf16,
                    tok.end_utf16,
                    tok.pos_inc,
                    tok.pos_len,
                    tok.kind,
                    true,
                );
                continue;
            }
            let units: Vec<u16> = tok.text.encode_utf16().collect();
            accum_pos_inc += i64::from(tok.pos_inc);
            let mut it = WdIterator::new(&units, &self.table, cfg);
            it.next();
            let term_len = units.len() as isize;
            if (it.current == 0 && it.end == term_len) || has_protected(cfg, tok.text) {
                dst.push_token_with_keyword(
                    tok.text,
                    tok.start_utf16,
                    tok.end_utf16,
                    accum_pos_inc.max(0) as u32,
                    tok.pos_len,
                    tok.kind,
                    is_keyword,
                );
                accum_pos_inc = 0;
                first = false;
                continue;
            }
            if it.end == DONE && !cfg.preserve_original {
                if tok.pos_inc == 1 && !first {
                    accum_pos_inc -= 1;
                }
                continue;
            }
            let saved_start = i64::from(tok.start_utf16);
            let saved_end = i64::from(tok.end_utf16);
            let illegal_offsets = saved_end - saved_start != units.len() as i64;
            let mut has_output_token = false;
            let mut has_output_following_original = !cfg.preserve_original;
            let mut last_concat_count: i64 = 0;
            if cfg.preserve_original {
                dst.push_token_with_keyword(
                    tok.text,
                    tok.start_utf16,
                    tok.end_utf16,
                    accum_pos_inc.max(0) as u32,
                    tok.pos_len,
                    tok.kind,
                    is_keyword,
                );
                accum_pos_inc = 0;
                first = false;
            }

            let mut buffered: Vec<WdOut> = Vec::new();
            let mut concat = FlatConcat::default();
            let mut concat_all = FlatConcat::default();

            // position(): the position increment of the next output token
            let position = |inject: bool,
                            accum: &mut i64,
                            has_out: &mut bool,
                            has_following: &mut bool|
             -> i64 {
                let pos_inc = *accum;
                if *has_out {
                    *accum = 0;
                    return if inject { 0 } else { pos_inc.max(1) };
                }
                *has_out = true;
                if !*has_following {
                    *has_following = true;
                    return 0;
                }
                *accum = 0;
                pos_inc.max(1)
            };
            let should_generate = |ty: u8| {
                (cfg.generate_word_parts && is_alpha(ty))
                    || (cfg.generate_number_parts && is_digit(ty))
            };
            let should_concatenate = |ty: u8| {
                (cfg.catenate_words && is_alpha(ty)) || (cfg.catenate_numbers && is_digit(ty))
            };

            // write a concatenation as a token
            macro_rules! write_concat {
                ($c:expr) => {{
                    let pos_inc = position(
                        true,
                        &mut accum_pos_inc,
                        &mut has_output_token,
                        &mut has_output_following_original,
                    );
                    let (s, e) = if illegal_offsets {
                        (saved_start, saved_end)
                    } else {
                        ($c.start_offset, $c.end_offset)
                    };
                    buffered.push(WdOut {
                        text: String::from_utf16_lossy(&$c.buf),
                        start: s.max(0) as u32,
                        end: e.max(0) as u32,
                        pos_inc,
                    });
                    accum_pos_inc = 0;
                }};
            }
            macro_rules! flush_concat {
                ($c:expr) => {{
                    last_concat_count = $c.count;
                    if $c.count != 1 || !should_generate($c.ty) {
                        write_concat!($c);
                        $c.clear();
                        true
                    } else {
                        $c.clear();
                        false
                    }
                }};
            }

            loop {
                if it.end == DONE {
                    if !concat.is_empty() && flush_concat!(concat) {
                        continue;
                    }
                    if !concat_all.is_empty() {
                        if concat_all.count > last_concat_count {
                            write_concat!(concat_all);
                            concat_all.clear();
                            continue;
                        }
                        concat_all.clear();
                    }
                    buffered.sort_by(|a, b| a.start.cmp(&b.start).then(b.pos_inc.cmp(&a.pos_inc)));
                    for item in &buffered {
                        let mut pos_inc = item.pos_inc;
                        if first && pos_inc == 0 {
                            pos_inc = 1;
                        }
                        first = false;
                        dst.push_token_with_keyword(
                            &item.text,
                            item.start,
                            item.end,
                            pos_inc.max(0) as u32,
                            1,
                            tok.kind,
                            false,
                        );
                    }
                    break;
                }

                if it.is_single_word() {
                    let (s, e) = if illegal_offsets {
                        if saved_start + it.current as i64 <= saved_end {
                            (saved_start + it.current as i64, saved_end)
                        } else {
                            (saved_start, saved_end)
                        }
                    } else {
                        (saved_start + it.current as i64, saved_start + it.end as i64)
                    };
                    let pos_inc = position(
                        false,
                        &mut accum_pos_inc,
                        &mut has_output_token,
                        &mut has_output_following_original,
                    );
                    dst.push_token_with_keyword(
                        &String::from_utf16_lossy(&units[it.current as usize..it.end as usize]),
                        s.max(0) as u32,
                        e.max(0) as u32,
                        pos_inc.max(0) as u32,
                        1,
                        tok.kind,
                        false,
                    );
                    it.next();
                    first = false;
                    // the token is done; trailing parts of this word are none
                    break;
                }

                let word_type = it.word_type();
                if !concat.is_empty() && concat.ty & word_type == 0 {
                    if flush_concat!(concat) {
                        has_output_token = false;
                        continue;
                    }
                    has_output_token = false;
                }
                if should_concatenate(word_type) {
                    if concat.is_empty() {
                        concat.ty = word_type;
                    }
                    if concat.is_empty() {
                        concat.start_offset = saved_start + it.current as i64;
                    }
                    concat
                        .buf
                        .extend_from_slice(&units[it.current as usize..it.end as usize]);
                    concat.count += 1;
                    concat.end_offset = saved_start + it.end as i64;
                }
                if cfg.catenate_all {
                    if concat_all.is_empty() {
                        concat_all.start_offset = saved_start + it.current as i64;
                    }
                    concat_all
                        .buf
                        .extend_from_slice(&units[it.current as usize..it.end as usize]);
                    concat_all.count += 1;
                    concat_all.end_offset = saved_start + it.end as i64;
                }
                if should_generate(word_type) {
                    let (s, e) = if illegal_offsets {
                        (saved_start, saved_end)
                    } else {
                        (saved_start + it.current as i64, saved_start + it.end as i64)
                    };
                    let pos_inc = position(
                        false,
                        &mut accum_pos_inc,
                        &mut has_output_token,
                        &mut has_output_following_original,
                    );
                    buffered.push(WdOut {
                        text: String::from_utf16_lossy(
                            &units[it.current as usize..it.end as usize],
                        ),
                        start: s.max(0) as u32,
                        end: e.max(0) as u32,
                        pos_inc,
                    });
                }
                it.next();
            }
        }
    }
}

/// Graph-aware `word_delimiter_graph` token filter (Lucene `WordDelimiterGraphFilter`).
#[derive(Debug, Clone)]
pub struct WordDelimiterGraphFilter {
    config: WordDelimiterConfig,
    table: Vec<u8>,
}

impl Default for WordDelimiterGraphFilter {
    fn default() -> Self {
        Self::new(WordDelimiterConfig::default())
    }
}

impl WordDelimiterGraphFilter {
    /// Creates a new [`WordDelimiterGraphFilter`] with `config`.
    #[must_use]
    pub fn new(config: WordDelimiterConfig) -> Self {
        let table = build_type_table(&config.type_table);
        Self { config, table }
    }
}

impl TokenFilter for WordDelimiterGraphFilter {
    fn may_emit_graph(&self) -> bool {
        true
    }

    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
    }

    fn is_stream_filter(&self) -> bool {
        true
    }

    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        dst.clear();
        let cfg = &self.config;
        let mut accum_pos_inc: i64 = 0;
        let mut last_start_offset: i64 = 0;
        for (tok, is_keyword) in src.iter_tokens_with_keyword() {
            if cfg.ignore_keywords && is_keyword {
                dst.push_token_with_keyword(
                    tok.text,
                    tok.start_utf16,
                    tok.end_utf16,
                    tok.pos_inc,
                    tok.pos_len,
                    tok.kind,
                    true,
                );
                continue;
            }
            let units: Vec<u16> = tok.text.encode_utf16().collect();
            accum_pos_inc += i64::from(tok.pos_inc);
            let mut it = WdIterator::new(&units, &self.table, cfg);
            it.next();
            let term_len = units.len() as isize;
            if (it.current == 0 && it.end == term_len) || has_protected(cfg, tok.text) {
                dst.push_token_with_keyword(
                    tok.text,
                    tok.start_utf16,
                    tok.end_utf16,
                    accum_pos_inc.max(0) as u32,
                    tok.pos_len,
                    tok.kind,
                    is_keyword,
                );
                accum_pos_inc = 0;
                continue;
            }
            if it.end == DONE {
                if cfg.preserve_original {
                    accum_pos_inc = 0;
                    dst.push_token_with_keyword(
                        tok.text,
                        tok.start_utf16,
                        tok.end_utf16,
                        tok.pos_inc,
                        tok.pos_len,
                        tok.kind,
                        is_keyword,
                    );
                }
                continue;
            }
            let saved_start = i64::from(tok.start_utf16);
            let saved_end = i64::from(tok.end_utf16);
            let adjusting = cfg.adjust_offsets && saved_end - saved_start == units.len() as i64;
            let mut buf = GraphBuffer {
                cfg,
                units: &units,
                parts: Vec::new(),
                word_pos: 0,
                last_concat_count: 0,
            };
            buf.buffer_word_parts(&mut it);
            let mut word_pos: isize = 0;
            for part in &buf.parts {
                let (mut start_offset, mut end_offset) = if adjusting {
                    (
                        saved_start + part.start_part as i64,
                        saved_start + part.end_part as i64,
                    )
                } else {
                    (saved_start, saved_end)
                };
                start_offset = start_offset.max(last_start_offset);
                end_offset = end_offset.max(last_start_offset);
                last_start_offset = start_offset;
                let text = match &part.term {
                    Some(term) => String::from_utf16_lossy(term),
                    None => String::from_utf16_lossy(
                        &units[part.start_part as usize..part.end_part as usize],
                    ),
                };
                let pos_inc = accum_pos_inc + (part.start_pos - word_pos) as i64;
                accum_pos_inc = 0;
                dst.push_token_with_keyword(
                    &text,
                    start_offset as u32,
                    end_offset as u32,
                    pos_inc.max(0) as u32,
                    (part.end_pos - part.start_pos).max(1) as u32,
                    tok.kind,
                    false,
                );
                word_pos = part.start_pos;
            }
        }
    }
}

/// `flatten_graph` token filter collapsing a token graph (`pos_len > 1`) into a linear,
/// index-compatible token stream matching Lucene's `FlattenGraphFilter` semantics.
///
/// Every emitted token gets `pos_len = 1`, positions are monotonically non-decreasing, and
/// original UTF-16 offsets and `TokenKind` are preserved.
#[derive(Debug, Default, Clone, Copy)]
pub struct FlattenGraphFilter;

impl FlattenGraphFilter {
    /// Creates a new [`FlattenGraphFilter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl TokenFilter for FlattenGraphFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit_custom(
            token.text,
            token.start_utf16,
            token.end_utf16,
            token.pos_inc,
            1,
            token.kind,
            false,
        );
    }

    fn is_stream_filter(&self) -> bool {
        true
    }

    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        dst.clear();
        let tokens: Vec<FlatTok> = src
            .iter_tokens_with_keyword()
            .map(|(tok, kw)| FlatTok {
                text: tok.text.to_owned(),
                start: tok.start_utf16,
                end: tok.end_utf16,
                pos_inc: tok.pos_inc,
                pos_len: tok.pos_len.max(1),
                kind: tok.kind,
                is_keyword: kw,
            })
            .collect();
        for out in flatten_tokens(&tokens) {
            dst.push_token_with_keyword(
                &out.text,
                out.start,
                out.end,
                out.pos_inc,
                out.pos_len,
                out.kind,
                out.is_keyword,
            );
        }
    }
}

struct FlatTok {
    text: String,
    start: u32,
    end: u32,
    pos_inc: u32,
    pos_len: u32,
    kind: TokenKind,
    is_keyword: bool,
}

#[derive(Clone)]
struct FlatIn {
    tokens: Vec<usize>,
    node: i64,
    max_to: i64,
    min_to: i64,
    output_node: i64,
    next_out: usize,
}

impl FlatIn {
    fn new() -> Self {
        Self {
            tokens: Vec::new(),
            node: -1,
            max_to: -1,
            min_to: i64::MAX,
            output_node: -1,
            next_out: 0,
        }
    }
}

#[derive(Clone)]
struct FlatOut {
    inputs: Vec<i64>,
    node: i64,
    next_out: usize,
    start: i64,
    end: i64,
}

impl FlatOut {
    fn new() -> Self {
        Self {
            inputs: Vec::new(),
            node: -1,
            next_out: 0,
            start: -1,
            end: -1,
        }
    }
}

/// The graph flattening of Lucene's `FlattenGraphFilter`: every input node is mapped to an output
/// node so that the stream has no more overlapping paths than its widest alternative, and the
/// position increments, lengths and offsets are rewritten to match.
struct Flattener<'a> {
    toks: &'a [FlatTok],
    input: Vec<FlatIn>,
    output: Vec<FlatOut>,
    input_from: i64,
    output_from: i64,
    last_output_from: i64,
    last_start_offset: i64,
    done: bool,
    out: Vec<FlatTok>,
}

impl Flattener<'_> {
    fn inp(&mut self, i: i64) -> &mut FlatIn {
        let i = i.max(0) as usize;
        if self.input.len() <= i {
            self.input.resize(i + 1, FlatIn::new());
        }
        &mut self.input[i]
    }

    fn outp(&mut self, i: i64) -> &mut FlatOut {
        let i = i.max(0) as usize;
        if self.output.len() <= i {
            self.output.resize(i + 1, FlatOut::new());
        }
        &mut self.output[i]
    }

    /// Highest output node looked up so far, `-1` when there is none.
    fn max_pos(&self) -> i64 {
        self.output.len() as i64 - 1
    }

    /// Moves past the output node `output_from` once all of its tokens are out.
    fn free_before(&mut self) {
        self.output_from += 1;
    }

    fn release_buffered(&mut self) -> bool {
        while self.output_from < self.max_pos() {
            let from = self.output_from;
            if self.output[from as usize].inputs.is_empty() {
                self.output_from += 1;
                continue;
            }
            let mut max_to = -1_i64;
            let inputs = self.output[from as usize].inputs.clone();
            for id in &inputs {
                max_to = max_to.max(self.inp(*id).max_to);
            }
            if !(max_to <= self.input_from || self.done) {
                return false;
            }
            let next = self.output[from as usize].next_out;
            let Some(&input_id) = inputs.get(next) else {
                return false;
            };
            let no_tokens = self.inp(input_id).tokens.is_empty();
            if self.done && no_tokens && from >= self.max_pos() {
                return false;
            }
            if no_tokens {
                if inputs.len() > 1 {
                    self.output[from as usize].next_out += 1;
                    if self.output[from as usize].next_out < inputs.len() {
                        continue;
                    }
                }
                self.free_before();
                continue;
            }
            let (tok_idx, node) = {
                let node = self.inp(input_id);
                (node.tokens[node.next_out], node.node)
            };
            let tok = &self.toks[tok_idx];
            let to_id = node + i64::from(tok.pos_len);
            let to_output = self.inp(to_id).output_node;
            let start_offset = self.last_start_offset.max(self.output[from as usize].start);
            let end_node_end = self.outp(to_output).end;
            let end_offset = start_offset.max(end_node_end);
            let tok = &self.toks[tok_idx];
            self.out.push(FlatTok {
                text: tok.text.clone(),
                start: start_offset.max(0) as u32,
                end: end_offset.max(0) as u32,
                pos_inc: (from - self.last_output_from).max(0) as u32,
                pos_len: (to_output - from).max(1) as u32,
                kind: tok.kind,
                is_keyword: tok.is_keyword,
            });
            self.last_output_from = from;
            self.last_start_offset = start_offset;
            let node = self.inp(input_id);
            node.next_out += 1;
            let finished = node.next_out == node.tokens.len();
            if finished {
                self.output[from as usize].next_out += 1;
                if self.output[from as usize].next_out == inputs.len() {
                    self.free_before();
                }
            }
            return true;
        }
        false
    }

    fn recover_from_hole(&mut self, start_offset: i64, pos_inc: i64) -> i64 {
        let from = self.input_from;
        self.inp(from).node = from;
        let previous = from - pos_inc;
        let out_index = if previous >= 0 {
            let min_to = self.inp(previous).min_to;
            if min_to < from {
                self.inp(min_to).output_node + 1
            } else {
                self.max_pos()
            }
        } else {
            self.max_pos() + 1
        };
        self.inp(from).output_node = out_index;
        let out = self.outp(out_index);
        if out.node == -1 {
            out.node = out_index;
            out.start = start_offset;
        } else {
            out.start = start_offset.max(out.start);
        }
        out.inputs.push(from);
        out_index
    }

    fn run(mut self) -> Vec<FlatTok> {
        self.inp(0).node = 0;
        self.inp(0).output_node = 0;
        self.outp(0).node = 0;
        self.outp(0).inputs.push(0);
        self.outp(0).start = 0;
        let mut next_token = 0usize;
        loop {
            if self.release_buffered() {
                continue;
            }
            if self.done {
                break;
            }
            let Some(tok) = self.toks.get(next_token) else {
                self.done = true;
                continue;
            };
            let idx = next_token;
            next_token += 1;
            let pos_inc = i64::from(tok.pos_inc);
            let start_offset = i64::from(tok.start);
            let end_offset = i64::from(tok.end);
            let input_to = {
                self.input_from += pos_inc;
                self.input_from + i64::from(tok.pos_len)
            };
            let from = self.input_from;
            let src_node = self.inp(from).node;
            if src_node == -1 {
                self.recover_from_hole(start_offset, pos_inc);
            } else {
                let src_out = self.inp(from).output_node;
                let prev_out = self.inp(from - pos_inc).output_node;
                let prev_min_to = self.inp(from - pos_inc).min_to;
                let mut cur_out = src_out;
                if pos_inc > 1 && src_out - prev_out <= 1 && prev_min_to != from {
                    self.outp(src_out).inputs.retain(|n| *n != from);
                    self.inp(from).output_node = -1;
                    let prev_end = self.outp(src_out).end;
                    cur_out = self.recover_from_hole(start_offset, pos_inc);
                    self.outp(cur_out).end = prev_end;
                }
                let out = self.outp(cur_out);
                if out.start == -1 || start_offset > out.start {
                    out.start = start_offset.max(out.start);
                }
            }
            let src = self.inp(from);
            src.tokens.push(idx);
            src.max_to = src.max_to.max(input_to);
            src.min_to = src.min_to.min(input_to);
            let src_output = src.output_node;
            let dest = self.inp(input_to);
            if dest.node == -1 {
                dest.node = input_to;
            }
            let dest_output = dest.output_node;
            let output_end = src_output + 1;
            if output_end > dest_output {
                if dest_output != -1 {
                    self.outp(dest_output).inputs.retain(|n| *n != input_to);
                }
                self.outp(output_end).inputs.push(input_to);
                self.inp(input_to).output_node = output_end;
            }
            let dest_out = self.inp(input_to).output_node;
            let out_dest = self.outp(dest_out);
            if out_dest.end == -1 || end_offset < out_dest.end {
                out_dest.end = end_offset;
            }
        }
        self.out
    }
}

fn flatten_tokens(toks: &[FlatTok]) -> Vec<FlatTok> {
    Flattener {
        toks,
        input: Vec::new(),
        output: Vec::new(),
        input_from: -1,
        output_from: 0,
        last_output_from: -1,
        last_start_offset: 0,
        done: false,
        out: Vec::new(),
    }
    .run()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::run_filter_stage;

    #[test]
    fn word_delimiter_graph_powershot_and_flatten() {
        let wdg = WordDelimiterGraphFilter::new(WordDelimiterConfig {
            preserve_original: true,
            ..WordDelimiterConfig::default()
        });
        let mut src = TokenBuffer::new();
        src.push_token("PowerShot", 0, 9, 1, 1, TokenKind::Word);
        let mut graph = TokenBuffer::new();
        let mut pending = 0u32;
        run_filter_stage(&wdg, &mut pending, &src, &mut graph);

        let g_toks: Vec<_> = graph
            .iter_tokens()
            .map(|t| (t.text.to_owned(), t.pos_inc, t.pos_len))
            .collect();
        assert_eq!(g_toks[0], ("PowerShot".to_owned(), 1, 2));
        assert_eq!(g_toks[1], ("Power".to_owned(), 0, 1));
        assert_eq!(g_toks[2], ("Shot".to_owned(), 1, 1));

        let mut flat = TokenBuffer::new();
        let mut pending2 = 0u32;
        run_filter_stage(&FlattenGraphFilter::new(), &mut pending2, &graph, &mut flat);
        let lens: Vec<_> = flat.iter_tokens().map(|t| t.pos_len).collect();
        assert_eq!(lens, vec![2, 1, 1]);
    }

    #[test]
    fn flatten_keeps_the_span_of_a_multi_word_synonym() {
        let mut graph = TokenBuffer::new();
        graph.push_token("my", 0, 2, 1, 1, TokenKind::Word);
        graph.push_token("cavy", 3, 13, 1, 2, TokenKind::Word);
        graph.push_token("guinea", 3, 9, 0, 1, TokenKind::Word);
        graph.push_token("pig", 10, 13, 1, 1, TokenKind::Word);
        graph.push_token("snores", 14, 20, 1, 1, TokenKind::Word);
        let mut flat = TokenBuffer::new();
        let mut pending = 0u32;
        run_filter_stage(&FlattenGraphFilter::new(), &mut pending, &graph, &mut flat);
        let got: Vec<_> = flat
            .iter_tokens()
            .map(|t| {
                (
                    t.text.to_owned(),
                    t.pos_inc,
                    t.pos_len,
                    t.start_utf16,
                    t.end_utf16,
                )
            })
            .collect();
        let want: Vec<(String, u32, u32, u32, u32)> = vec![
            ("my".to_owned(), 1, 1, 0, 2),
            ("cavy".to_owned(), 1, 2, 3, 13),
            ("guinea".to_owned(), 0, 1, 3, 9),
            ("pig".to_owned(), 1, 1, 10, 13),
            ("snores".to_owned(), 1, 1, 14, 20),
        ];
        assert_eq!(got, want);
    }
}
