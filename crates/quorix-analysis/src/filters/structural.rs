//! Structural, n-gram, shingle, keyword, pattern, CJK, and utility token filters
//! (`FEATURE-PARITY-INVENTORY §4`).

use std::collections::HashSet;

use hashbrown::HashSet as FastHashSet;
use quorix_common::{QuorixError, QuorixResult};
use regex::Regex;

use crate::pipeline::{TokenBuffer, TokenEmitter, TokenFilter};
use crate::token::{TokenKind, TokenRef};

// ---------------------------------------------------------------------------
// 1. `ngram` token filter
// ---------------------------------------------------------------------------

/// `ngram` token filter generating character n-grams of length `min_gram..=max_gram`.
#[derive(Debug, Clone, Copy)]
pub struct NGramTokenFilter {
    min_gram: usize,
    max_gram: usize,
    preserve_original: bool,
}

impl NGramTokenFilter {
    /// Creates a validated [`NGramTokenFilter`].
    pub fn new(min_gram: usize, max_gram: usize, preserve_original: bool) -> QuorixResult<Self> {
        if min_gram == 0 || min_gram > max_gram {
            return Err(QuorixError::IllegalArgument {
                reason: format!("invalid ngram bounds: min_gram={min_gram}, max_gram={max_gram}"),
            });
        }
        Ok(Self {
            min_gram,
            max_gram,
            preserve_original,
        })
    }
}

impl TokenFilter for NGramTokenFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let chars: Vec<(usize, char)> = token.text.char_indices().collect();
        let n = chars.len();
        if n < self.min_gram {
            if self.preserve_original {
                out.emit(token);
            }
            return;
        }
        let mut emitted = false;
        let orig_too_long = n > self.max_gram;
        for start in 0..n {
            let max_len = self.max_gram.min(n - start);
            for len in self.min_gram..=max_len {
                let s_byte = chars[start].0;
                let e_byte = if start + len < n {
                    chars[start + len].0
                } else {
                    token.text.len()
                };
                let slice = &token.text[s_byte..e_byte];
                let pos_inc = if emitted { 0 } else { token.pos_inc };
                out.emit_custom(
                    slice,
                    token.start_utf16,
                    token.end_utf16,
                    pos_inc,
                    1,
                    token.kind,
                    false,
                );
                emitted = true;
            }
        }
        if self.preserve_original && orig_too_long {
            let pos_inc = if emitted { 0 } else { token.pos_inc };
            out.emit_custom(
                token.text,
                token.start_utf16,
                token.end_utf16,
                pos_inc,
                1,
                token.kind,
                false,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. `edge_ngram` token filter
// ---------------------------------------------------------------------------

/// Side from which [`EdgeNGramTokenFilter`] extracts grams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EdgeNGramSide {
    /// Prefix grams from the front of the token (`front`).
    #[default]
    Front,
    /// Suffix grams from the back of the token (`back`).
    Back,
}

/// `edge_ngram` token filter generating prefix or suffix n-grams.
#[derive(Debug, Clone, Copy)]
pub struct EdgeNGramTokenFilter {
    min_gram: usize,
    max_gram: usize,
    preserve_original: bool,
    side: EdgeNGramSide,
}

impl EdgeNGramTokenFilter {
    /// Creates a validated [`EdgeNGramTokenFilter`].
    pub fn new(
        min_gram: usize,
        max_gram: usize,
        preserve_original: bool,
        side: EdgeNGramSide,
    ) -> QuorixResult<Self> {
        if min_gram == 0 || min_gram > max_gram {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "invalid edge_ngram bounds: min_gram={min_gram}, max_gram={max_gram}"
                ),
            });
        }
        Ok(Self {
            min_gram,
            max_gram,
            preserve_original,
            side,
        })
    }
}

impl TokenFilter for EdgeNGramTokenFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let chars: Vec<(usize, char)> = token.text.char_indices().collect();
        let n = chars.len();
        if n < self.min_gram {
            if self.preserve_original {
                out.emit(token);
            }
            return;
        }
        let mut emitted = false;
        let max_len = self.max_gram.min(n);
        for len in self.min_gram..=max_len {
            let (s_byte, e_byte) = match self.side {
                EdgeNGramSide::Front => {
                    let e = if len < n {
                        chars[len].0
                    } else {
                        token.text.len()
                    };
                    (0, e)
                }
                EdgeNGramSide::Back => (chars[n - len].0, token.text.len()),
            };
            let pos_inc = if emitted { 0 } else { token.pos_inc };
            out.emit_custom(
                &token.text[s_byte..e_byte],
                token.start_utf16,
                token.end_utf16,
                pos_inc,
                1,
                token.kind,
                false,
            );
            emitted = true;
        }
        if self.preserve_original && n > self.max_gram {
            let pos_inc = if emitted { 0 } else { token.pos_inc };
            out.emit_custom(
                token.text,
                token.start_utf16,
                token.end_utf16,
                pos_inc,
                1,
                token.kind,
                false,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. `shingle` token filter
// ---------------------------------------------------------------------------

/// Configuration for [`ShingleFilter`].
#[derive(Debug, Clone)]
pub struct ShingleConfig {
    /// Minimum shingle size in tokens (default `2`).
    pub min_shingle_size: usize,
    /// Maximum shingle size in tokens (default `2`).
    pub max_shingle_size: usize,
    /// Emit original unigrams alongside shingles (default `true`).
    pub output_unigrams: bool,
    /// Emit unigrams when no shingles can be formed (default `false`).
    pub output_unigrams_if_no_shingles: bool,
    /// Separator inserted between tokens in a shingle (default `" "`).
    pub token_separator: String,
    /// Filler token used for position gaps (`pos_inc > 1`) (default `"_"`).
    pub filler_token: String,
}

impl Default for ShingleConfig {
    fn default() -> Self {
        Self {
            min_shingle_size: 2,
            max_shingle_size: 2,
            output_unigrams: true,
            output_unigrams_if_no_shingles: false,
            token_separator: " ".to_owned(),
            filler_token: "_".to_owned(),
        }
    }
}

/// `shingle` token filter producing word n-grams across consecutive positions.
#[derive(Debug, Clone)]
pub struct ShingleFilter {
    config: ShingleConfig,
}

impl ShingleFilter {
    /// Creates a validated [`ShingleFilter`].
    pub fn new(config: ShingleConfig) -> QuorixResult<Self> {
        if config.min_shingle_size < 2 || config.min_shingle_size > config.max_shingle_size {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "invalid shingle bounds: min={}, max={}",
                    config.min_shingle_size, config.max_shingle_size
                ),
            });
        }
        Ok(Self { config })
    }
}

impl TokenFilter for ShingleFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
    }

    fn is_stream_filter(&self) -> bool {
        true
    }

    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        dst.clear();
        struct Slot {
            text: String,
            start_utf16: u32,
            end_utf16: u32,
            kind: TokenKind,
            is_filler: bool,
        }

        // Expand position gaps into filler slots so shingles respect removed stop words.
        let mut slots = Vec::new();
        for (tok, _kw) in src.iter_tokens_with_keyword() {
            if tok.pos_inc > 1 {
                for _ in 1..tok.pos_inc {
                    slots.push(Slot {
                        text: self.config.filler_token.clone(),
                        start_utf16: tok.start_utf16,
                        end_utf16: tok.start_utf16,
                        kind: TokenKind::Word,
                        is_filler: true,
                    });
                }
            }
            if tok.pos_inc > 0 || slots.is_empty() {
                slots.push(Slot {
                    text: tok.text.to_owned(),
                    start_utf16: tok.start_utf16,
                    end_utf16: tok.end_utf16,
                    kind: tok.kind,
                    is_filler: false,
                });
            }
        }

        if slots.is_empty() {
            return;
        }

        let mut emitted_any_shingle = false;
        let mut out_emitted = false;
        let n = slots.len();

        for i in 0..n {
            let mut stacked = false;
            if self.config.output_unigrams && !slots[i].is_filler {
                dst.push_token_with_keyword(
                    &slots[i].text,
                    slots[i].start_utf16,
                    slots[i].end_utf16,
                    1,
                    1,
                    slots[i].kind,
                    false,
                );
                stacked = true;
                out_emitted = true;
            }
            for size in self.config.min_shingle_size..=self.config.max_shingle_size {
                if i + size > n {
                    break;
                }
                let mut text = String::new();
                for j in 0..size {
                    if j > 0 {
                        text.push_str(&self.config.token_separator);
                    }
                    text.push_str(&slots[i + j].text);
                }
                let pos_inc = if stacked { 0 } else { 1 };
                dst.push_token_with_keyword(
                    &text,
                    slots[i].start_utf16,
                    slots[i + size - 1].end_utf16,
                    pos_inc,
                    size as u32,
                    TokenKind::Shingle,
                    false,
                );
                stacked = true;
                emitted_any_shingle = true;
                out_emitted = true;
            }
        }

        if !emitted_any_shingle && self.config.output_unigrams_if_no_shingles && !out_emitted {
            for slot in &slots {
                if !slot.is_filler {
                    dst.push_token_with_keyword(
                        &slot.text,
                        slot.start_utf16,
                        slot.end_utf16,
                        1,
                        1,
                        slot.kind,
                        false,
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. `truncate` token filter
// ---------------------------------------------------------------------------

/// `truncate` token filter clipping each token to at most `length` Unicode scalar values.
#[derive(Debug, Clone, Copy)]
pub struct TruncateFilter {
    length: usize,
}

impl Default for TruncateFilter {
    fn default() -> Self {
        Self { length: 10 }
    }
}

impl TruncateFilter {
    /// Creates a [`TruncateFilter`] with the given character `length` (default `10`).
    #[must_use]
    pub const fn new(length: usize) -> Self {
        Self { length }
    }
}

impl TokenFilter for TruncateFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if let Some((byte_idx, _)) = token.text.char_indices().nth(self.length) {
            out.emit_with_text(token, &token.text[..byte_idx]);
        } else {
            out.emit(token);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. `length` token filter
// ---------------------------------------------------------------------------

/// `length` token filter dropping tokens shorter than `min` or longer than `max` chars.
#[derive(Debug, Clone, Copy)]
pub struct LengthFilter {
    min: usize,
    max: usize,
}

impl LengthFilter {
    /// Creates a validated [`LengthFilter`].
    pub fn new(min: usize, max: usize) -> QuorixResult<Self> {
        if min > max {
            return Err(QuorixError::IllegalArgument {
                reason: format!("invalid length filter bounds: min={min}, max={max}"),
            });
        }
        Ok(Self { min, max })
    }
}

impl TokenFilter for LengthFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let len = token.text.chars().count();
        if len >= self.min && len <= self.max {
            out.emit(token);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. `limit` token filter
// ---------------------------------------------------------------------------

/// `limit` token filter capping the number of emitted tokens to `max_token_count`.
#[derive(Debug, Clone, Copy)]
pub struct LimitTokenCountFilter {
    max_token_count: usize,
    consume_all_tokens: bool,
}

impl LimitTokenCountFilter {
    /// Creates a new [`LimitTokenCountFilter`].
    #[must_use]
    pub const fn new(max_token_count: usize, consume_all_tokens: bool) -> Self {
        Self {
            max_token_count,
            consume_all_tokens,
        }
    }
}

impl TokenFilter for LimitTokenCountFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
    }

    fn is_stream_filter(&self) -> bool {
        true
    }

    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        dst.clear();
        let _ = self.consume_all_tokens;
        for (idx, (tok, kw)) in src.iter_tokens_with_keyword().enumerate() {
            if idx >= self.max_token_count {
                break;
            }
            dst.push_token_ref_with_keyword(tok, kw);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. `unique` token filter
// ---------------------------------------------------------------------------

/// `unique` token filter deduplicating tokens globally or within the same position.
#[derive(Debug, Clone, Copy, Default)]
pub struct UniqueTokenFilter {
    only_on_same_position: bool,
}

impl UniqueTokenFilter {
    /// Creates a new [`UniqueTokenFilter`].
    #[must_use]
    pub const fn new(only_on_same_position: bool) -> Self {
        Self {
            only_on_same_position,
        }
    }
}

impl TokenFilter for UniqueTokenFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
    }

    fn is_stream_filter(&self) -> bool {
        true
    }

    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        dst.clear();
        let mut seen: FastHashSet<String> = FastHashSet::new();
        for (tok, kw) in src.iter_tokens_with_keyword() {
            if self.only_on_same_position && tok.pos_inc > 0 {
                seen.clear();
            }
            if seen.insert(tok.text.to_owned()) {
                dst.push_token_ref_with_keyword(tok, kw);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 8. `reverse` token filter
// ---------------------------------------------------------------------------

/// `reverse` token filter reversing the Unicode scalar values of each token.
#[derive(Debug, Default, Clone, Copy)]
pub struct ReverseStringFilter;

impl ReverseStringFilter {
    /// Creates a new [`ReverseStringFilter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl TokenFilter for ReverseStringFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit_mapped_text(token, |buf| {
            for ch in token.text.chars().rev() {
                buf.push(ch);
            }
        });
    }
}

// ---------------------------------------------------------------------------
// 9. `trim` token filter
// ---------------------------------------------------------------------------

/// `trim` token filter removing leading and trailing whitespace from each token.
#[derive(Debug, Default, Clone, Copy)]
pub struct TrimFilter;

impl TrimFilter {
    /// Creates a new [`TrimFilter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl TokenFilter for TrimFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let trimmed = token.text.trim();
        if trimmed.len() == token.text.len() {
            out.emit(token);
        } else {
            out.emit_with_text(token, trimmed);
        }
    }
}

// ---------------------------------------------------------------------------
// 10. `elision` token filter
// ---------------------------------------------------------------------------

/// Default French elision articles matching Lucene/OpenSearch `ElisionFilter`.
pub const DEFAULT_FRENCH_ARTICLES: &[&str] = &[
    "l", "m", "t", "qu", "n", "s", "j", "d", "c", "jusqu", "quoiqu", "lorsqu", "puisqu",
];

/// `elision` token filter stripping configured elision prefixes ending with `'` or `’`.
#[derive(Debug, Clone)]
pub struct ElisionFilter {
    articles: HashSet<String>,
    articles_case: bool,
}

impl Default for ElisionFilter {
    fn default() -> Self {
        Self::new(
            DEFAULT_FRENCH_ARTICLES
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            false,
        )
    }
}

impl ElisionFilter {
    /// Creates an [`ElisionFilter`] with `articles` and case-sensitivity flag `articles_case`.
    #[must_use]
    pub fn new(articles: Vec<String>, articles_case: bool) -> Self {
        let set = articles
            .into_iter()
            .map(|a| if articles_case { a } else { a.to_lowercase() })
            .collect();
        Self {
            articles: set,
            articles_case,
        }
    }
}

impl TokenFilter for ElisionFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if let Some(pos) = token.text.find(['\'', '’']) {
            let prefix = &token.text[..pos];
            let matched = if self.articles_case {
                self.articles.contains(prefix)
            } else {
                self.articles.contains(&prefix.to_lowercase())
            };
            if matched {
                let ch_len = token.text[pos..].chars().next().map_or(1, char::len_utf8);
                out.emit_with_text(token, &token.text[pos + ch_len..]);
                return;
            }
        }
        out.emit(token);
    }
}

// ---------------------------------------------------------------------------
// 11. `apostrophe` token filter
// ---------------------------------------------------------------------------

/// `apostrophe` token filter stripping apostrophes (`'` / `’`) and all following characters.
#[derive(Debug, Default, Clone, Copy)]
pub struct ApostropheFilter;

impl ApostropheFilter {
    /// Creates a new [`ApostropheFilter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl TokenFilter for ApostropheFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if let Some(pos) = token.text.find(['\'', '’']) {
            out.emit_with_text(token, &token.text[..pos]);
        } else {
            out.emit(token);
        }
    }
}

// ---------------------------------------------------------------------------
// 12. `cjk_width` token filter
// ---------------------------------------------------------------------------

/// `cjk_width` token filter converting fullwidth ASCII (`U+FF01..=U+FF5E`) to ASCII and
/// halfwidth Katakana (`U+FF65..=U+FF9F`) to fullwidth Katakana (with basic voiced mark folding).
#[derive(Debug, Default, Clone, Copy)]
pub struct CjkWidthFilter;

impl CjkWidthFilter {
    /// Creates a new [`CjkWidthFilter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

const HALFWIDTH_KANA_MAP: &[char] = &[
    '・', 'ヲ', 'ァ', 'ィ', 'ゥ', 'ェ', 'ォ', 'ャ', 'ュ', 'ョ', 'ッ', 'ー', 'ア', 'イ', 'ウ', 'エ',
    'オ', 'カ', 'キ', 'ク', 'ケ', 'コ', 'サ', 'シ', 'ス', 'セ', 'ソ', 'タ', 'チ', 'ツ', 'テ', 'ト',
    'ナ', 'ニ', 'ヌ', 'ネ', 'ノ', 'ハ', 'ヒ', 'フ', 'ヘ', 'ホ', 'マ', 'ミ', 'ム', 'メ', 'モ', 'ヤ',
    'ユ', 'ヨ', 'ラ', 'リ', 'ル', 'レ', 'ロ', 'ワ', 'ン', '゛', '゜',
];

fn combine_voiced(base: char, mark: char) -> Option<char> {
    if mark == '゛' {
        match base {
            'カ' => Some('ガ'),
            'キ' => Some('ギ'),
            'ク' => Some('グ'),
            'ケ' => Some('ゲ'),
            'コ' => Some('ゴ'),
            'サ' => Some('ザ'),
            'シ' => Some('ジ'),
            'ス' => Some('ズ'),
            'セ' => Some('ゼ'),
            'ソ' => Some('ゾ'),
            'タ' => Some('ダ'),
            'チ' => Some('ヂ'),
            'ツ' => Some('ヅ'),
            'テ' => Some('デ'),
            'ト' => Some('ド'),
            'ハ' => Some('バ'),
            'ヒ' => Some('ビ'),
            'フ' => Some('ブ'),
            'ヘ' => Some('ベ'),
            'ホ' => Some('ボ'),
            'ウ' => Some('ヴ'),
            _ => None,
        }
    } else if mark == '゜' {
        match base {
            'ハ' => Some('パ'),
            'ヒ' => Some('ピ'),
            'フ' => Some('プ'),
            'ヘ' => Some('ペ'),
            'ホ' => Some('ポ'),
            _ => None,
        }
    } else {
        None
    }
}

impl TokenFilter for CjkWidthFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let mut changed = false;
        let mut buf = String::with_capacity(token.text.len());
        let mut chars = token.text.chars().peekable();
        while let Some(ch) = chars.next() {
            let cp = ch as u32;
            if (0xFF01..=0xFF5E).contains(&cp) {
                if let Some(ascii) = char::from_u32(cp - 0xFEE0) {
                    buf.push(ascii);
                    changed = true;
                    continue;
                }
            } else if cp == 0x3000 {
                buf.push(' ');
                changed = true;
                continue;
            } else if (0xFF65..=0xFF9F).contains(&cp) {
                let idx = (cp - 0xFF65) as usize;
                let mut mapped = HALFWIDTH_KANA_MAP[idx];
                if let Some(&next) = chars.peek()
                    && (next == '\u{FF9E}' || next == '\u{FF9F}')
                {
                    let mark = if next == '\u{FF9E}' { '゛' } else { '゜' };
                    if let Some(combined) = combine_voiced(mapped, mark) {
                        mapped = combined;
                        chars.next();
                    }
                }
                buf.push(mapped);
                changed = true;
                continue;
            }
            buf.push(ch);
        }
        if changed {
            out.emit_with_text(token, &buf);
        } else {
            out.emit(token);
        }
    }
}

// ---------------------------------------------------------------------------
// 13. `cjk_bigram` token filter
// ---------------------------------------------------------------------------

/// `cjk_bigram` token filter combining consecutive CJK characters into overlapping bigrams.
#[derive(Debug, Clone, Default)]
pub struct CjkBigramFilter {
    ignored_scripts: HashSet<String>,
    output_unigrams: bool,
}

impl CjkBigramFilter {
    /// Creates a new [`CjkBigramFilter`].
    #[must_use]
    pub fn new(ignored_scripts: Vec<String>, output_unigrams: bool) -> Self {
        Self {
            ignored_scripts: ignored_scripts
                .into_iter()
                .map(|s| s.to_ascii_uppercase())
                .collect(),
            output_unigrams,
        }
    }

    fn script_name(kind: TokenKind) -> Option<&'static str> {
        match kind {
            TokenKind::Ideographic => Some("HAN"),
            TokenKind::Hiragana => Some("HIRAGANA"),
            TokenKind::Katakana => Some("KATAKANA"),
            TokenKind::Hangul => Some("HANGUL"),
            _ => None,
        }
    }

    fn is_bigram_kind(&self, kind: TokenKind) -> bool {
        Self::script_name(kind).is_some_and(|script| !self.ignored_scripts.contains(script))
    }

    fn flush_run(
        &self,
        run: &mut Vec<(char, u32, u32, TokenKind)>,
        run_pos_inc: &mut Option<u32>,
        dst: &mut TokenBuffer,
    ) {
        if run.is_empty() {
            return;
        }
        let base_pos_inc = run_pos_inc.take().unwrap_or(1);
        if run.len() == 1 {
            let (ch, start, end, kind) = run[0];
            let mut buf = [0u8; 4];
            let text = ch.encode_utf8(&mut buf);
            dst.push_token_with_keyword(text, start, end, base_pos_inc, 1, kind, false);
        } else if self.output_unigrams {
            for (idx, &(ch, start, end, kind)) in run.iter().enumerate() {
                let mut buf = [0u8; 4];
                let text = ch.encode_utf8(&mut buf);
                let pos_inc = if idx == 0 { base_pos_inc } else { 1 };
                dst.push_token_with_keyword(text, start, end, pos_inc, 1, kind, false);
            }
            for i in 0..run.len() - 1 {
                let (a, start, _, _) = run[i];
                let (b, _, end, _) = run[i + 1];
                let text = format!("{a}{b}");
                dst.push_token_with_keyword(&text, start, end, 0, 2, TokenKind::Double, false);
            }
        } else {
            for i in 0..run.len() - 1 {
                let (a, start, _, _) = run[i];
                let (b, _, end, _) = run[i + 1];
                let text = format!("{a}{b}");
                let pos_inc = if i == 0 { base_pos_inc } else { 1 };
                dst.push_token_with_keyword(
                    &text,
                    start,
                    end,
                    pos_inc,
                    1,
                    TokenKind::Double,
                    false,
                );
            }
        }
        run.clear();
    }
}

impl TokenFilter for CjkBigramFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
    }

    fn is_stream_filter(&self) -> bool {
        true
    }

    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        dst.clear();
        let tokens: Vec<_> = src
            .iter_tokens_with_keyword()
            .map(|(t, kw)| {
                (
                    t.text.to_owned(),
                    t.start_utf16,
                    t.end_utf16,
                    t.pos_inc,
                    t.pos_len,
                    t.kind,
                    kw,
                )
            })
            .collect();

        let mut run: Vec<(char, u32, u32, TokenKind)> = Vec::new();
        let mut run_pos_inc: Option<u32> = None;
        let mut run_end: Option<u32> = None;

        for (text, start, end, pos_inc, pos_len, kind, kw) in &tokens {
            if !self.is_bigram_kind(*kind) {
                self.flush_run(&mut run, &mut run_pos_inc, dst);
                run_end = None;
                dst.push_token_with_keyword(text, *start, *end, *pos_inc, *pos_len, *kind, *kw);
                continue;
            }
            let contiguous = run_end == Some(*start) && *pos_inc > 0;
            if !run.is_empty() && !contiguous {
                self.flush_run(&mut run, &mut run_pos_inc, dst);
            }
            if run.is_empty() {
                run_pos_inc = Some(*pos_inc);
            }
            let mut char_start = *start;
            for ch in text.chars() {
                let u16_len = u32::try_from(ch.len_utf16()).unwrap_or(1);
                let char_end = char_start.saturating_add(u16_len);
                run.push((ch, char_start, char_end, *kind));
                char_start = char_end;
            }
            run_end = Some(*end);
        }
        self.flush_run(&mut run, &mut run_pos_inc, dst);
    }
}

// ---------------------------------------------------------------------------
// 14. `decimal_digit` token filter
// ---------------------------------------------------------------------------

/// `decimal_digit` token filter folding Unicode decimal digits into ASCII `0`–`9`.
#[derive(Debug, Default, Clone, Copy)]
pub struct DecimalDigitFilter;

impl DecimalDigitFilter {
    /// Creates a new [`DecimalDigitFilter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

fn fold_decimal_digit(ch: char) -> Option<char> {
    let cp = ch as u32;
    // Common Unicode decimal digit blocks (base zero code point):
    const ZERO_BASES: &[u32] = &[
        0x0660, // Arabic-Indic
        0x06F0, // Extended Arabic-Indic
        0x07C0, // NKo
        0x0966, // Devanagari
        0x09E6, // Bengali
        0x0A66, // Gurmukhi
        0x0AE6, // Gujarati
        0x0B66, // Oriya
        0x0BE6, // Tamil
        0x0C66, // Telugu
        0x0CE6, // Kannada
        0x0D66, // Malayalam
        0x0E50, // Thai
        0x0ED0, // Lao
        0x0F20, // Tibetan
        0x1040, // Myanmar
        0x17E0, // Khmer
        0x1810, // Mongolian
        0xFF10, // Fullwidth
    ];
    for &base in ZERO_BASES {
        if cp >= base && cp < base + 10 {
            return char::from_u32(u32::from(b'0') + (cp - base));
        }
    }
    None
}

impl TokenFilter for DecimalDigitFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if token.text.is_ascii() {
            out.emit(token);
            return;
        }
        let mut changed = false;
        let mut buf = String::with_capacity(token.text.len());
        for ch in token.text.chars() {
            if let Some(d) = fold_decimal_digit(ch) {
                buf.push(d);
                changed = true;
            } else {
                buf.push(ch);
            }
        }
        if changed {
            out.emit_with_text(token, &buf);
        } else {
            out.emit(token);
        }
    }
}

// ---------------------------------------------------------------------------
// 15. `keep` token filter
// ---------------------------------------------------------------------------

/// `keep` token filter retaining only tokens present in `keep_words`.
#[derive(Debug, Clone)]
pub struct KeepWordsFilter {
    words: HashSet<String>,
    keep_words_case: bool,
}

impl KeepWordsFilter {
    /// Creates a new [`KeepWordsFilter`].
    #[must_use]
    pub fn new(keep_words: Vec<String>, keep_words_case: bool) -> Self {
        let words = keep_words
            .into_iter()
            .map(|w| if keep_words_case { w } else { w.to_lowercase() })
            .collect();
        Self {
            words,
            keep_words_case,
        }
    }
}

impl TokenFilter for KeepWordsFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let matched = if self.keep_words_case {
            self.words.contains(token.text)
        } else {
            self.words.contains(&token.text.to_lowercase())
        };
        if matched {
            out.emit(token);
        }
    }
}

// ---------------------------------------------------------------------------
// 16. `keep_types` token filter
// ---------------------------------------------------------------------------

/// Mode for [`KeepTypesFilter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KeepTypesMode {
    /// Retain tokens whose type is in the configured set (`include`).
    #[default]
    Include,
    /// Drop tokens whose type is in the configured set (`exclude`).
    Exclude,
}

/// `keep_types` token filter filtering tokens by their Lucene/OpenSearch token type string.
#[derive(Debug, Clone)]
pub struct KeepTypesFilter {
    types: HashSet<String>,
    mode: KeepTypesMode,
}

impl KeepTypesFilter {
    /// Creates a new [`KeepTypesFilter`].
    #[must_use]
    pub fn new(types: Vec<String>, mode: KeepTypesMode) -> Self {
        Self {
            types: types.into_iter().collect(),
            mode,
        }
    }
}

impl TokenFilter for KeepTypesFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let in_set = self.types.contains(token.kind.as_str());
        let keep = match self.mode {
            KeepTypesMode::Include => in_set,
            KeepTypesMode::Exclude => !in_set,
        };
        if keep {
            out.emit(token);
        }
    }
}

// ---------------------------------------------------------------------------
// 17. `keyword_marker` token filter
// ---------------------------------------------------------------------------

/// `keyword_marker` token filter marking matching tokens with `is_keyword = true`.
#[derive(Debug, Clone)]
pub struct KeywordMarkerFilter {
    keywords: HashSet<String>,
    pattern: Option<Regex>,
    ignore_case: bool,
}

impl KeywordMarkerFilter {
    /// Creates a new [`KeywordMarkerFilter`].
    pub fn new(
        keywords: Vec<String>,
        keywords_pattern: Option<&str>,
        ignore_case: bool,
    ) -> QuorixResult<Self> {
        let set = keywords
            .into_iter()
            .map(|k| if ignore_case { k.to_lowercase() } else { k })
            .collect();
        let pattern = match keywords_pattern {
            Some(pat) => {
                let re_pat = if ignore_case {
                    format!("(?i){pat}")
                } else {
                    pat.to_owned()
                };
                Some(
                    Regex::new(&re_pat).map_err(|e| QuorixError::IllegalArgument {
                        reason: format!("invalid keywords_pattern [{pat}]: {e}"),
                    })?,
                )
            }
            None => None,
        };
        Ok(Self {
            keywords: set,
            pattern,
            ignore_case,
        })
    }
}

impl TokenFilter for KeywordMarkerFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let kw_match = if self.ignore_case {
            self.keywords.contains(&token.text.to_lowercase())
        } else {
            self.keywords.contains(token.text)
        };
        let re_match = self
            .pattern
            .as_ref()
            .is_some_and(|re| re.is_match(token.text));
        if kw_match || re_match {
            out.emit_with_keyword(token, true);
        } else {
            out.emit(token);
        }
    }
}

// ---------------------------------------------------------------------------
// 18. `keyword_repeat` token filter
// ---------------------------------------------------------------------------

/// `keyword_repeat` token filter emitting each token twice at the same position: first as a
/// keyword (`is_keyword = true`) and second as a normal token (`pos_inc = 0, is_keyword = false`).
#[derive(Debug, Default, Clone, Copy)]
pub struct KeywordRepeatFilter;

impl KeywordRepeatFilter {
    /// Creates a new [`KeywordRepeatFilter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl TokenFilter for KeywordRepeatFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit_with_keyword(token, true);
        out.emit_custom(
            token.text,
            token.start_utf16,
            token.end_utf16,
            0,
            token.pos_len,
            token.kind,
            false,
        );
    }
}

// ---------------------------------------------------------------------------
// 19. `pattern_capture` token filter
// ---------------------------------------------------------------------------

/// `pattern_capture` token filter emitting regex capture groups at the same position.
#[derive(Debug, Clone)]
pub struct PatternCaptureGroupFilter {
    patterns: Vec<Regex>,
    preserve_original: bool,
}

impl PatternCaptureGroupFilter {
    /// Compiles regex patterns into a [`PatternCaptureGroupFilter`].
    pub fn new(raw_patterns: &[String], preserve_original: bool) -> QuorixResult<Self> {
        let mut patterns = Vec::with_capacity(raw_patterns.len());
        for p in raw_patterns {
            patterns.push(Regex::new(p).map_err(|e| QuorixError::IllegalArgument {
                reason: format!("invalid pattern_capture regex [{p}]: {e}"),
            })?);
        }
        Ok(Self {
            patterns,
            preserve_original,
        })
    }
}

impl TokenFilter for PatternCaptureGroupFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let mut emitted = false;
        let mut seen: FastHashSet<String> = FastHashSet::new();
        if self.preserve_original {
            out.emit(token);
            seen.insert(token.text.to_owned());
            emitted = true;
        }
        for re in &self.patterns {
            for caps in re.captures_iter(token.text) {
                for group in caps.iter().skip(1).flatten() {
                    let s = group.as_str();
                    if !s.is_empty() && seen.insert(s.to_owned()) {
                        let pos_inc = if emitted { 0 } else { token.pos_inc };
                        out.emit_custom(
                            s,
                            token.start_utf16,
                            token.end_utf16,
                            pos_inc,
                            1,
                            token.kind,
                            false,
                        );
                        emitted = true;
                    }
                }
            }
        }
        if !emitted && !self.preserve_original {
            out.emit(token);
        }
    }
}

// ---------------------------------------------------------------------------
// 20. `pattern_replace` token filter
// ---------------------------------------------------------------------------

/// `pattern_replace` token filter replacing regex matches inside each token's text.
#[derive(Debug, Clone)]
pub struct PatternReplaceTokenFilter {
    pattern: Regex,
    replacement: String,
    all: bool,
}

impl PatternReplaceTokenFilter {
    /// Creates a new [`PatternReplaceTokenFilter`].
    pub fn new(pattern: &str, replacement: String, all: bool) -> QuorixResult<Self> {
        let re = Regex::new(pattern).map_err(|e| QuorixError::IllegalArgument {
            reason: format!("invalid pattern_replace regex [{pattern}]: {e}"),
        })?;
        Ok(Self {
            pattern: re,
            replacement,
            all,
        })
    }
}

impl TokenFilter for PatternReplaceTokenFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let replaced = if self.all {
            self.pattern
                .replace_all(token.text, self.replacement.as_str())
        } else {
            self.pattern.replace(token.text, self.replacement.as_str())
        };
        if replaced.as_ref() == token.text {
            out.emit(token);
        } else {
            out.emit_with_text(token, replaced.as_ref());
        }
    }
}

// ---------------------------------------------------------------------------
// 21. `remove_duplicates` token filter
// ---------------------------------------------------------------------------

/// `remove_duplicates` token filter eliminating duplicate term strings sharing the same position
/// (commonly paired with `keyword_repeat` + stemmer).
#[derive(Debug, Default, Clone, Copy)]
pub struct RemoveDuplicatesTokenFilter;

impl RemoveDuplicatesTokenFilter {
    /// Creates a new [`RemoveDuplicatesTokenFilter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl TokenFilter for RemoveDuplicatesTokenFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
    }

    fn is_stream_filter(&self) -> bool {
        true
    }

    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        dst.clear();
        let mut seen: FastHashSet<String> = FastHashSet::new();
        let mut pending_pos_inc = 0u32;
        for (mut tok, kw) in src.iter_tokens_with_keyword() {
            if tok.pos_inc > 0 {
                seen.clear();
            }
            if seen.insert(tok.text.to_owned()) {
                tok.pos_inc = tok.pos_inc.saturating_add(pending_pos_inc);
                pending_pos_inc = 0;
                dst.push_token_ref_with_keyword(tok, kw);
            } else {
                pending_pos_inc = pending_pos_inc.saturating_add(tok.pos_inc);
            }
        }
    }
}
