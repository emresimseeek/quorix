//! Structural, n-gram, shingle, keyword, pattern, CJK, and utility token filters.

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
                    token.pos_len,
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
                token.pos_len,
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
                reason: if min_gram == 0 {
                    "minGram must be greater than zero".to_owned()
                } else {
                    "minGram must not be greater than maxGram".to_owned()
                },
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
                token.pos_len,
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
                token.pos_len,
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
        if config.max_shingle_size < 2 {
            return Err(QuorixError::IllegalArgument {
                reason: "Max shingle size must be >= 2".to_owned(),
            });
        }
        if config.min_shingle_size < 1 {
            return Err(QuorixError::IllegalArgument {
                reason: "Min shingle size must be >= 1".to_owned(),
            });
        }
        if config.min_shingle_size > config.max_shingle_size {
            return Err(QuorixError::IllegalArgument {
                reason: "Min shingle size must be <= max shingle size".to_owned(),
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
        ShingleRun::new(&self.config, src).run(dst);
    }
}

/// One element of the shingle input window.
struct WindowToken {
    text: String,
    start: u32,
    end: u32,
    kind: TokenKind,
    keyword: bool,
    filler: bool,
}

/// One run of Lucene's `ShingleFilter` over a token buffer: every input token, stacked ones
/// included, is its own window element; gaps of more than one position become filler tokens.
struct ShingleRun<'a> {
    cfg: &'a ShingleConfig,
    input: Vec<(WindowToken, u32)>,
    next: usize,
    window: std::collections::VecDeque<WindowToken>,
    pending: Option<usize>,
    fillers_left: usize,
    next_is_pending: bool,
    exhausted: bool,
    gram_value: usize,
    gram_previous: usize,
    gram_min: usize,
    output_here: bool,
    no_shingle_output: bool,
    builder: String,
}

impl<'a> ShingleRun<'a> {
    fn new(cfg: &'a ShingleConfig, src: &TokenBuffer) -> Self {
        let input = src
            .iter_tokens_with_keyword()
            .map(|(t, keyword)| {
                (
                    WindowToken {
                        text: t.text.to_owned(),
                        start: t.start_utf16,
                        end: t.end_utf16,
                        kind: t.kind,
                        keyword,
                        filler: false,
                    },
                    t.pos_inc,
                )
            })
            .collect();
        let gram_min = if cfg.output_unigrams {
            1
        } else {
            cfg.min_shingle_size
        };
        Self {
            cfg,
            input,
            next: 0,
            window: std::collections::VecDeque::new(),
            pending: None,
            fillers_left: 0,
            next_is_pending: false,
            exhausted: false,
            gram_value: gram_min,
            gram_previous: gram_min,
            gram_min,
            output_here: false,
            no_shingle_output: true,
            builder: String::new(),
        }
    }

    fn clone_of(&self, idx: usize, filler: bool) -> WindowToken {
        let t = &self.input[idx].0;
        if filler {
            WindowToken {
                text: self.cfg.filler_token.clone(),
                start: t.start,
                end: t.start,
                kind: t.kind,
                keyword: t.keyword,
                filler: true,
            }
        } else {
            WindowToken {
                text: t.text.clone(),
                start: t.start,
                end: t.end,
                kind: t.kind,
                keyword: t.keyword,
                filler: false,
            }
        }
    }

    fn next_token(&mut self) -> Option<WindowToken> {
        if self.fillers_left > 0 {
            let idx = self.pending?;
            self.fillers_left -= 1;
            return Some(self.clone_of(idx, true));
        }
        if self.next_is_pending {
            self.next_is_pending = false;
            let idx = self.pending?;
            return Some(self.clone_of(idx, false));
        }
        if self.exhausted || self.next >= self.input.len() {
            self.exhausted = true;
            return None;
        }
        let idx = self.next;
        self.next += 1;
        let pos_inc = self.input[idx].1;
        if pos_inc > 1 {
            let gaps = (pos_inc as usize - 1).min(self.cfg.max_shingle_size - 1);
            self.pending = Some(idx);
            self.next_is_pending = true;
            self.fillers_left = gaps - 1;
            return Some(self.clone_of(idx, true));
        }
        Some(self.clone_of(idx, false))
    }

    fn shift_window(&mut self) {
        self.window.pop_front();
        while self.window.len() < self.cfg.max_shingle_size {
            match self.next_token() {
                Some(t) => self.window.push_back(t),
                None => break,
            }
        }
        if self.cfg.output_unigrams_if_no_shingles
            && self.no_shingle_output
            && self.gram_min > 1
            && self.window.len() < self.cfg.min_shingle_size
        {
            self.gram_min = 1;
        }
        self.gram_value = self.gram_min;
        self.gram_previous = self.gram_min;
        self.output_here = false;
    }

    fn advance_gram(&mut self) {
        self.gram_previous = self.gram_value;
        if self.gram_value == 1 {
            self.gram_value = self.cfg.min_shingle_size;
        } else if self.gram_value == self.cfg.max_shingle_size {
            self.gram_value = self.gram_min;
            self.gram_previous = self.gram_min;
        } else {
            self.gram_value += 1;
        }
    }

    fn run(mut self, dst: &mut TokenBuffer) {
        loop {
            let mut built = 0;
            if self.gram_value == self.gram_min || self.window.len() < self.gram_value {
                self.shift_window();
                self.builder.clear();
            } else {
                built = self.gram_previous;
            }
            if self.window.len() < self.gram_value {
                return;
            }
            let mut all_filler = true;
            let mut last_end = 0;
            let mut gram_num = 1;
            let mut i = 0;
            while i < self.window.len() && built < self.gram_value {
                let (filler, end) = (self.window[i].filler, self.window[i].end);
                last_end = end;
                if built < gram_num {
                    if built > 0 {
                        self.builder.push_str(&self.cfg.token_separator);
                    }
                    self.builder.push_str(&self.window[i].text);
                    built += 1;
                }
                if all_filler && filler {
                    if gram_num == self.gram_value {
                        self.advance_gram();
                    }
                } else {
                    all_filler = false;
                }
                gram_num += 1;
                i += 1;
            }
            if all_filler || built != self.gram_value {
                return;
            }
            let first = &self.window[0];
            let (kind, keyword) = if self.gram_value > 1 {
                self.no_shingle_output = false;
                (TokenKind::Shingle, first.keyword)
            } else {
                (first.kind, first.keyword)
            };
            let pos_len = if self.cfg.output_unigrams {
                built
            } else {
                (built + 1).saturating_sub(self.cfg.min_shingle_size).max(1)
            };
            dst.push_token_with_keyword(
                &self.builder,
                first.start,
                last_end,
                u32::from(!self.output_here),
                pos_len as u32,
                kind,
                keyword,
            );
            self.output_here = true;
            self.advance_gram();
        }
    }
}

// ---------------------------------------------------------------------------
// 4. `truncate` token filter
// ---------------------------------------------------------------------------

/// `truncate` token filter truncating tokens to `length` UTF-16 code units (or code points for v1).
#[derive(Debug, Clone, Copy)]
pub struct TruncateFilter {
    length: usize,
    utf16: bool,
}

impl Default for TruncateFilter {
    fn default() -> Self {
        Self {
            length: 10,
            utf16: true,
        }
    }
}

impl TruncateFilter {
    /// Creates a [`TruncateFilter`] with the given UTF-16 code-unit `length` (default `10`).
    #[must_use]
    pub const fn new(length: usize) -> Self {
        Self {
            length,
            utf16: true,
        }
    }

    /// Creates a [`TruncateFilter`] for the given index analysis version.
    #[must_use]
    pub const fn new_version(length: usize, version: u32) -> Self {
        Self {
            length,
            utf16: version >= crate::CURRENT_ANALYSIS_VERSION,
        }
    }
}

impl TokenFilter for TruncateFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let cut = if self.utf16 {
            let mut used = 0usize;
            let mut found = None;
            for (byte_idx, ch) in token.text.char_indices() {
                let w = ch.len_utf16();
                if used + w > self.length {
                    found = Some(byte_idx);
                    break;
                }
                used += w;
            }
            found
        } else {
            token
                .text
                .char_indices()
                .nth(self.length)
                .map(|(byte_idx, _)| byte_idx)
        };
        if let Some(byte_idx) = cut {
            out.emit_with_text(token, &token.text[..byte_idx]);
        } else {
            out.emit(token);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. `length` token filter
// ---------------------------------------------------------------------------

/// `length` token filter dropping tokens shorter than `min` or longer than `max` units.
#[derive(Debug, Clone, Copy)]
pub struct LengthFilter {
    min: usize,
    max: usize,
    utf16: bool,
}

impl LengthFilter {
    /// Creates a validated [`LengthFilter`] measuring UTF-16 code units.
    pub fn new(min: usize, max: usize) -> QuorixResult<Self> {
        Self::new_version(min, max, crate::CURRENT_ANALYSIS_VERSION)
    }

    /// Creates a validated [`LengthFilter`] for the given index analysis version.
    pub fn new_version(min: usize, max: usize, version: u32) -> QuorixResult<Self> {
        if min > max {
            return Err(QuorixError::IllegalArgument {
                reason: "maximum length must not be greater than minimum length".to_owned(),
            });
        }
        Ok(Self {
            min,
            max,
            utf16: version >= crate::CURRENT_ANALYSIS_VERSION,
        })
    }
}

impl TokenFilter for LengthFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let len = if self.utf16 {
            token.text.encode_utf16().count()
        } else {
            token.text.chars().count()
        };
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
            let (ch, start, end, _) = run[0];
            let mut buf = [0u8; 4];
            let text = ch.encode_utf8(&mut buf);
            dst.push_token_with_keyword(
                text,
                start,
                end,
                base_pos_inc,
                1,
                TokenKind::Single,
                false,
            );
        } else if self.output_unigrams {
            for (idx, &(ch, start, end, _)) in run.iter().enumerate() {
                let mut buf = [0u8; 4];
                let text = ch.encode_utf8(&mut buf);
                let pos_inc = if idx == 0 { base_pos_inc } else { 1 };
                dst.push_token_with_keyword(text, start, end, pos_inc, 1, TokenKind::Single, false);
                if let Some(&(b, _, bend, _)) = run.get(idx + 1) {
                    let text = format!("{ch}{b}");
                    dst.push_token_with_keyword(&text, start, bend, 0, 2, TokenKind::Double, false);
                }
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
    ignore_case: bool,
}

impl KeepWordsFilter {
    /// Creates a new [`KeepWordsFilter`]; `ignore_case` is the `keep_words_case` setting.
    #[must_use]
    pub fn new(keep_words: Vec<String>, ignore_case: bool) -> Self {
        let words = keep_words
            .into_iter()
            .map(|w| if ignore_case { w.to_lowercase() } else { w })
            .collect();
        Self { words, ignore_case }
    }
}

impl TokenFilter for KeepWordsFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let matched = if self.ignore_case {
            self.words.contains(&token.text.to_lowercase())
        } else {
            self.words.contains(token.text)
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
                    Regex::new(&crate::extra_tokenizers::rewrite_java_ascii_shorthands(
                        &re_pat,
                    ))
                    .map_err(|e| QuorixError::IllegalArgument {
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
            patterns.push(
                Regex::new(&crate::extra_tokenizers::rewrite_java_ascii_shorthands(p)).map_err(
                    |e| QuorixError::IllegalArgument {
                        reason: format!("invalid pattern_capture regex [{p}]: {e}"),
                    },
                )?,
            );
        }
        Ok(Self {
            patterns,
            preserve_original,
        })
    }
}

/// Group spans of the matches of one pattern: `(start, end)` byte ranges, `None` for a group
/// that did not take part in the match.
type CaptureSpans = Vec<Vec<Option<(usize, usize)>>>;

impl PatternCaptureGroupFilter {
    fn spans(&self, text: &str) -> Vec<CaptureSpans> {
        self.patterns
            .iter()
            .map(|re| {
                re.captures_iter(text)
                    .map(|caps| {
                        (1..caps.len())
                            .map(|g| caps.get(g).map(|m| (m.start(), m.end())))
                            .collect()
                    })
                    .collect()
            })
            .collect()
    }

    /// Picks the next capture the way Lucene does: the pattern whose current group starts first.
    fn next_capture(
        &self,
        text_len: usize,
        spans: &[CaptureSpans],
        next_match: &mut [usize],
        group: &mut [i64],
    ) -> Option<(usize, usize, usize)> {
        let mut min_offset = usize::MAX;
        let mut current = None;
        let mut i = 0usize;
        while i < spans.len() {
            if group[i] == -1 {
                if next_match[i] < spans[i].len() {
                    next_match[i] += 1;
                    group[i] = 1;
                } else {
                    group[i] = 0;
                }
            }
            if group[i] != 0 {
                let groups = &spans[i][next_match[i] - 1];
                while (group[i] as usize) < groups.len() + 1 {
                    let (start, end) =
                        groups[group[i] as usize - 1].unwrap_or((usize::MAX, usize::MAX));
                    if start == end || (self.preserve_original && start == 0 && text_len == end) {
                        group[i] += 1;
                        continue;
                    }
                    if start < min_offset {
                        min_offset = start;
                        current = Some((i, start, end));
                    }
                    break;
                }
                if group[i] as usize == groups.len() + 1 {
                    group[i] = -1;
                    continue;
                }
            }
            i += 1;
        }
        current
    }
}

impl TokenFilter for PatternCaptureGroupFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let text = token.text;
        let spans = self.spans(text);
        let mut next_match = vec![0usize; spans.len()];
        let mut group = vec![-1i64; spans.len()];
        let mut emitted = false;
        if self.preserve_original {
            out.emit(token);
            emitted = true;
        }
        while let Some((i, start, end)) =
            self.next_capture(text.len(), &spans, &mut next_match, &mut group)
        {
            group[i] += 1;
            let pos_inc = if emitted { 0 } else { token.pos_inc };
            out.emit_custom(
                &text[start..end],
                token.start_utf16,
                token.end_utf16,
                pos_inc,
                token.pos_len,
                token.kind,
                false,
            );
            emitted = true;
        }
        if !emitted {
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
        let re = Regex::new(&crate::extra_tokenizers::rewrite_java_ascii_shorthands(
            pattern,
        ))
        .map_err(|e| QuorixError::IllegalArgument {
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
