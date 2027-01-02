//! Reusable zero-allocation `CharFilter -> Tokenizer -> TokenFilter` analysis pipeline and
//! composable fixture components.

use std::fmt;
use std::sync::Arc;

use crate::token::{TokenKind, TokenRef, TokenStream};
use crate::utf16::{OffsetCorrector, advance_utf16_cursor, utf8_to_utf16_len};

/// Metadata for a token staged inside [`TokenBuffer`] pointing into its contiguous text arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StagedToken {
    text_start: usize,
    text_end: usize,
    start_utf16: u32,
    end_utf16: u32,
    pos_inc: u32,
    pos_len: u32,
    kind: TokenKind,
    is_keyword: bool,
    term_freq: u32,
}

/// Reusable staging buffer holding token text in a contiguous arena alongside metadata records.
#[derive(Debug, Default)]
pub struct TokenBuffer {
    text_arena: String,
    tokens: Vec<StagedToken>,
    cursor: usize,
    final_offset: u32,
}

impl TokenBuffer {
    /// Creates an empty buffer without allocating.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            text_arena: String::new(),
            tokens: Vec::new(),
            cursor: 0,
            final_offset: 0,
        }
    }

    /// Creates an empty buffer with pre-allocated text and token capacities.
    #[must_use]
    pub fn with_capacity(text_bytes: usize, token_cap: usize) -> Self {
        Self {
            text_arena: String::with_capacity(text_bytes),
            tokens: Vec::with_capacity(token_cap),
            cursor: 0,
            final_offset: 0,
        }
    }

    /// Offset just behind the analysed text, as reported by the tokenizer at the end of the stream.
    #[must_use]
    pub const fn final_offset(&self) -> u32 {
        self.final_offset
    }

    pub(crate) const fn set_final_offset(&mut self, offset: u32) {
        self.final_offset = offset;
    }

    /// Clears staged tokens and resets the read cursor while keeping allocated capacity.
    pub fn clear(&mut self) {
        self.text_arena.clear();
        self.tokens.clear();
        self.cursor = 0;
    }

    /// Applies char-filter offset corrections in place to all currently staged tokens.
    pub(crate) fn correct_offsets(
        &mut self,
        char_filters: &[Box<dyn CharFilter + Send + Sync>],
        char_correctors: &[OffsetCorrector],
    ) {
        if char_filters.is_empty() {
            return;
        }
        let cf_count = char_filters.len();
        for tok in &mut self.tokens {
            for (filter, corrector) in char_filters
                .iter()
                .zip(char_correctors[..cf_count].iter())
                .rev()
            {
                tok.start_utf16 = filter.correct_offset(tok.start_utf16, corrector);
                tok.end_utf16 = filter.correct_offset(tok.end_utf16, corrector);
            }
            if tok.end_utf16 < tok.start_utf16 {
                tok.end_utf16 = tok.start_utf16;
            }
        }
    }

    /// Returns the total number of staged tokens currently stored in this buffer.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Returns `true` when no tokens are staged in this buffer.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Returns `true` when unconsumed tokens remain past the read cursor.
    #[must_use]
    pub fn has_remaining(&self) -> bool {
        self.cursor < self.tokens.len()
    }

    /// Appends a token with explicit text and attributes (`is_keyword = false`).
    pub fn push_token(
        &mut self,
        text: &str,
        start_utf16: u32,
        end_utf16: u32,
        pos_inc: u32,
        pos_len: u32,
        kind: TokenKind,
    ) {
        self.push_token_with_keyword(text, start_utf16, end_utf16, pos_inc, pos_len, kind, false);
    }

    /// Appends a token with explicit text, attributes, and `is_keyword` flag.
    #[allow(clippy::too_many_arguments)]
    pub fn push_token_with_keyword(
        &mut self,
        text: &str,
        start_utf16: u32,
        end_utf16: u32,
        pos_inc: u32,
        pos_len: u32,
        kind: TokenKind,
        is_keyword: bool,
    ) {
        self.push_mapped_text_with_keyword(
            start_utf16,
            end_utf16,
            pos_inc,
            pos_len,
            kind,
            is_keyword,
            |arena| {
                arena.push_str(text);
            },
        );
    }

    /// Appends a copy of `token` into the buffer's reusable arena.
    pub fn push_token_ref(&mut self, token: TokenRef<'_>) {
        self.push_token(
            token.text,
            token.start_utf16,
            token.end_utf16,
            token.pos_inc,
            token.pos_len,
            token.kind,
        );
    }

    /// Appends a copy of `token` with an explicit `is_keyword` flag.
    pub fn push_token_ref_with_keyword(&mut self, token: TokenRef<'_>, is_keyword: bool) {
        self.push_token_with_keyword(
            token.text,
            token.start_utf16,
            token.end_utf16,
            token.pos_inc,
            token.pos_len,
            token.kind,
            is_keyword,
        );
    }

    /// Appends a token whose text is written directly into the reusable arena by `write_text`.
    pub fn push_mapped_text<F>(
        &mut self,
        start_utf16: u32,
        end_utf16: u32,
        pos_inc: u32,
        pos_len: u32,
        kind: TokenKind,
        write_text: F,
    ) where
        F: FnOnce(&mut String),
    {
        self.push_mapped_text_with_keyword(
            start_utf16,
            end_utf16,
            pos_inc,
            pos_len,
            kind,
            false,
            write_text,
        );
    }

    /// Appends a token with `is_keyword` whose text is written directly into the reusable arena.
    #[allow(clippy::too_many_arguments)]
    pub fn push_mapped_text_with_keyword<F>(
        &mut self,
        start_utf16: u32,
        end_utf16: u32,
        pos_inc: u32,
        pos_len: u32,
        kind: TokenKind,
        is_keyword: bool,
        write_text: F,
    ) where
        F: FnOnce(&mut String),
    {
        let text_start = self.text_arena.len();
        write_text(&mut self.text_arena);
        let text_end = self.text_arena.len();
        self.tokens.push(StagedToken {
            text_start,
            text_end,
            start_utf16,
            end_utf16,
            pos_inc,
            pos_len,
            kind,
            is_keyword,
            term_freq: 1,
        });
    }

    /// Sets the term frequency of the most recently staged token.
    pub fn set_last_term_freq(&mut self, term_freq: u32) {
        if let Some(last) = self.tokens.last_mut() {
            last.term_freq = term_freq;
        }
    }

    /// Iterates over staged tokens with their `is_keyword` flag and term frequency.
    pub fn iter_tokens_full(&self) -> impl Iterator<Item = (TokenRef<'_>, bool, u32)> {
        self.tokens.iter().map(|tok| {
            (
                TokenRef {
                    text: &self.text_arena[tok.text_start..tok.text_end],
                    start_utf16: tok.start_utf16,
                    end_utf16: tok.end_utf16,
                    pos_inc: tok.pos_inc,
                    pos_len: tok.pos_len,
                    kind: tok.kind,
                },
                tok.is_keyword,
                tok.term_freq,
            )
        })
    }

    /// Non-consumingly iterates over all staged tokens.
    pub fn iter_tokens(&self) -> impl Iterator<Item = TokenRef<'_>> {
        self.tokens.iter().map(|tok| TokenRef {
            text: &self.text_arena[tok.text_start..tok.text_end],
            start_utf16: tok.start_utf16,
            end_utf16: tok.end_utf16,
            pos_inc: tok.pos_inc,
            pos_len: tok.pos_len,
            kind: tok.kind,
        })
    }

    /// Non-consumingly iterates over all staged tokens together with their `is_keyword` flag.
    pub fn iter_tokens_with_keyword(&self) -> impl Iterator<Item = (TokenRef<'_>, bool)> {
        self.tokens.iter().map(|tok| {
            (
                TokenRef {
                    text: &self.text_arena[tok.text_start..tok.text_end],
                    start_utf16: tok.start_utf16,
                    end_utf16: tok.end_utf16,
                    pos_inc: tok.pos_inc,
                    pos_len: tok.pos_len,
                    kind: tok.kind,
                },
                tok.is_keyword,
            )
        })
    }

    /// Advances the read cursor and yields the next staged token, if any.
    pub fn pop_token(&mut self) -> Option<TokenRef<'_>> {
        let tok = *self.tokens.get(self.cursor)?;
        self.cursor += 1;
        Some(TokenRef {
            text: &self.text_arena[tok.text_start..tok.text_end],
            start_utf16: tok.start_utf16,
            end_utf16: tok.end_utf16,
            pos_inc: tok.pos_inc,
            pos_len: tok.pos_len,
            kind: tok.kind,
        })
    }
}

impl TokenStream for TokenBuffer {
    fn next_token<'a>(&'a mut self) -> Option<TokenRef<'a>> {
        self.pop_token()
    }
}

/// Output sink handed to [`TokenFilter::apply`] for emitting zero, one, or multiple graph tokens.
pub struct TokenEmitter<'a> {
    buffer: &'a mut TokenBuffer,
    emitted: usize,
    default_keyword: bool,
}

impl<'a> TokenEmitter<'a> {
    /// Creates an emitter targeting `buffer`.
    pub fn new(buffer: &'a mut TokenBuffer) -> Self {
        Self {
            buffer,
            emitted: 0,
            default_keyword: false,
        }
    }

    /// Creates an emitter targeting `buffer` that propagates `default_keyword` by default.
    pub fn with_default_keyword(buffer: &'a mut TokenBuffer, default_keyword: bool) -> Self {
        Self {
            buffer,
            emitted: 0,
            default_keyword,
        }
    }

    /// Emits `token` verbatim (preserving `default_keyword`).
    pub fn emit(&mut self, token: TokenRef<'_>) {
        self.buffer
            .push_token_ref_with_keyword(token, self.default_keyword);
        self.emitted += 1;
    }

    /// Emits `token` with an explicit `is_keyword` flag.
    pub fn emit_with_keyword(&mut self, token: TokenRef<'_>, is_keyword: bool) {
        self.buffer.push_token_ref_with_keyword(token, is_keyword);
        self.emitted += 1;
    }

    /// Emits a token preserving `base`'s offsets, graph attributes, kind, and `default_keyword`
    /// with replacement text.
    pub fn emit_with_text(&mut self, base: TokenRef<'_>, text: &str) {
        self.emit_with_text_and_keyword(base, text, self.default_keyword);
    }

    /// Emits a token preserving `base`'s offsets, graph attributes, and kind with replacement
    /// text and an explicit `is_keyword` flag.
    pub fn emit_with_text_and_keyword(&mut self, base: TokenRef<'_>, text: &str, is_keyword: bool) {
        self.buffer.push_token_with_keyword(
            text,
            base.start_utf16,
            base.end_utf16,
            base.pos_inc,
            base.pos_len,
            base.kind,
            is_keyword,
        );
        self.emitted += 1;
    }

    /// Emits a token preserving `base`'s offsets, graph attributes, and kind while writing text
    /// directly into the reusable scratch arena.
    pub fn emit_mapped_text<F>(&mut self, base: TokenRef<'_>, write_text: F)
    where
        F: FnOnce(&mut String),
    {
        self.emit_custom_mapped(
            base.start_utf16,
            base.end_utf16,
            base.pos_inc,
            base.pos_len,
            base.kind,
            write_text,
        );
    }

    /// Emits a token with explicit offsets, graph attributes, and kind written directly into the
    /// reusable scratch arena.
    pub fn emit_custom_mapped<F>(
        &mut self,
        start_utf16: u32,
        end_utf16: u32,
        pos_inc: u32,
        pos_len: u32,
        kind: TokenKind,
        write_text: F,
    ) where
        F: FnOnce(&mut String),
    {
        self.buffer.push_mapped_text_with_keyword(
            start_utf16,
            end_utf16,
            pos_inc,
            pos_len,
            kind,
            self.default_keyword,
            write_text,
        );
        self.emitted += 1;
    }

    /// Emits a token with explicit offsets, graph attributes, kind, and `is_keyword` flag.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_custom(
        &mut self,
        text: &str,
        start_utf16: u32,
        end_utf16: u32,
        pos_inc: u32,
        pos_len: u32,
        kind: TokenKind,
        is_keyword: bool,
    ) {
        self.buffer.push_token_with_keyword(
            text,
            start_utf16,
            end_utf16,
            pos_inc,
            pos_len,
            kind,
            is_keyword,
        );
        self.emitted += 1;
    }

    /// Emits a stacked synonym (`pos_inc = 0`, [`TokenKind::Synonym`]) sharing `base`'s UTF-16 span.
    pub fn emit_synonym(&mut self, base: TokenRef<'_>, text: &str, pos_len: u32) {
        self.buffer.push_token_with_keyword(
            text,
            base.start_utf16,
            base.end_utf16,
            0,
            pos_len,
            TokenKind::Synonym,
            false,
        );
        self.emitted += 1;
    }

    /// Sets the term frequency of the token emitted last.
    pub fn set_last_term_freq(&mut self, term_freq: u32) {
        self.buffer.set_last_term_freq(term_freq);
    }

    /// Returns the number of tokens emitted through this sink during the current filter call.
    #[must_use]
    pub const fn emitted_count(&self) -> usize {
        self.emitted
    }
}

/// Reusable tokenizer scan state holding byte position, UTF-16 offset cursor, and tokenizer state.
#[derive(Debug, Default, Clone)]
pub struct TokenizerCursor {
    /// Current UTF-8 byte offset inside the active input string.
    pub byte_pos: usize,
    /// Current UTF-16 code-unit offset corresponding to `utf16_byte_pos`.
    pub utf16_pos: u32,
    /// UTF-8 byte offset paired with `utf16_pos`.
    pub utf16_byte_pos: usize,
    /// Whether the active input string is pure ASCII (O(1) offset fast path).
    pub is_ascii: bool,
    /// Tokenizer-private state slot (for example DFA mode or unigram buffer cursor).
    pub state: u32,
    /// Ends of the next segments in bytes, the nearest one last. Dictionary segmentation reads a
    /// whole run of text to find one word, so all words of the run are kept.
    pub(crate) segment_ends: Vec<usize>,
}

impl TokenizerCursor {
    /// Creates a zeroed cursor ready to be reset on an input string.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            byte_pos: 0,
            utf16_pos: 0,
            utf16_byte_pos: 0,
            is_ascii: true,
            state: 0,
            segment_ends: Vec::new(),
        }
    }

    /// Resets the cursor to the start of `input` and caches its ASCII status.
    pub fn reset(&mut self, input: &str) {
        self.byte_pos = 0;
        self.utf16_pos = 0;
        self.utf16_byte_pos = 0;
        self.is_ascii = input.is_ascii();
        self.state = 0;
        self.segment_ends.clear();
    }

    /// Advances (or rewinds) the UTF-16 offset tracker to `target_byte` and returns its UTF-16 offset.
    pub fn advance_utf16(&mut self, input: &str, target_byte: usize) -> u32 {
        advance_utf16_cursor(
            input,
            self.is_ascii,
            &mut self.utf16_byte_pos,
            &mut self.utf16_pos,
            target_byte,
        )
    }
}

/// Character-level preprocessor transforming raw text before tokenization while recording offset
/// corrections for accurate downstream UTF-16 highlighting.
pub trait CharFilter {
    /// Transforms `input` into `out` (assumed cleared by the caller) and records shifts in `offsets`.
    fn apply(&self, input: &str, out: &mut String, offsets: &mut OffsetCorrector);

    /// Maps a UTF-16 offset in this filter's output space back to its input space.
    fn correct_offset(&self, current_utf16: u32, offsets: &OffsetCorrector) -> u32 {
        offsets.correct_offset(current_utf16)
    }
}

/// Zero-allocation stateless tokenizer operating on a caller-provided [`TokenizerCursor`].
pub trait Tokenizer {
    /// Initializes `cursor` for a new input string.
    fn reset_cursor(&self, input: &str, cursor: &mut TokenizerCursor) {
        cursor.reset(input);
    }

    /// Yields the next token slice borrowing directly from `input`.
    fn next_token<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>>;

    /// Returns any trailing skipped position increments after EOF (default `0`).
    fn trailing_pos_inc(&self, _input: &str, _cursor: &TokenizerCursor) -> u32 {
        0
    }

    /// Returns `true` when this tokenizer emits tokens through [`Self::tokenize_into`] instead of
    /// zero-copy [`Self::next_token`].
    fn is_buffered(&self) -> bool {
        false
    }

    /// Optional bulk tokenization path for tokenizers that normalize or synthesize token text.
    /// Returns `true` when handled and `out` has been populated with all tokens for `input`.
    fn tokenize_into(&self, _input: &str, _out: &mut TokenBuffer) -> bool {
        false
    }

    /// Optional precomputed sparse query token weight for `token` (e.g. IDF tables for
    /// `bert-uncased` and `mbert-uncased`). Returns `None` for ordinary analyzers.
    fn sparse_token_weight(&self, _token: &str) -> Option<f32> {
        None
    }

    /// Returns `Some(max_token_length)` when this tokenizer is [`StandardTokenizer`], enabling the
    /// fused ASCII fast path inside [`Analyzer`].
    fn standard_max_token_length(&self) -> Option<usize> {
        None
    }
}

/// A [`TokenStream`] that can be rewound onto a new input slice while reusing allocated buffers.
pub trait ResettableTokenStream<'a>: TokenStream {
    /// Resets stream state to analyze `input` from the beginning.
    fn reset(&mut self, input: &'a str);
}

/// Streaming token filter emitting zero (drop), one (rewrite/pass), or multiple (graph expansion)
/// tokens into `out` without allocating per token.
pub trait TokenFilter {
    /// Transforms a single incoming token and writes zero or more output tokens via `out`.
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>);

    /// Keyword-aware transform invoked by pipeline stages to honor `KeywordAttribute`.
    ///
    /// Stemmers override this method to pass `is_keyword == true` tokens through unchanged.
    /// By default this delegates to [`Self::apply`], and [`TokenEmitter`] preserves `is_keyword`.
    fn apply_with_keyword(
        &self,
        token: TokenRef<'_>,
        is_keyword: bool,
        out: &mut TokenEmitter<'_>,
    ) {
        let _ = is_keyword;
        self.apply(token, out);
    }

    /// Returns `true` if this filter requires buffering the full token stream before emitting
    /// (for example `synonym_graph`, `shingle`, `unique`, `remove_duplicates`, `flatten_graph`).
    fn is_stream_filter(&self) -> bool {
        false
    }

    /// Returns `true` if the filter can emit tokens that span several positions.
    fn may_emit_graph(&self) -> bool {
        false
    }

    /// Position increment left after the end of a stream (e.g. `fingerprint` leaves 1).
    fn trailing_pos_inc(&self) -> u32 {
        0
    }

    /// Transforms a complete buffered token stream into `dst`.
    ///
    /// Invoked when [`Self::is_stream_filter`] returns `true`. The default implementation delegates
    /// token-by-token via [`Self::apply_with_keyword`].
    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        let mut pending = 0u32;
        run_token_by_token_stage(self, &mut pending, src, dst);
    }

    /// Returns `true` if this filter is multi-term aware (matching Lucene
    /// `MultiTermAwareComponent`), such as `lowercase`, `uppercase`, `asciifolding`,
    /// `icu_normalizer`, or `icu_folding`.
    fn is_multi_term_aware(&self) -> bool {
        false
    }

    /// Returns `true` for the single-pass 1:1 Unicode simple lowercase filter (`Root`), enabling
    /// direct pipeline execution without staging buffers or virtual dispatch per token.
    fn is_root_lowercase(&self) -> bool {
        false
    }

    /// Appends the 1:1 Unicode simple lowercase form of `tail` to `out`.
    fn lowercase_root_tail_into(&self, tail: &str, out: &mut String) {
        for ch in tail.chars() {
            for lower in ch.to_lowercase() {
                out.push(lower);
            }
        }
    }
}

/// Standalone zero-allocation [`TokenStream`] adapter over any [`Tokenizer`].
pub struct TokenizerStream<'t, 'i, T: Tokenizer + ?Sized> {
    tokenizer: &'t T,
    input: &'i str,
    cursor: TokenizerCursor,
}

impl<'t, 'i, T: Tokenizer + ?Sized> TokenizerStream<'t, 'i, T> {
    /// Creates a new stream over `input` driven by `tokenizer`.
    pub fn new(tokenizer: &'t T, input: &'i str) -> Self {
        let mut cursor = TokenizerCursor::new();
        tokenizer.reset_cursor(input, &mut cursor);
        Self {
            tokenizer,
            input,
            cursor,
        }
    }
}

impl<T: Tokenizer + ?Sized> TokenStream for TokenizerStream<'_, '_, T> {
    fn next_token<'a>(&'a mut self) -> Option<TokenRef<'a>> {
        self.tokenizer.next_token(self.input, &mut self.cursor)
    }
}

impl<'i, T: Tokenizer + ?Sized> ResettableTokenStream<'i> for TokenizerStream<'_, 'i, T> {
    fn reset(&mut self, input: &'i str) {
        self.input = input;
        self.tokenizer.reset_cursor(input, &mut self.cursor);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveText {
    Original,
    BufA,
    BufB,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReadyStage {
    StageA,
    StageB,
}

/// Reusable scratch state shared across documents so steady-state analysis allocates 0 bytes.
#[derive(Debug)]
pub struct AnalysisScratch {
    char_buf_a: String,
    char_buf_b: String,
    active_text: ActiveText,
    char_correctors: Vec<OffsetCorrector>,
    tokenizer_cursor: TokenizerCursor,
    stage_a: TokenBuffer,
    stage_b: TokenBuffer,
    ready_stage: ReadyStage,
    pending_pos_inc: Vec<u32>,
    stream_buffered: bool,
    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
    fast_block: crate::simd_ascii::FastBlockState,
}

impl Default for AnalysisScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl AnalysisScratch {
    /// Creates empty scratch buffers without allocating.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            char_buf_a: String::new(),
            char_buf_b: String::new(),
            active_text: ActiveText::Original,
            char_correctors: Vec::new(),
            tokenizer_cursor: TokenizerCursor::new(),
            stage_a: TokenBuffer::new(),
            stage_b: TokenBuffer::new(),
            ready_stage: ReadyStage::StageA,
            pending_pos_inc: Vec::new(),
            stream_buffered: false,
            #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
            fast_block: crate::simd_ascii::FastBlockState::new(),
        }
    }

    /// Creates scratch buffers pre-sized to eliminate warmup allocations for expected workloads.
    #[must_use]
    pub fn with_capacity(
        text_bytes: usize,
        staged_tokens: usize,
        char_filter_count: usize,
        token_filter_count: usize,
    ) -> Self {
        let mut char_correctors = Vec::with_capacity(char_filter_count);
        for _ in 0..char_filter_count {
            char_correctors.push(OffsetCorrector::with_capacity(staged_tokens));
        }
        Self {
            char_buf_a: String::with_capacity(text_bytes),
            char_buf_b: String::with_capacity(text_bytes),
            active_text: ActiveText::Original,
            char_correctors,
            tokenizer_cursor: TokenizerCursor::new(),
            stage_a: TokenBuffer::with_capacity(text_bytes, staged_tokens),
            stage_b: TokenBuffer::with_capacity(text_bytes, staged_tokens),
            ready_stage: ReadyStage::StageA,
            pending_pos_inc: vec![0; token_filter_count],
            stream_buffered: false,
            #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
            fast_block: crate::simd_ascii::FastBlockState::new(),
        }
    }

    /// Clears all buffered state while retaining allocated capacities for subsequent documents.
    pub fn clear(&mut self) {
        self.char_buf_a.clear();
        self.char_buf_b.clear();
        self.active_text = ActiveText::Original;
        for corrector in &mut self.char_correctors {
            corrector.clear();
        }
        self.tokenizer_cursor = TokenizerCursor::new();
        self.stage_a.clear();
        self.stage_b.clear();
        self.ready_stage = ReadyStage::StageA;
        self.pending_pos_inc.fill(0);
        self.stream_buffered = false;
        #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
        {
            self.fast_block.active = false;
        }
    }

    fn has_ready_token(&self) -> bool {
        match self.ready_stage {
            ReadyStage::StageA => self.stage_a.has_remaining(),
            ReadyStage::StageB => self.stage_b.has_remaining(),
        }
    }

    fn pop_ready_token(&mut self) -> Option<TokenRef<'_>> {
        match self.ready_stage {
            ReadyStage::StageA => self.stage_a.pop_token(),
            ReadyStage::StageB => self.stage_b.pop_token(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FastMode {
    None,
    RootLowercase,
    StandardLowercase { max_token_length: usize },
    StandardLowercaseThenFilters { max_token_length: usize },
}

/// Composed `CharFilter* -> Tokenizer -> TokenFilter*` analyzer definition.
pub struct Analyzer {
    base: Option<Arc<Analyzer>>,
    char_filters: Vec<Box<dyn CharFilter + Send + Sync>>,
    tokenizer: Box<dyn Tokenizer + Send + Sync>,
    token_filters: Vec<Box<dyn TokenFilter + Send + Sync>>,
    fast_mode: FastMode,
}

impl fmt::Debug for Analyzer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Analyzer")
            .field("char_filters", &self.char_filters.len())
            .field("token_filters", &self.token_filters.len())
            .finish_non_exhaustive()
    }
}

impl Analyzer {
    /// Starts constructing an analyzer around `tokenizer`.
    #[must_use]
    pub fn builder<T>(tokenizer: T) -> AnalyzerBuilder
    where
        T: Tokenizer + Send + Sync + 'static,
    {
        AnalyzerBuilder::new(tokenizer)
    }

    /// Creates an analyzer with no char filters and no token filters.
    #[must_use]
    pub fn from_tokenizer<T>(tokenizer: T) -> Self
    where
        T: Tokenizer + Send + Sync + 'static,
    {
        Self {
            base: None,
            char_filters: Vec::new(),
            tokenizer: Box::new(tokenizer),
            token_filters: Vec::new(),
            fast_mode: FastMode::None,
        }
    }

    /// Creates an analyzer that runs `base` first and then applies `filter` to its token stream.
    #[must_use]
    pub fn with_trailing_filter(
        base: Arc<Analyzer>,
        filter: Box<dyn TokenFilter + Send + Sync>,
    ) -> Self {
        Self {
            base: Some(base),
            char_filters: Vec::new(),
            tokenizer: Box::new(crate::tokenizers::KeywordTokenizer::new()),
            token_filters: vec![filter],
            fast_mode: FastMode::None,
        }
    }

    /// Returns the number of configured character filters.
    #[must_use]
    pub fn char_filter_count(&self) -> usize {
        self.char_filters.len()
    }

    /// Returns the number of configured token filters.
    #[must_use]
    pub fn token_filter_count(&self) -> usize {
        self.token_filters.len()
    }

    /// Returns `true` if any configured token filter is multi-term aware (used by
    /// `normalize_term` for multi-term queries such as `prefix`, `wildcard`, `fuzzy`, `regexp`).
    #[must_use]
    pub fn has_multi_term_aware_filter(&self) -> bool {
        self.token_filters.iter().any(|f| f.is_multi_term_aware())
    }

    /// Normalizes a single term string by running only the multi-term-aware token filters of this
    /// analyzer in order (matching Lucene `Analyzer.normalize`).
    ///
    /// When a filter emits multiple tokens at the same position (for example `asciifolding` with
    /// `preserve_original: true`), the first token is kept (the transformed form).
    #[must_use]
    pub fn normalize_term(&self, text: &str) -> String {
        if text.is_empty() || !self.has_multi_term_aware_filter() {
            return text.to_owned();
        }
        let mut buf_a = TokenBuffer::with_capacity(text.len(), 2);
        let mut buf_b = TokenBuffer::with_capacity(text.len(), 2);
        let u16_len = utf8_to_utf16_len(text);
        buf_a.push_token(text, 0, u16_len, 1, 1, TokenKind::Word);
        let mut pending = 0_u32;
        let mut src_is_a = true;
        for filter in &self.token_filters {
            if !filter.is_multi_term_aware() {
                continue;
            }
            if src_is_a {
                run_filter_stage(filter.as_ref(), &mut pending, &buf_a, &mut buf_b);
            } else {
                run_filter_stage(filter.as_ref(), &mut pending, &buf_b, &mut buf_a);
            }
            src_is_a = !src_is_a;
            pending = 0;
        }
        let out_buf = if src_is_a { &buf_a } else { &buf_b };
        out_buf
            .iter_tokens()
            .next()
            .map_or_else(|| text.to_owned(), |tok| tok.text.to_owned())
    }

    /// Returns `true` if a token filter of this analyzer can emit a token graph.
    #[must_use]
    pub fn may_emit_graph(&self) -> bool {
        self.token_filters.iter().any(|f| f.may_emit_graph())
    }

    /// Returns `true` if any configured token filter requires full-stream buffering.
    #[must_use]
    pub fn has_stream_filter(&self) -> bool {
        self.token_filters.iter().any(|f| f.is_stream_filter())
    }

    /// Binds this analyzer to `input` and reusable `scratch`, returning a streaming pipeline.
    pub fn pipeline<'a, 's, 'i>(
        &'a self,
        input: &'i str,
        scratch: &'s mut AnalysisScratch,
    ) -> AnalyzerPipeline<'a, 's, 'i> {
        AnalyzerPipeline::new(self, input, scratch)
    }

    /// Visits every emitted token with exact UTF-16 offsets, returning trailing skipped `pos_inc`.
    pub fn try_for_each_token<E, F>(
        &self,
        input: &str,
        scratch: &mut AnalysisScratch,
        visit: F,
    ) -> Result<u32, E>
    where
        F: FnMut(TokenRef<'_>) -> Result<(), E>,
    {
        if let FastMode::StandardLowercase { max_token_length } = self.fast_mode {
            return crate::fast_ascii::try_for_each_standard_lowercase::<true, E, F>(
                input,
                &mut scratch.char_buf_a,
                max_token_length,
                self.token_filters[0].as_ref(),
                visit,
            );
        }
        let mut visit = visit;
        let mut pipe = self.pipeline(input, scratch);
        while let Some(tok) = pipe.next_token() {
            visit(tok)?;
        }
        Ok(pipe.trailing_pos_inc())
    }

    /// Visits every emitted token without computing UTF-16 offsets when the analyzer supports it
    /// (for callers that only store positions or frequencies).
    pub fn try_for_each_token_without_offsets<E, F>(
        &self,
        input: &str,
        scratch: &mut AnalysisScratch,
        visit: F,
    ) -> Result<u32, E>
    where
        F: FnMut(TokenRef<'_>) -> Result<(), E>,
    {
        if let FastMode::StandardLowercase { max_token_length } = self.fast_mode {
            return crate::fast_ascii::try_for_each_standard_lowercase::<false, E, F>(
                input,
                &mut scratch.char_buf_a,
                max_token_length,
                self.token_filters[0].as_ref(),
                visit,
            );
        }
        let mut visit = visit;
        let mut pipe = self.pipeline(input, scratch);
        while let Some(tok) = pipe.next_token() {
            visit(tok)?;
        }
        Ok(pipe.trailing_pos_inc())
    }

    pub(crate) fn char_filters(&self) -> &[Box<dyn CharFilter + Send + Sync>] {
        &self.char_filters
    }

    pub(crate) fn tokenizer(&self) -> &dyn Tokenizer {
        self.tokenizer.as_ref()
    }

    pub(crate) fn token_filters(&self) -> &[Box<dyn TokenFilter + Send + Sync>] {
        &self.token_filters
    }
}

/// Builder for composing [`Analyzer`] chains.
pub struct AnalyzerBuilder {
    char_filters: Vec<Box<dyn CharFilter + Send + Sync>>,
    tokenizer: Box<dyn Tokenizer + Send + Sync>,
    token_filters: Vec<Box<dyn TokenFilter + Send + Sync>>,
}

impl AnalyzerBuilder {
    /// Starts a builder using `tokenizer`.
    #[must_use]
    pub fn new<T>(tokenizer: T) -> Self
    where
        T: Tokenizer + Send + Sync + 'static,
    {
        Self {
            char_filters: Vec::new(),
            tokenizer: Box::new(tokenizer),
            token_filters: Vec::new(),
        }
    }

    /// Appends a character filter to run before tokenization.
    #[must_use]
    pub fn char_filter<C>(mut self, filter: C) -> Self
    where
        C: CharFilter + Send + Sync + 'static,
    {
        self.char_filters.push(Box::new(filter));
        self
    }

    /// Appends a boxed dynamic character filter to run before tokenization.
    #[must_use]
    pub fn push_char_filter(mut self, filter: Box<dyn CharFilter + Send + Sync>) -> Self {
        self.char_filters.push(filter);
        self
    }

    /// Appends a token filter to run after tokenization.
    #[must_use]
    pub fn token_filter<F>(mut self, filter: F) -> Self
    where
        F: TokenFilter + Send + Sync + 'static,
    {
        self.token_filters.push(Box::new(filter));
        self
    }

    /// Appends a boxed dynamic token filter to run after tokenization.
    #[must_use]
    pub fn push_token_filter(mut self, filter: Box<dyn TokenFilter + Send + Sync>) -> Self {
        self.token_filters.push(filter);
        self
    }

    /// Finalizes the [`Analyzer`].
    #[must_use]
    pub fn build(self) -> Analyzer {
        let fast_mode = if self.char_filters.is_empty()
            && !self.token_filters.is_empty()
            && self.token_filters[0].is_root_lowercase()
            && !self.token_filters[0].is_stream_filter()
        {
            match (
                self.tokenizer.standard_max_token_length(),
                self.token_filters.len(),
            ) {
                (Some(max_token_length), 1) => FastMode::StandardLowercase { max_token_length },
                (Some(max_token_length), _) => {
                    FastMode::StandardLowercaseThenFilters { max_token_length }
                }
                (None, 1) => FastMode::RootLowercase,
                (None, _) => FastMode::None,
            }
        } else {
            FastMode::None
        };
        Analyzer {
            base: None,
            char_filters: self.char_filters,
            tokenizer: self.tokenizer,
            token_filters: self.token_filters,
            fast_mode,
        }
    }
}

/// Active streaming execution of an [`Analyzer`] over a single input using [`AnalysisScratch`].
pub struct AnalyzerPipeline<'a, 's, 'i> {
    analyzer: &'a Analyzer,
    input: &'i str,
    scratch: &'s mut AnalysisScratch,
}

impl<'a, 's, 'i> AnalyzerPipeline<'a, 's, 'i> {
    /// Creates and initializes a pipeline for `input`, reusing `scratch` capacity.
    pub fn new(analyzer: &'a Analyzer, input: &'i str, scratch: &'s mut AnalysisScratch) -> Self {
        let mut pipeline = Self {
            analyzer,
            input,
            scratch,
        };
        pipeline.prepare_input();
        pipeline
    }

    /// Returns the accumulated `pos_inc` carried by trailing omitted tokens across the tokenizer
    /// and filter stages.
    #[must_use]
    pub fn trailing_pos_inc(&self) -> u32 {
        if matches!(self.analyzer.fast_mode, FastMode::StandardLowercase { .. }) {
            return if self.scratch.tokenizer_cursor.byte_pos >= self.input.len() {
                self.scratch.tokenizer_cursor.state
            } else {
                0
            };
        }
        let tokenizer_trailing = match self.scratch.active_text {
            ActiveText::Original => self
                .analyzer
                .tokenizer
                .trailing_pos_inc(self.input, &self.scratch.tokenizer_cursor),
            ActiveText::BufA => self
                .analyzer
                .tokenizer
                .trailing_pos_inc(&self.scratch.char_buf_a, &self.scratch.tokenizer_cursor),
            ActiveText::BufB => self
                .analyzer
                .tokenizer
                .trailing_pos_inc(&self.scratch.char_buf_b, &self.scratch.tokenizer_cursor),
        };
        let tf_count = self.analyzer.token_filters.len();
        self.scratch.pending_pos_inc[..tf_count]
            .iter()
            .copied()
            .fold(tokenizer_trailing, u32::saturating_add)
    }

    fn prepare_input(&mut self) {
        #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
        {
            self.scratch.fast_block.active = false;
        }
        if matches!(self.analyzer.fast_mode, FastMode::StandardLowercase { .. }) {
            self.scratch.active_text = ActiveText::Original;
            self.scratch.stream_buffered = false;
            self.scratch.tokenizer_cursor = TokenizerCursor {
                is_ascii: false,
                ..TokenizerCursor::new()
            };
            return;
        }

        self.scratch.stage_a.clear();
        self.scratch.stage_b.clear();
        self.scratch.ready_stage = ReadyStage::StageA;
        self.scratch.stream_buffered = false;

        let tf_count = self.analyzer.token_filters.len();
        if self.scratch.pending_pos_inc.len() < tf_count {
            self.scratch.pending_pos_inc.resize(tf_count, 0);
        }
        self.scratch.pending_pos_inc[..tf_count].fill(0);

        let cf_count = self.analyzer.char_filters.len();
        if cf_count == 0 {
            self.scratch.active_text = ActiveText::Original;
            if matches!(
                self.analyzer.fast_mode,
                FastMode::StandardLowercaseThenFilters { .. }
            ) {
                self.scratch.tokenizer_cursor = TokenizerCursor {
                    is_ascii: false,
                    ..TokenizerCursor::new()
                };
            } else {
                self.analyzer
                    .tokenizer
                    .reset_cursor(self.input, &mut self.scratch.tokenizer_cursor);
            }
            if self.analyzer.base.is_some()
                || self.analyzer.has_stream_filter()
                || self.analyzer.tokenizer.is_buffered()
            {
                self.buffer_full_stream();
            }
            return;
        }

        if self.scratch.char_correctors.len() < cf_count {
            self.scratch
                .char_correctors
                .resize_with(cf_count, OffsetCorrector::new);
        }

        let mut active = ActiveText::Original;
        for (idx, filter) in self.analyzer.char_filters.iter().enumerate() {
            let corrector = &mut self.scratch.char_correctors[idx];
            corrector.clear();
            match active {
                ActiveText::Original => {
                    self.scratch.char_buf_a.clear();
                    filter.apply(self.input, &mut self.scratch.char_buf_a, corrector);
                    active = ActiveText::BufA;
                }
                ActiveText::BufA => {
                    self.scratch.char_buf_b.clear();
                    filter.apply(
                        &self.scratch.char_buf_a,
                        &mut self.scratch.char_buf_b,
                        corrector,
                    );
                    active = ActiveText::BufB;
                }
                ActiveText::BufB => {
                    self.scratch.char_buf_a.clear();
                    filter.apply(
                        &self.scratch.char_buf_b,
                        &mut self.scratch.char_buf_a,
                        corrector,
                    );
                    active = ActiveText::BufA;
                }
            }
        }
        self.scratch.active_text = active;
        match active {
            ActiveText::Original => self
                .analyzer
                .tokenizer
                .reset_cursor(self.input, &mut self.scratch.tokenizer_cursor),
            ActiveText::BufA => self
                .analyzer
                .tokenizer
                .reset_cursor(&self.scratch.char_buf_a, &mut self.scratch.tokenizer_cursor),
            ActiveText::BufB => self
                .analyzer
                .tokenizer
                .reset_cursor(&self.scratch.char_buf_b, &mut self.scratch.tokenizer_cursor),
        }
        if self.analyzer.has_stream_filter() || self.analyzer.tokenizer.is_buffered() {
            self.buffer_full_stream();
        }
    }

    fn buffer_full_stream(&mut self) {
        let text_len = match self.scratch.active_text {
            ActiveText::Original => self.input.len(),
            ActiveText::BufA => self.scratch.char_buf_a.len(),
            ActiveText::BufB => self.scratch.char_buf_b.len(),
        };
        let mut end = crate::utf16::utf8_to_utf16_len(match self.scratch.active_text {
            ActiveText::Original => self.input,
            ActiveText::BufA => &self.scratch.char_buf_a,
            ActiveText::BufB => &self.scratch.char_buf_b,
        });
        if text_len > 0 {
            for (filter, corrector) in self
                .analyzer
                .char_filters
                .iter()
                .zip(self.scratch.char_correctors.iter())
                .rev()
            {
                end = filter.correct_offset(end, corrector);
            }
        }
        self.scratch.stage_a.set_final_offset(end);
        self.scratch.stage_b.set_final_offset(end);
        self.scratch.stage_a.clear();
        let active_str = match self.scratch.active_text {
            ActiveText::Original => self.input,
            ActiveText::BufA => &self.scratch.char_buf_a,
            ActiveText::BufB => &self.scratch.char_buf_b,
        };
        let mut start_filter_idx = 0usize;
        if let Some(base) = &self.analyzer.base {
            let mut base_scratch = AnalysisScratch::new();
            let mut base_pipe = base.pipeline(self.input, &mut base_scratch);
            while let Some(tok) = base_pipe.next_token() {
                self.scratch.stage_a.push_token_ref(tok);
            }
        } else if let FastMode::StandardLowercaseThenFilters { max_token_length } =
            self.analyzer.fast_mode
        {
            let lc_filter = self.analyzer.token_filters[0].as_ref();
            let stage_a = &mut self.scratch.stage_a;
            let _ = crate::fast_ascii::try_for_each_standard_lowercase::<true, (), _>(
                self.input,
                &mut self.scratch.char_buf_a,
                max_token_length,
                lc_filter,
                |tok| {
                    stage_a.push_token_ref(tok);
                    Ok(())
                },
            );
            start_filter_idx = 1;
        } else if self
            .analyzer
            .tokenizer
            .tokenize_into(active_str, &mut self.scratch.stage_a)
        {
            self.scratch
                .stage_a
                .correct_offsets(&self.analyzer.char_filters, &self.scratch.char_correctors);
        } else {
            loop {
                let raw_opt = match self.scratch.active_text {
                    ActiveText::Original => self
                        .analyzer
                        .tokenizer
                        .next_token(self.input, &mut self.scratch.tokenizer_cursor),
                    ActiveText::BufA => self
                        .analyzer
                        .tokenizer
                        .next_token(&self.scratch.char_buf_a, &mut self.scratch.tokenizer_cursor),
                    ActiveText::BufB => self
                        .analyzer
                        .tokenizer
                        .next_token(&self.scratch.char_buf_b, &mut self.scratch.tokenizer_cursor),
                };
                let Some(mut tok) = raw_opt else {
                    break;
                };
                correct_token_offsets(
                    &self.analyzer.char_filters,
                    &self.scratch.char_correctors,
                    &mut tok,
                );
                self.scratch.stage_a.push_token_ref(tok);
            }
        }

        let mut src_is_a = true;
        for (filter_idx, filter) in self
            .analyzer
            .token_filters
            .iter()
            .enumerate()
            .skip(start_filter_idx)
        {
            let pending = &mut self.scratch.pending_pos_inc[filter_idx];
            if src_is_a {
                run_filter_stage(
                    filter.as_ref(),
                    pending,
                    &self.scratch.stage_a,
                    &mut self.scratch.stage_b,
                );
            } else {
                run_filter_stage(
                    filter.as_ref(),
                    pending,
                    &self.scratch.stage_b,
                    &mut self.scratch.stage_a,
                );
            }
            src_is_a = !src_is_a;
        }
        self.scratch.ready_stage = if src_is_a {
            ReadyStage::StageA
        } else {
            ReadyStage::StageB
        };
        self.scratch.stream_buffered = true;
    }

    fn pump_next_raw_token(&mut self) -> bool {
        if let FastMode::StandardLowercaseThenFilters { max_token_length } = self.analyzer.fast_mode
        {
            let Some(mut tok) = crate::fast_ascii::next_standard_lowercase::<true>(
                self.input,
                &mut self.scratch.tokenizer_cursor,
                &mut self.scratch.char_buf_a,
                #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
                &mut self.scratch.fast_block,
                max_token_length,
                self.analyzer.token_filters[0].as_ref(),
            ) else {
                return false;
            };
            // Feed the lowered token directly into filter[1] writing into stage_a, skipping both
            // raw staging and the filter[0] virtual call/copy.
            self.scratch.stage_a.clear();
            let pending = &mut self.scratch.pending_pos_inc[1];
            let adjusted = tok.pos_inc.saturating_add(*pending);
            tok.pos_inc = adjusted;
            let mut emitter = TokenEmitter::new(&mut self.scratch.stage_a);
            self.analyzer.token_filters[1].apply_with_keyword(tok, false, &mut emitter);
            let mut is_empty = emitter.emitted_count() == 0;
            *pending = if is_empty { adjusted } else { 0 };
            let mut src_is_a = true;
            if !is_empty {
                for (filter_idx, filter) in self.analyzer.token_filters.iter().enumerate().skip(2) {
                    let pending = &mut self.scratch.pending_pos_inc[filter_idx];
                    is_empty = if src_is_a {
                        run_filter_stage(
                            filter.as_ref(),
                            pending,
                            &self.scratch.stage_a,
                            &mut self.scratch.stage_b,
                        );
                        self.scratch.stage_b.is_empty()
                    } else {
                        run_filter_stage(
                            filter.as_ref(),
                            pending,
                            &self.scratch.stage_b,
                            &mut self.scratch.stage_a,
                        );
                        self.scratch.stage_a.is_empty()
                    };
                    src_is_a = !src_is_a;
                    if is_empty {
                        break;
                    }
                }
            }
            self.scratch.ready_stage = if src_is_a {
                ReadyStage::StageA
            } else {
                ReadyStage::StageB
            };
            return true;
        }

        let raw_opt = match self.scratch.active_text {
            ActiveText::Original => self
                .analyzer
                .tokenizer
                .next_token(self.input, &mut self.scratch.tokenizer_cursor),
            ActiveText::BufA => self
                .analyzer
                .tokenizer
                .next_token(&self.scratch.char_buf_a, &mut self.scratch.tokenizer_cursor),
            ActiveText::BufB => self
                .analyzer
                .tokenizer
                .next_token(&self.scratch.char_buf_b, &mut self.scratch.tokenizer_cursor),
        };
        let Some(mut tok) = raw_opt else {
            return false;
        };

        correct_token_offsets(
            &self.analyzer.char_filters,
            &self.scratch.char_correctors,
            &mut tok,
        );

        self.scratch.stage_a.clear();
        self.scratch.stage_a.push_token_ref(tok);

        let mut src_is_a = true;
        for (filter_idx, filter) in self.analyzer.token_filters.iter().enumerate() {
            let pending = &mut self.scratch.pending_pos_inc[filter_idx];
            let is_empty = if src_is_a {
                run_filter_stage(
                    filter.as_ref(),
                    pending,
                    &self.scratch.stage_a,
                    &mut self.scratch.stage_b,
                );
                self.scratch.stage_b.is_empty()
            } else {
                run_filter_stage(
                    filter.as_ref(),
                    pending,
                    &self.scratch.stage_b,
                    &mut self.scratch.stage_a,
                );
                self.scratch.stage_a.is_empty()
            };
            src_is_a = !src_is_a;
            if is_empty {
                break;
            }
        }

        self.scratch.ready_stage = if src_is_a {
            ReadyStage::StageA
        } else {
            ReadyStage::StageB
        };
        true
    }
}

pub(crate) fn correct_token_offsets(
    char_filters: &[Box<dyn CharFilter + Send + Sync>],
    char_correctors: &[OffsetCorrector],
    tok: &mut TokenRef<'_>,
) {
    let cf_count = char_filters.len();
    for (filter, corrector) in char_filters
        .iter()
        .zip(char_correctors[..cf_count].iter())
        .rev()
    {
        tok.start_utf16 = filter.correct_offset(tok.start_utf16, corrector);
        tok.end_utf16 = filter.correct_offset(tok.end_utf16, corrector);
    }
    if tok.end_utf16 < tok.start_utf16 {
        tok.end_utf16 = tok.start_utf16;
    }
}

pub(crate) fn run_token_by_token_stage(
    filter: &(impl TokenFilter + ?Sized),
    pending_pos_inc: &mut u32,
    src: &TokenBuffer,
    dst: &mut TokenBuffer,
) {
    dst.clear();
    for (mut tok, is_keyword) in src.iter_tokens_with_keyword() {
        let adjusted_pos_inc = tok.pos_inc.saturating_add(*pending_pos_inc);
        tok.pos_inc = adjusted_pos_inc;
        let mut emitter = TokenEmitter::with_default_keyword(dst, is_keyword);
        filter.apply_with_keyword(tok, is_keyword, &mut emitter);
        if emitter.emitted_count() > 0 {
            *pending_pos_inc = 0;
        } else {
            *pending_pos_inc = adjusted_pos_inc;
        }
    }
}

pub(crate) fn run_filter_stage(
    filter: &dyn TokenFilter,
    pending_pos_inc: &mut u32,
    src: &TokenBuffer,
    dst: &mut TokenBuffer,
) {
    if filter.is_stream_filter() {
        dst.clear();
        let mut staged = TokenBuffer::new();
        staged.set_final_offset(src.final_offset());
        if *pending_pos_inc > 0 {
            let mut first = true;
            for (mut tok, kw) in src.iter_tokens_with_keyword() {
                if first {
                    tok.pos_inc = tok.pos_inc.saturating_add(*pending_pos_inc);
                    first = false;
                }
                staged.push_token_ref_with_keyword(tok, kw);
            }
            *pending_pos_inc = 0;
            filter.apply_stream(&staged, dst);
        } else {
            filter.apply_stream(src, dst);
        }
        *pending_pos_inc = pending_pos_inc.saturating_add(filter.trailing_pos_inc());
    } else {
        run_token_by_token_stage(filter, pending_pos_inc, src, dst);
    }
}

impl TokenStream for AnalyzerPipeline<'_, '_, '_> {
    fn next_token<'b>(&'b mut self) -> Option<TokenRef<'b>> {
        if let FastMode::StandardLowercase { max_token_length } = self.analyzer.fast_mode {
            #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
            if self.input.len() < 64 {
                return crate::fast_ascii::scan_table_next::<true>(
                    self.input,
                    &mut self.scratch.tokenizer_cursor,
                    &mut self.scratch.char_buf_a,
                    max_token_length,
                    self.analyzer.token_filters[0].as_ref(),
                );
            }
            return crate::fast_ascii::next_standard_lowercase::<true>(
                self.input,
                &mut self.scratch.tokenizer_cursor,
                &mut self.scratch.char_buf_a,
                #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
                &mut self.scratch.fast_block,
                max_token_length,
                self.analyzer.token_filters[0].as_ref(),
            );
        }
        if self.scratch.stream_buffered {
            return self.scratch.pop_ready_token();
        }
        match self.analyzer.fast_mode {
            FastMode::RootLowercase => {
                let mut tok = self
                    .analyzer
                    .tokenizer
                    .next_token(self.input, &mut self.scratch.tokenizer_cursor)?;
                let bytes = tok.text.as_bytes();
                if let Some(pos) = bytes
                    .iter()
                    .position(|&b| b >= 0x80 || b.is_ascii_uppercase())
                {
                    self.scratch.char_buf_a.clear();
                    if tok.text[pos..].is_ascii() {
                        self.scratch.char_buf_a.push_str(tok.text);
                        self.scratch.char_buf_a[pos..].make_ascii_lowercase();
                    } else {
                        self.scratch.char_buf_a.reserve(bytes.len());
                        self.scratch.char_buf_a.push_str(&tok.text[..pos]);
                        self.analyzer.token_filters[0].lowercase_root_tail_into(
                            &tok.text[pos..],
                            &mut self.scratch.char_buf_a,
                        );
                    }
                    tok.text = self.scratch.char_buf_a.as_str();
                }
                return Some(tok);
            }
            FastMode::None
            | FastMode::StandardLowercase { .. }
            | FastMode::StandardLowercaseThenFilters { .. } => {}
        }
        if self.analyzer.token_filters.is_empty() {
            let mut tok = match self.scratch.active_text {
                ActiveText::Original => self
                    .analyzer
                    .tokenizer
                    .next_token(self.input, &mut self.scratch.tokenizer_cursor)?,
                ActiveText::BufA => self
                    .analyzer
                    .tokenizer
                    .next_token(&self.scratch.char_buf_a, &mut self.scratch.tokenizer_cursor)?,
                ActiveText::BufB => self
                    .analyzer
                    .tokenizer
                    .next_token(&self.scratch.char_buf_b, &mut self.scratch.tokenizer_cursor)?,
            };
            correct_token_offsets(
                &self.analyzer.char_filters,
                &self.scratch.char_correctors,
                &mut tok,
            );
            return Some(tok);
        }

        while !self.scratch.has_ready_token() {
            if !self.pump_next_raw_token() {
                return None;
            }
        }
        self.scratch.pop_ready_token()
    }
}

impl<'i> ResettableTokenStream<'i> for AnalyzerPipeline<'_, '_, 'i> {
    fn reset(&mut self, input: &'i str) {
        self.input = input;
        self.prepare_input();
    }
}
// ---------------------------------------------------------------------------
// Composable fixture tokenizers & filters (used for tests and baseline chains)
// ---------------------------------------------------------------------------

/// Matches Unicode `char::is_whitespace` for ASCII bytes (note: `\x0B` is Unicode whitespace).
#[inline]
const fn is_ascii_unicode_whitespace(byte: u8) -> bool {
    matches!(byte, b'\t' | b'\n' | b'\x0B' | b'\x0C' | b'\r' | b' ')
}

/// Simple Unicode whitespace-splitting tokenizer fixture with an O(1) ASCII offset fast path.
#[derive(Debug, Default, Clone, Copy)]
pub struct WhitespaceSplitTokenizer;

impl WhitespaceSplitTokenizer {
    /// Creates a new whitespace-splitting tokenizer.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Creates a standalone [`TokenizerStream`] over `input`.
    #[must_use]
    pub fn stream<'t, 'i>(&'t self, input: &'i str) -> TokenizerStream<'t, 'i, Self> {
        TokenizerStream::new(self, input)
    }
}

impl Tokenizer for WhitespaceSplitTokenizer {
    fn next_token<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>> {
        if cursor.is_ascii {
            let bytes = input.as_bytes();
            let mut pos = cursor.byte_pos;
            while pos < bytes.len() && is_ascii_unicode_whitespace(bytes[pos]) {
                pos += 1;
            }
            if pos >= bytes.len() {
                cursor.byte_pos = bytes.len();
                cursor.utf16_byte_pos = bytes.len();
                cursor.utf16_pos = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
                return None;
            }
            let start = pos;
            while pos < bytes.len() && !is_ascii_unicode_whitespace(bytes[pos]) {
                pos += 1;
            }
            cursor.byte_pos = pos;
            cursor.utf16_byte_pos = pos;
            cursor.utf16_pos = u32::try_from(pos).unwrap_or(u32::MAX);
            return Some(TokenRef {
                text: &input[start..pos],
                start_utf16: u32::try_from(start).unwrap_or(u32::MAX),
                end_utf16: u32::try_from(pos).unwrap_or(u32::MAX),
                pos_inc: 1,
                pos_len: 1,
                kind: TokenKind::Word,
            });
        }

        let mut start_byte = None;
        let mut start_utf16 = 0u32;
        let mut cur_utf16 = if cursor.utf16_byte_pos == cursor.byte_pos {
            cursor.utf16_pos
        } else {
            cursor.advance_utf16(input, cursor.byte_pos)
        };
        let mut end_byte = cursor.byte_pos;

        for (rel_idx, ch) in input[cursor.byte_pos..].char_indices() {
            let abs_start = cursor.byte_pos + rel_idx;
            let abs_end = abs_start + ch.len_utf8();
            let ch_utf16 = u32::try_from(ch.len_utf16()).unwrap_or(1);

            if ch.is_whitespace() {
                if start_byte.is_some() {
                    end_byte = abs_start;
                    break;
                }
                cur_utf16 = cur_utf16.saturating_add(ch_utf16);
                end_byte = abs_end;
            } else {
                if start_byte.is_none() {
                    start_byte = Some(abs_start);
                    start_utf16 = cur_utf16;
                }
                cur_utf16 = cur_utf16.saturating_add(ch_utf16);
                end_byte = abs_end;
            }
        }

        let start = start_byte.or_else(|| {
            cursor.byte_pos = input.len();
            cursor.utf16_byte_pos = input.len();
            cursor.utf16_pos = cur_utf16;
            None
        })?;
        cursor.byte_pos = end_byte;
        cursor.utf16_byte_pos = end_byte;
        cursor.utf16_pos = cur_utf16;
        Some(TokenRef {
            text: &input[start..end_byte],
            start_utf16,
            end_utf16: cur_utf16,
            pos_inc: 1,
            pos_len: 1,
            kind: TokenKind::Word,
        })
    }
}

/// Simple Unicode lowercase token filter fixture (Turkish locale folding is handled by the ICU4X filter).
#[derive(Debug, Default, Clone, Copy)]
pub struct LowercaseTokenFilter;

impl LowercaseTokenFilter {
    /// Creates a new lowercase filter.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl TokenFilter for LowercaseTokenFilter {
    fn is_multi_term_aware(&self) -> bool {
        true
    }

    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if token.text.is_ascii() {
            if !token.text.bytes().any(|b| b.is_ascii_uppercase()) {
                out.emit(token);
                return;
            }
            out.emit_mapped_text(token, |arena| {
                for b in token.text.bytes() {
                    arena.push(char::from(b.to_ascii_lowercase()));
                }
            });
            return;
        }

        out.emit_mapped_text(token, |arena| {
            for ch in token.text.chars() {
                for lower in ch.to_lowercase() {
                    arena.push(lower);
                }
            }
        });
    }
}

/// Stop-word filter fixture backed by a sorted `Vec<String>` for zero-allocation binary lookup.
#[derive(Debug, Clone)]
pub struct StopWordFilter {
    words: Vec<String>,
    ignore_case: bool,
}

impl StopWordFilter {
    /// Builds a case-sensitive stop-word filter from any iterator of words, sorting and
    /// deduplicating entries.
    #[must_use]
    pub fn new<I, S>(words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::with_ignore_case(words, false)
    }

    /// Builds a stop-word filter with optional case-insensitive matching.
    ///
    /// When `ignore_case` is `true`, entries are lowercased before sorting and deduplicating.
    #[must_use]
    pub fn with_ignore_case<I, S>(words: I, ignore_case: bool) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut sorted: Vec<String> = words
            .into_iter()
            .map(|word| {
                let s = word.into();
                if ignore_case { s.to_lowercase() } else { s }
            })
            .collect();
        sorted.sort();
        sorted.dedup();
        Self {
            words: sorted,
            ignore_case,
        }
    }

    /// Returns `true` when this filter matches stop words case-insensitively.
    #[must_use]
    pub const fn ignore_case(&self) -> bool {
        self.ignore_case
    }

    /// Returns `true` when `term` is in this filter's stop-word set.
    #[must_use]
    pub fn contains(&self, term: &str) -> bool {
        if !self.ignore_case {
            return self
                .words
                .binary_search_by(|entry| entry.as_str().cmp(term))
                .is_ok();
        }

        if term.is_ascii() && term.len() <= 64 {
            let mut buf = [0u8; 64];
            let len = term.len();
            for (dst, src) in buf[..len].iter_mut().zip(term.bytes()) {
                *dst = src.to_ascii_lowercase();
            }
            if let Ok(lower) = std::str::from_utf8(&buf[..len]) {
                return self
                    .words
                    .binary_search_by(|entry| entry.as_str().cmp(lower))
                    .is_ok();
            }
        }

        let lower = term.to_lowercase();
        self.words
            .binary_search_by(|entry| entry.as_str().cmp(lower.as_str()))
            .is_ok()
    }
}

impl TokenFilter for StopWordFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if !self.contains(token.text) {
            out.emit(token);
        }
    }
}

/// Literal pattern replacement character filter tracking exact UTF-16 offset shifts.
#[derive(Debug, Clone)]
pub struct CharReplaceFilter {
    pattern: String,
    replacement: String,
    pattern_utf16: u32,
    replacement_utf16: u32,
}

impl CharReplaceFilter {
    /// Creates a character filter replacing every non-overlapping occurrence of `pattern` with
    /// `replacement`.
    #[must_use]
    pub fn new(pattern: impl Into<String>, replacement: impl Into<String>) -> Self {
        let pattern = pattern.into();
        let replacement = replacement.into();
        let pattern_utf16 = utf8_to_utf16_len(&pattern);
        let replacement_utf16 = utf8_to_utf16_len(&replacement);
        Self {
            pattern,
            replacement,
            pattern_utf16,
            replacement_utf16,
        }
    }
}

impl CharFilter for CharReplaceFilter {
    fn apply(&self, input: &str, out: &mut String, offsets: &mut OffsetCorrector) {
        if self.pattern.is_empty() {
            out.push_str(input);
            return;
        }

        let mut cursor = 0usize;
        let mut out_utf16 = 0u32;
        while let Some(rel) = input[cursor..].find(&self.pattern) {
            let prefix = &input[cursor..cursor + rel];
            out.push_str(prefix);
            out_utf16 = out_utf16.saturating_add(utf8_to_utf16_len(prefix));

            offsets.record_replacement(out_utf16, self.pattern_utf16, self.replacement_utf16);
            out.push_str(&self.replacement);
            out_utf16 = out_utf16.saturating_add(self.replacement_utf16);

            cursor += rel + self.pattern.len();
        }
        out.push_str(&input[cursor..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::token::OwnedToken;

    struct GraphSynonymFilter;

    impl TokenFilter for GraphSynonymFilter {
        fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
            out.emit(token);
            match token.text {
                "ny" => out.emit_synonym(token, "new york", 2),
                "quorix" => out.emit_synonym(token, "engine", 1),
                "the" => out.emit_synonym(token, "article", 1),
                _ => {}
            }
        }
    }

    struct HeadDropSynonymFilter;

    impl TokenFilter for HeadDropSynonymFilter {
        fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
            out.emit(token);
            if token.text == "the" {
                out.emit_synonym(token, "keeper", 1);
            }
        }
    }

    #[test]
    fn whitespace_tokenizer_utf16_offsets_multilingual_and_emoji() {
        let input = "alpha\x0Bİstanbul ılgaz şğöüç 東京 日本語 🚀 👨‍👩‍👧‍👦 end";
        let tokenizer = WhitespaceSplitTokenizer::new();
        let tokens = tokenizer.stream(input).collect_owned();

        let expected_words = [
            "alpha",
            "İstanbul",
            "ılgaz",
            "şğöüç",
            "東京",
            "日本語",
            "🚀",
            "👨‍👩‍👧‍👦",
            "end",
        ];
        assert_eq!(tokens.len(), expected_words.len());

        let mut search_from = 0usize;
        for (tok, expected_text) in tokens.iter().zip(expected_words) {
            assert_eq!(tok.text, expected_text);
            let rel = input[search_from..].find(expected_text).unwrap();
            let byte_start = search_from + rel;
            let byte_end = byte_start + expected_text.len();
            let expected_start = utf8_to_utf16_len(&input[..byte_start]);
            let expected_end = utf8_to_utf16_len(&input[..byte_end]);
            assert_eq!(tok.start_utf16, expected_start, "start for {expected_text}");
            assert_eq!(tok.end_utf16, expected_end, "end for {expected_text}");
            assert_eq!(tok.pos_inc, 1);
            assert_eq!(tok.pos_len, 1);
            assert_eq!(tok.kind, TokenKind::Word);
            search_from = byte_end;
        }
        // Surrogate-pair sanity checks.
        assert_eq!(tokens[6].as_ref().utf16_len(), 2); // 🚀
        assert_eq!(tokens[7].as_ref().utf16_len(), 11); // 👨‍👩‍👧‍👦
    }

    #[test]
    fn char_replace_filter_shrink_expand_emoji_and_chain() {
        let input = "<b>&</b> 🚀 <i>ok</i>";
        let analyzer = Analyzer::builder(WhitespaceSplitTokenizer::new())
            .char_filter(CharReplaceFilter::new("<b>", ""))
            .char_filter(CharReplaceFilter::new("</b>", ""))
            .char_filter(CharReplaceFilter::new("<i>", ""))
            .char_filter(CharReplaceFilter::new("</i>", ""))
            .char_filter(CharReplaceFilter::new("&", "and"))
            .char_filter(CharReplaceFilter::new("", "IGNORED"))
            .build();
        assert_eq!(analyzer.char_filter_count(), 6);
        assert_eq!(analyzer.token_filter_count(), 0);

        let mut scratch = AnalysisScratch::new();
        let tokens = analyzer.pipeline(input, &mut scratch).collect_owned();
        // Per Lucene `BaseCharFilter.correct()` semantics, deleting a tag immediately after a
        // token shifts its exclusive `end_utf16` across the removed closing tag.
        let expected = [("and", (3, 8)), ("🚀", (9, 11)), ("ok", (15, 21))];
        assert_eq!(tokens.len(), expected.len());
        for (tok, (text, span)) in tokens.iter().zip(expected) {
            assert_eq!(tok.text, text);
            assert_eq!((tok.start_utf16, tok.end_utf16), span);
        }

        // When tokens are separated from deleted tags by whitespace, inner spans match exactly.
        let spaced = "<b> & </b> 🚀 <i> ok </i>";
        let spaced_tokens = analyzer.pipeline(spaced, &mut scratch).collect_owned();
        assert_eq!(spaced_tokens.len(), 3);
        assert_eq!(spaced_tokens[0].text, "and");
        assert_eq!(
            (spaced_tokens[0].start_utf16, spaced_tokens[0].end_utf16),
            (4, 5)
        );
        assert_eq!(spaced_tokens[1].text, "🚀");
        assert_eq!(
            (spaced_tokens[1].start_utf16, spaced_tokens[1].end_utf16),
            (11, 13)
        );
        assert_eq!(spaced_tokens[2].text, "ok");
        assert_eq!(
            (spaced_tokens[2].start_utf16, spaced_tokens[2].end_utf16),
            (18, 20)
        );

        // Expanding replacement with an astral emoji (2 UTF-16 units) preserves trailing offset.
        let emoji_input = "a * b";
        let emoji_analyzer = Analyzer::builder(WhitespaceSplitTokenizer::new())
            .char_filter(CharReplaceFilter::new("*", "🚀"))
            .build();
        let emoji_tokens = emoji_analyzer
            .pipeline(emoji_input, &mut scratch)
            .collect_owned();
        assert_eq!(emoji_tokens[0].text, "a");
        assert_eq!(
            (emoji_tokens[0].start_utf16, emoji_tokens[0].end_utf16),
            (0, 1)
        );
        assert_eq!(emoji_tokens[1].text, "🚀");
        assert_eq!(
            (emoji_tokens[1].start_utf16, emoji_tokens[1].end_utf16),
            (2, 3)
        );
        assert_eq!(emoji_tokens[2].text, "b");
        assert_eq!(
            (emoji_tokens[2].start_utf16, emoji_tokens[2].end_utf16),
            (4, 5)
        );
    }

    #[test]
    fn stop_word_filter_preserves_pos_inc_for_leading_middle_consecutive_trailing() {
        let analyzer = Analyzer::builder(WhitespaceSplitTokenizer::new())
            .token_filter(LowercaseTokenFilter::new())
            .token_filter(StopWordFilter::new(["the", "and", "of", "a"]))
            .build();
        let mut scratch = AnalysisScratch::new();
        let mut pipeline = analyzer.pipeline("The quick AND of brown a the", &mut scratch);
        let tokens = pipeline.collect_owned();
        assert_eq!(pipeline.trailing_pos_inc(), 2);

        let pairs: Vec<(&str, u32)> = tokens
            .iter()
            .map(|t| (t.text.as_str(), t.pos_inc))
            .collect();
        assert_eq!(pairs, vec![("quick", 2), ("brown", 3)]);
    }

    #[test]
    fn stop_word_filter_stacked_drop_and_head_drop_inheritance() {
        // Head dropped, stacked synonym survives and inherits pos_inc = 1.
        let head_drop_analyzer = Analyzer::builder(WhitespaceSplitTokenizer::new())
            .token_filter(HeadDropSynonymFilter)
            .token_filter(StopWordFilter::new(["the"]))
            .build();
        let mut scratch = AnalysisScratch::new();
        let head_tokens = head_drop_analyzer
            .pipeline("the fox", &mut scratch)
            .collect_owned();
        assert_eq!(head_tokens.len(), 2);
        assert_eq!(head_tokens[0].text, "keeper");
        assert_eq!(head_tokens[0].pos_inc, 1);
        assert_eq!(head_tokens[1].text, "fox");
        assert_eq!(head_tokens[1].pos_inc, 1);

        // Head survives, stacked synonym is dropped without distorting next token's pos_inc.
        let stacked_drop_analyzer = Analyzer::builder(WhitespaceSplitTokenizer::new())
            .token_filter(GraphSynonymFilter)
            .token_filter(StopWordFilter::new(["article"]))
            .build();
        let stacked_tokens = stacked_drop_analyzer
            .pipeline("the fox", &mut scratch)
            .collect_owned();
        assert_eq!(stacked_tokens.len(), 2);
        assert_eq!(stacked_tokens[0].text, "the");
        assert_eq!(stacked_tokens[0].pos_inc, 1);
        assert_eq!(stacked_tokens[1].text, "fox");
        assert_eq!(stacked_tokens[1].pos_inc, 1);
    }

    #[test]
    fn graph_synonym_expansion_with_lowercase_and_stop_words() {
        let analyzer = Analyzer::builder(WhitespaceSplitTokenizer::new())
            .token_filter(LowercaseTokenFilter::new())
            .token_filter(GraphSynonymFilter)
            .token_filter(StopWordFilter::new(["the"]))
            .build();
        let mut scratch = AnalysisScratch::new();
        let tokens = analyzer
            .pipeline("THE NY Quorix", &mut scratch)
            .collect_owned();

        let summary: Vec<(&str, u32, u32, TokenKind)> = tokens
            .iter()
            .map(|t| (t.text.as_str(), t.pos_inc, t.pos_len, t.kind))
            .collect();
        assert_eq!(
            summary,
            vec![
                ("article", 1, 1, TokenKind::Synonym),
                ("ny", 1, 1, TokenKind::Word),
                ("new york", 0, 2, TokenKind::Synonym),
                ("quorix", 1, 1, TokenKind::Word),
                ("engine", 0, 1, TokenKind::Synonym),
            ]
        );
        // Original offsets of NY match transformed lowercase token and its graph synonym.
        assert_eq!((tokens[1].start_utf16, tokens[1].end_utf16), (4, 6));
        assert_eq!((tokens[2].start_utf16, tokens[2].end_utf16), (4, 6));
    }

    #[test]
    fn scratch_reuse_across_documents_and_analyzers_with_different_filter_counts() {
        let mut scratch = AnalysisScratch::new();

        let rich = Analyzer::builder(WhitespaceSplitTokenizer::new())
            .char_filter(CharReplaceFilter::new("<b>", ""))
            .char_filter(CharReplaceFilter::new("</b>", ""))
            .token_filter(LowercaseTokenFilter::new())
            .token_filter(GraphSynonymFilter)
            .token_filter(StopWordFilter::new(["the"]))
            .build();
        let plain = Analyzer::from_tokenizer(WhitespaceSplitTokenizer::new());

        let first: Vec<OwnedToken> = rich
            .pipeline("<b>THE Quorix</b>", &mut scratch)
            .collect_owned();
        assert_eq!(first[0].text, "article");
        assert_eq!(first[1].text, "quorix");
        assert_eq!(first[2].text, "engine");

        let second = plain
            .pipeline("Hello 🚀 World", &mut scratch)
            .collect_owned();
        assert_eq!(second.len(), 3);
        assert_eq!(second[1].text, "🚀");
        assert_eq!((second[1].start_utf16, second[1].end_utf16), (6, 8));
        assert_eq!((second[2].start_utf16, second[2].end_utf16), (9, 14));

        let mut pipe = rich.pipeline("first doc", &mut scratch);
        assert_eq!(pipe.count_tokens(), 2);
        pipe.reset("<b>NY</b>");
        let reset_tokens = pipe.collect_owned();
        assert_eq!(reset_tokens.len(), 2);
        assert_eq!(reset_tokens[0].text, "ny");
        assert_eq!(reset_tokens[1].text, "new york");
        // Adjacent deleted `</b>` shifts exclusive `end_utf16` from 5 to 9 per `BaseCharFilter.correct`.
        assert_eq!(
            (reset_tokens[0].start_utf16, reset_tokens[0].end_utf16),
            (3, 9)
        );

        // Explicit clear preserves correctness.
        scratch.clear();
        let third = rich.pipeline("Quorix", &mut scratch).collect_owned();
        assert_eq!(third.len(), 2);
        assert_eq!(third[0].text, "quorix");
        assert_eq!(third[1].text, "engine");
    }
}
