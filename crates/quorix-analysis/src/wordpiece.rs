//! Built-in WordPiece tokenizers (`bert-uncased` and `mbert-uncased`) matching OpenSearch 3.10.1
//! (`ml-commons` `HFModelTokenizer` backed by `google-bert/bert-base-uncased` and
//! `google-bert/bert-base-multilingual-uncased` vocabularies and OpenSearch IDF token weights).
//!
//! Data files (`data/bert_uncased.bin.z`, `data/mbert_uncased.bin.z`) are compressed with zlib
//! and decompressed lazily via [`OnceLock`] on first use so nodes that never invoke these
//! analyzers pay zero decompression time and zero heap memory.

use std::io::Read as _;
use std::sync::OnceLock;

use flate2::read::ZlibDecoder;
use icu_normalizer::{DecomposingNormalizer, DecomposingNormalizerBorrowed};
use icu_properties::CodePointMapData;
use icu_properties::props::GeneralCategory;

use crate::pipeline::{TokenBuffer, Tokenizer, TokenizerCursor};
use crate::token::{OwnedToken, TokenKind, TokenRef};

const BERT_UNCASED_DATA: &[u8] = include_bytes!("../data/bert_uncased.bin.z");
const MBERT_UNCASED_DATA: &[u8] = include_bytes!("../data/mbert_uncased.bin.z");

const UNK_TOKEN: &str = "[UNK]";
const CONTINUING_SUBWORD_PREFIX: &str = "##";
const MAX_INPUT_CHARS_PER_WORD: usize = 100;
const DEFAULT_TOKEN_WEIGHT: f32 = 1.0;

/// Special added tokens matched case-sensitively before normalization (`normalized: false`).
const ADDED_TOKENS: &[&str] = &["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"];

const EMPTY_SLOT: u32 = u32::MAX;

/// Selects one of the built-in WordPiece vocabularies and IDF weight tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WordPieceModel {
    /// `bert-uncased` (`google-bert/bert-base-uncased`, 30,522 tokens).
    BertUncased,
    /// `mbert-uncased` (`google-bert/bert-base-multilingual-uncased`, 105,879 tokens).
    MbertUncased,
}

impl WordPieceModel {
    /// Canonical OpenSearch analyzer/tokenizer name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BertUncased => "bert-uncased",
            Self::MbertUncased => "mbert-uncased",
        }
    }

    fn vocab(self) -> &'static WordPieceVocab {
        static BERT: OnceLock<WordPieceVocab> = OnceLock::new();
        static MBERT: OnceLock<WordPieceVocab> = OnceLock::new();
        match self {
            Self::BertUncased => BERT.get_or_init(|| WordPieceVocab::load(BERT_UNCASED_DATA)),
            Self::MbertUncased => MBERT.get_or_init(|| WordPieceVocab::load(MBERT_UNCASED_DATA)),
        }
    }
}

/// Compact read-only WordPiece vocabulary and IDF weight store.
struct WordPieceVocab {
    arena: Box<[u8]>,
    offsets: Box<[u32]>,
    weights: Box<[f32]>,
    slots: Box<[u32]>,
    mask: usize,
}

impl WordPieceVocab {
    fn load(compressed: &[u8]) -> Self {
        let mut raw = Vec::with_capacity(compressed.len().saturating_mul(2));
        ZlibDecoder::new(compressed)
            .read_to_end(&mut raw)
            .expect("embedded WordPiece vocabulary must be valid zlib data");

        assert!(raw.len() >= 4, "truncated WordPiece vocab header");
        let count = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        let mut pos = 4_usize;

        let mut arena = Vec::with_capacity(raw.len().saturating_sub(count.saturating_mul(5)));
        let mut offsets = Vec::with_capacity(count + 1);
        offsets.push(0);

        for _ in 0..count {
            let first = raw[pos];
            pos += 1;
            let len = if first < 255 {
                usize::from(first)
            } else {
                let hi_lo = u16::from_le_bytes([raw[pos], raw[pos + 1]]);
                pos += 2;
                usize::from(hi_lo)
            };
            arena.extend_from_slice(&raw[pos..pos + len]);
            pos += len;
            let next_off = u32::try_from(arena.len()).expect("vocab arena fits in u32");
            offsets.push(next_off);
        }

        let mut weights = Vec::with_capacity(count);
        for _ in 0..count {
            let w = f32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]);
            pos += 4;
            weights.push(w);
        }
        assert_eq!(pos, raw.len(), "trailing bytes in WordPiece vocab blob");

        let cap = (count.saturating_mul(2)).max(16).next_power_of_two();
        let mask = cap - 1;
        let mut slots = vec![EMPTY_SLOT; cap];
        for id in 0..count {
            let start = offsets[id] as usize;
            let end = offsets[id + 1] as usize;
            let tok = &arena[start..end];
            let mut idx = (hash_bytes(tok) as usize) & mask;
            while slots[idx] != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            slots[idx] = id as u32;
        }

        Self {
            arena: arena.into_boxed_slice(),
            offsets: offsets.into_boxed_slice(),
            weights: weights.into_boxed_slice(),
            slots: slots.into_boxed_slice(),
            mask,
        }
    }

    #[inline]
    fn lookup_id(&self, token: &[u8]) -> Option<u32> {
        let mut idx = (hash_bytes(token) as usize) & self.mask;
        loop {
            let id = self.slots[idx];
            if id == EMPTY_SLOT {
                return None;
            }
            let i = id as usize;
            let start = self.offsets[i] as usize;
            let end = self.offsets[i + 1] as usize;
            if &self.arena[start..end] == token {
                return Some(id);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn weight(&self, token: &str) -> f32 {
        match self.lookup_id(token.as_bytes()) {
            Some(id) => self.weights[id as usize],
            None => DEFAULT_TOKEN_WEIGHT,
        }
    }
}

#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    // FNV-1a 64-bit mixed with a final avalanche for clean linear-probing distribution.
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3_u64);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd_u64);
    h ^= h >> 33;
    h
}

/// Returns `true` if `token` matches an OpenSearch `bert-uncased` / `mbert-uncased` added token
/// starting at the beginning of `rest`.
#[inline]
fn match_added_token(rest: &str) -> Option<&'static str> {
    if !rest.starts_with('[') {
        return None;
    }
    ADDED_TOKENS.iter().copied().find(|&t| rest.starts_with(t))
}

#[inline]
fn is_bert_whitespace(
    ch: char,
    gc: &icu_properties::CodePointMapDataBorrowed<'_, GeneralCategory>,
) -> bool {
    matches!(ch, ' ' | '\t' | '\n' | '\r')
        || matches!(
            gc.get(ch),
            GeneralCategory::SpaceSeparator
                | GeneralCategory::LineSeparator
                | GeneralCategory::ParagraphSeparator
        )
}

#[inline]
fn is_bert_control(
    ch: char,
    gc: &icu_properties::CodePointMapDataBorrowed<'_, GeneralCategory>,
) -> bool {
    if matches!(ch, '\t' | '\n' | '\r') {
        return false;
    }
    matches!(
        gc.get(ch),
        GeneralCategory::Control
            | GeneralCategory::Format
            | GeneralCategory::Surrogate
            | GeneralCategory::PrivateUse
            | GeneralCategory::Unassigned
    )
}

#[inline]
fn is_bert_punctuation(
    ch: char,
    gc: &icu_properties::CodePointMapDataBorrowed<'_, GeneralCategory>,
) -> bool {
    let cp = ch as u32;
    matches!(cp, 33..=47 | 58..=64 | 91..=96 | 123..=126)
        || matches!(
            gc.get(ch),
            GeneralCategory::ConnectorPunctuation
                | GeneralCategory::DashPunctuation
                | GeneralCategory::OpenPunctuation
                | GeneralCategory::ClosePunctuation
                | GeneralCategory::InitialPunctuation
                | GeneralCategory::FinalPunctuation
                | GeneralCategory::OtherPunctuation
        )
}

#[inline]
fn is_cjk_char(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B820..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
    )
}

/// BERT WordPiece tokenizer matching OpenSearch 3.10.1's `bert-uncased` and `mbert-uncased`
/// pre-configured tokenizers and analyzers.
///
/// Emits Unicode scalar value (`char`) offsets matching HuggingFace `tokenizers` / DJL
/// `Encoding.getCharTokenSpans()` in OpenSearch 3.10.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WordPieceTokenizer {
    model: WordPieceModel,
}

impl WordPieceTokenizer {
    /// Creates a lazy tokenizer for `model`. Vocabulary decompression happens only on first use.
    #[must_use]
    pub const fn new(model: WordPieceModel) -> Self {
        Self { model }
    }

    /// Returns the model selected by this tokenizer.
    #[must_use]
    pub const fn model(self) -> WordPieceModel {
        self.model
    }

    /// Tokenizes `input` into owned tokens (convenience helper for direct callers and tests).
    #[must_use]
    pub fn tokenize(&self, input: &str) -> Vec<OwnedToken> {
        let mut buf = TokenBuffer::new();
        self.tokenize_into(input, &mut buf);
        let mut out = Vec::with_capacity(buf.len());
        while let Some(tok) = buf.pop_token() {
            out.push(tok.to_owned_token());
        }
        out
    }

    /// Looks up the IDF weight for `token` (defaulting to `1.0` when absent from the table).
    #[must_use]
    pub fn token_weight(&self, token: &str) -> f32 {
        self.model.vocab().weight(token)
    }

    fn emit_wordpiece_word(
        vocab: &WordPieceVocab,
        word: &str,
        spans: &[(u32, u32)],
        scratch: &mut String,
        out: &mut TokenBuffer,
    ) {
        let char_count = spans.len();
        if char_count == 0 {
            return;
        }
        let word_start = spans[0].0;
        let word_end = spans[char_count - 1].1;
        if char_count > MAX_INPUT_CHARS_PER_WORD {
            out.push_token(UNK_TOKEN, word_start, word_end, 1, 1, TokenKind::Word);
            return;
        }

        // Collect byte offsets of each char boundary inside `word`.
        let mut byte_bounds: Vec<usize> = Vec::with_capacity(char_count + 1);
        for (byte_idx, _) in word.char_indices() {
            byte_bounds.push(byte_idx);
        }
        byte_bounds.push(word.len());

        let mut pieces: Vec<(usize, usize, bool)> = Vec::new();
        let mut start = 0_usize;
        while start < char_count {
            let mut end = char_count;
            let mut matched = false;
            while start < end {
                let s_byte = byte_bounds[start];
                let e_byte = byte_bounds[end];
                let slice = &word[s_byte..e_byte];
                let key = if start == 0 {
                    slice
                } else {
                    scratch.clear();
                    scratch.push_str(CONTINUING_SUBWORD_PREFIX);
                    scratch.push_str(slice);
                    scratch.as_str()
                };
                if vocab.lookup_id(key.as_bytes()).is_some() {
                    pieces.push((start, end, start > 0));
                    matched = true;
                    break;
                }
                end -= 1;
            }
            if !matched {
                out.push_token(UNK_TOKEN, word_start, word_end, 1, 1, TokenKind::Word);
                return;
            }
            start = end;
        }

        for (p_start, p_end, is_sub) in pieces {
            let s_byte = byte_bounds[p_start];
            let e_byte = byte_bounds[p_end];
            let tok_start = spans[p_start].0;
            let tok_end = spans[p_end - 1].1;
            if is_sub {
                out.push_mapped_text(tok_start, tok_end, 1, 1, TokenKind::Word, |dst| {
                    dst.push_str(CONTINUING_SUBWORD_PREFIX);
                    dst.push_str(&word[s_byte..e_byte]);
                });
            } else {
                out.push_token(
                    &word[s_byte..e_byte],
                    tok_start,
                    tok_end,
                    1,
                    1,
                    TokenKind::Word,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn tokenize_normalized_span(
        vocab: &WordPieceVocab,
        segment: &str,
        base_char_offset: u32,
        nfd: &DecomposingNormalizerBorrowed<'_>,
        gc: &icu_properties::CodePointMapDataBorrowed<'_, GeneralCategory>,
        word_buf: &mut String,
        span_buf: &mut Vec<(u32, u32)>,
        scratch: &mut String,
        out: &mut TokenBuffer,
    ) {
        let flush_word =
            |wb: &mut String, sb: &mut Vec<(u32, u32)>, sc: &mut String, dst: &mut TokenBuffer| {
                if !wb.is_empty() {
                    Self::emit_wordpiece_word(vocab, wb, sb, sc, dst);
                    wb.clear();
                    sb.clear();
                }
            };

        let mut single_char_utf8 = [0u8; 4];
        for (rel_idx, ch) in segment.chars().enumerate() {
            let orig_start = base_char_offset + rel_idx as u32;
            let orig_end = orig_start + 1;
            let cp = ch as u32;
            if cp == 0 || cp == 0xFFFD || is_bert_control(ch, gc) {
                continue;
            }
            if is_bert_whitespace(ch, gc) {
                flush_word(word_buf, span_buf, scratch, out);
                continue;
            }

            let s = ch.encode_utf8(&mut single_char_utf8);
            let decomposed = nfd.normalize(s);
            for dc in decomposed.chars() {
                if gc.get(dc) == GeneralCategory::NonspacingMark {
                    continue;
                }
                if is_cjk_char(dc) {
                    flush_word(word_buf, span_buf, scratch, out);
                    let mut cbuf = [0u8; 4];
                    let cs = dc.encode_utf8(&mut cbuf);
                    span_buf.push((orig_start, orig_end));
                    Self::emit_wordpiece_word(vocab, cs, span_buf, scratch, out);
                    span_buf.clear();
                    continue;
                }
                for lc in dc.to_lowercase() {
                    if gc.get(lc) == GeneralCategory::NonspacingMark {
                        continue;
                    }
                    if is_bert_whitespace(lc, gc) {
                        flush_word(word_buf, span_buf, scratch, out);
                    } else if is_bert_punctuation(lc, gc) {
                        flush_word(word_buf, span_buf, scratch, out);
                        let mut pbuf = [0u8; 4];
                        let ps = lc.encode_utf8(&mut pbuf);
                        span_buf.push((orig_start, orig_end));
                        Self::emit_wordpiece_word(vocab, ps, span_buf, scratch, out);
                        span_buf.clear();
                    } else {
                        word_buf.push(lc);
                        span_buf.push((orig_start, orig_end));
                    }
                }
            }
        }
        flush_word(word_buf, span_buf, scratch, out);
    }
}

impl Tokenizer for WordPieceTokenizer {
    fn next_token<'a>(
        &self,
        _input: &'a str,
        _cursor: &mut TokenizerCursor,
    ) -> Option<TokenRef<'a>> {
        // WordPiece synthesizes normalized/prefixed tokens; `AnalyzerPipeline` uses `tokenize_into`.
        None
    }

    fn is_buffered(&self) -> bool {
        true
    }

    fn tokenize_into(&self, input: &str, out: &mut TokenBuffer) -> bool {
        if input.is_empty() {
            return true;
        }
        let vocab = self.model.vocab();
        let nfd = DecomposingNormalizer::new_nfd();
        let gc = CodePointMapData::<GeneralCategory>::new();

        let mut word_buf = String::with_capacity(64);
        let mut span_buf = Vec::with_capacity(64);
        let mut scratch = String::with_capacity(64);

        let mut byte_pos = 0_usize;
        let mut seg_start_byte = 0_usize;
        let mut char_pos = 0_u32;
        let mut seg_start_char = 0_u32;

        while byte_pos < input.len() {
            let rest = &input[byte_pos..];
            if let Some(special) = match_added_token(rest) {
                if seg_start_byte < byte_pos {
                    Self::tokenize_normalized_span(
                        vocab,
                        &input[seg_start_byte..byte_pos],
                        seg_start_char,
                        &nfd,
                        &gc,
                        &mut word_buf,
                        &mut span_buf,
                        &mut scratch,
                        out,
                    );
                }
                let special_chars = special.chars().count() as u32;
                out.push_token(
                    special,
                    char_pos,
                    char_pos + special_chars,
                    1,
                    1,
                    TokenKind::Word,
                );
                byte_pos += special.len();
                char_pos += special_chars;
                seg_start_byte = byte_pos;
                seg_start_char = char_pos;
                continue;
            }
            let ch = rest.chars().next().expect("non-empty rest");
            byte_pos += ch.len_utf8();
            char_pos += 1;
        }

        if seg_start_byte < input.len() {
            Self::tokenize_normalized_span(
                vocab,
                &input[seg_start_byte..],
                seg_start_char,
                &nfd,
                &gc,
                &mut word_buf,
                &mut span_buf,
                &mut scratch,
                out,
            );
        }
        true
    }

    fn sparse_token_weight(&self, token: &str) -> Option<f32> {
        Some(self.token_weight(token))
    }
}
