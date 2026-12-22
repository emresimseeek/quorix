//! Pure-Rust WordPiece tokenizer supporting HuggingFace `tokenizer.json` and `vocab.txt`.
//!
//! Zero C/C++ dependencies and `#![deny(unsafe_code)]` safe, making it compatible with
//! static `x86_64-unknown-linux-musl` builds.

use std::collections::HashMap;

use quorix_common::QuorixError;
use serde::{Deserialize, Serialize};

/// Default special tokens used by BERT-family encoders (MiniLM, BGE, E5, SPLADE).
pub const DEFAULT_CLS_TOKEN: &str = "[CLS]";
/// Default separator token.
pub const DEFAULT_SEP_TOKEN: &str = "[SEP]";
/// Default unknown token.
pub const DEFAULT_UNK_TOKEN: &str = "[UNK]";
/// Default padding token.
pub const DEFAULT_PAD_TOKEN: &str = "[PAD]";
/// Default WordPiece continuing subword prefix.
pub const DEFAULT_SUBWORD_PREFIX: &str = "##";
/// Default maximum character count per whitespace/punctuation-delimited word.
pub const DEFAULT_MAX_INPUT_CHARS_PER_WORD: usize = 100;

/// Configuration for [`WordPieceTokenizer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerConfig {
    /// Maximum sequence length including `[CLS]` and `[SEP]` tokens.
    pub max_seq_len: usize,
    /// Convert characters to lowercase before WordPiece lookup.
    pub do_lower_case: bool,
    /// Strip common diacritics/accents (e.g., `é` -> `e`, `ü` -> `u`) when lowercasing.
    pub strip_accents: bool,
    /// Beginning-of-sequence token.
    pub cls_token: String,
    /// Separator / end-of-sequence token.
    pub sep_token: String,
    /// Fallback token for out-of-vocabulary words or subwords.
    pub unk_token: String,
    /// Padding token used to pad sequences.
    pub pad_token: String,
    /// Prefix attached to non-initial subword pieces (typically `"##"`).
    pub continuing_subword_prefix: String,
    /// Words longer than this character limit map directly to `unk_token`.
    pub max_input_chars_per_word: usize,
    /// When `true`, single/pair encodes pad directly to `max_seq_len`.
    pub pad_to_max_len: bool,
}

impl Default for TokenizerConfig {
    fn default() -> Self {
        Self {
            max_seq_len: 512,
            do_lower_case: true,
            strip_accents: true,
            cls_token: DEFAULT_CLS_TOKEN.to_string(),
            sep_token: DEFAULT_SEP_TOKEN.to_string(),
            unk_token: DEFAULT_UNK_TOKEN.to_string(),
            pad_token: DEFAULT_PAD_TOKEN.to_string(),
            continuing_subword_prefix: DEFAULT_SUBWORD_PREFIX.to_string(),
            max_input_chars_per_word: DEFAULT_MAX_INPUT_CHARS_PER_WORD,
            pad_to_max_len: false,
        }
    }
}

impl TokenizerConfig {
    /// Convenience constructor setting `max_seq_len`.
    #[must_use]
    pub fn with_max_seq_len(mut self, max_seq_len: usize) -> Self {
        self.max_seq_len = max_seq_len;
        self
    }

    /// Convenience constructor setting `pad_to_max_len`.
    #[must_use]
    pub fn with_pad_to_max_len(mut self, pad_to_max_len: bool) -> Self {
        self.pad_to_max_len = pad_to_max_len;
        self
    }

    /// Convenience constructor setting `do_lower_case`.
    #[must_use]
    pub fn with_lower_case(mut self, do_lower_case: bool) -> Self {
        self.do_lower_case = do_lower_case;
        self
    }

    /// Convenience constructor setting `strip_accents`.
    #[must_use]
    pub fn with_strip_accents(mut self, strip_accents: bool) -> Self {
        self.strip_accents = strip_accents;
        self
    }
}

/// Tokenized model input ready for tensor construction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncodedSequence {
    /// Vocabulary token IDs.
    pub input_ids: Vec<u32>,
    /// Attention mask (`1` for real tokens, `0` for padding).
    pub attention_mask: Vec<u32>,
    /// Segment IDs (`0` for sequence A / padding, `1` for sequence B).
    pub token_type_ids: Vec<u32>,
    /// Surface WordPiece tokens aligned 1:1 with `input_ids`.
    pub tokens: Vec<String>,
}

impl EncodedSequence {
    /// Returns the total sequence length including padding.
    #[must_use]
    pub fn len(&self) -> usize {
        self.input_ids.len()
    }

    /// Returns `true` if the sequence has zero tokens.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.input_ids.is_empty()
    }

    /// Pads this sequence in place to `target_len` using `pad_id` and `pad_token`.
    pub fn pad_to(&mut self, target_len: usize, pad_id: u32, pad_token: &str) {
        if self.input_ids.len() >= target_len {
            return;
        }
        let extra = target_len - self.input_ids.len();
        self.input_ids.extend(std::iter::repeat_n(pad_id, extra));
        self.attention_mask.extend(std::iter::repeat_n(0, extra));
        self.token_type_ids.extend(std::iter::repeat_n(0, extra));
        self.tokens
            .extend(std::iter::repeat_n(pad_token.to_string(), extra));
    }
}

/// Pure-Rust WordPiece tokenizer for BERT-family encoders.
#[derive(Debug, Clone)]
pub struct WordPieceTokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<String>,
    config: TokenizerConfig,
    cls_id: u32,
    sep_id: u32,
    unk_id: u32,
    pad_id: u32,
}

impl WordPieceTokenizer {
    /// Builds a tokenizer from an ordered list of vocabulary tokens (`index == token_id`).
    pub fn from_vocab_list(
        tokens: Vec<String>,
        config: TokenizerConfig,
    ) -> Result<Self, QuorixError> {
        if config.max_seq_len < 3 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "tokenizer max_seq_len must be >= 3 to fit [CLS] and [SEP], got {}",
                    config.max_seq_len
                ),
            });
        }
        if tokens.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "tokenizer vocabulary must not be empty".to_string(),
            });
        }
        let mut vocab = HashMap::with_capacity(tokens.len());
        for (idx, tok) in tokens.iter().enumerate() {
            let id = u32::try_from(idx).map_err(|_| QuorixError::IllegalArgument {
                reason: format!("vocabulary size exceeds u32::MAX at index {idx}"),
            })?;
            vocab.entry(tok.clone()).or_insert(id);
        }

        let cls_id = require_special(&vocab, &config.cls_token, "cls_token")?;
        let sep_id = require_special(&vocab, &config.sep_token, "sep_token")?;
        let unk_id = require_special(&vocab, &config.unk_token, "unk_token")?;
        let pad_id = require_special(&vocab, &config.pad_token, "pad_token")?;

        Ok(Self {
            vocab,
            id_to_token: tokens,
            config,
            cls_id,
            sep_id,
            unk_id,
            pad_id,
        })
    }

    /// Loads a tokenizer from newline-delimited `vocab.txt` content.
    pub fn from_vocab_txt(content: &str, config: TokenizerConfig) -> Result<Self, QuorixError> {
        let tokens: Vec<String> = content
            .lines()
            .map(|line| line.trim_end_matches('\r').to_string())
            .filter(|line| !line.is_empty())
            .collect();
        Self::from_vocab_list(tokens, config)
    }

    /// Loads a tokenizer from HuggingFace `tokenizer.json` content.
    pub fn from_tokenizer_json(json: &str, max_seq_len: usize) -> Result<Self, QuorixError> {
        if max_seq_len < 3 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "tokenizer max_seq_len must be >= 3 to fit [CLS] and [SEP], got {max_seq_len}"
                ),
            });
        }
        let raw: HfTokenizerJson =
            serde_json::from_str(json).map_err(|err| QuorixError::Parsing {
                reason: format!("failed to parse tokenizer.json: {err}"),
                line: Some(err.line() as u32),
                col: Some(err.column() as u32),
                caused_by: None,
            })?;

        let mut config = TokenizerConfig {
            max_seq_len,
            ..TokenizerConfig::default()
        };

        if let Some(norm) = raw.normalizer {
            if let Some(lower) = norm.lowercase {
                config.do_lower_case = lower;
            }
            if let Some(strip) = norm.strip_accents {
                config.strip_accents = strip;
            }
        }
        if let Some(unk) = raw.model.unk_token {
            config.unk_token = unk;
        }
        if let Some(prefix) = raw.model.continuing_subword_prefix {
            config.continuing_subword_prefix = prefix;
        }
        if let Some(max_chars) = raw.model.max_input_chars_per_word {
            config.max_input_chars_per_word = max_chars;
        }

        let mut max_id: usize = 0;
        for &id in raw.model.vocab.values() {
            max_id = max_id.max(id as usize);
        }
        for added in &raw.added_tokens {
            max_id = max_id.max(added.id as usize);
        }
        if raw.model.vocab.is_empty() {
            return Err(QuorixError::Parsing {
                reason: "tokenizer.json model.vocab is empty".to_string(),
                line: None,
                col: None,
                caused_by: None,
            });
        }

        let mut id_to_token = vec![String::new(); max_id + 1];
        let mut vocab = HashMap::with_capacity(raw.model.vocab.len() + raw.added_tokens.len());

        for (tok, id) in raw.model.vocab {
            if let Some(slot) = id_to_token.get_mut(id as usize) {
                *slot = tok.clone();
            }
            vocab.insert(tok, id);
        }
        for added in raw.added_tokens {
            if let Some(slot) = id_to_token.get_mut(added.id as usize)
                && slot.is_empty()
            {
                *slot = added.content.clone();
            }
            vocab.entry(added.content).or_insert(added.id);
        }

        if let Some(trunc) = raw.truncation
            && let Some(limit) = trunc.max_length
            && limit >= 3
            && limit < config.max_seq_len
        {
            config.max_seq_len = limit;
        }

        let cls_id = require_special(&vocab, &config.cls_token, "cls_token")?;
        let sep_id = require_special(&vocab, &config.sep_token, "sep_token")?;
        let unk_id = require_special(&vocab, &config.unk_token, "unk_token")?;
        let pad_id = require_special(&vocab, &config.pad_token, "pad_token")?;

        Ok(Self {
            vocab,
            id_to_token,
            config,
            cls_id,
            sep_id,
            unk_id,
            pad_id,
        })
    }

    /// Returns the tokenizer configuration.
    #[must_use]
    pub fn config(&self) -> &TokenizerConfig {
        &self.config
    }

    /// Returns the vocabulary size.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Looks up a token ID by surface token string.
    #[must_use]
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    /// Looks up a surface token string by token ID.
    #[must_use]
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(id as usize).map(String::as_str)
    }

    /// Returns the padding token ID.
    #[must_use]
    pub const fn pad_id(&self) -> u32 {
        self.pad_id
    }

    /// Returns the `[CLS]` token ID.
    #[must_use]
    pub const fn cls_id(&self) -> u32 {
        self.cls_id
    }

    /// Returns the `[SEP]` token ID.
    #[must_use]
    pub const fn sep_id(&self) -> u32 {
        self.sep_id
    }

    /// Returns the `[UNK]` token ID.
    #[must_use]
    pub const fn unk_id(&self) -> u32 {
        self.unk_id
    }

    /// Encodes a single text input into `[CLS] tokens [SEP]`, truncated to `max_seq_len`.
    pub fn encode(&self, text: &str) -> Result<EncodedSequence, QuorixError> {
        let max_tokens = self.config.max_seq_len.saturating_sub(2);
        let mut pieces = self.tokenize_pieces(text);
        pieces.truncate(max_tokens);

        let capacity = if self.config.pad_to_max_len {
            self.config.max_seq_len
        } else {
            pieces.len() + 2
        };

        let mut input_ids = Vec::with_capacity(capacity);
        let mut attention_mask = Vec::with_capacity(capacity);
        let mut token_type_ids = Vec::with_capacity(capacity);
        let mut tokens = Vec::with_capacity(capacity);

        input_ids.push(self.cls_id);
        attention_mask.push(1);
        token_type_ids.push(0);
        tokens.push(self.config.cls_token.clone());

        for (tok, id) in pieces {
            input_ids.push(id);
            attention_mask.push(1);
            token_type_ids.push(0);
            tokens.push(tok);
        }

        input_ids.push(self.sep_id);
        attention_mask.push(1);
        token_type_ids.push(0);
        tokens.push(self.config.sep_token.clone());

        let mut seq = EncodedSequence {
            input_ids,
            attention_mask,
            token_type_ids,
            tokens,
        };
        if self.config.pad_to_max_len {
            seq.pad_to(self.config.max_seq_len, self.pad_id, &self.config.pad_token);
        }
        Ok(seq)
    }

    /// Encodes a `(query, document)` pair into `[CLS] query [SEP] doc [SEP]` for cross-encoders.
    ///
    /// Uses longest-first truncation to stay within `max_seq_len`.
    pub fn encode_pair(&self, query: &str, document: &str) -> Result<EncodedSequence, QuorixError> {
        let max_combined = self.config.max_seq_len.saturating_sub(3);
        let mut a = self.tokenize_pieces(query);
        let mut b = self.tokenize_pieces(document);

        while a.len() + b.len() > max_combined {
            if a.len() > b.len() {
                a.pop();
            } else {
                b.pop();
            }
        }

        let capacity = if self.config.pad_to_max_len {
            self.config.max_seq_len
        } else {
            a.len() + b.len() + 3
        };

        let mut input_ids = Vec::with_capacity(capacity);
        let mut attention_mask = Vec::with_capacity(capacity);
        let mut token_type_ids = Vec::with_capacity(capacity);
        let mut tokens = Vec::with_capacity(capacity);

        input_ids.push(self.cls_id);
        attention_mask.push(1);
        token_type_ids.push(0);
        tokens.push(self.config.cls_token.clone());

        for (tok, id) in a {
            input_ids.push(id);
            attention_mask.push(1);
            token_type_ids.push(0);
            tokens.push(tok);
        }

        input_ids.push(self.sep_id);
        attention_mask.push(1);
        token_type_ids.push(0);
        tokens.push(self.config.sep_token.clone());

        for (tok, id) in b {
            input_ids.push(id);
            attention_mask.push(1);
            token_type_ids.push(1);
            tokens.push(tok);
        }

        input_ids.push(self.sep_id);
        attention_mask.push(1);
        token_type_ids.push(1);
        tokens.push(self.config.sep_token.clone());

        let mut seq = EncodedSequence {
            input_ids,
            attention_mask,
            token_type_ids,
            tokens,
        };
        if self.config.pad_to_max_len {
            seq.pad_to(self.config.max_seq_len, self.pad_id, &self.config.pad_token);
        }
        Ok(seq)
    }

    /// Encodes a batch of texts and right-pads all sequences to the longest sequence in the batch
    /// (or `max_seq_len` when `pad_to_max_len` is `true`).
    pub fn encode_batch(&self, texts: &[&str]) -> Result<Vec<EncodedSequence>, QuorixError> {
        let mut batch = Vec::with_capacity(texts.len());
        let mut max_len = if self.config.pad_to_max_len {
            self.config.max_seq_len
        } else {
            0
        };
        for text in texts {
            let seq = self.encode(text)?;
            max_len = max_len.max(seq.len());
            batch.push(seq);
        }
        for seq in &mut batch {
            seq.pad_to(max_len, self.pad_id, &self.config.pad_token);
        }
        Ok(batch)
    }

    /// Encodes a batch of `(query, document)` pairs and pads all sequences to a uniform length.
    pub fn encode_pair_batch(
        &self,
        query: &str,
        documents: &[&str],
    ) -> Result<Vec<EncodedSequence>, QuorixError> {
        let mut batch = Vec::with_capacity(documents.len());
        let mut max_len = if self.config.pad_to_max_len {
            self.config.max_seq_len
        } else {
            0
        };
        for doc in documents {
            let seq = self.encode_pair(query, doc)?;
            max_len = max_len.max(seq.len());
            batch.push(seq);
        }
        for seq in &mut batch {
            seq.pad_to(max_len, self.pad_id, &self.config.pad_token);
        }
        Ok(batch)
    }

    /// Runs basic normalization + punctuation/CJK splitting + greedy WordPiece subword matching.
    #[must_use]
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        self.tokenize_pieces(text)
            .into_iter()
            .map(|(tok, _)| tok)
            .collect()
    }

    fn tokenize_pieces(&self, text: &str) -> Vec<(String, u32)> {
        let basic_tokens = self.basic_tokenize(text);
        let mut out = Vec::new();
        for word in basic_tokens {
            if word.chars().count() > self.config.max_input_chars_per_word {
                out.push((self.config.unk_token.clone(), self.unk_id));
                continue;
            }
            let subwords = self.wordpiece_split(&word);
            out.extend(subwords);
        }
        out
    }

    fn basic_tokenize(&self, text: &str) -> Vec<String> {
        let mut tokens = Vec::new();
        let mut current = String::new();

        for ch in text.chars() {
            if ch == '\0' || ch == '\u{FFFD}' {
                continue;
            }
            if is_control_char(ch) {
                continue;
            }
            if ch.is_whitespace() {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
                continue;
            }
            if is_cjk_char(ch) {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
                tokens.push(ch.to_string());
                continue;
            }

            let normalized_iter = self.normalize_char(ch);
            for nch in normalized_iter {
                if is_combining_mark(nch) && self.config.strip_accents {
                    continue;
                }
                if is_bert_punctuation(nch) {
                    if !current.is_empty() {
                        tokens.push(std::mem::take(&mut current));
                    }
                    tokens.push(nch.to_string());
                } else {
                    current.push(nch);
                }
            }
        }
        if !current.is_empty() {
            tokens.push(current);
        }
        tokens
    }

    fn normalize_char(&self, ch: char) -> Vec<char> {
        let mut out = Vec::with_capacity(2);
        if self.config.do_lower_case {
            for lc in ch.to_lowercase() {
                if self.config.strip_accents {
                    if is_combining_mark(lc) {
                        continue;
                    }
                    out.push(strip_latin_accent(lc));
                } else {
                    out.push(lc);
                }
            }
        } else if self.config.strip_accents {
            if !is_combining_mark(ch) {
                out.push(strip_latin_accent(ch));
            }
        } else {
            out.push(ch);
        }
        out
    }

    fn wordpiece_split(&self, word: &str) -> Vec<(String, u32)> {
        let mut result = Vec::new();
        let char_indices: Vec<(usize, char)> = word.char_indices().collect();
        let mut start_idx = 0usize;
        let mut is_bad = false;
        let mut candidate = String::new();

        while start_idx < char_indices.len() {
            let start_byte = char_indices[start_idx].0;
            let mut end_idx = char_indices.len();
            let mut found: Option<(String, u32)> = None;

            while start_idx < end_idx {
                let end_byte = if end_idx == char_indices.len() {
                    word.len()
                } else {
                    char_indices[end_idx].0
                };
                candidate.clear();
                if start_idx > 0 {
                    candidate.push_str(&self.config.continuing_subword_prefix);
                }
                candidate.push_str(&word[start_byte..end_byte]);

                if let Some(&id) = self.vocab.get(&candidate) {
                    found = Some((candidate.clone(), id));
                    break;
                }
                end_idx -= 1;
            }

            match found {
                Some(pair) => {
                    result.push(pair);
                    start_idx = end_idx;
                }
                None => {
                    is_bad = true;
                    break;
                }
            }
        }

        if is_bad {
            vec![(self.config.unk_token.clone(), self.unk_id)]
        } else {
            result
        }
    }
}

fn require_special(
    vocab: &HashMap<String, u32>,
    token: &str,
    name: &str,
) -> Result<u32, QuorixError> {
    vocab
        .get(token)
        .copied()
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("tokenizer vocabulary is missing required {name} '{token}'"),
        })
}

fn is_control_char(ch: char) -> bool {
    if matches!(ch, '\t' | '\n' | '\r') {
        return false;
    }
    ch.is_control()
}

fn is_combining_mark(ch: char) -> bool {
    matches!(ch as u32, 0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F)
}

fn is_bert_punctuation(ch: char) -> bool {
    let cp = ch as u32;
    if matches!(cp, 33..=47 | 58..=64 | 91..=96 | 123..=126) {
        return true;
    }
    ch.is_ascii_punctuation()
}

fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch as u32,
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

/// Pure-Rust folding for common Latin-1 Supplement & Latin Extended-A diacritics.
fn strip_latin_accent(ch: char) -> char {
    match ch {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => 'a',
        'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' | 'Ā' | 'Ă' | 'Ą' => 'A',
        'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => 'c',
        'Ç' | 'Ć' | 'Ĉ' | 'Ċ' | 'Č' => 'C',
        'ď' | 'đ' => 'd',
        'Ď' | 'Đ' => 'D',
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => 'e',
        'È' | 'É' | 'Ê' | 'Ë' | 'Ē' | 'Ĕ' | 'Ė' | 'Ę' | 'Ě' => 'E',
        'ĝ' | 'ğ' | 'ġ' | 'ģ' => 'g',
        'Ĝ' | 'Ğ' | 'Ġ' | 'Ģ' => 'G',
        'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' => 'i',
        'Ì' | 'Í' | 'Î' | 'Ï' | 'Ĩ' | 'Ī' | 'Ĭ' | 'Į' => 'I',
        'ñ' | 'ń' | 'ņ' | 'ň' => 'n',
        'Ñ' | 'Ń' | 'Ņ' | 'Ň' => 'N',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ō' | 'ŏ' | 'ő' => 'o',
        'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ō' | 'Ŏ' | 'Ő' => 'O',
        'ŕ' | 'ŗ' | 'ř' => 'r',
        'Ŕ' | 'Ŗ' | 'Ř' => 'R',
        'ś' | 'ŝ' | 'ş' | 'š' => 's',
        'Ś' | 'Ŝ' | 'Ş' | 'Š' => 'S',
        'ţ' | 'ť' => 't',
        'Ţ' | 'Ť' => 'T',
        'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => 'u',
        'Ù' | 'Ú' | 'Û' | 'Ü' | 'Ũ' | 'Ū' | 'Ŭ' | 'Ů' | 'Ű' | 'Ų' => 'U',
        'ý' | 'ÿ' | 'ŷ' => 'y',
        'Ý' | 'Ÿ' | 'Ŷ' => 'Y',
        'ź' | 'ż' | 'ž' => 'z',
        'Ź' | 'Ż' | 'Ž' => 'Z',
        other => other,
    }
}

#[derive(Debug, Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    normalizer: Option<HfNormalizer>,
    #[serde(default)]
    truncation: Option<HfTruncation>,
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    model: HfModel,
}

#[derive(Debug, Deserialize)]
struct HfNormalizer {
    #[serde(default)]
    lowercase: Option<bool>,
    #[serde(default)]
    strip_accents: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct HfTruncation {
    #[serde(default)]
    max_length: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
}

#[derive(Debug, Deserialize)]
struct HfModel {
    #[serde(default)]
    unk_token: Option<String>,
    #[serde(default)]
    continuing_subword_prefix: Option<String>,
    #[serde(default)]
    max_input_chars_per_word: Option<usize>,
    vocab: HashMap<String, u32>,
}
