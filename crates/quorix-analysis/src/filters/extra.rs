//! Further `analysis-common` token filters: case, folding, normalization, common grams,
//! decompounding, min hash, delimited payload/term frequency and the conditional wrappers.

use std::collections::{BTreeSet, HashSet};

use quorix_common::{QuorixError, QuorixResult};

use super::predicate::evaluate_predicate;
use super::script_expr::ScriptExpr;
use crate::pipeline::{TokenBuffer, TokenEmitter, TokenFilter, run_filter_stage};
use crate::token::{TokenKind, TokenRef};

/// Boxed filter as stored in the registry.
pub type BoxedFilter = Box<dyn TokenFilter + Send + Sync>;

fn replace_chars(token: TokenRef<'_>, out: &mut TokenEmitter<'_>, f: impl Fn(char) -> char) {
    out.emit_mapped_text(token, |arena| arena.extend(token.text.chars().map(&f)));
}

// ---------------------------------------------------------------------------------------------
// uppercase, classic, scandinavian, serbian
// ---------------------------------------------------------------------------------------------

/// `uppercase` token filter (single code point mappings only, like `Character.toUpperCase`).
#[derive(Debug, Default, Clone, Copy)]
pub struct UppercaseFilter;

impl TokenFilter for UppercaseFilter {
    fn is_multi_term_aware(&self) -> bool {
        true
    }

    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        replace_chars(token, out, |c| {
            let mut up = c.to_uppercase();
            match (up.next(), up.next()) {
                (Some(u), None) => u,
                _ => c,
            }
        });
    }
}

/// `classic` token filter: strips a trailing `'s` from apostrophe tokens and the dots of acronyms.
#[derive(Debug, Default, Clone, Copy)]
pub struct ClassicTokenFilter;

impl TokenFilter for ClassicTokenFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        match token.kind {
            TokenKind::Apostrophe if token.text.ends_with("'s") || token.text.ends_with("'S") => {
                out.emit_with_text(token, &token.text[..token.text.len() - 2]);
            }
            TokenKind::Acronym => {
                let text: String = token.text.chars().filter(|c| *c != '.').collect();
                out.emit_with_text(token, &text);
            }
            _ => out.emit(token),
        }
    }
}

/// `scandinavian_folding`: folds the Scandinavian vowels to plain `a` and `o`.
#[derive(Debug, Default, Clone, Copy)]
pub struct ScandinavianFoldingFilter;

impl TokenFilter for ScandinavianFoldingFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let mut buf: Vec<char> = token.text.chars().collect();
        let mut len = buf.len();
        let mut i = 0;
        while i < len {
            match buf[i] {
                'å' | 'ä' | 'æ' => buf[i] = 'a',
                'Å' | 'Ä' | 'Æ' => buf[i] = 'A',
                'ø' | 'ö' => buf[i] = 'o',
                'Ø' | 'Ö' => buf[i] = 'O',
                c if len - 1 > i => {
                    let next = buf[i + 1];
                    let fold = match c {
                        'a' | 'A' => matches!(next, 'a' | 'A' | 'e' | 'E' | 'o' | 'O'),
                        'o' | 'O' => matches!(next, 'e' | 'E' | 'o' | 'O'),
                        _ => false,
                    };
                    if fold {
                        buf.remove(i + 1);
                        len -= 1;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        let text: String = buf[..len].iter().collect();
        if text == token.text {
            out.emit(token);
        } else {
            out.emit_with_text(token, &text);
        }
    }
}

/// `scandinavian_normalization`: unifies the Scandinavian vowel spellings (`ä` to `æ`, `aa` to `å`).
#[derive(Debug, Default, Clone, Copy)]
pub struct ScandinavianNormalizationFilter;

impl TokenFilter for ScandinavianNormalizationFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let mut chars: Vec<char> = token.text.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            match chars[i] {
                'ä' => chars[i] = 'æ',
                'Ä' => chars[i] = 'Æ',
                'ö' => chars[i] = 'ø',
                'Ö' => chars[i] = 'Ø',
                c @ ('a' | 'A' | 'o' | 'O') if i + 1 < chars.len() => {
                    let next = chars[i + 1].to_ascii_lowercase();
                    let upper = c.is_ascii_uppercase();
                    let merged = match (c.to_ascii_lowercase(), next) {
                        ('a', 'a' | 'o') => Some(if upper { 'Å' } else { 'å' }),
                        ('a', 'e') => Some(if upper { 'Æ' } else { 'æ' }),
                        ('o', 'e' | 'o') => Some(if upper { 'Ø' } else { 'ø' }),
                        _ => None,
                    };
                    if let Some(m) = merged {
                        chars.remove(i + 1);
                        chars[i] = m;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        let text: String = chars.into_iter().collect();
        out.emit_with_text(token, &text);
    }
}

/// `serbian_normalization`: transliterates Serbian Cyrillic and folds diacritics to ASCII.
#[derive(Debug, Default, Clone, Copy)]
pub struct SerbianNormalizationFilter;

impl TokenFilter for SerbianNormalizationFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit_mapped_text(token, |arena| {
            for c in token.text.chars() {
                match c {
                    'а' => arena.push('a'),
                    'б' => arena.push('b'),
                    'в' => arena.push('v'),
                    'г' => arena.push('g'),
                    'д' => arena.push('d'),
                    'ђ' | 'đ' => arena.push_str("dj"),
                    'е' => arena.push('e'),
                    'ж' | 'з' | 'ž' => arena.push('z'),
                    'и' => arena.push('i'),
                    'ј' => arena.push('j'),
                    'к' => arena.push('k'),
                    'л' => arena.push('l'),
                    'љ' => arena.push_str("lj"),
                    'м' => arena.push('m'),
                    'н' => arena.push('n'),
                    'њ' => arena.push_str("nj"),
                    'о' => arena.push('o'),
                    'п' => arena.push('p'),
                    'р' => arena.push('r'),
                    'с' => arena.push('s'),
                    'т' => arena.push('t'),
                    'ћ' | 'ц' | 'ч' | 'č' | 'ć' => arena.push('c'),
                    'у' => arena.push('u'),
                    'ф' => arena.push('f'),
                    'х' => arena.push('h'),
                    'џ' => arena.push_str("dz"),
                    'ш' | 'š' => arena.push('s'),
                    other => arena.push(other),
                }
            }
        });
    }
}

// ---------------------------------------------------------------------------------------------
// buffer based stemmers (`arabic_stem`, `czech_stem`, ...)
// ---------------------------------------------------------------------------------------------

/// Stem filter around a character buffer stemmer; tokens marked as keyword pass unchanged.
#[derive(Clone, Copy)]
pub struct BufferStemFilter {
    stem: fn(&mut [char], usize) -> usize,
}

impl BufferStemFilter {
    /// Wraps `stem`, which returns the new length of the buffer.
    #[must_use]
    pub const fn new(stem: fn(&mut [char], usize) -> usize) -> Self {
        Self { stem }
    }
}

impl std::fmt::Debug for BufferStemFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BufferStemFilter")
    }
}

impl TokenFilter for BufferStemFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        self.apply_with_keyword(token, false, out);
    }

    fn apply_with_keyword(
        &self,
        token: TokenRef<'_>,
        is_keyword: bool,
        out: &mut TokenEmitter<'_>,
    ) {
        if is_keyword {
            out.emit_with_keyword(token, true);
            return;
        }
        let mut buf: Vec<char> = token.text.chars().collect();
        let len = buf.len();
        let new_len = (self.stem)(&mut buf, len).min(buf.len());
        let text: String = buf[..new_len].iter().collect();
        out.emit_with_text_and_keyword(token, &text, false);
    }
}

// ---------------------------------------------------------------------------------------------
// common_grams
// ---------------------------------------------------------------------------------------------

/// `common_grams`: adds bigrams around the common words (`a b` gives `a_b`).
#[derive(Debug, Clone)]
pub struct CommonGramsFilter {
    common: HashSet<String>,
    ignore_case: bool,
    query_mode: bool,
}

impl CommonGramsFilter {
    /// Creates the filter for the given common words.
    #[must_use]
    pub fn new(words: &[String], ignore_case: bool) -> Self {
        let key = |w: &str| {
            if ignore_case {
                w.to_lowercase()
            } else {
                w.to_owned()
            }
        };
        Self {
            common: words.iter().map(|w| key(w)).collect(),
            ignore_case,
            query_mode: false,
        }
    }

    /// Switches to `query_mode`, which keeps the grams and only the unigrams outside of them.
    #[must_use]
    pub const fn with_query_mode(mut self, query_mode: bool) -> Self {
        self.query_mode = query_mode;
        self
    }

    fn is_common(&self, text: &str) -> bool {
        if self.ignore_case {
            self.common.contains(&text.to_lowercase())
        } else {
            self.common.contains(text)
        }
    }
}

impl TokenFilter for CommonGramsFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
    }

    fn is_stream_filter(&self) -> bool {
        true
    }

    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        dst.clear();
        if self.query_mode {
            let mut all = TokenBuffer::with_capacity(0, 0);
            self.emit_grams(src, &mut all);
            query_pass(&all, dst);
        } else {
            self.emit_grams(src, dst);
        }
    }
}

impl CommonGramsFilter {
    fn emit_grams(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        let mut previous: Option<(String, u32, bool)> = None;
        for (tok, keyword) in src.iter_tokens_with_keyword() {
            let common = self.is_common(tok.text);
            if let Some((text, start, last_common)) = previous.take()
                && (last_common || common)
            {
                let gram = format!("{text}_{}", tok.text);
                dst.push_token(&gram, start, tok.end_utf16, 0, 2, TokenKind::Gram);
            }
            // The gram is emitted before the unigram it ends with, as the Lucene filter does.
            dst.push_token_ref_with_keyword(tok, keyword);
            previous = Some((tok.text.to_owned(), tok.start_utf16, common));
        }
    }
}

/// `CommonGramsQueryFilter`: a token followed by a gram is dropped and a gram moves to its own
/// position.
fn query_pass(all: &TokenBuffer, dst: &mut TokenBuffer) {
    let mut previous: Option<(TokenRef<'_>, bool)> = None;
    let push = |dst: &mut TokenBuffer, tok: TokenRef<'_>, keyword: bool| {
        if tok.kind == TokenKind::Gram {
            dst.push_token_with_keyword(
                tok.text,
                tok.start_utf16,
                tok.end_utf16,
                1,
                1,
                tok.kind,
                keyword,
            );
        } else {
            dst.push_token_ref_with_keyword(tok, keyword);
        }
    };
    for (tok, keyword) in all.iter_tokens_with_keyword() {
        if let Some((prev, prev_kw)) = previous
            && tok.kind != TokenKind::Gram
        {
            push(dst, prev, prev_kw);
        }
        previous = Some((tok, keyword));
    }
    if let Some((tok, keyword)) = previous
        && tok.kind != TokenKind::Gram
    {
        push(dst, tok, keyword);
    }
}

// ---------------------------------------------------------------------------------------------
// dictionary decompounder
// ---------------------------------------------------------------------------------------------

/// `dictionary_decompounder`: emits the dictionary subwords of long tokens at the same position.
#[derive(Debug, Clone)]
pub struct DictionaryDecompounderFilter {
    dictionary: HashSet<Vec<char>>,
    min_word: usize,
    min_sub: usize,
    max_sub: usize,
    only_longest: bool,
    ignore_case: bool,
}

impl DictionaryDecompounderFilter {
    /// Creates the filter over a word list.
    #[must_use]
    pub fn new(
        words: &[String],
        min_word: usize,
        min_sub: usize,
        max_sub: usize,
        only_longest: bool,
        ignore_case: bool,
    ) -> Self {
        Self {
            ignore_case,
            dictionary: words
                .iter()
                .map(|w| {
                    if ignore_case {
                        w.to_lowercase().chars().collect()
                    } else {
                        w.chars().collect()
                    }
                })
                .collect(),
            min_word,
            min_sub,
            max_sub,
            only_longest,
        }
    }
}

impl TokenFilter for DictionaryDecompounderFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
        let chars: Vec<char> = token.text.chars().collect();
        let len = chars.len();
        if len < self.min_word {
            return;
        }
        let mut i = 0;
        while i + self.min_sub <= len {
            let mut longest: Option<usize> = None;
            for j in self.min_sub..=self.max_sub {
                if i + j > len {
                    break;
                }
                let part: Vec<char> = if self.ignore_case {
                    chars[i..i + j]
                        .iter()
                        .flat_map(|c| c.to_lowercase())
                        .collect()
                } else {
                    chars[i..i + j].to_vec()
                };
                if self.dictionary.contains(&part) {
                    if self.only_longest {
                        if longest.is_none_or(|l| l < j) {
                            longest = Some(j);
                        }
                    } else {
                        let text: String = chars[i..i + j].iter().collect();
                        out.emit_custom(
                            &text,
                            token.start_utf16,
                            token.end_utf16,
                            0,
                            token.pos_len,
                            TokenKind::Subword,
                            false,
                        );
                    }
                }
            }
            if let Some(j) = longest {
                let text: String = chars[i..i + j].iter().collect();
                out.emit_custom(
                    &text,
                    token.start_utf16,
                    token.end_utf16,
                    0,
                    token.pos_len,
                    TokenKind::Subword,
                    false,
                );
            }
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// min_hash
// ---------------------------------------------------------------------------------------------

fn murmur3_x64_128(data: &[u8], seed: u32) -> (u64, u64) {
    const C1: u64 = 0x87c3_7b91_1142_53d5;
    const C2: u64 = 0x4cf5_ad43_2745_937f;
    let mut h1 = u64::from(seed);
    let mut h2 = u64::from(seed);
    let fmix = |mut k: u64| {
        k ^= k >> 33;
        k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
        k ^= k >> 33;
        k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        k ^ (k >> 33)
    };
    let (blocks, tail) = data.as_chunks::<16>();
    for block in blocks {
        let mut k1 = u64::from_le_bytes(block[..8].try_into().unwrap_or([0; 8]));
        let mut k2 = u64::from_le_bytes(block[8..].try_into().unwrap_or([0; 8]));
        k1 = k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
        h1 ^= k1;
        h1 = h1
            .rotate_left(27)
            .wrapping_add(h2)
            .wrapping_mul(5)
            .wrapping_add(0x52dc_e729);
        k2 = k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
        h2 ^= k2;
        h2 = h2
            .rotate_left(31)
            .wrapping_add(h1)
            .wrapping_mul(5)
            .wrapping_add(0x3849_5ab5);
    }
    let mut k1 = 0u64;
    let mut k2 = 0u64;
    for (i, byte) in tail.iter().enumerate() {
        if i < 8 {
            k1 |= u64::from(*byte) << (8 * i);
        } else {
            k2 |= u64::from(*byte) << (8 * (i - 8));
        }
    }
    if tail.len() > 8 {
        k2 = k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
        h2 ^= k2;
    }
    if !tail.is_empty() {
        k1 = k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
        h1 ^= k1;
    }
    let len = data.len() as u64;
    h1 ^= len;
    h2 ^= len;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    h1 = fmix(h1);
    h2 = fmix(h2);
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    (h1, h2)
}

/// `min_hash`: emits the minimum hash of the token set per bucket.
#[derive(Debug, Clone, Copy)]
pub struct MinHashFilter {
    hash_count: usize,
    bucket_count: usize,
    hash_set_size: usize,
    with_rotation: bool,
}

impl MinHashFilter {
    /// Validates and creates the filter.
    pub fn new(
        hash_count: usize,
        bucket_count: usize,
        hash_set_size: usize,
        with_rotation: bool,
    ) -> QuorixResult<Self> {
        for (name, value) in [
            ("hashCount", hash_count),
            ("bucketCount", bucket_count),
            ("hashSetSize", hash_set_size),
        ] {
            if value == 0 || value > 1 << 20 {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("{name} must be greater than zero"),
                });
            }
        }
        if hash_count.saturating_mul(bucket_count) > 1 << 22 {
            return Err(QuorixError::IllegalArgument {
                reason: "hashCount times bucketCount is too large".to_owned(),
            });
        }
        Ok(Self {
            hash_count,
            bucket_count,
            hash_set_size,
            with_rotation,
        })
    }
}

impl TokenFilter for MinHashFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
    }

    fn is_stream_filter(&self) -> bool {
        true
    }

    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        dst.clear();
        // Pair ordering is by the unsigned (second, first) halves.
        type Pair = (u64, u64);
        let mut sets: Vec<Vec<BTreeSet<Pair>>> =
            vec![vec![BTreeSet::new(); self.bucket_count]; self.hash_count];
        let mut bucket_size = (1u64 << 32) / self.bucket_count as u64;
        if !(1u64 << 32).is_multiple_of(self.bucket_count as u64) {
            bucket_size += 1;
        }
        let mut found = false;
        let mut end_offset = 0u32;
        for tok in src.iter_tokens() {
            found = true;
            let bytes: Vec<u8> = tok.text.encode_utf16().flat_map(u16::to_le_bytes).collect();
            let (h1, h2) = murmur3_x64_128(&bytes, 0);
            for (i, buckets) in sets.iter_mut().enumerate() {
                let (i1, i2) = murmur3_x64_128(&(i as u32).to_be_bytes(), 0);
                let val1 = h1.wrapping_mul(37).wrapping_add(i1);
                let val2 = h2.wrapping_mul(37).wrapping_add(i2);
                let bucket = usize::try_from((val2 >> 32) / bucket_size)
                    .unwrap_or(0)
                    .min(self.bucket_count - 1);
                let set = &mut buckets[bucket];
                let key = (val2, val1);
                if set.len() >= self.hash_set_size {
                    if set.last().is_some_and(|last| key >= *last) {
                        continue;
                    }
                    set.pop_last();
                }
                set.insert(key);
            }
            end_offset = tok.end_utf16;
        }
        if !found {
            return;
        }
        if self.with_rotation && self.hash_set_size == 1 {
            for buckets in &mut sets {
                for b in 0..self.bucket_count {
                    if buckets[b].is_empty() {
                        for offset in 1..self.bucket_count {
                            if let Some(first) =
                                buckets[(b + offset) % self.bucket_count].first().copied()
                            {
                                buckets[b].insert(first);
                                break;
                            }
                        }
                    }
                }
            }
        }
        let mut pos_inc = 1u32;
        for (hash_pos, buckets) in sets.iter().enumerate() {
            for set in buckets {
                for &(val2, val1) in set {
                    let mut text = String::new();
                    let mut push = |unit: u16| {
                        text.push(char::from_u32(u32::from(unit)).unwrap_or('\u{FFFD}'))
                    };
                    if self.hash_count > 1 {
                        push((hash_pos >> 16) as u16);
                        push(hash_pos as u16);
                    }
                    for shift in [48, 32, 16, 0] {
                        push((val2 >> shift) as u16);
                    }
                    let low_shifts: &[u32] = if self.hash_count == 1 {
                        &[48, 32, 16, 0]
                    } else {
                        &[48, 32]
                    };
                    for &shift in low_shifts {
                        push((val1 >> shift) as u16);
                    }
                    dst.push_token(&text, 0, end_offset, pos_inc, 1, TokenKind::MinHash);
                    pos_inc = 0;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// delimited payload / term frequency
// ---------------------------------------------------------------------------------------------

/// `delimited_payload`: strips `delimiter payload` from the token; the payload is not indexed.
#[derive(Debug, Clone, Copy)]
pub struct DelimitedPayloadFilter {
    delimiter: char,
}

impl DelimitedPayloadFilter {
    /// Creates the filter splitting at `delimiter`.
    #[must_use]
    pub const fn new(delimiter: char) -> Self {
        Self { delimiter }
    }
}

impl TokenFilter for DelimitedPayloadFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        match token.text.find(self.delimiter) {
            Some(idx) => out.emit_with_text(token, &token.text[..idx]),
            None => out.emit(token),
        }
    }
}

/// `delimited_term_freq`: reads the term frequency after the delimiter.
#[derive(Debug, Clone, Copy)]
pub struct DelimitedTermFreqFilter {
    delimiter: char,
}

impl DelimitedTermFreqFilter {
    /// Creates the filter splitting at `delimiter`.
    #[must_use]
    pub const fn new(delimiter: char) -> Self {
        Self { delimiter }
    }
}

impl TokenFilter for DelimitedTermFreqFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        match token.text.rfind(self.delimiter) {
            Some(idx) => {
                let freq = token.text[idx + self.delimiter.len_utf8()..]
                    .parse::<u32>()
                    .unwrap_or(1);
                out.emit_with_text(token, &token.text[..idx]);
                out.set_last_term_freq(freq.max(1));
            }
            None => out.emit(token),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// condition / multiplexer
// ---------------------------------------------------------------------------------------------

/// Runs `chain` over a buffer, one filter after the other.
fn run_chain(chain: &[BoxedFilter], src: &TokenBuffer) -> TokenBuffer {
    let mut current = TokenBuffer::new();
    for (tok, kw) in src.iter_tokens_with_keyword() {
        current.push_token_ref_with_keyword(tok, kw);
    }
    for filter in chain {
        let mut next = TokenBuffer::new();
        let mut pending = 0u32;
        run_filter_stage(filter.as_ref(), &mut pending, &current, &mut next);
        current = next;
    }
    current
}

/// `condition`: applies a filter chain only to the tokens for which the script is true.
pub struct ConditionFilter {
    expr: ScriptExpr,
    chain: Vec<BoxedFilter>,
}

impl ConditionFilter {
    /// Creates the conditional wrapper.
    #[must_use]
    pub fn new(expr: ScriptExpr, chain: Vec<BoxedFilter>) -> Self {
        Self { expr, chain }
    }
}

impl TokenFilter for ConditionFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
    }

    fn is_stream_filter(&self) -> bool {
        true
    }

    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        dst.clear();
        let matched = evaluate_predicate(&self.expr, src);
        let tokens: Vec<_> = src.iter_tokens_with_keyword().collect();
        let mut run = TokenBuffer::new();
        let flush = |run: &mut TokenBuffer, dst: &mut TokenBuffer| {
            if !run.is_empty() {
                let changed = run_chain(&self.chain, run);
                for (tok, kw) in changed.iter_tokens_with_keyword() {
                    dst.push_token_ref_with_keyword(tok, kw);
                }
                run.clear();
            }
        };
        for ((tok, kw), hit) in tokens.into_iter().zip(matched) {
            if hit {
                run.push_token_ref_with_keyword(tok, kw);
            } else {
                flush(&mut run, dst);
                dst.push_token_ref_with_keyword(tok, kw);
            }
        }
        flush(&mut run, dst);
    }
}

/// `multiplexer`: emits the token once per filter chain at the same position.
pub struct MultiplexerFilter {
    chains: Vec<Vec<BoxedFilter>>,
    preserve_original: bool,
}

impl MultiplexerFilter {
    /// Creates the multiplexer over the given chains.
    #[must_use]
    pub fn new(chains: Vec<Vec<BoxedFilter>>, preserve_original: bool) -> Self {
        Self {
            chains,
            preserve_original,
        }
    }
}

impl TokenFilter for MultiplexerFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
    }

    fn is_stream_filter(&self) -> bool {
        true
    }

    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        dst.clear();
        for (tok, kw) in src.iter_tokens_with_keyword() {
            let mut variants: Vec<TokenBuffer> = Vec::new();
            if self.preserve_original {
                let mut one = TokenBuffer::new();
                one.push_token_ref_with_keyword(tok, kw);
                variants.push(one);
            }
            for chain in &self.chains {
                let mut one = TokenBuffer::new();
                one.push_token_ref_with_keyword(tok, kw);
                variants.push(run_chain(chain, &one));
            }
            let mut seen: HashSet<String> = HashSet::new();
            let mut first = true;
            for variant in &variants {
                let mut variant_first = true;
                for (v, vkw) in variant.iter_tokens_with_keyword() {
                    if variant_first && !seen.insert(v.text.to_owned()) {
                        break;
                    }
                    let mut v = v;
                    if variant_first {
                        v.pos_inc = if first { tok.pos_inc } else { 0 };
                    }
                    variant_first = false;
                    first = false;
                    dst.push_token_ref_with_keyword(v, vkw);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// string based stemmers and payload markers
// ---------------------------------------------------------------------------------------------

/// Stem filter around a `str` stemmer returning `None` for terms that stay unchanged.
#[derive(Clone, Copy)]
pub struct StrStemFilter {
    stem: fn(&str) -> Option<String>,
}

impl StrStemFilter {
    /// Wraps `stem`.
    #[must_use]
    pub const fn new(stem: fn(&str) -> Option<String>) -> Self {
        Self { stem }
    }
}

impl std::fmt::Debug for StrStemFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StrStemFilter")
    }
}

impl TokenFilter for StrStemFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        self.apply_with_keyword(token, false, out);
    }

    fn apply_with_keyword(
        &self,
        token: TokenRef<'_>,
        is_keyword: bool,
        out: &mut TokenEmitter<'_>,
    ) {
        match (!is_keyword).then(|| (self.stem)(token.text)).flatten() {
            Some(stem) if stem != token.text => out.emit_with_text_and_keyword(token, &stem, false),
            _ => out.emit_with_keyword(token, is_keyword),
        }
    }
}

/// `type_as_payload`: the tokens pass unchanged; term vectors read the type as payload from the
/// analyzer chain.
#[derive(Debug, Default, Clone, Copy)]
pub struct TypeAsPayloadFilter;

impl TokenFilter for TypeAsPayloadFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
    }
}
