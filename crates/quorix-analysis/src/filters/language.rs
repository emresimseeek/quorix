//! Language-specific normalization token filters, `zero_width_spaces` char filter, article
//! elision presets, Dutch stemmer override defaults, `fingerprint` stream filter, and safe
//! `stopwords_path` loading for OpenSearch 3.10.1 / Lucene 10 built-in language analyzers.

use std::collections::BTreeSet;
use std::path::{Component, Path};

use quorix_common::{QuorixError, QuorixResult};

use crate::pipeline::{CharFilter, TokenBuffer, TokenEmitter, TokenFilter};
use crate::token::{TokenKind, TokenRef};
use crate::utf16::OffsetCorrector;

/// Default separator for the `fingerprint` analyzer/filter (`" "`).
pub const DEFAULT_FINGERPRINT_SEPARATOR: &str = " ";

/// Default `max_output_size` for the `fingerprint` analyzer/filter (`255`).
pub const DEFAULT_FINGERPRINT_MAX_OUTPUT_SIZE: usize = 255;

/// Default Irish elision articles matching Lucene 10 `IrishAnalyzer`.
pub const IRISH_ARTICLES: &[&str] = &["d", "m", "b"];

/// Default Catalan elision articles matching Lucene 10 `CatalanAnalyzer`.
pub const CATALAN_ARTICLES: &[&str] = &["d", "l", "m", "n", "s", "t"];

/// Default Italian elision articles matching Lucene 10 `ItalianAnalyzer`.
pub const ITALIAN_ARTICLES: &[&str] = &[
    "c", "l", "all", "dall", "dell", "nell", "sull", "coll", "pell", "gl", "agl", "dagl", "degl",
    "negl", "sugl", "un", "m", "t", "s", "v", "d",
];

/// Default Dutch `stemmer_override` rules matching Lucene 10 `DutchAnalyzer`.
pub const DUTCH_STEMMER_OVERRIDES: &[&str] = &[
    "fiets => fiets",
    "bromfiets => bromfiets",
    "ei => eier",
    "kind => kinder",
];

/// Safely loads stopwords from a relative `stopwords_path` (one term per line, `#` comments
/// ignored). Rejects absolute paths, parent-directory traversal (`..`), and missing files with
/// [`QuorixError::IllegalArgument`].
pub fn load_stopwords_from_path(raw_path: &str) -> QuorixResult<Vec<String>> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "stopwords_path must not be empty".to_owned(),
        });
    }
    let path = Path::new(trimmed);
    if path.is_absolute()
        || path
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::Prefix(_)))
    {
        return Err(QuorixError::IllegalArgument {
            reason: format!("stopwords_path [{trimmed}] must be a safe relative path"),
        });
    }
    let content = std::fs::read_to_string(path).map_err(|err| QuorixError::IllegalArgument {
        reason: format!("failed to read stopwords_path [{trimmed}]: {err}"),
    })?;
    let mut words = Vec::new();
    for line in content.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        if !line.is_empty() {
            words.push(line.to_owned());
        }
    }
    Ok(words)
}

// ---------------------------------------------------------------------------
// 1. `zero_width_spaces` char filter (PersianAnalyzer)
// ---------------------------------------------------------------------------

/// Replaces Unicode Zero-Width Non-Joiner (`U+200C`) with ASCII space (`' '`), preserving UTF-16
/// offset parity (1:1 code-unit mapping). Matches Lucene 10 `PersianCharFilter`.
#[derive(Debug, Default, Clone, Copy)]
pub struct ZeroWidthSpacesCharFilter;

impl ZeroWidthSpacesCharFilter {
    /// Creates a new [`ZeroWidthSpacesCharFilter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl CharFilter for ZeroWidthSpacesCharFilter {
    fn apply(&self, input: &str, out: &mut String, _offsets: &mut OffsetCorrector) {
        if !input.contains('\u{200C}') {
            out.push_str(input);
            return;
        }
        out.reserve(input.len());
        for ch in input.chars() {
            if ch == '\u{200C}' {
                out.push(' ');
            } else {
                out.push(ch);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. `arabic_normalization` token filter
// ---------------------------------------------------------------------------

/// Normalizes Arabic orthography matching Lucene 10 `ArabicNormalizer`:
/// alef variants -> `ا`, teh marbuta `ة` -> `ه`, alef maksura `ى` -> `ي`, strips tatweel `ـ`
/// and Arabic diacritics (`U+064B..=U+0655`, `U+0670`).
#[derive(Debug, Default, Clone, Copy)]
pub struct ArabicNormalizationFilter;

impl ArabicNormalizationFilter {
    /// Creates a new [`ArabicNormalizationFilter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl TokenFilter for ArabicNormalizationFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if token.text.is_ascii() {
            out.emit(token);
            return;
        }
        let mut changed = false;
        let mut buf = String::with_capacity(token.text.len());
        for ch in token.text.chars() {
            match ch {
                '\u{0622}' | '\u{0623}' | '\u{0625}' => {
                    buf.push('\u{0627}'); // ALEF
                    changed = true;
                }
                '\u{0649}' => {
                    buf.push('\u{064A}'); // DOTLESS YEH -> YEH
                    changed = true;
                }
                '\u{0629}' => {
                    buf.push('\u{0647}'); // TEH MARBUTA -> HEH
                    changed = true;
                }
                '\u{0640}' | '\u{064B}'..='\u{0655}' | '\u{0670}' => {
                    changed = true;
                }
                other => buf.push(other),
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
// 3. `persian_normalization` token filter
// ---------------------------------------------------------------------------

/// Normalizes Persian characters matching Lucene 10 `PersianNormalizer`:
/// Farsi yeh variants (`ی`/`ى`/`ئ`) -> `ي`, keheh `ک` -> `ك`, heh variants -> `ه`, removes
/// zero-width non-joiner and hamza above.
#[derive(Debug, Default, Clone, Copy)]
pub struct PersianNormalizationFilter;

impl PersianNormalizationFilter {
    /// Creates a new [`PersianNormalizationFilter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl TokenFilter for PersianNormalizationFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if token.text.is_ascii() {
            out.emit(token);
            return;
        }
        let mut changed = false;
        let mut buf = String::with_capacity(token.text.len());
        for ch in token.text.chars() {
            match ch {
                '\u{06CC}' | '\u{0649}' | '\u{0626}' => {
                    buf.push('\u{064A}'); // YEH
                    changed = true;
                }
                '\u{06A9}' => {
                    buf.push('\u{0643}'); // KEHEH -> KAF
                    changed = true;
                }
                '\u{06C0}' | '\u{0629}' => {
                    buf.push('\u{0647}'); // HEH
                    changed = true;
                }
                '\u{0654}' | '\u{200C}' => {
                    changed = true;
                }
                other => buf.push(other),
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
// 4. `indic_normalization` token filter
// ---------------------------------------------------------------------------

/// Normalizes Indic Unicode sequences matching Lucene 10 `IndicNormalizer` (zero-width joiners,
/// nukta compositions, Devanagari candrabindu/visarga spacing).
#[derive(Debug, Default, Clone, Copy)]
pub struct IndicNormalizationFilter;

impl IndicNormalizationFilter {
    /// Creates a new [`IndicNormalizationFilter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl TokenFilter for IndicNormalizationFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if token.text.is_ascii() {
            out.emit(token);
            return;
        }
        let mut changed = false;
        let mut buf = String::with_capacity(token.text.len());
        for ch in token.text.chars() {
            match ch {
                '\u{200C}' | '\u{200D}' => changed = true,
                '\u{0958}' => {
                    buf.push('\u{0915}');
                    buf.push('\u{093C}');
                    changed = true;
                }
                '\u{0959}' => {
                    buf.push('\u{0916}');
                    buf.push('\u{093C}');
                    changed = true;
                }
                '\u{095A}' => {
                    buf.push('\u{0917}');
                    buf.push('\u{093C}');
                    changed = true;
                }
                '\u{095B}' => {
                    buf.push('\u{091C}');
                    buf.push('\u{093C}');
                    changed = true;
                }
                '\u{095C}' => {
                    buf.push('\u{0921}');
                    buf.push('\u{093C}');
                    changed = true;
                }
                '\u{095D}' => {
                    buf.push('\u{0922}');
                    buf.push('\u{093C}');
                    changed = true;
                }
                '\u{095E}' => {
                    buf.push('\u{092B}');
                    buf.push('\u{093C}');
                    changed = true;
                }
                '\u{095F}' => {
                    buf.push('\u{092F}');
                    buf.push('\u{093C}');
                    changed = true;
                }
                other => buf.push(other),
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
// 5. `hindi_normalization` token filter
// ---------------------------------------------------------------------------

/// Normalizes Hindi Devanagari orthography matching Lucene 10 `HindiNormalizer`:
/// candrabindu -> anusvara, removes nukta, collapses short/long vowels (`ी`->`ि`, `ू`->`ु`).
#[derive(Debug, Default, Clone, Copy)]
pub struct HindiNormalizationFilter;

impl HindiNormalizationFilter {
    /// Creates a new [`HindiNormalizationFilter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl TokenFilter for HindiNormalizationFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if token.text.is_ascii() {
            out.emit(token);
            return;
        }
        let mut changed = false;
        let mut buf = String::with_capacity(token.text.len());
        for ch in token.text.chars() {
            match ch {
                '\u{0901}' => {
                    buf.push('\u{0902}'); // candrabindu -> anusvara
                    changed = true;
                }
                '\u{093C}' => changed = true, // nukta
                '\u{0929}' => {
                    buf.push('\u{0928}');
                    changed = true;
                }
                '\u{0931}' => {
                    buf.push('\u{0930}');
                    changed = true;
                }
                '\u{0934}' => {
                    buf.push('\u{0933}');
                    changed = true;
                }
                '\u{0945}' | '\u{0946}' | '\u{0948}' => {
                    buf.push('\u{0947}');
                    changed = true;
                }
                '\u{0949}' | '\u{094A}' | '\u{094C}' => {
                    buf.push('\u{094B}');
                    changed = true;
                }
                '\u{090D}' | '\u{090E}' | '\u{0910}' => {
                    buf.push('\u{090F}');
                    changed = true;
                }
                '\u{0911}' | '\u{0912}' | '\u{0914}' => {
                    buf.push('\u{0913}');
                    changed = true;
                }
                '\u{0906}' => {
                    buf.push('\u{0905}');
                    changed = true;
                }
                '\u{0908}' => {
                    buf.push('\u{0907}');
                    changed = true;
                }
                '\u{090A}' => {
                    buf.push('\u{0909}');
                    changed = true;
                }
                '\u{0940}' => {
                    buf.push('\u{093F}');
                    changed = true;
                }
                '\u{0942}' => {
                    buf.push('\u{0941}');
                    changed = true;
                }
                other => buf.push(other),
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
// 6. `bengali_normalization` token filter
// ---------------------------------------------------------------------------

/// Normalizes Bengali orthography matching Lucene 10 `BengaliNormalizer`.
#[derive(Debug, Default, Clone, Copy)]
pub struct BengaliNormalizationFilter;

impl BengaliNormalizationFilter {
    /// Creates a new [`BengaliNormalizationFilter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl TokenFilter for BengaliNormalizationFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if token.text.is_ascii() {
            out.emit(token);
            return;
        }
        let mut changed = false;
        let mut buf = String::with_capacity(token.text.len());
        for ch in token.text.chars() {
            match ch {
                '\u{0981}' => {
                    buf.push('\u{0982}'); // candrabindu -> anusvara
                    changed = true;
                }
                '\u{09BC}' => changed = true, // nukta
                '\u{0986}' => {
                    buf.push('\u{0985}');
                    changed = true;
                }
                '\u{0988}' => {
                    buf.push('\u{0987}');
                    changed = true;
                }
                '\u{098A}' => {
                    buf.push('\u{0989}');
                    changed = true;
                }
                '\u{09C0}' => {
                    buf.push('\u{09BF}');
                    changed = true;
                }
                '\u{09C2}' => {
                    buf.push('\u{09C1}');
                    changed = true;
                }
                '\u{09DC}' => {
                    buf.push('\u{09A1}');
                    changed = true;
                }
                '\u{09DD}' => {
                    buf.push('\u{09A2}');
                    changed = true;
                }
                '\u{09DF}' => {
                    buf.push('\u{09AF}');
                    changed = true;
                }
                other => buf.push(other),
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
// 7. `sorani_normalization` token filter
// ---------------------------------------------------------------------------

/// Normalizes Sorani Kurdish characters matching Lucene 10 `SoraniNormalizer`.
#[derive(Debug, Default, Clone, Copy)]
pub struct SoraniNormalizationFilter;

impl SoraniNormalizationFilter {
    /// Creates a new [`SoraniNormalizationFilter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl TokenFilter for SoraniNormalizationFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if token.text.is_ascii() {
            out.emit(token);
            return;
        }
        let mut changed = false;
        let mut buf = String::with_capacity(token.text.len());
        for ch in token.text.chars() {
            match ch {
                '\u{064A}' | '\u{0649}' => {
                    buf.push('\u{06CC}'); // YEH -> FARSI YEH
                    changed = true;
                }
                '\u{0643}' => {
                    buf.push('\u{06A9}'); // KAF -> KEHEH
                    changed = true;
                }
                '\u{06C0}' | '\u{0647}' => {
                    buf.push('\u{06D5}'); // AE
                    changed = true;
                }
                '\u{0629}' => {
                    buf.push('\u{0647}');
                    changed = true;
                }
                '\u{0640}' | '\u{064B}'..='\u{0655}' | '\u{200C}' => {
                    changed = true;
                }
                other => buf.push(other),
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
// 8. `german_normalization` token filter
// ---------------------------------------------------------------------------

/// Normalizes German umlauts and `ß` matching Lucene 10 `GermanNormalizer`:
/// `ä`/`ae` -> `a`, `ö`/`oe` -> `o`, `ü`/`ue` -> `u`, `ß` -> `ss`.
#[derive(Debug, Default, Clone, Copy)]
pub struct GermanNormalizationFilter;

impl GermanNormalizationFilter {
    /// Creates a new [`GermanNormalizationFilter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl TokenFilter for GermanNormalizationFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let mut changed = false;
        let mut buf = String::with_capacity(token.text.len());
        let mut chars = token.text.chars().peekable();
        while let Some(ch) = chars.next() {
            match ch {
                'ä' | 'Ä' => {
                    buf.push('a');
                    changed = true;
                }
                'ö' | 'Ö' => {
                    buf.push('o');
                    changed = true;
                }
                'ü' | 'Ü' => {
                    buf.push('u');
                    changed = true;
                }
                'ß' => {
                    buf.push_str("ss");
                    changed = true;
                }
                'a' | 'o' | 'u' if chars.peek() == Some(&'e') => {
                    buf.push(ch);
                    chars.next();
                    changed = true;
                }
                other => buf.push(other),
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
// 9. `fingerprint` stream token filter
// ---------------------------------------------------------------------------

/// Stream token filter for OpenSearch's built-in `fingerprint` analyzer:
/// deduplicates and lexicographically sorts unique tokens, then joins them with `separator`
/// capped by `max_output_size` characters, emitting a single token at position 0.
#[derive(Debug, Clone)]
pub struct FingerprintFilter {
    separator: String,
    max_output_size: usize,
}

impl Default for FingerprintFilter {
    fn default() -> Self {
        Self::new(
            DEFAULT_FINGERPRINT_SEPARATOR,
            DEFAULT_FINGERPRINT_MAX_OUTPUT_SIZE,
        )
    }
}

impl FingerprintFilter {
    /// Creates a new [`FingerprintFilter`] with the given `separator` and `max_output_size`.
    #[must_use]
    pub fn new(separator: impl Into<String>, max_output_size: usize) -> Self {
        Self {
            separator: separator.into(),
            max_output_size,
        }
    }
}

impl TokenFilter for FingerprintFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        out.emit(token);
    }

    fn is_stream_filter(&self) -> bool {
        true
    }

    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        dst.clear();
        let mut unique = BTreeSet::new();
        let mut max_end_utf16 = 0u32;
        for tok in src.iter_tokens() {
            unique.insert(tok.text.to_owned());
            if tok.end_utf16 > max_end_utf16 {
                max_end_utf16 = tok.end_utf16;
            }
        }
        if unique.is_empty() {
            return;
        }
        let mut joined = String::new();
        let mut joined_chars = 0usize;
        let sep_chars = self.separator.chars().count();
        for (idx, term) in unique.iter().enumerate() {
            let term_chars = term.chars().count();
            let needed = if idx == 0 {
                term_chars
            } else {
                sep_chars + term_chars
            };
            if self.max_output_size > 0 && joined_chars + needed > self.max_output_size {
                if idx == 0 {
                    for ch in term.chars().take(self.max_output_size) {
                        joined.push(ch);
                    }
                }
                break;
            }
            if idx > 0 {
                joined.push_str(&self.separator);
            }
            joined.push_str(term);
            joined_chars += needed;
        }
        if joined.is_empty() {
            return;
        }
        dst.push_token_with_keyword(
            &joined,
            0,
            max_end_utf16,
            1,
            1,
            TokenKind::Fingerprint,
            false,
        );
    }
}
