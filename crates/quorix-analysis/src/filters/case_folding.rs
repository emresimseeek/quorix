//! ICU4X-backed case mapping and case folding token filters matching OpenSearch 3.10.1 / Lucene 10.
//!
//! # Root `lowercase` vs. Full Unicode `SpecialCasing.txt`
//!
//! OpenSearch 3.10.1's default `lowercase` filter wraps Lucene's `LowerCaseFilter`, which applies
//! 1:1 Unicode simple lowercasing (`Character.toLowerCase(codePoint)`):
//! - `U+0130` (`'İ'`) maps to single code point `'i'` (`U+0069`) with no combining dot `U+0307`.
//! - `U+0049` (`'I'`) maps to `'i'`.
//! - `"I\u{0307}"` maps to `"i\u{0307}"` (the combining dot above is retained).
//! - Greek `'Σ'` (`U+03A3`) maps to `'σ'` (`U+03C3`), without contextual final-sigma `'ς'`.
//!
//! By contrast, full Unicode `SpecialCasing.txt` lowercasing
//! (`CaseMapper::lowercase(src, &langid!("und"))`) expands `'İ'` to `"i\u{0307}"` and converts
//! word-final `'Σ'` to `'ς'`. [`IcuLowercaseFilter`] with [`CaseLanguage::Root`] therefore uses
//! `CaseMapper::simple_lowercase` to match OpenSearch 3.10.1's default `lowercase` filter, while
//! [`CaseLanguage::Turkish`] uses full ICU4X `CaseMapper::lowercase` with `langid!("tr")`
//! (`'I'` -> `'ı'`, `'İ'` -> `'i'`, `"I\u{0307}"` -> `'i'`), and [`UnicodeCaseFoldFilter`]
//! exposes full Unicode `CaseMapper::fold` / `CaseMapper::fold_turkic` case folding.

use std::fmt;
use std::str::FromStr;

use icu_casemap::{CaseMapper, CaseMapperBorrowed};
use icu_locale_core::{LanguageIdentifier, langid};
use quorix_common::{QuorixError, QuorixResult};
use writeable::Writeable;

use crate::pipeline::{TokenEmitter, TokenFilter};
use crate::token::TokenRef;

const CASE_MAPPER: CaseMapperBorrowed<'static> = CaseMapper::new();
const LANG_TURKISH: LanguageIdentifier = langid!("tr");

/// Language mode supported by [`IcuLowercaseFilter`] matching OpenSearch 3.10.1 `lowercase`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CaseLanguage {
    /// Default OpenSearch/Lucene `LowerCaseFilter` (1:1 Unicode simple lowercase).
    #[default]
    Root,
    /// Turkish/Azeri locale rules via ICU4X (`'I'` -> `'ı'`, `'İ'` -> `'i'`, `"I\u{0307}"` -> `'i'`).
    Turkish,
    /// Lucene 10 `GreekLowerCaseFilter` (diacritic stripping + final sigma `'ς'` -> `'σ'`).
    Greek,
    /// Lucene 10 `IrishLowerCaseFilter` (`t-`/`n-` prothesis/eclipsis hyphen insertion).
    Irish,
}

impl CaseLanguage {
    /// Parses an OpenSearch `lowercase` filter `language` parameter (`"turkish"`, `"greek"`, or
    /// `"irish"`, case-insensitive).
    pub fn parse_opensearch_language(s: &str) -> QuorixResult<Self> {
        if s.eq_ignore_ascii_case("turkish") {
            Ok(Self::Turkish)
        } else if s.eq_ignore_ascii_case("greek") {
            Ok(Self::Greek)
        } else if s.eq_ignore_ascii_case("irish") {
            Ok(Self::Irish)
        } else {
            Err(QuorixError::IllegalArgument {
                reason: format!("language [{s}] not support for lower case"),
            })
        }
    }

    /// Returns the canonical lowercase identifier for this language mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Root => "root",
            Self::Turkish => "turkish",
            Self::Greek => "greek",
            Self::Irish => "irish",
        }
    }
}

impl fmt::Display for CaseLanguage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for CaseLanguage {
    type Err = QuorixError;

    fn from_str(s: &str) -> QuorixResult<Self> {
        if s.eq_ignore_ascii_case("root") {
            Ok(Self::Root)
        } else {
            Self::parse_opensearch_language(s)
        }
    }
}

/// ICU4X-backed lowercase token filter matching OpenSearch 3.10.1 / Lucene 10 semantics.
///
/// For [`CaseLanguage::Root`], pure ASCII tokens hit a zero-allocation fast path and non-ASCII
/// tokens use `CaseMapper::simple_lowercase` so `'İ'` maps to `'i'` (no stray `U+0307`) and `'Σ'`
/// maps to `'σ'`, matching Lucene 10's `LowerCaseFilter`.
///
/// For [`CaseLanguage::Turkish`], full ICU4X `CaseMapper::lowercase(..., &langid!("tr"))` runs
/// directly into the reusable scratch arena so `'I'` -> `'ı'`, `'İ'` -> `'i'`, and `"I\u{0307}"`
/// (including intervening non-above combining marks) collapses to `'i'`.
///
/// For [`CaseLanguage::Greek`] and [`CaseLanguage::Irish`], exact Lucene 10
/// `GreekLowerCaseFilter` and `IrishLowerCaseFilter` rules are applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IcuLowercaseFilter {
    language: CaseLanguage,
}

impl IcuLowercaseFilter {
    /// Creates a lowercase filter configured for `language`.
    #[must_use]
    pub const fn new(language: CaseLanguage) -> Self {
        Self { language }
    }

    /// Creates a root lowercase filter matching Lucene 10 `LowerCaseFilter`.
    #[must_use]
    pub const fn root() -> Self {
        Self::new(CaseLanguage::Root)
    }

    /// Creates a Turkish lowercase filter backed by ICU4X `langid!("tr")`.
    #[must_use]
    pub const fn turkish() -> Self {
        Self::new(CaseLanguage::Turkish)
    }

    /// Creates a Greek lowercase filter matching Lucene 10 `GreekLowerCaseFilter`.
    #[must_use]
    pub const fn greek() -> Self {
        Self::new(CaseLanguage::Greek)
    }

    /// Creates an Irish lowercase filter matching Lucene 10 `IrishLowerCaseFilter`.
    #[must_use]
    pub const fn irish() -> Self {
        Self::new(CaseLanguage::Irish)
    }

    /// Returns the configured [`CaseLanguage`].
    #[must_use]
    pub const fn language(&self) -> CaseLanguage {
        self.language
    }
}

impl TokenFilter for IcuLowercaseFilter {
    fn is_multi_term_aware(&self) -> bool {
        true
    }

    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        match self.language {
            CaseLanguage::Root => {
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
                        arena.push(CASE_MAPPER.simple_lowercase(ch));
                    }
                });
            }
            CaseLanguage::Turkish => {
                if token.text.is_ascii() && !token.text.bytes().any(|b| b.is_ascii_uppercase()) {
                    out.emit(token);
                    return;
                }
                out.emit_mapped_text(token, |arena| {
                    let _ = CASE_MAPPER
                        .lowercase(token.text, &LANG_TURKISH)
                        .write_to(arena);
                });
            }
            CaseLanguage::Greek => {
                if token.text.is_ascii() && !token.text.bytes().any(|b| b.is_ascii_uppercase()) {
                    out.emit(token);
                    return;
                }
                out.emit_mapped_text(token, |arena| {
                    for ch in token.text.chars() {
                        arena.push(greek_lowercase_char(ch));
                    }
                });
            }
            CaseLanguage::Irish => {
                if token.text.is_ascii() && !token.text.bytes().any(|b| b.is_ascii_uppercase()) {
                    out.emit(token);
                    return;
                }
                out.emit_mapped_text(token, |arena| {
                    let mut chars = token.text.chars();
                    let Some(first) = chars.next() else {
                        return;
                    };
                    if let Some(second) = chars.next() {
                        if matches!(first, 'n' | 't') && is_irish_upper_vowel(second) {
                            arena.push(first);
                            arena.push('-');
                            arena.push(CASE_MAPPER.simple_lowercase(second));
                        } else {
                            arena.push(CASE_MAPPER.simple_lowercase(first));
                            arena.push(CASE_MAPPER.simple_lowercase(second));
                        }
                        for ch in chars {
                            arena.push(CASE_MAPPER.simple_lowercase(ch));
                        }
                    } else {
                        arena.push(CASE_MAPPER.simple_lowercase(first));
                    }
                });
            }
        }
    }

    fn is_root_lowercase(&self) -> bool {
        self.language == CaseLanguage::Root
    }

    fn lowercase_root_tail_into(&self, tail: &str, out: &mut String) {
        if tail.is_ascii() {
            let start = out.len();
            out.push_str(tail);
            out[start..].make_ascii_lowercase();
            return;
        }
        for ch in tail.chars() {
            out.push(CASE_MAPPER.simple_lowercase(ch));
        }
    }
}

#[inline]
fn greek_lowercase_char(ch: char) -> char {
    match ch {
        // Final sigma (ς) -> medial sigma (σ).
        '\u{03C2}' => '\u{03C3}',
        // Accented alpha -> α.
        '\u{0386}' | '\u{03AC}' => '\u{03B1}',
        // Accented epsilon -> ε.
        '\u{0388}' | '\u{03AD}' => '\u{03B5}',
        // Accented eta -> η.
        '\u{0389}' | '\u{03AE}' => '\u{03B7}',
        // Accented/dialytika iota -> ι.
        '\u{038A}' | '\u{03AA}' | '\u{03AF}' | '\u{03CA}' | '\u{0390}' => '\u{03B9}',
        // Accented/dialytika upsilon -> υ.
        '\u{038E}' | '\u{03AB}' | '\u{03CD}' | '\u{03CB}' | '\u{03B0}' => '\u{03C5}',
        // Accented omicron -> ο.
        '\u{038C}' | '\u{03CC}' => '\u{03BF}',
        // Accented omega -> ω.
        '\u{038F}' | '\u{03CE}' => '\u{03C9}',
        // Reserved code point retained for Lucene GreekLowerCaseFilter backwards compatibility.
        '\u{03A2}' => '\u{03C2}',
        other => CASE_MAPPER.simple_lowercase(other),
    }
}

#[inline]
const fn is_irish_upper_vowel(ch: char) -> bool {
    matches!(
        ch,
        'A' | 'E'
            | 'I'
            | 'O'
            | 'U'
            | '\u{00C1}'
            | '\u{00C9}'
            | '\u{00CD}'
            | '\u{00D3}'
            | '\u{00DA}'
    )
}

/// Full Unicode case-folding token filter powered by ICU4X `CaseMapper::fold` / `fold_turkic`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UnicodeCaseFoldFilter {
    turkic: bool,
}

impl UnicodeCaseFoldFilter {
    /// Creates a standard (non-Turkic) Unicode case-folding filter.
    #[must_use]
    pub const fn new() -> Self {
        Self { turkic: false }
    }

    /// Creates a Turkic (T) Unicode case-folding filter mapping `'I'` -> `'ı'` and `'İ'` -> `'i'`.
    #[must_use]
    pub const fn turkic() -> Self {
        Self { turkic: true }
    }

    /// Returns `true` when Turkic dotted/dotless `I` mappings are enabled.
    #[must_use]
    pub const fn is_turkic(&self) -> bool {
        self.turkic
    }
}

impl TokenFilter for UnicodeCaseFoldFilter {
    fn is_multi_term_aware(&self) -> bool {
        true
    }

    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if !self.turkic && token.text.is_ascii() {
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
        if self.turkic
            && token.text.is_ascii()
            && !token.text.bytes().any(|b| b.is_ascii_uppercase())
        {
            out.emit(token);
            return;
        }

        out.emit_mapped_text(token, |arena| {
            if self.turkic {
                let _ = CASE_MAPPER.fold_turkic(token.text).write_to(arena);
            } else {
                let _ = CASE_MAPPER.fold(token.text).write_to(arena);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::TokenBuffer;
    use crate::token::TokenKind;

    fn assert_send_sync<T: Send + Sync>() {}

    fn apply_one(filter: &dyn TokenFilter, input: &str) -> String {
        let mut buf = TokenBuffer::new();
        let mut emitter = TokenEmitter::new(&mut buf);
        filter.apply(
            TokenRef {
                text: input,
                start_utf16: 0,
                end_utf16: u32::try_from(input.encode_utf16().count()).unwrap_or(u32::MAX),
                pos_inc: 1,
                pos_len: 1,
                kind: TokenKind::Word,
            },
            &mut emitter,
        );
        buf.iter_tokens()
            .next()
            .expect("filter emits one token")
            .text
            .to_owned()
    }

    #[test]
    fn case_filters_are_send_sync() {
        assert_send_sync::<CaseLanguage>();
        assert_send_sync::<IcuLowercaseFilter>();
        assert_send_sync::<UnicodeCaseFoldFilter>();
    }

    #[test]
    fn simple_lowercase_matches_lucene_root_semantics() {
        assert_eq!(CASE_MAPPER.simple_lowercase('İ'), 'i');
        assert_eq!(CASE_MAPPER.simple_lowercase('Σ'), 'σ');
        assert_eq!(CASE_MAPPER.simple_lowercase('I'), 'i');
    }

    #[test]
    fn case_language_parsing_and_display() {
        assert_eq!(CaseLanguage::default(), CaseLanguage::Root);
        assert_eq!("root".parse::<CaseLanguage>().unwrap(), CaseLanguage::Root);
        assert_eq!(
            "TURKISH".parse::<CaseLanguage>().unwrap(),
            CaseLanguage::Turkish
        );
        assert_eq!(
            "Greek".parse::<CaseLanguage>().unwrap(),
            CaseLanguage::Greek
        );
        assert_eq!(
            "iRiSh".parse::<CaseLanguage>().unwrap(),
            CaseLanguage::Irish
        );
        assert_eq!(CaseLanguage::Root.to_string(), "root");
        assert_eq!(CaseLanguage::Turkish.to_string(), "turkish");
        assert_eq!(CaseLanguage::Greek.to_string(), "greek");
        assert_eq!(CaseLanguage::Irish.to_string(), "irish");

        let err = CaseLanguage::parse_opensearch_language("root").unwrap_err();
        assert_eq!(err.error_type(), "illegal_argument_exception");
        let err = "klingon".parse::<CaseLanguage>().unwrap_err();
        assert_eq!(err.error_type(), "illegal_argument_exception");
    }

    #[test]
    fn turkish_and_root_lowercase_exact_rules() {
        let tr = IcuLowercaseFilter::turkish();
        let root = IcuLowercaseFilter::root();

        let cases = [
            ("İSTANBUL", "istanbul", "istanbul"),
            ("IĞDIR", "ığdır", "iğdir"),
            ("I\u{0307}ZMİR", "izmir", "i\u{0307}zmir"),
            ("I\u{0327}\u{0307}", "i\u{0327}", "i\u{0327}\u{0307}"),
            ("ŞİŞLİ", "şişli", "şişli"),
            ("ÇİĞDEM", "çiğdem", "çiğdem"),
            ("ÖĞRETMEN", "öğretmen", "öğretmen"),
            ("ÜZÜM", "üzüm", "üzüm"),
            ("ı", "ı", "ı"),
            ("I", "ı", "i"),
            ("İ", "i", "i"),
            ("I\u{0307}", "i", "i\u{0307}"),
        ];

        for (input, expected_tr, expected_root) in cases {
            assert_eq!(apply_one(&tr, input), expected_tr, "turkish for {input:?}");
            assert_eq!(apply_one(&root, input), expected_root, "root for {input:?}");
        }
        assert_eq!(apply_one(&tr, "İ").chars().count(), 1);
        assert_eq!(apply_one(&tr, "I\u{0307}").chars().count(), 1);
        assert_eq!(apply_one(&root, "İ").chars().count(), 1);
        assert_eq!(apply_one(&root, "ascii_ok"), "ascii_ok");
        assert_eq!(apply_one(&root, "AbCdEf"), "abcdef");
    }

    #[test]
    fn greek_and_irish_lowercase_match_lucene_10() {
        let greek = IcuLowercaseFilter::greek();
        assert_eq!(apply_one(&greek, "Μάϊος"), "μαιοσ");
        assert_eq!(apply_one(&greek, "ΑΘΉΝΑ"), "αθηνα");
        assert_eq!(apply_one(&greek, "ΟΔΌΣ"), "οδοσ");
        assert_eq!(apply_one(&greek, "\u{03A2}"), "\u{03C2}");
        assert_eq!(apply_one(&greek, "ascii"), "ascii");

        let irish = IcuLowercaseFilter::irish();
        assert_eq!(apply_one(&irish, "nAthair"), "n-athair");
        assert_eq!(apply_one(&irish, "tÉire"), "t-éire");
        assert_eq!(apply_one(&irish, "tSráid"), "tsráid");
        assert_eq!(apply_one(&irish, "n"), "n");
        assert_eq!(apply_one(&irish, "ascii"), "ascii");
    }

    #[test]
    fn unicode_case_fold_standard_and_turkic() {
        let fold = UnicodeCaseFoldFilter::new();
        let fold_tr = UnicodeCaseFoldFilter::turkic();

        assert!(!fold.is_turkic());
        assert!(fold_tr.is_turkic());
        assert_eq!(apply_one(&fold, "Straße"), "strasse");
        assert_eq!(apply_one(&fold, "İstanbul"), "i\u{0307}stanbul");
        assert_eq!(apply_one(&fold, "Istanbul"), "istanbul");
        assert_eq!(apply_one(&fold_tr, "İstanbul"), "istanbul");
        assert_eq!(apply_one(&fold_tr, "Istanbul"), "ıstanbul");
        assert_eq!(apply_one(&fold, "HELLO"), "hello");
        assert_eq!(apply_one(&fold, "hello"), "hello");
        assert_eq!(apply_one(&fold_tr, "hello"), "hello");
    }
}
