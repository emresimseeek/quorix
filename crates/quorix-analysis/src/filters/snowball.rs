//! Snowball stemming token filter backed by `rust-stemmers` (18 official Snowball algorithms).

use std::borrow::Cow;
use std::fmt;
use std::str::FromStr;

use quorix_common::{QuorixError, QuorixResult};
use rust_stemmers::{Algorithm, Stemmer};

use crate::pipeline::{TokenEmitter, TokenFilter};
use crate::token::TokenRef;

/// All 18 Snowball stemming languages supported by `rust-stemmers`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SnowballLanguage {
    /// Arabic (`ar`).
    Arabic,
    /// Danish (`da`).
    Danish,
    /// Dutch (`nl`).
    Dutch,
    /// English / Porter2 (`en`).
    #[default]
    English,
    /// Finnish (`fi`).
    Finnish,
    /// French (`fr`).
    French,
    /// German / German2 (`de`).
    German,
    /// Greek (`el`).
    Greek,
    /// Hungarian (`hu`).
    Hungarian,
    /// Italian (`it`).
    Italian,
    /// Norwegian (`no`, `nb`, `nn`).
    Norwegian,
    /// Portuguese (`pt`).
    Portuguese,
    /// Romanian (`ro`).
    Romanian,
    /// Russian (`ru`).
    Russian,
    /// Spanish (`es`).
    Spanish,
    /// Swedish (`sv`).
    Swedish,
    /// Tamil (`ta`).
    Tamil,
    /// Turkish (`tr`).
    Turkish,
}

impl SnowballLanguage {
    /// All supported Snowball languages in alphabetical order.
    pub const ALL: &'static [Self] = &[
        Self::Arabic,
        Self::Danish,
        Self::Dutch,
        Self::English,
        Self::Finnish,
        Self::French,
        Self::German,
        Self::Greek,
        Self::Hungarian,
        Self::Italian,
        Self::Norwegian,
        Self::Portuguese,
        Self::Romanian,
        Self::Russian,
        Self::Spanish,
        Self::Swedish,
        Self::Tamil,
        Self::Turkish,
    ];

    /// Returns the canonical capitalized OpenSearch/Lucene Snowball language name.
    #[must_use]
    pub const fn as_opensearch_name(self) -> &'static str {
        match self {
            Self::Arabic => "Arabic",
            Self::Danish => "Danish",
            Self::Dutch => "Dutch",
            Self::English => "English",
            Self::Finnish => "Finnish",
            Self::French => "French",
            Self::German => "German",
            Self::Greek => "Greek",
            Self::Hungarian => "Hungarian",
            Self::Italian => "Italian",
            Self::Norwegian => "Norwegian",
            Self::Portuguese => "Portuguese",
            Self::Romanian => "Romanian",
            Self::Russian => "Russian",
            Self::Spanish => "Spanish",
            Self::Swedish => "Swedish",
            Self::Tamil => "Tamil",
            Self::Turkish => "Turkish",
        }
    }

    /// Converts this language to the underlying [`rust_stemmers::Algorithm`].
    #[must_use]
    pub const fn to_algorithm(self) -> Algorithm {
        match self {
            Self::Arabic => Algorithm::Arabic,
            Self::Danish => Algorithm::Danish,
            Self::Dutch => Algorithm::Dutch,
            Self::English => Algorithm::English,
            Self::Finnish => Algorithm::Finnish,
            Self::French => Algorithm::French,
            Self::German => Algorithm::German,
            Self::Greek => Algorithm::Greek,
            Self::Hungarian => Algorithm::Hungarian,
            Self::Italian => Algorithm::Italian,
            Self::Norwegian => Algorithm::Norwegian,
            Self::Portuguese => Algorithm::Portuguese,
            Self::Romanian => Algorithm::Romanian,
            Self::Russian => Algorithm::Russian,
            Self::Spanish => Algorithm::Spanish,
            Self::Swedish => Algorithm::Swedish,
            Self::Tamil => Algorithm::Tamil,
            Self::Turkish => Algorithm::Turkish,
        }
    }
}

impl fmt::Display for SnowballLanguage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_opensearch_name())
    }
}

impl FromStr for SnowballLanguage {
    type Err = QuorixError;

    fn from_str(s: &str) -> QuorixResult<Self> {
        let lower = s.to_ascii_lowercase();
        match lower.as_str() {
            "arabic" | "ar" => Ok(Self::Arabic),
            "danish" | "da" => Ok(Self::Danish),
            "dutch" | "nl" => Ok(Self::Dutch),
            "english" | "en" | "porter2" => Ok(Self::English),
            "finnish" | "fi" => Ok(Self::Finnish),
            "french" | "fr" => Ok(Self::French),
            "german" | "de" | "german2" => Ok(Self::German),
            "greek" | "el" => Ok(Self::Greek),
            "hungarian" | "hu" => Ok(Self::Hungarian),
            "italian" | "it" => Ok(Self::Italian),
            "norwegian" | "no" | "nb" | "nn" => Ok(Self::Norwegian),
            "portuguese" | "pt" => Ok(Self::Portuguese),
            "romanian" | "ro" => Ok(Self::Romanian),
            "russian" | "ru" => Ok(Self::Russian),
            "spanish" | "es" => Ok(Self::Spanish),
            "swedish" | "sv" => Ok(Self::Swedish),
            "tamil" | "ta" => Ok(Self::Tamil),
            "turkish" | "tr" => Ok(Self::Turkish),
            _ => Err(QuorixError::IllegalArgument {
                reason: format!("Invalid snowball language [{s}]"),
            }),
        }
    }
}

/// Token filter applying an official Snowball stemming algorithm via `rust-stemmers`.
///
/// Inputs are expected to be lowercased (using `turkish_lowercase` for Turkish, or `lowercase`
/// for other languages). `rust_stemmers::Stemmer` is a lock-free `Send + Sync` wrapper around a
/// pure function pointer, so concurrent pipeline execution requires no mutex.
pub struct SnowballStemmerFilter {
    language: SnowballLanguage,
    stemmer: Stemmer,
}

impl fmt::Debug for SnowballStemmerFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SnowballStemmerFilter")
            .field("language", &self.language)
            .finish()
    }
}

impl Clone for SnowballStemmerFilter {
    fn clone(&self) -> Self {
        Self::new(self.language)
    }
}

impl Default for SnowballStemmerFilter {
    fn default() -> Self {
        Self::new(SnowballLanguage::default())
    }
}

impl SnowballStemmerFilter {
    /// Creates a Snowball stemmer filter for `language`.
    #[must_use]
    pub fn new(language: SnowballLanguage) -> Self {
        Self {
            language,
            stemmer: Stemmer::create(language.to_algorithm()),
        }
    }

    /// Parses `name` as a [`SnowballLanguage`] and constructs a [`SnowballStemmerFilter`].
    pub fn from_language_name(name: &str) -> QuorixResult<Self> {
        let language = name.parse::<SnowballLanguage>()?;
        Ok(Self::new(language))
    }

    /// Returns the configured [`SnowballLanguage`].
    #[must_use]
    pub const fn language(&self) -> SnowballLanguage {
        self.language
    }

    /// Stems a single lowercased term using the configured Snowball algorithm.
    #[must_use]
    pub fn stem<'a>(&self, term: &'a str) -> Cow<'a, str> {
        self.stemmer.stem(term)
    }
}

fn contains_arabic(text: &str) -> bool {
    text.chars().any(|ch| {
        matches!(
            ch as u32,
            0x0600..=0x06FF
                | 0x0750..=0x077F
                | 0x08A0..=0x08FF
                | 0xFB50..=0xFDFF
                | 0xFE70..=0xFEFF
        )
    })
}

impl TokenFilter for SnowballStemmerFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if token.text.is_empty() {
            out.emit(token);
            return;
        }
        if self.language == SnowballLanguage::Arabic && !contains_arabic(token.text) {
            out.emit(token);
            return;
        }
        let stemmed = self.stemmer.stem(token.text);
        if stemmed.as_ref() == token.text {
            out.emit(token);
        } else {
            out.emit_with_text(token, stemmed.as_ref());
        }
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
        self.apply(token, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::TokenBuffer;
    use crate::token::TokenKind;

    fn assert_send_sync<T: Send + Sync>() {}

    fn stem_one(filter: &SnowballStemmerFilter, term: &str) -> String {
        let mut buf = TokenBuffer::new();
        let mut emitter = TokenEmitter::new(&mut buf);
        filter.apply(
            TokenRef {
                text: term,
                start_utf16: 0,
                end_utf16: u32::try_from(term.encode_utf16().count()).unwrap_or(u32::MAX),
                pos_inc: 1,
                pos_len: 1,
                kind: TokenKind::Word,
            },
            &mut emitter,
        );
        buf.iter_tokens().next().expect("one token").text.to_owned()
    }

    #[test]
    fn snowball_types_are_send_sync() {
        assert_send_sync::<SnowballLanguage>();
        assert_send_sync::<SnowballStemmerFilter>();
    }

    #[test]
    fn all_18_languages_round_trip_and_aliases() {
        assert_eq!(SnowballLanguage::ALL.len(), 18);
        for &lang in SnowballLanguage::ALL {
            let parsed: SnowballLanguage = lang.as_opensearch_name().parse().unwrap();
            assert_eq!(parsed, lang);
            assert_eq!(lang.to_string(), lang.as_opensearch_name());
            let lower: SnowballLanguage = lang
                .as_opensearch_name()
                .to_ascii_lowercase()
                .parse()
                .unwrap();
            assert_eq!(lower, lang);
            // Smoke test every language algorithm constructs and stems safely.
            let filter = SnowballStemmerFilter::new(lang);
            assert_eq!(filter.language(), lang);
            let _ = filter.stem("test");
            assert_eq!(stem_one(&filter, ""), "");
        }

        assert_eq!(
            "porter2".parse::<SnowballLanguage>().unwrap(),
            SnowballLanguage::English
        );
        assert_eq!(
            "German2".parse::<SnowballLanguage>().unwrap(),
            SnowballLanguage::German
        );
        assert_eq!(
            "TURKISH".parse::<SnowballLanguage>().unwrap(),
            SnowballLanguage::Turkish
        );

        let err = SnowballStemmerFilter::from_language_name("klingon").unwrap_err();
        assert_eq!(err.status_code(), 400);
        assert_eq!(err.error_type(), "illegal_argument_exception");
    }

    #[test]
    fn snowball_core_languages_stem_accurately() {
        let en = SnowballStemmerFilter::new(SnowballLanguage::English);
        assert_eq!(stem_one(&en, "running"), "run");
        assert_eq!(stem_one(&en, "connection"), "connect");
        assert_eq!(stem_one(&en, "fruitlessly"), "fruitless");
        assert_eq!(stem_one(&en, "generously"), "generous");

        let de = SnowballStemmerFilter::new(SnowballLanguage::German);
        assert_eq!(stem_one(&de, "häuser"), "haus");
        assert_eq!(stem_one(&de, "kindern"), "kind");
        assert_eq!(stem_one(&de, "arbeiten"), "arbeit");
        assert_eq!(stem_one(&de, "katzen"), "katz");

        let fr = SnowballStemmerFilter::new(SnowballLanguage::French);
        assert_eq!(stem_one(&fr, "travailler"), "travaill");
        assert_eq!(stem_one(&fr, "chevaux"), "cheval");
        assert_eq!(stem_one(&fr, "nationalité"), "national");
        assert_eq!(stem_one(&fr, "grandement"), "grand");

        let tr = SnowballStemmerFilter::new(SnowballLanguage::Turkish);
        assert_eq!(stem_one(&tr, "kitaplar"), "kitap");
    }
}
