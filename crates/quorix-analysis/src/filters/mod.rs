//! token filters: ICU4X case folding, Lucene 10 `asciifolding`, Snowball
//! stemming, named stop-word sets, and `discountOverlaps` field-length accounting.

pub mod ascii_folding;
pub mod case_folding;
pub mod extra;
pub mod icu;
mod kstem;
pub mod language;
pub mod lucene_stem;
pub mod phonetic;
pub mod predicate;
pub mod script_expr;
pub mod snowball;
pub mod stemmers;
pub mod stopwords;
pub mod stopwords_intl;
pub mod structural;
pub mod synonym;
pub mod word_delimiter;

pub use ascii_folding::{AsciiFoldingFilter, fold_char_to_ascii, fold_str_into};
pub use case_folding::{CaseLanguage, IcuLowercaseFilter, UnicodeCaseFoldFilter};
pub use icu::{
    IcuFoldingFilter, IcuNormalizerFilter, IcuTransformFilter, NormalizationForm,
    TransformDirection,
};
pub use language::{
    ArabicNormalizationFilter, CATALAN_ARTICLES, DEFAULT_FINGERPRINT_MAX_OUTPUT_SIZE,
    DEFAULT_FINGERPRINT_SEPARATOR, DUTCH_STEMMER_OVERRIDES, FingerprintFilter,
    GermanNormalizationFilter, IRISH_ARTICLES, ITALIAN_ARTICLES, PersianNormalizationFilter,
    SoraniNormalizationFilter, ZeroWidthSpacesCharFilter, load_stopwords_from_path,
};
pub use phonetic::{PhoneticEncoder, PhoneticFilter};
pub use predicate::PredicateTokenFilter;
pub use snowball::{SnowballLanguage, SnowballStemmerFilter};
pub use stemmers::{KStemFilter, PorterStemFilter, StemmerFilter, StemmerOverrideFilter};
pub use stopwords::{FRENCH_STOP_WORDS, GERMAN_STOP_WORDS, TURKISH_STOP_WORDS};
pub use stopwords_intl::{
    ARABIC_STOP_WORDS, ARMENIAN_STOP_WORDS, BASQUE_STOP_WORDS, BENGALI_STOP_WORDS,
    BRAZILIAN_STOP_WORDS, BULGARIAN_STOP_WORDS, CATALAN_STOP_WORDS, CJK_STOP_WORDS,
    CZECH_STOP_WORDS, DANISH_STOP_WORDS, DUTCH_STOP_WORDS, ESTONIAN_STOP_WORDS, FINNISH_STOP_WORDS,
    GALICIAN_STOP_WORDS, GREEK_STOP_WORDS, HINDI_STOP_WORDS, HUNGARIAN_STOP_WORDS,
    INDONESIAN_STOP_WORDS, IRISH_STOP_WORDS, ITALIAN_STOP_WORDS, LATVIAN_STOP_WORDS,
    LITHUANIAN_STOP_WORDS, NORWEGIAN_STOP_WORDS, PERSIAN_STOP_WORDS, PORTUGUESE_STOP_WORDS,
    ROMANIAN_STOP_WORDS, RUSSIAN_STOP_WORDS, SORANI_STOP_WORDS, SPANISH_STOP_WORDS,
    SWEDISH_STOP_WORDS, THAI_STOP_WORDS,
};
pub use structural::{
    ApostropheFilter, CjkBigramFilter, CjkWidthFilter, DEFAULT_FRENCH_ARTICLES, DecimalDigitFilter,
    EdgeNGramSide, EdgeNGramTokenFilter, ElisionFilter, KeepTypesFilter, KeepTypesMode,
    KeepWordsFilter, KeywordMarkerFilter, KeywordRepeatFilter, LengthFilter, LimitTokenCountFilter,
    NGramTokenFilter, PatternCaptureGroupFilter, PatternReplaceTokenFilter,
    RemoveDuplicatesTokenFilter, ReverseStringFilter, ShingleConfig, ShingleFilter, TrimFilter,
    TruncateFilter, UniqueTokenFilter,
};
pub use synonym::{
    PhraseAnalyzer, SynonymConfig, SynonymFilter, SynonymFormat, SynonymGraphFilter, SynonymMap,
};
pub use word_delimiter::{
    FlattenGraphFilter, WordDelimiterConfig, WordDelimiterFilter, WordDelimiterGraphFilter,
};

use crate::token::TokenStream;

/// Computes the effective indexed field length under Lucene 10's `discountOverlaps = true`
/// rule, counting only tokens with `pos_inc > 0`.
#[must_use]
pub fn effective_field_length(stream: &mut dyn TokenStream) -> u32 {
    let mut length = 0u32;
    while let Some(tok) = stream.next_token() {
        if tok.pos_inc > 0 {
            length = length.saturating_add(1);
        }
    }
    length
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::token::{TokenKind, TokenRef};

    struct SliceStream<'a> {
        tokens: &'a [TokenRef<'a>],
        idx: usize,
    }

    impl TokenStream for SliceStream<'_> {
        fn next_token<'a>(&'a mut self) -> Option<TokenRef<'a>> {
            let tok = *self.tokens.get(self.idx)?;
            self.idx += 1;
            Some(tok)
        }
    }

    fn tok(text: &str, pos_inc: u32) -> TokenRef<'_> {
        TokenRef {
            text,
            start_utf16: 0,
            end_utf16: u32::try_from(text.encode_utf16().count()).unwrap_or(u32::MAX),
            pos_inc,
            pos_len: 1,
            kind: TokenKind::Word,
        }
    }

    #[test]
    fn effective_field_length_discounts_overlaps_and_counts_gaps_once() {
        let mut empty = SliceStream {
            tokens: &[],
            idx: 0,
        };
        assert_eq!(effective_field_length(&mut empty), 0);

        let tokens = [
            tok("cafe", 1),
            tok("café", 0),
            tok("plain", 1),
            tok("strasse", 2),
            tok("straße", 0),
            tok("end", 1),
        ];
        let mut stream = SliceStream {
            tokens: &tokens,
            idx: 0,
        };
        assert_eq!(effective_field_length(&mut stream), 4);
    }
}
