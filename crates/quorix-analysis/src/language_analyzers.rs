//! Canonical OpenSearch 3.10.1 / Lucene 10 builders for the `pattern`, `fingerprint`, and all
//! 35 built-in language analyzers.

use quorix_common::{QuorixError, QuorixResult};

use crate::extra_tokenizers::{PatternTokenizer, ThaiTokenizer};
use crate::filters::stopwords_intl::{
    ARABIC_STOP_WORDS, ARMENIAN_STOP_WORDS, BASQUE_STOP_WORDS, BENGALI_STOP_WORDS,
    BRAZILIAN_STOP_WORDS, BULGARIAN_STOP_WORDS, CATALAN_STOP_WORDS, CJK_STOP_WORDS, CZECH_STOP_WORDS,
    DANISH_STOP_WORDS, DUTCH_STOP_WORDS, ESTONIAN_STOP_WORDS, FINNISH_STOP_WORDS,
    GALICIAN_STOP_WORDS, GREEK_STOP_WORDS, HINDI_STOP_WORDS, HUNGARIAN_STOP_WORDS,
    INDONESIAN_STOP_WORDS, IRISH_STOP_WORDS, ITALIAN_STOP_WORDS, LATVIAN_STOP_WORDS,
    LITHUANIAN_STOP_WORDS, NORWEGIAN_STOP_WORDS, PERSIAN_STOP_WORDS, PORTUGUESE_STOP_WORDS,
    ROMANIAN_STOP_WORDS, RUSSIAN_STOP_WORDS, SORANI_STOP_WORDS, SPANISH_STOP_WORDS,
    SWEDISH_STOP_WORDS, THAI_STOP_WORDS,
};
use crate::filters::extra::BufferStemFilter;
use crate::filters::lucene_stem;
use crate::filters::{
    ApostropheFilter, ArabicNormalizationFilter, AsciiFoldingFilter,
    CATALAN_ARTICLES, CjkBigramFilter, CjkWidthFilter, DEFAULT_FRENCH_ARTICLES,
    DUTCH_STEMMER_OVERRIDES, DecimalDigitFilter, ElisionFilter, FRENCH_STOP_WORDS,
    FingerprintFilter, GERMAN_STOP_WORDS, GermanNormalizationFilter,
    IRISH_ARTICLES, ITALIAN_ARTICLES, IcuLowercaseFilter,
    KeywordMarkerFilter, PersianNormalizationFilter, PorterStemFilter, SoraniNormalizationFilter,
    StemmerFilter, StemmerOverrideFilter, TURKISH_STOP_WORDS, ZeroWidthSpacesCharFilter,
};
use crate::pipeline::{Analyzer, AnalyzerBuilder, StopWordFilter};
use crate::standard_tokenizer::StandardTokenizer;

/// All 35 canonical OpenSearch 3.10.1 built-in language analyzer names in sorted order.
pub const BUILTIN_LANGUAGE_ANALYZERS: &[&str] = &[
    "arabic",
    "armenian",
    "basque",
    "bengali",
    "brazilian",
    "bulgarian",
    "catalan",
    "cjk",
    "czech",
    "danish",
    "dutch",
    "english",
    "estonian",
    "finnish",
    "french",
    "galician",
    "german",
    "greek",
    "hindi",
    "hungarian",
    "indonesian",
    "irish",
    "italian",
    "latvian",
    "lithuanian",
    "norwegian",
    "persian",
    "portuguese",
    "romanian",
    "russian",
    "sorani",
    "spanish",
    "swedish",
    "thai",
    "turkish",
];

/// Resolves a named stop-word preset (`"_<lang>_"`) for any of the 35 built-in languages.
/// Returns `None` for unknown preset names.
#[must_use]
pub fn lookup_intl_stop_words(name: &str) -> Option<&'static [&'static str]> {
    match name {
        "_arabic_" => Some(ARABIC_STOP_WORDS),
        "_armenian_" => Some(ARMENIAN_STOP_WORDS),
        "_basque_" => Some(BASQUE_STOP_WORDS),
        "_bengali_" => Some(BENGALI_STOP_WORDS),
        "_brazilian_" => Some(BRAZILIAN_STOP_WORDS),
        "_bulgarian_" => Some(BULGARIAN_STOP_WORDS),
        "_catalan_" => Some(CATALAN_STOP_WORDS),
        "_cjk_" => Some(CJK_STOP_WORDS),
        "_czech_" => Some(CZECH_STOP_WORDS),
        "_danish_" => Some(DANISH_STOP_WORDS),
        "_dutch_" => Some(DUTCH_STOP_WORDS),
        "_estonian_" => Some(ESTONIAN_STOP_WORDS),
        "_finnish_" => Some(FINNISH_STOP_WORDS),
        "_french_" => Some(FRENCH_STOP_WORDS),
        "_galician_" => Some(GALICIAN_STOP_WORDS),
        "_german_" => Some(GERMAN_STOP_WORDS),
        "_greek_" => Some(GREEK_STOP_WORDS),
        "_hindi_" => Some(HINDI_STOP_WORDS),
        "_hungarian_" => Some(HUNGARIAN_STOP_WORDS),
        "_indonesian_" => Some(INDONESIAN_STOP_WORDS),
        "_irish_" => Some(IRISH_STOP_WORDS),
        "_italian_" => Some(ITALIAN_STOP_WORDS),
        "_latvian_" => Some(LATVIAN_STOP_WORDS),
        "_lithuanian_" => Some(LITHUANIAN_STOP_WORDS),
        "_norwegian_" => Some(NORWEGIAN_STOP_WORDS),
        "_persian_" => Some(PERSIAN_STOP_WORDS),
        "_portuguese_" => Some(PORTUGUESE_STOP_WORDS),
        "_romanian_" => Some(ROMANIAN_STOP_WORDS),
        "_russian_" => Some(RUSSIAN_STOP_WORDS),
        "_sorani_" => Some(SORANI_STOP_WORDS),
        "_spanish_" => Some(SPANISH_STOP_WORDS),
        "_swedish_" => Some(SWEDISH_STOP_WORDS),
        "_thai_" => Some(THAI_STOP_WORDS),
        "_turkish_" => Some(TURKISH_STOP_WORDS),
        _ => None,
    }
}

/// Returns the default stop-word slice for a built-in language analyzer name.
#[must_use]
pub fn default_stop_words_for_language(
    lang: &str,
    english: &'static [&'static str],
) -> &'static [&'static str] {
    match lang {
        "english" => english,
        other => lookup_intl_stop_words(&format!("_{other}_")).unwrap_or(&[]),
    }
}

fn push_stop_words(mut builder: AnalyzerBuilder, words: Vec<String>) -> AnalyzerBuilder {
    if !words.is_empty() {
        builder = builder.token_filter(StopWordFilter::new(words));
    }
    builder
}

fn push_stem_exclusion(
    mut builder: AnalyzerBuilder,
    stem_exclusion: &[String],
) -> QuorixResult<AnalyzerBuilder> {
    if !stem_exclusion.is_empty() {
        builder = builder.token_filter(KeywordMarkerFilter::new(
            stem_exclusion.to_vec(),
            None,
            false,
        )?);
    }
    Ok(builder)
}

fn push_stemmer(builder: AnalyzerBuilder, lang: &str) -> QuorixResult<AnalyzerBuilder> {
    Ok(builder.token_filter(StemmerFilter::from_language(lang)?))
}

fn own_words(slice: &[&str]) -> Vec<String> {
    slice.iter().map(|s| (*s).to_owned()).collect()
}

/// Builds the built-in `pattern` analyzer.
pub fn build_pattern_analyzer(
    pattern: &str,
    flags: Option<&str>,
    lowercase: bool,
    stopwords: Vec<String>,
) -> QuorixResult<Analyzer> {
    let tok = PatternTokenizer::new(pattern, flags, -1)?;
    let mut builder = Analyzer::builder(tok);
    if lowercase {
        builder = builder.token_filter(IcuLowercaseFilter::root());
    }
    builder = push_stop_words(builder, stopwords);
    Ok(builder.build())
}

/// Builds the built-in `fingerprint` analyzer.
pub fn build_fingerprint_analyzer(
    separator: &str,
    max_output_size: usize,
    stopwords: Vec<String>,
) -> Analyzer {
    let mut builder = Analyzer::builder(StandardTokenizer::new())
        .token_filter(IcuLowercaseFilter::root())
        .token_filter(AsciiFoldingFilter::new());
    builder = push_stop_words(builder, stopwords);
    builder
        .token_filter(FingerprintFilter::new(separator, max_output_size))
        .build()
}

/// Builds any of the 35 canonical OpenSearch 3.10.1 / Lucene 10 language analyzers with optional
/// `stopwords` and `stem_exclusion` overrides.
pub fn build_language_analyzer(
    lang: &str,
    stopwords: Vec<String>,
    stem_exclusion: &[String],
) -> QuorixResult<Analyzer> {
    match lang {
        "arabic" => {
            let b = Analyzer::builder(StandardTokenizer::new())
                .token_filter(IcuLowercaseFilter::root())
                .token_filter(DecimalDigitFilter::new());
            let b = push_stop_words(b, stopwords).token_filter(ArabicNormalizationFilter::new());
            let b = push_stem_exclusion(b, stem_exclusion)?;
            Ok(push_stemmer(b, "arabic")?.build())
        }
        "persian" => {
            let b = Analyzer::builder(StandardTokenizer::new())
                .char_filter(ZeroWidthSpacesCharFilter::new())
                .token_filter(IcuLowercaseFilter::root())
                .token_filter(DecimalDigitFilter::new())
                .token_filter(ArabicNormalizationFilter::new())
                .token_filter(PersianNormalizationFilter::new());
            let b = push_stop_words(b, stopwords);
            let b = push_stem_exclusion(b, stem_exclusion)?;
            Ok(push_stemmer(b, "persian")?.build())
        }
        "cjk" => {
            let b = Analyzer::builder(StandardTokenizer::new())
                .token_filter(CjkWidthFilter::new())
                .token_filter(IcuLowercaseFilter::root())
                .token_filter(CjkBigramFilter::new(Vec::new(), false));
            Ok(push_stop_words(b, stopwords).build())
        }
        "thai" => {
            let b = Analyzer::builder(ThaiTokenizer::new())
                .token_filter(IcuLowercaseFilter::root())
                .token_filter(DecimalDigitFilter::new());
            Ok(push_stop_words(b, stopwords).build())
        }
        "turkish" => {
            let b = Analyzer::builder(StandardTokenizer::new())
                .token_filter(ApostropheFilter::new())
                .token_filter(IcuLowercaseFilter::turkish());
            let b = push_stop_words(b, stopwords);
            let b = push_stem_exclusion(b, stem_exclusion)?;
            Ok(push_stemmer(b, "turkish")?.build())
        }
        "english" => {
            let b = Analyzer::builder(StandardTokenizer::new())
                .token_filter(StemmerFilter::from_language("possessive_english")?)
                .token_filter(IcuLowercaseFilter::root());
            let b = push_stop_words(b, stopwords);
            let b = push_stem_exclusion(b, stem_exclusion)?;
            Ok(b.token_filter(PorterStemFilter::new()).build())
        }
        "french" => {
            let b = Analyzer::builder(StandardTokenizer::new())
                .token_filter(ElisionFilter::new(
                    own_words(DEFAULT_FRENCH_ARTICLES),
                    false,
                ))
                .token_filter(IcuLowercaseFilter::root());
            let b = push_stop_words(b, stopwords);
            let b = push_stem_exclusion(b, stem_exclusion)?;
            Ok(push_stemmer(b, "light_french")?.build())
        }
        "german" => {
            let b = Analyzer::builder(StandardTokenizer::new())
                .token_filter(IcuLowercaseFilter::root());
            let b = push_stop_words(b, stopwords);
            let b = push_stem_exclusion(b, stem_exclusion)?
                .token_filter(GermanNormalizationFilter::new());
            Ok(push_stemmer(b, "light_german")?.build())
        }
        "greek" => {
            let b = Analyzer::builder(StandardTokenizer::new())
                .token_filter(BufferStemFilter::new(lucene_stem::greek_lowercase));
            let b = push_stop_words(b, stopwords);
            let b = push_stem_exclusion(b, stem_exclusion)?;
            Ok(push_stemmer(b, "greek")?.build())
        }
        "irish" => {
            let b = Analyzer::builder(StandardTokenizer::new())
                .token_filter(ElisionFilter::new(own_words(IRISH_ARTICLES), false))
                .token_filter(IcuLowercaseFilter::irish());
            let b = push_stop_words(b, stopwords);
            let b = push_stem_exclusion(b, stem_exclusion)?;
            Ok(push_stemmer(b, "irish")?.build())
        }
        "catalan" => {
            let b = Analyzer::builder(StandardTokenizer::new())
                .token_filter(ElisionFilter::new(own_words(CATALAN_ARTICLES), false))
                .token_filter(IcuLowercaseFilter::root());
            let b = push_stop_words(b, stopwords);
            let b = push_stem_exclusion(b, stem_exclusion)?;
            Ok(push_stemmer(b, "catalan")?.build())
        }
        "italian" => {
            let b = Analyzer::builder(StandardTokenizer::new())
                .token_filter(ElisionFilter::new(own_words(ITALIAN_ARTICLES), false))
                .token_filter(IcuLowercaseFilter::root());
            let b = push_stop_words(b, stopwords);
            let b = push_stem_exclusion(b, stem_exclusion)?;
            Ok(push_stemmer(b, "light_italian")?.build())
        }
        "dutch" => {
            let b = Analyzer::builder(StandardTokenizer::new())
                .token_filter(IcuLowercaseFilter::root());
            let b = push_stop_words(b, stopwords);
            let b = push_stem_exclusion(b, stem_exclusion)?.token_filter(
                StemmerOverrideFilter::from_rules(&own_words(DUTCH_STEMMER_OVERRIDES))?,
            );
            Ok(push_stemmer(b, "dutch")?.build())
        }
        "hindi" => {
            let b = Analyzer::builder(StandardTokenizer::new())
                .token_filter(IcuLowercaseFilter::root())
                .token_filter(DecimalDigitFilter::new());
            let b = push_stem_exclusion(b, stem_exclusion)?
                .token_filter(BufferStemFilter::new(lucene_stem::indic_normalize))
                .token_filter(BufferStemFilter::new(lucene_stem::hindi_normalize));
            let b = push_stop_words(b, stopwords);
            Ok(push_stemmer(b, "hindi")?.build())
        }
        "bengali" => {
            let b = Analyzer::builder(StandardTokenizer::new())
                .token_filter(IcuLowercaseFilter::root())
                .token_filter(DecimalDigitFilter::new());
            let b = push_stem_exclusion(b, stem_exclusion)?
                .token_filter(BufferStemFilter::new(lucene_stem::indic_normalize))
                .token_filter(BufferStemFilter::new(lucene_stem::bengali_normalize));
            let b = push_stop_words(b, stopwords);
            Ok(push_stemmer(b, "bengali")?.build())
        }
        "sorani" => {
            let b = Analyzer::builder(StandardTokenizer::new())
                .token_filter(SoraniNormalizationFilter::new())
                .token_filter(IcuLowercaseFilter::root())
                .token_filter(DecimalDigitFilter::new());
            let b = push_stop_words(b, stopwords);
            let b = push_stem_exclusion(b, stem_exclusion)?;
            Ok(push_stemmer(b, "sorani")?.build())
        }
        "portuguese" => build_simple_lang("light_portuguese", stopwords, stem_exclusion),
        "romanian" => {
            let b = Analyzer::builder(StandardTokenizer::new())
                .token_filter(IcuLowercaseFilter::root());
            let b = push_stop_words(b, stopwords)
                .token_filter(BufferStemFilter::new(lucene_stem::romanian_normalize));
            let b = push_stem_exclusion(b, stem_exclusion)?;
            Ok(push_stemmer(b, "romanian")?.build())
        }
        "spanish" => build_simple_lang("light_spanish", stopwords, stem_exclusion),
        "armenian" | "basque" | "brazilian" | "bulgarian" | "czech" | "danish" | "estonian"
        | "finnish" | "galician" | "hungarian" | "indonesian" | "latvian" | "lithuanian"
        | "norwegian" | "russian" | "swedish" => {
            build_simple_lang(lang, stopwords, stem_exclusion)
        }
        other => Err(QuorixError::IllegalArgument {
            reason: format!("unknown built-in language analyzer [{other}]"),
        }),
    }
}

fn build_simple_lang(
    stemmer_lang: &str,
    stopwords: Vec<String>,
    stem_exclusion: &[String],
) -> QuorixResult<Analyzer> {
    let b = Analyzer::builder(StandardTokenizer::new()).token_filter(IcuLowercaseFilter::root());
    let b = push_stop_words(b, stopwords);
    let b = push_stem_exclusion(b, stem_exclusion)?;
    Ok(push_stemmer(b, stemmer_lang)?.build())
}
