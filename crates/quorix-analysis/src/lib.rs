//! UTF-8/UTF-16 zero-copy `TokenStream`, graph token attributes, and reusable analysis pipeline.

#![deny(unsafe_code)]

/// Prefix used for synthetic `search_as_you_type` `_<n>gram` shingle analyzer names.
pub const SAYT_SHINGLE_PREFIX: &str = "\u{1}shingle:";

/// Private index setting recording which analysis behavior version created an index.
pub const ANALYSIS_VERSION_KEY: &str = "__quorix_analysis_version";
/// Legacy analysis behavior for indices created before 1.3.1 (when the key is absent).
pub const LEGACY_ANALYSIS_VERSION: u32 = 1;
/// Analysis behavior introduced in 1.3.1.
pub const CURRENT_ANALYSIS_VERSION: u32 = 2;

/// Parses the index analysis version from `IndexSettings.extra` (absent or invalid -> legacy `1`).
#[must_use]
pub fn parse_analysis_version(extra: &std::collections::BTreeMap<String, String>) -> u32 {
    extra
        .get(ANALYSIS_VERSION_KEY)
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&v| v >= LEGACY_ANALYSIS_VERSION)
        .unwrap_or(LEGACY_ANALYSIS_VERSION)
}

pub mod analyze_api;
pub mod char_filters;
pub mod extra_tokenizers;
mod fast_ascii;
pub mod filters;
pub mod language_analyzers;
pub mod pipeline;
pub mod registry;
#[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
mod simd_ascii;
pub mod standard_tokenizer;
pub mod token;
pub mod tokenizers;
mod uax29_tables;
pub mod utf16;
pub mod wordpiece;

pub use analyze_api::{
    AnalyzeDetail, AnalyzeRequest, AnalyzeResponse, AnalyzeText, AnalyzeToken, AnalyzerDetail,
    CharFilterDetail, ComponentSpec, ExplainToken, TokenDetail,
};
pub use char_filters::{HtmlStripCharFilter, MappingCharFilter, PatternReplaceCharFilter};
pub use extra_tokenizers::{
    CharGroupTokenizer, ClassicTokenizer, DEFAULT_MAX_GRAM, DEFAULT_MIN_GRAM,
    DEFAULT_PATH_BUFFER_SIZE, EdgeNGramTokenizer, IcuTokenizer, NGramTokenizer,
    PathHierarchyTokenizer, PatternTokenizer, SimplePatternSplitTokenizer, SimplePatternTokenizer,
    ThaiTokenizer, TokenCharClass, UaxUrlEmailTokenizer,
};
pub use filters::{
    ARABIC_STOP_WORDS, ARMENIAN_STOP_WORDS, ApostropheFilter, ArabicNormalizationFilter,
    AsciiFoldingFilter, BASQUE_STOP_WORDS, BENGALI_STOP_WORDS, BRAZILIAN_STOP_WORDS,
    BULGARIAN_STOP_WORDS, CATALAN_ARTICLES, CATALAN_STOP_WORDS, CZECH_STOP_WORDS, CaseLanguage,
    CjkBigramFilter, CjkWidthFilter, DANISH_STOP_WORDS, DEFAULT_FINGERPRINT_MAX_OUTPUT_SIZE,
    DEFAULT_FINGERPRINT_SEPARATOR, DEFAULT_FRENCH_ARTICLES, DUTCH_STEMMER_OVERRIDES,
    DUTCH_STOP_WORDS, DecimalDigitFilter, ESTONIAN_STOP_WORDS, EdgeNGramSide, EdgeNGramTokenFilter,
    ElisionFilter, FINNISH_STOP_WORDS, FRENCH_STOP_WORDS, FingerprintFilter, FlattenGraphFilter,
    GALICIAN_STOP_WORDS, GERMAN_STOP_WORDS, GREEK_STOP_WORDS, GermanNormalizationFilter,
    HINDI_STOP_WORDS, HUNGARIAN_STOP_WORDS, INDONESIAN_STOP_WORDS, IRISH_ARTICLES,
    IRISH_STOP_WORDS, ITALIAN_ARTICLES, ITALIAN_STOP_WORDS, IcuFoldingFilter, IcuLowercaseFilter,
    IcuNormalizerFilter, IcuTransformFilter, KStemFilter, KeepTypesFilter, KeepTypesMode,
    KeepWordsFilter, KeywordMarkerFilter, KeywordRepeatFilter, LATVIAN_STOP_WORDS,
    LITHUANIAN_STOP_WORDS, LengthFilter, LimitTokenCountFilter, NGramTokenFilter,
    NORWEGIAN_STOP_WORDS, NormalizationForm, PERSIAN_STOP_WORDS, PORTUGUESE_STOP_WORDS,
    PatternCaptureGroupFilter, PatternReplaceTokenFilter, PersianNormalizationFilter,
    PhoneticEncoder, PhoneticFilter, PorterStemFilter, PredicateTokenFilter, ROMANIAN_STOP_WORDS,
    RUSSIAN_STOP_WORDS, RemoveDuplicatesTokenFilter, ReverseStringFilter, SORANI_STOP_WORDS,
    SPANISH_STOP_WORDS, SWEDISH_STOP_WORDS, ShingleConfig, ShingleFilter, SnowballLanguage,
    SnowballStemmerFilter, SoraniNormalizationFilter, StemmerFilter, StemmerOverrideFilter,
    SynonymConfig, SynonymFilter, SynonymFormat, SynonymGraphFilter, SynonymMap, THAI_STOP_WORDS,
    TURKISH_STOP_WORDS, TransformDirection, TrimFilter, TruncateFilter, UnicodeCaseFoldFilter,
    UniqueTokenFilter, WordDelimiterConfig, WordDelimiterFilter, WordDelimiterGraphFilter,
    ZeroWidthSpacesCharFilter, effective_field_length, fold_char_to_ascii, fold_str_into,
    load_stopwords_from_path,
};
pub use language_analyzers::{
    BUILTIN_LANGUAGE_ANALYZERS, build_fingerprint_analyzer, build_language_analyzer,
    build_pattern_analyzer, default_stop_words_for_language, lookup_intl_stop_words,
};
pub use pipeline::{
    AnalysisScratch, Analyzer, AnalyzerBuilder, AnalyzerPipeline, CharFilter, CharReplaceFilter,
    LowercaseTokenFilter, ResettableTokenStream, StopWordFilter, TokenBuffer, TokenEmitter,
    TokenFilter, Tokenizer, TokenizerCursor, TokenizerStream, WhitespaceSplitTokenizer,
};
pub use registry::{
    AnalyzerConfig, AnalyzerRegistry, CharFilterFactory, ComponentConfig, CustomAnalyzerConfig,
    DEFAULT_POSITION_INCREMENT_GAP, DEFAULT_POSITION_OFFSET_GAP, ENGLISH_STOP_WORDS,
    IndexAnalysisSettings, LanguageAnalyzerConfig, StopWordsConfig, TokenFilterFactory,
    TokenizerFactory, check_new_analysis, resolve_stop_words,
};
pub use standard_tokenizer::{
    DEFAULT_MAX_TOKEN_LENGTH, MAX_TOKEN_LENGTH_LIMIT, StandardTokenStream, StandardTokenizer,
};
pub use token::{OwnedToken, TokenKind, TokenRef, TokenStream};
pub use tokenizers::{
    DEFAULT_KEYWORD_BUFFER_SIZE, KeywordTokenizer, LetterTokenizer, LowerCaseTokenStream,
    LowerCaseTokenizer, WhitespaceTokenizer, is_lucene_ascii_whitespace, is_lucene_letter,
    is_lucene_whitespace,
};
pub use utf16::{CharFilterOffsetEntry, OffsetCorrector, Utf16OffsetTracker, utf8_to_utf16_len};
pub use wordpiece::{WordPieceModel, WordPieceTokenizer};

/// Unicode `General_Category` value for a scalar character, backed by ICU properties data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnicodeCategory {
    /// `Lu`
    UppercaseLetter,
    /// `Ll`
    LowercaseLetter,
    /// `Lt`
    TitlecaseLetter,
    /// `Lm`
    ModifierLetter,
    /// `Lo`
    OtherLetter,
    /// `Mn`
    NonspacingMark,
    /// `Mc`
    SpacingMark,
    /// `Me`
    EnclosingMark,
    /// `Nd`
    DecimalNumber,
    /// `Nl`
    LetterNumber,
    /// `No`
    OtherNumber,
    /// `Zs`
    SpaceSeparator,
    /// `Zl`
    LineSeparator,
    /// `Zp`
    ParagraphSeparator,
    /// `Cc`
    Control,
    /// `Cf`
    Format,
    /// `Pc`
    ConnectorPunctuation,
    /// `Pd`
    DashPunctuation,
    /// `Ps`
    OpenPunctuation,
    /// `Pe`
    ClosePunctuation,
    /// `Pi`
    InitialPunctuation,
    /// `Pf`
    FinalPunctuation,
    /// `Sc`
    CurrencySymbol,
    /// Any other category (`Po`, `Sm`, `Sk`, `So`, `Co`, `Cn`, etc.).
    Other,
}

/// Returns the Unicode `General_Category` of `ch`.
#[must_use]
pub fn unicode_category(ch: char) -> UnicodeCategory {
    use icu_properties::props::GeneralCategory as G;
    match icu_properties::CodePointMapData::<G>::new().get(ch) {
        G::UppercaseLetter => UnicodeCategory::UppercaseLetter,
        G::LowercaseLetter => UnicodeCategory::LowercaseLetter,
        G::TitlecaseLetter => UnicodeCategory::TitlecaseLetter,
        G::ModifierLetter => UnicodeCategory::ModifierLetter,
        G::OtherLetter => UnicodeCategory::OtherLetter,
        G::NonspacingMark => UnicodeCategory::NonspacingMark,
        G::SpacingMark => UnicodeCategory::SpacingMark,
        G::EnclosingMark => UnicodeCategory::EnclosingMark,
        G::DecimalNumber => UnicodeCategory::DecimalNumber,
        G::LetterNumber => UnicodeCategory::LetterNumber,
        G::OtherNumber => UnicodeCategory::OtherNumber,
        G::SpaceSeparator => UnicodeCategory::SpaceSeparator,
        G::LineSeparator => UnicodeCategory::LineSeparator,
        G::ParagraphSeparator => UnicodeCategory::ParagraphSeparator,
        G::Control => UnicodeCategory::Control,
        G::Format => UnicodeCategory::Format,
        G::ConnectorPunctuation => UnicodeCategory::ConnectorPunctuation,
        G::DashPunctuation => UnicodeCategory::DashPunctuation,
        G::OpenPunctuation => UnicodeCategory::OpenPunctuation,
        G::ClosePunctuation => UnicodeCategory::ClosePunctuation,
        G::InitialPunctuation => UnicodeCategory::InitialPunctuation,
        G::FinalPunctuation => UnicodeCategory::FinalPunctuation,
        G::CurrencySymbol => UnicodeCategory::CurrencySymbol,
        _ => UnicodeCategory::Other,
    }
}

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-analysis";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[quorix_common::CRATE_NAME];
