//! Extensible analyzer registry, canonical Lucene 10 / OpenSearch 3.10.1 built-in
//! analyzers, English stop-word list, mapping char filter, and `POST /_analyze` execution engine.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use quorix_common::{CausedBy, QuorixError, QuorixResult};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::analyze_api::{
    AnalyzeDetail, AnalyzeRequest, AnalyzeResponse, AnalyzeToken, AnalyzerDetail, CharFilterDetail,
    ComponentSpec, ExplainToken, TokenDetail, format_lucene_bytes,
};
pub use crate::char_filters::MappingCharFilter;
use crate::char_filters::{HtmlStripCharFilter, PatternReplaceCharFilter, unescape_rule};
use crate::extra_tokenizers::{
    CharGroupTokenizer, ClassicTokenizer, DEFAULT_MAX_GRAM, DEFAULT_MIN_GRAM,
    DEFAULT_PATH_BUFFER_SIZE, EdgeNGramTokenizer, IcuTokenizer, NGramTokenizer,
    PathHierarchyTokenizer, PathReplaceTokenFilter, PatternTokenizer, SimplePatternSplitTokenizer,
    SimplePatternTokenizer, ThaiTokenizer, TokenCharClass, UaxUrlEmailTokenizer,
};
use crate::filters::extra::{
    BoxedFilter, BufferStemFilter, ClassicTokenFilter, CommonGramsFilter, ConditionFilter,
    DelimitedPayloadFilter, DelimitedTermFreqFilter, DictionaryDecompounderFilter, MinHashFilter,
    MultiplexerFilter, ScandinavianFoldingFilter, ScandinavianNormalizationFilter,
    SerbianNormalizationFilter, StrStemFilter, TypeAsPayloadFilter, UppercaseFilter,
};
use crate::filters::lucene_stem;
use crate::filters::script_expr::ScriptExpr;
pub use crate::filters::stopwords::{FRENCH_STOP_WORDS, GERMAN_STOP_WORDS, TURKISH_STOP_WORDS};
use crate::filters::{
    ApostropheFilter, ArabicNormalizationFilter, AsciiFoldingFilter, CaseLanguage, CjkBigramFilter,
    CjkWidthFilter, DEFAULT_FINGERPRINT_MAX_OUTPUT_SIZE, DEFAULT_FINGERPRINT_SEPARATOR,
    DecimalDigitFilter, EdgeNGramSide, EdgeNGramTokenFilter, ElisionFilter, FingerprintFilter,
    FlattenGraphFilter, GermanNormalizationFilter, IcuFoldingFilter, IcuLowercaseFilter,
    IcuNormalizerFilter, IcuTransformFilter, KStemFilter, KeepTypesFilter, KeepTypesMode,
    KeepWordsFilter, KeywordMarkerFilter, KeywordRepeatFilter, LengthFilter, LimitTokenCountFilter,
    NGramTokenFilter, NormalizationForm, PatternCaptureGroupFilter, PatternReplaceTokenFilter,
    PersianNormalizationFilter, PhoneticEncoder, PhoneticFilter, PorterStemFilter,
    PredicateTokenFilter, RemoveDuplicatesTokenFilter, ReverseStringFilter, ShingleConfig,
    ShingleFilter, SnowballLanguage, SnowballStemmerFilter, SoraniNormalizationFilter,
    StemmerFilter, StemmerOverrideFilter, SynonymConfig, SynonymFilter, SynonymFormat,
    SynonymGraphFilter, TransformDirection, TrimFilter, TruncateFilter, UniqueTokenFilter,
    WordDelimiterConfig, WordDelimiterFilter, WordDelimiterGraphFilter, ZeroWidthSpacesCharFilter,
    load_stopwords_from_path,
};
use crate::language_analyzers::{
    BUILTIN_LANGUAGE_ANALYZERS, build_fingerprint_analyzer, build_language_analyzer,
    build_pattern_analyzer, default_stop_words_for_language, lookup_intl_stop_words,
};
use crate::pipeline::{
    AnalysisScratch, Analyzer, CharFilter, CharReplaceFilter, StopWordFilter, TokenBuffer,
    TokenFilter, Tokenizer, TokenizerCursor, correct_token_offsets, run_filter_stage,
};
use crate::standard_tokenizer::{DEFAULT_MAX_TOKEN_LENGTH, StandardTokenizer};
use crate::token::{TokenKind, TokenRef, TokenStream};
use crate::tokenizers::{
    DEFAULT_KEYWORD_BUFFER_SIZE, KeywordTokenizer, LetterTokenizer, WhitespaceTokenizer,
    validate_buffer_size, validate_max_token_length,
};
use crate::utf16::{OffsetCorrector, utf8_to_utf16_len};
use crate::wordpiece::{WordPieceModel, WordPieceTokenizer};

type FilterMaker = fn() -> BoxedFilter;
type BufferStemFn = fn(&mut [char], usize) -> usize;

/// Default `position_increment_gap` between elements of multi-value text arrays in OpenSearch.
pub const DEFAULT_POSITION_INCREMENT_GAP: u32 = 100;

/// Default UTF-16 offset gap between elements of multi-value text arrays in OpenSearch.
pub const DEFAULT_POSITION_OFFSET_GAP: u32 = 1;

/// Canonical 33-word Lucene 10 / OpenSearch 3.10.1 English stop-word set (`_english_`).
pub const ENGLISH_STOP_WORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into", "is", "it",
    "no", "not", "of", "on", "or", "such", "that", "the", "their", "then", "there", "these",
    "they", "this", "to", "was", "will", "with",
];

/// Factory closure constructing a [`CharFilter`] from validated JSON parameters.
pub type CharFilterFactory = Arc<
    dyn Fn(&Map<String, Value>) -> QuorixResult<Box<dyn CharFilter + Send + Sync>> + Send + Sync,
>;

/// Factory closure constructing a [`Tokenizer`] from validated JSON parameters.
pub type TokenizerFactory = Arc<
    dyn Fn(&Map<String, Value>) -> QuorixResult<Box<dyn Tokenizer + Send + Sync>> + Send + Sync,
>;

/// Factory closure constructing a [`TokenFilter`] from validated JSON parameters.
pub type TokenFilterFactory = Arc<
    dyn Fn(&Map<String, Value>) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> + Send + Sync,
>;

/// Stop-word configuration accepting either a named sentinel (`"_english_"`, `"_turkish_"`,
/// `"_german_"`, `"_french_"`, `"_none_"`) or an explicit list of stop words.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StopWordsConfig {
    /// Named stop-word list sentinel (`"_english_"`, `"_turkish_"`, `"_german_"`, `"_french_"`,
    /// or `"_none_"`).
    Named(String),
    /// Explicit list of stop words.
    List(Vec<String>),
}

/// Resolves a [`StopWordsConfig`] into concrete stop-word strings.
///
/// Supports all 35 Lucene 10 / OpenSearch 3.10.1 `_<lang>_` presets (including `"_english_"`,
/// `"_turkish_"`, `"_german_"`, `"_french_"`, `"_cjk_"`), `"_none_"` (empty list),
/// and literal word arrays. Unknown sentinels return [`QuorixError::IllegalArgument`].
pub fn resolve_stop_words(config: &StopWordsConfig) -> QuorixResult<Vec<String>> {
    match config {
        StopWordsConfig::Named(name) => match name.as_str() {
            "_english_" => Ok(ENGLISH_STOP_WORDS.iter().map(|w| (*w).to_owned()).collect()),
            "_none_" => Ok(Vec::new()),
            other => {
                if let Some(words) = lookup_intl_stop_words(other) {
                    Ok(words.iter().map(|w| (*w).to_owned()).collect())
                } else {
                    // an unknown name is taken as a literal word
                    Ok(vec![other.to_owned()])
                }
            }
        },
        // a list of one name is the named list, as in OpenSearch
        StopWordsConfig::List(words) if words.len() == 1 => {
            resolve_stop_words(&StopWordsConfig::Named(words[0].clone()))
        }
        StopWordsConfig::List(words) => Ok(words.clone()),
    }
}

fn resolve_stopwords_or_path(
    stopwords: Option<&StopWordsConfig>,
    stopwords_path: Option<&str>,
    default_words: &[&str],
) -> QuorixResult<Vec<String>> {
    if let Some(path) = stopwords_path {
        load_stopwords_from_path(path)
    } else if let Some(sw) = stopwords {
        resolve_stop_words(sw)
    } else {
        Ok(default_words.iter().map(|w| (*w).to_owned()).collect())
    }
}

/// Optional configuration shared by all 35 built-in OpenSearch language analyzer overrides.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguageAnalyzerConfig {
    /// Override stop words with a named preset (`"_turkish_"`, `"_none_"`, etc.) or custom list.
    #[serde(default)]
    pub stopwords: Option<StopWordsConfig>,
    /// Safe relative path to a newline-delimited stop-word file.
    #[serde(default)]
    pub stopwords_path: Option<String>,
    /// Terms excluded from stemming via `keyword_marker`.
    #[serde(default)]
    pub stem_exclusion: Vec<String>,
    /// Optional multi-value position increment gap (default `100`).
    #[serde(default)]
    pub position_increment_gap: Option<u32>,
}

/// Configuration for a single named or inline char filter, tokenizer, or token filter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComponentConfig {
    /// Registered factory type name (for example `"whitespace"`, `"stop"`, `"mapping"`).
    #[serde(rename = "type")]
    pub component_type: String,
    /// Additional type-specific parameters.
    #[serde(flatten)]
    pub params: Map<String, Value>,
}

/// Structured configuration for a custom analyzer (`type: "custom"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomAnalyzerConfig {
    /// Ordered list of char filter names executed before tokenization.
    #[serde(default)]
    pub char_filter: Vec<String>,
    /// Name of the built-in or registered tokenizer.
    pub tokenizer: String,
    /// Ordered list of token filter names executed after tokenization.
    #[serde(default)]
    pub filter: Vec<String>,
    /// Optional gap added to token position between elements of a multi-value field.
    #[serde(default)]
    pub position_increment_gap: Option<u32>,
    /// Optional UTF-16 offset gap added between elements of a multi-value field.
    #[serde(default)]
    pub position_offset_gap: Option<u32>,
}

/// Structured analyzer definition accepted by [`AnalyzerRegistry::apply_index_settings`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnalyzerConfig {
    /// Custom chain of char filters, tokenizer, and token filters.
    Custom(CustomAnalyzerConfig),
    /// Parameterized built-in `standard` analyzer.
    Standard {
        /// Maximum token length in UTF-16 code units (default `255`).
        #[serde(default)]
        max_token_length: Option<usize>,
        /// Optional stop words (default `"_none_"`).
        #[serde(default)]
        stopwords: Option<StopWordsConfig>,
        /// Optional multi-value position increment gap (default `100`).
        #[serde(default)]
        position_increment_gap: Option<u32>,
    },
    /// Built-in `simple` analyzer override.
    Simple {
        /// Maximum token length in UTF-16 code units (default `255`).
        #[serde(default)]
        max_token_length: Option<usize>,
        /// Optional multi-value position increment gap (default `100`).
        #[serde(default)]
        position_increment_gap: Option<u32>,
    },
    /// Built-in `whitespace` analyzer override.
    Whitespace {
        /// Maximum token length in UTF-16 code units (default `255`).
        #[serde(default)]
        max_token_length: Option<usize>,
        /// Optional multi-value position increment gap (default `100`).
        #[serde(default)]
        position_increment_gap: Option<u32>,
    },
    /// Built-in `keyword` analyzer override.
    Keyword {
        /// Buffer size hint (default `256`).
        #[serde(default)]
        buffer_size: Option<usize>,
        /// Optional multi-value position increment gap (default `100`).
        #[serde(default)]
        position_increment_gap: Option<u32>,
    },
    /// Built-in `stop` analyzer override.
    Stop {
        /// Maximum token length in UTF-16 code units (default `255`).
        #[serde(default)]
        max_token_length: Option<usize>,
        /// Optional stop words (default `"_english_"`).
        #[serde(default)]
        stopwords: Option<StopWordsConfig>,
        /// Optional safe relative stop-word file path.
        #[serde(default)]
        stopwords_path: Option<String>,
        /// Optional multi-value position increment gap (default `100`).
        #[serde(default)]
        position_increment_gap: Option<u32>,
    },
    /// Built-in `pattern` analyzer override.
    Pattern {
        /// Splitting regex pattern (default `\\W+`).
        #[serde(default)]
        pattern: Option<String>,
        /// Optional Java/OpenSearch regex flags (`CASE_INSENSITIVE|DOTALL|...`).
        #[serde(default)]
        flags: Option<String>,
        /// Whether to lowercase tokens after splitting (default `true`).
        #[serde(default)]
        lowercase: Option<bool>,
        /// Optional stop words (default `"_none_"`).
        #[serde(default)]
        stopwords: Option<StopWordsConfig>,
        /// Optional safe relative stop-word file path.
        #[serde(default)]
        stopwords_path: Option<String>,
        /// Optional multi-value position increment gap (default `100`).
        #[serde(default)]
        position_increment_gap: Option<u32>,
    },
    /// Built-in `fingerprint` analyzer override.
    Fingerprint {
        /// Separator joining deduplicated sorted tokens (default `" "`).
        #[serde(default)]
        separator: Option<String>,
        /// Maximum output length in characters (default `255`).
        #[serde(default)]
        max_output_size: Option<usize>,
        /// Optional stop words (default `"_none_"`).
        #[serde(default)]
        stopwords: Option<StopWordsConfig>,
        /// Optional safe relative stop-word file path.
        #[serde(default)]
        stopwords_path: Option<String>,
        /// Optional multi-value position increment gap (default `100`).
        #[serde(default)]
        position_increment_gap: Option<u32>,
    },
    /// Built-in `arabic` language analyzer.
    Arabic(LanguageAnalyzerConfig),
    /// Built-in `armenian` language analyzer.
    Armenian(LanguageAnalyzerConfig),
    /// Built-in `basque` language analyzer.
    Basque(LanguageAnalyzerConfig),
    /// Built-in `bengali` language analyzer.
    Bengali(LanguageAnalyzerConfig),
    /// Built-in `brazilian` language analyzer.
    Brazilian(LanguageAnalyzerConfig),
    /// Built-in `bulgarian` language analyzer.
    Bulgarian(LanguageAnalyzerConfig),
    /// Built-in `catalan` language analyzer.
    Catalan(LanguageAnalyzerConfig),
    /// Built-in `cjk` language analyzer.
    Cjk(LanguageAnalyzerConfig),
    /// Built-in `czech` language analyzer.
    Czech(LanguageAnalyzerConfig),
    /// Built-in `danish` language analyzer.
    Danish(LanguageAnalyzerConfig),
    /// Built-in `dutch` language analyzer.
    Dutch(LanguageAnalyzerConfig),
    /// Built-in `english` language analyzer.
    English(LanguageAnalyzerConfig),
    /// Built-in `estonian` language analyzer.
    Estonian(LanguageAnalyzerConfig),
    /// Built-in `finnish` language analyzer.
    Finnish(LanguageAnalyzerConfig),
    /// Built-in `french` language analyzer.
    French(LanguageAnalyzerConfig),
    /// Built-in `galician` language analyzer.
    Galician(LanguageAnalyzerConfig),
    /// Built-in `german` language analyzer.
    German(LanguageAnalyzerConfig),
    /// Built-in `greek` language analyzer.
    Greek(LanguageAnalyzerConfig),
    /// Built-in `hindi` language analyzer.
    Hindi(LanguageAnalyzerConfig),
    /// Built-in `hungarian` language analyzer.
    Hungarian(LanguageAnalyzerConfig),
    /// Built-in `indonesian` language analyzer.
    Indonesian(LanguageAnalyzerConfig),
    /// Built-in `irish` language analyzer.
    Irish(LanguageAnalyzerConfig),
    /// Built-in `italian` language analyzer.
    Italian(LanguageAnalyzerConfig),
    /// Built-in `latvian` language analyzer.
    Latvian(LanguageAnalyzerConfig),
    /// Built-in `lithuanian` language analyzer.
    Lithuanian(LanguageAnalyzerConfig),
    /// Built-in `norwegian` language analyzer.
    Norwegian(LanguageAnalyzerConfig),
    /// Built-in `persian` language analyzer.
    Persian(LanguageAnalyzerConfig),
    /// Built-in `portuguese` language analyzer.
    Portuguese(LanguageAnalyzerConfig),
    /// Built-in `romanian` language analyzer.
    Romanian(LanguageAnalyzerConfig),
    /// Built-in `russian` language analyzer.
    Russian(LanguageAnalyzerConfig),
    /// Built-in `sorani` language analyzer.
    Sorani(LanguageAnalyzerConfig),
    /// Built-in `spanish` language analyzer.
    Spanish(LanguageAnalyzerConfig),
    /// Built-in `swedish` language analyzer.
    Swedish(LanguageAnalyzerConfig),
    /// Built-in `thai` language analyzer.
    Thai(LanguageAnalyzerConfig),
    /// Built-in `turkish` language analyzer.
    Turkish(LanguageAnalyzerConfig),
}

/// Structured index `settings.analysis` section registered atomically into [`AnalyzerRegistry`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct IndexAnalysisSettings {
    /// Named custom character filters.
    #[serde(default)]
    pub char_filter: BTreeMap<String, ComponentConfig>,
    /// Named custom tokenizers.
    #[serde(default)]
    pub tokenizer: BTreeMap<String, ComponentConfig>,
    /// Named custom token filters.
    #[serde(default)]
    pub filter: BTreeMap<String, ComponentConfig>,
    /// Named custom or overridden built-in analyzers.
    #[serde(default)]
    pub analyzer: BTreeMap<String, AnalyzerConfig>,
    /// Named normalizers (keyword tokenizer with normalizing filters only).
    #[serde(default)]
    pub normalizer: BTreeMap<String, NormalizerConfig>,
}

/// A custom normalizer definition.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NormalizerConfig {
    /// Char filters applied before the keyword tokenizer.
    #[serde(default)]
    pub char_filter: Vec<String>,
    /// Token filters, each of which must support normalization.
    #[serde(default)]
    pub filter: Vec<String>,
}

/// Analyzer types accepted in `settings.analysis.analyzer`.
const ANALYZER_TYPES: &[&str] = &[
    "custom",
    "standard",
    "simple",
    "whitespace",
    "keyword",
    "stop",
    "pattern",
    "fingerprint",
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

/// Token filter types that may be used in a normalizer.
const NORMALIZING_FILTERS: &[&str] = &[
    "asciifolding",
    "decimal_digit",
    "sorani_normalization",
    "truncate",
    "elision",
    "indic_normalization",
    "cjk_width",
    "scandinavian_normalization",
    "uppercase",
    "hindi_normalization",
    "trim",
    "lowercase",
    "german_normalization",
    "serbian_normalization",
    "scandinavian_folding",
    "arabic_normalization",
    "persian_normalization",
    "bengali_normalization",
];

struct BuiltTokenizer {
    tokenizer: Box<dyn Tokenizer + Send + Sync>,
    implicit_filter: Option<Box<dyn TokenFilter + Send + Sync>>,
}

type InternalTokenizerFactory =
    Arc<dyn Fn(&Map<String, Value>) -> QuorixResult<BuiltTokenizer> + Send + Sync>;

#[derive(Debug, Clone)]
enum AnalyzerExplainMeta {
    BuiltIn {
        name: String,
    },
    Custom {
        char_filter_names: Vec<String>,
        tokenizer_name: String,
        implicit_lowercase: bool,
        token_filter_names: Vec<String>,
        /// Per token filter: whether it carries a keyword attribute (stemmers and markers).
        token_filter_kinds: Vec<bool>,
    },
}

#[derive(Clone)]
struct AnalyzerEntry {
    analyzer: Arc<Analyzer>,
    position_increment_gap: u32,
    position_offset_gap: u32,
    explain_meta: AnalyzerExplainMeta,
}

/// Extensible thread-safe registry of char filters, tokenizers, token filters, and analyzers.
#[derive(Clone)]
pub struct AnalyzerRegistry {
    analysis_version: u32,
    char_filter_factories: BTreeMap<String, CharFilterFactory>,
    tokenizer_factories: BTreeMap<String, InternalTokenizerFactory>,
    token_filter_factories: BTreeMap<String, TokenFilterFactory>,
    named_char_filters: BTreeMap<String, ComponentConfig>,
    named_tokenizers: BTreeMap<String, ComponentConfig>,
    named_token_filters: BTreeMap<String, ComponentConfig>,
    analyzers: BTreeMap<String, AnalyzerEntry>,
    normalizers: BTreeMap<String, AnalyzerEntry>,
    default_overridden: bool,
}

impl fmt::Debug for AnalyzerRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<&str> = self.analyzers.keys().map(String::as_str).collect();
        f.debug_struct("AnalyzerRegistry")
            .field("analyzers", &names)
            .field("default_overridden", &self.default_overridden)
            .finish_non_exhaustive()
    }
}

impl Default for AnalyzerRegistry {
    fn default() -> Self {
        Self::with_builtins()
    }
}

impl AnalyzerRegistry {
    /// Returns a process-wide shared registry containing all built-in components and analyzers.
    #[must_use]
    pub fn shared_builtins() -> Arc<Self> {
        static BUILTINS: std::sync::LazyLock<Arc<AnalyzerRegistry>> =
            std::sync::LazyLock::new(|| Arc::new(AnalyzerRegistry::with_builtins()));
        Arc::clone(&BUILTINS)
    }

    /// Returns the shared built-in `"standard"` analyzer without rebuilding the full registry.
    #[must_use]
    pub fn default_standard_analyzer() -> Arc<Analyzer> {
        static STANDARD: std::sync::LazyLock<Arc<Analyzer>> = std::sync::LazyLock::new(|| {
            AnalyzerRegistry::shared_builtins()
                .get("standard")
                .expect("built-in standard analyzer must exist")
        });
        Arc::clone(&STANDARD)
    }

    /// Creates a registry pre-populated with all built-in components and analyzers
    /// (`standard`, `simple`, `whitespace`, `keyword`, `stop`, and `default` -> `standard`).
    #[must_use]
    pub fn with_builtins() -> Self {
        Self::with_builtins_version(crate::CURRENT_ANALYSIS_VERSION)
    }

    /// Creates a built-in registry for the given index analysis version (`1` for legacy `< 1.3.1`
    /// indices, `2` for indices created from `1.3.1` on and global `/_analyze`).
    #[must_use]
    pub fn with_builtins_version(analysis_version: u32) -> Self {
        let mut registry = Self {
            analysis_version,
            char_filter_factories: BTreeMap::new(),
            tokenizer_factories: BTreeMap::new(),
            token_filter_factories: BTreeMap::new(),
            named_char_filters: BTreeMap::new(),
            named_tokenizers: BTreeMap::new(),
            named_token_filters: BTreeMap::new(),
            analyzers: BTreeMap::new(),
            normalizers: BTreeMap::new(),
            default_overridden: false,
        };
        registry.register_builtin_factories();
        registry.register_extra_token_filters();
        registry.register_builtin_analyzers();
        // `chinese` is the standard analyzer with English stop words
        let _ = registry.register_analyzer_config(
            "chinese",
            &AnalyzerConfig::Standard {
                max_token_length: None,
                stopwords: Some(StopWordsConfig::Named("_english_".to_owned())),
                position_increment_gap: None,
            },
        );
        registry
    }

    /// Returns the index analysis version configured on this registry.
    #[must_use]
    pub const fn analysis_version(&self) -> u32 {
        self.analysis_version
    }

    fn register_builtin_factories(&mut self) {
        let version = self.analysis_version;
        self.register_char_filter_factory(
            "html_strip",
            Arc::new(move |params| build_html_strip_char_filter(params, version)),
        );
        self.register_char_filter_factory("mapping", Arc::new(build_mapping_char_filter));
        self.register_char_filter_factory(
            "pattern_replace",
            Arc::new(move |params| build_pattern_replace_char_filter(params, version)),
        );
        self.register_char_filter_factory("char_replace", Arc::new(build_char_replace_filter));
        self.register_char_filter_factory(
            "zero_width_spaces",
            Arc::new(|_params| Ok(Box::new(ZeroWidthSpacesCharFilter::new()))),
        );

        self.tokenizer_factories.insert(
            "standard".to_owned(),
            Arc::new(|params| {
                let max_len = parse_max_token_length_param(params, "standard tokenizer")?;
                Ok(BuiltTokenizer {
                    tokenizer: Box::new(StandardTokenizer::with_max_token_length(max_len)),
                    implicit_filter: None,
                })
            }),
        );
        self.tokenizer_factories.insert(
            "whitespace".to_owned(),
            Arc::new(|params| {
                let max_len = parse_max_token_length_param(params, "whitespace tokenizer")?;
                Ok(BuiltTokenizer {
                    tokenizer: Box::new(WhitespaceTokenizer::try_with_max_token_length(max_len)?),
                    implicit_filter: None,
                })
            }),
        );
        self.tokenizer_factories.insert(
            "keyword".to_owned(),
            Arc::new(|params| {
                let buffer_size = parse_buffer_size_param(params, "keyword tokenizer")?;
                Ok(BuiltTokenizer {
                    tokenizer: Box::new(KeywordTokenizer::try_with_buffer_size(buffer_size)?),
                    implicit_filter: None,
                })
            }),
        );
        self.tokenizer_factories.insert(
            "letter".to_owned(),
            Arc::new(|params| {
                let max_len = parse_max_token_length_param(params, "letter tokenizer")?;
                Ok(BuiltTokenizer {
                    tokenizer: Box::new(LetterTokenizer::try_with_max_token_length(max_len)?),
                    implicit_filter: None,
                })
            }),
        );
        self.tokenizer_factories.insert(
            "lowercase".to_owned(),
            Arc::new(|params| {
                let max_len = parse_max_token_length_param(params, "lowercase tokenizer")?;
                Ok(BuiltTokenizer {
                    tokenizer: Box::new(LetterTokenizer::try_with_max_token_length(max_len)?),
                    implicit_filter: Some(Box::new(IcuLowercaseFilter::root())),
                })
            }),
        );
        self.tokenizer_factories.insert(
            "uax_url_email".to_owned(),
            Arc::new(move |params| {
                let max_len = parse_max_token_length_param(params, "uax_url_email tokenizer")?;
                Ok(BuiltTokenizer {
                    tokenizer: Box::new(UaxUrlEmailTokenizer::try_with_max_token_length_version(
                        max_len, version,
                    )?),
                    implicit_filter: None,
                })
            }),
        );
        self.tokenizer_factories.insert(
            "classic".to_owned(),
            Arc::new(|params| {
                let max_len = parse_max_token_length_param(params, "classic tokenizer")?;
                Ok(BuiltTokenizer {
                    tokenizer: Box::new(ClassicTokenizer::try_with_max_token_length(max_len)?),
                    implicit_filter: None,
                })
            }),
        );
        self.tokenizer_factories.insert(
            "thai".to_owned(),
            Arc::new(|_params| {
                Ok(BuiltTokenizer {
                    tokenizer: Box::new(ThaiTokenizer::new()),
                    implicit_filter: None,
                })
            }),
        );
        self.tokenizer_factories
            .insert("ngram".to_owned(), Arc::new(build_ngram_tokenizer));
        self.tokenizer_factories.insert(
            "edge_ngram".to_owned(),
            Arc::new(build_edge_ngram_tokenizer),
        );
        self.tokenizer_factories
            .insert("pattern".to_owned(), Arc::new(build_pattern_tokenizer));
        self.tokenizer_factories.insert(
            "simple_pattern".to_owned(),
            Arc::new(build_simple_pattern_tokenizer),
        );
        self.tokenizer_factories.insert(
            "simple_pattern_split".to_owned(),
            Arc::new(build_simple_pattern_split_tokenizer),
        );
        self.tokenizer_factories.insert(
            "path_hierarchy".to_owned(),
            Arc::new(build_path_hierarchy_tokenizer),
        );
        self.tokenizer_factories.insert(
            "PathHierarchy".to_owned(),
            Arc::new(build_path_hierarchy_tokenizer),
        );
        self.tokenizer_factories.insert(
            "char_group".to_owned(),
            Arc::new(build_char_group_tokenizer),
        );
        self.tokenizer_factories.insert(
            "icu_tokenizer".to_owned(),
            Arc::new(|_params| {
                Ok(BuiltTokenizer {
                    tokenizer: Box::new(IcuTokenizer::new()),
                    implicit_filter: None,
                })
            }),
        );
        self.tokenizer_factories.insert(
            "bert-uncased".to_owned(),
            Arc::new(|_params| {
                Ok(BuiltTokenizer {
                    tokenizer: Box::new(WordPieceTokenizer::new(WordPieceModel::BertUncased)),
                    implicit_filter: None,
                })
            }),
        );
        self.tokenizer_factories.insert(
            "mbert-uncased".to_owned(),
            Arc::new(|_params| {
                Ok(BuiltTokenizer {
                    tokenizer: Box::new(WordPieceTokenizer::new(WordPieceModel::MbertUncased)),
                    implicit_filter: None,
                })
            }),
        );

        self.register_token_filter_factory("lowercase", Arc::new(build_lowercase_token_filter));
        self.register_token_filter_factory(
            "turkish_lowercase",
            Arc::new(|_params| Ok(Box::new(IcuLowercaseFilter::turkish()))),
        );
        self.register_token_filter_factory(
            "asciifolding",
            Arc::new(build_asciifolding_token_filter),
        );
        self.register_token_filter_factory("snowball", Arc::new(build_snowball_token_filter));
        self.register_token_filter_factory("stop", Arc::new(build_stop_token_filter));

        // token filters (all 38+ OpenSearch 3.10.1 token filters)
        self.register_token_filter_factory(
            "porter_stem",
            Arc::new(|_params| Ok(Box::new(PorterStemFilter::new()))),
        );
        self.register_token_filter_factory(
            "kstem",
            Arc::new(|_params| Ok(Box::new(KStemFilter::new()))),
        );
        self.register_token_filter_factory("stemmer", Arc::new(build_stemmer_token_filter));
        self.register_token_filter_factory(
            "stemmer_override",
            Arc::new(build_stemmer_override_token_filter),
        );
        self.register_token_filter_factory("synonym", Arc::new(build_synonym_token_filter));
        self.register_token_filter_factory(
            "synonym_graph",
            Arc::new(build_synonym_graph_token_filter),
        );
        self.register_token_filter_factory("ngram", Arc::new(build_ngram_token_filter));
        self.register_token_filter_factory("edge_ngram", Arc::new(build_edge_ngram_token_filter));
        self.register_token_filter_factory("shingle", Arc::new(build_shingle_token_filter));
        self.register_token_filter_factory(
            "truncate",
            Arc::new(move |params| build_truncate_token_filter(params, version)),
        );
        self.register_token_filter_factory(
            "length",
            Arc::new(move |params| build_length_token_filter(params, version)),
        );
        self.register_token_filter_factory("limit", Arc::new(build_limit_token_filter));
        self.register_token_filter_factory("unique", Arc::new(build_unique_token_filter));
        self.register_token_filter_factory(
            "reverse",
            Arc::new(|_params| Ok(Box::new(ReverseStringFilter::new()))),
        );
        self.register_token_filter_factory(
            "trim",
            Arc::new(|_params| Ok(Box::new(TrimFilter::new()))),
        );
        self.register_token_filter_factory("elision", Arc::new(build_elision_token_filter));
        self.register_token_filter_factory(
            "apostrophe",
            Arc::new(|_params| Ok(Box::new(ApostropheFilter::new()))),
        );
        self.register_token_filter_factory(
            "cjk_width",
            Arc::new(|_params| Ok(Box::new(CjkWidthFilter::new()))),
        );
        self.register_token_filter_factory("cjk_bigram", Arc::new(build_cjk_bigram_token_filter));
        self.register_token_filter_factory(
            "decimal_digit",
            Arc::new(|_params| Ok(Box::new(DecimalDigitFilter::new()))),
        );
        self.register_token_filter_factory("keep", Arc::new(build_keep_token_filter));
        self.register_token_filter_factory("keep_types", Arc::new(build_keep_types_token_filter));
        self.register_token_filter_factory(
            "keyword_marker",
            Arc::new(build_keyword_marker_token_filter),
        );
        self.register_token_filter_factory(
            "keyword_repeat",
            Arc::new(|_params| Ok(Box::new(KeywordRepeatFilter::new()))),
        );
        self.register_token_filter_factory(
            "pattern_capture",
            Arc::new(build_pattern_capture_token_filter),
        );
        self.register_token_filter_factory(
            "pattern_replace",
            Arc::new(build_pattern_replace_token_filter),
        );
        self.register_token_filter_factory("phonetic", Arc::new(build_phonetic_token_filter));
        self.register_token_filter_factory(
            "predicate_token_filter",
            Arc::new(build_predicate_token_filter),
        );
        self.register_token_filter_factory(
            "remove_duplicates",
            Arc::new(|_params| Ok(Box::new(RemoveDuplicatesTokenFilter::new()))),
        );
        self.register_token_filter_factory(
            "word_delimiter",
            Arc::new(build_word_delimiter_token_filter),
        );
        self.register_token_filter_factory(
            "word_delimiter_graph",
            Arc::new(build_word_delimiter_graph_token_filter),
        );
        self.register_token_filter_factory(
            "flatten_graph",
            Arc::new(|_params| Ok(Box::new(FlattenGraphFilter::new()))),
        );
        self.register_token_filter_factory(
            "icu_normalizer",
            Arc::new(build_icu_normalizer_token_filter),
        );
        self.register_token_filter_factory("icu_folding", Arc::new(build_icu_folding_token_filter));
        self.register_token_filter_factory(
            "icu_transform",
            Arc::new(build_icu_transform_token_filter),
        );
        // Language normalizers & fingerprint stream filter
        self.register_token_filter_factory(
            "arabic_normalization",
            Arc::new(|_params| Ok(Box::new(ArabicNormalizationFilter::new()))),
        );
        self.register_token_filter_factory(
            "persian_normalization",
            Arc::new(|_params| Ok(Box::new(PersianNormalizationFilter::new()))),
        );
        self.register_token_filter_factory(
            "indic_normalization",
            Arc::new(|_params| {
                Ok(Box::new(BufferStemFilter::new(
                    lucene_stem::indic_normalize,
                )))
            }),
        );
        self.register_token_filter_factory(
            "hindi_normalization",
            Arc::new(|_params| {
                Ok(Box::new(BufferStemFilter::new(
                    lucene_stem::hindi_normalize,
                )))
            }),
        );
        self.register_token_filter_factory(
            "bengali_normalization",
            Arc::new(|_params| {
                Ok(Box::new(BufferStemFilter::new(
                    lucene_stem::bengali_normalize,
                )))
            }),
        );
        self.register_token_filter_factory(
            "sorani_normalization",
            Arc::new(|_params| Ok(Box::new(SoraniNormalizationFilter::new()))),
        );
        self.register_token_filter_factory(
            "german_normalization",
            Arc::new(|_params| Ok(Box::new(GermanNormalizationFilter::new()))),
        );
        self.register_token_filter_factory(
            "fingerprint",
            Arc::new(|params| {
                let sep = parse_str_param(params, "separator", "fingerprint filter")?
                    .unwrap_or(DEFAULT_FINGERPRINT_SEPARATOR);
                let max_output_size = parse_usize_param(
                    params,
                    "max_output_size",
                    DEFAULT_FINGERPRINT_MAX_OUTPUT_SIZE,
                    "fingerprint filter",
                )?;
                Ok(Box::new(FingerprintFilter::new(sep, max_output_size)))
            }),
        );
    }

    fn register_extra_token_filters(&mut self) {
        let simple: [(&str, FilterMaker); 7] = [
            ("uppercase", || Box::new(UppercaseFilter)),
            ("classic", || Box::new(ClassicTokenFilter)),
            ("scandinavian_folding", || {
                Box::new(ScandinavianFoldingFilter)
            }),
            ("scandinavian_normalization", || {
                Box::new(ScandinavianNormalizationFilter)
            }),
            ("serbian_normalization", || {
                Box::new(SerbianNormalizationFilter)
            }),
            ("type_as_payload", || Box::new(TypeAsPayloadFilter)),
            ("persian_stem", || {
                Box::new(BufferStemFilter::new(lucene_stem::persian_stem))
            }),
        ];
        for (name, make) in simple {
            self.register_token_filter_factory(name, Arc::new(move |_params| Ok(make())));
        }
        let buffer: [(&str, BufferStemFn); 2] = [
            ("arabic_stem", lucene_stem::arabic_stem),
            ("czech_stem", lucene_stem::czech_stem),
        ];
        for (name, stem) in buffer {
            self.register_token_filter_factory(
                name,
                Arc::new(move |_params| Ok(Box::new(BufferStemFilter::new(stem)))),
            );
        }
        self.register_token_filter_factory(
            "brazilian_stem",
            Arc::new(|_params| Ok(Box::new(StrStemFilter::new(lucene_stem::brazilian_stem)))),
        );
        for (name, lang) in [
            ("dutch_stem", SnowballLanguage::Dutch),
            ("french_stem", SnowballLanguage::French),
            ("russian_stem", SnowballLanguage::Russian),
        ] {
            self.register_token_filter_factory(
                name,
                Arc::new(move |_params| Ok(Box::new(SnowballStemmerFilter::new(lang)))),
            );
        }
        self.register_token_filter_factory(
            "german_stem",
            Arc::new(|_params| Ok(Box::new(StemmerFilter::german_classic()))),
        );
        self.register_token_filter_factory("common_grams", Arc::new(build_common_grams_filter));
        self.register_token_filter_factory(
            "dictionary_decompounder",
            Arc::new(build_dictionary_decompounder),
        );
        self.register_token_filter_factory(
            "hyphenation_decompounder",
            Arc::new(|params| {
                let has_words = params.contains_key("word_list")
                    || params.contains_key("word_list_path");
                if !has_words {
                    return Err(QuorixError::IllegalArgument {
                        reason: "word_list must be provided for [__anonymous__hyphenation_decompounder], either as a path to a file, or directly".to_owned(),
                    });
                }
                if !params.contains_key("hyphenation_patterns_path") {
                    return Err(QuorixError::IllegalArgument {
                        reason: "hyphenation_patterns_path is a required setting.".to_owned(),
                    });
                }
                Err(QuorixError::IllegalArgument {
                    reason: "hyphenation pattern files are not available".to_owned(),
                })
            }),
        );
        self.register_token_filter_factory("min_hash", Arc::new(build_min_hash_filter));
        self.register_token_filter_factory(
            "delimited_payload",
            Arc::new(|params| {
                let delimiter = delimiter_param(params, "delimited_payload filter")?.unwrap_or('|');
                Ok(Box::new(DelimitedPayloadFilter::new(delimiter)))
            }),
        );
        self.register_token_filter_factory(
            "delimited_term_freq",
            Arc::new(|params| {
                let delimiter =
                    delimiter_param(params, "delimited_term_freq filter")?.unwrap_or('|');
                Ok(Box::new(DelimitedTermFreqFilter::new(delimiter)))
            }),
        );
    }

    fn register_builtin_analyzers(&mut self) {
        let standard = Arc::new(
            Analyzer::builder(StandardTokenizer::new())
                .token_filter(IcuLowercaseFilter::root())
                .build(),
        );
        self.analyzers.insert(
            "standard".to_owned(),
            AnalyzerEntry {
                analyzer: Arc::clone(&standard),
                position_increment_gap: 0,
                position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                explain_meta: AnalyzerExplainMeta::BuiltIn {
                    name: "standard".to_owned(),
                },
            },
        );
        self.analyzers.insert(
            "default".to_owned(),
            AnalyzerEntry {
                analyzer: standard,
                position_increment_gap: 0,
                position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                explain_meta: AnalyzerExplainMeta::BuiltIn {
                    name: "standard".to_owned(),
                },
            },
        );
        for (name, model) in [
            ("bert-uncased", WordPieceModel::BertUncased),
            ("mbert-uncased", WordPieceModel::MbertUncased),
        ] {
            self.analyzers.insert(
                name.to_owned(),
                AnalyzerEntry {
                    analyzer: Arc::new(Analyzer::from_tokenizer(WordPieceTokenizer::new(model))),
                    position_increment_gap: 0,
                    position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                    explain_meta: AnalyzerExplainMeta::BuiltIn {
                        name: name.to_owned(),
                    },
                },
            );
        }
        self.analyzers.insert(
            "simple".to_owned(),
            AnalyzerEntry {
                analyzer: Arc::new(
                    Analyzer::builder(LetterTokenizer::new())
                        .token_filter(IcuLowercaseFilter::root())
                        .build(),
                ),
                position_increment_gap: DEFAULT_POSITION_INCREMENT_GAP,
                position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                explain_meta: AnalyzerExplainMeta::BuiltIn {
                    name: "simple".to_owned(),
                },
            },
        );
        self.analyzers.insert(
            "whitespace".to_owned(),
            AnalyzerEntry {
                analyzer: Arc::new(Analyzer::from_tokenizer(WhitespaceTokenizer::new())),
                position_increment_gap: DEFAULT_POSITION_INCREMENT_GAP,
                position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                explain_meta: AnalyzerExplainMeta::BuiltIn {
                    name: "whitespace".to_owned(),
                },
            },
        );
        self.analyzers.insert(
            "keyword".to_owned(),
            AnalyzerEntry {
                analyzer: Arc::new(Analyzer::from_tokenizer(KeywordTokenizer::new())),
                position_increment_gap: DEFAULT_POSITION_INCREMENT_GAP,
                position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                explain_meta: AnalyzerExplainMeta::BuiltIn {
                    name: "keyword".to_owned(),
                },
            },
        );
        self.analyzers.insert(
            "stop".to_owned(),
            AnalyzerEntry {
                analyzer: Arc::new(
                    Analyzer::builder(LetterTokenizer::new())
                        .token_filter(IcuLowercaseFilter::root())
                        .token_filter(StopWordFilter::new(ENGLISH_STOP_WORDS.iter().copied()))
                        .build(),
                ),
                position_increment_gap: DEFAULT_POSITION_INCREMENT_GAP,
                position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                explain_meta: AnalyzerExplainMeta::BuiltIn {
                    name: "stop".to_owned(),
                },
            },
        );
        let pattern = build_pattern_analyzer(PatternTokenizer::DEFAULT_PATTERN, None, true, vec![])
            .expect("default pattern analyzer must compile");
        self.analyzers.insert(
            "pattern".to_owned(),
            AnalyzerEntry {
                analyzer: Arc::new(pattern),
                position_increment_gap: DEFAULT_POSITION_INCREMENT_GAP,
                position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                explain_meta: AnalyzerExplainMeta::BuiltIn {
                    name: "pattern".to_owned(),
                },
            },
        );
        let fingerprint = build_fingerprint_analyzer(
            DEFAULT_FINGERPRINT_SEPARATOR,
            DEFAULT_FINGERPRINT_MAX_OUTPUT_SIZE,
            vec![],
        );
        self.analyzers.insert(
            "fingerprint".to_owned(),
            AnalyzerEntry {
                analyzer: Arc::new(fingerprint),
                position_increment_gap: DEFAULT_POSITION_INCREMENT_GAP,
                position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                explain_meta: AnalyzerExplainMeta::BuiltIn {
                    name: "fingerprint".to_owned(),
                },
            },
        );
        self.analyzers.insert(
            "classic".to_owned(),
            AnalyzerEntry {
                analyzer: Arc::new(
                    Analyzer::builder(ClassicTokenizer::new())
                        .token_filter(IcuLowercaseFilter::root())
                        .token_filter(StopWordFilter::new(ENGLISH_STOP_WORDS.iter().copied()))
                        .build(),
                ),
                position_increment_gap: DEFAULT_POSITION_INCREMENT_GAP,
                position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                explain_meta: AnalyzerExplainMeta::BuiltIn {
                    name: "classic".to_owned(),
                },
            },
        );
        self.analyzers.insert(
            "snowball".to_owned(),
            AnalyzerEntry {
                analyzer: Arc::new(
                    Analyzer::builder(StandardTokenizer::new())
                        .token_filter(IcuLowercaseFilter::root())
                        .token_filter(StopWordFilter::new(ENGLISH_STOP_WORDS.iter().copied()))
                        .token_filter(SnowballStemmerFilter::new(SnowballLanguage::English))
                        .build(),
                ),
                position_increment_gap: DEFAULT_POSITION_INCREMENT_GAP,
                position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                explain_meta: AnalyzerExplainMeta::BuiltIn {
                    name: "snowball".to_owned(),
                },
            },
        );
        for &lang in BUILTIN_LANGUAGE_ANALYZERS {
            let sw: Vec<String> = default_stop_words_for_language(lang, ENGLISH_STOP_WORDS)
                .iter()
                .map(|w| (*w).to_owned())
                .collect();
            let analyzer = build_language_analyzer(lang, sw, &[])
                .expect("built-in language analyzer must compile");
            self.analyzers.insert(
                lang.to_owned(),
                AnalyzerEntry {
                    analyzer: Arc::new(analyzer),
                    position_increment_gap: DEFAULT_POSITION_INCREMENT_GAP,
                    position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                    explain_meta: AnalyzerExplainMeta::BuiltIn {
                        name: lang.to_owned(),
                    },
                },
            );
        }
    }

    /// Registers a runtime extension factory for character filters (for example `html_strip`).
    pub fn register_char_filter_factory(
        &mut self,
        name: impl Into<String>,
        factory: CharFilterFactory,
    ) {
        self.char_filter_factories.insert(name.into(), factory);
    }

    /// Registers a runtime extension factory for tokenizers.
    pub fn register_tokenizer_factory(
        &mut self,
        name: impl Into<String>,
        factory: TokenizerFactory,
    ) {
        self.tokenizer_factories.insert(
            name.into(),
            Arc::new(move |params| {
                Ok(BuiltTokenizer {
                    tokenizer: factory(params)?,
                    implicit_filter: None,
                })
            }),
        );
    }

    /// Registers a runtime extension factory for token filters (for example `turkish_lowercase`,
    /// `asciifolding`, or `snowball`).
    pub fn register_token_filter_factory(
        &mut self,
        name: impl Into<String>,
        factory: TokenFilterFactory,
    ) {
        self.token_filter_factories.insert(name.into(), factory);
    }

    /// Registers a pre-built analyzer under `name` using [`DEFAULT_POSITION_INCREMENT_GAP`].
    pub fn register_analyzer(&mut self, name: impl Into<String>, analyzer: Arc<Analyzer>) {
        self.register_analyzer_with_gap(name, analyzer, DEFAULT_POSITION_INCREMENT_GAP);
    }

    /// Registers a pre-built analyzer under `name` with an explicit `position_increment_gap`.
    pub fn register_analyzer_with_gap(
        &mut self,
        name: impl Into<String>,
        analyzer: Arc<Analyzer>,
        position_increment_gap: u32,
    ) {
        let name = name.into();
        if name == "default" {
            self.default_overridden = true;
        }
        self.analyzers.insert(
            name.clone(),
            AnalyzerEntry {
                analyzer,
                position_increment_gap,
                position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                explain_meta: AnalyzerExplainMeta::BuiltIn { name },
            },
        );
    }

    /// Validates and registers a named char filter configuration for reuse by custom analyzers.
    pub fn register_char_filter_config(
        &mut self,
        name: impl Into<String>,
        config: ComponentConfig,
    ) -> QuorixResult<()> {
        let name = name.into();
        if !self
            .char_filter_factories
            .contains_key(&config.component_type)
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Unknown char_filter type [{}] for [{name}]",
                    config.component_type
                ),
            });
        }
        let _ = self.instantiate_char_filter(&config.component_type, &config.params)?;
        self.named_char_filters.insert(name, config);
        Ok(())
    }

    /// Validates and registers a named tokenizer configuration for reuse by custom analyzers.
    pub fn register_tokenizer_config(
        &mut self,
        name: impl Into<String>,
        config: ComponentConfig,
    ) -> QuorixResult<()> {
        let name = name.into();
        if !self
            .tokenizer_factories
            .contains_key(&config.component_type)
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Unknown tokenizer type [{}] for [{name}]",
                    config.component_type
                ),
            });
        }
        let _ = self.instantiate_tokenizer(&config.component_type, &config.params)?;
        self.named_tokenizers.insert(name, config);
        Ok(())
    }

    /// Validates and registers a named token filter configuration for reuse by custom analyzers.
    pub fn register_token_filter_config(
        &mut self,
        name: impl Into<String>,
        config: ComponentConfig,
    ) -> QuorixResult<()> {
        let name = name.into();
        if !matches!(config.component_type.as_str(), "condition" | "multiplexer") {
            if !self
                .token_filter_factories
                .contains_key(&config.component_type)
            {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "Unknown filter type [{}] for [{name}]",
                        config.component_type
                    ),
                });
            }
            let _ = self.instantiate_token_filter(&config.component_type, &config.params)?;
        }
        self.named_token_filters.insert(name, config);
        Ok(())
    }

    /// Validates, builds, and registers a custom analyzer from `config`.
    pub fn register_custom_analyzer(
        &mut self,
        name: impl Into<String>,
        config: &CustomAnalyzerConfig,
    ) -> QuorixResult<Arc<Analyzer>> {
        let name = name.into();
        let entry = self.build_custom_analyzer_entry(config)?;
        let analyzer = Arc::clone(&entry.analyzer);
        if name == "default" {
            self.default_overridden = true;
        }
        self.analyzers.insert(name, entry);
        Ok(analyzer)
    }

    /// Validates, builds, and registers a custom or overridden built-in analyzer from `config`.
    pub fn register_analyzer_config(
        &mut self,
        name: impl Into<String>,
        config: &AnalyzerConfig,
    ) -> QuorixResult<Arc<Analyzer>> {
        let name = name.into();
        let entry = match config {
            AnalyzerConfig::Custom(custom) => self.build_custom_analyzer_entry(custom)?,
            AnalyzerConfig::Standard {
                max_token_length,
                stopwords,
                position_increment_gap,
            } => {
                let max_len = match max_token_length {
                    Some(v) => validate_max_token_length(*v)?,
                    None => DEFAULT_MAX_TOKEN_LENGTH,
                };
                let mut builder =
                    Analyzer::builder(StandardTokenizer::with_max_token_length(max_len))
                        .token_filter(IcuLowercaseFilter::root());
                if let Some(sw) = stopwords {
                    let words = resolve_stop_words(sw)?;
                    if !words.is_empty() {
                        builder = builder.token_filter(StopWordFilter::new(words));
                    }
                }
                AnalyzerEntry {
                    analyzer: Arc::new(builder.build()),
                    position_increment_gap: position_increment_gap
                        .unwrap_or(DEFAULT_POSITION_INCREMENT_GAP),
                    position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                    explain_meta: AnalyzerExplainMeta::BuiltIn { name: name.clone() },
                }
            }
            AnalyzerConfig::Simple {
                max_token_length,
                position_increment_gap,
            } => {
                let max_len = match max_token_length {
                    Some(v) => validate_max_token_length(*v)?,
                    None => DEFAULT_MAX_TOKEN_LENGTH,
                };
                AnalyzerEntry {
                    analyzer: Arc::new(
                        Analyzer::builder(LetterTokenizer::try_with_max_token_length(max_len)?)
                            .token_filter(IcuLowercaseFilter::root())
                            .build(),
                    ),
                    position_increment_gap: position_increment_gap
                        .unwrap_or(DEFAULT_POSITION_INCREMENT_GAP),
                    position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                    explain_meta: AnalyzerExplainMeta::BuiltIn { name: name.clone() },
                }
            }
            AnalyzerConfig::Whitespace {
                max_token_length,
                position_increment_gap,
            } => {
                let max_len = match max_token_length {
                    Some(v) => validate_max_token_length(*v)?,
                    None => DEFAULT_MAX_TOKEN_LENGTH,
                };
                AnalyzerEntry {
                    analyzer: Arc::new(Analyzer::from_tokenizer(
                        WhitespaceTokenizer::try_with_max_token_length(max_len)?,
                    )),
                    position_increment_gap: position_increment_gap
                        .unwrap_or(DEFAULT_POSITION_INCREMENT_GAP),
                    position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                    explain_meta: AnalyzerExplainMeta::BuiltIn { name: name.clone() },
                }
            }
            AnalyzerConfig::Keyword {
                buffer_size,
                position_increment_gap,
            } => {
                let size = match buffer_size {
                    Some(v) => validate_buffer_size(*v)?,
                    None => DEFAULT_KEYWORD_BUFFER_SIZE,
                };
                AnalyzerEntry {
                    analyzer: Arc::new(Analyzer::from_tokenizer(
                        KeywordTokenizer::try_with_buffer_size(size)?,
                    )),
                    position_increment_gap: position_increment_gap
                        .unwrap_or(DEFAULT_POSITION_INCREMENT_GAP),
                    position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                    explain_meta: AnalyzerExplainMeta::BuiltIn { name: name.clone() },
                }
            }
            AnalyzerConfig::Stop {
                max_token_length,
                stopwords,
                stopwords_path,
                position_increment_gap,
            } => {
                let max_len = match max_token_length {
                    Some(v) => validate_max_token_length(*v)?,
                    None => DEFAULT_MAX_TOKEN_LENGTH,
                };
                let words = resolve_stopwords_or_path(
                    stopwords.as_ref(),
                    stopwords_path.as_deref(),
                    ENGLISH_STOP_WORDS,
                )?;
                let mut builder =
                    Analyzer::builder(LetterTokenizer::try_with_max_token_length(max_len)?)
                        .token_filter(IcuLowercaseFilter::root());
                if !words.is_empty() {
                    builder = builder.token_filter(StopWordFilter::new(words));
                }
                AnalyzerEntry {
                    analyzer: Arc::new(builder.build()),
                    position_increment_gap: position_increment_gap
                        .unwrap_or(DEFAULT_POSITION_INCREMENT_GAP),
                    position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                    explain_meta: AnalyzerExplainMeta::BuiltIn { name: name.clone() },
                }
            }
            AnalyzerConfig::Pattern {
                pattern,
                flags,
                lowercase,
                stopwords,
                stopwords_path,
                position_increment_gap,
            } => {
                let pat = pattern
                    .as_deref()
                    .unwrap_or(PatternTokenizer::DEFAULT_PATTERN);
                let lc = lowercase.unwrap_or(true);
                let words =
                    resolve_stopwords_or_path(stopwords.as_ref(), stopwords_path.as_deref(), &[])?;
                let analyzer = build_pattern_analyzer(pat, flags.as_deref(), lc, words)?;
                AnalyzerEntry {
                    analyzer: Arc::new(analyzer),
                    position_increment_gap: position_increment_gap
                        .unwrap_or(DEFAULT_POSITION_INCREMENT_GAP),
                    position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                    explain_meta: AnalyzerExplainMeta::BuiltIn { name: name.clone() },
                }
            }
            AnalyzerConfig::Fingerprint {
                separator,
                max_output_size,
                stopwords,
                stopwords_path,
                position_increment_gap,
            } => {
                let sep = separator
                    .as_deref()
                    .unwrap_or(DEFAULT_FINGERPRINT_SEPARATOR);
                let max_out = max_output_size.unwrap_or(DEFAULT_FINGERPRINT_MAX_OUTPUT_SIZE);
                let words =
                    resolve_stopwords_or_path(stopwords.as_ref(), stopwords_path.as_deref(), &[])?;
                let analyzer = build_fingerprint_analyzer(sep, max_out, words);
                AnalyzerEntry {
                    analyzer: Arc::new(analyzer),
                    position_increment_gap: position_increment_gap
                        .unwrap_or(DEFAULT_POSITION_INCREMENT_GAP),
                    position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                    explain_meta: AnalyzerExplainMeta::BuiltIn { name: name.clone() },
                }
            }
            lang_cfg => {
                let (lang, cfg) = match lang_cfg {
                    AnalyzerConfig::Arabic(c) => ("arabic", c),
                    AnalyzerConfig::Armenian(c) => ("armenian", c),
                    AnalyzerConfig::Basque(c) => ("basque", c),
                    AnalyzerConfig::Bengali(c) => ("bengali", c),
                    AnalyzerConfig::Brazilian(c) => ("brazilian", c),
                    AnalyzerConfig::Bulgarian(c) => ("bulgarian", c),
                    AnalyzerConfig::Catalan(c) => ("catalan", c),
                    AnalyzerConfig::Cjk(c) => ("cjk", c),
                    AnalyzerConfig::Czech(c) => ("czech", c),
                    AnalyzerConfig::Danish(c) => ("danish", c),
                    AnalyzerConfig::Dutch(c) => ("dutch", c),
                    AnalyzerConfig::English(c) => ("english", c),
                    AnalyzerConfig::Estonian(c) => ("estonian", c),
                    AnalyzerConfig::Finnish(c) => ("finnish", c),
                    AnalyzerConfig::French(c) => ("french", c),
                    AnalyzerConfig::Galician(c) => ("galician", c),
                    AnalyzerConfig::German(c) => ("german", c),
                    AnalyzerConfig::Greek(c) => ("greek", c),
                    AnalyzerConfig::Hindi(c) => ("hindi", c),
                    AnalyzerConfig::Hungarian(c) => ("hungarian", c),
                    AnalyzerConfig::Indonesian(c) => ("indonesian", c),
                    AnalyzerConfig::Irish(c) => ("irish", c),
                    AnalyzerConfig::Italian(c) => ("italian", c),
                    AnalyzerConfig::Latvian(c) => ("latvian", c),
                    AnalyzerConfig::Lithuanian(c) => ("lithuanian", c),
                    AnalyzerConfig::Norwegian(c) => ("norwegian", c),
                    AnalyzerConfig::Persian(c) => ("persian", c),
                    AnalyzerConfig::Portuguese(c) => ("portuguese", c),
                    AnalyzerConfig::Romanian(c) => ("romanian", c),
                    AnalyzerConfig::Russian(c) => ("russian", c),
                    AnalyzerConfig::Sorani(c) => ("sorani", c),
                    AnalyzerConfig::Spanish(c) => ("spanish", c),
                    AnalyzerConfig::Swedish(c) => ("swedish", c),
                    AnalyzerConfig::Thai(c) => ("thai", c),
                    AnalyzerConfig::Turkish(c) => ("turkish", c),
                    _ => unreachable!("handled above"),
                };
                let defaults = default_stop_words_for_language(lang, ENGLISH_STOP_WORDS);
                let words = resolve_stopwords_or_path(
                    cfg.stopwords.as_ref(),
                    cfg.stopwords_path.as_deref(),
                    defaults,
                )?;
                let analyzer = build_language_analyzer(lang, words, &cfg.stem_exclusion)?;
                AnalyzerEntry {
                    analyzer: Arc::new(analyzer),
                    position_increment_gap: cfg
                        .position_increment_gap
                        .unwrap_or(DEFAULT_POSITION_INCREMENT_GAP),
                    position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
                    explain_meta: AnalyzerExplainMeta::BuiltIn { name: name.clone() },
                }
            }
        };

        let analyzer = Arc::clone(&entry.analyzer);
        if name == "default" {
            self.default_overridden = true;
        }
        self.analyzers.insert(name, entry);
        Ok(analyzer)
    }

    /// Atomically applies structured [`IndexAnalysisSettings`] (char filters, tokenizers, token
    /// filters, then analyzers). If any item fails validation, `self` remains unchanged.
    pub fn apply_index_settings(&mut self, settings: &IndexAnalysisSettings) -> QuorixResult<()> {
        let mut staged = self.clone();
        for (name, cfg) in &settings.char_filter {
            staged.register_char_filter_config(name.clone(), cfg.clone())?;
        }
        for (name, cfg) in &settings.tokenizer {
            staged.register_tokenizer_config(name.clone(), cfg.clone())?;
        }
        for (name, cfg) in &settings.filter {
            staged.register_token_filter_config(name.clone(), cfg.clone())?;
        }
        for (name, cfg) in &settings.analyzer {
            staged.register_analyzer_config(name.clone(), cfg)?;
        }
        for (name, cfg) in &settings.normalizer {
            for filter in &cfg.filter {
                let kind = staged
                    .named_token_filters
                    .get(filter)
                    .map_or(filter.as_str(), |c| c.component_type.as_str());
                if !NORMALIZING_FILTERS.contains(&kind) {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("Custom normalizer [{name}] may not use filter [{filter}]"),
                    });
                }
            }
            let entry = staged.build_custom_analyzer_entry(&CustomAnalyzerConfig {
                char_filter: cfg.char_filter.clone(),
                tokenizer: "keyword".to_owned(),
                filter: cfg.filter.clone(),
                position_increment_gap: None,
                position_offset_gap: None,
            })?;
            staged.normalizers.insert(name.clone(), entry);
        }
        *self = staged;
        Ok(())
    }

    /// Atomically parses and applies either a direct `analysis` JSON object or `{ "analysis": ... }`.
    ///
    /// Converts schema/type errors and unknown component types into [`QuorixError::IllegalArgument`].
    pub fn apply_index_settings_json(&mut self, json: &Value) -> QuorixResult<()> {
        let analysis_obj = match json {
            Value::Object(map) => match map.get("analysis") {
                Some(inner) => inner,
                None => json,
            },
            _ => {
                return Err(QuorixError::IllegalArgument {
                    reason: "index analysis settings must be a JSON object".to_owned(),
                });
            }
        };
        let mut analysis_obj = analysis_obj.clone();
        // Drop empty analyzer definitions before normalization inserts default fields.
        if let Some(Value::Object(analyzers)) = analysis_obj.get_mut("analyzer") {
            analyzers.retain(|_, def| !matches!(def, Value::Object(map) if map.is_empty()));
        }
        normalize_analysis_json(&mut analysis_obj);
        if let Some(Value::Object(analyzers)) = analysis_obj.get("analyzer") {
            for (name, def) in analyzers {
                let kind = def.get("type").and_then(Value::as_str).unwrap_or("custom");
                if !ANALYZER_TYPES.contains(&kind) {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("Unknown analyzer type [{kind}] for [{name}]"),
                    });
                }
            }
        }
        let settings: IndexAnalysisSettings =
            serde_json::from_value(analysis_obj).map_err(|err| QuorixError::IllegalArgument {
                reason: format!("invalid analysis settings: {err}"),
            })?;
        self.apply_index_settings(&settings)
    }

    /// Builds a registry and atomically applies `settings`.
    pub fn from_index_settings(settings: &IndexAnalysisSettings) -> QuorixResult<Self> {
        let mut registry = Self::with_builtins();
        registry.apply_index_settings(settings)?;
        Ok(registry)
    }

    /// Name of the analyzer a field without an analyzer of its own is searched with:
    /// `default_search`, else an overridden `default`, else `standard`.
    #[must_use]
    pub fn default_search_name(&self) -> &'static str {
        if self.analyzers.contains_key("default_search") {
            "default_search"
        } else if self.default_overridden {
            "default"
        } else {
            "standard"
        }
    }

    /// Search analyzer of a field whose recorded analyzer is `name`: the implicit `standard` of a
    /// field without an analyzer follows `default_search` / `default`, any other name stays.
    #[must_use]
    pub fn search_name_for<'a>(&self, name: &'a str) -> &'a str {
        if name == "standard" || name == "default" {
            self.default_search_name()
        } else {
            name
        }
    }

    /// Returns the registered analyzer named `name`, if present.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<Arc<Analyzer>> {
        if let Some(entry) = self.analyzers.get(name) {
            return Some(Arc::clone(&entry.analyzer));
        }
        let rest = name.strip_prefix(crate::SAYT_SHINGLE_PREFIX)?;
        let (size_str, base_name) = rest.split_once(':')?;
        let size = size_str.parse::<usize>().ok()?;
        if !(2..=4).contains(&size) {
            return None;
        }
        let base = self.analyzers.get(base_name)?;
        let filter = ShingleFilter::new(crate::ShingleConfig {
            min_shingle_size: size,
            max_shingle_size: size,
            output_unigrams: false,
            output_unigrams_if_no_shingles: false,
            token_separator: " ".to_owned(),
            filler_token: String::new(),
        })
        .ok()?;
        Some(Arc::new(Analyzer::with_trailing_filter(
            Arc::clone(&base.analyzer),
            Box::new(filter),
        )))
    }

    /// Resolves `name` to an [`Analyzer`], returning [`QuorixError::IllegalArgument`] if unknown.
    pub fn resolve(&self, name: &str) -> QuorixResult<Arc<Analyzer>> {
        self.get(name).ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("analyzer [{name}] has not been configured in mappings"),
        })
    }

    /// Returns `true` when an analyzer named `name` is registered.
    #[must_use]
    pub fn contains_analyzer(&self, name: &str) -> bool {
        if self.analyzers.contains_key(name) {
            return true;
        }
        let Some(rest) = name.strip_prefix(crate::SAYT_SHINGLE_PREFIX) else {
            return false;
        };
        let Some((size_str, base_name)) = rest.split_once(':') else {
            return false;
        };
        size_str
            .parse::<usize>()
            .is_ok_and(|size| (2..=4).contains(&size) && self.analyzers.contains_key(base_name))
    }

    /// Iterates over all registered analyzer names in sorted order.
    pub fn analyzer_names(&self) -> impl Iterator<Item = &str> {
        self.analyzers.keys().map(String::as_str)
    }

    /// Returns `true` when the custom analyzer `name` runs a `type_as_payload` filter, which gives
    /// each token its type as payload.
    #[must_use]
    pub fn stores_type_payload(&self, name: &str) -> bool {
        let Some(AnalyzerExplainMeta::Custom {
            token_filter_names, ..
        }) = self.analyzers.get(name).map(|entry| &entry.explain_meta)
        else {
            return false;
        };
        token_filter_names.iter().any(|filter| {
            self.named_token_filters
                .get(filter)
                .map_or(filter.as_str(), |cfg| cfg.component_type.as_str())
                == "type_as_payload"
        })
    }

    /// Returns the configured `position_increment_gap` for `name`, if present.
    #[must_use]
    pub fn position_increment_gap(&self, name: &str) -> Option<u32> {
        self.analyzers
            .get(name)
            .map(|entry| entry.position_increment_gap)
    }

    /// [`Self::analyze`] for a request that names no index: a prebuilt analyzer then puts no
    /// gap between the positions of several texts.
    pub fn analyze_without_index(&self, request: &AnalyzeRequest) -> QuorixResult<AnalyzeResponse> {
        let refuse = |reason: &str| {
            Err(QuorixError::IllegalArgument {
                reason: reason.to_owned(),
            })
        };
        if request.normalizer.is_some() {
            return Err(QuorixError::ActionRequestValidation {
                reason: "Validation Failed: 1: index is required if normalizer is specified;"
                    .to_owned(),
            });
        }
        if request.field.is_some() {
            return refuse("analysis based on a specific field requires an index");
        }
        let custom = request.tokenizer.is_some()
            || request.char_filter.is_some()
            || request.filter.is_some();
        if let Some(name) = &request.analyzer
            && !custom
            && let Some(entry) = self.analyzers.get(name)
        {
            let mut entry = entry.clone();
            entry.position_increment_gap = 0;
            return self.run_entry(request, entry);
        }
        self.analyze(request)
    }

    /// Analyzes `text` with `analyzer_name` and returns deduplicated `(token, weight)` pairs
    /// matching OpenSearch `NeuralSparseQueryBuilder.getQueryTokens` (last weight wins, strictly
    /// positive finite weights, default `1.0` when the tokenizer carries no IDF table).
    ///
    /// Returns `None` when `analyzer_name` is not registered in this registry.
    #[must_use]
    pub fn analyze_sparse_tokens(
        &self,
        analyzer_name: &str,
        text: &str,
    ) -> Option<Vec<(String, f32)>> {
        let entry = self.analyzers.get(analyzer_name)?;
        let tokenizer = entry.analyzer.tokenizer();
        let mut scratch = AnalysisScratch::new();
        let mut pipeline = entry.analyzer.pipeline(text, &mut scratch);
        let mut weights: hashbrown::HashMap<String, f32> = hashbrown::HashMap::new();
        while let Some(tok) = pipeline.next_token() {
            let w = tokenizer.sparse_token_weight(tok.text).unwrap_or(1.0);
            if w.is_finite() && w > 0.0 {
                weights.insert(tok.text.to_owned(), w);
            }
        }
        let mut out: Vec<(String, f32)> = weights.into_iter().collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        Some(out)
    }

    /// Executes an OpenSearch 3.10.1 `POST /_analyze` request against this registry.
    pub fn analyze(&self, request: &AnalyzeRequest) -> QuorixResult<AnalyzeResponse> {
        let has_tokenizer = request.tokenizer.is_some();
        let has_char_filters = request
            .char_filter
            .as_ref()
            .is_some_and(|items| !items.is_empty());
        let has_filters = request
            .filter
            .as_ref()
            .is_some_and(|items| !items.is_empty());
        let has_custom_component = has_tokenizer || has_char_filters || has_filters;
        for spec in request
            .char_filter
            .iter()
            .flatten()
            .chain(request.filter.iter().flatten())
        {
            if let ComponentSpec::Inline(definition) = spec {
                check_new_component(definition)?;
            }
        }

        if request.analyzer.is_some() && has_custom_component {
            return Err(QuorixError::ActionRequestValidation {
                reason: "Validation Failed: 1: cannot define extra components on a named analyzer;"
                    .to_owned(),
            });
        }
        if let Some(normalizer) = &request.normalizer {
            if request.analyzer.is_some() || has_tokenizer || request.field.is_some() {
                return Err(QuorixError::IllegalArgument {
                    reason: "Cannot specify [normalizer] with [analyzer], [tokenizer] or [field]"
                        .to_owned(),
                });
            }
            let entry =
                self.normalizers
                    .get(normalizer)
                    .ok_or_else(|| QuorixError::IllegalArgument {
                        reason: format!("failed to find normalizer under [{normalizer}]"),
                    })?;
            return self.run_entry(request, entry.clone());
        }
        if let Some(field) = &request.field {
            if request.analyzer.is_some() || has_custom_component {
                return Err(QuorixError::IllegalArgument {
                    reason: "Cannot specify [field] with [analyzer], [tokenizer], [filter] or [char_filter]"
                        .to_owned(),
                });
            }
            return Err(QuorixError::IllegalArgument {
                reason: format!("Can't process field [{field}] without index mapping context"),
            });
        }

        let entry = if let Some(name) = &request.analyzer {
            self.analyzers
                .get(name)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("failed to find analyzer [{name}]"),
                })?
                .clone()
        } else if has_custom_component {
            if !has_tokenizer {
                self.check_request_normalizer(request)?;
            }
            self.build_adhoc_entry(request)?
        } else {
            let default_key = if self.default_overridden {
                "default"
            } else {
                "standard"
            };
            self.analyzers
                .get(default_key)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("analyzer [{default_key}] has not been configured in mappings"),
                })?
                .clone()
        };

        self.run_entry(request, entry)
    }

    fn run_entry(
        &self,
        request: &AnalyzeRequest,
        entry: AnalyzerEntry,
    ) -> QuorixResult<AnalyzeResponse> {
        let Some(text) = request.text.as_ref() else {
            return Err(QuorixError::IllegalArgument {
                reason: "Validation Failed: 1: text is missing;".to_owned(),
            });
        };
        let input_slices = text.as_slices();
        let explain = request.explain.unwrap_or(false);

        if explain {
            let requested_attrs = request.attributes.as_deref().unwrap_or(&[]);
            let detail = execute_explain(&entry, &input_slices, requested_attrs);
            Ok(AnalyzeResponse {
                tokens: None,
                detail: Some(detail),
            })
        } else {
            let tokens = execute_tokens(&entry, &input_slices);
            Ok(AnalyzeResponse {
                tokens: Some(tokens),
                detail: None,
            })
        }
    }

    /// A request without a tokenizer is a normalizer: only normalizing filters are allowed.
    fn check_request_normalizer(&self, request: &AnalyzeRequest) -> QuorixResult<()> {
        for spec in request.filter.as_deref().unwrap_or(&[]) {
            let (label, kind) = match spec {
                ComponentSpec::Name(name) => (
                    name.clone(),
                    self.named_token_filters
                        .get(name)
                        .map_or(name.clone(), |c| c.component_type.clone()),
                ),
                ComponentSpec::Inline(map) => {
                    let kind = map
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    (kind.clone(), kind)
                }
            };
            if !NORMALIZING_FILTERS.contains(&kind.as_str()) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("Custom normalizer may not use filter [{label}]"),
                });
            }
        }
        Ok(())
    }

    fn build_custom_analyzer_entry(
        &self,
        config: &CustomAnalyzerConfig,
    ) -> QuorixResult<AnalyzerEntry> {
        let mut char_filters = Vec::with_capacity(config.char_filter.len());
        for cf_name in &config.char_filter {
            char_filters.push(self.resolve_named_char_filter(cf_name)?);
        }

        let built_tok = self.resolve_named_tokenizer(&config.tokenizer)?;
        let implicit_lowercase = built_tok.implicit_filter.is_some();

        let mut token_filters =
            Vec::with_capacity(config.filter.len() + usize::from(implicit_lowercase));
        if let Some(implicit) = built_tok.implicit_filter {
            token_filters.push(implicit);
        }
        let cf_specs: Vec<ComponentSpec> = config
            .char_filter
            .iter()
            .map(|n| ComponentSpec::Name(n.clone()))
            .collect();
        let tf_specs: Vec<ComponentSpec> = config
            .filter
            .iter()
            .map(|n| ComponentSpec::Name(n.clone()))
            .collect();
        let tok_spec = ComponentSpec::Name(config.tokenizer.clone());
        for filter in self.resolve_filters_in_context(&cf_specs, &tok_spec, &tf_specs)? {
            token_filters.push(filter.1);
        }

        let mut builder = Analyzer::builder(BoxedTokenizer(built_tok.tokenizer));
        for cf in char_filters {
            builder = builder.push_char_filter(cf);
        }
        for tf in token_filters {
            builder = builder.push_token_filter(tf);
        }

        Ok(AnalyzerEntry {
            analyzer: Arc::new(builder.build()),
            position_increment_gap: config
                .position_increment_gap
                .unwrap_or(DEFAULT_POSITION_INCREMENT_GAP),
            position_offset_gap: config
                .position_offset_gap
                .unwrap_or(DEFAULT_POSITION_OFFSET_GAP),
            explain_meta: AnalyzerExplainMeta::Custom {
                char_filter_names: config.char_filter.clone(),
                tokenizer_name: config.tokenizer.clone(),
                implicit_lowercase,
                token_filter_names: config.filter.clone(),
                token_filter_kinds: config
                    .filter
                    .iter()
                    .map(|name| self.filter_has_keyword_attribute(name))
                    .collect(),
            },
        })
    }

    fn build_adhoc_entry(&self, request: &AnalyzeRequest) -> QuorixResult<AnalyzerEntry> {
        let cf_specs = request.char_filter.as_deref().unwrap_or(&[]);
        let mut char_filters = Vec::with_capacity(cf_specs.len());
        let mut char_filter_names = Vec::with_capacity(cf_specs.len());
        for spec in cf_specs {
            let (name, filter) = self.resolve_char_filter_spec(spec)?;
            char_filter_names.push(name);
            char_filters.push(filter);
        }

        let tok_spec = request
            .tokenizer
            .as_ref()
            .cloned()
            .unwrap_or_else(|| ComponentSpec::Name("keyword".to_owned()));
        let (tokenizer_name, built_tok) = self.resolve_tokenizer_spec(&tok_spec)?;
        let implicit_lowercase = built_tok.implicit_filter.is_some();

        let tf_specs = request.filter.as_deref().unwrap_or(&[]);
        let mut token_filters =
            Vec::with_capacity(tf_specs.len() + usize::from(implicit_lowercase));
        let mut token_filter_names = Vec::with_capacity(tf_specs.len());
        let mut token_filter_kinds = Vec::with_capacity(tf_specs.len());
        if let Some(implicit) = built_tok.implicit_filter {
            token_filters.push(implicit);
        }
        let resolved = self.resolve_filters_in_context(cf_specs, &tok_spec, tf_specs)?;
        for (spec, (name, filter)) in tf_specs.iter().zip(resolved) {
            token_filter_kinds.push(match spec {
                ComponentSpec::Name(n) => self.filter_has_keyword_attribute(n),
                ComponentSpec::Inline(map) => map
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(kind_has_keyword_attribute),
            });
            token_filter_names.push(name);
            token_filters.push(filter);
        }

        let mut builder = Analyzer::builder(BoxedTokenizer(built_tok.tokenizer));
        for cf in char_filters {
            builder = builder.push_char_filter(cf);
        }
        for tf in token_filters {
            builder = builder.push_token_filter(tf);
        }

        Ok(AnalyzerEntry {
            analyzer: Arc::new(builder.build()),
            position_increment_gap: DEFAULT_POSITION_INCREMENT_GAP,
            position_offset_gap: DEFAULT_POSITION_OFFSET_GAP,
            explain_meta: AnalyzerExplainMeta::Custom {
                char_filter_names,
                tokenizer_name,
                implicit_lowercase,
                token_filter_names,
                token_filter_kinds,
            },
        })
    }

    /// Resolves a filter list; synonym filters read their rules with the analyzer in front of them.
    fn resolve_filters_in_context(
        &self,
        cf_specs: &[ComponentSpec],
        tok_spec: &ComponentSpec,
        tf_specs: &[ComponentSpec],
    ) -> QuorixResult<Vec<(String, Box<dyn TokenFilter + Send + Sync>)>> {
        let mut out = Vec::with_capacity(tf_specs.len());
        for (idx, spec) in tf_specs.iter().enumerate() {
            let (kind, params) = match spec {
                ComponentSpec::Name(name) => match self.named_token_filters.get(name) {
                    Some(cfg) => (cfg.component_type.clone(), cfg.params.clone()),
                    None => {
                        if matches!(name.as_str(), "synonym" | "synonym_graph") {
                            return Err(QuorixError::IllegalArgument {
                                reason: "Analysis settings required - can't instantiate analysis factory"
                                    .to_owned(),
                            });
                        }
                        (name.clone(), Map::new())
                    }
                },
                ComponentSpec::Inline(map) => (
                    map.get("type")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    map.clone(),
                ),
            };
            if kind != "synonym" && kind != "synonym_graph" {
                out.push(self.resolve_token_filter_spec(spec)?);
                continue;
            }
            let ctx = if kind == "synonym" {
                "synonym filter"
            } else {
                "synonym_graph filter"
            };
            let cfg = parse_synonym_config(&params, ctx)?;
            let analyzer = self.context_analyzer(cf_specs, tok_spec, &tf_specs[..idx])?;
            let split = |phrase: &str| -> Vec<String> { analyzer_terms(&analyzer, phrase) };
            let filter: Box<dyn TokenFilter + Send + Sync> = if kind == "synonym" {
                Box::new(SynonymFilter::from_config_with(&cfg, Some(&split))?)
            } else {
                Box::new(SynonymGraphFilter::from_config_with(&cfg, Some(&split))?)
            };
            let name = match spec {
                ComponentSpec::Name(name) => name.clone(),
                ComponentSpec::Inline(_) => format!("__anonymous__{kind}"),
            };
            out.push((name, filter));
        }
        Ok(out)
    }

    fn context_analyzer(
        &self,
        cf_specs: &[ComponentSpec],
        tok_spec: &ComponentSpec,
        tf_specs: &[ComponentSpec],
    ) -> QuorixResult<Analyzer> {
        let (_, built) = self.resolve_tokenizer_spec(tok_spec)?;
        let mut builder = Analyzer::builder(BoxedTokenizer(built.tokenizer));
        for spec in cf_specs {
            builder = builder.push_char_filter(self.resolve_char_filter_spec(spec)?.1);
        }
        if let Some(implicit) = built.implicit_filter {
            builder = builder.push_token_filter(implicit);
        }
        for filter in self.resolve_filters_in_context(cf_specs, tok_spec, tf_specs)? {
            builder = builder.push_token_filter(filter.1);
        }
        Ok(builder.build())
    }

    fn filter_has_keyword_attribute(&self, name: &str) -> bool {
        let kind = self
            .named_token_filters
            .get(name)
            .map_or(name, |cfg| cfg.component_type.as_str());
        kind_has_keyword_attribute(kind)
    }

    fn resolve_chain(&self, names: &[String], owner: &str) -> QuorixResult<Vec<BoxedFilter>> {
        if names.len() > 64 {
            return Err(QuorixError::IllegalArgument {
                reason: format!("too many filters provided to tokenfilter [{owner}]"),
            });
        }
        names
            .iter()
            .map(|name| {
                if matches!(name.as_str(), "condition" | "multiplexer")
                    && !self.named_token_filters.contains_key(name)
                {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("Token filter [{name}] cannot be used inside [{owner}]"),
                    });
                }
                self.resolve_named_token_filter(name)
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!(
                            "Multiplexing filter [{owner}] refers to undefined tokenfilter [{name}]"
                        ),
                    })
            })
            .collect()
    }

    fn build_condition_filter(&self, params: &Map<String, Value>) -> QuorixResult<BoxedFilter> {
        let source = script_source_param(params, "condition")?;
        let names =
            parse_string_array_param(params, "filter", "condition filter")?.unwrap_or_default();
        if names.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "Empty list of filters provided to tokenfilter [condition]".to_owned(),
            });
        }
        let chain = self.resolve_chain(&names, "condition")?;
        Ok(Box::new(ConditionFilter::new(
            ScriptExpr::parse(source)?,
            chain,
        )))
    }

    fn build_multiplexer_filter(&self, params: &Map<String, Value>) -> QuorixResult<BoxedFilter> {
        let names =
            parse_string_array_param(params, "filters", "multiplexer filter")?.unwrap_or_default();
        let preserve = parse_bool_param(params, "preserve_original", true, "multiplexer filter")?;
        let mut chains = Vec::with_capacity(names.len());
        for entry in &names {
            let parts: Vec<String> = entry
                .split(',')
                .map(|p| p.trim().to_owned())
                .filter(|p| !p.is_empty())
                .collect();
            chains.push(self.resolve_chain(&parts, "multiplexer")?);
        }
        Ok(Box::new(MultiplexerFilter::new(chains, preserve)))
    }

    fn resolve_char_filter_spec(
        &self,
        spec: &ComponentSpec,
    ) -> QuorixResult<(String, Box<dyn CharFilter + Send + Sync>)> {
        match spec {
            ComponentSpec::Name(name) => Ok((name.clone(), self.resolve_named_char_filter(name)?)),
            ComponentSpec::Inline(map) => {
                let component_type = extract_inline_type(map, "char_filter")?;
                let filter = self.instantiate_char_filter(component_type, map)?;
                Ok((format!("__anonymous__{component_type}"), filter))
            }
        }
    }

    fn resolve_tokenizer_spec(
        &self,
        spec: &ComponentSpec,
    ) -> QuorixResult<(String, BuiltTokenizer)> {
        match spec {
            ComponentSpec::Name(name) => Ok((name.clone(), self.resolve_named_tokenizer(name)?)),
            ComponentSpec::Inline(map) => {
                let component_type = extract_inline_type(map, "tokenizer")?;
                let tok = self.instantiate_tokenizer(component_type, map)?;
                Ok((format!("__anonymous__{component_type}"), tok))
            }
        }
    }

    fn resolve_token_filter_spec(
        &self,
        spec: &ComponentSpec,
    ) -> QuorixResult<(String, Box<dyn TokenFilter + Send + Sync>)> {
        match spec {
            ComponentSpec::Name(name) => Ok((name.clone(), self.resolve_named_token_filter(name)?)),
            ComponentSpec::Inline(map) => {
                let component_type = extract_inline_type(map, "filter")?;
                let filter = self.instantiate_token_filter(component_type, map)?;
                Ok((format!("__anonymous__{component_type}"), filter))
            }
        }
    }

    fn resolve_named_char_filter(
        &self,
        name: &str,
    ) -> QuorixResult<Box<dyn CharFilter + Send + Sync>> {
        if let Some(cfg) = self.named_char_filters.get(name) {
            return self.instantiate_char_filter(&cfg.component_type, &cfg.params);
        }
        if name == "mapping" || name == "pattern_replace" {
            return Err(QuorixError::IllegalArgument {
                reason: "Analysis settings required - can't instantiate analysis factory"
                    .to_owned(),
            });
        }
        self.instantiate_char_filter(name, &Map::new())
    }

    fn resolve_named_tokenizer(&self, name: &str) -> QuorixResult<BuiltTokenizer> {
        if let Some(cfg) = self.named_tokenizers.get(name) {
            return self.instantiate_tokenizer(&cfg.component_type, &cfg.params);
        }
        self.instantiate_tokenizer(name, &Map::new())
    }

    fn resolve_named_token_filter(
        &self,
        name: &str,
    ) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
        if let Some(cfg) = self.named_token_filters.get(name) {
            return self.instantiate_token_filter(&cfg.component_type, &cfg.params);
        }
        if name == "elision" {
            // the pre-built filter knows the French articles
            let mut params = Map::new();
            params.insert(
                "articles".to_owned(),
                Value::from(
                    crate::filters::DEFAULT_FRENCH_ARTICLES
                        .iter()
                        .map(|a| Value::from(*a))
                        .collect::<Vec<_>>(),
                ),
            );
            return self.instantiate_token_filter(name, &params);
        }
        if FILTERS_REQUIRING_SETTINGS.contains(&name) {
            return Err(QuorixError::IllegalArgument {
                reason: "Analysis settings required - can't instantiate analysis factory"
                    .to_owned(),
            });
        }
        // the pre-built filters differ from the factory defaults
        let mut params = Map::new();
        match name {
            "edge_ngram" => {
                params.insert("max_gram".to_owned(), Value::from(1));
            }
            "truncate" => {
                params.insert("length".to_owned(), Value::from(10));
            }
            "common_grams" => {
                params.insert("common_words".to_owned(), Value::Array(Vec::new()));
            }
            _ => {}
        }
        self.instantiate_token_filter(name, &params)
    }

    fn instantiate_char_filter(
        &self,
        component_type: &str,
        params: &Map<String, Value>,
    ) -> QuorixResult<Box<dyn CharFilter + Send + Sync>> {
        let Some(factory) = self.char_filter_factories.get(component_type) else {
            return Err(QuorixError::IllegalArgument {
                reason: format!("failed to find global char_filter under [{component_type}]"),
            });
        };
        factory(params)
    }

    fn instantiate_tokenizer(
        &self,
        component_type: &str,
        params: &Map<String, Value>,
    ) -> QuorixResult<BuiltTokenizer> {
        let Some(factory) = self.tokenizer_factories.get(component_type) else {
            return Err(QuorixError::IllegalArgument {
                reason: removed_tokenizer_name(component_type).unwrap_or_else(|| {
                    format!("failed to find global tokenizer under [{component_type}]")
                }),
            });
        };
        factory(params)
    }

    fn instantiate_token_filter(
        &self,
        component_type: &str,
        params: &Map<String, Value>,
    ) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
        match component_type {
            "condition" => return self.build_condition_filter(params),
            "multiplexer" => return self.build_multiplexer_filter(params),
            _ => {}
        }
        let Some(factory) = self.token_filter_factories.get(component_type) else {
            return Err(QuorixError::IllegalArgument {
                reason: removed_filter_name(component_type).unwrap_or_else(|| {
                    format!("failed to find global filter under [{component_type}]")
                }),
            });
        };
        factory(params)
    }
}

/// What a definition may not hold in a new index or in `_analyze`. An index that exists
/// still opens with it.
fn check_new_component(definition: &Map<String, Value>) -> QuorixResult<()> {
    let refuse = |reason: String| Err(QuorixError::IllegalArgument { reason });
    let lines = |key: &str| {
        definition
            .get(key)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
    };
    match definition.get("type").and_then(Value::as_str) {
        Some("mapping") => {
            let mut keys = std::collections::HashSet::new();
            for (key, _) in lines("mappings").filter_map(|rule| rule.split_once("=>")) {
                let key = unescape_rule(key.trim());
                if keys.contains(&key) {
                    return refuse(format!("match \"{key}\" was already added"));
                }
                keys.insert(key);
            }
        }
        Some("synonym" | "synonym_graph")
            if definition.get("format").and_then(Value::as_str) != Some("wordnet")
                && lines("synonyms").any(|rule| rule.matches("=>").count() > 1) =>
        {
            return refuse("Failed to build synonyms".to_owned());
        }
        _ => {}
    }
    Ok(())
}

/// Checks the `analysis` settings of an index that is being created.
///
/// # Errors
/// When a filter or character filter breaks a rule that only new definitions must keep.
pub fn check_new_analysis(settings: &Value) -> QuorixResult<()> {
    let mut analysis = settings.get("analysis").unwrap_or(settings).clone();
    normalize_analysis_json(&mut analysis);
    for kind in ["char_filter", "filter"] {
        let definitions = analysis.get(kind).and_then(Value::as_object);
        for definition in definitions.into_iter().flat_map(Map::values) {
            if let Some(definition) = definition.as_object() {
                check_new_component(definition)?;
            }
        }
    }
    Ok(())
}

/// Runs `analyzer` over a synonym rule phrase and returns the terms.
fn analyzer_terms(analyzer: &Analyzer, phrase: &str) -> Vec<String> {
    let mut scratch = AnalysisScratch::new();
    let mut pipeline = analyzer.pipeline(phrase, &mut scratch);
    let mut terms = Vec::new();
    while let Some(tok) = pipeline.next_token() {
        terms.push(tok.text.to_owned());
    }
    terms
}

struct BoxedTokenizer(Box<dyn Tokenizer + Send + Sync>);

impl Tokenizer for BoxedTokenizer {
    fn reset_cursor(&self, input: &str, cursor: &mut TokenizerCursor) {
        self.0.reset_cursor(input, cursor);
    }

    fn next_token<'a>(&self, input: &'a str, cursor: &mut TokenizerCursor) -> Option<TokenRef<'a>> {
        self.0.next_token(input, cursor)
    }

    fn trailing_pos_inc(&self, input: &str, cursor: &TokenizerCursor) -> u32 {
        self.0.trailing_pos_inc(input, cursor)
    }

    fn is_buffered(&self) -> bool {
        self.0.is_buffered()
    }

    fn tokenize_into(&self, input: &str, out: &mut TokenBuffer) -> bool {
        self.0.tokenize_into(input, out)
    }

    fn sparse_token_weight(&self, token: &str) -> Option<f32> {
        self.0.sparse_token_weight(token)
    }
}

/// Token filters whose Lucene implementation registers a keyword attribute on the stream.
fn kind_has_keyword_attribute(kind: &str) -> bool {
    matches!(
        kind,
        "keyword_marker"
            | "keyword_repeat"
            | "snowball"
            | "porter_stem"
            | "kstem"
            | "stemmer"
            | "stemmer_override"
            | "hunspell"
    ) || kind.ends_with("_stem")
}

fn extract_inline_type<'a>(map: &'a Map<String, Value>, kind: &str) -> QuorixResult<&'a str> {
    match map.get("type") {
        Some(Value::String(s)) if !s.is_empty() => Ok(s.as_str()),
        Some(_) => Err(QuorixError::IllegalArgument {
            reason: format!("inline {kind} [type] must be a non-empty string"),
        }),
        None => Err(QuorixError::IllegalArgument {
            reason: format!("inline {kind} definition requires a [type] field"),
        }),
    }
}

fn parse_usize_param(
    params: &Map<String, Value>,
    key: &str,
    default: usize,
    context: &str,
) -> QuorixResult<usize> {
    let Some(val) = params.get(key) else {
        return Ok(default);
    };
    let number = match val {
        Value::String(text) => match text.parse::<i64>() {
            Ok(number) => u64::try_from(number).ok(),
            Err(_) => return Err(int_setting_error(key, text)),
        },
        other => other.as_u64(),
    };
    let Some(raw) = number else {
        return Err(QuorixError::IllegalArgument {
            reason: format!("{context} parameter [{key}] must be a non-negative integer"),
        });
    };
    usize::try_from(raw).map_err(|_| QuorixError::IllegalArgument {
        reason: format!("{context} parameter [{key}] exceeds platform limit"),
    })
}

fn int_setting_error(key: &str, text: &str) -> QuorixError {
    QuorixError::Typed {
        status: 400,
        error_type: "settings_exception".to_owned(),
        reason: format!("Failed to parse int setting [{key}] with value [{text}]"),
        caused_by: Some(Box::new(CausedBy::new(
            "number_format_exception",
            format!("For input string: \"{text}\""),
        ))),
    }
}

fn parse_max_token_length_param(params: &Map<String, Value>, context: &str) -> QuorixResult<usize> {
    let value = parse_usize_param(
        params,
        "max_token_length",
        DEFAULT_MAX_TOKEN_LENGTH,
        context,
    )?;
    if context.starts_with("letter") {
        // the letter tokenizer ignores the setting
        return Ok(DEFAULT_MAX_TOKEN_LENGTH);
    }
    if value == 0 {
        let uses_grammar = ["standard", "classic", "uax_url_email"]
            .iter()
            .any(|name| context.starts_with(name));
        return Err(QuorixError::IllegalArgument {
            reason: if uses_grammar {
                "maxTokenLength must be greater than zero".to_owned()
            } else {
                "maxTokenLen must be greater than 0 and less than 1048576 passed: 0".to_owned()
            },
        });
    }
    validate_max_token_length(value)
}

fn parse_buffer_size_param(params: &Map<String, Value>, context: &str) -> QuorixResult<usize> {
    let value = parse_usize_param(params, "buffer_size", DEFAULT_KEYWORD_BUFFER_SIZE, context)?;
    if value == 0 && !context.starts_with("path_hierarchy") {
        return Err(QuorixError::IllegalArgument {
            reason: "maxTokenLen must be greater than 0 and less than 1048576 passed: 0".to_owned(),
        });
    }
    if value == 0 {
        return Ok(1);
    }
    validate_buffer_size(value)
}

fn parse_bool_param(
    params: &Map<String, Value>,
    key: &str,
    default: bool,
    context: &str,
) -> QuorixResult<bool> {
    let Some(val) = params.get(key) else {
        return Ok(default);
    };
    let text = match val {
        Value::Bool(b) => return Ok(*b),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    match text.as_str() {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => {
            let _ = (context, key);
            Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Failed to parse value [{text}] as only [true] or [false] are allowed."
                ),
            })
        }
    }
}

fn build_html_strip_char_filter(
    params: &Map<String, Value>,
    version: u32,
) -> QuorixResult<Box<dyn CharFilter + Send + Sync>> {
    let escaped_tags = match params.get("escaped_tags") {
        None => Vec::new(),
        Some(Value::Array(items)) => {
            let mut tags = Vec::with_capacity(items.len());
            for item in items {
                let Some(tag) = item.as_str() else {
                    return Err(QuorixError::IllegalArgument {
                        reason: "html_strip char_filter [escaped_tags] entries must be strings"
                            .to_owned(),
                    });
                };
                tags.push(tag.to_owned());
            }
            tags
        }
        Some(_) => {
            return Err(QuorixError::IllegalArgument {
                reason:
                    "html_strip char_filter parameter [escaped_tags] must be an array of strings"
                        .to_owned(),
            });
        }
    };
    Ok(Box::new(HtmlStripCharFilter::with_escaped_tags_version(
        escaped_tags,
        version,
    )))
}

fn build_pattern_replace_char_filter(
    params: &Map<String, Value>,
    version: u32,
) -> QuorixResult<Box<dyn CharFilter + Send + Sync>> {
    let pattern = match params.get("pattern") {
        Some(Value::String(s)) => s.as_str(),
        Some(_) => {
            return Err(QuorixError::IllegalArgument {
                reason: "pattern_replace char_filter parameter [pattern] must be a string"
                    .to_owned(),
            });
        }
        None => {
            return Err(QuorixError::IllegalArgument {
                reason: "pattern is missing for [__anonymous__pattern_replace] char filter of type 'pattern_replace'".to_owned(),
            });
        }
    };
    let replacement = match params.get("replacement") {
        Some(Value::String(s)) => s.as_str(),
        Some(_) => {
            return Err(QuorixError::IllegalArgument {
                reason: "pattern_replace char_filter parameter [replacement] must be a string"
                    .to_owned(),
            });
        }
        None => "",
    };
    let flags = match params.get("flags") {
        None => None,
        Some(Value::String(s)) => Some(s.as_str()),
        Some(_) => {
            return Err(QuorixError::IllegalArgument {
                reason: "pattern_replace char_filter parameter [flags] must be a string".to_owned(),
            });
        }
    };
    Ok(Box::new(PatternReplaceCharFilter::with_flags_version(
        pattern,
        replacement,
        flags,
        version,
    )?))
}

fn parse_token_chars_param(
    params: &Map<String, Value>,
    context: &str,
) -> QuorixResult<(Vec<TokenCharClass>, String)> {
    let classes = match params.get("token_chars") {
        None => Vec::new(),
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let Some(name) = item.as_str() else {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "{context} parameter [token_chars] entries must be strings"
                        ),
                    });
                };
                out.push(TokenCharClass::parse_name(name)?);
            }
            out
        }
        Some(Value::String(list)) => {
            let mut out = Vec::new();
            for name in list.split(',').map(str::trim).filter(|n| !n.is_empty()) {
                out.push(TokenCharClass::parse_name(name)?);
            }
            out
        }
        Some(_) => {
            return Err(QuorixError::IllegalArgument {
                reason: format!("{context} parameter [token_chars] must be an array of strings"),
            });
        }
    };
    let custom = match params.get("custom_token_chars") {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(_) => {
            return Err(QuorixError::IllegalArgument {
                reason: format!("{context} parameter [custom_token_chars] must be a string"),
            });
        }
    };
    if classes.contains(&TokenCharClass::Custom) && custom.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "Token type: 'custom' requires setting `custom_token_chars`".to_owned(),
        });
    }
    Ok((classes, custom))
}

fn build_ngram_tokenizer(params: &Map<String, Value>) -> QuorixResult<BuiltTokenizer> {
    let min_gram = parse_usize_param(params, "min_gram", DEFAULT_MIN_GRAM, "ngram tokenizer")?;
    let max_gram = parse_usize_param(params, "max_gram", DEFAULT_MAX_GRAM, "ngram tokenizer")?;
    let (token_chars, custom) = parse_token_chars_param(params, "ngram tokenizer")?;
    Ok(BuiltTokenizer {
        tokenizer: Box::new(NGramTokenizer::new(
            min_gram,
            max_gram,
            token_chars,
            &custom,
        )?),
        implicit_filter: None,
    })
}

fn build_edge_ngram_tokenizer(params: &Map<String, Value>) -> QuorixResult<BuiltTokenizer> {
    let min_gram = parse_usize_param(params, "min_gram", DEFAULT_MIN_GRAM, "edge_ngram tokenizer")?;
    let max_gram = parse_usize_param(params, "max_gram", DEFAULT_MAX_GRAM, "edge_ngram tokenizer")?;
    let (token_chars, custom) = parse_token_chars_param(params, "edge_ngram tokenizer")?;
    Ok(BuiltTokenizer {
        tokenizer: Box::new(EdgeNGramTokenizer::new(
            min_gram,
            max_gram,
            token_chars,
            &custom,
        )?),
        implicit_filter: None,
    })
}

fn build_pattern_tokenizer(params: &Map<String, Value>) -> QuorixResult<BuiltTokenizer> {
    let pattern = match params.get("pattern") {
        None => PatternTokenizer::DEFAULT_PATTERN,
        Some(Value::String(s)) => s.as_str(),
        Some(_) => {
            return Err(QuorixError::IllegalArgument {
                reason: "pattern tokenizer parameter [pattern] must be a string".to_owned(),
            });
        }
    };
    let flags = match params.get("flags") {
        None => None,
        Some(Value::String(s)) => Some(s.as_str()),
        Some(_) => {
            return Err(QuorixError::IllegalArgument {
                reason: "pattern tokenizer parameter [flags] must be a string".to_owned(),
            });
        }
    };
    let group = match params.get("group") {
        None => -1isize,
        Some(v) => v
            .as_i64()
            .and_then(|n| isize::try_from(n).ok())
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: "pattern tokenizer parameter [group] must be an integer".to_owned(),
            })?,
    };
    Ok(BuiltTokenizer {
        tokenizer: Box::new(PatternTokenizer::new(pattern, flags, group)?),
        implicit_filter: None,
    })
}

fn build_simple_pattern_tokenizer(params: &Map<String, Value>) -> QuorixResult<BuiltTokenizer> {
    let pattern = match params.get("pattern") {
        None => "",
        Some(Value::String(s)) => s.as_str(),
        Some(_) => {
            return Err(QuorixError::IllegalArgument {
                reason: "simple_pattern tokenizer parameter [pattern] must be a string".to_owned(),
            });
        }
    };
    Ok(BuiltTokenizer {
        tokenizer: Box::new(SimplePatternTokenizer::new(pattern)?),
        implicit_filter: None,
    })
}

fn build_simple_pattern_split_tokenizer(
    params: &Map<String, Value>,
) -> QuorixResult<BuiltTokenizer> {
    let pattern = match params.get("pattern") {
        None => "",
        Some(Value::String(s)) => s.as_str(),
        Some(_) => {
            return Err(QuorixError::IllegalArgument {
                reason: "simple_pattern_split tokenizer parameter [pattern] must be a string"
                    .to_owned(),
            });
        }
    };
    Ok(BuiltTokenizer {
        tokenizer: Box::new(SimplePatternSplitTokenizer::new(pattern)?),
        implicit_filter: None,
    })
}

fn parse_single_char_param(
    params: &Map<String, Value>,
    key: &str,
    default: char,
    context: &str,
) -> QuorixResult<char> {
    let Some(val) = params.get(key) else {
        return Ok(default);
    };
    let Some(s) = val.as_str() else {
        return Err(QuorixError::IllegalArgument {
            reason: format!("{context} parameter [{key}] must be a single-character string"),
        });
    };
    let mut chars = s.chars();
    match (chars.next(), chars.next()) {
        (Some(ch), None) => Ok(ch),
        _ => Err(QuorixError::IllegalArgument {
            reason: format!("{context} parameter [{key}] must be exactly one character"),
        }),
    }
}

fn build_path_hierarchy_tokenizer(params: &Map<String, Value>) -> QuorixResult<BuiltTokenizer> {
    let one_char = |key: &str, default: char| -> QuorixResult<char> {
        let Some(Value::String(text)) = params.get(key) else {
            return parse_single_char_param(params, key, default, "path_hierarchy tokenizer");
        };
        let mut chars = text.chars();
        match (chars.next(), chars.next()) {
            (Some(ch), None) => Ok(ch),
            _ => Err(QuorixError::IllegalArgument {
                reason: format!("{key} must be a one char value"),
            }),
        }
    };
    let delimiter = one_char("delimiter", '/')?;
    let replacement = one_char("replacement", delimiter)?;
    let buffer_size = parse_usize_param(
        params,
        "buffer_size",
        DEFAULT_PATH_BUFFER_SIZE,
        "path_hierarchy tokenizer",
    )?;
    if params
        .get("skip")
        .and_then(Value::as_i64)
        .is_some_and(|v| v < 0)
    {
        return Err(QuorixError::IllegalArgument {
            reason: "skip cannot be negative".to_owned(),
        });
    }
    let skip = parse_usize_param(params, "skip", 0, "path_hierarchy tokenizer")?;
    let reverse = parse_bool_param(params, "reverse", false, "path_hierarchy tokenizer")?;
    let tok =
        PathHierarchyTokenizer::with_options(delimiter, replacement, buffer_size, skip, reverse)?;
    let implicit_filter: Option<Box<dyn TokenFilter + Send + Sync>> = if replacement != delimiter {
        Some(Box::new(PathReplaceTokenFilter::new(
            delimiter,
            replacement,
        )))
    } else {
        None
    };
    Ok(BuiltTokenizer {
        tokenizer: Box::new(tok),
        implicit_filter,
    })
}

fn build_char_group_tokenizer(params: &Map<String, Value>) -> QuorixResult<BuiltTokenizer> {
    let max_len = parse_max_token_length_param(params, "char_group tokenizer")?;
    let specs = match params.get("tokenize_on_chars") {
        None => Vec::new(),
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let Some(s) = item.as_str() else {
                    return Err(QuorixError::IllegalArgument {
                        reason: "char_group tokenizer [tokenize_on_chars] entries must be strings"
                            .to_owned(),
                    });
                };
                out.push(s.to_owned());
            }
            out
        }
        Some(_) => {
            return Err(QuorixError::IllegalArgument {
                reason:
                    "char_group tokenizer parameter [tokenize_on_chars] must be an array of strings"
                        .to_owned(),
            });
        }
    };
    Ok(BuiltTokenizer {
        tokenizer: Box::new(CharGroupTokenizer::new(specs, max_len)?),
        implicit_filter: None,
    })
}

fn build_mapping_char_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn CharFilter + Send + Sync>> {
    let Some(raw_mappings) = params.get("mappings") else {
        return Err(QuorixError::IllegalArgument {
            reason: "mapping requires either `mappings` or `mappings_path` to be configured"
                .to_owned(),
        });
    };
    let Some(items) = raw_mappings.as_array() else {
        return Err(QuorixError::IllegalArgument {
            reason: "mapping char_filter parameter [mappings] must be an array of strings"
                .to_owned(),
        });
    };
    let mut rules = Vec::with_capacity(items.len());
    for item in items {
        let Some(rule) = item.as_str() else {
            return Err(QuorixError::IllegalArgument {
                reason: "mapping char_filter entries in [mappings] must be strings".to_owned(),
            });
        };
        rules.push(rule);
    }
    Ok(Box::new(MappingCharFilter::from_rules(rules)?))
}

fn build_char_replace_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn CharFilter + Send + Sync>> {
    let pattern = match params.get("pattern") {
        Some(Value::String(s)) => s.as_str(),
        Some(_) => {
            return Err(QuorixError::IllegalArgument {
                reason: "char_replace char_filter parameter [pattern] must be a string".to_owned(),
            });
        }
        None => {
            return Err(QuorixError::IllegalArgument {
                reason: "char_replace char_filter requires a [pattern] string".to_owned(),
            });
        }
    };
    let replacement = match params.get("replacement") {
        Some(Value::String(s)) => s.as_str(),
        Some(_) => {
            return Err(QuorixError::IllegalArgument {
                reason: "char_replace char_filter parameter [replacement] must be a string"
                    .to_owned(),
            });
        }
        None => "",
    };
    Ok(Box::new(CharReplaceFilter::new(pattern, replacement)))
}

fn build_lowercase_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let language = match params.get("language") {
        None => CaseLanguage::Root,
        Some(Value::String(s)) => CaseLanguage::parse_opensearch_language(s)?,
        Some(_) => {
            return Err(QuorixError::IllegalArgument {
                reason: "lowercase filter parameter [language] must be a string".to_owned(),
            });
        }
    };
    Ok(Box::new(IcuLowercaseFilter::new(language)))
}

fn build_asciifolding_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let preserve_original =
        parse_bool_param(params, "preserve_original", false, "asciifolding filter")?;
    Ok(Box::new(AsciiFoldingFilter::with_preserve_original(
        preserve_original,
    )))
}

fn build_snowball_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let language = match params.get("language").or_else(|| params.get("name")) {
        None => SnowballLanguage::English,
        Some(Value::String(s)) => match s.parse::<SnowballLanguage>() {
            Ok(language) => language,
            // Languages the Snowball enum lacks (armenian, basque, ...) use the stemmer table.
            Err(_) => return Ok(Box::new(StemmerFilter::from_language(s)?)),
        },
        Some(_) => {
            return Err(QuorixError::IllegalArgument {
                reason: "snowball filter parameter [language] must be a string".to_owned(),
            });
        }
    };
    Ok(Box::new(SnowballStemmerFilter::new(language)))
}

fn build_stop_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let ignore_case = parse_bool_param(params, "ignore_case", false, "stop filter")?;
    let _remove_trailing = parse_bool_param(params, "remove_trailing", true, "stop filter")?;
    let words = if let Some(path) = parse_str_param(params, "stopwords_path", "stop filter")? {
        load_stopwords_from_path(path)?
    } else {
        match params.get("stopwords") {
            None => ENGLISH_STOP_WORDS.iter().map(|w| (*w).to_owned()).collect(),
            Some(Value::String(name)) => resolve_stop_words(&StopWordsConfig::Named(name.clone()))?,
            Some(Value::Array(arr)) => {
                let mut list = Vec::with_capacity(arr.len());
                for item in arr {
                    let Some(word) = item.as_str() else {
                        return Err(QuorixError::IllegalArgument {
                            reason: "stop filter [stopwords] array entries must be strings"
                                .to_owned(),
                        });
                    };
                    list.push(word.to_owned());
                }
                resolve_stop_words(&StopWordsConfig::List(list))?
            }
            Some(_) => {
                return Err(QuorixError::IllegalArgument {
                    reason: "stop filter [stopwords] must be a string or an array of strings"
                        .to_owned(),
                });
            }
        }
    };
    Ok(Box::new(StopWordFilter::with_ignore_case(
        words,
        ignore_case,
    )))
}

fn parse_string_array_param(
    params: &Map<String, Value>,
    key: &str,
    ctx: &str,
) -> QuorixResult<Option<Vec<String>>> {
    match params.get(key) {
        None => Ok(None),
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(s) = item.as_str() else {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("{ctx} [{key}] array entries must be strings"),
                    });
                };
                out.push(s.to_owned());
            }
            Ok(Some(out))
        }
        Some(Value::String(s)) => Ok(Some(vec![s.clone()])),
        Some(_) => Err(QuorixError::IllegalArgument {
            reason: format!("{ctx} [{key}] must be a string or an array of strings"),
        }),
    }
}

fn parse_str_param<'a>(
    params: &'a Map<String, Value>,
    key: &str,
    ctx: &str,
) -> QuorixResult<Option<&'a str>> {
    match params.get(key) {
        None => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.as_str())),
        Some(_) => Err(QuorixError::IllegalArgument {
            reason: format!("{ctx} [{key}] must be a string"),
        }),
    }
}

fn parse_synonym_config(params: &Map<String, Value>, ctx: &str) -> QuorixResult<SynonymConfig> {
    let rules = parse_string_array_param(params, "synonyms", ctx)?;
    if rules.is_none() && !params.contains_key("synonyms_path") {
        return Err(QuorixError::IllegalArgument {
            reason: "synonym requires either `synonyms` or `synonyms_path` to be configured"
                .to_owned(),
        });
    }
    let rules = rules.unwrap_or_default();
    let format = match parse_str_param(params, "format", ctx)? {
        Some("wordnet") => SynonymFormat::Wordnet,
        // any other value reads the rules as Solr, as OpenSearch does
        _ => SynonymFormat::Solr,
    };
    let expand = parse_bool_param(params, "expand", true, ctx)?;
    let lenient = parse_bool_param(params, "lenient", false, ctx)?;
    let updateable = parse_bool_param(params, "updateable", false, ctx)?;
    let ignore_case = parse_bool_param(params, "ignore_case", false, ctx)?;
    Ok(SynonymConfig {
        rules,
        format,
        expand,
        lenient,
        updateable,
        ignore_case,
    })
}

fn build_synonym_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let cfg = parse_synonym_config(params, "synonym filter")?;
    Ok(Box::new(SynonymFilter::from_config(&cfg)?))
}

fn build_synonym_graph_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let cfg = parse_synonym_config(params, "synonym_graph filter")?;
    Ok(Box::new(SynonymGraphFilter::from_config(&cfg)?))
}

fn parse_word_delimiter_config(
    params: &Map<String, Value>,
    ctx: &str,
) -> QuorixResult<WordDelimiterConfig> {
    let mut cfg = WordDelimiterConfig {
        generate_word_parts: parse_bool_param(params, "generate_word_parts", true, ctx)?,
        generate_number_parts: parse_bool_param(params, "generate_number_parts", true, ctx)?,
        catenate_words: parse_bool_param(params, "catenate_words", false, ctx)?,
        catenate_numbers: parse_bool_param(params, "catenate_numbers", false, ctx)?,
        catenate_all: parse_bool_param(params, "catenate_all", false, ctx)?,
        split_on_case_change: parse_bool_param(params, "split_on_case_change", true, ctx)?,
        split_on_numerics: parse_bool_param(params, "split_on_numerics", true, ctx)?,
        preserve_original: parse_bool_param(params, "preserve_original", false, ctx)?,
        stem_english_possessive: parse_bool_param(params, "stem_english_possessive", true, ctx)?,
        ..WordDelimiterConfig::default()
    };
    if let Some(words) = word_list_param(params, "protected_words", ctx)? {
        cfg.protected_words = words.into_iter().collect();
    }
    if let Some(table_lines) = parse_string_array_param(params, "type_table", ctx)? {
        for (idx, line) in table_lines.iter().enumerate() {
            let line_no = idx + 1;
            let trimmed = line.trim();
            // a `#` line without a rule is a comment
            if trimmed.starts_with('#') && !trimmed.contains("=>") {
                continue;
            }
            let Some((lhs, rhs)) = trimmed.split_once("=>") else {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("Line [{line_no}]: Invalid mapping rule: [{trimmed}]"),
                });
            };
            let lhs = crate::char_filters::try_unescape_rule(lhs.trim(), line_no)?;
            let ty = match rhs.trim() {
                "ALPHA" => crate::filters::word_delimiter::ALPHA,
                "ALPHANUM" => crate::filters::word_delimiter::ALPHANUM,
                "DIGIT" => crate::filters::word_delimiter::DIGIT,
                "LOWER" => crate::filters::word_delimiter::LOWER,
                "UPPER" => crate::filters::word_delimiter::UPPER,
                "SUBWORD_DELIM" => crate::filters::word_delimiter::SUBWORD_DELIM,
                _ => {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "Line [{line_no}]: Invalid mapping rule: [{trimmed}]. Illegal type."
                        ),
                    });
                }
            };
            let mut chars = lhs.chars();
            match (chars.next(), chars.next()) {
                (Some(ch), None) if ch.len_utf16() == 1 => {
                    cfg.type_table.insert(ch, ty);
                }
                _ => {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "Line [{line_no}]: Invalid mapping rule: [{trimmed}]. Only a single character is allowed."
                        ),
                    });
                }
            }
        }
    }
    Ok(cfg)
}

fn build_word_delimiter_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    Ok(Box::new(WordDelimiterFilter::new(
        parse_word_delimiter_config(params, "word_delimiter filter")?,
    )))
}

fn build_word_delimiter_graph_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let mut cfg = parse_word_delimiter_config(params, "word_delimiter_graph filter")?;
    cfg.adjust_offsets = parse_bool_param(
        params,
        "adjust_offsets",
        true,
        "word_delimiter_graph filter",
    )?;
    cfg.ignore_keywords = parse_bool_param(
        params,
        "ignore_keywords",
        false,
        "word_delimiter_graph filter",
    )?;
    Ok(Box::new(WordDelimiterGraphFilter::new(cfg)))
}

fn build_stemmer_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let lang = parse_str_param(params, "language", "stemmer filter")?
        .or(parse_str_param(params, "name", "stemmer filter")?)
        .unwrap_or("english");
    Ok(Box::new(StemmerFilter::from_language(lang)?))
}

fn build_stemmer_override_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let Some(rules) = parse_string_array_param(params, "rules", "stemmer_override filter")? else {
        return Err(QuorixError::IllegalArgument {
            reason:
                "stemmer override filter requires either `rules` or `rules_path` to be configured"
                    .to_owned(),
        });
    };
    Ok(Box::new(StemmerOverrideFilter::from_rules(&rules)?))
}

fn build_ngram_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let min_gram = parse_usize_param(params, "min_gram", 1, "ngram filter")?;
    let max_gram = parse_usize_param(params, "max_gram", 2, "ngram filter")?;
    let preserve_original = parse_bool_param(params, "preserve_original", false, "ngram filter")?;
    Ok(Box::new(NGramTokenFilter::new(
        min_gram,
        max_gram,
        preserve_original,
    )?))
}

fn build_edge_ngram_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let min_gram = parse_usize_param(params, "min_gram", 1, "edge_ngram filter")?;
    let max_gram = parse_usize_param(params, "max_gram", 2, "edge_ngram filter")?;
    let preserve_original =
        parse_bool_param(params, "preserve_original", false, "edge_ngram filter")?;
    let side = match parse_str_param(params, "side", "edge_ngram filter")? {
        None | Some("front") => EdgeNGramSide::Front,
        Some("back") => EdgeNGramSide::Back,
        Some(other) => {
            return Err(QuorixError::IllegalArgument {
                reason: format!("invalid side: {other}"),
            });
        }
    };
    Ok(Box::new(EdgeNGramTokenFilter::new(
        min_gram,
        max_gram,
        preserve_original,
        side,
    )?))
}

fn build_shingle_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let min_shingle_size = parse_usize_param(params, "min_shingle_size", 2, "shingle filter")?;
    let max_shingle_size = parse_usize_param(params, "max_shingle_size", 2, "shingle filter")?;
    let output_unigrams = parse_bool_param(params, "output_unigrams", true, "shingle filter")?;
    let shingle_diff =
        max_shingle_size as i64 - min_shingle_size as i64 + i64::from(output_unigrams);
    if shingle_diff > 3 {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "In Shingle TokenFilter the difference between max_shingle_size and min_shingle_size (and +1 if outputting unigrams) must be less than or equal to: [3] but was [{shingle_diff}]. This limit can be set by changing the [index.max_shingle_diff] index level setting."
            ),
        });
    }
    let output_unigrams_if_no_shingles = parse_bool_param(
        params,
        "output_unigrams_if_no_shingles",
        false,
        "shingle filter",
    )?;
    let token_separator = parse_str_param(params, "token_separator", "shingle filter")?
        .unwrap_or(" ")
        .to_owned();
    let filler_token = parse_str_param(params, "filler_token", "shingle filter")?
        .unwrap_or("_")
        .to_owned();
    Ok(Box::new(ShingleFilter::new(ShingleConfig {
        min_shingle_size,
        max_shingle_size,
        output_unigrams,
        output_unigrams_if_no_shingles,
        token_separator,
        filler_token,
    })?))
}

fn build_truncate_token_filter(
    params: &Map<String, Value>,
    version: u32,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let length = parse_usize_param(params, "length", 0, "truncate filter")?;
    if length < 1 {
        return Err(QuorixError::IllegalArgument {
            reason: "length parameter must be provided".to_owned(),
        });
    }
    Ok(Box::new(TruncateFilter::new_version(length, version)))
}

fn build_length_token_filter(
    params: &Map<String, Value>,
    version: u32,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let min = parse_usize_param(params, "min", 0, "length filter")?;
    let max = parse_usize_param(params, "max", usize::MAX, "length filter")?;
    Ok(Box::new(LengthFilter::new_version(min, max, version)?))
}

fn build_limit_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let max_token_count = parse_usize_param(params, "max_token_count", 1, "limit filter")?;
    if max_token_count == 0 {
        return Err(QuorixError::IllegalArgument {
            reason: "maxTokenCount must be greater than zero".to_owned(),
        });
    }
    let consume_all_tokens = parse_bool_param(params, "consume_all_tokens", false, "limit filter")?;
    Ok(Box::new(LimitTokenCountFilter::new(
        max_token_count,
        consume_all_tokens,
    )))
}

fn build_unique_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let only_on_same_position =
        parse_bool_param(params, "only_on_same_position", false, "unique filter")?;
    Ok(Box::new(UniqueTokenFilter::new(only_on_same_position)))
}

fn build_elision_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let articles = if let Some(path) = parse_str_param(params, "articles_path", "elision filter")? {
        load_stopwords_from_path(path)?
    } else if let Some(list) = parse_string_array_param(params, "articles", "elision filter")? {
        list
    } else {
        return Err(QuorixError::IllegalArgument {
            reason: "elision filter requires [articles] or [articles_path] setting".to_owned(),
        });
    };
    let articles_case = parse_bool_param(params, "articles_case", false, "elision filter")?;
    Ok(Box::new(ElisionFilter::new(articles, articles_case)))
}

fn build_cjk_bigram_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let ignored_scripts = parse_string_array_param(params, "ignored_scripts", "cjk_bigram filter")?
        .unwrap_or_default();
    let output_unigrams = parse_bool_param(params, "output_unigrams", false, "cjk_bigram filter")?;
    Ok(Box::new(CjkBigramFilter::new(
        ignored_scripts,
        output_unigrams,
    )))
}

fn build_keep_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    if params.contains_key("keep_words") && params.contains_key("keep_words_path") {
        return Err(QuorixError::IllegalArgument {
            reason: "keep requires either `keep_words` or `keep_words_path` to be configured"
                .to_owned(),
        });
    }
    let keep_words = word_list_param(params, "keep_words", "keep filter")?.ok_or_else(|| {
        QuorixError::IllegalArgument {
            reason: "keep requires either `keep_words` or `keep_words_path` to be configured"
                .to_owned(),
        }
    })?;
    let keep_words_case = parse_bool_param(params, "keep_words_case", false, "keep filter")?;
    Ok(Box::new(KeepWordsFilter::new(keep_words, keep_words_case)))
}

fn build_keep_types_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let types =
        parse_string_array_param(params, "types", "keep_types filter")?.ok_or_else(|| {
            QuorixError::IllegalArgument {
                reason: "keep_types requires `types` to be configured".to_owned(),
            }
        })?;
    let mode = match parse_str_param(params, "mode", "keep_types filter")? {
        None | Some("include") => KeepTypesMode::Include,
        Some("exclude") => KeepTypesMode::Exclude,
        Some(other) => {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "`keep_types` tokenfilter mode can only be [include] or [exclude] but was [{other}]."
                ),
            });
        }
    };
    Ok(Box::new(KeepTypesFilter::new(types, mode)))
}

fn build_keyword_marker_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let keywords = word_list_param(params, "keywords", "keyword_marker filter")?;
    let keywords_pattern = parse_str_param(params, "keywords_pattern", "keyword_marker filter")?;
    if keywords.is_none() && keywords_pattern.is_none() {
        return Err(QuorixError::IllegalArgument {
            reason: "keyword filter requires either `keywords`, `keywords_path`, or `keywords_pattern` to be configured".to_owned(),
        });
    }
    if keywords.is_some() && keywords_pattern.is_some() {
        return Err(QuorixError::IllegalArgument {
            reason: "cannot specify both `keywords_pattern` and `keywords` or `keywords_path`"
                .to_owned(),
        });
    }
    let keywords = keywords.unwrap_or_default();
    let ignore_case = parse_bool_param(params, "ignore_case", false, "keyword_marker filter")?;
    Ok(Box::new(KeywordMarkerFilter::new(
        keywords,
        keywords_pattern,
        ignore_case,
    )?))
}

fn build_pattern_capture_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let patterns = parse_string_array_param(params, "patterns", "pattern_capture filter")?
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "required setting 'patterns' is missing for token filter [__anonymous__pattern_capture]".to_owned(),
        })?;
    let preserve_original =
        parse_bool_param(params, "preserve_original", true, "pattern_capture filter")?;
    Ok(Box::new(PatternCaptureGroupFilter::new(
        &patterns,
        preserve_original,
    )?))
}

fn build_pattern_replace_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let pattern =
        parse_str_param(params, "pattern", "pattern_replace filter")?.ok_or_else(|| {
            QuorixError::IllegalArgument {
                reason: "pattern is missing for [__anonymous__pattern_replace] token filter of type 'pattern_replace'".to_owned(),
            }
        })?;
    let replacement = parse_str_param(params, "replacement", "pattern_replace filter")?
        .unwrap_or("")
        .to_owned();
    let all = parse_bool_param(params, "all", true, "pattern_replace filter")?;
    Ok(Box::new(PatternReplaceTokenFilter::new(
        pattern,
        replacement,
        all,
    )?))
}

fn build_phonetic_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let encoder_name =
        parse_str_param(params, "encoder", "phonetic filter")?.unwrap_or("metaphone");
    let encoder = encoder_name.parse::<PhoneticEncoder>()?;
    let replace = parse_bool_param(params, "replace", true, "phonetic filter")?;
    let max_code_len = parse_usize_param(params, "max_code_len", 0, "phonetic filter")?;
    Ok(Box::new(PhoneticFilter::new(
        encoder,
        replace,
        max_code_len,
    )))
}

fn script_source_param<'a>(params: &'a Map<String, Value>, owner: &str) -> QuorixResult<&'a str> {
    match params.get("script") {
        Some(Value::String(source)) => Ok(source.as_str()),
        Some(Value::Object(script)) => {
            if script.contains_key("id") {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("Cannot use stored scripts in tokenfilter [{owner}]"),
                });
            }
            script
                .get("source")
                .or_else(|| script.get("inline"))
                .and_then(Value::as_str)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("tokenfilter [{owner}] requires a script [source]"),
                })
        }
        _ => Err(QuorixError::IllegalArgument {
            reason: format!("tokenfilter [{owner}] requires a [script]"),
        }),
    }
}

fn delimiter_param(params: &Map<String, Value>, ctx: &str) -> QuorixResult<Option<char>> {
    match parse_str_param(params, "delimiter", ctx)? {
        None => Ok(None),
        Some(s) if s.chars().count() == 1 => Ok(s.chars().next()),
        Some(_) => Err(QuorixError::IllegalArgument {
            reason: "delimiter must be a one char value".to_owned(),
        }),
    }
}

fn word_list_param(
    params: &Map<String, Value>,
    key: &str,
    ctx: &str,
) -> QuorixResult<Option<Vec<String>>> {
    if let Some(words) = parse_string_array_param(params, key, ctx)? {
        return Ok(Some(words));
    }
    if let Some(path) = parse_str_param(params, &format!("{key}_path"), ctx)? {
        return load_stopwords_from_path(path).map(Some);
    }
    Ok(None)
}

fn build_common_grams_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let words = word_list_param(params, "common_words", "common_grams filter")?.ok_or_else(|| {
        QuorixError::IllegalArgument {
            reason: "missing or empty [common_words] or [common_words_path] configuration for common_grams token filter".to_owned(),
        }
    })?;
    let ignore_case = parse_bool_param(params, "ignore_case", false, "common_grams filter")?;
    let query_mode = parse_bool_param(params, "query_mode", false, "common_grams filter")?;
    Ok(Box::new(
        CommonGramsFilter::new(&words, ignore_case).with_query_mode(query_mode),
    ))
}

fn build_dictionary_decompounder(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let ctx = "dictionary_decompounder filter";
    let words = word_list_param(params, "word_list", ctx)?.ok_or_else(|| QuorixError::IllegalArgument {
        reason: "word_list must be provided for [dictionary_decompounder], either as a path to a file, or directly".to_owned(),
    })?;
    Ok(Box::new(DictionaryDecompounderFilter::new(
        &words,
        parse_usize_param(params, "min_word_size", 5, ctx)?,
        parse_usize_param(params, "min_subword_size", 2, ctx)?,
        parse_usize_param(params, "max_subword_size", 15, ctx)?,
        parse_bool_param(params, "only_longest_match", false, ctx)?,
        parse_bool_param(params, "ignore_case", false, ctx)?,
    )))
}

fn build_min_hash_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let ctx = "min_hash filter";
    let hash_count = parse_usize_param(params, "hash_count", 1, ctx)?;
    let bucket_count = parse_usize_param(params, "bucket_count", 512, ctx)?;
    let hash_set_size = parse_usize_param(params, "hash_set_size", 1, ctx)?;
    let with_rotation = parse_bool_param(params, "with_rotation", hash_set_size == 1, ctx)?;
    Ok(Box::new(MinHashFilter::new(
        hash_count,
        bucket_count,
        hash_set_size,
        with_rotation,
    )?))
}

fn build_predicate_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let source = match params.get("expression") {
        Some(Value::String(expression)) => expression.as_str(),
        _ => script_source_param(params, "predicate_token_filter")?,
    };
    Ok(Box::new(PredicateTokenFilter::from_expression(source)?))
}

fn build_icu_normalizer_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let name = parse_str_param(params, "name", "icu_normalizer filter")?.unwrap_or("nfkc_cf");
    let form = name.parse::<NormalizationForm>()?;
    let mode = parse_str_param(params, "mode", "icu_normalizer filter")?;
    let unicode_set_filter =
        parse_str_param(params, "unicode_set_filter", "icu_normalizer filter")?.map(str::to_owned);
    Ok(Box::new(IcuNormalizerFilter::new(
        form,
        mode,
        unicode_set_filter,
    )))
}

fn build_icu_folding_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let unicode_set_filter =
        parse_str_param(params, "unicode_set_filter", "icu_folding filter")?.map(str::to_owned);
    Ok(Box::new(IcuFoldingFilter::new(unicode_set_filter)))
}

fn build_icu_transform_token_filter(
    params: &Map<String, Value>,
) -> QuorixResult<Box<dyn TokenFilter + Send + Sync>> {
    let id = parse_str_param(params, "id", "icu_transform filter")?.ok_or_else(|| {
        QuorixError::IllegalArgument {
            reason: "icu_transform filter requires [id]".to_owned(),
        }
    })?;
    let dir = match parse_str_param(params, "dir", "icu_transform filter")? {
        None | Some("forward") => TransformDirection::Forward,
        Some("reverse") => TransformDirection::Reverse,
        Some(other) => {
            return Err(QuorixError::IllegalArgument {
                reason: format!("unknown icu_transform dir [{other}]"),
            });
        }
    };
    Ok(Box::new(IcuTransformFilter::new(id, dir)?))
}

fn execute_tokens(entry: &AnalyzerEntry, input_slices: &[&str]) -> Vec<AnalyzeToken> {
    let mut out = Vec::new();
    let mut scratch = AnalysisScratch::new();
    let mut position = -1i64;
    let mut offset_base = 0u32;

    for (idx, &elem) in input_slices.iter().enumerate() {
        if idx > 0 {
            position += i64::from(entry.position_increment_gap);
            offset_base = offset_base.saturating_add(entry.position_offset_gap);
        }
        let mut pipeline = entry.analyzer.pipeline(elem, &mut scratch);
        while let Some(tok) = pipeline.next_token() {
            position += i64::from(tok.pos_inc);
            let pos = u32::try_from(position.max(0)).unwrap_or(u32::MAX);
            out.push(AnalyzeToken {
                token: tok.text.to_owned(),
                start_offset: offset_base.saturating_add(tok.start_utf16),
                end_offset: offset_base.saturating_add(tok.end_utf16),
                token_type: tok.kind.as_str().to_owned(),
                position: pos,
                position_length: (tok.pos_len != 1).then_some(tok.pos_len),
            });
        }
        position += i64::from(pipeline.trailing_pos_inc());
        offset_base = offset_base.saturating_add(utf8_to_utf16_len(elem));
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn build_explain_token(
    text: &str,
    start_offset: u32,
    end_offset: u32,
    kind: TokenKind,
    position: u32,
    pos_len: u32,
    requested_attrs: &[String],
    term_freq: u32,
    keyword: Option<bool>,
) -> ExplainToken {
    let all = requested_attrs.is_empty();
    let wants = |attr: &str| all || requested_attrs.iter().any(|a| a == attr);
    ExplainToken {
        token: text.to_owned(),
        start_offset,
        end_offset,
        token_type: kind.as_str().to_owned(),
        position,
        bytes: wants("bytes").then(|| format_lucene_bytes(text)),
        position_length: wants("positionLength").then_some(pos_len),
        term_frequency: wants("termFrequency").then_some(term_freq),
        keyword: keyword.filter(|_| wants("keyword")),
    }
}

fn collect_explain_from_stages(
    stages: &[(TokenBuffer, u32)],
    input_slices: &[&str],
    pos_inc_gap: u32,
    offset_gap: u32,
    requested_attrs: &[String],
    show_keyword: bool,
) -> Vec<ExplainToken> {
    let mut out = Vec::new();
    let mut position = -1i64;
    let mut offset_base = 0u32;

    for (idx, ((buf, trailing), &elem)) in stages.iter().zip(input_slices.iter()).enumerate() {
        if idx > 0 {
            position += i64::from(pos_inc_gap);
            offset_base = offset_base.saturating_add(offset_gap);
        }
        for (tok, is_keyword, term_freq) in buf.iter_tokens_full() {
            position += i64::from(tok.pos_inc);
            let pos = u32::try_from(position.max(0)).unwrap_or(u32::MAX);
            out.push(build_explain_token(
                tok.text,
                offset_base.saturating_add(tok.start_utf16),
                offset_base.saturating_add(tok.end_utf16),
                tok.kind,
                pos,
                tok.pos_len,
                requested_attrs,
                term_freq,
                show_keyword.then_some(is_keyword),
            ));
        }
        position += i64::from(*trailing);
        offset_base = offset_base.saturating_add(utf8_to_utf16_len(elem));
    }

    out
}

fn execute_explain(
    entry: &AnalyzerEntry,
    input_slices: &[&str],
    requested_attrs: &[String],
) -> AnalyzeDetail {
    match &entry.explain_meta {
        AnalyzerExplainMeta::BuiltIn { name } => {
            let mut tokens = Vec::new();
            let mut scratch = AnalysisScratch::new();
            let mut position = -1i64;
            let mut offset_base = 0u32;

            for (idx, &elem) in input_slices.iter().enumerate() {
                if idx > 0 {
                    position += i64::from(entry.position_increment_gap);
                    offset_base = offset_base.saturating_add(entry.position_offset_gap);
                }
                let mut pipeline = entry.analyzer.pipeline(elem, &mut scratch);
                while let Some(tok) = pipeline.next_token() {
                    position += i64::from(tok.pos_inc);
                    let pos = u32::try_from(position.max(0)).unwrap_or(u32::MAX);
                    tokens.push(build_explain_token(
                        tok.text,
                        offset_base.saturating_add(tok.start_utf16),
                        offset_base.saturating_add(tok.end_utf16),
                        tok.kind,
                        pos,
                        tok.pos_len,
                        requested_attrs,
                        1,
                        None,
                    ));
                }
                position += i64::from(pipeline.trailing_pos_inc());
                offset_base = offset_base.saturating_add(utf8_to_utf16_len(elem));
            }

            AnalyzeDetail {
                custom_analyzer: false,
                analyzer: Some(AnalyzerDetail {
                    name: name.clone(),
                    tokens,
                }),
                charfilters: None,
                tokenizer: None,
                tokenfilters: None,
            }
        }
        AnalyzerExplainMeta::Custom {
            char_filter_names,
            tokenizer_name,
            implicit_lowercase,
            token_filter_names,
            token_filter_kinds,
        } => {
            let char_filters = entry.analyzer.char_filters();
            let mut current_texts: Vec<String> =
                input_slices.iter().map(|s| (*s).to_owned()).collect();
            let mut per_elem_correctors: Vec<Vec<OffsetCorrector>> = (0..input_slices.len())
                .map(|_| Vec::with_capacity(char_filters.len()))
                .collect();
            let mut charfilter_details = Vec::with_capacity(char_filters.len());

            for (cf, cf_name) in char_filters.iter().zip(char_filter_names.iter()) {
                let mut next_texts = Vec::with_capacity(current_texts.len());
                for (elem_idx, text) in current_texts.iter().enumerate() {
                    let mut out = String::with_capacity(text.len());
                    let mut corr = OffsetCorrector::new();
                    cf.apply(text, &mut out, &mut corr);
                    per_elem_correctors[elem_idx].push(corr);
                    next_texts.push(out);
                }
                charfilter_details.push(CharFilterDetail {
                    name: cf_name.clone(),
                    filtered_text: next_texts.clone(),
                });
                current_texts = next_texts;
            }

            let tokenizer = entry.analyzer.tokenizer();
            let token_filters = entry.analyzer.token_filters();
            let (implicit_filter, explicit_filters) = if *implicit_lowercase {
                (token_filters.first(), &token_filters[1..])
            } else {
                (None, token_filters)
            };

            let mut current_stages: Vec<(TokenBuffer, u32)> =
                Vec::with_capacity(current_texts.len());
            for (elem_idx, text) in current_texts.iter().enumerate() {
                let mut cursor = TokenizerCursor::new();
                tokenizer.reset_cursor(text, &mut cursor);
                let mut raw_buf = TokenBuffer::new();
                if tokenizer.tokenize_into(text, &mut raw_buf) {
                    raw_buf.correct_offsets(char_filters, &per_elem_correctors[elem_idx]);
                } else {
                    while let Some(mut tok) = tokenizer.next_token(text, &mut cursor) {
                        correct_token_offsets(
                            char_filters,
                            &per_elem_correctors[elem_idx],
                            &mut tok,
                        );
                        raw_buf.push_token_ref(tok);
                    }
                }
                let mut trailing = tokenizer.trailing_pos_inc(text, &cursor);
                if let Some(lc_filter) = implicit_filter {
                    let mut lc_buf = TokenBuffer::new();
                    let mut pending = 0u32;
                    run_filter_stage(lc_filter.as_ref(), &mut pending, &raw_buf, &mut lc_buf);
                    trailing = trailing.saturating_add(pending);
                    current_stages.push((lc_buf, trailing));
                } else {
                    current_stages.push((raw_buf, trailing));
                }
            }

            let tokenizer_detail = TokenDetail {
                name: tokenizer_name.clone(),
                tokens: collect_explain_from_stages(
                    &current_stages,
                    input_slices,
                    entry.position_increment_gap,
                    entry.position_offset_gap,
                    requested_attrs,
                    false,
                ),
            };

            let mut tokenfilter_details = Vec::with_capacity(explicit_filters.len());
            let mut show_keyword = false;
            for (idx, (tf, tf_name)) in explicit_filters
                .iter()
                .zip(token_filter_names.iter())
                .enumerate()
            {
                show_keyword |= token_filter_kinds.get(idx).copied().unwrap_or(false);
                let mut next_stages = Vec::with_capacity(current_stages.len());
                for (src_buf, trailing) in &current_stages {
                    let mut dst_buf = TokenBuffer::new();
                    let mut pending = 0u32;
                    run_filter_stage(tf.as_ref(), &mut pending, src_buf, &mut dst_buf);
                    next_stages.push((dst_buf, trailing.saturating_add(pending)));
                }
                tokenfilter_details.push(TokenDetail {
                    name: tf_name.clone(),
                    tokens: collect_explain_from_stages(
                        &next_stages,
                        input_slices,
                        entry.position_increment_gap,
                        entry.position_offset_gap,
                        requested_attrs,
                        show_keyword,
                    ),
                });
                current_stages = next_stages;
            }

            AnalyzeDetail {
                custom_analyzer: true,
                analyzer: None,
                charfilters: Some(charfilter_details),
                tokenizer: Some(tokenizer_detail),
                tokenfilters: Some(tokenfilter_details),
            }
        }
    }
}

/// Turns a comma separated string into a list, as OpenSearch list settings do.
fn list_from_string(value: &mut Value) {
    if let Value::String(text) = value {
        let items: Vec<Value> = text
            .split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(Value::from)
            .collect();
        *value = Value::Array(items);
    }
}

/// Rewrites the lenient forms of `settings.analysis` into the strict shape the typed config reads.
fn normalize_analysis_json(analysis: &mut Value) {
    let Some(root) = analysis.as_object_mut() else {
        return;
    };
    let mut extra_filters: Vec<(String, Value)> = Vec::new();
    if let Some(Value::Object(normalizers)) = root.get_mut("normalizer") {
        for def in normalizers.values_mut() {
            if let Value::Object(def) = def {
                for key in ["filter", "char_filter"] {
                    if let Some(list) = def.get_mut(key) {
                        list_from_string(list);
                    }
                }
            }
        }
    }
    if let Some(Value::Object(analyzers)) = root.get_mut("analyzer") {
        for (name, def) in analyzers.iter_mut() {
            let Value::Object(def) = def else { continue };
            def.entry("type").or_insert_with(|| Value::from("custom"));
            for key in ["filter", "char_filter"] {
                if let Some(list) = def.get_mut(key) {
                    list_from_string(list);
                }
            }
            if let Some(list) = def.get_mut("stopwords") {
                list_from_string(list);
            }
            match def.get("type").and_then(Value::as_str) {
                Some("chinese") => {
                    def.insert("type".to_owned(), Value::from("standard"));
                    def.entry("stopwords")
                        .or_insert_with(|| Value::from("_english_"));
                }
                Some("snowball") => {
                    let language = def
                        .get("language")
                        .cloned()
                        .unwrap_or_else(|| Value::from("English"));
                    let mut chain = vec![Value::from("lowercase")];
                    let default_words = language.as_str().and_then(|lang| {
                        let lang = lang.to_ascii_lowercase();
                        let lang = if lang == "german2" {
                            "german".to_owned()
                        } else {
                            lang
                        };
                        matches!(
                            lang.as_str(),
                            "danish"
                                | "dutch"
                                | "english"
                                | "finnish"
                                | "french"
                                | "german"
                                | "hungarian"
                                | "italian"
                                | "norwegian"
                                | "portuguese"
                                | "russian"
                                | "spanish"
                                | "swedish"
                        )
                        .then(|| Value::from(format!("_{lang}_")))
                    });
                    if let Some(words) = def.get("stopwords").cloned().or(default_words) {
                        let stop = format!("__{name}_stop");
                        extra_filters.push((
                            stop.clone(),
                            serde_json::json!({"type": "stop", "stopwords": words}),
                        ));
                        chain.push(Value::from(stop));
                    }
                    let stem = format!("__{name}_snowball");
                    extra_filters.push((
                        stem.clone(),
                        serde_json::json!({"type": "snowball", "language": language}),
                    ));
                    chain.push(Value::from(stem));
                    let mut custom = Map::new();
                    custom.insert("type".to_owned(), Value::from("custom"));
                    custom.insert("tokenizer".to_owned(), Value::from("standard"));
                    custom.insert("filter".to_owned(), Value::Array(chain));
                    *def = custom;
                }
                _ => {}
            }
        }
    }
    if !extra_filters.is_empty() {
        let filters = root
            .entry("filter")
            .or_insert_with(|| Value::Object(Map::new()));
        if let Some(filters) = filters.as_object_mut() {
            filters.extend(extra_filters);
        }
    }
}

/// Token filters whose factory refuses to be built without settings.
const FILTERS_REQUIRING_SETTINGS: &[&str] = &[
    "dictionary_decompounder",
    "hyphenation_decompounder",
    "keep",
    "keep_types",
    "keyword_marker",
    "pattern_capture",
    "pattern_replace",
    "stemmer_override",
    "synonym",
    "synonym_graph",
    "condition",
    "predicate_token_filter",
    "hunspell",
];

/// Message of a filter name that was removed from OpenSearch.
fn removed_filter_name(name: &str) -> Option<String> {
    match name {
        "standard" => Some("The [standard] token filter has been removed.".to_owned()),
        "nGram" => Some(
            "The [nGram] token filter name was deprecated in 6.4 and cannot be used in new indices. Please change the filter name to [ngram] instead."
                .to_owned(),
        ),
        "edgeNGram" => Some(
            "The [edgeNGram] token filter name was deprecated in 6.4 and cannot be used in new indices. Please change the filter name to [edge_ngram] instead."
                .to_owned(),
        ),
        _ => None,
    }
}

/// Message of a tokenizer name that was removed from OpenSearch.
fn removed_tokenizer_name(name: &str) -> Option<String> {
    match name {
        "nGram" => Some(
            "The [nGram] tokenizer name was deprecated pre 1.0. Please change the tokenizer name to [ngram] for indices created in versions 3.0 or higher instead."
                .to_owned(),
        ),
        "edgeNGram" => Some(
            "The [edgeNGram] tokenizer name was deprecated pre 1.0. Please change the tokenizer name to [edge_ngram] for indices created in versions 3.0 or higher instead."
                .to_owned(),
        ),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze_api::AnalyzeText;

    /// `(token, start, end, type, position, positionLength)` of an inline `_analyze` request.
    fn analyze_inline(
        tokenizer: &str,
        filters: serde_json::Value,
        text: &str,
    ) -> Vec<(String, u32, u32, String, u32, u32)> {
        let request: crate::analyze_api::AnalyzeRequest =
            serde_json::from_value(serde_json::json!({
                "tokenizer": tokenizer,
                "filter": filters,
                "text": text,
            }))
            .unwrap();
        AnalyzerRegistry::default()
            .analyze(&request)
            .unwrap()
            .tokens
            .unwrap()
            .into_iter()
            .map(|t| {
                (
                    t.token,
                    t.start_offset,
                    t.end_offset,
                    t.token_type,
                    t.position,
                    t.position_length.unwrap_or(1),
                )
            })
            .collect()
    }

    fn terms(tokens: &[(String, u32, u32, String, u32, u32)]) -> Vec<&str> {
        tokens.iter().map(|t| t.0.as_str()).collect()
    }

    #[test]
    fn shingles_cover_every_stacked_token() {
        // A stacked token (`catenate_all`) is its own shingle element, as in Lucene.
        let tokens = analyze_inline(
            "standard",
            serde_json::json!([
                {"type": "word_delimiter_graph", "preserve_original": true, "catenate_all": true},
                {"type": "shingle"}
            ]),
            "wi-fi x",
        );
        assert_eq!(terms(&tokens), ["wi", "wi fi", "fi", "fi x", "x"]);
        let shingle = &tokens[1];
        assert_eq!(
            (shingle.3.as_str(), shingle.4, shingle.5),
            ("shingle", 0, 2)
        );
    }

    #[test]
    fn common_grams_query_mode_keeps_grams_and_loose_words() {
        let tokens = analyze_inline(
            "standard",
            serde_json::json!([{"type": "common_grams", "common_words": ["the"], "query_mode": true}]),
            "the quick fox",
        );
        assert_eq!(terms(&tokens), ["the_quick", "quick", "fox"]);
        assert_eq!(
            (tokens[0].3.as_str(), tokens[0].4, tokens[0].5),
            ("gram", 0, 1)
        );
        assert_eq!(tokens[2].4, 2);
    }

    #[test]
    fn cjk_bigram_with_unigrams_interleaves_single_and_double() {
        let tokens = analyze_inline(
            "standard",
            serde_json::json!([{"type": "cjk_bigram", "output_unigrams": true}]),
            "日本語",
        );
        assert_eq!(terms(&tokens), ["日", "日本", "本", "本語", "語"]);
        assert_eq!(
            tokens
                .iter()
                .map(|t| (t.3.as_str(), t.4, t.5))
                .collect::<Vec<_>>(),
            [
                ("<SINGLE>", 0, 1),
                ("<DOUBLE>", 0, 2),
                ("<SINGLE>", 1, 1),
                ("<DOUBLE>", 1, 2),
                ("<SINGLE>", 2, 1)
            ]
        );
    }

    #[test]
    fn scandinavian_folding_drops_the_second_letter_of_a_pair() {
        let tokens = analyze_inline(
            "standard",
            serde_json::json!(["scandinavian_folding"]),
            "foo Bååt aaa",
        );
        assert_eq!(terms(&tokens), ["fo", "Baat", "aa"]);
    }

    #[test]
    fn pattern_capture_keeps_duplicates_in_pattern_order() {
        let tokens = analyze_inline(
            "whitespace",
            serde_json::json!([{"type": "pattern_capture", "patterns": ["(a)(b)", "(a)"]}]),
            "abab",
        );
        assert_eq!(terms(&tokens), ["abab", "a", "a", "b", "a", "a", "b"]);
    }

    #[test]
    fn fingerprint_ends_at_the_input_length() {
        let tokens = analyze_inline("whitespace", serde_json::json!(["fingerprint"]), "b a c a");
        assert_eq!(terms(&tokens), ["a b c"]);
        assert_eq!((tokens[0].1, tokens[0].2), (0, 7));
    }

    #[test]
    fn word_delimiter_type_table_overrides_a_character() {
        let tokens = analyze_inline(
            "whitespace",
            serde_json::json!([{"type": "word_delimiter", "split_on_numerics": false, "type_table": ["# This is a comment", "# => ALPHANUM"]}]),
            "text1 #text2",
        );
        assert_eq!(terms(&tokens), ["text1", "#text2"]);
    }

    #[test]
    fn stemmer_names_follow_opensearch() {
        let stem = |language: &str, word: &str| {
            analyze_inline(
                "keyword",
                serde_json::json!([{"type": "stemmer", "language": language}]),
                word,
            )[0]
            .0
            .clone()
        };
        assert_eq!(stem("light_spanish", "canciones"), "cancion");
        assert_eq!(stem("lightSpanish", "luces"), "luz");
        assert_eq!(stem("light_russian", "книгами"), "книг");
        assert_eq!(stem("light_finnish", "taloissa"), "talo");
        assert_eq!(stem("minimal_french", "journaux"), "journal");
        assert_eq!(stem("portuguese_rslp", "cantores"), "can");
        let request: crate::analyze_api::AnalyzeRequest =
            serde_json::from_value(serde_json::json!({
                "tokenizer": "keyword",
                "filter": [{"type": "stemmer", "language": "nonsense"}],
                "text": "a",
            }))
            .unwrap();
        let err = AnalyzerRegistry::default().analyze(&request).unwrap_err();
        assert!(
            err.to_string()
                .contains("Invalid stemmer class specified: Nonsense")
        );
    }

    #[test]
    fn analysis_settings_accept_single_strings_and_snowball_type() {
        let mut analysis = serde_json::json!({
            "analyzer": {
                "a": {"type": "custom", "tokenizer": "standard", "filter": "lowercase"},
                "s": {"type": "snowball", "language": "English"}
            }
        });
        normalize_analysis_json(&mut analysis);
        assert_eq!(
            analysis["analyzer"]["a"]["filter"],
            serde_json::json!(["lowercase"])
        );
        assert_eq!(analysis["analyzer"]["s"]["type"], "custom");
    }

    #[test]
    fn english_stop_words_exact_33_canonical_words() {
        assert_eq!(ENGLISH_STOP_WORDS.len(), 33);
        let expected = [
            "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into",
            "is", "it", "no", "not", "of", "on", "or", "such", "that", "the", "their", "then",
            "there", "these", "they", "this", "to", "was", "will", "with",
        ];
        assert_eq!(ENGLISH_STOP_WORDS, expected);

        let english = resolve_stop_words(&StopWordsConfig::Named("_english_".to_owned())).unwrap();
        assert_eq!(english.len(), 33);
        let none = resolve_stop_words(&StopWordsConfig::Named("_none_".to_owned())).unwrap();
        assert!(none.is_empty());
        let custom = resolve_stop_words(&StopWordsConfig::List(vec!["foo".to_owned()])).unwrap();
        assert_eq!(custom, vec!["foo"]);
        // an unknown `_name_` is a literal word, as in OpenSearch
        let literal = resolve_stop_words(&StopWordsConfig::Named("_klingon_".to_owned())).unwrap();
        assert_eq!(literal, vec!["_klingon_"]);
    }

    #[test]
    fn mapping_char_filter_longest_match_and_utf16_offsets() {
        let cf = MappingCharFilter::from_rules(["ph => f", "phone => tel", "& => and"]).unwrap();
        let analyzer = Analyzer::builder(WhitespaceTokenizer::new())
            .char_filter(cf)
            .build();
        let mut scratch = AnalysisScratch::new();
        let tokens = analyzer
            .pipeline("phone ph &", &mut scratch)
            .collect_owned();
        assert_eq!(tokens.len(), 3);
        assert_eq!(tokens[0].text, "tel");
        assert_eq!((tokens[0].start_utf16, tokens[0].end_utf16), (0, 5));
        assert_eq!(tokens[1].text, "f");
        assert_eq!((tokens[1].start_utf16, tokens[1].end_utf16), (6, 8));
        assert_eq!(tokens[2].text, "and");
        assert_eq!((tokens[2].start_utf16, tokens[2].end_utf16), (9, 10));

        assert!(MappingCharFilter::from_rules(["missing_arrow"]).is_err());
        assert!(MappingCharFilter::from_rules([" => x"]).is_err());
    }

    #[test]
    fn registry_apply_index_settings_is_atomic_on_error() {
        let mut registry = AnalyzerRegistry::with_builtins();
        let bad = serde_json::json!({
            "analysis": {
                "char_filter": {
                    "ok_cf": { "type": "mapping", "mappings": ["& => and"] }
                },
                "analyzer": {
                    "broken": {
                        "type": "custom",
                        "char_filter": ["ok_cf"],
                        "tokenizer": "does_not_exist",
                        "filter": ["lowercase"]
                    }
                }
            }
        });
        let err = registry.apply_index_settings_json(&bad).unwrap_err();
        assert_eq!(err.error_type(), "illegal_argument_exception");
        assert!(!registry.contains_analyzer("broken"));
        assert!(!registry.named_char_filters.contains_key("ok_cf"));
    }

    #[test]
    fn stop_word_filter_ignore_case_works_via_registry() {
        let mut registry = AnalyzerRegistry::with_builtins();
        let settings = serde_json::json!({
            "filter": {
                "ci_stop": {
                    "type": "stop",
                    "stopwords": ["THE", "And"],
                    "ignore_case": true
                }
            },
            "analyzer": {
                "ci_stop_ws": {
                    "type": "custom",
                    "tokenizer": "whitespace",
                    "filter": ["ci_stop"]
                }
            }
        });
        registry.apply_index_settings_json(&settings).unwrap();
        let resp = registry
            .analyze(&AnalyzeRequest {
                analyzer: Some("ci_stop_ws".to_owned()),
                text: Some(AnalyzeText::from("The Quick and Fox")),
                ..Default::default()
            })
            .unwrap();
        let toks = resp.tokens.unwrap();
        assert_eq!(toks.len(), 2);
        assert_eq!(toks[0].token, "Quick");
        assert_eq!(toks[0].position, 1);
        assert_eq!(toks[1].token, "Fox");
        assert_eq!(toks[1].position, 3);
    }

    #[test]
    fn changed_filters_and_tokenizers_match_opensearch() {
        let registry = AnalyzerRegistry::with_builtins();

        // char_group without tokenize_on_chars keeps the whole text as one token.
        let cg = registry
            .analyze(&AnalyzeRequest {
                tokenizer: Some(ComponentSpec::Inline(
                    serde_json::json!({ "type": "char_group" })
                        .as_object()
                        .unwrap()
                        .clone(),
                )),
                text: Some(AnalyzeText::from("a b-c")),
                ..Default::default()
            })
            .unwrap()
            .tokens
            .unwrap();
        assert_eq!(
            cg.iter().map(|t| t.token.as_str()).collect::<Vec<_>>(),
            vec!["a b-c"]
        );

        // keep_words_case defaults to false (case-sensitive); true ignores case.
        let keep_sensitive = analyze_inline(
            "standard",
            serde_json::json!([{ "type": "keep", "keep_words": ["quick", "dogs"] }]),
            "The Quick dogs",
        );
        assert_eq!(
            keep_sensitive
                .iter()
                .map(|t| t.0.as_str())
                .collect::<Vec<_>>(),
            vec!["dogs"]
        );
        let keep_insensitive = analyze_inline(
            "standard",
            serde_json::json!([{ "type": "keep", "keep_words": ["quick", "dogs"], "keep_words_case": true }]),
            "The Quick dogs",
        );
        assert_eq!(
            keep_insensitive
                .iter()
                .map(|t| t.0.as_str())
                .collect::<Vec<_>>(),
            vec!["Quick", "dogs"]
        );

        // minimal_galician only applies plural rules.
        let gl = analyze_inline(
            "standard",
            serde_json::json!(["lowercase", { "type": "stemmer", "language": "minimal_galician" }]),
            "os estudantes estudan nas escolas",
        );
        assert_eq!(
            gl.iter().map(|t| t.0.as_str()).collect::<Vec<_>>(),
            vec!["os", "estudante", "estudan", "na", "escola"]
        );

        // Numeric filter params accept strings; invalid strings return settings_exception.
        let num_str = analyze_inline(
            "standard",
            serde_json::json!([{ "type": "length", "min": "4" }]),
            "one four",
        );
        assert_eq!(
            num_str.iter().map(|t| t.0.as_str()).collect::<Vec<_>>(),
            vec!["four"]
        );
        let bad_num = registry
            .analyze(&AnalyzeRequest {
                tokenizer: Some(ComponentSpec::Name("standard".to_owned())),
                filter: Some(vec![ComponentSpec::Inline(
                    serde_json::json!({ "type": "length", "min": "x" })
                        .as_object()
                        .unwrap()
                        .clone(),
                )]),
                text: Some(AnalyzeText::from("one")),
                ..Default::default()
            })
            .unwrap_err();
        match bad_num {
            QuorixError::Typed {
                status: 400,
                error_type,
                ..
            } => assert_eq!(error_type, "settings_exception"),
            other => panic!("unexpected error: {other:?}"),
        }

        // greek analyzer folds dotted capital I to ASCII i.
        let gr = registry
            .analyze(&AnalyzeRequest {
                analyzer: Some("greek".to_owned()),
                text: Some(AnalyzeText::from("İstanbul'da")),
                ..Default::default()
            })
            .unwrap()
            .tokens
            .unwrap();
        assert_eq!(gr[0].token, "istanbul'da");

        // Without an index, built-in analyzers use gap 0; fingerprint still leaves trailing 1.
        let ws = registry
            .analyze_without_index(&AnalyzeRequest {
                analyzer: Some("whitespace".to_owned()),
                text: Some(AnalyzeText::Multiple(vec![
                    "a b".to_owned(),
                    "c d".to_owned(),
                ])),
                ..Default::default()
            })
            .unwrap()
            .tokens
            .unwrap();
        assert_eq!(
            ws.iter().map(|t| t.position).collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );
        let fp = registry
            .analyze_without_index(&AnalyzeRequest {
                analyzer: Some("fingerprint".to_owned()),
                text: Some(AnalyzeText::Multiple(vec![
                    "a b".to_owned(),
                    "c d".to_owned(),
                ])),
                ..Default::default()
            })
            .unwrap()
            .tokens
            .unwrap();
        assert_eq!(
            fp.iter().map(|t| t.position).collect::<Vec<_>>(),
            vec![0, 2]
        );

        // hyphenation_decompounder checks word_list first.
        let hy = registry
            .analyze(&AnalyzeRequest {
                tokenizer: Some(ComponentSpec::Name("standard".to_owned())),
                filter: Some(vec![ComponentSpec::Inline(
                    serde_json::json!({ "type": "hyphenation_decompounder", "hyphenation_patterns_path": "x" })
                        .as_object()
                        .unwrap()
                        .clone(),
                )]),
                text: Some(AnalyzeText::from("abc")),
                ..Default::default()
            })
            .unwrap_err();
        match hy {
            QuorixError::IllegalArgument { reason } => assert_eq!(
                reason,
                "word_list must be provided for [__anonymous__hyphenation_decompounder], either as a path to a file, or directly"
            ),
            other => panic!("unexpected error: {other:?}"),
        }

        // check_new_analysis rejects duplicate mapping keys and chained synonym arrows,
        // while apply_index_settings_json still opens existing index settings.
        let legacy = serde_json::json!({
            "analysis": {
                "char_filter": {
                    "dup": { "type": "mapping", "mappings": ["a => b", "a => c"] }
                },
                "filter": {
                    "bad_syn": { "type": "synonym", "synonyms": ["a => b => c"] }
                }
            }
        });
        assert!(check_new_analysis(&legacy).is_err());
        let mut legacy_reg = AnalyzerRegistry::with_builtins();
        legacy_reg.apply_index_settings_json(&legacy).unwrap();
    }

    #[test]
    fn stored_normalizer_with_tokenizer_loads() {
        let mut registry = AnalyzerRegistry::with_builtins();
        let legacy = serde_json::json!({
            "normalizer": {
                "nz": {
                    "filter": ["lowercase"],
                    "tokenizer": "standard"
                }
            }
        });
        registry
            .apply_index_settings_json(&legacy)
            .expect("stored normalizer with tokenizer must still load");
    }

    #[test]
    fn analysis_version_gates_package2_repairs() {
        let run = |version: u32, req: serde_json::Value| -> Vec<(String, String)> {
            let reg = AnalyzerRegistry::with_builtins_version(version);
            let parsed: AnalyzeRequest = serde_json::from_value(req).expect("req");
            reg.analyze(&parsed)
                .expect("analyze")
                .tokens
                .into_iter()
                .flatten()
                .map(|t| (t.token, t.token_type))
                .collect()
        };
        let texts = |version: u32, req: serde_json::Value| -> Vec<String> {
            run(version, req).into_iter().map(|(t, _)| t).collect()
        };

        // 1. html_strip unclosed quote
        let q_html = serde_json::json!({
            "char_filter": ["html_strip"],
            "tokenizer": "standard",
            "text": "<a href=\"https://x.com>link</a> after"
        });
        assert_eq!(texts(2, q_html.clone()), ["link", "after"]);
        assert_eq!(
            texts(1, q_html),
            ["a", "href", "https", "x.com", "link", "after"]
        );

        // 2. html_strip numeric surrogate entity
        let q_sur = serde_json::json!({
            "char_filter": ["html_strip"],
            "tokenizer": "standard",
            "text": "a &#xD800; b"
        });
        assert_eq!(texts(2, q_sur.clone()), ["a", "b"]);
        assert_eq!(texts(1, q_sur), ["a", "xD800", "b"]);

        // 3. pattern_replace $1_ on plain regex
        let q_pr = serde_json::json!({
            "char_filter": [{"type": "pattern_replace", "pattern": "(\\d+)-(\\d+)", "replacement": "$1_$2"}],
            "tokenizer": "keyword",
            "text": "12-345"
        });
        assert_eq!(texts(2, q_pr.clone()), ["12_345"]);
        assert_eq!(texts(1, q_pr), ["345"]);

        // 4. pattern_replace CASE_INSENSITIVE without UNICODE_CASE
        let q_ci = serde_json::json!({
            "char_filter": [{"type": "pattern_replace", "pattern": "\u{00f6}", "replacement": "X", "flags": "CASE_INSENSITIVE"}],
            "tokenizer": "keyword",
            "text": "\u{00d6}deme \u{00f6}deme"
        });
        assert_eq!(texts(2, q_ci.clone()), ["\u{00d6}deme Xdeme"]);
        assert_eq!(texts(1, q_ci), ["Xdeme Xdeme"]);

        // 5. truncate UTF-16 code units
        let q_trunc = serde_json::json!({
            "tokenizer": "keyword",
            "filter": [{"type": "truncate", "length": 2}],
            "text": "\u{1f600}ab"
        });
        assert_eq!(texts(2, q_trunc.clone()), ["\u{1f600}"]);
        assert_eq!(texts(1, q_trunc), ["\u{1f600}a"]);

        // 6. length UTF-16 code units
        let q_len = serde_json::json!({
            "tokenizer": "standard",
            "filter": [{"type": "length", "min": 2, "max": 10}],
            "text": "h\u{0131}zl\u{0131} \u{1f9fe} ok"
        });
        assert_eq!(
            texts(2, q_len.clone()),
            ["h\u{0131}zl\u{0131}", "\u{1f9fe}", "ok"]
        );
        assert_eq!(texts(1, q_len), ["h\u{0131}zl\u{0131}", "ok"]);

        // 7. uax_url_email non-ASCII URL split, regional indicator flag emoji, bare domain <URL>
        let q_uax = serde_json::json!({
            "tokenizer": "uax_url_email",
            "text": "https://ornek.com.tr/destek/sipari\u{015f}?id=123 \u{1f1f9}\u{1f1f7} mail.com.tr"
        });
        let v2 = run(2, q_uax.clone());
        assert_eq!(
            v2,
            vec![
                (
                    "https://ornek.com.tr/destek/sipari".to_owned(),
                    "<URL>".to_owned()
                ),
                ("\u{015f}".to_owned(), "<ALPHANUM>".to_owned()),
                ("id".to_owned(), "<ALPHANUM>".to_owned()),
                ("123".to_owned(), "<NUM>".to_owned()),
                ("\u{1f1f9}\u{1f1f7}".to_owned(), "<EMOJI>".to_owned()),
                ("mail.com.tr".to_owned(), "<URL>".to_owned()),
            ]
        );
        let v1 = run(1, q_uax);
        assert_eq!(
            v1,
            vec![
                (
                    "https://ornek.com.tr/destek/sipari\u{015f}?id=123".to_owned(),
                    "<URL>".to_owned()
                ),
                ("mail.com.tr".to_owned(), "<ALPHANUM>".to_owned()),
            ]
        );

        // 8. html_strip broken quotes paired across tags/scripts match OpenSearch 3.10.1
        for (input, expected) in [
            (
                "<div>Unclosed <a href=\"https://x.com>link</a> fatura <script>a=\"</script>\";var y='after';</script> \u{00f6}deme</div>",
                vec![
                    "Unclosed",
                    "link",
                    "fatura",
                    "var",
                    "y",
                    "after",
                    "\u{00f6}deme",
                ],
            ),
            (
                "<a href=\"https://ornek.com.tr?a=1&b=2>WORD</a>\n<div class=\"msg\" data-info=\"\u{0130}stanbul > \u{0130}zmir\"><p>AFTER</p></div>",
                vec!["AFTER"],
            ),
            (
                "<a href=\"https://ornek.com.tr?a=1&b=2>WORD</a>\n<script type=\"text/javascript\">var fatura = \"x\"; log('gizli_script_token');</script> AFTER",
                vec!["var", "fatura", "x", "log", "gizli_script_token", "AFTER"],
            ),
            (
                "<div class=\"msg\" data-info=\"\u{0130}stanbul > \u{0130}zmir\"><p>OK</p></div>",
                vec!["OK"],
            ),
            ("<DIV CLASS='x' title='a>b'>OK</DIV>", vec!["OK"]),
            (
                "<script type=\"text/javascript\">var fatura = \"x\"; if (a < b && c > d) { log('gizli_script_token'); }</script> AFTER",
                vec!["AFTER"],
            ),
            (
                "<a href=\"http://x>mid</a> after \"quoted\" end",
                vec!["mid", "after", "quoted", "end"],
            ),
            (
                "<a href=\"http://x title=\"y>mid</a> after",
                vec!["mid", "after"],
            ),
            (
                "<a href=\"http://x\n>mid</a> \"q\" end",
                vec!["mid", "q", "end"],
            ),
        ] {
            let req = serde_json::json!({
                "char_filter": ["html_strip"],
                "tokenizer": "standard",
                "text": input
            });
            assert_eq!(texts(2, req), expected, "html_strip mismatch for: {input}");
        }

        // 9. Synthetic SAYT shingle analyzer resolves from base analyzer without unigrams.
        let reg = AnalyzerRegistry::with_builtins_version(2);
        let shingle = reg
            .get(&format!("{}2:turkish", crate::SAYT_SHINGLE_PREFIX))
            .expect("sayt shingle analyzer");
        let mut scratch = AnalysisScratch::new();
        let got: Vec<String> = shingle
            .pipeline("fatura \u{00f6}deme m\u{00fc}\u{015f}teri", &mut scratch)
            .collect_owned()
            .into_iter()
            .map(|t| t.text)
            .collect();
        assert_eq!(
            got,
            vec!["fatur \u{00f6}de", "\u{00f6}de m\u{00fc}\u{015f}ter"]
        );
        let single: Vec<String> = shingle
            .pipeline("fatura", &mut scratch)
            .collect_owned()
            .into_iter()
            .map(|t| t.text)
            .collect();
        assert!(single.is_empty(), "expected no unigram shingle: {single:?}");
    }
}
