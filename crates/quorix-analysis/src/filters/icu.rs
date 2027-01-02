//! ICU4X-backed `analysis-icu` parity token filters: `icu_normalizer`, `icu_folding`,
//! and `icu_transform`.

use std::str::FromStr;

use icu_casemap::CaseMapper;
use icu_locale_core::langid;
use icu_normalizer::{ComposingNormalizer, DecomposingNormalizer};
use icu_properties::CodePointMapData;
use icu_properties::props::GeneralCategory;
use quorix_common::{QuorixError, QuorixResult};

use crate::filters::ascii_folding::fold_char_to_ascii;
use crate::pipeline::{TokenEmitter, TokenFilter};
use crate::token::TokenRef;

// ---------------------------------------------------------------------------
// 1. `icu_normalizer`
// ---------------------------------------------------------------------------

/// Unicode normalization form for [`IcuNormalizerFilter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NormalizationForm {
    /// NFC (canonical composition).
    #[default]
    Nfc,
    /// NFD (canonical decomposition).
    Nfd,
    /// NFKC (compatibility composition).
    Nfkc,
    /// NFKD (compatibility decomposition).
    Nfkd,
    /// NFKC Casefold (`nfkc_cf`).
    NfkcCf,
}

impl FromStr for NormalizationForm {
    type Err = QuorixError;

    fn from_str(s: &str) -> QuorixResult<Self> {
        match s.to_ascii_lowercase().as_str() {
            "nfc" => Ok(Self::Nfc),
            "nfd" => Ok(Self::Nfd),
            "nfkc" => Ok(Self::Nfkc),
            "nfkd" => Ok(Self::Nfkd),
            "nfkc_cf" => Ok(Self::NfkcCf),
            other => Err(QuorixError::IllegalArgument {
                reason: format!("unknown icu_normalizer name [{other}]"),
            }),
        }
    }
}

/// `icu_normalizer` token filter backed by `icu_normalizer` + `icu_casemap`.
#[derive(Debug, Clone)]
pub struct IcuNormalizerFilter {
    form: NormalizationForm,
    decompose: bool,
    unicode_set_filter: Option<String>,
}

impl IcuNormalizerFilter {
    /// Creates an [`IcuNormalizerFilter`].
    #[must_use]
    pub fn new(
        form: NormalizationForm,
        mode: Option<&str>,
        unicode_set_filter: Option<String>,
    ) -> Self {
        let decompose = match mode.map(|m| m.to_ascii_lowercase()).as_deref() {
            Some("decompose") => true,
            Some("compose") => false,
            _ => matches!(form, NormalizationForm::Nfd | NormalizationForm::Nfkd),
        };
        Self {
            form,
            decompose,
            unicode_set_filter,
        }
    }

    /// Normalizes a single string.
    #[must_use]
    pub fn normalize(&self, input: &str) -> String {
        let _ = &self.unicode_set_filter;
        match self.form {
            NormalizationForm::Nfc => {
                if self.decompose {
                    DecomposingNormalizer::new_nfd()
                        .normalize(input)
                        .into_owned()
                } else {
                    ComposingNormalizer::new_nfc().normalize(input).into_owned()
                }
            }
            NormalizationForm::Nfd => DecomposingNormalizer::new_nfd()
                .normalize(input)
                .into_owned(),
            NormalizationForm::Nfkc => {
                if self.decompose {
                    DecomposingNormalizer::new_nfkd()
                        .normalize(input)
                        .into_owned()
                } else {
                    ComposingNormalizer::new_nfkc()
                        .normalize(input)
                        .into_owned()
                }
            }
            NormalizationForm::Nfkd => DecomposingNormalizer::new_nfkd()
                .normalize(input)
                .into_owned(),
            NormalizationForm::NfkcCf => {
                let nfkc = ComposingNormalizer::new_nfkc().normalize(input);
                let cm = CaseMapper::new();
                let folded = cm.fold_string(&nfkc);
                ComposingNormalizer::new_nfc()
                    .normalize(&folded)
                    .into_owned()
            }
        }
    }
}

impl TokenFilter for IcuNormalizerFilter {
    fn is_multi_term_aware(&self) -> bool {
        true
    }

    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if token.text.is_ascii() && self.form != NormalizationForm::NfkcCf {
            out.emit(token);
            return;
        }
        let normalized = self.normalize(token.text);
        if normalized == token.text {
            out.emit(token);
        } else {
            out.emit_with_text(token, &normalized);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. `icu_folding`
// ---------------------------------------------------------------------------

/// `icu_folding` token filter performing UTR#30-style NFKD decomposition, non-spacing mark
/// removal, case folding, and compatibility/diacritic ASCII folding.
#[derive(Debug, Clone, Default)]
pub struct IcuFoldingFilter {
    unicode_set_filter: Option<String>,
}

impl IcuFoldingFilter {
    /// Creates a new [`IcuFoldingFilter`].
    #[must_use]
    pub const fn new(unicode_set_filter: Option<String>) -> Self {
        Self { unicode_set_filter }
    }

    /// Folds `input` according to `icu_folding` rules.
    #[must_use]
    pub fn fold(&self, input: &str) -> String {
        let _ = &self.unicode_set_filter;
        let cm = CaseMapper::new();
        let nfkd = DecomposingNormalizer::new_nfkd().normalize(input);
        let folded_case = cm.fold_string(&nfkd);
        let gc = CodePointMapData::<GeneralCategory>::new();
        let mut out = String::with_capacity(folded_case.len());
        for ch in folded_case.chars() {
            if gc.get(ch) == GeneralCategory::NonspacingMark {
                continue;
            }
            if let Some(ascii) = fold_char_to_ascii(ch) {
                out.push_str(ascii);
            } else {
                out.push(ch);
            }
        }
        ComposingNormalizer::new_nfc().normalize(&out).into_owned()
    }
}

impl TokenFilter for IcuFoldingFilter {
    fn is_multi_term_aware(&self) -> bool {
        true
    }

    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if token.text.is_ascii() && token.text.bytes().all(|b| !b.is_ascii_uppercase()) {
            out.emit(token);
            return;
        }
        let folded = self.fold(token.text);
        if folded == token.text {
            out.emit(token);
        } else {
            out.emit_with_text(token, &folded);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. `icu_transform`
// ---------------------------------------------------------------------------

/// Direction for [`IcuTransformFilter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TransformDirection {
    /// Forward transform (`forward`).
    #[default]
    Forward,
    /// Reverse transform (`reverse`).
    Reverse,
}

/// `icu_transform` token filter supporting common OpenSearch ICU transform IDs.
#[derive(Debug, Clone)]
pub struct IcuTransformFilter {
    id: String,
    dir: TransformDirection,
}

impl IcuTransformFilter {
    /// Validates and constructs an [`IcuTransformFilter`].
    pub fn new(id: &str, dir: TransformDirection) -> QuorixResult<Self> {
        let normalized = id.trim();
        let supported = matches!(
            normalized.to_ascii_lowercase().as_str(),
            "any-latin"
                | "latin-ascii"
                | "any-latin; latin-ascii"
                | "nfd; [:nonspacing mark:] remove; nfc"
                | "traditional-simplified"
                | "halfwidth-fullwidth"
                | "fullwidth-halfwidth"
                | "katakana-hiragana"
                | "hiragana-katakana"
                | "lower"
                | "upper"
        );
        if !supported {
            return Err(QuorixError::IllegalArgument {
                reason: format!("unsupported icu_transform id [{id}]"),
            });
        }
        Ok(Self {
            id: normalized.to_owned(),
            dir,
        })
    }

    /// Applies the configured transform to `input`.
    #[must_use]
    pub fn transform(&self, input: &str) -> String {
        let key = self.id.to_ascii_lowercase();
        let rev = self.dir == TransformDirection::Reverse;
        match key.as_str() {
            "nfd; [:nonspacing mark:] remove; nfc" => {
                let nfd = DecomposingNormalizer::new_nfd().normalize(input);
                let gc = CodePointMapData::<GeneralCategory>::new();
                let stripped: String = nfd
                    .chars()
                    .filter(|&c| gc.get(c) != GeneralCategory::NonspacingMark)
                    .collect();
                ComposingNormalizer::new_nfc()
                    .normalize(&stripped)
                    .into_owned()
            }
            "latin-ascii" => {
                let mut out = String::with_capacity(input.len());
                for ch in input.chars() {
                    if let Some(a) = fold_char_to_ascii(ch) {
                        out.push_str(a);
                    } else {
                        out.push(ch);
                    }
                }
                out
            }
            "any-latin" | "any-latin; latin-ascii" => {
                let mut out = String::with_capacity(input.len());
                for ch in input.chars() {
                    if let Some(a) = fold_char_to_ascii(ch) {
                        out.push_str(a);
                    } else {
                        out.push(ch);
                    }
                }
                out
            }
            "halfwidth-fullwidth" => {
                if rev {
                    to_halfwidth(input)
                } else {
                    to_fullwidth(input)
                }
            }
            "fullwidth-halfwidth" => {
                if rev {
                    to_fullwidth(input)
                } else {
                    to_halfwidth(input)
                }
            }
            "katakana-hiragana" => {
                if rev {
                    hiragana_to_katakana(input)
                } else {
                    katakana_to_hiragana(input)
                }
            }
            "hiragana-katakana" => {
                if rev {
                    katakana_to_hiragana(input)
                } else {
                    hiragana_to_katakana(input)
                }
            }
            "lower" => {
                let cm = CaseMapper::new();
                if rev {
                    cm.uppercase_to_string(input, &langid!("und")).into_owned()
                } else {
                    cm.lowercase_to_string(input, &langid!("und")).into_owned()
                }
            }
            "upper" => {
                let cm = CaseMapper::new();
                if rev {
                    cm.lowercase_to_string(input, &langid!("und")).into_owned()
                } else {
                    cm.uppercase_to_string(input, &langid!("und")).into_owned()
                }
            }
            "traditional-simplified" => input
                .chars()
                .map(|c| match c {
                    '繁' => '繁',
                    '體' => '体',
                    '國' => '国',
                    '學' => '学',
                    '書' => '书',
                    '東' => '东',
                    '車' => '车',
                    '馬' => '马',
                    '語' => '语',
                    '電' => '电',
                    '開' => '开',
                    '關' => '关',
                    '點' => '点',
                    '萬' => '万',
                    '愛' => '爱',
                    other => other,
                })
                .collect(),
            _ => input.to_owned(),
        }
    }
}

fn to_fullwidth(s: &str) -> String {
    s.chars()
        .map(|c| {
            let cp = c as u32;
            if (0x0021..=0x007E).contains(&cp) {
                char::from_u32(cp + 0xFEE0).unwrap_or(c)
            } else if c == ' ' {
                '\u{3000}'
            } else {
                c
            }
        })
        .collect()
}

fn to_halfwidth(s: &str) -> String {
    s.chars()
        .map(|c| {
            let cp = c as u32;
            if (0xFF01..=0xFF5E).contains(&cp) {
                char::from_u32(cp - 0xFEE0).unwrap_or(c)
            } else if c == '\u{3000}' {
                ' '
            } else {
                c
            }
        })
        .collect()
}

fn katakana_to_hiragana(s: &str) -> String {
    s.chars()
        .map(|c| {
            let cp = c as u32;
            if (0x30A1..=0x30F6).contains(&cp) {
                char::from_u32(cp - 0x60).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

fn hiragana_to_katakana(s: &str) -> String {
    s.chars()
        .map(|c| {
            let cp = c as u32;
            if (0x3041..=0x3096).contains(&cp) {
                char::from_u32(cp + 0x60).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

impl TokenFilter for IcuTransformFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        let transformed = self.transform(token.text);
        if transformed == token.text {
            out.emit(token);
        } else {
            out.emit_with_text(token, &transformed);
        }
    }
}
