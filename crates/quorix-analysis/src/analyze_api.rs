//! OpenSearch 3.10.1 `POST /_analyze` and `POST /{index}/_analyze` request/response DTOs
//! (`indices.analyze`).

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Text input accepted by OpenSearch `_analyze`: either a single string or an array of strings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnalyzeText {
    /// Single text value.
    Single(String),
    /// Multi-value text array analyzed with `position_increment_gap` and offset gap between items.
    Multiple(Vec<String>),
}

impl AnalyzeText {
    /// Returns borrowed views over the contained text elements in order.
    #[must_use]
    pub fn as_slices(&self) -> Vec<&str> {
        match self {
            Self::Single(s) => vec![s.as_str()],
            Self::Multiple(items) => items.iter().map(String::as_str).collect(),
        }
    }
}

impl From<&str> for AnalyzeText {
    fn from(value: &str) -> Self {
        Self::Single(value.to_owned())
    }
}

impl From<String> for AnalyzeText {
    fn from(value: String) -> Self {
        Self::Single(value)
    }
}

impl From<Vec<String>> for AnalyzeText {
    fn from(values: Vec<String>) -> Self {
        Self::Multiple(values)
    }
}

impl From<&[&str]> for AnalyzeText {
    fn from(values: &[&str]) -> Self {
        Self::Multiple(values.iter().map(|s| (*s).to_owned()).collect())
    }
}

/// Reference to a tokenizer, char filter, or token filter in an [`AnalyzeRequest`]:
/// either a registered component name or an inline configuration object with a `"type"` field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ComponentSpec {
    /// Name of a built-in or index-registered component (e.g. `"standard"`).
    Name(String),
    /// Inline component configuration (e.g. `{ "type": "whitespace", "max_token_length": 10 }`).
    Inline(Map<String, Value>),
}

impl From<&str> for ComponentSpec {
    fn from(name: &str) -> Self {
        Self::Name(name.to_owned())
    }
}

impl From<String> for ComponentSpec {
    fn from(name: String) -> Self {
        Self::Name(name)
    }
}

/// Reads a single value or a list as a list.
fn one_or_many<'de, D, T>(deserializer: D) -> Result<Option<Vec<T>>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany<T> {
        Many(Vec<T>),
        One(T),
    }
    Ok(
        Option::<OneOrMany<T>>::deserialize(deserializer)?.map(|v| match v {
            OneOrMany::Many(items) => items,
            OneOrMany::One(item) => vec![item],
        }),
    )
}

/// Request body for OpenSearch 3.10.1 `POST /_analyze` and `POST /{index}/_analyze`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AnalyzeRequest {
    /// Name of a built-in or configured analyzer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analyzer: Option<String>,
    /// Tokenizer name or inline configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer: Option<ComponentSpec>,
    /// Character filters run sequentially before tokenization.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "one_or_many"
    )]
    pub char_filter: Option<Vec<ComponentSpec>>,
    /// Token filters run sequentially after tokenization.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "one_or_many"
    )]
    pub filter: Option<Vec<ComponentSpec>>,
    /// Text or array of text values to analyze.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<AnalyzeText>,
    /// When `true`, returns stage-by-stage `detail` breakdown instead of `tokens`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explain: Option<bool>,
    /// Optional list of attribute names limiting which optional fields appear in `explain` output.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "one_or_many"
    )]
    pub attributes: Option<Vec<String>>,
    /// Target index field name (requires index mapping context).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    /// Normalizer name for single-token normalization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalizer: Option<String>,
}

/// Token emitted in a standard (non-`explain`) [`AnalyzeResponse`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnalyzeToken {
    /// Token string.
    pub token: String,
    /// Inclusive starting offset in UTF-16 code units.
    pub start_offset: u32,
    /// Exclusive ending offset in UTF-16 code units.
    pub end_offset: u32,
    /// Canonical OpenSearch/Lucene token type (for example `"<ALPHANUM>"` or `"word"`).
    #[serde(rename = "type")]
    pub token_type: String,
    /// 0-based token position derived from cumulative `pos_inc`.
    pub position: u32,
    /// Graph position length when different from `1` (omitted otherwise).
    #[serde(rename = "positionLength", skip_serializing_if = "Option::is_none")]
    pub position_length: Option<u32>,
}

/// Detailed token entry emitted inside `detail` when `explain: true`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExplainToken {
    /// Token string.
    pub token: String,
    /// Inclusive starting offset in UTF-16 code units.
    pub start_offset: u32,
    /// Exclusive ending offset in UTF-16 code units.
    pub end_offset: u32,
    /// Canonical OpenSearch/Lucene token type.
    #[serde(rename = "type")]
    pub token_type: String,
    /// 0-based token position derived from cumulative `pos_inc`.
    pub position: u32,
    /// Lucene hex-byte representation of the UTF-8 token text (for example `"[68 65 6c 6c 6f]"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<String>,
    /// Graph position length (`1` for ordinary tokens).
    #[serde(
        rename = "positionLength",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub position_length: Option<u32>,
    /// Term frequency attribute (`1` for standard tokens).
    #[serde(
        rename = "termFrequency",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub term_frequency: Option<u32>,
    /// Keyword attribute when requested or present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keyword: Option<bool>,
}

/// Formats UTF-8 bytes of `text` using Lucene's bracketed lowercase hex format (`"[68 69]"`).
#[must_use]
pub(crate) fn format_lucene_bytes(text: &str) -> String {
    if text.is_empty() {
        return "[]".to_owned();
    }
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(bytes.len() * 3 + 1);
    out.push('[');
    for (idx, b) in bytes.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        let _ = write!(&mut out, "{b:02x}");
    }
    out.push(']');
    out
}

/// Character filter output captured in [`AnalyzeDetail`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CharFilterDetail {
    /// Name of the character filter.
    pub name: String,
    /// Text values emitted by this character filter stage (one entry per input text element).
    pub filtered_text: Vec<String>,
}

/// Tokenizer or token filter output captured in [`AnalyzeDetail`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenDetail {
    /// Name of the tokenizer or token filter.
    pub name: String,
    /// Tokens produced by this stage.
    pub tokens: Vec<ExplainToken>,
}

/// Single-analyzer output captured in [`AnalyzeDetail`] for built-in analyzers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnalyzerDetail {
    /// Name of the analyzer.
    pub name: String,
    /// Tokens produced by the analyzer.
    pub tokens: Vec<ExplainToken>,
}

/// Stage-by-stage breakdown returned when `explain: true`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnalyzeDetail {
    /// `true` when executed as a custom or ad-hoc component pipeline.
    pub custom_analyzer: bool,
    /// Whole-analyzer output (present for non-custom analyzers).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analyzer: Option<AnalyzerDetail>,
    /// Per-char-filter intermediate texts (present for custom/ad-hoc analyzers).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub charfilters: Option<Vec<CharFilterDetail>>,
    /// Tokenizer output (present for custom/ad-hoc analyzers).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer: Option<TokenDetail>,
    /// Per-token-filter intermediate tokens (present for custom/ad-hoc analyzers).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenfilters: Option<Vec<TokenDetail>>,
}

/// Response payload for OpenSearch 3.10.1 `POST /_analyze` and `POST /{index}/_analyze`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnalyzeResponse {
    /// Token list when `explain` is omitted or `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<Vec<AnalyzeToken>>,
    /// Detailed breakdown when `explain` is `true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<AnalyzeDetail>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analyze_request_deserializes_single_multiple_and_inline_specs() {
        let raw = r#"{
            "tokenizer": { "type": "whitespace", "max_token_length": 10 },
            "char_filter": ["mapping_cf", { "type": "char_replace", "pattern": "&", "replacement": "and" }],
            "filter": ["lowercase", { "type": "stop", "stopwords": ["the"] }],
            "text": ["hello", "world"],
            "explain": true,
            "attributes": ["bytes", "keyword"]
        }"#;
        let req: AnalyzeRequest = serde_json::from_str(raw).expect("parse request");
        assert!(matches!(req.tokenizer, Some(ComponentSpec::Inline(_))));
        assert_eq!(req.char_filter.as_ref().unwrap().len(), 2);
        assert_eq!(req.filter.as_ref().unwrap().len(), 2);
        assert_eq!(
            req.text.as_ref().unwrap().as_slices(),
            vec!["hello", "world"]
        );
        assert_eq!(req.explain, Some(true));
        assert_eq!(
            req.attributes.as_deref(),
            Some(&["bytes".to_owned(), "keyword".to_owned()][..])
        );

        let single = AnalyzeRequest {
            analyzer: Some("standard".to_owned()),
            text: Some(AnalyzeText::from("Hello")),
            ..Default::default()
        };
        let encoded = serde_json::to_string(&single).expect("serialize request");
        assert_eq!(encoded, r#"{"analyzer":"standard","text":"Hello"}"#);
        let decoded: AnalyzeRequest = serde_json::from_str(&encoded).expect("round-trip");
        assert_eq!(decoded, single);
    }

    #[test]
    fn analyze_response_and_explain_bytes_round_trip() {
        assert_eq!(format_lucene_bytes(""), "[]");
        assert_eq!(format_lucene_bytes("hi"), "[68 69]");
        assert_eq!(format_lucene_bytes("🚀"), "[f0 9f 9a 80]");

        let resp = AnalyzeResponse {
            tokens: Some(vec![AnalyzeToken {
                token: "quick".to_owned(),
                start_offset: 4,
                end_offset: 9,
                token_type: "<ALPHANUM>".to_owned(),
                position: 1,
                position_length: None,
            }]),
            detail: None,
        };
        let json = serde_json::to_string(&resp).expect("serialize tokens response");
        assert_eq!(
            json,
            r#"{"tokens":[{"token":"quick","start_offset":4,"end_offset":9,"type":"<ALPHANUM>","position":1}]}"#
        );
        let parsed: AnalyzeResponse = serde_json::from_str(&json).expect("round-trip");
        assert_eq!(parsed, resp);

        let detail_resp = AnalyzeResponse {
            tokens: None,
            detail: Some(AnalyzeDetail {
                custom_analyzer: false,
                analyzer: Some(AnalyzerDetail {
                    name: "standard".to_owned(),
                    tokens: vec![ExplainToken {
                        token: "hi".to_owned(),
                        start_offset: 0,
                        end_offset: 2,
                        token_type: "<ALPHANUM>".to_owned(),
                        position: 0,
                        bytes: Some("[68 69]".to_owned()),
                        position_length: Some(1),
                        term_frequency: Some(1),
                        keyword: None,
                    }],
                }),
                charfilters: None,
                tokenizer: None,
                tokenfilters: None,
            }),
        };
        let detail_json = serde_json::to_string(&detail_resp).expect("serialize detail");
        assert_eq!(
            detail_json,
            r#"{"detail":{"custom_analyzer":false,"analyzer":{"name":"standard","tokens":[{"token":"hi","start_offset":0,"end_offset":2,"type":"<ALPHANUM>","position":0,"bytes":"[68 69]","positionLength":1,"termFrequency":1}]}}}"#
        );
    }
}
