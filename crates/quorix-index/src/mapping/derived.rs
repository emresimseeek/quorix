//! OpenSearch 3.10.1 `derived` field mapping schema.
//!
//! Defines `DerivedFieldType`, `DerivedScriptDef`, and `DerivedFieldSpec` used by both
//! index mappings (`mappings.derived.<name>`) and search requests (`derived.<name>`).

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{QuorixError, QuorixResult};
use serde::{Deserialize, Serialize};

/// Supported OpenSearch 3.10.1 `derived` field types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DerivedFieldType {
    Keyword,
    Long,
    Double,
    Float,
    Text,
    Boolean,
    Date,
    Ip,
    GeoPoint,
    Object,
}

fn mapper_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::MapperParsing {
        index: None,
        reason: reason.into(),
        caused_by: None,
    }
}

impl DerivedFieldType {
    /// Parses a `derived` field type name (case-sensitive OpenSearch canonical names).
    pub fn parse(raw: &str) -> QuorixResult<Self> {
        match raw {
            "keyword" => Ok(Self::Keyword),
            "long" => Ok(Self::Long),
            "double" => Ok(Self::Double),
            "float" => Ok(Self::Float),
            "text" => Ok(Self::Text),
            "boolean" => Ok(Self::Boolean),
            "date" => Ok(Self::Date),
            "ip" => Ok(Self::Ip),
            "geo_point" => Ok(Self::GeoPoint),
            "object" => Ok(Self::Object),
            other => Err(mapper_err(format!(
                "Type [{other}] isn't supported in Derived field context."
            ))),
        }
    }

    /// Returns the canonical OpenSearch JSON type name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Keyword => "keyword",
            Self::Long => "long",
            Self::Double => "double",
            Self::Float => "float",
            Self::Text => "text",
            Self::Boolean => "boolean",
            Self::Date => "date",
            Self::Ip => "ip",
            Self::GeoPoint => "geo_point",
            Self::Object => "object",
        }
    }

    /// Returns `true` for numeric types (`long`, `double`, `float`, `date`).
    #[must_use]
    pub const fn is_numeric(self) -> bool {
        matches!(self, Self::Long | Self::Double | Self::Float | Self::Date)
    }
}

/// Typed parameter value inside a mapping-level `derived` script definition (zero DOM).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DerivedParamValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Array(Vec<DerivedParamValue>),
    Object(BTreeMap<String, DerivedParamValue>),
}

/// A script as it may be written: its source alone or an object.
#[derive(Deserialize)]
#[serde(untagged)]
enum DerivedScriptInput {
    Source(String),
    Object {
        source: String,
        #[serde(default = "default_painless_lang")]
        lang: String,
        #[serde(default)]
        params: BTreeMap<String, DerivedParamValue>,
    },
}

impl From<DerivedScriptInput> for DerivedScriptDef {
    fn from(input: DerivedScriptInput) -> Self {
        match input {
            DerivedScriptInput::Source(source) => Self::painless(source),
            DerivedScriptInput::Object {
                source,
                lang,
                params,
            } => Self {
                source,
                lang,
                params,
            },
        }
    }
}

/// Inline script definition nested inside a `derived` field definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "DerivedScriptInput")]
pub struct DerivedScriptDef {
    /// Inline Painless script calling `emit(...)`.
    pub source: String,
    /// Script language (defaults to `"painless"`).
    #[serde(default = "default_painless_lang")]
    pub lang: String,
    /// Optional named parameter values.
    #[serde(default)]
    pub params: BTreeMap<String, DerivedParamValue>,
}

fn default_painless_lang() -> String {
    "painless".to_owned()
}

impl DerivedScriptDef {
    /// Constructs an inline Painless derived script with empty params.
    #[must_use]
    pub fn painless(source: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            lang: default_painless_lang(),
            params: BTreeMap::new(),
        }
    }

    /// Validates that `lang` is `"painless"` and `source` is non-empty.
    pub fn validate(&self, field_name: &str) -> QuorixResult<()> {
        if !self.lang.eq_ignore_ascii_case("painless") {
            return Err(mapper_err(format!(
                "derived field [{field_name}] uses unsupported script lang [{}]; only [painless] is supported",
                self.lang
            )));
        }
        if self.source.trim().is_empty() {
            return Err(mapper_err(format!(
                "derived field [{field_name}] script source must not be empty"
            )));
        }
        Ok(())
    }
}

/// OpenSearch 3.10.1 `derived` field definition shared between index mappings and search requests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DerivedFieldSpec {
    /// Emitted value type (`keyword`, `long`, `double`, `boolean`, `date`, `ip`, `geo_point`, `object`).
    #[serde(rename = "type")]
    pub field_type: DerivedFieldType,
    /// Painless script calling `emit(...)`.
    pub script: DerivedScriptDef,
    /// Optional indexed field evaluated first for two-phase prefiltering before running the script.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefilter_field: Option<String>,
    /// Optional date/value format string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// When `true`, ignore malformed emitted values instead of failing the request.
    #[serde(default)]
    pub ignore_malformed: bool,
    /// Types of the sub-fields of an `object` derived field (`name -> type`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub properties: BTreeMap<String, String>,
}

impl DerivedFieldSpec {
    /// Creates a new derived field specification with default options.
    #[must_use]
    pub fn new(field_type: DerivedFieldType, script_source: impl Into<String>) -> Self {
        Self {
            field_type,
            script: DerivedScriptDef::painless(script_source),
            prefilter_field: None,
            format: None,
            ignore_malformed: false,
            properties: BTreeMap::new(),
        }
    }

    /// Configures an optional `prefilter_field` for two-phase query pruning.
    #[must_use]
    pub fn with_prefilter_field(mut self, field: impl Into<String>) -> Self {
        self.prefilter_field = Some(field.into());
        self
    }

    /// Configures `format`.
    #[must_use]
    pub fn with_format(mut self, format: impl Into<String>) -> Self {
        self.format = Some(format.into());
        self
    }

    /// Configures `ignore_malformed`.
    #[must_use]
    pub const fn with_ignore_malformed(mut self, ignore: bool) -> Self {
        self.ignore_malformed = ignore;
        self
    }

    /// Validates this derived field definition.
    pub fn validate(&self, field_name: &str) -> QuorixResult<()> {
        if field_name.trim().is_empty() {
            return Err(mapper_err("derived field name must not be empty"));
        }
        self.script.validate(field_name)?;
        for (sub, ty) in &self.properties {
            if sub.trim().is_empty() {
                return Err(mapper_err(format!(
                    "derived field [{field_name}] has a property without a name"
                )));
            }
            DerivedFieldType::parse(ty)?;
        }
        if let Some(ref pf) = self.prefilter_field
            && pf.trim().is_empty()
        {
            return Err(mapper_err(format!(
                "derived field [{field_name}] prefilter_field must not be empty"
            )));
        }
        Ok(())
    }
}

/// Parses a `mappings.derived` object (from a create-index or put-mapping request body) into
/// validated [`DerivedFieldSpec`] entries.
///
/// Returns an empty map when no `"derived"` section is present.
pub fn parse_derived_mappings_from_body(
    body: &[u8],
) -> QuorixResult<BTreeMap<String, DerivedFieldSpec>> {
    let trimmed = body.trim_ascii();
    if trimmed.is_empty() {
        return Ok(BTreeMap::new());
    }

    #[derive(Deserialize)]
    struct Envelope {
        #[serde(default)]
        mappings: Option<MappingsInner>,
        #[serde(default)]
        derived: Option<BTreeMap<String, DerivedFieldSpec>>,
    }

    #[derive(Deserialize)]
    struct MappingsInner {
        #[serde(default)]
        derived: Option<BTreeMap<String, DerivedFieldSpec>>,
    }

    super::schema::check_json_depth(None, trimmed, super::schema::MAX_MAPPING_JSON_DEPTH)?;
    let env: Envelope = serde_json::from_slice(trimmed)
        .map_err(|err| mapper_err(format!("failed to parse derived mappings: {err}")))?;

    let derived = env
        .mappings
        .and_then(|m| m.derived)
        .or(env.derived)
        .unwrap_or_default();

    for (name, spec) in &derived {
        spec.validate(name)?;
    }
    Ok(derived)
}

#[cfg(test)]
mod tests {
    use super::DerivedScriptDef;

    #[test]
    fn a_plain_string_is_the_source_of_the_script() {
        let short: DerivedScriptDef = sonic_rs::from_str(r#""emit(1)""#).expect("string");
        let long: DerivedScriptDef = sonic_rs::from_str(r#"{"source":"emit(1)"}"#).expect("object");
        assert_eq!(short, DerivedScriptDef::painless("emit(1)"));
        assert_eq!(short, long);
    }
}
