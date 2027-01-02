//! Request payload media type enum shared by `xcontent` negotiation and HTTP param parsing.

use std::fmt;

/// Supported request payload media types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SupportedContentType {
    /// `application/json`
    Json,
    /// `application/x-ndjson` or `application/ndjson`
    Ndjson,
    /// `application/cbor`
    Cbor,
    /// `application/smile`
    Smile,
    /// `application/yaml` / `application/x-yaml` / `text/yaml`
    Yaml,
}

impl SupportedContentType {
    /// Canonical media type string for this variant.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Json => "application/json",
            Self::Ndjson => "application/x-ndjson",
            Self::Cbor => "application/cbor",
            Self::Smile => "application/smile",
            Self::Yaml => "application/yaml",
        }
    }
}

impl fmt::Display for SupportedContentType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
