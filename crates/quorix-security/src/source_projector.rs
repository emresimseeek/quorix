//! Zero-DOM streaming FLS and field-masking `_source` projector.
//!
//! Operates directly over raw JSON bytes into a reusable `Vec<u8>` output buffer without
//! constructing any `sonic_rs::Value` or `serde_json::Value` DOM tree. Escaped JSON strings are
//! decoded on demand with `sonic_rs::from_slice::<&str>` (or zero-copy borrowed when unescaped).

use std::fmt;

use blake2::{Blake2b, Digest as _, digest::consts::U32};
use quorix_common::{MaskingAlgorithm, SecurityContext};
use regex::Regex;
use ring::digest as ring_digest;

use crate::rbac::security_wildcard_match;

type Blake2b256Hasher = Blake2b<U32>;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// Errors produced when parsing masking rules or streaming `_source` JSON bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceProjectorError {
    /// A masked-field specification could not be parsed.
    InvalidMaskRule {
        /// Original specification string.
        spec: String,
        /// Human-readable reason the rule was rejected.
        reason: String,
    },
    /// A regex pattern in a masking rule failed to compile.
    InvalidRegex {
        /// Original pattern string.
        pattern: String,
        /// Regex compiler diagnostic message.
        message: String,
    },
    /// Input `_source` bytes were not valid JSON.
    InvalidJson(String),
}

impl fmt::Display for SourceProjectorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMaskRule { spec, reason } => {
                write!(f, "invalid masked field rule '{spec}': {reason}")
            }
            Self::InvalidRegex { pattern, message } => {
                write!(f, "invalid masking regex '/{pattern}/': {message}")
            }
            Self::InvalidJson(msg) => write!(f, "invalid _source JSON: {msg}"),
        }
    }
}

impl std::error::Error for SourceProjectorError {}

/// Supported cryptographic hash algorithms for field masking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskHashAlgorithm {
    /// 32-byte BLAKE2b-256 hash encoded as lowercase hex (OpenSearch default).
    Blake2b256,
    /// 32-byte SHA-256 hash encoded as lowercase hex (`ring::digest::SHA256`).
    Sha256,
}

/// Compiled field-masking specification attached to a field glob pattern.
#[derive(Debug, Clone)]
pub enum FieldMaskSpec {
    /// OpenSearch default hash masking: lowercase hex-encoded 32-byte BLAKE2b-256 digest.
    Blake2b256,
    /// Lowercase hex-encoded 32-byte SHA-256 digest.
    Sha256,
    /// Regex search-and-replace masking (`field::/pattern/::replacement`).
    RegexReplace {
        /// Compiled regular expression.
        pattern: Regex,
        /// Replacement text (supports `$1`, etc. per `regex::Regex::replace_all`).
        replacement: String,
    },
    /// Configurable salted/unsalted hash masking.
    CustomAlgorithm {
        /// Optional salt prepended to the field value bytes before hashing.
        salt: Option<String>,
        /// Hash algorithm to apply.
        algorithm: MaskHashAlgorithm,
    },
    /// Fail-closed full redaction (omits the field).
    Redact,
}

impl FieldMaskSpec {
    /// Converts a [`quorix_common::MaskingAlgorithm`] into a compiled [`FieldMaskSpec`].
    pub fn from_common(alg: &MaskingAlgorithm) -> Result<Self, SourceProjectorError> {
        match alg {
            MaskingAlgorithm::Blake2bHash => Ok(Self::Blake2b256),
            MaskingAlgorithm::Sha256Hash => Ok(Self::Sha256),
            MaskingAlgorithm::RegexReplace {
                pattern,
                replacement,
            } => {
                let compiled =
                    Regex::new(pattern).map_err(|err| SourceProjectorError::InvalidRegex {
                        pattern: pattern.clone(),
                        message: err.to_string(),
                    })?;
                Ok(Self::RegexReplace {
                    pattern: compiled,
                    replacement: replacement.clone(),
                })
            }
            MaskingAlgorithm::Redact => Ok(Self::Redact),
        }
    }
}

/// Parses an OpenSearch masked-field rule specification into `(field_pattern, FieldMaskSpec)`.
///
/// Supported forms:
/// - `user.email` -> default [`FieldMaskSpec::Blake2b256`]
/// - `user.email::blake2b` / `user.email::blake2b256` -> [`FieldMaskSpec::Blake2b256`]
/// - `user.email::sha256` -> [`FieldMaskSpec::Sha256`]
/// - `user.email::redact` -> [`FieldMaskSpec::Redact`]
/// - `user.email::blake2b::salt=my-salt` -> [`FieldMaskSpec::CustomAlgorithm`]
/// - `user.email::sha256::salt=my-salt` -> [`FieldMaskSpec::CustomAlgorithm`]
/// - `user.email::/[^@]+@/::***@` -> [`FieldMaskSpec::RegexReplace`]
pub fn parse_masked_field_rule(
    spec: &str,
) -> Result<(String, FieldMaskSpec), SourceProjectorError> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(SourceProjectorError::InvalidMaskRule {
            spec: spec.to_owned(),
            reason: "empty rule".to_owned(),
        });
    }

    let Some((field_raw, rest)) = trimmed.split_once("::") else {
        return Ok((trimmed.to_owned(), FieldMaskSpec::Blake2b256));
    };

    let field = field_raw.trim();
    if field.is_empty() {
        return Err(SourceProjectorError::InvalidMaskRule {
            spec: spec.to_owned(),
            reason: "empty field pattern".to_owned(),
        });
    }

    if let Some(after_slash) = rest.strip_prefix('/') {
        let Some(split_pos) = find_regex_delimiter(after_slash) else {
            return Err(SourceProjectorError::InvalidMaskRule {
                spec: spec.to_owned(),
                reason: "regex rule must use 'field::/pattern/::replacement' syntax".to_owned(),
            });
        };
        let pattern_str = &after_slash[..split_pos];
        let replacement = &after_slash[split_pos + 3..];
        let regex = Regex::new(pattern_str).map_err(|err| SourceProjectorError::InvalidRegex {
            pattern: pattern_str.to_owned(),
            message: err.to_string(),
        })?;
        return Ok((
            field.to_owned(),
            FieldMaskSpec::RegexReplace {
                pattern: regex,
                replacement: replacement.to_owned(),
            },
        ));
    }

    let (alg_raw, extra) = match rest.split_once("::") {
        Some((alg, extra)) => (alg.trim(), Some(extra.trim())),
        None => (rest.trim(), None),
    };

    let alg_lower = alg_raw.to_ascii_lowercase();
    if let Some(extra_part) = extra {
        let algorithm = match alg_lower.as_str() {
            "blake2b" | "blake2b256" | "blake2b-256" => MaskHashAlgorithm::Blake2b256,
            "sha256" | "sha-256" => MaskHashAlgorithm::Sha256,
            _ => {
                return Err(SourceProjectorError::InvalidMaskRule {
                    spec: spec.to_owned(),
                    reason: format!("unsupported salted hash algorithm '{alg_raw}'"),
                });
            }
        };
        let salt_val = extra_part.strip_prefix("salt=").ok_or_else(|| {
            SourceProjectorError::InvalidMaskRule {
                spec: spec.to_owned(),
                reason: format!("expected 'salt=...' option, got '{extra_part}'"),
            }
        })?;
        return Ok((
            field.to_owned(),
            FieldMaskSpec::CustomAlgorithm {
                salt: Some(salt_val.to_owned()),
                algorithm,
            },
        ));
    }

    let mask_spec = match alg_lower.as_str() {
        "blake2b" | "blake2b256" | "blake2b-256" => FieldMaskSpec::Blake2b256,
        "sha256" | "sha-256" => FieldMaskSpec::Sha256,
        "redact" => FieldMaskSpec::Redact,
        _ => {
            return Err(SourceProjectorError::InvalidMaskRule {
                spec: spec.to_owned(),
                reason: format!("unsupported masking algorithm '{alg_raw}'"),
            });
        }
    };

    Ok((field.to_owned(), mask_spec))
}

/// Finds the byte index of an unescaped `/::` closing delimiter inside a regex masking rule.
fn find_regex_delimiter(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i + 2 < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == b'/' && bytes[i + 1] == b':' && bytes[i + 2] == b':' {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Pre-compiled streaming FLS and field-masking `_source` projector bound to a
/// [`SecurityContext`].
pub struct StreamingSourceProjector<'a> {
    security: &'a SecurityContext,
    masked_fields: Vec<(String, FieldMaskSpec)>,
    fls_mode: FlsMatchMode<'a>,
    passthrough: bool,
}

enum FlsMatchMode<'a> {
    Unrestricted,
    Include {
        includes: Vec<&'a str>,
        excludes: Vec<&'a str>,
    },
    Exclude {
        excludes: Vec<&'a str>,
    },
}

impl<'a> StreamingSourceProjector<'a> {
    /// Creates a new projector using explicit compiled masking rules.
    #[must_use]
    pub fn new(security: &'a SecurityContext, masked_fields: Vec<(String, FieldMaskSpec)>) -> Self {
        let fls_mode = match &security.fls {
            quorix_common::FlsPolicy::Unrestricted => FlsMatchMode::Unrestricted,
            quorix_common::FlsPolicy::Include(patterns) => {
                let mut includes = Vec::new();
                let mut excludes = Vec::new();
                for pat in patterns {
                    if let Some(ex) = pat.strip_prefix('~') {
                        excludes.push(ex);
                    } else {
                        includes.push(pat.as_str());
                    }
                }
                FlsMatchMode::Include { includes, excludes }
            }
            quorix_common::FlsPolicy::Exclude(patterns) => {
                let excludes = patterns
                    .iter()
                    .map(|p| p.strip_prefix('~').unwrap_or(p.as_str()))
                    .collect();
                FlsMatchMode::Exclude { excludes }
            }
            // Rules of several indices never reach the projection of one document.
            quorix_common::FlsPolicy::AllOf(_) => FlsMatchMode::Include {
                includes: Vec::new(),
                excludes: Vec::new(),
            },
        };

        let passthrough = security.fls.is_unrestricted() && masked_fields.is_empty();
        Self {
            security,
            masked_fields,
            fls_mode,
            passthrough,
        }
    }

    /// Creates a projector by compiling the masking rules already attached to `security`.
    pub fn from_security_context(
        security: &'a SecurityContext,
    ) -> Result<Self, SourceProjectorError> {
        let mut compiled = Vec::with_capacity(security.masking.len());
        for rule in &security.masking {
            compiled.push((
                rule.field_pattern.clone(),
                FieldMaskSpec::from_common(&rule.algorithm)?,
            ));
        }
        Ok(Self::new(security, compiled))
    }

    /// Returns the underlying [`SecurityContext`].
    #[must_use]
    pub const fn security(&self) -> &'a SecurityContext {
        self.security
    }

    /// Returns `true` when FLS is unrestricted and no masking rules are active.
    #[inline]
    #[must_use]
    pub const fn is_passthrough(&self) -> bool {
        self.passthrough
    }

    /// Projects raw stored `_source` JSON bytes directly into `out`.
    ///
    /// Clears `out` first so callers can reuse the buffer across documents with zero per-document
    /// heap allocation. When [`Self::is_passthrough`] is `true`, performs a direct byte copy.
    pub fn project(&self, raw: &[u8], out: &mut Vec<u8>) -> Result<(), SourceProjectorError> {
        out.clear();
        if self.passthrough {
            out.extend_from_slice(raw);
            return Ok(());
        }

        out.reserve(raw.len());
        let mut cursor = JsonCursor::new(raw);
        cursor.skip_ws();
        let mut dot_path = String::with_capacity(64);
        let mut arr_path = String::with_capacity(64);

        match cursor.peek() {
            Some(b'{') => {
                self.project_object(&mut cursor, &mut dot_path, &mut arr_path, out, true)?;
                Ok(())
            }
            Some(b'[') => {
                self.project_array(&mut cursor, &mut dot_path, &mut arr_path, out, None)?;
                Ok(())
            }
            Some(_) => Err(SourceProjectorError::InvalidJson(
                "expected top-level JSON object or array".to_owned(),
            )),
            None => Err(SourceProjectorError::InvalidJson(
                "empty _source payload".to_owned(),
            )),
        }
    }

    /// Evaluates whether a field path is allowed by the active FLS policy.
    ///
    /// Matches both dot-separated paths (`events.ip`) and bracketed array paths (`events[].ip`).
    #[must_use]
    pub fn is_path_allowed(&self, dot_path: &str, arr_path: &str) -> bool {
        match &self.fls_mode {
            FlsMatchMode::Unrestricted => true,
            FlsMatchMode::Exclude { excludes } => !excludes
                .iter()
                .any(|p| path_matches_pattern(p, dot_path, arr_path)),
            FlsMatchMode::Include { includes, excludes } => {
                if excludes
                    .iter()
                    .any(|p| path_matches_pattern(p, dot_path, arr_path))
                {
                    return false;
                }
                includes
                    .iter()
                    .any(|p| path_matches_pattern(p, dot_path, arr_path))
            }
        }
    }

    /// Returns `true` if `dot_path` / `arr_path` is explicitly denied by an exclude rule.
    fn is_path_excluded(&self, dot_path: &str, arr_path: &str) -> bool {
        match &self.fls_mode {
            FlsMatchMode::Unrestricted => false,
            FlsMatchMode::Exclude { excludes } | FlsMatchMode::Include { excludes, .. } => excludes
                .iter()
                .any(|p| path_matches_pattern(p, dot_path, arr_path)),
        }
    }

    /// Finds the first compiled masking rule matching the given field path.
    fn masking_rule_for(&self, dot_path: &str, arr_path: &str) -> Option<&FieldMaskSpec> {
        self.masked_fields
            .iter()
            .find(|(pat, _)| path_matches_pattern(pat, dot_path, arr_path))
            .map(|(_, spec)| spec)
    }

    /// Projects a JSON object starting at `{`.
    ///
    /// Returns `true` if at least one field was emitted (or if `is_root` is `true`, always emits
    /// `{}` when all fields are filtered).
    fn project_object(
        &self,
        cursor: &mut JsonCursor<'_>,
        dot_path: &mut String,
        arr_path: &mut String,
        out: &mut Vec<u8>,
        is_root: bool,
    ) -> Result<bool, SourceProjectorError> {
        cursor.expect_byte(b'{')?;
        let obj_start = out.len();
        out.push(b'{');
        let mut emitted_any = false;
        let mut key_buf = String::new();

        cursor.skip_ws();
        if cursor.peek() == Some(b'}') {
            cursor.pos += 1;
            out.push(b'}');
            return Ok(is_root);
        }

        loop {
            cursor.skip_ws();
            let (key_start, key_end, has_escape) = cursor.scan_string()?;
            let key_str =
                decode_json_str(&cursor.input[key_start..key_end], has_escape, &mut key_buf)?;

            cursor.skip_ws();
            cursor.expect_byte(b':')?;
            cursor.skip_ws();

            let prev_dot_len = dot_path.len();
            let prev_arr_len = arr_path.len();
            push_segment(dot_path, key_str);
            push_segment(arr_path, key_str);

            let val_pos = cursor.pos;
            let next_byte = cursor.peek().ok_or_else(|| {
                SourceProjectorError::InvalidJson("unexpected EOF in object value".to_owned())
            })?;

            let field_checkpoint = out.len();
            let write_key = |out: &mut Vec<u8>, emitted: bool| {
                if emitted {
                    out.push(b',');
                }
                out.extend_from_slice(&cursor.input[key_start..key_end]);
                out.push(b':');
            };

            let excluded = self.is_path_excluded(dot_path, arr_path);
            let mask_spec = self.masking_rule_for(dot_path, arr_path);
            let allowed = self.is_path_allowed(dot_path, arr_path);

            let field_emitted = match next_byte {
                b'{' => {
                    if excluded || mask_spec.is_some() {
                        // Excluded object or masked non-string object -> skip fail-closed.
                        cursor.skip_value()?;
                        false
                    } else {
                        write_key(out, emitted_any);
                        let child_emitted =
                            self.project_object(cursor, dot_path, arr_path, out, false)?;
                        if child_emitted {
                            true
                        } else {
                            out.truncate(field_checkpoint);
                            false
                        }
                    }
                }
                b'[' => {
                    if excluded {
                        cursor.skip_value()?;
                        false
                    } else if let Some(spec) = mask_spec {
                        // Masked array field: mask string elements, omit non-strings fail-closed.
                        write_key(out, emitted_any);
                        let any_elem = self.project_masked_array(cursor, spec, out)?;
                        if any_elem {
                            true
                        } else {
                            out.truncate(field_checkpoint);
                            false
                        }
                    } else {
                        write_key(out, emitted_any);
                        let any_elem = self.project_array(
                            cursor,
                            dot_path,
                            arr_path,
                            out,
                            if allowed { Some(true) } else { Some(false) },
                        )?;
                        if any_elem {
                            true
                        } else {
                            out.truncate(field_checkpoint);
                            false
                        }
                    }
                }
                b'"' => {
                    if !allowed {
                        cursor.skip_value()?;
                        false
                    } else if let Some(spec) = mask_spec {
                        let (s_start, s_end, s_esc) = cursor.scan_string()?;
                        let mut str_buf = String::new();
                        let val_str =
                            decode_json_str(&cursor.input[s_start..s_end], s_esc, &mut str_buf)?;
                        if matches!(spec, FieldMaskSpec::Redact) {
                            false
                        } else {
                            write_key(out, emitted_any);
                            write_masked_string(val_str, spec, out);
                            true
                        }
                    } else {
                        cursor.skip_value()?;
                        write_key(out, emitted_any);
                        out.extend_from_slice(&cursor.input[val_pos..cursor.pos]);
                        true
                    }
                }
                _ => {
                    // Number, boolean, or null.
                    cursor.skip_value()?;
                    if !allowed || mask_spec.is_some() {
                        // Fail-closed: strip disallowed or non-string masked values.
                        false
                    } else {
                        write_key(out, emitted_any);
                        out.extend_from_slice(&cursor.input[val_pos..cursor.pos]);
                        true
                    }
                }
            };

            if field_emitted {
                emitted_any = true;
            }

            dot_path.truncate(prev_dot_len);
            arr_path.truncate(prev_arr_len);

            cursor.skip_ws();
            match cursor.peek() {
                Some(b',') => cursor.pos += 1,
                Some(b'}') => {
                    cursor.pos += 1;
                    break;
                }
                _ => {
                    return Err(SourceProjectorError::InvalidJson(
                        "expected ',' or '}' in JSON object".to_owned(),
                    ));
                }
            }
        }

        if !emitted_any && !is_root {
            out.truncate(obj_start);
            return Ok(false);
        }

        out.push(b'}');
        Ok(true)
    }

    /// Projects a JSON array starting at `[`.
    ///
    /// For object elements, tracks `arr_path` with `[]` suffix so rules like `events[].ip` match.
    /// Returns `true` if at least one element was emitted.
    fn project_array(
        &self,
        cursor: &mut JsonCursor<'_>,
        dot_path: &mut String,
        arr_path: &mut String,
        out: &mut Vec<u8>,
        scalar_allowed: Option<bool>,
    ) -> Result<bool, SourceProjectorError> {
        cursor.expect_byte(b'[')?;
        let arr_start = out.len();
        out.push(b'[');
        let mut emitted_any = false;

        cursor.skip_ws();
        if cursor.peek() == Some(b']') {
            cursor.pos += 1;
            let keep_empty = scalar_allowed.unwrap_or(false) && !dot_path.is_empty();
            if keep_empty {
                out.push(b']');
                return Ok(true);
            }
            out.truncate(arr_start);
            return Ok(false);
        }

        loop {
            cursor.skip_ws();
            let elem_pos = cursor.pos;
            let next_byte = cursor.peek().ok_or_else(|| {
                SourceProjectorError::InvalidJson("unexpected EOF in array".to_owned())
            })?;

            let elem_checkpoint = out.len();
            if emitted_any {
                out.push(b',');
            }

            let elem_emitted = match next_byte {
                b'{' => {
                    let prev_arr_len = arr_path.len();
                    if !arr_path.is_empty() {
                        arr_path.push_str("[]");
                    }
                    let kept = self.project_object(cursor, dot_path, arr_path, out, false)?;
                    arr_path.truncate(prev_arr_len);
                    kept
                }
                b'[' => self.project_array(cursor, dot_path, arr_path, out, scalar_allowed)?,
                _ => {
                    cursor.skip_value()?;
                    let allow = scalar_allowed.unwrap_or_else(|| {
                        if dot_path.is_empty() {
                            true
                        } else {
                            self.is_path_allowed(dot_path, arr_path)
                        }
                    });
                    if allow {
                        out.extend_from_slice(&cursor.input[elem_pos..cursor.pos]);
                        true
                    } else {
                        false
                    }
                }
            };

            if elem_emitted {
                emitted_any = true;
            } else {
                out.truncate(elem_checkpoint);
            }

            cursor.skip_ws();
            match cursor.peek() {
                Some(b',') => cursor.pos += 1,
                Some(b']') => {
                    cursor.pos += 1;
                    break;
                }
                _ => {
                    return Err(SourceProjectorError::InvalidJson(
                        "expected ',' or ']' in JSON array".to_owned(),
                    ));
                }
            }
        }

        if !emitted_any {
            out.truncate(arr_start);
            return Ok(false);
        }

        out.push(b']');
        Ok(true)
    }

    /// Projects a masked array field: masks string elements, omits non-string elements fail-closed.
    fn project_masked_array(
        &self,
        cursor: &mut JsonCursor<'_>,
        spec: &FieldMaskSpec,
        out: &mut Vec<u8>,
    ) -> Result<bool, SourceProjectorError> {
        cursor.expect_byte(b'[')?;
        let arr_start = out.len();
        out.push(b'[');
        let mut emitted_any = false;

        cursor.skip_ws();
        if cursor.peek() == Some(b']') {
            cursor.pos += 1;
            out.truncate(arr_start);
            return Ok(false);
        }

        loop {
            cursor.skip_ws();
            let next_byte = cursor.peek().ok_or_else(|| {
                SourceProjectorError::InvalidJson("unexpected EOF in masked array".to_owned())
            })?;

            if next_byte == b'"' && !matches!(spec, FieldMaskSpec::Redact) {
                let (s_start, s_end, s_esc) = cursor.scan_string()?;
                let mut buf = String::new();
                let val_str = decode_json_str(&cursor.input[s_start..s_end], s_esc, &mut buf)?;
                if emitted_any {
                    out.push(b',');
                }
                write_masked_string(val_str, spec, out);
                emitted_any = true;
            } else {
                cursor.skip_value()?;
            }

            cursor.skip_ws();
            match cursor.peek() {
                Some(b',') => cursor.pos += 1,
                Some(b']') => {
                    cursor.pos += 1;
                    break;
                }
                _ => {
                    return Err(SourceProjectorError::InvalidJson(
                        "expected ',' or ']' in masked JSON array".to_owned(),
                    ));
                }
            }
        }

        if !emitted_any {
            out.truncate(arr_start);
            return Ok(false);
        }

        out.push(b']');
        Ok(true)
    }
}

/// Checks whether a glob pattern matches either the dot-path (`events.ip`) or the bracketed array
/// path (`events[].ip`).
#[inline]
fn path_matches_pattern(pattern: &str, dot_path: &str, arr_path: &str) -> bool {
    security_wildcard_match(pattern, dot_path)
        || (arr_path != dot_path && security_wildcard_match(pattern, arr_path))
}

#[inline]
fn push_segment(path: &mut String, segment: &str) {
    if !path.is_empty() {
        path.push('.');
    }
    path.push_str(segment);
}

/// Decodes a scanned JSON string token (including surrounding quotes).
///
/// Zero-copy when `has_escape` is `false`; delegates to `sonic_rs::from_slice::<&str>` when the
/// string contains escape sequences.
#[inline]
fn decode_json_str<'a>(
    raw_quoted: &'a [u8],
    has_escape: bool,
    scratch: &'a mut String,
) -> Result<&'a str, SourceProjectorError> {
    if !has_escape {
        return std::str::from_utf8(&raw_quoted[1..raw_quoted.len() - 1])
            .map_err(|err| SourceProjectorError::InvalidJson(err.to_string()));
    }
    let decoded: String = sonic_rs::from_slice(raw_quoted)
        .map_err(|err| SourceProjectorError::InvalidJson(err.to_string()))?;
    *scratch = decoded;
    Ok(scratch.as_str())
}

/// Applies a [`FieldMaskSpec`] to a decoded string value and writes a JSON-quoted string to `out`.
fn write_masked_string(value: &str, spec: &FieldMaskSpec, out: &mut Vec<u8>) {
    match spec {
        FieldMaskSpec::Blake2b256 => {
            let mut hasher = Blake2b256Hasher::new();
            hasher.update(value.as_bytes());
            let digest = hasher.finalize();
            write_hex_json_string(digest.as_slice(), out);
        }
        FieldMaskSpec::Sha256 => {
            let digest = ring_digest::digest(&ring_digest::SHA256, value.as_bytes());
            write_hex_json_string(digest.as_ref(), out);
        }
        FieldMaskSpec::CustomAlgorithm { salt, algorithm } => match algorithm {
            MaskHashAlgorithm::Blake2b256 => {
                let mut hasher = Blake2b256Hasher::new();
                if let Some(s) = salt {
                    hasher.update(s.as_bytes());
                }
                hasher.update(value.as_bytes());
                let digest = hasher.finalize();
                write_hex_json_string(digest.as_slice(), out);
            }
            MaskHashAlgorithm::Sha256 => {
                let mut ctx = ring_digest::Context::new(&ring_digest::SHA256);
                if let Some(s) = salt {
                    ctx.update(s.as_bytes());
                }
                ctx.update(value.as_bytes());
                let digest = ctx.finish();
                write_hex_json_string(digest.as_ref(), out);
            }
        },
        FieldMaskSpec::RegexReplace {
            pattern,
            replacement,
        } => {
            let replaced = pattern.replace_all(value, replacement.as_str());
            write_json_escaped_string(&replaced, out);
        }
        FieldMaskSpec::Redact => {}
    }
}

#[inline]
fn write_hex_json_string(bytes: &[u8], out: &mut Vec<u8>) {
    out.reserve(bytes.len() * 2 + 2);
    out.push(b'"');
    for &b in bytes {
        out.push(HEX_LOWER[(b >> 4) as usize]);
        out.push(HEX_LOWER[(b & 0x0f) as usize]);
    }
    out.push(b'"');
}

fn write_json_escaped_string(s: &str, out: &mut Vec<u8>) {
    out.push(b'"');
    for &b in s.as_bytes() {
        match b {
            b'"' => out.extend_from_slice(br#"\""#),
            b'\\' => out.extend_from_slice(br#"\\"#),
            b'\n' => out.extend_from_slice(br#"\n"#),
            b'\r' => out.extend_from_slice(br#"\r"#),
            b'\t' => out.extend_from_slice(br#"\t"#),
            0x08 => out.extend_from_slice(br#"\b"#),
            0x0c => out.extend_from_slice(br#"\f"#),
            0x00..=0x1f => {
                out.extend_from_slice(br#"\u00"#);
                out.push(HEX_LOWER[(b >> 4) as usize]);
                out.push(HEX_LOWER[(b & 0x0f) as usize]);
            }
            _ => out.push(b),
        }
    }
    out.push(b'"');
}

/// Lightweight streaming byte cursor over a UTF-8 JSON payload.
struct JsonCursor<'a> {
    input: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    #[inline]
    const fn new(input: &'a [u8]) -> Self {
        Self { input, pos: 0 }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.input.get(self.pos).copied()
    }

    #[inline]
    fn skip_ws(&mut self) {
        while let Some(&b) = self.input.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn expect_byte(&mut self, expected: u8) -> Result<(), SourceProjectorError> {
        match self.input.get(self.pos).copied() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            other => Err(SourceProjectorError::InvalidJson(format!(
                "expected byte '{}' at offset {}, found {:?}",
                expected as char, self.pos, other
            ))),
        }
    }

    /// Scans a JSON string token and returns `(start, end, has_escape)` covering both quotes.
    fn scan_string(&mut self) -> Result<(usize, usize, bool), SourceProjectorError> {
        let start = self.pos;
        self.expect_byte(b'"')?;
        let mut has_escape = false;
        while let Some(&b) = self.input.get(self.pos) {
            match b {
                b'\\' => {
                    has_escape = true;
                    self.pos += 2;
                }
                b'"' => {
                    self.pos += 1;
                    return Ok((start, self.pos, has_escape));
                }
                _ => self.pos += 1,
            }
        }
        Err(SourceProjectorError::InvalidJson(
            "unterminated JSON string".to_owned(),
        ))
    }

    /// Advances past any JSON value (object, array, string, number, literal) without allocating.
    fn skip_value(&mut self) -> Result<(), SourceProjectorError> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| SourceProjectorError::InvalidJson("unexpected EOF".to_owned()))?;
        match b {
            b'"' => {
                let _ = self.scan_string()?;
                Ok(())
            }
            b'{' => self.skip_delimited(b'{', b'}'),
            b'[' => self.skip_delimited(b'[', b']'),
            b't' => self.expect_literal(b"true"),
            b'f' => self.expect_literal(b"false"),
            b'n' => self.expect_literal(b"null"),
            b'-' | b'0'..=b'9' => {
                while let Some(&nb) = self.input.get(self.pos) {
                    if matches!(nb, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                Ok(())
            }
            _ => Err(SourceProjectorError::InvalidJson(format!(
                "unexpected byte '{}' at offset {}",
                b as char, self.pos
            ))),
        }
    }

    fn skip_delimited(&mut self, open: u8, close: u8) -> Result<(), SourceProjectorError> {
        self.expect_byte(open)?;
        let mut depth = 1usize;
        while let Some(&b) = self.input.get(self.pos) {
            match b {
                b'"' => {
                    let _ = self.scan_string()?;
                }
                _ if b == open => {
                    depth += 1;
                    self.pos += 1;
                }
                _ if b == close => {
                    depth -= 1;
                    self.pos += 1;
                    if depth == 0 {
                        return Ok(());
                    }
                }
                _ => self.pos += 1,
            }
        }
        Err(SourceProjectorError::InvalidJson(
            "unterminated JSON container".to_owned(),
        ))
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), SourceProjectorError> {
        if self.input.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(SourceProjectorError::InvalidJson(format!(
                "invalid JSON literal at offset {}",
                self.pos
            )))
        }
    }
}
