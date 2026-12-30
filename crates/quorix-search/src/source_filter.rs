//! Zero-DOM streaming JSON `_source` projector.
//!
//! Built directly on `sonic_rs::parser::Parser<Read<'_>>` with zero DOM allocations (no
//! `sonic_rs::Value`, no `serde_json::Value`). Applies request-level [`SourceFilter`]
//! (`includes` / `excludes` dot-path + `*` wildcards), [`SecurityContext`] FLS allow/deny
//! policies, and all four [`MaskingAlgorithm`] variants (`Redact`, `Sha256Hash`, `Blake2bHash`,
//! `RegexReplace`).

use bytes::Bytes;
use quorix_common::{
    FieldMaskingRule, MaskingAlgorithm, QuorixError, QuorixResult, SecurityContext,
    is_open_field_pattern,
};
use regex::Regex;
use sonic_rs::Read;
use sonic_rs::parser::{Parser, Reference};

use crate::request::SourceFilter;

const MAX_JSON_DEPTH: usize = 128;
const REDACTED_JSON: &[u8] = br#""[REDACTED]""#;

/// Pre-compiled masking rule avoiding per-document regex compilation.
enum CompiledMask {
    Blake2bHash,
    Sha256Hash,
    RegexReplace { regex: Regex, replacement: String },
    Redact,
}

struct CompiledMaskingRule<'a> {
    rule: &'a FieldMaskingRule,
    mask: CompiledMask,
}

/// Pre-compiled projection plan reused across all winning hits in a single search request.
pub struct SourceProjector<'a> {
    filter: &'a SourceFilter,
    sec: &'a SecurityContext,
    masking_rules: Vec<CompiledMaskingRule<'a>>,
    passthrough: bool,
}

impl<'a> SourceProjector<'a> {
    /// Compiles a reusable projector for `(filter, sec)`.
    pub fn compile(filter: &'a SourceFilter, sec: &'a SecurityContext) -> QuorixResult<Self> {
        let mut masking_rules = Vec::with_capacity(sec.masking.len());
        for rule in &sec.masking {
            let mask = match &rule.algorithm {
                MaskingAlgorithm::Blake2bHash => CompiledMask::Blake2bHash,
                MaskingAlgorithm::Sha256Hash => CompiledMask::Sha256Hash,
                MaskingAlgorithm::Redact => CompiledMask::Redact,
                MaskingAlgorithm::RegexReplace {
                    pattern,
                    replacement,
                } => {
                    let regex =
                        Regex::new(pattern).map_err(|err| QuorixError::IllegalArgument {
                            reason: format!(
                                "invalid regex masking pattern [{pattern}] for field [{}]: {err}",
                                rule.field_pattern
                            ),
                        })?;
                    CompiledMask::RegexReplace {
                        regex,
                        replacement: replacement.clone(),
                    }
                }
            };
            masking_rules.push(CompiledMaskingRule { rule, mask });
        }

        let passthrough =
            matches!(filter, SourceFilter::All) && !sec.has_fls() && masking_rules.is_empty();

        Ok(Self {
            filter,
            sec,
            masking_rules,
            passthrough,
        })
    }

    /// Returns `true` when raw `_source` bytes can be returned verbatim with zero parsing.
    #[inline]
    #[must_use]
    pub const fn is_passthrough(&self) -> bool {
        self.passthrough
    }

    /// Projects raw UTF-8 JSON `_source` bytes into a new [`Bytes`] buffer in a single streaming
    /// pass (or returns a zero-copy clone when `passthrough` is `true`).
    pub fn project(&self, raw: &Bytes) -> QuorixResult<Option<Bytes>> {
        if matches!(self.filter, SourceFilter::None) {
            return Ok(None);
        }
        if self.passthrough {
            return Ok(Some(raw.clone()));
        }
        let projected = self.project_bytes(raw.as_ref())?;
        Ok(Some(Bytes::from(projected)))
    }

    /// Projects raw UTF-8 JSON `_source` slice into an owned UTF-8 JSON byte vector.
    pub fn project_bytes(&self, bytes: &[u8]) -> QuorixResult<Vec<u8>> {
        if bytes.is_empty() {
            return Ok(Vec::new());
        }
        let mut parser = Parser::new(Read::from(bytes));
        let mut out = Vec::with_capacity(bytes.len());
        let mut key_buf = Vec::with_capacity(64);
        let mut path = String::with_capacity(64);

        let Some(first) = parser.skip_space_peek() else {
            return Ok(b"{}".to_vec());
        };
        if first != b'{' {
            // Non-object root JSON payload: emit as-is only if unrestricted.
            if self.sec.has_fls() || matches!(self.filter, SourceFilter::Filtered { .. }) {
                return Ok(b"{}".to_vec());
            }
            let (slice, _) = parser
                .skip_one(true)
                .map_err(|e| parse_err(bytes, parser.offset(), e))?;
            out.extend_from_slice(slice);
            return Ok(out);
        }

        let _ = self.emit_object(&mut parser, bytes, &mut key_buf, &mut path, 0, &mut out)?;
        if out.is_empty() {
            out.extend_from_slice(b"{}");
        }
        Ok(out)
    }

    fn masking_for(&self, path: &str) -> Option<&CompiledMask> {
        self.masking_rules
            .iter()
            .find(|r| r.rule.matches_field(path))
            .map(|r| &r.mask)
    }

    /// Checks whether a dot-path is excluded by `SourceFilter::excludes`.
    fn is_source_excluded(&self, path: &str) -> bool {
        match self.filter {
            SourceFilter::All => false,
            SourceFilter::None => true,
            SourceFilter::Filtered { excludes, .. } => excludes
                .iter()
                .any(|pat| wildcard_match(pat, path) || is_ancestor_match(pat, path)),
        }
    }

    /// Checks whether a dot-path itself is explicitly included by `SourceFilter::includes`.
    fn is_source_included_exact(&self, path: &str) -> bool {
        match self.filter {
            SourceFilter::All => true,
            SourceFilter::None => false,
            SourceFilter::Filtered { includes, .. } => {
                includes.is_empty()
                    || includes
                        .iter()
                        .any(|pat| wildcard_match(pat, path) || is_ancestor_match(pat, path))
            }
        }
    }

    /// Checks whether any descendant beneath `path` could match `SourceFilter::includes`.
    fn could_include_descendant(&self, path: &str) -> bool {
        match self.filter {
            SourceFilter::All => true,
            SourceFilter::None => false,
            SourceFilter::Filtered { includes, .. } => {
                includes.is_empty()
                    || includes.iter().any(|pat| {
                        wildcard_match(pat, path)
                            || is_ancestor_match(pat, path)
                            || pattern_can_match_descendant(pat, path)
                    })
            }
        }
    }

    /// Returns `true` when `path` is explicitly allowed by FLS or an FLS allowlist could match a
    /// descendant field under `path`.
    fn could_fls_allow_descendant(&self, path: &str) -> bool {
        fls_could_allow_descendant(&self.sec.fls, path)
    }

    fn emit_object(
        &self,
        parser: &mut Parser<Read<'_>>,
        bytes: &[u8],
        key_buf: &mut Vec<u8>,
        path: &mut String,
        depth: usize,
        out: &mut Vec<u8>,
    ) -> QuorixResult<bool> {
        if depth > MAX_JSON_DEPTH {
            return Err(QuorixError::IllegalArgument {
                reason: format!("_source JSON nesting exceeds maximum depth {MAX_JSON_DEPTH}"),
            });
        }
        // Consume '{'
        let Some(open) = parser.skip_space() else {
            return Err(eof_err(bytes, parser.offset()));
        };
        debug_assert_eq!(open, b'{');

        let start_len = out.len();
        out.push(b'{');
        let mut wrote_any = false;
        let mut first = true;

        loop {
            let Some(next) = parser.skip_space_peek() else {
                return Err(eof_err(bytes, parser.offset()));
            };
            if next == b'}' {
                let _ = parser.skip_space();
                break;
            }
            if !first {
                if next != b',' {
                    return Err(QuorixError::Parsing {
                        reason: format!("expected ',' in _source JSON at byte {}", parser.offset()),
                        line: None,
                        col: None,
                        caused_by: None,
                    });
                }
                let _ = parser.skip_space();
            }
            first = false;

            let Some(quote) = parser.skip_space() else {
                return Err(eof_err(bytes, parser.offset()));
            };
            if quote != b'"' {
                return Err(QuorixError::Parsing {
                    reason: format!("expected object key string at byte {}", parser.offset()),
                    line: None,
                    col: None,
                    caused_by: None,
                });
            }

            key_buf.clear();
            let key_ref = parser
                .parse_str(key_buf)
                .map_err(|e| parse_err(bytes, parser.offset(), e))?;
            let key_str = ref_as_str(&key_ref);

            let prev_path_len = path.len();
            if !path.is_empty() {
                path.push('.');
            }
            path.push_str(key_str);

            // Consume ':'
            match parser.skip_space() {
                Some(b':') => {}
                _ => {
                    return Err(QuorixError::Parsing {
                        reason: format!(
                            "expected ':' after key [{key_str}] at byte {}",
                            parser.offset()
                        ),
                        line: None,
                        col: None,
                        caused_by: None,
                    });
                }
            }

            let excluded = self.is_source_excluded(path);
            let fls_exact = self.sec.is_field_allowed(path);
            let inc_exact = self.is_source_included_exact(path);
            let may_recurse = !excluded
                && self.could_include_descendant(path)
                && self.could_fls_allow_descendant(path);

            let Some(val_byte) = parser.skip_space_peek() else {
                return Err(eof_err(bytes, parser.offset()));
            };

            let should_skip_entirely = excluded || (!may_recurse && !(inc_exact && fls_exact));
            if should_skip_entirely {
                let _ = parser
                    .skip_one(true)
                    .map_err(|e| parse_err(bytes, parser.offset(), e))?;
                path.truncate(prev_path_len);
                continue;
            }

            // Copy key string into a temp slice before emitting because `key_buf` may be reused
            // during recursive descent into nested objects/arrays.
            let key_owned = key_str.to_owned();
            let mask_opt = self.masking_for(path);

            let mut val_buf = Vec::new();
            let emitted_val = match val_byte {
                b'{' => {
                    if mask_opt.is_none()
                        && inc_exact
                        && fls_exact
                        && self.has_no_active_descendant_rules(path)
                    {
                        let (raw_val, _) = parser
                            .skip_one(true)
                            .map_err(|e| parse_err(bytes, parser.offset(), e))?;
                        val_buf.extend_from_slice(raw_val);
                        true
                    } else {
                        self.emit_object(parser, bytes, key_buf, path, depth + 1, &mut val_buf)?
                    }
                }
                b'[' => self.emit_array(
                    parser,
                    bytes,
                    key_buf,
                    path,
                    depth + 1,
                    inc_exact && fls_exact,
                    mask_opt,
                    &mut val_buf,
                )?,
                b'n' => {
                    let (raw_val, _) = parser
                        .skip_one(true)
                        .map_err(|e| parse_err(bytes, parser.offset(), e))?;
                    if inc_exact && fls_exact {
                        val_buf.extend_from_slice(raw_val);
                        true
                    } else {
                        false
                    }
                }
                _ => {
                    if inc_exact && fls_exact {
                        if let Some(mask) = mask_opt {
                            self.emit_masked_value(parser, bytes, mask, &mut val_buf)?;
                        } else {
                            let (raw_val, _) = parser
                                .skip_one(true)
                                .map_err(|e| parse_err(bytes, parser.offset(), e))?;
                            val_buf.extend_from_slice(raw_val);
                        }
                        true
                    } else {
                        let _ = parser
                            .skip_one(true)
                            .map_err(|e| parse_err(bytes, parser.offset(), e))?;
                        false
                    }
                }
            };

            if emitted_val {
                if wrote_any {
                    out.push(b',');
                }
                write_json_string(&key_owned, out);
                out.push(b':');
                out.extend_from_slice(&val_buf);
                wrote_any = true;
            }

            path.truncate(prev_path_len);
        }

        if wrote_any || depth == 0 {
            out.push(b'}');
            Ok(wrote_any || depth == 0)
        } else {
            out.truncate(start_len);
            Ok(false)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_array(
        &self,
        parser: &mut Parser<Read<'_>>,
        bytes: &[u8],
        key_buf: &mut Vec<u8>,
        path: &mut String,
        depth: usize,
        allow_scalars: bool,
        active_mask: Option<&CompiledMask>,
        out: &mut Vec<u8>,
    ) -> QuorixResult<bool> {
        if depth > MAX_JSON_DEPTH {
            return Err(QuorixError::IllegalArgument {
                reason: format!("_source JSON nesting exceeds maximum depth {MAX_JSON_DEPTH}"),
            });
        }
        let Some(open) = parser.skip_space() else {
            return Err(eof_err(bytes, parser.offset()));
        };
        debug_assert_eq!(open, b'[');

        let start_len = out.len();
        out.push(b'[');
        let mut wrote_any = false;
        let mut first = true;

        loop {
            let Some(next) = parser.skip_space_peek() else {
                return Err(eof_err(bytes, parser.offset()));
            };
            if next == b']' {
                let _ = parser.skip_space();
                break;
            }
            if !first {
                if next != b',' {
                    return Err(QuorixError::Parsing {
                        reason: format!(
                            "expected ',' in _source JSON array at byte {}",
                            parser.offset()
                        ),
                        line: None,
                        col: None,
                        caused_by: None,
                    });
                }
                let _ = parser.skip_space();
            }
            first = false;

            let Some(elem_byte) = parser.skip_space_peek() else {
                return Err(eof_err(bytes, parser.offset()));
            };

            let mut elem_buf = Vec::new();
            let keep = match elem_byte {
                b'{' => self.emit_object(parser, bytes, key_buf, path, depth + 1, &mut elem_buf)?,
                b'[' => self.emit_array(
                    parser,
                    bytes,
                    key_buf,
                    path,
                    depth + 1,
                    allow_scalars,
                    active_mask,
                    &mut elem_buf,
                )?,
                b'n' => {
                    let (raw_val, _) = parser
                        .skip_one(true)
                        .map_err(|e| parse_err(bytes, parser.offset(), e))?;
                    if allow_scalars {
                        elem_buf.extend_from_slice(raw_val);
                        true
                    } else {
                        false
                    }
                }
                _ => {
                    if allow_scalars {
                        if let Some(mask) = active_mask {
                            self.emit_masked_value(parser, bytes, mask, &mut elem_buf)?;
                        } else {
                            let (raw_val, _) = parser
                                .skip_one(true)
                                .map_err(|e| parse_err(bytes, parser.offset(), e))?;
                            elem_buf.extend_from_slice(raw_val);
                        }
                        true
                    } else {
                        let _ = parser
                            .skip_one(true)
                            .map_err(|e| parse_err(bytes, parser.offset(), e))?;
                        false
                    }
                }
            };

            if keep {
                if wrote_any {
                    out.push(b',');
                }
                out.extend_from_slice(&elem_buf);
                wrote_any = true;
            }
        }

        if wrote_any || allow_scalars {
            out.push(b']');
            Ok(true)
        } else {
            out.truncate(start_len);
            Ok(false)
        }
    }

    fn emit_masked_value(
        &self,
        parser: &mut Parser<Read<'_>>,
        bytes: &[u8],
        mask: &CompiledMask,
        out: &mut Vec<u8>,
    ) -> QuorixResult<()> {
        let Some(first) = parser.skip_space_peek() else {
            return Err(eof_err(bytes, parser.offset()));
        };

        if matches!(mask, CompiledMask::Redact) {
            let _ = parser
                .skip_one(true)
                .map_err(|e| parse_err(bytes, parser.offset(), e))?;
            out.extend_from_slice(REDACTED_JSON);
            return Ok(());
        }

        // Decode string content without allocating a DOM; for non-strings use raw JSON bytes.
        let mut str_buf = Vec::new();
        let input_bytes: &[u8] = if first == b'"' {
            let _ = parser.skip_space();
            let val_ref = parser
                .parse_str(&mut str_buf)
                .map_err(|e| parse_err(bytes, parser.offset(), e))?;
            match val_ref {
                Reference::Borrowed(s) => s.as_bytes(),
                Reference::Copied(s) => s.as_bytes(),
            }
        } else {
            let (raw, _) = parser
                .skip_one(true)
                .map_err(|e| parse_err(bytes, parser.offset(), e))?;
            raw
        };

        match mask {
            CompiledMask::Redact => unreachable!(),
            CompiledMask::Sha256Hash => {
                let digest = sha256(input_bytes);
                out.push(b'"');
                write_hex(&digest, out);
                out.push(b'"');
            }
            CompiledMask::Blake2bHash => {
                let digest = blake2b_256(input_bytes, masking_salt());
                out.push(b'"');
                write_hex(&digest, out);
                out.push(b'"');
            }
            CompiledMask::RegexReplace { regex, replacement } => {
                let text = std::str::from_utf8(input_bytes).unwrap_or("");
                let replaced = regex.replace_all(text, replacement.as_str());
                write_json_string(replaced.as_ref(), out);
            }
        }
        Ok(())
    }

    fn has_no_active_descendant_rules(&self, path: &str) -> bool {
        let prefix = format!("{path}.");
        let excludes_clean = match self.filter {
            SourceFilter::All | SourceFilter::None => true,
            SourceFilter::Filtered { excludes, .. } => !excludes
                .iter()
                .any(|p| p.starts_with(&prefix) || p.contains('*')),
        };
        let fls_clean = match &self.sec.fls {
            quorix_common::FlsPolicy::Unrestricted => true,
            quorix_common::FlsPolicy::Include(_) | quorix_common::FlsPolicy::AllOf(_) => false,
            quorix_common::FlsPolicy::Exclude(pats) => !pats
                .iter()
                .any(|p| p.starts_with(&prefix) || is_open_field_pattern(p)),
        };
        let mask_clean = self.masking_rules.iter().all(|r| {
            !r.rule.field_pattern.starts_with(&prefix)
                && !is_open_field_pattern(&r.rule.field_pattern)
        });
        excludes_clean && fls_clean && mask_clean
    }
}

/// Whether `policy` permits `path` or could permit a field below it.
fn fls_could_allow_descendant(policy: &quorix_common::FlsPolicy, path: &str) -> bool {
    match policy {
        quorix_common::FlsPolicy::Unrestricted | quorix_common::FlsPolicy::Exclude(_) => {
            policy.is_field_allowed(path)
        }
        quorix_common::FlsPolicy::Include(patterns) => {
            policy.is_field_allowed(path)
                || patterns
                    .iter()
                    .any(|pat| role_pattern_can_match_descendant(pat, path))
        }
        quorix_common::FlsPolicy::AllOf(policies) => {
            policies.iter().all(|p| fls_could_allow_descendant(p, path))
        }
    }
}

/// Convenience function projecting `raw` `_source` bytes in a single call.
pub fn project_source(
    raw: &Bytes,
    filter: &SourceFilter,
    sec: &SecurityContext,
) -> QuorixResult<Option<Bytes>> {
    SourceProjector::compile(filter, sec)?.project(raw)
}

#[inline]
fn ref_as_str<'a>(r: &'a Reference<'a, 'a, str>) -> &'a str {
    match r {
        Reference::Borrowed(s) => s,
        Reference::Copied(s) => s,
    }
}

pub(crate) fn write_json_string(s: &str, out: &mut Vec<u8>) {
    out.push(b'"');
    for b in s.bytes() {
        match b {
            b'"' => out.extend_from_slice(br#"\""#),
            b'\\' => out.extend_from_slice(br#"\\"#),
            b'\x08' => out.extend_from_slice(br#"\b"#),
            b'\x0c' => out.extend_from_slice(br#"\f"#),
            b'\n' => out.extend_from_slice(br#"\n"#),
            b'\r' => out.extend_from_slice(br#"\r"#),
            b'\t' => out.extend_from_slice(br#"\t"#),
            0x00..=0x1f => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                out.extend_from_slice(br#"\u00"#);
                out.push(HEX[(b >> 4) as usize]);
                out.push(HEX[(b & 0x0f) as usize]);
            }
            _ => out.push(b),
        }
    }
    out.push(b'"');
}

fn write_hex(bytes: &[u8], out: &mut Vec<u8>) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.reserve(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize]);
        out.push(HEX[(b & 0x0f) as usize]);
    }
}

fn parse_err(bytes: &[u8], offset: usize, err: sonic_rs::Error) -> QuorixError {
    let _ = bytes;
    QuorixError::Parsing {
        reason: format!("invalid _source JSON at byte {offset}: {err}"),
        line: None,
        col: None,
        caused_by: None,
    }
}

fn eof_err(_bytes: &[u8], offset: usize) -> QuorixError {
    QuorixError::Parsing {
        reason: format!("unexpected EOF in _source JSON at byte {offset}"),
        line: None,
        col: None,
        caused_by: None,
    }
}

/// UTF-8-safe O(1)-space wildcard matcher (`*` matches zero or more bytes).
fn wildcard_match(pattern: &str, text: &str) -> bool {
    let pat = pattern.as_bytes();
    let txt = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_idx: Option<usize> = None;
    let mut match_idx = 0usize;

    while ti < txt.len() {
        if pi < pat.len() && pat[pi] == txt[ti] {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == b'*' {
            star_idx = Some(pi);
            match_idx = ti;
            pi += 1;
        } else if let Some(si) = star_idx {
            pi = si + 1;
            match_idx += 1;
            ti = match_idx;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == b'*' {
        pi += 1;
    }
    pi == pat.len()
}

/// Returns `true` if `pattern` matches any proper dot-separated ancestor of `path`.
fn is_ancestor_match(pattern: &str, path: &str) -> bool {
    for (idx, b) in path.bytes().enumerate() {
        if b == b'.' && wildcard_match(pattern, &path[..idx]) {
            return true;
        }
    }
    false
}

/// Like [`pattern_can_match_descendant`] for a pattern of a role, which can also hold `?` or a
/// regular expression. Those may match below every object.
fn role_pattern_can_match_descendant(pattern: &str, path: &str) -> bool {
    pattern_can_match_descendant(pattern, path)
        || (is_open_field_pattern(pattern) && (pattern.contains('?') || pattern.starts_with('/')))
}

/// Returns `true` if `pattern` could match a dot-separated descendant of `path`
/// (e.g., pattern `"user.name"` or `"user.*"` for `path = "user"`).
fn pattern_can_match_descendant(pattern: &str, path: &str) -> bool {
    if pattern.contains('*') {
        let mut p_parts = pattern.split('.');
        for t in path.split('.') {
            let Some(p) = p_parts.next() else {
                return false;
            };
            if p == "*" {
                continue;
            }
            if wildcard_match(p, t) {
                continue;
            }
            // A `*` wildcard that spans across dots matches any remaining descendant.
            return p.contains('*')
                && !p.contains('.')
                && wildcard_match(pattern, &format!("{path}.x"));
        }
        return p_parts.next().is_some();
    }
    pattern
        .strip_prefix(path)
        .is_some_and(|rest| rest.starts_with('.'))
}

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-256 (zero external crates, 100% safe Rust)
// ============================================================================

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0_u32; 64];
        for i in 0..16 {
            let b = &chunk[i * 4..i * 4 + 4];
            w[i] = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0_u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

// ============================================================================
// Pure-Rust RFC 7693 BLAKE2b-256 (zero external crates, 100% safe Rust)
// ============================================================================

const BLAKE2B_IV: [u64; 8] = [
    0x6a09_e667_f3bc_c908,
    0xbb67_ae85_84ca_a73b,
    0x3c6e_f372_fe94_f82b,
    0xa54f_f53a_5f1d_36f1,
    0x510e_527f_ade6_82d1,
    0x9b05_688c_2b3e_6c1f,
    0x1f83_d9ab_fb41_bd6b,
    0x5be0_cd19_137e_2179,
];

const BLAKE2B_SIGMA: [[usize; 16]; 12] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
];

fn blake2b_g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

fn blake2b_compress(h: &mut [u64; 8], block: &[u8; 128], t: u128, last: bool) {
    let mut m = [0_u64; 16];
    for i in 0..16 {
        let b = &block[i * 8..i * 8 + 8];
        m[i] = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    }

    let mut v = [0_u64; 16];
    v[..8].copy_from_slice(h);
    v[8..16].copy_from_slice(&BLAKE2B_IV);
    v[12] ^= t as u64;
    v[13] ^= (t >> 64) as u64;
    if last {
        v[14] = !v[14];
    }

    for s in &BLAKE2B_SIGMA {
        blake2b_g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
        blake2b_g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
        blake2b_g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
        blake2b_g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
        blake2b_g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
        blake2b_g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        blake2b_g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
        blake2b_g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
    }

    for i in 0..8 {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

/// The mask of `algorithm` for keyword doc values: it gives the same text that the masked
/// `_source` shows for the value. `None` when the rule cannot be applied.
pub fn doc_value_mask(algorithm: &MaskingAlgorithm) -> Option<quorix_index::ValueMask> {
    let hex = |digest: &[u8]| {
        let mut out = Vec::with_capacity(digest.len() * 2);
        write_hex(digest, &mut out);
        out
    };
    Some(match algorithm {
        MaskingAlgorithm::Redact => {
            std::sync::Arc::new(|_: &[u8]| REDACTED_JSON[1..REDACTED_JSON.len() - 1].to_vec())
        }
        MaskingAlgorithm::Sha256Hash => {
            std::sync::Arc::new(move |value: &[u8]| hex(&sha256(value)))
        }
        MaskingAlgorithm::Blake2bHash => {
            std::sync::Arc::new(move |value: &[u8]| hex(&blake2b_256(value, masking_salt())))
        }
        MaskingAlgorithm::RegexReplace {
            pattern,
            replacement,
        } => {
            let regex = Regex::new(pattern).ok()?;
            let replacement = replacement.clone();
            std::sync::Arc::new(move |value: &[u8]| {
                let text = std::str::from_utf8(value).unwrap_or("");
                regex
                    .replace_all(text, replacement.as_str())
                    .into_owned()
                    .into_bytes()
            })
        }
    })
}

/// Salt of masked values unless [`set_masking_salt`] sets another one, the same as in OpenSearch.
pub const DEFAULT_MASKING_SALT: &str = "e1ukloTsQlOgPquJ";

static MASKING_SALT: std::sync::OnceLock<[u8; 16]> = std::sync::OnceLock::new();

/// The first 16 bytes of `salt`.
fn salt_bytes(salt: &str) -> Option<[u8; 16]> {
    salt.as_bytes().first_chunk().copied()
}

/// Sets the salt of values that a masking rule hashes. It is set once, before the node serves
/// requests, and has to be the same on all nodes.
pub fn set_masking_salt(salt: &str) -> QuorixResult<()> {
    let Some(bytes) = salt_bytes(salt) else {
        return Err(QuorixError::IllegalArgument {
            reason: "Provided compliance salt must at least contain 16 bytes".to_owned(),
        });
    };
    if *MASKING_SALT.get_or_init(|| bytes) == bytes {
        Ok(())
    } else {
        Err(QuorixError::IllegalArgument {
            reason: "the compliance salt is already in use".to_owned(),
        })
    }
}

fn masking_salt() -> &'static [u8; 16] {
    MASKING_SALT.get_or_init(|| salt_bytes(DEFAULT_MASKING_SALT).unwrap_or_default())
}

/// Salted BLAKE2b-256 (RFC 7693 with the salt in the parameter block).
fn blake2b_256(data: &[u8], salt: &[u8; 16]) -> [u8; 32] {
    let mut h = BLAKE2B_IV;
    h[0] ^= 0x0101_0000 ^ 32; // fanout=1, depth=1, digest_len=32
    let salt = u128::from_le_bytes(*salt);
    h[4] ^= salt as u64;
    h[5] ^= (salt >> 64) as u64;

    let mut pos = 0_usize;
    let mut t = 0_u128;
    let mut block = [0_u8; 128];

    while data.len().saturating_sub(pos) > 128 {
        block.copy_from_slice(&data[pos..pos + 128]);
        t = t.wrapping_add(128);
        blake2b_compress(&mut h, &block, t, false);
        pos += 128;
    }

    let rem = data.len() - pos;
    block = [0_u8; 128];
    block[..rem].copy_from_slice(&data[pos..]);
    t = t.wrapping_add(rem as u128);
    blake2b_compress(&mut h, &block, t, true);

    let mut out = [0_u8; 32];
    for i in 0..4 {
        out[i * 8..i * 8 + 8].copy_from_slice(&h[i].to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_and_blake2b_match_standard_vectors() {
        let mut hex = Vec::new();
        write_hex(&sha256(b"abc"), &mut hex);
        assert_eq!(
            std::str::from_utf8(&hex).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        hex.clear();
        write_hex(&blake2b_256(b"", &[0; 16]), &mut hex);
        assert_eq!(
            std::str::from_utf8(&hex).unwrap(),
            "0e5751c026e543b2e8ab2eb06099daa1d1e5df47778f7787faab45cdf12fe3a8"
        );

        // Python: hashlib.blake2b(value, digest_size=32, salt=salt)
        hex.clear();
        let salt = salt_bytes(DEFAULT_MASKING_SALT).unwrap();
        write_hex(&blake2b_256(b"ada@example.org", &salt), &mut hex);
        assert_eq!(
            std::str::from_utf8(&hex).unwrap(),
            "78bbea4468be221a0197497741229b659ed3c93b2d0429612f45dd0ffddb0d9b"
        );
    }

    #[test]
    fn streaming_source_filter_handles_includes_excludes_nested_arrays_and_masking() {
        let raw = Bytes::from_static(
            br#"{"title":"hello \"world\"","secret":"s3cr3t","meta":{"owner":"alice","ip":"10.0.0.42","tag":"ops"},"items":[{"id":1,"secret":"x"},{"id":2,"name":"b"}],"email":"a@b.com"}"#,
        );
        let filter = SourceFilter::Filtered {
            includes: vec![
                "title".into(),
                "meta.*".into(),
                "items.id".into(),
                "email".into(),
            ],
            excludes: vec!["meta.tag".into(), "secret".into()],
        };
        let sec = SecurityContext::unrestricted()
            .with_fls(quorix_common::FlsPolicy::Exclude(vec!["meta.owner".into()]))
            .with_masking_rule(FieldMaskingRule::new("email", MaskingAlgorithm::Redact))
            .with_masking_rule(FieldMaskingRule::new(
                "meta.ip",
                MaskingAlgorithm::RegexReplace {
                    pattern: r"\.\d+$".into(),
                    replacement: ".0".into(),
                },
            ));
        let out = project_source(&raw, &filter, &sec)
            .expect("project")
            .expect("some");
        assert_eq!(
            std::str::from_utf8(&out).unwrap(),
            r#"{"title":"hello \"world\"","meta":{"ip":"10.0.0.0"},"items":[{"id":1},{"id":2}],"email":"[REDACTED]"}"#
        );
    }

    #[test]
    fn masking_handles_arrays_objects_and_null() {
        let raw = Bytes::from_static(
            br#"{"cards":["4111-2222",null,"5555-6666"],"empty":null,"pay":{"who":"alice","card":"4111-2222","cards":["3782-9999",null],"note":null}}"#,
        );
        let sec = SecurityContext::unrestricted()
            .with_masking_rule(FieldMaskingRule::new(
                "cards",
                MaskingAlgorithm::RegexReplace {
                    pattern: r"\d{4}$".into(),
                    replacement: "****".into(),
                },
            ))
            .with_masking_rule(FieldMaskingRule::new("empty", MaskingAlgorithm::Redact))
            .with_masking_rule(FieldMaskingRule::new(
                "pay",
                MaskingAlgorithm::RegexReplace {
                    pattern: r"\d{4}$".into(),
                    replacement: "****".into(),
                },
            ));
        let out = project_source(&raw, &SourceFilter::All, &sec)
            .expect("project")
            .expect("some");
        assert_eq!(
            std::str::from_utf8(&out).unwrap(),
            r#"{"cards":["4111-****",null,"5555-****"],"empty":null,"pay":{"who":"alice","card":"4111-****","cards":["3782-****",null],"note":null}}"#
        );
    }
}
