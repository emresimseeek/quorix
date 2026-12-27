//! Shared ECS / OpenSearch Grok pattern library, recursive `%{PATTERN:field}` expansion,
//! `parse` named-capture regex compilation, and `rex` (`mode=extract` / `mode=sed`) execution.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;

/// Maximum recursive expansion depth for nested `%{PATTERN}` references.
const MAX_EXPANSION_DEPTH: usize = 32;

/// Largest expanded regex a grok pattern may produce.
const MAX_EXPANDED_LEN: usize = 256 * 1024;

/// Built-in ECS / OpenSearch compatible Grok patterns.
const BUILTIN_PATTERNS: &[(&str, &str)] = &[
    ("USERNAME", r"[a-zA-Z0-9._-]+"),
    ("USER", r"%{USERNAME}"),
    (
        "EMAILADDRESS",
        r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+",
    ),
    ("INT", r"(?:[+-]?(?:[0-9]+))"),
    ("POSINT", r"\b(?:[1-9][0-9]*)\b"),
    (
        "BASE10NUM",
        r"(?:[+-]?(?:(?:[0-9]+(?:\.[0-9]+)?)|(?:\.[0-9]+)))",
    ),
    ("NUMBER", r"(?:%{BASE10NUM})"),
    ("WORD", r"\b\w+\b"),
    ("NOTSPACE", r"\S+"),
    ("SPACE", r"\s*"),
    ("DATA", r".*?"),
    ("GREEDYDATA", r".*"),
    ("QUOTEDSTRING", r#"(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')"#),
    ("QS", r"%{QUOTEDSTRING}"),
    (
        "UUID",
        r"[A-Fa-f0-9]{8}-(?:[A-Fa-f0-9]{4}-){3}[A-Fa-f0-9]{12}",
    ),
    (
        "MAC",
        r"(?:(?:[A-Fa-f0-9]{2}:){5}[A-Fa-f0-9]{2}|(?:[A-Fa-f0-9]{2}-){5}[A-Fa-f0-9]{2})",
    ),
    (
        "IPV4",
        r"(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)",
    ),
    (
        "IPV6",
        r"(?:(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}|(?:[0-9A-Fa-f]{1,4}:){1,7}:|:(?::[0-9A-Fa-f]{1,4}){1,7}|::1|::)",
    ),
    ("IP", r"(?:%{IPV6}|%{IPV4})"),
    (
        "HOSTNAME",
        r"\b(?:[0-9A-Za-z][0-9A-Za-z-]{0,62})(?:\.(?:[0-9A-Za-z][0-9A-Za-z-]{0,62}))*\.?\b",
    ),
    ("IPORHOST", r"(?:%{IP}|%{HOSTNAME})"),
    ("PORT", r"\b(?:[1-9][0-9]{0,4})\b"),
    ("URIPROTO", r"[A-Za-z][A-Za-z0-9+\-.]+"),
    ("URIHOST", r"%{IPORHOST}(?::%{POSINT})?"),
    ("URIPATH", r"(?:/[A-Za-z0-9$.+!*'(),~:;=@#%_\-]*)+"),
    ("URIPARAM", r"\?[A-Za-z0-9$.+!*'|(){},~@#%&/=:;_?\-\[\]<>]*"),
    ("URIPATHPARAM", r"%{URIPATH}(?:%{URIPARAM})?"),
    (
        "URI",
        r"%{URIPROTO}://(?:%{USER}(?::[^@]*)?@)?(?:%{URIHOST})?(?:%{URIPATHPARAM})?",
    ),
    ("UNIXPATH", r"(?:/[\w_%!$@:.,+~-]*)+"),
    (
        "WINPATH",
        r#"(?:[A-Za-z]:\\(?:[^\\/:*?"<>|\r\n]+\\)*[^\\/:*?"<>|\r\n]*)"#,
    ),
    ("PATH", r"(?:%{UNIXPATH}|%{WINPATH})"),
    (
        "LOGLEVEL",
        r"(?:[Aa]lert|ALERT|[Tt]race|TRACE|[Dd]ebug|DEBUG|[Nn]otice|NOTICE|[Ii]nfo|INFO|[Ww]arn(?:ing)?|WARN(?:ING)?|[Ee]rr(?:or)?|ERR(?:OR)?|[Cc]rit(?:ical)?|CRIT(?:ICAL)?|[Ff]atal|FATAL|[Ss]evere|SEVERE|EMERG(?:ENCY)?|[Ee]merg(?:ency)?)",
    ),
    (
        "MONTH",
        r"\b(?:[Jj]an(?:uary|uar)?|[Ff]eb(?:ruary|ruar)?|[Mm](?:a|ä)?r(?:ch|z)?|[Aa]pr(?:il)?|[Mm]a(?:y|i)?|[Jj]un(?:e|i)?|[Jj]ul(?:y)?|[Aa]ug(?:ust)?|[Ss]ep(?:tember)?|[Oo](?:c|k)?t(?:ober)?|[Nn]ov(?:ember)?|[Dd]e(?:c|z)(?:ember)?)\b",
    ),
    ("MONTHNUM", r"(?:0?[1-9]|1[0-2])"),
    ("MONTHDAY", r"(?:(?:0[1-9])|(?:[12][0-9])|(?:3[01])|[1-9])"),
    ("YEAR", r"(?:\d\d){1,2}"),
    ("HOUR", r"(?:2[0123]|[01]?[0-9])"),
    ("MINUTE", r"(?:[0-5][0-9])"),
    ("SECOND", r"(?:(?:[0-5]?[0-9]|60)(?:[:.,][0-9]+)?)"),
    ("TIME", r"(?:%{HOUR}:%{MINUTE}(?::%{SECOND})?)"),
    ("DATE_US", r"%{MONTHNUM}[/-]%{MONTHDAY}[/-]%{YEAR}"),
    ("DATE_EU", r"%{MONTHDAY}[./-]%{MONTHNUM}[./-]%{YEAR}"),
    ("DATE", r"(?:%{DATE_US}|%{DATE_EU})"),
    (
        "HTTPDATE",
        r"%{MONTHDAY}/%{MONTH}/%{YEAR}:%{TIME} [+-][0-9]{4}",
    ),
    ("SYSLOGTIMESTAMP", r"%{MONTH} +%{MONTHDAY} %{TIME}"),
    (
        "TIMESTAMP_ISO8601",
        r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?",
    ),
    ("HTTPDUSER", r"(?:%{EMAILADDRESS}|%{USER})"),
    (
        "COMMONAPACHELOG",
        r#"%{IPORHOST:clientip} %{HTTPDUSER:ident} %{HTTPDUSER:auth} \[%{HTTPDATE:timestamp}\] "(?:%{WORD:verb} %{NOTSPACE:request}(?: HTTP/%{NUMBER:httpversion})?|%{DATA:rawrequest})" %{NUMBER:response} (?:%{NUMBER:bytes}|-)"#,
    ),
    (
        "COMBINEDAPACHELOG",
        r#"%{COMMONAPACHELOG} %{QS:referrer} %{QS:agent}"#,
    ),
];

/// Returns the static built-in Grok pattern registry.
#[must_use]
pub fn builtin_patterns() -> &'static HashMap<&'static str, &'static str> {
    static MAP: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    MAP.get_or_init(|| BUILTIN_PATTERNS.iter().copied().collect())
}

/// Normalizes PCRE/Oniguruma-style named captures `(?<name>...)` to Rust `regex` `(?P<name>...)`.
///
/// Leaves lookbehind assertions `(?<=...)` and `(?<!...)` untouched.
#[must_use]
pub fn normalize_named_captures(pattern: &str) -> String {
    let bytes = pattern.as_bytes();
    let mut out = String::with_capacity(pattern.len() + 8);
    let mut i = 0;
    let mut escaped = false;
    while i < bytes.len() {
        let ch = bytes[i];
        if escaped {
            out.push(ch as char);
            escaped = false;
            i += 1;
            continue;
        }
        if ch == b'\\' {
            out.push('\\');
            escaped = true;
            i += 1;
            continue;
        }
        if ch == b'('
            && i + 2 < bytes.len()
            && bytes[i + 1] == b'?'
            && bytes[i + 2] == b'<'
            && i + 3 < bytes.len()
            && bytes[i + 3] != b'='
            && bytes[i + 3] != b'!'
        {
            out.push_str("(?P<");
            i += 3;
            continue;
        }
        if let Some(c) = pattern[i..].chars().next() {
            out.push(c);
            i += c.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Expands a Grok pattern string with `%{PATTERN}` or `%{PATTERN:field_name}` placeholders
/// into a Rust `regex` pattern string and ordered list of capture names.
pub fn expand_grok_pattern(
    pattern: &str,
    custom_patterns: &HashMap<String, String>,
) -> Result<(String, Vec<String>), String> {
    let mut seen_names = HashSet::new();
    let mut ordered_names = Vec::new();
    let expanded = expand_recursive(
        pattern,
        custom_patterns,
        0,
        &mut seen_names,
        &mut ordered_names,
    )?;
    // Also normalize any inline (?<name>...) groups written directly in the pattern.
    let normalized = normalize_named_captures(&expanded);
    Ok((normalized, ordered_names))
}

fn expand_recursive(
    input: &str,
    custom_patterns: &HashMap<String, String>,
    depth: usize,
    seen_names: &mut HashSet<String>,
    ordered_names: &mut Vec<String>,
) -> Result<String, String> {
    if depth > MAX_EXPANSION_DEPTH {
        return Err(format!(
            "grok pattern exceeded maximum expansion depth ({MAX_EXPANSION_DEPTH})"
        ));
    }

    let builtins = builtin_patterns();
    let mut out = String::with_capacity(input.len() * 2);
    let mut rest = input;

    while let Some(start) = rest.find("%{") {
        out.push_str(&rest[..start]);
        if out.len() > MAX_EXPANDED_LEN {
            return Err("grok pattern expands to too large an expression".to_owned());
        }
        let after_open = &rest[start + 2..];
        let Some(end) = after_open.find('}') else {
            return Err(format!("unclosed grok pattern reference in '{input}'"));
        };
        let token = &after_open[..end];
        rest = &after_open[end + 1..];

        let mut parts = token.split(':');
        let Some(pat_name) = parts.next().filter(|s| !s.is_empty()) else {
            return Err("empty grok pattern name in '%{}'".to_owned());
        };
        let field_name = parts.next().filter(|s| !s.is_empty());
        // Optional third segment (e.g., `int`, `float`, `string`) is accepted and ignored
        // here; schema/eval layer handles explicit casts when needed.

        let raw_def = custom_patterns
            .get(pat_name)
            .map(String::as_str)
            .or_else(|| builtins.get(pat_name).copied())
            .ok_or_else(|| format!("unknown grok pattern '{pat_name}'"))?;

        let inner = expand_recursive(
            raw_def,
            custom_patterns,
            depth + 1,
            seen_names,
            ordered_names,
        )?;
        if out.len().saturating_add(inner.len()) > MAX_EXPANDED_LEN {
            return Err("grok pattern expands to too large an expression".to_owned());
        }

        if let Some(name) = field_name {
            if seen_names.insert(name.to_owned()) {
                ordered_names.push(name.to_owned());
                out.push_str("(?P<");
                out.push_str(name);
                out.push('>');
                out.push_str(&inner);
                out.push(')');
            } else {
                out.push_str("(?:");
                out.push_str(&inner);
                out.push(')');
            }
        } else {
            out.push_str("(?:");
            out.push_str(&inner);
            out.push(')');
        }
    }

    out.push_str(rest);
    if out.len() > MAX_EXPANDED_LEN {
        return Err("grok pattern expands to too large an expression".to_owned());
    }
    Ok(out)
}

/// Compiled Grok matcher ready to extract named capture groups from input strings.
#[derive(Debug, Clone)]
pub struct CompiledGrok {
    /// Compiled Rust regular expression.
    pub regex: Regex,
    /// Ordered named capture field names.
    pub capture_names: Vec<String>,
}

impl CompiledGrok {
    /// Compiles a Grok pattern using built-in ECS / OpenSearch patterns.
    pub fn compile(pattern: &str) -> Result<Self, String> {
        Self::compile_with_custom(pattern, &HashMap::new())
    }

    /// Compiles a Grok pattern with additional custom pattern definitions.
    pub fn compile_with_custom(
        pattern: &str,
        custom_patterns: &HashMap<String, String>,
    ) -> Result<Self, String> {
        let (expanded, mut capture_names) = expand_grok_pattern(pattern, custom_patterns)?;
        let regex = Regex::new(&expanded)
            .map_err(|e| format!("failed to compile grok pattern '{pattern}': {e}"))?;
        // Ensure any inline named groups are also included in capture_names.
        for name in regex.capture_names().flatten() {
            if !capture_names.iter().any(|n| n == name) {
                capture_names.push(name.to_owned());
            }
        }
        Ok(Self {
            regex,
            capture_names,
        })
    }

    /// Matches `input` and returns values aligned with [`Self::capture_names`].
    #[must_use]
    pub fn extract<'a>(&self, input: &'a str) -> Vec<Option<&'a str>> {
        let Some(caps) = self.regex.captures(input) else {
            return vec![None; self.capture_names.len()];
        };
        self.capture_names
            .iter()
            .map(|name| caps.name(name).map(|m| m.as_str()))
            .collect()
    }
}

/// Compiled `parse <field> '<regex>'` matcher.
#[derive(Debug, Clone)]
pub struct CompiledParse {
    /// Compiled Rust regular expression.
    pub regex: Regex,
    /// Ordered named capture field names.
    pub capture_names: Vec<String>,
}

impl CompiledParse {
    /// Compiles a PPL `parse` pattern with named capture groups.
    pub fn compile(pattern: &str) -> Result<Self, String> {
        let normalized = normalize_named_captures(pattern);
        let regex = Regex::new(&normalized)
            .map_err(|e| format!("failed to compile parse regex '{pattern}': {e}"))?;
        let capture_names: Vec<String> = regex
            .capture_names()
            .flatten()
            .map(ToOwned::to_owned)
            .collect();
        Ok(Self {
            regex,
            capture_names,
        })
    }

    /// Extracts capture values aligned with [`Self::capture_names`].
    #[must_use]
    pub fn extract<'a>(&self, input: &'a str) -> Vec<Option<&'a str>> {
        let Some(caps) = self.regex.captures(input) else {
            return vec![None; self.capture_names.len()];
        };
        self.capture_names
            .iter()
            .map(|name| caps.name(name).map(|m| m.as_str()))
            .collect()
    }
}

/// Compiled `rex` operator supporting both `mode=extract` and `mode=sed`.
#[derive(Debug, Clone)]
pub enum CompiledRex {
    /// Extract named capture groups from input text.
    Extract {
        /// Compiled regular expression.
        regex: Regex,
        /// Ordered named capture field names.
        capture_names: Vec<String>,
        /// Maximum number of matches to extract (`1` by default).
        max_match: usize,
    },
    /// Sed-style regex substitution (`s/pattern/replacement/flags`).
    Sed {
        /// Compiled search regular expression.
        regex: Regex,
        /// Replacement string in Rust `regex` format.
        replacement: String,
        /// When `true`, replace all matches (`g` flag).
        global: bool,
    },
}

impl CompiledRex {
    /// Compiles a `rex` extraction pattern.
    pub fn compile_extract(pattern: &str, max_match: Option<u64>) -> Result<Self, String> {
        let normalized = normalize_named_captures(pattern);
        let regex = Regex::new(&normalized)
            .map_err(|e| format!("failed to compile rex extract pattern '{pattern}': {e}"))?;
        let capture_names: Vec<String> = regex
            .capture_names()
            .flatten()
            .map(ToOwned::to_owned)
            .collect();
        let max_match = max_match.unwrap_or(1).max(1) as usize;
        Ok(Self::Extract {
            regex,
            capture_names,
            max_match,
        })
    }

    /// Compiles a `rex` sed substitution expression (`s/pattern/replacement/flags`).
    pub fn compile_sed(expr: &str) -> Result<Self, String> {
        let (pattern, replacement, flags) = parse_sed_expr(expr)?;
        let mut full_pattern = String::new();
        if flags.contains('i') {
            full_pattern.push_str("(?i)");
        }
        full_pattern.push_str(&pattern);
        let regex = Regex::new(&full_pattern)
            .map_err(|e| format!("failed to compile rex sed pattern '{expr}': {e}"))?;
        let global = flags.contains('g');
        Ok(Self::Sed {
            regex,
            replacement: normalize_sed_replacement(&replacement),
            global,
        })
    }

    /// Applies sed replacement to `input`. Returns `None` if called on `Extract`.
    #[must_use]
    pub fn apply_sed(&self, input: &str) -> Option<String> {
        match self {
            Self::Sed {
                regex,
                replacement,
                global,
            } => {
                let replaced = if *global {
                    regex.replace_all(input, replacement.as_str())
                } else {
                    regex.replace(input, replacement.as_str())
                };
                Some(replaced.into_owned())
            }
            Self::Extract { .. } => None,
        }
    }
}

/// Parses `s<delim>pattern<delim>replacement<delim>flags`.
fn parse_sed_expr(expr: &str) -> Result<(String, String, String), String> {
    let trimmed = expr.trim();
    let mut chars = trimmed.chars();
    if chars.next() != Some('s') {
        return Err(format!(
            "invalid sed expression '{expr}': must start with 's'"
        ));
    }
    let Some(delim) = chars.next() else {
        return Err(format!(
            "invalid sed expression '{expr}': missing delimiter"
        ));
    };
    let rest = &trimmed[1 + delim.len_utf8()..];
    let mut parts = Vec::with_capacity(3);
    let mut current = String::new();
    let mut escaped = false;

    for ch in rest.chars() {
        if escaped {
            if ch != delim {
                current.push('\\');
            }
            current.push(ch);
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == delim && parts.len() < 2 {
            parts.push(std::mem::take(&mut current));
        } else {
            current.push(ch);
        }
    }
    if escaped {
        current.push('\\');
    }
    parts.push(current);

    if parts.len() != 3 {
        return Err(format!(
            "invalid sed expression '{expr}': expected s{delim}pattern{delim}replacement{delim}flags"
        ));
    }
    let flags = parts.pop().unwrap_or_default();
    let replacement = parts.pop().unwrap_or_default();
    let pattern = parts.pop().unwrap_or_default();
    Ok((pattern, replacement, flags))
}

/// Converts `\1`..`\9` sed backreferences into `${1}`..`${9}` for Rust `regex::Regex`.
fn normalize_sed_replacement(rep: &str) -> String {
    let bytes = rep.as_bytes();
    let mut out = String::with_capacity(rep.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
            out.push_str("${");
            out.push(bytes[i + 1] as char);
            out.push('}');
            i += 2;
        } else if let Some(ch) = rep[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_and_matches_observability_grok() {
        let grok = CompiledGrok::compile(
            "%{IP:client_ip} %{LOGLEVEL:level} %{INT:status} %{GREEDYDATA:detail}",
        )
        .expect("compile grok");
        assert_eq!(
            grok.capture_names,
            vec!["client_ip", "level", "status", "detail"]
        );
        let vals = grok.extract("10.0.1.42 ERROR 503 upstream secret-1234 timeout");
        assert_eq!(
            vals,
            vec![
                Some("10.0.1.42"),
                Some("ERROR"),
                Some("503"),
                Some("upstream secret-1234 timeout"),
            ]
        );
    }

    #[test]
    fn expands_combined_apache_log() {
        let grok = CompiledGrok::compile("%{COMBINEDAPACHELOG}").expect("compile combined apache");
        let line = r#"127.0.0.1 - frank [10/Oct/2000:13:55:36 -0700] "GET /apache_pb.gif HTTP/1.0" 200 2326 "http://www.example.com/start.html" "Mozilla/4.08""#;
        let vals = grok.extract(line);
        let ip_idx = grok
            .capture_names
            .iter()
            .position(|n| n == "clientip")
            .expect("clientip");
        let resp_idx = grok
            .capture_names
            .iter()
            .position(|n| n == "response")
            .expect("response");
        assert_eq!(vals[ip_idx], Some("127.0.0.1"));
        assert_eq!(vals[resp_idx], Some("200"));
    }

    #[test]
    fn rex_sed_global_and_single_replace() {
        let sed_g = CompiledRex::compile_sed("s/secret-[0-9]+/REDACTED/g").expect("compile sed");
        assert_eq!(
            sed_g.apply_sed("tok=secret-11 and secret-22"),
            Some("tok=REDACTED and REDACTED".to_owned())
        );

        let sed_once =
            CompiledRex::compile_sed("s/secret-[0-9]+/REDACTED/").expect("compile sed once");
        assert_eq!(
            sed_once.apply_sed("tok=secret-11 and secret-22"),
            Some("tok=REDACTED and secret-22".to_owned())
        );
    }

    #[test]
    fn parse_supports_pcre_named_captures() {
        let p = CompiledParse::compile(r"user=(?<user>\w+) status=(?<status>\d+)")
            .expect("compile parse");
        assert_eq!(p.capture_names, vec!["user", "status"]);
        assert_eq!(
            p.extract("req user=alice status=200 ok"),
            vec![Some("alice"), Some("200")]
        );
    }

    #[test]
    fn exponential_grok_expansion_is_refused() {
        let mut defs = HashMap::new();
        defs.insert("L0".to_owned(), "x".to_owned());
        for i in 1..=25 {
            defs.insert(format!("L{i}"), format!("%{{L{}}}%{{L{}}}", i - 1, i - 1));
        }
        let err = expand_grok_pattern("%{L25}", &defs).expect_err("must cap expansion");
        assert!(err.contains("too large"), "unexpected: {err}");
    }
}
