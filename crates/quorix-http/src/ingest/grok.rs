//! Built-in ECS/syslog Grok pattern library and recursive `%{PATTERN[:semantic[:type]]}`
//! compiler.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{QuorixError, QuorixResult};
use regex::Regex;

const MAX_GROK_EXPAND_DEPTH: usize = 32;

/// Built-in Grok patterns returned by `GET /_ingest/processor/grok`.
#[must_use]
pub fn builtin_grok_patterns() -> BTreeMap<&'static str, &'static str> {
    let entries: &[(&'static str, &'static str)] = &[
        ("USERNAME", r"[a-zA-Z0-9._-]+"),
        ("USER", r"%{USERNAME}"),
        ("INT", r"(?:[+-]?(?:[0-9]+))"),
        ("BASE10NUM", r"(?:[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+))"),
        ("NUMBER", r"(?:%{BASE10NUM})"),
        ("POSINT", r"\b(?:[1-9][0-9]*)\b"),
        ("NONNEGINT", r"\b(?:[0-9]+)\b"),
        ("WORD", r"\b\w+\b"),
        ("NOTSPACE", r"\S+"),
        ("SPACE", r"\s*"),
        ("DATA", r".*?"),
        ("GREEDYDATA", r".*"),
        ("QUOTEDSTRING", r#""(?:\\.|[^"\\])*""#),
        (
            "UUID",
            r"[A-Fa-f0-9]{8}-(?:[A-Fa-f0-9]{4}-){3}[A-Fa-f0-9]{12}",
        ),
        ("MAC", r"(?:[A-Fa-f0-9]{2}[:-]){5}[A-Fa-f0-9]{2}"),
        (
            "IPV4",
            r"(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)",
        ),
        ("IPV6", r"(?:[0-9A-Fa-f:]+:[0-9A-Fa-f:]*)"),
        ("IP", r"(?:%{IPV6}|%{IPV4})"),
        (
            "HOSTNAME",
            r"\b(?:[0-9A-Za-z][0-9A-Za-z-]{0,62})(?:\.(?:[0-9A-Za-z][0-9A-Za-z-]{0,62}))*\.?\b",
        ),
        ("IPORHOST", r"(?:%{IP}|%{HOSTNAME})"),
        ("HOSTPORT", r"%{IPORHOST}:%{POSINT}"),
        ("PATH", r"(?:/[^\s]*)"),
        ("URIPROTO", r"[A-Za-z][A-Za-z0-9+.\-]*"),
        ("URIHOST", r"%{IPORHOST}(?::%{POSINT})?"),
        ("URIPATH", r"(?:/[A-Za-z0-9$.+!*'(),~:;=@#%_\-]*)+"),
        ("URIPARAM", r"\?[A-Za-z0-9$.+!*'(),~&:;=@#%_\-]*"),
        (
            "URI",
            r"%{URIPROTO}://(?:%{USER}@)?%{URIHOST}(?:%{URIPATH})?(?:\?[^\s#]*)?",
        ),
        (
            "MONTH",
            r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b",
        ),
        ("MONTHNUM", r"(?:0?[1-9]|1[0-2])"),
        ("MONTHDAY", r"(?:(?:0[1-9])|(?:[12][0-9])|(?:3[01])|[1-9])"),
        (
            "DAY",
            r"(?:Mon(?:day)?|Tue(?:sday)?|Wed(?:nesday)?|Thu(?:rsday)?|Fri(?:day)?|Sat(?:urday)?|Sun(?:day)?)",
        ),
        ("YEAR", r"(?>\d\d){1,2}"),
        ("HOUR", r"(?:2[0123]|[01]?[0-9])"),
        ("MINUTE", r"(?:[0-5][0-9])"),
        ("SECOND", r"(?:(?:[0-5]?[0-9]|60)(?:[:.,][0-9]+)?)"),
        ("TIME", r"(?:%{HOUR}:%{MINUTE}:%{SECOND})"),
        (
            "TIMESTAMP_ISO8601",
            r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?",
        ),
        ("HTTPDATE", r"%{MONTHDAY}/%{MONTH}/\d{4}:%{TIME} [+-]\d{4}"),
        ("SYSLOGTIMESTAMP", r"%{MONTH} +%{MONTHDAY} %{TIME}"),
        ("SYSLOGHOST", r"%{IPORHOST}"),
        (
            "SYSLOGPROG",
            r"[\x21-\x5a\x5c\x5e-\x7e]+(?:\[%{POSINT:pid}\])?",
        ),
        (
            "SYSLOGBASE",
            r"%{SYSLOGTIMESTAMP:timestamp} %{SYSLOGHOST:logsource} %{SYSLOGPROG}:",
        ),
        (
            "COMMONAPACHELOG",
            r#"%{IPORHOST:clientip} %{HTTPDUSER:ident} %{HTTPDUSER:auth} \[%{HTTPDATE:timestamp}\] "(?:%{WORD:verb} %{NOTSPACE:request}(?: HTTP/%{NUMBER:httpversion})?|%{DATA:rawrequest})" %{NUMBER:response} (?:%{NUMBER:bytes}|-)"#,
        ),
        ("HTTPDUSER", r"(?:%{USERNAME}|-)"),
        (
            "COMBINEDAPACHELOG",
            r#"%{COMMONAPACHELOG} %{QS:referrer} %{QS:agent}"#,
        ),
        ("QS", r"%{QUOTEDSTRING}"),
        (
            "LOGLEVEL",
            r"(?:TRACE|DEBUG|INFO|WARN(?:ING)?|ERROR|FATAL|CRITICAL)",
        ),
    ];
    let mut map = BTreeMap::new();
    for &(k, v) in entries {
        map.insert(k, v);
    }
    map
}

/// Optional type coercion annotation inside `%{PATTERN:field:type}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrokFieldType {
    String,
    Int,
    Float,
}

/// Compiled Grok regex paired with semantic capture type metadata.
#[derive(Debug)]
pub struct CompiledGrok {
    pub regex: Regex,
    pub field_types: BTreeMap<String, GrokFieldType>,
}

/// Compiles a Grok pattern using built-in definitions plus optional custom overrides.
pub fn compile_grok(
    pattern: &str,
    custom_defs: &BTreeMap<String, String>,
) -> QuorixResult<CompiledGrok> {
    let mut defs = BTreeMap::new();
    for (k, v) in builtin_grok_patterns() {
        defs.insert(k.to_owned(), v.to_owned());
    }
    for (k, v) in custom_defs {
        defs.insert(k.clone(), v.clone());
    }
    let mut field_types = BTreeMap::new();
    let expanded = expand_grok(pattern, &defs, &mut field_types, 0)?;
    // Rust `regex` crate does not support atomic group `(?>...)`; rewrite to non-capturing group.
    let normalized = expanded.replace("(?>", "(?:");
    let regex = Regex::new(&normalized).map_err(|err| QuorixError::IllegalArgument {
        reason: format!("invalid grok pattern [{pattern}]: {err}"),
    })?;
    Ok(CompiledGrok { regex, field_types })
}

fn expand_grok(
    input: &str,
    defs: &BTreeMap<String, String>,
    field_types: &mut BTreeMap<String, GrokFieldType>,
    depth: usize,
) -> QuorixResult<String> {
    if depth > MAX_GROK_EXPAND_DEPTH {
        return Err(QuorixError::IllegalArgument {
            reason: "grok pattern expansion exceeded maximum recursion depth".to_owned(),
        });
    }
    let mut out = String::with_capacity(input.len() * 2);
    let mut rest = input;
    while let Some(start) = rest.find("%{") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find('}') else {
            out.push_str(&rest[start..]);
            return Ok(out);
        };
        let token = &after[..end];
        let parts: Vec<&str> = token.split(':').collect();
        let pat_name = parts[0];
        let def = defs
            .get(pat_name)
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: format!("unknown grok pattern [{pat_name}]"),
            })?;
        let expanded = expand_grok(def, defs, field_types, depth + 1)?;
        if parts.len() >= 2 && !parts[1].is_empty() {
            let semantic = parts[1];
            // Rust regex capture names cannot contain dots; replace `.` with `__dot__`.
            let safe_name = semantic.replace('.', "__dot__");
            let ty = match parts.get(2).copied() {
                Some("int") => GrokFieldType::Int,
                Some("float") => GrokFieldType::Float,
                _ => GrokFieldType::String,
            };
            field_types.insert(semantic.to_owned(), ty);
            out.push_str("(?P<");
            out.push_str(&safe_name);
            out.push('>');
            out.push_str(&expanded);
            out.push(')');
        } else {
            out.push_str("(?:");
            out.push_str(&expanded);
            out.push(')');
        }
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}
