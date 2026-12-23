//! Built-in ECS/syslog Grok pattern library and recursive `%{PATTERN[:semantic[:type]]}`
//! compiler.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{QuorixError, QuorixResult};

const MAX_GROK_EXPAND_DEPTH: usize = 32;

/// Definitions of the grok pattern library, one `NAME expression` per line.
const PATTERN_LIBRARY: &str = include_str!("grok_patterns.txt");

/// Built-in Grok patterns returned by `GET /_ingest/processor/grok`.
#[must_use]
pub fn builtin_grok_patterns() -> BTreeMap<&'static str, &'static str> {
    let mut map = BTreeMap::new();
    for line in PATTERN_LIBRARY.lines() {
        if let Some((name, expr)) = line.split_once(char::is_whitespace) {
            map.insert(name, expr.trim_start());
        }
    }
    map
}

/// Optional type coercion annotation inside `%{PATTERN:field:type}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrokFieldType {
    String,
    Int,
    Float,
    Bool,
}

/// One named capture of a grok expression.
#[derive(Debug, Clone)]
pub struct GrokCapture {
    /// Name of the group in the compiled expression.
    pub group: String,
    /// Field name the user gave.
    pub semantic: String,
    pub ty: GrokFieldType,
}

/// Compiled Grok regex paired with semantic capture type metadata.
#[derive(Debug)]
pub struct CompiledGrok {
    pub regex: fancy_regex::Regex,
    pub captures: Vec<GrokCapture>,
}

/// Compiles a Grok pattern using built-in definitions plus optional custom overrides.
pub fn compile_grok(
    pattern: &str,
    custom_defs: &BTreeMap<String, String>,
) -> QuorixResult<CompiledGrok> {
    let mut defs: BTreeMap<String, String> = BTreeMap::new();
    for (k, v) in builtin_grok_patterns() {
        defs.insert(k.to_owned(), v.to_owned());
    }
    for (k, v) in custom_defs {
        defs.insert(k.clone(), v.clone());
    }
    let mut captures = Vec::new();
    let expanded = expand_grok(pattern, &defs, &mut captures, 0)?;
    let regex = fancy_regex::Regex::new(&expanded).map_err(|err| QuorixError::IllegalArgument {
        reason: format!("{err}"),
    })?;
    Ok(CompiledGrok { regex, captures })
}

fn expand_grok(
    input: &str,
    defs: &BTreeMap<String, String>,
    captures: &mut Vec<GrokCapture>,
    depth: usize,
) -> QuorixResult<String> {
    if depth > MAX_GROK_EXPAND_DEPTH {
        return Err(QuorixError::IllegalArgument {
            reason: "circular reference in pattern".to_owned(),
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
                reason: format!("Unable to find pattern [{pat_name}] in Grok's pattern dictionary"),
            })?;
        if parts.len() >= 2 && !parts[1].is_empty() {
            let semantic = parts[1];
            let ty = match parts.get(2).copied() {
                Some("int" | "integer" | "long") => GrokFieldType::Int,
                Some("float" | "double") => GrokFieldType::Float,
                Some("boolean") => GrokFieldType::Bool,
                _ => GrokFieldType::String,
            };
            let group = format!("g{}", captures.len());
            captures.push(GrokCapture {
                group: group.clone(),
                semantic: semantic.to_owned(),
                ty,
            });
            let expanded = expand_grok(def, defs, captures, depth + 1)?;
            out.push_str("(?P<");
            out.push_str(&group);
            out.push('>');
            out.push_str(&expanded);
            out.push(')');
        } else {
            let expanded = expand_grok(def, defs, captures, depth + 1)?;
            out.push_str("(?:");
            out.push_str(&expanded);
            out.push(')');
        }
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}
