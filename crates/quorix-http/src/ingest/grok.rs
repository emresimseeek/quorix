//! Built-in ECS/syslog Grok pattern library and recursive `%{PATTERN[:semantic[:type]]}`
//! compiler.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{QuorixError, QuorixResult};

const MAX_GROK_EXPAND_DEPTH: usize = 32;

/// Definitions of the grok pattern library, one `NAME expression` per line.
const PATTERN_LIBRARY: &str = include_str!("grok_patterns.txt");

/// Largest expanded expression a grok pattern may compile to.
const MAX_GROK_EXPANDED_LEN: usize = 256 * 1024;
/// Backtracking steps one match may take before it fails.
const GROK_BACKTRACK_LIMIT: usize = 200_000;
/// Compiled patterns kept for reuse across documents.
const GROK_CACHE_CAP: usize = 256;

static BUILTIN: std::sync::LazyLock<BTreeMap<&'static str, &'static str>> =
    std::sync::LazyLock::new(|| {
        let mut map = BTreeMap::new();
        for line in PATTERN_LIBRARY.lines() {
            if let Some((name, expr)) = line.split_once(char::is_whitespace) {
                map.insert(name, expr.trim_start());
            }
        }
        map
    });

type GrokCache = std::sync::Mutex<std::collections::HashMap<String, std::sync::Arc<CompiledGrok>>>;
static CACHE: std::sync::LazyLock<GrokCache> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

/// Built-in Grok patterns returned by `GET /_ingest/processor/grok`.
#[must_use]
pub fn builtin_grok_patterns() -> BTreeMap<&'static str, &'static str> {
    BUILTIN.clone()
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
) -> QuorixResult<std::sync::Arc<CompiledGrok>> {
    let mut key = String::with_capacity(pattern.len() + 16);
    key.push_str(pattern);
    for (k, v) in custom_defs {
        key.push('\u{0}');
        key.push_str(k);
        key.push('\u{1}');
        key.push_str(v);
    }
    if let Ok(cache) = CACHE.lock()
        && let Some(hit) = cache.get(&key)
    {
        return Ok(hit.clone());
    }
    let mut defs: BTreeMap<String, String> = BUILTIN
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    for (k, v) in custom_defs {
        defs.insert(k.clone(), v.clone());
    }
    let mut captures = Vec::new();
    let expanded = expand_grok(pattern, &defs, &mut captures, 0)?;
    let regex = fancy_regex::RegexBuilder::new(&expanded)
        .backtrack_limit(GROK_BACKTRACK_LIMIT)
        .build()
        .map_err(|err| QuorixError::IllegalArgument {
            reason: format!("{err}"),
        })?;
    for name in regex.capture_names().flatten() {
        if !captures.iter().any(|c| c.group == name) {
            captures.push(GrokCapture {
                group: name.to_owned(),
                semantic: name.to_owned(),
                ty: GrokFieldType::String,
            });
        }
    }
    let compiled = std::sync::Arc::new(CompiledGrok { regex, captures });
    if let Ok(mut cache) = CACHE.lock() {
        if cache.len() >= GROK_CACHE_CAP {
            cache.clear();
        }
        cache.insert(key, compiled.clone());
    }
    Ok(compiled)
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
        if out.len() > MAX_GROK_EXPANDED_LEN {
            return Err(QuorixError::IllegalArgument {
                reason: "grok pattern expands to too large an expression".to_owned(),
            });
        }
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
        if out.len() > MAX_GROK_EXPANDED_LEN {
            return Err(QuorixError::IllegalArgument {
                reason: "grok pattern expands to too large an expression".to_owned(),
            });
        }
    }
    out.push_str(rest);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_exponential_definition_chain_is_refused() {
        let mut defs = BTreeMap::new();
        defs.insert("L0".to_owned(), "x".to_owned());
        for i in 1..=30 {
            defs.insert(format!("L{i}"), format!("%{{L{}}}%{{L{}}}", i - 1, i - 1));
        }
        let err = compile_grok("%{L30}", &defs).expect_err("must not expand");
        assert!(err.to_string().contains("too large"));
    }

    #[test]
    fn a_compiled_pattern_is_reused() {
        let defs = BTreeMap::new();
        let a = compile_grok("%{INT:n:int}", &defs).unwrap();
        let b = compile_grok("%{INT:n:int}", &defs).unwrap();
        assert!(std::sync::Arc::ptr_eq(&a, &b));
    }

    #[test]
    fn runaway_backtracking_fails_instead_of_hanging() {
        let mut defs = BTreeMap::new();
        let input = format!("{}b", "a".repeat(64));
        // Without look-around the expression runs on the linear engine and just does not match.
        defs.insert("EVIL".to_owned(), "(a+)+$".to_owned());
        let compiled = compile_grok("%{EVIL}", &defs).unwrap();
        assert!(matches!(compiled.regex.captures(&input), Ok(None)));
        // Look-around needs backtracking, which the limit has to stop.
        defs.insert("EVIL".to_owned(), "((?=a)a+)+$".to_owned());
        let compiled = compile_grok("%{EVIL}", &defs).unwrap();
        assert!(matches!(
            compiled.regex.captures(&input),
            Err(fancy_regex::Error::RuntimeError(
                fancy_regex::RuntimeError::BacktrackLimitExceeded
            ))
        ));
    }
}
