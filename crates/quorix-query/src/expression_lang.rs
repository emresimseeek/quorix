//! The `expression` script language: a JavaScript-like arithmetic language over numeric doc
//! values, `_score`, `_value` and `params`. A script is translated to an equivalent Painless
//! script that returns a `double`, so it runs in every context Painless runs in.

use quorix_common::{QuorixError, QuorixResult};

/// Name of the language in a `script` object.
pub const EXPRESSION_LANG: &str = "expression";

/// Longest expression source that is translated.
const MAX_SOURCE_BYTES: usize = 16 * 1024;

/// Functions of the language and the Painless call each one becomes.
fn function_target(name: &str) -> Option<&'static str> {
    Some(match name {
        "abs" => "Math.abs",
        "acos" => "Math.acos",
        "asin" => "Math.asin",
        "atan" => "Math.atan",
        "atan2" => "Math.atan2",
        "ceil" => "Math.ceil",
        "cos" => "Math.cos",
        "cosh" => "Math.cosh",
        "deg2rad" => "Math.toRadians",
        "exp" => "Math.exp",
        "floor" => "Math.floor",
        "hypot" => "Math.hypot",
        "ln" => "Math.log",
        "log10" => "Math.log10",
        "max" => "Math.max",
        "min" => "Math.min",
        "pow" => "Math.pow",
        "rad2deg" => "Math.toDegrees",
        "sin" => "Math.sin",
        "sinh" => "Math.sinh",
        "sqrt" => "Math.sqrt",
        "tan" => "Math.tan",
        "tanh" => "Math.tanh",
        _ => return None,
    })
}

fn invalid(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

/// Translates an expression to Painless source.
pub fn to_painless(source: &str) -> QuorixResult<String> {
    if source.len() > MAX_SOURCE_BYTES {
        return Err(invalid("expression source is too long"));
    }
    let chars: Vec<char> = source.chars().collect();
    let mut out = String::with_capacity(source.len() + 64);
    out.push_str("return (double)(");
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '\'' || c == '"' {
            // String literals only occur in `doc['field']` and `params['name']`.
            let start = i;
            i += 1;
            while i < chars.len() && chars[i] != c {
                i += 1;
            }
            i = (i + 1).min(chars.len());
            out.extend(&chars[start..i]);
            continue;
        }
        if c.is_ascii_digit() {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '.') {
                i += 1;
            }
            // Integer literals divide as doubles in this language.
            let literal: String = chars[start..i].iter().collect();
            let is_plain_int = literal.bytes().all(|b| b.is_ascii_digit());
            out.push_str(&literal);
            if is_plain_int {
                out.push_str(".0");
            }
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            let mut next = i;
            while next < chars.len() && chars[next].is_whitespace() {
                next += 1;
            }
            let call = chars.get(next) == Some(&'(');
            if ident == "doc" && chars.get(next) == Some(&'[') {
                let (access, end) = doc_access(&chars, next)?;
                out.push_str(&access);
                i = end;
            } else if call {
                match function_target(&ident) {
                    Some(target) => out.push_str(target),
                    None => {
                        return Err(invalid(format!(
                            "Invalid expression '{source}': unknown function '{ident}'"
                        )));
                    }
                }
            } else {
                out.push_str(&ident);
            }
            continue;
        }
        out.push(c);
        i += 1;
    }
    out.push_str(");");
    Ok(out)
}

/// Translates `doc['field']` with its optional member (`.value`, `.empty`, `.length`) that starts
/// at `open` (the `[`). Returns the Painless text and the index after the access.
fn doc_access(chars: &[char], open: usize) -> QuorixResult<(String, usize)> {
    let mut i = open + 1;
    let quote = *chars
        .get(i)
        .filter(|c| **c == '\'' || **c == '"')
        .ok_or_else(|| invalid("doc[] needs a field name in quotes"))?;
    i += 1;
    let start = i;
    while i < chars.len() && chars[i] != quote {
        i += 1;
    }
    let field: String = chars[start..i.min(chars.len())].iter().collect();
    i += 1;
    if chars.get(i) != Some(&']') {
        return Err(invalid("doc[] is not closed"));
    }
    i += 1;
    let rest: String = chars[i..].iter().take(12).collect();
    let field = field.replace('\\', "\\\\").replace('"', "\\\"");
    let doc = format!("doc[\"{field}\"]");
    let take = |member: &str| rest.starts_with(member);
    if take(".value") {
        Ok((
            format!("({doc}.size() == 0 ? 0.0 : (double) {doc}.value)"),
            i + ".value".len(),
        ))
    } else if take(".empty") {
        Ok((
            format!("({doc}.size() == 0 ? 1.0 : 0.0)"),
            i + ".empty".len(),
        ))
    } else if take(".length") {
        Ok((format!("(double) {doc}.size()"), i + ".length".len()))
    } else {
        Ok((doc, i))
    }
}

#[cfg(test)]
mod tests {
    use super::to_painless;

    #[test]
    fn doc_value_and_literals_become_double_painless() {
        let src = to_painless("doc['age'].value + 19").expect("translates");
        assert_eq!(
            src,
            "return (double)((doc[\"age\"].size() == 0 ? 0.0 : (double) doc[\"age\"].value) + 19.0);"
        );
    }

    #[test]
    fn functions_map_to_math_calls() {
        assert_eq!(
            to_painless("sqrt(_score) * 2").expect("translates"),
            "return (double)(Math.sqrt(_score) * 2.0);"
        );
        assert!(to_painless("nope(1)").is_err());
    }
}
