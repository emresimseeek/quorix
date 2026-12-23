//! Date math in index names: `<logs-{now/d{yyyy.MM.dd|+01:00}}>` is resolved to the concrete
//! name before a request reads or writes an index.

#![deny(unsafe_code)]

use quorix_common::{QuorixError, QuorixResult};

use crate::server::MatchedRoute;

/// Path parameters that hold index names.
const INDEX_PARAMS: [&str; 3] = ["index", "target", "alias"];

fn parse_error(reason: String) -> QuorixError {
    QuorixError::Typed {
        status: 400,
        error_type: "parse_exception".to_owned(),
        reason,
        caused_by: None,
    }
}

/// Resolves the date math names of the index parameters of a matched route.
pub(crate) fn resolve_route(matched: &mut MatchedRoute) -> QuorixResult<()> {
    for param in &mut matched.params {
        if INDEX_PARAMS.contains(&param.name) && param.value.contains('<') {
            param.value = resolve_list(&param.value, now_millis())?;
        }
    }
    Ok(())
}

/// Resolves a single name or list read from a request body; a text without `<` stays as it is.
pub(crate) fn resolve_text(text: &str) -> QuorixResult<String> {
    if text.contains('<') {
        resolve_list(text, now_millis())
    } else {
        Ok(text.to_owned())
    }
}

/// Resolves the names of a JSON string or array of strings in place.
pub(crate) fn resolve_json_names(value: &mut serde_json::Value) -> QuorixResult<()> {
    match value {
        serde_json::Value::String(text) => *text = resolve_text(text)?,
        serde_json::Value::Array(items) => {
            for item in items {
                resolve_json_names(item)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn now_millis() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

/// Resolves every name of a comma separated list; an exclusion (`-<name>`) keeps its sign.
pub(crate) fn resolve_list(list: &str, now_ms: i64) -> QuorixResult<String> {
    let mut out = Vec::new();
    for name in list.split(',') {
        let (sign, expr) = match name.strip_prefix('-') {
            Some(rest) if rest.starts_with('<') => ("-", rest),
            _ => ("", name),
        };
        out.push(format!("{sign}{}", resolve_expression(expr, now_ms)?));
    }
    Ok(out.join(","))
}

/// Resolves one name; a name that is not written as `<...>` stays as it is.
pub(crate) fn resolve_expression(expression: &str, now_ms: i64) -> QuorixResult<String> {
    if !expression.starts_with('<') || !expression.ends_with('>') || expression.len() < 2 {
        return Ok(expression.to_owned());
    }
    let text: Vec<char> = expression.chars().collect();
    let body = &text[1..text.len() - 1];
    let shown: String = body.iter().collect();
    let mut escape = false;
    let mut in_format = false;
    let mut in_placeholder = false;
    let mut before = String::new();
    let mut placeholder = String::new();
    for (i, &c) in body.iter().enumerate() {
        let escaped = escape;
        escape = false;
        if c == '\\' {
            if escaped {
                before.push(c);
            } else {
                escape = true;
            }
            continue;
        }
        if in_placeholder {
            match c {
                '{' if in_format && escaped => placeholder.push(c),
                '{' if !in_format => {
                    in_format = true;
                    placeholder.push(c);
                }
                '{' => {
                    return Err(parse_error(format!(
                        "invalid dynamic name expression [{shown}]. invalid character in placeholder at position [{i}]"
                    )));
                }
                '}' if in_format && escaped => placeholder.push(c),
                '}' if in_format => {
                    in_format = false;
                    placeholder.push(c);
                }
                '}' => {
                    before.push_str(&evaluate_placeholder(&placeholder, now_ms)?);
                    placeholder.clear();
                    in_placeholder = false;
                }
                _ => placeholder.push(c),
            }
        } else {
            match c {
                '{' if escaped => before.push(c),
                '{' => in_placeholder = true,
                '}' if !escaped => {
                    return Err(parse_error(format!(
                        "invalid dynamic name expression [{shown}]. invalid character at position [{i}]. `{{` and `}}` are reserved characters and should be escaped when used as part of the index name using `\\` (e.g. `\\{{text\\}}`)"
                    )));
                }
                _ => before.push(c),
            }
        }
    }
    if in_placeholder {
        return Err(parse_error(format!(
            "invalid dynamic name expression [{shown}]. date math placeholder is open ended"
        )));
    }
    if before.is_empty() {
        return Err(parse_error("nothing captured".to_owned()));
    }
    Ok(before)
}

fn evaluate_placeholder(placeholder: &str, now_ms: i64) -> QuorixResult<String> {
    const DEFAULT_FORMAT: &str = "uuuu.MM.dd";
    let (math, format, zone) = match placeholder.find('{') {
        None => (placeholder, DEFAULT_FORMAT, None),
        Some(open) => {
            if !placeholder.ends_with('}') {
                return Err(parse_error(format!(
                    "invalid dynamic name expression [{placeholder}]. missing closing `}}` for date math format"
                )));
            }
            if open == placeholder.len() - 2 {
                return Err(parse_error(format!(
                    "invalid dynamic name expression [{placeholder}]. missing date format"
                )));
            }
            let inner = &placeholder[open + 1..placeholder.len() - 1];
            match inner.split_once('|') {
                Some((format, zone)) => (&placeholder[..open], format, Some(zone)),
                None => (&placeholder[..open], inner, None),
            }
        }
    };
    let tz = quorix_agg::resolve_time_zone(zone)?;
    let instant = quorix_agg::parse_date_math_ms(math, &tz, now_ms)?;
    quorix_index::format_epoch_millis_in_zone(instant, &tz, format).ok_or_else(|| {
        QuorixError::IllegalArgument {
            reason: format!("Invalid format: [{format}]"),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // 2024-03-15T10:20:30Z
    const NOW: i64 = 1_710_498_030_000;

    #[test]
    fn default_format_rounds_with_math() {
        assert_eq!(
            resolve_expression("<logstash-{now/M}>", NOW).unwrap(),
            "logstash-2024.03.01"
        );
        assert_eq!(
            resolve_expression("<logs-{now-1d/d}>", NOW).unwrap(),
            "logs-2024.03.14"
        );
    }

    #[test]
    fn custom_format_and_zone() {
        assert_eq!(
            resolve_expression("<i-{now/d{yyyy-MM|+14:00}}>", NOW).unwrap(),
            "i-2024-03"
        );
    }

    #[test]
    fn escapes_and_plain_names() {
        assert_eq!(
            resolve_expression("<a\\{b\\}-{now/y}>", NOW).unwrap(),
            "a{b}-2024.01.01"
        );
        assert_eq!(resolve_expression("plain", NOW).unwrap(), "plain");
        assert!(resolve_expression("<a-{now/d>", NOW).is_err());
        assert!(resolve_expression("<a}>", NOW).is_err());
    }

    #[test]
    fn json_names_resolve_in_place() {
        let mut value = serde_json::json!(["plain", "<a-{now/y}>"]);
        resolve_json_names(&mut value).unwrap();
        assert_eq!(value[0], "plain");
        assert!(value[1].as_str().unwrap().starts_with("a-"));
        assert!(!value[1].as_str().unwrap().contains('<'));
    }

    #[test]
    fn lists_keep_exclusions() {
        assert_eq!(
            resolve_list("a,-<b-{now/y}>", NOW).unwrap(),
            "a,-b-2024.01.01"
        );
    }
}
