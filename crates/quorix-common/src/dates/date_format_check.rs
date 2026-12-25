//! Checks the text of a date `format` the way OpenSearch does when it builds the formatter: named
//! formats, `||` alternatives, an optional leading `8`, and the letters and counts of a Java
//! date pattern.

/// Snake case names of the formats OpenSearch knows. All except the ones in [`NO_CAMEL_CASE`] are
/// also accepted in camel case.
const NAMES: &[&str] = &[
    "iso8601",
    "rfc3339_lenient",
    "basic_date",
    "basic_date_time",
    "basic_date_time_no_millis",
    "basic_ordinal_date",
    "basic_ordinal_date_time",
    "basic_ordinal_date_time_no_millis",
    "basic_time",
    "basic_time_no_millis",
    "basic_t_time",
    "basic_t_time_no_millis",
    "basic_week_date",
    "basic_week_date_time",
    "basic_week_date_time_no_millis",
    "date",
    "date_hour",
    "date_hour_minute",
    "date_hour_minute_second",
    "date_hour_minute_second_fraction",
    "date_hour_minute_second_millis",
    "date_optional_time",
    "date_time",
    "date_time_no_millis",
    "hour",
    "hour_minute",
    "hour_minute_second",
    "hour_minute_second_fraction",
    "hour_minute_second_millis",
    "ordinal_date",
    "ordinal_date_time",
    "ordinal_date_time_no_millis",
    "time",
    "time_no_millis",
    "t_time",
    "t_time_no_millis",
    "week_date",
    "week_date_time",
    "week_date_time_no_millis",
    "week_year",
    "weekyear",
    "weekyear_week",
    "weekyear_week_day",
    "year",
    "year_month",
    "year_month_day",
    "epoch_second",
    "epoch_millis",
    "epoch_micros",
    "strict_basic_week_date",
    "strict_basic_week_date_time",
    "strict_basic_week_date_time_no_millis",
    "strict_date",
    "strict_date_hour",
    "strict_date_hour_minute",
    "strict_date_hour_minute_second",
    "strict_date_hour_minute_second_fraction",
    "strict_date_hour_minute_second_millis",
    "strict_date_optional_time",
    "strict_date_optional_time_nanos",
    "strict_date_time",
    "strict_date_time_no_millis",
    "strict_hour",
    "strict_hour_minute",
    "strict_hour_minute_second",
    "strict_hour_minute_second_fraction",
    "strict_hour_minute_second_millis",
    "strict_ordinal_date",
    "strict_ordinal_date_time",
    "strict_ordinal_date_time_no_millis",
    "strict_time",
    "strict_time_no_millis",
    "strict_t_time",
    "strict_t_time_no_millis",
    "strict_week_date",
    "strict_week_date_time",
    "strict_week_date_time_no_millis",
    "strict_weekyear",
    "strict_weekyear_week",
    "strict_weekyear_week_day",
    "strict_year",
    "strict_year_month",
    "strict_year_month_day",
];

/// Names without a camel case form.
const NO_CAMEL_CASE: &[&str] = &[
    "iso8601",
    "rfc3339_lenient",
    "week_year",
    "epoch_second",
    "epoch_millis",
    "epoch_micros",
];

fn is_named_format(text: &str) -> bool {
    if NAMES.contains(&text) {
        return true;
    }
    if text.contains('_') || !text.starts_with(|c: char| c.is_ascii_lowercase()) {
        return false;
    }
    NAMES
        .iter()
        .filter(|name| name.contains('_') && !NO_CAMEL_CASE.contains(name))
        .any(|name| camel_case(name) == text)
}

fn camel_case(snake: &str) -> String {
    let mut out = String::with_capacity(snake.len());
    for (i, word) in snake.split('_').enumerate() {
        if i == 0 {
            out.push_str(word);
        } else {
            let mut chars = word.chars();
            if let Some(first) = chars.next() {
                out.push(first.to_ascii_uppercase());
                out.push_str(chars.as_str());
            }
        }
    }
    out
}

/// Camel case names of the formats, with the snake case name each one stands for.
fn camel_names() -> &'static std::collections::HashMap<String, &'static str> {
    static MAP: std::sync::OnceLock<std::collections::HashMap<String, &'static str>> =
        std::sync::OnceLock::new();
    MAP.get_or_init(|| {
        NAMES
            .iter()
            .filter(|name| name.contains('_') && !NO_CAMEL_CASE.contains(name))
            .map(|name| (camel_case(name), *name))
            .collect()
    })
}

/// The format the way OpenSearch reads it: without the leading `8` of the old java.time marker and
/// with the camel case names of named formats written in snake case.
#[must_use]
pub fn canonical_date_format(format: &str) -> std::borrow::Cow<'_, str> {
    let stripped = format.strip_prefix('8').unwrap_or(format);
    let needs_names = stripped.split("||").any(|alternative| {
        let alternative = alternative.trim();
        alternative.starts_with(|c: char| c.is_ascii_lowercase())
            && alternative.bytes().any(|b| b.is_ascii_uppercase())
            && camel_names().contains_key(alternative)
    });
    if !needs_names {
        return std::borrow::Cow::Borrowed(stripped);
    }
    let renamed: Vec<&str> = stripped
        .split("||")
        .map(|alternative| {
            let trimmed = alternative.trim();
            camel_names().get(trimmed).copied().unwrap_or(trimmed)
        })
        .collect();
    std::borrow::Cow::Owned(renamed.join("||"))
}

/// `Ok` when OpenSearch builds a formatter for `format`, else the reason it gives.
///
/// # Errors
/// The reason text of the first alternative that is no known name and no valid pattern.
pub fn validate_date_format(format: &str) -> Result<(), String> {
    let format = format.strip_prefix('8').unwrap_or(format);
    if format.is_empty() {
        return Err("No date pattern provided".to_owned());
    }
    for alternative in format.split("||") {
        if alternative.is_empty() {
            return Err(format!(
                "Cannot have empty element in multi date format pattern: {format}"
            ));
        }
        let alternative = alternative.trim();
        if alternative.is_empty() {
            return Err("No date pattern provided".to_owned());
        }
        if is_named_format(alternative) {
            continue;
        }
        check_pattern(alternative)
            .map_err(|reason| format!("Invalid format: [{alternative}]: {reason}"))?;
    }
    Ok(())
}

/// The chain of causes OpenSearch reports for a refused format, outermost first and without the
/// `reason` itself: the text after `Invalid format: [..]: ` is the innermost cause.
#[must_use]
pub fn inner_cause(reason: &str) -> Option<&str> {
    let rest = reason.strip_prefix("Invalid format: [")?;
    rest.split_once("]: ").map(|(_, cause)| cause)
}

/// The letter and count rules of `DateTimeFormatterBuilder.appendPattern`.
fn check_pattern(pattern: &str) -> Result<(), String> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut pos = 0;
    let mut open_sections = 0_usize;
    while pos < chars.len() {
        let mut cur = chars[pos];
        if cur.is_ascii_alphabetic() {
            let start = pos;
            pos += 1;
            while pos < chars.len() && chars[pos] == cur {
                pos += 1;
            }
            let mut count = pos - start;
            if cur == 'p' {
                let next = chars.get(pos).copied();
                match next {
                    Some(letter) if letter.is_ascii_alphabetic() => {
                        cur = letter;
                        let start = pos;
                        pos += 1;
                        while pos < chars.len() && chars[pos] == cur {
                            pos += 1;
                        }
                        count = pos - start;
                    }
                    _ => {
                        return Err(format!(
                            "Pad letter 'p' must be followed by valid pad pattern: {pattern}"
                        ));
                    }
                }
            }
            check_letter(cur, count)?;
        } else if cur == '\'' {
            pos += 1;
            let mut closed = false;
            while pos < chars.len() {
                if chars[pos] == '\'' {
                    if chars.get(pos + 1) == Some(&'\'') {
                        pos += 2;
                        continue;
                    }
                    closed = true;
                    pos += 1;
                    break;
                }
                pos += 1;
            }
            if !closed {
                return Err(format!(
                    "Pattern ends with an incomplete string literal: {pattern}"
                ));
            }
        } else if cur == '[' {
            open_sections += 1;
            pos += 1;
        } else if cur == ']' {
            if open_sections == 0 {
                return Err("Pattern invalid as it contains ] without previous [".to_owned());
            }
            open_sections -= 1;
            pos += 1;
        } else if matches!(cur, '{' | '}' | '#') {
            return Err(format!("Pattern includes reserved character: '{cur}'"));
        } else {
            pos += 1;
        }
    }
    Ok(())
}

fn check_letter(letter: char, count: usize) -> Result<(), String> {
    let too_many = || Err(format!("Too many pattern letters: {letter}"));
    match letter {
        'a' | 'F' | 'W' if count > 1 => too_many(),
        'd' | 'h' | 'k' | 'm' | 's' | 'H' | 'K' | 'w' if count > 2 => too_many(),
        'D' if count > 3 => too_many(),
        'e' | 'q' | 'Q' | 'L' | 'M' | 'E' | 'G' | 'x' | 'X' | 'Z' if count > 5 => too_many(),
        'z' if count > 4 => too_many(),
        'c' if count == 2 => Err("Invalid pattern \"cc\"".to_owned()),
        'c' if count > 5 => too_many(),
        'v' if !matches!(count, 1 | 4) => Err("Wrong number of pattern letters: v".to_owned()),
        'B' if !matches!(count, 1 | 4 | 5) => Err("Wrong number of pattern letters: B".to_owned()),
        'O' if !matches!(count, 1 | 4) => Err("Pattern letter count must be 1 or 4: O".to_owned()),
        'V' if count != 2 => Err("Pattern letter count must be 2: V".to_owned()),
        'S' if count > 9 => Err(format!(
            "Minimum width must be from 0 to 9 inclusive but was {count}"
        )),
        'a' | 'F' | 'W' | 'd' | 'h' | 'k' | 'm' | 's' | 'H' | 'K' | 'w' | 'D' | 'e' | 'q' | 'Q'
        | 'L' | 'M' | 'E' | 'G' | 'x' | 'X' | 'Z' | 'z' | 'c' | 'v' | 'B' | 'O' | 'V' | 'S'
        | 'g' | 'n' | 'u' | 'y' | 'A' | 'N' | 'Y' => Ok(()),
        _ => Err(format!("Unknown pattern letter: {letter}")),
    }
}

#[cfg(test)]
mod tests {
    use super::validate_date_format as check;

    #[test]
    fn names_and_patterns() {
        for ok in [
            "basic_date",
            "strict_date_optional_time||epoch_millis",
            "dateOptionalTime",
            "yyyy-MM-dd'T'HH:mm",
            "8yyyy",
            "[yyyy]",
            "pyy",
            "yyyy-QQ-zz",
        ] {
            assert_eq!(check(ok), Ok(()), "{ok}");
        }
        assert_eq!(
            check("strict_basic_date").unwrap_err(),
            "Invalid format: [strict_basic_date]: Unknown pattern letter: t"
        );
        assert_eq!(check("").unwrap_err(), "No date pattern provided");
        assert_eq!(
            check("yyyy||").unwrap_err(),
            "Cannot have empty element in multi date format pattern: yyyy||"
        );
        assert_eq!(
            check("yyyy-MM-dd'T").unwrap_err(),
            "Invalid format: [yyyy-MM-dd'T]: Pattern ends with an incomplete string literal: yyyy-MM-dd'T"
        );
        assert_eq!(
            check("yyyy-MM-dd HH:mm:ss.SSSSSSSSSS").unwrap_err(),
            "Invalid format: [yyyy-MM-dd HH:mm:ss.SSSSSSSSSS]: Minimum width must be from 0 to 9 inclusive but was 10"
        );
        assert_eq!(
            check("yy]").unwrap_err(),
            "Invalid format: [yy]]: Pattern invalid as it contains ] without previous ["
        );
        assert_eq!(
            check("ddd").unwrap_err(),
            "Invalid format: [ddd]: Too many pattern letters: d"
        );
    }
}
