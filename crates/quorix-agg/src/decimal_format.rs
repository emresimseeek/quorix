//! Number formatting for the numeric `format` pattern of aggregations
//! (`#,##0.00`, `0.0%`, `'$'#.##` ...), following `java.text.DecimalFormat`
//! with half-even rounding.

struct Pattern {
    prefix: String,
    suffix: String,
    min_int: usize,
    min_frac: usize,
    max_frac: usize,
    group: usize,
    scale: f64,
}

fn parse(pattern: &str) -> Pattern {
    // Only the positive sub-pattern is used; a negative one differs by sign text only.
    let positive = split_unquoted(pattern);
    let mut prefix = String::new();
    let mut suffix = String::new();
    let (mut min_int, mut min_frac, mut max_frac) = (0usize, 0usize, 0usize);
    let (mut group, mut since_group) = (0usize, None::<usize>);
    let mut scale = 1.0;
    let mut in_number = false;
    let mut after_number = false;
    let mut in_frac = false;
    let mut quoted = false;
    let mut chars = positive.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\'' {
            if chars.peek() == Some(&'\'') {
                chars.next();
                push_lit(&mut prefix, &mut suffix, after_number, '\'');
            } else {
                quoted = !quoted;
            }
            continue;
        }
        if quoted {
            push_lit(&mut prefix, &mut suffix, after_number, c);
            continue;
        }
        match c {
            '#' | '0' | ',' | '.' if !after_number => {
                in_number = true;
                match c {
                    '.' => {
                        in_frac = true;
                        if let Some(n) = since_group.take() {
                            group = n;
                        }
                    }
                    ',' if !in_frac => since_group = Some(0),
                    '0' | '#' => {
                        if in_frac {
                            max_frac += 1;
                            if c == '0' {
                                min_frac += 1;
                            }
                        } else {
                            if c == '0' {
                                min_int += 1;
                            }
                            if let Some(n) = since_group.as_mut() {
                                *n += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
            '%' => {
                scale = 100.0;
                push_lit(&mut prefix, &mut suffix, after_number || in_number, c);
                after_number = in_number;
            }
            '\u{2030}' => {
                scale = 1000.0;
                push_lit(&mut prefix, &mut suffix, after_number || in_number, c);
                after_number = in_number;
            }
            _ => {
                if in_number {
                    after_number = true;
                }
                push_lit(&mut prefix, &mut suffix, after_number, c);
            }
        }
    }
    if let Some(n) = since_group {
        group = n;
    }
    Pattern {
        prefix,
        suffix,
        min_int,
        min_frac,
        max_frac,
        group,
        scale,
    }
}

fn push_lit(prefix: &mut String, suffix: &mut String, after: bool, c: char) {
    if after {
        suffix.push(c);
    } else {
        prefix.push(c);
    }
}

fn split_unquoted(pattern: &str) -> &str {
    let mut quoted = false;
    for (i, c) in pattern.char_indices() {
        match c {
            '\'' => quoted = !quoted,
            ';' if !quoted => return &pattern[..i],
            _ => {}
        }
    }
    pattern
}

/// Formats `value` with a decimal pattern; non-finite values give `None`.
#[must_use]
pub fn format_decimal(value: f64, pattern: &str) -> Option<String> {
    if !value.is_finite() {
        return None;
    }
    let p = parse(pattern);
    let scaled = value * p.scale;
    let negative = scaled.is_sign_negative() && scaled != 0.0;
    let text = format!("{:.*}", p.max_frac, scaled.abs());
    let (int_part, frac_part) = match text.split_once('.') {
        Some((i, f)) => (i.to_owned(), f.to_owned()),
        None => (text, String::new()),
    };
    let mut frac = frac_part;
    while frac.len() > p.min_frac && frac.ends_with('0') {
        frac.pop();
    }
    let mut int = int_part.trim_start_matches('0').to_owned();
    while int.len() < p.min_int {
        int.insert(0, '0');
    }
    if int.is_empty() && frac.is_empty() {
        int.push('0');
    }
    if p.group > 0 && int.len() > p.group {
        let mut grouped = String::new();
        let first = int.len() % p.group;
        for (i, ch) in int.chars().enumerate() {
            if i > 0 && (i + p.group - first).is_multiple_of(p.group) {
                grouped.push(',');
            }
            grouped.push(ch);
        }
        int = grouped;
    }
    let mut out = String::new();
    if negative {
        out.push('-');
    }
    out.push_str(&p.prefix);
    out.push_str(&int);
    if !frac.is_empty() {
        out.push('.');
        out.push_str(&frac);
    }
    out.push_str(&p.suffix);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::format_decimal;

    #[test]
    fn patterns() {
        assert_eq!(format_decimal(4.7, "#,##0.00").as_deref(), Some("4.70"));
        assert_eq!(
            format_decimal(1234567.891, "#,##0.0").as_deref(),
            Some("1,234,567.9")
        );
        assert_eq!(format_decimal(0.5, "#.00").as_deref(), Some(".50"));
        assert_eq!(format_decimal(3.0, "000").as_deref(), Some("003"));
        assert_eq!(format_decimal(0.256, "0.0%").as_deref(), Some("25.6%"));
        assert_eq!(format_decimal(2.5, "0").as_deref(), Some("2"));
        assert_eq!(format_decimal(-1.5, "'$'#.##").as_deref(), Some("-$1.5"));
        assert_eq!(format_decimal(0.0, "#").as_deref(), Some("0"));
    }
}
