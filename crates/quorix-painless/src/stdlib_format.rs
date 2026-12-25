//! `String.format` of Java, for both execution tiers.

use num_bigint::BigInt;
use quorix_common::dates::{PatternValue, print_date_pattern};

use crate::runtime_error::ScriptError;
use crate::stdlib_big::{BigDecimal, MathContext, RoundingMode};

/// Greatest width and precision; a script must not ask for a text without end.
const MAX_WIDTH: usize = 100_000;

/// Value of an argument.
pub(crate) enum FormatValue {
    Null,
    Bool(bool),
    /// Whole number and its size in bits.
    Int(i64, u32),
    Real(f64),
    Big(BigInt),
    Decimal(BigDecimal),
    /// Date with its epoch milliseconds, when it has some.
    Date(Box<PatternValue>, Option<i64>),
    Other,
}

/// Argument of `String.format`.
pub(crate) struct FormatArg {
    pub value: FormatValue,
    /// `toString()` of the value.
    pub text: String,
    /// `hashCode()` of the value.
    pub hash: i32,
    /// Java class of the value, for messages.
    pub class: String,
}

struct Spec {
    left: bool,
    alternate: bool,
    plus: bool,
    space: bool,
    zero: bool,
    group: bool,
    parentheses: bool,
    width: usize,
    precision: Option<usize>,
    conversion: char,
}

fn failure(kind: &'static str, message: String) -> ScriptError {
    ScriptError::Java { kind, message }
}

fn number(chars: &[char], at: &mut usize) -> Option<usize> {
    let start = *at;
    while chars.get(*at).is_some_and(char::is_ascii_digit) {
        *at += 1;
    }
    (*at > start).then(|| {
        chars[start..*at].iter().fold(0_usize, |value, ch| {
            value
                .saturating_mul(10)
                .saturating_add(*ch as usize - '0' as usize)
        })
    })
}

/// Text of `template` with the arguments in place of its format specifiers.
pub(crate) fn format_text(template: &str, args: &[FormatArg]) -> Result<String, ScriptError> {
    let chars: Vec<char> = template.chars().collect();
    let mut out = String::with_capacity(template.len());
    let mut at = 0;
    let mut ordinary = 0;
    let mut last = None;
    while at < chars.len() {
        if chars[at] != '%' {
            out.push(chars[at]);
            at += 1;
            continue;
        }
        let start = at;
        at += 1;
        let mut index = None;
        let mut look = at;
        if let Some(position) = number(&chars, &mut look)
            && chars.get(look) == Some(&'$')
            && chars[at] != '0'
        {
            index = Some(position);
            at = look + 1;
        }
        let mut spec = Spec {
            left: false,
            alternate: false,
            plus: false,
            space: false,
            zero: false,
            group: false,
            parentheses: false,
            width: 0,
            precision: None,
            conversion: ' ',
        };
        let mut previous = false;
        loop {
            match chars.get(at) {
                Some('-') => spec.left = true,
                Some('#') => spec.alternate = true,
                Some('+') => spec.plus = true,
                Some(' ') => spec.space = true,
                Some('0') => spec.zero = true,
                Some(',') => spec.group = true,
                Some('(') => spec.parentheses = true,
                Some('<') => previous = true,
                _ => break,
            }
            at += 1;
        }
        spec.width = number(&chars, &mut at).unwrap_or(0);
        if chars.get(at) == Some(&'.') {
            at += 1;
            spec.precision = number(&chars, &mut at);
        }
        let mut upper = false;
        let mut date = None;
        let Some(&conversion) = chars.get(at) else {
            return Err(failure(
                "unknown_format_conversion_exception",
                "Conversion = '%'".to_owned(),
            ));
        };
        at += 1;
        spec.conversion = conversion;
        let shown: String = chars[start..at].iter().collect();
        if spec.width > MAX_WIDTH || spec.precision.is_some_and(|size| size > MAX_WIDTH) {
            return Err(failure("illegal_format_width_exception", shown));
        }
        match conversion {
            'n' => {
                out.push('\n');
                continue;
            }
            '%' => {
                pad(&mut out, "%", &spec);
                continue;
            }
            't' | 'T' => {
                upper = conversion == 'T';
                date = chars.get(at).copied();
                at += 1;
            }
            'S' | 'B' | 'H' | 'C' | 'X' | 'E' | 'G' => {
                upper = true;
                spec.conversion = conversion.to_ascii_lowercase();
            }
            's' | 'b' | 'h' | 'c' | 'd' | 'o' | 'x' | 'e' | 'f' | 'g' => {}
            _ => {
                return Err(failure(
                    "unknown_format_conversion_exception",
                    format!("Conversion = '{conversion}'"),
                ));
            }
        }
        let position = if previous {
            last
        } else if let Some(index) = index {
            index.checked_sub(1)
        } else {
            ordinary += 1;
            Some(ordinary - 1)
        };
        let arg = position
            .and_then(|position| args.get(position))
            .ok_or_else(|| {
                failure(
                    "missing_format_argument_exception",
                    format!("Format specifier '{shown}'"),
                )
            })?;
        last = position;
        if spec.left && spec.width == 0 {
            return Err(failure("missing_format_width_exception", shown));
        }
        let text = match date {
            Some(letter) => date_part(arg, letter)?,
            None => convert(arg, &spec)?,
        };
        let text = if upper { text.to_uppercase() } else { text };
        pad(&mut out, &text, &spec);
    }
    Ok(out)
}

fn pad(out: &mut String, text: &str, spec: &Spec) {
    let missing = spec.width.saturating_sub(text.encode_utf16().count());
    if !spec.left {
        out.extend(std::iter::repeat_n(' ', missing));
    }
    out.push_str(text);
    if spec.left {
        out.extend(std::iter::repeat_n(' ', missing));
    }
}

fn wrong(arg: &FormatArg, conversion: char) -> ScriptError {
    failure(
        "illegal_format_conversion_exception",
        format!("{conversion} != {}", arg.class),
    )
}

fn cut(text: &str, spec: &Spec) -> String {
    match spec.precision {
        Some(most) => text.chars().take(most).collect(),
        None => text.to_owned(),
    }
}

fn convert(arg: &FormatArg, spec: &Spec) -> Result<String, ScriptError> {
    let null = matches!(arg.value, FormatValue::Null);
    match spec.conversion {
        's' => return Ok(cut(&arg.text, spec)),
        'b' => {
            let value = match arg.value {
                FormatValue::Bool(value) => value,
                _ => !null,
            };
            return Ok(cut(&value.to_string(), spec));
        }
        _ if null => return Ok(cut("null", spec)),
        'h' => return Ok(cut(&format!("{:x}", arg.hash), spec)),
        'c' => {
            if let FormatValue::Int(code, bits) = arg.value
                && bits <= 32
            {
                return u32::try_from(code)
                    .ok()
                    .and_then(char::from_u32)
                    .map(String::from)
                    .ok_or_else(|| {
                        failure(
                            "illegal_format_code_point_exception",
                            format!("Code point = 0x{:x}", code as i32),
                        )
                    });
            }
            return Err(wrong(arg, 'c'));
        }
        'd' | 'o' | 'x' => {
            if let Some(precision) = spec.precision {
                return Err(failure(
                    "illegal_format_precision_exception",
                    precision.to_string(),
                ));
            }
            let (negative, digits) = match (&arg.value, spec.conversion) {
                (FormatValue::Int(value, _), 'd') => (*value < 0, value.unsigned_abs().to_string()),
                // Numbers of Java are shown as they are in memory.
                (FormatValue::Int(value, bits), radix) => {
                    let value = if *bits < 64 {
                        *value as u64 & ((1 << bits) - 1)
                    } else {
                        *value as u64
                    };
                    let text = if radix == 'x' {
                        format!("{value:x}")
                    } else {
                        format!("{value:o}")
                    };
                    (false, text)
                }
                (FormatValue::Big(value), radix) => {
                    let base = match radix {
                        'd' => 10,
                        'x' => 16,
                        _ => 8,
                    };
                    (
                        value.sign() == num_bigint::Sign::Minus,
                        value.magnitude().to_str_radix(base),
                    )
                }
                _ => return Err(wrong(arg, spec.conversion)),
            };
            let digits = match (spec.alternate, spec.conversion) {
                (true, 'x') => format!("0x{digits}"),
                (true, 'o') => format!("0{digits}"),
                _ => digits,
            };
            return Ok(signed(negative, &digits, spec, spec.conversion == 'd'));
        }
        _ => {}
    }
    let (value, negative) = match &arg.value {
        FormatValue::Real(value) if value.is_nan() => return Ok("NaN".to_owned()),
        FormatValue::Real(value) if value.is_infinite() => {
            let plain = Spec {
                zero: false,
                group: false,
                ..*spec
            };
            return Ok(signed(*value < 0.0, "Infinity", &plain, false));
        }
        // The shortest digits that name the number are rounded, as in Java.
        FormatValue::Real(value) => (
            BigDecimal::parse(&format!("{:e}", value.abs()))?,
            value.is_sign_negative(),
        ),
        FormatValue::Decimal(value) if value.signum() < 0 => (value.negate(), true),
        FormatValue::Decimal(value) => (value.clone(), false),
        _ => return Err(wrong(arg, spec.conversion)),
    };
    let precision = spec.precision.unwrap_or(6);
    let digits = match spec.conversion {
        'f' => fixed(&value, precision)?,
        'e' => scientific(&value, precision)?,
        _ => {
            let precision = precision.max(1);
            let context = MathContext {
                precision: precision as u32,
                rounding: RoundingMode::HalfUp,
            };
            let rounded = value.round(context)?;
            let exponent = i64::from(rounded.precision()) - i64::from(rounded.scale()) - 1;
            if value.signum() == 0 {
                fixed(&value, precision - 1)?
            } else if exponent >= -4 && exponent < precision as i64 {
                fixed(&rounded, (precision as i64 - 1 - exponent) as usize)?
            } else {
                return Ok(signed(
                    negative,
                    &scientific(&value, precision - 1)?,
                    spec,
                    false,
                ));
            }
        }
    };
    let digits = if spec.alternate && !digits.contains('.') {
        format!("{digits}.")
    } else {
        digits
    };
    Ok(signed(negative, &digits, spec, spec.conversion != 'e'))
}

fn fixed(value: &BigDecimal, precision: usize) -> Result<String, ScriptError> {
    value
        .set_scale(precision as i32, RoundingMode::HalfUp)?
        .to_plain()
}

fn scientific(value: &BigDecimal, precision: usize) -> Result<String, ScriptError> {
    if value.signum() == 0 {
        return Ok(format!("{}e+00", fixed(value, precision)?));
    }
    let rounded = value.round(MathContext {
        precision: precision as u32 + 1,
        rounding: RoundingMode::HalfUp,
    })?;
    let exponent = i64::from(rounded.precision()) - i64::from(rounded.scale()) - 1;
    let mantissa = fixed(&rounded.move_point(-exponent)?, precision)?;
    let sign = if exponent < 0 { '-' } else { '+' };
    Ok(format!("{mantissa}e{sign}{:02}", exponent.unsigned_abs()))
}

/// Digits with the sign, the groups and the leading zeros that the flags ask for.
fn signed(negative: bool, digits: &str, spec: &Spec, groups: bool) -> String {
    let mut text = String::new();
    if spec.group && groups {
        let whole = digits.find('.').unwrap_or(digits.len());
        for (at, digit) in digits[..whole].chars().enumerate() {
            if at > 0 && (whole - at).is_multiple_of(3) {
                text.push(',');
            }
            text.push(digit);
        }
        text.push_str(&digits[whole..]);
    } else {
        text.push_str(digits);
    }
    let (before, after) = match (negative, spec.parentheses) {
        (true, true) => ("(", ")"),
        (true, false) => ("-", ""),
        _ if spec.plus => ("+", ""),
        _ if spec.space => (" ", ""),
        _ => ("", ""),
    };
    let zeros = if spec.zero {
        spec.width
            .saturating_sub(text.len() + before.len() + after.len())
    } else {
        0
    };
    // The zeros stand behind `0x`.
    if let Some(rest) = text.strip_prefix("0x").filter(|_| zeros > 0) {
        return format!("{before}0x{}{rest}{after}", "0".repeat(zeros));
    }
    format!("{before}{}{text}{after}", "0".repeat(zeros))
}

fn date_part(arg: &FormatArg, letter: char) -> Result<String, ScriptError> {
    let (fields, millis) = match &arg.value {
        FormatValue::Null => return Ok("null".to_owned()),
        FormatValue::Date(fields, millis) => (fields, *millis),
        _ => return Err(wrong(arg, letter)),
    };
    let pattern = match letter {
        'Y' => "yyyy",
        'y' => "yy",
        'm' => "MM",
        'd' => "dd",
        'e' => "d",
        'B' => "MMMM",
        'b' | 'h' => "MMM",
        'A' => "EEEE",
        'a' => "EEE",
        'j' => "DDD",
        'H' => "HH",
        'k' => "H",
        'I' => "hh",
        'l' => "h",
        'M' => "mm",
        'S' => "ss",
        'L' => "SSS",
        'N' => "SSSSSSSSS",
        'p' => {
            let text = print_date_pattern(fields, "a").map_err(unsupported)?;
            return Ok(text.to_lowercase());
        }
        'z' => "xx",
        'Z' => "z",
        'T' => "HH:mm:ss",
        'R' => "HH:mm",
        'r' => "hh:mm:ss a",
        'D' => "MM/dd/yy",
        'F' => "yyyy-MM-dd",
        'c' => "EEE MMM dd HH:mm:ss z yyyy",
        's' | 'Q' => {
            let millis = millis.ok_or_else(|| unsupported("InstantSeconds"))?;
            let shown = if letter == 's' {
                millis.div_euclid(1_000)
            } else {
                millis
            };
            return Ok(shown.to_string());
        }
        'C' => {
            let year = fields.year.ok_or_else(|| unsupported("Year"))?;
            return Ok(format!("{:02}", year / 100));
        }
        _ => {
            return Err(failure(
                "unknown_format_conversion_exception",
                format!("Conversion = 't{letter}'"),
            ));
        }
    };
    print_date_pattern(fields, pattern).map_err(unsupported)
}

fn unsupported(field: &'static str) -> ScriptError {
    failure(
        "unsupported_temporal_type_exception",
        format!("Unsupported field: {field}"),
    )
}
