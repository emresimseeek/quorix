//! `java.text`, `java.util.Date`, `Calendar` and `TimeZone` of extended scripts.

use num_bigint::BigInt;
use quorix_common::dates::{
    civil_from_days, days_from_civil, days_in_month, is_leap_year, print_date_pattern,
    read_date_pattern,
};

use super::ext::{Found, Native, illegal, java_error};
use super::temporal::{MONTH_NAMES, Temporal, WEEKDAYS, at_instant, at_zone};
use super::util::Locale;
use super::*;
use crate::stdlib_big::{BigDecimal, RoundingMode};
use crate::stdlib_format::{FormatArg, FormatValue};
use crate::stdlib_time::{Instant, ZoneId};

const DAY_MILLIS: i64 = 86_400_000;
/// Most digits before the point.
const MAX_INTEGER_DIGITS: usize = i32::MAX as usize;

/// `DecimalFormatSymbols`.
#[derive(Clone, PartialEq)]
pub(crate) struct Symbols {
    decimal: char,
    grouping: char,
    minus: char,
    percent: char,
    per_mill: char,
    zero: char,
    digit: char,
    separator: char,
    monetary: char,
    exponent: String,
    infinity: String,
    nan: String,
    currency: String,
    code: String,
}

impl Symbols {
    fn of(locale: Option<&Locale>) -> Self {
        let (language, country) = locale.map_or(("en", "US"), |locale| {
            (locale.language.as_str(), locale.country.as_str())
        });
        let (decimal, grouping) = match (language, country) {
            ("de", "CH") => ('.', '\u{2019}'),
            ("de", "AT") => (',', '\u{a0}'),
            ("de" | "es" | "it" | "nl" | "pt" | "tr" | "da" | "id" | "el", _) => (',', '.'),
            ("fr", _) => (',', '\u{202f}'),
            ("ru" | "pl" | "cs" | "sv" | "fi" | "nb" | "no" | "uk" | "hu" | "sk" | "bg", _) => {
                (',', '\u{a0}')
            }
            _ => ('.', ','),
        };
        let (currency, code) = match country {
            "US" => ("$", "USD"),
            "GB" => ("£", "GBP"),
            "JP" => (if language == "ja" { "\u{ffe5}" } else { "¥" }, "JPY"),
            "DE" | "FR" | "IT" | "ES" | "NL" | "AT" | "BE" | "FI" | "IE" | "PT" | "GR" => {
                ("€", "EUR")
            }
            "CA" => ("$", "CAD"),
            "CN" => ("¥", "CNY"),
            "KR" => ("₩", "KRW"),
            "TR" => ("₺", "TRY"),
            _ => ("¤", "XXX"),
        };
        Self {
            decimal,
            grouping,
            minus: '-',
            percent: '%',
            per_mill: '‰',
            zero: '0',
            digit: '#',
            separator: ';',
            monetary: decimal,
            exponent: "E".to_owned(),
            infinity: "∞".to_owned(),
            nan: "NaN".to_owned(),
            currency: currency.to_owned(),
            code: code.to_owned(),
        }
    }

    fn digits(&self, text: &str) -> String {
        if self.zero == '0' {
            return text.to_owned();
        }
        text.chars()
            .map(|ch| match ch.to_digit(10) {
                Some(digit) => char::from_u32(self.zero as u32 + digit).unwrap_or(ch),
                None => ch,
            })
            .collect()
    }
}

/// `DecimalFormat`.
#[derive(Clone)]
pub(crate) struct NumberFormat {
    symbols: Symbols,
    prefix: String,
    suffix: String,
    /// Prefix and suffix of negative numbers, when the pattern names them.
    negative: Option<(String, String)>,
    multiplier: i32,
    grouping: usize,
    grouping_used: bool,
    integer: (usize, usize),
    fraction: (usize, usize),
    /// Least digits of the exponent, for scientific patterns.
    exponent: Option<usize>,
    always_point: bool,
    integer_only: bool,
    parse_decimal: bool,
    rounding: RoundingMode,
}

impl NumberFormat {
    pub(super) fn new(pattern: &str, symbols: Symbols) -> Result<Self, ScriptError> {
        let mut format = Self {
            symbols,
            prefix: String::new(),
            suffix: String::new(),
            negative: None,
            multiplier: 1,
            grouping: 0,
            grouping_used: false,
            integer: (0, MAX_INTEGER_DIGITS),
            fraction: (0, 0),
            exponent: None,
            always_point: false,
            integer_only: false,
            parse_decimal: false,
            rounding: RoundingMode::HalfEven,
        };
        format.apply(pattern)?;
        Ok(format)
    }

    fn apply(&mut self, pattern: &str) -> Result<(), ScriptError> {
        let bad = |what: &str| illegal(format!("{what} in pattern \"{pattern}\""));
        self.multiplier = 1;
        self.exponent = None;
        self.negative = None;
        let chars: Vec<char> = pattern.chars().collect();
        let mut at = 0;
        let mut parts = Vec::new();
        while at <= chars.len() && parts.len() < 2 {
            let mut affix = [String::new(), String::new()];
            let mut number = String::new();
            // 0 is the prefix, 1 the number, 2 the suffix.
            let mut phase = 0;
            let mut quoted = false;
            while let Some(&ch) = chars.get(at) {
                at += 1;
                if ch == '\'' {
                    if chars.get(at) == Some(&'\'') {
                        affix[usize::from(phase == 2)].push('\'');
                        at += 1;
                    } else {
                        quoted = !quoted;
                    }
                    if phase == 1 {
                        phase = 2;
                    }
                    continue;
                }
                let place = usize::from(phase == 2);
                if quoted {
                    affix[place].push(ch);
                    continue;
                }
                if ch == ';' {
                    if parts.is_empty() {
                        at -= 1;
                    } else {
                        return Err(bad("Unquoted special character ';'"));
                    }
                    break;
                }
                let of_number =
                    matches!(ch, '#' | '0'..='9' | ',' | '.') || (phase == 1 && ch == 'E');
                if of_number {
                    if phase == 2 {
                        return Err(bad(&format!("Unquoted special character '{ch}'")));
                    }
                    phase = 1;
                    number.push(ch);
                    continue;
                }
                if phase == 1 {
                    phase = 2;
                }
                let place = if phase == 2 { 1 } else { place };
                match ch {
                    '%' => {
                        if parts.is_empty() {
                            self.multiplier = 100;
                        }
                        affix[place].push(self.symbols.percent);
                    }
                    '‰' => {
                        if parts.is_empty() {
                            self.multiplier = 1_000;
                        }
                        affix[place].push(self.symbols.per_mill);
                    }
                    '¤' => {
                        if chars.get(at) == Some(&'¤') {
                            at += 1;
                            affix[place].push_str(&self.symbols.code);
                        } else {
                            affix[place].push_str(&self.symbols.currency);
                        }
                    }
                    '-' => affix[place].push(self.symbols.minus),
                    _ => affix[place].push(ch),
                }
            }
            parts.push((affix, number));
            if chars.get(at) != Some(&';') {
                break;
            }
            at += 1;
        }
        let mut parts = parts.into_iter();
        let Some(([prefix, suffix], number)) = parts.next() else {
            return Ok(());
        };
        self.prefix = prefix;
        self.suffix = suffix;
        self.read_number(&number, pattern)?;
        if let Some(([prefix, suffix], _)) = parts.next()
            && !(prefix == self.prefix && suffix == self.suffix)
        {
            self.negative = Some((prefix, suffix));
        }
        Ok(())
    }

    fn read_number(&mut self, number: &str, pattern: &str) -> Result<(), ScriptError> {
        let bad = |what: &str| illegal(format!("{what} in pattern \"{pattern}\""));
        let (mantissa, exponent) = match number.split_once('E') {
            Some((mantissa, zeros)) => {
                if zeros.is_empty() || zeros.bytes().any(|byte| byte != b'0') {
                    return Err(illegal(format!(
                        "Malformed exponential pattern \"{pattern}\""
                    )));
                }
                (mantissa, Some(zeros.len()))
            }
            None => (number, None),
        };
        if mantissa.matches('.').count() > 1 {
            return Err(bad("Multiple decimal separators"));
        }
        let (whole, fraction) = match mantissa.split_once('.') {
            Some((whole, fraction)) => (whole, Some(fraction)),
            None => (mantissa, None),
        };
        self.grouping = match whole.rfind(',') {
            Some(at) => whole.len() - at - 1,
            None => 0,
        };
        self.grouping_used = self.grouping > 0;
        let digits: String = whole.chars().filter(|ch| *ch != ',').collect();
        let hashes = digits.chars().take_while(|ch| *ch == '#').count();
        if digits[hashes..].contains('#') {
            return Err(bad("Unexpected '0'"));
        }
        let mut least = digits.len() - hashes;
        let fraction_text = fraction.unwrap_or_default();
        let zeros = fraction_text.chars().take_while(|ch| *ch == '0').count();
        if fraction_text[zeros..].contains('0') {
            return Err(bad("Unexpected '0'"));
        }
        // A pattern with a point and without a zero gets one: before the point, or right behind it.
        let mut zeros = zeros;
        if least == 0 && zeros == 0 && fraction.is_some() {
            if hashes > 0 {
                least = 1;
            } else if !fraction_text.is_empty() {
                zeros = 1;
            }
        }
        self.fraction = (zeros, fraction_text.len());
        self.always_point = fraction.is_some() && fraction_text.is_empty();
        self.integer = (
            least,
            if exponent.is_some() {
                digits.len()
            } else {
                MAX_INTEGER_DIGITS
            },
        );
        self.exponent = exponent;
        Ok(())
    }

    fn pattern(&self) -> String {
        let quoted = |affix: &str| {
            affix
                .replace(self.symbols.currency.as_str(), "¤")
                .replace('\'', "''")
        };
        let mut number = String::new();
        let count = if self.exponent.is_some() {
            self.integer.1.min(309)
        } else {
            self.grouping.max(self.integer.0) + 1
        };
        for at in (1..=count).rev() {
            if at != count && self.grouping_used && self.grouping > 0 && at % self.grouping == 0 {
                number.push(',');
            }
            number.push(if at <= self.integer.0 { '0' } else { '#' });
        }
        if self.fraction.1 > 0 || self.always_point {
            number.push('.');
        }
        for at in 0..self.fraction.1.min(340) {
            number.push(if at < self.fraction.0 { '0' } else { '#' });
        }
        if let Some(least) = self.exponent {
            number.push('E');
            number.push_str(&"0".repeat(least));
        }
        let mut text = format!("{}{number}{}", quoted(&self.prefix), quoted(&self.suffix));
        if let Some((prefix, suffix)) = &self.negative {
            text.push_str(&format!(";{}{number}{}", quoted(prefix), quoted(suffix)));
        }
        text
    }

    fn affixes(&self, negative: bool) -> (String, String) {
        match (&self.negative, negative) {
            (Some((prefix, suffix)), true) => (prefix.clone(), suffix.clone()),
            (None, true) => (
                format!("{}{}", self.symbols.minus, self.prefix),
                self.suffix.clone(),
            ),
            _ => (self.prefix.clone(), self.suffix.clone()),
        }
    }

    fn print_real(&self, value: f64) -> Result<String, ScriptError> {
        if value.is_nan() {
            return Ok(self.symbols.nan.clone());
        }
        let negative = value.is_sign_negative() != (self.multiplier < 0);
        if value.is_infinite() {
            let (prefix, suffix) = self.affixes(negative);
            return Ok(format!("{prefix}{}{suffix}", self.symbols.infinity));
        }
        let value = value.abs() * f64::from(self.multiplier.abs());
        let exact = format!("{value:.1074}");
        let exact = BigDecimal::parse(exact.trim_end_matches('0').trim_end_matches('.'))?;
        self.print_digits(&exact, negative)
    }

    fn print_decimal(&self, value: &BigDecimal) -> Result<String, ScriptError> {
        let value = value.multiply(&BigDecimal::from(BigInt::from(self.multiplier)))?;
        let negative = value.signum() < 0;
        let value = if negative { value.negate() } else { value };
        self.print_digits(&value, negative)
    }

    fn print_digits(&self, value: &BigDecimal, negative: bool) -> Result<String, ScriptError> {
        // The modes that look at the sign turn around for a negative number.
        let rounding = match (self.rounding, negative) {
            (RoundingMode::Ceiling, true) => RoundingMode::Floor,
            (RoundingMode::Floor, true) => RoundingMode::Ceiling,
            (mode, _) => mode,
        };
        let (prefix, suffix) = self.affixes(negative);
        let mut number = String::new();
        if let Some(least) = self.exponent {
            let (most, fewest) = (self.integer.1, self.integer.0);
            // The pattern limits the significant digits.
            let significant = (most + self.fraction.1).min(1_100) as i64;
            // Position of the point behind the first digit that is not zero.
            let point =
                |value: &BigDecimal| i64::from(value.precision()) - i64::from(value.scale());
            let zero = value.signum() == 0;
            let least_scale = significant - point(value);
            let value = if !zero && significant > 0 && i64::from(value.scale()) > least_scale {
                value.set_scale(least_scale as i32, rounding)?
            } else {
                value.clone()
            };
            let point = if zero { 0 } else { point(&value) };
            let mut whole_least = fewest as i64;
            let exponent = if most > 1 && most > fewest {
                whole_least = 1;
                (point - 1).div_euclid(most as i64) * most as i64
            } else {
                point - fewest as i64
            };
            let (exponent, whole) = if zero {
                (0, whole_least)
            } else {
                (exponent, point - exponent)
            };
            let digits = if zero {
                String::new()
            } else {
                let digits = value.unscaled().to_string();
                digits.trim_end_matches('0').to_owned()
            };
            let whole = whole.max(0) as usize;
            let total = digits.len().max((fewest + self.fraction.0).max(whole));
            let digits = format!("{digits:0<total$}");
            number.push_str(&self.symbols.digits(&digits[..whole]));
            if total > whole || self.always_point {
                number.push(self.symbols.decimal);
            }
            number.push_str(&self.symbols.digits(&digits[whole..]));
            number.push_str(&self.symbols.exponent);
            if exponent < 0 {
                number.push(self.symbols.minus);
            }
            number.push_str(
                &self
                    .symbols
                    .digits(&format!("{:0least$}", exponent.unsigned_abs())),
            );
        } else {
            let most = self.fraction.1.min(1_100) as i32;
            let rounded = if value.scale() > most {
                value.set_scale(most, rounding)?
            } else {
                value.clone()
            };
            number.push_str(&self.arrange(&rounded, true)?);
        }
        Ok(format!("{prefix}{number}{suffix}"))
    }

    /// Digits with the point, the least digits and the groups.
    fn arrange(&self, value: &BigDecimal, groups: bool) -> Result<String, ScriptError> {
        let plain = value.to_plain()?;
        let (whole, fraction) = plain.split_once('.').unwrap_or((&plain, ""));
        let whole = whole.trim_start_matches('0');
        let mut fraction = fraction.trim_end_matches('0').to_owned();
        while fraction.len() < self.fraction.0 {
            fraction.push('0');
        }
        let mut whole = if whole.len() > self.integer.1 {
            whole[whole.len() - self.integer.1..].to_owned()
        } else {
            format!("{whole:0>width$}", width = self.integer.0)
        };
        if whole.is_empty() && fraction.is_empty() {
            whole.push('0');
        }
        let mut text = String::new();
        for (at, digit) in whole.chars().enumerate() {
            let left = whole.len() - at;
            if groups
                && self.grouping_used
                && self.grouping > 0
                && at > 0
                && left.is_multiple_of(self.grouping)
            {
                text.push(self.symbols.grouping);
            }
            text.push_str(&self.symbols.digits(&digit.to_string()));
        }
        if !fraction.is_empty() || self.always_point {
            text.push(self.symbols.decimal);
        }
        text.push_str(&self.symbols.digits(&fraction));
        Ok(text)
    }

    /// The number at the start of `text`, the bytes read and whether it has a fraction.
    fn read(&self, text: &str) -> Option<BigDecimal> {
        let (minus_prefix, minus_suffix) = self.affixes(true);
        let positive = text.strip_prefix(self.prefix.as_str());
        let negative = text.strip_prefix(minus_prefix.as_str());
        let (rest, negative) = match (positive, negative) {
            (_, Some(rest)) if minus_prefix.len() > self.prefix.len() => (rest, true),
            (Some(rest), _) => (rest, false),
            (None, Some(rest)) => (rest, true),
            _ => return None,
        };
        let mut number = String::new();
        let mut used = 0;
        let mut point = false;
        let mut digits = false;
        let mut chars = rest.char_indices().peekable();
        while let Some((at, ch)) = chars.next() {
            if ch.is_ascii_digit() {
                number.push(ch);
                digits = true;
            } else if ch == self.symbols.decimal && !point && !self.integer_only {
                point = true;
                number.push('.');
            } else if ch == self.symbols.grouping && !point && self.grouping_used {
                if chars.peek().is_none_or(|(_, next)| !next.is_ascii_digit()) {
                    break;
                }
            } else if ch == 'E'
                && digits
                && let Some(end) = exponent_end(&rest[at + 1..])
            {
                number.push_str(&rest[at..at + 1 + end]);
                used = at + 1 + end;
                break;
            } else {
                break;
            }
            used = at + ch.len_utf8();
        }
        if !digits {
            return None;
        }
        let after = &rest[used..];
        let suffix = if negative {
            &minus_suffix
        } else {
            &self.suffix
        };
        if !after.starts_with(suffix.as_str()) {
            return None;
        }
        let number = number.trim_end_matches('.');
        let number = if number.starts_with('.') {
            format!("0{number}")
        } else {
            number.to_owned()
        };
        let value = BigDecimal::parse(&number).ok()?;
        Some(if negative { value.negate() } else { value })
    }
}

fn exponent_end(text: &str) -> Option<usize> {
    let sign = usize::from(text.starts_with('-'));
    let digits = text[sign..].bytes().take_while(u8::is_ascii_digit).count();
    (digits > 0 && digits < 5).then_some(sign + digits)
}

/// `SimpleDateFormat`.
#[derive(Clone)]
pub(crate) struct DateFormat {
    pattern: String,
    zone: ZoneId,
    lenient: bool,
}

/// Letters of a pattern in a row, or text that stays as it is.
enum Piece {
    Letters(char, usize),
    Text(String),
}

fn pieces(pattern: &str) -> Result<Vec<Piece>, ScriptError> {
    let mut found = Vec::new();
    let mut chars = pattern.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\'' {
            if chars.next_if_eq(&'\'').is_some() {
                found.push(Piece::Text("'".to_owned()));
                continue;
            }
            let mut text = String::new();
            loop {
                match chars.next() {
                    Some('\'') if chars.next_if_eq(&'\'').is_none() => break,
                    Some(quoted) => text.push(quoted),
                    None => return Err(illegal("Unterminated quote")),
                }
            }
            found.push(Piece::Text(text));
        } else if ch.is_ascii_alphabetic() {
            if !"GyMdkHmsSEDFwWahKzZYuXL".contains(ch) {
                return Err(illegal(format!("Illegal pattern character '{ch}'")));
            }
            let mut count = 1;
            while chars.next_if_eq(&ch).is_some() {
                count += 1;
            }
            found.push(Piece::Letters(ch, count));
        } else {
            found.push(Piece::Text(ch.to_string()));
        }
    }
    Ok(found)
}

impl DateFormat {
    fn new(pattern: &str) -> Result<Self, ScriptError> {
        pieces(pattern)?;
        Ok(Self {
            pattern: pattern.to_owned(),
            zone: ZoneId::system_default(),
            lenient: true,
        })
    }

    fn print(&self, millis: i64) -> Result<String, ScriptError> {
        let local = Local::at(millis, &self.zone)?;
        let mut out = String::new();
        for piece in pieces(&self.pattern)? {
            match piece {
                Piece::Text(text) => out.push_str(&text),
                Piece::Letters('S', count) => {
                    out.push_str(&format!("{:0count$}", local.millis % 1_000));
                }
                Piece::Letters('u', count) => {
                    out.push_str(&format!("{:0count$}", (local.day + 3).rem_euclid(7) + 1));
                }
                Piece::Letters('F', count) => {
                    out.push_str(&format!("{:0count$}", (local.date().2 - 1) / 7 + 1));
                }
                Piece::Letters('W', count) => {
                    let week = Calendar::new(millis, self.zone.clone()).get(4)?;
                    out.push_str(&format!("{week:0count$}"));
                }
                Piece::Letters('w', count) => {
                    let week = Calendar::new(millis, self.zone.clone()).get(3)?;
                    out.push_str(&format!("{week:0count$}"));
                }
                Piece::Letters('z', count) => {
                    let daylight = self.zone.is_daylight(millis.div_euclid(1_000));
                    out.push_str(&zone_name(&self.zone, daylight, count > 3)?);
                }
                Piece::Letters(letter, count) => {
                    let count = match letter {
                        'E' | 'a' | 'G' if count < 4 => count.clamp(1, 3),
                        'Z' => 1,
                        'M' | 'L' | 'E' if count > 4 => 4,
                        'X' if count > 3 => {
                            return Err(illegal(format!(
                                "invalid ISO 8601 format: length={count}"
                            )));
                        }
                        'y' if count == 3 => 1,
                        _ => count,
                    };
                    let letters: String = std::iter::repeat_n(letter, count).collect();
                    out.push_str(
                        &print_date_pattern(&local.fields(&self.zone), &letters)
                            .map_err(illegal)?,
                    );
                }
            }
        }
        Ok(out)
    }

    fn read(&self, text: &str) -> Result<i64, ScriptError> {
        let bad = || java_error("parse_exception", format!("Unparseable date: \"{text}\""));
        let parts = pieces(&self.pattern)?;
        let mut pattern = String::new();
        for (at, piece) in parts.iter().enumerate() {
            match piece {
                Piece::Text(text) => {
                    pattern.push('\'');
                    pattern.push_str(&text.replace('\'', "''"));
                    pattern.push('\'');
                }
                Piece::Letters(letter, count) => {
                    let next = matches!(parts.get(at + 1), Some(Piece::Letters(..)));
                    let number = matches!(letter, 'M' | 'd' | 'H' | 'h' | 'm' | 's');
                    let count = if number && *count <= 2 && !next {
                        1
                    } else {
                        *count
                    };
                    pattern.extend(std::iter::repeat_n(*letter, count));
                }
            }
        }
        // Text behind the date does not matter.
        let fields = match read_date_pattern(text, &pattern) {
            Ok(fields) => fields,
            Err(quorix_common::dates::Unread::Rest(at)) => {
                read_date_pattern(text.get(..at).ok_or_else(bad)?, &pattern).map_err(|_| bad())?
            }
            Err(_) => return Err(bad()),
        };
        let (year, month) = (fields.year.unwrap_or(1970), fields.month.unwrap_or(1));
        let day = fields.day.unwrap_or(1);
        if !self.lenient
            && (!(1..=12).contains(&month)
                || day < 1
                || day > days_in_month(year, month)
                || fields.hour.unwrap_or(0) > 23
                || fields.minute.unwrap_or(0) > 59)
        {
            return Err(bad());
        }
        let mut local = Raw::start(year);
        local.month = i64::from(month) - 1;
        local.day = i64::from(fields.day_of_year.unwrap_or(day));
        if fields.day_of_year.is_some() {
            local.month = 0;
        }
        local.hour = fields.hour.unwrap_or(0).into();
        local.minute = fields.minute.unwrap_or(0).into();
        local.second = fields.second.unwrap_or(0).into();
        local.milli = i64::from(fields.nanos.unwrap_or(0)) / 1_000_000;
        let zone = match (&fields.region, fields.offset_seconds) {
            (Some(region), _) => ZoneId::of(region)?,
            (None, Some(offset)) => super::temporal::zone_of_offset(offset)?,
            _ => self.zone.clone(),
        };
        local.instant(&zone)
    }
}

/// Local date and time of an instant.
struct Local {
    day: i64,
    millis: i64,
    offset: i32,
    instant: i64,
}

impl Local {
    fn at(millis: i64, zone: &ZoneId) -> Result<Self, ScriptError> {
        let found = at_instant(millis.div_euclid(1_000), 0, zone)?;
        let Temporal::Zoned(day, nanos, offset, _) = found else {
            return Err(ScriptError::IllegalState);
        };
        Ok(Self {
            day,
            millis: nanos / 1_000_000 + millis.rem_euclid(1_000),
            offset,
            instant: millis,
        })
    }

    fn date(&self) -> (i64, u32, u32) {
        civil_from_days(self.day)
    }

    fn fields(&self, zone: &ZoneId) -> quorix_common::dates::PatternValue {
        let (year, month, day) = self.date();
        quorix_common::dates::PatternValue {
            year: Some(year),
            month: Some(month),
            day: Some(day),
            weekday: None,
            ns_of_day: Some(self.millis * 1_000_000),
            ns_of_second: None,
            offset_seconds: Some(self.offset),
            zone_id: Some(zone.id().to_owned()),
            zone_name: zone.short_name(self.instant.div_euclid(1_000), 0),
        }
    }
}

/// Fields of a calendar as they were set: the month counts from 0, and every one may be out of
/// its range.
#[derive(Clone, Copy)]
struct Raw {
    year: i64,
    month: i64,
    day: i64,
    hour: i64,
    minute: i64,
    second: i64,
    milli: i64,
}

impl Raw {
    fn start(year: i64) -> Self {
        Self {
            year,
            month: 0,
            day: 1,
            hour: 0,
            minute: 0,
            second: 0,
            milli: 0,
        }
    }

    fn of(local: &Local) -> Self {
        let (year, month, day) = local.date();
        Self {
            year,
            month: i64::from(month) - 1,
            day: i64::from(day),
            hour: local.millis / 3_600_000,
            minute: local.millis / 60_000 % 60,
            second: local.millis / 1_000 % 60,
            milli: local.millis % 1_000,
        }
    }

    fn instant(&self, zone: &ZoneId) -> Result<i64, ScriptError> {
        let year = self.year + self.month.div_euclid(12);
        let first = days_from_civil(year, self.month.rem_euclid(12) as u32 + 1, 1);
        let millis = i128::from(self.hour) * 3_600_000
            + i128::from(self.minute) * 60_000
            + i128::from(self.second) * 1_000
            + i128::from(self.milli);
        let day = i128::from(first) + i128::from(self.day) - 1
            + millis.div_euclid(i128::from(DAY_MILLIS));
        let millis = millis.rem_euclid(i128::from(DAY_MILLIS)) as i64;
        let day = i64::try_from(day).map_err(|_| ScriptError::IllegalArgument)?;
        let Temporal::Zoned(day, nanos, offset, _) = at_zone(day, millis * 1_000_000, zone, None)?
        else {
            return Err(ScriptError::IllegalState);
        };
        Ok(day * DAY_MILLIS + nanos / 1_000_000 - i64::from(offset) * 1_000)
    }
}

/// `GregorianCalendar`.
#[derive(Clone)]
pub(crate) struct Calendar {
    /// The instant, once the fields that were set are settled.
    millis: i64,
    /// Fields that were set after the last look at the instant.
    pending: Option<Raw>,
    /// Set until the fields of a constructor are settled; a day of the week has no effect then.
    fresh: bool,
    zone: ZoneId,
    /// Sunday is 1.
    first_day: i32,
    minimal_days: i32,
    lenient: bool,
}

/// Names of the fields of [`Calendar`], in the order of their numbers.
const FIELDS: [&str; 17] = [
    "ERA",
    "YEAR",
    "MONTH",
    "WEEK_OF_YEAR",
    "WEEK_OF_MONTH",
    "DAY_OF_MONTH",
    "DAY_OF_YEAR",
    "DAY_OF_WEEK",
    "DAY_OF_WEEK_IN_MONTH",
    "AM_PM",
    "HOUR",
    "HOUR_OF_DAY",
    "MINUTE",
    "SECOND",
    "MILLISECOND",
    "ZONE_OFFSET",
    "DST_OFFSET",
];

impl Calendar {
    fn new(millis: i64, zone: ZoneId) -> Self {
        Self {
            millis,
            pending: None,
            fresh: false,
            zone,
            first_day: 1,
            minimal_days: 1,
            lenient: true,
        }
    }

    pub(super) fn millis(&self) -> i64 {
        self.pending
            .and_then(|raw| raw.instant(&self.zone).ok())
            .unwrap_or(self.millis)
    }

    fn local(&self) -> Result<Local, ScriptError> {
        Local::at(self.millis(), &self.zone)
    }

    fn raw(&self) -> Result<Raw, ScriptError> {
        match self.pending {
            Some(raw) => Ok(raw),
            None => Ok(Raw::of(&self.local()?)),
        }
    }

    fn settle(&mut self) -> Result<(), ScriptError> {
        self.fresh = false;
        if let Some(raw) = self.pending.take() {
            self.millis = raw.instant(&self.zone)?;
        }
        Ok(())
    }

    /// Week of the period that began `of_period` days ago, the day itself counted.
    fn week(&self, of_period: i64, weekday: i64) -> i64 {
        // Day of the week from the first day of the week on.
        let from_first = (weekday - i64::from(self.first_day)).rem_euclid(7);
        let start = (from_first - (of_period - 1)).rem_euclid(7);
        let week = (of_period - 1 + start) / 7;
        week + i64::from(7 - start >= i64::from(self.minimal_days))
    }

    fn get(&self, field: i32) -> Result<i32, ScriptError> {
        let local = self.local()?;
        let (year, month, day) = local.date();
        let weekday = (local.day + 4).rem_euclid(7) + 1;
        let of_year = local.day - days_from_civil(year, 1, 1) + 1;
        let hour = local.millis / 3_600_000;
        let dst = self.zone.is_daylight(local.instant.div_euclid(1_000));
        let value = match field {
            0 => i64::from(year > 0),
            1 => {
                if year > 0 {
                    year
                } else {
                    1 - year
                }
            }
            2 => i64::from(month) - 1,
            3 => {
                let week = self.week(of_year, weekday);
                let length = if is_leap_year(year) { 366 } else { 365 };
                if week == 0 {
                    let last = if is_leap_year(year - 1) { 366 } else { 365 };
                    self.week(of_year + last, weekday)
                } else if of_year > length - 7 {
                    // The last days can belong to the first week of the next year.
                    let next = of_year - length;
                    let from_first = (weekday - i64::from(self.first_day)).rem_euclid(7);
                    let in_next = 7 - from_first + next - 1;
                    if in_next >= i64::from(self.minimal_days) && next - from_first + 6 >= 1 {
                        1
                    } else {
                        week
                    }
                } else {
                    week
                }
            }
            4 => self.week(i64::from(day), weekday),
            5 => i64::from(day),
            6 => of_year,
            7 => weekday,
            8 => i64::from((day - 1) / 7 + 1),
            9 => hour / 12,
            10 => hour % 12,
            11 => hour,
            12 => local.millis / 60_000 % 60,
            13 => local.millis / 1_000 % 60,
            14 => local.millis % 1_000,
            15 => i64::from(local.offset) * 1_000 - if dst { 3_600_000 } else { 0 },
            16 => {
                if dst {
                    3_600_000
                } else {
                    0
                }
            }
            _ => return Err(ScriptError::IndexOutOfBounds),
        };
        Ok(value as i32)
    }

    fn set(&mut self, field: i32, value: i64) -> Result<(), ScriptError> {
        let mut raw = self.raw()?;
        match field {
            1 => raw.year = value,
            2 => raw.month = value,
            5 => raw.day = value,
            11 => raw.hour = value,
            12 => raw.minute = value,
            13 => raw.second = value,
            14 => raw.milli = value,
            0 => {
                if i64::from(raw.year > 0) != value {
                    raw.year = 1 - raw.year;
                }
            }
            6 => {
                raw.month = 0;
                raw.day = value;
            }
            10 => raw.hour = raw.hour.rem_euclid(24) / 12 * 12 + value,
            9 => raw.hour = raw.hour.rem_euclid(24) % 12 + value * 12,
            7 if self.fresh => return Ok(()),
            3 | 4 | 7 | 8 => {
                self.settle()?;
                raw = self.raw()?;
                let current = i64::from(self.get(field)?);
                raw.day += if field == 7 {
                    let from = |day: i64| (day - i64::from(self.first_day)).rem_euclid(7);
                    from(value) - from(current)
                } else {
                    (value - current) * 7
                };
            }
            _ => return Err(ScriptError::IndexOutOfBounds),
        }
        self.pending = Some(raw);
        Ok(())
    }

    fn add(&mut self, field: i32, amount: i64) -> Result<(), ScriptError> {
        self.settle()?;
        let mut raw = self.raw()?;
        let months = match field {
            1 => amount * 12,
            2 => amount,
            _ => {
                let days = match field {
                    3 | 4 | 8 => amount * 7,
                    5..=7 => amount,
                    9..=14 => {
                        let unit = [43_200_000, 3_600_000, 3_600_000, 60_000, 1_000, 1]
                            [field as usize - 9];
                        self.millis = amount
                            .checked_mul(unit)
                            .and_then(|by| self.millis.checked_add(by))
                            .ok_or(ScriptError::IllegalArgument)?;
                        return Ok(());
                    }
                    _ => return Err(ScriptError::IllegalArgument),
                };
                raw.day += days;
                self.pending = Some(raw);
                return self.settle();
            }
        };
        let total = raw.year * 12 + raw.month + months;
        raw.year = total.div_euclid(12);
        raw.month = total.rem_euclid(12);
        raw.day = raw
            .day
            .min(i64::from(days_in_month(raw.year, raw.month as u32 + 1)));
        self.pending = Some(raw);
        self.settle()
    }

    /// Least and greatest value of a field at the date of the calendar.
    fn range(&self, field: i32) -> Result<(i64, i64), ScriptError> {
        let (year, month, _) = self.local()?.date();
        let length = i64::from(days_in_month(year, month));
        Ok(match field {
            0 => (0, 1),
            1 => (1, 292_278_994),
            2 => (0, 11),
            3 => (1, {
                let last = days_from_civil(year, 12, 31);
                let weekday = (last + 4).rem_euclid(7) + 1;
                let of_year = last - days_from_civil(year, 1, 1) + 1;
                let week = self.week(of_year, weekday);
                let from_first = (weekday - i64::from(self.first_day)).rem_euclid(7);
                if 6 - from_first >= i64::from(self.minimal_days) {
                    week - 1
                } else {
                    week
                }
            }),
            4 => {
                let last = days_from_civil(year, month, length as u32);
                let first = days_from_civil(year, month, 1);
                (
                    self.week(1, (first + 4).rem_euclid(7) + 1),
                    self.week(length, (last + 4).rem_euclid(7) + 1),
                )
            }
            5 => (1, length),
            6 => (1, if is_leap_year(year) { 366 } else { 365 }),
            7 => (1, 7),
            8 => (1, (length - 1) / 7 + 1),
            9 => (0, 1),
            10 => (0, 11),
            11 => (0, 23),
            12 | 13 => (0, 59),
            14 => (0, 999),
            15 => (-46_800_000, 50_400_000),
            16 => (0, 7_200_000),
            _ => return Err(ScriptError::IndexOutOfBounds),
        })
    }
}

fn general_range(field: i32) -> Option<[i32; 4]> {
    // Minimum, greatest minimum, least maximum and maximum.
    Some(match field {
        0 => [0, 0, 1, 1],
        1 => [1, 1, 292_269_054, 292_278_994],
        2 => [0, 0, 11, 11],
        3 => [1, 1, 52, 53],
        4 => [0, 1, 4, 6],
        5 => [1, 1, 28, 31],
        6 => [1, 1, 365, 366],
        7 => [1, 1, 7, 7],
        8 => [1, 1, 4, 6],
        9 => [0, 0, 1, 1],
        10 => [0, 0, 11, 11],
        11 => [0, 0, 23, 23],
        12 | 13 => [0, 0, 59, 59],
        14 => [0, 0, 999, 999],
        15 => [-46_800_000, -46_800_000, 50_400_000, 50_400_000],
        16 => [0, 0, 1_200_000, 7_200_000],
        _ => return None,
    })
}

pub(super) fn constant(_owner: &str, _field: &str) -> Option<Native> {
    None
}

pub(super) fn number_constant(owner: &str, field: &str) -> Option<i32> {
    match (owner, field) {
        ("Calendar" | "GregorianCalendar", "DATE") => return Some(5),
        ("Calendar" | "GregorianCalendar", _) => {
            if let Some(at) = FIELDS.iter().position(|name| *name == field) {
                return Some(at as i32);
            }
            if let Some(at) = MONTH_NAMES.iter().position(|name| *name == field) {
                return Some(at as i32);
            }
            if let Some(at) = WEEKDAYS.iter().position(|name| *name == field) {
                return Some((at as i32 + 1) % 7 + 1);
            }
        }
        _ => {}
    }
    Some(match (owner, field) {
        ("Calendar" | "GregorianCalendar", _) => match field {
            "UNDECIMBER" => 12,
            "FIELD_COUNT" => 17,
            "AM" | "ALL_STYLES" | "BC" => 0,
            "PM" | "SHORT" | "SHORT_FORMAT" | "AD" => 1,
            "LONG" | "LONG_FORMAT" => 2,
            "NARROW_FORMAT" => 4,
            "SHORT_STANDALONE" => 0x8001,
            "LONG_STANDALONE" => 0x8002,
            "NARROW_STANDALONE" => 0x8004,
            _ => return None,
        },
        ("TimeZone", "SHORT") => 0,
        ("TimeZone", "LONG") => 1,
        ("NumberFormat" | "DecimalFormat", "INTEGER_FIELD") => 0,
        ("NumberFormat" | "DecimalFormat", "FRACTION_FIELD") => 1,
        ("DateFormat" | "SimpleDateFormat", _) => match field {
            "FULL" | "ERA_FIELD" => 0,
            "LONG" | "YEAR_FIELD" => 1,
            "MEDIUM" | "DEFAULT" | "MONTH_FIELD" => 2,
            "SHORT" | "DATE_FIELD" => 3,
            "HOUR_OF_DAY1_FIELD" => 4,
            "HOUR_OF_DAY0_FIELD" => 5,
            "MINUTE_FIELD" => 6,
            "SECOND_FIELD" => 7,
            "MILLISECOND_FIELD" => 8,
            "DAY_OF_WEEK_FIELD" => 9,
            "DAY_OF_YEAR_FIELD" => 10,
            "DAY_OF_WEEK_IN_MONTH_FIELD" => 11,
            "WEEK_OF_YEAR_FIELD" => 12,
            "WEEK_OF_MONTH_FIELD" => 13,
            "AM_PM_FIELD" => 14,
            "HOUR1_FIELD" => 15,
            "HOUR0_FIELD" => 16,
            "TIMEZONE_FIELD" => 17,
            _ => return None,
        },
        _ => return None,
    })
}

/// `Date.toString`.
pub(super) fn date_text(millis: i64) -> String {
    DateFormat::new("EEE MMM dd HH:mm:ss zzz yyyy")
        .and_then(|format| format.print(millis))
        .unwrap_or_default()
}

/// The form of a date in a response.
pub(super) fn iso_millis(millis: i64) -> String {
    let mut format = match DateFormat::new("yyyy-MM-dd'T'HH:mm:ss.SSS'Z'") {
        Ok(format) => format,
        Err(_) => return String::new(),
    };
    format.zone = ZoneId::utc();
    format.print(millis).unwrap_or_default()
}

fn now() -> i64 {
    Instant::now().to_epoch_milli()
}

/// Long names by the short ones that belong to one place only.
const ZONE_NAMES: [(&str, &str); 26] = [
    ("UTC", "Coordinated Universal Time"),
    ("GMT", "Greenwich Mean Time"),
    ("WET", "Western European Standard Time"),
    ("WEST", "Western European Summer Time"),
    ("CET", "Central European Standard Time"),
    ("CEST", "Central European Summer Time"),
    ("EET", "Eastern European Standard Time"),
    ("EEST", "Eastern European Summer Time"),
    ("BST", "British Summer Time"),
    ("MSK", "Moscow Standard Time"),
    ("EST", "Eastern Standard Time"),
    ("EDT", "Eastern Daylight Time"),
    ("CDT", "Central Daylight Time"),
    ("MST", "Mountain Standard Time"),
    ("MDT", "Mountain Daylight Time"),
    ("PST", "Pacific Standard Time"),
    ("PDT", "Pacific Daylight Time"),
    ("AKST", "Alaska Standard Time"),
    ("AKDT", "Alaska Daylight Time"),
    ("HST", "Hawaii-Aleutian Standard Time"),
    ("JST", "Japan Standard Time"),
    ("KST", "Korean Standard Time"),
    ("IST", "India Standard Time"),
    ("AEST", "Australian Eastern Standard Time"),
    ("AEDT", "Australian Eastern Daylight Time"),
    ("SAST", "South Africa Standard Time"),
];

/// Name of a zone with its rules of today: the short or the long one, else its offset.
fn zone_name(zone: &ZoneId, daylight: bool, long: bool) -> Result<String, ScriptError> {
    let id = zone.id();
    if id.starts_with("GMT") {
        return Ok(if long && id == "GMT" {
            "Greenwich Mean Time".to_owned()
        } else {
            id.to_owned()
        });
    }
    let year = civil_from_days(now().div_euclid(DAY_MILLIS)).0;
    let at = [1, 7]
        .map(|month| days_from_civil(year, month, 1) * 86_400)
        .into_iter()
        .find(|at| zone.is_daylight(*at) == daylight)
        .unwrap_or_default();
    let offset = zone.offset_at(&Instant::of_epoch_second(at)?)?;
    let short = zone.short_name(at, 0);
    let known = match (id, short.as_deref()) {
        ("Asia/Shanghai", Some("CST")) => Some("China Standard Time"),
        (_, Some("CST")) => Some("Central Standard Time"),
        (_, Some(short)) => ZONE_NAMES
            .iter()
            .find(|(name, _)| *name == short)
            .map(|(_, name)| *name),
        _ => None,
    };
    let name = if long {
        // A zone without daylight saving time still has a name for it.
        known.map(|name| match daylight && !zone.is_daylight(at) {
            true => name.replace("Standard", "Daylight"),
            false => name.to_owned(),
        })
    } else {
        short
    };
    Ok(name.unwrap_or_else(|| match offset.get_total_seconds() {
        0 => "GMT".to_owned(),
        _ => format!("GMT{}", offset.id()),
    }))
}

/// Zone of `TimeZone.getTimeZone`: an unknown name is GMT.
fn time_zone(id: &str) -> Result<ZoneId, ScriptError> {
    let custom = id
        .strip_prefix("GMT")
        .filter(|rest| rest.starts_with(['+', '-']));
    if let Some(rest) = custom {
        let digits: String = rest[1..].chars().filter(char::is_ascii_digit).collect();
        let (hours, minutes) = match digits.len() {
            1 | 2 => (digits.as_str(), "00"),
            3 | 4 => digits.split_at(digits.len() - 2),
            _ => return ZoneId::of("GMT"),
        };
        return ZoneId::of(&format!("GMT{}{hours:0>2}:{minutes}", &rest[..1]))
            .or_else(|_| ZoneId::of("GMT"));
    }
    if id == "Z" || id.starts_with(['+', '-']) {
        return ZoneId::of("GMT");
    }
    ZoneId::of(id).or_else(|_| ZoneId::of("GMT"))
}

impl Executor<'_, '_> {
    /// The arguments of `String.format`: the items of an array, or one value.
    pub(super) fn format_args(&mut self, value: &RegValue) -> Result<Vec<FormatArg>, ScriptError> {
        let items = match list_handle(value) {
            Ok(handle) => self.list_items(handle)?.into_iter().map(from_def).collect(),
            Err(_) => vec![value.clone()],
        };
        self.arena
            .charge_native(items.len().saturating_mul(size_of::<FormatArg>()))?;
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            self.spend_fuel()?;
            let item = self.unboxed(&item);
            let text = self.stringify(&item)?;
            self.arena.charge_native(text.len())?;
            out.push(FormatArg {
                value: self.format_value(&item)?,
                text,
                hash: self.hash_value(&item)?,
                class: self.java_class_of(&item),
            });
        }
        Ok(out)
    }

    fn format_value(&self, value: &RegValue) -> Result<FormatValue, ScriptError> {
        let date = |millis: i64, zone: &ZoneId| -> Result<FormatValue, ScriptError> {
            let fields = Local::at(millis, zone)?.fields(zone);
            Ok(FormatValue::Date(Box::new(fields), Some(millis)))
        };
        if value.is_null() {
            return Ok(FormatValue::Null);
        }
        if let Some(moment) = self.temporal_in(value) {
            let millis = moment
                .epoch()
                .map(|(seconds, nanos)| seconds * 1_000 + i64::from(nanos) / 1_000_000);
            let fields = super::temporal::shown_fields(&moment);
            if fields.year.is_none() && fields.ns_of_day.is_none() {
                return Ok(FormatValue::Other);
            }
            return Ok(FormatValue::Date(Box::new(fields), millis));
        }
        Ok(match value {
            RegValue::Bool(value) => FormatValue::Bool(*value),
            RegValue::I32(value) => FormatValue::Int(i64::from(*value), 32),
            RegValue::I64(value) => FormatValue::Int(*value, 64),
            RegValue::F32(_) => {
                // The digits of the float itself, not those of the wider number.
                let text = self.stringify(value)?;
                FormatValue::Real(text.parse().unwrap_or(f64::NAN))
            }
            RegValue::F64(value) => FormatValue::Real(*value),
            RegValue::UnsignedLong(value) => FormatValue::Big(BigInt::from(*value)),
            RegValue::Def(def) => match def.tag() {
                ValueTag::Bool => FormatValue::Bool(def.as_bool() == Some(true)),
                ValueTag::I32 => FormatValue::Int(i64::from(def.as_i32().unwrap_or(0)), 32),
                ValueTag::I64 => FormatValue::Int(def.as_i64().unwrap_or(0), 64),
                ValueTag::F64 => FormatValue::Real(def.as_f64().unwrap_or(f64::NAN)),
                ValueTag::Object => match self.arena.native(*def) {
                    Some(Native::Integer(value)) => FormatValue::Big(value.clone()),
                    Some(Native::Decimal(value)) => FormatValue::Decimal(value.clone()),
                    Some(Native::Date(millis)) => date(*millis, &ZoneId::system_default())?,
                    Some(Native::Calendar(calendar)) => date(calendar.millis(), &calendar.zone)?,
                    _ => FormatValue::Other,
                },
                _ => FormatValue::Other,
            },
            _ => FormatValue::Other,
        })
    }

    fn locale_arg(&self, args: &[RegValue], at: usize) -> Result<Option<Locale>, ScriptError> {
        match args.get(at) {
            None => Ok(None),
            Some(value) => match self.native_of(value) {
                Some(Native::Locale(locale)) => Ok(Some(locale.clone())),
                _ => Err(ScriptError::TypeError),
            },
        }
    }

    fn date_arg(&self, args: &[RegValue], at: usize) -> Result<i64, ScriptError> {
        match self.native_of(arg_at(args, at)?) {
            Some(Native::Date(millis)) => Ok(*millis),
            Some(Native::Calendar(calendar)) => Ok(calendar.millis()),
            _ => self.long_arg(args, at),
        }
    }

    fn char_arg(&self, args: &[RegValue], at: usize) -> Result<char, ScriptError> {
        let value = arg_at(args, at)?;
        if let Ok(text) = self.exact_string(value) {
            return text.chars().next().ok_or(ScriptError::IllegalArgument);
        }
        u32::try_from(self.to_i32(value)?)
            .ok()
            .and_then(char::from_u32)
            .ok_or(ScriptError::IllegalArgument)
    }

    fn print_number(
        &mut self,
        format: &NumberFormat,
        value: &RegValue,
    ) -> Result<String, ScriptError> {
        let plain = match value {
            RegValue::Def(def) => match self.arena.native(*def) {
                Some(Native::Decimal(value)) => return format.print_decimal(value),
                Some(Native::Integer(value)) => {
                    return format.print_decimal(&BigDecimal::from(value.clone()));
                }
                _ => match def.tag() {
                    ValueTag::F64 => return format.print_real(self.to_f64(value)?),
                    ValueTag::I32 | ValueTag::I64 => self.to_i64(value)?,
                    _ => return Err(illegal("Cannot format given Object as a Number")),
                },
            },
            RegValue::F32(_) | RegValue::F64(_) => return format.print_real(self.to_f64(value)?),
            RegValue::I32(_) | RegValue::I64(_) => self.to_i64(value)?,
            _ => return Err(illegal("Cannot format given Object as a Number")),
        };
        format.print_decimal(&BigDecimal::from(BigInt::from(plain)))
    }

    pub(super) fn number_format_method(
        &mut self,
        receiver: &RegValue,
        format: &NumberFormat,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        let shown = |size: usize| RegValue::I32(i32::try_from(size).unwrap_or(i32::MAX));
        let text = match (method, args.len()) {
            ("format", 1) => self.print_number(format, &args[0])?,
            ("toPattern" | "toLocalizedPattern", 0) => format.pattern(),
            ("getPositivePrefix", 0) => format.prefix.clone(),
            ("getPositiveSuffix", 0) => format.suffix.clone(),
            ("getNegativePrefix", 0) => format.affixes(true).0,
            ("getNegativeSuffix", 0) => format.affixes(true).1,
            ("parse" | "parseObject", 1) => {
                let text = self.text_arg(args, 0)?;
                let value = format.read(&text).ok_or_else(|| {
                    java_error("parse_exception", format!("Unparseable number: \"{text}\""))
                })?;
                if format.parse_decimal {
                    return self.keep_decimal(value).map(Some);
                }
                let by = BigDecimal::from(BigInt::from(format.multiplier));
                let whole = value
                    .remainder(&by, crate::stdlib_big::MathContext::UNLIMITED)
                    .is_ok_and(|rest| rest.signum() == 0);
                if whole
                    && let Ok(number) = value
                        .divide_scale(&by, 0, RoundingMode::Down)
                        .and_then(|value| value.to_int(false))
                    && let Ok(number) = i64::try_from(&number)
                {
                    return Ok(Some(RegValue::I64(number)));
                }
                return Ok(Some(RegValue::F64(
                    value.to_f64() / f64::from(format.multiplier),
                )));
            }
            ("getGroupingSize", 0) => return Ok(Some(shown(format.grouping))),
            ("getMultiplier", 0) => return Ok(Some(RegValue::I32(format.multiplier))),
            ("getMaximumFractionDigits", 0) => return Ok(Some(shown(format.fraction.1))),
            ("getMinimumFractionDigits", 0) => return Ok(Some(shown(format.fraction.0))),
            ("getMaximumIntegerDigits", 0) => return Ok(Some(shown(format.integer.1))),
            ("getMinimumIntegerDigits", 0) => return Ok(Some(shown(format.integer.0))),
            ("isGroupingUsed", 0) => return Ok(Some(RegValue::Bool(format.grouping_used))),
            ("isParseIntegerOnly", 0) => return Ok(Some(RegValue::Bool(format.integer_only))),
            ("isParseBigDecimal", 0) => return Ok(Some(RegValue::Bool(format.parse_decimal))),
            ("isDecimalSeparatorAlwaysShown", 0) => {
                return Ok(Some(RegValue::Bool(format.always_point)));
            }
            ("getRoundingMode", 0) => {
                return self
                    .native(Native::Constant("RoundingMode", format.rounding.name()))
                    .map(Some);
            }
            ("getDecimalFormatSymbols", 0) => {
                return self
                    .native(Native::Symbols(Box::new(format.symbols.clone())))
                    .map(Some);
            }
            ("clone", 0) => {
                return self
                    .native(Native::NumberFormat(Box::new(format.clone())))
                    .map(Some);
            }
            _ => return self.change_number_format(receiver, format, method, args),
        };
        self.alloc_str_value(&text).map(Some)
    }

    fn change_number_format(
        &mut self,
        receiver: &RegValue,
        format: &NumberFormat,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        if args.len() != 1 {
            return Ok(None);
        }
        let mut format = format.clone();
        let digits = |own: &Self| own.int_arg(args, 0).map(|value| value.max(0) as usize);
        match method {
            "applyPattern" | "applyLocalizedPattern" => format.apply(&self.text_arg(args, 0)?)?,
            "setPositivePrefix" => format.prefix = self.text_arg(args, 0)?,
            "setPositiveSuffix" => format.suffix = self.text_arg(args, 0)?,
            "setNegativePrefix" => {
                let (_, suffix) = format.affixes(true);
                format.negative = Some((self.text_arg(args, 0)?, suffix));
            }
            "setNegativeSuffix" => {
                let (prefix, _) = format.affixes(true);
                format.negative = Some((prefix, self.text_arg(args, 0)?));
            }
            "setGroupingSize" => format.grouping = digits(self)?,
            "setGroupingUsed" => format.grouping_used = self.to_bool(&args[0])?,
            "setMultiplier" => format.multiplier = self.int_arg(args, 0)?,
            "setMaximumFractionDigits" => {
                let to = digits(self)?;
                format.fraction = (format.fraction.0.min(to), to);
            }
            "setMinimumFractionDigits" => {
                let to = digits(self)?.min(340);
                format.fraction = (to, format.fraction.1.max(to));
            }
            "setMaximumIntegerDigits" => {
                let to = digits(self)?;
                format.integer = (format.integer.0.min(to), to);
            }
            "setMinimumIntegerDigits" => {
                let to = digits(self)?.min(309);
                format.integer = (to, format.integer.1.max(to));
            }
            "setParseIntegerOnly" => format.integer_only = self.to_bool(&args[0])?,
            "setParseBigDecimal" => format.parse_decimal = self.to_bool(&args[0])?,
            "setDecimalSeparatorAlwaysShown" => format.always_point = self.to_bool(&args[0])?,
            "setRoundingMode" => format.rounding = self.rounding_arg(args, 0)?,
            "setDecimalFormatSymbols" => match self.native_of(&args[0]) {
                Some(Native::Symbols(symbols)) => format.symbols = (**symbols).clone(),
                _ => return Err(ScriptError::TypeError),
            },
            _ => return Ok(None),
        }
        if let Some(Native::NumberFormat(own)) = self.native_mut(receiver) {
            **own = format;
        }
        Ok(Some(RegValue::Null))
    }

    pub(super) fn symbols_method(
        &mut self,
        receiver: &RegValue,
        symbols: &Symbols,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        let ch = |value: char| Ok(Some(RegValue::I32(value as i32)));
        if args.is_empty() {
            let text = match method {
                "getDecimalSeparator" => return ch(symbols.decimal),
                "getGroupingSeparator" => return ch(symbols.grouping),
                "getMinusSign" => return ch(symbols.minus),
                "getPercent" => return ch(symbols.percent),
                "getPerMill" => return ch(symbols.per_mill),
                "getZeroDigit" => return ch(symbols.zero),
                "getDigit" => return ch(symbols.digit),
                "getPatternSeparator" => return ch(symbols.separator),
                "getMonetaryDecimalSeparator" => return ch(symbols.monetary),
                "getExponentSeparator" => &symbols.exponent,
                "getInfinity" => &symbols.infinity,
                "getNaN" => &symbols.nan,
                "getCurrencySymbol" => &symbols.currency,
                "getInternationalCurrencySymbol" => &symbols.code,
                "clone" => {
                    return self
                        .native(Native::Symbols(Box::new(symbols.clone())))
                        .map(Some);
                }
                _ => return Ok(None),
            };
            return self.alloc_str_value(text).map(Some);
        }
        let mut symbols = symbols.clone();
        match method {
            "setDecimalSeparator" => symbols.decimal = self.char_arg(args, 0)?,
            "setGroupingSeparator" => symbols.grouping = self.char_arg(args, 0)?,
            "setMinusSign" => symbols.minus = self.char_arg(args, 0)?,
            "setPercent" => symbols.percent = self.char_arg(args, 0)?,
            "setPerMill" => symbols.per_mill = self.char_arg(args, 0)?,
            "setZeroDigit" => symbols.zero = self.char_arg(args, 0)?,
            "setDigit" => symbols.digit = self.char_arg(args, 0)?,
            "setPatternSeparator" => symbols.separator = self.char_arg(args, 0)?,
            "setMonetaryDecimalSeparator" => symbols.monetary = self.char_arg(args, 0)?,
            "setExponentSeparator" => symbols.exponent = self.text_arg(args, 0)?,
            "setInfinity" => symbols.infinity = self.text_arg(args, 0)?,
            "setNaN" => symbols.nan = self.text_arg(args, 0)?,
            "setCurrencySymbol" => symbols.currency = self.text_arg(args, 0)?,
            "setInternationalCurrencySymbol" => symbols.code = self.text_arg(args, 0)?,
            _ => return Ok(None),
        }
        if let Some(Native::Symbols(own)) = self.native_mut(receiver) {
            **own = symbols;
        }
        Ok(Some(RegValue::Null))
    }

    pub(super) fn date_format_method(
        &mut self,
        receiver: &RegValue,
        format: &DateFormat,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        let mut changed = format.clone();
        match (method, args.len()) {
            ("format", 1) => {
                let known = matches!(
                    self.native_of(&args[0]),
                    Some(Native::Date(_) | Native::Calendar(_))
                ) || self.to_i64(&args[0]).is_ok();
                if !known {
                    return Err(illegal("Cannot format given Object as a Date"));
                }
                let millis = self.date_arg(args, 0)?;
                let text = format.print(millis)?;
                return self.alloc_str_value(&text).map(Some);
            }
            ("parse" | "parseObject", 1) => {
                let text = self.text_arg(args, 0)?;
                let millis = format.read(&text)?;
                return self.native(Native::Date(millis)).map(Some);
            }
            ("toPattern" | "toLocalizedPattern", 0) => {
                return self.alloc_str_value(&format.pattern).map(Some);
            }
            ("getTimeZone", 0) => {
                return self.native(Native::TimeZone(format.zone.clone())).map(Some);
            }
            ("isLenient", 0) => return Ok(Some(RegValue::Bool(format.lenient))),
            ("clone", 0) => {
                return self
                    .native(Native::DateFormat(Box::new(format.clone())))
                    .map(Some);
            }
            ("setTimeZone", 1) => changed.zone = self.zone_arg(args, 0)?,
            ("setLenient", 1) => changed.lenient = self.to_bool(&args[0])?,
            ("applyPattern" | "applyLocalizedPattern", 1) => {
                changed.pattern = self.text_arg(args, 0)?;
                pieces(&changed.pattern)?;
            }
            _ => return Ok(None),
        }
        if let Some(Native::DateFormat(own)) = self.native_mut(receiver) {
            **own = changed;
        }
        Ok(Some(RegValue::Null))
    }

    pub(super) fn date_method(
        &mut self,
        receiver: &RegValue,
        millis: i64,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        Ok(Some(match (method, args.len()) {
            ("getTime", 0) => RegValue::I64(millis),
            ("setTime", 1) => {
                let to = self.long_arg(args, 0)?;
                if let Some(Native::Date(own)) = self.native_mut(receiver) {
                    *own = to;
                }
                RegValue::Null
            }
            ("after", 1) => RegValue::Bool(millis > self.date_arg(args, 0)?),
            ("before", 1) => RegValue::Bool(millis < self.date_arg(args, 0)?),
            ("compareTo", 1) => RegValue::I32(millis.cmp(&self.date_arg(args, 0)?) as i32),
            ("equals", 1) => RegValue::Bool(matches!(
                self.native_of(&args[0]),
                Some(Native::Date(other)) if *other == millis
            )),
            ("toInstant", 0) => {
                return self
                    .native(Native::Temporal(Temporal::Instant(
                        millis.div_euclid(1_000),
                        millis.rem_euclid(1_000) as i32 * 1_000_000,
                    )))
                    .map(Some);
            }
            ("toString", 0) => self.alloc_str_value(&date_text(millis))?,
            ("hashCode", 0) => RegValue::I32((millis ^ (millis >> 32)) as i32),
            ("clone", 0) => return self.native(Native::Date(millis)).map(Some),
            _ => return Ok(None),
        }))
    }

    pub(super) fn calendar_method(
        &mut self,
        receiver: &RegValue,
        calendar: &Calendar,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        let mut changed = calendar.clone();
        changed.settle()?;
        let field = |own: &Self| own.int_arg(args, 0);
        let found = match (method, args.len()) {
            ("get", 1) => RegValue::I32(changed.get(field(self)?)?),
            ("getTimeInMillis", 0) => RegValue::I64(changed.millis),
            ("getTime", 0) => self.native(Native::Date(changed.millis))?,
            ("getTimeZone", 0) => self.native(Native::TimeZone(changed.zone.clone()))?,
            ("toInstant", 0) => self.native(Native::Temporal(Temporal::Instant(
                changed.millis.div_euclid(1_000),
                changed.millis.rem_euclid(1_000) as i32 * 1_000_000,
            )))?,
            ("toZonedDateTime", 0) => {
                let moment = at_instant(
                    changed.millis.div_euclid(1_000),
                    changed.millis.rem_euclid(1_000) as i32 * 1_000_000,
                    &changed.zone,
                )?;
                self.native(Native::Temporal(moment))?
            }
            ("getFirstDayOfWeek", 0) => RegValue::I32(changed.first_day),
            ("getMinimalDaysInFirstWeek", 0) => RegValue::I32(changed.minimal_days),
            ("getActualMaximum", 1) => RegValue::I32(changed.range(field(self)?)?.1 as i32),
            ("getActualMinimum", 1) => RegValue::I32(changed.range(field(self)?)?.0 as i32),
            ("getMinimum" | "getGreatestMinimum" | "getLeastMaximum" | "getMaximum", 1) => {
                let range = general_range(field(self)?).ok_or(ScriptError::IndexOutOfBounds)?;
                RegValue::I32(match method {
                    "getMinimum" => range[0],
                    "getGreatestMinimum" => range[1],
                    "getLeastMaximum" => range[2],
                    _ => range[3],
                })
            }
            ("getWeekYear", 0) => {
                let (week, month) = (changed.get(3)?, changed.get(2)?);
                let year = changed.get(1)?;
                RegValue::I32(match (week, month) {
                    (1, 11) => year + 1,
                    (52.., 0) => year - 1,
                    _ => year,
                })
            }
            ("getWeeksInWeekYear", 0) => RegValue::I32(changed.range(3)?.1 as i32),
            ("isWeekDateSupported", 0) => RegValue::Bool(true),
            ("isLenient", 0) => RegValue::Bool(changed.lenient),
            ("isSet", 1) => RegValue::Bool(true),
            ("isLeapYear", 1) => RegValue::Bool(is_leap_year(i64::from(field(self)?))),
            ("getCalendarType", 0) => self.alloc_str_value("gregory")?,
            ("getDisplayName", 3) => {
                let value = changed.get(field(self)?)?;
                let long = self.int_arg(args, 1)? & 0x7fff == 2;
                let name = match field(self)? {
                    2 => MONTH_NAMES[value as usize],
                    7 => WEEKDAYS[(value + 5) as usize % 7],
                    9 => {
                        let text = if value == 0 { "AM" } else { "PM" };
                        return self.alloc_str_value(text).map(Some);
                    }
                    0 => {
                        let text = if value == 0 { "BC" } else { "AD" };
                        return self.alloc_str_value(text).map(Some);
                    }
                    _ => return Ok(Some(RegValue::Null)),
                };
                let end = if long { name.len() } else { 3 };
                let text = format!("{}{}", &name[..1], name[1..end].to_lowercase());
                self.alloc_str_value(&text)?
            }
            ("after" | "before" | "compareTo" | "equals", 1) => {
                let other = match self.native_of(&args[0]) {
                    Some(Native::Calendar(other)) => other.millis(),
                    _ if method == "compareTo" => return Err(ScriptError::TypeError),
                    _ => return Ok(Some(RegValue::Bool(false))),
                };
                let order = changed.millis.cmp(&other);
                match method {
                    "after" => RegValue::Bool(order.is_gt()),
                    "before" => RegValue::Bool(order.is_lt()),
                    "equals" => RegValue::Bool(order.is_eq()),
                    _ => RegValue::I32(order as i32),
                }
            }
            ("clone", 0) => self.native(Native::Calendar(Box::new(changed.clone())))?,
            _ => return self.change_calendar(receiver, calendar.clone(), method, args),
        };
        if let Some(Native::Calendar(own)) = self.native_mut(receiver) {
            **own = changed;
        }
        Ok(Some(found))
    }

    fn change_calendar(
        &mut self,
        receiver: &RegValue,
        mut calendar: Calendar,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        match (method, args.len()) {
            ("set", 2) => {
                let to = i64::from(self.int_arg(args, 1)?);
                calendar.set(self.int_arg(args, 0)?, to)?;
            }
            ("set", 3 | 5 | 6) => {
                for (field, at) in [1, 2, 5, 11, 12, 13].into_iter().zip(0..args.len()) {
                    calendar.set(field, i64::from(self.int_arg(args, at)?))?;
                }
            }
            ("add", 2) => {
                let by = i64::from(self.int_arg(args, 1)?);
                calendar.add(self.int_arg(args, 0)?, by)?;
            }
            ("roll", 2) => {
                calendar.settle()?;
                let field = self.int_arg(args, 0)?;
                let by = i64::from(self.int_arg(args, 1)?);
                let (least, most) = calendar.range(field)?;
                let now = i64::from(calendar.get(field)?);
                let to = least + (now - least + by).rem_euclid(most - least + 1);
                if matches!(field, 1 | 2) {
                    let by = if field == 1 { by } else { to - now };
                    calendar.add(field, by)?;
                } else {
                    calendar.set(field, to)?;
                    calendar.settle()?;
                }
            }
            ("clear", 0) => {
                calendar.pending = Some(Raw::start(1970));
                calendar.fresh = true;
            }
            ("clear", 1) => {
                let field = self.int_arg(args, 0)?;
                let to = match field {
                    1 => 1970,
                    5 | 6 => 1,
                    _ => 0,
                };
                calendar.set(field, to)?;
            }
            ("setTime" | "setTimeInMillis", 1) => {
                calendar.pending = None;
                calendar.millis = self.date_arg(args, 0)?;
            }
            ("setTimeZone", 1) => {
                calendar.zone = self.zone_arg(args, 0)?;
            }
            ("setFirstDayOfWeek", 1) => calendar.first_day = self.int_arg(args, 0)?,
            ("setMinimalDaysInFirstWeek", 1) => calendar.minimal_days = self.int_arg(args, 0)?,
            ("setLenient", 1) => calendar.lenient = self.to_bool(&args[0])?,
            ("setWeekDate", 3) => {
                let year = i64::from(self.int_arg(args, 0)?);
                let (week, weekday) = (self.int_arg(args, 1)?, self.int_arg(args, 2)?);
                calendar.settle()?;
                let mut raw = calendar.raw()?;
                (raw.year, raw.month, raw.day) = (year, 0, 4);
                calendar.pending = Some(raw);
                calendar.set(3, i64::from(week))?;
                calendar.settle()?;
                calendar.set(7, i64::from(weekday))?;
            }
            _ => return Ok(None),
        }
        if let Some(Native::Calendar(own)) = self.native_mut(receiver) {
            **own = calendar;
        }
        Ok(Some(RegValue::Null))
    }

    pub(super) fn time_zone_method(
        &mut self,
        zone: &ZoneId,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        let year = Local::at(now(), zone)?.date().0;
        let seconds = |month: u32| days_from_civil(year, month, 1) * 86_400;
        let offset = |at: i64| -> Result<i32, ScriptError> {
            Ok(zone
                .offset_at(&Instant::of_epoch_second(at)?)?
                .get_total_seconds()
                * 1_000)
        };
        let daylight = zone.is_daylight(seconds(1)) || zone.is_daylight(seconds(7));
        let raw = if zone.is_daylight(seconds(1)) {
            offset(seconds(7))?
        } else {
            offset(seconds(1))?
        };
        Ok(Some(match (method, args.len()) {
            ("getID", 0) => self.alloc_str_value(zone.id())?,
            ("getRawOffset", 0) => RegValue::I32(raw),
            ("getOffset", 1) => RegValue::I32(offset(self.long_arg(args, 0)?.div_euclid(1_000))?),
            ("getOffset", 6) => {
                let day = days_from_civil(
                    i64::from(self.int_arg(args, 1)?),
                    self.int_arg(args, 2)?.clamp(0, 11) as u32 + 1,
                    self.int_arg(args, 3)?.clamp(1, 31) as u32,
                );
                let at = day * 86_400 + i64::from(self.int_arg(args, 5)?) / 1_000
                    - i64::from(raw) / 1_000;
                RegValue::I32(offset(at)?)
            }
            ("useDaylightTime" | "observesDaylightTime", 0) => RegValue::Bool(daylight),
            ("getDSTSavings", 0) => RegValue::I32(if daylight { 3_600_000 } else { 0 }),
            ("inDaylightTime", 1) => {
                RegValue::Bool(zone.is_daylight(self.date_arg(args, 0)?.div_euclid(1_000)))
            }
            ("hasSameRules", 1) => {
                let other = self.zone_arg(args, 0)?;
                RegValue::Bool(other.same_rules(zone))
            }
            ("toZoneId", 0) => {
                return self
                    .native(Native::Temporal(Temporal::Zone(zone.clone())))
                    .map(Some);
            }
            ("clone", 0) => return self.native(Native::TimeZone(zone.clone())).map(Some),
            ("getDisplayName", 0 | 1) => {
                let name = zone_name(zone, false, true)?;
                self.alloc_str_value(&name)?
            }
            ("getDisplayName", 2 | 3) => {
                let daylight = self.to_bool(&args[0])?;
                let long = self.int_arg(args, 1)? == 1;
                let name = zone_name(zone, daylight, long)?;
                self.alloc_str_value(&name)?
            }
            _ => return Ok(None),
        }))
    }

    pub(super) fn text_static(&mut self, owner: &str, method: &str, args: &[RegValue]) -> Found {
        let count = args.len();
        let made = match (owner, method) {
            ("NumberFormat" | "DecimalFormat", _) => {
                let locale = self.locale_arg(args, 0)?;
                let country = locale.as_ref().map_or("", |locale| locale.country.as_str());
                let after = matches!(country, "DE" | "FR" | "IT" | "ES" | "PT" | "AT" | "FI");
                let pattern = match method {
                    "getInstance" | "getNumberInstance" => "#,##0.###",
                    "getIntegerInstance" => "#,##0",
                    "getPercentInstance" if country == "FR" => "#,##0\u{202f}%",
                    "getPercentInstance" if matches!(country, "DE" | "ES" | "AT" | "FI") => {
                        "#,##0\u{a0}%"
                    }
                    "getPercentInstance" => "#,##0%",
                    "getCurrencyInstance"
                        if locale
                            .as_ref()
                            .is_some_and(|locale| locale.language.is_empty()) =>
                    {
                        "¤\u{a0}#,##0.00"
                    }
                    "getCurrencyInstance" if country == "JP" => "¤#,##0",
                    "getCurrencyInstance" if after => "#,##0.00\u{a0}¤",
                    "getCurrencyInstance" => "¤#,##0.00",
                    _ => return Ok(None),
                };
                let mut format = NumberFormat::new(pattern, Symbols::of(locale.as_ref()))?;
                format.integer_only = method == "getIntegerInstance";
                Native::NumberFormat(Box::new(format))
            }
            ("DecimalFormatSymbols", "getInstance") => {
                let locale = self.locale_arg(args, 0)?;
                Native::Symbols(Box::new(Symbols::of(locale.as_ref())))
            }
            ("DateFormat" | "SimpleDateFormat", _) => {
                let date = [
                    "EEEE, MMMM d, yyyy",
                    "MMMM d, yyyy",
                    "MMM d, yyyy",
                    "M/d/yy",
                ];
                let time = [
                    "h:mm:ss\u{202f}a zzzz",
                    "h:mm:ss\u{202f}a z",
                    "h:mm:ss\u{202f}a",
                    "h:mm\u{202f}a",
                ];
                let style = |own: &Self, at: usize| -> Result<usize, ScriptError> {
                    if at >= count {
                        return Ok(2);
                    }
                    usize::try_from(own.int_arg(args, at)?)
                        .ok()
                        .filter(|style| *style < 4)
                        .ok_or(ScriptError::IllegalArgument)
                };
                let pattern = match method {
                    "getDateInstance" => date[style(self, 0)?].to_owned(),
                    "getTimeInstance" => time[style(self, 0)?].to_owned(),
                    "getDateTimeInstance" | "getInstance" => {
                        let (date_style, time_style) = if method == "getInstance" {
                            (3, 3)
                        } else {
                            (style(self, 0)?, style(self, 1)?)
                        };
                        let join = if date_style < 2 { " 'at' " } else { ", " };
                        format!("{}{join}{}", date[date_style], time[time_style])
                    }
                    _ => return Ok(None),
                };
                Native::DateFormat(Box::new(DateFormat::new(&pattern)?))
            }
            ("Calendar" | "GregorianCalendar", "getInstance") => {
                let zone = if count > 0 {
                    self.zone_arg(args, 0)?
                } else {
                    ZoneId::system_default()
                };
                let mut calendar = Calendar::new(now(), zone);
                if let Some(locale) = self.locale_arg(args, 1)? {
                    let (first, minimal) = locale.week();
                    (calendar.first_day, calendar.minimal_days) = (first % 7 + 1, minimal);
                }
                Native::Calendar(Box::new(calendar))
            }
            ("GregorianCalendar", "from") => {
                let value = self.temporal_arg(args, 0)?;
                let (seconds, nanos) = value.epoch().ok_or(ScriptError::TypeError)?;
                let zone = value.zone().ok_or(ScriptError::TypeError)?;
                let millis = seconds * 1_000 + i64::from(nanos) / 1_000_000;
                let mut calendar = Calendar::new(millis, zone);
                (calendar.first_day, calendar.minimal_days) = (2, 4);
                Native::Calendar(Box::new(calendar))
            }
            ("Calendar", "getAvailableCalendarTypes") => {
                let mut names = Vec::new();
                for name in ["gregory", "buddhist", "japanese"] {
                    names.push(self.arena.alloc_str(name)?);
                }
                return self.list_from_items(names).map(Some);
            }
            ("Date", "from") => {
                let (seconds, nanos) = self
                    .temporal_arg(args, 0)?
                    .epoch()
                    .ok_or(ScriptError::TypeError)?;
                Native::Date(seconds * 1_000 + i64::from(nanos) / 1_000_000)
            }
            ("TimeZone", "getTimeZone") => Native::TimeZone(match self.temporal_in(&args[0]) {
                Some(zone) => zone.zone().ok_or(ScriptError::TypeError)?,
                None => time_zone(&self.text_arg(args, 0)?)?,
            }),
            ("TimeZone", "getDefault") => Native::TimeZone(ZoneId::system_default()),
            ("TimeZone", "getAvailableIDs") => {
                let ids = ZoneId::available_zone_ids();
                let wanted = if count == 1 {
                    Some(self.int_arg(args, 0)?)
                } else {
                    None
                };
                let mut found = Vec::new();
                for id in ids {
                    self.spend_fuel()?;
                    if let Some(raw) = wanted {
                        let zone = ZoneId::of(&id)?;
                        let start = Instant::of_epoch_second(1_704_067_200)?;
                        if zone.offset_at(&start)?.get_total_seconds() * 1_000 != raw {
                            continue;
                        }
                    }
                    found.push(self.arena.alloc_str(&id)?);
                }
                return self.list_from_items(found).map(Some);
            }
            _ => return Ok(None),
        };
        self.native(made).map(Some)
    }

    pub(super) fn new_text(&mut self, class: &str, args: &[RegValue]) -> Found {
        let count = args.len();
        let made = match class {
            "DecimalFormat" => {
                let pattern = if count > 0 {
                    self.text_arg(args, 0)?
                } else {
                    "#,##0.###".to_owned()
                };
                let symbols = match args.get(1).and_then(|value| self.native_of(value)) {
                    Some(Native::Symbols(symbols)) => (**symbols).clone(),
                    Some(_) => return Err(ScriptError::TypeError),
                    None => Symbols::of(None),
                };
                Native::NumberFormat(Box::new(NumberFormat::new(&pattern, symbols)?))
            }
            "DecimalFormatSymbols" => {
                let locale = self.locale_arg(args, 0)?;
                Native::Symbols(Box::new(Symbols::of(locale.as_ref())))
            }
            "SimpleDateFormat" => {
                let pattern = if count > 0 {
                    self.text_arg(args, 0)?
                } else {
                    "M/d/yy, h:mm\u{202f}a".to_owned()
                };
                Native::DateFormat(Box::new(DateFormat::new(&pattern)?))
            }
            "Date" => Native::Date(if count > 0 {
                self.long_arg(args, 0)?
            } else {
                now()
            }),
            "GregorianCalendar" => {
                if count > 0 && self.temporal_in(&args[0]).is_some() {
                    return self.text_static("Calendar", "getInstance", args);
                }
                let mut calendar = Calendar::new(now(), ZoneId::system_default());
                if count > 0 {
                    let mut raw = Raw::start(i64::from(self.int_arg(args, 0)?));
                    raw.month = i64::from(self.int_arg(args, 1)?);
                    raw.day = i64::from(self.int_arg(args, 2)?);
                    if count > 3 {
                        raw.hour = i64::from(self.int_arg(args, 3)?);
                        raw.minute = i64::from(self.int_arg(args, 4)?);
                    }
                    if count > 5 {
                        raw.second = i64::from(self.int_arg(args, 5)?);
                    }
                    calendar.pending = Some(raw);
                    calendar.fresh = true;
                }
                Native::Calendar(Box::new(calendar))
            }
            _ => return Ok(None),
        };
        self.native(made).map(Some)
    }
}
