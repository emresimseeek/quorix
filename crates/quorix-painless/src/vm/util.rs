//! Classes of `java.util` that hold state: `Random`, `BitSet`, `StringTokenizer`, `Base64`, `UUID`,
//! `Locale` and the summary statistics, and the static members of `java.lang`.

use std::fmt;

use super::ext::{Found, Native, NativeFunction, illegal, java_error};
use super::*;

/// `java.util.Random`: the linear congruential generator that its documentation fixes.
#[derive(Clone)]
pub(crate) struct JavaRandom {
    seed: u64,
    gaussian: Option<f64>,
}

const RANDOM_MASK: u64 = (1 << 48) - 1;

impl JavaRandom {
    pub(crate) fn new(seed: i64) -> Self {
        Self {
            seed: (seed as u64 ^ 0x0005_DEEC_E66D) & RANDOM_MASK,
            gaussian: None,
        }
    }

    fn next(&mut self, bits: u32) -> i32 {
        self.seed = self.seed.wrapping_mul(0x0005_DEEC_E66D).wrapping_add(0xB) & RANDOM_MASK;
        ((self.seed as i64) >> (48 - bits)) as i32
    }

    pub(crate) fn next_below(&mut self, bound: i32) -> Result<i32, ScriptError> {
        if bound <= 0 {
            return Err(illegal("bound must be positive"));
        }
        let mut value = self.next(31);
        let mask = bound - 1;
        if bound & mask == 0 {
            return Ok(((i64::from(bound) * i64::from(value)) >> 31) as i32);
        }
        loop {
            let rest = value % bound;
            if value.wrapping_sub(rest).wrapping_add(mask) >= 0 {
                return Ok(rest);
            }
            value = self.next(31);
        }
    }

    fn next_long(&mut self) -> i64 {
        (i64::from(self.next(32)) << 32).wrapping_add(i64::from(self.next(32)))
    }

    fn next_double(&mut self) -> f64 {
        let high = i64::from(self.next(26)) << 27;
        (high + i64::from(self.next(27))) as f64 * f64::EPSILON / 2.0
    }

    fn next_gaussian(&mut self) -> f64 {
        if let Some(value) = self.gaussian.take() {
            return value;
        }
        loop {
            let left = 2.0 * self.next_double() - 1.0;
            let right = 2.0 * self.next_double() - 1.0;
            let square = left * left + right * right;
            if square < 1.0 && square != 0.0 {
                let factor = (-2.0 * java_log(square) / square).sqrt();
                self.gaussian = Some(right * factor);
                return left * factor;
            }
        }
    }
}

/// Codes of three letters for the common languages and countries.
const ISO3_LANGUAGES: [(&str, &str); 22] = [
    ("en", "eng"),
    ("de", "deu"),
    ("fr", "fra"),
    ("es", "spa"),
    ("it", "ita"),
    ("pt", "por"),
    ("nl", "nld"),
    ("tr", "tur"),
    ("ru", "rus"),
    ("uk", "ukr"),
    ("pl", "pol"),
    ("cs", "ces"),
    ("sv", "swe"),
    ("da", "dan"),
    ("fi", "fin"),
    ("nb", "nob"),
    ("el", "ell"),
    ("ar", "ara"),
    ("hi", "hin"),
    ("ja", "jpn"),
    ("ko", "kor"),
    ("zh", "zho"),
];
const ISO3_COUNTRIES: [(&str, &str); 24] = [
    ("US", "USA"),
    ("GB", "GBR"),
    ("CA", "CAN"),
    ("DE", "DEU"),
    ("AT", "AUT"),
    ("CH", "CHE"),
    ("FR", "FRA"),
    ("BE", "BEL"),
    ("ES", "ESP"),
    ("IT", "ITA"),
    ("PT", "PRT"),
    ("BR", "BRA"),
    ("NL", "NLD"),
    ("TR", "TUR"),
    ("RU", "RUS"),
    ("PL", "POL"),
    ("SE", "SWE"),
    ("DK", "DNK"),
    ("FI", "FIN"),
    ("JP", "JPN"),
    ("KR", "KOR"),
    ("CN", "CHN"),
    ("TW", "TWN"),
    ("IN", "IND"),
];

fn iso3(code: &str, known: &[(&str, &str)], what: &str) -> Result<String, ScriptError> {
    if code.is_empty() {
        return Ok(String::new());
    }
    known
        .iter()
        .find(|(short, _)| *short == code)
        .map(|(_, long)| (*long).to_owned())
        .ok_or_else(|| {
            super::ext::java_error(
                "missing_resource_exception",
                format!("Couldn't find 3-letter {what} code for {code}"),
            )
        })
}

/// `StrictMath.log` of a number between 0 and 1. The logarithm of the platform may differ in the
/// last digit.
fn java_log(value: f64) -> f64 {
    const LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);
    const LN2_LO: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);
    const LG: [f64; 7] = [
        f64::from_bits(0x3FE5_5555_5555_5593),
        f64::from_bits(0x3FD9_9999_9997_FA04),
        f64::from_bits(0x3FD2_4924_9422_9359),
        f64::from_bits(0x3FCC_71C5_1D8E_78AF),
        f64::from_bits(0x3FC7_4664_96CB_03DE),
        f64::from_bits(0x3FC3_9A09_D078_C69F),
        f64::from_bits(0x3FC2_F112_DF3E_5244),
    ];
    let mut value = value;
    let mut power = 0_i32;
    if value < f64::MIN_POSITIVE {
        power -= 54;
        value *= 18_014_398_509_481_984.0;
    }
    let bits = value.to_bits();
    let high = (bits >> 32) as i32;
    power += (high >> 20) - 1_023;
    let high = high & 0x000F_FFFF;
    let step = (high + 0x9_5F64) & 0x10_0000;
    // The number between sqrt(1/2) and sqrt(2).
    let top = (high | (step ^ 0x3FF0_0000)) as u32;
    let value = f64::from_bits(u64::from(top) << 32 | bits & 0xFFFF_FFFF);
    power += step >> 20;
    let whole = f64::from(power);
    let f = value - 1.0;
    if 0x000F_FFFF & (2 + high) < 3 {
        if f == 0.0 {
            return if power == 0 {
                0.0
            } else {
                whole * LN2_HI + whole * LN2_LO
            };
        }
        let rest = f * f * (0.5 - 0.333_333_333_333_333_3 * f);
        return if power == 0 {
            f - rest
        } else {
            whole * LN2_HI - ((rest - whole * LN2_LO) - f)
        };
    }
    let s = f / (2.0 + f);
    let z = s * s;
    let w = z * z;
    let even = w * (LG[1] + w * (LG[3] + w * LG[5]));
    let odd = z * (LG[0] + w * (LG[2] + w * (LG[4] + w * LG[6])));
    let rest = odd + even;
    if (high - 0x6_147A) | (0x6_B851 - high) > 0 {
        let half = 0.5 * f * f;
        if power == 0 {
            f - (half - s * (half + rest))
        } else {
            whole * LN2_HI - ((half - (s * (half + rest) + whole * LN2_LO)) - f)
        }
    } else if power == 0 {
        f - s * (f - rest)
    } else {
        whole * LN2_HI - ((s * (f - rest) - whole * LN2_LO) - f)
    }
}

/// Greatest bit of a [`Bits`] that a script may set.
const MAX_BIT: usize = 8 * 1024 * 1024;

#[derive(Clone, Default)]
pub(crate) struct Bits(Vec<u64>);

impl PartialEq for Bits {
    fn eq(&self, other: &Self) -> bool {
        let len = self.0.len().max(other.0.len());
        (0..len).all(|at| self.word(at) == other.word(at))
    }
}

impl Bits {
    fn word(&self, at: usize) -> u64 {
        self.0.get(at).copied().unwrap_or(0)
    }

    fn get(&self, bit: usize) -> bool {
        self.word(bit / 64) >> (bit % 64) & 1 == 1
    }

    fn set(&mut self, bit: usize, on: bool) {
        if bit / 64 >= self.0.len() {
            if !on {
                return;
            }
            self.0.resize(bit / 64 + 1, 0);
        }
        let mask = 1 << (bit % 64);
        if on {
            self.0[bit / 64] |= mask;
        } else {
            self.0[bit / 64] &= !mask;
        }
    }

    fn len(&self) -> usize {
        self.0
            .iter()
            .rposition(|word| *word != 0)
            .map_or(0, |at| at * 64 + 64 - self.0[at].leading_zeros() as usize)
    }

    pub(crate) fn hash_code(&self) -> i32 {
        let mut hash = 1234_u64;
        for (at, word) in self.0.iter().enumerate().rev() {
            hash ^= word.wrapping_mul(at as u64 + 1);
        }
        ((hash >> 32) ^ hash) as i32
    }
}

impl fmt::Display for Bits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("{")?;
        let mut first = true;
        for bit in (0..self.len()).filter(|bit| self.get(*bit)) {
            if !first {
                f.write_str(", ")?;
            }
            first = false;
            write!(f, "{bit}")?;
        }
        f.write_str("}")
    }
}

#[derive(Clone)]
pub(crate) struct Joiner {
    separator: String,
    prefix: String,
    suffix: String,
    /// The joined parts, once there is one.
    joined: Option<String>,
    empty: Option<String>,
}

impl Joiner {
    pub(super) fn text(&self) -> String {
        match (&self.joined, &self.empty) {
            (Some(joined), _) => format!("{}{joined}{}", self.prefix, self.suffix),
            (None, Some(empty)) => empty.clone(),
            (None, None) => format!("{}{}", self.prefix, self.suffix),
        }
    }

    fn add(&mut self, part: &str) {
        match &mut self.joined {
            Some(joined) => {
                joined.push_str(&self.separator);
                joined.push_str(part);
            }
            None => self.joined = Some(part.to_owned()),
        }
    }
}

/// `java.util.StringTokenizer`.
#[derive(Clone)]
pub(crate) struct Tokens {
    text: Vec<char>,
    delimiters: String,
    keep: bool,
    at: usize,
}

impl Tokens {
    fn skip(&self) -> usize {
        let mut at = self.at;
        while !self.keep && at < self.text.len() && self.delimiters.contains(self.text[at]) {
            at += 1;
        }
        at
    }

    fn next(&mut self) -> Option<String> {
        let from = self.skip();
        if from >= self.text.len() {
            return None;
        }
        let mut to = from;
        while to < self.text.len() && !self.delimiters.contains(self.text[to]) {
            to += 1;
        }
        if self.keep && to == from {
            to += 1;
        }
        self.at = to;
        Some(self.text[from..to].iter().collect())
    }

    fn count(&self) -> i32 {
        let mut copy = self.clone();
        let mut count = 0;
        while copy.next().is_some() {
            count += 1;
        }
        count
    }
}

/// `IntSummaryStatistics`, `LongSummaryStatistics` (`i`, `l`) and `DoubleSummaryStatistics` (`d`).
#[derive(Clone)]
pub(crate) struct Stats {
    kind: char,
    count: i64,
    sum: f64,
    whole_sum: i64,
    min: f64,
    max: f64,
    whole_min: i64,
    whole_max: i64,
}

impl Stats {
    pub(crate) fn new(kind: char) -> Self {
        let (whole_min, whole_max) = if kind == 'i' {
            (i64::from(i32::MAX), i64::from(i32::MIN))
        } else {
            (i64::MAX, i64::MIN)
        };
        Self {
            kind,
            count: 0,
            sum: 0.0,
            whole_sum: 0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            whole_min,
            whole_max,
        }
    }

    pub(crate) fn class_name(&self) -> &'static str {
        match self.kind {
            'i' => "IntSummaryStatistics",
            'l' => "LongSummaryStatistics",
            _ => "DoubleSummaryStatistics",
        }
    }

    pub(crate) fn accept(&mut self, value: f64, whole: i64) {
        self.count += 1;
        self.sum += value;
        self.whole_sum = self.whole_sum.wrapping_add(whole);
        self.min = min_f64(self.min, value);
        self.max = max_f64(self.max, value);
        self.whole_min = self.whole_min.min(whole);
        self.whole_max = self.whole_max.max(whole);
    }

    fn combine(&mut self, other: &Self) {
        self.count += other.count;
        self.sum += other.sum;
        self.whole_sum = self.whole_sum.wrapping_add(other.whole_sum);
        self.min = min_f64(self.min, other.min);
        self.max = max_f64(self.max, other.max);
        self.whole_min = self.whole_min.min(other.whole_min);
        self.whole_max = self.whole_max.max(other.whole_max);
    }

    fn average(&self) -> f64 {
        match (self.count, self.kind) {
            (0, _) => 0.0,
            (count, 'd') => self.sum / count as f64,
            (count, _) => self.whole_sum as f64 / count as f64,
        }
    }
}

impl fmt::Display for Stats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let class = self.class_name();
        if self.kind == 'd' {
            return write!(
                f,
                "{class}{{count={}, sum={:.6}, min={:.6}, average={:.6}, max={:.6}}}",
                self.count,
                self.sum,
                self.min,
                self.average(),
                self.max
            );
        }
        write!(
            f,
            "{class}{{count={}, sum={}, min={}, average={:.6}, max={}}}",
            self.count,
            self.whole_sum,
            self.whole_min,
            self.average(),
            self.whole_max
        )
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Codec {
    encoder: bool,
    url: bool,
    mime: bool,
    padding: bool,
}

impl Codec {
    pub(crate) fn class_name(self) -> &'static str {
        if self.encoder {
            "Base64.Encoder"
        } else {
            "Base64.Decoder"
        }
    }
}

const ALPHABET: &[u8; 62] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

pub(crate) fn encode64(bytes: &[u8], url: bool, padding: bool) -> String {
    let (last, second_last) = if url { ('_', '-') } else { ('/', '+') };
    let digit = |value: u32| match value & 63 {
        63 => last,
        62 => second_last,
        value => ALPHABET[value as usize] as char,
    };
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let group = (u32::from(chunk[0]) << 16)
            | (u32::from(chunk.get(1).copied().unwrap_or(0)) << 8)
            | u32::from(chunk.get(2).copied().unwrap_or(0));
        for at in 0..4 {
            if at <= chunk.len() {
                out.push(digit(group >> (18 - 6 * at)));
            } else if padding {
                out.push('=');
            }
        }
    }
    out
}

pub(crate) fn decode64(text: &[u8], url: bool) -> Result<Vec<u8>, ScriptError> {
    let body = match text {
        [body @ .., b'=', b'='] if text.len().is_multiple_of(4) => body,
        [body @ .., b'='] if text.len().is_multiple_of(4) => body,
        _ => text,
    };
    let mut out = Vec::with_capacity(body.len() / 4 * 3 + 3);
    let (mut group, mut filled) = (0_u32, 0);
    for byte in body {
        let value = match (byte, url) {
            (b'+', false) | (b'-', true) => 62,
            (b'/', false) | (b'_', true) => 63,
            _ => ALPHABET
                .iter()
                .position(|digit| digit == byte)
                .ok_or_else(|| illegal(format!("Illegal base64 character {byte:x}")))?,
        };
        group = group << 6 | value as u32;
        filled += 1;
        if filled == 4 {
            out.extend_from_slice(&group.to_be_bytes()[1..]);
            (group, filled) = (0, 0);
        }
    }
    match filled {
        0 => {}
        1 => return Err(illegal("Last unit does not have enough valid bits")),
        2 => out.push((group >> 4) as u8),
        _ => out.extend_from_slice(&((group >> 2) as u16).to_be_bytes()),
    }
    Ok(out)
}

#[derive(Clone, PartialEq, Debug)]
pub(crate) struct Locale {
    pub(crate) language: String,
    pub(crate) script: String,
    pub(crate) country: String,
    pub(crate) variant: String,
}

impl Locale {
    /// First day of the week (ISO number) and minimal days in the first week of a year.
    pub(crate) fn week(&self) -> (i32, i32) {
        match self.country.as_str() {
            "US" | "CA" | "JP" | "CN" | "KR" | "TW" | "IN" | "BR" | "MX" | "IL" => (7, 1),
            "GB" | "DE" | "FR" | "IT" | "ES" | "AT" | "CH" | "NL" | "BE" | "SE" | "NO" | "DK"
            | "FI" | "PL" | "CZ" | "IE" | "PT" => (if self.country == "PT" { 7 } else { 1 }, 4),
            _ => (1, 1),
        }
    }

    pub(crate) fn of(language: &str, country: &str, variant: &str) -> Self {
        Self {
            language: language.to_lowercase(),
            script: String::new(),
            country: country.to_uppercase(),
            variant: variant.to_owned(),
        }
    }

    pub(crate) fn from_tag(tag: &str) -> Self {
        let mut locale = Self::of("", "", "");
        for (at, part) in tag.split('-').enumerate() {
            let letters = part.chars().all(|ch| ch.is_ascii_alphabetic());
            if at == 0 {
                if letters && (2..=8).contains(&part.len()) && part != "und" {
                    locale.language = part.to_lowercase();
                }
            } else if letters && part.len() == 4 && locale.country.is_empty() {
                locale.script = part[..1].to_uppercase() + &part[1..].to_lowercase();
            } else if (letters && part.len() == 2)
                || (part.len() == 3 && part.bytes().all(|byte| byte.is_ascii_digit()))
            {
                locale.country = part.to_uppercase();
            } else if part.len() == 1 {
                break;
            } else if part.len() >= 4 {
                locale.variant = part.to_owned();
            }
        }
        locale
    }

    fn tag(&self) -> String {
        let mut tag = if self.language.is_empty() {
            "und".to_owned()
        } else {
            self.language.clone()
        };
        for part in [&self.script, &self.country, &self.variant] {
            if !part.is_empty() {
                tag.push('-');
                tag.push_str(part);
            }
        }
        tag
    }
}

impl fmt::Display for Locale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.language)?;
        if !self.country.is_empty() || !self.variant.is_empty() {
            write!(f, "_{}", self.country)?;
        }
        if !self.variant.is_empty() {
            write!(f, "_{}", self.variant)?;
        }
        if !self.script.is_empty() {
            let gap = if self.country.is_empty() && self.variant.is_empty() {
                "__"
            } else {
                "_"
            };
            write!(f, "{gap}#{}", self.script)?;
        }
        Ok(())
    }
}

pub(crate) fn uuid_text(high: u64, low: u64) -> String {
    format!(
        "{:08x}-{:04x}-{:04x}-{:04x}-{:012x}",
        high >> 32,
        (high >> 16) & 0xFFFF,
        high & 0xFFFF,
        low >> 48,
        low & 0xFFFF_FFFF_FFFF
    )
}

fn parse_uuid(text: &str) -> Result<(u64, u64), ScriptError> {
    let invalid = || illegal(format!("Invalid UUID string: {text}"));
    let parts: Vec<u64> = text
        .split('-')
        .map(|part| u64::from_str_radix(part, 16).map_err(|_| invalid()))
        .collect::<Result<_, _>>()?;
    let [a, b, c, d, e] = parts[..] else {
        return Err(invalid());
    };
    Ok((
        (a & 0xFFFF_FFFF) << 32 | (b & 0xFFFF) << 16 | (c & 0xFFFF),
        (d & 0xFFFF) << 48 | (e & 0xFFFF_FFFF_FFFF),
    ))
}

pub(crate) fn constant(owner: &str, field: &str) -> Option<Native> {
    if owner != "Locale" {
        return None;
    }
    let (language, country) = match field {
        "ROOT" => ("", ""),
        "ENGLISH" => ("en", ""),
        "US" => ("en", "US"),
        "UK" => ("en", "GB"),
        "CANADA" => ("en", "CA"),
        "CANADA_FRENCH" => ("fr", "CA"),
        "FRENCH" => ("fr", ""),
        "FRANCE" => ("fr", "FR"),
        "GERMAN" => ("de", ""),
        "GERMANY" => ("de", "DE"),
        "ITALIAN" => ("it", ""),
        "ITALY" => ("it", "IT"),
        "JAPANESE" => ("ja", ""),
        "JAPAN" => ("ja", "JP"),
        "KOREAN" => ("ko", ""),
        "KOREA" => ("ko", "KR"),
        "CHINESE" => ("zh", ""),
        "CHINA" | "PRC" | "SIMPLIFIED_CHINESE" => ("zh", "CN"),
        "TAIWAN" | "TRADITIONAL_CHINESE" => ("zh", "TW"),
        _ => return None,
    };
    Some(Native::Locale(Locale::of(language, country, "")))
}

fn hex_float(value: f64, float: bool) -> String {
    if value.is_nan() {
        return "NaN".to_owned();
    }
    let sign = if value.is_sign_negative() { "-" } else { "" };
    let value = value.abs();
    if value.is_infinite() {
        return format!("{sign}Infinity");
    }
    if value == 0.0 {
        return format!("{sign}0x0.0p0");
    }
    let bits = value.to_bits();
    let mut exponent = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let mut mantissa = bits & ((1 << 52) - 1);
    let mut lead = 1;
    let lowest = if float { -126 } else { -1022 };
    if exponent < lowest {
        // A subnormal number keeps the lowest exponent and a leading zero.
        lead = 0;
        if float {
            mantissa = (mantissa | 1 << 52) >> (lowest - exponent);
        }
        exponent = lowest;
    }
    let digits = format!("{mantissa:013x}");
    let digits = match digits.trim_end_matches('0') {
        "" => "0",
        digits => digits,
    };
    format!("{sign}0x{lead}.{digits}p{exponent}")
}

fn radix_text(mut value: u64, radix: u32) -> String {
    let mut digits = Vec::new();
    loop {
        digits.push(char::from_digit((value % u64::from(radix)) as u32, radix).unwrap_or('0'));
        value /= u64::from(radix);
        if value == 0 {
            break;
        }
    }
    digits.iter().rev().collect()
}

fn ieee_remainder(left: f64, right: f64) -> f64 {
    if left.is_nan() || right.is_nan() || left.is_infinite() || right == 0.0 {
        return f64::NAN;
    }
    if right.is_infinite() {
        return left;
    }
    let right = right.abs();
    let mut rest = left.abs() % (2.0 * right);
    if rest > right / 2.0 {
        rest -= right;
        if rest >= right / 2.0 {
            rest -= right;
        }
    }
    if left.is_sign_negative() { -rest } else { rest }
}

fn scale_by_two(value: f64, exponent: i32) -> f64 {
    let mut exponent = exponent.clamp(-2200, 2200);
    let mut value = value;
    while exponent > 1000 {
        value *= 2f64.powi(1000);
        exponent -= 1000;
    }
    while exponent < -1000 {
        value *= 2f64.powi(-1000);
        exponent += 1000;
    }
    value * 2f64.powi(exponent)
}

impl Executor<'_, '_> {
    pub(super) fn lang_field(&self, owner: &str, field: &str) -> Option<RegValue> {
        Some(match (owner, field) {
            ("Double", "MAX_EXPONENT") => RegValue::I32(1023),
            ("Double", "MIN_EXPONENT") => RegValue::I32(-1022),
            ("Double", "MIN_NORMAL") => RegValue::F64(f64::MIN_POSITIVE),
            ("Double", "SIZE") => RegValue::I32(64),
            ("Double", "BYTES") => RegValue::I32(8),
            ("Float", "MAX_EXPONENT") => RegValue::I32(127),
            ("Float", "MIN_EXPONENT") => RegValue::I32(-126),
            ("Float", "MIN_NORMAL") => RegValue::F32(f32::MIN_POSITIVE),
            ("Float", "SIZE") => RegValue::I32(32),
            ("Float", "BYTES") => RegValue::I32(4),
            ("Short", "MAX_VALUE") => RegValue::I32(i32::from(i16::MAX)),
            ("Short", "MIN_VALUE") => RegValue::I32(i32::from(i16::MIN)),
            ("Short", "SIZE") => RegValue::I32(16),
            ("Short", "BYTES") => RegValue::I32(2),
            ("Byte", "MAX_VALUE") => RegValue::I32(127),
            ("Byte", "MIN_VALUE") => RegValue::I32(-128),
            ("Byte", "SIZE") => RegValue::I32(8),
            ("Byte", "BYTES") => RegValue::I32(1),
            ("StrictMath", "PI") => RegValue::F64(std::f64::consts::PI),
            ("StrictMath", "E") => RegValue::F64(std::f64::consts::E),
            _ => return None,
        })
    }

    fn array_of_arrays(
        &mut self,
        fill: DefValue,
        sizes: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let Some((size, inner)) = sizes.split_first() else {
            return Ok(from_def(fill));
        };
        let size = usize::try_from(self.to_i32(size)?).map_err(|_| ScriptError::IllegalArgument)?;
        let mut items = Vec::new();
        for _ in 0..size {
            self.spend_fuel()?;
            self.arena.charge_native(size_of::<DefValue>())?;
            let item = self.array_of_arrays(fill, inner)?;
            items.push(self.boxed(item)?);
        }
        self.list_from_items(items)
    }

    pub(super) fn lang_static(&mut self, owner: &str, method: &str, args: &[RegValue]) -> Found {
        let value = match (owner, method) {
            ("Array", "newInstance") => {
                let fill = self.boxed(arg_at(args, 0)?.clone())?;
                return self.array_of_arrays(fill, &args[1..]).map(Some);
            }
            ("Math" | "StrictMath", "expm1") => RegValue::F64(self.real(args, 0)?.exp_m1()),
            ("Math" | "StrictMath", "IEEEremainder") => {
                RegValue::F64(ieee_remainder(self.real(args, 0)?, self.real(args, 1)?))
            }
            ("Math" | "StrictMath", "nextUp") => RegValue::F64(self.real(args, 0)?.next_up()),
            ("Math" | "StrictMath", "nextDown") => RegValue::F64(self.real(args, 0)?.next_down()),
            ("Math" | "StrictMath", "nextAfter") => {
                let (from, to) = (self.real(args, 0)?, self.real(args, 1)?);
                RegValue::F64(match from.partial_cmp(&to) {
                    None => f64::NAN,
                    Some(Ordering::Less) => from.next_up(),
                    Some(Ordering::Greater) => from.next_down(),
                    Some(Ordering::Equal) => to,
                })
            }
            ("Math" | "StrictMath", "scalb") => {
                RegValue::F64(scale_by_two(self.real(args, 0)?, self.int_arg(args, 1)?))
            }
            ("StrictMath", _) => {
                return self
                    .invoke_math_static(method, &crate::ir::PainlessType::Def, args)
                    .map(Some);
            }
            ("Double", "toHexString") => {
                let text = hex_float(self.real(args, 0)?, false);
                self.alloc_str_value(&text)?
            }
            ("Float", "toHexString") => {
                let text = hex_float(self.real(args, 0)?, true);
                self.alloc_str_value(&text)?
            }
            ("Float", "floatToIntBits" | "floatToRawIntBits") => {
                let value = self.real(args, 0)? as f32;
                RegValue::I32(if value.is_nan() {
                    0x7FC0_0000
                } else {
                    value.to_bits() as i32
                })
            }
            ("Float", "intBitsToFloat") => {
                RegValue::F32(f32::from_bits(self.int_arg(args, 0)? as u32))
            }
            ("Integer", "compareUnsigned") => {
                let (a, b) = (self.int_arg(args, 0)? as u32, self.int_arg(args, 1)? as u32);
                RegValue::I32(a.cmp(&b) as i32)
            }
            ("Integer", "divideUnsigned" | "remainderUnsigned") => {
                let (a, b) = (self.int_arg(args, 0)? as u32, self.int_arg(args, 1)? as u32);
                if b == 0 {
                    return Err(ScriptError::DivisionByZero);
                }
                RegValue::I32(if method == "divideUnsigned" {
                    a / b
                } else {
                    a % b
                } as i32)
            }
            ("Integer", "parseUnsignedInt") => {
                let text = self.text_arg(args, 0)?;
                RegValue::I32(self.parse_unsigned(&text, args, u64::from(u32::MAX))? as i32)
            }
            ("Integer", "reverseBytes") => RegValue::I32(self.int_arg(args, 0)?.swap_bytes()),
            ("Integer", "toUnsignedLong") => {
                RegValue::I64(i64::from(self.int_arg(args, 0)? as u32))
            }
            ("Integer", "toUnsignedString") => {
                let value = u64::from(self.int_arg(args, 0)? as u32);
                let text = radix_text(value, self.radix(args)?);
                self.alloc_str_value(&text)?
            }
            ("Long", "compareUnsigned") => {
                let (a, b) = (
                    self.long_arg(args, 0)? as u64,
                    self.long_arg(args, 1)? as u64,
                );
                RegValue::I32(a.cmp(&b) as i32)
            }
            ("Long", "divideUnsigned" | "remainderUnsigned") => {
                let (a, b) = (
                    self.long_arg(args, 0)? as u64,
                    self.long_arg(args, 1)? as u64,
                );
                if b == 0 {
                    return Err(ScriptError::DivisionByZero);
                }
                RegValue::I64(if method == "divideUnsigned" {
                    a / b
                } else {
                    a % b
                } as i64)
            }
            ("Long", "highestOneBit") => {
                let value = self.long_arg(args, 0)?;
                RegValue::I64(if value == 0 {
                    0
                } else {
                    (1_u64 << (63 - value.leading_zeros())) as i64
                })
            }
            ("Long", "lowestOneBit") => {
                let value = self.long_arg(args, 0)?;
                RegValue::I64(value.isolate_lowest_one())
            }
            ("Long", "reverse") => RegValue::I64(self.long_arg(args, 0)?.reverse_bits()),
            ("Long", "reverseBytes") => RegValue::I64(self.long_arg(args, 0)?.swap_bytes()),
            ("Long", "parseUnsignedLong") => {
                let text = self.text_arg(args, 0)?;
                RegValue::I64(self.parse_unsigned(&text, args, u64::MAX)? as i64)
            }
            ("Long", "toUnsignedString") => {
                let text = radix_text(self.long_arg(args, 0)? as u64, self.radix(args)?);
                self.alloc_str_value(&text)?
            }
            ("Long" | "Byte" | "Short", "decode") => {
                let value = decode_number(&self.text_arg(args, 0)?)?;
                small_number(owner, value)?
            }
            ("Byte" | "Short", "parseByte" | "parseShort") => {
                let text = self.text_arg(args, 0)?;
                let radix = self.radix(args)?;
                let value = i64::from_str_radix(&text, radix).map_err(|_| {
                    ScriptError::NumberFormat(format!("For input string: \"{text}\""))
                })?;
                small_number(owner, value)?
            }
            ("Byte" | "Short", "valueOf") => {
                let value = match self.text_arg(args, 0) {
                    Ok(text) => i64::from_str_radix(&text, self.radix(args)?).map_err(|_| {
                        ScriptError::NumberFormat(format!("For input string: \"{text}\""))
                    })?,
                    Err(_) => self.long_arg(args, 0)?,
                };
                small_number(owner, value)?
            }
            ("Byte" | "Short", "compare") => {
                RegValue::I32(self.int_arg(args, 0)? - self.int_arg(args, 1)?)
            }
            ("Byte" | "Short", "hashCode") => RegValue::I32(self.int_arg(args, 0)?),
            ("Byte" | "Short", "toString") => {
                let text = self.int_arg(args, 0)?.to_string();
                self.alloc_str_value(&text)?
            }
            ("Byte", "toUnsignedInt") => RegValue::I32(self.int_arg(args, 0)? & 0xFF),
            ("Byte", "toUnsignedLong") => RegValue::I64(self.long_arg(args, 0)? & 0xFF),
            ("Short", "toUnsignedInt") => RegValue::I32(self.int_arg(args, 0)? & 0xFFFF),
            ("Short", "toUnsignedLong") => RegValue::I64(self.long_arg(args, 0)? & 0xFFFF),
            ("Short", "reverseBytes") => {
                RegValue::I32(i32::from((self.int_arg(args, 0)? as i16).swap_bytes()))
            }
            ("Boolean", "compare") if args.len() == 2 => {
                let (a, b) = (self.to_bool(&args[0])?, self.to_bool(&args[1])?);
                RegValue::I32(a.cmp(&b) as i32)
            }
            ("System", "arraycopy") => {
                let from = list_handle(arg_at(args, 0)?)?;
                let to = list_handle(arg_at(args, 2)?)?;
                let (start, target, len) = (
                    self.int_arg(args, 1)?,
                    self.int_arg(args, 3)?,
                    self.int_arg(args, 4)?,
                );
                let items = self.list_items(from)?;
                let room = self.arena.list_len(to).ok_or(ScriptError::IllegalState)? as i64;
                let end = i64::from(start) + i64::from(len);
                if start < 0
                    || target < 0
                    || len < 0
                    || end > items.len() as i64
                    || i64::from(target) + i64::from(len) > room
                {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                for (offset, item) in items[start as usize..end as usize].iter().enumerate() {
                    self.spend_fuel()?;
                    self.arena
                        .list_set(to, target as u32 + offset as u32, *item)?;
                }
                RegValue::Null
            }
            // The locale changes only the signs of numbers, and scripts pass the root locale.
            ("String", "format") if args.len() == 3 => {
                return self.invoke_string_static(method, &args[1..]).map(Some);
            }
            ("String", "copyValueOf") => {
                let units = self.units_of(arg_at(args, 0)?)?;
                let part = if args.len() == 3 {
                    let from = usize::try_from(self.int_arg(args, 1)?);
                    let len = usize::try_from(self.int_arg(args, 2)?);
                    match (from, len) {
                        (Ok(from), Ok(len)) => from
                            .checked_add(len)
                            .and_then(|to| units.get(from..to))
                            .ok_or(ScriptError::IndexOutOfBounds)?,
                        _ => return Err(ScriptError::IndexOutOfBounds),
                    }
                } else {
                    &units[..]
                };
                self.alloc_str_value(&String::from_utf16_lossy(part))?
            }
            ("Character", _) => return self.character_static(method, args),
            ("Matcher", "quoteReplacement") => {
                let text = self.text_arg(args, 0)?;
                let text = text.replace('\\', "\\\\").replace('$', "\\$");
                self.alloc_str_value(&text)?
            }
            (
                "Function"
                | "UnaryOperator"
                | "IntUnaryOperator"
                | "LongUnaryOperator"
                | "DoubleUnaryOperator",
                "identity",
            ) => self.native(Native::Function(NativeFunction::Identity))?,
            ("Predicate", "isEqual") => {
                let value = self.boxed(arg_at(args, 0)?.clone())?;
                self.native(Native::Function(NativeFunction::EqualTo(value)))?
            }
            ("BinaryOperator", "minBy" | "maxBy") => {
                let order = self.boxed(arg_at(args, 0)?.clone())?;
                self.native(Native::Function(NativeFunction::Pick(
                    order,
                    method == "maxBy",
                )))?
            }
            ("Stream" | "IntStream" | "LongStream" | "DoubleStream", _) => {
                return self.stream_static(owner, method, args);
            }
            ("Optional" | "OptionalInt" | "OptionalLong" | "OptionalDouble", _) => {
                match (method, args.first()) {
                    ("empty", None) => RegValue::Optional(None),
                    ("ofNullable", Some(value)) if value.is_null() => RegValue::Optional(None),
                    ("of" | "ofNullable", Some(value)) => {
                        if value.is_null() {
                            return Err(ScriptError::NullPointer);
                        }
                        let value = match owner {
                            "OptionalInt" => RegValue::I32(self.to_i32(value)?),
                            "OptionalLong" => RegValue::I64(self.to_i64(value)?),
                            "OptionalDouble" => RegValue::F64(self.to_f64(value)?),
                            _ => value.clone(),
                        };
                        RegValue::Optional(Some(self.boxed(value)?))
                    }
                    _ => return Ok(None),
                }
            }
            ("Debug", "explain") => {
                let value = arg_at(args, 0)?.clone();
                let text = self.stringify(&value)?;
                return Err(java_error("painless_explain_error", text));
            }
            _ => return Ok(None),
        };
        Ok(Some(value))
    }

    fn character_static(&mut self, method: &str, args: &[RegValue]) -> Found {
        let units = match args.first() {
            Some(source) => match self.text_arg(args, 0) {
                Ok(text) => text.encode_utf16().collect(),
                Err(_) if list_handle(source).is_ok() => self.units_of(source)?,
                Err(_) => return Ok(None),
            },
            None => return Ok(None),
        };
        let text = String::from_utf16_lossy(&units);
        let builder = self.builders.len();
        self.arena.charge_native(text.len())?;
        self.builders.push(text);
        let value = match (method, args) {
            ("codePointAt" | "codePointBefore" | "codePointCount", _) => self.invoke_method(
                &super::ext::call_site("StringBuilder", method, args.len() - 1),
                RegValue::Builder(builder),
                &args[1..],
            )?,
            _ => return Ok(None),
        };
        Ok(Some(value))
    }

    /// Values of a `char[]`.
    pub(super) fn units_of(&self, array: &RegValue) -> Result<Vec<u16>, ScriptError> {
        self.list_items(list_handle(array)?)?
            .into_iter()
            .map(|item| Ok(self.to_i32(&from_def(item))? as u16))
            .collect()
    }

    /// Values of a `byte[]`.
    pub(super) fn bytes_of(&self, array: &RegValue) -> Result<Vec<u8>, ScriptError> {
        self.list_items(list_handle(array)?)?
            .into_iter()
            .map(|item| Ok(self.to_i32(&from_def(item))? as u8))
            .collect()
    }

    pub(super) fn byte_array(&mut self, bytes: &[u8]) -> Result<RegValue, ScriptError> {
        self.arena
            .charge_native(bytes.len().saturating_mul(size_of::<DefValue>()))?;
        let items: Vec<DefValue> = bytes
            .iter()
            .map(|byte| DefValue::from_i32(i32::from(*byte as i8)))
            .collect();
        self.list_from_items(items)
    }

    fn real(&self, args: &[RegValue], at: usize) -> Result<f64, ScriptError> {
        self.to_f64(arg_at(args, at)?)
    }

    fn radix(&self, args: &[RegValue]) -> Result<u32, ScriptError> {
        if args.len() < 2 {
            return Ok(10);
        }
        match u32::try_from(self.int_arg(args, 1)?) {
            Ok(radix @ 2..=36) => Ok(radix),
            _ => Ok(10),
        }
    }

    fn parse_unsigned(&self, text: &str, args: &[RegValue], max: u64) -> Result<u64, ScriptError> {
        u64::from_str_radix(text, self.radix(args)?)
            .ok()
            .filter(|value| *value <= max)
            .ok_or_else(|| ScriptError::NumberFormat(format!("For input string: \"{text}\"")))
    }

    fn stream_static(&mut self, owner: &str, method: &str, args: &[RegValue]) -> Found {
        let value = match (method, args) {
            ("of", [value]) => {
                let handle = list_handle(value);
                match handle {
                    Ok(handle) => RegValue::Stream(self.list_items(handle)?),
                    Err(_) => {
                        let value = self.boxed(value.clone())?;
                        RegValue::Stream(vec![value])
                    }
                }
            }
            ("empty", []) => RegValue::Stream(Vec::new()),
            ("concat", [left, right]) => {
                let mut items = self.boxed_items(left)?;
                items.extend(self.boxed_items(right)?);
                RegValue::Stream(items)
            }
            ("range" | "rangeClosed", [from, to]) => {
                let (from, to) = (self.to_i64(from)?, self.to_i64(to)?);
                let to = if method == "rangeClosed" {
                    to.saturating_add(1)
                } else {
                    to
                };
                let count = usize::try_from(to.saturating_sub(from).max(0)).unwrap_or(usize::MAX);
                self.arena
                    .charge_native(count.saturating_mul(size_of::<DefValue>()))?;
                let mut items = Vec::with_capacity(count);
                for value in from..to {
                    self.spend_fuel()?;
                    items.push(if owner == "IntStream" {
                        DefValue::from_i32(value as i32)
                    } else {
                        DefValue::from_i64(value)
                    });
                }
                RegValue::Stream(items)
            }
            ("builder", []) => self.native(Native::StreamBuilder(Vec::new()))?,
            _ => return Ok(None),
        };
        Ok(Some(value))
    }

    pub(super) fn util_static(&mut self, owner: &str, method: &str, args: &[RegValue]) -> Found {
        let value = match (owner, method) {
            ("Base64", _) => {
                let codec = Codec {
                    encoder: method.ends_with("Encoder"),
                    url: method.contains("Url"),
                    mime: method.contains("Mime"),
                    padding: true,
                };
                self.native(Native::Codec(codec))?
            }
            ("UUID", "randomUUID") => {
                let mut random = JavaRandom::new(crate::system_clock::read("nanoTime")?);
                let high = random.next_long() as u64;
                let low = random.next_long() as u64;
                // Version 4 of variant 2.
                self.native(Native::Uuid(
                    high & !0xf000 | 0x4000,
                    low & (u64::MAX >> 2) | (1 << 63),
                ))?
            }
            ("UUID", "fromString") => {
                let (high, low) = parse_uuid(&self.text_arg(args, 0)?)?;
                self.native(Native::Uuid(high, low))?
            }
            ("BitSet", "valueOf") => {
                let mut words = Vec::new();
                for item in self.list_items(list_handle(arg_at(args, 0)?)?)? {
                    words.push(self.to_i64(&from_def(item))? as u64);
                }
                self.arena.charge_native(words.len() * 8)?;
                self.native(Native::Bits(Bits(words)))?
            }
            ("Locale", "forLanguageTag") => {
                let tag = self.text_arg(args, 0)?;
                self.native(Native::Locale(Locale::from_tag(&tag)))?
            }
            ("Locale", "getDefault") => self.native(Native::Locale(Locale::of("en", "", "")))?,
            _ => return Ok(None),
        };
        Ok(Some(value))
    }

    /// `new` of a class whose values live in the arena.
    pub(super) fn new_native(&mut self, class: &str, args: &[RegValue]) -> Found {
        let native = match class {
            "Random" => Native::Random(JavaRandom::new(match args.first() {
                Some(_) => self.long_arg(args, 0)?,
                None => crate::system_clock::read("nanoTime")?,
            })),
            "BitSet" => Native::Bits(Bits::default()),
            "StringTokenizer" => {
                let text = self.text_arg(args, 0)?;
                self.arena.charge_native(text.len() * 4)?;
                Native::Tokens(Tokens {
                    text: text.chars().collect(),
                    delimiters: match args.get(1) {
                        Some(_) => self.text_arg(args, 1)?,
                        None => " \t\n\r\u{c}".to_owned(),
                    },
                    keep: match args.get(2) {
                        Some(keep) => self.to_bool(keep)?,
                        None => false,
                    },
                    at: 0,
                })
            }
            "StringJoiner" => {
                let part = |this: &Self, at: usize| match args.get(at) {
                    Some(_) => this.text_arg(args, at),
                    None => Ok(String::new()),
                };
                Native::Joiner(Joiner {
                    separator: part(self, 0)?,
                    prefix: part(self, 1)?,
                    suffix: part(self, 2)?,
                    joined: None,
                    empty: None,
                })
            }
            "IntSummaryStatistics" => Native::Stats(Stats::new('i')),
            "LongSummaryStatistics" => Native::Stats(Stats::new('l')),
            "DoubleSummaryStatistics" => Native::Stats(Stats::new('d')),
            "UUID" => Native::Uuid(
                self.long_arg(args, 0)? as u64,
                self.long_arg(args, 1)? as u64,
            ),
            "Locale" => {
                let part = |this: &Self, at: usize| match args.get(at) {
                    Some(_) => this.text_arg(args, at),
                    None => Ok(String::new()),
                };
                Native::Locale(Locale::of(
                    &part(self, 0)?,
                    &part(self, 1)?,
                    &part(self, 2)?,
                ))
            }
            "AbstractMap.SimpleEntry" | "AbstractMap.SimpleImmutableEntry" => {
                let (key, value) = match args {
                    [key, value] => (self.boxed(key.clone())?, self.boxed(value.clone())?),
                    [entry] => {
                        let handle = list_handle(entry)?;
                        let part = |at| self.arena.map_entry_part(handle, at);
                        match (part(0), part(1)) {
                            (Some(key), Some(value)) => (key, value),
                            _ => return Err(ScriptError::TypeError),
                        }
                    }
                    _ => return Err(ScriptError::IllegalArgument),
                };
                return Ok(Some(from_def(self.pair(key, value)?)));
            }
            _ => return Ok(None),
        };
        self.native(native).map(Some)
    }

    pub(super) fn util_method(
        &mut self,
        receiver: &RegValue,
        native: &Native,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        match native {
            Native::Random(_) => self.random_method(receiver, method, args),
            Native::Bits(_) => self.bits_method(receiver, method, args),
            Native::Joiner(joiner) => {
                let part = match (method, args) {
                    ("length", []) => {
                        let length = joiner.text().encode_utf16().count();
                        return Ok(Some(RegValue::I32(length as i32)));
                    }
                    ("add", [value]) => Some(self.stringify(&self.unboxed(value))?),
                    ("setEmptyValue", [_]) => Some(self.text_arg(args, 0)?),
                    // The parts of the other one, without its prefix and suffix.
                    ("merge", [other]) => match self.native_of(other) {
                        Some(Native::Joiner(other)) => other.joined.clone(),
                        _ => return Err(ScriptError::TypeError),
                    },
                    _ => return Ok(None),
                };
                if let Some(part) = part {
                    self.arena
                        .charge_native(part.len() + joiner.separator.len())?;
                    if let Some(Native::Joiner(joiner)) = self.native_mut(receiver) {
                        if method == "setEmptyValue" {
                            joiner.empty = Some(part);
                        } else {
                            joiner.add(&part);
                        }
                    }
                }
                Ok(Some(receiver.clone()))
            }
            Native::Tokens(_) => {
                if method == "nextToken" && args.len() == 1 {
                    let delimiters = self.text_arg(args, 0)?;
                    if let Some(Native::Tokens(tokens)) = self.native_mut(receiver) {
                        tokens.delimiters = delimiters;
                    }
                }
                let Some(Native::Tokens(tokens)) = self.native_mut(receiver) else {
                    return Ok(None);
                };
                match method {
                    "hasMoreTokens" | "hasMoreElements" => {
                        Ok(Some(RegValue::Bool(tokens.skip() < tokens.text.len())))
                    }
                    "countTokens" => Ok(Some(RegValue::I32(tokens.count()))),
                    "nextToken" | "nextElement" => {
                        let token = tokens
                            .next()
                            .ok_or_else(|| java_error("no_such_element_exception", ""))?;
                        self.spend_fuel()?;
                        self.alloc_str_value(&token).map(Some)
                    }
                    _ => Ok(None),
                }
            }
            Native::Stats(stats) => {
                let stats = stats.clone();
                let whole = |value: i64| {
                    if stats.kind == 'i' {
                        RegValue::I32(value as i32)
                    } else {
                        RegValue::I64(value)
                    }
                };
                Ok(Some(match method {
                    "getCount" => RegValue::I64(stats.count),
                    "getAverage" => RegValue::F64(stats.average()),
                    "getSum" if stats.kind == 'd' => RegValue::F64(stats.sum),
                    "getMin" if stats.kind == 'd' => RegValue::F64(stats.min),
                    "getMax" if stats.kind == 'd' => RegValue::F64(stats.max),
                    "getSum" => RegValue::I64(stats.whole_sum),
                    "getMin" => whole(stats.whole_min),
                    "getMax" => whole(stats.whole_max),
                    "accept" => {
                        let value = self.real(args, 0)?;
                        let exact = self.long_arg(args, 0).unwrap_or(0);
                        if let Some(Native::Stats(stats)) = self.native_mut(receiver) {
                            stats.accept(value, exact);
                        }
                        RegValue::Null
                    }
                    "combine" => {
                        let Some(Native::Stats(other)) = self.native_of(arg_at(args, 0)?).cloned()
                        else {
                            return Err(ScriptError::TypeError);
                        };
                        if let Some(Native::Stats(stats)) = self.native_mut(receiver) {
                            stats.combine(&other);
                        }
                        RegValue::Null
                    }
                    _ => return Ok(None),
                }))
            }
            Native::StreamBuilder(items) => match method {
                "add" | "accept" => {
                    let value = self.boxed(arg_at(args, 0)?.clone())?;
                    self.arena.charge_native(size_of::<DefValue>())?;
                    if let Some(Native::StreamBuilder(items)) = self.native_mut(receiver) {
                        items.push(value);
                    }
                    Ok(Some(receiver.clone()))
                }
                "build" => Ok(Some(RegValue::Stream(items.clone()))),
                _ => Ok(None),
            },
            Native::Uuid(high, low) => {
                let (high, low) = (*high, *low);
                let version = (high >> 12) & 0xF;
                Ok(Some(match method {
                    "getMostSignificantBits" => RegValue::I64(high as i64),
                    "getLeastSignificantBits" => RegValue::I64(low as i64),
                    "version" => RegValue::I32(version as i32),
                    "variant" => RegValue::I32(match low >> 61 {
                        0..=3 => 0,
                        4 | 5 => 2,
                        6 => 6,
                        _ => 7,
                    }),
                    "timestamp" | "clockSequence" | "node" if version != 1 => {
                        return Err(java_error(
                            "unsupported_operation_exception",
                            "Not a time-based UUID",
                        ));
                    }
                    "timestamp" => RegValue::I64(
                        ((high & 0xFFF) << 48 | ((high >> 16) & 0xFFFF) << 32 | high >> 32) as i64,
                    ),
                    "clockSequence" => RegValue::I32(((low >> 48) & 0x3FFF) as i32),
                    "node" => RegValue::I64((low & 0xFFFF_FFFF_FFFF) as i64),
                    "compareTo" => {
                        let Some(Native::Uuid(other_high, other_low)) =
                            self.native_of(arg_at(args, 0)?)
                        else {
                            return Err(ScriptError::TypeError);
                        };
                        let own = (high as i64, low as i64);
                        RegValue::I32(own.cmp(&(*other_high as i64, *other_low as i64)) as i32)
                    }
                    _ => return Ok(None),
                }))
            }
            Native::Codec(codec) => self.codec_method(*codec, method, args),
            Native::Locale(locale) => {
                let text = match method {
                    "getLanguage" => locale.language.clone(),
                    "getCountry" => locale.country.clone(),
                    "getVariant" => locale.variant.clone(),
                    "getScript" => locale.script.clone(),
                    "getISO3Language" => iso3(&locale.language, &ISO3_LANGUAGES, "language")?,
                    "getISO3Country" => iso3(&locale.country, &ISO3_COUNTRIES, "country")?,
                    "toLanguageTag" => locale.tag(),
                    "hasExtensions" => return Ok(Some(RegValue::Bool(false))),
                    "clone" | "stripExtensions" => return Ok(Some(receiver.clone())),
                    _ => return Ok(None),
                };
                self.alloc_str_value(&text).map(Some)
            }
            _ => Ok(None),
        }
    }

    fn random_method(&mut self, receiver: &RegValue, method: &str, args: &[RegValue]) -> Found {
        let seed = match (method, args.first()) {
            ("setSeed", Some(_)) => Some(self.long_arg(args, 0)?),
            _ => None,
        };
        let bound = match (method, args.len()) {
            ("nextInt", 1) => Some(self.int_arg(args, 0)?),
            _ => None,
        };
        let Some(Native::Random(random)) = self.native_mut(receiver) else {
            return Ok(None);
        };
        let value = match (method, args) {
            ("nextInt", []) => RegValue::I32(random.next(32)),
            ("nextInt", [_]) => RegValue::I32(random.next_below(bound.unwrap_or(0))?),
            ("nextLong", []) => RegValue::I64(random.next_long()),
            ("nextDouble", []) => RegValue::F64(random.next_double()),
            ("nextFloat", []) => RegValue::F32(random.next(24) as f32 / (1 << 24) as f32),
            ("nextBoolean", []) => RegValue::Bool(random.next(1) != 0),
            ("nextGaussian", []) => RegValue::F64(random.next_gaussian()),
            ("setSeed", [_]) => {
                *random = JavaRandom::new(seed.unwrap_or(0));
                RegValue::Null
            }
            ("nextBytes", [target]) => {
                let handle = list_handle(target)?;
                let mut random = random.clone();
                let len = self.list_items(handle)?.len();
                let mut at = 0;
                while at < len {
                    self.spend_fuel()?;
                    for byte in random.next(32).to_le_bytes().iter().take(len - at) {
                        let value = DefValue::from_i32(i32::from(*byte as i8));
                        self.arena.list_set(handle, at as u32, value)?;
                        at += 1;
                    }
                }
                if let Some(Native::Random(own)) = self.native_mut(receiver) {
                    *own = random;
                }
                RegValue::Null
            }
            ("ints" | "longs" | "doubles", _) => {
                let mut random = random.clone();
                let sized = args.len() % 2 == 1;
                if !sized {
                    return Err(illegal(format!(
                        "[{method}] without a size has no end and is not supported"
                    )));
                }
                let count = usize::try_from(self.long_arg(args, 0)?)
                    .map_err(|_| illegal("size must be non-negative"))?;
                self.arena
                    .charge_native(count.saturating_mul(size_of::<DefValue>()))?;
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    self.spend_fuel()?;
                    items.push(match (method, args.len()) {
                        ("ints", 1) => DefValue::from_i32(random.next(32)),
                        ("ints", _) => {
                            let (from, to) = (self.int_arg(args, 1)?, self.int_arg(args, 2)?);
                            if from >= to {
                                return Err(illegal("bound must be greater than origin"));
                            }
                            DefValue::from_i32(from + random.next_below(to.wrapping_sub(from))?)
                        }
                        ("longs", 1) => DefValue::from_i64(random.next_long()),
                        ("doubles", 1) => DefValue::from_f64(random.next_double()),
                        ("doubles", _) => {
                            let (from, to) = (self.real(args, 1)?, self.real(args, 2)?);
                            DefValue::from_f64(random.next_double() * (to - from) + from)
                        }
                        _ => return Ok(None),
                    });
                }
                if let Some(Native::Random(own)) = self.native_mut(receiver) {
                    *own = random;
                }
                RegValue::Stream(items)
            }
            _ => return Ok(None),
        };
        Ok(Some(value))
    }

    fn bits_method(&mut self, receiver: &RegValue, method: &str, args: &[RegValue]) -> Found {
        let mut numbers = [0_usize; 2];
        let flag = match args.last() {
            Some(last) if args.len() >= 2 => self.to_bool(last).ok(),
            _ => None,
        };
        let count = args.len() - usize::from(flag.is_some());
        let other = match args.first().and_then(|arg| self.native_of(arg)) {
            Some(Native::Bits(other)) => Some(other.clone()),
            _ => None,
        };
        if other.is_none() {
            for (slot, at) in numbers.iter_mut().zip(0..count) {
                let value = self.int_arg(args, at)?;
                let negative_end = method.starts_with("previous") && value == -1;
                if negative_end {
                    return Ok(Some(RegValue::I32(-1)));
                }
                *slot = usize::try_from(value).map_err(|_| {
                    java_error(
                        "index_out_of_bounds_exception",
                        format!("bitIndex < 0: {value}"),
                    )
                })?;
                if *slot > MAX_BIT {
                    return Err(illegal(format!("bit [{value}] is above [{MAX_BIT}]")));
                }
            }
        }
        let span = match (method, count) {
            ("set" | "clear" | "flip" | "get", 1) if other.is_none() => numbers[0]..numbers[0] + 1,
            ("set" | "clear" | "flip" | "get", 2) => {
                if numbers[0] > numbers[1] {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                numbers[0]..numbers[1]
            }
            _ => 0..0,
        };
        if matches!(method, "set" | "flip") {
            self.arena.charge_native(span.end / 8)?;
        }
        for _ in 0..span.len() / 64 {
            self.spend_fuel()?;
        }
        let Some(Native::Bits(bits)) = self.native_mut(receiver) else {
            return Ok(None);
        };
        let value = match (method, count) {
            ("set", 1 | 2) => {
                span.for_each(|bit| bits.set(bit, flag.unwrap_or(true)));
                RegValue::Null
            }
            ("clear", 1 | 2) => {
                span.for_each(|bit| bits.set(bit, false));
                RegValue::Null
            }
            ("clear", 0) => {
                bits.0.clear();
                RegValue::Null
            }
            ("flip", 1 | 2) => {
                span.for_each(|bit| {
                    let on = bits.get(bit);
                    bits.set(bit, !on);
                });
                RegValue::Null
            }
            ("get", 1) => RegValue::Bool(bits.get(numbers[0])),
            ("get", 2) => {
                let mut part = Bits::default();
                for bit in span.clone().filter(|bit| bits.get(*bit)) {
                    part.set(bit - span.start, true);
                }
                return self.native(Native::Bits(part)).map(Some);
            }
            ("cardinality", 0) => {
                RegValue::I32(bits.0.iter().map(|word| word.count_ones()).sum::<u32>() as i32)
            }
            ("length", 0) => RegValue::I32(bits.len() as i32),
            ("size", 0) => RegValue::I32((bits.0.len().max(1) * 64) as i32),
            ("isEmpty", 0) => RegValue::Bool(bits.len() == 0),
            ("nextSetBit", 1) => {
                let found = (numbers[0]..bits.len()).find(|bit| bits.get(*bit));
                RegValue::I32(found.map_or(-1, |bit| bit as i32))
            }
            ("nextClearBit", 1) => {
                let found = (numbers[0]..).find(|bit| !bits.get(*bit));
                RegValue::I32(found.map_or(-1, |bit| bit as i32))
            }
            ("previousSetBit" | "previousClearBit", 1) => {
                let wanted = method == "previousSetBit";
                let found = (0..=numbers[0]).rev().find(|bit| bits.get(*bit) == wanted);
                RegValue::I32(found.map_or(-1, |bit| bit as i32))
            }
            ("clone", 0) => {
                let copy = bits.clone();
                return self.native(Native::Bits(copy)).map(Some);
            }
            ("and" | "or" | "xor" | "andNot" | "intersects", 1) => {
                let other = other.ok_or(ScriptError::TypeError)?;
                if method == "intersects" {
                    let hit = bits.0.iter().zip(&other.0).any(|(a, b)| a & b != 0);
                    return Ok(Some(RegValue::Bool(hit)));
                }
                if bits.0.len() < other.0.len() {
                    bits.0.resize(other.0.len(), 0);
                }
                for (at, word) in bits.0.iter_mut().enumerate() {
                    let theirs = other.word(at);
                    *word = match method {
                        "and" => *word & theirs,
                        "or" => *word | theirs,
                        "xor" => *word ^ theirs,
                        _ => *word & !theirs,
                    };
                }
                RegValue::Null
            }
            ("toLongArray", 0) => {
                let words = bits.len().div_ceil(64);
                let items: Vec<DefValue> = bits.0[..words]
                    .iter()
                    .map(|word| DefValue::from_i64(*word as i64))
                    .collect();
                return self.list_from_items(items).map(Some);
            }
            ("toByteArray", 0) => {
                let len = bits.len().div_ceil(8);
                let bytes: Vec<u8> = bits
                    .0
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .take(len)
                    .collect();
                return self.byte_array(&bytes).map(Some);
            }
            ("stream", 0) => {
                let items = (0..bits.len())
                    .filter(|bit| bits.get(*bit))
                    .map(|bit| DefValue::from_i32(bit as i32))
                    .collect();
                RegValue::Stream(items)
            }
            _ => return Ok(None),
        };
        Ok(Some(value))
    }

    fn codec_method(&mut self, codec: Codec, method: &str, args: &[RegValue]) -> Found {
        let source = match args.first() {
            Some(source) => match self.unboxed(source) {
                RegValue::Def(def) if def.tag() == ValueTag::Str => {
                    self.def_string(def)?.into_bytes()
                }
                other => self.bytes_of(&other)?,
            },
            None => Vec::new(),
        };
        self.arena.charge_native(source.len() * 2)?;
        let store = |this: &mut Self, bytes: &[u8]| {
            let target = list_handle(arg_at(args, 1)?)?;
            for (at, byte) in bytes.iter().enumerate() {
                this.spend_fuel()?;
                let value = DefValue::from_i32(i32::from(*byte as i8));
                this.arena.list_set(target, at as u32, value)?;
            }
            Ok::<_, ScriptError>(RegValue::I32(bytes.len() as i32))
        };
        let value = match (method, args.len()) {
            ("withoutPadding", 0) => self.native(Native::Codec(Codec {
                padding: false,
                ..codec
            }))?,
            ("encodeToString" | "encode", _) => {
                let mut text = encode64(&source, codec.url, codec.padding);
                if codec.mime {
                    let lines: Vec<&str> = text
                        .as_bytes()
                        .chunks(76)
                        .map(|line| std::str::from_utf8(line).unwrap_or(""))
                        .collect();
                    text = lines.join("\r\n");
                }
                match (method, args.len()) {
                    ("encodeToString", _) => self.alloc_str_value(&text)?,
                    ("encode", 2) => store(self, text.as_bytes())?,
                    _ => self.byte_array(text.as_bytes())?,
                }
            }
            ("decode", _) => {
                let source = if codec.mime {
                    let known = |byte: &u8| byte.is_ascii_alphanumeric() || b"+/=".contains(byte);
                    source.into_iter().filter(known).collect()
                } else {
                    source
                };
                let bytes = decode64(&source, codec.url)?;
                if args.len() == 2 {
                    store(self, &bytes)?
                } else {
                    self.byte_array(&bytes)?
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(value))
    }
}

fn small_number(owner: &str, value: i64) -> Result<RegValue, ScriptError> {
    let (min, max) = match owner {
        "Byte" => (-128, 127),
        "Short" => (-32768, 32767),
        _ => return Ok(RegValue::I64(value)),
    };
    if !(min..=max).contains(&value) {
        return Err(ScriptError::NumberFormat(format!(
            "Value out of range. Value:\"{value}\" Radix:10"
        )));
    }
    Ok(RegValue::I32(value as i32))
}

fn decode_number(text: &str) -> Result<i64, ScriptError> {
    let error = || ScriptError::NumberFormat(format!("For input string: \"{text}\""));
    let (negative, digits) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    let (radix, digits) = if let Some(rest) = digits
        .strip_prefix("0x")
        .or_else(|| digits.strip_prefix("0X"))
        .or_else(|| digits.strip_prefix('#'))
    {
        (16, rest)
    } else if digits.len() > 1 && digits.starts_with('0') {
        (8, &digits[1..])
    } else {
        (10, digits)
    };
    if digits.starts_with(['+', '-']) {
        return Err(error());
    }
    let value = i128::from_str_radix(digits, radix).map_err(|_| error())?;
    i64::try_from(if negative { -value } else { value }).map_err(|_| error())
}
