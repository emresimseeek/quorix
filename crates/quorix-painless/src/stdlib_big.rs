//! `java.math`: decimal numbers of any size with the rounding rules of Java.

use std::cmp::Ordering;
use std::fmt;

pub use num_bigint::BigInt;
use num_bigint::Sign;

use crate::runtime_error::ScriptError;

/// Greatest size of a number in bits, about 90 000 decimal digits.
const MAX_BITS: u64 = 300_000;

/// `java.math.RoundingMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoundingMode {
    Up,
    Down,
    Ceiling,
    Floor,
    HalfUp,
    HalfDown,
    HalfEven,
    Unnecessary,
}

impl RoundingMode {
    /// All modes in the order of Java.
    pub const ALL: [(&'static str, Self); 8] = [
        ("UP", Self::Up),
        ("DOWN", Self::Down),
        ("CEILING", Self::Ceiling),
        ("FLOOR", Self::Floor),
        ("HALF_UP", Self::HalfUp),
        ("HALF_DOWN", Self::HalfDown),
        ("HALF_EVEN", Self::HalfEven),
        ("UNNECESSARY", Self::Unnecessary),
    ];

    /// The mode with this name.
    #[must_use]
    pub fn named(name: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .find(|(own, _)| *own == name)
            .map(|(_, mode)| *mode)
    }

    /// Name as in Java.
    #[must_use]
    pub fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, mode)| *mode == self)
            .map_or("", |(name, _)| name)
    }
}

/// `java.math.MathContext`; a precision of 0 means no limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MathContext {
    pub precision: u32,
    pub rounding: RoundingMode,
}

impl MathContext {
    /// `MathContext.UNLIMITED`.
    pub const UNLIMITED: Self = Self {
        precision: 0,
        rounding: RoundingMode::HalfUp,
    };
}

impl fmt::Display for MathContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "precision={} roundingMode={}",
            self.precision,
            self.rounding.name()
        )
    }
}

fn arithmetic(message: &str) -> ScriptError {
    ScriptError::Java {
        kind: "arithmetic_exception",
        message: message.to_owned(),
    }
}

/// Refuses numbers above [`MAX_BITS`].
pub fn checked(value: BigInt) -> Result<BigInt, ScriptError> {
    if value.bits() > MAX_BITS {
        return Err(arithmetic("BigInteger would overflow supported range"));
    }
    Ok(value)
}

/// `base` to the power of `exponent`.
pub fn power(base: &BigInt, exponent: u32) -> Result<BigInt, ScriptError> {
    if base.bits().saturating_mul(u64::from(exponent)) > MAX_BITS + 64 && base.bits() > 1 {
        return Err(arithmetic("BigInteger would overflow supported range"));
    }
    Ok(base.pow(exponent))
}

fn ten_to(exponent: i64) -> Result<BigInt, ScriptError> {
    let exponent = u32::try_from(exponent).map_err(|_| arithmetic("Underflow"))?;
    if u64::from(exponent) > MAX_BITS / 3 {
        return Err(arithmetic("Overflow"));
    }
    Ok(BigInt::from(10).pow(exponent))
}

fn is_negative(value: &BigInt) -> bool {
    value.sign() == Sign::Minus
}

fn is_zero(value: &BigInt) -> bool {
    value.sign() == Sign::NoSign
}

fn is_odd(value: &BigInt) -> bool {
    value.bit(0)
}

/// Number of decimal digits.
fn digits(value: &BigInt) -> u32 {
    if is_zero(value) {
        return 1;
    }
    let bits = value.bits();
    // Estimate by the bits, then compare with the next power of ten.
    let guess = (bits as f64 * std::f64::consts::LOG10_2) as u32;
    let bound = BigInt::from(10).pow(guess);
    guess + u32::from(value.magnitude() >= bound.magnitude())
}

/// Hash code of a `BigInteger`.
#[must_use]
pub fn hash_int(value: &BigInt) -> i32 {
    let hash = value
        .magnitude()
        .to_u32_digits()
        .iter()
        .rev()
        .fold(0_i32, |hash, digit| {
            hash.wrapping_mul(31).wrapping_add(*digit as i32)
        });
    if is_negative(value) {
        hash.wrapping_neg()
    } else {
        hash
    }
}

/// Nearest double.
#[must_use]
pub fn int_to_f64(value: &BigInt) -> f64 {
    value.to_string().parse().unwrap_or(f64::NAN)
}

/// Lowest 64 bits, like `longValue()`.
#[must_use]
pub fn low_bits(value: &BigInt) -> i64 {
    let low = value.magnitude().iter_u64_digits().next().unwrap_or(0);
    if is_negative(value) {
        low.wrapping_neg() as i64
    } else {
        low as i64
    }
}

/// `left / right` rounded by `mode`.
fn divide_rounded(
    left: &BigInt,
    right: &BigInt,
    mode: RoundingMode,
) -> Result<BigInt, ScriptError> {
    if is_zero(right) {
        return Err(arithmetic("/ by zero"));
    }
    let quotient = left / right;
    let rest = left % right;
    if is_zero(&rest) {
        return Ok(quotient);
    }
    let negative = is_negative(left) != is_negative(right);
    let half = (rest.magnitude() * 2_u32).cmp(right.magnitude());
    let away = match mode {
        RoundingMode::Up => true,
        RoundingMode::Down => false,
        RoundingMode::Ceiling => !negative,
        RoundingMode::Floor => negative,
        RoundingMode::HalfUp => half != Ordering::Less,
        RoundingMode::HalfDown => half == Ordering::Greater,
        RoundingMode::HalfEven => match half {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => is_odd(&quotient),
        },
        RoundingMode::Unnecessary => return Err(arithmetic("Rounding necessary")),
    };
    Ok(match (away, negative) {
        (false, _) => quotient,
        (true, false) => quotient + 1,
        (true, true) => quotient - 1,
    })
}

/// `java.math.BigDecimal`: `unscaled * 10^-scale`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BigDecimal {
    unscaled: BigInt,
    scale: i32,
}

impl From<BigInt> for BigDecimal {
    fn from(unscaled: BigInt) -> Self {
        Self { unscaled, scale: 0 }
    }
}

impl BigDecimal {
    fn new(unscaled: BigInt, scale: i64) -> Result<Self, ScriptError> {
        let scale = i32::try_from(scale)
            .map_err(|_| arithmetic(if scale > 0 { "Underflow" } else { "Overflow" }))?;
        Ok(Self {
            unscaled: checked(unscaled)?,
            scale,
        })
    }

    /// Reads the notation of the constructor of Java.
    pub fn parse(text: &str) -> Result<Self, ScriptError> {
        let error = || {
            ScriptError::NumberFormat(format!(
                "Character array is missing \"exponent\" mark 'e' or 'E'. [{text}]"
            ))
        };
        let known = |ch: &char| ch.is_ascii_digit() || matches!(ch, '.' | 'e' | 'E' | '+' | '-');
        if let Some(other) = text.chars().find(|ch| !known(ch)) {
            return Err(ScriptError::NumberFormat(format!(
                "Character {other} is neither a decimal digit number, decimal point, nor \"e\" notation exponential mark."
            )));
        }
        let (number, exponent) = match text.split_once(['e', 'E']) {
            Some((number, exponent)) => {
                let digits = exponent.strip_prefix('+').unwrap_or(exponent);
                if digits.starts_with('+') || digits.len() > 11 {
                    return Err(error());
                }
                (number, digits.parse::<i64>().map_err(|_| error())?)
            }
            None => (text, 0),
        };
        let (negative, number) = match number.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, number.strip_prefix('+').unwrap_or(number)),
        };
        let (whole, fraction) = number.split_once('.').unwrap_or((number, ""));
        let digits = format!("{whole}{fraction}");
        if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(error());
        }
        if digits.len() as u64 > MAX_BITS / 3 {
            return Err(arithmetic("BigInteger would overflow supported range"));
        }
        let mut unscaled: BigInt = digits.parse().map_err(|_| error())?;
        if negative {
            unscaled = -unscaled;
        }
        Self::new(unscaled, fraction.len() as i64 - exponent)
    }

    #[must_use]
    pub fn unscaled(&self) -> &BigInt {
        &self.unscaled
    }

    #[must_use]
    pub const fn scale(&self) -> i32 {
        self.scale
    }

    #[must_use]
    pub fn precision(&self) -> u32 {
        digits(&self.unscaled)
    }

    #[must_use]
    pub fn signum(&self) -> i32 {
        match self.unscaled.sign() {
            Sign::Minus => -1,
            Sign::NoSign => 0,
            Sign::Plus => 1,
        }
    }

    #[must_use]
    pub fn to_f64(&self) -> f64 {
        format!("{}e{}", self.unscaled, -i64::from(self.scale))
            .parse()
            .unwrap_or(f64::NAN)
    }

    #[must_use]
    pub fn hash_code(&self) -> i32 {
        hash_int(&self.unscaled)
            .wrapping_mul(31)
            .wrapping_add(self.scale)
    }

    #[must_use]
    pub fn negate(&self) -> Self {
        Self {
            unscaled: -&self.unscaled,
            scale: self.scale,
        }
    }

    /// Unscaled values of both numbers at the greater scale.
    fn aligned(&self, other: &Self) -> Result<(BigInt, BigInt, i64), ScriptError> {
        let scale = i64::from(self.scale.max(other.scale));
        let left = &self.unscaled * ten_to(scale - i64::from(self.scale))?;
        let right = &other.unscaled * ten_to(scale - i64::from(other.scale))?;
        Ok((checked(left)?, checked(right)?, scale))
    }

    pub fn add(&self, other: &Self) -> Result<Self, ScriptError> {
        let (left, right, scale) = self.aligned(other)?;
        Self::new(left + right, scale)
    }

    pub fn subtract(&self, other: &Self) -> Result<Self, ScriptError> {
        self.add(&other.negate())
    }

    pub fn multiply(&self, other: &Self) -> Result<Self, ScriptError> {
        Self::new(
            &self.unscaled * &other.unscaled,
            i64::from(self.scale) + i64::from(other.scale),
        )
    }

    /// Order of the values, whatever their scales are.
    #[must_use]
    pub fn compare(&self, other: &Self) -> Ordering {
        let sign = self.signum().cmp(&other.signum());
        if sign != Ordering::Equal || self.signum() == 0 {
            return sign;
        }
        // Compare the places of the first digits before any number has to be aligned.
        let place = |value: &Self| i64::from(value.precision()) - i64::from(value.scale);
        let ordering = match place(self).cmp(&place(other)) {
            Ordering::Equal => match self.aligned(other) {
                Ok((left, right, _)) => return left.cmp(&right),
                Err(_) => return self.to_f64().total_cmp(&other.to_f64()),
            },
            ordering => ordering,
        };
        if self.signum() < 0 {
            ordering.reverse()
        } else {
            ordering
        }
    }

    /// Rounds to the precision of `context`.
    pub fn round(&self, context: MathContext) -> Result<Self, ScriptError> {
        let mut value = self.clone();
        if context.precision == 0 {
            return Ok(value);
        }
        loop {
            let drop = i64::from(value.precision()) - i64::from(context.precision);
            if drop <= 0 {
                return Ok(value);
            }
            let unscaled = divide_rounded(&value.unscaled, &ten_to(drop)?, context.rounding)?;
            value = Self::new(unscaled, i64::from(value.scale) - drop)?;
        }
    }

    pub fn set_scale(&self, scale: i32, mode: RoundingMode) -> Result<Self, ScriptError> {
        let change = i64::from(scale) - i64::from(self.scale);
        let unscaled = if change >= 0 {
            if is_zero(&self.unscaled) {
                self.unscaled.clone()
            } else {
                checked(&self.unscaled * ten_to(change)?)?
            }
        } else if -change > i64::from(self.precision()) + 1 {
            // All digits go away; one that is not zero decides about the rounding.
            divide_rounded(&BigInt::from(self.signum()), &BigInt::from(1000), mode)?
        } else {
            divide_rounded(&self.unscaled, &ten_to(-change)?, mode)?
        };
        Self::new(unscaled, i64::from(scale))
    }

    /// Removes trailing zeros as long as the scale stays above `preferred`.
    fn stripped(mut self, preferred: i64) -> Result<Self, ScriptError> {
        let ten = BigInt::from(10);
        while i64::from(self.scale) > preferred && !is_odd(&self.unscaled) {
            if !is_zero(&(&self.unscaled % &ten)) {
                break;
            }
            self = Self::new(&self.unscaled / &ten, i64::from(self.scale) - 1)?;
        }
        Ok(self)
    }

    pub fn strip_trailing_zeros(&self) -> Result<Self, ScriptError> {
        if is_zero(&self.unscaled) {
            return Ok(Self {
                unscaled: BigInt::ZERO,
                scale: 0,
            });
        }
        self.clone().stripped(i64::from(i32::MIN))
    }

    /// `divide(other, scale, mode)`.
    pub fn divide_scale(
        &self,
        other: &Self,
        scale: i32,
        mode: RoundingMode,
    ) -> Result<Self, ScriptError> {
        let shift = i64::from(scale) + i64::from(other.scale) - i64::from(self.scale);
        let (left, right) = if shift >= 0 {
            (&self.unscaled * ten_to(shift)?, other.unscaled.clone())
        } else {
            (self.unscaled.clone(), &other.unscaled * ten_to(-shift)?)
        };
        Self::new(
            divide_rounded(&checked(left)?, &checked(right)?, mode)?,
            i64::from(scale),
        )
    }

    pub fn divide(&self, other: &Self, context: MathContext) -> Result<Self, ScriptError> {
        let preferred = i64::from(self.scale) - i64::from(other.scale);
        if other.signum() == 0 {
            return Err(arithmetic(if self.signum() == 0 {
                "Division undefined"
            } else {
                "Division by zero"
            }));
        }
        if self.signum() == 0 {
            let scale = preferred.clamp(i64::from(i32::MIN), i64::from(i32::MAX));
            return Self::new(BigInt::ZERO, scale);
        }
        if context.precision == 0 {
            // The quotient ends when the divisor has no factor beside 2 and 5; that many digits
            // are enough to tell.
            let enough =
                u64::from(self.precision()) + (10 * u64::from(other.precision())).div_ceil(3);
            let context = MathContext {
                precision: u32::try_from(enough).unwrap_or(u32::MAX),
                rounding: RoundingMode::Unnecessary,
            };
            let quotient = self.divide(other, context).map_err(|_| {
                arithmetic(
                    "Non-terminating decimal expansion; no exact representable decimal result.",
                )
            })?;
            if preferred > i64::from(quotient.scale) {
                return quotient.set_scale(preferred as i32, RoundingMode::Unnecessary);
            }
            return Ok(quotient);
        }
        // Enough digits for the precision, plus one that shows whether anything was cut.
        let extra = i64::from(context.precision) + 3 + i64::from(other.precision())
            - i64::from(self.precision());
        let extra = extra.max(0);
        let left = checked(&self.unscaled * ten_to(extra)?)?;
        let mut quotient = &left / &other.unscaled;
        let rest = &left % &other.unscaled;
        let mut scale = preferred + extra;
        if !is_zero(&rest) {
            // A digit behind the last one keeps the rounding right.
            let sign = self.signum() * other.signum();
            quotient = quotient * 10 + sign;
            scale += 1;
            return Self::new(quotient, scale)?.round(context);
        }
        Self::new(quotient, scale)?
            .round(context)?
            .stripped(preferred)
    }

    pub fn divide_to_integral(
        &self,
        other: &Self,
        context: MathContext,
    ) -> Result<Self, ScriptError> {
        let preferred = i64::from(self.scale) - i64::from(other.scale);
        if other.signum() == 0 {
            return Err(arithmetic("Division by zero"));
        }
        let quotient = self.divide_scale(other, 0, RoundingMode::Down)?;
        if context.precision > 0 {
            let quotient = quotient.strip_trailing_zeros()?;
            if quotient.precision() > context.precision {
                return Err(arithmetic("Division impossible"));
            }
        }
        if quotient.signum() == 0 || preferred >= 0 {
            let scale = i32::try_from(preferred).map_err(|_| arithmetic("Overflow"))?;
            let grown = quotient.set_scale(scale, RoundingMode::Unnecessary)?;
            if context.precision > 0 && grown.precision() > context.precision {
                return quotient.stripped(preferred);
            }
            return Ok(grown);
        }
        quotient.stripped(preferred)
    }

    pub fn remainder(&self, other: &Self, context: MathContext) -> Result<Self, ScriptError> {
        let quotient = self.divide_to_integral(other, context)?;
        self.subtract(&quotient.multiply(other)?)
    }

    pub fn pow(&self, exponent: i32, context: MathContext) -> Result<Self, ScriptError> {
        if context.precision == 0 {
            let exponent = u32::try_from(exponent)
                .ok()
                .filter(|exponent| *exponent <= 999_999_999)
                .ok_or_else(|| arithmetic("Invalid operation"))?;
            return Self::new(
                power(&self.unscaled, exponent)?,
                i64::from(self.scale) * i64::from(exponent),
            );
        }
        if exponent == 0 {
            return Ok(BigInt::from(1).into());
        }
        let size = exponent.unsigned_abs();
        let length = size.to_string().len() as u32;
        if exponent.unsigned_abs() > 999_999_999 || length > context.precision {
            return Err(arithmetic("Invalid operation"));
        }
        let work = MathContext {
            precision: context.precision + length + 1,
            rounding: context.rounding,
        };
        let mut result: Self = BigInt::from(1).into();
        let mut started = false;
        for bit in (0..31).rev() {
            if started {
                result = result.multiply(&result)?.round(work)?;
            }
            if size >> bit & 1 == 1 {
                started = true;
                result = result.multiply(self)?.round(work)?;
            }
        }
        if exponent < 0 {
            result = Self::from(BigInt::from(1)).divide(&result, work)?;
        }
        result.round(context)
    }

    /// Moves the point to the right, or to the left for a negative `places`.
    pub fn move_point(&self, places: i64) -> Result<Self, ScriptError> {
        if places == 0 {
            return Ok(self.clone());
        }
        let moved = Self::new(self.unscaled.clone(), i64::from(self.scale) - places)?;
        if moved.scale < 0 {
            return moved.set_scale(0, RoundingMode::Unnecessary);
        }
        Ok(moved)
    }

    pub fn scale_by_ten(&self, exponent: i32) -> Result<Self, ScriptError> {
        Self::new(
            self.unscaled.clone(),
            i64::from(self.scale) - i64::from(exponent),
        )
    }

    #[must_use]
    pub fn ulp(&self) -> Self {
        Self {
            unscaled: BigInt::from(1),
            scale: self.scale,
        }
    }

    /// Whole part, or an error when `exact` is asked for and digits would be lost.
    pub fn to_int(&self, exact: bool) -> Result<BigInt, ScriptError> {
        let mode = if exact {
            RoundingMode::Unnecessary
        } else {
            RoundingMode::Down
        };
        Ok(self.set_scale(0, mode)?.unscaled)
    }

    /// Notation without an exponent.
    pub fn to_plain(&self) -> Result<String, ScriptError> {
        if self.scale.unsigned_abs() as u64 > MAX_BITS / 3 {
            return Err(arithmetic("Overflow"));
        }
        let sign = if self.signum() < 0 { "-" } else { "" };
        let digits = self.unscaled.magnitude().to_string();
        if self.scale <= 0 {
            if self.signum() == 0 {
                return Ok("0".to_owned());
            }
            return Ok(format!(
                "{sign}{digits}{}",
                "0".repeat(self.scale.unsigned_abs() as usize)
            ));
        }
        let scale = self.scale as usize;
        let digits = format!("{digits:0>width$}", width = scale + 1);
        let (whole, fraction) = digits.split_at(digits.len() - scale);
        Ok(format!("{sign}{whole}.{fraction}"))
    }

    fn notation(&self, engineering: bool) -> String {
        let digits = self.unscaled.magnitude().to_string();
        let mut adjusted = digits.len() as i64 - 1 - i64::from(self.scale);
        if self.scale == 0 || (self.scale > 0 && adjusted >= -6) {
            return self.to_plain().unwrap_or(digits);
        }
        let sign = if self.signum() < 0 { "-" } else { "" };
        let mut out = String::from(sign);
        if engineering {
            let mut lead = adjusted.rem_euclid(3);
            adjusted -= lead;
            lead += 1;
            if self.signum() == 0 {
                match lead {
                    2 => {
                        out.push_str("0.00");
                        adjusted += 3;
                    }
                    3 => {
                        out.push_str("0.0");
                        adjusted += 3;
                    }
                    _ => out.push_str(&digits),
                }
            } else if lead as usize >= digits.len() {
                out.push_str(&digits);
                out.push_str(&"0".repeat(lead as usize - digits.len()));
            } else {
                let (whole, fraction) = digits.split_at(lead as usize);
                out.push_str(whole);
                out.push('.');
                out.push_str(fraction);
            }
        } else {
            let (whole, fraction) = digits.split_at(1);
            out.push_str(whole);
            if !fraction.is_empty() {
                out.push('.');
                out.push_str(fraction);
            }
        }
        if adjusted != 0 {
            out.push('E');
            if adjusted > 0 {
                out.push('+');
            }
            out.push_str(&adjusted.to_string());
        }
        out
    }

    #[must_use]
    pub fn to_engineering(&self) -> String {
        self.notation(true)
    }
}

impl fmt::Display for BigDecimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.notation(false))
    }
}
