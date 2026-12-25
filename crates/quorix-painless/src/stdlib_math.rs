//! Painless `Math`, primitive wrapper parsing, and Java-compatible numeric helpers.
//!
//! Every operation returns a deterministic [`ScriptError`] on invalid input. The
//! parser helpers reproduce Java's `Integer.parseInt`, `Long.parseLong`,
//! `Double.parseDouble`, `Float.parseFloat`, and `Boolean.parseBoolean`
//! contracts, including radix validation and `NumberFormatException` failures.

#![deny(unsafe_code)]

use std::cmp::Ordering;

use crate::runtime_error::ScriptError;

/// Java `Math.PI`: the ratio of a circle's circumference to its diameter.
pub const PI: f64 = std::f64::consts::PI;
/// Java `Math.E`: the base of natural logarithms.
pub const E: f64 = std::f64::consts::E;

fn number_format(message: impl Into<String>) -> ScriptError {
    ScriptError::NumberFormat(message.into())
}

fn illegal_argument(message: impl Into<String>) -> ScriptError {
    ScriptError::IllegalArgumentMessage(message.into())
}

/// Java `Math` static-method and constant namespace.
///
/// Rust does not permit Java-style overloading, so overloads are exposed with
/// explicit suffixes (`abs_i32`, `abs_i64`, `abs_f32`, `abs_f64`, ...).
/// The equivalent free functions are re-exported from this module as well.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Math;

impl Math {
    /// Java `Math.PI`.
    pub const PI: f64 = PI;
    /// Java `Math.E`.
    pub const E: f64 = E;

    /// Java `Math.abs(int)`.
    #[must_use]
    pub const fn abs_i32(value: i32) -> i32 {
        value.wrapping_abs()
    }

    /// Java `Math.abs(long)`.
    #[must_use]
    pub const fn abs_i64(value: i64) -> i64 {
        value.wrapping_abs()
    }

    /// Java `Math.abs(float)`.
    #[must_use]
    pub fn abs_f32(value: f32) -> f32 {
        value.abs()
    }

    /// Java `Math.abs(double)`.
    #[must_use]
    pub fn abs_f64(value: f64) -> f64 {
        value.abs()
    }

    /// Java `Math.min(int, int)`.
    #[must_use]
    pub const fn min_i32(a: i32, b: i32) -> i32 {
        if a < b { a } else { b }
    }

    /// Java `Math.min(long, long)`.
    #[must_use]
    pub const fn min_i64(a: i64, b: i64) -> i64 {
        if a < b { a } else { b }
    }

    /// Java `Math.min(float, float)` (NaN propagates, `-0.0 < +0.0`).
    #[must_use]
    pub fn min_f32(a: f32, b: f32) -> f32 {
        min_f32(a, b)
    }

    /// Java `Math.min(double, double)` (NaN propagates, `-0.0 < +0.0`).
    #[must_use]
    pub fn min_f64(a: f64, b: f64) -> f64 {
        min_f64(a, b)
    }

    /// Java `Math.max(int, int)`.
    #[must_use]
    pub const fn max_i32(a: i32, b: i32) -> i32 {
        if a > b { a } else { b }
    }

    /// Java `Math.max(long, long)`.
    #[must_use]
    pub const fn max_i64(a: i64, b: i64) -> i64 {
        if a > b { a } else { b }
    }

    /// Java `Math.max(float, float)` (NaN propagates, `+0.0 > -0.0`).
    #[must_use]
    pub fn max_f32(a: f32, b: f32) -> f32 {
        max_f32(a, b)
    }

    /// Java `Math.max(double, double)` (NaN propagates, `+0.0 > -0.0`).
    #[must_use]
    pub fn max_f64(a: f64, b: f64) -> f64 {
        max_f64(a, b)
    }

    /// Java `Math.ceil(double)`.
    #[must_use]
    pub fn ceil(value: f64) -> f64 {
        value.ceil()
    }

    /// Java `Math.floor(double)`.
    #[must_use]
    pub fn floor(value: f64) -> f64 {
        value.floor()
    }

    /// Java `Math.rint(double)` (round-half-to-even).
    #[must_use]
    pub fn rint(value: f64) -> f64 {
        value.round_ties_even()
    }

    /// Java `Math.round(double)` returning `long`.
    #[must_use]
    pub fn round_f64(value: f64) -> i64 {
        if value.is_nan() {
            return 0;
        }
        // Java uses floor(a + 0.5) with saturation at the long bounds.
        let rounded = (value + 0.5).floor();
        if rounded >= 9_223_372_036_854_775_807.0 {
            i64::MAX
        } else if rounded <= -9_223_372_036_854_775_808.0 {
            i64::MIN
        } else {
            rounded as i64
        }
    }

    /// Java `Math.round(float)` returning `int`.
    #[must_use]
    pub fn round_f32(value: f32) -> i32 {
        if value.is_nan() {
            return 0;
        }
        let rounded = (value + 0.5).floor();
        if rounded >= 2_147_483_647.0 {
            i32::MAX
        } else if rounded <= -2_147_483_648.0 {
            i32::MIN
        } else {
            rounded as i32
        }
    }

    /// Java `Math.sqrt(double)`.
    #[must_use]
    pub fn sqrt(value: f64) -> f64 {
        value.sqrt()
    }

    /// Java `Math.cbrt(double)`.
    #[must_use]
    pub fn cbrt(value: f64) -> f64 {
        value.cbrt()
    }

    /// Java `Math.pow(double, double)`.
    #[must_use]
    pub fn pow(base: f64, exponent: f64) -> f64 {
        base.powf(exponent)
    }

    /// Java `Math.exp(double)`.
    #[must_use]
    pub fn exp(value: f64) -> f64 {
        value.exp()
    }

    /// Java `Math.expm1(double)`.
    #[must_use]
    pub fn expm1(value: f64) -> f64 {
        value.exp_m1()
    }

    /// Java `Math.log(double)`.
    #[must_use]
    pub fn log(value: f64) -> f64 {
        value.ln()
    }

    /// Java `Math.log10(double)`.
    #[must_use]
    pub fn log10(value: f64) -> f64 {
        value.log10()
    }

    /// Java `Math.log1p(double)`.
    #[must_use]
    pub fn log1p(value: f64) -> f64 {
        value.ln_1p()
    }

    /// Java `Math.sin(double)`.
    #[must_use]
    pub fn sin(value: f64) -> f64 {
        value.sin()
    }

    /// Java `Math.cos(double)`.
    #[must_use]
    pub fn cos(value: f64) -> f64 {
        value.cos()
    }

    /// Java `Math.tan(double)`.
    #[must_use]
    pub fn tan(value: f64) -> f64 {
        value.tan()
    }

    /// Java `Math.asin(double)`.
    #[must_use]
    pub fn asin(value: f64) -> f64 {
        value.asin()
    }

    /// Java `Math.acos(double)`.
    #[must_use]
    pub fn acos(value: f64) -> f64 {
        value.acos()
    }

    /// Java `Math.atan(double)`.
    #[must_use]
    pub fn atan(value: f64) -> f64 {
        value.atan()
    }

    /// Java `Math.atan2(double, double)`.
    #[must_use]
    pub fn atan2(y: f64, x: f64) -> f64 {
        y.atan2(x)
    }

    /// Java `Math.sinh(double)`.
    #[must_use]
    pub fn sinh(value: f64) -> f64 {
        value.sinh()
    }

    /// Java `Math.cosh(double)`.
    #[must_use]
    pub fn cosh(value: f64) -> f64 {
        value.cosh()
    }

    /// Java `Math.tanh(double)`.
    #[must_use]
    pub fn tanh(value: f64) -> f64 {
        value.tanh()
    }

    /// Java `Math.hypot(double, double)`.
    #[must_use]
    pub fn hypot(x: f64, y: f64) -> f64 {
        x.hypot(y)
    }

    /// Java `Math.signum(double)` preserving signed zero and NaN.
    #[must_use]
    pub fn signum(value: f64) -> f64 {
        signum(value)
    }

    /// Java `Math.toDegrees(double)`.
    #[must_use]
    pub fn to_degrees(radians: f64) -> f64 {
        to_degrees(radians)
    }

    /// Java `Math.toRadians(double)`.
    #[must_use]
    pub fn to_radians(degrees: f64) -> f64 {
        to_radians(degrees)
    }

    /// Java `Math.floorDiv(int, int)`.
    pub fn floor_div_i32(a: i32, b: i32) -> Result<i32, ScriptError> {
        floor_div_i32(a, b)
    }

    /// Java `Math.floorMod(int, int)`.
    pub fn floor_mod_i32(a: i32, b: i32) -> Result<i32, ScriptError> {
        floor_mod_i32(a, b)
    }

    /// Java `Math.copySign(double, double)`.
    #[must_use]
    pub fn copy_sign(magnitude: f64, sign: f64) -> f64 {
        magnitude.copysign(sign)
    }

    /// Java `Math.ulp(double)`.
    #[must_use]
    pub fn ulp(value: f64) -> f64 {
        if value.is_nan() {
            return f64::NAN;
        }
        if value.is_infinite() {
            return f64::INFINITY;
        }
        let abs = value.abs();
        if abs == f64::MAX {
            return f64::from_bits(abs.to_bits() - 1) - abs;
        }
        f64::from_bits(abs.to_bits() + 1) - abs
    }

    /// Java `Math.addExact(int, int)`.
    pub fn add_exact_i32(a: i32, b: i32) -> Result<i32, ScriptError> {
        a.checked_add(b)
            .ok_or_else(|| illegal_argument("integer overflow"))
    }

    /// Java `Math.subtractExact(int, int)`.
    pub fn subtract_exact_i32(a: i32, b: i32) -> Result<i32, ScriptError> {
        a.checked_sub(b)
            .ok_or_else(|| illegal_argument("integer overflow"))
    }

    /// Java `Math.multiplyExact(int, int)`.
    pub fn multiply_exact_i32(a: i32, b: i32) -> Result<i32, ScriptError> {
        a.checked_mul(b)
            .ok_or_else(|| illegal_argument("integer overflow"))
    }

    /// Java `Math.toIntExact(long)`.
    pub fn to_int_exact(value: i64) -> Result<i32, ScriptError> {
        i32::try_from(value).map_err(|_| illegal_argument("integer overflow"))
    }
}

/// Java `Math.min(float, float)`.
#[must_use]
pub fn min_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        return f32::NAN;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        };
    }
    if a < b { a } else { b }
}

/// Java `Math.max(float, float)`.
#[must_use]
pub fn max_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        return f32::NAN;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        };
    }
    if a > b { a } else { b }
}

/// Java `Math.min(double, double)`.
#[must_use]
pub fn min_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        };
    }
    if a < b { a } else { b }
}

/// Java `Math.max(double, double)`.
#[must_use]
pub fn max_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        };
    }
    if a > b { a } else { b }
}

/// Java `Math.signum(double)`.
#[must_use]
pub fn signum(value: f64) -> f64 {
    if value.is_nan() {
        f64::NAN
    } else if value > 0.0 {
        1.0
    } else if value < 0.0 {
        -1.0
    } else {
        value
    }
}

/// Java `Math.toDegrees(double)`.
#[must_use]
pub fn to_degrees(radians: f64) -> f64 {
    radians * 180.0 / PI
}

/// Java `Math.toRadians(double)`.
#[must_use]
pub fn to_radians(degrees: f64) -> f64 {
    degrees / 180.0 * PI
}

/// Java `Math.floorDiv(int, int)`.
pub fn floor_div_i32(a: i32, b: i32) -> Result<i32, ScriptError> {
    if b == 0 {
        return Err(ScriptError::DivisionByZero);
    }
    if a == i32::MIN && b == -1 {
        return Ok(i32::MIN);
    }
    let quotient = a / b;
    let remainder = a % b;
    if remainder != 0 && ((a ^ b) < 0) {
        Ok(quotient - 1)
    } else {
        Ok(quotient)
    }
}

/// Java `Math.floorMod(int, int)`.
pub fn floor_mod_i32(a: i32, b: i32) -> Result<i32, ScriptError> {
    if b == 0 {
        return Err(ScriptError::DivisionByZero);
    }
    if a == i32::MIN && b == -1 {
        return Ok(0);
    }
    let remainder = a % b;
    if remainder != 0 && ((remainder ^ b) < 0) {
        Ok(remainder + b)
    } else {
        Ok(remainder)
    }
}

// ---------------------------------------------------------------------------
// Java primitive wrapper classes: Integer, Long, Float, Double, Boolean
// ---------------------------------------------------------------------------

/// Java `Integer` parsing and helper namespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Integer;

impl Integer {
    /// Java `Integer.MAX_VALUE`.
    pub const MAX_VALUE: i32 = i32::MAX;
    /// Java `Integer.MIN_VALUE`.
    pub const MIN_VALUE: i32 = i32::MIN;
    /// Java `Integer.SIZE`.
    pub const SIZE: i32 = 32;
    /// Java `Integer.BYTES`.
    pub const BYTES: i32 = 4;

    /// Java `Integer.parseInt(String)`.
    pub fn parse_int(s: &str) -> Result<i32, ScriptError> {
        parse_int(s)
    }

    /// Java `Integer.parseInt(String, int)`.
    pub fn parse_int_radix(s: &str, radix: u32) -> Result<i32, ScriptError> {
        parse_int_radix(s, radix)
    }

    /// Java-style alias for [`Integer::parse_int`].
    #[allow(non_snake_case)]
    pub fn parseInt(s: &str) -> Result<i32, ScriptError> {
        parse_int(s)
    }

    /// Java-style alias for [`Integer::parse_int_radix`].
    #[allow(non_snake_case)]
    pub fn parseIntRadix(s: &str, radix: u32) -> Result<i32, ScriptError> {
        parse_int_radix(s, radix)
    }

    /// Java `Integer.toString(int)`.
    #[must_use]
    pub fn to_string(value: i32) -> String {
        value.to_string()
    }

    /// Java `Integer.toString(int, int)`.
    pub fn to_string_radix(value: i32, radix: u32) -> Result<String, ScriptError> {
        format_radix(i64::from(value), radix)
    }

    /// Java `Integer.compare(int, int)`.
    #[must_use]
    pub const fn compare(a: i32, b: i32) -> i32 {
        if a < b {
            -1
        } else if a > b {
            1
        } else {
            0
        }
    }

    /// Java `Integer.decode(String)`.
    pub fn decode(s: &str) -> Result<i32, ScriptError> {
        decode_int(s)
    }
}

/// Java `Long` parsing and helper namespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Long;

impl Long {
    /// Java `Long.MAX_VALUE`.
    pub const MAX_VALUE: i64 = i64::MAX;
    /// Java `Long.MIN_VALUE`.
    pub const MIN_VALUE: i64 = i64::MIN;
    /// Java `Long.SIZE`.
    pub const SIZE: i32 = 64;
    /// Java `Long.BYTES`.
    pub const BYTES: i32 = 8;

    /// Java `Long.parseLong(String)`.
    pub fn parse_long(s: &str) -> Result<i64, ScriptError> {
        parse_long(s)
    }

    /// Java `Long.parseLong(String, int)`.
    pub fn parse_long_radix(s: &str, radix: u32) -> Result<i64, ScriptError> {
        parse_long_radix(s, radix)
    }

    /// Java-style alias for [`Long::parse_long`].
    #[allow(non_snake_case)]
    pub fn parseLong(s: &str) -> Result<i64, ScriptError> {
        parse_long(s)
    }

    /// Java-style alias for [`Long::parse_long_radix`].
    #[allow(non_snake_case)]
    pub fn parseLongRadix(s: &str, radix: u32) -> Result<i64, ScriptError> {
        parse_long_radix(s, radix)
    }

    /// Java `Long.toString(long)`.
    #[must_use]
    pub fn to_string(value: i64) -> String {
        value.to_string()
    }

    /// Java `Long.toString(long, int)`.
    pub fn to_string_radix(value: i64, radix: u32) -> Result<String, ScriptError> {
        format_radix(value, radix)
    }

    /// Java `Long.compare(long, long)`.
    #[must_use]
    pub const fn compare(a: i64, b: i64) -> i32 {
        if a < b {
            -1
        } else if a > b {
            1
        } else {
            0
        }
    }
}

/// Java `Float` parsing and helper namespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Float;

impl Float {
    /// Java `Float.MAX_VALUE`.
    pub const MAX_VALUE: f32 = f32::MAX;
    /// Java `Float.MIN_VALUE`.
    pub const MIN_VALUE: f32 = f32::MIN_POSITIVE;
    /// Java `Float.POSITIVE_INFINITY`.
    pub const POSITIVE_INFINITY: f32 = f32::INFINITY;
    /// Java `Float.NEGATIVE_INFINITY`.
    pub const NEGATIVE_INFINITY: f32 = f32::NEG_INFINITY;
    /// Java `Float.NaN`.
    pub const NAN: f32 = f32::NAN;

    /// Java `Float.parseFloat(String)`.
    pub fn parse_float(s: &str) -> Result<f32, ScriptError> {
        parse_float(s)
    }

    /// Java-style alias for [`Float::parse_float`].
    #[allow(non_snake_case)]
    pub fn parseFloat(s: &str) -> Result<f32, ScriptError> {
        parse_float(s)
    }

    /// Java `Float.toString(float)`.
    #[must_use]
    pub fn to_string(value: f32) -> String {
        java_float_to_string(value)
    }

    /// Java `Float.compare(float, float)`.
    #[must_use]
    pub fn compare(a: f32, b: f32) -> i32 {
        compare_f32(a, b)
    }

    /// Java `Float.isNaN(float)`.
    #[must_use]
    pub fn is_nan(value: f32) -> bool {
        value.is_nan()
    }

    /// Java-style alias for [`Float::is_nan`].
    #[allow(non_snake_case)]
    #[must_use]
    pub fn isNaN(value: f32) -> bool {
        value.is_nan()
    }

    /// Java `Float.isInfinite(float)`.
    #[must_use]
    pub fn is_infinite(value: f32) -> bool {
        value.is_infinite()
    }

    /// Java-style alias for [`Float::is_infinite`].
    #[allow(non_snake_case)]
    #[must_use]
    pub fn isInfinite(value: f32) -> bool {
        value.is_infinite()
    }

    /// Java `Float.isFinite(float)`.
    #[must_use]
    pub fn is_finite(value: f32) -> bool {
        value.is_finite()
    }

    /// Java-style alias for [`Float::is_finite`].
    #[allow(non_snake_case)]
    #[must_use]
    pub fn isFinite(value: f32) -> bool {
        value.is_finite()
    }
}

/// Java `Double` parsing and helper namespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Double;

impl Double {
    /// Java `Double.MAX_VALUE`.
    pub const MAX_VALUE: f64 = f64::MAX;
    /// Java `Double.MIN_VALUE`.
    pub const MIN_VALUE: f64 = f64::MIN_POSITIVE;
    /// Java `Double.POSITIVE_INFINITY`.
    pub const POSITIVE_INFINITY: f64 = f64::INFINITY;
    /// Java `Double.NEGATIVE_INFINITY`.
    pub const NEGATIVE_INFINITY: f64 = f64::NEG_INFINITY;
    /// Java `Double.NaN`.
    pub const NAN: f64 = f64::NAN;

    /// Java `Double.parseDouble(String)`.
    pub fn parse_double(s: &str) -> Result<f64, ScriptError> {
        parse_double(s)
    }

    /// Java-style alias for [`Double::parse_double`].
    #[allow(non_snake_case)]
    pub fn parseDouble(s: &str) -> Result<f64, ScriptError> {
        parse_double(s)
    }

    /// Java `Double.toString(double)`.
    #[must_use]
    pub fn to_string(value: f64) -> String {
        java_double_to_string(value)
    }

    /// Java `Double.compare(double, double)`.
    #[must_use]
    pub fn compare(a: f64, b: f64) -> i32 {
        compare_f64(a, b)
    }

    /// Java `Double.isNaN(double)`.
    #[must_use]
    pub fn is_nan(value: f64) -> bool {
        value.is_nan()
    }

    /// Java-style alias for [`Double::is_nan`].
    #[allow(non_snake_case)]
    #[must_use]
    pub fn isNaN(value: f64) -> bool {
        value.is_nan()
    }

    /// Java `Double.isInfinite(double)`.
    #[must_use]
    pub fn is_infinite(value: f64) -> bool {
        value.is_infinite()
    }

    /// Java-style alias for [`Double::is_infinite`].
    #[allow(non_snake_case)]
    #[must_use]
    pub fn isInfinite(value: f64) -> bool {
        value.is_infinite()
    }

    /// Java `Double.isFinite(double)`.
    #[must_use]
    pub fn is_finite(value: f64) -> bool {
        value.is_finite()
    }

    /// Java-style alias for [`Double::is_finite`].
    #[allow(non_snake_case)]
    #[must_use]
    pub fn isFinite(value: f64) -> bool {
        value.is_finite()
    }

    /// Java `Double.doubleToLongBits(double)`.
    #[must_use]
    pub fn double_to_long_bits(value: f64) -> i64 {
        if value.is_nan() {
            0x7ff8_0000_0000_0000_u64 as i64
        } else {
            value.to_bits() as i64
        }
    }

    /// Java `Double.doubleToRawLongBits(double)`.
    #[must_use]
    pub fn double_to_raw_long_bits(value: f64) -> i64 {
        value.to_bits() as i64
    }

    /// Java `Double.longBitsToDouble(long)`.
    #[must_use]
    pub fn long_bits_to_double(bits: i64) -> f64 {
        f64::from_bits(bits as u64)
    }
}

/// Java `Boolean` parsing and helper namespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Boolean;

impl Boolean {
    /// Java `Boolean.TRUE`.
    pub const TRUE: bool = true;
    /// Java `Boolean.FALSE`.
    pub const FALSE: bool = false;

    /// Java `Boolean.parseBoolean(String)` (case-insensitive `"true"`).
    #[must_use]
    pub fn parse_boolean(s: &str) -> bool {
        parse_boolean(s)
    }

    /// Java-style alias for [`Boolean::parse_boolean`].
    #[allow(non_snake_case)]
    #[must_use]
    pub fn parseBoolean(s: &str) -> bool {
        parse_boolean(s)
    }

    /// Java `Boolean.toString(boolean)`.
    #[must_use]
    pub fn to_string(value: bool) -> String {
        if value { "true" } else { "false" }.to_owned()
    }

    /// Java `Boolean.compare(boolean, boolean)`.
    #[must_use]
    pub const fn compare(a: bool, b: bool) -> i32 {
        match (a, b) {
            (false, true) => -1,
            (true, false) => 1,
            _ => 0,
        }
    }

    /// Java `Boolean.logicalAnd`.
    #[must_use]
    pub const fn logical_and(a: bool, b: bool) -> bool {
        a && b
    }

    /// Java `Boolean.logicalOr`.
    #[must_use]
    pub const fn logical_or(a: bool, b: bool) -> bool {
        a || b
    }

    /// Java `Boolean.logicalXor`.
    #[must_use]
    pub const fn logical_xor(a: bool, b: bool) -> bool {
        a ^ b
    }
}

// ---------------------------------------------------------------------------
// Free-function primitive parsing and helpers
// ---------------------------------------------------------------------------

fn validate_radix(radix: u32) -> Result<u32, ScriptError> {
    if !(2..=36).contains(&radix) {
        return Err(illegal_argument(format!("radix {radix} out of range")));
    }
    Ok(radix)
}

fn parse_signed_radix(s: &str, radix: u32) -> Result<(bool, &str), ScriptError> {
    if s.is_empty() {
        return Err(number_format("empty string"));
    }
    let bytes = s.as_bytes();
    let (negative, digits) = match bytes[0] {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    if digits.is_empty() {
        return Err(number_format(format!("For input string: \"{s}\"")));
    }
    // Reject non-ASCII digits and reject radix-prefixed/underscore syntax.
    let valid = digits.bytes().all(|b| (b as char).is_digit(radix));
    if !valid {
        return Err(number_format(format!("For input string: \"{s}\"")));
    }
    Ok((negative, digits))
}

fn accumulate_i128(
    digits: &str,
    radix: u32,
    negative: bool,
    limit: i128,
) -> Result<i128, ScriptError> {
    let mut value: i128 = 0;
    for b in digits.bytes() {
        let digit = i128::from(
            (b as char)
                .to_digit(radix)
                .ok_or_else(|| number_format(format!("For input string: \"{digits}\"")))?,
        );
        value = value
            .checked_mul(i128::from(radix))
            .and_then(|v| v.checked_add(digit))
            .ok_or_else(|| {
                number_format(format!(
                    "For input string: \"{}\"",
                    prefixed(negative, digits)
                ))
            })?;
        if value > limit {
            return Err(number_format(format!(
                "For input string: \"{}\"",
                prefixed(negative, digits)
            )));
        }
    }
    Ok(if negative { -value } else { value })
}

fn prefixed(negative: bool, digits: &str) -> String {
    if negative {
        format!("-{digits}")
    } else {
        digits.to_owned()
    }
}

/// Java `Integer.parseInt(String)`.
pub fn parse_int(s: &str) -> Result<i32, ScriptError> {
    parse_int_radix(s, 10)
}

/// Java `Integer.parseInt(String, int)`.
pub fn parse_int_radix(s: &str, radix: u32) -> Result<i32, ScriptError> {
    let radix = validate_radix(radix)?;
    let (negative, digits) = parse_signed_radix(s, radix)?;
    let limit: i128 = if negative {
        i128::from(i32::MAX) + 1
    } else {
        i128::from(i32::MAX)
    };
    let value = accumulate_i128(digits, radix, negative, limit)?;
    i32::try_from(value).map_err(|_| {
        number_format(format!(
            "For input string: \"{}\"",
            prefixed(negative, digits)
        ))
    })
}

/// Java `Long.parseLong(String)`.
pub fn parse_long(s: &str) -> Result<i64, ScriptError> {
    parse_long_radix(s, 10)
}

/// Java `Long.parseLong(String, int)`.
pub fn parse_long_radix(s: &str, radix: u32) -> Result<i64, ScriptError> {
    let radix = validate_radix(radix)?;
    let (negative, digits) = parse_signed_radix(s, radix)?;
    let limit: i128 = if negative {
        i128::from(i64::MAX) + 1
    } else {
        i128::from(i64::MAX)
    };
    let value = accumulate_i128(digits, radix, negative, limit)?;
    i64::try_from(value).map_err(|_| {
        number_format(format!(
            "For input string: \"{}\"",
            prefixed(negative, digits)
        ))
    })
}

fn format_radix(value: i64, radix: u32) -> Result<String, ScriptError> {
    let radix = validate_radix(radix)?;
    if value == 0 {
        return Ok("0".to_owned());
    }
    let negative = value < 0;
    // Work in u128 so i64::MIN round-trips without overflowing.
    let mut magnitude = i128::from(value).unsigned_abs();
    let mut digits = Vec::new();
    let radix_u128 = u128::from(radix);
    while magnitude > 0 {
        let digit = (magnitude % radix_u128) as u8;
        digits.push(char::from_digit(u32::from(digit), radix).unwrap_or('0'));
        magnitude /= radix_u128;
    }
    if negative {
        digits.push('-');
    }
    digits.reverse();
    Ok(digits.into_iter().collect())
}

fn decode_int(s: &str) -> Result<i32, ScriptError> {
    let (negative, rest) = match s.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, s.strip_prefix('+').unwrap_or(s)),
    };
    let (radix, digits) =
        if let Some(hex) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
            (16, hex)
        } else if let Some(bin) = rest.strip_prefix("0b").or_else(|| rest.strip_prefix("0B")) {
            (2, bin)
        } else if let Some(oct) = rest.strip_prefix('0') {
            if oct.is_empty() {
                return Ok(0);
            }
            (8, oct)
        } else {
            (10, rest)
        };
    let text = if negative {
        format!("-{digits}")
    } else {
        digits.to_owned()
    };
    parse_int_radix(&text, radix)
}

fn trim_java_whitespace(s: &str) -> &str {
    s.trim_matches(|c: char| u32::from(c) <= 0x20)
}

fn parse_java_float_parts(s: &str) -> Result<String, ScriptError> {
    let trimmed = trim_java_whitespace(s);
    if trimmed.is_empty() {
        return Err(number_format(format!("empty String: \"{s}\"")));
    }
    let mut owned = trimmed.to_owned();
    if let Some(last) = owned.as_bytes().last()
        && matches!(last, b'f' | b'F' | b'd' | b'D')
        && owned.len() > 1
    {
        // Keep suffixes only for decimal/exponent forms; "Infinity" ends in
        // 'y' and "NaN" ends in 'N', so this cannot corrupt specials.
        owned.pop();
    }
    let normalized = match owned.as_str() {
        "NaN" | "+NaN" | "-NaN" => "NaN".to_owned(),
        "Infinity" | "+Infinity" => "inf".to_owned(),
        "-Infinity" => "-inf".to_owned(),
        other => {
            // Reject Java-incompatible spellings (underscores, lowercase
            // inf/nan are accepted by `f64::from_str` but not by Java).
            if other.contains('_')
                || other.eq_ignore_ascii_case("nan")
                || other.eq_ignore_ascii_case("inf")
                || other.eq_ignore_ascii_case("infinity")
                || other.eq_ignore_ascii_case("+infinity")
                || other.eq_ignore_ascii_case("-infinity")
            {
                return Err(number_format(format!("For input string: \"{s}\"")));
            }
            other.to_owned()
        }
    };
    Ok(normalized)
}

/// Java `Double.parseDouble(String)`.
pub fn parse_double(s: &str) -> Result<f64, ScriptError> {
    let candidate = parse_java_float_parts(s)?;
    if candidate == "NaN" {
        return Ok(f64::NAN);
    }
    if candidate == "inf" {
        return Ok(f64::INFINITY);
    }
    if candidate == "-inf" {
        return Ok(f64::NEG_INFINITY);
    }
    candidate
        .parse::<f64>()
        .map_err(|_| number_format(format!("For input string: \"{s}\"")))
}

/// Java `Float.parseFloat(String)`.
pub fn parse_float(s: &str) -> Result<f32, ScriptError> {
    let candidate = parse_java_float_parts(s)?;
    if candidate == "NaN" {
        return Ok(f32::NAN);
    }
    if candidate == "inf" {
        return Ok(f32::INFINITY);
    }
    if candidate == "-inf" {
        return Ok(f32::NEG_INFINITY);
    }
    candidate
        .parse::<f32>()
        .map_err(|_| number_format(format!("For input string: \"{s}\"")))
}

/// Java `Boolean.parseBoolean(String)`.
#[must_use]
pub fn parse_boolean(s: &str) -> bool {
    s.eq_ignore_ascii_case("true")
}

/// Java `Double.toString(double)`.
#[must_use]
pub fn java_double_to_string(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_owned();
    }
    if value == f64::INFINITY {
        return "Infinity".to_owned();
    }
    if value == f64::NEG_INFINITY {
        return "-Infinity".to_owned();
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0".to_owned()
        } else {
            "0.0".to_owned()
        };
    }
    let abs = value.abs();
    if (1e-3..1e7).contains(&abs) {
        let mut text = format!("{value}");
        if !text.contains('.') {
            text.push_str(".0");
        }
        return text;
    }
    let mut raw = format!("{value:E}");
    // Java writes two digits at least, and the nearest ones.
    let two = format!("{value:.1E}");
    if !raw.contains('.') && two.parse::<f64>() == Ok(value) {
        raw = two;
    }
    if let Some((mantissa, exponent)) = raw.split_once('E') {
        let mantissa = if mantissa.contains('.') {
            mantissa.to_owned()
        } else {
            format!("{mantissa}.0")
        };
        format!("{mantissa}E{exponent}")
    } else {
        raw
    }
}

/// Java `Float.toString(float)`.
#[must_use]
pub fn java_float_to_string(value: f32) -> String {
    if value.is_nan() {
        return "NaN".to_owned();
    }
    if value == f32::INFINITY {
        return "Infinity".to_owned();
    }
    if value == f32::NEG_INFINITY {
        return "-Infinity".to_owned();
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0".to_owned()
        } else {
            "0.0".to_owned()
        };
    }
    let mut text = format!("{value}");
    if !text.contains('.') {
        text.push_str(".0");
    }
    if (1e-3..1e7).contains(&value.abs()) {
        return text;
    }
    let mut raw = format!("{value:E}");
    let two = format!("{value:.1E}");
    if !raw.contains('.') && two.parse::<f32>() == Ok(value) {
        raw = two;
    }
    match raw.split_once('E') {
        Some((mantissa, exponent)) if !mantissa.contains('.') => {
            format!("{mantissa}.0E{exponent}")
        }
        _ => raw,
    }
}

/// Java `Double.compare(double, double)`.
#[must_use]
pub fn compare_f64(a: f64, b: f64) -> i32 {
    match a.partial_cmp(&b) {
        Some(Ordering::Less) => -1,
        Some(Ordering::Greater) => 1,
        Some(Ordering::Equal) => {
            // Distinguish -0.0 from +0.0 like Double.compare.
            if a == 0.0 && b == 0.0 {
                let a_bits = a.to_bits();
                let b_bits = b.to_bits();
                if a_bits == b_bits {
                    0
                } else if a.is_sign_negative() {
                    -1
                } else {
                    1
                }
            } else {
                0
            }
        }
        None => match (a.is_nan(), b.is_nan()) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => -1,
            (false, false) => 0,
        },
    }
}

/// Java `Float.compare(float, float)`.
#[must_use]
pub fn compare_f32(a: f32, b: f32) -> i32 {
    compare_f64(f64::from(a), f64::from(b))
}

/// Java-style `toString` for `double`.
#[must_use]
pub fn double_to_string(value: f64) -> String {
    java_double_to_string(value)
}

/// Java-style `toString` for `float`.
#[must_use]
pub fn float_to_string(value: f32) -> String {
    java_float_to_string(value)
}

/// Java-style `isNaN` for `double`.
#[must_use]
pub fn is_nan(value: f64) -> bool {
    value.is_nan()
}

/// Java-style `isInfinite` for `double`.
#[must_use]
pub fn is_infinite(value: f64) -> bool {
    value.is_infinite()
}

/// Java-style `isFinite` for `double`.
#[must_use]
pub fn is_finite(value: f64) -> bool {
    value.is_finite()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn math_constants_and_rounding() {
        assert!((Math::PI - std::f64::consts::PI).abs() < f64::EPSILON);
        assert!((Math::E - std::f64::consts::E).abs() < f64::EPSILON);
        assert_eq!(Math::round_f64(2.5), 3);
        assert_eq!(Math::round_f64(-2.5), -2);
        assert_eq!(Math::round_f64(f64::NAN), 0);
        assert_eq!(Math::rint(2.5), 2.0);
        assert_eq!(Math::rint(3.5), 4.0);
        assert_eq!(Math::signum(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(Math::signum(0.0).to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn primitive_parsing_matches_java_semantics() {
        assert_eq!(parse_int("42"), Ok(42));
        assert_eq!(parse_int("-2147483648"), Ok(i32::MIN));
        assert!(matches!(
            parse_int("2147483648"),
            Err(ScriptError::NumberFormat(_))
        ));
        assert_eq!(parse_long_radix("ff", 16), Ok(255));
        assert_eq!(parse_int_radix("1010", 2), Ok(10));
        assert_eq!(parse_double(" 1.5d "), Ok(1.5));
        assert!(parse_double("NaN").expect("NaN").is_nan());
        assert_eq!(parse_double("-Infinity"), Ok(f64::NEG_INFINITY));
        assert!(matches!(
            parse_double("not-a-number"),
            Err(ScriptError::NumberFormat(_))
        ));
        assert!(parse_boolean("TRUE"));
        assert!(!parse_boolean("yes"));
    }
}
