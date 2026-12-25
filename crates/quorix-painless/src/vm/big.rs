//! `java.math` in the interpreter.

use super::ext::{Found, Native, illegal, java_error};
use super::*;
use crate::stdlib_big::{BigDecimal, BigInt, MathContext, RoundingMode, checked, low_bits, power};

pub(super) fn constant(owner: &str, field: &str) -> Option<Native> {
    let small = || {
        Some(match field {
            "ZERO" => BigInt::from(0),
            "ONE" => BigInt::from(1),
            "TWO" => BigInt::from(2),
            "TEN" => BigInt::from(10),
            _ => return None,
        })
    };
    Some(match owner {
        "BigInteger" => Native::Integer(small()?),
        "BigDecimal" => Native::Decimal(small()?.into()),
        "MathContext" => Native::MathContext(match field {
            "UNLIMITED" => MathContext::UNLIMITED,
            "DECIMAL32" => half_even(7),
            "DECIMAL64" => half_even(16),
            "DECIMAL128" => half_even(34),
            _ => return None,
        }),
        "RoundingMode" => Native::Constant("RoundingMode", RoundingMode::named(field)?.name()),
        _ => return None,
    })
}

const fn half_even(precision: u32) -> MathContext {
    MathContext {
        precision,
        rounding: RoundingMode::HalfEven,
    }
}

fn out_of_range(kind: &str) -> ScriptError {
    java_error(
        "arithmetic_exception",
        format!("BigInteger out of {kind} range"),
    )
}

impl Executor<'_, '_> {
    pub(super) fn decimal_arg(
        &self,
        args: &[RegValue],
        at: usize,
    ) -> Result<BigDecimal, ScriptError> {
        let value = arg_at(args, at)?;
        match self.native_of(value) {
            Some(Native::Decimal(value)) => Ok(value.clone()),
            _ if value.is_null() => Err(ScriptError::NullPointer),
            _ => Err(ScriptError::TypeError),
        }
    }

    fn big_arg(&self, args: &[RegValue], at: usize) -> Result<BigInt, ScriptError> {
        let value = arg_at(args, at)?;
        match (self.native_of(value), value) {
            (Some(Native::Integer(value)), _) => Ok(value.clone()),
            (_, RegValue::UnsignedLong(value)) => Ok((*value).into()),
            _ if value.is_null() => Err(ScriptError::NullPointer),
            _ => Err(ScriptError::TypeError),
        }
    }

    pub(super) fn rounding_arg(
        &self,
        args: &[RegValue],
        at: usize,
    ) -> Result<RoundingMode, ScriptError> {
        match self.native_of(arg_at(args, at)?) {
            Some(Native::Constant("RoundingMode", name)) => {
                RoundingMode::named(name).ok_or(ScriptError::TypeError)
            }
            _ => Err(ScriptError::TypeError),
        }
    }

    /// The `MathContext` argument at `at`, or no limit when there is none.
    fn context_arg(&self, args: &[RegValue], at: usize) -> Result<MathContext, ScriptError> {
        match args.get(at) {
            None => Ok(MathContext::UNLIMITED),
            Some(value) => match self.native_of(value) {
                Some(Native::MathContext(context)) => Ok(*context),
                _ => Err(ScriptError::TypeError),
            },
        }
    }

    pub(super) fn keep_decimal(&mut self, value: BigDecimal) -> Result<RegValue, ScriptError> {
        self.arena
            .charge_native(value.unscaled().bits() as usize / 8)?;
        self.native(Native::Decimal(value))
    }

    fn keep_big(&mut self, value: BigInt) -> Result<RegValue, ScriptError> {
        self.arena.charge_native(value.bits() as usize / 8)?;
        self.native(Native::Integer(checked(value)?))
    }

    pub(super) fn big_static(&mut self, owner: &str, method: &str, args: &[RegValue]) -> Found {
        let native = match (owner, method) {
            ("BigDecimal", "valueOf") => {
                let text = match arg_at(args, 0)? {
                    RegValue::I32(value) => i64::from(*value).to_string(),
                    RegValue::I64(value) => value.to_string(),
                    other => java_double_to_string(self.to_f64(other)?),
                };
                Native::Decimal(BigDecimal::parse(&text)?)
            }
            ("BigInteger", "valueOf") => Native::Integer(self.long_arg(args, 0)?.into()),
            ("RoundingMode", "valueOf") => {
                let name = self.text_arg(args, 0)?;
                let mode = RoundingMode::named(&name).ok_or_else(|| {
                    illegal(format!("No enum constant java.math.RoundingMode.{name}"))
                })?;
                Native::Constant("RoundingMode", mode.name())
            }
            ("RoundingMode", "values") => {
                let mut items = Vec::new();
                for (name, _) in RoundingMode::ALL {
                    let item = self.native(Native::Constant("RoundingMode", name))?;
                    items.push(self.boxed(item)?);
                }
                return self.list_from_items(items).map(Some);
            }
            _ => return Ok(None),
        };
        self.native(native).map(Some)
    }

    pub(super) fn new_big(&mut self, class: &str, args: &[RegValue]) -> Found {
        let value = match class {
            "BigDecimal" => {
                let value = BigDecimal::parse(&self.text_arg(args, 0)?)?;
                self.keep_decimal(value.round(self.context_arg(args, 1)?)?)?
            }
            "BigInteger" => {
                let text = self.text_arg(args, 0)?;
                let radix = match args.get(1) {
                    Some(radix) => u32::try_from(self.to_i32(radix)?)
                        .ok()
                        .filter(|radix| (2..=36).contains(radix))
                        .ok_or_else(|| ScriptError::NumberFormat("Radix out of range".into()))?,
                    None => 10,
                };
                if text.is_empty() {
                    return Err(ScriptError::NumberFormat("Zero length BigInteger".into()));
                }
                if text.len() > 90_000 {
                    return Err(out_of_range("supported"));
                }
                let digits = text.strip_prefix('+').unwrap_or(&text);
                let value = (!digits.contains('_') && !digits.starts_with('+'))
                    .then(|| BigInt::parse_bytes(digits.as_bytes(), radix))
                    .flatten()
                    .ok_or_else(|| {
                        ScriptError::NumberFormat(format!("For input string: \"{text}\""))
                    })?;
                self.keep_big(value)?
            }
            "MathContext" => {
                let precision =
                    u32::try_from(self.int_arg(args, 0)?).map_err(|_| illegal("Digits < 0"))?;
                let rounding = match args.get(1) {
                    Some(_) => self.rounding_arg(args, 1)?,
                    None => RoundingMode::HalfUp,
                };
                self.native(Native::MathContext(MathContext {
                    precision,
                    rounding,
                }))?
            }
            _ => return Ok(None),
        };
        Ok(Some(value))
    }

    pub(super) fn math_context_method(&mut self, context: MathContext, method: &str) -> Found {
        match method {
            "getPrecision" => Ok(Some(RegValue::I32(context.precision as i32))),
            "getRoundingMode" => self
                .native(Native::Constant("RoundingMode", context.rounding.name()))
                .map(Some),
            _ => Ok(None),
        }
    }

    /// Conversions that every `Number` has.
    fn number_method(method: &str, whole: &BigInt, real: f64) -> Option<RegValue> {
        Some(match method {
            "intValue" => RegValue::I32(low_bits(whole) as i32),
            "longValue" => RegValue::I64(low_bits(whole)),
            "shortValue" => RegValue::I32(i32::from(low_bits(whole) as i16)),
            "byteValue" => RegValue::I32(i32::from(low_bits(whole) as i8)),
            "doubleValue" => RegValue::F64(real),
            "floatValue" => RegValue::F32(real as f32),
            _ => return None,
        })
    }

    fn exact(method: &str, value: &BigInt) -> Option<Result<RegValue, ScriptError>> {
        let whole = i64::try_from(value).ok();
        Some(match method {
            "longValueExact" => whole.map(RegValue::I64).ok_or_else(|| out_of_range("long")),
            "intValueExact" => whole
                .and_then(|value| i32::try_from(value).ok())
                .map(RegValue::I32)
                .ok_or_else(|| out_of_range("int")),
            "shortValueExact" => whole
                .and_then(|value| i16::try_from(value).ok())
                .map(|value| RegValue::I32(i32::from(value)))
                .ok_or_else(|| out_of_range("short")),
            "byteValueExact" => whole
                .and_then(|value| i8::try_from(value).ok())
                .map(|value| RegValue::I32(i32::from(value)))
                .ok_or_else(|| out_of_range("byte")),
            _ => return None,
        })
    }

    pub(super) fn decimal_method(
        &mut self,
        own: &BigDecimal,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        // Large numbers cost more than one step of the script.
        for _ in 0..own.unscaled().bits() / 4096 {
            self.spend_fuel()?;
        }
        let value = match method {
            "add" => own
                .add(&self.decimal_arg(args, 0)?)?
                .round(self.context_arg(args, 1)?)?,
            "subtract" => own
                .subtract(&self.decimal_arg(args, 0)?)?
                .round(self.context_arg(args, 1)?)?,
            "multiply" => own
                .multiply(&self.decimal_arg(args, 0)?)?
                .round(self.context_arg(args, 1)?)?,
            "divide" if args.len() == 3 => own.divide_scale(
                &self.decimal_arg(args, 0)?,
                self.int_arg(args, 1)?,
                self.rounding_arg(args, 2)?,
            )?,
            "divide" => own.divide(&self.decimal_arg(args, 0)?, self.context_arg(args, 1)?)?,
            "divideToIntegralValue" => {
                own.divide_to_integral(&self.decimal_arg(args, 0)?, self.context_arg(args, 1)?)?
            }
            "remainder" => {
                own.remainder(&self.decimal_arg(args, 0)?, self.context_arg(args, 1)?)?
            }
            "divideAndRemainder" => {
                let other = self.decimal_arg(args, 0)?;
                let quotient = own.divide_to_integral(&other, self.context_arg(args, 1)?)?;
                let rest = own.subtract(&quotient.multiply(&other)?)?;
                let quotient = self.keep_decimal(quotient)?;
                let rest = self.keep_decimal(rest)?;
                let items = [self.boxed(quotient)?, self.boxed(rest)?];
                return self.list_from_items(items).map(Some);
            }
            "abs" => {
                let value = if own.signum() < 0 {
                    own.negate()
                } else {
                    own.clone()
                };
                value.round(self.context_arg(args, 0)?)?
            }
            "negate" => own.negate().round(self.context_arg(args, 0)?)?,
            "plus" | "round" => own.round(self.context_arg(args, 0)?)?,
            "pow" => own.pow(self.int_arg(args, 0)?, self.context_arg(args, 1)?)?,
            "max" | "min" => {
                let other = self.decimal_arg(args, 0)?;
                let ordering = own.compare(&other);
                let keep = if method == "max" {
                    ordering != Ordering::Less
                } else {
                    ordering != Ordering::Greater
                };
                if keep { own.clone() } else { other }
            }
            "movePointLeft" => {
                let places = i64::from(self.int_arg(args, 0)?);
                if places == 0 {
                    own.clone()
                } else {
                    own.move_point(-places)?
                }
            }
            "movePointRight" => own.move_point(i64::from(self.int_arg(args, 0)?))?,
            "scaleByPowerOfTen" => own.scale_by_ten(self.int_arg(args, 0)?)?,
            "setScale" => {
                let mode = match args.get(1) {
                    Some(_) => self.rounding_arg(args, 1)?,
                    None => RoundingMode::Unnecessary,
                };
                own.set_scale(self.int_arg(args, 0)?, mode)?
            }
            "stripTrailingZeros" => own.strip_trailing_zeros()?,
            "ulp" => own.ulp(),
            "compareTo" => {
                let ordering = own.compare(&self.decimal_arg(args, 0)?);
                return Ok(Some(RegValue::I32(ordering as i32)));
            }
            "precision" => return Ok(Some(RegValue::I32(own.precision() as i32))),
            "scale" => return Ok(Some(RegValue::I32(own.scale()))),
            "signum" => return Ok(Some(RegValue::I32(own.signum()))),
            "unscaledValue" => return self.keep_big(own.unscaled().clone()).map(Some),
            "toBigInteger" => return self.keep_big(own.to_int(false)?).map(Some),
            "toBigIntegerExact" => return self.keep_big(own.to_int(true)?).map(Some),
            "toPlainString" => {
                let text = own.to_plain()?;
                return self.alloc_str_value(&text).map(Some);
            }
            "toEngineeringString" => return self.alloc_str_value(&own.to_engineering()).map(Some),
            "intValueExact" | "longValueExact" | "shortValueExact" | "byteValueExact" => {
                return Self::exact(method, &own.to_int(true)?).transpose();
            }
            "doubleValue" | "floatValue" => {
                return Ok(Self::number_method(method, &BigInt::ZERO, own.to_f64()));
            }
            _ => return Ok(Self::number_method(method, &own.to_int(false)?, 0.0)),
        };
        self.keep_decimal(value).map(Some)
    }

    pub(super) fn big_method(&mut self, own: &BigInt, method: &str, args: &[RegValue]) -> Found {
        for _ in 0..own.bits() / 4096 {
            self.spend_fuel()?;
        }
        let nonzero = |value: BigInt| {
            if value == BigInt::ZERO {
                Err(java_error(
                    "arithmetic_exception",
                    "BigInteger divide by zero",
                ))
            } else {
                Ok(value)
            }
        };
        let positive = |value: BigInt| {
            if value > BigInt::ZERO {
                Ok(value)
            } else {
                Err(java_error(
                    "arithmetic_exception",
                    "BigInteger: modulus not positive",
                ))
            }
        };
        let shift = |bits: i32| -> Result<BigInt, ScriptError> {
            if bits.unsigned_abs() > 300_000 && bits > 0 {
                return Err(out_of_range("supported"));
            }
            Ok(if bits >= 0 {
                own << bits.unsigned_abs()
            } else {
                own >> bits.unsigned_abs()
            })
        };
        let value = match method {
            "add" => own + self.big_arg(args, 0)?,
            "subtract" => own - self.big_arg(args, 0)?,
            "multiply" => own * self.big_arg(args, 0)?,
            "divide" => own / nonzero(self.big_arg(args, 0)?)?,
            "remainder" => own % nonzero(self.big_arg(args, 0)?)?,
            "divideAndRemainder" => {
                let other = nonzero(self.big_arg(args, 0)?)?;
                let quotient = self.keep_big(own / &other)?;
                let rest = self.keep_big(own % &other)?;
                let items = [self.boxed(quotient)?, self.boxed(rest)?];
                return self.list_from_items(items).map(Some);
            }
            "mod" => {
                let modulus = positive(self.big_arg(args, 0)?)?;
                ((own % &modulus) + &modulus) % &modulus
            }
            "modInverse" => {
                let modulus = positive(self.big_arg(args, 0)?)?;
                own.modinv(&modulus).ok_or_else(|| {
                    java_error("arithmetic_exception", "BigInteger not invertible.")
                })?
            }
            "modPow" => {
                let exponent = self.big_arg(args, 0)?;
                let modulus = positive(self.big_arg(args, 1)?)?;
                for _ in 0..(exponent.bits() / 64).saturating_mul(modulus.bits() / 64 + 1) {
                    self.spend_fuel()?;
                }
                if exponent < BigInt::ZERO {
                    own.modinv(&modulus)
                        .ok_or_else(|| {
                            java_error("arithmetic_exception", "BigInteger not invertible.")
                        })?
                        .modpow(&-exponent, &modulus)
                } else {
                    own.modpow(&exponent, &modulus)
                }
            }
            "gcd" => {
                let mut left = own.clone();
                let mut right = self.big_arg(args, 0)?;
                while right != BigInt::ZERO {
                    self.spend_fuel()?;
                    let rest = &left % &right;
                    left = right;
                    right = rest;
                }
                left.magnitude().clone().into()
            }
            "abs" => own.magnitude().clone().into(),
            "negate" => -own,
            "not" => -own - 1,
            "and" => own & self.big_arg(args, 0)?,
            "or" => own | self.big_arg(args, 0)?,
            "xor" => own ^ self.big_arg(args, 0)?,
            "andNot" => own & (-self.big_arg(args, 0)? - 1),
            "pow" => {
                let exponent = u32::try_from(self.int_arg(args, 0)?)
                    .map_err(|_| java_error("arithmetic_exception", "Negative exponent"))?;
                power(own, exponent)?
            }
            "shiftLeft" => shift(self.int_arg(args, 0)?)?,
            "shiftRight" => shift(self.int_arg(args, 0)?.saturating_neg())?,
            "max" => own.max(&self.big_arg(args, 0)?).clone(),
            "min" => own.min(&self.big_arg(args, 0)?).clone(),
            "setBit" | "clearBit" | "flipBit" | "testBit" => {
                let bit = u64::try_from(self.int_arg(args, 0)?)
                    .map_err(|_| java_error("arithmetic_exception", "Negative bit address"))?;
                if method == "testBit" {
                    return Ok(Some(RegValue::Bool(own.bit(bit))));
                }
                if bit > 300_000 {
                    return Err(out_of_range("supported"));
                }
                let on = match method {
                    "setBit" => true,
                    "clearBit" => false,
                    _ => !own.bit(bit),
                };
                let mut value = own.clone();
                value.set_bit(bit, on);
                value
            }
            "bitLength" | "bitCount" => {
                // The bits of a negative number are those of its complement.
                let magnitude: BigInt = if *own < BigInt::ZERO {
                    -own - 1
                } else {
                    own.clone()
                };
                let bits = if method == "bitLength" {
                    magnitude.bits()
                } else {
                    magnitude.magnitude().count_ones()
                };
                return Ok(Some(RegValue::I32(bits as i32)));
            }
            "getLowestSetBit" => {
                let bit = own.trailing_zeros().map_or(-1, |bit| bit as i32);
                return Ok(Some(RegValue::I32(bit)));
            }
            "signum" => {
                return Ok(Some(RegValue::I32(own.cmp(&BigInt::ZERO) as i32)));
            }
            "compareTo" => {
                return Ok(Some(RegValue::I32(own.cmp(&self.big_arg(args, 0)?) as i32)));
            }
            "toByteArray" => {
                let mut bytes = own.to_signed_bytes_be();
                if bytes.is_empty() {
                    bytes.push(0);
                }
                return self.byte_array(&bytes).map(Some);
            }
            "toString" => {
                let radix = u32::try_from(self.int_arg(args, 0)?)
                    .ok()
                    .filter(|radix| (2..=36).contains(radix))
                    .unwrap_or(10);
                return self.alloc_str_value(&own.to_str_radix(radix)).map(Some);
            }
            _ => {
                if let Some(value) = Self::exact(method, own) {
                    return value.map(Some);
                }
                return Ok(Self::number_method(
                    method,
                    own,
                    crate::stdlib_big::int_to_f64(own),
                ));
            }
        };
        self.keep_big(value).map(Some)
    }
}
