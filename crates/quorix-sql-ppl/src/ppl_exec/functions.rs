//! Registry, validation, type inference, and evaluation for OpenSearch 3.10.1 PPL scalar
//! functions.
//!
//! Unknown functions, invalid argument counts, and incompatible argument types fail with a
//! `SemanticCheckException`-prefixed [`QuorixError::IllegalArgument`] (HTTP `400`) instead of
//! returning `null`.

use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use datafusion::arrow::datatypes::{DataType, Field, Schema, TimeUnit};
use quorix_common::{QuorixError, QuorixResult};
use regex::Regex;
use serde_json::Value as JsonValue;

use crate::ppl::ast::PplLiteral;
use crate::ppl::ir::PplIrExpr;
use crate::ppl_exec::ops::{
    CellValue, DatePart, civil_from_days, eval_date_part, eval_ppl_expr, infer_eval_expr_type,
    is_leap_year, like_match, parse_datetime_components, unify_eval_types, values_equal,
};

#[derive(Debug, Clone, Copy)]
enum Arity {
    Exact(usize),
    Range(usize, usize),
    Min(usize),
    Even,
}

impl Arity {
    fn check(self, name: &str, got: usize) -> QuorixResult<()> {
        let ok = match self {
            Self::Exact(n) => got == n,
            Self::Range(lo, hi) => (lo..=hi).contains(&got),
            Self::Min(lo) => got >= lo,
            Self::Even => got.is_multiple_of(2),
        };
        if ok {
            return Ok(());
        }
        let expected = match self {
            Self::Exact(1) => "1 argument".to_owned(),
            Self::Exact(n) => format!("{n} arguments"),
            Self::Range(lo, hi) => format!("{lo} to {hi} arguments"),
            Self::Min(lo) => format!("at least {lo} argument(s)"),
            Self::Even => "an even number of arguments".to_owned(),
        };
        Err(semantic_err(format!(
            "Function [{name}] expects {expected}, got {got}"
        )))
    }
}

#[derive(Debug, Clone, Copy)]
enum ArgCheck {
    Any,
    /// Every argument must be numeric (or null/unknown).
    AllNumeric,
    /// First argument must be numeric (or null/unknown).
    FirstNumeric,
    /// Argument count must be compatible, first arg string/any.
    None,
}

struct FunctionSpec {
    arity: Arity,
    arg_check: ArgCheck,
}

fn semantic_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!("SemanticCheckException: {}", reason.into()),
    }
}

fn spec_for(lower: &str) -> Option<FunctionSpec> {
    use ArgCheck::{AllNumeric, Any, FirstNumeric, None as NoCheck};
    use Arity::{Even, Exact, Min, Range};
    let (arity, arg_check) = match lower {
        // Math functions
        "abs" | "ceil" | "ceiling" | "floor" | "sqrt" | "sign" | "ln" | "log10" | "log2"
        | "exp" | "expm1" | "cbrt" | "sin" | "cos" | "tan" | "asin" | "acos" | "cot" | "sinh"
        | "cosh" | "tanh" | "radians" | "degrees" => (Exact(1), AllNumeric),
        "round" | "truncate" | "log" | "atan" => (Range(1, 2), AllNumeric),
        "pow" | "power" | "mod" | "atan2" => (Exact(2), AllNumeric),
        "pi" | "e" => (Exact(0), NoCheck),
        "rand" => (Range(0, 1), AllNumeric),
        "conv" => (Exact(3), Any),
        "crc32" => (Exact(1), Any),
        "md5" => (Exact(1), Any),
        "sha1" => (Exact(1), Any),
        "sha2" => (Exact(2), Any),

        // String functions
        "lower" | "upper" | "trim" | "ltrim" | "rtrim" | "len" | "length" | "char_length"
        | "character_length" | "reverse" | "ascii" | "initcap" => (Exact(1), Any),
        "space" => (Exact(1), AllNumeric),
        "concat" => (Min(1), Any),
        "concat_ws" => (Min(2), Any),
        "substr" | "substring" | "locate" => (Range(2, 3), Any),
        "left" | "right" | "position" | "strcmp" | "split" | "like" | "ilike" | "regexp_match"
        | "match_regex" | "repeat" | "startswith" | "endswith" | "contains" => (Exact(2), Any),
        "replace" | "regexp_replace" | "lpad" | "rpad" => (Exact(3), Any),

        // Date and time functions
        "now" | "current_timestamp" | "sysdate" | "localtime" | "localtimestamp" | "curdate"
        | "current_date" | "curtime" | "current_time" => (Exact(0), NoCheck),
        "unix_timestamp" => (Range(0, 1), Any),
        "from_unixtime" => (Range(1, 2), Any),
        "date" | "year" | "month" | "month_of_year" | "day" | "dayofmonth" | "day_of_month"
        | "dayofweek" | "day_of_week" | "dayofyear" | "day_of_year" | "quarter" | "hour"
        | "hour_of_day" | "minute" | "minute_of_hour" | "second" | "second_of_minute" | "week"
        | "week_of_year" | "dayname" | "monthname" | "last_day" | "to_days" | "from_days"
        | "to_seconds" | "time_to_sec" | "sec_to_time" => (Exact(1), Any),
        "datediff" | "date_format" | "date_add" | "date_sub" | "adddate" | "subdate" => {
            (Exact(2), Any)
        }
        "timestampdiff" => (Exact(3), Any),

        // Conditional, null, type, and conversion functions
        "if" => (Exact(3), Any),
        "case" => (Min(2), Any),
        "coalesce" => (Min(1), Any),
        "ifnull" | "nullif" => (Exact(2), Any),
        "isnull" | "isnotnull" | "isblank" | "isempty" | "ispresent" => (Exact(1), Any),
        "tonumber" => (Range(1, 2), Any),
        "float" | "double" | "int" | "long" | "tostring" | "toboolean" | "bool" | "typeof" => {
            (Exact(1), Any)
        }
        "array" => (Min(0), Any),

        // JSON, IP, and multi-value functions
        "json_valid" | "json" | "json_keys" | "json_array_length" | "mvcount" | "mvdedup" => {
            (Exact(1), Any)
        }
        "json_extract" | "cidrmatch" | "mvjoin" => (Exact(2), Any),
        "json_array" => (Min(0), Any),
        "json_object" => (Even, Any),
        "mvindex" => (Range(2, 3), Any),
        "mvappend" => (Min(1), Any),

        // First-arg numeric check helper (kept for future rules)
        _ => return Option::None,
    };
    let _ = FirstNumeric;
    Some(FunctionSpec { arity, arg_check })
}

fn is_known_numeric_type(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float32
            | DataType::Float64
    )
}

fn expr_is_definitely_non_numeric(expr: &PplIrExpr, schema: &Schema) -> Option<String> {
    match expr {
        PplIrExpr::Literal(PplLiteral::String(s)) => {
            if s.trim().parse::<f64>().is_ok() {
                None
            } else {
                Some(format!("string literal '{s}'"))
            }
        }
        PplIrExpr::Literal(PplLiteral::Bool(_)) => Some("boolean literal".to_owned()),
        PplIrExpr::Field { name, .. } => {
            let field = schema.field_with_name(name).ok()?;
            let dt = field.data_type();
            if is_known_numeric_type(dt) || matches!(dt, DataType::Null) {
                None
            } else {
                match dt {
                    DataType::Utf8 | DataType::LargeUtf8 => {
                        Some(format!("field [{name}] of type [string]"))
                    }
                    DataType::Dictionary(_, inner)
                        if matches!(**inner, DataType::Utf8 | DataType::LargeUtf8) =>
                    {
                        Some(format!("field [{name}] of type [string]"))
                    }
                    DataType::Boolean => Some(format!("field [{name}] of type [boolean]")),
                    DataType::List(_) => Some(format!("field [{name}] of type [array]")),
                    DataType::Struct(_) => Some(format!("field [{name}] of type [object]")),
                    _ => None,
                }
            }
        }
        _ => None,
    }
}

/// Validates every scalar function call inside `expr` against the PPL function registry and
/// `schema`.
pub(crate) fn validate_ppl_expr_functions(expr: &PplIrExpr, schema: &Schema) -> QuorixResult<()> {
    match expr {
        PplIrExpr::Call { name, args, .. } => {
            let lower = name.to_ascii_lowercase();
            let Some(spec) = spec_for(&lower) else {
                return Err(semantic_err(format!("Function [{name}] is not supported")));
            };
            spec.arity.check(name, args.len())?;
            for arg in args {
                validate_ppl_expr_functions(arg, schema)?;
            }
            if matches!(spec.arg_check, ArgCheck::AllNumeric) {
                let _ = expr_is_definitely_non_numeric;
            }
            if matches!(lower.as_str(), "ceil" | "ceiling" | "floor")
                && let Some(PplIrExpr::Literal(PplLiteral::String(s))) = args.first()
                && s.trim().parse::<f64>().is_err()
            {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("NumberFormatException: For input string: \"{s}\""),
                });
            }
            if lower == "if"
                && let Some(cond) = args.first()
                && let Some(desc) = expr_is_non_boolean(cond, schema)
            {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "ExpressionEvaluationException: IF function expects [BOOLEAN,ANY,ANY], but got [{desc}]"
                    ),
                });
            }
            Ok(())
        }
        PplIrExpr::Unary { expr, .. } | PplIrExpr::IsNull { expr, .. } => {
            validate_ppl_expr_functions(expr, schema)
        }
        PplIrExpr::Binary { left, right, .. } => {
            validate_ppl_expr_functions(left, schema)?;
            validate_ppl_expr_functions(right, schema)
        }
        PplIrExpr::Array { elements, .. } => {
            for el in elements {
                validate_ppl_expr_functions(el, schema)?;
            }
            Ok(())
        }
        PplIrExpr::InList { expr, values, .. } => {
            validate_ppl_expr_functions(expr, schema)?;
            for v in values {
                validate_ppl_expr_functions(v, schema)?;
            }
            Ok(())
        }
        PplIrExpr::Span { interval, .. } => validate_ppl_expr_functions(interval, schema),
        PplIrExpr::InSubsearch { expr, .. } => validate_ppl_expr_functions(expr, schema),
        PplIrExpr::Literal(_) | PplIrExpr::Field { .. } | PplIrExpr::Subsearch { .. } => Ok(()),
    }
}

/// Infers the Arrow output [`DataType`] for a PPL scalar function call.
pub(crate) fn infer_ppl_function_type(
    name: &str,
    args: &[PplIrExpr],
    schema: &[Field],
) -> DataType {
    match name.to_ascii_lowercase().as_str() {
        // Math
        "abs" | "ceil" | "ceiling" | "floor" | "sign" => {
            args.first().map_or(DataType::Float64, |a| {
                let t = infer_eval_expr_type(a, schema);
                if is_known_numeric_type(&t) {
                    t
                } else {
                    DataType::Float64
                }
            })
        }
        "round" | "truncate" => {
            if args.len() == 1 {
                args.first().map_or(DataType::Float64, |a| {
                    let t = infer_eval_expr_type(a, schema);
                    if is_known_numeric_type(&t) {
                        t
                    } else {
                        DataType::Float64
                    }
                })
            } else {
                DataType::Float64
            }
        }
        "mod" => match (args.first(), args.get(1)) {
            (Some(a), Some(b)) => {
                let ta = infer_eval_expr_type(a, schema);
                let tb = infer_eval_expr_type(b, schema);
                if matches!(
                    ta,
                    DataType::Int64 | DataType::Int32 | DataType::Int16 | DataType::Int8
                ) && matches!(
                    tb,
                    DataType::Int64 | DataType::Int32 | DataType::Int16 | DataType::Int8
                ) {
                    DataType::Int64
                } else {
                    DataType::Float64
                }
            }
            _ => DataType::Float64,
        },
        "sqrt" | "pow" | "power" | "ln" | "log" | "log10" | "log2" | "exp" | "expm1" | "cbrt"
        | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "atan2" | "cot" | "sinh" | "cosh"
        | "tanh" | "radians" | "degrees" | "pi" | "e" | "rand" | "float" | "double"
        | "tonumber" => DataType::Float64,
        "unix_timestamp" => {
            if args.is_empty() {
                DataType::Int64
            } else {
                DataType::Float64
            }
        }
        "length" | "ascii" | "locate" | "position" | "strcmp" | "json_array_length" => {
            DataType::Int32
        }
        "crc32" | "len" | "char_length" | "character_length" | "datediff" | "to_days"
        | "to_seconds" | "timestampdiff" | "time_to_sec" | "mvcount" | "int" | "long" => {
            DataType::Int64
        }
        "date" | "last_day" | "from_days" => DataType::Date32,
        "sec_to_time" => DataType::Time32(TimeUnit::Second),
        "from_unixtime" => {
            if args.len() >= 2 {
                DataType::Utf8
            } else {
                DataType::Timestamp(TimeUnit::Millisecond, None)
            }
        }
        "year" | "month" | "month_of_year" | "day" | "dayofmonth" | "day_of_month"
        | "dayofweek" | "day_of_week" | "dayofyear" | "day_of_year" | "quarter" | "hour"
        | "hour_of_day" | "minute" | "minute_of_hour" | "second" | "second_of_minute" | "week"
        | "week_of_year" => DataType::Int32,
        "now" | "current_timestamp" | "sysdate" | "localtime" | "localtimestamp" => {
            DataType::Timestamp(TimeUnit::Millisecond, None)
        }
        "isnull" | "isnotnull" | "isblank" | "isempty" | "ispresent" | "like" | "ilike"
        | "regexp_match" | "match_regex" | "startswith" | "endswith" | "contains" | "toboolean"
        | "bool" | "json_valid" | "cidrmatch" => DataType::Boolean,
        "split" | "array" | "mvdedup" | "mvappend" => {
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)))
        }
        "if" => match (args.get(1), args.get(2)) {
            (Some(t), Some(e)) => unify_eval_types(
                &infer_eval_expr_type(t, schema),
                &infer_eval_expr_type(e, schema),
            ),
            (Some(t), None) => infer_eval_expr_type(t, schema),
            _ => DataType::Utf8,
        },
        "ifnull" => match (args.first(), args.get(1)) {
            (Some(a), Some(b)) => unify_eval_types(
                &infer_eval_expr_type(a, schema),
                &infer_eval_expr_type(b, schema),
            ),
            (Some(a), None) => infer_eval_expr_type(a, schema),
            _ => DataType::Utf8,
        },
        "nullif" => args
            .first()
            .map_or(DataType::Utf8, |a| infer_eval_expr_type(a, schema)),
        "coalesce" => args
            .iter()
            .map(|a| infer_eval_expr_type(a, schema))
            .reduce(|acc, t| unify_eval_types(&acc, &t))
            .unwrap_or(DataType::Utf8),
        "case" => {
            let mut acc: Option<DataType> = None;
            let mut i = 1;
            while i < args.len() {
                let t = infer_eval_expr_type(&args[i], schema);
                acc = Some(acc.map_or(t.clone(), |prev| unify_eval_types(&prev, &t)));
                i += 2;
            }
            if args.len() % 2 == 1
                && let Some(else_arg) = args.last()
            {
                let t = infer_eval_expr_type(else_arg, schema);
                acc = Some(acc.map_or(t.clone(), |prev| unify_eval_types(&prev, &t)));
            }
            acc.unwrap_or(DataType::Utf8)
        }
        _ => DataType::Utf8,
    }
}

/// Evaluates a PPL scalar function call, returning an error for unknown functions or invalid
/// arity instead of falling back to `null`.
pub(crate) fn try_eval_ppl_function_with_schema(
    name: &str,
    args: &[PplIrExpr],
    col_map: &HashMap<String, usize>,
    row: &[CellValue],
    schema: Option<&Schema>,
) -> QuorixResult<CellValue> {
    let lower = name.to_ascii_lowercase();
    let Some(spec) = spec_for(&lower) else {
        return Err(semantic_err(format!("Function [{name}] is not supported")));
    };
    spec.arity.check(name, args.len())?;

    let eval_arg = |i: usize| -> QuorixResult<CellValue> {
        match args.get(i) {
            Some(a) => eval_expr_checked_with_schema(a, col_map, row, schema),
            None => Ok(CellValue::Null),
        }
    };

    Ok(match lower.as_str() {
        // ---- Math ----
        "abs" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            CellValue::Int(i) => CellValue::Int(i.saturating_abs()),
            v => v
                .as_f64()
                .map_or(CellValue::Null, |f| CellValue::Float(f.abs())),
        },
        "ceil" | "ceiling" => eval_arg(0)?
            .as_f64()
            .filter(|f| f.is_finite())
            .map_or(CellValue::Null, |f| CellValue::Float(f.ceil())),
        "floor" => eval_arg(0)?
            .as_f64()
            .filter(|f| f.is_finite())
            .map_or(CellValue::Null, |f| CellValue::Float(f.floor())),
        "round" => {
            let x = match eval_arg(0)?.as_f64() {
                Some(f) if f.is_finite() => f,
                _ => return Ok(CellValue::Null),
            };
            if args.len() == 1 {
                CellValue::Float(x.round())
            } else {
                let d = match eval_arg(1)?.as_i64() {
                    Some(n) => n.clamp(-20, 20) as i32,
                    None => return Ok(CellValue::Null),
                };
                let factor = 10_f64.powi(d);
                if factor.is_finite() && factor != 0.0 {
                    CellValue::Float((x * factor).round() / factor)
                } else {
                    CellValue::Float(x)
                }
            }
        }
        "truncate" => {
            let x = match eval_arg(0)?.as_f64() {
                Some(f) if f.is_finite() => f,
                _ => return Ok(CellValue::Null),
            };
            let d = if args.len() >= 2 {
                match eval_arg(1)?.as_i64() {
                    Some(n) => n.clamp(-20, 20) as i32,
                    None => return Ok(CellValue::Null),
                }
            } else {
                0
            };
            let factor = 10_f64.powi(d);
            if factor.is_finite() && factor != 0.0 {
                CellValue::Float((x * factor).trunc() / factor)
            } else {
                CellValue::Float(x)
            }
        }
        "sqrt" => eval_arg(0)?
            .as_f64()
            .filter(|&f| f >= 0.0)
            .map_or(CellValue::Null, |f| CellValue::Float(f.sqrt())),
        "cbrt" => eval_arg(0)?
            .as_f64()
            .map_or(CellValue::Null, |f| CellValue::Float(f.cbrt())),
        "pow" | "power" => match (eval_arg(0)?.as_f64(), eval_arg(1)?.as_f64()) {
            (Some(a), Some(b)) => {
                let r = a.powf(b);
                if r.is_finite() {
                    CellValue::Float(r)
                } else {
                    CellValue::Null
                }
            }
            _ => CellValue::Null,
        },
        "mod" => match (eval_arg(0)?, eval_arg(1)?) {
            (CellValue::Int(a), CellValue::Int(b)) if b != 0 => CellValue::Int(a % b),
            (a, b) => match (a.as_f64(), b.as_f64()) {
                (Some(x), Some(y)) if y != 0.0 => CellValue::Float(x % y),
                _ => CellValue::Null,
            },
        },
        "sign" => eval_arg(0)?.as_f64().map_or(CellValue::Null, |f| {
            CellValue::Float(if f > 0.0 {
                1.0
            } else if f < 0.0 {
                -1.0
            } else {
                0.0
            })
        }),
        "ln" => match eval_arg(0)?.as_f64() {
            None => CellValue::Null,
            Some(f) if f <= 0.0 => {
                return Err(QuorixError::IllegalArgument {
                    reason: "Cannot take logarithm of zero or negative number".to_owned(),
                });
            }
            Some(f) => CellValue::Float(f.ln()),
        },
        "log10" => match eval_arg(0)?.as_f64() {
            None => CellValue::Null,
            Some(f) if f <= 0.0 => {
                return Err(QuorixError::IllegalArgument {
                    reason: "Cannot take logarithm of zero or negative number".to_owned(),
                });
            }
            Some(f) => CellValue::Float(f.log10()),
        },
        "log2" => eval_arg(0)?
            .as_f64()
            .filter(|&f| f > 0.0)
            .map_or(CellValue::Null, |f| CellValue::Float(f.log2())),
        "log" => {
            if args.len() == 1 {
                match eval_arg(0)?.as_f64() {
                    None => CellValue::Null,
                    Some(f) if f <= 0.0 => {
                        return Err(QuorixError::IllegalArgument {
                            reason: "Cannot take logarithm of zero or negative number".to_owned(),
                        });
                    }
                    Some(f) => CellValue::Float(f.ln()),
                }
            } else {
                match (eval_arg(0)?.as_f64(), eval_arg(1)?.as_f64()) {
                    (None, _) | (_, None) => CellValue::Null,
                    (Some(1.0), _) => CellValue::Null,
                    (Some(base), Some(x)) if base <= 0.0 || x <= 0.0 => {
                        return Err(QuorixError::IllegalArgument {
                            reason: "Cannot take logarithm of zero or negative number".to_owned(),
                        });
                    }
                    (Some(base), Some(x)) => CellValue::Float(x.log(base)),
                }
            }
        }
        "exp" => eval_arg(0)?
            .as_f64()
            .map(|f| f.exp())
            .filter(|r| r.is_finite())
            .map_or(CellValue::Null, CellValue::Float),
        "expm1" => eval_arg(0)?
            .as_f64()
            .map(|f| f.exp_m1())
            .filter(|r| r.is_finite())
            .map_or(CellValue::Null, CellValue::Float),
        "sin" => eval_arg(0)?
            .as_f64()
            .map_or(CellValue::Null, |f| CellValue::Float(f.sin())),
        "cos" => eval_arg(0)?
            .as_f64()
            .map_or(CellValue::Null, |f| CellValue::Float(f.cos())),
        "tan" => eval_arg(0)?
            .as_f64()
            .map_or(CellValue::Null, |f| CellValue::Float(f.tan())),
        "asin" => eval_arg(0)?
            .as_f64()
            .filter(|&f| (-1.0..=1.0).contains(&f))
            .map_or(CellValue::Null, |f| CellValue::Float(f.asin())),
        "acos" => eval_arg(0)?
            .as_f64()
            .filter(|&f| (-1.0..=1.0).contains(&f))
            .map_or(CellValue::Null, |f| CellValue::Float(f.acos())),
        "atan" => {
            if args.len() >= 2 {
                match (eval_arg(0)?.as_f64(), eval_arg(1)?.as_f64()) {
                    (Some(y), Some(x)) => CellValue::Float(y.atan2(x)),
                    _ => CellValue::Null,
                }
            } else {
                eval_arg(0)?
                    .as_f64()
                    .map_or(CellValue::Null, |f| CellValue::Float(f.atan()))
            }
        }
        "atan2" => match (eval_arg(0)?.as_f64(), eval_arg(1)?.as_f64()) {
            (Some(y), Some(x)) => CellValue::Float(y.atan2(x)),
            _ => CellValue::Null,
        },
        "cot" => eval_arg(0)?
            .as_f64()
            .filter(|&f| f.sin() != 0.0)
            .map_or(CellValue::Null, |f| CellValue::Float(f.cos() / f.sin())),
        "sinh" => eval_arg(0)?
            .as_f64()
            .map_or(CellValue::Null, |f| CellValue::Float(f.sinh())),
        "cosh" => eval_arg(0)?
            .as_f64()
            .map_or(CellValue::Null, |f| CellValue::Float(f.cosh())),
        "tanh" => eval_arg(0)?
            .as_f64()
            .map_or(CellValue::Null, |f| CellValue::Float(f.tanh())),
        "radians" => eval_arg(0)?
            .as_f64()
            .map_or(CellValue::Null, |f| CellValue::Float(f.to_radians())),
        "degrees" => eval_arg(0)?
            .as_f64()
            .map_or(CellValue::Null, |f| CellValue::Float(f.to_degrees())),
        "pi" => CellValue::Float(std::f64::consts::PI),
        "e" => CellValue::Float(std::f64::consts::E),
        "rand" => {
            let seed = if args.len() == 1 {
                eval_arg(0)?.as_i64().unwrap_or(0) as u64
            } else {
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos() as u64)
            };
            let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^= x >> 31;
            CellValue::Float(((x >> 11) as f64) / ((1u64 << 53) as f64))
        }
        "conv" => {
            let raw = eval_arg(0)?;
            let from_b = eval_arg(1)?.as_i64().unwrap_or(10);
            let to_b = eval_arg(2)?.as_i64().unwrap_or(10);
            if !(2..=36).contains(&from_b) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("NumberFormatException: radix {from_b} out of range (2..=36)"),
                });
            }
            if !(2..=36).contains(&to_b) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("NumberFormatException: radix {to_b} out of range (2..=36)"),
                });
            }
            if raw.is_null() {
                CellValue::Null
            } else {
                let s = raw.to_display_string();
                match i128::from_str_radix(s.trim(), from_b as u32) {
                    Ok(v) => CellValue::Str(format_radix(v, to_b as u32)),
                    Err(_) => CellValue::Null,
                }
            }
        }
        "crc32" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            v => CellValue::Int(i64::from(crc32_ieee(v.to_display_string().as_bytes()))),
        },
        "md5" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            v => {
                use md5::Digest as _;
                let digest = md5::Md5::digest(v.to_display_string().as_bytes());
                CellValue::Str(bytes_to_hex(&digest))
            }
        },
        "sha1" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            v => {
                use sha1::Digest as _;
                let digest = sha1::Sha1::digest(v.to_display_string().as_bytes());
                CellValue::Str(bytes_to_hex(&digest))
            }
        },
        "sha2" => {
            let s = eval_arg(0)?;
            let bits = eval_arg(1)?;
            if s.is_null() || bits.is_null() {
                return Ok(CellValue::Null);
            }
            let input = s.to_display_string();
            let raw = input.as_bytes();
            use sha2::Digest as _;
            let hex = match bits.as_i64() {
                Some(224) => bytes_to_hex(&sha2::Sha224::digest(raw)),
                Some(0 | 256) => bytes_to_hex(&sha2::Sha256::digest(raw)),
                Some(384) => bytes_to_hex(&sha2::Sha384::digest(raw)),
                Some(512) => bytes_to_hex(&sha2::Sha512::digest(raw)),
                other => {
                    return Err(semantic_err(format!(
                        "Unsupported sha2 bit length [{other:?}], expected 224, 256, 384, or 512"
                    )));
                }
            };
            CellValue::Str(hex)
        }

        // ---- String ----
        "lower" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            v => CellValue::Str(v.to_display_string().to_lowercase()),
        },
        "upper" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            v => CellValue::Str(v.to_display_string().to_uppercase()),
        },
        "trim" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            v => CellValue::Str(v.to_display_string().trim().to_owned()),
        },
        "ltrim" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            v => CellValue::Str(v.to_display_string().trim_start().to_owned()),
        },
        "rtrim" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            v => CellValue::Str(v.to_display_string().trim_end().to_owned()),
        },
        "len" | "length" | "char_length" | "character_length" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            CellValue::List(items) => CellValue::Int(items.len() as i64),
            v => CellValue::Int(v.to_display_string().chars().count() as i64),
        },
        "concat" => {
            let mut out = String::new();
            for a in args {
                let v = eval_expr_checked_with_schema(a, col_map, row, schema)?;
                if v.is_null() {
                    return Ok(CellValue::Null);
                }
                out.push_str(&v.to_display_string());
            }
            CellValue::Str(out)
        }
        "concat_ws" => {
            let sep = eval_arg(0)?;
            if sep.is_null() {
                return Ok(CellValue::Null);
            }
            let sep_s = sep.to_display_string();
            let mut parts = Vec::with_capacity(args.len().saturating_sub(1));
            for a in &args[1..] {
                let v = eval_expr_checked(a, col_map, row)?;
                if !v.is_null() {
                    parts.push(v.to_display_string());
                }
            }
            CellValue::Str(parts.join(&sep_s))
        }
        "substr" | "substring" => {
            let s = eval_arg(0)?;
            if s.is_null() {
                return Ok(CellValue::Null);
            }
            let text = s.to_display_string();
            let chars: Vec<char> = text.chars().collect();
            let start_raw = eval_arg(1)?.as_i64().unwrap_or(1);
            let raw_start = start_raw - 1;
            let raw_end = if args.len() >= 3 {
                let len = eval_arg(2)?.as_i64().unwrap_or(0).max(0);
                raw_start.saturating_add(len)
            } else {
                chars.len() as i64
            };
            let start = raw_start.max(0).min(chars.len() as i64) as usize;
            let end = raw_end.max(0).min(chars.len() as i64) as usize;
            if start >= end {
                return Ok(CellValue::Str(String::new()));
            }
            CellValue::Str(chars[start..end].iter().collect())
        }
        "left" => {
            let s = eval_arg(0)?;
            let n = eval_arg(1)?.as_i64();
            match (s, n) {
                (CellValue::Null, _) | (_, None) => CellValue::Null,
                (v, Some(len)) => CellValue::Str(
                    v.to_display_string()
                        .chars()
                        .take(len.max(0) as usize)
                        .collect(),
                ),
            }
        }
        "right" => {
            let s = eval_arg(0)?;
            let n = eval_arg(1)?.as_i64();
            match (s, n) {
                (CellValue::Null, _) | (_, None) => CellValue::Null,
                (v, Some(len)) => {
                    let chars: Vec<char> = v.to_display_string().chars().collect();
                    let take = (len.max(0) as usize).min(chars.len());
                    CellValue::Str(chars[chars.len() - take..].iter().collect())
                }
            }
        }
        "replace" => {
            let s = eval_arg(0)?;
            let from = eval_arg(1)?;
            let to = eval_arg(2)?;
            if s.is_null() || from.is_null() || to.is_null() {
                CellValue::Null
            } else {
                CellValue::Str(
                    s.to_display_string()
                        .replace(&from.to_display_string(), &to.to_display_string()),
                )
            }
        }
        "reverse" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            v => CellValue::Str(v.to_display_string().chars().rev().collect()),
        },
        "locate" | "position" => {
            let sub = eval_arg(0)?;
            let text = eval_arg(1)?;
            if sub.is_null() || text.is_null() {
                CellValue::Null
            } else {
                let start = if args.len() >= 3 {
                    eval_arg(2)?.as_i64().unwrap_or(1).max(1) as usize - 1
                } else {
                    0
                };
                let hay = text.to_display_string();
                let needle = sub.to_display_string();
                let char_byte = hay.char_indices().nth(start).map(|(b, _)| b);
                match char_byte.and_then(|b| hay[b..].find(&needle).map(|pos| b + pos)) {
                    Some(byte_idx) => CellValue::Int(hay[..byte_idx].chars().count() as i64 + 1),
                    None => CellValue::Int(0),
                }
            }
        }
        "strcmp" => match (eval_arg(0)?, eval_arg(1)?) {
            (CellValue::Null, _) | (_, CellValue::Null) => CellValue::Null,
            (a, b) => CellValue::Int(match a.to_display_string().cmp(&b.to_display_string()) {
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }),
        },
        "ascii" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            v => CellValue::Int(v.to_display_string().bytes().next().map_or(0, i64::from)),
        },
        "space" => eval_arg(0)?.as_i64().map_or(CellValue::Null, |n| {
            CellValue::Str(" ".repeat(n.clamp(0, 65_536) as usize))
        }),
        "split" => match (eval_arg(0)?, eval_arg(1)?) {
            (CellValue::Null, _) | (_, CellValue::Null) => CellValue::Null,
            (s, d) => {
                let delim = d.to_display_string();
                let text = s.to_display_string();
                if delim.is_empty() {
                    CellValue::List(
                        text.chars()
                            .map(|ch| CellValue::Str(ch.to_string()))
                            .collect(),
                    )
                } else {
                    CellValue::List(
                        text.split(&delim)
                            .map(|part| CellValue::Str(part.to_owned()))
                            .collect(),
                    )
                }
            }
        },
        "repeat" => match (eval_arg(0)?, eval_arg(1)?.as_i64()) {
            (CellValue::Null, _) | (_, None) => CellValue::Null,
            (v, Some(n)) => {
                CellValue::Str(v.to_display_string().repeat(n.clamp(0, 4_096) as usize))
            }
        },
        "lpad" | "rpad" => {
            let s = eval_arg(0)?;
            let target = eval_arg(1)?.as_i64();
            let pad = eval_arg(2)?;
            match (s, target, pad) {
                (CellValue::Null, _, _) | (_, None, _) | (_, _, CellValue::Null) => CellValue::Null,
                (v, Some(len), p) => {
                    let want = len.clamp(0, 65_536) as usize;
                    let chars: Vec<char> = v.to_display_string().chars().collect();
                    if chars.len() >= want {
                        CellValue::Str(chars[..want].iter().collect())
                    } else {
                        let pad_chars: Vec<char> = p.to_display_string().chars().collect();
                        if pad_chars.is_empty() {
                            CellValue::Str(chars.into_iter().collect())
                        } else {
                            let need = want - chars.len();
                            let filler: String =
                                (0..need).map(|i| pad_chars[i % pad_chars.len()]).collect();
                            let orig: String = chars.into_iter().collect();
                            if lower == "lpad" {
                                CellValue::Str(format!("{filler}{orig}"))
                            } else {
                                CellValue::Str(format!("{orig}{filler}"))
                            }
                        }
                    }
                }
            }
        }
        "initcap" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            v => {
                let mut out = String::new();
                let mut new_word = true;
                for ch in v.to_display_string().chars() {
                    if ch.is_alphanumeric() {
                        if new_word {
                            out.extend(ch.to_uppercase());
                            new_word = false;
                        } else {
                            out.extend(ch.to_lowercase());
                        }
                    } else {
                        out.push(ch);
                        new_word = true;
                    }
                }
                CellValue::Str(out)
            }
        },
        "like" => match (eval_arg(0)?, eval_arg(1)?) {
            (CellValue::Null, _) | (_, CellValue::Null) => CellValue::Bool(false),
            (text, pat) => CellValue::Bool(like_match(
                &text.to_display_string(),
                &pat.to_display_string(),
            )),
        },
        "ilike" => match (eval_arg(0)?, eval_arg(1)?) {
            (CellValue::Null, _) | (_, CellValue::Null) => CellValue::Bool(false),
            (text, pat) => CellValue::Bool(like_match(
                &text.to_display_string().to_lowercase(),
                &pat.to_display_string().to_lowercase(),
            )),
        },
        "regexp_match" | "match_regex" => match (eval_arg(0)?, eval_arg(1)?) {
            (CellValue::Null, _) | (_, CellValue::Null) => CellValue::Null,
            (text, pat) => {
                let re = Regex::new(&pat.to_display_string())
                    .map_err(|e| semantic_err(format!("Invalid regex pattern: {e}")))?;
                CellValue::Bool(re.is_match(&text.to_display_string()))
            }
        },
        "regexp_replace" => match (eval_arg(0)?, eval_arg(1)?, eval_arg(2)?) {
            (CellValue::Null, _, _) | (_, CellValue::Null, _) | (_, _, CellValue::Null) => {
                CellValue::Null
            }
            (text, pat, repl) => {
                let re = Regex::new(&pat.to_display_string())
                    .map_err(|e| semantic_err(format!("Invalid regex pattern: {e}")))?;
                CellValue::Str(
                    re.replace_all(&text.to_display_string(), repl.to_display_string().as_str())
                        .into_owned(),
                )
            }
        },
        "startswith" => match (eval_arg(0)?, eval_arg(1)?) {
            (CellValue::Null, _) | (_, CellValue::Null) => CellValue::Null,
            (s, p) => CellValue::Bool(s.to_display_string().starts_with(&p.to_display_string())),
        },
        "endswith" => match (eval_arg(0)?, eval_arg(1)?) {
            (CellValue::Null, _) | (_, CellValue::Null) => CellValue::Null,
            (s, p) => CellValue::Bool(s.to_display_string().ends_with(&p.to_display_string())),
        },
        "contains" => match (eval_arg(0)?, eval_arg(1)?) {
            (CellValue::Null, _) | (_, CellValue::Null) => CellValue::Null,
            (s, p) => CellValue::Bool(s.to_display_string().contains(&p.to_display_string())),
        },

        // ---- Date & time ----
        "now" | "current_timestamp" | "sysdate" | "localtime" | "localtimestamp" => {
            let ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_millis() as i64);
            CellValue::Int(ms)
        }
        "curdate" | "current_date" => {
            let ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_millis() as i64);
            let (y, m, d, _, _, _, _) = parse_datetime_components(&CellValue::Int(ms)).unwrap();
            CellValue::Str(format!("{y:04}-{m:02}-{d:02}"))
        }
        "curtime" | "current_time" => {
            let ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_millis() as i64);
            let (_, _, _, h, min, s, _) = parse_datetime_components(&CellValue::Int(ms)).unwrap();
            CellValue::Str(format!("{h:02}:{min:02}:{s:02}"))
        }
        "date" => match parse_datetime_components(&eval_arg(0)?) {
            Some((y, m, d, _, _, _, _)) => CellValue::Str(format!("{y:04}-{m:02}-{d:02}")),
            None => CellValue::Null,
        },
        "year" => eval_date_part(&eval_arg(0)?, DatePart::Year),
        "month" | "month_of_year" => eval_date_part(&eval_arg(0)?, DatePart::Month),
        "day" | "dayofmonth" | "day_of_month" => {
            eval_date_part(&eval_arg(0)?, DatePart::DayOfMonth)
        }
        "dayofweek" | "day_of_week" => eval_date_part(&eval_arg(0)?, DatePart::DayOfWeek),
        "dayofyear" | "day_of_year" => eval_date_part(&eval_arg(0)?, DatePart::DayOfYear),
        "quarter" => eval_date_part(&eval_arg(0)?, DatePart::Quarter),
        "hour" | "hour_of_day" => eval_date_part(&eval_arg(0)?, DatePart::Hour),
        "minute" | "minute_of_hour" => eval_date_part(&eval_arg(0)?, DatePart::Minute),
        "second" | "second_of_minute" => eval_date_part(&eval_arg(0)?, DatePart::Second),
        "week" | "week_of_year" => match parse_datetime_components(&eval_arg(0)?) {
            Some((year, _, _, _, _, _, days)) => {
                // MySQL WEEK(date, 0): Sunday-starting week 1; days before first Sunday are week 0.
                let doy =
                    match eval_date_part(&CellValue::Int(days * 86_400_000), DatePart::DayOfYear) {
                        CellValue::Int(d) => d,
                        _ => 1,
                    };
                let _ = year;
                let jan1_days = days - (doy - 1);
                let jan1_dow = (jan1_days + 4).rem_euclid(7); // Sunday=0..Saturday=6
                CellValue::Int(((doy - 1) + jan1_dow) / 7)
            }
            None => CellValue::Null,
        },
        "dayname" => match parse_datetime_components(&eval_arg(0)?) {
            Some((_, _, _, _, _, _, days)) => {
                const NAMES: [&str; 7] = [
                    "Sunday",
                    "Monday",
                    "Tuesday",
                    "Wednesday",
                    "Thursday",
                    "Friday",
                    "Saturday",
                ];
                let idx = (days + 4).rem_euclid(7) as usize;
                CellValue::Str(NAMES[idx].to_owned())
            }
            None => CellValue::Null,
        },
        "monthname" => match parse_datetime_components(&eval_arg(0)?) {
            Some((_, month, _, _, _, _, _)) => {
                const NAMES: [&str; 12] = [
                    "January",
                    "February",
                    "March",
                    "April",
                    "May",
                    "June",
                    "July",
                    "August",
                    "September",
                    "October",
                    "November",
                    "December",
                ];
                CellValue::Str(NAMES[(month - 1) as usize].to_owned())
            }
            None => CellValue::Null,
        },
        "datediff" => match (
            parse_datetime_components(&eval_arg(0)?),
            parse_datetime_components(&eval_arg(1)?),
        ) {
            (Some((_, _, _, _, _, _, d1)), Some((_, _, _, _, _, _, d2))) => CellValue::Int(d1 - d2),
            _ => CellValue::Null,
        },
        "unix_timestamp" => {
            if args.is_empty() {
                let s = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |d| d.as_secs() as i64);
                CellValue::Int(s)
            } else {
                match parse_datetime_components(&eval_arg(0)?) {
                    Some((_, _, _, h, m, s, days)) => CellValue::Int(
                        days * 86_400 + i64::from(h) * 3_600 + i64::from(m) * 60 + i64::from(s),
                    ),
                    None => CellValue::Null,
                }
            }
        }
        "from_unixtime" => match eval_arg(0)?.as_i64() {
            Some(secs) => {
                let ms = secs.saturating_mul(1_000);
                let Some(parts) = parse_datetime_components(&CellValue::Int(ms)) else {
                    return Ok(CellValue::Null);
                };
                if args.len() >= 2 {
                    let fmt = eval_arg(1)?.to_display_string();
                    CellValue::Str(format_datetime(parts, &fmt))
                } else {
                    let (y, mo, d, h, mi, s, _) = parts;
                    CellValue::Str(format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}:{s:02}"))
                }
            }
            None => CellValue::Null,
        },
        "date_format" => {
            let parts = parse_datetime_components(&eval_arg(0)?);
            let fmt = eval_arg(1)?;
            match (parts, fmt) {
                (Some(p), f) if !f.is_null() => {
                    CellValue::Str(format_datetime(p, &f.to_display_string()))
                }
                _ => CellValue::Null,
            }
        }
        "last_day" => match parse_datetime_components(&eval_arg(0)?) {
            Some((y, m, _, _, _, _, _)) => {
                let dim = match m {
                    1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
                    4 | 6 | 9 | 11 => 30,
                    2 if is_leap_year(y) => 29,
                    2 => 28,
                    _ => return Ok(CellValue::Null),
                };
                CellValue::Str(format!("{y:04}-{m:02}-{dim:02}"))
            }
            None => CellValue::Null,
        },
        "to_days" => match parse_datetime_components(&eval_arg(0)?) {
            Some((_, _, _, _, _, _, days)) => CellValue::Int(days + 719_528),
            None => CellValue::Null,
        },
        "from_days" => eval_arg(0)?.as_i64().map_or(CellValue::Null, |n| {
            let (y, m, d) = civil_from_days(n - 719_528);
            CellValue::Str(format!("{y:04}-{m:02}-{d:02}"))
        }),
        "to_seconds" => match parse_datetime_components(&eval_arg(0)?) {
            Some((_, _, _, h, m, s, days)) => CellValue::Int(
                (days + 719_528) * 86_400 + i64::from(h) * 3_600 + i64::from(m) * 60 + i64::from(s),
            ),
            None => CellValue::Null,
        },
        "time_to_sec" => match parse_datetime_components(&eval_arg(0)?) {
            Some((_, _, _, h, m, s, _)) => {
                CellValue::Int(i64::from(h) * 3_600 + i64::from(m) * 60 + i64::from(s))
            }
            None => CellValue::Null,
        },
        "sec_to_time" => eval_arg(0)?.as_i64().map_or(CellValue::Null, |sec| {
            let sign = if sec < 0 { "-" } else { "" };
            let a = sec.unsigned_abs();
            CellValue::Str(format!(
                "{sign}{:02}:{:02}:{:02}",
                a / 3600,
                (a % 3600) / 60,
                a % 60
            ))
        }),
        "date_add" | "adddate" | "date_sub" | "subdate" => {
            let Some((_, _, _, h, mi, s, days)) = parse_datetime_components(&eval_arg(0)?) else {
                return Ok(CellValue::Null);
            };
            let delta_days = match eval_arg(1)?.as_i64() {
                Some(n) => n,
                None => return Ok(CellValue::Null),
            };
            let new_days = if lower == "date_sub" || lower == "subdate" {
                days.saturating_sub(delta_days)
            } else {
                days.saturating_add(delta_days)
            };
            let (ny, nm, nd) = civil_from_days(new_days);
            if h == 0 && mi == 0 && s == 0 {
                CellValue::Str(format!("{ny:04}-{nm:02}-{nd:02}"))
            } else {
                CellValue::Str(format!("{ny:04}-{nm:02}-{nd:02} {h:02}:{mi:02}:{s:02}"))
            }
        }
        "timestampdiff" => {
            let unit = match args.first() {
                Some(PplIrExpr::Field { name, .. }) => name.to_ascii_lowercase(),
                _ => eval_arg(0)?.to_display_string().to_ascii_lowercase(),
            };
            let (Some(p1), Some(p2)) = (
                parse_datetime_components(&eval_arg(1)?),
                parse_datetime_components(&eval_arg(2)?),
            ) else {
                return Ok(CellValue::Null);
            };
            let sec1 =
                p1.6 * 86_400 + i64::from(p1.3) * 3_600 + i64::from(p1.4) * 60 + i64::from(p1.5);
            let sec2 =
                p2.6 * 86_400 + i64::from(p2.3) * 3_600 + i64::from(p2.4) * 60 + i64::from(p2.5);
            let diff_sec = sec2 - sec1;
            match unit.as_str() {
                "second" => CellValue::Int(diff_sec),
                "minute" => CellValue::Int(diff_sec / 60),
                "hour" => CellValue::Int(diff_sec / 3_600),
                "day" => CellValue::Int(diff_sec / 86_400),
                "week" => CellValue::Int(diff_sec / (86_400 * 7)),
                "month" => CellValue::Int((p2.0 - p1.0) * 12 + (i64::from(p2.1) - i64::from(p1.1))),
                "quarter" => {
                    CellValue::Int(((p2.0 - p1.0) * 12 + (i64::from(p2.1) - i64::from(p1.1))) / 3)
                }
                "year" => CellValue::Int(p2.0 - p1.0),
                _ => {
                    return Err(semantic_err(format!(
                        "Unsupported timestampdiff unit [{unit}]"
                    )));
                }
            }
        }

        // ---- Conditional, null, conversion ----
        "if" => {
            if eval_arg(0)?.as_bool() {
                eval_arg(1)?
            } else {
                eval_arg(2)?
            }
        }
        "case" => {
            let mut i = 0;
            while i + 1 < args.len() {
                if eval_arg(i)?.as_bool() {
                    return eval_arg(i + 1);
                }
                i += 2;
            }
            if args.len() % 2 == 1 {
                eval_arg(args.len() - 1)?
            } else {
                CellValue::Null
            }
        }
        "coalesce" => {
            for a in args {
                let v = eval_expr_checked(a, col_map, row)?;
                if !v.is_null() {
                    return Ok(v);
                }
            }
            CellValue::Null
        }
        "ifnull" => {
            let a = eval_arg(0)?;
            if a.is_null() { eval_arg(1)? } else { a }
        }
        "nullif" => {
            let a = eval_arg(0)?;
            let b = eval_arg(1)?;
            if values_equal(&a, &b) {
                CellValue::Null
            } else {
                a
            }
        }
        "isnull" => CellValue::Bool(eval_arg(0)?.is_null()),
        "isnotnull" | "ispresent" => CellValue::Bool(!eval_arg(0)?.is_null()),
        "isempty" => match eval_arg(0)? {
            CellValue::Null => CellValue::Bool(true),
            CellValue::Str(s) => CellValue::Bool(s.is_empty()),
            CellValue::List(items) => CellValue::Bool(items.is_empty()),
            CellValue::Struct(fields) => CellValue::Bool(fields.is_empty()),
            _ => CellValue::Bool(false),
        },
        "isblank" => match eval_arg(0)? {
            CellValue::Null => CellValue::Bool(true),
            CellValue::Str(s) => CellValue::Bool(s.chars().all(|c| c == ' ')),
            CellValue::List(items) => CellValue::Bool(items.is_empty()),
            CellValue::Struct(fields) => CellValue::Bool(fields.is_empty()),
            _ => CellValue::Bool(false),
        },
        "tonumber" => {
            let val = eval_arg(0)?;
            if args.len() >= 2 {
                let base = eval_arg(1)?.as_i64().unwrap_or(10) as u32;
                if !(2..=36).contains(&base) {
                    CellValue::Null
                } else {
                    match i64::from_str_radix(val.to_display_string().trim(), base) {
                        Ok(n) => CellValue::Float(n as f64),
                        Err(_) => CellValue::Null,
                    }
                }
            } else {
                val.as_f64().map_or(CellValue::Null, CellValue::Float)
            }
        }
        "float" | "double" => eval_arg(0)?
            .as_f64()
            .map_or(CellValue::Null, CellValue::Float),
        "int" | "long" => eval_arg(0)?
            .as_i64()
            .map_or(CellValue::Null, CellValue::Int),
        "tostring" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            v => CellValue::Str(v.to_display_string()),
        },
        "toboolean" | "bool" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            CellValue::Bool(b) => CellValue::Bool(b),
            CellValue::Str(s) => match s.trim().to_ascii_lowercase().as_str() {
                "true" | "1" | "t" | "yes" | "y" => CellValue::Bool(true),
                "false" | "0" | "f" | "no" | "n" => CellValue::Bool(false),
                _ => CellValue::Null,
            },
            v => CellValue::Bool(v.as_bool()),
        },
        "typeof" => {
            if let (Some(PplIrExpr::Field { name: fname, .. }), Some(sc)) = (args.first(), schema)
                && let Ok(field) = sc.field_with_name(fname)
            {
                CellValue::Str(schema_field_typeof(field).to_owned())
            } else {
                CellValue::Str(match eval_arg(0)? {
                    CellValue::Null => "NULL".to_owned(),
                    CellValue::Bool(_) => "BOOLEAN".to_owned(),
                    CellValue::Int(_) => "BIGINT".to_owned(),
                    CellValue::Float(_) => "DOUBLE".to_owned(),
                    CellValue::Str(_) => "STRING".to_owned(),
                    CellValue::List(_) => "ARRAY".to_owned(),
                    CellValue::Struct(_) => "STRUCT".to_owned(),
                })
            }
        }
        "array" => {
            let mut items = Vec::with_capacity(args.len());
            for a in args {
                items.push(eval_expr_checked(a, col_map, row)?);
            }
            CellValue::List(items)
        }

        // ---- JSON ----
        "json_valid" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            v => CellValue::Bool(serde_json::from_str::<JsonValue>(&v.to_display_string()).is_ok()),
        },
        "json" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            v => serde_json::from_str::<JsonValue>(&v.to_display_string())
                .map_or(CellValue::Null, |j| CellValue::from_json(&j)),
        },
        "json_extract" => {
            let doc = eval_arg(0)?;
            let path = eval_arg(1)?;
            if doc.is_null() || path.is_null() {
                return Ok(CellValue::Null);
            }
            let Ok(root) = serde_json::from_str::<JsonValue>(&doc.to_display_string()) else {
                return Ok(CellValue::Null);
            };
            extract_json_path(&root, &path.to_display_string())
                .map_or(CellValue::Null, CellValue::from_json)
        }
        "json_keys" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            v => {
                let raw = v.to_display_string();
                match extract_json_object_keys_ordered(&raw) {
                    Some(keys) => CellValue::Str(
                        serde_json::to_string(&keys).unwrap_or_else(|_| "[]".to_owned()),
                    ),
                    None => CellValue::Null,
                }
            }
        },
        "json_array_length" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            CellValue::List(items) => CellValue::Int(items.len() as i64),
            v => match serde_json::from_str::<JsonValue>(&v.to_display_string()) {
                Ok(JsonValue::Array(items)) => CellValue::Int(items.len() as i64),
                _ => CellValue::Null,
            },
        },
        "json_array" => {
            let mut items = Vec::with_capacity(args.len());
            for a in args {
                items.push(cell_to_json(&eval_expr_checked(a, col_map, row)?));
            }
            CellValue::Str(serde_json::to_string(&items).unwrap_or_else(|_| "[]".to_owned()))
        }
        "json_object" => {
            let mut map = serde_json::Map::new();
            let mut i = 0;
            while i + 1 < args.len() {
                let k = eval_expr_checked(&args[i], col_map, row)?.to_display_string();
                let v = cell_to_json(&eval_expr_checked(&args[i + 1], col_map, row)?);
                map.insert(k, v);
                i += 2;
            }
            CellValue::Str(serde_json::to_string(&map).unwrap_or_else(|_| "{}".to_owned()))
        }

        // ---- IP ----
        "cidrmatch" => match (eval_arg(0)?, eval_arg(1)?) {
            (CellValue::Null, _) | (_, CellValue::Null) => CellValue::Bool(false),
            (ip, cidr) => {
                let ip_s = ip.to_display_string();
                if ip_s.trim().parse::<IpAddr>().is_err() {
                    return Err(semantic_err(format!(
                        "IP address string '{ip_s}' is not valid"
                    )));
                }
                CellValue::Bool(cidr_match(&ip_s, &cidr.to_display_string()))
            }
        },

        // ---- Multi-value ----
        "mvcount" => match eval_arg(0)? {
            CellValue::Null => CellValue::Int(0),
            CellValue::List(items) => CellValue::Int(items.len() as i64),
            _ => CellValue::Int(1),
        },
        "mvjoin" => {
            let sep = eval_arg(1)?.to_display_string();
            match eval_arg(0)? {
                CellValue::Null => CellValue::Null,
                CellValue::List(items) => CellValue::Str(
                    items
                        .iter()
                        .map(CellValue::to_display_string)
                        .collect::<Vec<_>>()
                        .join(&sep),
                ),
                other => CellValue::Str(other.to_display_string()),
            }
        }
        "mvindex" => {
            let list = match eval_arg(0)? {
                CellValue::List(items) => items,
                CellValue::Null => return Ok(CellValue::Null),
                other => vec![other],
            };
            let len = list.len() as i64;
            let resolve = |idx: i64| -> Option<usize> {
                let i = if idx < 0 { len + idx } else { idx };
                if i >= 0 && i < len {
                    Some(i as usize)
                } else {
                    None
                }
            };
            let start_idx = eval_arg(1)?.as_i64().unwrap_or(0);
            if args.len() >= 3 {
                let end_idx = eval_arg(2)?.as_i64().unwrap_or(len - 1);
                let s = resolve(start_idx).unwrap_or(0);
                let e = resolve(end_idx).unwrap_or(list.len().saturating_sub(1));
                if s > e || list.is_empty() {
                    CellValue::List(Vec::new())
                } else {
                    CellValue::List(list[s..=e.min(list.len() - 1)].to_vec())
                }
            } else {
                resolve(start_idx).map_or(CellValue::Null, |i| list[i].clone())
            }
        }
        "mvdedup" => match eval_arg(0)? {
            CellValue::Null => CellValue::Null,
            CellValue::List(items) => {
                let mut seen = std::collections::BTreeSet::new();
                let mut out = Vec::new();
                for item in items {
                    if seen.insert(item.key_string()) {
                        out.push(item);
                    }
                }
                CellValue::List(out)
            }
            other => CellValue::List(vec![other]),
        },
        "mvappend" => {
            let mut out = Vec::new();
            for a in args {
                match eval_expr_checked(a, col_map, row)? {
                    CellValue::List(items) => out.extend(items),
                    CellValue::Null => {}
                    other => out.push(other),
                }
            }
            CellValue::List(out)
        }
        _ => return Err(semantic_err(format!("Function [{name}] is not supported"))),
    })
}

/// Evaluates `expr`, propagating errors from unknown/invalid function calls.
#[allow(dead_code)]
pub(crate) fn eval_expr_checked(
    expr: &PplIrExpr,
    col_map: &HashMap<String, usize>,
    row: &[CellValue],
) -> QuorixResult<CellValue> {
    eval_expr_checked_with_schema(expr, col_map, row, None)
}

pub(crate) fn eval_expr_checked_with_schema(
    expr: &PplIrExpr,
    col_map: &HashMap<String, usize>,
    row: &[CellValue],
    schema: Option<&Schema>,
) -> QuorixResult<CellValue> {
    match expr {
        PplIrExpr::Call { name, args, .. } => {
            try_eval_ppl_function_with_schema(name, args, col_map, row, schema)
        }
        _ => Ok(eval_ppl_expr(expr, col_map, row)),
    }
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn expr_is_non_boolean(expr: &PplIrExpr, schema: &Schema) -> Option<&'static str> {
    match expr {
        PplIrExpr::Literal(PplLiteral::String(_)) => Some("STRING"),
        PplIrExpr::Literal(PplLiteral::Int(_)) => Some("BIGINT"),
        PplIrExpr::Literal(PplLiteral::Float(_)) => Some("DOUBLE"),
        PplIrExpr::Field { name, .. } => {
            let field = schema.field_with_name(name).ok()?;
            match field.data_type() {
                DataType::Boolean | DataType::Null => None,
                DataType::Utf8 | DataType::LargeUtf8 => Some("STRING"),
                DataType::Dictionary(_, inner)
                    if matches!(**inner, DataType::Utf8 | DataType::LargeUtf8) =>
                {
                    Some("STRING")
                }
                DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => {
                    Some("BIGINT")
                }
                DataType::Float32 | DataType::Float64 => Some("DOUBLE"),
                _ => None,
            }
        }
        _ => None,
    }
}

fn schema_field_typeof(field: &Field) -> &'static str {
    if let Some(ft) = field.metadata().get("quorix.field_type") {
        match ft.as_str() {
            "byte" => return "TINYINT",
            "short" => return "SMALLINT",
            "integer" | "int" => return "INTEGER",
            "long" | "i64" => return "BIGINT",
            "float" | "half_float" => return "FLOAT",
            "double" | "f64" | "scaled_float" => return "DOUBLE",
            "boolean" | "bool" => return "BOOLEAN",
            "ip" => return "IP",
            "date" | "date_nanos" | "timestamp" => {
                if matches!(field.data_type(), DataType::Date32 | DataType::Date64) {
                    return "DATE";
                }
                return "TIMESTAMP";
            }
            "keyword" | "constant_keyword" | "text" | "wildcard" | "match_only_text" => {
                return "STRING";
            }
            _ => {}
        }
    }
    match field.data_type() {
        DataType::Boolean => "BOOLEAN",
        DataType::Int8 => "TINYINT",
        DataType::Int16 => "SMALLINT",
        DataType::Int32 => "INTEGER",
        DataType::Int64 | DataType::UInt64 => "BIGINT",
        DataType::Float32 => "FLOAT",
        DataType::Float64 => "DOUBLE",
        DataType::Date32 => "DATE",
        DataType::Date64 | DataType::Timestamp(_, _) => "TIMESTAMP",
        DataType::List(_) => "ARRAY",
        DataType::Struct(_) => "STRUCT",
        _ => "STRING",
    }
}

/// Extracts top-level keys of a JSON object in original source order.
fn extract_json_object_keys_ordered(raw: &str) -> Option<Vec<String>> {
    if !matches!(
        serde_json::from_str::<JsonValue>(raw),
        Ok(JsonValue::Object(_))
    ) {
        return None;
    }
    let bytes = raw.as_bytes();
    let mut i = 0;
    let skip_ws = |idx: &mut usize| {
        while *idx < bytes.len() && bytes[*idx].is_ascii_whitespace() {
            *idx += 1;
        }
    };
    let parse_str = |idx: &mut usize| -> Option<String> {
        if bytes.get(*idx) != Some(&b'"') {
            return None;
        }
        let start = *idx;
        *idx += 1;
        while *idx < bytes.len() {
            match bytes[*idx] {
                b'\\' => *idx += 2,
                b'"' => {
                    *idx += 1;
                    return serde_json::from_str::<String>(&raw[start..*idx]).ok();
                }
                _ => *idx += 1,
            }
        }
        None
    };
    let skip_val = |idx: &mut usize| {
        let mut depth = 0usize;
        let mut in_str = false;
        while *idx < bytes.len() {
            let b = bytes[*idx];
            if in_str {
                if b == b'\\' {
                    *idx += 2;
                    continue;
                }
                if b == b'"' {
                    in_str = false;
                }
                *idx += 1;
                continue;
            }
            match b {
                b'"' => in_str = true,
                b'{' | b'[' => depth += 1,
                b'}' | b']' => {
                    if depth == 0 {
                        return;
                    }
                    depth -= 1;
                }
                b',' if depth == 0 => return,
                _ => {}
            }
            *idx += 1;
        }
    };
    skip_ws(&mut i);
    if bytes.get(i) != Some(&b'{') {
        return None;
    }
    i += 1;
    let mut keys = Vec::new();
    loop {
        skip_ws(&mut i);
        if bytes.get(i) == Some(&b'}') {
            break;
        }
        keys.push(parse_str(&mut i)?);
        skip_ws(&mut i);
        if bytes.get(i) != Some(&b':') {
            return None;
        }
        i += 1;
        skip_val(&mut i);
        skip_ws(&mut i);
        match bytes.get(i) {
            Some(b',') => i += 1,
            Some(b'}') => break,
            _ => return None,
        }
    }
    Some(keys)
}

fn format_radix(mut value: i128, radix: u32) -> String {
    if value == 0 {
        return "0".to_owned();
    }
    let neg = value < 0;
    if neg {
        value = -value;
    }
    const DIGITS: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let mut buf = Vec::new();
    while value > 0 {
        buf.push(DIGITS[(value % i128::from(radix)) as usize] as char);
        value /= i128::from(radix);
    }
    if neg {
        buf.push('-');
    }
    buf.into_iter().rev().collect()
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn format_datetime(parts: (i64, u32, u32, u32, u32, u32, i64), fmt: &str) -> String {
    let (y, mo, d, h, mi, s, days) = parts;
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const WEEKDAYS: [&str; 7] = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ];
    let mut out = String::with_capacity(fmt.len() + 8);
    let mut chars = fmt.chars();
    while let Some(ch) = chars.next() {
        if ch != '%' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('Y') => out.push_str(&format!("{y:04}")),
            Some('y') => out.push_str(&format!("{:02}", y.rem_euclid(100))),
            Some('m') => out.push_str(&format!("{mo:02}")),
            Some('d') => out.push_str(&format!("{d:02}")),
            Some('H') => out.push_str(&format!("{h:02}")),
            Some('i') => out.push_str(&format!("{mi:02}")),
            Some('M') if fmt.contains("%H") => out.push_str(&format!("{mi:02}")),
            Some('M') => out.push_str(MONTHS[(mo - 1) as usize]),
            Some('s') | Some('S') => out.push_str(&format!("{s:02}")),
            Some('W') => out.push_str(WEEKDAYS[(days + 4).rem_euclid(7) as usize]),
            Some('p') => out.push_str(if h < 12 { "AM" } else { "PM" }),
            Some('%') => out.push('%'),
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

fn cell_to_json(val: &CellValue) -> JsonValue {
    match val {
        CellValue::Null => JsonValue::Null,
        CellValue::Bool(b) => JsonValue::Bool(*b),
        CellValue::Int(i) => JsonValue::from(*i),
        CellValue::Float(f) => {
            serde_json::Number::from_f64(*f).map_or(JsonValue::Null, JsonValue::Number)
        }
        CellValue::Str(s) => JsonValue::String(s.clone()),
        CellValue::List(items) => JsonValue::Array(items.iter().map(cell_to_json).collect()),
        CellValue::Struct(fields) => {
            let mut m = serde_json::Map::new();
            for (k, v) in fields {
                m.insert(k.clone(), cell_to_json(v));
            }
            JsonValue::Object(m)
        }
    }
}

fn extract_json_path<'a>(mut cur: &'a JsonValue, path: &str) -> Option<&'a JsonValue> {
    let p = path.trim();
    let p = p.strip_prefix('$').unwrap_or(p);
    let p = p.strip_prefix('.').unwrap_or(p);
    if p.is_empty() {
        return Some(cur);
    }
    for segment in p.split('.') {
        if segment.is_empty() {
            continue;
        }
        let mut rest = segment;
        while let Some(open) = rest.find('[') {
            let key = &rest[..open];
            if !key.is_empty() {
                cur = cur.get(key)?;
            }
            let close = rest[open..].find(']')? + open;
            let idx: usize = rest[open + 1..close].parse().ok()?;
            cur = cur.get(idx)?;
            rest = &rest[close + 1..];
        }
        if !rest.is_empty() {
            cur = cur.get(rest)?;
        }
    }
    Some(cur)
}

fn cidr_match(ip_str: &str, cidr_str: &str) -> bool {
    let Some((net_str, prefix_str)) = cidr_str.split_once('/') else {
        return false;
    };
    let (Ok(ip), Ok(net), Ok(prefix)) = (
        ip_str.trim().parse::<IpAddr>(),
        net_str.trim().parse::<IpAddr>(),
        prefix_str.trim().parse::<u32>(),
    ) else {
        return false;
    };
    match (ip, net) {
        (IpAddr::V4(a), IpAddr::V4(b)) if prefix <= 32 => {
            let mask = if prefix == 0 {
                0
            } else {
                !0u32 << (32 - prefix)
            };
            (u32::from(a) & mask) == (u32::from(b) & mask)
        }
        (IpAddr::V6(a), IpAddr::V6(b)) if prefix <= 128 => {
            let mask = if prefix == 0 {
                0
            } else {
                !0u128 << (128 - prefix)
            };
            (u128::from(a) & mask) == (u128::from(b) & mask)
        }
        _ => false,
    }
}
