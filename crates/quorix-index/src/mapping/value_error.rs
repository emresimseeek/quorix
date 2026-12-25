//! The error of a field value that does not fit the type of the field.
//!
//! The reason names the field, its type and the value; [`with_document_id`] adds the id, which
//! the parser does not know. The cause below it says what is wrong with the value.

use quorix_common::{CausedBy, FieldMapping, FieldType, QuorixError};

const PREVIEW: &str = "]. Preview of field's value: '";

/// The JSON token a value was read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Token {
    Str,
    Int,
    Fraction,
    True,
    False,
    Object,
    Null,
}

impl Token {
    const fn name(self) -> &'static str {
        match self {
            Self::Str => "VALUE_STRING",
            Self::Int => "VALUE_NUMBER_INT",
            Self::Fraction => "VALUE_NUMBER_FLOAT",
            Self::True => "VALUE_TRUE",
            Self::False => "VALUE_FALSE",
            Self::Object => "START_OBJECT",
            Self::Null => "VALUE_NULL",
        }
    }
}

fn cause(error_type: &str, reason: impl Into<String>) -> CausedBy {
    CausedBy::new(error_type, reason)
}

fn argument(reason: impl Into<String>) -> CausedBy {
    cause("illegal_argument_exception", reason)
}

/// Whether [`cause_of`] knows the type.
pub(super) const fn covers(field_type: FieldType) -> bool {
    is_number(field_type)
        || matches!(
            field_type,
            FieldType::Boolean
                | FieldType::Date
                | FieldType::DateNanos
                | FieldType::Ip
                | FieldType::Version
                | FieldType::Keyword
                | FieldType::Text
                | FieldType::MatchOnlyText
                | FieldType::Wildcard
                | FieldType::ConstantKeyword
                | FieldType::TokenCount
                | FieldType::FlatObject
        )
        || super::codecs::is_range_field_type(field_type)
}

/// The numeric types whose empty strings count as missing values.
pub(super) const fn is_number(field_type: FieldType) -> bool {
    matches!(
        field_type,
        FieldType::Long
            | FieldType::Integer
            | FieldType::Short
            | FieldType::Byte
            | FieldType::UnsignedLong
            | FieldType::Double
            | FieldType::Float
            | FieldType::HalfFloat
            | FieldType::ScaledFloat
            | FieldType::RankFeature
    )
}

fn number_cause(field_type: FieldType, token: Token, text: &str, coerce: bool) -> CausedBy {
    // The class a value is read as, and how messages name the type.
    let (class, name) = match field_type {
        FieldType::Long => ("Long", "a long"),
        FieldType::Integer => ("Integer", "an integer"),
        FieldType::Short => ("Short", "a short"),
        FieldType::Byte => ("Integer", "a byte"),
        FieldType::UnsignedLong => ("BigInteger", "an unsigned long"),
        FieldType::Double | FieldType::ScaledFloat => ("Double", "a double"),
        _ => ("Float", "a float"),
    };
    let whole = !matches!(class, "Double" | "Float");
    let number = text.trim().parse::<f64>().ok();
    match token {
        Token::True | Token::False | Token::Object | Token::Null => {
            return cause(
                "input_coercion_exception",
                format!(
                    "Current token ({}) not numeric, cannot use numeric value accessors",
                    token.name()
                ),
            );
        }
        Token::Str if !coerce => return argument(format!("{class} value passed as String")),
        Token::Str if number.is_none() => {
            let reason = if text.is_empty() {
                "empty String".to_owned()
            } else {
                format!("For input string: \"{text}\"")
            };
            // These two are read as decimals, whose own exception is replaced.
            return if matches!(field_type, FieldType::Long | FieldType::UnsignedLong) {
                argument(reason)
            } else {
                cause("number_format_exception", reason)
            };
        }
        _ => {}
    }
    let number = number.unwrap_or(f64::NAN);
    if whole && !coerce && number.fract() != 0.0 {
        return argument(format!(
            "{text} cannot be converted to {class} without data loss"
        ));
    }
    if token != Token::Str {
        let accessor = match field_type {
            FieldType::Long => Some(("long", i64::MIN as f64, i64::MAX as f64)),
            FieldType::Integer | FieldType::Short | FieldType::Byte => {
                Some(("int", f64::from(i32::MIN), f64::from(i32::MAX)))
            }
            _ => None,
        };
        if let Some((accessor, min, max)) = accessor
            && !(min..=max).contains(&number)
        {
            let (min, max) = if accessor == "long" {
                (i64::MIN, i64::MAX)
            } else {
                (i64::from(i32::MIN), i64::from(i32::MAX))
            };
            return cause(
                "input_coercion_exception",
                format!("Numeric value ({text}) out of range of `{accessor}` ({min} - {max})"),
            );
        }
    }
    if whole {
        argument(format!("Value [{text}] is out of range for {name}"))
    } else if field_type == FieldType::RankFeature && number.is_finite() {
        argument(format!(
            "featureValue must be a positive normal float, got: {number:?}"
        ))
    } else {
        argument(format!(
            "[{field_type}] supports only finite values, but got [{text}]"
        ))
    }
}

/// What is wrong with the value `text` of `field`. `leaf` is the last part of its path and
/// `format` the date format it is read with.
pub(super) fn cause_of(
    field: &FieldMapping,
    path: &str,
    leaf: &str,
    token: Token,
    text: &str,
    coerce: bool,
    format: &str,
) -> CausedBy {
    match field.field_type {
        number if is_number(number) => number_cause(number, token, text, coerce),
        FieldType::Boolean if token == Token::Str => argument(format!(
            "Failed to parse value [{text}] as only [true] or [false] are allowed."
        )),
        FieldType::Boolean => cause(
            "input_coercion_exception",
            format!("Current token ({}) not of boolean type", token.name()),
        ),
        FieldType::FlatObject => cause(
            "parsing_exception",
            format!(
                "[{path}] unexpected token [{}] in flat_object field value",
                match token {
                    Token::Int | Token::Fraction => "VALUE_NUMBER",
                    Token::True | Token::False => "VALUE_BOOLEAN",
                    other => other.name(),
                }
            ),
        ),
        FieldType::IpRange if token == Token::Str => {
            argument(format!("Expected [ip/prefix] but was [{text}]"))
        }
        range if super::codecs::is_range_field_type(range) => cause(
            "mapper_parsing_exception",
            format!("error parsing field [{path}], expected an object but got {leaf}"),
        ),
        FieldType::ConstantKeyword if token == Token::Null => {
            argument(format!("constant keyword field [{path}] must have a value"))
        }
        _ if token == Token::Object => cause(
            "illegal_state_exception",
            "Can't get text on a START_OBJECT at 1:1",
        ),
        FieldType::Date | FieldType::DateNanos if text.is_empty() => {
            argument("cannot parse empty date")
        }
        FieldType::Date | FieldType::DateNanos => {
            let failed = argument(format!(
                "failed to parse date field [{text}] with format [{format}]"
            ));
            if format.contains("||") {
                failed.with_cause(cause(
                    "date_time_parse_exception",
                    "Failed to parse with all enclosed parsers",
                ))
            } else {
                failed
            }
        }
        FieldType::Ip => argument(format!("'{text}' is not an IP string literal.")),
        FieldType::Version if text.is_empty() => argument("Version string cannot be null or empty"),
        FieldType::Version => argument(format!("Invalid semantic version format: [{text}]")),
        FieldType::ConstantKeyword => argument(format!(
            "constant keyword field [{path}] must have a value of [{}]",
            field.constant_value.as_deref().unwrap_or_default()
        )),
        _ => argument(format!("failed to parse value [{text}]")),
    }
}

/// The error of `value` in the field `path`, without the id of the document.
pub(super) fn failed(
    path: &str,
    field_type: FieldType,
    value: &str,
    caused_by: CausedBy,
) -> QuorixError {
    QuorixError::MapperParsing {
        reason: format!("failed to parse field [{path}] of type [{field_type}{PREVIEW}{value}'"),
        index: None,
        caused_by: Some(Box::new(caused_by)),
    }
}

/// Adds the id of the document to the error of a field value; other errors stay as they are.
#[must_use]
pub fn with_document_id(err: QuorixError, id: impl FnOnce() -> String) -> QuorixError {
    match err {
        QuorixError::MapperParsing {
            mut reason,
            index,
            caused_by,
        } => {
            if reason.starts_with("failed to parse field [")
                && let Some(at) = reason.find(PREVIEW)
            {
                reason.insert_str(at + 1, &format!(" in document with id '{}'", id()));
            }
            QuorixError::MapperParsing {
                reason,
                index,
                caused_by,
            }
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn number(field_type: FieldType, token: Token, text: &str, coerce: bool) -> (String, String) {
        let found = number_cause(field_type, token, text, coerce);
        (found.error_type, found.reason)
    }

    #[test]
    fn causes_of_numbers_follow_the_type_and_the_token() {
        let cases = [
            (
                FieldType::Integer,
                Token::Str,
                "xx",
                true,
                "number_format_exception",
                "For input string: \"xx\"",
            ),
            (
                FieldType::Long,
                Token::Str,
                "xx",
                true,
                "illegal_argument_exception",
                "For input string: \"xx\"",
            ),
            (
                FieldType::Integer,
                Token::Str,
                "9999999999",
                true,
                "illegal_argument_exception",
                "Value [9999999999] is out of range for an integer",
            ),
            (
                FieldType::Integer,
                Token::Int,
                "9999999999",
                true,
                "input_coercion_exception",
                "Numeric value (9999999999) out of range of `int` (-2147483648 - 2147483647)",
            ),
            (
                FieldType::Short,
                Token::Int,
                "70000",
                true,
                "illegal_argument_exception",
                "Value [70000] is out of range for a short",
            ),
            (
                FieldType::Integer,
                Token::Fraction,
                "1.5",
                false,
                "illegal_argument_exception",
                "1.5 cannot be converted to Integer without data loss",
            ),
            (
                FieldType::Float,
                Token::Str,
                "1",
                false,
                "illegal_argument_exception",
                "Float value passed as String",
            ),
            (
                FieldType::Double,
                Token::True,
                "true",
                true,
                "input_coercion_exception",
                "Current token (VALUE_TRUE) not numeric, cannot use numeric value accessors",
            ),
            (
                FieldType::UnsignedLong,
                Token::Int,
                "-1",
                true,
                "illegal_argument_exception",
                "Value [-1] is out of range for an unsigned long",
            ),
        ];
        for (field_type, token, text, coerce, error_type, reason) in cases {
            assert_eq!(
                number(field_type, token, text, coerce),
                (error_type.to_owned(), reason.to_owned()),
                "{field_type} {token:?} {text}"
            );
        }
    }

    #[test]
    fn the_id_is_added_to_errors_of_field_values_only() {
        let err = failed("n", FieldType::Integer, "xx", argument("x"));
        let QuorixError::MapperParsing { reason, .. } = with_document_id(err, || "7".to_owned())
        else {
            panic!("mapper error expected");
        };
        assert_eq!(
            reason,
            "failed to parse field [n] of type [integer] in document with id '7'. Preview of field's value: 'xx'"
        );
        let other = QuorixError::IllegalArgument {
            reason: "a".to_owned(),
        };
        assert!(matches!(
            with_document_id(other, || unreachable!()),
            QuorixError::IllegalArgument { .. }
        ));
    }
}
