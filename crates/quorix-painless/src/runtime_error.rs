//! Runtime script errors mapped to OpenSearch `script_exception` envelopes.

use std::error::Error;
use std::fmt;

use quorix_common::{CausedBy, OpenSearchErrorBody, OpenSearchErrorEnvelope, RootCause};

use crate::error::CompileError;

/// Stable non-zero status codes returned across the `extern "C"` JIT helper ABI.
pub const ERR_MEMORY_LIMIT_EXCEEDED: i32 = 1;
/// Status code for exhausted loop/JIT fuel.
pub const ERR_FUEL_EXHAUSTED: i32 = 2;
/// Status code for exceeding the maximum call depth.
pub const ERR_CALL_DEPTH_EXCEEDED: i32 = 3;
/// Status code for a null dereference or null trampoline pointer.
pub const ERR_NULL_POINTER: i32 = 4;
/// Status code for division by zero.
pub const ERR_DIVISION_BY_ZERO: i32 = 5;
/// Status code for an out-of-bounds index.
pub const ERR_INDEX_OUT_OF_BOUNDS: i32 = 6;
/// Status code for a dynamic type mismatch.
pub const ERR_TYPE_ERROR: i32 = 7;
/// Status code for an illegal argument.
pub const ERR_ILLEGAL_ARGUMENT: i32 = 8;
/// Status code for an illegal state.
pub const ERR_ILLEGAL_STATE: i32 = 9;
/// Status code for a string exceeding the single-chunk payload cap.
pub const ERR_STRING_TOO_LONG: i32 = 10;
/// Status code for a user-thrown exception.
pub const ERR_USER_THROWN: i32 = 11;
/// Status code for a compile-time script error surfaced at runtime.
pub const ERR_COMPILE_ERROR: i32 = 12;
/// Status code for exceeding the bounded backtracking limit of a fancy regex.
pub const ERR_REGEX_LIMIT_EXCEEDED: i32 = 13;
/// Status code for a Java `NumberFormatException`-style parse failure.
pub const ERR_NUMBER_FORMAT: i32 = 14;
/// Status code for an illegal argument carrying an explicit diagnostic message.
pub const ERR_ILLEGAL_ARGUMENT_MESSAGE: i32 = 15;
/// Status code for an illegal state carrying an explicit diagnostic message.
pub const ERR_ILLEGAL_STATE_MESSAGE: i32 = 16;
/// Status code for exceeding a bounded stdlib stream step/element budget.
pub const ERR_STREAM_LIMIT_EXCEEDED: i32 = 17;

/// Status code for a write to an unmodifiable collection such as `params`.
pub const ERR_UNSUPPORTED_OPERATION: i32 = 18;
/// Status code for cooperative task cancellation during script execution.
pub const ERR_CANCELLED: i32 = 19;

/// A deterministic Painless runtime or ABI-boundary failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScriptError {
    /// The per-script 2-level arena exceeded its configured hard memory cap.
    MemoryLimitExceeded {
        /// Bytes requested by the failed allocation.
        requested: usize,
        /// Configured arena cap in bytes.
        limit: usize,
        /// Bytes already used in the current document before the request.
        used: usize,
    },
    /// JIT/loop fuel reached zero.
    FuelExhausted,
    /// Execution stopped because the owning task was cancelled.
    Cancelled,
    /// Recursive calls exceeded the configured maximum call depth.
    CallDepthExceeded,
    /// A null value, pointer, or arena handle was dereferenced.
    NullPointer,
    /// Division or remainder by zero.
    DivisionByZero,
    /// List/segment index was outside the valid range.
    IndexOutOfBounds,
    /// Dynamic value tag did not match the requested operation.
    TypeError,
    /// An argument was outside the accepted domain.
    IllegalArgument,
    /// An internal or script state invariant was violated.
    IllegalState,
    /// A string exceeds the single-chunk payload cap.
    StringTooLong,
    /// A script explicitly threw a user exception.
    UserThrown,
    /// A compile-time diagnostic surfaced during execution.
    Compile(CompileError),
    /// A non-linear regex exceeded its `script.painless.regex.limit-factor`
    /// bounded backtracking budget.
    RegexLimitExceeded,
    /// Tier 1 does not know a member; the interpreter has to run the script.
    NotInTier1(String),
    /// A primitive parser rejected its input (Java `NumberFormatException`).
    NumberFormat(String),
    /// An argument was invalid, with an explicit OpenSearch-style diagnostic.
    IllegalArgumentMessage(String),
    /// A runtime invariant was violated, with an explicit OpenSearch-style diagnostic.
    IllegalStateMessage(String),
    /// A write to an unmodifiable collection (Java `UnsupportedOperationException`).
    UnsupportedOperation,
    /// An uncaught `throw new Exception(msg)`.
    GenericException(String),
    /// Any other exception of Java: its type in a response and its message.
    Java {
        /// Type of the error, such as `arithmetic_exception`.
        kind: &'static str,
        /// Message of the error.
        message: String,
    },
    /// A bounded stdlib stream exceeded its configured step or element budget.
    StreamLimitExceeded {
        /// `"steps"` or `"elements"`.
        kind: &'static str,
        /// Configured hard cap.
        limit: usize,
    },
}

impl ScriptError {
    /// Canonical OpenSearch exception identifier mapped for all script errors.
    #[must_use]
    pub const fn error_type(&self) -> &'static str {
        "script_exception"
    }

    /// Stable non-zero numeric status code used by `extern "C"` helper trampolines.
    #[must_use]
    pub const fn error_code(&self) -> i32 {
        match self {
            Self::MemoryLimitExceeded { .. } => ERR_MEMORY_LIMIT_EXCEEDED,
            Self::FuelExhausted => ERR_FUEL_EXHAUSTED,
            Self::Cancelled => ERR_CANCELLED,
            Self::CallDepthExceeded => ERR_CALL_DEPTH_EXCEEDED,
            Self::NullPointer => ERR_NULL_POINTER,
            Self::DivisionByZero => ERR_DIVISION_BY_ZERO,
            Self::IndexOutOfBounds => ERR_INDEX_OUT_OF_BOUNDS,
            Self::TypeError => ERR_TYPE_ERROR,
            Self::IllegalArgument => ERR_ILLEGAL_ARGUMENT,
            Self::IllegalState => ERR_ILLEGAL_STATE,
            Self::StringTooLong => ERR_STRING_TOO_LONG,
            Self::UserThrown => ERR_USER_THROWN,
            Self::Compile(_) => ERR_COMPILE_ERROR,
            Self::RegexLimitExceeded => ERR_REGEX_LIMIT_EXCEEDED,
            Self::NumberFormat(_) => ERR_NUMBER_FORMAT,
            Self::IllegalArgumentMessage(_) => ERR_ILLEGAL_ARGUMENT_MESSAGE,
            Self::IllegalStateMessage(_) => ERR_ILLEGAL_STATE_MESSAGE,
            Self::StreamLimitExceeded { .. } => ERR_STREAM_LIMIT_EXCEEDED,
            Self::UnsupportedOperation => ERR_UNSUPPORTED_OPERATION,
            Self::GenericException(_) | Self::Java { .. } => ERR_USER_THROWN,
            Self::NotInTier1(_) => ERR_ILLEGAL_STATE,
        }
    }

    /// Short root-cause reason string used in OpenSearch error envelopes.
    #[must_use]
    pub const fn reason(&self) -> &'static str {
        match self {
            Self::MemoryLimitExceeded { .. } => "memory limit exceeded",
            Self::FuelExhausted => "script execution fuel exhausted",
            Self::Cancelled => "script execution cancelled",
            Self::CallDepthExceeded => "maximum call depth exceeded",
            Self::NullPointer => "null pointer",
            Self::DivisionByZero => "division by zero",
            Self::IndexOutOfBounds => "index out of bounds",
            Self::TypeError => "type error",
            Self::IllegalArgument => "illegal argument",
            Self::IllegalState => "illegal state",
            Self::StringTooLong => "string too long",
            Self::UserThrown => "user thrown exception",
            Self::Compile(_) => "compile error",
            Self::RegexLimitExceeded => "regex limit exceeded",
            Self::NumberFormat(_) => "number format error",
            Self::IllegalArgumentMessage(_) => "illegal argument",
            Self::IllegalStateMessage(_) => "illegal state",
            Self::StreamLimitExceeded { .. } => "stream limit exceeded",
            Self::UnsupportedOperation => "unsupported operation",
            Self::GenericException(_) => "exception",
            Self::NotInTier1(_) => "not in tier 1",
            Self::Java { kind, .. } => kind,
        }
    }

    /// Detailed diagnostic message embedded in the `caused_by` chain.
    #[must_use]
    pub fn detail_message(&self) -> String {
        match self {
            Self::MemoryLimitExceeded {
                requested,
                limit,
                used,
            } => format!(
                "script arena memory limit exceeded: requested {requested} bytes (used {used} of {limit} bytes)"
            ),
            Self::Compile(err) => err.detail_message(),
            Self::RegexLimitExceeded => "regex backtracking limit exceeded".to_owned(),
            Self::NumberFormat(message)
            | Self::IllegalArgumentMessage(message)
            | Self::IllegalStateMessage(message)
            | Self::GenericException(message)
            | Self::NotInTier1(message)
            | Self::Java { message, .. } => message.clone(),
            Self::StreamLimitExceeded { kind, limit } => {
                format!("bounded stream exceeded its {kind} budget of {limit}")
            }
            other => format!("painless runtime error: {}", other.reason()),
        }
    }

    /// Concrete nested exception type matching OpenSearch script failure chains.
    #[must_use]
    pub const fn cause_type(&self) -> &'static str {
        match self {
            Self::MemoryLimitExceeded { .. } => "circuit_breaking_exception",
            Self::Compile(_) => "illegal_argument_exception",
            Self::NullPointer => "null_pointer_exception",
            Self::DivisionByZero => "arithmetic_exception",
            Self::IndexOutOfBounds => "index_out_of_bounds_exception",
            Self::TypeError => "class_cast_exception",
            Self::UserThrown => "user_exception",
            Self::RegexLimitExceeded => "regex_limit_exceeded",
            Self::NumberFormat(_) => "number_format_exception",
            Self::IllegalArgument | Self::IllegalArgumentMessage(_) => "illegal_argument_exception",
            Self::StreamLimitExceeded { .. } => "circuit_breaking_exception",
            Self::UnsupportedOperation => "unsupported_operation_exception",
            Self::GenericException(_) => "exception",
            _ => "illegal_state_exception",
        }
    }

    /// The exception type and message a JVM-hosted script would report for this error.
    #[must_use]
    pub fn java_cause(&self) -> (&'static str, String) {
        match self {
            Self::FuelExhausted => (
                "painless_error",
                "The maximum number of statements that can be executed in a loop has been reached."
                    .to_owned(),
            ),
            Self::CallDepthExceeded => ("stack_overflow_error", String::new()),
            Self::DivisionByZero => ("arithmetic_exception", "/ by zero".to_owned()),
            Self::UnsupportedOperation => ("unsupported_operation_exception", String::new()),
            other => (other.cause_type(), other.to_string()),
        }
    }

    /// Class and message of the exception that a `catch` of a script gets.
    #[must_use]
    pub fn caught(&self) -> (&'static str, String) {
        match self {
            Self::DivisionByZero | Self::UnsupportedOperation => self.java_cause(),
            Self::Java { kind, message } => (*kind, message.clone()),
            other => (other.cause_type(), other.detail_message()),
        }
    }

    /// The error an uncaught `throw new <kind>(message)` leaves the script with; `None` for a
    /// class the allowlist does not know.
    #[must_use]
    pub fn from_thrown(kind: &str, message: String) -> Option<Self> {
        Some(match kind {
            "IllegalArgumentException" => Self::IllegalArgumentMessage(message),
            "IllegalStateException" => Self::IllegalStateMessage(message),
            "Exception" => Self::GenericException(message),
            _ => Self::Java {
                kind: java_kind(kind)?,
                message,
            },
        })
    }

    /// Builds an OpenSearch-compatible `script_exception` envelope (HTTP 400).
    #[must_use]
    pub fn to_envelope(&self) -> OpenSearchErrorEnvelope {
        if let Self::Compile(err) = self {
            return err.to_envelope();
        }
        let root = RootCause::new(self.error_type(), self.reason());
        let outer_cause = CausedBy::new("script_exception", self.detail_message())
            .with_cause(CausedBy::new(self.cause_type(), self.reason()));
        OpenSearchErrorEnvelope {
            error: OpenSearchErrorBody::from_root_cause(root, Some(Box::new(outer_cause))),
            status: 400,
        }
    }
}

impl fmt::Display for ScriptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MemoryLimitExceeded {
                requested,
                limit,
                used,
            } => write!(
                f,
                "script arena memory limit exceeded: requested {requested} bytes (used {used} of {limit} bytes)"
            ),
            Self::Compile(err) => write!(f, "{err}"),
            Self::NumberFormat(message)
            | Self::IllegalArgumentMessage(message)
            | Self::IllegalStateMessage(message)
            | Self::GenericException(message)
            | Self::Java { message, .. } => f.write_str(message),
            Self::StreamLimitExceeded { kind, limit } => {
                write!(f, "bounded stream exceeded its {kind} budget of {limit}")
            }
            other => write!(f, "{}", other.reason()),
        }
    }
}

impl Error for ScriptError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Compile(err) => Some(err),
            _ => None,
        }
    }
}

impl From<CompileError> for ScriptError {
    fn from(value: CompileError) -> Self {
        Self::Compile(value)
    }
}

/// Exception classes that a script can throw, with their type in a response.
const JAVA_KINDS: &[(&str, &str)] = &[
    ("ArithmeticException", "arithmetic_exception"),
    (
        "ArrayIndexOutOfBoundsException",
        "array_index_out_of_bounds_exception",
    ),
    ("ArrayStoreException", "array_store_exception"),
    ("ClassCastException", "class_cast_exception"),
    ("ClassNotFoundException", "class_not_found_exception"),
    (
        "CloneNotSupportedException",
        "clone_not_supported_exception",
    ),
    ("IllegalAccessException", "illegal_access_exception"),
    (
        "IllegalMonitorStateException",
        "illegal_monitor_state_exception",
    ),
    (
        "IllegalThreadStateException",
        "illegal_thread_state_exception",
    ),
    ("IndexOutOfBoundsException", "index_out_of_bounds_exception"),
    ("InstantiationException", "instantiation_exception"),
    ("InterruptedException", "interrupted_exception"),
    (
        "NegativeArraySizeException",
        "negative_array_size_exception",
    ),
    ("NoSuchFieldException", "no_such_field_exception"),
    ("NoSuchMethodException", "no_such_method_exception"),
    ("NullPointerException", "null_pointer_exception"),
    ("NumberFormatException", "number_format_exception"),
    (
        "ReflectiveOperationException",
        "reflective_operation_exception",
    ),
    ("RuntimeException", "runtime_exception"),
    ("SecurityException", "security_exception"),
    (
        "StringIndexOutOfBoundsException",
        "string_index_out_of_bounds_exception",
    ),
    (
        "UnsupportedOperationException",
        "unsupported_operation_exception",
    ),
    (
        "ConcurrentModificationException",
        "concurrent_modification_exception",
    ),
    ("EmptyStackException", "empty_stack_exception"),
    ("InputMismatchException", "input_mismatch_exception"),
    ("NoSuchElementException", "no_such_element_exception"),
    ("DateTimeException", "date_time_exception"),
    ("DateTimeParseException", "date_time_parse_exception"),
    ("ParseException", "parse_exception"),
    (
        "UnsupportedTemporalTypeException",
        "unsupported_temporal_type_exception",
    ),
];

/// Whether an exception of `kind` is one of `class` or of a class below it.
#[must_use]
pub fn is_exception(kind: &str, class: &str) -> bool {
    let own = java_class(kind);
    match class {
        "Object" | "Exception" => true,
        "RuntimeException" => !matches!(own.as_str(), "Exception" | "ParseException"),
        _ => own == class || crate::allowlist::ext::is_subclass(&own, class),
    }
}

/// Type in a response of an exception class.
#[must_use]
pub fn java_kind(class: &str) -> Option<&'static str> {
    JAVA_KINDS
        .iter()
        .find(|(name, _)| *name == class)
        .map(|(_, kind)| *kind)
}

/// Exception class of a type in a response; a class name stays what it is.
#[must_use]
pub fn java_class(kind: &str) -> String {
    if !kind.contains('_') && kind != "exception" {
        return kind.to_owned();
    }
    kind.split('_')
        .map(|part| part[..1].to_uppercase() + &part[1..])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_errors_map_to_script_exception_envelopes() {
        let err = ScriptError::MemoryLimitExceeded {
            requested: 128,
            limit: 1024,
            used: 1000,
        };
        assert_eq!(err.error_type(), "script_exception");
        assert_ne!(err.error_code(), 0);
        assert!(err.to_string().contains("memory limit exceeded"));

        let envelope = err.to_envelope();
        assert_eq!(envelope.status, 400);
        assert_eq!(envelope.error.error_type, "script_exception");
        let json = envelope.to_json_string().expect("serialize envelope");
        assert!(json.contains("\"type\":\"script_exception\""));
        assert!(json.contains("circuit_breaking_exception"));
    }

    #[test]
    fn compile_errors_forward_to_standard_compile_envelope() {
        let compile = CompileError::new(3, 7, 42, "unexpected token", "!~");
        let err = ScriptError::from(compile);
        assert_eq!(err.error_code(), ERR_COMPILE_ERROR);
        assert!(err.source().is_some());
        let envelope = err.to_envelope();
        assert_eq!(envelope.status, 400);
        assert_eq!(envelope.error.error_type, "script_exception");
        assert_eq!(envelope.error.line, Some(3));
        assert_eq!(envelope.error.col, Some(7));
    }

    #[test]
    fn all_variants_have_distinct_nonzero_codes() {
        let variants = [
            ScriptError::MemoryLimitExceeded {
                requested: 1,
                limit: 1,
                used: 0,
            },
            ScriptError::FuelExhausted,
            ScriptError::Cancelled,
            ScriptError::CallDepthExceeded,
            ScriptError::NullPointer,
            ScriptError::DivisionByZero,
            ScriptError::IndexOutOfBounds,
            ScriptError::TypeError,
            ScriptError::IllegalArgument,
            ScriptError::IllegalState,
            ScriptError::StringTooLong,
            ScriptError::UserThrown,
            ScriptError::from(CompileError::new(1, 1, 0, "bad", "x")),
            ScriptError::RegexLimitExceeded,
            ScriptError::NumberFormat("bad".to_owned()),
            ScriptError::IllegalArgumentMessage("bad".to_owned()),
            ScriptError::IllegalStateMessage("bad".to_owned()),
            ScriptError::StreamLimitExceeded {
                kind: "steps",
                limit: 1,
            },
            ScriptError::UnsupportedOperation,
        ];
        let mut codes: Vec<i32> = variants.iter().map(ScriptError::error_code).collect();
        assert!(codes.iter().all(|code| *code != 0));
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes.len(), variants.len());
    }

    #[test]
    fn java_causes_name_the_jvm_exception() {
        assert_eq!(
            ScriptError::DivisionByZero.java_cause(),
            ("arithmetic_exception", "/ by zero".to_owned())
        );
        assert_eq!(
            ScriptError::CallDepthExceeded.java_cause().0,
            "stack_overflow_error"
        );
        assert_eq!(ScriptError::FuelExhausted.java_cause().0, "painless_error");
    }

    #[test]
    fn thrown_classes_map_to_their_java_cause() {
        for (kind, expected) in [
            ("IllegalArgumentException", "illegal_argument_exception"),
            ("IllegalStateException", "illegal_state_exception"),
            ("Exception", "exception"),
        ] {
            let err = ScriptError::from_thrown(kind, "m".to_owned()).expect(kind);
            assert_eq!(err.java_cause(), (expected, "m".to_owned()));
        }
        assert!(ScriptError::from_thrown("Other", String::new()).is_none());
    }
}
