//! Compile-time OpenSearch 3.10.1 Painless security allowlist.
//!
//! Every class, constructor, field, and method that a script can reference is
//! enumerated here. The type checker resolves dispatch by
//! `(receiver_type, method_name, argument_count)` exactly like Painless's
//! arity-only dispatch model; unlisted or dangerous APIs can never reach
//! runtime execution.

use std::fmt;

pub mod ext;

use crate::context::ScriptContext;
use crate::ir::{PainlessType, ResolvedConstructor, ResolvedField, ResolvedMethod};

/// Compact static type descriptor used inside the allowlist tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TypeDesc {
    /// `int`
    Int,
    /// `long`
    Long,
    /// `float`
    Float,
    /// `double`
    Double,
    /// `boolean`
    Boolean,
    /// `char`
    Char,
    /// `byte`
    Byte,
    /// `short`
    Short,
    /// `void`
    Void,
    /// Dynamic `def` / any value.
    Def,
    /// `null`.
    Null,
    /// `java.lang.String`.
    String,
    /// Java array.
    Array,
    /// Lambda / method reference.
    Function,
    /// Named allowlisted reference type.
    Object(&'static str),
}

impl TypeDesc {
    /// Converts this descriptor into a runtime checking [`PainlessType`].
    #[must_use]
    pub fn to_type(self) -> PainlessType {
        match self {
            Self::Int => PainlessType::Int,
            Self::Long => PainlessType::Long,
            Self::Float => PainlessType::Float,
            Self::Double => PainlessType::Double,
            Self::Boolean => PainlessType::Boolean,
            Self::Char => PainlessType::Char,
            Self::Byte => PainlessType::Byte,
            Self::Short => PainlessType::Short,
            Self::Void => PainlessType::Void,
            Self::Def => PainlessType::Def,
            Self::Null => PainlessType::Null,
            Self::String => PainlessType::String,
            Self::Array => PainlessType::Array,
            Self::Function => PainlessType::Function,
            Self::Object("String") => PainlessType::String,
            Self::Object(name) => PainlessType::Object(name.to_owned()),
        }
    }
}

/// Allowlisted constructor signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstructorSig {
    /// Parameter count.
    pub arity: usize,
    /// Expected parameter types.
    pub params: &'static [TypeDesc],
}

/// Allowlisted field signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldSig {
    /// Field name.
    pub name: &'static str,
    /// Field type.
    pub field_type: TypeDesc,
    /// Whether the field is static.
    pub is_static: bool,
    /// Whether scripts may assign to the field.
    pub writable: bool,
}

/// Allowlisted method signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MethodSig {
    /// Method name.
    pub name: &'static str,
    /// Parameter count used for arity-only dispatch.
    pub arity: usize,
    /// Return type.
    pub return_type: TypeDesc,
    /// Expected parameter types used only as deterministic tie-breakers for
    /// same-arity overloads and static argument validation.
    pub params: &'static [TypeDesc],
    /// Whether the method is static.
    pub is_static: bool,
}

/// Allowlisted class specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassSpec {
    /// Canonical simple class name.
    pub name: &'static str,
    /// Allowed constructors.
    pub constructors: &'static [ConstructorSig],
    /// Allowed fields.
    pub fields: &'static [FieldSig],
    /// Allowed methods.
    pub methods: &'static [MethodSig],
}

const fn m(
    name: &'static str,
    arity: usize,
    return_type: TypeDesc,
    params: &'static [TypeDesc],
    is_static: bool,
) -> MethodSig {
    MethodSig {
        name,
        arity,
        return_type,
        params,
        is_static,
    }
}

const fn im(
    name: &'static str,
    arity: usize,
    return_type: TypeDesc,
    params: &'static [TypeDesc],
) -> MethodSig {
    m(name, arity, return_type, params, false)
}

const fn sm(
    name: &'static str,
    arity: usize,
    return_type: TypeDesc,
    params: &'static [TypeDesc],
) -> MethodSig {
    m(name, arity, return_type, params, true)
}

const fn ctor(arity: usize, params: &'static [TypeDesc]) -> ConstructorSig {
    ConstructorSig { arity, params }
}

const fn field(
    name: &'static str,
    field_type: TypeDesc,
    is_static: bool,
    writable: bool,
) -> FieldSig {
    FieldSig {
        name,
        field_type,
        is_static,
        writable,
    }
}

/// Error returned by allowlist resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AllowlistError {
    /// The class is not in the allowlist.
    ClassNotAllowed(String),
    /// The constructor arity is not allowlisted.
    ConstructorNotAllowed { class: String, arity: usize },
    /// Constructor arguments do not match the allowlisted signature.
    ConstructorArguments { class: String, arity: usize },
    /// The field is not allowlisted on the receiver.
    FieldNotAllowed { receiver: String, field: String },
    /// The field exists but is read-only.
    FieldNotWritable { receiver: String, field: String },
    /// No method with this name and arity is allowlisted.
    MethodNotAllowed {
        receiver: String,
        method: String,
        arity: usize,
    },
    /// A method with the arity exists but the arguments are incompatible.
    MethodArguments {
        receiver: String,
        method: String,
        arity: usize,
    },
}

impl fmt::Display for AllowlistError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ClassNotAllowed(class) => write!(
                f,
                "class '{class}' is not allowed by the OpenSearch 3.10.1 Painless allowlist"
            ),
            Self::ConstructorNotAllowed { class, arity } => write!(
                f,
                "constructor '{class}' with {arity} argument(s) is not allowed by the Painless allowlist"
            ),
            Self::ConstructorArguments { class, arity } => write!(
                f,
                "arguments are not compatible with the allowlisted '{class}' constructor arity {arity}"
            ),
            Self::FieldNotAllowed { receiver, field } => write!(
                f,
                "field '{field}' is not allowed on '{receiver}' by the Painless allowlist"
            ),
            Self::FieldNotWritable { receiver, field } => {
                write!(f, "field '{field}' on '{receiver}' is read-only")
            }
            Self::MethodNotAllowed {
                receiver,
                method,
                arity,
            } => write!(
                f,
                "method '{method}' with {arity} argument(s) is not allowed on '{receiver}' by the OpenSearch 3.10.1 Painless allowlist"
            ),
            Self::MethodArguments {
                receiver,
                method,
                arity,
            } => write!(
                f,
                "arguments are not compatible with allowlisted '{receiver}.{method}' arity {arity}"
            ),
        }
    }
}

impl std::error::Error for AllowlistError {}

// ---------------------------------------------------------------------------
// Method tables
// ---------------------------------------------------------------------------

const OBJECT_METHODS: &[MethodSig] = &[
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const STRING_METHODS: &[MethodSig] = &[
    im("length", 0, TypeDesc::Int, &[]),
    im("isEmpty", 0, TypeDesc::Boolean, &[]),
    im("isBlank", 0, TypeDesc::Boolean, &[]),
    im("charAt", 1, TypeDesc::Char, &[TypeDesc::Int]),
    im("codePointAt", 1, TypeDesc::Int, &[TypeDesc::Int]),
    im("substring", 1, TypeDesc::String, &[TypeDesc::Int]),
    im(
        "substring",
        2,
        TypeDesc::String,
        &[TypeDesc::Int, TypeDesc::Int],
    ),
    im("indexOf", 1, TypeDesc::Int, &[TypeDesc::String]),
    im("indexOf", 1, TypeDesc::Int, &[TypeDesc::Int]),
    im(
        "indexOf",
        2,
        TypeDesc::Int,
        &[TypeDesc::String, TypeDesc::Int],
    ),
    im("lastIndexOf", 1, TypeDesc::Int, &[TypeDesc::String]),
    im(
        "lastIndexOf",
        2,
        TypeDesc::Int,
        &[TypeDesc::String, TypeDesc::Int],
    ),
    im("contains", 1, TypeDesc::Boolean, &[TypeDesc::String]),
    im("startsWith", 1, TypeDesc::Boolean, &[TypeDesc::String]),
    im(
        "startsWith",
        2,
        TypeDesc::Boolean,
        &[TypeDesc::String, TypeDesc::Int],
    ),
    im("endsWith", 1, TypeDesc::Boolean, &[TypeDesc::String]),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im(
        "equalsIgnoreCase",
        1,
        TypeDesc::Boolean,
        &[TypeDesc::String],
    ),
    im("compareTo", 1, TypeDesc::Int, &[TypeDesc::String]),
    im("compareToIgnoreCase", 1, TypeDesc::Int, &[TypeDesc::String]),
    im("toLowerCase", 0, TypeDesc::String, &[]),
    im("toUpperCase", 0, TypeDesc::String, &[]),
    im("trim", 0, TypeDesc::String, &[]),
    im("sha1", 0, TypeDesc::String, &[]),
    im("sha256", 0, TypeDesc::String, &[]),
    im("strip", 0, TypeDesc::String, &[]),
    im("repeat", 1, TypeDesc::String, &[TypeDesc::Int]),
    im(
        "replace",
        2,
        TypeDesc::String,
        &[TypeDesc::String, TypeDesc::String],
    ),
    im(
        "replaceAll",
        2,
        TypeDesc::String,
        &[TypeDesc::String, TypeDesc::String],
    ),
    im(
        "replaceFirst",
        2,
        TypeDesc::String,
        &[TypeDesc::String, TypeDesc::String],
    ),
    im("split", 1, TypeDesc::Array, &[TypeDesc::String]),
    im(
        "split",
        2,
        TypeDesc::Array,
        &[TypeDesc::String, TypeDesc::Int],
    ),
    im("concat", 1, TypeDesc::String, &[TypeDesc::String]),
    im("matches", 1, TypeDesc::Boolean, &[TypeDesc::String]),
    im("getBytes", 0, TypeDesc::Array, &[]),
    im("toCharArray", 0, TypeDesc::Array, &[]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
    im("intern", 0, TypeDesc::String, &[]),
    sm("valueOf", 1, TypeDesc::String, &[TypeDesc::Def]),
    sm(
        "format",
        2,
        TypeDesc::String,
        &[TypeDesc::String, TypeDesc::Def],
    ),
    sm(
        "join",
        2,
        TypeDesc::String,
        &[TypeDesc::String, TypeDesc::Def],
    ),
];

const SYSTEM_METHODS: &[MethodSig] = &[
    sm("currentTimeMillis", 0, TypeDesc::Long, &[]),
    sm("nanoTime", 0, TypeDesc::Long, &[]),
];

const MATH_METHODS: &[MethodSig] = &[
    sm("abs", 1, TypeDesc::Int, &[TypeDesc::Int]),
    sm("abs", 1, TypeDesc::Long, &[TypeDesc::Long]),
    sm("abs", 1, TypeDesc::Float, &[TypeDesc::Float]),
    sm("abs", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm("max", 2, TypeDesc::Int, &[TypeDesc::Int, TypeDesc::Int]),
    sm("max", 2, TypeDesc::Long, &[TypeDesc::Long, TypeDesc::Long]),
    sm(
        "max",
        2,
        TypeDesc::Float,
        &[TypeDesc::Float, TypeDesc::Float],
    ),
    sm(
        "max",
        2,
        TypeDesc::Double,
        &[TypeDesc::Double, TypeDesc::Double],
    ),
    sm("min", 2, TypeDesc::Int, &[TypeDesc::Int, TypeDesc::Int]),
    sm("min", 2, TypeDesc::Long, &[TypeDesc::Long, TypeDesc::Long]),
    sm(
        "min",
        2,
        TypeDesc::Float,
        &[TypeDesc::Float, TypeDesc::Float],
    ),
    sm(
        "min",
        2,
        TypeDesc::Double,
        &[TypeDesc::Double, TypeDesc::Double],
    ),
    sm("sqrt", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm("cbrt", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm(
        "pow",
        2,
        TypeDesc::Double,
        &[TypeDesc::Double, TypeDesc::Double],
    ),
    sm("exp", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm("log", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm("log10", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm("log1p", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm("floor", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm("ceil", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm("rint", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm("round", 1, TypeDesc::Long, &[TypeDesc::Double]),
    sm("round", 1, TypeDesc::Int, &[TypeDesc::Float]),
    sm("random", 0, TypeDesc::Double, &[]),
    sm("sin", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm("cos", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm("tan", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm("asin", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm("acos", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm("atan", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm(
        "atan2",
        2,
        TypeDesc::Double,
        &[TypeDesc::Double, TypeDesc::Double],
    ),
    sm("sinh", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm("cosh", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm("tanh", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm(
        "hypot",
        2,
        TypeDesc::Double,
        &[TypeDesc::Double, TypeDesc::Double],
    ),
    sm("toRadians", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm("toDegrees", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm(
        "floorDiv",
        2,
        TypeDesc::Int,
        &[TypeDesc::Int, TypeDesc::Int],
    ),
    sm(
        "floorMod",
        2,
        TypeDesc::Int,
        &[TypeDesc::Int, TypeDesc::Int],
    ),
    sm("signum", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm(
        "copySign",
        2,
        TypeDesc::Double,
        &[TypeDesc::Double, TypeDesc::Double],
    ),
    sm("ulp", 1, TypeDesc::Double, &[TypeDesc::Double]),
    sm(
        "addExact",
        2,
        TypeDesc::Int,
        &[TypeDesc::Int, TypeDesc::Int],
    ),
    sm(
        "subtractExact",
        2,
        TypeDesc::Int,
        &[TypeDesc::Int, TypeDesc::Int],
    ),
    sm(
        "multiplyExact",
        2,
        TypeDesc::Int,
        &[TypeDesc::Int, TypeDesc::Int],
    ),
    sm("toIntExact", 1, TypeDesc::Int, &[TypeDesc::Long]),
];

const COLLECTION_METHODS: &[MethodSig] = &[
    im("size", 0, TypeDesc::Int, &[]),
    im("isEmpty", 0, TypeDesc::Boolean, &[]),
    im("contains", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("iterator", 0, TypeDesc::Object("Iterator"), &[]),
    im("stream", 0, TypeDesc::Object("Stream"), &[]),
    im("parallelStream", 0, TypeDesc::Object("Stream"), &[]),
    im("add", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("remove", 1, TypeDesc::Def, &[TypeDesc::Int]),
    im("remove", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("addAll", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("removeAll", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("retainAll", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("containsAll", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("clear", 0, TypeDesc::Void, &[]),
    im("toArray", 0, TypeDesc::Array, &[]),
    im("toArray", 1, TypeDesc::Array, &[TypeDesc::Array]),
    im("removeIf", 1, TypeDesc::Boolean, &[TypeDesc::Function]),
    im("forEach", 1, TypeDesc::Void, &[TypeDesc::Function]),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const LIST_METHODS: &[MethodSig] = &[
    im("size", 0, TypeDesc::Int, &[]),
    im("isEmpty", 0, TypeDesc::Boolean, &[]),
    im("contains", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("get", 1, TypeDesc::Def, &[TypeDesc::Int]),
    im("set", 2, TypeDesc::Def, &[TypeDesc::Int, TypeDesc::Def]),
    im("add", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("add", 2, TypeDesc::Void, &[TypeDesc::Int, TypeDesc::Def]),
    im("remove", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("remove", 1, TypeDesc::Def, &[TypeDesc::Int]),
    im(
        "remove",
        2,
        TypeDesc::Boolean,
        &[TypeDesc::Int, TypeDesc::Def],
    ),
    im("indexOf", 1, TypeDesc::Int, &[TypeDesc::Def]),
    im("lastIndexOf", 1, TypeDesc::Int, &[TypeDesc::Def]),
    im(
        "subList",
        2,
        TypeDesc::Object("List"),
        &[TypeDesc::Int, TypeDesc::Int],
    ),
    im("addAll", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im(
        "addAll",
        2,
        TypeDesc::Boolean,
        &[TypeDesc::Int, TypeDesc::Def],
    ),
    im("removeAll", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("retainAll", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("containsAll", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("clear", 0, TypeDesc::Void, &[]),
    im("toArray", 0, TypeDesc::Array, &[]),
    im("toArray", 1, TypeDesc::Array, &[TypeDesc::Array]),
    im("sort", 0, TypeDesc::Void, &[]),
    im("sort", 1, TypeDesc::Void, &[TypeDesc::Def]),
    im("replaceAll", 1, TypeDesc::Void, &[TypeDesc::Function]),
    im("removeIf", 1, TypeDesc::Boolean, &[TypeDesc::Function]),
    im("forEach", 1, TypeDesc::Void, &[TypeDesc::Function]),
    im("iterator", 0, TypeDesc::Object("Iterator"), &[]),
    im("stream", 0, TypeDesc::Object("Stream"), &[]),
    im("parallelStream", 0, TypeDesc::Object("Stream"), &[]),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const SET_METHODS: &[MethodSig] = &[
    im("size", 0, TypeDesc::Int, &[]),
    im("isEmpty", 0, TypeDesc::Boolean, &[]),
    im("contains", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("add", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("remove", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("addAll", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("removeAll", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("retainAll", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("containsAll", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("clear", 0, TypeDesc::Void, &[]),
    im("toArray", 0, TypeDesc::Array, &[]),
    im("toArray", 1, TypeDesc::Array, &[TypeDesc::Array]),
    im("removeIf", 1, TypeDesc::Boolean, &[TypeDesc::Function]),
    im("forEach", 1, TypeDesc::Void, &[TypeDesc::Function]),
    im("iterator", 0, TypeDesc::Object("Iterator"), &[]),
    im("stream", 0, TypeDesc::Object("Stream"), &[]),
    im("parallelStream", 0, TypeDesc::Object("Stream"), &[]),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const MAP_METHODS: &[MethodSig] = &[
    im("size", 0, TypeDesc::Int, &[]),
    im("isEmpty", 0, TypeDesc::Boolean, &[]),
    im("containsKey", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("containsValue", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("get", 1, TypeDesc::Def, &[TypeDesc::Def]),
    im(
        "getOrDefault",
        2,
        TypeDesc::Def,
        &[TypeDesc::Def, TypeDesc::Def],
    ),
    im("put", 2, TypeDesc::Def, &[TypeDesc::Def, TypeDesc::Def]),
    im(
        "putIfAbsent",
        2,
        TypeDesc::Def,
        &[TypeDesc::Def, TypeDesc::Def],
    ),
    im("putAll", 1, TypeDesc::Void, &[TypeDesc::Def]),
    im("remove", 1, TypeDesc::Def, &[TypeDesc::Def]),
    im(
        "remove",
        2,
        TypeDesc::Boolean,
        &[TypeDesc::Def, TypeDesc::Def],
    ),
    im("clear", 0, TypeDesc::Void, &[]),
    im("keySet", 0, TypeDesc::Object("Set"), &[]),
    im("values", 0, TypeDesc::Object("Collection"), &[]),
    im("entrySet", 0, TypeDesc::Object("Set"), &[]),
    im("forEach", 1, TypeDesc::Void, &[TypeDesc::Function]),
    im(
        "computeIfAbsent",
        2,
        TypeDesc::Def,
        &[TypeDesc::Def, TypeDesc::Function],
    ),
    im(
        "computeIfPresent",
        2,
        TypeDesc::Def,
        &[TypeDesc::Def, TypeDesc::Function],
    ),
    im(
        "compute",
        2,
        TypeDesc::Def,
        &[TypeDesc::Def, TypeDesc::Function],
    ),
    im(
        "merge",
        3,
        TypeDesc::Def,
        &[TypeDesc::Def, TypeDesc::Def, TypeDesc::Function],
    ),
    im("replace", 2, TypeDesc::Def, &[TypeDesc::Def, TypeDesc::Def]),
    im("replaceAll", 1, TypeDesc::Void, &[TypeDesc::Function]),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const STREAM_METHODS: &[MethodSig] = &[
    im(
        "filter",
        1,
        TypeDesc::Object("Stream"),
        &[TypeDesc::Function],
    ),
    im("map", 1, TypeDesc::Object("Stream"), &[TypeDesc::Function]),
    im(
        "flatMap",
        1,
        TypeDesc::Object("Stream"),
        &[TypeDesc::Function],
    ),
    im(
        "mapToInt",
        1,
        TypeDesc::Object("IntStream"),
        &[TypeDesc::Function],
    ),
    im(
        "mapToLong",
        1,
        TypeDesc::Object("LongStream"),
        &[TypeDesc::Function],
    ),
    im(
        "mapToDouble",
        1,
        TypeDesc::Object("DoubleStream"),
        &[TypeDesc::Function],
    ),
    im(
        "mapToObj",
        1,
        TypeDesc::Object("Stream"),
        &[TypeDesc::Function],
    ),
    im("sum", 0, TypeDesc::Def, &[]),
    im("toList", 0, TypeDesc::Object("List"), &[]),
    im("distinct", 0, TypeDesc::Object("Stream"), &[]),
    im("sorted", 0, TypeDesc::Object("Stream"), &[]),
    im("sorted", 1, TypeDesc::Object("Stream"), &[TypeDesc::Def]),
    im("peek", 1, TypeDesc::Object("Stream"), &[TypeDesc::Function]),
    im("limit", 1, TypeDesc::Object("Stream"), &[TypeDesc::Long]),
    im("skip", 1, TypeDesc::Object("Stream"), &[TypeDesc::Long]),
    im("forEach", 1, TypeDesc::Void, &[TypeDesc::Function]),
    im("forEachOrdered", 1, TypeDesc::Void, &[TypeDesc::Function]),
    im("toArray", 0, TypeDesc::Array, &[]),
    im("reduce", 1, TypeDesc::Def, &[TypeDesc::Function]),
    im(
        "reduce",
        2,
        TypeDesc::Def,
        &[TypeDesc::Def, TypeDesc::Function],
    ),
    im(
        "reduce",
        3,
        TypeDesc::Def,
        &[TypeDesc::Def, TypeDesc::Function, TypeDesc::Function],
    ),
    im("collect", 1, TypeDesc::Def, &[TypeDesc::Def]),
    im(
        "collect",
        3,
        TypeDesc::Def,
        &[TypeDesc::Function, TypeDesc::Function, TypeDesc::Function],
    ),
    im("count", 0, TypeDesc::Long, &[]),
    im("anyMatch", 1, TypeDesc::Boolean, &[TypeDesc::Function]),
    im("allMatch", 1, TypeDesc::Boolean, &[TypeDesc::Function]),
    im("noneMatch", 1, TypeDesc::Boolean, &[TypeDesc::Function]),
    im("findFirst", 0, TypeDesc::Def, &[]),
    im("findAny", 0, TypeDesc::Def, &[]),
    im("iterator", 0, TypeDesc::Object("Iterator"), &[]),
];

const ITERATOR_METHODS: &[MethodSig] = &[
    im("hasNext", 0, TypeDesc::Boolean, &[]),
    im("next", 0, TypeDesc::Def, &[]),
    im("remove", 0, TypeDesc::Void, &[]),
];

const COMPARATOR_METHODS: &[MethodSig] = &[
    sm("naturalOrder", 0, TypeDesc::Def, &[]),
    sm("reverseOrder", 0, TypeDesc::Def, &[]),
    sm("comparing", 1, TypeDesc::Def, &[TypeDesc::Function]),
    sm("comparingInt", 1, TypeDesc::Def, &[TypeDesc::Function]),
    sm("comparingLong", 1, TypeDesc::Def, &[TypeDesc::Function]),
    sm("comparingDouble", 1, TypeDesc::Def, &[TypeDesc::Function]),
    im("reversed", 0, TypeDesc::Def, &[]),
    im("thenComparing", 1, TypeDesc::Def, &[TypeDesc::Def]),
    im("thenComparingInt", 1, TypeDesc::Def, &[TypeDesc::Function]),
    im("thenComparingLong", 1, TypeDesc::Def, &[TypeDesc::Function]),
    im(
        "thenComparingDouble",
        1,
        TypeDesc::Def,
        &[TypeDesc::Function],
    ),
    im("compare", 2, TypeDesc::Int, &[TypeDesc::Def, TypeDesc::Def]),
];

const COLLECTORS_METHODS: &[MethodSig] = &[
    sm("toList", 0, TypeDesc::Def, &[]),
    sm("toSet", 0, TypeDesc::Def, &[]),
    sm("counting", 0, TypeDesc::Def, &[]),
    sm("joining", 0, TypeDesc::Def, &[]),
    sm("joining", 1, TypeDesc::Def, &[TypeDesc::Def]),
    sm(
        "joining",
        3,
        TypeDesc::Def,
        &[TypeDesc::Def, TypeDesc::Def, TypeDesc::Def],
    ),
    sm("summingInt", 1, TypeDesc::Def, &[TypeDesc::Function]),
    sm("summingLong", 1, TypeDesc::Def, &[TypeDesc::Function]),
    sm("summingDouble", 1, TypeDesc::Def, &[TypeDesc::Function]),
    sm("groupingBy", 1, TypeDesc::Def, &[TypeDesc::Function]),
    sm(
        "groupingBy",
        2,
        TypeDesc::Def,
        &[TypeDesc::Function, TypeDesc::Def],
    ),
];

const FUNCTION_METHODS: &[MethodSig] = &[
    im("apply", 1, TypeDesc::Def, &[TypeDesc::Def]),
    im("apply", 2, TypeDesc::Def, &[TypeDesc::Def, TypeDesc::Def]),
    im("applyAsInt", 1, TypeDesc::Int, &[TypeDesc::Def]),
    im("applyAsLong", 1, TypeDesc::Long, &[TypeDesc::Def]),
    im("applyAsDouble", 1, TypeDesc::Double, &[TypeDesc::Def]),
    im("test", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("accept", 1, TypeDesc::Void, &[TypeDesc::Def]),
    im("accept", 2, TypeDesc::Void, &[TypeDesc::Def, TypeDesc::Def]),
    im("get", 0, TypeDesc::Def, &[]),
    im("getAsInt", 0, TypeDesc::Int, &[]),
    im("getAsLong", 0, TypeDesc::Long, &[]),
    im("getAsDouble", 0, TypeDesc::Double, &[]),
    im("getAsBoolean", 0, TypeDesc::Boolean, &[]),
    im("compare", 2, TypeDesc::Int, &[TypeDesc::Def, TypeDesc::Def]),
    im("call", 0, TypeDesc::Def, &[]),
    im("call", 1, TypeDesc::Def, &[TypeDesc::Def]),
];

const OPTIONAL_METHODS: &[MethodSig] = &[
    im("isPresent", 0, TypeDesc::Boolean, &[]),
    im("isEmpty", 0, TypeDesc::Boolean, &[]),
    im("get", 0, TypeDesc::Def, &[]),
    im("orElse", 1, TypeDesc::Def, &[TypeDesc::Def]),
    im("orElseGet", 1, TypeDesc::Def, &[TypeDesc::Function]),
    im("ifPresent", 1, TypeDesc::Void, &[TypeDesc::Function]),
    im("map", 1, TypeDesc::Def, &[TypeDesc::Function]),
    im("filter", 1, TypeDesc::Def, &[TypeDesc::Function]),
];

const PATTERN_METHODS: &[MethodSig] = &[
    sm(
        "compile",
        1,
        TypeDesc::Object("Pattern"),
        &[TypeDesc::String],
    ),
    sm(
        "compile",
        2,
        TypeDesc::Object("Pattern"),
        &[TypeDesc::String, TypeDesc::Int],
    ),
    sm(
        "matches",
        2,
        TypeDesc::Boolean,
        &[TypeDesc::String, TypeDesc::String],
    ),
    sm("quote", 1, TypeDesc::String, &[TypeDesc::String]),
    im(
        "matcher",
        1,
        TypeDesc::Object("Matcher"),
        &[TypeDesc::String],
    ),
    im("split", 1, TypeDesc::Array, &[TypeDesc::String]),
    im(
        "split",
        2,
        TypeDesc::Array,
        &[TypeDesc::String, TypeDesc::Int],
    ),
    im("pattern", 0, TypeDesc::String, &[]),
    im("flags", 0, TypeDesc::Int, &[]),
    im("asPredicate", 0, TypeDesc::Function, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const MATCHER_METHODS: &[MethodSig] = &[
    im("find", 0, TypeDesc::Boolean, &[]),
    im("find", 1, TypeDesc::Boolean, &[TypeDesc::Int]),
    im("matches", 0, TypeDesc::Boolean, &[]),
    im("lookingAt", 0, TypeDesc::Boolean, &[]),
    im("group", 0, TypeDesc::String, &[]),
    im("group", 1, TypeDesc::String, &[TypeDesc::Int]),
    im("group", 1, TypeDesc::String, &[TypeDesc::String]),
    im("namedGroup", 1, TypeDesc::String, &[TypeDesc::String]),
    im("start", 0, TypeDesc::Int, &[]),
    im("start", 1, TypeDesc::Int, &[TypeDesc::Int]),
    im("start", 1, TypeDesc::Int, &[TypeDesc::String]),
    im("end", 0, TypeDesc::Int, &[]),
    im("end", 1, TypeDesc::Int, &[TypeDesc::Int]),
    im("end", 1, TypeDesc::Int, &[TypeDesc::String]),
    im("groupCount", 0, TypeDesc::Int, &[]),
    im("reset", 0, TypeDesc::Object("Matcher"), &[]),
    im("reset", 1, TypeDesc::Object("Matcher"), &[TypeDesc::String]),
    im("replaceAll", 1, TypeDesc::String, &[TypeDesc::String]),
    im("replaceFirst", 1, TypeDesc::String, &[TypeDesc::String]),
    im("hitEnd", 0, TypeDesc::Boolean, &[]),
    im("requireEnd", 0, TypeDesc::Boolean, &[]),
    im("regionStart", 0, TypeDesc::Int, &[]),
    im("regionEnd", 0, TypeDesc::Int, &[]),
    im(
        "usePattern",
        1,
        TypeDesc::Object("Matcher"),
        &[TypeDesc::Object("Pattern")],
    ),
    im("pattern", 0, TypeDesc::Object("Pattern"), &[]),
    im(
        "appendReplacement",
        2,
        TypeDesc::Object("Matcher"),
        &[TypeDesc::Object("StringBuilder"), TypeDesc::String],
    ),
    im(
        "appendTail",
        1,
        TypeDesc::Object("StringBuilder"),
        &[TypeDesc::Object("StringBuilder")],
    ),
];

const STRINGBUILDER_METHODS: &[MethodSig] = &[
    im(
        "append",
        1,
        TypeDesc::Object("StringBuilder"),
        &[TypeDesc::Def],
    ),
    im(
        "append",
        3,
        TypeDesc::Object("StringBuilder"),
        &[TypeDesc::Array, TypeDesc::Int, TypeDesc::Int],
    ),
    im(
        "appendCodePoint",
        1,
        TypeDesc::Object("StringBuilder"),
        &[TypeDesc::Int],
    ),
    im(
        "insert",
        2,
        TypeDesc::Object("StringBuilder"),
        &[TypeDesc::Int, TypeDesc::Def],
    ),
    im(
        "delete",
        2,
        TypeDesc::Object("StringBuilder"),
        &[TypeDesc::Int, TypeDesc::Int],
    ),
    im(
        "deleteCharAt",
        1,
        TypeDesc::Object("StringBuilder"),
        &[TypeDesc::Int],
    ),
    im(
        "replace",
        3,
        TypeDesc::Object("StringBuilder"),
        &[TypeDesc::Int, TypeDesc::Int, TypeDesc::String],
    ),
    im("reverse", 0, TypeDesc::Object("StringBuilder"), &[]),
    im("length", 0, TypeDesc::Int, &[]),
    im("capacity", 0, TypeDesc::Int, &[]),
    im("isEmpty", 0, TypeDesc::Boolean, &[]),
    im("charAt", 1, TypeDesc::Char, &[TypeDesc::Int]),
    im(
        "setCharAt",
        2,
        TypeDesc::Void,
        &[TypeDesc::Int, TypeDesc::Char],
    ),
    im("setLength", 1, TypeDesc::Void, &[TypeDesc::Int]),
    im("substring", 1, TypeDesc::String, &[TypeDesc::Int]),
    im(
        "substring",
        2,
        TypeDesc::String,
        &[TypeDesc::Int, TypeDesc::Int],
    ),
    im("indexOf", 1, TypeDesc::Int, &[TypeDesc::String]),
    im(
        "indexOf",
        2,
        TypeDesc::Int,
        &[TypeDesc::String, TypeDesc::Int],
    ),
    im("lastIndexOf", 1, TypeDesc::Int, &[TypeDesc::String]),
    im("toString", 0, TypeDesc::String, &[]),
    im("hashCode", 0, TypeDesc::Int, &[]),
];

const CHARSEQUENCE_METHODS: &[MethodSig] = &[
    im("length", 0, TypeDesc::Int, &[]),
    im("charAt", 1, TypeDesc::Char, &[TypeDesc::Int]),
    im(
        "subSequence",
        2,
        TypeDesc::Object("CharSequence"),
        &[TypeDesc::Int, TypeDesc::Int],
    ),
    im("toString", 0, TypeDesc::String, &[]),
];

const PROCESSORS_METHODS: &[MethodSig] = &[
    sm("bytes", 1, TypeDesc::Long, &[TypeDesc::String]),
    sm("lowercase", 1, TypeDesc::String, &[TypeDesc::String]),
    sm("uppercase", 1, TypeDesc::String, &[TypeDesc::String]),
    sm("urlDecode", 1, TypeDesc::String, &[TypeDesc::String]),
    sm("json", 1, TypeDesc::Def, &[TypeDesc::Def]),
    sm(
        "json",
        2,
        TypeDesc::Void,
        &[TypeDesc::Object("Map"), TypeDesc::String],
    ),
];

const CHARACTER_METHODS: &[MethodSig] = &[
    im("charValue", 0, TypeDesc::Char, &[]),
    im(
        "compareTo",
        1,
        TypeDesc::Int,
        &[TypeDesc::Object("Character")],
    ),
    sm("charCount", 1, TypeDesc::Int, &[TypeDesc::Int]),
    sm(
        "compare",
        2,
        TypeDesc::Int,
        &[TypeDesc::Char, TypeDesc::Char],
    ),
    sm("digit", 2, TypeDesc::Int, &[TypeDesc::Int, TypeDesc::Int]),
    sm(
        "forDigit",
        2,
        TypeDesc::Char,
        &[TypeDesc::Int, TypeDesc::Int],
    ),
    sm("getNumericValue", 1, TypeDesc::Int, &[TypeDesc::Int]),
    sm("hashCode", 1, TypeDesc::Int, &[TypeDesc::Char]),
    sm("highSurrogate", 1, TypeDesc::Char, &[TypeDesc::Int]),
    sm("isAlphabetic", 1, TypeDesc::Boolean, &[TypeDesc::Int]),
    sm("isBmpCodePoint", 1, TypeDesc::Boolean, &[TypeDesc::Int]),
    sm("isDefined", 1, TypeDesc::Boolean, &[TypeDesc::Int]),
    sm("isDigit", 1, TypeDesc::Boolean, &[TypeDesc::Int]),
    sm("isHighSurrogate", 1, TypeDesc::Boolean, &[TypeDesc::Char]),
    sm(
        "isIdentifierIgnorable",
        1,
        TypeDesc::Boolean,
        &[TypeDesc::Int],
    ),
    sm("isIdeographic", 1, TypeDesc::Boolean, &[TypeDesc::Int]),
    sm("isISOControl", 1, TypeDesc::Boolean, &[TypeDesc::Int]),
    sm(
        "isJavaIdentifierPart",
        1,
        TypeDesc::Boolean,
        &[TypeDesc::Int],
    ),
    sm(
        "isJavaIdentifierStart",
        1,
        TypeDesc::Boolean,
        &[TypeDesc::Int],
    ),
    sm("isLetter", 1, TypeDesc::Boolean, &[TypeDesc::Int]),
    sm("isLetterOrDigit", 1, TypeDesc::Boolean, &[TypeDesc::Int]),
    sm("isLowerCase", 1, TypeDesc::Boolean, &[TypeDesc::Int]),
    sm("isSpaceChar", 1, TypeDesc::Boolean, &[TypeDesc::Int]),
    sm(
        "isSupplementaryCodePoint",
        1,
        TypeDesc::Boolean,
        &[TypeDesc::Int],
    ),
    sm("isSurrogate", 1, TypeDesc::Boolean, &[TypeDesc::Char]),
    sm(
        "isSurrogatePair",
        2,
        TypeDesc::Boolean,
        &[TypeDesc::Char, TypeDesc::Char],
    ),
    sm("isTitleCase", 1, TypeDesc::Boolean, &[TypeDesc::Int]),
    sm(
        "isUnicodeIdentifierPart",
        1,
        TypeDesc::Boolean,
        &[TypeDesc::Int],
    ),
    sm(
        "isUnicodeIdentifierStart",
        1,
        TypeDesc::Boolean,
        &[TypeDesc::Int],
    ),
    sm("isUpperCase", 1, TypeDesc::Boolean, &[TypeDesc::Int]),
    sm("isValidCodePoint", 1, TypeDesc::Boolean, &[TypeDesc::Int]),
    sm("isWhitespace", 1, TypeDesc::Boolean, &[TypeDesc::Int]),
    sm("lowSurrogate", 1, TypeDesc::Char, &[TypeDesc::Int]),
    sm("reverseBytes", 1, TypeDesc::Char, &[TypeDesc::Char]),
    sm(
        "toCodePoint",
        2,
        TypeDesc::Int,
        &[TypeDesc::Char, TypeDesc::Char],
    ),
    sm("toLowerCase", 1, TypeDesc::Char, &[TypeDesc::Char]),
    sm("toString", 1, TypeDesc::String, &[TypeDesc::Char]),
    sm("toTitleCase", 1, TypeDesc::Char, &[TypeDesc::Char]),
    sm("toUpperCase", 1, TypeDesc::Char, &[TypeDesc::Char]),
    sm(
        "valueOf",
        1,
        TypeDesc::Object("Character"),
        &[TypeDesc::Char],
    ),
];

const INTEGER_METHODS: &[MethodSig] = &[
    sm("parseInt", 1, TypeDesc::Int, &[TypeDesc::String]),
    sm(
        "parseInt",
        2,
        TypeDesc::Int,
        &[TypeDesc::String, TypeDesc::Int],
    ),
    sm("valueOf", 1, TypeDesc::Object("Integer"), &[TypeDesc::Def]),
    sm(
        "valueOf",
        2,
        TypeDesc::Object("Integer"),
        &[TypeDesc::String, TypeDesc::Int],
    ),
    sm("compare", 2, TypeDesc::Int, &[TypeDesc::Int, TypeDesc::Int]),
    sm("max", 2, TypeDesc::Int, &[TypeDesc::Int, TypeDesc::Int]),
    sm("min", 2, TypeDesc::Int, &[TypeDesc::Int, TypeDesc::Int]),
    sm("sum", 2, TypeDesc::Int, &[TypeDesc::Int, TypeDesc::Int]),
    sm("abs", 1, TypeDesc::Int, &[TypeDesc::Int]),
    sm("hashCode", 1, TypeDesc::Int, &[TypeDesc::Int]),
    sm("toString", 1, TypeDesc::String, &[TypeDesc::Int]),
    sm(
        "toString",
        2,
        TypeDesc::String,
        &[TypeDesc::Int, TypeDesc::Int],
    ),
    sm("toHexString", 1, TypeDesc::String, &[TypeDesc::Int]),
    sm("toBinaryString", 1, TypeDesc::String, &[TypeDesc::Int]),
    sm("toOctalString", 1, TypeDesc::String, &[TypeDesc::Int]),
    sm("bitCount", 1, TypeDesc::Int, &[TypeDesc::Int]),
    sm("numberOfLeadingZeros", 1, TypeDesc::Int, &[TypeDesc::Int]),
    sm("numberOfTrailingZeros", 1, TypeDesc::Int, &[TypeDesc::Int]),
    sm("highestOneBit", 1, TypeDesc::Int, &[TypeDesc::Int]),
    sm("lowestOneBit", 1, TypeDesc::Int, &[TypeDesc::Int]),
    sm(
        "rotateLeft",
        2,
        TypeDesc::Int,
        &[TypeDesc::Int, TypeDesc::Int],
    ),
    sm(
        "rotateRight",
        2,
        TypeDesc::Int,
        &[TypeDesc::Int, TypeDesc::Int],
    ),
    sm("reverse", 1, TypeDesc::Int, &[TypeDesc::Int]),
    sm("signum", 1, TypeDesc::Int, &[TypeDesc::Int]),
    sm(
        "decode",
        1,
        TypeDesc::Object("Integer"),
        &[TypeDesc::String],
    ),
    im("intValue", 0, TypeDesc::Int, &[]),
    im("longValue", 0, TypeDesc::Long, &[]),
    im("doubleValue", 0, TypeDesc::Double, &[]),
    im("floatValue", 0, TypeDesc::Float, &[]),
    im("byteValue", 0, TypeDesc::Byte, &[]),
    im("shortValue", 0, TypeDesc::Short, &[]),
    im(
        "compareTo",
        1,
        TypeDesc::Int,
        &[TypeDesc::Object("Integer")],
    ),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const LONG_METHODS: &[MethodSig] = &[
    sm("parseLong", 1, TypeDesc::Long, &[TypeDesc::String]),
    sm(
        "parseLong",
        2,
        TypeDesc::Long,
        &[TypeDesc::String, TypeDesc::Int],
    ),
    sm("parseUnsignedLong", 1, TypeDesc::Long, &[TypeDesc::String]),
    sm("valueOf", 1, TypeDesc::Object("Long"), &[TypeDesc::Def]),
    sm(
        "valueOf",
        2,
        TypeDesc::Object("Long"),
        &[TypeDesc::String, TypeDesc::Int],
    ),
    sm(
        "compare",
        2,
        TypeDesc::Int,
        &[TypeDesc::Long, TypeDesc::Long],
    ),
    sm("max", 2, TypeDesc::Long, &[TypeDesc::Long, TypeDesc::Long]),
    sm("min", 2, TypeDesc::Long, &[TypeDesc::Long, TypeDesc::Long]),
    sm("sum", 2, TypeDesc::Long, &[TypeDesc::Long, TypeDesc::Long]),
    sm("abs", 1, TypeDesc::Long, &[TypeDesc::Long]),
    sm("hashCode", 1, TypeDesc::Int, &[TypeDesc::Long]),
    sm("toString", 1, TypeDesc::String, &[TypeDesc::Long]),
    sm(
        "toString",
        2,
        TypeDesc::String,
        &[TypeDesc::Long, TypeDesc::Int],
    ),
    sm("toHexString", 1, TypeDesc::String, &[TypeDesc::Long]),
    sm("toBinaryString", 1, TypeDesc::String, &[TypeDesc::Long]),
    sm("toOctalString", 1, TypeDesc::String, &[TypeDesc::Long]),
    sm("bitCount", 1, TypeDesc::Int, &[TypeDesc::Long]),
    sm("numberOfLeadingZeros", 1, TypeDesc::Int, &[TypeDesc::Long]),
    sm("numberOfTrailingZeros", 1, TypeDesc::Int, &[TypeDesc::Long]),
    sm(
        "rotateLeft",
        2,
        TypeDesc::Long,
        &[TypeDesc::Long, TypeDesc::Int],
    ),
    sm(
        "rotateRight",
        2,
        TypeDesc::Long,
        &[TypeDesc::Long, TypeDesc::Int],
    ),
    sm("signum", 1, TypeDesc::Int, &[TypeDesc::Long]),
    im("intValue", 0, TypeDesc::Int, &[]),
    im("longValue", 0, TypeDesc::Long, &[]),
    im("doubleValue", 0, TypeDesc::Double, &[]),
    im("floatValue", 0, TypeDesc::Float, &[]),
    im("byteValue", 0, TypeDesc::Byte, &[]),
    im("shortValue", 0, TypeDesc::Short, &[]),
    im("compareTo", 1, TypeDesc::Int, &[TypeDesc::Object("Long")]),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const FLOAT_METHODS: &[MethodSig] = &[
    sm("parseFloat", 1, TypeDesc::Float, &[TypeDesc::String]),
    sm("valueOf", 1, TypeDesc::Object("Float"), &[TypeDesc::Def]),
    sm("valueOf", 1, TypeDesc::Object("Float"), &[TypeDesc::String]),
    sm(
        "compare",
        2,
        TypeDesc::Int,
        &[TypeDesc::Float, TypeDesc::Float],
    ),
    sm("isNaN", 1, TypeDesc::Boolean, &[TypeDesc::Float]),
    sm("isInfinite", 1, TypeDesc::Boolean, &[TypeDesc::Float]),
    sm("isFinite", 1, TypeDesc::Boolean, &[TypeDesc::Float]),
    sm(
        "max",
        2,
        TypeDesc::Float,
        &[TypeDesc::Float, TypeDesc::Float],
    ),
    sm(
        "min",
        2,
        TypeDesc::Float,
        &[TypeDesc::Float, TypeDesc::Float],
    ),
    sm(
        "sum",
        2,
        TypeDesc::Float,
        &[TypeDesc::Float, TypeDesc::Float],
    ),
    sm("hashCode", 1, TypeDesc::Int, &[TypeDesc::Float]),
    sm("toString", 1, TypeDesc::String, &[TypeDesc::Float]),
    im("doubleValue", 0, TypeDesc::Double, &[]),
    im("floatValue", 0, TypeDesc::Float, &[]),
    im("intValue", 0, TypeDesc::Int, &[]),
    im("longValue", 0, TypeDesc::Long, &[]),
    im("compareTo", 1, TypeDesc::Int, &[TypeDesc::Object("Float")]),
    im("isNaN", 0, TypeDesc::Boolean, &[]),
    im("isInfinite", 0, TypeDesc::Boolean, &[]),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const DOUBLE_METHODS: &[MethodSig] = &[
    sm("parseDouble", 1, TypeDesc::Double, &[TypeDesc::String]),
    sm("valueOf", 1, TypeDesc::Object("Double"), &[TypeDesc::Def]),
    sm(
        "valueOf",
        1,
        TypeDesc::Object("Double"),
        &[TypeDesc::String],
    ),
    sm(
        "compare",
        2,
        TypeDesc::Int,
        &[TypeDesc::Double, TypeDesc::Double],
    ),
    sm("isNaN", 1, TypeDesc::Boolean, &[TypeDesc::Double]),
    sm("isInfinite", 1, TypeDesc::Boolean, &[TypeDesc::Double]),
    sm("isFinite", 1, TypeDesc::Boolean, &[TypeDesc::Double]),
    sm(
        "max",
        2,
        TypeDesc::Double,
        &[TypeDesc::Double, TypeDesc::Double],
    ),
    sm(
        "min",
        2,
        TypeDesc::Double,
        &[TypeDesc::Double, TypeDesc::Double],
    ),
    sm(
        "sum",
        2,
        TypeDesc::Double,
        &[TypeDesc::Double, TypeDesc::Double],
    ),
    sm("hashCode", 1, TypeDesc::Int, &[TypeDesc::Double]),
    sm("toString", 1, TypeDesc::String, &[TypeDesc::Double]),
    sm("doubleToLongBits", 1, TypeDesc::Long, &[TypeDesc::Double]),
    sm(
        "doubleToRawLongBits",
        1,
        TypeDesc::Long,
        &[TypeDesc::Double],
    ),
    sm("longBitsToDouble", 1, TypeDesc::Double, &[TypeDesc::Long]),
    im("doubleValue", 0, TypeDesc::Double, &[]),
    im("floatValue", 0, TypeDesc::Float, &[]),
    im("intValue", 0, TypeDesc::Int, &[]),
    im("longValue", 0, TypeDesc::Long, &[]),
    im("compareTo", 1, TypeDesc::Int, &[TypeDesc::Object("Double")]),
    im("isNaN", 0, TypeDesc::Boolean, &[]),
    im("isInfinite", 0, TypeDesc::Boolean, &[]),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const BOOLEAN_METHODS: &[MethodSig] = &[
    sm("parseBoolean", 1, TypeDesc::Boolean, &[TypeDesc::String]),
    sm("valueOf", 1, TypeDesc::Object("Boolean"), &[TypeDesc::Def]),
    sm("toString", 1, TypeDesc::String, &[TypeDesc::Boolean]),
    sm(
        "compare",
        2,
        TypeDesc::Int,
        &[TypeDesc::Boolean, TypeDesc::Boolean],
    ),
    sm(
        "logicalAnd",
        2,
        TypeDesc::Boolean,
        &[TypeDesc::Boolean, TypeDesc::Boolean],
    ),
    sm(
        "logicalOr",
        2,
        TypeDesc::Boolean,
        &[TypeDesc::Boolean, TypeDesc::Boolean],
    ),
    sm(
        "logicalXor",
        2,
        TypeDesc::Boolean,
        &[TypeDesc::Boolean, TypeDesc::Boolean],
    ),
    sm("hashCode", 1, TypeDesc::Int, &[TypeDesc::Boolean]),
    im("booleanValue", 0, TypeDesc::Boolean, &[]),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const NUMBER_METHODS: &[MethodSig] = &[
    im("intValue", 0, TypeDesc::Int, &[]),
    im("longValue", 0, TypeDesc::Long, &[]),
    im("floatValue", 0, TypeDesc::Float, &[]),
    im("doubleValue", 0, TypeDesc::Double, &[]),
    im("byteValue", 0, TypeDesc::Byte, &[]),
    im("shortValue", 0, TypeDesc::Short, &[]),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const OBJECTS_METHODS: &[MethodSig] = &[
    sm(
        "equals",
        2,
        TypeDesc::Boolean,
        &[TypeDesc::Def, TypeDesc::Def],
    ),
    sm(
        "deepEquals",
        2,
        TypeDesc::Boolean,
        &[TypeDesc::Def, TypeDesc::Def],
    ),
    sm("hashCode", 1, TypeDesc::Int, &[TypeDesc::Def]),
    sm("hash", 1, TypeDesc::Int, &[TypeDesc::Def]),
    sm("toString", 1, TypeDesc::String, &[TypeDesc::Def]),
    sm(
        "toString",
        2,
        TypeDesc::String,
        &[TypeDesc::Def, TypeDesc::String],
    ),
    sm("requireNonNull", 1, TypeDesc::Def, &[TypeDesc::Def]),
    sm(
        "requireNonNull",
        2,
        TypeDesc::Def,
        &[TypeDesc::Def, TypeDesc::String],
    ),
    sm("isNull", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    sm("nonNull", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    sm(
        "checkIndex",
        2,
        TypeDesc::Int,
        &[TypeDesc::Int, TypeDesc::Int],
    ),
    sm(
        "compare",
        3,
        TypeDesc::Int,
        &[TypeDesc::Def, TypeDesc::Def, TypeDesc::Function],
    ),
];

const MOVING_FUNCTIONS_METHODS: &[MethodSig] = &[
    sm("max", 1, TypeDesc::Double, &[TypeDesc::Def]),
    sm("min", 1, TypeDesc::Double, &[TypeDesc::Def]),
    sm("sum", 1, TypeDesc::Double, &[TypeDesc::Def]),
    sm("unweightedAvg", 1, TypeDesc::Double, &[TypeDesc::Def]),
    sm("linearWeightedAvg", 1, TypeDesc::Double, &[TypeDesc::Def]),
    sm(
        "stdDev",
        2,
        TypeDesc::Double,
        &[TypeDesc::Def, TypeDesc::Double],
    ),
    sm(
        "ewma",
        2,
        TypeDesc::Double,
        &[TypeDesc::Def, TypeDesc::Double],
    ),
    sm(
        "holt",
        3,
        TypeDesc::Double,
        &[TypeDesc::Def, TypeDesc::Double, TypeDesc::Double],
    ),
    sm(
        "holtWinters",
        6,
        TypeDesc::Double,
        &[
            TypeDesc::Def,
            TypeDesc::Double,
            TypeDesc::Double,
            TypeDesc::Double,
            TypeDesc::Int,
            TypeDesc::Boolean,
        ],
    ),
];

const ARRAYS_METHODS: &[MethodSig] = &[
    sm("asList", 1, TypeDesc::Object("List"), &[TypeDesc::Def]),
    sm("toString", 1, TypeDesc::String, &[TypeDesc::Array]),
    sm("deepToString", 1, TypeDesc::String, &[TypeDesc::Array]),
    sm("sort", 1, TypeDesc::Void, &[TypeDesc::Array]),
    sm(
        "sort",
        2,
        TypeDesc::Void,
        &[TypeDesc::Array, TypeDesc::Function],
    ),
    sm(
        "binarySearch",
        2,
        TypeDesc::Int,
        &[TypeDesc::Array, TypeDesc::Def],
    ),
    sm(
        "equals",
        2,
        TypeDesc::Boolean,
        &[TypeDesc::Array, TypeDesc::Array],
    ),
    sm(
        "deepEquals",
        2,
        TypeDesc::Boolean,
        &[TypeDesc::Array, TypeDesc::Array],
    ),
    sm(
        "copyOf",
        2,
        TypeDesc::Array,
        &[TypeDesc::Array, TypeDesc::Int],
    ),
    sm(
        "copyOfRange",
        3,
        TypeDesc::Array,
        &[TypeDesc::Array, TypeDesc::Int, TypeDesc::Int],
    ),
    sm("fill", 2, TypeDesc::Void, &[TypeDesc::Array, TypeDesc::Def]),
    sm(
        "fill",
        4,
        TypeDesc::Void,
        &[TypeDesc::Array, TypeDesc::Int, TypeDesc::Int, TypeDesc::Def],
    ),
    sm("stream", 1, TypeDesc::Object("Stream"), &[TypeDesc::Array]),
    sm("hashCode", 1, TypeDesc::Int, &[TypeDesc::Array]),
];

const COLLECTIONS_METHODS: &[MethodSig] = &[
    sm("emptyList", 0, TypeDesc::Object("List"), &[]),
    sm("emptySet", 0, TypeDesc::Object("Set"), &[]),
    sm("emptyMap", 0, TypeDesc::Object("Map"), &[]),
    sm(
        "singletonList",
        1,
        TypeDesc::Object("List"),
        &[TypeDesc::Def],
    ),
    sm("singletonSet", 1, TypeDesc::Object("Set"), &[TypeDesc::Def]),
    sm(
        "singletonMap",
        2,
        TypeDesc::Object("Map"),
        &[TypeDesc::Def, TypeDesc::Def],
    ),
    sm(
        "unmodifiableList",
        1,
        TypeDesc::Object("List"),
        &[TypeDesc::Def],
    ),
    sm(
        "unmodifiableSet",
        1,
        TypeDesc::Object("Set"),
        &[TypeDesc::Def],
    ),
    sm(
        "unmodifiableMap",
        1,
        TypeDesc::Object("Map"),
        &[TypeDesc::Def],
    ),
    sm("sort", 1, TypeDesc::Void, &[TypeDesc::Def]),
    sm(
        "sort",
        2,
        TypeDesc::Void,
        &[TypeDesc::Def, TypeDesc::Function],
    ),
    sm("reverse", 1, TypeDesc::Void, &[TypeDesc::Def]),
    sm("shuffle", 1, TypeDesc::Void, &[TypeDesc::Def]),
    sm("max", 1, TypeDesc::Def, &[TypeDesc::Def]),
    sm("min", 1, TypeDesc::Def, &[TypeDesc::Def]),
    sm(
        "frequency",
        2,
        TypeDesc::Int,
        &[TypeDesc::Def, TypeDesc::Def],
    ),
    sm("copy", 2, TypeDesc::Void, &[TypeDesc::Def, TypeDesc::Def]),
    sm("fill", 2, TypeDesc::Void, &[TypeDesc::Def, TypeDesc::Def]),
    sm(
        "swap",
        3,
        TypeDesc::Void,
        &[TypeDesc::Def, TypeDesc::Int, TypeDesc::Int],
    ),
    sm(
        "binarySearch",
        2,
        TypeDesc::Int,
        &[TypeDesc::Def, TypeDesc::Def],
    ),
];

const ZONED_DATE_TIME_METHODS: &[MethodSig] = &[
    sm("now", 0, TypeDesc::Object("ZonedDateTime"), &[]),
    sm(
        "parse",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::String],
    ),
    sm(
        "of",
        3,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Int, TypeDesc::Int, TypeDesc::Int],
    ),
    sm(
        "ofInstant",
        2,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Object("Instant"), TypeDesc::Object("ZoneId")],
    ),
    im("getYear", 0, TypeDesc::Int, &[]),
    im("getMonthValue", 0, TypeDesc::Int, &[]),
    im("getMonth", 0, TypeDesc::Object("Month"), &[]),
    im("getDayOfMonth", 0, TypeDesc::Int, &[]),
    im("getDayOfYear", 0, TypeDesc::Int, &[]),
    im("getDayOfWeek", 0, TypeDesc::Object("DayOfWeek"), &[]),
    im("getDayOfWeekEnum", 0, TypeDesc::Object("DayOfWeek"), &[]),
    im("getMillis", 0, TypeDesc::Long, &[]),
    im("getHour", 0, TypeDesc::Int, &[]),
    im("getMinute", 0, TypeDesc::Int, &[]),
    im("getSecond", 0, TypeDesc::Int, &[]),
    im("getNano", 0, TypeDesc::Int, &[]),
    im("toInstant", 0, TypeDesc::Object("Instant"), &[]),
    im("toLocalDate", 0, TypeDesc::Object("LocalDate"), &[]),
    im("toLocalTime", 0, TypeDesc::Object("LocalTime"), &[]),
    im("toLocalDateTime", 0, TypeDesc::Object("LocalDateTime"), &[]),
    im("toEpochSecond", 0, TypeDesc::Long, &[]),
    im("getZone", 0, TypeDesc::Object("ZoneId"), &[]),
    im("getOffset", 0, TypeDesc::Object("ZoneId"), &[]),
    im(
        "plusDays",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Long],
    ),
    im(
        "plusWeeks",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Long],
    ),
    im(
        "plusMonths",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Long],
    ),
    im(
        "plusYears",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Long],
    ),
    im(
        "plusHours",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Long],
    ),
    im(
        "plusMinutes",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Long],
    ),
    im(
        "plusSeconds",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Long],
    ),
    im(
        "plusNanos",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Long],
    ),
    im(
        "plus",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Def],
    ),
    im(
        "minusDays",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Long],
    ),
    im(
        "minusWeeks",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Long],
    ),
    im(
        "minusMonths",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Long],
    ),
    im(
        "minusYears",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Long],
    ),
    im(
        "minusHours",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Long],
    ),
    im(
        "minusMinutes",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Long],
    ),
    im(
        "minusSeconds",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Long],
    ),
    im(
        "minus",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Def],
    ),
    im(
        "withYear",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Int],
    ),
    im(
        "withMonth",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Int],
    ),
    im(
        "withDayOfMonth",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Int],
    ),
    im(
        "withHour",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Int],
    ),
    im(
        "withMinute",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Int],
    ),
    im(
        "withSecond",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Int],
    ),
    im(
        "withZoneSameInstant",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Object("ZoneId")],
    ),
    im(
        "isBefore",
        1,
        TypeDesc::Boolean,
        &[TypeDesc::Object("ZonedDateTime")],
    ),
    im(
        "isAfter",
        1,
        TypeDesc::Boolean,
        &[TypeDesc::Object("ZonedDateTime")],
    ),
    im(
        "isEqual",
        1,
        TypeDesc::Boolean,
        &[TypeDesc::Object("ZonedDateTime")],
    ),
    im(
        "compareTo",
        1,
        TypeDesc::Int,
        &[TypeDesc::Object("ZonedDateTime")],
    ),
    im("format", 1, TypeDesc::String, &[TypeDesc::String]),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const INSTANT_METHODS: &[MethodSig] = &[
    sm("now", 0, TypeDesc::Object("Instant"), &[]),
    sm("parse", 1, TypeDesc::Object("Instant"), &[TypeDesc::String]),
    sm(
        "ofEpochSecond",
        1,
        TypeDesc::Object("Instant"),
        &[TypeDesc::Long],
    ),
    sm(
        "ofEpochSecond",
        2,
        TypeDesc::Object("Instant"),
        &[TypeDesc::Long, TypeDesc::Long],
    ),
    sm(
        "ofEpochMilli",
        1,
        TypeDesc::Object("Instant"),
        &[TypeDesc::Long],
    ),
    im("getEpochSecond", 0, TypeDesc::Long, &[]),
    im("getNano", 0, TypeDesc::Int, &[]),
    im("toEpochMilli", 0, TypeDesc::Long, &[]),
    im(
        "plusSeconds",
        1,
        TypeDesc::Object("Instant"),
        &[TypeDesc::Long],
    ),
    im(
        "plusMillis",
        1,
        TypeDesc::Object("Instant"),
        &[TypeDesc::Long],
    ),
    im(
        "plusNanos",
        1,
        TypeDesc::Object("Instant"),
        &[TypeDesc::Long],
    ),
    im(
        "minusSeconds",
        1,
        TypeDesc::Object("Instant"),
        &[TypeDesc::Long],
    ),
    im(
        "minusMillis",
        1,
        TypeDesc::Object("Instant"),
        &[TypeDesc::Long],
    ),
    im(
        "plus",
        1,
        TypeDesc::Object("Instant"),
        &[TypeDesc::Object("Duration")],
    ),
    im(
        "minus",
        1,
        TypeDesc::Object("Instant"),
        &[TypeDesc::Object("Duration")],
    ),
    im(
        "atZone",
        1,
        TypeDesc::Object("ZonedDateTime"),
        &[TypeDesc::Object("ZoneId")],
    ),
    im(
        "isBefore",
        1,
        TypeDesc::Boolean,
        &[TypeDesc::Object("Instant")],
    ),
    im(
        "isAfter",
        1,
        TypeDesc::Boolean,
        &[TypeDesc::Object("Instant")],
    ),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im(
        "compareTo",
        1,
        TypeDesc::Int,
        &[TypeDesc::Object("Instant")],
    ),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const LOCAL_DATE_METHODS: &[MethodSig] = &[
    sm("now", 0, TypeDesc::Object("LocalDate"), &[]),
    sm(
        "parse",
        1,
        TypeDesc::Object("LocalDate"),
        &[TypeDesc::String],
    ),
    sm(
        "of",
        3,
        TypeDesc::Object("LocalDate"),
        &[TypeDesc::Int, TypeDesc::Int, TypeDesc::Int],
    ),
    sm(
        "ofEpochDay",
        1,
        TypeDesc::Object("LocalDate"),
        &[TypeDesc::Long],
    ),
    im("getYear", 0, TypeDesc::Int, &[]),
    im("getMonthValue", 0, TypeDesc::Int, &[]),
    im("getMonth", 0, TypeDesc::Object("Month"), &[]),
    im("getDayOfMonth", 0, TypeDesc::Int, &[]),
    im("getDayOfYear", 0, TypeDesc::Int, &[]),
    im("getDayOfWeek", 0, TypeDesc::Object("DayOfWeek"), &[]),
    im("toEpochDay", 0, TypeDesc::Long, &[]),
    im(
        "plusDays",
        1,
        TypeDesc::Object("LocalDate"),
        &[TypeDesc::Long],
    ),
    im(
        "plusWeeks",
        1,
        TypeDesc::Object("LocalDate"),
        &[TypeDesc::Long],
    ),
    im(
        "plusMonths",
        1,
        TypeDesc::Object("LocalDate"),
        &[TypeDesc::Long],
    ),
    im(
        "plusYears",
        1,
        TypeDesc::Object("LocalDate"),
        &[TypeDesc::Long],
    ),
    im(
        "minusDays",
        1,
        TypeDesc::Object("LocalDate"),
        &[TypeDesc::Long],
    ),
    im(
        "minusMonths",
        1,
        TypeDesc::Object("LocalDate"),
        &[TypeDesc::Long],
    ),
    im(
        "minusYears",
        1,
        TypeDesc::Object("LocalDate"),
        &[TypeDesc::Long],
    ),
    im(
        "withYear",
        1,
        TypeDesc::Object("LocalDate"),
        &[TypeDesc::Int],
    ),
    im(
        "withMonth",
        1,
        TypeDesc::Object("LocalDate"),
        &[TypeDesc::Int],
    ),
    im(
        "withDayOfMonth",
        1,
        TypeDesc::Object("LocalDate"),
        &[TypeDesc::Int],
    ),
    im("atStartOfDay", 0, TypeDesc::Object("LocalDateTime"), &[]),
    im(
        "atTime",
        2,
        TypeDesc::Object("LocalDateTime"),
        &[TypeDesc::Int, TypeDesc::Int],
    ),
    im(
        "isBefore",
        1,
        TypeDesc::Boolean,
        &[TypeDesc::Object("LocalDate")],
    ),
    im(
        "isAfter",
        1,
        TypeDesc::Boolean,
        &[TypeDesc::Object("LocalDate")],
    ),
    im(
        "isEqual",
        1,
        TypeDesc::Boolean,
        &[TypeDesc::Object("LocalDate")],
    ),
    im(
        "compareTo",
        1,
        TypeDesc::Int,
        &[TypeDesc::Object("LocalDate")],
    ),
    im("format", 1, TypeDesc::String, &[TypeDesc::String]),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const DURATION_METHODS: &[MethodSig] = &[
    sm(
        "ofSeconds",
        1,
        TypeDesc::Object("Duration"),
        &[TypeDesc::Long],
    ),
    sm(
        "ofSeconds",
        2,
        TypeDesc::Object("Duration"),
        &[TypeDesc::Long, TypeDesc::Long],
    ),
    sm(
        "ofMillis",
        1,
        TypeDesc::Object("Duration"),
        &[TypeDesc::Long],
    ),
    sm(
        "ofMinutes",
        1,
        TypeDesc::Object("Duration"),
        &[TypeDesc::Long],
    ),
    sm(
        "ofHours",
        1,
        TypeDesc::Object("Duration"),
        &[TypeDesc::Long],
    ),
    sm("ofDays", 1, TypeDesc::Object("Duration"), &[TypeDesc::Long]),
    sm(
        "parse",
        1,
        TypeDesc::Object("Duration"),
        &[TypeDesc::String],
    ),
    im("getSeconds", 0, TypeDesc::Long, &[]),
    im("getNano", 0, TypeDesc::Int, &[]),
    im("toMillis", 0, TypeDesc::Long, &[]),
    im("toSeconds", 0, TypeDesc::Long, &[]),
    im("toMinutes", 0, TypeDesc::Long, &[]),
    im("toHours", 0, TypeDesc::Long, &[]),
    im("toDays", 0, TypeDesc::Long, &[]),
    im(
        "plus",
        1,
        TypeDesc::Object("Duration"),
        &[TypeDesc::Object("Duration")],
    ),
    im(
        "minus",
        1,
        TypeDesc::Object("Duration"),
        &[TypeDesc::Object("Duration")],
    ),
    im(
        "plusSeconds",
        1,
        TypeDesc::Object("Duration"),
        &[TypeDesc::Long],
    ),
    im(
        "plusMillis",
        1,
        TypeDesc::Object("Duration"),
        &[TypeDesc::Long],
    ),
    im(
        "minusSeconds",
        1,
        TypeDesc::Object("Duration"),
        &[TypeDesc::Long],
    ),
    im("isNegative", 0, TypeDesc::Boolean, &[]),
    im("isZero", 0, TypeDesc::Boolean, &[]),
    im(
        "compareTo",
        1,
        TypeDesc::Int,
        &[TypeDesc::Object("Duration")],
    ),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const ZONE_ID_METHODS: &[MethodSig] = &[
    sm("of", 1, TypeDesc::Object("ZoneId"), &[TypeDesc::String]),
    sm("getAvailableZoneIds", 0, TypeDesc::Object("Set"), &[]),
    sm("systemDefault", 0, TypeDesc::Object("ZoneId"), &[]),
    im("getId", 0, TypeDesc::String, &[]),
    im("getDisplayName", 0, TypeDesc::String, &[]),
    im("normalized", 0, TypeDesc::Object("ZoneId"), &[]),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const LOCAL_TIME_METHODS: &[MethodSig] = &[
    sm("now", 0, TypeDesc::Object("LocalTime"), &[]),
    sm(
        "parse",
        1,
        TypeDesc::Object("LocalTime"),
        &[TypeDesc::String],
    ),
    sm(
        "of",
        2,
        TypeDesc::Object("LocalTime"),
        &[TypeDesc::Int, TypeDesc::Int],
    ),
    im("getHour", 0, TypeDesc::Int, &[]),
    im("getMinute", 0, TypeDesc::Int, &[]),
    im("getSecond", 0, TypeDesc::Int, &[]),
    im("getNano", 0, TypeDesc::Int, &[]),
    im(
        "isBefore",
        1,
        TypeDesc::Boolean,
        &[TypeDesc::Object("LocalTime")],
    ),
    im(
        "isAfter",
        1,
        TypeDesc::Boolean,
        &[TypeDesc::Object("LocalTime")],
    ),
    im(
        "compareTo",
        1,
        TypeDesc::Int,
        &[TypeDesc::Object("LocalTime")],
    ),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const LOCAL_DATE_TIME_METHODS: &[MethodSig] = &[
    sm("now", 0, TypeDesc::Object("LocalDateTime"), &[]),
    sm(
        "parse",
        1,
        TypeDesc::Object("LocalDateTime"),
        &[TypeDesc::String],
    ),
    sm(
        "of",
        5,
        TypeDesc::Object("LocalDateTime"),
        &[
            TypeDesc::Int,
            TypeDesc::Int,
            TypeDesc::Int,
            TypeDesc::Int,
            TypeDesc::Int,
        ],
    ),
    im("getYear", 0, TypeDesc::Int, &[]),
    im("getMonthValue", 0, TypeDesc::Int, &[]),
    im("getDayOfMonth", 0, TypeDesc::Int, &[]),
    im("getHour", 0, TypeDesc::Int, &[]),
    im("getMinute", 0, TypeDesc::Int, &[]),
    im("getSecond", 0, TypeDesc::Int, &[]),
    im("getNano", 0, TypeDesc::Int, &[]),
    im("toLocalDate", 0, TypeDesc::Object("LocalDate"), &[]),
    im("toLocalTime", 0, TypeDesc::Object("LocalTime"), &[]),
    im(
        "plusDays",
        1,
        TypeDesc::Object("LocalDateTime"),
        &[TypeDesc::Long],
    ),
    im(
        "minusDays",
        1,
        TypeDesc::Object("LocalDateTime"),
        &[TypeDesc::Long],
    ),
    im(
        "compareTo",
        1,
        TypeDesc::Int,
        &[TypeDesc::Object("LocalDateTime")],
    ),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const DOC_VALUES_METHODS: &[MethodSig] = &[
    im("size", 0, TypeDesc::Int, &[]),
    im("isEmpty", 0, TypeDesc::Boolean, &[]),
    im("getValue", 0, TypeDesc::Def, &[]),
    im("getValue", 1, TypeDesc::Def, &[TypeDesc::Int]),
    im("getValues", 0, TypeDesc::Object("List"), &[]),
    im("get", 1, TypeDesc::Def, &[TypeDesc::Int]),
    im("contains", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("getLat", 0, TypeDesc::Double, &[]),
    im("getLon", 0, TypeDesc::Double, &[]),
    im("getLatitude", 0, TypeDesc::Double, &[]),
    im("getLongitude", 0, TypeDesc::Double, &[]),
    im(
        "arcDistance",
        2,
        TypeDesc::Double,
        &[TypeDesc::Double, TypeDesc::Double],
    ),
    im(
        "arcDistanceWithDefault",
        3,
        TypeDesc::Double,
        &[TypeDesc::Double, TypeDesc::Double, TypeDesc::Double],
    ),
    im(
        "planeDistance",
        2,
        TypeDesc::Double,
        &[TypeDesc::Double, TypeDesc::Double],
    ),
    im(
        "planeDistanceWithDefault",
        3,
        TypeDesc::Double,
        &[TypeDesc::Double, TypeDesc::Double, TypeDesc::Double],
    ),
    im("getLats", 0, TypeDesc::Def, &[]),
    im("getLons", 0, TypeDesc::Def, &[]),
    im("geohashDistance", 1, TypeDesc::Double, &[TypeDesc::String]),
    im(
        "geohashDistanceWithDefault",
        2,
        TypeDesc::Double,
        &[TypeDesc::String, TypeDesc::Double],
    ),
    im("toString", 0, TypeDesc::String, &[]),
];

const DOC_VALUES_FIELDS: &[FieldSig] = &[
    field("lats", TypeDesc::Def, false, false),
    field("lons", TypeDesc::Def, false, false),
    field("length", TypeDesc::Int, false, false),
    field("value", TypeDesc::Def, false, false),
    field("values", TypeDesc::Object("List"), false, false),
    field("empty", TypeDesc::Boolean, false, false),
    field("lat", TypeDesc::Double, false, false),
    field("lon", TypeDesc::Double, false, false),
    field("latitude", TypeDesc::Double, false, false),
    field("longitude", TypeDesc::Double, false, false),
];

const EXCEPTION_METHODS: &[MethodSig] = &[
    im("getMessage", 0, TypeDesc::String, &[]),
    im("getLocalizedMessage", 0, TypeDesc::String, &[]),
    im("getCause", 0, TypeDesc::Object("Exception"), &[]),
    im("toString", 0, TypeDesc::String, &[]),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
];

const DEBUG_METHODS: &[MethodSig] = &[
    im("log", 1, TypeDesc::Void, &[TypeDesc::Def]),
    im("log", 2, TypeDesc::Void, &[TypeDesc::Def, TypeDesc::Def]),
    im("debug", 1, TypeDesc::Void, &[TypeDesc::Def]),
    im("debug", 2, TypeDesc::Void, &[TypeDesc::Def, TypeDesc::Def]),
    im("info", 1, TypeDesc::Void, &[TypeDesc::Def]),
    im("info", 2, TypeDesc::Void, &[TypeDesc::Def, TypeDesc::Def]),
    im("warn", 1, TypeDesc::Void, &[TypeDesc::Def]),
    im("warn", 2, TypeDesc::Void, &[TypeDesc::Def, TypeDesc::Def]),
    im("error", 1, TypeDesc::Void, &[TypeDesc::Def]),
    im("error", 2, TypeDesc::Void, &[TypeDesc::Def, TypeDesc::Def]),
    im("trace", 1, TypeDesc::Void, &[TypeDesc::Def]),
    im("trace", 2, TypeDesc::Void, &[TypeDesc::Def, TypeDesc::Def]),
];

const BYTESREF_METHODS: &[MethodSig] = &[
    im("utf8ToString", 0, TypeDesc::String, &[]),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const BYTESREF_FIELDS: &[FieldSig] = &[
    FieldSig {
        name: "length",
        field_type: TypeDesc::Int,
        is_static: false,
        writable: false,
    },
    FieldSig {
        name: "offset",
        field_type: TypeDesc::Int,
        is_static: false,
        writable: false,
    },
    FieldSig {
        name: "bytes",
        field_type: TypeDesc::Array,
        is_static: false,
        writable: false,
    },
];

const GEOPOINT_METHODS: &[MethodSig] = &[
    im("getLat", 0, TypeDesc::Double, &[]),
    im("getLon", 0, TypeDesc::Double, &[]),
    im("getLatitude", 0, TypeDesc::Double, &[]),
    im("getLongitude", 0, TypeDesc::Double, &[]),
    im(
        "arcDistance",
        2,
        TypeDesc::Double,
        &[TypeDesc::Double, TypeDesc::Double],
    ),
    im(
        "arcDistanceWithDefault",
        3,
        TypeDesc::Double,
        &[TypeDesc::Double, TypeDesc::Double, TypeDesc::Double],
    ),
    im(
        "planeDistance",
        2,
        TypeDesc::Double,
        &[TypeDesc::Double, TypeDesc::Double],
    ),
    im(
        "planeDistanceWithDefault",
        3,
        TypeDesc::Double,
        &[TypeDesc::Double, TypeDesc::Double, TypeDesc::Double],
    ),
    im(
        "reset",
        2,
        TypeDesc::Void,
        &[TypeDesc::Double, TypeDesc::Double],
    ),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const GEOSHAPE_METHODS: &[MethodSig] = &[
    im("isEmpty", 0, TypeDesc::Boolean, &[]),
    im("getPoints", 0, TypeDesc::Object("List"), &[]),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
    im("toString", 0, TypeDesc::String, &[]),
];

const CTX_FIELDS: &[FieldSig] = &[
    field("_source", TypeDesc::Def, false, true),
    field("op", TypeDesc::String, false, true),
    field("_index", TypeDesc::String, false, true),
    field("_id", TypeDesc::String, false, true),
    field("_routing", TypeDesc::String, false, true),
    field("_version", TypeDesc::Long, false, true),
    field("_now", TypeDesc::Def, false, true),
    field("_ingest", TypeDesc::Def, false, true),
    field("request_context", TypeDesc::Def, false, true),
];

const SCORE_FIELDS: &[FieldSig] = &[
    field("value", TypeDesc::Double, false, false),
    field("score", TypeDesc::Float, false, false),
];

const DEBUG_FIELDS: &[FieldSig] = &[field("logger", TypeDesc::Object("Debug"), true, false)];

const MONTH_METHODS: &[MethodSig] = &[
    im("getValue", 0, TypeDesc::Int, &[]),
    im("name", 0, TypeDesc::String, &[]),
    im("toString", 0, TypeDesc::String, &[]),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
];

const DAY_OF_WEEK_METHODS: &[MethodSig] = &[
    im("getValue", 0, TypeDesc::Int, &[]),
    im("name", 0, TypeDesc::String, &[]),
    im("toString", 0, TypeDesc::String, &[]),
    im("equals", 1, TypeDesc::Boolean, &[TypeDesc::Def]),
    im("hashCode", 0, TypeDesc::Int, &[]),
];

// ---------------------------------------------------------------------------
// Class specs
// ---------------------------------------------------------------------------

/// The complete compile-time allowlist for OpenSearch 3.10.1 Painless.
pub static ALLOWLIST_CLASSES: &[ClassSpec] = &[
    ClassSpec {
        name: "String",
        constructors: &[ctor(0, &[]), ctor(1, &[TypeDesc::Def])],
        fields: &[],
        methods: STRING_METHODS,
    },
    ClassSpec {
        name: "Math",
        constructors: &[],
        fields: &[
            field("PI", TypeDesc::Double, true, false),
            field("E", TypeDesc::Double, true, false),
        ],
        methods: MATH_METHODS,
    },
    ClassSpec {
        name: "List",
        constructors: &[],
        fields: &[],
        methods: LIST_METHODS,
    },
    ClassSpec {
        name: "ArrayList",
        constructors: &[ctor(0, &[]), ctor(1, &[TypeDesc::Def])],
        fields: &[],
        methods: LIST_METHODS,
    },
    ClassSpec {
        name: "Collection",
        constructors: &[],
        fields: &[],
        methods: COLLECTION_METHODS,
    },
    ClassSpec {
        name: "Set",
        constructors: &[],
        fields: &[],
        methods: SET_METHODS,
    },
    ClassSpec {
        name: "HashSet",
        constructors: &[ctor(0, &[]), ctor(1, &[TypeDesc::Def])],
        fields: &[],
        methods: SET_METHODS,
    },
    ClassSpec {
        name: "Map",
        constructors: &[],
        fields: &[],
        methods: MAP_METHODS,
    },
    ClassSpec {
        name: "HashMap",
        constructors: &[ctor(0, &[]), ctor(1, &[TypeDesc::Def])],
        fields: &[],
        methods: MAP_METHODS,
    },
    ClassSpec {
        name: "Stream",
        constructors: &[],
        fields: &[],
        methods: STREAM_METHODS,
    },
    ClassSpec {
        name: "Iterator",
        constructors: &[],
        fields: &[],
        methods: ITERATOR_METHODS,
    },
    ClassSpec {
        name: "Comparator",
        constructors: &[],
        fields: &[],
        methods: COMPARATOR_METHODS,
    },
    ClassSpec {
        name: "Collectors",
        constructors: &[],
        fields: &[],
        methods: COLLECTORS_METHODS,
    },
    ClassSpec {
        name: "Function",
        constructors: &[],
        fields: &[],
        methods: FUNCTION_METHODS,
    },
    ClassSpec {
        name: "Optional",
        constructors: &[],
        fields: &[],
        methods: OPTIONAL_METHODS,
    },
    ClassSpec {
        name: "Pattern",
        constructors: &[],
        fields: &[],
        methods: PATTERN_METHODS,
    },
    ClassSpec {
        name: "Matcher",
        constructors: &[],
        fields: &[],
        methods: MATCHER_METHODS,
    },
    ClassSpec {
        name: "StringBuilder",
        constructors: &[ctor(0, &[]), ctor(1, &[TypeDesc::Def])],
        fields: &[],
        methods: STRINGBUILDER_METHODS,
    },
    ClassSpec {
        name: "CharSequence",
        constructors: &[],
        fields: &[],
        methods: CHARSEQUENCE_METHODS,
    },
    ClassSpec {
        name: "Character",
        constructors: &[],
        fields: &[
            field("BYTES", TypeDesc::Int, true, false),
            field("SIZE", TypeDesc::Int, true, false),
            field("MIN_VALUE", TypeDesc::Char, true, false),
            field("MAX_VALUE", TypeDesc::Char, true, false),
            field("MIN_RADIX", TypeDesc::Int, true, false),
            field("MAX_RADIX", TypeDesc::Int, true, false),
            field("MIN_CODE_POINT", TypeDesc::Int, true, false),
            field("MAX_CODE_POINT", TypeDesc::Int, true, false),
            field("MIN_HIGH_SURROGATE", TypeDesc::Char, true, false),
            field("MAX_HIGH_SURROGATE", TypeDesc::Char, true, false),
            field("MIN_LOW_SURROGATE", TypeDesc::Char, true, false),
            field("MAX_LOW_SURROGATE", TypeDesc::Char, true, false),
            field("MIN_SURROGATE", TypeDesc::Char, true, false),
            field("MAX_SURROGATE", TypeDesc::Char, true, false),
            field("MIN_SUPPLEMENTARY_CODE_POINT", TypeDesc::Int, true, false),
        ],
        methods: CHARACTER_METHODS,
    },
    ClassSpec {
        name: "Integer",
        constructors: &[ctor(1, &[TypeDesc::Def])],
        fields: &[
            field("MAX_VALUE", TypeDesc::Int, true, false),
            field("MIN_VALUE", TypeDesc::Int, true, false),
            field("SIZE", TypeDesc::Int, true, false),
            field("BYTES", TypeDesc::Int, true, false),
        ],
        methods: INTEGER_METHODS,
    },
    ClassSpec {
        name: "Long",
        constructors: &[ctor(1, &[TypeDesc::Def])],
        fields: &[
            field("MAX_VALUE", TypeDesc::Long, true, false),
            field("MIN_VALUE", TypeDesc::Long, true, false),
            field("SIZE", TypeDesc::Int, true, false),
            field("BYTES", TypeDesc::Int, true, false),
        ],
        methods: LONG_METHODS,
    },
    ClassSpec {
        name: "Float",
        constructors: &[ctor(1, &[TypeDesc::Def])],
        fields: &[
            field("MAX_VALUE", TypeDesc::Float, true, false),
            field("MIN_VALUE", TypeDesc::Float, true, false),
            field("POSITIVE_INFINITY", TypeDesc::Float, true, false),
            field("NEGATIVE_INFINITY", TypeDesc::Float, true, false),
            field("NaN", TypeDesc::Float, true, false),
        ],
        methods: FLOAT_METHODS,
    },
    ClassSpec {
        name: "Double",
        constructors: &[ctor(1, &[TypeDesc::Def])],
        fields: &[
            field("MAX_VALUE", TypeDesc::Double, true, false),
            field("MIN_VALUE", TypeDesc::Double, true, false),
            field("POSITIVE_INFINITY", TypeDesc::Double, true, false),
            field("NEGATIVE_INFINITY", TypeDesc::Double, true, false),
            field("NaN", TypeDesc::Double, true, false),
        ],
        methods: DOUBLE_METHODS,
    },
    ClassSpec {
        name: "Boolean",
        constructors: &[ctor(1, &[TypeDesc::Def])],
        fields: &[
            field("TRUE", TypeDesc::Object("Boolean"), true, false),
            field("FALSE", TypeDesc::Object("Boolean"), true, false),
        ],
        methods: BOOLEAN_METHODS,
    },
    ClassSpec {
        name: "Number",
        constructors: &[],
        fields: &[],
        methods: NUMBER_METHODS,
    },
    ClassSpec {
        name: "System",
        constructors: &[],
        fields: &[],
        methods: SYSTEM_METHODS,
    },
    ClassSpec {
        name: "Objects",
        constructors: &[],
        fields: &[],
        methods: OBJECTS_METHODS,
    },
    ClassSpec {
        name: "MovingFunctions",
        constructors: &[],
        fields: &[],
        methods: MOVING_FUNCTIONS_METHODS,
    },
    ClassSpec {
        name: "Arrays",
        constructors: &[],
        fields: &[],
        methods: ARRAYS_METHODS,
    },
    ClassSpec {
        name: "Collections",
        constructors: &[],
        fields: &[],
        methods: COLLECTIONS_METHODS,
    },
    ClassSpec {
        name: "ZonedDateTime",
        constructors: &[],
        fields: &[],
        methods: ZONED_DATE_TIME_METHODS,
    },
    ClassSpec {
        name: "Instant",
        constructors: &[],
        fields: &[],
        methods: INSTANT_METHODS,
    },
    ClassSpec {
        name: "LocalDate",
        constructors: &[],
        fields: &[],
        methods: LOCAL_DATE_METHODS,
    },
    ClassSpec {
        name: "LocalTime",
        constructors: &[],
        fields: &[],
        methods: LOCAL_TIME_METHODS,
    },
    ClassSpec {
        name: "LocalDateTime",
        constructors: &[],
        fields: &[],
        methods: LOCAL_DATE_TIME_METHODS,
    },
    ClassSpec {
        name: "Duration",
        constructors: &[],
        fields: &[],
        methods: DURATION_METHODS,
    },
    ClassSpec {
        name: "ZoneId",
        constructors: &[],
        fields: &[],
        methods: ZONE_ID_METHODS,
    },
    ClassSpec {
        name: "Month",
        constructors: &[],
        fields: &[],
        methods: MONTH_METHODS,
    },
    ClassSpec {
        name: "DayOfWeek",
        constructors: &[],
        fields: &[],
        methods: DAY_OF_WEEK_METHODS,
    },
    ClassSpec {
        name: "DocValues",
        constructors: &[],
        fields: DOC_VALUES_FIELDS,
        methods: DOC_VALUES_METHODS,
    },
    ClassSpec {
        name: "Field",
        constructors: &[],
        fields: DOC_VALUES_FIELDS,
        methods: DOC_VALUES_METHODS,
    },
    ClassSpec {
        name: "Map.Entry",
        constructors: &[],
        fields: &[
            field("key", TypeDesc::Def, false, false),
            field("value", TypeDesc::Def, false, false),
        ],
        methods: &[
            im("getKey", 0, TypeDesc::Def, &[]),
            im("getValue", 0, TypeDesc::Def, &[]),
        ],
    },
    ClassSpec {
        name: "Score",
        constructors: &[],
        fields: SCORE_FIELDS,
        methods: &[
            im("doubleValue", 0, TypeDesc::Double, &[]),
            im("floatValue", 0, TypeDesc::Float, &[]),
            im("getValue", 0, TypeDesc::Double, &[]),
            im("toString", 0, TypeDesc::String, &[]),
        ],
    },
    ClassSpec {
        name: "Debug",
        constructors: &[],
        fields: DEBUG_FIELDS,
        methods: DEBUG_METHODS,
    },
    ClassSpec {
        name: "BytesRef",
        constructors: &[],
        fields: BYTESREF_FIELDS,
        methods: BYTESREF_METHODS,
    },
    ClassSpec {
        name: "GeoPoint",
        constructors: &[
            ctor(1, &[TypeDesc::Def]),
            ctor(2, &[TypeDesc::Double, TypeDesc::Double]),
        ],
        fields: &[],
        methods: GEOPOINT_METHODS,
    },
    ClassSpec {
        name: "GeoShape",
        constructors: &[ctor(0, &[])],
        fields: &[],
        methods: GEOSHAPE_METHODS,
    },
    ClassSpec {
        name: "IllegalArgumentException",
        constructors: &[
            ctor(0, &[]),
            ctor(1, &[TypeDesc::Def]),
            ctor(2, &[TypeDesc::String, TypeDesc::Def]),
        ],
        fields: &[],
        methods: EXCEPTION_METHODS,
    },
    ClassSpec {
        name: "IllegalStateException",
        constructors: &[
            ctor(0, &[]),
            ctor(1, &[TypeDesc::Def]),
            ctor(2, &[TypeDesc::String, TypeDesc::Def]),
        ],
        fields: &[],
        methods: EXCEPTION_METHODS,
    },
    ClassSpec {
        name: "Exception",
        constructors: &[
            ctor(0, &[]),
            ctor(1, &[TypeDesc::Def]),
            ctor(2, &[TypeDesc::String, TypeDesc::Def]),
        ],
        fields: &[],
        methods: EXCEPTION_METHODS,
    },
    ClassSpec {
        name: "Object",
        constructors: &[ctor(0, &[])],
        fields: &[],
        methods: OBJECT_METHODS,
    },
    // Internal/runtime-backed receiver types bound by script contexts. They have
    // no public constructors so scripts can never allocate them directly.
    ClassSpec {
        name: "Doc",
        constructors: &[],
        fields: &[],
        methods: &[],
    },
    ClassSpec {
        name: "Ctx",
        constructors: &[],
        fields: CTX_FIELDS,
        methods: OBJECT_METHODS,
    },
    ClassSpec {
        name: "Processors",
        constructors: &[],
        fields: &[],
        methods: PROCESSORS_METHODS,
    },
    ClassSpec {
        name: "Script",
        constructors: &[],
        fields: &[],
        methods: OBJECT_METHODS,
    },
];

/// Canonicalizes a class name, accepting simple names and fully-qualified names
/// from the standard `java.lang`, `java.util`, `java.time`, and OpenSearch
/// script/geo namespaces.
#[must_use]
pub fn canonical_class_name(name: &str) -> Option<&'static str> {
    compiled_class_name(name).or_else(|| ext::canonical(name))
}

fn compiled_class_name(name: &str) -> Option<&'static str> {
    let simple = if name.contains('.') && name != "Map.Entry" {
        const PREFIXES: &[&str] = &[
            "java.lang.",
            "java.util.",
            "java.util.stream.",
            "java.time.",
            "org.opensearch.script.",
            "org.opensearch.common.geo.",
            "org.opensearch.geometry.",
        ];
        let rest = PREFIXES
            .iter()
            .find_map(|prefix| name.strip_prefix(prefix))?;
        if rest.contains('.') && rest != "Map.Entry" {
            return None;
        }
        rest
    } else {
        name
    };
    ALLOWLIST_CLASSES
        .iter()
        .find(|spec| spec.name == simple)
        .map(|spec| spec.name)
}

/// Returns the allowlist entry for `name`, if allowed.
#[must_use]
pub fn allowlist_class(name: &str) -> Option<&'static ClassSpec> {
    let canonical = canonical_class_name(name)?;
    ALLOWLIST_CLASSES
        .iter()
        .find(|spec| spec.name == canonical)
        .or_else(|| ext::class(canonical))
}

/// Returns `true` when `name` (simple or fully qualified) is allowlisted.
#[must_use]
pub fn is_class_allowed(name: &str) -> bool {
    canonical_class_name(name).is_some()
}

/// Returns `true` when `class` has an allowlisted constructor with `arity`.
#[must_use]
pub fn is_constructor_allowed(class: &str, arity: usize) -> bool {
    allowlist_class(class).is_some_and(|spec| {
        spec.constructors
            .iter()
            .any(|constructor| constructor.arity == arity)
    })
}

/// Returns `true` when `class` has an allowlisted method with `method` and `arity`.
#[must_use]
pub fn is_method_allowed(class: &str, method: &str, arity: usize) -> bool {
    allowlist_class(class).is_some_and(|spec| {
        spec.methods
            .iter()
            .any(|sig| sig.name == method && sig.arity == arity)
    })
}

/// Returns `true` when `class` has an allowlisted field named `field`.
#[must_use]
pub fn is_field_allowed(class: &str, field: &str) -> bool {
    allowlist_class(class).is_some_and(|spec| spec.fields.iter().any(|sig| sig.name == field))
}

/// Converts an allowlisted class name into its static Painless type.
#[must_use]
pub fn type_from_class_name(name: &str) -> Option<PainlessType> {
    let canonical = canonical_class_name(name)?;
    Some(if canonical == "String" {
        PainlessType::String
    } else {
        PainlessType::Object(canonical.to_owned())
    })
}

/// Returns the allowlist class name for a receiver type, if it has one.
#[must_use]
pub fn receiver_class_name(receiver: &PainlessType) -> Option<&'static str> {
    match receiver {
        PainlessType::String => Some("String"),
        PainlessType::Char => Some("Character"),
        PainlessType::Int => Some("Integer"),
        PainlessType::Long => Some("Long"),
        PainlessType::Float => Some("Float"),
        PainlessType::Double => Some("Double"),
        PainlessType::Boolean => Some("Boolean"),
        PainlessType::Function => Some("Function"),
        PainlessType::Object(name) => canonical_class_name(name),
        _ => None,
    }
}

/// Returns the global type bound in `context`, or `None` when not bound there.
#[must_use]
pub fn global_type(name: &str, context: ScriptContext) -> Option<PainlessType> {
    if !context.allows_global(name) {
        return None;
    }
    Some(match name {
        "params" => PainlessType::Def,
        "doc" => PainlessType::Object("Doc".to_owned()),
        "_score" => PainlessType::Float,
        "ctx" => PainlessType::Object("Map".to_owned()),
        "state" => PainlessType::Def,
        "emit" => PainlessType::Function,
        _ => return None,
    })
}

/// Compatibility score for matching an expected parameter descriptor with an
/// actual static argument type. Higher is a better overload tie-break.
#[must_use]
pub fn compatibility_score(expected: TypeDesc, actual: &PainlessType) -> Option<u16> {
    if matches!(actual, PainlessType::Def) {
        return Some(match expected {
            TypeDesc::Def => 80,
            TypeDesc::Object(_) => 40,
            TypeDesc::String | TypeDesc::Array | TypeDesc::Function => 30,
            TypeDesc::Null => 0,
            _ => 20,
        });
    }
    match expected {
        TypeDesc::Def => Some(5),
        TypeDesc::Null => matches!(actual, PainlessType::Null).then_some(100),
        TypeDesc::Int => match actual {
            PainlessType::Int => Some(100),
            PainlessType::Byte | PainlessType::Short | PainlessType::Char => Some(70),
            PainlessType::Object(name) if name == "Integer" => Some(50),
            _ => None,
        },
        TypeDesc::Long => match actual {
            PainlessType::Long => Some(100),
            PainlessType::Byte | PainlessType::Short | PainlessType::Char | PainlessType::Int => {
                Some(70)
            }
            PainlessType::Object(name) if name == "Long" => Some(50),
            _ => None,
        },
        TypeDesc::Float => match actual {
            PainlessType::Float => Some(100),
            PainlessType::Byte
            | PainlessType::Short
            | PainlessType::Char
            | PainlessType::Int
            | PainlessType::Long => Some(60),
            PainlessType::Object(name) if name == "Float" => Some(50),
            _ => None,
        },
        TypeDesc::Double => match actual {
            PainlessType::Double => Some(100),
            PainlessType::Byte
            | PainlessType::Short
            | PainlessType::Char
            | PainlessType::Int
            | PainlessType::Long
            | PainlessType::Float => Some(60),
            PainlessType::Object(name) if name == "Double" => Some(50),
            _ => None,
        },
        TypeDesc::Boolean => match actual {
            PainlessType::Boolean => Some(100),
            PainlessType::Object(name) if name == "Boolean" => Some(50),
            _ => None,
        },
        TypeDesc::Char => match actual {
            PainlessType::Char => Some(100),
            PainlessType::Object(name) if name == "Character" => Some(40),
            _ => None,
        },
        TypeDesc::Byte => match actual {
            PainlessType::Byte => Some(100),
            PainlessType::Object(name) if name == "Byte" => Some(50),
            _ => None,
        },
        TypeDesc::Short => match actual {
            PainlessType::Short => Some(100),
            PainlessType::Object(name) if name == "Short" => Some(50),
            _ => None,
        },
        TypeDesc::Void => None,
        TypeDesc::String => match actual {
            PainlessType::String => Some(100),
            PainlessType::Object(name) if name == "String" => Some(100),
            _ => None,
        },
        TypeDesc::Array => match actual {
            PainlessType::Array => Some(100),
            _ => None,
        },
        TypeDesc::Function => match actual {
            PainlessType::Function => Some(100),
            PainlessType::Object(name) if ext::is_functional(name) => Some(100),
            _ => None,
        },
        TypeDesc::Object(expected_name) => object_compatibility(expected_name, actual),
    }
}

fn object_compatibility(expected_name: &str, actual: &PainlessType) -> Option<u16> {
    if expected_name == "String" && matches!(actual, PainlessType::String) {
        return Some(100);
    }
    if expected_name == "CharSequence"
        && matches!(actual, PainlessType::String | PainlessType::Object(_))
    {
        if let PainlessType::Object(name) = actual {
            if name == "StringBuilder" || name == "CharSequence" {
                return Some(80);
            }
        } else {
            return Some(80);
        }
    }
    if expected_name == "Object" && actual.is_reference() {
        return Some(30);
    }
    let PainlessType::Object(actual_name) = actual else {
        return None;
    };
    let actual_canonical = canonical_class_name(actual_name)?;
    if actual_canonical == expected_name {
        return Some(100);
    }
    if is_subclass(actual_canonical, expected_name) {
        return Some(70);
    }
    None
}

fn is_subclass(actual: &str, expected: &str) -> bool {
    ext::is_subclass(actual, expected)
        || (expected == "Object" && ext::is_extended_class(actual))
        || matches!(
            (actual, expected),
            ("ArrayList", "List")
                | ("ArrayList", "Collection")
                | ("List", "Collection")
                | ("HashSet", "Set")
                | ("HashSet", "Collection")
                | ("Set", "Collection")
                | ("HashMap", "Map")
                | ("StringBuilder", "CharSequence")
                | ("String", "CharSequence")
                | ("List", "Object")
                | ("Set", "Object")
                | ("Map", "Object")
                | ("Collection", "Object")
                | ("ArrayList", "Object")
                | ("HashSet", "Object")
                | ("HashMap", "Object")
                | ("Map.Entry", "Object")
                | ("StringBuilder", "Object")
                | ("Matcher", "Object")
                | ("Pattern", "Object")
                | ("ZonedDateTime", "Object")
                | ("Instant", "Object")
                | ("LocalDate", "Object")
                | ("LocalTime", "Object")
                | ("LocalDateTime", "Object")
                | ("Duration", "Object")
                | ("ZoneId", "Object")
                | ("IllegalArgumentException", "Exception")
                | ("IllegalStateException", "Exception")
                | ("IllegalArgumentException", "Object")
                | ("IllegalStateException", "Object")
                | ("Exception", "Object")
        )
}

/// Returns whether `actual` can be assigned to a variable/parameter of type
/// `expected` under Painless's Java-like widening and dynamic `def` rules.
#[must_use]
pub fn is_assignable(expected: &PainlessType, actual: &PainlessType) -> bool {
    if expected == actual {
        return true;
    }
    if matches!(expected, PainlessType::Def) || matches!(actual, PainlessType::Def) {
        return true;
    }
    if matches!(actual, PainlessType::Null) && expected.is_reference() {
        return true;
    }
    match (expected, actual) {
        (PainlessType::Short, PainlessType::Byte) => true,
        (PainlessType::Int, PainlessType::Byte | PainlessType::Short | PainlessType::Char) => true,
        (
            PainlessType::Long,
            PainlessType::Byte | PainlessType::Short | PainlessType::Char | PainlessType::Int,
        ) => true,
        (
            PainlessType::Float,
            PainlessType::Byte
            | PainlessType::Short
            | PainlessType::Char
            | PainlessType::Int
            | PainlessType::Long,
        ) => true,
        (
            PainlessType::Double,
            PainlessType::Byte
            | PainlessType::Short
            | PainlessType::Char
            | PainlessType::Int
            | PainlessType::Long
            | PainlessType::Float,
        ) => true,
        // Java primitive widening does not allow implicit narrowing.
        (PainlessType::Byte, _) | (PainlessType::Short, _) | (PainlessType::Char, _) => false,
        // Reference widening/subtyping.
        (PainlessType::Object(expected_name), PainlessType::Object(actual_name)) => {
            if expected_name == actual_name {
                return true;
            }
            match (
                canonical_class_name(actual_name),
                canonical_class_name(expected_name),
            ) {
                (Some(actual), Some(expected)) => is_subclass(actual, expected),
                _ => false,
            }
        }
        (PainlessType::Object(expected_name), PainlessType::String) => {
            expected_name == "Object"
                || expected_name == "CharSequence"
                || expected_name == "String"
        }
        (PainlessType::Object(expected_name), PainlessType::Array) => expected_name == "Object",
        (PainlessType::Object(expected_name), PainlessType::Function) => {
            expected_name == "Object"
                || expected_name == "Comparator"
                || ext::is_functional(expected_name)
        }
        (PainlessType::Function, PainlessType::Object(actual_name)) => {
            ext::is_functional(actual_name)
        }
        (PainlessType::String, PainlessType::Object(actual_name)) => actual_name == "String",
        (PainlessType::Array, PainlessType::Object(actual_name)) => actual_name == "Array",
        // Boxing/unboxing between wrappers and primitives.
        (PainlessType::Object(name), primitive) if primitive.is_primitive() => matches!(
            (name.as_str(), primitive),
            ("Integer", PainlessType::Int)
                | ("Long", PainlessType::Long)
                | ("Float", PainlessType::Float)
                | ("Double", PainlessType::Double)
                | ("Boolean", PainlessType::Boolean)
                | ("Byte", PainlessType::Byte)
                | ("Short", PainlessType::Short)
                | ("Character", PainlessType::Char)
        ),
        (primitive, PainlessType::Object(name)) if primitive.is_primitive() => matches!(
            (primitive, name.as_str()),
            (PainlessType::Int, "Integer")
                | (PainlessType::Long, "Long")
                | (PainlessType::Float, "Float")
                | (PainlessType::Double, "Double")
                | (PainlessType::Boolean, "Boolean")
                | (PainlessType::Byte, "Byte")
                | (PainlessType::Short, "Short")
                | (PainlessType::Char, "Character")
        ),
        _ => false,
    }
}

fn select_candidate<'a>(
    candidates: &[&'a MethodSig],
    arg_types: &[PainlessType],
    receiver_label: &str,
    method: &str,
    arity: usize,
) -> Result<&'a MethodSig, AllowlistError> {
    let mut best: Option<(&MethodSig, u32, PainlessType)> = None;
    for candidate in candidates {
        if candidate.params.len() != arg_types.len() {
            continue;
        }
        let mut total = 0u32;
        let mut compatible = true;
        for (expected, actual) in candidate.params.iter().zip(arg_types) {
            if let Some(score) = compatibility_score(*expected, actual) {
                total += u32::from(score);
            } else {
                compatible = false;
                break;
            }
        }
        if !compatible {
            continue;
        }
        let return_type = candidate.return_type.to_type();
        match &best {
            None => best = Some((*candidate, total, return_type)),
            Some((_, best_score, best_return)) => {
                if total > *best_score {
                    best = Some((*candidate, total, return_type));
                } else if total == *best_score && *best_return != return_type {
                    // Deterministic resolution of ambiguous same-arity
                    // overloads with different return types: fall back to `def`
                    // only when the arguments themselves are dynamic.
                    if arg_types.iter().any(|ty| matches!(ty, PainlessType::Def))
                        && !matches!(return_type, PainlessType::Def)
                    {
                        let chosen = best.as_ref().map(|(sig, _, _)| *sig).unwrap();
                        return Ok(chosen);
                    }
                }
            }
        }
    }
    best.map(|(sig, _, _)| sig).ok_or_else(|| {
        if candidates.is_empty() {
            AllowlistError::MethodNotAllowed {
                receiver: receiver_label.to_owned(),
                method: method.to_owned(),
                arity,
            }
        } else {
            AllowlistError::MethodArguments {
                receiver: receiver_label.to_owned(),
                method: method.to_owned(),
                arity,
            }
        }
    })
}

/// Resolves a method on an explicit allowlisted class by arity.
pub fn resolve_method_on_class(
    class: &str,
    method: &str,
    arity: usize,
    arg_types: &[PainlessType],
) -> Result<ResolvedMethod, AllowlistError> {
    let error = match resolve_compiled(class, method, arity, arg_types) {
        Ok(resolved) => return Ok(resolved),
        Err(error) => error,
    };
    let Some(class) = canonical_class_name(class) else {
        return Err(error);
    };
    let candidates = ext::methods_of(class, method, arity);
    let Ok(selected) = select_candidate(&candidates, arg_types, class, method, arity) else {
        return Err(error);
    };
    Ok(ResolvedMethod {
        owner: class.to_owned(),
        name: method.to_owned(),
        arity,
        return_type: selected.return_type.to_type(),
        is_static: selected.is_static,
        extended: true,
    })
}

fn resolve_compiled(
    class: &str,
    method: &str,
    arity: usize,
    arg_types: &[PainlessType],
) -> Result<ResolvedMethod, AllowlistError> {
    let Some(spec) = allowlist_class(class) else {
        return Err(AllowlistError::ClassNotAllowed(class.to_owned()));
    };
    let candidates: Vec<&MethodSig> = spec
        .methods
        .iter()
        .filter(|sig| sig.name == method && sig.arity == arity)
        .collect();
    if candidates.is_empty() {
        return Err(AllowlistError::MethodNotAllowed {
            receiver: spec.name.to_owned(),
            method: method.to_owned(),
            arity,
        });
    }
    let selected = select_candidate(&candidates, arg_types, spec.name, method, arity)?;
    let selected_return = selected.return_type.to_type();
    let return_type = if arg_types.iter().any(|ty| matches!(ty, PainlessType::Def))
        && candidates
            .iter()
            .any(|sig| sig.return_type.to_type() != selected_return)
    {
        PainlessType::Def
    } else {
        selected_return
    };
    Ok(ResolvedMethod {
        owner: spec.name.to_owned(),
        name: method.to_owned(),
        arity,
        return_type,
        is_static: selected.is_static,
        extended: ext::is_extended_class(spec.name),
    })
}

/// Returns all allowlisted arities for `method` on `receiver`.
#[must_use]
pub fn method_arities(receiver: &PainlessType, method: &str) -> Vec<usize> {
    let mut arities = Vec::new();
    match receiver {
        PainlessType::Def => {
            for spec in ALLOWLIST_CLASSES {
                for sig in spec.methods {
                    if sig.name == method && !arities.contains(&sig.arity) {
                        arities.push(sig.arity);
                    }
                }
            }
        }
        _ => {
            if let Some(class) = receiver_class_name(receiver)
                && let Some(spec) = allowlist_class(class)
            {
                for sig in spec.methods {
                    if sig.name == method && !arities.contains(&sig.arity) {
                        arities.push(sig.arity);
                    }
                }
            }
        }
    }
    arities.sort_unstable();
    arities
}

/// Resolves an allowlisted method for a receiver type by arity-only dispatch.
pub fn resolve_method(
    receiver: &PainlessType,
    method: &str,
    arity: usize,
    arg_types: &[PainlessType],
) -> Result<ResolvedMethod, AllowlistError> {
    if matches!(receiver, PainlessType::Def) {
        let more: Vec<_> = ext::methods_named(method, arity).collect();
        let compiled = resolve_dynamic(method, arity, arg_types);
        if more.is_empty() {
            return compiled;
        }
        let (owner, sig) = more[0];
        let mut resolved = match compiled {
            Ok(resolved) => resolved,
            Err(_) => ResolvedMethod {
                owner: (*owner).to_owned(),
                name: method.to_owned(),
                arity,
                return_type: sig.return_type.to_type(),
                is_static: false,
                extended: true,
            },
        };
        // `Stream` has methods of these names as well, which take no function.
        if matches!(method, "collect" | "find" | "split")
            && matches!(arg_types, [PainlessType::Function])
        {
            resolved.extended = true;
        }
        return Ok(resolved);
    }
    let Some(class) = receiver_class_name(receiver) else {
        return Err(AllowlistError::MethodNotAllowed {
            receiver: receiver.name().to_owned(),
            method: method.to_owned(),
            arity,
        });
    };
    resolve_method_on_class(class, method, arity, arg_types)
}

/// Whether the methods of this name and arity do not all return the same type.
#[must_use]
pub fn return_type_varies(method: &str, arity: usize, return_type: &PainlessType) -> bool {
    ext::methods_named(method, arity).any(|(_, sig)| sig.return_type.to_type() != *return_type)
}

/// Resolves a method of the compiled tables for a receiver without a static type.
fn resolve_dynamic(
    method: &str,
    arity: usize,
    arg_types: &[PainlessType],
) -> Result<ResolvedMethod, AllowlistError> {
    let mut candidates: Vec<&MethodSig> = Vec::new();
    let mut owners: Vec<&'static str> = Vec::new();
    for spec in ALLOWLIST_CLASSES {
        for sig in spec.methods {
            if sig.name == method && sig.arity == arity {
                candidates.push(sig);
                owners.push(spec.name);
            }
        }
    }
    if candidates.is_empty() {
        return Err(AllowlistError::MethodNotAllowed {
            receiver: "def".to_owned(),
            method: method.to_owned(),
            arity,
        });
    }
    // Deduplicate identical signatures coming from shared inheritance tables.
    let mut deduped: Vec<(&MethodSig, &'static str)> = Vec::new();
    for (sig, owner) in candidates.iter().zip(owners) {
        if !deduped.iter().any(|(existing, _)| {
            existing.name == sig.name
                && existing.arity == sig.arity
                && existing.return_type == sig.return_type
                && existing.params == sig.params
        }) {
            deduped.push((sig, owner));
        }
    }
    let sigs: Vec<&MethodSig> = deduped.iter().map(|(sig, _)| *sig).collect();
    let selected = select_candidate(&sigs, arg_types, "def", method, arity)?;
    let owner = deduped
        .iter()
        .find(|(sig, _)| std::ptr::eq(*sig, selected))
        .map_or("def", |(_, owner)| *owner);
    // If dynamic dispatch matches several classes with different return
    // types, expose `def` rather than guessing a concrete Java type.
    let distinct_returns: Vec<PainlessType> = deduped
        .iter()
        .map(|(sig, _)| sig.return_type.to_type())
        .collect();
    let return_type = if arg_types.iter().any(|ty| matches!(ty, PainlessType::Def))
        && distinct_returns
            .iter()
            .any(|ty| *ty != selected.return_type.to_type())
    {
        PainlessType::Def
    } else {
        selected.return_type.to_type()
    };
    Ok(ResolvedMethod {
        owner: owner.to_owned(),
        name: method.to_owned(),
        arity,
        return_type,
        is_static: selected.is_static,
        extended: false,
    })
}

/// Resolves an allowlisted field on a receiver type.
pub fn resolve_field(
    receiver: &PainlessType,
    field: &str,
) -> Result<ResolvedField, AllowlistError> {
    if matches!(receiver, PainlessType::Array) && field == "length" {
        return Ok(ResolvedField {
            owner: "array".to_owned(),
            name: "length".to_owned(),
            field_type: PainlessType::Int,
            is_static: false,
            writable: false,
            extended: false,
        });
    }
    if matches!(
        receiver,
        PainlessType::Object(name)
            if matches!(
                name.as_str(),
                "Map" | "HashMap" | "LinkedHashMap" | "TreeMap"
            )
    ) {
        return Ok(ResolvedField {
            owner: "Map".to_owned(),
            name: field.to_owned(),
            field_type: PainlessType::Def,
            is_static: false,
            writable: true,
            extended: false,
        });
    }
    let Some(class) = receiver_class_name(receiver) else {
        return Err(AllowlistError::FieldNotAllowed {
            receiver: receiver.name().to_owned(),
            field: field.to_owned(),
        });
    };
    let Some(spec) = allowlist_class(class) else {
        return Err(AllowlistError::ClassNotAllowed(class.to_owned()));
    };
    let compiled = !ext::is_extended_class(spec.name);
    let (sig, extended) = match spec.fields.iter().find(|sig| sig.name == field) {
        Some(sig) => (sig, !compiled),
        None => match ext::field(spec.name, field) {
            Some(sig) => (sig, true),
            None => {
                return Err(AllowlistError::FieldNotAllowed {
                    receiver: spec.name.to_owned(),
                    field: field.to_owned(),
                });
            }
        },
    };
    Ok(ResolvedField {
        owner: spec.name.to_owned(),
        name: sig.name.to_owned(),
        field_type: sig.field_type.to_type(),
        is_static: sig.is_static,
        writable: sig.writable,
        extended,
    })
}

/// Resolves `Class.FIELD`: the canonical class when it has this static field.
#[must_use]
pub fn static_field_owner(class: &str, field: &str) -> Option<&'static str> {
    let spec = allowlist_class(class)?;
    spec.fields
        .iter()
        .find(|sig| sig.name == field)
        .or_else(|| ext::field(spec.name, field))
        .filter(|sig| sig.is_static)
        .map(|_| spec.name)
}

/// Resolves an allowlisted constructor for `type_name` by arity.
pub fn resolve_constructor(
    type_name: &str,
    arity: usize,
    arg_types: &[PainlessType],
) -> Result<ResolvedConstructor, AllowlistError> {
    let Some(canonical) = canonical_class_name(type_name) else {
        return Err(AllowlistError::ClassNotAllowed(type_name.to_owned()));
    };
    let Some(spec) = allowlist_class(canonical) else {
        return Err(AllowlistError::ClassNotAllowed(type_name.to_owned()));
    };
    if arg_types.len() != arity {
        return Err(AllowlistError::ConstructorNotAllowed {
            class: canonical.to_owned(),
            arity,
        });
    }
    let more = ext::class(canonical).map_or(&[][..], |class| class.constructors);
    let extended = ext::is_extended_class(canonical);
    let mut candidates = spec
        .constructors
        .iter()
        .chain(more)
        .filter(|constructor| constructor.arity == arity);
    let mut found = false;
    for constructor in &mut candidates {
        found = true;
        if constructor.params.len() == arg_types.len()
            && constructor
                .params
                .iter()
                .zip(arg_types)
                .all(|(expected, actual)| compatibility_score(*expected, actual).is_some())
        {
            return Ok(ResolvedConstructor {
                owner: canonical.to_owned(),
                arity,
                return_type: type_from_class_name(canonical).unwrap_or(PainlessType::Def),
                extended,
            });
        }
    }
    if found {
        Err(AllowlistError::ConstructorArguments {
            class: canonical.to_owned(),
            arity,
        })
    } else {
        Err(AllowlistError::ConstructorNotAllowed {
            class: canonical.to_owned(),
            arity,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dangerous_classes_are_not_allowlisted() {
        for class in [
            "Class",
            "ClassLoader",
            "Method",
            "Runtime",
            "ProcessBuilder",
            "File",
            "Files",
            "Paths",
            "Socket",
            "URL",
            "Thread",
            "Unsafe",
            "java.lang.reflect.Field",
            "java.lang.Runtime",
        ] {
            assert!(!is_class_allowed(class), "{class} must be rejected");
        }
    }

    #[test]
    fn system_offers_only_the_clocks() {
        assert!(is_class_allowed("System"));
        let spec = ALLOWLIST_CLASSES
            .iter()
            .find(|c| c.name == "System")
            .expect("System");
        let mut names: Vec<_> = spec.methods.iter().map(|m| m.name).collect();
        names.sort_unstable();
        assert_eq!(names, ["currentTimeMillis", "nanoTime"]);
    }

    #[test]
    fn required_classes_are_allowlisted() {
        for class in [
            "String",
            "Math",
            "List",
            "ArrayList",
            "Map",
            "HashMap",
            "Set",
            "HashSet",
            "Collection",
            "Stream",
            "Pattern",
            "Matcher",
            "StringBuilder",
            "CharSequence",
            "Character",
            "Integer",
            "Long",
            "Float",
            "Double",
            "Boolean",
            "Number",
            "Objects",
            "Arrays",
            "Collections",
            "ZonedDateTime",
            "Instant",
            "LocalDate",
            "Duration",
            "ZoneId",
            "DocValues",
            "Field",
            "Score",
            "Debug",
            "BytesRef",
            "GeoPoint",
            "GeoShape",
            "IllegalArgumentException",
            "IllegalStateException",
            "Exception",
        ] {
            assert!(is_class_allowed(class), "{class} must be allowed");
        }
    }

    #[test]
    fn arity_dispatch_resolves_methods() {
        let matcher = PainlessType::Object("Matcher".to_owned());
        assert_eq!(
            resolve_method(&matcher, "namedGroup", 1, &[PainlessType::String])
                .expect("namedGroup")
                .return_type,
            PainlessType::String
        );
        assert_eq!(
            resolve_method(&matcher, "group", 0, &[])
                .expect("group()")
                .return_type,
            PainlessType::String
        );
        assert_eq!(
            resolve_method(&matcher, "group", 1, &[PainlessType::Int])
                .expect("group(0)")
                .return_type,
            PainlessType::String
        );
        assert!(
            resolve_method(
                &matcher,
                "group",
                2,
                &[PainlessType::Int, PainlessType::Int]
            )
            .is_err()
        );
        assert!(resolve_method(&matcher, "getClass", 0, &[]).is_err());
        let string = PainlessType::String;
        assert!(resolve_method(&string, "substring", 1, &[PainlessType::Int]).is_ok());
        assert!(
            resolve_method(
                &string,
                "substring",
                2,
                &[PainlessType::Int, PainlessType::Int]
            )
            .is_ok()
        );
        assert!(resolve_method(&string, "substring", 3, &[]).is_err());
    }
}
