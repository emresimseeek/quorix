//! Rest of the OpenSearch 3.10.1 allowlist, kept as text.
//!
//! Each table holds `class <package>.<Name> : <supertypes>` lines followed by the members of the
//! class: `new(<types>)`, `[static] <type> <name>(<types>)` and `static <type> <FIELD>`. A class
//! that the compiled tables of [`super`] hold as well only lists what is missing there. Scripts
//! that use a member of these tables run in the interpreter only.

use std::collections::HashMap;
use std::sync::LazyLock;

use super::{ALLOWLIST_CLASSES, ClassSpec, ConstructorSig, FieldSig, MethodSig, TypeDesc};

const TABLES: &[&str] = &[
    include_str!("lang.txt"),
    include_str!("time.txt"),
    include_str!("math.txt"),
    include_str!("util.txt"),
];

struct ExtClass {
    spec: ClassSpec,
    package: &'static str,
    supers: Vec<&'static str>,
}

struct Tables {
    classes: HashMap<&'static str, ExtClass>,
    /// Owners and signatures of all methods by name, for receivers without a static type.
    methods: HashMap<&'static str, Vec<(&'static str, MethodSig)>>,
}

static EXT: LazyLock<Tables> = LazyLock::new(load);

/// Interfaces that a lambda or a method reference can stand for.
#[must_use]
pub fn is_functional(name: &str) -> bool {
    matches!(
        name,
        "Function"
            | "BiFunction"
            | "UnaryOperator"
            | "BinaryOperator"
            | "Predicate"
            | "BiPredicate"
            | "Consumer"
            | "BiConsumer"
            | "Supplier"
            | "BooleanSupplier"
            | "IntSupplier"
            | "LongSupplier"
            | "DoubleSupplier"
            | "IntFunction"
            | "LongFunction"
            | "DoubleFunction"
            | "IntPredicate"
            | "LongPredicate"
            | "DoublePredicate"
            | "IntConsumer"
            | "LongConsumer"
            | "DoubleConsumer"
            | "ObjIntConsumer"
            | "ObjLongConsumer"
            | "ObjDoubleConsumer"
            | "IntUnaryOperator"
            | "LongUnaryOperator"
            | "DoubleUnaryOperator"
            | "IntBinaryOperator"
            | "LongBinaryOperator"
            | "DoubleBinaryOperator"
            | "ToIntFunction"
            | "ToLongFunction"
            | "ToDoubleFunction"
            | "ToIntBiFunction"
            | "ToLongBiFunction"
            | "ToDoubleBiFunction"
            | "IntToLongFunction"
            | "IntToDoubleFunction"
            | "LongToIntFunction"
            | "LongToDoubleFunction"
            | "DoubleToIntFunction"
            | "DoubleToLongFunction"
    )
}

fn type_desc(name: &'static str, parameter: bool) -> TypeDesc {
    if name.ends_with("[]") {
        return TypeDesc::Array;
    }
    match name {
        "int" => TypeDesc::Int,
        "long" => TypeDesc::Long,
        "float" => TypeDesc::Float,
        "double" => TypeDesc::Double,
        "boolean" => TypeDesc::Boolean,
        "char" => TypeDesc::Char,
        "byte" => TypeDesc::Byte,
        "short" => TypeDesc::Short,
        "void" => TypeDesc::Void,
        "String" => TypeDesc::String,
        // A lambda can stand for these as well, or a boxed number for a plain one.
        "Comparator" | "TemporalAdjuster" | "TemporalQuery" if parameter => TypeDesc::Def,
        "def" | "Object" | "Integer" | "Long" | "Double" | "Float" | "Short" | "Byte"
        | "Boolean" | "Character" | "Number" | "Comparable" => TypeDesc::Def,
        _ if parameter && is_functional(name) => TypeDesc::Function,
        _ => TypeDesc::Object(name),
    }
}

fn split_types(text: &'static str) -> &'static [TypeDesc] {
    let types: Vec<TypeDesc> = text
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| type_desc(part, true))
        .collect();
    Box::leak(types.into_boxed_slice())
}

fn load() -> Tables {
    let mut classes = HashMap::new();
    let mut methods: HashMap<&'static str, Vec<(&'static str, MethodSig)>> = HashMap::new();
    for table in TABLES {
        for block in table.split("\nclass ").skip(1) {
            let mut lines = block.lines();
            let Some(head) = lines.next() else { continue };
            let (path, supers) = head.split_once(" : ").unwrap_or((head, ""));
            let path = path.trim();
            let split = path
                .char_indices()
                .find(|(_, ch)| ch.is_ascii_uppercase())
                .map_or(0, |(at, _)| at);
            let (package, name) = path.split_at(split);
            let mut constructors = Vec::new();
            let mut fields = Vec::new();
            let mut sigs = Vec::new();
            for line in lines.map(str::trim).filter(|line| !line.is_empty()) {
                let (is_static, line) = match line.strip_prefix("static ") {
                    Some(rest) => (true, rest),
                    None => (false, line),
                };
                let Some((left, params)) = line.split_once('(') else {
                    if let Some((ty, field)) = line.split_once(' ') {
                        fields.push(FieldSig {
                            name: field,
                            field_type: type_desc(ty, false),
                            is_static,
                            writable: false,
                        });
                    }
                    continue;
                };
                let params = split_types(params.trim_end_matches(')'));
                if left == "new" {
                    constructors.push(ConstructorSig {
                        arity: params.len(),
                        params,
                    });
                } else if let Some((ty, method)) = left.split_once(' ') {
                    let sig = MethodSig {
                        name: method,
                        arity: params.len(),
                        return_type: type_desc(ty, false),
                        params,
                        is_static,
                    };
                    sigs.push(sig);
                    methods.entry(method).or_default().push((name, sig));
                }
            }
            classes.insert(
                name,
                ExtClass {
                    spec: ClassSpec {
                        name,
                        constructors: Box::leak(constructors.into_boxed_slice()),
                        fields: Box::leak(fields.into_boxed_slice()),
                        methods: Box::leak(sigs.into_boxed_slice()),
                    },
                    package,
                    supers: supers
                        .split(',')
                        .map(str::trim)
                        .filter(|part| !part.is_empty())
                        .collect(),
                },
            );
        }
    }
    Tables { classes, methods }
}

fn in_base(name: &str) -> bool {
    ALLOWLIST_CLASSES.iter().any(|spec| spec.name == name)
}

/// Canonical name of a class of these tables, given by its simple or its full name.
pub(super) fn canonical(name: &str) -> Option<&'static str> {
    if let Some((found, _)) = EXT.classes.get_key_value(name) {
        return Some(found);
    }
    let split = name.find(|ch: char| ch.is_ascii_uppercase())?;
    let (package, simple) = name.split_at(split);
    let (found, class) = EXT.classes.get_key_value(simple)?;
    (class.package == package).then_some(*found)
}

/// Name of a class with its package.
#[must_use]
pub fn qualified(name: &str) -> Option<String> {
    let class = EXT.classes.get(name)?;
    Some(format!("{}{}", class.package, name.replace('.', "$")))
}

/// Whether only these tables know the class.
#[must_use]
pub fn is_extended_class(name: &str) -> bool {
    !in_base(name) && EXT.classes.contains_key(name)
}

pub(super) fn class(name: &str) -> Option<&'static ClassSpec> {
    EXT.classes.get(name).map(|class| &class.spec)
}

/// The class itself and all its supertypes, nearest first.
fn lineage(name: &str) -> Vec<&str> {
    let mut found = vec![name];
    let mut at = 0;
    while at < found.len() {
        if let Some(class) = EXT.classes.get(found[at]) {
            for parent in &class.supers {
                if !found.contains(parent) {
                    found.push(parent);
                }
            }
        }
        at += 1;
    }
    found
}

/// Whether `actual` is a subtype of `expected`.
#[must_use]
pub fn is_subclass(actual: &str, expected: &str) -> bool {
    lineage(actual).contains(&expected)
}

/// Signatures of `method` on the class and its supertypes, compiled tables of supertypes included.
pub(super) fn methods_of(class: &str, method: &str, arity: usize) -> Vec<&'static MethodSig> {
    let mut found: Vec<&'static MethodSig> = Vec::new();
    for owner in lineage(class) {
        let ext = EXT.classes.get(owner).map(|class| class.spec.methods);
        let base = ALLOWLIST_CLASSES
            .iter()
            .find(|spec| spec.name == owner)
            .map(|spec| spec.methods);
        for sig in ext.into_iter().chain(base).flatten() {
            if sig.name == method && sig.arity == arity {
                found.push(sig);
            }
        }
    }
    if found.is_empty() {
        found.extend(object_methods(class).filter(|sig| sig.name == method && sig.arity == arity));
    }
    found
}

const COMPARE: MethodSig = MethodSig {
    name: "compareTo",
    arity: 1,
    return_type: TypeDesc::Int,
    params: &[TypeDesc::Def],
    is_static: false,
};

/// Methods of `java.lang.Enum`.
const ENUM_METHODS: &[MethodSig] = &[
    MethodSig {
        name: "name",
        arity: 0,
        return_type: TypeDesc::String,
        params: &[],
        is_static: false,
    },
    MethodSig {
        name: "ordinal",
        arity: 0,
        return_type: TypeDesc::Int,
        params: &[],
        is_static: false,
    },
    COMPARE,
];

/// Methods that the class has from `Object`, `Enum` or `Comparable`.
fn object_methods(class: &str) -> impl Iterator<Item = &'static MethodSig> {
    let known = EXT.classes.contains_key(class);
    let object = ALLOWLIST_CLASSES
        .iter()
        .find(|spec| known && spec.name == "Object")
        .map_or(&[][..], |spec| spec.methods);
    let own = EXT
        .classes
        .get(class)
        .map_or(&[][..], |class| class.spec.methods);
    let base = ALLOWLIST_CLASSES
        .iter()
        .find(|spec| spec.name == class)
        .map_or(&[][..], |spec| spec.methods);
    let is_enum = known
        && own
            .iter()
            .chain(base)
            .any(|sig| sig.name == "values" && sig.is_static && sig.arity == 0);
    let more: &'static [MethodSig] = if is_enum {
        ENUM_METHODS
    } else if known && lineage(class).contains(&"Comparable") {
        std::slice::from_ref(&ENUM_METHODS[2])
    } else {
        &[]
    };
    object.iter().chain(more)
}

/// Whether the class or a supertype has a method of this name.
#[must_use]
pub fn has_method(class: &str, method: &str) -> bool {
    lineage(class).into_iter().any(|owner| {
        let ext = EXT.classes.get(owner).map(|class| class.spec.methods);
        let base = ALLOWLIST_CLASSES
            .iter()
            .find(|spec| spec.name == owner)
            .map(|spec| spec.methods);
        ext.into_iter()
            .chain(base)
            .flatten()
            .any(|sig| sig.name == method)
    })
}

/// Whether any class of these tables has a method of this name.
#[must_use]
pub fn any_method(method: &str) -> bool {
    EXT.methods.contains_key(method)
}

/// Field of the class or of a supertype.
pub(super) fn field(class: &str, name: &str) -> Option<&'static FieldSig> {
    lineage(class).into_iter().find_map(|owner| {
        EXT.classes
            .get(owner)?
            .spec
            .fields
            .iter()
            .find(|sig| sig.name == name)
    })
}

/// Methods of this name and arity on any class of these tables.
pub(super) fn methods_named(
    method: &str,
    arity: usize,
) -> impl Iterator<Item = &'static (&'static str, MethodSig)> {
    EXT.methods
        .get(method)
        .into_iter()
        .flatten()
        .filter(move |(_, sig)| sig.arity == arity)
}
