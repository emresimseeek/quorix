//! Members of the text tables of the allowlist (`allowlist/*.txt`).
//!
//! Only programs that the type checker marked as `extended` come here. Values without a
//! [`DefValue`] form are kept in [`ScriptArena::natives`] and referred to by index, so that lists,
//! maps and lambdas can hold them.

use super::*;

/// Value that only extended scripts can make.
#[derive(Clone)]
#[allow(private_interfaces)]
pub(crate) enum Native {
    /// A register value that a list, a map or a lambda had to keep.
    Boxed(RegValue),
    Function(NativeFunction),
    Random(super::util::JavaRandom),
    Bits(super::util::Bits),
    Tokens(super::util::Tokens),
    Joiner(super::util::Joiner),
    Stats(super::util::Stats),
    StreamBuilder(Vec<DefValue>),
    Uuid(u64, u64),
    Codec(super::util::Codec),
    Locale(super::util::Locale),
    Decimal(crate::stdlib_big::BigDecimal),
    Integer(crate::stdlib_big::BigInt),
    MathContext(crate::stdlib_big::MathContext),
    /// Constant of an enum class: class name and constant name.
    Constant(&'static str, &'static str),
    Temporal(super::temporal::Temporal),
    Adjuster(super::temporal::Adjuster),
    Formatter(super::temporal::Formatter),
    NumberFormat(Box<super::text::NumberFormat>),
    Symbols(Box<super::text::Symbols>),
    DateFormat(Box<super::text::DateFormat>),
    /// A boxed Java `char` (`Character`), refused by xcontent serialization as in OpenSearch.
    Char(u16),
    Date(i64),
    Calendar(Box<super::text::Calendar>),
    TimeZone(crate::stdlib_time::ZoneId),
}

impl std::fmt::Debug for Native {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.class_name())
    }
}

/// Function objects that the library builds out of others.
#[derive(Clone, Copy)]
pub(crate) enum NativeFunction {
    Identity,
    /// Passes the result of the first function to the second.
    Chain(DefValue, DefValue),
    /// Calls both functions with the same arguments.
    Both(DefValue, DefValue),
    Not(DefValue),
    And(DefValue, DefValue),
    Or(DefValue, DefValue),
    EqualTo(DefValue),
    /// Whether a pattern is found in a text.
    Finds(DefValue),
    /// The smaller (or, when set, the greater) of two values by a comparator.
    Pick(DefValue, bool),
}

/// What a list or map of the arena is beyond an `ArrayList` or a `HashMap`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Kind {
    pub(super) class: &'static str,
    /// Comparator of a sorted collection, null for the natural order.
    pub(super) order: DefValue,
    /// Whether methods that change it are refused.
    pub(super) fixed: bool,
}

impl Kind {
    /// Entry of a map, kept as a list of two items.
    pub(super) const ENTRY: Self = Self::new("Map.Entry");

    pub(super) const fn new(class: &'static str) -> Self {
        Self {
            class,
            order: DefValue::null(),
            fixed: false,
        }
    }

    /// A list or a set that a script cannot change.
    pub(super) const fn fixed(set: bool) -> Self {
        Self {
            class: if set { "Set" } else { "ArrayList" },
            order: DefValue::null(),
            fixed: true,
        }
    }

    pub(super) fn sorted(self) -> bool {
        matches!(self.class, "TreeMap" | "TreeSet")
    }
}

impl Native {
    pub(crate) fn class_name(&self) -> &'static str {
        match self {
            Self::Boxed(value) => match value {
                RegValue::Time(time) => time.type_name(),
                RegValue::Optional(_) => "Optional",
                RegValue::Stream(_) => "Stream",
                RegValue::Iter(_) => "Iterator",
                RegValue::Matcher(_) => "Matcher",
                RegValue::Pattern(_) => "Pattern",
                RegValue::Comparator(_) => "Comparator",
                RegValue::Collector(_) => "Collector",
                RegValue::Builder(_) => "StringBuilder",
                RegValue::GeoPoint(_) => "GeoPoint",
                RegValue::BytesRef(_) => "BytesRef",
                RegValue::UnsignedLong(_) => "BigInteger",
                RegValue::Exception { .. } => "Exception",
                _ => "Object",
            },
            Self::Function(_) => "Function",
            Self::Random(_) => "Random",
            Self::Bits(_) => "BitSet",
            Self::Tokens(_) => "StringTokenizer",
            Self::Joiner(_) => "StringJoiner",
            Self::Stats(stats) => stats.class_name(),
            Self::StreamBuilder(_) => "Stream.Builder",
            Self::Uuid(..) => "UUID",
            Self::Codec(codec) => codec.class_name(),
            Self::Locale(_) => "Locale",
            Self::Decimal(_) => "BigDecimal",
            Self::Integer(_) => "BigInteger",
            Self::MathContext(_) => "MathContext",
            Self::Constant(class, _) => class,
            Self::Temporal(value) => value.class_name(),
            Self::Adjuster(_) => "TemporalAdjuster",
            Self::Formatter(_) => "DateTimeFormatter",
            Self::NumberFormat(_) => "DecimalFormat",
            Self::Symbols(_) => "DecimalFormatSymbols",
            Self::DateFormat(_) => "SimpleDateFormat",
            Self::Char(_) => "Character",
            Self::Date(_) => "Date",
            Self::Calendar(_) => "GregorianCalendar",
            Self::TimeZone(_) => "TimeZone",
        }
    }

    /// `equals` of two objects.
    pub(crate) fn same(&self, other: &Self, arena: &ScriptArena) -> bool {
        match (self, other) {
            (Self::Boxed(RegValue::Time(a)), Self::Boxed(RegValue::Time(b))) => {
                a.type_name() == b.type_name() && a.to_text() == b.to_text()
            }
            (Self::Boxed(RegValue::Optional(a)), Self::Boxed(RegValue::Optional(b))) => {
                match (a, b) {
                    (Some(a), Some(b)) => a.structural_eq(b, arena),
                    (None, None) => true,
                    _ => false,
                }
            }
            (Self::Boxed(RegValue::UnsignedLong(a)), Self::Boxed(RegValue::UnsignedLong(b))) => {
                a == b
            }
            (Self::Boxed(RegValue::UnsignedLong(a)), Self::Integer(b))
            | (Self::Integer(b), Self::Boxed(RegValue::UnsignedLong(a))) => {
                *b == crate::stdlib_big::BigInt::from(*a)
            }
            (Self::Boxed(RegValue::GeoPoint(a)), Self::Boxed(RegValue::GeoPoint(b))) => a == b,
            (Self::Boxed(RegValue::BytesRef(a)), Self::Boxed(RegValue::BytesRef(b))) => a == b,
            (Self::Char(a), Self::Char(b)) => a == b,
            (Self::Boxed(RegValue::Builder(a)), Self::Boxed(RegValue::Builder(b)))
            | (Self::Boxed(RegValue::Iter(a)), Self::Boxed(RegValue::Iter(b)))
            | (Self::Boxed(RegValue::Matcher(a)), Self::Boxed(RegValue::Matcher(b))) => a == b,
            (Self::Uuid(a, b), Self::Uuid(c, d)) => a == c && b == d,
            (Self::Bits(a), Self::Bits(b)) => a == b,
            (Self::Locale(a), Self::Locale(b)) => a == b,
            (Self::Decimal(a), Self::Decimal(b)) => a == b,
            (Self::Integer(a), Self::Integer(b)) => a == b,
            (Self::MathContext(a), Self::MathContext(b)) => a == b,
            (Self::Constant(a, b), Self::Constant(c, d)) => a == c && b == d,
            (Self::Temporal(a), Self::Temporal(b)) => a == b,
            (Self::Boxed(RegValue::Time(a)), Self::Temporal(b))
            | (Self::Temporal(b), Self::Boxed(RegValue::Time(a))) => {
                super::temporal::Temporal::from_time(a).is_some_and(|a| a == *b)
            }
            (Self::Date(a), Self::Date(b)) => a == b,
            (Self::TimeZone(a), Self::TimeZone(b)) => a.id() == b.id(),
            _ => false,
        }
    }
}

pub(super) fn java_error(kind: &'static str, message: impl Into<String>) -> ScriptError {
    ScriptError::Java {
        kind,
        message: message.into(),
    }
}

pub(super) fn illegal(message: impl Into<String>) -> ScriptError {
    ScriptError::IllegalArgumentMessage(message.into())
}

/// Refusal of a returned value that a response cannot hold.
pub(super) fn not_shown(class: &str) -> ScriptError {
    let class = match class {
        "ZoneId" => "java.time.ZoneRegion".to_owned(),
        "TimeZone" => "sun.util.calendar.ZoneInfo".to_owned(),
        other => java_class_name(other),
    };
    illegal(format!(
        "cannot write xcontent for unknown value of type class {class}"
    ))
}

fn no_element(message: &str) -> ScriptError {
    java_error("no_such_element_exception", message)
}

fn missing_path(path: &str) -> ScriptError {
    illegal(format!("Could not find value at path [{path}]"))
}

pub(super) type Found = Result<Option<RegValue>, ScriptError>;

impl Executor<'_, '_> {
    /// Keeps `native` in the arena.
    pub(super) fn native(&mut self, native: Native) -> Result<RegValue, ScriptError> {
        self.arena.charge_native(size_of::<Native>())?;
        let index = self.arena.natives.len();
        self.arena.natives.push(native);
        Ok(RegValue::Def(DefValue::from_object(index as u32)))
    }

    pub(super) fn native_of(&self, value: &RegValue) -> Option<&Native> {
        match value {
            RegValue::Def(def) => self.arena.native(*def),
            _ => None,
        }
    }

    pub(super) fn native_mut(&mut self, value: &RegValue) -> Option<&mut Native> {
        match value {
            RegValue::Def(def) => {
                let index = def.as_object()?;
                self.arena.natives.get_mut(index as usize)
            }
            _ => None,
        }
    }

    /// [`box_value`] for scripts that may keep any value in a list, a map or a lambda.
    pub(super) fn boxed(&mut self, value: RegValue) -> Result<DefValue, ScriptError> {
        match value {
            RegValue::Def(_)
            | RegValue::Null
            | RegValue::Bool(_)
            | RegValue::I32(_)
            | RegValue::I64(_)
            | RegValue::F32(_)
            | RegValue::F64(_) => box_value(value),
            RegValue::DocRoot | RegValue::DocField(_) => {
                if !self.program.extended {
                    return Err(ScriptError::TypeError);
                }
                let items = self.iter_items(value)?;
                let mut list = Vec::with_capacity(items.len());
                for item in items {
                    list.push(self.boxed(item)?);
                }
                box_value(self.list_from_items(list)?)
            }
            other if self.program.extended => {
                let kept = self.native(Native::Boxed(other))?;
                box_value(kept)
            }
            _ => Err(ScriptError::TypeError),
        }
    }

    /// The register value behind a boxed one.
    pub(super) fn unboxed(&self, value: &RegValue) -> RegValue {
        match self.native_of(value) {
            Some(Native::Boxed(inner)) => inner.clone(),
            _ => value.clone(),
        }
    }

    pub(super) fn call(
        &mut self,
        function: &RegValue,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        self.spend_fuel()?;
        let function = self.boxed(function.clone())?;
        self.invoke_closure(function, args)
    }

    pub(super) fn test(
        &mut self,
        function: &RegValue,
        args: &[RegValue],
    ) -> Result<bool, ScriptError> {
        let result = self.call(function, args)?;
        self.to_bool(&result)
    }

    /// Calls a function object that the library made.
    pub(super) fn call_native(
        &mut self,
        function: DefValue,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        if self.native_call_depth >= MAX_NATIVE_CALL_DEPTH {
            return Err(ScriptError::CallDepthExceeded);
        }
        let native = self
            .arena
            .native(function)
            .cloned()
            .ok_or(ScriptError::TypeError)?;
        self.native_call_depth += 1;
        let result = self.call_native_inner(&native, args);
        self.native_call_depth -= 1;
        result
    }

    fn call_native_inner(
        &mut self,
        native: &Native,
        args: &[RegValue],
    ) -> Result<RegValue, ScriptError> {
        let function = match native {
            Native::Function(function) => *function,
            Native::Boxed(RegValue::Comparator(cmp)) => {
                let left = self.boxed(arg_at(args, 0)?.clone())?;
                let right = self.boxed(arg_at(args, 1)?.clone())?;
                return Ok(RegValue::I32(self.eval_comparator(cmp, left, right)? as i32));
            }
            _ => return Err(ScriptError::TypeError),
        };
        match function {
            NativeFunction::Identity => arg_at(args, 0).cloned(),
            NativeFunction::Chain(first, second) => {
                let value = self.invoke_closure(first, args)?;
                self.invoke_closure(second, &[value])
            }
            NativeFunction::Both(first, second) => {
                self.invoke_closure(first, args)?;
                self.invoke_closure(second, args)
            }
            NativeFunction::Not(inner) => {
                let value = self.invoke_closure(inner, args)?;
                Ok(RegValue::Bool(!self.to_bool(&value)?))
            }
            NativeFunction::And(first, second) => {
                let value = self.invoke_closure(first, args)?;
                if !self.to_bool(&value)? {
                    return Ok(RegValue::Bool(false));
                }
                self.invoke_closure(second, args)
            }
            NativeFunction::Or(first, second) => {
                let value = self.invoke_closure(first, args)?;
                if self.to_bool(&value)? {
                    return Ok(RegValue::Bool(true));
                }
                self.invoke_closure(second, args)
            }
            NativeFunction::EqualTo(expected) => {
                let value = self.boxed(arg_at(args, 0)?.clone())?;
                Ok(RegValue::Bool(expected.structural_eq(&value, self.arena)))
            }
            NativeFunction::Finds(pattern) => {
                let RegValue::Pattern(pattern) = self.unboxed(&from_def(pattern)) else {
                    return Err(ScriptError::IllegalState);
                };
                let text = self.text_arg(args, 0)?;
                let mut state = MatcherState::new(pattern, text);
                self.find_next(&mut state).map(RegValue::Bool)
            }
            NativeFunction::Pick(order, greater) => {
                let left = self.boxed(arg_at(args, 0)?.clone())?;
                let right = self.boxed(arg_at(args, 1)?.clone())?;
                let ordering = self.compare_by(order, left, right)?;
                let keep_left = if greater {
                    ordering != Ordering::Less
                } else {
                    ordering != Ordering::Greater
                };
                Ok(from_def(if keep_left { left } else { right }))
            }
        }
    }

    pub(super) fn is_constant(&self, value: &RegValue) -> bool {
        matches!(
            self.native_of(value),
            Some(Native::Constant(..) | Native::Temporal(_))
        )
    }

    /// The value as an object when it, or its boxed form, is one.
    pub(super) fn object_form(&self, value: &RegValue) -> Option<Native> {
        if !self.program.extended {
            return None;
        }
        match value {
            RegValue::Def(_) => self.native_of(value).cloned(),
            RegValue::Time(_)
            | RegValue::Optional(_)
            | RegValue::UnsignedLong(_)
            | RegValue::GeoPoint(_)
            | RegValue::BytesRef(_)
            | RegValue::Builder(_)
            | RegValue::Iter(_)
            | RegValue::Matcher(_) => Some(Native::Boxed(value.clone())),
            _ => None,
        }
    }

    /// Replaces the objects that would leave the script by what a response can hold.
    pub(super) fn finish_extended(&mut self, value: RegValue) -> Result<RegValue, ScriptError> {
        if self.arena.natives.is_empty() {
            return Ok(value);
        }
        for root in [self.inputs.ctx, self.inputs.state].into_iter().flatten() {
            self.export(root, 0)?;
        }
        for at in 0..self.emitted.len() {
            self.emitted[at] = self.export(self.emitted[at], 0)?;
        }
        Ok(self.unboxed(&value))
    }

    pub(super) fn extended_new(&mut self, class: &str, args: &[RegValue]) -> Found {
        if let Some(value) = self.new_collection(class, args)? {
            return Ok(Some(value));
        }
        if let Some(value) = self.new_big(class, args)? {
            return Ok(Some(value));
        }
        if let Some(value) = self.new_text(class, args)? {
            return Ok(Some(value));
        }
        if let Some(value) = self.new_native(class, args)? {
            return Ok(Some(value));
        }
        if class == "StringBuffer" {
            return self.new_object("StringBuilder", args).map(Some);
        }
        if crate::runtime_error::java_kind(class).is_some() {
            let message = match args.first() {
                Some(message) => self.stringify(message)?,
                None => String::new(),
            };
            return Ok(Some(RegValue::Exception {
                kind: class.to_owned(),
                message,
            }));
        }
        Ok(None)
    }

    pub(super) fn extended_instance_of(&self, value: &RegValue, class: &str) -> Option<bool> {
        let own = match value {
            RegValue::Def(def) => match self.kind_of(*def) {
                Some(kind) => kind.class.to_owned(),
                None => match self.arena.native(*def)? {
                    Native::Boxed(inner) => return Some(self.instance_of(inner, class)),
                    native => native.class_name().to_owned(),
                },
            },
            RegValue::Time(time) => time.type_name().to_owned(),
            _ => return None,
        };
        Some(class == "Object" || crate::allowlist::ext::is_subclass(&own, class))
    }

    /// Compares by `order`, or by the natural order when it is null.
    pub(super) fn compare_by(
        &mut self,
        order: DefValue,
        left: DefValue,
        right: DefValue,
    ) -> Result<Ordering, ScriptError> {
        if order.is_null() {
            return self.natural_order(left, right);
        }
        let cmp = self.as_comparator(&from_def(order))?;
        self.eval_comparator(&cmp, left, right)
    }

    pub(super) fn natural_order(
        &mut self,
        left: DefValue,
        right: DefValue,
    ) -> Result<Ordering, ScriptError> {
        if left.as_object().is_none() && right.as_object().is_none() {
            return crate::stdlib_collections::compare_def_values(&left, &right, self.arena);
        }
        let result = self.invoke_method(
            &call_site("Comparable", "compareTo", 1),
            from_def(left),
            &[from_def(right)],
        )?;
        Ok(self.to_i32(&result)?.cmp(&0))
    }

    pub(super) fn text_arg(&self, args: &[RegValue], at: usize) -> Result<String, ScriptError> {
        let value = self.unboxed(arg_at(args, at)?);
        self.exact_string(&value)
    }

    pub(super) fn int_arg(&self, args: &[RegValue], at: usize) -> Result<i32, ScriptError> {
        self.to_i32(arg_at(args, at)?)
    }

    pub(super) fn long_arg(&self, args: &[RegValue], at: usize) -> Result<i64, ScriptError> {
        self.to_i64(arg_at(args, at)?)
    }

    pub(super) fn boxed_items(&mut self, source: &RegValue) -> Result<Vec<DefValue>, ScriptError> {
        let source = self.unboxed(source);
        let items = self.iter_items(source)?;
        self.arena
            .charge_native(items.len().saturating_mul(size_of::<DefValue>()))?;
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            self.spend_fuel()?;
            out.push(self.boxed(item)?);
        }
        Ok(out)
    }

    pub(super) fn pair(&mut self, key: DefValue, value: DefValue) -> Result<DefValue, ScriptError> {
        let pair = self.list_from_items([key, value])?;
        box_value(self.with_kind(pair, Kind::ENTRY)?)
    }

    pub(super) fn map_from(
        &mut self,
        entries: impl IntoIterator<Item = (DefValue, DefValue)>,
    ) -> Result<RegValue, ScriptError> {
        let map = self.arena.alloc_map()?;
        let handle = map.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        for (key, value) in entries {
            self.arena.map_insert(handle, key, value)?;
        }
        Ok(from_def(map))
    }

    pub(super) fn kind_of(&self, value: DefValue) -> Option<Kind> {
        if self.arena.kinds.is_empty() {
            return None;
        }
        self.arena.kinds.get(&value.payload).copied()
    }

    pub(super) fn is_entry(&self, value: DefValue) -> bool {
        self.kind_of(value)
            .is_some_and(|kind| kind.class == Kind::ENTRY.class)
    }

    pub(super) fn with_kind(
        &mut self,
        value: RegValue,
        kind: Kind,
    ) -> Result<RegValue, ScriptError> {
        if let RegValue::Def(def) = &value {
            self.arena
                .charge_native(size_of::<Kind>() + size_of::<u64>())?;
            self.arena.kinds.insert(def.payload, kind);
        }
        Ok(value)
    }

    /// Runs a method of an extended script; `None` leaves the call to the methods that every
    /// script has.
    pub(super) fn extended_method(
        &mut self,
        site: &CallSite,
        receiver: &RegValue,
        args: &[RegValue],
    ) -> Found {
        if args
            .iter()
            .any(|arg| matches!(self.native_of(arg), Some(Native::Boxed(_))))
        {
            let args: Vec<RegValue> = args.iter().map(|arg| self.unboxed(arg)).collect();
            return self.invoke_method(site, receiver.clone(), &args).map(Some);
        }
        if let Some(Native::Boxed(inner)) = self.native_of(receiver) {
            let inner = inner.clone();
            return self.invoke_method(site, inner, args).map(Some);
        }
        let method = site.method.as_str();
        match (method, args.len()) {
            ("compareTo", 1) if matches!(receiver, RegValue::Bool(_)) => {
                let own = self.to_bool(receiver)?;
                let other = self.to_bool(&args[0])?;
                return Ok(Some(RegValue::I32(own.cmp(&other) as i32)));
            }
            _ => {}
        }
        match receiver {
            RegValue::Def(def) => match def.tag() {
                ValueTag::Str => self.extended_text(method, receiver, args),
                ValueTag::List => {
                    if let Some(kind) = self.kind_of(*def)
                        && let Some(value) = self.kind_method(kind, site, *def, args)?
                    {
                        return Ok(Some(value));
                    }
                    if let Some(value) = self.entry_method(&site.owner, method, *def, args)? {
                        return Ok(Some(value));
                    }
                    self.extended_list(method, *def, args)
                }
                ValueTag::Map => {
                    if let Some(kind) = self.kind_of(*def)
                        && kind.class == "TreeMap"
                        && let Some(value) = self.tree_map_method(kind, method, *def, args)?
                    {
                        return Ok(Some(value));
                    }
                    self.extended_map(method, *def, args)
                }
                ValueTag::Function => self.function_method(&site.owner, method, *def, args),
                ValueTag::Object => self.native_method(site, receiver, args),
                ValueTag::Bool if method == "compareTo" => {
                    let own = self.to_bool(receiver)?;
                    let other = self.to_bool(arg_at(args, 0)?)?;
                    Ok(Some(RegValue::I32(own.cmp(&other) as i32)))
                }
                _ => Ok(None),
            },
            RegValue::Builder(id) => self.extended_builder(method, *id, args),
            RegValue::Pattern(pattern) => {
                let pattern = Arc::clone(pattern);
                self.extended_pattern(method, &pattern, args)
            }
            RegValue::Matcher(id) => self.extended_matcher(method, *id, args),
            RegValue::Iter(id) => self.extended_iterator(method, *id, args),
            RegValue::Stream(items) => self.extended_stream(site, items, args),
            RegValue::Optional(value) => self.extended_optional(method, *value, args),
            RegValue::Comparator(_) => match method {
                "thenComparing" if args.len() == 2 => {
                    let key = self.boxed(args[0].clone())?;
                    let order = self.as_comparator(&args[1])?;
                    let RegValue::Comparator(first) = receiver else {
                        return Ok(None);
                    };
                    let second = ComparatorState::Keyed(key, Box::new(order));
                    if first.parts().saturating_add(second.parts()) >= MAX_COMPARATOR_PARTS {
                        return Err(illegal(format!(
                            "comparator consists of more than {MAX_COMPARATOR_PARTS} parts"
                        )));
                    }
                    Ok(Some(RegValue::Comparator(Box::new(
                        ComparatorState::ThenComparing(first.clone(), Box::new(second)),
                    ))))
                }
                _ => Ok(None),
            },
            RegValue::Time(_) => self.temporal_of_time(site, receiver, args),
            RegValue::UnsignedLong(value) => {
                let big = self.native(Native::Integer((*value).into()))?;
                self.native_method(site, &big, args)
            }
            RegValue::Exception { message, .. } if method == "getErrorOffset" => {
                let _ = message;
                Ok(Some(RegValue::I32(0)))
            }
            _ => Ok(None),
        }
    }

    /// Methods of values that live in [`ScriptArena::natives`].
    fn native_method(&mut self, site: &CallSite, receiver: &RegValue, args: &[RegValue]) -> Found {
        let Some(native) = self.native_of(receiver).cloned() else {
            return Ok(None);
        };
        let method = site.method.as_str();
        let found = match &native {
            Native::Boxed(_) => None,
            Native::Function(_) => {
                let RegValue::Def(def) = receiver else {
                    return Ok(None);
                };
                match self.function_method(&site.owner, method, *def, args)? {
                    Some(value) => Some(value),
                    None => Some(self.invoke_closure(*def, args)?),
                }
            }
            Native::Decimal(value) => self.decimal_method(value, method, args)?,
            Native::Integer(value) => self.big_method(value, method, args)?,
            Native::MathContext(value) => self.math_context_method(*value, method)?,
            Native::Constant(class, name) => self.constant_method(class, name, method, args)?,
            Native::Temporal(value) => self.temporal_method(value, method, args)?,
            Native::Adjuster(adjuster) => match method {
                "adjustInto" => Some(self.adjust(*adjuster, arg_at(args, 0)?)?),
                _ => None,
            },
            Native::Formatter(formatter) => self.formatter_method(formatter, method, args)?,
            Native::NumberFormat(format) => {
                self.number_format_method(receiver, format, method, args)?
            }
            Native::Symbols(symbols) => self.symbols_method(receiver, symbols, method, args)?,
            Native::DateFormat(format) => {
                self.date_format_method(receiver, format, method, args)?
            }
            Native::Date(millis) => self.date_method(receiver, *millis, method, args)?,
            Native::Char(code) => match method {
                "charValue" => Some(receiver.clone()),
                "intValue" => Some(RegValue::I32(i32::from(*code))),
                "toString" => {
                    let s = char::from_u32(u32::from(*code))
                        .map_or_else(String::new, |c| c.to_string());
                    Some(self.alloc_str_value(&s)?)
                }
                _ => None,
            },
            Native::Calendar(calendar) => self.calendar_method(receiver, calendar, method, args)?,
            Native::TimeZone(zone) => self.time_zone_method(zone, method, args)?,
            _ => self.util_method(receiver, &native, method, args)?,
        };
        match found {
            Some(value) => Ok(Some(value)),
            None => Err(illegal(format!(
                "dynamic method [{}, {method}/{}] not found",
                java_class_name(native.class_name()),
                args.len()
            ))),
        }
    }

    pub(super) fn extended_static(
        &mut self,
        owner: &str,
        method: &str,
        args: &[RegValue],
    ) -> Found {
        let unboxed: Vec<RegValue>;
        let args = if args
            .iter()
            .any(|arg| matches!(self.native_of(arg), Some(Native::Boxed(_))))
        {
            unboxed = args.iter().map(|arg| self.unboxed(arg)).collect();
            &unboxed
        } else {
            args
        };
        if let Some(value) = self.lang_static(owner, method, args)? {
            return Ok(Some(value));
        }
        if let Some(value) = self.collections_static(owner, method, args)? {
            return Ok(Some(value));
        }
        if let Some(value) = self.util_static(owner, method, args)? {
            return Ok(Some(value));
        }
        if let Some(value) = self.big_static(owner, method, args)? {
            return Ok(Some(value));
        }
        if let Some(value) = self.temporal_static(owner, method, args)? {
            return Ok(Some(value));
        }
        self.text_static(owner, method, args)
    }

    pub(super) fn extended_field(&mut self, owner: &str, field: &str) -> Found {
        if let Some(value) = self.lang_field(owner, field) {
            return Ok(Some(value));
        }
        match (owner, field) {
            ("Collections", "EMPTY_LIST") => {
                return self.list_from_items([]).map(Some);
            }
            ("Collections", "EMPTY_SET") => {
                let list = self.list_from_items([])?;
                return self.with_kind(list, Kind::new("Set")).map(Some);
            }
            ("Collections", "EMPTY_MAP") => return self.map_from([]).map(Some),
            ("ZoneId", "SHORT_IDS") => {
                let mut entries = Vec::with_capacity(super::temporal::SHORT_IDS.len());
                for (short, long) in super::temporal::SHORT_IDS {
                    entries.push((self.arena.alloc_str(short)?, self.arena.alloc_str(long)?));
                }
                return self.map_from(entries).map(Some);
            }
            _ => {}
        }
        if let Some(native) = super::big::constant(owner, field)
            .or_else(|| super::temporal::constant(owner, field))
            .or_else(|| super::text::constant(owner, field))
            .or_else(|| super::util::constant(owner, field))
        {
            return self.native(native).map(Some);
        }
        if let Some(value) = super::text::number_constant(owner, field) {
            return Ok(Some(RegValue::I32(value)));
        }
        Ok(None)
    }

    /// Fields that a `def` receiver has beyond those of every script: the length of an array, an
    /// element of a list by its number and the getters of any object.
    pub(super) fn extended_member(&mut self, object: &RegValue, name: &str) -> Found {
        if let RegValue::Def(def) = object {
            if def.tag() == ValueTag::Map {
                return Ok(None);
            }
            if def.tag() == ValueTag::List {
                let handle = def.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                if name == "length" {
                    let len = self
                        .arena
                        .list_len(handle)
                        .ok_or(ScriptError::IllegalState)?;
                    return Ok(Some(RegValue::I32(len as i32)));
                }
                if let Ok(index) = name.parse::<u32>() {
                    return self
                        .arena
                        .list_get(handle, index)
                        .map(|value| Some(from_def(value)))
                        .ok_or(ScriptError::IndexOutOfBounds);
                }
                if matches!(name, "key" | "value") {
                    return Ok(None);
                }
            }
        }
        if matches!(object, RegValue::DocRoot | RegValue::DocField(_)) {
            return Ok(None);
        }
        let mut rest = name.chars();
        let Some(first) = rest.next() else {
            return Ok(None);
        };
        let tail: String = first.to_uppercase().chain(rest).collect();
        let getter = call_site("", &format!("get{tail}"), 0);
        match self.invoke_method(&getter, object.clone(), &[]) {
            Err(ScriptError::IllegalArgumentMessage(message))
                if message.starts_with("unsupported ")
                    || message.starts_with("dynamic method ") =>
            {
                let getter = call_site("", &format!("is{tail}"), 0);
                self.invoke_method(&getter, object.clone(), &[]).map(Some)
            }
            other => other.map(Some),
        }
    }

    /// `String.valueOf` of an object of the arena.
    pub(super) fn native_text(&self, native: &Native) -> Result<String, ScriptError> {
        Ok(match native {
            Native::Boxed(value) => self.stringify(value)?,
            Native::Decimal(value) => value.to_string(),
            Native::Integer(value) => value.to_string(),
            Native::MathContext(value) => value.to_string(),
            Native::Constant(class, name) => super::temporal::constant_text(class, name),
            Native::Temporal(value) => value.to_string(),
            Native::Uuid(high, low) => super::util::uuid_text(*high, *low),
            Native::Bits(bits) => bits.to_string(),
            Native::Joiner(joiner) => joiner.text(),
            Native::Stats(stats) => stats.to_string(),
            Native::Locale(locale) => locale.to_string(),
            Native::Date(millis) => super::text::date_text(*millis),
            Native::Formatter(formatter) => formatter.to_string(),
            other => format!("{}@0", java_class_name(other.class_name())),
        })
    }

    pub(super) fn native_hash(&self, native: &Native) -> Result<i32, ScriptError> {
        Ok(match native {
            Native::Boxed(value) => match value {
                RegValue::Optional(Some(inner)) => self.hash_walked(&from_def(*inner))?,
                RegValue::Optional(None) => 0,
                RegValue::Iter(id) | RegValue::Matcher(id) => *id as i32,
                RegValue::Stream(_) | RegValue::Comparator(_) | RegValue::Collector(_) => 1,
                other => self.hash_walked(other)?,
            },
            Native::Decimal(value) => value.hash_code(),
            Native::Integer(value) => crate::stdlib_big::hash_int(value),
            Native::Uuid(high, low) => {
                let mixed = high ^ low;
                ((mixed >> 32) as i32) ^ (mixed as i32)
            }
            Native::Bits(bits) => bits.hash_code(),
            Native::Date(millis) => (*millis as i32) ^ ((*millis >> 32) as i32),
            Native::Temporal(value) => value.hash_code(),
            other => java_text_hash(&self.native_text(other)?),
        })
    }

    /// Turns the objects inside a result into what a response can show.
    pub(super) fn export(&mut self, value: DefValue, depth: u32) -> Result<DefValue, ScriptError> {
        if self.arena.natives.is_empty() {
            return Ok(value);
        }
        if depth > 64 {
            return Err(illegal("Iterable object is self-referencing itself"));
        }
        match value.tag() {
            ValueTag::Object => {
                let native = self
                    .arena
                    .native(value)
                    .cloned()
                    .ok_or(ScriptError::IllegalState)?;
                // Leave `Character` objects in place so `check_walkable` rejects them as
                // `illegal_argument_exception` during xcontent serialization (matches OpenSearch).
                if matches!(native, Native::Char(_)) {
                    return Ok(value);
                }
                self.export_native(&native, depth)
            }
            ValueTag::List => {
                let handle = value.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                for (index, item) in self.list_items(handle)?.into_iter().enumerate() {
                    self.spend_fuel()?;
                    let shown = self.export(item, depth + 1)?;
                    if shown != item {
                        self.arena.list_set(handle, index as u32, shown)?;
                    }
                }
                Ok(value)
            }
            ValueTag::Map => {
                let handle = value.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                let entries = self
                    .arena
                    .map_entries(handle)
                    .ok_or(ScriptError::IllegalState)?;
                if entries.iter().any(|(key, _)| key.as_object().is_some()) {
                    let mut out = Vec::with_capacity(entries.len());
                    for (key, item) in entries {
                        self.spend_fuel()?;
                        let text = self.stringify_def(key)?;
                        let key = self.arena.alloc_str(&text)?;
                        out.push((key, self.export(item, depth + 1)?));
                    }
                    return box_value(self.map_from(out)?);
                }
                for (key, item) in entries {
                    // Ingest scripts alias `ctx._source = ctx` until after execution, where
                    // `check_walkable` rejects any remaining user-created self-references.
                    if item == value {
                        continue;
                    }
                    self.spend_fuel()?;
                    let shown = self.export(item, depth + 1)?;
                    if shown != item {
                        self.arena.map_insert(handle, key, shown)?;
                    }
                }
                Ok(value)
            }
            _ => Ok(value),
        }
    }

    fn export_native(&mut self, native: &Native, depth: u32) -> Result<DefValue, ScriptError> {
        match native {
            Native::Boxed(RegValue::Optional(_)) => Err(not_shown("Optional")),
            Native::Boxed(value) => {
                let shown = self.box_return_value(value.clone())?;
                if shown.as_object().is_some() {
                    return Err(ScriptError::TypeError);
                }
                self.export(shown, depth + 1)
            }
            Native::Decimal(_) | Native::Integer(_) => {
                // A response holds the number itself, or the nearest one that fits.
                let text = self.native_text(native)?;
                Ok(match (text.parse::<i64>(), text.parse::<f64>()) {
                    (Ok(whole), _) => DefValue::from_i64(whole),
                    (_, Ok(real)) => DefValue::from_f64(real),
                    _ => return Err(ScriptError::IllegalState),
                })
            }
            Native::Temporal(value) => {
                let text = value.shown().ok_or_else(|| not_shown(value.class_name()))?;
                self.arena.alloc_str(&text)
            }
            Native::Constant(..) | Native::Locale(_) => {
                let text = self.native_text(native)?;
                self.arena.alloc_str(&text)
            }
            Native::Date(millis) => {
                let text = super::text::iso_millis(*millis);
                self.arena.alloc_str(&text)
            }
            Native::Calendar(calendar) => {
                let text = super::text::iso_millis(calendar.millis());
                self.arena.alloc_str(&text)
            }
            other => Err(not_shown(other.class_name())),
        }
    }

    fn function_method(
        &mut self,
        owner: &str,
        method: &str,
        function: DefValue,
        args: &[RegValue],
    ) -> Found {
        let consumer = owner.ends_with("Consumer");
        let made = match (method, args) {
            ("andThen", [next]) => {
                let next = self.boxed(next.clone())?;
                if consumer {
                    NativeFunction::Both(function, next)
                } else {
                    NativeFunction::Chain(function, next)
                }
            }
            ("compose", [first]) => {
                let first = self.boxed(first.clone())?;
                NativeFunction::Chain(first, function)
            }
            ("negate", []) => NativeFunction::Not(function),
            ("and", [other]) => {
                let other = self.boxed(other.clone())?;
                NativeFunction::And(function, other)
            }
            ("or", [other]) => {
                let other = self.boxed(other.clone())?;
                NativeFunction::Or(function, other)
            }
            (
                "reversed"
                | "thenComparing"
                | "thenComparingInt"
                | "thenComparingLong"
                | "thenComparingDouble",
                _,
            ) => {
                let cmp = self.as_comparator(&from_def(function))?;
                let receiver = RegValue::Comparator(Box::new(cmp));
                return self
                    .invoke_method(&call_site("Comparator", method, args.len()), receiver, args)
                    .map(Some);
            }
            _ => return Ok(None),
        };
        self.native(Native::Function(made)).map(Some)
    }

    // ------------------------------------------------------------------
    // Collections
    // ------------------------------------------------------------------

    /// Methods of `Iterable`, `Collection` and `List` that OpenSearch adds to those of Java.
    fn extended_list(&mut self, method: &str, list: DefValue, args: &[RegValue]) -> Found {
        let receiver = from_def(list);
        let handle = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        let value = match (method, args) {
            ("any", [test]) => {
                for item in self.list_items(handle)? {
                    if self.test(test, &[from_def(item)])? {
                        return Ok(Some(RegValue::Bool(true)));
                    }
                }
                RegValue::Bool(false)
            }
            ("every", [test]) => {
                for item in self.list_items(handle)? {
                    if !self.test(test, &[from_def(item)])? {
                        return Ok(Some(RegValue::Bool(false)));
                    }
                }
                RegValue::Bool(true)
            }
            ("each", [action]) => {
                for item in self.list_items(handle)? {
                    self.call(action, &[from_def(item)])?;
                }
                receiver
            }
            ("eachWithIndex", [action]) => {
                for (index, item) in self.list_items(handle)?.into_iter().enumerate() {
                    self.call(action, &[from_def(item), RegValue::I32(index as i32)])?;
                }
                receiver
            }
            ("find", [test]) => {
                for item in self.list_items(handle)? {
                    if self.test(test, &[from_def(item)])? {
                        return Ok(Some(from_def(item)));
                    }
                }
                RegValue::Null
            }
            ("findAll", [test]) => {
                let mut found = Vec::new();
                for item in self.list_items(handle)? {
                    if self.test(test, &[from_def(item)])? {
                        found.push(item);
                    }
                }
                self.list_from_items(found)?
            }
            ("findResult", [function]) => self.first_result(function, &RegValue::Null, handle)?,
            ("findResult", [default, function]) => self.first_result(function, default, handle)?,
            ("findResults", [function]) => {
                let mut found = Vec::new();
                for item in self.list_items(handle)? {
                    let result = self.call(function, &[from_def(item)])?;
                    if !result.is_null() {
                        found.push(self.boxed(result)?);
                    }
                }
                self.list_from_items(found)?
            }
            ("collect", [function]) => {
                let mut found = Vec::new();
                for item in self.list_items(handle)? {
                    let result = self.call(function, &[from_def(item)])?;
                    found.push(self.boxed(result)?);
                }
                self.list_from_items(found)?
            }
            ("collect", [target, function]) => {
                for item in self.list_items(handle)? {
                    let result = self.call(function, &[from_def(item)])?;
                    self.add_to(target, result)?;
                }
                target.clone()
            }
            ("groupBy", [function]) => {
                let mut groups = Vec::new();
                for item in self.list_items(handle)? {
                    let key = self.call(function, &[from_def(item)])?;
                    groups.push((self.boxed(key)?, item));
                }
                self.group_items(groups)?
            }
            ("join", [separator]) => {
                let separator = self.text_arg(std::slice::from_ref(separator), 0)?;
                let mut out = String::new();
                for (index, item) in self.list_items(handle)?.into_iter().enumerate() {
                    self.spend_fuel()?;
                    if index > 0 {
                        out.push_str(&separator);
                    }
                    let text = self.stringify_def(item)?;
                    self.arena.charge_native(text.len() + separator.len())?;
                    out.push_str(&text);
                }
                self.alloc_str_value(&out)?
            }
            ("split", [test]) => {
                let (mut yes, mut no) = (Vec::new(), Vec::new());
                for item in self.list_items(handle)? {
                    if self.test(test, &[from_def(item)])? {
                        yes.push(item);
                    } else {
                        no.push(item);
                    }
                }
                let yes = box_value(self.list_from_items(yes)?)?;
                let no = box_value(self.list_from_items(no)?)?;
                self.list_from_items([yes, no])?
            }
            ("sum", []) => {
                let mut sum = 0.0;
                for item in self.list_items(handle)? {
                    self.spend_fuel()?;
                    sum += self.number(&from_def(item))?;
                }
                RegValue::F64(sum)
            }
            ("sum", [function]) => {
                let mut sum = 0.0;
                for item in self.list_items(handle)? {
                    let value = self.call(function, &[from_def(item)])?;
                    sum += self.number(&value)?;
                }
                RegValue::F64(sum)
            }
            ("count", [test]) => {
                let mut count = 0;
                for item in self.list_items(handle)? {
                    if self.test(test, &[from_def(item)])? {
                        count += 1;
                    }
                }
                RegValue::I32(count)
            }
            ("asCollection" | "asList", []) => receiver,
            ("getLength", []) => RegValue::I32(self.list_items(handle)?.len() as i32),
            ("getByPath", _) => self.by_path(&receiver, args)?,
            ("clone", []) => {
                let items = self.list_items(handle)?;
                let copy = self.list_from_items(items)?;
                match self.kind_of(list) {
                    Some(kind) => self.with_kind(copy, kind)?,
                    None => copy,
                }
            }
            ("trimToSize", []) => RegValue::Null,
            ("listIterator" | "iterator", _) => {
                let start = match args.first() {
                    Some(start) => self.to_i32(start)?,
                    None => 0,
                };
                let items = self.list_items(handle)?;
                let position = usize::try_from(start).map_err(|_| ScriptError::IndexOutOfBounds)?;
                if position > items.len() {
                    return Err(ScriptError::IndexOutOfBounds);
                }
                let items = items.into_iter().map(from_def).collect();
                self.iterator(IterState {
                    items,
                    position,
                    source: Some(list),
                    last: None,
                })?
            }
            ("stream" | "parallelStream", []) => RegValue::Stream(self.list_items(handle)?),
            ("comparator", []) => RegValue::Null,
            _ => return Ok(None),
        };
        Ok(Some(value))
    }

    /// `doubleValue()` of any number.
    pub(super) fn number(&self, value: &RegValue) -> Result<f64, ScriptError> {
        match self.native_of(value) {
            Some(Native::Decimal(value)) => Ok(value.to_f64()),
            Some(Native::Integer(value)) => Ok(crate::stdlib_big::int_to_f64(value)),
            _ if value.is_null() => Err(ScriptError::NullPointer),
            _ => self.to_f64(value),
        }
    }

    fn first_result(
        &mut self,
        function: &RegValue,
        default: &RegValue,
        list: ChunkHandle,
    ) -> Result<RegValue, ScriptError> {
        for item in self.list_items(list)? {
            let result = self.call(function, &[from_def(item)])?;
            if !result.is_null() {
                return Ok(result);
            }
        }
        Ok(default.clone())
    }

    /// `Collection.add` on whatever collection `target` is.
    pub(super) fn add_to(&mut self, target: &RegValue, value: RegValue) -> Result<(), ScriptError> {
        let value = from_def(self.boxed(value)?);
        self.invoke_method(&call_site("Collection", "add", 1), target.clone(), &[value])?;
        Ok(())
    }

    fn group_items(&mut self, items: Vec<(DefValue, DefValue)>) -> Result<RegValue, ScriptError> {
        let map = self.map_from([])?;
        let handle = map_handle(&map)?;
        for (key, item) in items {
            self.spend_fuel()?;
            let list = match self.arena.map_get(handle, &key) {
                Some(list) => list,
                None => {
                    let list = self.arena.alloc_list()?;
                    self.arena.map_insert(handle, key, list)?;
                    list
                }
            };
            let list = list.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
            self.arena.list_push(list, item)?;
        }
        Ok(map)
    }

    fn by_path(&mut self, root: &RegValue, args: &[RegValue]) -> Result<RegValue, ScriptError> {
        let path = self.text_arg(args, 0)?;
        if path.is_empty() {
            return Err(illegal("Missing path"));
        }
        if path.ends_with('.') {
            return Err(illegal(format!("Trailing '.' in path [{path}]")));
        }
        let elements: Vec<&str> = path.split('.').collect();
        let RegValue::Def(mut current) = *root else {
            return Err(ScriptError::TypeError);
        };
        for (index, element) in elements.iter().enumerate() {
            self.spend_fuel()?;
            if element.is_empty() {
                return Err(illegal(format!(
                    "Extra '.' in path [{path}] at index [{index}]"
                )));
            }
            let next = match current.tag() {
                ValueTag::Map => {
                    let key = self.arena.alloc_str(element)?;
                    let handle = current.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                    self.arena.map_get(handle, &key)
                }
                ValueTag::List => {
                    let handle = current.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                    let at: i32 = element.parse().map_err(|_| {
                        illegal(format!(
                            "Could not parse [{element}] as a int index into list at path [{path}] and index [{index}]"
                        ))
                    })?;
                    let len = self.arena.list_len(handle).unwrap_or(0);
                    match u32::try_from(at) {
                        Ok(at) if at < len => self.arena.list_get(handle, at),
                        Ok(at) if at > len => None,
                        _ => return Err(ScriptError::IndexOutOfBounds),
                    }
                }
                _ => {
                    return Err(illegal(format!(
                        "Non-container [{}] at [{element}], index [{index}] in path [{path}]",
                        self.java_class_of(&from_def(current))
                    )));
                }
            };
            match next {
                Some(next) => current = next,
                None if index + 1 == elements.len() => {
                    return match args.get(1) {
                        Some(default) => Ok(default.clone()),
                        None => Err(missing_path(&path)),
                    };
                }
                None => {
                    return Err(illegal(format!(
                        "Container does not have [{element}], for non-terminal index [{index}] in path [{path}]"
                    )));
                }
            }
        }
        Ok(from_def(current))
    }

    pub(super) fn java_class_of(&self, value: &RegValue) -> String {
        let simple = match value {
            RegValue::Null => "null",
            RegValue::Bool(_) => "Boolean",
            RegValue::I32(_) => "Integer",
            RegValue::I64(_) => "Long",
            RegValue::F32(_) => "Float",
            RegValue::F64(_) => "Double",
            RegValue::Def(def) => match def.tag() {
                ValueTag::Bool => "Boolean",
                ValueTag::I32 => "Integer",
                ValueTag::I64 => "Long",
                ValueTag::F64 => "Double",
                ValueTag::Str => "String",
                ValueTag::List => self.kind_of(*def).map_or("ArrayList", |kind| kind.class),
                ValueTag::Map => self.kind_of(*def).map_or("HashMap", |kind| kind.class),
                ValueTag::Object => self.arena.native(*def).map_or("Object", Native::class_name),
                _ => "Object",
            },
            RegValue::Time(time) => time.type_name(),
            _ => "Object",
        };
        java_class_name(simple)
    }

    fn extended_map(&mut self, method: &str, map: DefValue, args: &[RegValue]) -> Found {
        let handle = map.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        let receiver = from_def(map);
        if !matches!(
            method,
            "any"
                | "every"
                | "each"
                | "find"
                | "findAll"
                | "findResult"
                | "findResults"
                | "collect"
                | "count"
                | "groupBy"
                | "getByPath"
                | "clone"
                | "replace"
                | "elements"
                | "keys"
        ) {
            return Ok(None);
        }
        let entries = self
            .arena
            .map_entries(handle)
            .ok_or(ScriptError::IllegalState)?;
        self.arena
            .charge_native(entries.len().saturating_mul(2 * size_of::<DefValue>()))?;
        let entry_args = |(key, value): (DefValue, DefValue)| [from_def(key), from_def(value)];
        let value = match (method, args) {
            ("any", [test]) => {
                for entry in entries {
                    if self.test(test, &entry_args(entry))? {
                        return Ok(Some(RegValue::Bool(true)));
                    }
                }
                RegValue::Bool(false)
            }
            ("every", [test]) => {
                for entry in entries {
                    if !self.test(test, &entry_args(entry))? {
                        return Ok(Some(RegValue::Bool(false)));
                    }
                }
                RegValue::Bool(true)
            }
            ("each", [action]) => {
                for entry in entries {
                    self.call(action, &entry_args(entry))?;
                }
                receiver
            }
            ("find", [test]) => {
                for entry in entries {
                    if self.test(test, &entry_args(entry))? {
                        return Ok(Some(from_def(self.pair(entry.0, entry.1)?)));
                    }
                }
                RegValue::Null
            }
            ("findAll", [test]) => {
                let mut found = Vec::new();
                for entry in entries {
                    if self.test(test, &entry_args(entry))? {
                        found.push(entry);
                    }
                }
                self.map_from(found)?
            }
            ("findResult", [function]) | ("findResult", [_, function]) => {
                for entry in entries {
                    let result = self.call(function, &entry_args(entry))?;
                    if !result.is_null() {
                        return Ok(Some(result));
                    }
                }
                if args.len() == 2 {
                    args[0].clone()
                } else {
                    RegValue::Null
                }
            }
            ("findResults", [function]) => {
                let mut found = Vec::new();
                for entry in entries {
                    let result = self.call(function, &entry_args(entry))?;
                    if !result.is_null() {
                        found.push(self.boxed(result)?);
                    }
                }
                self.list_from_items(found)?
            }
            ("collect", [function]) => {
                let mut found = Vec::new();
                for entry in entries {
                    let result = self.call(function, &entry_args(entry))?;
                    found.push(self.boxed(result)?);
                }
                self.list_from_items(found)?
            }
            ("collect", [target, function]) => {
                for entry in entries {
                    let result = self.call(function, &entry_args(entry))?;
                    self.add_to(target, result)?;
                }
                target.clone()
            }
            ("count", [test]) => {
                let mut count = 0;
                for entry in entries {
                    if self.test(test, &entry_args(entry))? {
                        count += 1;
                    }
                }
                RegValue::I32(count)
            }
            ("groupBy", [function]) => {
                let map = self.map_from([])?;
                let groups = map_handle(&map)?;
                for entry in entries {
                    let key = self.call(function, &entry_args(entry))?;
                    let key = self.boxed(key)?;
                    let group = match self.arena.map_get(groups, &key) {
                        Some(group) => group,
                        None => {
                            let group = self.arena.alloc_map()?;
                            self.arena.map_insert(groups, key, group)?;
                            group
                        }
                    };
                    let group = group.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                    self.arena.map_insert(group, entry.0, entry.1)?;
                }
                map
            }
            ("getByPath", _) => self.by_path(&receiver, args)?,
            ("clone", []) => {
                let copy = self.map_from(entries)?;
                match self.kind_of(map) {
                    Some(kind) => self.with_kind(copy, kind)?,
                    None => copy,
                }
            }
            ("replace", [key, old, new]) => {
                let key = self.boxed(key.clone())?;
                let old = self.boxed(old.clone())?;
                let matches = self
                    .arena
                    .map_get(handle, &key)
                    .is_some_and(|value| value.structural_eq(&old, self.arena));
                if matches {
                    let new = self.boxed(new.clone())?;
                    self.arena.map_insert(handle, key, new)?;
                }
                RegValue::Bool(matches)
            }
            ("elements", []) => {
                self.iterator_over(entries.into_iter().map(|(_, value)| value).collect())?
            }
            ("keys", []) => {
                self.iterator_over(entries.into_iter().map(|(key, _)| key).collect())?
            }
            _ => return Ok(None),
        };
        Ok(Some(value))
    }

    fn entry_method(
        &mut self,
        owner: &str,
        method: &str,
        entry: DefValue,
        args: &[RegValue],
    ) -> Found {
        if !matches!(owner, "Map.Entry" | "AbstractMap.SimpleEntry" | "def" | "") {
            return Ok(None);
        }
        let handle = entry.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
        match (method, args) {
            ("setValue", [value]) => {
                let value = self.boxed(value.clone())?;
                let old = self
                    .arena
                    .map_entry_part(handle, 1)
                    .ok_or(ScriptError::TypeError)?;
                self.arena.list_set(handle, 1, value)?;
                Ok(Some(from_def(old)))
            }
            _ => Ok(None),
        }
    }

    // ------------------------------------------------------------------
    // Iterators
    // ------------------------------------------------------------------

    pub(super) fn iterator(&mut self, state: IterState) -> Result<RegValue, ScriptError> {
        self.arena.charge_native(
            size_of::<IterState>() + state.items.len().saturating_mul(size_of::<RegValue>()),
        )?;
        let id = self.iterators.len();
        self.iterators.push(state);
        Ok(RegValue::Iter(id))
    }

    pub(super) fn iterator_over(&mut self, items: Vec<DefValue>) -> Result<RegValue, ScriptError> {
        self.iterator(IterState {
            items: items.into_iter().map(from_def).collect(),
            position: 0,
            source: None,
            last: None,
        })
    }

    fn extended_iterator(&mut self, method: &str, id: usize, args: &[RegValue]) -> Found {
        let state = self.iterators.get(id).ok_or(ScriptError::IllegalState)?;
        let (position, len, source, last) =
            (state.position, state.items.len(), state.source, state.last);
        let value = match (method, args) {
            ("forEachRemaining", [action]) => {
                for at in position..len {
                    let item = self.iterators[id].items[at].clone();
                    self.iterators[id].position = at + 1;
                    self.call(action, &[item])?;
                }
                RegValue::Null
            }
            ("hasMoreElements", []) => RegValue::Bool(position < len),
            ("nextElement" | "nextInt" | "nextLong" | "nextDouble", []) => {
                return self
                    .invoke_method(&call_site("Iterator", "next", 0), RegValue::Iter(id), &[])
                    .map(Some);
            }
            ("hasPrevious", []) => RegValue::Bool(position > 0),
            ("nextIndex", []) => RegValue::I32(position as i32),
            ("previousIndex", []) => RegValue::I32(position as i32 - 1),
            ("previous", []) => {
                let at = position.checked_sub(1).ok_or_else(|| no_element(""))?;
                self.iterators[id].position = at;
                self.iterators[id].last = Some(at);
                self.iterators[id].items[at].clone()
            }
            ("remove", []) => {
                let at = last.ok_or(ScriptError::IllegalState)?;
                let source = source.ok_or(ScriptError::UnsupportedOperation)?;
                let handle = source.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                let state = &mut self.iterators[id];
                state.items.remove(at);
                if state.position > at {
                    state.position -= 1;
                }
                state.last = None;
                let mut items = self.list_items(handle)?;
                if at < items.len() {
                    items.remove(at);
                }
                self.rewrite_list(handle, &items)?;
                RegValue::Null
            }
            ("set", [value]) => {
                let at = last.ok_or(ScriptError::IllegalState)?;
                let source = source.ok_or(ScriptError::UnsupportedOperation)?;
                let handle = source.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                let value = self.boxed(value.clone())?;
                self.arena.list_set(handle, at as u32, value)?;
                self.iterators[id].items[at] = from_def(value);
                RegValue::Null
            }
            ("add", [value]) => {
                let source = source.ok_or(ScriptError::UnsupportedOperation)?;
                let handle = source.as_chunk_ref().ok_or(ScriptError::IllegalState)?;
                let value = self.boxed(value.clone())?;
                let mut items = self.list_items(handle)?;
                items.insert(position.min(items.len()), value);
                self.rewrite_list(handle, &items)?;
                let state = &mut self.iterators[id];
                state.items.insert(position, from_def(value));
                state.position += 1;
                state.last = None;
                RegValue::Null
            }
            _ => return Ok(None),
        };
        Ok(Some(value))
    }

    // ------------------------------------------------------------------
    // Text and patterns
    // ------------------------------------------------------------------

    fn extended_text(&mut self, method: &str, receiver: &RegValue, args: &[RegValue]) -> Found {
        let locale_case = args.len() == 1 && matches!(method, "toLowerCase" | "toUpperCase");
        if !locale_case
            && !matches!(
                method,
                "chars"
                    | "codePoints"
                    | "codePointBefore"
                    | "codePointCount"
                    | "contentEquals"
                    | "decodeBase64"
                    | "encodeBase64"
                    | "splitOnToken"
                    | "offsetByCodePoints"
                    | "regionMatches"
                    | "getChars"
                    | "replaceAll"
                    | "replaceFirst"
                    | "subSequence"
                    | "join"
            )
        {
            return Ok(None);
        }
        let text = self.exact_string(receiver)?;
        self.text_method(method, &text, args)
    }

    fn text_method(&mut self, method: &str, text: &str, args: &[RegValue]) -> Found {
        self.arena.charge_native(text.len())?;
        let units = || text.encode_utf16().collect::<Vec<u16>>();
        let value = match (method, args) {
            ("chars", []) => RegValue::Stream(
                units()
                    .into_iter()
                    .map(|unit| DefValue::from_i32(i32::from(unit)))
                    .collect(),
            ),
            ("codePoints", []) => RegValue::Stream(
                text.chars()
                    .map(|ch| DefValue::from_i32(ch as i32))
                    .collect(),
            ),
            ("codePointBefore", [_]) => {
                let index = self.int_arg(args, 0)?;
                let units = units();
                let end = usize::try_from(index)
                    .ok()
                    .filter(|end| (1..=units.len()).contains(end))
                    .ok_or(ScriptError::IndexOutOfBounds)?;
                RegValue::I32(code_point_before(&units, end))
            }
            ("codePointCount", [_, _]) => {
                let units = units();
                let (from, to) = self.range(args, 0, units.len())?;
                RegValue::I32(count_code_points(&units[from..to]))
            }
            ("offsetByCodePoints", [_, _]) => {
                let units = units();
                let index = self.int_arg(args, 0)?;
                let count = self.int_arg(args, 1)?;
                RegValue::I32(offset_by_code_points(&units, index, count)?)
            }
            ("contentEquals", [_]) => RegValue::Bool(self.text_arg(args, 0)? == text),
            ("encodeBase64", []) => {
                let out = super::util::encode64(text.as_bytes(), false, true);
                self.alloc_str_value(&out)?
            }
            ("decodeBase64", []) => {
                let bytes = super::util::decode64(text.as_bytes(), false)?;
                self.alloc_str_value(&String::from_utf8_lossy(&bytes))?
            }
            ("splitOnToken", _) => {
                let token = self.text_arg(args, 0)?;
                let limit = if args.len() == 2 {
                    self.int_arg(args, 1)?
                } else {
                    -1
                };
                let mut parts = Vec::new();
                let mut rest = text;
                while !token.is_empty() && (limit <= 0 || (parts.len() as i32) < limit - 1) {
                    let Some(at) = rest.find(&token) else { break };
                    self.spend_fuel()?;
                    parts.push(self.arena.alloc_str(&rest[..at])?);
                    rest = &rest[at + token.len()..];
                }
                parts.push(self.arena.alloc_str(rest)?);
                self.list_from_items(parts)?
            }
            ("regionMatches", _) => {
                let (ignore_case, args) = if args.len() == 5 {
                    (self.to_bool(&args[0])?, &args[1..])
                } else {
                    (false, args)
                };
                let own = units();
                let from = self.int_arg(args, 0)?;
                let other: Vec<u16> = self.text_arg(args, 1)?.encode_utf16().collect();
                let other_from = self.int_arg(args, 2)?;
                let len = self.int_arg(args, 3)?;
                RegValue::Bool(region_matches(
                    ignore_case,
                    &own,
                    from,
                    &other,
                    other_from,
                    len,
                ))
            }
            ("getChars", [_, _, target, _]) => {
                let units = units();
                let (from, to) = self.range(args, 0, units.len())?;
                let start = self.int_arg(args, 3)?;
                let handle = list_handle(target)?;
                for (offset, unit) in units[from..to].iter().enumerate() {
                    self.spend_fuel()?;
                    let at = u32::try_from(i64::from(start) + offset as i64)
                        .map_err(|_| ScriptError::IndexOutOfBounds)?;
                    self.arena
                        .list_set(handle, at, DefValue::from_i32(i32::from(*unit)))?;
                }
                RegValue::Null
            }
            ("toLowerCase" | "toUpperCase", [locale]) => {
                // Turkish has an i with and one without a dot, in both cases.
                let turkish = matches!(
                    self.native_of(locale),
                    Some(Native::Locale(locale)) if matches!(locale.language.as_str(), "tr" | "az")
                );
                let changed = match (method, turkish) {
                    ("toLowerCase", false) => text.to_lowercase(),
                    ("toLowerCase", true) => {
                        text.replace('İ', "i").replace('I', "ı").to_lowercase()
                    }
                    (_, false) => text.to_uppercase(),
                    (_, true) => text.replace('i', "İ").to_uppercase(),
                };
                self.alloc_str_value(&changed)?
            }
            ("subSequence", [_, _]) => {
                let units = units();
                let (from, to) = self.range(args, 0, units.len())?;
                self.alloc_str_value(&String::from_utf16_lossy(&units[from..to]))?
            }
            ("replaceAll" | "replaceFirst", [pattern, function]) if !matches!(function, RegValue::Def(def) if def.tag() == ValueTag::Str) =>
            {
                let RegValue::Pattern(pattern) = pattern else {
                    return Err(ScriptError::TypeError);
                };
                let pattern = Arc::clone(pattern);
                let mut state = MatcherState::new(pattern, text.to_owned());
                let own = units();
                let (mut out, mut done) = (String::new(), 0);
                while self.find_next(&mut state)? {
                    self.spend_fuel()?;
                    out.push_str(&String::from_utf16_lossy(&own[done..state.start_utf16]));
                    let matcher = self.matcher(state.clone())?;
                    let replacement = self.call(function, &[matcher])?;
                    let replacement = self.stringify(&replacement)?;
                    self.arena.charge_native(replacement.len())?;
                    out.push_str(&replacement);
                    done = state.end_utf16;
                    if method == "replaceFirst" {
                        break;
                    }
                }
                out.push_str(&String::from_utf16_lossy(&own[done..]));
                self.alloc_str_value(&out)?
            }
            _ => return Ok(None),
        };
        Ok(Some(value))
    }

    fn range(
        &self,
        args: &[RegValue],
        at: usize,
        len: usize,
    ) -> Result<(usize, usize), ScriptError> {
        let from = usize::try_from(self.int_arg(args, at)?);
        let to = usize::try_from(self.int_arg(args, at + 1)?);
        match (from, to) {
            (Ok(from), Ok(to)) if from <= to && to <= len => Ok((from, to)),
            _ => Err(ScriptError::IndexOutOfBounds),
        }
    }

    fn extended_builder(&mut self, method: &str, id: usize, args: &[RegValue]) -> Found {
        let text = self
            .builders
            .get(id)
            .cloned()
            .ok_or(ScriptError::IllegalState)?;
        match (method, args) {
            ("codePointAt", [_]) => {
                let index = usize::try_from(self.int_arg(args, 0)?)
                    .map_err(|_| ScriptError::IndexOutOfBounds)?;
                Ok(Some(RegValue::I32(
                    PainlessString::new(&text).code_point_at(index)? as i32,
                )))
            }
            ("append", [_, _, _]) => {
                let units: Vec<u16> = self.stringify(&args[0])?.encode_utf16().collect();
                let (from, to) = self.range(args, 1, units.len())?;
                self.builders[id].push_str(&String::from_utf16_lossy(&units[from..to]));
                Ok(Some(RegValue::Builder(id)))
            }
            (
                "codePointBefore" | "codePointCount" | "getChars" | "offsetByCodePoints" | "chars"
                | "codePoints" | "subSequence" | "replaceAll" | "replaceFirst",
                _,
            ) => self.text_method(method, &text, args),
            _ => Ok(None),
        }
    }

    pub(super) fn matcher(&mut self, state: MatcherState) -> Result<RegValue, ScriptError> {
        self.arena
            .charge_native(size_of::<MatcherState>() + state.input.len())?;
        let id = self.matchers.len();
        self.matchers.push(state);
        Ok(RegValue::Matcher(id))
    }

    fn extended_pattern(
        &mut self,
        method: &str,
        pattern: &Arc<CompiledPattern>,
        args: &[RegValue],
    ) -> Found {
        match (method, args) {
            ("asPredicate", []) => {
                let kept = RegValue::Pattern(Arc::clone(pattern));
                let pattern = box_value(self.native(Native::Boxed(kept))?)?;
                self.native(Native::Function(NativeFunction::Finds(pattern)))
                    .map(Some)
            }
            ("splitAsStream", [input]) => {
                let input = self.unboxed(input);
                let input = self.exact_string(&input)?;
                let mut parts = Vec::new();
                for part in PainlessString::new(&input).split(pattern, 0)? {
                    parts.push(self.arena.alloc_str(&part)?);
                }
                Ok(Some(RegValue::Stream(parts)))
            }
            ("flags", []) => Ok(Some(RegValue::I32(pattern.flags() as i32))),
            _ => Ok(None),
        }
    }

    fn extended_matcher(&mut self, method: &str, id: usize, args: &[RegValue]) -> Found {
        let receiver = RegValue::Matcher(id);
        let state = self
            .matchers
            .get(id)
            .cloned()
            .ok_or(ScriptError::IllegalState)?;
        let value = match (method, args) {
            ("find", [start]) => {
                let start = self.to_i32(start)?;
                let len = utf16_len(&state.input);
                let start = usize::try_from(start)
                    .ok()
                    .filter(|start| *start <= len)
                    .ok_or_else(|| {
                        java_error("index_out_of_bounds_exception", "Illegal start index")
                    })?;
                let mut state = state;
                state.next_start_utf16 = start;
                let found = self.find_next(&mut state)?;
                self.matchers[id] = state;
                RegValue::Bool(found)
            }
            ("start" | "end", [group]) => {
                if !state.matched {
                    return Err(ScriptError::IllegalStateMessage(
                        "No match available".into(),
                    ));
                }
                let index = match group {
                    RegValue::Def(def) if def.tag() == ValueTag::Str => {
                        let name = self.def_string(*def)?;
                        *state
                            .pattern
                            .group_names()
                            .get(&name)
                            .ok_or_else(|| illegal(format!("No group with name <{name}>")))?
                    }
                    _ => usize::try_from(self.to_i32(group)?)
                        .map_err(|_| ScriptError::IndexOutOfBounds)?,
                };
                let bounds = state
                    .bounds
                    .get(index)
                    .ok_or(ScriptError::IndexOutOfBounds)?;
                RegValue::I32(match bounds {
                    Some((start, _)) if method == "start" => *start as i32,
                    Some((_, end)) => *end as i32,
                    None => -1,
                })
            }
            ("groupCount", []) => {
                RegValue::I32(state.pattern.captures_len().saturating_sub(1) as i32)
            }
            ("hasAnchoringBounds", []) => RegValue::Bool(true),
            ("hasTransparentBounds" | "requireEnd", []) => RegValue::Bool(false),
            ("hitEnd", []) => {
                RegValue::Bool(!state.matched || state.end_utf16 == utf16_len(&state.input))
            }
            ("regionStart", []) => RegValue::I32(0),
            ("useAnchoringBounds" | "useTransparentBounds", [_]) => receiver,
            _ => return Ok(None),
        };
        Ok(Some(value))
    }

    // ------------------------------------------------------------------
    // Streams, optionals and collectors
    // ------------------------------------------------------------------

    fn extended_stream(&mut self, site: &CallSite, items: &[DefValue], args: &[RegValue]) -> Found {
        let method = site.method.as_str();
        let int_type = |double: bool| {
            if double || site.owner == "DoubleStream" {
                'd'
            } else if site.owner == "LongStream"
                || items
                    .first()
                    .is_some_and(|item| item.tag() == ValueTag::I64)
            {
                'l'
            } else if items
                .first()
                .is_some_and(|item| item.tag() == ValueTag::F64)
            {
                'd'
            } else {
                'i'
            }
        };
        let value = match (method, args) {
            ("max" | "min", _) => {
                let order = match args.first() {
                    Some(order) => self.boxed(order.clone())?,
                    None => DefValue::null(),
                };
                let mut best: Option<DefValue> = None;
                for item in items {
                    self.spend_fuel()?;
                    best = Some(match best {
                        None => *item,
                        Some(best) => {
                            let ordering = self.compare_by(order, best, *item)?;
                            let replace = if method == "max" {
                                ordering == Ordering::Less
                            } else {
                                ordering == Ordering::Greater
                            };
                            if replace { *item } else { best }
                        }
                    });
                }
                RegValue::Optional(best)
            }
            ("average", []) => {
                let mut sum = 0.0;
                for item in items {
                    self.spend_fuel()?;
                    sum += self.to_f64(&from_def(*item))?;
                }
                RegValue::Optional(
                    (!items.is_empty()).then(|| DefValue::from_f64(sum / items.len() as f64)),
                )
            }
            ("sum", []) => {
                let kind = int_type(false);
                let (mut whole, mut real) = (0_i64, 0.0);
                for item in items {
                    self.spend_fuel()?;
                    if kind == 'd' {
                        real += self.to_f64(&from_def(*item))?;
                    } else {
                        whole = whole.wrapping_add(self.to_i64(&from_def(*item))?);
                    }
                }
                match kind {
                    'd' => RegValue::F64(real),
                    'l' => RegValue::I64(whole),
                    _ => RegValue::I32(whole as i32),
                }
            }
            ("summaryStatistics", []) => {
                let mut stats = super::util::Stats::new(int_type(false));
                for item in items {
                    self.spend_fuel()?;
                    let value = from_def(*item);
                    let whole = self.to_i64(&value).unwrap_or(0);
                    stats.accept(self.to_f64(&value)?, whole);
                }
                self.native(Native::Stats(stats))?
            }
            ("asLongStream", []) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(DefValue::from_i64(self.to_i64(&from_def(*item))?));
                }
                RegValue::Stream(out)
            }
            ("asDoubleStream", []) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(DefValue::from_f64(self.to_f64(&from_def(*item))?));
                }
                RegValue::Stream(out)
            }
            ("boxed" | "sequential" | "unordered" | "parallel" | "onClose", _) => {
                RegValue::Stream(items.to_vec())
            }
            ("isParallel", []) => RegValue::Bool(false),
            ("close", []) => RegValue::Null,
            ("toArray", [make]) => {
                self.call(make, &[RegValue::I32(items.len() as i32)])?;
                self.list_from_items(items.to_vec())?
            }
            ("flatMapToInt" | "flatMapToLong" | "flatMapToDouble", [function]) => {
                let mut out = Vec::new();
                for item in items {
                    let inner = self.call(function, &[from_def(*item)])?;
                    out.extend(self.boxed_items(&inner)?);
                }
                RegValue::Stream(out)
            }
            ("iterator", []) => self.iterator_over(items.to_vec())?,
            ("reduce", [seed, step]) => {
                let mut value = seed.clone();
                for item in items {
                    value = self.call(step, &[value, from_def(*item)])?;
                }
                value
            }
            ("reduce", [seed, step, _]) => {
                let mut value = seed.clone();
                for item in items {
                    value = self.call(step, &[value, from_def(*item)])?;
                }
                value
            }
            ("reduce", [step]) => {
                let mut value: Option<RegValue> = None;
                for item in items {
                    value = Some(match value {
                        None => from_def(*item),
                        Some(value) => self.call(step, &[value, from_def(*item)])?,
                    });
                }
                match value {
                    Some(value) => RegValue::Optional(Some(self.boxed(value)?)),
                    None => RegValue::Optional(None),
                }
            }
            ("peek", [step]) => {
                for item in items {
                    self.spend_fuel()?;
                    self.call(step, &[from_def(*item)])?;
                }
                RegValue::Stream(items.to_vec())
            }
            ("collect", [supplier, step, _]) => {
                let target = self.call(supplier, &[])?;
                for item in items {
                    self.call(step, &[target.clone(), from_def(*item)])?;
                }
                target
            }
            _ => return Ok(None),
        };
        Ok(Some(value))
    }

    fn extended_optional(
        &mut self,
        method: &str,
        value: Option<DefValue>,
        args: &[RegValue],
    ) -> Found {
        let found = match (method, args) {
            ("get" | "getAsInt" | "getAsLong" | "getAsDouble" | "orElseThrow", []) => {
                from_def(value.ok_or_else(|| no_element("No value present"))?)
            }
            ("orElseThrow", [supplier]) => match value {
                Some(value) => from_def(value),
                None => {
                    let thrown = self.call(supplier, &[])?;
                    self.pending_thrown = Some(self.unboxed(&thrown));
                    return Err(ScriptError::UserThrown);
                }
            },
            ("flatMap", [function]) => match value {
                Some(value) => self.call(function, &[from_def(value)])?,
                None => RegValue::Optional(None),
            },
            _ => return Ok(None),
        };
        Ok(Some(found))
    }

    /// Collectors that take others apart; the plain ones are in [`Executor::collect_stream`].
    pub(super) fn extended_collector(&mut self, method: &str, args: &[RegValue]) -> Found {
        let mut parts = Vec::with_capacity(args.len());
        let mut inner = None;
        for arg in args {
            match arg {
                RegValue::Collector(spec) => inner = Some(spec.clone()),
                other => parts.push(self.boxed(other.clone())?),
            }
        }
        if inner
            .as_ref()
            .is_some_and(|spec| spec.depth() >= MAX_COLLECTOR_DEPTH)
        {
            return Err(illegal(format!(
                "collector nesting exceeds limit of {MAX_COLLECTOR_DEPTH}"
            )));
        }
        let name = match (method, args.len()) {
            ("averagingInt" | "averagingLong" | "averagingDouble", 1) => "averaging",
            ("summarizingInt", 1) => "summarizingInt",
            ("summarizingLong", 1) => "summarizingLong",
            ("summarizingDouble", 1) => "summarizingDouble",
            ("collectingAndThen", 2) => "collectingAndThen",
            ("mapping", 2) => "mapping",
            ("filtering", 2) => "filtering",
            ("flatMapping", 2) => "flatMapping",
            ("maxBy", 1) => "maxBy",
            ("minBy", 1) => "minBy",
            ("partitioningBy", 1 | 2) => "partitioningBy",
            ("reducing", 1..=3) => "reducing",
            ("toCollection", 1) => "toCollection",
            ("toMap", 2..=4) => "toMap",
            ("groupingBy", 3) => "groupingBy",
            _ => return Ok(None),
        };
        Ok(Some(RegValue::Collector(Box::new(
            CollectorSpec::Library { name, parts, inner },
        ))))
    }

    pub(super) fn collect_library(
        &mut self,
        items: &[DefValue],
        name: &str,
        parts: &[DefValue],
        inner: Option<&CollectorSpec>,
    ) -> Result<RegValue, ScriptError> {
        let to_list = CollectorSpec::ToList;
        let inner = inner.unwrap_or(&to_list);
        self.arena
            .charge_native(items.len().saturating_mul(size_of::<DefValue>()))?;
        let part = |at: usize| parts.get(at).copied().ok_or(ScriptError::IllegalArgument);
        match name {
            "averaging" => {
                let mut sum = 0.0;
                for item in items {
                    let value = self.call(&from_def(part(0)?), &[from_def(*item)])?;
                    sum += self.to_f64(&value)?;
                }
                Ok(RegValue::F64(if items.is_empty() {
                    0.0
                } else {
                    sum / items.len() as f64
                }))
            }
            "summarizingInt" | "summarizingLong" | "summarizingDouble" => {
                let mut stats = super::util::Stats::new(match name {
                    "summarizingInt" => 'i',
                    "summarizingLong" => 'l',
                    _ => 'd',
                });
                for item in items {
                    let value = self.call(&from_def(part(0)?), &[from_def(*item)])?;
                    let whole = self.to_i64(&value).unwrap_or(0);
                    stats.accept(self.to_f64(&value)?, whole);
                }
                self.native(Native::Stats(stats))
            }
            "collectingAndThen" => {
                let collected = self.collect_stream(items, inner)?;
                self.call(&from_def(part(0)?), &[collected])
            }
            "mapping" | "filtering" | "flatMapping" => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let value = self.call(&from_def(part(0)?), &[from_def(*item)])?;
                    match name {
                        "mapping" => out.push(self.boxed(value)?),
                        "filtering" => {
                            if self.to_bool(&value)? {
                                out.push(*item);
                            }
                        }
                        _ => out.extend(self.boxed_items(&value)?),
                    }
                }
                self.collect_stream(&out, inner)
            }
            "maxBy" | "minBy" => {
                let method = if name == "maxBy" { "max" } else { "min" };
                let order = from_def(part(0)?);
                self.extended_stream(&call_site("Stream", method, 1), items, &[order])?
                    .ok_or(ScriptError::IllegalState)
            }
            "partitioningBy" => {
                let (mut yes, mut no) = (Vec::new(), Vec::new());
                for item in items {
                    if self.test(&from_def(part(0)?), &[from_def(*item)])? {
                        yes.push(*item);
                    } else {
                        no.push(*item);
                    }
                }
                let no = self.collect_stream(&no, inner)?;
                let no = self.boxed(no)?;
                let yes = self.collect_stream(&yes, inner)?;
                let yes = self.boxed(yes)?;
                self.map_from([
                    (DefValue::from_bool(false), no),
                    (DefValue::from_bool(true), yes),
                ])
            }
            "reducing" => {
                let step = from_def(*parts.last().ok_or(ScriptError::IllegalArgument)?);
                let mut value = (parts.len() > 1).then(|| from_def(parts[0]));
                for item in items {
                    let mut item = from_def(*item);
                    if parts.len() == 3 {
                        item = self.call(&from_def(parts[1]), &[item])?;
                    }
                    value = Some(match value {
                        None => item,
                        Some(value) => self.call(&step, &[value, item])?,
                    });
                }
                match (parts.len(), value) {
                    (1, Some(value)) => Ok(RegValue::Optional(Some(self.boxed(value)?))),
                    (1, None) => Ok(RegValue::Optional(None)),
                    (_, value) => Ok(value.unwrap_or(RegValue::Null)),
                }
            }
            "toCollection" => {
                let target = self.call(&from_def(part(0)?), &[])?;
                for item in items {
                    self.spend_fuel()?;
                    self.add_to(&target, from_def(*item))?;
                }
                Ok(target)
            }
            "toMap" => {
                let target = match parts.get(3) {
                    Some(make) => self.call(&from_def(*make), &[])?,
                    None => self.map_from([])?,
                };
                let handle = map_handle(&target)?;
                for item in items {
                    let key = self.call(&from_def(part(0)?), &[from_def(*item)])?;
                    let key = self.boxed(key)?;
                    let value = self.call(&from_def(part(1)?), &[from_def(*item)])?;
                    if value.is_null() {
                        return Err(ScriptError::NullPointer);
                    }
                    let mut value = self.boxed(value)?;
                    if let Some(old) = self.arena.map_get(handle, &key) {
                        let Some(merge) = parts.get(2) else {
                            let (key, old, new) = (
                                self.stringify_def(key)?,
                                self.stringify_def(old)?,
                                self.stringify_def(value)?,
                            );
                            return Err(ScriptError::IllegalStateMessage(format!(
                                "Duplicate key {key} (attempted merging values {old} and {new})"
                            )));
                        };
                        let merged =
                            self.call(&from_def(*merge), &[from_def(old), from_def(value)])?;
                        value = self.boxed(merged)?;
                    }
                    self.put_entry(&target, key, value)?;
                }
                Ok(target)
            }
            "groupingBy" => {
                let target = self.call(&from_def(part(1)?), &[])?;
                let mut groups = Vec::with_capacity(items.len());
                for item in items {
                    let key = self.call(&from_def(part(0)?), &[from_def(*item)])?;
                    if key.is_null() {
                        return Err(ScriptError::NullPointer);
                    }
                    groups.push((self.boxed(key)?, *item));
                }
                let grouped = self.group_items(groups)?;
                let entries = self
                    .arena
                    .map_entries(map_handle(&grouped)?)
                    .ok_or(ScriptError::IllegalState)?;
                for (key, group) in entries {
                    let group = self.boxed_items(&from_def(group))?;
                    let value = self.collect_stream(&group, inner)?;
                    let value = self.boxed(value)?;
                    self.put_entry(&target, key, value)?;
                }
                Ok(target)
            }
            _ => Err(ScriptError::IllegalState),
        }
    }

    pub(super) fn put_entry(
        &mut self,
        map: &RegValue,
        key: DefValue,
        value: DefValue,
    ) -> Result<RegValue, ScriptError> {
        self.invoke_method(
            &call_site("Map", "put", 2),
            map.clone(),
            &[from_def(key), from_def(value)],
        )
    }
}

pub(super) fn call_site(owner: &str, method: &str, arity: usize) -> CallSite {
    CallSite {
        owner: owner.to_owned(),
        method: method.to_owned(),
        arity,
        return_type: crate::ir::PainlessType::Def,
        is_static: false,
    }
}

/// Name of the class with its package.
pub(super) fn java_class_name(simple: &str) -> String {
    crate::allowlist::ext::qualified(simple).unwrap_or_else(|| {
        // The exceptions of the compiled tables are all of `java.lang`.
        if simple.ends_with("Exception") || simple.ends_with("Error") {
            format!("java.lang.{simple}")
        } else {
            simple.to_owned()
        }
    })
}

pub(super) fn java_text_hash(text: &str) -> i32 {
    text.encode_utf16().fold(0_i32, |hash, unit| {
        hash.wrapping_mul(31).wrapping_add(i32::from(unit))
    })
}

fn is_high(unit: u16) -> bool {
    (0xD800..0xDC00).contains(&unit)
}

fn is_low(unit: u16) -> bool {
    (0xDC00..0xE000).contains(&unit)
}

fn code_point_before(units: &[u16], end: usize) -> i32 {
    let last = units[end - 1];
    if is_low(last) && end >= 2 && is_high(units[end - 2]) {
        let high = i32::from(units[end - 2]) - 0xD800;
        return 0x10000 + (high << 10) + (i32::from(last) - 0xDC00);
    }
    i32::from(last)
}

fn count_code_points(units: &[u16]) -> i32 {
    let mut count = 0;
    let mut at = 0;
    while at < units.len() {
        let pair = is_high(units[at]) && units.get(at + 1).is_some_and(|unit| is_low(*unit));
        at += if pair { 2 } else { 1 };
        count += 1;
    }
    count
}

fn offset_by_code_points(units: &[u16], index: i32, count: i32) -> Result<i32, ScriptError> {
    let mut at = usize::try_from(index)
        .ok()
        .filter(|at| *at <= units.len())
        .ok_or(ScriptError::IndexOutOfBounds)?;
    for _ in 0..count.max(0) {
        if at >= units.len() {
            return Err(ScriptError::IndexOutOfBounds);
        }
        let pair = is_high(units[at]) && units.get(at + 1).is_some_and(|unit| is_low(*unit));
        at += if pair { 2 } else { 1 };
    }
    for _ in 0..count.min(0).unsigned_abs() {
        if at == 0 {
            return Err(ScriptError::IndexOutOfBounds);
        }
        let pair = at >= 2 && is_low(units[at - 1]) && is_high(units[at - 2]);
        at -= if pair { 2 } else { 1 };
    }
    Ok(at as i32)
}

fn region_matches(
    ignore_case: bool,
    own: &[u16],
    from: i32,
    other: &[u16],
    other_from: i32,
    len: i32,
) -> bool {
    let end = |start: i32, size: usize| i64::from(start) + i64::from(len) <= size as i64;
    if from < 0 || other_from < 0 || !end(from, own.len()) || !end(other_from, other.len()) {
        return false;
    }
    let len = len.max(0) as usize;
    let own = &own[from as usize..from as usize + len];
    let other = &other[other_from as usize..other_from as usize + len];
    if ignore_case {
        String::from_utf16_lossy(own).to_lowercase()
            == String::from_utf16_lossy(other).to_lowercase()
    } else {
        own == other
    }
}
