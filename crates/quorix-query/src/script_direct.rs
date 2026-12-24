//! Direct evaluation of scripts that are a plain calculation.
//!
//! Most scripts read a few fields and `params`, calculate and compare. Such a script needs no
//! registers, no arena and no native code: [`DirectScript::compile`] turns its typed tree into a
//! small expression over the loaded document. It covers literals, locals that are assigned once,
//! `if`, `return`, arithmetic, comparisons, logic, `Math`, `_score`, scalar `params` and the
//! value, size and emptiness of doc values.
//!
//! The calculation follows the interpreter value for value. Whatever it does not know, a
//! construct at compile time or a value at run time (a missing field, a division by zero), gives
//! `None`, and the caller runs the script the usual way, which also reports the error.

use std::cell::Cell;
use std::collections::BTreeMap;

use quorix_painless::ast::{BinaryOp, Literal, UnaryOp};
use quorix_painless::ir::{PainlessType, TypedExpr, TypedExprKind, TypedStmt};
use quorix_painless::{DocValuesFieldKind, Math, ScriptContext, compile_to_ir};

use crate::script_exec::{ScriptParam, ScriptValue, SegmentDocValuesBridge};

/// Larger scripts keep to the interpreter; the depth of the tree is bounded with it.
const MAX_NODES: usize = 200;
const MAX_LOCALS: usize = 8;
/// Documents without a result after which the direct way is given up when none had one.
const GIVE_UP_AFTER: u32 = 64;
const DAY_MILLIS: i64 = 86_400_000;

/// A value with the numeric type that Java would give it.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Value<'a> {
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(&'a str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Number {
    I32,
    I64,
    F32,
    F64,
}

impl Value<'_> {
    const fn number(self) -> Option<Number> {
        match self {
            Self::I32(_) => Some(Number::I32),
            Self::I64(_) => Some(Number::I64),
            Self::F32(_) => Some(Number::F32),
            Self::F64(_) => Some(Number::F64),
            Self::Bool(_) | Self::Str(_) => None,
        }
    }

    const fn as_bool(self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    const fn to_i32(self) -> Option<i32> {
        match self {
            Self::I32(v) => Some(v),
            Self::I64(v) => Some(v as i32),
            Self::F32(v) => Some(v as i32),
            Self::F64(v) => Some(v as i32),
            Self::Bool(_) | Self::Str(_) => None,
        }
    }

    const fn to_i64(self) -> Option<i64> {
        match self {
            Self::I32(v) => Some(v as i64),
            Self::I64(v) => Some(v),
            Self::F32(v) => Some(v as i64),
            Self::F64(v) => Some(v as i64),
            Self::Bool(_) | Self::Str(_) => None,
        }
    }

    const fn to_f32(self) -> Option<f32> {
        match self {
            Self::I32(v) => Some(v as f32),
            Self::I64(v) => Some(v as f32),
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::Bool(_) | Self::Str(_) => None,
        }
    }

    const fn to_f64(self) -> Option<f64> {
        match self {
            Self::I32(v) => Some(v as f64),
            Self::I64(v) => Some(v as f64),
            Self::F32(v) => Some(v as f64),
            Self::F64(v) => Some(v),
            Self::Bool(_) | Self::Str(_) => None,
        }
    }
}

/// What the interpreter does with a value that is stored or cast.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Target {
    Number(Number),
    Bool,
    /// `def` holds a `float` as a `double`.
    Def,
    Str,
}

impl Target {
    const fn of(ty: &PainlessType) -> Option<Self> {
        Some(match ty {
            PainlessType::Int => Self::Number(Number::I32),
            PainlessType::Long => Self::Number(Number::I64),
            PainlessType::Float => Self::Number(Number::F32),
            PainlessType::Double => Self::Number(Number::F64),
            PainlessType::Boolean => Self::Bool,
            PainlessType::Def => Self::Def,
            PainlessType::String => Self::Str,
            _ => return None,
        })
    }

    fn store<'a>(self, value: Value<'a>) -> Option<Value<'a>> {
        Some(match self {
            Self::Number(Number::I32) => Value::I32(value.to_i32()?),
            Self::Number(Number::I64) => Value::I64(value.to_i64()?),
            Self::Number(Number::F32) => Value::F32(value.to_f32()?),
            Self::Number(Number::F64) => Value::F64(value.to_f64()?),
            Self::Bool => Value::Bool(value.as_bool()?),
            Self::Def => match value {
                Value::F32(v) => Value::F64(f64::from(v)),
                other => other,
            },
            Self::Str => match value {
                Value::Str(_) => value,
                _ => return None,
            },
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DatePart {
    Year,
    Month,
    DayOfMonth,
    DayOfYear,
    Hour,
    Minute,
    Second,
}

impl DatePart {
    fn of_getter(name: &str) -> Option<Self> {
        Some(match name {
            "getYear" => Self::Year,
            "getMonthValue" => Self::Month,
            "getDayOfMonth" => Self::DayOfMonth,
            "getDayOfYear" => Self::DayOfYear,
            "getHour" => Self::Hour,
            "getMinute" => Self::Minute,
            "getSecond" => Self::Second,
            _ => return None,
        })
    }

    fn of_property(name: &str) -> Option<Self> {
        Some(match name {
            "year" => Self::Year,
            "monthValue" => Self::Month,
            "dayOfMonth" => Self::DayOfMonth,
            "dayOfYear" => Self::DayOfYear,
            "hour" => Self::Hour,
            "minute" => Self::Minute,
            "second" => Self::Second,
            _ => return None,
        })
    }

    /// The part of an instant in UTC.
    fn read(self, millis: i64) -> Option<i32> {
        let seconds = millis.rem_euclid(DAY_MILLIS) / 1000;
        let part = match self {
            Self::Hour => seconds / 3600,
            Self::Minute => seconds / 60 % 60,
            Self::Second => seconds % 60,
            Self::Year | Self::Month | Self::DayOfMonth | Self::DayOfYear => {
                let (year, month, day) = civil_date(millis.div_euclid(DAY_MILLIS));
                match self {
                    // Years with another number of digits keep to the calendar of the interpreter.
                    _ if !(1..=9999).contains(&year) => return None,
                    Self::Year => year,
                    Self::Month => month,
                    Self::DayOfMonth => day,
                    _ => {
                        const BEFORE: [i64; 12] =
                            [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
                        let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
                        let before = BEFORE.get(usize::try_from(month - 1).ok()?)?;
                        before + day + i64::from(leap && month > 2)
                    }
                }
            }
        };
        i32::try_from(part).ok()
    }
}

/// Year, month and day of a day counted from 1970-01-01, in the Gregorian calendar.
const fn civil_date(days: i64) -> (i64, i64, i64) {
    // Years start in March here, so that the leap day is the last day of a year.
    let shifted = days + 719_468;
    let era = shifted.div_euclid(146_097);
    let day_of_era = shifted.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let march_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * march_month + 2) / 5 + 1;
    let month = if march_month < 10 {
        march_month + 3
    } else {
        march_month - 9
    };
    let year = year_of_era + era * 400 + if month <= 2 { 1 } else { 0 };
    (year, month, day)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MathCall {
    Log,
    Log10,
    Log1p,
    Sqrt,
    Exp,
    Floor,
    Ceil,
}

/// Overload that the compiler picked for `abs`, `min` and `max`.
type Overload = Number;

#[derive(Debug)]
enum Expr {
    Number(Value<'static>),
    Text(String),
    Score,
    Local(usize),
    DocValue(usize),
    DocSize(usize),
    DocDate(usize, DatePart),
    /// `toInstant().toEpochMilli()` of a date.
    DocMillis(usize),
    /// Length in UTF-16 units.
    Length(Box<Expr>),
    Store(Target, Box<Expr>),
    Not(Box<Expr>),
    Neg(Box<Expr>),
    Arithmetic(BinaryOp, Box<Expr>, Box<Expr>),
    Compare(BinaryOp, Box<Expr>, Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Choose(Box<Expr>, Box<Expr>, Box<Expr>),
    Math(MathCall, Box<Expr>),
    Pow(Box<Expr>, Box<Expr>),
    Abs(Overload, Box<Expr>),
    Extreme {
        max: bool,
        overload: Overload,
        left: Box<Expr>,
        right: Box<Expr>,
    },
}

#[derive(Debug)]
enum Step {
    Let(usize, Expr),
    If(Expr, Vec<Step>, Vec<Step>),
    Return(Expr),
}

/// A script that is evaluated on the loaded document without the interpreter.
#[derive(Debug)]
pub(crate) struct DirectScript {
    steps: Vec<Step>,
    /// Fields the script reads, with the place where the last document had them.
    fields: Vec<(String, Cell<usize>)>,
    /// Documents without a result while none had one; `None` once a document had one.
    misses: Option<u32>,
}

impl DirectScript {
    /// The direct form of `source`, or `None` when it is more than a plain calculation.
    pub(crate) fn compile(
        source: &str,
        context: ScriptContext,
        params: &BTreeMap<String, ScriptParam>,
    ) -> Option<Self> {
        let script = compile_to_ir(source, context).ok()?;
        let mut compiler = Compiler {
            params,
            fields: Vec::new(),
            scopes: vec![Vec::new()],
            locals: 0,
            nodes: 0,
        };
        let (last, before) = script.statements.split_last()?;
        let mut steps = Vec::with_capacity(script.statements.len());
        for statement in before {
            compiler.statement(statement, &mut steps)?;
        }
        // The value of the last expression is the result of the script.
        if let TypedStmt::Expr { expr, .. } = last {
            steps.push(Step::Return(compiler.expr(expr)?));
        } else {
            compiler.statement(last, &mut steps)?;
        }
        Some(Self {
            steps,
            fields: compiler
                .fields
                .into_iter()
                .map(|name| (name, Cell::new(0)))
                .collect(),
            misses: Some(0),
        })
    }

    /// `false` when no document so far had a result.
    pub(crate) const fn is_worth_trying(&self) -> bool {
        match self.misses {
            Some(misses) => misses < GIVE_UP_AFTER,
            None => true,
        }
    }

    /// The result for the document loaded in `bridge`, or `None` when the script has to run.
    pub(crate) fn number(
        &mut self,
        bridge: &SegmentDocValuesBridge<'_>,
        score: f32,
    ) -> Option<f64> {
        let result = self.run(bridge, score).and_then(Value::to_f64);
        self.count(result.is_some());
        result
    }

    /// [`Self::number`] for a script that decides.
    pub(crate) fn decision(&mut self, bridge: &SegmentDocValuesBridge<'_>) -> Option<bool> {
        let result = self.run(bridge, 0.0).and_then(Value::as_bool);
        self.count(result.is_some());
        result
    }

    /// [`Self::number`] for a result of any type.
    pub(crate) fn value(
        &mut self,
        bridge: &SegmentDocValuesBridge<'_>,
        score: f32,
    ) -> Option<ScriptValue> {
        let result = self.run(bridge, score).map(|value| match value {
            Value::I32(v) => ScriptValue::Int(i64::from(v)),
            Value::I64(v) => ScriptValue::Int(v),
            Value::F32(v) => ScriptValue::Float(f64::from(v)),
            Value::F64(v) => ScriptValue::Float(v),
            Value::Bool(v) => ScriptValue::Bool(v),
            Value::Str(v) => ScriptValue::String(v.to_owned()),
        });
        self.count(result.is_some());
        result
    }

    const fn count(&mut self, found: bool) {
        if found {
            self.misses = None;
        } else if let Some(misses) = &mut self.misses {
            *misses += 1;
        }
    }

    fn run<'a>(&'a self, bridge: &'a SegmentDocValuesBridge<'_>, score: f32) -> Option<Value<'a>> {
        let mut run = Run {
            fields: &self.fields,
            bridge,
            score,
            locals: [Value::Bool(false); MAX_LOCALS],
        };
        match run.steps(&self.steps)? {
            Flow::Return(value) => Some(value),
            Flow::Next => None,
        }
    }
}

struct Compiler<'p> {
    params: &'p BTreeMap<String, ScriptParam>,
    fields: Vec<String>,
    scopes: Vec<Vec<(String, usize)>>,
    locals: usize,
    nodes: usize,
}

impl Compiler<'_> {
    fn statement(&mut self, statement: &TypedStmt, out: &mut Vec<Step>) -> Option<()> {
        match statement {
            TypedStmt::Block(block) => {
                self.scopes.push(Vec::new());
                for statement in &block.statements {
                    self.statement(statement, out)?;
                }
                self.scopes.pop();
            }
            TypedStmt::VarDecl(declaration) => {
                for declarator in &declaration.declarators {
                    let target = Target::of(&declarator.ty)?;
                    let value = self.expr(declarator.init.as_ref()?)?;
                    if self.locals == MAX_LOCALS {
                        return None;
                    }
                    let slot = self.locals;
                    self.locals += 1;
                    self.scopes
                        .last_mut()?
                        .push((declarator.name.clone(), slot));
                    out.push(Step::Let(slot, Expr::Store(target, Box::new(value))));
                }
            }
            TypedStmt::If {
                condition,
                then_branch,
                else_branch,
                ..
            } => {
                let condition = self.expr(condition)?;
                let mut branch = |statement: &TypedStmt| {
                    let mut steps = Vec::new();
                    self.scopes.push(Vec::new());
                    self.statement(statement, &mut steps)?;
                    self.scopes.pop();
                    Some(steps)
                };
                let then_steps = branch(then_branch)?;
                let else_steps = match else_branch {
                    Some(statement) => branch(statement)?,
                    None => Vec::new(),
                };
                out.push(Step::If(condition, then_steps, else_steps));
            }
            TypedStmt::Return {
                value: Some(value), ..
            } => out.push(Step::Return(self.expr(value)?)),
            TypedStmt::Empty { .. } => {}
            _ => return None,
        }
        Some(())
    }

    fn local(&self, name: &str) -> Option<usize> {
        self.scopes
            .iter()
            .rev()
            .flat_map(|scope| scope.iter().rev())
            .find(|(known, _)| known == name)
            .map(|(_, slot)| *slot)
    }

    /// `true` for the global `name` that no local hides.
    fn is_global(&self, expr: &TypedExpr, name: &str) -> bool {
        matches!(&expr.kind, TypedExprKind::Ident { name: found } if found == name)
            && self.local(name).is_none()
    }

    /// The scalar that `params.name` or `params['name']` stands for.
    fn param(&self, expr: &TypedExpr) -> Option<&ScriptParam> {
        let (object, name) = match &expr.kind {
            TypedExprKind::Member {
                object, property, ..
            } => (object, property),
            TypedExprKind::Index { object, index, .. } => match &index.kind {
                TypedExprKind::Literal(Literal::String(name)) => (object, name),
                _ => return None,
            },
            _ => return None,
        };
        if self.is_global(object, "params") {
            self.params.get(name)
        } else {
            None
        }
    }

    /// The field of `doc['name']` or `doc[params.name]`.
    fn doc_field(&mut self, expr: &TypedExpr) -> Option<usize> {
        let TypedExprKind::Index {
            object,
            index,
            null_safe: false,
        } = &expr.kind
        else {
            return None;
        };
        if !self.is_global(object, "doc") {
            return None;
        }
        let name = match &index.kind {
            TypedExprKind::Literal(Literal::String(name)) => name.clone(),
            _ => match self.param(index)? {
                ScriptParam::String(name) => name.clone(),
                _ => return None,
            },
        };
        Some(
            self.fields
                .iter()
                .position(|known| *known == name)
                .unwrap_or_else(|| {
                    self.fields.push(name);
                    self.fields.len() - 1
                }),
        )
    }

    /// The field whose `.value` or `.getValue()` is read.
    fn doc_value(&mut self, expr: &TypedExpr) -> Option<usize> {
        match &expr.kind {
            TypedExprKind::Member {
                object,
                property,
                null_safe: false,
            } if property == "value" => self.doc_field(object),
            _ => {
                let (object, "getValue", []) = method_call(expr)? else {
                    return None;
                };
                self.doc_field(object)
            }
        }
    }

    fn boxed(&mut self, expr: &TypedExpr) -> Option<Box<Expr>> {
        self.expr(expr).map(Box::new)
    }

    fn expr(&mut self, expr: &TypedExpr) -> Option<Expr> {
        self.nodes += 1;
        if self.nodes > MAX_NODES {
            return None;
        }
        Some(match &expr.kind {
            TypedExprKind::Literal(literal) => match literal {
                Literal::Int(v) => Expr::Number(Value::I32(i32::try_from(*v).ok()?)),
                Literal::Long(v) => Expr::Number(Value::I64(*v)),
                Literal::Float(v) => Expr::Number(Value::F32(*v as f32)),
                Literal::Double(v) => Expr::Number(Value::F64(*v)),
                Literal::Bool(v) => Expr::Number(Value::Bool(*v)),
                Literal::String(v) => Expr::Text(v.clone()),
                Literal::Null | Literal::Regex(_) => return None,
            },
            TypedExprKind::Ident { name } => match self.local(name) {
                Some(slot) => Expr::Local(slot),
                None if name == "_score" => Expr::Score,
                None => return None,
            },
            TypedExprKind::Unary { op, operand } => match op {
                UnaryOp::Not => Expr::Not(self.boxed(operand)?),
                UnaryOp::Neg => Expr::Neg(self.boxed(operand)?),
                UnaryOp::Pos => self.expr(operand)?,
                _ => return None,
            },
            TypedExprKind::Binary { op, left, right } => {
                let (left, right) = (self.boxed(left)?, self.boxed(right)?);
                match op {
                    BinaryOp::And => Expr::And(left, right),
                    BinaryOp::Or => Expr::Or(left, right),
                    BinaryOp::Add
                    | BinaryOp::Sub
                    | BinaryOp::Mul
                    | BinaryOp::Div
                    | BinaryOp::Mod => Expr::Arithmetic(*op, left, right),
                    BinaryOp::Eq
                    | BinaryOp::NotEq
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge => Expr::Compare(*op, left, right),
                    _ => return None,
                }
            }
            TypedExprKind::Ternary {
                condition,
                then_expr,
                else_expr,
            } => {
                let target = Target::of(&expr.ty)?;
                let condition = self.boxed(condition)?;
                let mut branch =
                    |value: &TypedExpr| Some(Box::new(Expr::Store(target, self.boxed(value)?)));
                Expr::Choose(condition, branch(then_expr)?, branch(else_expr)?)
            }
            TypedExprKind::Cast {
                target_type,
                expr: inner,
                ..
            } => Expr::Store(Target::of(target_type)?, self.boxed(inner)?),
            TypedExprKind::Member { .. } | TypedExprKind::Index { .. } => self.access(expr)?,
            TypedExprKind::Call { .. } => self.call(expr)?,
            _ => return None,
        })
    }

    fn access(&mut self, expr: &TypedExpr) -> Option<Expr> {
        if let Some(param) = self.param(expr) {
            return Some(match param {
                ScriptParam::Bool(v) => Expr::Number(Value::Bool(*v)),
                ScriptParam::Int(v) => Expr::Number(Value::I64(*v)),
                ScriptParam::Float(v) => Expr::Number(Value::F64(*v)),
                ScriptParam::String(v) => Expr::Text(v.clone()),
                _ => return None,
            });
        }
        if let Some(field) = self.doc_value(expr) {
            return Some(Expr::DocValue(field));
        }
        let TypedExprKind::Member {
            object,
            property,
            null_safe: false,
        } = &expr.kind
        else {
            return None;
        };
        if let Some(field) = self.doc_value(object) {
            return DatePart::of_property(property).map(|part| Expr::DocDate(field, part));
        }
        let field = self.doc_field(object)?;
        match property.as_str() {
            "empty" => Some(is_empty(field)),
            _ => None,
        }
    }

    fn call(&mut self, expr: &TypedExpr) -> Option<Expr> {
        if let Some(field) = self.doc_value(expr) {
            return Some(Expr::DocValue(field));
        }
        let (object, method, arguments) = method_call(expr)?;
        if self.is_global(object, "Math") {
            return self.math(expr, method, arguments);
        }
        if let Some(field) = self.doc_field(object) {
            return match (method, arguments) {
                ("size", []) => Some(Expr::DocSize(field)),
                ("isEmpty", []) => Some(is_empty(field)),
                _ => None,
            };
        }
        if let Some(field) = self.doc_value(object)
            && let Some(part) = DatePart::of_getter(method).filter(|_| arguments.is_empty())
        {
            return Some(Expr::DocDate(field, part));
        }
        match (method, arguments) {
            ("toEpochMilli", []) => {
                let (date, "toInstant", []) = method_call(object)? else {
                    return None;
                };
                self.doc_value(date).map(Expr::DocMillis)
            }
            ("length", []) => Some(Expr::Length(self.boxed(object)?)),
            _ => None,
        }
    }

    fn math(&mut self, expr: &TypedExpr, method: &str, arguments: &[TypedExpr]) -> Option<Expr> {
        let TypedExprKind::Call { resolved, .. } = &expr.kind else {
            return None;
        };
        let overload = match resolved.as_ref().map(|method| &method.return_type) {
            Some(PainlessType::Int) => Number::I32,
            Some(PainlessType::Long) => Number::I64,
            Some(PainlessType::Float) => Number::F32,
            _ => Number::F64,
        };
        match arguments {
            [value] => {
                let value = self.boxed(value)?;
                let call = match method {
                    "abs" => return Some(Expr::Abs(overload, value)),
                    "log" => MathCall::Log,
                    "log10" => MathCall::Log10,
                    "log1p" => MathCall::Log1p,
                    "sqrt" => MathCall::Sqrt,
                    "exp" => MathCall::Exp,
                    "floor" => MathCall::Floor,
                    "ceil" => MathCall::Ceil,
                    _ => return None,
                };
                Some(Expr::Math(call, value))
            }
            [left, right] => {
                let (left, right) = (self.boxed(left)?, self.boxed(right)?);
                match method {
                    "pow" => Some(Expr::Pow(left, right)),
                    "min" | "max" => Some(Expr::Extreme {
                        max: method == "max",
                        overload,
                        left,
                        right,
                    }),
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

fn is_empty(field: usize) -> Expr {
    Expr::Compare(
        BinaryOp::Eq,
        Box::new(Expr::DocSize(field)),
        Box::new(Expr::Number(Value::I32(0))),
    )
}

/// Receiver, name and arguments of `receiver.name(arguments)`.
fn method_call(expr: &TypedExpr) -> Option<(&TypedExpr, &str, &[TypedExpr])> {
    let TypedExprKind::Call {
        callee,
        arguments,
        null_safe: false,
        ..
    } = &expr.kind
    else {
        return None;
    };
    let TypedExprKind::Member {
        object,
        property,
        null_safe: false,
    } = &callee.kind
    else {
        return None;
    };
    Some((object, property, arguments))
}

enum Flow<'a> {
    Next,
    Return(Value<'a>),
}

struct Run<'a, 's> {
    fields: &'a [(String, Cell<usize>)],
    bridge: &'a SegmentDocValuesBridge<'s>,
    score: f32,
    locals: [Value<'a>; MAX_LOCALS],
}

impl<'a> Run<'a, '_> {
    fn steps(&mut self, steps: &'a [Step]) -> Option<Flow<'a>> {
        for step in steps {
            match step {
                Step::Let(slot, value) => {
                    let value = self.eval(value)?;
                    *self.locals.get_mut(*slot)? = value;
                }
                Step::If(condition, then_steps, else_steps) => {
                    let branch = if self.eval(condition)?.as_bool()? {
                        then_steps
                    } else {
                        else_steps
                    };
                    if let Flow::Return(value) = self.steps(branch)? {
                        return Some(Flow::Return(value));
                    }
                }
                Step::Return(value) => return self.eval(value).map(Flow::Return),
            }
        }
        Some(Flow::Next)
    }

    fn field(&self, field: usize) -> Option<crate::script_exec::LoadedField<'a>> {
        let (name, place) = self.fields.get(field)?;
        self.bridge.loaded_field(name, place)
    }

    fn millis(&self, field: usize) -> Option<i64> {
        let field = self.field(field)?;
        if field.kind != DocValuesFieldKind::DateMillis {
            return None;
        }
        field.longs.iter().copied().min()
    }

    fn doc_value(&self, field: usize) -> Option<Value<'a>> {
        let field = self.field(field)?;
        match field.kind {
            DocValuesFieldKind::NumericLong => field.longs.iter().copied().min().map(Value::I64),
            DocValuesFieldKind::NumericDouble => match field.doubles {
                [value] => Some(Value::F64(*value)),
                _ => None,
            },
            DocValuesFieldKind::Boolean => match field.bools {
                [value] => Some(Value::Bool(*value)),
                _ => None,
            },
            // Sorted, so the first one is the smallest.
            DocValuesFieldKind::Keyword => field.keywords.first().map(|text| Value::Str(text)),
            _ => None,
        }
    }

    fn eval(&self, expr: &'a Expr) -> Option<Value<'a>> {
        Some(match expr {
            Expr::Number(value) => *value,
            Expr::Text(text) => Value::Str(text),
            Expr::Score => Value::F32(self.score),
            Expr::Local(slot) => *self.locals.get(*slot)?,
            Expr::DocValue(field) => self.doc_value(*field)?,
            Expr::DocSize(field) => Value::I32(i32::try_from(self.field(*field)?.len()?).ok()?),
            Expr::DocDate(field, part) => Value::I32(part.read(self.millis(*field)?)?),
            Expr::DocMillis(field) => Value::I64(self.millis(*field)?),
            Expr::Length(text) => match self.eval(text)? {
                Value::Str(text) if text.is_ascii() => Value::I32(i32::try_from(text.len()).ok()?),
                Value::Str(text) => Value::I32(i32::try_from(text.encode_utf16().count()).ok()?),
                _ => return None,
            },
            Expr::Store(target, value) => target.store(self.eval(value)?)?,
            Expr::Not(value) => Value::Bool(!self.eval(value)?.as_bool()?),
            Expr::Neg(value) => match self.eval(value)? {
                Value::I32(v) => Value::I32(v.wrapping_neg()),
                Value::I64(v) => Value::I64(v.wrapping_neg()),
                Value::F32(v) => Value::F32(-v),
                Value::F64(v) => Value::F64(-v),
                Value::Bool(_) | Value::Str(_) => return None,
            },
            Expr::Arithmetic(op, left, right) => {
                arithmetic(*op, self.eval(left)?, self.eval(right)?)?
            }
            Expr::Compare(op, left, right) => {
                Value::Bool(compare(*op, self.eval(left)?, self.eval(right)?)?)
            }
            Expr::And(left, right) => {
                Value::Bool(self.eval(left)?.as_bool()? && self.eval(right)?.as_bool()?)
            }
            Expr::Or(left, right) => {
                Value::Bool(self.eval(left)?.as_bool()? || self.eval(right)?.as_bool()?)
            }
            Expr::Choose(condition, then_value, else_value) => {
                if self.eval(condition)?.as_bool()? {
                    self.eval(then_value)?
                } else {
                    self.eval(else_value)?
                }
            }
            Expr::Math(call, value) => {
                let value = self.eval(value)?.to_f64()?;
                Value::F64(match call {
                    MathCall::Log => Math::log(value),
                    MathCall::Log10 => Math::log10(value),
                    MathCall::Log1p => Math::log1p(value),
                    MathCall::Sqrt => Math::sqrt(value),
                    MathCall::Exp => Math::exp(value),
                    MathCall::Floor => Math::floor(value),
                    MathCall::Ceil => Math::ceil(value),
                })
            }
            Expr::Pow(base, exponent) => Value::F64(Math::pow(
                self.eval(base)?.to_f64()?,
                self.eval(exponent)?.to_f64()?,
            )),
            Expr::Abs(overload, value) => absolute(*overload, self.eval(value)?)?,
            Expr::Extreme {
                max,
                overload,
                left,
                right,
            } => extreme(*max, *overload, self.eval(left)?, self.eval(right)?)?,
        })
    }
}

fn arithmetic<'a>(op: BinaryOp, left: Value<'a>, right: Value<'a>) -> Option<Value<'a>> {
    macro_rules! whole {
        ($kind:ident, $a:expr, $b:expr) => {{
            let (a, b) = ($a, $b);
            Value::$kind(match op {
                BinaryOp::Add => a.wrapping_add(b),
                BinaryOp::Sub => a.wrapping_sub(b),
                BinaryOp::Mul => a.wrapping_mul(b),
                BinaryOp::Div if b != 0 => a.wrapping_div(b),
                BinaryOp::Mod if b != 0 => a.wrapping_rem(b),
                _ => return None,
            })
        }};
    }
    macro_rules! real {
        ($kind:ident, $a:expr, $b:expr) => {{
            let (a, b) = ($a, $b);
            Value::$kind(match op {
                BinaryOp::Add => a + b,
                BinaryOp::Sub => a - b,
                BinaryOp::Mul => a * b,
                BinaryOp::Div => a / b,
                BinaryOp::Mod => a % b,
                _ => return None,
            })
        }};
    }
    Some(match left.number()?.max(right.number()?) {
        Number::I32 => whole!(I32, left.to_i32()?, right.to_i32()?),
        Number::I64 => whole!(I64, left.to_i64()?, right.to_i64()?),
        Number::F32 => real!(F32, left.to_f32()?, right.to_f32()?),
        Number::F64 => real!(F64, left.to_f64()?, right.to_f64()?),
    })
}

fn compare(op: BinaryOp, left: Value<'_>, right: Value<'_>) -> Option<bool> {
    let ordering = match (left, right) {
        (Value::Str(a), Value::Str(b)) if matches!(op, BinaryOp::Eq | BinaryOp::NotEq) => {
            Some(a.cmp(b))
        }
        (Value::Bool(a), Value::Bool(b)) if matches!(op, BinaryOp::Eq | BinaryOp::NotEq) => {
            Some(a.cmp(&b))
        }
        _ => {
            if left.number()?.max(right.number()?) <= Number::I64 {
                Some(left.to_i64()?.cmp(&right.to_i64()?))
            } else {
                left.to_f64()?.partial_cmp(&right.to_f64()?)
            }
        }
    };
    Some(match op {
        BinaryOp::Eq => ordering.is_some_and(std::cmp::Ordering::is_eq),
        BinaryOp::NotEq => !ordering.is_some_and(std::cmp::Ordering::is_eq),
        BinaryOp::Lt => ordering.is_some_and(std::cmp::Ordering::is_lt),
        BinaryOp::Le => ordering.is_some_and(std::cmp::Ordering::is_le),
        BinaryOp::Gt => ordering.is_some_and(std::cmp::Ordering::is_gt),
        BinaryOp::Ge => ordering.is_some_and(std::cmp::Ordering::is_ge),
        _ => return None,
    })
}

/// The type a `Math` function of any number calculates with: a `double` or `float` that arrives
/// wins over the overload the compiler picked.
fn math_type(overload: Overload, widest: Number) -> Overload {
    match widest {
        Number::F64 => Number::F64,
        Number::F32 if overload != Number::F64 => Number::F32,
        _ => overload,
    }
}

fn absolute<'a>(overload: Overload, value: Value<'a>) -> Option<Value<'a>> {
    let widest = value.number()?;
    // A single `float` stays one, whatever the overload.
    let ty = if widest == Number::F32 {
        Number::F32
    } else {
        math_type(overload, widest)
    };
    Some(match ty {
        Number::I32 => Value::I32(Math::abs_i32(value.to_i32()?)),
        Number::I64 => Value::I64(Math::abs_i64(value.to_i64()?)),
        Number::F32 => Value::F32(Math::abs_f32(value.to_f32()?)),
        Number::F64 => Value::F64(Math::abs_f64(value.to_f64()?)),
    })
}

fn extreme<'a>(
    max: bool,
    overload: Overload,
    left: Value<'a>,
    right: Value<'a>,
) -> Option<Value<'a>> {
    Some(
        match math_type(overload, left.number()?.max(right.number()?)) {
            Number::I32 => {
                let (a, b) = (left.to_i32()?, right.to_i32()?);
                Value::I32(if max { a.max(b) } else { a.min(b) })
            }
            Number::I64 => {
                let (a, b) = (left.to_i64()?, right.to_i64()?);
                Value::I64(if max { a.max(b) } else { a.min(b) })
            }
            Number::F32 => {
                let (a, b) = (left.to_f32()?, right.to_f32()?);
                Value::F32(if max {
                    Math::max_f32(a, b)
                } else {
                    Math::min_f32(a, b)
                })
            }
            Number::F64 => {
                let (a, b) = (left.to_f64()?, right.to_f64()?);
                Value::F64(if max {
                    Math::max_f64(a, b)
                } else {
                    Math::min_f64(a, b)
                })
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_direct(source: &str, context: ScriptContext) -> bool {
        let params = BTreeMap::from([
            ("w".to_owned(), ScriptParam::Int(3)),
            ("name".to_owned(), ScriptParam::String("i".to_owned())),
        ]);
        DirectScript::compile(source, context, &params).is_some()
    }

    #[test]
    fn usual_scripts_are_plain_calculations() {
        for source in [
            "_score * doc['i'].value",
            "_score * Math.log(2 + doc['i'].value) + params.w",
            "return doc[params.name].value / 2.0;",
            "doc['i'].size() == 0 ? 0 : doc['i'].value",
            "double a = doc['i'].value; if (a > 1) { return a } return Math.max(a, 1)",
            "Math.pow(0.5, (params.w - doc['t'].value.toInstant().toEpochMilli()) / 1000.0)",
        ] {
            assert!(is_direct(source, ScriptContext::Score), "{source}");
        }
        for source in [
            "doc['i'].value > params.w",
            "doc['k'].value == 'a' && !doc['b'].value",
            "doc['t'].value.getYear() == 2024 || doc['t'].value.monthValue < 3",
            "doc['k'].value.length() > 2",
        ] {
            assert!(is_direct(source, ScriptContext::Filter), "{source}");
        }
    }

    #[test]
    fn other_scripts_keep_to_the_interpreter() {
        for source in [
            "for (int i = 0; i < 3; i++) { } return 1",
            "def a = [1, 2]; return a[0]",
            "params.missing + 1",
            "Math.random()",
        ] {
            assert!(!is_direct(source, ScriptContext::Score), "{source}");
        }
    }

    #[test]
    fn date_parts_follow_the_calendar() {
        // 29 February 2024 13:14:15.678 and the last millisecond before the epoch.
        for (millis, parts) in [
            (1_709_212_455_678_i64, [2024, 2, 29, 60, 13, 14, 15]),
            (-1, [1969, 12, 31, 365, 23, 59, 59]),
            (0, [1970, 1, 1, 1, 0, 0, 0]),
        ] {
            let read = [
                DatePart::Year,
                DatePart::Month,
                DatePart::DayOfMonth,
                DatePart::DayOfYear,
                DatePart::Hour,
                DatePart::Minute,
                DatePart::Second,
            ]
            .map(|part| part.read(millis).unwrap_or_default());
            assert_eq!(read, parts, "{millis}");
        }
    }
}
