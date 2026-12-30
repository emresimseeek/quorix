//! Stateful streaming & join DataFusion `ExecutionPlan` operators bounded by
//! [`quorix_common::CircuitBreakerRegistry`] (`BreakerKind::Request`).
//!
//! When an operator's tracked in-memory state exceeds the configured circuit breaker
//! limit, execution fails cleanly with [`quorix_common::QuorixError::CircuitBreaking`]
//! (HTTP `429`) wrapped in [`DataFusionError::External`].

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fmt;
use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit};
use datafusion::common::{DataFusionError, Result as DfResult};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream,
};
use quorix_common::{
    BreakerKind, CircuitBreakerRegistry, MemoryReservation, QuorixError, QuorixResult,
};

use crate::ppl::ast::{LookupOutputMode, PplJoinType};
use crate::ppl::ir::{PplIrAggExpr, PplIrExpr, PplIrGroupExpr};
use crate::ppl_exec::functions::validate_ppl_expr_functions;
use crate::ppl_exec::ops::{
    CellValue, build_col_map, collect_rows, eval_ppl_expr, futures_stream_from_async,
    make_plan_properties, rows_to_batch,
};

/// Conservative fixed per-entry hash-map overhead billed to `CircuitBreakerRegistry`.
const ENTRY_OVERHEAD_BYTES: u64 = 64;

fn wrap_quorix_err(err: QuorixError) -> DataFusionError {
    DataFusionError::External(Box::new(err))
}

fn reserve_growth(guard: &mut MemoryReservation, bytes: u64) -> DfResult<()> {
    guard.grow(bytes).map_err(wrap_quorix_err)
}

fn row_approx_bytes(row: &[CellValue]) -> u64 {
    ENTRY_OVERHEAD_BYTES + row.iter().map(CellValue::approx_bytes).sum::<u64>()
}

fn agg_output_name(agg: &PplIrAggExpr) -> String {
    if let Some(alias) = &agg.alias {
        return alias.clone();
    }
    match &agg.expr {
        PplIrExpr::Call { name, args, .. } => {
            if let Some(PplIrExpr::Field { name: f, .. }) = args.first() {
                format!("{name}({f})")
            } else {
                format!("{name}()")
            }
        }
        _ => "agg".to_owned(),
    }
}

fn group_key_name(grp: &PplIrGroupExpr) -> String {
    if let Some(alias) = &grp.alias {
        return alias.clone();
    }
    match &grp.expr {
        PplIrExpr::Field { name, .. } => name.clone(),
        PplIrExpr::Span { field, .. } => field.clone(),
        _ => "group".to_owned(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum PplAggKind {
    Count,
    DistinctCount,
    Sum,
    Avg,
    Min,
    Max,
    VarSamp,
    VarPop,
    StddevSamp,
    StddevPop,
    Median,
    Percentile(f64),
    First,
    Last,
    List,
    Values,
    Take(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PplAggOrder {
    Numeric,
    Bool,
    Text,
}

fn agg_semantic_err(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: format!("SemanticCheckException: {}", reason.into()),
    }
}

pub(crate) fn parse_ppl_agg_spec(
    agg: &PplIrAggExpr,
) -> QuorixResult<(PplAggKind, String, Option<PplIrExpr>)> {
    let PplIrExpr::Call { name, args, .. } = &agg.expr else {
        return Err(agg_semantic_err(
            "Aggregation expression must be a function call",
        ));
    };
    let lower = name.to_ascii_lowercase();
    let kind = match lower.as_str() {
        "count" | "c" => PplAggKind::Count,
        "dc" | "distinct_count" | "distinct_count_approx" | "cardinality" | "dc_exact" => {
            PplAggKind::DistinctCount
        }
        "sum" => PplAggKind::Sum,
        "avg" | "mean" => PplAggKind::Avg,
        "min" => PplAggKind::Min,
        "max" => PplAggKind::Max,
        "var_samp" => PplAggKind::VarSamp,
        "var_pop" => PplAggKind::VarPop,
        "stddev_samp" | "stddev" => PplAggKind::StddevSamp,
        "stddev_pop" => PplAggKind::StddevPop,
        "median" => PplAggKind::Median,
        "percentile" | "percentile_approx" => {
            if args.len() != 2 {
                return Err(agg_semantic_err(format!(
                    "Function [{name}] expects 2 arguments, got {}",
                    args.len()
                )));
            }
            let p = match &args[1] {
                PplIrExpr::Literal(crate::ppl::ast::PplLiteral::Int(i)) => *i as f64,
                PplIrExpr::Literal(crate::ppl::ast::PplLiteral::Float(f)) => *f,
                _ => {
                    return Err(agg_semantic_err(format!(
                        "Function [{name}] requires a numeric percentile literal as its second argument"
                    )));
                }
            };
            if !(0.0..=100.0).contains(&p) {
                return Err(agg_semantic_err(format!(
                    "Function [{name}] percentile must be between 0 and 100, got {p}"
                )));
            }
            PplAggKind::Percentile(p)
        }
        "first" | "earliest" => PplAggKind::First,
        "last" | "latest" => PplAggKind::Last,
        "list" => PplAggKind::List,
        "values" => PplAggKind::Values,
        "take" => {
            if !(1..=2).contains(&args.len()) {
                return Err(agg_semantic_err(format!(
                    "Function [{name}] expects 1 or 2 arguments, got {}",
                    args.len()
                )));
            }
            let limit = match args.get(1) {
                Some(PplIrExpr::Literal(crate::ppl::ast::PplLiteral::Int(n))) if *n > 0 => {
                    (*n as usize).min(1000)
                }
                None => 10,
                _ => {
                    return Err(agg_semantic_err(format!(
                        "Function [{name}] limit must be a positive integer"
                    )));
                }
            };
            PplAggKind::Take(limit)
        }
        _ => {
            return Err(agg_semantic_err(format!(
                "Unknown aggregation function [{name}]"
            )));
        }
    };
    if matches!(
        kind,
        PplAggKind::Sum
            | PplAggKind::Avg
            | PplAggKind::Min
            | PplAggKind::Max
            | PplAggKind::VarSamp
            | PplAggKind::VarPop
            | PplAggKind::StddevSamp
            | PplAggKind::StddevPop
            | PplAggKind::Median
            | PplAggKind::DistinctCount
            | PplAggKind::First
            | PplAggKind::Last
            | PplAggKind::List
            | PplAggKind::Values
    ) && args.len() != 1
    {
        return Err(agg_semantic_err(format!(
            "Function [{name}] expects 1 argument, got {}",
            args.len()
        )));
    }
    if matches!(kind, PplAggKind::Count) && args.len() > 1 {
        return Err(agg_semantic_err(format!(
            "Function [{name}] expects 0 or 1 arguments, got {}",
            args.len()
        )));
    }
    Ok((kind, name.clone(), args.first().cloned()))
}

pub(crate) fn is_ppl_integral_type(dt: &DataType) -> bool {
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
    )
}

pub(crate) fn is_ppl_numeric_type(dt: &DataType) -> bool {
    is_ppl_integral_type(dt) || matches!(dt, DataType::Float32 | DataType::Float64)
}

pub(crate) fn is_ppl_temporal_type(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Date32 | DataType::Date64 | DataType::Timestamp(_, _)
    )
}

pub(crate) fn is_ppl_text_type(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Dictionary(_, _)
    )
}

fn normalize_ppl_agg_type(dt: DataType) -> DataType {
    match dt {
        DataType::Date32 | DataType::Date64 => DataType::Timestamp(TimeUnit::Millisecond, None),
        DataType::Timestamp(_, tz) => DataType::Timestamp(TimeUnit::Millisecond, tz),
        other => other,
    }
}

pub(crate) fn ppl_mapped_field_type(field: &Field) -> DataType {
    if let Some(ft) = field.metadata().get("quorix.field_type") {
        match ft.as_str() {
            "byte" => return DataType::Int8,
            "short" => return DataType::Int16,
            "integer" | "int" => return DataType::Int32,
            "long" | "i64" => return DataType::Int64,
            "unsigned_long" => return DataType::UInt64,
            "float" | "half_float" => return DataType::Float32,
            "double" | "f64" | "scaled_float" => return DataType::Float64,
            "boolean" | "bool" => return DataType::Boolean,
            "date" | "date_nanos" | "timestamp" => {
                return DataType::Timestamp(TimeUnit::Millisecond, None);
            }
            _ => {}
        }
    }
    field.data_type().clone()
}

pub(crate) fn ppl_expr_data_type(expr: &PplIrExpr, schema: &Schema) -> Option<(DataType, String)> {
    match expr {
        PplIrExpr::Field { name, .. } => {
            let field = schema.field_with_name(name).ok()?;
            let dt = ppl_mapped_field_type(field);
            let label = field
                .metadata()
                .get("quorix.field_type")
                .cloned()
                .unwrap_or_else(|| arrow_type_label(&dt).to_owned());
            Some((dt, label))
        }
        PplIrExpr::Literal(lit) => {
            use crate::ppl::ast::PplLiteral;
            let (dt, label) = match lit {
                PplLiteral::Int(_) | PplLiteral::Duration(_, _) => (DataType::Int64, "long"),
                PplLiteral::Float(_) => (DataType::Float64, "double"),
                PplLiteral::Bool(_) => (DataType::Boolean, "boolean"),
                PplLiteral::String(_) => (DataType::Utf8, "string"),
                PplLiteral::Null => return None,
            };
            Some((dt, label.to_owned()))
        }
        _ => None,
    }
}

fn arrow_type_label(dt: &DataType) -> &'static str {
    match dt {
        DataType::Int8 => "byte",
        DataType::Int16 => "short",
        DataType::Int32 => "integer",
        DataType::Int64 => "long",
        DataType::UInt64 => "unsigned_long",
        DataType::Float32 => "float",
        DataType::Float64 => "double",
        DataType::Boolean => "boolean",
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Dictionary(_, _) => "string",
        DataType::Date32 | DataType::Date64 | DataType::Timestamp(_, _) => "timestamp",
        DataType::List(_) => "array",
        DataType::Struct(_) => "object",
        DataType::Null => "null",
        _ => "unsupported",
    }
}

pub(crate) fn ppl_agg_order(dt: Option<&DataType>) -> PplAggOrder {
    match dt {
        Some(d) if is_ppl_text_type(d) => PplAggOrder::Text,
        Some(DataType::Boolean) => PplAggOrder::Bool,
        _ => PplAggOrder::Numeric,
    }
}

pub(crate) fn ppl_agg_output_type(
    kind: PplAggKind,
    arg: Option<&PplIrExpr>,
    schema: &Schema,
    preserve_integral_sum: bool,
) -> DataType {
    let arg_dt = arg.and_then(|e| ppl_expr_data_type(e, schema).map(|(dt, _)| dt));
    match kind {
        PplAggKind::Count | PplAggKind::DistinctCount => DataType::Int64,
        PplAggKind::Sum => {
            if preserve_integral_sum && arg_dt.as_ref().is_some_and(is_ppl_integral_type) {
                DataType::Int64
            } else {
                DataType::Float64
            }
        }
        PplAggKind::Avg => match arg_dt {
            Some(dt) if is_ppl_temporal_type(&dt) => normalize_ppl_agg_type(dt),
            _ => DataType::Float64,
        },
        PplAggKind::Min | PplAggKind::Max | PplAggKind::First | PplAggKind::Last => {
            arg_dt.map_or(DataType::Float64, normalize_ppl_agg_type)
        }
        PplAggKind::VarSamp
        | PplAggKind::VarPop
        | PplAggKind::StddevSamp
        | PplAggKind::StddevPop => DataType::Float64,
        PplAggKind::Median | PplAggKind::Percentile(_) => arg_dt.map_or(DataType::Float64, |dt| {
            if is_ppl_integral_type(&dt) {
                DataType::Int64
            } else {
                DataType::Float64
            }
        }),
        PplAggKind::List | PplAggKind::Values | PplAggKind::Take(_) => {
            let inner = arg_dt.map_or(DataType::Utf8, normalize_ppl_agg_type);
            DataType::List(Arc::new(Field::new("item", inner, true)))
        }
    }
}

/// Validates aggregation function names and argument types against `schema` at plan time.
pub(crate) fn validate_ppl_aggs(aggs: &[PplIrAggExpr], schema: &Schema) -> QuorixResult<()> {
    for agg in aggs {
        let (kind, fn_name, arg) = parse_ppl_agg_spec(agg)?;
        let Some(ref expr) = arg else {
            continue;
        };
        validate_ppl_expr_functions(expr, schema)?;
        let Some((dt, label)) = ppl_expr_data_type(expr, schema) else {
            continue;
        };
        let arg_name = match expr {
            PplIrExpr::Field { name, .. } => name.as_str(),
            _ => "expression",
        };
        match kind {
            PplAggKind::Count
            | PplAggKind::DistinctCount
            | PplAggKind::First
            | PplAggKind::Last
            | PplAggKind::List
            | PplAggKind::Values
            | PplAggKind::Take(_) => {}
            PplAggKind::Sum
            | PplAggKind::VarSamp
            | PplAggKind::VarPop
            | PplAggKind::StddevSamp
            | PplAggKind::StddevPop
            | PplAggKind::Median
            | PplAggKind::Percentile(_) => {
                if !is_ppl_numeric_type(&dt) {
                    return Err(agg_semantic_err(format!(
                        "Aggregation [{fn_name}] requires a numeric field, got [{arg_name}] of type [{label}]"
                    )));
                }
            }
            PplAggKind::Avg => {
                if !is_ppl_numeric_type(&dt) && !is_ppl_temporal_type(&dt) {
                    return Err(agg_semantic_err(format!(
                        "Aggregation [{fn_name}] requires a numeric or timestamp field, got [{arg_name}] of type [{label}]"
                    )));
                }
            }
            PplAggKind::Min | PplAggKind::Max => {
                if !is_ppl_numeric_type(&dt)
                    && !is_ppl_temporal_type(&dt)
                    && !is_ppl_text_type(&dt)
                    && !matches!(dt, DataType::Boolean)
                {
                    return Err(agg_semantic_err(format!(
                        "Aggregation [{fn_name}] does not support field [{arg_name}] of type [{label}]"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn compare_agg_values(a: &CellValue, b: &CellValue, order: PplAggOrder) -> Ordering {
    match order {
        PplAggOrder::Text => a.to_display_string().cmp(&b.to_display_string()),
        PplAggOrder::Bool => a.as_bool().cmp(&b.as_bool()),
        PplAggOrder::Numeric => match (a, b) {
            (CellValue::Int(ia), CellValue::Int(ib)) => ia.cmp(ib),
            _ => a
                .as_f64()
                .zip(b.as_f64())
                .and_then(|(fa, fb)| fa.partial_cmp(&fb))
                .unwrap_or(Ordering::Equal),
        },
    }
}

fn coerce_agg_value(val: Option<CellValue>, out_type: &DataType) -> CellValue {
    match val {
        None => CellValue::Null,
        Some(CellValue::Float(f)) if is_ppl_integral_type(out_type) => CellValue::Int(f as i64),
        Some(CellValue::Int(i)) if matches!(out_type, DataType::Float32 | DataType::Float64) => {
            CellValue::Float(i as f64)
        }
        Some(other) => other,
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct RunningAgg {
    count: u64,
    non_null_count: u64,
    sum: f64,
    sum_sq: f64,
    min: Option<CellValue>,
    max: Option<CellValue>,
    first: Option<CellValue>,
    last: Option<CellValue>,
    distinct: BTreeSet<String>,
    nums: Vec<f64>,
    items: Vec<CellValue>,
    unique_items: BTreeMap<String, CellValue>,
}

impl RunningAgg {
    pub(crate) fn push(&mut self, kind: PplAggKind, val: &CellValue, order: PplAggOrder) {
        self.count += 1;
        match kind {
            PplAggKind::Count => {
                if !val.is_null() {
                    self.non_null_count += 1;
                }
            }
            PplAggKind::DistinctCount => {
                if !val.is_null() {
                    self.distinct.insert(val.key_string());
                }
            }
            PplAggKind::Sum | PplAggKind::Avg => {
                if let Some(v) = val.as_f64() {
                    self.non_null_count += 1;
                    self.sum += v;
                }
            }
            PplAggKind::VarSamp
            | PplAggKind::VarPop
            | PplAggKind::StddevSamp
            | PplAggKind::StddevPop => {
                if let Some(v) = val.as_f64()
                    && v.is_finite()
                {
                    self.non_null_count += 1;
                    self.sum += v;
                    self.sum_sq += v * v;
                }
            }
            PplAggKind::Median | PplAggKind::Percentile(_) => {
                if let Some(v) = val.as_f64()
                    && v.is_finite()
                {
                    self.nums.push(v);
                }
            }
            PplAggKind::First => {
                if !val.is_null() && self.first.is_none() {
                    self.first = Some(val.clone());
                }
            }
            PplAggKind::Last => {
                if !val.is_null() {
                    self.last = Some(val.clone());
                }
            }
            PplAggKind::List => {
                if !val.is_null() {
                    self.items.push(val.clone());
                }
            }
            PplAggKind::Values => {
                if !val.is_null() {
                    self.unique_items
                        .entry(val.key_string())
                        .or_insert_with(|| val.clone());
                }
            }
            PplAggKind::Take(limit) => {
                if !val.is_null() && self.items.len() < limit {
                    self.items.push(val.clone());
                }
            }
            PplAggKind::Min | PplAggKind::Max => {
                if val.is_null() {
                    return;
                }
                let candidate = match order {
                    PplAggOrder::Text => CellValue::Str(val.to_display_string()),
                    PplAggOrder::Bool => match val {
                        CellValue::Bool(b) => CellValue::Bool(*b),
                        _ => return,
                    },
                    PplAggOrder::Numeric => match val {
                        CellValue::Int(i) => CellValue::Int(*i),
                        CellValue::Float(f) if !f.is_nan() => CellValue::Float(*f),
                        _ => match val.as_f64() {
                            Some(f) if !f.is_nan() => CellValue::Float(f),
                            _ => return,
                        },
                    },
                };
                if self
                    .min
                    .as_ref()
                    .is_none_or(|cur| compare_agg_values(&candidate, cur, order) == Ordering::Less)
                {
                    self.min = Some(candidate.clone());
                }
                if self.max.as_ref().is_none_or(|cur| {
                    compare_agg_values(&candidate, cur, order) == Ordering::Greater
                }) {
                    self.max = Some(candidate);
                }
            }
        }
    }

    pub(crate) fn finalize(
        &self,
        kind: PplAggKind,
        has_arg: bool,
        out_type: &DataType,
        zero_when_empty_sum: bool,
    ) -> CellValue {
        match kind {
            PplAggKind::Count => {
                if has_arg {
                    CellValue::Int(self.non_null_count as i64)
                } else {
                    CellValue::Int(self.count as i64)
                }
            }
            PplAggKind::DistinctCount => CellValue::Int(self.distinct.len() as i64),
            PplAggKind::Sum => {
                if self.non_null_count == 0 {
                    if zero_when_empty_sum {
                        if is_ppl_integral_type(out_type) {
                            CellValue::Int(0)
                        } else {
                            CellValue::Float(0.0)
                        }
                    } else {
                        CellValue::Null
                    }
                } else if is_ppl_integral_type(out_type) {
                    CellValue::Int(self.sum as i64)
                } else {
                    CellValue::Float(self.sum)
                }
            }
            PplAggKind::Avg => {
                if self.non_null_count == 0 {
                    CellValue::Null
                } else if is_ppl_temporal_type(out_type) {
                    CellValue::Int((self.sum / self.non_null_count as f64) as i64)
                } else {
                    CellValue::Float(self.sum / self.non_null_count as f64)
                }
            }
            PplAggKind::VarPop => {
                if self.non_null_count == 0 {
                    CellValue::Null
                } else {
                    let n = self.non_null_count as f64;
                    let mean = self.sum / n;
                    CellValue::Float(((self.sum_sq / n) - mean * mean).max(0.0))
                }
            }
            PplAggKind::VarSamp => {
                if self.non_null_count < 2 {
                    CellValue::Null
                } else {
                    let n = self.non_null_count as f64;
                    let num = (self.sum_sq - (self.sum * self.sum) / n).max(0.0);
                    CellValue::Float(num / (n - 1.0))
                }
            }
            PplAggKind::StddevPop => {
                if self.non_null_count == 0 {
                    CellValue::Null
                } else {
                    let n = self.non_null_count as f64;
                    let mean = self.sum / n;
                    CellValue::Float(((self.sum_sq / n) - mean * mean).max(0.0).sqrt())
                }
            }
            PplAggKind::StddevSamp => {
                if self.non_null_count < 2 {
                    CellValue::Null
                } else {
                    let n = self.non_null_count as f64;
                    let num = (self.sum_sq - (self.sum * self.sum) / n).max(0.0);
                    CellValue::Float((num / (n - 1.0)).sqrt())
                }
            }
            PplAggKind::Median => {
                if self.nums.is_empty() {
                    if zero_when_empty_sum {
                        if is_ppl_integral_type(out_type) {
                            CellValue::Int(0)
                        } else {
                            CellValue::Float(0.0)
                        }
                    } else {
                        CellValue::Null
                    }
                } else {
                    coerce_agg_value(Some(compute_percentile(&self.nums, 50.0)), out_type)
                }
            }
            PplAggKind::Percentile(p) => {
                if self.nums.is_empty() {
                    if zero_when_empty_sum {
                        if is_ppl_integral_type(out_type) {
                            CellValue::Int(0)
                        } else {
                            CellValue::Float(0.0)
                        }
                    } else {
                        CellValue::Null
                    }
                } else {
                    coerce_agg_value(Some(compute_percentile(&self.nums, p)), out_type)
                }
            }
            PplAggKind::First => coerce_agg_value(self.first.clone(), out_type),
            PplAggKind::Last => coerce_agg_value(self.last.clone(), out_type),
            PplAggKind::List | PplAggKind::Take(_) => {
                if self.items.is_empty() && zero_when_empty_sum {
                    CellValue::Null
                } else {
                    CellValue::List(self.items.clone())
                }
            }
            PplAggKind::Values => {
                if self.unique_items.is_empty() && zero_when_empty_sum {
                    CellValue::Null
                } else {
                    CellValue::List(self.unique_items.values().cloned().collect())
                }
            }
            PplAggKind::Min => coerce_agg_value(self.min.clone(), out_type),
            PplAggKind::Max => coerce_agg_value(self.max.clone(), out_type),
        }
    }
}

fn compute_percentile(raw: &[f64], p: f64) -> CellValue {
    if raw.is_empty() {
        return CellValue::Null;
    }
    let mut sorted = raw.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let idx = ((p / 100.0) * (sorted.len() as f64)).floor() as usize;
    CellValue::Float(sorted[idx.min(sorted.len() - 1)])
}

/// Deduplicates input rows by `fields`, honoring `count`, `consecutive`, and `keep_empty`.
///
/// Tracks seen key memory in [`CircuitBreakerRegistry`] (`BreakerKind::Request`) and aborts
/// with HTTP `429` [`QuorixError::CircuitBreaking`] when the limit is exceeded.
#[derive(Debug)]
pub struct DedupExec {
    input: Arc<dyn ExecutionPlan>,
    count: u64,
    fields: Vec<String>,
    keep_empty: bool,
    consecutive: bool,
    breaker: Arc<CircuitBreakerRegistry>,
    schema: SchemaRef,
    props: Arc<PlanProperties>,
}

impl DedupExec {
    /// Creates a new [`DedupExec`] node.
    #[must_use]
    pub fn new(
        input: Arc<dyn ExecutionPlan>,
        count: u64,
        fields: Vec<String>,
        keep_empty: bool,
        consecutive: bool,
        breaker: Arc<CircuitBreakerRegistry>,
    ) -> Self {
        let schema = input.schema();
        let props = make_plan_properties(Arc::clone(&schema));
        Self {
            input,
            count: count.max(1),
            fields,
            keep_empty,
            consecutive,
            breaker,
            schema,
            props,
        }
    }
}

impl DisplayAs for DedupExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DedupExec: count={}, consecutive={}, keep_empty={}",
            self.count, self.consecutive, self.keep_empty
        )
    }
}

impl ExecutionPlan for DedupExec {
    fn name(&self) -> &str {
        "DedupExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let child = children
            .into_iter()
            .next()
            .ok_or_else(|| DataFusionError::Plan("DedupExec requires 1 child".to_owned()))?;
        Ok(Arc::new(Self::new(
            child,
            self.count,
            self.fields.clone(),
            self.keep_empty,
            self.consecutive,
            Arc::clone(&self.breaker),
        )))
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(
            &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion>,
    ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion> {
        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
    }

    fn execute(
        &self,
        _partition: usize,
        context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let input = Arc::clone(&self.input);
        let count_limit = self.count;
        let fields = self.fields.clone();
        let keep_empty = self.keep_empty;
        let consecutive = self.consecutive;
        let breaker = Arc::clone(&self.breaker);
        let output_schema = Arc::clone(&self.schema);
        Ok(futures_stream_from_async(
            output_schema.clone(),
            async move {
                let (in_schema, rows) = collect_rows(&input, context).await?;
                let col_map = build_col_map(&in_schema);
                let field_idxs: Vec<Option<usize>> =
                    fields.iter().map(|n| col_map.get(n).copied()).collect();

                let mut guard = breaker
                    .reserve(BreakerKind::Request, 0)
                    .map_err(wrap_quorix_err)?;

                let mut out = Vec::new();
                if consecutive {
                    let mut prev_key: Option<String> = None;
                    let mut run_count: u64 = 0;
                    for row in rows {
                        let any_null = field_idxs
                            .iter()
                            .any(|i| i.is_none_or(|idx| row[idx].is_null()));
                        if any_null {
                            if keep_empty {
                                out.push(row);
                            }
                            continue;
                        }
                        let key = field_idxs
                            .iter()
                            .map(|i| {
                                i.map_or_else(|| "\0NULL\0".to_owned(), |idx| row[idx].key_string())
                            })
                            .collect::<Vec<_>>()
                            .join("\x1e");
                        if prev_key.as_deref() == Some(key.as_str()) {
                            run_count += 1;
                            if run_count <= count_limit {
                                out.push(row);
                            }
                        } else {
                            let extra = ENTRY_OVERHEAD_BYTES + key.len() as u64;
                            reserve_growth(&mut guard, extra)?;
                            prev_key = Some(key);
                            run_count = 1;
                            out.push(row);
                        }
                    }
                } else {
                    let mut seen: HashMap<String, u64> = HashMap::new();
                    for row in rows {
                        let any_null = field_idxs
                            .iter()
                            .any(|i| i.is_none_or(|idx| row[idx].is_null()));
                        if any_null {
                            if keep_empty {
                                out.push(row);
                            }
                            continue;
                        }
                        let key = field_idxs
                            .iter()
                            .map(|i| {
                                i.map_or_else(|| "\0NULL\0".to_owned(), |idx| row[idx].key_string())
                            })
                            .collect::<Vec<_>>()
                            .join("\x1e");
                        if let Some(cnt) = seen.get_mut(&key) {
                            *cnt += 1;
                            if *cnt <= count_limit {
                                out.push(row);
                            }
                        } else {
                            let extra = ENTRY_OVERHEAD_BYTES + key.len() as u64;
                            reserve_growth(&mut guard, extra)?;
                            seen.insert(key, 1);
                            out.push(row);
                        }
                    }
                }
                drop(guard);
                rows_to_batch(&output_schema, &out)
            },
        ))
    }
}

/// Computes group aggregations (`count`, `sum`, `avg`, `min`, `max`) while preserving every
/// input row and appending the computed stat columns.
#[derive(Debug)]
pub struct EventStatsExec {
    input: Arc<dyn ExecutionPlan>,
    aggs: Vec<PplIrAggExpr>,
    by: Vec<PplIrGroupExpr>,
    breaker: Arc<CircuitBreakerRegistry>,
    schema: SchemaRef,
    props: Arc<PlanProperties>,
}

impl EventStatsExec {
    /// Creates a new [`EventStatsExec`] node.
    #[must_use]
    pub fn new(
        input: Arc<dyn ExecutionPlan>,
        aggs: Vec<PplIrAggExpr>,
        by: Vec<PplIrGroupExpr>,
        breaker: Arc<CircuitBreakerRegistry>,
    ) -> Self {
        let in_schema = input.schema();
        let mut fields: Vec<Field> = in_schema.fields().iter().map(|f| (**f).clone()).collect();
        for agg in &aggs {
            let name = agg_output_name(agg);
            let dt = match parse_ppl_agg_spec(agg) {
                Ok((kind, _, arg)) => ppl_agg_output_type(kind, arg.as_ref(), &in_schema, true),
                Err(_) => DataType::Float64,
            };
            if !fields.iter().any(|f| f.name() == &name) {
                fields.push(Field::new(name, dt, true));
            }
        }
        let schema = Arc::new(Schema::new(fields));
        let props = make_plan_properties(Arc::clone(&schema));
        Self {
            input,
            aggs,
            by,
            breaker,
            schema,
            props,
        }
    }
}

impl DisplayAs for EventStatsExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "EventStatsExec: {} agg(s)", self.aggs.len())
    }
}

impl ExecutionPlan for EventStatsExec {
    fn name(&self) -> &str {
        "EventStatsExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let child = children
            .into_iter()
            .next()
            .ok_or_else(|| DataFusionError::Plan("EventStatsExec requires 1 child".to_owned()))?;
        Ok(Arc::new(Self::new(
            child,
            self.aggs.clone(),
            self.by.clone(),
            Arc::clone(&self.breaker),
        )))
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(
            &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion>,
    ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion> {
        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
    }

    fn execute(
        &self,
        _partition: usize,
        context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let input = Arc::clone(&self.input);
        let aggs = self.aggs.clone();
        let by = self.by.clone();
        let breaker = Arc::clone(&self.breaker);
        let output_schema = Arc::clone(&self.schema);
        Ok(futures_stream_from_async(
            output_schema.clone(),
            async move {
                let plan_schema = input.schema();
                let mut specs = Vec::with_capacity(aggs.len());
                for a in &aggs {
                    let (k, _, arg) = parse_ppl_agg_spec(a).map_err(wrap_quorix_err)?;
                    let arg_dt = arg
                        .as_ref()
                        .and_then(|e| ppl_expr_data_type(e, &plan_schema).map(|(dt, _)| dt));
                    let order = ppl_agg_order(arg_dt.as_ref());
                    let out_type = ppl_agg_output_type(k, arg.as_ref(), &plan_schema, true);
                    specs.push((k, arg, agg_output_name(a), order, out_type));
                }

                let (in_schema, mut rows) = collect_rows(&input, context).await?;
                let col_map = build_col_map(&in_schema);

                let mut guard = breaker
                    .reserve(BreakerKind::Request, 0)
                    .map_err(wrap_quorix_err)?;

                let mut group_states: HashMap<String, Vec<RunningAgg>> = HashMap::new();
                let mut row_keys: Vec<String> = Vec::with_capacity(rows.len());

                for row in &rows {
                    let key = if by.is_empty() {
                        String::new()
                    } else {
                        by.iter()
                            .map(|g| eval_ppl_expr(&g.expr, &col_map, row).key_string())
                            .collect::<Vec<_>>()
                            .join("\x1e")
                    };
                    if !group_states.contains_key(&key) {
                        let extra = ENTRY_OVERHEAD_BYTES
                            + key.len() as u64
                            + (specs.len() as u64 * std::mem::size_of::<RunningAgg>() as u64);
                        reserve_growth(&mut guard, extra)?;
                        group_states.insert(key.clone(), vec![RunningAgg::default(); specs.len()]);
                    }
                    let states = group_states.get_mut(&key).expect("group inserted");
                    for (i, (kind, arg, _, order, _)) in specs.iter().enumerate() {
                        let val = arg
                            .as_ref()
                            .map_or(CellValue::Int(1), |e| eval_ppl_expr(e, &col_map, row));
                        states[i].push(*kind, &val, *order);
                    }
                    row_keys.push(key);
                }

                let out_col_map = build_col_map(&output_schema);
                let base_len = in_schema.fields().len();
                for (row, key) in rows.iter_mut().zip(row_keys.iter()) {
                    row.resize(output_schema.fields().len(), CellValue::Null);
                    let states = &group_states[key];
                    for (i, (kind, arg, name, _, out_type)) in specs.iter().enumerate() {
                        let idx = out_col_map.get(name).copied().unwrap_or(base_len + i);
                        row[idx] = states[i].finalize(*kind, arg.is_some(), out_type, false);
                    }
                }

                drop(guard);
                rows_to_batch(&output_schema, &rows)
            },
        ))
    }
}

/// Computes running cumulative or sliding-window aggregations row-by-row bounded by
/// [`CircuitBreakerRegistry`] (`BreakerKind::Request`).
#[derive(Debug)]
pub struct StreamStatsExec {
    input: Arc<dyn ExecutionPlan>,
    current: bool,
    window: Option<u64>,
    global: bool,
    aggs: Vec<PplIrAggExpr>,
    by: Vec<PplIrGroupExpr>,
    breaker: Arc<CircuitBreakerRegistry>,
    schema: SchemaRef,
    props: Arc<PlanProperties>,
}

impl StreamStatsExec {
    /// Creates a new [`StreamStatsExec`] node.
    #[must_use]
    pub fn new(
        input: Arc<dyn ExecutionPlan>,
        current: bool,
        window: Option<u64>,
        global: bool,
        aggs: Vec<PplIrAggExpr>,
        by: Vec<PplIrGroupExpr>,
        breaker: Arc<CircuitBreakerRegistry>,
    ) -> Self {
        let in_schema = input.schema();
        let mut fields: Vec<Field> = in_schema.fields().iter().map(|f| (**f).clone()).collect();
        for agg in &aggs {
            let name = agg_output_name(agg);
            let dt = match parse_ppl_agg_spec(agg) {
                Ok((kind, _, arg)) => ppl_agg_output_type(kind, arg.as_ref(), &in_schema, true),
                Err(_) => DataType::Float64,
            };
            if !fields.iter().any(|f| f.name() == &name) {
                fields.push(Field::new(name, dt, true));
            }
        }
        let schema = Arc::new(Schema::new(fields));
        let props = make_plan_properties(Arc::clone(&schema));
        Self {
            input,
            current,
            window,
            global,
            aggs,
            by,
            breaker,
            schema,
            props,
        }
    }
}

impl DisplayAs for StreamStatsExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "StreamStatsExec: current={}, window={:?}, global={}",
            self.current, self.window, self.global
        )
    }
}

impl ExecutionPlan for StreamStatsExec {
    fn name(&self) -> &str {
        "StreamStatsExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let child = children
            .into_iter()
            .next()
            .ok_or_else(|| DataFusionError::Plan("StreamStatsExec requires 1 child".to_owned()))?;
        Ok(Arc::new(Self::new(
            child,
            self.current,
            self.window,
            self.global,
            self.aggs.clone(),
            self.by.clone(),
            Arc::clone(&self.breaker),
        )))
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(
            &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion>,
    ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion> {
        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
    }

    fn execute(
        &self,
        _partition: usize,
        context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let input = Arc::clone(&self.input);
        let current = self.current;
        let window = self.window.map(|w| w as usize);
        let global = self.global;
        let aggs = self.aggs.clone();
        let by = self.by.clone();
        let breaker = Arc::clone(&self.breaker);
        let output_schema = Arc::clone(&self.schema);
        Ok(futures_stream_from_async(
            output_schema.clone(),
            async move {
                let plan_schema = input.schema();
                let mut specs = Vec::with_capacity(aggs.len());
                for a in &aggs {
                    let (k, _, arg) = parse_ppl_agg_spec(a).map_err(wrap_quorix_err)?;
                    let arg_dt = arg
                        .as_ref()
                        .and_then(|e| ppl_expr_data_type(e, &plan_schema).map(|(dt, _)| dt));
                    let order = ppl_agg_order(arg_dt.as_ref());
                    let out_type = ppl_agg_output_type(k, arg.as_ref(), &plan_schema, true);
                    specs.push((k, arg, agg_output_name(a), order, out_type));
                }

                let (in_schema, mut rows) = collect_rows(&input, context).await?;
                let col_map = build_col_map(&in_schema);
                let out_col_map = build_col_map(&output_schema);
                let base_len = in_schema.fields().len();

                let mut guard = breaker
                    .reserve(BreakerKind::Request, 0)
                    .map_err(wrap_quorix_err)?;

                // Track per-group history buffer for sliding window or cumulative accumulators.
                let mut histories: HashMap<String, VecDeque<Vec<CellValue>>> = HashMap::new();
                let mut cumulatives: HashMap<String, Vec<RunningAgg>> = HashMap::new();

                for row in &mut rows {
                    let key = if by.is_empty() {
                        String::new()
                    } else {
                        let _ = global;
                        by.iter()
                            .map(|g| eval_ppl_expr(&g.expr, &col_map, row).key_string())
                            .collect::<Vec<_>>()
                            .join("\x1e")
                    };

                    let agg_vals: Vec<CellValue> = specs
                        .iter()
                        .map(|(_, arg, _, _, _)| {
                            arg.as_ref()
                                .map_or(CellValue::Int(1), |e| eval_ppl_expr(e, &col_map, row))
                        })
                        .collect();

                    let computed: Vec<CellValue> = if let Some(win_size) = window {
                        let deque = if let Some(d) = histories.get_mut(&key) {
                            d
                        } else {
                            let extra = ENTRY_OVERHEAD_BYTES + key.len() as u64;
                            reserve_growth(&mut guard, extra)?;
                            histories.insert(key.clone(), VecDeque::new());
                            histories.get_mut(&key).expect("history inserted")
                        };

                        if current {
                            let entry_bytes = row_approx_bytes(&agg_vals);
                            reserve_growth(&mut guard, entry_bytes)?;
                            deque.push_back(agg_vals);
                            while deque.len() > win_size {
                                if let Some(evicted) = deque.pop_front() {
                                    guard.shrink(row_approx_bytes(&evicted));
                                }
                            }
                            specs
                                .iter()
                                .enumerate()
                                .map(|(i, (kind, arg, _, order, out_type))| {
                                    let mut acc = RunningAgg::default();
                                    for item in deque.iter() {
                                        acc.push(*kind, &item[i], *order);
                                    }
                                    acc.finalize(*kind, arg.is_some(), out_type, false)
                                })
                                .collect()
                        } else {
                            let out_vals: Vec<CellValue> = specs
                                .iter()
                                .enumerate()
                                .map(|(i, (kind, arg, _, order, out_type))| {
                                    let mut acc = RunningAgg::default();
                                    for item in deque.iter() {
                                        acc.push(*kind, &item[i], *order);
                                    }
                                    acc.finalize(*kind, arg.is_some(), out_type, false)
                                })
                                .collect();
                            let entry_bytes = row_approx_bytes(&agg_vals);
                            reserve_growth(&mut guard, entry_bytes)?;
                            deque.push_back(agg_vals);
                            while deque.len() > win_size {
                                if let Some(evicted) = deque.pop_front() {
                                    guard.shrink(row_approx_bytes(&evicted));
                                }
                            }
                            out_vals
                        }
                    } else {
                        let states = if let Some(s) = cumulatives.get_mut(&key) {
                            s
                        } else {
                            let extra = ENTRY_OVERHEAD_BYTES
                                + key.len() as u64
                                + (specs.len() as u64 * std::mem::size_of::<RunningAgg>() as u64);
                            reserve_growth(&mut guard, extra)?;
                            cumulatives
                                .insert(key.clone(), vec![RunningAgg::default(); specs.len()]);
                            cumulatives.get_mut(&key).expect("cumulative inserted")
                        };

                        if current {
                            for (i, (kind, _, _, order, _)) in specs.iter().enumerate() {
                                states[i].push(*kind, &agg_vals[i], *order);
                            }
                        }
                        let out_vals: Vec<CellValue> = specs
                            .iter()
                            .enumerate()
                            .map(|(i, (kind, arg, _, _, out_type))| {
                                states[i].finalize(*kind, arg.is_some(), out_type, false)
                            })
                            .collect();
                        if !current {
                            for (i, (kind, _, _, order, _)) in specs.iter().enumerate() {
                                states[i].push(*kind, &agg_vals[i], *order);
                            }
                        }
                        out_vals
                    };

                    row.resize(output_schema.fields().len(), CellValue::Null);
                    for (i, (_, _, name, _, _)) in specs.iter().enumerate() {
                        let idx = out_col_map.get(name).copied().unwrap_or(base_len + i);
                        row[idx] = computed[i].clone();
                    }
                }

                drop(guard);
                rows_to_batch(&output_schema, &rows)
            },
        ))
    }
}

/// Hash `join` (`inner`/`left`/`outer`/`right`/`semi`/`anti`) and `append` (union-by-name)
/// operator bounded by [`CircuitBreakerRegistry`] (`BreakerKind::Request`).
#[derive(Debug)]
pub struct JoinAppendExec {
    left: Arc<dyn ExecutionPlan>,
    right: Arc<dyn ExecutionPlan>,
    mode: JoinAppendMode,
    breaker: Arc<CircuitBreakerRegistry>,
    schema: SchemaRef,
    props: Arc<PlanProperties>,
}

#[derive(Debug, Clone)]
enum JoinAppendMode {
    Join {
        join_type: PplJoinType,
        on: Option<PplIrExpr>,
    },
    Append,
}

impl JoinAppendExec {
    /// Creates a new hash-join [`JoinAppendExec`] node.
    #[must_use]
    pub fn new_join(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        join_type: PplJoinType,
        on: Option<PplIrExpr>,
        breaker: Arc<CircuitBreakerRegistry>,
    ) -> Self {
        let mut fields: Vec<Field> = left
            .schema()
            .fields()
            .iter()
            .map(|f| (**f).clone())
            .collect();
        if !matches!(join_type, PplJoinType::Semi | PplJoinType::Anti) {
            for f in right.schema().fields() {
                if !fields.iter().any(|lf| lf.name() == f.name()) {
                    fields.push((**f).clone());
                }
            }
        }
        let schema = Arc::new(Schema::new(fields));
        let props = make_plan_properties(Arc::clone(&schema));
        Self {
            left,
            right,
            mode: JoinAppendMode::Join { join_type, on },
            breaker,
            schema,
            props,
        }
    }

    /// Creates a new `append` (union-by-name) [`JoinAppendExec`] node.
    #[must_use]
    pub fn new_append(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        breaker: Arc<CircuitBreakerRegistry>,
    ) -> Self {
        let mut fields: Vec<Field> = left
            .schema()
            .fields()
            .iter()
            .map(|f| (**f).clone())
            .collect();
        for f in right.schema().fields() {
            if !fields.iter().any(|lf| lf.name() == f.name()) {
                fields.push((**f).clone());
            }
        }
        let schema = Arc::new(Schema::new(fields));
        let props = make_plan_properties(Arc::clone(&schema));
        Self {
            left,
            right,
            mode: JoinAppendMode::Append,
            breaker,
            schema,
            props,
        }
    }
}

impl DisplayAs for JoinAppendExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.mode {
            JoinAppendMode::Join { join_type, .. } => {
                write!(f, "JoinAppendExec: join={join_type:?}")
            }
            JoinAppendMode::Append => write!(f, "JoinAppendExec: append"),
        }
    }
}

impl ExecutionPlan for JoinAppendExec {
    fn name(&self) -> &str {
        "JoinAppendExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.left, &self.right]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let mut iter = children.into_iter();
        let left = iter.next().ok_or_else(|| {
            DataFusionError::Plan("JoinAppendExec requires 2 children".to_owned())
        })?;
        let right = iter.next().ok_or_else(|| {
            DataFusionError::Plan("JoinAppendExec requires 2 children".to_owned())
        })?;
        Ok(Arc::new(Self {
            left,
            right,
            mode: self.mode.clone(),
            breaker: Arc::clone(&self.breaker),
            schema: Arc::clone(&self.schema),
            props: Arc::clone(&self.props),
        }))
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(
            &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion>,
    ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion> {
        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
    }

    fn execute(
        &self,
        _partition: usize,
        context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let left_plan = Arc::clone(&self.left);
        let right_plan = Arc::clone(&self.right);
        let mode = self.mode.clone();
        let breaker = Arc::clone(&self.breaker);
        let output_schema = Arc::clone(&self.schema);
        Ok(futures_stream_from_async(
            output_schema.clone(),
            async move {
                let (left_schema, left_rows) =
                    collect_rows(&left_plan, Arc::clone(&context)).await?;
                let (right_schema, right_rows) = collect_rows(&right_plan, context).await?;
                let left_map = build_col_map(&left_schema);
                let right_map = build_col_map(&right_schema);
                let out_map = build_col_map(&output_schema);
                let out_len = output_schema.fields().len();

                match mode {
                    JoinAppendMode::Append => {
                        let mut out = Vec::with_capacity(left_rows.len() + right_rows.len());
                        for row in left_rows {
                            let mut out_row = vec![CellValue::Null; out_len];
                            for (name, &lidx) in &left_map {
                                if let Some(&oidx) = out_map.get(name) {
                                    out_row[oidx] = row[lidx].clone();
                                }
                            }
                            out.push(out_row);
                        }
                        for row in right_rows {
                            let mut out_row = vec![CellValue::Null; out_len];
                            for (name, &ridx) in &right_map {
                                if let Some(&oidx) = out_map.get(name) {
                                    out_row[oidx] = row[ridx].clone();
                                }
                            }
                            out.push(out_row);
                        }
                        rows_to_batch(&output_schema, &out)
                    }
                    JoinAppendMode::Join { join_type, on } => {
                        let (left_key_expr, right_key_expr) =
                            extract_join_keys(on.as_ref(), &left_schema, &right_schema);
                        let mut guard = breaker
                            .reserve(BreakerKind::Request, 0)
                            .map_err(wrap_quorix_err)?;

                        // Build side: right table hash map keyed by join key.
                        let mut build_map: HashMap<String, Vec<usize>> = HashMap::new();
                        for (ridx, rrow) in right_rows.iter().enumerate() {
                            let key = eval_join_key(&right_key_expr, &right_map, rrow);
                            let bytes = row_approx_bytes(rrow) + key.len() as u64;
                            reserve_growth(&mut guard, bytes)?;
                            build_map.entry(key).or_default().push(ridx);
                        }

                        let mut right_matched = vec![false; right_rows.len()];
                        let mut out = Vec::new();

                        let combine = |lrow: Option<&[CellValue]>, rrow: Option<&[CellValue]>| {
                            let mut out_row = vec![CellValue::Null; out_len];
                            if let Some(l) = lrow {
                                for (name, &lidx) in &left_map {
                                    if let Some(&oidx) = out_map.get(name) {
                                        out_row[oidx] = l[lidx].clone();
                                    }
                                }
                            }
                            if let Some(r) = rrow {
                                for (name, &ridx) in &right_map {
                                    if let Some(&oidx) = out_map.get(name)
                                        && out_row[oidx].is_null()
                                    {
                                        out_row[oidx] = r[ridx].clone();
                                    }
                                }
                            }
                            out_row
                        };

                        for lrow in &left_rows {
                            let key = eval_join_key(&left_key_expr, &left_map, lrow);
                            let matches = build_map.get(&key);
                            match join_type {
                                PplJoinType::Semi => {
                                    if matches.is_some_and(|m| !m.is_empty()) {
                                        out.push(lrow.clone());
                                    }
                                }
                                PplJoinType::Anti => {
                                    if matches.is_none_or(Vec::is_empty) {
                                        out.push(lrow.clone());
                                    }
                                }
                                PplJoinType::Inner => {
                                    if let Some(idxs) = matches {
                                        for &ridx in idxs {
                                            right_matched[ridx] = true;
                                            out.push(combine(Some(lrow), Some(&right_rows[ridx])));
                                        }
                                    }
                                }
                                PplJoinType::Left => {
                                    if let Some(idxs) = matches {
                                        for &ridx in idxs {
                                            right_matched[ridx] = true;
                                            out.push(combine(Some(lrow), Some(&right_rows[ridx])));
                                        }
                                    } else {
                                        out.push(combine(Some(lrow), None));
                                    }
                                }
                                PplJoinType::Outer => {
                                    if let Some(idxs) = matches {
                                        for &ridx in idxs {
                                            right_matched[ridx] = true;
                                            out.push(combine(Some(lrow), Some(&right_rows[ridx])));
                                        }
                                    } else {
                                        out.push(combine(Some(lrow), None));
                                    }
                                }
                                PplJoinType::Right => {
                                    if let Some(idxs) = matches {
                                        for &ridx in idxs {
                                            right_matched[ridx] = true;
                                            out.push(combine(Some(lrow), Some(&right_rows[ridx])));
                                        }
                                    }
                                }
                            }
                        }

                        if matches!(join_type, PplJoinType::Outer | PplJoinType::Right) {
                            for (ridx, matched) in right_matched.into_iter().enumerate() {
                                if !matched {
                                    out.push(combine(None, Some(&right_rows[ridx])));
                                }
                            }
                        }

                        drop(guard);
                        rows_to_batch(&output_schema, &out)
                    }
                }
            },
        ))
    }
}

fn strip_qualifier(name: &str) -> &str {
    name.rsplit_once('.').map_or(name, |(_, col)| col)
}

fn extract_join_keys(
    on: Option<&PplIrExpr>,
    left_schema: &Schema,
    right_schema: &Schema,
) -> (Vec<String>, Vec<String>) {
    if let Some(PplIrExpr::Binary { left, right, .. }) = on
        && let (PplIrExpr::Field { name: lname, .. }, PplIrExpr::Field { name: rname, .. }) =
            (left.as_ref(), right.as_ref())
    {
        return (
            vec![strip_qualifier(lname).to_owned()],
            vec![strip_qualifier(rname).to_owned()],
        );
    }
    // Natural join fallback on shared column names (excluding `_score`).
    let shared: Vec<String> = left_schema
        .fields()
        .iter()
        .map(|f| f.name())
        .filter(|name| name.as_str() != "_score" && right_schema.index_of(name).is_ok())
        .cloned()
        .collect();
    (shared.clone(), shared)
}

fn eval_join_key(keys: &[String], col_map: &HashMap<String, usize>, row: &[CellValue]) -> String {
    keys.iter()
        .map(|k| {
            col_map
                .get(k)
                .map_or_else(|| "\0NULL\0".to_owned(), |&i| row[i].key_string())
        })
        .collect::<Vec<_>>()
        .join("\x1e")
}

/// Table-backed enrichment operator for `lookup <table> <join_field> [replace|append <fields>]`,
/// bounded by [`CircuitBreakerRegistry`] (`BreakerKind::Request`).
#[derive(Debug)]
pub struct LookupExec {
    input: Arc<dyn ExecutionPlan>,
    lookup_plan: Arc<dyn ExecutionPlan>,
    join_field: String,
    join_alias: Option<String>,
    output_mode: LookupOutputMode,
    output_fields: Vec<(String, Option<String>)>,
    breaker: Arc<CircuitBreakerRegistry>,
    schema: SchemaRef,
    props: Arc<PlanProperties>,
}

impl LookupExec {
    /// Creates a new [`LookupExec`] node.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        input: Arc<dyn ExecutionPlan>,
        lookup_plan: Arc<dyn ExecutionPlan>,
        join_field: String,
        join_alias: Option<String>,
        output_mode: Option<LookupOutputMode>,
        output_fields: Vec<(String, Option<String>)>,
        breaker: Arc<CircuitBreakerRegistry>,
    ) -> Self {
        let mut fields: Vec<Field> = input
            .schema()
            .fields()
            .iter()
            .map(|f| (**f).clone())
            .collect();
        let lookup_schema = lookup_plan.schema();
        if output_fields.is_empty() {
            for f in lookup_schema.fields() {
                if f.name() != &join_field
                    && f.name() != "_score"
                    && !fields.iter().any(|existing| existing.name() == f.name())
                {
                    fields.push((**f).clone());
                }
            }
        } else {
            for (src, alias) in &output_fields {
                let out_name = alias.as_deref().unwrap_or(src);
                if !fields.iter().any(|existing| existing.name() == out_name) {
                    let dt = lookup_schema
                        .field_with_name(src)
                        .map_or(DataType::Utf8, |f| f.data_type().clone());
                    fields.push(Field::new(out_name, dt, true));
                }
            }
        }
        let schema = Arc::new(Schema::new(fields));
        let props = make_plan_properties(Arc::clone(&schema));
        Self {
            input,
            lookup_plan,
            join_field,
            join_alias,
            output_mode: output_mode.unwrap_or(LookupOutputMode::Replace),
            output_fields,
            breaker,
            schema,
            props,
        }
    }
}

impl DisplayAs for LookupExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "LookupExec: join_field={}", self.join_field)
    }
}

impl ExecutionPlan for LookupExec {
    fn name(&self) -> &str {
        "LookupExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input, &self.lookup_plan]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let mut iter = children.into_iter();
        let input = iter
            .next()
            .ok_or_else(|| DataFusionError::Plan("LookupExec requires 2 children".to_owned()))?;
        let lookup_plan = iter
            .next()
            .ok_or_else(|| DataFusionError::Plan("LookupExec requires 2 children".to_owned()))?;
        Ok(Arc::new(Self::new(
            input,
            lookup_plan,
            self.join_field.clone(),
            self.join_alias.clone(),
            Some(self.output_mode),
            self.output_fields.clone(),
            Arc::clone(&self.breaker),
        )))
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(
            &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
        ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion>,
    ) -> DfResult<datafusion::common::tree_node::TreeNodeRecursion> {
        Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
    }

    fn execute(
        &self,
        _partition: usize,
        context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let input = Arc::clone(&self.input);
        let lookup_plan = Arc::clone(&self.lookup_plan);
        let join_field = self.join_field.clone();
        let input_key_field = self
            .join_alias
            .clone()
            .unwrap_or_else(|| self.join_field.clone());
        let output_mode = self.output_mode;
        let output_fields = self.output_fields.clone();
        let breaker = Arc::clone(&self.breaker);
        let output_schema = Arc::clone(&self.schema);
        Ok(futures_stream_from_async(
            output_schema.clone(),
            async move {
                let (in_schema, mut rows) = collect_rows(&input, Arc::clone(&context)).await?;
                let (lk_schema, lk_rows) = collect_rows(&lookup_plan, context).await?;
                let in_map = build_col_map(&in_schema);
                let lk_map = build_col_map(&lk_schema);
                let out_map = build_col_map(&output_schema);
                let lk_key_idx = lk_map.get(&join_field).copied();

                let mut guard = breaker
                    .reserve(BreakerKind::Request, 0)
                    .map_err(wrap_quorix_err)?;

                let mut table: HashMap<String, Vec<CellValue>> = HashMap::new();
                if let Some(kidx) = lk_key_idx {
                    for lrow in lk_rows {
                        let key = lrow[kidx].key_string();
                        let extra = row_approx_bytes(&lrow) + key.len() as u64;
                        reserve_growth(&mut guard, extra)?;
                        table.entry(key).or_insert(lrow);
                    }
                }

                let mapping: Vec<(String, String)> = if output_fields.is_empty() {
                    lk_schema
                        .fields()
                        .iter()
                        .map(|f| f.name())
                        .filter(|n| n.as_str() != join_field && n.as_str() != "_score")
                        .map(|n| (n.clone(), n.clone()))
                        .collect()
                } else {
                    output_fields
                        .iter()
                        .map(|(src, alias)| {
                            (src.clone(), alias.clone().unwrap_or_else(|| src.clone()))
                        })
                        .collect()
                };

                let in_key_idx = in_map
                    .get(&input_key_field)
                    .or_else(|| in_map.get(&join_field))
                    .copied();

                for row in &mut rows {
                    row.resize(output_schema.fields().len(), CellValue::Null);
                    if let Some(kidx) = in_key_idx {
                        let key = row[kidx].key_string();
                        if let Some(lrow) = table.get(&key) {
                            for (src, dst) in &mapping {
                                if let (Some(&sidx), Some(&didx)) =
                                    (lk_map.get(src), out_map.get(dst))
                                {
                                    let should_write = match output_mode {
                                        LookupOutputMode::Replace => true,
                                        LookupOutputMode::Append => row[didx].is_null(),
                                    };
                                    if should_write {
                                        row[didx] = lrow[sidx].clone();
                                    }
                                }
                            }
                        }
                    }
                }

                drop(guard);
                rows_to_batch(&output_schema, &rows)
            },
        ))
    }
}

/// Helper used by planner tests/diagnostics to construct group-by output column name.
#[allow(dead_code)]
pub(crate) fn _group_name_helper(g: &PplIrGroupExpr) -> String {
    group_key_name(g)
}
