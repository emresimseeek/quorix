//! Stateless/batch Arrow `RecordBatch` DataFusion `ExecutionPlan` operators for PPL:
//! `EvalExec`, `FillNullExec`, `SpathExec`, `MvExpandExec`, `TopRareExec`, and `ParseGrokRexExec`.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, BooleanArray, BooleanBuilder, Date32Array, Date64Array, DictionaryArray,
    Float32Array, Float64Array, Float64Builder, Int8Array, Int8Builder, Int16Array, Int16Builder,
    Int32Array, Int32Builder, Int64Array, Int64Builder, LargeStringArray, ListArray, StringArray,
    StringBuilder, StringDictionaryBuilder, StructArray, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampMillisecondBuilder, TimestampNanosecondArray,
    TimestampSecondArray, UInt32Array, UInt64Array, new_null_array,
};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit, UInt32Type};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{DataFusionError, Result as DfResult};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::EquivalenceProperties;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    SendableRecordBatchStream, collect as collect_plan,
};
use serde_json::Value as JsonValue;

use crate::ppl::ast::{PplBinaryOp, PplLiteral, PplUnaryOp};
use crate::ppl::ir::{PplIrEvalAssignment, PplIrExpr, PplIrFillNullMode};
use crate::ppl_exec::grok::{CompiledGrok, CompiledParse, CompiledRex};

/// Dynamic cell value used by custom PPL operators for type-uniform evaluation across
/// Arrow primitives, `Dictionary<UInt32, Utf8>`, and `List<T>` columns.
#[derive(Debug, Clone)]
pub(crate) enum CellValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<CellValue>),
    Struct(Vec<(String, CellValue)>),
}

impl CellValue {
    #[inline]
    pub(crate) fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    pub(crate) fn from_literal(lit: &PplLiteral) -> Self {
        match lit {
            PplLiteral::Null => Self::Null,
            PplLiteral::Bool(b) => Self::Bool(*b),
            PplLiteral::Int(i) => Self::Int(*i),
            PplLiteral::Float(f) => Self::Float(*f),
            PplLiteral::String(s) => Self::Str(s.clone()),
            PplLiteral::Duration(n, _) => Self::Int(*n),
        }
    }

    pub(crate) fn as_bool(&self) -> bool {
        match self {
            Self::Null => false,
            Self::Bool(b) => *b,
            Self::Int(i) => *i != 0,
            Self::Float(f) => *f != 0.0 && !f.is_nan(),
            Self::Str(s) => !s.is_empty() && !s.eq_ignore_ascii_case("false") && s != "0",
            Self::List(items) => !items.is_empty(),
            Self::Struct(fields) => !fields.is_empty(),
        }
    }

    pub(crate) fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(i) => Some(*i as f64),
            Self::Float(f) => Some(*f),
            Self::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            Self::Str(s) => s.trim().parse::<f64>().ok(),
            Self::Null | Self::List(_) | Self::Struct(_) => None,
        }
    }

    pub(crate) fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(i) => Some(*i),
            Self::Float(f) if f.is_finite() => Some(*f as i64),
            Self::Float(_) => None,
            Self::Bool(b) => Some(i64::from(*b)),
            Self::Str(s) => s.trim().parse::<i64>().ok(),
            Self::Null | Self::List(_) | Self::Struct(_) => None,
        }
    }

    pub(crate) fn to_display_string(&self) -> String {
        match self {
            Self::Null => String::new(),
            Self::Bool(b) => b.to_string(),
            Self::Int(i) => i.to_string(),
            Self::Float(f) => {
                if f.fract() == 0.0 && f.abs() < (i64::MAX as f64) {
                    format!("{}", *f as i64)
                } else {
                    f.to_string()
                }
            }
            Self::Str(s) => s.clone(),
            Self::List(items) => {
                let parts: Vec<String> = items.iter().map(Self::to_display_string).collect();
                parts.join(",")
            }
            Self::Struct(fields) => {
                let parts: Vec<String> = fields
                    .iter()
                    .filter(|(_, v)| !v.is_null())
                    .map(|(k, v)| format!("\"{k}\":{}", v.to_display_string()))
                    .collect();
                format!("{{{}}}", parts.join(","))
            }
        }
    }

    /// Canonical key string for hashing/grouping (`dedup`, `top`, `rare`, `eventstats`, `join`).
    pub(crate) fn key_string(&self) -> String {
        match self {
            Self::Null => "\0NULL\0".to_owned(),
            Self::Bool(b) => format!("b:{b}"),
            Self::Int(i) => format!("n:{i}"),
            Self::Float(f) => format!("f:{}", f.to_bits()),
            Self::Str(s) => format!("s:{s}"),
            Self::List(items) => {
                let inner: Vec<String> = items.iter().map(Self::key_string).collect();
                format!("l:[{}]", inner.join("\x1f"))
            }
            Self::Struct(fields) => {
                let inner: Vec<String> = fields
                    .iter()
                    .map(|(k, v)| format!("{k}={}", v.key_string()))
                    .collect();
                format!("o:{{{}}}", inner.join("\x1f"))
            }
        }
    }

    /// Approximate heap byte footprint used for `CircuitBreakerRegistry` accounting.
    pub(crate) fn approx_bytes(&self) -> u64 {
        let base = std::mem::size_of::<Self>() as u64;
        match self {
            Self::Str(s) => base + s.len() as u64,
            Self::List(items) => base + items.iter().map(Self::approx_bytes).sum::<u64>(),
            Self::Struct(fields) => {
                base + fields
                    .iter()
                    .map(|(k, v)| k.len() as u64 + v.approx_bytes())
                    .sum::<u64>()
            }
            Self::Null | Self::Bool(_) | Self::Int(_) | Self::Float(_) => base,
        }
    }

    pub(crate) fn from_arrow_array(arr: &ArrayRef, row: usize) -> Self {
        if row >= arr.len() || arr.is_null(row) {
            return Self::Null;
        }
        match arr.data_type() {
            DataType::Boolean => arr
                .as_any()
                .downcast_ref::<BooleanArray>()
                .map_or(Self::Null, |a| Self::Bool(a.value(row))),
            DataType::Int64 => arr
                .as_any()
                .downcast_ref::<Int64Array>()
                .map_or(Self::Null, |a| Self::Int(a.value(row))),
            DataType::Int32 => arr
                .as_any()
                .downcast_ref::<Int32Array>()
                .map_or(Self::Null, |a| Self::Int(i64::from(a.value(row)))),
            DataType::Int16 => arr
                .as_any()
                .downcast_ref::<Int16Array>()
                .map_or(Self::Null, |a| Self::Int(i64::from(a.value(row)))),
            DataType::Int8 => arr
                .as_any()
                .downcast_ref::<Int8Array>()
                .map_or(Self::Null, |a| Self::Int(i64::from(a.value(row)))),
            DataType::UInt64 => arr
                .as_any()
                .downcast_ref::<UInt64Array>()
                .map_or(Self::Null, |a| Self::Int(a.value(row) as i64)),
            DataType::UInt32 => arr
                .as_any()
                .downcast_ref::<UInt32Array>()
                .map_or(Self::Null, |a| Self::Int(i64::from(a.value(row)))),
            DataType::Float64 => arr
                .as_any()
                .downcast_ref::<Float64Array>()
                .map_or(Self::Null, |a| Self::Float(a.value(row))),
            DataType::Float32 => arr
                .as_any()
                .downcast_ref::<Float32Array>()
                .map_or(Self::Null, |a| Self::Float(f64::from(a.value(row)))),
            DataType::Date32 => arr
                .as_any()
                .downcast_ref::<Date32Array>()
                .map_or(Self::Null, |a| {
                    Self::Int(i64::from(a.value(row)) * 86_400_000)
                }),
            DataType::Date64 => arr
                .as_any()
                .downcast_ref::<Date64Array>()
                .map_or(Self::Null, |a| Self::Int(a.value(row))),
            DataType::Timestamp(unit, _) => match unit {
                TimeUnit::Second => arr
                    .as_any()
                    .downcast_ref::<TimestampSecondArray>()
                    .map_or(Self::Null, |a| Self::Int(a.value(row) * 1_000)),
                TimeUnit::Millisecond => arr
                    .as_any()
                    .downcast_ref::<TimestampMillisecondArray>()
                    .map_or(Self::Null, |a| Self::Int(a.value(row))),
                TimeUnit::Microsecond => arr
                    .as_any()
                    .downcast_ref::<TimestampMicrosecondArray>()
                    .map_or(Self::Null, |a| Self::Int(a.value(row).div_euclid(1_000))),
                TimeUnit::Nanosecond => arr
                    .as_any()
                    .downcast_ref::<TimestampNanosecondArray>()
                    .map_or(Self::Null, |a| {
                        Self::Int(a.value(row).div_euclid(1_000_000))
                    }),
            },
            DataType::Utf8 => arr
                .as_any()
                .downcast_ref::<StringArray>()
                .map_or(Self::Null, |a| Self::Str(a.value(row).to_owned())),
            DataType::LargeUtf8 => arr
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .map_or(Self::Null, |a| Self::Str(a.value(row).to_owned())),
            DataType::Dictionary(_, _) => {
                if let Some(dict) = arr.as_any().downcast_ref::<DictionaryArray<UInt32Type>>()
                    && let Some(vals) = dict.values().as_any().downcast_ref::<StringArray>()
                {
                    let key = dict.keys().value(row) as usize;
                    if key < vals.len() && !vals.is_null(key) {
                        return Self::Str(vals.value(key).to_owned());
                    }
                }
                Self::Null
            }
            DataType::List(_) => {
                if let Some(list) = arr.as_any().downcast_ref::<ListArray>() {
                    let sub = list.value(row);
                    let items = (0..sub.len())
                        .map(|i| Self::from_arrow_array(&sub, i))
                        .collect();
                    return Self::List(items);
                }
                Self::Null
            }
            DataType::Struct(fields) => {
                if let Some(s) = arr.as_any().downcast_ref::<StructArray>() {
                    let mut entries = Vec::with_capacity(fields.len());
                    for (idx, field) in fields.iter().enumerate() {
                        if let Some(child) = s.columns().get(idx) {
                            entries
                                .push((field.name().clone(), Self::from_arrow_array(child, row)));
                        }
                    }
                    return Self::Struct(entries);
                }
                Self::Null
            }
            _ => Self::Null,
        }
    }

    pub(crate) fn from_json(val: &JsonValue) -> Self {
        match val {
            JsonValue::Null => Self::Null,
            JsonValue::Bool(b) => Self::Bool(*b),
            JsonValue::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Self::Int(i)
                } else if let Some(f) = n.as_f64() {
                    Self::Float(f)
                } else {
                    Self::Str(n.to_string())
                }
            }
            JsonValue::String(s) => Self::Str(s.clone()),
            JsonValue::Array(items) => Self::List(items.iter().map(Self::from_json).collect()),
            JsonValue::Object(map) => Self::Struct(
                map.iter()
                    .map(|(k, v)| (k.clone(), Self::from_json(v)))
                    .collect(),
            ),
        }
    }
}

pub(crate) fn build_arrow_array(values: &[CellValue], data_type: &DataType) -> ArrayRef {
    match data_type {
        DataType::Int32 => {
            let mut b = Int32Builder::with_capacity(values.len());
            for v in values {
                match v {
                    CellValue::Null => b.append_null(),
                    CellValue::Int(i) => b.append_value(*i as i32),
                    CellValue::Float(f) => b.append_value(*f as i32),
                    CellValue::Bool(flag) => b.append_value(i32::from(*flag)),
                    CellValue::Str(s) => match s.trim().parse::<i32>() {
                        Ok(i) => b.append_value(i),
                        Err(_) => b.append_null(),
                    },
                    CellValue::List(_) | CellValue::Struct(_) => b.append_null(),
                }
            }
            Arc::new(b.finish())
        }
        DataType::Int16 => {
            let mut b = Int16Builder::with_capacity(values.len());
            for v in values {
                match v {
                    CellValue::Null => b.append_null(),
                    CellValue::Int(i) => b.append_value(*i as i16),
                    CellValue::Float(f) => b.append_value(*f as i16),
                    CellValue::Bool(flag) => b.append_value(i16::from(*flag)),
                    CellValue::Str(s) => match s.trim().parse::<i16>() {
                        Ok(i) => b.append_value(i),
                        Err(_) => b.append_null(),
                    },
                    CellValue::List(_) | CellValue::Struct(_) => b.append_null(),
                }
            }
            Arc::new(b.finish())
        }
        DataType::Int8 => {
            let mut b = Int8Builder::with_capacity(values.len());
            for v in values {
                match v {
                    CellValue::Null => b.append_null(),
                    CellValue::Int(i) => b.append_value(*i as i8),
                    CellValue::Float(f) => b.append_value(*f as i8),
                    CellValue::Bool(flag) => b.append_value(i8::from(*flag)),
                    CellValue::Str(s) => match s.trim().parse::<i8>() {
                        Ok(i) => b.append_value(i),
                        Err(_) => b.append_null(),
                    },
                    CellValue::List(_) | CellValue::Struct(_) => b.append_null(),
                }
            }
            Arc::new(b.finish())
        }
        DataType::Int64 => {
            let mut b = Int64Builder::with_capacity(values.len());
            for v in values {
                match v {
                    CellValue::Null => b.append_null(),
                    CellValue::Int(i) => b.append_value(*i),
                    CellValue::Float(f) => b.append_value(*f as i64),
                    CellValue::Bool(flag) => b.append_value(i64::from(*flag)),
                    CellValue::Str(s) => match s.trim().parse::<i64>() {
                        Ok(i) => b.append_value(i),
                        Err(_) => b.append_null(),
                    },
                    CellValue::List(_) | CellValue::Struct(_) => b.append_null(),
                }
            }
            Arc::new(b.finish())
        }
        DataType::Float64 => {
            let mut b = Float64Builder::with_capacity(values.len());
            for v in values {
                match v.as_f64() {
                    Some(f) => b.append_value(f),
                    None => b.append_null(),
                }
            }
            Arc::new(b.finish())
        }
        DataType::Float32 => {
            let mut b = datafusion::arrow::array::Float32Builder::with_capacity(values.len());
            for v in values {
                match v.as_f64() {
                    Some(f) => b.append_value(f as f32),
                    None => b.append_null(),
                }
            }
            Arc::new(b.finish())
        }
        DataType::Timestamp(_, tz) => {
            let mut b = TimestampMillisecondBuilder::with_capacity(values.len());
            for v in values {
                match v.as_i64() {
                    Some(ts) => b.append_value(ts),
                    None => b.append_null(),
                }
            }
            let arr = b.finish();
            if let Some(tz) = tz {
                Arc::new(arr.with_timezone(tz.clone()))
            } else {
                Arc::new(arr)
            }
        }
        DataType::Dictionary(_, _) => {
            let mut b = StringDictionaryBuilder::<UInt32Type>::new();
            for v in values {
                match v {
                    CellValue::Null => b.append_null(),
                    other => {
                        b.append_value(other.to_display_string());
                    }
                }
            }
            Arc::new(b.finish())
        }
        DataType::Boolean => {
            let mut b = BooleanBuilder::with_capacity(values.len());
            for v in values {
                match v {
                    CellValue::Null => b.append_null(),
                    other => b.append_value(other.as_bool()),
                }
            }
            Arc::new(b.finish())
        }
        DataType::List(inner) => {
            use datafusion::arrow::buffer::{NullBuffer, OffsetBuffer};
            let mut offsets: Vec<i32> = Vec::with_capacity(values.len() + 1);
            let mut flat_vals: Vec<CellValue> = Vec::new();
            let mut validity: Vec<bool> = Vec::with_capacity(values.len());
            offsets.push(0);
            for v in values {
                match v {
                    CellValue::Null => {
                        validity.push(false);
                        offsets.push(flat_vals.len() as i32);
                    }
                    CellValue::List(items) => {
                        validity.push(true);
                        flat_vals.extend(items.iter().cloned());
                        offsets.push(flat_vals.len() as i32);
                    }
                    other => {
                        validity.push(true);
                        flat_vals.push(other.clone());
                        offsets.push(flat_vals.len() as i32);
                    }
                }
            }
            let child_arr = build_arrow_array(&flat_vals, inner.data_type());
            let offset_buf = OffsetBuffer::new(offsets.into());
            let nulls = validity
                .iter()
                .any(|&v| !v)
                .then(|| NullBuffer::from(validity));
            Arc::new(ListArray::new(
                Arc::clone(inner),
                offset_buf,
                child_arr,
                nulls,
            ))
        }
        DataType::Struct(fields) => {
            use datafusion::arrow::buffer::NullBuffer;
            let mut validity: Vec<bool> = Vec::with_capacity(values.len());
            let mut field_vals: Vec<Vec<CellValue>> =
                vec![Vec::with_capacity(values.len()); fields.len()];
            for v in values {
                match v {
                    CellValue::Struct(entries) => {
                        validity.push(true);
                        for (idx, field) in fields.iter().enumerate() {
                            let fv = entries
                                .iter()
                                .find(|(k, _)| k == field.name())
                                .map(|(_, val)| val.clone())
                                .unwrap_or(CellValue::Null);
                            field_vals[idx].push(fv);
                        }
                    }
                    _ => {
                        validity.push(false);
                        for col in &mut field_vals {
                            col.push(CellValue::Null);
                        }
                    }
                }
            }
            let arrays: Vec<ArrayRef> = fields
                .iter()
                .zip(field_vals.iter())
                .map(|(field, col)| build_arrow_array(col, field.data_type()))
                .collect();
            let nulls = validity
                .iter()
                .any(|&v| !v)
                .then(|| NullBuffer::from(validity));
            match StructArray::try_new(fields.clone(), arrays, nulls) {
                Ok(arr) => Arc::new(arr),
                Err(_) => new_null_array(data_type, values.len()),
            }
        }
        _ => {
            let mut b = StringBuilder::with_capacity(values.len(), values.len() * 8);
            for v in values {
                match v {
                    CellValue::Null => b.append_null(),
                    other => b.append_value(other.to_display_string()),
                }
            }
            Arc::new(b.finish())
        }
    }
}

pub(crate) fn make_plan_properties(schema: SchemaRef) -> Arc<PlanProperties> {
    Arc::new(PlanProperties::new(
        EquivalenceProperties::new(schema),
        Partitioning::UnknownPartitioning(1),
        EmissionType::Final,
        Boundedness::Bounded,
    ))
}

pub(crate) async fn collect_rows(
    plan: &Arc<dyn ExecutionPlan>,
    context: Arc<TaskContext>,
) -> DfResult<(SchemaRef, Vec<Vec<CellValue>>)> {
    let schema = plan.schema();
    let batches = collect_plan(Arc::clone(plan), context).await?;
    let mut rows = Vec::new();
    for batch in &batches {
        for r in 0..batch.num_rows() {
            let mut row = Vec::with_capacity(batch.num_columns());
            for c in 0..batch.num_columns() {
                row.push(CellValue::from_arrow_array(batch.column(c), r));
            }
            rows.push(row);
        }
    }
    Ok((schema, rows))
}

pub(crate) fn rows_to_batch(schema: &SchemaRef, rows: &[Vec<CellValue>]) -> DfResult<RecordBatch> {
    if rows.is_empty() {
        return Ok(RecordBatch::new_empty(Arc::clone(schema)));
    }
    let mut columns = Vec::with_capacity(schema.fields().len());
    for (col_idx, field) in schema.fields().iter().enumerate() {
        let col_vals: Vec<CellValue> = rows
            .iter()
            .map(|r| r.get(col_idx).cloned().unwrap_or(CellValue::Null))
            .collect();
        let arr = if matches!(field.data_type(), DataType::Null) {
            new_null_array(&DataType::Null, rows.len())
        } else {
            build_arrow_array(&col_vals, field.data_type())
        };
        columns.push(arr);
    }
    RecordBatch::try_new(Arc::clone(schema), columns)
        .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
}

pub(crate) fn eval_ppl_expr(
    expr: &PplIrExpr,
    col_map: &HashMap<String, usize>,
    row: &[CellValue],
) -> CellValue {
    match expr {
        PplIrExpr::Literal(lit) => CellValue::from_literal(lit),
        PplIrExpr::Field { name, .. } => col_map
            .get(name)
            .and_then(|&idx| row.get(idx))
            .cloned()
            .unwrap_or(CellValue::Null),
        PplIrExpr::Unary { op, expr, .. } => {
            let val = eval_ppl_expr(expr, col_map, row);
            match op {
                PplUnaryOp::Not => CellValue::Bool(!val.as_bool()),
                PplUnaryOp::Neg => match val {
                    CellValue::Int(i) => CellValue::Int(-i),
                    CellValue::Float(f) => CellValue::Float(-f),
                    other => other
                        .as_f64()
                        .map_or(CellValue::Null, |f| CellValue::Float(-f)),
                },
                PplUnaryOp::Pos => val,
            }
        }
        PplIrExpr::Binary {
            op, left, right, ..
        } => {
            let l = eval_ppl_expr(left, col_map, row);
            let r = eval_ppl_expr(right, col_map, row);
            eval_binary_op(*op, &l, &r)
        }
        PplIrExpr::IsNull { expr, negated, .. } => {
            let is_null = eval_ppl_expr(expr, col_map, row).is_null();
            CellValue::Bool(if *negated { !is_null } else { is_null })
        }
        PplIrExpr::InList {
            expr,
            negated,
            values,
            ..
        } => {
            let target = eval_ppl_expr(expr, col_map, row);
            let matched = values
                .iter()
                .any(|v| values_equal(&target, &eval_ppl_expr(v, col_map, row)));
            CellValue::Bool(if *negated { !matched } else { matched })
        }
        PplIrExpr::Array { elements, .. } => CellValue::List(
            elements
                .iter()
                .map(|e| eval_ppl_expr(e, col_map, row))
                .collect(),
        ),
        PplIrExpr::Call { name, args, .. } => eval_function_call(name, args, col_map, row),
        PplIrExpr::Span {
            field, interval, ..
        } => {
            let value = col_map
                .get(field)
                .and_then(|&idx| row.get(idx))
                .cloned()
                .unwrap_or(CellValue::Null);
            let step = eval_ppl_expr(interval, col_map, row);
            eval_span_value(&value, &step)
        }
        PplIrExpr::InSubsearch { .. } | PplIrExpr::Subsearch { .. } => CellValue::Null,
    }
}

fn eval_span_value(value: &CellValue, step: &CellValue) -> CellValue {
    if value.is_null() {
        return CellValue::Null;
    }
    let step_f = match step.as_f64() {
        Some(v) if v.is_finite() && v > 0.0 => v,
        _ => return CellValue::Null,
    };
    if step_f.fract() == 0.0
        && let CellValue::Int(i) = value
    {
        let step_i = step_f as i64;
        if step_i > 0 {
            let bucket = (i.div_euclid(step_i)) * step_i;
            return CellValue::Int(bucket);
        }
    }
    match value.as_f64() {
        Some(v) if v.is_finite() => {
            let bucket = (v / step_f).floor() * step_f;
            if step_f.fract() == 0.0 {
                CellValue::Int(bucket as i64)
            } else {
                CellValue::Float(bucket)
            }
        }
        _ => CellValue::Null,
    }
}

pub(crate) fn values_equal(a: &CellValue, b: &CellValue) -> bool {
    match (a, b) {
        (CellValue::Null, CellValue::Null) => true,
        (CellValue::Bool(x), CellValue::Bool(y)) => x == y,
        (CellValue::Int(x), CellValue::Int(y)) => x == y,
        (CellValue::Float(x), CellValue::Float(y)) => x == y,
        (CellValue::Int(x), CellValue::Float(y)) => (*x as f64) == *y,
        (CellValue::Float(x), CellValue::Int(y)) => *x == (*y as f64),
        (CellValue::Str(x), CellValue::Str(y)) => x == y,
        (CellValue::Str(s), CellValue::Int(i)) | (CellValue::Int(i), CellValue::Str(s)) => {
            s.trim().parse::<i64>().ok() == Some(*i)
        }
        (CellValue::Str(s), CellValue::Float(f)) | (CellValue::Float(f), CellValue::Str(s)) => {
            s.trim().parse::<f64>().ok() == Some(*f)
        }
        _ => false,
    }
}

fn compare_values(a: &CellValue, b: &CellValue) -> Option<std::cmp::Ordering> {
    if a.is_null() || b.is_null() {
        return None;
    }
    if let (Some(fa), Some(fb)) = (a.as_f64(), b.as_f64()) {
        return fa.partial_cmp(&fb);
    }
    Some(a.to_display_string().cmp(&b.to_display_string()))
}

fn eval_binary_op(op: PplBinaryOp, l: &CellValue, r: &CellValue) -> CellValue {
    match op {
        PplBinaryOp::And => CellValue::Bool(l.as_bool() && r.as_bool()),
        PplBinaryOp::Or => CellValue::Bool(l.as_bool() || r.as_bool()),
        PplBinaryOp::Eq => CellValue::Bool(values_equal(l, r)),
        PplBinaryOp::NotEq => CellValue::Bool(!values_equal(l, r)),
        PplBinaryOp::Lt => {
            CellValue::Bool(compare_values(l, r).is_some_and(|o| o == std::cmp::Ordering::Less))
        }
        PplBinaryOp::LtEq => CellValue::Bool(
            compare_values(l, r)
                .is_some_and(|o| o == std::cmp::Ordering::Less || o == std::cmp::Ordering::Equal),
        ),
        PplBinaryOp::Gt => {
            CellValue::Bool(compare_values(l, r).is_some_and(|o| o == std::cmp::Ordering::Greater))
        }
        PplBinaryOp::GtEq => {
            CellValue::Bool(compare_values(l, r).is_some_and(|o| {
                o == std::cmp::Ordering::Greater || o == std::cmp::Ordering::Equal
            }))
        }
        PplBinaryOp::Add => match (l, r) {
            (CellValue::Int(a), CellValue::Int(b)) => CellValue::Int(a.saturating_add(*b)),
            (CellValue::Str(a), CellValue::Str(b)) => CellValue::Str(format!("{a}{b}")),
            _ => match (l.as_f64(), r.as_f64()) {
                (Some(a), Some(b)) => CellValue::Float(a + b),
                _ => CellValue::Null,
            },
        },
        PplBinaryOp::Sub => match (l, r) {
            (CellValue::Int(a), CellValue::Int(b)) => CellValue::Int(a.saturating_sub(*b)),
            _ => match (l.as_f64(), r.as_f64()) {
                (Some(a), Some(b)) => CellValue::Float(a - b),
                _ => CellValue::Null,
            },
        },
        PplBinaryOp::Mul => match (l, r) {
            (CellValue::Int(a), CellValue::Int(b)) => CellValue::Int(a.saturating_mul(*b)),
            _ => match (l.as_f64(), r.as_f64()) {
                (Some(a), Some(b)) => CellValue::Float(a * b),
                _ => CellValue::Null,
            },
        },
        PplBinaryOp::Div => match (l.as_f64(), r.as_f64()) {
            (Some(a), Some(b)) if b != 0.0 => CellValue::Float(a / b),
            _ => CellValue::Null,
        },
        PplBinaryOp::Mod => match (l, r) {
            (CellValue::Int(a), CellValue::Int(b)) if *b != 0 => CellValue::Int(a % b),
            _ => match (l.as_f64(), r.as_f64()) {
                (Some(a), Some(b)) if b != 0.0 => CellValue::Float(a % b),
                _ => CellValue::Null,
            },
        },
        PplBinaryOp::Like => {
            let text = l.to_display_string();
            let pat = r.to_display_string();
            CellValue::Bool(like_match(&text, &pat))
        }
    }
}

fn like_match(text: &str, pattern: &str) -> bool {
    let mut regex_pat = String::from("^");
    for ch in pattern.chars() {
        match ch {
            '%' => regex_pat.push_str(".*"),
            '_' => regex_pat.push('.'),
            other => regex_pat.push_str(&regex::escape(&other.to_string())),
        }
    }
    regex_pat.push('$');
    regex::Regex::new(&regex_pat).is_ok_and(|re| re.is_match(text))
}

fn eval_function_call(
    name: &str,
    args: &[PplIrExpr],
    col_map: &HashMap<String, usize>,
    row: &[CellValue],
) -> CellValue {
    let lower = name.to_ascii_lowercase();
    let eval_arg = |i: usize| -> CellValue {
        args.get(i)
            .map_or(CellValue::Null, |a| eval_ppl_expr(a, col_map, row))
    };
    match lower.as_str() {
        "lower" => match eval_arg(0) {
            CellValue::Null => CellValue::Null,
            v => CellValue::Str(v.to_display_string().to_lowercase()),
        },
        "upper" => match eval_arg(0) {
            CellValue::Null => CellValue::Null,
            v => CellValue::Str(v.to_display_string().to_uppercase()),
        },
        "trim" => match eval_arg(0) {
            CellValue::Null => CellValue::Null,
            v => CellValue::Str(v.to_display_string().trim().to_owned()),
        },
        "len" | "length" => match eval_arg(0) {
            CellValue::Null => CellValue::Null,
            CellValue::List(items) => CellValue::Int(items.len() as i64),
            v => CellValue::Int(v.to_display_string().chars().count() as i64),
        },
        "concat" => {
            let mut out = String::new();
            for a in args {
                let v = eval_ppl_expr(a, col_map, row);
                if !v.is_null() {
                    out.push_str(&v.to_display_string());
                }
            }
            CellValue::Str(out)
        }
        "substr" | "substring" => {
            let s = eval_arg(0);
            if s.is_null() {
                return CellValue::Null;
            }
            let text = s.to_display_string();
            let chars: Vec<char> = text.chars().collect();
            let start_raw = eval_arg(1).as_i64().unwrap_or(1);
            // PPL/SQL substr is 1-based; treat 0 as start index 0.
            let start = if start_raw <= 0 {
                0
            } else {
                (start_raw - 1) as usize
            };
            if start >= chars.len() {
                return CellValue::Str(String::new());
            }
            let len = if args.len() >= 3 {
                eval_arg(2).as_i64().unwrap_or(0).max(0) as usize
            } else {
                chars.len() - start
            };
            let end = (start + len).min(chars.len());
            CellValue::Str(chars[start..end].iter().collect())
        }
        "replace" => {
            let s = eval_arg(0).to_display_string();
            let from = eval_arg(1).to_display_string();
            let to = eval_arg(2).to_display_string();
            CellValue::Str(s.replace(&from, &to))
        }
        "if" => {
            if eval_arg(0).as_bool() {
                eval_arg(1)
            } else {
                eval_arg(2)
            }
        }
        "case" => {
            let mut i = 0;
            while i + 1 < args.len() {
                if eval_arg(i).as_bool() {
                    return eval_arg(i + 1);
                }
                i += 2;
            }
            if args.len() % 2 == 1 {
                eval_arg(args.len() - 1)
            } else {
                CellValue::Null
            }
        }
        "coalesce" => {
            for a in args {
                let v = eval_ppl_expr(a, col_map, row);
                if !v.is_null() {
                    return v;
                }
            }
            CellValue::Null
        }
        "isnull" => CellValue::Bool(eval_arg(0).is_null()),
        "isnotnull" => CellValue::Bool(!eval_arg(0).is_null()),
        "like" => {
            let text = eval_arg(0);
            let pat = eval_arg(1);
            if text.is_null() || pat.is_null() {
                CellValue::Bool(false)
            } else {
                CellValue::Bool(like_match(
                    &text.to_display_string(),
                    &pat.to_display_string(),
                ))
            }
        }
        "tonumber" | "float" | "double" => eval_arg(0)
            .as_f64()
            .map_or(CellValue::Null, CellValue::Float),
        "int" | "long" => eval_arg(0).as_i64().map_or(CellValue::Null, CellValue::Int),
        "tostring" => match eval_arg(0) {
            CellValue::Null => CellValue::Null,
            v => CellValue::Str(v.to_display_string()),
        },
        "year" => eval_date_part(&eval_arg(0), DatePart::Year),
        "month" | "month_of_year" => eval_date_part(&eval_arg(0), DatePart::Month),
        "day" | "dayofmonth" | "day_of_month" => eval_date_part(&eval_arg(0), DatePart::DayOfMonth),
        "dayofweek" | "day_of_week" => eval_date_part(&eval_arg(0), DatePart::DayOfWeek),
        "dayofyear" | "day_of_year" => eval_date_part(&eval_arg(0), DatePart::DayOfYear),
        "quarter" => eval_date_part(&eval_arg(0), DatePart::Quarter),
        "hour" | "hour_of_day" => eval_date_part(&eval_arg(0), DatePart::Hour),
        "minute" | "minute_of_hour" => eval_date_part(&eval_arg(0), DatePart::Minute),
        "second" | "second_of_minute" => eval_date_part(&eval_arg(0), DatePart::Second),
        "mvcount" => match eval_arg(0) {
            CellValue::Null => CellValue::Int(0),
            CellValue::List(items) => CellValue::Int(items.len() as i64),
            _ => CellValue::Int(1),
        },
        "mvjoin" => {
            let sep = eval_arg(1).to_display_string();
            match eval_arg(0) {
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
            let list = match eval_arg(0) {
                CellValue::List(items) => items,
                CellValue::Null => return CellValue::Null,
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
            let start_idx = eval_arg(1).as_i64().unwrap_or(0);
            if args.len() >= 3 {
                let end_idx = eval_arg(2).as_i64().unwrap_or(len - 1);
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
        _ => CellValue::Null,
    }
}

pub(crate) fn build_col_map(schema: &Schema) -> HashMap<String, usize> {
    schema
        .fields()
        .iter()
        .enumerate()
        .map(|(i, f)| (f.name().clone(), i))
        .collect()
}

/// Evaluates `eval target = expr, ...` assignments across input rows.
#[derive(Debug)]
pub struct EvalExec {
    input: Arc<dyn ExecutionPlan>,
    assignments: Vec<PplIrEvalAssignment>,
    schema: SchemaRef,
    props: Arc<PlanProperties>,
}

#[derive(Debug, Clone, Copy)]
enum DatePart {
    Year,
    Month,
    DayOfMonth,
    DayOfWeek,
    DayOfYear,
    Quarter,
    Hour,
    Minute,
    Second,
}

/// Converts days since Unix epoch (1970-01-01) to `(year, month, day)` using Howard Hinnant's
/// proleptic Gregorian civil calendar algorithm.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    let y = if m <= 2 { y + 1 } else { y };
    (y, m, d)
}

fn is_leap_year(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

/// Parses an ISO-8601 date/timestamp string prefix (`YYYY-MM-DD[THH:MM:SS]`) or epoch millis into
/// `(year, month, day, hour, minute, second, days_since_epoch)`.
fn parse_datetime_components(val: &CellValue) -> Option<(i64, u32, u32, u32, u32, u32, i64)> {
    match val {
        CellValue::Int(ms) => {
            let days = ms.div_euclid(86_400_000);
            let ms_in_day = ms.rem_euclid(86_400_000);
            let secs = ms_in_day / 1_000;
            let hour = (secs / 3_600) as u32;
            let minute = ((secs % 3_600) / 60) as u32;
            let second = (secs % 60) as u32;
            let (year, month, day) = civil_from_days(days);
            Some((year, month, day, hour, minute, second, days))
        }
        CellValue::Str(s) => {
            let s = s.trim();
            if let Ok(ms) = s.parse::<i64>() {
                return parse_datetime_components(&CellValue::Int(ms));
            }
            let bytes = s.as_bytes();
            if bytes.len() < 10 || bytes[4] != b'-' || bytes[7] != b'-' {
                return None;
            }
            let year = s[0..4].parse::<i64>().ok()?;
            let month = s[5..7].parse::<u32>().ok()?;
            let day = s[8..10].parse::<u32>().ok()?;
            if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
                return None;
            }
            let (hour, minute, second) = if bytes.len() >= 19
                && (bytes[10] == b'T' || bytes[10] == b't' || bytes[10] == b' ')
                && bytes[13] == b':'
                && bytes[16] == b':'
            {
                (
                    s[11..13].parse::<u32>().ok()?,
                    s[14..16].parse::<u32>().ok()?,
                    s[17..19].parse::<u32>().ok()?,
                )
            } else {
                (0, 0, 0)
            };
            // Convert civil date to days since 1970-01-01 (Hinnant).
            let y = if month <= 2 { year - 1 } else { year };
            let era = if y >= 0 { y } else { y - 399 } / 400;
            let yoe = (y - era * 400) as u64;
            let m = u64::from(month);
            let d = u64::from(day);
            let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
            let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
            let days = era * 146_097 + doe as i64 - 719_468;
            Some((year, month, day, hour, minute, second, days))
        }
        _ => None,
    }
}

fn eval_date_part(val: &CellValue, part: DatePart) -> CellValue {
    let Some((year, month, day, hour, minute, second, days)) = parse_datetime_components(val)
    else {
        return CellValue::Null;
    };
    let out = match part {
        DatePart::Year => year,
        DatePart::Month => i64::from(month),
        DatePart::DayOfMonth => i64::from(day),
        // OpenSearch / MySQL DAYOFWEEK: Sunday = 1 .. Saturday = 7 (1970-01-01 was Thursday = 5).
        DatePart::DayOfWeek => (days + 4).rem_euclid(7) + 1,
        DatePart::DayOfYear => {
            const DAYS_BEFORE_MONTH: [u32; 12] =
                [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
            let mut doy = DAYS_BEFORE_MONTH[(month - 1) as usize] + day;
            if month > 2 && is_leap_year(year) {
                doy += 1;
            }
            i64::from(doy)
        }
        DatePart::Quarter => i64::from((month - 1) / 3 + 1),
        DatePart::Hour => i64::from(hour),
        DatePart::Minute => i64::from(minute),
        DatePart::Second => i64::from(second),
    };
    CellValue::Int(out)
}

fn is_numeric_type(dt: &DataType) -> bool {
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

fn is_float_type(dt: &DataType) -> bool {
    matches!(dt, DataType::Float32 | DataType::Float64)
}

fn unify_eval_types(a: &DataType, b: &DataType) -> DataType {
    if a == b {
        return a.clone();
    }
    if matches!(a, DataType::Null) {
        return b.clone();
    }
    if matches!(b, DataType::Null) {
        return a.clone();
    }
    if is_float_type(a) || is_float_type(b) {
        return DataType::Float64;
    }
    if is_numeric_type(a) && is_numeric_type(b) {
        return DataType::Int64;
    }
    DataType::Utf8
}

/// Infers the static Arrow output [`DataType`] for a PPL `eval` expression against `schema`.
fn infer_eval_expr_type(expr: &PplIrExpr, schema: &[Field]) -> DataType {
    match expr {
        PplIrExpr::Literal(value) => match value {
            PplLiteral::Null => DataType::Null,
            PplLiteral::Bool(_) => DataType::Boolean,
            PplLiteral::Int(_) => DataType::Int64,
            PplLiteral::Float(_) => DataType::Float64,
            PplLiteral::String(_) => DataType::Utf8,
            PplLiteral::Duration(_, _) => DataType::Int64,
        },
        PplIrExpr::Field { name, .. } => {
            schema
                .iter()
                .find(|f| f.name() == name)
                .map_or(DataType::Utf8, |f| match f.data_type() {
                    DataType::Dictionary(_, val)
                        if matches!(**val, DataType::Utf8 | DataType::LargeUtf8) =>
                    {
                        DataType::Utf8
                    }
                    other => other.clone(),
                })
        }
        PplIrExpr::Unary {
            op, expr: inner, ..
        } => match op {
            PplUnaryOp::Not => DataType::Boolean,
            PplUnaryOp::Neg | PplUnaryOp::Pos => {
                let t = infer_eval_expr_type(inner, schema);
                if is_numeric_type(&t) {
                    t
                } else {
                    DataType::Float64
                }
            }
        },
        PplIrExpr::Binary {
            op, left, right, ..
        } => match op {
            PplBinaryOp::And
            | PplBinaryOp::Or
            | PplBinaryOp::Eq
            | PplBinaryOp::NotEq
            | PplBinaryOp::Lt
            | PplBinaryOp::LtEq
            | PplBinaryOp::Gt
            | PplBinaryOp::GtEq
            | PplBinaryOp::Like => DataType::Boolean,
            PplBinaryOp::Div => DataType::Float64,
            PplBinaryOp::Add => {
                let lt = infer_eval_expr_type(left, schema);
                let rt = infer_eval_expr_type(right, schema);
                if matches!(lt, DataType::Utf8) && matches!(rt, DataType::Utf8) {
                    DataType::Utf8
                } else if is_float_type(&lt) || is_float_type(&rt) {
                    DataType::Float64
                } else if is_numeric_type(&lt) && is_numeric_type(&rt) {
                    DataType::Int64
                } else {
                    DataType::Utf8
                }
            }
            PplBinaryOp::Sub | PplBinaryOp::Mul | PplBinaryOp::Mod => {
                let lt = infer_eval_expr_type(left, schema);
                let rt = infer_eval_expr_type(right, schema);
                if is_float_type(&lt) || is_float_type(&rt) {
                    DataType::Float64
                } else {
                    DataType::Int64
                }
            }
        },
        PplIrExpr::Array { .. } => {
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)))
        }
        PplIrExpr::Call { name, args, .. } => match name.to_ascii_lowercase().as_str() {
            "year" | "month" | "month_of_year" | "day" | "dayofmonth" | "day_of_month"
            | "dayofweek" | "day_of_week" | "dayofyear" | "day_of_year" | "quarter" | "hour"
            | "hour_of_day" | "minute" | "minute_of_hour" | "second" | "second_of_minute" => {
                DataType::Int32
            }
            "len" | "length" | "mvcount" | "int" | "long" => DataType::Int64,
            "tonumber" | "float" | "double" => DataType::Float64,
            "isnull" | "isnotnull" => DataType::Boolean,
            "lower" | "upper" | "trim" | "concat" | "substr" | "substring" | "replace"
            | "tostring" | "mvjoin" => DataType::Utf8,
            "if" => match (args.get(1), args.get(2)) {
                (Some(t), Some(e)) => unify_eval_types(
                    &infer_eval_expr_type(t, schema),
                    &infer_eval_expr_type(e, schema),
                ),
                (Some(t), None) => infer_eval_expr_type(t, schema),
                _ => DataType::Utf8,
            },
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
        },
        PplIrExpr::Span { field, .. } => schema
            .iter()
            .find(|f| f.name() == field)
            .map_or(DataType::Utf8, |f| f.data_type().clone()),
        PplIrExpr::InSubsearch { .. } | PplIrExpr::InList { .. } | PplIrExpr::IsNull { .. } => {
            DataType::Boolean
        }
        PplIrExpr::Subsearch { .. } => DataType::Utf8,
    }
}

impl EvalExec {
    /// Creates a new [`EvalExec`] node.
    #[must_use]
    pub fn new(input: Arc<dyn ExecutionPlan>, assignments: Vec<PplIrEvalAssignment>) -> Self {
        let mut fields: Vec<Field> = input
            .schema()
            .fields()
            .iter()
            .map(|f| (**f).clone())
            .collect();
        for a in &assignments {
            let inferred = infer_eval_expr_type(&a.expr, &fields);
            let ty = if matches!(inferred, DataType::Null) {
                DataType::Utf8
            } else {
                inferred
            };
            if let Some(existing) = fields.iter_mut().find(|f| f.name() == &a.target) {
                *existing = Field::new(&a.target, ty, true);
            } else {
                fields.push(Field::new(&a.target, ty, true));
            }
        }
        let schema = Arc::new(Schema::new(fields));
        let props = make_plan_properties(Arc::clone(&schema));
        Self {
            input,
            assignments,
            schema,
            props,
        }
    }
}

impl DisplayAs for EvalExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "EvalExec: {} assignment(s)", self.assignments.len())
    }
}

impl ExecutionPlan for EvalExec {
    fn name(&self) -> &str {
        "EvalExec"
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
            .ok_or_else(|| DataFusionError::Plan("EvalExec requires 1 child".to_owned()))?;
        Ok(Arc::new(Self::new(child, self.assignments.clone())))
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
        let assignments = self.assignments.clone();
        let output_schema = Arc::clone(&self.schema);
        Ok(futures_stream_from_async(
            output_schema.clone(),
            async move {
                let (in_schema, mut rows) = collect_rows(&input, context).await?;
                let mut col_names: Vec<String> = in_schema
                    .fields()
                    .iter()
                    .map(|f| f.name().clone())
                    .collect();
                let mut col_map = build_col_map(&in_schema);

                for a in &assignments {
                    let target_idx = if let Some(&idx) = col_map.get(&a.target) {
                        idx
                    } else {
                        let idx = col_names.len();
                        col_names.push(a.target.clone());
                        col_map.insert(a.target.clone(), idx);
                        for r in &mut rows {
                            r.push(CellValue::Null);
                        }
                        idx
                    };
                    for r in &mut rows {
                        let val = eval_ppl_expr(&a.expr, &col_map, r);
                        r[target_idx] = val;
                    }
                }

                let batch = rows_to_batch(&output_schema, &rows)?;
                Ok(batch)
            },
        ))
    }
}

/// Fills null values using any of the 3 PPL `fillnull` variants (`with ... in ...`,
/// `value=...`, `using <field>=<val>, ...`).
#[derive(Debug)]
pub struct FillNullExec {
    input: Arc<dyn ExecutionPlan>,
    mode: PplIrFillNullMode,
    schema: SchemaRef,
    props: Arc<PlanProperties>,
}

impl FillNullExec {
    /// Creates a new [`FillNullExec`] node.
    #[must_use]
    pub fn new(input: Arc<dyn ExecutionPlan>, mode: PplIrFillNullMode) -> Self {
        let mut fields: Vec<Field> = input
            .schema()
            .fields()
            .iter()
            .map(|f| (**f).clone())
            .collect();
        match &mode {
            PplIrFillNullMode::WithFields { fields: target, .. } => {
                for name in target {
                    if !fields.iter().any(|f| f.name() == name) {
                        fields.push(Field::new(name, DataType::Utf8, true));
                    }
                }
            }
            PplIrFillNullMode::UsingMappings(mappings) => {
                for (name, _) in mappings {
                    if !fields.iter().any(|f| f.name() == name) {
                        fields.push(Field::new(name, DataType::Utf8, true));
                    }
                }
            }
        }
        let schema = Arc::new(Schema::new(fields));
        let props = make_plan_properties(Arc::clone(&schema));
        Self {
            input,
            mode,
            schema,
            props,
        }
    }
}

impl DisplayAs for FillNullExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FillNullExec")
    }
}

impl ExecutionPlan for FillNullExec {
    fn name(&self) -> &str {
        "FillNullExec"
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
            .ok_or_else(|| DataFusionError::Plan("FillNullExec requires 1 child".to_owned()))?;
        Ok(Arc::new(Self::new(child, self.mode.clone())))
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
        let mode = self.mode.clone();
        let output_schema = Arc::clone(&self.schema);
        Ok(futures_stream_from_async(
            output_schema.clone(),
            async move {
                let (in_schema, mut rows) = collect_rows(&input, context).await?;
                let mut col_map = build_col_map(&in_schema);
                let mut out_fields: Vec<Field> =
                    in_schema.fields().iter().map(|f| (**f).clone()).collect();

                let mut ensure_col = |name: &str, rows: &mut Vec<Vec<CellValue>>| -> usize {
                    if let Some(&idx) = col_map.get(name) {
                        idx
                    } else {
                        let idx = out_fields.len();
                        out_fields.push(Field::new(name, DataType::Utf8, true));
                        col_map.insert(name.to_owned(), idx);
                        for r in rows.iter_mut() {
                            r.push(CellValue::Null);
                        }
                        idx
                    }
                };

                match &mode {
                    PplIrFillNullMode::WithFields { value, fields } => {
                        let targets: Vec<usize> = if fields.is_empty() {
                            (0..out_fields.len()).collect()
                        } else {
                            fields.iter().map(|f| ensure_col(f, &mut rows)).collect()
                        };
                        for r in &mut rows {
                            let fill = eval_ppl_expr(value, &col_map, r);
                            for &idx in &targets {
                                if r[idx].is_null() {
                                    r[idx] = fill.clone();
                                }
                            }
                        }
                    }
                    PplIrFillNullMode::UsingMappings(mappings) => {
                        let resolved: Vec<(usize, &PplIrExpr)> = mappings
                            .iter()
                            .map(|(f, expr)| (ensure_col(f, &mut rows), expr))
                            .collect();
                        for r in &mut rows {
                            for &(idx, expr) in &resolved {
                                if r[idx].is_null() {
                                    r[idx] = eval_ppl_expr(expr, &col_map, r);
                                }
                            }
                        }
                    }
                }

                let final_schema = Arc::new(Schema::new(out_fields));
                rows_to_batch(&final_schema, &rows)
            },
        ))
    }
}

/// Extracts nested JSON dot-paths from string JSON columns into new columns.
#[derive(Debug)]
pub struct SpathExec {
    input: Arc<dyn ExecutionPlan>,
    input_field: String,
    output_field: Option<String>,
    path: Option<String>,
    schema: SchemaRef,
    props: Arc<PlanProperties>,
}

impl SpathExec {
    /// Creates a new [`SpathExec`] node.
    #[must_use]
    pub fn new(
        input: Arc<dyn ExecutionPlan>,
        input_field: Option<String>,
        output_field: Option<String>,
        path: Option<String>,
    ) -> Self {
        let input_field = input_field.unwrap_or_else(|| "_raw".to_owned());
        let mut fields: Vec<Field> = input
            .schema()
            .fields()
            .iter()
            .map(|f| (**f).clone())
            .collect();
        if let Some(ref p) = path {
            let out_name = output_field.clone().unwrap_or_else(|| p.clone());
            if !fields.iter().any(|f| f.name() == &out_name) {
                fields.push(Field::new(out_name, DataType::Utf8, true));
            }
        }
        let schema = Arc::new(Schema::new(fields));
        let props = make_plan_properties(Arc::clone(&schema));
        Self {
            input,
            input_field,
            output_field,
            path,
            schema,
            props,
        }
    }
}

impl DisplayAs for SpathExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SpathExec: input={}", self.input_field)
    }
}

impl ExecutionPlan for SpathExec {
    fn name(&self) -> &str {
        "SpathExec"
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
            .ok_or_else(|| DataFusionError::Plan("SpathExec requires 1 child".to_owned()))?;
        Ok(Arc::new(Self::new(
            child,
            Some(self.input_field.clone()),
            self.output_field.clone(),
            self.path.clone(),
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
        let input_field = self.input_field.clone();
        let output_field = self.output_field.clone();
        let path = self.path.clone();
        let output_schema = Arc::clone(&self.schema);
        Ok(futures_stream_from_async(output_schema, async move {
            let (in_schema, mut rows) = collect_rows(&input, context).await?;
            let mut col_map = build_col_map(&in_schema);
            let mut out_fields: Vec<Field> =
                in_schema.fields().iter().map(|f| (**f).clone()).collect();
            let src_idx = col_map.get(&input_field).copied();

            if let Some(ref dot_path) = path {
                let out_name = output_field.unwrap_or_else(|| dot_path.clone());
                let out_idx = if let Some(&idx) = col_map.get(&out_name) {
                    idx
                } else {
                    let idx = out_fields.len();
                    out_fields.push(Field::new(&out_name, DataType::Utf8, true));
                    col_map.insert(out_name.clone(), idx);
                    for r in &mut rows {
                        r.push(CellValue::Null);
                    }
                    idx
                };
                for r in &mut rows {
                    let extracted = src_idx
                        .and_then(|i| match &r[i] {
                            CellValue::Str(s) => serde_json::from_str::<JsonValue>(s).ok(),
                            CellValue::List(items) => items.first().and_then(|first| match first {
                                CellValue::Str(s) => serde_json::from_str::<JsonValue>(s).ok(),
                                _ => None,
                            }),
                            _ => None,
                        })
                        .and_then(|doc| json_extract_path(&doc, dot_path).cloned())
                        .map_or(CellValue::Null, |v| CellValue::from_json(&v));
                    r[out_idx] = extracted;
                }
                let final_schema = Arc::new(Schema::new(out_fields));
                rows_to_batch(&final_schema, &rows)
            } else {
                // Auto-expand top-level JSON keys.
                let mut parsed_docs: Vec<Option<JsonValue>> = Vec::with_capacity(rows.len());
                let mut discovered_keys: Vec<String> = Vec::new();
                for r in &rows {
                    let doc = src_idx.and_then(|i| match &r[i] {
                        CellValue::Str(s) => serde_json::from_str::<JsonValue>(s).ok(),
                        CellValue::List(items) => items.first().and_then(|first| match first {
                            CellValue::Str(s) => serde_json::from_str::<JsonValue>(s).ok(),
                            _ => None,
                        }),
                        _ => None,
                    });
                    if let Some(JsonValue::Object(map)) = &doc {
                        for k in map.keys() {
                            if !col_map.contains_key(k) && !discovered_keys.contains(k) {
                                discovered_keys.push(k.clone());
                            }
                        }
                    }
                    parsed_docs.push(doc);
                }
                for k in discovered_keys {
                    let idx = out_fields.len();
                    out_fields.push(Field::new(&k, DataType::Utf8, true));
                    col_map.insert(k, idx);
                    for r in &mut rows {
                        r.push(CellValue::Null);
                    }
                }
                for (r, doc_opt) in rows.iter_mut().zip(parsed_docs) {
                    if let Some(JsonValue::Object(map)) = doc_opt {
                        for (k, v) in map {
                            if let Some(&idx) = col_map.get(&k) {
                                r[idx] = CellValue::from_json(&v);
                            }
                        }
                    }
                }
                let final_schema = Arc::new(Schema::new(out_fields));
                rows_to_batch(&final_schema, &rows)
            }
        }))
    }
}

fn json_extract_path<'a>(doc: &'a JsonValue, path: &str) -> Option<&'a JsonValue> {
    let mut cur = doc;
    for seg in path.split('.').filter(|s| !s.is_empty()) {
        match cur {
            JsonValue::Object(map) => cur = map.get(seg)?,
            JsonValue::Array(arr) => {
                let idx = seg.parse::<usize>().ok()?;
                cur = arr.get(idx)?;
            }
            _ => return None,
        }
    }
    Some(cur)
}

/// Explodes a `List<T>` multi-value column into 1 row per element with optional `limit=N`.
#[derive(Debug)]
pub struct MvExpandExec {
    input: Arc<dyn ExecutionPlan>,
    field: String,
    limit: Option<usize>,
    schema: SchemaRef,
    props: Arc<PlanProperties>,
}

impl MvExpandExec {
    /// Creates a new [`MvExpandExec`] node.
    #[must_use]
    pub fn new(input: Arc<dyn ExecutionPlan>, field: String, limit: Option<u64>) -> Self {
        let fields: Vec<Field> = input
            .schema()
            .fields()
            .iter()
            .map(|f| {
                if f.name() == &field {
                    let inner_dt = match f.data_type() {
                        DataType::List(inner) => inner.data_type().clone(),
                        other => other.clone(),
                    };
                    Field::new(f.name(), inner_dt, true)
                } else {
                    (**f).clone()
                }
            })
            .collect();
        let schema = Arc::new(Schema::new(fields));
        let props = make_plan_properties(Arc::clone(&schema));
        Self {
            input,
            field,
            limit: limit.map(|l| l as usize),
            schema,
            props,
        }
    }
}

impl DisplayAs for MvExpandExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MvExpandExec: field={}", self.field)
    }
}

impl ExecutionPlan for MvExpandExec {
    fn name(&self) -> &str {
        "MvExpandExec"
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
            .ok_or_else(|| DataFusionError::Plan("MvExpandExec requires 1 child".to_owned()))?;
        Ok(Arc::new(Self::new(
            child,
            self.field.clone(),
            self.limit.map(|l| l as u64),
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
        let field = self.field.clone();
        let limit = self.limit;
        let output_schema = Arc::clone(&self.schema);
        Ok(futures_stream_from_async(
            output_schema.clone(),
            async move {
                let (in_schema, rows) = collect_rows(&input, context).await?;
                let target_idx = in_schema.index_of(&field).ok();
                let mut expanded = Vec::new();
                for row in rows {
                    if let Some(idx) = target_idx {
                        match &row[idx] {
                            CellValue::List(items) if !items.is_empty() => {
                                let take_n = limit.unwrap_or(items.len()).min(items.len());
                                for item in items.iter().take(take_n) {
                                    let mut new_row = row.clone();
                                    new_row[idx] = item.clone();
                                    expanded.push(new_row);
                                }
                            }
                            CellValue::List(_) => {
                                let mut new_row = row;
                                new_row[idx] = CellValue::Null;
                                expanded.push(new_row);
                            }
                            _ => expanded.push(row),
                        }
                    } else {
                        expanded.push(row);
                    }
                }
                rows_to_batch(&output_schema, &expanded)
            },
        ))
    }
}

/// Direction for [`TopRareExec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopRareMode {
    /// Most frequent tuples first.
    Top,
    /// Least frequent tuples first.
    Rare,
}

/// Computes `top [N] <fields> [by <groups>]` or `rare [N] <fields> [by <groups>]`
/// emitting a `count: Int64` column.
#[derive(Debug)]
pub struct TopRareExec {
    input: Arc<dyn ExecutionPlan>,
    mode: TopRareMode,
    limit: usize,
    fields: Vec<String>,
    by: Vec<String>,
    schema: SchemaRef,
    props: Arc<PlanProperties>,
}

impl TopRareExec {
    /// Creates a new [`TopRareExec`] node.
    #[must_use]
    pub fn new(
        input: Arc<dyn ExecutionPlan>,
        mode: TopRareMode,
        limit: u64,
        fields: Vec<String>,
        by: Vec<String>,
    ) -> Self {
        let in_schema = input.schema();
        let mut out_fields = Vec::new();
        for col in by.iter().chain(fields.iter()) {
            if !out_fields.iter().any(|f: &Field| f.name() == col) {
                if let Ok(field) = in_schema.field_with_name(col) {
                    out_fields.push(field.clone());
                } else {
                    out_fields.push(Field::new(col, DataType::Utf8, true));
                }
            }
        }
        out_fields.push(Field::new("count", DataType::Int64, false));
        let schema = Arc::new(Schema::new(out_fields));
        let props = make_plan_properties(Arc::clone(&schema));
        Self {
            input,
            mode,
            limit: limit.max(1) as usize,
            fields,
            by,
            schema,
            props,
        }
    }
}

impl DisplayAs for TopRareExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TopRareExec: mode={:?}, limit={}", self.mode, self.limit)
    }
}

impl ExecutionPlan for TopRareExec {
    fn name(&self) -> &str {
        "TopRareExec"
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
            .ok_or_else(|| DataFusionError::Plan("TopRareExec requires 1 child".to_owned()))?;
        Ok(Arc::new(Self::new(
            child,
            self.mode,
            self.limit as u64,
            self.fields.clone(),
            self.by.clone(),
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
        let mode = self.mode;
        let limit = self.limit;
        let target_fields = self.fields.clone();
        let by_fields = self.by.clone();
        let output_schema = Arc::clone(&self.schema);
        Ok(futures_stream_from_async(
            output_schema.clone(),
            async move {
                let (in_schema, rows) = collect_rows(&input, context).await?;
                let col_map = build_col_map(&in_schema);

                let by_idxs: Vec<Option<usize>> =
                    by_fields.iter().map(|n| col_map.get(n).copied()).collect();
                let fld_idxs: Vec<Option<usize>> = target_fields
                    .iter()
                    .map(|n| col_map.get(n).copied())
                    .collect();

                type TupleCount = (Vec<CellValue>, u64);
                type GroupBucket = (Vec<CellValue>, u64, HashMap<String, TupleCount>);
                // Group by `by_fields` -> counts of `target_fields` tuples.
                let mut groups: BTreeMap<String, GroupBucket> = BTreeMap::new();

                for row in &rows {
                    let by_vals: Vec<CellValue> = by_idxs
                        .iter()
                        .map(|i| i.map_or(CellValue::Null, |idx| row[idx].clone()))
                        .collect();
                    let by_key = by_vals
                        .iter()
                        .map(CellValue::key_string)
                        .collect::<Vec<_>>()
                        .join("\x1e");
                    let fld_vals: Vec<CellValue> = fld_idxs
                        .iter()
                        .map(|i| i.map_or(CellValue::Null, |idx| row[idx].clone()))
                        .collect();
                    let fld_key = fld_vals
                        .iter()
                        .map(CellValue::key_string)
                        .collect::<Vec<_>>()
                        .join("\x1e");

                    let entry = groups
                        .entry(by_key)
                        .or_insert_with(|| (by_vals, 0, HashMap::new()));
                    entry.1 += 1;
                    let tup = entry.2.entry(fld_key).or_insert_with(|| (fld_vals, 0));
                    tup.1 += 1;
                }

                let mut out_rows = Vec::new();
                for (_gk, (by_vals, _total, counts)) in groups {
                    let mut items: Vec<(Vec<CellValue>, u64)> = counts.into_values().collect();
                    items.sort_by(|a, b| {
                        let ord = match mode {
                            TopRareMode::Top => b.1.cmp(&a.1),
                            TopRareMode::Rare => a.1.cmp(&b.1),
                        };
                        if ord != std::cmp::Ordering::Equal {
                            return ord;
                        }
                        let a_key: Vec<String> = a.0.iter().map(CellValue::key_string).collect();
                        let b_key: Vec<String> = b.0.iter().map(CellValue::key_string).collect();
                        a_key.cmp(&b_key)
                    });
                    for (fld_vals, count) in items.into_iter().take(limit) {
                        let mut out_row = by_vals.clone();
                        for (i, name) in target_fields.iter().enumerate() {
                            if !by_fields.contains(name) {
                                out_row.push(fld_vals[i].clone());
                            }
                        }
                        out_row.push(CellValue::Int(count as i64));
                        out_rows.push(out_row);
                    }
                }
                rows_to_batch(&output_schema, &out_rows)
            },
        ))
    }
}

/// Kind of regex extraction/transformation performed by [`ParseGrokRexExec`].
#[derive(Debug, Clone)]
pub enum ParseGrokRexKind {
    /// `parse <field> '<regex_with_named_groups>'`
    Parse(CompiledParse),
    /// `grok <field> '<grok_pattern>'`
    Grok(CompiledGrok),
    /// `rex [field=<f>] [mode=extract|sed] [max_match=N] '<pattern>'`
    Rex(CompiledRex),
}

/// Unified DataFusion `ExecutionPlan` for `parse`, `grok`, and `rex` (`extract` & `sed`).
#[derive(Debug)]
pub struct ParseGrokRexExec {
    input: Arc<dyn ExecutionPlan>,
    field: String,
    kind: ParseGrokRexKind,
    schema: SchemaRef,
    props: Arc<PlanProperties>,
}

impl ParseGrokRexExec {
    /// Creates a new [`ParseGrokRexExec`] node.
    #[must_use]
    pub fn new(input: Arc<dyn ExecutionPlan>, field: String, kind: ParseGrokRexKind) -> Self {
        let mut fields: Vec<Field> = input
            .schema()
            .fields()
            .iter()
            .map(|f| (**f).clone())
            .collect();
        match &kind {
            ParseGrokRexKind::Parse(p) => {
                for name in &p.capture_names {
                    if !fields.iter().any(|f| f.name() == name) {
                        fields.push(Field::new(name, DataType::Utf8, true));
                    }
                }
            }
            ParseGrokRexKind::Grok(g) => {
                for name in &g.capture_names {
                    if !fields.iter().any(|f| f.name() == name) {
                        fields.push(Field::new(name, DataType::Utf8, true));
                    }
                }
            }
            ParseGrokRexKind::Rex(CompiledRex::Extract { capture_names, .. }) => {
                for name in capture_names {
                    if !fields.iter().any(|f| f.name() == name) {
                        fields.push(Field::new(name, DataType::Utf8, true));
                    }
                }
            }
            ParseGrokRexKind::Rex(CompiledRex::Sed { .. }) => {
                if let Some(f) = fields.iter_mut().find(|f| f.name() == &field) {
                    *f = Field::new(f.name(), DataType::Utf8, true);
                }
            }
        }
        let schema = Arc::new(Schema::new(fields));
        let props = make_plan_properties(Arc::clone(&schema));
        Self {
            input,
            field,
            kind,
            schema,
            props,
        }
    }
}

impl DisplayAs for ParseGrokRexExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ParseGrokRexExec: field={}", self.field)
    }
}

impl ExecutionPlan for ParseGrokRexExec {
    fn name(&self) -> &str {
        "ParseGrokRexExec"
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
            .ok_or_else(|| DataFusionError::Plan("ParseGrokRexExec requires 1 child".to_owned()))?;
        Ok(Arc::new(Self::new(
            child,
            self.field.clone(),
            self.kind.clone(),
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
        let field = self.field.clone();
        let kind = self.kind.clone();
        let output_schema = Arc::clone(&self.schema);
        Ok(futures_stream_from_async(
            output_schema.clone(),
            async move {
                let (in_schema, mut rows) = collect_rows(&input, context).await?;
                let mut col_map = build_col_map(&in_schema);
                let src_idx = col_map.get(&field).copied();
                let mut num_cols = in_schema.fields().len();

                match &kind {
                    ParseGrokRexKind::Parse(p) => {
                        let out_idxs: Vec<usize> = p
                            .capture_names
                            .iter()
                            .map(|name| {
                                ensure_col_idx(name, &mut col_map, &mut num_cols, &mut rows)
                            })
                            .collect();
                        for r in &mut rows {
                            let text = src_idx
                                .map(|i| r[i].to_display_string())
                                .unwrap_or_default();
                            let vals = p.extract(&text);
                            for (idx, v) in out_idxs.iter().zip(vals) {
                                r[*idx] = v.map_or_else(
                                    || CellValue::Str(String::new()),
                                    |s| CellValue::Str(s.to_owned()),
                                );
                            }
                        }
                    }
                    ParseGrokRexKind::Grok(g) => {
                        let out_idxs: Vec<usize> = g
                            .capture_names
                            .iter()
                            .map(|name| {
                                ensure_col_idx(name, &mut col_map, &mut num_cols, &mut rows)
                            })
                            .collect();
                        for r in &mut rows {
                            let text = src_idx
                                .map(|i| r[i].to_display_string())
                                .unwrap_or_default();
                            let vals = g.extract(&text);
                            for (idx, v) in out_idxs.iter().zip(vals) {
                                r[*idx] = v.map_or_else(
                                    || CellValue::Str(String::new()),
                                    |s| CellValue::Str(s.to_owned()),
                                );
                            }
                        }
                    }
                    ParseGrokRexKind::Rex(CompiledRex::Extract {
                        regex,
                        capture_names,
                        max_match,
                    }) => {
                        let out_idxs: Vec<usize> = capture_names
                            .iter()
                            .map(|name| {
                                ensure_col_idx(name, &mut col_map, &mut num_cols, &mut rows)
                            })
                            .collect();
                        for r in &mut rows {
                            let text = src_idx
                                .map(|i| r[i].to_display_string())
                                .unwrap_or_default();
                            let mut matches = regex.captures_iter(&text).take(*max_match);
                            if *max_match == 1 {
                                if let Some(caps) = matches.next() {
                                    for (name, &idx) in capture_names.iter().zip(out_idxs.iter()) {
                                        r[idx] = caps.name(name).map_or(CellValue::Null, |m| {
                                            CellValue::Str(m.as_str().to_owned())
                                        });
                                    }
                                }
                            } else {
                                let all: Vec<_> = matches.collect();
                                for (name, &idx) in capture_names.iter().zip(out_idxs.iter()) {
                                    let vals: Vec<CellValue> = all
                                        .iter()
                                        .filter_map(|c| {
                                            c.name(name)
                                                .map(|m| CellValue::Str(m.as_str().to_owned()))
                                        })
                                        .collect();
                                    r[idx] = if vals.is_empty() {
                                        CellValue::Null
                                    } else {
                                        CellValue::List(vals)
                                    };
                                }
                            }
                        }
                    }
                    ParseGrokRexKind::Rex(rex @ CompiledRex::Sed { .. }) => {
                        if let Some(i) = src_idx {
                            for r in &mut rows {
                                if !r[i].is_null() {
                                    let text = r[i].to_display_string();
                                    if let Some(out) = rex.apply_sed(&text) {
                                        r[i] = CellValue::Str(out);
                                    }
                                }
                            }
                        }
                    }
                }

                rows_to_batch(&output_schema, &rows)
            },
        ))
    }
}

fn ensure_col_idx(
    name: &str,
    col_map: &mut HashMap<String, usize>,
    num_cols: &mut usize,
    rows: &mut [Vec<CellValue>],
) -> usize {
    if let Some(&idx) = col_map.get(name) {
        idx
    } else {
        let idx = *num_cols;
        *num_cols += 1;
        col_map.insert(name.to_owned(), idx);
        for r in rows.iter_mut() {
            r.push(CellValue::Null);
        }
        idx
    }
}

/// Adapts a single async `Result<RecordBatch>` future into a DataFusion `SendableRecordBatchStream`
/// without requiring a direct `futures` crate dependency.
pub(crate) fn futures_stream_from_async<F>(schema: SchemaRef, fut: F) -> SendableRecordBatchStream
where
    F: std::future::Future<Output = DfResult<RecordBatch>> + Send + 'static,
{
    use datafusion::physical_plan::stream::RecordBatchReceiverStreamBuilder;

    let mut builder = RecordBatchReceiverStreamBuilder::new(schema, 1);
    let tx = builder.tx();
    builder.spawn(async move {
        let res = fut.await;
        let _ = tx.send(res).await;
        Ok(())
    });
    builder.build()
}
