//! Sort keys of the documents of a segment, read from its doc values.

use quorix_common::{
    FieldId, QuorixError, QuorixResult, SELECTION_MASK_DOCS, SELECTION_MASK_WORDS,
};

use super::{IndexSortSpec, SortKeyValue};
use crate::doc_values::{ColumnKind, DocValuesSectionReader, decode_doc_values_bytes};
use crate::qseg::{QsegReader, SectionKind};

/// Which value of a multi-valued field orders a document (`index.sort.mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexSortMode {
    /// The smallest value.
    Min,
    /// The largest value.
    Max,
}

/// The sort of an index: the persisted spec plus the multi-value mode of each field.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexSortPlan {
    /// Fields with their order and missing value placement.
    pub spec: IndexSortSpec,
    /// One mode per field of `spec`.
    pub modes: Vec<IndexSortMode>,
}

fn corrupt(err: impl std::fmt::Display) -> QuorixError {
    QuorixError::StorageCorruption {
        reason: format!("index sort keys: {err}"),
        caused_by: None,
    }
}

/// Keeps the smallest or largest candidate seen so far.
fn better<T>(slot: &mut Option<T>, value: T, mode: IndexSortMode, less: impl Fn(&T, &T) -> bool) {
    let replace = match slot {
        None => true,
        Some(current) => match mode {
            IndexSortMode::Min => less(&value, current),
            IndexSortMode::Max => less(current, &value),
        },
    };
    if replace {
        *slot = Some(value);
    }
}

/// Reads the sort key of every document of `qseg`; a field the segment does not hold is missing
/// for all its documents.
pub fn sort_keys_from_qseg(
    qseg: &QsegReader,
    plan: &IndexSortPlan,
) -> QuorixResult<Vec<Vec<SortKeyValue>>> {
    let doc_count = qseg.doc_count() as usize;
    let mut keys: Vec<Vec<SortKeyValue>> = vec![Vec::with_capacity(plan.spec.len()); doc_count];
    let infos = qseg.read_field_infos().map_err(corrupt)?;
    let section = qseg
        .section_bytes(SectionKind::DocValues)
        .map(decode_doc_values_bytes)
        .transpose()
        .map_err(corrupt)?;
    let reader = section
        .as_deref()
        .map(DocValuesSectionReader::open)
        .transpose()
        .map_err(corrupt)?;
    for (field, mode) in plan.spec.fields().iter().zip(&plan.modes) {
        let column = infos.as_ref().and_then(|infos| {
            let id = infos
                .fields
                .iter()
                .find(|entry| entry.name == field.field_name)
                .map(|entry| FieldId::new(entry.field_id))?;
            let reader = reader.as_ref()?;
            reader.find_entry(id).map(|entry| (reader, id, *entry))
        });
        let Some((reader, id, entry)) = column else {
            for key in &mut keys {
                key.push(SortKeyValue::Missing);
            }
            continue;
        };
        let live = [u64::MAX; SELECTION_MASK_WORDS];
        let windows = (0..doc_count as u32).step_by(SELECTION_MASK_DOCS as usize);
        let mut best_i64: Vec<Option<i64>> = Vec::new();
        let mut best_u64: Vec<Option<u64>> = Vec::new();
        let mut best_f64: Vec<Option<f64>> = Vec::new();
        let mut best_ord: Vec<Option<u32>> = Vec::new();
        let kind = entry.kind().map_err(corrupt)?;
        match kind {
            ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                let col = reader.open_numeric_column(id).map_err(corrupt)?;
                best_i64.resize(doc_count, None);
                for base in windows {
                    col.for_each_batch_1024_i64(base, &live, |doc, values| {
                        for &v in values {
                            better(&mut best_i64[doc as usize], v, *mode, |a, b| a < b);
                        }
                    })
                    .map_err(corrupt)?;
                }
            }
            ColumnKind::NumericU64 => {
                let col = reader.open_numeric_column(id).map_err(corrupt)?;
                best_u64.resize(doc_count, None);
                for base in windows {
                    col.for_each_batch_1024_u64(base, &live, |doc, values| {
                        for &v in values {
                            better(&mut best_u64[doc as usize], v, *mode, |a, b| a < b);
                        }
                    })
                    .map_err(corrupt)?;
                }
            }
            ColumnKind::NumericF64 => {
                let col = reader.open_numeric_column(id).map_err(corrupt)?;
                best_f64.resize(doc_count, None);
                for base in windows {
                    col.for_each_batch_1024_f64(base, &live, |doc, values| {
                        for &v in values {
                            better(&mut best_f64[doc as usize], v, *mode, |a, b| {
                                a.total_cmp(b).is_lt()
                            });
                        }
                    })
                    .map_err(corrupt)?;
                }
            }
            ColumnKind::Boolean => {
                let col = reader.open_numeric_column(id).map_err(corrupt)?;
                best_i64.resize(doc_count, None);
                for base in windows {
                    col.for_each_batch_1024_bool(base, &live, |doc, values| {
                        for &v in values {
                            better(&mut best_i64[doc as usize], i64::from(v), *mode, |a, b| {
                                a < b
                            });
                        }
                    })
                    .map_err(corrupt)?;
                }
            }
            ColumnKind::SortedKeyword => {
                let col = reader.sorted_keyword_column(id).map_err(corrupt)?;
                best_ord.resize(doc_count, None);
                for base in windows {
                    col.for_each_batch_1024_ordinals(base, &live, |doc, ord| {
                        // Ordinals follow the byte order of the sorted dictionary.
                        better(&mut best_ord[doc as usize], ord, *mode, |a, b| a < b);
                    })
                    .map_err(corrupt)?;
                }
                for (key, ord) in keys.iter_mut().zip(&best_ord) {
                    key.push(match ord {
                        Some(ord) => {
                            SortKeyValue::Bytes(col.dict().get_term_owned(*ord).map_err(corrupt)?)
                        }
                        None => SortKeyValue::Missing,
                    });
                }
            }
        }
        match kind {
            ColumnKind::NumericI64 | ColumnKind::DateMillis | ColumnKind::Boolean => {
                for (key, v) in keys.iter_mut().zip(&best_i64) {
                    key.push(v.map_or(SortKeyValue::Missing, SortKeyValue::I64));
                }
            }
            ColumnKind::NumericU64 => {
                for (key, v) in keys.iter_mut().zip(&best_u64) {
                    key.push(v.map_or(SortKeyValue::Missing, SortKeyValue::U64));
                }
            }
            ColumnKind::NumericF64 => {
                for (key, v) in keys.iter_mut().zip(&best_f64) {
                    key.push(v.map_or(SortKeyValue::Missing, SortKeyValue::F64));
                }
            }
            ColumnKind::SortedKeyword => {}
        }
    }
    Ok(keys)
}
