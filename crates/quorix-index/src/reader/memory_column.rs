//! A Doc Values column built in memory for one segment, for values that no stored field holds
//! (the result of a script, a `missing` replacement) but that the readers of the aggregations
//! must read like any other column.

use quorix_common::{EffectiveLiveDocs, FieldId};

use super::scoped::ScopedDocValues;
use crate::doc_values::{
    ColumnKind, DocValuesError, DocValuesSectionReader, DocValuesSectionWriter,
    FieldColumnDirEntry, NumericWindowBounds,
};

/// One column in the container format of Section 4, owned by the value that built it.
pub struct MemoryColumn {
    bytes: Vec<u8>,
    doc_count: u32,
    entry: FieldColumnDirEntry,
    kind: ColumnKind,
    block_offsets: Box<[u64]>,
    window_bounds: Box<[NumericWindowBounds]>,
}

impl MemoryColumn {
    fn from_writer(
        writer: DocValuesSectionWriter,
        field_id: FieldId,
    ) -> Result<Self, DocValuesError> {
        let doc_count = writer.doc_count();
        let (bytes, _summary) = writer.finish()?;
        let (entry, kind, block_offsets, window_bounds) = {
            let reader = DocValuesSectionReader::open(&bytes)?;
            let entry = *reader
                .find_entry(field_id)
                .ok_or(DocValuesError::FieldNotFound {
                    field_id: field_id.as_u32(),
                })?;
            let kind = entry.kind()?;
            if kind == ColumnKind::SortedKeyword {
                (entry, kind, Box::default(), Box::default())
            } else {
                let offsets = reader.parse_numeric_block_offsets(&entry)?;
                let bounds = reader.parse_numeric_window_bounds(&entry, kind, &offsets)?;
                (entry, kind, offsets, bounds)
            }
        };
        Ok(Self {
            bytes,
            doc_count,
            entry,
            kind,
            block_offsets,
            window_bounds,
        })
    }

    /// Signed integers (`date` columns hold epoch milliseconds); `docs[i]` are the values of
    /// document `i`.
    pub fn from_i64<S: AsRef<[i64]>>(
        field_id: FieldId,
        date: bool,
        docs: &[S],
    ) -> Result<Self, DocValuesError> {
        let mut writer = DocValuesSectionWriter::new(doc_total(docs.len())?)?;
        let multi = docs.iter().any(|d| d.as_ref().len() > 1);
        match (multi, date) {
            (false, false) => {
                let singles: Vec<Option<i64>> =
                    docs.iter().map(|d| d.as_ref().first().copied()).collect();
                writer.add_i64_column(field_id, &singles)?;
            }
            (false, true) => {
                let singles: Vec<Option<i64>> =
                    docs.iter().map(|d| d.as_ref().first().copied()).collect();
                writer.add_date_millis_column(field_id, &singles)?;
            }
            (true, false) => {
                writer.add_multi_i64_column(field_id, docs)?;
            }
            (true, true) => {
                writer.add_multi_date_millis_column(field_id, docs)?;
            }
        }
        Self::from_writer(writer, field_id)
    }

    /// Doubles.
    pub fn from_f64<S: AsRef<[f64]>>(
        field_id: FieldId,
        docs: &[S],
    ) -> Result<Self, DocValuesError> {
        let mut writer = DocValuesSectionWriter::new(doc_total(docs.len())?)?;
        if docs.iter().any(|d| d.as_ref().len() > 1) {
            writer.add_multi_f64_column(field_id, docs)?;
        } else {
            let singles: Vec<Option<f64>> =
                docs.iter().map(|d| d.as_ref().first().copied()).collect();
            writer.add_f64_column(field_id, &singles)?;
        }
        Self::from_writer(writer, field_id)
    }

    /// Booleans.
    pub fn from_bool<S: AsRef<[bool]>>(
        field_id: FieldId,
        docs: &[S],
    ) -> Result<Self, DocValuesError> {
        let mut writer = DocValuesSectionWriter::new(doc_total(docs.len())?)?;
        if docs.iter().any(|d| d.as_ref().len() > 1) {
            writer.add_multi_bool_column(field_id, docs)?;
        } else {
            let singles: Vec<Option<bool>> =
                docs.iter().map(|d| d.as_ref().first().copied()).collect();
            writer.add_bool_column(field_id, &singles)?;
        }
        Self::from_writer(writer, field_id)
    }

    /// Keyword values; the values of a document must be sorted and free of duplicates.
    pub fn from_keywords<S: AsRef<[Vec<u8>]>>(
        field_id: FieldId,
        docs: &[S],
    ) -> Result<Self, DocValuesError> {
        let mut writer = DocValuesSectionWriter::new(doc_total(docs.len())?)?;
        if docs.iter().any(|d| d.as_ref().len() > 1) {
            writer.add_sorted_keyword_multi_column(field_id, docs)?;
        } else {
            let singles: Vec<Option<&[u8]>> = docs
                .iter()
                .map(|d| d.as_ref().first().map(Vec::as_slice))
                .collect();
            writer.add_sorted_keyword_column(field_id, &singles)?;
        }
        Self::from_writer(writer, field_id)
    }

    /// Kind of the values in the column.
    #[must_use]
    pub const fn kind(&self) -> ColumnKind {
        self.kind
    }

    /// Bytes the column holds.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.bytes.len() + self.block_offsets.len() * 8 + self.window_bounds.len() * 32
    }

    /// A scoped view of the column; `live_docs` must be the effective live documents of the
    /// segment the column was built for.
    #[must_use]
    pub fn view<'a>(
        &'a self,
        live_docs: EffectiveLiveDocs<'a>,
        dls_active: bool,
    ) -> Option<ScopedDocValues<'a>> {
        if self.kind == ColumnKind::SortedKeyword {
            let reader = DocValuesSectionReader::sorted_keyword_column_unverified(
                &self.bytes,
                self.doc_count,
                &self.entry,
            )
            .ok()?;
            return Some(ScopedDocValues::new_sorted_keyword(
                reader, live_docs, dls_active,
            ));
        }
        let reader = DocValuesSectionReader::open_numeric_column_cached(
            &self.bytes,
            self.doc_count,
            &self.entry,
            self.kind,
            &self.block_offsets,
            &self.window_bounds,
        );
        Some(ScopedDocValues::new_numeric(reader, live_docs, dls_active))
    }
}

fn doc_total(len: usize) -> Result<u32, DocValuesError> {
    u32::try_from(len).map_err(|_| DocValuesError::DocCountExceedsLimit {
        doc_count: u32::MAX,
    })
}
