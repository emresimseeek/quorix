//! The `_seq_no` of a segment as a numeric doc values column.
//!
//! Segments keep the sequence number of each document in their `_id` index only. The column is
//! built from it the first time a search asks for it, so older segments answer too and merged
//! segments need nothing extra.

use quorix_common::FieldId;

use crate::doc_values::{
    ColumnKind, DocValuesSectionReader, DocValuesSectionWriter, FieldColumnDirEntry,
    NumericWindowBounds,
};
use crate::id_index::IdPrimaryIndexReader;
use crate::qseg::FieldInfoEntry;

/// Field id a segment reader reports for `_seq_no`. Real field ids are small counters.
pub(super) const SEQ_NO_FIELD_ID: FieldId = FieldId::new(u32::MAX - 1);

/// Section bytes of the column and what is needed to open it.
pub(super) struct SeqNoColumn {
    pub(super) bytes: Vec<u8>,
    pub(super) doc_count: u32,
    pub(super) entry: FieldColumnDirEntry,
    pub(super) block_offsets: Box<[u64]>,
    pub(super) window_bounds: Box<[NumericWindowBounds]>,
}

impl SeqNoColumn {
    /// Builds the column from the entries of `ids`. Documents without an entry, such as the
    /// replaced versions of a document, have no value.
    pub(super) fn build(ids: &IdPrimaryIndexReader<'_>, doc_count: u32) -> Option<Self> {
        let mut values = vec![None; doc_count as usize];
        let mut present = 0_usize;
        for item in ids.iter() {
            let (_, entry) = item.ok()?;
            if let Some(slot) = values.get_mut(entry.doc_id as usize)
                && slot.is_none()
            {
                *slot = Some(entry.seq_no.as_i64());
                present += 1;
            }
        }
        let mut writer = DocValuesSectionWriter::new(doc_count).ok()?;
        if present == values.len() {
            let dense: Vec<i64> = values.iter().map(|v| v.unwrap_or_default()).collect();
            writer.add_dense_i64_column(SEQ_NO_FIELD_ID, &dense).ok()?;
        } else {
            writer.add_i64_column(SEQ_NO_FIELD_ID, &values).ok()?;
        }
        let (bytes, _) = writer.finish().ok()?;
        let section = DocValuesSectionReader::open(&bytes).ok()?;
        let entry = *section.directory().first()?;
        let block_offsets = section.parse_numeric_block_offsets(&entry).ok()?;
        let window_bounds = section
            .parse_numeric_window_bounds(&entry, ColumnKind::NumericI64, &block_offsets)
            .ok()?;
        Some(Self {
            bytes,
            doc_count,
            entry,
            block_offsets,
            window_bounds,
        })
    }
}

/// Field information of the `_seq_no` column.
pub(super) fn seq_no_field_info() -> FieldInfoEntry {
    FieldInfoEntry {
        field_id: SEQ_NO_FIELD_ID.as_u32(),
        name: "_seq_no".to_owned(),
        field_type: "long".to_owned(),
        multi_valued: false,
        indexed: false,
        doc_values: true,
        stored: false,
        norms: false,
        has_positions: false,
        has_offsets: false,
        analyzer: None,
        similarity: None,
    }
}
