//! Column-wise `DOC_VALUES` merge.
//!
//! Numeric, date and boolean columns are read window by window (1024 documents) from every
//! input and encoded into 4096-document blocks as they arrive, so no per-document value vector
//! is ever built. Sorted keyword columns merge the used terms of the per-segment dictionaries
//! with a k-way merge and rewrite the ordinals through a per-segment remap table; documents
//! carry 4-byte ordinals instead of cloned terms. The produced columns are byte-identical to
//! the ones the one-shot `DocValuesSectionWriter::add_*_column` calls produce for the same
//! values.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use quorix_common::{
    FieldId, QuorixError, QuorixResult, SELECTION_MASK_DOCS, SELECTION_MASK_WORDS, SegmentUlid,
};

use crate::doc_values::{
    ColumnBlockStream, DOC_VALUES_BLOCK_DOCS, DocValuesError, DocValuesIter,
    DocValuesSectionReader, DocValuesSectionWriter, FrontCodedDictBuilder, MISSING_KEYWORD_ORDINAL,
    NumericColumnReader, SortedKeywordColumnReader, SortedKeywordDictIter,
};
use crate::merge::delete_queue::DELETED_DOC_ID;
use crate::merge::kway::KWayHeap;
use crate::qseg::{SECTION_COPY_BUF_BYTES, TempFileGuard, temp_section_path};

const WINDOW_DOCS: usize = SELECTION_MASK_DOCS as usize;
const ALL_LIVE: [u64; SELECTION_MASK_WORDS] = [u64::MAX; SELECTION_MASK_WORDS];

/// Order in which the merged documents are visited.
pub(super) enum DocOrder {
    /// Live documents of the inputs, taken in input order, receive consecutive new ids.
    Concat,
    /// `(input, old doc)` of every new doc, for merges that interleave documents.
    Explicit(Vec<(u32, u32)>),
}

impl DocOrder {
    /// Classifies `remaps` (`remaps[input][old doc] = new doc`, `DELETED_DOC_ID` when dropped).
    pub(super) fn build(remaps: &[Vec<u32>], live_doc_count: u32) -> QuorixResult<Self> {
        let mut next = 0u64;
        let mut concat = true;
        'scan: for remap in remaps {
            for &new_doc in remap {
                if new_doc == DELETED_DOC_ID {
                    continue;
                }
                if u64::from(new_doc) != next {
                    concat = false;
                    break 'scan;
                }
                next += 1;
            }
        }
        if concat && next == u64::from(live_doc_count) {
            return Ok(Self::Concat);
        }
        let mut order = vec![(u32::MAX, 0u32); live_doc_count as usize];
        let mut assigned = 0u64;
        for (seg, remap) in remaps.iter().enumerate() {
            for (old_doc, &new_doc) in remap.iter().enumerate() {
                if new_doc == DELETED_DOC_ID {
                    continue;
                }
                let slot = order.get_mut(new_doc as usize).ok_or_else(|| {
                    QuorixError::StorageCorruption {
                        reason: format!("merge remap target {new_doc} exceeds {live_doc_count}"),
                        caused_by: None,
                    }
                })?;
                if slot.0 != u32::MAX {
                    return Err(QuorixError::StorageCorruption {
                        reason: format!("merge remap assigns new doc {new_doc} twice"),
                        caused_by: None,
                    });
                }
                *slot = (seg as u32, old_doc as u32);
                assigned += 1;
            }
        }
        if assigned != u64::from(live_doc_count) {
            return Err(QuorixError::StorageCorruption {
                reason: format!("merge remap covers {assigned} of {live_doc_count} live docs"),
                caused_by: None,
            });
        }
        Ok(Self::Explicit(order))
    }
}

/// Inputs shared by every column of one doc-values merge.
pub(super) struct ColumnInputs<'r, 'a> {
    pub(super) readers: &'r [Option<DocValuesSectionReader<'a>>],
    pub(super) remaps: &'r [Vec<u32>],
    pub(super) order: &'r DocOrder,
}

/// Scalar types stored in numeric doc-values columns.
pub(super) trait DvValue: Copy + 'static {
    /// Calls `f(doc, values)` for every present document of the 1024-doc window at `base`.
    fn for_each_batch(
        col: &NumericColumnReader<'_>,
        base: u32,
        f: &mut dyn FnMut(u32, &[Self]),
    ) -> Result<(), DocValuesError>;

    /// Returns every value stored for `doc`.
    fn values(
        col: &NumericColumnReader<'_>,
        doc: u32,
    ) -> Result<DocValuesIter<Self>, DocValuesError>;

    fn push_single(
        writer: &DocValuesSectionWriter,
        stream: &mut ColumnBlockStream,
        chunk: &[Option<Self>],
    ) -> Result<(), DocValuesError>;

    fn push_multi(
        writer: &DocValuesSectionWriter,
        stream: &mut ColumnBlockStream,
        chunk: &[&[Self]],
    ) -> Result<(), DocValuesError>;

    /// Folds `value` into the live `(min, max)` range.
    fn observe(range: &mut Option<(Self, Self)>, value: Self);
}

impl DvValue for i64 {
    fn for_each_batch(
        col: &NumericColumnReader<'_>,
        base: u32,
        f: &mut dyn FnMut(u32, &[Self]),
    ) -> Result<(), DocValuesError> {
        col.for_each_batch_1024_i64(base, &ALL_LIVE, f)
    }

    fn values(
        col: &NumericColumnReader<'_>,
        doc: u32,
    ) -> Result<DocValuesIter<Self>, DocValuesError> {
        col.iter_doc_values_i64(doc)
    }

    fn push_single(
        writer: &DocValuesSectionWriter,
        stream: &mut ColumnBlockStream,
        chunk: &[Option<Self>],
    ) -> Result<(), DocValuesError> {
        writer.push_i64_block(stream, chunk)
    }

    fn push_multi(
        writer: &DocValuesSectionWriter,
        stream: &mut ColumnBlockStream,
        chunk: &[&[Self]],
    ) -> Result<(), DocValuesError> {
        writer.push_multi_i64_block(stream, chunk)
    }

    fn observe(range: &mut Option<(Self, Self)>, value: Self) {
        *range = Some(range.map_or((value, value), |(lo, hi)| (lo.min(value), hi.max(value))));
    }
}

impl DvValue for u64 {
    fn for_each_batch(
        col: &NumericColumnReader<'_>,
        base: u32,
        f: &mut dyn FnMut(u32, &[Self]),
    ) -> Result<(), DocValuesError> {
        col.for_each_batch_1024_u64(base, &ALL_LIVE, f)
    }

    fn values(
        col: &NumericColumnReader<'_>,
        doc: u32,
    ) -> Result<DocValuesIter<Self>, DocValuesError> {
        col.iter_doc_values_u64(doc)
    }

    fn push_single(
        writer: &DocValuesSectionWriter,
        stream: &mut ColumnBlockStream,
        chunk: &[Option<Self>],
    ) -> Result<(), DocValuesError> {
        writer.push_u64_block(stream, chunk)
    }

    fn push_multi(
        writer: &DocValuesSectionWriter,
        stream: &mut ColumnBlockStream,
        chunk: &[&[Self]],
    ) -> Result<(), DocValuesError> {
        writer.push_multi_u64_block(stream, chunk)
    }

    fn observe(range: &mut Option<(Self, Self)>, value: Self) {
        *range = Some(range.map_or((value, value), |(lo, hi)| (lo.min(value), hi.max(value))));
    }
}

impl DvValue for f64 {
    fn for_each_batch(
        col: &NumericColumnReader<'_>,
        base: u32,
        f: &mut dyn FnMut(u32, &[Self]),
    ) -> Result<(), DocValuesError> {
        col.for_each_batch_1024_f64(base, &ALL_LIVE, f)
    }

    fn values(
        col: &NumericColumnReader<'_>,
        doc: u32,
    ) -> Result<DocValuesIter<Self>, DocValuesError> {
        col.iter_doc_values_f64(doc)
    }

    fn push_single(
        writer: &DocValuesSectionWriter,
        stream: &mut ColumnBlockStream,
        chunk: &[Option<Self>],
    ) -> Result<(), DocValuesError> {
        writer.push_f64_block(stream, chunk)
    }

    fn push_multi(
        writer: &DocValuesSectionWriter,
        stream: &mut ColumnBlockStream,
        chunk: &[&[Self]],
    ) -> Result<(), DocValuesError> {
        writer.push_multi_f64_block(stream, chunk)
    }

    /// `NaN` never widens the range, matching the footer min/max rules.
    fn observe(range: &mut Option<(Self, Self)>, value: Self) {
        if !value.is_nan() {
            *range = Some(range.map_or((value, value), |(lo, hi)| (lo.min(value), hi.max(value))));
        }
    }
}

impl DvValue for bool {
    fn for_each_batch(
        col: &NumericColumnReader<'_>,
        base: u32,
        f: &mut dyn FnMut(u32, &[Self]),
    ) -> Result<(), DocValuesError> {
        col.for_each_batch_1024_bool(base, &ALL_LIVE, f)
    }

    fn values(
        col: &NumericColumnReader<'_>,
        doc: u32,
    ) -> Result<DocValuesIter<Self>, DocValuesError> {
        col.iter_doc_values_bool(doc)
    }

    fn push_single(
        writer: &DocValuesSectionWriter,
        stream: &mut ColumnBlockStream,
        chunk: &[Option<Self>],
    ) -> Result<(), DocValuesError> {
        writer.push_bool_block(stream, chunk)
    }

    fn push_multi(
        writer: &DocValuesSectionWriter,
        stream: &mut ColumnBlockStream,
        chunk: &[&[Self]],
    ) -> Result<(), DocValuesError> {
        writer.push_multi_bool_block(stream, chunk)
    }

    fn observe(_range: &mut Option<(Self, Self)>, _value: Self) {}
}

/// Accumulates merged documents and encodes them block by block.
struct NumericSink<'w, T: DvValue> {
    writer: &'w mut DocValuesSectionWriter,
    stream: ColumnBlockStream,
    multi: bool,
    spilled: bool,
    single: Vec<Option<T>>,
    flat: Vec<T>,
    ends: Vec<usize>,
    range: Option<(T, T)>,
    doc_count: u64,
}

impl<'w, T: DvValue> NumericSink<'w, T> {
    fn new(writer: &'w mut DocValuesSectionWriter, multi: bool, blocks: usize) -> Self {
        let spilled = writer.is_spilled();
        Self {
            writer,
            stream: ColumnBlockStream::with_capacity(if spilled { 1 } else { blocks }),
            multi,
            spilled,
            single: Vec::new(),
            flat: Vec::new(),
            ends: Vec::new(),
            range: None,
            doc_count: 0,
        }
    }

    /// Appends the next merged document (an empty row marks a document without values).
    fn push_doc(&mut self, row: &[T]) -> QuorixResult<()> {
        // A single-valued column keeps the first value of a document only.
        let kept = if self.multi {
            row
        } else {
            &row[..row.len().min(1)]
        };
        if !kept.is_empty() {
            self.doc_count += 1;
            for &value in kept {
                T::observe(&mut self.range, value);
            }
        }
        if self.multi {
            self.flat.extend_from_slice(kept);
            self.ends.push(self.flat.len());
            if self.ends.len() == DOC_VALUES_BLOCK_DOCS {
                self.flush()?;
            }
        } else {
            self.single.push(kept.first().copied());
            if self.single.len() == DOC_VALUES_BLOCK_DOCS {
                self.flush()?;
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> QuorixResult<()> {
        if self.multi {
            if self.ends.is_empty() {
                return Ok(());
            }
            let mut rows: Vec<&[T]> = Vec::with_capacity(self.ends.len());
            let mut start = 0usize;
            for &end in &self.ends {
                rows.push(&self.flat[start..end]);
                start = end;
            }
            T::push_multi(&*self.writer, &mut self.stream, &rows)?;
            if self.spilled {
                self.writer.spill_stream_blocks(&mut self.stream)?;
            }
            self.flat.clear();
            self.ends.clear();
        } else {
            if self.single.is_empty() {
                return Ok(());
            }
            T::push_single(&*self.writer, &mut self.stream, &self.single)?;
            if self.spilled {
                self.writer.spill_stream_blocks(&mut self.stream)?;
            }
            self.single.clear();
        }
        Ok(())
    }

    fn finish(mut self) -> QuorixResult<NumericOutcome<T>> {
        self.flush()?;
        Ok(NumericOutcome {
            stream: self.stream,
            range: self.range,
            doc_count: self.doc_count,
        })
    }
}

/// Encoded blocks of one merged numeric column plus its live statistics.
pub(super) struct NumericOutcome<T> {
    pub(super) stream: ColumnBlockStream,
    /// Smallest and largest live value (`NaN` and booleans excluded).
    pub(super) range: Option<(T, T)>,
    /// Live documents holding at least one value.
    pub(super) doc_count: u64,
}

fn open_numeric_columns<'r, 'a>(
    inputs: &ColumnInputs<'r, 'a>,
    field_id: FieldId,
) -> QuorixResult<Vec<Option<NumericColumnReader<'a>>>> {
    let mut cols = Vec::with_capacity(inputs.readers.len());
    for reader in inputs.readers {
        cols.push(match reader {
            Some(r) if r.find_entry(field_id).is_some() => Some(r.open_numeric_column(field_id)?),
            _ => None,
        });
    }
    Ok(cols)
}

/// Merges one numeric, date or boolean column of every input into encoded blocks.
///
/// When `writer.is_spilled()` is true, each 4096-doc block is streamed directly to the spill
/// file and `NumericOutcome.stream` carries only the doc count and stats (empty `blocks`).
pub(super) fn merge_numeric_column<T: DvValue>(
    writer: &mut DocValuesSectionWriter,
    inputs: &ColumnInputs<'_, '_>,
    field_id: FieldId,
    multi: bool,
) -> QuorixResult<NumericOutcome<T>> {
    let cols = open_numeric_columns(inputs, field_id)?;
    let blocks = (writer.doc_count() as usize).div_ceil(DOC_VALUES_BLOCK_DOCS);
    if writer.is_spilled() {
        writer.begin_spilled_numeric_column()?;
    }
    let mut sink = NumericSink::<T>::new(writer, multi, blocks);

    match inputs.order {
        DocOrder::Concat => {
            let mut win_rows: Vec<(u32, usize, usize)> = Vec::new();
            let mut win_vals: Vec<T> = Vec::new();
            for (remap, col) in inputs.remaps.iter().zip(&cols) {
                let Some(col) = col else {
                    for _ in remap.iter().filter(|&&d| d != DELETED_DOC_ID) {
                        sink.push_doc(&[])?;
                    }
                    continue;
                };
                let mut base = 0usize;
                while base < remap.len() {
                    win_rows.clear();
                    win_vals.clear();
                    T::for_each_batch(col, base as u32, &mut |doc, vals| {
                        win_rows.push((doc - base as u32, win_vals.len(), vals.len()));
                        win_vals.extend_from_slice(vals);
                    })?;
                    let end = (base + WINDOW_DOCS).min(remap.len());
                    let mut next_row = 0usize;
                    for (local, &new_doc) in (0u32..).zip(&remap[base..end]) {
                        let row = match win_rows.get(next_row) {
                            Some(&(row_local, start, len)) if row_local == local => {
                                next_row += 1;
                                &win_vals[start..start + len]
                            }
                            _ => &[],
                        };
                        if new_doc != DELETED_DOC_ID {
                            sink.push_doc(row)?;
                        }
                    }
                    base = end;
                }
            }
        }
        DocOrder::Explicit(order) => {
            let mut row: Vec<T> = Vec::new();
            for &(seg, old_doc) in order {
                row.clear();
                if let Some(col) = &cols[seg as usize] {
                    row.extend(T::values(col, old_doc)?);
                }
                sink.push_doc(&row)?;
            }
        }
    }
    sink.finish()
}

/// Merged sorted keyword column handed to the writer plus its live statistics.
pub(super) struct KeywordOutcome {
    /// Smallest and largest live term.
    pub(super) range: Option<(Vec<u8>, Vec<u8>)>,
    /// Live documents holding at least one term.
    pub(super) doc_count: u64,
}

struct DictHead<'a> {
    iter: Option<SortedKeywordDictIter<'a>>,
    term: Vec<u8>,
    ord: u32,
    base: u32,
}

impl DictHead<'_> {
    /// Moves to the next term whose global ordinal is marked in `used`; `false` at the end.
    fn advance(&mut self, used: &[bool]) -> bool {
        let Some(iter) = self.iter.as_mut() else {
            return false;
        };
        while let Some((ord, term)) = iter.next_term() {
            if used[(self.base + ord) as usize] {
                self.ord = ord;
                self.term.clear();
                self.term.extend_from_slice(term);
                return true;
            }
        }
        self.iter = None;
        false
    }
}

fn keyword_overflow() -> QuorixError {
    QuorixError::IllegalArgument {
        reason: "merged keyword dictionaries exceed u32::MAX terms".to_owned(),
    }
}

/// Merges one sorted keyword column of every input and adds it to `writer`.
///
/// When `spill_dir` is provided and `writer.is_spilled()` is true, Pass 1 spills the global
/// ordinals (and per-doc counts for multi-valued columns) to temporary `*.tmp` files and Pass 2
/// streams remapped 4096-doc ordinal blocks straight into the section file.
pub(super) fn merge_keyword_column(
    writer: &mut DocValuesSectionWriter,
    inputs: &ColumnInputs<'_, '_>,
    field_id: FieldId,
    multi: bool,
    spill_dir: Option<(&Path, SegmentUlid)>,
) -> QuorixResult<KeywordOutcome> {
    let mut cols: Vec<Option<SortedKeywordColumnReader<'_>>> =
        Vec::with_capacity(inputs.readers.len());
    for reader in inputs.readers {
        cols.push(match reader {
            Some(r) if r.find_entry(field_id).is_some() => Some(r.sorted_keyword_column(field_id)?),
            _ => None,
        });
    }
    // Global ordinal = base of the input's dictionary + local ordinal.
    let mut bases = Vec::with_capacity(cols.len());
    let mut total_terms = 0u32;
    for col in &cols {
        bases.push(total_terms);
        if let Some(col) = col {
            total_terms = total_terms
                .checked_add(col.term_count())
                .ok_or_else(keyword_overflow)?;
        }
    }

    // Mark the terms that live documents use; terms only deleted documents held are dropped.
    let mut used = vec![false; total_terms as usize];
    let live = writer.doc_count() as usize;
    let mut counts: Vec<u32> = Vec::new();
    let mut ords: Vec<u32> = Vec::new();
    let mut doc_count = 0u64;

    let spilled_paths = if writer.is_spilled()
        && let Some((dir, ulid)) = spill_dir
    {
        let ords_path = temp_section_path(dir, ulid, &format!("dv_ords_{}", field_id.as_u32()));
        let ords_file = File::create(&ords_path).map_err(|err| QuorixError::Io {
            reason: err.to_string(),
            caused_by: None,
        })?;
        let ords_guard = TempFileGuard::new(ords_path);
        let mut ords_out = BufWriter::with_capacity(SECTION_COPY_BUF_BYTES, ords_file);
        let mut cnt_pair = if multi {
            let cnt_path = temp_section_path(dir, ulid, &format!("dv_cnt_{}", field_id.as_u32()));
            let cnt_file = File::create(&cnt_path).map_err(|err| QuorixError::Io {
                reason: err.to_string(),
                caused_by: None,
            })?;
            Some((
                BufWriter::with_capacity(SECTION_COPY_BUF_BYTES, cnt_file),
                TempFileGuard::new(cnt_path),
            ))
        } else {
            None
        };
        let mut write_doc = |row: &[u32]| -> QuorixResult<()> {
            if multi {
                let cnt = row.len() as u32;
                let (cnt_out, _) = cnt_pair.as_mut().expect("counts file open");
                cnt_out
                    .write_all(&cnt.to_le_bytes())
                    .map_err(|err| QuorixError::Io {
                        reason: err.to_string(),
                        caused_by: None,
                    })?;
                for &g in row {
                    used[g as usize] = true;
                    ords_out
                        .write_all(&g.to_le_bytes())
                        .map_err(|err| QuorixError::Io {
                            reason: err.to_string(),
                            caused_by: None,
                        })?;
                }
                if !row.is_empty() {
                    doc_count += 1;
                }
            } else if let Some(&first) = row.first() {
                used[first as usize] = true;
                ords_out
                    .write_all(&first.to_le_bytes())
                    .map_err(|err| QuorixError::Io {
                        reason: err.to_string(),
                        caused_by: None,
                    })?;
                doc_count += 1;
            } else {
                ords_out
                    .write_all(&MISSING_KEYWORD_ORDINAL.to_le_bytes())
                    .map_err(|err| QuorixError::Io {
                        reason: err.to_string(),
                        caused_by: None,
                    })?;
            }
            Ok(())
        };
        match inputs.order {
            DocOrder::Concat => {
                let mut win_pairs: Vec<(u32, u32)> = Vec::new();
                for (seg, (remap, col)) in inputs.remaps.iter().zip(&cols).enumerate() {
                    let Some(col) = col else {
                        for _ in remap.iter().filter(|&&d| d != DELETED_DOC_ID) {
                            write_doc(&[])?;
                        }
                        continue;
                    };
                    let mut row: Vec<u32> = Vec::new();
                    let mut base = 0usize;
                    while base < remap.len() {
                        win_pairs.clear();
                        col.for_each_batch_1024_ordinals(base as u32, &ALL_LIVE, |doc, ord| {
                            win_pairs.push((doc - base as u32, ord));
                        })?;
                        let end = (base + WINDOW_DOCS).min(remap.len());
                        let mut next_pair = 0usize;
                        for (local, &new_doc) in (0u32..).zip(&remap[base..end]) {
                            row.clear();
                            while let Some(&(pair_local, ord)) = win_pairs.get(next_pair) {
                                if pair_local != local {
                                    break;
                                }
                                row.push(bases[seg] + ord);
                                next_pair += 1;
                            }
                            if new_doc != DELETED_DOC_ID {
                                write_doc(&row)?;
                            }
                        }
                        base = end;
                    }
                }
            }
            DocOrder::Explicit(order) => {
                let mut local_ords: Vec<u32> = Vec::new();
                let mut row: Vec<u32> = Vec::new();
                for &(seg, old_doc) in order {
                    row.clear();
                    if let Some(col) = &cols[seg as usize] {
                        col.doc_ordinals(old_doc, &mut local_ords)?;
                        row.extend(local_ords.iter().map(|&ord| bases[seg as usize] + ord));
                    }
                    write_doc(&row)?;
                }
            }
        }
        ords_out.flush().map_err(|err| QuorixError::Io {
            reason: err.to_string(),
            caused_by: None,
        })?;
        drop(ords_out);
        let cnt_guard = if let Some((mut cnt_out, guard)) = cnt_pair {
            cnt_out.flush().map_err(|err| QuorixError::Io {
                reason: err.to_string(),
                caused_by: None,
            })?;
            drop(cnt_out);
            Some(guard)
        } else {
            None
        };
        Some((ords_guard, cnt_guard))
    } else {
        ords.reserve(if multi { 0 } else { live });
        let mut sink = KeywordPass::new(multi, &mut counts, &mut ords, &mut doc_count);
        match inputs.order {
            DocOrder::Concat => {
                let mut win_pairs: Vec<(u32, u32)> = Vec::new();
                for (seg, (remap, col)) in inputs.remaps.iter().zip(&cols).enumerate() {
                    let Some(col) = col else {
                        for _ in remap.iter().filter(|&&d| d != DELETED_DOC_ID) {
                            sink.push_doc(&[]);
                        }
                        continue;
                    };
                    let mut row: Vec<u32> = Vec::new();
                    let mut base = 0usize;
                    while base < remap.len() {
                        win_pairs.clear();
                        col.for_each_batch_1024_ordinals(base as u32, &ALL_LIVE, |doc, ord| {
                            win_pairs.push((doc - base as u32, ord));
                        })?;
                        let end = (base + WINDOW_DOCS).min(remap.len());
                        let mut next_pair = 0usize;
                        for (local, &new_doc) in (0u32..).zip(&remap[base..end]) {
                            row.clear();
                            while let Some(&(pair_local, ord)) = win_pairs.get(next_pair) {
                                if pair_local != local {
                                    break;
                                }
                                row.push(bases[seg] + ord);
                                next_pair += 1;
                            }
                            if new_doc != DELETED_DOC_ID {
                                sink.push_doc(&row);
                            }
                        }
                        base = end;
                    }
                }
            }
            DocOrder::Explicit(order) => {
                let mut local_ords: Vec<u32> = Vec::new();
                let mut row: Vec<u32> = Vec::new();
                for &(seg, old_doc) in order {
                    row.clear();
                    if let Some(col) = &cols[seg as usize] {
                        col.doc_ordinals(old_doc, &mut local_ords)?;
                        row.extend(local_ords.iter().map(|&ord| bases[seg as usize] + ord));
                    }
                    sink.push_doc(&row);
                }
            }
        }
        for &ord in &ords {
            if ord != MISSING_KEYWORD_ORDINAL {
                used[ord as usize] = true;
            }
        }
        None
    };

    // K-way merge of the used terms into one dictionary and a global -> merged ordinal table.
    let mut heads: Vec<DictHead<'_>> = cols
        .iter()
        .zip(&bases)
        .map(|(col, &base)| DictHead {
            iter: col.as_ref().map(|c| c.dict().iter()),
            term: Vec::new(),
            ord: 0,
            base,
        })
        .collect();
    let cmp = |heads: &[DictHead<'_>], a: usize, b: usize| heads[a].term.cmp(&heads[b].term);
    let mut heap = KWayHeap::with_capacity(heads.len());
    for source in 0..heads.len() {
        if heads[source].advance(&used) {
            heap.push(source, &|a, b| cmp(&heads, a, b));
        }
    }
    let mut remap = vec![MISSING_KEYWORD_ORDINAL; total_terms as usize];
    let mut dict = FrontCodedDictBuilder::new();
    let mut merged_lens: Vec<u32> = Vec::new();
    let mut last: Vec<u8> = Vec::new();
    let mut first: Option<Vec<u8>> = None;
    while let Some(source) = heap.top() {
        let head = &heads[source];
        if dict.term_count() == 0 || head.term != last {
            dict.push(&head.term)?;
            merged_lens.push(head.term.len() as u32);
            if first.is_none() {
                first = Some(head.term.clone());
            }
            last.clear();
            last.extend_from_slice(&head.term);
        }
        remap[(head.base + head.ord) as usize] = dict.term_count() - 1;
        if heads[source].advance(&used) {
            heap.top_changed(&|a, b| cmp(&heads, a, b));
        } else {
            heap.pop_top(&|a, b| cmp(&heads, a, b));
        }
    }
    drop(heads);
    let dictionary = dict.finish()?;

    if let Some((ords_guard, cnt_guard)) = spilled_paths {
        if multi {
            let cnt_guard = cnt_guard.expect("counts guard present");
            writer.write_spilled_keyword_multi(
                field_id,
                &dictionary,
                cnt_guard.path(),
                ords_guard.path(),
                &remap,
                &merged_lens,
            )?;
        } else {
            writer.write_spilled_keyword_single(
                field_id,
                &dictionary,
                ords_guard.path(),
                &remap,
                &merged_lens,
            )?;
        }
        drop(merged_lens);
        drop(remap);
        drop(ords_guard);
        return Ok(KeywordOutcome {
            range: first.map(|smallest| (smallest, last)),
            doc_count,
        });
    }

    // Pass 2 (in-memory path): rewrite the ordinals through the remap table.
    let mut raw_bytes = 0u64;
    for ord in &mut ords {
        if *ord != MISSING_KEYWORD_ORDINAL {
            let merged = remap[*ord as usize];
            raw_bytes += u64::from(merged_lens[merged as usize]);
            *ord = merged;
        }
    }
    drop(remap);

    if multi {
        let flat: Vec<u32> = ords;
        writer.add_sorted_keyword_multi_column_from_ordinals(
            field_id,
            &dictionary,
            &counts,
            &flat,
            raw_bytes,
        )?;
    } else {
        writer.add_sorted_keyword_column_from_ordinals(field_id, &dictionary, &ords, raw_bytes)?;
    }

    Ok(KeywordOutcome {
        range: first.map(|smallest| (smallest, last)),
        doc_count,
    })
}

/// Collects the per-document ordinals of a keyword column in new-doc order.
struct KeywordPass<'o> {
    multi: bool,
    counts: &'o mut Vec<u32>,
    ords: &'o mut Vec<u32>,
    doc_count: &'o mut u64,
}

impl<'o> KeywordPass<'o> {
    fn new(
        multi: bool,
        counts: &'o mut Vec<u32>,
        ords: &'o mut Vec<u32>,
        doc_count: &'o mut u64,
    ) -> Self {
        Self {
            multi,
            counts,
            ords,
            doc_count,
        }
    }

    /// Appends one merged document holding the global ordinals in `row`.
    fn push_doc(&mut self, row: &[u32]) {
        if self.multi {
            self.counts.push(row.len() as u32);
            self.ords.extend_from_slice(row);
            if !row.is_empty() {
                *self.doc_count += 1;
            }
        } else if let Some(&first) = row.first() {
            self.ords.push(first);
            *self.doc_count += 1;
        } else {
            self.ords.push(MISSING_KEYWORD_ORDINAL);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::doc_values::ColumnKind;

    const FIELD: u32 = 7;

    fn field() -> FieldId {
        FieldId::new(FIELD)
    }

    /// `remaps[input][old doc]` that keeps every doc except those `drop` rejects, numbering the
    /// survivors consecutively across the inputs.
    fn concat_remaps(sizes: &[usize], drop: impl Fn(usize, usize) -> bool) -> (Vec<Vec<u32>>, u32) {
        let mut next = 0u32;
        let remaps = sizes
            .iter()
            .enumerate()
            .map(|(seg, &len)| {
                (0..len)
                    .map(|doc| {
                        if drop(seg, doc) {
                            DELETED_DOC_ID
                        } else {
                            next += 1;
                            next - 1
                        }
                    })
                    .collect()
            })
            .collect();
        (remaps, next)
    }

    /// Two inputs whose survivors alternate by document index: new ids are handed out in
    /// `(doc index, input)` order, so the numbering is dense but not in input order.
    fn interleaved_remaps(
        sizes: [usize; 2],
        drop: impl Fn(usize, usize) -> bool,
    ) -> (Vec<Vec<u32>>, u32) {
        let mut remaps = vec![
            vec![DELETED_DOC_ID; sizes[0]],
            vec![DELETED_DOC_ID; sizes[1]],
        ];
        let mut next = 0u32;
        for doc in 0..sizes[0].max(sizes[1]) {
            for (seg, remap) in remaps.iter_mut().enumerate() {
                if doc < sizes[seg] && !drop(seg, doc) {
                    remap[doc] = next;
                    next += 1;
                }
            }
        }
        (remaps, next)
    }

    fn i64_section(values: &[Option<i64>]) -> Vec<u8> {
        let mut w = DocValuesSectionWriter::new(values.len() as u32).unwrap();
        w.add_i64_column(field(), values).unwrap();
        w.finish().unwrap().0
    }

    fn open_all(sections: &[Vec<u8>]) -> Vec<Option<DocValuesSectionReader<'_>>> {
        sections
            .iter()
            .map(|bytes| Some(DocValuesSectionReader::open(bytes).unwrap()))
            .collect()
    }

    fn sample(seg: usize, doc: usize) -> Option<i64> {
        match (seg + doc) % 5 {
            0 => None,
            r => Some((doc as i64 * 7 + seg as i64) % 300 - 150 + r as i64),
        }
    }

    fn expected_for(
        remaps: &[Vec<u32>],
        live: u32,
        value: impl Fn(usize, usize) -> Option<i64>,
    ) -> Vec<Option<i64>> {
        let mut expected = vec![None; live as usize];
        for (seg, remap) in remaps.iter().enumerate() {
            for (doc, &new_doc) in remap.iter().enumerate() {
                if new_doc != DELETED_DOC_ID {
                    expected[new_doc as usize] = value(seg, doc);
                }
            }
        }
        expected
    }

    fn check_i64(remaps: &[Vec<u32>], live: u32, sizes: &[usize], want: &str) {
        let sections: Vec<Vec<u8>> = sizes
            .iter()
            .enumerate()
            .map(|(seg, &len)| {
                let values: Vec<Option<i64>> = (0..len).map(|d| sample(seg, d)).collect();
                i64_section(&values)
            })
            .collect();
        let readers = open_all(&sections);
        let order = DocOrder::build(remaps, live).unwrap();
        assert_eq!(
            matches!(order, DocOrder::Concat),
            want == "concat",
            "{want}"
        );
        let inputs = ColumnInputs {
            readers: &readers,
            remaps,
            order: &order,
        };
        let mut merged = DocValuesSectionWriter::new(live).unwrap();
        let out = merge_numeric_column::<i64>(&mut merged, &inputs, field(), false).unwrap();
        let expected = expected_for(remaps, live, sample);
        let present: Vec<i64> = expected.iter().flatten().copied().collect();
        assert_eq!(out.doc_count, present.len() as u64);
        assert_eq!(
            out.range,
            present
                .iter()
                .min()
                .copied()
                .zip(present.iter().max().copied())
        );
        merged
            .add_streamed_column(field(), ColumnKind::NumericI64, false, out.stream)
            .unwrap();

        let mut oracle = DocValuesSectionWriter::new(live).unwrap();
        oracle.add_i64_column(field(), &expected).unwrap();
        assert_eq!(merged.finish().unwrap().0, oracle.finish().unwrap().0);
    }

    #[test]
    fn numeric_merge_matches_the_one_shot_column() {
        let sizes = [5_000usize, 3_000, 100];
        let (remaps, live) = concat_remaps(&sizes, |seg, doc| (seg + doc) % 11 == 3);
        check_i64(&remaps, live, &sizes, "concat");

        let sizes = [1_024usize, 4_096, 1];
        let (remaps, live) = concat_remaps(&sizes, |_, _| false);
        check_i64(&remaps, live, &sizes, "concat");

        let (remaps, live) = interleaved_remaps([2_500, 2_500], |seg, doc| doc % 13 == seg);
        check_i64(&remaps, live, &[2_500, 2_500], "explicit");
    }

    #[test]
    fn multi_valued_merge_reads_single_and_multi_valued_inputs() {
        let multi_rows: Vec<Vec<i64>> = (0..4_200)
            .map(|d| match d % 4 {
                0 => Vec::new(),
                1 => vec![d as i64],
                n => (0..n).map(|k| d as i64 * 10 + k as i64).collect(),
            })
            .collect();
        let single: Vec<Option<i64>> = (0..2_000).map(|d| sample(1, d)).collect();
        let mut first = DocValuesSectionWriter::new(multi_rows.len() as u32).unwrap();
        first.add_multi_i64_column(field(), &multi_rows).unwrap();
        let sections = vec![first.finish().unwrap().0, i64_section(&single)];
        let readers = open_all(&sections);

        let sizes = [multi_rows.len(), single.len()];
        let (remaps, live) = concat_remaps(&sizes, |seg, doc| (seg + doc) % 7 == 2);
        let order = DocOrder::build(&remaps, live).unwrap();
        let inputs = ColumnInputs {
            readers: &readers,
            remaps: &remaps,
            order: &order,
        };
        let mut merged = DocValuesSectionWriter::new(live).unwrap();
        let out = merge_numeric_column::<i64>(&mut merged, &inputs, field(), true).unwrap();
        merged
            .add_streamed_column(field(), ColumnKind::NumericI64, true, out.stream)
            .unwrap();

        let mut expected: Vec<Vec<i64>> = vec![Vec::new(); live as usize];
        for (seg, remap) in remaps.iter().enumerate() {
            for (doc, &new_doc) in remap.iter().enumerate() {
                if new_doc == DELETED_DOC_ID {
                    continue;
                }
                expected[new_doc as usize] = if seg == 0 {
                    multi_rows[doc].clone()
                } else {
                    single[doc].into_iter().collect()
                };
            }
        }
        let mut oracle = DocValuesSectionWriter::new(live).unwrap();
        oracle.add_multi_i64_column(field(), &expected).unwrap();
        assert_eq!(merged.finish().unwrap().0, oracle.finish().unwrap().0);
        assert_eq!(
            out.doc_count,
            expected.iter().filter(|row| !row.is_empty()).count() as u64
        );
    }

    #[test]
    fn f64_merge_keeps_nan_out_of_the_range_but_in_the_column() {
        let values = [Some(1.5), Some(f64::NAN), None, Some(-2.0), Some(9.25)];
        let mut section = DocValuesSectionWriter::new(5).unwrap();
        section.add_f64_column(field(), &values).unwrap();
        let sections = vec![section.finish().unwrap().0];
        let readers = open_all(&sections);
        let remaps = vec![vec![0, 1, 2, DELETED_DOC_ID, 3]];
        let order = DocOrder::build(&remaps, 4).unwrap();
        let inputs = ColumnInputs {
            readers: &readers,
            remaps: &remaps,
            order: &order,
        };
        let mut merged = DocValuesSectionWriter::new(4).unwrap();
        let out = merge_numeric_column::<f64>(&mut merged, &inputs, field(), false).unwrap();
        assert_eq!(out.doc_count, 3);
        assert_eq!(out.range, Some((1.5, 9.25)));
    }

    fn keyword_section(rows: &[Option<&str>]) -> Vec<u8> {
        let mut w = DocValuesSectionWriter::new(rows.len() as u32).unwrap();
        w.add_sorted_keyword_column(field(), rows).unwrap();
        w.finish().unwrap().0
    }

    #[test]
    fn keyword_merge_drops_terms_of_deleted_documents_and_matches_the_one_shot_column() {
        let a: Vec<Option<&str>> = (0..4_500)
            .map(|d| match d % 6 {
                0 => None,
                1 => Some("only-deleted"),
                2 => Some("shared"),
                3 => Some("alpha"),
                4 => Some("zeta"),
                _ => Some("İstanbul"),
            })
            .collect();
        let b: Vec<Option<&str>> = (0..1_500)
            .map(|d| match d % 4 {
                0 => Some("shared"),
                1 => Some("beta"),
                2 => None,
                _ => Some("alpha"),
            })
            .collect();
        let sections = vec![keyword_section(&a), keyword_section(&b)];
        let readers = open_all(&sections);
        // Every document holding "only-deleted" (d % 6 == 1 in `a`) is dropped.
        let sizes = [a.len(), b.len()];
        let drop = |seg: usize, doc: usize| seg == 0 && doc % 6 == 1;

        for interleave in [false, true] {
            let (remaps, live) = if interleave {
                interleaved_remaps(sizes, |seg, doc| seg == 0 && doc % 6 == 1)
            } else {
                concat_remaps(&sizes, drop)
            };
            let order = DocOrder::build(&remaps, live).unwrap();
            assert_eq!(matches!(order, DocOrder::Concat), !interleave);
            let inputs = ColumnInputs {
                readers: &readers,
                remaps: &remaps,
                order: &order,
            };
            let mut merged = DocValuesSectionWriter::new(live).unwrap();
            let out = merge_keyword_column(&mut merged, &inputs, field(), false, None).unwrap();

            let mut expected: Vec<Option<&str>> = vec![None; live as usize];
            for (seg, remap) in remaps.iter().enumerate() {
                for (doc, &new_doc) in remap.iter().enumerate() {
                    if new_doc != DELETED_DOC_ID {
                        expected[new_doc as usize] = if seg == 0 { a[doc] } else { b[doc] };
                    }
                }
            }
            let mut oracle = DocValuesSectionWriter::new(live).unwrap();
            oracle
                .add_sorted_keyword_column(field(), &expected)
                .unwrap();
            assert_eq!(merged.finish().unwrap().0, oracle.finish().unwrap().0);

            let present: Vec<&str> = expected.iter().flatten().copied().collect();
            assert_eq!(out.doc_count, present.len() as u64);
            assert_eq!(
                out.range,
                present
                    .iter()
                    .min()
                    .zip(present.iter().max())
                    .map(|(lo, hi)| (lo.as_bytes().to_vec(), hi.as_bytes().to_vec()))
            );
        }
    }

    #[test]
    fn multi_valued_keyword_merge_matches_the_one_shot_column() {
        let rows_a: Vec<Vec<&str>> = (0..3_000)
            .map(|d| match d % 5 {
                0 => Vec::new(),
                1 => vec!["red"],
                2 => vec!["red", "green", "red"],
                3 => vec!["blue", "ghost"],
                _ => vec!["green"],
            })
            .collect();
        let single_b: Vec<Option<&str>> = (0..1_000)
            .map(|d| if d % 3 == 0 { None } else { Some("blue") })
            .collect();
        let mut wa = DocValuesSectionWriter::new(rows_a.len() as u32).unwrap();
        wa.add_sorted_keyword_multi_column(field(), &rows_a)
            .unwrap();
        let sections = vec![wa.finish().unwrap().0, keyword_section(&single_b)];
        let readers = open_all(&sections);
        // Documents with the "ghost" term are all deleted, so it must leave the dictionary.
        let sizes = [rows_a.len(), single_b.len()];
        let (remaps, live) = concat_remaps(&sizes, |seg, doc| seg == 0 && doc % 5 == 3);
        let order = DocOrder::build(&remaps, live).unwrap();
        let inputs = ColumnInputs {
            readers: &readers,
            remaps: &remaps,
            order: &order,
        };
        let mut merged = DocValuesSectionWriter::new(live).unwrap();
        let out = merge_keyword_column(&mut merged, &inputs, field(), true, None).unwrap();

        let mut expected: Vec<Vec<&str>> = vec![Vec::new(); live as usize];
        for (seg, remap) in remaps.iter().enumerate() {
            for (doc, &new_doc) in remap.iter().enumerate() {
                if new_doc != DELETED_DOC_ID {
                    expected[new_doc as usize] = if seg == 0 {
                        rows_a[doc].clone()
                    } else {
                        single_b[doc].into_iter().collect()
                    };
                }
            }
        }
        let mut oracle = DocValuesSectionWriter::new(live).unwrap();
        oracle
            .add_sorted_keyword_multi_column(field(), &expected)
            .unwrap();
        assert_eq!(merged.finish().unwrap().0, oracle.finish().unwrap().0);
        assert_eq!(
            out.doc_count,
            expected.iter().filter(|row| !row.is_empty()).count() as u64
        );
        assert_eq!(out.range, Some((b"blue".to_vec(), b"red".to_vec())));
    }

    #[test]
    fn doc_order_detects_input_order_and_rejects_inconsistent_remaps() {
        let (remaps, live) = concat_remaps(&[3, 2], |_, doc| doc == 1);
        assert!(matches!(
            DocOrder::build(&remaps, live).unwrap(),
            DocOrder::Concat
        ));

        let swapped = vec![vec![1u32, DELETED_DOC_ID], vec![0u32]];
        match DocOrder::build(&swapped, 2).unwrap() {
            DocOrder::Explicit(order) => assert_eq!(order, vec![(1, 0), (0, 0)]),
            DocOrder::Concat => panic!("swapped remaps are not in input order"),
        }

        assert!(
            DocOrder::build(&[vec![0, 0]], 2).is_err(),
            "duplicate target"
        );
        assert!(
            DocOrder::build(&[vec![5]], 2).is_err(),
            "target out of range"
        );
        assert!(
            DocOrder::build(&[vec![0]], 2).is_err(),
            "uncovered live doc"
        );
    }
}
