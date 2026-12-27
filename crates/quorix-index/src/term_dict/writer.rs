//! Streaming Section 1 (`TERM_DICT_FST`) BlockTree suffix-block and prefix-FST writer
//!.
//!
//! Strictly sorted unique terms are partitioned into 64B-aligned front-coded suffix blocks
//! targeting `25..=48` terms per block. Only one shortest distinguishing floor key per block is
//! inserted into the `fst::Map`, keeping resident FST footprint well below 5% of raw term bytes.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, Write};
use std::path::{Path, PathBuf};

use fst::MapBuilder;
use quorix_common::SegmentUlid;
use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use crate::postings::{TermPostingMeta, encode_varint_u32};
use crate::qseg::{
    FieldBm25Stats, QsegError, QsegWriter, SECTION_COPY_BUF_BYTES, SectionFile, SectionKind,
    SectionPart, TempFileGuard, temp_section_path,
};
use crate::term_dict::format::{
    FieldTermStats, TERM_DICT_BLOCK_ALIGN, TERM_DICT_DIR_ENTRY_LEN, TERM_DICT_HEADER_LEN,
    TERM_DICT_V2_BLOCKS_PER_CHUNK, TERM_DICT_V2_CHUNK_DIR_ENTRY_LEN, TERM_DICT_V2_ZSTD_LEVEL,
    TermDictConfig, TermDictError, TermDictFieldDirEntry, TermDictHeader, TermMeta,
    encode_term_meta,
};

/// Per-field summary returned after completing a field in [`TermDictSectionWriter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldWriteSummary {
    /// Corpus statistics recorded for this field.
    pub stats: FieldTermStats,
    /// Number of 64B-aligned suffix blocks emitted (`0` for empty fields).
    pub block_count: u32,
    /// Byte length of the serialized `fst::Map`.
    pub fst_len: u64,
    /// Byte length of the serialized suffix-block region (including inter-block 64B padding).
    pub blocks_len: u64,
    /// Total uncompressed byte length of all unique terms inserted for this field.
    pub raw_term_bytes: u64,
}

impl FieldWriteSummary {
    /// Returns `fst_len / raw_term_bytes` (or `0.0` when `raw_term_bytes == 0`).
    #[must_use]
    pub fn fst_ratio(&self) -> f64 {
        if self.raw_term_bytes == 0 {
            0.0
        } else {
            self.fst_len as f64 / self.raw_term_bytes as f64
        }
    }
}

/// Summary returned after serializing a complete Section 1 (`TERM_DICT_FST`) payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermDictWriteSummary {
    /// Number of fields recorded in the section directory.
    pub field_count: u32,
    /// Total byte length of the serialized Section 1 payload.
    pub section_len: usize,
    /// Per-field summaries ordered by ascending `field_id`.
    pub fields: Vec<FieldWriteSummary>,
}

impl TermDictWriteSummary {
    /// Returns shard/segment BM25 stats suitable for [`QsegWriter::set_field_stats`].
    #[must_use]
    pub fn field_bm25_stats(&self) -> Vec<FieldBm25Stats> {
        self.fields
            .iter()
            .map(|f| f.stats.to_field_bm25_stats())
            .collect()
    }
}

struct StagedField {
    field_id: u32,
    doc_count: u64,
    term_count: u64,
    sum_doc_freq: u64,
    sum_total_term_freq: u64,
    block_count: u32,
    fst_bytes: Vec<u8>,
    block_offsets: Vec<u64>,
    blocks_buf: Vec<u8>,
    summary: FieldWriteSummary,
}

struct TermDictSpill {
    dir: PathBuf,
    ulid: SegmentUlid,
    fields_out: BufWriter<File>,
    fields_guard: TempFileGuard,
    fields_len: u64,
    out_path: PathBuf,
    copy_buf: Vec<u8>,
}

/// Builder that encodes per-field prefix FSTs and suffix blocks into Section 1 (`TERM_DICT_FST`)
/// `QTD2` (chunked Zstd-3) or legacy `QTD1` binary format.
pub struct TermDictSectionWriter {
    config: TermDictConfig,
    fields: BTreeMap<u32, StagedField>,
    spilled_entries: Vec<(TermDictFieldDirEntry, FieldWriteSummary)>,
    spill: Option<TermDictSpill>,
    use_v1: bool,
}

impl Default for TermDictSectionWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl TermDictSectionWriter {
    /// Creates a new Section 1 writer emitting compact `QTD2` format with `25..=48` block sizing.
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: TermDictConfig::default(),
            fields: BTreeMap::new(),
            spilled_entries: Vec::new(),
            spill: None,
            use_v1: false,
        }
    }

    /// Creates a new Section 1 writer with a validated [`TermDictConfig`].
    pub fn with_config(config: TermDictConfig) -> Result<Self, TermDictError> {
        config.validate()?;
        Ok(Self {
            config,
            fields: BTreeMap::new(),
            spilled_entries: Vec::new(),
            spill: None,
            use_v1: false,
        })
    }

    /// Creates a file-backed Section 1 writer that streams every field FST, block-offset table,
    /// and `QTD2` Zstd chunk directly to `*.tmp` files inside `dir`.
    pub fn with_spill_dir(
        config: TermDictConfig,
        dir: &Path,
        ulid: SegmentUlid,
    ) -> Result<Self, TermDictError> {
        config.validate()?;
        let fields_path = temp_section_path(dir, ulid, "td_fields");
        let file = File::create(&fields_path).map_err(|err| TermDictError::Io {
            reason: err.to_string(),
        })?;
        Ok(Self {
            config,
            fields: BTreeMap::new(),
            spilled_entries: Vec::new(),
            spill: Some(TermDictSpill {
                dir: dir.to_path_buf(),
                ulid,
                fields_out: BufWriter::with_capacity(SECTION_COPY_BUF_BYTES, file),
                fields_guard: TempFileGuard::new(fields_path),
                fields_len: 0,
                out_path: temp_section_path(dir, ulid, "termdict"),
                copy_buf: vec![0u8; SECTION_COPY_BUF_BYTES],
            }),
            use_v1: false,
        })
    }

    /// Configures this writer to emit legacy uncompressed 64B-padded `QTD1` format.
    #[must_use]
    pub const fn with_legacy_v1(mut self) -> Self {
        self.use_v1 = true;
        self
    }

    /// Returns the configured BlockTree block sizing.
    #[must_use]
    pub const fn config(&self) -> TermDictConfig {
        self.config
    }

    /// Begins streaming terms for `field_id` in strictly ascending byte order.
    ///
    /// Rejects duplicate `field_id` entries before returning a field writer.
    pub fn begin_field(
        &mut self,
        field_id: u32,
        doc_count: u64,
    ) -> Result<TermDictFieldWriter<'_>, TermDictError> {
        if self.fields.contains_key(&field_id)
            || self
                .spilled_entries
                .iter()
                .any(|(entry, _)| entry.field_id == field_id)
        {
            return Err(TermDictError::DuplicateField { field_id });
        }
        let pending_cap = self.config.max_block_terms.saturating_mul(2) + 2;
        let (fst_sink, field_spill) = if let Some(spill) = self.spill.as_ref() {
            let fst_path = temp_section_path(&spill.dir, spill.ulid, &format!("td_fst_{field_id}"));
            let off_path = temp_section_path(&spill.dir, spill.ulid, &format!("td_off_{field_id}"));
            let blk_path = temp_section_path(&spill.dir, spill.ulid, &format!("td_blk_{field_id}"));
            let fst_file = File::create(&fst_path).map_err(|err| TermDictError::Io {
                reason: err.to_string(),
            })?;
            let off_file = File::create(&off_path).map_err(|err| TermDictError::Io {
                reason: err.to_string(),
            })?;
            let blk_file = File::create(&blk_path).map_err(|err| TermDictError::Io {
                reason: err.to_string(),
            })?;
            let fst_builder =
                MapBuilder::new(BufWriter::with_capacity(SECTION_COPY_BUF_BYTES, fst_file))
                    .map_err(|err| TermDictError::Io {
                        reason: err.to_string(),
                    })?;
            (
                FstSink::File(fst_builder, TempFileGuard::new(fst_path)),
                Some(FieldSpill {
                    off_out: BufWriter::with_capacity(SECTION_COPY_BUF_BYTES, off_file),
                    off_guard: TempFileGuard::new(off_path),
                    blk_out: BufWriter::with_capacity(SECTION_COPY_BUF_BYTES, blk_file),
                    blk_guard: TempFileGuard::new(blk_path),
                    blk_len: 0,
                    chunk_dir: Vec::new(),
                    raw_blocks_len: 0,
                    compressor: None,
                    comp_buf: Vec::new(),
                }),
            )
        } else {
            (FstSink::Memory(MapBuilder::memory()), None)
        };
        Ok(TermDictFieldWriter {
            section: self,
            field_id,
            doc_count,
            prev_term: None,
            pending: Vec::with_capacity(pending_cap),
            prev_block_last: None,
            fst_sink,
            field_spill,
            block_offsets: Vec::new(),
            blocks_buf: Vec::new(),
            block_count: 0,
            term_count: 0,
            sum_doc_freq: 0,
            sum_total_term_freq: 0,
            raw_term_bytes: 0,
        })
    }

    /// Encodes a complete sorted iterator of `(term, meta)` pairs for `field_id`.
    pub fn write_field<'a, I, B>(
        &mut self,
        field_id: u32,
        doc_count: u64,
        terms: I,
    ) -> Result<FieldWriteSummary, TermDictError>
    where
        I: IntoIterator<Item = (B, TermMeta)>,
        B: AsRef<[u8]> + 'a,
    {
        let mut fw = self.begin_field(field_id, doc_count)?;
        for (term, meta) in terms {
            fw.add_term(term.as_ref(), meta)?;
        }
        fw.finish()
    }

    /// Finalizes the `QTD1` header, sorted directory, field FSTs, offset tables, and 64B-aligned
    /// suffix blocks into a standalone Section 1 byte vector.
    pub fn finish(self) -> Result<(Vec<u8>, TermDictWriteSummary), TermDictError> {
        let field_count =
            u32::try_from(self.fields.len()).map_err(|_| TermDictError::LayoutOverflow {
                reason: "field_count exceeds u32::MAX",
            })?;
        let dir_offset = TERM_DICT_HEADER_LEN as u64;
        let dir_bytes = (field_count as usize)
            .checked_mul(TERM_DICT_DIR_ENTRY_LEN)
            .ok_or(TermDictError::LayoutOverflow {
                reason: "directory byte size overflowed usize",
            })?;
        let mut out = vec![0u8; TERM_DICT_HEADER_LEN + dir_bytes];
        let mut aligned_fields_base = false;
        let mut dir_entries = Vec::with_capacity(self.fields.len());
        let mut field_summaries = Vec::with_capacity(self.fields.len());

        for field in self.fields.into_values() {
            if field.block_count == 0 {
                dir_entries.push(TermDictFieldDirEntry {
                    field_id: field.field_id,
                    block_count: 0,
                    doc_count: field.doc_count,
                    term_count: 0,
                    sum_doc_freq: 0,
                    sum_total_term_freq: 0,
                    fst_offset: 0,
                    fst_len: 0,
                    block_offsets_offset: 0,
                    blocks_offset: 0,
                    blocks_len: 0,
                    field_xxh3_64: xxh3_64(&[]),
                });
                field_summaries.push(field.summary);
                continue;
            }

            if !aligned_fields_base {
                // Match the 64B fields base alignment used by finish_to_section_file so both paths
                // emit identical bytes without knowing field_count before streaming fields.
                pad_to_align(&mut out, TERM_DICT_BLOCK_ALIGN)?;
                aligned_fields_base = true;
            } else {
                pad_to_align(&mut out, 8)?;
            }
            let fst_offset = out.len() as u64;
            let fst_len = field.fst_bytes.len() as u64;
            out.extend_from_slice(&field.fst_bytes);

            pad_to_align(&mut out, 8)?;
            let block_offsets_offset = out.len() as u64;
            for off in &field.block_offsets {
                out.extend_from_slice(&off.to_le_bytes());
            }

            pad_to_align(&mut out, TERM_DICT_BLOCK_ALIGN)?;
            let blocks_offset = out.len() as u64;
            let blocks_payload = if self.use_v1 {
                field.blocks_buf
            } else {
                encode_qtd2_chunks(
                    field.block_count as usize,
                    &field.block_offsets,
                    &field.blocks_buf,
                )?
            };
            let blocks_len = blocks_payload.len() as u64;
            out.extend_from_slice(&blocks_payload);

            let hash_start =
                usize::try_from(fst_offset).map_err(|_| TermDictError::LayoutOverflow {
                    reason: "fst_offset exceeds usize",
                })?;
            let field_xxh3_64 = xxh3_64(&out[hash_start..]);

            dir_entries.push(TermDictFieldDirEntry {
                field_id: field.field_id,
                block_count: field.block_count,
                doc_count: field.doc_count,
                term_count: field.term_count,
                sum_doc_freq: field.sum_doc_freq,
                sum_total_term_freq: field.sum_total_term_freq,
                fst_offset,
                fst_len,
                block_offsets_offset,
                blocks_offset,
                blocks_len,
                field_xxh3_64,
            });
            field_summaries.push(field.summary);
        }

        let header = if self.use_v1 {
            TermDictHeader::new(field_count, dir_offset)
        } else {
            TermDictHeader::new_v2(field_count, dir_offset)
        };
        out[..TERM_DICT_HEADER_LEN].copy_from_slice(&header.to_le_bytes());

        for (idx, entry) in dir_entries.iter().enumerate() {
            let start = TERM_DICT_HEADER_LEN + idx * TERM_DICT_DIR_ENTRY_LEN;
            out[start..start + TERM_DICT_DIR_ENTRY_LEN].copy_from_slice(&entry.to_le_bytes());
        }

        let summary = TermDictWriteSummary {
            field_count,
            section_len: out.len(),
            fields: field_summaries,
        };
        Ok((out, summary))
    }

    /// Finalizes Section 1 into a temporary [`SectionFile`] when created with [`Self::with_spill_dir`].
    pub fn finish_to_section_file(
        mut self,
    ) -> Result<(SectionFile, TermDictWriteSummary), TermDictError> {
        let mut spill = self.spill.take().ok_or(TermDictError::Io {
            reason: "term dict writer is not file-backed".to_owned(),
        })?;
        spill.fields_out.flush().map_err(|err| TermDictError::Io {
            reason: err.to_string(),
        })?;
        drop(spill.fields_out);

        self.spilled_entries
            .sort_by_key(|(entry, _)| entry.field_id);
        let field_count = u32::try_from(self.spilled_entries.len()).map_err(|_| {
            TermDictError::LayoutOverflow {
                reason: "field_count exceeds u32::MAX",
            }
        })?;
        let dir_offset = TERM_DICT_HEADER_LEN as u64;
        let dir_bytes = (field_count as usize)
            .checked_mul(TERM_DICT_DIR_ENTRY_LEN)
            .ok_or(TermDictError::LayoutOverflow {
                reason: "directory byte size overflowed usize",
            })?;
        let header_and_dir_len =
            TERM_DICT_HEADER_LEN
                .checked_add(dir_bytes)
                .ok_or(TermDictError::LayoutOverflow {
                    reason: "header + directory overflowed usize",
                })?;
        // Align start of non-empty spilled field payloads to 64B so relative offsets keep 8B/64B alignment.
        let fields_base = if spill.fields_len == 0 {
            header_and_dir_len as u64
        } else {
            header_and_dir_len
                .checked_next_multiple_of(TERM_DICT_BLOCK_ALIGN)
                .ok_or(TermDictError::LayoutOverflow {
                    reason: "fields base alignment overflowed usize",
                })? as u64
        };
        let pad_len = (fields_base as usize) - header_and_dir_len;

        let out_guard = TempFileGuard::new(spill.out_path);
        let out_file = File::create(out_guard.path()).map_err(|err| TermDictError::Io {
            reason: err.to_string(),
        })?;
        let mut out = BufWriter::with_capacity(SECTION_COPY_BUF_BYTES, out_file);
        let header = if self.use_v1 {
            TermDictHeader::new(field_count, dir_offset)
        } else {
            TermDictHeader::new_v2(field_count, dir_offset)
        };
        out.write_all(&header.to_le_bytes())
            .map_err(|err| TermDictError::Io {
                reason: err.to_string(),
            })?;

        let mut field_summaries = Vec::with_capacity(self.spilled_entries.len());
        for (mut entry, summary) in self.spilled_entries {
            if entry.block_count > 0 {
                entry.fst_offset = entry.fst_offset.checked_add(fields_base).ok_or(
                    TermDictError::LayoutOverflow {
                        reason: "fst_offset overflow",
                    },
                )?;
                entry.block_offsets_offset = entry
                    .block_offsets_offset
                    .checked_add(fields_base)
                    .ok_or(TermDictError::LayoutOverflow {
                        reason: "block_offsets_offset overflow",
                    })?;
                entry.blocks_offset = entry.blocks_offset.checked_add(fields_base).ok_or(
                    TermDictError::LayoutOverflow {
                        reason: "blocks_offset overflow",
                    },
                )?;
            }
            out.write_all(&entry.to_le_bytes())
                .map_err(|err| TermDictError::Io {
                    reason: err.to_string(),
                })?;
            field_summaries.push(summary);
        }
        if pad_len > 0 {
            let zeroes = [0u8; TERM_DICT_BLOCK_ALIGN];
            out.write_all(&zeroes[..pad_len])
                .map_err(|err| TermDictError::Io {
                    reason: err.to_string(),
                })?;
        }
        let mut src = File::open(spill.fields_guard.path()).map_err(|err| TermDictError::Io {
            reason: err.to_string(),
        })?;
        let copied = copy_all(&mut src, &mut out, &mut spill.copy_buf)?;
        if copied != spill.fields_len {
            return Err(TermDictError::Io {
                reason: format!(
                    "term dict fields spill changed size: expected {}, read {copied}",
                    spill.fields_len
                ),
            });
        }
        drop(src);
        drop(spill.fields_guard);
        out.flush().map_err(|err| TermDictError::Io {
            reason: err.to_string(),
        })?;
        let total_len = fields_base.saturating_add(copied);
        let summary = TermDictWriteSummary {
            field_count,
            section_len: total_len as usize,
            fields: field_summaries,
        };
        Ok((SectionFile::new(out_guard, total_len, None), summary))
    }

    /// Finalizes Section 1 as `[header + directory + pad, td_fields.tmp]`, avoiding an extra
    /// copy into `termdict.tmp`.
    pub fn finish_to_section_parts(
        mut self,
    ) -> Result<(Vec<SectionPart>, TermDictWriteSummary), TermDictError> {
        let mut spill = self.spill.take().ok_or(TermDictError::Io {
            reason: "term dict writer is not file-backed".to_owned(),
        })?;
        spill.fields_out.flush().map_err(|err| TermDictError::Io {
            reason: err.to_string(),
        })?;
        drop(spill.fields_out);

        self.spilled_entries
            .sort_by_key(|(entry, _)| entry.field_id);
        let field_count = u32::try_from(self.spilled_entries.len()).map_err(|_| {
            TermDictError::LayoutOverflow {
                reason: "field_count exceeds u32::MAX",
            }
        })?;
        let dir_offset = TERM_DICT_HEADER_LEN as u64;
        let dir_bytes = (field_count as usize)
            .checked_mul(TERM_DICT_DIR_ENTRY_LEN)
            .ok_or(TermDictError::LayoutOverflow {
                reason: "directory byte size overflowed usize",
            })?;
        let header_and_dir_len =
            TERM_DICT_HEADER_LEN
                .checked_add(dir_bytes)
                .ok_or(TermDictError::LayoutOverflow {
                    reason: "header + directory overflowed usize",
                })?;
        let fields_base = if spill.fields_len == 0 {
            header_and_dir_len as u64
        } else {
            header_and_dir_len
                .checked_next_multiple_of(TERM_DICT_BLOCK_ALIGN)
                .ok_or(TermDictError::LayoutOverflow {
                    reason: "fields base alignment overflowed usize",
                })? as u64
        };
        let pad_len = (fields_base as usize) - header_and_dir_len;

        let mut prefix = Vec::with_capacity(fields_base as usize);
        let header = if self.use_v1 {
            TermDictHeader::new(field_count, dir_offset)
        } else {
            TermDictHeader::new_v2(field_count, dir_offset)
        };
        prefix.extend_from_slice(&header.to_le_bytes());

        let mut field_summaries = Vec::with_capacity(self.spilled_entries.len());
        for (mut entry, summary) in self.spilled_entries {
            if entry.block_count > 0 {
                entry.fst_offset = entry.fst_offset.checked_add(fields_base).ok_or(
                    TermDictError::LayoutOverflow {
                        reason: "fst_offset overflow",
                    },
                )?;
                entry.block_offsets_offset = entry
                    .block_offsets_offset
                    .checked_add(fields_base)
                    .ok_or(TermDictError::LayoutOverflow {
                        reason: "block_offsets_offset overflow",
                    })?;
                entry.blocks_offset = entry.blocks_offset.checked_add(fields_base).ok_or(
                    TermDictError::LayoutOverflow {
                        reason: "blocks_offset overflow",
                    },
                )?;
            }
            prefix.extend_from_slice(&entry.to_le_bytes());
            field_summaries.push(summary);
        }
        if pad_len > 0 {
            prefix.resize(prefix.len() + pad_len, 0);
        }

        let total_len = fields_base.saturating_add(spill.fields_len);
        let summary = TermDictWriteSummary {
            field_count,
            section_len: total_len as usize,
            fields: field_summaries,
        };
        let parts = if spill.fields_len == 0 {
            drop(spill.fields_guard);
            vec![SectionPart::Memory(prefix)]
        } else {
            vec![
                SectionPart::Memory(prefix),
                SectionPart::File(SectionFile::new(spill.fields_guard, spill.fields_len, None)),
            ]
        };
        Ok((parts, summary))
    }

    /// Finalizes Section 1 and appends it to `qseg` as [`SectionKind::TermDictFst`].
    pub fn finish_into_qseg(
        self,
        qseg: &mut QsegWriter,
    ) -> Result<TermDictWriteSummary, QsegError> {
        if self.spill.is_some() {
            let (parts, summary) = self
                .finish_to_section_parts()
                .map_err(|err| QsegError::Io {
                    reason: err.to_string(),
                })?;
            qseg.add_section_parts(SectionKind::TermDictFst, parts)?;
            return Ok(summary);
        }
        let (payload, summary) = self.finish().map_err(|err| QsegError::InvalidArgument {
            reason: err.to_string(),
        })?;
        qseg.add_section(SectionKind::TermDictFst, payload)?;
        Ok(summary)
    }
}

enum FstSink {
    Memory(MapBuilder<Vec<u8>>),
    File(MapBuilder<BufWriter<File>>, TempFileGuard),
}

struct FieldSpill {
    off_out: BufWriter<File>,
    off_guard: TempFileGuard,
    blk_out: BufWriter<File>,
    blk_guard: TempFileGuard,
    blk_len: u64,
    chunk_dir: Vec<[u32; 3]>,
    raw_blocks_len: u64,
    compressor: Option<zstd::bulk::Compressor<'static>>,
    comp_buf: Vec<u8>,
}

/// Streaming per-field builder enforcing strictly ascending unique terms and O(1) window buffering.
pub struct TermDictFieldWriter<'a> {
    section: &'a mut TermDictSectionWriter,
    field_id: u32,
    doc_count: u64,
    prev_term: Option<Vec<u8>>,
    pending: Vec<(Vec<u8>, TermMeta)>,
    prev_block_last: Option<Vec<u8>>,
    fst_sink: FstSink,
    field_spill: Option<FieldSpill>,
    block_offsets: Vec<u64>,
    blocks_buf: Vec<u8>,
    block_count: u32,
    term_count: u64,
    sum_doc_freq: u64,
    sum_total_term_freq: u64,
    raw_term_bytes: u64,
}

impl TermDictFieldWriter<'_> {
    /// Replaces the field's document count, for callers that only learn it after the last term
    /// was added.
    pub fn set_doc_count(&mut self, doc_count: u64) {
        self.doc_count = doc_count;
    }

    /// Appends one term and its [`TermMeta`], validating order and metadata before mutating state.
    pub fn add_term(&mut self, term: &[u8], meta: TermMeta) -> Result<(), TermDictError> {
        meta.validate()?;
        if let Some(prev) = self.prev_term.as_deref()
            && term <= prev
        {
            return Err(TermDictError::UnsortedOrDuplicateTerm);
        }

        let next_term_count =
            self.term_count
                .checked_add(1)
                .ok_or(TermDictError::LayoutOverflow {
                    reason: "term_count overflowed u64",
                })?;
        let next_sum_df = self
            .sum_doc_freq
            .checked_add(u64::from(meta.doc_freq))
            .ok_or(TermDictError::LayoutOverflow {
                reason: "sum_doc_freq overflowed u64",
            })?;
        let next_sum_ttf = self
            .sum_total_term_freq
            .checked_add(meta.total_term_freq)
            .ok_or(TermDictError::LayoutOverflow {
                reason: "sum_total_term_freq overflowed u64",
            })?;
        let next_raw_bytes = self.raw_term_bytes.checked_add(term.len() as u64).ok_or(
            TermDictError::LayoutOverflow {
                reason: "raw_term_bytes overflowed u64",
            },
        )?;

        match self.prev_term.as_mut() {
            Some(prev) => {
                prev.clear();
                prev.extend_from_slice(term);
            }
            None => self.prev_term = Some(term.to_vec()),
        }
        self.pending.push((term.to_vec(), meta));
        self.term_count = next_term_count;
        self.sum_doc_freq = next_sum_df;
        self.sum_total_term_freq = next_sum_ttf;
        self.raw_term_bytes = next_raw_bytes;

        let flush_threshold = self.section.config.max_block_terms.saturating_mul(2) + 2;
        if self.pending.len() >= flush_threshold {
            let cut = choose_min_lcp_cut(
                &self.pending,
                self.section.config.min_block_terms,
                self.section.config.max_block_terms,
            );
            self.flush_prefix_block(cut)?;
        }

        Ok(())
    }

    /// Convenience helper adapting a Section 2 [`TermPostingMeta`] into [`TermMeta`].
    pub fn add_posting_term(
        &mut self,
        term: &[u8],
        meta: &TermPostingMeta,
    ) -> Result<(), TermDictError> {
        self.add_term(term, TermMeta::from(meta))
    }

    /// Flushes all buffered terms into 64B-aligned suffix blocks, finalizes the field FST,
    /// and registers the staged field with the parent [`TermDictSectionWriter`].
    pub fn finish(mut self) -> Result<FieldWriteSummary, TermDictError> {
        let min = self.section.config.min_block_terms;
        let max = self.section.config.max_block_terms;

        while !self.pending.is_empty() {
            let rem = self.pending.len();
            let cut = if rem <= max {
                rem
            } else if rem < min.saturating_mul(2) {
                rem.div_ceil(2)
            } else if rem <= max.saturating_mul(2) {
                let lo = min.max(rem - max);
                let hi = max.min(rem - min);
                choose_min_lcp_cut(&self.pending, lo, hi)
            } else {
                let hi = if rem - max < min.saturating_mul(2) {
                    (rem - min.saturating_mul(2)).max(min).min(max)
                } else {
                    max
                };
                choose_min_lcp_cut(&self.pending, min, hi)
            };
            self.flush_prefix_block(cut)?;
        }

        if self.block_count > 0 {
            if let Some(fspill) = self.field_spill.as_mut() {
                if !self.section.use_v1 && !self.blocks_buf.is_empty() {
                    flush_qtd2_chunk(&mut self.blocks_buf, fspill)?;
                }
                fspill
                    .off_out
                    .write_all(&fspill.raw_blocks_len.to_le_bytes())
                    .map_err(|err| TermDictError::Io {
                        reason: err.to_string(),
                    })?;
            } else {
                self.block_offsets.push(self.blocks_buf.len() as u64);
            }
        }

        if let Some(mut fspill) = self.field_spill.take() {
            let (fst_builder, fst_guard) = match self.fst_sink {
                FstSink::File(b, g) => (b, g),
                FstSink::Memory(_) => unreachable!("spilled field uses file FST sink"),
            };
            let stats = FieldTermStats {
                field_id: self.field_id,
                doc_count: self.doc_count,
                term_count: self.term_count,
                sum_doc_freq: self.sum_doc_freq,
                sum_total_term_freq: self.sum_total_term_freq,
            };
            if self.block_count == 0 {
                let summary = FieldWriteSummary {
                    stats,
                    block_count: 0,
                    fst_len: 0,
                    blocks_len: 0,
                    raw_term_bytes: self.raw_term_bytes,
                };
                self.section.spilled_entries.push((
                    TermDictFieldDirEntry {
                        field_id: self.field_id,
                        block_count: 0,
                        doc_count: self.doc_count,
                        term_count: 0,
                        sum_doc_freq: 0,
                        sum_total_term_freq: 0,
                        fst_offset: 0,
                        fst_len: 0,
                        block_offsets_offset: 0,
                        blocks_offset: 0,
                        blocks_len: 0,
                        field_xxh3_64: xxh3_64(&[]),
                    },
                    summary.clone(),
                ));
                return Ok(summary);
            }

            let mut fst_out = fst_builder
                .into_inner()
                .map_err(|_| TermDictError::CorruptFst {
                    reason: "failed to finalize field FST builder",
                })?;
            fst_out.flush().map_err(|err| TermDictError::Io {
                reason: err.to_string(),
            })?;
            let fst_len = fst_out.stream_position().map_err(|err| TermDictError::Io {
                reason: err.to_string(),
            })?;
            drop(fst_out);
            fspill.off_out.flush().map_err(|err| TermDictError::Io {
                reason: err.to_string(),
            })?;
            drop(fspill.off_out);
            fspill.blk_out.flush().map_err(|err| TermDictError::Io {
                reason: err.to_string(),
            })?;
            drop(fspill.blk_out);

            let sec_spill = self.section.spill.as_mut().expect("section spill active");
            let write_pad =
                |spill: &mut TermDictSpill, align: usize| -> Result<(), TermDictError> {
                    let aligned = (spill.fields_len as usize)
                        .checked_next_multiple_of(align)
                        .ok_or(TermDictError::LayoutOverflow {
                            reason: "buffer alignment overflowed usize",
                        })? as u64;
                    let pad = (aligned - spill.fields_len) as usize;
                    if pad > 0 {
                        let zeroes = [0u8; TERM_DICT_BLOCK_ALIGN];
                        spill.fields_out.write_all(&zeroes[..pad]).map_err(|err| {
                            TermDictError::Io {
                                reason: err.to_string(),
                            }
                        })?;
                        spill.fields_len = aligned;
                    }
                    Ok(())
                };

            write_pad(sec_spill, 8)?;
            let fst_offset = sec_spill.fields_len;
            let mut hasher = Xxh3::new();
            let mut fst_src = File::open(fst_guard.path()).map_err(|err| TermDictError::Io {
                reason: err.to_string(),
            })?;
            let copied_fst = copy_all_hashed(
                &mut fst_src,
                &mut sec_spill.fields_out,
                &mut sec_spill.copy_buf,
                &mut hasher,
            )?;
            sec_spill.fields_len = sec_spill.fields_len.saturating_add(copied_fst);
            drop(fst_src);
            drop(fst_guard);

            let off_aligned = (sec_spill.fields_len as usize)
                .checked_next_multiple_of(8)
                .ok_or(TermDictError::LayoutOverflow {
                    reason: "buffer alignment overflowed usize",
                })? as u64;
            let off_pad = (off_aligned - sec_spill.fields_len) as usize;
            if off_pad > 0 {
                let z = [0u8; 8];
                write_hashed(&mut sec_spill.fields_out, &z[..off_pad], &mut hasher)?;
                sec_spill.fields_len = off_aligned;
            }
            let block_offsets_offset = sec_spill.fields_len;
            let mut off_src =
                File::open(fspill.off_guard.path()).map_err(|err| TermDictError::Io {
                    reason: err.to_string(),
                })?;
            let copied_off = copy_all_hashed(
                &mut off_src,
                &mut sec_spill.fields_out,
                &mut sec_spill.copy_buf,
                &mut hasher,
            )?;
            sec_spill.fields_len = sec_spill.fields_len.saturating_add(copied_off);
            drop(off_src);
            drop(fspill.off_guard);

            let blk_aligned = (sec_spill.fields_len as usize)
                .checked_next_multiple_of(TERM_DICT_BLOCK_ALIGN)
                .ok_or(TermDictError::LayoutOverflow {
                    reason: "buffer alignment overflowed usize",
                })? as u64;
            let blk_pad = (blk_aligned - sec_spill.fields_len) as usize;
            if blk_pad > 0 {
                let z = [0u8; TERM_DICT_BLOCK_ALIGN];
                write_hashed(&mut sec_spill.fields_out, &z[..blk_pad], &mut hasher)?;
                sec_spill.fields_len = blk_aligned;
            }
            let blocks_offset = sec_spill.fields_len;
            let blocks_len = if self.section.use_v1 {
                let mut blk_src =
                    File::open(fspill.blk_guard.path()).map_err(|err| TermDictError::Io {
                        reason: err.to_string(),
                    })?;
                let copied = copy_all_hashed(
                    &mut blk_src,
                    &mut sec_spill.fields_out,
                    &mut sec_spill.copy_buf,
                    &mut hasher,
                )?;
                sec_spill.fields_len = sec_spill.fields_len.saturating_add(copied);
                copied
            } else {
                let chunk_count_u32 = u32::try_from(fspill.chunk_dir.len()).map_err(|_| {
                    TermDictError::LayoutOverflow {
                        reason: "QTD2 chunk count exceeds u32::MAX",
                    }
                })?;
                let bpc_u32 = u32::try_from(TERM_DICT_V2_BLOCKS_PER_CHUNK).map_err(|_| {
                    TermDictError::LayoutOverflow {
                        reason: "QTD2 blocks_per_chunk exceeds u32::MAX",
                    }
                })?;
                write_hashed(
                    &mut sec_spill.fields_out,
                    &chunk_count_u32.to_le_bytes(),
                    &mut hasher,
                )?;
                write_hashed(
                    &mut sec_spill.fields_out,
                    &bpc_u32.to_le_bytes(),
                    &mut hasher,
                )?;
                for [off, len, raw_len] in &fspill.chunk_dir {
                    write_hashed(&mut sec_spill.fields_out, &off.to_le_bytes(), &mut hasher)?;
                    write_hashed(&mut sec_spill.fields_out, &len.to_le_bytes(), &mut hasher)?;
                    write_hashed(
                        &mut sec_spill.fields_out,
                        &raw_len.to_le_bytes(),
                        &mut hasher,
                    )?;
                }
                let hdr_len =
                    (8 + fspill.chunk_dir.len() * TERM_DICT_V2_CHUNK_DIR_ENTRY_LEN) as u64;
                let mut blk_src =
                    File::open(fspill.blk_guard.path()).map_err(|err| TermDictError::Io {
                        reason: err.to_string(),
                    })?;
                let copied = copy_all_hashed(
                    &mut blk_src,
                    &mut sec_spill.fields_out,
                    &mut sec_spill.copy_buf,
                    &mut hasher,
                )?;
                sec_spill.fields_len = sec_spill
                    .fields_len
                    .saturating_add(hdr_len)
                    .saturating_add(copied);
                hdr_len.saturating_add(copied)
            };
            drop(fspill.blk_guard);

            let field_xxh3_64 = hasher.digest();
            let summary = FieldWriteSummary {
                stats,
                block_count: self.block_count,
                fst_len,
                blocks_len: fspill.raw_blocks_len,
                raw_term_bytes: self.raw_term_bytes,
            };
            self.section.spilled_entries.push((
                TermDictFieldDirEntry {
                    field_id: self.field_id,
                    block_count: self.block_count,
                    doc_count: self.doc_count,
                    term_count: self.term_count,
                    sum_doc_freq: self.sum_doc_freq,
                    sum_total_term_freq: self.sum_total_term_freq,
                    fst_offset,
                    fst_len,
                    block_offsets_offset,
                    blocks_offset,
                    blocks_len,
                    field_xxh3_64,
                },
                summary.clone(),
            ));
            return Ok(summary);
        }

        let fst_bytes = if self.block_count == 0 {
            Vec::new()
        } else {
            match self.fst_sink {
                FstSink::Memory(b) => b.into_inner().map_err(|_| TermDictError::CorruptFst {
                    reason: "failed to finalize field FST builder",
                })?,
                FstSink::File(..) => unreachable!("memory field uses memory FST sink"),
            }
        };

        let stats = FieldTermStats {
            field_id: self.field_id,
            doc_count: self.doc_count,
            term_count: self.term_count,
            sum_doc_freq: self.sum_doc_freq,
            sum_total_term_freq: self.sum_total_term_freq,
        };
        let summary = FieldWriteSummary {
            stats,
            block_count: self.block_count,
            fst_len: fst_bytes.len() as u64,
            blocks_len: self.blocks_buf.len() as u64,
            raw_term_bytes: self.raw_term_bytes,
        };

        self.section.fields.insert(
            self.field_id,
            StagedField {
                field_id: self.field_id,
                doc_count: self.doc_count,
                term_count: self.term_count,
                sum_doc_freq: self.sum_doc_freq,
                sum_total_term_freq: self.sum_total_term_freq,
                block_count: self.block_count,
                fst_bytes,
                block_offsets: self.block_offsets,
                blocks_buf: self.blocks_buf,
                summary: summary.clone(),
            },
        );
        Ok(summary)
    }

    fn flush_prefix_block(&mut self, count: usize) -> Result<(), TermDictError> {
        debug_assert!(count >= 1 && count <= self.pending.len());
        let next_block_count =
            self.block_count
                .checked_add(1)
                .ok_or(TermDictError::LayoutOverflow {
                    reason: "block_count overflowed u32",
                })?;
        let term_count_u16 = u16::try_from(count).map_err(|_| TermDictError::LayoutOverflow {
            reason: "suffix block term count exceeded u16::MAX",
        })?;

        let block_idx = self.block_count;
        let drained: Vec<(Vec<u8>, TermMeta)> = self.pending.drain(..count).collect();
        let first_term = drained[0].0.as_slice();
        let last_term = drained[drained.len() - 1].0.as_slice();

        let floor_key: &[u8] = if block_idx == 0 {
            b""
        } else {
            let prev_last = self
                .prev_block_last
                .as_deref()
                .expect("block > 0 must have prev_block_last");
            let lcp = lcp_len(prev_last, first_term);
            &first_term[..lcp + 1]
        };

        match &mut self.fst_sink {
            FstSink::Memory(b) => b.insert(floor_key, u64::from(block_idx)),
            FstSink::File(b, _) => b.insert(floor_key, u64::from(block_idx)),
        }
        .map_err(|_| TermDictError::CorruptFst {
            reason: "floor key insertion rejected by FST builder",
        })?;

        if let Some(fspill) = self.field_spill.as_mut() {
            if block_idx > 0 && self.section.use_v1 {
                pad_to_align(&mut self.blocks_buf, TERM_DICT_BLOCK_ALIGN)?;
            }
            let block_off = fspill.raw_blocks_len;
            fspill
                .off_out
                .write_all(&block_off.to_le_bytes())
                .map_err(|err| TermDictError::Io {
                    reason: err.to_string(),
                })?;
            let before = self.blocks_buf.len();
            encode_suffix_block_into(
                term_count_u16,
                first_term,
                last_term,
                &drained,
                &mut self.blocks_buf,
            )?;
            let added = (self.blocks_buf.len() - before) as u64;
            fspill.raw_blocks_len = fspill.raw_blocks_len.saturating_add(added);
            if self.section.use_v1 {
                fspill
                    .blk_out
                    .write_all(&self.blocks_buf)
                    .map_err(|err| TermDictError::Io {
                        reason: err.to_string(),
                    })?;
                fspill.blk_len = fspill.blk_len.saturating_add(self.blocks_buf.len() as u64);
                self.blocks_buf.clear();
            } else if next_block_count.is_multiple_of(TERM_DICT_V2_BLOCKS_PER_CHUNK as u32) {
                flush_qtd2_chunk(&mut self.blocks_buf, fspill)?;
            }
        } else {
            if block_idx > 0 && self.section.use_v1 {
                pad_to_align(&mut self.blocks_buf, TERM_DICT_BLOCK_ALIGN)?;
            }
            self.block_offsets.push(self.blocks_buf.len() as u64);
            encode_suffix_block_into(
                term_count_u16,
                first_term,
                last_term,
                &drained,
                &mut self.blocks_buf,
            )?;
        }

        self.prev_block_last = Some(drained.last().expect("non-empty block").0.clone());
        self.block_count = next_block_count;
        Ok(())
    }
}

fn encode_suffix_block_into(
    term_count_u16: u16,
    first_term: &[u8],
    last_term: &[u8],
    drained: &[(Vec<u8>, TermMeta)],
    out: &mut Vec<u8>,
) -> Result<(), TermDictError> {
    let common_len = lcp_len(first_term, last_term);
    let common_len_u32 = u32::try_from(common_len).map_err(|_| TermDictError::LayoutOverflow {
        reason: "common prefix length exceeds u32::MAX",
    })?;

    out.extend_from_slice(&term_count_u16.to_le_bytes());
    encode_varint_u32(common_len_u32, out);
    out.extend_from_slice(&first_term[..common_len]);

    let mut prev_rem: &[u8] = &[];
    for (idx, (term, meta)) in drained.iter().enumerate() {
        let rem = &term[common_len..];
        let shared = if idx == 0 { 0 } else { lcp_len(prev_rem, rem) };
        let suffix = &rem[shared..];

        let shared_u32 = u32::try_from(shared).map_err(|_| TermDictError::LayoutOverflow {
            reason: "shared prefix length exceeds u32::MAX",
        })?;
        let suffix_u32 =
            u32::try_from(suffix.len()).map_err(|_| TermDictError::LayoutOverflow {
                reason: "suffix length exceeds u32::MAX",
            })?;

        encode_varint_u32(shared_u32, out);
        encode_varint_u32(suffix_u32, out);
        out.extend_from_slice(suffix);
        encode_term_meta(meta, out);
        prev_rem = rem;
    }
    Ok(())
}

fn flush_qtd2_chunk(
    blocks_buf: &mut Vec<u8>,
    fspill: &mut FieldSpill,
) -> Result<(), TermDictError> {
    let raw_len = u32::try_from(blocks_buf.len()).map_err(|_| TermDictError::LayoutOverflow {
        reason: "QTD2 chunk raw length exceeds u32::MAX",
    })?;
    let compressor = match fspill.compressor.as_mut() {
        Some(c) => c,
        None => {
            let c = zstd::bulk::Compressor::new(TERM_DICT_V2_ZSTD_LEVEL).map_err(|_| {
                TermDictError::CorruptBlock {
                    reason: "QTD2 Zstd compressor initialization failed",
                }
            })?;
            fspill.compressor.insert(c)
        }
    };
    fspill.comp_buf.clear();
    fspill
        .comp_buf
        .reserve(zstd::zstd_safe::compress_bound(blocks_buf.len()));
    compressor
        .compress_to_buffer(blocks_buf, &mut fspill.comp_buf)
        .map_err(|_| TermDictError::CorruptBlock {
            reason: "QTD2 Zstd chunk compression failed",
        })?;
    let comp_off = u32::try_from(fspill.blk_len).map_err(|_| TermDictError::LayoutOverflow {
        reason: "QTD2 compressed payload exceeds u32::MAX",
    })?;
    let comp_len =
        u32::try_from(fspill.comp_buf.len()).map_err(|_| TermDictError::LayoutOverflow {
            reason: "QTD2 compressed chunk exceeds u32::MAX",
        })?;
    fspill
        .blk_out
        .write_all(&fspill.comp_buf)
        .map_err(|err| TermDictError::Io {
            reason: err.to_string(),
        })?;
    fspill.blk_len = fspill.blk_len.saturating_add(fspill.comp_buf.len() as u64);
    fspill.chunk_dir.push([comp_off, comp_len, raw_len]);
    blocks_buf.clear();
    Ok(())
}

fn write_hashed(
    out: &mut BufWriter<File>,
    bytes: &[u8],
    hasher: &mut Xxh3,
) -> Result<(), TermDictError> {
    out.write_all(bytes).map_err(|err| TermDictError::Io {
        reason: err.to_string(),
    })?;
    hasher.update(bytes);
    Ok(())
}

fn copy_all(
    src: &mut File,
    dst: &mut BufWriter<File>,
    buf: &mut [u8],
) -> Result<u64, TermDictError> {
    let mut total = 0u64;
    loop {
        let n = src.read(buf).map_err(|err| TermDictError::Io {
            reason: err.to_string(),
        })?;
        if n == 0 {
            break;
        }
        dst.write_all(&buf[..n]).map_err(|err| TermDictError::Io {
            reason: err.to_string(),
        })?;
        total = total.saturating_add(n as u64);
    }
    Ok(total)
}

fn copy_all_hashed(
    src: &mut File,
    dst: &mut BufWriter<File>,
    buf: &mut [u8],
    hasher: &mut Xxh3,
) -> Result<u64, TermDictError> {
    let mut total = 0u64;
    loop {
        let n = src.read(buf).map_err(|err| TermDictError::Io {
            reason: err.to_string(),
        })?;
        if n == 0 {
            break;
        }
        write_hashed(dst, &buf[..n], hasher)?;
        total = total.saturating_add(n as u64);
    }
    Ok(total)
}

/// Chooses cut `k` in `lo..=hi` minimizing `lcp_len(pending[k-1], pending[k])`, tie-breaking
/// toward larger `k` to minimize block count and FST footprint.
fn choose_min_lcp_cut(pending: &[(Vec<u8>, TermMeta)], lo: usize, hi: usize) -> usize {
    debug_assert!(lo >= 1 && lo <= hi && hi < pending.len());
    let mut best_k = lo;
    let mut best_lcp = lcp_len(&pending[lo - 1].0, &pending[lo].0);
    for k in (lo + 1)..=hi {
        let lcp = lcp_len(&pending[k - 1].0, &pending[k].0);
        if lcp <= best_lcp {
            best_lcp = lcp;
            best_k = k;
        }
    }
    best_k
}

/// Returns the longest common byte prefix length of `a` and `b`.
#[inline]
pub(crate) fn lcp_len(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn pad_to_align(buf: &mut Vec<u8>, align: usize) -> Result<(), TermDictError> {
    let aligned =
        buf.len()
            .checked_next_multiple_of(align)
            .ok_or(TermDictError::LayoutOverflow {
                reason: "buffer alignment overflowed usize",
            })?;
    if aligned > buf.len() {
        buf.resize(aligned, 0);
    }
    Ok(())
}

/// Encodes tightly-packed suffix blocks into chunked Zstd-3 payload for `QTD2`.
///
/// Layout:
/// `[chunk_count: u32][blocks_per_chunk: u32]`
/// `[chunk_count × (comp_off: u32, comp_len: u32, raw_len: u32)]`
/// `[Zstd-3 compressed chunks]`
fn encode_qtd2_chunks(
    block_count: usize,
    block_offsets: &[u64],
    blocks_buf: &[u8],
) -> Result<Vec<u8>, TermDictError> {
    let bpc = TERM_DICT_V2_BLOCKS_PER_CHUNK;
    let chunk_count = block_count.div_ceil(bpc);
    let chunk_count_u32 =
        u32::try_from(chunk_count).map_err(|_| TermDictError::LayoutOverflow {
            reason: "QTD2 chunk count exceeds u32::MAX",
        })?;
    let bpc_u32 = u32::try_from(bpc).map_err(|_| TermDictError::LayoutOverflow {
        reason: "QTD2 blocks_per_chunk exceeds u32::MAX",
    })?;

    let mut dir: Vec<[u32; 3]> = Vec::with_capacity(chunk_count);
    let mut comp_data: Vec<u8> = Vec::new();

    let mut compressor = zstd::bulk::Compressor::new(TERM_DICT_V2_ZSTD_LEVEL).map_err(|_| {
        TermDictError::CorruptBlock {
            reason: "QTD2 Zstd compressor initialization failed",
        }
    })?;
    let mut comp_buf: Vec<u8> = Vec::new();
    for c in 0..chunk_count {
        let b_start = c * bpc;
        let b_end = (b_start + bpc).min(block_count);
        let raw_start = block_offsets[b_start] as usize;
        let raw_end = block_offsets[b_end] as usize;
        let slice = &blocks_buf[raw_start..raw_end];
        let raw_len = u32::try_from(slice.len()).map_err(|_| TermDictError::LayoutOverflow {
            reason: "QTD2 chunk raw length exceeds u32::MAX",
        })?;
        comp_buf.clear();
        comp_buf.reserve(zstd::zstd_safe::compress_bound(slice.len()));
        compressor
            .compress_to_buffer(slice, &mut comp_buf)
            .map_err(|_| TermDictError::CorruptBlock {
                reason: "QTD2 Zstd chunk compression failed",
            })?;
        let comp_off =
            u32::try_from(comp_data.len()).map_err(|_| TermDictError::LayoutOverflow {
                reason: "QTD2 compressed payload exceeds u32::MAX",
            })?;
        let comp_len =
            u32::try_from(comp_buf.len()).map_err(|_| TermDictError::LayoutOverflow {
                reason: "QTD2 compressed chunk exceeds u32::MAX",
            })?;
        comp_data.extend_from_slice(&comp_buf);
        dir.push([comp_off, comp_len, raw_len]);
    }

    let header_len = 8 + chunk_count * TERM_DICT_V2_CHUNK_DIR_ENTRY_LEN;
    let mut out = Vec::with_capacity(header_len + comp_data.len());
    out.extend_from_slice(&chunk_count_u32.to_le_bytes());
    out.extend_from_slice(&bpc_u32.to_le_bytes());
    for [off, len, raw_len] in dir {
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&raw_len.to_le_bytes());
    }
    out.extend_from_slice(&comp_data);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::postings::CONTAINER_MODE_POSTINGS;
    use crate::term_dict::format::TERM_FLAG_HAS_FREQS;

    fn dummy_meta(idx: u32) -> TermMeta {
        TermMeta {
            doc_freq: idx + 1,
            total_term_freq: u64::from(idx + 1),
            postings_offset: u64::from(idx) * 64,
            skip_offset: 0,
            postings_len: 0,
            block_count: 1,
            container_mode: CONTAINER_MODE_POSTINGS,
            flags: TERM_FLAG_HAS_FREQS,
            pos_offset: 0,
            pos_len: 0,
            start_offsets_offset: 0,
            start_offsets_len: 0,
            len_offsets_offset: 0,
            len_offsets_len: 0,
        }
    }

    #[test]
    fn block_sizing_invariants_across_counts_0_to_200() {
        #[cfg(not(miri))]
        let counts_to_check = 0..=200usize;
        #[cfg(miri)]
        let counts_to_check = [0, 1, 24, 25, 26, 47, 48, 49, 50, 72, 73, 96, 97, 120];
        for n in counts_to_check {
            let mut writer = TermDictSectionWriter::new().with_legacy_v1();
            let mut fw = writer.begin_field(0, n as u64).expect("begin field");
            for i in 0..n {
                let term = format!("term_{i:05}");
                fw.add_term(term.as_bytes(), dummy_meta(i as u32))
                    .expect("add term");
            }
            let summary = fw.finish().expect("finish field");
            assert_eq!(summary.stats.term_count, n as u64);

            let (bytes, sec_summary) = writer.finish().expect("finish section");
            assert_eq!(sec_summary.field_count, 1);

            if n == 0 {
                assert_eq!(summary.block_count, 0);
                continue;
            }

            let dir_raw: &[u8; TERM_DICT_DIR_ENTRY_LEN] = bytes
                [TERM_DICT_HEADER_LEN..TERM_DICT_HEADER_LEN + TERM_DICT_DIR_ENTRY_LEN]
                .try_into()
                .expect("dir entry");
            let entry = TermDictFieldDirEntry::decode(dir_raw);
            assert!(
                entry
                    .blocks_offset
                    .is_multiple_of(TERM_DICT_BLOCK_ALIGN as u64)
            );

            let offsets_start = entry.block_offsets_offset as usize;
            let blocks = entry.block_count as usize;
            let mut counts = Vec::with_capacity(blocks);
            for b in 0..blocks {
                let off_bytes: [u8; 8] = bytes[offsets_start + b * 8..offsets_start + (b + 1) * 8]
                    .try_into()
                    .expect("offset");
                let rel_off = u64::from_le_bytes(off_bytes);
                assert!(
                    (entry.blocks_offset + rel_off).is_multiple_of(TERM_DICT_BLOCK_ALIGN as u64)
                );
                let blk_pos = (entry.blocks_offset + rel_off) as usize;
                let cnt = u16::from_le_bytes([bytes[blk_pos], bytes[blk_pos + 1]]) as usize;
                assert!((1..=48).contains(&cnt), "n={n}, b={b}, cnt={cnt}");
                counts.push(cnt);
            }
            assert_eq!(counts.iter().sum::<usize>(), n);
            if n >= 25 && n != 49 {
                for &c in &counts {
                    assert!((25..=48).contains(&c), "n={n}, counts={counts:?}");
                }
            }
        }
    }
}
