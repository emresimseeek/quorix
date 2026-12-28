//! `.qseg` v1.2 flush encoding, zero-copy `NORMS` / `STORED_FIELDS` readers, [`DwptFlushSink`],
//! and [`QsegFlushSink`].

use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use quorix_common::{CoarseMap, FieldId, QuorixError, QuorixResult, SegmentUlid, SeqNo};
use quorix_storage::{AlignedBufPool, MmapSlice, StorageIo};

use crate::dwpt::buffer::DwptBuffer;
use crate::id_index::{IdEntry, IdPrimaryIndexWriter};
use crate::qseg::{
    FieldBm25Stats, FieldInfosProto, FieldMinMaxStats, MAX_QSEG_DOC_COUNT, QsegReader, QsegWriter,
    SectionKind, qseg_filename,
};
use crate::stored_fields::shared_dict::train_dictionary;
use crate::stored_fields::{
    DEFAULT_LZ4_DICT_MIN_RAW_BYTES, DictLease, SharedStoredDict, StoredCompressionCodec,
    StoredDictCache, StoredFieldsConfig, StoredFieldsWriter,
};

/// 4-byte magic prefix for Section 8 (`NORMS`) v1.
pub const NORMS_SECTION_MAGIC: [u8; 4] = *b"QNRM";

/// Wire version for Section 8 (`NORMS`).
pub const NORMS_SECTION_VERSION: u16 = 1;

/// Fixed byte length of the Section 8 (`NORMS`) header.
pub const NORMS_HEADER_LEN: usize = 16;

/// Fixed byte length of each field directory entry inside Section 8 (`NORMS`).
pub const NORMS_DIR_ENTRY_LEN: usize = 16;

/// 4-byte magic prefix for Section 7 (`STORED_FIELDS`) v1.
pub const STORED_FIELDS_SECTION_MAGIC: [u8; 4] = *b"QSRC";

/// Wire version for Section 7 (`STORED_FIELDS`).
pub const STORED_FIELDS_SECTION_VERSION: u16 = 1;

/// Fixed byte length of the Section 7 (`STORED_FIELDS`) header.
pub const STORED_FIELDS_HEADER_LEN: usize = 16;

/// 4-byte magic prefix for block-LZ4-compressed Section 7 (`STORED_FIELDS`) v1 (`QSFZ`).
pub const STORED_FIELDS_LZ4_MAGIC: [u8; 4] = *b"QSFZ";

/// 4-byte magic prefix for block-Zstd-compressed Section 7 (`STORED_FIELDS`) v1 (`QSF2`).
pub const STORED_FIELDS_ZSTD_MAGIC: [u8; 4] = *b"QSF2";

/// Wire version for block-LZ4/Zstd-compressed Section 7 (`STORED_FIELDS`).
pub const STORED_FIELDS_LZ4_VERSION: u16 = 1;

/// Default Zstd compression level for `QSF2` stored fields blocks.
pub const STORED_FIELDS_ZSTD_LEVEL: i32 = 1;

/// Fixed byte length of the `QSFZ` header.
pub const STORED_FIELDS_LZ4_HEADER_LEN: usize = 20;

/// Fixed byte length of each `QSFZ` block directory entry (`first_doc`, `offset`, `compressed_len`).
pub const STORED_FIELDS_LZ4_DIR_ENTRY_LEN: usize = 12;

/// Target uncompressed payload bytes per independent LZ4 block inside `QSFZ`.
pub const STORED_FIELDS_LZ4_BLOCK_TARGET_BYTES: usize = 64 * 1024;

/// Target uncompressed payload bytes per independent Zstd block inside `QSF2`.
pub const STORED_FIELDS_ZSTD_BLOCK_TARGET_BYTES: usize = 64 * 1024;

/// 4-byte magic prefix for Zstd-3 wrapped Section 8 (`NORMS`) payload (`QNRZ`).
pub const NORMS_ZSTD_MAGIC: [u8; 4] = *b"QNRZ";

/// Wire version for Zstd-3 wrapped Section 8 (`NORMS`) payload (`QNRZ`).
pub const NORMS_ZSTD_VERSION: u16 = 1;

/// Fixed byte length of the `QNRZ` wrapper header (`magic[4] + ver[2] + flags[2] + raw_len[4] + crc32[4]`).
pub const NORMS_ZSTD_HEADER_LEN: usize = 16;

/// Default Zstd compression level for `QNRZ` norms payloads.
pub const NORMS_ZSTD_LEVEL: i32 = 1;

/// Wraps a raw `QNRM` norms section in `QNRZ` if Zstd-3 saves bytes; otherwise returns `raw`.
pub fn maybe_compress_norms_zstd(raw: Vec<u8>) -> Vec<u8> {
    if raw.len() < 128 {
        return raw;
    }
    let Ok(raw_len_u32) = u32::try_from(raw.len()) else {
        return raw;
    };
    let Ok(comp) = zstd::bulk::compress(&raw, NORMS_ZSTD_LEVEL) else {
        return raw;
    };
    if NORMS_ZSTD_HEADER_LEN + comp.len() >= raw.len() {
        return raw;
    }
    let mut out = Vec::with_capacity(NORMS_ZSTD_HEADER_LEN + comp.len());
    out.extend_from_slice(&NORMS_ZSTD_MAGIC);
    out.extend_from_slice(&NORMS_ZSTD_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&raw_len_u32.to_le_bytes());
    let crc = quorix_storage::crc32c(&out[..12]);
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&comp);
    out
}

/// Transparently decodes `QNRZ` (Zstd-3) or returns borrowed `QNRM` bytes untouched.
pub fn decode_norms_bytes(bytes: &[u8]) -> QuorixResult<std::borrow::Cow<'_, [u8]>> {
    if bytes.get(..4) != Some(&NORMS_ZSTD_MAGIC[..]) {
        return Ok(std::borrow::Cow::Borrowed(bytes));
    }
    if bytes.len() < NORMS_ZSTD_HEADER_LEN {
        return Err(QuorixError::StorageCorruption {
            reason: format!("QNRZ norms wrapper too short ({} bytes)", bytes.len()),
            caused_by: None,
        });
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    let raw_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let stored_crc = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    if version != NORMS_ZSTD_VERSION || flags != 0 {
        return Err(QuorixError::StorageCorruption {
            reason: format!("unsupported QNRZ version={version} flags={flags}"),
            caused_by: None,
        });
    }
    let actual_crc = quorix_storage::crc32c(&bytes[..12]);
    if stored_crc != actual_crc {
        return Err(QuorixError::StorageCorruption {
            reason: format!(
                "QNRZ header CRC mismatch: expected {stored_crc:#010x}, actual {actual_crc:#010x}"
            ),
            caused_by: None,
        });
    }
    let decoded =
        zstd::bulk::decompress(&bytes[NORMS_ZSTD_HEADER_LEN..], raw_len).map_err(|err| {
            QuorixError::StorageCorruption {
                reason: format!("QNRZ Zstd decompression failed: {err}"),
                caused_by: None,
            }
        })?;
    if decoded.len() != raw_len {
        return Err(QuorixError::StorageCorruption {
            reason: format!(
                "QNRZ decompressed length mismatch: expected {raw_len}, got {}",
                decoded.len()
            ),
            caused_by: None,
        });
    }
    Ok(std::borrow::Cow::Owned(decoded))
}

/// Summary returned after flushing a sealed [`DwptBuffer`] into an immutable `.qseg` v1.2 bundle.
#[derive(Debug, Clone, PartialEq)]
pub struct FlushedSegmentInfo {
    /// Immutable segment ULID assigned to the flushed `.qseg` bundle.
    pub segment_ulid: SegmentUlid,
    /// Total number of documents encoded in the segment.
    pub doc_count: u32,
    /// Estimated in-memory DWPT bytes released by this flush.
    pub bytes_flushed: usize,
    /// Exact 4KB-aligned `.qseg` byte length.
    pub qseg_bytes_len: u64,
    /// Encoded `FIELD_INFOS` schema snapshot (including `multi_valued` tracking).
    pub field_infos: FieldInfosProto,
    /// Segment-level BM25 statistics recorded in the `.qseg` footer.
    pub bm25_stats: Vec<FieldBm25Stats>,
    /// Per-field min/max statistics recorded in the `.qseg` footer.
    pub min_max_stats: Vec<FieldMinMaxStats>,
    /// Full-file `XXH3-128` digest over `0..EOF - 16`.
    pub file_xxh3_128: u128,
    /// On-disk path when flushed via [`QsegFlushSink::flush_dwpt_to_storage`], or `None` in memory.
    pub path: Option<PathBuf>,
    /// New document id of each buffered document when the flush reordered them (index sort),
    /// indexed by the id the buffer assigned; `None` when the order is unchanged.
    pub doc_remap: Option<Vec<u32>>,
}

/// Callback receiving one bounded batch of `(id, seq_no, doc_id)` entries and `XXH3-64` hashes.
pub type FlushedBatchCallback<'a> = dyn FnMut(&[(&str, SeqNo, u32)], &[u64]) + 'a;

/// Producer invoking a [`FlushedBatchCallback`] once per bounded flush batch.
pub type FlushedBatchSource<'a> = dyn FnMut(&mut FlushedBatchCallback<'_>) + 'a;

/// Sink turning a sealed [`DwptBuffer`] into an immutable segment artifact.
pub trait DwptFlushSink: Send + Sync {
    /// Persists or encodes `dwpt` into an immutable segment and returns its summary metadata.
    ///
    /// Borrowing `dwpt` leaves the sealed buffer intact so the pool can keep and retry it if the
    /// flush fails.
    fn flush_dwpt(&self, dwpt: &DwptBuffer) -> QuorixResult<FlushedSegmentInfo>;

    /// Called once the documents of the segment `segment_ulid` returned by [`Self::flush_dwpt`]
    /// have their locations attached to the version map. Until then a sink must not hand the
    /// segment to anything that replaces it, because those locations would name a segment that
    /// no longer exists.
    fn segment_attached(&self, _segment_ulid: SegmentUlid) {}

    /// Variant of [`Self::segment_attached`] carrying the segment's attached `(id, seq_no, doc_id)`
    /// entries and their precomputed `XXH3-64` hashes so listeners can update summary filters and
    /// retire matching entries without scanning the whole version map.
    fn segment_attached_with_docs(
        &self,
        segment_ulid: SegmentUlid,
        _docs: &[(String, SeqNo, u32)],
        _hashes: &[u64],
    ) {
        self.segment_attached(segment_ulid);
    }

    /// Variant of [`Self::segment_attached`] streaming live `(id, seq_no, doc_id)` entries and
    /// precomputed `XXH3-64` hashes in bounded batches so listeners never allocate per-segment
    /// temporary vectors outside the budget.
    ///
    /// `single_batch_hashes` is `Some(hashes)` only when the entire segment fits in one batch.
    fn segment_attached_streaming(
        &self,
        segment_ulid: SegmentUlid,
        for_each_batch: &mut FlushedBatchSource<'_>,
        _single_batch_hashes: Option<&[u64]>,
    ) {
        let mut docs = Vec::new();
        let mut hashes = Vec::new();
        for_each_batch(&mut |batch_docs, batch_hashes| {
            docs.extend(
                batch_docs
                    .iter()
                    .map(|&(id, seq_no, doc_id)| (id.to_owned(), seq_no, doc_id)),
            );
            hashes.extend_from_slice(batch_hashes);
        });
        if docs.is_empty() {
            self.segment_attached(segment_ulid);
        } else {
            self.segment_attached_with_docs(segment_ulid, &docs, &hashes);
        }
    }
}

/// Encodes Section 8 (`NORMS`) containing 1-byte Lucene `SmallFloat` length norms sorted by
/// `field_id`.
pub fn encode_norms_section(dwpt: &DwptBuffer) -> QuorixResult<Vec<u8>> {
    let doc_count = dwpt.doc_count();
    let mut norm_fields: Vec<(u32, &[u8])> = dwpt
        .fields()
        .iter()
        .filter(|field| field.to_field_info().norms)
        .map(|field| (field.field_id().as_u32(), field.norms()))
        .collect();
    norm_fields.sort_unstable_by_key(|&(field_id, _)| field_id);

    let field_count =
        u16::try_from(norm_fields.len()).map_err(|_| QuorixError::IllegalArgument {
            reason: "NORMS section field count exceeds u16::MAX".to_owned(),
        })?;
    let dir_bytes = norm_fields
        .len()
        .checked_mul(NORMS_DIR_ENTRY_LEN)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "NORMS section directory overflow".to_owned(),
        })?;
    let payload_bytes = norm_fields
        .len()
        .checked_mul(doc_count as usize)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "NORMS section payload overflow".to_owned(),
        })?;
    let total_len = NORMS_HEADER_LEN
        .checked_add(dir_bytes)
        .and_then(|v| v.checked_add(payload_bytes))
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "NORMS section total byte length overflow".to_owned(),
        })?;

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&NORMS_SECTION_MAGIC);
    out.extend_from_slice(&NORMS_SECTION_VERSION.to_le_bytes());
    out.extend_from_slice(&field_count.to_le_bytes());
    out.extend_from_slice(&doc_count.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    let mut offset = (NORMS_HEADER_LEN + dir_bytes) as u64;
    for &(field_id, _) in &norm_fields {
        out.extend_from_slice(&field_id.to_le_bytes());
        out.extend_from_slice(&doc_count.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offset += u64::from(doc_count);
    }

    for &(_, norms) in &norm_fields {
        let take = norms.len().min(doc_count as usize);
        out.extend_from_slice(&norms[..take]);
        if take < doc_count as usize {
            out.resize(out.len() + (doc_count as usize - take), 0u8);
        }
    }

    debug_assert_eq!(out.len(), total_len);
    Ok(out)
}

/// Zero-copy reader over Section 8 (`NORMS`) encoded by [`encode_norms_section`].
#[derive(Debug, Clone, Copy)]
pub struct NormsSectionReader<'a> {
    field_count: u16,
    doc_count: u32,
    bytes: &'a [u8],
}

impl<'a> NormsSectionReader<'a> {
    /// Opens and validates a `NORMS` section byte slice in O(1) header/directory validation.
    pub fn open(bytes: &'a [u8]) -> QuorixResult<Self> {
        if bytes.len() < NORMS_HEADER_LEN {
            return Err(QuorixError::StorageCorruption {
                reason: format!("NORMS section too short ({} bytes)", bytes.len()),
                caused_by: None,
            });
        }
        if bytes[0..4] != NORMS_SECTION_MAGIC {
            return Err(QuorixError::StorageCorruption {
                reason: "invalid NORMS section magic".to_owned(),
                caused_by: None,
            });
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != NORMS_SECTION_VERSION {
            return Err(QuorixError::StorageCorruption {
                reason: format!("unsupported NORMS section version {version}"),
                caused_by: None,
            });
        }
        let field_count = u16::from_le_bytes([bytes[6], bytes[7]]);
        let doc_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let reserved = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        if reserved != 0 || doc_count > MAX_QSEG_DOC_COUNT {
            return Err(QuorixError::StorageCorruption {
                reason: "invalid NORMS header reserved/doc_count field".to_owned(),
                caused_by: None,
            });
        }

        let dir_end = NORMS_HEADER_LEN
            .checked_add(usize::from(field_count) * NORMS_DIR_ENTRY_LEN)
            .ok_or_else(|| QuorixError::StorageCorruption {
                reason: "NORMS directory length overflow".to_owned(),
                caused_by: None,
            })?;
        if dir_end > bytes.len() {
            return Err(QuorixError::StorageCorruption {
                reason: "NORMS directory extends beyond section bounds".to_owned(),
                caused_by: None,
            });
        }

        let mut prev_field_id: Option<u32> = None;
        for idx in 0..usize::from(field_count) {
            let base = NORMS_HEADER_LEN + idx * NORMS_DIR_ENTRY_LEN;
            let field_id = u32::from_le_bytes([
                bytes[base],
                bytes[base + 1],
                bytes[base + 2],
                bytes[base + 3],
            ]);
            let len = u32::from_le_bytes([
                bytes[base + 4],
                bytes[base + 5],
                bytes[base + 6],
                bytes[base + 7],
            ]);
            let offset = u64::from_le_bytes([
                bytes[base + 8],
                bytes[base + 9],
                bytes[base + 10],
                bytes[base + 11],
                bytes[base + 12],
                bytes[base + 13],
                bytes[base + 14],
                bytes[base + 15],
            ]);
            if prev_field_id.is_some_and(|prev| field_id <= prev) {
                return Err(QuorixError::StorageCorruption {
                    reason: "NORMS directory field IDs must be strictly ascending".to_owned(),
                    caused_by: None,
                });
            }
            prev_field_id = Some(field_id);
            let end = offset.checked_add(u64::from(len)).ok_or_else(|| {
                QuorixError::StorageCorruption {
                    reason: "NORMS payload span overflow".to_owned(),
                    caused_by: None,
                }
            })?;
            if len != doc_count || offset < dir_end as u64 || end > bytes.len() as u64 {
                return Err(QuorixError::StorageCorruption {
                    reason: format!("invalid NORMS span for field_id {field_id}"),
                    caused_by: None,
                });
            }
        }

        Ok(Self {
            field_count,
            doc_count,
            bytes,
        })
    }

    /// Opens Section 8 directly from a [`QsegReader`] without copying.
    pub fn from_qseg(reader: &'a QsegReader) -> QuorixResult<Self> {
        let bytes = reader.section_bytes(SectionKind::Norms).ok_or_else(|| {
            QuorixError::StorageCorruption {
                reason: ".qseg section 'NORMS' is missing".to_owned(),
                caused_by: None,
            }
        })?;
        Self::open(bytes)
    }

    /// Returns the number of norm-enabled fields recorded in this section.
    #[inline]
    #[must_use]
    pub const fn field_count(&self) -> u16 {
        self.field_count
    }

    /// Returns the segment document count matching every norm array length.
    #[inline]
    #[must_use]
    pub const fn doc_count(&self) -> u32 {
        self.doc_count
    }

    /// Looks up the zero-copy 1-byte norm slice for `field_id` via binary search.
    #[must_use]
    pub fn norms_for_field(&self, field_id: FieldId) -> Option<&'a [u8]> {
        let target = field_id.as_u32();
        let mut lo = 0usize;
        let mut hi = usize::from(self.field_count);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let base = NORMS_HEADER_LEN + mid * NORMS_DIR_ENTRY_LEN;
            let cur_id = u32::from_le_bytes([
                self.bytes[base],
                self.bytes[base + 1],
                self.bytes[base + 2],
                self.bytes[base + 3],
            ]);
            match cur_id.cmp(&target) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => {
                    let len = u32::from_le_bytes([
                        self.bytes[base + 4],
                        self.bytes[base + 5],
                        self.bytes[base + 6],
                        self.bytes[base + 7],
                    ]) as usize;
                    let offset = u64::from_le_bytes([
                        self.bytes[base + 8],
                        self.bytes[base + 9],
                        self.bytes[base + 10],
                        self.bytes[base + 11],
                        self.bytes[base + 12],
                        self.bytes[base + 13],
                        self.bytes[base + 14],
                        self.bytes[base + 15],
                    ]) as usize;
                    return self.bytes.get(offset..offset + len);
                }
            }
        }
        None
    }
}

/// Encodes Section 7 (`STORED_FIELDS`) containing `0x01`-tagged raw UTF-8 `_source` records.
pub fn encode_stored_fields_section(dwpt: &DwptBuffer) -> QuorixResult<Vec<u8>> {
    let arena = dwpt.stored_sources();
    let doc_count = arena.doc_count();
    let offsets_bytes = if doc_count == 0 {
        0usize
    } else {
        (doc_count as usize + 1)
            .checked_mul(8)
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: "STORED_FIELDS offset table overflow".to_owned(),
            })?
    };
    let data = arena.data();
    let total_len = STORED_FIELDS_HEADER_LEN
        .checked_add(offsets_bytes)
        .and_then(|v| v.checked_add(data.len()))
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "STORED_FIELDS total byte length overflow".to_owned(),
        })?;

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&STORED_FIELDS_SECTION_MAGIC);
    out.extend_from_slice(&STORED_FIELDS_SECTION_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&doc_count.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    if doc_count > 0 {
        for &offset in arena.offsets() {
            out.extend_from_slice(&offset.to_le_bytes());
        }
    }
    out.extend_from_slice(data);

    debug_assert_eq!(out.len(), total_len);
    Ok(out)
}

/// Encodes Section 7 (`STORED_FIELDS`) in the block-LZ4-compressed `QSFZ` format.
///
/// Each ~64 KiB block stores a local `u32` offset table followed by raw `[codec_tag, ...bytes]`
/// records, compressed independently with `lz4_flex::block::compress_prepend_size` so point
/// lookups decompress only the touched block while achieving high compression ratios on JSON.
pub fn encode_stored_fields_lz4(dwpt: &DwptBuffer) -> QuorixResult<Vec<u8>> {
    encode_stored_fields_compressed(dwpt, false)
}

/// Encodes Section 7 (`STORED_FIELDS`) as a canonical `QSTF` section of `8 KiB` Zstd level 1
/// blocks that share one dictionary per segment, trained on `1 MiB` of samples spread over
/// all records.
///
/// A segment with fewer raw bytes than `DEFAULT_LZ4_DICT_MIN_RAW_BYTES` is too small for a
/// dictionary to pay and is written as plain `16 KiB` LZ4 blocks.
///
/// The arena records (`[tag, bytes]` each) are handed to the writer in runs of at most
/// `4 MiB`, so no copy of the whole arena is made.
pub fn encode_stored_fields_qstf(dwpt: &DwptBuffer) -> QuorixResult<Vec<u8>> {
    encode_stored_fields_qstf_shared(dwpt, None)
}

/// Like [`encode_stored_fields_qstf`], taking the dictionary from `cache` when one is given.
///
/// The first eligible flush trains the shard dictionary and publishes it; concurrent flushes
/// wait for it (a bounded time, then train privately) and later flushes reuse it. A flush
/// that compresses clearly worse than the segment the dictionary was trained on makes the
/// next flush train a replacement. Each section embeds the bytes of the dictionary it uses.
pub fn encode_stored_fields_qstf_shared(
    dwpt: &DwptBuffer,
    cache: Option<&StoredDictCache>,
) -> QuorixResult<Vec<u8>> {
    /// Largest run of arena bytes handed to the writer in one call.
    const RUN_BYTES: u64 = 4 * 1024 * 1024;

    let arena = dwpt.stored_sources();
    let offsets = arena.offsets();
    let data = arena.data();
    let doc_count = arena.doc_count() as usize;
    let config = if data.len() < DEFAULT_LZ4_DICT_MIN_RAW_BYTES {
        StoredFieldsConfig::lz4_dict()
    } else {
        StoredFieldsConfig::zstd_dict_flush()
    };
    let mut writer = StoredFieldsWriter::new(config)?;
    let mut shared: Option<Arc<SharedStoredDict>> = None;
    if let Some(cache) = cache.filter(|_| config.compression == StoredCompressionCodec::ZstdDict) {
        let dict = match cache.acquire() {
            DictLease::Shared(dict) => Some(dict),
            DictLease::Train(ticket) => {
                let trained = train_dictionary(data, &config)
                    .and_then(|bytes| SharedStoredDict::new(bytes, config.zstd_level).ok())
                    .map(Arc::new);
                if let Some(dict) = &trained {
                    ticket.publish(Arc::clone(dict));
                }
                trained
            }
            DictLease::Private => None,
        };
        if let Some(dict) = dict {
            writer.adopt_shared_dictionary(&dict)?;
            shared = Some(dict);
        }
    }
    let mut relative: Vec<u32> = Vec::new();
    let mut doc = 0usize;
    while doc < doc_count {
        let base = offsets[doc];
        relative.clear();
        relative.push(0);
        let mut end = doc;
        while end < doc_count && (end == doc || offsets[end + 1] - base <= RUN_BYTES) {
            let rel = u32::try_from(offsets[end + 1] - base).map_err(|_| {
                QuorixError::IllegalArgument {
                    reason: "stored _source record exceeds 4 GiB".to_owned(),
                }
            })?;
            relative.push(rel);
            end += 1;
        }
        writer.append_encoded_records(&data[base as usize..offsets[end] as usize], &relative)?;
        doc = end;
    }
    let (section, stats) = writer.finish_with_stats()?;
    if let (Some(cache), Some(dict)) = (cache, &shared) {
        cache.report(dict, stats.raw_bytes, stats.compressed_bytes);
    }
    Ok(section)
}

/// Encodes Section 7 (`STORED_FIELDS`) in the block-Zstd-compressed `QSF2` format (level 3).
pub fn encode_stored_fields_zstd(dwpt: &DwptBuffer) -> QuorixResult<Vec<u8>> {
    encode_stored_fields_compressed(dwpt, true)
}

fn encode_stored_fields_compressed(dwpt: &DwptBuffer, use_zstd: bool) -> QuorixResult<Vec<u8>> {
    let arena = dwpt.stored_sources();
    let doc_count = arena.doc_count();
    let raw_offsets = arena.offsets();
    let raw_data = arena.data();

    let mut dir_entries: Vec<(u32, u32, u32)> = Vec::new();
    let mut compressed_data: Vec<u8> = Vec::new();
    let mut block_buf: Vec<u8> = Vec::new();

    if doc_count > 0 {
        let mut block_start_doc = 0u32;
        while block_start_doc < doc_count {
            let mut block_end_doc = block_start_doc;
            let mut block_records_bytes = 0usize;
            while block_end_doc < doc_count {
                let rec_start = raw_offsets[block_end_doc as usize] as usize;
                let rec_end = raw_offsets[block_end_doc as usize + 1] as usize;
                let rec_len = rec_end.saturating_sub(rec_start);
                if block_end_doc > block_start_doc
                    && block_records_bytes.saturating_add(rec_len)
                        > if use_zstd {
                            STORED_FIELDS_ZSTD_BLOCK_TARGET_BYTES
                        } else {
                            STORED_FIELDS_LZ4_BLOCK_TARGET_BYTES
                        }
                {
                    break;
                }
                block_records_bytes = block_records_bytes.saturating_add(rec_len);
                block_end_doc += 1;
            }

            let block_docs = (block_end_doc - block_start_doc) as usize;
            let off_table_len =
                (block_docs + 1)
                    .checked_mul(4)
                    .ok_or_else(|| QuorixError::IllegalArgument {
                        reason: "QSFZ block offset table overflow".to_owned(),
                    })?;
            let block_raw_len =
                off_table_len
                    .checked_add(block_records_bytes)
                    .ok_or_else(|| QuorixError::IllegalArgument {
                        reason: "QSFZ block raw length overflow".to_owned(),
                    })?;
            block_buf.clear();
            block_buf.reserve(block_raw_len);

            let base_raw_off = raw_offsets[block_start_doc as usize] as usize;
            for i in 0..=block_docs {
                let rel = (raw_offsets[block_start_doc as usize + i] as usize)
                    .checked_sub(base_raw_off)
                    .ok_or_else(|| QuorixError::StorageCorruption {
                        reason: "non-monotonic STORED_FIELDS offsets".to_owned(),
                        caused_by: None,
                    })?;
                let rel_u32 = u32::try_from(rel).map_err(|_| QuorixError::IllegalArgument {
                    reason: "QSFZ block exceeds 4 GiB limit".to_owned(),
                })?;
                block_buf.extend_from_slice(&rel_u32.to_le_bytes());
            }
            let end_raw_off = raw_offsets[block_end_doc as usize] as usize;
            block_buf.extend_from_slice(&raw_data[base_raw_off..end_raw_off]);

            let compressed = if use_zstd {
                let raw_len_u32 =
                    u32::try_from(block_buf.len()).map_err(|_| QuorixError::IllegalArgument {
                        reason: "QSF2 block exceeds 4 GiB limit".to_owned(),
                    })?;
                let z =
                    zstd::bulk::compress(&block_buf, STORED_FIELDS_ZSTD_LEVEL).map_err(|err| {
                        QuorixError::Internal {
                            reason: format!("QSF2 Zstd block compression failed: {err}"),
                            caused_by: None,
                        }
                    })?;
                let mut framed = Vec::with_capacity(4 + z.len());
                framed.extend_from_slice(&raw_len_u32.to_le_bytes());
                framed.extend_from_slice(&z);
                framed
            } else {
                lz4_flex::block::compress_prepend_size(&block_buf)
            };
            let comp_off =
                u32::try_from(compressed_data.len()).map_err(|_| QuorixError::IllegalArgument {
                    reason: "QSFZ compressed section exceeds 4 GiB limit".to_owned(),
                })?;
            let comp_len =
                u32::try_from(compressed.len()).map_err(|_| QuorixError::IllegalArgument {
                    reason: "QSFZ compressed block exceeds 4 GiB limit".to_owned(),
                })?;
            compressed_data.extend_from_slice(&compressed);
            dir_entries.push((block_start_doc, comp_off, comp_len));
            block_start_doc = block_end_doc;
        }
    }

    let block_count =
        u32::try_from(dir_entries.len()).map_err(|_| QuorixError::IllegalArgument {
            reason: "QSFZ block count exceeds u32::MAX".to_owned(),
        })?;
    let dir_bytes = dir_entries
        .len()
        .checked_mul(STORED_FIELDS_LZ4_DIR_ENTRY_LEN)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "QSFZ directory overflow".to_owned(),
        })?;
    let total_len = STORED_FIELDS_LZ4_HEADER_LEN
        .checked_add(dir_bytes)
        .and_then(|v| v.checked_add(compressed_data.len()))
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "QSFZ total length overflow".to_owned(),
        })?;

    let magic = if use_zstd {
        &STORED_FIELDS_ZSTD_MAGIC
    } else {
        &STORED_FIELDS_LZ4_MAGIC
    };
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(magic);
    out.extend_from_slice(&STORED_FIELDS_LZ4_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&doc_count.to_le_bytes());
    out.extend_from_slice(&block_count.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for (first_doc, comp_off, comp_len) in dir_entries {
        out.extend_from_slice(&first_doc.to_le_bytes());
        out.extend_from_slice(&comp_off.to_le_bytes());
        out.extend_from_slice(&comp_len.to_le_bytes());
    }
    out.extend_from_slice(&compressed_data);
    debug_assert_eq!(out.len(), total_len);
    Ok(out)
}

/// Zero-copy directory reader over block-compressed Section 7 (`QSFZ` LZ4 or `QSF2` Zstd).
#[derive(Debug, Clone, Copy)]
pub struct QsfzSectionReader<'a> {
    doc_count: u32,
    block_count: u32,
    is_zstd: bool,
    dir: &'a [u8],
    compressed_data: &'a [u8],
}

impl<'a> QsfzSectionReader<'a> {
    /// Opens and validates a `QSFZ` (LZ4) or `QSF2` (Zstd) section byte slice in O(1).
    pub fn open(bytes: &'a [u8]) -> QuorixResult<Self> {
        if bytes.len() < STORED_FIELDS_LZ4_HEADER_LEN {
            return Err(QuorixError::StorageCorruption {
                reason: format!("QSFZ/QSF2 section too short ({} bytes)", bytes.len()),
                caused_by: None,
            });
        }
        let is_zstd = if bytes[0..4] == STORED_FIELDS_LZ4_MAGIC {
            false
        } else if bytes[0..4] == STORED_FIELDS_ZSTD_MAGIC {
            true
        } else {
            return Err(QuorixError::StorageCorruption {
                reason: "invalid QSFZ/QSF2 section magic".to_owned(),
                caused_by: None,
            });
        };
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != STORED_FIELDS_LZ4_VERSION {
            return Err(QuorixError::StorageCorruption {
                reason: format!("unsupported QSFZ section version {version}"),
                caused_by: None,
            });
        }
        let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
        let doc_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let block_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let reserved = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        if flags != 0 || reserved != 0 || doc_count > MAX_QSEG_DOC_COUNT {
            return Err(QuorixError::StorageCorruption {
                reason: "invalid QSFZ header metadata".to_owned(),
                caused_by: None,
            });
        }
        if doc_count == 0 && block_count != 0 {
            return Err(QuorixError::StorageCorruption {
                reason: "empty QSFZ section must have zero blocks".to_owned(),
                caused_by: None,
            });
        }
        if doc_count > 0 && block_count == 0 {
            return Err(QuorixError::StorageCorruption {
                reason: "non-empty QSFZ section must have at least one block".to_owned(),
                caused_by: None,
            });
        }
        let dir_len = (block_count as usize)
            .checked_mul(STORED_FIELDS_LZ4_DIR_ENTRY_LEN)
            .ok_or_else(|| QuorixError::StorageCorruption {
                reason: "QSFZ directory overflow".to_owned(),
                caused_by: None,
            })?;
        let data_start = STORED_FIELDS_LZ4_HEADER_LEN
            .checked_add(dir_len)
            .ok_or_else(|| QuorixError::StorageCorruption {
                reason: "QSFZ data offset overflow".to_owned(),
                caused_by: None,
            })?;
        if data_start > bytes.len() {
            return Err(QuorixError::StorageCorruption {
                reason: "QSFZ directory exceeds section bounds".to_owned(),
                caused_by: None,
            });
        }
        Ok(Self {
            doc_count,
            block_count,
            is_zstd,
            dir: &bytes[STORED_FIELDS_LZ4_HEADER_LEN..data_start],
            compressed_data: &bytes[data_start..],
        })
    }

    /// Opens `QSFZ` Section 7 directly from a [`QsegReader`] without copying.
    pub fn from_qseg(reader: &'a QsegReader) -> QuorixResult<Self> {
        let bytes = reader
            .section_bytes(SectionKind::StoredFields)
            .ok_or_else(|| QuorixError::StorageCorruption {
                reason: ".qseg section 'STORED_FIELDS' is missing".to_owned(),
                caused_by: None,
            })?;
        Self::open(bytes)
    }

    /// Returns the total document count recorded in this section.
    #[inline]
    #[must_use]
    pub const fn doc_count(&self) -> u32 {
        self.doc_count
    }

    /// Returns the number of compressed blocks in this section.
    #[inline]
    #[must_use]
    pub const fn block_count(&self) -> u32 {
        self.block_count
    }

    /// Returns `(first_doc, compressed_offset, compressed_len)` for `block_idx`.
    fn block_entry(&self, block_idx: u32) -> QuorixResult<(u32, u32, u32)> {
        let base = (block_idx as usize) * STORED_FIELDS_LZ4_DIR_ENTRY_LEN;
        let s = self
            .dir
            .get(base..base + STORED_FIELDS_LZ4_DIR_ENTRY_LEN)
            .ok_or_else(|| QuorixError::StorageCorruption {
                reason: "QSFZ block directory index out of bounds".to_owned(),
                caused_by: None,
            })?;
        Ok((
            u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
            u32::from_le_bytes([s[4], s[5], s[6], s[7]]),
            u32::from_le_bytes([s[8], s[9], s[10], s[11]]),
        ))
    }

    /// Finds the block index containing `doc_id` via binary search.
    pub fn find_block_for_doc(&self, doc_id: u32) -> Option<u32> {
        if doc_id >= self.doc_count || self.block_count == 0 {
            return None;
        }
        let mut lo = 0u32;
        let mut hi = self.block_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (first_doc, _, _) = self.block_entry(mid).ok()?;
            if first_doc <= doc_id {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 { None } else { Some(lo - 1) }
    }

    /// Returns `(first_doc, end_doc_exclusive)` of `block_idx` without decompressing it.
    pub fn block_doc_range(&self, block_idx: u32) -> QuorixResult<(u32, u32)> {
        let (first_doc, _, _) = self.block_entry(block_idx)?;
        let end_doc = if block_idx + 1 < self.block_count {
            self.block_entry(block_idx + 1)?.0
        } else {
            self.doc_count
        };
        if end_doc <= first_doc || end_doc > self.doc_count {
            return Err(QuorixError::StorageCorruption {
                reason: "invalid QSFZ block doc range".to_owned(),
                caused_by: None,
            });
        }
        Ok((first_doc, end_doc))
    }

    /// Decompresses `block_idx` and returns `(first_doc, end_doc_exclusive, decompressed_bytes)`.
    pub fn decompress_block(&self, block_idx: u32) -> QuorixResult<(u32, u32, Vec<u8>)> {
        let (first_doc, comp_off, comp_len) = self.block_entry(block_idx)?;
        let end_doc = if block_idx + 1 < self.block_count {
            self.block_entry(block_idx + 1)?.0
        } else {
            self.doc_count
        };
        if end_doc <= first_doc || end_doc > self.doc_count {
            return Err(QuorixError::StorageCorruption {
                reason: "invalid QSFZ block doc range".to_owned(),
                caused_by: None,
            });
        }
        let start = comp_off as usize;
        let end =
            start
                .checked_add(comp_len as usize)
                .ok_or_else(|| QuorixError::StorageCorruption {
                    reason: "QSFZ compressed block offset overflow".to_owned(),
                    caused_by: None,
                })?;
        let compressed =
            self.compressed_data
                .get(start..end)
                .ok_or_else(|| QuorixError::StorageCorruption {
                    reason: "QSFZ compressed block out of bounds".to_owned(),
                    caused_by: None,
                })?;
        let raw = if self.is_zstd {
            if compressed.len() < 4 {
                return Err(QuorixError::StorageCorruption {
                    reason: "QSF2 compressed block missing 4-byte raw length prefix".to_owned(),
                    caused_by: None,
                });
            }
            let expected_len =
                u32::from_le_bytes([compressed[0], compressed[1], compressed[2], compressed[3]])
                    as usize;
            let decoded =
                zstd::bulk::decompress(&compressed[4..], expected_len).map_err(|err| {
                    QuorixError::StorageCorruption {
                        reason: format!("QSF2 Zstd block decompression failed: {err}"),
                        caused_by: None,
                    }
                })?;
            if decoded.len() != expected_len {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "QSF2 Zstd block length mismatch: expected {expected_len}, got {}",
                        decoded.len()
                    ),
                    caused_by: None,
                });
            }
            decoded
        } else {
            lz4_flex::block::decompress_size_prepended(compressed).map_err(|err| {
                QuorixError::StorageCorruption {
                    reason: format!("QSFZ LZ4 block decompression failed: {err}"),
                    caused_by: None,
                }
            })?
        };
        Ok((first_doc, end_doc, raw))
    }

    /// Extracts `(codec_tag, payload)` for `doc_id` from a decompressed block produced by
    /// [`Self::decompress_block`].
    pub fn record_in_block(
        first_doc: u32,
        end_doc: u32,
        block_raw: &[u8],
        doc_id: u32,
    ) -> QuorixResult<Option<(u8, &[u8])>> {
        if doc_id < first_doc || doc_id >= end_doc {
            return Ok(None);
        }
        let block_docs = (end_doc - first_doc) as usize;
        let off_table_len =
            (block_docs + 1)
                .checked_mul(4)
                .ok_or_else(|| QuorixError::StorageCorruption {
                    reason: "QSFZ block offset table overflow".to_owned(),
                    caused_by: None,
                })?;
        if off_table_len > block_raw.len() {
            return Err(QuorixError::StorageCorruption {
                reason: "QSFZ block offset table exceeds decompressed block".to_owned(),
                caused_by: None,
            });
        }
        let local = (doc_id - first_doc) as usize;
        let b0 = local * 4;
        let b1 = (local + 1) * 4;
        let start = u32::from_le_bytes([
            block_raw[b0],
            block_raw[b0 + 1],
            block_raw[b0 + 2],
            block_raw[b0 + 3],
        ]) as usize;
        let end = u32::from_le_bytes([
            block_raw[b1],
            block_raw[b1 + 1],
            block_raw[b1 + 2],
            block_raw[b1 + 3],
        ]) as usize;
        let records = &block_raw[off_table_len..];
        if end < start || end > records.len() {
            return Err(QuorixError::StorageCorruption {
                reason: "QSFZ record bounds out of range".to_owned(),
                caused_by: None,
            });
        }
        Ok(records[start..end].split_first().map(|(&c, b)| (c, b)))
    }

    /// Reads `(codec_tag, payload)` for a single `doc_id` by decompressing only its block.
    pub fn source_record_owned(&self, doc_id: u32) -> QuorixResult<Option<(u8, Vec<u8>)>> {
        let Some(block_idx) = self.find_block_for_doc(doc_id) else {
            return Ok(None);
        };
        let (first_doc, end_doc, raw) = self.decompress_block(block_idx)?;
        Ok(Self::record_in_block(first_doc, end_doc, &raw, doc_id)?
            .map(|(tag, body)| (tag, body.to_vec())))
    }
}

/// Zero-copy reader over Section 7 (`STORED_FIELDS`) encoded by [`encode_stored_fields_section`].
#[derive(Debug, Clone, Copy)]
pub struct StoredFieldsSectionReader<'a> {
    doc_count: u32,
    offsets: &'a [u8],
    payload: &'a [u8],
}

impl<'a> StoredFieldsSectionReader<'a> {
    /// Opens and validates a `STORED_FIELDS` section byte slice in O(1).
    pub fn open(bytes: &'a [u8]) -> QuorixResult<Self> {
        if bytes.len() < STORED_FIELDS_HEADER_LEN {
            return Err(QuorixError::StorageCorruption {
                reason: format!("STORED_FIELDS section too short ({} bytes)", bytes.len()),
                caused_by: None,
            });
        }
        if bytes[0..4] != STORED_FIELDS_SECTION_MAGIC {
            return Err(QuorixError::StorageCorruption {
                reason: "invalid STORED_FIELDS section magic".to_owned(),
                caused_by: None,
            });
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != STORED_FIELDS_SECTION_VERSION {
            return Err(QuorixError::StorageCorruption {
                reason: format!("unsupported STORED_FIELDS section version {version}"),
                caused_by: None,
            });
        }
        let codec_flags = u16::from_le_bytes([bytes[6], bytes[7]]);
        let doc_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let reserved = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        if codec_flags != 0 || reserved != 0 || doc_count > MAX_QSEG_DOC_COUNT {
            return Err(QuorixError::StorageCorruption {
                reason: "invalid STORED_FIELDS header metadata".to_owned(),
                caused_by: None,
            });
        }

        let offsets_len = if doc_count == 0 {
            0usize
        } else {
            (doc_count as usize + 1).checked_mul(8).ok_or_else(|| {
                QuorixError::StorageCorruption {
                    reason: "STORED_FIELDS offset table overflow".to_owned(),
                    caused_by: None,
                }
            })?
        };
        let payload_start = STORED_FIELDS_HEADER_LEN
            .checked_add(offsets_len)
            .ok_or_else(|| QuorixError::StorageCorruption {
                reason: "STORED_FIELDS payload offset overflow".to_owned(),
                caused_by: None,
            })?;
        if payload_start > bytes.len() {
            return Err(QuorixError::StorageCorruption {
                reason: "STORED_FIELDS offset table exceeds section bounds".to_owned(),
                caused_by: None,
            });
        }

        let offsets = &bytes[STORED_FIELDS_HEADER_LEN..payload_start];
        let payload = &bytes[payload_start..];
        let reader = Self {
            doc_count,
            offsets,
            payload,
        };
        if doc_count > 0 {
            let first = reader.read_offset(0)?;
            let last = reader.read_offset(doc_count as usize)?;
            if first != 0 || last != payload.len() as u64 {
                return Err(QuorixError::StorageCorruption {
                    reason: "invalid STORED_FIELDS boundary offsets".to_owned(),
                    caused_by: None,
                });
            }
        } else if !payload.is_empty() {
            return Err(QuorixError::StorageCorruption {
                reason: "empty STORED_FIELDS section must have zero payload bytes".to_owned(),
                caused_by: None,
            });
        }
        Ok(reader)
    }

    /// Opens Section 7 directly from a [`QsegReader`] without copying.
    pub fn from_qseg(reader: &'a QsegReader) -> QuorixResult<Self> {
        let bytes = reader
            .section_bytes(SectionKind::StoredFields)
            .ok_or_else(|| QuorixError::StorageCorruption {
                reason: ".qseg section 'STORED_FIELDS' is missing".to_owned(),
                caused_by: None,
            })?;
        Self::open(bytes)
    }

    /// Returns the number of stored document records.
    #[inline]
    #[must_use]
    pub const fn doc_count(&self) -> u32 {
        self.doc_count
    }

    /// Returns `(codec_tag, payload)` for `doc_id`, if valid and in bounds.
    #[must_use]
    pub fn source_record(&self, doc_id: u32) -> Option<(u8, &'a [u8])> {
        if doc_id >= self.doc_count {
            return None;
        }
        let start = self.read_offset(doc_id as usize).ok()? as usize;
        let end = self.read_offset(doc_id as usize + 1).ok()? as usize;
        if end < start || end > self.payload.len() {
            return None;
        }
        let (&codec, body) = self.payload[start..end].split_first()?;
        Some((codec, body))
    }

    /// Returns the raw `_source` bytes (excluding the leading codec tag) for `doc_id`.
    #[must_use]
    pub fn raw_source(&self, doc_id: u32) -> Option<&'a [u8]> {
        self.source_record(doc_id).map(|(_, body)| body)
    }

    fn read_offset(&self, index: usize) -> QuorixResult<u64> {
        let base = index * 8;
        let slice =
            self.offsets
                .get(base..base + 8)
                .ok_or_else(|| QuorixError::StorageCorruption {
                    reason: "STORED_FIELDS offset out of bounds".to_owned(),
                    caused_by: None,
                })?;
        Ok(u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]))
    }
}

/// Constructs a populated [`QsegWriter`] for `dwpt` containing `FIELD_INFOS`, `STORED_FIELDS`,
/// `NORMS`, `ID_PRIMARY_INDEX` (deduplicated keeping highest `(seq_no, doc_id)` per `_id`), and
/// footer BM25 + min/max statistics.
pub fn build_qseg_writer(
    dwpt: &DwptBuffer,
) -> QuorixResult<(
    QsegWriter,
    FieldInfosProto,
    Vec<FieldBm25Stats>,
    Vec<FieldMinMaxStats>,
)> {
    let field_infos = dwpt.build_field_infos();
    let bm25_stats = dwpt.build_bm25_stats();
    let min_max_stats = dwpt.build_min_max_stats();

    let mut writer = QsegWriter::new(dwpt.segment_ulid(), dwpt.doc_count())?;
    writer.add_field_infos(&field_infos)?;
    writer.add_section(
        SectionKind::StoredFields,
        encode_stored_fields_section(dwpt)?,
    )?;
    writer.add_section(SectionKind::Norms, encode_norms_section(dwpt)?)?;

    // Deduplicate intra-segment upserts in first-seen document order so Section 10 retains the
    // newest (seq_no, doc_id) per `_id` deterministically.
    let primary_ids = dwpt.primary_ids();
    let mut dedup: Vec<(&str, IdEntry)> = Vec::with_capacity(primary_ids.len());
    let mut dedup_slots: CoarseMap<&str, usize> = CoarseMap::with_capacity(primary_ids.len());
    for (id, entry) in primary_ids {
        if let Some(&slot) = dedup_slots.get(id.as_str()) {
            if (entry.seq_no, entry.doc_id) > (dedup[slot].1.seq_no, dedup[slot].1.doc_id) {
                dedup[slot].1 = *entry;
            }
        } else {
            dedup_slots.insert(id.as_str(), dedup.len());
            dedup.push((id.as_str(), *entry));
        }
    }
    let mut id_writer = IdPrimaryIndexWriter::with_capacity(dedup.len());
    for (id, entry) in dedup {
        id_writer.add(id, entry)?;
    }
    id_writer.write_to_qseg(&mut writer)?;

    writer.set_field_stats(bm25_stats.clone());
    writer.set_min_max_stats(min_max_stats.clone());

    Ok((writer, field_infos, bm25_stats, min_max_stats))
}

#[derive(Debug, Default)]
struct FlushedBundleRegistry {
    order: Vec<SegmentUlid>,
    bundles: CoarseMap<SegmentUlid, Arc<[u8]>>,
}

/// Built-in [`DwptFlushSink`] emitting real immutable `.qseg` v1.2 bundles either into an
/// in-memory [`MmapSlice`] registry (Miri-safe) or onto disk via [`StorageIo`].
#[derive(Debug, Default)]
pub struct QsegFlushSink {
    registry: RwLock<FlushedBundleRegistry>,
}

impl QsegFlushSink {
    /// Creates an in-memory `.qseg` flush sink retaining serialized bundles as [`MmapSlice`]s.
    #[must_use]
    pub fn in_memory() -> Self {
        Self::default()
    }

    /// Returns the number of `.qseg` bundles flushed into this sink's in-memory registry.
    #[must_use]
    pub fn flushed_count(&self) -> usize {
        self.registry
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .order
            .len()
    }

    /// Returns all flushed segment ULIDs in flush order.
    #[must_use]
    pub fn flushed_ulids(&self) -> Vec<SegmentUlid> {
        self.registry
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .order
            .clone()
    }

    /// Returns a dual-backed [`MmapSlice`] view over the flushed bundle for `segment_ulid`.
    #[must_use]
    pub fn flushed_slice(&self, segment_ulid: SegmentUlid) -> Option<MmapSlice> {
        let guard = self
            .registry
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard
            .bundles
            .get(&segment_ulid)
            .map(|bytes| MmapSlice::from_memory(Arc::clone(bytes)))
    }

    /// Opens a zero-copy [`QsegReader`] over a previously flushed in-memory bundle.
    pub fn open_reader(&self, segment_ulid: SegmentUlid) -> QuorixResult<Option<QsegReader>> {
        let Some(slice) = self.flushed_slice(segment_ulid) else {
            return Ok(None);
        };
        QsegReader::open_slice(slice).map(Some).map_err(Into::into)
    }

    /// Streams `dwpt` as a 4KB-aligned immutable `.qseg` file into `dir` through [`StorageIo`]
    /// using pooled [`AlignedBuf`](quorix_storage::AlignedBuf) chunks and `fsync()`.
    pub async fn flush_dwpt_to_storage<S: StorageIo>(
        &self,
        dwpt: &DwptBuffer,
        io: &S,
        buf_pool: &Arc<AlignedBufPool>,
        dir: &Path,
    ) -> QuorixResult<FlushedSegmentInfo> {
        let bytes_flushed = dwpt.estimated_bytes();
        let segment_ulid = dwpt.segment_ulid();
        let name = qseg_filename(segment_ulid);
        let path = dir.join(&name);
        let tmp_path = dir.join(format!("{name}.tmp"));
        let (writer, field_infos, bm25_stats, min_max_stats) = build_qseg_writer(dwpt)?;
        let summary = match writer.write_to_storage(io, buf_pool, &tmp_path).await {
            Ok(summary) => summary,
            Err(err) => {
                let _ = io.remove_file(&tmp_path).await;
                return Err(err.into());
            }
        };
        if let Err(err) = io.atomic_rename(&tmp_path, &path).await {
            let _ = io.remove_file(&tmp_path).await;
            return Err(err);
        }
        io.fsync_dir(dir).await?;
        quorix_common::memory_trim::collect_now();
        Ok(FlushedSegmentInfo {
            segment_ulid: summary.segment_ulid,
            doc_count: summary.doc_count,
            bytes_flushed,
            qseg_bytes_len: summary.file_len,
            field_infos,
            bm25_stats,
            min_max_stats,
            file_xxh3_128: summary.file_xxh3_128,
            path: Some(path),
            doc_remap: None,
        })
    }
}

impl DwptFlushSink for QsegFlushSink {
    fn flush_dwpt(&self, dwpt: &DwptBuffer) -> QuorixResult<FlushedSegmentInfo> {
        let bytes_flushed = dwpt.estimated_bytes();
        let (writer, field_infos, bm25_stats, min_max_stats) = build_qseg_writer(dwpt)?;
        let (bytes, summary) = writer.into_bytes()?;
        let shared: Arc<[u8]> = Arc::from(bytes);
        {
            let mut guard = self
                .registry
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.order.push(summary.segment_ulid);
            guard.bundles.insert(summary.segment_ulid, shared);
        }
        Ok(FlushedSegmentInfo {
            segment_ulid: summary.segment_ulid,
            doc_count: summary.doc_count,
            bytes_flushed,
            qseg_bytes_len: summary.file_len,
            field_infos,
            bm25_stats,
            min_max_stats,
            file_xxh3_128: summary.file_xxh3_128,
            path: None,
            doc_remap: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dwpt::buffer::{DwptDocument, DwptFieldValue};
    use crate::dwpt::norms::byte4_to_int;
    use crate::dwpt::version_map::{ConcurrencyCheck, DocOpType};
    use crate::id_index::{DocumentId, IdPrimaryIndexReader};
    use quorix_common::{PrimaryTerm, SeqNo};
    use quorix_storage::SOURCE_CODEC_RAW_UTF8;

    #[test]
    fn qseg_flush_sink_round_trips_sections_and_deduplicates_ids() {
        let ulid = SegmentUlid::from_bytes([0x77; 16]);
        let mut dwpt = DwptBuffer::new(ulid);

        let f1 = [
            (
                FieldId::new(0),
                "message",
                DwptFieldValue::Text("alpha beta"),
            ),
            (FieldId::new(1), "code", DwptFieldValue::Long(200)),
        ];
        let f2 = [
            (
                FieldId::new(0),
                "message",
                DwptFieldValue::Text("alpha beta gamma delta"),
            ),
            (FieldId::new(1), "code", DwptFieldValue::Long(503)),
        ];

        dwpt.index_document(
            &DwptDocument {
                id: DocumentId::user_provided("same-id").expect("id"),
                op_type: DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::INITIAL,
                fields: &f1,
                raw_source: br#"{"v":1}"#,
            },
            SeqNo::new(1).expect("seq 1"),
            1,
        )
        .expect("doc 0");
        dwpt.index_document(
            &DwptDocument {
                id: DocumentId::user_provided("same-id").expect("id"),
                op_type: DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::INITIAL,
                fields: &f2,
                raw_source: br#"{"v":2}"#,
            },
            SeqNo::new(2).expect("seq 2"),
            2,
        )
        .expect("doc 1");

        let sink = QsegFlushSink::in_memory();
        let info = sink.flush_dwpt(&dwpt).expect("flush");
        assert_eq!(info.doc_count, 2);
        assert_eq!(sink.flushed_count(), 1);
        assert!(info.path.is_none());

        let reader = sink
            .open_reader(ulid)
            .expect("open reader")
            .expect("bundle exists");
        assert_eq!(
            reader.verify_full_file_xxh3_128().expect("hash"),
            info.file_xxh3_128
        );

        let field_infos = reader
            .read_field_infos()
            .expect("read infos")
            .expect("infos present");
        assert_eq!(field_infos.fields.len(), 2);

        let id_reader = IdPrimaryIndexReader::from_qseg(&reader).expect("id reader");
        assert_eq!(id_reader.entry_count(), 1);
        let latest = id_reader.lookup("same-id").expect("lookup");
        assert_eq!(latest.doc_id, 1);
        assert_eq!(latest.seq_no.as_i64(), 2);
        assert_eq!(latest.version, 2);

        let norms = NormsSectionReader::from_qseg(&reader).expect("norms reader");
        let msg_norms = norms.norms_for_field(FieldId::new(0)).expect("msg norms");
        assert_eq!(msg_norms.len(), 2);
        assert_eq!(byte4_to_int(msg_norms[0]), 2);
        assert_eq!(byte4_to_int(msg_norms[1]), 4);

        let stored = StoredFieldsSectionReader::from_qseg(&reader).expect("stored reader");
        assert_eq!(
            stored.source_record(0),
            Some((SOURCE_CODEC_RAW_UTF8, br#"{"v":1}"#.as_slice()))
        );
        assert_eq!(
            stored.source_record(1),
            Some((SOURCE_CODEC_RAW_UTF8, br#"{"v":2}"#.as_slice()))
        );

        assert_eq!(reader.footer().field_stats.len(), 1);
        assert_eq!(reader.footer().field_stats[0].sum_total_term_freq, 6);
        assert_eq!(reader.footer().min_max_stats.len(), 2);
        assert_eq!(reader.footer().min_max_stats[1].min_i64, Some(200));
        assert_eq!(reader.footer().min_max_stats[1].max_i64, Some(503));
    }

    #[test]
    fn qsfz_lz4_compresses_1000_product_docs_over_3x_and_roundtrips() {
        let mut dwpt = DwptBuffer::new(SegmentUlid::from_bytes([7u8; 16]));
        let mut expected_sources: Vec<String> = Vec::with_capacity(1000);
        for i in 0..1000u32 {
            let category = match i % 5 {
                0 => "electronics",
                1 => "home-kitchen",
                2 => "sports-outdoors",
                3 => "books-media",
                _ => "fashion-apparel",
            };
            let source = format!(
                r#"{{"id":{i},"sku":"SKU-{i:06}","title":"Premium Wireless Bluetooth Product Item {i}","description":"High quality durable product designed for everyday use with warranty and fast shipping support across all regions","category":"{category}","brand":"QuorixBrand","currency":"USD","price":{:.2},"stock":{},"rating":{:.1},"active":true}}"#,
                19.99 + f64::from(i % 200),
                10 + (i % 500),
                3.0 + f64::from(i % 20) * 0.1,
            );
            let id = format!("{i}");
            let doc = DwptDocument {
                id: DocumentId::user_provided(&id).expect("valid id"),
                op_type: DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::INITIAL,
                fields: &[],
                raw_source: source.as_bytes(),
            };
            dwpt.index_document(&doc, SeqNo::new(u64::from(i)).expect("seq"), 1)
                .expect("index doc");
            expected_sources.push(source);
        }

        let raw_qsrc = encode_stored_fields_section(&dwpt).expect("encode qsrc");
        let lz4_qsfz = encode_stored_fields_lz4(&dwpt).expect("encode qsfz");
        let ratio = raw_qsrc.len() as f64 / lz4_qsfz.len() as f64;
        assert!(
            ratio >= 3.0,
            "expected >= 3.0x compression ratio, got {ratio:.2}x (raw={} lz4={})",
            raw_qsrc.len(),
            lz4_qsfz.len()
        );

        let reader = QsfzSectionReader::open(&lz4_qsfz).expect("open qsfz");
        assert_eq!(reader.doc_count(), 1000);
        assert!(reader.block_count() >= 2);
        for (doc_id, expected) in expected_sources.iter().enumerate() {
            let (tag, body) = reader
                .source_record_owned(doc_id as u32)
                .expect("read record")
                .expect("record present");
            assert_eq!(tag, SOURCE_CODEC_RAW_UTF8);
            assert_eq!(body, expected.as_bytes());
        }
    }

    fn product_dwpt(seed: u8, docs: u32) -> DwptBuffer {
        let mut dwpt = DwptBuffer::new(SegmentUlid::from_bytes([seed; 16]));
        for i in 0..docs {
            let source = format!(
                r#"{{"id":{i},"sku":"SKU-{i:06}","title":"Premium Wireless Bluetooth Product Item {i}","description":"High quality durable product designed for everyday use with warranty and fast shipping support across all regions {}","brand":"QuorixBrand","stock":{}}}"#,
                i.wrapping_mul(2_654_435_761) % 100_003,
                10 + (i % 500),
            );
            let id = format!("{seed}-{i}");
            let doc = DwptDocument {
                id: DocumentId::user_provided(&id).expect("valid id"),
                op_type: DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::INITIAL,
                fields: &[],
                raw_source: source.as_bytes(),
            };
            dwpt.index_document(&doc, SeqNo::new(u64::from(i)).expect("seq"), 1)
                .expect("index doc");
        }
        dwpt
    }

    #[test]
    fn qstf_flushes_with_a_cache_share_one_dictionary() {
        use crate::stored_fields::{StoredDictCache, section_zstd_dictionary};

        let cache = StoredDictCache::new();
        let first = encode_stored_fields_qstf_shared(&product_dwpt(1, 2_500), Some(&cache))
            .expect("first flush");
        let second = encode_stored_fields_qstf_shared(&product_dwpt(2, 2_500), Some(&cache))
            .expect("second flush");
        let first_dict = section_zstd_dictionary(&first).expect("first dictionary");
        let second_dict = section_zstd_dictionary(&second).expect("second dictionary");
        assert_eq!(first_dict, second_dict);
        let shared = cache.current().expect("cached dictionary");
        assert_eq!(&shared.bytes()[..], first_dict);
        assert!(shared.reference_ratio().is_some());

        let uncached = encode_stored_fields_qstf(&product_dwpt(3, 2_500)).expect("uncached");
        assert_ne!(section_zstd_dictionary(&uncached), Some(first_dict));
    }

    #[test]
    fn qstf_flush_below_the_dictionary_minimum_leaves_the_cache_empty() {
        use crate::stored_fields::StoredDictCache;

        let cache = StoredDictCache::new();
        let section = encode_stored_fields_qstf_shared(&product_dwpt(4, 20), Some(&cache))
            .expect("small flush");
        assert!(crate::stored_fields::section_zstd_dictionary(&section).is_none());
        assert!(cache.current().is_none());
    }

    #[test]
    fn restart_seeds_the_cache_from_an_existing_section() {
        use crate::stored_fields::{StoredDictCache, section_zstd_dictionary};

        let section = encode_stored_fields_qstf(&product_dwpt(5, 2_500)).expect("section");
        let cache = StoredDictCache::new();
        cache.seed_from_section(&section);
        let seeded = cache.current().expect("seeded");
        assert_eq!(
            &seeded.bytes()[..],
            section_zstd_dictionary(&section).expect("dict")
        );
        let next =
            encode_stored_fields_qstf_shared(&product_dwpt(6, 2_500), Some(&cache)).expect("flush");
        assert_eq!(
            section_zstd_dictionary(&next),
            section_zstd_dictionary(&section)
        );
    }
}
