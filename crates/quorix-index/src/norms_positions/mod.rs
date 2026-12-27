//! `.qseg` Section 8 (`NORMS`) and Section 3 (`POSITIONS_OFFSETS`) codecs.
//!
//! Reuses Lucene 10 `SmallFloat` primitives directly from [`crate::dwpt::norms`] and
//! `SIMD-BP128` + varint codecs directly from [`crate::postings`].

pub mod norms;
pub mod positions;

pub use norms::{
    NORMS_ALIGN_BYTES, NORMS_FIELD_ENTRY_LEN, NORMS_V1_HEADER_LEN, NORMS_V1_MAGIC,
    NORMS_V1_VERSION, NormsError, NormsFieldEntry, NormsFileWriter, NormsHeader, NormsReader,
    NormsWriter, compute_effective_length, compute_effective_length_from_stream,
    encode_doc_length_norm,
};
pub use positions::{
    IndexOptions, POSITIONS_HEADER_LEN, POSITIONS_SECTION_MAGIC, POSITIONS_SECTION_VERSION,
    POSITIONS_ZSTD_HEADER_LEN, POSITIONS_ZSTD_LEVEL, POSITIONS_ZSTD_MAGIC, POSITIONS_ZSTD_VERSION,
    PositionOccurrence, PositionsError, PositionsHeader, PositionsReader, PositionsSectionReader,
    PositionsSectionWriter, TermPositionsMeta, decode_positions_bytes,
    maybe_compress_positions_zstd,
};
