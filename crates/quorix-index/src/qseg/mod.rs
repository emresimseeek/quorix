//! Immutable `.qseg` v1.2 segment bundle format, Protobuf metadata, writer, and reader
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

pub mod format;
pub mod proto;
pub mod reader;
pub mod writer;

pub use format::{
    CODEC_FLAG_LZ4, CODEC_FLAG_NONE, CODEC_FLAG_SORTED, CODEC_FLAG_ZSTD, KNOWN_CODEC_FLAGS_MASK,
    MAX_QSEG_DOC_COUNT, MAX_QSEG_FOOTER_LEN, QSEG_FILENAME_PREFIX, QSEG_FILENAME_SUFFIX,
    QSEG_FOOTER_ALIGN, QSEG_FORMAT_VERSION, QSEG_HEADER_LEN, QSEG_MAGIC, QSEG_MIN_BUNDLE_LEN,
    QSEG_SECTION_ALIGN, QSEG_TRAILER_LEN, QSEG_TRAILER_MAGIC, QsegError, SectionKind,
    SegmentHeader, SegmentTrailer, parse_qseg_filename, qseg_filename,
};
pub use proto::{
    FieldBm25Stats, FieldInfoEntry, FieldInfosProto, FieldMinMaxStats, IndexSortField,
    SectionEntry, SegmentFooterProto, decode_field_infos, decode_segment_footer,
    encode_field_infos, encode_segment_footer,
};
pub use reader::{QsegReader, verify_file_xxh3_128_streaming};
pub use writer::{
    QsegWriteSummary, QsegWriter, SECTION_COPY_BUF_BYTES, SectionFile, SectionPart, TempFileGuard,
    temp_section_path,
};
