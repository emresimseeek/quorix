//! `SIMD-BP128` postings, `VINT_TAIL`, Pareto impact frontiers, overflow-proof 2-level BMW
//! skip-lists, and `.qseg` Section 2 (`POSTINGS`) writer/reader/cursor.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

pub mod bp128;
pub mod dense_bitset;
pub mod impacts;
pub mod section;
pub mod skip_list;
pub mod sparse_weight;
pub mod varint;

pub use bp128::{
    BLOCK_LEN, Bp128Codec, Bp128Error, MAX_BIT_WIDTH, MAX_ENCODED_BYTES, QUADS_PER_BLOCK,
    TfBlockHeader, encoded_bytes, unpack_one,
};
pub use dense_bitset::{
    DEFAULT_DENSE_CHUNK_MIN_DOCS, DEFAULT_DENSE_MIN_DOC_FREQ, DENSE_BITSET_FORMAT_VERSION,
    DENSE_BITSET_HEADER_LEN, DENSE_BITSET_MAGIC, DENSE_CHUNK_BYTES, DENSE_CHUNK_DIR_ENTRY_LEN,
    DENSE_CHUNK_DOCS, DENSE_CHUNK_FLAG_ALL_SET, DENSE_CHUNK_FLAGS_KNOWN_MASK, DENSE_CHUNK_SHIFT,
    DENSE_CHUNK_TF_HEADER_LEN, DENSE_CHUNK_WORDS, DENSE_FLAG_ALL_TF_ONE, DENSE_FLAG_HAS_FREQS,
    DENSE_FLAGS_KNOWN_MASK, DENSE_WINDOW_BYTES, DENSE_WINDOW_DOCS, DENSE_WINDOW_WORDS,
    DENSE_WINDOWS_PER_CHUNK, DenseBitsetConfig, DenseBitsetCursor, DenseBitsetHeader,
    DenseBitsetReader, DenseChunkDirEntry, encode_dense_bitset, encode_dense_bitset_into,
};
pub use impacts::{Impact, ImpactError, ImpactFrontier, MAX_IMPACT_FRONTIER_LEN};
pub use section::{
    BLOCK_TAG_SIMD_BP128, BLOCK_TAG_VINT_TAIL, CONTAINER_MODE_DENSE_BITSET,
    CONTAINER_MODE_POSTINGS, MAX_DOC_ID, NO_MORE_DOCS, POSTINGS_BLOCK_ALIGN, PostingInput,
    PostingsCursor, PostingsError, PostingsSectionReader, PostingsSectionWriter,
    SIMD_BLOCK_HEADER_LEN, SparsePostingInput, SparsePostingsCursor, TermPostingCursor,
    TermPostingMeta,
};
pub use skip_list::{
    L0SkipEntry, L1_SUPERBLOCK_BLOCKS, L1_SUPERBLOCK_DOCS, L1SkipEntry, SKIP_FORMAT_VERSION,
    SKIP_HEADER_LEN, SkipBlockRecord, SkipListError, SkipListReader, SkipWindow, SuperblockWindow,
    encode_skip_list,
};
pub use sparse_weight::{
    BLOCK_TAG_SPARSE_WEIGHT, BYTE1_LOG2_MAX, BYTE1_LOG2_MIN, CONTAINER_MODE_SPARSE_WEIGHT_1B,
    CONTAINER_MODE_SPARSE_WEIGHT_2B, FEATURE_MAX_CODE, FP16_MAX_FINITE_CODE, FP16_MIN_POS_CODE,
    SPARSE_WEIGHT_FLAG_BYTE1, SPARSE_WEIGHT_FLAG_BYTE2, SparseWeightError, SparseWeightQuant,
    decode_feature_code, dequantize_weight_f16, dequantize_weight_u8, encode_feature_code,
    quantize_weight_f16, quantize_weight_u8, validate_sparse_weight,
};
pub use varint::{
    BLOCK_FLAG_ALL_TF_ONE, BLOCK_FLAG_HAS_FREQS, BLOCK_TAG_MASK, MAX_VARINT_U32_LEN,
    MAX_VARINT_U64_LEN, VINT_TAIL_RESERVED_MASK, VarintError, VintTailDecoded, decode_varint_u32,
    decode_varint_u64, decode_vint_tail, encode_varint_u32, encode_varint_u64, encode_vint_tail,
    encoded_varint_u32_len, encoded_varint_u64_len,
};
