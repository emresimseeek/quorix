//! Schema-evolving Protobuf (`prost`) payloads for `.qseg` v1.2 Section 0 (`FIELD_INFOS`)
//! and `FooterMeta` (`SegmentFooterProto`).
//!
//! Uses `#[derive(prost::Message)]` directly without `prost-build` or `protoc`.

use prost::Message;

use crate::qseg::format::{QsegError, SectionKind};

/// Per-field metadata entry encoded inside `.qseg` Section 0 (`FIELD_INFOS`).
#[derive(Clone, PartialEq, Eq, Message)]
pub struct FieldInfoEntry {
    /// Compact per-index numeric field identifier.
    #[prost(uint32, tag = "1")]
    pub field_id: u32,
    /// Fully qualified field name (e.g., `"title"` or `"user.name"`).
    #[prost(string, tag = "2")]
    pub name: String,
    /// Canonical Quorix/OpenSearch field type name (e.g., `"text"`, `"keyword"`, `"long"`).
    #[prost(string, tag = "3")]
    pub field_type: String,
    /// Whether documents in this segment may hold multiple values for this field.
    #[prost(bool, tag = "4")]
    pub multi_valued: bool,
    /// Whether this field is indexed for inverted/BKD/vector lookup.
    #[prost(bool, tag = "5")]
    pub indexed: bool,
    /// Whether columnar doc values are persisted for sorting/aggregations.
    #[prost(bool, tag = "6")]
    pub doc_values: bool,
    /// Whether this field is stored individually in `STORED_FIELDS`.
    #[prost(bool, tag = "7")]
    pub stored: bool,
    /// Whether 1-byte Lucene SmallFloat norms are stored for scoring.
    #[prost(bool, tag = "8")]
    pub norms: bool,
    /// Whether term positions are stored for phrase queries.
    #[prost(bool, tag = "9")]
    pub has_positions: bool,
    /// Whether UTF-16 highlight offsets are stored.
    #[prost(bool, tag = "10")]
    pub has_offsets: bool,
    /// Optional analyzer name used for text tokenization.
    #[prost(string, optional, tag = "11")]
    pub analyzer: Option<String>,
    /// Optional similarity model name (e.g., `"BM25"`).
    #[prost(string, optional, tag = "12")]
    pub similarity: Option<String>,
}

/// Protobuf payload for `.qseg` Section 0 (`FIELD_INFOS`).
#[derive(Clone, PartialEq, Eq, Message)]
pub struct FieldInfosProto {
    /// Field metadata entries present in this segment.
    #[prost(message, repeated, tag = "1")]
    pub fields: Vec<FieldInfoEntry>,
    /// Schema version stamped when the segment was flushed or merged.
    #[prost(uint32, tag = "2")]
    pub schema_version: u32,
}

impl FieldInfosProto {
    /// Encodes this [`FieldInfosProto`] into a raw Section 0 payload byte vector.
    #[must_use]
    pub fn encode_section_payload(&self) -> Vec<u8> {
        encode_field_infos(self)
    }

    /// Decodes a raw Section 0 payload byte slice into a [`FieldInfosProto`].
    pub fn decode_section_payload(bytes: &[u8]) -> Result<Self, QsegError> {
        decode_field_infos(bytes)
    }

    /// Looks up a field entry by numeric `field_id`.
    #[must_use]
    pub fn field_by_id(&self, field_id: u32) -> Option<&FieldInfoEntry> {
        self.fields.iter().find(|entry| entry.field_id == field_id)
    }

    /// Looks up a field entry by field `name`.
    #[must_use]
    pub fn field_by_name(&self, name: &str) -> Option<&FieldInfoEntry> {
        self.fields.iter().find(|entry| entry.name == name)
    }
}

/// Encodes a [`FieldInfosProto`] message into Protobuf wire bytes.
#[must_use]
pub fn encode_field_infos(field_infos: &FieldInfosProto) -> Vec<u8> {
    field_infos.encode_to_vec()
}

/// Decodes a [`FieldInfosProto`] message from Protobuf wire bytes.
pub fn decode_field_infos(bytes: &[u8]) -> Result<FieldInfosProto, QsegError> {
    FieldInfosProto::decode(bytes).map_err(|err| QsegError::ProtobufDecode {
        context: "field_infos",
        reason: err.to_string(),
    })
}

/// Directory entry inside [`SegmentFooterProto`] locating a single 4KB-aligned section.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct SectionEntry {
    /// Numeric [`SectionKind`] discriminant (`0..=11`).
    #[prost(uint32, tag = "1")]
    pub kind: u32,
    /// Exact 4KB-aligned byte offset from start of file.
    #[prost(uint64, tag = "2")]
    pub offset: u64,
    /// Exact unpadded byte length of the section payload.
    #[prost(uint64, tag = "3")]
    pub len: u64,
    /// `XXH3-64` digest computed over `offset..offset + len`.
    #[prost(fixed64, tag = "4")]
    pub xxh3_64: u64,
}

impl SectionEntry {
    /// Converts [`Self::kind`] into a validated [`SectionKind`].
    pub fn section_kind(&self) -> Result<SectionKind, QsegError> {
        SectionKind::try_from(self.kind)
    }
}

/// Index sort specification entry recorded in [`SegmentFooterProto`].
#[derive(Clone, PartialEq, Eq, Message)]
pub struct IndexSortField {
    /// Name of the field governing segment document order.
    #[prost(string, tag = "1")]
    pub field_name: String,
    /// `true` for descending order, `false` for ascending order.
    #[prost(bool, tag = "2")]
    pub descending: bool,
    /// `true` when missing values sort last, `false` when they sort first.
    #[prost(bool, tag = "3")]
    pub missing_last: bool,
}

/// Segment-level BM25 corpus statistics for a single field.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct FieldBm25Stats {
    /// Compact per-index numeric field identifier.
    #[prost(uint32, tag = "1")]
    pub field_id: u32,
    /// Number of documents containing at least one term for this field.
    #[prost(uint64, tag = "2")]
    pub doc_count: u64,
    /// Sum of term frequencies across all documents in this segment.
    #[prost(uint64, tag = "3")]
    pub sum_total_term_freq: u64,
    /// Sum of document frequencies across all unique terms in this field.
    #[prost(uint64, tag = "4")]
    pub sum_doc_freq: u64,
}

/// Per-field min/max statistics used for segment pruning and range query planning.
#[derive(Clone, PartialEq, Message)]
pub struct FieldMinMaxStats {
    /// Compact per-index numeric field identifier.
    #[prost(uint32, tag = "1")]
    pub field_id: u32,
    /// Minimum signed 64-bit integer value, if populated.
    #[prost(sint64, optional, tag = "2")]
    pub min_i64: Option<i64>,
    /// Maximum signed 64-bit integer value, if populated.
    #[prost(sint64, optional, tag = "3")]
    pub max_i64: Option<i64>,
    /// Minimum unsigned 64-bit integer value, if populated.
    #[prost(uint64, optional, tag = "4")]
    pub min_u64: Option<u64>,
    /// Maximum unsigned 64-bit integer value, if populated.
    #[prost(uint64, optional, tag = "5")]
    pub max_u64: Option<u64>,
    /// Minimum IEEE-754 `f64` value, if populated.
    #[prost(double, optional, tag = "6")]
    pub min_f64: Option<f64>,
    /// Maximum IEEE-754 `f64` value, if populated.
    #[prost(double, optional, tag = "7")]
    pub max_f64: Option<f64>,
    /// Minimum lexicographical byte value, if populated.
    #[prost(bytes = "vec", optional, tag = "8")]
    pub min_bytes: Option<Vec<u8>>,
    /// Maximum lexicographical byte value, if populated.
    #[prost(bytes = "vec", optional, tag = "9")]
    pub max_bytes: Option<Vec<u8>>,
    /// Count of documents with at least one non-null value for this field.
    #[prost(uint64, tag = "10")]
    pub doc_count: u64,
}

/// Protobuf `FooterMeta` stored before the trailing 64-byte [`crate::qseg::SegmentTrailer`].
#[derive(Clone, PartialEq, Message)]
pub struct SegmentFooterProto {
    /// Directory of all sections present in this `.qseg` bundle.
    #[prost(message, repeated, tag = "1")]
    pub sections: Vec<SectionEntry>,
    /// Segment sort order specification (empty when unsorted).
    #[prost(message, repeated, tag = "2")]
    pub index_sort_spec: Vec<IndexSortField>,
    /// Per-field BM25 statistics used to aggregate shard-level scores.
    #[prost(message, repeated, tag = "3")]
    pub field_stats: Vec<FieldBm25Stats>,
    /// Per-field min/max statistics for segment skipping.
    #[prost(message, repeated, tag = "4")]
    pub min_max_stats: Vec<FieldMinMaxStats>,
    /// 16-byte big-endian segment ULID mirroring [`crate::qseg::SegmentHeader::segment_ulid`].
    #[prost(bytes = "vec", tag = "5")]
    pub segment_ulid: Vec<u8>,
    /// Total document count mirroring [`crate::qseg::SegmentHeader::doc_count`].
    #[prost(uint32, tag = "6")]
    pub doc_count: u32,
    /// Numeric field IDs whose hidden `<field>._index_completion` companion field is complete
    /// and carries a rebuilt summary tree. Older versions ignore unknown Protobuf tags on decode
    /// and drop them when merging, so any segment merged by an older release loses this marker.
    #[prost(uint32, repeated, tag = "7")]
    pub valid_completion_companions: Vec<u32>,
}

impl SegmentFooterProto {
    /// Encodes this [`SegmentFooterProto`] into Protobuf wire bytes.
    #[must_use]
    pub fn encode_payload(&self) -> Vec<u8> {
        encode_segment_footer(self)
    }

    /// Decodes a [`SegmentFooterProto`] from Protobuf wire bytes.
    pub fn decode_payload(bytes: &[u8]) -> Result<Self, QsegError> {
        decode_segment_footer(bytes)
    }
}

/// Encodes a [`SegmentFooterProto`] message into Protobuf wire bytes.
#[must_use]
pub fn encode_segment_footer(footer: &SegmentFooterProto) -> Vec<u8> {
    footer.encode_to_vec()
}

/// Decodes a [`SegmentFooterProto`] message from Protobuf wire bytes.
pub fn decode_segment_footer(bytes: &[u8]) -> Result<SegmentFooterProto, QsegError> {
    SegmentFooterProto::decode(bytes).map_err(|err| QsegError::ProtobufDecode {
        context: "segment_footer",
        reason: err.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_infos_round_trip_and_lookups() {
        let infos = FieldInfosProto {
            schema_version: 3,
            fields: vec![
                FieldInfoEntry {
                    field_id: 1,
                    name: "title".to_owned(),
                    field_type: "text".to_owned(),
                    multi_valued: false,
                    indexed: true,
                    doc_values: false,
                    stored: true,
                    norms: true,
                    has_positions: true,
                    has_offsets: true,
                    analyzer: Some("standard".to_owned()),
                    similarity: Some("BM25".to_owned()),
                },
                FieldInfoEntry {
                    field_id: 2,
                    name: "tags".to_owned(),
                    field_type: "keyword".to_owned(),
                    multi_valued: true,
                    indexed: true,
                    doc_values: true,
                    stored: false,
                    norms: false,
                    has_positions: false,
                    has_offsets: false,
                    analyzer: None,
                    similarity: None,
                },
            ],
        };

        let encoded = infos.encode_section_payload();
        let decoded = FieldInfosProto::decode_section_payload(&encoded).expect("decode infos");
        assert_eq!(decoded, infos);
        assert!(decoded.field_by_id(2).expect("tag entry").multi_valued);
        assert_eq!(
            decoded
                .field_by_name("title")
                .expect("title entry")
                .field_id,
            1
        );
        assert!(decoded.field_by_id(99).is_none());
        assert!(decoded.field_by_name("missing").is_none());

        let err = decode_field_infos(&[0xFF, 0xFF, 0xFF]).expect_err("invalid protobuf");
        assert!(matches!(
            err,
            QsegError::ProtobufDecode {
                context: "field_infos",
                ..
            }
        ));
    }

    #[test]
    fn segment_footer_round_trip_and_invalid_bytes() {
        let footer = SegmentFooterProto {
            sections: vec![SectionEntry {
                kind: SectionKind::FieldInfos.as_u32(),
                offset: 4096,
                len: 123,
                xxh3_64: 0xDEAD_BEEF_1234_5678,
            }],
            index_sort_spec: vec![IndexSortField {
                field_name: "@timestamp".to_owned(),
                descending: true,
                missing_last: true,
            }],
            field_stats: vec![FieldBm25Stats {
                field_id: 1,
                doc_count: 100,
                sum_total_term_freq: 450,
                sum_doc_freq: 280,
            }],
            min_max_stats: vec![FieldMinMaxStats {
                field_id: 3,
                min_i64: Some(-42),
                max_i64: Some(9001),
                min_u64: Some(0),
                max_u64: Some(u64::MAX),
                min_f64: Some(-1.5),
                max_f64: Some(99.25),
                min_bytes: Some(b"aaa".to_vec()),
                max_bytes: Some(b"zzz".to_vec()),
                doc_count: 95,
            }],
            segment_ulid: vec![0x11; 16],
            doc_count: 100,
            valid_completion_companions: vec![7],
        };

        let encoded = footer.encode_payload();
        let decoded = SegmentFooterProto::decode_payload(&encoded).expect("decode footer");
        assert_eq!(decoded, footer);
        assert_eq!(
            decoded.sections[0].section_kind(),
            Ok(SectionKind::FieldInfos)
        );

        let err = decode_segment_footer(&[0x0A, 0xFF, 0xFF]).expect_err("invalid protobuf");
        assert!(matches!(
            err,
            QsegError::ProtobufDecode {
                context: "segment_footer",
                ..
            }
        ));
    }
}
