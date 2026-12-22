//! Mapping tests for `knn_vector` `compression_level` (`32x|16x|8x|4x|2x|1x`) and
//! `mode: "on_disk"`.

use quorix_common::{IndexUuid, KnnCompressionLevel, KnnVectorMode};
use quorix_index::{parse_mapping_body, parse_put_mapping_delta, render_mapping_json};

#[test]
fn parse_render_and_roundtrip_all_compression_levels() {
    for (raw_level, expected_enum, expected_mode_name) in [
        ("32x", KnnCompressionLevel::X32, "rabitq_1bit"),
        ("16x", KnnCompressionLevel::X16, "rabitq_2bit"),
        ("8x", KnnCompressionLevel::X8, "rabitq_4bit"),
        ("4x", KnnCompressionLevel::X4, "sq8"),
        ("2x", KnnCompressionLevel::X2, "fp16"),
        ("1x", KnnCompressionLevel::X1, "fp32"),
    ] {
        let json = format!(
            r#"{{
                "properties": {{
                    "emb": {{
                        "type": "knn_vector",
                        "dimension": 64,
                        "data_type": "float",
                        "mode": "on_disk",
                        "compression_level": "{raw_level}"
                    }}
                }}
            }}"#
        );
        let mapping = parse_mapping_body("idx-diskann", json.as_bytes()).expect("valid mapping");
        let knn = mapping.fields["emb"].knn.expect("knn config");
        assert_eq!(knn.mode, KnnVectorMode::OnDisk);
        assert_eq!(knn.compression_level, Some(expected_enum));
        assert_eq!(knn.effective_compression_level(), expected_enum);
        assert_eq!(expected_enum.quantization_mode_name(), expected_mode_name);

        let rendered = render_mapping_json(&mapping).expect("render mapping");
        assert!(rendered.contains(&format!(r#""compression_level":"{raw_level}""#)));
        assert!(rendered.contains(r#""mode":"on_disk""#));

        let reparsed = parse_mapping_body("idx-diskann", rendered.as_bytes()).expect("reparse");
        assert_eq!(reparsed.fields["emb"].knn, Some(knn));
    }
}

#[test]
fn default_effective_compression_level_when_omitted() {
    let json = br#"{
        "properties": {
            "disk_vec": { "type": "knn_vector", "dimension": 16, "mode": "on_disk" },
            "mem_vec": { "type": "knn_vector", "dimension": 16, "mode": "in_memory" }
        }
    }"#;
    let mapping = parse_mapping_body("idx-defaults", json).expect("valid mapping");
    let disk_knn = mapping.fields["disk_vec"].knn.expect("disk knn");
    assert_eq!(disk_knn.compression_level, None);
    assert_eq!(
        disk_knn.effective_compression_level(),
        KnnCompressionLevel::X32
    );

    let mem_knn = mapping.fields["mem_vec"].knn.expect("mem knn");
    assert_eq!(mem_knn.compression_level, None);
    assert_eq!(
        mem_knn.effective_compression_level(),
        KnnCompressionLevel::X1
    );
}

#[test]
fn reject_invalid_compression_level_and_non_float_data_types() {
    for bad in [
        // Unknown compression_level string.
        r#"{"properties":{"v":{"type":"knn_vector","dimension":16,"mode":"on_disk","compression_level":"64x"}}}"#,
        r#"{"properties":{"v":{"type":"knn_vector","dimension":16,"mode":"on_disk","compression_level":"invalid"}}}"#,
        // Non-float data_type rejected with compression_level.
        r#"{"properties":{"v":{"type":"knn_vector","dimension":16,"data_type":"byte","mode":"on_disk","compression_level":"32x"}}}"#,
        r#"{"properties":{"v":{"type":"knn_vector","dimension":16,"data_type":"binary","mode":"on_disk","compression_level":"32x"}}}"#,
        // Disallowed on non-knn_vector and object fields.
        r#"{"properties":{"t":{"type":"keyword","compression_level":"32x"}}}"#,
        r#"{"properties":{"o":{"type":"object","compression_level":"32x"}}}"#,
    ] {
        let err = parse_mapping_body("idx-bad", bad.as_bytes()).expect_err("must reject");
        assert_eq!(err.status_code(), 400, "unexpected status for {bad}");
        assert_eq!(
            err.error_type(),
            "mapper_parsing_exception",
            "unexpected error type for {bad}"
        );
    }
}

#[test]
fn enforce_compression_level_immutability_on_merge() {
    let base_json = br#"{
        "properties": {
            "emb": {
                "type": "knn_vector",
                "dimension": 16,
                "mode": "on_disk",
                "compression_level": "32x"
            }
        }
    }"#;
    let base = parse_mapping_body("idx-imm", base_json).expect("base mapping");

    let changed_json = br#"{
        "properties": {
            "emb": {
                "type": "knn_vector",
                "dimension": 16,
                "mode": "on_disk",
                "compression_level": "8x"
            }
        }
    }"#;
    let err = parse_put_mapping_delta(
        "idx-imm",
        IndexUuid::from_bytes([1u8; 16]),
        &base,
        changed_json,
    )
    .expect_err("must reject changing compression_level");
    assert_eq!(err.status_code(), 400);
    assert_eq!(err.error_type(), "mapper_parsing_exception");
}
