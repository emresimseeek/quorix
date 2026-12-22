//! A date `format` is checked when a mapping is parsed, with the texts of OpenSearch 3.10.1.

use quorix_common::QuorixError;
use quorix_index::parse_mapping_body;

fn reason_of(format: &str, field_type: &str) -> Option<String> {
    let body = format!(
        r#"{{"properties":{{"d":{{"type":"{field_type}","format":{}}}}}}}"#,
        serde_json::to_string(format).unwrap()
    );
    match parse_mapping_body("idx", body.as_bytes()) {
        Ok(_) => None,
        Err(QuorixError::MapperParsing { reason, .. }) => Some(reason),
        Err(other) => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn unknown_names_and_invalid_patterns_are_refused() {
    for field_type in ["date", "date_nanos"] {
        assert_eq!(
            reason_of("strict_basic_date", field_type).as_deref(),
            Some(
                "Failed to parse mapping [_doc]: Error parsing [format] on field [d]: Invalid \
                 format: [strict_basic_date]: Unknown pattern letter: t"
            )
        );
        assert_eq!(
            reason_of("yyyy-MM-dd||bogus", field_type).as_deref(),
            Some(
                "Failed to parse mapping [_doc]: Error parsing [format] on field [d]: Invalid format: \
                 [bogus]: Unknown pattern letter: b"
            )
        );
        assert_eq!(
            reason_of("", field_type).as_deref(),
            Some(
                "Failed to parse mapping [_doc]: Error parsing [format] on field [d]: No date pattern provided"
            )
        );
    }
}

#[test]
fn every_accepted_format_stays_accepted() {
    for format in [
        "basic_date",
        "strict_date_optional_time||epoch_millis",
        "dateOptionalTime",
        "8yyyy",
        "yyyy-MM-dd'T'HH:mm:ss.SSSZ",
        "uuuu-MM",
        "[yyyy]",
        "epoch_micros",
    ] {
        assert_eq!(reason_of(format, "date"), None, "{format}");
    }
}
