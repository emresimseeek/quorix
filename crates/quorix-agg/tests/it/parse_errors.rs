//! Parse-time messages and placement rules of aggregation requests.

use quorix_agg::parse_aggs;

fn reason(input: &str) -> String {
    parse_aggs(input).expect_err("must not parse").to_string()
}

#[test]
fn top_hits_negative_size_names_the_aggregation() {
    let text = reason(r#"{"t":{"top_hits":{"size":-1}}}"#);
    assert!(
        text.contains("[size] must be greater than or equal to 0. Found [-1] in [t]"),
        "{text}"
    );
}

#[test]
fn empty_percents_are_rejected() {
    let text = reason(r#"{"p":{"percentiles":{"field":"x","percents":[]}}}"#);
    assert!(text.contains("[percents] must not be empty"), "{text}");
}

#[test]
fn bucket_sort_cannot_sit_at_the_top() {
    let text = reason(r#"{"b":{"bucket_sort":{"sort":["x"]}}}"#);
    assert!(
        text.contains("bucket_sort aggregation [b] must be declared inside of another aggregation"),
        "{text}"
    );
}

#[test]
fn matrix_stats_accepts_an_empty_field_list() {
    parse_aggs(r#"{"m":{"matrix_stats":{"fields":[]}}}"#).expect("parses");
}

#[test]
fn what_the_java_client_always_sends_is_accepted() {
    for input in [
        r#"{"y":{"date_histogram":{"field":"t","calendar_interval":"1y","offset":0}}}"#,
        r#"{"y":{"date_histogram":{"field":"t","calendar_interval":"1y","offset":"+0d"}}}"#,
        r#"{"c":{"composite":{"sources":[{"y":{"date_histogram":
            {"field":"t","calendar_interval":"1y","offset":0}}}]}}}"#,
        r#"{"m":{"matrix_stats":{"fields":["a"],"mode":"AVG"}}}"#,
    ] {
        parse_aggs(input).expect(input);
    }
}
