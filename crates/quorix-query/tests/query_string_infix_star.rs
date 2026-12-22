//! `simple_query_string`: only a `*` that ends its term is the prefix operator.

use quorix_query::{
    Query, ResolvedField, SimpleQueryStringParseOptions, parse_simple_query_string_infallible,
};

fn opts() -> SimpleQueryStringParseOptions {
    SimpleQueryStringParseOptions {
        default_fields: vec![ResolvedField {
            name: "t".to_owned(),
            boost: 1.0,
        }],
        ..SimpleQueryStringParseOptions::default()
    }
}

#[test]
fn infix_star_stays_literal_text() {
    match parse_simple_query_string_infallible("d*g", &opts()) {
        Query::Match(m) => assert_eq!(m.query, "d*g"),
        other => panic!("expected a match query, got {other:?}"),
    }
}

#[test]
fn trailing_star_is_a_prefix() {
    assert!(matches!(
        parse_simple_query_string_infallible("do*", &opts()),
        Query::Prefix(_)
    ));
    assert!(matches!(
        parse_simple_query_string_infallible("do* | cat", &opts()),
        Query::Bool(_)
    ));
}
