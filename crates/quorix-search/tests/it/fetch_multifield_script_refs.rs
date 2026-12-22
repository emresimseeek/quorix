//! `script_fields` doc references are collected once per request for field validation.

use std::collections::BTreeMap;

use quorix_query::ScriptSpec;
use quorix_search::sort::script_fields_doc_references;

#[test]
fn collects_doc_references_without_duplicates() {
    let mut fields = BTreeMap::new();
    fields.insert(
        "a".to_owned(),
        ScriptSpec::painless("doc['t'].size() == 0 ? 'none' : doc['t'].value.toString()"),
    );
    fields.insert("b".to_owned(), ScriptSpec::painless("doc['t.en'].size()"));
    let names = script_fields_doc_references(&fields).expect("compiles");
    assert_eq!(names.iter().filter(|n| n.as_str() == "t").count(), 1);
    assert!(names.iter().any(|n| n == "t.en"));
}
