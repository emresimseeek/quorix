//! PPL parser column naming for unaliased aggregates.

use quorix_sql_ppl::ppl::{PplCommand, PplQuery, parse_ppl};

#[test]
fn unaliased_aggregates_keep_user_text() {
    let q = parse_ppl("source=t | stats avg(sf), max(hf), count() by k").expect("parse");
    let PplQuery::Search { commands, .. } = q else {
        panic!("search query expected");
    };
    let stats = commands
        .iter()
        .find_map(|c| match c {
            PplCommand::Stats { aggs, .. } => Some(aggs),
            _ => None,
        })
        .expect("stats command");
    let names: Vec<_> = stats.iter().map(|a| a.alias.clone()).collect();
    assert_eq!(
        names,
        vec![
            Some("avg(sf)".to_owned()),
            Some("max(hf)".to_owned()),
            Some("count()".to_owned())
        ]
    );
}
