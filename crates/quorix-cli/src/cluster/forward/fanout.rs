//! Adding up the answers of nodes that ran the same request on their own shards.

use serde_json::Value;

const COUNTS: [&str; 4] = ["total", "successful", "skipped", "failed"];

/// Merges answers that carry `_shards` and `indices`: the shard counts are added, the indices of
/// every answer are put together (the first answer wins for an index that several report), and
/// everything else comes from the first answer. `None` when the first answer is not a JSON
/// object.
#[must_use]
pub fn merge_shards(bodies: &[&[u8]]) -> Option<Vec<u8>> {
    let (first, rest) = bodies.split_first()?;
    let mut merged: Value = serde_json::from_slice(first).ok()?;
    let root = merged.as_object_mut()?;
    root.entry("_shards")
        .or_insert_with(|| Value::Object(serde_json::Map::new()))
        .as_object_mut()?;
    for body in rest {
        let Ok(Value::Object(other)) = serde_json::from_slice::<Value>(body) else {
            continue;
        };
        if let Some(Value::Object(counts)) = other.get("_shards")
            && let Some(Value::Object(shards)) = root.get_mut("_shards")
        {
            for key in COUNTS {
                let add = counts.get(key).and_then(Value::as_u64).unwrap_or(0);
                if add == 0 {
                    continue;
                }
                let have = shards.get(key).and_then(Value::as_u64).unwrap_or(0);
                shards.insert(key.to_owned(), Value::from(have.saturating_add(add)));
            }
        }
        for (name, value) in &other {
            let Value::Object(theirs) = value else {
                continue;
            };
            match name.as_str() {
                "_shards" => {}
                // Objects that name the indices one level down.
                "indices" | "upgraded_indices" => {
                    if let Value::Object(mine) = root
                        .entry(name.clone())
                        .or_insert_with(|| Value::Object(serde_json::Map::new()))
                    {
                        for (index, entry) in theirs {
                            mine.entry(index.clone()).or_insert_with(|| entry.clone());
                        }
                    }
                }
                // `_recovery` and `GET _upgrade` name the indices at the top level.
                _ => {
                    root.entry(name.clone()).or_insert_with(|| value.clone());
                }
            }
        }
    }
    if root
        .get("_shards")
        .and_then(Value::as_object)
        .is_some_and(serde_json::Map::is_empty)
    {
        root.remove("_shards");
    }
    serde_json::to_vec(&merged).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indices_named_at_the_top_level_are_put_together() {
        let a = br#"{"one":{"shards":[]}}"#;
        let b = br#"{"two":{"shards":[]}}"#;
        let merged = merge_shards(&[a, b]).expect("merged");
        let value: Value = serde_json::from_slice(&merged).expect("json");
        assert_eq!(
            value,
            serde_json::json!({"one":{"shards":[]},"two":{"shards":[]}})
        );
    }

    #[test]
    fn upgraded_indices_are_put_together() {
        let a = br#"{"_shards":{"total":2},"upgraded_indices":{"x":{}}}"#;
        let b = br#"{"_shards":{"total":2},"upgraded_indices":{"y":{}}}"#;
        let merged = merge_shards(&[a, b]).expect("merged");
        let value: Value = serde_json::from_slice(&merged).expect("json");
        assert_eq!(
            value["upgraded_indices"],
            serde_json::json!({"x":{},"y":{}})
        );
        assert_eq!(value["_shards"]["total"], 4);
    }

    #[test]
    fn shard_counts_add_up() {
        let a = br#"{"_shards":{"total":2,"successful":2,"failed":0}}"#;
        let b = br#"{"_shards":{"total":4,"successful":3,"failed":1}}"#;
        let merged = merge_shards(&[a, b]).expect("merged");
        let value: Value = serde_json::from_slice(&merged).expect("json");
        assert_eq!(value["_shards"]["total"], 6);
        assert_eq!(value["_shards"]["successful"], 5);
        assert_eq!(value["_shards"]["failed"], 1);
    }

    #[test]
    fn the_indices_of_all_answers_are_put_together() {
        let a = br#"{"_shards":{"total":1},"indices":{"x":{"n":1}}}"#;
        let b = br#"{"_shards":{"total":1},"indices":{"x":{"n":2},"y":{"n":3}}}"#;
        let merged = merge_shards(&[a, b]).expect("merged");
        let value: Value = serde_json::from_slice(&merged).expect("json");
        assert_eq!(value["indices"]["x"]["n"], 1);
        assert_eq!(value["indices"]["y"]["n"], 3);
        assert_eq!(value["_shards"]["total"], 2);
    }

    #[test]
    fn an_answer_that_is_not_an_object_gives_none() {
        assert!(merge_shards(&[b"[1]"]).is_none());
        assert!(merge_shards(&[]).is_none());
    }
}
